// media_tests.cpp - GPU smoke test of the engine's image path (docs/design/vision.md 2-4, W4): rows staged behind
// virtual ids, the QSA position table, the slot's rope delta and media end, the refusals. Exact where exactness is
// known: a read with a test-form span (gh 0) that carries the prompt's own embedding rows gives the plain read's
// bits, and a sequence with a real grid gives the same slot state however its read is cut (chunks, pieces, windows
// after the image). What the model makes of real images is tests/forward's (design T5, T6).
// Loads the model: pwsh -File tools\gpu.ps1 -TimeoutSec 300 <bin>\engine_media_tests.exe --model-dir D --w4-file F
#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <string>
#include <vector>

#include "src/engine/core.h"
#include "src/engine/mrope.h"

namespace {

using namespace fp4;
using engine::MediaSpan;
using Clock = std::chrono::steady_clock;

constexpr int kHidden = 2048;
int checks = 0, failed = 0;

void expect(bool ok, const char* fmt, ...) {
    ++checks;
    if (ok) return;
    ++failed;
    std::va_list ap;
    va_start(ap, fmt);
    std::printf("FAIL: ");
    std::vprintf(fmt, ap);
    std::printf("\n");
    va_end(ap);
}

// The BF16 rows of embed_tokens for `ids`, read straight from the checkpoint (its safetensors header gives the offset).
bool embed_rows(const std::string& dir, std::span<const int32_t> ids, std::vector<uint16_t>* out, std::string* err) {
    const std::string name = "\"model.language_model.embed_tokens.weight\"";
    const int shards = model::shard_count(dir);
    for (int k = 1; k <= shards; ++k) {
        const std::string path = std::format("{}/model-{:05}-of-{:05}.safetensors", dir, k, shards);
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) continue;
        uint64_t len = 0;
        std::string hdr;
        if (std::fread(&len, 8, 1, f) == 1 && len < (uint64_t{1} << 28)) {
            hdr.resize(len);
            if (std::fread(hdr.data(), 1, len, f) != len) hdr.clear();
        }
        const size_t at = hdr.find(name);
        if (at == std::string::npos) {
            std::fclose(f);
            continue;
        }
        const size_t end = hdr.find('}', at), off = hdr.find("\"data_offsets\"", at);
        const size_t lb = off == std::string::npos ? off : hdr.find('[', off);
        if (off == std::string::npos || off > end || lb == std::string::npos) {
            std::fclose(f);
            *err = "no data_offsets for embed_tokens in " + path;
            return false;
        }
        const uint64_t a = std::strtoull(hdr.c_str() + lb + 1, nullptr, 10);
        out->resize(ids.size() * kHidden);
        for (size_t i = 0; i < ids.size(); ++i) {
            const uint64_t pos = 8 + len + a + static_cast<uint64_t>(ids[i]) * kHidden * 2;
#ifdef _MSC_VER
            if (_fseeki64(f, static_cast<long long>(pos), SEEK_SET) != 0 ||
#else
            if (fseeko(f, static_cast<off_t>(pos), SEEK_SET) != 0 ||
#endif
                std::fread(out->data() + i * kHidden, 2, kHidden, f) != static_cast<size_t>(kHidden)) {
                std::fclose(f);
                *err = "reading embed_tokens rows from " + path + " failed";
                return false;
            }
        }
        std::fclose(f);
        return true;
    }
    *err = "embed_tokens not found in " + dir;
    return false;
}

template <class T>
bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

bool same_scores(const engine::ScoreRows& a, const engine::ScoreRows& b) {
    return same_bits(a.top_id, b.top_id) && same_bits(a.top_lp, b.top_lp) && same_bits(a.rest, b.rest) &&
           same_bits(a.next_lp, b.next_lp) && same_bits(a.experts, b.experts);
}

std::string fp_text(const engine::Fingerprint& f) {
    return std::format("pos {} gdn {:016x} kv {:016x} tail {:016x} ring {:016x}", f.pos, f.gdn, f.kv, f.tail, f.ring);
}

struct Ctx {
    engine::Core& core;
    std::string err;

    bool reset() {
        if (core.prompt_slot() >= 0) core.prompt_abort();
        return core.reset(0, &err);
    }
    // tokens at the slot's position in pieces of prompt_start + prompt_run (whole chunks, or chunk parts)
    bool read(std::span<const int32_t> t, const engine::MediaPlan* plan, int parts) {
        if (!core.prompt_start(0, t, &err, 1, plan)) return false;
        for (bool fin = false; !fin;) {
            int got = 0;
            if (!core.prompt_run(parts, &got, &fin, &err)) return false;
        }
        return true;
    }
    // tokens at the slot's position through 32-row prompt windows (NVFP4: the bits of NVFP4 chunks)
    bool windows(std::span<const int32_t> t) {
        for (size_t i = 0; i < t.size();) {
            const size_t n = std::min<size_t>(engine::kMaxWindow, t.size() - i);
            const engine::WindowIn wi{0, t.subspan(i, n)};
            engine::WindowOut wo[1];
            if (!core.window(std::span(&wi, 1), engine::Mode::prompt, wo, &err)) return false;
            i += n;
        }
        return true;
    }
    engine::Fingerprint fp() {
        engine::Fingerprint f;
        if (!core.fingerprint(0, &f, &err)) std::printf("fingerprint: %s\n", err.c_str());
        return f;
    }
};

uint32_t lcg(uint32_t& s) { return s = s * 1664525u + 1013904223u; }

}  // namespace

int main(int argc, char** argv) {
    engine::CoreOptions o;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--model-dir") o.model_dir = argv[i + 1];
        else if (a == "--w4-file") o.w4_file = argv[i + 1];
        else {
            std::printf("usage: engine_media_tests --model-dir D --w4-file F\n");
            return 1;
        }
    }
    o.slots = 1;
    o.max_context = 1024;
    o.kv_gib = 0.5;
    o.drafter = false;
    o.score = true;
    o.test_hooks = true;
    o.chunk_parts = true;
    o.prompt_chunk = 64;   // spans cross chunk borders and chunk parts
    o.verbose = false;
    std::string err;
    engine::Core::pin_launch_thread();
    const auto t0 = Clock::now();
    auto core = engine::Core::open(o, &err);
    if (!core) {
        std::printf("ERROR: %s\n", err.c_str());
        return 1;
    }
    std::printf("engine ready in %.2f s (load %.2f s), chunks of %d rows\n",
                std::chrono::duration<double>(Clock::now() - t0).count(), core->load_seconds(), core->prompt_chunk());
    Ctx c{*core, {}};

    // --- the test form: 300 text tokens, cells 40 .. 259 read from their own embedding rows (design T2)
    std::vector<int32_t> x(300);
    uint32_t seed = 12345;
    for (auto& t : x) t = 200 + static_cast<int32_t>(lcg(seed) % 150000u);
    std::vector<uint16_t> host;   // the rows of cells 40 .. 260 (one more: the shifted control below)
    if (!embed_rows(o.model_dir, std::span(x).subspan(40, 221), &host, &err)) {
        std::printf("ERROR: %s\n", err.c_str());
        return 1;
    }
    uint16_t* dev = nullptr;
    if (cudaMalloc(&dev, 300 * kHidden * 2) != cudaSuccess ||
        cudaMemcpy(dev, host.data(), host.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess) {   // MediaPlan: the rows complete (a pageable copy returns early)
        std::printf("ERROR: cudaMalloc / cudaMemcpy\n");
        return 1;
    }
    {
        const MediaSpan spans[1] = {{40, 0, 220}};
        const uint16_t* rows[1] = {dev};
        const engine::MediaPlan plan{spans, rows};
        engine::ScoreRows s0, s1;
        bool ok = c.reset() && core->score(0, x, {}, &s0, &c.err);
        const engine::Fingerprint f0 = c.fp();
        ok = ok && c.reset() && core->score(0, x, {}, {}, &s1, &c.err, &plan);
        const engine::Fingerprint f1 = c.fp();
        expect(ok, "test form: score: %s", c.err.c_str());
        expect(ok && same_scores(s0, s1), "test form: score with the span's rows differs from the plain read");
        expect(ok && f0 == f1, "test form: slot after score: %s vs %s", fp_text(f1).c_str(), fp_text(f0).c_str());
        std::printf("test form, score of 300 rows (rows 40 .. 259 staged, chunks of 64): %s\n",
                    ok && same_scores(s0, s1) && f0 == f1 ? "bit-identical" : "DIFFERENT");
        // control: the rows of the next cell (staged rows are really read)
        const uint16_t* shifted[1] = {dev + kHidden};
        const engine::MediaPlan plan2{spans, shifted};
        engine::ScoreRows s2;
        ok = c.reset() && core->score(0, x, {}, {}, &s2, &c.err, &plan2);
        expect(ok && !same_scores(s0, s2), "test form control: the next cells' rows gave the plain read's scores (%s)",
               c.err.c_str());

        // prompt reads in pieces and chunk parts against one plain read
        ok = c.reset() && c.read(x, nullptr, 0);
        const engine::Fingerprint p0 = c.fp();
        ok = ok && c.reset() && c.read(std::span(x).first(100), &plan, 1) && c.read(std::span(x).subspan(100), &plan, 1);
        const engine::Fingerprint p1 = c.fp();
        expect(ok, "test form: prompt pieces: %s", c.err.c_str());
        expect(ok && p0 == p1, "test form: prompt pieces: %s vs %s", fp_text(p1).c_str(), fp_text(p0).c_str());
        expect(core->rope_delta(0) == 0 && core->media_end(0) == 260, "test form: delta %d media end %d (want 0, 260)",
               core->rope_delta(0), core->media_end(0));
        std::printf("test form, prompt read in 2 pieces of chunk parts: %s\n", ok && p0 == p1 ? "bit-identical" : "DIFFERENT");
        // the same reads repeated give the same state (a race would not)
        int same_text = 0, same_form = 0;
        for (int k = 0; k < 8; ++k) {
            same_text += c.reset() && c.read(x, nullptr, 0) && c.fp() == p0;
            same_form += c.reset() && c.read(x, &plan, 0) && c.fp() == p0;
        }
        expect(same_text == 8 && same_form == 8, "repeated reads: text %d of 8, test form %d of 8 gave the state", same_text,
               same_form);
    }

    // --- a real grid: 50 text cells, an image of 4 x 6 merged cells at 50 .. 73, 40 text cells (D = 6 - 24 = -18)
    std::vector<int32_t> y(114);
    for (auto& t : y) t = 200 + static_cast<int32_t>(lcg(seed) % 150000u);
    for (int i = 50; i < 74; ++i) y[static_cast<size_t>(i)] = engine::kImagePad;
    std::vector<uint16_t> img(24 * kHidden);
    for (auto& v : img) {   // small values like embeddings: bf16 by truncation
        const float f = (static_cast<float>(lcg(seed) >> 8) / 16777216.0f - 0.5f) * 0.08f;
        uint32_t u;
        std::memcpy(&u, &f, 4);
        v = static_cast<uint16_t>(u >> 16);
    }
    if (cudaMemcpy(dev, img.data(), img.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("ERROR: cudaMemcpy\n");
        return 1;
    }
    {
        const MediaSpan spans[1] = {{50, 4, 6}};
        const uint16_t* rows[1] = {dev};
        const engine::MediaPlan plan{spans, rows};
        const std::span<const int32_t> ys(y);
        bool ok = c.reset() && c.read(ys, &plan, 0);
        const engine::Fingerprint whole = c.fp();
        expect(ok, "grid: whole read: %s", c.err.c_str());
        expect(core->rope_delta(0) == -18 && core->media_end(0) == 74, "grid: delta %d media end %d (want -18, 74)",
               core->rope_delta(0), core->media_end(0));
        // controls: the grid's shape (positions inside the image) and the image's rows change the state
        const MediaSpan tall[1] = {{50, 6, 4}};
        const engine::MediaPlan plan_tall{tall, rows};
        ok = c.reset() && c.read(ys, &plan_tall, 0);
        const engine::Fingerprint f_tall = c.fp();
        // (same D and rows: only the image rows' h and w differ)
        expect(ok && f_tall.kv != whole.kv, "grid control: a 6 x 4 grid left the KV cells unchanged (%s)", c.err.c_str());
        const uint16_t* other[1] = {dev + kHidden};   // rows 1 .. 24 (row 24 is stale: any values)
        const engine::MediaPlan plan_other{spans, other};
        ok = c.reset() && c.read(ys, &plan_other, 0);
        expect(ok && c.fp().gdn != whole.gdn, "grid control: other image rows left the GDN state unchanged (%s)", c.err.c_str());
        // every split point of a two-piece read against the one read
        {
            int again = 0;
            for (int k = 0; k < 8; ++k) {
                const bool k1 = c.reset() && c.read(ys, &plan, 0);
                const engine::Fingerprint f = c.fp();
                again += k1 && f == whole;
                if (!(f == whole)) std::printf("  repeat %d: %s\n", k, fp_text(f).c_str());
            }
            expect(again == 8, "grid: the one read repeated gave its state %d times of 8 (first %s)", again,
                   fp_text(whole).c_str());
            std::string bad;
            for (int sp = 1; sp < 114; ++sp) {
                const bool k = c.reset() && c.read(ys.first(static_cast<size_t>(sp)), &plan, 0) &&
                               c.read(ys.subspan(static_cast<size_t>(sp)), &plan, 0);
                if (!k || !(c.fp() == whole)) bad += std::format(" {}{}", sp, k ? "" : "(error)");
            }
            expect(bad.empty(), "grid: two pieces split at%s differ from one read", bad.c_str());
        }
        // pieces that start inside the image, right after it and one group later
        ok = c.reset();
        for (int a = 0, i = 0; ok && a < 114; ++i) {
            const int b = std::array{52, 72, 77, 114}[static_cast<size_t>(i)];
            ok = c.read(ys.subspan(static_cast<size_t>(a), static_cast<size_t>(b - a)), &plan, 1);
            a = b;
        }
        const engine::Fingerprint pieces = c.fp();
        expect(ok && pieces == whole, "grid: pieces 52/72/77: %s vs %s (%s)", fp_text(pieces).c_str(), fp_text(whole).c_str(),
               c.err.c_str());
        std::printf("grid 4 x 6, read in pieces 0-52-72-77-114 against one read: %s\n",
                    ok && pieces == whole ? "bit-identical" : "DIFFERENT");
        // windows: refused within 4 cells after the image, then from 76 on (delta -18) the NVFP4 chunks' bits
        ok = c.reset() && c.read(ys.first(72), &plan, 0);
        const bool refused = !c.windows(ys.subspan(72, 4));
        expect(ok && refused, "grid: a window at 72 (group start 72 < 74) was not refused");
        std::string why = c.err;
        const bool no_plan = !core->prompt_start(0, ys.subspan(72), &c.err, 1, nullptr);
        expect(no_plan, "grid: a read at 72 without the plan was not refused");
        ok = ok && c.read(ys.subspan(72, 4), &plan, 0) && c.windows(ys.subspan(76));
        const engine::Fingerprint win = c.fp();
        expect(ok && win == whole, "grid: chunks to 76, windows after: %s vs %s (%s)", fp_text(win).c_str(),
               fp_text(whole).c_str(), c.err.c_str());
        std::printf("grid 4 x 6, chunks to 76 then 32-row windows (delta -18) against one read: %s\n",
                    ok && win == whole ? "bit-identical" : "DIFFERENT");
        std::printf("  refusals: window \"%s\"\n", why.c_str());
        // a plan that does not fit the slot's state is refused
        const MediaSpan wrong[1] = {{52, 4, 6}};
        const engine::MediaPlan bad{wrong, rows};
        ok = c.reset() && c.read(ys.first(60), &plan, 0);
        expect(ok && !core->prompt_start(0, ys.subspan(60), &c.err, 1, &bad), "grid: a plan with another span was not refused");
        // the pads must be in the image's cells
        ok = c.reset();
        expect(ok && !core->prompt_start(0, std::span(x).first(114), &c.err, 1, &plan), "grid: an image over text ids was not refused");
    }
    cudaFree(dev);
    std::printf("%s: %d checks, %d failed\n", failed ? "FAIL" : "ok", checks, failed);
    return failed ? 1 : 0;
}
