// ngram_ssd_tests - the PLE n-gram table on the SSD (--ngram-ssd, src/engine/README "N-gram table on the SSD").
//
//   ngram_ssd_tests cpu [--model-dir DIR]
//     No GPU. Tokenizes real text (src/engine's sources), and for every token checks that the 16 rows NgramSsd::prepare
//     stages are byte for byte the rows read straight from the checkpoint file at the spec 06 4.1 row numbers. Runs
//     with a large cache (cold, then warm: all hits) and with a 64 MiB cache (many batches, evictions).
//
//   ngram_ssd_tests gpu --ssd 0|1 --out FILE [--model-dir DIR] [--drafter-dir DIR]
//     Loads the engine with the table pinned (0) or on the SSD (1), reads a ~3,000-token prompt through the prompt
//     chunks, then runs 64 greedy single-row steps. Writes the fingerprint of every step's logits row, the full
//     logits of the prompt's last position (FNV-1a over the raw floats) and the 64 tokens to FILE.
//   ngram_ssd_tests compare FILE_A FILE_B
//     PASS when both files are identical line for line (the two modes must give the same bits).
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <vector>

#include "src/engine/core.h"
#include "src/engine/ngram_ssd.h"
#include "src/kern/ple/ple.h"
#include "src/model/devdirs.h"
#include "src/model/model.h"
#include "src/text/tokenizer.h"

namespace fs = std::filesystem;
using namespace fp4;

namespace {

std::string arg(int argc, char** argv, const char* name, std::string def = {}) {
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], name) == 0) return argv[i + 1];
    return def;
}

bool read_at(const fs::path& file, uint64_t offset, void* dst, size_t bytes) {
    std::ifstream f(file, std::ios::binary);
    if (!f) return false;
    f.seekg(static_cast<std::streamoff>(offset));
    f.read(static_cast<char*>(dst), static_cast<std::streamsize>(bytes));
    return static_cast<size_t>(f.gcount()) == bytes;
}

// Real text, tokenized: the .cpp and .h files of src/engine, sorted by name (read-only; always in the tree).
bool real_tokens(const std::string& model_dir, size_t want, std::vector<int32_t>& ids) {
    text::Tokenizer tok;
    std::string err;
    if (!tok.load(model_dir, &err)) {
        std::printf("ERROR: tokenizer: %s\n", err.c_str());
        return false;
    }
    std::vector<fs::path> files;
    for (const auto& e : fs::directory_iterator(fs::path(FP4_REPO_DIR) / "src" / "engine"))
        if (e.is_regular_file() && (e.path().extension() == ".cpp" || e.path().extension() == ".h")) files.push_back(e.path());
    std::sort(files.begin(), files.end());
    for (const fs::path& p : files) {
        std::ifstream f(p, std::ios::binary);
        std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        std::vector<text::TokenId> out;
        tok.encode(s, out);
        for (auto t : out) ids.push_back(static_cast<int32_t>(t));
        if (ids.size() >= want) break;
    }
    if (ids.size() > want) ids.resize(want);
    return ids.size() == want;
}

int cpu(const std::string& model_dir) {
    auto idx = model::TensorIndex::open(model_dir);
    if (!idx) return std::printf("ERROR: %s\n", idx.error().message.c_str()), 1;
    auto cfg = model::load_text_config(fs::path(model_dir) / "config.json");
    if (!cfg) return std::printf("ERROR: %s\n", cfg.error().message.c_str()), 1;
    const std::string pre = std::format("model.language_model.layers.{}.ple.ple_embedding.", cfg->ple_layer);
    ple::Consts c{};
    auto get = [&](const std::string& name, void* dst, size_t bytes) {
        const model::TensorInfo* t = idx->find(name);
        return t && t->bytes == bytes && read_at(idx->files()[t->file], t->offset, dst, bytes);
    };
    if (!get(pre + "layer_multipliers", c.m, 24) || !get(pre + "ngram_heads_vocab_sizes", c.P, 128) ||
        !get(pre + "ngram_heads_offsets", c.O, 128))
        return std::printf("ERROR: the hash constants are not in the checkpoint\n"), 1;
    std::vector<int32_t> ids;
    if (!real_tokens(model_dir, 6000, ids)) return std::printf("ERROR: not enough text\n"), 1;
    std::vector<ple::Row> rows(ids.size());
    for (size_t j = 0; j < ids.size(); ++j) {
        const int32_t p1 = j >= 1 ? ids[j - 1] : ple::kEos, p2 = j >= 2 ? ids[j - 2] : ple::kEos;
        rows[j] = ple::Row{ids[j], p1, p2, static_cast<int32_t>(j), 0};
    }
    // The expected rows, read straight from the files (shard k = tensor shard_k, row g at k * rows_per_shard + local).
    std::vector<const model::TensorInfo*> shard(static_cast<size_t>(cfg->split_ngram_parts));
    for (int k = 0; k < cfg->split_ngram_parts; ++k)
        shard[static_cast<size_t>(k)] = idx->find(std::format("{}ngram_embedding.shard_{}.weight", pre, k));
    const uint64_t per = shard[0]->bytes / 128;
    const size_t n = rows.size();
    std::vector<uint8_t> want(n * 2048), got(n * 2048);
    {
        std::vector<std::ifstream> fh;
        for (const auto& f : idx->files()) fh.emplace_back(f, std::ios::binary);
        uint64_t g[16];
        for (size_t j = 0; j < n; ++j) {
            engine::ngram_rows(c, rows[j].id, rows[j].prev1, rows[j].prev2, g);
            for (int h = 0; h < 16; ++h) {
                const model::TensorInfo* t = shard[static_cast<size_t>(g[h] / per)];
                std::ifstream& f = fh[t->file];
                f.seekg(static_cast<std::streamoff>(t->offset + (g[h] % per) * 128));
                f.read(reinterpret_cast<char*>(&want[j * 2048 + static_cast<size_t>(h) * 128]), 128);
                if (f.gcount() != 128) return std::printf("ERROR: short read of row %llu\n", (unsigned long long)g[h]), 1;
            }
        }
    }
    int bad_runs = 0;
    auto run = [&](const char* what, engine::NgramSsd& s) {
        std::fill(got.begin(), got.end(), uint8_t{0xA5});
        auto r = s.prepare(rows.data(), static_cast<int>(n), got.data());
        engine::NgramSsdTotals t{};
        s.totals(&t);
        size_t diff = 0;
        for (size_t j = 0; j < n; ++j)
            if (std::memcmp(&got[j * 2048], &want[j * 2048], 2048)) ++diff;
        const bool ok = r.has_value() && diff == 0;
        if (!ok) ++bad_runs;
        std::printf("%-28s %s: %zu tokens, %zu differ; pages %llu, hits %llu, SSD reads %llu, %.1f ms%s%s\n", what,
                    ok ? "ok  " : "FAIL", n, diff, (unsigned long long)t.last_requested, (unsigned long long)t.last_hit,
                    (unsigned long long)t.last_reads, t.last_wait_us / 1000.0, r ? "" : " - ", r ? "" : r.error().message.c_str());
    };
    {
        auto s = engine::NgramSsd::open(*idx, *cfg, c, 1024);
        if (!s) return std::printf("ERROR: %s\n", s.error().message.c_str()), 1;
        run("1024 MiB cache, cold", **s);
        run("1024 MiB cache, warm", **s);
    }
    {
        auto s = engine::NgramSsd::open(*idx, *cfg, c, 64);
        if (!s) return std::printf("ERROR: %s\n", s.error().message.c_str()), 1;
        run("64 MiB cache (evictions)", **s);
        run("64 MiB cache, again", **s);
    }
    {   // decode-shaped calls: 16-row windows of text the cache has not seen (the second half), one call each
        auto s = engine::NgramSsd::open(*idx, *cfg, c, 1024);
        if (!s) return std::printf("ERROR: %s\n", s.error().message.c_str()), 1;
        std::vector<uint8_t> st(16 * 2048);
        if (!(*s)->prepare(rows.data(), static_cast<int>(n / 2), got.data())) return std::printf("ERROR: warm-up\n"), 1;
        std::vector<double> us;
        uint64_t reads = 0;
        const int gap_ms = std::getenv("NIBBLER_NGRAM_GAP_MS") ? std::atoi(std::getenv("NIBBLER_NGRAM_GAP_MS")) : 0;   // a GPU round between calls
        for (size_t j = n / 2; j + 16 <= n && us.size() < 150; j += 16) {
            if (gap_ms > 0) {   // spin like the launch thread waiting for the done word
                const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(gap_ms);
                while (std::chrono::steady_clock::now() < until) {}
            }
            if (!(*s)->prepare(rows.data() + j, 16, st.data())) return std::printf("ERROR: window\n"), 1;
            engine::NgramSsdTotals t{};
            (*s)->totals(&t);
            us.push_back(static_cast<double>(t.last_wait_us));
            reads += t.last_reads;
        }
        std::sort(us.begin(), us.end());
        std::printf("16-row windows (decode shape): %zu calls, %.1f SSD reads each, median %.0f us, p90 %.0f us, max %.0f us\n",
                    us.size(), static_cast<double>(reads) / us.size(), us[us.size() / 2], us[us.size() * 9 / 10], us.back());
    }
    std::printf("RESULT %s\n", bad_runs ? "FAIL" : "PASS");
    return bad_runs ? 1 : 0;
}

uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const auto* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

int gpu(int argc, char** argv, const std::string& model_dir) {
    const std::string out = arg(argc, argv, "--out");
    const int ssd = std::atoi(arg(argc, argv, "--ssd", "-1").c_str());
    if (out.empty() || (ssd != 0 && ssd != 1)) return std::printf("usage: gpu --ssd 0|1 --out FILE\n"), 2;
    std::vector<int32_t> ids;
    if (!real_tokens(model_dir, 3000, ids)) return std::printf("ERROR: not enough text\n"), 1;
    engine::CoreOptions o;
    o.model_dir = model_dir;
    o.drafter_dir = arg(argc, argv, "--drafter-dir", model::dev_drafter_dir());
    o.slots = 1;
    o.max_context = 4096;
    o.kv_gib = 1.0;
    o.test_hooks = true;
    o.head_exact = true;   // whole logits rows exact, so they can be compared bit for bit
    o.verbose = false;
    o.ngram_ssd = ssd == 1;
    engine::Core::pin_launch_thread();
    std::string err;
    auto core = engine::Core::open(o, &err);
    if (!core) return std::printf("ERROR: %s\n", err.c_str()), 1;
    std::FILE* f = std::fopen(out.c_str(), "wb");
    if (!f) return std::printf("ERROR: cannot write %s\n", out.c_str()), 1;
    const auto prompt = std::span<const int32_t>(ids.data(), ids.size() - 1);
    if (!core->prompt(0, prompt, nullptr, &err)) return std::printf("ERROR: prompt: %s\n", err.c_str()), 1;
    std::vector<float> logits(engine::kVocab);
    int token = ids.back();
    std::vector<int> made;
    for (int i = 0; i < 64; ++i) {
        engine::StepResult r{};
        if (!core->step(0, token, true, &r, &err)) return std::printf("ERROR: step %d: %s\n", i, err.c_str()), 1;
        uint64_t h = 0;
        if (!core->logits_hash(0, &h, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
        if (i == 0) {
            if (!core->read_logits(logits.data(), &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
            std::fprintf(f, "prompt-last logits fnv %016llx\n", (unsigned long long)fnv(logits.data(), logits.size() * 4));
        }
        std::fprintf(f, "step %2d token %6d argmax %6d logits %016llx\n", i, token, r.argmax, (unsigned long long)h);
        token = r.argmax;
        made.push_back(token);
    }
    std::fclose(f);
    uint64_t req = 0, hit = 0, reads = 0, us = 0;
    core->ngram_totals(&req, &hit, &reads, &us);
    std::printf("%s: %zu prompt tokens, 64 steps; n-gram pages %llu, hits %llu, SSD reads %llu, staging %.1f ms\n",
                ssd ? "SSD" : "pinned", prompt.size(), (unsigned long long)req, (unsigned long long)hit, (unsigned long long)reads,
                us / 1000.0);
    std::printf("tokens:");
    for (int t : made) std::printf(" %d", t);
    std::printf("\nwrote %s\n", out.c_str());
    return 0;
}

int compare(const std::string& a, const std::string& b) {
    std::ifstream fa(a), fb(b);
    if (!fa || !fb) return std::printf("ERROR: cannot read %s or %s\n", a.c_str(), b.c_str()), 1;
    std::string la, lb;
    int n = 0, bad = 0;
    while (true) {
        const bool ga = static_cast<bool>(std::getline(fa, la)), gb = static_cast<bool>(std::getline(fb, lb));
        if (!ga && !gb) break;
        ++n;
        if (ga != gb || la != lb) {
            if (bad++ < 5) std::printf("line %d differs:\n  %s\n  %s\n", n, la.c_str(), lb.c_str());
        }
    }
    std::printf("%d lines, %d differ\nRESULT %s\n", n, bad, bad || n < 65 ? "FAIL" : "PASS");
    return bad || n < 65 ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    const std::string model_dir = arg(argc, argv, "--model-dir", model::dev_model_dir());
    if (mode == "cpu") return cpu(model_dir);
    if (mode == "gpu") return gpu(argc, argv, model_dir);
    if (mode == "compare" && argc >= 4) return compare(argv[2], argv[3]);
    std::printf("usage: ngram_ssd_tests cpu|gpu|compare ... (see the file's header)\n");
    return 2;
}
