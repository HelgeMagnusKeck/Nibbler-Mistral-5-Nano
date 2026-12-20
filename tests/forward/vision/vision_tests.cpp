// vision_tests.cpp - the engine's image path (docs/design/vision.md section 7) against itself and against the numpy
// reference with images (tools/ref/vision_fixtures.py: tests/forward/fixtures/vision*.safetensors).
//
//   vision_tests t2                  T2 injection identity: 300 ids of copy/01 read plainly and through a test-form span
//                                    (cell 40, gh = 0, 220 rows = their own embed_tokens rows) in 64-row chunks, whole
//                                    and in chunk parts: the slot's state (fingerprints), the logits rows of the last
//                                    prompt token and 32 greedy tokens, and score mode at every row: equal bit for bit
//   vision_tests ref [short|long]    T5: the reference fixtures (an image of stand-in rows, three-axis positions, PLE on
//                    [chunk=N]       the pad id) in score mode with the reference's routing forced: per cell the log-
//                                    probabilities of the reference's 256 most likely ids, KL over {those, rest}, top-1
//                                    (then free routing, reported only); the short one also reads its last 8 cells
//                                    through decode windows after the image (streams, logits, routing; the slot's rope
//                                    delta). Stage 1 (exact head), chunks of N rows (64)
//   vision_tests cache               T6: the conversation cache with images through engine::Batch: two images of one
//                                    size do not share KV past the first; the same image resent (and a second turn)
//                                    reuses it; a restart point 2 or 3 cells after an image (group start inside it or
//                                    not); every cached run against a fresh read: tokens, state, head results bit for bit
//
// Flags: --model-dir DIR, --drafter-dir DIR (default NIBBLER_MODELS\qwen4-nvfp4 and \dflash2, src/model/devdirs.h).
// Each mode loads the model once. Run through tools\gpu.ps1. Exit 0 = pass.
#ifdef _WIN32
#include <windows.h>
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "src/engine/batch.h"
#include "src/engine/cache.h"
#include "src/engine/core.h"
#include "src/engine/mrope.h"
#include "src/json/json.h"
#include "src/model/devdirs.h"
#include "src/text/tokenizer.h"
#include "tests/forward/common.h"

using namespace fp4;
using namespace fp4::ftest;
using Clock = std::chrono::steady_clock;

namespace {

constexpr int kH = 2048, kK = engine::kScoreTop, kE = engine::kLayers * 8;
constexpr int32_t kImStart = 248045, kImEnd = 248046, kVisionStart = 248053, kVisionEnd = 248054;

double since_s(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

struct Args {
    std::string model_dir = model::dev_model_dir(), drafter_dir = model::dev_drafter_dir();
    int chunk = 64;
    std::vector<std::string> rest;
};

// A safetensors file of the reference (F32 / I32 / BF16 tensors).
struct Tensors {
    std::string raw;
    std::map<std::string, std::pair<size_t, std::vector<int64_t>>> at;   // name -> (offset into raw, shape)
    bool open(const std::string& path) {
        if (!read_file(path, raw) || raw.size() < 8) return false;
        uint64_t n = 0;
        std::memcpy(&n, raw.data(), 8);
        json::Document d;
        if (!d.parse(std::string_view(raw).substr(8, n))) return false;
        for (const json::Member& m : d.root().members()) {
            if (m.key == "__metadata__") continue;
            std::vector<int64_t> shape;
            for (const json::Value& s : m.value["shape"].items()) shape.push_back(s.as_int64());
            at[std::string(m.key)] = {8 + n + static_cast<size_t>(m.value["data_offsets"][0].as_int64()), shape};
        }
        return true;
    }
    bool has(const std::string& name) const { return at.contains(name); }
    template <class T>
    const T* get(const std::string& name) const {
        auto it = at.find(name);
        return it == at.end() ? nullptr : reinterpret_cast<const T*>(raw.data() + it->second.first);
    }
    int64_t dim(const std::string& name, int i) const { return at.at(name).second.at(static_cast<size_t>(i)); }
};

// Image rows in device memory (the tower's output would live there), BF16 [rows][2048].
struct DeviceRows {
    uint16_t* p = nullptr;
    DeviceRows() = default;
    DeviceRows(const DeviceRows&) = delete;
    DeviceRows& operator=(const DeviceRows&) = delete;
    ~DeviceRows() {
        if (p) cudaFree(p);
    }
    bool upload(const uint16_t* host, size_t rows) {
        const size_t bytes = rows * kH * 2;
        if (cudaMalloc(reinterpret_cast<void**>(&p), bytes) != cudaSuccess) return false;
        // a copy from pageable memory may return before it lands; the engine's non-blocking stream would then read
        // stale rows (MediaRows: complete before submit)
        return cudaMemcpy(p, host, bytes, cudaMemcpyHostToDevice) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
    }
};

std::string fixture_path(const char* name) { return std::string(FP4_REPO_DIR) + "/tests/forward/fixtures/" + name; }

std::unique_ptr<engine::Core> open_core(const Args& a, engine::CoreOptions o) {
    o.model_dir = a.model_dir;
    o.drafter_dir = a.drafter_dir;
    o.verbose = false;
    std::string err;
    engine::Core::pin_launch_thread();
    const auto t = Clock::now();
    auto core = engine::Core::open(o, &err);
    if (!core) {
        std::printf("ERROR: %s\n(model %s: pass --model-dir / --drafter-dir)\n", err.c_str(), a.model_dir.c_str());
        return core;
    }
    std::printf("precision: %s; engine ready in %.1f s (load %.1f s); prompt chunks of %d rows\n",
                engine::stage_name(core->stage2()).c_str(), since_s(t), core->load_seconds(), core->prompt_chunk());
    return core;
}

double rel_l2(const float* a, const float* ref, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(a[i]) - ref[i];
        num += d * d, den += static_cast<double>(ref[i]) * ref[i];
    }
    return std::sqrt(num / std::max(den, 1e-300));
}

int argmax(const float* z, int n) {
    int b = 0;
    for (int i = 1; i < n; ++i)
        if (z[i] > z[b]) b = i;
    return b;
}

bool same_bits(const void* a, const void* b, size_t bytes) { return std::memcmp(a, b, bytes) == 0; }

// Reads `ids` into a freshly reset slot: plainly (plan null, parts < 0: Core::prompt) or through prompt_start /
// prompt_run (parts 0: whole chunks, 1: one chunk part per call).
bool read_prompt(engine::Core& core, std::span<const int32_t> ids, const engine::MediaPlan* plan, int parts, std::string* err) {
    if (!core.reset(0, err)) return false;
    if (parts < 0) return core.prompt(0, ids, {}, err);
    if (!core.prompt_start(0, ids, err, -1, plan)) return false;
    for (bool fin = false; !fin;) {
        int read = 0;
        if (!core.prompt_run(parts, &read, &fin, err)) return false;
    }
    return true;
}

// ------------------------------------------------------------------------------------------------ T2

struct Continuation {
    engine::Fingerprint fp;
    std::vector<int32_t> tokens;
    std::vector<float> logits;   // [steps][kVocab]
};

// The last prompt id and `steps` greedy tokens after the read, one step each, keeping every logits row.
bool continue_greedy(engine::Core& core, int32_t last, int steps, Continuation& c, std::string* err) {
    if (!core.fingerprint(0, &c.fp, err)) return false;
    c.logits.assign(static_cast<size_t>(steps + 1) * engine::kVocab, 0.f);
    int32_t t = last;
    for (int s = 0; s <= steps; ++s) {
        engine::StepResult r;
        if (!core.step(0, t, true, &r, err) ||
            !core.read_logits(c.logits.data() + static_cast<size_t>(s) * engine::kVocab, err))
            return false;
        t = r.argmax;
        c.tokens.push_back(t);
    }
    return true;
}

int run_t2(const Args& a) {
    Tensors fx;
    if (!fx.open(fixture_path("vision_t2.safetensors"))) {
        std::printf("ERROR: tests/forward/fixtures/vision_t2.safetensors missing (tools/ref/vision_fixtures.py t2)\n");
        return 1;
    }
    const int T = static_cast<int>(fx.dim("token_ids", 0));
    const std::span<const int32_t> ids(fx.get<int32_t>("token_ids"), static_cast<size_t>(T));
    const int32_t* sp = fx.get<int32_t>("spans");
    const engine::MediaSpan span{sp[0], sp[1], sp[2]};
    if (span.gh != 0 || fx.dim("rows", 0) != engine::span_rows(span)) {
        std::printf("ERROR: vision_t2: expected one test-form span (gh = 0) with its rows\n");
        return 1;
    }
    engine::CoreOptions o;
    o.slots = 1;
    o.max_context = 4096;
    o.kv_gib = 0.5;
    o.test_hooks = true;
    o.score = true;
    o.chunk_parts = true;
    o.prompt_chunk = 64;     // the span (cells 40..259) crosses four chunk boundaries
    o.prompt_k8 = 0;
    auto core = open_core(a, o);
    if (!core) return 1;
    DeviceRows rows;
    if (!rows.upload(fx.get<uint16_t>("rows"), static_cast<size_t>(engine::span_rows(span)))) {
        std::printf("ERROR: uploading the rows\n");
        return 1;
    }
    const uint16_t* rp = rows.p;
    const engine::MediaPlan plan{std::span(&span, 1), std::span(&rp, 1)};
    std::printf("T2: %d ids of copy/01; test-form span at cells %d..%d (their own embed_tokens rows, %d-row chunks)\n", T,
                span.cell, engine::span_end(span) - 1, core->prompt_chunk());
    Checks ck;
    std::string err;
    constexpr int kSteps = 32;
    const auto body = ids.first(static_cast<size_t>(T - 1));
    Continuation ref;
    if (!read_prompt(*core, body, nullptr, -1, &err) || !continue_greedy(*core, ids[static_cast<size_t>(T - 1)], kSteps, ref, &err))
        return std::printf("ERROR: %s\n", err.c_str()), 1;
    struct Variant {
        const char* name;
        const engine::MediaPlan* plan;
        int parts;
    };
    const Variant vars[] = {{"plain, prompt_start + whole chunks (control)", nullptr, 0},
                            {"span, whole chunks", &plan, 0},
                            {"span, one chunk part per call", &plan, 1}};
    for (const Variant& v : vars) {
        Continuation c;
        if (!read_prompt(*core, body, v.plan, v.parts, &err) ||
            !continue_greedy(*core, ids[static_cast<size_t>(T - 1)], kSteps, c, &err))
            return std::printf("ERROR: %s: %s\n", v.name, err.c_str()), 1;
        int rows_equal = 0;
        for (int s = 0; s <= kSteps; ++s)
            rows_equal += same_bits(c.logits.data() + static_cast<size_t>(s) * engine::kVocab,
                                    ref.logits.data() + static_cast<size_t>(s) * engine::kVocab, engine::kVocab * 4);
        const bool fp_ok = c.fp == ref.fp, tok_ok = c.tokens == ref.tokens;
        std::printf("  %-46s state %s, %d greedy tokens %s, logits rows equal %d/%d\n", v.name, fp_ok ? "equal" : "DIFFERS",
                    kSteps, tok_ok ? "equal" : "DIFFER", rows_equal, kSteps + 1);
        ck.expect(fp_ok, "%s: state after the read differs (gdn %016llx/%016llx kv %016llx/%016llx ring %016llx/%016llx)",
                  v.name, static_cast<unsigned long long>(c.fp.gdn), static_cast<unsigned long long>(ref.fp.gdn),
                  static_cast<unsigned long long>(c.fp.kv), static_cast<unsigned long long>(ref.fp.kv),
                  static_cast<unsigned long long>(c.fp.ring), static_cast<unsigned long long>(ref.fp.ring));
        ck.expect(tok_ok, "%s: greedy tokens differ", v.name);
        ck.expect(rows_equal == kSteps + 1, "%s: %d of %d logits rows differ", v.name, kSteps + 1 - rows_equal, kSteps + 1);
        ck.expect(core->rope_delta(0) == 0, "%s: rope delta %d after a test-form span, expected 0", v.name, core->rope_delta(0));
    }
    // score mode: every row's head result, the span's rows included
    engine::ScoreRows s0, s1;
    if (!core->reset(0, &err) || !core->score(0, ids, {}, {}, &s0, &err) || !core->reset(0, &err) ||
        !core->score(0, ids, {}, {}, &s1, &err, &plan))
        return std::printf("ERROR: score: %s\n", err.c_str()), 1;
    const bool sc_ok = s0.top_id == s1.top_id && same_bits(s0.top_lp.data(), s1.top_lp.data(), s0.top_lp.size() * 4) &&
                       same_bits(s0.rest.data(), s1.rest.data(), s0.rest.size() * 4) &&
                       same_bits(s0.next_lp.data(), s1.next_lp.data(), s0.next_lp.size() * 4) && s0.experts == s1.experts;
    std::printf("  %-46s top-%d ids, log-probabilities, rest, next-token log p, routing of all %d rows: %s\n",
                "score mode, span vs plain", kK, T, sc_ok ? "equal" : "DIFFER");
    ck.expect(sc_ok, "score mode: the span's read differs from the plain read");
    std::printf("%d checks passed, %d failed\nRESULT %s\n", ck.passed, ck.failed, ck.failed ? "FAIL" : "PASS");
    return ck.failed ? 1 : 0;
}

// ------------------------------------------------------------------------------------------------ T5

// All with the reference's routing forced. KL is over {the reference's 256 ids, rest}, per cell.
//
// Text before the first image: the bounds of tests/forward ref_match (forward_tests.cpp): KL max 0.15 per cell and
// mean 0.03 (its free-routing bounds), top-1 where the reference's margin is >= 0.1.
//
// Image rows and the text after an image (to the end of the fixture, the decode windows included): judged as
// aggregates against the A1 reference with BF16 K/V (the fixture's a1_*: vision_fixtures.py a1), because single cells
// there are chaotic. The engine holds rotated K and V as BF16 in its KV cells; image rows amplify that rounding (adding
// it alone to the A1 reference moves `vision` cell 87 from KL 7.3e-4 to 6.5e-3 and window cell 292 from logits 0.049
// to 0.178), and which cells come out worst depends on the realization, not on the precision (stochastic instead of
// nearest BF16: cell 87 9.2e-3, cell 292 0.053; the engine with rows moved by one BF16 step: cell 87 KL 0.20 apart).
// - KL mean per region <= kKlMeanRatio x the A1 reference's mean over the same cells; in the windows the mean over
//   their cells of logits max |d| <= kLogitMeanRatio (= its square root: KL is quadratic in logits) x the A1
//   reference's. kKlMeanRatio = 6: twice the largest engine / A1 ratio measured (3.07), for the spread between equally
//   precise realizations (1.2x on the image rows' mean between nearest and stochastic BF16 K/V; 1.5x on the windows'
//   logits, 2.3x in KL). Engine stage 1 / A1 with BF16 K/V, 2026-12-11: `vision` before / image / after the image
//   1.33 / 3.07 / 1.97, windows 1.74 (logits); `vision_long` 1.17 / 0.51 / 0.80, cells >= 2051 0.77; the text
//   fixtures of forward_tests ref (A1 there without BF16 K/V) KL 0.98 and 0.49, logits 1.05 and 0.99.
// - per cell, loose, between the noise measured there and the mistakes this must catch: KL <= kKlMaxLoose below cell
//   2051 (noise: 0.20 and 0.18 when the rows move one BF16 step, 0.16 the A1 reference itself at cell 97 of
//   `vision_long`, 0.15 the engine with 8-bit K/V; mistakes: 0.76-7.9, spec 16 8), logits max |d| <= kLogitLoose in the
//   windows (noise: 0.30 engine, 0.39 8-bit K/V, 0.44 rows moved; mistakes: whole units), top-1 at text cells where
//   the reference's margin >= 2 kLogitLoose (two ids that may each move kLogitLoose), the count at margin >= 0.1
//   printed; windows' streams rel. L2 <= 2e-2 per layer as in ref_match.
// What they catch, emulated on the A1 reference of `vision` (scratch runs of vision_fixtures.py spread with the
// mistake): h and w swapped on the image rows: KL mean 27x (image rows) and 25x (after) the A1 reference's, windows
// 2.7x, while no single cell reaches the loose bounds (KL <= 0.089, logits <= 0.36); the rope delta forgotten after
// the image: 636x after the image, KL 2.6 at cell 132, windows 0.65 and 4.1x; on `vision_long` h and w swapped: 60x on
// the image rows, KL 5.4 at cell 208. The engine with h and w swapped: docs/design/vision.md 7 (T5).
// Everywhere: the largest log-probability difference over the 256 ids is printed, not bounded (the A1 reference
// reaches 0.46 on `vision`, 2.97 on `vision_long`); KL max per cell only below cell 2051: from there the indexer
// picks 512 groups, a choice not forced that flips on near-ties like routing (A1: KL 0.42 at cell 2175 of
// `vision_long`), the region mean holds; top-1 only at text cells: the prediction at a pad cell is never used (the
// next id is the next pad), KL covers those rows.
constexpr double kStreamRel = 2e-2, kMarginTop1 = 0.1, kKlMax = 0.15, kKlMean = 0.03;
constexpr double kKlMeanRatio = 6.0, kKlMaxLoose = 0.4, kLogitLoose = 0.6;
const double kLogitMeanRatio = std::sqrt(kKlMeanRatio);
constexpr int kSelectFrom = 2051;   // the first cell whose attention reads only the indexer's chosen groups

struct Fixture {
    std::string name;
    Tensors t;
    int T = 0;
    std::span<const int32_t> ids;
    std::vector<engine::MediaSpan> spans;
    std::vector<const uint16_t*> rows;          // device, per span
    DeviceRows dev;
    std::vector<uint8_t> force;                 // [T][40][8]
    std::span<const int32_t> top_id;            // [T][256]
    const float* top_lp = nullptr;              // [T][256]
    const float* rest = nullptr;                // [T]
    std::vector<double> a1_kl;                  // [T] the A1 reference's KL from the exact one (a1_lp, a1_rest)
    const float* a1_logits_d = nullptr;         // [P] its logits max |d| at the dumped cells
    int delta = 0;
    engine::MediaPlan plan() const { return {spans, rows}; }
};

// KL over {the reference's 256 ids, rest} of a distribution given at those ids (lp, its rest) from the reference's.
double kl_top(const float* lr, double rr, const float* lp, double rest) {
    double kl = 0;
    for (int k = 0; k < kK; ++k) kl += std::exp(static_cast<double>(lr[k])) * (static_cast<double>(lr[k]) - lp[k]);
    if (rr > 0) kl += rr * (std::log(rr) - std::log(std::max(rest, 1e-30)));
    return kl;
}

bool load_fixture(const char* name, Fixture& f) {
    f.name = name;
    if (!f.t.open(fixture_path((std::string(name) + ".safetensors").c_str()))) {
        std::printf("ERROR: tests/forward/fixtures/%s.safetensors missing (tools/ref/vision_fixtures.py %s)\n", name, name);
        return false;
    }
    for (const char* k : {"token_ids", "spans", "rows", "experts", "top_id", "top_lp", "rest", "rope_delta"})
        if (!f.t.has(k)) return std::printf("ERROR: %s: no tensor %s\n", name, k), false;
    f.T = static_cast<int>(f.t.dim("token_ids", 0));
    f.ids = {f.t.get<int32_t>("token_ids"), static_cast<size_t>(f.T)};
    const int S = static_cast<int>(f.t.dim("spans", 0));
    const int32_t* sp = f.t.get<int32_t>("spans");
    size_t total = 0;
    for (int s = 0; s < S; ++s) {
        f.spans.push_back({sp[3 * s], sp[3 * s + 1], sp[3 * s + 2]});
        total += static_cast<size_t>(engine::span_rows(f.spans.back()));
    }
    if (static_cast<size_t>(f.t.dim("rows", 0)) != total || f.t.dim("experts", 0) != f.T || f.t.dim("top_id", 1) != kK)
        return std::printf("ERROR: %s: inconsistent shapes\n", name), false;
    if (!f.dev.upload(f.t.get<uint16_t>("rows"), total)) return std::printf("ERROR: uploading the rows\n"), false;
    size_t off = 0;
    for (const auto& s : f.spans) f.rows.push_back(f.dev.p + off * kH), off += static_cast<size_t>(engine::span_rows(s));
    const int32_t* ex = f.t.get<int32_t>("experts");
    f.force.resize(static_cast<size_t>(f.T) * kE);
    for (size_t i = 0; i < f.force.size(); ++i) f.force[i] = static_cast<uint8_t>(ex[i]);
    f.top_id = {f.t.get<int32_t>("top_id"), static_cast<size_t>(f.T) * kK};
    f.top_lp = f.t.get<float>("top_lp");
    f.rest = f.t.get<float>("rest");
    f.delta = f.t.get<int32_t>("rope_delta")[0];
    if (!f.t.has("a1_lp") || !f.t.has("a1_rest") || (f.t.has("positions") && !f.t.has("a1_logits_d")))
        return std::printf("ERROR: %s: no A1 reference (a1_*): tools/ref/vision_fixtures.py a1 %s\n", name, name), false;
    const float* a1 = f.t.get<float>("a1_lp");
    const float* a1r = f.t.get<float>("a1_rest");
    for (int i = 0; i < f.T; ++i) {
        const size_t o = static_cast<size_t>(i) * kK;
        f.a1_kl.push_back(kl_top(f.top_lp + o, f.rest[i], a1 + o, a1r[i]));
    }
    f.a1_logits_d = f.t.get<float>("a1_logits_d");
    return true;
}

struct Region {
    const char* name;
    int c0, c1;
    enum Kind { kText, kRel, kShow } kind = kText;          // text before an image (ref_match bounds), image rows or
                                                             // after an image (against the A1 reference), printed only
    int n = 0, top_n = 0, top_ok = 0;                        // top-1 at margin >= kMarginTop1 (text and pad cells)
    double kl_max = 0, kl_sum = 0, dlp_max = 0, dlp_p = 0;   // dlp_p: the reference's p of that id
    double kl_max_lo = 0;                                    // over its cells below kSelectFrom: the bounded one
    double a1_sum = 0;                                       // the A1 reference's KL over the same cells
    int dlp_at = -1, kl_at = -1, kl_at_lo = -1;
};

bool in_media(const Fixture& f, int cell) {
    for (const engine::MediaSpan& s : f.spans)
        if (cell >= s.cell && cell < engine::span_end(s)) return true;
    return false;
}

// The top-1 margin a text cell is checked at: after an image the loose per-cell bound (two ids kLogitLoose apart).
double top1_margin(const Fixture& f, int cell) { return cell >= f.spans.front().cell ? 2 * kLogitLoose : kMarginTop1; }
struct CellScore {
    int cell;
    double kl, dlp, p;   // p: the reference's probability of the id with the largest log-probability difference
};

// Score rows [0, n) of `out` against the fixture: per cell KL over {the reference's 256 ids, rest}, the largest log-
// probability difference over those ids, top-1 where the reference is decided.
void compare_scores(const Fixture& f, const engine::ScoreRows& out, int n, std::vector<Region>& regs, bool forced,
                    Checks& ck, std::vector<CellScore>* cells = nullptr) {
    for (int i = 0; i < n; ++i) {
        const float* lr = f.top_lp + static_cast<size_t>(i) * kK;
        const float* le = out.gather_lp.data() + static_cast<size_t>(i) * kK;
        double dlp = 0, dlp_p = 0;
        for (int k = 0; k < kK; ++k)
            if (const double d = std::fabs(static_cast<double>(le[k]) - lr[k]); d > dlp) dlp = d, dlp_p = std::exp(static_cast<double>(lr[k]));
        const double kl = kl_top(lr, f.rest[i], le, out.gather_rest[static_cast<size_t>(i)]);
        const double margin = static_cast<double>(lr[0]) - lr[1];
        if (cells) cells->push_back({i, kl, dlp, dlp_p});
        const int ref_top = f.top_id[static_cast<size_t>(i) * kK], eng_top = out.top_id[static_cast<size_t>(i) * kK];
        for (Region& r : regs) {
            if (i < r.c0 || i >= r.c1) continue;
            ++r.n, r.kl_sum += kl, r.a1_sum += f.a1_kl[static_cast<size_t>(i)];
            if (kl > r.kl_max) r.kl_max = kl, r.kl_at = i;
            if (i < kSelectFrom && kl > r.kl_max_lo) r.kl_max_lo = kl, r.kl_at_lo = i;
            if (dlp > r.dlp_max) r.dlp_max = dlp, r.dlp_at = i, r.dlp_p = dlp_p;
            if (margin >= kMarginTop1) ++r.top_n, r.top_ok += ref_top == eng_top;
        }
        if (margin >= top1_margin(f, i) && forced && !in_media(f, i))
            ck.expect(ref_top == eng_top, "%s forced cell %d: top-1 %d, reference %d (margin %.3f)", f.name.c_str(), i,
                      eng_top, ref_top, margin);
        else if (margin >= kMarginTop1 && !forced)
            ck.failed += ref_top != eng_top;   // free routing: counted, not printed
    }
}

void print_regions(const std::vector<Region>& regs, bool forced) {
    for (const Region& r : regs) {
        if (!r.n) continue;
        std::printf("    %-28s %4d cells: KL max %.2e (cell %d) mean %.2e; log p max |d| %.4f (cell %d, an id of p %.1e); "
                    "top-1 %d/%d\n",
                    r.name, r.n, r.kl_max, r.kl_at, r.kl_sum / r.n, r.dlp_max, r.dlp_at, r.dlp_p, r.top_ok, r.top_n);
        if (forced)
            std::printf("    %-28s KL mean = %.2f x the A1 reference's %.2e\n", "", r.kl_sum / std::max(r.a1_sum, 1e-300),
                        r.a1_sum / r.n);
    }
}

// The cells that decide the bounds, to read against `vision_fixtures.py spread` (the reference's own A1 spread).
void print_worst(std::vector<CellScore> cells) {
    std::ranges::sort(cells, [](const CellScore& x, const CellScore& y) { return x.dlp > y.dlp; });
    std::printf("    largest log p differences:");
    for (size_t k = 0; k < cells.size() && k < 10; ++k)
        std::printf("%s cell %d %.3f (p %.1e)", k ? "," : "", cells[k].cell, cells[k].dlp, cells[k].p);
    std::ranges::sort(cells, [](const CellScore& x, const CellScore& y) { return x.kl > y.kl; });
    std::printf("\n    largest KL:");
    for (size_t k = 0; k < cells.size() && k < 10; ++k)
        std::printf("%s cell %d %.1e", k ? "," : "", cells[k].cell, cells[k].kl);
    std::printf("\n");
}

int run_ref(const Args& a) {
    std::vector<const char*> names;
    for (const auto& r : a.rest)
        if (r == "short") names.push_back("vision");
        else if (r == "long") names.push_back("vision_long");
    if (names.empty()) names = {"vision", "vision_long"};
    engine::CoreOptions o;
    o.slots = 1;
    o.max_context = 4096;
    o.kv_gib = 0.5;
    o.debug = true;          // step_debug for the windows after the image
    o.score = true;
    o.stage2 = 0;            // stage 1: the exact BF16 head, so the numbers measure the forward alone (the default
                             // stage-2 head gave the same numbers on `vision`, 2026-12-11)
    o.prompt_chunk = a.chunk;
    o.prompt_k8 = 0;
    auto core = open_core(a, o);
    if (!core) return 1;
    Checks ck;
    std::string err;
    std::vector<float> logits(engine::kVocab);
    for (const char* name : names) {
        Fixture f;
        if (!load_fixture(name, f)) return 1;
        const engine::MediaPlan plan = f.plan();
        const engine::MediaSpan& s0 = f.spans.front();
        const int img0 = s0.cell, img1 = engine::span_end(f.spans.back());
        std::printf("\n%s: %d cells, %zu image(s), the first %d x %d at cells %d..%d, rope delta %d\n", name, f.T,
                    f.spans.size(), s0.gh, s0.gw, img0, engine::span_end(s0) - 1, f.delta);
        auto regions = [&] {
            std::vector<Region> r{{"before the image", 0, img0, Region::kText},
                                  {"image rows", img0, img1, Region::kRel},
                                  {"after the image", img1, f.T, Region::kRel}};
            if (f.T > 2051) r.push_back({"cells >= 2051 (selection)", 2051, f.T, Region::kRel});
            r.push_back({"all", 0, f.T, Region::kShow});
            return r;
        };
        for (int mode = 0; mode < 2; ++mode) {
            const bool forced = mode == 0;
            engine::ScoreRows out;
            const auto t0 = Clock::now();
            if (!core->reset(0, &err) ||
                !core->score(0, f.ids, f.top_id, forced ? std::span<const uint8_t>(f.force) : std::span<const uint8_t>{}, &out,
                             &err, &plan))
                return std::printf("ERROR: score: %s\n", err.c_str()), 1;
            std::printf("  score mode, %s routing (%.2f s):\n", forced ? "FORCED" : "free", since_s(t0));
            std::vector<Region> regs = regions();
            Checks report;   // free routing: reported only (below)
            std::vector<CellScore> cells;
            compare_scores(f, out, f.T, regs, forced, forced ? ck : report, &cells);
            print_regions(regs, forced);
            if (forced) print_worst(std::move(cells));
            if (!forced) {
                // Routing flips on near-ties under A1 rounding and carries on (tools/ref/README "spread"): the A1
                // reference with its own routing lies as far from the exact one as the engine does (`vision_long`: KL
                // max 18.6, top-1 2298/2572; engine 24.4, 2275/2572), text before the image included. The design's T5
                // is the forced run; this one is for the eye.
                std::printf("    (free routing: no bounds; top-1 other than the reference's where it is decided: %d cells)\n",
                            report.failed);
                continue;
            }
            // per region, so 184 text cells cannot dilute a mean the image's 64 rows push up
            for (const Region& r : regs) {
                if (!r.n || r.kind == Region::kShow) continue;
                const bool text = r.kind == Region::kText;
                const double kl_max = text ? kKlMax : kKlMaxLoose;
                if (r.kl_at_lo >= 0)
                    ck.expect(r.kl_max_lo <= kl_max, "%s forced, %s: KL max %.3e > %.2f (cell %d)", name, r.name, r.kl_max_lo,
                              kl_max, r.kl_at_lo);
                if (text)
                    ck.expect(r.kl_sum / r.n <= kKlMean, "%s forced, %s: KL mean %.3e > %.2f", name, r.name, r.kl_sum / r.n,
                              kKlMean);
                else
                    ck.expect(r.kl_sum <= kKlMeanRatio * r.a1_sum, "%s forced, %s: KL mean %.3e = %.2f x the A1 reference's "
                              "%.3e > %.1f x", name, r.name, r.kl_sum / r.n, r.kl_sum / std::max(r.a1_sum, 1e-300),
                              r.a1_sum / r.n, kKlMeanRatio);
            }
            {
                int diff = 0;
                for (size_t i = 0; i < f.force.size(); ++i) diff += out.experts[i] != f.force[i];
                ck.expect(diff == 0, "%s: forced routing not followed at %d choices", name, diff);
                ck.expect(core->rope_delta(0) == f.delta, "%s: the slot's rope delta %d after the read, reference %d", name,
                          core->rope_delta(0), f.delta);
            }
        }
        if (!f.t.has("positions")) continue;
        // decode windows after the image: the prefix in score mode (forced), then one debug pass per cell (forced)
        const int P = static_cast<int>(f.t.dim("positions", 0));
        const int32_t* pos = f.t.get<int32_t>("positions");
        const int first = pos[0];
        if (pos[P - 1] != f.T - 1 || first != f.T - P) return std::printf("ERROR: %s: dumped cells must end the prompt\n", name), 1;
        engine::ScoreRows pre;
        if (!core->reset(0, &err) ||
            !core->score(0, f.ids.first(static_cast<size_t>(first)), f.top_id.first(static_cast<size_t>(first) * kK),
                         std::span<const uint8_t>(f.force).first(static_cast<size_t>(first) * kE), &pre, &err, &plan))
            return std::printf("ERROR: score: %s\n", err.c_str()), 1;
        std::printf("  decode windows at cells %d..%d after the prefix's read (forced routing): slot rope delta %d, media "
                    "end %d\n",
                    first, f.T - 1, core->rope_delta(0), core->media_end(0));
        ck.expect(core->rope_delta(0) == f.delta, "%s: rope delta %d after the prefix, reference %d", name, core->rope_delta(0),
                  f.delta);
        const float* streams = f.t.get<float>("streams");
        const float* lref = f.t.get<float>("logits");
        const float* href = f.t.get<float>("h");
        const int32_t* experts = f.t.get<int32_t>("experts");
        double worst_stream = 0, worst_logit = 0, sum_logit = 0, a1_sum_logit = 0;
        int top_n = 0, top_ok = 0;
        for (int k = 0; k < P; ++k) {
            const int t = first + k;
            engine::StepResult res;
            engine::DebugResult dbg;
            if (!core->step_debug(0, f.ids[static_cast<size_t>(t)], experts + static_cast<size_t>(t) * kE, &res, &dbg, &err) ||
                !core->read_logits(logits.data(), &err))
                return std::printf("ERROR: %s\n", err.c_str()), 1;
            double row_worst = 0;
            int row_layer = -1;
            for (int l = 0; l < 41; ++l) {
                const double e = rel_l2(&dbg.streams[static_cast<size_t>(l) * 8192],
                                        streams + (static_cast<size_t>(k) * 41 + l) * 8192, 8192);
                if (e > row_worst) row_worst = e, row_layer = l;
            }
            int route_diff = 0;
            for (int i = 0; i < kE; ++i) route_diff += dbg.experts[static_cast<size_t>(i)] != experts[static_cast<size_t>(t) * kE + i];
            const float* lr = lref + static_cast<size_t>(k) * engine::kVocab;
            double dmax = 0;
            for (int i = 0; i < engine::kVocab; ++i) dmax = std::max(dmax, static_cast<double>(std::fabs(logits[i] - lr[i])));
            const double hrel = rel_l2(dbg.h.data(), href + static_cast<size_t>(k) * kH, kH);
            const int ar = argmax(lr, engine::kVocab), ae = argmax(logits.data(), engine::kVocab);
            const double a1d = f.a1_logits_d[k];
            std::printf("    cell %d: streams worst rel. L2 %.2e (layer index %d), h %.2e, logits max |d| %.4f (A1 reference "
                        "%.4f), top-1 %d/%d, routing differs at %d\n",
                        t, row_worst, row_layer, hrel, dmax, a1d, ae, ar, route_diff);
            worst_stream = std::max(worst_stream, row_worst), worst_logit = std::max(worst_logit, dmax);
            sum_logit += dmax, a1_sum_logit += a1d;
            ck.expect(row_worst <= kStreamRel, "%s window cell %d: streams rel. L2 %.3e > %.0e (layer index %d)", name, t,
                      row_worst, kStreamRel, row_layer);
            ck.expect(dmax <= kLogitLoose, "%s window cell %d: logits max |d| %.4f > %.2f", name, t, dmax, kLogitLoose);
            ck.expect(route_diff == 0, "%s window cell %d: forced routing not followed (%d)", name, t, route_diff);
            const float* top = f.top_lp + static_cast<size_t>(t) * kK;
            if (top[0] - top[1] >= kMarginTop1) ++top_n, top_ok += ae == ar;
            if (top[0] - top[1] >= top1_margin(f, t))
                ck.expect(ae == ar, "%s window cell %d: top-1 %d, reference %d", name, t, ae, ar);
        }
        std::printf("    windows: streams worst rel. L2 %.2e, logits max |d| %.4f, mean over the cells %.4f = %.2f x the A1 "
                    "reference's %.4f; top-1 %d/%d where the reference's margin >= %.1f\n",
                    worst_stream, worst_logit, sum_logit / P, sum_logit / std::max(a1_sum_logit, 1e-300), a1_sum_logit / P,
                    top_ok, top_n, kMarginTop1);
        ck.expect(sum_logit <= kLogitMeanRatio * a1_sum_logit, "%s windows: logits max |d| mean %.4f = %.2f x the A1 "
                  "reference's %.4f > %.2f x", name, sum_logit / P, sum_logit / std::max(a1_sum_logit, 1e-300),
                  a1_sum_logit / P, kLogitMeanRatio);
    }
    std::printf("\nbounds (forced routing; KL over the reference's %d ids and the rest, per cell below cell %d):\n"
                "  text before the image: KL <= %.2f per cell, mean <= %.2f, top-1 where the reference's margin >= %.1f\n"
                "  image rows, text after the image: KL mean <= %.0f x the A1 reference's (BF16 K/V) per region, KL <= "
                "%.2f per cell, top-1 at text cells where the margin >= %.1f; windows: logits max |d| <= %.2f per cell, "
                "their mean <= %.2f x the A1 reference's, streams rel. L2 <= %.0e per layer\n"
                "  routing followed; log p differences printed, not bounded\n",
                kK, kSelectFrom, kKlMax, kKlMean, kMarginTop1, kKlMeanRatio, kKlMaxLoose, 2 * kLogitLoose, kLogitLoose,
                kLogitMeanRatio, kStreamRel);
    std::printf("%d checks passed, %d failed\nRESULT %s\n", ck.passed, ck.failed, ck.failed ? "FAIL" : "PASS");
    return ck.failed ? 1 : 0;
}

// ------------------------------------------------------------------------------------------------ T6

struct Request {
    std::vector<int32_t> ids;
    std::vector<engine::MediaInput> media;
};

struct Outcome {
    std::vector<int32_t> tokens;
    std::vector<engine::StepResult> info;
    engine::BatchDone done;
    engine::Fingerprint fp;
    bool have_fp = false;
};

bool run_one(engine::Core& core, engine::ConvCache* cache, const Request& rq, int max_tokens, Outcome& out) {
    engine::BatchConfig bc;
    bc.slots = 1;
    engine::Batch batch(core, cache, bc);
    out = Outcome{};
    bool finished = false;
    engine::BatchRequest r;
    r.prompt = rq.ids;
    r.media = rq.media;
    r.cfg.max_tokens = max_tokens;
    r.cfg.sampling.temperature = 0.0f;
    r.want_info = true;
    r.tokens = [&](const engine::Round& rd) {
        out.tokens.insert(out.tokens.end(), rd.tokens.begin(), rd.tokens.end());
        out.info.insert(out.info.end(), rd.info.begin(), rd.info.end());
    };
    r.done = [&](const engine::BatchDone& d) { out.done = d, finished = true; };
    r.prompt_read = [&](int slot) {
        std::string e;
        out.have_fp = core.fingerprint(slot, &out.fp, &e);
        if (!out.have_fp) std::printf("ERROR: fingerprint: %s\n", e.c_str());
    };
    batch.add(std::move(r));
    while (!finished) {
        std::string err;
        if (!batch.step(&err)) return std::printf("ERROR: batch: %s\n", err.c_str()), false;
    }
    if (out.done.finish == engine::kDoneError) return std::printf("ERROR: request: %s\n", out.done.error.c_str()), false;
    return true;
}

int run_cache(const Args& a) {
    text::Tokenizer tok;
    std::string err;
    if (!tok.load(a.model_dir, &err)) return std::printf("ERROR: tokenizer: %s\n", err.c_str()), 1;
    Tensors fv, ft;
    if (!fv.open(fixture_path("vision.safetensors")) || !ft.open(fixture_path("vision_t2.safetensors"))) {
        std::printf("ERROR: tests/forward/fixtures/vision.safetensors or vision_t2.safetensors missing\n");
        return 1;
    }
    Golden c1;
    if (!load_golden("copy/01_prose_english", c1)) return std::printf("ERROR: cannot read copy/01\n"), 1;
    engine::CoreOptions o;
    o.slots = 2;
    o.max_context = 8192;
    o.kv_gib = 1.0;
    o.snapshots = 16;
    o.test_hooks = true;
    o.chunk_parts = true;
    o.multi_draft = true;
    o.prompt_k8 = 0;
    auto core = open_core(a, o);
    if (!core) return 1;
    // two images of one grid (4 x 16): the vision fixture's stand-in rows and 64 embedding rows of copy/01
    constexpr int kGh = 4, kGw = 16, kRows = kGh * kGw;
    DeviceRows img1, img2;
    if (fv.dim("rows", 0) < kRows || ft.dim("rows", 0) < kRows || !img1.upload(fv.get<uint16_t>("rows"), kRows) ||
        !img2.upload(ft.get<uint16_t>("rows"), kRows))
        return std::printf("ERROR: image rows\n"), 1;
    auto enc = [&](const std::string& s) {
        std::vector<int32_t> v;
        tok.encode_with_special(s, v);
        return v;
    };
    // appends <|vision_start|>, the image's pads and <|vision_end|>
    auto add_image = [&](Request& r, const DeviceRows& img, uint64_t key) {
        r.ids.push_back(kVisionStart);
        engine::MediaInput m;
        m.span = {static_cast<int32_t>(r.ids.size()), kGh, kGw};
        m.key = key;
        m.rows = img.p;
        r.media.push_back(m);
        r.ids.insert(r.ids.end(), kRows, engine::kImagePad);
        r.ids.push_back(kVisionEnd);
    };
    auto append = [](Request& r, const std::vector<int32_t>& v) { r.ids.insert(r.ids.end(), v.begin(), v.end()); };
    // a system turn of 300 ids (copy/01's passage): its end is the root snapshot point (>= 256 cells)
    std::vector<int32_t> passage(c1.prompt.begin() + 40, c1.prompt.begin() + 340);
    Request sys;
    sys.ids = enc("<|im_start|>system\n");
    append(sys, passage);
    append(sys, enc("<|im_end|>\n"));
    const std::vector<int32_t> assistant = enc("<|im_end|>\n<|im_start|>assistant\n<think></think>");
    auto user_image = [&](const DeviceRows& img, uint64_t key) {
        Request r = sys;
        append(r, enc("<|im_start|>user\nLook at this picture: "));
        add_image(r, img, key);
        append(r, enc("What lies on the table?"));
        append(r, assistant);
        return r;
    };
    engine::ConvCache cache(*core);
    Checks ck;
    auto compare = [&](const char* what, const Request& rq, const Outcome& c, int max_tokens) {
        Outcome f;
        if (!run_one(*core, nullptr, rq, max_tokens, f)) return false;
        const bool tok_ok = f.tokens == c.tokens;
        const bool fp_ok = f.have_fp && c.have_fp && f.fp == c.fp;
        const bool info_ok = f.info.size() == c.info.size() &&
                             same_bits(f.info.data(), c.info.data(), f.info.size() * sizeof(engine::StepResult));
        std::printf("  %-44s prompt %4d, cached %4d; against a fresh read: %zu tokens %s, state %s, head results %s\n", what,
                    c.done.prompt_tokens, c.done.cached, c.tokens.size(), tok_ok ? "equal" : "DIFFER",
                    fp_ok ? "equal" : "DIFFERS", info_ok ? "equal" : "DIFFER");
        ck.expect(tok_ok, "%s: tokens differ from a fresh read", what);
        ck.expect(fp_ok, "%s: state after the prompt read differs from a fresh read", what);
        ck.expect(info_ok, "%s: head results (logits, log-probabilities) differ from a fresh read", what);
        ck.expect(c.info.size() == c.tokens.size() && !c.tokens.empty(), "%s: %zu head results for %zu tokens", what,
                  c.info.size(), c.tokens.size());
        return true;
    };
    // (1) two different images of one size after the same text: no reuse past the first image's first cell
    std::printf("two images, same text:\n");
    const Request pa = user_image(img1, 0x1111), pb = user_image(img2, 0x2222);
    const int cell = pa.media[0].span.cell, end = engine::span_end(pa.media[0].span);
    Outcome oa, ob, oa2;
    if (!run_one(*core, &cache, pa, 16, oa) || !compare("image 1", pa, oa, 16)) return 1;
    if (!run_one(*core, &cache, pb, 16, ob) || !compare("image 2 (same grid, other rows)", pb, ob, 16)) return 1;
    ck.expect(ob.done.cached <= cell, "image 2 reused %d cells, past the image's first cell %d", ob.done.cached, cell);
    ck.expect(ob.done.cached > 0, "image 2 reused nothing (the system turn's snapshot was expected)");
    // (2) the same image resent: reuse past it; then a second turn resending it with the reply
    std::printf("the same image resent:\n");
    if (!run_one(*core, &cache, pa, 16, oa2) || !compare("image 1 again", pa, oa2, 16)) return 1;
    ck.expect(oa2.done.cached >= end, "image 1 resent reused %d cells, not past the image's end %d", oa2.done.cached, end);
    {
        Request p2 = pa;
        std::vector<int32_t> reply = oa.tokens;
        if (!reply.empty() && reply.back() == kImEnd) reply.pop_back();
        append(p2, reply);
        append(p2, enc("<|im_end|>\n<|im_start|>user\nWhich colors dominate?"));
        append(p2, assistant);
        Outcome o2;
        if (!run_one(*core, &cache, p2, 16, o2) || !compare("second turn, the image resent", p2, o2, 16)) return 1;
        ck.expect(o2.done.cached >= static_cast<int>(pa.ids.size()), "second turn reused %d cells, expected >= %zu (the reply's end)",
                  o2.done.cached, pa.ids.size());
    }
    // (3) restart points 2 and 3 cells after an image: a first turn that ends with the image (its end is the root
    // snapshot point), continued by a different second request; 4 alignments each, so the restart's group start
    // (cell & ~3) falls on the last image row once
    std::printf("restart points after an image:\n");
    for (int extra = 0; extra <= 1; ++extra)
        for (int pad = 0; pad < 4; ++pad) {
            Request first;
            first.ids = enc("<|im_start|>user\n");
            append(first, std::vector<int32_t>(passage.begin(), passage.begin() + 190 + pad));
            add_image(first, img1, 0x3333);
            if (extra) append(first, enc("."));
            first.ids.push_back(kImEnd);
            const int r = static_cast<int>(first.ids.size()), se = engine::span_end(first.media[0].span);
            Request q1 = first, q2 = first;
            append(q1, enc("\n<|im_start|>assistant\n<think></think>"));
            append(q2, enc("\n<|im_start|>user\nDescribe it in one word.<|im_end|>\n<|im_start|>assistant\n<think></think>"));
            Outcome o1, o2;
            if (!run_one(*core, &cache, q1, 8, o1)) return 1;
            if (!run_one(*core, &cache, q2, 8, o2)) return 1;
            const std::string what = std::format("restart {} after the image, cell % 4 = {}{}", r - se, r % 4,
                                                 (r & ~3) < se ? " (group start in it)" : "");
            if (!compare(what.c_str(), q2, o2, 8)) return 1;
            ck.expect(o2.done.cached == r, "%s: restarted at %d, expected the first turn's end %d", what.c_str(), o2.done.cached, r);
        }
    const engine::ConvCache::Stats st = cache.stats();
    std::printf("cache: %lld lookups, %lld hits, %lld tokens reused, %lld snapshots taken, %lld evictions\n",
                static_cast<long long>(st.lookups), static_cast<long long>(st.hits), static_cast<long long>(st.tokens_reused),
                static_cast<long long>(st.snapshots_taken), static_cast<long long>(st.evictions));
    std::printf("%d checks passed, %d failed\nRESULT %s\n", ck.passed, ck.failed, ck.failed ? "FAIL" : "PASS");
    return ck.failed ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    Args a;
    std::string mode;
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        if (s == "--model-dir" && i + 1 < argc) a.model_dir = argv[++i];
        else if (s == "--drafter-dir" && i + 1 < argc) a.drafter_dir = argv[++i];
        else if (s.starts_with("chunk=")) a.chunk = std::atoi(s.c_str() + 6);
        else if (mode.empty()) mode = s;
        else a.rest.push_back(s);
    }
    if (mode == "t2") return run_t2(a);
    if (mode == "ref") return run_ref(a);
    if (mode == "cache") return run_cache(a);
    std::printf("usage: vision_tests t2 | ref [short|long] [chunk=N] | cache  [--model-dir DIR] [--drafter-dir DIR]\n");
    return 2;
}
