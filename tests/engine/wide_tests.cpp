// wide_tests.cpp - wide copy rounds (src/engine/README "Wide copy rounds", CoreOptions::wide): on one Core with
// 128-row rounds, every request's tokens with wide rounds equal its tokens with rounds of at most 32 rows
// (GenConfig::wide = false), greedy and sampled (match rule), and the slot's state after the request (GDN, TAIL, KV,
// PLE ring, position, last ids) is the same bit for bit. Loads the model: run through tools\gpu.ps1.
//
//   engine_wide_tests [single] [batch]   single: Generator::round; batch: one request through engine::Batch
//   engine_wide_tests profile            a measurement, no checks: GPU ms of a greedy decode window of 32 / 64 / 128
//                                        rows (copy/01's reply) and of each kernel family alone (Core::profile)
//   ... approx                           with the server's approximate head (NIBBLER_HEAD_APPROX, default 128) in
//                                        place of the exact head: wide rounds then screen all rows at once
//                                        (head2_screen_rows), narrow rounds per window
//   ... w64                              a core with rounds of up to 64 rows (default 128)
// Default: single and batch. A group in which no round had more than 32 rows fails (nothing was tested).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <format>
#include <string>
#include <vector>

#include "src/engine/batch.h"
#include "src/engine/core.h"
#include "src/engine/generate.h"
#include "tests/forward/common.h"

using namespace fp4;
using namespace fp4::ftest;
using Clock = std::chrono::steady_clock;

namespace {

double secs(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

struct Run {
    std::vector<int32_t> tokens;
    int finish = 0, rounds = 0, wide_rounds = 0, max_rows = 0;
    engine::Fingerprint fp;
    double ms = 0;
    bool ok = false;
};

struct Case {
    std::string golden;
    int max_tokens;
    float temperature;
    uint64_t seed;
};

engine::GenConfig config(const Case& c, bool wide) {
    engine::GenConfig cfg;
    cfg.max_tokens = c.max_tokens;
    cfg.sampling.temperature = c.temperature;
    cfg.sampling.top_k = 20, cfg.sampling.top_p = 0.95f, cfg.sampling.seed = c.seed;
    cfg.wide = wide;
    return cfg;
}

void count(Run& run, const engine::Round& rd) {
    run.tokens.insert(run.tokens.end(), rd.tokens.begin(), rd.tokens.end());
    run.wide_rounds += rd.rows > engine::kMaxWindow;
    run.max_rows = std::max(run.max_rows, rd.rows);
    ++run.rounds;
}

Run single(engine::Core& core, const std::vector<int32_t>& prompt, const engine::GenConfig& cfg) {
    Run run;
    engine::Generator gen(core, 0);
    std::string err;
    if (!gen.start(prompt, cfg, nullptr, &err)) return std::printf("ERROR: %s\n", err.c_str()), run;
    const auto t = Clock::now();
    engine::Round rd;
    for (;;) {
        if (!gen.round(false, &rd, &err)) return std::printf("ERROR: %s\n", err.c_str()), run;
        count(run, rd);
        if (rd.finish != engine::kFinishNone) {
            run.finish = rd.finish;
            break;
        }
    }
    run.ms = secs(t) * 1000.0;
    if (!core.fingerprint(0, &run.fp, &err)) return std::printf("ERROR: %s\n", err.c_str()), run;
    run.ok = true;
    return run;
}

Run batch(engine::Core& core, const std::vector<int32_t>& prompt, const engine::GenConfig& cfg) {
    Run run;
    int finish = -100, slot = 0;
    engine::BatchConfig bc;
    engine::Batch b(core, nullptr, bc);
    engine::BatchRequest r;
    r.prompt = prompt;
    r.cfg = cfg;
    r.tokens = [&](const engine::Round& rd) { count(run, rd); };
    r.done = [&](const engine::BatchDone& d) {
        finish = d.finish, slot = d.slot;
        if (d.finish == engine::kDoneError) std::printf("ERROR: %s\n", d.error.c_str());
    };
    b.add(std::move(r));
    const auto t = Clock::now();
    while (finish == -100) {
        std::string err;
        if (!b.step(&err)) return std::printf("ERROR: batch: %s\n", err.c_str()), run;
    }
    run.ms = secs(t) * 1000.0;
    if (finish == engine::kDoneError) return run;
    run.finish = finish;
    std::string err;
    if (!core.fingerprint(slot, &run.fp, &err)) return std::printf("ERROR: %s\n", err.c_str()), run;
    run.ok = true;
    return run;
}

std::string fp_str(const engine::Fingerprint& f) {
    return std::format("pos {} ids {},{} gdn {:016x} tail {:016x} kv {:016x} ring {:016x}", f.pos, f.prev1, f.prev2,
                       f.gdn, f.tail, f.kv, f.ring);
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> groups(argv + 1, argv + argc);
    const auto ap = std::find(groups.begin(), groups.end(), "approx");
    const bool approx = ap != groups.end();
    if (approx) groups.erase(ap);
    const auto w64 = std::find(groups.begin(), groups.end(), "w64");
    const int wide_rows = w64 != groups.end() ? 64 : 128;
    if (w64 != groups.end()) groups.erase(w64);
    if (groups.empty()) groups = {"single", "batch"};
    engine::CoreOptions o;
    o.head_exact = !approx;   // the identity checks want whole logits rows exact (approx: the server's head)
    o.slots = 1;
    o.max_context = 4096;
    o.kv_gib = 0.5;
    o.test_hooks = true;
    o.wide = wide_rows;
    o.verbose = false;
    std::string err;
    engine::Core::pin_launch_thread();
    const auto t = Clock::now();
    auto core = engine::Core::open(o, &err);
    if (!core) return std::printf("ERROR: %s\n", err.c_str()), 1;
    std::printf("precision: %s\nengine ready in %.2f s, wide rounds of up to %d rows, %s head\n",
                engine::stage_name(core->stage2()).c_str(), secs(t), core->wide_rows(), approx ? "approximate" : "exact");
    // copies (greedy and at the speed test's sampling), one cut by max_tokens inside a long copy
    const std::vector<Case> cases = {{"copy/01_prose_english", 448, 0, 0}, {"copy/03_code_python", 448, 0, 0},
                                     {"copy/04_code_cpp", 448, 0, 0},      {"copy/03_code_python", 200, 0, 0},
                                     {"copy/01_prose_english", 448, 1.0f, 42}, {"copy/04_code_cpp", 448, 1.0f, 42},
                                     {"copy/02_prose_german", 448, 0.7f, 1}};
    Checks ck;
    for (const std::string& g : groups) {
        if (g == "profile") {
            Golden gd;
            if (!load_golden("copy/01_prose_english", gd)) return std::printf("ERROR: cannot read copy/01\n"), 1;
            for (int rows : {32, 64, 128}) {
                if (rows > wide_rows) break;
                engine::Profile pr;
                const std::span<const int32_t> w(gd.output.data(), static_cast<size_t>(rows));
                if (!core->profile(0, 15, &pr, &err, w)) return std::printf("ERROR: %s\n", err.c_str()), 1;
                std::printf("profile %3d rows: %.2f ms (%d kernels)", rows, pr.pass_ms, pr.kernels);
                for (const auto& f : pr.families) std::printf(" | %s %.2f", f.name.c_str(), f.ms);
                std::printf("\n");
            }
            continue;
        }
        if (g != "single" && g != "batch") return std::printf("unknown group %s (single, batch, profile)\n", g.c_str()), 2;
        int wide_rounds = 0;
        for (const Case& c : cases) {
            Golden gd;
            if (!load_golden(c.golden, gd)) return std::printf("ERROR: cannot read golden %s\n", c.golden.c_str()), 1;
            auto go = [&](bool wide) {
                return g == "single" ? single(*core, gd.prompt, config(c, wide)) : batch(*core, gd.prompt, config(c, wide));
            };
            const Run narrow = go(false), wide = go(true);
            if (!narrow.ok || !wide.ok) return 1;
            size_t same = 0;
            while (same < narrow.tokens.size() && same < wide.tokens.size() && narrow.tokens[same] == wide.tokens[same]) ++same;
            const bool equal = narrow.tokens == wide.tokens && narrow.finish == wide.finish;
            engine::Fingerprint a = narrow.fp, b = wide.fp;
            a.draft = b.draft = 0;   // the drafter ring: rounds that skip the drafter block differ (drafts only)
            const double n = static_cast<double>(wide.tokens.size());
            std::printf("%-6s %-22s %s max %d: %zu tokens | narrow %d rounds %.1f tok/s | wide %d rounds (%d wide, up to "
                        "%d rows) %.1f tok/s%s\n",
                        g.c_str(), c.golden.c_str(),
                        c.temperature > 0 ? std::format("T {:.1f} seed {}", c.temperature, c.seed).c_str() : "greedy",
                        c.max_tokens, wide.tokens.size(), narrow.rounds, n * 1000 / narrow.ms, wide.rounds,
                        wide.wide_rounds, wide.max_rows, n * 1000 / wide.ms,
                        equal ? "" : std::format("; DIFFER at token {}", same).c_str());
            ck.expect(equal, "%s %s: wide rounds change the output (first difference at token %zu)", g.c_str(),
                      c.golden.c_str(), same);
            ck.expect(a == b, "%s %s: state after the request: wide %s, narrow %s", g.c_str(), c.golden.c_str(),
                      fp_str(b).c_str(), fp_str(a).c_str());
            ck.expect(narrow.max_rows <= engine::kMaxWindow, "%s %s: a narrow request ran %d rows", g.c_str(),
                      c.golden.c_str(), narrow.max_rows);
            wide_rounds += wide.wide_rounds;
        }
        ck.expect(wide_rounds > 0, "%s: no round had more than %d rows: nothing tested", g.c_str(), engine::kMaxWindow);
    }
    std::printf("%d checks passed, %d failed\nRESULT %s\n", ck.passed, ck.failed, ck.failed ? "FAIL" : "PASS");
    return ck.failed ? 1 : 0;
}
