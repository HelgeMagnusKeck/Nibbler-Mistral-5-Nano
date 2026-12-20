// tree_tests.cpp - the draft tree (src/engine/README "Draft tree") against plain decoding: with leaves in every
// drafted round (GenConfig::tree = 2) every request's tokens equal the tokens without drafting, and the slot's state
// after the request (GDN, TAIL, KV, PLE ring, DFlash ring, position, last ids) equals the drafted run without leaves
// bit for bit (and the undrafted run's, the drafter ring aside). Loads the model: run through tools\gpu.ps1.
//
//   tree_tests greedy     chat/01-10 greedy, 96 tokens
//   tree_tests sampled    chat/03, chat/07 at T 0.7 seeds 1, 2 (96 tokens); chat/01, chat/03 at the speed test's
//                         T 1, top-p 0.95, top-k 20, seed 42 (192 tokens)
//   tree_tests parallel   four sampled requests at once through engine::Batch (the joint planner with leaves) against
//                         each alone without drafting
// Default: all three. Prints leaves offered and taken; a group where no leaf was taken fails (nothing was tested).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <format>
#include <memory>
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
    int finish = 0, rounds = 0;
    int64_t leaves = 0, taken = 0;
    engine::Fingerprint fp;
    bool ok = false;
};

Run generate(engine::Core& core, const std::vector<int32_t>& prompt, engine::GenConfig cfg, int mode) {
    // mode 0: no drafting; 1: drafting without leaves; 2: drafting with leaves in every drafted round
    cfg.draft = cfg.dflash = mode > 0;
    cfg.tree = mode == 2 ? 2 : 0;
    Run run;
    engine::Generator gen(core, 0);
    std::string err;
    if (!gen.start(prompt, cfg, nullptr, &err)) return std::printf("ERROR: %s\n", err.c_str()), run;
    engine::Round rd;
    for (;;) {
        if (!gen.round(false, &rd, &err)) return std::printf("ERROR: %s\n", err.c_str()), run;
        run.tokens.insert(run.tokens.end(), rd.tokens.begin(), rd.tokens.end());
        run.leaves += rd.leaves, run.taken += rd.taken > 0;
        if (rd.finish != engine::kFinishNone) {
            run.finish = rd.finish;
            break;
        }
    }
    run.rounds = gen.rounds();
    if (!core.fingerprint(0, &run.fp, &err)) return std::printf("ERROR: %s\n", err.c_str()), run;
    run.ok = true;
    return run;
}

std::string fp_str(const engine::Fingerprint& f) {
    return std::format("pos {} ids {},{} gdn {:016x} tail {:016x} kv {:016x} ring {:016x} draft {:016x}", f.pos, f.prev1,
                       f.prev2, f.gdn, f.tail, f.kv, f.ring, f.draft);
}

struct Case {
    std::string golden;
    int max_tokens;
    float temperature, top_p;
    int top_k;
    uint64_t seed;
};

engine::GenConfig config(const Case& c) {
    engine::GenConfig cfg;
    cfg.max_tokens = c.max_tokens;
    cfg.sampling.temperature = c.temperature;
    cfg.sampling.top_k = c.top_k, cfg.sampling.top_p = c.top_p, cfg.sampling.seed = c.seed;
    return cfg;
}

bool single(engine::Core& core, const std::vector<Case>& cases, Checks& ck) {
    int64_t leaves = 0, taken = 0;
    for (const Case& c : cases) {
        Golden g;
        if (!load_golden(c.golden, g)) return std::printf("ERROR: cannot read golden %s\n", c.golden.c_str()), false;
        const engine::GenConfig cfg = config(c);
        const Run off = generate(core, g.prompt, cfg, 0), chain = generate(core, g.prompt, cfg, 1),
                  tree = generate(core, g.prompt, cfg, 2);
        if (!off.ok || !chain.ok || !tree.ok) return false;
        size_t same = 0;
        while (same < off.tokens.size() && same < tree.tokens.size() && off.tokens[same] == tree.tokens[same]) ++same;
        const bool equal = off.tokens == tree.tokens && off.finish == tree.finish && chain.tokens == off.tokens;
        engine::Fingerprint a = off.fp;
        a.draft = tree.fp.draft;
        std::printf("%-22s %s: %zu tokens, rounds off %d / chain %d / tree %d, leaves %lld taken %lld%s\n",
                    c.golden.c_str(),
                    c.temperature > 0 ? std::format("T {:.1f} p {:.2f} k {} seed {}", c.temperature, c.top_p, c.top_k, c.seed).c_str()
                                      : "greedy",
                    tree.tokens.size(), off.rounds, chain.rounds, tree.rounds, static_cast<long long>(tree.leaves),
                    static_cast<long long>(tree.taken), equal ? "" : std::format("; DIFFER at token {}", same).c_str());
        ck.expect(equal, "%s: tree output differs from undrafted (first difference at token %zu)", c.golden.c_str(), same);
        ck.expect(tree.fp == chain.fp, "%s: state after the request: tree %s, chain %s", c.golden.c_str(),
                  fp_str(tree.fp).c_str(), fp_str(chain.fp).c_str());
        ck.expect(a == tree.fp, "%s: state after the request: tree %s, undrafted %s", c.golden.c_str(),
                  fp_str(tree.fp).c_str(), fp_str(off.fp).c_str());
        leaves += tree.leaves, taken += tree.taken;
    }
    ck.expect(taken > 0, "no leaf was taken (%lld offered): nothing tested", static_cast<long long>(leaves));
    return true;
}

bool parallel(engine::Core& core, Checks& ck) {
    const std::vector<Case> cases = {{"chat/03_code_python", 128, 1.0f, 0.95f, 20, 42},
                                     {"chat/07_german", 128, 1.0f, 0.95f, 20, 42},
                                     {"chat/01_prose_story", 128, 0.7f, 0.95f, 20, 3},
                                     {"chat/02_prose_facts", 128, 0, 1.0f, 0, 0}};
    std::vector<Golden> gs(cases.size());
    std::vector<Run> ref(cases.size());
    for (size_t i = 0; i < cases.size(); ++i) {
        if (!load_golden(cases[i].golden, gs[i])) return std::printf("ERROR: cannot read golden %s\n", cases[i].golden.c_str()), false;
        ref[i] = generate(core, gs[i].prompt, config(cases[i]), 0);
        if (!ref[i].ok) return false;
    }
    std::vector<std::vector<int32_t>> out(cases.size());
    std::vector<int> finish(cases.size(), -100);
    int64_t leaves = 0, taken = 0, rounds = 0;
    {
        engine::BatchConfig bc;
        engine::Batch batch(core, nullptr, bc);
        for (size_t i = 0; i < cases.size(); ++i) {
            engine::BatchRequest r;
            r.prompt = gs[i].prompt;
            r.cfg = config(cases[i]);
            r.cfg.tree = 2;
            r.tokens = [&, i](const engine::Round& rd) {
                out[i].insert(out[i].end(), rd.tokens.begin(), rd.tokens.end());
                leaves += rd.leaves, taken += rd.taken > 0, ++rounds;
            };
            r.done = [&, i](const engine::BatchDone& d) {
                finish[i] = d.finish;
                if (d.finish == engine::kDoneError) std::printf("ERROR: request %zu: %s\n", i, d.error.c_str());
            };
            batch.add(std::move(r));
        }
        while (std::find(finish.begin(), finish.end(), -100) != finish.end()) {
            std::string err;
            if (!batch.step(&err)) return std::printf("ERROR: batch: %s\n", err.c_str()), false;
        }
    }
    for (size_t i = 0; i < cases.size(); ++i) {
        size_t same = 0;
        while (same < out[i].size() && same < ref[i].tokens.size() && out[i][same] == ref[i].tokens[same]) ++same;
        const bool equal = out[i] == ref[i].tokens && finish[i] == ref[i].finish;
        std::printf("parallel %-22s %zu tokens%s\n", cases[i].golden.c_str(), out[i].size(),
                    equal ? "" : std::format("; DIFFER at token {}", same).c_str());
        ck.expect(equal, "parallel %s: differs from alone undrafted at token %zu", cases[i].golden.c_str(), same);
    }
    std::printf("parallel: %lld slot rounds, leaves %lld taken %lld\n", static_cast<long long>(rounds),
                static_cast<long long>(leaves), static_cast<long long>(taken));
    ck.expect(taken > 0, "parallel: no leaf was taken (%lld offered): nothing tested", static_cast<long long>(leaves));
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> groups(argv + 1, argv + argc);
    if (groups.empty()) groups = {"greedy", "sampled", "parallel"};
    engine::CoreOptions o;
    o.head_exact = true;
    o.slots = 4;
    o.max_context = 4096;
    o.kv_gib = 1.0;
    o.test_hooks = true;
    o.multi_draft = true;
    o.verbose = false;
    std::string err;
    engine::Core::pin_launch_thread();
    const auto t = Clock::now();
    auto core = engine::Core::open(o, &err);
    if (!core) return std::printf("ERROR: %s\n", err.c_str()), 1;
    std::printf("precision: %s\nengine ready in %.2f s, %d leaves per window\n", engine::stage_name(core->stage2()).c_str(),
                secs(t), core->leaf_capacity());
    Checks ck;
    for (const std::string& g : groups) {
        bool ok = true;
        if (g == "greedy") {
            std::vector<Case> cases;
            for (const char* c : {"01_prose_story", "02_prose_facts", "03_code_python", "04_code_cpp", "05_json",
                                  "06_numbered_list", "07_german", "08_arithmetic", "09_chinese", "10_chat_format"})
                cases.push_back({std::string("chat/") + c, 96, 0, 1.0f, 0, 0});
            ok = single(*core, cases, ck);
        } else if (g == "sampled") {
            ok = single(*core,
                        {{"chat/03_code_python", 96, 0.7f, 0.95f, 20, 1}, {"chat/03_code_python", 96, 0.7f, 0.95f, 20, 2},
                         {"chat/07_german", 96, 0.7f, 0.95f, 20, 1}, {"chat/07_german", 96, 0.7f, 0.95f, 20, 2},
                         {"chat/01_prose_story", 192, 1.0f, 0.95f, 20, 42}, {"chat/03_code_python", 192, 1.0f, 0.95f, 20, 42}},
                        ck);
        } else if (g == "parallel") {
            ok = parallel(*core, ck);
        } else {
            return std::printf("unknown group %s (greedy, sampled, parallel)\n", g.c_str()), 2;
        }
        if (!ok) return 1;
    }
    std::printf("%d checks passed, %d failed\nRESULT %s\n", ck.passed, ck.failed, ck.failed ? "FAIL" : "PASS");
    return ck.failed ? 1 : 0;
}
