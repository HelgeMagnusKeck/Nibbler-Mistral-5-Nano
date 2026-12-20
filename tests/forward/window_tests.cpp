// window_tests.cpp - the M2 closing tests of the decode round (design A10, A11, A14; section 15 M2):
//
//   forward_tests window [short|long|pair]   window identity: for every W = 1..32 and every k = 0..W, a decode window
//                    of W real tokens with k rows kept gives in every row the logits bits of the single-row path, and
//                    after its commit the slot's state (GDN S + conv history, TAIL, KV cells and group keys, PLE ring
//                    rows, position, last two ids) equals k single-row steps, bit for bit; also the prompt and score
//                    forms (every row kept, GDN in place) of W = 2, 3, 8, 9, 16, 17, 31, 32. short: copy/01 at position 490 (all W); long: chat/12 at
//                    position 3,019 (QSA selection active; W = 1..9, 15..17, 24, 31, 32); pair: two slots in one window
//                    equal to each alone. Default: all three.
//   forward_tests drafted [copy|copy2|chat|sampled|code|m5 ...] [lookup|dflash]   output with drafting on equals
//                    drafting off, token for token (greedy: copy/01, 03 | copy/02, 04 | chat/01-10; sampled: chat/03,
//                    chat/07 at temperature 0.7 with seeds 1, 2; code: chat/03 to 256 tokens; m5: chat/03 to 256,
//                    chat/01 and copy/01); "on" = DFlash 2 and prompt-lookup drafts (A13 picks per round), or only
//                    the one named; prints rounds, tokens per round, accepted drafts by source and tok/s of both
//                    runs, and copy/01's 439-token greedy prefix.
#ifdef _WIN32
#include <windows.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <string>
#include <vector>

#include "src/engine/core.h"
#include "src/engine/generate.h"
#include "tests/forward/common.h"

using namespace fp4;
using namespace fp4::ftest;
using Clock = std::chrono::steady_clock;

namespace {

double secs(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

std::unique_ptr<engine::Core> open_window_core(int slots, int ctx, double kv_gib, bool exact = true) {
    engine::CoreOptions o;
    o.head_exact = exact;   // stage-2 head: whole logits rows exact (the identity checks compare them)
    o.slots = slots;
    o.max_context = ctx;
    o.kv_gib = kv_gib;
    o.test_hooks = true;
    o.verbose = false;
    std::string err;
    engine::Core::pin_launch_thread();
    const auto t = Clock::now();
    auto core = engine::Core::open(o, &err);
    if (core) std::printf("precision: %s\n", engine::stage_name(core->stage2()).c_str());
    if (!core) std::printf("ERROR: %s\n", err.c_str());
    else std::printf("engine ready in %.2f s (load %.2f s)\n", secs(t), core->load_seconds());
    return core;
}

std::string fp_str(const engine::Fingerprint& f) {
    return std::format("pos {} ids {},{} gdn {:016x} tail {:016x} kv {:016x} ring {:016x} draft {:016x}", f.pos, f.prev1,
                       f.prev2, f.gdn, f.tail, f.kv, f.ring, f.draft);
}

// The single-row reference of one slot: from the prefix state, 32 one-row steps; logits hash and argmax of every
// step's row, and the fingerprint after k steps (k = 0..32).
struct Reference {
    int slot = 0;
    std::vector<int32_t> tokens;              // the 32 tokens after the prefix
    std::vector<uint64_t> logit;              // [32]
    std::vector<int32_t> argmax;              // [32]
    std::vector<engine::Fingerprint> fp;      // [33]
};

bool prefix_and_reference(engine::Core& core, int slot, const std::vector<int32_t>& seq, int prefix, Reference& ref) {
    std::string err;
    if (!core.reset(slot, &err)) return std::printf("ERROR: %s\n", err.c_str()), false;
    engine::WindowOut wo[1];
    for (int i = 0; i < prefix;) {   // the prefix in 32-row prompt windows
        const int n = std::min(engine::kMaxWindow, prefix - i);
        const engine::WindowIn wi{slot, std::span<const int32_t>(seq.data() + i, static_cast<size_t>(n))};
        if (!core.window(std::span(&wi, 1), engine::Mode::prompt, wo, &err)) return std::printf("ERROR: %s\n", err.c_str()), false;
        i += n;
    }
    if (!core.save_state(slot, &err)) return std::printf("ERROR: %s\n", err.c_str()), false;
    ref = Reference{};
    ref.slot = slot;
    ref.tokens.assign(seq.begin() + prefix, seq.begin() + prefix + engine::kMaxWindow);
    ref.fp.resize(engine::kMaxWindow + 1);
    if (!core.fingerprint(slot, &ref.fp[0], &err)) return std::printf("ERROR: %s\n", err.c_str()), false;
    for (int i = 0; i < engine::kMaxWindow; ++i) {
        engine::StepResult res;
        if (!core.step(slot, ref.tokens[static_cast<size_t>(i)], true, &res, &err)) return std::printf("ERROR: %s\n", err.c_str()), false;
        uint64_t h = 0;
        if (!core.logits_hash(0, &h, &err) || !core.fingerprint(slot, &ref.fp[static_cast<size_t>(i) + 1], &err))
            return std::printf("ERROR: %s\n", err.c_str()), false;
        ref.logit.push_back(h);
        ref.argmax.push_back(res.argmax);
    }
    return core.restore_state(slot, &err) || (std::printf("ERROR: %s\n", err.c_str()), false);
}

struct Tally {
    int windows = 0, rows = 0, row_bad = 0, state_bad = 0;
};

// One window of several slots: slot i runs w[i] rows with keep k[i] (mode decode, forced) or every row (prompt,
// score); checks rows and states against each slot's reference. Restores the slots first.
bool check_window(engine::Core& core, Checks& ck, Tally& t, std::span<const Reference* const> refs, std::span<const int> w,
                  std::span<const int> k, engine::Mode mode) {
    std::string err;
    std::vector<engine::WindowIn> in;
    for (size_t i = 0; i < refs.size(); ++i) {
        if (!core.restore_state(refs[i]->slot, &err)) return std::printf("ERROR: %s\n", err.c_str()), false;
        engine::WindowIn wi{refs[i]->slot, std::span<const int32_t>(refs[i]->tokens.data(), static_cast<size_t>(w[i]))};
        wi.force_keep = mode == engine::Mode::decode ? k[i] : -1;
        in.push_back(wi);
    }
    engine::WindowOut out[engine::kMaxWindowSlots];
    if (!core.window(in, mode, std::span(out, in.size()), &err)) return std::printf("ERROR: %s\n", err.c_str()), false;
    ++t.windows;
    int row = 0;
    const char* mname = mode == engine::Mode::decode ? "decode" : mode == engine::Mode::score ? "score" : "prompt";
    for (size_t i = 0; i < refs.size(); ++i) {
        const Reference& ref = *refs[i];
        const int keep = mode == engine::Mode::decode ? k[i] : w[i];
        ck.expect(out[i].keep == keep, "%s W=%d k=%d slot %d: kept %d", mname, w[i], keep, ref.slot, out[i].keep);
        if (mode != engine::Mode::prompt)
            for (int j = 0; j < w[i]; ++j, ++row) {
                uint64_t h = 0;
                if (!core.logits_hash(row, &h, &err)) return std::printf("ERROR: %s\n", err.c_str()), false;
                ++t.rows;
                const bool ok = h == ref.logit[static_cast<size_t>(j)] &&
                                (mode != engine::Mode::decode || out[i].choice[j] == ref.argmax[static_cast<size_t>(j)]);
                if (!ok) ++t.row_bad;
                ck.expect(ok, "%s W=%d k=%d slot %d row %d: logits differ from the single-row path (choice %d vs %d)",
                          mname, w[i], keep, ref.slot, j, out[i].choice[j], ref.argmax[static_cast<size_t>(j)]);
            }
        engine::Fingerprint f;
        if (!core.fingerprint(ref.slot, &f, &err)) return std::printf("ERROR: %s\n", err.c_str()), false;
        const bool ok = f == ref.fp[static_cast<size_t>(keep)];
        if (!ok) {
            ++t.state_bad;
            std::printf("    state after %s W=%d k=%d (slot %d):\n      got %s\n      want %s\n", mname, w[i], keep,
                        ref.slot, fp_str(f).c_str(), fp_str(ref.fp[static_cast<size_t>(keep)]).c_str());
        }
        ck.expect(ok, "%s W=%d k=%d slot %d: state after the commit differs from %d single-row steps", mname, w[i], keep,
                  ref.slot, keep);
    }
    return true;
}

// Every W of `ws`, every k = 0..W (decode), plus the prompt and score forms of W = 2, 3, 8, 9, 16, 17, 31, 32.
bool sweep(engine::Core& core, Checks& ck, const Reference& ref, const std::vector<int>& ws, const char* name) {
    Tally t;
    const auto t0 = Clock::now();
    const Reference* r[1] = {&ref};
    for (int W : ws) {
        for (int k = 0; k <= W; ++k) {
            const int w1[1] = {W}, k1[1] = {k};
            if (!check_window(core, ck, t, r, w1, k1, engine::Mode::decode)) return false;
        }
        if (W != 2 && W != 3 && W != 8 && W != 9 && W != 16 && W != 17 && W != 31 && W != 32) continue;
        const int w1[1] = {W}, k1[1] = {W};
        if (!check_window(core, ck, t, r, w1, k1, engine::Mode::score)) return false;
        if (!check_window(core, ck, t, r, w1, k1, engine::Mode::prompt)) return false;
    }
    std::printf("%s: %d windows (%zu values of W in %d..%d, every k; prompt and score forms), %d rows: %d rows and %d "
                "states differ (%.1f s)\n",
                name, t.windows, ws.size(), ws.front(), ws.back(), t.rows, t.row_bad, t.state_bad, secs(t0));
    return true;
}

}  // namespace

int run_window(std::vector<std::string> parts) {
    if (parts.empty()) parts = {"short", "long", "pair"};
    Golden copy, doc;
    if (!load_golden("copy/01_prose_english", copy) || !load_golden("chat/12_document_3000", doc)) {
        std::printf("ERROR: cannot read the golden files\n");
        return 1;
    }
    auto core = open_window_core(2, 4096, 1.0);
    if (!core) return 1;
    Checks ck;
    // sequences: prompt + output (real text), prefix = the prompt
    std::vector<int32_t> s0(copy.prompt), s1(doc.prompt);
    s0.insert(s0.end(), copy.output.begin(), copy.output.end());
    s1.insert(s1.end(), doc.output.begin(), doc.output.end());
    Reference r0, r1;
    bool have0 = false, have1 = false;
    auto need = [&](int which) {   // the prefix and the single-row reference of slot 0 (copy/01) or 1 (chat/12)
        bool& have = which ? have1 : have0;
        if (have) return true;
        const auto t0 = Clock::now();
        const Golden& g = which ? doc : copy;
        if (!prefix_and_reference(*core, which, which ? s1 : s0, static_cast<int>(g.prompt.size()), which ? r1 : r0))
            return false;
        std::printf("reference: slot %d = %s at position %zu, 32 single-row steps (%.1f s)\n", which, g.name.c_str(),
                    g.prompt.size(), secs(t0));
        return have = true;
    };
    for (const std::string& p : parts) {
        if ((p == "short" || p == "pair") && !need(0)) return 1;
        if ((p == "long" || p == "pair") && !need(1)) return 1;
        if (p == "short") {
            std::vector<int> ws;
            for (int W = 1; W <= engine::kMaxWindow; ++W) ws.push_back(W);
            if (!sweep(*core, ck, r0, ws, "copy/01, position 490")) return 1;
        } else if (p == "long") {
            if (!sweep(*core, ck, r1, {1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 24, 31, 32}, "chat/12, position 3019"))
                return 1;
        } else if (p == "pair") {
            Tally t;
            const auto tp = Clock::now();
            const Reference* r[2] = {&r0, &r1};
            const int cases[][4] = {{1, 1, 1, 1},   {1, 1, 0, 1},  {2, 3, 1, 3},   {5, 3, 5, 0},  {8, 8, 4, 8},
                                    {16, 16, 16, 7}, {1, 31, 1, 31}, {31, 1, 17, 0}, {12, 20, 12, 13}};
            for (const auto& c : cases) {
                const int w2[2] = {c[0], c[1]}, k2[2] = {c[2], c[3]};
                if (!check_window(*core, ck, t, r, w2, k2, engine::Mode::decode)) return 1;
                if (!check_window(*core, ck, t, r, w2, w2, engine::Mode::score)) return 1;
            }
            std::printf("two slots in one window: %d windows, %d rows: %d rows and %d states differ (%.1f s)\n", t.windows,
                        t.rows, t.row_bad, t.state_bad, secs(tp));
        } else {
            std::printf("unknown part %s (short, long, pair)\n", p.c_str());
            return 2;
        }
    }
    std::printf("%d checks passed, %d failed\nRESULT %s\n", ck.passed, ck.failed, ck.failed ? "FAIL" : "PASS");
    return ck.failed ? 1 : 0;
}

// ------------------------------------------------------------------------------------------------ drafted

namespace {

struct Run {
    std::vector<int32_t> tokens;
    int rounds = 0;
    int64_t offered = 0, accepted = 0;
    int by_source[3]{};
    int64_t kept_by[3]{};               // tokens emitted by rounds of each source
    double ms = 0;
    int drafter_rounds = 0;             // rounds that ran the DFlash 2 block
    int flash_offered[8]{}, flash_kept[8]{};   // DFlash rounds: draft j offered / kept
    int finish = 0;
    bool ok = false;
};

Run generate(engine::Core& core, const std::vector<int32_t>& prompt, const engine::GenConfig& cfg) {
    Run run;
    engine::Generator gen(core, 0);
    std::string err;
    if (!gen.start(prompt, cfg, nullptr, &err)) {
        std::printf("ERROR: %s\n", err.c_str());
        return run;
    }
    const auto t = Clock::now();
    engine::Round rd;
    for (;;) {
        if (!gen.round(false, &rd, &err)) {
            std::printf("ERROR: %s\n", err.c_str());
            return run;
        }
        run.tokens.insert(run.tokens.end(), rd.tokens.begin(), rd.tokens.end());
        run.kept_by[rd.source] += static_cast<int64_t>(rd.tokens.size());
        if (rd.drafter) ++run.drafter_rounds;
        if (rd.source == engine::kSourceDflash)
            for (int j = 0; j < rd.drafts && j < 7; ++j) ++run.flash_offered[j], run.flash_kept[j] += j < rd.accepted;
        if (rd.finish != engine::kFinishNone) {
            run.finish = rd.finish;
            break;
        }
    }
    run.ms = secs(t) * 1000.0;
    run.rounds = gen.rounds();
    run.offered = gen.drafts_offered(), run.accepted = gen.drafts_accepted();
    for (int i = 0; i < 3; ++i) run.by_source[i] = gen.rounds_of(i);
    run.ok = true;
    return run;
}

}  // namespace

int run_drafted(std::vector<std::string> args) {
    bool use_lookup = true, use_dflash = true, chunks = true;
    std::vector<std::string> groups;
    for (const std::string& a : args) {
        if (a == "lookup") use_dflash = false;
        else if (a == "windows") chunks = false;
        else if (a == "dflash") use_lookup = false;
        else groups.push_back(a);
    }
    if (groups.empty()) groups = {"copy"};
    struct Case {
        std::string golden;
        int max_tokens;
        float temperature;
        uint64_t seed;
    };
    std::vector<Case> cases;
    for (const std::string& g : groups) {
        if (g == "copy") cases.insert(cases.end(), {{"copy/01_prose_english", 448, 0, 0}, {"copy/03_code_python", 448, 0, 0}});
        else if (g == "copy2") cases.insert(cases.end(), {{"copy/02_prose_german", 448, 0, 0}, {"copy/04_code_cpp", 448, 0, 0}});
        else if (g == "chat") {
            for (const char* c : {"01_prose_story", "02_prose_facts", "03_code_python", "04_code_cpp", "05_json",
                                  "06_numbered_list", "07_german", "08_arithmetic", "09_chinese", "10_chat_format"})
                cases.push_back({std::string("chat/") + c, 96, 0, 0});
        } else if (g == "sampled") {
            cases.insert(cases.end(), {{"chat/03_code_python", 96, 0.7f, 1}, {"chat/03_code_python", 96, 0.7f, 2},
                                       {"chat/07_german", 96, 0.7f, 1}, {"chat/07_german", 96, 0.7f, 2}});
        } else if (g == "code") {   // speed of new code: chat/03 written to 256 tokens
            cases.push_back({"chat/03_code_python", 256, 0, 0});
        } else if (g == "m5") {     // the M5 speed cases: new code, prose, rewrite
            cases.insert(cases.end(), {{"chat/03_code_python", 256, 0, 0}, {"chat/01_prose_story", 256, 0, 0},
                                       {"copy/01_prose_english", 448, 0, 0}});
        } else {
            std::printf("unknown group %s (copy, copy2, chat, sampled, code, m5)\n", g.c_str());
            return 2;
        }
    }
    std::vector<Golden> gs(cases.size());
    for (size_t i = 0; i < cases.size(); ++i)
        if (!load_golden(cases[i].golden, gs[i])) {
            std::printf("ERROR: cannot read golden %s\n", cases[i].golden.c_str());
            return 1;
        }
    // The speed groups (m5, code) compare tokens only: they run the head as in serving (screened rows; the screen's
    // top-1 equals the full pass's, kern_head2_tests). The other groups keep the exact head for their identity checks.
    bool speed_only = true;
    for (const std::string& g : groups) speed_only = speed_only && (g == "m5" || g == "code");
    auto core = open_window_core(1, 4096, 0.5, !speed_only);
    if (!core) return 1;
    Checks ck;
    double ms_off = 0, ms_on = 0;
    int64_t tok_off = 0, tok_on = 0;
    for (size_t i = 0; i < cases.size(); ++i) {
        const Case& c = cases[i];
        const Golden& g = gs[i];
        engine::GenConfig cfg;
        cfg.max_tokens = c.max_tokens;
        cfg.sampling.temperature = c.temperature;
        cfg.sampling.top_k = 20, cfg.sampling.top_p = 0.95f, cfg.sampling.seed = c.seed;
        cfg.prompt_chunks = chunks;
        cfg.draft = false, cfg.dflash = false;
        const Run off = generate(*core, g.prompt, cfg);
        cfg.draft = use_lookup, cfg.dflash = use_dflash;
        const Run on = generate(*core, g.prompt, cfg);
        if (!off.ok || !on.ok) return 1;
        size_t same = 0;
        while (same < off.tokens.size() && same < on.tokens.size() && off.tokens[same] == on.tokens[same]) ++same;
        const bool equal = off.tokens == on.tokens && off.finish == on.finish;
        std::string prefix;
        if (c.temperature == 0 && g.name.starts_with("copy/") && g.greedy_prefix > 0) {
            int run = 0;
            while (run < g.greedy_prefix && run < static_cast<int>(on.tokens.size()) &&
                   on.tokens[static_cast<size_t>(run)] == g.output[static_cast<size_t>(run)])
                ++run;
            prefix = std::format("; golden greedy prefix {}/{}", run, g.greedy_prefix);
            ck.expect(run == g.greedy_prefix, "%s: greedy prefix %d of %d", g.name.c_str(), run, g.greedy_prefix);
        }
        const double n_on = static_cast<double>(on.tokens.size()), n_off = static_cast<double>(off.tokens.size());
        std::printf("%-22s %s: %zu tokens; off %d rounds %.1f tok/s | on %d rounds, %.2f tokens/round, drafts %lld offered "
                    "%lld kept, %.1f tok/s (x%.2f)%s%s\n",
                    g.name.c_str(), c.temperature > 0 ? std::format("T {:.1f} seed {}", c.temperature, c.seed).c_str() : "greedy",
                    on.tokens.size(), off.rounds, n_off * 1000 / off.ms, on.rounds, n_on / on.rounds,
                    static_cast<long long>(on.offered), static_cast<long long>(on.accepted), n_on * 1000 / on.ms,
                    (n_on / on.ms) / (n_off / off.ms), prefix.c_str(),
                    equal ? "" : std::format("; DIFFER at token {}", same).c_str());
        auto per = [&](int src) {
            return on.by_source[src] ? static_cast<double>(on.kept_by[src]) / on.by_source[src] : 0.0;
        };
        std::printf("%-22s   rounds by source: DFlash %d (%.2f tokens/round), lookup %d (%.2f), none %d (%.2f); "
                    "drafter block in %d rounds\n",
                    "", on.by_source[engine::kSourceDflash], per(engine::kSourceDflash), on.by_source[engine::kSourceLookup],
                    per(engine::kSourceLookup), on.by_source[engine::kSourceNone], per(engine::kSourceNone),
                    on.drafter_rounds);
        if (on.by_source[engine::kSourceDflash]) {
            std::string acc;
            for (int j = 0; j < 7; ++j)
                acc += std::format(" {}/{}", on.flash_kept[j], on.flash_offered[j]);
            std::printf("%-22s   DFlash drafts kept / offered by slot 1..7:%s\n", "", acc.c_str());
        }
        // speculative sampling (NIBBLER_SPEC=rs) keeps the distribution, not the tokens: sampled cases are not compared
        const char* spec = std::getenv("NIBBLER_SPEC");
        const bool rs = c.temperature > 0 && spec && std::string(spec) == "rs";
        if (rs) std::printf("%-22s   NIBBLER_SPEC=rs: sampled output not compared with undrafted output\n", "");
        ck.expect(equal || rs, "%s: drafting on and off give different outputs (first difference at token %zu)", g.name.c_str(), same);
        ms_off += off.ms, ms_on += on.ms, tok_off += static_cast<int64_t>(n_off), tok_on += static_cast<int64_t>(n_on);
    }
    std::printf("total: drafting off %.1f tok/s, on %.1f tok/s\n", tok_off * 1000.0 / ms_off, tok_on * 1000.0 / ms_on);
    std::printf("%d checks passed, %d failed\nRESULT %s\n", ck.passed, ck.failed, ck.failed ? "FAIL" : "PASS");
    return ck.failed ? 1 : 0;
}

// ------------------------------------------------------------------------------------------------ speed

// ms per round against W: from copy/01's prompt (position 490), W rows of its real continuation (Basalt's greedy text,
// which this engine reproduces, so the device accepts every row), the state put back before every round; median of
// `reps` rounds (host clock: launch to done word, the GPU time plus ~10 us). Also the round that keeps 1 row (W - 1
// drafts refused: less GDN replay), the expert union of the last layer, and the prompt read speed.
int run_speed(std::vector<std::string> args) {
    const int reps = args.empty() ? 9 : std::max(1, std::atoi(args[0].c_str()));
    Golden copy, doc;
    if (!load_golden("copy/01_prose_english", copy) || !load_golden("chat/12_document_3000", doc)) {
        std::printf("ERROR: cannot read the golden files\n");
        return 1;
    }
    auto core = open_window_core(1, 4096, 0.5, false);   // speed: the head as in serving (screened rows)
    if (!core) return 1;
    std::string err;
    std::vector<int32_t> seq(copy.prompt);
    seq.insert(seq.end(), copy.output.begin(), copy.output.end());
    const int P = static_cast<int>(copy.prompt.size());
    engine::WindowOut wo[1];
    auto read = [&](const std::vector<int32_t>& ids, int n) -> double {
        if (!core->reset(0, &err)) return -1;
        const auto t = Clock::now();
        for (int i = 0; i < n;) {
            const int w = std::min(engine::kMaxWindow, n - i);
            const engine::WindowIn wi{0, std::span<const int32_t>(ids.data() + i, static_cast<size_t>(w))};
            if (!core->window(std::span(&wi, 1), engine::Mode::prompt, wo, &err)) return -1;
            i += w;
        }
        return secs(t);
    };
    const double t_doc = read(doc.prompt, static_cast<int>(doc.prompt.size()));
    const double t_copy = read(seq, P);
    if (t_doc < 0 || t_copy < 0 || !core->save_state(0, &err)) {
        std::printf("ERROR: %s\n", err.c_str());
        return 1;
    }
    std::printf("prompt read in 32-row windows: copy/01 %d tokens %.1f tok/s, chat/12 %zu tokens %.1f tok/s\n", P,
                P / t_copy, doc.prompt.size(), doc.prompt.size() / t_doc);
    std::printf("\nround at position %d (copy/01), median of %d:\n", P, reps);
    std::printf("  %4s %7s %11s %11s %13s %14s %16s %10s\n", "W", "bucket", "ms (keep W)", "ms (keep 1)",
                "+ drafter ms", "kept by accept", "experts layer 39", "rows/ms");
    const int forms = core->has_drafter() ? 3 : 2;
    for (int W : {1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32}) {
        double med[3] = {0, 0, 0};
        int kept = 0, experts = 0;
        for (int form = 0; form < forms; ++form) {
            if (form == 1 && W == 1) continue;
            std::vector<double> ms;
            for (int r = 0; r < reps; ++r) {
                if (!core->restore_state(0, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
                engine::WindowIn wi{0, std::span<const int32_t>(seq.data() + P, static_cast<size_t>(W))};
                wi.force_keep = form == 1 ? 1 : -1;
                wi.draft = form == 2;
                const auto t = Clock::now();
                if (!core->window(std::span(&wi, 1), engine::Mode::decode, wo, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
                ms.push_back(secs(t) * 1000.0);
                if (form == 0) kept = wo[0].keep, experts = core->last_experts(&err);
            }
            std::sort(ms.begin(), ms.end());
            med[form] = ms[ms.size() / 2];
        }
        std::printf("  %4d %7d %11.2f %11s %13s %14d %16d %10.3f\n", W, core->last_bucket(), med[0],
                    W > 1 ? std::format("{:.2f}", med[1]).c_str() : "-",
                    forms > 2 ? std::format("{:.2f}", med[2]).c_str() : "-", kept, experts, W / med[0]);
    }
    std::printf("RESULT PASS\n");
    return 0;
}
