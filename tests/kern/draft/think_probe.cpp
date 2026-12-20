// think_probe.cpp - DFlash 2 drafts while the model thinks: the speed test's three "think, then code" prompts (Qwen4
// template, reasoning effort high, thinking open), sampled like the server's default (T 1, top-p 0.95, top-k 20,
// seed 42) or greedy. Splits every number by phase (inside the thinking / after </think>). Loads the model: run
// through tools\gpu.ps1.
//
//   think_probe <0|1|2> gen  [tokens] [temp] [dump]   the Generator (A13 policy, DFlash 2 + lookup): tok/s, drafts
//                         offered and kept, tokens per round, per phase. THINK_NOLOOKUP=1: DFlash 2 drafts only.
//                         dump: one line per round (phase, source, rows, kept, drafter, ms)
//   think_probe <0|1|2> all7 [tokens] [temp] [dump]   every round offers all 7 DFlash drafts (no lookup): per draft
//                         slot and per q bin the kept share, the agreement with the target's argmax and the target's
//                         sampling chance of the draft. dump: one line per round (phase, kept of 7 or -1, q1..q7), the
//                         input of a policy replay
//   think_probe <0|1|2> rsdump [tokens] [temp] dump   speculative sampling (design A14 "rs"), every round offers all 7
//                         drafts drawn from q: per round and row the draft, the drafter's 16 candidates with their
//                         scores and q, and the target's top-20 logits (the input of q calibration and stop rule
//                         studies, rs-tune scratch tools). THINK_SEED=n: the request's seed (default 42).
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "src/engine/core.h"
#include "src/engine/generate.h"
#include "src/text/tokenizer.h"

using namespace fp4;
using Clock = std::chrono::steady_clock;

namespace {

constexpr int32_t kThinkEnd = 248069;   // </think>

const char* kPrompts[3] = {
    "Implement a lock-free single-producer/single-consumer ring buffer in C++20 with try_push/try_pop and correct memory "
    "ordering. Explain the memory ordering briefly, then give the code.",
    "Implement a lock-free single-producer/single-consumer ring buffer in C# 12 with TryEnqueue/TryDequeue and correct "
    "memory ordering (Volatile, Interlocked). Explain the memory ordering briefly, then give the code.",
    "Implement a lock-free single-producer/single-consumer ring buffer in JavaScript over a SharedArrayBuffer shared by "
    "the main thread and a worker, with tryPush/tryPop and correct memory ordering (Atomics). Explain the memory "
    "ordering briefly, then give the code.",
};

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// The target's sampling chance of `id` in a row: softmax over the top-k of the head's top-20 logprobs at temperature
// T, then top-p (smallest prefix reaching top_p), renormalised. Greedy: 1 for the argmax.
double target_chance(const engine::StepResult& r, int32_t id, const engine::DecodeParams& dp) {
    if (dp.temperature <= 0.0f) return id == r.argmax ? 1.0 : 0.0;
    const int k = std::min(engine::kTopK, dp.top_k > 0 ? dp.top_k : engine::kTopK);
    double p[engine::kTopK], s = 0;
    for (int i = 0; i < k; ++i) s += p[i] = std::exp((r.top_logprob[i] - r.top_logprob[0]) / dp.temperature);
    int n = 0;
    double c = 0;
    while (n < k && c < dp.top_p * s) c += p[n++];
    for (int i = 0; i < n; ++i)
        if (r.top_id[i] == id) return p[i] / c;
    return 0.0;
}

struct Phase {
    int rounds = 0, tokens = 0;
    long long offered = 0, kept = 0, rows = 0, leaves = 0, taken = 0;
    long long by_source[3]{}, kept_source[3]{}, offered_source[3]{};
    double ms = 0;
};

void print_phase(const char* name, const Phase& p) {
    if (!p.rounds) return;
    std::printf("  %-8s rounds %4d tokens %5d  %.2f tok/round  %.2f rows/round  drafts %lld offered %lld kept (%.1f %%)"
                "  dflash %lld rounds %lld/%lld  lookup %lld rounds %lld/%lld  leaves %lld taken %lld  %.1f tok/s"
                " (host round ms %.2f)\n",
                name, p.rounds, p.tokens, double(p.tokens) / p.rounds, double(p.rows) / p.rounds, p.offered, p.kept,
                p.offered ? 100.0 * p.kept / p.offered : 0.0, p.by_source[1], p.kept_source[1], p.offered_source[1],
                p.by_source[2], p.kept_source[2], p.offered_source[2], p.leaves, p.taken, p.tokens * 1000.0 / p.ms,
                p.ms / p.rounds);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: think_probe <0|1|2> gen|all7 [tokens] [temp]\n");
        return 2;
    }
    const int which = std::clamp(std::atoi(argv[1]), 0, 2);
    const std::string mode = argv[2];
    const int want = argc > 3 ? std::atoi(argv[3]) : 1500;
    engine::DecodeParams dp;
    dp.temperature = argc > 4 ? static_cast<float>(std::atof(argv[4])) : 1.0f;
    dp.top_p = 0.95f, dp.top_k = 20, dp.seed = 42;
    if (const char* e = std::getenv("THINK_SEED")) dp.seed = std::strtoull(e, nullptr, 10);

    engine::CoreOptions o;
    o.slots = 1, o.max_context = 16384, o.kv_gib = 0.5, o.verbose = false;
    o.test_hooks = mode == "rsdump";
    text::Tokenizer tok;
    std::string err;
    if (!tok.load(o.model_dir, &err)) return std::printf("tokenizer: %s\n", err.c_str()), 1;
    const std::string text = std::string("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\n") +
                             kPrompts[which] + "<|im_end|>\n<|im_start|>assistant\n<think>";
    std::vector<int32_t> ids;
    tok.encode_with_special(text, ids);
    engine::Core::pin_launch_thread();
    auto core = engine::Core::open(o, &err);
    if (!core) return std::printf("ERROR: %s\n", err.c_str()), 1;
    const bool no_lookup = std::getenv("THINK_NOLOOKUP") != nullptr;   // gen: DFlash 2 drafts only
    std::printf("prompt %d (%zu tokens), %s, %d tokens, temp %.2f%s\n", which, ids.size(), mode.c_str(), want,
                dp.temperature, no_lookup ? ", no lookup" : "");

    Phase ph[2];
    std::vector<int32_t> out;
    bool thinking = true;
    FILE* dump = argc > 5 ? std::fopen(argv[5], "w") : nullptr;   // per round: phase, rows/kept/ms or q and kept
    if (mode == "gen") {
        engine::GenConfig cfg;
        cfg.sampling = dp;
        cfg.max_tokens = want;
        cfg.draft = !no_lookup;
        engine::Generator gen(*core, 0);
        if (!gen.start(ids, cfg, nullptr, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
        engine::Round rd;
        const auto t0 = Clock::now();
        for (;;) {
            if (!gen.round(false, &rd, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
            Phase& p = ph[thinking ? 0 : 1];
            ++p.rounds, p.tokens += static_cast<int>(rd.tokens.size()), p.offered += rd.drafts, p.kept += rd.accepted;
            p.rows += rd.rows, p.ms += rd.ms, p.leaves += rd.leaves, p.taken += rd.taken > 0;
            ++p.by_source[rd.source], p.offered_source[rd.source] += rd.drafts, p.kept_source[rd.source] += rd.accepted;
            if (dump) std::fprintf(dump, "%d %d %d %d %d %.3f %d %d\n", thinking ? 0 : 1, rd.source, rd.rows, rd.accepted,
                                   rd.drafter ? 1 : 0, rd.ms, rd.leaves, rd.taken);
            out.insert(out.end(), rd.tokens.begin(), rd.tokens.end());
            if (std::find(rd.tokens.begin(), rd.tokens.end(), kThinkEnd) != rd.tokens.end()) thinking = false;
            if (rd.finish != engine::kFinishNone) break;
        }
        const double ms = ms_since(t0);
        std::printf("gen: %zu tokens in %.0f ms = %.1f tok/s, %d rounds, drafts %lld offered %lld kept (%.1f %%)\n",
                    out.size(), ms, out.size() * 1000.0 / ms, gen.rounds(), (long long)gen.drafts_offered(),
                    (long long)gen.drafts_accepted(), 100.0 * gen.drafts_accepted() / std::max<int64_t>(1, gen.drafts_offered()));
        print_phase("think", ph[0]);
        print_phase("answer", ph[1]);
    } else if (mode == "all7") {
        if (!core->reset(0, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
        const std::span<const int32_t> prompt(ids);
        if (!core->prompt(0, prompt.first(prompt.size() - 1), nullptr, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
        int32_t anchor = ids.back();
        int32_t drafts[7]{};
        float q[7]{};
        bool have = false;
        // per phase: per slot j (tested / kept / greedy agree / sum target chance), per q bin (16)
        struct Acc {
            double n = 0, ok = 0, greedy = 0, pt = 0, q = 0;
        };
        Acc slot[2][7], qb[2][16];
        std::vector<int32_t> rows;
        engine::WindowOut wo[1];
        const auto t0 = Clock::now();
        while (static_cast<int>(out.size()) < want) {
            rows.assign(1, anchor);
            if (have) rows.insert(rows.end(), drafts, drafts + 7);
            engine::DecodeParams d = dp;
            d.budget = want - static_cast<int>(out.size());
            engine::WindowIn wi{0, rows, &d};
            wi.draft = true;
            if (!core->window(std::span(&wi, 1), engine::Mode::decode, wo, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
            const int e = wo[0].emitted;
            const int ph_i = thinking ? 0 : 1;
            if (have) {
                // rows 0..e-1 are valid (their drafts before were kept); row j tested draft j+1 against its own pick
                for (int j = 0; j < e && j < 7; ++j) {
                    engine::StepResult r;
                    if (!core->row_result(j, &r, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
                    const bool ok = wo[0].token[j] == drafts[j];
                    if (j == e - 1 && ok) break;   // cut by budget / stop, not a test
                    const double pt = target_chance(r, drafts[j], dp);
                    const int b = std::clamp(static_cast<int>(q[j] * 16), 0, 15);
                    for (Acc* a : {&slot[ph_i][j], &qb[ph_i][b]}) {
                        a->n += 1, a->ok += ok, a->greedy += r.argmax == drafts[j], a->pt += pt, a->q += q[j];
                    }
                }
                if (dump) {
                    const bool cut = wo[0].finish != engine::kFinishNone;
                    std::fprintf(dump, "%d %d", ph_i, cut ? -1 : e - 1);
                    for (int j = 0; j < 7; ++j) std::fprintf(dump, " %.5f", q[j]);
                    std::fprintf(dump, "\n");
                }
                Phase& p = ph[ph_i];
                ++p.rounds, p.tokens += e, p.offered += 7, p.kept += e - 1;
            }
            out.insert(out.end(), wo[0].token, wo[0].token + e);
            for (int j = 0; j < e; ++j)
                if (wo[0].token[j] == kThinkEnd) thinking = false;
            anchor = wo[0].token[e - 1];
            have = wo[0].drafted;
            std::copy(wo[0].draft, wo[0].draft + 7, drafts);
            std::copy(wo[0].draft_q, wo[0].draft_q + 7, q);
            if (wo[0].finish != engine::kFinishNone) break;
        }
        const double ms = ms_since(t0);
        std::printf("all7: %zu tokens in %.0f ms (%.1f tok/s, row reads included)\n", out.size(), ms, out.size() * 1000.0 / ms);
        for (int pi = 0; pi < 2; ++pi) {
            const Phase& p = ph[pi];
            if (!p.rounds) continue;
            std::printf(" %s: rounds %d tokens %d, %.2f tok/round, kept %lld of %lld\n", pi ? "answer" : "think", p.rounds,
                        p.tokens, double(p.tokens) / p.rounds, p.kept, p.offered);
            std::printf("   slot: tested  kept  greedy=argmax  mean P_target(draft)  mean q\n");
            for (int j = 0; j < 7; ++j) {
                const Acc& a = slot[pi][j];
                if (a.n) std::printf("   %d     %5.0f  %.3f  %.3f  %.3f  %.3f\n", j + 1, a.n, a.ok / a.n, a.greedy / a.n, a.pt / a.n, a.q / a.n);
            }
            std::printf("   q bin: tested  kept  greedy=argmax  mean P_target(draft)\n");
            for (int b = 0; b < 16; ++b) {
                const Acc& a = qb[pi][b];
                if (a.n) std::printf("   %.3f-%.3f %5.0f  %.3f  %.3f  %.3f\n", b / 16.0, (b + 1) / 16.0, a.n, a.ok / a.n, a.greedy / a.n, a.pt / a.n);
            }
        }
    } else if (mode == "rsdump") {
        if (!dump) return std::printf("rsdump needs a dump file\n"), 2;
        if (!core->reset(0, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
        const std::span<const int32_t> prompt(ids);
        if (!core->prompt(0, prompt.first(prompt.size() - 1), nullptr, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
        int32_t anchor = ids.back();
        engine::DraftQView Q{};
        bool have = false;
        std::vector<int32_t> rows;
        engine::WindowOut wo[1];
        long long offered = 0, kept = 0;
        const auto t0 = Clock::now();
        while (static_cast<int>(out.size()) < want) {
            rows.assign(1, anchor);
            if (have) rows.insert(rows.end(), Q.draft, Q.draft + 7);
            engine::DecodeParams d = dp;
            d.budget = want - static_cast<int>(out.size());
            engine::WindowIn wi{0, rows, &d};
            wi.draft = true;
            wi.spec = engine::kSpecDraw | (have ? engine::kSpecAccept : 0);
            if (!core->window(std::span(&wi, 1), engine::Mode::decode, wo, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
            const int e = wo[0].emitted;
            if (have) {
                // line: phase emitted finish, then per row j < 7: draft, 16 ids, 16 scores, 16 q, 20 target ids, 20 logits
                std::fprintf(dump, "%d %d %d", thinking ? 0 : 1, e, wo[0].finish);
                for (int j = 0; j < 7; ++j) {
                    engine::StepResult r;
                    if (!core->row_result(j, &r, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
                    std::fprintf(dump, " %d", Q.draft[j]);
                    for (int c = 0; c < 16; ++c) std::fprintf(dump, " %d", Q.id[j][c]);
                    for (int c = 0; c < 16; ++c) std::fprintf(dump, " %.6g", Q.v[j][c]);
                    for (int c = 0; c < 16; ++c) std::fprintf(dump, " %.6g", Q.q[j][c]);
                    for (int c = 0; c < engine::kTopK; ++c) std::fprintf(dump, " %d", r.top_id[c]);
                    for (int c = 0; c < engine::kTopK; ++c) std::fprintf(dump, " %.6g", r.top_logit[c]);
                }
                std::fprintf(dump, "\n");
                offered += 7, kept += e - 1;
                Phase& p = ph[thinking ? 0 : 1];
                ++p.rounds, p.tokens += e, p.offered += 7, p.kept += e - 1;
            }
            out.insert(out.end(), wo[0].token, wo[0].token + e);
            for (int j = 0; j < e; ++j)
                if (wo[0].token[j] == kThinkEnd) thinking = false;
            anchor = wo[0].token[e - 1];
            have = wo[0].drafted;
            if (have && !core->draft_q(0, &Q, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
            if (wo[0].finish != engine::kFinishNone) break;
        }
        std::printf("rsdump: %zu tokens in %.0f ms, drafts kept %lld of %lld\n", out.size(), ms_since(t0), kept, offered);
        print_phase("think", ph[0]);
        print_phase("answer", ph[1]);
    } else if (mode == "trace") {
        // one-row rounds with the drafter block in every round: the drafter's output (drafts, shares, alternatives)
        // for an anchor at EVERY position, plus the tokens - the input of `sim` (the tree's replay). Exactness makes
        // the tokens and the drafts the same as in any drafted run.
        if (!dump) return std::printf("trace needs a dump file\n"), 2;
        if (!core->reset(0, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
        const std::span<const int32_t> prompt(ids);
        if (!core->prompt(0, prompt.first(prompt.size() - 1), nullptr, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
        int32_t anchor = ids.back();
        engine::WindowOut wo[1];
        const auto t0 = Clock::now();
        while (static_cast<int>(out.size()) < want) {
            engine::DecodeParams d = dp;
            d.budget = 1;
            engine::WindowIn wi{0, std::span(&anchor, 1), &d};
            wi.draft = true;
            if (!core->window(std::span(&wi, 1), engine::Mode::decode, wo, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
            const int32_t t = wo[0].token[0];
            out.push_back(t);
            // line: phase token d1..d7 q1..q7 alt0..7 altq0..7 (drafts for the anchor t)
            std::fprintf(dump, "%d %d", thinking ? 0 : 1, t);
            for (int j = 0; j < 7; ++j) std::fprintf(dump, " %d", wo[0].draft[j]);
            for (int j = 0; j < 7; ++j) std::fprintf(dump, " %.6f", wo[0].draft_q[j]);
            for (int j = 0; j < engine::kDraftAlt; ++j) std::fprintf(dump, " %d", wo[0].alt[j]);
            for (int j = 0; j < engine::kDraftAlt; ++j) std::fprintf(dump, " %.6f", wo[0].alt_q[j]);
            std::fprintf(dump, "\n");
            if (t == kThinkEnd) thinking = false;
            anchor = t;
            if (wo[0].finish == engine::kFinishStop) break;
        }
        const double ms = ms_since(t0);
        std::printf("trace: %zu tokens in %.0f ms (%.1f ms per one-row round)\n", out.size(), ms, ms / out.size());
    } else {
        return std::printf("unknown mode %s\n", mode.c_str()), 2;
    }
    if (dump) std::fclose(dump);
    std::string s;
    tok.decode(out, s);
    const size_t cut = s.find("</think>");
    std::printf("thinking %zu chars; text head: %.300s\n", cut == std::string::npos ? s.size() : cut, s.c_str());
    return 0;
}
