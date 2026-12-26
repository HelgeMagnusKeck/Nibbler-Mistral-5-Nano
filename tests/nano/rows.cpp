// rows.cpp - nano_rows: what the rows of a decode step cost, part by part. The whole model with the server's options
// (trunk8, head8 + head screen, trunk4 gdp,dsa,dense,shared from the calibrated side file and mtp, mtp 1 with 32,768
// hot ids, copy 32, kv8), a code prompt per slot and a greedy continuation; then steps of windows from that
// continuation (rows that a copy window would bring), each followed by accept(1). Prints per (slots x window) the wall
// time of a step through its cached graph (median) and the GPU time of every part of the pass (Forward::profile: a
// graph with event nodes, medians), so the parts that grow per row stand out.
// Run: pwsh -File tools\gpu.ps1 -TimeoutSec 240 build\rows\bin\nano_rows.exe [--models dir] [--trunk4-file f]
//      [--shapes 1x1,1x2,1x4,1x8,1x16,1x32,8x1,8x2,8x4] [--reps 7] [--parts 1] [--moe-sparse 0] [--sparsity 0] [--ablate 1,2,..]
//      [--trunk4 gdp,dsa,dense,shared,mtp] [--mtp-hot 32768] [--bytes 0] [--rounds 0] [--prompts file] [--mk-ab 0]
//      [--place-ab P,S[,R[,F]][/P,S[,R[,F]]..]] [--fuse-ab A,B[/A,B..]] [--side-ab 0] [--ablate-ab N] [--lazy-ab 0 [--lazy-keep 0,1]] [--dump-w2 <prefix>] [--ctalog <prefix>] [--l2probe 0]
//      [--mtp 1] [--mtp-prob 0] [--prompts-esc 0] [--record file] [--rec-tokens 512] [--temp 0] [--seed 1000] [--costs 0]
//      [--cost-slots 1] [--hot-extra 1024] [--hot-fresh 0] [--top2 0] [--pend 1,2,4 [--pend-slots 1,8] [--pend-ctx 128] [--pend-reps 24]]
//      [--expert-s2 1 (with --moe-sparse 1: the experts' 2-bit scales, lever 61)] [--router8 1 (the gates as K8, lever 9)]
//      (--shapes none: no step shapes)
// --fuse-ab: steps alternating between Forward::fuse = A and B (the fused small kernels, forward.h), timed on the GPU
// (Forward::timer around the cached graph, a 256 MB memset queued before each step so that the host's preparation is not
// in the time), A B B A A B B A ..; medians of each and of the pairs' differences.
// --side-ab 1: steps alternating between Forward::routed_side as started and the other way (lever 57: the routed branch
// beside the mixer or after it), each with its own graphs, timed on the GPU like --fuse-ab. --ablate-ab N: steps
// alternating between Forward::ablate 0 and N (timing only: the values are wrong with N), the same way.
// --lazy-ab 1 with --lazy-keep K[,K..] (default 0,1; 0: the whole window): Forward::gdp_lazy off against on (lever 28,
// the GDP lazy commit), each step accepting K rows, in blocks of 4 steps per form (A B B A over the blocks, the first
// step of a block untimed), GPU time as --fuse-ab and wall time of step + accepts.
// --place-ab: steps alternating between the L2 prefetch / sparse w2 spread / prefetch row cap / sparse w2 kernel form as
// started and P bytes / S / R rows / form F (kern/prod place.cuh, moe_sparse.h; R or F left out or -1: as started). --ctalog: one step per shape with the CTA log on (a build with FP4_CTALOG for CUDA), records to
// <prefix>_<shape>.bin for tools/nano_ctalog.py (README "CTA placement under PDL").
// --bytes 1: the bytes a one-row decode step reads, part by part, from the loaded formats (start-nano.ps1 -Best's
// trunk4 groups by default). --rounds N: N greedy MTP rounds of slot 0 (draft, verify step of 2 rows, accept) per
// prompt, timing the draft and the verify step apart and counting the drafts taken, with a digest of each prompt's
// first N + 1 tokens (as many as any drafts give; greedy: the same whatever the drafts). --prompts FILE: the rounds'
// prompts from FILE (UTF-8, one user message per line, lines starting with # left out) instead of the 8 code prompts.
// NIBBLER_NANO_HOT_ORDER (forward.cpp) swaps the hot id ranking. --hot-extra R: the hot set's ring of R rows for the ids
// the slot meets (ForwardOptions::mtp_hot_extra; 0 off): --rounds and --record note each prompt's ids (Forward::hot_note)
// as the engine does, and the drafts' misses go in by themselves; --hot-fresh 1: the ring back to the ranking before
// each prompt (else it carries the earlier prompts' ids, as a running server does).
// --mtp N: the MTP option's depth (default 1; 3 for the draft depth work of lever 56). --mtp-prob 1: the draft passes
// also give each draft's probability (forward.h mtp_prob). --prompts-esc 1: \n, \t and \\ in the prompts file stand for
// a line break, a tab and a backslash (whole files in one line).
// --record FILE (lever 56's offline replay, tools/nano/mtp_replay.py): per prompt of the rounds' set, slot 0 reads it and
// writes --rec-tokens tokens (greedy, or with --temp T > 0 the server's default sampling: T, min_p 0.005, top_p 1, no
// top-k, seed --seed + prompt index, position-keyed as the engine draws), and at every position records the head's
// chain of --mtp drafts with their probabilities before one plain step feeds the token. Every draft depth policy can
// then be replayed exactly: a round that starts at a position keeps 1 + the leading drafts that equal the tokens.
// --top2 1 (with --record and --mtp 2 or 3; lever 16, a second draft beside draft 1): each line also gets the head's
// second choice for draft 1 and its probability (softmax over the hot ids; -1 0 where the row read was not draft 1's).
// --costs R: what the parts of a round cost (lever 56's replay): for --cost-slots S slots (default 1), every draft depth
// d 0 .. --mtp and every keep 1 .. d + 1, R rounds of draft (pending rows = the keep before), verify window of d + 1
// rows + argmax, accept; medians in ms, a line each ("cost ...").
// --pend P[,P..] (lever 95): a draft of depth --mtp after P rows of every slot were kept (P pending rows of the head), for
// each --pend-slots S, behind --pend-ctx tokens, --pend-reps drafts each; with and without Forward::dead_end (A B B A, the slots read again before
// each): the draft's time (medians), and whether drafts, probabilities and the last pass's logits are the same bits. Then
// the same drafts drawn as for sampled requests (lever 18: temperature 1, min-p 0.005): the time.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "src/gpu/gpu.h"
#include "src/gpu/stream.h"
#include "src/kern/gdp/gdp.h"
#include "src/kern/prod/ctalog.h"
#include "src/kern/prod/k8.h"
#include "src/kern/prod/place.cuh"
#include "src/nano/dims.h"
#include "src/nano/forward.h"
#include "src/nano/moe_sparse.h"
#include "src/nano/sample.h"
#include "src/nano/weights.h"
#include "src/text/tokenizer.h"

namespace {

using namespace fp4;
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

double median(std::vector<double> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

const char* kPrompts[] = {
    "Write a C++ class for a thread-safe bounded queue with push, pop and try_pop, and explain the locking.",
    "Write a Python function that parses an INI file into nested dictionaries, with error handling.",
    "Write a JavaScript module that implements an LRU cache with get, set and a size limit.",
    "Write a Rust program that reads a CSV file and prints the average of each numeric column.",
    "Write a C# class that retries an async operation with exponential backoff and cancellation.",
    "Write a Go HTTP handler that accepts JSON, validates two fields and stores them in a map.",
    "Write a SQL schema for a small library system with books, members and loans, and three queries.",
    "Write a TypeScript function that deep-merges two objects, with types and tests.",
};

// Bytes of a linear as loaded: K8 codes and row scales, NVFP4 codes and E4M3 scales, or BF16.
double lin_bytes(const nano::Linear& m) {
    if (m.is8()) return static_cast<double>(kern::k8_bytes(m.k8.M, m.k8.K));
    const double mk = static_cast<double>(m.bf.M) * m.bf.K;
    return m.is4() ? mk / 2 + mk / 16 : 2 * mk;
}
const char* lin_fmt(const nano::Linear& m) { return m.is8() ? "K8" : m.is4() ? "NVFP4" : "BF16"; }

// --bytes: what one decode row must read, by the parts nano_rows profiles (weights as loaded; the GDP states read and
// written; the experts and the head's rescoring depend on the step and are printed by the steps).
void print_bytes(const nano::Weights& W, const nano::Forward& F, int hot) {
    double gin = 0, gwo = 0, din = 0, dwo = 0, didx = 0, dw1 = 0, dw2 = 0, rt = 0, ld = 0, lu = 0, s1 = 0, s2 = 0;
    for (const auto& g : W.gdp) gin += lin_bytes(g.in), gwo += lin_bytes(g.wo);
    for (const auto& d : W.dsa) din += lin_bytes(d.in), dwo += lin_bytes(d.wo), didx += lin_bytes(d.idx_in) + lin_bytes(d.idx_q);
    for (const auto& d : W.dense) dw1 += lin_bytes(d.w1), dw2 += lin_bytes(d.w2);
    for (const auto& m : W.moe) rt += lin_bytes(m.gate), ld += lin_bytes(m.down), lu += lin_bytes(m.up), s1 += lin_bytes(m.sh_w1), s2 += lin_bytes(m.sh_w2);
    const double states = 2.0 * nano::kGdpLayers * gdp::kStateBytes;   // read and written once per row (window 1)
    const double screen = static_cast<double>(nano::kVocab) * nano::kDim * (0.5 + 1.0 / 16) + 4.0 * nano::kVocab;
    const auto& M = W.mtp;
    double mtp = 0;
    if (W.has_mtp())
        mtp = lin_bytes(M.proj) + lin_bytes(M.attn.in) + lin_bytes(M.attn.wo) + lin_bytes(M.moe.gate) + lin_bytes(M.moe.down) +
              lin_bytes(M.moe.up) + lin_bytes(M.moe.sh_w1) + lin_bytes(M.moe.sh_w2);
    const double hotb = static_cast<double>(hot) * nano::kDim + 4.0 * hot;   // the hot rows as K8 (head8)
    struct R { const char* name; const char* fmt; double b; };
    const R rows[] = {
        {"gdp in", W.gdp.empty() ? "-" : lin_fmt(W.gdp[0].in), gin}, {"gdp wo", W.gdp.empty() ? "-" : lin_fmt(W.gdp[0].wo), gwo},
        {"gdp states (read + write)", "f32", states},
        {"dsa in", W.dsa.empty() ? "-" : lin_fmt(W.dsa[0].in), din}, {"dsa wo", W.dsa.empty() ? "-" : lin_fmt(W.dsa[0].wo), dwo},
        {"dsa indexer products", "BF16", didx},
        {"dense w1", W.dense.empty() ? "-" : lin_fmt(W.dense[0].w1), dw1}, {"dense w2", W.dense.empty() ? "-" : lin_fmt(W.dense[0].w2), dw2},
        {"moe router", W.moe.empty() ? "-" : lin_fmt(W.moe[0].gate), rt}, {"moe latent down", W.moe.empty() ? "-" : lin_fmt(W.moe[0].down), ld},
        {"moe latent up", W.moe.empty() ? "-" : lin_fmt(W.moe[0].up), lu},
        {"shared w1", W.moe.empty() ? "-" : lin_fmt(W.moe[0].sh_w1), s1}, {"shared w2", W.moe.empty() ? "-" : lin_fmt(W.moe[0].sh_w2), s2},
        {"head (screen)", "NVFP4", screen},
    };
    double tot = 0;
    std::printf("\nbytes of a one-row decode step (weights as loaded), MB and ms at 270 GB/s:\n");
    for (const R& r : rows) {
        tot += r.b;
        std::printf("  %-28s %-6s %9.1f MB %7.3f ms\n", r.name, r.fmt, r.b / 1e6, r.b / 270e6);
    }
    std::printf("  %-28s %-6s %9.1f MB %7.3f ms   (+ the experts and the rescored head rows, printed per step)\n", "sum", "", tot / 1e6, tot / 270e6);
    std::printf("  MTP draft pass: linears %s %.1f MB, hot head %d ids K8 %.1f MB, + its 10 experts (w1 + dense w2) %.1f MB: %.3f ms at 270 GB/s\n",
                W.has_mtp() ? lin_fmt(M.proj) : "-", mtp / 1e6, hot, hotb / 1e6,
                10.0 * (nano::kExpertCodes + nano::kExpertScales) / 1e6, (mtp + hotb + 10.0 * (nano::kExpertCodes + nano::kExpertScales)) / 270e6);
    (void)F;
}

int run(int argc, char** argv) {
#ifdef _WIN32
    std::string models = "D:\\Models\\Mistral-5-Nano-95B-A7B-Preview";
    std::string t4file = "D:\\Models\\nano-w4cal\\trunk-nvfp4.safetensors";
#else
    std::string models = "/mnt/d/Models/Mistral-5-Nano-95B-A7B-Preview";
    std::string t4file = "/mnt/d/Models/nano-w4cal/trunk-nvfp4.safetensors";
#endif
    std::string shapes_s = "1x1,1x2,1x4,1x8,1x16,1x32,8x1,8x2,8x4";
    int reps = 7, gen = 40;
    bool parts = true;
    std::vector<int> ablates;  // also wall times with Forward::ablate set to each (forward.h: the bits), A B B A against 0
    bool sparsity = false;     // the experts' hidden rows: how many values are zero (ReLU), per value and per block
    bool moe_sparse = false;   // the option moe_sparse (weights and forward pass)
    bool router8 = false;      // --router8 1: the gates as K8 (weights.h)
    bool expert_s2 = false;    // --expert-s2 1 (with --moe-sparse 1): the experts' 2-bit scales (weights.h, lever 61)
    std::string t4groups = "gdp,dsa,dense,shared,mtp";   // start-nano.ps1 -Best's
    int mtp_hot = 32768, rounds = 0;
    bool bytes = false;
    std::string prompts_file;
    bool mkab = false;   // A B B A of the persistent MoE block (Forward::mk off / on / on / off), wall medians per phase
    // --place-ab P,S[,R][/P,S[,R]..]: per pair, steps alternating between kern::place as started and L2 prefetch P bytes
    // per warp in products of at most R rows (-1: as started), sparse w2 spread over S x 48 CTAs (place.cuh)
    std::vector<std::array<int, 4>> placeabs;
    std::vector<std::array<int, 2>> fuseabs;   // --fuse-ab A,B[/A,B..]
    bool l2probe = false;   // --l2probe 1: does the driver allow persisting L2 lines (cudaLimitPersistingL2CacheSize)?
    bool sideab = false;    // --side-ab 1: routed_side as started against the other way, steps alternating
    int ablateab = 0;       // --ablate-ab N: ablate 0 against N, steps alternating
    bool lazyab = false;                // --lazy-ab 1: gdp_lazy off against on, per kept count of --lazy-keep
    std::vector<int> lazykeeps{0, 1};
    std::string w2file;    // --dump-w2 <prefix>: one step's routed experts per shape for nano_w2_sparse --replay
    std::string ctafile;   // --ctalog <prefix>: one step per shape with the CTA log on, records to <prefix>_<shape>.bin
    int mtp = 1, costs = 0, cost_slots = 1, rec_tokens = 512;
    int hot_extra = nano::ForwardOptions{}.mtp_hot_extra;
    bool mtp_prob = false, prompts_esc = false, hot_fresh = false;
    bool top2 = false;   // --top2 1 (with --record; lever 16): the head's second choice for draft 1 and its probability
    std::string record;
    double temp = 0;
    unsigned long long seed = 1000;
    std::vector<int> pends, pend_slots{1};   // --pend, --pend-slots
    int pend_ctx = 128, pend_reps = 24;
    const auto int_list = [](const std::string& t) {
        std::vector<int> l;
        for (size_t p = 0; p < t.size();) {
            l.push_back(std::atoi(t.c_str() + p));
            const size_t q = t.find(',', p);
            p = q == std::string::npos ? t.size() : q + 1;
        }
        return l;
    };
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i], v = argv[i + 1];
        if (a == "--models") models = v;
        else if (a == "--trunk4-file") t4file = v;
        else if (a == "--shapes") shapes_s = v == "none" ? std::string() : v;
        else if (a == "--reps") reps = std::atoi(v.c_str());
        else if (a == "--parts") parts = std::atoi(v.c_str()) != 0;
        else if (a == "--ablate") {
            for (size_t p = 0; p < v.size();) {
                const size_t q = v.find(',', p);
                ablates.push_back(std::atoi(v.substr(p, q == std::string::npos ? std::string::npos : q - p).c_str()));
                if (q == std::string::npos) break;
                p = q + 1;
            }
        }
        else if (a == "--sparsity") sparsity = std::atoi(v.c_str()) != 0;
        else if (a == "--moe-sparse") moe_sparse = std::atoi(v.c_str()) != 0;
        else if (a == "--router8") router8 = std::atoi(v.c_str()) != 0;
        else if (a == "--expert-s2") expert_s2 = std::atoi(v.c_str()) != 0;
        else if (a == "--trunk4") t4groups = v;
        else if (a == "--mtp-hot") mtp_hot = std::atoi(v.c_str());
        else if (a == "--bytes") bytes = std::atoi(v.c_str()) != 0;
        else if (a == "--rounds") rounds = std::atoi(v.c_str());
        else if (a == "--prompts") prompts_file = v;
        else if (a == "--mk-ab") mkab = std::atoi(v.c_str()) != 0;
        else if (a == "--ctalog") ctafile = v;
        else if (a == "--dump-w2") w2file = v;
        else if (a == "--l2probe") l2probe = std::atoi(v.c_str()) != 0;
        else if (a == "--fuse-ab")
            for (size_t p = 0; p < v.size();) {
                std::array<int, 2> t{0, 0};
                std::sscanf(v.c_str() + p, "%d,%d", &t[0], &t[1]);
                fuseabs.push_back(t);
                const size_t q = v.find('/', p);
                p = q == std::string::npos ? v.size() : q + 1;
            }
        else if (a == "--mtp") mtp = std::atoi(v.c_str());
        else if (a == "--mtp-prob") mtp_prob = std::atoi(v.c_str()) != 0;
        else if (a == "--prompts-esc") prompts_esc = std::atoi(v.c_str()) != 0;
        else if (a == "--record") record = v;
        else if (a == "--rec-tokens") rec_tokens = std::atoi(v.c_str());
        else if (a == "--temp") temp = std::atof(v.c_str());
        else if (a == "--seed") seed = std::strtoull(v.c_str(), nullptr, 10);
        else if (a == "--costs") costs = std::atoi(v.c_str());
        else if (a == "--cost-slots") cost_slots = std::atoi(v.c_str());
        else if (a == "--hot-extra") hot_extra = std::atoi(v.c_str());
        else if (a == "--hot-fresh") hot_fresh = std::atoi(v.c_str()) != 0;
        else if (a == "--pend") pends = int_list(v);
        else if (a == "--pend-slots") pend_slots = int_list(v);
        else if (a == "--pend-ctx") pend_ctx = std::atoi(v.c_str());
        else if (a == "--pend-reps") pend_reps = std::atoi(v.c_str());
        else if (a == "--top2") top2 = std::atoi(v.c_str()) != 0;
        else if (a == "--side-ab") sideab = std::atoi(v.c_str()) != 0;
        else if (a == "--ablate-ab") ablateab = std::atoi(v.c_str());
        else if (a == "--lazy-ab") lazyab = std::atoi(v.c_str()) != 0;
        else if (a == "--lazy-keep") {
            lazykeeps.clear();
            for (size_t p = 0; p < v.size();) {
                lazykeeps.push_back(std::atoi(v.c_str() + p));
                const size_t q = v.find(',', p);
                p = q == std::string::npos ? v.size() : q + 1;
            }
        }
        else if (a == "--place-ab")
            for (size_t p = 0; p < v.size();) {
                std::array<int, 4> t{0, 0, -1, -1};
                std::sscanf(v.c_str() + p, "%d,%d,%d,%d", &t[0], &t[1], &t[2], &t[3]);
                placeabs.push_back(t);
                const size_t q = v.find('/', p);
                p = q == std::string::npos ? v.size() : q + 1;
            }
        else return std::printf("FAIL unknown argument %s\n", a.c_str()), 1;
    }
    std::vector<std::pair<int, int>> shapes;   // (slots, window)
    for (size_t p = 0; p < shapes_s.size();) {
        const size_t q = shapes_s.find(',', p);
        const std::string t = shapes_s.substr(p, q == std::string::npos ? std::string::npos : q - p);
        const size_t x = t.find('x');
        if (x == std::string::npos) return std::printf("FAIL shape %s (slots x window)\n", t.c_str()), 1;
        shapes.emplace_back(std::atoi(t.substr(0, x).c_str()), std::atoi(t.substr(x + 1).c_str()));
        if (q == std::string::npos) break;
        p = q + 1;
    }
    int S = 1, W = 1;
    for (auto [s, w] : shapes) S = std::max(S, s), W = std::max(W, w);
    // windows past 33 rows (lever 15's wide copy windows): one slot's window up to 128 rows, the step's rows still at
    // most 8 x 33 (ForwardOptions::step_rows), so the buffers stay as with copy 32
    if (S > 8 || W > 128 || S * W > 8 * 33 || reps < 1) return std::printf("FAIL slots 1..8, windows 1..128, slots x window <= 264\n"), 1;
    if (mtp < 1 || mtp > 3 || cost_slots < 1 || cost_slots > 8 || rec_tokens < 1) return std::printf("FAIL --mtp 1..3, --cost-slots 1..8\n"), 1;
    if (!record.empty()) mtp_prob = true;
    // draft()'s callback after the first pass runs only when a deeper pass may follow
    if (top2 && (record.empty() || mtp < 2)) return std::printf("FAIL --top2 needs --record and --mtp 2 or 3\n"), 1;

    text::Tokenizer tok;
    std::string terr;
    if (!tok.load(models, &terr)) return std::printf("FAIL tokenizer: %s\n", terr.c_str()), 1;
    std::vector<std::vector<int32_t>> prompts(8);
    for (int q = 0; q < 8; ++q) {
        const std::string t = std::string("<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"none\"}[/MODEL_SETTINGS][INST]") + kPrompts[q] + "[/INST]";
        tok.encode_with_special(t, prompts[static_cast<size_t>(q)]);
    }
    std::vector<std::vector<int32_t>> rprompts = prompts;   // the rounds' prompts
    if (!prompts_file.empty()) {
        std::FILE* pf = std::fopen(prompts_file.c_str(), "rb");
        if (!pf) return std::printf("FAIL cannot open %s\n", prompts_file.c_str()), 1;
        std::string all_text;
        char buf[4096];
        for (size_t n; (n = std::fread(buf, 1, sizeof buf, pf)) > 0;) all_text.append(buf, n);
        std::fclose(pf);
        rprompts.clear();
        for (size_t p = 0; p < all_text.size();) {
            size_t q = all_text.find('\n', p);
            if (q == std::string::npos) q = all_text.size();
            std::string line = all_text.substr(p, q - p);
            p = q + 1;
            while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
            if (line.empty() || line[0] == '#') continue;
            if (prompts_esc) {
                std::string u;
                for (size_t c = 0; c < line.size(); ++c) {
                    if (line[c] != '\\' || c + 1 == line.size()) {
                        u += line[c];
                        continue;
                    }
                    const char e = line[++c];
                    u += e == 'n' ? '\n' : e == 't' ? '\t' : e;
                }
                line = std::move(u);
            }
            rprompts.emplace_back();
            tok.encode_with_special(std::string("<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"none\"}[/MODEL_SETTINGS][INST]") + line + "[/INST]",
                                    rprompts.back());
        }
        if (rprompts.empty()) return std::printf("FAIL no prompts in %s\n", prompts_file.c_str()), 1;
    }

    auto dev = gpu::start();
    if (!dev) return std::printf("FAIL %s\n", dev.error().message.c_str()), 1;
    nano::PlanOptions po;
    po.trunk8 = true, po.head8 = true, po.head_screen = true, po.mtp = true;
    const int t4 = nano::parse_trunk4(t4groups);
    if (t4 < 0) return std::printf("FAIL --trunk4 %s\n", t4groups.c_str()), 1;
    po.trunk4 = static_cast<unsigned>(t4);
    po.trunk4_file = t4file;
    po.h16_rows = 512;
    po.moe_sparse = moe_sparse;
    po.expert_s2 = expert_s2;
    po.router8 = router8;
    auto plan = nano::make_plan(models, po);
    if (!plan) return std::printf("FAIL %s\n", plan.error().message.c_str()), 1;
    nano::ForwardOptions fo;
    fo.max_chunk = 512;
    fo.slots = 8;
    fo.max_logit_rows = 8;
    fo.max_context = 4096;
    fo.mtp = mtp;
    fo.mtp_prob = mtp_prob;
    fo.mtp_hot = mtp_hot;
    fo.mtp_hot_extra = hot_extra;
    fo.copy = std::max(32, W - 1);
    fo.step_rows = 8 * 33;
    fo.head_screen = 16384;
    fo.kv8 = true;
    fo.moe_sparse = moe_sparse;
    auto arena = gpu::Arena::create(plan->device_bytes() + nano::Forward::device_bytes(fo));
    if (!arena) return std::printf("FAIL %s\n", arena.error().message.c_str()), 1;
    auto stream = gpu::Stream::create();
    if (!stream) return std::printf("FAIL %s\n", stream.error().message.c_str()), 1;
    const auto tl = Clock::now();
    auto wr = nano::load(std::move(*plan), **arena, stream->get());
    if (!wr) return std::printf("FAIL load: %s\n", wr.error().message.c_str()), 1;
    auto fr = nano::Forward::create(**wr, **arena, fo, stream->get());
    if (!fr) return std::printf("FAIL %s\n", fr.error().message.c_str()), 1;
    nano::Forward& F = **fr;
    std::printf("loaded in %.1f s (w2 re-layout %.1f s); GPU arena %.2f GiB; 8 slots, mtp %d%s (hot %d), copy %d, head screen 16384, kv8, trunk4 %s%s\n",
                ms_since(tl) / 1000, (*wr)->stats.units_s, (*arena)->device_used() / 1073741824.0, mtp, mtp_prob ? " with probabilities" : "", mtp_hot, fo.copy,
                nano::trunk4_text(po.trunk4).c_str(), moe_sparse ? ", moe_sparse" : "");
    if (bytes) print_bytes(**wr, F, mtp_hot);
    if (l2probe) {
        int cdev = 0, l2 = 0, pmax = 0, wmax = 0;
        cudaGetDevice(&cdev);
        cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, cdev);
        cudaDeviceGetAttribute(&pmax, cudaDevAttrMaxPersistingL2CacheSize, cdev);
        cudaDeviceGetAttribute(&wmax, cudaDevAttrMaxAccessPolicyWindowSize, cdev);
        const cudaError_t e = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, static_cast<size_t>(pmax));
        size_t got = 0;
        cudaDeviceGetLimit(&got, cudaLimitPersistingL2CacheSize);
        std::printf("L2 %d KiB; persisting at most %d KiB, access window at most %d KiB; set limit %d KiB: %s, now %zu KiB\n", l2 >> 10,
                    pmax >> 10, wmax >> 10, pmax >> 10, cudaGetErrorString(e), got >> 10);
        cudaGetLastError();
        cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
        cudaGetLastError();
    }
    std::fflush(stdout);
    const float margin = nano::Forward::screen_margin(false, 1.0f, 0.005f, 1.0f, false);   // the app's sampling

    // prompts and greedy continuations (one-row steps of all slots)
    std::vector<std::vector<int32_t>> cont(8);
    std::vector<int> all(8);
    for (int i = 0; i < 8; ++i) {
        all[static_cast<size_t>(i)] = i;
        F.screen(i, 0.f);
        int32_t t = 0;
        if (auto r = F.run(i, prompts[static_cast<size_t>(i)], 1); !r) return std::printf("FAIL prompt: %s\n", r.error().message.c_str()), 1;
        if (auto r = F.argmax(std::span<int32_t>(&t, 1)); !r) return std::printf("FAIL argmax\n"), 1;
        cont[static_cast<size_t>(i)].push_back(t);
    }
    std::vector<int32_t> ids(8), am(8);
    for (int g = 0; g < gen + W + reps + 2; ++g) {
        for (int i = 0; i < 8; ++i) ids[static_cast<size_t>(i)] = cont[static_cast<size_t>(i)].back();
        if (auto r = F.step(all, ids); !r) return std::printf("FAIL step: %s\n", r.error().message.c_str()), 1;
        if (auto r = F.argmax(am); !r) return std::printf("FAIL argmax\n"), 1;
        for (int i = 0; i < 8; ++i) cont[static_cast<size_t>(i)].push_back(am[static_cast<size_t>(i)]);
    }
    std::string txt;
    tok.decode(std::span<const int32_t>(cont[0].data(), 24), txt);
    std::printf("slot 0 writes: %s ...\n", txt.c_str());
    for (int i = 0; i < 8; ++i) F.screen(i, margin);

    // The slots were fed cont[0 .. size - 2]; every window takes its rows from the continuation (the tokens' values
    // matter for the router, not their positions, which simply go on).
    std::printf("\n%-6s %5s %9s %9s | parts (GPU ms, median of %d)\n", "shape", "rows", "step ms", "prof ms", reps);
    std::vector<std::string> names;
    std::vector<std::vector<double>> table;   // per shape: part medians in names' order
    std::vector<std::pair<std::string, double>> walls;
    for (auto [ns, w] : shapes) {
        std::vector<int> sl(static_cast<size_t>(ns));
        for (int i = 0; i < ns; ++i) sl[static_cast<size_t>(i)] = i;
        std::vector<int32_t> wid(static_cast<size_t>(ns * w));
        std::vector<double> wall, prof;
        std::vector<std::pair<const char*, std::vector<double>>> pt;
        for (int rep = 0; rep < 2 * reps + 1; ++rep) {
            for (int i = 0; i < ns; ++i)
                for (int j = 0; j < w; ++j)
                    wid[static_cast<size_t>(i * w + j)] = cont[static_cast<size_t>(i)][static_cast<size_t>(4 + rep + j)];
            const bool pr = parts && rep > reps;   // reps cached-graph steps first (rep 0 captures), then profiled ones
            F.profile = pr;
            const auto t0 = Clock::now();
            if (auto r = F.step(sl, wid, w); !r) return std::printf("FAIL step %dx%d: %s\n", ns, w, r.error().message.c_str()), 1;
            const double ms = ms_since(t0);
            F.profile = false;
            for (int i = 0; i < ns; ++i)
                if (auto r = F.accept(i, 1); !r) return std::printf("FAIL accept: %s\n", r.error().message.c_str()), 1;
            if (pr) {
                double tot = 0;
                for (auto& [name, t] : F.part_times()) {
                    tot += t;
                    auto it = std::find_if(pt.begin(), pt.end(), [&](const auto& p) { return std::strcmp(p.first, name) == 0; });
                    if (it == pt.end()) pt.emplace_back(name, std::vector<double>{t});
                    else it->second.push_back(t);
                }
                prof.push_back(tot);
            } else if (rep > 0) {
                wall.push_back(ms);
            }
        }
        // one step through the router probe (no graph): the distinct experts it reads
        long long pairs = 0, distinct = 0;
        F.probe.router = [&](int moe, int, int n, const int32_t* rid, const float*) {
            if (moe < 0) return;
            std::vector<int32_t> u(rid, rid + static_cast<size_t>(n) * nano::kExpertsPerToken);
            std::sort(u.begin(), u.end());
            pairs += static_cast<long long>(u.size());
            distinct += static_cast<long long>(std::unique(u.begin(), u.end()) - u.begin());
        };
        for (int rep = reps + 1; rep < 2 * reps + 1; ++rep) {   // the profiled steps' windows
            for (int i = 0; i < ns; ++i)
                for (int j = 0; j < w; ++j)
                    wid[static_cast<size_t>(i * w + j)] = cont[static_cast<size_t>(i)][static_cast<size_t>(4 + rep + j)];
            if (auto r = F.step(sl, wid, w); !r) return std::printf("FAIL probed step: %s\n", r.error().message.c_str()), 1;
            for (int i = 0; i < ns; ++i)
                if (auto r = F.accept(i, 1); !r) return std::printf("FAIL accept: %s\n", r.error().message.c_str()), 1;
        }
        F.probe = {};
        pairs /= reps, distinct /= reps;
        const double gib = static_cast<double>(distinct) * static_cast<double>(nano::kExpertCodes + nano::kExpertScales) / 1073741824.0;
        std::printf("       experts: %lld pairs, %lld distinct (%.2f GiB, %.2f ms at 270 GB/s)\n", pairs, distinct, gib, gib * 1073741824.0 / 270e6);
        if (sparsity) {
            // zero values of h, all-zero blocks of 16 / 64 values per pair, and per expert over all its pairs
            long long vals = 0, zeros = 0, b16 = 0, z16 = 0, b64 = 0, z64 = 0, eb16 = 0, ez16 = 0, cols = 0, ecols = 0;
            double w2b = 0;   // moe_sparse decode: w2 bytes the step reads (units in use x 384 B, their 32-unit scale blocks x 768 B)
            std::vector<uint16_t> h;
            std::vector<int32_t> rids;
            F.probe.router = [&](int moe, int, int n, const int32_t* rid, const float*) {
                if (moe >= 0) rids.assign(rid, rid + static_cast<size_t>(n) * nano::kExpertsPerToken);
            };
            F.probe.expert_h = [&](int, int np, const uint16_t* dh) {
                h.resize(static_cast<size_t>(np) * nano::kExpertHidden);
                cudaMemcpy(h.data(), dh, h.size() * 2, cudaMemcpyDeviceToHost);
                for (int p = 0; p < np; ++p) {
                    const uint16_t* r = h.data() + static_cast<size_t>(p) * nano::kExpertHidden;
                    for (int k = 0; k < nano::kExpertHidden; ++k) zeros += (r[k] & 0x7fff) == 0;
                    vals += nano::kExpertHidden;
                    for (int k = 0; k < nano::kExpertHidden; k += 16) {
                        bool z = true;
                        for (int j = 0; j < 16; ++j) z = z && (r[k + j] & 0x7fff) == 0;
                        ++b16, z16 += z;
                    }
                    for (int k = 0; k < nano::kExpertHidden; k += 64) {
                        bool z = true;
                        for (int j = 0; j < 64; ++j) z = z && (r[k + j] & 0x7fff) == 0;
                        ++b64, z64 += z;
                    }
                }
                // per expert: the grouping puts an expert's pairs next to each other (ids sorted gives the runs)
                std::vector<int32_t> srt = rids;
                std::sort(srt.begin(), srt.end());
                int p = 0;
                for (size_t a = 0; a < srt.size();) {
                    size_t b = a;
                    while (b < srt.size() && srt[b] == srt[a]) ++b;
                    const int c = static_cast<int>(b - a);
                    for (int k = 0; k < nano::kExpertHidden; k += 16) {
                        bool z = true;
                        for (int q = 0; q < c && z; ++q)
                            for (int j = 0; j < 16; ++j) z = z && (h[static_cast<size_t>(p + q) * nano::kExpertHidden + k + j] & 0x7fff) == 0;
                        ++eb16, ez16 += z;
                    }
                    for (int ub = 0; ub < nano::kExpertHidden; ub += 32) {
                        int used = 0;
                        for (int k = ub; k < ub + 32; ++k) {
                            bool any = false;
                            for (int q = 0; q < c && !any; ++q) any = (h[static_cast<size_t>(p + q) * nano::kExpertHidden + k] & 0x7fff) != 0;
                            used += any;
                        }
                        w2b += used * 384.0 + (used > 0 ? 768.0 : 0.0);
                    }
                    p += c, cols += c, ++ecols;
                    a = b;
                }
            };
            for (int rep = 1; rep < 4; ++rep) {
                for (int i = 0; i < ns; ++i)
                    for (int j = 0; j < w; ++j)
                        wid[static_cast<size_t>(i * w + j)] = cont[static_cast<size_t>(i)][static_cast<size_t>(4 + rep + j)];
                if (auto r = F.step(sl, wid, w); !r) return std::printf("FAIL sparsity step: %s\n", r.error().message.c_str()), 1;
                for (int i = 0; i < ns; ++i)
                    if (auto r = F.accept(i, 1); !r) return std::printf("FAIL accept: %s\n", r.error().message.c_str()), 1;
            }
            F.probe = {};
            std::printf("       h: %.1f %% zero values; all-zero blocks per pair: of 16 %.1f %%, of 64 %.1f %%; per expert (%.2f pairs) of 16 %.1f %%\n",
                        100.0 * zeros / vals, 100.0 * z16 / b16, 100.0 * z64 / b64, static_cast<double>(cols) / ecols, 100.0 * ez16 / eb16);
            const double w1b = static_cast<double>(ecols) / 3 * (nano::kExpertMatCodes + nano::kExpertMatScales);
            std::printf("       experts per step: w1 %.1f MB, sparse w2 %.1f MB (units in use and their scale blocks): %.3f ms at 270 GB/s\n",
                        w1b / 1e6, w2b / 3 / 1e6, (w1b + w2b / 3) / 270e6);
        }
        if (!w2file.empty()) {
            // one step through the probes: per MoE layer the pairs' experts in slot order (the grouping sorts them
            // ascending) and h by slot, as int32 npairs, int32 ids[npairs], uint16 h[npairs][4096]
            const std::string fn = w2file + "_" + std::to_string(ns) + "x" + std::to_string(w) + ".bin";
            FILE* f = std::fopen(fn.c_str(), "wb");
            if (!f) return std::printf("FAIL cannot write %s\n", fn.c_str()), 1;
            std::vector<int32_t> srt;
            std::vector<uint16_t> h;
            F.probe.router = [&](int moe, int, int n, const int32_t* rid, const float*) {
                if (moe < 0) return;
                srt.assign(rid, rid + static_cast<size_t>(n) * nano::kExpertsPerToken);
                std::sort(srt.begin(), srt.end());
            };
            F.probe.expert_h = [&](int moe, int np, const uint16_t* dh) {
                if (moe < 0) return;
                h.resize(static_cast<size_t>(np) * nano::kExpertHidden);
                cudaMemcpy(h.data(), dh, h.size() * 2, cudaMemcpyDeviceToHost);
                const int32_t n32 = np;
                std::fwrite(&n32, 4, 1, f);
                std::fwrite(srt.data(), 4, srt.size(), f);
                std::fwrite(h.data(), 2, h.size(), f);
            };
            for (int i = 0; i < ns; ++i)
                for (int j = 0; j < w; ++j) wid[static_cast<size_t>(i * w + j)] = cont[static_cast<size_t>(i)][static_cast<size_t>(5 + j)];
            if (auto r = F.step(sl, wid, w); !r) return std::printf("FAIL dump step: %s\n", r.error().message.c_str()), 1;
            for (int i = 0; i < ns; ++i)
                if (auto r = F.accept(i, 1); !r) return std::printf("FAIL accept: %s\n", r.error().message.c_str()), 1;
            F.probe = {};
            std::fclose(f);
            std::printf("       w2 dump -> %s\n", fn.c_str());
        }
        if (!ctafile.empty()) {
            // one step through the cached graph with the CTA log on (ctalog.h; FP4_CTALOG builds only)
            constexpr unsigned kCap = 1u << 21;
            static ctalog::Rec* rec = nullptr;
            static unsigned* cnt = nullptr;
            if (!rec && (cudaMalloc(&rec, kCap * sizeof(ctalog::Rec)) != cudaSuccess || cudaMalloc(&cnt, 4) != cudaSuccess))
                return std::printf("FAIL ctalog alloc\n"), 1;
            auto set_all = [&](ctalog::Rec* r) {
                cudaError_t e = ctalog::set_prod(r, cnt, kCap);
                if (e == cudaSuccess) e = ctalog::set_k8(r, cnt, kCap);
                if (e == cudaSuccess) e = ctalog::set_experts(r, cnt, kCap);
                if (e == cudaSuccess) e = ctalog::set_sparse(r, cnt, kCap);
                return e;
            };
            for (int rep = 0; rep < 2; ++rep) {   // rep 0 without the log (the graph exists), rep 1 with it
                if (rep == 1) {
                    if (cudaMemset(cnt, 0, 4) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) return std::printf("FAIL ctalog reset\n"), 1;
                    if (const cudaError_t e = set_all(rec); e != cudaSuccess)
                        return std::printf("FAIL ctalog: %s (build with -DFP4_CTALOG for CUDA)\n", cudaGetErrorString(e)), 1;
                }
                for (int i = 0; i < ns; ++i)
                    for (int j = 0; j < w; ++j)
                        wid[static_cast<size_t>(i * w + j)] = cont[static_cast<size_t>(i)][static_cast<size_t>(4 + rep + j)];
                if (auto r = F.step(sl, wid, w); !r) return std::printf("FAIL ctalog step: %s\n", r.error().message.c_str()), 1;
                for (int i = 0; i < ns; ++i)
                    if (auto r = F.accept(i, 1); !r) return std::printf("FAIL accept: %s\n", r.error().message.c_str()), 1;
            }
            if (cudaDeviceSynchronize() != cudaSuccess || set_all(nullptr) != cudaSuccess) return std::printf("FAIL ctalog stop\n"), 1;
            unsigned n = 0;
            if (cudaMemcpy(&n, cnt, 4, cudaMemcpyDeviceToHost) != cudaSuccess) return std::printf("FAIL ctalog count\n"), 1;
            n = std::min(n, kCap);
            std::vector<ctalog::Rec> h(n);
            if (n && cudaMemcpy(h.data(), rec, n * sizeof(ctalog::Rec), cudaMemcpyDeviceToHost) != cudaSuccess) return std::printf("FAIL ctalog copy\n"), 1;
            const std::string fn = ctafile + "_" + std::to_string(ns) + "x" + std::to_string(w) + ".bin";
            FILE* f = std::fopen(fn.c_str(), "wb");
            if (!f || std::fwrite(h.data(), sizeof(ctalog::Rec), n, f) != n) return std::printf("FAIL ctalog write %s\n", fn.c_str()), 1;
            std::fclose(f);
            std::printf("       ctalog: %u CTA records -> %s\n", n, fn.c_str());
        }
        for (const auto& placeab : placeabs) {
            // A and B alternate step by step (the drift of a GPU session hits both alike): each has its own graphs
            // (Forward::graph_tag), captured once with its settings
            const int keep[4] = {kern::place::prefetch(), kern::place::sparse(), kern::place::prefetch_rows(), nano::k::experts_w2_form()};
            const int rows_b = placeab[2] < 0 ? keep[2] : placeab[2];
            const int form_b = placeab[3] < 0 ? keep[3] : placeab[3];
            auto apply = [&](bool on) {
                kern::place::set_prefetch(on ? placeab[0] : keep[0]);
                kern::place::set_sparse(on ? placeab[1] : keep[1]);
                kern::place::set_prefetch_rows(on ? rows_b : keep[2]);
                nano::k::experts_w2_set_form(on ? form_b : keep[3]);
                F.graph_tag = on ? 1u : 0u;
            };
            F.drop_graphs();
            std::vector<double> v0, v1, dif;
            double last = 0;
            for (int rep = 0; rep < 2 * (2 * reps + 2); ++rep) {   // the first two capture
                const bool on = ((rep >> 1) & 1) != (rep & 1);      // A B B A A B B A ..
                apply(on);
                for (int i = 0; i < ns; ++i)
                    for (int j = 0; j < w; ++j)
                        wid[static_cast<size_t>(i * w + j)] = cont[static_cast<size_t>(i)][static_cast<size_t>(4 + (rep >> 1) + j)];
                const auto t0 = Clock::now();
                if (auto r = F.step(sl, wid, w); !r) return std::printf("FAIL step (place): %s\n", r.error().message.c_str()), 1;
                const double ms = ms_since(t0);
                if (rep >= 4) {
                    (on ? v1 : v0).push_back(ms);
                    if (rep & 1) dif.push_back(on ? ms - last : last - ms);
                }
                last = ms;
                for (int i = 0; i < ns; ++i)
                    if (auto r = F.accept(i, 1); !r) return std::printf("FAIL accept: %s\n", r.error().message.c_str()), 1;
            }
            apply(false);
            F.graph_tag = 0;
            F.drop_graphs();
            std::printf("       place (prefetch %d up to %d rows, sparse %d, w2 form %d / %d up to %d, %d, %d), %zu steps each, alternating: A %.3f, B %.3f ms (%+.2f %%); pairs B - A median %+.3f ms\n",
                        keep[0], keep[2], keep[1], keep[3], placeab[0], rows_b, placeab[1], form_b, v0.size(), median(v0),
                        median(v1), 100.0 * (median(v1) - median(v0)) / median(v0), median(dif));
            std::fflush(stdout);
        }
        for (const auto& fab : fuseabs) {
            // A and B alternate step by step, each through its own cached graph (fuse is part of the key), timed on the GPU
            static void* busy = nullptr;
            static cudaEvent_t ev[2] = {};
            constexpr size_t kBusy = 256u << 20;
            if (!busy && (cudaMalloc(&busy, kBusy) != cudaSuccess || cudaEventCreate(&ev[0]) != cudaSuccess || cudaEventCreate(&ev[1]) != cudaSuccess))
                return std::printf("FAIL --fuse-ab: GPU timer memory\n"), 1;
            const int keep = F.fuse;
            F.timer[0] = ev[0], F.timer[1] = ev[1];
            std::vector<double> g0, g1, w0, w1, dif;
            double last = 0;
            for (int rep = 0; rep < 2 * (2 * reps + 2); ++rep) {   // the first four capture
                const bool on = ((rep >> 1) & 1) != (rep & 1);      // A B B A A B B A ..
                F.fuse = on ? fab[1] : fab[0];
                for (int i = 0; i < ns; ++i)
                    for (int j = 0; j < w; ++j)
                        wid[static_cast<size_t>(i * w + j)] = cont[static_cast<size_t>(i)][static_cast<size_t>(4 + (rep >> 1) + j)];
                if (cudaMemsetAsync(busy, 0, kBusy, F.stream()) != cudaSuccess) return std::printf("FAIL memset\n"), 1;
                const auto t0 = Clock::now();
                if (auto r = F.step(sl, wid, w); !r) return std::printf("FAIL step (fuse): %s\n", r.error().message.c_str()), 1;
                const double ms = ms_since(t0);
                float gms = 0.f;
                if (cudaEventElapsedTime(&gms, ev[0], ev[1]) != cudaSuccess) return std::printf("FAIL step timer\n"), 1;
                if (rep >= 4) {
                    (on ? g1 : g0).push_back(gms);
                    (on ? w1 : w0).push_back(ms);
                    if (rep & 1) dif.push_back(on ? gms - last : last - gms);
                }
                last = gms;
                for (int i = 0; i < ns; ++i)
                    if (auto r = F.accept(i, 1); !r) return std::printf("FAIL accept: %s\n", r.error().message.c_str()), 1;
            }
            F.fuse = keep;
            F.timer[0] = F.timer[1] = nullptr;
            std::printf("       fuse %d / %d, %zu steps each, alternating: GPU A %.3f, B %.3f ms (%+.2f %%), pairs B - A median %+.3f ms; "
                        "wall A %.3f, B %.3f\n",
                        fab[0], fab[1], g0.size(), median(g0), median(g1), 100.0 * (median(g1) - median(g0)) / median(g0), median(dif),
                        median(w0), median(w1));
            std::fflush(stdout);
        }
        // A B B A A B B A .. step by step (the session's drift hits both alike), GPU time like --fuse-ab; set(on) picks B,
        // whose graphs have keys of their own (routed_side, ablate)
        auto alternate = [&](auto&& set, double& ma, double& mb, double& md, size_t& count) -> int {
            static void* busy = nullptr;
            static cudaEvent_t ev[2] = {};
            constexpr size_t kBusy = 256u << 20;
            if (!busy && (cudaMalloc(&busy, kBusy) != cudaSuccess || cudaEventCreate(&ev[0]) != cudaSuccess || cudaEventCreate(&ev[1]) != cudaSuccess))
                return std::printf("FAIL alternating: GPU timer memory\n"), 1;
            F.timer[0] = ev[0], F.timer[1] = ev[1];
            std::vector<double> v0, v1, dif;
            double last = 0;
            for (int rep = 0; rep < 2 * (2 * reps + 2); ++rep) {   // the first four capture
                const bool on = ((rep >> 1) & 1) != (rep & 1);
                set(on);
                for (int i = 0; i < ns; ++i)
                    for (int j = 0; j < w; ++j)
                        wid[static_cast<size_t>(i * w + j)] = cont[static_cast<size_t>(i)][static_cast<size_t>(4 + (rep >> 1) + j)];
                if (cudaMemsetAsync(busy, 0, kBusy, F.stream()) != cudaSuccess) return std::printf("FAIL memset\n"), 1;
                if (auto r = F.step(sl, wid, w); !r) return std::printf("FAIL step (alternating): %s\n", r.error().message.c_str()), 1;
                float gms = 0.f;
                if (cudaEventElapsedTime(&gms, ev[0], ev[1]) != cudaSuccess) return std::printf("FAIL step timer\n"), 1;
                if (rep >= 4) {
                    (on ? v1 : v0).push_back(gms);
                    if (rep & 1) dif.push_back(on ? gms - last : last - gms);
                }
                last = gms;
                for (int i = 0; i < ns; ++i)
                    if (auto r = F.accept(i, 1); !r) return std::printf("FAIL accept: %s\n", r.error().message.c_str()), 1;
            }
            set(false);
            F.timer[0] = F.timer[1] = nullptr;
            ma = median(v0), mb = median(v1), md = median(dif), count = v0.size();
            return 0;
        };
        if (sideab) {
            const bool keep = F.routed_side;
            double a = 0, b = 0, d = 0;
            size_t c = 0;
            if (alternate([&](bool on) { F.routed_side = on ? !keep : keep; }, a, b, d, c)) return 1;
            std::printf("       side (routed branch beside the mixer: A %s, B %s; side_ok %d), %zu steps each, alternating: GPU A %.3f, B %.3f ms (%+.2f %%); pairs B - A median %+.3f ms\n",
                        keep ? "on" : "off", keep ? "off" : "on", F.side_ok() ? 1 : 0, c, a, b, 100.0 * (b - a) / a, d);
            std::fflush(stdout);
        }
        if (ablateab) {
            double a = 0, b = 0, d = 0;
            size_t c = 0;
            if (alternate([&](bool on) { F.ablate = on ? ablateab : 0; }, a, b, d, c)) return 1;
            std::printf("       ablate %d, %zu steps each, alternating: GPU A (0) %.3f, B %.3f ms (%+.2f %%); pairs B - A median %+.3f ms\n", ablateab, c,
                        a, b, 100.0 * (b - a) / a, d);
            std::fflush(stdout);
        }
        // gdp_lazy off against on (lever 28): blocks of 4 steps per form, A B B A A B B A .. over the blocks, every step
        // accepting K rows (0: all). A lazy step pays for the rows its predecessor left pending (their replay), so a form
        // keeps its steps together; a block's first step is not timed (it replays what the other form left). GPU time as
        // --fuse-ab; wall time of step + accepts as well (an eager copy window's replay runs in accept()).
        if (lazyab)
            for (int lk : lazykeeps) {
                static void* busy = nullptr;
                static cudaEvent_t ev[2] = {};
                constexpr size_t kBusy = 256u << 20;
                if (!busy && (cudaMalloc(&busy, kBusy) != cudaSuccess || cudaEventCreate(&ev[0]) != cudaSuccess || cudaEventCreate(&ev[1]) != cudaSuccess))
                    return std::printf("FAIL --lazy-ab: GPU timer memory\n"), 1;
                const bool was = F.gdp_lazy;
                const int keep = lk <= 0 || lk > w ? w : lk;
                F.timer[0] = ev[0], F.timer[1] = ev[1];
                std::vector<double> g0, g1, w0, w1;
                for (int blk = 0, g = 0; blk < 2 * (2 * reps + 2); ++blk) {   // the first four warm up (and capture)
                    const bool on = ((blk >> 1) & 1) != (blk & 1);
                    F.gdp_lazy = on;
                    for (int st = 0; st < 4; ++st, ++g) {
                        for (int i = 0; i < ns; ++i)
                            for (int j = 0; j < w; ++j)
                                wid[static_cast<size_t>(i * w + j)] = cont[static_cast<size_t>(i)][static_cast<size_t>(4 + g % gen + j)];
                        if (cudaMemsetAsync(busy, 0, kBusy, F.stream()) != cudaSuccess) return std::printf("FAIL memset\n"), 1;
                        const auto t0 = Clock::now();
                        if (auto r = F.step(sl, wid, w); !r) return std::printf("FAIL step (lazy): %s\n", r.error().message.c_str()), 1;
                        for (int i = 0; i < ns; ++i)
                            if (auto r = F.accept(i, keep); !r) return std::printf("FAIL accept: %s\n", r.error().message.c_str()), 1;
                        const double ms = ms_since(t0);
                        float gms = 0.f;
                        if (cudaEventElapsedTime(&gms, ev[0], ev[1]) != cudaSuccess) return std::printf("FAIL step timer\n"), 1;
                        if (blk >= 4 && st > 0) (on ? g1 : g0).push_back(gms), (on ? w1 : w0).push_back(ms);
                    }
                }
                F.gdp_lazy = was;
                F.timer[0] = F.timer[1] = nullptr;
                const double a = median(g0), b = median(g1);
                std::printf("       gdp_lazy off / on, keep %d of %d, %zu steps each in blocks: GPU A %.3f, B %.3f ms (%+.2f %%, %+.3f ms); "
                            "wall with accept A %.3f, B %.3f (%+.2f %%)\n",
                            keep, w, g0.size(), a, b, 100.0 * (b - a) / a, b - a, median(w0), median(w1),
                            100.0 * (median(w1) - median(w0)) / median(w0));
                std::fflush(stdout);
            }
        if (mkab) {
            if (!F.mk_ok()) return std::printf("FAIL --mk-ab: the persistent MoE block does not cover these formats\n"), 1;
            double med[4];
            std::vector<double> v0, v1;
            for (int phase = 0; phase < 4; ++phase) {
                const bool on = phase == 1 || phase == 2;
                F.mk = on;
                std::vector<double> v;
                for (int rep = 0; rep < reps + 1; ++rep) {
                    for (int i = 0; i < ns; ++i)
                        for (int j = 0; j < w; ++j)
                            wid[static_cast<size_t>(i * w + j)] = cont[static_cast<size_t>(i)][static_cast<size_t>(4 + rep + j)];
                    const auto t0 = Clock::now();
                    if (auto r = F.step(sl, wid, w); !r) return std::printf("FAIL step (mk %d): %s\n", on ? 1 : 0, r.error().message.c_str()), 1;
                    if (rep > 0) v.push_back(ms_since(t0));
                    for (int i = 0; i < ns; ++i)
                        if (auto r = F.accept(i, 1); !r) return std::printf("FAIL accept: %s\n", r.error().message.c_str()), 1;
                }
                med[phase] = median(v);
                (on ? v1 : v0).insert((on ? v1 : v0).end(), v.begin(), v.end());
            }
            F.mk = false;
            std::printf("       mk A B B A: %.3f %.3f %.3f %.3f ms; off %.3f, on %.3f: %+.2f %%\n", med[0], med[1], med[2], med[3], median(v0),
                        median(v1), 100.0 * (median(v1) - median(v0)) / median(v0));
            std::fflush(stdout);
        }
        for (int ab : ablates) {
            // A B B A: steps without and with the ablation, the medians of each
            std::vector<double> v0, v1;
            for (int phase = 0; phase < 4; ++phase) {
                const bool on = phase == 1 || phase == 2;
                F.ablate = on ? ab : 0;
                for (int rep = 0; rep < reps + 1; ++rep) {
                    for (int i = 0; i < ns; ++i)
                        for (int j = 0; j < w; ++j)
                            wid[static_cast<size_t>(i * w + j)] = cont[static_cast<size_t>(i)][static_cast<size_t>(4 + rep + j)];
                    const auto t0 = Clock::now();
                    if (auto r = F.step(sl, wid, w); !r) return std::printf("FAIL ablated step: %s\n", r.error().message.c_str()), 1;
                    if (rep > 0) (on ? v1 : v0).push_back(ms_since(t0));
                    for (int i = 0; i < ns; ++i)
                        if (auto r = F.accept(i, 1); !r) return std::printf("FAIL accept: %s\n", r.error().message.c_str()), 1;
                }
            }
            F.ablate = 0;
            std::printf("       ablate %2d: step %.3f ms against %.3f: %.3f ms less\n", ab, median(v1), median(v0), median(v0) - median(v1));
        }
        char label[16];
        std::snprintf(label, sizeof label, "%dx%d", ns, w);
        std::printf("%-6s %5d %9.2f %9.2f |", label, ns * w, median(wall), median(prof));
        std::vector<double> row;
        for (auto& [name, v] : pt) {
            auto it = std::find(names.begin(), names.end(), std::string(name));
            if (it == names.end()) names.emplace_back(name), it = names.end() - 1;
            const size_t k = static_cast<size_t>(it - names.begin());
            if (row.size() <= k) row.resize(k + 1, 0);
            row[k] = median(v);
            std::printf(" %s %.2f;", name, median(v));
        }
        std::printf("\n");
        std::fflush(stdout);
        table.push_back(row);
        walls.emplace_back(label, median(wall));
    }
    if (parts) {
        std::printf("\n%-24s", "part \\ shape");
        for (auto& [l, ms] : walls) std::printf(" %7s", l.c_str());
        std::printf("\n%-24s", "step wall (graph)");
        for (auto& [l, ms] : walls) std::printf(" %7.2f", ms);
        std::printf("\n");
        for (size_t k = 0; k < names.size(); ++k) {
            std::printf("%-24s", names[k].c_str());
            for (auto& row : table) std::printf(" %7.2f", k < row.size() ? row[k] : 0.0);
            std::printf("\n");
        }
    }
    if (!record.empty()) {
        // lever 56's record: at every position the head's chain of `mtp` drafts and their probabilities, then one plain
        // step that feeds the token (so every position gets a chain; a policy's rounds are replayed from them)
        std::FILE* rf = std::fopen(record.c_str(), "wb");
        if (!rf) return std::printf("FAIL cannot write %s\n", record.c_str()), 1;
        const int D = mtp;
        nano::Sampler sampler;
        nano::SampleParams sp;
        sp.temperature = static_cast<float>(temp), sp.top_p = 1.0f, sp.min_p = 0.005f, sp.top_k = 0;
        std::vector<float> lrow(static_cast<size_t>(nano::kVocab));
        std::vector<float> hrow(static_cast<size_t>(nano::kVocab));   // --top2: the head's row over the hot ids
        long long top2_miss = 0;   // --top2: positions whose row's argmax was not draft 1 (a2 -1 written)
        std::vector<int32_t> hist, d(static_cast<size_t>(D));
        std::vector<float> pr(static_cast<size_t>(D));
        long long all_tokens = 0;
        const auto trec = Clock::now();
        for (int q = 0; q < static_cast<int>(rprompts.size()); ++q) {
            const std::vector<int32_t>& pq = rprompts[static_cast<size_t>(q)];
            if (auto r = F.reset(0); !r) return std::printf("FAIL reset\n"), 1;
            if (hot_fresh) F.hot_reset();
            F.screen(0, temp > 0 ? margin : 0.f);
            sp.seed = seed + static_cast<unsigned long long>(q);
            hist = pq;
            auto choose = [&](int32_t& t) -> bool {
                if (temp <= 0) return static_cast<bool>(F.argmax(std::span<int32_t>(&t, 1)));
                if (cudaMemcpy(lrow.data(), F.logits(), lrow.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
                t = sampler.choose(lrow, sp, hist, static_cast<uint32_t>(hist.size()));
                return true;
            };
            int32_t t = 0;
            if (auto r = F.run(0, pq, 1); !r) return std::printf("FAIL prompt: %s\n", r.error().message.c_str()), 1;
            F.hot_note(pq);
            if (!choose(t)) return std::printf("FAIL first token\n"), 1;
            std::fprintf(rf, "P %d %zu %.3f %llu\nI", q, pq.size(), temp, static_cast<unsigned long long>(sp.seed));
            for (int32_t x : pq) std::fprintf(rf, " %d", x);
            std::fprintf(rf, "\n");
            int g = 0;
            for (; g < rec_tokens; ++g) {
                hist.push_back(t);
                if (t == text::tekken::kEos || g + 1 == rec_tokens) {   // the last token: no round starts after it
                    std::fprintf(rf, "T %d\n", t);
                    ++g;
                    break;
                }
                const int sl = 0;
                // --top2 (lever 16): after the first pass the head's logits of its one row are still in F.logits() (over
                // the hot ids); their two largest and the second's softmax probability, before the deeper passes
                int32_t a2 = -1;
                float p2 = 0.f;
                bool top2_ok = true;
                auto second = [&](int, int k, float) {
                    if (k != 0 || !top2) return true;
                    const int H = F.mtp_hot();
                    if (H <= 0 || cudaMemcpy(hrow.data(), F.logits(), static_cast<size_t>(H) * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
                        top2_ok = false;
                        return true;
                    }
                    int b1 = 0, b2 = -1;
                    for (int j = 1; j < H; ++j) {
                        if (hrow[static_cast<size_t>(j)] > hrow[static_cast<size_t>(b1)]) b2 = b1, b1 = j;
                        else if (b2 < 0 || hrow[static_cast<size_t>(j)] > hrow[static_cast<size_t>(b2)]) b2 = j;
                    }
                    // the row read must be the one draft 1 came from (one pending row per position here)
                    if (F.hot_ids()[static_cast<size_t>(b1)] != d[0]) {
                        ++top2_miss;
                        return true;
                    }
                    double sum = 0;
                    for (int j = 0; j < H; ++j) sum += std::exp(static_cast<double>(hrow[static_cast<size_t>(j)] - hrow[static_cast<size_t>(b1)]));
                    a2 = F.hot_ids()[static_cast<size_t>(b2)];
                    p2 = static_cast<float>(std::exp(static_cast<double>(hrow[static_cast<size_t>(b2)] - hrow[static_cast<size_t>(b1)])) / sum);
                    return true;
                };
                if (auto r = F.draft(std::span<const int>(&sl, 1), std::span<const int32_t>(&t, 1), D, d, pr, second); !r)
                    return std::printf("FAIL draft: %s\n", r.error().message.c_str()), 1;
                if (!top2_ok) return std::printf("FAIL the head's row after the first pass\n"), 1;
                if (auto r = F.step(std::span<const int>(&sl, 1), std::span<const int32_t>(&t, 1)); !r)
                    return std::printf("FAIL step: %s\n", r.error().message.c_str()), 1;
                std::fprintf(rf, "T %d", t);
                for (int k = 0; k < D; ++k) std::fprintf(rf, " %d", d[static_cast<size_t>(k)]);
                for (int k = 0; k < D; ++k) std::fprintf(rf, " %.5f", pr[static_cast<size_t>(k)]);
                if (top2) std::fprintf(rf, " %d %.5f", a2, p2);
                std::fprintf(rf, "\n");
                if (!choose(t)) return std::printf("FAIL token\n"), 1;
            }
            std::fprintf(rf, "E %d\n", g);
            std::fflush(rf);
            all_tokens += g;
            std::printf("record, prompt %d: %zu prompt tokens, %d written (%.0f s so far)\n", q, pq.size(), g, ms_since(trec) / 1000);
            std::fflush(stdout);
        }
        std::fclose(rf);
        std::printf("record: %zu prompts, %lld tokens to %s\n", rprompts.size(), all_tokens, record.c_str());
        if (top2) std::printf("record: --top2, %lld positions without a second choice (the row read was not draft 1's)\n", top2_miss);
    }
    if (costs > 0) {
        // the parts of MTP rounds by draft depth and keep: drafts of `CS` slots (pending rows = the previous round's keep),
        // a verify window of d + 1 rows each, accept(keep); the window's rows are the drafts, the next token row keep - 1's
        const int CS = cost_slots;
        std::vector<int> sl(static_cast<size_t>(CS));
        std::vector<int32_t> t(static_cast<size_t>(CS));
        for (int i = 0; i < CS; ++i) sl[static_cast<size_t>(i)] = i, t[static_cast<size_t>(i)] = cont[static_cast<size_t>(i)].back();
        for (int i = 0; i < CS; ++i) F.screen(i, 0.f);
        std::vector<int32_t> d(static_cast<size_t>(CS * mtp)), win, vam;
        std::vector<float> pr(static_cast<size_t>(CS * mtp));
        for (int dep = 0; dep <= mtp; ++dep) {
            for (int keep = 1; keep <= dep + 1; ++keep) {
                std::vector<double> td, ts, ta;
                for (int rep = 0; rep < costs + 3; ++rep) {
                    const auto t0 = Clock::now();
                    if (auto r = F.draft(sl, t, dep, d, mtp_prob ? std::span<float>(pr) : std::span<float>()); !r)
                        return std::printf("FAIL draft: %s\n", r.error().message.c_str()), 1;
                    const auto t1 = Clock::now();
                    win.clear();
                    for (int i = 0; i < CS; ++i) {
                        win.push_back(t[static_cast<size_t>(i)]);
                        for (int k = 0; k < dep; ++k) win.push_back(d[static_cast<size_t>(i * dep + k)]);
                    }
                    if (auto r = F.step(sl, win, dep + 1); !r) return std::printf("FAIL step: %s\n", r.error().message.c_str()), 1;
                    vam.assign(win.size(), 0);
                    if (auto r = F.argmax(vam); !r) return std::printf("FAIL argmax\n"), 1;
                    const auto t2 = Clock::now();
                    for (int i = 0; i < CS; ++i) {
                        if (auto r = F.accept(i, keep); !r) return std::printf("FAIL accept: %s\n", r.error().message.c_str()), 1;
                        t[static_cast<size_t>(i)] = vam[static_cast<size_t>(i * (dep + 1) + keep - 1)];
                    }
                    const auto t3 = Clock::now();
                    if (rep >= 3) {   // the first rounds capture graphs and bring the pending rows to `keep`
                        td.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                        ts.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
                        ta.push_back(std::chrono::duration<double, std::milli>(t3 - t2).count());
                    }
                }
                std::printf("cost slots %d depth %d keep %d: draft %.3f (pending %d) step %.3f (window %d) accept %.3f ms (medians of %d)\n", CS, dep,
                            keep, median(td), keep, median(ts), dep + 1, median(ta), costs);
                std::fflush(stdout);
            }
        }
    }
    bool pend_same = true;
    for (const int PS : pend_slots) {
        // drafts behind P kept rows per slot, the older ones cache-only (dead_end) or through the whole head
        if (pends.empty()) break;
        if (PS < 1 || PS > 8 || pend_ctx < 64 || pend_ctx > 3600) return std::printf("FAIL --pend-slots 1..8, --pend-ctx 64..3600\n"), 1;
        const size_t pps = static_cast<size_t>(PS);
        std::vector<int> sl(pps);
        std::vector<std::vector<int32_t>> text(pps);   // per slot: its prompt and continuation, over and over
        for (int i = 0; i < PS; ++i) {
            const size_t si = static_cast<size_t>(i);
            sl[si] = i;
            while (text[si].size() < 4096) {
                text[si].insert(text[si].end(), prompts[si].begin(), prompts[si].end());
                text[si].insert(text[si].end(), cont[si].begin(), cont[si].end());
            }
        }
        const size_t cols = static_cast<size_t>(F.mtp_hot() > 0 ? F.mtp_hot() : nano::kVocab);
        std::vector<float> lg(cols * pps);
        nano::Sampler smp;
        nano::SampleParams sp;
        nano::DraftQ dq;
        sp.temperature = 1.0f, sp.top_p = 1.0f, sp.top_k = 0, sp.min_p = 0.005f;
        nano::CandBuffers qc;
        if (qc.alloc(PS) != cudaSuccess) return std::printf("FAIL pinned memory\n"), 1;
        const std::vector<float> qT(pps, sp.temperature), qrel(pps, nano::Sampler::draft_rel(sp));
        const nano::DraftPick pick{qc, qT, qrel, [&](int, int k, std::span<const float> vals, std::span<const int32_t> ids, float m) {
                                       return smp.draft(vals, ids, m, sp, 1000, k, dq);
                                   }};
        for (const int P : pends) {
            const int R = std::min(pend_reps, (4000 - pend_ctx) / P);
            if (P < 1 || P > 33 || P * PS > 8 * 33 || R < 4) return std::printf("FAIL --pend %d\n", P), 1;
            std::vector<double> tm[3];
            uint64_t dig[5] = {};
            const long long cap0 = F.graph_stats().captures;
            const double capms0 = F.graph_stats().capture_ms;
            size_t free0 = 0, free1 = 0, total = 0;
            cudaMemGetInfo(&free0, &total);
            for (int leg = 0; leg < 5; ++leg) {   // A B B A: with the dead ends, without, without, with; then drawn drafts
                F.dead_end = leg == 0 || leg >= 3;
                uint64_t h = 14695981039346656037ull;
                auto mix = [&](const void* x, size_t bytes) {
                    const auto* b = static_cast<const uint8_t*>(x);
                    for (size_t k = 0; k < bytes; ++k) h = (h ^ b[k]) * 1099511628211ull;
                };
                F.hot_reset();
                for (int i : sl) {
                    if (auto r = F.reset(i); !r) return std::printf("FAIL reset\n"), 1;
                    if (auto r = F.run(i, std::span<const int32_t>(text[static_cast<size_t>(i)].data(), static_cast<size_t>(pend_ctx)), 1); !r)
                        return std::printf("FAIL prompt: %s\n", r.error().message.c_str()), 1;
                }
                std::vector<int32_t> win(pps * static_cast<size_t>(P)), nx(pps), d(pps * static_cast<size_t>(mtp));
                std::vector<float> pr(d.size());
                for (size_t i = 0; i < pps; ++i) nx[i] = text[i][static_cast<size_t>(pend_ctx)];
                if (auto r = F.draft(sl, nx, 0, {}); !r)   // the prompt's last row out of the head's pending ones
                    return std::printf("FAIL draft: %s\n", r.error().message.c_str()), 1;
                for (int rep = 0; rep < R; ++rep) {
                    const size_t at = static_cast<size_t>(pend_ctx + rep * P);
                    for (size_t i = 0; i < pps; ++i) {
                        for (size_t j = 0; j < static_cast<size_t>(P); ++j) win[i * static_cast<size_t>(P) + j] = text[i][at + j];
                        nx[i] = text[i][at + static_cast<size_t>(P)];
                    }
                    if (auto r = F.step(sl, win, P); !r) return std::printf("FAIL step: %s\n", r.error().message.c_str()), 1;
                    for (int i : sl)
                        if (auto r = F.accept(i, P); !r) return std::printf("FAIL accept: %s\n", r.error().message.c_str()), 1;
                    if (cudaStreamSynchronize(F.stream()) != cudaSuccess) return std::printf("FAIL sync\n"), 1;
                    const auto t0 = Clock::now();
                    if (auto r = F.draft(sl, nx, mtp, d, mtp_prob ? std::span<float>(pr) : std::span<float>(), {}, {}, leg == 4 ? &pick : nullptr); !r)
                        return std::printf("FAIL draft: %s\n", r.error().message.c_str()), 1;
                    if (rep > 1) tm[leg == 4 ? 2 : F.dead_end ? 0 : 1].push_back(ms_since(t0));
                    mix(d.data(), d.size() * 4), mix(pr.data(), pr.size() * 4);
                    // the last pass's logits: with one pass and no dead ends the slots' rows lie behind their older rows
                    const size_t r0 = mtp == 1 && !F.dead_end ? pps * static_cast<size_t>(P - 1) : 0;
                    if (cudaMemcpy(lg.data(), F.logits() + r0 * cols, lg.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return std::printf("FAIL logits\n"), 1;
                    mix(lg.data(), lg.size() * 4);
                }
                dig[leg] = h;
            }
            F.dead_end = true;
            cudaMemGetInfo(&free1, &total);
            const bool same = dig[0] == dig[1] && dig[0] == dig[2] && dig[0] == dig[3];
            pend_same = pend_same && same;
            const double a = median(tm[0]), b = median(tm[1]);
            std::printf("pend slots %d, %2d rows each (%3d in all), depth %d, behind %d tokens: draft %.3f ms, without the dead ends %.3f (%+.3f ms); "
                        "drafts, probabilities, logits %016llx %s; %lld graphs captured in %.1f ms, %.1f MiB; drawn %.3f ms\n",
                        PS, P, PS * P, mtp, pend_ctx, a, b, a - b, static_cast<unsigned long long>(dig[0]), same ? "the same bits" : "DIFFER",
                        F.graph_stats().captures - cap0, F.graph_stats().capture_ms - capms0,
                        (static_cast<double>(free0) - static_cast<double>(free1)) / 1048576.0, median(tm[2]));
            std::fflush(stdout);
        }
    }
    if (rounds > 0) {
        // greedy MTP rounds of slot 0 on each prompt: draft, verify step [t, d], keep 1 + (d taken), as the engine does
        std::vector<double> tdraft, tstep, tacc, tround;
        std::vector<double> tdraft_hot;   // the drafts that gathered ring rows first (the rest are in tdraft too)
        long long drafted = 0, taken = 0, tokens = 0;
        uint64_t digest_all = 14695981039346656037ull;   // FNV-1a over every prompt's tokens
        for (int q = 0; q < static_cast<int>(rprompts.size()); ++q) {
            if (auto r = F.reset(0); !r) return std::printf("FAIL reset\n"), 1;
            if (hot_fresh) F.hot_reset();
            F.screen(0, 0.f);
            int32_t t = 0, d = 0;
            if (auto r = F.run(0, rprompts[static_cast<size_t>(q)], 1); !r) return std::printf("FAIL prompt: %s\n", r.error().message.c_str()), 1;
            F.hot_note(rprompts[static_cast<size_t>(q)]);
            if (auto r = F.argmax(std::span<int32_t>(&t, 1)); !r) return std::printf("FAIL argmax\n"), 1;
            long long qd = 0, qt = 0;
            uint64_t digest = 14695981039346656037ull;
            int mixed = 0;   // the first rounds + 1 tokens: as many as any drafts give
            auto mix = [&](int32_t x) {
                if (mixed++ > rounds) return;
                for (int b = 0; b < 4; ++b) {
                    digest = (digest ^ ((static_cast<uint32_t>(x) >> (8 * b)) & 0xff)) * 1099511628211ull;
                    digest_all = (digest_all ^ ((static_cast<uint32_t>(x) >> (8 * b)) & 0xff)) * 1099511628211ull;
                }
            };
            mix(t);
            for (int k = 0; k < rounds; ++k) {
                const int sl = 0;
                const long long fl0 = F.hot_stats().flushes;
                const auto t0 = Clock::now();
                if (auto r = F.draft(std::span<const int>(&sl, 1), std::span<const int32_t>(&t, 1), 1, std::span<int32_t>(&d, 1)); !r)
                    return std::printf("FAIL draft: %s\n", r.error().message.c_str()), 1;
                const auto t1 = Clock::now();
                const bool flushed = F.hot_stats().flushes != fl0;
                const int32_t w2[2] = {t, d};
                if (auto r = F.step(std::span<const int>(&sl, 1), std::span<const int32_t>(w2, 2), 2); !r)
                    return std::printf("FAIL verify: %s\n", r.error().message.c_str()), 1;
                int32_t vm[2] = {};
                if (auto r = F.argmax(std::span<int32_t>(vm, 2)); !r) return std::printf("FAIL argmax\n"), 1;
                const auto t2 = Clock::now();
                const int keep = vm[0] == d ? 2 : 1;
                for (int j = 0; j < keep; ++j) mix(vm[j]);
                if (auto r = F.accept(0, keep); !r) return std::printf("FAIL accept: %s\n", r.error().message.c_str()), 1;
                const auto t3 = Clock::now();
                t = vm[keep - 1];
                ++qd, qt += keep;
                if (k > 2) {   // the first rounds capture graphs
                    tdraft.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                    if (flushed) tdraft_hot.push_back(tdraft.back());
                    tstep.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
                    tacc.push_back(std::chrono::duration<double, std::milli>(t3 - t2).count());
                    tround.push_back(std::chrono::duration<double, std::milli>(t3 - t0).count());
                }
            }
            std::printf("rounds, prompt %d: %lld rounds, %lld tokens, drafts taken %.1f %%, tokens %016llx\n", q, qd, qt, 100.0 * (qt - qd) / qd,
                        static_cast<unsigned long long>(digest));
            drafted += qd, tokens += qt, taken += qt - qd;
        }
        const double rm = median(tround);
        std::printf("rounds: %lld, drafts taken %.2f %%, %.3f tokens per round; median ms: draft %.2f, verify step + argmax %.2f, accept %.3f, "
                    "round %.2f (%.1f tok/s)\n",
                    drafted, 100.0 * taken / drafted, static_cast<double>(tokens) / drafted, median(tdraft), median(tstep), median(tacc), rm,
                    static_cast<double>(tokens) / drafted / rm * 1000);
        std::printf("rounds: tokens of all prompts %016llx\n", static_cast<unsigned long long>(digest_all));
        double dmean = 0;
        for (double x : tdraft) dmean += x;
        dmean /= std::max<size_t>(1, tdraft.size());
        std::printf("rounds: hot ring %d rows%s: %lld ids put in, %lld drafts gathered rows first (%lld rows); timed drafts: mean %.3f ms, "
                    "median %.3f, of the %zu that gathered first median %.3f\n", F.hot_ring(), hot_fresh ? " (fresh per prompt)" : "",
                    F.hot_stats().noted, F.hot_stats().flushes, F.hot_stats().rows, dmean, median(tdraft), tdraft_hot.size(), median(tdraft_hot));
        {   // the ring's rows on the device are the head's rows of the ids it maps drafts to
            auto hc = F.hot_check();
            if (!hc) return std::printf("FAIL hot check: %s\n", hc.error().message.c_str()), 1;
            std::printf("rounds: hot ring rows against the head: %s\n", *hc ? "PASS" : "FAIL");
            if (!*hc) return 1;
        }
        // one-row steps of the same slot for the cost of a row without drafts
        std::vector<double> t1x1;
        int32_t t = 0;
        for (int k = 0; k < 40; ++k) {
            const int sl = 0;
            const auto t0 = Clock::now();
            if (auto r = F.step(std::span<const int>(&sl, 1), std::span<const int32_t>(&t, 1)); !r) return std::printf("FAIL step\n"), 1;
            if (auto r = F.argmax(std::span<int32_t>(&t, 1)); !r) return std::printf("FAIL argmax\n"), 1;
            if (k > 2) t1x1.push_back(ms_since(t0));
        }
        std::printf("plain one-row step + argmax (mtp pending rows flushed by the head as needed): median %.2f ms\n", median(t1x1));
    }
    const auto& ss = F.screen_stats();
    std::printf("screen: %lld steps, %lld rows, %lld fallback steps, %lld rescored\n", ss.steps, ss.rows, ss.fallback_steps, ss.rescored);
    if (!pend_same) return std::printf("FAIL --pend: the drafts differ\n"), 1;
    std::printf("PASS (a measurement; nothing checked but that every step ran%s)\n", pends.empty() ? "" : ", and --pend's bits");
    return 0;
}

}  // namespace

int main(int argc, char** argv) { return run(argc, argv); }
