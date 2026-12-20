// batch_probe.cpp - several requests at once through engine::Batch (design A18, M6/M8): total tok/s, drafts offered
// and kept per request, rows and ms per round; and the round-time table T(slots, rows) the batch planner's prior comes
// from. Coding tasks like the speed test's (thinking off, greedy), one per request, up to 32 at once (jobs 16..31
// repeat the 16 tasks; identity samples them). Loads the model:
// run through tools\gpu.ps1.
//
//   batch_probe speed [N ..] [tokens=T] [cost=slots|rows] [rows=R] [whole=W]   N requests at once (default 1 2 4 8 16),
//                       T tokens each (default 256); cost: the planner's round cost per slot count (slots, default)
//                       or the one-slot table with one offset (rows, the M6 planner); rows: cap per slot; whole: short
//                       prompts (<= W tokens) read whole between decode rounds (default 256; 0: in chunk parts, M6)
//   batch_probe identity [N ..] [tokens=T]   N requests at once (default 16, 8, 5; greedy and sampled mixed) give
//                       each request the tokens it gets alone (design A1, A18); exits 1 otherwise
//   batch_probe same [N ..] [tokens=T] [slots=S]   the speed test's "N at once": N copies of its C# request (T 1,
//                       top-p 0.95, top-k 20, seed 42, T tokens each, default 1536), at most S slots, the rest queued;
//                       total tok/s over the wall time
//   batch_probe rounds [reps] [slots=a,b,..]   median ms of a decode round with n slots of w rows each, without and
//                       with the drafter block (one round keeps one row per slot, so no state needs restoring)
//   batch_probe lattice <prefix> [task ..] [tokens=T]   the tree-cut study's input (tools/treecut): each task (default
//                       0..15) alone, greedy one-row rounds with the drafter block in every round, T tokens (default
//                       768); writes <prefix>task<NN>.bin: int32 count, then per reply position int32 token, int32
//                       cand[7][16], f32 lattice[7][16][16] (the drafter's block for that token as anchor)
//   batch_probe cutdata <prefix> [task ..] [tokens=T] [stride=S] [nodes=N]   the tree-cut predictor's training data
//                       (tools/treecut/train.py; needs NIBBLER_CUT_TAP=<layer>): as lattice, and at every S-th position
//                       (default 2) the best-first tree of N - 1 nodes (default 16) from the drafter's lattice, each
//                       root-to-leaf path run as a window from saved state (then restored), the tapped layer's `mixed`
//                       of every row kept. <prefix>cutNN.bin: int32 0x43555435, count; per sampled position: int32 i,
//                       nodes, per node (depth, candidate, parent, token) int32 and p f32, then (1 + nodes) x 2048 bf16
//                       rows (anchor first); at the end int32 n and the n reply tokens
//   batch_probe long [N ..] [tokens=T] [rows=R] [fixed=a,b,..]   decode at long context: one request whose prompt
//                       holds about N tokens (default 1024 8192 32768; 1K = 1024) of a real document (raw/14 of
//                       tests/golden, prompt and output, repeated) and then the first coding task (thinking off,
//                       greedy), T tokens (default 512). Prints the read time and, for the decode part only (first to
//                       last round), ms per round (mean, median), tokens and rows per round, drafts kept and tok/s.
//                       Then the prompt is read again and 30 rounds of a fixed a, b, .. rows each follow (default 1,6;
//                       drafter block on, one row kept; fixed= none: skipped): median ms, which does not depend on the
//                       text written (forms that write other text compare).
//                       Without NIBBLER_STAGE2 /
//                       NIBBLER_STAGE the serving set (kStageServe, as the server); kv8 on top: NIBBLER_STAGE2=<list>,kv8.
//                       kv= as the prompt tests (21,760 B per token for the longest N, both KV forms alike).
#include "src/model/devdirs.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "src/engine/batch.h"
#include "src/engine/core.h"
#include "src/text/tokenizer.h"
#include "tests/forward/common.h"

using namespace fp4;
using Clock = std::chrono::steady_clock;

namespace {

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

const char* kTasks[16] = {
    "Write a C# 12 class: a thread-safe LRU cache whose entries also expire after a TTL (TimeProvider). Include XML doc comments, then a few xUnit tests.",
    "Write a header-only C++20 class template: a thread-safe LRU cache whose entries also expire after a TTL (std::chrono). Include doc comments, then a few GoogleTest tests.",
    "Write an ES2023 JavaScript module for Node 22: an LRU cache whose entries also expire after a TTL, with getOrLoad(key, loader) that runs the loader only once for concurrent calls. Include JSDoc comments, then a few node:test tests.",
    "Write a Python 3.12 module: a token-bucket rate limiter usable from asyncio and from threads, with type hints and docstrings, then a few pytest tests.",
    "Write a Rust library crate: a bounded multi-producer multi-consumer queue built on Mutex and Condvar, with doc comments, then a few unit tests.",
    "Write a Go package: a worker pool with context cancellation, bounded concurrency and error collection, with doc comments, then a few table-driven tests.",
    "Write a Java 21 class: an interval tree over long ranges with insert, delete and overlap queries, with Javadoc, then a few JUnit 5 tests.",
    "Write a TypeScript 5 module: a typed event emitter with once(), off(), wildcard listeners and async listeners awaited in order, with TSDoc, then a few Vitest tests.",
    "Write a Kotlin 2 class: a persistent (immutable) red-black tree map with get, put and in-order iteration, with KDoc, then a few kotlin.test tests.",
    "Write a Swift 6 actor: a download scheduler with a concurrency limit, priorities and cancellation, with doc comments, then a few XCTest tests.",
    "Write a C11 library: a growable string builder with printf-style append and UTF-8 validation, with header comments, then a few tests using assert.",
    "Write a Python 3.12 module: a trie with prefix search, deletion and serialisation to JSON, with type hints and docstrings, then a few pytest tests.",
    "Write a Rust function set: a streaming CSV parser that handles quoted fields and embedded newlines over any BufRead, with doc comments, then unit tests.",
    "Write a C# 12 class: a min-heap based timer wheel that schedules callbacks with millisecond resolution, with XML doc comments, then a few NUnit tests.",
    "Write a Go package: a consistent-hash ring with virtual nodes and weighted members, with doc comments, then a few table-driven tests.",
    "Write a TypeScript 5 module: a retrying fetch wrapper with exponential backoff, jitter, timeouts via AbortController and typed errors, with TSDoc, then Vitest tests.",
};

std::vector<std::vector<int32_t>> prompts() {
    std::vector<std::vector<int32_t>> out;
    text::Tokenizer tok;
    std::string err;
    if (!tok.load(::fp4::model::dev_model_dir(), &err)) {
        std::printf("ERROR: tokenizer: %s\n", err.c_str());
        return out;
    }
    for (const char* t : kTasks) {
        std::vector<int32_t> ids;
        tok.encode_with_special(std::string("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n") + t +
                                    "<|im_end|>\n<|im_start|>assistant\n<think></think>",
                                ids);
        out.push_back(std::move(ids));
    }
    return out;
}

// kv=GiB ctx=tokens snap=entries anywhere on the command line (defaults: a small core; the server uses kv=4
// ctx=524288 snap=32).
double g_kv = 1.0;
int g_ctx = 4096, g_snap = 0;
int g_stage2 = -1;       // CoreOptions::stage2 (-1: from the environment)
bool g_report = false;   // "report": print the core's start-up report (placement, memory budget)

std::unique_ptr<engine::Core> open_core(int slots) {
    engine::CoreOptions o;
    o.slots = slots;
    o.max_context = g_ctx;
    o.kv_gib = g_kv;
    o.snapshots = g_snap;
    o.chunk_parts = slots > 1;
    o.multi_draft = slots > 1;
    o.stage2 = g_stage2;
    o.verbose = false;
    std::string err;
    engine::Core::pin_launch_thread();
    const auto t = Clock::now();
    auto core = engine::Core::open(o, &err);
    if (!core) std::printf("ERROR: %s\n", err.c_str());
    else
        std::printf("precision: %s; engine ready in %.2f s, %d slots\n%s", engine::stage_name(core->stage2()).c_str(),
                    ms_since(t) / 1000, slots, g_report ? core->startup_report().c_str() : "");
    return core;
}

int run_speed(const std::vector<std::string>& args) {
    std::vector<int> ns;
    int tokens = 256, max_rows = engine::kMaxWindow;
    bool slot_costs = true;
    int whole = -1;
    for (const std::string& a : args) {
        if (a.starts_with("tokens=")) tokens = std::atoi(a.c_str() + 7);
        else if (a.starts_with("rows=")) max_rows = std::atoi(a.c_str() + 5);
        else if (a.starts_with("whole=")) whole = std::atoi(a.c_str() + 6);
        else if (a == "cost=rows") slot_costs = false;
        else if (a == "cost=slots") slot_costs = true;
        else ns.push_back(std::atoi(a.c_str()));
    }
    if (ns.empty()) ns = {1, 2, 4, 8, 16};
    const auto ps = prompts();
    if (ps.size() != 16) return 1;
    const int maxn = std::clamp(*std::max_element(ns.begin(), ns.end()), 1, engine::kMaxWindowSlots);
    auto core = open_core(maxn);
    if (!core) return 1;
    for (int n : ns) {
        n = std::clamp(n, 1, maxn);
        engine::BatchConfig bc;
        bc.slots = n;
        bc.slot_costs = slot_costs;
        if (whole >= 0) bc.whole_prompt_max = whole;
        engine::Batch batch(*core, nullptr, bc);
        std::vector<engine::BatchDone> done(static_cast<size_t>(n));
        std::vector<int> got(static_cast<size_t>(n), 0);
        int finished = 0;
        double first = -1, last = 0;
        long long rows = 0, rounds_with_rows = 0;
        long long judged[8]{}, kept[8]{};   // per draft position j: rounds where draft j was looked at, kept
        const auto t0 = Clock::now();
        for (int i = 0; i < n; ++i) {
            engine::BatchRequest r;
            r.prompt = ps[static_cast<size_t>(i % 16)];
            r.cfg.sampling.temperature = 0.0f;
            r.cfg.max_tokens = tokens;
            r.cfg.max_window = max_rows;
            r.tokens = [&, i](const engine::Round& rd) {
                const double t = ms_since(t0);
                if (first < 0) first = t;
                last = t;
                got[static_cast<size_t>(i)] += static_cast<int>(rd.tokens.size());
                rows += rd.rows, ++rounds_with_rows;
                if (rd.source == engine::kSourceDflash)
                    for (int j = 1; j <= rd.drafts && j <= 7 && rd.accepted >= j - 1; ++j) ++judged[j], kept[j] += rd.accepted >= j;
            };
            r.done = [&, i](const engine::BatchDone& d) {
                done[static_cast<size_t>(i)] = d;
                ++finished;
            };
            batch.add(std::move(r));
        }
        std::string err;
        while (finished < n)
            if (!batch.step(&err)) return std::printf("ERROR: batch: %s\n", err.c_str()), 1;
        const double wall = ms_since(t0);
        long long toks = 0, rnds = 0, off = 0, acc = 0;
        double worst = 1, best = 0;
        for (const auto& d : done) {
            toks += d.generated, rnds += d.rounds, off += d.drafts_offered, acc += d.drafts_accepted;
            const double a = d.drafts_offered ? double(d.drafts_accepted) / d.drafts_offered : 0;
            worst = std::min(worst, a), best = std::max(best, a);
        }
        std::printf("%2d at once (%s costs): %lld tokens, wall %.0f ms = %.1f tok/s; decoding %.0f ms = %.1f tok/s; "
                    "%.2f tokens per request-round, %.2f rows per slot-round, drafts kept %.1f %% (requests %.1f..%.1f %%), "
                    "%llu rounds, %.1f ms per round\n",
                    n, slot_costs ? "per-slot-count" : "one-slot", toks, wall, toks * 1000.0 / wall, last - first,
                    toks * 1000.0 / std::max(1.0, last - first), double(toks) / std::max(1LL, rnds),
                    double(rows) / std::max(1LL, rounds_with_rows), off ? 100.0 * acc / off : 0.0, 100 * worst, 100 * best,
                    static_cast<unsigned long long>(batch.rounds()), (last - first) / std::max<double>(1, double(batch.rounds())));
        std::printf("   DFlash draft j kept when looked at (j = 1..7):");
        for (int j = 1; j <= 7; ++j) std::printf(" %.2f (%lld)", judged[j] ? double(kept[j]) / judged[j] : 0.0, judged[j]);
        std::printf("\n");
    }
    std::printf("RESULT PASS\n");
    return 0;
}

// The speed test's "N at once" step (Video repo LlamaServer/speed-test.ps1): N copies of one request - the C# task,
// thinking off, T 1, top-p 0.95, top-k 20, seed 42 (the server's defaults plus the test's seed), T tokens each - all
// added at once; the batch runs min(N, slots) of them and queues the rest. Total tok/s = all tokens / wall time from
// the adds to the last finish (prompts and waiting included), as the test's "together" value.
int run_same(const std::vector<std::string>& args) {
    std::vector<int> ns;
    int tokens = 1536, cap = engine::kMaxWindowSlots;
    for (const std::string& a : args) {
        if (a.starts_with("tokens=")) tokens = std::atoi(a.c_str() + 7);
        else if (a.starts_with("slots=")) cap = std::clamp(std::atoi(a.c_str() + 6), 1, engine::kMaxWindowSlots);
        else ns.push_back(std::atoi(a.c_str()));
    }
    if (ns.empty()) ns = {1, 2, 4, 8, 16};
    const auto ps = prompts();
    if (ps.size() != 16) return 1;
    const int maxn = std::min(cap, std::max(1, *std::max_element(ns.begin(), ns.end())));
    auto core = open_core(maxn);
    if (!core) return 1;
    for (int n : ns) {
        n = std::max(1, n);
        engine::BatchConfig bc;
        bc.slots = std::min(n, maxn);
        engine::Batch batch(*core, nullptr, bc);
        std::vector<engine::BatchDone> done(static_cast<size_t>(n));
        int finished = 0;
        long long rows = 0, slot_rounds = 0;
        const auto t0 = Clock::now();
        for (int i = 0; i < n; ++i) {
            engine::BatchRequest r;
            r.prompt = ps[0];
            r.cfg.sampling.temperature = 1.0f, r.cfg.sampling.top_p = 0.95f, r.cfg.sampling.top_k = 20;
            r.cfg.sampling.seed = 42;
            r.cfg.max_tokens = tokens;
            r.tokens = [&](const engine::Round& rd) { rows += rd.rows, ++slot_rounds; };
            r.done = [&, i](const engine::BatchDone& d) {
                done[static_cast<size_t>(i)] = d;
                ++finished;
            };
            batch.add(std::move(r));
        }
        std::string err;
        while (finished < n)
            if (!batch.step(&err)) return std::printf("ERROR: batch: %s\n", err.c_str()), 1;
        const double wall = ms_since(t0);
        long long toks = 0, off = 0, acc = 0;
        for (const auto& d : done) {
            if (d.finish == engine::kDoneError) return std::printf("ERROR: %s\n", d.error.c_str()), 1;
            toks += d.generated, off += d.drafts_offered, acc += d.drafts_accepted;
        }
        std::printf("SAME %2d at once (%d slots): %lld tokens, wall %.0f ms = %.1f tok/s; %llu rounds, %.1f ms per round, "
                    "%.2f tokens and %.2f rows per slot-round, drafts kept %.1f %%\n",
                    n, bc.slots, toks, wall, toks * 1000.0 / wall, static_cast<unsigned long long>(batch.rounds()),
                    wall / std::max<double>(1, double(batch.rounds())), double(toks) / std::max(1LL, slot_rounds),
                    double(rows) / std::max(1LL, slot_rounds), off ? 100.0 * acc / off : 0.0);
        std::fflush(stdout);
    }
    std::printf("RESULT PASS\n");
    return 0;
}

// Design A1/A18: N requests at once give every request the tokens it gets alone. Even requests greedy, odd ones
// sampled (T 0.7, top-p 0.95, top-k 20, seed 100 + i), T tokens each; alone = a Batch of one slot on slot 0.
std::vector<std::vector<int32_t>> run_jobs(engine::Core& core, int slots, const std::vector<int>& which, int tokens,
                                           std::string* err) {
    engine::BatchConfig bc;
    bc.slots = slots;
    engine::Batch batch(core, nullptr, bc);
    std::vector<std::vector<int32_t>> out(which.size());
    size_t finished = 0;
    const auto ps = prompts();
    for (size_t k = 0; k < which.size(); ++k) {
        const int i = which[k];
        engine::BatchRequest r;
        r.prompt = ps[static_cast<size_t>(i % 16)];   // jobs 16..31: the same tasks again, sampled with other seeds
        r.cfg.max_tokens = tokens;
        if (i % 2 || i >= 16) {
            r.cfg.sampling.temperature = 0.7f, r.cfg.sampling.top_p = 0.95f, r.cfg.sampling.top_k = 20;
            r.cfg.sampling.seed = 100 + static_cast<uint64_t>(i);
        } else {
            r.cfg.sampling.temperature = 0.0f;
        }
        r.tokens = [&, k](const engine::Round& rd) { out[k].insert(out[k].end(), rd.tokens.begin(), rd.tokens.end()); };
        r.done = [&](const engine::BatchDone& d) {
            if (d.finish == engine::kDoneError) *err = d.error;
            ++finished;
        };
        batch.add(std::move(r));
    }
    while (finished < which.size())
        if (!batch.step(err)) return {};
    return out;
}

int run_identity(const std::vector<std::string>& args) {
    int tokens = 96;
    std::vector<int> ns;
    for (const std::string& a : args) {
        if (a.starts_with("tokens=")) tokens = std::atoi(a.c_str() + 7);
        else ns.push_back(std::atoi(a.c_str()));
    }
    if (ns.empty()) ns = {16, 8, 5};
    const int maxn = std::clamp(*std::max_element(ns.begin(), ns.end()), 1, engine::kMaxWindowSlots);
    auto core = open_core(maxn);
    if (!core) return 1;
    std::string err;
    std::vector<std::vector<int32_t>> alone(static_cast<size_t>(maxn));
    for (int i = 0; i < maxn; ++i) {
        auto o = run_jobs(*core, 1, {i}, tokens, &err);
        if (o.empty() || !err.empty()) return std::printf("ERROR: %s\n", err.c_str()), 1;
        alone[static_cast<size_t>(i)] = o[0];
    }
    int failed = 0;
    for (int n : ns) {
        n = std::clamp(n, 1, maxn);
        std::vector<int> which(static_cast<size_t>(n));   // n of the requests, backwards from another start per n
        for (int k = 0; k < n; ++k) which[static_cast<size_t>(k)] = maxn - 1 - (k + n) % maxn;
        auto o = run_jobs(*core, n, which, tokens, &err);
        if (o.empty() || !err.empty()) return std::printf("ERROR: %s\n", err.c_str()), 1;
        int same = 0;
        for (size_t k = 0; k < which.size(); ++k) same += o[k] == alone[static_cast<size_t>(which[k])];
        const bool ok = same == n;
        failed += !ok;
        std::printf("CHECK %s %d at once (greedy and sampled mixed, %d tokens each): %d/%d requests equal to running alone\n",
                    ok ? "ok  " : "FAIL", n, tokens, same, n);
    }
    std::printf("RESULT %s\n", failed ? "FAIL" : "PASS");
    return failed ? 1 : 0;
}

int run_rounds(const std::vector<std::string>& args) {
    int reps = 5;
    std::vector<int> slots = {1, 2, 3, 4, 6, 8, 10, 12, 16};
    for (const std::string& a : args) {
        if (a.starts_with("slots=")) {
            slots.clear();
            for (size_t p = 6; p < a.size();) {
                slots.push_back(std::atoi(a.c_str() + p));
                const size_t c = a.find(',', p);
                if (c == std::string::npos) break;
                p = c + 1;
            }
        } else {
            reps = std::max(1, std::atoi(a.c_str()));
        }
    }
    const auto ps = prompts();
    if (ps.size() != 16) return 1;
    // up to 16 slots: the drafter form drafts for every slot, and one window drafts for at most kDraftSlotsPerCall
    const int maxn = std::min(engine::kDraftSlotsPerCall, *std::max_element(slots.begin(), slots.end()));
    auto core = open_core(maxn);
    if (!core) return 1;
    std::string err;
    // each slot reads its prompt minus its last 40 tokens; the rows of a round are the next tokens of the prompt
    std::vector<int> base(static_cast<size_t>(maxn));
    for (int s = 0; s < maxn; ++s) {
        const auto& p = ps[static_cast<size_t>(s)];
        base[static_cast<size_t>(s)] = static_cast<int>(p.size()) - 40;
        if (!core->reset(s, &err) || !core->prompt(s, std::span<const int32_t>(p.data(), static_cast<size_t>(base[static_cast<size_t>(s)])), nullptr, &err))
            return std::printf("ERROR: %s\n", err.c_str()), 1;
    }
    std::printf("%5s %5s %6s %12s %14s\n", "slots", "rows", "R", "ms", "ms + drafter");
    for (int n : slots) {
        if (n > maxn) continue;
        for (int w : {1, 2, 3, 4, 6, 8, 12, 16, 32}) {
            if (n * w > engine::kMaxWindow) continue;
            double med[2];
            for (int form = 0; form < 2; ++form) {
                std::vector<double> ms;
                for (int r = 0; r < reps + 1; ++r) {
                    std::vector<engine::WindowIn> in;
                    for (int s = 0; s < n; ++s) {
                        const auto& p = ps[static_cast<size_t>(s)];
                        int at = core->position(s);
                        if (at + w > static_cast<int>(p.size())) {   // back to the start of the probe's tokens
                            if (!core->reset(s, &err) ||
                                !core->prompt(s, std::span<const int32_t>(p.data(), static_cast<size_t>(base[static_cast<size_t>(s)])), nullptr, &err))
                                return std::printf("ERROR: %s\n", err.c_str()), 1;
                            at = core->position(s);
                        }
                        engine::WindowIn wi{s, std::span<const int32_t>(p.data() + at, static_cast<size_t>(w))};
                        wi.force_keep = 1;
                        wi.draft = form == 1;
                        in.push_back(wi);
                    }
                    std::vector<engine::WindowOut> out(in.size());
                    const auto t = Clock::now();
                    if (!core->window(in, engine::Mode::decode, out, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
                    if (r > 0) ms.push_back(ms_since(t));   // the first round after a reset is not counted
                }
                std::sort(ms.begin(), ms.end());
                med[form] = ms[ms.size() / 2];
            }
            std::printf("%5d %5d %6d %12.2f %14.2f\n", n, w, n * w, med[0], med[1]);
        }
    }
    std::printf("RESULT PASS\n");
    return 0;
}

// One request after a long prompt: how the decode round grows with the context (QSA reads the group keys of every
// position and up to 2,051 cells per row and layer; GDN's state is constant).
int run_lattice(const std::vector<std::string>& args) {
    if (args.empty()) return std::printf("lattice needs a file prefix\n"), 2;
    const std::string prefix = args[0];
    int want = 768;
    std::vector<int> tasks;
    for (size_t i = 1; i < args.size(); ++i) {
        if (args[i].starts_with("tokens=")) want = std::atoi(args[i].c_str() + 7);
        else tasks.push_back(std::clamp(std::atoi(args[i].c_str()), 0, 15));
    }
    if (tasks.empty())
        for (int t = 0; t < 16; ++t) tasks.push_back(t);
    const auto ps = prompts();
    if (ps.size() != 16) return 1;
    engine::CoreOptions o;
    o.slots = 1, o.max_context = g_ctx, o.kv_gib = g_kv, o.stage2 = g_stage2, o.verbose = false, o.test_hooks = true;
    std::string err;
    engine::Core::pin_launch_thread();
    auto core = engine::Core::open(o, &err);
    if (!core) return std::printf("ERROR: %s\n", err.c_str()), 1;
    std::printf("precision: %s\n", engine::stage_name(core->stage2()).c_str());
    std::vector<int32_t> cand(7 * 16);
    std::vector<float> lat(7 * 16 * 16);
    for (int t : tasks) {
        const auto& p = ps[static_cast<size_t>(t)];
        if (!core->reset(0, &err) || !core->prompt(0, std::span<const int32_t>(p.data(), p.size() - 1), nullptr, &err))
            return std::printf("ERROR: %s\n", err.c_str()), 1;
        char name[32];
        std::snprintf(name, sizeof name, "task%02d.bin", t);
        FILE* f = std::fopen((prefix + name).c_str(), "wb");
        if (!f) return std::printf("ERROR: cannot write %s%s\n", prefix.c_str(), name), 1;
        int32_t n = 0, anchor = p.back();
        std::fwrite(&n, 4, 1, f);
        engine::WindowOut wo[1];
        const auto t0 = Clock::now();
        for (int i = 0; i < want; ++i) {
            engine::WindowIn wi{0, std::span<const int32_t>(&anchor, 1)};
            wi.draft = true;
            if (!core->window(std::span(&wi, 1), engine::Mode::decode, wo, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
            const int32_t tok = wo[0].token[0];
            if (!core->draft_lattice(0, cand.data(), lat.data(), &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
            std::fwrite(&tok, 4, 1, f);
            std::fwrite(cand.data(), 4, cand.size(), f);
            std::fwrite(lat.data(), 4, lat.size(), f);
            ++n;
            anchor = tok;
            if (tok == engine::kEndOfTurn || tok == engine::kEndOfText) break;
        }
        std::fseek(f, 0, SEEK_SET);
        std::fwrite(&n, 4, 1, f);
        std::fclose(f);
        std::printf("task %d: prompt %zu, %d tokens in %.0f ms\n", t, p.size(), n, ms_since(t0));
    }
    return 0;
}

uint16_t to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

int run_cutdata(const std::vector<std::string>& args) {
    if (args.empty()) return std::printf("cutdata needs a file prefix\n"), 2;
    const std::string prefix = args[0];
    int want = 512, stride = 2, nodes = 16;
    std::vector<int> tasks;
    for (size_t i = 1; i < args.size(); ++i) {
        if (args[i].starts_with("tokens=")) want = std::atoi(args[i].c_str() + 7);
        else if (args[i].starts_with("stride=")) stride = std::max(1, std::atoi(args[i].c_str() + 7));
        else if (args[i].starts_with("nodes=")) nodes = std::clamp(std::atoi(args[i].c_str() + 6), 2, 32);
        else tasks.push_back(std::clamp(std::atoi(args[i].c_str()), 0, 15));
    }
    if (tasks.empty())
        for (int t = 0; t < 16; ++t) tasks.push_back(t);
    const auto ps = prompts();
    if (ps.size() != 16) return 1;
    engine::CoreOptions o;
    o.slots = 1, o.max_context = g_ctx, o.kv_gib = g_kv, o.stage2 = g_stage2, o.verbose = false, o.test_hooks = true;
    std::string err;
    engine::Core::pin_launch_thread();
    auto core = engine::Core::open(o, &err);
    if (!core) return std::printf("ERROR: %s\n", err.c_str()), 1;
    std::vector<int32_t> cand(7 * 16);
    std::vector<float> lat(7 * 16 * 16), tap(static_cast<size_t>(engine::kMaxWindow) * 2048);
    struct Node {
        int depth, c, parent, token;
        float p;
    };
    for (int t : tasks) {
        const auto& p = ps[static_cast<size_t>(t)];
        if (!core->reset(0, &err) || !core->prompt(0, std::span<const int32_t>(p.data(), p.size() - 1), nullptr, &err))
            return std::printf("ERROR: %s\n", err.c_str()), 1;
        char name[32];
        std::snprintf(name, sizeof name, "cut%02d.bin", t);
        FILE* f = std::fopen((prefix + name).c_str(), "wb");
        if (!f) return std::printf("ERROR: cannot write %s%s\n", prefix.c_str(), name), 1;
        int32_t head[2] = {0x43555435, 0};
        std::fwrite(head, 4, 2, f);
        std::vector<int32_t> reply;
        int32_t anchor = p.back();
        engine::WindowOut wo[1];
        const auto t0 = Clock::now();
        long windows = 0;
        for (int i = 0; i < want; ++i) {
            engine::WindowIn wi{0, std::span<const int32_t>(&anchor, 1)};
            wi.draft = true;
            if (!core->window(std::span(&wi, 1), engine::Mode::decode, wo, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
            const int32_t tok = wo[0].token[0];
            reply.push_back(tok);
            anchor = tok;
            if (tok == engine::kEndOfTurn || tok == engine::kEndOfText) break;
            if (i % stride) continue;
            if (!core->draft_lattice(0, cand.data(), lat.data(), &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
            // best-first tree by cumulative probability (softmax of the lattice row given the parent's candidate)
            auto prob = [&](int e, int pp, int c) {
                const float* v = &lat[(static_cast<size_t>(e) * 16 + pp) * 16];
                const float mx = *std::max_element(v, v + 16);
                double sum = 0;
                for (int k = 0; k < 16; ++k) sum += std::exp(double(v[k]) - mx);
                return std::exp(double(v[c]) - mx) / sum;
            };
            struct Cand {
                double nl;
                int e, c, parent;
                float p;
                bool operator<(const Cand& b) const { return nl > b.nl; }   // min-heap on -log P
            };
            std::vector<Cand> heap;
            for (int c = 0; c < 16; ++c) {
                const double q = prob(0, 0, c);
                heap.push_back({-std::log(std::max(q, 1e-30)), 0, c, -1, static_cast<float>(q)});
            }
            std::make_heap(heap.begin(), heap.end());
            std::vector<Node> tree;
            std::vector<double> nlv;
            while (!heap.empty() && static_cast<int>(tree.size()) < nodes - 1) {
                std::pop_heap(heap.begin(), heap.end());
                const Cand b = heap.back();
                heap.pop_back();
                const int id = static_cast<int>(tree.size());
                tree.push_back({b.e, b.c, b.parent, cand[static_cast<size_t>(b.e * 16 + b.c)], b.p});
                if (b.e + 1 < 7)
                    for (int c = 0; c < 16; ++c) {
                        const double q = prob(b.e + 1, b.c, c);
                        heap.push_back({b.nl - std::log(std::max(q, 1e-30)), b.e + 1, c, id, static_cast<float>(q)});
                        std::push_heap(heap.begin(), heap.end());
                    }
            }
            const int nn = static_cast<int>(tree.size());
            std::vector<char> has_child(static_cast<size_t>(nn), 0);
            for (const Node& nd : tree)
                if (nd.parent >= 0) has_child[static_cast<size_t>(nd.parent)] = 1;
            std::vector<uint16_t> rows(static_cast<size_t>(1 + nn) * 2048, 0);
            if (!core->save_state(0, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
            for (int leaf = 0; leaf < nn; ++leaf) {
                if (has_child[static_cast<size_t>(leaf)]) continue;
                std::vector<int> path;
                for (int v = leaf; v >= 0; v = tree[static_cast<size_t>(v)].parent) path.push_back(v);
                std::reverse(path.begin(), path.end());
                std::vector<int32_t> toks{anchor};
                for (int v : path) toks.push_back(tree[static_cast<size_t>(v)].token);
                engine::WindowIn w2{0, toks};
                w2.force_keep = 0;
                if (!core->window(std::span(&w2, 1), engine::Mode::decode, wo, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
                ++windows;
                if (!core->cut_taps(static_cast<int>(toks.size()), tap.data(), &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
                for (int k = 0; k < 2048; ++k) rows[static_cast<size_t>(k)] = to_bf16(tap[static_cast<size_t>(k)]);
                for (size_t j = 0; j < path.size(); ++j)
                    for (int k = 0; k < 2048; ++k)
                        rows[static_cast<size_t>(1 + path[j]) * 2048 + k] = to_bf16(tap[(j + 1) * 2048 + k]);
                if (!core->restore_state(0, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
            }
            const int32_t hdr[2] = {i, nn};
            std::fwrite(hdr, 4, 2, f);
            for (const Node& nd : tree) {
                const int32_t v[4] = {nd.depth, nd.c, nd.parent, nd.token};
                std::fwrite(v, 4, 4, f);
                std::fwrite(&nd.p, 4, 1, f);
            }
            std::fwrite(rows.data(), 2, rows.size(), f);
            ++head[1];
        }
        const int32_t n = static_cast<int32_t>(reply.size());
        std::fwrite(&n, 4, 1, f);
        std::fwrite(reply.data(), 4, reply.size(), f);
        std::fseek(f, 0, SEEK_SET);
        std::fwrite(head, 4, 2, f);
        std::fclose(f);
        std::printf("task %d: %d tokens, %d trees, %ld path windows, %.0f ms\n", t, n, head[1], windows, ms_since(t0));
        std::fflush(stdout);
    }
    return 0;
}

int run_long(const std::vector<std::string>& args) {
    std::vector<int> ns;
    int tokens = 512, max_rows = engine::kMaxWindow, fixed_reps = 30;
    std::vector<int> fixed = {1, 6};
    for (const std::string& a : args) {
        if (a.starts_with("tokens=")) tokens = std::atoi(a.c_str() + 7);
        else if (a.starts_with("rows=")) max_rows = std::clamp(std::atoi(a.c_str() + 5), 1, engine::kMaxWindow);
        else if (a.starts_with("fixed=")) {
            fixed.clear();
            for (size_t q = 6; q < a.size();) {
                if (const int w = std::atoi(a.c_str() + q); w >= 1 && w <= engine::kMaxWindow) fixed.push_back(w);
                const size_t c = a.find(',', q);
                if (c == std::string::npos) break;
                q = c + 1;
            }
        } else {
            int n = std::atoi(a.c_str());
            if (a.ends_with("K") || a.ends_with("k")) n *= 1024;
            ns.push_back(std::max(64, n));
        }
    }
    if (ns.empty()) ns = {1024, 8192, 32768};
    text::Tokenizer tok;
    std::string err;
    if (!tok.load(::fp4::model::dev_model_dir(), &err))
        return std::printf("ERROR: tokenizer: %s\n", err.c_str()), 1;
    ftest::Golden doc;
    if (!ftest::load_golden("raw/14_document_12000", doc)) return std::printf("ERROR: cannot read raw/14_document_12000\n"), 1;
    std::vector<int32_t> text;   // the document without special ids (Basalt's raw prompt starts with one)
    for (int32_t id : doc.prompt)
        if (!tok.is_special(id)) text.push_back(id);
    for (int32_t id : doc.output)
        if (!tok.is_special(id)) text.push_back(id);
    std::vector<int32_t> head, tail;
    tok.encode_with_special("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n"
                            "Here is a document for reference:\n\n<document>\n",
                            head);
    tok.encode_with_special(std::string("\n</document>\n\nThe document above is only background. ") + kTasks[0] +
                                "<|im_end|>\n<|im_start|>assistant\n<think></think>",
                            tail);
    const int longest = *std::max_element(ns.begin(), ns.end());
    const int ctx = (longest + tokens + 2 * engine::kMaxWindow + static_cast<int>(fixed.size()) * (fixed_reps + 1) + 255) / 256 * 256;
    g_ctx = std::max(g_ctx, ctx);
    if (g_kv == 1.0) g_kv = std::max(1.25, (g_ctx + 4096.0) * 21760.0 / (1024.0 * 1024 * 1024) + 0.5);
    if (!std::getenv("NIBBLER_STAGE2") && !std::getenv("NIBBLER_STAGE")) g_stage2 = static_cast<int>(engine::kStageServe);
    auto core = open_core(1);
    if (!core) return 1;
    std::printf("kv %.2f GiB = %d tokens, max context %d\n", g_kv, core->kv_tokens(), core->max_context());
    for (int n : ns) {
        std::vector<int32_t> p = head;
        const int body = std::max(0, n - static_cast<int>(head.size() + tail.size()));
        for (int i = 0; i < body; ++i) p.push_back(text[static_cast<size_t>(i) % text.size()]);
        p.insert(p.end(), tail.begin(), tail.end());
        engine::BatchConfig bc;
        bc.slots = 1;
        engine::Batch batch(*core, nullptr, bc);
        engine::BatchDone done;
        bool finished = false;
        std::vector<double> round_ms;
        long long rows = 0, toks = 0, dflash = 0, lookup = 0, drafts = 0, kept = 0;
        double first = -1, last = 0;
        int first_tokens = 0;
        const auto t0 = Clock::now();
        engine::BatchRequest r;
        r.prompt = p;
        r.cfg.sampling.temperature = 0.0f;
        r.cfg.max_tokens = tokens;
        r.cfg.max_window = max_rows;
        r.tokens = [&](const engine::Round& rd) {
            const double t = ms_since(t0);
            if (first < 0) {   // the round that follows the read: its time holds the prompt's end, not counted
                first = t, first_tokens = static_cast<int>(rd.tokens.size());
                return;
            }
            last = t;
            round_ms.push_back(rd.ms);
            toks += static_cast<long long>(rd.tokens.size()), rows += rd.rows;
            dflash += rd.source == engine::kSourceDflash, lookup += rd.source == engine::kSourceLookup;
            drafts += rd.drafts, kept += rd.accepted;
        };
        r.done = [&](const engine::BatchDone& d) { done = d, finished = true; };
        batch.add(std::move(r));
        while (!finished)
            if (!batch.step(&err)) return std::printf("ERROR: batch: %s\n", err.c_str()), 1;
        if (done.finish == engine::kDoneError) return std::printf("ERROR: %s\n", done.error.c_str()), 1;
        const size_t nr = round_ms.size();
        if (nr < 2) return std::printf("ERROR: %zu decode rounds\n", nr), 1;
        std::vector<double> sorted = round_ms;
        std::sort(sorted.begin(), sorted.end());
        double sum = 0;
        for (double m : round_ms) sum += m;
        const double span = last - first;   // wall time of the rounds after the first one
        std::printf("LONG ctx %6zu: read %.0f ms (%.0f tok/s); decode %zu rounds, %lld tokens (+%d in the first round) in "
                    "%.0f ms = %.1f tok/s; round %.2f ms mean, %.2f median (host), %.2f wall; %.2f tokens, %.2f rows "
                    "per round; drafts kept %.1f %% (%lld of %lld); rounds dflash %lld, lookup %lld; finish %d\n",
                    p.size(), done.prompt_ms, p.size() * 1000.0 / std::max(1.0, done.prompt_ms), nr, toks, first_tokens,
                    span, toks * 1000.0 / std::max(1.0, span), sum / static_cast<double>(nr), sorted[nr / 2],
                    span / static_cast<double>(nr), double(toks) / static_cast<double>(nr),
                    double(rows) / static_cast<double>(nr), drafts ? 100.0 * kept / drafts : 0.0, kept, drafts, dflash,
                    lookup, done.finish);
        // Rounds of a fixed number of rows (the drafter block in each, one row kept, as `rounds`): the round time
        // without the written text's effect on rows per round, so forms that write other text compare. The batch
        // reset the slot when the request ended, so the prompt is read again first.
        if (!fixed.empty() && (!core->reset(0, &err) ||
                               !core->prompt(0, std::span<const int32_t>(p.data(), p.size() - 1), nullptr, &err)))
            return std::printf("ERROR: %s\n", err.c_str()), 1;
        for (int w : fixed) {
            std::vector<double> ms;
            for (int k = 0; k <= fixed_reps; ++k) {
                const int at = core->position(0);
                engine::WindowIn wi{0, std::span<const int32_t>(text.data() + at % (text.size() - 64), static_cast<size_t>(w))};
                wi.force_keep = 1;
                wi.draft = true;
                engine::WindowOut wo[1];
                const auto t = Clock::now();
                if (!core->window(std::span(&wi, 1), engine::Mode::decode, wo, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
                if (k > 0) ms.push_back(ms_since(t));
            }
            std::sort(ms.begin(), ms.end());
            std::printf("FIXED ctx %6zu rows %2d: round %.2f ms median, %.2f min, %.2f max of %d (at position %d)\n",
                        p.size(), w, ms[ms.size() / 2], ms.front(), ms.back(), fixed_reps, core->position(0));
        }
        std::fflush(stdout);
    }
    std::printf("RESULT PASS\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> all(argv + 1, argv + argc), args;
    for (const auto& a : all)
        if (a.starts_with("kv=")) g_kv = std::atof(a.c_str() + 3);
        else if (a.starts_with("ctx=")) g_ctx = std::atoi(a.c_str() + 4);
        else if (a.starts_with("snap=")) g_snap = std::atoi(a.c_str() + 5);
        else if (a == "report") g_report = true;
        else args.push_back(a);
    if (!args.empty() && args[0] == "speed") return run_speed(std::vector<std::string>(args.begin() + 1, args.end()));
    if (!args.empty() && args[0] == "rounds") return run_rounds(std::vector<std::string>(args.begin() + 1, args.end()));
    if (!args.empty() && args[0] == "identity") return run_identity(std::vector<std::string>(args.begin() + 1, args.end()));
    if (!args.empty() && args[0] == "same") return run_same(std::vector<std::string>(args.begin() + 1, args.end()));
    if (!args.empty() && args[0] == "cutdata") return run_cutdata(std::vector<std::string>(args.begin() + 1, args.end()));
    if (!args.empty() && args[0] == "lattice") return run_lattice(std::vector<std::string>(args.begin() + 1, args.end()));
    if (!args.empty() && args[0] == "long") return run_long(std::vector<std::string>(args.begin() + 1, args.end()));
    std::printf("usage: batch_probe speed [N ..] [tokens=T] [cost=slots|rows] [rows=R] [whole=W] | rounds [reps] "
                "[slots=a,b,..] | identity [N ..] [tokens=T] | same [N ..] [tokens=T] [slots=S] | long [N ..] [tokens=T] [rows=R] [fixed=a,b,..]; anywhere: kv=GiB "
                "ctx=N snap=N report\n");
    return 2;
}
