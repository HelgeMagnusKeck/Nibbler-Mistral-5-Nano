// hostcache_tests.cpp - the conversation cache's host tier (src/engine/README "Host tier", CoreOptions::host_cache_gib):
// evicted conversations kept in pinned Windows RAM and copied back; and (evict) what a full snapshot pool gives up first.
//   engine_hostcache_tests copy         copy rates between device memory and pinned Windows RAM (no model): the copy
//                                       engine in one-page pieces (one call each, and one cudaMemcpyBatchAsync) and
//                                       whole, device <-> host and host -> host
//   engine_hostcache_tests identity     multi-turn conversations (agent/01, agent/07, chat/03 with its reply cut):
//                    turns 2 and 3 resumed from the host tier (every conversation evicted there before the turn) give
//                    the same tokens, the same state after the prompt read (fingerprints) and the same cached count
//                    as resumed from the GPU pool; a fork from a system prompt kept in the host tier; a writer that
//                    decodes while a restore runs keeps its tokens; more conversations than the tier holds (its LRU).
//   engine_hostcache_tests evict        a full snapshot pool (8 entries, no host tier) with 4 conversations of 3 turns
//                    turn by turn (2 send replies back whole: takeovers; 2 cut them: forks): single entries of idle
//                    conversations go before whole conversations (src/engine/snap_victim.h, lever 35); every later
//                    turn resumes at its previous turn's header or later and gives the same tokens and state as the
//                    conversation alone; only older versions of conversations (branched) are evicted whole.
//   engine_hostcache_tests speed N      a conversation of ~N prompt tokens, resumed after eviction: time to the first
//                    token from a cold read (= a re-read) and from the host tier alone; beside a writer from the GPU
//                    pool, from the host tier and read again; the writer's speed and longest gap meanwhile.
// The model runs with the environment's settings (NIBBLER_STAGE2, NIBBLER_PROMPT_*): run through tools\gpu.ps1.
#include <cuda_runtime.h>
#ifdef _WIN32
#include <windows.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <memory>
#include <string>
#include <vector>

#include "src/engine/batch.h"
#include "src/engine/cache.h"
#include "src/engine/core.h"
#include "src/model/devdirs.h"
#include "src/text/tokenizer.h"
#include "tests/forward/common.h"

using namespace fp4;
using namespace fp4::ftest;

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

#define CK(x)                                                                              \
    do {                                                                                   \
        cudaError_t e_ = (x);                                                              \
        if (e_ != cudaSuccess) {                                                           \
            std::printf("ERROR: %s: %s (line %d)\n", #x, cudaGetErrorString(e_), __LINE__); \
            return 1;                                                                      \
        }                                                                                  \
    } while (0)

// ------------------------------------------------------------------------------------------------ copy

int run_copy() {
    const size_t piece = 256ull * 11680;   // one kv8 page
    const size_t n = 192;                  // 192 pages = 47K tokens' worth (574 MB)
    const size_t bytes = piece * n;
    void *dev = nullptr, *host = nullptr, *host2 = nullptr;
    CK(cudaMalloc(&dev, bytes));
    CK(cudaHostAlloc(&host, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostAlloc(&host2, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaMemset(dev, 1, bytes));
    std::memset(host, 2, bytes);
    std::memset(host2, 3, bytes);
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    struct Kind {
        const char* name;
        void* dst;
        const void* src;
        bool pieces;
    } kinds[] = {
        {"device -> host, 3 MB pieces", host, dev, true},   {"host -> device, 3 MB pieces", dev, host, true},
        {"device -> host, one copy", host, dev, false},     {"host -> device, one copy", dev, host, false},
        {"host -> host, 3 MB pieces", host2, host, true},   {"host -> host, one copy", host2, host, false},
    };
    for (const Kind& k : kinds) {
        double best = 1e9, call_ms = 0;
        for (int rep = 0; rep < 5; ++rep) {
            CK(cudaEventRecord(a, s));
            const auto t0 = Clock::now();
            if (k.pieces)
                for (size_t i = 0; i < n; ++i)
                    CK(cudaMemcpyAsync(static_cast<char*>(k.dst) + i * piece, static_cast<const char*>(k.src) + i * piece,
                                       piece, cudaMemcpyDefault, s));
            else
                CK(cudaMemcpyAsync(k.dst, k.src, bytes, cudaMemcpyDefault, s));
            const double c = ms_since(t0);
            CK(cudaEventRecord(b, s));
            CK(cudaEventSynchronize(b));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, a, b));
            if (ms < best) best = ms, call_ms = c;
        }
        std::printf("  %-30s %7.2f ms for %.0f MB = %6.1f GB/s (the calls took %.2f ms on the host)\n", k.name, best,
                    bytes / 1e6, bytes / 1e6 / best, call_ms);
    }
    // the same pieces as one batch call (cudaMemcpyBatchAsync), with and without the overlap hint
    for (const Kind& k : kinds) {
        if (!k.pieces) continue;
        for (unsigned flags : {0u, static_cast<unsigned>(cudaMemcpyFlagPreferOverlapWithCompute)}) {
            std::vector<void*> d(n);
            std::vector<const void*> sr(n);
            std::vector<size_t> sz(n, piece);
            for (size_t i = 0; i < n; ++i)
                d[i] = static_cast<char*>(k.dst) + i * piece, sr[i] = static_cast<const char*>(k.src) + i * piece;
            cudaMemcpyAttributes at{};
            at.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
            at.flags = flags;
            size_t idx = 0;
            double best = 1e9, call_ms = 0;
            for (int rep = 0; rep < 5; ++rep) {
                CK(cudaEventRecord(a, s));
                const auto t0 = Clock::now();
                CK(cudaMemcpyBatchAsync(d.data(), sr.data(), sz.data(), n, &at, &idx, 1, s));
                const double c = ms_since(t0);
                CK(cudaEventRecord(b, s));
                CK(cudaEventSynchronize(b));
                float ms = 0;
                CK(cudaEventElapsedTime(&ms, a, b));
                if (ms < best) best = ms, call_ms = c;
            }
            std::printf("  %-30s %7.2f ms for %.0f MB = %6.1f GB/s (the call took %.2f ms on the host)%s\n", k.name, best,
                        bytes / 1e6, bytes / 1e6 / best, call_ms, flags ? ", overlap hint" : ", batch");
        }
    }
    cudaStreamDestroy(s);
    cudaFree(dev);
    cudaFreeHost(host);
    cudaFreeHost(host2);
    std::printf("RESULT PASS\n");
    return 0;
}

// ------------------------------------------------------------------------------------------------ model runs

std::unique_ptr<engine::Core> open_core(int slots, int ctx, double kv_gib, int snapshots, double host_gib, bool hooks) {
    engine::CoreOptions o;
    o.slots = slots;
    o.max_context = ctx;
    o.kv_gib = kv_gib;
    o.test_hooks = hooks;
    o.snapshots = snapshots;
    o.host_cache_gib = host_gib;
    o.chunk_parts = slots > 1;
    o.multi_draft = slots > 1;
    o.verbose = false;
    std::string err;
    engine::Core::pin_launch_thread();
    const auto t = Clock::now();
    auto core = engine::Core::open(o, &err);
    if (!core) {
        std::printf("ERROR: %s\n", err.c_str());
        return core;
    }
    std::printf("engine ready in %.1f s: %s%s, %d slots, KV %d tokens, %d snapshots of %.1f MiB, host tier %d blocks of "
                "%.2f MiB (%.2f GiB, %d blocks per snapshot)\n",
                ms_since(t) / 1000, engine::stage_name(core->stage2()).c_str(), core->prompt_k8() ? " prompt_k8" : "",
                slots, core->kv_tokens(), core->snapshot_count(), core->snapshot_bytes() / 1048576.0, core->host_blocks(),
                core->host_block_bytes() / 1048576.0, core->host_blocks() * double(core->host_block_bytes()) / (1 << 30),
                core->host_snapshot_blocks());
    return core;
}

std::string fp_str(const engine::Fingerprint& f) {
    return std::format("pos {} gdn {:016x} tail {:016x} kv {:016x} ring {:016x} draft {:016x}", f.pos, f.gdn, f.tail, f.kv,
                       f.ring, f.draft);
}

engine::GenConfig greedy(int max_tokens) {
    engine::GenConfig c;
    c.max_tokens = max_tokens;
    c.sampling.temperature = 0.0f;
    return c;
}

struct Outcome {
    std::vector<int32_t> tokens;
    engine::BatchDone done;
    engine::Fingerprint fp;
    bool have_fp = false;
    std::vector<std::pair<double, int>> at;   // (ms since the run started, tokens so far) per round with tokens
    double first_ms = -1;                     // ms since the run started: the first tokens
};

struct Job {
    std::vector<int32_t> prompt;
    engine::GenConfig cfg;
    int add_after_tokens = -1;   // >= 0: added once job 0 has written this many tokens (else at the start)
    double linger_ms = -1;       // >= 0: cancelled this long after every other job is done
};

// Runs the jobs through one Batch until all are done.
bool run_batch(engine::Core& core, engine::ConvCache* cache, const std::vector<Job>& jobs, std::vector<Outcome>& out,
               bool fingerprints, std::vector<double>* added_ms = nullptr) {
    engine::BatchConfig bc;
    engine::Batch batch(core, cache, bc);
    out.assign(jobs.size(), Outcome{});
    std::vector<bool> added(jobs.size(), false), finished(jobs.size(), false);
    if (added_ms) added_ms->assign(jobs.size(), 0.0);
    const auto t0 = Clock::now();
    double last_done = 0;
    auto add = [&](size_t i) {
        engine::BatchRequest r;
        r.prompt = jobs[i].prompt;
        r.cfg = jobs[i].cfg;
        r.tokens = [&, i](const engine::Round& rd) {
            out[i].tokens.insert(out[i].tokens.end(), rd.tokens.begin(), rd.tokens.end());
            const double ms = ms_since(t0);
            if (out[i].first_ms < 0) out[i].first_ms = ms;
            out[i].at.emplace_back(ms, static_cast<int>(out[i].tokens.size()));
        };
        r.done = [&, i](const engine::BatchDone& d) {
            out[i].done = d;
            finished[i] = true;
            last_done = ms_since(t0);
        };
        if (fingerprints)
            r.prompt_read = [&, i](int slot) {
                std::string e;
                out[i].have_fp = core.fingerprint(slot, &out[i].fp, &e);
                if (!out[i].have_fp) std::printf("ERROR: fingerprint: %s\n", e.c_str());
            };
        if (jobs[i].linger_ms >= 0)
            r.cancelled = [&, i] {
                for (size_t j = 0; j < jobs.size(); ++j)
                    if (j != i && !finished[j]) return false;
                return ms_since(t0) - last_done >= jobs[i].linger_ms;
            };
        batch.add(std::move(r));
        added[i] = true;
        if (added_ms) (*added_ms)[i] = ms_since(t0);
    };
    for (;;) {
        for (size_t i = 0; i < jobs.size(); ++i)
            if (!added[i] && (jobs[i].add_after_tokens < 0 || static_cast<int>(out[0].tokens.size()) >= jobs[i].add_after_tokens ||
                              finished[0]))
                add(i);
        bool all = true;
        for (size_t i = 0; i < jobs.size(); ++i) all = all && added[i] && finished[i];
        if (all) break;
        std::string err;
        if (!batch.step(&err)) {
            std::printf("ERROR: batch: %s\n", err.c_str());
            return false;
        }
    }
    for (size_t i = 0; i < jobs.size(); ++i)
        if (out[i].done.finish == engine::kDoneError) {
            std::printf("ERROR: request %zu: %s\n", i, out[i].done.error.c_str());
            return false;
        }
    return true;
}

Outcome run_one(engine::Core& core, engine::ConvCache* cache, const std::vector<int32_t>& prompt, int max_tokens, bool* ok,
                bool fingerprints = true) {
    std::vector<Outcome> out;
    *ok = run_batch(core, cache, {Job{prompt, greedy(max_tokens)}}, out, fingerprints) && *ok;
    return out.empty() ? Outcome{} : out[0];
}

std::vector<int32_t> next_turn(const text::Tokenizer& tok, std::vector<int32_t> prompt, std::vector<int32_t> reply,
                               const char* msg) {
    if (!reply.empty() && reply.back() == engine::kEndOfTurn) reply.pop_back();
    prompt.insert(prompt.end(), reply.begin(), reply.end());
    std::vector<int32_t> tail;
    tok.encode_with_special(std::string("<|im_end|>\n<|im_start|>user\n") + msg + "<|im_end|>\n<|im_start|>assistant\n", tail);
    prompt.insert(prompt.end(), tail.begin(), tail.end());
    return prompt;
}

const char* kUserTurns[] = {
    "Thanks. Now explain in two sentences what you just did.",
    "Good. Please list three possible next steps as a short numbered list.",
    "Write a short Python function that adds two numbers.",
};

bool agent_prompt(const char* name, std::vector<int32_t>& ids) {
    std::string text;
    if (!read_file(std::string(FP4_REPO_DIR) + "/tests/golden/basalt/agent/" + name + ".json", text)) return false;
    json::Document d;
    json::ParseOptions po;
    po.max_nodes = 1u << 22;
    if (!d.parse(text, po)) return false;
    for (const auto& v : d.root()["prompt"]["token_ids"].items()) ids.push_back(static_cast<int32_t>(v.as_int64()));
    return !ids.empty();
}

void print_stats(const engine::ConvCache& c) {
    const engine::ConvCache::Stats s = c.stats();
    std::printf("  cache: %lld hits, %lld evictions; host tier: %d conversations in %d of %d blocks, %lld saves (%.2f GB), "
                "%lld restores (%.2f GB, %.1f ms from queueing to done in all), %lld dropped, %lld too large, %.1f ms "
                "waited\n",
                static_cast<long long>(s.hits), static_cast<long long>(s.evictions), s.host_conversations,
                s.host_blocks_used, s.host_blocks, static_cast<long long>(s.host_saves), s.host_out_gb,
                static_cast<long long>(s.host_restores), s.host_in_gb, s.host_restore_ms, static_cast<long long>(s.host_drops),
                static_cast<long long>(s.host_too_large), s.host_wait_ms);
}

// ------------------------------------------------------------------------------------------------ identity

int run_identity() {
    text::Tokenizer tok;
    std::string err;
    if (!tok.load(::fp4::model::dev_model_dir(), &err)) return std::printf("ERROR: tokenizer: %s\n", err.c_str()), 1;
    std::vector<int32_t> p_a1, p_a7;
    Golden c3;
    if (!agent_prompt("01_off_call", p_a1) || !agent_prompt("07_high_call", p_a7) || !load_golden("chat/03_code_python", c3))
        return std::printf("ERROR: cannot read the golden prompts\n"), 1;
    auto core = open_core(2, 8192, 1.0, 12, 1.5, true);
    if (!core) return 1;
    if (core->host_blocks() == 0) return std::printf("ERROR: no host tier\n"), 1;
    Checks ck;
    bool ok = true;
    auto same = [&](const char* what, const Outcome& g, const Outcome& h) {
        const bool tok_ok = g.tokens == h.tokens;
        const bool fp_ok = g.have_fp && h.have_fp && g.fp == h.fp;
        std::printf("  %-36s prompt %5d, cached %5d (GPU %5d), %3zu tokens %s, state %s; ttft %.1f ms (GPU %.1f ms)\n", what,
                    h.done.prompt_tokens, h.done.cached, g.done.cached, h.tokens.size(), tok_ok ? "equal" : "DIFFER",
                    fp_ok ? "equal" : "DIFFERS", h.done.ttft_ms, g.done.ttft_ms);
        if (!fp_ok) std::printf("      GPU  %s\n      host %s\n", fp_str(g.fp).c_str(), fp_str(h.fp).c_str());
        ck.expect(tok_ok, "%s: tokens differ from the GPU pool's", what);
        ck.expect(fp_ok, "%s: state after the prompt read differs from the GPU pool's", what);
        ck.expect(g.done.cached == h.done.cached, "%s: %d tokens cached, GPU pool %d", what, h.done.cached, g.done.cached);
    };
    struct Conv {
        const char* name;
        std::vector<int32_t> turn1;
        bool verbatim;
    };
    const std::vector<Conv> convs = {{"agent/01 (tool call)", p_a1, true}, {"agent/07 (thinking)", p_a7, true},
                                     {"chat/03 (reply cut)", c3.prompt, false}};
    for (const Conv& cv : convs) {
        std::printf("%s:\n", cv.name);
        Outcome g[3], h[3];
        for (int pass = 0; pass < 2 && ok; ++pass) {
            const bool host = pass == 1;
            auto cache = std::make_unique<engine::ConvCache>(*core);
            cache->set_host(host);
            Outcome* o = host ? h : g;
            std::vector<int32_t> prompt = cv.turn1;
            for (int t = 0; t < 3 && ok; ++t) {
                if (t > 0) {
                    std::vector<int32_t> reply = o[t - 1].tokens;
                    if (!cv.verbatim) reply.resize(std::min<size_t>(reply.size(), 5));   // the client sends back less
                    prompt = next_turn(tok, prompt, reply, kUserTurns[t - 1]);
                    if (host && !cache->evict_all_to_host(&err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
                }
                o[t] = run_one(*core, cache.get(), prompt, 32, &ok);
            }
            if (host) print_stats(*cache);
            {
                const engine::ConvCache::Stats st = cache->stats();
                ck.expect(st.hits == 2 && st.takeovers + st.forks == st.hits, "%s: %lld hits = %lld takeovers + %lld forks", cv.name,
                          static_cast<long long>(st.hits), static_cast<long long>(st.takeovers), static_cast<long long>(st.forks));
            }
            if (host) {
                const engine::ConvCache::Stats st = cache->stats();
                ck.expect(st.host_restores == 2, "%s: %lld restores from the host tier, expected 2", cv.name,
                          static_cast<long long>(st.host_restores));
            }
            cache->make_room(1 << 30);   // every conversation out: its pages and snapshots back to the core
        }
        if (!ok) return 1;
        same("turn 1 (nothing cached)", g[0], h[0]);
        same("turn 2 from the host tier", g[1], h[1]);
        same("turn 3 from the host tier", g[2], h[2]);
        ck.expect(h[1].done.cached > 0 && h[2].done.cached > 0, "%s: turns 2 and 3 took nothing from the cache", cv.name);
    }
    // fork: two branches of one system prompt; the first branch's conversation waits in the host tier
    {
        std::printf("fork from one system prompt:\n");
        std::vector<int32_t> sys;
        int ends = 0;
        for (int32_t t : p_a1) {
            sys.push_back(t);
            if (t == engine::kEndOfTurn && ++ends == 1) break;
        }
        Outcome g[2], h[2];
        for (int pass = 0; pass < 2 && ok; ++pass) {
            const bool host = pass == 1;
            auto cache = std::make_unique<engine::ConvCache>(*core);
            cache->set_host(host);
            for (int k = 0; k < 2 && ok; ++k) {
                std::vector<int32_t> p = sys, tail;
                tok.encode_with_special(std::string("\n<|im_start|>user\n") + kUserTurns[k] +
                                            "<|im_end|>\n<|im_start|>assistant\n<think></think>",
                                        tail);
                p.insert(p.end(), tail.begin(), tail.end());
                if (host && k == 1 && !cache->evict_all_to_host(&err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
                (host ? h : g)[k] = run_one(*core, cache.get(), p, 24, &ok);
            }
            if (host) print_stats(*cache);
            const engine::ConvCache::Stats s0 = cache->stats();
            cache->make_room(1 << 30);
            if (!host) {   // the counters of issue #6: branch 2 branched off branch 1, which then went for KV pages
                const engine::ConvCache::Stats s1 = cache->stats();
                ck.expect(s0.hits == 1 && s0.forks == 1 && s0.takeovers == 0 && s0.evictions == 0,
                          "fork counters: %lld hits, %lld forks, %lld takeovers, %lld evictions", static_cast<long long>(s0.hits),
                          static_cast<long long>(s0.forks), static_cast<long long>(s0.takeovers), static_cast<long long>(s0.evictions));
                ck.expect(s1.evictions == 2 && s1.evictions_pages == 2 && s1.evictions_snapshots == 0 && s1.evictions_branched == 1,
                          "eviction counters after make_room: %lld evictions, %lld for pages, %lld for snapshots, %lld branched",
                          static_cast<long long>(s1.evictions), static_cast<long long>(s1.evictions_pages),
                          static_cast<long long>(s1.evictions_snapshots), static_cast<long long>(s1.evictions_branched));
            }
        }
        if (!ok) return 1;
        same("branch 1", g[0], h[0]);
        same("branch 2 (system prompt from the host)", g[1], h[1]);
        // eviction order (issue #6): an older, unrelated conversation stays; branch 1, which branch 2 branched off (and
        // which the fork made the newer of the two), goes first
        {
            auto cache = std::make_unique<engine::ConvCache>(*core);
            cache->set_host(false);
            Golden x;
            if (!load_golden("raw/01_prose_story", x)) return std::printf("ERROR: golden raw/01_prose_story\n"), 1;
            run_one(*core, cache.get(), x.prompt, 8, &ok);
            for (int k = 0; k < 2 && ok; ++k) {
                std::vector<int32_t> p = sys, tail;
                tok.encode_with_special(std::string("\n<|im_start|>user\n") + kUserTurns[k] +
                                            "<|im_end|>\n<|im_start|>assistant\n<think></think>",
                                        tail);
                p.insert(p.end(), tail.begin(), tail.end());
                run_one(*core, cache.get(), p, 24, &ok);
            }
            if (!ok) return 1;
            const engine::ConvCache::Stats s0 = cache->stats();
            cache->make_room(core->kv_free_pages() + 1);   // one eviction
            const engine::ConvCache::Stats s1 = cache->stats();
            ck.expect(s0.forks == 1 && s1.evictions - s0.evictions == 1 && s1.evictions_branched - s0.evictions_branched == 1,
                      "eviction order: %lld forks; the first eviction was %s (%lld evictions)", static_cast<long long>(s0.forks),
                      s1.evictions_branched > s0.evictions_branched ? "the branched conversation" : "not the branched conversation",
                      static_cast<long long>(s1.evictions - s0.evictions));
            cache->make_room(1 << 30);
        }
        ck.expect(h[1].done.cached > 0, "branch 2 took nothing from the cache");
    }
    // a writer decodes while a conversation comes back from the host tier
    {
        std::printf("a writer while a restore runs:\n");
        Golden w;
        if (!load_golden("chat/04_code_cpp", w)) return std::printf("ERROR: golden\n"), 1;
        // references: the writer alone (no cache); turn 2 of agent/07 resumed from the GPU pool
        const Outcome wsolo = run_one(*core, nullptr, w.prompt, 160, &ok);
        Outcome g2;
        std::vector<int32_t> t2;
        {
            engine::ConvCache cache(*core);
            cache.set_host(false);
            const Outcome g1 = run_one(*core, &cache, p_a7, 32, &ok);
            t2 = next_turn(tok, p_a7, g1.tokens, kUserTurns[0]);
            g2 = run_one(*core, &cache, t2, 32, &ok);
            cache.make_room(1 << 30);
        }
        engine::ConvCache cache(*core);
        const Outcome h1 = run_one(*core, &cache, p_a7, 32, &ok);
        if (!ok || !cache.evict_all_to_host(&err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
        std::vector<Outcome> out;
        ok = run_batch(*core, &cache, {Job{w.prompt, greedy(160)}, Job{t2, greedy(32), 40}}, out, false) && ok;
        if (!ok) return 1;
        print_stats(cache);
        const bool wt = out[0].tokens == wsolo.tokens, rt = out[1].tokens == g2.tokens;
        std::printf("  writer: %zu tokens, %s its tokens alone; turn 2: cached %d (GPU %d), tokens %s\n", out[0].tokens.size(),
                    wt ? "equal to" : "DIFFERENT from", out[1].done.cached, g2.done.cached, rt ? "equal" : "DIFFER");
        ck.expect(h1.tokens.size() > 0, "turn 1 wrote nothing");
        ck.expect(wt, "the writer's tokens changed while a restore ran");
        ck.expect(rt, "turn 2 restored beside a writer gave other tokens than from the GPU pool");
        ck.expect(out[1].done.cached == g2.done.cached, "turn 2 beside a writer: %d tokens cached, GPU pool %d",
                  out[1].done.cached, g2.done.cached);
        ck.expect(cache.stats().host_restores == 1, "no restore beside the writer");
        cache.make_room(1 << 30);
    }
    // more conversations than the tier holds: the oldest are dropped from it (LRU), the newest come back
    {
        engine::ConvCache cache(*core);
        const char* names[] = {"chat/01_prose_story", "chat/02_prose_facts", "chat/04_code_cpp", "chat/05_json",
                               "chat/06_numbered_list", "chat/07_german", "chat/09_chinese", "raw/01_prose_story",
                               "raw/02_prose_facts", "raw/03_code_python", "raw/04_code_cpp", "raw/06_numbered_list",
                               "chat/08_arithmetic", "chat/11_document_1500", "chat/12_document_3000",
                               "raw/11_document_1500"};
        std::vector<std::vector<int32_t>> t1, rep;
        for (const char* n : names) {
            Golden g;
            if (!load_golden(n, g)) return std::printf("ERROR: golden %s\n", n), 1;
            const Outcome o = run_one(*core, &cache, g.prompt, 16, &ok);
            if (!ok || !cache.evict_all_to_host(&err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
            t1.push_back(g.prompt), rep.push_back(o.tokens);
        }
        std::printf("%zu conversations, each evicted to the host tier:\n", t1.size());
        print_stats(cache);
        const engine::ConvCache::Stats st = cache.stats();
        ck.expect(st.host_drops > 0, "the host tier never filled up (%d of %d blocks)", st.host_blocks_used, st.host_blocks);
        const Outcome oldest = run_one(*core, &cache, next_turn(tok, t1.front(), rep.front(), kUserTurns[0]), 8, &ok);
        const Outcome newest = run_one(*core, &cache, next_turn(tok, t1.back(), rep.back(), kUserTurns[0]), 8, &ok);
        if (!ok) return 1;
        std::printf("  turn 2 of the oldest: cached %d; of the newest: cached %d\n", oldest.done.cached, newest.done.cached);
        ck.expect(oldest.done.cached == 0, "the oldest conversation was not dropped from the host tier");
        ck.expect(newest.done.cached > 0, "the newest conversation did not come back from the host tier");
        cache.make_room(1 << 30);
    }
    std::printf("%d checks passed, %d failed\nRESULT %s\n", ck.passed, ck.failed, ck.failed ? "FAIL" : "PASS");
    return ck.failed ? 1 : 0;
}

// ------------------------------------------------------------------------------------------------ evict

int run_evict() {
    text::Tokenizer tok;
    std::string err;
    if (!tok.load(::fp4::model::dev_model_dir(), &err)) return std::printf("ERROR: tokenizer: %s\n", err.c_str()), 1;
    std::vector<int32_t> p_a1, p_a7;
    Golden c3, d11;
    if (!agent_prompt("01_off_call", p_a1) || !agent_prompt("07_high_call", p_a7) || !load_golden("chat/03_code_python", c3) ||
        !load_golden("chat/11_document_1500", d11))
        return std::printf("ERROR: cannot read the golden prompts\n"), 1;
    constexpr int kEntries = 8, kTurns = 3;
    auto core = open_core(2, 8192, 1.0, kEntries, 0.0, true);
    if (!core) return 1;
    struct Conv {
        const char* name;
        std::vector<int32_t> turn1;
        bool verbatim;
    };
    const std::vector<Conv> convs = {{"agent/01 (whole replies)", p_a1, true}, {"agent/07 (whole replies)", p_a7, true},
                                     {"chat/03 (replies cut)", c3.prompt, false},
                                     {"chat/11 (replies cut)", d11.prompt, false}};
    const size_t n = convs.size();
    std::vector<std::vector<std::vector<int32_t>>> prompts(n);
    std::vector<std::vector<Outcome>> alone(n), mixed(n);
    Checks ck;
    bool ok = true;
    // each conversation alone on a cache of its own: the pool has room for it
    for (size_t i = 0; i < n && ok; ++i) {
        engine::ConvCache cache(*core);
        cache.set_host(false);
        std::vector<int32_t> prompt = convs[i].turn1;
        for (int t = 0; t < kTurns && ok; ++t) {
            if (t > 0) {
                std::vector<int32_t> reply = alone[i].back().tokens;
                if (!convs[i].verbatim) reply.resize(std::min<size_t>(reply.size(), 5));
                prompt = next_turn(tok, prompt, reply, kUserTurns[t - 1]);
            }
            prompts[i].push_back(prompt);
            alone[i].push_back(run_one(*core, &cache, prompt, 32, &ok));
        }
        if (cache.stats().evictions_snapshots - cache.stats().evictions_branched > 0)
            std::printf("  note: %s alone evicted for snapshot entries\n", convs[i].name);
        cache.make_room(1 << 30);
    }
    if (!ok) return 1;
    // all four on one cache, turn by turn: 4 conversations of 3-4 entries each on 8
    engine::ConvCache cache(*core);
    cache.set_host(false);
    for (int t = 0; t < kTurns && ok; ++t)
        for (size_t i = 0; i < n && ok; ++i) mixed[i].push_back(run_one(*core, &cache, prompts[i][static_cast<size_t>(t)], 32, &ok));
    if (!ok) return 1;
    const engine::ConvCache::Stats st = cache.stats();
    std::printf("4 conversations on %d entries: %lld hits (%lld takeovers, %lld forks), %lld evictions (%lld for entries, "
                "%lld branched), %lld entries dropped from idle conversations, %lld thinned, %d of %d entries in use\n",
                kEntries, static_cast<long long>(st.hits), static_cast<long long>(st.takeovers), static_cast<long long>(st.forks),
                static_cast<long long>(st.evictions), static_cast<long long>(st.evictions_snapshots),
                static_cast<long long>(st.evictions_branched), static_cast<long long>(st.snapshots_dropped),
                static_cast<long long>(st.snapshots_thinned), st.snapshots_used, st.snapshots);
    ck.expect(st.snapshots_dropped > 0, "the pool never ran full (no entry dropped from an idle conversation)");
    ck.expect(st.evictions == st.evictions_branched, "%lld conversations evicted whole, only %lld of them older versions",
              static_cast<long long>(st.evictions), static_cast<long long>(st.evictions_branched));
    for (size_t i = 0; i < n; ++i)
        for (int t = 0; t < kTurns; ++t) {
            const Outcome& a = alone[i][static_cast<size_t>(t)];
            const Outcome& m = mixed[i][static_cast<size_t>(t)];
            // the previous turn's header: the last <|im_start|> of its prompt (the batch's snapshot point (2))
            int header = 0;
            if (t > 0) {
                const std::vector<int32_t>& pp = prompts[i][static_cast<size_t>(t - 1)];
                for (int k = static_cast<int>(pp.size()) - 2; k > 0; --k)
                    if (pp[static_cast<size_t>(k)] == 248045) {   // <|im_start|> (batch.cpp kImStart)
                        header = k;
                        break;
                    }
            }
            const bool tok_ok = a.tokens == m.tokens, fp_ok = a.have_fp && m.have_fp && a.fp == m.fp;
            std::printf("  %-26s turn %d: prompt %5d, cached %5d (alone %5d, previous header %5d), tokens %s, state %s\n",
                        convs[i].name, t + 1, m.done.prompt_tokens, m.done.cached, a.done.cached, header,
                        tok_ok ? "equal" : "DIFFER", fp_ok ? "equal" : "DIFFERS");
            ck.expect(tok_ok, "%s turn %d: tokens differ from the conversation alone", convs[i].name, t + 1);
            ck.expect(fp_ok, "%s turn %d: state after the prompt read differs from the conversation alone", convs[i].name, t + 1);
            if (t > 0)
                ck.expect(m.done.cached >= header && header > 0, "%s turn %d: cached %d, below the previous turn's header %d",
                          convs[i].name, t + 1, m.done.cached, header);
        }
    cache.make_room(1 << 30);
    std::printf("%d checks passed, %d failed\nRESULT %s\n", ck.passed, ck.failed, ck.failed ? "FAIL" : "PASS");
    return ck.failed ? 1 : 0;
}

// ------------------------------------------------------------------------------------------------ speed

// A long prompt: the repository's own sources as one user turn, cut to n tokens.
std::vector<int32_t> long_prompt(const text::Tokenizer& tok, int n) {
    std::vector<int32_t> body, part;
    std::vector<std::filesystem::path> files;
    for (const auto& e : std::filesystem::recursive_directory_iterator(std::string(FP4_REPO_DIR) + "/src")) {
        const auto ext = e.path().extension();
        if (e.is_regular_file() && (ext == ".cpp" || ext == ".h" || ext == ".cu")) files.push_back(e.path());
    }
    std::sort(files.begin(), files.end());
    for (const auto& f : files) {
        if (static_cast<int>(body.size()) >= n) break;
        std::string text;
        if (!read_file(f.string(), text)) continue;
        part.clear();
        tok.encode("// file " + f.filename().string() + "\n" + text + "\n", part);
        body.insert(body.end(), part.begin(), part.end());
    }
    body.resize(std::min<size_t>(body.size(), static_cast<size_t>(n)));
    std::vector<int32_t> p, tail;
    tok.encode_with_special("<|im_start|>system\nYou are a careful code reviewer.<|im_end|>\n<|im_start|>user\nHere is code:\n", p);
    p.insert(p.end(), body.begin(), body.end());
    tok.encode_with_special("\nName one risk in this code in one sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", tail);
    p.insert(p.end(), tail.begin(), tail.end());
    return p;
}

// The writer's speed over [a, b) ms of a run: tokens of the rounds after its first round in it, per second.
double rate(const Outcome& o, double a, double b) {
    int t0 = -1, t1 = -1;
    double m0 = 0, m1 = 0;
    for (const auto& [ms, n] : o.at) {
        if (ms >= a && t0 < 0) t0 = n, m0 = ms;
        if (ms < b) t1 = n, m1 = ms;
    }
    return t0 >= 0 && t1 > t0 && m1 > m0 ? (t1 - t0) * 1000.0 / (m1 - m0) : 0.0;
}

// The writer's longest gap between two rounds inside [a, b) ms.
double gap(const Outcome& o, double a, double b) {
    double g = 0, last = -1;
    for (const auto& [ms, n] : o.at) {
        if (ms >= a && ms < b && last >= 0) g = std::max(g, ms - last);
        last = ms;
    }
    return g;
}

int run_speed(int n) {
    text::Tokenizer tok;
    std::string err;
    if (!tok.load(::fp4::model::dev_model_dir(), &err)) return std::printf("ERROR: tokenizer: %s\n", err.c_str()), 1;
    // the writer: plain text that goes on (a count; a chat answer to "count to 3000" stopped after 239 tokens)
    std::vector<int32_t> w;
    {
        std::string count;
        for (int i = 1; i <= 40; ++i) count += std::to_string(i) + "\n";
        tok.encode(count, w);
    }
    const std::vector<int32_t> t1 = long_prompt(tok, n);
    const int ctx = (static_cast<int>(t1.size()) + 2048 + 255) / 256 * 256;
    auto core = open_core(2, ctx, 4.0, 8, 4.0, false);
    if (!core) return 1;
    engine::ConvCache cache(*core);
    bool ok = true;
    Checks ck;
    // turn 1, a cold read: what a re-read of an evicted conversation costs
    const Outcome o1 = run_one(*core, &cache, t1, 8, &ok, false);
    if (!ok) return 1;
    const int P = o1.done.prompt_tokens;
    std::printf("turn 1: %d prompt tokens, cold read alone: time to first token %.0f ms (%.0f tok/s)\n", P, o1.done.ttft_ms,
                P * 1000.0 / o1.done.ttft_ms);
    // turn 2 alone, from the host tier
    const std::vector<int32_t> t2 = next_turn(tok, t1, o1.tokens, kUserTurns[0]);
    if (!cache.evict_all_to_host(&err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
    const auto s0 = cache.stats();
    const Outcome o2 = run_one(*core, &cache, t2, 8, &ok, false);
    if (!ok) return 1;
    const auto s1 = cache.stats();
    std::printf("turn 2 alone from the host tier: %d prompt tokens, %d cached, time to first token %.1f ms (restore %.1f ms "
                "from queueing to done, %.2f GB copied back)\n",
                o2.done.prompt_tokens, o2.done.cached, o2.done.ttft_ms, s1.host_restore_ms - s0.host_restore_ms,
                s1.host_in_gb - s0.host_in_gb);
    ck.expect(o2.done.cached > P - 64, "turn 2 did not come from the host tier (%d cached)", o2.done.cached);
    // the next turns beside a writer (added after its first 120 tokens; the writer ends 1.5 s after the turn)
    std::vector<int32_t> prompt = t2, reply = o2.tokens;
    auto beside = [&](const char* what, int k) {
        prompt = next_turn(tok, prompt, reply, kUserTurns[k % 3]);
        std::vector<Outcome> out;
        std::vector<double> added;
        Job wj{w, greedy(6000)};
        wj.linger_ms = 1500;
        const auto sa = cache.stats();
        if (!run_batch(*core, &cache, {wj, Job{prompt, greedy(8), 120}}, out, false, &added)) return false;
        const auto sb = cache.stats();
        const double a = added[1], f = out[1].first_ms;
        std::printf("%s beside a writer: %d prompt tokens, %d cached, time to first token %.1f ms (%.2f GB copied back, "
                    "restore %.1f ms); the writer: %.1f tok/s before, %.1f tok/s from the add to the first token "
                    "(longest gap %.1f ms), %.1f tok/s after (%zu tokens, finish %d)\n",
                    what, out[1].done.prompt_tokens, out[1].done.cached, out[1].done.ttft_ms, sb.host_in_gb - sa.host_in_gb,
                    sb.host_restore_ms - sa.host_restore_ms, rate(out[0], 0, a), rate(out[0], a, f + 0.01),
                    gap(out[0], a, f + 0.01), rate(out[0], f + 0.01, 1e12), out[0].tokens.size(), out[0].done.finish);
        reply = out[1].tokens;
        return true;
    };
    if (!beside("turn 3 from the GPU pool", 1)) return 1;
    if (!cache.evict_all_to_host(&err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
    if (!beside("turn 4 from the host tier", 2)) return 1;
    cache.set_host(false);   // turn 5: the conversation evicted without the tier, read again
    cache.make_room(1 << 30);
    if (!beside("turn 5 read again", 0)) return 1;
    print_stats(cache);
    std::printf("%d checks passed, %d failed\nRESULT %s\n", ck.passed, ck.failed, ck.failed ? "FAIL" : "PASS");
    return ck.failed ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "copy") return run_copy();
    if (mode == "identity") return run_identity();
    if (mode == "evict") return run_evict();
    if (mode == "speed" && argc > 2) return run_speed(std::atoi(argv[2]));
    std::printf("usage: engine_hostcache_tests copy | identity | evict | speed <prompt tokens>\n");
    return 1;
}
