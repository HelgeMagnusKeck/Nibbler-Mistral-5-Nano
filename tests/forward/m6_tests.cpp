// m6_tests.cpp - the M6 closing tests (design section 15 M6, A17, A18, D8): the conversation cache and parallel
// requests through engine::Batch, plus the speed lines.
//
//   forward_tests cache [identity]     multi-turn conversations (agent/01, agent/07, chat/03; turns built from the
//                    engine's own replies): turn 2 and 3 resumed from the cache give the same tokens and the same
//                    state after the prompt read (fingerprints: GDN, TAIL, KV, PLE ring, DFlash ring) as fresh full
//                    reads; a reply not sent back verbatim (restart at the end of the last turn); a fork of two
//                    conversations from one system prompt; eviction with the snapshot pool filled to 100%. Runs with
//                    prompt_k8 off (CoreOptions::prompt_k8 = 0): a fresh read takes the reply through prompt chunks,
//                    the cached one has it from decode windows - the same bits only when both forms are one (A1).
//   forward_tests cache k8             prompt_k8 on: the conversations and the fork twice, each pass with a new
//                    cache: every cached request gives the same tokens, state and cached count as in the first pass
//                    (prefixes written by the K8 prompt chunks and reused: deterministic); in pass 1 every request
//                    with nothing to resume equals the fresh read without the cache (the cache's snapshot points
//                    must not change the form of any row).
//   forward_tests cache speed          time to the first token of turn 2 of a long conversation (chat/14, 11,761
//                    tokens) with and without the cache.
//   forward_tests parallel [identity]  4 different chat prompts at once give the same tokens as each alone (greedy,
//                    drafts on; and two sampled ones, not compared under NIBBLER_SPEC=rs, which keeps only the
//                    distribution); 2 requests added while 4 decode (their prompts read in chunk
//                    parts between rounds); one request cancelled while the others go on.
//   forward_tests parallel speed [N ..] [nodraft]   total tok/s with N requests at once (default 1 2 4 8).
//   forward_tests parallel interleave  a writer's longest gap between two rounds while an 8K-token prompt is read.
//   forward_tests prompt small         prompt read time of 16..256 tokens: chunk path vs 32-row windows (the
//                    chunk/window threshold of BatchConfig::window_prompt_max and the Generator).
#include "src/model/devdirs.h"
#ifdef _WIN32
#include <windows.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <memory>
#include <string>
#include <vector>

#include "src/engine/batch.h"
#include "src/engine/cache.h"
#include "src/engine/core.h"
#include "src/engine/generate.h"
#include "src/text/tokenizer.h"
#include "tests/forward/common.h"

using namespace fp4;
using namespace fp4::ftest;
using Clock = std::chrono::steady_clock;

namespace {

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

struct CoreSetup {
    int slots = 4;
    int ctx = 8192;
    double kv_gib = 1.0;
    int snapshots = 0;
    bool hooks = true;
    int prompt_k8 = -1;   // CoreOptions::prompt_k8 (-1: NIBBLER_PROMPT_K8, default on with dense_w4)
};

std::unique_ptr<engine::Core> open_core(const CoreSetup& cs) {
    engine::CoreOptions o;
    o.slots = cs.slots;
    o.max_context = cs.ctx;
    o.kv_gib = cs.kv_gib;
    o.test_hooks = cs.hooks;
    o.snapshots = cs.snapshots;
    o.chunk_parts = cs.slots > 1;
    o.multi_draft = cs.slots > 1;
    o.verbose = false;
    o.prompt_k8 = cs.prompt_k8;
    std::string err;
    engine::Core::pin_launch_thread();
    const auto t = Clock::now();
    auto core = engine::Core::open(o, &err);
    if (core) std::printf("precision: %s%s\n", engine::stage_name(core->stage2()).c_str(), core->prompt_k8() ? ", prompt_k8" : "");
    if (!core) std::printf("ERROR: %s\n", err.c_str());
    else
        std::printf("engine ready in %.2f s (load %.2f s): %d slots, %d snapshots of %.1f MiB, KV %d tokens\n",
                    ms_since(t) / 1000, core->load_seconds(), cs.slots, cs.snapshots, core->snapshot_bytes() / 1048576.0,
                    core->kv_tokens());
    return core;
}

std::string fp_str(const engine::Fingerprint& f) {
    return std::format("pos {} gdn {:016x} tail {:016x} kv {:016x} ring {:016x} draft {:016x}", f.pos, f.gdn, f.tail, f.kv,
                       f.ring, f.draft);
}

// One request's outcome in a Batch run.
struct Outcome {
    std::vector<int32_t> tokens;
    engine::BatchDone done;
    engine::Fingerprint fp;          // the slot's state right after the prompt read
    bool have_fp = false;
    std::vector<double> round_at;    // ms since the run started, per round with tokens
};

struct Job {
    std::vector<int32_t> prompt;
    engine::GenConfig cfg;
    int add_after_steps = 0;         // added to the batch after this many steps
    int cancel_after_rounds = -1;    // cancelled after this many rounds of tokens
};

// Runs the jobs through one Batch until all are done.
bool run_batch(engine::Core& core, engine::ConvCache* cache, std::vector<Job>& jobs, std::vector<Outcome>& out,
               const engine::BatchConfig& bc, bool fingerprints, double* wall_ms = nullptr) {
    engine::Batch batch(core, cache, bc);
    out.assign(jobs.size(), Outcome{});
    std::vector<int> rounds(jobs.size(), 0);
    std::vector<bool> added(jobs.size(), false), finished(jobs.size(), false);
    const auto t0 = Clock::now();
    auto add = [&](size_t i) {
        engine::BatchRequest r;
        r.prompt = jobs[i].prompt;
        r.cfg = jobs[i].cfg;
        r.tokens = [&, i](const engine::Round& rd) {
            out[i].tokens.insert(out[i].tokens.end(), rd.tokens.begin(), rd.tokens.end());
            out[i].round_at.push_back(ms_since(t0));
            ++rounds[i];
        };
        r.done = [&, i](const engine::BatchDone& d) {
            out[i].done = d;
            finished[i] = true;
        };
        r.cancelled = [&, i] { return jobs[i].cancel_after_rounds >= 0 && rounds[i] >= jobs[i].cancel_after_rounds; };
        if (fingerprints)
            r.prompt_read = [&, i](int slot) {
                std::string e;
                out[i].have_fp = core.fingerprint(slot, &out[i].fp, &e);
                if (!out[i].have_fp) std::printf("ERROR: fingerprint: %s\n", e.c_str());
            };
        batch.add(std::move(r));
        added[i] = true;
    };
    int steps = 0;
    for (;;) {
        for (size_t i = 0; i < jobs.size(); ++i)
            if (!added[i] && steps >= jobs[i].add_after_steps) add(i);
        bool all = true;
        for (size_t i = 0; i < jobs.size(); ++i) all = all && added[i] && finished[i];
        if (all) break;
        std::string err;
        if (!batch.step(&err)) {
            std::printf("ERROR: batch: %s\n", err.c_str());
            return false;
        }
        ++steps;
    }
    if (wall_ms) *wall_ms = ms_since(t0);
    for (size_t i = 0; i < jobs.size(); ++i)
        if (out[i].done.finish == engine::kDoneError) {
            std::printf("ERROR: request %zu: %s\n", i, out[i].done.error.c_str());
            return false;
        }
    return true;
}

engine::GenConfig greedy(int max_tokens) {
    engine::GenConfig c;
    c.max_tokens = max_tokens;
    c.sampling.temperature = 0.0f;
    return c;
}

const char* kUserTurns[] = {
    "Thanks. Now explain in two sentences what you just did.",
    "Good. Please list three possible next steps as a short numbered list.",
    "Write a short Python function that adds two numbers.",
};

}  // namespace

// ------------------------------------------------------------------------------------------------ cache

namespace {

int run_cache_identity(bool k8) {
    text::Tokenizer tok;
    std::string err;
    if (!tok.load(::fp4::model::dev_model_dir(), &err)) {
        std::printf("ERROR: tokenizer: %s\n", err.c_str());
        return 1;
    }
    Golden c3;
    // agent goldens have no "output"; read their prompts directly
    auto agent_prompt = [&](const char* name, std::vector<int32_t>& ids) {
        std::string text;
        if (!read_file(std::string(FP4_REPO_DIR) + "/tests/golden/basalt/agent/" + name + ".json", text)) return false;
        json::Document d;
        json::ParseOptions po;
        po.max_nodes = 1u << 22;
        if (!d.parse(text, po)) return false;
        for (const auto& v : d.root()["prompt"]["token_ids"].items()) ids.push_back(static_cast<int32_t>(v.as_int64()));
        return !ids.empty();
    };
    std::vector<int32_t> p_a1, p_a7;
    if (!agent_prompt("01_off_call", p_a1) || !agent_prompt("07_high_call", p_a7) || !load_golden("chat/03_code_python", c3)) {
        std::printf("ERROR: cannot read the golden prompts\n");
        return 1;
    }
    auto core = open_core({2, 8192, 1.0, 12, true, k8 ? 1 : 0});
    if (!core) return 1;
    if (k8 && !core->prompt_k8()) return std::printf("ERROR: prompt_k8 is not in effect (needs dense_w4)\n"), 1;
    auto cache_p = std::make_unique<engine::ConvCache>(*core);
    engine::BatchConfig bc;
    bc.slots = 1;
    Checks ck;
    auto user_turn = [&](std::vector<int32_t> prev_prompt, const std::vector<int32_t>& reply, const char* msg) {
        std::vector<int32_t> r = reply;
        if (!r.empty() && r.back() == engine::kEndOfTurn) r.pop_back();
        prev_prompt.insert(prev_prompt.end(), r.begin(), r.end());
        std::vector<int32_t> tail;
        tok.encode_with_special(std::string("<|im_end|>\n<|im_start|>user\n") + msg + "<|im_end|>\n<|im_start|>assistant\n", tail);
        prev_prompt.insert(prev_prompt.end(), tail.begin(), tail.end());
        return prev_prompt;
    };
    // fresh: the same prompt read in full by a batch without the cache (the slot reset)
    int pass = 0;
    auto fresh = [&](const std::vector<int32_t>& prompt, int max_tokens, Outcome& o) {
        if (k8 && pass > 0) return o = Outcome{}, true;   // k8: pass 2 is checked against pass 1, not a fresh read
        std::vector<Job> jobs{{prompt, greedy(max_tokens)}};
        std::vector<Outcome> out;
        if (!run_batch(*core, nullptr, jobs, out, bc, true)) return false;
        o = out[0];
        return true;
    };
    auto cached = [&](const std::vector<int32_t>& prompt, int max_tokens, Outcome& o) {
        std::vector<Job> jobs{{prompt, greedy(max_tokens)}};
        std::vector<Outcome> out;
        if (!run_batch(*core, cache_p.get(), jobs, out, bc, true)) return false;
        o = out[0];
        return true;
    };
    std::vector<Outcome> pass1;   // k8: the cached outcomes of the first pass
    size_t at = 0;
    auto compare = [&](const char* what, const Outcome& f0, const Outcome& c, int expect_min_cached) {
        if (k8 && pass == 0) {
            pass1.push_back(c);
            if (expect_min_cached == 0) {
                // nothing to resume (turn 1, branch 1): the cached read only adds snapshot points, which cut the read
                // into pieces; the form of every row must not follow them (batch.cpp start_read): the same bits as
                // the fresh read without the cache (pr-k8fix: the last few tokens went through windows)
                const bool same = f0.tokens == c.tokens && f0.have_fp && c.have_fp && f0.fp == c.fp;
                std::printf("  %-34s fresh read without the cache: tokens %s, state %s\n", what,
                            f0.tokens == c.tokens ? "equal" : "DIFFER", same ? "equal" : "DIFFERS");
                ck.expect(same, "%s: with the cache (snapshot points) other tokens or state than without it", what);
            }
            std::printf("  %-34s prompt %5d, cached %5d, %3zu tokens (pass 1)\n", what, c.done.prompt_tokens, c.done.cached,
                        c.tokens.size());
            ck.expect(c.done.cached >= expect_min_cached, "%s: %d tokens from the cache, expected >= %d", what, c.done.cached,
                      expect_min_cached);
            return;
        }
        const Outcome& f = k8 ? pass1[at++] : f0;
        if (k8) ck.expect(f.done.cached == c.done.cached, "%s: %d tokens cached, pass 1 %d", what, c.done.cached, f.done.cached);
        const bool tok_ok = f.tokens == c.tokens;
        const bool fp_ok = f.have_fp && c.have_fp && f.fp == c.fp;
        std::printf("  %-34s prompt %5d, cached %5d (fresh %d), %3zu tokens %s, state %s; ttft %.1f ms (fresh %.1f ms)\n", what,
                    c.done.prompt_tokens, c.done.cached, f.done.cached, c.tokens.size(), tok_ok ? "equal" : "DIFFER",
                    fp_ok ? "equal" : "DIFFERS", c.done.ttft_ms, f.done.ttft_ms);
        if (!fp_ok) std::printf("      fresh  %s\n      cached %s\n", fp_str(f.fp).c_str(), fp_str(c.fp).c_str());
        ck.expect(tok_ok, "%s: tokens differ with the cache", what);
        ck.expect(fp_ok, "%s: state after the prompt read differs with the cache", what);
        ck.expect(c.done.cached >= expect_min_cached, "%s: %d tokens from the cache, expected >= %d", what, c.done.cached,
                  expect_min_cached);
    };
    struct Conv {
        const char* name;
        std::vector<int32_t> turn1;
        bool verbatim;
    };
    std::vector<Conv> convs = {{"agent/01 (tool call)", p_a1, true}, {"agent/07 (thinking)", p_a7, true},
                               {"chat/03 (reply shortened)", c3.prompt, false}};
    for (pass = 0; pass < (k8 ? 2 : 1); ++pass) {
    if (k8) {
        cache_p->make_room(1 << 30);   // evicts every conversation: their pages and snapshots go back to the core
        cache_p.reset();
        cache_p = std::make_unique<engine::ConvCache>(*core);
        std::printf("pass %d (prompt_k8, a new cache%s):\n", pass + 1, pass ? "; against pass 1" : "");
    }
    for (const Conv& cv : convs) {
        std::printf("%s:\n", cv.name);
        Outcome f1, c1;
        if (!fresh(cv.turn1, 40, f1) || !cached(cv.turn1, 40, c1)) return 1;
        compare("turn 1", f1, c1, 0);
        std::vector<int32_t> prompt = cv.turn1, reply = c1.tokens;
        for (int t = 2; t <= 3; ++t) {
            const int prev = static_cast<int>(prompt.size());
            if (!cv.verbatim) reply.resize(std::min<size_t>(reply.size(), 5));   // the client sends back less
            prompt = user_turn(prompt, reply, kUserTurns[t - 2]);
            Outcome f, c;
            if (!fresh(prompt, 40, f) || !cached(prompt, 40, c)) return 1;
            // verbatim: the restart is the previous turn's end (its committed reply); else the end of its last turn
            compare(std::format("turn {}", t).c_str(), f, c, cv.verbatim ? prev : prev - 8);
            reply = c.tokens;
        }
    }
    // fork: two conversations from one system prompt (agent/01's two system turns), different user messages
    {
        std::printf("fork from one system prompt:\n");
        std::vector<int32_t> sys;
        int ends = 0;
        for (int32_t t : p_a1) {
            sys.push_back(t);
            if (t == engine::kEndOfTurn && ++ends == 1) break;
        }
        for (int k = 0; k < 2; ++k) {
            std::vector<int32_t> p = sys, tail;
            tok.encode_with_special(std::string("\n<|im_start|>user\n") + kUserTurns[k] + "<|im_end|>\n<|im_start|>assistant\n<think></think>", tail);
            p.insert(p.end(), tail.begin(), tail.end());
            Outcome f, c;
            if (!fresh(p, 24, f) || !cached(p, 24, c)) return 1;
            compare(std::format("branch {}", k + 1).c_str(), f, c, k == 0 ? 0 : static_cast<int>(sys.size()) - 1);
        }
    }
    }   // passes
    engine::ConvCache& cache = *cache_p;
    // eviction: more conversations than the pool holds (12 snapshots, 3-4 per conversation), then an evicted one
    if (!k8) {
        std::printf("eviction (pool of %d snapshots):\n", core->snapshot_count());
        const char* names[] = {"chat/01_prose_story", "chat/02_prose_facts", "chat/04_code_cpp", "chat/05_json",
                               "chat/06_numbered_list", "chat/07_german", "chat/09_chinese", "raw/01_prose_story",
                               "raw/02_prose_facts", "raw/03_code_python", "raw/04_code_cpp", "raw/06_numbered_list",
                               "raw/07_german"};
        std::vector<std::vector<int32_t>> turn1, rep;
        for (const char* n : names) {
            Golden g;
            if (!load_golden(n, g)) return 1;
            Outcome c;
            if (!cached(g.prompt, 16, c)) return 1;
            turn1.push_back(g.prompt), rep.push_back(c.tokens);
        }
        const engine::ConvCache::Stats st = cache.stats();
        std::printf("  after %zu conversations: %d kept, snapshots %d of %d in use, %lld evictions\n", turn1.size(),
                    st.conversations, st.snapshots_used, st.snapshots, static_cast<long long>(st.evictions));
        ck.expect(st.evictions > 0, "the pool never filled up (%d of %d in use, no evictions)", st.snapshots_used, st.snapshots);
        for (size_t k : {size_t{0}, turn1.size() - 1}) {   // the oldest (evicted) and the newest (kept)
            const std::vector<int32_t> p = user_turn(turn1[k], rep[k], kUserTurns[0]);
            Outcome f, c;
            if (!fresh(p, 24, f) || !cached(p, 24, c)) return 1;
            compare(k == 0 ? "turn 2 of the oldest (evicted)" : "turn 2 of the newest", f, c,
                    k == 0 ? 0 : static_cast<int>(turn1[k].size() + rep[k].size()) - 1);
            if (k == 0) ck.expect(c.done.cached == 0, "the oldest conversation was not evicted (%d tokens cached)", c.done.cached);
        }
        // a full KV pool: resuming a cached conversation in the middle of a page needs a fresh page for its copy; idle
        // conversations make that room (int16 failed "2 at once" after a 128K read with "the KV pool is full")
        const std::vector<int> held = core->take_pages(core->kv_free_pages());
        const long long ev0 = cache.stats().evictions;
        const std::vector<int32_t> p = user_turn(turn1.back(), rep.back(), kUserTurns[1]);
        Outcome c;
        const bool ok = cached(p, 16, c);
        std::printf("  full KV pool (%zu pages held): request %s, %d tokens cached, %lld evictions\n", held.size(),
                    ok ? "done" : "FAILED", c.done.cached, static_cast<long long>(cache.stats().evictions - ev0));
        ck.expect(ok, "a request failed on the full KV pool");
        ck.expect(ok && c.done.cached > 0, "the full-pool request used no cache");
        core->release_pages(held);
    }
    const engine::ConvCache::Stats st = cache.stats();
    std::printf("cache: %lld lookups, %lld hits, %lld tokens reused, %lld snapshots taken (%.2f ms each), restores %.2f ms "
                "in all, %lld evictions\n",
                static_cast<long long>(st.lookups), static_cast<long long>(st.hits), static_cast<long long>(st.tokens_reused),
                static_cast<long long>(st.snapshots_taken), st.snapshots_taken ? st.save_ms / st.snapshots_taken : 0.0,
                st.restore_ms, static_cast<long long>(st.evictions));
    std::printf("%d checks passed, %d failed\nRESULT %s\n", ck.passed, ck.failed, ck.failed ? "FAIL" : "PASS");
    return ck.failed ? 1 : 0;
}

int run_cache_speed() {
    text::Tokenizer tok;
    std::string err;
    if (!tok.load(::fp4::model::dev_model_dir(), &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
    Golden g;
    if (!load_golden("chat/14_document_12000", g)) return std::printf("ERROR: golden\n"), 1;
    auto core = open_core({2, 16384, 1.5, 6, false});
    if (!core) return 1;
    engine::ConvCache cache(*core);
    engine::BatchConfig bc;
    bc.slots = 1;
    std::vector<Job> j1{{g.prompt, greedy(16)}};
    std::vector<Outcome> o1;
    if (!run_batch(*core, &cache, j1, o1, bc, false)) return 1;
    std::printf("turn 1: %zu prompt tokens, time to first token %.1f ms\n", g.prompt.size(), o1[0].done.ttft_ms);
    std::vector<int32_t> p2 = g.prompt, tail;
    std::vector<int32_t> r = o1[0].tokens;
    if (!r.empty() && r.back() == engine::kEndOfTurn) r.pop_back();
    p2.insert(p2.end(), r.begin(), r.end());
    tok.encode_with_special(std::string("<|im_end|>\n<|im_start|>user\n") + kUserTurns[0] + "<|im_end|>\n<|im_start|>assistant\n", tail);
    p2.insert(p2.end(), tail.begin(), tail.end());
    Checks ck;
    for (int rep = 0; rep < 2; ++rep) {
        std::vector<Job> jf{{p2, greedy(8)}}, jc{{p2, greedy(8)}};
        std::vector<Outcome> of, oc;
        if (!run_batch(*core, nullptr, jf, of, bc, false)) return 1;
        if (!run_batch(*core, &cache, jc, oc, bc, false)) return 1;
        std::printf("turn 2 (%zu tokens): time to first token without the cache %.1f ms, with the cache %.1f ms (%d tokens "
                    "cached, %d read); same tokens: %s\n",
                    p2.size(), of[0].done.ttft_ms, oc[0].done.ttft_ms, oc[0].done.cached,
                    static_cast<int>(p2.size()) - 1 - oc[0].done.cached, of[0].tokens == oc[0].tokens ? "yes" : "NO");
        ck.expect(of[0].tokens == oc[0].tokens, "turn 2 tokens differ");
        ck.expect(oc[0].done.cached > 0, "turn 2 not cached");
    }
    const engine::ConvCache::Stats st = cache.stats();
    std::printf("snapshot save %.2f ms on average, restores %.2f ms in all (%lld hits)\n",
                st.snapshots_taken ? st.save_ms / st.snapshots_taken : 0.0, st.restore_ms, static_cast<long long>(st.hits));
    std::printf("%d checks passed, %d failed\nRESULT %s\n", ck.passed, ck.failed, ck.failed ? "FAIL" : "PASS");
    return ck.failed ? 1 : 0;
}

// ------------------------------------------------------------------------------------------------ parallel

std::vector<Golden> chat_set(int n) {
    const char* names[] = {"chat/03_code_python", "chat/04_code_cpp", "chat/05_json", "chat/06_numbered_list",
                           "chat/02_prose_facts", "chat/07_german", "chat/09_chinese", "chat/01_prose_story"};
    std::vector<Golden> gs;
    for (int i = 0; i < n && i < 8; ++i) {
        Golden g;
        if (!load_golden(names[i], g)) {
            std::printf("ERROR: cannot read %s\n", names[i]);
            return {};
        }
        gs.push_back(g);
    }
    return gs;
}

int run_parallel_identity() {
    auto gs = chat_set(6);
    if (gs.size() != 6) return 1;
    auto core = open_core({4, 4096, 1.0, 0, true});
    if (!core) return 1;
    Checks ck;
    std::vector<Job> jobs;
    for (int i = 0; i < 4; ++i) jobs.push_back({gs[static_cast<size_t>(i)].prompt, greedy(96)});
    // two sampled ones (T 0.7, seeds 1 and 2) of the same prompts
    for (int i = 0; i < 2; ++i) {
        engine::GenConfig c = greedy(64);
        c.sampling.temperature = 0.7f, c.sampling.top_k = 20, c.sampling.top_p = 0.95f, c.sampling.seed = static_cast<uint64_t>(i + 1);
        jobs.push_back({gs[static_cast<size_t>(i)].prompt, c});
    }
    // alone: one at a time
    std::vector<std::vector<int32_t>> alone(jobs.size());
    double alone_ms = 0;
    int alone_tokens = 0;
    engine::BatchConfig one;
    one.slots = 1;
    for (size_t i = 0; i < jobs.size(); ++i) {
        std::vector<Job> j{jobs[i]};
        std::vector<Outcome> o;
        if (!run_batch(*core, nullptr, j, o, one, false)) return 1;
        alone[i] = o[0].tokens;
        alone_ms += o[0].done.decode_ms;
        alone_tokens += o[0].done.generated;
    }
    // Speculative sampling (NIBBLER_SPEC=rs, engine README) keeps the distribution, not the tokens: a sampled token at a
    // drafted position comes from the accept test or the residual draw, and in a batch the joint rule (A13) may offer
    // a request fewer drafts than alone. So under rs the sampled requests are not compared; the greedy ones still are.
    const char* spec = std::getenv("NIBBLER_SPEC");
    const bool rs = spec && std::string(spec) == "rs";
    if (rs) std::printf("NIBBLER_SPEC=rs: sampled requests are not compared with alone (greedy ones are)\n");
    auto check = [&](const char* what, std::vector<Job>& js, const std::vector<size_t>& idx, int expect_cancelled) {
        std::vector<Outcome> o;
        double wall = 0;
        engine::BatchConfig bc;
        if (!run_batch(*core, nullptr, js, o, bc, false, &wall)) return false;
        int toks = 0, cancelled = 0;
        for (size_t k = 0; k < js.size(); ++k) {
            toks += static_cast<int>(o[k].tokens.size());
            const bool skip = rs && js[k].cfg.sampling.temperature > 0.0f;
            if (o[k].done.finish == engine::kDoneCancelled) {
                ++cancelled;
                if (skip) continue;
                const std::vector<int32_t>& a = alone[idx[k]];
                const bool prefix = o[k].tokens.size() <= a.size() && std::equal(o[k].tokens.begin(), o[k].tokens.end(), a.begin());
                ck.expect(prefix, "%s: request %zu (cancelled) wrote other tokens", what, k);
                continue;
            }
            if (skip) continue;
            size_t same = 0;
            const std::vector<int32_t>& a = alone[idx[k]];
            while (same < a.size() && same < o[k].tokens.size() && a[same] == o[k].tokens[same]) ++same;
            const bool eq = a == o[k].tokens;
            ck.expect(eq, "%s: request %zu differs from alone at token %zu (%zu vs %zu tokens)", what, k, same, o[k].tokens.size(), a.size());
        }
        ck.expect(cancelled == expect_cancelled, "%s: %d cancelled, expected %d", what, cancelled, expect_cancelled);
        std::printf("  %-44s %zu requests, %d tokens in %.0f ms = %.1f tok/s in all%s\n", what, js.size(), toks, wall,
                    toks * 1000.0 / wall, cancelled ? std::format(", {} cancelled", cancelled).c_str() : "");
        return true;
    };
    std::printf("alone, one after the other: %d tokens, %.1f tok/s while decoding\n", alone_tokens, alone_tokens * 1000.0 / alone_ms);
    {   // 4 different prompts at once (greedy)
        std::vector<Job> js(jobs.begin(), jobs.begin() + 4);
        if (!check("4 chat prompts at once (greedy)", js, {0, 1, 2, 3}, 0)) return 1;
    }
    {   // 4 at once: 2 greedy, 2 sampled
        std::vector<Job> js{jobs[2], jobs[3], jobs[4], jobs[5]};
        if (!check("2 greedy + 2 sampled at once", js, {2, 3, 4, 5}, 0)) return 1;
    }
    {   // 4 decode, then 2 more arrive (their prompts are read between rounds; they wait for a free slot)
        std::vector<Job> js(jobs.begin(), jobs.begin() + 4);
        Job late = {gs[4].prompt, greedy(48), 6};
        Job late2 = {gs[5].prompt, greedy(48), 9};
        js.push_back(late), js.push_back(late2);
        std::vector<Job> a1{late}, a2{late2};
        std::vector<Outcome> o1, o2;
        if (!run_batch(*core, nullptr, a1, o1, one, false) || !run_batch(*core, nullptr, a2, o2, one, false)) return 1;
        alone.push_back(o1[0].tokens), alone.push_back(o2[0].tokens);
        if (!check("4 at once + 2 arriving while they decode", js, {0, 1, 2, 3, 6, 7}, 0)) return 1;
    }
    {   // cancellation of one request after 5 rounds
        std::vector<Job> js(jobs.begin(), jobs.begin() + 4);
        js[1].cancel_after_rounds = 5;
        if (!check("4 at once, one cancelled after 5 rounds", js, {0, 1, 2, 3}, 1)) return 1;
    }
    std::printf("%d checks passed, %d failed\nRESULT %s\n", ck.passed, ck.failed, ck.failed ? "FAIL" : "PASS");
    return ck.failed ? 1 : 0;
}

// Coding tasks like the speed test's (LlamaServer/speed-test.ps1 in the Video repo), one per request, thinking off.
const char* kCodeTasks[] = {
    "Write a C# 12 class: a thread-safe LRU cache whose entries also expire after a TTL (TimeProvider). Include XML doc comments, then a few xUnit tests.",
    "Write a header-only C++20 class template: a thread-safe LRU cache whose entries also expire after a TTL (std::chrono). Include doc comments, then a few GoogleTest tests.",
    "Write an ES2023 JavaScript module for Node 22: an LRU cache whose entries also expire after a TTL, with getOrLoad(key, loader) that runs the loader only once for concurrent calls. Include JSDoc comments, then a few node:test tests.",
    "Write a Python 3.12 module: a token-bucket rate limiter usable from asyncio and from threads, with type hints and docstrings, then a few pytest tests.",
    "Write a Rust library crate: a bounded multi-producer multi-consumer queue built on Mutex and Condvar, with doc comments, then a few unit tests.",
    "Write a Go package: a worker pool with context cancellation, bounded concurrency and error collection, with doc comments, then a few table-driven tests.",
    "Write a Java 21 class: an interval tree over long ranges with insert, delete and overlap queries, with Javadoc, then a few JUnit 5 tests.",
    "Write a TypeScript 5 module: a typed event emitter with once(), off(), wildcard listeners and async listeners awaited in order, with TSDoc, then a few Vitest tests.",
};

std::vector<Golden> code_set() {
    std::vector<Golden> out;
    text::Tokenizer tok;
    std::string err;
    if (!tok.load(::fp4::model::dev_model_dir(), &err)) {
        std::printf("ERROR: tokenizer: %s\n", err.c_str());
        return out;
    }
    for (const char* t : kCodeTasks) {
        Golden g;
        tok.encode_with_special(std::string("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n") + t +
                                    "<|im_end|>\n<|im_start|>assistant\n<think></think>",
                                g.prompt);
        out.push_back(std::move(g));
    }
    return out;
}

int run_parallel_speed(const std::vector<std::string>& args) {
    std::vector<int> ns;
    bool draft = true, code = false;
    int max_tokens = 256, max_rows = engine::kMaxWindow;
    for (const std::string& a : args) {
        if (a == "nodraft") draft = false;
        else if (a == "code") code = true;
        else if (a.starts_with("tokens=")) max_tokens = std::atoi(a.c_str() + 7);
        else if (a.starts_with("rows=")) max_rows = std::atoi(a.c_str() + 5);
        else ns.push_back(std::atoi(a.c_str()));
    }
    if (ns.empty()) ns = {1, 2, 4, 8};
    const int maxn = *std::max_element(ns.begin(), ns.end());
    auto gs = code ? code_set() : chat_set(8);
    if (gs.size() != 8) return 1;
    auto core = open_core({std::clamp(maxn, 1, 8), 4096, 1.0, 0, false});
    if (!core) return 1;
    for (int n : ns) {
        std::vector<Job> js;
        for (int i = 0; i < n; ++i) {
            engine::GenConfig c = greedy(max_tokens);
            c.draft = draft, c.dflash = draft;
            c.max_window = max_rows;
            js.push_back({gs[static_cast<size_t>(i % 8)].prompt, c});
        }
        std::vector<Outcome> o;
        double wall = 0;
        engine::BatchConfig bc;
        bc.slots = n;
        if (!run_batch(*core, nullptr, js, o, bc, false, &wall)) return 1;
        int toks = 0, rounds = 0;
        double first = 1e30, last = 0;
        for (const Outcome& x : o) {
            toks += static_cast<int>(x.tokens.size()), rounds += x.done.rounds;
            if (!x.round_at.empty()) first = std::min(first, x.round_at.front()), last = std::max(last, x.round_at.back());
        }
        std::printf("%d at once, drafts %s: %d tokens (%d..%d per request), wall %.0f ms = %.1f tok/s in all; decoding %.0f ms "
                    "= %.1f tok/s; %.2f tokens per request-round\n",
                    n, draft ? "on" : "off", toks,
                    static_cast<int>(std::min_element(o.begin(), o.end(), [](auto& a, auto& b) { return a.tokens.size() < b.tokens.size(); })->tokens.size()),
                    static_cast<int>(std::max_element(o.begin(), o.end(), [](auto& a, auto& b) { return a.tokens.size() < b.tokens.size(); })->tokens.size()),
                    wall, toks * 1000.0 / wall, last - first, toks * 1000.0 / std::max(1.0, last - first),
                    static_cast<double>(toks) / std::max(1, rounds));
    }
    std::printf("RESULT PASS\n");
    return 0;
}

int run_parallel_interleave() {
    Golden doc, w;
    if (!load_golden("chat/14_document_12000", doc) || !load_golden("chat/03_code_python", w)) return 1;
    auto core = open_core({2, 16384, 1.5, 0, false});
    if (!core) return 1;
    std::vector<int32_t> big(doc.prompt.begin(), doc.prompt.begin() + 8192);
    Checks ck;
    const std::pair<double, int> configs[] = {{0.0, 0}, {60.0, 0}, {0.0, 1024}};
    for (auto [slice, ichunk] : configs) {
        std::vector<Job> js{{w.prompt, greedy(160)}, {big, greedy(4), 4}};
        js[0].cfg.draft = js[0].cfg.dflash = false;
        std::vector<Outcome> o;
        engine::BatchConfig bc;
        bc.prompt_slice_ms = slice;
        bc.interleave_chunk = ichunk;
        double wall = 0;
        if (!run_batch(*core, nullptr, js, o, bc, false, &wall)) return 1;
        // the writer's gaps while the long prompt is read (between its admission and its first token)
        const double read_end = o[1].round_at.empty() ? wall : o[1].round_at.front();
        double gap = 0, sum = 0;
        int n = 0;
        for (size_t i = 1; i < o[0].round_at.size(); ++i)
            if (o[0].round_at[i] <= read_end) {
                gap = std::max(gap, o[0].round_at[i] - o[0].round_at[i - 1]);
                sum += o[0].round_at[i] - o[0].round_at[i - 1], ++n;
            }
        std::printf("prompt slice %.0f ms, segments of %d: 8,192-token read in %.0f ms (%.0f tok/s) while a writer decodes; writer: %d rounds "
                    "during the read, longest gap %.1f ms, mean %.1f ms\n",
                    slice, ichunk ? ichunk : 4096, o[1].done.prompt_ms, 8191 / (o[1].done.prompt_ms / 1000), n, gap, n ? sum / n : 0.0);
    }
    std::printf("RESULT PASS\n");
    return 0;
}

// ms of one decode round with n slots of w rows each (chat prompts read, then their golden continuations as the
// rows, every row kept, the state put back before every round), without and with the drafter block for all n slots:
// the T(n, R) table of the batch planner (batch.cpp).
int run_parallel_rounds(const std::vector<std::string>& args) {
    const int reps = args.empty() ? 5 : std::max(1, std::atoi(args[0].c_str()));
    auto gs = chat_set(8);
    if (gs.size() != 8) return 1;
    auto core = open_core({8, 4096, 1.0, 0, true});
    if (!core) return 1;
    std::string err;
    for (int s = 0; s < 8; ++s) {
        const Golden& g = gs[static_cast<size_t>(s)];
        if (!core->reset(s, &err) || !core->prompt(s, g.prompt, nullptr, &err) || !core->save_state(s, &err))
            return std::printf("ERROR: %s\n", err.c_str()), 1;
    }
    std::printf("%5s %5s %6s %12s %14s %10s\n", "slots", "rows", "R", "ms", "ms + drafter", "experts");
    for (int n : {1, 2, 3, 4, 5, 6, 8}) {
        for (int w : {1, 2, 3, 4, 6, 8, 12, 16, 32}) {
            if (n * w > engine::kMaxWindow) continue;
            double med[2];
            int experts = 0;
            for (int form = 0; form < 2; ++form) {
                std::vector<double> ms;
                for (int r = 0; r < reps; ++r) {
                    std::vector<engine::WindowIn> in;
                    for (int s = 0; s < n; ++s) {
                        if (!core->restore_state(s, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
                        const Golden& g = gs[static_cast<size_t>(s)];
                        engine::WindowIn wi{s, std::span<const int32_t>(g.output.data(), static_cast<size_t>(std::min<int>(w, static_cast<int>(g.output.size()))))};
                        wi.force_keep = static_cast<int>(wi.tokens.size());
                        wi.draft = form == 1;
                        in.push_back(wi);
                    }
                    std::vector<engine::WindowOut> out(in.size());
                    const auto t = Clock::now();
                    if (!core->window(in, engine::Mode::decode, out, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
                    ms.push_back(ms_since(t));
                    if (form == 0) experts = core->last_experts(&err);
                }
                std::sort(ms.begin(), ms.end());
                med[form] = ms[ms.size() / 2];
            }
            std::printf("%5d %5d %6d %12.2f %14.2f %10d\n", n, w, n * w, med[0], med[1], experts);
        }
    }
    std::printf("RESULT PASS\n");
    return 0;
}

}  // namespace

int run_cache(std::vector<std::string> args) {
    if (!args.empty() && args[0] == "speed") return run_cache_speed();
    return run_cache_identity(!args.empty() && args[0] == "k8");
}

int run_parallel(std::vector<std::string> args) {
    if (!args.empty() && args[0] == "speed") return run_parallel_speed(std::vector<std::string>(args.begin() + 1, args.end()));
    if (!args.empty() && args[0] == "interleave") return run_parallel_interleave();
    if (!args.empty() && args[0] == "rounds") return run_parallel_rounds(std::vector<std::string>(args.begin() + 1, args.end()));
    return run_parallel_identity();
}

// The chunk / window threshold (M6 item): read time of n tokens through the chunk path and through 32-row windows.
int run_prompt_small(std::vector<std::string> args) {
    Golden g;
    if (!load_golden("chat/12_document_3000", g)) return 1;
    std::vector<int> ns;
    for (const std::string& a : args) ns.push_back(std::atoi(a.c_str()));
    if (ns.empty()) ns = {16, 24, 32, 33, 40, 48, 56, 63, 64, 65, 80, 96, 128, 160, 192, 256};
    auto core = open_core({1, 4096, 0.5, 0, false});
    if (!core) return 1;
    std::string err;
    std::printf("%6s %12s %12s %9s\n", "tokens", "chunk ms", "windows ms", "best");
    for (int n : ns) {
        double best[2] = {1e30, 1e30};
        for (int rep = 0; rep < 5; ++rep)
            for (int way = 0; way < 2; ++way) {
                if (!core->reset(0, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
                const std::span<const int32_t> ids(g.prompt.data(), static_cast<size_t>(n));
                const auto t = Clock::now();
                if (way == 0) {
                    if (!core->prompt(0, ids, nullptr, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
                } else {
                    engine::WindowOut wo[1];
                    for (int i = 0; i < n;) {
                        const int w = std::min(engine::kMaxWindow, n - i);
                        const engine::WindowIn wi{0, ids.subspan(static_cast<size_t>(i), static_cast<size_t>(w))};
                        if (!core->window(std::span(&wi, 1), engine::Mode::prompt, wo, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
                        i += w;
                    }
                }
                best[way] = std::min(best[way], ms_since(t));
            }
        std::printf("%6d %12.2f %12.2f %9s\n", n, best[0], best[1], best[0] < best[1] ? "chunk" : "windows");
    }
    std::printf("RESULT PASS\n");
    return 0;
}
