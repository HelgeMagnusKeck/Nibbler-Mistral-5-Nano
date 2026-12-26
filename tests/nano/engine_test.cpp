// engine_test.cpp - nano_engine_test: the Nano engine (src/nano/engine.h, 3 slots) on a truncated model (blocks 0-1,
// then the head: meaningless tokens, but the whole engine path runs - prompt chunks, decode graphs, device argmax,
// host sampling, logprobs, Sink calls, stop ids, cancel, the status snapshot, several requests at once giving each
// exactly the tokens it gets alone, also short prompts packed into one chunk, lever 78). --mtp N: the engine with MTP
// rounds of N drafts, and first an engine without, whose greedy, sampled and three-prompt tokens the MTP engine must
// give exactly. Last, the context auto-fit: 1,048,576
// tokens asked for in 6 GiB of (pretended) free GPU memory give a smaller context in status, and a request runs;
// with ctx_strict the same start is an error. Then the pinned memory the fit counts on unified memory
// (Plan::pinned_bytes) against what a load with the head screen pins.
// --copy N: copy drafts (with or without --mtp): the same checks against the engine without drafts, and oracle copy
// drafts (the reference's tokens, one in 11 made wrong; with --mtp also the MTP oracle's) on two 40-token requests at
// once, so windows past the GDP banks are kept to every length and the state is replayed. --copy-wide R (with --copy 16
// or more, lever 15): the two requests write 160 tokens, the oracles are right past token 40 but at 68 and 129, so a
// confirmed copy takes a wide window (a round writes more than copy + 1 tokens) beside the other slots, and is cut.
// ThinkControl (section 10): a thinking budget ended by the engine in the same request gives exactly the tokens of the
// server's way (the request cut at the budget, then the conversation with the wrap-up sent again). RequestSpec::one_call
// (section 11): a [TOOL_CALLS] in a call's arguments ends the request (one in a name, or after an [ARGS] outside a call,
// does not; a prompt that ends with [TOOL_CALLS] starts in a name), and the next turn continues the cached
// conversation; with RequestSpec::think_calls false a call in the thinking is thinking (ThinkControl's `after` follows
// the [/THINK], and the stop waits for a call after it), and so is one that goes out as text (RequestSpec::text_call,
// lever 70), after which a call outside the thinking is the first again.
// Exit 0/1.
// --mtp-auto 1 (with --mtp N): the draft depth per round by the drafts' probability (lever 56); the oracle requests of
// section 8 get the depths 0 .. N in turn (EngineOptions::test_depth), the others the policy's.
// Run: pwsh -File tools\gpu.ps1 -TimeoutSec 120 build\nanoeng\bin\nano_engine_test.exe [--models dir] [--blocks N] [--mtp N] [--mtp-hot K]
//      [--mtp-auto 1] [--copy N] [--copy-wide R] [--moe-sparse 1] [--prompt-moe4 1] [--expert-s2 0] (the engine's 2-bit
//      expert scales are on with --moe-sparse 1; 0 turns them off) [--experts-host-gib G [--experts-cache-gib C]] (levers
//      58 and 60, with --moe-sparse 1 and --blocks past the dense ones: the same tokens as without)
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "src/gpu/arena.h"
#include "src/gpu/gpu.h"
#include "src/gpu/stream.h"
#include "src/nano/engine.h"
#include "src/nano/weights.h"

namespace {

using namespace fp4;

class TestSink final : public Sink {
public:
    void progress(const Progress& p) override {
        std::lock_guard lock(mu_);
        ++progress_calls;
        last_progress = p;
    }
    void tokens(std::span<const int32_t> ids, std::span<const TokenInfo> info) override {
        std::lock_guard lock(mu_);
        out.insert(out.end(), ids.begin(), ids.end());
        infos.insert(infos.end(), info.begin(), info.end());
        if (engine && cancel_after > 0 && static_cast<int>(out.size()) >= cancel_after) engine->cancel(id);   // any thread, also this one
    }
    void done(Finish f) override {
        std::lock_guard lock(mu_);
        fin = f;
        finished = true;
        cv_.notify_all();
    }
    bool wait(int seconds) {
        std::unique_lock lock(mu_);
        return cv_.wait_for(lock, std::chrono::seconds(seconds), [&] { return finished; });
    }

    std::vector<int32_t> out;
    std::vector<TokenInfo> infos;
    int progress_calls = 0;
    Progress last_progress;
    Finish fin;
    bool finished = false;
    Engine* engine = nullptr;
    SlotId id = 0;
    int cancel_after = 0;

private:
    std::mutex mu_;
    std::condition_variable cv_;
};

const char* reason(FinishReason r) {
    switch (r) {
    case FinishReason::stop: return "stop";
    case FinishReason::length: return "length";
    case FinishReason::cancelled: return "cancelled";
    default: return "error";
    }
}

std::string ids_text(const std::vector<int32_t>& v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]);
    return s;
}

const std::vector<int32_t> kPrompt = {1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3, 14603, 1460, 1327, 9056, 1398, 10188, 1063, 4};

bool submit(Engine& E, TestSink& sink, Sampling sp, int max_tokens, std::vector<int32_t> stops = {}, int top_lp = -1,
            const std::vector<int32_t>* ids = nullptr, const ThinkControl* think = nullptr, bool one_call = false,
            bool think_calls = true, const TextCall& text_call = {}) {
    RequestSpec r;
    if (think) r.think = *think;
    r.one_call = one_call;
    r.think_calls = think_calls;
    r.text_call = text_call;
    r.ids = ids ? *ids : kPrompt;
    r.sampling = sp;
    r.max_tokens = max_tokens;
    r.stop_ids = stops;
    r.top_logprobs = top_lp;
    auto id = E.submit(r, &sink);
    if (!id) return std::printf("FAIL submit: %s\n", id.error().message.c_str()), false;
    sink.id = *id;
    return true;
}

int run(int argc, char** argv) {
    nano::EngineOptions o;
    o.max_context = 256;
    o.prompt_chunk = 16;   // the 22-token prompt in two chunks (16 + 6): progress twice
    o.end_block = 2;
    o.slots = 3;
    o.test_think_open = true;   // only requests with ThinkControl (section 10) start inside the thinking
    int mtp = 0, mtp_hot = 0, copy = 0;
    bool mtp_auto = false;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--models") o.model_dir = argv[++i];
        else if (std::string(argv[i]) == "--blocks") o.end_block = std::atoi(argv[++i]);
        else if (std::string(argv[i]) == "--mtp") mtp = std::atoi(argv[++i]);
        else if (std::string(argv[i]) == "--mtp-hot") mtp_hot = std::atoi(argv[++i]);
        else if (std::string(argv[i]) == "--copy") copy = std::atoi(argv[++i]);
        else if (std::string(argv[i]) == "--copy-wide") o.copy_wide = std::atoi(argv[++i]);
        else if (std::string(argv[i]) == "--mtp-auto") mtp_auto = std::atoi(argv[++i]) != 0;
        else if (std::string(argv[i]) == "--trunk8") o.trunk8 = std::atoi(argv[++i]) != 0;
        else if (std::string(argv[i]) == "--router8") o.router8 = std::atoi(argv[++i]) != 0;   // with --trunk8 1
        else if (std::string(argv[i]) == "--prompt-a8") o.prompt_a8 = std::atoi(argv[++i]);
        else if (std::string(argv[i]) == "--moe-sparse") o.moe_sparse = std::atoi(argv[++i]) != 0;
        else if (std::string(argv[i]) == "--expert-s2") o.expert_s2 = std::atoi(argv[++i]) != 0;   // engine default on (with moe_sparse)
        else if (std::string(argv[i]) == "--prompt-moe4") o.prompt_moe4 = std::atoi(argv[++i]) != 0;
        else if (std::string(argv[i]) == "--experts-host-gib") o.experts_host = static_cast<uint64_t>(std::atof(argv[++i]) * 1073741824.0);
        else if (std::string(argv[i]) == "--experts-cache-gib") o.experts_cache = static_cast<uint64_t>(std::atof(argv[++i]) * 1073741824.0);
    }
    const bool drafting = mtp > 0 || copy > 0;
    const bool wide = copy >= 16 && o.copy_wide >= 64;
    const int long_n = wide ? 160 : 40;   // section 9's requests
    const std::string dname = std::format("mtp {}{} copy {}{}", mtp, mtp_auto ? " auto" : "", copy, wide ? std::format(" wide {}", o.copy_wide) : "");
    const std::vector<int32_t>& prompt = kPrompt;
    Sampling greedy;
    greedy.temperature = 0.0f;
    Sampling sp;
    sp.temperature = 1.0f, sp.top_p = 0.95f, sp.top_k = 20, sp.seed = 7;
    std::vector<int32_t> p1 = prompt, p2(prompt.begin(), prompt.begin() + 15), p3 = prompt;
    p3.insert(p3.end(), prompt.begin() + 1, prompt.begin() + 9);   // 30 tokens: two chunks of 16
    const std::vector<int32_t>* ps[3] = {&p1, &p2, &p3};
    const Sampling sps[3] = {greedy, greedy, sp};
    // --mtp: the tokens of an engine without MTP, for the requests below
    std::vector<int32_t> ref_greedy, ref_sampled, ref_alone[3], ref_long[2];
    if (drafting) {
        auto e0 = nano::open_engine(o);
        if (!e0) return std::printf("FAIL open (no MTP): %s\n", e0.error().message.c_str()), 1;
        TestSink g0, s0, t0[3];
        if (!submit(**e0, g0, greedy, 12) || !g0.wait(60) || !submit(**e0, s0, sp, 10, {}, 3) || !s0.wait(60))
            return std::printf("FAIL reference requests did not finish\n"), 1;
        ref_greedy = g0.out, ref_sampled = s0.out;
        for (int k = 0; k < 3; ++k) {
            if (!submit(**e0, t0[k], sps[k], 10, {}, -1, ps[k]) || !t0[k].wait(60)) return std::printf("FAIL reference request %d\n", k), 1;
            ref_alone[k] = t0[k].out;
        }
        for (int k = 0; k < 2; ++k) {   // the long ones of section 9: p1 greedy, p3 sampled
            TestSink t;
            if (!submit(**e0, t, k == 0 ? greedy : sp, long_n, {}, -1, ps[k == 0 ? 0 : 2]) || !t.wait(60)) return std::printf("FAIL reference long request %d\n", k), 1;
            ref_long[k] = t.out;
        }
        std::printf("without MTP: greedy %s, sampled %s\n", ids_text(ref_greedy).c_str(), ids_text(ref_sampled).c_str());
    }
    // Oracle drafts for section 8: a request's drafts become its tokens without MTP, every one at index i % 5 == 3 made
    // wrong, so windows are kept whole and cut at every row (the head's own drafts are never right on a truncated model).
    struct Oracle {
        std::mutex mu;
        std::map<SlotId, const std::vector<int32_t>*> ref;
        int calls = 0;
    } oracle;
    o.mtp = mtp;
    o.mtp_hot = mtp_hot;
    o.mtp_auto = mtp_auto;
    o.copy = copy;
    // Oracle copy drafts for section 9: the reference's tokens, every one at index i % 11 == 7 made wrong (with
    // --copy-wide past token 40 only 68 and 129). The engine asks once per round: the most tokens a slot wrote between
    // two asks is the widest window kept.
    struct CopyOracle {
        std::mutex mu;
        std::map<SlotId, const std::vector<int32_t>*> ref;
        std::map<SlotId, int32_t> last;
        int windows = 0, most = 0;
    } coracle;
    auto copy_wrong = [wide](size_t i) { return wide && i >= 40 ? i % 61 == 7 : i % 11 == 7; };
    if (copy > 0)
        o.test_copy = [&coracle, copy_wrong](SlotId id, int32_t gen, std::span<int32_t> d) -> int {
            std::lock_guard lock(coracle.mu);
            const auto it = coracle.ref.find(id);
            if (it == coracle.ref.end()) return -1;   // the lookup
            if (const auto l = coracle.last.find(id); l != coracle.last.end()) coracle.most = std::max(coracle.most, static_cast<int>(gen - l->second));
            coracle.last[id] = gen;
            int k = 0;
            for (; k < static_cast<int>(d.size()); ++k) {
                const size_t i = static_cast<size_t>(gen) + static_cast<size_t>(k);
                if (i >= it->second->size()) break;
                d[static_cast<size_t>(k)] = copy_wrong(i) ? ((*it->second)[i] + 1) % 262144 : (*it->second)[i];
            }
            coracle.windows += k > 0;
            return k;
        };
    if (mtp > 0)
        o.test_drafts = [&oracle, wide](SlotId id, int32_t gen, std::span<int32_t> d) {
            std::lock_guard lock(oracle.mu);
            const auto it = oracle.ref.find(id);
            if (it == oracle.ref.end()) return;
            ++oracle.calls;
            for (size_t k = 0; k < d.size(); ++k) {
                const size_t i = static_cast<size_t>(gen) + k;
                if (i < it->second->size()) d[k] = i % 5 == 3 && (!wide || i < 40) ? ((*it->second)[i] + 1) % 262144 : (*it->second)[i];
            }
        };
    // --mtp-auto: the oracle's requests get every depth 0 .. mtp in turn (the policy's own choice on a truncated model
    // would rarely feed a draft), the others the policy's
    int depth_rounds[4] = {};
    if (mtp > 0 && mtp_auto)
        o.test_depth = [&oracle, &depth_rounds, mtp](SlotId id, int32_t gen) -> int {
            std::lock_guard lock(oracle.mu);
            if (oracle.ref.find(id) == oracle.ref.end()) return -1;
            const int d = static_cast<int>((static_cast<uint64_t>(gen) * 7 + id) % static_cast<uint64_t>(mtp + 1));
            if (d < 4) ++depth_rounds[d];
            return d;
        };
    std::atomic<int> packed_chunks{0}, packed_reads{0};   // lever 78 (section 5b)
    o.test_pack = [&packed_chunks, &packed_reads](int reads, int) { ++packed_chunks, packed_reads += reads; };
    auto eng = nano::open_engine(o);
    if (!eng) return std::printf("FAIL open: %s\n", eng.error().message.c_str()), 1;
    Engine& E = **eng;
    bool ok = true;
    auto check = [&](bool c, const std::string& what) {
        std::printf("%s %s\n", c ? "ok  " : "FAIL", what.c_str());
        ok = ok && c;
    };
    auto request = [&](TestSink& sink, Sampling spr, int max_tokens, std::vector<int32_t> stops = {}, int top_lp = -1,
                       const std::vector<int32_t>* ids = nullptr) -> bool { return submit(E, sink, spr, max_tokens, stops, top_lp, ids); };

    // 1. greedy, 12 tokens; the same again: the same tokens (decode graph reused across requests)
    TestSink a, b;
    if (!request(a, greedy, 12) || !a.wait(60)) return std::printf("FAIL greedy request did not finish\n"), 1;
    if (!request(b, greedy, 12) || !b.wait(60)) return std::printf("FAIL second greedy request did not finish\n"), 1;
    std::printf("greedy: %s (%s, %d tokens, prompt %.1f ms, writing %.1f ms)\n", ids_text(a.out).c_str(), reason(a.fin.reason),
                a.fin.predicted_n, a.fin.prompt_ms, a.fin.predicted_ms);
    const bool a_ended = a.fin.reason == FinishReason::stop && !a.out.empty() && a.out.back() == 2;
    check(a.fin.reason == FinishReason::length ? a.out.size() == 12 : a_ended, "greedy request: 12 tokens and length (or </s> and stop)");
    check(a.fin.predicted_n == static_cast<int>(a.out.size()) && a.fin.prompt_tokens == 22 && a.fin.slot == 0, "Finish counts and slot");
    check(a.progress_calls == 2 && a.last_progress.processed == 22 && a.last_progress.total == 22, "two progress calls, the last at 22 of 22");
    check(a.out == b.out, "the same greedy request twice gives the same tokens");
    if (drafting) check(a.out == ref_greedy, std::format("{}: the greedy tokens of the engine without drafts", dname));

    // 2. stop id: the third greedy token
    if (a.out.size() >= 3 && a.fin.reason == FinishReason::length) {
        TestSink c;
        const int32_t stop = a.out[2];
        size_t first = 0;
        while (a.out[first] != stop) ++first;
        if (!request(c, greedy, 12, {stop}) || !c.wait(60)) return std::printf("FAIL stop request did not finish\n"), 1;
        check(c.fin.reason == FinishReason::stop && c.out.size() == first + 1 && c.out.back() == stop, "a stop id ends the request after it");
    }

    // 3. sampling with a seed: twice the same tokens; logprobs with it
    TestSink d, e;
    if (!request(d, sp, 10, {}, 3) || !d.wait(60) || !request(e, sp, 10, {}, 3) || !e.wait(60))
        return std::printf("FAIL sampled requests did not finish\n"), 1;
    std::printf("sampled (seed 7): %s\n", ids_text(d.out).c_str());
    check(d.out == e.out, "the same seed gives the same sampled tokens");
    if (drafting) check(d.out == ref_sampled, std::format("{}: the sampled tokens of the engine without drafts", dname));
    bool lp_ok = d.infos.size() == d.out.size();
    for (size_t i = 0; lp_ok && i < d.infos.size(); ++i) {
        const TokenInfo& t = d.infos[i];
        lp_ok = t.n_top == 3 && t.logprob <= 0.0f && t.top_logprobs[0] >= t.top_logprobs[1] && t.top_logprobs[1] >= t.top_logprobs[2] &&
                t.logprob <= t.top_logprobs[0] + 1e-6f;
    }
    check(lp_ok, "logprobs: one TokenInfo per token, 3 alternatives in order, the token's at most the top one's");
    TestSink g;
    if (!request(g, greedy, 6, {}, 2) || !g.wait(60)) return std::printf("FAIL greedy logprob request did not finish\n"), 1;
    bool top_is_greedy = g.infos.size() == g.out.size();
    for (size_t i = 0; top_is_greedy && i < g.out.size(); ++i) top_is_greedy = g.infos[i].top_ids[0] == g.out[i];
    check(top_is_greedy, "greedy tokens are the top logprob alternatives");

    // 4. cancel from the Sink after 5 tokens; a request queued behind it still runs
    TestSink h, q;
    h.engine = &E;
    h.cancel_after = 5;
    if (!request(h, greedy, 200) || !request(q, greedy, 4)) return 1;
    const StatusSnapshot mid = E.status();
    if (!h.wait(60) || !q.wait(60)) return std::printf("FAIL cancel / queue requests did not finish\n"), 1;
    check(h.fin.reason == FinishReason::cancelled && h.out.size() == 5, "cancel inside tokens(): cancelled, nothing after that round");
    check(q.fin.reason == FinishReason::length && q.out.size() == 4, "the queued request ran after the cancelled one");
    std::printf("status while busy: round %llu, queued %d, slot request %llu\n", static_cast<unsigned long long>(mid.round), mid.queued,
                static_cast<unsigned long long>(mid.slots[0].request));

    // 5. Several at once: three prompts of different lengths (their rows at different positions in one step, their
    // prompt chunks between the steps), greedy and sampled: each gets exactly its tokens alone; then the same with one
    // of them cancelled after 3 tokens, the others undisturbed.
    {
        std::vector<int32_t> alone[3];
        for (int k = 0; k < 3; ++k) {
            TestSink t;
            if (!request(t, sps[k], 10, {}, -1, ps[k]) || !t.wait(60)) return std::printf("FAIL lone request %d did not finish\n", k), 1;
            alone[k] = t.out;
        }
        TestSink c3[3];
        for (int k = 0; k < 3; ++k)
            if (!request(c3[k], sps[k], 10, {}, -1, ps[k])) return 1;
        const StatusSnapshot busy = E.status();
        bool same = true;
        for (int k = 0; k < 3; ++k) {
            if (!c3[k].wait(60)) return std::printf("FAIL concurrent request %d did not finish\n", k), 1;
            same = same && c3[k].out == alone[k];
            std::printf("  request %d: alone %s | together %s\n", k, ids_text(alone[k]).c_str(), ids_text(c3[k].out).c_str());
        }
        check(same, "three requests at once: each exactly the tokens it gets alone");
        if (drafting)
            check(alone[0] == ref_alone[0] && alone[1] == ref_alone[1] && alone[2] == ref_alone[2],
                  std::format("{}: the three requests' tokens of the engine without drafts", dname));
        std::printf("  snapshot while busy: %d slots, %d queued\n", busy.total_slots, busy.queued);
        TestSink d3[3];
        d3[1].engine = &E;
        d3[1].cancel_after = 3;
        for (int k = 0; k < 3; ++k)
            if (!request(d3[k], sps[k], 10, {}, -1, ps[k])) return 1;
        for (int k = 0; k < 3; ++k)
            if (!d3[k].wait(60)) return std::printf("FAIL request %d of the cancel run did not finish\n", k), 1;
        check(d3[1].fin.reason == FinishReason::cancelled && d3[1].out.size() == 3 &&
                  std::equal(d3[1].out.begin(), d3[1].out.end(), alone[1].begin()),
              "the cancelled one: 3 tokens, its own");
        check(d3[0].out == alone[0] && d3[2].out == alone[2], "the other two undisturbed by the cancel");
    }

    // 5b. Packed reads (lever 78): three short prompts of 4, 5 and 6 tokens sent at once and read cold (cache_prompt
    // false) share prompt chunks (16 rows hold all three; one that comes while another's chunk runs joins the next);
    // each gets the tokens and logprobs it gets read alone, greedy and sampled. EngineOptions::test_pack counts the
    // packed chunks.
    {
        std::vector<int32_t> sq[3];
        for (int k = 0; k < 3; ++k) {
            sq[k] = {1};
            for (int t = 1; t < 4 + k; ++t) sq[k].push_back(2000 + 977 * (k + 1) * t % 50000);
        }
        auto cold = [&](TestSink& t, int k) {
            RequestSpec r;
            r.ids = sq[k];
            r.sampling = sps[k];
            r.max_tokens = 8;
            r.top_logprobs = 3;
            r.cache_prompt = false;
            auto id = E.submit(r, &t);
            if (!id) return std::printf("FAIL submit: %s\n", id.error().message.c_str()), false;
            t.id = *id;
            return true;
        };
        auto same_info = [](const TestSink& a, const TestSink& b) {
            if (a.out != b.out || a.infos.size() != b.infos.size()) return false;
            for (size_t i = 0; i < a.infos.size(); ++i)
                if (a.infos[i].logprob != b.infos[i].logprob || a.infos[i].top_ids != b.infos[i].top_ids ||
                    a.infos[i].top_logprobs != b.infos[i].top_logprobs)
                    return false;
            return true;
        };
        TestSink alone[3];
        for (int k = 0; k < 3; ++k)
            if (!cold(alone[k], k) || !alone[k].wait(60)) return std::printf("FAIL lone short request %d did not finish\n", k), 1;
        const int packs0 = packed_chunks.load(), reads0 = packed_reads.load();
        TestSink t3[3];
        for (int k = 0; k < 3; ++k)
            if (!cold(t3[k], k)) return 1;
        bool same = true;
        for (int k = 0; k < 3; ++k) {
            if (!t3[k].wait(60)) return std::printf("FAIL short request %d did not finish\n", k), 1;
            same = same && same_info(alone[k], t3[k]);
            std::printf("  short request %d (%zu tokens): alone %s | at once %s\n", k, sq[k].size(), ids_text(alone[k].out).c_str(),
                        ids_text(t3[k].out).c_str());
        }
        const int packs = packed_chunks.load() - packs0, reads = packed_reads.load() - reads0;
        std::printf("  packed chunks %d with %d reads\n", packs, reads);
        check(packs >= 1 && reads >= 2, std::format("three short prompts at once: read in packed chunks ({} chunks, {} reads)", packs, reads));
        check(same, "three short prompts at once, packed: each exactly the tokens and logprobs it gets alone");
    }

    // 8. MTP with oracle drafts: the three prompts at once, windows kept to different lengths in one step
    if (mtp > 0) {
        TestSink r3[3];
        {
            std::lock_guard lock(oracle.mu);   // the hook waits until the ids are known
            for (int k = 0; k < 3; ++k) {
                if (!request(r3[k], sps[k], 10, {}, -1, ps[k])) return 1;
                oracle.ref[r3[k].id] = &ref_alone[k];
            }
        }
        bool same = true;
        for (int k = 0; k < 3; ++k) {
            if (!r3[k].wait(60)) return std::printf("FAIL oracle request %d did not finish\n", k), 1;
            same = same && r3[k].out == ref_alone[k];
        }
        std::printf("  oracle drafts: %d rounds for 3 x 9 tokens after the first (27 without kept drafts)\n", oracle.calls);
        if (mtp_auto) std::printf("  rounds by depth (test_depth): 0: %d, 1: %d, 2: %d, 3: %d\n", depth_rounds[0], depth_rounds[1], depth_rounds[2], depth_rounds[3]);
        check(same && oracle.calls < 27, std::format("{}: oracle drafts kept in part, the tokens of the engine without MTP", dname));
    }

    // 9. Copy drafts from the oracle: p1 greedy and p3 sampled, 40 tokens each (--copy-wide: 160), at once (copy windows
    // of different widths in one step, beside a slot without copy: p2 greedy with the lookup)
    if (copy > 0) {
        TestSink c[3];
        {
            std::scoped_lock lock(coracle.mu, oracle.mu);   // the hooks wait until the ids are known
            if (!request(c[0], greedy, long_n, {}, -1, ps[0]) || !request(c[1], sp, long_n, {}, -1, ps[2]) || !request(c[2], greedy, 10, {}, -1, ps[1]))
                return 1;
            coracle.ref[c[0].id] = &ref_long[0];
            coracle.ref[c[1].id] = &ref_long[1];
            if (mtp > 0) {   // the MTP drafts from their oracle too: a copy window needs the head's first draft to agree
                oracle.ref[c[0].id] = &ref_long[0];
                oracle.ref[c[1].id] = &ref_long[1];
            }
        }
        for (int k = 0; k < 3; ++k)
            if (!c[k].wait(60)) return std::printf("FAIL copy request %d did not finish\n", k), 1;
        std::printf("  oracle copy windows: %d; drafts offered / kept: %d / %d and %d / %d; most tokens in a round %d\n", coracle.windows, c[0].fin.draft_n,
                    c[0].fin.draft_accepted, c[1].fin.draft_n, c[1].fin.draft_accepted, coracle.most);
        std::printf("  copy greedy:  %s\n  reference:    %s\n", ids_text(c[0].out).c_str(), ids_text(ref_long[0]).c_str());
        check(c[0].out == ref_long[0] && c[1].out == ref_long[1] && c[2].out == ref_alone[1],
              std::format("{}: oracle copy drafts, {} greedy and {} sampled tokens at once: the tokens of the engine without drafts", dname, long_n, long_n));
        check(coracle.windows > 4 && c[0].fin.draft_accepted > 10 && c[1].fin.draft_accepted > 10, "the copy windows were used and kept in part");
        if (wide) check(coracle.most > copy + 1, std::format("a wide copy window was kept (a round wrote {} tokens, more than {})", coracle.most, copy + 1));
    }

    // 10. ThinkControl: budget 4, a wrap-up of three ids ending with [/THINK] (35). The engine's way: one request of 14
    // tokens. The server's way: the first 4 tokens alone, then prompt + those + the wrap-up for the remaining 7. Greedy
    // and sampled with logprobs (the engine's own ids: logprob 0, no alternatives); with --mtp the wrap-up goes in as
    // drafts; with --copy the copy windows run beside it (none while a slot has its own ids to feed). Also two at once
    // with a plain request beside them.
    check(E.think_control(), "the engine honours ThinkControl");
    {
        const std::vector<int32_t> wrap = {1300, 1301, 35}, close = {35};
        ThinkControl tc;
        tc.thinking = true, tc.budget = 4, tc.wrap = wrap, tc.close = close;
        const int B = 4, total = 14;
        for (int form = 0; form < 2; ++form) {
            const Sampling spf = form == 0 ? greedy : sp;
            const int lp = form == 0 ? -1 : 3;
            TestSink first, rest, ctl, ctl2, plain;
            if (!request(first, spf, B, {}, lp) || !first.wait(60)) return std::printf("FAIL think: first part\n"), 1;
            bool markers = false;
            for (int32_t t : first.out) markers = markers || t == 34 || t == 35 || t == 9 || t == 2;
            std::vector<int32_t> pt = prompt;
            pt.insert(pt.end(), first.out.begin(), first.out.end());
            pt.insert(pt.end(), wrap.begin(), wrap.end());
            const int left = total - B - static_cast<int>(wrap.size());
            if (!request(rest, spf, left, {}, lp, &pt) || !rest.wait(60)) return std::printf("FAIL think: second part\n"), 1;
            std::vector<int32_t> want = first.out;
            want.insert(want.end(), wrap.begin(), wrap.end());
            want.insert(want.end(), rest.out.begin(), rest.out.end());
            if (!submit(E, ctl, spf, total, {}, lp, nullptr, &tc) || !ctl.wait(60)) return std::printf("FAIL think: engine's way\n"), 1;
            if (!submit(E, ctl2, spf, total, {}, lp, nullptr, &tc) || !request(plain, spf, 10, {}, lp) || !ctl2.wait(60) || !plain.wait(60))
                return std::printf("FAIL think: two at once\n"), 1;
            const char* name = form == 0 ? "greedy" : "sampled";
            std::printf("  think %s: server's way %s | engine's way %s\n", name, ids_text(want).c_str(), ids_text(ctl.out).c_str());
            if (markers) {
                std::printf("  (the first %d tokens hold a marker: comparison skipped)\n", B);
                continue;
            }
            check(ctl.out == want && ctl.fin.reason == FinishReason::length && ctl.fin.predicted_n == total,
                  std::format("think {}: budget {} ended by the engine, the tokens of the server's two passes", name, B));
            check(ctl2.out == want, std::format("think {}: the same beside a plain request", name));
            bool own = ctl.infos.size() == (lp >= 0 ? ctl.out.size() : 0);
            for (size_t i = 0; own && lp >= 0 && i < ctl.infos.size(); ++i) {
                const bool w = i >= static_cast<size_t>(B) && i < static_cast<size_t>(B) + wrap.size();
                own = w ? ctl.infos[i].n_top == 0 && ctl.infos[i].logprob == 0.0f : ctl.infos[i].n_top == 3;
            }
            if (lp >= 0) check(own, "think sampled: the wrap-up's TokenInfo empty, the model's with 3 alternatives");
        }
    }

    // 11. RequestSpec::one_call: a [TOOL_CALLS] in a call's arguments ends the request as a stop id does (delivered
    // last, never fed). The engine's own ids write the calls (the truncated model writes no markers of its own): the
    // budget's wrap-up [/THINK] after `B` thinking tokens, then ThinkControl::after with the markers of each case (with
    // --mtp they go in as drafts, so the stop cuts a window). With one_call the request ends at the [TOOL_CALLS] `stop`
    // of `after`; without, it goes on. A prompt that ends with a forced call's opening (its [ARGS]) starts in the
    // arguments, one that ends with [TOOL_CALLS] (the server's pass after it) in the name; an [ARGS] before any
    // [TOOL_CALLS] is text, a [TOOL_CALLS] before the call's [ARGS] part of its name (src/chat's Parser): neither makes
    // the next [TOOL_CALLS] a second call. With think_calls false, a call in a wrap-up that opens the thinking again
    // ([THINK] ... [/THINK]) is thinking: `after` follows its [/THINK] and the request ends at the second call after
    // it, not at the first (think_calls true: that call would be one, and no `after` would follow). Lever 70: a call the
    // parser writes out as text (RequestSpec::text_call; here the name 1306) puts the reply back where it stood: the
    // next call is the first (the stop waits for the one after it), and with think_calls true a text call in the
    // thinking leaves it open (`after` follows its [/THINK]). The next turn, the prompt and every token but the stop id
    // and then one more, continues the cached conversation.
    {
        constexpr int32_t kCalls = 9, kArgsId = 32, kThinkId = 34, kThinkEndId = 35;
        const std::vector<int32_t> close = {kThinkEndId};
        struct Case {
            const char* what;
            std::vector<int32_t> ids, after;
            int budget;
            size_t stop;                  // the index in `after` of the [TOOL_CALLS] the request ends with
            std::vector<int32_t> wrap{};  // the budget's wrap-up (empty: a bare [/THINK])
            bool think_calls = true;
            TextCall text_call{};         // RequestSpec::text_call (lever 70)
        };
        const TextCall text_1306 = [](std::span<const int32_t> name) { return name.size() == 1 && name[0] == 1306; };
        std::vector<int32_t> opened = prompt;   // [TOOL_CALLS] name [ARGS]: a forced call's opening
        opened.insert(opened.end(), {kCalls, 1300, kArgsId});
        std::vector<int32_t> called = prompt;   // [TOOL_CALLS]: the server's own, a pass that goes on from it
        called.push_back(kCalls);
        const Case cases[] = {
            {"a call, then the next one's [TOOL_CALLS]", prompt, {kCalls, 1300, kArgsId, 1301, 1302, kCalls, 1303}, 2, 5},
            {"after a forced opening, a [TOOL_CALLS]", opened, {1301, kCalls, 1302}, 1, 1},
            {"an [ARGS] before the first call", prompt, {kArgsId, 1305, kCalls, 1300, kArgsId, 1301, kCalls, 1302}, 2, 6},
            {"a [TOOL_CALLS] in the call's name", prompt, {kCalls, 1300, kCalls, 1301, kArgsId, 1302, kCalls, 1303}, 2, 6},
            {"a prompt that ends with [TOOL_CALLS]", called, {1300, kArgsId, 1301, kCalls, 1302}, 2, 3},
            {"a call in the thinking, think_calls false", prompt, {kCalls, 1306, kArgsId, 1307, kCalls, 1308}, 2, 4,
             {kThinkId, kCalls, 1300, kArgsId, 1301, kThinkEndId}, false},
            {"a call that went out as text, then two calls", prompt,
             {kCalls, 1306, kArgsId, 1307, kCalls, 1300, kArgsId, 1301, kCalls, 1302}, 2, 8, {}, true, text_1306},
            {"a text call in the thinking, think_calls true", prompt, {kCalls, 1300, kArgsId, 1307, kCalls, 1308}, 2, 4,
             {kThinkId, kCalls, 1306, kArgsId, 1301, kThinkEndId}, true, text_1306},
        };
        for (const Case& c : cases) {
            for (int form = 0; form < 2; ++form) {
                const Sampling spf = form == 0 ? greedy : sp;
                const std::vector<int32_t>& wrap = c.wrap.empty() ? close : c.wrap;
                ThinkControl tc;
                tc.thinking = true, tc.budget = c.budget, tc.wrap = wrap, tc.close = close, tc.after = c.after;
                TestSink one, next, free;
                if (!submit(E, one, spf, 30, {}, -1, &c.ids, &tc, true, c.think_calls, c.text_call) || !one.wait(60))
                    return std::printf("FAIL one_call: request\n"), 1;
                bool markers = false;   // the model's own thinking tokens: a marker there would change the plan
                for (int k = 0; k < c.budget && k < static_cast<int>(one.out.size()); ++k)
                    markers = markers || one.out[static_cast<size_t>(k)] < 1000;
                const char* name = form == 0 ? "greedy" : "sampled";
                std::printf("  one_call %s, %s: %s\n", c.what, name, ids_text(one.out).c_str());
                if (markers) {
                    std::printf("  (the model's thinking tokens hold a marker: checks skipped)\n");
                    continue;
                }
                const size_t B = static_cast<size_t>(c.budget), stop_at = c.stop;
                std::vector<int32_t> want(one.out.begin(), one.out.begin() + static_cast<ptrdiff_t>(std::min(B, one.out.size())));
                want.insert(want.end(), wrap.begin(), wrap.end());
                want.insert(want.end(), c.after.begin(), c.after.begin() + static_cast<ptrdiff_t>(stop_at) + 1);
                check(one.out == want && one.fin.reason == FinishReason::stop,
                      std::format("one_call {} ({}): ends with the second call's [TOOL_CALLS], delivered last (want {})", c.what, name, ids_text(want)));
                // the next turn right away, so it finds the conversation where it was left
                std::vector<int32_t> cont = c.ids;
                cont.insert(cont.end(), one.out.begin(), one.out.end() - 1);
                cont.push_back(1304);
                if (!submit(E, next, greedy, 2, {}, -1, &cont) || !next.wait(60)) return std::printf("FAIL one_call: next turn\n"), 1;
                const int kept = static_cast<int>(c.ids.size() + one.out.size()) - 1;
                check(next.fin.cached_tokens == kept,
                      std::format("one_call {} ({}): the next turn continues the cached conversation (cached {}, want {}: all but the stop id)",
                                  c.what, name, next.fin.cached_tokens, kept));
                if (!submit(E, free, spf, 30, {}, -1, &c.ids, &tc, false, c.think_calls, c.text_call) || !free.wait(60))
                    return std::printf("FAIL one_call: control\n"), 1;
                const bool prefix = free.out.size() > one.out.size() && std::equal(one.out.begin(), one.out.end(), free.out.begin());
                check(prefix, std::format("one_call {} ({}): without it the request goes on past that [TOOL_CALLS] ({} tokens)", c.what, name,
                                          free.out.size()));
            }
        }
    }

    // 6. refusals
    RequestSpec empty;
    TestSink z;
    check(!E.submit(empty, &z), "an empty prompt is refused");

    // 7. the snapshot when idle
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const StatusSnapshot st = E.status();
    check(st.total_slots == 3 && st.n_ctx == 256 && st.slots[0].state == SlotState::idle && st.round > 0 && st.queued == 0,
          "idle snapshot: 3 slots, slot 0 idle, rounds counted");

    // 8. context auto-fit (engine.h): the free memory pretended, so the test takes no more than that
    eng->reset();   // the engine above ends first (E is not used after this)
    {
        nano::EngineOptions f = o;
        f.max_context = 1 << 20;
        f.test_gpu_free = 6ull << 30;
        auto ef = nano::open_engine(f);
        if (!ef) {
            check(false, std::format("auto-fit: the engine did not start: {}", ef.error().message));
        } else {
            const int n_ctx = (*ef)->status().n_ctx;
            check(n_ctx >= 8192 && n_ctx < (1 << 20) && n_ctx % 4096 == 0,
                  std::format("auto-fit: 1,048,576 asked for in 6 GiB: context {} in status (a multiple of 4,096, at least 8,192)", n_ctx));
            TestSink s;
            Sampling greedy_sp;
            greedy_sp.temperature = 0.0f;
            const bool sent = submit(**ef, s, greedy_sp, 5);
            check(sent && s.wait(60) && s.fin.reason == FinishReason::length && s.out.size() == 5, "auto-fit: a request runs in it");
        }
    }
    {   // ctx_strict (--ctx-strict): the same context does not start rather than shrink
        nano::EngineOptions f = o;
        f.max_context = 1 << 20;
        f.test_gpu_free = 6ull << 30;
        f.ctx_strict = true;
        auto ef = nano::open_engine(f);
        check(!ef && ef.error().message.find("context 1048576 does not fit") != std::string::npos &&
                  ef.error().message.find("--ctx-strict") != std::string::npos,
              std::format("ctx_strict: 1,048,576 asked for in 6 GiB is an error: {}", ef ? std::string("it started") : ef.error().message));
    }
    {   // Plan::pinned_bytes, which the fit takes off the free memory on unified memory (ctx_fit.h), is what the load
        // pins: the embedding, the K8 head of the head screen, the read ring, its piece tables and the expert counters
        nano::PlanOptions po;
        po.end_block = std::clamp(o.end_block, 1, 40);
        po.head = o.end_block < 40 ? 1 : -1;
        po.head8 = po.head_screen = true;
        auto dev = gpu::start();
        auto plan = dev ? nano::make_plan(o.model_dir, po) : std::unexpected(dev.error());
        auto arena = plan ? gpu::Arena::create(plan->device_bytes()) : std::unexpected(plan.error());
        auto stream = arena ? gpu::Stream::create() : std::unexpected(arena.error());
        if (!stream) {
            check(false, std::format("pinned memory: no plan, arena or stream: {}", stream.error().message));
        } else {
            const uint64_t want = plan->pinned_bytes();
            const size_t before = (*arena)->mapped_total();
            auto w = nano::load(std::move(*plan), **arena, stream->get());
            const uint64_t got = (*arena)->mapped_total() - before;
            check(w && got == want, std::format("pinned memory: the load pinned {} bytes, Plan::pinned_bytes {}{}", got, want,
                                                w ? std::string() : "; load: " + w.error().message));
            if (!w || got != want) std::printf("%s", (*arena)->budget().c_str());
        }
    }
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) { return run(argc, argv); }
