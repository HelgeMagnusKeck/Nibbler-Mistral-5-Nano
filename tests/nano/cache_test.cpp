// cache_test.cpp - nano_cache_test: the Nano engine's conversation cache (engine.h) on a truncated model (blocks 0-1
// and the head, 3 slots, prompt chunks of 8). An engine with the cache off reads every prompt from position 0 and gives
// the reference tokens; the cached engine must give exactly them (greedy) with the same logprob bits (top_logprobs 0)
// while reading less, and report what it took from the cache (Finish::cached_tokens, Progress::cached):
//   A  P (22 ids), 10 tokens                         fresh: cached 0
//   B  P + A's tokens + new                          the slot's own state: 22 + 10 - 1 = 31
//   C  P + A's first 4 tokens + other                leaves the slot's tokens at 26: the snapshot where A's last chunk began, 16
//   D  P again                                       the same snapshot, 16 (one token must be read)
//   E  another prompt                                an empty slot (not D's), cached 0
//   F  P + D's tokens + new                          D's slot, its own state: 31
//   G  B's prompt with another cache_salt            nothing shared: cached 0
// then on the same engine the cache divergence check (lever 47, divergence_section): earlier turns sent back unchanged,
// shortened and rewritten.
// Then an engine with snap_stride 8: A, then X = P's first 12 ids + other: the stride snapshot at 8.
// Then snapshots along a long read (lever 32): 4 snapshots per slot, snap_stride 32, a 150-id document D:
//   L1 D + qa                       fresh; stride snapshots at 32, 64, 96, 128 and the tail at 154, which takes 64's
//                                   entry (lever 90: not the guard 32, not the newest 128; before: 152, the last chunk's
//                                   start, in place of 128)
//   L2 D + qb                       the stride snapshot at 128 (before: 96); the fork point 150 (where L2 leaves L1) kept,
//                                   its tail in 128's entry
//   L3 D + qc                       the fork point: 150
//   L4 D edited at 70 + qa          the guard 32 (before: the mid-read snapshot 64, which L1's tail took); stride points
//                                   64, 102, 134 from there and the fork point 70, thinned to 32 70 134 and its tail
//   L5 D edited at 70 and 120 + qa  L4's fork point 70 (before: 96; L4's tail took 102's entry)
// These sections run the earlier slot choice (slot_keep 0, the most reused tokens). Then the default choice
// (slot_pick.h; stride 32, 4 snapshots):
//   L1 D + qa                       fresh
//   K2 D edited at 40 + qb          another conversation sharing 40 ids: an empty slot with a copy of L1's snapshot at 32
//                                   (lever 69; before: cached 0), not L1's slot
//   K3 L1 + its answer + n1         L1's slot, its own state
//   K4 K3 edited at 70              a new version of K3 (the same last 64 ids): K3's slot from a snapshot below 70
//   no evictions
// Then the tail snapshot of a read (tail_section below): a short prompt sent again (an exact repeat: nothing read), and
// a next turn whose history leaves the written tokens right after the prompt, read 2 tokens; the tail never thins a fork
// point; one entry per slot; after a long read whose stride points filled every entry, the tail takes a point's entry
// (lever 90) and the next turns resume from it. Then lever 69 (sys_section): new conversations behind the same system
// head (system prompt, tools) resume from its end, in their slot or from a copy of another slot's snapshot (idle or
// still running); a prompt of several chunks sent again is an exact repeat. Then where a read starts (live_section, the review of lever 68): a
// conversation that goes on from the slot's own state keeps that point, so an edit of its last message reads only that
// message again. Then exact repeats (repeat_section): the first token from the row the slot's last read kept, against
// the option off and the cache off. The sections before run with the option on (EngineOptions::repeat 1). Then the read
// order (order_section, lever 54): requests submitted together, the shortest read first and a follower resuming from
// its leader's snapshot, against round robin.
// --mtp N: the cached engines with MTP rounds (the head's cache follows; the references stay those without MTP), their
// drafts replaced by the reference tokens with every fifth wrong, so rounds keep several rows and stop inside a window.
// The head's own drafts (before that) must equal those of an MTP engine without cache: its cache resumed exactly.
// --tail, or any of --trunk8 1 --prompt-a8 N --prompt-moe4 1 --moe-sparse 1 --kv8 1 --prompt-dsa8 1 --trunk4 G --prompt-t4x2 1:
// only the tail, lever 69, exact repeat and read order sections, with those options (their requests resume from snapshots
// only, so the prompt-row options keep the bits of a cold read there), and live_section when no prompt-row option is on.
// --kv-pool 1: the cached engines keep their conversations in one pool that all slots share (levers 20 / 33 and 31), with
// the default slot choice. Every check of the bits stays; a request may find more in the cache than with one
// conversation a slot, never less; which slots, how many copies and snapshots is then nano_pool_test's to check, and
// not run are the divergence section (its counts are of slots) and the slot choice section.
// Run: pwsh -File tools\gpu.ps1 -TimeoutSec 120 build\nanoeng\bin\nano_cache_test.exe [--models dir] [--mtp N] [--tail ...]
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "src/nano/dims.h"
#include "src/nano/engine.h"
#include "src/text/tokenizer.h"

namespace {

using namespace fp4;

std::atomic<int> g_seq{0};   // the order of the sinks' first progress and done calls (requests at once)

class TestSink final : public Sink {
public:
    void progress(const Progress& p) override {
        std::lock_guard lock(mu_);
        if (calls++ == 0) first = p, first_seq = ++g_seq;
        last = p;
        cv_.notify_all();
    }
    void tokens(std::span<const int32_t> ids, std::span<const TokenInfo> inf) override {
        std::lock_guard lock(mu_);
        out.insert(out.end(), ids.begin(), ids.end());
        info.insert(info.end(), inf.begin(), inf.end());
    }
    void done(Finish f) override {
        std::lock_guard lock(mu_);
        fin = f;
        finished = true;
        done_seq = ++g_seq;
        cv_.notify_all();
    }
    bool wait(int seconds) {
        std::unique_lock lock(mu_);
        return cv_.wait_for(lock, std::chrono::seconds(seconds), [&] { return finished; });
    }
    // until the request has read `rows` prompt rows (or ended); false on the time limit
    bool wait_read(int rows, int seconds) {
        std::unique_lock lock(mu_);
        return cv_.wait_for(lock, std::chrono::seconds(seconds), [&] { return finished || last.processed >= rows; });
    }
    bool is_finished() {
        std::lock_guard lock(mu_);
        return finished;
    }
    std::vector<int32_t> out;
    std::vector<TokenInfo> info;
    Progress first, last;
    int calls = 0, first_seq = 0, done_seq = 0;
    Finish fin;
    bool finished = false;

private:
    std::mutex mu_;
    std::condition_variable cv_;
};

struct Req {
    const char* name;
    std::vector<int32_t> ids;
    std::string salt;
    int max_tokens = 10;
    int with_prev = 0;   // > 0: submitted once the previous request has read this many rows; both run at once
};

struct Got {
    std::vector<int32_t> out;
    std::vector<TokenInfo> info;   // every written token's logprob (top_logprobs 0)
    Finish fin;
    Progress first, last;
    int calls = 0, first_seq = 0, done_seq = 0;
};

bool submit(Engine& E, const Req& q, TestSink& sink) {
    RequestSpec r;
    r.ids = q.ids;
    r.sampling.temperature = 0.0f;
    r.max_tokens = q.max_tokens;
    r.cache_salt = q.salt;
    r.top_logprobs = 0;   // each token's logprob: its logit less the log-sum-exp of its whole row, so a row's bits show
    auto id = E.submit(r, &sink);
    if (!id) return std::printf("FAIL submit %s: %s\n", q.name, id.error().message.c_str()), false;
    return true;
}

bool collect(const Req& q, TestSink& sink, Got& g) {
    if (!sink.wait(60)) return std::printf("FAIL %s did not finish\n", q.name), false;
    if (sink.fin.reason == FinishReason::error) return std::printf("FAIL %s: %s\n", q.name, sink.fin.error ? sink.fin.error : "error"), false;
    g.out = sink.out, g.info = sink.info, g.fin = sink.fin, g.first = sink.first, g.last = sink.last, g.calls = sink.calls;
    g.first_seq = sink.first_seq, g.done_seq = sink.done_seq;
    return true;
}

bool ask(Engine& E, const Req& q, Got& g) {
    TestSink sink;
    return submit(E, q, sink) && collect(q, sink, g);
}

// Two requests at once: b submitted once a has read `rows` rows, while a still reads or writes (submitted_early: a had
// not ended then).
bool ask_pair(Engine& E, const Req& a, const Req& b, int rows, Got& ga, Got& gb, bool& submitted_early) {
    TestSink sa, sb;
    if (!submit(E, a, sa)) return false;
    if (!sa.wait_read(rows, 60)) return std::printf("FAIL %s did not read %d rows\n", a.name, rows), false;
    submitted_early = !sa.is_finished();
    if (!submit(E, b, sb)) return false;
    return collect(a, sa, ga) && collect(b, sb, gb);
}

std::vector<int32_t> cat(std::initializer_list<std::vector<int32_t>> parts) {
    std::vector<int32_t> v;
    for (const auto& p : parts) v.insert(v.end(), p.begin(), p.end());
    return v;
}

// --mtp: the running request's reference tokens, the oracle for its drafts (requests run one at a time)
const std::vector<int32_t>* g_oracle = nullptr;
int g_oracle_calls = 0;
std::vector<int32_t>* g_record = nullptr;   // the head's drafts of the running request, as it made them

bool g_pool = false;   // --kv-pool 1
// the tokens a request takes from the cache: as many as expected, with the shared pool at least
bool cached_ok(int got, int want) { return g_pool ? got >= want : got == want; }

int failures = 0, checks = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) ++failures;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

// The same tokens with the same logprobs, bit for bit (a cache entry or a row with other bits changes the logits even
// where the argmax stays: one KV row short at a copy's boundary wrote the same tokens)
bool same_bits(const Got& a, const Got& b) {
    if (a.out != b.out || a.info.size() != a.out.size() || b.info.size() != b.out.size()) return false;
    for (size_t t = 0; t < a.info.size(); ++t)
        if (std::memcmp(&a.info[t].logprob, &b.info[t].logprob, sizeof(float)) != 0) return false;
    return true;
}

// The long document of the stride section: 150 ids, with the id at `at1` / `at2` changed (-1: none).
std::vector<int32_t> doc(int at1, int at2) {
    std::vector<int32_t> d = {1};
    for (int k = 0; k < 149; ++k) d.push_back(1000 + k * 7919 % 50000);
    if (at1 >= 0) d[static_cast<size_t>(at1)] = 99;
    if (at2 >= 0) d[static_cast<size_t>(at2)] = 99;
    return d;
}

const std::vector<int32_t> kP = {1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3, 14603, 1460, 1327, 9056, 1398, 10188, 1063, 4};

// Lever 47 on the engine of A-G (which left none: continued, retried, other conversations, salted): a client that sends
// a conversation's earlier turn back changed (Finish::divergence, CacheStatus counters; engine_api.h cache_divergence).
//   T1  Q                                fresh
//   T2  Q + T1's reply + U2              T1's reply sent back unchanged: none
//   H3  Q + T1's reply less its ids 2-3 (a client that drops the thinking) + U2 + T2's reply + U3
//       differs in the history at |Q| + 2; the cached text ends 2 ids early in the new prompt
//   T2  again                            a branch off H3's conversation (its reply never comes back): none, T2's tokens
//   H3b T2 + T2's reply with id 5 rewritten + U3    differs in its last reply at |T2| + 5
bool divergence_section(Engine& E) {
    g_oracle = nullptr, g_record = nullptr;
    const CacheStatus c0 = E.status().cache;
    check(c0.divergences == 0 && c0.divergence_tokens_lost == 0 && c0.divergence_last_at == -1 && c0.divergence_last_ideal == -1,
          std::format("A-G: no divergence counted ({}, last at {})", c0.divergences, c0.divergence_last_at));
    const std::vector<int32_t> q = {1, 36, 4101, 4202, 4303, 4404, 4505, 4606, 4707, 4808, 4909, 37, 3, 4010},
                               u2 = {5111, 5212, 5313, 5414, 5515, 5616, 5717, 5818, 5919, 5020, 5121, 5222},
                               u3 = {6131, 6232, 6333, 6434, 6535, 6636};
    Got t1, t2, h3, t2b, h3b;
    if (!ask(E, {"T1", q, ""}, t1)) return false;
    const std::vector<int32_t> h = t1.out;
    if (h.size() < 6) return std::printf("FAIL T1 wrote %zu tokens (6 needed)\n", h.size()), false;
    const std::vector<int32_t> p2 = cat({q, h, u2});
    if (!ask(E, {"T2", p2, ""}, t2)) return false;
    check(t2.fin.divergence.ideal < 0 && t2.fin.cached_tokens == static_cast<int>(q.size() + h.size()) - 1,
          std::format("T2 (T1's reply sent back unchanged): no divergence (ideal {}), resumed at {}", t2.fin.divergence.ideal, t2.fin.cached_tokens));
    const std::vector<int32_t> h2 = t2.out;
    // T2's conversation as the slot keeps it: its prompt and reply but the last token
    const std::vector<int32_t> conv = cat({p2, std::vector<int32_t>(h2.begin(), h2.end() - 1)});
    const int n = static_cast<int>(conv.size());
    std::vector<int32_t> hd = h;
    hd.erase(hd.begin() + 2, hd.begin() + 4);
    const std::vector<int32_t> p3 = cat({q, hd, u2, h2, u3});
    if (!ask(E, {"H3", p3, ""}, h3)) return false;
    int lcp = 0;
    while (lcp < n && conv[static_cast<size_t>(lcp)] == p3[static_cast<size_t>(lcp)]) ++lcp;
    auto snippets_ok = [&](const CacheDivergence& d, const std::vector<int32_t>& now) {
        if (d.before_n != std::min(d.at, CacheDivergence::kBefore)) return false;
        const int from = d.at - d.before_n;
        if (d.cached_n != std::min(n - from, CacheDivergence::kSnip) || d.fresh_n != std::min(static_cast<int>(now.size()) - from, CacheDivergence::kSnip)) return false;
        for (int k = 0; k < d.cached_n; ++k)
            if (d.cached[static_cast<size_t>(k)] != conv[static_cast<size_t>(from + k)]) return false;
        for (int k = 0; k < d.fresh_n; ++k)
            if (d.fresh[static_cast<size_t>(k)] != now[static_cast<size_t>(from + k)]) return false;
        return true;
    };
    const CacheDivergence& d3 = h3.fin.divergence;
    check(d3.ideal == n && d3.at == lcp && lcp == static_cast<int>(q.size()) + 2 && d3.prompt == static_cast<int>(p2.size()) && d3.at < d3.prompt &&
              d3.end == n - 2 && d3.resume == h3.fin.cached_tokens && d3.lost == d3.end - d3.resume && snippets_ok(d3, p3),
          std::format("H3 (T1's reply less 2 ids): ideal {} (expected {}), differs at {} in the history (expected {}, conversation prompt {}), "
                      "ends at {} (expected {}), resumes at {} (cached {}), {} read again",
                      d3.ideal, n, d3.at, q.size() + 2, d3.prompt, d3.end, n - 2, d3.resume, h3.fin.cached_tokens, d3.lost));
    const CacheStatus c3 = E.status().cache;
    check(c3.divergences == 1 && c3.divergence_tokens_lost == d3.lost && c3.divergence_last_at == d3.at && c3.divergence_last_ideal == n,
          std::format("H3: counters {} divergence(s), {} tokens lost, last at {} of {}", c3.divergences, c3.divergence_tokens_lost,
                      c3.divergence_last_at, c3.divergence_last_ideal));
    if (!ask(E, {"T2 again", p2, ""}, t2b)) return false;
    check(t2b.fin.divergence.ideal < 0 && t2b.out == h2,
          std::format("T2 again (a branch off H3's conversation): no divergence (ideal {}), T2's tokens: {}", t2b.fin.divergence.ideal, t2b.out == h2));
    if (h2.size() < 3) return std::printf("FAIL T2 wrote %zu tokens (3 needed for H3b)\n", h2.size()), false;
    const size_t at = std::min<size_t>(5, h2.size() - 2);
    std::vector<int32_t> h2r = h2;
    h2r[at] += 1;
    const std::vector<int32_t> p4 = cat({p2, h2r, u3});
    if (!ask(E, {"H3b", p4, ""}, h3b)) return false;
    const CacheDivergence& d4 = h3b.fin.divergence;
    const int at4 = static_cast<int>(p2.size() + at);
    check(d4.ideal == n && d4.at == at4 && d4.prompt == static_cast<int>(p2.size()) && d4.end == n && d4.resume == h3b.fin.cached_tokens &&
              d4.lost == n - d4.resume && snippets_ok(d4, p4),
          std::format("H3b (T2's reply rewritten at {}): ideal {}, differs at {} in its last reply (expected {}), ends at {}, resumes at {}, {} read again",
                      at, d4.ideal, d4.at, at4, d4.end, d4.resume, d4.lost));
    const CacheStatus c4 = E.status().cache;
    check(c4.divergences == 2 && c4.divergence_tokens_lost == d3.lost + d4.lost && c4.divergence_last_at == at4 && c4.divergence_last_ideal == n,
          std::format("H3b: counters {} divergences, {} tokens lost, last at {} of {}", c4.divergences, c4.divergence_tokens_lost,
                      c4.divergence_last_at, c4.divergence_last_ideal));
    return true;
}

// One engine's requests against references (the same options, the cache off): the tokens of a fresh read, the cached
// tokens expected, which requests share a slot, the copies and snapshots counted. --mtp N: the head's drafts equal
// those of an MTP engine without cache (oracle drafts as in the other sections; not for requests that run at once).
struct Part {
    const char* tag;
    int chunk = 64, stride = 0, snapshots = 2;
    int keep = -2;   // slot_keep; -2: the base options'
    int ctx = 0;     // max_context; 0: the base options'
    int blocks = 0;  // end_block; 0: the base options' (4: blocks 0-3, block 3 the first with attention, whose KV a copy takes)
    std::vector<Req> reqs;
    std::vector<int> expect;
    std::vector<const char*> why;
    std::vector<std::array<int, 3>> slots;   // {a, b, 1}: requests a and b in the same slot; {a, b, 0}: in different ones
    int forks = -1;                          // copies of another slot's snapshot (CacheStatus::forks); -1: not checked
    int taken = -1, thinned = -1;            // CacheStatus::snapshots_taken, snapshots_thinned; -1: not checked
    // request k's ids from the earlier requests' reference tokens (a conversation that goes on), before it runs
    std::function<void(size_t k, const std::vector<Got>& ref, std::vector<Req>& reqs)> build;
};

bool run_part(const nano::EngineOptions& base, int mtp, Part& part) {
    g_oracle = nullptr, g_record = nullptr;
    nano::EngineOptions o = base;
    o.prompt_chunk = part.chunk, o.snap_stride = part.stride, o.snapshots = part.snapshots, o.mtp = 0;
    if (part.keep != -2) o.slot_keep = part.keep;
    if (g_pool) part.slots.clear(), part.forks = part.taken = -1;
    if (part.ctx > 0) o.max_context = part.ctx;
    if (part.blocks > 0) o.end_block = part.blocks;
    const size_t N = part.reqs.size();
    std::vector<Got> ref(N), got(N), mref(N);   // mref: MTP without cache (the logprobs of the same rounds)
    std::vector<std::vector<int32_t>> dref(N), drafts(N);
    {
        nano::EngineOptions r = o;
        r.cache = r.kv_pool = false;
        auto e = nano::open_engine(r);
        if (!e) return std::printf("FAIL open (%s, cache off): %s\n", part.tag, e.error().message.c_str()), false;
        for (size_t k = 0; k < N; ++k) {
            if (part.build) part.build(k, ref, part.reqs);
            if (!ask(**e, part.reqs[k], ref[k])) return false;
        }
    }
    o.mtp = mtp;
    if (mtp > 0) {
        nano::EngineOptions r = o;
        r.cache = r.kv_pool = false;
        auto e = nano::open_engine(r);
        if (!e) return std::printf("FAIL open (%s, mtp, cache off): %s\n", part.tag, e.error().message.c_str()), false;
        for (size_t k = 0; k < N; ++k) {
            g_oracle = &ref[k].out, g_record = &dref[k];
            if (!ask(**e, part.reqs[k], mref[k])) return false;
            if (mref[k].out != ref[k].out) return std::printf("FAIL %s: %s: MTP without cache wrote other tokens\n", part.tag, part.reqs[k].name), false;
        }
        g_oracle = nullptr, g_record = nullptr;
    }
    auto e = nano::open_engine(o);
    if (!e) return std::printf("FAIL open (%s): %s\n", part.tag, e.error().message.c_str()), false;
    Engine& E = **e;
    std::vector<bool> paired(N, false);
    for (size_t k = 0; k < N; ++k) {
        const Req& q = part.reqs[k];
        if (q.with_prev > 0) continue;   // ran with the one before
        if (k + 1 < N && part.reqs[k + 1].with_prev > 0) {
            const Req& b = part.reqs[k + 1];
            bool early = false;
            g_oracle = nullptr, g_record = nullptr;
            if (!ask_pair(E, q, b, b.with_prev, got[k], got[k + 1], early)) return false;
            paired[k] = paired[k + 1] = true;
            check(early && got[k + 1].first_seq < got[k].done_seq,
                  std::format("{}: {} submitted after {} read {} rows, while it was still running: {}; started before it ended: {}", part.tag,
                              b.name, q.name, b.with_prev, early, got[k + 1].first_seq < got[k].done_seq));
            continue;
        }
        g_oracle = mtp > 0 ? &ref[k].out : nullptr;
        g_record = mtp > 0 ? &drafts[k] : nullptr;
        if (!ask(E, q, got[k])) return false;
        if (mtp > 0) check(drafts[k] == dref[k], std::format("{}: {}: the head's {} drafts equal those without cache", part.tag, q.name, drafts[k].size()));
    }
    g_oracle = nullptr, g_record = nullptr;
    for (size_t k = 0; k < N; ++k) {
        const Req& q = part.reqs[k];
        const Got& g = got[k];
        const int T = static_cast<int>(q.ids.size());
        // with MTP, against the rounds of MTP without cache (the same oracle drafts); a request at once with another
        // drafts with the head (other rounds): its tokens only
        if (mtp > 0 && paired[k])
            check(g.out == ref[k].out, std::format("{}: {} ({} ids, at once): the tokens of a fresh read", part.tag, q.name, T));
        else
            check(same_bits(g, mtp > 0 ? mref[k] : ref[k]),
                  std::format("{}: {} ({} ids{}): the tokens and logprob bits of a fresh read", part.tag, q.name, T, paired[k] ? ", at once" : ""));
        check(cached_ok(g.fin.cached_tokens, part.expect[k]) && g.first.cached == g.fin.cached_tokens && g.last.processed == T,
              std::format("{}: {}: {} tokens from the cache (expected {}: {}), slot {}", part.tag, q.name, g.fin.cached_tokens, part.expect[k],
                          part.why[k], g.fin.slot));
    }
    for (const auto& [a, b, same] : part.slots) {
        const int sa = got[static_cast<size_t>(a)].fin.slot, sb = got[static_cast<size_t>(b)].fin.slot;
        check((sa == sb) == (same != 0), std::format("{}: {} (slot {}) and {} (slot {}) in {} slot{}", part.tag, part.reqs[static_cast<size_t>(a)].name,
                                                     sa, part.reqs[static_cast<size_t>(b)].name, sb, same ? "the same" : "different", same ? "" : "s"));
    }
    const CacheStatus c = E.status().cache;
    if (part.forks >= 0) check(c.forks == part.forks, std::format("{}: {} copies of another slot's snapshot (expected {})", part.tag, c.forks, part.forks));
    if (part.taken >= 0)
        check(c.snapshots_taken == part.taken && c.snapshots_thinned == part.thinned,
              std::format("{}: {} snapshots taken (expected {}), {} replaced (expected {})", part.tag, c.snapshots_taken, part.taken,
                          c.snapshots_thinned, part.thinned));
    return true;
}

// The tail snapshot (engine.cpp kTailRest): a read keeps a snapshot 2 tokens before the prompt's end, taken inside its
// last chunk (Forward::run_snap). Every request here resumes from a snapshot (never from the slot's own position, whose
// written tokens were decode rows), so the cached reads have the bits of the cold ones also with the prompt-row
// options, which nano_cache_test --tail --trunk8 1 --prompt-a8 2 --prompt-moe4 1 ... turns on. The earlier slot choice
// (slot_keep 0, the base options').
// Engine 1: chunks of 64, 2 snapshots per slot, no stride:
//   R1  P (22 ids, one chunk)                       fresh; the tail snapshot at 20
//   R2  P again                                     22, an exact repeat (before: 20 and 2 rows read; before lever 68: 0)
//   S1  a 5-id prompt                               an empty slot, fresh
//   S2  the same again                              5 (an exact repeat)
//   X1  a 3-id prompt, X2 the same again            an empty slot, fresh; then 3 (an exact repeat from the tail at row 1)
//   C2  P + a reply the client spells otherwise + u2       (a client that drops the thinking: the history leaves the
//                                                   written tokens right after the prompt) R1's tail at 20
//   C3  C2 + another reply + u3                     C2's tail, |C2| - 2
//   C4  C3 + another reply + u4                     C3's tail (it replaced C2's; the slot's first, 20, stays)
//   C5  P + yet another reply + u2                  20: the slot's first snapshot survived C3 and C4's tails
//   P1  P less its last id (21 ids)                 R1's tail at 20 is this prompt's last row: a resume leaves 2 rows,
//                                                   so not from it; X1's tail at 1 (after <s>) in X's slot
// Engine 2: chunks of 8, stride 32, 3 snapshots per slot (the long read of lever 32):
//   L1 D + qa (stride points 32, 64, 96, 128; its tail takes 96's entry, lever 90), L2 D + qb (from 128, the fork point
//   150), L3 D + qc (from 150, a read of one chunk: its tail must not thin the fork point, the slot's newest entry),
//   L3b D + qd (from 150 again)
// Engine 3: chunks of 64, 1 snapshot per slot: R1, R2 (22: R1's tail is the slot's one entry), C2 (20), C3 (C2's tail:
//   with one entry the tail replaces it)
// Engine 4: chunks of 64, 3 snapshots per slot: R1, C2, C3 (each from the turn before's tail), C4 from C3's tail, its
//   own tail replacing C2's (the lowest tail but the slot's first snapshot, not C3's, where C4 started), C4e = C4 with
//   u4 edited: C3's tail
// Engine 5 (lever 90): chunks of 32 and stride 32 (the App's 8,192 and 8,192 in small), 3 snapshots per slot: a long
//   read whose stride points fill every entry, then next turns from a client that sends each reply back otherwise:
//   W1  D + qa (156 ids)            fresh: stride points 32, 64, 96, 128 (thinned to 32, 96, 128), then its tail at 154
//                                   takes 96's entry (not the guard 32, not the newest 128); before: no tail
//   W1 again                        an exact repeat from that tail, 156 (before: 128)
//   W2  W1 + reply' + u2            W1's tail, 154 (before: the stride point 128, and a fork point at 156)
//   W3, W4, W5                      each from the turn before's tail, which its own replaces (before: 156 each, every
//                                   turn since W1 read again until the fork point's 16 ids)
//   Wq  D + qb                      a new question about the document: the newest stride point 128, kept through it all
bool tail_section(const nano::EngineOptions& base, int mtp) {
    const std::vector<int32_t> s5 = {1, 36, 4242, 37, 3}, s3 = {1, 4444, 4545}, u2 = {5101, 5202, 5303, 5404, 5505}, u3 = {6101, 6202, 6303},
                               u4 = {7101, 7202, 7303, 7404};
    const std::vector<int32_t> r1 = {9001, 9002, 9003, 9004}, r2 = {9101, 9102, 9103}, r3 = {9201, 9202, 9203, 9204, 9205}, r5 = {9301, 9302};
    const std::vector<int32_t> c2 = cat({kP, r1, u2}), c3 = cat({c2, r2, u3}), c4 = cat({c3, r3, u4}), c5 = cat({kP, r5, u2});
    const std::vector<int32_t> c4e = cat({c3, r3, {7199, 7202, 7303, 7404}}), p1(kP.begin(), kP.end() - 1);
    const std::vector<int32_t> d = doc(-1, -1);
    const int n2 = static_cast<int>(c2.size()), n3 = static_cast<int>(c3.size());
    // engine 5: a long read, then turns whose client sends each reply back otherwise
    const std::vector<int32_t> w1 = cat({d, {5001, 5002, 5003, 5004, 5005, 5006}}), w2 = cat({w1, r1, u2}), w3 = cat({w2, r2, u3}),
                               w4 = cat({w3, r3, u4}), w5 = cat({w4, r5, u2}), wq = cat({d, {6001, 6002, 6003, 6004, 6005, 6006}});
    const int nw1 = static_cast<int>(w1.size()), nw2 = static_cast<int>(w2.size()), nw3 = static_cast<int>(w3.size()),
              nw4 = static_cast<int>(w4.size());
    Part parts[5] = {
        {.tag = "tail (chunk 64)",
         .reqs = {{"R1", kP, ""}, {"R2", kP, ""}, {"S1", s5, ""}, {"S2", s5, ""}, {"X1", s3, ""}, {"X2", s3, ""}, {"C2", c2, ""}, {"C3", c3, ""},
                  {"C4", c4, ""}, {"C5", c5, ""}, {"P1", p1, ""}},
         .expect = {0, 22, 0, 5, 0, 3, 20, n2 - 2, n3 - 2, 20, 1},
         .why = {"fresh", "an exact repeat", "fresh, another slot", "an exact repeat", "fresh, another slot", "an exact repeat",
                 "R1's tail snapshot", "C2's tail snapshot", "C3's tail snapshot", "the slot's first snapshot, kept through C3 and C4",
                 "X1's tail after <s>, not R1's at its last row"},
         .slots = {{0, 2, 0}, {4, 0, 0}, {4, 2, 0}, {0, 9, 1}, {10, 4, 1}},
         // a tail per read of R1, S1, X1, C2, C3, C4, C5, P1 (R2, S2, X2 are exact repeats: no read); C3's replaced C2's, C4's C3's
         .taken = 8, .thinned = 2},
        {.tag = "tail (chunk 8, stride 32)", .chunk = 8, .stride = 32, .snapshots = 3,
         .reqs = {{"L1", cat({d, {5001, 5002, 5003, 5004, 5005, 5006}}), ""}, {"L2", cat({d, {6001, 6002, 6003, 6004, 6005, 6006}}), ""},
                  {"L3", cat({d, {7001, 7002, 7003, 7004, 7005, 7006}}), ""}, {"L3b", cat({d, {8001, 8002, 8003, 8004, 8005, 8006}}), ""}},
         .expect = {0, 128, 150, 150},
         .why = {"fresh", "the stride snapshot at 128 (L1's tail took 96's entry)", "the fork point 150",
                 "the fork point 150, not thinned by L3's tail"}},
        {.tag = "tail (1 snapshot)", .snapshots = 1,
         .reqs = {{"R1", kP, ""}, {"R2", kP, ""}, {"C2", c2, ""}, {"C3", c3, ""}},
         .expect = {0, 22, 20, n2 - 2},
         .why = {"fresh", "an exact repeat (R1's tail and its 2 rows replayed)", "R1's tail snapshot", "C2's tail, in place of the slot's only one"}},
        {.tag = "tail (3 snapshots)", .snapshots = 3,
         .reqs = {{"R1", kP, ""}, {"C2", c2, ""}, {"C3", c3, ""}, {"C4", c4, ""}, {"C4e", c4e, ""}},
         .expect = {0, 20, n2 - 2, n3 - 2, n3 - 2},
         .why = {"fresh", "R1's tail", "C2's tail", "C3's tail", "C3's tail (C4's replaced C2's)"},
         .slots = {{0, 4, 1}},
         // a tail per read; C4's replaced C2's (C4e's took the entry of C4's, which lay past what C4e shares)
         .taken = 5, .thinned = 1},
        {.tag = "tail after a long read (chunk 32, stride 32, 3 snapshots)", .chunk = 32, .stride = 32, .snapshots = 3,
         .reqs = {{"W1", w1, ""}, {"W1 again", w1, ""}, {"W2", w2, ""}, {"W3", w3, ""}, {"W4", w4, ""}, {"W5", w5, ""}, {"Wq", wq, ""}},
         .expect = {0, nw1, nw1 - 2, nw2 - 2, nw3 - 2, nw4 - 2, 128},
         .why = {"fresh", "an exact repeat (W1's tail, which took a stride point's entry)", "W1's tail", "W2's tail", "W3's tail", "W4's tail",
                 "the newest stride point, which no tail replaced"},
         .slots = {{0, 2, 1}, {0, 5, 1}, {0, 6, 1}},
         // W1: 4 stride points (128 thinned 64) and its tail (thinned 96); W2-W5: a tail each in place of the one before;
         // Wq (W5's tail dropped: past what it shares): the fork point 150 into that entry, its tail in place of 128
         .taken = 11, .thinned = 7},
    };
    for (Part& part : parts)
        if (!run_part(base, mtp, part)) return false;
    return true;
}

// A system head as the server renders it (src/chat): <s>[SYSTEM_PROMPT], n ids, [/SYSTEM_PROMPT]; the conversation's
// first [INST] follows at n + 3.
std::vector<int32_t> sys_head(int seed, int n) {
    std::vector<int32_t> v = {1, 17};
    for (int k = 0; k < n; ++k) v.push_back(1000 + (seed * 7919 + k * 104729) % 60000);
    v.push_back(18);
    return v;
}

// [INST] n ids [/INST]
std::vector<int32_t> user_msg(int seed, int n) {
    std::vector<int32_t> v = {3};
    for (int k = 0; k < n; ++k) v.push_back(2000 + (seed * 15485863 + k * 7919) % 50000);
    v.push_back(4);
    return v;
}

// Lever 69 on the default slot choice (keep 4, copies on), 3 slots, chunks of 64; the engines with copies on blocks 0-3,
// so a copy takes the KV and indexer entries of an attention layer (block 3), not only the GDP states:
// Engine 1, 2 snapshots per slot, the system head H (301 ids: its end, the first [INST], inside a chunk at row 45):
//   N1  H + u1                  fresh: the system head end (301) and the tail (311) inside its last chunk (two at once)
//   N2  H + u2                  another conversation: an empty slot with a copy of N1's snapshot at 301 (before: 0)
//   N1  again                   an exact repeat in N1's slot (N1's tail at 311 and 2 rows replayed), 313
//   N3  H + u3                  the empty slot with a copy, 301
//   N4  H + u4                  no slot left: the least recently used (N2's), from its own system head end, 301
//   P1  H' + a 200-id message   another system head, fresh, 64 tokens written
//   P2  H' + u6                 submitted once P1 has read 320 rows (its system head end taken): a copy of the running
//                               P1's snapshot, 301
// Engine 2, 2 snapshots: Q1 / Q2 behind a system head of 320 ids (its end where a chunk starts): fresh, then a copy at
//   320; then a prompt of 3 chunks (the document D + qa, 156 ids, nothing to the system head):
//   M1 fresh (the last chunk's start 128 and the tail 154); M1 again 156 (an exact repeat; before: 154, before that
//   128); M2 = M1 + a reply the client spells otherwise + u, 154; M3 = D edited at 140 + qa, 128 (no free slot: a copy
//   into the least recently used)
// Engine 3, 3 snapshots, stride 64: M1 (64, 128 and the tail 154), M1 again 156, M3 128 and M4 = D edited at 100 + qa,
//   64 (copies into the empty slots); then S1 = H + a 100-id message (403 ids) in the least recently used slot: stride
//   points below the system head end, which the spread thinning would drop at 320 if it were not the guard (it is not
//   the slot's lowest entry), and S2 = H + u: a copy of S1's system head end, 301
// Engine 4, 2 snapshots, stride 64: M1 (64, 128: the tail replaces neither the guard nor the newest entry), M1 again 128
// Engine 5, 2 snapshots, a system head end above a copied tail:
//   G1  the first 251 ids of H and another (so G2 is not its next turn): fresh, the last chunk's start 192 and the tail 250
//   G2  H + u                      a copy of G1's tail at 250 into an empty slot; the system head end (301) and the tail
//                                  (311) inside its one chunk, where the planned system head end is the guard: the tail
//                                  replaces the copied tail (the copy carries its kind) - before: no tail
//   G2 again                       an exact repeat from G2's tail, 313
//   G3  G2 + 200 more ids          from G2's tail, reading 202 (> a chunk): that tail becomes a point, which G3's own tail
//                                  does not replace
//   G3e G3 edited at 413 (the same last 64 ids): from 311, G3's start
//   G2s G2 less its last id        not from G2's tail at its last row: a copy of the system head end, 301
//   G2  salted                     no copy of another salt's snapshot: 0
// Engine 6, 2 snapshots: pieces of one row (GitHub issue 8 review): N1 = H + u; R65 = H + a 63-id message (366 ids: the
//   rest after 301 is a chunk and one row, read as 63 + 2, every row in the prompt form) from a copy; R66 (64 + 2) from
//   a copy; R65b (another 63-id message) in N1's slot from its own system head end
// Engine 7, 2 snapshots, blocks 0-1, the earlier slot choice: a prompt one row longer than 2 chunks (129 ids: read as
//   64 + 63 + 2, its tail at the last piece's start) again: 129, an exact repeat (before: 127, before that 0); 130 ids again: 130; then
//   Q1 = P (its tail at 20), Q2 = P + 63 ids (from 20, a rest of 65 read as 63 + 2: the tail where the last piece
//   starts, kept as a tail), Q3 = Q2 + 7 ids (from Q2's tail; its own tail replaces it), Q4 = Q3 + 7 ids (Q3's tail)
bool sys_section(const nano::EngineOptions& base, int mtp) {
    const std::vector<int32_t> h = sys_head(1, 298), h2 = sys_head(2, 298), h3 = sys_head(3, 317);
    const std::vector<int32_t> d = doc(-1, -1), qa = {5001, 5002, 5003, 5004, 5005, 5006};
    const std::vector<int32_t> m1 = cat({d, qa}), m2 = cat({m1, {9001, 9002, 9003, 9004}, user_msg(30, 3)}), m3 = cat({doc(140, -1), qa}),
                               m4 = cat({doc(100, -1), qa});
    Req p1{"P1", cat({h2, user_msg(15, 200)}), ""}, p2{"P2", cat({h2, user_msg(16, 10)}), ""};
    p1.max_tokens = 64, p2.with_prev = 320;
    const std::vector<int32_t> g1 = cat({std::vector<int32_t>(h.begin(), h.begin() + 251), {7777}}), g2 = cat({h, user_msg(62, 10)}),
                               g2s(g2.begin(), g2.end() - 1);
    std::vector<int32_t> more(200), g3, g3e;
    for (int k = 0; k < 200; ++k) more[static_cast<size_t>(k)] = 3000 + (k * 104729) % 50000;
    g3 = cat({g2, more}), g3e = g3;
    g3e[413] += 1;
    std::vector<int32_t> a129 = {1}, b130 = {1}, q2 = kP;
    for (int k = 1; k < 129; ++k) a129.push_back(1000 + (k * 7919) % 50000);
    for (int k = 1; k < 130; ++k) b130.push_back(3000 + (k * 104729) % 50000);
    for (int k = 0; k < 63; ++k) q2.push_back(5000 + (k * 7919) % 40000);
    const std::vector<int32_t> q3 = cat({q2, {9401, 9402, 9403, 9404, 9405, 9406, 9407}}), q4 = cat({q3, {9501, 9502, 9503, 9504, 9505, 9506, 9507}});
    const int nq2 = static_cast<int>(q2.size()), nq3 = static_cast<int>(q3.size());
    Part parts[7] = {
        {.tag = "system head", .keep = -1, .ctx = 1024, .blocks = 4,
         .reqs = {{"N1", cat({h, user_msg(11, 10)}), ""}, {"N2", cat({h, user_msg(12, 10)}), ""}, {"N1 again", cat({h, user_msg(11, 10)}), ""},
                  {"N3", cat({h, user_msg(13, 10)}), ""}, {"N4", cat({h, user_msg(14, 10)}), ""}, p1, p2},
         .expect = {0, 301, 313, 301, 301, 0, 301},
         .why = {"fresh", "a copy of N1's system head end", "an exact repeat in N1's slot", "a copy of the system head end",
                 "the least recently used slot's own system head end", "fresh, another system head", "a copy of the running P1's system head end"},
         .slots = {{0, 1, 0}, {0, 2, 1}, {3, 0, 0}, {3, 1, 0}, {4, 1, 1}, {5, 6, 0}},
         .forks = 3},
        {.tag = "system head at a chunk start, prompt of 3 chunks", .keep = -1, .ctx = 1024, .blocks = 4,
         .reqs = {{"Q1", cat({h3, user_msg(21, 10)}), ""}, {"Q2", cat({h3, user_msg(22, 10)}), ""}, {"M1", m1, ""}, {"M1 again", m1, ""},
                  {"M2", m2, ""}, {"M3", m3, ""}},
         .expect = {0, 320, 0, 156, 154, 128},
         .why = {"fresh", "a copy of Q1's system head end", "fresh", "an exact repeat (M1's tail in its last chunk)", "M1's tail",
                 "M1's last chunk start, copied into the least recently used slot"},
         .slots = {{0, 1, 0}, {2, 3, 1}, {2, 4, 1}, {5, 2, 0}},
         .forks = 2},
        {.tag = "prompt of 3 chunks, stride 64, 3 snapshots", .stride = 64, .snapshots = 3, .keep = -1, .ctx = 1024, .blocks = 4,
         .reqs = {{"M1", m1, ""}, {"M1 again", m1, ""}, {"M3", m3, ""}, {"M4", m4, ""}, {"S1", cat({h, user_msg(51, 100)}), ""},
                  {"S2", cat({h, user_msg(52, 10)}), ""}},
         .expect = {0, 156, 128, 64, 0, 301},
         .why = {"fresh", "an exact repeat (M1's tail)", "the stride snapshot at 128, copied", "the stride snapshot at 64, copied",
                 "fresh, the least recently used slot",
                 "a copy of S1's system head end, kept above stride points"},
         .slots = {{0, 1, 1}, {2, 0, 0}, {3, 0, 0}, {3, 2, 0}, {4, 0, 1}, {5, 2, 1}},
         .forks = 3},
        {.tag = "prompt of 3 chunks, stride 64, 2 snapshots", .stride = 64, .keep = -1,
         .reqs = {{"M1", m1, ""}, {"M1 again", m1, ""}},
         .expect = {0, 128},
         .why = {"fresh", "the stride snapshot at 128 (both entries are stride points, the guard and the newest, which a tail never replaces: no exact repeat)"},
         .forks = 0},
        {.tag = "system head above a copied tail", .keep = -1, .ctx = 1024, .blocks = 4,
         .reqs = {{"G1", g1, ""}, {"G2", g2, ""}, {"G2 again", g2, ""}, {"G3", g3, ""}, {"G3e", g3e, ""}, {"G2s", g2s, ""}, {"G2 salted", g2, "other"}},
         .expect = {0, 250, 313, 311, 311, 301, 0},
         .why = {"fresh", "a copy of G1's tail", "an exact repeat (G2's tail replaced the copied tail below the system head end)", "G2's tail",
                 "G3's start, G2's tail made a point", "a copy of the system head end (G2's tail is G2s's last row)", "another salt: no copy"},
         .slots = {{0, 1, 0}, {1, 2, 1}, {1, 3, 1}, {1, 4, 1}, {5, 1, 0}, {5, 0, 0}, {6, 0, 1}},
         .forks = 2},
        {.tag = "pieces of one row", .keep = -1, .ctx = 1024, .blocks = 4,
         .reqs = {{"N1", cat({h, user_msg(11, 10)}), ""}, {"R65", cat({h, user_msg(40, 63)}), ""}, {"R66", cat({h, user_msg(41, 64)}), ""},
                  {"R65b", cat({h, user_msg(42, 63)}), ""}},
         .expect = {0, 301, 301, 301},
         .why = {"fresh", "a copy of the system head end; the rest read as 63 + 2", "a copy; the rest 64 + 2",
                 "N1's slot, its own system head end; the rest 63 + 2"},
         .slots = {{0, 1, 0}, {0, 2, 0}, {1, 2, 0}, {0, 3, 1}},
         .forks = 2},
        {.tag = "a prompt one row past 2 chunks",
         .reqs = {{"A129", a129, ""}, {"A129 again", a129, ""}, {"B130", b130, ""}, {"B130 again", b130, ""}, {"Q1", kP, ""}, {"Q2", q2, ""},
                  {"Q3", q3, ""}, {"Q4", q4, ""}},
         .expect = {0, 129, 0, 130, 0, 20, nq2 - 2, nq3 - 2},
         .why = {"fresh, read as 64 + 63 + 2", "an exact repeat (A129's tail where its last piece starts)", "fresh",
                 "an exact repeat (B130's tail where its last piece starts)", "fresh",
                 "Q1's tail; the rest read as 63 + 2", "Q2's tail, kept where its last piece starts", "Q3's tail, which replaced Q2's"},
         .slots = {{0, 1, 1}, {2, 3, 1}, {4, 7, 1}, {4, 0, 0}, {4, 2, 0}}},
    };
    for (Part& part : parts)
        if (!run_part(base, mtp, part)) return false;
    return true;
}

// Where a read starts (review of lever 68), chunks of 64, the earlier slot choice: a conversation that goes on from the
// slot's own state (its written tokens are decode rows: not with the prompt-row options) keeps a snapshot there.
// 2 snapshots per slot:
//   V1  P                         fresh, its tail at 20
//   V2  P + V1's reply + u6       from the slot's own state, 31; a snapshot there (the tail finds no entry)
//   V3  V2 + V2's reply + u7      from the slot's own state; its read start replaces V2's
//   V3e V3 with u7 edited         V3's read start (before: the slot's first snapshot, 20)
// 3 snapshots per slot: V1, V2 (31 and the tail), V2 again (an exact repeat from the tail), V2e = V2 with u6 edited (31), V2n = V2e and all
// of its reply (the slot's tokens and one more: a read of one row, in the prompt form)
// Lever 90, chunks of 32, stride 32, 3 snapshots per slot: W1 = D + qa (stride points 32, 96, 128 and its tail at 154,
// in 96's entry), Y2 = W1 + its reply + u6 (the slot's own state, 165: that read start takes the tail's entry, the
// spread rule's choice, and Y2's tail takes 128's), Y3 = Y2 + a reply the client spells otherwise + u7 (Y2's tail;
// before: no tail, 165), Y2e = Y2 with u6 edited (165, Y2's read start)
bool live_section(const nano::EngineOptions& base, int mtp) {
    const std::vector<int32_t> u6 = {5601, 5602, 5603, 5604, 5605, 5606}, u7 = {5701, 5702, 5703, 5704, 5705, 5706};
    std::vector<int32_t> u6e = u6, u7e = u7;
    u6e[0] = 5699, u7e[0] = 5799;
    const int v2 = static_cast<int>(kP.size()) + 10 - 1, v2n = static_cast<int>(kP.size() + 10 + u6.size());
    const int v3 = v2n + 10 - 1;
    const std::vector<int32_t> w1 = cat({doc(-1, -1), {5001, 5002, 5003, 5004, 5005, 5006}}), r1 = {9001, 9002, 9003, 9004};
    const int y2 = static_cast<int>(w1.size()) + 10 - 1, ny2 = static_cast<int>(w1.size() + 10 + u6.size());
    Part parts[3] = {
        {.tag = "read start (2 snapshots)",
         .reqs = {{"V1", kP, ""}, {"V2", {}, ""}, {"V3", {}, ""}, {"V3e", {}, ""}},
         .expect = {0, v2, v3, v3},
         .why = {"fresh", "the slot's own state", "the slot's own state", "V3's read start, kept"},
         .slots = {{0, 1, 1}, {0, 2, 1}, {0, 3, 1}},
         .build =
             [=](size_t k, const std::vector<Got>& ref, std::vector<Req>& reqs) {
                 if (k == 1) reqs[1].ids = cat({kP, ref[0].out, u6});
                 if (k == 2) reqs[2].ids = cat({reqs[1].ids, ref[1].out, u7});
                 if (k == 3) reqs[3].ids = cat({reqs[1].ids, ref[1].out, u7e});
             }},
        {.tag = "read start (3 snapshots)", .snapshots = 3,
         .reqs = {{"V1", kP, ""}, {"V2", {}, ""}, {"V2 again", {}, ""}, {"V2e", {}, ""}, {"V2n", {}, ""}},
         .expect = {0, v2, v2n, v2, v2n + 10 - 1},
         .why = {"fresh", "the slot's own state", "an exact repeat (V2's tail)", "V2's read start, kept", "the slot's own state, one row left"},
         .slots = {{3, 4, 1}},
         .build =
             [=](size_t k, const std::vector<Got>& ref, std::vector<Req>& reqs) {
                 if (k == 1) reqs[1].ids = cat({kP, ref[0].out, u6});
                 if (k == 2) reqs[2].ids = reqs[1].ids;
                 if (k == 3) reqs[3].ids = cat({kP, ref[0].out, u6e});
                 if (k == 4) reqs[4].ids = cat({reqs[3].ids, ref[3].out});
             }},
        {.tag = "a long read, then the slot's own state (chunk 32, stride 32, 3 snapshots)", .chunk = 32, .stride = 32, .snapshots = 3,
         .reqs = {{"W1", w1, ""}, {"Y2", {}, ""}, {"Y3", {}, ""}, {"Y2e", {}, ""}},
         .expect = {0, y2, ny2 - 2, y2},
         .why = {"fresh", "the slot's own state", "Y2's tail (it took a stride point's entry)", "Y2's read start, kept"},
         .slots = {{0, 1, 1}, {0, 2, 1}, {0, 3, 1}},
         .build =
             [=](size_t k, const std::vector<Got>& ref, std::vector<Req>& reqs) {
                 if (k == 1) reqs[1].ids = cat({w1, ref[0].out, u6});
                 if (k == 2) reqs[2].ids = cat({reqs[1].ids, r1, u7});
                 if (k == 3) reqs[3].ids = cat({w1, ref[0].out, u6e});
             }},
    };
    for (Part& part : parts)
        if (!run_part(base, mtp, part)) return false;
    return true;
}

// Exact repeats (engine.cpp, README "Exact repeats"): a request whose prompt is exactly the tokens a slot's last read
// ended with takes its first token from the head over the row that read kept, the slot back at the read's end (the
// tail and its 2 rows replayed on the GDP states, or still there). Three engines alike but for that run the same
// requests in order: the option on, off (EngineOptions::repeat 0: the tail read again, its 2 rows) and the cache off.
// Every reply must have the tokens and logprob bits of the other two (with --mtp also the head's own drafts: no
// oracle), and the repeats must report the whole prompt from the cache with the option on (the shortcut taken), the
// other requests what the engine without it reports. Per engine (chunks of 8: P read as 8 + 8 + 6; chunks of 64: one):
//   P1   P, greedy, 10 tokens                fresh, its tail at 20 and its end kept
//   P2   P again, greedy                     22: the tail and the 2 rows replayed (off: 20)
//   P3   P sampled (T 0.8, seed 7)           22 (the reply moved the slot on again)
//   P3d  P sampled, no logprobs              22, the sampler's candidates from the GPU (tokens only)
//   P4   P sampled, repetition 1.3           22 (the penalties see the same history)
//   P5   P, greedy, 1 token                  22; the slot stays at the end (its token is not fed)
//   P6   P sampled, 1 token                  22 from the slot's own state (no restore)
//   P7   P greedy, 10 tokens                 22 from there
//   O1   another prompt (another slot), then P8 = P again: 22 (other slots' work leaves the end)
//   Q1   P less its last id                  no shortcut (the end is past it)
//   Q2   P with its last id changed          no shortcut
//   P9   (chunks of 8 only) P again in Q2's slot: no shortcut (Q2's end, as long as P)
//   Q3   P salted                            no shortcut (another salt: 0)
//   V1   a picture in the prompt's last rows (2 x 2 [IMG], rows on the device; the 2 rows replayed are its last [IMG]
//        and [IMG_END]), V2 again: the whole prompt
// Then 0 snapshots per slot (the slot's own state only): Z1 P 1 token, Z2 P again 1 token (on: 22; off: 0), Z3 P
// again 10 tokens (on: 22), Z4 P again (0: the slot moved on, no tail to come back from).
struct RReq {
    const char* name;
    std::vector<int32_t> ids;
    int max_tokens = 10;
    float temperature = 0.0f;
    float repetition = 1.0f;
    int top_logprobs = 0;
    std::string salt;
    bool picture = false;   // a 2 x 2 picture at ids 5, 6, 8, 9 (picture_ids)
    bool repeat = false;    // the shortcut expected (the whole prompt cached with the option on)
};

// <s> [INST] 3 ids, then 2 rows of 2 [IMG], each row closed by [IMG_BREAK], the last by [IMG_END] (src/chat/media.h)
std::vector<int32_t> picture_ids() {
    using namespace text::tekken;
    return {1, 3, 1201, 1302, 1403, kImg, kImg, kImgBreak, kImg, kImg, kImgEnd};
}

bool repeat_part(const nano::EngineOptions& base, int mtp, int chunk, int snapshots, int keep, const std::vector<RReq>& reqs, const char* tag) {
    // the picture's rows: 4 x 3,072 BF16 values on the device (small, as embeddings are)
    uint16_t* rows = nullptr;
    {
        std::vector<uint16_t> h(4 * static_cast<size_t>(nano::kDim));
        for (size_t i = 0; i < h.size(); ++i) {
            const float v = 0.05f * std::sin(0.37f * static_cast<float>(i) + 1.0f);
            uint32_t b;
            std::memcpy(&b, &v, 4);
            h[i] = static_cast<uint16_t>(b >> 16);
        }
        if (cudaMalloc(&rows, h.size() * 2) != cudaSuccess || cudaMemcpy(rows, h.data(), h.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess)
            return std::printf("FAIL %s: picture rows on the device\n", tag), false;
    }
    struct Free {
        uint16_t* p;
        ~Free() { cudaFree(p); }
    } free_rows{rows};
    const size_t N = reqs.size();
    std::vector<Got> got[3];
    std::vector<std::vector<int32_t>> drafts[3];
    for (int v = 0; v < 3; ++v) {   // 0: the option on, 1: off, 2: the cache off
        nano::EngineOptions o = base;
        o.prompt_chunk = chunk, o.snapshots = snapshots, o.snap_stride = 0, o.mtp = mtp, o.slot_keep = g_pool ? -1 : keep;
        o.repeat = v == 0 ? 1 : 0;
        o.cache = v != 2, o.kv_pool = g_pool && v != 2;
        auto e = nano::open_engine(o);
        if (!e) return std::printf("FAIL open (%s, %s): %s\n", tag, v == 0 ? "on" : v == 1 ? "off" : "cache off", e.error().message.c_str()), false;
        got[v].resize(N);
        drafts[v].resize(N);
        for (size_t k = 0; k < N; ++k) {
            const RReq& q = reqs[k];
            RequestSpec r;
            r.ids = q.ids;
            r.sampling.temperature = q.temperature;
            r.sampling.top_p = 0.95f, r.sampling.top_k = 40, r.sampling.seed = 7;
            r.sampling.pen.repetition = q.repetition;
            r.max_tokens = q.max_tokens;
            r.cache_salt = q.salt;
            r.top_logprobs = q.top_logprobs;
            MediaRows m;
            if (q.picture) {
                m.cell = 5, m.gh = 2, m.gw = 2, m.key = 0x5eed0123456789abull, m.rows = rows;
                r.media = std::span<const MediaRows>(&m, 1);
            }
            g_oracle = nullptr, g_record = mtp > 0 ? &drafts[v][k] : nullptr;
            TestSink sink;
            auto id = (*e)->submit(r, &sink);
            if (!id) return std::printf("FAIL submit %s: %s\n", q.name, id.error().message.c_str()), false;
            if (!collect({q.name, {}, ""}, sink, got[v][k])) return false;
        }
        g_record = nullptr;
    }
    for (size_t k = 0; k < N; ++k) {
        const RReq& q = reqs[k];
        const Got &on = got[0][k], &off = got[1][k], &cold = got[2][k];
        const int T = static_cast<int>(q.ids.size());
        if (q.top_logprobs >= 0)
            check(same_bits(on, off) && same_bits(on, cold),
                  std::format("{}: {} ({} ids, {} tokens{}): the tokens and logprob bits of the option off and of a fresh read", tag, q.name, T,
                              on.out.size(), q.temperature > 0 ? ", sampled" : ""));
        else
            check(on.out == off.out && on.out == cold.out,
                  std::format("{}: {} ({} ids, {} tokens, sampled on the GPU's candidates): the tokens of the option off and of a fresh read", tag,
                              q.name, T, on.out.size()));
        if (mtp > 0)
            check(drafts[0][k] == drafts[1][k] && drafts[0][k] == drafts[2][k],
                  std::format("{}: {}: the head's {} drafts equal those of the option off ({}) and of a fresh read ({})", tag, q.name,
                              drafts[0][k].size(), drafts[1][k].size(), drafts[2][k].size()));
        const int want = q.repeat ? T : off.fin.cached_tokens;
        // (with the shared pool P9 finds P's conversation, whole, beside Q2's)
        check((q.salt.empty() ? cached_ok(on.fin.cached_tokens, want) : on.fin.cached_tokens == want) && on.first.cached == on.fin.cached_tokens && on.last.processed == T && on.last.total == T,
              std::format("{}: {}: {} tokens from the cache with the option (expected {}: {}), {} without, progress {} .. {} of {}", tag, q.name,
                          on.fin.cached_tokens, want, q.repeat ? "the shortcut, the whole prompt" : "as without the option", off.fin.cached_tokens,
                          on.first.cached, on.last.processed, on.last.total));
        if (q.repeat)
            check(off.fin.cached_tokens < T,
                  std::format("{}: {}: without the option the tail is read again ({} cached)", tag, q.name, off.fin.cached_tokens));
    }
    return true;
}

bool repeat_section(const nano::EngineOptions& base, int mtp) {
    std::vector<int32_t> q1(kP.begin(), kP.end() - 1), q2 = kP;
    q2.back() = 5;
    const std::vector<int32_t> other = {1, 36, 9999, 8888, 7777, 6666, 5555, 4444, 3333, 37, 3, 2222};
    std::vector<RReq> reqs = {
        {.name = "P1", .ids = kP},
        {.name = "P2", .ids = kP, .repeat = true},
        {.name = "P3", .ids = kP, .temperature = 0.8f, .repeat = true},
        {.name = "P3d", .ids = kP, .temperature = 0.8f, .top_logprobs = -1, .repeat = true},
        {.name = "P4", .ids = kP, .temperature = 0.8f, .repetition = 1.3f, .repeat = true},
        {.name = "P5", .ids = kP, .max_tokens = 1, .repeat = true},
        {.name = "P6", .ids = kP, .max_tokens = 1, .temperature = 0.8f, .repeat = true},
        {.name = "P7", .ids = kP, .repeat = true},
        {.name = "O1", .ids = other},
        {.name = "P8", .ids = kP, .repeat = true},
        {.name = "Q1", .ids = q1},
        {.name = "Q2", .ids = q2},
        {.name = "Q3", .ids = kP, .salt = "other"},
        {.name = "V1", .ids = picture_ids(), .picture = true},
        {.name = "V2", .ids = picture_ids(), .picture = true, .repeat = true},
    };
    // the earlier slot choice puts Q1 and Q2 in P's slot: P9 = P again finds Q2's end there (as long as P, one id other)
    std::vector<RReq> reqs8 = reqs;
    reqs8.insert(reqs8.begin() + 12, RReq{.name = "P9", .ids = kP});
    const std::vector<RReq> zero = {
        {.name = "Z1", .ids = kP, .max_tokens = 1},
        {.name = "Z2", .ids = kP, .max_tokens = 1, .temperature = 0.8f, .repeat = true},
        {.name = "Z3", .ids = kP, .repeat = true},
        {.name = "Z4", .ids = kP},
    };
    return repeat_part(base, mtp, 8, 2, 0, reqs8, "repeat (chunk 8)") &&
           repeat_part(base, mtp, 64, 2, -1, reqs, "repeat (chunk 64, default slot choice)") &&
           repeat_part(base, mtp, 64, 0, -1, zero, "repeat (0 snapshots)");
}

// Lever 54, the read order (engine.cpp next_read / follow, README "Read order"): requests submitted together, on engines
// with chunks of 8, stride 32 (fork_min 16), 4 snapshots, 4 slots and the default slot choice; each group under a salt
// of its own. Every request's tokens and logprob bits are those of a fresh read alone (the cache off), and:
//   shortest  A (100 ids), B (10), C (40)          B, then C, each read without another's chunk between its own (the
//                                                  earlier round robin puts A's and C's chunks between B's two)
//   leader    X = D + qa, Y = D + qb                the later one waits for the earlier one's read to reach 150, where
//                                                  they part, and starts from a copy of the snapshot there: 150 cached
//                                                  (round robin: both read all of D)
//   same      P three times (22 ids)               the first read's tail at 20 serves the others: 20 cached each
//   urgent    L = D + qa, M (100 ids), F = D's first 40 + 10 ids   F waits for L to reach 40 and L reads first with F's
//                                                  rank: F's first token before M's first chunk
std::mutex g_order_mu;
std::vector<std::pair<int, int>> g_order_log;   // (request, processed) of every progress call; processed -1: first token

class OrderSink final : public Sink {
public:
    explicit OrderSink(int tag) : tag_(tag) {}
    void progress(const Progress& p) override {
        std::lock_guard lock(g_order_mu);
        g_order_log.push_back({tag_, p.processed});
        if (calls_++ == 0) first = p;
    }
    void tokens(std::span<const int32_t> ids, std::span<const TokenInfo> inf) override {
        std::lock_guard lock(g_order_mu);
        if (out.empty()) g_order_log.push_back({tag_, -1});
        out.insert(out.end(), ids.begin(), ids.end());
        info.insert(info.end(), inf.begin(), inf.end());
    }
    void done(Finish f) override {
        std::lock_guard lock(mu_);
        fin = f, finished = true;
        cv_.notify_all();
    }
    bool wait(int seconds) {
        std::unique_lock lock(mu_);
        return cv_.wait_for(lock, std::chrono::seconds(seconds), [&] { return finished; });
    }
    std::vector<int32_t> out;
    std::vector<TokenInfo> info;
    Progress first;
    Finish fin;
    bool finished = false;

private:
    int tag_, calls_ = 0;
    std::mutex mu_;
    std::condition_variable cv_;
};

bool order_section(const nano::EngineOptions& base, int mtp) {
    g_oracle = nullptr, g_record = nullptr;
    nano::EngineOptions o = base;
    o.prompt_chunk = 8, o.snap_stride = 32, o.snapshots = 4, o.slots = 4, o.slot_keep = -1, o.mtp = 0;
    std::vector<int32_t> a100 = {1}, m100 = {1}, b10 = {1, 36, 8101, 8202, 8303, 8404, 8505, 37, 3, 8606}, c40 = {1};
    for (int k = 1; k < 100; ++k) a100.push_back(2000 + (k * 7919) % 50000), m100.push_back(3000 + (k * 104729) % 50000);
    for (int k = 1; k < 40; ++k) c40.push_back(4000 + (k * 6151) % 50000);
    const std::vector<int32_t> d = doc(-1, -1), x = cat({d, {5001, 5002, 5003, 5004, 5005, 5006}}), y = cat({d, {5101, 5102, 5103, 5104, 5105, 5106}});
    const std::vector<int32_t> f = cat({std::vector<int32_t>(d.begin(), d.begin() + 40), {6001, 6002, 6003, 6004, 6005, 6006, 6007, 6008, 6009, 6010}});
    struct G {
        const char* tag;
        std::vector<Req> reqs;
    };
    const std::vector<G> groups = {{"shortest", {{"A", a100, "g1"}, {"B", b10, "g1"}, {"C", c40, "g1"}}},
                                   {"leader", {{"X", x, "g2"}, {"Y", y, "g2"}}},
                                   {"same", {{"P1", kP, "g3"}, {"P2", kP, "g3"}, {"P3", kP, "g3"}}},
                                   {"urgent", {{"L", x, "g4"}, {"M", m100, "g4"}, {"F", f, "g4"}}}};
    std::vector<std::vector<Got>> ref(groups.size());
    {   // references: the cache off, one request at a time
        nano::EngineOptions r = o;
        r.cache = r.kv_pool = false;
        auto e = nano::open_engine(r);
        if (!e) return std::printf("FAIL open (read order, cache off): %s\n", e.error().message.c_str()), false;
        for (size_t g = 0; g < groups.size(); ++g)
            for (const Req& q : groups[g].reqs) {
                Got got;
                if (!ask(**e, q, got)) return false;
                ref[g].push_back(std::move(got));
            }
    }
    o.mtp = mtp;
    for (const int order : {1, 0}) {
        nano::EngineOptions r = o;
        r.read_order = order;
        auto e = nano::open_engine(r);
        if (!e) return std::printf("FAIL open (read order %d): %s\n", order, e.error().message.c_str()), false;
        const char* how = order ? "shortest first" : "round robin";
        for (size_t g = 0; g < groups.size(); ++g) {
            const G& grp = groups[g];
            if (order == 0 && g >= 2) break;   // round robin: only the groups that show the difference
            const int64_t forks0 = (*e)->status().cache.forks;
            {
                std::lock_guard lock(g_order_mu);
                g_order_log.clear();
            }
            std::vector<std::unique_ptr<OrderSink>> sinks;
            for (size_t k = 0; k < grp.reqs.size(); ++k) sinks.push_back(std::make_unique<OrderSink>(static_cast<int>(k)));
            for (size_t k = 0; k < grp.reqs.size(); ++k) {
                RequestSpec rs;
                rs.ids = grp.reqs[k].ids;
                rs.sampling.temperature = 0.0f;
                rs.max_tokens = grp.reqs[k].max_tokens;
                rs.cache_salt = grp.reqs[k].salt;
                rs.top_logprobs = 0;
                if (auto id = (*e)->submit(rs, sinks[k].get()); !id) return std::printf("FAIL submit %s: %s\n", grp.reqs[k].name, id.error().message.c_str()), false;
            }
            for (size_t k = 0; k < grp.reqs.size(); ++k)
                if (!sinks[k]->wait(60) || sinks[k]->fin.reason == FinishReason::error)
                    return std::printf("FAIL %s: %s did not finish\n", grp.tag, grp.reqs[k].name), false;
            std::vector<std::pair<int, int>> log;
            {
                std::lock_guard lock(g_order_mu);
                log = g_order_log;
            }
            std::vector<int> cached;
            for (size_t k = 0; k < grp.reqs.size(); ++k) {
                Got got;
                got.out = sinks[k]->out, got.info = sinks[k]->info, got.fin = sinks[k]->fin;
                cached.push_back(got.fin.cached_tokens);
                if (mtp > 0)   // drafts by the head beside other requests: the tokens (the logprobs of other rounds)
                    check(got.out == ref[g][k].out, std::format("read order ({}), {}: {}: the tokens of a fresh read", how, grp.tag, grp.reqs[k].name));
                else
                    check(same_bits(got, ref[g][k]),
                          std::format("read order ({}), {}: {}: the tokens and logprob bits of a fresh read", how, grp.tag, grp.reqs[k].name));
            }
            // where in the log request k's reads and first token are
            auto first_at = [&](int k, bool token) {
                for (size_t t = 0; t < log.size(); ++t)
                    if (log[t].first == k && (log[t].second < 0) == token) return static_cast<int>(t);
                return -1;
            };
            auto contiguous = [&](int k) {   // no other request's chunk between its first and last read
                int lo = -1, hi = -1;
                for (size_t t = 0; t < log.size(); ++t)
                    if (log[t].first == k && log[t].second >= 0) hi = static_cast<int>(t), lo = lo < 0 ? hi : lo;
                for (int t = lo; t >= 0 && t <= hi; ++t)
                    if (log[static_cast<size_t>(t)].first != k && log[static_cast<size_t>(t)].second >= 0) return false;
                return lo >= 0;
            };
            const int64_t forks = (*e)->status().cache.forks - forks0;
            if (g == 0 && order == 1) {
                check(contiguous(1) && contiguous(2) && first_at(1, true) < first_at(2, true) && first_at(2, true) < first_at(0, true),
                      std::format("read order (shortest first), shortest: B and C each read without another's chunk between ({}, {}); first tokens "
                                  "B, C, A (log positions {}, {}, {})",
                                  contiguous(1), contiguous(2), first_at(1, true), first_at(2, true), first_at(0, true)));
            } else if (g == 0) {
                check(!contiguous(1), std::format("read order (round robin), shortest: another chunk between B's two ({})", !contiguous(1)));
            } else if (g == 1 && order == 1) {
                check(std::min(cached[0], cached[1]) == 0 && std::max(cached[0], cached[1]) == 150 && forks == 1,
                      std::format("read order (shortest first), leader: cached {} and {} (expected 0 and 150: the second from a copy at 150), {} "
                                  "copies (expected 1)",
                                  cached[0], cached[1], forks));
            } else if (g == 1) {
                check(cached[0] == 0 && cached[1] == 0, std::format("read order (round robin), leader: cached {} and {} (both read D)", cached[0], cached[1]));
            } else if (g == 2) {
                std::sort(cached.begin(), cached.end());
                check(cached == std::vector<int>{0, 20, 20} && forks == 2,
                      std::format("read order (shortest first), same: cached {} {} {} (expected 0 20 20: the first read's tail), {} copies (expected 2)",
                                  cached[0], cached[1], cached[2], forks));
            } else if (g == 3) {
                check(cached[2] == 40 && first_at(2, true) >= 0 && first_at(2, true) < first_at(1, false),
                      std::format("read order (shortest first), urgent: F cached {} (expected 40), its first token (log position {}) before M's "
                                  "first chunk ({})",
                                  cached[2], first_at(2, true), first_at(1, false)));
            }
        }
    }
    return true;
}

int run(int argc, char** argv) {
    nano::EngineOptions o;
    o.max_context = 256;
    o.prompt_chunk = 8;
    o.end_block = 2;
    o.slots = 3;
    // the sections up to the long read check resumes under the earlier slot choice (the most reused tokens: C, D and L4
    // take a slot whose conversation goes on far past the shared part); the slot choice section checks the default
    o.slot_keep = 0;
    o.repeat = 1;   // exact repeats on (the default unless NIBBLER_NANO_REPEAT=0), whatever the environment says
    int mtp = 0;
    bool tail_only = false;
    for (int i = 1; i + 1 < argc; ++i)
        if (std::string(argv[i]) == "--kv-pool") g_pool = std::atoi(argv[i + 1]) != 0;
    if (g_pool) o.kv_pool = true, o.kv_share = 1, o.slot_keep = -1, o.test_kv_pool = 512ull << 20;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--tail") tail_only = true;
        if (i + 1 >= argc) continue;
        if (a == "--models") o.model_dir = argv[++i];
        else if (a == "--mtp") mtp = std::atoi(argv[++i]);
        // the prompt-row options (and what they need) for the tail section, whose requests all resume from snapshots
        else if (a == "--trunk8") o.trunk8 = std::atoi(argv[++i]) != 0, tail_only = true;
        else if (a == "--router8") o.router8 = std::atoi(argv[++i]) != 0, tail_only = true;   // with --trunk8 1
        else if (a == "--prompt-a8") o.prompt_a8 = std::atoi(argv[++i]), tail_only = true;
        else if (a == "--prompt-moe4") o.prompt_moe4 = std::atoi(argv[++i]) != 0, tail_only = true;
        else if (a == "--prompt-dsa8") o.prompt_dsa8 = std::atoi(argv[++i]) != 0, tail_only = true;
        else if (a == "--moe-sparse") o.moe_sparse = std::atoi(argv[++i]) != 0, tail_only = true;
        else if (a == "--kv8") o.kv8 = std::atoi(argv[++i]) != 0, tail_only = true;
        else if (a == "--trunk4") o.trunk4 = static_cast<unsigned>(std::atoi(argv[++i])), tail_only = true;
        else if (a == "--prompt-t4x2") o.prompt_t4x2 = std::atoi(argv[++i]) != 0, tail_only = true;
    }
    o.test_drafts = [](SlotId, int32_t generated, std::span<int32_t> d) {
        if (g_record) g_record->insert(g_record->end(), d.begin(), d.end());
        if (!g_oracle) return;
        ++g_oracle_calls;
        for (size_t k = 0; k < d.size(); ++k) {
            const size_t t = static_cast<size_t>(generated) + k;
            if (t < g_oracle->size()) d[k] = t % 5 == 3 ? (*g_oracle)[t] + 1 : (*g_oracle)[t];
        }
    };
    // prompt rows with other bits than decode rows: a conversation that goes on from the slot's own state is not exact
    const bool row_options = o.prompt_a8 > 0 || o.prompt_moe4 || o.prompt_dsa8 || (o.trunk4 != 0 && o.prompt_t4x2);
    if (tail_only) {
        std::printf("tail and lever 69 sections only (trunk8 %d, prompt_a8 %d, prompt_moe4 %d, moe_sparse %d, kv8 %d, prompt_dsa8 %d, trunk4 %u, prompt_t4x2 %d, "
                    "mtp %d)\n",
                    o.trunk8, o.prompt_a8, o.prompt_moe4, o.moe_sparse, o.kv8, o.prompt_dsa8, o.trunk4, o.prompt_t4x2, mtp);
        if (!tail_section(o, mtp) || !sys_section(o, mtp) || (!row_options && !live_section(o, mtp)) || !repeat_section(o, mtp) ||
            !order_section(o, mtp))
            return 1;
        if (mtp > 0) std::printf("mtp %d: %d draft rounds with oracle drafts\n", mtp, g_oracle_calls);
        std::printf("%s: %d checks, %d failed\n", failures ? "FAIL" : "PASS", checks, failures);
        return failures ? 1 : 0;
    }
    const std::vector<int32_t> n1 = {1500, 2501, 3502, 4503, 5504, 6505}, n2 = {7106, 8107, 9108, 1109, 2110, 3111},
                               n3 = {4212, 5213, 6214, 7215, 8216, 9217}, n4 = {1318, 2319, 3320, 4321, 5322, 6323, 7324, 8325},
                               other = {1, 36, 9999, 8888, 7777, 6666, 5555, 4444, 3333, 37, 3, 2222};
    std::vector<Req> reqs;
    std::vector<Got> ref;
    {   // references: the cache off, every prompt read from 0; the later prompts are built from the earlier answers
        nano::EngineOptions r = o;
        r.cache = r.kv_pool = false;
        auto e = nano::open_engine(r);
        if (!e) return std::printf("FAIL open (cache off): %s\n", e.error().message.c_str()), 1;
        Engine& E = **e;
        auto add = [&](Req q) -> bool {
            Got g;
            if (!ask(E, q, g)) return false;
            if (g.fin.cached_tokens != 0) return std::printf("FAIL %s: the engine without cache took %d cached tokens\n", q.name, g.fin.cached_tokens), false;
            reqs.push_back(std::move(q));
            ref.push_back(std::move(g));
            return true;
        };
        if (!add({"A", kP, ""})) return 1;
        const std::vector<int32_t> a = ref[0].out;
        if (a.size() != 10 || a[4] == n2[0]) return std::printf("FAIL A wrote %zu tokens (10 needed, the 5th not %d)\n", a.size(), n2[0]), 1;
        if (!add({"B", cat({kP, a, n1}), ""})) return 1;
        if (!add({"C", cat({kP, std::vector<int32_t>(a.begin(), a.begin() + 4), n2}), ""})) return 1;
        if (!add({"D", kP, ""})) return 1;
        if (!add({"E", other, ""})) return 1;
        if (!add({"F", cat({kP, ref[3].out, n3}), ""})) return 1;
        if (!add({"G", reqs[1].ids, "another salt"})) return 1;
        if (!add({"X", cat({std::vector<int32_t>(kP.begin(), kP.begin() + 12), n4}), ""})) return 1;
        const std::vector<int32_t> d = doc(-1, -1), qa = {5001, 5002, 5003, 5004, 5005, 5006}, qb = {6001, 6002, 6003, 6004, 6005, 6006},
                                   qc = {7001, 7002, 7003, 7004, 7005, 7006};
        if (!add({"L1", cat({d, qa}), ""}) || !add({"L2", cat({d, qb}), ""}) || !add({"L3", cat({d, qc}), ""}) ||
            !add({"L4", cat({doc(70, -1), qa}), ""}) || !add({"L5", cat({doc(70, 120), qa}), ""}))
            return 1;
        const std::vector<int32_t> l1 = ref[8].out;   // L1's answer
        if (!add({"K2", cat({doc(40, -1), qb}), ""}) || !add({"K3", cat({d, qa, l1, n1}), ""}) || !add({"K4", cat({doc(70, -1), qa, l1, n1}), ""}))
            return 1;
        std::printf("references without cache: A %zu tokens, prompts B %zu, C %zu, F %zu, X %zu ids\n", a.size(), reqs[1].ids.size(),
                    reqs[2].ids.size(), reqs[5].ids.size(), reqs[7].ids.size());
    }
    check(ref[3].out == ref[0].out, "without cache, D (P again) writes A's tokens");
    o.mtp = mtp;
    std::vector<std::vector<int32_t>> dref(reqs.size()), drafts(reqs.size());
    std::vector<Got> mref;   // with MTP: every prompt read from 0, the rounds the cached engines run (oracle drafts)
    if (mtp > 0) {   // the head's drafts with every prompt read from 0
        nano::EngineOptions r = o;
        r.cache = r.kv_pool = false;
        auto e = nano::open_engine(r);
        if (!e) return std::printf("FAIL open (mtp, cache off): %s\n", e.error().message.c_str()), 1;
        mref.resize(reqs.size());
        for (size_t k = 0; k < reqs.size(); ++k) {
            g_oracle = &ref[k].out, g_record = &dref[k];
            if (!ask(**e, reqs[k], mref[k])) return 1;
            if (mref[k].out != ref[k].out) return std::printf("FAIL %s: MTP without cache wrote other tokens\n", reqs[k].name), 1;
        }
        g_record = nullptr;
    }
    // a cached reply against the fresh read: the tokens and every logprob bit
    auto cold = [&](size_t k) -> const Got& { return mtp > 0 ? mref[k] : ref[k]; };
    {
        auto e = nano::open_engine(o);
        if (!e) return std::printf("FAIL open: %s\n", e.error().message.c_str()), 1;
        Engine& E = **e;
        const int expect[] = {0, 31, 16, 16, 0, 31, 0};
        int slot_d = -1;
        for (int k = 0; k < 7; ++k) {
            const Req& q = reqs[static_cast<size_t>(k)];
            Got g;
            g_oracle = mtp > 0 ? &ref[static_cast<size_t>(k)].out : nullptr;
            g_record = mtp > 0 ? &drafts[static_cast<size_t>(k)] : nullptr;
            if (!ask(E, q, g)) return 1;
            if (mtp > 0)
                check(drafts[static_cast<size_t>(k)] == dref[static_cast<size_t>(k)],
                      std::format("{}: the head's {} drafts equal those without cache", q.name, drafts[static_cast<size_t>(k)].size()));
            const int T = static_cast<int>(q.ids.size());
            check(same_bits(g, cold(static_cast<size_t>(k))),
                  std::format("{} ({} ids{}): the tokens and logprob bits of a fresh read", q.name, T, q.salt.empty() ? "" : ", salted"));
            check(cached_ok(g.fin.cached_tokens, expect[k]) && g.first.cached == g.fin.cached_tokens && g.last.processed == T && g.last.total == T,
                  std::format("{}: {} tokens from the cache (expected {}), progress cached {} .. processed {} of {}, slot {}", q.name,
                              g.fin.cached_tokens, expect[k], g.first.cached, g.last.processed, g.last.total, g.fin.slot));
            if (g_pool) continue;
            if (k == 3) slot_d = g.fin.slot;
            if (k == 4) check(g.fin.slot != slot_d, std::format("E (another prompt) in an empty slot ({}), not D's ({})", g.fin.slot, slot_d));
            if (k == 5) check(g.fin.slot == slot_d, std::format("F (D's conversation) in D's slot ({})", g.fin.slot));
        }
        if (!g_pool && !divergence_section(E)) return 1;
    }
    {
        nano::EngineOptions s = o;
        s.snap_stride = 8;
        auto e = nano::open_engine(s);
        if (!e) return std::printf("FAIL open (stride 8): %s\n", e.error().message.c_str()), 1;
        Engine& E = **e;
        Got g;
        g_oracle = mtp > 0 ? &ref[0].out : nullptr;
        if (!ask(E, reqs[0], g)) return 1;
        check(same_bits(g, cold(0)) && g.fin.cached_tokens == 0, "stride 8: A, fresh, its tokens and logprob bits");
        g_oracle = mtp > 0 ? &ref[7].out : nullptr;
        g_record = mtp > 0 ? &drafts[7] : nullptr;
        if (!ask(E, reqs[7], g)) return 1;
        if (mtp > 0) check(drafts[7] == dref[7], std::format("stride 8: X: the head's {} drafts equal those without cache", drafts[7].size()));
        check(same_bits(g, cold(7)), std::format("stride 8: X ({} ids, leaves A at 12): the tokens and logprob bits of a fresh read", reqs[7].ids.size()));
        check(cached_ok(g.fin.cached_tokens, 8), std::format("stride 8: X resumed from the snapshot at 8 ({} cached)", g.fin.cached_tokens));
    }
    {   // snapshots along a long read: resumes from mid-read, fork and thinned snapshots give the tokens of a fresh read
        nano::EngineOptions s = o;
        s.snap_stride = 32;
        s.snapshots = 4;
        auto e = nano::open_engine(s);
        if (!e) return std::printf("FAIL open (stride 32, 4 snapshots): %s\n", e.error().message.c_str()), 1;
        Engine& E = **e;
        // lever 90: every read keeps its tail, in the entry of a point other than the guard and the newest when all are
        // taken (before: 96, 150, 64, 96)
        const int expect[] = {0, 128, 150, 32, 70};
        const char* why[] = {"fresh", "the stride snapshot at 128 (L1's tail took 64's entry)", "the fork point 150 that L2 kept",
                             "the guard 32 (L1's tail took the mid-read snapshot 64)", "L4's fork point 70 (L4's tail took 102's entry)"};
        for (int k = 0; k < 5; ++k) {
            const size_t q = 8 + static_cast<size_t>(k);
            Got g;
            g_oracle = mtp > 0 ? &ref[q].out : nullptr;
            g_record = mtp > 0 ? &drafts[q] : nullptr;
            if (!ask(E, reqs[q], g)) return 1;
            if (mtp > 0) check(drafts[q] == dref[q], std::format("long read: {}: the head's {} drafts equal those without cache", reqs[q].name, drafts[q].size()));
            check(same_bits(g, cold(q)), std::format("long read: {} ({} ids): the tokens and logprob bits of a fresh read", reqs[q].name, reqs[q].ids.size()));
            check(cached_ok(g.fin.cached_tokens, expect[k]),
                  std::format("long read: {}: {} tokens from the cache (expected {}: {})", reqs[q].name, g.fin.cached_tokens, expect[k], why[k]));
        }
        const CacheStatus c = E.status().cache;
        check(g_pool || c.snapshots_thinned >= 3, std::format("long read: {} snapshots taken, {} thinned", c.snapshots_taken, c.snapshots_thinned));
    }
    if (!g_pool) {   // the slot choice (slot_pick.h, keep 4): another conversation behind a shared part takes an empty slot instead of
        // cutting an idle one; the idle one goes on in its own slot; a new version of it (an edit, the same end) takes it
        nano::EngineOptions s = o;
        s.snap_stride = 32;
        s.snapshots = 4;
        s.slot_keep = -1;   // the default
        auto e = nano::open_engine(s);
        if (!e) return std::printf("FAIL open (slot choice): %s\n", e.error().message.c_str()), 1;
        Engine& E = **e;
        const size_t order[] = {8, 13, 14, 15};
        Got g[4];
        for (int k = 0; k < 4; ++k) {
            const size_t q = order[k];
            g_oracle = mtp > 0 ? &ref[q].out : nullptr;
            g_record = mtp > 0 ? &drafts[q] : nullptr;
            drafts[q].clear();
            if (!ask(E, reqs[q], g[k])) return 1;
            if (mtp > 0) check(drafts[q] == dref[q], std::format("slot choice: {}: the head's {} drafts equal those without cache", reqs[q].name, drafts[q].size()));
            check(same_bits(g[k], cold(q)),
                  std::format("slot choice: {} ({} ids): the tokens and logprob bits of a fresh read", reqs[q].name, reqs[q].ids.size()));
        }
        check(g[0].fin.cached_tokens == 0, std::format("slot choice: L1 (document + qa) fresh in slot {}", g[0].fin.slot));
        check(g[1].fin.cached_tokens == 32 && g[1].fin.slot != g[0].fin.slot,
              std::format("slot choice: K2 (shares 40 ids, then its own) in an empty slot ({}) with a copy of L1's snapshot at 32 (cached {}), "
                          "not L1's slot: the earlier rule took L1's for 32",
                          g[1].fin.slot, g[1].fin.cached_tokens));
        const int l1_len = static_cast<int>(reqs[8].ids.size() + ref[8].out.size()) - 1;
        check(g[2].fin.cached_tokens == l1_len && g[2].fin.slot == g[0].fin.slot,
              std::format("slot choice: K3 (L1 goes on) in L1's slot ({}) from its own state: {} cached (expected {})", g[2].fin.slot,
                          g[2].fin.cached_tokens, l1_len));
        check(g[3].fin.cached_tokens > 0 && g[3].fin.slot == g[0].fin.slot,
              std::format("slot choice: K4 (K3 edited at 70, the same end) takes K3's slot ({}), {} cached", g[3].fin.slot, g[3].fin.cached_tokens));
        const CacheStatus c = E.status().cache;
        check(c.evictions == 0 && c.evictions_branched == 0 && c.forks == 1,
              std::format("slot choice: {} evictions, {} of conversations cut behind a shared part, {} copies (expected 1: K2)", c.evictions,
                          c.evictions_branched, c.forks));
    }
    g_oracle = nullptr, g_record = nullptr;
    if (!tail_section(o, mtp) || !sys_section(o, mtp) || !live_section(o, mtp) || !repeat_section(o, mtp) || !order_section(o, mtp)) return 1;
    if (mtp > 0) std::printf("mtp %d: %d draft rounds with oracle drafts\n", mtp, g_oracle_calls);
    std::printf("%s: %d checks, %d failed\n", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) { return run(argc, argv); }
