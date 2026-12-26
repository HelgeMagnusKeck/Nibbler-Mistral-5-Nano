// pool_test.cpp - nano_pool_test: levers 20 / 33, the attention caches as one pool shared by all slots (EngineOptions::
// kv_pool, src/nano/kv_pool.h), on a model slice with a DSA layer (blocks 0-3 and the head, 3 slots; prompts past 2,048
// rows take the indexer's top-2048). Prompt lengths are counted in R, the rows one 2 MiB chunk holds of a layer's K|V.
//   1. An engine without the pool gives the reference: greedy and sampled requests with logprobs, a conversation's next
//      turn (cached), three at once, one long prompt, two prompts at once, two writers at once.
//   2. A pool that holds every slot's whole context: the same tokens, logprob bits and cached tokens.
//   3. A pool of 3 R rows (a fixed split would give each slot R): one request up to 3 R; idle conversations give their
//      memory back (status evictions) and the next turn of an evicted one reads anew with the same tokens; a request
//      longer than R; a second prompt that does not fit beside the first waits in the queue and runs after it; two
//      writers that outgrow the pool: one ends with finish reason length (its tokens the reference's first ones), the
//      other writes all of its own; a prompt longer than the pool is refused. The writers' race is arithmetic only with
//      BF16 caches, whose layers' rows start on chunk boundaries (8 MiB a layer and slot): with kv8 (528-byte rows) the
//      chunks fall across the rows otherwise, the second writer may wait for the first instead, and only their tokens
//      are checked.
// These run the pool with one conversation per slot (kv_share 0). Lever 31, conversations shared by all slots (kv_share,
// README "Conversations shared by all slots"), has its own runs; every request is compared with one engine without the
// conversation cache (tokens and logprob bits of a read from 0):
//   --share   forks of one system head over fewer slots in a pool that holds them only because they share it, their next
//             turns from a shelf (from the reply's end, from the tail), forks of a running request, several at once
//             (packed), a prefix nobody has read yet, a new version of a prompt whose rows others share; then random
//             requests (next turns, changed replies, forks at any place, repeats, new ones; one to three at once) in a
//             pool too small for them.
//   --agents  agents over fewer slots: parents that wait for sub-agents which start from their prefix. The tokens read
//             with fixed caches, with the pool and with sharing (the same replies).
// Exit 0/1.
// Run: pwsh -File tools\gpu.ps1 -TimeoutSec 180 build\<build>\bin\nano_pool_test.exe [--models dir] [--blocks 4] [--mtp 2]
//      [--mtp-hot K] [--kv8 0|1] [--copy N] [--share | --agents] [--seed N]
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "src/nano/engine.h"
#include "src/nano/forward.h"
#include "src/nano/kv_pool.h"

namespace {

using namespace fp4;
using Clock = std::chrono::steady_clock;

class TestSink final : public Sink {
public:
    void progress(const Progress& p) override {
        std::lock_guard lock(mu_);
        read = p.processed;
        cv_.notify_all();
    }
    void tokens(std::span<const int32_t> ids, std::span<const TokenInfo> info) override {
        std::lock_guard lock(mu_);
        out.insert(out.end(), ids.begin(), ids.end());
        infos.insert(infos.end(), info.begin(), info.end());
        if (first_at == Clock::time_point{}) first_at = Clock::now();
        cv_.notify_all();
    }
    void done(Finish f) override {
        std::lock_guard lock(mu_);
        fin = f;
        done_at = Clock::now();
        finished = true;
        cv_.notify_all();
    }
    bool wait(int seconds) {
        std::unique_lock lock(mu_);
        return cv_.wait_for(lock, std::chrono::seconds(seconds), [&] { return finished; });
    }
    // until `rows` prompt rows are read and `n` tokens written (or the request ended)
    bool wait_for(int rows, size_t n, int seconds) {
        std::unique_lock lock(mu_);
        return cv_.wait_for(lock, std::chrono::seconds(seconds), [&] { return finished || (read >= rows && out.size() >= n); });
    }
    std::vector<int32_t> out;
    std::vector<TokenInfo> infos;
    Finish fin;
    Clock::time_point first_at, done_at;   // its first token, its end
    int read = 0;
    bool finished = false;

private:
    std::mutex mu_;
    std::condition_variable cv_;
};

// A request and what it gave.
struct Req {
    std::string name;
    std::vector<int32_t> ids;
    Sampling sampling;
    int max_tokens = 16;
    int top_lp = -1;
    std::vector<int32_t> out;
    std::vector<TokenInfo> infos;
    Finish fin;
    Clock::time_point done_at;
    double first_ms = 0;   // from its submit to its first token
};

// Distinct made-up prompts: ids from an LCG over ordinary vocabulary rows (the control ids below 1,000 left out).
std::vector<int32_t> prompt(uint32_t seed, int n) {
    std::vector<int32_t> v(static_cast<size_t>(std::max(n, 2)));
    uint64_t x = 0x9E3779B97F4A7C15ull * (seed + 1);
    v[0] = 1;   // <s>
    for (size_t i = 1; i < v.size(); ++i) {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        v[i] = static_cast<int32_t>(1000 + (x >> 33) % 119000);
    }
    return v;
}

// Runs the requests at once (submitted together, each in its own slot; with first_rows > 0 the others once the first has
// read so many rows and written first_out tokens); false: one did not finish.
bool run_all(Engine& E, std::vector<Req*> rs, int seconds = 90, int first_rows = 0, size_t first_out = 0) {
    std::vector<TestSink> sinks(rs.size());
    std::vector<Clock::time_point> at(rs.size());
    for (size_t k = 0; k < rs.size(); ++k) {
        RequestSpec r;
        r.ids = rs[k]->ids;
        r.sampling = rs[k]->sampling;
        r.max_tokens = rs[k]->max_tokens;
        r.top_logprobs = rs[k]->top_lp;
        at[k] = Clock::now();
        auto id = E.submit(r, &sinks[k]);
        if (!id) return std::printf("FAIL %s: submit: %s\n", rs[k]->name.c_str(), id.error().message.c_str()), false;
        if (k == 0 && first_rows > 0 && !sinks[0].wait_for(first_rows, first_out, seconds)) return std::printf("FAIL %s stands still\n", rs[0]->name.c_str()), false;
    }
    for (size_t k = 0; k < rs.size(); ++k) {
        if (!sinks[k].wait(seconds)) return std::printf("FAIL %s did not finish\n", rs[k]->name.c_str()), false;
        rs[k]->out = sinks[k].out, rs[k]->infos = sinks[k].infos, rs[k]->fin = sinks[k].fin, rs[k]->done_at = sinks[k].done_at;
        rs[k]->first_ms = std::chrono::duration<double, std::milli>(sinks[k].first_at - at[k]).count();
    }
    return true;
}

const char* reason(FinishReason r) {
    switch (r) {
    case FinishReason::stop: return "stop";
    case FinishReason::length: return "length";
    case FinishReason::cancelled: return "cancelled";
    default: return "error";
    }
}

// The same logprob bits, token by token (the first n of a's).
bool same_infos(const std::vector<TokenInfo>& a, const std::vector<TokenInfo>& b, size_t n) {
    if (a.size() < n || b.size() < n) return false;
    for (size_t i = 0; i < n; ++i) {
        if (std::bit_cast<uint32_t>(a[i].logprob) != std::bit_cast<uint32_t>(b[i].logprob) || a[i].n_top != b[i].n_top) return false;
        for (int k = 0; k < a[i].n_top; ++k)
            if (a[i].top_ids[static_cast<size_t>(k)] != b[i].top_ids[static_cast<size_t>(k)] ||
                std::bit_cast<uint32_t>(a[i].top_logprobs[static_cast<size_t>(k)]) != std::bit_cast<uint32_t>(b[i].top_logprobs[static_cast<size_t>(k)]))
                return false;
    }
    return true;
}

// Status after the engine published it (it publishes between rounds and when idle).
StatusSnapshot settled(Engine& E) {
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    return E.status();
}

// ---- Lever 31 ----

using Ids = std::vector<int32_t>;
Ids cat(std::initializer_list<Ids> parts) {
    Ids v;
    for (const Ids& p : parts) v.insert(v.end(), p.begin(), p.end());
    return v;
}
// n made-up ids without <s>
Ids text(uint32_t seed, int n) {
    Ids v = prompt(seed, n + 1);
    v.erase(v.begin());
    return v;
}
// <s>[SYSTEM_PROMPT] n ids [/SYSTEM_PROMPT]: a message's [INST] follows, where the engine keeps the system head's end
Ids system_head(uint32_t seed, int n) { return cat({{1, 17}, text(seed, n - 3), {18}}); }
Ids message(uint32_t seed, int n) { return cat({{3}, text(seed, n - 2), {4}}); }

struct Checks {
    bool ok = true;
    int n = 0;
    void operator()(bool c, const std::string& what, bool print = true) {
        ++n;
        if (print || !c) std::printf("%s %s\n", c ? "ok  " : "FAIL", what.c_str());
        ok = ok && c;
    }
};

// Every request again in an engine without the conversation cache (three at once): the same tokens and logprob bits.
bool against_fresh(nano::EngineOptions o, const std::vector<Req>& rs, Checks& check, bool print) {
    o.cache = false, o.kv_pool = false, o.slots = 3;
    auto e = nano::open_engine(o);
    if (!e) return std::printf("FAIL open (no cache): %s\n", e.error().message.c_str()), false;
    std::vector<Req> f = rs;
    for (Req& r : f) r.out.clear(), r.infos.clear(), r.fin = Finish{};
    for (size_t k = 0; k < f.size(); k += 3) {
        std::vector<Req*> at;
        for (size_t x = k; x < std::min(k + 3, f.size()); ++x) at.push_back(&f[x]);
        if (!run_all(**e, at)) return false;
    }
    int same = 0;
    for (size_t k = 0; k < rs.size(); ++k) {
        const bool t = rs[k].out == f[k].out, lp = rs[k].infos.size() == f[k].infos.size() && same_infos(rs[k].infos, f[k].infos, rs[k].infos.size());
        same += t && lp;
        check(t && lp && rs[k].fin.reason == f[k].fin.reason,
              std::format("{} ({} ids, {} from the cache): {} tokens{}, logprob bits{} those of a read from 0", rs[k].name, rs[k].ids.size(),
                          rs[k].fin.cached_tokens, rs[k].out.size(), t ? "" : " NOT", lp ? "" : " NOT"), print);
    }
    if (!print) std::printf("  %d of %zu requests: the tokens and logprob bits of a read from 0\n", same, rs.size());
    return true;
}

long long tokens_read(const std::vector<Req>& rs) {
    long long n = 0;
    for (const Req& r : rs) n += static_cast<long long>(r.ids.size()) - r.fin.cached_tokens;
    return n;
}

int share_run(nano::EngineOptions o, uint32_t seed) {
    Checks check;
    Sampling greedy;
    greedy.temperature = 0.0f;
    o.kv_pool = true, o.kv_share = 1;
    nano::ForwardOptions fo;
    fo.kv8 = o.kv8, fo.mtp = o.mtp, fo.slots = 2, fo.snapshots = o.snapshots, fo.kv_pool = true;
    const int R = static_cast<int>(nano::KvPool::kChunk / nano::Forward::kv_layout(fo).row_bytes[0]);
    o.max_context = fo.max_context = (4 * R + 1023) / 1024 * 1024;
    const auto layout = [&](int slots) {
        fo.slots = slots, fo.shelves = slots * o.snapshots;
        return nano::Forward::kv_layout(fo);
    };

    // 1. Forks of one system head (2.4 R) over 2 slots
    const Ids H = system_head(1, static_cast<int>(2.4 * R));
    const int nH = static_cast<int>(H.size());
    const auto req = [&](std::string name, Ids ids, int max_tokens = 16) { return Req{std::move(name), std::move(ids), greedy, max_tokens, 1}; };
    Req A = req("A", cat({H, message(11, 60)}), 48), B = req("B", cat({H, message(12, 50)})), C = req("C", cat({H, message(13, 40)})),
        D = req("D", cat({H, message(14, 30)})), E1 = req("E", cat({H, message(15, 70)}));
    {
        o.slots = 2;
        const nano::KvPool::Layout L = layout(2);
        const size_t one = nano::KvPool::chunks_for(L, static_cast<int>(A.ids.size()) + 60);
        o.test_kv_pool = 7 * one / 2 * nano::KvPool::kChunk;
        auto e = nano::open_engine(o);
        if (!e) return std::printf("FAIL open: %s\n", e.error().message.c_str()), 1;
        Engine& E = **e;
        std::printf("forks: a system head of %d tokens, 2 slots, a pool of %zu chunks (a conversation alone: %zu)\n", nH, 7 * one / 2, one);
        if (!run_all(E, {&A}) || !run_all(E, {&B}) || !run_all(E, {&C})) return 1;
        Req A2 = req("A's next turn", cat({A.ids, A.out, message(21, 40)})), B2 = req("B's next turn, its reply changed", cat({B.ids, text(5, 9), message(22, 40)}));
        if (!run_all(E, {&A2}) || !run_all(E, {&D, &E1})) return 1;
        const StatusSnapshot s1 = settled(E);
        if (!run_all(E, {&B2})) return 1;
        const StatusSnapshot s2 = settled(E);
        for (const Req* r : {&B, &C, &D, &E1})
            check(r->fin.cached_tokens == nH, std::format("{}: starts at the system head's end ({} of {}), slot {}", r->name, r->fin.cached_tokens, nH, r->fin.slot));
        check(s1.cache.forks == 4 && s1.cache.conversations == 5 && s1.cache.evictions_pages == 0,
              std::format("five conversations of 2.4 R rows in 3.5 of one's memory: {} forks, {} conversations kept, {} gave memory back", s1.cache.forks,
                          s1.cache.conversations, s1.cache.evictions_pages));
        const int endA = static_cast<int>(A.ids.size() + A.out.size()) - 1;
        check(A2.fin.cached_tokens == endA, std::format("A, two conversations later: from the end of its reply ({}, expected {}), slot {} (before: {})",
                                                         A2.fin.cached_tokens, endA, A2.fin.slot, A.fin.slot));
        // six snapshots for five conversations: the system head's end and a tail each
        check(B2.fin.cached_tokens == static_cast<int>(B.ids.size()) - 2, std::format("B, its reply sent back otherwise: from its tail ({}, expected {})",
                                                                                       B2.fin.cached_tokens, B.ids.size() - 2));
        check(s2.cache.evictions_pages == 0, "no conversation gave its memory back");
        e->reset();
        if (!against_fresh(o, {A, B, C, A2, D, E1, B2}, check, true)) return 1;
    }

    // 2. Forks of a running request, a prefix nobody has read yet, a new version of a prompt others share (3 slots)
    {
        o.slots = 3;
        const nano::KvPool::Layout L = layout(3);
        o.test_kv_pool = 4 * nano::KvPool::chunks_for(L, 3 * R) * nano::KvPool::kChunk;
        auto e = nano::open_engine(o);
        if (!e) return std::printf("FAIL open: %s\n", e.error().message.c_str()), 1;
        Engine& E = **e;
        std::printf("a running request's forks, a cold prefix for three, a new version of a shared prompt: 3 slots\n");
        Req P = req("a parent", cat({H, message(31, 200)}), 300);
        Req S1 = req("its sub-agent 1", cat({P.ids, text(32, 60)})), S2 = req("its sub-agent 2", cat({P.ids, text(33, 80)}));
        if (!run_all(E, {&P, &S1, &S2}, 90, static_cast<int>(P.ids.size()), 20)) return 1;
        const int tail = static_cast<int>(P.ids.size()) - 2;
        check(S1.fin.cached_tokens == tail && S2.fin.cached_tokens == tail && S1.done_at < P.done_at && S2.done_at < P.done_at,
              std::format("two forks of the running parent, from its tail ({} and {}, expected {}), done before it", S1.fin.cached_tokens, S2.fin.cached_tokens, tail));
        Req P2 = req("the parent's next turn", cat({P.ids, P.out, message(34, 50)}));
        if (!run_all(E, {&P2})) return 1;
        const int endP = static_cast<int>(P.ids.size() + P.out.size()) - 1;
        check(P2.fin.cached_tokens == endP, std::format("the parent goes on from its reply ({}, expected {})", P2.fin.cached_tokens, endP));
        // the parent's prompt edited near its beginning (the same end): its rows are the sub-agents' too
        Ids v = P2.ids;
        v[static_cast<size_t>(nH + 20)] += 1;
        Req P3 = req("a new version of the parent's prompt", v), S3 = req("sub-agent 1's next turn", cat({S1.ids, S1.out, message(35, 30)}));
        if (!run_all(E, {&P3}) || !run_all(E, {&S3})) return 1;
        check(P3.fin.cached_tokens == nH && S3.fin.cached_tokens >= static_cast<int>(S1.ids.size()) - 2,
              std::format("the parent's prompt edited behind the system head: from there ({} of {}); a sub-agent goes on after it from {}", P3.fin.cached_tokens,
                          nH, S3.fin.cached_tokens));
        // a prefix nobody has read yet, three at once: one reads it
        const Ids N = system_head(2, static_cast<int>(1.3 * R));
        Req N1 = req("cold prefix 1", cat({N, message(41, 60)})), N2 = req("cold prefix 2", cat({N, message(42, 70)})), N3 = req("cold prefix 3", cat({N, message(43, 90)}));
        if (!run_all(E, {&N1, &N2, &N3})) return 1;
        const long long read = tokens_read({N1, N2, N3});
        check(read < static_cast<long long>(N.size()) + 400, std::format("a cold prefix of {} tokens for three at once: {} tokens read", N.size(), read));
        // a conversation behind both a fork's head and a leader's read: forks at H, then waits for what the first reads
        const Ids M = cat({H, {3}, text(44, 700)});
        Req M1 = req("cold part behind a shared head 1", cat({M, text(45, 50)})), M2 = req("cold part behind a shared head 2", cat({M, text(46, 60)}));
        if (!run_all(E, {&M1, &M2})) return 1;
        check(tokens_read({M1, M2}) < 700 + 200, std::format("700 cold tokens behind the shared head for two at once: {} tokens read", tokens_read({M1, M2})));
        e->reset();
        if (!against_fresh(o, {P, S1, S2, P2, P3, S3, N1, N2, N3, M1, M2}, check, true)) return 1;
    }

    // 3. Random requests in a pool too small for them
    {
        o.slots = 3;
        const nano::KvPool::Layout L = layout(3);
        o.test_kv_pool = nano::KvPool::chunks_for(L, 3 * R) * 5 / 2 * nano::KvPool::kChunk;
        auto e = nano::open_engine(o);
        if (!e) return std::printf("FAIL open: %s\n", e.error().message.c_str()), 1;
        Engine& E = **e;
        uint64_t x = 0x9E3779B97F4A7C15ull * (seed + 1);
        const auto rnd = [&](int n) {
            x = x * 6364136223846793005ull + 1442695040888963407ull;
            return static_cast<int>((x >> 33) % static_cast<uint64_t>(n));
        };
        std::vector<Req> all;
        std::array<int, 6> kinds{};
        const int most = std::min(E.status().n_ctx, 3 * R) - 64;
        uint32_t s = 1000 * (seed + 1);
        while (all.size() < 60) {
            const int n = 1 + rnd(3);
            std::vector<Req> now;
            for (int k = 0; k < n; ++k) {
                const Req* c = all.empty() ? nullptr : &all[all.size() - 1 - static_cast<size_t>(rnd(std::min<int>(12, static_cast<int>(all.size()))))];
                int kind = c ? rnd(10) : 9;
                Ids ids;
                if (kind < 4) kind = 0, ids = cat({c->ids, c->out, message(++s, 20 + rnd(200))});
                else if (kind < 5) kind = 1, ids = cat({c->ids, text(++s, 5), message(++s, 20 + rnd(200))});
                else if (kind < 7) kind = 2, ids = cat({Ids(c->ids.begin(), c->ids.begin() + 1 + rnd(static_cast<int>(c->ids.size()))), message(++s, 20 + rnd(300))});
                else if (kind < 8) kind = 3, ids = c->ids;
                else if (kind < 9) kind = 4, ids = c->ids, ids[static_cast<size_t>(1 + rnd(static_cast<int>(ids.size()) - 1))] += 1;
                if (kind == 9 || static_cast<int>(ids.size()) > most) kind = 5, ids = cat({system_head(900 + static_cast<uint32_t>(rnd(3)), R + R / 2), message(++s, 30 + rnd(R / 2))});
                ++kinds[static_cast<size_t>(kind)];
                now.push_back(req(std::format("request {}", all.size() + static_cast<size_t>(k)), std::move(ids), 4 + rnd(60)));
            }
            std::vector<Req*> at;
            for (Req& r : now) at.push_back(&r);
            if (!run_all(E, at)) return 1;
            for (Req& r : now) all.push_back(std::move(r));
        }
        const StatusSnapshot st = settled(E);
        long long total = 0;
        for (const Req& r : all) total += static_cast<long long>(r.ids.size());
        std::printf("random requests (seed %u), a pool of 2.5 x 3 R rows: %zu requests (%d next turns, %d with a changed reply, %d forks, %d repeats, "
                    "%d edited, %d new), %lld of %lld prompt tokens read, %lld forks, %lld conversations gave their memory back, %d kept\n",
                    seed, all.size(), kinds[0], kinds[1], kinds[2], kinds[3], kinds[4], kinds[5], tokens_read(all), total,
                    static_cast<long long>(st.cache.forks), static_cast<long long>(st.cache.evictions_pages), st.cache.conversations);
        check(st.cache.forks > 0 && st.cache.evictions_pages > 0, "forks were made and memory was given back");
        e->reset();
        if (!against_fresh(o, all, check, false)) return 1;
    }
    std::printf("%s: %d checks\n", check.ok ? "OK" : "FAILED", check.n);
    return check.ok ? 0 : 1;
}

// Conversations over 3 or 4 slots, all behind one system head of 3,000 tokens (--agents):
//   kAgents   two parents, who write, call tools and wait for three sub-agents each, whose prompts are the parent's and a
//             task; the sub-agents run three turns each
//   kEight    eight conversations of three turns, two of them at a time, in turn
//   kOne      one conversation of six turns
enum Pattern { kAgents, kEight, kOne };
struct AgentRun {
    std::vector<Req> all;
    double ms = 0;
    CacheStatus cache;
};
bool agents(const nano::EngineOptions& o, Pattern pattern, AgentRun& out) {
    auto e = nano::open_engine(o);
    if (!e) return std::printf("FAIL open: %s\n", e.error().message.c_str()), false;
    Engine& E = **e;
    Sampling greedy;
    greedy.temperature = 0.0f;
    const auto t0 = Clock::now();
    const Ids head = system_head(1, 3000);
    std::array<Ids, 2> parent = {cat({head, message(51, 600)}), cat({head, message(52, 900)})};
    uint32_t s = 5000;
    const auto turn = [&](std::vector<Ids*> convs, const char* who) {   // one turn of each at once; the replies join them
        std::vector<Req> rs;
        for (Ids* c : convs) rs.push_back(Req{who, *c, greedy, 36, -1});
        std::vector<Req*> at;
        for (Req& r : rs) at.push_back(&r);
        if (!run_all(E, at)) return false;
        for (size_t k = 0; k < rs.size(); ++k) convs[k]->insert(convs[k]->end(), rs[k].out.begin(), rs[k].out.end());
        for (Req& r : rs) out.all.push_back(std::move(r));
        return true;
    };
    const auto say = [&](Ids& c, int n) {
        const Ids m = message(++s, n);
        c.insert(c.end(), m.begin(), m.end());
    };
    if (pattern == kEight) {
        std::array<Ids, 8> c;
        for (Ids& x : c) x = head, say(x, 500);
        for (int round = 0; round < 3; ++round)
            for (size_t k = 0; k < c.size(); k += 2) {
                if (!turn({&c[k], &c[k + 1]}, "in turn")) return false;
                say(c[k], 200), say(c[k + 1], 250);
            }
    }
    if (pattern == kOne)
        for (int k = 0; k < 6; ++k) {
            if (!turn({&parent[0]}, "one")) return false;
            say(parent[0], 200);
        }
    for (int round = 0; round < 2 && pattern == kAgents; ++round) {
        for (int k = 0; k < 2; ++k) {   // the parents work: two turns with a tool's result each
            if (!turn({&parent[0], &parent[1]}, "parents")) return false;
            for (Ids& p : parent) say(p, 300);
        }
        for (Ids& p : parent) {   // then each waits for its sub-agents
            std::array<Ids, 3> sub;
            for (Ids& c : sub) c = p, say(c, 120);
            for (int k = 0; k < 3; ++k) {
                if (!turn({&sub[0], &sub[1], &sub[2]}, "sub-agents")) return false;
                for (Ids& c : sub) say(c, 200);
            }
            say(p, 400);   // what they found
        }
    }
    out.ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    out.cache = settled(E).cache;
    return true;
}

// The prompt tokens no earlier request had (its prompt and reply but the last token): what any cache must read.
long long tokens_new(const std::vector<Req>& rs) {
    long long n = 0;
    std::vector<Ids> before;
    for (const Req& r : rs) {
        size_t most = 0;
        for (const Ids& b : before) most = std::max(most, static_cast<size_t>(std::mismatch(b.begin(), b.end(), r.ids.begin(), r.ids.end()).first - b.begin()));
        n += static_cast<long long>(r.ids.size() - most);
        before.push_back(cat({r.ids, r.out}));
        if (!r.out.empty()) before.back().pop_back();
    }
    return n;
}

int agents_run(nano::EngineOptions o) {
    Checks check;
    o.max_context = 16384, o.snap_stride = 8192;
    struct Case {
        const char* name;
        Pattern pattern;
        int slots;
        bool half;   // also with half the pool
    };
    const Case cases[] = {{"two parents and their sub-agents (3 at once, 3 turns each), 3 slots", kAgents, 3, true},
                          {"the same, 4 slots", kAgents, 4, false},
                          {"eight conversations in turn (3 turns each), 4 slots", kEight, 4, false},
                          {"one conversation (6 turns), 4 slots", kOne, 4, false}};
    for (const Case& c : cases) {
        o.slots = c.slots;
        nano::ForwardOptions fo;
        fo.kv8 = o.kv8, fo.mtp = o.mtp, fo.slots = o.slots, fo.max_context = o.max_context;
        const size_t fixed = nano::Forward::cache_bytes_per_token(fo) * static_cast<size_t>(o.max_context) * static_cast<size_t>(o.slots);
        const char* names[3] = {"a conversation per slot", "shared", "shared, half the memory"};
        std::array<AgentRun, 3> r;
        std::array<long long, 3> read{};
        std::printf("%s:\n", c.name);
        for (size_t k = 0; k < (c.half ? 3u : 2u); ++k) {
            nano::EngineOptions e = o;   // the pool holds what fixed caches of 16,384 rows a slot would
            e.kv_pool = true, e.kv_share = k > 0, e.test_kv_pool = k == 2 ? fixed / 2 : fixed;
            if (!agents(e, c.pattern, r[k])) return 1;
            const AgentRun& a = r[k];
            long long total = 0;
            double first = 0;
            for (const Req& q : a.all) total += static_cast<long long>(q.ids.size()), first += q.first_ms;
            read[k] = tokens_read(a.all);
            std::printf("  %-24s %2zu requests, %6lld of %6lld prompt tokens read (%lld new), first token after %5.1f ms on average, %2lld copies or forks, "
                        "%2lld conversations given up, %2d kept at the end, %.1f s\n",
                        names[k], a.all.size(), read[k], total, tokens_new(a.all), first / static_cast<double>(a.all.size()),
                        static_cast<long long>(a.cache.forks), static_cast<long long>(a.cache.evictions), a.cache.conversations, a.ms / 1000);
            bool same = a.all.size() == r[0].all.size();
            for (size_t q = 0; same && q < a.all.size(); ++q) same = a.all[q].out == r[0].all[q].out;
            if (k > 0) check(same, std::format("{}: the same replies", names[k]));
        }
        if (c.pattern == kOne) check(read[1] == read[0], "one conversation reads as many tokens");
        else check(read[1] < read[0] + read[0] / 20, "shared, no more tokens read (5 % allowed: a fork starts at the last snapshot there when it comes)");
    }
    std::printf("%s\n", check.ok ? "OK" : "FAILED");
    return check.ok ? 0 : 1;
}

int run(int argc, char** argv) {
    nano::EngineOptions o;
    o.end_block = 4;   // block 3 is the first DSA block
    o.slots = 3;
    o.prompt_chunk = 512;
    o.snapshots = 3;
    o.snap_stride = 1024;
    o.mtp = 2;
    o.kv_share = 0;
    bool share = false, agent = false;
    uint32_t seed = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--share") share = true;
        if (a == "--agents") agent = true;
        if (i + 1 == argc) break;
        if (a == "--models") o.model_dir = argv[++i];
        else if (a == "--blocks") o.end_block = std::atoi(argv[++i]);
        else if (a == "--mtp") o.mtp = std::atoi(argv[++i]);
        else if (a == "--mtp-hot") o.mtp_hot = std::atoi(argv[++i]);
        else if (a == "--kv8") o.kv8 = std::atoi(argv[++i]) != 0;
        else if (a == "--copy") o.copy = std::atoi(argv[++i]);
        else if (a == "--seed") seed = static_cast<uint32_t>(std::atoi(argv[++i]));
    }
    if (share) return share_run(o, seed);
    if (agent) return agents_run(o);
    // R: the rows one chunk holds of a layer's K|V; the context asked for: 4 R (whole 1,024s)
    nano::ForwardOptions fo;
    fo.kv8 = o.kv8, fo.mtp = o.mtp, fo.slots = o.slots;
    const int R = static_cast<int>(nano::KvPool::kChunk / nano::Forward::kv_layout(fo).row_bytes[0]);
    const int ctx = (4 * R + 1023) / 1024 * 1024;
    o.max_context = ctx;
    fo.max_context = ctx;
    const nano::KvPool::Layout L = nano::Forward::kv_layout(fo);
    const size_t whole = nano::KvPool::chunks_for(L, ctx) * static_cast<size_t>(o.slots), tight = nano::KvPool::chunks_for(L, 3 * R);
    std::printf("blocks 0..%d and the head, %d slots, mtp %d, copy %d, %s caches: R = %d rows, context %d; pools of %zu chunks "
                "(every slot's context) and %zu (3 R rows)\n",
                o.end_block - 1, o.slots, o.mtp, o.copy, o.kv8 ? "kv8" : "bf16", R, ctx, whole, tight);

    Sampling greedy;
    greedy.temperature = 0.0f;
    Sampling sp;
    sp.temperature = 1.0f, sp.top_p = 0.95f, sp.top_k = 20, sp.seed = 11;
    const auto at = [R](double f) { return static_cast<int>(f * R); };
    Req A{"A (1.5 R, greedy)", prompt(1, at(1.5)), greedy, 16, 2};
    Req B{"B (R, sampled)", prompt(2, R), sp, 16, 2};
    Req C{"C (A's next turn)", {}, greedy, 16, 2};
    Req T1{"three at once 1 (0.5 R, greedy)", prompt(3, at(0.5)), greedy, 16, 2};
    Req T2{"three at once 2 (0.8 R, sampled)", prompt(4, at(0.8)), sp, 16, 2};
    Req T3{"three at once 3 (1.1 R, greedy)", prompt(5, at(1.1)), greedy, 16, 2};
    Req G{"long (2.9 R)", prompt(6, at(2.9)), greedy, 16, 2};
    Req X{"X (2.4 R)", prompt(7, at(2.4)), greedy, 16, 2};
    Req Y{"Y (1.4 R, beside X)", prompt(8, at(1.4)), greedy, 16, 2};
    Req W1{"writer 1 (0.8 R + 0.5 R)", prompt(9, at(0.8)), greedy, at(0.5), -1};
    Req W2{"writer 2 (0.8 R + 0.5 R, sampled)", prompt(10, at(0.8)), sp, at(0.5), -1};
    const std::vector<int32_t> more = prompt(12, 40);

    bool ok = true;
    auto check = [&](bool c, const std::string& what) {
        std::printf("%s %s\n", c ? "ok  " : "FAIL", what.c_str());
        ok = ok && c;
    };

    // 1. The reference: no pool
    std::vector<Req> ref;
    {
        const auto t0 = Clock::now();
        auto e = nano::open_engine(o);
        if (!e) return std::printf("FAIL open (no pool): %s\n", e.error().message.c_str()), 1;
        Engine& E = **e;
        if (!run_all(E, {&A}) || !run_all(E, {&B})) return 1;
        C.ids = A.ids;
        C.ids.insert(C.ids.end(), A.out.begin(), A.out.end());
        C.ids.insert(C.ids.end(), more.begin(), more.end());
        if (!run_all(E, {&C}) || !run_all(E, {&T1, &T2, &T3}) || !run_all(E, {&G}) || !run_all(E, {&X, &Y}) || !run_all(E, {&W1, &W2}, 150))
            return 1;
        for (const Req* r : {&A, &B, &C, &T1, &T2, &T3, &G, &X, &Y, &W1, &W2}) ref.push_back(*r);
        std::printf("reference (no pool) in %.1f s: A cached %d of %d, C cached %d of %d (A's next turn); X, Y at once: Y done %s X\n",
                    std::chrono::duration<double>(Clock::now() - t0).count(), A.fin.cached_tokens, A.fin.prompt_tokens,
                    C.fin.cached_tokens, C.fin.prompt_tokens, Y.done_at < X.done_at ? "before" : "after");
        check(C.fin.cached_tokens > 0, "reference: the next turn reads from the cache");
        for (const Req& r : ref)
            if (r.fin.reason == FinishReason::error) check(false, "reference request " + r.name + " ended with an error");
    }
    auto same = [&](const Req& r, const Req& f, const std::string& where, bool cached) {
        const bool t = r.out == f.out, lp = same_infos(r.infos, f.infos, r.infos.size()) && r.infos.size() == f.infos.size();
        const bool c = !cached || r.fin.cached_tokens == f.fin.cached_tokens;
        check(t && lp && c && r.fin.reason == f.fin.reason,
              std::format("{}: {}: {} tokens{}, logprob bits{}{} ({}, cached {} / reference {})", where, r.name, r.out.size(),
                          t ? " the same" : " DIFFER", lp ? " the same" : " DIFFER", cached ? (c ? ", cached tokens the same" : ", cached tokens DIFFER") : "",
                          reason(r.fin.reason), r.fin.cached_tokens, f.fin.cached_tokens));
    };
    auto fresh = [](Req r) {
        r.out.clear(), r.infos.clear(), r.fin = Finish{};
        return r;
    };

    // 2. A pool that holds every slot's context: everything as without it
    {
        nano::EngineOptions p = o;
        p.kv_pool = true;
        p.test_kv_pool = whole * nano::KvPool::kChunk;
        auto e = nano::open_engine(p);
        if (!e) return std::printf("FAIL open (whole pool): %s\n", e.error().message.c_str()), 1;
        Engine& E = **e;
        check(E.status().n_ctx == ctx, std::format("whole pool: n_ctx {} (asked {})", E.status().n_ctx, ctx));
        std::vector<Req> r;
        for (size_t k = 0; k < 6; ++k) r.push_back(fresh(ref[k]));
        if (!run_all(E, {&r[0]}) || !run_all(E, {&r[1]}) || !run_all(E, {&r[2]}) || !run_all(E, {&r[3], &r[4], &r[5]})) return 1;
        for (size_t k = 0; k < 6; ++k) same(r[k], ref[k], "whole pool", true);
        check(settled(E).cache.evictions_pages == 0, "whole pool: no conversation gave its memory back");
    }

    // 3. A pool of 3 R rows
    {
        nano::EngineOptions p = o;
        p.kv_pool = true;
        p.test_kv_pool = tight * nano::KvPool::kChunk;
        auto e = nano::open_engine(p);
        if (!e) return std::printf("FAIL open (pool of 3 R): %s\n", e.error().message.c_str()), 1;
        Engine& E = **e;
        const int n_ctx = E.status().n_ctx;
        check(n_ctx >= 3 * R && n_ctx < ctx, std::format("pool of 3 R: n_ctx {} (3 R = {}, asked {})", n_ctx, 3 * R, ctx));
        std::vector<Req> r;
        for (const Req& f : ref) r.push_back(fresh(f));
        // A, then B (A's conversation gives its memory back), then A's next turn (read anew), then the long one
        if (!run_all(E, {&r[0]}) || !run_all(E, {&r[1]}) || !run_all(E, {&r[2]}) || !run_all(E, {&r[6]})) return 1;
        same(r[0], ref[0], "pool of 3 R", true);
        same(r[1], ref[1], "pool of 3 R", false);
        same(r[2], ref[2], "pool of 3 R, A's conversation evicted", false);
        same(r[6], ref[6], std::format("pool of 3 R, {} rows in one request (a fixed split: {})", r[6].ids.size() + r[6].out.size(), n_ctx / 3), false);
        const StatusSnapshot s1 = settled(E);
        check(s1.cache.evictions_pages >= 2, std::format("pool of 3 R: idle conversations gave their memory back ({})", s1.cache.evictions_pages));
        // X and Y at once: Y waits for X's memory
        if (!run_all(E, {&r[7], &r[8]})) return 1;
        same(r[7], ref[7], "pool of 3 R", false);
        same(r[8], ref[8], "pool of 3 R", false);
        check(r[8].done_at > r[7].done_at, "pool of 3 R: Y (shorter) waited for X's memory and finished after it");
        // two writers that outgrow the pool
        if (!run_all(E, {&r[9], &r[10]}, 150)) return 1;
        int cut = -1, whole_n = 0;
        for (int k = 9; k <= 10; ++k) {
            const Req& w = r[static_cast<size_t>(k)];
            const Req& f = ref[static_cast<size_t>(k)];
            const bool prefix = w.out.size() <= f.out.size() && std::equal(w.out.begin(), w.out.end(), f.out.begin());
            std::printf("  %s: %zu of %d tokens, %s; %s the reference's\n", w.name.c_str(), w.out.size(), w.max_tokens, reason(w.fin.reason),
                        prefix ? (w.out.size() == f.out.size() ? "all" : "the first ones of") : "NOT");
            if (!prefix || w.fin.reason == FinishReason::error) cut = -2;
            else if (w.out.size() < f.out.size()) cut = cut == -1 ? k : -2;
            else ++whole_n;
        }
        if (!o.kv8)
            check(cut >= 9 && whole_n == 1 && r[static_cast<size_t>(cut)].fin.reason == FinishReason::length,
                  "pool of 3 R, two writers outgrow it: one ends early with length (the reference's first tokens), the other writes all");
        else
            check(cut != -2 && whole_n >= 1 && (cut < 9 || r[static_cast<size_t>(cut)].fin.reason == FinishReason::length),
                  std::format("pool of 3 R, two writers (kv8: {}): the reference's tokens, at least one all of them",
                              cut >= 9 ? "one ended early with length" : "they did not race"));
        // a prompt longer than the pool holds
        {
            TestSink s;
            RequestSpec q;
            q.ids = prompt(13, n_ctx + 8);
            q.max_tokens = 4;
            auto id = E.submit(q, &s);
            check(!id, std::format("pool of 3 R: a prompt of {} tokens is refused ({})", q.ids.size(), id ? "accepted" : id.error().message));
            if (id) s.wait(60);
        }
        std::printf("pool of 3 R: evictions %lld\n", static_cast<long long>(settled(E).cache.evictions_pages));
    }
    std::printf("%s\n", ok ? "OK" : "FAILED");
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) { return run(argc, argv); }
