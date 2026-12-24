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
// Exit 0/1.
// Run: pwsh -File tools\gpu.ps1 -TimeoutSec 180 build\<build>\bin\nano_pool_test.exe [--models dir] [--blocks 4] [--mtp 2]
//      [--mtp-hot K] [--kv8 0|1] [--copy N]
#include <algorithm>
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
    void progress(const Progress&) override {}
    void tokens(std::span<const int32_t> ids, std::span<const TokenInfo> info) override {
        std::lock_guard lock(mu_);
        out.insert(out.end(), ids.begin(), ids.end());
        infos.insert(infos.end(), info.begin(), info.end());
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
    std::vector<int32_t> out;
    std::vector<TokenInfo> infos;
    Finish fin;
    Clock::time_point done_at;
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

// Runs the requests at once (submitted together, each in its own slot); false: one did not finish.
bool run_all(Engine& E, std::vector<Req*> rs, int seconds = 90) {
    std::vector<TestSink> sinks(rs.size());
    for (size_t k = 0; k < rs.size(); ++k) {
        RequestSpec r;
        r.ids = rs[k]->ids;
        r.sampling = rs[k]->sampling;
        r.max_tokens = rs[k]->max_tokens;
        r.top_logprobs = rs[k]->top_lp;
        auto id = E.submit(r, &sinks[k]);
        if (!id) return std::printf("FAIL %s: submit: %s\n", rs[k]->name.c_str(), id.error().message.c_str()), false;
    }
    for (size_t k = 0; k < rs.size(); ++k) {
        if (!sinks[k].wait(seconds)) return std::printf("FAIL %s did not finish\n", rs[k]->name.c_str()), false;
        rs[k]->out = sinks[k].out, rs[k]->infos = sinks[k].infos, rs[k]->fin = sinks[k].fin, rs[k]->done_at = sinks[k].done_at;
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

int run(int argc, char** argv) {
    nano::EngineOptions o;
    o.end_block = 4;   // block 3 is the first DSA block
    o.slots = 3;
    o.prompt_chunk = 512;
    o.snapshots = 3;
    o.snap_stride = 1024;
    o.mtp = 2;
    for (int i = 1; i + 1 < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--models") o.model_dir = argv[++i];
        else if (a == "--blocks") o.end_block = std::atoi(argv[++i]);
        else if (a == "--mtp") o.mtp = std::atoi(argv[++i]);
        else if (a == "--mtp-hot") o.mtp_hot = std::atoi(argv[++i]);
        else if (a == "--kv8") o.kv8 = std::atoi(argv[++i]) != 0;
        else if (a == "--copy") o.copy = std::atoi(argv[++i]);
    }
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
