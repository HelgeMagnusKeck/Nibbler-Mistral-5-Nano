// cache_test.cpp - nano_cache_test: the Nano engine's conversation cache (engine.h) on a truncated model (blocks 0-1
// and the head, 3 slots, prompt chunks of 8). An engine with the cache off reads every prompt from position 0 and gives
// the reference tokens; the cached engine must give exactly them (greedy) while reading less, and report what it took
// from the cache (Finish::cached_tokens, Progress::cached):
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
//   L1 D + qa                       fresh; snapshots at 32, 64, 96, 128 and 152 (the last chunk), thinned to 32 64 96 152
//   L2 D + qb                       the stride snapshot at 96; the fork point 150 (where L2 leaves L1) kept, 128 thinned
//   L3 D + qc                       the fork point: 150
//   L4 D edited at 70 + qa          the mid-read snapshot at 64 (kept by the spread thinning; root + newest would keep 32)
//   L5 D edited at 70 and 120 + qa  L4's stride snapshot at 96, the fork point at 120
// These sections run the earlier slot choice (slot_keep 0, the most reused tokens). Then the default choice
// (slot_pick.h; stride 32, 4 snapshots):
//   L1 D + qa                       fresh
//   K2 D edited at 40 + qb          another conversation sharing 40 ids: an empty slot, cached 0 (not L1's for 32)
//   K3 L1 + its answer + n1         L1's slot, its own state
//   K4 K3 edited at 70              a new version of K3 (the same last 64 ids): K3's slot from a snapshot below 70
//   no evictions
// --mtp N: the cached engines with MTP rounds (the head's cache follows; the references stay those without MTP), their
// drafts replaced by the reference tokens with every fifth wrong, so rounds keep several rows and stop inside a window.
// The head's own drafts (before that) must equal those of an MTP engine without cache: its cache resumed exactly.
// Run: pwsh -File tools\gpu.ps1 -TimeoutSec 120 build\nanoeng\bin\nano_cache_test.exe [--models dir] [--mtp N]
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <mutex>
#include <string>
#include <vector>

#include "src/nano/engine.h"

namespace {

using namespace fp4;

class TestSink final : public Sink {
public:
    void progress(const Progress& p) override {
        std::lock_guard lock(mu_);
        if (calls++ == 0) first = p;
        last = p;
    }
    void tokens(std::span<const int32_t> ids, std::span<const TokenInfo>) override {
        std::lock_guard lock(mu_);
        out.insert(out.end(), ids.begin(), ids.end());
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
    Progress first, last;
    int calls = 0;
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
};

struct Got {
    std::vector<int32_t> out;
    Finish fin;
    Progress first, last;
    int calls = 0;
};

bool ask(Engine& E, const Req& q, Got& g) {
    TestSink sink;
    RequestSpec r;
    r.ids = q.ids;
    r.sampling.temperature = 0.0f;
    r.max_tokens = 10;
    r.cache_salt = q.salt;
    auto id = E.submit(r, &sink);
    if (!id) return std::printf("FAIL submit %s: %s\n", q.name, id.error().message.c_str()), false;
    if (!sink.wait(60)) return std::printf("FAIL %s did not finish\n", q.name), false;
    if (sink.fin.reason == FinishReason::error) return std::printf("FAIL %s: %s\n", q.name, sink.fin.error ? sink.fin.error : "error"), false;
    g.out = sink.out, g.fin = sink.fin, g.first = sink.first, g.last = sink.last, g.calls = sink.calls;
    return true;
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

int failures = 0, checks = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) ++failures;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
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

int run(int argc, char** argv) {
    nano::EngineOptions o;
    o.max_context = 256;
    o.prompt_chunk = 8;
    o.end_block = 2;
    o.slots = 3;
    // the sections up to the long read check resumes under the earlier slot choice (the most reused tokens: C, D and L4
    // take a slot whose conversation goes on far past the shared part); the slot choice section checks the default
    o.slot_keep = 0;
    int mtp = 0;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--models") o.model_dir = argv[++i];
        else if (std::string(argv[i]) == "--mtp") mtp = std::atoi(argv[++i]);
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
    const std::vector<int32_t> n1 = {1500, 2501, 3502, 4503, 5504, 6505}, n2 = {7106, 8107, 9108, 1109, 2110, 3111},
                               n3 = {4212, 5213, 6214, 7215, 8216, 9217}, n4 = {1318, 2319, 3320, 4321, 5322, 6323, 7324, 8325},
                               other = {1, 36, 9999, 8888, 7777, 6666, 5555, 4444, 3333, 37, 3, 2222};
    std::vector<Req> reqs;
    std::vector<Got> ref;
    {   // references: the cache off, every prompt read from 0; the later prompts are built from the earlier answers
        nano::EngineOptions r = o;
        r.cache = false;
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
    if (mtp > 0) {   // the head's drafts with every prompt read from 0
        nano::EngineOptions r = o;
        r.cache = false;
        auto e = nano::open_engine(r);
        if (!e) return std::printf("FAIL open (mtp, cache off): %s\n", e.error().message.c_str()), 1;
        for (size_t k = 0; k < reqs.size(); ++k) {
            Got g;
            g_oracle = &ref[k].out, g_record = &dref[k];
            if (!ask(**e, reqs[k], g)) return 1;
            if (g.out != ref[k].out) return std::printf("FAIL %s: MTP without cache wrote other tokens\n", reqs[k].name), 1;
        }
        g_record = nullptr;
    }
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
            check(g.out == ref[static_cast<size_t>(k)].out,
                  std::format("{} ({} ids{}): the tokens of a fresh read", q.name, T, q.salt.empty() ? "" : ", salted"));
            check(g.fin.cached_tokens == expect[k] && g.first.cached == expect[k] && g.last.processed == T && g.last.total == T,
                  std::format("{}: {} tokens from the cache (expected {}), progress cached {} .. processed {} of {}, slot {}", q.name,
                              g.fin.cached_tokens, expect[k], g.first.cached, g.last.processed, g.last.total, g.fin.slot));
            if (k == 3) slot_d = g.fin.slot;
            if (k == 4) check(g.fin.slot != slot_d, std::format("E (another prompt) in an empty slot ({}), not D's ({})", g.fin.slot, slot_d));
            if (k == 5) check(g.fin.slot == slot_d, std::format("F (D's conversation) in D's slot ({})", g.fin.slot));
        }
        if (!divergence_section(E)) return 1;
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
        check(g.out == ref[0].out && g.fin.cached_tokens == 0, "stride 8: A, fresh, its tokens");
        g_oracle = mtp > 0 ? &ref[7].out : nullptr;
        g_record = mtp > 0 ? &drafts[7] : nullptr;
        if (!ask(E, reqs[7], g)) return 1;
        if (mtp > 0) check(drafts[7] == dref[7], std::format("stride 8: X: the head's {} drafts equal those without cache", drafts[7].size()));
        check(g.out == ref[7].out, std::format("stride 8: X ({} ids, leaves A at 12): the tokens of a fresh read", reqs[7].ids.size()));
        check(g.fin.cached_tokens == 8, std::format("stride 8: X resumed from the snapshot at 8 ({} cached)", g.fin.cached_tokens));
    }
    {   // snapshots along a long read: resumes from mid-read, fork and thinned snapshots give the tokens of a fresh read
        nano::EngineOptions s = o;
        s.snap_stride = 32;
        s.snapshots = 4;
        auto e = nano::open_engine(s);
        if (!e) return std::printf("FAIL open (stride 32, 4 snapshots): %s\n", e.error().message.c_str()), 1;
        Engine& E = **e;
        const int expect[] = {0, 96, 150, 64, 96};
        const char* why[] = {"fresh", "the stride snapshot at 96", "the fork point 150 that L2 kept", "the mid-read snapshot at 64",
                             "the stride snapshot at 96"};
        for (int k = 0; k < 5; ++k) {
            const size_t q = 8 + static_cast<size_t>(k);
            Got g;
            g_oracle = mtp > 0 ? &ref[q].out : nullptr;
            g_record = mtp > 0 ? &drafts[q] : nullptr;
            if (!ask(E, reqs[q], g)) return 1;
            if (mtp > 0) check(drafts[q] == dref[q], std::format("long read: {}: the head's {} drafts equal those without cache", reqs[q].name, drafts[q].size()));
            check(g.out == ref[q].out, std::format("long read: {} ({} ids): the tokens of a fresh read", reqs[q].name, reqs[q].ids.size()));
            check(g.fin.cached_tokens == expect[k],
                  std::format("long read: {}: {} tokens from the cache (expected {}: {})", reqs[q].name, g.fin.cached_tokens, expect[k], why[k]));
        }
        const CacheStatus c = E.status().cache;
        check(c.snapshots_thinned >= 3, std::format("long read: {} snapshots taken, {} thinned", c.snapshots_taken, c.snapshots_thinned));
    }
    {   // the slot choice (slot_pick.h, keep 4): another conversation behind a shared part takes an empty slot instead of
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
            check(g[k].out == ref[q].out, std::format("slot choice: {} ({} ids): the tokens of a fresh read", reqs[q].name, reqs[q].ids.size()));
        }
        check(g[0].fin.cached_tokens == 0, std::format("slot choice: L1 (document + qa) fresh in slot {}", g[0].fin.slot));
        check(g[1].fin.cached_tokens == 0 && g[1].fin.slot != g[0].fin.slot,
              std::format("slot choice: K2 (shares 40 ids, then its own) in an empty slot ({}, cached {}), not L1's: the earlier rule took L1's for 32",
                          g[1].fin.slot, g[1].fin.cached_tokens));
        const int l1_len = static_cast<int>(reqs[8].ids.size() + ref[8].out.size()) - 1;
        check(g[2].fin.cached_tokens == l1_len && g[2].fin.slot == g[0].fin.slot,
              std::format("slot choice: K3 (L1 goes on) in L1's slot ({}) from its own state: {} cached (expected {})", g[2].fin.slot,
                          g[2].fin.cached_tokens, l1_len));
        check(g[3].fin.cached_tokens > 0 && g[3].fin.slot == g[0].fin.slot,
              std::format("slot choice: K4 (K3 edited at 70, the same end) takes K3's slot ({}), {} cached", g[3].fin.slot, g[3].fin.cached_tokens));
        const CacheStatus c = E.status().cache;
        check(c.evictions == 0 && c.evictions_branched == 0,
              std::format("slot choice: {} evictions, {} of conversations cut behind a shared part", c.evictions, c.evictions_branched));
    }
    g_oracle = nullptr, g_record = nullptr;
    if (mtp > 0) std::printf("mtp %d: %d draft rounds with oracle drafts\n", mtp, g_oracle_calls);
    std::printf("%s: %d checks, %d failed\n", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) { return run(argc, argv); }
