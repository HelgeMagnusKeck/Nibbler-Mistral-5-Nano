// setup_test.cpp - nano_setup_test (lever 88): the Nano engine's per-request setup on the host. Checks that the copy
// index a slot keeps and takes back to a new prompt (CopyIndex::start) is the index built anew (the same text, places
// and keys) and answers as the engine's index before lever 88 did (find / propose along a written reply), over
// conversations of real tokens: next turns, replies spelled anew, predictions, edits, retries, pictures, another
// conversation taking the slot; that shared_prefix is the element loop. Then times each piece of the setup the way
// before and after lever 88 (slot choice and cache match, the divergence note, the history, the copy index, the hot
// set's walk, the index's teardown at the previous request's end) at 2K / 14K / 64K / 128K prompt tokens, for a cold
// prompt and for a conversation's next turn (200 tokens of reply + 200 new). The engine's loops are modelled here
// (engine.cpp pick_for, best_copy, note_divergence, start_slot; forward.cpp hot_note), the index is the engine's own.
// Run: build\<name>\bin\nano_setup_test.exe [--model-dir D:\Models\Mistral-5-Nano-95B-A7B-Preview] [--repo <dir>]
//      [--reps 7] [--checks-only]   (no GPU; the tokenizer turns the repo's sources into token streams)
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "src/nano/copy_index.h"
#include "src/nano/slot_pick.h"
#include "src/server/engine_api.h"
#include "src/text/tokenizer.h"

namespace {

using fp4::nano::CopyIndex;
using fp4::nano::shared_prefix;
namespace tk = fp4::text::tekken;
using Clock = std::chrono::steady_clock;

int failures = 0;
long long checks = 0;

void expect(bool ok, const char* what, long long a = 0, long long b = 0) {
    ++checks;
    if (ok) return;
    if (++failures <= 20) std::printf("FAIL %s (%lld / %lld)\n", what, a, b);
}

constexpr int32_t kVocab = 262144;
int32_t as_token(int32_t id) { return id >= kVocab || id < 0 ? tk::kImg : id; }

// The engine's copy index before lever 88 (engine.cpp, 75d82cc), the oracle: a fresh one per request.
class OldCopyIndex {
public:
    static constexpr int kGram = 3, kMaxMatch = 64, kTries = 256;
    void push(int32_t t) {
        const int32_t i = static_cast<int32_t>(seq_.size());
        seq_.push_back(t);
        int32_t before = -1;
        if (i >= kGram - 1) {
            auto [it, fresh] = last_.try_emplace(key(i), i);
            if (!fresh) before = it->second, it->second = i;
        }
        prev_.push_back(before);
    }
    CopyIndex::Match find() const {
        CopyIndex::Match m;
        const int n = static_cast<int>(seq_.size());
        if (n < kGram) return m;
        int tries = kTries;
        for (int j = prev_[static_cast<size_t>(n - 1)]; j >= 0 && tries > 0; j = prev_[static_cast<size_t>(j)], --tries) {
            int L = kGram;
            while (L < kMaxMatch && j - L >= 0 && seq_[static_cast<size_t>(j - L)] == seq_[static_cast<size_t>(n - 1 - L)]) ++L;
            if (L > m.length) m.length = L, m.end = j;
            if (L >= kMaxMatch) break;
        }
        return m;
    }
    void propose(const CopyIndex::Match& m, int k, int32_t* out) const {
        const int n = static_cast<int>(seq_.size()), period = n - 1 - m.end;
        for (int q = 0; q < k; ++q) {
            int idx = m.end + 1 + q;
            while (idx >= n) idx -= period;
            out[q] = seq_[static_cast<size_t>(idx)];
        }
    }

private:
    uint64_t key(int32_t i) const {
        return (static_cast<uint64_t>(static_cast<uint32_t>(seq_[static_cast<size_t>(i - 2)])) << 40) ^
               (static_cast<uint64_t>(static_cast<uint32_t>(seq_[static_cast<size_t>(i - 1)])) << 20) ^ static_cast<uint32_t>(seq_[static_cast<size_t>(i)]);
    }
    std::vector<int32_t> seq_, prev_;
    std::unordered_map<uint64_t, int32_t> last_;
};

size_t loop_prefix(std::span<const int32_t> a, std::span<const int32_t> b) {
    const size_t lim = std::min(a.size(), b.size());
    size_t m = 0;
    while (m < lim && a[m] == b[m]) ++m;
    return m;
}

// ------------------------------------------------------------------------------------------------ token streams

std::vector<int32_t> corpus(const fp4::text::Tokenizer& tok, const std::string& repo, size_t want) {
    std::vector<std::filesystem::path> files;
    for (const char* sub : {"src", "docs", "tests"}) {
        std::error_code ec;
        for (auto it = std::filesystem::recursive_directory_iterator(std::filesystem::path(repo) / sub, ec);
             it != std::filesystem::recursive_directory_iterator(); it.increment(ec)) {
            if (ec) break;
            const std::string ext = it->path().extension().string();
            if (it->is_regular_file() && (ext == ".cpp" || ext == ".h" || ext == ".cu" || ext == ".md")) files.push_back(it->path());
        }
    }
    std::sort(files.begin(), files.end());
    std::vector<int32_t> ids;
    for (const auto& f : files) {
        std::ifstream in(f, std::ios::binary);
        std::stringstream ss;
        ss << in.rdbuf();
        tok.encode("===== " + f.filename().string() + " =====\n" + ss.str() + "\n", ids);
        if (ids.size() >= want) break;
    }
    return ids;
}

// ------------------------------------------------------------------------------------------------ checks

void check_prefix() {
    std::mt19937 rng(88);
    for (int t = 0; t < 4000; ++t) {
        const size_t n = rng() % 3000, cut = rng() % (n + 1);
        std::vector<int32_t> a(n);
        for (auto& x : a) x = static_cast<int32_t>(rng() % 50);
        std::vector<int32_t> b = a;
        if (t % 3 == 0 && cut < n) b[cut] ^= 1;   // a difference at cut
        if (t % 3 == 1) b.resize(cut);            // a prefix
        if (t % 5 == 0) b.push_back(7);
        expect(shared_prefix(a, b) == loop_prefix(a, b), "shared_prefix", static_cast<long long>(shared_prefix(a, b)), static_cast<long long>(loop_prefix(a, b)));
    }
    // differences right around the block edges
    std::vector<int32_t> a(2048, 5);
    for (size_t at : {0u, 1u, 255u, 256u, 257u, 511u, 512u, 513u, 1023u, 1024u, 2047u}) {
        std::vector<int32_t> b = a;
        b[at] = 6;
        expect(shared_prefix(a, b) == at, "shared_prefix at a block edge", static_cast<long long>(shared_prefix(a, b)), static_cast<long long>(at));
    }
    expect(shared_prefix(a, a) == a.size(), "shared_prefix of equal ones");
    expect(shared_prefix({}, a) == 0, "shared_prefix of an empty one");
}

// One slot's requests: the kept index (start + prediction + written tokens, as the engine feeds it) against one built anew
// and against the old index, for every request.
struct IndexCheck {
    CopyIndex kept;
    long long kept_tokens = 0, cleared = 0, requests = 0;

    void request(const std::vector<int32_t>& prompt, const std::vector<int32_t>& prediction, const std::vector<int32_t>& reply) {
        ++requests;
        const int had = kept.size();
        const int k = kept.start(prompt, as_token);
        kept_tokens += k;
        cleared += k == 0 && had > 0;
        for (int32_t t : prediction) kept.push(t);
        CopyIndex fresh;
        OldCopyIndex old;
        for (int32_t t : prompt) fresh.push(as_token(t)), old.push(as_token(t));
        for (int32_t t : prediction) fresh.push(t), old.push(t);
        expect(kept.same_as(fresh), "the kept index equals one built anew", requests, k);
        // the written reply: every step's lookup and proposal as the old index gives them
        for (int32_t t : reply) {
            const CopyIndex::Match a = kept.find(), b = old.find();
            expect(a.length == b.length && a.end == b.end, "find", a.length, b.length);
            if (a.length >= CopyIndex::kGram && b.length >= CopyIndex::kGram) {
                int32_t pa[32], pb[32];
                kept.propose(a, 32, pa), old.propose(b, 32, pb);
                expect(std::equal(pa, pa + 32, pb), "propose");
            }
            kept.push(t), old.push(t), fresh.push(t);
        }
        expect(kept.same_as(fresh), "the kept index after the reply", requests);
    }
};

void check_index(const std::vector<int32_t>& C) {
    auto part = [&](size_t at, size_t n) { return std::vector<int32_t>(C.begin() + static_cast<ptrdiff_t>(at), C.begin() + static_cast<ptrdiff_t>(at + n)); };
    auto cat = [](std::vector<int32_t> a, const std::vector<int32_t>& b) { return a.insert(a.end(), b.begin(), b.end()), a; };
    std::vector<int32_t> sys = {tk::kBos, tk::kSystem};
    sys = cat(sys, part(0, 600));
    sys.push_back(tk::kSystemEnd);
    // a reply that copies a stretch of its prompt (so the lookups find places), then text of its own
    auto reply_of = [&](const std::vector<int32_t>& prompt, size_t own) {
        std::vector<int32_t> r = {tk::kThink};
        r = cat(r, part(own, 40));
        r.push_back(tk::kThinkEnd);
        const size_t from = prompt.size() / 3;
        r.insert(r.end(), prompt.begin() + static_cast<ptrdiff_t>(from), prompt.begin() + static_cast<ptrdiff_t>(std::min(prompt.size(), from + 120)));
        return cat(r, part(own + 40, 60));
    };
    auto turn = [&](const std::vector<int32_t>& prompt, const std::vector<int32_t>& reply, size_t user, size_t n) {
        std::vector<int32_t> p = cat(prompt, reply);
        p.push_back(tk::kEos);
        p.push_back(tk::kInst);
        p = cat(p, part(user, n));
        p.push_back(tk::kInstEnd);
        return p;
    };
    IndexCheck s;
    // a conversation: each turn continues the last one's prompt and reply (the reply's last token is not fed: the
    // engine's cached ids stop before it, the index has it)
    std::vector<int32_t> p = cat(sys, {tk::kInst});
    p = cat(p, part(1000, 3000));
    p.push_back(tk::kInstEnd);
    size_t at = 20000;
    for (int k = 0; k < 6; ++k) {
        const std::vector<int32_t> r = reply_of(p, at);
        s.request(p, {}, r);
        p = turn(p, r, at + 200, 150 + 50 * static_cast<size_t>(k));
        at += 500;
    }
    // the client spells the last reply anew (its thinking dropped): the index goes back to where that reply began
    {
        const std::vector<int32_t> r = reply_of(p, at);
        s.request(p, {}, r);
        std::vector<int32_t> r2(r.begin() + 42, r.end());   // [THINK] ... [/THINK] left out
        p = turn(p, r2, at + 300, 120);
        at += 500;
    }
    // a prediction after the prompt (a rewrite with the file as prediction), then the next turn
    {
        const std::vector<int32_t> pred = part(1500, 400);
        const std::vector<int32_t> r = reply_of(p, at);
        s.request(p, pred, r);
        p = turn(p, r, at + 300, 100);
        at += 500;
        s.request(p, part(2000, 50), reply_of(p, at));
        at += 500;
    }
    // a retry (the same prompt again), a prefix of it (an earlier turn again), an exact repeat of that
    s.request(p, {}, reply_of(p, at)), at += 500;
    const std::vector<int32_t> early(p.begin(), p.begin() + static_cast<ptrdiff_t>(p.size() * 3 / 4));
    s.request(early, {}, reply_of(early, at)), at += 500;
    s.request(early, {}, reply_of(early, at)), at += 500;
    // an edit at 60 % (kept up to it) and one at 10 % (most of the index is past it: cleared)
    for (const double f : {0.6, 0.1}) {
        std::vector<int32_t> e = p;
        e[static_cast<size_t>(static_cast<double>(e.size()) * f)] ^= 1;
        s.request(e, {}, reply_of(e, at));
        at += 500;
    }
    // pictures: rows as picture keys (the index holds [IMG] for them), in the shared part and in the new one
    {
        std::vector<int32_t> q = cat(sys, {tk::kInst});
        for (int r = 0; r < 64; ++r) q.push_back(0x40000000 | (r * 7919));
        q = cat(q, part(5000, 500));
        q.push_back(tk::kInstEnd);
        s.request(q, {}, reply_of(q, at));
        std::vector<int32_t> q2 = q;
        for (int r = 0; r < 32; ++r) q2.push_back(0x40000000 | (r * 104729));
        q2 = turn(q2, reply_of(q, at), at + 100, 80);
        s.request(q2, {}, reply_of(q2, at + 1000));
        // the same picture positions holding other keys (another picture): the same index, kept whole
        std::vector<int32_t> q3 = q2;
        for (size_t r = 0; r < q3.size(); ++r)
            if (q3[r] >= kVocab) q3[r] ^= 0x1234;
        s.request(q3, {}, reply_of(q3, at + 2000));
        at += 3000;
    }
    // another conversation behind the same system prompt takes the slot (shares sys: cleared), then a short one, an
    // empty slot's first request, and a prompt shorter than kGram
    std::vector<int32_t> o = cat(sys, {tk::kInst});
    o = cat(o, part(40000, 8000));
    o.push_back(tk::kInstEnd);
    s.request(o, {}, reply_of(o, at)), at += 500;
    s.request(part(60000, 900), {}, reply_of(part(60000, 900), at)), at += 500;
    s.request({tk::kBos, tk::kInst}, {}, {5000, 5001, 5002, 5000, 5001, 5002, 5000});
    IndexCheck e;
    e.request(o, {}, reply_of(o, at));
    // random edits and continuations over a few hundred requests (short prompts, so it stays quick)
    std::mt19937 rng(8);
    std::vector<int32_t> cur = part(70000, 300);
    for (int k = 0; k < 300; ++k) {
        const uint32_t op = rng() % 6;
        std::vector<int32_t> next;
        if (op <= 2) next = turn(cur, part(80000 + rng() % 50000, 30 + rng() % 60), 90000 + rng() % 50000, 20 + rng() % 80);
        else if (op == 3) next = std::vector<int32_t>(cur.begin(), cur.begin() + static_cast<ptrdiff_t>(rng() % (cur.size() + 1)));
        else if (op == 4) next = cat(std::vector<int32_t>(cur.begin(), cur.begin() + static_cast<ptrdiff_t>(rng() % (cur.size() + 1))), part(100000 + rng() % 50000, 50));
        else next = part(150000 + rng() % 50000, 100 + rng() % 400);
        if (next.size() > 6000) next = part(70000, 300);
        s.request(next, (rng() % 4 == 0) ? part(rng() % 50000, 64) : std::vector<int32_t>{}, part(200000 + rng() % 50000, 16 + rng() % 48));
        cur = next;
    }
    std::printf("copy index: %lld requests in one slot, %lld tokens kept from the slot's index (cleared %lld times), %lld checks, %d failed\n",
                s.requests + e.requests, s.kept_tokens + e.kept_tokens, s.cleared + e.cleared, checks, failures);
}

// ------------------------------------------------------------------------------------------------ timing

// One slot's idle conversation as the engine's Cached holds it, with its snapshots' positions (3 per slot: the system
// head end, a stride point, the tail).
struct SlotModel {
    std::vector<int32_t> ids;
    int prompt = 0;
    int snaps[3] = {-1, -1, -1};
};

// The hot set's ring (forward.cpp hot_put / hot_note) on a set of 32,768 ids (--mtp-hot 32768) with a ring of 1,024.
struct HotModel {
    std::vector<uint8_t> in;
    std::vector<int32_t> ids;
    int ring0 = 0, ring_n = 1024, at = 0;
    explicit HotModel(const std::vector<int32_t>& order) : in(kVocab, 0) {
        for (int32_t id : order)
            if (ids.size() < 32768 && !in[static_cast<size_t>(id)]) in[static_cast<size_t>(id)] = 1, ids.push_back(id);
        for (int32_t id = 0; ids.size() < 32768; ++id)
            if (!in[static_cast<size_t>(id)]) in[static_cast<size_t>(id)] = 1, ids.push_back(id);
        ring0 = at = 32768 - ring_n;
    }
    void put(int32_t id) {
        in[static_cast<size_t>(ids[static_cast<size_t>(at)])] = 0;
        ids[static_cast<size_t>(at)] = id;
        in[static_cast<size_t>(id)] = 1;
        at = at + 1 < ring0 + ring_n ? at + 1 : ring0;
    }
    size_t note(std::span<const int32_t> v) {   // returns how many ids it walked
        const size_t cap = static_cast<size_t>(ring_n / 2);
        std::vector<int32_t> pick;
        size_t walked = 0;
        for (size_t k = v.size(); k-- > 0 && pick.size() < cap;) {
            ++walked;
            const int32_t id = v[k];
            if (id < 0 || id >= kVocab || in[static_cast<size_t>(id)]) continue;
            in[static_cast<size_t>(id)] = 2;
            pick.push_back(id);
        }
        for (size_t k = pick.size(); k-- > 0;) in[static_cast<size_t>(pick[k])] = 0, put(pick[k]);
        return walked;
    }
};

constexpr int32_t kHotOrder[] = {
#include "src/nano/hot_vocab.inc"
};

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// pick_for + best_copy + note_divergence's comparisons for job ids against the slots (engine.cpp), with the element loop
// (before) or shared_prefix (after). Returns a value that depends on the results (kept from the optimizer).
long long cache_match(const std::vector<SlotModel>& slots, const std::vector<int32_t>& ids, bool fast, double& t_pick, double& t_div) {
    auto lcp = [&](const std::vector<int32_t>& a) { return fast ? shared_prefix(a, ids) : loop_prefix(a, ids); };
    long long sink = 0;
    const int T = static_cast<int>(ids.size());
    Clock::time_point t0 = Clock::now();
    // choose_slot: best_copy first (a slot with a snapshot past the best so far), then pick_for for every free slot
    int best_q = 0;
    for (const SlotModel& s : slots) {
        if (s.ids.empty()) continue;
        const int top = std::max({s.snaps[0], s.snaps[1], s.snaps[2]});
        if (top <= best_q) continue;
        const int m = static_cast<int>(lcp(s.ids));
        for (int q : s.snaps)
            if (q >= 1 && q <= m && q <= T - 2 && q > best_q) best_q = q;
    }
    for (const SlotModel& s : slots) {
        if (s.ids.empty()) continue;
        const size_t m = lcp(s.ids);
        const int lost = static_cast<int>(s.ids.size() - m);
        sink += static_cast<long long>(m) + (lost > 0 && fp4::nano::same_ending(s.ids, s.prompt, ids));
    }
    t_pick = ms_since(t0);
    t0 = Clock::now();
    // start_slot's note_divergence: the longest common prefix of every idle conversation, the divergence of the parent
    int parent = -1;
    size_t best = 0;
    for (size_t k = 0; k < slots.size(); ++k) {
        if (slots[k].ids.empty()) continue;
        const size_t m = lcp(slots[k].ids);
        if (m > 0 && m > best) parent = static_cast<int>(k), best = m;
    }
    if (parent >= 0) {
        const fp4::CacheDivergence d = fp4::cache_divergence(slots[static_cast<size_t>(parent)].ids, slots[static_cast<size_t>(parent)].prompt, ids, static_cast<int32_t>(best));
        sink += d.ideal;
    }
    t_div = ms_since(t0);
    return sink + best_q;
}

void timing(const std::vector<int32_t>& C, int reps) {
    auto part = [&](size_t at, size_t n) { return std::vector<int32_t>(C.begin() + static_cast<ptrdiff_t>(at), C.begin() + static_cast<ptrdiff_t>(at + n)); };
    auto cat = [](std::vector<int32_t> a, const std::vector<int32_t>& b) { return a.insert(a.end(), b.begin(), b.end()), a; };
    std::printf("\nper-request setup, ms (median of %d; 8 slots: slot 0 the conversation or another one, slots 1-6 other conversations of "
                "16K tokens behind the same system head (2.2K, 1K at 2K tokens), slot 7 empty)\n", reps);
    std::printf("%-6s %-5s | %-34s | %-34s |\n", "", "", "before: match div  hist  index  hot  inst  sum | teardown",
                "after: match div  hist  index  hot  sum");
    long long sink = 0;
    for (const int T : {2048, 14336, 65536, 131072}) {
        // a system head every conversation starts with (an agent's system prompt and tools)
        std::vector<int32_t> sys = {tk::kBos, tk::kSystem};
        sys = cat(sys, part(0, T > 4096 ? 2200 : 1000));
        sys.push_back(tk::kSystemEnd);
        const int S = static_cast<int>(sys.size());
        for (const bool next : {false, true}) {
            // the request: sys + [INST] + a document (+ for a next turn: the last turn's reply and 200 new tokens)
            std::vector<int32_t> prev = cat(sys, {tk::kInst});
            prev = cat(prev, part(10000, static_cast<size_t>(T - 400 - S - 4)));
            prev.push_back(tk::kInstEnd);
            const std::vector<int32_t> reply = part(400000, 200);
            std::vector<int32_t> ids = cat(prev, reply);
            ids.push_back(tk::kEos), ids.push_back(tk::kInst);
            ids = cat(ids, part(420000, 196));
            ids.push_back(tk::kInstEnd);
            if (!next) {   // cold: the same length, nobody holds it
                ids = cat(sys, {tk::kInst});
                ids = cat(ids, part(10000, static_cast<size_t>(T - S - 2)));
                ids.push_back(tk::kInstEnd);
            }
            std::vector<SlotModel> slots(8);
            for (int s = 0; s < 7; ++s) {
                SlotModel& m = slots[static_cast<size_t>(s)];
                if (s == 0 && next) {
                    m.ids = cat(prev, std::vector<int32_t>(reply.begin(), reply.end() - 1));
                    m.prompt = static_cast<int>(prev.size());
                } else {
                    m.ids = cat(sys, {tk::kInst});
                    m.ids = cat(m.ids, part(150000 + 18000 * static_cast<size_t>(s), 16000));
                    m.prompt = static_cast<int>(m.ids.size()) - 100;
                }
                const int L = static_cast<int>(m.ids.size());
                m.snaps[0] = S, m.snaps[1] = L / 8192 * 8192, m.snaps[2] = L - 2;
            }
            HotModel hot0(std::vector<int32_t>(std::begin(kHotOrder), std::end(kHotOrder)));
            // earlier turns of this conversation noted their prompts (the ring holds their outside ids)
            if (next) hot0.note(std::vector<int32_t>(prev.begin(), prev.end() - 300)), hot0.note(prev);
            std::vector<double> b_match, b_div, b_hist, b_index, b_hot, b_inst, b_tear, a_match, a_div, a_hist, a_index, a_hot;
            size_t walked = 0;
            int kept = 0;
            for (int r = 0; r < reps; ++r) {
                double tp = 0, td = 0;
                sink += cache_match(slots, ids, false, tp, td);
                b_match.push_back(tp), b_div.push_back(td);
                sink += cache_match(slots, ids, true, tp, td);
                a_match.push_back(tp), a_div.push_back(td);
                // the history: a new vector (the slot was reset at the last request's end; unchanged by lever 88, which
                // measured a kept buffer at most 0.05 ms faster at 64K-128K)
                {
                    Clock::time_point t0 = Clock::now();
                    std::vector<int32_t> h = ids;
                    b_hist.push_back(ms_since(t0));
                    a_hist.push_back(b_hist.back());
                    sink += h.back();
                }
                // the copy index: before, a new one over the whole prompt, and its teardown at the end of the request
                // (before the client's done: finish resets the slot first); after, the slot's own index from its last request
                {
                    auto* old = new OldCopyIndex;
                    Clock::time_point t0 = Clock::now();
                    for (int32_t t : ids) old->push(as_token(t));
                    b_index.push_back(ms_since(t0));
                    for (int32_t t : reply) old->push(t);
                    t0 = Clock::now();
                    delete old;
                    b_tear.push_back(ms_since(t0));
                }
                {
                    CopyIndex idx;
                    for (int32_t t : slots[0].ids) idx.push(t);   // the slot's last request: its prompt and reply
                    idx.push(reply.back());
                    Clock::time_point t0 = Clock::now();
                    kept = idx.start(ids, as_token);
                    a_index.push_back(ms_since(t0));
                    sink += idx.size();
                }
                // the hot set's walk (unchanged by lever 88: the same before and after)
                {
                    HotModel hot = hot0;
                    Clock::time_point t0 = Clock::now();
                    walked = hot.note(ids);
                    b_hot.push_back(ms_since(t0));
                    a_hot.push_back(b_hot.back());
                }
                {
                    Clock::time_point t0 = Clock::now();
                    const auto inst = std::find(ids.begin(), ids.end(), tk::kInst);
                    b_inst.push_back(ms_since(t0));
                    sink += inst - ids.begin();
                }
            }
            const double bm = median(b_match), bd = median(b_div), bh = median(b_hist), bi = median(b_index), bo = median(b_hot),
                         bn = median(b_inst), bt = median(b_tear);
            const double am = median(a_match), ad = median(a_div), ah = median(a_hist), ai = median(a_index), ao = median(a_hot);
            std::printf("%6d %-5s | %5.3f %5.3f %5.3f %6.3f %5.3f %5.3f %6.3f | %6.3f | %5.3f %5.3f %5.3f %6.3f %5.3f %6.3f | index kept %d, hot walk %zu\n",
                        static_cast<int>(ids.size()), next ? "next" : "cold", bm, bd, bh, bi, bo, bn, bm + bd + bh + bi + bo + bn, bt, am, ad,
                        ah, ai, ao, am + ad + ah + ai + ao + bn, kept, walked);
        }
    }
    if (sink == 42) std::printf(" ");
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::string model_dir = "D:\\Models\\Mistral-5-Nano-95B-A7B-Preview", repo = ".";
    int reps = 7;
    bool checks_only = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--repo" && i + 1 < argc) repo = argv[++i];
        else if (a == "--reps" && i + 1 < argc) reps = std::max(1, std::atoi(argv[++i]));
        else if (a == "--checks-only") checks_only = true;
        else return std::printf("usage: nano_setup_test [--model-dir dir] [--repo dir] [--reps n] [--checks-only]\n"), 1;
    }
    fp4::text::Tokenizer tok;
    std::string err;
    if (!tok.load(model_dir, &err)) return std::printf("FAIL tokenizer: %s\n", err.c_str()), 1;
    const Clock::time_point t0 = Clock::now();
    const std::vector<int32_t> C = corpus(tok, repo, 600000);
    std::printf("corpus: %zu tokens of %s's sources in %.0f ms\n", C.size(), repo.c_str(), ms_since(t0));
    if (C.size() < 600000) return std::printf("FAIL the corpus has fewer than 600,000 tokens (--repo: the repository's root)\n"), 1;
    check_prefix();
    std::printf("shared_prefix: %lld checks, %d failed\n", checks, failures);
    check_index(C);
    if (!checks_only) timing(C, reps);
    std::printf("%s: %lld checks, %d failed\n", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}
