// snapvictim_tests.cpp - which snapshot entry a full pool gives up before a whole idle conversation (src/engine/
// snap_victim.h, ConvCache::alloc_snap; lever 35), CPU only: the order of the ranks, the entry each idle conversation
// keeps (its next turn's resume point, by the kind of client), what is never taken (running conversations, the asking
// one, shared entries, a last entry); then a model of the cache's snapshot bookkeeping (fork and takeover, the
// conversation's limit of 4, the order of alloc_snap, the old order for comparison) running 12 agents on 8 slots
// with 32 entries: every turn must resume from its previous turn's point without a whole conversation evicted.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <span>
#include <utility>
#include <vector>

#include "src/engine/snap_victim.h"

namespace {

using fp4::engine::pick_snap_victim;
using fp4::engine::snap_resume_index;
using fp4::engine::SnapVictim;

int g_checks = 0, g_fails = 0;
void expect(bool ok, const char* what) {
    ++g_checks;
    if (!ok) ++g_fails;
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
}

// ConvCache::Conv's look-alike: the members snap_victim.h reads
struct Conv {
    bool used = true, live = false, branched = false, whole = false, superseded = false;
    uint64_t stamp = 0;
    std::vector<int32_t> tokens;
    std::vector<std::pair<int, int>> snaps;   // (position, entry), ascending
};

Conv idle(uint64_t stamp, int len, std::vector<std::pair<int, int>> snaps, bool whole = false) {
    Conv c;
    c.stamp = stamp;
    c.tokens.assign(static_cast<size_t>(len), 7);
    c.snaps = std::move(snaps);
    c.whole = whole;
    return c;
}

// Takes victims until none is left: the (conversation, position) order
std::vector<std::pair<int, int>> drain(std::vector<Conv>& cs, std::vector<int>& refs, int except = -1, int max_rank = 2) {
    std::vector<std::pair<int, int>> order;
    for (;;) {
        const SnapVictim d = pick_snap_victim(std::span<const Conv>(cs), std::span<const int>(refs), except, max_rank);
        if (d.conv < 0) break;
        Conv& v = cs[static_cast<size_t>(d.conv)];
        order.emplace_back(d.conv, v.snaps[static_cast<size_t>(d.index)].first);
        --refs[static_cast<size_t>(v.snaps[static_cast<size_t>(d.index)].second)];
        v.snaps.erase(v.snaps.begin() + d.index);
    }
    return order;
}

void unit_cases() {
    std::printf("the order inside one conversation:\n");
    {   // root 300, stride points 8492 and 16684, the last turn header 20000, the reply end 20200 (= its tokens)
        std::vector<Conv> cs{idle(1, 20200, {{300, 0}, {8492, 1}, {16684, 2}, {20000, 3}, {20200, 4}})};
        std::vector<int> refs(8, 0);
        for (int e = 0; e < 5; ++e) refs[static_cast<size_t>(e)] = 1;
        expect(snap_resume_index(cs[0]) == 3, "a client not seen sending replies back whole: resumes from the turn header");
        const auto o = drain(cs, refs);
        const std::vector<std::pair<int, int>> want{{0, 8492}, {0, 16684}, {0, 300}, {0, 20200}};
        expect(o == want, "middle entries, then the root, then the reply end; the turn header stays");
        expect(cs[0].snaps.size() == 1 && cs[0].snaps[0].first == 20000, "one entry left: the turn header");
    }
    {   // the same after a takeover: its client sends replies back as written, the next turn resumes from the end
        std::vector<Conv> cs{idle(1, 20200, {{300, 0}, {8492, 1}, {20000, 3}, {20200, 4}}, true)};
        std::vector<int> refs{1, 1, 0, 1, 1};
        const auto o = drain(cs, refs);
        const std::vector<std::pair<int, int>> want{{0, 8492}, {0, 300}, {0, 20000}};
        expect(o == want && cs[0].snaps.back().first == 20200, "a verbatim client keeps the reply end");
    }
    {   // the reply end was not saved (newest entry below the conversation's end): the newest is the best for anyone
        std::vector<Conv> cs{idle(1, 20200, {{300, 0}, {20000, 1}})};
        std::vector<int> refs{1, 1};
        const auto o = drain(cs, refs);
        expect(o.size() == 1 && o[0].second == 300 && cs[0].snaps[0].first == 20000, "no end entry: the newest stays");
    }
    std::printf("between conversations:\n");
    {   // rank beats age: the newer conversation's middle entry goes before the older one's root
        std::vector<Conv> cs{idle(1, 900, {{300, 0}, {600, 1}, {900, 2}}), idle(5, 2000, {{300, 3}, {1000, 4}, {1800, 5}, {2000, 6}})};
        std::vector<int> refs{1, 1, 1, 1, 1, 1, 1};
        const auto o = drain(cs, refs);
        const std::vector<std::pair<int, int>> want{{1, 1000}, {0, 300}, {1, 300}, {0, 900}, {1, 2000}};
        expect(o == want, "ranks first (middle, roots, then the newest two), inside a rank the least recently used");
        expect(cs[0].snaps.size() == 1 && cs[1].snaps.size() == 1, "every idle conversation keeps one entry");
    }
    {   // a branched conversation (an older version of one that went on) gives first inside a rank
        std::vector<Conv> cs{idle(1, 900, {{300, 0}, {600, 1}, {900, 2}}), idle(5, 900, {{300, 3}, {600, 4}, {900, 5}})};
        cs[1].branched = true;
        std::vector<int> refs{1, 1, 1, 1, 1, 1};
        const auto o = drain(cs, refs, -1, 1);
        expect(o.size() == 2 && o[0].first == 1 && o[1].first == 0, "branched first, then by age (max_rank 1: roots only)");
    }
    std::printf("never taken:\n");
    {
        std::vector<Conv> cs{idle(1, 900, {{300, 0}, {600, 1}, {900, 2}}), idle(2, 900, {{300, 3}, {600, 4}, {900, 5}}),
                             idle(3, 900, {{300, 6}, {600, 7}, {900, 8}}), idle(4, 900, {{900, 9}})};
        cs[0].live = true;            // a running slot's conversation
        std::vector<int> refs{1, 1, 1, 1, 1, 1, 2, 2, 2, 1};   // conversation 2 shares every entry (a fork's inherit)
        const auto o = drain(cs, refs, 1);   // conversation 1 asks
        expect(o.empty(), "running, asking, shared and single-entry conversations give nothing");
        cs[0].live = false;
        const auto o2 = drain(cs, refs, 1);
        expect(o2.size() == 2 && o2[0].first == 0 && o2[1].first == 0, "the same conversation once idle gives two");
        std::vector<Conv> none;
        std::vector<int> r0;
        expect(pick_snap_victim(std::span<const Conv>(none), std::span<const int>(r0), -1).conv < 0, "an empty cache: none");
    }
}

// ------------------------------------------------------------------------------------------------ the model

constexpr int32_t kImStart = -1, kAssistant = -2;

// The cache's snapshot bookkeeping (src/engine/cache.cpp find/open/save/close/alloc_snap), positions and entries only
struct Model {
    bool new_order = true;
    int max_snaps = 4;
    std::vector<Conv> cs;
    std::vector<int> refs;
    uint64_t clock = 0;
    int evictions = 0, evictions_current = 0, dropped = 0, thinned = 0;   // current: not an older version

    explicit Model(int entries, bool n) : new_order(n), refs(static_cast<size_t>(entries), 0) {}

    int new_conv() {
        for (size_t i = 0; i < cs.size(); ++i)
            if (!cs[i].used) return cs[i] = Conv{}, static_cast<int>(i);
        cs.push_back(Conv{});
        return static_cast<int>(cs.size()) - 1;
    }
    void release(int e) { --refs[static_cast<size_t>(e)]; }
    void evict(int c) {
        evictions_current += !cs[static_cast<size_t>(c)].superseded;
        for (const auto& s : cs[static_cast<size_t>(c)].snaps) release(s.second);
        cs[static_cast<size_t>(c)] = Conv{};
        cs[static_cast<size_t>(c)].used = false;
        ++evictions;
    }
    int lru(int except, bool superseded_only) const {
        int best = -1;
        for (size_t i = 0; i < cs.size(); ++i) {
            const Conv& v = cs[i];
            if (!v.used || v.live || static_cast<int>(i) == except || (superseded_only && !v.superseded)) continue;
            if (best < 0) {
                best = static_cast<int>(i);
                continue;
            }
            const Conv& b = cs[static_cast<size_t>(best)];
            if (v.branched != b.branched ? v.branched : v.stamp < b.stamp) best = static_cast<int>(i);
        }
        return best;
    }
    bool evict_lru(int except, bool superseded_only = false) {
        const int c = lru(except, superseded_only);
        if (c < 0) return false;
        evict(c);
        return true;
    }
    bool drop_idle(int except, int max_rank) {
        const SnapVictim d = pick_snap_victim(std::span<const Conv>(cs), std::span<const int>(refs), except, max_rank);
        if (d.conv < 0) return false;
        Conv& v = cs[static_cast<size_t>(d.conv)];
        release(v.snaps[static_cast<size_t>(d.index)].second);
        v.snaps.erase(v.snaps.begin() + d.index);
        ++dropped;
        return true;
    }
    void thin(Conv& v) {
        release(v.snaps[1].second);
        v.snaps.erase(v.snaps.begin() + 1);
        ++thinned;
    }
    int alloc(int keep) {
        for (;;) {
            for (size_t e = 0; e < refs.size(); ++e)
                if (refs[e] == 0) return refs[e] = 1, static_cast<int>(e);
            if (new_order) {   // ConvCache::alloc_snap
                if (evict_lru(keep, true) || drop_idle(keep, 1)) continue;
                Conv& v = cs[static_cast<size_t>(keep)];
                if (v.snaps.size() < 3 && (drop_idle(keep, 2) || evict_lru(keep))) continue;
                if (v.snaps.size() < 2) return -1;
                thin(v);
            } else {           // before lever 35
                if (evict_lru(keep)) continue;
                Conv& v = cs[static_cast<size_t>(keep)];
                if (v.snaps.size() < 2) return -1;
                thin(v);
            }
        }
    }
    void save(int c, int pos) {
        Conv* v = &cs[static_cast<size_t>(c)];
        if (pos <= 0 || (!v->snaps.empty() && v->snaps.back().first >= pos)) return;
        if (static_cast<int>(v->snaps.size()) >= max_snaps) thin(*v);
        const int e = alloc(c);
        v = &cs[static_cast<size_t>(c)];
        if (e >= 0) v->snaps.emplace_back(pos, e);
    }
    // find + open: returns the conversation and the restart position
    std::pair<int, int> open(const std::vector<int32_t>& ids) {
        int best = -1, bpos = 0, bsnap = -1;
        bool btake = false;
        for (size_t c = 0; c < cs.size(); ++c) {
            const Conv& v = cs[c];
            if (!v.used || v.snaps.empty()) continue;
            int lcp = 0;
            while (lcp < static_cast<int>(std::min(ids.size(), v.tokens.size())) && ids[static_cast<size_t>(lcp)] == v.tokens[static_cast<size_t>(lcp)]) ++lcp;
            const int upto = std::min(lcp, static_cast<int>(ids.size()) - 1);
            int pos = -1, snap = -1;
            for (const auto& [p, e] : v.snaps)
                if (p <= upto && p > pos) pos = p, snap = e;
            if (snap < 0 || v.live) continue;
            const bool take = lcp == static_cast<int>(v.tokens.size());
            if (pos > bpos || (pos == bpos && take && !btake)) best = static_cast<int>(c), bpos = pos, bsnap = snap, btake = take;
        }
        if (best < 0) {
            const int c = new_conv();
            cs[static_cast<size_t>(c)].live = true, cs[static_cast<size_t>(c)].stamp = ++clock, cs[static_cast<size_t>(c)].tokens = ids;
            return {c, 0};
        }
        Conv& src = cs[static_cast<size_t>(best)];
        if (btake) {
            std::vector<std::pair<int, int>> keep;
            for (const auto& s : src.snaps)
                if (s.first <= bpos) keep.push_back(s);
                else release(s.second);
            src.snaps = keep;
            src.live = true, src.stamp = ++clock, src.whole = true, src.superseded = false, src.tokens = ids;
            return {best, bpos};
        }
        std::vector<std::pair<int, int>> inherit;
        for (const auto& s : src.snaps)
            if (s.first <= bpos) inherit.push_back(s), ++refs[static_cast<size_t>(s.second)];
        src.stamp = ++clock;
        src.branched = true;
        if (const int ri = snap_resume_index(src); ri >= 0 && bpos >= src.snaps[static_cast<size_t>(ri)].first) src.superseded = true;
        const int c = new_conv();
        Conv& v = cs[static_cast<size_t>(c)];
        v.live = true, v.stamp = ++clock, v.tokens = ids, v.snaps = std::move(inherit);
        (void)bsnap;
        return {c, bpos};
    }
    void close(int c, const std::vector<int32_t>& committed) {
        save(c, static_cast<int>(committed.size()));
        Conv& v = cs[static_cast<size_t>(c)];
        v.tokens = committed, v.live = false, v.stamp = ++clock;
    }
};

struct RunResult {
    int turns = 0, resumed_as_expected = 0, resumed_at_end = 0, evictions = 0, evictions_current = 0, dropped = 0;
};

// 12 agents, 8 slots, `entries` snapshot entries; each turn appends `turn` tokens of tool output and a reply of 200.
// verbatim: the client sends the reply back as written (takeovers); else it re-renders it (forks at the turn header).
RunResult run_agents(int entries, bool new_order, bool verbatim, int turns_each = 6) {
    const int agents = 12, slots = 8, sys = 300, turn = 3000, reply = 200;
    Model m(entries, new_order);
    std::vector<std::vector<int32_t>> committed(static_cast<size_t>(agents));
    std::vector<int> expect_pos(static_cast<size_t>(agents), 0);
    RunResult r;
    int32_t uniq = 1000;
    for (int k = 0; k < turns_each; ++k)
        for (int g = 0; g < agents; g += slots) {
            struct Live {
                int agent, conv;
                std::vector<int32_t> prompt;
            };
            std::vector<Live> live;
            for (int a = g; a < std::min(agents, g + slots); ++a) {
                std::vector<int32_t> p;
                if (k == 0) {
                    for (int i = 0; i < sys; ++i) p.push_back(i + 1);   // one system prompt for every agent
                } else {
                    p = committed[static_cast<size_t>(a)];
                    if (!verbatim) p[p.size() - reply] = uniq++;           // the reply rendered anew: it differs at once
                }
                for (int i = 0; i < turn; ++i) p.push_back(uniq++);
                p.push_back(kImStart), p.push_back(kAssistant);
                const auto [c, pos] = m.open(p);
                if (k > 0) {
                    ++r.turns;
                    r.resumed_as_expected += pos >= expect_pos[static_cast<size_t>(a)];
                    r.resumed_at_end += pos == static_cast<int>(committed[static_cast<size_t>(a)].size());
                }
                // the batch's points: the end of the first turn (>= 256 in, past the restart point), the last turn header
                if (sys > pos + 16) m.save(c, sys);
                m.save(c, static_cast<int>(p.size()) - 2);
                live.push_back({a, c, std::move(p)});
            }
            for (Live& l : live) {
                std::vector<int32_t> done = l.prompt;
                for (int i = 0; i < reply; ++i) done.push_back(uniq++);
                m.close(l.conv, done);
                committed[static_cast<size_t>(l.agent)] = done;
                // the next turn resumes at this turn's header or later (a verbatim client at the reply end when kept)
                expect_pos[static_cast<size_t>(l.agent)] = static_cast<int>(l.prompt.size()) - 2;
            }
        }
    r.evictions = m.evictions, r.evictions_current = m.evictions_current, r.dropped = m.dropped;
    return r;
}

void model_cases() {
    char line[256];
    for (const bool verbatim : {false, true}) {
        std::printf("12 agents, 8 slots, 32 entries, %s:\n", verbatim ? "replies sent back as written (takeovers)"
                                                                       : "replies rendered anew (forks at the turn header)");
        const RunResult o = run_agents(32, false, verbatim), n = run_agents(32, true, verbatim);
        std::printf("    before: %d of %d turns resumed at the previous header or later (%d at the reply end), %d conversations "
                    "evicted (%d not older versions)\n",
                    o.resumed_as_expected, o.turns, o.resumed_at_end, o.evictions, o.evictions_current);
        std::printf("    now:    %d of %d turns resumed at the previous header or later (%d at the reply end), %d conversations "
                    "evicted (%d not older versions), %d entries dropped\n",
                    n.resumed_as_expected, n.turns, n.resumed_at_end, n.evictions, n.evictions_current, n.dropped);
        std::snprintf(line, sizeof line, "every turn resumes at its previous turn's header or later (%d of %d)", n.resumed_as_expected, n.turns);
        expect(n.resumed_as_expected == n.turns, line);
        // forks: the older versions (each turn's parent) go whole, as before; nothing else
        std::snprintf(line, sizeof line, "only older versions evicted whole (%d of %d evictions were not), %d entries dropped",
                      n.evictions_current, n.evictions, n.dropped);
        expect(n.evictions_current == 0 && n.dropped > 0, line);
        if (verbatim) {
            std::snprintf(line, sizeof line, "a verbatim client mostly resumes at the reply end (%d of %d)", n.resumed_at_end, n.turns);
            expect(n.resumed_at_end * 10 >= n.turns * 9, line);
        }
        std::snprintf(line, sizeof line, "the old order lost turns (%d of %d resumed)", o.resumed_as_expected, o.turns);
        expect(o.resumed_as_expected < o.turns, line);
    }
    {
        std::printf("12 agents, 64 entries (room for all), replies sent back as written:\n");
        const RunResult n = run_agents(64, true, true), o = run_agents(64, false, true);
        std::printf("    before: %d of %d resumed, %d evicted; now: %d of %d resumed, %d evicted, %d dropped\n",
                    o.resumed_as_expected, o.turns, o.evictions, n.resumed_as_expected, n.turns, n.evictions, n.dropped);
        expect(n.dropped == 0 && n.evictions == 0 && n.resumed_as_expected == n.turns && o.evictions == 0,
               "a pool with room: nothing dropped or evicted, before and now");
    }
}

}  // namespace

int main() {
    unit_cases();
    model_cases();
    std::printf("%d checks, %d failed\nRESULT %s\n", g_checks, g_fails, g_fails ? "FAIL" : "PASS");
    return g_fails ? 1 : 0;
}
