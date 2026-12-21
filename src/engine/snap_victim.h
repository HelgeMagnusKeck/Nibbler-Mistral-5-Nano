// snap_victim.h - which snapshot entry of an idle conversation a full snapshot pool gives up before it evicts a whole
// conversation (ConvCache::alloc_snap, src/engine README "Snapshot entries before conversations"). Pure and header-only,
// so tests/engine/snapvictim_tests.cpp checks the order on the CPU.
#pragma once

#include <cstddef>
#include <span>

namespace fp4::engine {

struct SnapVictim {
    int conv = -1;    // -1: none (every idle conversation is down to the one entry it resumes from)
    int index = -1;   // into that conversation's snaps
};

// The entry an idle conversation's next turn most likely resumes from: the newest, unless the newest is the end of
// the reply (at the conversation's last token) and the conversation has not shown that its client sends replies back
// as they were written (`whole`: its last turn continued the idle conversation as a whole, a takeover). Such a client
// re-renders the reply (agents whose template drops the thinking block, issue #6), the next turn forks at the last
// turn header, the second newest entry; and that entry serves a verbatim client too (it reads the reply again).
template <class C>
int snap_resume_index(const C& v) {
    const int n = static_cast<int>(v.snaps.size());
    if (n < 2) return n - 1;
    const bool end = v.snaps[static_cast<size_t>(n - 1)].first >= static_cast<int>(v.tokens.size());
    return end && !v.whole ? n - 2 : n - 1;
}

// C: ConvCache::Conv or a test's look-alike (used, live, branched, whole, stamp, tokens, snaps as (position, entry),
// ascending). refs: the pool entries' references. Only an idle conversation other than `except` gives an entry, only
// one it holds alone (refs 1: a conversation that branched off it, a running slot or a copy out may share the others,
// and dropping a shared reference frees nothing), and never the one its next turn resumes from. Order:
//   0. the middle entries (along long reads, earlier turns): neither the first nor the newest two
//   1. the first entry (the end of the system prompt; a new conversation with the same one finds it elsewhere too)
//   2. the other of the newest two (the reply end, or the turn header for a verbatim client)
// and inside one rank: a conversation a later request branched off first, then the least recently used, then the
// lower position. Ranks above max_rank are not taken. Every idle conversation keeps one entry; only then does the pool
// evict whole conversations (LRU).
template <class C>
SnapVictim pick_snap_victim(std::span<const C> convs, std::span<const int> refs, int except, int max_rank = 2) {
    SnapVictim best;
    int best_rank = 0;
    for (size_t i = 0; i < convs.size(); ++i) {
        const C& v = convs[i];
        if (!v.used || v.live || static_cast<int>(i) == except) continue;
        const int n = static_cast<int>(v.snaps.size());
        if (n < 2) continue;
        const int keep = snap_resume_index(v);
        for (int k = 0; k < n; ++k) {
            const int e = v.snaps[static_cast<size_t>(k)].second;
            if (k == keep || e < 0 || e >= static_cast<int>(refs.size()) || refs[static_cast<size_t>(e)] != 1) continue;
            const int rank = k >= n - 2 ? 2 : (k > 0 ? 0 : 1);
            if (rank > max_rank) continue;
            if (best.conv >= 0) {
                const C& b = convs[static_cast<size_t>(best.conv)];
                if (rank != best_rank) {
                    if (rank > best_rank) continue;
                } else if (v.branched != b.branched) {
                    if (!v.branched) continue;
                } else if (v.stamp != b.stamp) {
                    if (v.stamp > b.stamp) continue;
                } else if (k >= best.index) {
                    continue;
                }
            }
            best = SnapVictim{static_cast<int>(i), k};
            best_rank = rank;
        }
    }
    return best;
}

}  // namespace fp4::engine
