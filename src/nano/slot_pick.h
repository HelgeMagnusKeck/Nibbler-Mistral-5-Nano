// slot_pick.h - which free slot a new request takes (engine.cpp choose_slot): the tokens a slot lets it reuse against
// what taking the slot destroys of the idle conversation the slot holds. Host only and without state, so
// tests/nano/slot_pick_test.cpp checks the choice on the CPU.
#pragma once

#include <algorithm>
#include <cstdint>
#include <span>

namespace fp4::nano {

// One slot as the choice sees it.
struct SlotCand {
    bool free = false;    // no request in it
    bool empty = false;   // nothing usable cached (never used, its last request failed, or not kept)
    int r = 0;            // where the request would start reading in it (the tokens it reuses)
    int lost = 0;         // tokens of the slot's idle conversation past the part the request shares: gone if it takes the
                          // slot (0 when the request is that conversation's next turn or a new version of it)
    uint64_t used = 0;    // round of the slot's last request (smaller: less recently used)
    int copy = 0;         // tokens a copy of another slot's snapshot would let it reuse here (lever 69; 0: none)
};

// Whether a prompt is a new version of a slot's idle conversation rather than another conversation: its last
// min(kSameEnd, ...) tokens equal those the conversation's last prompt ended with (cached: the conversation's tokens,
// last_prompt: how many of them its last prompt was). An edit earlier in a conversation, or a request sent again,
// ends as before, so the old version will not be continued and taking its slot drops nothing anyone comes back for;
// two agents' turns behind a shared system prompt end in their own text.
inline constexpr int kSameEnd = 64;
inline bool same_ending(std::span<const int32_t> cached, int last_prompt, std::span<const int32_t> ids) {
    const int L = static_cast<int>(cached.size()), T = static_cast<int>(ids.size());
    if (last_prompt < kSameEnd / 4 || last_prompt > L || T < kSameEnd / 4) return false;   // too short to tell
    const int w = std::min({kSameEnd, last_prompt, T});
    for (int k = 1; k <= w; ++k)
        if (cached[static_cast<size_t>(last_prompt - k)] != ids[static_cast<size_t>(T - k)]) return false;
    return true;
}

// The slot for a new request, -1 when none is free.
// keep 0: the earlier rule - the most reused tokens; of equal reuse an empty slot, then the least recently used.
// keep > 0: a takeover's loss counts `keep` times against its reuse. When agents share a long system prompt, the
// earlier rule let each new conversation take an idle one's slot for a snapshot inside the shared part, though an empty
// slot was free; the owner's next turn then read all of its own part again, or took the slot back (ping-pong). The
// fallback - an empty slot, else the least recently used one, which a cache without reuse gives up anyway - counts
// its reuse alone, or what a copy of another slot's snapshot gives it (lever 69: the shared part without cutting the
// conversation it belongs to), whichever is more. Of equal values the fallback wins, then the least recently used;
// but a takeover that drops nothing beats a fallback that only a copy brings that far (no copy needed, and the
// fallback's own idle conversation stays). keep 0 ignores copies.
inline int pick_slot(std::span<const SlotCand> c, int keep) {
    const int n = static_cast<int>(c.size());
    int best = -1;
    if (keep <= 0) {
        for (int i = 0; i < n; ++i) {
            if (!c[static_cast<size_t>(i)].free) continue;
            bool better = best < 0;
            const SlotCand &a = c[static_cast<size_t>(i)];
            if (!better) {
                const SlotCand& b = c[static_cast<size_t>(best)];
                better = a.r != b.r ? a.r > b.r : a.empty != b.empty ? a.empty : a.used < b.used;
            }
            if (better) best = i;
        }
        return best;
    }
    int fb = -1;   // the fallback: an empty slot (the least recently used of them), else the least recently used
    for (int i = 0; i < n; ++i) {
        const SlotCand& a = c[static_cast<size_t>(i)];
        if (!a.free) continue;
        if (fb < 0) { fb = i; continue; }
        const SlotCand& b = c[static_cast<size_t>(fb)];
        if (a.empty != b.empty ? a.empty : a.used < b.used) fb = i;
    }
    if (fb < 0) return -1;
    best = fb;
    const SlotCand& f = c[static_cast<size_t>(fb)];
    const bool fb_copy = f.copy > f.r;
    int64_t bv = std::max(f.r, f.copy);
    for (int i = 0; i < n; ++i) {
        const SlotCand& a = c[static_cast<size_t>(i)];
        if (!a.free || i == fb) continue;
        const int64_t v = static_cast<int64_t>(a.r) - static_cast<int64_t>(keep) * a.lost;
        if (v > bv || (v == bv && best == fb && fb_copy && a.lost == 0) || (v == bv && best != fb && a.used < c[static_cast<size_t>(best)].used))
            best = i, bv = v;
    }
    return best;
}

}  // namespace fp4::nano
