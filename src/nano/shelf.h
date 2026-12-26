// shelf.h - lever 31's choices (engine.cpp, README "Conversations shared by all slots"): which conversation a request
// goes on in and which slot it gets, and which snapshot goes when a new one needs its memory. Host only and without
// state, so tests/nano/shelf_test.cpp checks them on the CPU.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>

namespace fp4::nano {

// A holder of a conversation (the slots first, then the shelves) as a new request sees it.
struct HolderCand {
    bool idle = false;    // no request in it
    bool empty = false;   // no conversation in it, or one nobody comes back to (an old version, an untaken read ahead)
    bool own = false;     // the request can go on in it as it is: it drops nothing anyone comes back for (SlotCand::lost
                          // 0), and no other conversation shares the rows it would write
    int r = 0;            // where the request would start reading in it (the tokens it reuses)
    uint64_t used = 0;    // round of its last request (smaller: less recently used)
};
struct SeatPick {
    int slot = -1;   // the slot the request gets, -1: none is free
    int take = -1;   // the holder whose conversation it goes on in: that slot, or a shelf whose conversation changes places
                     // with the slot's; -1: the slot is emptied for a fork of another conversation, or for a read from 0
};

// fork: where a fork of another conversation would let the request start (0: no such one). A conversation the request can
// have as it is wins unless a fork reuses more; of equal ones the one in a slot (nothing moves), then the most recently
// used. The slot of anything else: an empty one, else the least recently used, the first of equals.
inline SeatPick pick_seat(std::span<const HolderCand> c, int slots, int fork) {
    SeatPick p;
    for (int i = 0; i < static_cast<int>(c.size()); ++i) {
        const HolderCand& a = c[static_cast<size_t>(i)];
        if (!a.idle) continue;
        if (i < slots) {
            const HolderCand* b = p.slot >= 0 ? &c[static_cast<size_t>(p.slot)] : nullptr;
            if (!b || (a.empty != b->empty ? a.empty : a.used < b->used)) p.slot = i;
        }
        if (!a.own || a.r < 1 || a.r < fork) continue;
        const HolderCand* b = p.take >= 0 ? &c[static_cast<size_t>(p.take)] : nullptr;
        if (!b || a.r > b->r || (a.r == b->r && (i < slots) == (p.take < slots) && a.used > b->used)) p.take = i;
    }
    if (p.slot < 0) p.take = -1;
    else if (p.take >= 0 && p.take < slots) p.slot = p.take;
    return p;
}

// What a snapshot is worth to the conversation that holds it, the least first. One that several hold is where they part
// (a system head's end, a parent's prompt behind which its sub-agents go on): the next one starts there, or the parent's
// next turn, so it is worth a kSnapLast as recent as the most recent of them.
enum SnapRank : int {
    kSnapOld,      // an old version's
    kSnapMiddle,   // an idle conversation's, neither its first nor one of its newest two
    kSnapFirst,    // an idle conversation's first (the end of its system head), where a new one would start
    kSnapSecond,   // the less likely of its newest two; a running request's middle ones, and its newest once its read
                   // has gone on from there and it asks for a newer one
    kSnapLast,     // the one its next turn starts from, one of several conversations
    kSnapHeld,     // a running request's first and newest: never taken
};
struct HeldSnap {
    int pos = 0;
    int mem = -1;   // which snapshot (Forward::snap_mem)
};
struct HeldConv {
    bool running = false;   // a request goes on in it
    int asks = -1;          // that request is the one that needs memory now: where its read stands (the snapshot there,
                            // where siblings and an edit of the last message start, stays)
    bool pinned = false;    // nothing of it may go now (a fork is being made of it, or a follower waits to go on in it)
    bool old = false;       // an old version
    uint64_t used = 0;
    int guard = -1;         // its first one's mem (engine.cpp guard())
    int kin = 0;            // other conversations that begin with all the tokens up to its first one, whether they hold
    uint64_t kin_used = 0;  // it or not (a fork keeps the one it started from), and when any of them was used last
    int tail = 0, end = 0;  // where its last prompt's tail is, where its tokens end
    int n = 0;
    std::array<HeldSnap, 8> snaps{};   // n of them, by position
};

inline SnapRank snap_rank(const HeldConv& c, int x) {
    const HeldSnap& s = c.snaps[static_cast<size_t>(x)];
    if (c.pinned) return kSnapHeld;
    if (c.running) return (x == c.n - 1 && s.pos >= c.asks) || s.mem == c.guard ? kSnapHeld : kSnapSecond;
    if (c.old) return kSnapOld;
    if (x < c.n - 2) return s.mem == c.guard ? kSnapFirst : kSnapMiddle;
    // the newest two: from the tail the next turn reads the reply again, from the end it goes on only when its client
    // sends the reply back as written
    const bool both = c.n > 1 && c.snaps[static_cast<size_t>(c.n - 1)].pos == c.end && c.snaps[static_cast<size_t>(c.n - 2)].pos >= c.tail;
    return (x == c.n - 1) != both ? kSnapLast : kSnapSecond;
}

struct SnapVictim {
    int mem = -1;   // -1: nothing may go
    SnapRank rank = kSnapHeld;
};
// The snapshot to give up: the lowest rank, the least recently used of it, of one conversation's the one fewer hold.
inline SnapVictim pick_snap(std::span<const HeldConv> v) {
    struct Worth {
        int rank = -1;   // -1: nobody holds it
        uint64_t used = 0;
        int holders = 0;
        uint64_t last = 0;   // when any of them was used last
    };
    std::array<Worth, 256> w{};   // 32 slots x 8 snapshots at most
    for (const HeldConv& c : v)
        for (int x = 0; x < c.n; ++x) {
            const int rank = snap_rank(c, x);
            Worth& b = w[static_cast<size_t>(c.snaps[static_cast<size_t>(x)].mem)];
            if (rank > b.rank || (rank == b.rank && c.used > b.used)) b.rank = rank, b.used = c.used;
            ++b.holders, b.last = std::max(b.last, c.used);
            if (c.kin > 0 && c.snaps[static_cast<size_t>(x)].mem == c.guard) b.holders += c.kin, b.last = std::max(b.last, c.kin_used);
        }
    for (Worth& a : w)
        if (a.holders > 1 && a.rank < kSnapHeld) a.rank = kSnapLast, a.used = a.last;
    SnapVictim out;
    Worth low;
    for (int m = 0; m < static_cast<int>(w.size()); ++m) {
        const Worth& a = w[static_cast<size_t>(m)];
        if (a.rank < 0 || a.rank >= kSnapHeld) continue;
        const bool less = a.rank != low.rank ? a.rank < low.rank : a.used != low.used ? a.used < low.used : a.holders < low.holders;
        if (out.mem < 0 || less) out = {m, static_cast<SnapRank>(a.rank)}, low = a;
    }
    return out;
}

// The entry for the state at a conversation's end, taken when it goes on a shelf (pos: its entries' positions, < 0
// empty): an empty one, else the lowest that is neither its first (guard) nor its newest. -1: none, the end is not kept.
inline int end_entry(std::span<const int> pos, int guard) {
    int top = -1, low = -1;
    for (int k = 0; k < static_cast<int>(pos.size()); ++k) {
        if (pos[static_cast<size_t>(k)] < 0) return k;
        if (top < 0 || pos[static_cast<size_t>(k)] > pos[static_cast<size_t>(top)]) top = k;
    }
    for (int k = 0; k < static_cast<int>(pos.size()); ++k)
        if (k != guard && k != top && (low < 0 || pos[static_cast<size_t>(k)] < pos[static_cast<size_t>(low)])) low = k;
    return low;
}

}  // namespace fp4::nano
