// shelf_test.cpp - nano_shelf_test: lever 31's choices (src/nano/shelf.h) on the CPU: the conversation and the slot a
// request gets (its own conversation in a slot or on a shelf, a fork, an emptied slot), and which snapshot goes when a
// new one needs its memory (old versions, middle ones, first ones, the end beside its tail, whole conversations; forks'
// common ones; running requests').
// Run: build\<name>\bin\nano_shelf_test.exe (no GPU)
#include <cstdio>
#include <vector>

#include "src/nano/shelf.h"

namespace {

using namespace fp4::nano;

int failures = 0, checks = 0;

void seat(const char* what, const std::vector<HolderCand>& c, int slots, int fork, int slot, int take) {
    const SeatPick p = pick_seat(c, slots, fork);
    const bool ok = p.slot == slot && p.take == take;
    ++checks, failures += !ok;
    std::printf("%s %s: slot %d, takes %d (expected %d, %d)\n", ok ? "ok  " : "FAIL", what, p.slot, p.take, slot, take);
}

HolderCand none(uint64_t used = 0) { return {true, true, false, 0, used}; }
HolderCand own(int r, uint64_t used) { return {true, false, true, r, used}; }      // the request's own conversation
HolderCand other(int r, uint64_t used) { return {true, false, false, r, used}; }   // another one, r tokens of it shared
HolderCand busy() { return {}; }

// A conversation with snapshots (position, which one), its tail and its end.
HeldConv conv(uint64_t used, std::vector<HeldSnap> s, int guard, int tail, int end) {
    HeldConv c;
    c.used = used, c.guard = guard, c.tail = tail, c.end = end, c.n = static_cast<int>(s.size());
    for (size_t k = 0; k < s.size(); ++k) c.snaps[k] = s[k];
    return c;
}

void goes(const char* what, const std::vector<HeldConv>& v, int mem, SnapRank rank) {
    const SnapVictim p = pick_snap(v);
    const bool ok = p.mem == mem && (mem < 0 || p.rank == rank);
    ++checks, failures += !ok;
    std::printf("%s %s: snapshot %d, rank %d (expected %d, %d)\n", ok ? "ok  " : "FAIL", what, p.mem, p.rank, mem, mem < 0 ? p.rank : rank);
}

void end(const char* what, const std::vector<int>& pos, int guard, int want) {
    const int k = end_entry(pos, guard);
    ++checks, failures += k != want;
    std::printf("%s %s: entry %d (expected %d)\n", k == want ? "ok  " : "FAIL", what, k, want);
}

}  // namespace

int main() {
    // two slots, two shelves
    seat("nothing cached", {none(), none(), none(), none()}, 2, 0, 0, -1);
    seat("its conversation is in slot 1", {none(), own(5000, 3), none(), none()}, 2, 0, 1, 1);
    seat("its conversation is on shelf 0, slot 1 is empty", {other(0, 9), none(), own(5000, 3), none()}, 2, 0, 1, 2);
    seat("on a shelf, both slots hold others: the least recently used one's slot", {other(0, 9), other(0, 7), own(5000, 3), none()}, 2, 0, 1, 2);
    seat("another conversation shares the system prompt: a fork into the empty slot", {other(4000, 9), none(), none(), none()}, 2, 4000, 1, -1);
    seat("the only free slot holds the fork's source", {busy(), other(4000, 9), none(), none()}, 2, 4000, 1, -1);
    seat("its own conversation reaches as far as the fork", {own(4000, 2), none(), other(4000, 8), none()}, 2, 4000, 0, 0);
    seat("a fork reuses more than its own conversation", {own(4000, 2), other(6000, 5), none(), none()}, 2, 6000, 0, -1);
    seat("the same conversation twice: the one in a slot", {own(4000, 2), other(0, 5), own(4000, 8), none()}, 2, 0, 0, 0);
    seat("twice on shelves: the most recently used", {busy(), other(0, 5), own(4000, 6), own(4000, 8)}, 2, 0, 1, 3);
    seat("every slot busy", {busy(), busy(), own(4000, 6), none()}, 2, 0, -1, -1);
    seat("an old version's slot goes before the least recently used", {other(0, 1), none(9), none(), none()}, 2, 0, 1, -1);

    // snapshots: ids are the entries' memory; A used before B
    const HeldConv A = conv(1, {{100, 0}, {500, 1}, {900, 2}, {1200, 3}}, 0, 900, 1200), B = conv(2, {{100, 4}, {600, 5}, {800, 6}}, 4, 800, 1000);
    HeldConv old = B;
    old.old = true;
    goes("an old version first, though used later", {A, old}, 4, kSnapOld);
    goes("the middle one of the least recently used", {A, B}, 1, kSnapMiddle);
    const HeldConv A1 = conv(1, {{100, 0}, {900, 2}, {1200, 3}}, 0, 900, 1200);
    goes("then its first one", {A1, conv(2, {{100, 4}, {800, 6}}, 4, 800, 1000)}, 0, kSnapFirst);
    goes("not a first one two conversations hold: the end beside its tail", {A1, conv(2, {{100, 0}, {600, 5}, {800, 6}}, 0, 800, 1000)}, 3, kSnapSecond);
    HeldConv run = conv(9, {{100, 0}, {600, 5}, {800, 6}}, 0, 0, 0);
    run.running = true;
    goes("nor one a running request holds", {A1, run}, 3, kSnapSecond);
    const HeldConv A2 = conv(1, {{900, 2}}, 2, 900, 1200);
    goes("a running request's middle one before the last one of an idle conversation", {A2, run}, 5, kSnapSecond);
    HeldConv run2 = conv(9, {{100, 0}, {800, 6}}, 0, 0, 0);
    run2.running = true;
    goes("the last one of the least recently used conversation", {conv(3, {{700, 7}}, 7, 700, 800), A2, run2}, 2, kSnapLast);
    goes("a running request's first and newest never", {run2}, -1, kSnapHeld);
    HeldConv asks = run2;
    asks.asks = 900;
    goes("its newest when it asks for a newer one itself, before another's last", {A2, asks}, 6, kSnapSecond);
    asks.asks = 800;
    goes("but not the one its read stands at", {A2, asks}, 2, kSnapLast);
    goes("a system head two share after the last one of the older of them", {conv(1, {{100, 0}, {900, 2}}, 0, 900, 1200), conv(4, {{100, 0}, {700, 3}}, 0, 700, 900)}, 2, kSnapLast);
    goes("and before that of the younger", {conv(1, {{100, 0}}, 0, 900, 1200), conv(4, {{100, 0}, {700, 3}}, 0, 700, 900)}, 3, kSnapLast);
    // a parent's prompt (500) behind which two sub-agents went on; 7: another conversation's tail
    const HeldConv s1 = conv(5, {{100, 0}, {500, 1}, {800, 2}}, 0, 800, 900), s2 = conv(6, {{100, 0}, {500, 1}, {700, 3}}, 0, 700, 900);
    goes("where two conversations part after an older one's last", {s1, s2, conv(3, {{700, 7}}, 7, 700, 800)}, 7, kSnapLast);
    goes("and after the older sub-agent's own last", {s1, s2}, 2, kSnapLast);
    // a system head's end one conversation holds, but others begin with it (their forks started further on)
    HeldConv head = conv(1, {{100, 0}, {800, 2}}, 0, 800, 900);
    goes("a system head nobody else begins with", {head, conv(3, {{700, 7}}, 7, 700, 800)}, 0, kSnapSecond);
    head.kin = 2, head.kin_used = 4;
    goes("one that others begin with", {head, conv(3, {{700, 7}}, 7, 700, 800)}, 2, kSnapLast);
    HeldConv pinned = A;
    pinned.pinned = true;
    goes("nothing of a fork's source", {pinned, run2}, -1, kSnapHeld);
    goes("without the end, the system head end goes before the tail", {conv(1, {{100, 0}, {900, 2}}, 0, 900, 1200)}, 0, kSnapSecond);

    end("an empty entry", {100, -1, 900}, 0, 1);
    end("the lowest that is neither the first nor the newest", {100, 900, 500, 700}, 0, 2);
    end("two entries: none", {100, 900}, 0, -1);
    std::printf("%s: %d checks, %d failed\n", failures ? "FAILED" : "OK", checks, failures);
    return failures ? 1 : 0;
}
