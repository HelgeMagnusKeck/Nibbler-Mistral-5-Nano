// slot_pick_test.cpp - nano_slot_pick_test: the Nano engine's slot choice (src/nano/slot_pick.h) on the CPU, the
// earlier rule (keep 0: the most reused tokens) against the loss-aware one (keep 4): agents sharing a system prompt,
// a further question about a document, a live continuation, full slots, ties, busy slots.
// Run: build\<name>\bin\nano_slot_pick_test.exe (no GPU)
#include <cstdio>
#include <string>
#include <vector>

#include "src/nano/slot_pick.h"

namespace {

using fp4::nano::SlotCand;
using fp4::nano::pick_slot;

int failures = 0, checks = 0;

void expect(const char* what, const std::vector<SlotCand>& c, int keep, int want) {
    const int got = pick_slot(c, keep);
    ++checks;
    if (got != want) ++failures;
    std::printf("%s keep %d: %s -> slot %d (expected %d)\n", got == want ? "ok  " : "FAIL", keep, what, got, want);
}

SlotCand empty_slot(uint64_t used = 0) { return {true, true, 0, 0, used}; }
SlotCand idle(int r, int lost, uint64_t used) { return {true, false, r, lost, used}; }
SlotCand busy() { return {false, false, 0, 0, 0}; }

}  // namespace

int main() {
    // agent B's first turn: agent A idle in slot 0 with the shared 16K system prompt (snapshot at 16,384) and 5,000 of its own
    std::vector<SlotCand> c(8, empty_slot());
    c[0] = idle(16384, 5000, 5);
    expect("agents share a system prompt, empty slots free", c, 0, 0);
    expect("agents share a system prompt, empty slots free", c, 4, 1);
    // A's conversation has only a little of its own: the takeover saves more than 4 x what it drops
    c[0] = idle(16384, 3000, 5);
    c[0].lost = 4096;
    expect("16,384 reused, 4,096 dropped (exactly 4x: the empty slot)", c, 4, 1);
    c[0].lost = 4095;
    expect("16,384 reused, 4,095 dropped", c, 4, 0);
    // a further question about a 24K document: the earlier question's 500 tokens past it go
    c[0] = idle(24576, 500, 5);
    expect("a further question on a document", c, 4, 0);
    // the slot's own conversation goes on: nothing dropped
    c[0] = idle(20000, 0, 5);
    expect("a live continuation", c, 4, 0);
    expect("a live continuation", c, 0, 0);
    // all slots hold idle conversations: the least recently used (slot 5) is the fallback
    std::vector<SlotCand> f = {idle(0, 9000, 7), idle(0, 8000, 8), idle(16384, 10000, 6), idle(0, 7000, 9), busy(), idle(0, 30000, 1)};
    expect("full: a sharer that would drop 10,000 against the least recently used", f, 0, 2);
    expect("full: a sharer that would drop 10,000 against the least recently used", f, 4, 5);
    f[2].lost = 1000;
    expect("full: a sharer that would drop 1,000", f, 4, 2);
    // every slot shares the prompt: the least recently used one keeps its reuse (its loss is the fallback's anyway)
    std::vector<SlotCand> s = {idle(16384, 2000, 4), idle(16384, 500, 6), idle(16384, 9000, 2), idle(16384, 3000, 3)};
    expect("full, all share the prompt", s, 0, 2);
    expect("full, all share the prompt", s, 4, 2);
    // ties among takeovers: the less recently used
    std::vector<SlotCand> t = {busy(), idle(8192, 1000, 9), idle(8192, 1000, 3), empty_slot(1)};
    expect("two equal takeovers and an empty slot", t, 4, 2);
    expect("two equal takeovers and an empty slot", t, 0, 2);
    // of two empty slots the less recently used; busy slots never
    std::vector<SlotCand> e = {busy(), empty_slot(7), empty_slot(2), idle(0, 400, 1)};
    expect("two empty slots and an unrelated idle one", e, 0, 2);
    expect("two empty slots and an unrelated idle one", e, 4, 2);
    expect("no free slot", {busy(), busy()}, 4, -1);
    expect("no free slot", {busy(), busy()}, 0, -1);
    // same_ending: a conversation of 100 ids whose last prompt was its first 90 (then 10 written)
    std::vector<int32_t> conv(100);
    for (int k = 0; k < 100; ++k) conv[static_cast<size_t>(k)] = 1000 + k;
    auto ending = [&](const char* what, const std::vector<int32_t>& ids, int last_prompt, bool want) {
        const bool got = fp4::nano::same_ending(conv, last_prompt, ids);
        ++checks;
        if (got != want) ++failures;
        std::printf("%s same_ending: %s: %s (expected %s)\n", got == want ? "ok  " : "FAIL", what, got ? "yes" : "no", want ? "yes" : "no");
    };
    std::vector<int32_t> edited(conv.begin(), conv.begin() + 90);
    edited[5] = 7;
    edited.insert(edited.begin() + 10, 8);   // an edit and an inserted id before the end
    ending("the last prompt edited earlier, same end", edited, 90, true);
    ending("the last prompt sent again", std::vector<int32_t>(conv.begin(), conv.begin() + 90), 90, true);
    std::vector<int32_t> other(conv.begin(), conv.begin() + 40);   // shares 40 ids, then its own text
    for (int k = 0; k < 70; ++k) other.push_back(5000 + k);
    ending("another conversation behind the shared part", other, 90, false);
    std::vector<int32_t> last_differs = edited;
    last_differs.back() = 9;
    ending("the last id differs", last_differs, 90, false);
    ending("no last prompt recorded", edited, 0, false);
    ending("a 15-id prompt equal to the end (too short to tell)", std::vector<int32_t>(conv.begin() + 75, conv.begin() + 90), 90, false);
    ending("a 16-id prompt equal to the end", std::vector<int32_t>(conv.begin() + 74, conv.begin() + 90), 90, true);
    std::printf("%s: %d checks, %d failed\n", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}
