// ahead_test.cpp - nano_ahead_test: lever 53, the read ahead (src/nano/read_ahead.h, engine.cpp, README "Read ahead").
// First on the CPU with the tokenizer: which replies are read ahead (ahead_content) and the form they are read in
// (ahead_form: the content's text tokenized on its own, then </s>). Then on a truncated model (blocks 0-1 and the head,
// 5 slots, prompt chunks of 64, pieces of 16), the form given by the test hook in place of the thinking rule (each
// form ends with </s>, as a reply sent back does):
//   R1  P (22 ids)                          fresh in slot A; then, idle, the read ahead of P + f1 (f1: the reply as a
//                                           client sends it back otherwise, 30 ids): P holds no earlier reply (the client
//                                           is not known), so into an empty slot B from a copy of R1's tail at 20, a
//                                           spare; stopped after its first piece (to 36) by
//   X   an unrelated prompt                 an empty slot, not B (a spare counts as empty, but the least recently used
//                                           empty slot goes first); then the read ahead goes on in B from its part
//   R3  P + R1's reply + u3                 a client that keeps the reply as written: slot A's own state, 31
//   Z, W  unrelated prompts                 the last empty slots
//   R2  P + f1 + u2 (58 ids)                B, from the read ahead's end: 52 (without it: R1's tail, 20)
//   (R2's read ahead: f4, 100 ids)          R2's prompt holds an earlier reply without its thinking: in R2's own slot B
//                                           from R2's tail at 56; stopped after its first piece (to 72) by
//   Y   another unrelated prompt            every slot holds a conversation: the least recently used one's (X's), not B
//                                           (a read ahead in its reply's slot is that conversation, no spare)
//   (the read ahead goes on in B from its part, 72 to 158, and ends)
//   R6  P + f1 + u2 + f4 + u6 (163 ids)     B, from the read ahead's end: 158 (without it: R2's tail, 56)
//   (R6's read ahead: f8, 100 ids)          in B from R6's tail at 161, stopped after its first piece (to 177) by
//   R8  R6 + f8 + u8                        R6's own next turn: B, from the stopped part, 177 (without it: R6's tail,
//                                           161); the queued rest is done with (not counted as given up)
// Then a dropping client's first turn on a full engine (spare_section): F1-F3 fill slots 0-2, Q1 (slot 3) has its read
// ahead as a spare in slot 4, Q2 = Q1 + fq + uq goes on from it, so slot 3 (Q1's reply as written) is a spare too: V,
// unrelated, takes it (no eviction counted), not the least recently used conversation's (F1's). Without the read ahead
// Q2 goes on in Q1's slot from its tail and V takes the empty slot 4: the same conversations kept either way.
// Every request's tokens and logprob bits equal those of an engine with the cache off (a cold read) and of the same
// engine without the read ahead (read_ahead 0, which gives the cached counts of before). --mtp N: the engines with MTP
// rounds (the head's own drafts: its cache after a read ahead equals a cold read's), against MTP with the cache off.
// --trunk8 1 --prompt-a8 N --prompt-moe4 1 --moe-sparse 1 --kv8 1 --trunk4 G --prompt-t4x2 1: the prompt-row options
// (prompt rows with other bits than decode rows): the read ahead reads every row in the prompt form, so R2 and R6 keep
// a cold read's bits; R3, which goes on from its slot's written rows, keeps only those of the engine without it.
// --kv-pool 1: the conversations in one pool all slots share (levers 20 / 33 and 31): the same slots, bits and counts, but
// Y evicts nothing (X's conversation goes on a shelf).
// Run: pwsh -File tools\gpu.ps1 -TimeoutSec 120 build\l53\bin\nano_ahead_test.exe [--models dir] [--mtp N] [options]
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "src/nano/engine.h"
#include "src/nano/read_ahead.h"
#include "src/text/tokenizer.h"

namespace {

using namespace fp4;
namespace tk = text::tekken;

class TestSink final : public Sink {
public:
    void progress(const Progress& p) override {
        std::lock_guard lock(mu_);
        if (calls++ == 0) first = p;
        last = p;
    }
    void tokens(std::span<const int32_t> ids, std::span<const TokenInfo> inf) override {
        std::lock_guard lock(mu_);
        out.insert(out.end(), ids.begin(), ids.end());
        info.insert(info.end(), inf.begin(), inf.end());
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
    std::vector<TokenInfo> info;
    Progress first, last;
    int calls = 0;
    Finish fin;
    bool finished = false;

private:
    std::mutex mu_;
    std::condition_variable cv_;
};

struct Got {
    std::vector<int32_t> out;
    std::vector<TokenInfo> info;
    Finish fin;
};

int failures = 0, checks = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) ++failures;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

bool submit(Engine& E, const char* name, const std::vector<int32_t>& ids, TestSink& sink) {
    RequestSpec r;
    r.ids = ids;
    r.sampling.temperature = 0.0f;
    r.max_tokens = 10;
    r.top_logprobs = 0;   // each token's logprob, so a row's bits show
    auto id = E.submit(r, &sink);
    if (!id) return std::printf("FAIL submit %s: %s\n", name, id.error().message.c_str()), false;
    return true;
}

bool collect(const char* name, TestSink& sink, Got& g) {
    if (!sink.wait(60)) return std::printf("FAIL %s did not finish\n", name), false;
    if (sink.fin.reason == FinishReason::error) return std::printf("FAIL %s: %s\n", name, sink.fin.error ? sink.fin.error : "error"), false;
    g.out = sink.out, g.info = sink.info, g.fin = sink.fin;
    return true;
}

bool ask(Engine& E, const char* name, const std::vector<int32_t>& ids, Got& g) {
    TestSink sink;
    return submit(E, name, ids, sink) && collect(name, sink, g);
}

bool same_bits(const Got& a, const Got& b) {
    if (a.out != b.out || a.info.size() != a.out.size() || b.info.size() != b.out.size()) return false;
    for (size_t t = 0; t < a.info.size(); ++t)
        if (std::memcmp(&a.info[t].logprob, &b.info[t].logprob, sizeof(float)) != 0) return false;
    return true;
}

std::vector<int32_t> cat(std::initializer_list<std::vector<int32_t>> parts) {
    std::vector<int32_t> v;
    for (const auto& p : parts) v.insert(v.end(), p.begin(), p.end());
    return v;
}

std::vector<int32_t> made_up(int n, int seed) {
    std::vector<int32_t> v;
    for (int k = 0; k < n; ++k) v.push_back(2000 + (seed * 7919 + k * 331) % 40000);
    return v;
}

// until the engine has finished `reads` read aheads (status() is published while it idles)
bool wait_reads(Engine& E, int64_t reads, int seconds) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
    while (std::chrono::steady_clock::now() < until) {
        if (E.status().cache.ahead_reads >= reads) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return false;
}

// The CPU part: the replies read ahead and their form.
void cpu_section(const text::Tokenizer& tok) {
    const std::vector<int32_t> end_ids = {tk::kEos};
    const std::vector<int32_t> prompt = {1, 3, 2000, 2001, 4};   // <s>[INST] .. [/INST]: no [THINK]
    std::vector<int32_t> content;
    tok.encode("Here is the answer.\n\n```cpp\nint main() { return 0; }\n```\n\nThe function returns zero, which tells the shell that the "
               "program ended without an error; any other value would mean that something went wrong.", content);
    const int nc = static_cast<int>(content.size());
    const std::vector<int32_t> thought = {tk::kThink, 3000, 3001, 3002, tk::kThinkEnd};
    const std::vector<int32_t> w = cat({thought, content, {tk::kEos}});
    nano::AheadSpan s = nano::ahead_content(prompt, w, end_ids, false, false, 32);
    check(nc >= 32 && s.begin == 5 && s.end == 5 + nc,
          std::format("content: a reply with its thinking and {} ids of content ended by </s>: read ahead [{}, {}) (expected [5, {}))", nc, s.begin,
                      s.end, 5 + nc));
    s = nano::ahead_content(prompt, cat({thought, content}), end_ids, true, false, 32);
    check(s.begin == 5 && s.end == 5 + nc, std::format("content: the same reply cut at max_tokens (no </s>): [{}, {})", s.begin, s.end));
    s = nano::ahead_content(prompt, cat({thought, content}), end_ids, false, false, 32);
    check(s.begin == s.end, "content: the reply without </s>, not cut: none");
    s = nano::ahead_content(cat({prompt, {tk::kThink, 3000, tk::kThinkEnd, 4000, tk::kEos, 3, 2002, 4}}), w, end_ids, false, false, 32);
    check(s.begin == s.end, "content: a prompt holding [THINK] (a client that sends replies back with their thinking): none");
    s = nano::ahead_content(prompt, cat({content, {tk::kEos}}), end_ids, false, false, 32);
    check(s.begin == s.end, "content: a reply without thinking (the slot holds it as the client sends it back): none");
    s = nano::ahead_content(prompt, cat({{3000, 3001, tk::kThinkEnd}, content, {tk::kEos}}), end_ids, false, true, 32);
    check(s.begin == 3 && s.end == 3 + nc, std::format("content: a request started inside its thinking (think_open): [{}, {})", s.begin, s.end));
    s = nano::ahead_content(prompt, cat({thought, content, {tk::kToolCalls, 5000, tk::kArgs, 5001, tk::kEos}}), end_ids, false, false, 32);
    check(s.begin == s.end, "content: a reply ending in a tool call: none");
    s = nano::ahead_content(prompt, cat({{tk::kThink, 3000, tk::kThinkEnd, tk::kThink, 3001, tk::kThinkEnd}, content, {tk::kEos}}), end_ids, false,
                            false, 32);
    check(s.begin == s.end, "content: a second thinking block: none");
    s = nano::ahead_content(prompt, cat({{tk::kThink, 3000}, content, {tk::kEos}}), end_ids, false, false, 32);
    check(s.begin == s.end, "content: thinking that never closed: none");
    s = nano::ahead_content(prompt, cat({thought, std::vector<int32_t>(content.begin(), content.begin() + 31), {tk::kEos}}), end_ids, false, false, 32);
    check(s.begin == s.end, "content: 31 ids of content (fewer than 32): none");

    check(!nano::holds_reply(prompt) && nano::holds_reply(cat({prompt, content, {tk::kEos}, {3, 2002, 4}})),
          "holds_reply: a first prompt holds no earlier reply, one with a reply sent back (its </s>) does");
    std::vector<int32_t> form;
    check(nano::ahead_form(&tok, content, form) && form == cat({content, {tk::kEos}}), "form: the tokenizer's own ids come back as they are, then </s>");
    // "Hello" as five byte tokens (ids 1000 + byte): the chat format tokenizes the text again
    std::vector<int32_t> bytes = {1000 + 'H', 1000 + 'e', 1000 + 'l', 1000 + 'l', 1000 + 'o'}, hello;
    tok.encode("Hello", hello);
    check(nano::ahead_form(&tok, bytes, form) && form == cat({hello, {tk::kEos}}) && hello.size() < bytes.size(),
          std::format("form: ids the tokenizer would not give ({} byte tokens) come back in its form ({} ids), then </s>", bytes.size(), hello.size()));
    check(!nano::ahead_form(&tok, std::vector<int32_t>{1000 + 'a', 1000 + 0xC3}, form), "form: content ending inside a character (invalid UTF-8): none");
    check(nano::ahead_form(nullptr, bytes, form) && form == cat({bytes, {tk::kEos}}), "form: without a tokenizer the ids as written, then </s>");
}

// The engines' part. mtp: MTP rounds (references with MTP, the cache off).
bool engine_section(const nano::EngineOptions& base, int mtp, bool row_options) {
    const std::vector<int32_t> P = {1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3, 14603, 1460, 1327, 9056, 1398, 10188, 1063, 4};
    const std::vector<int32_t> f1 = cat({made_up(29, 1), {tk::kEos}}), f4 = cat({made_up(99, 4), {tk::kEos}}), f8 = cat({made_up(99, 8), {tk::kEos}}),
                               u2 = {3, 4101, 4202, 4303, 4404, 4}, u3 = {3, 5101, 5202, 4}, u6 = {3, 6101, 6202, 6303, 4}, u8 = {3, 9101, 9202, 4},
                               X = {1, 36, 7101, 7202, 7303, 37, 3, 7404, 4}, Y = {1, 36, 8101, 8202, 37, 3, 8303, 4},
                               Z = {1, 36, 9301, 9302, 37, 3, 9303, 4}, W = {1, 36, 9401, 9402, 9403, 37, 3, 9404, 4};
    const std::vector<int32_t> r6 = cat({P, f1, u2, f4, u6}), r8 = cat({r6, f8, u8});
    const int nP = static_cast<int>(P.size()), T2 = nP + 30 + static_cast<int>(u2.size()), T6 = static_cast<int>(r6.size());
    // the hooks (the engine keeps its own copy of the options: they reach this through references)
    std::atomic<const std::vector<int32_t>*> give{nullptr};   // the form for the next request that ends (null: none)
    struct Stopper {
        Engine* E = nullptr;
        TestSink* sink = nullptr;
        const std::vector<int32_t>* ids = nullptr;
        std::atomic<bool> armed{false}, sent{false}, ok{true};
        std::atomic<int> done{0}, total{0};
    } st;
    nano::EngineOptions o = base;
    o.mtp = mtp;
    o.test_ahead = [&give](SlotId, std::span<const int32_t>, std::vector<int32_t>& form) {
        const std::vector<int32_t>* f = give.exchange(nullptr);
        if (!f) return false;
        form = *f;
        return true;
    };
    // after a read ahead's first piece (once armed): a request comes, on the engine's own thread as from a client
    o.test_ahead_piece = [&st](int done, int total) {
        if (!st.armed.exchange(false)) return;
        st.done = done, st.total = total;
        st.ok = submit(*st.E, "a request", *st.ids, *st.sink);
        st.sent = true;
    };

    struct Run {
        Got r1, x, r3, z, w, r2, y, r6, r8;
        CacheStatus after_r1, after_r2, end;
        int x_done = 0, x_total = 0, y_done = 0, y_total = 0;   // where X and Y stopped a read ahead
    };
    // a request that a read ahead's first piece lets in (on), or submitted by itself (off), and its end
    auto stopped_by = [&](Engine& E, bool on, const char* name, TestSink& sink, Got& g) -> bool {
        if (on) {
            const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(20);
            while (!st.sent && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(std::chrono::milliseconds(2));
            if (!st.sent || !st.ok) return std::printf("FAIL no read ahead ran a piece before %s, or it was not submitted\n", name), false;
        } else if (!submit(E, name, *st.ids, sink)) {
            return false;
        }
        const bool ok = collect(name, sink, g);
        st.armed = false;
        return ok;
    };
    auto arm = [&](Engine& E, bool on, const std::vector<int32_t>& ids, TestSink& sink) {
        st.E = &E, st.sink = &sink, st.ids = &ids, st.sent = false, st.ok = true;
        st.armed = on;   // the next piece run is the coming read ahead's first
    };
    auto run = [&](int read_ahead, bool cache, Run& g) -> bool {
        nano::EngineOptions e = o;
        e.cache = cache;
        e.read_ahead = read_ahead;
        auto opened = nano::open_engine(e);
        if (!opened) return std::printf("FAIL open (read_ahead %d, cache %d): %s\n", read_ahead, cache, opened.error().message.c_str()), false;
        Engine& E = **opened;
        const bool on = read_ahead != 0 && cache;
        TestSink xs, ys, rs;
        arm(E, on, X, xs);
        give = &f1;
        if (!ask(E, "R1", P, g.r1) || !stopped_by(E, on, "X", xs, g.x)) return false;
        g.x_done = st.done, g.x_total = st.total;
        if (on && !wait_reads(E, 1, 20)) return std::printf("FAIL the read ahead of R1's reply did not end\n"), false;
        g.after_r1 = E.status().cache;
        give = nullptr;
        if (!ask(E, "R3", cat({P, g.r1.out, u3}), g.r3) || !ask(E, "Z", Z, g.z) || !ask(E, "W", W, g.w)) return false;
        arm(E, on, Y, ys);
        give = &f4;
        if (!ask(E, "R2", cat({P, f1, u2}), g.r2)) return false;
        g.after_r2 = E.status().cache;
        if (!stopped_by(E, on, "Y", ys, g.y)) return false;
        g.y_done = st.done, g.y_total = st.total;
        if (on && !wait_reads(E, 2, 20)) return std::printf("FAIL the read ahead of R2's reply did not end after Y\n"), false;
        arm(E, on, r8, rs);
        give = &f8;
        if (!ask(E, "R6", r6, g.r6) || !stopped_by(E, on, "R8", rs, g.r8)) return false;
        give = nullptr;
        g.end = E.status().cache;
        return true;
    };
    std::printf("engines: mtp %d, 5 slots, prompt chunks of %d, read ahead pieces of %d (trunk8 %d, prompt_a8 %d, prompt_moe4 %d, moe_sparse %d, "
                "kv8 %d, trunk4 %u, prompt_t4x2 %d)\n",
                mtp, o.prompt_chunk, o.read_ahead_piece, o.trunk8, o.prompt_a8, o.prompt_moe4, o.moe_sparse, o.kv8, o.trunk4, o.prompt_t4x2);
    Run cold, off, on;
    if (!run(1, false, cold) || !run(0, true, off) || !run(1, true, on)) return false;
    const char* names[] = {"R1", "X", "R3", "Z", "W", "R2", "Y", "R6", "R8"};
    const Got* gc[] = {&cold.r1, &cold.x, &cold.r3, &cold.z, &cold.w, &cold.r2, &cold.y, &cold.r6, &cold.r8};
    const Got* gf[] = {&off.r1, &off.x, &off.r3, &off.z, &off.w, &off.r2, &off.y, &off.r6, &off.r8};
    const Got* gn[] = {&on.r1, &on.x, &on.r3, &on.z, &on.w, &on.r2, &on.y, &on.r6, &on.r8};
    constexpr int kN = 9, kR3 = 2;
    for (int k = 0; k < kN; ++k) {
        if (row_options && k == kR3)   // R3 goes on from decode rows: not a cold read's bits with these options, either way
            check(same_bits(*gn[k], *gf[k]),
                  std::format("{}: the tokens and logprob bits of the engine without the read ahead ({} tokens)", names[k], gf[k]->out.size()));
        else
            check(same_bits(*gn[k], *gc[k]) && same_bits(*gf[k], *gc[k]),
                  std::format("{}: the tokens and logprob bits of a cold read, with the read ahead and without ({} tokens)", names[k], gc[k]->out.size()));
    }
    const int n1 = static_cast<int>(cold.r1.out.size());
    // where each resumed, without the read ahead and with it
    const int want_off[kN] = {0, 0, nP + n1 - 1, 0, 0, nP - 2, 0, T2 - 2, T6 - 2};
    const int want_on[kN] = {0, 0, nP + n1 - 1, 0, 0, nP + 30, 0, T2 + 100, T6 - 2 + 16};
    for (int k = 0; k < kN; ++k)
        check(gf[k]->fin.cached_tokens == want_off[k] && gn[k]->fin.cached_tokens == want_on[k],
              std::format("{}: {} tokens from the cache without the read ahead (expected {}), {} with it (expected {})", names[k],
                          gf[k]->fin.cached_tokens, want_off[k], gn[k]->fin.cached_tokens, want_on[k]));
    const int A = on.r1.fin.slot, B = on.r2.fin.slot;
    check(on.r3.fin.slot == A, std::format("R3 (the reply as written) in R1's slot {} (its own state): slot {}", A, on.r3.fin.slot));
    check(B != A && on.x.fin.slot != B && on.x.fin.slot != A,
          std::format("R2 in the spare read ahead's slot {}, not R1's ({}); X took an empty slot ({}), not the spare's", B, A, on.x.fin.slot));
    check(on.x_done == nP - 2 + 16 && on.x_total == nP + 30,
          std::format("X came after R1's read ahead's first piece: {} of {} rows read", on.x_done, on.x_total));
    check(on.y.fin.slot == on.x.fin.slot && off.y.fin.slot == off.x.fin.slot,
          std::format("Y took the least recently used conversation's slot (X's {}), not R2's with its read ahead ({}): slot {}", on.x.fin.slot, B,
                      on.y.fin.slot));
    check(on.y_done == T2 - 2 + 16 && on.y_total == T2 + 100,
          std::format("Y came after R2's read ahead's first piece: {} of {} rows read", on.y_done, on.y_total));
    check(on.r6.fin.slot == B && on.r8.fin.slot == B,
          std::format("R2's and R6's read aheads in their reply's slot {}: R6 in slot {}, R8 in slot {}", B, on.r6.fin.slot, on.r8.fin.slot));
    check(st.done == T6 - 2 + 16 && st.total == T6 + 100,
          std::format("R8 came after R6's read ahead's first piece: {} of {} rows read", st.done.load(), st.total.load()));
    const CacheStatus& c1 = on.after_r1;
    check(c1.ahead_reads == 1 && c1.ahead_cancelled == 1 && c1.ahead_tokens == 32 && c1.ahead_hits == 0 && c1.ahead_part_max_ms > 0 && c1.forks == 1,
          std::format("after R1 and X: {} read ahead ended, {} stopped, {} tokens (expected 32: R1's last 2 and f1, from a copy of its tail: {} "
                      "copies), longest piece {:.2f} ms",
                      c1.ahead_reads, c1.ahead_cancelled, c1.ahead_tokens, c1.forks, c1.ahead_part_max_ms));
    const CacheStatus& c2 = on.after_r2;
    check(c2.ahead_hits == 1 && c2.ahead_used == 32 && c2.ahead_dropped == 0,
          std::format("after R2: {} request went on from a read ahead, {} tokens it did not read (expected 32), {} given up", c2.ahead_hits,
                      c2.ahead_used, c2.ahead_dropped));
    const CacheStatus& c = on.end;
    check(c.ahead_reads == 2 && c.ahead_cancelled == 3 && c.ahead_tokens == 32 + 102 + 16 && c.ahead_hits == 3 && c.ahead_used == 32 + 102 + 16 &&
              c.ahead_dropped == 0 && c.evictions == !base.kv_pool && off.end.evictions == !base.kv_pool && c.forks == 1,
          std::format("at the end: {} read aheads ended, {} stopped, {} tokens read (expected 150), {} used by {} requests (expected 150 by 3), "
                      "{} given up, {} evictions (Y; without the read ahead {}), {} copies; {:.1f} ms in all, longest piece {:.2f} ms",
                      c.ahead_reads, c.ahead_cancelled, c.ahead_tokens, c.ahead_used, c.ahead_hits, c.ahead_dropped, c.evictions, off.end.evictions,
                      c.forks, c.ahead_ms, c.ahead_part_max_ms));
    check(off.end.ahead_reads == 0 && off.end.ahead_tokens == 0 && cold.end.ahead_reads == 0,
          std::format("read_ahead 0, and the cache off: no read ahead ({}, {})", off.end.ahead_reads, cold.end.ahead_reads));
    return true;
}

// A dropping client's first turn, then an unrelated request on a full engine (see the top).
bool spare_section(const nano::EngineOptions& base, int mtp) {
    const std::vector<int32_t> Q = {1, 36, 9501, 9502, 9503, 37, 3, 9504, 4}, fq = cat({made_up(39, 12), {tk::kEos}}), uq = {3, 9601, 9602, 4};
    const std::vector<std::vector<int32_t>> reqs = {{1, 36, 9701, 37, 3, 9702, 4},
                                                    {1, 36, 9711, 9712, 37, 3, 9713, 4},
                                                    {1, 36, 9721, 9722, 9723, 37, 3, 9724, 4},
                                                    Q,
                                                    cat({Q, fq, uq}),
                                                    {1, 36, 9801, 9802, 37, 3, 9803, 4}};
    const char* names[] = {"F1", "F2", "F3", "Q1", "Q2", "V"};
    constexpr int kN = 6, kQ1 = 3, kQ2 = 4, kV = 5;
    std::atomic<const std::vector<int32_t>*> give{nullptr};
    nano::EngineOptions o = base;
    o.mtp = mtp;
    o.test_ahead = [&give](SlotId, std::span<const int32_t>, std::vector<int32_t>& form) {
        const std::vector<int32_t>* f = give.exchange(nullptr);
        if (!f) return false;
        form = *f;
        return true;
    };
    Got g[3][kN];
    CacheStatus cs[3];
    for (int e = 0; e < 3; ++e) {   // the cache off, the read ahead off, on
        nano::EngineOptions x = o;
        x.cache = e > 0;
        x.read_ahead = e == 2 ? 1 : 0;
        auto opened = nano::open_engine(x);
        if (!opened) return std::printf("FAIL open (spare section, engine %d): %s\n", e, opened.error().message.c_str()), false;
        Engine& E = **opened;
        for (int k = 0; k < kN; ++k) {
            give = k == kQ1 ? &fq : nullptr;
            if (!ask(E, names[k], reqs[static_cast<size_t>(k)], g[e][k])) return false;
            if (k == kQ1 && e == 2 && !wait_reads(E, 1, 20)) return std::printf("FAIL the read ahead of Q1's reply did not end\n"), false;
        }
        cs[e] = E.status().cache;
    }
    for (int k = 0; k < kN; ++k)
        check(same_bits(g[2][k], g[0][k]) && same_bits(g[1][k], g[0][k]),
              std::format("spare: {}: the tokens and logprob bits of a cold read, with the read ahead and without", names[k]));
    const int nQ = static_cast<int>(Q.size());
    check(g[2][kQ2].fin.cached_tokens == nQ + 40 && g[1][kQ2].fin.cached_tokens == nQ - 2 && g[2][kQ2].fin.slot != g[2][kQ1].fin.slot,
          std::format("spare: Q2 from the spare read ahead in slot {}: {} cached (expected {}; without it {}, expected {})", g[2][kQ2].fin.slot,
                      g[2][kQ2].fin.cached_tokens, nQ + 40, g[1][kQ2].fin.cached_tokens, nQ - 2));
    check(g[2][kV].fin.slot == g[2][kQ1].fin.slot && g[2][kV].fin.slot != g[2][0].fin.slot && cs[2].evictions == 0,
          std::format("spare: V took Q1's slot {} (its reply as written, a spare once Q2 went on without it), not F1's {}: slot {}, {} evictions",
                      g[2][kQ1].fin.slot, g[2][0].fin.slot, g[2][kV].fin.slot, cs[2].evictions));
    check(g[1][kQ2].fin.slot == g[1][kQ1].fin.slot && g[1][kV].fin.slot != g[1][kQ1].fin.slot && g[1][kV].fin.slot != g[1][0].fin.slot &&
              cs[1].evictions == 0,
          std::format("spare: without the read ahead Q2 went on in Q1's slot {} (slot {}), V took the empty one (slot {}), {} evictions",
                      g[1][kQ1].fin.slot, g[1][kQ2].fin.slot, g[1][kV].fin.slot, cs[1].evictions));
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    nano::EngineOptions o;
    o.max_context = 512;
    o.prompt_chunk = 64;
    o.end_block = 2;
    o.slots = 5;
    o.snapshots = 3;
    o.snap_stride = 0;
    o.slot_keep = 4;
    o.repeat = 1;
    o.read_ahead_ms = 50;
    o.read_ahead_piece = 16;
    int mtp = 0;
    for (int i = 1; i + 1 < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--models") o.model_dir = argv[++i];
        else if (a == "--mtp") mtp = std::atoi(argv[++i]);
        else if (a == "--kv-pool") o.kv_pool = std::atoi(argv[++i]) != 0, o.kv_share = 1, o.test_kv_pool = 512ull << 20;
        else if (a == "--trunk8") o.trunk8 = std::atoi(argv[++i]) != 0;
        else if (a == "--prompt-a8") o.prompt_a8 = std::atoi(argv[++i]);
        else if (a == "--prompt-moe4") o.prompt_moe4 = std::atoi(argv[++i]) != 0;
        else if (a == "--moe-sparse") o.moe_sparse = std::atoi(argv[++i]) != 0;
        else if (a == "--kv8") o.kv8 = std::atoi(argv[++i]) != 0;
        else if (a == "--trunk4") o.trunk4 = static_cast<unsigned>(std::atoi(argv[++i]));
        else if (a == "--prompt-t4x2") o.prompt_t4x2 = std::atoi(argv[++i]) != 0;
    }
    const bool row_options = o.prompt_a8 > 0 || o.prompt_moe4 || (o.trunk4 != 0 && o.prompt_t4x2);
    text::Tokenizer tok;
    std::string terr;
    if (!tok.load(o.model_dir, &terr)) return std::printf("FAIL tokenizer: %s\n", terr.c_str()), 1;
    cpu_section(tok);
    if (!engine_section(o, mtp, row_options) || !spare_section(o, mtp)) return 1;
    std::printf("%s: %d checks, %d failed\n", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}
