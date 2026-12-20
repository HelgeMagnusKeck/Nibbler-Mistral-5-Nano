// think_tests.cpp - the engine's own ends of the thinking (M8, src/server/engine_api.h ThinkControl): the wrap-up at
// the budget, `close` at a loop or in place of an end token, the forced call's opening after </think>, written as
// forced rows of the next round. The server's think cases (tests/server, against the FakeEngine) run here against the
// real engine, plus what only the real engine can show: the state stays exact.
//
//   forward_tests think [batch]   through engine::Batch (4 slots, cache on): each case's ids are checked against the
//                    contract, and the model's tokens after the engine's own ids must equal a reference request
//                    whose prompt is the prompt plus everything delivered up to there (no ThinkControl; read fresh
//                    and through the conversation cache): so the forced rows left the state a plain read leaves.
//                    Drafting off == on; sampled; the four cases at once == each alone; long forced runs at once
//                    (the window trims them).
//   forward_tests think cache     the next turn after a reply with forced ids: resumed from the cache == read fresh
//                    (tokens and state fingerprints), for the wrap-up, the end-token close and a split forced run.
//   forward_tests think engine    through fp4::Engine (RealEngine): think_control() is on, forced ids carry TokenInfo
//                    logprob 0 and no alternatives, predicted_n counts them, the end token is not delivered.
#include "src/model/devdirs.h"
#ifdef _WIN32
#include <windows.h>
#else
#include "src/sys/linux.h"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <format>
#include <string>
#include <vector>

#include "src/engine/batch.h"
#include "src/engine/cache.h"
#include "src/engine/core.h"
#include "src/engine/generate.h"
#include "src/server/engine_api.h"
#include "src/text/tokenizer.h"
#include "tests/forward/common.h"

using namespace fp4;
using namespace fp4::ftest;
using Clock = std::chrono::steady_clock;

namespace {

const std::string kModel = ::fp4::model::dev_model_dir();
constexpr int32_t kThinkEnd = 248069;
// The server's wrap-up (src/server/generate.cpp kWrapUp, Basalt's).
constexpr const char* kWrapUp = "\n\nI have thought about this long enough; time to give my answer.</think>";
constexpr const char* kHardQuestion =
    "Implement a lock-free single-producer/single-consumer ring buffer in C++20 with try_push/try_pop and correct "
    "memory ordering. Explain the memory ordering briefly, then give the code.";

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

std::string fp_str(const engine::Fingerprint& f) {
    return std::format("pos {} gdn {:016x} tail {:016x} kv {:016x} ring {:016x} draft {:016x}", f.pos, f.gdn, f.tail, f.kv,
                       f.ring, f.draft);
}

struct Outcome {
    std::vector<int32_t> tokens;
    std::vector<uint8_t> forced;     // per token
    engine::BatchDone done;
    engine::Fingerprint fp;          // after the prompt read
    bool have_fp = false;
    int forced_rounds = 0;
};

struct Job {
    std::vector<int32_t> prompt;
    engine::GenConfig cfg;
};

bool run_jobs(engine::Core& core, engine::ConvCache* cache, const std::vector<Job>& jobs, std::vector<Outcome>& out,
              bool fingerprints) {
    engine::BatchConfig bc;
    engine::Batch batch(core, cache, bc);
    out.assign(jobs.size(), Outcome{});
    std::vector<bool> finished(jobs.size(), false);
    for (size_t i = 0; i < jobs.size(); ++i) {
        engine::BatchRequest r;
        r.prompt = jobs[i].prompt;
        r.cfg = jobs[i].cfg;
        r.tokens = [&, i](const engine::Round& rd) {
            Outcome& o = out[i];
            o.tokens.insert(o.tokens.end(), rd.tokens.begin(), rd.tokens.end());
            if (rd.forced.empty()) o.forced.insert(o.forced.end(), rd.tokens.size(), 0);
            else o.forced.insert(o.forced.end(), rd.forced.begin(), rd.forced.end());
            o.forced_rounds += !rd.forced.empty() && rd.forced.front();
        };
        r.done = [&, i](const engine::BatchDone& d) {
            out[i].done = d;
            finished[i] = true;
        };
        if (fingerprints)
            r.prompt_read = [&, i](int slot) {
                std::string e;
                out[i].have_fp = core.fingerprint(slot, &out[i].fp, &e);
            };
        batch.add(std::move(r));
    }
    while (std::find(finished.begin(), finished.end(), false) != finished.end()) {
        std::string err;
        if (!batch.step(&err)) {
            std::printf("ERROR: batch: %s\n", err.c_str());
            return false;
        }
    }
    for (size_t i = 0; i < jobs.size(); ++i)
        if (out[i].done.finish == engine::kDoneError) {
            std::printf("ERROR: request %zu: %s\n", i, out[i].done.error.c_str());
            return false;
        }
    return true;
}

struct Rig {
    text::Tokenizer tok;
    std::unique_ptr<engine::Core> core;
    std::unique_ptr<engine::ConvCache> cache;
    Checks ck;

    bool open() {
        std::string err;
        if (!tok.load(kModel, &err)) return std::printf("ERROR: tokenizer: %s\n", err.c_str()), false;
        engine::CoreOptions o;
        o.slots = 4;
        o.max_context = 8192;
        o.kv_gib = 1.0;
        o.test_hooks = true;
        o.snapshots = 16;
        o.chunk_parts = true;
        o.multi_draft = true;
        o.verbose = false;
        engine::Core::pin_launch_thread();
        const auto t = Clock::now();
        core = engine::Core::open(o, &err);
        if (!core) return std::printf("ERROR: %s\n", err.c_str()), false;
        std::printf("precision: %s\nengine ready in %.2f s\n", engine::stage_name(core->stage2()).c_str(), ms_since(t) / 1000);
        cache = std::make_unique<engine::ConvCache>(*core);
        return true;
    }
    std::vector<int32_t> ids(const std::string& text) const {
        std::vector<int32_t> v;
        tok.encode_with_special(text, v);
        return v;
    }
    std::string text(std::span<const int32_t> v) const {
        std::string s;
        tok.decode(v, s);
        for (char& c : s)
            if (c == '\n') c = '|';
        return s;
    }
    // A chat turn that ends inside an open <think> (the template's generation prompt with thinking on).
    std::vector<int32_t> thinking_prompt(const std::string& q) const {
        return ids("<|im_start|>user\n" + q + "<|im_end|>\n<|im_start|>assistant\n<think>");
    }
    // A turn with the thinking already closed: the model answers and ends with <|im_end|>. Sent with
    // ThinkControl::thinking set (the engine takes the flag as given), it shows the end token and loop rules.
    std::vector<int32_t> answer_prompt(const std::string& q) const {
        return ids("<|im_start|>user\n" + q + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    }
    bool run1(const Job& j, Outcome& o, engine::ConvCache* c = nullptr, bool fp = false) {
        std::vector<Outcome> out;
        if (!run_jobs(*core, c, {j}, out, fp)) return false;
        o = out[0];
        return true;
    }
    // The model's tokens after position k of `o` (prompt + o.tokens[0..k) as the prompt, no ThinkControl, same
    // sampling) read fresh and through the cache, against o.tokens[k..].
    void reference(const char* what, const Job& j, const Outcome& o, size_t k) {
        if (k >= o.tokens.size()) {
            ck.expect(false, "%s: nothing after position %zu to compare", what, k);
            return;
        }
        Job r = j;
        r.prompt.insert(r.prompt.end(), o.tokens.begin(), o.tokens.begin() + static_cast<ptrdiff_t>(k));
        r.cfg.think = engine::ThinkConfig{};
        r.cfg.max_tokens = static_cast<int>(o.tokens.size() - k);
        const std::vector<int32_t> want(o.tokens.begin() + static_cast<ptrdiff_t>(k), o.tokens.end());
        for (int pass = 0; pass < 2; ++pass) {
            Outcome f;
            if (!run1(r, f, pass ? cache.get() : nullptr)) {
                ck.expect(false, "%s: reference run failed", what);
                return;
            }
            const size_t n = std::min(f.tokens.size(), want.size());
            size_t same = 0;
            while (same < n && f.tokens[same] == want[same]) ++same;
            const bool ok = same == want.size();
            std::printf("    reference %s from position %zu: %zu of %zu tokens equal%s\n", pass ? "via the cache" : "read fresh", k,
                        same, want.size(), pass ? std::format(" ({} cached)", f.done.cached).c_str() : "");
            ck.expect(ok, "%s: the model's tokens after the forced ids differ from a %s reference at %zu: '%s' vs '%s'", what,
                      pass ? "cached" : "fresh", same, text(std::span(want).subspan(same, std::min<size_t>(8, want.size() - same))).c_str(),
                      same < f.tokens.size() ? text(std::span(f.tokens).subspan(same, std::min<size_t>(8, f.tokens.size() - same))).c_str() : "");
        }
    }
};

engine::GenConfig config(int max_tokens, float temperature = 0.0f) {
    engine::GenConfig c;
    c.max_tokens = max_tokens;
    c.sampling.temperature = temperature;
    if (temperature > 0) c.sampling.top_p = 0.95f, c.sampling.top_k = 20, c.sampling.seed = 7;
    return c;
}

size_t find_id(const std::vector<int32_t>& v, int32_t id, size_t from = 0) {
    for (size_t i = from; i < v.size(); ++i)
        if (v[i] == id) return i;
    return std::string::npos;
}

bool starts_at(const std::vector<int32_t>& v, size_t at, const std::vector<int32_t>& w) {
    return at + w.size() <= v.size() && std::equal(w.begin(), w.end(), v.begin() + static_cast<ptrdiff_t>(at));
}

// The cases, shared by the groups.
struct Cases {
    Job budget, sampled, split, endtok, loop, after, budget_after;
    std::vector<int32_t> wrap, close, opening, long_wrap;
    static constexpr int kBudget = 60;
};

Cases make_cases(const Rig& rig) {
    Cases c;
    c.wrap = rig.ids(kWrapUp);
    c.close = {kThinkEnd};
    c.opening = rig.ids("\n\n<tool_call>\n<function=answer>\n<parameter=text>\n");
    c.long_wrap = rig.ids("\n\nI have thought about this long enough. Before I answer, a short summary of where I stand: the "
                          "design is clear, the memory ordering is settled, and the tests are planned. Time to give my "
                          "answer now.</think>");
    auto think = [&](std::vector<int32_t> wrap, std::vector<int32_t> after, int budget, int loop = 0) {
        engine::ThinkConfig t;
        t.thinking = true;
        t.budget = budget;
        t.loop_tokens = loop;
        t.wrap = std::move(wrap);
        t.close = c.close;
        t.after = std::move(after);
        return t;
    };
    c.budget = {rig.thinking_prompt(kHardQuestion), config(Cases::kBudget + 16 + 40)};
    c.budget.cfg.think = think(c.wrap, {}, Cases::kBudget);
    c.sampled = {rig.thinking_prompt(kHardQuestion), config(Cases::kBudget + 16 + 40, 0.7f)};
    c.sampled.cfg.think = think(c.wrap, {}, Cases::kBudget);
    c.split = {rig.thinking_prompt("Explain how a B-tree insertion splits nodes, with a small example."), config(Cases::kBudget + 80)};
    c.split.cfg.think = think(c.long_wrap, c.opening, Cases::kBudget);
    c.endtok = {rig.answer_prompt("Say hello in three words."), config(40)};
    c.endtok.cfg.think = think(c.wrap, {}, 0);
    c.loop = {rig.answer_prompt("Write the word go 60 times, separated by single spaces, and nothing else."), config(48)};
    c.loop.cfg.think = think(c.wrap, {}, 0, 8);
    c.after = {rig.thinking_prompt("What is 2+3? Reply with just the number."), config(600)};
    c.after.cfg.think = think(c.wrap, c.opening, 0);
    c.budget_after = {rig.thinking_prompt(kHardQuestion), config(Cases::kBudget + 16 + 40)};
    c.budget_after.cfg.think = think(c.wrap, c.opening, Cases::kBudget);
    return c;
}

// Checks one think run against the contract; returns the position after the engine's own ids (npos: none found).
size_t check_contract(Rig& rig, const char* what, const Job& j, const Outcome& o) {
    const engine::ThinkConfig& t = j.cfg.think;
    Checks& ck = rig.ck;
    const auto& v = o.tokens;
    size_t forced_n = 0;
    for (uint8_t f : o.forced) forced_n += f;
    std::printf("  %s: %zu tokens (%zu written by the engine, %d forced rounds), finish %d, %d rounds\n", what, v.size(),
                forced_n, o.forced_rounds, o.done.finish, o.done.rounds);
    ck.expect(o.forced.size() == v.size(), "%s: forced flags for %zu of %zu tokens", what, o.forced.size(), v.size());
    ck.expect(o.done.generated == static_cast<int>(v.size()), "%s: generated %d, delivered %zu", what, o.done.generated, v.size());
    ck.expect(static_cast<int>(v.size()) <= j.cfg.max_tokens, "%s: %zu tokens over max_tokens %d", what, v.size(), j.cfg.max_tokens);
    const size_t end = find_id(v, kThinkEnd);
    // the thinking's end and what the engine wrote there
    std::vector<int32_t> own;
    size_t at = std::string::npos;
    if (t.budget > 0 && (end == std::string::npos || end >= static_cast<size_t>(t.budget))) {
        at = static_cast<size_t>(t.budget);
        own = t.wrap;
    } else if (t.loop_tokens > 0) {
        for (size_t i = 0; i + t.loop_tokens <= v.size() && at == std::string::npos; ++i)
            if (std::all_of(v.begin() + static_cast<ptrdiff_t>(i), v.begin() + static_cast<ptrdiff_t>(i + t.loop_tokens),
                            [&](int32_t x) { return x == v[i]; }))
                at = i + static_cast<size_t>(t.loop_tokens);
        own = t.close;
        ck.expect(at != std::string::npos && at <= end, "%s: no run of %d equal tokens before the first </think>", what, t.loop_tokens);
    } else if (end != std::string::npos) {
        at = end + 1;   // the model's own </think>, or `close` in place of an end token
        if (o.forced[end]) at = end, own = t.close;
    }
    own.insert(own.end(), t.after.begin(), t.after.end());
    if (at == std::string::npos) {
        ck.expect(false, "%s: the thinking never ended (%s...)", what, rig.text(std::span(v).first(std::min<size_t>(v.size(), 30))).c_str());
        return at;
    }
    const size_t room = std::min(own.size(), v.size() - std::min(v.size(), at));
    const bool own_ok = starts_at(v, at, std::vector<int32_t>(own.begin(), own.begin() + static_cast<ptrdiff_t>(room)));
    size_t flagged = 0;
    for (size_t i = 0; i < v.size(); ++i) flagged += o.forced[i] && (i < at || i >= at + own.size());
    std::printf("    thinking tokens before the engine took over: %zu; its %zu ids %s; '%s'\n", at, own.size(),
                own_ok ? "follow" : "DO NOT follow", rig.text(std::span(v).subspan(at > 6 ? at - 6 : 0, std::min<size_t>(v.size() - (at > 6 ? at - 6 : 0), 6 + own.size() + 6))).c_str());
    ck.expect(own_ok, "%s: the engine's ids do not follow at %zu", what, at);
    ck.expect(flagged == 0, "%s: %zu tokens flagged as forced outside the engine's ids", what, flagged);
    ck.expect(forced_n == room, "%s: %zu tokens flagged, %zu expected", what, forced_n, room);
    for (size_t i = 0; i < std::min(at, v.size()); ++i)
        if (v[i] == engine::kEndOfTurn || v[i] == engine::kEndOfText) {
            ck.expect(false, "%s: an end token was delivered inside the thinking at %zu", what, i);
            break;
        }
    return at + own.size();
}

int run_batch_cases() {
    Rig rig;
    if (!rig.open()) return 1;
    Cases c = make_cases(rig);
    std::printf("wrap-up %zu ids, long wrap-up %zu, call opening %zu\n", c.wrap.size(), c.long_wrap.size(), c.opening.size());
    const auto t0 = Clock::now();
    struct Named {
        const char* name;
        const Job* job;
        Outcome out;
        size_t after = 0;
    };
    std::vector<Named> runs = {{"budget 60 (greedy)", &c.budget},
                               {"budget 60 (sampled T 0.7)", &c.sampled},
                               {"budget 60, long wrap-up + call opening (split rows)", &c.split},
                               {"end token inside the thinking", &c.endtok},
                               {"loop of 8 equal tokens", &c.loop},
                               {"call opening after the model's </think>", &c.after},
                               {"budget 60 + call opening", &c.budget_after}};
    for (Named& r : runs) {
        if (!rig.run1(*r.job, r.out, rig.cache.get())) return 1;
        r.after = check_contract(rig, r.name, *r.job, r.out);
        if (r.after != std::string::npos) rig.reference(r.name, *r.job, r.out, r.after);
    }
    // drafting off == on (greedy)
    {
        Job nd = c.budget;
        nd.cfg.draft = nd.cfg.dflash = false;
        Outcome o;
        if (!rig.run1(nd, o)) return 1;
        std::printf("  budget 60 without drafts: %zu tokens in %d rounds (with drafts %d rounds)\n", o.tokens.size(), o.done.rounds,
                    runs[0].out.done.rounds);
        rig.ck.expect(o.tokens == runs[0].out.tokens, "drafting off != on with the wrap-up");
    }
    // the four short cases at once == each alone
    {
        std::vector<Job> jobs = {c.budget, c.endtok, c.loop, c.split};
        std::vector<Outcome> out;
        if (!run_jobs(*rig.core, rig.cache.get(), jobs, out, false)) return 1;
        const size_t idx[] = {0, 3, 4, 2};
        for (size_t i = 0; i < 4; ++i)
            rig.ck.expect(out[i].tokens == runs[idx[i]].out.tokens, "at once: '%s' differs from its run alone", runs[idx[i]].name);
        std::printf("  4 at once (budget, end token, loop, split): %s\n", rig.ck.failed ? "see failures" : "each equal to its run alone");
    }
    // long forced runs of several requests at once: more forced rows than the window holds
    {
        std::vector<Job> jobs;
        const char* qs[] = {"Explain how a B-tree insertion splits nodes, with a small example.",
                            "Explain how a hash map with open addressing handles deletions.",
                            "Explain how TCP slow start and congestion avoidance work together.",
                            "Explain how a garbage collector with three colours marks objects."};
        for (const char* q : qs) {
            Job j{rig.thinking_prompt(q), config(30 + 3 * static_cast<int>(c.long_wrap.size()))};
            j.cfg.think = c.split.cfg.think;
            j.cfg.think.budget = 20;
            j.cfg.think.wrap.clear();
            for (int k = 0; k < 3; ++k) j.cfg.think.wrap.insert(j.cfg.think.wrap.end(), c.long_wrap.begin(), c.long_wrap.end() - 1);
            j.cfg.think.wrap.push_back(kThinkEnd);
            j.cfg.think.after.clear();
            jobs.push_back(j);
        }
        std::vector<Outcome> together, alone(4);
        if (!run_jobs(*rig.core, nullptr, jobs, together, false)) return 1;
        for (size_t i = 0; i < 4; ++i) {
            if (!rig.run1(jobs[i], alone[i])) return 1;
            const size_t after = check_contract(rig, std::format("long forced run {}", i + 1).c_str(), jobs[i], alone[i]);
            rig.ck.expect(together[i].tokens == alone[i].tokens, "4 long forced runs at once: request %zu differs from alone", i + 1);
            if (i == 0 && after != std::string::npos) rig.reference("long forced run 1", jobs[i], alone[i], after);
        }
        std::printf("  4 long forced runs (%zu ids each) at once: %s\n", jobs[0].cfg.think.wrap.size(),
                    std::equal(together.begin(), together.end(), alone.begin(), [](const Outcome& a, const Outcome& b) { return a.tokens == b.tokens; })
                        ? "each equal to its run alone" : "DIFFER");
    }
    std::printf("think batch: %.1f s\n%d checks passed, %d failed\nRESULT %s\n", ms_since(t0) / 1000, rig.ck.passed, rig.ck.failed,
                rig.ck.failed ? "FAIL" : "PASS");
    return rig.ck.failed ? 1 : 0;
}

int run_cache_cases() {
    Rig rig;
    if (!rig.open()) return 1;
    Cases c = make_cases(rig);
    const auto t0 = Clock::now();
    struct Named {
        const char* name;
        const Job* job;
    };
    const Named cases[] = {{"wrap-up", &c.budget}, {"end token -> close", &c.endtok}, {"split forced run + opening", &c.split},
                           {"loop -> close", &c.loop}};
    for (const Named& n : cases) {
        Outcome first;
        if (!rig.run1(*n.job, first, rig.cache.get())) return 1;
        check_contract(rig, n.name, *n.job, first);
        // the next turn: the reply sent back verbatim, then a user message
        std::vector<int32_t> p = n.job->prompt;
        std::vector<int32_t> reply = first.tokens;
        if (!reply.empty() && reply.back() == engine::kEndOfTurn) reply.pop_back();
        p.insert(p.end(), reply.begin(), reply.end());
        const std::vector<int32_t> tail = rig.ids("<|im_end|>\n<|im_start|>user\nThanks. Now say it in one sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        p.insert(p.end(), tail.begin(), tail.end());
        Job next{p, config(24)};
        Outcome fresh, cached;
        if (!rig.run1(next, fresh, nullptr, true) || !rig.run1(next, cached, rig.cache.get(), true)) return 1;
        const bool tok_ok = fresh.tokens == cached.tokens;
        const bool fp_ok = fresh.have_fp && cached.have_fp && fresh.fp == cached.fp;
        const int want = static_cast<int>(n.job->prompt.size() + first.tokens.size()) - 1;
        std::printf("  next turn after '%s': prompt %d, cached %d (expected >= %d), tokens %s, state %s\n", n.name,
                    cached.done.prompt_tokens, cached.done.cached, want, tok_ok ? "equal" : "DIFFER", fp_ok ? "equal" : "DIFFERS");
        if (!fp_ok) std::printf("      fresh  %s\n      cached %s\n", fp_str(fresh.fp).c_str(), fp_str(cached.fp).c_str());
        rig.ck.expect(tok_ok, "%s: next turn's tokens differ with the cache", n.name);
        rig.ck.expect(fp_ok, "%s: next turn's state differs with the cache", n.name);
        rig.ck.expect(cached.done.cached >= want, "%s: %d tokens from the cache, expected >= %d", n.name, cached.done.cached, want);
    }
    std::printf("think cache: %.1f s\n%d checks passed, %d failed\nRESULT %s\n", ms_since(t0) / 1000, rig.ck.passed, rig.ck.failed,
                rig.ck.failed ? "FAIL" : "PASS");
    return rig.ck.failed ? 1 : 0;
}

// ------------------------------------------------------------------------------------------------ through fp4::Engine

class ThinkSink final : public Sink {
public:
    void tokens(std::span<const int32_t> ids, std::span<const TokenInfo> info) override {
        got.insert(got.end(), ids.begin(), ids.end());
        infos.insert(infos.end(), info.begin(), info.end());
    }
    void done(Finish why) override {
        fin = why;
        finished.store(true, std::memory_order_release);
    }
    std::vector<int32_t> got;
    std::vector<TokenInfo> infos;
    Finish fin;
    std::atomic<bool> finished{false};
};

int run_engine_cases() {
    text::Tokenizer tok;
    std::string err;
    if (!tok.load(kModel, &err)) return std::printf("ERROR: tokenizer: %s\n", err.c_str()), 1;
    auto ids = [&](const std::string& s) {
        std::vector<int32_t> v;
        tok.encode_with_special(s, v);
        return v;
    };
    Settings s;
    s.model_dir = kModel;
    s.max_context = 8192;
    s.slots = 2;
    const auto t0 = Clock::now();
    auto e = Engine::open(s);
    if (!e) return std::printf("ERROR: %s\n", e.error().message.c_str()), 1;
    std::printf("engine open in %.2f s\n", ms_since(t0) / 1000);
    Checks ck;
    ck.expect((*e)->think_control(), "the real engine does not report think_control()");
    const std::vector<int32_t> wrap = ids(kWrapUp), close = {kThinkEnd}, opening = ids("\n\n<tool_call>\n<function=answer>\n");
    const std::vector<int32_t> p_think = ids(std::string("<|im_start|>user\n") + kHardQuestion + "<|im_end|>\n<|im_start|>assistant\n<think>");
    const std::vector<int32_t> p_end = ids("<|im_start|>user\nSay hello in three words.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    // two at once: the wrap-up + opening with logprobs, and the end token close
    ThinkSink a, b;
    RequestSpec sa, sb;
    sa.ids = p_think;
    sa.sampling.temperature = 0.0f;
    sa.max_tokens = 60 + static_cast<int32_t>(wrap.size() + opening.size()) + 20;
    sa.top_logprobs = 2;
    sa.think.thinking = true;
    sa.think.budget = 60;
    sa.think.wrap = wrap;
    sa.think.close = close;
    sa.think.after = opening;
    sb.ids = p_end;
    sb.sampling.temperature = 0.0f;
    sb.max_tokens = 40;
    sb.think.thinking = true;
    sb.think.wrap = wrap;
    sb.think.close = close;
    if (!(*e)->submit(sa, &a) || !(*e)->submit(sb, &b)) return std::printf("ERROR: submit\n"), 1;
#ifdef _WIN32
    while (!a.finished.load(std::memory_order_acquire) || !b.finished.load(std::memory_order_acquire)) Sleep(5);
#else
    while (!a.finished.load(std::memory_order_acquire) || !b.finished.load(std::memory_order_acquire)) sys::sleep_ms(5);
#endif
    // a: 60 thinking tokens with logprobs, then the wrap-up and the opening with logprob 0 and no alternatives
    std::vector<int32_t> own = wrap;
    own.insert(own.end(), opening.begin(), opening.end());
    const bool a_ids = a.got.size() > 60 + own.size() && find_id(a.got, kThinkEnd) == 60 + wrap.size() - 1 &&
                       std::equal(own.begin(), own.end(), a.got.begin() + 60);
    bool a_info = a.infos.size() == a.got.size();
    for (size_t i = 0; a_info && i < a.got.size(); ++i) {
        const bool mine = i >= 60 && i < 60 + own.size();
        const TokenInfo& t = a.infos[i];
        a_info = mine ? (t.logprob == 0.0f && t.n_top == 0) : (t.n_top == 2 && t.logprob <= 0.0f && t.logprob > -1e30f);
    }
    std::printf("  wrap-up + opening, logprobs: %zu tokens, finish %d, predicted_n %d; ids %s, logprobs %s\n", a.got.size(),
                static_cast<int>(a.fin.reason), a.fin.predicted_n, a_ids ? "as the contract says" : "WRONG", a_info ? "as the contract says" : "WRONG");
    ck.expect(a_ids, "engine: the wrap-up and opening do not follow 60 thinking tokens");
    ck.expect(a_info, "engine: TokenInfo of the engine's own ids is not logprob 0 / n_top 0 (or a model token lacks its info)");
    ck.expect(a.fin.predicted_n == static_cast<int32_t>(a.got.size()) && a.fin.reason == FinishReason::length,
              "engine: predicted_n %d for %zu ids, finish %d", a.fin.predicted_n, a.got.size(), static_cast<int>(a.fin.reason));
    // b: the end token is not delivered; </think> takes its place and the model goes on
    const size_t be = find_id(b.got, kThinkEnd);
    const bool b_ok = be != std::string::npos && be > 0 && be + 1 < b.got.size() &&
                      std::find(b.got.begin(), b.got.begin() + static_cast<ptrdiff_t>(be), engine::kEndOfTurn) == b.got.begin() + static_cast<ptrdiff_t>(be);
    std::printf("  end token inside the thinking: %zu tokens, </think> at %zu, finish %d, predicted_n %d\n", b.got.size(), be,
                static_cast<int>(b.fin.reason), b.fin.predicted_n);
    ck.expect(b_ok, "engine: the end token inside the thinking was not replaced by </think>");
    ck.expect(b.fin.predicted_n == static_cast<int32_t>(b.got.size()), "engine: predicted_n %d for %zu ids", b.fin.predicted_n, b.got.size());
    e->reset();
    std::printf("%d checks passed, %d failed\nRESULT %s\n", ck.passed, ck.failed, ck.failed ? "FAIL" : "PASS");
    return ck.failed ? 1 : 0;
}

}  // namespace

int run_think(std::vector<std::string> args) {
    const std::string what = args.empty() ? "batch" : args[0];
    if (what == "batch") return run_batch_cases();
    if (what == "cache") return run_cache_cases();
    if (what == "engine") return run_engine_cases();
    std::printf("usage: forward_tests think [batch|cache|engine]\n");
    return 2;
}
