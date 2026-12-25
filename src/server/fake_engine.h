// fake_engine.h - an Engine without a GPU, for the server's tests and `nibbler --fake`: a launch thread that runs
// "rounds" at a set speed, reads prompts at a set rate, keeps a small conversation cache (longest common prefix),
// honours cancel flags at round boundaries, publishes status snapshots, and writes deterministic replies in Mistral
// 5 Nano's tekken ids: a scripted reply for a known prompt (the goldens), else thinking, a tool call or counting text.
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "src/server/engine_api.h"
#include "src/text/tokenizer.h"

namespace fp4::server {

struct FakeOptions {
    int32_t slots = 8;
    int32_t n_ctx = 524288;
    double decode_tok_s = 150.0;     // tokens written per second per request
    double prompt_tok_s = 6500.0;    // prompt tokens read per second
    int32_t tokens_per_round = 4;    // ids delivered per round (accepted drafts + 1); a round lasts this / decode_tok_s
    int32_t reply_tokens = 200;      // length of the default answer text before its end token
    int32_t cache_conversations = 16;
    // Honour RequestSpec::think (engine_api.h ThinkControl). Off by default: the server then ends the thinking with
    // passes of its own. The tests run both ways.
    bool think_control = false;
    // Ignore RequestSpec::one_call (write on past a second call's [TOOL_CALLS], as an engine may; Seen still records
    // it): the tests of the server's side of the one-call rule.
    bool ignore_one_call = false;
};

// The default reply: in a fresh turn at effort high or max (the prompt's [MODEL_SETTINGS]; not at low) the model
// thinks first ([THINK] ... [/THINK]); then, when the turn is the user's and tools are offered, a call to the first
// tool ([TOOL_CALLS]name[ARGS]{"param": value}); else counting text; then </s>. A prompt that ends with a forced
// call's opening ([TOOL_CALLS]name[ARGS], or [TOOL_CALLS] alone) gets the rest of that call; one that continues the
// turn after a [/THINK] (the server's next pass) gets the call or the text without thinking again.
// Directives a prompt may carry in its text (any message):
//   fake:tokens=N   the answer has N tokens before its end token
//   fake:nocall     no tool call even if tools are offered
//   fake:calls=N    N calls in the reply (also after a forced opening), to the offered tools in turn
//   fake:callto=X   the first call names X (letters, digits, _ - and .), a tool the request need not offer, with {}
//   fake:args=scalar | fake:args=broken   the first call's arguments are 42, or JSON with a trailing comma
//   fake:args=quotes   the first call's arguments are {"product": "a "fake" one"}: the backslashes of its quotes lost
//   fake:strayargs  "Plan:" and an [ARGS] (text: no call is open) before the first call
//   fake:noargs     the first call written name{...} without [ARGS] (the parser's fallback form)
//   fake:thinkcall=NAME  the thinking (when the model thinks) opens with a call to NAME, [TOOL_CALLS]NAME[ARGS]{}
//   fake:fail=N     the engine fails after N tokens (FinishReason::error)
//   fake:think=N    N tokens of thinking (when the model thinks)
//   fake:thinkend   the thinking ends with </s> instead of [/THINK] (S14 2.8)
//   fake:loop       the thinking repeats one token without end
// RequestSpec::one_call is honoured as the Nano engine does: a [TOOL_CALLS] in a call's arguments ends the request, and
// the cached conversation leaves it out; RequestSpec::think_calls too, for that reading and for ThinkControl's thinking.
// A prompt that ends with [TOOL_CALLS] gets the plan's next call (the turn's calls after its last [/THINK] counted), so
// a pass that goes on from it writes what one request would have.
class FakeEngine final : public Engine {
public:
    FakeEngine(const text::Tokenizer& tok, const FakeOptions& options);
    ~FakeEngine() override;
    FakeEngine(const FakeEngine&) = delete;
    FakeEngine& operator=(const FakeEngine&) = delete;

    // A fixed reply: a request whose prompt ids equal `prompt` gets `reply` (cut by its max_tokens), with `info`
    // (one per reply id; empty: made up) when it asks for logprobs. Before the requests that need it.
    void script(std::vector<int32_t> prompt, std::vector<int32_t> reply, std::vector<TokenInfo> info = {});

    // Speeds may change at any time (tests slow the fake down for cancellation, speed it up for bulk runs).
    void set_speed(double decode_tok_s, double prompt_tok_s);

    Result<SlotId> submit(const RequestSpec& spec, Sink* sink) override;
    void cancel(SlotId id) override;
    StatusSnapshot status() const override;
    bool think_control() const override;
    // The model view: synthetic routes (a few hot experts per layer that drift), recorded every round whether or not
    // someone reads them, with the real engine's row-to-token rule (engine_api.h RouteRecord).
    size_t routes(uint64_t since, std::span<RouteRecord> out, RouteRead* read) const override;

    struct Counters {
        uint64_t submitted = 0, finished = 0, cancelled = 0, rounds = 0;
        double last_cancel_ms = 0;   // from cancel() to done(cancelled) of the latest cancelled request
    };
    Counters counters() const;

    // What the latest 64 submits handed over. submit() checks RequestSpec::media against Mistral's image layout.
    struct Seen {
        size_t prompt_tokens = 0;
        std::vector<int32_t> ids;   // the prompt
        bool think = false;         // RequestSpec::think.thinking
        std::string cache_salt;     // RequestSpec::cache_salt
        bool cache_prompt = true;   // RequestSpec::cache_prompt
        std::vector<int32_t> prediction;   // RequestSpec::prediction
        bool one_call = false;      // RequestSpec::one_call
        bool think_calls = true;    // RequestSpec::think_calls
        SlotId request = 0;         // the id submit() gave it
        int64_t written = -1;       // ids the request wrote (filled in when it ends; -1 before)
        bool stopped_at_call = false;   // it ended at one_call's stop (filled in when it ends)
        Sampling sampling;          // RequestSpec::sampling
        struct Span {
            int32_t cell, gh, gw;
            uint64_t key;
        };
        std::vector<Span> media;    // RequestSpec::media
    };
    std::vector<Seen> seen() const;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace fp4::server
