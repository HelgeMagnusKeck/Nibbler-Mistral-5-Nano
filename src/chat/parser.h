// parser.h - reading what Mistral 5 Nano writes, one token at a time: thinking, answer text and tool calls as events
// for a streaming reply. The markers are single control tokens recognised by id ([THINK] 34, [/THINK] 35,
// [TOOL_CALLS] 9, [ARGS] 32, </s> 2); the same characters written as ordinary text stay text. Rules:
// docs/nano/11-chat.md section 6; the choices made here: src/chat/README.md.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/chat/chat.h"

namespace fp4::chat {

enum class EventKind : uint8_t {
    reasoning,    // text: a piece of the thinking (trailing white space held back; dropped at the end)
    content,      // text: a piece of the answer (trailing white space held back; dropped when a call follows)
    tool_start,   // a call opens: text is the function's name (white space stripped), final once [ARGS] arrived
    tool_args,    // text: the next piece of the call's arguments as the model writes them (JSON text); all pieces
                  // joined equal tool_end's text. A quote that may end a member's text waits for what shows that it
                  // does (the next key, the call's end); behind one that cannot be right none comes until the call is over
    tool_end,     // the call is over: text is its arguments, the first complete JSON value as written ("{}" when
                  // empty). Sent as soon as that value is complete; one with a text in a member (whose last "} may be
                  // the text's own) waits for the next token. Arguments that are no JSON because of misplaced
                  // backslashes: mended (mend.h) if there is one way to read them; else, and whatever else is wrong,
                  // the stripped text as written, what may be the rest of a text behind the first value included.
    end,          // the reply is over: `reason` says why
};

enum class EndReason : uint8_t { stop, length, cancelled };

// What a call to a name outside the request's tools becomes, decided when its name is complete (at [ARGS], at a `{`
// that opens the arguments without it, or at the end): `call` a call like the others; `name_like` a call if a client
// could have offered the name (tool_name_like), else text; `text` text.
enum class Unknown : uint8_t { call, name_like, text };

// Whether a client could have offered a tool of this name: OpenAI's and Anthropic's names are letters, digits, _ and
// -, '.' joins a Responses namespace to its tool (ns.name), hence twice their 64 characters. What the model writes
// after a [TOOL_CALLS] that starts no call (its thinking, "I should read it.[/THINK][TOOL_CALLS]read_file", read as
// one name up to [ARGS]) fails this.
bool tool_name_like(std::string_view name) noexcept;

// Lever 70: whether a call is text under these rules (reset's `tools` and `unknown`), given the ids written between its
// [TOOL_CALLS] and its [ARGS]: a parser of its own reads [TOOL_CALLS], the ids and [ARGS] as the reply's parser reads
// them, and the call is text when no tool_start comes. Thread-safe (no shared state); for the engine's call tracking
// (src/server/engine_api.h RequestSpec::text_call).
bool call_is_text(const text::Tokenizer& tok, std::span<const ToolSpec> tools, Unknown unknown, std::span<const TokenId> name);

struct Event {
    EventKind kind = EventKind::content;
    EndReason reason = EndReason::stop;   // end
    bool complete = true;                 // tool_end: false when the reply was cut (token cap, cancel) inside the call
    uint32_t call = 0;                    // tool_*: the call's index in this reply
    std::string_view text;
    std::string_view name;                // tool_end: the function's name
    std::string_view raw;                 // tool_end with complete false: "[TOOL_CALLS]name[ARGS]" + the text written
};

class Parser {
public:
    // `tok` must outlive the parser. One parser per generation; reset() makes it ready for the next one.
    explicit Parser(const text::Tokenizer& tok);
    ~Parser();
    Parser(const Parser&) = delete;
    Parser& operator=(const Parser&) = delete;

    // A new reply. A reply always starts as answer text (the model opens [THINK] itself): `thinking` is kept for the
    // server's sake and changes nothing. `tools` must outlive the reply, their schemas too (mend.h reads broken
    // arguments with them). `tools` and `unknown` decide which calls are text: such a call goes out as the text the
    // model wrote, white space before it included ("[TOOL_CALLS]" + the name as written + "[ARGS]" when there was one),
    // and the reply goes on where it was, in the answer or in the thinking, as if the [TOOL_CALLS] had opened nothing;
    // it does not count as a call. `think_calls` false: a [TOOL_CALLS] in the thinking is thinking text (the request
    // forces its call after the thinking: tool_choice required or named); with no tools and Unknown::text it is text
    // anyway.
    void reset(bool thinking, std::span<const ToolSpec> tools, Unknown unknown = Unknown::call, bool think_calls = true);

    // One generated token. `out` is cleared and receives the token's events; their text stays valid until the next
    // call. Returns true when the token ended the reply (</s>): the end event is in `out`.
    bool push(TokenId id, std::vector<Event>& out);

    // The reply ends without </s> (the token cap, a cancel): flushes what is held, closes an open call (tool_end with
    // complete false unless its arguments were already complete) and sends the end event. No-op once ended.
    void finish(EndReason reason, std::vector<Event>& out);

    bool ended() const noexcept;
    bool in_thinking() const noexcept;      // inside [THINK] ... [/THINK]: the next text would be reasoning
    uint32_t calls_complete() const noexcept;
    bool call_cut() const noexcept;          // a call was left incomplete
    bool call_open() const noexcept;         // a call's tool_start was sent and its tool_end not yet
    // OpenAI's finish_reason for the reply so far: "length" when it ended by the token cap; "tool_calls" when it
    // ended on </s> after at least one call (calls that became text do not count); else "stop".
    std::string_view finish_reason() const noexcept;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace fp4::chat
