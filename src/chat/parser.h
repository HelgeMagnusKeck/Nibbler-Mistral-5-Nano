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
                  // joined equal tool_end's text
    tool_end,     // the call is over: text is its arguments, the first complete JSON value as written ("{}" when
                  // empty; the stripped text when it is no JSON). Sent as soon as that value is complete.
    end,          // the reply is over: `reason` says why
};

enum class EndReason : uint8_t { stop, length, cancelled };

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

    // A new reply. Both arguments are kept for the server's sake and change nothing: a reply always starts as answer
    // text (the model opens [THINK] itself), and calls are read without the tools' schemas.
    void reset(bool thinking, std::span<const ToolSpec> tools);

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
    // OpenAI's finish_reason for the reply so far: "length" when it ended by the token cap; "tool_calls" when it
    // ended on </s> after at least one call; else "stop".
    std::string_view finish_reason() const noexcept;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace fp4::chat
