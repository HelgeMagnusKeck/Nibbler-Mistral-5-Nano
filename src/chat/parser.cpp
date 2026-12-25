// parser.cpp - Mistral 5 Nano's reply, token by token, into reasoning, answer and tool-call events: the state machine
// of docs/nano/11-chat.md 6.2 on the marker ids, white space held back so that the streamed pieces join to the final
// values of 6.3, a call's arguments cut after their first complete JSON value, and calls to names the request could
// not mean given back as the model's text. Linear in the reply's bytes.
#include "src/chat/parser.h"

#include <algorithm>
#include <cstring>

#include "src/chat/pytext.h"

namespace fp4::chat {

namespace {

namespace tk = text::tekken;

constexpr std::string_view kCallsText = "[TOOL_CALLS]";
constexpr std::string_view kArgsText = "[ARGS]";
constexpr size_t kQuoteLook = 256;   // how far quote() looks for what follows a quote

// Python's json.JSONDecoder.raw_decode for a value that does not start with { [ or ": the end of the literal or
// number at the start of s (its NUMBER_RE and the constants it knows), or 0.
size_t scalar_end(std::string_view s) {
    for (std::string_view word : {"true", "false", "null", "NaN", "Infinity", "-Infinity"})
        if (s.starts_with(word)) return word.size();
    size_t i = 0;
    const auto digits = [&] {
        const size_t from = i;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        return i - from;
    };
    if (i < s.size() && s[i] == '-') ++i;
    if (i < s.size() && s[i] == '0') ++i;
    else if (digits() == 0) return 0;
    const size_t int_end = i;
    if (i + 1 < s.size() && s[i] == '.' && s[i + 1] >= '0' && s[i + 1] <= '9') {
        ++i;
        digits();
    }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
        const size_t at = i++;
        if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
        if (digits() == 0) i = at;
    }
    return std::max(i, int_end);
}

}  // namespace

struct Parser::Impl {
    explicit Impl(const text::Tokenizer& t) : tok(t), utf8(t) {}

    enum class State : uint8_t { content, reasoning, name, args, ended };
    // Where the open call's arguments are: before their first character, inside a value that starts with { [ or "
    // (tracked), after a value that turned out not to be JSON (raw text), inside a number or literal (held whole),
    // or done (the value is complete and was sent with tool_end; the rest is dropped).
    enum class Phase : uint8_t { lead, value, raw, scalar, done };

    struct Raw {
        EventKind kind;
        EndReason reason;
        bool complete;
        uint32_t call;
        size_t off, len, name_off, name_len, raw_off, raw_len;
    };

    const text::Tokenizer& tok;
    text::Utf8Stream utf8;
    std::string piece;
    std::span<const ToolSpec> tools;   // reset's: which calls are text (is_text)
    Unknown unknown = Unknown::call;
    bool think_calls = true;

    State state = State::content;
    EndReason end_reason = EndReason::stop;
    std::string content_hold;   // the content's trailing white space, not sent yet
    std::string reason_hold;    // the reasoning's trailing white space, not sent yet
    uint32_t calls_started = 0, calls_done = 0;
    bool cut = false;

    // the open call
    uint32_t call_index = 0;
    bool from_thinking = false; // its [TOOL_CALLS] came in the thinking
    std::string call_hold;      // the content's held white space before it: dropped for a call, text for a text call
    bool started = false;       // tool_start sent
    std::string name_text;      // as written
    std::string name;           // stripped
    std::string written;        // every argument byte as written
    std::string args;           // the same with misplaced escapes in its strings mended (quote)
    Phase phase = Phase::lead;
    size_t scanned = 0;         // bytes of args the tracker has seen
    size_t begin = 0;           // where the value starts in args
    size_t sent = 0;            // bytes of args sent as tool_args
    size_t solid = 0;           // end of the last character of args that is not white space
    uint32_t depth = 0;
    bool in_string = false, escape = false;
    bool member = false;        // the string is an object member's value (a colon before it): only these are mended
    size_t hold = std::string::npos;   // a quote in args whose meaning needs the text after it: not sent yet
    json::Document doc;
    std::string tmp;

    // events of the current call to push() or finish()
    std::vector<Raw> raw;
    std::string buf;

    void event(EventKind kind, std::string_view text, std::string_view nm = {}, std::string_view raw_text = {},
               bool complete = true) {
        if (kind == EventKind::reasoning || kind == EventKind::content || kind == EventKind::tool_args) {
            if (text.empty()) return;
            if (!raw.empty() && raw.back().kind == kind && raw.back().off + raw.back().len == buf.size()) {
                buf += text;   // one text event per kind and token
                raw.back().len += text.size();
                return;
            }
        }
        Raw r{kind, end_reason, complete, call_index, buf.size(), text.size(), 0, 0, 0, 0};
        buf += text;
        r.name_off = buf.size();
        r.name_len = nm.size();
        buf += nm;
        r.raw_off = buf.size();
        r.raw_len = raw_text.size();
        buf += raw_text;
        raw.push_back(r);
    }

    void reset(std::span<const ToolSpec> t, Unknown u, bool tc) {
        tools = t;
        unknown = u;
        think_calls = tc;
        utf8 = text::Utf8Stream(tok);
        state = State::content;
        end_reason = EndReason::stop;
        content_hold.clear();
        reason_hold.clear();
        call_hold.clear();
        calls_started = calls_done = 0;
        cut = started = from_thinking = false;
        name_text.clear();
        args.clear();
    }

    // Whether a [TOOL_CALLS] in the thinking may open a call: not when the request's call must come after the thinking
    // (reset's think_calls false), nor when no call could be one (no tools, and every unknown name is text).
    bool calls_in_thinking() const { return think_calls && !(unknown == Unknown::text && tools.empty()); }

    // Whether the call to `n` is text (reset's `unknown`).
    bool is_text(std::string_view n) const {
        if (unknown == Unknown::call) return false;
        for (const ToolSpec& t : tools)
            if (t.name == n) return false;
        return unknown == Unknown::text || !tool_name_like(n);
    }

    // Text with its trailing white space held back: the held part goes out before the next text that is not all
    // white space.
    void held_text(EventKind kind, std::string& hold, std::string_view t) {
        const size_t keep = py::rstrip(t).size();
        if (keep == 0) {
            hold += t;
            return;
        }
        if (!hold.empty()) {
            event(kind, hold);
            hold.clear();
        }
        event(kind, t.substr(0, keep));
        hold.assign(t.substr(keep));
    }

    void on_text(std::string_view t) {
        if (t.empty()) return;
        switch (state) {
            case State::content: held_text(EventKind::content, content_hold, t); return;
            case State::reasoning: held_text(EventKind::reasoning, reason_hold, t); return;
            case State::name: {
                // name{...} without [ARGS]: the brace starts the arguments (the grammar never writes it; a fallback)
                const size_t brace = t.find('{');
                name_text += t.substr(0, brace);
                if (brace == std::string_view::npos) return;
                open_args({});
                on_text(t.substr(brace));   // the arguments, or more text when the call is none
                return;
            }
            case State::args: args_text(t); return;
            case State::ended: return;
        }
    }

    // A marker ends the text run before it: an unfinished character there becomes U+FFFD.
    void flush() {
        piece.clear();
        utf8.finish(piece);
        on_text(piece);
    }

    // ---- calls ----

    void start_call() {
        from_thinking = state == State::reasoning;
        if (state == State::name || state == State::args) end_call(true);
        call_hold = std::move(content_hold);   // white space before a call is not part of the answer (open_args)
        content_hold.clear();
        state = State::name;
        call_index = calls_started++;
        started = false;
        name_text.clear();
        args.clear();
        written.clear();
        hold = std::string::npos;
        phase = Phase::lead;
        scanned = begin = sent = solid = 0;
        depth = 0;
        in_string = escape = member = false;
    }

    // The name is complete (at [ARGS], given as `opener`; at a `{` without it; at the end): the call starts, or it is
    // text.
    void open_args(std::string_view opener) {
        name.assign(py::strip(name_text));
        if (is_text(name)) {
            text_call(opener);
            return;
        }
        call_hold.clear();
        event(EventKind::tool_start, name);
        started = true;
        state = State::args;
    }

    // A call that is none: the text the model wrote, and the reply back where it was before the [TOOL_CALLS] (what
    // follows is read there: the arguments as text, a later [TOOL_CALLS] as a new call).
    void text_call(std::string_view opener) {
        --calls_started;
        state = from_thinking ? State::reasoning : State::content;
        if (!from_thinking) content_hold = std::move(call_hold);
        call_hold.clear();
        tmp.assign(kCallsText);
        tmp += name_text;
        tmp += opener;
        if (from_thinking) held_text(EventKind::reasoning, reason_hold, tmp);
        else held_text(EventKind::content, content_hold, tmp);
    }

    void send_args(size_t upto) {
        if (upto > sent) event(EventKind::tool_args, std::string_view(args).substr(sent, upto - sent));
        sent = std::max(sent, upto);
    }

    // The model now and then writes a quote inside a long string without its backslash, or a backslash before the quote
    // that ends a string; the whole call is lost then and written again. What follows a quote tells: in JSON the end
    // of a string inside an object or array is followed by , : } or ] (white space aside), so a complete call is
    // never changed here. `at` is a quote in a string that is not escaped, or the backslash of an escaped one; the
    // answer is false while the text after it does not decide yet; behind more than kQuoteLook bytes of white space
    // the quote stays as written, which keeps the parser linear.
    bool quote(size_t at) {
        const bool far = args.size() - at > kQuoteLook;
        const auto next = [this](size_t i) {
            while (i < args.size() && (args[i] == ' ' || args[i] == '\n' || args[i] == '\r' || args[i] == '\t')) ++i;
            return i;
        };
        const auto ends = [](char c) { return c == ',' || c == ':' || c == '}' || c == ']'; };
        if (args[at] == '"') {
            const size_t k = next(at + 1);
            if (k == args.size()) return far;
            if (!ends(args[k])) args.insert(at, 1, '\\');   // text goes on: the quote belongs to it
            return true;
        }
        // \", "key": the string was to end here. An unescaped quote that text follows cannot end a string that went on
        if (at + 1 == args.size()) return false;
        if (args[at + 1] != '"') return true;
        size_t k = next(at + 2);
        if (k == args.size()) return far;
        if (args[k] != ',') return true;
        k = next(k + 1);
        if (k == args.size()) return far;
        if (args[k] != '"') return true;
        k = next(k + 1);
        if (k == args.size()) return far;
        if (!ends(args[k]) && args[k] != '"' && args[k] != '\\') args.erase(at, 1);
        return true;
    }

    // Moves the tracker over the new argument text and sends what is certain: everything up to the last character
    // that is not white space (inside a value white space is followed by more of it, after it the end is stripped).
    // `t` holds whole characters (Utf8Stream), so stripping it alone finds that end without rescanning a long run of
    // white space at every token.
    void args_text(std::string_view t) {
        if (phase == Phase::done) return;
        args += t;
        written += t;
        if (const size_t k = py::rstrip(t).size(); k != 0) solid = args.size() - t.size() + k;
        hold = std::string::npos;
        while (scanned < args.size()) {
            if (phase == Phase::lead) {
                const size_t k = py::space_at(args, scanned);
                if (k != 0) {
                    scanned += k;
                    sent = scanned;   // leading white space is never part of the arguments
                    continue;
                }
                begin = scanned;
                const char c = args[scanned];
                if (c == '{' || c == '[' || c == '"') {
                    phase = Phase::value;
                } else {
                    phase = Phase::scalar;   // held until the call ends: raw_decode decides where it stops
                    scanned = args.size();
                    break;
                }
            }
            if (phase == Phase::value) {
                if (in_string && member && !escape && (args[scanned] == '"' || args[scanned] == '\\')) {
                    const size_t size = args.size();
                    if (!quote(scanned)) {
                        hold = scanned;
                        break;
                    }
                    solid = solid + args.size() - size;
                }
                const char c = args[scanned++];
                if (in_string) {
                    if (escape) escape = false;
                    else if (c == '\\') escape = true;
                    else if (c == '"') in_string = false;
                    if (in_string || depth > 0) continue;
                } else if (c == '"') {
                    in_string = true;
                    size_t k = scanned - 1;
                    while (k > begin && py::strip(std::string_view(args).substr(k - 1, 1)).empty()) --k;
                    member = k > begin && args[k - 1] == ':';
                    continue;
                } else if (c == '{' || c == '[') {
                    ++depth;
                    continue;
                } else if (c == '}' || c == ']') {
                    if (depth > 1) {
                        --depth;
                        continue;
                    }
                    depth = 0;
                } else {
                    continue;
                }
                // the first value is complete if it is JSON; if not, no longer text is either
                const std::string_view value = std::string_view(args).substr(begin, scanned - begin);
                if (doc.parse(value)) {
                    send_args(scanned);
                    finish_call(value, true);
                    return;
                }
                phase = Phase::raw;
                continue;
            }
            scanned = args.size();   // raw or scalar: nothing to track
        }
        if (phase == Phase::value || phase == Phase::raw) send_args(std::min(solid, hold));
    }

    // The call's tool_end; `value` is the final arguments text (already sent in pieces, unless said otherwise).
    void finish_call(std::string_view value, bool complete) {
        phase = Phase::done;
        std::string raw_text;
        if (!complete) {
            raw_text.assign(kCallsText);
            raw_text += name_text;
            raw_text += kArgsText;
            raw_text += written;
            cut = true;
        } else {
            ++calls_done;
        }
        event(EventKind::tool_end, value, name, raw_text, complete);
    }

    // The call ends without a complete JSON value: at the next [TOOL_CALLS], at </s> or at the end of the output.
    void end_call(bool complete) {
        if (!started) {   // no [ARGS]: the name as written, no arguments
            open_args({});
            if (!started) return;   // text
        }
        if (phase == Phase::done) return;
        const std::string_view rest = py::strip(std::string_view(args).substr(begin));
        if (phase == Phase::lead || rest.empty()) {
            send_args(args.size());
            event(EventKind::tool_args, "{}");
            finish_call("{}", complete);
            return;
        }
        if (phase == Phase::scalar) {
            const size_t end = scalar_end(rest);
            tmp.assign(end != 0 ? rest.substr(0, end) : rest);
            event(EventKind::tool_args, tmp);
            sent = args.size();
            finish_call(tmp, complete);
            return;
        }
        // an unfinished value or text that is no JSON: the stripped text, all of it sent by now but a held quote
        send_args(solid);
        tmp.assign(rest);
        finish_call(tmp, complete);
    }

    // ---- markers and the end ----

    void on_marker(TokenId id) {
        switch (state) {
            case State::content:
            case State::reasoning:
                if (id == tk::kArgs) break;
                if (id == tk::kToolCalls && state == State::reasoning && !calls_in_thinking()) break;
                flush();
                if (id == tk::kThink) state = State::reasoning;
                else if (id == tk::kThinkEnd) state = State::content;
                else start_call();
                return;
            case State::name:
                if (id != tk::kArgs) break;
                flush();
                open_args(kArgsText);
                return;
            case State::args:
                if (id != tk::kToolCalls) break;
                flush();
                start_call();
                return;
            case State::ended: return;
        }
        // no transition: the marker's name is text where it stands
        piece.clear();
        utf8.push(id, piece);
        on_text(piece);
    }

    void end_reply(EndReason reason) {
        flush();
        end_reason = reason;
        if (state == State::name || state == State::args) end_call(reason == EndReason::stop);
        if (calls_started == 0 && !content_hold.empty()) event(EventKind::content, content_hold);
        content_hold.clear();
        reason_hold.clear();
        state = State::ended;
        event(EventKind::end, {});
    }

    void publish(std::vector<Event>& out) {
        out.clear();
        for (const Raw& r : raw) {
            Event e;
            e.kind = r.kind;
            e.reason = r.reason;
            e.complete = r.complete;
            e.call = r.call;
            e.text = std::string_view(buf).substr(r.off, r.len);
            e.name = std::string_view(buf).substr(r.name_off, r.name_len);
            e.raw = std::string_view(buf).substr(r.raw_off, r.raw_len);
            out.push_back(e);
        }
    }
};

bool tool_name_like(std::string_view name) noexcept {
    if (name.empty() || name.size() > 128) return false;
    for (const char c : name)
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.'))
            return false;
    return true;
}

bool call_is_text(const text::Tokenizer& tok, std::span<const ToolSpec> tools, Unknown unknown, std::span<const TokenId> name) {
    if (unknown == Unknown::call) return false;
    Parser p(tok);
    p.reset(false, tools, unknown, true);
    std::vector<Event> events;
    bool started = false;
    const auto feed = [&](TokenId id) {
        p.push(id, events);
        for (const Event& e : events) started = started || e.kind == EventKind::tool_start;
    };
    feed(tk::kToolCalls);
    for (const TokenId id : name) feed(id);
    feed(tk::kArgs);
    return !started;
}

Parser::Parser(const text::Tokenizer& tok) : impl_(std::make_unique<Impl>(tok)) { impl_->reset({}, Unknown::call, true); }
Parser::~Parser() = default;

void Parser::reset(bool, std::span<const ToolSpec> tools, Unknown unknown, bool think_calls) {
    impl_->reset(tools, unknown, think_calls);
}

bool Parser::push(TokenId id, std::vector<Event>& out) {
    Impl& p = *impl_;
    p.raw.clear();
    p.buf.clear();
    if (p.state == Impl::State::ended) {
        out.clear();
        return false;
    }
    if (id == tk::kEos) {
        p.end_reply(EndReason::stop);
        p.publish(out);
        return true;
    }
    if (id == tk::kThink || id == tk::kThinkEnd || id == tk::kToolCalls || id == tk::kArgs) {
        p.on_marker(id);
    } else if (id >= tk::kSpecialCount && id < p.tok.vocab_size()) {
        p.piece.clear();
        p.utf8.push(id, p.piece);
        p.on_text(p.piece);
    }
    // any other control token (or an id outside the vocabulary) is dropped; it does not end a text run
    p.publish(out);
    return false;
}

void Parser::finish(EndReason reason, std::vector<Event>& out) {
    Impl& p = *impl_;
    p.raw.clear();
    p.buf.clear();
    if (p.state != Impl::State::ended) p.end_reply(reason);
    p.publish(out);
}

bool Parser::ended() const noexcept { return impl_->state == Impl::State::ended; }
bool Parser::in_thinking() const noexcept { return impl_->state == Impl::State::reasoning; }
uint32_t Parser::calls_complete() const noexcept { return impl_->calls_done; }
bool Parser::call_cut() const noexcept { return impl_->cut; }
bool Parser::call_open() const noexcept {
    return impl_->state == Impl::State::args && impl_->phase != Impl::Phase::done;
}

std::string_view Parser::finish_reason() const noexcept {
    const Impl& p = *impl_;
    if (p.state == Impl::State::ended && p.end_reason == EndReason::length) return "length";
    if (p.state == Impl::State::ended && p.end_reason == EndReason::stop && p.calls_started > 0) return "tool_calls";
    return "stop";
}

}  // namespace fp4::chat
