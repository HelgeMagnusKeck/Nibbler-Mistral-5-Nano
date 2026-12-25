// parser.cpp - Mistral 5 Nano's reply, token by token, into reasoning, answer and tool-call events: the state machine
// of docs/nano/11-chat.md 6.2 on the marker ids, white space held back so that the streamed pieces join to the final
// values of 6.3, a call's arguments cut after their first complete JSON value or, when a misplaced backslash broke them,
// mended at the call's end (mend.h), and calls to names the request could not mean given back as the model's text.
// Linear in the reply's bytes.
#include "src/chat/parser.h"

#include <algorithm>
#include <cstring>

#include "src/chat/mend.h"
#include "src/chat/pytext.h"

namespace fp4::chat {

namespace {

namespace tk = text::tekken;

constexpr std::string_view kCallsText = "[TOOL_CALLS]";
constexpr std::string_view kArgsText = "[ARGS]";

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

// The end of the value that starts with { or [ by its brackets and strings; 0: it has none.
size_t brackets_end(std::string_view s) {
    bool in_string = false;
    size_t depth = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (in_string) {
            if (c == '\\') ++i;
            else in_string = c != '"';
        } else if (c == '"') {
            in_string = true;
        } else if (c == '{' || c == '[') {
            ++depth;
        } else if ((c == '}' || c == ']') && --depth == 0) {
            return i + 1;
        }
    }
    return 0;
}

// Whether the quote whose backslash is at `at` stands behind text, as one that ends it does: not behind a space, a digit
// (inches), what opens or joins things in code, or a letter alone (the f of f"...", the R of R"(...)").
bool behind_text(std::string_view s, size_t at) {
    const auto letter = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); };
    if (std::string_view(" ([{<=,:+'`\"\\0123456789").find(s[at - 1]) != std::string_view::npos) return false;
    return !letter(s[at - 1]) || letter(s[at - 2]) || (s[at - 2] >= '0' && s[at - 2] <= '9') || s[at - 2] == '\\';
}

}  // namespace

struct Parser::Impl {
    explicit Impl(const text::Tokenizer& t) : tok(t), utf8(t) {}

    enum class State : uint8_t { content, reasoning, name, args, ended };
    // Where the open call's arguments are: before their first character, inside a value that starts with { [ or "
    // (tracked), after a value that turned out not to be JSON (raw text), behind a quote that cannot be right (mend:
    // the rest waits for the call's end), behind a complete value with strings in it (whole: text that follows may say
    // that one did not end where it seemed to), inside a number or literal (held whole), or done (the value is complete
    // and was sent with tool_end; the rest is dropped).
    enum class Phase : uint8_t { lead, value, raw, mend, whole, scalar, done };

    // What the text from hold_at on waits for (nothing from there on is sent). Behind a member's string: brackets, a
    // comma, then the next key and its colon (closed, comma, key, colon): the quote was right if they come. Behind an
    // escaped quote in a key: the key's end and its colon (key, colon). Inside a string, behind an escaped quote that
    // the string may have been meant to end at: a comma and the string's own quote, or brackets and the call's end
    // (escaped, escaped_comma, escaped_brace). JSON as it should be never gets past these.
    enum class Wait : uint8_t { none, closed, comma, key, colon, escaped, escaped_comma, escaped_brace };
    enum class String : uint8_t { other, key, member };   // other: an array's string, or the call is not to be mended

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
    std::string args;           // every argument byte as written
    Phase phase = Phase::lead;
    size_t scanned = 0;         // bytes of args the tracker has seen
    size_t begin = 0;           // where the value starts in args
    size_t sent = 0;            // bytes of args sent as tool_args
    size_t solid = 0;           // end of the last character of args that is not white space
    uint32_t depth = 0;
    bool in_string = false, escape = false;
    const json::Value* parameters = nullptr;   // the called tool's schema; null: the request does not offer the tool
    bool follow = true;         // the quotes are followed: not in brackets deeper than `objects` holds
    uint64_t objects = 0;       // the open objects (1) and arrays (0), the innermost lowest
    char before = 0;            // the last character outside strings that is not white space
    String string = String::other;
    bool odd = false;           // an odd number of escaped quotes so far in the line of the member's string
    Wait wait = Wait::none;
    size_t hold_at = std::string::npos;
    bool members = false;       // the value has a member's string in it
    size_t value_end = 0;       // whole: behind the value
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
        phase = Phase::lead;
        scanned = begin = sent = solid = 0;
        depth = 0;
        in_string = escape = odd = members = false;
        parameters = nullptr;
        follow = true;
        objects = 0;
        before = 0;
        string = String::other;
        release();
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
        for (const ToolSpec& t : tools) {
            if (t.name != name) continue;
            parameters = &t.function["parameters"];
            break;
        }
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

    // ---- quotes that may need a mend: where the text stops being sent ----

    void hold(Wait w, size_t at) {
        wait = w;
        hold_at = at;
    }
    void release() { hold(Wait::none, std::string::npos); }

    void string_opens() {
        string = before == ':'                                             ? String::member
                 : (objects & 1) != 0 && (before == '{' || before == ',') ? String::key
                                                                           : String::other;
        odd = false;
        members = members || string == String::member;
    }
    // The string's closing quote is at `at`. Behind `\", ` it may be the opening one of a key.
    void string_closes(size_t at) {
        if (string == String::member) hold(Wait::closed, wait == Wait::escaped_comma ? hold_at : at);
        else if (wait == Wait::key) wait = Wait::colon;
    }
    // An escaped quote, its backslash at `at`. Only one that would open a pair can be the string's end with a backslash
    // too much (mend.cpp), and it stands behind text: the quotes of ordinary text are hardly ever held back.
    void string_escapes(size_t at) {
        if (string == String::key) {
            if (wait == Wait::none) hold(Wait::key, at);
        } else if (string == String::member) {
            odd = !odd;
            if (odd && behind_text(args, at)) hold(Wait::escaped, at);
            else release();
        }
    }
    // Any other character inside a string while something waits.
    void string_goes_on(char c) {
        if (wait == Wait::key || c == ' ' || c == '\n' || c == '\r' || c == '\t') return;
        if (c == ',' && (wait == Wait::escaped || wait == Wait::escaped_brace)) wait = Wait::escaped_comma;
        else if ((c == '}' || c == ']') && (wait == Wait::escaped || wait == Wait::escaped_brace)) wait = Wait::escaped_brace;
        else if (c != '{' || wait != Wait::escaped_comma) release();
    }
    // A character outside strings that is not white space, behind a member's string or a key; false: the quote before it
    // cannot be right.
    bool after_string(char c) {
        switch (wait) {
            case Wait::closed:
                if (c == ',') wait = Wait::comma;
                return c == ',' || c == '}' || c == ']';
            case Wait::comma:
                if ((objects & 1) != 0) {
                    if (c == '"') wait = Wait::key;
                    else if (c == '}' && before == '{') wait = Wait::closed;
                    else return false;
                } else if (c != '{') {
                    release();   // a list's next value of another kind: no text looks like this
                }
                return true;
            default:
                release();
                return c == ':';
        }
    }

    // Moves the tracker over the new argument text and sends what is certain: everything up to the last character
    // that is not white space (inside a value white space is followed by more of it, after it the end is stripped), and
    // nothing from hold_at on.
    // `t` holds whole characters (Utf8Stream), so stripping it alone finds that end without rescanning a long run of
    // white space at every token.
    void args_text(std::string_view t) {
        if (phase == Phase::done) return;
        args += t;
        if (const size_t k = py::rstrip(t).size(); k != 0) solid = args.size() - t.size() + k;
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
                const char c = args[scanned++];
                if (in_string) {
                    if (escape) {
                        escape = false;
                        if (c == '"' && string != String::other) string_escapes(scanned - 2);
                        else if (c == 'n') odd = false;   // mend.cpp pairs the quotes of a line
                    } else if (c == '\\') {
                        escape = true;
                        if (wait != Wait::none && wait != Wait::key) release();
                    } else if (c == '"') {
                        in_string = false;
                        if (string != String::other) string_closes(scanned - 1);
                    } else if (wait != Wait::none) {
                        string_goes_on(c);
                    }
                    if (in_string || depth > 0) continue;
                } else {
                    if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
                    if (wait != Wait::none) {
                        const size_t at = hold_at;
                        if (!after_string(c)) {
                            hold_at = at;
                            phase = Phase::mend;
                            continue;
                        }
                    }
                    if (c == '"') {
                        in_string = true;
                        if (follow) string_opens();
                        before = c;
                        continue;
                    }
                    before = c;
                    if (c == '{' || c == '[') {
                        ++depth;
                        objects = objects << 1 | static_cast<uint64_t>(c == '{');
                        if (depth == 64) follow = false, string = String::other;   // objects is full
                        continue;
                    }
                    if (c != '}' && c != ']') continue;
                    objects >>= 1;
                    if (depth > 1) {
                        --depth;
                        continue;
                    }
                    depth = 0;
                }
                // the first value is complete if it is JSON; if not, no longer text is either
                const std::string_view value = std::string_view(args).substr(begin, scanned - begin);
                if (doc.parse(value)) {
                    if (members) {   // its last "} may be a text's own (print("}")): the next token tells
                        phase = Phase::whole;
                        value_end = scanned;
                        continue;
                    }
                    send_args(scanned);
                    finish_call(value, true);
                    return;
                }
                phase = Phase::raw;
                continue;
            }
            scanned = args.size();   // raw, mend, whole or scalar: nothing to track
        }
        // (a backslash waits for what it escapes: before a quote it may be one too much)
        if (phase == Phase::value) send_args(std::min({solid, hold_at, scanned - (escape && string != String::other)}));
        else if (phase == Phase::raw) send_args(std::min(solid, hold_at));
        else if (phase == Phase::mend) send_args(hold_at);
        else if (phase == Phase::whole) send_args(std::min(hold_at, value_end));
    }

    // Whether the text behind a complete value is not part of it: none, or none that could be the rest of its last string
    // (or of one before it). That would have a backslash in it, or the quote that really ends the string, and then the
    // call's } at its end. Not so are JSON values right behind the first (some models write the arguments twice), prose,
    // and the end once more behind a text that ends with a line.
    bool apart(std::string_view value, std::string_view s, bool complete) {
        for (s = py::strip(s); s.starts_with('{') || s.starts_with('['); s = py::strip(s)) {
            const size_t end = brackets_end(s);
            if (end == 0 || !doc.parse(s.substr(0, end))) break;
            s.remove_prefix(end);
        }
        if (complete && s.starts_with('"') && value.ends_with(s)) {
            const std::string_view text = value.substr(0, value.size() - s.size());
            if (text.ends_with("\\n") && (text.size() - 1 - text.find_last_not_of('\\', text.size() - 2)) % 2 == 0) return true;
        }
        return s.find('\\') == std::string_view::npos && (s.find('"') == std::string_view::npos || (complete && !s.ends_with('}')));
    }

    // The call's tool_end; `value` is the final arguments text (already sent in pieces, unless said otherwise).
    void finish_call(std::string_view value, bool complete) {
        phase = Phase::done;
        std::string raw_text;
        if (!complete) {
            raw_text.assign(kCallsText);
            raw_text += name_text;
            raw_text += kArgsText;
            raw_text += args;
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
        if (phase == Phase::whole) {
            const std::string_view all(args), first = all.substr(begin, value_end - begin);
            if (apart(first, all.substr(value_end), complete)) {
                send_args(value_end);
                finish_call(first, true);
                return;
            }
        }
        // An unfinished value or text that is no JSON. A quote in it that cannot be right may be mended, if the model
        // ended the call itself and the mended text goes on from what was sent. Else the stripped text, as written.
        if (complete && hold_at != std::string::npos && mend_quotes(rest, parameters, tmp) &&
            std::string_view(tmp).starts_with(rest.substr(0, sent - begin))) {
            event(EventKind::tool_args, std::string_view(tmp).substr(sent - begin));
        } else {
            send_args(solid);
            tmp.assign(rest);
        }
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
