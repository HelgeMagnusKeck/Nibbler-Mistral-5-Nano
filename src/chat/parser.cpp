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
constexpr size_t kQuoteLook = 256;   // how far Impl::quote() looks for what follows a quote
constexpr size_t kMendKeys = 256;    // more members than this in one object: not mended (keeps Mender linear)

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

size_t skip_space(std::string_view s, size_t i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
    return i;
}

// The end of the string whose opening quote is at i: its next quote that is not escaped, or npos.
size_t string_end(std::string_view s, size_t i) {
    for (++i; i < s.size() && s[i] != '"'; ++i)
        if (s[i] == '\\') ++i;
    return i < s.size() ? i : std::string_view::npos;
}

// The end of the first value of s, which starts with { [ or ", by its brackets and strings; npos when it has none.
size_t value_end(std::string_view s) {
    size_t depth = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '"') i = string_end(s, i);
        else if (s[i] == '{' || s[i] == '[') ++depth;
        else if ((s[i] == '}' || s[i] == ']') && depth > 0) --depth;
        if (i == std::string_view::npos) return i;
        if (depth == 0) return i + 1;
    }
    return std::string_view::npos;
}

// Every parameter name in a tool's schema, those of nested objects too.
void property_names(const json::Value& v, std::vector<std::string_view>& out) {
    for (const json::Value& i : v.items()) property_names(i, out);
    for (const json::Member& m : v.members()) {
        if (m.key == "properties")
            for (const json::Member& p : m.value.members()) out.push_back(p.key);
        property_names(m.value, out);
    }
}

// Mends a whole call's arguments that are no JSON because quotes in its strings are misplaced: a quote inside a string
// without its backslash, or a backslash before the quote that ends a string. `from`: the first doubtful quote
// (Impl::quote); everything before it stays. One pass, linear in the text.
//
// A member's string ends at a quote that `, "key":` follows, or brackets that lead to the call's end or to the next
// object of an array. In code such a quote may be the text's own, and to end there would cut the text without a trace.
// Two things tell them apart: the key must be a parameter of the tool that this object does not have yet, and the
// string's quotes must be even in number (a cut at the closing quote of "x" leaves an odd one). Where the two disagree
// the answer is false: the call stays as written, broken, and the client refuses it.
class Mender {
public:
    Mender(std::string_view text, size_t from, std::span<const std::string_view> names)
        : s_(text), from_(from), names_(names) {}

    bool run(std::string& out) {
        size_t i = 0;
        bool after = false;   // a value has just ended
        for (;;) {
            i = skip_space(s_, i);
            if (after && open_.empty()) break;
            if (i == s_.size()) return false;
            const char c = s_[i];
            if (after) {
                ++i;
                if (c == (open_.back().object ? '}' : ']')) {
                    open_.pop_back();
                    continue;
                }
                if (c != ',' || (open_.back().object && !key(i))) return false;
                after = false;
                continue;
            }
            if (c == '{' || c == '[') {
                open_.push_back({c == '{', {}});
                i = skip_space(s_, i + 1);
                if (i < s_.size() && s_[i] == (c == '{' ? '}' : ']')) {
                    ++i;
                    open_.pop_back();
                    after = true;
                } else if (c == '{' && !key(i)) {
                    return false;
                }
                continue;
            }
            if (c == '"') {
                if (!open_.empty() && open_.back().object) {
                    if (!member_string(i)) return false;
                } else {
                    i = string_end(s_, i);
                    if (i == std::string_view::npos) return false;
                    ++i;
                }
            } else {
                const size_t n = scalar_end(s_.substr(i));
                if (n == 0) return false;
                i += n;
            }
            after = true;
        }
        if (i != s_.size() || fixes_.empty()) return false;   // more text after the value: it did not end there
        out.clear();
        size_t at = 0;
        for (const Fix& f : fixes_) {
            out += s_.substr(at, f.at - at);
            if (f.drop) at = f.at + 1;
            else out += '\\', at = f.at;
        }
        out += s_.substr(at);
        return true;
    }

private:
    struct Open {
        bool object;
        std::vector<std::string_view> keys;
    };
    struct Fix {
        size_t at;
        bool drop;   // the backslash there goes; else one is put before the quote there
    };
    enum class Next : uint8_t { text, end, other_key };   // after a quote: no end; an end; `, "key":` of no such parameter, or a broken key

    // The `"key" :` at i (white space before it skipped): its name and the position after the colon, or false.
    bool key_at(size_t i, std::string_view& name, size_t& after) const {
        i = skip_space(s_, i);
        if (i == s_.size() || s_[i] != '"') return false;
        const size_t end = string_end(s_, i);
        if (end == std::string_view::npos) return false;
        name = s_.substr(i + 1, end - i - 1);
        after = skip_space(s_, end + 1);
        return after < s_.size() && s_[after++] == ':';
    }

    bool known(std::string_view name) const {
        return names_.empty() ? tool_name_like(name) : std::find(names_.begin(), names_.end(), name) != names_.end();
    }

    bool key(size_t& i) {
        std::string_view name;
        if (!key_at(i, name, i) || !known(name) || open_.back().keys.size() == kMendKeys) return false;
        open_.back().keys.push_back(name);
        return true;
    }

    Next key_next(size_t i, const Open* object) const {
        std::string_view name;
        if (const size_t from = i; !key_at(i, name, i)) {   // a key with a quote missing or escaped: "key\": or key":
            const auto quoting = [this](size_t k) { return k < s_.size() && (s_[k] == '"' || s_[k] == '\\' || s_[k] == ' '); };
            size_t k = skip_space(s_, from);
            while (quoting(k)) ++k;
            const size_t begin = k;
            while (k < s_.size() && tool_name_like(s_.substr(k, 1))) ++k;
            const bool some = k > begin;
            while (quoting(k)) ++k;
            return some && k < s_.size() && s_[k] == ':' ? Next::other_key : Next::text;
        }
        const bool used = object && std::find(object->keys.begin(), object->keys.end(), name) != object->keys.end();
        return known(name) && !used ? Next::end : Next::other_key;
    }

    // What the text from i on, after a quote in the innermost object's string, makes of that quote.
    Next next(size_t i) const {
        size_t depth = open_.size();
        for (;; ++i) {
            i = skip_space(s_, i);
            if (depth == 0) return i == s_.size() ? Next::end : Next::text;
            if (i == s_.size()) return Next::text;
            if (s_[i] == ',') break;
            if (s_[i] != (open_[depth - 1].object ? '}' : ']')) return Next::text;
            --depth;
        }
        if (open_[depth - 1].object) return key_next(i + 1, &open_[depth - 1]);
        i = skip_space(s_, i + 1);
        return i < s_.size() && s_[i] == '{' ? key_next(i + 1, nullptr) : Next::text;
    }

    // The member's string whose opening quote is at i; i becomes the position after it. False: unclear where it ends.
    bool member_string(size_t& i) {
        bool even = true, mended = false;   // the string's own quotes so far
        for (++i; i < s_.size(); ++i) {
            if (s_[i] == '\\') {
                if (++i == s_.size()) return false;
                if (s_[i] != '"') continue;
                if (i > from_) {
                    const size_t k = skip_space(s_, i + 1);
                    if (k < s_.size() && s_[k] == ',' && next(k) == Next::end) {
                        if (!even) return false;
                        fixes_.push_back({i - 1, true});
                        ++i;
                        return true;
                    }
                }
                even = !even;
            } else if (s_[i] == '"') {
                const Next n = i < from_ ? Next::end : next(i + 1);
                if (n == Next::end) {
                    ++i;
                    return even || !mended;
                }
                if (n == Next::other_key && (even || !mended)) return false;
                fixes_.push_back({i, false});
                mended = true;
                even = !even;
            }
        }
        return false;
    }

    std::string_view s_;
    size_t from_;
    std::span<const std::string_view> names_;   // none: anything that looks like a name may be a parameter
    std::vector<Open> open_;
    std::vector<Fix> fixes_;
};

}  // namespace

struct Parser::Impl {
    explicit Impl(const text::Tokenizer& t) : tok(t), utf8(t) {}

    enum class State : uint8_t { content, reasoning, name, args, ended };
    // Where the open call's arguments are: before their first character, inside a value that starts with { [ or "
    // (tracked), after a value that turned out not to be JSON (raw text), inside a number or literal (held whole),
    // held from a doubtful quote on (Quote::doubt: the call's end decides, end_call), or done (the value is complete and
    // was sent with tool_end; the rest is dropped).
    enum class Phase : uint8_t { lead, value, raw, scalar, doubt, done };
    enum class Quote : uint8_t { right, doubt, open };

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
    bool member = false;        // the string is an object member's value: only these are mended
    bool odd = false;           // its escaped quotes so far are odd in number
    size_t held_at = std::string::npos;   // the quote in args from which on nothing is sent: open, or doubtful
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
        in_string = escape = member = odd = false;
        held_at = std::string::npos;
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
    // that ends a string; the client refuses the call then and the model writes it all again. `at` is a quote in a
    // member's string, or the backslash of an escaped one. `doubt`: the arguments cannot become JSON any more, whatever
    // follows (after a member's string JSON has `}` or `, "key":`; a \" that `, "key":` follows would leave the key
    // outside a string); or it closes the string before a `}` with an odd number of quotes in it, which may be code cut
    // at \"x" }: whether text follows the value tells. `open`: the text after it does not tell yet. Past kQuoteLook
    // bytes a quote counts as right, which keeps the parser linear.
    Quote quote(size_t at) const {
        const std::string_view s = args;
        const Quote more = s.size() - at > kQuoteLook ? Quote::right : Quote::open;
        const bool escaped = s[at] == '\\';
        if (escaped) {
            if (at + 1 == s.size()) return Quote::open;
            if (s[at + 1] != '"') return Quote::right;
        }
        const Quote no_key = escaped ? Quote::right : Quote::doubt;   // no `, "key":` follows
        size_t k = skip_space(s, at + 1 + escaped);
        if (k == s.size()) return more;
        if (!escaped && s[k] == '}') return odd ? Quote::doubt : Quote::right;
        if (s[k] != ',') return no_key;
        k = skip_space(s, k + 1);
        if (k == s.size()) return more;
        if (s[k] != '"') return no_key;
        if (escaped) {   // that quote may be the string's end
            const size_t n = skip_space(s, k + 1);
            if (n == s.size()) return more;
            if (s[n] == ',' || s[n] == '}' || s[n] == '"') return Quote::right;
        }
        k = string_end(s, k);
        if (k == std::string_view::npos) return more;
        k = skip_space(s, k + 1);
        if (k == s.size()) return more;
        return (s[k] == ':') == escaped ? Quote::doubt : Quote::right;
    }

    // The names of the open call's parameters, from the request's tools (none: unknown).
    std::vector<std::string_view> parameters() const {
        std::vector<std::string_view> names;
        for (const ToolSpec& t : tools)
            if (t.name == name) property_names(t.function, names);
        return names;
    }

    // Moves the tracker over the new argument text and sends what is certain: everything up to the last character
    // that is not white space (inside a value white space is followed by more of it, after it the end is stripped).
    // `t` holds whole characters (Utf8Stream), so stripping it alone finds that end without rescanning a long run of
    // white space at every token.
    void args_text(std::string_view t) {
        if (phase == Phase::done) return;
        args += t;
        if (const size_t k = py::rstrip(t).size(); k != 0) solid = args.size() - t.size() + k;
        if (phase == Phase::doubt) return;
        held_at = std::string::npos;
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
                    if (const Quote q = quote(scanned); q != Quote::right) {
                        held_at = scanned;
                        send_args(held_at);
                        if (q == Quote::doubt) phase = Phase::doubt;
                        return;
                    }
                }
                const char c = args[scanned++];
                if (in_string) {
                    if (escape) escape = false, odd ^= c == '"';
                    else if (c == '\\') escape = true;
                    else if (c == '"') in_string = false;
                    if (in_string || depth > 0) continue;
                } else if (c == '"') {
                    in_string = true;
                    odd = false;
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
        if (phase == Phase::value || phase == Phase::raw) send_args(solid);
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
        const size_t first = phase == Phase::doubt ? value_end(rest) : std::string_view::npos;
        const bool valid = first != std::string_view::npos && doc.parse(rest.substr(0, first));   // the odd quotes only
        // the pieces sent end at the doubtful quote; the rest comes in one piece
        if (phase == Phase::doubt && complete && !(valid && first == rest.size())) {
            const std::vector<std::string_view> names = parameters();
            std::string mended;
            if (Mender(rest, held_at - begin, names).run(mended) && doc.parse(mended)) {
                event(EventKind::tool_args, std::string_view(mended).substr(held_at - begin));
                sent = args.size();
                finish_call(mended, true);
                return;
            }
        }
        if (valid) {   // as without the doubt: the first value, the rest dropped
            tmp.assign(rest.substr(0, first));
            send_args(begin + first);
            finish_call(tmp, true);
            return;
        }
        // an unfinished value or text that is no JSON: the stripped text, as written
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
