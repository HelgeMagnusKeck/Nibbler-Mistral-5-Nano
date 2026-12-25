// mend.cpp - the reading behind mend.h: one walk over the arguments as the tool's schema describes them. Structure is
// taken as written; only the strings of object members are open to question, and there every quote is an end, text, or
// in doubt, by what follows it and by what the text before it says about its quotes (how many the line has, whether the
// last one opened a quotation). The first doubt ends the walk, so there is no search and no guess to take back. Where a
// string goes on although it could end as well (a fork), a second walk ends it there: two readings are a doubt too.
#include "src/chat/mend.h"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace fp4::chat {

namespace {

using json::Value;

constexpr size_t npos = std::string_view::npos;
constexpr size_t kDepth = 32;     // objects and arrays inside each other; deeper calls stay as written
constexpr size_t kKeyBytes = 128;
constexpr size_t kWork = 32;      // bytes looked ahead per byte of text, all look-aheads together...
constexpr size_t kWorkFloor = size_t{1} << 20;   // ...and what any text may take
constexpr size_t kForks = 16;     // more places where a string could end after all: as written
constexpr size_t kNameWork = 4;   // a key compared with a name of the object's, in bytes looked ahead

constexpr bool space(char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; }
constexpr bool digit(char c) { return c >= '0' && c <= '9'; }
constexpr bool word(char c) {   // a letter (any byte of one that is not ASCII too), digit or _
    return digit(c) || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || static_cast<unsigned char>(c) >= 0x80;
}
constexpr bool name_char(char c) { return (word(c) && static_cast<unsigned char>(c) < 0x80) || c == '-' || c == '.' || c == '$'; }
constexpr bool scalar_char(char c) { return (name_char(c) && c != '_' && c != '$') || c == '+'; }
// Whether a key looks like a parameter's name: what a member is known by in an object whose schema names none.
bool name_like(std::string_view s) {
    return !s.empty() && !digit(s[0]) && s[0] != '-' && s[0] != '.' && std::all_of(s.begin(), s.end(), name_char);
}

// Whether a key is code or prose between two quotes of a text (", " and ": "), not a name of any kind.
bool no_name(std::string_view s) { return space(s.front()) || space(s.back()) || s.find_first_of(",;(){}[]=+<>|&'`") != npos; }

// Whether a schema names an object's members.
bool lists_parameters(const Value& schema) {
    const Value& p = schema["properties"];
    return p.is_object() && p.size() != 0;
}

class Mender {
public:
    // `end_at`: at which of the forks (plain_quote) the string ends.
    Mender(std::string_view text, std::string& out, size_t end_at = npos) : s_(text), n_(text.size()), end_at_(end_at), out_(out) {}

    bool run(const Value* parameters) {
        out_.clear();
        if (n_ == 0 || s_[0] != '{') return false;
        const size_t end = object(0, parameters);
        // A backslash too much in one string or key and a quote without a partner in another: the text may be cut at a
        // quote between the two, and both quotes right.
        if (end != n_ || !mended_ || (dropped_ && cut_)) return false;
        out_ += s_.substr(copied_);
        return true;
    }
    size_t forks() const { return forks_; }

private:
    enum class Verdict : uint8_t { end, text, doubt };

    struct Level {
        bool object;
        const Value* schema;   // the object's, when it lists its properties; the array's items'; else null
        size_t names;          // where the object's keys start in used_
    };

    struct Key {               // a plain "name": (no escapes in the name)
        std::string_view name;
        size_t after = 0;      // behind the colon; 0: there is no such key
        size_t slip = 0;       // the backslash before its closing quote, if there is one
    };

    size_t skip(size_t i) const {
        while (i < n_ && space(s_[i])) ++i;
        return i;
    }
    bool is(size_t i, char c) const { return i < n_ && s_[i] == c; }

    Key key_at(size_t i) const {
        i = skip(i);
        if (!is(i, '"')) return {};
        size_t e = i + 1;
        while (e < n_ && e - i <= kKeyBytes && s_[e] != '"' && s_[e] != '\\') ++e;
        Key k;
        k.name = s_.substr(i + 1, e - i - 1);
        if (is(e, '\\')) k.slip = e++;
        if (k.name.empty() || !is(e, '"')) return {};
        const size_t colon = skip(e + 1);
        if (is(colon, ':')) k.after = colon + 1;
        return k;
    }

    // The end of the string that opens at i, as written; 0 if there is none.
    size_t written_string(size_t i) const {
        if (!is(i, '"')) return 0;
        for (++i; (i = s_.find_first_of("\"\\", i)) != npos; i += 2)
            if (s_[i] == '"') return i + 1;
        return 0;
    }

    bool spent() const { return work_ > kWork * n_ + kWorkFloor; }

    bool used(const Level& l, std::string_view name) {
        work_ += kNameWork * (used_.size() - l.names);
        return std::find(used_.begin() + static_cast<ptrdiff_t>(l.names), used_.end(), name) != used_.end();
    }
    // The schema of an object's parameter; null: not in the object's schema, or that names none.
    const Value* parameter(const Level& l, std::string_view name) {
        if (l.schema == nullptr) return nullptr;
        const Value& all = (*l.schema)["properties"];
        work_ += kNameWork * all.size();
        return all.find(name);
    }
    // A member the object may still get: not there yet, and in its schema; if that names none, anything like a name.
    bool open_name(const Level& l, std::string_view name) {
        return (l.schema != nullptr ? parameter(l, name) != nullptr : name_like(name)) && !used(l, name);
    }

    // Whether everything after the quote at q is well-formed as written, up to the last } of the call. Then q ends its
    // string: a text that went on behind it would leave its own quotes and brackets there. `key`: behind the "name":
    // that follows q, if one does.
    bool clean(size_t q, size_t key = 0) {
        // the last failed scan came through here in the same state
        if (key != 0 && q > failed_from_ && q < failed_flat_ && key <= failed_at_) return false;
        uint64_t objects = 0;   // the open objects (1) and arrays (0), the innermost lowest
        for (const Level& l : levels_) objects = objects << 1 | static_cast<uint64_t>(l.object);
        size_t depth = levels_.size(), i = q + 1, flat = n_;
        const auto end = [&](bool ok) {
            work_ += std::min(i, n_) - q;
            if (!ok) failed_from_ = q, failed_flat_ = flat, failed_at_ = std::min(i, n_);
            return ok;
        };
        for (;;) {   // behind a value
            i = skip(i);
            if (is(i, '}') || is(i, ']')) {
                flat = std::min(flat, i);
                if ((s_[i] == '}') != ((objects & 1) != 0)) return end(false);
                objects >>= 1;
                i = skip(i + 1);
                if (--depth == 0) return end(i == n_);
                continue;
            }
            if (!is(i, ',')) return end(false);
            for (++i;;) {   // an item: a key in an object, and a value
                i = skip(i);
                if ((objects & 1) != 0) {
                    const size_t e = written_string(i);
                    if (e == 0) return end(false);
                    i = skip(e);
                    if (!is(i, ':')) return end(false);
                    i = skip(i + 1);
                }
                if (is(i, '"')) {
                    const size_t e = written_string(i);
                    if (e == 0) return end(false);
                    i = e;
                    break;
                }
                if (!is(i, '{') && !is(i, '[')) {
                    const size_t from = i;
                    while (i < n_ && scalar_char(s_[i])) ++i;
                    if (i == from) return end(false);
                    break;
                }
                flat = std::min(flat, i);
                if (++depth > 2 * kDepth) return end(false);
                const char close = s_[i] == '{' ? '}' : ']';
                objects = objects << 1 | static_cast<uint64_t>(close == '}');
                i = skip(i + 1);
                if (is(i, close)) break;
            }
        }
    }

    // A } at i inside a nested object: whether what follows it can go on where the open objects and arrays end.
    bool goes_on(size_t i) {
        size_t d = levels_.size();
        while (d > 0 && is(i, levels_[d - 1].object ? '}' : ']')) {
            --d;
            i = skip(i + 1);
        }
        if (d == 0) return i == n_;
        if (!is(i, ',')) return false;
        const Level& l = levels_[d - 1];
        if (l.object) {
            const Key k = key_at(i + 1);
            return k.after != 0 && open_name(l, k.name);
        }
        i = skip(i + 1);
        return is(i, '{') && item_key(l, i + 1);
    }
    // Whether a key at i can be the first of an object in the array `l`.
    bool item_key(const Level& l, size_t i) const {
        const Key k = key_at(i);
        if (k.after == 0) return false;
        const bool listed = l.schema != nullptr && lists_parameters(*l.schema);
        return listed ? (*l.schema)["properties"].find(k.name) != nullptr : name_like(k.name);
    }

    // The character of the text that is written at i, an escape read as what it stands for; 0 at the end.
    char text_at(size_t i) const {
        if (i >= n_) return 0;
        if (s_[i] != '\\') return s_[i];
        const char c = i + 1 < n_ ? s_[i + 1] : '\0';
        return c == 'n' || c == 'r' ? '\n' : c == 't' ? '\t' : c == 'u' ? 'x' : c;
    }

    // What the text of the string being read says about its quotes, from its last line (a quotation hardly ever goes over
    // the end of one), and whether it is inside a literal like {"name": "x", ...} there.
    enum class Pair : uint8_t { opens, closes, either };
    struct Text {
        char before = '\n';        // the text's last character
        bool number = false;       // it ends a number
        bool lone = false;         // it is a letter by itself, like the f of f"...", behind which quotations open
        bool slash = false;        // it is a backslash that escapes what follows in the text's own language
        bool escaped = false;      // behind such a backslash a quotation was opened in the line, and not closed
        bool torn = false;         // the line's quotes do not add up: the backslash is a path's, say
        bool inch = false;         // one of the line's quotes stands behind a number
        bool glued = false;        // the last one stands between two letters
        bool first = true;         // it is the text's first line
        size_t quotes = 0;         // in the line, without escaped ones and '"'
        size_t ticks = 0;          // the line's ' that are no apostrophes
        Pair last = Pair::closes;  // what the last of its quotes looks like
        size_t braces = 0;         // open ones
        uint64_t literals = 0;     // per open brace, the innermost lowest: it opened a literal
        bool in_literal() const { return braces != 0 && (literals & 1) != 0; }
    };

    // Whether the brace at i opens a literal: a name, quoted or not, and a colon follow it.
    bool literal(size_t i) const {
        size_t k = i + 1;
        const size_t limit = std::min(n_, k + kKeyBytes);
        const auto gap = [&] {
            while (k < limit && space(text_at(k))) k += s_[k] == '\\' ? 2 : 1;
        };
        const auto quote = [&] {
            if (text_at(k) != '"') return false;
            k += s_[k] == '\\' ? 2 : 1;
            return true;
        };
        gap();
        const bool quoted = quote();
        const size_t from = k;
        while (k < limit && (name_char(s_[k]) || (quoted && s_[k] == ' '))) ++k;
        if (k == from || quoted != quote()) return false;
        gap();
        return is(k, ':') && !is(k + 1, ':');
    }

    void read(Text& t, size_t i, char c) const {   // the character c of the text, written at i
        if (c == '\n') {
            t.quotes = t.ticks = 0;
            t.first = t.escaped = t.torn = t.inch = false;
        } else if (c == '\'') {
            t.ticks += !word(t.before) || !word(text_at(i + 1));
        } else if (c == '{') {
            ++t.braces;
            t.literals = t.literals << 1 | static_cast<uint64_t>(literal(i));
        } else if (c == '}' && t.braces > 0) {
            --t.braces;
            t.literals >>= 1;
        }
        t.slash = c == '\\' && !t.slash;
        t.number = digit(c) && (t.number || !word(t.before));
        t.lone = word(c) && !digit(c) && !word(t.before) && t.before != '"';
        t.before = c;
    }

    // What a quote looks like that stands behind the text `t` and before `z` (0: the end).
    static Pair pair(const Text& t, char z) {
        const char a = t.before;
        const bool opening = t.lone || space(a) || std::string_view("([{<>=,:;+-!&|?~^%*/#@$'`\"").find(a) != npos;
        const bool closing = z == 0 || space(z) || std::string_view(")]},;:.!?>'`\"").find(z) != npos;
        return closing && !opening ? Pair::closes : !closing && (opening || word(z)) ? Pair::opens : Pair::either;
    }

    // Whether a quote before `z` can stand for inches.
    static bool inches(const Text& t, char z) { return t.number && std::string_view("}]:;").find(z) == npos; }

    // A quote of the text; `next`: where the text goes on behind it.
    void read_quote(Text& t, size_t next) const {
        const char z = text_at(next);
        if (t.slash) {
            t.torn = t.torn || (t.escaped && word(z));
            t.escaped = !t.escaped;
        } else if (t.before != '\'' || z != '\'') {
            t.last = pair(t, z);
            t.inch = t.inch || inches(t, z);
            t.glued = word(t.before) && !t.lone && word(z);
            ++t.quotes;
        }
        t.slash = t.lone = t.number = false;
        t.before = '"';
    }

    // What a quote is by the text before it: the end of the string (no quotation is open), one of the text's (it closes
    // the quotation that the last quote opened), a likely end (a quote before it stands for inches, or the text starts
    // inside a quotation), or torn: the count and the look of the last quote do not agree.
    enum class Look : uint8_t { end, likely, text, torn };
    static Look look(const Text& t) {
        const bool odd = t.quotes % 2 != 0;
        if (t.escaped || t.torn) return Look::torn;
        if (t.quotes == 0 || (!odd && t.last != Pair::opens)) return Look::end;
        if (t.last == Pair::closes) return Look::likely;
        return odd && !(t.inch && t.glued) ? Look::text : Look::torn;
    }

    // A quote without a backslash at q in a member's string, `t` the text before it.
    Verdict plain_quote(size_t q, const Text& t) {
        const Level& l = levels_.back();
        const Look here = look(t);
        const size_t i = skip(q + 1);
        if (is(i, '}')) {
            if (levels_.size() == 1) {
                const size_t behind = skip(i + 1);
                if (behind == n_) return here == Look::end || here == Look::likely ? Verdict::end : Verdict::doubt;
                // More text behind the call's end: the string's, if a quotation closes here or may open (print("}")); else
                // the call may be over, and a second object or its last characters once more follow.
                if (here == Look::text) return Verdict::text;
                return pair(t, '}') == Pair::closes || is(behind, '{') || (is(behind, '"') && is(skip(behind + 1), '}'))
                           ? Verdict::doubt : Verdict::text;
            }
            if (clean(q)) return here == Look::end || here == Look::likely ? Verdict::end : Verdict::doubt;
            if (here == Look::text || !goes_on(i)) return Verdict::text;
            return here == Look::end && !t.in_literal() ? Verdict::end : Verdict::doubt;
        }
        if (!is(i, ',')) {
            if (i == n_) return Verdict::doubt;
            // `, "name":` or `}, {"name":` of a member that may come here: the text's, or behind a string that has lost its
            // own quote.
            const Key k = key_at(q);
            if (k.after == 0) return Verdict::text;
            size_t b = back(q);
            if (s_[b] == ',') return open_name(l, k.name) ? Verdict::doubt : Verdict::text;
            if (s_[b] != '{' || levels_.size() < 2 || levels_[levels_.size() - 2].object) return Verdict::text;
            b = back(b);
            return s_[b] == ',' && s_[back(b)] == '}' && item_key(levels_[levels_.size() - 2], q) ? Verdict::doubt : Verdict::text;
        }
        const Key k = key_at(i + 1);
        if (k.after == 0) return Verdict::text;
        const bool well = k.slip == 0 && clean(q, k.after);
        if (!open_name(l, k.name)) {   // a name that cannot come here: the text's, or one the model made up
            if (no_name(k.name)) return Verdict::text;
            if (here == Look::text) return well ? Verdict::doubt : Verdict::text;
            return here == Look::end && well && !used(l, k.name) ? Verdict::end : Verdict::doubt;
        }
        if (here == Look::end) return well || !t.in_literal() || t.before == '\n' ? Verdict::end : Verdict::doubt;
        if (here == Look::text && !well && t.in_literal()) return forks_++ == end_at_ ? Verdict::end : Verdict::text;
        return here == Look::likely && well ? Verdict::end : Verdict::doubt;
    }

    // The last character before i that is not white space (there is one: the call's {).
    size_t back(size_t i) const {
        do --i;
        while (space(s_[i]));
        return i;
    }

    // A quote with a backslash (at b) in the member's string that opens at `open`, `t` the text before it.
    Verdict escaped_quote(size_t open, size_t b, const Text& t) {
        const Level& l = levels_.back();
        const Look here = look(t);
        const size_t i = skip(b + 2);
        if (is(i, '}')) {
            if (levels_.size() == 1) {
                if (skip(i + 1) != n_) return Verdict::text;
            } else if (!clean(b + 1)) {
                if (here == Look::text || !goes_on(i)) return Verdict::text;
                if (t.in_literal()) return Verdict::doubt;
            }
        } else if (is(i, ',')) {
            const Key k = key_at(i + 1);
            if (k.after == 0) return Verdict::text;
            const bool well = k.slip == 0 && clean(b + 1, k.after);
            if (!open_name(l, k.name))
                return no_name(k.name) || (!well && (here == Look::text || k.slip != 0)) ? Verdict::text : Verdict::doubt;
            if (!well && t.in_literal()) return Verdict::doubt;
        } else {
            return Verdict::text;
        }
        // The string ends here. Either the backslash is too much, or it is right and the string's own quote is missing:
        // the end of "say \"hi\", 27\" (inches), or a folder's last backslash that should have been two.
        if (here != Look::end || t.ticks % 2 != 0 || b - 1 == open || digit(s_[b - 1])) return Verdict::doubt;
        size_t k = b;
        while (k > open + 1 && (name_char(s_[k - 1]) || s_[k - 1] == ' ') && s_[k - 1] != '.') --k;
        return k > open + 2 && s_[k - 1] == '\\' && s_[k - 2] == '\\' ? Verdict::doubt : Verdict::end;
    }

    void add_backslash(size_t at) {
        out_ += s_.substr(copied_, at - copied_);
        out_ += '\\';
        copied_ = at;
        mended_ = true;
    }
    void drop_backslash(size_t at) {
        out_ += s_.substr(copied_, at - copied_);
        copied_ = at + 1;
        mended_ = true;
    }

    // Each of these reads one thing and returns the place behind it; 0: no reading, or a doubt.

    size_t member_string(size_t open) {
        Text t;
        for (size_t p = open + 1; p < n_;) {
            if (spent()) return 0;
            const bool escape = s_[p] == '\\';
            const char c = text_at(p);
            if (c != '"') {
                read(t, p, c);
                p += escape ? 2 : 1;
                continue;
            }
            switch (escape ? escaped_quote(open, p, t) : plain_quote(p, t)) {
                case Verdict::doubt: return 0;
                case Verdict::end: {
                    if (look(t) == Look::likely) {
                        if (levels_.back().schema == nullptr && !t.inch) return 0;
                        cut_ = true;
                    }
                    cut_ = cut_ || (p > open + 1 && cut_at(open + 1));
                    if (escape) {
                        drop_backslash(p++);
                        dropped_ = true;
                    }
                    return p + 1;
                }
                case Verdict::text: break;
            }
            // a quotation closes that did not open: the text starts inside it, or the string is over and the call broken
            const char z = text_at(escape ? p + 2 : p + 1);
            if (t.first && t.quotes == 0 && !t.slash && !inches(t, z)) {
                const bool closes = shuts(t, p == open + 1, z);
                if (closes && (!escape || levels_.back().schema == nullptr)) return 0;
                cut_ = cut_ || closes || (word(t.before) && !t.lone);
            }
            if (escape) ++p;
            else add_backslash(p);
            read_quote(t, ++p);
        }
        return 0;
    }

    // Whether the first quote of a text, before `z`, closes: one letter before it, or none, is no sign that it opens.
    static bool shuts(Text t, bool start, char z) {
        t.lone = false;
        return pair(t, z) == Pair::closes || (start && (space(z) || std::string_view(")]},;:.!?>").find(z) != npos));
    }

    // Whether the text of a string goes on where another was cut: behind the quote of a name, a value or a word, or in one
    // (two of three).
    bool cut_at(size_t i) const {
        size_t quotes = 0, k = i;
        for (; text_at(k) == '"'; ++quotes) k += s_[k] == '\\' ? 2 : 1;
        const bool mark = i < n_ && std::string_view(".;:,!?)").find(s_[i]) != npos && is(i + 1, ' ');
        return mark || is(i, ':') || is(i, ',') || quotes == 2 || (quotes == 1 && !word(text_at(k)));
    }

    size_t value(size_t i, const Value* schema) {
        if (is(i, '{')) return object(i, schema);
        if (is(i, '[')) return array(i, schema);
        if (is(i, '"')) return written_string(i);
        const size_t from = i;
        while (i < n_ && scalar_char(s_[i])) ++i;
        return i > from ? i : 0;
    }

    size_t array(size_t i, const Value* schema) {
        if (levels_.size() == kDepth) return 0;
        levels_.push_back({false, schema != nullptr ? schema->find("items") : nullptr, used_.size()});
        const Value* items = levels_.back().schema;
        i = skip(i + 1);
        if (!is(i, ']')) {
            for (;;) {
                if ((i = value(i, items)) == 0) return 0;
                i = skip(i);
                if (is(i, ']')) break;
                if (!is(i, ',')) return 0;
                i = skip(i + 1);
            }
        }
        levels_.pop_back();
        return i + 1;
    }

    size_t object(size_t i, const Value* schema) {
        if (levels_.size() == kDepth) return 0;
        const Level l{true, schema != nullptr && lists_parameters(*schema) ? schema : nullptr, used_.size()};
        levels_.push_back(l);
        i = skip(i + 1);
        while (!is(i, '}')) {
            if (spent()) return 0;
            Key k = key_at(i);
            if (k.after != 0 && k.slip != 0) {
                const size_t e = written_string(i);   // as written it may be a key too
                if (e != 0 && is(skip(e), ':')) return 0;
                if (open_name(l, k.name)) {
                    drop_backslash(k.slip);
                    dropped_ = dropped_ || l.schema == nullptr;   // (a name of the schema's is one)
                } else {
                    k.after = 0;
                }
            }
            if (k.after == 0) {   // a key with escapes in it, as written
                const size_t e = written_string(i);
                if (e == 0) return 0;
                k.name = s_.substr(i + 1, e - i - 2);
                const size_t colon = skip(e);
                if (!is(colon, ':')) return 0;
                k.after = colon + 1;
            }
            if (used(l, k.name)) return 0;
            used_.push_back(k.name);
            i = skip(k.after);
            i = is(i, '"') ? member_string(i) : value(i, parameter(l, k.name));
            if (i == 0) return 0;
            i = skip(i);
            if (is(i, '}')) break;
            if (!is(i, ',')) return 0;
            i = skip(i + 1);
            if (!is(i, '"')) return 0;
        }
        // A required parameter that is not there may have gone into a string before it.
        if (l.schema != nullptr)
            for (const Value& r : (*l.schema)["required"].items())
                if (r.is_string() && !used(l, r.as_string())) return 0;
        used_.resize(l.names);
        levels_.pop_back();
        return i + 1;
    }

    const std::string_view s_;
    const size_t n_;
    const size_t end_at_;
    std::string& out_;
    size_t copied_ = 0;        // bytes of s_ that are in out_
    bool mended_ = false;
    std::vector<Level> levels_;
    std::vector<std::string_view> used_;
    size_t work_ = 0;
    bool dropped_ = false;     // a backslash before the last quote of a string or key was too much
    bool cut_ = false;         // a string's text looks cut inside a quotation
    size_t forks_ = 0;         // quotes so far that could be a string's end but for a quotation that is open there
    // clean()'s last failure: the quote it started at, the first bracket behind it (up to there the scan was where it
    // started) and where it failed.
    size_t failed_from_ = 0, failed_flat_ = 0, failed_at_ = 0;
};

}  // namespace

bool mend_quotes(std::string_view text, const Value* parameters, std::string& out) {
    Mender first(text, out);
    if (!first.run(parameters)) return false;
    // At a fork the text went on: a literal like {"a": "x", "b": 1} in it. If the string can end there too, the text may
    // have been cut inside a quotation.
    if (first.forks() > kForks) return false;
    std::string other;
    for (size_t k = 0; k < first.forks(); ++k)
        if (Mender(text, other, k).run(parameters)) return false;
    json::Document doc;   // what is wrong besides (a number, a trailing comma) is not mended
    return doc.parse(out);
}

}  // namespace fp4::chat
