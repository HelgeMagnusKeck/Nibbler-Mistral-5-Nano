// mend.cpp - the reading behind mend.h: one walk over the arguments as the tool's schema describes them. Structure is
// taken as written; only the strings of object members are open to question, and there every quote is an end, text, or
// in doubt, by what follows it. The first doubt ends the walk, so there is no search and no guess to take back.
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
constexpr size_t kNameWork = 4;   // a key compared with a name of the object's, in bytes looked ahead

constexpr bool space(char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; }
constexpr bool digit(char c) { return c >= '0' && c <= '9'; }
constexpr bool scalar_char(char c) {
    return digit(c) || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '-' || c == '+' || c == '.';
}

class Mender {
public:
    Mender(std::string_view text, std::string& out) : s_(text), n_(text.size()), out_(out) {}

    bool run(const Value& parameters) {
        out_.clear();
        if (n_ == 0 || s_[0] != '{') return false;
        const size_t end = object(0, &parameters);
        if (end != n_ || !mended_) return false;
        out_ += s_.substr(copied_);
        return true;
    }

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
    // The schema of an object's parameter; null: not in the object's schema.
    const Value* parameter(const Level& l, std::string_view name) {
        if (l.schema == nullptr) return nullptr;
        const Value& all = (*l.schema)["properties"];
        work_ += kNameWork * all.size();
        return all.find(name);
    }
    // A parameter the object may still get: in its schema, and not there yet.
    bool open_name(const Level& l, std::string_view name) { return parameter(l, name) != nullptr && !used(l, name); }
    bool required(const Level& l, std::string_view name) {
        const Value& all = (*l.schema)["required"];
        work_ += kNameWork * all.size();
        for (const Value& r : all.items())
            if (r.as_string() == name) return true;
        return false;
    }

    // Whether `, "name":` comes after a quote once more behind i: then either could be where the parameter begins.
    bool again(std::string_view name, size_t i) {
        work_ += n_ - i;
        for (; (i = s_.find(name, i)) != npos; ++i) {
            if (s_[i - 1] != '"' || key_at(i - 1).after == 0) continue;
            size_t b = i - 1;
            while (space(s_[b - 1])) --b;   // ends at the latest at the call's {
            if (s_[b - 1] != ',') continue;
            for (--b; space(s_[b - 1]);) --b;
            if (s_[b - 1] == '"') return true;
        }
        return false;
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
            return k.after != 0 && (l.schema == nullptr || open_name(l, k.name));
        }
        i = skip(i + 1);
        if (!is(i, '{')) return false;
        const Key k = key_at(i + 1);
        return k.after != 0 && (l.schema == nullptr || !lists_parameters(*l.schema) ||
                                (*l.schema)["properties"].find(k.name) != nullptr);
    }

    // A quote without a backslash at q in a member's string with `quotes` quotes before it.
    Verdict plain_quote(size_t q, size_t quotes) {
        const Level& l = levels_.back();
        const size_t i = skip(q + 1);
        if (is(i, '}')) {
            if (levels_.size() == 1) return skip(i + 1) == n_ ? Verdict::end : Verdict::text;
            if (clean(q)) return Verdict::end;
            if (!goes_on(i)) return Verdict::text;
            return mended_ || l.schema == nullptr ? Verdict::doubt : Verdict::end;
        }
        if (!is(i, ',')) return i == n_ ? Verdict::doubt : Verdict::text;
        const Key k = key_at(i + 1);
        const bool fits = k.after != 0 && open_name(l, k.name);
        if (k.after == 0 || (k.slip != 0 && !fits)) return Verdict::text;
        if (k.slip == 0 && clean(q, k.after))
            return fits || (l.schema == nullptr && !used(l, k.name)) ? Verdict::end : Verdict::doubt;
        if (l.schema == nullptr) return Verdict::doubt;
        if (fits) return !mended_ || (required(l, k.name) && !again(k.name, k.after)) ? Verdict::end : Verdict::doubt;
        // Not a parameter that could follow: a JSON text inside the string, if this quote closes a pair in it. If not,
        // the string may as well end here, before a parameter the model made up.
        return mended_ && quotes % 2 == 1 ? Verdict::text : Verdict::doubt;
    }

    // Whether a quote in the string that opens at `open` looks like the first of a pair: a word behind it, and before it
    // (at i) the string's start, white space or what opens things. The next quote may be its partner then, whatever the
    // count says (a 5" pipe has a quote without one).
    bool opening(size_t open, size_t i, size_t behind) const {
        if (behind >= n_) return false;
        const char c = s_[behind], b = s_[i];
        if (!digit(c) && !(c >= 'a' && c <= 'z') && !(c >= 'A' && c <= 'Z') && c != '_') return false;
        return i == open || space(b) || std::string_view("([{<=,:").find(b) != npos || ((b == 'n' || b == 't') && s_[i - 1] == '\\');
    }

    // A quote with a backslash (at b) in the member's string that opens at `open`, the `quotes`th quote in it; `paired`:
    // the one before it looks like an opening one.
    Verdict escaped_quote(size_t open, size_t b, size_t quotes, bool paired) {
        const Level& l = levels_.back();
        const size_t i = skip(b + 2);
        if (is(i, '}')) {
            if (levels_.size() == 1) {
                if (skip(i + 1) != n_) return Verdict::text;
            } else if (!clean(b + 1)) {
                return goes_on(i) ? Verdict::doubt : Verdict::text;
            }
        } else if (is(i, ',')) {
            const Key k = key_at(i + 1);
            if (k.after == 0) return Verdict::text;
            const bool well = k.slip == 0 && clean(b + 1, k.after);
            if (!open_name(l, k.name)) {
                if (k.slip != 0) return Verdict::text;
                return well || quotes % 2 == 1 || l.schema == nullptr ? Verdict::doubt : Verdict::text;
            }
            if (!well && (!required(l, k.name) || again(k.name, k.after))) return Verdict::doubt;
        } else {
            return Verdict::text;
        }
        // The string ends here. Either the backslash is too much, or it is right and the string's own quote is missing:
        // the end of "say \"hi\", 27\" (inches), or a folder's last backslash that should have been two.
        if (quotes % 2 == 0 || paired || b - 1 == open || digit(s_[b - 1])) return Verdict::doubt;
        const std::string_view text = s_.substr(open + 1, b - open - 1);
        const size_t slash = text.rfind("\\\\");
        return slash != npos && text.find('.', slash) == npos ? Verdict::doubt : Verdict::end;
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
        size_t quotes = 0;
        bool paired = false;   // the last quote looks like the first of a pair
        for (size_t p = open + 1; (p = s_.find_first_of("\"\\", p)) != npos;) {
            if (spent()) return 0;
            if (s_[p] == '\\') {
                if (is(p + 1, '"')) {
                    const Verdict v = escaped_quote(open, p, ++quotes, paired);
                    if (v == Verdict::doubt) return 0;
                    if (v == Verdict::end) {
                        drop_backslash(p);
                        return p + 2;
                    }
                    paired = opening(open, p - 1, p + 2);
                }
                p += 2;
                continue;
            }
            const Verdict v = plain_quote(p, quotes);
            if (v == Verdict::doubt) return 0;
            if (v == Verdict::end) {
                // A quote without its partner before the end: the model may have written one for two ("say "hi"}).
                const char last = s_[p - 1];
                const bool broken_off = (quotes % 2 == 1 || paired) && !space(last) && !((last == 'n' || last == 't') && s_[p - 2] == '\\');
                return broken_off ? 0 : p + 1;
            }
            add_backslash(p);
            ++quotes;
            paired = opening(open, p - 1, p + 1);
            ++p;
        }
        return 0;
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
                if (open_name(l, k.name)) drop_backslash(k.slip);
                else k.after = 0;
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
    std::string& out_;
    size_t copied_ = 0;        // bytes of s_ that are in out_
    bool mended_ = false;
    std::vector<Level> levels_;
    std::vector<std::string_view> used_;
    size_t work_ = 0;
    // clean()'s last failure: the quote it started at, the first bracket behind it (up to there the scan was where it
    // started) and where it failed.
    size_t failed_from_ = 0, failed_flat_ = 0, failed_at_ = 0;
};

}  // namespace

bool lists_parameters(const Value& parameters) noexcept {
    const Value& p = parameters["properties"];
    return p.is_object() && p.size() != 0;
}

bool mend_quotes(std::string_view text, const Value& parameters, std::string& out) {
    if (!lists_parameters(parameters) || !Mender(text, out).run(parameters)) return false;
    json::Document doc;   // what is wrong besides (a number, a trailing comma) is not mended
    return doc.parse(out);
}

}  // namespace fp4::chat
