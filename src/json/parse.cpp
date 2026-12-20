// parse.cpp - the reader: one pass over the text, an explicit stack instead of recursion, strings scanned
// sixteen bytes at a time. README.md explains the design and has the measured numbers.
#include "src/json/json.h"

#include "src/json/simd.h"
#include "src/json/utf8.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>

namespace fp4::json {

struct detail::Access {
    static Value big_integer(const char* text, size_t size) noexcept {
        Value v;
        v.kind_ = Value::Kind::big_integer;
        v.size_ = static_cast<uint32_t>(size);
        v.u_.s = text;
        return v;
    }
};

namespace {

using detail::nibbles;

constexpr size_t kMaxInput = 0xFFFF'FF00;   // sizes and counts in a Value are 32 bits wide
constexpr size_t kPairwiseMax = 32;         // objects up to this size compare their keys pair by pair

enum : uint8_t {
    kSpace = 1,   // JSON whitespace
    kStop = 2,    // ends a run of plain string bytes: quote, backslash, control character
};

constexpr std::array<uint8_t, 256> kClass = [] {
    std::array<uint8_t, 256> table{};
    table[' '] = table['\t'] = table['\n'] = table['\r'] = kSpace;
    for (unsigned c = 0; c < 0x20; ++c) table[c] |= kStop;
    table['"'] |= kStop;
    table['\\'] |= kStop;
    return table;
}();

// The character a one-letter escape stands for; 0 for everything that is not one.
constexpr std::array<uint8_t, 256> kUnescape = [] {
    std::array<uint8_t, 256> table{};
    table['"'] = '"';
    table['\\'] = '\\';
    table['/'] = '/';
    table['b'] = '\b';
    table['f'] = '\f';
    table['n'] = '\n';
    table['r'] = '\r';
    table['t'] = '\t';
    return table;
}();

constexpr std::array<uint8_t, 256> kHex = [] {
    std::array<uint8_t, 256> table{};
    table.fill(0xFF);
    for (unsigned c = '0'; c <= '9'; ++c) table[c] = static_cast<uint8_t>(c - '0');
    for (unsigned c = 'a'; c <= 'f'; ++c) table[c] = static_cast<uint8_t>(c - 'a' + 10);
    for (unsigned c = 'A'; c <= 'F'; ++c) table[c] = static_cast<uint8_t>(c - 'A' + 10);
    return table;
}();

constexpr double kPow10[] = {1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11,
                             1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};

struct Failure {
    Errc code = Errc::ok;
    const uint8_t* at = nullptr;
};

inline const uint8_t* fail(Failure& failure, Errc code, const uint8_t* at) noexcept {
    failure = {code, at};
    return nullptr;
}

inline bool is_digit(uint8_t c) noexcept { return static_cast<unsigned>(c - '0') <= 9; }

// ---- strings ----------------------------------------------------------------------------------------------

// Where unescaped strings go. Unescaping never makes text longer, so a region of the size of the input is enough.
struct StringArena {
    uint8_t* top;
    uint8_t* end;
};

// Where a run of plain string text ends: at a quote, a backslash or a control character. Four bits per byte.
// Bytes beyond ASCII are plain here; whether they are UTF-8 is checked once per string.
inline uint64_t stops(uint8x16_t block) noexcept {
    const uint8x16_t special = vorrq_u8(vceqq_u8(block, vdupq_n_u8('"')), vceqq_u8(block, vdupq_n_u8('\\')));
    return nibbles(vorrq_u8(special, vcltq_u8(block, vdupq_n_u8(0x20))));
}

// The first stop from p, or `end`. `seen` collects the bits of every byte looked at: bit 7 of it tells in the
// end whether the string was all ASCII.
inline const uint8_t* find_stop(const uint8_t* p, const uint8_t* const end, uint8x16_t& seen) noexcept {
    while (end - p >= 16) {
        const uint8x16_t block = vld1q_u8(p);
        seen = vorrq_u8(seen, block);
        const uint64_t hits = stops(block);
        if (hits != 0) return p + detail::first_marked(hits);
        p += 16;
    }
    uint8_t bits = 0;
    for (; p != end && (kClass[*p] & kStop) == 0; ++p) bits |= *p;
    seen = vorrq_u8(seen, vdupq_n_u8(bits));
    return p;
}

// Copies string text from p to `out` and replaces the one-letter escapes on the way. Returns where something
// else has to be decided: at a quote, at a control character, at a backslash this loop leaves to the caller
// (\u, an unknown letter, or one in the last place of its block) or at `end`.
//
// A block is stored first and looked at second. All its stops come out of one comparison as a bit mask, so the
// next block does not wait for the escapes of this one: only `out` is carried from escape to escape. After each
// escape the rest of the block is stored again, one place further left. Stores run up to 16 bytes ahead of `out`.
inline const uint8_t* copy_text(const uint8_t* p, const uint8_t* const end, uint8_t*& out_, uint8x16_t& seen) noexcept {
    uint8_t* out = out_;
    while (end - p >= 16) {
        const uint8x16_t block = vld1q_u8(p);
        vst1q_u8(out, block);
        seen = vorrq_u8(seen, block);
        uint64_t hits = stops(block);
        unsigned from = 0;   // the bytes of the block in front of this index are written
        while (hits != 0) {
            const unsigned at = detail::first_marked(hits);
            // Only a one-letter escape that lies within the block is taken here.
            const uint8_t plain = at < 15 && p[at] == '\\' ? kUnescape[p[at + 1]] : uint8_t{0};
            if (plain == 0) {
                out_ = out + (at - from);
                return p + at;
            }
            out += at - from;
            *out++ = plain;
            from = at + 2;
            hits &= ~(uint64_t{0xFF} << (at * 4));   // the backslash and its letter, which may be a stop itself
            vst1q_u8(out, detail::rest_from(block, from));
        }
        out += 16 - from;
        p += 16;
    }
    uint8_t bits = 0;
    for (; p != end && (kClass[*p] & kStop) == 0; ++p) {
        bits |= *p;
        *out++ = *p;
    }
    seen = vorrq_u8(seen, vdupq_n_u8(bits));
    out_ = out;
    return p;
}

// Four hexadecimal digits as a number, or a value above 0xFFFF if one of them is not a digit.
inline uint32_t hex4(const uint8_t* p) noexcept {
    const uint32_t a = kHex[p[0]], b = kHex[p[1]], c = kHex[p[2]], d = kHex[p[3]];
    return (a | b | c | d) > 15 ? 0xFFFF'FFFFu : a << 12 | b << 8 | c << 4 | d;
}

// p is at the backslash of a \uXXXX escape. Writes its code point as UTF-8 and returns the position behind the
// escape, or behind both escapes of a surrogate pair. A surrogate without its partner cannot be written as
// UTF-8: it becomes U+FFFD, the replacement character (see README.md for why it is not an error).
inline const uint8_t* unicode_escape(const uint8_t* p, const uint8_t* const end, const uint8_t* const quote,
                                     uint8_t*& out, Failure& failure) noexcept {
    const size_t avail = static_cast<size_t>(end - p);
    if (avail < 6) {
        for (size_t i = 2; i < avail; ++i) {
            if (kHex[p[i]] > 15) return fail(failure, Errc::invalid_unicode_escape, p);
        }
        return fail(failure, Errc::unterminated_string, quote);
    }
    uint32_t cp = hex4(p + 2);
    if (cp > 0xFFFF) return fail(failure, Errc::invalid_unicode_escape, p);
    p += 6;
    if ((cp & 0xF800) == 0xD800) {
        uint32_t low = 0;
        if (cp < 0xDC00 && end - p >= 6 && p[0] == '\\' && p[1] == 'u') low = hex4(p + 2);
        if ((low & 0xFFFF'FC00u) == 0xDC00) {
            cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
            p += 6;
        } else {
            cp = 0xFFFD;
        }
    }
    uint8_t* o = out;
    if (cp < 0x80) {
        *o++ = static_cast<uint8_t>(cp);
    } else if (cp < 0x800) {
        o[0] = static_cast<uint8_t>(0xC0 | cp >> 6);
        o[1] = static_cast<uint8_t>(0x80 | (cp & 0x3F));
        o += 2;
    } else if (cp < 0x10000) {
        o[0] = static_cast<uint8_t>(0xE0 | cp >> 12);
        o[1] = static_cast<uint8_t>(0x80 | (cp >> 6 & 0x3F));
        o[2] = static_cast<uint8_t>(0x80 | (cp & 0x3F));
        o += 3;
    } else {
        o[0] = static_cast<uint8_t>(0xF0 | cp >> 18);
        o[1] = static_cast<uint8_t>(0x80 | (cp >> 12 & 0x3F));
        o[2] = static_cast<uint8_t>(0x80 | (cp >> 6 & 0x3F));
        o[3] = static_cast<uint8_t>(0x80 | (cp & 0x3F));
        o += 4;
    }
    out = o;
    return p;
}

// The string itself; read_string() below adds the rule for texts that are wrong in two ways.
inline const uint8_t* scan_string(const uint8_t* p, const uint8_t* const end, StringArena& arena, Value& value,
                                  Failure& failure) noexcept {
    const uint8_t* const start = p;
    uint8_t* out = nullptr;                // set once the string has to be rewritten
    uint8x16_t seen = vdupq_n_u8(0);
    p = find_stop(p, end, seen);
    for (;;) {
        if (p == end) return fail(failure, Errc::unterminated_string, start - 1);
        if (*p == '"') break;
        if (*p != '\\') return fail(failure, Errc::control_character, p);
        if (out == nullptr) {
            // The first escape: from here on the string is built in the arena. What is left of the text
            // bounds what it can still need.
            if (static_cast<size_t>(arena.end - arena.top) < static_cast<size_t>(end - start) + 16) {
                return fail(failure, Errc::out_of_memory, p);
            }
            const size_t plain = static_cast<size_t>(p - start);
            std::memcpy(arena.top, start, plain);
            out = arena.top + plain;
        }
        do {   // the escapes copy_text() does not take; \u escapes come in runs
            if (end - p < 2) return fail(failure, Errc::unterminated_string, start - 1);
            const uint8_t letter = p[1];
            const uint8_t plain = kUnescape[letter];
            if (plain != 0) {
                *out++ = plain;
                p += 2;
            } else if (letter == 'u') {
                p = unicode_escape(p, end, start - 1, out, failure);
                if (p == nullptr) return nullptr;
            } else {
                return fail(failure, Errc::invalid_escape, p);
            }
        } while (p != end && *p == '\\');
        p = copy_text(p, end, out, seen);
    }
    if (vmaxvq_u8(seen) >= 0x80) {
        // Something in or just behind the string is not ASCII: is the string UTF-8? Escapes are ASCII, so
        // the text as it was sent answers that for the unescaped string as well.
        if (const uint8_t* const bad = detail::first_invalid_utf8(start, p)) return fail(failure, Errc::invalid_utf8, bad);
    }
    if (out == nullptr) {
        value = Value::string({reinterpret_cast<const char*>(start), static_cast<size_t>(p - start)});
    } else {
        value = Value::string({reinterpret_cast<const char*>(arena.top), static_cast<size_t>(out - arena.top)});
        arena.top = out;
    }
    return p + 1;
}

// p is just behind the opening quote. Returns the position behind the closing quote and stores the string in
// `value`: a view into the text when nothing in it is escaped, otherwise a copy in the arena.
const uint8_t* read_string(const uint8_t* p, const uint8_t* const end, StringArena& arena, Value& value,
                           Failure& failure) noexcept {
    const uint8_t* const next = scan_string(p, end, arena, value, failure);
    if (next == nullptr && failure.code != Errc::invalid_utf8) {
        // The error that comes first in the text is the one to report, and UTF-8 is only checked at the end
        // of a string: look at what lies in front of the error now.
        const uint8_t* const reached = failure.code == Errc::unterminated_string ? end : failure.at;
        if (const uint8_t* const bad = detail::first_invalid_utf8(p, reached)) failure = {Errc::invalid_utf8, bad};
    }
    return next;
}

// ---- numbers ----------------------------------------------------------------------------------------------

#ifndef _MSC_VER
// For a number out of range MSVC's from_chars stores what the text rounds to (zero with the text's sign, or
// infinity); libstdc++'s stores nothing. Which of the two it would be shows in the text: a double's range ends
// below 1e-323 and above 1e308, so the number is too small exactly when its first digit that is not 0 counts
// less than one. [p, last) is a number as read_number() accepts it, and not zero.
bool below_one(const uint8_t* p, const uint8_t* const last) noexcept {
    if (*p == '-') ++p;
    int64_t power = 0;   // of ten, of the first digit that is not 0, before the exponent
    if (*p != '0') {
        const uint8_t* const whole = p;
        while (p != last && is_digit(*p)) ++p;
        power = (p - whole) - 1;
    } else if (++p != last && *p == '.') {
        const uint8_t* const fraction = ++p;
        while (p != last && *p == '0') ++p;
        power = -(p - fraction) - 1;
    }
    while (p != last && (*p | 0x20) != 'e') ++p;   // the rest of the digits
    if (p == last) return power < 0;
    const bool down = *++p == '-';
    if (*p == '-' || *p == '+') ++p;
    int64_t written = 0;
    for (; p != last; ++p) {
        // Capped far above the length of any text: more cannot change which side of one the number is on.
        if (written < 1'000'000'000'000'000) written = written * 10 + (*p - '0');
    }
    return power + (down ? -written : written) < 0;
}
#endif

// The nearest double of a number text of any length. The standard library rounds correctly; when the result is
// out of range, this compiler's from_chars stores what the text rounds to. Zero is accepted, as Python does.
// Infinity is not: no value of a parsed tree is ever infinite.
bool to_double(const uint8_t* first, const uint8_t* last, double& d) noexcept {
    d = std::numeric_limits<double>::quiet_NaN();
    const std::from_chars_result result =
        std::from_chars(reinterpret_cast<const char*>(first), reinterpret_cast<const char*>(last), d);
#ifndef _MSC_VER
    if (result.ec == std::errc::result_out_of_range && below_one(first, last)) d = *first == '-' ? -0.0 : 0.0;
#endif
    return result.ec == std::errc() || d == 0.0;
}

// p is at '-' or a digit. Returns the position behind the number.
const uint8_t* read_number(const uint8_t* p, const uint8_t* const end, Value& value, Failure& failure) noexcept {
    const uint8_t* const start = p;
    const bool negative = *p == '-';
    if (negative && ++p == end) return fail(failure, Errc::invalid_number, p);

    // All digits of the integer part and the fraction as one integer; exact while there are at most 19.
    uint64_t mantissa = 0;
    const uint8_t* const whole = p;
    if (*p == '0') {
        ++p;
        if (p != end && is_digit(*p)) return fail(failure, Errc::invalid_number, p);   // a leading zero
    } else if (is_digit(*p)) {
        do mantissa = mantissa * 10 + (*p - '0');
        while (++p != end && is_digit(*p));
    } else {
        return fail(failure, Errc::invalid_number, p);
    }
    size_t digits = static_cast<size_t>(p - whole);

    if (p == end || (*p != '.' && (*p | 0x20) != 'e')) {
        // An integer, as in Python. -0 is the integer 0.
        const uint64_t limit = negative ? uint64_t{1} << 63 : (uint64_t{1} << 63) - 1;
        if (digits < 19 || (digits == 19 && mantissa <= limit)) {
            value = Value::integer(static_cast<int64_t>(negative ? 0 - mantissa : mantissa));
            return p;
        }
        // Beyond int64: the digits are the value. Only from 309 digits can they exceed the range of a double.
        double unused;
        if (digits > 308 && !to_double(start, p, unused)) return fail(failure, Errc::number_out_of_range, start);
        value = detail::Access::big_integer(reinterpret_cast<const char*>(start), static_cast<size_t>(p - start));
        return p;
    }

    int64_t exponent = 0;   // of ten, for the mantissa
    if (*p == '.') {
        const uint8_t* const fraction = ++p;
        while (p != end && is_digit(*p)) mantissa = mantissa * 10 + (*p++ - '0');
        if (p == fraction) return fail(failure, Errc::invalid_number, p);
        digits += static_cast<size_t>(p - fraction);
        exponent = -static_cast<int64_t>(p - fraction);
    }
    if (p != end && (*p | 0x20) == 'e') {
        ++p;
        const bool down = p != end && *p == '-';
        if (p != end && (*p == '-' || *p == '+')) ++p;
        const uint8_t* const first = p;
        int64_t written = 0;
        while (p != end && is_digit(*p)) {
            if (written < 100'000'000) written = written * 10 + (*p - '0');   // more only repeats "out of range"
            ++p;
        }
        if (p == first) return fail(failure, Errc::invalid_number, p);
        exponent += down ? -written : written;
    }

    double d;
    if (digits <= 19 && mantissa <= uint64_t{1} << 53 && exponent >= -22 && exponent <= 22) {
        // Mantissa and power of ten are both exact doubles, so one multiplication or division rounds once: correctly.
        d = static_cast<double>(mantissa);
        d = exponent < 0 ? d / kPow10[-exponent] : d * kPow10[exponent];
        if (negative) d = -d;
    } else if (!to_double(start, p, d)) {
        return fail(failure, Errc::number_out_of_range, start);
    }
    value = Value::real(d);
    return p;
}

// ---- objects ----------------------------------------------------------------------------------------------

// Keys are short: comparing words in line beats a call to memcmp.
inline bool same_bytes(const char* a, const char* b, size_t n) noexcept {
    for (; n >= 8; a += 8, b += 8, n -= 8) {
        uint64_t x, y;
        std::memcpy(&x, a, 8);
        std::memcpy(&y, b, 8);
        if (x != y) return false;
    }
    if (n >= 4) {   // two overlapping words cover 4 to 7 bytes
        uint32_t x, y, tail_x, tail_y;
        std::memcpy(&x, a, 4);
        std::memcpy(&y, b, 4);
        std::memcpy(&tail_x, a + n - 4, 4);
        std::memcpy(&tail_y, b + n - 4, 4);
        return x == y && tail_x == tail_y;
    }
    for (; n != 0; ++a, ++b, --n) {
        if (*a != *b) return false;
    }
    return true;
}

// members: key and value alternate. True if two of the n keys are equal.
bool has_repeated_key(const Value* members, size_t n) noexcept {
    for (size_t i = 1; i < n; ++i) {
        const std::string_view key = members[2 * i].as_string();
        for (size_t j = 0; j < i; ++j) {
            const std::string_view other = members[2 * j].as_string();
            if (key.size() == other.size() && same_bytes(key.data(), other.data(), key.size())) return true;
        }
    }
    return false;
}

// Leaves each key once, the way a Python dict ends up: at the place of its first appearance, with the value of
// its last. Sorts an index of the members by key, so its time is bounded for any input. `order` is scratch
// for n numbers. Returns the number of members left.
size_t unique_keys(Value* members, size_t n, uint32_t* order) noexcept {
    for (size_t i = 0; i < n; ++i) order[i] = static_cast<uint32_t>(i);
    const auto key = [members](uint32_t i) { return members[2 * static_cast<size_t>(i)].as_string(); };
    std::sort(order, order + n, [&key](uint32_t x, uint32_t y) {
        const std::string_view a = key(x), b = key(y);
        if (a.size() != b.size()) return a.size() < b.size();
        const int difference = std::memcmp(a.data(), b.data(), a.size());
        return difference != 0 ? difference < 0 : x < y;
    });
    bool repeated = false;
    for (size_t i = 0; i < n;) {
        size_t j = i + 1;
        while (j < n && key(order[i]) == key(order[j])) ++j;
        if (j - i > 1) {
            // Equal keys are neighbours now, in the order of the text: the first place takes the last value,
            // the others go. A null key marks them.
            members[2 * static_cast<size_t>(order[i]) + 1] = members[2 * static_cast<size_t>(order[j - 1]) + 1];
            for (size_t k = i + 1; k < j; ++k) members[2 * static_cast<size_t>(order[k])] = Value();
            repeated = true;
        }
        i = j;
    }
    if (!repeated) return n;
    size_t kept = 0;
    for (size_t i = 0; i < n; ++i) {
        if (members[2 * i].is_null()) continue;
        members[2 * kept] = members[2 * i];
        members[2 * kept + 1] = members[2 * i + 1];
        ++kept;
    }
    return kept;
}

}  // namespace

// ---- the document -----------------------------------------------------------------------------------------

#define FP4_JSON_FAIL(code_, at_)             \
    do {                                      \
        failure = {Errc::code_, (at_)};       \
        goto failed;                          \
    } while (0)
#define FP4_JSON_SKIP_SPACE() \
    while (p != end && (kClass[*p] & kSpace) != 0) ++p

bool Document::parse(std::string_view text, const ParseOptions& options) noexcept {
    root_ = Value();
    error_ = Error();
    const size_t length = text.size();
    if (length > kMaxInput) {
        error_ = {Errc::input_too_large, 0};
        return false;
    }

    // One block for everything, sized for the worst case before the first byte is read, so that the loops below
    // never grow anything:
    //   nodes    the finished arrays of elements and members, the tree itself
    //   stack    the values of the arrays and objects that are still open
    //   scratch  an index for sorting the keys of one object
    //   strings  the strings that had escapes
    // A node needs at least two bytes of text, so length / 2 + 1 nodes are enough for every text.
    const size_t max_nodes = std::min<size_t>(options.max_nodes, length / 2 + 1);
    const size_t stack_slots = max_nodes + 1;
    const size_t scratch_slots = max_nodes / 8 + 1;
    const size_t needed = (max_nodes + stack_slots + scratch_slots) * sizeof(Value) + length + 16;
    if (needed > capacity_) {
        std::free(block_);
        block_ = std::malloc(needed);
        capacity_ = block_ != nullptr ? needed : 0;
        if (block_ == nullptr) {
            error_ = {Errc::out_of_memory, 0};
            return false;
        }
    }
    Value* const nodes = static_cast<Value*>(block_);
    Value* const nodes_end = nodes + max_nodes;
    Value* const stack = nodes_end;
    Value* const stack_end = stack + stack_slots;
    Value* const scratch_end = stack_end + scratch_slots;
    StringArena strings{reinterpret_cast<uint8_t*>(scratch_end), reinterpret_cast<uint8_t*>(scratch_end) + length + 16};

    const uint8_t* const begin = reinterpret_cast<const uint8_t*>(text.data());
    const uint8_t* const end = begin + length;
    const uint8_t* p = begin;
    // RFC 8259 lets a reader ignore a byte order mark; files saved by Windows tools start with one.
    if (length >= 3 && p[0] == 0xEF && p[1] == 0xBB && p[2] == 0xBF) p += 3;

    const uint32_t max_depth = std::min(options.max_depth, kMaxDepth);
    uint64_t frames[kMaxDepth];   // per open array or object: where its values start on the stack; bit 0: object
    uint32_t depth = 0;
    Value* sp = stack;
    Value* node_top = nodes;
    Failure failure;

value:
    FP4_JSON_SKIP_SPACE();
    if (p == end) FP4_JSON_FAIL(unexpected_end, p);
    if (sp == stack_end) FP4_JSON_FAIL(too_many_nodes, p);
    switch (*p) {
    case '"':
        p = read_string(p + 1, end, strings, *sp, failure);
        if (p == nullptr) goto failed;
        ++sp;
        break;
    case '{':
        if (depth == max_depth) FP4_JSON_FAIL(too_deep, p);
        frames[depth++] = static_cast<uint64_t>(sp - stack) << 1 | 1;
        ++p;
        FP4_JSON_SKIP_SPACE();
        if (p == end) FP4_JSON_FAIL(unexpected_end, p);
        if (*p != '}') goto key;
        ++p;
        goto close_object;
    case '[':
        if (depth == max_depth) FP4_JSON_FAIL(too_deep, p);
        frames[depth++] = static_cast<uint64_t>(sp - stack) << 1;
        ++p;
        FP4_JSON_SKIP_SPACE();
        if (p == end) FP4_JSON_FAIL(unexpected_end, p);
        if (*p != ']') goto value;
        ++p;
        goto close_array;
    case 't':
        if (end - p < 4 || std::memcmp(p, "true", 4) != 0) FP4_JSON_FAIL(invalid_literal, p);
        *sp++ = Value::boolean(true);
        p += 4;
        break;
    case 'f':
        if (end - p < 5 || std::memcmp(p, "false", 5) != 0) FP4_JSON_FAIL(invalid_literal, p);
        *sp++ = Value::boolean(false);
        p += 5;
        break;
    case 'n':
        if (end - p < 4 || std::memcmp(p, "null", 4) != 0) FP4_JSON_FAIL(invalid_literal, p);
        *sp++ = Value();
        p += 4;
        break;
    case '-':
    case '0':
    case '1':
    case '2':
    case '3':
    case '4':
    case '5':
    case '6':
    case '7':
    case '8':
    case '9':
        p = read_number(p, end, *sp, failure);
        if (p == nullptr) goto failed;
        ++sp;
        break;
    default:
        FP4_JSON_FAIL(expected_value, p);
    }

after_value:   // a finished value is on top of the stack
    if (depth == 0) goto done;
    FP4_JSON_SKIP_SPACE();
    if (p == end) FP4_JSON_FAIL(unexpected_end, p);
    if ((frames[depth - 1] & 1) != 0) {
        if (*p == ',') {
            ++p;
            FP4_JSON_SKIP_SPACE();
            if (p == end) FP4_JSON_FAIL(unexpected_end, p);
            goto key;
        }
        if (*p != '}') FP4_JSON_FAIL(expected_comma_or_brace, p);
        ++p;
        goto close_object;
    }
    if (*p == ',') {
        ++p;
        goto value;
    }
    if (*p != ']') FP4_JSON_FAIL(expected_comma_or_bracket, p);
    ++p;

close_array : {
    // The elements move from the stack to their final place, next to each other; the array takes their slot.
    Value* const first = stack + static_cast<size_t>(frames[--depth] >> 1);
    const size_t count = static_cast<size_t>(sp - first);
    if (static_cast<size_t>(nodes_end - node_top) < count) FP4_JSON_FAIL(too_many_nodes, p - 1);
    std::memcpy(static_cast<void*>(node_top), first, count * sizeof(Value));
    *first = Value::array({node_top, count});
    node_top += count;
    sp = first + 1;
    goto after_value;
}

close_object : {
    Value* const first = stack + static_cast<size_t>(frames[--depth] >> 1);
    size_t count = static_cast<size_t>(sp - first) / 2;
    if (count > 1 && (count > kPairwiseMax || has_repeated_key(first, count))) {
        if (static_cast<size_t>(scratch_end - sp) * sizeof(Value) < count * sizeof(uint32_t)) {
            FP4_JSON_FAIL(too_many_nodes, p - 1);
        }
        count = unique_keys(first, count, reinterpret_cast<uint32_t*>(sp));
    }
    if (static_cast<size_t>(nodes_end - node_top) < 2 * count) FP4_JSON_FAIL(too_many_nodes, p - 1);
    Member* const members = reinterpret_cast<Member*>(node_top);
    for (size_t i = 0; i < count; ++i) {
        ::new (static_cast<void*>(node_top + 2 * i)) Member{first[2 * i].as_string(), first[2 * i + 1]};
    }
    *first = Value::object({members, count});
    node_top += 2 * count;
    sp = first + 1;
    goto after_value;
}

key:   // p is at the first character of a member
    if (*p != '"') FP4_JSON_FAIL(expected_key, p);
    if (sp == stack_end) FP4_JSON_FAIL(too_many_nodes, p);
    p = read_string(p + 1, end, strings, *sp, failure);
    if (p == nullptr) goto failed;
    ++sp;
    FP4_JSON_SKIP_SPACE();
    if (p == end) FP4_JSON_FAIL(unexpected_end, p);
    if (*p != ':') FP4_JSON_FAIL(expected_colon, p);
    ++p;
    goto value;

done:
    FP4_JSON_SKIP_SPACE();
    if (p != end) FP4_JSON_FAIL(trailing_characters, p);
    root_ = stack[0];
    return true;

failed:
    error_ = {failure.code, static_cast<size_t>(failure.at - begin)};
    return false;
}

#undef FP4_JSON_FAIL
#undef FP4_JSON_SKIP_SPACE

}  // namespace fp4::json
