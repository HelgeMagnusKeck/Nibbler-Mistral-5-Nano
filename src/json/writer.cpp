// writer.cpp - the loops behind the writer: escaping string text sixteen bytes at a time and printing numbers.
// Measurements of every loop here are in README.md; the test program prints them again.
#include "src/json/writer.h"

#include "src/json/simd.h"
#include "src/json/utf8.h"

#include <array>
#include <charconv>
#include <cmath>

namespace fp4::json {
namespace {

// What a byte becomes inside a JSON string: `len` characters of `text`, or itself when len is 0. Eight bytes,
// so that writing an escape is one eight-byte store and no branch on its length.
struct Escape {
    char text[7];
    uint8_t len;
};

constexpr std::array<Escape, 256> make_escapes(bool ascii) {
    constexpr char hex[] = "0123456789abcdef";
    std::array<Escape, 256> table{};
    auto unicode = [&](unsigned c) { table[c] = {{'\\', 'u', '0', '0', hex[c >> 4], hex[c & 15], 0}, 6}; };
    auto letter = [&](unsigned c, char name) { table[c] = {{'\\', name, 0, 0, 0, 0, 0}, 2}; };
    for (unsigned c = 0; c < 0x20; ++c) unicode(c);
    if (ascii) unicode(0x7F);   // Python's ensure_ascii escapes everything outside 0x20..0x7E
    letter('\b', 'b');
    letter('\t', 't');
    letter('\n', 'n');
    letter('\f', 'f');
    letter('\r', 'r');
    letter('"', '"');
    letter('\\', '\\');
    return table;
}

constexpr std::array<Escape, 256> kEscape = make_escapes(false);
constexpr std::array<Escape, 256> kEscapeAscii = make_escapes(true);

constexpr std::array<char, 200> kDigitPairs = [] {
    std::array<char, 200> pairs{};
    for (unsigned i = 0; i < 100; ++i) {
        pairs[2 * i] = static_cast<char>('0' + i / 10);
        pairs[2 * i + 1] = static_cast<char>('0' + i % 10);
    }
    return pairs;
}();

using detail::nibbles;

inline uint8_t* put_escape(uint8_t* out, const Escape& escape) noexcept {
    std::memcpy(out, &escape, 8);
    return out + escape.len;
}

inline uint8_t* put_unicode(uint8_t* out, uint32_t unit) noexcept {
    constexpr char hex[] = "0123456789abcdef";
    out[0] = '\\';
    out[1] = 'u';
    out[2] = static_cast<uint8_t>(hex[unit >> 12]);
    out[3] = static_cast<uint8_t>(hex[unit >> 8 & 15]);
    out[4] = static_cast<uint8_t>(hex[unit >> 4 & 15]);
    out[5] = static_cast<uint8_t>(hex[unit & 15]);
    return out + 6;
}

// Bytes that cannot stand in a JSON string as they are: quote, backslash, control characters.
inline uint8x16_t needs_escape(uint8x16_t block) noexcept {
    const uint8x16_t special = vorrq_u8(vceqq_u8(block, vdupq_n_u8('"')), vceqq_u8(block, vdupq_n_u8('\\')));
    return vorrq_u8(special, vcltq_u8(block, vdupq_n_u8(0x20)));
}

// The same plus DEL and everything from 0x80: as signed bytes, b + 1 < 0x21 holds for exactly those three.
inline uint8x16_t needs_escape_ascii(uint8x16_t block) noexcept {
    const uint8x16_t special = vorrq_u8(vceqq_u8(block, vdupq_n_u8('"')), vceqq_u8(block, vdupq_n_u8('\\')));
    return vorrq_u8(special, vcltq_s8(vreinterpretq_s8_u8(vaddq_u8(block, vdupq_n_u8(1))), vdupq_n_s8(0x21)));
}

// p is at a byte from 0x80. Writes the characters beyond ASCII that start there as \uXXXX and returns the
// position behind them.
inline const uint8_t* escape_beyond_ascii(const uint8_t* p, const uint8_t* const end, uint8_t*& out_) noexcept {
    uint8_t* out = out_;
    do {
        const unsigned n = detail::utf8_sequence(p, static_cast<size_t>(end - p));
        if (n == 0) {   // not UTF-8: one replacement character per byte, and never a read past the end
            out = put_unicode(out, 0xFFFD);
            ++p;
            continue;
        }
        const uint32_t cp = detail::utf8_decode(p, n);
        p += n;
        if (cp < 0x10000) {
            out = put_unicode(out, cp);
        } else {   // a UTF-16 surrogate pair, as Python writes it
            out = put_unicode(out, 0xD800 + ((cp - 0x10000) >> 10));
            out = put_unicode(out, 0xDC00 + ((cp - 0x10000) & 0x3FF));
        }
    } while (p != end && *p >= 0x80);
    out_ = out;
    return p;
}

// Both escapers. A block is stored first and looked at second: without anything to escape it costs one load,
// one store and three comparisons. What is to escape in it comes out of those comparisons as a bit mask, so
// the next block does not wait for the escapes of this one: only `out` is carried from escape to escape. After
// each escape the rest of the block is stored again behind it. Stores run up to 16 bytes ahead of `out`.
template <bool kAscii>
inline char* escape_text(char* dst, std::string_view text) noexcept {
    const std::array<Escape, 256>& table = kAscii ? kEscapeAscii : kEscape;
    const uint8_t* p = reinterpret_cast<const uint8_t*>(text.data());
    const uint8_t* const end = p + text.size();
    uint8_t* out = reinterpret_cast<uint8_t*>(dst);
    while (p != end) {
        if (end - p >= 16) {
            const uint8x16_t block = vld1q_u8(p);
            vst1q_u8(out, block);
            uint64_t hits = nibbles(kAscii ? needs_escape_ascii(block) : needs_escape(block)) & 0x1111'1111'1111'1111u;
            unsigned from = 0;   // the bytes of the block in front of this index are written
            unsigned at = 0;
            for (; hits != 0; hits &= hits - 1) {
                at = detail::first_marked(hits);
                if (kAscii && p[at] >= 0x80) break;
                out += at - from;
                out = put_escape(out, table[p[at]]);
                from = at + 1;
                vst1q_u8(out, detail::rest_from(block, from));
            }
            if (hits == 0) {
                out += 16 - from;
                p += 16;
            } else {   // only when kAscii: a character beyond ASCII
                out += at - from;
                p = escape_beyond_ascii(p + at, end, out);
            }
            continue;
        }
        // Fewer than sixteen bytes are left.
        const uint8_t c = *p;
        if (kAscii && c >= 0x80) {
            p = escape_beyond_ascii(p, end, out);
            continue;
        }
        const Escape& e = table[c];
        if (e.len == 0) *out++ = c;
        else out = put_escape(out, e);
        ++p;
    }
    return reinterpret_cast<char*>(out);
}

}  // namespace

char* escape(char* dst, std::string_view text) noexcept { return escape_text<false>(dst, text); }

char* escape_ascii(char* dst, std::string_view text) noexcept { return escape_text<true>(dst, text); }

char* write_uint(char* dst, uint64_t value) noexcept {
    // Two digits per division, written backwards into the upper half of a scratch buffer. The fixed 20-byte copy
    // out of it is two register moves; a copy of the exact length would be a call.
    char scratch[40];
    char* const end = scratch + 20;
    char* first = end;
    while (value >= 100) {
        const uint64_t rest = value / 100;
        first -= 2;
        std::memcpy(first, &kDigitPairs[static_cast<size_t>(value - rest * 100) * 2], 2);
        value = rest;
    }
    if (value >= 10) {
        first -= 2;
        std::memcpy(first, &kDigitPairs[static_cast<size_t>(value) * 2], 2);
    } else {
        *--first = static_cast<char>('0' + value);
    }
    std::memcpy(dst, first, 20);
    return dst + (end - first);
}

char* write_int(char* dst, int64_t value) noexcept {
    if (value >= 0) return write_uint(dst, static_cast<uint64_t>(value));
    *dst = '-';
    return write_uint(dst + 1, 0 - static_cast<uint64_t>(value));
}

char* write_double(char* dst, double value) noexcept {
    if (!std::isfinite(value)) return dst;   // callers check first; nothing sensible to write
    // The standard library finds the shortest digits that read back as `value`, the same digits as Python's repr.
    // Only the layout differs: [-]d[.ddd]e[+-]XX[X] here, Python's rules below.
    char sci[32];
    const std::to_chars_result result = std::to_chars(sci, sci + sizeof sci, value, std::chars_format::scientific);
    const char* s = sci;
    if (*s == '-') {
        *dst++ = '-';
        ++s;
    }
    const char* mark = result.ptr - 4;   // the 'e' of e+XX ...
    if (*mark != 'e') --mark;            // ... or of e+XXX
    int exponent = 0;
    for (const char* d = mark + 2; d != result.ptr; ++d) exponent = exponent * 10 + (*d - '0');
    if (mark[1] == '-') exponent = -exponent;
    char digits[17];
    digits[0] = s[0];
    size_t count = 1;
    if (s[1] == '.') {
        const size_t more = static_cast<size_t>(mark - (s + 2));
        std::memcpy(digits + 1, s + 2, more);
        count += more;
    }

    const int point = exponent + 1;   // digits in front of the decimal point; Python's decpt
    if (point > 16 || point < -3) {
        *dst++ = digits[0];
        if (count > 1) {
            *dst++ = '.';
            std::memcpy(dst, digits + 1, count - 1);
            dst += count - 1;
        }
        *dst++ = 'e';
        *dst++ = exponent < 0 ? '-' : '+';
        unsigned magnitude = static_cast<unsigned>(exponent < 0 ? -exponent : exponent);
        if (magnitude >= 100) {
            *dst++ = static_cast<char>('0' + magnitude / 100);
            magnitude %= 100;
        }
        *dst++ = kDigitPairs[magnitude * 2];
        *dst++ = kDigitPairs[magnitude * 2 + 1];
    } else if (point <= 0) {
        *dst++ = '0';
        *dst++ = '.';
        for (int i = point; i < 0; ++i) *dst++ = '0';
        std::memcpy(dst, digits, count);
        dst += count;
    } else if (static_cast<size_t>(point) >= count) {
        std::memcpy(dst, digits, count);
        dst += count;
        for (size_t i = count; i < static_cast<size_t>(point); ++i) *dst++ = '0';
        *dst++ = '.';
        *dst++ = '0';
    } else {
        const size_t whole = static_cast<size_t>(point);
        std::memcpy(dst, digits, whole);
        dst += whole;
        *dst++ = '.';
        std::memcpy(dst, digits + whole, count - whole);
        dst += count - whole;
    }
    return dst;
}

Writer& Writer::number(double value) noexcept {
    if (!std::isfinite(value)) {
        end_ = cur_;
        ok_ = false;
        return *this;
    }
    char text[kNumberRoom];
    return raw({text, static_cast<size_t>(write_double(text, value) - text)});
}

Writer& Writer::string_tight(std::string_view text) noexcept {
    if (!room(1 + static_cast<size_t>(comma_))) return *this;
    if (comma_) *cur_++ = ',';
    *cur_++ = '"';
    while (!text.empty()) {
        const size_t avail = static_cast<size_t>(end_ - cur_);
        const size_t fits = avail > 16 ? (avail - 16) / 6 : 0;   // escape_bound(fits) <= avail
        if (fits >= text.size() || fits >= 64) {
            // Still room for the worst case of a piece: the fast escaper takes it.
            const size_t n = fits < text.size() ? fits : text.size();
            cur_ = escape(cur_, text.substr(0, n));
            text.remove_prefix(n);
            continue;
        }
        const uint8_t c = static_cast<uint8_t>(text.front());
        const Escape& e = kEscape[c];
        const size_t len = e.len == 0 ? 1 : e.len;
        if (!room(len)) return *this;
        if (e.len == 0) *cur_ = static_cast<char>(c);
        else std::memcpy(cur_, e.text, len);
        cur_ += len;
        text.remove_prefix(1);
    }
    if (!room(1)) return *this;
    *cur_++ = '"';
    comma_ = true;
    return *this;
}

}  // namespace fp4::json
