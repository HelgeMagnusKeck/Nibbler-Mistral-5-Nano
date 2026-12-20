// The tekken pre-split scanner: cuts valid UTF-8 text into the pieces that tekken.json's pattern finds, by hand
// instead of with a regular expression. Internal to fp4_text (the tests include it to time it on its own). The rule
// is docs/nano/10-tokenizer.md section 4 (rules A1-A8); src/text/README.md says how it is checked.
#pragma once

#include <cstddef>
#include <cstdint>

namespace fp4::text::detail {

enum Class : std::uint8_t {
    kOther = 0,    // punctuation, symbols, controls, format characters, unassigned
    kUpper = 1,    // Lu, Lt
    kLower = 2,    // Ll
    kBoth = 3,     // Lm, Lo: in the pattern's upper and lower sets (CJK, kana, Arabic, ...)
    kMark = 4,     // Mn, Mc, Me: upper, lower, prefix and punctuation sets
    kNumber = 5,   // Nd, Nl, No
    kLineEnd = 6,  // \r, \n
    kSpace = 7,    // the other White_Space characters
};

#include "src/text/unicode_tables.inc"

constexpr unsigned bit(Class c) { return 1u << c; }
// The pattern's character sets as unions of classes.
inline constexpr unsigned kUpperSet = bit(kUpper) | bit(kBoth) | bit(kMark);    // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
inline constexpr unsigned kLowerSet = bit(kLower) | bit(kBoth) | bit(kMark);    // [\p{Ll}\p{Lm}\p{Lo}\p{M}]
inline constexpr unsigned kPrefixSet = bit(kMark) | bit(kSpace) | bit(kOther);  // [^\r\n\p{L}\p{N}]
inline constexpr unsigned kPunctSet = bit(kMark) | bit(kOther);                 // [^\s\p{L}\p{N}]
inline constexpr unsigned kSpaceSet = bit(kLineEnd) | bit(kSpace);              // \s
inline constexpr unsigned kLetterSet = kUpperSet | kLowerSet;

constexpr bool in(unsigned set, Class c) { return ((set >> c) & 1u) != 0; }

struct AsciiInfo {
    Class cls[128];
};
inline constexpr AsciiInfo make_ascii_info() {
    AsciiInfo a{};
    for (int c = 0; c < 128; ++c) {
        Class k = kOther;
        if (c >= 'A' && c <= 'Z') k = kUpper;
        else if (c >= 'a' && c <= 'z') k = kLower;
        else if (c >= '0' && c <= '9') k = kNumber;
        else if (c == '\n' || c == '\r') k = kLineEnd;
        else if (c == ' ' || c == '\t' || c == 0x0B || c == 0x0C) k = kSpace;   // not U+001C..001F: no White_Space
        a.cls[c] = k;
    }
    return a;
}
inline constexpr AsciiInfo kAscii = make_ascii_info();

inline Class class_of(std::uint32_t cp) {
    return static_cast<Class>(kStage2[kStage1[cp >> 7] * 128u + (cp & 127u)]);
}

// One code point of valid UTF-8 at s (the caller guarantees validity and that the whole sequence is inside the text).
struct Char {
    std::uint32_t cp;
    std::uint32_t len;
};
inline Char decode(const std::uint8_t* s) {
    const std::uint32_t b = s[0];
    if (b < 0x80) return {b, 1};
    if (b < 0xE0) return {((b & 0x1F) << 6) | (s[1] & 0x3Fu), 2};
    if (b < 0xF0) return {((b & 0x0F) << 12) | ((s[1] & 0x3Fu) << 6) | (s[2] & 0x3Fu), 3};
    return {((b & 0x07) << 18) | ((s[1] & 0x3Fu) << 12) | ((s[2] & 0x3Fu) << 6) | (s[3] & 0x3Fu), 4};
}

// Class and length of the character at s[p] (p < n).
struct Cls {
    Class cls;
    std::uint32_t len;
};
inline Cls class_at(const std::uint8_t* s, std::size_t p) {
    if (s[p] < 0x80) return {kAscii.cls[s[p]], 1};
    const Char c = decode(s + p);
    return {class_of(c.cp), c.len};
}

// End of the maximal run of characters whose class is in `set`, starting at p.
inline std::size_t run_end(const std::uint8_t* s, std::size_t p, std::size_t n, unsigned set) {
    while (p < n) {
        const Cls c = class_at(s, p);
        if (!in(set, c.cls)) break;
        p += c.len;
    }
    return p;
}

inline constexpr std::size_t kFail = static_cast<std::size_t>(-1);

// `U* Lw+` at q with the backtracking of the regex: the upper run from q; if a lower-only letter follows, the lower
// run from there; else the run up to its last character that may also be lower (Lm, Lo, a mark). kFail if neither.
inline std::size_t word_core(const std::uint8_t* s, std::size_t q, std::size_t n) {
    std::size_t r = q, give_back = kFail;
    while (r < n) {
        const Cls c = class_at(s, r);
        if (!in(kUpperSet, c.cls)) {
            if (c.cls == kLower) return run_end(s, r + c.len, n, kLowerSet);
            break;
        }
        r += c.len;
        if (c.cls != kUpper) give_back = r;
    }
    return give_back;
}

// Bytes of the UTF-8 character that starts with lead byte b.
inline std::uint32_t char_len(std::uint8_t b) { return b < 0x80 ? 1 : b < 0xE0 ? 2 : b < 0xF0 ? 3 : 4; }

// The position `chars` characters after p (all of them inside the text).
inline std::size_t skip_chars(const std::uint8_t* s, std::size_t p, std::size_t chars) {
    for (; chars > 0; --chars) p += char_len(s[p]);
    return p;
}

// Cuts one text into pieces, left to right: next(p) is the end of the piece that starts at p. It remembers one thing
// between calls: inside a run of numbers whose rest is whole groups of three, the next group is three characters
// (counting the run again for every group would make a long run of digits quadratic).
struct Splitter {
    std::size_t digits_end = 0;

    // End of the piece that starts at p (p < n). n is the end of the text as the pattern sees it: the lookahead of
    // \s+(?!\S) succeeds there.
    std::size_t next(const std::uint8_t* s, std::size_t p, std::size_t n) {
        if (p < digits_end) return skip_chars(s, p, 3);
        const Cls c = class_at(s, p);
        const std::size_t q = p + c.len;
        const bool prefix = in(kPrefixSet, c.cls);
        // A1 [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
        if (prefix && q < n) {
            const std::size_t e = word_core(s, q, n);
            if (e != kFail) return e;
        }
        if (in(kLetterSet, c.cls)) {
            const std::size_t e = word_core(s, p, n);
            if (e != kFail) return e;
        }
        // A2 [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*: after A1 failed, a run of
        // capitals with its optional prefix
        const std::size_t a = prefix ? q : p;
        if (a < n && in(kUpperSet, class_at(s, a).cls)) return run_end(s, run_end(s, a, n, kUpperSet), n, kLowerSet);
        // A3 \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})): groups of three aligned to the run's end
        if (c.cls == kNumber) {
            std::size_t r = p, k = 0;
            while (r < n) {
                const Cls d = class_at(s, r);
                if (d.cls != kNumber) break;
                r += d.len;
                ++k;
            }
            digits_end = r;   // after the first group, the rest of the run is whole groups of three
            return skip_chars(s, p, k % 3 == 0 ? 3 : k % 3);
        }
        // A5 ' ?[^\s\p{L}\p{N}]+[\r\n/]*' (the optional space is U+0020 only)
        if (in(kPunctSet, c.cls) || (s[p] == ' ' && q < n && in(kPunctSet, class_at(s, q).cls))) {
            std::size_t e = run_end(s, q, n, kPunctSet);
            while (e < n && (s[e] == '\r' || s[e] == '\n' || s[e] == '/')) ++e;
            return e;
        }
        // White space. A6 \s*[\r\n]+ ends after the last \r or \n of the run; else A7 \s+(?!\S) leaves the run's last
        // character for the next piece unless the run ends the text; else A8 \s+ (a single character).
        std::size_t r = p, last_newline = kFail, last_start = p;
        while (r < n) {
            const Cls w = class_at(s, r);
            if (!in(kSpaceSet, w.cls)) break;
            if (w.cls == kLineEnd) last_newline = r;
            last_start = r;
            r += w.len;
        }
        if (last_newline != kFail) return last_newline + 1;
        if (r == n || last_start == p) return r;
        return last_start;
    }
};

// End of the piece that starts at p, with no memory: for tests and single lookups (a run of numbers is counted each
// time; use a Splitter to cut a whole text).
inline std::size_t piece_end(const std::uint8_t* s, std::size_t p, std::size_t n) {
    Splitter sp;
    return sp.next(s, p, n);
}

}  // namespace fp4::text::detail
