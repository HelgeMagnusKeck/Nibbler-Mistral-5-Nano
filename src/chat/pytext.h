// pytext.h - the pieces of Python's str semantics that the chat format depends on, on UTF-8 bytes: the white space of
// str.isspace() (used by strip(), lstrip(), rstrip()). The reply parser strips names, arguments, reasoning and answer
// text with it as vLLM's Mistral parser (Python) does.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace fp4::chat::py {

// Python's str.isspace() for one code point: U+0009..000D, U+001C..0020, U+0085, U+00A0, U+1680, U+2000..200A,
// U+2028, U+2029, U+202F, U+205F, U+3000.
constexpr bool is_space(char32_t c) noexcept {
    if (c < 0x80) return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20);
    return c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 ||
           c == 0x202F || c == 0x205F || c == 0x3000;
}

constexpr bool is_ascii_space(unsigned char b) noexcept { return (b >= 0x09 && b <= 0x0D) || (b >= 0x1C && b <= 0x20); }

// Bytes of the white-space character that starts at s[i], or 0. `s` must be valid UTF-8 (all text here is).
inline size_t space_at(std::string_view s, size_t i) noexcept {
    const auto* p = reinterpret_cast<const unsigned char*>(s.data());
    const size_t n = s.size();
    const unsigned char b = p[i];
    if (b < 0x80) return is_ascii_space(b) ? 1 : 0;
    if (b == 0xC2) return i + 1 < n && (p[i + 1] == 0x85 || p[i + 1] == 0xA0) ? 2 : 0;
    if (b < 0xE1 || b > 0xE3 || i + 2 >= n) return 0;
    const unsigned c1 = p[i + 1], c2 = p[i + 2];
    if (b == 0xE1) return c1 == 0x9A && c2 == 0x80 ? 3 : 0;                    // U+1680
    if (b == 0xE3) return c1 == 0x80 && c2 == 0x80 ? 3 : 0;                    // U+3000
    if (c1 == 0x80) return (c2 >= 0x80 && c2 <= 0x8A) || c2 == 0xA8 || c2 == 0xA9 || c2 == 0xAF ? 3 : 0;
    return c1 == 0x81 && c2 == 0x9F ? 3 : 0;                                    // U+205F
}

// Bytes of the white-space character that ends at s[end - 1], or 0.
inline size_t space_before(std::string_view s, size_t end) noexcept {
    if (end == 0) return 0;
    const auto* p = reinterpret_cast<const unsigned char*>(s.data());
    if (p[end - 1] < 0x80) return is_ascii_space(p[end - 1]) ? 1 : 0;
    if (end >= 2 && p[end - 2] == 0xC2) return space_at(s, end - 2);
    if (end >= 3 && p[end - 3] >= 0xE1 && p[end - 3] <= 0xE3) return space_at(s, end - 3);
    return 0;
}

// Index of the first byte at or after `i` that does not start a white-space character.
inline size_t skip_space(std::string_view s, size_t i) noexcept {
    for (size_t k; i < s.size() && (k = space_at(s, i)) != 0;) i += k;
    return i;
}

inline std::string_view lstrip(std::string_view s) noexcept { return s.substr(skip_space(s, 0)); }

inline std::string_view rstrip(std::string_view s) noexcept {
    size_t end = s.size();
    for (size_t k; (k = space_before(s, end)) != 0;) end -= k;
    return s.substr(0, end);
}

inline std::string_view strip(std::string_view s) noexcept { return rstrip(lstrip(s)); }

// Length of the longest end of `s` that is a proper, non-empty prefix of `tag`: what a streaming reader holds
// back until it knows whether the tag follows.
inline size_t partial_suffix(std::string_view s, std::string_view tag) noexcept {
    const size_t most = s.size() < tag.size() - 1 ? s.size() : tag.size() - 1;
    for (size_t k = most; k > 0; --k)
        if (s.substr(s.size() - k) == tag.substr(0, k)) return k;
    return 0;
}

}  // namespace fp4::chat::py
