// utf8.h - internal to src/json: the one place that says which byte sequences are UTF-8. utf8_sequence() is the
// definition, one sequence at a time; first_invalid_utf8() applies the same rules to a whole string at once.
#pragma once

#include <cstddef>
#include <cstdint>

namespace fp4::json::detail {

// Length (2 to 4) of the UTF-8 sequence that starts at p with a byte >= 0x80, or 0 if there is none: a stray
// continuation byte, an overlong form, a surrogate, a code point above U+10FFFF, or fewer than the needed
// bytes within `avail`. Reads no byte beyond p + avail.
inline unsigned utf8_sequence(const uint8_t* p, size_t avail) noexcept {
    const uint8_t lead = p[0];
    if (lead < 0xC2) return 0;                         // continuation byte, or C0/C1 which only start overlong forms
    if (lead < 0xE0) return avail >= 2 && (p[1] & 0xC0) == 0x80 ? 2u : 0u;
    if (lead < 0xF0) {
        if (avail < 3 || (p[1] & 0xC0) != 0x80 || (p[2] & 0xC0) != 0x80) return 0;
        if (lead == 0xE0 && p[1] < 0xA0) return 0;     // overlong
        if (lead == 0xED && p[1] > 0x9F) return 0;     // U+D800..U+DFFF
        return 3;
    }
    if (lead < 0xF5) {
        if (avail < 4 || (p[1] & 0xC0) != 0x80 || (p[2] & 0xC0) != 0x80 || (p[3] & 0xC0) != 0x80) return 0;
        if (lead == 0xF0 && p[1] < 0x90) return 0;     // overlong
        if (lead == 0xF4 && p[1] > 0x8F) return 0;     // above U+10FFFF
        return 4;
    }
    return 0;
}

// The code point of a sequence that utf8_sequence accepted with length n.
inline uint32_t utf8_decode(const uint8_t* p, unsigned n) noexcept {
    if (n == 2) return (p[0] & 0x1Fu) << 6 | (p[1] & 0x3Fu);
    if (n == 3) return (p[0] & 0x0Fu) << 12 | (p[1] & 0x3Fu) << 6 | (p[2] & 0x3Fu);
    return (p[0] & 0x07u) << 18 | (p[1] & 0x3Fu) << 12 | (p[2] & 0x3Fu) << 6 | (p[3] & 0x3Fu);
}

// The first byte of the first sequence in [begin, end) that is not UTF-8, or nullptr if all of it is. A
// sequence that the end cuts off counts. Sixteen bytes at a time (utf8.cpp), so it is the one to use for strings.
const uint8_t* first_invalid_utf8(const uint8_t* begin, const uint8_t* end) noexcept;

}  // namespace fp4::json::detail
