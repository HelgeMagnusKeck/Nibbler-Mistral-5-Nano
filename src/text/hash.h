// The hash of a byte string for the tokenizer's tables (token bytes -> rank, special-token text -> id). Internal.
// Short strings dominate: most lookups are 2 to 8 bytes, so those take one or two loads and one multiply.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace fp4::text::detail {

inline std::uint64_t hash_bytes(const std::uint8_t* p, std::size_t n) {
    constexpr std::uint64_t k = 0x9E3779B97F4A7C15ull;
    std::uint64_t h = (n + 1) * 0xC2B2AE3D27D4EB4Full;
    if (n >= 8) {
        // whole 8-byte words, then the last 8 bytes (overlapping the previous word); never reads outside [p, p + n)
        const std::uint8_t* last = p + n - 8;
        for (; p < last; p += 8) {
            std::uint64_t v;
            std::memcpy(&v, p, 8);
            h = (h ^ v) * k;
            h ^= h >> 31;
        }
        std::uint64_t v;
        std::memcpy(&v, last, 8);
        h = (h ^ v) * k;
    } else if (n >= 4) {
        std::uint32_t a, b;
        std::memcpy(&a, p, 4);
        std::memcpy(&b, p + n - 4, 4);
        h = (h ^ (a | static_cast<std::uint64_t>(b) << 32)) * k;
    } else if (n > 0) {
        h = (h ^ (p[0] | static_cast<std::uint64_t>(p[n >> 1]) << 8 | static_cast<std::uint64_t>(p[n - 1]) << 16)) * k;
    }
    h ^= h >> 29;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 32;
    return h;
}

}  // namespace fp4::text::detail
