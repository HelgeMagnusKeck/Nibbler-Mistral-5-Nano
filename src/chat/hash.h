// hash.h - a fast 64-bit hash of a byte string, the key of the encoder's segment cache. Not cryptographic: the
// cache compares the stored bytes on every hit, so a collision costs a tokenization, never a wrong token.
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace fp4::chat {

inline uint64_t hash64(const void* data, size_t size) noexcept {
    constexpr uint64_t k1 = 0x9E3779B97F4A7C15ull, k2 = 0xC2B2AE3D27D4EB4Full, k3 = 0x165667B19E3779F9ull,
                       k4 = 0x85EBCA77C2B2AE63ull;
    const auto* p = static_cast<const unsigned char*>(data);
    const auto word = [](const unsigned char* q) {
        uint64_t v;
        std::memcpy(&v, q, 8);
        return v;
    };
    const auto lane = [](uint64_t h, uint64_t w) { return std::rotl(h ^ (w * k2), 31) * k1; };
    size_t n = size;
    uint64_t a = size * k1, b = k2, c = k3, d = k4;
    while (n >= 32) {   // four independent lanes keep the multipliers busy
        a = lane(a, word(p));
        b = lane(b, word(p + 8));
        c = lane(c, word(p + 16));
        d = lane(d, word(p + 24));
        p += 32;
        n -= 32;
    }
    uint64_t h = std::rotl(a, 1) + std::rotl(b, 7) + std::rotl(c, 12) + std::rotl(d, 18);
    for (; n >= 8; p += 8, n -= 8) h = std::rotl(lane(h, word(p)), 27) * k1 + k4;
    if (n != 0) {
        uint64_t w = 0;
        std::memcpy(&w, p, n);
        h = lane(h ^ n, w);
    }
    h ^= h >> 33;   // final avalanche (murmur3's fmix64 constants)
    h *= 0xFF51AFD7ED558CCDull;
    h ^= h >> 33;
    h *= 0xC4CEB9FE1A85EC53ull;
    h ^= h >> 33;
    return h;
}

}  // namespace fp4::chat
