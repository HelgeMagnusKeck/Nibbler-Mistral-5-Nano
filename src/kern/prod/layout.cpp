// layout.cpp - the host reference of the NVFP4 fragment order (design F1) that prod_core.cuh reads: the
// specification of the bytes the loader's permutation kernel must produce, and the layout the tests upload.
#include "src/kern/prod/prod.h"

#include <cstring>

namespace fp4::kern {

void prod_nvfp4_layout(const uint8_t* codes, const uint8_t* scales, int M, int K, uint8_t* codes_f, uint8_t* scales_f) {
    const size_t kb = static_cast<size_t>(K) / 2, ks = static_cast<size_t>(K) / 16;
    const int steps = K / 64, tiles = M / 16;
    for (int tile = 0; tile < tiles; ++tile) {
        const size_t r0 = static_cast<size_t>(tile) * 16;
        // codes: step s of the tile is 512 bytes; lane l = 4g + t holds 16 bytes {a0, a1, a2, a3}:
        // a0 = row g bytes 32s+4t..+3, a1 = row g+8 same bytes, a2 = row g bytes 32s+16+4t..+3, a3 = row g+8 same.
        for (int s = 0; s < steps; ++s)
            for (int l = 0; l < 32; ++l) {
                const int g = l >> 2, t = l & 3;
                const uint8_t* ra = codes + (r0 + g) * kb + 32 * static_cast<size_t>(s);
                const uint8_t* rb = ra + 8 * kb;
                uint8_t* o = codes_f + ((static_cast<size_t>(tile) * steps + s) * 32 + l) * 16;
                std::memcpy(o, ra + 4 * t, 4);
                std::memcpy(o + 4, rb + 4 * t, 4);
                std::memcpy(o + 8, ra + 16 + 4 * t, 4);
                std::memcpy(o + 12, rb + 16 + 4 * t, 4);
            }
        // scales: per block of 4 steps (256 values) 16 entries of 16 bytes; entry e = 2g + lo (lo = 0, 1) holds for
        // its 4 steps j the word {row g block 4s+lo, row g block 4s+lo+2, row g+8 block 4s+lo, row g+8 block 4s+lo+2}
        // with s = 4 q + j. Lane (g, t) reads entry 2g + t/2.
        for (int q = 0; q < steps / 4; ++q)
            for (int e = 0; e < 16; ++e) {
                const int g = e >> 1, lo = e & 1;
                const uint8_t* sa = scales + (r0 + g) * ks;
                const uint8_t* sb = sa + 8 * ks;
                uint8_t* o = scales_f + ((static_cast<size_t>(tile) * (steps / 4) + q) * 16 + e) * 16;
                for (int j = 0; j < 4; ++j) {
                    const int s = 4 * q + j;
                    o[4 * j] = sa[4 * s + lo];
                    o[4 * j + 1] = sa[4 * s + lo + 2];
                    o[4 * j + 2] = sb[4 * s + lo];
                    o[4 * j + 3] = sb[4 * s + lo + 2];
                }
            }
    }
}

}  // namespace fp4::kern
