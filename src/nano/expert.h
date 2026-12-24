// expert.h - the load-time conversion of the routed experts from MXFP4 (E8M0 scale per 32) to NVFP4 (E4M3 per 16,
// one f32 scale2 per matrix; docs/nano/08 3.3), in place. Plain types: included by host C++ and CUDA.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/nano/dims.h"

namespace fp4::nano {

// counters[0] blocks re-rounded (scale below E4M3's range relative to scale2), [1] codes those changed.
// For each of `matrices` expert matrices (expert slot = m / 2, w1 for even m, w2 for odd): its E8M0 scales lie as
// shipped ([rows][K/32]) in the first half of its scale slot, its codes already in fragment order. scale2 =
// 2^(max E8M0 - 127 - 8), so the largest block scale is E4M3 256 and every block within 2^-17 of it is exact; the
// slot is rewritten as E4M3 in fragment order. Smaller blocks get the smallest E4M3 scale (2^-9) and their codes
// re-rounded to it (most become 0).
cudaError_t experts_to_nvfp4(uint8_t* codes, uint8_t* scales, float* scale2, int matrices,
                             unsigned long long* counters, cudaStream_t stream);

// Option expert_s2 (dims.h kExpertS2): the same scale2, the same clamp and the same re-rounded codes as
// experts_to_nvfp4, so every weight keeps today's value; the scales go to the 2-bit form instead (w1 fragment order,
// w2 unit-major for moe_sparse; the codes stay in fragment order: experts_w2_to_units re-lays w2's afterwards).
// For `experts` experts: E8M0 scales as shipped at mx + e 2 kExpertMatMx (w1, then w2 at + kExpertMatMx), codes at
// codes + e kExpertCodes, the 2-bit form to s2 + e kExpertS2, escape entries to esc (esc_count: one device unsigned,
// zero before). counters[0], [1] as experts_to_nvfp4; [2] w1 rows with a span over 3 (no escape form: the load fails),
// [3] escape entries past kS2EscMax (the load fails). ctab (experts_host, lever 58): device [experts], expert e's codes
// at ctab[e] instead (codes unused).
cudaError_t experts_to_s2(uint8_t* codes, const uint8_t* mx, uint8_t* s2, float* scale2, uint8_t* esc, unsigned* esc_count,
                          int experts, unsigned long long* counters, cudaStream_t stream, uint8_t* const* ctab = nullptr);

// Host decoders of the 2-bit form (tests, nano_load_check): the scale of block b (32 values) of a row as rel (2^rel
// under scale2), from one expert's w1 or w2 area (s2 + e kExpertS2 [+ kS2W1]) and the escape table, copied to the host.
inline int s2_w1_rel(const uint8_t* w1, int row, int b) {
    const int g = row & 7, hi = (row >> 3) & 1, s = b >> 1;
    const uint8_t* t = w1 + static_cast<size_t>(row >> 4) * kS2W1Tile;
    const int steps = (t[32 * (s >> 2) + 4 * g + (s & 3)] >> (4 * hi + 2 * (b & 1))) & 3;
    return t[kLatent / 8 + 2 * g + hi] - 15 + steps;
}
inline int s2_w2_rel(const uint8_t* w2, const uint8_t* esc, int row, int b) {
    const int x = (kLatent / 8) * (b & 7) + row / 8, i = b >> 3, k = row & 7;
    const uint8_t* base = w2 + 8 * x;
    if (base[0] == 0xFF) {   // escape: the E4M3 byte of 2^rel (normal (rel + 7) << 3, subnormal 2^(rel + 9))
        const size_t idx = static_cast<size_t>(base[4]) | static_cast<size_t>(base[5]) << 8 | static_cast<size_t>(base[6]) << 16 |
                           static_cast<size_t>(base[7]) << 24;
        const int v = esc[idx * kS2EscBytes + static_cast<size_t>(8 * i + k)];
        return v >= 8 ? (v >> 3) - 7 : v == 4 ? -7 : v == 2 ? -8 : -9;
    }
    const uint8_t* st = w2 + kS2W2Bases + 32 * x + 4 * (i >> 1) + 2 * (i & 1);
    const int h = st[0] | (st[1] << 8);
    return base[k] - 15 + ((h >> ((k & 1) * 8 + 2 * (k >> 1))) & 3);
}

}  // namespace fp4::nano
