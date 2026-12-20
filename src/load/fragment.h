// fragment.h - the load-time layout of NVFP4 matrices for K3 (design F1, lab/mma "fragment order", lab/stream K3).
// Usable from host C++ and from CUDA. A matrix has R rows (outputs) and K columns (inputs); R % 16 == 0, K % 256 == 0.
//
// Codes (stored: u8 [R][K/2], value 2j in the low nibble of byte j). A tile is 16 rows, a step 64 columns. In
// fragment order tile `tile`, step `s` is 512 contiguous bytes, and lane l = 4g + t (g = l >> 2, t = l & 3) owns the
// 16 bytes at offset 16 l: its mma A registers {a0, a1, a2, a3} =
//   a0 = stored bytes [r0+g][32s+4t .. +3],    a1 = [r0+g+8][32s+4t .. +3],
//   a2 = stored bytes [r0+g][32s+16+4t .. +3], a3 = [r0+g+8][32s+16+4t .. +3]       (r0 = 16 tile)
//   address = ((tile * (K/64) + s) * 32 + l) * 16          (one 16-byte load per lane per mma)
//
// Scales (stored: E4M3 [R][K/16], one per 16 columns). Lane (g, t) needs, for step s, the word
//   { S[r0+g][4s+lo], S[r0+g][4s+2+lo], S[r0+g+8][4s+lo], S[r0+g+8][4s+2+lo] },  lo = t >> 1
// (a0/a1 cover columns 8t..8t+7 = block lo; a2/a3 cover 32+8t.. = block 2+lo). Four steps form a quad: entry
// (g, lo) of quad q is 16 bytes = the words of steps 4q..4q+3, so one 16-byte load serves 4 steps (lanes t = 0, 1
// load the same entry). Quad (tile, q) is 256 contiguous bytes:
//   address = ((tile * (K/256) + q) * 16 + 2 g + lo) * 16 + 4 (s & 3) + byte,  byte = 2 * (row is g+8) + (block >= 2)
// Both layouts are permutations of the stored bytes: same size, one copy (AGENTS: one copy of every weight).
// The routed experts' gate (rows 0-511) and up (rows 512-1023) are stored back to back, which is exactly the
// fragment order of the fused 1024 x 2048 gate_up matrix: one K3 product per expert for both.
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define FP4_HD __host__ __device__ __forceinline__
#else
#define FP4_HD inline
#endif

namespace fp4::load {

// Fragment-order byte offset of the 4-byte code word that starts at stored byte `cb` (cb % 4 == 0) of `row`.
FP4_HD constexpr uint64_t frag_code_word(uint32_t row, uint32_t cb, uint32_t K) {
    const uint32_t s = cb >> 5, half = (cb >> 4) & 1, t = (cb >> 2) & 3;
    const uint32_t rr = row & 15, g = rr & 7, hi = rr >> 3, tile = row >> 4;
    return ((static_cast<uint64_t>(tile) * (K >> 6) + s) * 32 + g * 4 + t) * 16 + (half * 2 + hi) * 4;
}

// Fragment-order byte offset of the scale byte of block `blk` (columns 16 blk .. 16 blk + 15) of `row`.
FP4_HD constexpr uint64_t frag_scale_byte(uint32_t row, uint32_t blk, uint32_t K) {
    const uint32_t s = blk >> 2, jj = blk & 3, lo = jj & 1, half = jj >> 1;
    const uint32_t rr = row & 15, g = rr & 7, hi = rr >> 3, tile = row >> 4;
    return ((static_cast<uint64_t>(tile) * (K >> 8) + (s >> 2)) * 16 + 2 * g + lo) * 16 + 4 * (s & 3) + 2 * hi + half;
}

}  // namespace fp4::load
