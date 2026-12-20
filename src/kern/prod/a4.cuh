// a4.cuh - activation rows as two NVFP4 terms (the A4 rows of the kFP4x2 tiles, tile_core.cuh): the quantizer's
// device functions, shared by kern/prod's dense quantization (prod_a4_quantize) and src/nano's fused passes
// (prompt_moe4's expert rows, prompt_t4x2's squared ReLU rows). Qwen Nibbler's k4x2 quantizer (src/kern/moe "A4").
#pragma once

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

#include "src/kern/prod/tile_core.cuh"

namespace fp4::kern::a4 {

// Every step one f32 operation rounded once: for a 16-value block with largest |v| m and the unit s, k = E4M3(min(m /
// (6 s), 448)) (RN, satfinite), q = k s, code = E2M1(v / q) (RN, ties to the even code, satfinite: the hardware
// conversion), all codes 0 when q = 0; term 1 is the same on v - code q. The mma gets codes and k; the unit multiplies
// the finished sum.
// 8 values -> 8 E2M1 codes (value i in nibble i).
__device__ __forceinline__ uint32_t codes8(const float (&v)[8], float inv) {
    uint32_t w;
    asm("{ .reg .b8 b0, b1, b2, b3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n\t"
        "mov.b32 %0, {b0, b1, b2, b3}; }"
        : "=r"(w)
        : "f"(__fmul_rn(v[0], inv)), "f"(__fmul_rn(v[1], inv)), "f"(__fmul_rn(v[2], inv)), "f"(__fmul_rn(v[3], inv)),
          "f"(__fmul_rn(v[4], inv)), "f"(__fmul_rn(v[5], inv)), "f"(__fmul_rn(v[6], inv)), "f"(__fmul_rn(v[7], inv)));
    return w;
}
// One term on this lane's 8 values of a 16-value block (the other 8 in lane ^ 1, which runs it too): its 8 codes
// and the block's scale byte; v becomes v minus the term.
__device__ __forceinline__ void term(float (&v)[8], float s, uint32_t& codes, uint32_t& kb) {
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(v[i]));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    const __nv_fp8_storage_t b = __nv_cvt_float_to_fp8(fminf(__fdiv_rn(m, __fmul_rn(6.f, s)), 448.f), __NV_SATFINITE, __NV_E4M3);
    kb = b;
    const float q = __fmul_rn(__half2float(__half(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3))), s);
    if (!(q > 0.f)) {
        codes = 0;
        return;
    }
    codes = codes8(v, __frcp_rn(q));
    uint32_t d[4];
    tilecore::e2m1x8_to_f16x2(codes, d);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 c = __half22float2(*reinterpret_cast<const __half2*>(&d[i]));
        v[2 * i] = __fsub_rn(v[2 * i], __fmul_rn(c.x, q));
        v[2 * i + 1] = __fsub_rn(v[2 * i + 1], __fmul_rn(c.y, q));
    }
}
// Lanes 8 L .. 8 L + 7 hold the 64 values of one K step of one row (lane 8 L + j: values 8 j .. 8 j + 7): both terms
// into the A4 row `row` of K = kvals values, step `step` (prod.h a4_row_bytes: per step 64 code bytes, lane t's 16 at
// 16 t; after the codes 32 bytes of scales per group of 4 steps). Every lane of the warp calls it (shuffles); `write`
// false skips the stores.
__device__ __forceinline__ void put(const float (&x)[8], float s, uint8_t* row, int kvals, int step, bool write) {
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = x[i];
    uint32_t c0, c1, k0, k1;
    term(v, s, c0, k0);
    term(v, s, c1, k1);
    const int lane = threadIdx.x & 31, j = lane & 7, blk = j >> 1, tq = 2 * (blk & 1) + (j & 1);
    // values 16 blk + 8 (j & 1) ..: lane tq's b0 (blocks 0, 1) or b1 (blocks 2, 3)
    const int src = lane & ~7;
    uint32_t w0 = 0, w1 = 0;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        w0 |= __shfl_sync(0xffffffffu, k0, src + 2 * q) << (8 * q);
        w1 |= __shfl_sync(0xffffffffu, k1, src + 2 * q) << (8 * q);
    }
    if (!write) return;
    uint8_t* cp = row + step * 64 + 16 * tq + 4 * (blk >> 1);
    *reinterpret_cast<uint32_t*>(cp) = c0;
    *reinterpret_cast<uint32_t*>(cp + 8) = c1;
    if (j == 0) *reinterpret_cast<uint2*>(row + kvals + (step >> 2) * 32 + (step & 3) * 8) = make_uint2(w0, w1);
}

// The A4 row of one activation row held by a CTA of NT threads (NT % 32 == 0, all threads call it): thread t holds
// the 8-value chunks c = j NT + t (values 8 c .. 8 c + 7) for j < J, chunks c >= K / 8 unused (K % 256 == 0, so a
// warp's chunks are all used or all unused). The row's unit u = amax / 2,688 (6 x 448: the largest block gets the
// largest E4M3 scale; 1 for a zero row) goes to *unit (thread 0), the codes and scales to row. Once per CTA (its
// reduction slots are not fenced for a second row).
template <int J, int NT>
__device__ __forceinline__ void quantize_row(const float (&v)[J][8], int K, uint8_t* row, float* unit) {
    __shared__ float red[NT / 32];
    const int t = static_cast<int>(threadIdx.x), nch = K >> 3;
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < J; ++j)
        if (j * NT + t < nch)
#pragma unroll
            for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(v[j][i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((t & 31) == 0) red[t >> 5] = m;
    __syncthreads();
    m = red[0];
#pragma unroll
    for (int w = 1; w < NT / 32; ++w) m = fmaxf(m, red[w]);
    const float u = m > 0.f ? __fdiv_rn(m, 2688.f) : 1.f;
    if (t == 0) *unit = u;
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int c = j * NT + t;
        if ((c & ~31) < nch) put(v[j], u, row, K, c >> 3, true);   // warp-uniform
    }
}

}  // namespace fp4::kern::a4
