// a4p.cuh - A4 rows (prod.h a4_row_bytes: two NVFP4 terms per 16-value block, one unit per row) written by the kernel
// that produces the rows: a4.cuh's term arithmetic on pairs of values, so a producer whose lanes hold pairs of a block
// can write the bytes kern/prod's pass (prod_a4_quantize) would (src/nano lever 47: the attention's output).
// Header only: kern/dsa includes it without linking kern/prod.
#pragma once

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace fp4::kern::a4p {

// The row's unit from its largest |value|: amax / 2,688, 1 for a zero row (a4.cuh quantize_row).
__device__ __forceinline__ float unit(float amax) { return amax > 0.f ? __fdiv_rn(amax, 2688.f) : 1.f; }

// One term of a block whose largest |value| (all 16, after the earlier terms) is m, at unit s: its E4M3 scale byte k
// and its step q = k s, as a4.cuh's term (k = E4M3(min(m / (6 s), 448)), RN, satfinite).
__device__ __forceinline__ float step(float m, float s, uint32_t& k) {
    const __nv_fp8_storage_t b = __nv_cvt_float_to_fp8(fminf(__fdiv_rn(m, __fmul_rn(6.f, s)), 448.f), __NV_SATFINITE, __NV_E4M3);
    k = b;
    return __fmul_rn(__half2float(__half(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3))), s);
}

// Four pairs, pair i = (x[2 i], x[2 i + 1]) of a block with step q[i] and inv[i] = __frcp_rn(q[i]): code byte i of the
// result (x[2 i] in its low nibble; 0 where q[i] is not > 0, as a4.cuh gives a block without a step), and x becomes
// what the term leaves (the same values where q[i] is not > 0). Each value's operations are a4.cuh term's: x (1 / q) to
// E2M1 (RN, satfinite), then x - code q.
__device__ __forceinline__ uint32_t codes4(float (&x)[8], const float (&q)[4], const float (&inv)[4]) {
    float y[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) y[2 * i] = __fmul_rn(x[2 * i], inv[i]), y[2 * i + 1] = __fmul_rn(x[2 * i + 1], inv[i]);
    uint32_t w;
    asm("{ .reg .b8 b0, b1, b2, b3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n\t"
        "mov.b32 %0, {b0, b1, b2, b3}; }"
        : "=r"(w)
        : "f"(y[0]), "f"(y[1]), "f"(y[2]), "f"(y[3]), "f"(y[4]), "f"(y[5]), "f"(y[6]), "f"(y[7]));
#pragma unroll
    for (int i = 0; i < 4; ++i)
        if (!(q[i] > 0.f)) w &= ~(0xffu << (8 * i));
    uint32_t d[4];
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1; cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(w));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (!(q[i] > 0.f)) continue;
        const float2 c = __half22float2(*reinterpret_cast<const __half2*>(&d[i]));
        x[2 * i] = __fsub_rn(x[2 * i], __fmul_rn(c.x, q[i]));
        x[2 * i + 1] = __fsub_rn(x[2 * i + 1], __fmul_rn(c.y, q[i]));
    }
    return w;
}

// Lanes 4 G .. 4 G + 3 (t = lane & 3) each hold byte t of four words, word i's in byte i of x: lane t gets word t
// (byte t' from lane t'). Two exchanges; every lane of the warp calls it.
__device__ __forceinline__ uint32_t transpose4(uint32_t x) {
    const int t = threadIdx.x & 3;
    const uint32_t p = __shfl_xor_sync(0xffffffffu, x, 1);
    const uint32_t z = __byte_perm(x, p, (t & 1) ? 0x3715 : 0x6240);
    const uint32_t r = __shfl_xor_sync(0xffffffffu, z, 2);
    return __byte_perm(z, r, (t & 2) ? 0x3276 : 0x5410);
}

// Lanes 4 G .. 4 G + 3 (t = lane & 3) each hold a partial maximum of four blocks, m[b]: lane t gets block t's maximum
// over the four lanes (fmaxf is exact, so any order gives the pass's value). Three exchanges; every lane calls it.
__device__ __forceinline__ float max4_scatter(const float (&m)[4]) {
    const int t = threadIdx.x & 3, t0 = t & 1;
    // lanes t, t ^ 1: keep blocks t0, t0 + 2, send the other two
    const float r0 = __shfl_xor_sync(0xffffffffu, t0 ? m[0] : m[1], 1);
    const float r1 = __shfl_xor_sync(0xffffffffu, t0 ? m[2] : m[3], 1);
    const float a0 = fmaxf(t0 ? m[1] : m[0], r0), a1 = fmaxf(t0 ? m[3] : m[2], r1);
    // lanes t, t ^ 2: keep block t (a0 for t < 2, a1 above), send the other
    const float r = __shfl_xor_sync(0xffffffffu, (t & 2) ? a0 : a1, 2);
    return fmaxf((t & 2) ? a1 : a0, r);
}

}  // namespace fp4::kern::a4p
