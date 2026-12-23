// q8g.cuh - W8A8 group codes (k8.h prod8g) written by the kernel that produces the rows: the arithmetic of k8.cu's
// quant_g32_step for one value at a time, so a producer whose threads hold any part of a group of 32 can write the
// codes and scales the quantization pass would (the GDP core's and the attention's outputs, src/nano's lever 47 twin).
// Header only: kern/gdp and kern/dsa include it without linking kern/prod.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace fp4::kern::q8g {

// The smallest 2^e >= v (v > 0), as k8.cu.
__device__ __forceinline__ float pow2_at_least(float v) {
    const uint32_t b = __float_as_uint(v);
    if (b >= 0x00800000u && b < 0x7f000000u) return b & 0x007fffffu ? __uint_as_float((b & 0x7f800000u) + 0x00800000u) : v;
    int ex;
    const float f = frexpf(v, &ex);
    return ldexpf(1.f, f == 0.5f ? ex - 1 : ex);
}
// A group's scale from the largest |value| of its 32 bf16 values (0 for an all-zero group).
__device__ __forceinline__ float scale(float amax) { return amax > 0.f ? pow2_at_least(__fdiv_rn(amax, 127.0f)) : 0.f; }
// The code of bf16 value f in a group of scale p: f / p as f (1 / p) while p is normal (1 / p exact), else a division.
__device__ __forceinline__ uint32_t code(float f, float p) {
    const bool normal = p >= 1.17549435e-38f;
    const int k = __float2int_rn(normal ? __fmul_rn(f, __frcp_rn(p)) : p > 0.f ? __fdiv_rn(f, p) : 0.f);
    return static_cast<uint32_t>(max(-127, min(127, k))) & 0xffu;
}
// The byte of a row's code for value c (group order: within each 64-value step, value 32 i + 8 t + b at 16 t + 8 i + b).
__device__ __forceinline__ int byte(int c) {
    const int w = c & 63;
    return (c & ~63) + 16 * ((w >> 3) & 3) + 8 * (w >> 5) + (w & 7);
}

}  // namespace fp4::kern::q8g
