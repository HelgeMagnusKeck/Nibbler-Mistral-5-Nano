// act.cuh - BF16 helpers and the clamped squared ReLU (docs/nano/04, 05) as device functions shared by the
// activation kernel (kernels.cu) and the routed experts' product epilogue (moe_decode.cu): one definition, so the
// prompt path (product, then activation) and the decode path (activation in the product) give the same bits.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace fp4::nano::act {

__device__ __forceinline__ float bf(uint16_t b) { return __uint_as_float(static_cast<uint32_t>(b) << 16); }
__device__ __forceinline__ uint16_t to_bf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ float rbf(float f) { return bf(to_bf(f)); }
__device__ __forceinline__ uint16_t to_h(float f) { return __half_as_ushort(__float2half_rn(f)); }

// bf16(relu(16 tanh(bf16(h) / 16))^2): one rounding of the input, one of the result.
__device__ __forceinline__ float sqrelu(float h) {
    const float v = rbf(h);
    const float t = fmaxf(16.f * tanhf(v / 16.f), 0.f);
    return rbf(t * t);
}

// The smallest 2^e >= v (v > 0), as kern/prod k8.cu's group quantization computes it (the int8 group scales of the
// fused quantizers in a8.cu and kernels.cu).
__device__ __forceinline__ float pow2_at_least(float v) {
    const uint32_t b = __float_as_uint(v);
    if (b >= 0x00800000u && b < 0x7f000000u) return b & 0x007fffffu ? __uint_as_float((b & 0x7f800000u) + 0x00800000u) : v;
    int ex;
    const float f = frexpf(v, &ex);
    return ldexpf(1.f, f == 0.5f ? ex - 1 : ex);
}

}  // namespace fp4::nano::act
