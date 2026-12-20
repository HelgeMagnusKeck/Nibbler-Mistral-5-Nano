// philox.cuh - Philox4x32-10 on the device (Salmon et al. 2011; the same function as src/engine/sampler.cpp's host
// philox4x32_10), for the counter-based draws of design A14: the target's draw, and with speculative sampling the
// drafter's draw, the accept test and the residual draw, each keyed by (seed, position, stream). For .cu files only.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace fp4::gpu {

__device__ __forceinline__ uint4 philox(uint4 c, uint32_t k0, uint32_t k1) {
    constexpr uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u, W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
    for (int round = 0; round < 10; ++round) {
        if (round) k0 += W0, k1 += W1;
        const uint32_t hi0 = __umulhi(M0, c.x), lo0 = M0 * c.x;
        const uint32_t hi1 = __umulhi(M1, c.z), lo1 = M1 * c.z;
        c = make_uint4(hi1 ^ c.y ^ k0, lo1, hi0 ^ c.w ^ k1, lo0);
    }
    return c;
}

// u in [0, 1) on the 2^-24 grid: (x0 >> 8) * 2^-24 of the block for counter (c0, c1, c2, 0).
__device__ __forceinline__ float philox_uniform(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t k0, uint32_t k1) {
    const uint4 x = philox(make_uint4(c0, c1, c2, 0), k0, k1);
    return __fmul_rn(static_cast<float>(x.x >> 8), 1.0f / 16777216.0f);
}

}  // namespace fp4::gpu
