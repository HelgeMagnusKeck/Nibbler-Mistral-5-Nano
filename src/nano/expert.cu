// expert.cu - MXFP4 -> NVFP4 for the routed experts, in place, once after the load (docs/nano/08 3.3). One CTA per
// matrix: the 96 KiB of E8M0 scales go to shared memory, then the CTA rewrites the matrix's scale slot (twice as
// large) as E4M3 in fragment order, one 32-bit word per thread step, and re-rounds the codes of the rare blocks
// whose scale lies more than 2^17 below the matrix's largest.
#include "src/load/fragment.h"
#include "src/nano/dims.h"
#include "src/nano/expert.h"

namespace fp4::nano {

namespace {

constexpr int kThreads = 512;

// E4M3 byte of 2^rel for rel in [-9, 8]: normal (rel + 7) << 3, subnormal 2^(rel + 9) (m/8 x 2^-6).
__device__ __forceinline__ uint32_t e4m3_pow2(int rel) { return rel >= -6 ? static_cast<uint32_t>(rel + 7) << 3 : 1u << (rel + 9); }

__device__ __forceinline__ float e2m1(uint32_t c) {
    const float mag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    return (c & 8) ? -mag[c & 7] : mag[c & 7];
}

// The E2M1 code nearest to v (ties to the even code); zero as code 0.
__device__ __forceinline__ uint32_t e2m1_round(float v) {
    const float mag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const float a = fabsf(v);
    uint32_t best = 0;
    float bd = a;
    for (uint32_t i = 1; i < 8; ++i) {
        const float d = fabsf(a - mag[i]);
        if (d < bd || (d == bd && (i & 1) == 0)) bd = d, best = i;
    }
    return best == 0 ? 0u : (best | (v < 0.f ? 8u : 0u));
}

// Block (row, blk) of 16 codes, whose source scale is 2^rel relative to scale2 with rel < -9: re-round its codes to
// the scale 2^-9. Returns how many codes changed.
__device__ uint32_t reround(uint8_t* codes, uint32_t row, uint32_t blk, uint32_t K, int rel) {
    const float f = ldexpf(1.f, rel + 9);
    uint32_t changed = 0;
    for (uint32_t h = 0; h < 2; ++h) {
        uint32_t* p = reinterpret_cast<uint32_t*>(codes + load::frag_code_word(row, 8 * blk + 4 * h, K));
        const uint32_t w = *p;
        uint32_t o = 0;
        for (uint32_t n = 0; n < 8; ++n) {
            const uint32_t c = (w >> (4 * n)) & 15u, nc = e2m1_round(e2m1(c) * f);
            changed += nc != c;
            o |= nc << (4 * n);
        }
        *p = o;
    }
    return changed;
}

__global__ void __launch_bounds__(kThreads) convert_kernel(uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                                            float* __restrict__ scale2, unsigned long long* counters) {
    extern __shared__ __align__(16) uint8_t mx[];   // [rows][K/32] E8M0
    __shared__ int smax;
    const int m = blockIdx.x;
    const bool down = m & 1;
    const uint32_t K = down ? kExpertHidden : kLatent;
    uint8_t* cm = codes + (m >> 1) * kExpertCodes + (down ? kExpertMatCodes : 0);
    uint8_t* sm = scales + (m >> 1) * kExpertScales + (down ? kExpertMatScales : 0);
    if (threadIdx.x == 0) smax = 0;
    __syncthreads();
    int lmax = 0;
    for (uint32_t i = threadIdx.x; i < kExpertMatMx / 16; i += kThreads) {
        const uint4 v = reinterpret_cast<const uint4*>(sm)[i];
        reinterpret_cast<uint4*>(mx)[i] = v;
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
        for (uint32_t j = 0; j < 4; ++j)
            for (uint32_t b = 0; b < 4; ++b) lmax = max(lmax, static_cast<int>((w[j] >> (8 * b)) & 255u));
    }
    atomicMax(&smax, lmax);
    __syncthreads();   // every E8M0 byte is in shared memory: the slot may be overwritten
    const int top = smax;
    if (threadIdx.x == 0) scale2[m] = ldexpf(1.f, top - 127 - 8);

    // Output words of the fragment-order scales (src/load/fragment.h): word w of quad (tile, q), entry e = 2g + lo,
    // step j holds {S[g][4s+lo], S[g][4s+2+lo], S[g+8][4s+lo], S[g+8][4s+2+lo]}, s = 4q + j.
    const uint32_t kq = K / 256, mxc = K / 32;
    unsigned long long inexact = 0, changed = 0;
    for (uint32_t w = threadIdx.x; w < kExpertMatScales / 4; w += kThreads) {
        const uint32_t j = w & 3, e = (w >> 2) & 15, tq = w >> 6;
        const uint32_t tile = tq / kq, q = tq % kq, g = e >> 1, lo = e & 1, s = 4 * q + j;
        const uint32_t rows[2] = {16 * tile + g, 16 * tile + g + 8}, blks[2] = {4 * s + lo, 4 * s + 2 + lo};
        uint32_t out = 0;
        for (uint32_t b = 0; b < 4; ++b) {
            const uint32_t row = rows[b >> 1], blk = blks[b & 1];
            const int rel = static_cast<int>(mx[row * mxc + blk / 2]) - top + 8;
            uint32_t byte;
            if (rel >= -9) {
                byte = e4m3_pow2(rel);
            } else {
                byte = 1;   // 2^-9, the smallest E4M3 scale
                ++inexact;
                changed += reround(cm, row, blk, K, rel);
            }
            out |= byte << (8 * b);
        }
        reinterpret_cast<uint32_t*>(sm)[w] = out;
    }
    if (inexact) {
        atomicAdd(&counters[0], inexact);
        atomicAdd(&counters[1], changed);
    }
}

}  // namespace

cudaError_t experts_to_nvfp4(uint8_t* codes, uint8_t* scales, float* scale2, int matrices, unsigned long long* counters,
                             cudaStream_t stream) {
    const int smem = static_cast<int>(kExpertMatMx);
    cudaError_t e = cudaFuncSetAttribute(convert_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) return e;
    convert_kernel<<<matrices, kThreads, smem, stream>>>(codes, scales, scale2, counters);
    return cudaGetLastError();
}

}  // namespace fp4::nano
