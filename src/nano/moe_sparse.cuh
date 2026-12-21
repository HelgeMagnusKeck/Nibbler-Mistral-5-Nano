// moe_sparse.cuh - the device pieces of moe_sparse's decode w2 (moe_sparse.h), shared by sparse_dec_kernel
// (moe_sparse.cu) and the persistent MoE block (moe_mk.cu), so both run one definition of the sum: the layout's
// constants, the E4M3 decode, a chain's h rows with their non-zero mask, and a chain's sum over the units in use; and
// the default decode kernel's pieces (sparse_dec1_kernel: a unit list, the same sums on f16 weights).
#pragma once

#include <cuda_fp16.h>

#include <cstdint>

#include "src/kern/prod/ptx.cuh"
#include "src/nano/dims.h"

namespace fp4::nano::k::sparse {

constexpr int kUnitBytes = kLatent / 2;                          // 384: one unit's codes
constexpr int kBlocks32 = kExpertHidden / 32;                    // 128
constexpr int kUnitScales = kBlocks32 * kLatent;                 // 98,304 bytes of the scale slot
constexpr int kGroups = 8;                                       // chains: 32-unit blocks b = c mod 8


// E4M3 byte (non-negative scale) -> f32, exact.
__device__ __forceinline__ float e4m3f(uint32_t s) {
    const uint32_t e = (s >> 3) & 15u, m = s & 7u;
    return e ? __uint_as_float(((e + 120u) << 23) | (m << 20)) : static_cast<float>(m) * 0.001953125f;
}
constexpr int kChainBlocks = kBlocks32 / kGroups;   // 16 blocks of 32 units per chain
constexpr int kChainUnits = kChainBlocks * 32;      // 512
constexpr int kLane = kLatent / 8;                  // 96 threads per chain: 8 outputs each, a whole unit per load
constexpr int kDecNP = 4;                           // decode: pairs per pass

// Chain c's h rows of np pairs (slots s0 ..) into sh [NP][512] (chain block i = global block c + 8 i) and the union of
// their non-zero units into mask[16]. 64 of the chain's 96 threads load 8 units of a block each.
template <int NP>
__device__ __forceinline__ void load_h(const uint16_t* h, int s0, int np, int c, int li, uint16_t (*sh)[kChainUnits], uint32_t* mask) {
    if (li >= 64) return;
    const int i = li >> 2, quarter = li & 3;   // chain block i, units 8 quarter .. + 7
    uint32_t bits = 0;
    for (int p = 0; p < np; ++p) {
        const uint4 v = *reinterpret_cast<const uint4*>(h + static_cast<size_t>(s0 + p) * kExpertHidden + 32 * (c + kGroups * i) + 8 * quarter);
        *reinterpret_cast<uint4*>(&sh[p][32 * i + 8 * quarter]) = v;
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int x = 0; x < 4; ++x) {
            bits |= ((w[x] & 0x7fffu) ? 1u : 0u) << (2 * x);
            bits |= ((w[x] & 0x7fff0000u) ? 1u : 0u) << (2 * x + 1);
        }
    }
    bits <<= 8 * quarter;
    bits |= __shfl_xor_sync(0xffffffffu, bits, 1);   // the 4 lanes of a block are neighbours in one warp
    bits |= __shfl_xor_sync(0xffffffffu, bits, 2);
    if (quarter == 0) mask[i] = bits;
}

// Chain c (global blocks c, c + 8, .., c + 120) of np pairs for this thread's 8 outputs o0 .. o0 + 7, into acc. Units in
// ascending order, 16 at a time, their code words loaded first (all in flight together). Scales: ssc [16][768] bytes
// in shared memory (decode) or ws, the expert's global unit-major scales (prompt).
template <int NP, bool kSmemScales>
__device__ __forceinline__ void chain(const uint8_t* wc, const uint8_t* ws, const uint8_t* ssc, const uint32_t* mask,
                                      const uint16_t (*sh)[kChainUnits], int c, int o0, int np, float (&acc)[NP][8]) {
    int i = 0;   // chain block
    uint32_t m = mask[0];
    int cur = -1;
    float sc[8];
    for (;;) {
        int js[16];   // chain-local units: 32 i + u (registers: every index is a constant after unrolling)
        int n = 0;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            while (!m && i + 1 < kChainBlocks) m = mask[++i];
            js[k] = m ? 32 * i + __ffs(m) - 1 : 0;
            n += m ? 1 : 0;
            m &= m - 1;
        }
        if (n == 0) break;
        uint32_t cw[16];
#pragma unroll
        for (int k = 0; k < 16; ++k)
            if (k < n) {
                const int j = 32 * (c + kGroups * (js[k] >> 5)) + (js[k] & 31);   // global unit
                cw[k] = __ldg(reinterpret_cast<const uint32_t*>(wc + static_cast<size_t>(j) * kUnitBytes + o0 / 2));
            }
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            if (k >= n) break;
            if ((js[k] >> 5) != cur) {   // a new block: its 8 scales, times 2^14 (the f16 codes below)
                cur = js[k] >> 5;
                const uint2 sw = kSmemScales ? *reinterpret_cast<const uint2*>(ssc + cur * kLatent + o0)
                                             : __ldg(reinterpret_cast<const uint2*>(ws + static_cast<size_t>(c + kGroups * cur) * kLatent + o0));
#pragma unroll
                for (int x = 0; x < 4; ++x)
                    sc[x] = e4m3f((sw.x >> (8 * x)) & 255u) * 16384.f, sc[4 + x] = e4m3f((sw.y >> (8 * x)) & 255u) * 16384.f;
            }
            // E2M1 as f16 bits: (code & 7) << 9 with the sign at bit 15 is the value times 2^-14 (exact)
            const uint32_t x = cw[k] & 0x0F0F0F0Fu, z = (cw[k] >> 4) & 0x0F0F0F0Fu;   // outputs 0,2,4,6 / 1,3,5,7
            const uint32_t v[4] = {__byte_perm(x, 0, 0x4140), __byte_perm(x, 0, 0x4342), __byte_perm(z, 0, 0x4140), __byte_perm(z, 0, 0x4342)};
            float w[8];
#pragma unroll
            for (int q2 = 0; q2 < 4; ++q2) {
                const uint32_t hb = ((v[q2] & 0x00070007u) << 9) | ((v[q2] & 0x00080008u) << 12);
                const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hb));
                const int i0 = q2 < 2 ? 4 * q2 : 4 * (q2 - 2) + 1;   // v[0]: outputs 0, 2; v[1]: 4, 6; v[2]: 1, 3; v[3]: 5, 7
                w[i0] = f.x * sc[i0];
                w[i0 + 2] = f.y * sc[i0 + 2];
            }
            if (np == 1) {   // the union is this pair's units: h is non-zero
                const float hv = __half2float(__ushort_as_half(sh[0][js[k]]));
#pragma unroll
                for (int t = 0; t < 8; ++t) acc[0][t] = __fmaf_rn(w[t], hv, acc[0][t]);
                continue;
            }
#pragma unroll
            for (int p = 0; p < NP; ++p) {
                if (p >= np) break;
                const float hv = __half2float(__ushort_as_half(sh[p][js[k]]));
                if (hv == 0.f) continue;   // adds nothing: skipping keeps the bits
#pragma unroll
                for (int t = 0; t < 8; ++t) acc[p][t] = __fmaf_rn(w[t], hv, acc[p][t]);
            }
        }
    }
}

// The units of mask[16] (chain c's blocks i, ascending) into list as global units 32 (c + 8 i) + bit (chain block
// j >> 8); returns how many. Every thread computes the count, the 3 warps write the words w = warp, warp + 3, ..
__device__ __forceinline__ int compact_global(const uint32_t* mask, uint16_t* list, int li, int c) {
    int pre[kChainBlocks + 1];
    pre[0] = 0;
#pragma unroll
    for (int i = 0; i < kChainBlocks; ++i) pre[i + 1] = pre[i] + __popc(mask[i]);
    const int lane = li & 31;
#pragma unroll
    for (int i = 0; i < kChainBlocks; ++i)
        if (i % 3 == (li >> 5)) {
            const uint32_t m = mask[i];
            if ((m >> lane) & 1u) list[pre[i] + __popc(m & ((1u << lane) - 1u))] = static_cast<uint16_t>(32 * (c + kGroups * i) + lane);
        }
    return pre[kChainBlocks];
}

// acc += f32(w) x f32(h) in one rounding: FHFMA, f16 operands straight from register halves (PTX's mixed fma).
__device__ __forceinline__ void fma_h(float& acc, uint16_t w, uint16_t h) {
    asm("fma.rn.f32.f16 %0, %1, %2, %0;" : "+f"(acc) : "h"(w), "h"(h));
}

// chain()'s sums for one pair with f16 weights: code x scale is exact in f16 (at most 6 significant bits, 2^-10 ..
// 2688) and f16 -> f32 is exact, so fma(f32(w), f32(h), acc) is chain()'s f32 fma term by term: the same bits. The f16
// weights come from the hardware conversions (cvt e2m1x2 / e4m3x2, as the prompt tiles), the fma takes f16 halves
// directly. Scales are the decode layout's E4M3 (non-negative and never 0x7f: the loader writes powers of two from
// MXFP4's E8M0, expert.cu), ssc holds this thread's 8 bytes of chain block i at i 768 + o0 and is still arriving by
// cp.async (waited for after the first code words are in flight). list: global units ascending (compact_global).
__device__ __forceinline__ void chain_h16(const uint8_t* wc, const uint8_t* ssc, const uint16_t* list, int n, const uint16_t* sh, int o0,
                                          float (&acc)[8]) {
    constexpr int kB = 16;   // code words in flight per thread (8, 16 and 32 measured alike)
    int cur = -1;
    uint32_t sc[4];   // f16x2 scales of outputs (0, 1), (2, 3), (4, 5), (6, 7)
    for (int b0 = 0; b0 < n || b0 == 0; b0 += kB) {
        uint32_t cw[kB];
#pragma unroll
        for (int k = 0; k < kB; ++k)
            if (b0 + k < n) cw[k] = __ldg(reinterpret_cast<const uint32_t*>(wc + static_cast<size_t>(list[b0 + k]) * kUnitBytes + o0 / 2));
        if (b0 == 0) asm volatile("cp.async.wait_all;" ::: "memory");   // this thread's scales
#pragma unroll
        for (int k = 0; k < kB; ++k) {
            if (b0 + k >= n) break;
            const int j = list[b0 + k];
            if ((j >> 8) != cur) {
                cur = j >> 8;
                const uint2 sw = *reinterpret_cast<const uint2*>(ssc + cur * kLatent + o0);
                sc[0] = kern::ptx::e4m3x2_to_f16x2(sw.x), sc[1] = kern::ptx::e4m3x2_to_f16x2(sw.x >> 16);
                sc[2] = kern::ptx::e4m3x2_to_f16x2(sw.y), sc[3] = kern::ptx::e4m3x2_to_f16x2(sw.y >> 16);
            }
            const uint16_t hv = sh[(j & 31) + 32 * (j >> 8)];   // chain-local unit
#pragma unroll
            for (int b = 0; b < 4; ++b) {   // byte b: outputs 2b (low nibble), 2b + 1
                const uint32_t v = kern::ptx::hmul2(kern::ptx::e2m1x2_to_f16x2(cw[k] >> (8 * b)), sc[b]);
                fma_h(acc[2 * b], static_cast<uint16_t>(v & 0xffffu), hv);
                fma_h(acc[2 * b + 1], static_cast<uint16_t>(v >> 16), hv);
            }
        }
    }
}

}  // namespace fp4::nano::k::sparse
