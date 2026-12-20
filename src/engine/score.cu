// score.cu - the selection of score mode (design A7, kernels.h score_select): per logits row the log-sum-exp, the
// exact top 256 (radix select on the order-preserving bits of the f32 logits, ties to the lower id), the mass of the
// other ids, log p of the next token, and the reference's ids (gather) with the mass outside them.
#include "src/engine/kernels.h"
#include "src/gpu/kernels.cuh"

#include <cmath>

namespace fp4::engine {
namespace {

constexpr int kT = 1024, kWarps = kT / 32;
constexpr int kBins = 257;   // 256 digits + a sentinel bin for elements outside the current prefix
constexpr int kMaxVocab = 262144;

__device__ __forceinline__ uint32_t okey(float v) {
    const uint32_t u = __float_as_uint(v);
    return u & 0x80000000u ? ~u : u | 0x80000000u;
}

struct Smem {
    uint32_t hist[kWarps][kBins];
    uint32_t bitmap[kMaxVocab / 32];
    unsigned long long sel[kScoreK];   // key << 32 | ~id: one descending sort gives value desc, id asc
    float red_m[kWarps], red_s[kWarps];
    float red_a[kWarps], red_b[kWarps];
    uint32_t total[256];
    uint32_t prefix, need, eq_count, nsel, eq_taken;
    float lse;
};

// Block sum in a fixed order (warp butterfly, then warp 0 over the 32 warp sums in index order).
__device__ float block_sum(float v, float* red) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0;
    if (threadIdx.x < 32) {
        t = red[threadIdx.x];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if (threadIdx.x == 0) red[0] = t;
    }
    __syncthreads();
    t = red[0];
    __syncthreads();
    return t;
}

__global__ void __launch_bounds__(kT) score_kernel(ScoreArgs a) {
    gpu::pdl_trigger();
    gpu::pdl_wait();
    extern __shared__ __align__(16) uint8_t smraw[];
    Smem& sm = *reinterpret_cast<Smem*>(smraw);
    const int n = a.n_live ? min(a.ncap, *a.n_live) : a.ncap;
    const int row = blockIdx.x;
    if (row >= n) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int V = a.vocab;
    const float* z = a.logits + static_cast<size_t>(row) * a.ldl;
    const bool gather = a.has_gather && *a.has_gather && a.gather;

    for (int i = tid; i < kWarps * kBins; i += kT) (&sm.hist[0][0])[i] = 0;
    if (gather)
        for (int i = tid; i < (V + 31) / 32; i += kT) sm.bitmap[i] = 0;
    if (tid == 0) sm.prefix = 0, sm.need = kScoreK, sm.nsel = 0, sm.eq_taken = 0;
    __syncthreads();
    if (gather && tid < kScoreK) {
        const int g = a.gather[static_cast<size_t>(row) * kScoreK + tid];
        if (g >= 0 && g < V) atomicOr(&sm.bitmap[g >> 5], 1u << (g & 31));
    }

    // pass 1: online max / sum of exp, and the histogram of the top digit
    float m = -INFINITY, s = 0.f;
    const int iters = (V + kT - 1) / kT;
    for (int it = 0; it < iters; ++it) {
        const int i = it * kT + tid;
        uint32_t d = 256;
        if (i < V) {
            const float v = z[i];
            if (v > m) s = s * expf(m - v) + 1.f, m = v;
            else if (v > -INFINITY) s += expf(v - m);   // -inf (approximate head: ids outside its candidates) adds 0
            d = okey(v) >> 24;
        }
        const unsigned peers = __match_any_sync(0xffffffffu, d);
        if (lane == __ffs(peers) - 1) atomicAdd(&sm.hist[warp][d], static_cast<uint32_t>(__popc(peers)));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float m2 = __shfl_xor_sync(0xffffffffu, m, o), s2 = __shfl_xor_sync(0xffffffffu, s, o);
        const float mm = fmaxf(m, m2);
        s = (m == -INFINITY ? 0.f : s * expf(m - mm)) + (m2 == -INFINITY ? 0.f : s2 * expf(m2 - mm));
        m = mm;
    }
    if (lane == 0) sm.red_m[warp] = m, sm.red_s[warp] = s;
    __syncthreads();
    if (tid == 0) {
        float M = -INFINITY;
        for (int w = 0; w < kWarps; ++w) M = fmaxf(M, sm.red_m[w]);
        float S = 0;
        for (int w = 0; w < kWarps; ++w)
            if (sm.red_m[w] != -INFINITY) S += sm.red_s[w] * expf(sm.red_m[w] - M);
        sm.lse = M + logf(S);
    }

    // radix select, 8 bits per pass, most significant first: after pass p the digits above are fixed in `prefix`
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        if (pass > 0) {
            for (int i = tid; i < kWarps * kBins; i += kT) (&sm.hist[0][0])[i] = 0;
            __syncthreads();
            const uint32_t pre = sm.prefix;
            const int hs = shift + 8;
            for (int it = 0; it < iters; ++it) {
                const int i = it * kT + tid;
                uint32_t d = 256;
                if (i < V) {
                    const uint32_t k = okey(z[i]);
                    if ((k >> hs) == (pre >> hs)) d = (k >> shift) & 255;
                }
                const unsigned peers = __match_any_sync(0xffffffffu, d);
                if (lane == __ffs(peers) - 1) atomicAdd(&sm.hist[warp][d], static_cast<uint32_t>(__popc(peers)));
            }
        }
        __syncthreads();
        if (tid < 256) {
            uint32_t t = 0;
            for (int w = 0; w < kWarps; ++w) t += sm.hist[w][tid];
            sm.total[tid] = t;
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t need = sm.need, cum = 0;
            int d = 255;
            for (; d > 0; --d) {
                if (cum + sm.total[d] >= need) break;
                cum += sm.total[d];
            }
            sm.prefix |= static_cast<uint32_t>(d) << shift;
            sm.need = need - cum;
            sm.eq_count = sm.total[d];
        }
        __syncthreads();
    }
    const uint32_t T = sm.prefix, need_eq = sm.need;
    const bool ties = sm.eq_count != need_eq;   // more ids share the 256th value than are needed: lowest ids win
    const float lse = sm.lse;

    // collect: every id above T, the ids equal to T (all of them, or in id order below), the outside masses
    float rest = 0.f, grest = 0.f;
    for (int it = 0; it < iters; ++it) {
        const int i = it * kT + tid;
        if (i < V) {
            const float v = z[i];
            const uint32_t k = okey(v);
            const float p = expf(v - lse);
            if (k > T || (k == T && !ties)) {
                const uint32_t slot = atomicAdd(&sm.nsel, 1u);
                sm.sel[slot] = static_cast<unsigned long long>(k) << 32 | (0xFFFFFFFFu - static_cast<uint32_t>(i));
            } else if (k < T) {
                rest += p;
            }
            if (gather && !(sm.bitmap[i >> 5] >> (i & 31) & 1)) grest += p;
        }
    }
    if (ties) {   // the ids equal to T in ascending order: a block scan per tile of 1,024 ids
        __syncthreads();
        for (int it = 0; it < iters; ++it) {
            const int i = it * kT + tid;
            const bool eq = i < V && okey(z[i]) == T;
            const unsigned b = __ballot_sync(0xffffffffu, eq);
            if (lane == 0) sm.red_a[warp] = __uint_as_float(static_cast<uint32_t>(__popc(b)));
            __syncthreads();
            uint32_t before = sm.eq_taken;
            for (int w = 0; w < warp; ++w) before += __float_as_uint(sm.red_a[w]);
            before += static_cast<uint32_t>(__popc(b & ((1u << lane) - 1)));
            if (eq) {
                if (before < need_eq) {
                    const uint32_t slot = atomicAdd(&sm.nsel, 1u);
                    sm.sel[slot] = static_cast<unsigned long long>(T) << 32 | (0xFFFFFFFFu - static_cast<uint32_t>(i));
                } else {
                    rest += expf(z[i] - lse);
                }
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t t = 0;
                for (int w = 0; w < kWarps; ++w) t += __float_as_uint(sm.red_a[w]);
                sm.eq_taken += t;
            }
            __syncthreads();
        }
    }
    rest = block_sum(rest, sm.red_a);
    grest = block_sum(grest, sm.red_b);

    // bitonic sort of the 256 entries, descending
    for (int k = 2; k <= kScoreK; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (tid < kScoreK) {
                const int p = tid ^ j;
                if (p > tid) {
                    const unsigned long long x = sm.sel[tid], y = sm.sel[p];
                    const bool desc = (tid & k) == 0;
                    if (desc ? x < y : x > y) sm.sel[tid] = y, sm.sel[p] = x;
                }
            }
            __syncthreads();
        }
    const size_t o = static_cast<size_t>(row) * kScoreK;
    if (tid < kScoreK) {
        const int id = static_cast<int>(0xFFFFFFFFu - static_cast<uint32_t>(sm.sel[tid] & 0xFFFFFFFFu));
        a.top_id[o + tid] = id;
        a.top_lp[o + tid] = z[id] - lse;
        if (gather) {
            const int g = a.gather[o + tid];
            a.g_lp[o + tid] = g >= 0 && g < V ? z[g] - lse : -INFINITY;
        }
    }
    if (tid == 0) {
        a.rest[row] = rest;
        const int nx = a.next ? a.next[row] : -1;
        a.next_lp[row] = nx >= 0 && nx < V ? z[nx] - lse : __int_as_float(0x7FC00000);
        if (gather) a.g_rest[row] = grest;
    }
}

}  // namespace

cudaError_t score_select(const ScoreArgs& a, cudaStream_t s) {
    if (!a.logits || a.vocab < kScoreK || a.vocab > kMaxVocab || a.ncap < 1 || !a.top_id || !a.top_lp || !a.rest ||
        !a.next_lp)
        return cudaErrorInvalidValue;
    static bool attr = false;
    if (!attr) {
        const cudaError_t e = cudaFuncSetAttribute(score_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Smem));
        if (e != cudaSuccess) return e;
        attr = true;
    }
    return gpu::launch_pdl(score_kernel, dim3(a.ncap), dim3(kT), sizeof(Smem), s, a);
}

}  // namespace fp4::engine
