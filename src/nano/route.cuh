// route.cuh - the router's choice (docs/nano/04 4.1) as device code shared by route() (kernels.cu) and the decode
// step's route_group() (moe_prompt.cu, lever 1): the ten experts of a row by sigmoid + bias, ties to the lower expert,
// in that order, and their weights. One definition, so prompt chunks and decode steps choose alike.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "src/nano/dims.h"

namespace fp4::nano::k::route {

// (key, expert) a comes before b: the larger key, ties to the lower expert (experts are distinct: a strict order).
__device__ __forceinline__ bool before(float ka, int ia, float kb, int ib) { return ka > kb || (ka == kb && ia < ib); }

// One compare-exchange of a bitonic network across lanes lane ^ j: `first` lanes keep the element that comes first.
__device__ __forceinline__ void cmpx(float& k, int& i, int j, bool first) {
    const float ok = __shfl_xor_sync(0xffffffffu, k, j);
    const int oi = __shfl_xor_sync(0xffffffffu, i, j);
    const bool other_first = before(ok, oi, k, i);
    if (other_first == first) k = ok, i = oi;
}

// Bitonic merge of a warp whose 32 elements are bitonic in `before` order: afterwards lane l holds the l-th.
__device__ __forceinline__ void merge32(float& k, int& i, int lane) {
#pragma unroll
    for (int j = 16; j > 0; j >>= 1) cmpx(k, i, j, (lane & j) == 0);
}

// Shared memory of route_row (two buffers of 16 lists of 16 for the merge tree, the sigmoids).
struct Smem {
    float lk[2][16][16];
    int li[2][16][16];
    float score[kExperts];
};

// The router's choice for one row, by a CTA of kExperts threads (thread e = expert e). The bits of the earlier
// route kernel, which took the best remaining key ten times (a CTA-wide argmax per round): here each warp sorts its 32
// (key, expert) by a bitonic network, the 16 warps' first 16 meet in a tree of bitonic merges (four levels), and the
// first ten of the result are the same ten in the same order (the order is strict). The weights: the sum of the ten
// sigmoids in that order, each sigmoid / sum x 3.16, as before. Lanes 0..9 of warp 0 write the ids and weights to
// ids_out / wts_out and the ids to ids_sh (each when not null); a reader in another warp needs a barrier first.
// zr: the row's 512 logits (the router product's output, read after the caller's PDL wait); b: bias[e] (static).
__device__ __forceinline__ void route_row(const float* __restrict__ zr, float b, Smem& sm, int32_t* ids_out, float* wts_out,
                                          int32_t* ids_sh = nullptr) {
    const int e = threadIdx.x, lane = e & 31, w = e >> 5;
    const float sc = 1.f / (1.f + expf(-zr[e]));
    sm.score[e] = sc;
    // moe.router_bias_space (profile.h): the bias on the sigmoid score (Nano) or on the logit (Flash), as route_kernel
    float key = (profile::kRouterBiasOnLogits ? zr[e] : sc) + b;
    int idx = e;
    // a warp's 32 in order: the stages k = 2 .. 32 of a bitonic sort (lane & k: the direction; k = 32: all first-up)
#pragma unroll
    for (int kk = 2; kk <= 32; kk <<= 1)
#pragma unroll
        for (int j = kk >> 1; j > 0; j >>= 1) cmpx(key, idx, j, ((lane & j) == 0) == ((lane & kk) == 0));
    if (lane < 16) sm.lk[0][w][lane] = key, sm.li[0][w][lane] = idx;
    // tree: level L merges lists 2v and 2v + 1 of buffer (L & 1) into list v of the other buffer (warp v)
    int lists = 16, buf = 0;
#pragma unroll
    for (int level = 0; level < 4; ++level) {
        __syncthreads();
        lists >>= 1;
        if (w < lists) {
            // lanes 0..15: list 2w first to last; lanes 16..31: list 2w + 1 last to first (a bitonic sequence)
            const int src = lane < 16 ? 2 * w : 2 * w + 1, pos = lane < 16 ? lane : 31 - lane;
            float k2 = sm.lk[buf][src][pos];
            int i2 = sm.li[buf][src][pos];
            merge32(k2, i2, lane);
            if (lane < 16) sm.lk[buf ^ 1][w][lane] = k2, sm.li[buf ^ 1][w][lane] = i2;
            key = k2, idx = i2;
        }
        buf ^= 1;
    }
    if (w == 0) {   // the scores were written before the tree's first barrier
        // lanes 0..9 hold the choice in order; the sum in that order, the same in every lane
        const float my = lane < kExpertsPerToken ? sm.score[idx] : 0.f;
        float sum = 0.f;
#pragma unroll
        for (int k = 0; k < kExpertsPerToken; ++k) sum += __shfl_sync(0xffffffffu, my, k);
        if (lane < kExpertsPerToken) {
            if (ids_out) ids_out[lane] = idx;
            if (wts_out) wts_out[lane] = my / sum * kRoutedScale;
            if (ids_sh) ids_sh[lane] = idx;
        }
    }
}

}  // namespace fp4::nano::k::route
