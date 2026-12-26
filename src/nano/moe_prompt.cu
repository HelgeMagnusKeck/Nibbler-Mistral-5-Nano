// moe_prompt.cu - the grouped routed experts of moe_prompt.h. The grouping is one CTA (counts in shared memory, scan,
// tiles, scatter); the products are tile_core policies over (column tile, m-tile) jobs whose tiles, rows and stores
// are found through the grouping, with Qwen's expert tile shape (src/kern/moe). The K-plans are the experts' own
// (w1 1 chain, w2 8), so each value is kern::prod_rows's on that expert, and the epilogue is decode's (scale2 after
// the tree, then act.cuh's activation for w1; w2's y rounded to bf16, the value the combine reads).

#include <algorithm>

#include "src/kern/prod/a4.cuh"
#include "src/kern/prod/tile_core.cuh"
#include "src/nano/act.cuh"
#include "src/nano/dims.h"
#include "src/nano/moe_prompt.h"
#include "src/nano/pdl.cuh"
#include "src/nano/route.cuh"

namespace fp4::nano::k {

namespace {

using kern::prodcore::kNVFP4;
using kern::prodcore::tile_nvfp4;
using kern::prodcore::tile_nvfp4s2;
using kern::prodcore::TileRef;
using kern::tilecore::Job;

constexpr int kSMs = 48;
// 8 x 1 warps, each one m16 tile x 4 n8 tiles: 128 weight rows x 32 pairs per job, 4 stages, 2 CTAs per SM, 2 K steps
// per barrier (Qwen's expert tiles: at about 100 pairs per expert, wider column tiles would run mostly empty).
// C = the K-plan of the first product, C2 that of the fused kernel's w2 jobs. S2: w1's scales in expert_s2's 2-bit form.
template <int C, int C2 = C, bool S2 = false>
using GCfg = kern::tilecore::Cfg<kNVFP4, C, 8, 1, 1, 4, 4, 2, C2, 2, S2>;
constexpr int kW1Chains = 1, kW2Chains = 8;   // prod_chains of 4096 x 768 and 768 x 4096 at 10 matrices per call
constexpr int kBM = 128, kM16 = kBM / 16;
constexpr int kW1Jobs = kExpertHidden / kBM;   // m-tiles of w1 per column tile
constexpr int kW2Jobs = kLatent / kBM;         // of w2
static_assert(GCfg<1>::BN == kGroupCols && GCfg<1>::BM == kBM && kExpertHidden % kBM == 0 && kLatent % kBM == 0);

int max_tiles(int max_pairs) { return max_pairs / kGroupCols + kExperts; }
int max_tiles2(int max_pairs) { return max_pairs / kGroupCols2 + kExperts; }
size_t a256(size_t v) { return (v + 255) & ~size_t{255}; }

// ------------------------------------------------------------------------------------------------ grouping

// One CTA, thread e = place e of the order (expert e, or ord[e]: MoeW::ord): counts, the slot ranges in that order,
// each expert's column tiles, the slots and each slot's expert.
// The order of the pairs inside an expert's range depends on the atomics; it changes no value (columns are
// independent, y is stored by pair).
__global__ void __launch_bounds__(kExperts) group_kernel(const int32_t* __restrict__ ids, int npairs, ExpertTile* __restrict__ qt,
                                                         int* __restrict__ nq, int* __restrict__ qdone, int32_t* __restrict__ spair,
                                                         ExpertTile* __restrict__ qt2, int* __restrict__ nq2, int32_t* __restrict__ sexp,
                                                         const uint16_t* __restrict__ ord) {
    pdl_begin();
    __shared__ int cnt[kExperts], sc[kExperts], st[kExperts], st2[kExperts];
    const int e = threadIdx.x, x = ord ? ord[e] : e;
    cnt[e] = 0;
    __syncthreads();
    for (int p = e; p < npairs; p += kExperts) atomicAdd(&cnt[ids[p]], 1);
    __syncthreads();
    const int c = cnt[x], tiles = (c + kGroupCols - 1) / kGroupCols, tiles2 = (c + kGroupCols2 - 1) / kGroupCols2;
    sc[e] = c, st[e] = tiles, st2[e] = tiles2;
    __syncthreads();
    for (int o = 1; o < kExperts; o <<= 1) {   // inclusive scans
        const int a = e >= o ? sc[e - o] : 0, b = e >= o ? st[e - o] : 0, b2 = e >= o ? st2[e - o] : 0;
        __syncthreads();
        sc[e] += a, st[e] += b, st2[e] += b2;
        __syncthreads();
    }
    const int base = sc[e] - c, q0 = st[e] - tiles, q2 = st2[e] - tiles2;
    for (int k = 0; k < tiles; ++k) qt[q0 + k] = ExpertTile{x, k * kGroupCols, c, base}, qdone[q0 + k] = 0;
    for (int k = 0; k < tiles2; ++k) qt2[q2 + k] = ExpertTile{x, k * kGroupCols2, c, base};
    if (e == kExperts - 1) *nq = st[e], *nq2 = st2[e];
    cnt[x] = base;   // the scatter cursor (only this thread read cnt[x] since the counting barrier)
    __syncthreads();
    for (int p = e; p < npairs; p += kExperts) {
        const int id = ids[p], slot = atomicAdd(&cnt[id], 1);
        spair[slot] = p, sexp[slot] = id;
    }
}

// Decode (lever 1): the router's choice of each row and then the grouping of all rows' pairs, in one launch. A CTA per
// row runs route.cuh's route_row (the bits of route()); the last CTA to finish (a ticket: each CTA's ids are visible
// before it counts) groups the n x 10 pairs as group_kernel does, with one barrier for the three scans (warp scans,
// then the warp totals) instead of nine pairs. One row (a step without drafts) needs no ticket: its ids stay in shared
// memory. The order of the pairs inside an expert's range depends on the atomics, as in group_kernel. With x, CTA r
// also writes row r's f16 latent row (gather_f16's value), so the latent rounding needs no launch of its own.
struct GroupOut {
    ExpertTile* qt;
    int* nq;
    int* qdone;
    int32_t* spair;
    ExpertTile* qt2;
    int* nq2;
    int32_t* sexp;
    const uint16_t* ord;   // MoeW::ord
};

__global__ void __launch_bounds__(kExperts) route_group_kernel(const float* __restrict__ z, const float* __restrict__ bias,
                                                               int32_t* __restrict__ ids, float* __restrict__ wts, GroupOut g,
                                                               int* __restrict__ ticket, const float* __restrict__ x,
                                                               uint16_t* __restrict__ x16) {
    __shared__ route::Smem rs;
    __shared__ int cnt[kExperts];
    __shared__ int ws[3][kExperts / 32];
    __shared__ int32_t mine[kExpertsPerToken];
    __shared__ bool last;
    const int e = threadIdx.x, lane = e & 31, w = e >> 5, r = blockIdx.x, n = gridDim.x;
    const float b = bias[e];   // a weight: before the wait
    const int x0 = g.ord ? g.ord[e] : e;   // the expert at place e of the order
    pdl_begin();
    route::route_row(z + static_cast<size_t>(r) * kExperts, b, rs, ids + r * kExpertsPerToken, wts + r * kExpertsPerToken, mine);
    if (x)
        for (int c = e; c < kLatent; c += kExperts)
            x16[static_cast<size_t>(r) * kLatent + c] = act::to_h(act::rbf(x[static_cast<size_t>(r) * kLatent + c]));
    if (n > 1) {
        if (w == 0) __threadfence();   // warp 0 wrote this row's ids
        __syncthreads();
        if (e == 0) last = atomicAdd(ticket, 1) == n - 1;
        __syncthreads();
        if (!last) return;
        __threadfence();
        if (e == 0) *ticket = 0;   // every CTA has counted; the next launch starts after this grid ends
    }
    const int npairs = n * kExpertsPerToken;
    auto id = [&](int p) { return n > 1 ? __ldcg(ids + p) : mine[p]; };
    cnt[e] = 0;
    __syncthreads();   // also: warp 0's `mine` is written
    for (int p = e; p < npairs; p += kExperts) atomicAdd(&cnt[id(p)], 1);
    __syncthreads();
    const int c = cnt[x0], tiles = (c + kGroupCols - 1) / kGroupCols, tiles2 = (c + kGroupCols2 - 1) / kGroupCols2;
    int ic = c, it = tiles, it2 = tiles2;   // inclusive scans over the experts in order
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int a = __shfl_up_sync(0xffffffffu, ic, o), t = __shfl_up_sync(0xffffffffu, it, o), t2 = __shfl_up_sync(0xffffffffu, it2, o);
        if (lane >= o) ic += a, it += t, it2 += t2;
    }
    if (lane == 31) ws[0][w] = ic, ws[1][w] = it, ws[2][w] = it2;
    __syncthreads();
    for (int v = 0; v < w; ++v) ic += ws[0][v], it += ws[1][v], it2 += ws[2][v];
    const int base = ic - c, q0 = it - tiles, q2 = it2 - tiles2;
    for (int k = 0; k < tiles; ++k) g.qt[q0 + k] = ExpertTile{x0, k * kGroupCols, c, base}, g.qdone[q0 + k] = 0;
    for (int k = 0; k < tiles2; ++k) g.qt2[q2 + k] = ExpertTile{x0, k * kGroupCols2, c, base};
    if (e == kExperts - 1) *g.nq = it, *g.nq2 = it2;
    cnt[x0] = base;   // the scatter cursor (only this thread read cnt[x0] since the counting barrier)
    __syncthreads();
    for (int p = e; p < npairs; p += kExperts) {
        const int x = id(p), slot = atomicAdd(&cnt[x], 1);
        g.spair[slot] = p, g.sexp[slot] = x;
    }
}

// ------------------------------------------------------------------------------------------------ products

// What every policy needs: where an expert's tiles, a column's input row and its output are.
struct Base {
    const ExpertTile* qt;
    const int* nq;
    const int32_t* spair;
    const uint8_t* codes;
    const uint8_t* scales;
    const float* scale2;
    const uint16_t* x;   // w1 input: f16 latent rows [rows][768]
    uint16_t* h;         // w1 output, w2 input: f16 [slots][4096]
    uint16_t* y;         // w2 output: bf16 [pairs][768] (the combine reads bf16(y): moe_combine16)
    bool s2;             // expert_s2 (lever 61): w1's scales in the 2-bit form (the kernel's Cfg has S2); no w2 tiles
    const uint8_t* const* ctab;   // ExpertSet::ctab (experts_host)

    __device__ TileRef w1_tile(int e, int m16) const {
        const uint8_t* c = expert_codes(codes, ctab, e);
        if (s2) return tile_nvfp4s2(c, scales + static_cast<size_t>(e) * kExpertS2, kLatent, m16);
        return tile_nvfp4(c, scales + static_cast<size_t>(e) * kExpertScales, kLatent, m16);
    }
    __device__ TileRef w2_tile(int e, int m16) const {
        return tile_nvfp4(expert_codes(codes, ctab, e) + kExpertMatCodes, scales + static_cast<size_t>(e) * kExpertScales + kExpertMatScales,
                          kExpertHidden, m16);
    }
    __device__ const uint16_t* w1_row(const ExpertTile& t, int c) const {
        return c < t.nend ? x + static_cast<size_t>(spair[t.base + c] / kExpertsPerToken) * kLatent : nullptr;
    }
    __device__ const uint16_t* w2_row(const ExpertTile& t, int c) const {
        return c < t.nend ? h + static_cast<size_t>(t.base + c) * kExpertHidden : nullptr;
    }
    // Hoisted epilogue (tile_core): the tile's scale and range once per job; per column its output row (w1: the slot,
    // w2: the pair), -1 past the expert's pairs.
    struct Ep {
        float s;
        int base, nend;
        bool w2;
    };
    __device__ Ep ep(int q, bool w2) const {
        const ExpertTile t = qt[q];
        return {scale2[2 * t.e + (w2 ? 1 : 0)], t.base, t.nend, w2};
    }
    __device__ int col(const Ep& e, int c) const {
        if (c >= e.nend) return -1;
        return e.w2 ? spair[e.base + c] : e.base + c;
    }
    template <bool W2>
    __device__ void put(const Ep& e, int v, int m16, int r, float a, float b) const {
        if (v < 0) return;
        const int row = 16 * m16 + r;
        a *= e.s, b *= e.s;   // weight_scale_2 on the finished sum, as prod and the decode experts
        if constexpr (W2) {
            uint16_t* o = y + static_cast<size_t>(v) * kLatent + row;
            o[0] = act::to_bf(a);
            o[8] = act::to_bf(b);
        } else {
            uint16_t* o = h + static_cast<size_t>(v) * kExpertHidden + row;
            o[0] = act::to_h(act::sqrelu(a));
            o[8] = act::to_h(act::sqrelu(b));
        }
    }
};

// One product over every expert: jobs (column tile q, m-tile), m-tile fastest, so the CTAs in flight work on one or
// two experts and share their weights in L2.
template <bool W2>
struct GroupT : Base {
    static constexpr int kJobs = W2 ? kW2Jobs : kW1Jobs;
    int Q = 0;
    __device__ int jobs() {
        Q = *nq;
        return Q * kJobs;
    }
    __device__ Job job(int i) const {
        const int q = i / kJobs;
        return {(i - q * kJobs) * kM16, qt[q].n0, q};
    }
    __device__ int ncols(const Job& j) const { return qt[j.aux].nend - j.n0; }
    __device__ bool m16_valid(const Job&, int) const { return true; }
    __device__ TileRef tile(const Job& j, int m16) const { return W2 ? w2_tile(qt[j.aux].e, m16) : w1_tile(qt[j.aux].e, m16); }
    __device__ const uint16_t* xrow(const Job& j, int c) const { return W2 ? w2_row(qt[j.aux], c) : w1_row(qt[j.aux], c); }
    __device__ Ep epilogue(const Job& j) const { return ep(j.aux, W2); }
    __device__ int column(const Ep& e, int c) const { return col(e, c); }
    __device__ void store(const Ep& e, int v, int m16, int, int r, float a, float b) const { put<W2>(e, v, m16, r, a, b); }
};

// w1 and w2 in ONE persistent kernel (the plan of src/kern/moe's fused expert kernel). Job list, L = lag in tiles:
//   prefix  k = 0 .. L-1:          w1 of tile k (32 jobs; empty where k >= Q)
//   middle  k = L .. Q-1:          w1 of tile k (32), w2 of tile k - L (6)
//   gap     E empty jobs
//   suffix  the remaining tiles:   w2 (6 each)
// A w2 job waits until the 32 w1 jobs of its tile have published h (qdone). Round r of CTA b (of G, all resident)
// runs list position r G + (b + 7 r) mod G, so every CTA meets both kinds. A CTA loads its round-r job while it
// finishes its round r - 1 job, so it may wait there with two jobs unfinished; when every dependency lies at least
// two rounds (3 G - 1 positions) earlier, the owner of the oldest awaited job never waits for a waiting CTA, so every
// wait ends. In the middle a w2 job lies at least 32 L + 1 positions after its tile's last w1 job: L = 3 G / 32 + 2.
// The suffix has only 6 jobs per tile, so without the gap its last tiles' w2 jobs would follow their w1 jobs by as
// little as 6 (L - 1) + 1 positions: E = 3 G - 2 - 6 (L - 1) empty jobs (4 K steps each, nothing loaded) close that.
// The middle's 32 w1 jobs (12 K steps each) and 6 w2 jobs (64) are equal work, and L tiles of h (256 KiB each)
// stay in L2 until their w2 jobs read them.
struct FusedT : Base {
    int* qdone;
    int L;
    int Q = 0, J = 0, E = 0;
    static __device__ bool empty(const Job& j) { return j.aux < 0; }
    static __device__ bool second(const Job& j) { return j.aux >= 0 && (j.aux & 1); }
    __device__ int jobs() {
        Q = *nq;
        const int G = static_cast<int>(gridDim.x);
        E = max(0, 3 * G - 2 - kW2Jobs * (L - 1));
        J = kW1Jobs * L + (kW1Jobs + kW2Jobs) * max(Q - L, 0) + E + kW2Jobs * min(Q, L);
        return (J + G - 1) / G * G;
    }
    __device__ Job job(int i) const {
        const int G = static_cast<int>(gridDim.x), r = i / G;
        i = r * G + (i - r * G + 7 * r) % G;
        if (i >= J) return Job{0, 0, -1};
        auto w1 = [&](int q, int m) { return q < Q ? Job{m * kM16, qt[q].n0, 2 * q} : Job{0, 0, -1}; };
        auto w2 = [&](int q, int m) { return Job{m * kM16, qt[q].n0, 2 * q + 1}; };
        if (i < kW1Jobs * L) return w1(i / kW1Jobs, i % kW1Jobs);
        i -= kW1Jobs * L;
        constexpr int B = kW1Jobs + kW2Jobs;
        const int mid = max(Q - L, 0);
        if (i < B * mid) {
            const int b = i / B, k = i - b * B;
            return k < kW1Jobs ? w1(L + b, k) : w2(b, k - kW1Jobs);
        }
        i -= B * mid;
        if (i < E) return Job{0, 0, -1};
        i -= E;
        return w2(mid + i / kW2Jobs, i % kW2Jobs);
    }
    __device__ bool alt(const Job& j) const { return second(j); }
    // Empty jobs (padding) load nothing and skip their mma; tile_core needs at least ST (4) steps per job.
    __device__ int ksteps(const Job& j) const { return empty(j) ? 4 : (j.aux & 1) ? kExpertHidden / 64 : kLatent / 64; }
    __device__ int ncols(const Job& j) const { return empty(j) ? 0 : qt[j.aux >> 1].nend - j.n0; }
    __device__ bool m16_valid(const Job& j, int) const { return !empty(j); }
    __device__ TileRef tile(const Job& j, int m16) const {
        const int e = qt[j.aux >> 1].e;
        return (j.aux & 1) ? w2_tile(e, m16) : w1_tile(e, m16);
    }
    __device__ const uint16_t* xrow(const Job& j, int c) const {
        if (empty(j)) return nullptr;
        const ExpertTile t = qt[j.aux >> 1];
        return (j.aux & 1) ? w2_row(t, c) : w1_row(t, c);
    }
    __device__ Ep epilogue(const Job& j) const { return empty(j) ? Ep{0.f, 0, 0, false} : ep(j.aux >> 1, (j.aux & 1) != 0); }
    __device__ int column(const Ep& e, int c) const { return col(e, c); }
    __device__ void store(const Ep& e, int v, int m16, int, int r, float a, float b) const {
        if (e.w2) put<true>(e, v, m16, r, a, b);
        else put<false>(e, v, m16, r, a, b);
    }
    // One thread spins (acquire), the barrier passes the order on to the CTA's loads of h.
    __device__ void wait(const Job& j) const {
        if (!second(j)) return;
        if (threadIdx.x == 0) {
            const int* p = qdone + (j.aux >> 1);
            int v;
            for (;;) {
                asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
                if (v >= kW1Jobs) break;
                __nanosleep(200);
            }
        }
        __syncthreads();
    }
    // After the barrier behind the job's stores (tile_core): the release orders them before the count.
    __device__ void finish(const Job& j) const {
        if (!empty(j) && !(j.aux & 1)) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(qdone + (j.aux >> 1)) : "memory");
    }
};

// ------------------------------------------------------------------------------------------------ prompt_moe4

// Activations as two NVFP4 terms: kern/prod a4.cuh (Qwen's k4x2 quantiser, src/kern/moe README "A4").
// One CTA per row, thread i: values 8 i .. 8 i + 7 (3 warps of 4 steps each).
constexpr int kA4XThreads = kLatent / 8;
__global__ void __launch_bounds__(kA4XThreads) a4x_kernel(const float* __restrict__ x, uint8_t* __restrict__ xq, float* __restrict__ xu) {
    __shared__ float red[kA4XThreads / 32];
    const int r = blockIdx.x, i = threadIdx.x;
    const float4* p = reinterpret_cast<const float4*>(x + static_cast<size_t>(r) * kLatent + 8 * i);
    const float4 a = p[0], b = p[1];
    float v[8] = {act::rbf(a.x), act::rbf(a.y), act::rbf(a.z), act::rbf(a.w), act::rbf(b.x), act::rbf(b.y), act::rbf(b.z), act::rbf(b.w)};
    float m = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) m = fmaxf(m, fabsf(v[k]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((i & 31) == 0) red[i >> 5] = m;
    __syncthreads();
    m = fmaxf(red[0], fmaxf(red[1], red[2]));
    static_assert(kA4XThreads == 96);
    const float u = m > 0.f ? __fdiv_rn(m, 2688.f) : 1.f;
    if (i == 0) xu[r] = u;
    kern::a4::put(v, u, xq + static_cast<size_t>(r) * kA4X, kLatent, i >> 3, true);
}

// FusedT's job list on A4 rows: w1 reads the pairs' x rows (xq, unit xu of the row), its epilogue writes f16(sqrelu)
// of the job (128 hidden values = 2 K steps of w2 per column) into the policy's shared memory, tile_out quantizes them
// into the slots' A4 rows of h (hq, unit kA4UnitH); w2 reads hq and stores bf16(y) by pair as the A16 form.
struct FusedA4T : FusedT {
    const uint8_t* xq;
    const float* xu;
    uint8_t* hq;
    static constexpr int kXSmem = kGroupCols * kBM * 2;   // the job's h, f16 [column][128]
    __device__ const uint16_t* xrow(const Job& j, int c) const {
        if (empty(j)) return nullptr;
        const ExpertTile t = qt[j.aux >> 1];
        if (c >= t.nend) return nullptr;
        const uint8_t* p = (j.aux & 1) ? hq + static_cast<size_t>(t.base + c) * kA4H
                                       : xq + static_cast<size_t>(spair[t.base + c] / kExpertsPerToken) * kA4X;
        return reinterpret_cast<const uint16_t*>(p);
    }
    struct Ep4 {
        float s;
        int base, nend, n0, m0;
        bool w2;
        uint16_t* xs;
    };
    struct Col {
        int v;     // w2: the pair; w1: the column inside the job; -1 past the expert's pairs
        float u;   // w1: the unit of the pair's x row
    };
    __device__ Ep4 epilogue(const Job& j, uint8_t* xs) const {
        if (empty(j)) return Ep4{0.f, 0, 0, 0, 0, false, nullptr};
        const ExpertTile t = qt[j.aux >> 1];
        const bool w2 = (j.aux & 1) != 0;
        const float s2 = scale2[2 * t.e + (w2 ? 1 : 0)];
        return Ep4{w2 ? __fmul_rn(s2, kA4UnitH) : s2, t.base, t.nend, j.n0, j.m16_0, w2, reinterpret_cast<uint16_t*>(xs)};
    }
    __device__ Col column(const Ep4& e, int c) const {
        if (c >= e.nend) return Col{-1, 0.f};
        const int p = spair[e.base + c];
        return e.w2 ? Col{p, 1.f} : Col{c - e.n0, xu[p / kExpertsPerToken]};
    }
    __device__ void store(const Ep4& e, Col v, int m16, int, int r, float a, float b) const {
        if (v.v < 0) return;
        const int row = 16 * m16 + r;
        if (e.w2) {
            uint16_t* o = y + static_cast<size_t>(v.v) * kLatent + row;
            o[0] = act::to_bf(__fmul_rn(a, e.s));
            o[8] = act::to_bf(__fmul_rn(b, e.s));
        } else {
            uint16_t* o = e.xs + v.v * kBM + (row - 16 * e.m0);
            o[0] = act::to_h(act::sqrelu(__fmul_rn(__fmul_rn(a, e.s), v.u)));
            o[8] = act::to_h(act::sqrelu(__fmul_rn(__fmul_rn(b, e.s), v.u)));
        }
    }
    // w1 jobs: the staged h of the job's columns into their A4 rows, steps m0 / 4 and m0 / 4 + 1 (8 lanes per column
    // and step; all threads, the shuffles need whole warps).
    __device__ void tile_out(const Ep4& e, uint8_t*) const {
        if (e.w2 || e.nend == 0) return;
        for (int it = static_cast<int>(threadIdx.x); it < kGroupCols * 16; it += static_cast<int>(blockDim.x)) {
            const int col = it >> 4, st = (it >> 3) & 1, jj = it & 7;
            const bool live = e.n0 + col < e.nend;
            const uint4 q = *reinterpret_cast<const uint4*>(e.xs + col * kBM + st * 64 + 8 * jj);
            const uint32_t w[4] = {q.x, q.y, q.z, q.w};
            float v[8];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const __half2 h2 = *reinterpret_cast<const __half2*>(&w[k]);
                v[2 * k] = __low2float(h2), v[2 * k + 1] = __high2float(h2);
            }
            uint8_t* row = hq + static_cast<size_t>(e.base + (live ? e.n0 + col : 0)) * kA4H;
            kern::a4::put(v, kA4UnitH, row, kExpertHidden, e.m0 / 4 + st, live);
        }
    }
};

// w1 alone on A4 rows (prompt_moe4 with moe_sparse, whose w2 reads f16 h by slot over the unit-major layout): the
// jobs of GroupT<false>, the operands of FusedA4T's w1 jobs, and the value FusedA4T stages before it requantizes
// (f16 of sqrelu(sum x scale2 x unit)), stored straight into the slots' f16 rows of h.
struct GroupA4W1 : Base {
    const uint8_t* xq;
    const float* xu;
    int Q = 0;
    __device__ int jobs() {
        Q = *nq;
        return Q * kW1Jobs;
    }
    __device__ Job job(int i) const {
        const int q = i / kW1Jobs;
        return {(i - q * kW1Jobs) * kM16, qt[q].n0, q};
    }
    __device__ int ncols(const Job& j) const { return qt[j.aux].nend - j.n0; }
    __device__ bool m16_valid(const Job&, int) const { return true; }
    __device__ TileRef tile(const Job& j, int m16) const { return w1_tile(qt[j.aux].e, m16); }
    __device__ const uint16_t* xrow(const Job& j, int c) const {
        const ExpertTile t = qt[j.aux];
        if (c >= t.nend) return nullptr;
        return reinterpret_cast<const uint16_t*>(xq + static_cast<size_t>(spair[t.base + c] / kExpertsPerToken) * kA4X);
    }
    struct E1 {
        float s;
        int base, nend;
    };
    struct Col {
        int v;     // the slot; -1 past the expert's pairs
        float u;   // the unit of the pair's x row
    };
    __device__ E1 epilogue(const Job& j) const {
        const ExpertTile t = qt[j.aux];
        return E1{scale2[2 * t.e], t.base, t.nend};
    }
    __device__ Col column(const E1& e, int c) const {
        if (c >= e.nend) return Col{-1, 0.f};
        return Col{e.base + c, xu[spair[e.base + c] / kExpertsPerToken]};
    }
    __device__ void store(const E1& e, Col v, int m16, int, int r, float a, float b) const {
        if (v.v < 0) return;
        uint16_t* o = h + static_cast<size_t>(v.v) * kExpertHidden + 16 * m16 + r;
        o[0] = act::to_h(act::sqrelu(__fmul_rn(__fmul_rn(a, e.s), v.u)));
        o[8] = act::to_h(act::sqrelu(__fmul_rn(__fmul_rn(b, e.s), v.u)));
    }
};

// GroupA4W1's jobs with FusedA4T's w1 epilogue: the job's f16(sqrelu) staged in shared memory, then quantized into the
// slots' A4 rows of h (unit kA4UnitH) for moe_sparse.h's experts_w2_units_a4. The same operands, sums and quantizer as
// FusedA4T's w1 jobs, so the same bits of h.
struct GroupA4W1Q : GroupA4W1 {
    uint8_t* hq;
    static constexpr int kXSmem = kGroupCols * kBM * 2;   // the job's h, f16 [column][128]
    struct Ep4 {
        float s;
        int base, nend, n0, m0;
        uint16_t* xs;
    };
    __device__ Ep4 epilogue(const Job& j, uint8_t* xs) const {
        const ExpertTile t = qt[j.aux];
        return Ep4{scale2[2 * t.e], t.base, t.nend, j.n0, j.m16_0, reinterpret_cast<uint16_t*>(xs)};
    }
    __device__ Col column(const Ep4& e, int c) const {
        if (c >= e.nend) return Col{-1, 0.f};
        return Col{c - e.n0, xu[spair[e.base + c] / kExpertsPerToken]};
    }
    __device__ void store(const Ep4& e, Col v, int m16, int, int r, float a, float b) const {
        if (v.v < 0) return;
        uint16_t* o = e.xs + v.v * kBM + (16 * m16 + r - 16 * e.m0);
        o[0] = act::to_h(act::sqrelu(__fmul_rn(__fmul_rn(a, e.s), v.u)));
        o[8] = act::to_h(act::sqrelu(__fmul_rn(__fmul_rn(b, e.s), v.u)));
    }
    // As FusedA4T::tile_out: steps m0 / 4 and m0 / 4 + 1 of the job's columns (all threads: the shuffles need whole warps).
    __device__ void tile_out(const Ep4& e, uint8_t*) const {
        for (int it = static_cast<int>(threadIdx.x); it < kGroupCols * 16; it += static_cast<int>(blockDim.x)) {
            const int col = it >> 4, st = (it >> 3) & 1, jj = it & 7;
            const bool live = e.n0 + col < e.nend;
            const uint4 q = *reinterpret_cast<const uint4*>(e.xs + col * kBM + st * 64 + 8 * jj);
            const uint32_t w[4] = {q.x, q.y, q.z, q.w};
            float v[8];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const __half2 h2 = *reinterpret_cast<const __half2*>(&w[k]);
                v[2 * k] = __low2float(h2), v[2 * k + 1] = __high2float(h2);
            }
            uint8_t* row = hq + static_cast<size_t>(e.base + (live ? e.n0 + col : 0)) * kA4H;
            kern::a4::put(v, kA4UnitH, row, kExpertHidden, e.m0 / 4 + st, live);
        }
    }
};

// GroupA4W1Q on wide tiles (GroupA4W1Q: 10.9-11.5 ms per layer of an 8,192-row chunk, DRAM floor ~5; README: A4 w1 wide):
// G's BM weight rows x BN columns per job over the grouping's BN-column tile list (qt2). The same operands and per-output
// mma sequence (an output's sum depends only on its own row and column: lab/mma), the same staged f16(sqrelu) and
// quantizer, so the same bits of hq.
template <class G>
struct GroupA4W1W : Base {
    using Cfg = G;
    static constexpr int BM = G::BM, BN = G::BN, kJ = kExpertHidden / BM, kMt = BM / 16, kSt = BM / 64, kItems = BN * kSt * 8;
    static_assert(kExpertHidden % BM == 0 && BM % 64 == 0 && BN == kGroupCols2 && kItems % G::NT == 0);
    const ExpertTile* qt2;
    const int* nq2;
    const uint8_t* xq;
    const float* xu;
    uint8_t* hq;
    int Q = 0;
    // the job's h, f16 [column][XR]: 8 values of padding per column, so the stores of lanes t (columns 2 t, 2 t + 1)
    // fall into different banks
    static constexpr int XR = BM + 8;
    static constexpr int kXSmem = BN * XR * 2;
    __device__ int jobs() {
        Q = *nq2;
        return Q * kJ;
    }
    __device__ Job job(int i) const {   // the m-tiles of a column tile next to each other: its x rows stay in L2
        const int q = i / kJ;
        return {(i - q * kJ) * kMt, qt2[q].n0, q};
    }
    __device__ int ncols(const Job& j) const { return qt2[j.aux].nend - j.n0; }
    __device__ bool m16_valid(const Job&, int) const { return true; }
    __device__ TileRef tile(const Job& j, int m16) const { return w1_tile(qt2[j.aux].e, m16); }
    __device__ const uint16_t* xrow(const Job& j, int c) const {
        const ExpertTile t = qt2[j.aux];
        if (c >= t.nend) return nullptr;
        return reinterpret_cast<const uint16_t*>(xq + static_cast<size_t>(spair[t.base + c] / kExpertsPerToken) * kA4X);
    }
    struct Ep4 {
        float s;
        int base, nend, n0, m0;
        uint16_t* xs;
    };
    struct Col {
        int v;     // the column inside the job; -1 past the expert's pairs
        float u;   // the unit of the pair's x row
    };
    __device__ Ep4 epilogue(const Job& j, uint8_t* xs) const {
        const ExpertTile t = qt2[j.aux];
        return Ep4{scale2[2 * t.e], t.base, t.nend, j.n0, j.m16_0, reinterpret_cast<uint16_t*>(xs)};
    }
    __device__ Col column(const Ep4& e, int c) const {
        if (c >= e.nend) return Col{-1, 0.f};
        return Col{c - e.n0, xu[spair[e.base + c] / kExpertsPerToken]};
    }
    __device__ void store(const Ep4& e, Col v, int m16, int, int r, float a, float b) const {
        if (v.v < 0) return;
        uint16_t* o = e.xs + v.v * XR + (16 * m16 + r - 16 * e.m0);
        const uint32_t h = act::sqrelu_h2(__fmul_rn(__fmul_rn(a, e.s), v.u), __fmul_rn(__fmul_rn(b, e.s), v.u));
        o[0] = static_cast<uint16_t>(h), o[8] = static_cast<uint16_t>(h >> 16);
    }
    // Steps m0 / 4 .. m0 / 4 + kSt - 1 of the job's columns, 8 lanes per column and step (whole warps: the quantizer's
    // shuffles). Columns past the expert's pairs are skipped by whole warps (half the wide tiles are partly empty).
    __device__ int out_items(const Ep4& e) const { return (min(e.nend - e.n0, BN) * kSt * 8 + 31) & ~31; }
    __device__ void out_item(const Ep4& e, int it) const {
        const int live_cols = min(e.nend - e.n0, BN);
        const int col = it / (kSt * 8), st = (it >> 3) % kSt, jj = it & 7;
        const bool live = col < live_cols;
        const uint4 q = *reinterpret_cast<const uint4*>(e.xs + col * XR + st * 64 + 8 * jj);
        const uint32_t w[4] = {q.x, q.y, q.z, q.w};
        float v[8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const __half2 h2 = *reinterpret_cast<const __half2*>(&w[k]);
            v[2 * k] = __low2float(h2), v[2 * k + 1] = __high2float(h2);
        }
        uint8_t* row = hq + static_cast<size_t>(e.base + (live ? e.n0 + col : 0)) * kA4H;
        kern::a4::put(v, kA4UnitH, row, kExpertHidden, e.m0 / 4 + st, live);
    }
    __device__ void tile_out(const Ep4& e, uint8_t*) const {
        const int it1 = out_items(e);
        for (int it = static_cast<int>(threadIdx.x); it < it1; it += G::NT) out_item(e, it);
    }
};

// GroupA4W1W with its requantization deferred (tile_core kOutPieces): item round k of tile_out runs in the next job's
// phase k, before its compute, so the quantizer's ~900 instructions per thread and job overlap that job's loads and mma
// instead of leaving the tensor cores idle (lever 23: 2.5-3.5 % of the w1 call by nano_w1_a4). The same items, so the
// same bits of hq.
template <class G>
struct GroupA4W1WD : GroupA4W1W<G> {
    using Base4 = GroupA4W1W<G>;
    static constexpr int kOutPieces = Base4::kItems / G::NT;
    static_assert(Base4::kItems % G::NT == 0 && kLatent / 64 / G::kU - 1 >= kOutPieces, "every piece before the job's last phase");
    __device__ void tile_out_piece(const typename Base4::Ep4& e, uint8_t*, int k) const {
        const int it = static_cast<int>(threadIdx.x) + k * G::NT;
        if (it < this->out_items(e)) this->out_item(e, it);   // warp-uniform (out_items is a multiple of 32)
    }
};

// CTAs per SM of kernel<G, P> after the shared-memory opt-in (once per instance).
template <class G, class P>
cudaError_t per_sm(int& per) {
    static int cached = 0;
    if (!cached) {
        int v = 0;
        if (const cudaError_t e = kern::tilecore::resident_per_sm<G, P>(v); e != cudaSuccess) return e;
        if (v < 1) return cudaErrorInvalidConfiguration;
        cached = v;
    }
    per = cached;
    return cudaSuccess;
}

Base base(const ExpertSet& e, const MoeGroup& g, const uint16_t* x, uint16_t* a16, uint16_t* y) {
    return Base{g.qt, g.nq, g.spair, e.codes, e.scales, e.scale2, x, a16, y, e.s2, e.ctab};
}

// Policy P on Cfg G: as many CTAs as fit (at most G::kMinB per SM).
template <class G, class P>
cudaError_t run_tiles(const P& p, int K, cudaStream_t s) {
    int per = 0;
    if (const cudaError_t r = per_sm<G, P>(per); r != cudaSuccess) return r;
    return kern::tilecore::launch<G>(p, K, kSMs * std::min(per, G::kMinB), s, true);
}

bool plans_ok(const ExpertSet& e) { return e.w1_chains == kW1Chains && e.w2_chains == kW2Chains; }

// prompt_moe4: one chain over K for both products (the sums are not decode's anyway), 128 x 32 tiles as the A16 form,
// but 4 warps of two m16 tiles each (16 mma per K step and warp): 2.4 % faster than 8 warps of one in the same run
// (nsys, 11.09 against 11.36 ms per 4,096-row chunk); 5 stages instead of 4 gained nothing.
template <bool S2>
using A4CfgT = kern::tilecore::Cfg<kern::prodcore::kFP4x2, 1, 4, 1, 2, 4, 4, 2, 1, 2, S2>;
using A4Cfg = A4CfgT<false>;
// The wide A4 w1 (GroupA4W1W): 8 x 2 warps, each 2 m16 x 4 n8 tiles: 256 weight rows x 64 pairs per job, 4 stages, 2 K
// steps per barrier, 1 CTA per SM (16 warps: registers). Against A4Cfg's 128 x 32 it reads x rows and weights from L2
// half as often (3.9 GB of L2 reads per chunk instead of 7.3) and has twice the warps per SM (README: A4 w1 wide).
template <bool S2>
using W1WideCfgT = kern::tilecore::Cfg<kern::prodcore::kFP4x2, 1, 8, 2, 2, 4, 4, 1, 1, 2, S2>;
using W1WideCfg = W1WideCfgT<false>;
static_assert(A4Cfg::BM == kBM && A4Cfg::BN == kGroupCols && (kGroupCols * 16) % A4Cfg::NT == 0);

}  // namespace

size_t moe_group_bytes(int max_pairs) {
    const size_t T = static_cast<size_t>(max_tiles(max_pairs)), T2 = static_cast<size_t>(max_tiles2(max_pairs));
    return a256(T * sizeof(ExpertTile)) + a256(4) + a256(T * 4) + a256(static_cast<size_t>(max_pairs) * 4) + a256(T2 * sizeof(ExpertTile)) +
           a256(4) + a256(static_cast<size_t>(max_pairs) * 4);
}

MoeGroup moe_group(void* base, int max_pairs) {
    const size_t T = static_cast<size_t>(max_tiles(max_pairs)), T2 = static_cast<size_t>(max_tiles2(max_pairs));
    auto* p = static_cast<uint8_t*>(base);
    MoeGroup g{};
    g.qt = reinterpret_cast<ExpertTile*>(p);
    p += a256(T * sizeof(ExpertTile));
    g.nq = reinterpret_cast<int*>(p);
    p += a256(4);
    g.qdone = reinterpret_cast<int*>(p);
    p += a256(T * 4);
    g.spair = reinterpret_cast<int32_t*>(p);
    p += a256(static_cast<size_t>(max_pairs) * 4);
    g.qt2 = reinterpret_cast<ExpertTile*>(p);
    p += a256(T2 * sizeof(ExpertTile));
    g.nq2 = reinterpret_cast<int*>(p);
    p += a256(4);
    g.sexp = reinterpret_cast<int32_t*>(p);
    return g;
}

cudaError_t moe_group_build(const int32_t* ids, int npairs, const MoeGroup& g, cudaStream_t s, const uint16_t* ord) {
    if (npairs <= 0) return cudaSuccess;
    go(group_kernel, 1, kExperts, 0, s, ids, npairs, g.qt, g.nq, g.qdone, g.spair, g.qt2, g.nq2, g.sexp, ord);
    return cudaGetLastError();
}

cudaError_t route_group(const float* z, int n, const float* bias, int32_t* ids, float* wts, const MoeGroup& g, int* ticket, cudaStream_t s,
                        const float* x, uint16_t* x16, const uint16_t* ord) {
    if (n <= 0) return cudaSuccess;
    if ((n > 1 && !ticket) || (x && !x16)) return cudaErrorInvalidValue;
    go(route_group_kernel, n, kExperts, 0, s, z, bias, ids, wts, GroupOut{g.qt, g.nq, g.qdone, g.spair, g.qt2, g.nq2, g.sexp, ord}, ticket, x, x16);
    return cudaGetLastError();
}

cudaError_t experts_w1_grouped(const ExpertSet& e, const MoeGroup& g, const uint16_t* x, uint16_t* a16, cudaStream_t s) {
    if (!plans_ok(e)) return cudaErrorInvalidValue;
    const GroupT<false> p{base(e, g, x, a16, nullptr)};
    return e.s2 ? run_tiles<GCfg<kW1Chains, kW1Chains, true>>(p, kLatent, s) : run_tiles<GCfg<kW1Chains>>(p, kLatent, s);
}

// The dense w2 tiles below read fragment-order w2 (no moe_sparse), which expert_s2 does not have.
cudaError_t experts_w2_grouped(const ExpertSet& e, const MoeGroup& g, const uint16_t* a16, uint16_t* y, cudaStream_t s) {
    if (!plans_ok(e) || e.s2) return cudaErrorInvalidValue;
    using G = GCfg<kW2Chains>;
    GroupT<true> p{base(e, g, nullptr, const_cast<uint16_t*>(a16), y)};
    int per = 0;
    if (const cudaError_t r = per_sm<G, GroupT<true>>(per); r != cudaSuccess) return r;
    return kern::tilecore::launch<G>(p, kExpertHidden, kSMs * std::min(per, G::kMinB), s, true);
}

cudaError_t experts_grouped_fused(const ExpertSet& e, const MoeGroup& g, const uint16_t* x, uint16_t* a16, uint16_t* y, cudaStream_t s) {
    if (!plans_ok(e) || e.s2) return cudaErrorInvalidValue;
    using G = GCfg<kW1Chains, kW2Chains>;
    int per = 0;
    if (const cudaError_t r = per_sm<G, FusedT>(per); r != cudaSuccess) return r;
    // every CTA must be resident (the w2 jobs wait for other CTAs' w1 jobs)
    const int grid = kSMs * std::min(per, G::kMinB);
    FusedT p{base(e, g, x, a16, y)};
    p.qdone = g.qdone;
    p.L = 3 * grid / 32 + 2;
    return kern::tilecore::launch<G>(p, kLatent, grid, s, true);
}

cudaError_t experts_a4_x(const float* x, int n, uint8_t* xq, float* xu, cudaStream_t s) {
    if (n <= 0) return cudaSuccess;
    a4x_kernel<<<n, kA4XThreads, 0, s>>>(x, xq, xu);
    return cudaGetLastError();
}

cudaError_t experts_grouped_fused_a4(const ExpertSet& e, const MoeGroup& g, const uint8_t* xq, const float* xu, uint8_t* hq,
                                     uint16_t* y, cudaStream_t s) {
    if (e.s2) return cudaErrorInvalidValue;
    int per = 0;
    if (const cudaError_t r = per_sm<A4Cfg, FusedA4T>(per); r != cudaSuccess) return r;
    const int grid = kSMs * std::min(per, A4Cfg::kMinB);   // every CTA resident (w2 jobs wait for w1 jobs)
    FusedA4T p{};
    static_cast<Base&>(p) = base(e, g, nullptr, nullptr, y);
    p.qdone = g.qdone;
    p.L = 3 * grid / 32 + 2;   // as FusedT (2 L measured 6 % slower)
    p.xq = xq, p.xu = xu, p.hq = hq;
    return kern::tilecore::launch<A4Cfg>(p, kLatent, grid, s, true);
}

cudaError_t experts_w1_grouped_a4(const ExpertSet& e, const MoeGroup& g, const uint8_t* xq, const float* xu, uint16_t* a16, cudaStream_t s) {
    GroupA4W1 p{};
    static_cast<Base&>(p) = base(e, g, nullptr, a16, nullptr);
    p.xq = xq, p.xu = xu;
    return e.s2 ? run_tiles<A4CfgT<true>>(p, kLatent, s) : run_tiles<A4Cfg>(p, kLatent, s);
}

cudaError_t experts_w1_grouped_a4q(const ExpertSet& e, const MoeGroup& g, const uint8_t* xq, const float* xu, uint8_t* hq, cudaStream_t s,
                                   int form) {
    auto wide = [&](auto pol) {
        using P = decltype(pol);
        P p{};
        static_cast<Base&>(p) = base(e, g, nullptr, nullptr, nullptr);
        p.qt2 = g.qt2, p.nq2 = g.nq2, p.xq = xq, p.xu = xu, p.hq = hq;
        return run_tiles<typename P::Cfg>(p, kLatent, s);
    };
    if (form == kW1Defer) return e.s2 ? wide(GroupA4W1WD<W1WideCfgT<true>>{}) : wide(GroupA4W1WD<W1WideCfg>{});
    if (form == kW1Wide) return e.s2 ? wide(GroupA4W1W<W1WideCfgT<true>>{}) : wide(GroupA4W1W<W1WideCfg>{});
    GroupA4W1Q p{};
    static_cast<Base&>(p) = base(e, g, nullptr, nullptr, nullptr);
    p.xq = xq, p.xu = xu, p.hq = hq;
    return e.s2 ? run_tiles<A4CfgT<true>>(p, kLatent, s) : run_tiles<A4Cfg>(p, kLatent, s);
}

}  // namespace fp4::nano::k
