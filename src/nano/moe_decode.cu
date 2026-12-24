// moe_decode.cu - the routed-expert products of decode steps (moe_decode.h): prod_core.cuh policies whose items are
// 16-row weight tiles found on the device, grouped ((expert column tile, tile): the columns are the expert's pairs) or
// per pair ((pair, tile): one column). The loop, the K-plan chains and the chain tree are kern/prod's, so the sums are
// those of kern::prod_rows on each expert (A1: a column's bits depend on the matrix and C only, not on how many columns
// share the tile); the epilogue applies weight_scale_2 as prod does, then (w1) the activation of act.cuh, the same
// function the prompt path uses.
#include <algorithm>

#include "src/kern/prod/prod_core.cuh"
#include "src/nano/act.cuh"
#include "src/nano/dims.h"
#include "src/nano/moe_decode.h"
#include "src/nano/moe_prompt.h"

namespace fp4::nano::k {

namespace {

using kern::prodcore::TileRef;

// kS2 (expert_s2): w1's 2-bit form (kNVFP4S2); w2 never comes here then (moe_sparse's own kernels read it).
template <bool kW1, bool kS2 = false>
__device__ __forceinline__ TileRef expert_tile(const uint8_t* codes, const uint8_t* const* ctab, const uint8_t* scales, int e, int t) {
    constexpr int K = kW1 ? kLatent : kExpertHidden;
    const size_t x = static_cast<size_t>(e);
    const uint8_t* c = expert_codes(codes, ctab, e);
    if constexpr (kS2) {
        static_assert(kW1);
        return kern::prodcore::tile_nvfp4s2(c, scales + x * kExpertS2, K, t);
    } else {
        return kern::prodcore::tile_nvfp4(c + (kW1 ? 0 : kExpertMatCodes), scales + x * kExpertScales + (kW1 ? 0 : kExpertMatScales), K, t);
    }
}

// Grouped: item i = (column tile q, weight tile t), t fastest, so consecutive items stream one expert's matrix. The
// tile's columns are the pairs at slots base + n0 .. base + min(nend, n0 + 8 NT) - 1 (the host picks NT so that every
// expert's pairs of the step fit, up to the grouping's 32 per column tile).
template <bool kW1, int NT, bool kS2 = false>
struct GroupPol {
    static constexpr bool kStaticWeights = false;   // the tiles depend on the router's output
    static constexpr int kFmt = kS2 ? kern::prodcore::kNVFP4S2 : kern::prodcore::kNVFP4;
    static constexpr int M = kW1 ? kExpertHidden : kLatent, K = kW1 ? kLatent : kExpertHidden, kTiles = M / 16;
    const uint8_t* codes;
    const uint8_t* scales;
    const float* scale2;
    const ExpertTile* qt;
    const int* nq;
    const int32_t* spair;
    const uint16_t* x;   // w1: latent rows [rows][768] (pair p reads row p / 10); w2: h [slots][4096]
    void* y;             // w1: f16 h [slots][4096]; w2: f32 [pairs][768]
    const uint32_t* alive;   // w1: the dead-unit mask (ExpertSet::alive) or nullptr
    const uint8_t* const* ctab;   // ExpertSet::ctab
    int Q = 0;

    __device__ void ready() { Q = *nq; }
    __device__ int items() const { return Q * kTiles; }
    __device__ int ncols(int i) const {
        const ExpertTile t = qt[i / kTiles];
        return min(t.nend - t.n0, 8 * NT);
    }
    __device__ TileRef tile(int i) const {
        const int q = i / kTiles;
        return expert_tile<kW1, kS2>(codes, ctab, scales, qt[q].e, i - q * kTiles);
    }
    __device__ const uint16_t* xrow(int i, int col) const {
        const ExpertTile t = qt[i / kTiles];
        const int c = t.n0 + col;
        if (c >= t.nend) return nullptr;
        return x + static_cast<size_t>(kW1 ? spair[t.base + c] / kExpertsPerToken : t.base + c) * K;
    }
    __device__ void store(int i, int col, int r, float a, float b) const {
        const int q = i / kTiles, row = (i - q * kTiles) * 16 + r;
        const ExpertTile t = qt[q];
        const int c = t.n0 + col;
        if (c >= t.nend) return;
        const float s2 = scale2[2 * t.e + (kW1 ? 0 : 1)];
        a *= s2, b *= s2;
        if constexpr (kW1) {
            uint16_t* o = static_cast<uint16_t*>(y) + static_cast<size_t>(t.base + c) * M;
            float va = act::sqrelu(a), vb = act::sqrelu(b);
            if (alive) {   // rows r and r + 8 of a 16-row tile lie in one 32-unit word
                const uint32_t w = __ldg(alive + static_cast<size_t>(t.e) * kExpertAliveWords + (row >> 5));
                if (!((w >> (row & 31)) & 1u)) va = 0.f;
                if (!((w >> ((row + 8) & 31)) & 1u)) vb = 0.f;
            }
            o[row] = act::to_h(va);
            o[row + 8] = act::to_h(vb);
        } else {
            float* o = static_cast<float*>(y) + static_cast<size_t>(spair[t.base + c]) * M;
            o[row] = a;
            o[row + 8] = b;
        }
    }
};

template <bool kW1>
struct PairPol {
    static constexpr bool kStaticWeights = false;   // the tiles depend on the router's output
    static constexpr int kFmt = kern::prodcore::kNVFP4;
    static constexpr int M = kW1 ? kExpertHidden : kLatent, K = kW1 ? kLatent : kExpertHidden, kTiles = M / 16;
    const uint8_t* codes;
    const uint8_t* scales;
    const float* scale2;
    const int32_t* ids;
    int npairs;
    const uint16_t* x;   // w1: [npairs / 10][768] (pair p reads row p / 10); w2: [npairs][4096]
    void* y;             // w1: f16 [npairs][4096]; w2: f32 [npairs][768]
    const uint8_t* const* ctab;   // ExpertSet::ctab

    __device__ void ready() {}
    __device__ int items() const { return npairs * kTiles; }
    __device__ int ncols(int) const { return 1; }
    __device__ TileRef tile(int i) const {
        const int p = i / kTiles;
        return expert_tile<kW1>(codes, ctab, scales, ids[p], i - p * kTiles);
    }
    __device__ const uint16_t* xrow(int i, int col) const {
        if (col) return nullptr;
        const int p = i / kTiles;
        return x + static_cast<size_t>(kW1 ? p / kExpertsPerToken : p) * K;
    }
    __device__ void store(int i, int col, int r, float a, float b) const {
        if (col) return;
        const int p = i / kTiles, t = i - p * kTiles, row = t * 16 + r;
        const float s2 = scale2[2 * ids[p] + (kW1 ? 0 : 1)];
        a *= s2, b *= s2;
        if constexpr (kW1) {
            uint16_t* o = static_cast<uint16_t*>(y) + static_cast<size_t>(p) * M;
            o[row] = act::to_h(act::sqrelu(a));
            o[row + 8] = act::to_h(act::sqrelu(b));
        } else {
            float* o = static_cast<float*>(y) + static_cast<size_t>(p) * M;
            o[row] = a;
            o[row + 8] = b;
        }
    }
};

template <class P, int NT, int RB>
__global__ void __launch_bounds__(256) experts_kernel(P p, int chains) {
    extern __shared__ float sm[];
    kern::prodcore::run<P::kFmt, NT, 4, uint16_t, RB>(p, P::K, chains, sm);
}

constexpr int kSMs = 48;
// The grouped form's grid: at most this many times the CTAs resident at once. Sized for npairs column tiles, the grid
// would mostly be CTAs that find no item when rows share their experts (8 slots of one prompt: 9 of 10); cut to the
// resident CTAs alone, each group strides over many items and the expert kernels lost up to 1 ms per step on
// different prompts. nsys, expert kernels per verify step (2026-12-18, nano_slots, mtp 1), whole grid / x8 / x16 / x32:
// 8 slots same prompt 7.49 / 6.43 / 6.41 / 6.76 ms, different 27.58 / 27.08 / 26.58 / 26.07; 16 slots same 9.96 /
// 7.46 / 7.56 / 7.58, different 39.12 / 39.38 / 38.67 / 38.21. Whole steps, x16 against the whole grid in one process
// (A B B A A B medians): 4 slots same 25.18 / 25.64 ms, different 39.09 / 38.91; 8 slots same 28.13 / 28.89,
// different 55.75 / 55.25. One slot (20 pairs) never reaches the cap.
constexpr int kGridWaves = 16;

// CTAs of experts_kernel<P, NT, RB> resident on one SM (once per instance; 0 if the query fails).
template <class P, int NT, int RB>
int resident_ctas(int threads, int smem) {
    static const int per = [&] {
        int v = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, experts_kernel<P, NT, RB>, threads, smem) != cudaSuccess) v = 0;
        return v;
    }();
    return per;
}

// prod_default_launch for few rows: 4 warps, as many groups of C warps as fit, several CTAs per SM, one group per item
// and a grid of all items (CTAs past the device's item count end at once); waves > 0: at most that many times the
// resident CTAs, each group taking every grid-th item (run()'s loop keeps the next item's loads in flight).
template <class P, int NT>
cudaError_t launch_items(const P& pol, int C, int max_items, int waves, cudaStream_t s) {
    if ((C != 1 && C != 2 && C != 4 && C != 8) || (P::K / 64 / C) % 4) return cudaErrorInvalidValue;
    const int groups = C >= 4 ? 1 : 4 / C, warps = C * groups;
    const int smem = kern::prodcore::smem_bytes(NT, C, warps);
    return kern::prodcore::with_rb(C, groups, false, [&](auto rb) {
        constexpr int RB = decltype(rb)::value;
        int grid = (max_items + groups - 1) / groups;
        if (waves > 0)
            if (const int per = resident_ctas<P, NT, RB>(32 * warps, smem); per > 0) grid = std::min(grid, waves * kSMs * per);
        return kern::prodcore::launch(experts_kernel<P, NT, RB>, grid, 32 * warps, smem, s, true, pol, C);
    });
}

template <bool kW1, int NT, bool kS2>
cudaError_t go_grouped_s2(const ExpertSet& e, const MoeGroup& g, int npairs, const uint16_t* x, void* y, cudaStream_t s) {
    using P = GroupPol<kW1, NT, kS2>;
    const P pol{e.codes, e.scales, e.scale2, g.qt, g.nq, g.spair, x, y, kW1 ? e.alive : nullptr, e.ctab};
    // every column tile has a pair: at most npairs of them
    return launch_items<P, NT>(pol, kW1 ? e.w1_chains : e.w2_chains, npairs * P::kTiles, kGridWaves, s);
}

template <bool kW1, int NT>
cudaError_t go_grouped_nt(const ExpertSet& e, const MoeGroup& g, int npairs, const uint16_t* x, void* y, cudaStream_t s) {
    if constexpr (kW1) {
        if (e.s2) return go_grouped_s2<kW1, NT, true>(e, g, npairs, x, y, s);
    } else {
        if (e.s2) return cudaErrorInvalidValue;   // expert_s2's w2 is unit-major: moe_sparse's kernels
    }
    return go_grouped_s2<kW1, NT, false>(e, g, npairs, x, y, s);
}

template <bool kW1>
cudaError_t go_grouped(const ExpertSet& e, const MoeGroup& g, int npairs, const uint16_t* x, void* y, cudaStream_t s) {
    if (npairs <= 0) return cudaSuccess;
    // an expert's pairs of the step: at most one per row, and a column tile holds 32
    const int most = std::min(npairs / kExpertsPerToken, kGroupCols);
    if (most <= 8) return go_grouped_nt<kW1, 1>(e, g, npairs, x, y, s);
    if (most <= 16) return go_grouped_nt<kW1, 2>(e, g, npairs, x, y, s);
    return go_grouped_nt<kW1, 4>(e, g, npairs, x, y, s);
}

template <bool kW1>
cudaError_t go_pairs(const ExpertSet& e, const int32_t* ids, int npairs, const uint16_t* x, void* y, cudaStream_t s) {
    if (npairs <= 0) return cudaSuccess;
    if (e.s2) return cudaErrorInvalidValue;   // expert_s2 runs with moe_sparse: grouped only
    using P = PairPol<kW1>;
    const P pol{e.codes, e.scales, e.scale2, ids, npairs, x, y, e.ctab};
    return launch_items<P, 1>(pol, kW1 ? e.w1_chains : e.w2_chains, npairs * P::kTiles, 0, s);
}

}  // namespace

cudaError_t experts_w1_dec(const ExpertSet& e, const MoeGroup& g, int npairs, const uint16_t* x, uint16_t* h, cudaStream_t s) {
    return go_grouped<true>(e, g, npairs, x, h, s);
}

cudaError_t experts_w2_dec(const ExpertSet& e, const MoeGroup& g, int npairs, const uint16_t* h, float* y, cudaStream_t s) {
    return go_grouped<false>(e, g, npairs, h, y, s);
}

cudaError_t experts_w1(const ExpertSet& e, const int32_t* ids, int npairs, const uint16_t* x, uint16_t* a16, cudaStream_t s) {
    return go_pairs<true>(e, ids, npairs, x, a16, s);
}

cudaError_t experts_w2(const ExpertSet& e, const int32_t* ids, int npairs, const uint16_t* a16, float* y, cudaStream_t s) {
    return go_pairs<false>(e, ids, npairs, a16, y, s);
}

}  // namespace fp4::nano::k

namespace fp4::ctalog {
FP4_CTALOG_SETTER(set_experts, kExperts)
}  // namespace fp4::ctalog
