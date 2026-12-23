// moe_mk.cu - the persistent MoE block of decode steps (moe_mk.h). One cooperative launch of 48 x (CTAs per SM)
// CTAs of 256 threads; the phases of the graph path's 15 kernels run one after another in every CTA, and where a phase
// needs another CTA's output it waits on a counter that the producing CTAs raise (release) once their stores are done
// (acquire). The products are kern/prod's loops (prod_core.cuh, k8_core.cuh) with policies that wait on a counter
// after their first weight loads were issued and read activations with plain loads (rows written inside this launch
// must not go through the read-only path). Every phase keeps the arithmetic of the kernel it replaces, so the bits:
//   A  router (BF16), latent down (K8; its store writes the f16 latent rows: the gather folded in), shared w1 (its x
//      loads round bf16 to f16: the f16 rows folded in; its store applies the squared ReLU: sqrelu folded in), on
//      CTA ranges chosen by bytes
//   B  CTAs 0..n-1: route of their row, then CTA 0 groups the pairs by expert; the other CTAs: shared w2
//   C  experts w1 (grouped, sqrelu in the store) on all CTAs
//   D  experts w2: sparse (two 96-thread units per CTA, moe_sparse.cuh) or grouped dense
//   E1 the w2 parts' tree and the weighted sum of a row's 10 pairs, one value per thread over the grid
//   E2 CTAs 0..n-1: the latent RMSNorm of their row
//   F  latent up (K8) on all CTAs
//   G  CTAs 0..n-1: the stream write and the reads after it
// The last CTA to finish zeroes the counters for the next launch.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>

#include "src/kern/prod/k8_core.cuh"
#include "src/kern/prod/prod_core.cuh"
#include "src/kern/prod/ptx.cuh"
#include "src/nano/act.cuh"
#include "src/nano/dims.h"
#include "src/nano/moe_mk.h"
#include "src/nano/moe_sparse.cuh"
#include "src/nano/pdl.cuh"

namespace fp4::nano::k {

namespace {

namespace pc = kern::prodcore;
namespace ptx = kern::ptx;
using act::bf;
using act::rbf;
using act::to_bf;
using act::to_h;

constexpr int kThreads = 256;
constexpr int kPer = kDim / kThreads;   // 12 stream values per thread (rw_kernel's map)
constexpr int kRB = 4;                  // constant barrier ids 1..4 for the products' chain trees (groups <= 4 for C >= 2)
constexpr int kUnitSmem = 16512;        // one sparse unit: h rows 4,096 + scales 12,288 + mask 64, 16-aligned
constexpr int kSmem = 2 * kUnitSmem;    // the union of the phases (products 8 KB, route 2.2 KB, grouping 8 KB)

enum Ctr { cRouter, cDown, cSh1, cRoute, cGroup, cSh2, cW1, cW2, cE1, cComb, cUp, cExit, cCount };
static_assert(cCount <= kMkCounters);

// ---------------------------------------------------------------------------------------------- counters

__device__ __forceinline__ unsigned ld_acquire(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ unsigned ld_relaxed(const unsigned* p) {
    unsigned v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
// Polls with relaxed loads (an acquire per poll would keep invalidating the SM's L1 under the working warps), then one
// acquire load once the count is reached; every thread that calls it ends holding the acquire itself.
// NIBBLER_NANO_MK_SPIN (moe_mk): 0 = acquire per poll (the first form), else relaxed polls with a sleep of this many ns.
__device__ int g_mk_spin = 64;
__device__ __forceinline__ void wait_ge(const unsigned* p, unsigned t) {
    const int ns = g_mk_spin;
    if (ns == 0) {
        while (ld_acquire(p) < t) {
        }
        return;
    }
    while (ld_relaxed(p) < t) __nanosleep(ns);
    (void)ld_acquire(p);
}
__device__ __forceinline__ void cta_wait(const unsigned* p, unsigned t) {
    wait_ge(p, t);
    __syncthreads();
}
// After the CTA's stores of a phase: the barrier puts them before thread 0's release.
__device__ __forceinline__ void arrive(unsigned* p) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd(p, 1u);
    }
}
// Plain (weak) loads of what other CTAs wrote in this launch, after an acquire: never the read-only path.
__device__ __forceinline__ int ld_i32(const int* p) {
    int v;
    asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ float ld_f32(const float* p) {
    float v;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ ExpertTile ld_tile(const ExpertTile* p) {
    int4 v;
    asm volatile("ld.global.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return ExpertTile{v.x, v.y, v.z, v.w};
}

// Where a product waits after its first weight loads: the previous kernel (c0 null: griddepcontrol.wait) or counters.
struct Waits {
    const unsigned* c0 = nullptr;
    unsigned t0 = 0;
    const unsigned* c1 = nullptr;
    unsigned t1 = 0;
    __device__ void wait() const {
        if (!c0) {
            ptx::pdl_wait();
            return;
        }
        wait_ge(c0, t0);
        if (c1) wait_ge(c1, t1);
    }
};

// ---------------------------------------------------------------------------------------------- products

// Epilogues: the f32 rows (prod / prod8's store), the squared ReLU into f16 or bf16 rows (sqrelu_kernel after the
// product), the f16 latent rows (gather_kernel after the product).
enum Ep { kF32, kSqH, kSqB, kLat };

template <int EP>
__device__ __forceinline__ void put(float* y, uint16_t* h, int ld, int col, int row, float v) {
    if constexpr (EP == kF32) y[static_cast<size_t>(col) * ld + row] = v;
    else if constexpr (EP == kSqH) h[static_cast<size_t>(col) * ld + row] = to_h(act::sqrelu(v));
    else if constexpr (EP == kSqB) h[static_cast<size_t>(col) * ld + row] = to_bf(act::sqrelu(v));
    else h[static_cast<size_t>(col) * ld + row] = to_h(rbf(v));
}

// prod.cu's Dense on rows of stride K, outputs of stride M.
template <int FMT, int XM, int EP>
struct MkProd : Waits {
    static constexpr bool kStaticWeights = true;
    static constexpr int kXMode = XM;
    const uint8_t* w;
    const uint8_t* s;
    float scale2;
    int M, K;
    const uint16_t* x;
    int n;
    float* y;
    uint16_t* h;
    __device__ void ready() {}
    __device__ int items() const { return M >> 4; }
    __device__ int ncols(int) const { return n; }
    __device__ pc::TileRef tile(int i) const {
        if constexpr (FMT == pc::kBF16) return pc::tile_bf16(w, M, K, i);
        else return pc::tile_nvfp4(w, s, K, i);
    }
    __device__ const uint16_t* xrow(int, int col) const { return col < n ? x + static_cast<size_t>(col) * K : nullptr; }
    __device__ void store(int i, int col, int r, float a, float b) const {
        if (col >= n) return;
        if constexpr (FMT == pc::kNVFP4) a *= scale2, b *= scale2;
        const int row = i * 16 + r;
        put<EP>(y, h, M, col, row, a);
        put<EP>(y, h, M, col, row + 8, b);
    }
};

// k8.cu's Dense8 (row scale in the store).
template <int EP>
struct MkK8 : Waits {
    static constexpr bool kStaticWeights = true;
    static constexpr int kXMode = 1;
    const uint8_t* w;
    const float* scale;
    int M, K;
    const uint16_t* x;
    int n;
    float* y;
    uint16_t* h;
    __device__ void ready() {}
    __device__ int items() const { return M >> 4; }
    __device__ int ncols(int) const { return n; }
    __device__ const uint8_t* tile(int i) const { return w + static_cast<size_t>(i) * (K >> 6) * 1024; }
    __device__ const uint16_t* xrow(int, int col) const { return col < n ? x + static_cast<size_t>(col) * K : nullptr; }
    __device__ void store(int i, int col, int r, float a, float b) const {
        if (col >= n) return;
        const int row = i * 16 + r;
        put<EP>(y, h, M, col, row, a * scale[row]);
        put<EP>(y, h, M, col, row + 8, b * scale[row + 8]);
    }
};

// moe_decode.cu's GroupPol at NT = 1 (an expert has at most one pair per row: <= 8 columns). kS2 (expert_s2, w1
// only): the 2-bit scale form (kNVFP4S2).
template <bool kW1, bool kS2 = false>
struct MkGroup : Waits {
    static constexpr bool kStaticWeights = false;
    static constexpr int kXMode = 1;
    static constexpr int M = kW1 ? kExpertHidden : kLatent, K = kW1 ? kLatent : kExpertHidden, kTiles = M / 16;
    const uint8_t* codes;
    const uint8_t* scales;
    const float* scale2;
    const ExpertTile* qt;
    const int* nq;
    const int32_t* spair;
    const uint16_t* x;
    void* y;
    int Q = 0;
    __device__ void ready() { Q = ld_i32(nq); }
    __device__ int items() const { return Q * kTiles; }
    __device__ int ncols(int i) const {
        const ExpertTile t = ld_tile(qt + i / kTiles);
        return min(t.nend - t.n0, 8);
    }
    __device__ pc::TileRef tile(int i) const {
        const int q = i / kTiles, e = ld_tile(qt + q).e;
        if constexpr (kS2) {
            static_assert(kW1);
            return pc::tile_nvfp4s2(codes + static_cast<size_t>(e) * kExpertCodes, scales + static_cast<size_t>(e) * kExpertS2, K, i - q * kTiles);
        } else {
            return pc::tile_nvfp4(codes + static_cast<size_t>(e) * kExpertCodes + (kW1 ? 0 : kExpertMatCodes),
                                  scales + static_cast<size_t>(e) * kExpertScales + (kW1 ? 0 : kExpertMatScales), K, i - q * kTiles);
        }
    }
    __device__ const uint16_t* xrow(int i, int col) const {
        const ExpertTile t = ld_tile(qt + i / kTiles);
        const int c = t.n0 + col;
        if (c >= t.nend) return nullptr;
        return x + static_cast<size_t>(kW1 ? ld_i32(spair + t.base + c) / kExpertsPerToken : t.base + c) * K;
    }
    __device__ void store(int i, int col, int r, float a, float b) const {
        const int q = i / kTiles, row = (i - q * kTiles) * 16 + r;
        const ExpertTile t = ld_tile(qt + q);
        const int c = t.n0 + col;
        if (c >= t.nend) return;
        const float s2 = scale2[2 * t.e + (kW1 ? 0 : 1)];
        a *= s2, b *= s2;
        if constexpr (kW1) {
            uint16_t* o = static_cast<uint16_t*>(y) + static_cast<size_t>(t.base + c) * M;
            o[row] = to_h(act::sqrelu(a));
            o[row + 8] = to_h(act::sqrelu(b));
        } else {
            float* o = static_cast<float*>(y) + static_cast<size_t>(ld_i32(spair + t.base + c)) * M;
            o[row] = a;
            o[row + 8] = b;
        }
    }
};

// ---------------------------------------------------------------------------------------------- row phases

// kernels.cu's block_sum for 256 threads: the xor tree in each warp, then the 8 warp sums in order.
__device__ float block_sum(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[w] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < nw; ++i) t += red[i];
    return t;
}

// route_kernel for row r at 256 threads: thread e holds experts e and e + 256; the same selection (the largest key,
// ties to the lower expert), so the same choice and weights.
__device__ void route_row(const MkArgs& a, int r, uint8_t* sm) {
    float* score = reinterpret_cast<float*>(sm);   // [512]
    float* kv = score + kExperts;                  // [8]
    int* ki = reinterpret_cast<int*>(kv + 8);      // [8]
    int* chosen = ki + 8;                          // [10]
    const int e = threadIdx.x;
    const float* z = a.fz + static_cast<size_t>(r) * kExperts;
    const float sc0 = 1.f / (1.f + expf(-ld_f32(z + e)));
    const float sc1 = 1.f / (1.f + expf(-ld_f32(z + e + kThreads)));
    score[e] = sc0, score[e + kThreads] = sc1;
    float key0 = sc0 + a.bias[e], key1 = sc1 + a.bias[e + kThreads];
    for (int k = 0; k < kExpertsPerToken; ++k) {
        float bv = key0;
        int bi = e;
        if (key1 > bv) bv = key1, bi = e + kThreads;
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
        }
        if ((e & 31) == 0) kv[e >> 5] = bv, ki[e >> 5] = bi;
        __syncthreads();
        if (e == 0) {
            float v = kv[0];
            int i = ki[0];
            for (int w = 1; w < kThreads / 32; ++w)
                if (kv[w] > v || (kv[w] == v && ki[w] < i)) v = kv[w], i = ki[w];
            chosen[k] = i;
        }
        __syncthreads();
        if (e == chosen[k]) key0 = -INFINITY;
        if (e + kThreads == chosen[k]) key1 = -INFINITY;
    }
    if (e == 0) {
        float sum = 0.f;
        for (int k = 0; k < kExpertsPerToken; ++k) sum += score[chosen[k]];
        for (int k = 0; k < kExpertsPerToken; ++k) {
            a.ids[r * kExpertsPerToken + k] = chosen[k];
            a.wts[r * kExpertsPerToken + k] = score[chosen[k]] / sum * kRoutedScale;
        }
    }
}

// moe_prompt.cu's group_kernel at 256 threads (two experts per thread; the qt and nq it writes are exact integers,
// the slots' order inside an expert depends on the atomics there too). Decode needs no wide tiles or job counters.
__device__ void group_pairs(const MkArgs& a, uint8_t* sm) {
    int* cnt = reinterpret_cast<int*>(sm);
    int* sc = cnt + kExperts;
    int* st = sc + kExperts;
    const int t = threadIdx.x, npairs = a.n * kExpertsPerToken;
    cnt[t] = 0, cnt[t + kThreads] = 0;
    __syncthreads();
    for (int p = t; p < npairs; p += kThreads) atomicAdd(&cnt[ld_i32(a.ids + p)], 1);
    __syncthreads();
    int c[2], tiles[2];
    for (int j = 0; j < 2; ++j) {
        const int e = t + j * kThreads;
        c[j] = cnt[e], tiles[j] = (c[j] + kGroupCols - 1) / kGroupCols;
        sc[e] = c[j], st[e] = tiles[j];
    }
    __syncthreads();
    for (int o = 1; o < kExperts; o <<= 1) {   // inclusive scans
        int va[2], vb[2];
        for (int j = 0; j < 2; ++j) {
            const int e = t + j * kThreads;
            va[j] = e >= o ? sc[e - o] : 0, vb[j] = e >= o ? st[e - o] : 0;
        }
        __syncthreads();
        for (int j = 0; j < 2; ++j) sc[t + j * kThreads] += va[j], st[t + j * kThreads] += vb[j];
        __syncthreads();
    }
    for (int j = 0; j < 2; ++j) {
        const int e = t + j * kThreads, base = sc[e] - c[j], q0 = st[e] - tiles[j];
        for (int k = 0; k < tiles[j]; ++k) a.grp.qt[q0 + k] = ExpertTile{e, k * kGroupCols, c[j], base};
        if (e == kExperts - 1) *a.grp.nq = st[e];
        cnt[e] = base;
    }
    __syncthreads();
    for (int p = t; p < npairs; p += kThreads) {
        const int id = ld_i32(a.ids + p);
        a.grp.spair[atomicAdd(&cnt[id], 1)] = p;
    }
}

// sparse_dec_kernel as unit u (threads 96 u .. 96 u + 95) of 2 * gridDim.x units; named barrier 5 + u for its 96.
// kS2 (expert_s2): the scales from the 2-bit form in registers, as sparse_dec_kernel<true>.
template <int U, bool kS2>
__device__ void sparse_unit(const MkArgs& a, uint8_t* sm) {
    using namespace sparse;
    auto sync = [] { ptx::bar_sync_c<5 + U>(kLane); };
    auto* sh = reinterpret_cast<uint16_t(*)[kChainUnits]>(sm);
    uint8_t* ssc = sm + kDecNP * kChainUnits * 2;
    auto* mask = reinterpret_cast<uint32_t*>(ssc + kChainBlocks * kLatent);
    const int li = static_cast<int>(threadIdx.x) - U * kLane, o0 = 8 * li;
    const int items = ld_i32(a.grp.nq) * kGroups;
    for (int item = 2 * static_cast<int>(blockIdx.x) + U; item < items; item += 2 * static_cast<int>(gridDim.x)) {
        const int q = item / kGroups, c = item - q * kGroups;
        const ExpertTile t = ld_tile(a.grp.qt + q);
        const int ncols = min(t.nend - t.n0, kGroupCols);
        const uint8_t* wc = a.set.codes + static_cast<size_t>(t.e) * kExpertCodes + kExpertMatCodes;
        const uint8_t* ws = a.set.scales + static_cast<size_t>(t.e) * kExpertScales + kExpertMatScales;
        const float s2 = a.set.scale2[2 * t.e + 1];
        S2Thread st{};
        if constexpr (kS2) {
            st = s2_load(a.set.scales + static_cast<size_t>(t.e) * kExpertS2 + kS2W1, a.set.esc, c, li);
        } else {
            sync();
            for (int x = li; x < kChainBlocks * kLatent / 16; x += kLane) {
                const int i = x / (kLatent / 16), r = x - i * (kLatent / 16);
                reinterpret_cast<uint4*>(ssc)[x] = __ldg(reinterpret_cast<const uint4*>(ws + static_cast<size_t>(c + kGroups * i) * kLatent) + r);
            }
        }
        for (int c0 = 0; c0 < ncols; c0 += kDecNP) {
            const int np = min(kDecNP, ncols - c0);
            sync();
            load_h<kDecNP>(a.a16, t.base + t.n0 + c0, np, c, li, sh, mask);
            sync();
            float acc[kDecNP][8] = {};
            chain<kDecNP, true, kS2>(wc, ws, ssc, mask, sh, c, o0, np, acc, &st);
            for (int p = 0; p < np; ++p) {
                float* o = a.parts + (static_cast<size_t>(ld_i32(a.grp.spair + t.base + t.n0 + c0 + p)) * kGroups + c) * kLatent + o0;
                float4 v0, v1;
                v0.x = acc[p][0] * s2, v0.y = acc[p][1] * s2, v0.z = acc[p][2] * s2, v0.w = acc[p][3] * s2;
                v1.x = acc[p][4] * s2, v1.y = acc[p][5] * s2, v1.z = acc[p][6] * s2, v1.w = acc[p][7] * s2;
                reinterpret_cast<float4*>(o)[0] = v0;
                reinterpret_cast<float4*>(o)[1] = v1;
            }
        }
    }
}

// parts_kernel's tree (or grouped w2's f32 y), then combine_kernel's weighted sum over the row's 10 pairs, rounded:
// xc[r][c] = bf16(sum_k wts fma bf16(y)), one (row, value) per thread of the grid.
__device__ void combine_sums(const MkArgs& a) {
    const int total = a.n * kLatent;
    for (int i = static_cast<int>(blockIdx.x * kThreads + threadIdx.x); i < total; i += static_cast<int>(gridDim.x) * kThreads) {
        const int r = i / kLatent, c = i - r * kLatent;
        float acc = 0.f;
        for (int k = 0; k < kExpertsPerToken; ++k) {
            const int p = r * kExpertsPerToken + k;
            float y;
            if (a.sparse) {
                const float* s = a.parts + static_cast<size_t>(p) * sparse::kGroups * kLatent + c;
                float g[sparse::kGroups];
#pragma unroll
                for (int q = 0; q < sparse::kGroups; ++q) g[q] = ld_f32(s + q * kLatent);
                y = ((g[0] + g[1]) + (g[2] + g[3])) + ((g[4] + g[5]) + (g[6] + g[7]));
            } else {
                y = ld_f32(a.fy + static_cast<size_t>(p) * kLatent + c);
            }
            acc = fmaf(ld_f32(a.wts + p), rbf(y), acc);
        }
        a.xc[i] = rbf(acc);
    }
}

// combine_kernel's RMSNorm of row r (its element map c = thread + 256 j and block_sum).
__device__ void combine_norm(const MkArgs& a, int r, float* red) {
    constexpr int per = kLatent / kThreads;   // 3
    float x[per];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < per; ++j) {
        x[j] = ld_f32(a.xc + static_cast<size_t>(r) * kLatent + threadIdx.x + j * kThreads);
        ss = fmaf(x[j], x[j], ss);
    }
    const float var = block_sum(ss, red) / static_cast<float>(kLatent);
    const float rs = rsqrtf(var + kNormEps);
#pragma unroll
    for (int j = 0; j < per; ++j) {
        const int c = threadIdx.x + j * kThreads;
        a.rn[static_cast<size_t>(r) * kLatent + c] = to_bf(rbf(x[j] * rs) * bf(a.lnorm[c]));
    }
}

// rw_kernel<true, NR> for row r: u = bf16(routed) + bf16(shared), the write, then NR reads of the new streams.
template <int NR>
__device__ void write_row(const MkArgs& a, int r, float* red) {
    uint16_t* s = a.R + static_cast<size_t>(r) * kStreams * kDim;
    const float* ua = a.froute + static_cast<size_t>(r) * kDim;
    const float* ub = a.fsh + static_cast<size_t>(r) * kDim;
    const Write3 w = a.w;
    [[maybe_unused]] float x0[kPer], x1[kPer];
    [[maybe_unused]] float ss0 = 0.f, ss1 = 0.f;
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int c = threadIdx.x + j * kThreads;
        float v0 = bf(s[c]), v1 = bf(s[kDim + c]), v2 = bf(s[2 * kDim + c]);
        float u = rbf(ld_f32(ua + c));
        u += rbf(ld_f32(ub + c));
        const uint16_t n0 = to_bf(fmaf(u, w.g0, v0 * w.k0));
        const uint16_t n1 = to_bf(fmaf(u, w.g1, v1 * w.k1));
        const uint16_t n2 = to_bf(fmaf(u, w.g2, v2 * w.k2));
        s[c] = n0, s[kDim + c] = n1, s[2 * kDim + c] = n2;
        v0 = bf(n0), v1 = bf(n1), v2 = bf(n2);
        if constexpr (NR >= 1) {
            float m = a.q0.r.a0 * v0;
            m = fmaf(a.q0.r.a1, v1, m);
            m = fmaf(a.q0.r.a2, v2, m);
            x0[j] = rbf(m);
            ss0 = fmaf(x0[j], x0[j], ss0);
        }
        if constexpr (NR >= 2) {
            float m = a.q1.r.a0 * v0;
            m = fmaf(a.q1.r.a1, v1, m);
            m = fmaf(a.q1.r.a2, v2, m);
            x1[j] = rbf(m);
            ss1 = fmaf(x1[j], x1[j], ss1);
        }
    }
    if constexpr (NR >= 1) {
        const float rs = rsqrtf(block_sum(ss0, red) / static_cast<float>(kDim) + kNormEps);
        uint16_t* o = a.q0.out + static_cast<size_t>(r) * kDim;
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            const int c = threadIdx.x + j * kThreads;
            o[c] = to_bf(x0[j] * rs * bf(a.q0.r.w[c]));
        }
    }
    if constexpr (NR >= 2) {
        const float rs = rsqrtf(block_sum(ss1, red + 32) / static_cast<float>(kDim) + kNormEps);
        uint16_t* o = a.q1.out + static_cast<size_t>(r) * kDim;
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            const int c = threadIdx.x + j * kThreads;
            o[c] = to_bf(x1[j] * rs * bf(a.q1.r.w[c]));
        }
    }
}

// ---------------------------------------------------------------------------------------------- the kernel

// kS2: a.set.s2 (expert_s2: w1 and the sparse w2 read the 2-bit scale form).
template <bool kS2>
__global__ void __launch_bounds__(kThreads, 2) mk_kernel(const MkArgs a) {
    extern __shared__ __align__(16) uint8_t smem[];
    float* psm = reinterpret_cast<float*>(smem);
    ptx::pdl_trigger();   // the next kernel may launch once every CTA is here (all resident: it cannot take their place)
    const int b = static_cast<int>(blockIdx.x), G = static_cast<int>(gridDim.x), n = a.n;
    unsigned* ct = a.sync;
    const int gs = G - a.gr - a.gd;   // shared w1 CTAs

    // A: router | latent down | shared w1 (weights streamed before the wait for the kernel before)
    int job;
    if (b < a.gr) {
        MkProd<pc::kBF16, 1, kF32> p{{}, static_cast<const uint8_t*>(a.gate.w), nullptr, 1.f, a.gate.M, a.gate.K, a.xs, n, a.fz, nullptr};
        pc::run<pc::kBF16, 1, 2, uint16_t, kRB>(p, a.gate.K, a.gate.chains, psm, b, a.gr);
        job = cRouter;
    } else if (b < a.gr + a.gd) {
        MkK8<kLat> p{{}, a.down.w, a.down.scale, a.down.M, a.down.K, a.xs, n, nullptr, a.lat16};
        kern::k8core::run<1, 2, uint16_t, kRB>(p, a.down.K, a.down.chains, psm, b - a.gr, a.gd);
        job = cDown;
    } else {
        if (a.sh4) {
            MkProd<pc::kNVFP4, 2, kSqH> p{{}, static_cast<const uint8_t*>(a.sh1_4.w), static_cast<const uint8_t*>(a.sh1_4.s), a.sh1_4.scale2,
                                          a.sh1_4.M, a.sh1_4.K, a.xf, n, nullptr, a.sm16};
            pc::run<pc::kNVFP4, 1, 4, uint16_t, kRB>(p, a.sh1_4.K, a.sh1_4.chains, psm, b - a.gr - a.gd, gs);
        } else {
            MkK8<kSqB> p{{}, a.sh1_8.w, a.sh1_8.scale, a.sh1_8.M, a.sh1_8.K, a.xf, n, nullptr, a.sm16};
            kern::k8core::run<1, 2, uint16_t, kRB>(p, a.sh1_8.K, a.sh1_8.chains, psm, b - a.gr - a.gd, gs);
        }
        job = cSh1;
    }
    ptx::pdl_wait();   // also for CTAs whose loop had no tile: nothing below may run before the kernel before ends
    arrive(ct + job);

    // B: route and grouping | shared w2
    if (b < n) {
        cta_wait(ct + cRouter, static_cast<unsigned>(a.gr));
        route_row(a, b, smem);
        arrive(ct + cRoute);
        if (b == 0) {
            cta_wait(ct + cRoute, static_cast<unsigned>(n));
            group_pairs(a, smem);
            arrive(ct + cGroup);
        }
    } else {
        const Waits wt{ct + cSh1, static_cast<unsigned>(gs)};
        if (a.sh4) {
            MkProd<pc::kNVFP4, 1, kF32> p{wt, static_cast<const uint8_t*>(a.sh2_4.w), static_cast<const uint8_t*>(a.sh2_4.s), a.sh2_4.scale2,
                                          a.sh2_4.M, a.sh2_4.K, a.sm16, n, a.fsh, nullptr};
            pc::run<pc::kNVFP4, 1, 4, uint16_t, kRB>(p, a.sh2_4.K, a.sh2_4.chains, psm, b - n, G - n);
        } else {
            MkK8<kF32> p{wt, a.sh2_8.w, a.sh2_8.scale, a.sh2_8.M, a.sh2_8.K, a.sm16, n, a.fsh, nullptr};
            kern::k8core::run<1, 2, uint16_t, kRB>(p, a.sh2_8.K, a.sh2_8.chains, psm, b - n, G - n);
        }
        arrive(ct + cSh2);
    }

    // C: experts w1
    {
        MkGroup<true, kS2> p{{ct + cGroup, 1u, ct + cDown, static_cast<unsigned>(a.gd)}, a.set.codes, a.set.scales, a.set.scale2, a.grp.qt,
                             a.grp.nq, a.grp.spair, a.lat16, a.a16};
        pc::run<kS2 ? pc::kNVFP4S2 : pc::kNVFP4, 1, 4, uint16_t, kRB>(p, MkGroup<true, kS2>::K, a.set.w1_chains, psm, b, G);
        arrive(ct + cW1);
    }

    // D: experts w2
    if (a.sparse) {
        cta_wait(ct + cW1, static_cast<unsigned>(G));
        if (threadIdx.x < sparse::kLane) sparse_unit<0, kS2>(a, smem);
        else if (threadIdx.x < 2 * sparse::kLane) sparse_unit<1, kS2>(a, smem + kUnitSmem);
    } else if constexpr (!kS2) {   // expert_s2 needs moe_sparse (moe_mk refuses the pair)
        MkGroup<false> p{{ct + cW1, static_cast<unsigned>(G)}, a.set.codes, a.set.scales, a.set.scale2, a.grp.qt, a.grp.nq, a.grp.spair,
                         a.a16, a.fy};
        pc::run<pc::kNVFP4, 1, 4, uint16_t, kRB>(p, MkGroup<false>::K, a.set.w2_chains, psm, b, G);
    }
    arrive(ct + cW2);

    // E1, E2: the combine
    cta_wait(ct + cW2, static_cast<unsigned>(G));
    combine_sums(a);
    arrive(ct + cE1);
    if (b < n) {
        cta_wait(ct + cE1, static_cast<unsigned>(G));
        combine_norm(a, b, psm);
        arrive(ct + cComb);
    }

    // F: latent up
    {
        MkK8<kF32> p{{ct + cComb, static_cast<unsigned>(n)}, a.up.w, a.up.scale, a.up.M, a.up.K, a.rn, n, a.froute, nullptr};
        kern::k8core::run<1, 2, uint16_t, kRB>(p, a.up.K, a.up.chains, psm, b, G);
        arrive(ct + cUp);
    }

    // G: the write and the reads after it
    if (b < n) {
        wait_ge(ct + cUp, static_cast<unsigned>(G));
        cta_wait(ct + cSh2, static_cast<unsigned>(G - n));
        if (a.nq == 0) write_row<0>(a, b, psm);
        else if (a.nq == 1) write_row<1>(a, b, psm);
        else write_row<2>(a, b, psm);
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(ct + cExit, 1u) == static_cast<unsigned>(G - 1))
            for (int i = 0; i < cCount; ++i) reinterpret_cast<volatile unsigned*>(ct)[i] = 0u;
    }
}

}  // namespace

int moe_mk_grid() {
    static const int g = [] {
        int per = 0, sms = 0, dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return 0;
        int per2 = 0;   // both forms must fit the same grid (the counters assume all CTAs resident)
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, mk_kernel<false>, kThreads, kSmem) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per2, mk_kernel<true>, kThreads, kSmem) != cudaSuccess)
            return 0;
        per = std::min(per, per2);
        // called at Forward::create, before any capture: the symbol copy is synchronous
        if (const char* e = std::getenv("NIBBLER_NANO_MK_SPIN"); e && *e) {
            const int v = std::atoi(e);
            if (cudaMemcpyToSymbol(g_mk_spin, &v, sizeof v) != cudaSuccess) return 0;
        }
        return per * sms;
    }();
    return g;
}

cudaError_t moe_mk(MkArgs a, cudaStream_t s, bool pdl) {
    const int G = moe_mk_grid();
    if (G < 8 || a.n < 1 || a.n > kMkRows || !a.sync || a.nq < 0 || a.nq > 2 || (a.set.s2 && !a.sparse)) return cudaErrorInvalidValue;
    // the first phase's CTAs by bytes, each range at most one tile per group and at least one CTA
    const double br = 2.0 * a.gate.M * a.gate.K, bd = static_cast<double>(kern::k8_bytes(a.down.M, a.down.K));
    const double bs = a.sh4 ? a.sh1_4.M * (a.sh1_4.K * 0.5625) : static_cast<double>(kern::k8_bytes(a.sh1_8.M, a.sh1_8.K));
    const double tot = br + bd + bs;
    auto cap = [](int tiles, int chains) { return (tiles + (8 / chains) - 1) / (8 / chains); };
    a.gr = std::clamp(static_cast<int>(G * br / tot + 0.5), 1, cap(a.gate.M / 16, a.gate.chains));
    a.gd = std::clamp(static_cast<int>(G * bd / tot + 0.5), 1, cap(a.down.M / 16, a.down.chains));
    if (G - a.gr - a.gd < 1) return cudaErrorInvalidValue;
    static const bool coop = [] { const char* e = std::getenv("NIBBLER_NANO_MK_COOP"); return !(e && e[0] == '0'); }();
    static const bool mk_pdl = [] { const char* e = std::getenv("NIBBLER_NANO_MK_PDL"); return !(e && e[0] == '0'); }();
    cudaLaunchAttribute at[2];
    unsigned na = 0;
    if (coop) {
        at[na].id = cudaLaunchAttributeCooperative;
        at[na].val.cooperative = 1;
        ++na;
    }
    if (pdl && mk_pdl && pdl_on()) {
        at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[na].val.programmaticStreamSerializationAllowed = 1;
        ++na;
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(G));
    cfg.blockDim = dim3(kThreads);
    cfg.dynamicSmemBytes = kSmem;
    cfg.stream = s;
    cfg.attrs = na ? at : nullptr;
    cfg.numAttrs = na;
    return a.set.s2 ? cudaLaunchKernelEx(&cfg, mk_kernel<true>, a) : cudaLaunchKernelEx(&cfg, mk_kernel<false>, a);
}

}  // namespace fp4::nano::k
