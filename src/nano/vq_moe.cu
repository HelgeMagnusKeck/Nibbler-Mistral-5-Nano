// vq_moe.cu - see vq_moe.h.
//
// Per warp item: 16 weight rows of one expert column tile. The rows' indices stream through a ring of the warp's own
// (cp.async; a stage holds CV vectors = 8 CV k of every row: 1.5 CV bytes of low12, CV / 8 of high1, CV of residual
// indices); the codebooks sit in shared memory for the whole launch (a persistent grid, one CTA per SM).
//
// Forms (vq_set_form; the same MMA sequence per column, so the same bits):
//   0  the reference: CV 32, two stages, the ring drains at every item's end, x is read where it is used, plain launches
//   1  the default. Four things keep the warp from waiting (GB10, 3 rows, w1 + w2: 1.62 -> 0.61 ms per layer):
//      - x loads ahead into registers, a group of blocks before its use, on into the next item. This was the main cost:
//        w2 stood waiting for lines of h, not for weights.
//      - the ring runs on into the warp's next items (CV 64 in two stages; with residuals 32 in three: what fits 99 KiB)
//      - a granule ahead of the ring the weights go to L2 (w1: an item, w2: 128 vectors). Whole w2 items ahead, or more
//        granules, are slower with residuals.
//      - the indices come 32 vectors of a row at a time and are taken apart in registers (Idx32) instead of a byte load
//        each: with the weights in L2 the kernels take 422 instead of 334 GB/s; from memory 3-5 % at 3 rows, 8 at 16.
//      Launched with PDL: the codebooks load before the wait for the previous kernel.
//      On a layer in tile order (vq_tile) a granule is one run of memory: another 3-7 %.
// Tried and not kept: w1 and w2 in one launch, w2 items waiting on their expert's w1 items (branch vq2-wip; with Idx32
// too: 5 % slower at 3 rows without residuals, 2 % faster with); a CTA's warps taking its items as they get free (no
// change); w2 granules of 448 or 896 vectors (no change; with residuals up to 1.7 x slower).
//
// Fragments of a 32-k block b (vectors 4 b .. 4 b + 3 of a row), lane (g, t): its codeword for row g (and g + 8) is
// vector 4 b + t, bytes 0-3 in step 0 (a0 / a2: bytes 0-1 / 2-3 of row g, a1 / a3 of row g + 8), bytes 4-7 in step 1.
// The B fragment of column g is then x[8 (4 b + t) .. + 7] of that column's row: one 16-byte load for both steps.
#include <algorithm>
#include <cstdlib>
#include <type_traits>
#include <vector>

#include "src/kern/prod/ptx.cuh"
#include "src/nano/act.cuh"
#include "src/nano/dims.h"
#include "src/nano/moe_prompt.h"
#include "src/nano/pdl.cuh"
#include "src/nano/vq_moe.h"

namespace fp4::nano::k {

namespace {

namespace ptx = kern::ptx;

constexpr int kWarps = 8;
constexpr int kBook = 8192 * 8, kRBook = 256 * 8;
constexpr int kGather = 128;   // the FP8 form: a warp's results on their way out: runs of 8 or 16 bytes, not single values

__host__ __device__ constexpr unsigned long long align128(unsigned long long x) { return (x + 127) / 128 * 128; }

template <bool kW1>
struct Shape {
    static constexpr int M = kW1 ? kExpertHidden : kLatent;   // weight rows
    static constexpr int K = kW1 ? kLatent : kExpertHidden;   // columns
    static constexpr int V = K / 8;                           // vectors per row
    static constexpr int kGroups = M / 16;                    // warp items per column tile
    static constexpr unsigned long long kLow = align128(128 + 2ull * M);
    static constexpr unsigned long long kHigh = align128(kLow + 1ull * M * K * 3 / 16);
    static_assert(V % 32 == 0 && M % 16 == 0, "whole stages and row groups");
    // Tile order (vq_tile): per 16 rows, per kU vectors, the rows' pieces one after the other.
    static constexpr int kU = V % 64 == 0 ? 64 : 32;
    static_assert((V * 3 / 2) % 16 == 0 && V % 16 == 0 && (V / 8) % 4 == 0, "aligned stage copies");
};

// Ring shape: CV vectors per row and stage, N stages, STREAM: on into the next item.
template <int CV_, int N_, bool STREAM_, bool TL_ = false>
struct Ring {
    static constexpr bool TL = TL_;   // the weights in tile order (vq_tile)
    static constexpr int CV = CV_, N = N_;
    static constexpr bool STREAM = STREAM_;
    static constexpr int kLo = CV * 3 / 2, kHi = CV / 8, kRes = CV;   // bytes per row and stage
    static_assert((CV == 32 || CV == 64) && N >= 2 && (STREAM || N == 2), "ring shapes the kernel handles");
    template <bool RES>
    static constexpr int kStage = 16 * (kLo + kHi + (RES ? kRes : 0));
    template <bool RES>
    static constexpr int kSmem = kBook + (RES ? kRBook : 0) + kWarps * N * kStage<RES>;
};
using Ring0 = Ring<32, 2, false>;
template <bool RES, bool TL>
using Ring1 = Ring<RES ? 32 : 64, RES ? 3 : 2, true, TL>;
static_assert(Ring0::kSmem<true> <= 99 * 1024 && Ring1<true, false>::kSmem<true> <= 99 * 1024 && Ring1<false, false>::kSmem<false> <= 99 * 1024,
              "codebooks and rings fit GB10's 99 KiB per block");

__device__ __forceinline__ void cp16(void* dst, const void* src) {
    const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d), "l"(src) : "memory");
}
__device__ __forceinline__ void cp4(void* dst, const void* src) {
    const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(d), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }

__device__ __forceinline__ uint32_t hadd2(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

// The 13-bit index of vector jl of a staged row; hiw: the high bits of vectors jl & ~31 .. + 31.
__device__ __forceinline__ uint32_t index13(const uint8_t* lo, uint32_t hiw, int jl) {
    const uint8_t* p = lo + (jl >> 1) * 3;
    const uint32_t low = (jl & 1) ? (p[1] >> 4) | (static_cast<uint32_t>(p[2]) << 4) : p[0] | (static_cast<uint32_t>(p[1] & 15) << 8);
    return low | (((hiw >> (jl & 31)) & 1u) << 12);
}

// The indices of 32 vectors (8 blocks) of one row in registers; hi: the high bits, shifted right by the lane's t. Both
// functions want b as a compile-time constant and give 8 x the index of vector 4 b + t.
template <bool RES>
struct Idx32 {
    uint32_t w[12], hi, r[RES ? 8 : 1];
    __device__ __forceinline__ uint32_t off13(int b, int t) const {
        const int k = b * 3 / 2;   // block b's 48 bits start at bit 48 b: the low or the high half of word k
        const uint64_t u = static_cast<uint64_t>(w[k + 1]) << 32 | w[k];
        const uint32_t low = static_cast<uint32_t>(u >> (12 * t + 16 * (b & 1))) & 0xFFFu;
        return low << 3 | (4 * b <= 15 ? hi << (15 - 4 * b) : hi >> (4 * b - 15)) & 0x8000u;
    }
    __device__ __forceinline__ uint32_t off8(int b, int t) const { return (r[b] >> (8 * t) & 0xFFu) << 3; }
};

enum class Out { kAct, kRaw, kY, kY16, kAct8, kAct2 };

template <bool kW1, Out O>
struct Args {
    const uint8_t* book;
    const uint8_t* rbook;
    const uint8_t* const* mats;
    const ExpertTile* qt;
    const int* nq;
    const int32_t* spair;
    const uint16_t* x;   // w1: [rows][kLatent] (pair p reads row p / 10); w2: h [slots][kExpertHidden]
    void* y;             // kAct: f16 [slots][M]; kRaw: f32 [slots][M]; kY: f32 [pairs][M]; kY16: bf16 [pairs][M]; kAct8: E4M3, packed groups of 8 columns; kAct2: h in two planes (vq_moe.h vq_h)
    const float* xu;     // the FP8 form (x then E4M3 bytes): w1: the unit of each row of x; w2: null, h's unit is kVqH8Unit
    const uint16_t* live = nullptr;   // w1 in tile order: vq_moe.h VqLayer::live
};
// The place of row r's piece among its group's: the living rows come first (vq_pack_w1).
__device__ __forceinline__ int piece_of(uint32_t m, int r) { return __popc(m & ((1u << r) - 1u)); }

// Byte offset in a region with `num` / 8 bytes per vector (low12 12, high1 1, residual 8) of vector v of row r0 + r (r0 a
// multiple of 16; v a multiple of 8), row-major or in tile order.
template <class S, bool TL>
__host__ __device__ __forceinline__ size_t vec_off(int num, int r0, int r, int v) {
    if constexpr (TL) return static_cast<size_t>(r0) * (S::V / 8 * num) + static_cast<size_t>(v / S::kU) * (2 * S::kU * num) + r * (S::kU / 8 * num) + v % S::kU / 8 * num;
    else return static_cast<size_t>(r0 + r) * (S::V / 8 * num) + v / 8 * num;
}

template <bool kW1, int NT, bool RES, Out O, class RG>
__global__ void __launch_bounds__(kWarps * 32, 1) vq_kernel(const Args<kW1, O> a) {
    using S = Shape<kW1>;
    constexpr int CV = RG::CV, N = RG::N, kChunks = S::V / CV, kStage = RG::template kStage<RES>;
    static_assert(S::V % CV == 0, "whole stages");
    extern __shared__ __align__(16) uint8_t sm[];
    uint8_t* book = sm;
    uint8_t* rbook = sm + kBook;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    uint8_t* ring = sm + kBook + (RES ? kRBook : 0) + warp * N * kStage;

    // the codebooks do not depend on the previous kernel (PDL; both calls are no-ops in a plain launch)
    gpu::pdl_trigger();
    for (int i = tid; i < kBook / 16; i += kWarps * 32) reinterpret_cast<uint4*>(book)[i] = reinterpret_cast<const uint4*>(a.book)[i];
    if constexpr (RES)
        for (int i = tid; i < kRBook / 16; i += kWarps * 32) reinterpret_cast<uint4*>(rbook)[i] = reinterpret_cast<const uint4*>(a.rbook)[i];
    gpu::pdl_wait();
    __syncthreads();

    // this warp's items: first, first + stride, ...; its stages in order are the items' chunks one after the other
    const int items = *a.nq * S::kGroups, first = blockIdx.x * kWarps + warp, stride = gridDim.x * kWarps;
    if (first >= items) return;
    const int total = ((items - 1 - first) / stride + 1) * kChunks;

    // the issue side: chunk ic of item ii is the next to load
    int ii = first, ic = 0, left = total, ir0 = 0;
    const uint8_t *iW = nullptr, *iR = nullptr;
    // The living rows of an item, read an item ahead: im the item being issued, in the one after it, fm the next to go to L2.
    constexpr bool kLive = kW1 && RG::TL && !RES;
    auto alive = [&](int it) -> uint32_t {
        return kLive && a.live && it < items ? __ldg(a.live + a.qt[it / S::kGroups].e * S::kGroups + it % S::kGroups) : 0xFFFFu;
    };
    uint32_t im = 0xFFFFu, in = alive(first), fm = alive(first + stride);
    // One commit group per call, empty past the last chunk, so cp_wait counts stages.
    auto issue = [&](int st) {
        if (left > 0) {
            if (ic == 0) {
                const int q = ii / S::kGroups, e = a.qt[q].e;
                ir0 = (ii - q * S::kGroups) * 16;
                iW = a.mats[4 * e + (kW1 ? 0 : 1)];
                iR = RES ? a.mats[4 * e + (kW1 ? 2 : 3)] : nullptr;
                if constexpr (kLive) im = in, in = alive(ii + stride);
            }
            uint8_t* lo = ring + st * kStage;
            uint8_t* hi = lo + RG::kLo * 16;
            uint8_t* rs = hi + RG::kHi * 16;
            constexpr int kLoP = RG::kLo / 16, kHiP = RG::kHi / 4, kResP = RG::kRes / 16;   // pieces per row
#pragma unroll
            for (int p = lane; p < 16 * kLoP; p += 32) {
                const int r = p / kLoP, k = p - kLoP * r;
                if (kLive && !(im >> r & 1u)) continue;   // a dead row's gain is 0: whatever codewords the ring holds will do
                cp16(lo + r * RG::kLo + 16 * k, iW + S::kLow + vec_off<S, RG::TL>(12, ir0, kLive ? piece_of(im, r) : r, ic * CV) + 16 * k);
            }
            if (lane < 16 * kHiP) {
                const int r = lane / kHiP, k = lane - kHiP * r;
                if (!kLive || (im >> r & 1u))
                    cp4(hi + r * RG::kHi + 4 * k, iW + S::kHigh + vec_off<S, RG::TL>(1, ir0, kLive ? piece_of(im, r) : r, ic * CV) + 4 * k);
            }
            if (RES && iR != nullptr) {
#pragma unroll
                for (int p = lane; p < 16 * kResP; p += 32) {
                    const int r = p / kResP, k = p - kResP * r;
                    cp16(rs + r * RG::kRes + 16 * k, iR + 128 + vec_off<S, RG::TL>(8, ir0, r, ic * CV) + 16 * k);
                }
            }
            --left;
            if (++ic == kChunks) ic = 0, ii += stride;
        }
        cp_commit();
    };

    if constexpr (RG::STREAM)
#pragma unroll
        for (int st = 0; st < N - 1; ++st) issue(st);

    // An item's columns: its tile, this lane's B rows (column nt 8 + g), and what its end needs: the gains of rows g and
    // g + 8 and, for this lane's two columns of each tile (nt 8 + 2 t, + 1), the pair (y by pair).
    // Loaded with the tile, ahead of their use: read one by one at the end they were a third of a large prompt's time.
    constexpr bool kPairs = O == Out::kY || O == Out::kY16;
    struct Cols {
        ExpertTile tile;
        int ncols;
        const uint8_t* xr[NT];
        uint32_t gn[2];
        int at[kPairs ? NT : 1][2];
    };
    auto open = [&](Cols& o, int it) {
        o.tile = a.qt[it / S::kGroups];
        o.ncols = min(o.tile.nend - o.tile.n0, 8 * NT);
        const uint16_t* gains = reinterpret_cast<const uint16_t*>(a.mats[4 * o.tile.e + (kW1 ? 0 : 1)] + 128) + (it % S::kGroups * 16 + g);
        o.gn[0] = __ldg(gains), o.gn[1] = __ldg(gains + 8);
        if constexpr (kPairs) {
#pragma unroll
            for (int i = 0; i < 2 * NT; ++i) {
                const int c = i / 2 * 8 + 2 * t + i % 2;
                o.at[i / 2][i % 2] = c < o.ncols ? __ldg(a.spair + (o.tile.base + o.tile.n0 + c)) : 0;
            }
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int c = nt * 8 + g;
            o.xr[nt] = nullptr;
            if (c < o.ncols) {
                const int slot = o.tile.base + o.tile.n0 + c;
                o.xr[nt] = reinterpret_cast<const uint8_t*>(a.x) + static_cast<size_t>(kW1 ? a.spair[slot] / kExpertsPerToken : slot) * (S::K * 2);
            }
        }
    };
    // Form 1: x in groups of HB blocks, one group computed while the next one loads (2 NT HB 16-byte registers).
    constexpr int kX = NT == 8 ? 2 : NT == 4 ? 4 : 8, HB = RG::STREAM ? (CV / 8 < kX ? CV / 8 : kX) : 1;
    static_assert(!RG::STREAM || (CV / 4) % (2 * HB) == 0, "an even number of groups per chunk");
    uint4 xb[2][NT][HB];
    auto loadx = [&](uint4(&d)[NT][HB], const Cols& o, int k) {   // the blocks from column k (a multiple of 32) on
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            if (nt && nt * 8 >= o.ncols) break;   // warp-uniform; the products skip these columns too
#pragma unroll
            for (int i = 0; i < HB; ++i)
                d[nt][i] = o.xr[nt] ? __ldg(reinterpret_cast<const uint4*>(o.xr[nt] + 2 * (k + 32 * i + 8 * t))) : uint4{};
        }
    };

    // Granules of the L2 prefetch: 128 vectors of an item's 16 rows for w2, a whole item for w1.
    constexpr int kG = kW1 ? S::V : 128, kGpi = S::V / kG, kCpg = kG / CV;
    static_assert(!RG::STREAM || (S::V % kG == 0 && kG % CV == 0), "whole granules");
    auto fetch = [&](int it, int gr) {   // granule gr, counted from item it on
        const int n = it + gr / kGpi * stride, j = gr % kGpi;
        if (n >= items) return;
        if constexpr (kLive) {   // an item is S::V / kU runs of 16 pieces: the living rows' lines of each
            const int nq = n / S::kGroups, t0 = (n - nq * S::kGroups) * 16;
            const uint8_t* w = a.mats[4 * a.qt[nq].e];
            constexpr int kRun = 16 * S::kU * 3 / 2, kRunLines = kRun / 128, kRuns = S::V / S::kU;
            const int bytes = __popc(fm) * (kRun / 16);
#pragma unroll
            for (int i = lane; i < kRuns * kRunLines; i += 32)
                if (i % kRunLines * 128 < bytes) ptx::prefetch_l2(w + S::kLow + vec_off<S, true>(12, t0, 0, i / kRunLines * S::kU) + i % kRunLines * 128, 128);
            if (lane == 0 && bytes) ptx::prefetch_l2(w + S::kHigh + vec_off<S, true>(1, t0, 0, 0), 2 * S::V);
            fm = alive(n + stride);
            return;
        }
        if (lane >= 16) return;
        const int nq = n / S::kGroups, e = a.qt[nq].e, r = (n - nq * S::kGroups) * 16 + lane;
        const uint8_t* w = a.mats[4 * e + (kW1 ? 0 : 1)];
        if constexpr (RG::TL) {   // a granule of 16 rows is one run in every region: 16 lanes, a sixteenth each
            const int t0 = r - lane;
            ptx::prefetch_l2(w + S::kLow + vec_off<S, true>(12, t0, 0, j * kG) + lane * (kG * 3 / 2), kG * 3 / 2);
            if (lane == 0) ptx::prefetch_l2(w + S::kHigh + vec_off<S, true>(1, t0, 0, j * kG), 2 * kG);
            if constexpr (RES)
                if (const uint8_t* v = a.mats[4 * e + (kW1 ? 2 : 3)]) ptx::prefetch_l2(v + 128 + vec_off<S, true>(8, t0, 0, j * kG) + lane * kG, kG);
            return;
        }
        ptx::prefetch_l2(w + S::kLow + static_cast<size_t>(r) * (S::V * 3 / 2) + j * (kG * 3 / 2), kG * 3 / 2);
        if constexpr (kW1) {
            if (lane == 0) ptx::prefetch_l2(w + S::kHigh + static_cast<size_t>(r) * (S::V / 8), 2 * S::V);   // the 16 rows
        } else {
            ptx::prefetch_l2(w + S::kHigh + static_cast<size_t>(r) * (S::V / 8) + j * (kG / 8), kG / 8);
        }
        if constexpr (RES)
            if (const uint8_t* v = a.mats[4 * e + (kW1 ? 2 : 3)]) ptx::prefetch_l2(v + 128 + static_cast<size_t>(r) * S::V + j * kG, kG);
    };
    Cols cur, nxt;
    open(cur, first);
    if constexpr (RG::STREAM) loadx(xb[0], cur, 0);

    int st = 0;   // the stage of the chunk being computed
    for (int it = first; it < items; it += stride) {
        if (it != first) {
            if constexpr (RG::STREAM) cur = nxt;
            else open(cur, it);
        }
        const ExpertTile tile = cur.tile;
        const int q = it / S::kGroups, r0 = (it - q * S::kGroups) * 16, ncols = cur.ncols;
        const bool res = RES && a.mats[4 * tile.e + (kW1 ? 2 : 3)] != nullptr;

        float acc[NT][4];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;

        for (int c = 0; c < kChunks; ++c) {
            if constexpr (RG::STREAM)
                if (c % kCpg == 0) fetch(it, c / kCpg + 1);
            // chunk c is in stage st and at most N - 1 younger groups are in flight behind it
            if constexpr (RG::STREAM) {
                issue(st == 0 ? N - 1 : st - 1);
            } else {
                if (c == 0) issue(st);
                if (c + 1 < kChunks) issue(st ^ 1);
                else cp_commit();
            }
            cp_wait<N - 1>();
            __syncwarp();
            const uint8_t* lo = ring + st * kStage;
            const uint8_t* hi = lo + RG::kLo * 16;
            const uint8_t* rs = hi + RG::kHi * 16;
            const uint32_t* hw = reinterpret_cast<const uint32_t*>(hi + g * RG::kHi);
            const uint32_t* hw8 = reinterpret_cast<const uint32_t*>(hi + (g + 8) * RG::kHi);
            // Form 1: the indices of 8 blocks (32 vectors) of rows g and g + 8, loaded whole by every lane (the 4 lanes of a
            // group share the addresses) and taken apart in registers: a byte load per index cost more than the products.
            Idx32<RES> ix[2];
            auto load8 = [&](int b) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int r = g + 8 * i, v = b >> 3;
                    const uint4* p12 = reinterpret_cast<const uint4*>(lo + r * RG::kLo + 48 * v);
#pragma unroll
                    for (int k = 0; k < 3; ++k) {
                        const uint4 u = p12[k];
                        ix[i].w[4 * k] = u.x, ix[i].w[4 * k + 1] = u.y, ix[i].w[4 * k + 2] = u.z, ix[i].w[4 * k + 3] = u.w;
                    }
                    ix[i].hi = (i ? hw8 : hw)[v] >> t;
                    if constexpr (RES)
                        if (res) {
                            const uint4* p8 = reinterpret_cast<const uint4*>(rs + r * RG::kRes + 32 * v);
#pragma unroll
                            for (int k = 0; k < 2; ++k) {
                                const uint4 u = p8[k];
                                ix[i].r[4 * k] = u.x, ix[i].r[4 * k + 1] = u.y, ix[i].r[4 * k + 2] = u.z, ix[i].r[4 * k + 3] = u.w;
                            }
                        }
                }
            };
            // Block b of the chunk; xof(nt): this lane's 8 values of column nt.
            auto block = [&](int b, auto xof) {
                [[maybe_unused]] const int jl = 4 * b + t;
                uint32_t o0, o8;   // byte offsets in the codebook
                if constexpr (RG::STREAM) {
                    if ((b & 7) == 0) load8(b);
                    o0 = ix[0].off13(b & 7, t), o8 = ix[1].off13(b & 7, t);
                } else {
                    o0 = index13(lo + g * RG::kLo, hw[b >> 3], jl) * 8, o8 = index13(lo + (g + 8) * RG::kLo, hw8[b >> 3], jl) * 8;
                }
                uint2 w0 = *reinterpret_cast<const uint2*>(book + o0);
                uint2 w8 = *reinterpret_cast<const uint2*>(book + o8);
                uint32_t f0[4] = {ptx::e4m3x2_to_f16x2(w0.x), ptx::e4m3x2_to_f16x2(w0.x >> 16), ptx::e4m3x2_to_f16x2(w0.y),
                                  ptx::e4m3x2_to_f16x2(w0.y >> 16)};
                uint32_t f8[4] = {ptx::e4m3x2_to_f16x2(w8.x), ptx::e4m3x2_to_f16x2(w8.x >> 16), ptx::e4m3x2_to_f16x2(w8.y),
                                  ptx::e4m3x2_to_f16x2(w8.y >> 16)};
                if (res) {
                    uint32_t q0, q8;
                    if constexpr (RG::STREAM && RES) q0 = ix[0].off8(b & 7, t), q8 = ix[1].off8(b & 7, t);
                    else q0 = rs[g * RG::kRes + jl] * 8, q8 = rs[(g + 8) * RG::kRes + jl] * 8;
                    const uint2 r0v = *reinterpret_cast<const uint2*>(rbook + q0);
                    const uint2 r8v = *reinterpret_cast<const uint2*>(rbook + q8);
                    f0[0] = hadd2(f0[0], ptx::e4m3x2_to_f16x2(r0v.x)), f0[1] = hadd2(f0[1], ptx::e4m3x2_to_f16x2(r0v.x >> 16));
                    f0[2] = hadd2(f0[2], ptx::e4m3x2_to_f16x2(r0v.y)), f0[3] = hadd2(f0[3], ptx::e4m3x2_to_f16x2(r0v.y >> 16));
                    f8[0] = hadd2(f8[0], ptx::e4m3x2_to_f16x2(r8v.x)), f8[1] = hadd2(f8[1], ptx::e4m3x2_to_f16x2(r8v.x >> 16));
                    f8[2] = hadd2(f8[2], ptx::e4m3x2_to_f16x2(r8v.y)), f8[3] = hadd2(f8[3], ptx::e4m3x2_to_f16x2(r8v.y >> 16));
                }
                const uint32_t A0[4] = {f0[0], f8[0], f0[1], f8[1]};   // step 0: bytes 0-1, 2-3
                const uint32_t A1[4] = {f0[2], f8[2], f0[3], f8[3]};   // step 1: bytes 4-5, 6-7
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    if (nt && nt * 8 >= ncols) break;   // warp-uniform
                    const uint4 xv = xof(nt);
                    const uint32_t B0[2] = {xv.x, xv.y}, B1[2] = {xv.z, xv.w};
                    ptx::mma_f16(acc[nt], A0, B0);
                    ptx::mma_f16(acc[nt], A1, B1);
                }
            };
            if constexpr (RG::STREAM) {
                for (int p = 0; p < CV / 4; p += 2 * HB) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int nb = p + (h + 1) * HB;   // the group after this one: here, in the next chunk or item
                        if (nb < CV / 4 || c + 1 < kChunks) {
                            loadx(xb[h ^ 1], cur, 8 * CV * c + 32 * nb);
                        } else if (it + stride < items) {
                            open(nxt, it + stride);
                            loadx(xb[h ^ 1], nxt, 0);
                        }
#pragma unroll
                        for (int i = 0; i < HB; ++i) block(p + h * HB + i, [&](int nt) { return xb[h][nt][i]; });
                    }
                }
            } else {
#pragma unroll 2
                for (int b = 0; b < CV / 4; ++b)
                    block(b, [&](int nt) {
                        return cur.xr[nt] ? __ldg(reinterpret_cast<const uint4*>(cur.xr[nt] + 16 * (c * CV + 4 * b + t))) : uint4{};
                    });
            }
            __syncwarp();   // every lane is done with the stage: the next issue overwrites it
            if (++st == N) st = 0;
        }

        const float gn0 = __half2float(__ushort_as_half(static_cast<uint16_t>(cur.gn[0])));
        const float gn8 = __half2float(__ushort_as_half(static_cast<uint16_t>(cur.gn[1])));
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int col = nt * 8 + 2 * t + (e & 1);
                if (col >= ncols) continue;
                const int row = r0 + g + (e >> 1) * 8;
                [[maybe_unused]] const int slot = tile.base + tile.n0 + col;
                const float v = acc[nt][e] * (e >> 1 ? gn8 : gn0);
                if constexpr (O == Out::kAct) {
                    static_cast<uint16_t*>(a.y)[static_cast<size_t>(slot) * S::M + row] = act::to_h(act::sqrelu(v));
                } else if constexpr (O == Out::kAct2) {
                    const float h = act::sqrelu(v);
                    const uint32_t hi = ptx::f32_to_e4m3(h);
                    const uint32_t lo = ptx::f32_to_e4m3((h - __half2float(__ushort_as_half(static_cast<uint16_t>(ptx::e4m3x2_to_f16x2(hi))))) * (1.f / kVqHLo));
                    uint8_t* p = static_cast<uint8_t*>(a.y) + static_cast<size_t>(slot) * (2 * S::M) + 2 * (row & ~7) + (row & 7);
                    p[0] = static_cast<uint8_t>(hi), p[8] = static_cast<uint8_t>(lo);
                } else if constexpr (O == Out::kRaw) {
                    static_cast<float*>(a.y)[static_cast<size_t>(slot) * S::M + row] = v;
                } else if constexpr (O == Out::kY) {
                    static_cast<float*>(a.y)[static_cast<size_t>(cur.at[nt][e & 1]) * S::M + row] = v;
                } else {
                    static_cast<uint16_t*>(a.y)[static_cast<size_t>(cur.at[nt][e & 1]) * S::M + row] = act::to_bf(v);
                }
            }
        }
    }
}

// ---- The FP8 form (vq_moe.h) ----

// The regions of a w2 matrix in this order: per vector, M / 16 groups of 16 rows. A group's low bits are 24 bytes: for rows
// g and g + 8 (g 0..7) the pair low12 | low12' << 12, its low halves in 8 u16, then its top bytes; its high bits one u16.
struct ByVec {
    using S = Shape<false>;
    static constexpr int M = S::M, kLo = M * 3 / 2, kHi = M / 8;   // bytes per vector
    static_assert(kLo % 16 == 0 && M % 128 == 0);
};
// 8 x the 13-bit indices of rows g and g + 8, from a group's low bytes and its high bits.
__device__ __forceinline__ void pair_off(const uint8_t* lo, uint32_t hi, int g, uint32_t& o0, uint32_t& o8) {
    const uint32_t p = reinterpret_cast<const uint16_t*>(lo)[g] | static_cast<uint32_t>(lo[16 + g]) << 16;
    hi >>= g;
    o0 = (p & 0xFFFu) << 3 | (hi & 1u) << 15, o8 = p >> 12 << 3 | (hi >> 8 & 1u) << 15;
}
__device__ __forceinline__ void cp8(void* dst, const void* src) {
    const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(d), "l"(src) : "memory");
}


// The packed order of 8 columns' K values: two blocks (64 k) after two blocks, in them 16 bytes per lane (column c, vectors
// t of both blocks). The byte of value k of column c.
__host__ __device__ __forceinline__ size_t pack_at(int c, int k) { return static_cast<size_t>(k >> 6) * 512 + (c * 4 + (k >> 3 & 3)) * 16 + (k >> 5 & 1) * 8 + (k & 7); }
// The first group of expert e's columns, whose slots start at `base`: groups of different experts never meet, and there are
// at most (pairs + 7 kExperts) / 8 of them.
__device__ __forceinline__ int pack_group(const ExpertTile& t) { return (t.base + 7 * t.e) / 8 + t.n0 / 8; }

// relu(16 tanh(v / 16))^2 in the FP8 form's units: a rational tanh, off by less than 1e-4 of the value (E4M3 rounds at 6e-2).
__device__ __forceinline__ float sqrelu8(float v) {
    const float x = fminf(fmaxf(v * (1.f / 16.f), 0.f), 4.6f), z = x * x;
    const float t = 16.f * x * (135135.f + z * (17325.f + z * (378.f + z))) * __frcp_rn(135135.f + z * (62370.f + z * (3150.f + z * 28.f)));
    return t * t * (1.f / kVqH8Unit);
}

// Its kernel (tile order, no residuals): a codeword's 8 bytes are lane (g, t)'s A fragment of an m16n8k32 product as they lie
// in the book (bytes 0-3: k 4 t .., bytes 4-7: k 16 + 4 t ..), one product per block instead of two and no conversion.
// The products are not what a large prompt waits for: x is, 28 GB of it per matrix at 4,096 rows if every warp reads its
// own. A block's 8 warps take 128 rows of one column tile, so they need the same x: one copy streams through shared memory
// beside the warps' weight rings, a chunk of CV vectors computed while the next one loads, all warps in step.
// 4,096 rows on GB10, ms per layer: f16 51; this form with vq_kernel's own loads 43; 29 so.
struct Ring8 {
    static constexpr int CV = 32, kLo = CV * 3 / 2, kHi = CV / 8;   // bytes per row and stage
    static constexpr int kW = 16 * (kLo + kHi), kX = kGroupCols * CV * 8;   // a warp's weights, the block's x: per stage
    static constexpr int kBLo = 192, kBHi = 16;   // BV: bytes per vector
    static_assert(CV * (kBLo + kBHi) == kWarps * kW);
    static constexpr int kWAt = kBook, kXAt = kWAt + 2 * kWarps * kW, kGAt = kXAt + 2 * kX, kSmem = kGAt + kWarps * kGather;
    static_assert(kSmem <= 99 * 1024, "GB10's shared memory per block");
};

// BV: w2 by vectors (ByVec): the block's 128 rows of a chunk come as one piece, 208 bytes per vector.
template <bool kW1, Out O, bool BV>
__global__ void __launch_bounds__(kWarps * 32, 1) vq8_kernel(const Args<kW1, O> a) {
    using S = Shape<kW1>;
    using R = Ring8;
    constexpr int CV = R::CV, kChunks = S::V / CV, NT = kGroupCols / 8, kXG = CV * 64;   // kXG: a chunk of a group of 8 columns
    static_assert(S::V % CV == 0 && S::kGroups % kWarps == 0 && (O == Out::kAct8 || O == Out::kY16));
    extern __shared__ __align__(16) uint8_t sm[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    gpu::pdl_trigger();
    for (int i = tid; i < kBook / 16; i += kWarps * 32) reinterpret_cast<uint4*>(sm)[i] = reinterpret_cast<const uint4*>(a.book)[i];
    gpu::pdl_wait();
    uint8_t* gather = sm + R::kGAt + warp * kGather;

    constexpr int kPer = S::kGroups / kWarps;   // block passes per tile
    const int passes = *a.nq * kPer, first = blockIdx.x, stride = gridDim.x;
    if (first >= passes) return;

    struct Pass {
        ExpertTile tile;
        int ncols, r0;
        const uint8_t *w, *x;
        uint32_t live;
        uint32_t gn[2];
        int at[NT][2];   // the pairs of this lane's columns (y by pair) or their units' bits
    };
    auto open = [&](Pass& o, int p) {
        o.tile = a.qt[p / kPer];
        o.ncols = min(o.tile.nend - o.tile.n0, kGroupCols);
        o.r0 = (p % kPer * kWarps + warp) * 16;
        o.w = a.mats[4 * o.tile.e + (kW1 ? 0 : 1)];
        o.live = kW1 && a.live ? __ldg(a.live + o.tile.e * S::kGroups + o.r0 / 16) : 0xFFFFu;
        o.x = reinterpret_cast<const uint8_t*>(a.x) + static_cast<size_t>(pack_group(o.tile)) * (8 * S::K);
        const uint16_t* gains = reinterpret_cast<const uint16_t*>(o.w + 128) + (o.r0 + g);
        o.gn[0] = __ldg(gains), o.gn[1] = __ldg(gains + 8);
#pragma unroll
        for (int i = 0; i < 2 * NT; ++i) {
            const int c = i / 2 * 8 + 2 * t + i % 2;
            o.at[i / 2][i % 2] = c < o.ncols ? __ldg(a.spair + (o.tile.base + o.tile.n0 + c)) : 0;
        }
        if constexpr (kW1)
#pragma unroll
            for (int i = 0; i < 2 * NT; ++i) o.at[i / 2][i % 2] = __float_as_int(__ldg(a.xu + o.at[i / 2][i % 2] / kExpertsPerToken));
    };
    auto issue = [&](const Pass& o, int c, int st) {
        if constexpr (BV) {
            constexpr int kP = R::kBLo / 16;
            uint8_t* lo = sm + R::kWAt + st * (kWarps * R::kW);
            const int b0 = o.r0 - warp * 16;   // the block's rows
#pragma unroll
            for (int p = tid; p < CV * kP; p += kWarps * 32)
                cp16(lo + p * 16, o.w + S::kLow + static_cast<size_t>(c * CV + p / kP) * ByVec::kLo + b0 * 3 / 2 + p % kP * 16);
            if (tid >= kWarps * 32 - CV) {   // threads with one piece so far
                const int i = kWarps * 32 - 1 - tid;
                cp16(lo + CV * R::kBLo + i * R::kBHi, o.w + S::kHigh + static_cast<size_t>(c * CV + i) * ByVec::kHi + b0 / 8);
            }
        } else {
            uint8_t* lo = sm + R::kWAt + (2 * warp + st) * R::kW;
            uint8_t* hi = lo + R::kLo * 16;
            constexpr int kLoP = R::kLo / 16;
#pragma unroll
            for (int p = lane; p < 16 * kLoP; p += 32) {
                const int r = p / kLoP, k = p - kLoP * r;
                if (o.live >> r & 1u) cp16(lo + r * R::kLo + 16 * k, o.w + S::kLow + vec_off<S, true>(12, o.r0, piece_of(o.live, r), c * CV) + 16 * k);
            }
            if (lane < 16 && (o.live >> lane & 1u)) cp4(hi + lane * R::kHi, o.w + S::kHigh + vec_off<S, true>(1, o.r0, piece_of(o.live, lane), c * CV));
        }
        for (int p = tid; p < (o.ncols + 7) / 8 * (kXG / 16); p += kWarps * 32) {
            const int nt = p / (kXG / 16), k = p % (kXG / 16);
            cp16(sm + R::kXAt + st * R::kX + p * 16, o.x + static_cast<size_t>(nt) * (8 * S::K) + static_cast<size_t>(c) * kXG + 16 * k);
        }
    };
    // Weights to L2 a granule ahead of the ring: 128 vectors of the 16 rows for w2, a whole pass for w1.
    constexpr int kG = kW1 ? S::V : 128, kGpi = S::V / kG, kCpg = kG / CV;
    // x's lines too: the passes of a tile start together, and its first reads would wait for memory in every one of them.
    auto fetch = [&](int p, int gr) {
        const int n = p + gr / kGpi * stride, j = gr % kGpi;
        if (n >= passes) return;
        const ExpertTile tile = a.qt[n / kPer];
        constexpr int kXL = kG * 64 / 128;   // lines of a granule of a group of 8 columns
        const uint8_t* x = reinterpret_cast<const uint8_t*>(a.x) + static_cast<size_t>(pack_group(tile)) * (8 * S::K);
        for (int l = tid; l < (min(tile.nend - tile.n0, kGroupCols) + 7) / 8 * kXL; l += kWarps * 32)
            ptx::prefetch_l2(x + static_cast<size_t>(l / kXL) * (8 * S::K) + static_cast<size_t>(j) * (kG * 64) + l % kXL * 128, 128);
        const uint8_t* w = a.mats[4 * tile.e + (kW1 ? 0 : 1)];
        if constexpr (BV) {
            const int v = j * kG + tid % kG, b0 = n % kPer * kWarps * 16;
            if (tid < kG) ptx::prefetch_l2(w + S::kLow + static_cast<size_t>(v) * ByVec::kLo + b0 * 3 / 2, R::kBLo);
            else if (tid < 2 * kG) ptx::prefetch_l2(w + S::kHigh + static_cast<size_t>(v) * ByVec::kHi + b0 / 8, R::kBHi);
            return;
        }
        if (lane >= 16) return;
        const int r0 = (n % kPer * kWarps + warp) * 16;
        if constexpr (kW1) {
            const int at = lane * (kG * 3 / 2), run = 16 * S::kU * 3 / 2;   // the living rows' part of a run (vq_pack_w1)
            const uint32_t m = a.live ? __ldg(a.live + tile.e * S::kGroups + r0 / 16) : 0xFFFFu;
            if (at % run < __popc(m) * (run / 16)) ptx::prefetch_l2(w + S::kLow + vec_off<S, true>(12, r0, 0, j * kG) + at, kG * 3 / 2);
        } else {
            ptx::prefetch_l2(w + S::kLow + vec_off<S, true>(12, r0, 0, j * kG) + lane * (kG * 3 / 2), kG * 3 / 2);
        }
        if (lane == 0) ptx::prefetch_l2(w + S::kHigh + vec_off<S, true>(1, r0, 0, j * kG), 2 * kG);
    };

    Pass cur, nxt;
    open(cur, first);
    issue(cur, 0, 0);
    int st = 0;
    for (int p = first; p < passes; p += stride) {
        if (p != first) cur = nxt;
        const int ncols = cur.ncols;
        float acc[NT][4];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
        for (int c = 0; c < kChunks; ++c) {
            if (c % kCpg == 0) fetch(p, c / kCpg + 1);
            cp_commit();
            cp_wait<0>();
            __syncthreads();   // chunk c is there for every warp, and every warp is done with the chunk before it
            if (c + 1 < kChunks) {
                issue(cur, c + 1, st ^ 1);
            } else if (p + stride < passes) {
                open(nxt, p + stride);
                issue(nxt, 0, st ^ 1);
            }
            const uint8_t* lo = sm + R::kWAt + (2 * warp + st) * R::kW;
            const uint8_t* hi = lo + R::kLo * 16;
            const uint4* xs = reinterpret_cast<const uint4*>(sm + R::kXAt + st * R::kX);
            auto compute = [&](auto groups) {   // straight-line code for each number of column groups
            constexpr int G = decltype(groups)::value;
            Idx32<false> ix[2];
#pragma unroll
            for (int i = 0; i < (BV ? 0 : 2); ++i) {
                const int r = g + 8 * i;
#pragma unroll
                for (int k = 0; k < 3; ++k) {
                    const uint4 u = reinterpret_cast<const uint4*>(lo + r * R::kLo)[k];
                    ix[i].w[4 * k] = u.x, ix[i].w[4 * k + 1] = u.y, ix[i].w[4 * k + 2] = u.z, ix[i].w[4 * k + 3] = u.w;
                }
                ix[i].hi = *reinterpret_cast<const uint32_t*>(hi + r * R::kHi) >> t;
            }
#pragma unroll
            for (int u = 0; u < CV / 8; ++u) {   // two blocks of 32 columns
                uint32_t o[4];   // rows g and g + 8 of the first block, then of the second
                if constexpr (BV) {
                    const uint8_t* bl = sm + R::kWAt + st * (kWarps * R::kW);
#pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        const int i = 4 * (2 * u + k) + t;
                        pair_off(bl + i * R::kBLo + warp * 24, reinterpret_cast<const uint16_t*>(bl + CV * R::kBLo + i * R::kBHi)[warp], g, o[2 * k], o[2 * k + 1]);
                    }
                } else {
                    o[0] = ix[0].off13(2 * u, t), o[1] = ix[1].off13(2 * u, t), o[2] = ix[0].off13(2 * u + 1, t), o[3] = ix[1].off13(2 * u + 1, t);
                }
                const uint2 w0 = *reinterpret_cast<const uint2*>(sm + o[0]), w8 = *reinterpret_cast<const uint2*>(sm + o[1]);
                const uint2 v0 = *reinterpret_cast<const uint2*>(sm + o[2]), v8 = *reinterpret_cast<const uint2*>(sm + o[3]);
                const uint32_t A[4] = {w0.x, w8.x, w0.y, w8.y}, A2[4] = {v0.x, v8.x, v0.y, v8.y};
#pragma unroll
                for (int nt = 0; nt < G; ++nt) {
                    const uint4 xv = xs[nt * (kXG / 16) + u * 32 + lane];
                    const uint32_t B[2] = {xv.x, xv.y}, B2[2] = {xv.z, xv.w};
                    ptx::mma_e4m3(acc[nt], A, B);
                    ptx::mma_e4m3(acc[nt], A2, B2);
                }
            }
            };
            if (ncols > 24) compute(std::integral_constant<int, 4>{});
            else if (ncols > 16) compute(std::integral_constant<int, 3>{});
            else if (ncols > 8) compute(std::integral_constant<int, 2>{});
            else compute(std::integral_constant<int, 1>{});
            st ^= 1;
        }
        const float gn0 = __half2float(__ushort_as_half(static_cast<uint16_t>(cur.gn[0]))), gn8 = __half2float(__ushort_as_half(static_cast<uint16_t>(cur.gn[1])));
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            if (nt * 8 >= ncols) break;
            const float u0 = kW1 ? __int_as_float(cur.at[nt][0]) : kVqH8Unit, u1 = kW1 ? __int_as_float(cur.at[nt][1]) : kVqH8Unit;
            const float v[4] = {acc[nt][0] * gn0 * u0, acc[nt][1] * gn0 * u1, acc[nt][2] * gn8 * u0, acc[nt][3] * gn8 * u1};
            if constexpr (O == Out::kAct8) {
#pragma unroll
                for (int e = 0; e < 4; ++e) gather[(2 * t + (e & 1)) * 16 + (e >> 1) * 8 + g] = static_cast<uint8_t>(ptx::f32_to_e4m3(sqrelu8(v[e])));
                __syncwarp();
                if (lane < 16)   // the tile's last columns are its own padding
                    *reinterpret_cast<uint2*>(static_cast<uint8_t*>(a.y) + static_cast<size_t>(pack_group(cur.tile) + nt) * (8 * S::M) + pack_at(lane >> 1, cur.r0 + (lane & 1) * 8)) =
                        reinterpret_cast<const uint2*>(gather)[lane];
                __syncwarp();
            } else {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    auto* w = reinterpret_cast<uint16_t*>(gather);
                    w[2 * t * 8 + g] = act::to_bf(v[2 * i]), w[(2 * t + 1) * 8 + g] = act::to_bf(v[2 * i + 1]);
                    __syncwarp();
                    if (const int col = 2 * t + g; g < 2 && nt * 8 + col < ncols)
                        *reinterpret_cast<uint4*>(static_cast<uint16_t*>(a.y) + static_cast<size_t>(cur.at[nt][g & 1]) * S::M + cur.r0 + 8 * i) = reinterpret_cast<const uint4*>(gather)[col];
                    __syncwarp();
                }
            }
        }
    }
}

// The FP8 form's w1 input: a row's unit is the smallest power of two that puts its largest value inside E4M3 (448).
__global__ void x8_kernel(const float* x, int n, uint8_t* xq, float* xu) {
    constexpr int kT = 192, kV = kLatent / kT;   // one row per CTA
    static_assert(kLatent % kT == 0 && kV % 4 == 0, "whole words per thread");
    __shared__ float wm[kT / 32];
    const float* p = x + static_cast<size_t>(blockIdx.x) * kLatent + threadIdx.x * kV;
    float v[kV], m = 0.f;
#pragma unroll
    for (int i = 0; i < kV; ++i) v[i] = p[i], m = fmaxf(m, fabsf(v[i]));
#pragma unroll
    for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, d));
    if ((threadIdx.x & 31) == 0) wm[threadIdx.x >> 5] = m;
    __syncthreads();
    m = 0.f;
#pragma unroll
    for (int i = 0; i < kT / 32; ++i) m = fmaxf(m, wm[i]);
    const float unit = m > 0.f ? act::pow2_at_least(m * (1.f / 448.f)) : 1.f, inv = 1.f / unit;
    if (threadIdx.x == 0) xu[blockIdx.x] = unit;
    auto* q = reinterpret_cast<uint32_t*>(xq + static_cast<size_t>(blockIdx.x) * kLatent + threadIdx.x * kV);
#pragma unroll
    for (int i = 0; i < kV; i += 4)
        q[i / 4] = ptx::f32_to_e4m3(v[i] * inv) | ptx::f32_to_e4m3(v[i + 1] * inv) << 8 | ptx::f32_to_e4m3(v[i + 2] * inv) << 16 |
                   ptx::f32_to_e4m3(v[i + 3] * inv) << 24;
}

// xq's rows by the grouping's slots into packed groups: a CTA per column tile.
__global__ void x8_pack_kernel(const uint8_t* xq, const ExpertTile* qt, const int* nq, const int32_t* spair, uint8_t* xp) {
    if (static_cast<int>(blockIdx.x) >= *nq) return;
    const ExpertTile t = qt[blockIdx.x];
    const int n = min(t.nend - t.n0, kGroupCols), grp = pack_group(t);
    for (int i = threadIdx.x; i < n * (kLatent / 8); i += blockDim.x) {
        const int c = i / (kLatent / 8), k = i % (kLatent / 8) * 8;
        *reinterpret_cast<uint2*>(xp + static_cast<size_t>(grp + c / 8) * (8 * kLatent) + pack_at(c & 7, k)) =
            *reinterpret_cast<const uint2*>(xq + static_cast<size_t>(spair[t.base + t.n0 + c] / kExpertsPerToken) * kLatent + k);
    }
}

// Which vectors of a pair's h count. An energy's bin is its distance below the total in half octaves; the bins from the
// weakest on are dropped while their sum stays within eps. Integer sums: the same choice whatever order the threads add in.
struct Keep {
    static constexpr int kBins = 64, kV = kExpertHidden / 8;
    __device__ static float energy(const uint4 u) {   // of 8 values in two planes: the first says enough
        const uint32_t w[4] = {ptx::e4m3x2_to_f16x2(u.x), ptx::e4m3x2_to_f16x2(u.x >> 16), ptx::e4m3x2_to_f16x2(u.y), ptx::e4m3x2_to_f16x2(u.y >> 16)};
        float e = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&w[i]));
            e += v.x * v.x + v.y * v.y;
        }
        return e;
    }
    // The bin of energy e (> 0) in a total E: 0 the strongest.
    __device__ static int bin(float e, float E) {
        const float q = E / e;   // >= 1 but for rounding
        const uint32_t b = __float_as_uint(q * q);
        return min(max(static_cast<int>(b >> 23) - 127, 0), kBins - 1);
    }
};

// ---- w2 by vectors (vq_by_vector) ----

// Decode's w2: per pair only the vectors where its h is not zero (after `trim`). A unit is 64 rows of one pair; one token's
// 10 pairs are 240 units on 48 SMs: 5 each, no SM waits for another. The block lists the pair's vectors, then streams them, 64 a stage
// (6,656 bytes of indices, 1,024 of h: two copies per thread), through a ring that runs on into its next units. Warps 0-3 take 16
// rows each on the first half of every stage, warps 4-7 the same rows on the second half; the two sums meet at the end.
// The list, and with it every bit of y, depends on the pair's own h only.
struct RingV {
    static constexpr int CV = 64, N = 4, kRows = 64;
    static constexpr int kLo = kRows * 3 / 2, kHi = kRows / 8;   // bytes per vector
    static constexpr int kHiAt = CV * kLo, kXAt = kHiAt + CV * kHi, kStage = kXAt + CV * 16;
    static constexpr int kWords = (Keep::kV + 31) / 32;
    static constexpr int kListAt = kBook + N * kStage, kWordAt = kListAt + (Keep::kV * 2 + 15) / 16 * 16, kSumAt = kWordAt + (kWords + 3) / 4 * 16,
                         kHistAt = kSumAt + kRows * 4, kPartAt = kHistAt + Keep::kBins * 4, kSmem = kPartAt + kWarps * 4;
    static_assert(kSmem <= 99 * 1024, "GB10's shared memory per block");
    static_assert(CV * (kLo / 16 + 2) % (kWarps * 32) == 0, "every thread copies the same number of pieces");
};

template <Out O>
__global__ void __launch_bounds__(kWarps * 32, 1) w2v_kernel(const uint8_t* book, const uint8_t* const* mats, const int32_t* sexp, const int32_t* spair,
                                                              int npairs, const uint16_t* h, void* y, float trim) {
    using R = RingV;
    using S = Shape<false>;
    constexpr int CV = R::CV, N = R::N, kPer = S::M / R::kRows, kT = kWarps * 32, kHv = (Keep::kV + kT - 1) / kT;
    static_assert(O == Out::kY || O == Out::kY16);
    extern __shared__ __align__(16) uint8_t sm[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    auto* list = reinterpret_cast<uint16_t*>(sm + R::kListAt);
    auto* words = reinterpret_cast<uint32_t*>(sm + R::kWordAt);
    auto* sums = reinterpret_cast<float*>(sm + R::kSumAt);
    auto* hist = reinterpret_cast<uint32_t*>(sm + R::kHistAt);
    auto* part = reinterpret_cast<float*>(sm + R::kPartAt);
    gpu::pdl_trigger();
    for (int i = tid; i < kBook / 16; i += kT) reinterpret_cast<uint4*>(sm)[i] = reinterpret_cast<const uint4*>(book)[i];
    gpu::pdl_wait();
    const int units = npairs * kPer, stride = gridDim.x;
    int cu = blockIdx.x;   // the unit being computed
    if (cu >= units) return;

    // the issue side: unit iu, the next of its vectors at list[ip], n of them
    int iu = cu - stride, ip = 0, n = 0;
    const uint8_t* iw = nullptr;
    const uint4* ih = nullptr;
    uint32_t last = 0;   // bit st: stage st is its unit's last
    uint4 hv[kHv];       // the next unit's h, this thread's vectors tid + 256 i
    auto look = [&](int u) {
        const auto* p = reinterpret_cast<const uint4*>(h + static_cast<size_t>(u / kPer) * kExpertHidden);
#pragma unroll
        for (int i = 0; i < kHv; ++i) hv[i] = u < units && tid + i * kT < Keep::kV ? __ldg(p + tid + i * kT) : uint4{};
    };
    auto build = [&] {   // the list of the unit look() read; every thread comes here together
        bool on[kHv];
        if (trim > 0.f) {
            float e[kHv], sum = 0.f;
            if (tid < Keep::kBins) hist[tid] = 0;
#pragma unroll
            for (int i = 0; i < kHv; ++i) e[i] = Keep::energy(hv[i]), sum += e[i];
#pragma unroll
            for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, d);
            if (lane == 0) part[warp] = sum;
            __syncthreads();
            float E = 0.f;
#pragma unroll
            for (int i = 0; i < kWarps; ++i) E += part[i];
#pragma unroll
            for (int i = 0; i < kHv; ++i)
                if (e[i] > 0.f) atomicAdd(&hist[Keep::bin(e[i], E)], static_cast<uint32_t>(e[i] / E * 0x1p30f) + 1u);
            __syncthreads();
            int keep = Keep::kBins;   // bins keep .. are dropped
            for (uint64_t s = 0; keep > 0 && (s += hist[keep - 1]) <= static_cast<uint64_t>(trim * 0x1p30f); --keep) {}
#pragma unroll
            for (int i = 0; i < kHv; ++i) on[i] = e[i] > 0.f && Keep::bin(e[i], E) < keep;
        } else {
#pragma unroll
            for (int i = 0; i < kHv; ++i) on[i] = ((hv[i].x | hv[i].y | hv[i].z | hv[i].w) & 0x7F7F7F7Fu) != 0;
        }
#pragma unroll
        for (int i = 0; i < kHv; ++i) {
            const uint32_t m = __ballot_sync(0xFFFFFFFFu, on[i]);
            if (const int k = warp + kWarps * i; lane == 0 && k < R::kWords) words[k] = m;
        }
        __syncthreads();
        int at = 0;
#pragma unroll
        for (int k = 0; k < R::kWords; ++k) {
            const uint32_t m = words[k];
            if (k % kWarps == warp && on[k / kWarps]) list[at + __popc(m & ((1u << lane) - 1u))] = static_cast<uint16_t>(32 * k + lane);
            at += __popc(m);
        }
        n = at;
        __syncthreads();
    };
    // Fills stage st: one commit group per call, empty past the last unit, so cp_wait counts stages.
    auto issue = [&](int st) {
        if (ip >= n && iu < units) {
            iu += stride;
            if (iu < units) {
                build();
                look(iu + stride);
                const int slot = iu / kPer, r0 = iu % kPer * R::kRows;
                iw = mats[4 * __ldg(sexp + slot) + 1] + S::kLow + r0 * 3 / 2;
                ih = reinterpret_cast<const uint4*>(h + static_cast<size_t>(slot) * kExpertHidden);
                ip = 0;
            }
        }
        if (iu < units) {
            constexpr int kP = R::kLo / 16;
            uint8_t* d = sm + kBook + st * R::kStage;
            const int r0 = iu % kPer * R::kRows;
#pragma unroll
            for (int p = tid; p < CV * (kP + 2); p += kT) {   // warp-uniform: which kind of piece
                const int i = p < CV * kP ? p / kP : p % CV, k = p - kP * i;
                const int v = ip + i < n ? list[ip + i] : -1;
                if (p < CV * kP) {
                    if (v >= 0) cp16(d + i * R::kLo + 16 * k, iw + static_cast<size_t>(v) * ByVec::kLo + 16 * k);
                } else if (p < CV * (kP + 1)) {
                    if (v >= 0) cp8(d + R::kHiAt + i * R::kHi, iw - r0 * 3 / 2 + (S::kHigh - S::kLow) + static_cast<size_t>(v) * ByVec::kHi + r0 / 8);
                } else {
                    auto* x = reinterpret_cast<uint4*>(d + R::kXAt) + i;
                    if (v >= 0) cp16(x, ih + v);
                    else *x = uint4{};   // its indices are whatever the stage held: codewords times zero
                }
            }
            ip += CV;
            last = ip >= n ? last | 1u << st : last & ~(1u << st);
        }
        cp_commit();
    };

    look(cu);
#pragma unroll 1
    for (int st = 0; st < N - 1; ++st) issue(st);
    int st = 0;
    for (; cu < units; cu += stride) {
        const int slot = cu / kPer, r0 = cu % kPer * R::kRows, wr = (warp & 3) * 16;   // wr: the warp's rows in the unit
        const auto* gains = reinterpret_cast<const uint16_t*>(mats[4 * __ldg(sexp + slot) + 1] + 128) + (r0 + wr + g);
        const uint32_t gn0 = __ldg(gains), gn8 = __ldg(gains + 8);
        const int pair = __ldg(spair + slot);
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (bool more = true; more;) {
            cp_wait<N - 2>();
            __syncthreads();   // the stage is there for every warp, and every warp is done with the one before it
            more = !(last >> st & 1u);
            issue(st == 0 ? N - 1 : st - 1);
            const uint8_t* d = sm + kBook + st * R::kStage;
#pragma unroll
            for (int b = 0; b < CV / 8; ++b) {
                const int i = 4 * (b + (warp >> 2) * (CV / 8)) + t;
                uint32_t o0, o8;
                pair_off(d + i * R::kLo + (warp & 3) * 24, reinterpret_cast<const uint16_t*>(d + R::kHiAt + i * R::kHi)[warp & 3], g, o0, o8);
                const uint2 w0 = *reinterpret_cast<const uint2*>(sm + o0), w8 = *reinterpret_cast<const uint2*>(sm + o8);
                uint2 xv{};   // column 0: h's first plane, column 1: its second
                if (g < 2) xv = reinterpret_cast<const uint2*>(d + R::kXAt)[2 * i + g];
                const uint32_t A[4] = {w0.x, w8.x, w0.y, w8.y}, B[2] = {xv.x, xv.y};
                ptx::mma_e4m3(acc, A, B);
            }
            st = st == N - 1 ? 0 : st + 1;
        }
        // the lanes with t = 0 hold columns 0 and 1 of rows g (acc[0], acc[1]) and g + 8
        acc[0] += acc[1] * kVqHLo, acc[2] += acc[3] * kVqHLo;
        if (warp >= 4 && t == 0) sums[wr + g] = acc[0], sums[wr + g + 8] = acc[2];
        __syncthreads();
        if (warp < 4 && t == 0) {
            const float v[2] = {(acc[0] + sums[wr + g]) * __half2float(__ushort_as_half(static_cast<uint16_t>(gn0))),
                                (acc[2] + sums[wr + g + 8]) * __half2float(__ushort_as_half(static_cast<uint16_t>(gn8)))};
            const size_t o = static_cast<size_t>(pair) * S::M + r0 + wr + g;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                if constexpr (O == Out::kY) static_cast<float*>(y)[o + 8 * i] = v[i];
                else static_cast<uint16_t*>(y)[o + 8 * i] = act::to_bf(v[i]);
            }
        }
    }
}

// The indices of 16 rows of one vector per step, from row-major or tile order (src: the low region, then the high one) to ByVec's.
template <bool TL>
__global__ void by_vector_kernel(const uint8_t* src, uint8_t* w) {
    using S = Shape<false>;
    const uint8_t* srch = src + 1ull * S::M * (S::V / 8) * 12;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < S::kGroups * S::V; i += gridDim.x * blockDim.x) {
        const int rg = i % S::kGroups, v = i / S::kGroups, v8 = v & ~7;
        uint32_t hi = 0;
        uint32_t lo[16];
        for (int r = 0; r < 16; ++r) {
            const uint32_t x = index13(src + vec_off<S, TL>(12, rg * 16, r, v8), srch[vec_off<S, TL>(1, rg * 16, r, v8)], v & 7);
            lo[r] = x & 0xFFFu, hi |= x >> 12 << r;
        }
        uint8_t* d = w + S::kLow + static_cast<size_t>(v) * ByVec::kLo + rg * 24;
        for (int g = 0; g < 8; ++g) {
            const uint32_t p = lo[g] | lo[g + 8] << 12;
            reinterpret_cast<uint16_t*>(d)[g] = static_cast<uint16_t>(p), d[16 + g] = static_cast<uint8_t>(p >> 16);
        }
        reinterpret_cast<uint16_t*>(w + S::kHigh + static_cast<size_t>(v) * ByVec::kHi)[rg] = static_cast<uint16_t>(hi);
    }
}

// Moves the 4-byte words of a region from row-major (src) to tile order (dst): rows of V / 8 num bytes.
template <class S>
__global__ void tile_kernel(const uint8_t* src, uint8_t* dst, int num) {
    const int words = S::V / 8 * num / 4, pw = S::kU / 8 * num / 4;   // per row, per piece
    const long long n = 1ll * S::M * words;
    for (long long i = 1ll * blockIdx.x * blockDim.x + threadIdx.x; i < n; i += 1ll * gridDim.x * blockDim.x) {
        const int row = static_cast<int>(i / words), w = static_cast<int>(i % words), r0 = row & ~15;
        const size_t o = vec_off<S, true>(num, r0, row - r0, w / pw * S::kU) + 4 * (w % pw);
        *reinterpret_cast<uint32_t*>(dst + o) = reinterpret_cast<const uint32_t*>(src)[i];
    }
}
template <class S>
cudaError_t tile_region(uint8_t* p, int num, uint8_t* scratch, cudaStream_t s) {
    if (const cudaError_t e = cudaMemcpyAsync(scratch, p, 1ull * S::M * (S::V / 8) * num, cudaMemcpyDeviceToDevice, s); e != cudaSuccess) return e;
    tile_kernel<S><<<48, 256, 0, s>>>(scratch, p, num);
    return cudaGetLastError();
}
template <class S>
cudaError_t tile_mat(uint8_t* w, uint8_t* r, uint8_t* scratch, cudaStream_t s) {
    cudaError_t e = cudaSuccess;
    if (w) e = tile_region<S>(w + S::kLow, 12, scratch, s);
    if (w && e == cudaSuccess) e = tile_region<S>(w + S::kHigh, 1, scratch, s);
    if (r && e == cudaSuccess) e = tile_region<S>(r + 128, 8, scratch, s);
    return e;
}

// The living rows' pieces of a w1 region in tile order (src, a copy) to the front of their runs in dst.
__global__ void pack_kernel(const uint8_t* src, uint8_t* dst, const uint16_t* live, int num) {
    using S = Shape<true>;
    const int pw = S::kU / 8 * num / 4, runs = S::V / S::kU;   // 4-byte words per piece, runs per group
    const int n = S::kGroups * runs * 16;
    for (int i = blockIdx.x; i < n; i += gridDim.x) {
        const int r = i % 16, run = i / 16 % runs, grp = i / 16 / runs;
        const uint32_t m = live[grp];
        if (!(m >> r & 1u)) continue;
        const auto* a = reinterpret_cast<const uint32_t*>(src + vec_off<S, true>(num, grp * 16, r, run * S::kU));
        auto* b = reinterpret_cast<uint32_t*>(dst + vec_off<S, true>(num, grp * 16, piece_of(m, r), run * S::kU));
        for (int w = threadIdx.x; w < pw; w += blockDim.x) b[w] = a[w];
    }
}

int sm_count() {
    static int n = [] {
        int dev = 0, v = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return 48;
        return v;
    }();
    return n;
}

int g_form = -1;   // -1: the start's choice

int start_form() {
    static const int f = [] {
        const char* e = std::getenv("NIBBLER_NANO_VQ");
        return e && e[0] >= '0' && e[0] <= '1' && e[1] == 0 ? e[0] - '0' : 1;
    }();
    return f;
}

template <bool kW1, int NT, bool RES, Out O, class RG>
cudaError_t launch_ring(const Args<kW1, O>& a, int npairs, cudaStream_t s) {
    auto* f = vq_kernel<kW1, NT, RES, O, RG>;
    constexpr int smem = RG::template kSmem<RES>;
    static const cudaError_t attr = cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (attr != cudaSuccess) return attr;
    // every column tile holds a pair: at most npairs tiles
    const long long warps = 1ll * npairs * Shape<kW1>::kGroups;
    const int grid = static_cast<int>(std::min<long long>(sm_count(), (warps + kWarps - 1) / kWarps));
    if constexpr (RG::STREAM) {
        return k::go(f, dim3(grid), dim3(kWarps * 32), smem, s, a);
    } else {
        f<<<grid, kWarps * 32, smem, s>>>(a);
        return cudaGetLastError();
    }
}

template <bool kW1, int NT, bool RES, Out O>
cudaError_t launch_one(const Args<kW1, O>& a, bool tiled, int npairs, cudaStream_t s) {
    constexpr bool kNarrow = RES || Shape<kW1>::kU != 64;   // Nano's 768-wide latent has no whole 64-vector stages
    if (tiled) return launch_ring<kW1, NT, RES, O, Ring1<kNarrow, true>>(a, npairs, s);
    if (vq_form() == 0) return launch_ring<kW1, NT, RES, O, Ring0>(a, npairs, s);
    return launch_ring<kW1, NT, RES, O, Ring1<kNarrow, false>>(a, npairs, s);
}

template <Out O>
cudaError_t run_w2v(const VqLayer& L, const MoeGroup& g, int npairs, const uint16_t* h, void* y, cudaStream_t s, float trim) {
    if (npairs <= 0) return cudaSuccess;
    auto* f = w2v_kernel<O>;
    static const cudaError_t attr = cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, RingV::kSmem);
    if (attr != cudaSuccess) return attr;
    const int grid = static_cast<int>(std::min<long long>(sm_count(), 1ll * npairs * (kLatent / RingV::kRows)));
    return k::go(f, dim3(grid), dim3(kWarps * 32), RingV::kSmem, s, L.book, L.mats, g.sexp, g.spair, npairs, h, y, trim);
}

template <bool kW1, Out O>
cudaError_t run_layer(const VqLayer& L, const MoeGroup& g, int npairs, const uint16_t* x, void* y, cudaStream_t s) {
    if (npairs <= 0) return cudaSuccess;
    const Args<kW1, O> a{L.book, L.rbook, L.mats, g.qt, g.nq, g.spair, x, y, nullptr, kW1 ? L.live : nullptr};
    const int most = std::min(std::max(npairs / kExpertsPerToken, 1), kGroupCols);   // an expert's pairs in one tile
    const bool res = L.rbook != nullptr;
    if (most <= 8) return res ? launch_one<kW1, 1, true, O>(a, L.tiled, npairs, s) : launch_one<kW1, 1, false, O>(a, L.tiled, npairs, s);
    if (most <= 16) return res ? launch_one<kW1, 2, true, O>(a, L.tiled, npairs, s) : launch_one<kW1, 2, false, O>(a, L.tiled, npairs, s);
    return res ? launch_one<kW1, 4, true, O>(a, L.tiled, npairs, s) : launch_one<kW1, 4, false, O>(a, L.tiled, npairs, s);
}

template <bool kW1, Out O, bool BV = false>
cudaError_t run_f8(const VqLayer& L, const MoeGroup& g, int npairs, const uint8_t* x, const float* xu, void* y, cudaStream_t s) {
    if (npairs <= 0) return cudaSuccess;
    if (!vq_has8(L)) return cudaErrorInvalidValue;
    auto* f = vq8_kernel<kW1, O, BV>;
    static const cudaError_t attr = cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, Ring8::kSmem);
    if (attr != cudaSuccess) return attr;
    const Args<kW1, O> a{L.book, L.rbook, L.mats, g.qt, g.nq, g.spair, reinterpret_cast<const uint16_t*>(x), y, xu, kW1 ? L.live : nullptr};
    const int grid = static_cast<int>(std::min<long long>(sm_count(), 1ll * npairs * (Shape<kW1>::kGroups / kWarps)));
    return k::go(f, dim3(grid), dim3(kWarps * 32), Ring8::kSmem, s, a);
}

}  // namespace

bool vq_has8(const VqLayer& L) { return L.tiled && !L.rbook; }

size_t vq_pack8_bytes(int npairs, int K) { return static_cast<size_t>((npairs + 7 * kExperts) / 8 + 1) * 8 * K; }

cudaError_t vq_x8(const float* x, const MoeGroup& g, int npairs, uint8_t* xq, float* xu, uint8_t* xp, cudaStream_t s) {
    if (npairs <= 0) return cudaSuccess;
    x8_kernel<<<npairs / kExpertsPerToken, 192, 0, s>>>(x, npairs / kExpertsPerToken, xq, xu);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;
    x8_pack_kernel<<<std::min(npairs, kExperts + npairs / kGroupCols), 256, 0, s>>>(xq, g.qt, g.nq, g.spair, xp);
    return cudaGetLastError();
}
cudaError_t vq_w1_8(const VqLayer& L, const MoeGroup& g, int npairs, const uint8_t* xp, const float* xu, uint8_t* h8, cudaStream_t s) {
    return run_f8<true, Out::kAct8>(L, g, npairs, xp, xu, h8, s);
}
cudaError_t vq_w2_8(const VqLayer& L, const MoeGroup& g, int npairs, const uint8_t* h8, uint16_t* y16, cudaStream_t s) {
    if (L.byvec) return run_f8<false, Out::kY16, true>(L, g, npairs, h8, nullptr, y16, s);
    return run_f8<false, Out::kY16>(L, g, npairs, h8, nullptr, y16, s);
}

cudaError_t vq_by_vector(uint8_t* w2, bool tiled, uint8_t* scratch, cudaStream_t s) {
    using S = Shape<false>;
    constexpr size_t kLo = 1ull * S::M * (S::V / 8) * 12, kHi = 1ull * S::M * (S::V / 8);
    static_assert(kLo + kHi <= kVqTileScratch);
    cudaError_t e = cudaMemcpyAsync(scratch, w2 + S::kLow, kLo, cudaMemcpyDeviceToDevice, s);
    if (e == cudaSuccess) e = cudaMemcpyAsync(scratch + kLo, w2 + S::kHigh, kHi, cudaMemcpyDeviceToDevice, s);
    if (e != cudaSuccess) return e;
    if (tiled) by_vector_kernel<true><<<48, 256, 0, s>>>(scratch, w2);
    else by_vector_kernel<false><<<48, 256, 0, s>>>(scratch, w2);
    if (e = cudaGetLastError(); e != cudaSuccess) return e;
    for (int i = 0; i < 4; ++i)
        if (e = cudaMemsetAsync(w2 + kVqByVectorAt + i, kVqByVectorMark >> (8 * i) & 255, 1, s); e != cudaSuccess) return e;
    return cudaSuccess;
}

cudaError_t vq_tile(bool w1, uint8_t* w, uint8_t* r, uint8_t* scratch, cudaStream_t s) {
    return w1 ? tile_mat<Shape<true>>(w, r, scratch, s) : tile_mat<Shape<false>>(w, r, scratch, s);
}

int vq_live(uint16_t* gains, bool packed, uint16_t* live) {
    float top = 0.f;
    auto value = [](uint16_t g) { return std::abs(__half2float(__ushort_as_half(static_cast<uint16_t>(g & 0x7FFF)))); };
    if (!packed) {
        std::vector<uint16_t> v(gains, gains + kExpertHidden);   // f16 magnitudes order as integers
        for (uint16_t& x : v) x &= 0x7FFF;
        std::nth_element(v.begin(), v.begin() + kExpertHidden * 95 / 100, v.end());
        top = value(v[kExpertHidden * 95 / 100]);
    }
    int dead = 0;
    for (int g = 0; g < kVqRowGroups; ++g) {
        uint16_t m = 0;
        for (int r = 0; r < 16; ++r) {
            uint16_t& x = gains[16 * g + r];
            if (packed ? x != 0 : value(x) >= kVqDead * top && x << 1 & 0xFFFF) m = static_cast<uint16_t>(m | 1u << r);
            else x = 0, ++dead;
        }
        live[g] = m;
    }
    return dead;
}

cudaError_t vq_pack_w1(uint8_t* w1, const uint16_t* live, uint8_t* scratch, cudaStream_t s) {
    using S = Shape<true>;
    constexpr size_t kLo = 1ull * S::M * (S::V / 8) * 12, kHi = 1ull * S::M * (S::V / 8);
    static_assert(kLo + kHi <= kVqTileScratch && S::kGroups == kVqRowGroups);
    cudaError_t e = cudaMemcpyAsync(scratch, w1 + S::kLow, kLo, cudaMemcpyDeviceToDevice, s);
    if (e == cudaSuccess) e = cudaMemcpyAsync(scratch + kLo, w1 + S::kHigh, kHi, cudaMemcpyDeviceToDevice, s);
    if (e != cudaSuccess) return e;
    pack_kernel<<<768, 24, 0, s>>>(scratch, w1 + S::kLow, live, 12);
    pack_kernel<<<768, 24, 0, s>>>(scratch + kLo, w1 + S::kHigh, live, 1);
    return cudaGetLastError();
}

void vq_set_form(int f) { g_form = f == 0 || f == 1 ? f : -1; }
int vq_form() { return g_form >= 0 ? g_form : start_form(); }

cudaError_t vq_w1(const VqLayer& L, const MoeGroup& g, int npairs, const uint16_t* x, uint16_t* h, cudaStream_t s) {
    if (L.byvec) return run_layer<true, Out::kAct2>(L, g, npairs, x, h, s);
    return run_layer<true, Out::kAct>(L, g, npairs, x, h, s);
}

cudaError_t vq_w2(const VqLayer& L, const MoeGroup& g, int npairs, const uint16_t* h, float* y, cudaStream_t s, float trim) {
    if (L.byvec) return run_w2v<Out::kY>(L, g, npairs, h, y, s, trim);
    if (trim > 0.f) return cudaErrorNotSupported;
    return run_layer<false, Out::kY>(L, g, npairs, h, y, s);
}

cudaError_t vq_w2_16(const VqLayer& L, const MoeGroup& g, int npairs, const uint16_t* h, uint16_t* y16, cudaStream_t s, float trim) {
    if (L.byvec) return run_w2v<Out::kY16>(L, g, npairs, h, y16, s, trim);
    if (trim > 0.f) return cudaErrorNotSupported;
    return run_layer<false, Out::kY16>(L, g, npairs, h, y16, s);
}

cudaError_t vq_w1_raw(const VqLayer& L, const MoeGroup& g, int npairs, const uint16_t* x, float* v, cudaStream_t s) {
    return run_layer<true, Out::kRaw>(L, g, npairs, x, v, s);
}

}  // namespace fp4::nano::k
