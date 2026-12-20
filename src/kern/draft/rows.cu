// rows.cu - the drafter's NVFP4 products for 9..128 activation rows (draft_prod_rows): every value has the bits of
// src/kern/prod's prod() for its row alone (the matrix's K-plan chains, the same mma fragments in ascending k, the
// pairwise chain tree, weight_scale_2 last), but the f16 activation rows pass through shared memory once per CTA and
// K step, where prod() and the prod_rows tiles let every warp (tile) read them from L2 again: at 16..64 rows those
// reads, not the weights, bound the drafter's products and its candidate screen (README "Many-row products").
// A CTA of 8 warps takes one K-chain of 8 tiles (one tile per warp); the chains of a tile may run in different CTAs,
// and the CTA that finishes a tile group's last chain adds the partial sums in the fixed tree.
#include "src/kern/draft/draft.h"

#include "src/kern/prod/prod_core.cuh"
#include "src/kern/prod/ptx.cuh"

namespace fp4::kern {
namespace {

constexpr int kWarps = 8, kThreads = 32 * kWarps;

struct RowsArgs {
    const uint8_t* w;   // codes, fragment order
    const uint8_t* s;   // scales
    float scale2;
    int M, K, C;
    const uint16_t* x;   // f16 rows
    int ldx;
    float* y;
    int ldy;
    int ncap;
    const int* n_live;
    float* part;   // C > 1: partial sums [job][warp][NT * 4][32 lanes]
    int* ctr;      // C > 1: one counter per tile group, 0 between calls
};

__device__ __forceinline__ void cp_async16(void* smem, const void* g) {
    const unsigned sa = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(sa), "l"(g) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }

// Bytes of one activation row in one stage of SS steps (64 f16 each): 16 bytes of padding put the 8 rows of an n8
// tile into 8 different 16-byte bank groups, so a lane's two 16-byte B loads are conflict-free (4 wavefronts per warp).
template <int SS>
__host__ __device__ constexpr int row_bytes() { return SS * 128 + 16; }
template <int NT, int SS>
__host__ __device__ constexpr int stage_bytes() { return NT * 8 * row_bytes<SS>(); }
template <int NT, int SS, int NS>
__host__ __device__ constexpr int smem_bytes() { return NS * stage_bytes<NT, SS>(); }

// NS stages of SS steps each in flight (one CTA barrier per stage).
template <int NT, int SS, int NS>
__global__ void __launch_bounds__(kThreads) rows_kernel(const RowsArgs a) {
    extern __shared__ __align__(16) uint8_t sm[];
    __shared__ int last;
    constexpr int RB = row_bytes<SS>(), STAGE = stage_bytes<NT, SS>();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int C = a.C, job = blockIdx.x, grp = job / C, c = job - grp * C;
    const int tile = grp * kWarps + warp;
    const bool has = tile < (a.M >> 4);
    const int S = (a.K >> 6) / C, s0 = c * S, U = S >> 2, stages = S / SS;
    const uint8_t* wc = a.w + static_cast<size_t>(has ? tile : 0) * (a.K >> 6) * 512 + static_cast<size_t>(lane) * 16;
    const uint8_t* wsc = a.s + static_cast<size_t>(has ? tile : 0) * (a.K >> 8) * 256 + static_cast<size_t>(g * 2 + (t >> 1)) * 16;

    ptx::pdl_trigger();
    // A unit: the codes of 4 steps (one 16-byte word per lane and step) and their scale word (prod_core's Unit<.., 4>).
    uint4 ua[5], ub[5];
    auto load = [&](uint4 (&u)[5], int k) {
        const int s = s0 + 4 * k;
#pragma unroll
        for (int j = 0; j < 4; ++j) u[j] = ptx::ldw(wc + static_cast<size_t>(s + j) * 512);
        u[4] = ptx::ldw(wsc + static_cast<size_t>(s >> 2) * 256);
    };
    if (has) {   // static weights: the first two units before the wait
        load(ua, 0);
        if (U > 1) load(ub, 1);
    }
    ptx::pdl_wait();
    const int n = a.n_live ? min(a.ncap, *a.n_live) : a.ncap;

    // Stage st: chain steps SS st .. SS st + SS - 1 of rows 0..n-1 into buffer st % NS.
    auto stage = [&](int st) {
        if (st < stages) {
            uint8_t* dst = sm + (st % NS) * STAGE;
            constexpr int per = SS * 8;   // 16-byte pieces per row
            const uint16_t* src = a.x + static_cast<size_t>(s0 + SS * st) * 64;
            for (int i = tid; i < n * per; i += kThreads) {
                const int r = i / per, p = i - r * per;
                cp_async16(dst + r * RB + p * 16, src + static_cast<size_t>(r) * a.ldx + p * 8);
            }
        }
        cp_commit();
    };
#pragma unroll
    for (int i = 0; i < NS - 1; ++i) stage(i);

    float d[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) d[nt][0] = d[nt][1] = d[nt][2] = d[nt][3] = 0.f;

    // The 4 steps of unit k: decode as prod_core (lane (g, t): rows g / g + 8, values 8t.. and 32 + 8t.. of the step,
    // scale word {g blk t/2, g blk 2+t/2, g+8 blk t/2, g+8 blk 2+t/2}), B words from the stage, the same 4 mma.
    auto unit = [&](const uint4 (&u)[5], int k) {
        prodcore::sfor<4>([&](auto J) {
            constexpr int jj = decltype(J)::value;
            const int step = 4 * k + jj;
            if (jj % SS == 0) {   // a new stage: wait for it, then refill the buffer everyone has finished with
                cp_wait<NS - 2>();
                __syncthreads();
                stage(step / SS + NS - 1);
            }
            if (!has) return;
            const uint8_t* xs = sm + ((step / SS) % NS) * STAGE + (jj % SS) * 128 + 16 * t;
            const uint32_t s4 = prodcore::comp<jj>(u[4]);
            const uint32_t c01 = ptx::e4m3x2_to_f16x2(s4), c23 = ptx::e4m3x2_to_f16x2(s4 >> 16);
            const uint32_t sc[4] = {__byte_perm(c01, 0, 0x1010), __byte_perm(c23, 0, 0x1010), __byte_perm(c01, 0, 0x3232),
                                    __byte_perm(c23, 0, 0x3232)};
            const uint32_t wv[4] = {u[jj].x, u[jj].y, u[jj].z, u[jj].w};
            uint32_t h[4][4];
#pragma unroll
            for (int r = 0; r < 4; ++r)
#pragma unroll
                for (int p = 0; p < 4; ++p) h[r][p] = ptx::hmul2(ptx::e2m1x2_to_f16x2(wv[r] >> (8 * p)), sc[r]);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                if (nt > 0 && 8 * nt >= n) break;
                const uint8_t* xr = xs + (8 * nt + g) * RB;
                const uint4 b0 = *reinterpret_cast<const uint4*>(xr), b1 = *reinterpret_cast<const uint4*>(xr + 64);
                const uint32_t xb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int wr = i < 2 ? 0 : 2, p = 2 * (i & 1);
                    const uint32_t A[4] = {h[wr][p], h[wr + 1][p], h[wr][p + 1], h[wr + 1][p + 1]};
                    const uint32_t Bv[2] = {xb[2 * i], xb[2 * i + 1]};
                    ptx::mma_f16(d[nt], A, Bv);
                }
            }
        });
    };
    for (int k = 0; k < U; k += 2) {
        unit(ua, k);
        if (has && k + 2 < U) load(ua, k + 2);
        if (k + 1 >= U) break;
        unit(ub, k + 1);
        if (has && k + 3 < U) load(ub, k + 3);
    }

    auto store = [&]() {
        if (!has) return;
        float* yt = a.y + tile * 16 + g;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int col = 8 * nt + 2 * t + p;
                if (col < n) {
                    yt[static_cast<size_t>(col) * a.ldy] = d[nt][p] * a.scale2;
                    yt[static_cast<size_t>(col) * a.ldy + 8] = d[nt][p + 2] * a.scale2;
                }
            }
    };
    if (C == 1) {
        store();
        return;
    }
    // Partial sums of chain c; the last chain of the group to finish adds them in prod_core's tree.
    {
        float* pj = a.part + (static_cast<size_t>(job) * kWarps + warp) * (NT * 4 * 32) + lane;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) pj[(nt * 4 + i) * 32] = d[nt][i];
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(a.ctr + grp, 1) == C - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (has) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            if (nt > 0 && 8 * nt >= n) break;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float v[prodcore::kMaxChains];
#pragma unroll
                for (int cc = 0; cc < prodcore::kMaxChains; ++cc)
                    v[cc] = cc < C ? __ldcg(a.part + ((static_cast<size_t>(grp) * C + cc) * kWarps + warp) * (NT * 4 * 32) +
                                            (nt * 4 + i) * 32 + lane)
                                   : 0.f;
#pragma unroll
                for (int s = 1; s < prodcore::kMaxChains; s *= 2)
#pragma unroll
                    for (int q = 0; q + s < prodcore::kMaxChains; q += 2 * s)
                        if (q + s < C) v[q] += v[q + s];
                d[nt][i] = v[0];
            }
        }
    }
    store();
    if (tid == 0) a.ctr[grp] = 0;
}

template <int NT, int SS, int NS>
cudaError_t go(const RowsArgs& a, cudaStream_t st, bool pdl) {
    static bool attr = false;
    if (!attr) {
        const cudaError_t e = cudaFuncSetAttribute(rows_kernel<NT, SS, NS>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                   smem_bytes<NT, SS, NS>());
        if (e != cudaSuccess) return e;
        attr = true;
    }
    const int groups = ((a.M >> 4) + kWarps - 1) / kWarps;
    return prodcore::launch(rows_kernel<NT, SS, NS>, groups * a.C, kThreads, smem_bytes<NT, SS, NS>(), st, pdl, a);
}

// Stages (kern_draft_tests rowspeed, 2026-12-08): 3 stages of 2 K steps up to 56 rows (<= 46 KB: 2 CTAs per SM),
// 2 stages at 64 rows (3 would take 52 KB and 1 CTA per SM: 64-row products 15-30 % slower), 3 of 1 step above.
// Tried at 16..64 rows: 2 stages of 4 steps, 4 of 1, 3 of 1 and 3 of 4 - none faster.
template <int NT>
cudaError_t go_nt(const RowsArgs& a, cudaStream_t st, bool pdl) {
    if constexpr (NT <= 7) return go<NT, 2, 3>(a, st, pdl);
    else if constexpr (NT == 8) return go<NT, 2, 2>(a, st, pdl);
    else return go<NT, 1, 3>(a, st, pdl);
}

}  // namespace

size_t draft_rows_part_bytes(const ProdMatrix& m, int ncap) {
    if (m.chains <= 1) return 0;
    const int groups = ((m.M >> 4) + kWarps - 1) / kWarps;
    return static_cast<size_t>(groups) * m.chains * kWarps * ((ncap + 7) / 8) * 4 * 32 * 4;
}

cudaError_t draft_prod_rows(const ProdMatrix& m, const uint16_t* x16, int ldx, float* y, int ldy, int ncap,
                            const int* n_live, float* part, int* ctr, cudaStream_t st, bool pdl) {
    const int steps = m.K / 64;
    if (m.fmt != WFmt::nvfp4 || !m.w || !m.s || m.M % 16 || m.K % 256 || m.chains < 1 || m.chains > 8 ||
        steps % m.chains || (steps / m.chains) % 4 || !x16 || !y || ncap < 1 || ncap > kDraftRowsMax || ldx < m.K ||
        ldx % 8 || ldy < m.M || (m.chains > 1 && (!part || !ctr)))
        return cudaErrorInvalidValue;
    const RowsArgs a{static_cast<const uint8_t*>(m.w), static_cast<const uint8_t*>(m.s), m.scale2, m.M, m.K, m.chains,
                     x16, ldx, y, ldy, ncap, n_live, part, ctr};
    switch ((ncap + 7) / 8) {
    case 1: return go_nt<1>(a, st, pdl);
    case 2: return go_nt<2>(a, st, pdl);
    case 3: return go_nt<3>(a, st, pdl);
    case 4: return go_nt<4>(a, st, pdl);
    case 5: return go_nt<5>(a, st, pdl);
    case 6: return go_nt<6>(a, st, pdl);
    case 7: return go_nt<7>(a, st, pdl);
    case 8: return go_nt<8>(a, st, pdl);
    case 9: case 10: case 11: case 12: return go_nt<12>(a, st, pdl);
    default: return go_nt<16>(a, st, pdl);
    }
}

}  // namespace fp4::kern
