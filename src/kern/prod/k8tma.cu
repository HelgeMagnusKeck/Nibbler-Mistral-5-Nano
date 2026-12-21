// k8tma.cu - the W8A8-groups prompt product (k8.h prod8g) for matrices of 2 chains on TMA-fed tiles (lever 23):
// one thread feeds a 2-stage ring by TMA, the weight fragments come by ldmatrix, warps hold 64 x 64 tiles, and the
// two chains run on two groups of 4 warps that meet in shared memory. The bits of the kI8G tiles (README "W8A8 groups
// on TMA tiles"; lab/k8tma measured it).
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>

#include "src/kern/prod/k8.h"
#include "src/kern/prod/k8_core.cuh"
#include "src/kern/prod/prod_core.cuh"
#include "src/kern/prod/ptx.cuh"

namespace fp4::kern {
namespace {

constexpr int kSMs = 48;
constexpr int kST = 2;                               // stages; each holds one K step of both chains
constexpr int kBM = 128, kBN = 128;                  // weight rows x activation rows per job
constexpr int kMI = 4, kNI = 8;                      // a warp's m16 x n8 tiles (64 x 64)
constexpr int kAB = kBM * 64, kBB = kBN * 64;        // one chain's weight / row bytes of a step
constexpr int kStage = 2 * (kAB + kBB);              // 32 KiB
constexpr int kSEnt = 2 * kBN * 16;                  // group scales of two steps, both chains
constexpr int kSR = (kST + 2) / 2;                   // scale entries: never one still in use when refilled
constexpr int kXB = 4 * 4096;                        // hand-over buffers of the 4 warp pairs
constexpr int kSmem = kST * kStage + kSR * kSEnt + kXB + 2 * kST * 8 + 1024;   // + alignment to 1 KiB

__device__ __forceinline__ uint32_t saddr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint32_t bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
    asm volatile(
        "{\n .reg .pred p;\n WAIT_%=:\n"
        " mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        " @!p bra WAIT_%=;\n}" ::"r"(bar),
        "r"(parity)
        : "memory");
}
// Destination .shared::cta (PTX 8.6): with .shared::cluster ptxas adds a driver routine for remote CTAs whose stack
// grows every thread's local memory (src/kern/hc/device.cuh, issue #4).
__device__ __forceinline__ void tma2(uint32_t dst, const CUtensorMap* m, int c0, int c1, uint32_t bar) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
            dst),
        "l"(m), "r"(c0), "r"(c1), "r"(bar)
        : "memory");
}
__device__ __forceinline__ void tma3(uint32_t dst, const CUtensorMap* m, int c0, int c1, int c2, uint32_t bar) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], "
        "[%5];" ::"r"(dst),
        "l"(m), "r"(c0), "r"(c1), "r"(c2), "r"(bar)
        : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t (&r)[4]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

struct Args {
    int M, K, ncap;
    const int* n_live;
    const float* wscale;   // the K8 row scales [M]
    float* y;
    int ldy, mt, gm;
};

// Persistent CTAs (one per SM) over jobs of 128 weight rows x 128 activation rows. Warps 0-3 sum chain 0 (K steps
// 0 .. cs - 1), warps 4-7 chain 1, each warp 64 x 64 of the job (no second accumulator set). A stage = step s of both
// chains: per chain the weight tiles as stored (K8 fragment order, 8 blocks of 1 KiB) by a 3-D copy with the 128-byte
// swizzle (16-byte piece c of region g lands at c ^ g: conflict-free ldmatrix), the row codes (group order, 64 bytes
// per row) by a 2-D copy with the 64-byte swizzle, and on even steps the group scales of two steps (4 f32 per row).
// Thread 0 issues every copy: full[s] completes on the bytes, empty[s] on one arrival per warp, and thread 0 refills
// a slot once all warps are done with it (loads one stage ahead; a third stage does not fit beside the hand-over).
// Arithmetic of k8.h prod8g: per group one m16n8k32 s8 mma from zero, acc = fma(float(s), p, acc) in ascending group
// order (k8core::mma_s8g, as the kI8G tiles), at the job's end (c0 + c1) * row scale.
__global__ void __launch_bounds__(256, 1)
    k8g_tma_kernel(const __grid_constant__ CUtensorMap tA, const __grid_constant__ CUtensorMap tB,
                   const __grid_constant__ CUtensorMap tS, Args a) {
    ptx::pdl_trigger();
    extern __shared__ __align__(1024) uint8_t smraw[];
    const uint32_t b0 = saddr(smraw), bal = (b0 + 1023u) & ~1023u;
    uint8_t* sm = smraw + (bal - b0);
    uint8_t* scl = sm + kST * kStage;
    float* xb = reinterpret_cast<float*>(scl + kSR * kSEnt);
    uint64_t* bars = reinterpret_cast<uint64_t*>(xb + kXB / 4);   // full[kST], empty[kST]
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int ch = warp >> 2, wt = warp & 3, wm = wt >> 1, wn = wt & 1;
    const int cs = a.K / 128;   // steps per chain
    if (threadIdx.x == 0) {
        for (int i = 0; i < kST; ++i) mbar_init(saddr(&bars[i]), 1), mbar_init(saddr(&bars[kST + i]), 8);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    ptx::pdl_wait();   // the rows, the scales and n_live come from the kernels before
    __syncthreads();
    const int n = a.n_live ? max(0, min(*a.n_live, a.ncap)) : a.ncap;
    const int nt = (n + kBN - 1) / kBN, jobs = a.mt * nt;
    const int bid = static_cast<int>(blockIdx.x), grid = static_cast<int>(gridDim.x);
    const int total = (bid < jobs ? (jobs - bid + grid - 1) / grid : 0) * cs;
    // jobs in groups of gm weight tiles x all row tiles: CTAs in flight share the weights in L2 (as the kI8G tiles)
    auto job_mn = [&](int jl, int& m0, int& n0) {
        const int i = bid + jl * grid;
        const int per = a.gm * nt, grp = i / per, rem = i % per;
        const int gs = min(a.gm, a.mt - grp * a.gm);
        m0 = (grp * a.gm + rem % gs) * kBM;
        n0 = (rem / gs) * kBN;
    };
    auto issue = [&](int q) {
        const int ls = q % cs;
        int m0, n0;
        job_mn(q / cs, m0, n0);
        const int slot = q % kST;
        const uint32_t fb = saddr(&bars[slot]), dst = saddr(sm + slot * kStage);
        const bool sc = (ls & 1) == 0;
        mbar_expect(fb, kStage + (sc ? kSEnt : 0));
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int gs = c * cs + ls;   // the K step of chain c
            tma3(dst + c * kAB, &tA, 0, 8 * gs, m0 / 16, fb);
            tma2(dst + 2 * kAB + c * kBB, &tB, 64 * gs, n0, fb);
            if (sc) tma2(saddr(scl + ((q >> 1) % kSR) * kSEnt + c * kBN * 16), &tS, 2 * gs, n0, fb);
        }
    };
    if (threadIdx.x == 0)
        for (int q = 0; q < min(kST, total); ++q) issue(q);

    float cur[kMI][kNI][4];
#pragma unroll
    for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
        for (int ni = 0; ni < kNI; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) cur[mi][ni][e] = 0.f;
    const int mj = lane >> 3, mr = lane & 7;   // ldmatrix: this lane addresses row mr (region) of matrix mj
    const int xs = (g >> 1) & 3;               // the 64-byte swizzle of row 8 k + g
    constexpr uint32_t kX = 0x80808080u;       // excess-128 -> two's complement, per byte
    for (int q = 0; q < total; ++q) {
        const int slot = q % kST, ls = q % cs;
        mbar_wait(saddr(&bars[slot]), static_cast<uint32_t>((q / kST) & 1));
        const uint8_t* As = sm + slot * kStage + ch * kAB;
        const uint8_t* Bs = sm + slot * kStage + 2 * kAB + ch * kBB;
        const uint8_t* Ss = scl + ((q >> 1) % kSR) * kSEnt + ch * kBN * 16 + 8 * (ls & 1);
        const uint32_t abase = saddr(As) + (wm * kMI) * 1024 + mr * 128;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            // Group i of the step. A: matrix j = piece 4 i + j of region r (rows r and r + 8 alternate, values
            // 32 i + 16 (j / 2) ..): lane (g, t) gets rows g, g + 8 at values 32 i + 4 t .. and 32 i + 16 + 4 t .., the
            // mma's k slots in natural order. B: the same values of row g (group order: chunks t / 2 and 2 + t / 2,
            // word 2 i + t % 2). A group's int32 sum does not depend on the slot order: the kI8G tiles' bits.
            uint32_t af[kMI][4];
#pragma unroll
            for (int mi = 0; mi < kMI; ++mi) {
                ldsm4(abase + mi * 1024 + (((4 * i + mj) ^ mr) * 16), af[mi]);
#pragma unroll
                for (int e = 0; e < 4; ++e) af[mi][e] ^= kX;
            }
            uint32_t bf[kNI][2];
            float s0[kNI], s1[kNI];
#pragma unroll
            for (int ni = 0; ni < kNI; ++ni) {
                const uint8_t* br = Bs + (wn * kNI * 8 + ni * 8 + g) * 64 + 4 * (2 * i + (t & 1));
                bf[ni][0] = *reinterpret_cast<const uint32_t*>(br + (((t >> 1) ^ xs) * 16));
                bf[ni][1] = *reinterpret_cast<const uint32_t*>(br + (((2 + (t >> 1)) ^ xs) * 16));
                const int c2 = wn * kNI * 8 + ni * 8 + 2 * t;
                s0[ni] = *reinterpret_cast<const float*>(Ss + c2 * 16 + 4 * i);
                s1[ni] = *reinterpret_cast<const float*>(Ss + (c2 + 1) * 16 + 4 * i);
            }
#pragma unroll
            for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
                for (int ni = 0; ni < kNI; ++ni) k8core::mma_s8g(cur[mi][ni], af[mi], bf[ni], s0[ni], s1[ni]);
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(saddr(&bars[kST + slot]));
        if (threadIdx.x == 0 && q + kST < total) {
            mbar_wait(saddr(&bars[kST + slot]), static_cast<uint32_t>((q / kST) & 1));
            issue(q + kST);
        }
        if (ls == cs - 1) {
            int m0, n0;
            job_mn(q / cs, m0, n0);
            // Hand-over: in round r each warp of a pair sends half an m16 tile it does not finish (chain 1 sends
            // tiles 0-1, chain 0 tiles 2-3; 2 KiB per direction) and finishes the half it receives.
            float* xo = xb + wt * 1024 + ch * 512;
            const float* xi = xb + wt * 1024 + (1 - ch) * 512;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int ms = (ch == 1 ? 0 : 2) + (r >> 1), mf = (ch == 1 ? 2 : 0) + (r >> 1), h = r & 1;
#pragma unroll
                for (int mm = 0; mm < kMI; ++mm) {   // compile-time tile index (registers)
                    if (mm != ms) continue;
#pragma unroll
                    for (int nj = 0; nj < 4; ++nj)
#pragma unroll
                        for (int e = 0; e < 4; ++e) xo[(nj * 4 + e) * 32 + lane] = cur[mm][4 * h + nj][e];
                }
                asm volatile("bar.sync %0, 64;" ::"r"(1 + wt) : "memory");
#pragma unroll
                for (int mm = 0; mm < kMI; ++mm) {
                    if (mm != mf) continue;
                    const int r0 = m0 + (wm * kMI + mm) * 16 + g;
                    const bool ok0 = r0 < a.M, ok8 = r0 + 8 < a.M;
                    const float sc0 = ok0 ? a.wscale[r0] : 0.f, sc8 = ok8 ? a.wscale[r0 + 8] : 0.f;
#pragma unroll
                    for (int nj = 0; nj < 4; ++nj)
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const int col = n0 + wn * kNI * 8 + (4 * h + nj) * 8 + 2 * t + (e & 1);
                            const float other = xi[(nj * 4 + e) * 32 + lane];
                            if ((e >> 1 ? ok8 : ok0) && col < n)
                                a.y[static_cast<size_t>(col) * a.ldy + r0 + 8 * (e >> 1)] =
                                    (cur[mm][4 * h + nj][e] + other) * (e >> 1 ? sc8 : sc0);
                        }
                }
                asm volatile("bar.sync %0, 64;" ::"r"(1 + wt) : "memory");
            }
#pragma unroll
            for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
                for (int ni = 0; ni < kNI; ++ni)
#pragma unroll
                    for (int e = 0; e < 4; ++e) cur[mi][ni][e] = 0.f;
        }
    }
}

PFN_cuTensorMapEncodeTiled_v12000 encoder() {
    static PFN_cuTensorMapEncodeTiled_v12000 f = [] {
        void* p = nullptr;
        cudaDriverEntryPointQueryResult r{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &r) != cudaSuccess ||
            r != cudaDriverEntryPointSuccess)
            p = nullptr;
        return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
    }();
    return f;
}

bool tmap(CUtensorMap& m, CUtensorMapDataType dt, int rank, const void* p, const cuuint64_t* dims,
          const cuuint64_t* strides, const cuuint32_t* box, CUtensorMapSwizzle sw) {
    const cuuint32_t es[3] = {1, 1, 1};
    return encoder()(&m, dt, rank, const_cast<void*>(p), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, sw,
                     CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

}  // namespace

namespace {
std::atomic<int> g_select{-1};   // prod8g_tma_select: -1 = the environment decides
}  // namespace

void prod8g_tma_select(int on) { g_select.store(on < 0 ? -1 : on != 0, std::memory_order_relaxed); }

bool prod8g_tma_enabled() {
    static const bool env_on = [] {
        const char* e = std::getenv("NIBBLER_K8_TMA");
        return !(e && e[0] == '0' && e[1] == 0);
    }();
    const int sel = g_select.load(std::memory_order_relaxed);
    return (sel < 0 ? env_on : sel != 0) && encoder() != nullptr;
}

bool prod8g_tma_ok(const K8Matrix& m, int ncap, const int8_t* q, int ldq, const float* xs) {
    return m.chains == 2 && m.M % 16 == 0 && m.K % 256 == 0 && ncap >= 1 && ldq % 16 == 0 && aligned16(m.w) &&
           aligned16(q) && aligned16(xs) && encoder() != nullptr;
}

cudaError_t prod8g_tma_rows(const K8Matrix& m, const int8_t* q, int ldq, const float* xs, float* y, int ldy, int ncap,
                            const int* n_live, cudaStream_t stream, bool pdl) {
    if (!m.w || !m.scale || !q || !xs || !y || ldq < m.K || ldy < m.M || !prod8g_tma_ok(m, ncap, q, ldq, xs))
        return cudaErrorInvalidValue;
    static const cudaError_t attr = cudaFuncSetAttribute(k8g_tma_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
    if (attr != cudaSuccess) return attr;
    CUtensorMap tA, tB, tS;
    // weights: [M / 16 tiles][K / 64 steps x 8 regions][128 bytes]; a box is one step of 8 tiles (1 KiB each)
    const cuuint64_t da[3] = {128, static_cast<cuuint64_t>(8 * (m.K / 64)), static_cast<cuuint64_t>(m.M / 16)};
    const cuuint64_t sa[2] = {128, static_cast<cuuint64_t>(m.K / 64) * 1024};
    const cuuint32_t ba[3] = {128, 8, kBM / 16};
    // rows: [ncap][ldq] codes, a box is one step (64 bytes) of 128 rows; scales [ncap][K / 32], boxes of 2 steps
    const cuuint64_t db[2] = {static_cast<cuuint64_t>(m.K), static_cast<cuuint64_t>(ncap)};
    const cuuint64_t sb[1] = {static_cast<cuuint64_t>(ldq)};
    const cuuint32_t bb[2] = {64, kBN};
    const cuuint64_t ds[2] = {static_cast<cuuint64_t>(m.K / 32), static_cast<cuuint64_t>(ncap)};
    const cuuint64_t ss[1] = {static_cast<cuuint64_t>(m.K / 32) * 4};
    const cuuint32_t bs[2] = {4, kBN};
    if (!tmap(tA, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, m.w, da, sa, ba, CU_TENSOR_MAP_SWIZZLE_128B) ||
        !tmap(tB, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, q, db, sb, bb, CU_TENSOR_MAP_SWIZZLE_64B) ||
        !tmap(tS, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, xs, ds, ss, bs, CU_TENSOR_MAP_SWIZZLE_NONE))
        return cudaErrorInvalidValue;
    Args a{};
    a.M = m.M, a.K = m.K, a.ncap = ncap, a.n_live = n_live, a.wscale = m.scale, a.y = y, a.ldy = ldy;
    a.mt = (m.M + kBM - 1) / kBM;
    a.gm = std::max(1, std::min(a.mt, static_cast<int>(6.0e6 / (static_cast<double>(kBM) * m.K))));
    const int nt = (ncap + kBN - 1) / kBN;
    return prodcore::launch(k8g_tma_kernel, std::min(a.mt * nt, kSMs), 256, kSmem, stream, pdl, tA, tB, tS, a);
}

}  // namespace fp4::kern
