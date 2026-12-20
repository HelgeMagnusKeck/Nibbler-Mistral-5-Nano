// device.cuh - small device helpers of the hc and ple kernel families: PDL (lab/graph rule), a self-resetting grid
// barrier for kernels whose CTAs are all resident at once, streaming loads, cp.async and BF16 packing. Local on
// purpose: src/gpu (kernels.cuh) is being built in parallel; switching to it later changes nothing in the kernels.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace fp4::kdev {

// PDL: trigger first (lets the next kernel launch its CTAs), wait before the first read of earlier kernels' output.
// Both are no-ops without the launch attribute.
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

// Grid barrier for a grid whose CTAs are all resident (checked at setup). One 32-bit word, never reset: CTA 0 adds
// 2^31 - (n - 1), every other CTA 1, so one barrier adds exactly 2^31 and flips the top bit (the scheme of
// cooperative groups). Called only after pdl_wait(): the kernel before this one has finished, so two kernels never
// use the word at the same time. Under PDL the next kernel launches only after all CTAs of this one triggered, i.e.
// are resident, so a waiting CTA never waits for a CTA that cannot be scheduled.
// Split in two so that a CTA can issue loads between its arrival and its wait: grid_arrive returns the word's old
// value (meaningful in thread 0 only), grid_wait spins until the top bit flipped.
__device__ __forceinline__ unsigned grid_arrive(unsigned* word) {
    __syncthreads();
    unsigned old = 0;
    if (threadIdx.x == 0) {
        const unsigned inc = blockIdx.x == 0 ? 0x80000000u - (gridDim.x - 1) : 1u;
        __threadfence();
        old = atomicAdd(word, inc);
    }
    return old;
}
__device__ __forceinline__ void grid_wait(unsigned* word, unsigned old) {
    if (threadIdx.x == 0) {
        unsigned now;
        do {
            asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(now) : "l"(word) : "memory");
        } while (((old ^ now) & 0x80000000u) == 0);
        __threadfence();
    }
    __syncthreads();
}
__device__ __forceinline__ void grid_sync(unsigned* word) { grid_wait(word, grid_arrive(word)); }

// Weights: 16 bytes, read once, not kept in L1 (lab/stream: equal to .cs, 10% better than plain .nc on small calls).
__device__ __forceinline__ uint4 ldw(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
}

// Data written by other CTAs of the same kernel: read at L2 (L1 is not coherent).
__device__ __forceinline__ float4 ldcg4(const float* p) { return __ldcg(reinterpret_cast<const float4*>(p)); }
__device__ __forceinline__ float ldcg(const float* p) { return __ldcg(p); }

// Drops a 128-byte line from L2 without writing it back (scratch that no one reads again: saves the DRAM write).
__device__ __forceinline__ void discard_l2(const void* p) { asm volatile("discard.global.L2 [%0], 128;" ::"l"(p) : "memory"); }

// L2 eviction priorities (createpolicy) for the .L2::cache_hint forms below: data read once goes first, weights
// reused by every sub-chunk of a prompt chunk stay.
__device__ __forceinline__ uint64_t l2_evict_first() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}
__device__ __forceinline__ uint64_t l2_evict_last() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
}
__device__ __forceinline__ uint4 ldw_hint(const void* p, uint64_t pol) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p), "l"(pol));
    return r;
}

// Asks the TMA unit to bring `bytes` (multiple of 16, 16-byte aligned) into L2. Fire and forget: the SM's own
// request queue stays free for the loads the kernel waits on.
__device__ __forceinline__ void prefetch_l2(const void* p, uint32_t bytes) {
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
}

// Bulk copies global -> shared by the TMA unit, completed on an mbarrier. The weights of a kernel stream this way so
// that the SM's own load queue stays free for the small activation loads (Nsight Compute on the M1 hc kernel: with
// the weights in flight as ordinary loads, the nrows word and the stream reads waited behind them).
__device__ __forceinline__ uint32_t smem_addr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_addr(bar)), "r"(count) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_addr(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
    asm volatile(
        "{\n .reg .pred p;\n WAIT_%=:\n"
        " mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        " @!p bra WAIT_%=;\n}" ::"r"(smem_addr(bar)),
        "r"(parity)
        : "memory");
}
// The destination is this CTA's shared memory (.shared::cta, PTX 8.6). With .shared::cluster ptxas cannot tell a
// local address from another CTA's, and adds a branch per copy to a driver routine for the remote case
// (__cuda_syscall_cp_async_bulk_unicast): that routine's stack made the driver grow every thread's local memory to
// 13,408 bytes the first time a window kernel ran, 870 MiB of the share for the 16-row round (issue #4, 2026-12-20).
__device__ __forceinline__ void tma_load(void* smem, const void* gmem, uint32_t bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                     smem_addr(smem)),
                 "l"(gmem), "r"(bytes), "r"(smem_addr(bar))
                 : "memory");
}
// Non-blocking test of the phase with the given parity.
__device__ __forceinline__ bool mbar_test(uint64_t* bar, uint32_t parity) {
    uint32_t ok;
    asm volatile(
        "{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}"
        : "=r"(ok)
        : "r"(smem_addr(bar)), "r"(parity)
        : "memory");
    return ok != 0;
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_addr(bar)) : "memory");
}
// Orders this CTA's earlier generic-proxy accesses of shared memory before later TMA writes into it.
__device__ __forceinline__ void fence_async_shared() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
// The same for every state space: global data written by other CTAs (seen through a grid barrier) before a TMA
// reads it.
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async;" ::: "memory"); }

// Barrier of the first `n` threads of a CTA (named barrier 1): kernels with a producer warp beside n compute threads.
template <int N>
__device__ __forceinline__ void bar_sync_n() { asm volatile("bar.sync 1, %0;" ::"n"(N) : "memory"); }

// The grid barrier for those n threads (same scheme as grid_arrive / grid_wait).
template <int N>
__device__ __forceinline__ void grid_sync_n(unsigned* word) {
    bar_sync_n<N>();
    if (threadIdx.x == 0) {
        const unsigned inc = blockIdx.x == 0 ? 0x80000000u - (gridDim.x - 1) : 1u;
        __threadfence();
        const unsigned old = atomicAdd(word, inc);
        unsigned now;
        do {
            asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(now) : "l"(word) : "memory");
        } while (((old ^ now) & 0x80000000u) == 0);
        __threadfence();
    }
    bar_sync_n<N>();
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((uint32_t)__cvta_generic_to_shared(smem)), "l"(gmem)
                 : "memory");
}
// ptxas of CUDA 13.0 (sm_121a) assembles cp.async with .L2::cache_hint into LDGSTS that reads UR0:UR1 for the shared
// base and policy pair instead of the pair it set up (13.5 does not): garbage operands, an illegal instruction on the
// GPU (2026-12-20, the Linux build for the DGX Spark's driver 580). Below 13.5 the copies go without the hint: the
// hint only steers L2, the bits are the same. 13.1 to 13.4 were not tried.
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 5)
#define FP4_HC_CP_ASYNC_HINT 1
#else
#define FP4_HC_CP_ASYNC_HINT 0
#endif
__device__ __forceinline__ void cp_async16_hint(void* smem, const void* gmem, uint64_t pol) {
#if FP4_HC_CP_ASYNC_HINT
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"((uint32_t)__cvta_generic_to_shared(smem)),
                 "l"(gmem), "l"(pol)
                 : "memory");
#else
    (void)pol;
    cp_async16(smem, gmem);
#endif
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }
// Waits until at most N committed groups of this thread are still in flight.
template <int N>
__device__ __forceinline__ void cp_async_wait_group() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }

// BF16 bits -> f32 (exact), and two f32 -> one register of two BF16, rounded to nearest even, `lo` in the low half.
__device__ __forceinline__ float bf(uint32_t bits16) { return __uint_as_float(bits16 << 16); }
__device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}
// Round to BF16 and back (the canonical product's input rounding, A1).
__device__ __forceinline__ float round_bf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem_row) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((uint32_t)__cvta_generic_to_shared(smem_row)));
}

// One 64-value chunk: lane (g, t) holds K = 64 c + 16 t .. +15 of row g (a0, a1) and row g + 8 (b0, b1) and of
// its B column; mma i takes K 64 c + 16 t + 4 i .. +3 from every lane t (the lab/stream K0 slot order).
__device__ __forceinline__ void mma_chunk(float (&acc)[4], const uint4& a0, const uint4& a1, const uint4& b0,
                                          const uint4& b1, const uint32_t (&xw)[8]) {
    const uint32_t wa[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    const uint32_t wb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t A[4] = {wa[2 * i], wb[2 * i], wa[2 * i + 1], wb[2 * i + 1]};
        const uint32_t B[2] = {xw[2 * i], xw[2 * i + 1]};
        mma_bf16(acc, A, B);
    }
}

// The safe forms of spec 01 4.8: finite for any argument (exp overflow gives 0 or 1, never inf / inf).
__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

}  // namespace fp4::kdev
