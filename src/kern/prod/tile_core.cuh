// tile_core.cuh - the canonical product of design A1 for MANY activation rows (prompt chunks, design A16): a CTA
// computes a BM x BN tile (weight rows x activation rows) on tensor cores with operands staged in shared memory by
// cp.async. Every output value goes through exactly the mma sequence of prod_core.cuh (same k-slot permutation, the
// same chains of ascending k16 steps, the same pairwise tree), so it has the bits of the 1-row product (A1, F4).
// A policy object says where tiles, rows and results are (dense matrices in prod.cu, grouped experts in moe.cu).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>
#include <utility>

#include "src/kern/prod/k8_core.cuh"
#include "src/kern/prod/prod_core.cuh"
#include "src/kern/prod/ptx.cuh"

namespace fp4::kern::tilecore {

using prodcore::kBF16;
using prodcore::kFP4x2;
using prodcore::kI8A8;
using prodcore::kI8G;
using prodcore::kInt8;
using prodcore::kNVFP4;
using prodcore::kInt4;
using prodcore::f16w;
using prodcore::sfor;
using prodcore::TileRef;

// 16 bytes global -> shared, asynchronous; `valid` false writes 16 zero bytes and reads nothing.
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
// 8 bytes (kI8G group scales), through L1.
__device__ __forceinline__ void cp8(uint32_t dst, const void* src, bool valid) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" ::"r"(dst), "l"(src), "r"(valid ? 8 : 0) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
// The product's mma without `volatile` (ptx.cuh's are volatile): pure register functions, so the compiler may
// schedule shared-memory fragment loads across them. Same instruction, same bits.
__device__ __forceinline__ void mma_f16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// W8A8 (kI8A8): int8 x int8, int32 sums (exact, so the order of the k slots and chains never changes a value).
__device__ __forceinline__ void mma_s8(int (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// kind::mxf4nvf4 (K = 64, one UE4M3 scale per 16 values on both sides; lab/mma): A scales from lanes 4g (row g) and
// 4g + 1 (row g + 8), B scales from lane 4g (column g). The products of codes and scales are exact; the sum truncates
// (lab/mma README).
__device__ __forceinline__ void mma_fp4(float (&d)[4], const uint4& a, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
    asm("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}
// The A scale word of mxf4nvf4 for lane t of an NVFP4 tile in the fragment order's scale layout: words w0, w1 of
// entries 2g, 2g + 1 of the quad hold (row g block b, row g block 2 + b, row g + 8 block b, row g + 8 block 2 + b) for
// b = 0, 1; lane t = 0 takes row g's blocks 0..3, t = 1 row g + 8's (lanes 2, 3 are not read).
__device__ __forceinline__ uint32_t fp4_sfa(uint32_t w0, uint32_t w1, int t) { return __byte_perm(w0, w1, (t & 1) ? 0x7362 : 0x5140); }
__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
// The 4 code bytes of w to f16 pairs, byte p -> o[p] (= ptx::e2m1x2_to_f16x2(w >> 8 p), the same conversion): the
// bytes as b8 operands let ptxas select them inside the conversion instead of shifting each one out first.
__device__ __forceinline__ void e2m1x8_to_f16x2(uint32_t w, uint32_t (&o)[4]) {
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1; cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(o[0]), "=r"(o[1]), "=r"(o[2]), "=r"(o[3])
        : "r"(w));
}

// One CTA = WM x WN warps; a warp computes MI m16 tiles x NI n8 tiles. C = the matrix's K-plan chains (1, 2, 4, 8),
// a template parameter because the pairwise tree keeps log2(C) finished partial sums in registers. ST stages of one
// 64-value K step each. Shared memory per stage: the A tiles (BF16: BM rows x 128 B; NVFP4: BM/16 tiles x 512 B of
// codes; int8: BM/16 tiles x 2,048 B, the 1,024 code bytes decoded in place to bf16 fragments) and BN activation rows
// x 128 B. NVFP4 scale blocks (256 B per tile and group of 4 steps) go to a ring of 2.
// kFP4x2 (src/nano option prompt_moe4): NVFP4 weight tiles as kNVFP4 against activation rows held as two NVFP4 terms
// (per row and K step 64 B, lane t's 16 at 16 t; after the row's code bytes 32 B of E4M3 block scales per group of 4
// steps, copied into the ring behind the weight scales), one kind::mxf4nvf4 per term into the same accumulator. It
// has no 1-row counterpart: its sums are not A1's.
// C2 (optional): a second chain count for jobs the policy marks `alt` (two matrices with different K-plans in one
// persistent kernel, e.g. an expert's gate+up and its down product).
// U (optional): K steps per barrier, 1 or 2 (then every chain needs an even number of K steps). The loads run ST - U
// steps ahead.
// S2 (optional, kNVFP4 / kFP4x2 weights; src/nano option expert_s2, lever 61): the weight tiles' scales in the 2-bit form
// of prod_core's tile_nvfp4s2 (TileRef::s = the tile's K/8 step bytes, then its 16 base bytes). A tile's ring entry per
// group of 4 steps is 48 bytes (that quad's 32 step bytes, the bases) instead of 256; the scales computed from them are
// the E4M3 values of the form without S2, so the same bits.
template <int FMT, int C, int WM, int WN, int MI, int NI, int ST, int MINB = 1, int C2 = C, int U = 1, bool S2 = false>
struct Cfg {
    // MINB: CTAs per SM the registers must allow (__launch_bounds__).
    static constexpr int kFmt = FMT, kC = C, kC2 = C2, kWM = WM, kWN = WN, kMI = MI, kNI = NI, kST = ST, kMinB = MINB;
    static constexpr int kU = U;
    static_assert((U == 1 || U == 2) && ST > U);
    static constexpr bool kFP4W = f16w(FMT) || FMT == kFP4x2;   // NVFP4's weight tiles (codes, scale ring; kInt4 too)
    static constexpr bool kS2 = S2;
    static_assert(!S2 || (kFP4W && FMT != kInt4), "S2: NVFP4 weight tiles only");
    static constexpr int SCH = S2 ? 3 : 16;   // 16-byte scale chunks per tile and group of 4 steps
    static_assert(!kFP4W || ST <= 5, "the scale ring holds 2 groups of 4 steps: loads at most 4 steps ahead");
    static constexpr int BM = WM * MI * 16, BN = WN * NI * 8, NT = 32 * WM * WN;
    static constexpr int M16 = BM / 16;
    static constexpr bool I8X = FMT == kI8A8 || FMT == kI8G;   // int8 activation rows
    static constexpr int ABYTES = kFP4W ? M16 * 512 : I8X ? M16 * 1024 : BM * 128;
    // kFP4x2 activation rows per K step: 64 bytes (lane t's 16 at 16 t: term 0 b0 b1, term 1 b0 b1); per group of 4
    // steps 32 bytes of scales (step s: term 0's word, term 1's word), in the scale ring after the weight scales.
    static constexpr int BROW = I8X || FMT == kFP4x2 ? 64 : 128;   // activation bytes per row and K step
    static constexpr int BBYTES = BN * BROW;
    static constexpr int SBYTES = FMT == kI8G ? BN * 8 : 0;   // kI8G: the two group scales of each row and K step
    using Acc = std::conditional_t<FMT == kI8A8, int, float>;   // accumulator (raw sums the store receives)
    static constexpr int STAGE = ABYTES + BBYTES + SBYTES;
    static constexpr int SRINGA = kFP4W ? M16 * SCH * 16 : 0;
    static constexpr int SRING = SRINGA + (FMT == kFP4x2 ? BN * 32 : 0);   // one scale slot (the ring has two)
    static constexpr int ST_BYTES = ST * STAGE + 2 * SRING;
    static constexpr int LC = C == 1 ? 0 : C == 2 ? 1 : C == 4 ? 2 : 3;
    static constexpr int LC2 = C2 == 1 ? 0 : C2 == 2 ? 1 : C2 == 4 ? 2 : 3;
    static constexpr int LCM = LC > LC2 ? LC : LC2;   // stack levels held
    // 16-byte chunk c of row r is stored at chunk c ^ swz(r): the fragment loads of 8 lanes (2 rows x 4 quads)
    // then hit 8 different bank groups. BF16 (and int8: bf16 rows) lanes read chunks 2t, 2t+1; NVFP4 activation
    // lanes read t, 4 + t.
    static constexpr int BSWZ = f16w(FMT) ? 4 : FMT == kFP4x2 ? 0 : 1;
    static_assert(C == 1 || C == 2 || C == 4 || C == 8);
    static_assert(C2 == 1 || C2 == 2 || C2 == 4 || C2 == 8);
    static_assert(NT % 32 == 0);
    static_assert(FMT != kI8G || BN <= NT, "kI8G: one scale copy per thread and row");
};

// One unit of work of a CTA: m16 tiles m16_0 .. m16_0 + BM/16 - 1 against activation columns n0 .. n0 + BN - 1.
// `aux` is the policy's own (an expert index, a group).
struct Job {
    int m16_0, n0, aux;
};

// Policy P (all called after the PDL wait):
//   int jobs()                           number of jobs (reads per-step values such as n_live or expert counts)
//   Job job(int i)                       job i < jobs(); the order decides what CTAs in flight share in L2
//   bool m16_valid(const Job&, int m16)  the tile exists
//   TileRef tile(const Job&, int m16)    as prod_core (BF16: rows valid in the tile; NVFP4: codes, scales; int8:
//                                        w = the tile's codes, K/64 steps of 1,024 bytes, rows = 16)
//   int ncols(const Job&)                optional: columns of the job that have rows (n8 tiles beyond are skipped)
//   const uint16_t* xrow(const Job&, int col)   16-bit activation row of absolute column col (rounded as A1 says)
//                                        or nullptr (zeros)
//   void store(const Job&, int m16, int col, int r, float v_r, float v_r8)
//                                        raw f32 sums of tile rows r and r + 8 for column col; called for every
//                                        column of the job's range, also those without a row
// Optional, for persistent kernels that run two products with a dependency (detected by `requires`):
//   bool alt(const Job&)                 the job uses Cfg::kC2 chains (default: kC)
//   int ksteps(const Job&)               64-value K steps of the job (default K / 64; >= ST; chains a multiple of U)
//   void wait(const Job&)                called by every thread at the same point before the job's first operand
//                                        loads (e.g. spin until the jobs that write its activation rows have
//                                        finished); all threads call it, so it may use __syncthreads()
//   void finish(const Job&)              called by one thread once the CTA passed a barrier after every thread's
//                                        stores of the job (at the start of the CTA's next job, or after its
//                                        last): may publish a counter with a release operation (cumulative: it
//                                        orders the CTA's stores before the barrier too)
// Optional epilogue with hoisted loads (instead of store(Job, ...)): per job and thread E e = epilogue(job), per
// column V v = column(e, col) (all of the thread's columns first), then store(e, v, m16, col, r, v_r, v_r8).
//
// Optional row gate (prod.h RowGate): `void gate_exit() const` present = the kernel skips the PDL wait at its start
// (jobs() must wait for what the job reads, Gate::wait) and calls gate_exit() in every thread at its end.
//
// The kernel is persistent: CTA b runs jobs b, b + gridDim.x, ... and its cp.async pipeline runs across job
// boundaries, so the next job's first steps load while the current one finishes and stores.

// The row gate's device side (prod.h RowGate), for policies whose jobs() waits for the rows of its CTA's job.
struct Gate {
    unsigned* done;
    int nwords;
    unsigned* exits;
    // Every thread of the CTA: warp 0 polls the words (acquire) until min(done) >= end; the barrier passes the order
    // on to the CTA's later loads (as tile_core's wait hooks do).
    __device__ void wait(unsigned end) const {
        if (threadIdx.x < 32) {
            for (;;) {
                unsigned v = 0xffffffffu;
                for (int i = static_cast<int>(threadIdx.x); i < nwords; i += 32) {
                    unsigned w;
                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(w) : "l"(done + i) : "memory");
                    v = min(v, w);
                }
                if (__reduce_min_sync(0xffffffffu, v) >= end) break;
                __nanosleep(400);
            }
        }
        __syncthreads();
    }
    // At the CTA's end: the CTA that exits last waits for the kernel before (so this grid completes after it: the
    // PDL chain stays transitive, and its last stores to `done` are done) and zeroes the words for the next launch.
    __device__ void exit() const {
        if (threadIdx.x != 0) return;
        unsigned prev;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(prev) : "l"(exits) : "memory");
        if (prev != gridDim.x - 1) return;
        ptx::pdl_wait();
        for (int i = 0; i < nwords; ++i) done[i] = 0;
        *exits = 0;
    }
};

template <class G>
struct Prep {
    const uint16_t* rowp[G::BN];
    const float* scp[G::kFmt == kI8G ? G::BN : 1];   // kI8G: the rows' group scales
    const uint8_t* aw[G::M16];
    const uint8_t* as[G::M16];
    int arows[G::M16];
    Job job;
};
// A policy may ask for shared memory of its own (static constexpr int kXSmem): epilogue(job, xs) gets it, and after
// the job's stores and a barrier every thread calls tile_out(e, xs) (e.g. to requantize the job's outputs).
// Deferred (static constexpr int kOutPieces = N as well, and tile_out_piece(e, xs, k) for k < N, whose pieces together
// do what tile_out does): the job's tile_out runs in N pieces inside the CTA's next job, one in each of its first N
// phases, so its work overlaps that job's loads and mma instead of holding the CTA up (the tensor cores idle through an
// epilogue). xs is safe: the next job's first phase follows a barrier after the stores, and its own stores follow its
// last phase's barrier (N < its phases; a shorter job finishes the pieces before it stores). The CTA's last job runs
// its pieces after the loop. Not with finish(): it would publish a job whose tile_out has not run.
template <class P>
__host__ __device__ constexpr int xsmem() {
    if constexpr (requires { P::kXSmem; }) return P::kXSmem;
    else return 0;
}
template <class P>
__host__ __device__ constexpr int out_pieces() {
    if constexpr (requires { P::kOutPieces; }) return P::kOutPieces;
    else return 0;
}
// The type of epilogue(job, xs) (int for policies without shared memory of their own).
template <class P, bool = (xsmem<P>() > 0)>
struct OutCtx {
    using type = int;
};
template <class P>
struct OutCtx<P, true> {
    using type = decltype(std::declval<const P&>().epilogue(std::declval<const Job&>(), std::declval<uint8_t*>()));
};
template <class G>
__host__ __device__ constexpr int prep_offset() {
    return (G::ST_BYTES + 2 * static_cast<int>(sizeof(Prep<G>)) + 15) & ~15;
}
template <class G, class P = void>
constexpr int smem_bytes() {
    if constexpr (!std::is_void_v<P>)
        if constexpr (xsmem<P>() > 0) return prep_offset<G>() + xsmem<P>();
    return G::ST_BYTES + 2 * static_cast<int>(sizeof(Prep<G>));
}

template <class G, class P>
__device__ __forceinline__ void gemm(P& pol, const int K, uint8_t* smem) {
    constexpr int FMT = G::kFmt, C = G::kC, MI = G::kMI, NI = G::kNI, ST = G::kST, WM = G::kWM;
    constexpr int BN = G::BN, NT = G::NT, M16 = G::M16, LCM = G::LCM, BSWZ = G::BSWZ;
    constexpr bool kAlt = requires(const P& q, const Job& j) { q.alt(j); };
    constexpr bool kKsteps = requires(const P& q, const Job& j) { q.ksteps(j); };
    constexpr bool kWait = requires(const P& q, const Job& j) { q.wait(j); };
    constexpr bool kFinish = requires(const P& q, const Job& j) { q.finish(j); };
    constexpr bool kOut = xsmem<P>() > 0;   // epilogue(job, xs), then all threads: barrier, tile_out(e, xs)
    constexpr int kPieces = kOut ? out_pieces<P>() : 0;   // > 0: tile_out deferred into the next job's phases
    constexpr bool kCtx = kOut || requires(const P& q, const Job& j) { q.epilogue(j); };
    auto ksteps = [&](const Job& j) -> int {
        if constexpr (kKsteps) return pol.ksteps(j);
        else return K >> 6;
    };
    // Policies with ncols() skip the n8 tiles without rows (one branch per step; costs code size, so dense
    // policies, whose jobs are full but for the last, leave it out).
    constexpr bool kSkip = requires(const P& q, const Job& j) { q.ncols(j); };
    // Row-gated policies (Gate below) wait in jobs() for the rows they read instead of the PDL wait.
    constexpr bool kGate = requires(const P& q) { q.gate_exit(); };
    ptx::pdl_trigger();
    if constexpr (!kGate) ptx::pdl_wait();
    const int njobs = pol.jobs();
    const int mine = njobs > static_cast<int>(blockIdx.x) ? (njobs - 1 - static_cast<int>(blockIdx.x)) / gridDim.x + 1 : 0;
    if (mine == 0) {
        if constexpr (kGate) pol.gate_exit();
        return;
    }

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wm = warp % WM, wn = warp / WM;
    const uint32_t sbase = smem_addr(smem);
    Prep<G>* prep = reinterpret_cast<Prep<G>*>(smem + G::ST_BYTES);

    // Job j of this CTA into prep[j & 1]: its tiles and activation row pointers (written by the first warps only:
    // the others do not read the job).
    constexpr int PW = ((BN > M16 ? BN : M16) + 31) / 32 * 32;
    auto prepare = [&](int j) {
        if (PW < NT && tid >= PW) return;
        Prep<G>& p = prep[j & 1];
        const Job jb = pol.job(static_cast<int>(blockIdx.x) + j * static_cast<int>(gridDim.x));
        for (int c = tid; c < BN; c += PW) p.rowp[c] = pol.xrow(jb, jb.n0 + c);
        if constexpr (FMT == kI8G)
            for (int c = tid; c < BN; c += PW) p.scp[c] = pol.xscale(jb, jb.n0 + c);
        for (int m = tid; m < M16; m += PW) {
            const bool v = pol.m16_valid(jb, jb.m16_0 + m);
            const TileRef tr = v ? pol.tile(jb, jb.m16_0 + m) : TileRef{nullptr, nullptr, 0};
            p.aw[m] = tr.w, p.as[m] = tr.s, p.arows[m] = v ? tr.rows : 0;
        }
        if (tid == 0) p.job = jb;
    };

    // Copy plan. Every thread issues the same copies at every K step: their shared offsets are fixed per thread,
    // their global sources are set once per job (refresh) and advance by a fixed stride per step, so a step's loads
    // are an add and a cp.async each, back to back (ptxas pads each run of cp.async with 3 dummy instructions).
    // B: thread tid copies chunk tid & 7 of rows tid / 8 + j NT / 8 (rows past the tile skipped).
    // W8A8: 64-byte int8 rows, thread tid copies chunk tid & 3 of rows tid / 4 + j NT / 4 (no swizzle: the fragment
    // loads of 8 lanes read 2 whole rows).
    constexpr int BCH = G::BROW / 16, BROW = G::BROW;   // 16-byte chunks per row and step
    constexpr int RSTEP = NT / BCH;
    constexpr int BROWS = (BN + RSTEP - 1) / RSTEP;
    // A: item q = tid + j NT; item q + NT lies ADST NT bytes after item q in the stage.
    // BF16: item q is chunk c = 2 t + ih of rows g and g + 8 of one m16 tile (bits of q: t 0-1, g 2, ih 3, g 4-5,
    // tile 6-); one warp's copies cover 4 whole 128-byte rows. When the step has landed, the thread that copied the
    // two chunks rewrites them in place as the fragment quads {a0 b0 a1 b1} (in row g's slot) and {a2 b2 a3 b3} (in
    // row g + 8's slot), a: row g, b: row g + 8, so that a lane's A fragment of k16 step i is one 16-byte load
    // without register moves.
    // int8: one warp per m16 tile and step (item q: tile q / 32, l = q % 32). Unit u (0..31) = mma lane u's 32 code
    // bytes of the step (row g values 16 t .. 16 t + 15, then row g + 8 the same; k8.h). Its two halves land in the
    // first two 16-byte slots of unit u's 64-byte region (half h at chunk h ^ sw(u), sw(u) = (u / 2) % 4: the 8 lanes
    // of a quarter warp hit 8 bank groups). Copies are by contiguous 16-byte pieces (lane l: pieces l and 32 + l), so
    // every 32-byte sector is read once; after the wait and a __syncwarp, lane l decodes unit l in place into the four
    // A fragments of the step's k16 steps (k16 step i of mma lane (g, t) = K 16 t + 4 i .. + 3 of rows g, g + 8, the
    // order of k8_core and prod_core's K0), fragment i at chunk i ^ sw(l). The decoded values are K0's on the
    // expanded weights, so the sums are K8's bits (A1).
    // NVFP4: item q is code chunk q % 32 of m16 tile q / 32 (a warp copies one tile's 512 contiguous bytes of the
    // step), at q 16 in the stage; scale item q (< M16 16, every 4 steps) is chunk q % 16 of tile q / 16's group
    // of 4 steps, at q 16 in the ring slot.
    // W8A8: as int8 (lane l of a warp: pieces l and 32 + l of the tile's 1,024 bytes), but the codes stay as they are
    // (excess-128, flipped to two's complement in registers): unit u (mma lane u's 32 bytes) at u 32 in the tile, its
    // half h at 16 (h ^ ((u >> 2) & 1)) (the 8 lanes of a quarter warp hit 8 bank groups).
    // W8A8 groups (kI8G): the tile's rows in natural k order, rows g and g + 8 in region g (128 bytes): piece p of the
    // step (unit p / 2, half p % 2: row p / 8 + 8 (p % 2), values 16 ((p / 2) % 4) ..) at chunk (p % 8) ^ f(p / 8),
    // f(g) = (g & 1) | ((g & 2) << 1), so the 8-byte group loads of a half warp (rows g = 0..3) hit 32 banks once.
    // Scales: thread tid < BN copies row tid's 8 bytes (groups 2 s, 2 s + 1) after the stage's activation rows.
    constexpr int AITEMS = FMT == kBF16 ? M16 * 64 : M16 * 32;
    constexpr int AROWS = (AITEMS + NT - 1) / NT;
    constexpr int ADST = FMT == kBF16 ? 32 : G::kFP4W ? 16 : G::I8X ? 32 : 64;
    constexpr int ASTEP = FMT == kBF16 ? 128 : G::kFP4W ? 512 : 1024;   // source bytes per K step
    constexpr int SITEMS = G::kFP4W ? M16 * G::SCH : 0;   // S2: chunk q % 3 of tile q / 3 (0, 1: steps, 2: bases)
    static_assert(FMT != kFP4x2 || 2 * BN <= NT, "kFP4x2: one thread per 16 bytes of activation scales");
    constexpr int SROWS = (SITEMS + NT - 1) / NT;
    static_assert(FMT != kBF16 || NT % 64 == 0, "BF16 items of one thread must share g, ih and t");
    const int cb = tid & (BCH - 1), rb = tid / BCH;
    auto aitem = [&](int q, int& ti, int& gg, int& c) {
        ti = q >> 6, gg = ((q >> 2) & 1) | (((q >> 4) & 3) << 1), c = 2 * (q & 3) + ((q >> 3) & 1);
    };
    const uint32_t boff = BROW == 64 ? G::ABYTES + rb * 64 + cb * 16
                                       : G::ABYTES + rb * 128 + ((cb ^ ((rb & 1) * BSWZ)) * 16);   // RSTEP is even: same parity
    uint32_t aoff;   // item tid's (first) 16-byte slot in a stage
    if constexpr (FMT == kBF16) {
        int ti, gg, c;
        aitem(tid, ti, gg, c);
        aoff = (ti * 16 + gg) * 128 + ((c ^ (gg & 1)) * 16);
    } else if constexpr (FMT == kInt8) {
        const int u = lane >> 1;   // copy 0 of lane l: half l % 2 of unit l / 2; copy 1 (unit u + 16) 1,024 B later
        aoff = warp * 2048 + u * 64 + 16 * ((lane & 1) ^ ((u >> 1) & 3));
    } else if constexpr (FMT == kI8A8) {
        const int u = lane >> 1;   // copy 0: half l % 2 of unit l / 2; copy 1 (unit u + 16, the same swizzle) 512 B later
        aoff = warp * 1024 + u * 32 + 16 * ((lane & 1) ^ ((u >> 2) & 1));
    } else if constexpr (FMT == kI8G) {
        const int gg = lane >> 3;   // copy 0: piece l; copy 1 (piece 32 + l, region g + 4: the same f) 512 B later
        aoff = warp * 1024 + gg * 128 + 16 * ((lane & 7) ^ ((gg & 1) | ((gg & 2) << 1)));
    } else {
        aoff = tid * 16;
    }
    // Zero-filling copies (no row or tile) read nothing; their source is `safe` plus the step offset, an address
    // inside the first job's operands (set after the first prepare).
    const uint8_t* safe = nullptr;

    // Stage loads in order: job lj, K step lst. The copy sources of a job are taken from prep[lj & 1] into
    // registers when its first step is loaded (refresh); the prep of the job after it is written after that phase.
    int lj = 0, lst = 0, lslot = 0, lgrp = 0, lsteps = K >> 6;   // lsteps: K steps of job lj
    int pq = 0;   // the job whose prep is written after the current phase (0: none)
    const uint8_t* bsrc[BROWS];
    const uint8_t* asrc[AROWS];
    const uint8_t* asrc8[FMT == kBF16 ? AROWS : 1];   // BF16: row g + 8
    const uint8_t* ssrc[SROWS > 0 ? SROWS : 1];
    uint32_t sstep[G::kS2 && SROWS > 0 ? SROWS : 1];   // S2: source bytes per group of 4 steps (32 steps, 0 bases)
    bool bok[BROWS], aok[AROWS], aok8[FMT == kBF16 ? AROWS : 1], sok[SROWS > 0 ? SROWS : 1];
    const uint8_t* gsrc = nullptr;   // kI8G: row tid's group scales
    bool gok = false;
    const uint8_t* bssrc = nullptr;   // kFP4x2: this thread's 16 bytes of activation scales (row tid / 2)
    bool bsok = false;
    auto refresh = [&]() {
        const Prep<G>& p = prep[lj & 1];
        pq = lj + 1;
        if constexpr (kWait) pol.wait(p.job);
        lsteps = ksteps(p.job);
        const int kj = lsteps * 64;   // the job's K
#pragma unroll
        for (int j = 0; j < BROWS; ++j) {
            const int r = rb + j * RSTEP;
            const uint16_t* q = BN % RSTEP == 0 || r < BN ? p.rowp[r] : nullptr;
            bok[j] = q != nullptr;
            bsrc[j] = q ? reinterpret_cast<const uint8_t*>(q + cb * 8) : safe;
        }
        if constexpr (FMT == kI8G) {
            const float* q = tid < BN ? p.scp[tid] : nullptr;
            gok = q != nullptr;
            gsrc = q ? reinterpret_cast<const uint8_t*>(q) : safe;
        }
        if constexpr (FMT == kFP4x2) {   // a row's scales follow its kj code bytes
            const uint16_t* q = tid < 2 * BN ? p.rowp[tid >> 1] : nullptr;
            bsok = q != nullptr;
            bssrc = q ? reinterpret_cast<const uint8_t*>(q) + kj + (tid & 1) * 16 : safe;
        }
#pragma unroll
        for (int j = 0; j < AROWS; ++j) {
            const int q = tid + j * NT;
            const bool in = AITEMS % NT == 0 || q < AITEMS;
            if constexpr (FMT == kBF16) {
                int ti, gg, c;
                aitem(q, ti, gg, c);
                const int rows = in ? p.arows[ti] : 0;
                const uint8_t* b = rows > 0 ? p.aw[ti] + static_cast<size_t>(gg) * kj * 2 + c * 16 : nullptr;
                aok[j] = gg < rows, aok8[j] = gg + 8 < rows;
                asrc[j] = aok[j] ? b : safe;
                asrc8[j] = aok8[j] ? b + static_cast<size_t>(8) * kj * 2 : safe;
            } else {
                const int ti = q >> 5;
                aok[j] = in && p.arows[ti] > 0;
                asrc[j] = aok[j] ? p.aw[ti] + (q & 31) * 16 : safe;   // int8: + 512 for the second copy
            }
        }
#pragma unroll
        for (int j = 0; j < SROWS; ++j) {
            const int q = tid + j * NT, ti = q / G::SCH;
            sok[j] = (SITEMS % NT == 0 || q < SITEMS) && p.arows[ti] > 0;
            if constexpr (G::kS2) {
                const int c = q - ti * 3;
                sstep[j] = c < 2 ? 32 : 0;
                ssrc[j] = sok[j] ? p.as[ti] + (c < 2 ? 16 * c : kj >> 3) : safe;
            } else {
                ssrc[j] = sok[j] ? p.as[ti] + (q & 15) * 16 : safe;
            }
        }
    };
    auto load_next = [&]() {
        if (lst == 0) refresh();
        const uint32_t sb = sbase + lslot * G::STAGE;
#pragma unroll
        for (int j = 0; j < BROWS; ++j)
            if (BN % RSTEP == 0 || rb + j * RSTEP < BN)
                cp16(sb + boff + j * RSTEP * BROW, bsrc[j] + static_cast<uint32_t>(lst) * BROW, bok[j]);
#pragma unroll
        for (int j = 0; j < AROWS; ++j) {
            if (AITEMS % NT != 0 && tid + j * NT >= AITEMS) break;
            const uint32_t d = sb + aoff + j * NT * ADST;
            const uint8_t* s = asrc[j] + static_cast<uint32_t>(lst) * ASTEP;
            if constexpr (FMT == kBF16) {
                cp16(d, s, aok[j]);
                cp16(d + 8 * 128, asrc8[j] + static_cast<uint32_t>(lst) * ASTEP, aok8[j]);
            } else if constexpr (FMT == kInt8) {
                cp16(d, s, aok[j]);
                cp16(d + 1024, s + 512, aok[j]);
            } else if constexpr (G::I8X) {
                cp16(d, s, aok[j]);
                cp16(d + 512, s + 512, aok[j]);
            } else {
                cp16(d, s, aok[j]);
            }
        }
        if constexpr (FMT == kI8G)
            if (tid < BN) cp8(sb + G::ABYTES + G::BBYTES + tid * 8, gsrc + static_cast<uint32_t>(lst) * 8, gok);
        if constexpr (G::kFP4W) {
            if ((lst & 3) == 0) {
                const uint32_t d = sbase + ST * G::STAGE + (lgrp & 1) * G::SRING + tid * 16;
#pragma unroll
                for (int j = 0; j < SROWS; ++j)
                    if (SITEMS % NT == 0 || tid + j * NT < SITEMS)
                        cp16(d + j * NT * 16, ssrc[j] + static_cast<uint32_t>(lst >> 2) * (G::kS2 ? sstep[j] : 256u), sok[j]);
                if constexpr (FMT == kFP4x2)
                    if (tid < 2 * BN) cp16(d + G::SRINGA, bssrc + static_cast<uint32_t>(lst >> 2) * 32, bsok);
                ++lgrp;
            }
        }
        if (++lslot == ST) lslot = 0;
        if (++lst == lsteps) lst = 0, ++lj;
    };

    // BF16: this thread's own landed A chunks of stage `slot` rewritten as fragment quads; int8: its own code bytes
    // decoded to bf16 fragments (before the barrier that publishes the stage).
    auto permute = [&](int slot) {
        if constexpr (FMT == kBF16) {
            uint8_t* sa = smem + slot * G::STAGE + aoff;
#pragma unroll
            for (int j = 0; j < AROWS; ++j) {
                if (AITEMS % NT != 0 && tid + j * NT >= AITEMS) break;
                uint4* pa = reinterpret_cast<uint4*>(sa + j * NT * ADST);
                uint4* pb = pa + 8 * 128 / 16;
                const uint4 a = *pa, b = *pb;
                *pa = make_uint4(a.x, b.x, a.y, b.y);
                *pb = make_uint4(a.z, b.z, a.w, b.w);
            }
        } else if constexpr (FMT == kInt8) {
            uint8_t* sa = smem + slot * G::STAGE;
#pragma unroll
            for (int j = 0; j < AROWS; ++j) {
                const int q = tid + j * NT;
                if (AITEMS % NT != 0 && q >= AITEMS) break;
                const int l = q & 31, sw = (l >> 1) & 3;
                uint4* pr = reinterpret_cast<uint4*>(sa + q * 64);   // tile q / 32, unit l
                __syncwarp();   // unit l's two halves were copied by lanes 2 (l % 16) and 2 (l % 16) + 1 (warp-uniform)
                uint32_t wa[8], wb[8];
                k8core::dec16(pr[sw], wa);   // the exact decode of the 1..32-row loop
                k8core::dec16(pr[1 ^ sw], wb);
#pragma unroll
                for (int i = 0; i < 4; ++i) pr[i ^ sw] = make_uint4(wa[2 * i], wb[2 * i], wa[2 * i + 1], wb[2 * i + 1]);
            }
        }
    };

    using Acc = typename G::Acc;
    Acc cur[MI][NI][4];
    Acc stk[LCM > 0 ? LCM : 1][MI][NI][4];
    auto zero = [&]() {
#pragma unroll
        for (int mi = 0; mi < MI; ++mi)
#pragma unroll
            for (int ni = 0; ni < NI; ++ni)
#pragma unroll
                for (int e = 0; e < 4; ++e) cur[mi][ni][e] = Acc(0);
    };
    zero();

    // One K step in two halves: the fragments of k16 steps 2h and 2h + 1 (BF16: chunk 2t + h of each row; NVFP4:
    // activation chunk 4h + t, code words 2h, 2h + 1), then their mma with the k16 step outermost, so that MI x NI
    // independent mma lie between two that share an accumulator. Each accumulator sees i = 0, 1, 2, 3 in order (A1).
    // Half the fragment registers of a whole step stay live.
    int cgrp = 0, na = 0;   // scale ring slot of the computed step; n8 tiles of this warp with rows (current job)
    auto compute = [&](int slot, int st) {
        const uint8_t* As = smem + slot * G::STAGE;
        const uint8_t* Bs = As + G::ABYTES;
        if constexpr (FMT == kFP4x2) {
            // One K step = one mxf4nvf4 per activation term: term 0, then term 1 into the same accumulator, MI x NI
            // independent mma between two that share one.
            const uint8_t* ring = smem + ST * G::STAGE + (cgrp & 1) * G::SRING;
            uint4 wv[MI];
            uint32_t sfa[MI];
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                const int tl = wm * MI + mi;
                wv[mi] = *reinterpret_cast<const uint4*>(As + tl * 512 + lane * 16);
                if constexpr (G::kS2) {
                    // lane t = 0 / 1: row g / g + 8, its blocks 0, 1 (the step's first 32 values) and 2, 3 as E4M3 bytes
                    // of 2^(E - 15 + step), from f16 by an exact conversion
                    const uint8_t* sr = ring + tl * 48;
                    const uint32_t d = sr[4 * g + (st & 3)] >> (4 * (t & 1)), e = sr[32 + 2 * g + (t & 1)];
                    const uint32_t f = ((e + (d & 3u)) | ((e + ((d >> 2) & 3u)) << 16)) << 10;
                    sfa[mi] = __byte_perm(ptx::f16x2_to_e4m3x2(f), 0, 0x1100);
                } else {
                    const uint8_t* sr = ring + tl * 256 + (st & 3) * 4;
                    sfa[mi] = fp4_sfa(*reinterpret_cast<const uint32_t*>(sr + 2 * g * 16), *reinterpret_cast<const uint32_t*>(sr + (2 * g + 1) * 16), t);
                }
            }
            uint4 xv[NI];
            uint2 sv[NI];
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                const int col = wn * NI * 8 + ni * 8 + g;
                xv[ni] = *reinterpret_cast<const uint4*>(Bs + col * 64 + 16 * t);
                sv[ni] = *reinterpret_cast<const uint2*>(ring + G::SRINGA + col * 32 + (st & 3) * 8);
            }
            auto mmas = [&](auto nn) {
                constexpr int NN = decltype(nn)::value;
#pragma unroll
                for (int term = 0; term < 2; ++term)
#pragma unroll
                    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                        for (int ni = 0; ni < NN; ++ni)
                            mma_fp4(cur[mi][ni], wv[mi], term ? xv[ni].z : xv[ni].x, term ? xv[ni].w : xv[ni].y, sfa[mi],
                                    term ? sv[ni].y : sv[ni].x);
            };
            if constexpr (!kSkip) mmas(std::integral_constant<int, NI>{});
            else if (na >= NI) mmas(std::integral_constant<int, NI>{});
            else sfor<NI>([&](auto k) {
                if constexpr (decltype(k)::value > 0)
                    if (na == decltype(k)::value) mmas(k);
            });
            if ((st & 3) == 3) ++cgrp;
        } else if constexpr (FMT == kI8G) {
            // W8A8 groups: mma i of the step = group 2 s + i. Lane (g, t): A row g values 32 i + 8 t .. + 7 (8 bytes:
            // words a0, a2) and row g + 8 the same (a1, a3); B its 16 group-order bytes (k8.h: words 2 i, 2 i + 1 =
            // the same values of column g); scales of columns 2 t, 2 t + 1 (groups 2 s, 2 s + 1). mma_s8g adds
            // float(sum) 2^e into the accumulator: groups ascending, as k8_core's loop.
            const uint8_t* Ss = Bs + G::BBYTES;
            uint32_t xb[NI][4];
            float4 sv[NI];
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                const int c0 = wn * NI * 8 + ni * 8;
                const uint4 v = *reinterpret_cast<const uint4*>(Bs + (c0 + g) * 64 + t * 16);
                xb[ni][0] = v.x, xb[ni][1] = v.y, xb[ni][2] = v.z, xb[ni][3] = v.w;
                sv[ni] = *reinterpret_cast<const float4*>(Ss + (c0 + 2 * t) * 8);
            }
            const int f = (g & 1) | ((g & 2) << 1);
            constexpr uint32_t kX = 0x80808080u;
            auto mmas = [&](auto nn) {
                constexpr int NN = decltype(nn)::value;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    uint32_t ar[MI][4];
                    const int j = 2 * i + (t >> 1);   // the 16-value piece of rows g, g + 8
#pragma unroll
                    for (int mi = 0; mi < MI; ++mi) {
                        const uint8_t* u = As + (wm * MI + mi) * 1024 + g * 128 + 8 * (t & 1);
                        const uint2 lo = *reinterpret_cast<const uint2*>(u + ((2 * j) ^ f) * 16);
                        const uint2 hi = *reinterpret_cast<const uint2*>(u + ((2 * j + 1) ^ f) * 16);
                        ar[mi][0] = lo.x ^ kX, ar[mi][1] = hi.x ^ kX, ar[mi][2] = lo.y ^ kX, ar[mi][3] = hi.y ^ kX;
                    }
#pragma unroll
                    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                        for (int ni = 0; ni < NN; ++ni) {
                            const uint32_t B[2] = {xb[ni][2 * i], xb[ni][2 * i + 1]};
                            k8core::mma_s8g(cur[mi][ni], ar[mi], B, i ? sv[ni].y : sv[ni].x, i ? sv[ni].w : sv[ni].z);
                        }
                }
            };
            if constexpr (!kSkip) mmas(std::integral_constant<int, NI>{});
            else if (na >= NI) mmas(std::integral_constant<int, NI>{});
            else sfor<NI>([&](auto k) {
                if constexpr (decltype(k)::value > 0)
                    if (na == decltype(k)::value) mmas(k);
            });
        } else if constexpr (FMT == kI8A8) {
            // W8A8: lane (g, t) holds K 16 t .. 16 t + 15 of the step for weight rows g, g + 8 (two 16-byte halves)
            // and for its activation column g; k32 step i takes words 2 i, 2 i + 1 of each (the same k slots on both
            // sides: any common permutation gives the same exact integer sum).
            uint32_t xb[NI][4];
#pragma unroll
            for (int ni = 0; ni < NI; ++ni) {
                const int col = wn * NI * 8 + ni * 8 + g;
                const uint4 v = *reinterpret_cast<const uint4*>(Bs + col * 64 + t * 16);
                xb[ni][0] = v.x, xb[ni][1] = v.y, xb[ni][2] = v.z, xb[ni][3] = v.w;
            }
            uint32_t ar[MI][4], ar8[MI][4];
            const int sw = (lane >> 2) & 1;
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                const uint8_t* u = As + (wm * MI + mi) * 1024 + lane * 32;
                const uint4 a = *reinterpret_cast<const uint4*>(u + 16 * sw);
                const uint4 b = *reinterpret_cast<const uint4*>(u + 16 * (1 ^ sw));
                constexpr uint32_t kX = 0x80808080u;   // excess-128 -> two's complement, per byte
                ar[mi][0] = a.x ^ kX, ar[mi][1] = a.y ^ kX, ar[mi][2] = a.z ^ kX, ar[mi][3] = a.w ^ kX;
                ar8[mi][0] = b.x ^ kX, ar8[mi][1] = b.y ^ kX, ar8[mi][2] = b.z ^ kX, ar8[mi][3] = b.w ^ kX;
            }
            auto mmas = [&](auto nn) {
                constexpr int NN = decltype(nn)::value;
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int mi = 0; mi < MI; ++mi) {
                        const uint32_t A[4] = {ar[mi][2 * i], ar8[mi][2 * i], ar[mi][2 * i + 1], ar8[mi][2 * i + 1]};
#pragma unroll
                        for (int ni = 0; ni < NN; ++ni) {
                            const uint32_t B[2] = {xb[ni][2 * i], xb[ni][2 * i + 1]};
                            mma_s8(cur[mi][ni], A, B);
                        }
                    }
            };
            if constexpr (!kSkip) mmas(std::integral_constant<int, NI>{});
            else if (na >= NI) mmas(std::integral_constant<int, NI>{});
            else sfor<NI>([&](auto k) {
                if constexpr (decltype(k)::value > 0)
                    if (na == decltype(k)::value) mmas(k);
            });
        } else {
            uint32_t sc[MI][4];   // NVFP4: the f16x2 block scales of each tile (rows g, g + 8; words 0-1 and 2-3)
            uint4 wv[MI];         // NVFP4: the step's code words of each tile
            if constexpr (f16w(FMT)) {
#pragma unroll
                for (int mi = 0; mi < MI; ++mi) {
                    const int tl = wm * MI + mi;
                    wv[mi] = *reinterpret_cast<const uint4*>(As + tl * 512 + lane * 16);
                    if constexpr (G::kS2) {   // f16x2 of 2^(E - 15 + step) in both halves (prod_core's kNVFP4S2)
                        const uint8_t* sr = smem + ST * G::STAGE + (cgrp & 1) * G::SRING + tl * 48;
                        const uint32_t d = sr[4 * g + (st & 3)], sb = *reinterpret_cast<const uint16_t*>(sr + 32 + 2 * g);
                        constexpr uint32_t kOne = 0x04000400u;
                        const uint32_t hg = (sb & 0xFFu) * kOne, hg8 = (sb >> 8) * kOne;
                        sc[mi][0] = hg + (d & 3u) * kOne, sc[mi][1] = hg8 + ((d >> 4) & 3u) * kOne;
                        sc[mi][2] = hg + ((d >> 2) & 3u) * kOne, sc[mi][3] = hg8 + ((d >> 6) & 3u) * kOne;
                    } else {
                        const uint8_t* sr = smem + ST * G::STAGE + (cgrp & 1) * G::SRING + tl * 256;
                        const uint32_t s4 = *reinterpret_cast<const uint32_t*>(sr + (2 * g + (t >> 1)) * 16 + (st & 3) * 4);
                        const uint32_t c01 = ptx::e4m3x2_to_f16x2(s4), c23 = ptx::e4m3x2_to_f16x2(s4 >> 16);
                        sc[mi][0] = __byte_perm(c01, 0, 0x1010), sc[mi][1] = __byte_perm(c23, 0, 0x1010);
                        sc[mi][2] = __byte_perm(c01, 0, 0x3232), sc[mi][3] = __byte_perm(c23, 0, 0x3232);
                    }
                }
            }
            sfor<2>([&](auto hh) {
                constexpr int h = decltype(hh)::value;
                uint32_t xb[NI][4];
#pragma unroll
                for (int ni = 0; ni < NI; ++ni) {
                    const int col = wn * NI * 8 + ni * 8 + g;
                    const int c = f16w(FMT) ? 4 * h + t : 2 * t + h;
                    const uint4 v = *reinterpret_cast<const uint4*>(Bs + col * 128 + ((c ^ ((col & 1) * BSWZ)) * 16));
                    xb[ni][0] = v.x, xb[ni][1] = v.y, xb[ni][2] = v.z, xb[ni][3] = v.w;
                }
                uint32_t af[MI][2][4];   // A fragment of m16 tile mi for k16 step 2h + i
#pragma unroll
                for (int mi = 0; mi < MI; ++mi) {
                    if constexpr (f16w(FMT)) {
                        const uint32_t w[4] = {wv[mi].x, wv[mi].y, wv[mi].z, wv[mi].w};
                        uint32_t hv[2][4];   // code words 2h, 2h + 1 (rows g, g + 8), times the scale
#pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            if constexpr (FMT == kInt4) {
                                const uint32_t s = sc[mi][2 * h + r];
                                prodcore::int4x8_to_f16x2(w[2 * h + r], s, prodcore::int4_c(s), hv[r]);
                            } else {
                                uint32_t d[4];
                                e2m1x8_to_f16x2(w[2 * h + r], d);
#pragma unroll
                                for (int p = 0; p < 4; ++p) hv[r][p] = ptx::hmul2(d[p], sc[mi][2 * h + r]);
                            }
                        }
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            const int p = 2 * i;
                            af[mi][i][0] = hv[0][p], af[mi][i][1] = hv[1][p], af[mi][i][2] = hv[0][p + 1],
                            af[mi][i][3] = hv[1][p + 1];
                        }
                    } else if constexpr (FMT == kInt8) {
                        const int tl = wm * MI + mi, sw = (lane >> 1) & 3;
#pragma unroll
                        for (int i = 0; i < 2; ++i) {   // k16 step 2h + i: fragment chunk (2h + i) ^ sw of the lane's region
                            const uint4 q = *reinterpret_cast<const uint4*>(As + tl * 2048 + lane * 64 + (((2 * h + i) ^ sw) * 16));
                            af[mi][i][0] = q.x, af[mi][i][1] = q.y, af[mi][i][2] = q.z, af[mi][i][3] = q.w;
                        }
                    } else {
                        const int tl = wm * MI + mi;   // m16 tile inside the CTA
#pragma unroll
                        for (int i = 0; i < 2; ++i) {   // k16 step 2h + i: row g + 8 i, chunk 2 t + h
                            const uint4 q = *reinterpret_cast<const uint4*>(As + (tl * 16 + g + 8 * i) * 128 + (((2 * t + h) ^ (g & 1)) * 16));
                            af[mi][i][0] = q.x, af[mi][i][1] = q.y, af[mi][i][2] = q.z, af[mi][i][3] = q.w;
                        }
                    }
                }
                // The first nn n8 tiles of the warp (those with rows): one branch per half on the warp-uniform na, so
                // the mma run without per-mma tests.
                auto mmas = [&](auto nn) {
                    constexpr int NN = decltype(nn)::value;
#pragma unroll
                    for (int i = 0; i < 2; ++i)
#pragma unroll
                        for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                            for (int ni = 0; ni < NN; ++ni) {
                                const uint32_t B[2] = {xb[ni][2 * i], xb[ni][2 * i + 1]};
                                if constexpr (f16w(FMT)) mma_f16(cur[mi][ni], af[mi][i], B);
                                else mma_bf16(cur[mi][ni], af[mi][i], B);
                            }
                };
                if constexpr (!kSkip) mmas(std::integral_constant<int, NI>{});
                else if (na >= NI) mmas(std::integral_constant<int, NI>{});
                else sfor<NI>([&](auto k) {
                    if constexpr (decltype(k)::value > 0)
                        if (na == decltype(k)::value) mmas(k);
                });
            });
            if (f16w(FMT) && (st & 3) == 3) ++cgrp;
        }
    };

    // Chain c finished (compile time): the pairwise tree of prod_core as a stack (a binary counter). Level L holds
    // the sum of the last 2^L chains while bit L of c is 0; where it is 1 the level is added on the left, upwards.
    auto chain_done = [&](auto cc, auto ccount) {
        constexpr int CJ = decltype(ccount)::value;
        if constexpr (CJ > 1) {
            constexpr int c = decltype(cc)::value;
            constexpr int L0 = c & 1 ? (c & 2 ? (c & 4 ? 3 : 2) : 1) : 0;   // trailing ones of c
#pragma unroll
            for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                for (int ni = 0; ni < NI; ++ni)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        Acc v = cur[mi][ni][e];
                        sfor<L0>([&](auto Lc) {
                            constexpr int L = decltype(Lc)::value;
                            v = stk[L][mi][ni][e] + v;
                        });
                        if constexpr (c < CJ - 1) stk[L0][mi][ni][e] = v, cur[mi][ni][e] = 0.f;
                        else cur[mi][ni][e] = v;
                    }
        }
    };

    prepare(0);
    __syncthreads();
    safe = prep[0].aw[0] ? prep[0].aw[0] : reinterpret_cast<const uint8_t*>(prep[0].rowp[0]);
    // Phases of U K steps: wait for their U stages, publish them (one barrier), load U steps LA ahead, compute. A
    // stage's slot is reloaded LA steps after its compute began, behind at least one barrier. Job p's prep is
    // written after the phase whose loads began job p - 1 (its slot's last job, p - 2, began computing in an
    // earlier phase) and is published by a barrier before job p's first load: every job needs at least ST steps.
    constexpr int U = G::kU, LA = ST - U;
    auto prep_next = [&]() {
        if (pq > 0 && pq < mine) prepare(pq);
        pq = 0;
    };
#pragma unroll
    for (int s = 0; s < LA; ++s) {
        if (lj < mine) load_next();
        cp_commit();
    }
    prep_next();
    int slot = 0;
    auto publish = [&]() {
        cp_wait<LA - U>();
#pragma unroll
        for (int u = 0; u < U; ++u) permute(slot + u < ST ? slot + u : slot + u - ST);
        __syncthreads();
    };
    // kPieces: the last job's tile_out context and how many of its pieces ran (kPieces: none left).
    static_assert(kPieces == 0 || !kFinish, "finish() would publish a job before its deferred tile_out wrote");
    uint8_t* const xs_out = smem + prep_offset<G>();
    typename OutCtx<P>::type pend{};
    int pdone = kPieces, jsteps = 0;   // jsteps: K steps of the current job
    auto piece = [&]() {
        if constexpr (kPieces > 0)
            if (pdone < kPieces) pol.tile_out_piece(pend, xs_out, pdone++);
    };
    // K steps st .. st + U - 1 of the current job.
    auto phase = [&](int st) {
        if (st > 0) publish();
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (lj < mine) load_next();
            cp_commit();
        }
        // Before the compute (nano_w1_a4: 1 % faster than after it, the same as after its first step): the piece's
        // stores leave while the mma run. Never in the last phase: the job's stores into xs follow its barrier.
        if constexpr (kPieces > 0)
            if (st + U < jsteps) piece();
#pragma unroll
        for (int u = 0; u < U; ++u) {
            compute(slot, st + u);
            if (++slot == ST) slot = 0;
        }
        prep_next();
    };
    // Chain c (runtime) of a job with CJ chains finished: the tree step for c.
    auto tree = [&](int c, auto ccount) {
        sfor<decltype(ccount)::value>([&](auto cc) {
            if (c == decltype(cc)::value) chain_done(cc, ccount);
        });
    };
    Job prev{};   // the last job, finished at the next barrier (kFinish)
    for (int j = 0; j < mine; ++j) {
        publish();   // the job's first stages and its prep; the last job's stores
        if constexpr (kFinish)
            if (j > 0 && tid == NT - 32) pol.finish(prev);
        const Job jb = prep[j & 1].job;
        if constexpr (kSkip) na = __shfl_sync(0xffffffffu, (pol.ncols(jb) - wn * NI * 8 + 7) >> 3, 0);
        // The job's chains, each S steps in ascending k (S a multiple of U), then the tree step.
        const int nst = ksteps(jb);
        jsteps = nst;
        if constexpr (kAlt) {
            // Two K-plans: one loop for both, so the step's code exists once; the tree step is chosen at each
            // chain's end.
            const bool two = pol.alt(jb);
            const int S = nst >> (two ? G::LC2 : G::LC);
            for (int st = 0, c = 0, left = S; st < nst; st += U) {
                phase(st);
                if ((left -= U) == 0) {
                    if (two) tree(c, std::integral_constant<int, G::kC2>{});
                    else tree(c, std::integral_constant<int, C>{});
                    ++c, left = S;
                }
            }
        } else {
            // One K-plan: the chains unrolled, each tree step at compile time (the runtime choice cost the BF16
            // dense tiles about 4 % of their cycles: 4.66 instead of 4.49 instructions per mma).
            const int S = nst >> G::LC;
            int st = 0;
            sfor<C>([&](auto cc) {
                for (int s = 0; s < S; s += U, st += U) phase(st);
                chain_done(cc, std::integral_constant<int, C>{});
            });
        }
        if constexpr (kPieces > 0) {
            if (pdone < kPieces) {   // a job too short for the last job's pieces: the rest before its stores
                while (pdone < kPieces) piece();
                __syncthreads();
            }
        }
        if constexpr (kCtx) {
            uint8_t* const xs = xs_out;
            const auto ec = [&] {
                if constexpr (kOut) return pol.epilogue(jb, xs);
                else return pol.epilogue(jb);
            }();
            decltype(pol.column(ec, 0)) cv[NI][2];
#pragma unroll
            for (int ni = 0; ni < NI; ++ni)
#pragma unroll
                for (int p = 0; p < 2; ++p) cv[ni][p] = pol.column(ec, jb.n0 + wn * NI * 8 + ni * 8 + 2 * t + p);
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                const int m16 = jb.m16_0 + wm * MI + mi;
                if (!pol.m16_valid(jb, m16)) continue;
#pragma unroll
                for (int ni = 0; ni < NI; ++ni)
#pragma unroll
                    for (int p = 0; p < 2; ++p)
                        pol.store(ec, cv[ni][p], m16, jb.n0 + wn * NI * 8 + ni * 8 + 2 * t + p, g, cur[mi][ni][p],
                                  cur[mi][ni][p + 2]);
            }
            if constexpr (kPieces > 0) {   // tile_out in the next job's phases (its first barrier orders the stores)
                pend = ec;
                pdone = 0;
            } else if constexpr (kOut) {   // the job's stores into xs are complete; the next job's stores follow a barrier
                __syncthreads();
                pol.tile_out(ec, xs);
            }
        } else {
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                const int m16 = jb.m16_0 + wm * MI + mi;
                if (!pol.m16_valid(jb, m16)) continue;
#pragma unroll
                for (int ni = 0; ni < NI; ++ni)
#pragma unroll
                    for (int p = 0; p < 2; ++p)
                        pol.store(jb, m16, jb.n0 + wn * NI * 8 + ni * 8 + 2 * t + p, g, cur[mi][ni][p], cur[mi][ni][p + 2]);
            }
        }
        if constexpr (kFinish) prev = jb;
        zero();
    }
    if constexpr (kFinish) {
        __syncthreads();
        if (tid == NT - 32) pol.finish(prev);
    }
    if constexpr (kPieces > 0) {   // the CTA's last job
        __syncthreads();
        while (pdone < kPieces) piece();
    }
    cp_wait<0>();
    if constexpr (kGate) pol.gate_exit();
}

template <class G, class P>
__global__ void __launch_bounds__(G::NT, G::kMinB) kernel(P p, int K) {
    extern __shared__ __align__(16) uint8_t tsm[];
    gemm<G>(p, K, tsm);
}

// The dynamic shared memory opt-in of kernel<G, P>, once.
template <class G, class P>
cudaError_t opt_in() {
    static bool attr = false;
    if (!attr) {
        const cudaError_t e = cudaFuncSetAttribute(kernel<G, P>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes<G, P>());
        if (e != cudaSuccess) return e;
        attr = true;
    }
    return cudaSuccess;
}

// CTAs of kernel<G, P> that fit on one SM at once (for policies whose CTAs wait for each other: all must be resident).
template <class G, class P>
cudaError_t resident_per_sm(int& per) {
    const cudaError_t e = opt_in<G, P>();
    if (e != cudaSuccess) return e;
    return cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, kernel<G, P>, G::NT, smem_bytes<G, P>());
}

// Launches the persistent tile kernel of policy P (grid = CTAs, at most the number of jobs is useful).
template <class G, class P>
cudaError_t launch(const P& p, int K, int grid, cudaStream_t st, bool pdl) {
    const cudaError_t e = opt_in<G, P>();
    if (e != cudaSuccess) return e;
    return prodcore::launch(kernel<G, P>, grid, G::NT, smem_bytes<G, P>(), st, pdl, p, K);
}

}  // namespace fp4::kern::tilecore
