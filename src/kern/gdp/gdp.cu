// GDP kernel: one CTA per (head, sequence) runs the sequence's rows in blocks of 8 with the head's state in registers.
// Per block: inputs staged by cp.async one block ahead; conv + SiLU, gates, q/k L2 norms in parallel over the block's
// rows; the serial scan (decay, three delta-rule updates, read) row by row without barriers; the gated RMSNorm in
// parallel again. Every row gets the same arithmetic wherever it sits, so decode (a 1-row sequence) and prompts of any
// cut give the same bits. The window form is the prompt form that also stores the state after every row (rollback).
// Prompts run split_kernel: the same arithmetic on two CTAs per head (half the value rows each, producer warps ahead).
// a4_follow runs beside a prompt launch and quantizes its output rows for an NVFP4 wo as they complete.
#include "src/kern/gdp/gdp.h"

#include <cuda_bf16.h>

#include <cstdlib>

#include "src/kern/prod/a4.cuh"
#include "src/kern/prod/q8g.cuh"

namespace fp4::gdp {
namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kBlk = 8;                              // rows per block: norms and gated norm take one warp per row
constexpr int kRpg = kDv / (kWarps * 4);             // value rows per 8-lane group in the scan (2)
constexpr int kCh = kDk + kUpd * kDk + kUpd * kDv;   // 704 conv channels per head: q 128 | k 384 | v 192
constexpr int kChK = kDk;                            // offsets in the per-head channel list (and in sy)
constexpr int kChV = kDk + kUpd * kDk;
constexpr int kIn = kCh + kDv;                       // 768 staged input elements per row: q | k | v | z
constexpr int kSlots = (kCh + kThreads - 1) / kThreads;   // 3 conv channels per thread at most
constexpr int kGateWarp = kWarps - 1;                // computes the gates: lane = 4 row + kind (its threads own 2 channels)
constexpr float kQScale = 0.08838834764831845f;      // 128^-0.5 (spec 02 section 2)
constexpr float kL2Eps = 1e-6f;
constexpr float kNormEps = 1e-5f;
static_assert(kCh <= kSlots * kThreads && kCh > (kSlots - 1) * kThreads);
static_assert(kCh - (kSlots - 1) * kThreads <= kGateWarp * 32, "the gate warp must own only kSlots - 1 channels");
static_assert((kCh - (kSlots - 1) * kThreads) % 32 == 0, "the last conv slot must be warp-uniform");
static_assert(kBlk * (1 + kUpd) == 32, "one gate lane per row and kind");
static_assert(kDv == kWarps * 4 * kRpg, "scan: group rg of warp w owns value rows (4w + rg) kRpg .. + kRpg - 1");
static_assert(kBlk <= kWarps);

struct Smem {
    alignas(16) unsigned char stage[2][kBlk][kIn * 4];   // raw input rows (bf16 or f32), double-buffered
    alignas(16) float sy[kBlk][kCh];                      // conv outputs; q and k normalised in place
    alignas(16) float so[kBlk][kDv];                      // o per row
    float sgate[kBlk][1 + kUpd];                          // exp(g), beta0..2 per row
    int32_t sout[kBlk];                                   // window: the state index each row's state goes to
};

enum class Mode { prompt, decode, window };

__device__ __forceinline__ float bf16f(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
__device__ __forceinline__ float rbf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ uint16_t bf16bits(float x) {   // x is already a bf16 value: exact
    return (uint16_t)(__float_as_uint(x) >> 16);
}
// Two f32 to one bf16x2 word, round to nearest even, `lo` in the low half.
__device__ __forceinline__ uint32_t bf16x2(float lo, float hi) {
    uint32_t d;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
    return d;
}
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src)
                 : "memory");
}
__device__ __forceinline__ void cp_async8(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src)
                 : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }

// One projection value as the bf16 the reference uses (spec 02 step 1).
__device__ __forceinline__ float as_bf16(const void* p, size_t i, bool f32) {
    return f32 ? rbf16(static_cast<const float*>(p)[i]) : bf16f(static_cast<const uint16_t*>(p)[i]);
}

__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
// The conv's SiLU, rounded to bf16 right after: approximate exp and division (a few ulp of f32, the precision class of
// the reference's Triton kernel), no slow-path branches. u < -88: the quotient is -0 (true value below 1e-36).
__device__ __forceinline__ float silu_fast(float x) { return __fdividef(x, 1.0f + __expf(-x)); }

// The gated norm's result of one row (warp-wide, lane: d = 2 lane, 2 lane + 1 of head h) to the outputs L asks for.
// q8: the W8A8 group codes of the bf16 values (the group of d is d / 32: lanes 16 i .. 16 i + 15, so its amax is four
// butterfly steps of fmaxf, the same maximum as the pass's) and the group's scale from lane 16 i.
__device__ __forceinline__ void put_out(const Layer& L, size_t row, int h, int lane, float n0, float n1) {
    if (L.q8) {
        const uint32_t w = bf16x2(n0, n1);
        if (L.out16) *reinterpret_cast<uint32_t*>(L.out16 + row * L.ld_out16 + h * kDv + 2 * lane) = w;
        const float v0 = __uint_as_float(w << 16), v1 = __uint_as_float(w & 0xffff0000u);
        float a = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
        for (int m = 1; m < 16; m <<= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, m));
        const float p = kern::q8g::scale(a);
        const int c = h * kDv + 2 * lane;   // even: the pair's two codes are adjacent bytes
        *reinterpret_cast<uint16_t*>(L.q8 + row * L.ld_q8 + kern::q8g::byte(c)) =
            static_cast<uint16_t>(kern::q8g::code(v0, p) | kern::q8g::code(v1, p) << 8);
        if ((lane & 15) == 0) L.xs8[row * (kOut / 32) + (c >> 5)] = p;
        return;
    }
    if (L.out16)
        *reinterpret_cast<uint32_t*>(L.out16 + row * L.ld_out16 + h * kDv + 2 * lane) = bf16x2(n0, n1);
    else if (L.out)
        *reinterpret_cast<float2*>(L.out + row * L.ld_out + h * kDv + 2 * lane) = make_float2(n0, n1);
}

// Layer::done: rows r0 + i (bit i of mask) of a gated-norm warp hold this head's values now, so each counts one more
// finished head. Release at GPU scope: the lanes' stores before the warp barrier, then one fence and the adds by lane 0
// (the fence is cumulative: it orders what the other lanes stored before the barrier). A fence waits for the warp's
// outstanding memory operations, so callers put it where none is pending that they would not wait for anyway.
__device__ __forceinline__ void rows_done(unsigned* done, size_t r0, unsigned mask, int lane) {
    __syncwarp();
    if (lane == 0 && mask) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        for (int i = 0; mask; ++i, mask >>= 1)
            if (mask & 1u) asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" ::"l"(done + r0 + i) : "memory");
    }
}

// Sum over the 8 lanes of a group (lane bits 0..2): every lane ends with the same bits.
__device__ __forceinline__ float group8_sum(float x) {
    x = x + __shfl_xor_sync(0xffffffffu, x, 1);
    x = x + __shfl_xor_sync(0xffffffffu, x, 2);
    x = x + __shfl_xor_sync(0xffffffffu, x, 4);
    return x;
}

// The scan's dot products S[d] . v for the group's kRpg rows: per row and float4 c, x*x then three fmaf in component
// order, combined (c0 + c1) + (c2 + c3), then the group sum (part of the arithmetic: decode == prompt). Rows innermost,
// so consecutive FMAs share the v operand (register reuse: FFMA issue is limited by register reads here).
__device__ __forceinline__ void dots(const float4 (&s)[kRpg][4], const float4 (&v)[4], float (&p)[kRpg]) {
    float a[kRpg][4];
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int rr = 0; rr < kRpg; ++rr) a[rr][c] = s[rr][c].x * v[c].x;
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int rr = 0; rr < kRpg; ++rr) a[rr][c] = __fmaf_rn(s[rr][c].y, v[c].y, a[rr][c]);
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int rr = 0; rr < kRpg; ++rr) a[rr][c] = __fmaf_rn(s[rr][c].z, v[c].z, a[rr][c]);
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int rr = 0; rr < kRpg; ++rr) a[rr][c] = __fmaf_rn(s[rr][c].w, v[c].w, a[rr][c]);
#pragma unroll
    for (int rr = 0; rr < kRpg; ++rr) p[rr] = (a[rr][0] + a[rr][1]) + (a[rr][2] + a[rr][3]);
#pragma unroll
    for (int o = 1; o < 8; o <<= 1)
#pragma unroll
        for (int rr = 0; rr < kRpg; ++rr) p[rr] = p[rr] + __shfl_xor_sync(0xffffffffu, p[rr], o);
}

// Where a pass's rows come from: the launch's projection rows, or (the lazy commit's replay) staged bf16 rows without z.
struct Src {
    const void *q, *k, *v, *z, *a, *b;
    int ld_q, ld_k, ld_v, ld_z, ld_a, ld_b;
    bool f32;
};

// A sequence's rows in a prompt launch (0: Layer::rows_min / rows_max leave it to another launch).
__device__ __forceinline__ int live_rows(const Layer& L, const Seq& q) {
    return q.nrows >= L.rows_min && q.nrows <= L.rows_max ? q.nrows : 0;
}

// Stages rows row .. row + nb - 1 of q, k, v, z (this head's channels; no z when S.z is null) into one stage buffer,
// 16-byte cp.async.
__device__ __forceinline__ void stage_rows(const Src& S, unsigned char* dst, int row, int nb, int h, int tid) {
    const int esz = S.f32 ? 4 : 2;
    const int cq = kDk * esz / 16, ck = kUpd * kDk * esz / 16, cv = kUpd * kDv * esz / 16;
    const int cpr = (S.z ? kIn : kCh) * esz / 16;   // chunks per row: 96 (bf16) or 192 (f32); 88 for staged rows
    for (int i = tid; i < nb * cpr; i += kThreads) {
        const int t = i / cpr, k = i - t * cpr;
        const size_t r = (size_t)(row + t);
        const char* src;
        if (k < cq)
            src = static_cast<const char*>(S.q) + (r * S.ld_q + h * kDk) * esz + k * 16;
        else if (k < cq + ck)
            src = static_cast<const char*>(S.k) + (r * S.ld_k + h * kUpd * kDk) * esz + (k - cq) * 16;
        else if (k < cq + ck + cv)
            src = static_cast<const char*>(S.v) + (r * S.ld_v + h * kUpd * kDv) * esz + (k - cq - ck) * 16;
        else
            src = static_cast<const char*>(S.z) + (r * S.ld_z + h * kDv) * esz + (k - cq - ck - cv) * 16;
        cp_async16(dst + t * (kIn * 4) + k * 16, src);
    }
}

// row_state: decode the row -> state table, window the row -> output state table (row_out), prompt unused.
// Decode and window launches with Layer::pend first replay the sequence's pending rows (the lazy commit), then run its
// own rows: two passes of the same block loop over different sources, the state in the same registers.
template <Mode kMode>
__global__ void __launch_bounds__(kThreads, 1) gdp_kernel(const Layer L, const int32_t* row_state, const Seq* seqs) {
    constexpr bool kDecode = kMode == Mode::decode, kWindow = kMode == Mode::window, kLazy = kMode != Mode::prompt;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem& sm = *reinterpret_cast<Smem*>(smem_raw);

    const int h = blockIdx.x;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int rg = lane >> 3, ls = lane & 7;   // scan and norms: 4 groups of 8 lanes; lane ls holds 16 key dims
    pdl_trigger();
    if (!L.early) pdl_wait();

    int row0, n, st;
    if constexpr (kDecode) {
        row0 = blockIdx.y;
        st = row_state[blockIdx.y];
        n = st >= 0 ? 1 : 0;
    } else {
        const Seq q = seqs[blockIdx.y];
        row0 = q.row0;
        n = kMode == Mode::prompt ? live_rows(L, q) : q.nrows;
        st = q.state;
    }
    Pend pd{0, 0, -1, 0};
    if (kLazy && L.pend && st >= 0) pd = L.pend[blockIdx.y];
    if (n <= 0 && pd.nrows <= 0) {
        if (L.early) pdl_wait();
        return;
    }
    float* const S = L.state_base + (size_t)st * L.state_stride;
    uint16_t* const hist = reinterpret_cast<uint16_t*>(S + kStateS);

    // Scan layout: warp w, group rg owns value rows d = (4w + rg) kRpg + rr; lane ls key dims 4(8c + ls) .. +3 for
    // c = 0..3, as s[rr][c].
    const int d0 = (warp * 4 + rg) * kRpg;
    float* const Sw = S + (size_t)h * kDv * kDk + (size_t)d0 * kDk + 4 * ls;
    float4 s[kRpg][4];
#pragma unroll
    for (int rr = 0; rr < kRpg; ++rr)
#pragma unroll
        for (int c = 0; c < 4; ++c) s[rr][c] = *reinterpret_cast<const float4*>(Sw + rr * kDk + 32 * c);

    // This thread's conv channels: weights and the last three raw inputs (m1 newest), kept across the rows.
    int hch[kSlots];
    float cw[kSlots][kTaps], m1[kSlots], m2[kSlots], m3[kSlots];
#pragma unroll
    for (int e = 0; e < kSlots; ++e) {
        const int c = tid + e * kThreads;
        int col;
        const uint16_t* wp;
        if (c < kChK) {
            col = h * kDk + c, wp = L.w.q_conv, hch[e] = col;
        } else if (c < kChV) {
            col = h * kUpd * kDk + (c - kChK), wp = L.w.k_conv, hch[e] = kQ + col;
        } else {
            col = h * kUpd * kDv + (c - kChV), wp = L.w.v_conv, hch[e] = kQ + kK + col;
        }
        if (c < kCh) {
#pragma unroll
            for (int j = 0; j < kTaps; ++j) cw[e][j] = bf16f(wp[col * kTaps + j]);
            m3[e] = bf16f(hist[hch[e]]);
            m2[e] = bf16f(hist[kConv + hch[e]]);
            m1[e] = bf16f(hist[2 * kConv + hch[e]]);
        }
    }
    // Gate warp: lane = 4 t + kind; kind 0 the decay of head h, kinds 1..3 beta of updates 0..2, for row t of a block.
    const int gt = lane >> 2, gk = lane & 3;
    float neg_a = 0.0f, dtb = 0.0f;
    if (warp == kGateWarp) {
        neg_a = -expf(bf16f(L.w.a_log[h]));
        dtb = bf16f(L.w.dt_bias[h]);
    }
    // Gated norm (warp t < kBlk for row t): o_norm of d = 2 lane, 2 lane + 1.
    const float wn0 = bf16f(L.w.o_norm[h * kDv + 2 * lane]), wn1 = bf16f(L.w.o_norm[h * kDv + 2 * lane + 1]);

    // The state back in place: each lane its part of S, each thread its channels of hist (nobody else touches them in
    // this launch).
    auto store_state = [&]() {
#pragma unroll
        for (int rr = 0; rr < kRpg; ++rr)
#pragma unroll
            for (int c = 0; c < 4; ++c) *reinterpret_cast<float4*>(Sw + rr * kDk + 32 * c) = s[rr][c];
#pragma unroll
        for (int e = 0; e < kSlots; ++e) {
            if (tid + e * kThreads < kCh) {
                hist[hch[e]] = bf16bits(m3[e]);
                hist[kConv + hch[e]] = bf16bits(m2[e]);
                hist[2 * kConv + hch[e]] = bf16bits(m1[e]);
            }
        }
    };

    const Src own{L.q, L.k, L.v, L.z, L.a, L.b, L.ld_q, L.ld_k, L.ld_v, L.ld_z, L.ld_a, L.ld_b, L.in == Fmt::f32};
    Src rep = own;
    if (kLazy && pd.nrows > 0) {
        const uint16_t* const g = L.stage;
        rep = Src{g, g + kQ, g + kQ + kK, nullptr, g + kConv, g + kConv + kA, L.ld_stage, L.ld_stage, L.ld_stage, 0, L.ld_stage, L.ld_stage, false};
    }
    const bool stage_own = kLazy && pd.put >= 0 && L.stage != nullptr;
    // Pass 0 replays the pending rows (with early before the PDL wait: their staged rows come from an earlier launch),
    // pass 1 runs the launch's own rows. The replay writes no output and stores nothing of its own (kPendStore aside).
    for (int ps = kLazy && pd.nrows > 0 ? 0 : 1; ps < 2; ++ps) {
        const bool rp = ps == 0;
        if (!rp && L.early) pdl_wait();
        const Src& src = rp ? rep : own;
        const bool f32 = src.f32;
        const int p0 = rp ? pd.row0 : row0, pn = rp ? pd.nrows : n;
        // The gate warp's input for row rb + gt, loaded a block ahead and kept as raw bits until the gates use it (a
        // conversion right after the load would wait for it there).
        auto gate_raw = [&](int rb, int nb) -> uint32_t {
            if (warp != kGateWarp || gt >= nb) return 0u;
            const size_t r = (size_t)(rb + gt);
            const void* p = gk == 0 ? src.a : src.b;
            const size_t i = gk == 0 ? r * src.ld_a + h : r * src.ld_b + h * kUpd + (gk - 1);
            return f32 ? __float_as_uint(static_cast<const float*>(p)[i]) : (uint32_t)static_cast<const uint16_t*>(p)[i];
        };
        const int nblocks = (pn + kBlk - 1) / kBlk;
        if (pn > 0) {
            stage_rows(src, sm.stage[0][0], p0, pn < kBlk ? pn : kBlk, h, tid);
            cp_async_commit();
        }
        uint32_t gcur = gate_raw(p0, pn < kBlk ? pn : kBlk);

        for (int b = 0; b < nblocks; ++b) {
            const int rb = p0 + b * kBlk;
            const int nb = pn - b * kBlk < kBlk ? pn - b * kBlk : kBlk;
            // the previous block's last reader of sout was its scan, before the barrier ahead of the gated norm
            if (kWindow && !rp && tid < nb) sm.sout[tid] = row_state[rb + tid];
            cp_async_wait_all();
            __syncthreads();   // stage[b & 1] landed; the previous block is done with stage[(b + 1) & 1], sy, so, sgate
            uint32_t gnxt = 0u;
            if (b + 1 < nblocks) {
                const int nb1 = pn - (b + 1) * kBlk < kBlk ? pn - (b + 1) * kBlk : kBlk;
                stage_rows(src, sm.stage[(b + 1) & 1][0], rb + kBlk, nb1, h, tid);
                cp_async_commit();
                gnxt = gate_raw(rb + kBlk, nb1);
            }
            const unsigned char* const sb = sm.stage[b & 1][0];
            // the own rows' staged rows (lazy commit): launch row b kBlk + t of this sequence at put + b kBlk + t
            uint16_t* const sput = stage_own && !rp ? L.stage + (size_t)(pd.put + b * kBlk) * L.ld_stage : nullptr;

            // Step 2: causal conv (FP32 products and sums in tap order), SiLU, bf16, unrolled over the block's rows. The
            // history keeps the raw inputs: afterwards the last three of (history, the block's rows).
#pragma unroll
            for (int e = 0; e < kSlots; ++e) {
                const int c = tid + e * kThreads;
                if (c < kCh) {
                    float w[3 + kBlk];
                    w[0] = m3[e], w[1] = m2[e], w[2] = m1[e];
#pragma unroll
                    for (int t = 0; t < kBlk; ++t) w[3 + t] = t < nb ? as_bf16(sb + t * (kIn * 4), c, f32) : 0.0f;
#pragma unroll
                    for (int t = 0; t < kBlk; ++t) {
                        if (t < nb) {
                            float u = cw[e][0] * w[t];
                            u = u + cw[e][1] * w[t + 1];
                            u = u + cw[e][2] * w[t + 2];
                            u = u + cw[e][3] * w[t + 3];
                            sm.sy[t][c] = rbf16(silu_fast(u));
                        }
                    }
                    if constexpr (kWindow) {   // hist after row t: its raw input and the two before it
                        if (!rp) {
#pragma unroll
                            for (int t = 0; t < kBlk; ++t) {
                                const int o = t < nb ? sm.sout[t] : -1;
                                if (o >= 0) {
                                    uint16_t* const ho = reinterpret_cast<uint16_t*>(L.state_base + (size_t)o * L.state_stride + kStateS);
                                    ho[hch[e]] = bf16bits(w[t + 1]);
                                    ho[kConv + hch[e]] = bf16bits(w[t + 2]);
                                    ho[2 * kConv + hch[e]] = bf16bits(w[t + 3]);
                                }
                            }
                        }
                    }
                    if (sput) {   // the bf16 the conv just read: what a replay reads
#pragma unroll
                        for (int t = 0; t < kBlk; ++t)
                            if (t < nb) sput[(size_t)t * L.ld_stage + hch[e]] = bf16bits(w[3 + t]);
                    }
#pragma unroll
                    for (int k = 1; k <= kBlk; ++k)
                        if (nb == k) m3[e] = w[k], m2[e] = w[k + 1], m1[e] = w[k + 2];
                }
            }
            // Step 5: gates in FP32. softplus linear above 20 (FLA / PyTorch).
            if (warp == kGateWarp && gt < nb) {
                const float g = f32 ? rbf16(__uint_as_float(gcur)) : bf16f((uint16_t)gcur);
                if (sput) sput[(size_t)gt * L.ld_stage + kConv + (gk == 0 ? h : kA + h * kUpd + gk - 1)] = bf16bits(g);
                if (gk == 0) {
                    const float x = g + dtb;
                    const float sp = x > 20.0f ? x : log1pf(expf(x));
                    sm.sgate[gt][0] = expf(neg_a * sp);
                } else {
                    sm.sgate[gt][gk] = sigm(g);
                }
            }
            __syncthreads();

            // Step 4: L2 norms, warp t for row t: group rg = vector (q, k0, k1, k2), lane ls 16 of its 128 values.
            if (warp < nb) {
                float* const yv = &sm.sy[warp][rg * kDk + 4 * ls];
                float4 x[4];
                float a[4];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    x[c] = *reinterpret_cast<const float4*>(yv + 32 * c);
                    a[c] = __fmaf_rn(x[c].w, x[c].w, __fmaf_rn(x[c].z, x[c].z, __fmaf_rn(x[c].y, x[c].y, x[c].x * x[c].x)));
                }
                const float ss = group8_sum((a[0] + a[1]) + (a[2] + a[3]));
                const float inv = 1.0f / sqrtf(ss + kL2Eps);
                const float f = rg == 0 ? kQScale : 1.0f;   // q: x * inv * 128^-0.5; k: x * inv * 1 (exact)
#pragma unroll
                for (int c = 0; c < 4; ++c)
                    *reinterpret_cast<float4*>(yv + 32 * c) =
                        make_float4(x[c].x * inv * f, x[c].y * inv * f, x[c].z * inv * f, x[c].w * inv * f);
            }
            __syncthreads();

            // Step 6, row by row: decay once, the three updates in order, the read (not in a replay). No barrier: rows
            // of S are independent.
            for (int t = 0; t < nb; ++t) {
                const float* const y = sm.sy[t];
                const float eg = sm.sgate[t][0];
#pragma unroll
                for (int c = 0; c < 4; ++c)
#pragma unroll
                    for (int rr = 0; rr < kRpg; ++rr)
                        s[rr][c] = make_float4(eg * s[rr][c].x, eg * s[rr][c].y, eg * s[rr][c].z, eg * s[rr][c].w);
#pragma unroll
                for (int j = 0; j < kUpd; ++j) {
                    float4 k[4];
#pragma unroll
                    for (int c = 0; c < 4; ++c) k[c] = *reinterpret_cast<const float4*>(y + kChK + j * kDk + 4 * ls + 32 * c);
                    const float beta = sm.sgate[t][1 + j];
                    float p[kRpg], u[kRpg];
                    dots(s, k, p);
#pragma unroll
                    for (int rr = 0; rr < kRpg; ++rr) u[rr] = beta * (y[kChV + j * kDv + d0 + rr] - p[rr]);
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
#pragma unroll
                        for (int rr = 0; rr < kRpg; ++rr) s[rr][c].x = __fmaf_rn(u[rr], k[c].x, s[rr][c].x);
#pragma unroll
                        for (int rr = 0; rr < kRpg; ++rr) s[rr][c].y = __fmaf_rn(u[rr], k[c].y, s[rr][c].y);
#pragma unroll
                        for (int rr = 0; rr < kRpg; ++rr) s[rr][c].z = __fmaf_rn(u[rr], k[c].z, s[rr][c].z);
#pragma unroll
                        for (int rr = 0; rr < kRpg; ++rr) s[rr][c].w = __fmaf_rn(u[rr], k[c].w, s[rr][c].w);
                    }
                }
                if (rp) continue;
                float4 q[4];
#pragma unroll
                for (int c = 0; c < 4; ++c) q[c] = *reinterpret_cast<const float4*>(y + 4 * ls + 32 * c);
                float o[kRpg];
                dots(s, q, o);
                if (ls == 0) {
#pragma unroll
                    for (int rr = 0; rr < kRpg; ++rr) sm.so[t][d0 + rr] = o[rr];
                }
                if constexpr (kWindow) {   // S after row t, this lane's part
                    const int so = sm.sout[t];
                    if (so >= 0) {
                        float* const Sow = L.state_base + (size_t)so * L.state_stride + (Sw - S);
#pragma unroll
                        for (int rr = 0; rr < kRpg; ++rr)
#pragma unroll
                            for (int c = 0; c < 4; ++c) *reinterpret_cast<float4*>(Sow + rr * kDk + 32 * c) = s[rr][c];
                    }
                }
            }
            __syncthreads();

            // Step 7: gated RMSNorm (gate first), warp t for row t, lane: d = 2 lane, 2 lane + 1.
            if (!rp && warp < nb) {
                const size_t row = (size_t)(rb + warp);
                const float2 o = *reinterpret_cast<const float2*>(&sm.so[warp][2 * lane]);
                if (L.o_debug) *reinterpret_cast<float2*>(L.o_debug + row * L.ld_o + h * kDv + 2 * lane) = o;
                const float o0 = L.round_o ? rbf16(o.x) : o.x, o1 = L.round_o ? rbf16(o.y) : o.y;
                const unsigned char* const zr = sb + warp * (kIn * 4);
                const float r0 = o0 * silu(as_bf16(zr, kCh + 2 * lane, f32));
                const float r1 = o1 * silu(as_bf16(zr, kCh + 2 * lane + 1, f32));
                float q = r0 * r0 + r1 * r1;
#pragma unroll
                for (int x = 16; x > 0; x >>= 1) q = q + __shfl_xor_sync(0xffffffffu, q, x);
                const float inv = 1.0f / sqrtf(q * (1.0f / kDv) + kNormEps);
                const float n0 = r0 * inv * wn0, n1 = r1 * inv * wn1;
                put_out(L, row, h, lane, n0, n1);
                if (!kLazy && L.done) rows_done(L.done, row, 1u, lane);   // a4_follow: not the production form, no deferral
            }
            gcur = gnxt;
        }
        if (rp && (pd.flags & kPendStore)) store_state();   // the replayed rows committed: the window's own may be refused
    }

    // The window form has stored the state after every row already (row_out); decode and prompt store it once here.
    if constexpr (!kWindow) store_state();
}

// ------------------------------------------------------------------------------------------------ split prompt
// The prompt form on a cluster of 2 CTAs per (head, sequence) (README "Split prompt kernel"): 48 CTAs for one
// sequence instead of 24, so every SM works. Rank r owns value rows 32 r .. 32 r + 31 of S[h]. Rows of S never meet
// in the step, so each row gets gdp_kernel's operations in its order (the same lane -> key dim map, sums and two rows
// per 8-lane group): decode's bits. 4 consumer warps scan. 6 producer warps fill a ring of kBlk-row tiles ahead of
// them: warps 0..3 conv + L2-norm q, k0, k1, k2 (both CTAs do all four: sharing them across the cluster measured
// slower, each tile then waited for the sibling), warp 4 convs this CTA's v rows, warp 5 the gates; warps 4 and 5 also
// run the gated norm of a finished tile (rows 2 m + rank), from o of all 64 value rows. Only o crosses to the sibling:
// st.async, which counts its bytes on the receiver's mbarrier (no release fence, which would wait for global stores).
namespace split {

constexpr int kCons = 128, kProd = 192, kThr = kCons + kProd;
constexpr int kRows = kDv / 2;              // value rows per CTA: kRpg per consumer group
constexpr int kStages = 3;                  // q, k, v, gates
constexpr int kLag = kStages - 1;           // step t ends with the gated norm of tile t - kLag
constexpr int kOStages = 2 * kLag + 2;      // o: see the pipeline note
constexpr int kBarFull = 1, kBarEmpty = 1 + kStages;   // named barriers; 0 is __syncthreads
constexpr int kConvWarps = 1 + kUpd + 1;    // q, k0..k2, v
constexpr uint32_t kOBytes = kRows * 4;     // per row: the sibling's half of o
static_assert(kRows == kCons / 32 * 4 * kRpg, "kRpg value rows per 8-lane group, as gdp_kernel");
static_assert(kBlk == 8, "the gated norm: warps 4 and 5 take rows 2 m + rank, m = 0..3");
static_assert(kUpd * 8 <= 32, "warp 4: lane = 8 j + four value rows");
static_assert(2 * kStages + 1 <= 16, "named barrier ids");

struct Smem {
    alignas(16) float qk[kStages][kBlk][1 + kUpd][kDk];   // q (scaled), k0..k2 (normalised)
    alignas(16) uint4 raw[kBlk][kConvWarps][32];          // conv inputs by cp.async, a tile ahead: [row][warp][lane]
    alignas(16) float v[kStages][kBlk][kUpd][kRows];      // v_j of this CTA's value rows
    alignas(16) float o[kOStages][kBlk][kDv];             // o of all 64 value rows; the sibling's half by st.async
    float gate[kStages][kBlk][1 + kUpd];                  // exp(g), beta0..2
    alignas(8) unsigned long long mb_o[kOStages];         // the sibling's half of o of the slot's tile is here
};
static_assert(sizeof(Smem) <= 99 * 1024, "sm_121a: at most 99 KB of shared memory per block");

__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t cluster_rank() {
    uint32_t r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
}
// The shared::cluster address of the same location in CTA `rank` of the cluster.
__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t rank) {
    uint32_t r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
    return r;
}
// A store into the sibling's shared memory that counts its bytes on its mbarrier mb (both shared::cluster addresses).
__device__ __forceinline__ void st_async1(uint32_t a, float v, uint32_t mb) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" ::"r"(a), "f"(v), "r"(mb)
                 : "memory");
}
__device__ __forceinline__ void mbar_init(unsigned long long* b, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(count) : "memory");
}
// The one arrival of a phase, with the bytes the sibling will store for it (they may land before or after this).
__device__ __forceinline__ void mbar_expect(unsigned long long* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(b)), "r"(bytes) : "memory");
}
// Waits until the phase of this parity of a barrier in this CTA has completed, acquire at cluster scope.
__device__ __forceinline__ void mbar_wait_cl(unsigned long long* b, uint32_t parity) {
    const uint32_t a = smem_u32(b);
    uint32_t ok;
    do {
        asm volatile(
            "{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
            " selp.u32 %0, 1, 0, p;\n}"
            : "=r"(ok)
            : "r"(a), "r"(parity)
            : "memory");
    } while (!ok);
}

// Four consecutive projection values from their raw words (f32: 16 bytes; bf16: 8 bytes in .x, .y) as the bf16 values
// the reference uses (as_bf16).
__device__ __forceinline__ void raw_vals(uint4 r, bool f32, float (&x)[4]) {
    if (f32) {
        x[0] = rbf16(__uint_as_float(r.x)), x[1] = rbf16(__uint_as_float(r.y));
        x[2] = rbf16(__uint_as_float(r.z)), x[3] = rbf16(__uint_as_float(r.w));
    } else {
        x[0] = __uint_as_float(r.x << 16), x[1] = __uint_as_float(r.x & 0xffff0000u);
        x[2] = __uint_as_float(r.y << 16), x[3] = __uint_as_float(r.y & 0xffff0000u);
    }
}

// Step 7 as gdp_kernel for one row (warp-wide, lane: d = 2 lane, 2 lane + 1), z as raw words.
__device__ __forceinline__ void gated_norm(const Layer& L, float2 o, uint2 zr, bool f32, float wn0, float wn1, size_t row,
                                           int h, int lane) {
    if (L.o_debug) *reinterpret_cast<float2*>(L.o_debug + row * L.ld_o + h * kDv + 2 * lane) = o;
    const float o0 = L.round_o ? rbf16(o.x) : o.x, o1 = L.round_o ? rbf16(o.y) : o.y;
    const float z0 = f32 ? rbf16(__uint_as_float(zr.x)) : __uint_as_float(zr.x << 16);
    const float z1 = f32 ? rbf16(__uint_as_float(zr.y)) : __uint_as_float(zr.x & 0xffff0000u);
    const float r0 = o0 * silu(z0), r1 = o1 * silu(z1);
    float q = r0 * r0 + r1 * r1;
#pragma unroll
    for (int x = 16; x > 0; x >>= 1) q = q + __shfl_xor_sync(0xffffffffu, q, x);
    const float inv = 1.0f / sqrtf(q * (1.0f / kDv) + kNormEps);
    const float n0 = r0 * inv * wn0, n1 = r1 * inv * wn1;
    put_out(L, row, h, lane, n0, n1);
}

// Pipeline. Consumers: sync FULL[t % kStages], scan tile t, o into o[t % kOStages] here and at the sibling, arrive
// EMPTY. Producers, step t: tile t into its stage (free: step t - 1 ended after EMPTY of t - kStages), arrive FULL; then
// sync EMPTY of tile t - kLag, wait for the sibling's half of its o (mb_o) and run its gated norm (warps 4, 5). So the
// gated norm never holds up the next tile, and the only wait on the sibling is for a tile kLag behind. o slots: the
// sibling's consumers write tile T after its producers finished step T - 1, so after this CTA's consumers sent o of
// T - 1 - kLag, so after this CTA finished step T - 2 - kLag, which read o of T - 2 - 2 kLag: kOStages = 2 kLag + 2
// slots are never overwritten early, and a slot's mbarrier phase is complete before bytes of its next tile come in.
// row_state unused (one launch path for every kernel).
__global__ void __launch_bounds__(kThr, 1) split_kernel(const Layer L, const int32_t*, const Seq* seqs) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem& sm = *reinterpret_cast<Smem*>(smem_raw);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    pdl_trigger();
    if (!L.early) pdl_wait();
    const Seq sq = seqs[blockIdx.y];
    const int row0 = sq.row0, n = live_rows(L, sq);
    if (n <= 0) {   // both CTAs of the cluster leave here (same sequence)
        if (L.early) pdl_wait();
        return;
    }
    const int h = blockIdx.x >> 1;
    const uint32_t rank = cluster_rank(), peer = rank ^ 1u;
    if (tid == 0) {
        for (int b = 0; b < kOStages; ++b) mbar_init(&sm.mb_o[b], 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    cluster_arrive();   // both CTAs' barriers are initialised before any remote store counts on them
    cluster_wait();
    float* const S = L.state_base + (size_t)sq.state * L.state_stride;
    uint16_t* const hist = reinterpret_cast<uint16_t*>(S + kStateS);
    const int ntiles = (n + kBlk - 1) / kBlk;
    const bool f32 = L.in == Fmt::f32;

    if (warp < kCons / 32) {
        // Consumers: gdp_kernel's scan layout on half the rows: group g of warp w owns value rows d0 = 32 rank +
        // (4 w + g) kRpg .. + kRpg - 1; lane ls key dims 4 (8 c + ls) .. + 3. Two rows per group let consecutive FMAs
        // share an operand (one row per group on twice the warps measured 1.5x slower: FFMA issue is limited by register
        // reads, src/kern/gdp README).
        const int g = lane >> 3, ls = lane & 7, dl0 = (warp * 4 + g) * kRpg, d0 = (int)rank * kRows + dl0;
        float* const Sw = S + ((size_t)h * kDv + d0) * kDk + 4 * ls;
        float4 s[kRpg][4];
#pragma unroll
        for (int rr = 0; rr < kRpg; ++rr)
#pragma unroll
            for (int c = 0; c < 4; ++c) s[rr][c] = *reinterpret_cast<const float4*>(Sw + rr * kDk + 32 * c);
        if (L.early) pdl_wait();
        const uint32_t ro = mapa(smem_u32(&sm.o[0][0][d0]), peer), rmb = mapa(smem_u32(&sm.mb_o[0]), peer);
        for (int t = 0; t < ntiles; ++t) {
            const int b = t % kStages, bo = t % kOStages, nt = min(kBlk, n - t * kBlk);
            bar_sync(kBarFull + b, kThr);
            // Unrolled over the tile: the state stays in the same registers from row to row.
#pragma unroll
            for (int i = 0; i < kBlk; ++i) {
                if (i < nt) {
                    const float eg = sm.gate[b][i][0];
#pragma unroll
                    for (int c = 0; c < 4; ++c)
#pragma unroll
                        for (int rr = 0; rr < kRpg; ++rr)
                            s[rr][c] = make_float4(eg * s[rr][c].x, eg * s[rr][c].y, eg * s[rr][c].z, eg * s[rr][c].w);
#pragma unroll
                    for (int j = 0; j < kUpd; ++j) {
                        float4 k[4];
#pragma unroll
                        for (int c = 0; c < 4; ++c) k[c] = *reinterpret_cast<const float4*>(&sm.qk[b][i][1 + j][4 * ls + 32 * c]);
                        const float beta = sm.gate[b][i][1 + j];
                        float p[kRpg], u[kRpg];
                        dots(s, k, p);
#pragma unroll
                        for (int rr = 0; rr < kRpg; ++rr) u[rr] = beta * (sm.v[b][i][j][dl0 + rr] - p[rr]);
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
#pragma unroll
                            for (int rr = 0; rr < kRpg; ++rr) s[rr][c].x = __fmaf_rn(u[rr], k[c].x, s[rr][c].x);
#pragma unroll
                            for (int rr = 0; rr < kRpg; ++rr) s[rr][c].y = __fmaf_rn(u[rr], k[c].y, s[rr][c].y);
#pragma unroll
                            for (int rr = 0; rr < kRpg; ++rr) s[rr][c].z = __fmaf_rn(u[rr], k[c].z, s[rr][c].z);
#pragma unroll
                            for (int rr = 0; rr < kRpg; ++rr) s[rr][c].w = __fmaf_rn(u[rr], k[c].w, s[rr][c].w);
                        }
                    }
                    float4 qv[4];
#pragma unroll
                    for (int c = 0; c < 4; ++c) qv[c] = *reinterpret_cast<const float4*>(&sm.qk[b][i][0][4 * ls + 32 * c]);
                    float o[kRpg];
                    dots(s, qv, o);
                    if (ls == 0) {
#pragma unroll
                        for (int rr = 0; rr < kRpg; ++rr) {
                            sm.o[bo][i][d0 + rr] = o[rr];
                            st_async1(ro + 4u * (uint32_t)((bo * kBlk + i) * kDv + rr), o[rr], rmb + 8u * (uint32_t)bo);
                        }
                    }
                }
            }
            bar_arrive(kBarEmpty + b, kThr);
        }
#pragma unroll
        for (int rr = 0; rr < kRpg; ++rr)
#pragma unroll
            for (int c = 0; c < 4; ++c) *reinterpret_cast<float4*>(Sw + rr * kDk + 32 * c) = s[rr][c];
    } else {
        const int pw = warp - kCons / 32;   // 0 q, 1..3 k_{pw-1}, 4 v, 5 gates
        // Conv lanes, 4 consecutive channels each: warps 0..3 key dims 4 lane .. + 3; warp 4 v_j of value rows
        // 32 rank + 4 (lane & 7) .. + 3, j = lane >> 3 (lanes < 24).
        const bool conv = pw < 1 + kUpd || (pw == 1 + kUpd && lane < kUpd * 8);
        const void* src = nullptr;
        int ld = 0, col = 0, hch = 0;
        const uint16_t* wp = nullptr;
        if (pw == 0) {
            src = L.q, ld = L.ld_q, col = h * kDk + 4 * lane, wp = L.w.q_conv, hch = col;
        } else if (pw < 1 + kUpd) {
            src = L.k, ld = L.ld_k, col = (h * kUpd + pw - 1) * kDk + 4 * lane, wp = L.w.k_conv, hch = kQ + col;
        } else if (pw == 1 + kUpd) {
            src = L.v, ld = L.ld_v, col = (h * kUpd + (lane >> 3)) * kDv + (int)rank * kRows + 4 * (lane & 7);
            wp = L.w.v_conv, hch = kQ + kK + col;
        }
        float cw[4][kTaps] = {}, m1[4] = {}, m2[4] = {}, m3[4] = {};
        if (conv) {
#pragma unroll
            for (int e = 0; e < 4; ++e)
#pragma unroll
                for (int j = 0; j < kTaps; ++j) cw[e][j] = bf16f(wp[(col + e) * kTaps + j]);
        }
        // Gate warp: lane = 4 t + kind (kind 0 the decay, 1..3 the betas), row t of a tile.
        const bool gate_warp = pw == 2 + kUpd, norm_warp = pw >= 1 + kUpd;
        const int gt = lane >> 2, gk = lane & 3;
        float neg_a = 0.0f, dtb = 0.0f;
        if (gate_warp) {
            neg_a = -expf(bf16f(L.w.a_log[h]));
            dtb = bf16f(L.w.dt_bias[h]);
        }
        const float wn0 = bf16f(L.w.o_norm[h * kDv + 2 * lane]), wn1 = bf16f(L.w.o_norm[h * kDv + 2 * lane + 1]);
        if (conv) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                m3[e] = bf16f(hist[hch + e]);
                m2[e] = bf16f(hist[kConv + hch + e]);
                m1[e] = bf16f(hist[2 * kConv + hch + e]);
            }
        }
        if (L.early) pdl_wait();
        const float f = pw == 0 ? kQScale : 1.0f;   // q: x * inv * 128^-0.5; k: x * inv * 1 (exact)
        // gated-norm rows of warps 4, 5: 2 m + rank for m = 2 (pw - 4) + k
        const int gi0 = 4 * (pw - 1 - kUpd) + (int)rank, gi1 = gi0 + 2;
        // Every global input arrives a step before it is used (a load issued where it is needed costs a DRAM round
        // trip per tile): conv inputs by cp.async into this lane's own words of sm.raw (so no barrier; issued once the
        // lane has used the last ones), gate inputs and z in registers.
        auto issue = [&](int tile) {   // conv inputs of a tile, then a commit
            if (conv && tile < ntiles) {
                const int ntl = min(kBlk, n - tile * kBlk);
#pragma unroll
                for (int r = 0; r < kBlk; ++r) {
                    if (r < ntl) {
                        const size_t i = (size_t)(row0 + tile * kBlk + r) * ld + col;
                        void* dst = &sm.raw[r][pw][lane];
                        if (f32) cp_async16(dst, static_cast<const float*>(src) + i);
                        else cp_async8(dst, static_cast<const uint16_t*>(src) + i);
                    }
                }
            }
            cp_async_commit();
        };
        auto gate_raw = [&](int tile) -> uint32_t {
            if (!gate_warp || tile >= ntiles || gt >= min(kBlk, n - tile * kBlk)) return 0u;
            const size_t r = (size_t)(row0 + tile * kBlk + gt);
            const void* p = gk == 0 ? L.a : L.b;
            const size_t i = gk == 0 ? r * L.ld_a + h : r * L.ld_b + h * kUpd + (gk - 1);
            return f32 ? __float_as_uint(static_cast<const float*>(p)[i]) : (uint32_t)static_cast<const uint16_t*>(p)[i];
        };
        auto z_raw = [&](int tile, int gi) -> uint2 {
            uint2 zr = make_uint2(0u, 0u);
            if (!norm_warp || tile < 0 || tile >= ntiles || gi >= min(kBlk, n - tile * kBlk)) return zr;
            const size_t i = (size_t)(row0 + tile * kBlk + gi) * L.ld_z + h * kDv + 2 * lane;
            if (f32) zr = *reinterpret_cast<const uint2*>(static_cast<const float*>(L.z) + i);
            else zr.x = *reinterpret_cast<const uint32_t*>(static_cast<const uint16_t*>(L.z) + i);
            return zr;
        };
        issue(0);
        uint32_t g_nxt = gate_raw(0);
        uint2 z_nxt0 = make_uint2(0u, 0u), z_nxt1 = make_uint2(0u, 0u);
        // Layer::done: the rows of the last step's gated norm (from row dr0, bits dmask), counted at the top of the next
        // step, when its stores have long landed (a fence right behind them would wait for them; that form was not
        // measured: this one costs nothing measurable, kern_gdp_tests follow)
        size_t dr0 = 0;
        unsigned dmask = 0u;
        for (int t = 0; t < ntiles + kLag; ++t) {
            if (norm_warp && L.done) rows_done(L.done, dr0, dmask, lane), dmask = 0u;
            // this step's gate inputs (tile t) and z (tile t - kLag), loaded in the last one; then the next ones
            const uint32_t graw = g_nxt;
            const uint2 zr0 = z_nxt0, zr1 = z_nxt1;
            g_nxt = gate_raw(t + 1);
            z_nxt0 = z_raw(t + 1 - kLag, gi0), z_nxt1 = z_raw(t + 1 - kLag, gi1);
            if (t < ntiles) {
                const int b = t % kStages, nt = min(kBlk, n - t * kBlk);
                // this tile's phase of its o slot (the last one, tile t - kOStages, completed: this warp waited for it)
                if (gate_warp && lane == 0) mbar_expect(&sm.mb_o[t % kOStages], (uint32_t)nt * kOBytes);
                if (conv) {
                    // Step 2 as gdp_kernel: FP32 products and sums in tap order, SiLU, bf16; all rows of the tile at
                    // once (rows >= nt see zeros and are never stored).
                    float y[kBlk][4];
                    {
                        float x[kBlk][4];
                        cp_async_wait_all();   // this lane's copies of tile t
#pragma unroll
                        for (int r = 0; r < kBlk; ++r)
                            raw_vals(r < nt ? sm.raw[r][pw][lane] : make_uint4(0u, 0u, 0u, 0u), f32, x[r]);
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            float w[3 + kBlk];
                            w[0] = m3[e], w[1] = m2[e], w[2] = m1[e];
#pragma unroll
                            for (int r = 0; r < kBlk; ++r) w[3 + r] = x[r][e];
#pragma unroll
                            for (int r = 0; r < kBlk; ++r) {
                                float u = cw[e][0] * w[r];
                                u = u + cw[e][1] * w[r + 1];
                                u = u + cw[e][2] * w[r + 2];
                                u = u + cw[e][3] * w[r + 3];
                                y[r][e] = rbf16(silu_fast(u));
                            }
#pragma unroll
                            for (int k = 1; k <= kBlk; ++k)
                                if (nt == k) m3[e] = w[k], m2[e] = w[k + 1], m1[e] = w[k + 2];
                        }
                    }
                    issue(t + 1);   // after the conv used x: the copies overwrite the words it was read from
                    if (pw < 1 + kUpd) {
                        // Step 4 as gdp_kernel: lane 8 c + ls holds that kernel's float4 c of lane ls, so the sums
                        // (a0 + a1) + (a2 + a3) come from lane bits 3 and 4, then the same three butterfly levels.
#pragma unroll
                        for (int r = 0; r < kBlk; ++r) {
                            float a = __fmaf_rn(y[r][3], y[r][3], __fmaf_rn(y[r][2], y[r][2], __fmaf_rn(y[r][1], y[r][1], y[r][0] * y[r][0])));
                            a = a + __shfl_xor_sync(0xffffffffu, a, 8);
                            a = a + __shfl_xor_sync(0xffffffffu, a, 16);
                            a = group8_sum(a);
                            const float inv = 1.0f / sqrtf(a + kL2Eps);
                            if (r < nt)
                                *reinterpret_cast<float4*>(&sm.qk[b][r][pw][4 * lane]) =
                                    make_float4(y[r][0] * inv * f, y[r][1] * inv * f, y[r][2] * inv * f, y[r][3] * inv * f);
                        }
                    } else {
#pragma unroll
                        for (int r = 0; r < kBlk; ++r)
                            if (r < nt)
                                *reinterpret_cast<float4*>(&sm.v[b][r][lane >> 3][4 * (lane & 7)]) =
                                    make_float4(y[r][0], y[r][1], y[r][2], y[r][3]);
                    }
                } else if (gate_warp && gt < nt) {
                    // Step 5 as gdp_kernel. softplus linear above 20 (FLA / PyTorch).
                    const float g = f32 ? rbf16(__uint_as_float(graw)) : bf16f((uint16_t)graw);
                    if (gk == 0) {
                        const float x = g + dtb;
                        const float sp = x > 20.0f ? x : log1pf(expf(x));
                        sm.gate[b][gt][0] = expf(neg_a * sp);
                    } else {
                        sm.gate[b][gt][gk] = sigm(g);
                    }
                }
                bar_arrive(kBarFull + b, kThr);
            }
            if (t >= kLag) {
                const int tt = t - kLag, ntt = min(kBlk, n - tt * kBlk);
                bar_sync(kBarEmpty + tt % kStages, kThr);   // this CTA's consumers are done with tile t - kLag
                if (norm_warp) {
                    const int bo = tt % kOStages;
                    mbar_wait_cl(&sm.mb_o[bo], (uint32_t)(tt / kOStages) & 1u);   // and the sibling's
                    if (gi0 < ntt)
                        gated_norm(L, *reinterpret_cast<const float2*>(&sm.o[bo][gi0][2 * lane]), zr0, f32, wn0, wn1,
                                   (size_t)(row0 + tt * kBlk + gi0), h, lane);
                    if (gi1 < ntt)
                        gated_norm(L, *reinterpret_cast<const float2*>(&sm.o[bo][gi1][2 * lane]), zr1, f32, wn0, wn1,
                                   (size_t)(row0 + tt * kBlk + gi1), h, lane);
                    dr0 = (size_t)(row0 + tt * kBlk);
                    dmask = (gi0 < ntt ? 1u << gi0 : 0u) | (gi1 < ntt ? 1u << gi1 : 0u);
                }
            }
        }
        if (norm_warp && L.done) rows_done(L.done, dr0, dmask, lane);   // the last tile's rows
        // The hist of this lane's channels: q and k from rank 0 only (both CTAs computed them), v from each; after the
        // cluster barrier, as rank 1 reads the q and k hist at its start (a short sequence can end here before that).
        cluster_arrive();
        cluster_wait();
        if (conv && (pw == 1 + kUpd || rank == 0)) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                hist[hch + e] = bf16bits(m3[e]);
                hist[kConv + hch + e] = bf16bits(m2[e]);
                hist[2 * kConv + hch + e] = bf16bits(m1[e]);
            }
        }
        return;
    }
    cluster_arrive();   // no CTA leaves while its sibling may still store into it
    cluster_wait();
}

}   // namespace split

// ------------------------------------------------------------------------------------------------ chunked prompt
// The prompt form in chunks on tensor cores (README "Chunked form"): the recurrence of kRun = 16 tokens at once, so the
// state meets the rows only in matrix products. Not decode's bits: f16 operands, f32 sums and state. A run's 48 updates
// are steps s = 3 t + j (token t, update j) with key k_s, value v_s, strength beta_s; eg_t is token t's decay, G_t =
// eg_0 .. eg_t, P[t][r] = eg_{r+1} .. eg_t for r <= t (0 above; products, never quotients), t(s) = s / 3. From the
// state S0 at the run's start:
//   X_Q = S0 Q^T, X_K = S0 K^T                          (S0 rounded to f16 as the operand)
//   d_s = beta_s (v_s - G_t(s) X_K[s] - sum_{r < s} P[t(s)][t(r)] (k_s . k_r) d_r)      in 3 blocks of 16 steps:
//       D_B = T_B (R_B - sum_{C < B} N_BC D_C),  T_B = (I + A_BB)^-1 diag(beta), A[s][r] = beta_s P (k_s . k_r), r < s
//   o_t = G_t X_Q[t] + sum_{t(s) <= t} P[t][t(s)] (q_t . k_s) d_s
//   S = G_15 S0 + sum_s P[15][t(s)] d_s k_s^T           (accumulated into the f32 state by the mma itself)
// One CTA per (head, sequence): 4 consumer warps own 16 value rows each, their part of S in the f32 accumulators of
// m16n8 tiles (64 floats per thread; a pair of tiles is the A fragment of an m16k16 product, so the state becomes an
// operand without shuffles). 8 producer warps fill two run stages: seven the conv, SiLU and norms of q, k, v (as
// split_kernel, rounded to bf16 at the same points), one the gates and P, then all of them the products of rows with
// rows (M, N, T); and the gated norm of a finished run. Rows past the end of the last run have q = k = v = 0, beta = 0,
// eg = 1: they change nothing.
namespace chunked {

using split::bar_arrive;
using split::bar_sync;
using split::smem_u32;

constexpr int kRun = 16;                          // tokens per run
constexpr int kBs = 16, kNb = kRun * kUpd / kBs;  // steps per block (the m16 / k16 of the products), blocks per run
constexpr int kSteps = kBs * kNb;                 // 48
constexpr int kConsW = kDv / 16, kProdW = 8;
constexpr int kProd = 32 * kProdW, kThr = 32 * kConsW + kProd;
constexpr int kBarFull = 1, kBarEmpty = 3, kBarProd = 5;   // named barriers; 0 is __syncthreads
constexpr int kLdK = kDk + 8, kLdV = kDv + 8, kLdM = kBs + 8;   // f16 row strides: 8 ldmatrix rows on distinct banks
constexpr int kLdO = kDv + 4;                     // f32: a consumer warp's stores on distinct banks
static_assert(kSteps == kRun * kUpd && kDv % 16 == 0 && kDk % 16 == 0);

struct Smem {
    alignas(16) uint16_t q[2][kRun][kLdK];         // per run stage: qs as f16
    alignas(16) uint16_t k[2][kSteps][kLdK];       // kn
    alignas(16) uint16_t v[2][kSteps][kLdV];       // v as bf16 (no product's operand)
    alignas(16) float o[2][kRun][kLdO];            // the run's o, for the gated norm
    alignas(16) uint16_t m[2][kNb][kBs][kLdM];     // M_B[t][s] = P[t][t(s)] (q_t . k_s)
    alignas(16) uint16_t na[2][kNb][kBs][kLdM];    // -N of the blocks (1,0), (2,0), (2,1)
    alignas(16) uint16_t t[2][kNb][kBs][kLdM];     // T_B
    alignas(16) float p[2][kRun][kRun];            // P
    alignas(8) float gs[2][kSteps];                // per step: G_t(s),
    alignas(8) float pe[2][kSteps];                // P[15][t(s)],
    float beta[2][kSteps];                         // beta_s
    float am[kNb][kBs][kBs + 1];                   // A_BB, scratch of the solve
};
static_assert(sizeof(Smem) <= 99 * 1024, "sm_121a: at most 99 KB of shared memory per block");

// Two f32 to f16x2, RN, `lo` in the low half (the lower k index of a fragment pair).
__device__ __forceinline__ uint32_t h2(float lo, float hi) {
    uint32_t d;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
    return d;
}
__device__ __forceinline__ uint16_t h1(float x) {
    unsigned short r;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
// c += A B, A [m16][k16], B [k16][n8]. With g = lane / 4, q = lane % 4: c = {(g, 2q), (g, 2q+1), (g+8, 2q), (g+8, 2q+1)};
// a = {(g, k 2q..), (g+8, k 2q..), (g, k 8+2q..), (g+8, k 8+2q..)}; b = {(k 2q.., n g), (k 8+2q.., n g)}.
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void frag_a(uint32_t (&a)[4], const float (&c0)[4], const float (&c1)[4]) {
    a[0] = h2(c0[0], c0[1]), a[1] = h2(c0[2], c0[3]), a[2] = h2(c1[0], c1[1]), a[3] = h2(c1[2], c1[3]);
}

// c[u] = rows t of `a` times rows s = 8 u .. 8 u + 7 of `b` over the 128 key dims (both f16 [16][kLdK]).
__device__ __forceinline__ void dots(const uint16_t (*a)[kLdK], const uint16_t (*b)[kLdK], int lane, float (&c)[2][4]) {
    // ldmatrix matrix m = lane / 8: A rows 8 (m & 1) + lane % 8, columns + 8 (m >> 1); B rows 8 (m >> 1) + lane % 8,
    // columns + 8 (m & 1)
    const uint32_t aa = smem_u32(&a[(lane & 7) + ((lane >> 3) & 1) * 8][(lane >> 4) * 8]);
    const uint32_t ba = smem_u32(&b[(lane & 7) + ((lane >> 4) << 3)][((lane >> 3) & 1) * 8]);
#pragma unroll
    for (int u = 0; u < 2; ++u)
#pragma unroll
        for (int e = 0; e < 4; ++e) c[u][e] = 0.f;
#pragma unroll
    for (int ks = 0; ks < kDk / 16; ++ks) {
        uint32_t af[4], bf[4];
        ldsm4(af, aa + 32u * ks);
        ldsm4(bf, ba + 32u * ks);
        mma(c[0], af, bf[0], bf[1]);
        mma(c[1], af, bf[2], bf[3]);
    }
}

// d[t][s] = sign * P[token of row t][token of step s0 + s] * (row t of a . k_(s0 + s)) as f16. Row t is step t0 + t
// (kStepRows: rows of k) or token t (rows of q).
template <bool kStepRows>
__device__ __forceinline__ void build(uint16_t (*d)[kLdM], const uint16_t (*a)[kLdK], const uint16_t (*k)[kLdK],
                                      const float (*p)[kRun], int t0, int s0, float sign, int lane) {
    float c[2][4];
    dots(a, k, lane, c);
    const int g = lane >> 2, q = lane & 3;
#pragma unroll
    for (int e = 0; e < 2; ++e) {   // rows g, g + 8
        const int t = g + 8 * e, tt = kStepRows ? (t0 + t) / kUpd : t;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int s = 8 * u + 2 * q;
            *reinterpret_cast<uint32_t*>(&d[t][s]) = h2(sign * p[tt][(s0 + s) / kUpd] * c[u][2 * e],
                                                        sign * p[tt][(s0 + s + 1) / kUpd] * c[u][2 * e + 1]);
        }
    }
}

// T_B = (I + A_BB)^-1 diag(beta) by forward substitution in f32: lane c < 16 holds column c of the inverse (unit lower
// triangular).
__device__ __forceinline__ void build_t(Smem& sm, int b, int B, int lane) {
    float c[2][4];
    dots(&sm.k[b][B * kBs], &sm.k[b][B * kBs], lane, c);
    float(&am)[kBs][kBs + 1] = sm.am[B];
    const float* const beta = &sm.beta[b][B * kBs];
    const int g = lane >> 2, q = lane & 3;
#pragma unroll
    for (int u = 0; u < 2; ++u)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int t = g + 8 * (e >> 1), s = 8 * u + 2 * q + (e & 1);
            am[t][s] = s < t ? beta[t] * sm.p[b][(B * kBs + t) / kUpd][(B * kBs + s) / kUpd] * c[u][e] : 0.f;
        }
    __syncwarp();
    if (lane < kBs) {
        float x[kBs];
#pragma unroll
        for (int t = 0; t < kBs; ++t) x[t] = t == lane ? 1.f : 0.f;
#pragma unroll
        for (int s = 0; s < kBs - 1; ++s)   // column by column: 15 dependent steps, not 120
#pragma unroll
            for (int t = s + 1; t < kBs; ++t) x[t] = __fmaf_rn(-am[t][s], x[s], x[t]);
        const float bc = beta[lane];
#pragma unroll
        for (int t = 0; t < kBs; ++t) sm.t[b][B][t][lane] = h1(x[t] * bc);
    }
}

// One run of a consumer warp: acc = its value rows j0 = 16 warp .. + 15 of S, n-tile nt the key dims 8 nt .. + 7.
__device__ __forceinline__ void consume(float (&acc)[kDk / 8][4], Smem& sm, int b, int warp, int lane) {
    const int g = lane >> 2, q = lane & 3, j0 = 16 * warp + g;
    // B fragments from rows n of an [n16][k] f16 matrix: ldmatrix matrix m = lane / 8 -> rows 8 (m >> 1) + lane % 8,
    // columns + 8 (m & 1); registers 0, 1 = n-tile 0 (k lo, hi), 2, 3 = n-tile 1
    const int bn = (lane & 7) + ((lane >> 4) << 3), bk = ((lane >> 3) & 1) * 8;
    // fragments of a transposed matrix stored [k][m or n]: rows k = 8 (m >> 1) + lane % 8 for A (columns + 8 (m & 1))
    const int ak = (lane & 7) + ((lane >> 4) & 1) * 8, am = ((lane >> 3) & 1) * 8;
    // 1. X_Q, X_K (m = value row, n = token / step, k = key dim)
    float xq[2][4] = {}, xk[kNb][2][4] = {};
    {
        const uint32_t qa = smem_u32(&sm.q[b][bn][bk]);
        const uint32_t ka = smem_u32(&sm.k[b][bn][bk]);
#pragma unroll
        for (int ks = 0; ks < kDk / 16; ++ks) {
            uint32_t a[4], f[4];
            frag_a(a, acc[2 * ks], acc[2 * ks + 1]);
            ldsm4(f, qa + 32u * ks);
            mma(xq[0], a, f[0], f[1]);
            mma(xq[1], a, f[2], f[3]);
#pragma unroll
            for (int B = 0; B < kNb; ++B) {
                ldsm4(f, ka + 32u * ks + (uint32_t)(B * kBs * kLdK * 2));
                mma(xk[B][0], a, f[0], f[1]);
                mma(xk[B][1], a, f[2], f[3]);
            }
        }
    }
    // 2. D, block after block (k of the products: the steps of block C)
    float dd[kNb][2][4] = {};
    uint32_t ad[kNb][4];
#pragma unroll
    for (int B = 0; B < kNb; ++B) {
        uint32_t f[4];
        float r[2][4];
        ldsm4t(f, smem_u32(&sm.v[b][B * kBs + ak][16 * warp + am]));
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const float2 G = *reinterpret_cast<const float2*>(&sm.gs[b][B * kBs + 8 * u + 2 * q]);
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                r[u][2 * e] = __fmaf_rn(-G.x, xk[B][u][2 * e], __uint_as_float(f[2 * u + e] << 16));
                r[u][2 * e + 1] = __fmaf_rn(-G.y, xk[B][u][2 * e + 1], __uint_as_float(f[2 * u + e] & 0xffff0000u));
            }
        }
#pragma unroll
        for (int C = 0; C < B; ++C) {
            ldsm4(f, smem_u32(&sm.na[b][B == 1 ? 0 : 1 + C][bn][bk]));
            mma(r[0], ad[C], f[0], f[1]);
            mma(r[1], ad[C], f[2], f[3]);
        }
        uint32_t ar[4];
        frag_a(ar, r[0], r[1]);
        ldsm4(f, smem_u32(&sm.t[b][B][bn][bk]));
        mma(dd[B][0], ar, f[0], f[1]);
        mma(dd[B][1], ar, f[2], f[3]);
        frag_a(ad[B], dd[B][0], dd[B][1]);
    }
    // 3. o
    {
        float oo[2][4];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int t = 8 * u + 2 * q;
            const float G0 = sm.gs[b][kUpd * t], G1 = sm.gs[b][kUpd * (t + 1)];
#pragma unroll
            for (int e = 0; e < 2; ++e) oo[u][2 * e] = G0 * xq[u][2 * e], oo[u][2 * e + 1] = G1 * xq[u][2 * e + 1];
        }
#pragma unroll
        for (int B = 0; B < kNb; ++B) {
            uint32_t f[4];
            ldsm4(f, smem_u32(&sm.m[b][B][bn][bk]));
            if (B * kBs < 8 * kUpd) mma(oo[0], ad[B], f[0], f[1]);   // else M is 0 for tokens 0..7
            mma(oo[1], ad[B], f[2], f[3]);
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int t = 8 * u + 2 * q;
            sm.o[b][t][j0] = oo[u][0], sm.o[b][t + 1][j0] = oo[u][1];
            sm.o[b][t][j0 + 8] = oo[u][2], sm.o[b][t + 1][j0 + 8] = oo[u][3];
        }
    }
    // 4. S (k = step, n = key dim: K transposed by ldmatrix)
#pragma unroll
    for (int B = 0; B < kNb; ++B) {
        float e0[4], e1[4];
        const float2 p0 = *reinterpret_cast<const float2*>(&sm.pe[b][B * kBs + 2 * q]);
        const float2 p1 = *reinterpret_cast<const float2*>(&sm.pe[b][B * kBs + 2 * q + 8]);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            e0[2 * e] = dd[B][0][2 * e] * p0.x, e0[2 * e + 1] = dd[B][0][2 * e + 1] * p0.y;
            e1[2 * e] = dd[B][1][2 * e] * p1.x, e1[2 * e + 1] = dd[B][1][2 * e + 1] * p1.y;
        }
        frag_a(ad[B], e0, e1);
    }
    const float Gl = sm.gs[b][kSteps - 1];
    const uint32_t kt = smem_u32(&sm.k[b][(lane & 7) + ((lane >> 3) & 1) * 8][(lane >> 4) * 8]);
#pragma unroll
    for (int np = 0; np < kDk / 16; ++np) {
#pragma unroll
        for (int e = 0; e < 2; ++e)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[2 * np + e][i] = acc[2 * np + e][i] * Gl;
#pragma unroll
        for (int B = 0; B < kNb; ++B) {
            uint32_t f[4];
            ldsm4t(f, kt + 32u * np + (uint32_t)(B * kBs * kLdK * 2));
            mma(acc[2 * np], ad[B], f[0], f[1]);
            mma(acc[2 * np + 1], ad[B], f[2], f[3]);
        }
    }
}

// Approximate forms (a few ulp of f32; the results are rounded to bf16 or f16 right after), without the slow-path
// branches of the C functions and of `row < n ?`: a branch per value keeps the compiler from interleaving a lane's
// values, and a producer warp then waits for one latency chain after the other (README "Chunked form": 0.74 -> 0.40 us
// per token).
__device__ __forceinline__ float rsqrt_a(float x) {
    float r;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ float silu_a(float x) {   // x < -88: e^-x = +inf, so -0
    float e, r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(x * -1.44269504f));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(e + 1.0f));
    return x * r;
}
__device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

// A lane of a conv warp: kE consecutive channels of one head's q, k_j (kE = 4) or v_j (kE = 2), a run's raw rows in
// registers a run ahead. Rows past the sequence's end load its last row again; their outputs are masked to 0.
template <bool kF32>
struct Conv {
    static constexpr int kB = kF32 ? 4 : 2;   // bytes per value
    const char* src;                          // this lane's channels of the sequence's row 0
    size_t ld;                                // bytes per row
    int n;                                    // rows
    int hch;                                  // the first channel in hist
    float w[4][kTaps], m[4][kTaps - 1];       // weights; the last inputs, oldest first
    uint32_t x[kRun][kB];

    template <int kE>
    __device__ __forceinline__ void init(const void* s, int lds, size_t row0, int col, const uint16_t* wp, const uint16_t* hist, int hc,
                                         int rows) {
        src = static_cast<const char*>(s) + (row0 * lds + col) * kB, ld = (size_t)lds * kB, n = rows, hch = hc;
#pragma unroll
        for (int e = 0; e < kE; ++e) {
#pragma unroll
            for (int j = 0; j < kTaps; ++j) w[e][j] = bf16f(wp[(col + e) * kTaps + j]);
#pragma unroll
            for (int j = 0; j < kTaps - 1; ++j) m[e][j] = bf16f(hist[(size_t)j * kConv + hc + e]);
        }
    }
    template <int kE>
    __device__ __forceinline__ void load(int i, int row) {   // row `row` of the sequence into x[i]
        const char* p = src + (size_t)min(row, n - 1) * ld;
        if constexpr (kE * kB == 16) {
            const uint4 v = *reinterpret_cast<const uint4*>(p);
            x[i][0] = v.x, x[i][1] = v.y, x[i][2] = v.z, x[i][3] = v.w;
        } else if constexpr (kE * kB == 8) {
            const uint2 v = *reinterpret_cast<const uint2*>(p);
            x[i][0] = v.x, x[i][1] = v.y;
        } else {
            x[i][0] = *reinterpret_cast<const uint32_t*>(p);
        }
    }
    __device__ __forceinline__ uint32_t pair(int i, int p) const {   // values 2 p, 2 p + 1 of x[i] as bf16
        if constexpr (kF32) return bf16x2(__uint_as_float(x[i][2 * p]), __uint_as_float(x[i][2 * p + 1]));
        else return x[i][p];
    }
    // Rows rs .. rs + kRun - 1 (rs = 16 r) into dst (row i at dst + i * step), 4 at a time: conv, SiLU, bf16 as
    // split_kernel; kE = 4: L2-normalised over the warp's 128 channels, times `scale`, as f16; kE = 2: the bf16 values.
    template <int kE>
    __device__ __forceinline__ void run(int rs, uint16_t* dst, int step, float scale) {
#pragma unroll
        for (int qt = 0; qt < kRun; qt += 4) {
            float u[kE][kTaps - 1 + 4];
#pragma unroll
            for (int e = 0; e < kE; ++e)
#pragma unroll
                for (int j = 0; j < kTaps - 1; ++j) u[e][j] = m[e][j];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int p = 0; p < kE / 2; ++p) {
                    const uint32_t v = pair(qt + i, p);
                    u[2 * p][kTaps - 1 + i] = bf_lo(v), u[2 * p + 1][kTaps - 1 + i] = bf_hi(v);
                }
                load<kE>(qt + i, rs + kRun + qt + i);
            }
#pragma unroll
            for (int e = 0; e < kE; ++e)
#pragma unroll
                for (int j = 0; j < kTaps - 1; ++j) m[e][j] = u[e][4 + j];
            uint32_t y[4][kE / 2];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t live = rs + qt + i < n ? 0xffffffffu : 0u;
                float s[kE];
#pragma unroll
                for (int e = 0; e < kE; ++e) {
                    float a = w[e][0] * u[e][i];
#pragma unroll
                    for (int j = 1; j < kTaps; ++j) a = __fmaf_rn(w[e][j], u[e][i + j], a);
                    s[e] = silu_a(a);
                }
#pragma unroll
                for (int p = 0; p < kE / 2; ++p) y[i][p] = bf16x2(s[2 * p], s[2 * p + 1]) & live;
            }
            if constexpr (kE == 4) {
                float q[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    q[i] = bf_lo(y[i][0]) * bf_lo(y[i][0]);
                    q[i] = __fmaf_rn(bf_hi(y[i][0]), bf_hi(y[i][0]), q[i]);
                    q[i] = __fmaf_rn(bf_lo(y[i][1]), bf_lo(y[i][1]), q[i]);
                    q[i] = __fmaf_rn(bf_hi(y[i][1]), bf_hi(y[i][1]), q[i]);
                }
#pragma unroll
                for (int d = 16; d > 0; d >>= 1)
#pragma unroll
                    for (int i = 0; i < 4; ++i) q[i] = q[i] + __shfl_xor_sync(0xffffffffu, q[i], d);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float f = rsqrt_a(q[i] + kL2Eps) * scale;
                    *reinterpret_cast<uint2*>(dst + (qt + i) * step) =
                        make_uint2(h2(bf_lo(y[i][0]) * f, bf_hi(y[i][0]) * f), h2(bf_lo(y[i][1]) * f, bf_hi(y[i][1]) * f));
                }
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) *reinterpret_cast<uint32_t*>(dst + (qt + i) * step) = y[i][0];
            }
        }
    }
    // hist after the sequence: its last 3 inputs (the state's own ones where it is shorter; ascending: read before
    // they are overwritten).
    template <int kE>
    __device__ __forceinline__ void finish(uint16_t* hist) {
#pragma unroll
        for (int j = 0; j < kTaps - 1; ++j) {
            const int row = n - (kTaps - 1) + j;
            uint32_t v[2] = {};
            if (row >= 0) {
                load<kE>(0, row);
#pragma unroll
                for (int p = 0; p < kE / 2; ++p) v[p] = pair(0, p);
            } else {
#pragma unroll
                for (int p = 0; p < kE / 2; ++p)
                    v[p] = *reinterpret_cast<const uint32_t*>(hist + (size_t)(row + kTaps - 1) * kConv + hch + 2 * p);
            }
#pragma unroll
            for (int p = 0; p < kE / 2; ++p) *reinterpret_cast<uint32_t*>(hist + (size_t)j * kConv + hch + 2 * p) = v[p];
        }
    }
};

// Step 7 (split::gated_norm, with the approximate forms) for rows i and i + kProdW of a finished run at once, those
// below `live`; row: the run's row 0 in the launch, z: their raw words.
template <bool kF32>
__device__ __forceinline__ void gated_norm2(const Layer& L, const float (*o)[kLdO], const uint2 (&z)[2], float wn0, float wn1,
                                            size_t row, int i, int live, int h, int lane) {
    float r[2][2], q[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const float2 v = *reinterpret_cast<const float2*>(&o[i + kProdW * k][2 * lane]);
        const uint32_t zw = kF32 ? bf16x2(__uint_as_float(z[k].x), __uint_as_float(z[k].y)) : z[k].x;
        const uint32_t ow = L.round_o ? bf16x2(v.x, v.y) : 0u;
        r[k][0] = (L.round_o ? bf_lo(ow) : v.x) * silu_a(bf_lo(zw));
        r[k][1] = (L.round_o ? bf_hi(ow) : v.y) * silu_a(bf_hi(zw));
        q[k] = __fmaf_rn(r[k][1], r[k][1], r[k][0] * r[k][0]);
        if (L.o_debug && i + kProdW * k < live)
            *reinterpret_cast<float2*>(L.o_debug + (row + i + kProdW * k) * L.ld_o + h * kDv + 2 * lane) = v;
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1)
#pragma unroll
        for (int k = 0; k < 2; ++k) q[k] = q[k] + __shfl_xor_sync(0xffffffffu, q[k], d);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const float inv = rsqrt_a(q[k] * (1.0f / kDv) + kNormEps);
        if (i + kProdW * k < live) put_out(L, row + i + kProdW * k, h, lane, r[k][0] * inv * wn0, r[k][1] * inv * wn1);
    }
}

// Pipeline, run r in stage b = r & 1:
//   producers: [r >= 2] sync EMPTY[b], gated norm of run r - 2; q, k, v, gates of run r; sync PROD; M, N, T; arrive FULL[b]
//   consumers: sync FULL[b]; the run; arrive EMPTY[b]
// Global inputs are loaded into registers a run ahead (a run's 45 KB of f32 rows would not fit beside the stages).
template <bool kF32>
__global__ void __launch_bounds__(kThr, 1) chunk_kernel(const Layer L, const int32_t*, const Seq* seqs) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem& sm = *reinterpret_cast<Smem*>(smem_raw);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    pdl_trigger();
    if (!L.early) pdl_wait();
    const Seq sq = seqs[blockIdx.y];
    const int row0 = sq.row0, n = live_rows(L, sq), h = blockIdx.x;
    if (n <= 0) {
        if (L.early) pdl_wait();
        return;
    }
    float* const S = L.state_base + (size_t)sq.state * L.state_stride;
    uint16_t* const hist = reinterpret_cast<uint16_t*>(S + kStateS);
    const int nruns = (n + kRun - 1) / kRun;

    if (warp < kConsW) {
        const int g = lane >> 2, q = lane & 3;
        float* const Sw = S + ((size_t)h * kDv + 16 * warp + g) * kDk + 2 * q;
        float acc[kDk / 8][4];
#pragma unroll
        for (int nt = 0; nt < kDk / 8; ++nt) {
            const float2 a = *reinterpret_cast<const float2*>(Sw + 8 * nt), c = *reinterpret_cast<const float2*>(Sw + 8 * kDk + 8 * nt);
            acc[nt][0] = a.x, acc[nt][1] = a.y, acc[nt][2] = c.x, acc[nt][3] = c.y;
        }
        if (L.early) pdl_wait();
        for (int r = 0; r < nruns; ++r) {
            const int b = r & 1;
            bar_sync(kBarFull + b, kThr);
            consume(acc, sm, b, warp, lane);
            bar_arrive(kBarEmpty + b, kThr);
        }
#pragma unroll
        for (int nt = 0; nt < kDk / 8; ++nt) {
            *reinterpret_cast<float2*>(Sw + 8 * nt) = make_float2(acc[nt][0], acc[nt][1]);
            *reinterpret_cast<float2*>(Sw + 8 * kDk + 8 * nt) = make_float2(acc[nt][2], acc[nt][3]);
        }
        return;
    }
    // Producers pw: 0 q, 1..3 k_{pw-1} (4 channels per lane); 4, 5, 7 v_0, v_1, v_2 (2 per lane); 6 the gates. The warps
    // of a scheduler (pw mod 4) then hold about the same work.
    const int pw = warp - kConsW, vj = pw == 7 ? 2 : pw - 4;
    const bool wide = pw < 1 + kUpd, gate_warp = pw == 6;
    Conv<kF32> cv;
    uint16_t* dst = nullptr;   // stage 0
    int dstep = 0, dstage = 0;
    if (pw == 0) {
        const int c = h * kDk + 4 * lane;
        cv.template init<4>(L.q, L.ld_q, row0, c, L.w.q_conv, hist, c, n);
        dst = &sm.q[0][0][4 * lane], dstep = kLdK, dstage = kRun * kLdK;
    } else if (wide) {
        const int c = (h * kUpd + pw - 1) * kDk + 4 * lane;
        cv.template init<4>(L.k, L.ld_k, row0, c, L.w.k_conv, hist, kQ + c, n);
        dst = &sm.k[0][pw - 1][4 * lane], dstep = kUpd * kLdK, dstage = kSteps * kLdK;
    } else if (!gate_warp) {
        const int c = (h * kUpd + vj) * kDv + 2 * lane;
        cv.template init<2>(L.v, L.ld_v, row0, c, L.w.v_conv, hist, kQ + kK + c, n);
        dst = &sm.v[0][vj][2 * lane], dstep = kUpd * kLdV, dstage = kSteps * kLdV;
    }
    float neg_a = 0.0f, dtb = 0.0f;
    if (gate_warp) {
        neg_a = -expf(bf16f(L.w.a_log[h]));
        dtb = bf16f(L.w.dt_bias[h]);
    }
    const float wn0 = bf16f(L.w.o_norm[h * kDv + 2 * lane]), wn1 = bf16f(L.w.o_norm[h * kDv + 2 * lane + 1]);
    if (L.early) pdl_wait();
    const float scale = pw == 0 ? kQScale : 1.0f;
    // The gate warp: lanes t and 16 + t for row t of a run: decay and beta0, beta1 and beta2.
    const int gt = lane & 15, gk = lane >> 4;
    auto raw1 = [&](const void* p, size_t i) -> uint32_t {
        return kF32 ? __float_as_uint(static_cast<const float*>(p)[i]) : (uint32_t)static_cast<const uint16_t*>(p)[i];
    };
    auto val1 = [&](uint32_t w) { return kF32 ? rbf16(__uint_as_float(w)) : bf16f((uint16_t)w); };
    auto gate_in = [&](int run) -> uint2 {
        const int row = run * kRun + gt;
        if (row >= n) return make_uint2(0u, 0u);
        const size_t r = (size_t)(row0 + row);
        return gk == 0 ? make_uint2(raw1(L.a, r * L.ld_a + h), raw1(L.b, r * L.ld_b + h * kUpd))
                       : make_uint2(raw1(L.b, r * L.ld_b + h * kUpd + 1), raw1(L.b, r * L.ld_b + h * kUpd + 2));
    };
    auto z_in = [&](int run, int i) -> uint2 {   // z of row i of a run (this lane's two values); past the end: the last row's
        const size_t e = (size_t)(row0 + min(max(run, 0) * kRun + i, n - 1)) * L.ld_z + h * kDv + 2 * lane;
        if constexpr (kF32) return *reinterpret_cast<const uint2*>(static_cast<const float*>(L.z) + e);
        else return make_uint2(*reinterpret_cast<const uint32_t*>(static_cast<const uint16_t*>(L.z) + e), 0u);
    };
    uint2 g_nxt = make_uint2(0u, 0u), z_nxt[2] = {};
    if (gate_warp) {
        g_nxt = gate_in(0);
    } else {
#pragma unroll
        for (int i = 0; i < kRun; ++i) {
            if (wide) cv.template load<4>(i, i);
            else cv.template load<2>(i, i);
        }
    }
    size_t dr0 = 0;   // Layer::done: the rows of the last step's gated norm, counted a step later (as split_kernel)
    unsigned dmask = 0u;
    for (int r = 0; r < nruns + 2; ++r) {
        const int b = r & 1, rs = r * kRun;
        if (L.done) rows_done(L.done, dr0, dmask, lane), dmask = 0u;
        const uint2 z[2] = {z_nxt[0], z_nxt[1]};
        z_nxt[0] = z_in(r - 1, pw), z_nxt[1] = z_in(r - 1, pw + kProdW);
        if (r >= 2) {
            const int live = n - (rs - 2 * kRun);   // the run's rows, or more
            bar_sync(kBarEmpty + b, kThr);   // the consumers are done with run r - 2: its stage is free, its o is there
            dr0 = (size_t)(row0 + rs - 2 * kRun);
            gated_norm2<kF32>(L, sm.o[b], z, wn0, wn1, dr0, pw, live, h, lane);
            dmask = (pw < live ? 1u << pw : 0u) | (pw + kProdW < live ? 1u << (pw + kProdW) : 0u);
        }
        if (r >= nruns) continue;
        if (wide) {
            cv.template run<4>(rs, dst + b * dstage, dstep, scale);
        } else if (!gate_warp) {
            cv.template run<2>(rs, dst + b * dstage, dstep, scale);
        } else {
            const uint2 gr = g_nxt;
            g_nxt = gate_in(r + 1);
            // Step 5 as split_kernel; padded rows: eg = 1, beta = 0
            float eg = 1.0f, b0 = 0.0f, b1 = 0.0f;
            if (rs + gt < n) {
                if (gk == 0) {
                    const float x = val1(gr.x) + dtb;
                    const float sp = x > 20.0f ? x : log1pf(expf(x));
                    eg = expf(neg_a * sp);
                    b0 = sigm(val1(gr.y));
                } else {
                    b0 = sigm(val1(gr.x)), b1 = sigm(val1(gr.y));
                }
            }
            if (gk == 0) {
                sm.beta[b][kUpd * gt] = b0;
            } else {
                sm.beta[b][kUpd * gt + 1] = b0, sm.beta[b][kUpd * gt + 2] = b1;
            }
            // lane t < 16: P[t][s] = eg_{s+1} .. eg_t from s = t down, G_t = P[t][0] eg_0
            float p[kRun];
            p[kRun - 1] = lane == kRun - 1 ? 1.0f : 0.0f;
#pragma unroll
            for (int s = kRun - 2; s >= 0; --s) {
                const float d = __shfl_sync(0xffffffffu, eg, s + 1);
                p[s] = s > lane ? 0.0f : s == lane ? 1.0f : p[s + 1] * d;
            }
            const float G = p[0] * __shfl_sync(0xffffffffu, eg, 0);
            if (gk == 0) {
#pragma unroll
                for (int s = 0; s < kRun; s += 4)
                    *reinterpret_cast<float4*>(&sm.p[b][gt][s]) = make_float4(p[s], p[s + 1], p[s + 2], p[s + 3]);
#pragma unroll
                for (int j = 0; j < kUpd; ++j) sm.gs[b][kUpd * gt + j] = G;
            }
            __syncwarp();
            if (gk == 0) {
                const float pe = sm.p[b][kRun - 1][gt];
#pragma unroll
                for (int j = 0; j < kUpd; ++j) sm.pe[b][kUpd * gt + j] = pe;
            }
        }
        bar_sync(kBarProd, kProd);   // q, k, P, beta of run r are in stage b
        if (pw < kNb) {
            build<false>(sm.m[b][pw], sm.q[b], &sm.k[b][pw * kBs], sm.p[b], 0, pw * kBs, 1.0f, lane);
        } else if (pw < 2 * kNb) {
            build_t(sm, b, pw - kNb, lane);
        } else if (pw == 2 * kNb) {
            build<true>(sm.na[b][0], &sm.k[b][kBs], sm.k[b], sm.p[b], kBs, 0, -1.0f, lane);
            build<true>(sm.na[b][1], &sm.k[b][2 * kBs], sm.k[b], sm.p[b], 2 * kBs, 0, -1.0f, lane);
        } else {
            build<true>(sm.na[b][2], &sm.k[b][2 * kBs], &sm.k[b][kBs], sm.p[b], 2 * kBs, kBs, -1.0f, lane);
        }
        bar_arrive(kBarFull + b, kThr);
    }
    if (L.done) rows_done(L.done, dr0, dmask, lane);
    if (wide) cv.template finish<4>(hist);
    else if (!gate_warp) cv.template finish<2>(hist);
}

}   // namespace chunked

// ------------------------------------------------------------------------------------------------ A4 rows beside
// a4_follow (gdp.h): one warp per CTA; row r of the launch (sequences in table order, flat index k) belongs to CTA
// k mod gridDim.x. A row's 1,536 values sit in the warp as kern/prod's pass holds them in its first 6 warps: lane l
// holds the 8-value chunks 32 j + l, so chunk c is in lane c mod 32 as in the pass's thread c, and a4.cuh's put (shuffles
// within 8-lane steps) gets the same lanes; the unit is the exact maximum, whatever the order. So the bytes are the
// pass's. Rows of one CTA complete about every gridDim.x / 8 tiles (several us apart): it sleeps between polls.
namespace follow {

constexpr int kJ = kOut / 256;   // chunks of 8 values per lane
static_assert(kOut % 256 == 0);

__device__ __forceinline__ unsigned ld_relaxed(const unsigned* p) {
    unsigned v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint4 ld_cg(const void* p) {   // L2 only: the core's rows, written from other SMs
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}

__global__ void __launch_bounds__(32) a4_kernel(const uint16_t* __restrict__ x, int ldx, uint8_t* __restrict__ q, int ldq,
                                                float* __restrict__ u, unsigned* done, const Seq* seqs, int max_seqs) {
    pdl_trigger();   // GDP wo may be placed: it waits for this kernel's completion
    const int G = (int)gridDim.x, c = (int)blockIdx.x, lane = (int)threadIdx.x;
    int k0 = 0;   // flat index of the sequence's first row
    for (int p = 0; p < max_seqs; ++p) {
        const Seq sq = seqs[p];   // host-written before the launch (as `early` reads it)
        if (sq.nrows <= 0) continue;
        for (int i = ((c - k0) % G + G) % G; i < sq.nrows; i += G) {
            const size_t row = (size_t)(sq.row0 + i);
            unsigned* const d = done + row;
            if (ld_relaxed(d) < (unsigned)kHeads) {
                unsigned ns = 128;
                do {
                    __nanosleep(ns);
                    ns = ns < 1024 ? 2 * ns : ns;
                } while (ld_relaxed(d) < (unsigned)kHeads);
            }
            asm volatile("fence.acq_rel.gpu;" ::: "memory");   // with the poll that saw kHeads: acquire
            const uint16_t* const xr = x + row * ldx;
            float v[kJ][8];
#pragma unroll
            for (int j = 0; j < kJ; ++j) {
                const uint4 w = ld_cg(xr + 8 * (32 * j + lane));
                const uint32_t pw[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
                for (int e = 0; e < 4; ++e) v[j][2 * e] = __uint_as_float(pw[e] << 16), v[j][2 * e + 1] = __uint_as_float(pw[e] & 0xffff0000u);
            }
            float m = 0.f;
#pragma unroll
            for (int j = 0; j < kJ; ++j)
#pragma unroll
                for (int e = 0; e < 8; ++e) m = fmaxf(m, fabsf(v[j][e]));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            const float s = m > 0.f ? __fdiv_rn(m, 2688.f) : 1.f;   // a4.cuh quantize_row's unit
            if (lane == 0) {
                u[row] = s;
                *d = 0u;   // every head has counted: the next launch starts from 0
            }
            uint8_t* const qr = q + row * ldq;
#pragma unroll
            for (int j = 0; j < kJ; ++j) kern::a4::put(v[j], s, qr, kOut, (32 * j + lane) >> 3, true);
        }
        k0 += sq.nrows;
    }
    pdl_wait();   // completes after the prompt launch: whatever waits for this kernel sees all of it
}

}   // namespace follow

cudaError_t launch(const void* f, dim3 grid, const Layer& L, const int32_t* row_state, const Seq* seqs,
                   cudaStream_t s, bool pdl, int threads = kThreads, size_t smem = sizeof(Smem), int cluster = 1) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(threads);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = s;
    cudaLaunchAttribute at[2];
    int na = 0;
    if (pdl) {
        at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[na].val.programmaticStreamSerializationAllowed = 1;
        ++na;
    }
    if (cluster > 1) {
        at[na].id = cudaLaunchAttributeClusterDimension;
        at[na].val.clusterDim.x = cluster;
        at[na].val.clusterDim.y = 1;
        at[na].val.clusterDim.z = 1;
        ++na;
    }
    cfg.attrs = na ? at : nullptr;
    cfg.numAttrs = na;
    Layer copy = L;
    void* args[] = {&copy, &row_state, &seqs};
    return cudaLaunchKernelExC(&cfg, f, args);
}

cudaError_t smem_attr() {   // more than 48 KB of shared memory: once per kernel
    static const cudaError_t e = [] {
        for (const void* f : {(const void*)gdp_kernel<Mode::decode>, (const void*)gdp_kernel<Mode::prompt>,
                              (const void*)gdp_kernel<Mode::window>}) {
            const cudaError_t r = cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(Smem));
            if (r != cudaSuccess) return r;
        }
        for (const void* f : {(const void*)chunked::chunk_kernel<true>, (const void*)chunked::chunk_kernel<false>}) {
            const cudaError_t r = cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(chunked::Smem));
            if (r != cudaSuccess) return r;
        }
        return cudaFuncSetAttribute((const void*)split::split_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    (int)sizeof(split::Smem));
    }();
    return e;
}

}   // namespace

cudaError_t decode(const Layer& L, const int32_t* row_state, int rows_cap, cudaStream_t s, bool pdl) {
    if (rows_cap <= 0) return cudaSuccess;
    if (L.done) return cudaErrorInvalidValue;   // prompt forms only
    if (const cudaError_t e = smem_attr(); e != cudaSuccess) return e;
    return launch((const void*)gdp_kernel<Mode::decode>, dim3(kHeads, rows_cap), L, row_state, nullptr, s, pdl);
}

cudaError_t prompt_cta(const Layer& L, const Seq* seqs, int max_seqs, cudaStream_t s, bool pdl) {
    if (max_seqs <= 0) return cudaSuccess;
    if (L.done && !L.out16) return cudaErrorInvalidValue;
    if (const cudaError_t e = smem_attr(); e != cudaSuccess) return e;
    return launch((const void*)gdp_kernel<Mode::prompt>, dim3(kHeads, max_seqs), L, nullptr, seqs, s, pdl);
}

cudaError_t prompt_split(const Layer& L, const Seq* seqs, int max_seqs, cudaStream_t s, bool pdl) {
    if (max_seqs <= 0) return cudaSuccess;
    if (L.done && !L.out16) return cudaErrorInvalidValue;
    if (const cudaError_t e = smem_attr(); e != cudaSuccess) return e;
    return launch((const void*)split::split_kernel, dim3(2 * kHeads, max_seqs), L, nullptr, seqs, s, pdl, split::kThr,
                  sizeof(split::Smem), 2);
}

cudaError_t prompt_chunked(const Layer& L, const Seq* seqs, int max_seqs, cudaStream_t s, bool pdl) {
    if (max_seqs <= 0) return cudaSuccess;
    if (L.done && !L.out16) return cudaErrorInvalidValue;
    if (const cudaError_t e = smem_attr(); e != cudaSuccess) return e;
    const void* f = L.in == Fmt::f32 ? (const void*)chunked::chunk_kernel<true> : (const void*)chunked::chunk_kernel<false>;
    return launch(f, dim3(kHeads, max_seqs), L, nullptr, seqs, s, pdl, chunked::kThr, sizeof(chunked::Smem));
}

cudaError_t prompt(const Layer& L, const Seq* seqs, int max_seqs, cudaStream_t s, bool pdl) {
    // NIBBLER_GDP_SPLIT=0 (read once): the one-CTA form, for A B comparisons of whole runs (the same bits)
    static const bool use_split = [] {
        const char* e = std::getenv("NIBBLER_GDP_SPLIT");
        return !(e && e[0] == '0');
    }();
    return use_split ? prompt_split(L, seqs, max_seqs, s, pdl) : prompt_cta(L, seqs, max_seqs, s, pdl);
}

cudaError_t window(const Layer& L, const Seq* seqs, int max_seqs, const int32_t* row_out, cudaStream_t s, bool pdl) {
    if (max_seqs <= 0) return cudaSuccess;
    if (L.done) return cudaErrorInvalidValue;   // prompt forms only
    if (const cudaError_t e = smem_attr(); e != cudaSuccess) return e;
    return launch((const void*)gdp_kernel<Mode::window>, dim3(kHeads, max_seqs), L, row_out, seqs, s, pdl);
}

cudaError_t a4_follow(const uint16_t* out16, int ld_out16, uint8_t* q, int ldq, float* u, unsigned* done, const Seq* seqs,
                      int max_seqs, cudaStream_t s, bool pdl, int ctas, int smem) {
    if (max_seqs <= 0) return cudaSuccess;
    if (!out16 || !q || !u || !done || !seqs || (reinterpret_cast<uintptr_t>(out16) & 15) || ld_out16 < kOut || ld_out16 % 8 ||
        ldq < kOut + kOut / 8 || ldq % 16 || ctas < 0 || smem < -1 || smem > 48 * 1024)
        return cudaErrorInvalidValue;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(ctas > 0 ? ctas : 48);
    cfg.blockDim = dim3(32);
    cfg.dynamicSmemBytes = smem >= 0 ? (size_t)smem : 4096;
    cfg.stream = s;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = pdl ? at : nullptr;
    cfg.numAttrs = pdl ? 1 : 0;
    return cudaLaunchKernelEx(&cfg, follow::a4_kernel, out16, ld_out16, q, ldq, u, done, seqs, max_seqs);
}

}   // namespace fp4::gdp
