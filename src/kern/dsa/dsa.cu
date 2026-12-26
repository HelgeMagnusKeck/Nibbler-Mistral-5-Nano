// dsa.cu - the DSA kernels of dsa.h: append (K, V, indexer key, indexer query into caches and scratch), index scores on
// FP8 tensor cores (mma m16n8k32 e4m3), exact top-2048 (radix select, ties to the lower position; prompt rows without
// stored scores), attention over the selection on BF16 tensor cores in fixed 64-key groups, the group merge.
#include "src/kern/dsa/dsa.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "src/kern/prod/a4p.cuh"
#include "src/kern/prod/q8g.cuh"

namespace fp4::dsa {
namespace {

constexpr unsigned kFull = 0xFFFFFFFFu;
constexpr float kAttScale = 0.0625f;                  // 256^-0.5 (spec 03 2)
constexpr float kIdxWScale = 0.044194173824159216f;   // 128^-0.5 * 4^-0.5 (spec 03 2)
constexpr float kIdxEps = 1e-6f;

// ---------------------------------------------------------------- small device helpers

__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

__device__ __forceinline__ uint16_t bf16_bits(float x) { return __bfloat16_as_ushort(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float bf16_val(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
__device__ __forceinline__ float bf16_round(float x) { return bf16_val(bf16_bits(x)); }
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    return (uint32_t)bf16_bits(lo) | ((uint32_t)bf16_bits(hi) << 16);
}

// An input value as the reference uses it: the projection output rounded to bf16 (exact for bf16 input).
__device__ __forceinline__ float load_in(const void* p, Fmt f, size_t i) {
    return f == Fmt::f32 ? bf16_round(static_cast<const float*>(p)[i]) : bf16_val(static_cast<const uint16_t*>(p)[i]);
}
// Two adjacent input values (i even) as a bf16x2 register, lower index in the low half.
__device__ __forceinline__ uint32_t load_in2(const void* p, Fmt f, size_t i) {
    if (f == Fmt::f32) {
        const float2 v = *reinterpret_cast<const float2*>(static_cast<const float*>(p) + i);
        return pack_bf16(v.x, v.y);
    }
    return *reinterpret_cast<const uint32_t*>(static_cast<const uint16_t*>(p) + i);
}

// The checkpoint's scale rule 2^ceil(log2(amax / 448)) (spec 03 4.2, 4.6), from the f32 quotient as the reference
// computes it. amax > 0 and amax / 448 a normal number.
__device__ __forceinline__ float pow2_scale(float amax) {
    const float r = amax / 448.0f;
    const uint32_t u = __float_as_uint(r);
    if ((u & 0x7FFFFFu) == 0) return r;
    return __uint_as_float(((u >> 23) + 1u) << 23);
}
// e4m3 code of x (RN, ties to even, saturating at +-448: the reference's clamp then cast).
__device__ __forceinline__ uint32_t e4m3_code(float x) {
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.0f), "f"(x));
    return r & 0xFFu;
}
// Two e4m3 codes (low byte = lower index) times a power-of-two scale, exactly, as a bf16x2 register.
__device__ __forceinline__ uint32_t e4m3x2_bf16x2(uint32_t c2, float s) {
    uint32_t h;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"((uint16_t)c2));
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
    return pack_bf16(f.x * s, f.y * s);
}
// 16 e4m3 codes (one 16-byte piece of a cached K or V, one scale) to 8 bf16x2 registers, the bits of e4m3x2_bf16x2
// (lever 48: the attend's decode took 8 instructions per pair, about half the fp8 kernel's work). A code's 7 magnitude
// bits placed at bf16 bits 10..4 (its sign at 15) read as a bf16 of the code's value x 2^-120: normal codes get the
// exponent field e (2^(e-127) instead of 2^(e-7)), subnormal codes a bf16 subnormal of the same mantissa (m 2^-129
// instead of m 2^-9). One bf16 multiply by 2^120 s then gives the value; for s = 2^-117 .. 2^7 every product is a bf16
// normal with at most 4 significant bits, so neither path rounds and both give the same bits (signed zeros too). Other
// scales and pieces holding a NaN code (0x7F / 0xFF: append never writes one but for a NaN input) take the old path.
// Per pair: a byte permute with sign fill, a shift, a mask, a bf16x2 multiply.
__device__ __forceinline__ bool e4m3x16_fast_ok(const uint4 w, float s) {
    const uint32_t u = __float_as_uint(s);
    const uint32_t nan = ((w.x & 0x7F7F7F7Fu) + 0x01010101u) | ((w.y & 0x7F7F7F7Fu) + 0x01010101u) |
                         ((w.z & 0x7F7F7F7Fu) + 0x01010101u) | ((w.w & 0x7F7F7F7Fu) + 0x01010101u);
    return (u & 0x807FFFFFu) == 0 && u - (10u << 23) <= (124u << 23) && !(nan & 0x80808080u);
}
__device__ __forceinline__ void e4m3x16_fast(const uint4 w, float s, uint32_t (&o)[8]) {
    const uint32_t u = __float_as_uint(s), m16 = (u + (120u << 23)) >> 16, m = m16 | (m16 << 16);   // bf16x2 2^120 s
    const uint32_t wd[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        // bytes [sign fill of c1, c1, sign fill of c0, c0] and the same of c3, c2 (prmt's sign-replicate selector bit;
        // __byte_perm keeps only 3 bits of each selector nibble)
        uint32_t b[2];
        asm("prmt.b32 %0, %1, 0, 0x9180;" : "=r"(b[0]) : "r"(wd[i]));
        asm("prmt.b32 %0, %1, 0, 0xB3A2;" : "=r"(b[1]) : "r"(wd[i]));
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t v = (b[h] << 4) & 0x87F087F0u;
            asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(o[2 * i + h]) : "r"(v), "r"(m));
        }
    }
}
__device__ __forceinline__ void e4m3x16_slow(const uint4 w, float s, uint32_t (&o)[8]) {
    const uint32_t wd[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        o[2 * i] = e4m3x2_bf16x2(wd[i] & 0xFFFFu, s);
        o[2 * i + 1] = e4m3x2_bf16x2(wd[i] >> 16, s);
    }
}
__device__ __forceinline__ void e4m3x16_bf16(const uint4 w, float s, uint32_t (&o)[8]) {
    if (e4m3x16_fast_ok(w, s)) e4m3x16_fast(w, s, o);
    else e4m3x16_slow(w, s, o);
}

// Order key of a score: larger score, larger key; -0 and +0 are one key.
__device__ __forceinline__ uint32_t order_key(float x) {
    uint32_t u = __float_as_uint(x);
    if (x == 0.0f) u = 0;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// The float whose order key is k (k from a finite float, or with its low bits cleared): x >= key_float(k) exactly when
// order_key(x) >= k.
__device__ __forceinline__ float key_float(uint32_t k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k);
}
// Key of a candidate in a total order: score first, then the lower position.
__device__ __forceinline__ uint64_t cand_key(uint32_t okey, int32_t pos) {
    return ((uint64_t)okey << 32) | (uint32_t)~pos;
}

// A load the compiler may not sink into the branch that uses it (the score loop issues two rounds ahead).
__device__ __forceinline__ float ldg_nc4(const float* p) {
    float v;
    asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool ok) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(s), "l"(gmem), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], const void* p) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
// 32 rows of 16 bytes (lane l gives row l's address), transposed, as B operands of two m16n8k32 products: lane 4 g + t gets
// rows 4 t .. 4 t + 3 of columns g (r0) and g + 8 (r1), rows 16 + 4 t .. of the same columns in r2 and r3.
__device__ __forceinline__ void ldsm_t8(uint32_t (&r)[4], const void* p) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
// Four values as e4m3 codes (RN, saturating), v0 in the lowest byte.
__device__ __forceinline__ uint32_t e4m3x4(float v0, float v1, float v2, float v3) {
    uint32_t r;
    asm("{ .reg .b16 a, b;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 a, %2, %1;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 b, %4, %3;\n\t"
        "mov.b32 %0, {a, b}; }"
        : "=r"(r) : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
    return r;
}
__device__ __forceinline__ float ex2_ftz(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_e4m3(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(kFull, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(kFull, v, o));
    return v;
}

// ---------------------------------------------------------------- append

// One CTA of 256 threads per row: thread i owns K[i], V[i]; warps 0-3 the indexer query heads 0-3 (rows that select),
// warp 4 the indexer key (lane: dims 4 lane .. 4 lane + 3).
__global__ void __launch_bounds__(256) append_kernel(const Layer L, const Row* rows) {
    __shared__ float amax_s[8][2];
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x;
    const Row row = rows[r];
    if (row.pos < 0) return;
    const size_t slot = (size_t)row.base + (size_t)row.pos;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    const float kx = load_in(L.k, L.in, (size_t)r * L.ld_k + tid);
    const float vx = load_in(L.v, L.in, (size_t)r * L.ld_v + tid);
    if (L.kv_fmt == KvFmt::bf16) {
        uint16_t* kv = reinterpret_cast<uint16_t*>(L.kv + slot * kKvRow16);
        kv[tid] = bf16_bits(kx);
        kv[kDim + tid] = bf16_bits(vx);
    } else {
        // Blocks of 128 values: K0 = warps 0-3, K1 = warps 4-7 (and V alike), power-of-two scale per block.
        const float ak = warp_max(fabsf(kx)), av = warp_max(fabsf(vx));
        if (lane == 0) amax_s[warp][0] = ak, amax_s[warp][1] = av;
        __syncthreads();
        const int b0 = warp & 4;
        const float mk = fmaxf(fmaxf(amax_s[b0][0], amax_s[b0 + 1][0]), fmaxf(amax_s[b0 + 2][0], amax_s[b0 + 3][0]));
        const float mv = fmaxf(fmaxf(amax_s[b0][1], amax_s[b0 + 1][1]), fmaxf(amax_s[b0 + 2][1], amax_s[b0 + 3][1]));
        const float sk = mk > 0.0f ? pow2_scale(mk) : 1.0f, sv = mv > 0.0f ? pow2_scale(mv) : 1.0f;
        uint8_t* kv = L.kv + slot * kKvRow8;
        kv[tid] = (uint8_t)e4m3_code(kx / sk);
        kv[kDim + tid] = (uint8_t)e4m3_code(vx / sv);
        if ((tid & 127) == 0) {
            float* sc = reinterpret_cast<float*>(kv + 2 * kDim);
            sc[tid >> 7] = sk;
            sc[2 + (tid >> 7)] = sv;
        }
    }

    if (warp == 4) {
        // Indexer key (spec 03 4.2): bf16(wk x) -> LayerNorm (FP32, eps 1e-6, weight and bias) -> bf16 -> e4m3 with
        // one power-of-two scale per token.
        float x[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) x[e] = load_in(L.ik, L.in, (size_t)r * L.ld_ik + 4 * lane + e);
        const float mu = warp_sum((x[0] + x[1]) + (x[2] + x[3])) * (1.0f / kIdxDim);
        float d[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) d[e] = x[e] - mu;
        const float var = warp_sum((d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3])) * (1.0f / kIdxDim);
        const float rstd = 1.0f / sqrtf(var + kIdxEps);
        float y[4];
        float am = 0.0f;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int i = 4 * lane + e;
            y[e] = bf16_round(d[e] * rstd * bf16_val(L.k_norm_w[i]) + bf16_val(L.k_norm_b[i]));
            am = fmaxf(am, fabsf(y[e]));
        }
        am = warp_max(am);
        const float s = pow2_scale(fmaxf(am, 1e-10f));
        uint32_t w = 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) w |= e4m3_code(y[e] / s) << (8 * e);
        *reinterpret_cast<uint32_t*>(L.ikc + slot * kIdxRow + 4 * lane) = w;
        if (lane == 0) L.iks[slot] = s;
    } else if (warp < kIdxHeads && row.pos >= kTopK && L.iq) {
        // Indexer query head `warp` (spec 03 4.3, FP8 form of 4.4): bf16(wq_b xq) -> e4m3 with a power-of-two scale
        // per (token, head); the scale goes into the head weight, exact since ReLU commutes with a positive scale.
        float x[4];
        float am = 0.0f;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            x[e] = load_in(L.iq, L.in, (size_t)r * L.ld_iq + warp * kIdxDim + 4 * lane + e);
            am = fmaxf(am, fabsf(x[e]));
        }
        am = warp_max(am);
        const float s = pow2_scale(fmaxf(am, 1e-10f));
        uint32_t w = 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) w |= e4m3_code(x[e] / s) << (8 * e);
        *reinterpret_cast<uint32_t*>(L.sc.iq + (size_t)r * kIq + warp * kIdxDim + 4 * lane) = w;
        if (lane == 0) {
            const float wi = load_in(L.iw, L.in, (size_t)r * L.ld_iw + warp);
            L.sc.iw[(size_t)r * kIdxHeads + warp] = wi * kIdxWScale * s;
        }
    }
}

// ---------------------------------------------------------------- scores

// Prompt selection without stored scores (prompt rows with pos >= 2048). Pass 1 keeps per row, for every block of B
// consecutive keys (B = 1 .. 32 by the row's length: 4,096 to 8,191 blocks up to 256K keys), the largest order key in
// it (the "block maximum"). Threshold (L, Lp): L = the 2048th largest block maximum, Lp = the last position of the
// need-th lowest block whose maximum is L (need = 2048 - the blocks above L). 2048 blocks have a key of their own with
// order key > L, or = L at a position <= Lp, so every key of the top 2048 is one of those (order key, then the lower
// position). Pass 2 recomputes the scores (the same bits) and lists those keys with their positions; a row of at most
// kCandCap keys lists every key in place (kYDense, no pass 1). If more than kCandCap keys pass, the pass's 12-bit
// histogram of the listed keys narrows the 64-bit key (order key, ~position: a total order, ties to the lower
// position) to the bin of the 2048th; the next pass writes the keys above that bin straight to the selection and lists
// the bin's keys; and so on until a list fits (12 bits a pass, the constant top bits of ~position skipped: at most
// kRounds passes for 2^24 positions). Keys tied with L (a score shared by many keys: exactly 0 when no head of a key
// fires and the row's weights are negative) are counted in pass 2 by position, in the histogram bins below L's (no
// listed key has a smaller order key): a cut among them takes one further pass, not three more over equal score bits.
constexpr int kRounds = 6;
constexpr uint32_t kYDone = 1, kYAll = 2, kYDense = 4, kYHist = 8;
struct YState {
    uint64_t P, Phi;   // candidates: keys whose top pb bits are P; keys with P < prefix <= Phi are selected outright
                       // (P <= prefix with kYAll: every candidate is needed)
    uint32_t L;        // keys below (L, Lp) (order key, then the higher position) are not in the top 2048
    int32_t Lp;
    int32_t pb;
    uint32_t need;     // keys still to pick among the candidates
    uint32_t dcnt;     // positions selected outright so far, at sel[0 .. dcnt)
    uint32_t flags;    // kYDone, kYAll, kYDense (candidate i is position i, order keys only), kYHist (count a histogram)
    uint32_t pad[6];
};
static_assert(sizeof(YState) == 64);
// Block size (log2) for rows of at least n keys: n / B in [4096, 8192), at most B = 32. One size per score tile (32
// rows), from its shortest row that takes pass 1 (the rows of a tile are at most 31 positions apart).
__host__ __device__ constexpr int ylb_of(int n) {
    int lb = 0;
    while (lb < 5 && n >= (8192 << lb)) ++lb;
    return lb;
}
__host__ __device__ constexpr bool takes_pass1(int pos) { return pos >= kTopK && pos + 1 > kCandCap; }
// Bits of the next refinement: 12, not across the border between order key and position.
__device__ __forceinline__ int ywidth(int pb) { return min(12, (pb < 32 ? 32 : 64) - pb); }
__device__ __forceinline__ uint64_t pre_of(uint64_t key, int pb) { return pb == 0 ? 0ull : key >> (64 - pb); }
// Pass 2's digit for keys tied with L: the top bits of the position (width tie_width(L, n) <= 11: the bins below
// L >> 20 are free; 0: no tie digit), bin = 2^w - 1 - (pos >> (bits(n - 1) - w)), i.e. the bits of ~position that
// follow its constant top bits.
__device__ __forceinline__ int tie_width(uint32_t L, int n) {
    const uint32_t lo = L >> 20;
    const int wt = lo ? 31 - __clz((int)lo) : 0;   // 2^wt <= lo
    return min(wt, 32 - __clz(n - 1));
}

constexpr int kModeDecode = 0;   // one row per CTA: f32 scores and their histogram (decode)
constexpr int kModeMax = 1;      // prompt pass 1: block maxima
constexpr int kModeFilter = 2;   // prompt pass 2 and later: keys >= L64 listed, above the prefix selected

struct ScoreArgs {
    const Row* rows;
    int nrows;
    const uint8_t* ikc;
    const float* iks;
    const uint8_t* iq;
    const float* iw;
    float* scores;
    int ld;
    uint32_t* hist;
    // The CTA (x, y) takes the key blocks (8 / G streams x 32 keys) y * bmul + (i % nb) * bstep + (i / nb) * istep,
    // i = 0, 1, .. while they start before its rows' end. Decode interleaves the blocks over a grid of about one CTA
    // per SM; prompt takes groups of 8 in a row, the groups strided over a grid whose size does not grow with ctx_cap
    // (CTAs past their rows' end exit at once).
    int bmul, bstep, nb, istep;
    uint32_t* bmax;   // prompt
    int ld_bmax;
    YState* ys;
    uint32_t* cand;
    uint32_t* ccount;
    int32_t* sel;
};

// mbarrier and bulk copy (TMA, 1D) helpers for the score kernel's key streams.
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* bar) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_init_fence() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
    uint32_t ok = 0;
    while (!ok)
        asm volatile(
            "{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}"
            : "=r"(ok)
            : "r"(smem_u32(bar)), "r"(parity)
            : "memory");
}
// One thread: bytes (multiple of 16, both addresses 16-byte aligned) from global to shared, completion on bar.
// The destination is this CTA's shared memory (.shared::cta, PTX 8.6), as master's kern/hc found (issue #4): with
// .shared::cluster ptxas adds a branch per copy to a driver routine for a remote CTA (__cuda_syscall_cp_async_bulk_
// unicast) whose stack makes the driver raise every thread's stack limit the first time a score kernel runs (a context
// past 2,048 tokens).
__device__ __forceinline__ void bulk_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                     smem_u32(dst)),
                 "l"(src), "r"(bytes), "r"(smem_u32(bar))
                 : "memory");
}

constexpr int kScoreWarps = 8;
constexpr int kRoundKeys = 32;   // keys per stream round: four 8-key mma tiles
constexpr int kPromptG = 2;      // prompt score CTAs: two groups of 16 rows
constexpr int kStageCand = 128;  // filter: candidates per row staged in shared memory before one global append

template <int G, int MODE>
struct ScoreSmem {
    static constexpr int NS = kScoreWarps / G;   // key streams (G warps each, one per row group)
    static constexpr int NR = 16 * G;            // row slots
    static constexpr int NST = 2;                // stages per stream (4 measured no faster)
    uint8_t kb[NS][NST][kRoundKeys * kIdxRow];   // per stream NST stages of 32 indexer keys (4 KB each)
    uint64_t bar[NS][NST];
    int spos[NR], sbase[NR];
    uint32_t hs[MODE == kModeDecode ? kHistBins : 1];
    uint64_t yP[NR], yPhi[NR];   // filter: the rows' selection state
    uint32_t yL[NR], yfl[NR];
    int yLp[NR], ypb[NR], ytw[NR], ytsh[NR];   // ytw, ytsh: pass 2's tie digit (width, position shift)
    uint32_t scnt[NR];           // filter: staged candidates per row
    uint2 sbuf[MODE == kModeFilter ? NR : 1][MODE == kModeFilter ? kStageCand : 1];
};

// I(t, s) = s_k * sum_h w'[h] relu(qc_h . kc(s)), heads summed in order (w'[0] relu_0 first, then fma per head), for
// the keys s of the CTA's blocks (ScoreArgs) and its rows, on FP8 tensor cores (mma m16n8k32 e4m3, the 128 dims in 4
// k-steps in a fixed order). Dim map: a lane (g = lane / 4, t = lane % 4) reads bytes 32 t .. 32 t + 31 of a key or
// query (one 32-byte load serves all four k-steps); words 2 s, 2 s + 1 of it are its registers for k-step s, i.e. mma
// column 4 t + i of k-step s is dim 32 t + 8 s + i and column 16 + 4 t + i is dim 32 t + 8 s + 4 + i.
// G = 2 (prompt, 32 rows of one sequence): the queries are the stationary A operand (16 rows x 32 dims of one head, in
// registers for the whole kernel), 8 keys are B, C = 16 rows x 8 keys per head; a lane ends with the scores of rows g,
// g + 8 for keys 2 t, 2 t + 1 of each tile, consumed in registers (MODE: block maxima, or the filter of the row's
// selection state). Four key streams, each read by the warps of both row groups.
// G = 1 (decode, one row per CTA): 16 keys are A, the row's 4 heads B (columns 4..7 empty), the top-12-bit histogram of
// the scores fused; eight key streams of one warp. The same products in the same k order and the same epilogue
// operations, so a score has the same bits in both (an mma entry does not depend on which operand holds which vector;
// the tests check that). Keys arrive by bulk copy (TMA): each stream's rounds pass through two 4 KB stages with an
// mbarrier each; a stage is refilled after every warp of its stream has used it.
template <int G, int MODE>
__global__ void __launch_bounds__(kScoreWarps * 32, 1) score_kernel(const ScoreArgs a) {
    using Sm = ScoreSmem<G, MODE>;
    constexpr int NS = Sm::NS, NR = Sm::NR, BK = NS * kRoundKeys;   // streams, row slots, keys per block
    extern __shared__ __align__(128) uint8_t smraw[];
    Sm& S = *reinterpret_cast<Sm*>(smraw);
    pdl_trigger();
    pdl_wait();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int grp = warp % G, st = warp / G;
    const int nlive = G == 1 ? 1 : NR;
    const int r0 = blockIdx.x * nlive;
    if (tid < NR) {
        int p = -1, b = 0;
        const int rr = r0 + tid;
        if (tid < nlive && rr < a.nrows) {
            const Row w = a.rows[rr];
            bool live = w.pos >= kTopK;
            if constexpr (MODE == kModeMax) {
                live = takes_pass1(w.pos);   // shorter rows list every key (kYDense)
            } else if constexpr (MODE == kModeFilter) {
                if (live) {
                    const YState& y = a.ys[rr];
                    live = !(y.flags & kYDone);
                    S.yP[tid] = y.P, S.yPhi[tid] = y.Phi, S.yL[tid] = y.L, S.yLp[tid] = y.Lp, S.yfl[tid] = y.flags,
                    S.ypb[tid] = y.pb;
                    const int tw = y.pb == 0 ? tie_width(y.L, w.pos + 1) : 0;
                    S.ytw[tid] = tw, S.ytsh[tid] = 32 - __clz(w.pos) - tw;
                }
            }
            if (live) p = w.pos, b = w.base;
        }
        S.spos[tid] = p, S.sbase[tid] = b;
        S.scnt[tid] = 0;
    }
    __syncthreads();
    int maxp = -1, base = 0, minp = 0x7FFFFFFF;
#pragma unroll
    for (int i = 0; i < NR; ++i) {
        if (S.spos[i] > maxp) maxp = S.spos[i], base = S.sbase[i];
        if (S.spos[i] >= 0) minp = min(minp, S.spos[i]);
    }
    const int lb = MODE == kModeMax && maxp >= 0 ? ylb_of(minp + 1) : 0;   // max: the tile's block size (log2)
    const int kend = maxp + 1;
    const int blk0 = blockIdx.y * a.bmul;
    if (blk0 * BK >= kend) return;

    // First key of the stream's round i, or -1 past the end.
    auto first = [&](int i) -> int {
        const int kt = (blk0 + (i % a.nb) * a.bstep + (i / a.nb) * a.istep) * BK + st * kRoundKeys;
        return kt < kend ? kt : -1;
    };
    uint64_t* bar = S.bar[st];
    const bool producer = grp == 0 && lane == 0;
    constexpr int NST = Sm::NST;
    if (producer) {
#pragma unroll
        for (int i = 0; i < NST; ++i) mbar_init(&bar[i]);
        mbar_init_fence();
    }
    __syncwarp();
    // Start the stream's first NST rounds before the setup below (the copies only need the row table).
    auto issue = [&](int kt, int sg) {
        if (producer)
            bulk_load(S.kb[st][sg], a.ikc + ((size_t)base + (size_t)kt) * kIdxRow,
                      (uint32_t)min(kRoundKeys, kend - kt) * (uint32_t)kIdxRow, &bar[sg]);
    };
    // Key scales of the lane's keys: decode keys 16 m + g + 8 e (m < 2), prompt keys 8 tl + 2 t + e.
    auto scales = [&](int kt, float (&sk)[4][2]) {
#pragma unroll
        for (int tl = 0; tl < (MODE == kModeDecode ? 2 : 4); ++tl)
#pragma unroll
            for (int e = 0; e < 2; ++e)
                sk[tl][e] = ldg_nc4(a.iks + (size_t)base +
                                    (size_t)min(kt + (MODE == kModeDecode ? 16 * tl + g + 8 * e : 8 * tl + 2 * t + e),
                                                kend - 1));
    };
    float skc[4][2], skn[4][2];   // key scales of the current and the next round (loaded one round ahead)
    int ktc = first(0);
#pragma unroll
    for (int i = 0; i < NST; ++i) {
        const int kt = i ? first(i) : ktc;
        if (kt >= 0) issue(kt, i);
    }
    if (ktc >= 0) scales(ktc, skc);

    // The lane's rows (slots s0, s1 = rows g, g + 8 of its group): query quads per head and k-step, head weights.
    const int s0 = grp * 16 + g, s1 = s0 + 8;
    const int p0 = S.spos[s0], p1 = S.spos[s1];
    uint32_t qa[kIdxHeads][4][4];
    float wv[2][kIdxHeads];
    // Decode: the B operand, column g = query head g (g < 4; zero columns 4..7), words 2 s, 2 s + 1 of bytes 32 t ..
    // 32 t + 31 for k-step s; the lane's heads 2 (t & 1), + 1 for the head sum.
    uint4 bq[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
    float dw0 = 0.0f, dw1 = 0.0f;
    if constexpr (MODE == kModeDecode) {
        if (S.spos[0] >= 0) {
            if (g < kIdxHeads) {
                const uint4* qp = reinterpret_cast<const uint4*>(a.iq + (size_t)r0 * kIq + g * kIdxDim + 32 * t);
                bq[0] = qp[0], bq[1] = qp[1];
            }
            dw0 = a.iw[(size_t)r0 * kIdxHeads + 2 * (t & 1)], dw1 = a.iw[(size_t)r0 * kIdxHeads + 2 * (t & 1) + 1];
        }
    } else {
        uint4 q[2][kIdxHeads][2];
#pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            const int sl = ri ? s1 : s0;
            const bool live = (ri ? p1 : p0) >= 0;
#pragma unroll
            for (int h = 0; h < kIdxHeads; ++h) {
#pragma unroll
                for (int c = 0; c < 2; ++c)
                    q[ri][h][c] = live ? *reinterpret_cast<const uint4*>(a.iq + (size_t)(r0 + sl) * kIq + h * kIdxDim +
                                                                         32 * t + 16 * c)
                                       : make_uint4(0, 0, 0, 0);
                wv[ri][h] = live ? a.iw[(size_t)(r0 + sl) * kIdxHeads + h] : 0.0f;
            }
        }
#pragma unroll
        for (int h = 0; h < kIdxHeads; ++h)
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint4 u = q[0][h][s >> 1], v = q[1][h][s >> 1];
                qa[h][s][0] = (s & 1) ? u.z : u.x;
                qa[h][s][1] = (s & 1) ? v.z : v.x;
                qa[h][s][2] = (s & 1) ? u.w : u.y;
                qa[h][s][3] = (s & 1) ? v.w : v.y;
            }
    }
    // Filter: dense rows (dn) list every key; the others test score >= yf (+inf: nothing to test), then the rest of
    // the threshold (order key, position) and the selection state in `hit`.
    uint32_t yL0 = 0, yL1 = 0;
    int yLp0 = 0, yLp1 = 0;
    bool dn0 = false, dn1 = false;
    float yf0 = __int_as_float(0x7F800000), yf1 = yf0;
    if constexpr (MODE == kModeFilter) {
        yL0 = S.yL[s0], yL1 = S.yL[s1], yLp0 = S.yLp[s0], yLp1 = S.yLp[s1];
        dn0 = p0 >= 0 && (S.yfl[s0] & kYDense), dn1 = p1 >= 0 && (S.yfl[s1] & kYDense);
        if (p0 >= 0 && !dn0) yf0 = key_float(yL0);
        if (p1 >= 0 && !dn1) yf1 = key_float(yL1);
    }
    if constexpr (MODE == kModeDecode)
        for (int i = tid; i < kHistBins; i += 256) S.hs[i] = 0;
    __syncthreads();

    // Filter: key k of row slot sl (not dense) at or above the threshold: selected outright, or a candidate (staged in
    // shared memory, appended to the row's global list at the end; a full stage appends directly) with its histogram
    // bin.
    auto hit = [&](int sl, int k, uint32_t k32) {
        const int r = r0 + sl;
        const uint32_t fl = S.yfl[sl];
        const int pb = S.ypb[sl];
        const uint64_t key = cand_key(k32, k);
        uint32_t bin = k32 >> 20;
        if (pb > 0) {
            const uint64_t pre = key >> (64 - pb), P = S.yP[sl];
            if (pre > P || (pre == P && (fl & kYAll))) {
                if (pre <= S.yPhi[sl]) {
                    const uint32_t d = atomicAdd(&a.ys[r].dcnt, 1u);
                    if (d < (uint32_t)kTopK) a.sel[(size_t)r * kTopK + d] = k;
                }
                return;
            }
            if (pre != P) return;
            const int wn = ywidth(pb);
            bin = (uint32_t)(key >> (64 - pb - wn)) & ((1u << wn) - 1u);
        } else if (k32 == S.yL[sl] && S.ytw[sl] > 0) {
            bin = ((1u << S.ytw[sl]) - 1u) - ((uint32_t)k >> S.ytsh[sl]);   // tied with L: its position digit
        }
        const uint32_t i = atomicAdd(&S.scnt[sl], 1u);
        if (i < (uint32_t)kStageCand) {
            S.sbuf[sl][i] = make_uint2(k32, (uint32_t)k);
        } else {
            const uint32_t j = atomicAdd(a.ccount + r, 1u);
            if (j < (uint32_t)kCandCap) reinterpret_cast<uint2*>(a.cand)[(size_t)r * kCandCap + j] = make_uint2(k32, (uint32_t)k);
        }
        if (fl & kYHist) atomicAdd(a.hist + (size_t)r * kHistBins + bin, 1u);
    };

    // Decode, one row: keys as A (16 keys x 32 dims, rows g, g + 8 from the lane's 32-byte pieces), the query heads
    // as B. c[0], c[1] = key g, heads 2 t, 2 t + 1; c[2], c[3] = key g + 8. Lane t = 0 sums heads 0, 1 and lane t = 1
    // adds heads 2, 3 in the same operations as the prompt epilogue (w0 x0, then fma per head, then the key scale), so
    // with the products and their k order unchanged (an mma entry is the same whichever operand holds which vector;
    // checked by the tests) a score has the prompt kernel's bits.
    const int pd = S.spos[0];   // decode: the row's position (row slot 0)
    auto compute_dec = [&](int kt, const uint8_t* kb, const float (&sk)[4][2]) {
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            uint4 ka[2][2];
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const uint8_t* kr = kb + (16 * m + g + 8 * hf) * kIdxRow + 32 * t;
                ka[hf][0] = *reinterpret_cast<const uint4*>(kr);
                ka[hf][1] = *reinterpret_cast<const uint4*>(kr + 16);
            }
            float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            mma_e4m3(c, ka[0][0].x, ka[1][0].x, ka[0][0].y, ka[1][0].y, bq[0].x, bq[0].y);
            mma_e4m3(c, ka[0][0].z, ka[1][0].z, ka[0][0].w, ka[1][0].w, bq[0].z, bq[0].w);
            mma_e4m3(c, ka[0][1].x, ka[1][1].x, ka[0][1].y, ka[1][1].y, bq[1].x, bq[1].y);
            mma_e4m3(c, ka[0][1].z, ka[1][1].z, ka[0][1].w, ka[1][1].w, bq[1].z, bq[1].w);
            const float x0 = fmaxf(c[0], 0.0f), x1 = fmaxf(c[1], 0.0f), x2 = fmaxf(c[2], 0.0f), x3 = fmaxf(c[3], 0.0f);
            const float pa = fmaf(dw1, x1, dw0 * x0), pb = fmaf(dw1, x3, dw0 * x2);
            const float qa0 = __shfl_xor_sync(kFull, pa, 1), qb0 = __shfl_xor_sync(kFull, pb, 1);
            if (t == 1) {
                const float sa = fmaf(dw1, x1, fmaf(dw0, x0, qa0)) * sk[m][0];
                const float sb = fmaf(dw1, x3, fmaf(dw0, x2, qb0)) * sk[m][1];
                float* out = a.scores + (size_t)r0 * a.ld;
                const int kA = kt + 16 * m + g, kB = kA + 8;
                if (kA <= pd) {
                    out[kA] = sa;
                    atomicAdd(&S.hs[order_key(sa) >> 20], 1u);
                }
                if (kB <= pd) {
                    out[kB] = sb;
                    atomicAdd(&S.hs[order_key(sb) >> 20], 1u);
                }
            }
        }
    };
    // Prompt: the round's 16 scores of the lane first, without branches (so tile tl + 1's mma overlap tile tl's head
    // sums), then the mode's epilogue once per round. sc[tl][e]: row slot e < 2 ? s0 : s1, key kt + 8 tl + 2 t + (e & 1).
    auto compute_pr = [&](int kt, const uint8_t* kb, const float (&sk)[4][2]) {
        float sc[4][4];
#pragma unroll
        for (int tl = 0; tl < 4; ++tl) {
            const uint8_t* kr = kb + (8 * tl + g) * kIdxRow + 32 * t;
            const uint4 k0 = *reinterpret_cast<const uint4*>(kr), k1 = *reinterpret_cast<const uint4*>(kr + 16);
            float acc[4];
#pragma unroll
            for (int h = 0; h < kIdxHeads; ++h) {
                float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mma_e4m3(c, qa[h][0][0], qa[h][0][1], qa[h][0][2], qa[h][0][3], k0.x, k0.y);
                mma_e4m3(c, qa[h][1][0], qa[h][1][1], qa[h][1][2], qa[h][1][3], k0.z, k0.w);
                mma_e4m3(c, qa[h][2][0], qa[h][2][1], qa[h][2][2], qa[h][2][3], k1.x, k1.y);
                mma_e4m3(c, qa[h][3][0], qa[h][3][1], qa[h][3][2], qa[h][3][3], k1.z, k1.w);
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float x = fmaxf(c[e], 0.0f), w = wv[e >> 1][h];
                    acc[e] = h == 0 ? w * x : fmaf(w, x, acc[e]);
                }
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) sc[tl][e] = acc[e] * sk[tl][e & 1];
        }
        if constexpr (MODE == kModeFilter) {
            // Dense rows: candidate k at index k, the lane's two keys of a tile as one 8-byte store (keys past the
            // row's end land in the row's spare room, never read).
            if (dn0 | dn1) {
#pragma unroll
                for (int tl = 0; tl < 4; ++tl)
#pragma unroll
                    for (int ri = 0; ri < 2; ++ri)
                        if (ri ? dn1 : dn0)
                            *reinterpret_cast<uint2*>(a.cand + (size_t)(r0 + (ri ? s1 : s0)) * (2 * kCandCap) + kt +
                                                      8 * tl + 2 * t) =
                                make_uint2(order_key(sc[tl][2 * ri]), order_key(sc[tl][2 * ri + 1]));
            }
            uint32_t hm = 0;
#pragma unroll
            for (int tl = 0; tl < 4; ++tl)
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    if (sc[tl][e] >= (e < 2 ? yf0 : yf1)) hm |= 1u << (4 * tl + e);
            // About 2 % of the keys pass (at 128K): one hit per lane and iteration, the warp's hits side by side.
            while (hm) {
                const int idx = __ffs(hm) - 1, tl = idx >> 2, e = idx & 3;
                hm &= hm - 1;
                float x = sc[0][0];   // sc[tl][e] by selects (an indexed register array would go to local memory)
#pragma unroll
                for (int j = 1; j < 16; ++j) x = idx == j ? sc[j >> 2][j & 3] : x;
                const uint32_t k32 = order_key(x);
                const int k = kt + 8 * tl + 2 * t + (e & 1);
                if (k <= (e < 2 ? p0 : p1) && (k32 > (e < 2 ? yL0 : yL1) || k <= (e < 2 ? yLp0 : yLp1)))
                    hit(e < 2 ? s0 : s1, k, k32);
            }
        } else if constexpr (MODE == kModeMax) {
            // Block maxima of the lane's two rows (lb is the same for the whole CTA): the largest order key of each
            // block. B = 1: every key. Larger blocks: the lane's float maximum of each tile (its keys 2 t, 2 t + 1;
            // keys past the row's end -inf), for B >= 16 over the round's tiles too, then the maximum over the lanes t
            // (same rows) of the order keys (order_key is monotonic, -0 = +0).
            const float ninf = __int_as_float((int)0xFF800000);
#pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const int p = ri ? p1 : p0;
                uint32_t* bm = a.bmax + (size_t)(r0 + (ri ? s1 : s0)) * a.ld_bmax;
                if (lb == 0) {
#pragma unroll
                    for (int tl = 0; tl < 4; ++tl) {
                        const int kb0 = kt + 8 * tl + 2 * t;
                        if (kb0 <= p) bm[kb0] = order_key(sc[tl][2 * ri]);
                        if (kb0 + 1 <= p) bm[kb0 + 1] = order_key(sc[tl][2 * ri + 1]);
                    }
                    continue;
                }
                float mv[4];
#pragma unroll
                for (int tl = 0; tl < 4; ++tl) {
                    const int kb0 = kt + 8 * tl + 2 * t;
                    mv[tl] = fmaxf(kb0 <= p ? sc[tl][2 * ri] : ninf, kb0 + 1 <= p ? sc[tl][2 * ri + 1] : ninf);
                }
                if (lb >= 4) {
                    float fx = fmaxf(mv[0], mv[1]);
                    const float fy = fmaxf(mv[2], mv[3]);
                    if (lb == 5) fx = fmaxf(fx, fy);
                    uint32_t x = order_key(fx);
                    x = max(x, __shfl_xor_sync(kFull, x, 1));
                    x = max(x, __shfl_xor_sync(kFull, x, 2));
                    if (lb == 4) {
                        uint32_t y = order_key(fy);
                        y = max(y, __shfl_xor_sync(kFull, y, 1));
                        y = max(y, __shfl_xor_sync(kFull, y, 2));
                        if (t == 0) {
                            if (kt <= p) bm[kt >> 4] = x;
                            if (kt + 16 <= p) bm[(kt >> 4) + 1] = y;
                        }
                    } else if (t == 0 && kt <= p) {
                        bm[kt >> 5] = x;
                    }
                } else {
#pragma unroll
                    for (int tl = 0; tl < 4; ++tl) {
                        const int kb0 = kt + 8 * tl + 2 * t;
                        const uint32_t m2 = order_key(mv[tl]);
                        if (lb == 1) {
                            if (kb0 <= p) bm[kb0 >> 1] = m2;
                        } else {
                            const uint32_t m4 = max(m2, __shfl_xor_sync(kFull, m2, 1));
                            if (lb == 2) {
                                if (!(t & 1) && kb0 <= p) bm[kb0 >> 2] = m4;
                            } else {
                                const uint32_t m8 = max(m4, __shfl_xor_sync(kFull, m4, 2));
                                if (t == 0 && kb0 <= p) bm[kb0 >> 3] = m8;
                            }
                        }
                    }
                }
            }
        }
    };
    auto compute = [&](int kt, const uint8_t* kb, const float (&sk)[4][2]) {
        if constexpr (MODE == kModeDecode) compute_dec(kt, kb, sk);
        else compute_pr(kt, kb, sk);
    };
    // A stage is refilled after every warp of its stream has consumed it (G = 1: __syncwarp orders the lanes' reads
    // before lane 0's copy; G = 2: a named barrier per stream).
    auto release = [&] {
        if constexpr (G == 1) __syncwarp();
        else asm volatile("bar.sync %0, %1;" ::"r"(1 + st), "r"(32 * G) : "memory");
    };
    // Round i uses stage i % NST; a stage's k-th use waits for parity k & 1. Its refill (round i + NST) is issued
    // after the round; the next round's key scales are loaded before it.
    for (int i = 0; ktc >= 0; ++i) {
        const int sg = i % NST;
        const int ktn = first(i + 1);
        if (ktn >= 0) scales(ktn, skn);
        mbar_wait(&bar[sg], (uint32_t)(i / NST) & 1u);
        compute(ktc, S.kb[st][sg], skc);
        release();
        const int ktr = first(i + NST);
        if (ktr >= 0) issue(ktr, sg);
        ktc = ktn;
#pragma unroll
        for (int tl = 0; tl < 4; ++tl) skc[tl][0] = skn[tl][0], skc[tl][1] = skn[tl][1];
    }
    if constexpr (MODE == kModeDecode) {
        __syncthreads();
        uint32_t* gh = a.hist + (size_t)r0 * kHistBins;
        for (int i = tid; i < kHistBins; i += 256)
            if (const uint32_t v = S.hs[i]) atomicAdd(gh + i, v);
    }
    if constexpr (MODE == kModeFilter) {   // the staged candidates: one global append per row
        __syncthreads();
        for (int sl = warp; sl < NR; sl += kScoreWarps) {
            const uint32_t c = min(S.scnt[sl], (uint32_t)kStageCand);
            if (c == 0) continue;
            uint32_t b0 = 0;
            if (lane == 0) b0 = atomicAdd(a.ccount + r0 + sl, c);
            b0 = __shfl_sync(kFull, b0, 0);
            uint2* cg = reinterpret_cast<uint2*>(a.cand) + (size_t)(r0 + sl) * kCandCap;
            for (uint32_t i = lane; i < c; i += 32)
                if (b0 + i < (uint32_t)kCandCap) cg[b0 + i] = S.sbuf[sl][i];
        }
    }
}

// ---------------------------------------------------------------- top-2048

constexpr int kSelThreads = 1024;
constexpr int kFiltThreads = 256;
constexpr int kFiltTile = 4096;   // positions per filter step: 256 threads x 4 float4

struct SelSmem {
    uint32_t hist[kHistBins];
    uint32_t h2[1024];
    int32_t list_a[kTopK];
    uint32_t ckey[kCandCap];
    int32_t cpos[kCandCap];   // right after ckey: the two serve the prompt cut as one bitmap of 2 kCandCap words
    uint32_t wsum[32];
    uint32_t res[4];
};
static_assert(offsetof(SelSmem, cpos) == offsetof(SelSmem, ckey) + sizeof(uint32_t) * kCandCap);

struct SelArgs {
    const Row* rows;
    const float* scores;
    int ld;
    uint32_t* hist;
    int32_t* sel;
    uint32_t* stats;
    uint32_t* bitmap;   // decode: filter + cut
    int ldb;
    uint32_t* cand;
    uint32_t* ccount;
    int tiles;          // filter: kFiltTile steps per CTA
};

// Exclusive scan of v over the NTH threads in thread order; total of all. Ends with a barrier (wsum free again).
template <int NTH = kSelThreads>
__device__ uint32_t block_scan(uint32_t v, uint32_t* wsum, uint32_t& total) {
    constexpr int NW = NTH / 32;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    uint32_t x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_up_sync(kFull, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) wsum[warp] = x;
    __syncthreads();
    if (warp == 0) {
        uint32_t w = lane < NW ? wsum[lane] : 0u;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t y = __shfl_up_sync(kFull, w, o);
            if (lane >= o) w += y;
        }
        if (lane < NW) wsum[lane] = w;
    }
    __syncthreads();
    total = wsum[NW - 1];
    const uint32_t before = (warp ? wsum[warp - 1] : 0u) + x - v;
    __syncthreads();
    return before;
}

// h[0 .. NTH PER): res[0] = the bin b with above(b) < need <= above(b) + h[b] (above = count in higher bins),
// res[1] = above(b), res[2] = h[b]. Needs sum(h) >= need >= 1. Thread 0 owns the highest bins.
template <int PER, int NTH = kSelThreads>
__device__ void find_bin(const uint32_t* h, uint32_t need, uint32_t* wsum, uint32_t* res) {
    const int top = NTH * PER - 1 - (int)threadIdx.x * PER;
    uint32_t loc = 0;
#pragma unroll
    for (int e = 0; e < PER; ++e) loc += h[top - e];
    uint32_t total;
    uint32_t above = block_scan<NTH>(loc, wsum, total);
    if (above < need && above + loc >= need) {
#pragma unroll
        for (int e = 0; e < PER; ++e) {
            const uint32_t c = h[top - e];
            if (above + c >= need) {
                res[0] = (uint32_t)(top - e), res[1] = above, res[2] = c;
                break;
            }
            above += c;
        }
    }
    __syncthreads();
}

// Order keys of scores i0 .. i0 + 3 that exist (bit e of the mask).
__device__ __forceinline__ uint32_t load_keys4(const float* sc, int i0, int n, uint32_t (&k)[4]) {
    if (i0 + 3 < n) {
        const float4 v = *reinterpret_cast<const float4*>(sc + i0);
        k[0] = order_key(v.x), k[1] = order_key(v.y), k[2] = order_key(v.z), k[3] = order_key(v.w);
        return 15u;
    }
    uint32_t m = 0;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        k[e] = 0;
        if (i0 + e < n) k[e] = order_key(sc[i0 + e]), m |= 1u << e;
    }
    return m;
}

// The top-2048 of a row with pos >= 2048: the positions of the 2048 largest scores among 0..pos, ascending; equal
// scores at the cut go to the lower positions. Steps 1-2 in the callers: histogram of the order keys' top 12 bits, the
// bin `prefix` holding the 2048th key (`need` of the 2048 are in it, `inbin` keys in all). 3. while that bin holds
// more than kCandCap keys, 10 more bits over all scores (at most twice: then the bin is one key value); 4. one ordered
// pass: keys above the bin are selected (list A, ascending), keys in the bin are candidates (shared memory, ascending)
// - or, if the bin is one value, the first `need` of them are selected directly; 5. the candidates' remaining bits in
// shared memory give the exact cut, an ordered compaction keeps the selected candidates; 6. merge of the two ascending
// lists. Positions come out in order because every pass compacts by a block scan in position order.
__device__ void select_rest(SelSmem& S, const SelArgs& a, int r, int n, uint32_t prefix, uint32_t need,
                            uint32_t inbin) {
    const int tid = threadIdx.x;
    const float* sc = a.scores + (size_t)r * a.ld;
    int32_t* out = a.sel + (size_t)r * kTopK;
    const uint32_t first_bin = inbin;
    int pbits = 12;
    bool refined = false;
    while (inbin > (uint32_t)kCandCap && pbits < 32) {
        refined = true;
        const int shift = 32 - pbits - 10;
        S.h2[tid] = 0;
        __syncthreads();
        for (int i0 = 4 * tid; i0 < n; i0 += 4 * kSelThreads) {
            uint32_t k[4];
            const uint32_t m = load_keys4(sc, i0, n, k);
#pragma unroll
            for (int e = 0; e < 4; ++e)
                if ((m >> e & 1) && (k[e] >> (32 - pbits)) == prefix) atomicAdd(&S.h2[(k[e] >> shift) & 1023u], 1u);
        }
        __syncthreads();
        find_bin<1>(S.h2, need, S.wsum, S.res);
        prefix = (prefix << 10) | S.res[0], need -= S.res[1], inbin = S.res[2];
        pbits += 10;
    }
    if (tid == 0 && a.stats) {
        atomicAdd(&a.stats[0], 1u);
        if (refined) atomicAdd(&a.stats[1], 1u);
        if (pbits == 32) atomicAdd(&a.stats[2], 1u);
        atomicMax(&a.stats[3], first_bin);
    }

    const bool exact = pbits == 32;
    const int pshift = 32 - pbits;
    uint32_t nd = 0, nc = 0;
    for (int t0 = 0; t0 < n; t0 += 4 * kSelThreads) {
        const int i0 = t0 + 4 * tid;
        uint32_t k[4];
        const uint32_t m = load_keys4(sc, i0, n, k);
        uint32_t dm = 0, cm = 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            if (!(m >> e & 1)) continue;
            const uint32_t kp = k[e] >> pshift;
            if (kp > prefix) dm |= 1u << e;
            else if (kp == prefix) cm |= 1u << e;
        }
        uint32_t tot;
        const uint32_t before = block_scan((uint32_t)__popc(dm) | ((uint32_t)__popc(cm) << 16), S.wsum, tot);
        uint32_t d = nd + (before & 0xFFFFu), c = nc + (before >> 16);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            if (dm >> e & 1) {
                if (exact) out[d + min(c, need)] = i0 + e;
                else S.list_a[d] = i0 + e;
                ++d;
            } else if (cm >> e & 1) {
                if (exact) {
                    if (c < need) out[d + c] = i0 + e;
                } else {
                    S.ckey[c] = k[e], S.cpos[c] = i0 + e;
                }
                ++c;
            }
        }
        nd += tot & 0xFFFFu, nc += tot >> 16;
    }
    if (exact) return;

    __syncthreads();
    // The cut among the candidates (all share the top pbits bits).
    uint32_t cut = prefix, left = need;
    for (int pb = pbits; pb < 32; pb += 10) {
        const int shift = 32 - pb - 10;
        S.h2[tid] = 0;
        __syncthreads();
        for (uint32_t i = tid; i < nc; i += kSelThreads) {
            const uint32_t k = S.ckey[i];
            if ((k >> (32 - pb)) == cut) atomicAdd(&S.h2[(k >> shift) & 1023u], 1u);
        }
        __syncthreads();
        find_bin<1>(S.h2, left, S.wsum, S.res);
        cut = (cut << 10) | S.res[0], left -= S.res[1];
    }
    // Keep candidates above the cut and the first `left` equal to it, in order, in place (an output index is never
    // above its input index, and a tile is read before it is written).
    uint32_t ng = 0, nt = 0;
    for (uint32_t c0 = 0; c0 < nc; c0 += kSelThreads) {
        const uint32_t i = c0 + tid;
        uint32_t k = 0;
        int p = 0;
        if (i < nc) k = S.ckey[i], p = S.cpos[i];
        const bool gt = i < nc && k > cut, tie = i < nc && k == cut;
        uint32_t tot;
        const uint32_t before = block_scan((uint32_t)gt | ((uint32_t)tie << 16), S.wsum, tot);
        const uint32_t gb = ng + (before & 0xFFFFu), tb = nt + (before >> 16);
        if (gt) S.cpos[gb + min(tb, left)] = p;
        else if (tie && tb < left) S.cpos[gb + tb] = p;
        ng += tot & 0xFFFFu, nt += tot >> 16;
        __syncthreads();
    }
    // Merge list A (kTopK - need, ascending) with the kept candidates (need, ascending).
    const uint32_t na = kTopK - need, nb = need;
    for (uint32_t i = tid; i < na; i += kSelThreads) {
        const int p = S.list_a[i];
        uint32_t lo = 0, hi = nb;
        while (lo < hi) {
            const uint32_t mid = (lo + hi) >> 1;
            if (S.cpos[mid] < p) lo = mid + 1;
            else hi = mid;
        }
        out[i + lo] = p;
    }
    for (uint32_t j = tid; j < nb; j += kSelThreads) {
        const int p = S.cpos[j];
        uint32_t lo = 0, hi = na;
        while (lo < hi) {
            const uint32_t mid = (lo + hi) >> 1;
            if (S.list_a[mid] < p) lo = mid + 1;
            else hi = mid;
        }
        out[j + lo] = p;
    }
}

// Decode, step 1 of 2, many CTAs per row: the bin of the 2048th key from the score kernel's histogram (every CTA the
// same), then per position: above the bin -> its bit in the row's bitmap (every word of 0..pos rewritten each launch),
// in the bin -> (order key, position) appended to the row's candidate list (any order; one atomic per CTA step).
__global__ void __launch_bounds__(kFiltThreads) filter_kernel(const SelArgs a) {
    __shared__ uint32_t h[kHistBins];
    __shared__ uint32_t wsum[32];
    __shared__ uint32_t res[4];
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x;
    const Row row = a.rows[r];
    if (row.pos < kTopK) return;
    const int n = row.pos + 1;
    const int p0 = blockIdx.y * a.tiles * kFiltTile;
    if (p0 >= n) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    {
        const uint4* gh = reinterpret_cast<const uint4*>(a.hist + (size_t)r * kHistBins);
#pragma unroll
        for (int e = 0; e < kHistBins / 4 / kFiltThreads; ++e)
            reinterpret_cast<uint4*>(h)[tid + kFiltThreads * e] = __ldcg(gh + tid + kFiltThreads * e);
    }
    __syncthreads();
    find_bin<kHistBins / kFiltThreads, kFiltThreads>(h, kTopK, wsum, res);
    const uint32_t bin = res[0];
    const float* sc = a.scores + (size_t)r * a.ld;
    uint32_t* bm = a.bitmap + (size_t)r * a.ldb;
    uint2* cand = reinterpret_cast<uint2*>(a.cand) + (size_t)r * kCandCap;
    const int p1 = min(p0 + a.tiles * kFiltTile, n);
    for (int t0 = p0; t0 < p1; t0 += kFiltTile) {
        // Thread: positions t0 + 1024 e + 4 tid .. +3; lanes 8 j .. 8 j + 7 of a warp make one 32-bit word.
        uint32_t k[4][4], m[4], cm[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) m[e] = load_keys4(sc, t0 + 1024 * e + 4 * tid, n, k[e]);
        uint32_t cnt = 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            uint32_t dm = 0;
            cm[e] = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t kp = k[e][j] >> 20;
                if (m[e] >> j & 1) {
                    if (kp > bin) dm |= 1u << j;
                    else if (kp == bin) cm[e] |= 1u << j;
                }
            }
            cnt += __popc(cm[e]);
            uint32_t w = dm << (4 * (lane & 7));
            w |= __shfl_xor_sync(kFull, w, 1);
            w |= __shfl_xor_sync(kFull, w, 2);
            w |= __shfl_xor_sync(kFull, w, 4);
            const int pw = t0 + 1024 * e + 128 * warp + 32 * (lane >> 3);
            if ((lane & 7) == 0 && pw < n) bm[pw >> 5] = w;
        }
        uint32_t tot;
        const uint32_t before = block_scan<kFiltThreads>(cnt, wsum, tot);
        if (tot) {
            if (tid == 0) res[3] = atomicAdd(a.ccount + r, tot);
            __syncthreads();
            uint32_t idx = res[3] + before;
#pragma unroll
            for (int e = 0; e < 4; ++e)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (cm[e] >> j & 1) {
                        if (idx < (uint32_t)kCandCap)
                            cand[idx] = make_uint2(k[e][j], (uint32_t)(t0 + 1024 * e + 4 * tid + j));
                        ++idx;
                    }
        }
    }
}

// Decode, step 2 of 2, one CTA per row: the histogram again (and zeroed for the next launch), the candidates into
// shared memory, their cut in the total order (score, lower position) by 10-bit radix passes until the bin holds
// exactly the keys still needed, the selected candidates' bits into the bitmap, the ascending list from the bitmap.
// More than kCandCap candidates (scores bunched on one bin): select_rest over all scores instead.
__global__ void __launch_bounds__(kSelThreads, 1) cut_kernel(const SelArgs a) {
    extern __shared__ __align__(16) uint8_t smraw[];
    SelSmem& S = *reinterpret_cast<SelSmem*>(smraw);
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x;
    const Row row = a.rows[r];
    if (row.pos < kTopK) return;
    const int n = row.pos + 1;
    const int tid = threadIdx.x;
    {
        uint32_t* gh = a.hist + (size_t)r * kHistBins;
        for (int i = tid; i < kHistBins; i += kSelThreads) S.hist[i] = __ldcg(gh + i), gh[i] = 0;
    }
    __syncthreads();
    find_bin<4>(S.hist, kTopK, S.wsum, S.res);
    const uint32_t prefix = S.res[0], need = kTopK - S.res[1], inbin = S.res[2];
    if (tid == 0) a.ccount[r] = 0;   // == inbin; read by nobody else
    if (inbin > (uint32_t)kCandCap) {
        select_rest(S, a, r, n, prefix, need, inbin);
        return;
    }
    const uint2* cg = reinterpret_cast<const uint2*>(a.cand) + (size_t)r * kCandCap;
    for (uint32_t i = tid; i < inbin; i += kSelThreads) {
        const uint2 v = __ldcg(cg + i);
        S.ckey[i] = v.x, S.cpos[i] = (int32_t)v.y;
    }
    __syncthreads();
    uint64_t cut = prefix;
    int pb = 12;
    uint32_t left = need, cnt = inbin;
    while (cnt > left) {   // keys are unique in this order, so it ends by pb = 64
        const int w = min(10, 64 - pb), shift = 64 - pb - w;
        S.h2[tid] = 0;
        __syncthreads();
        for (uint32_t i = tid; i < inbin; i += kSelThreads) {
            const uint64_t k = cand_key(S.ckey[i], S.cpos[i]);
            if ((k >> (64 - pb)) == cut) atomicAdd(&S.h2[(uint32_t)(k >> shift) & ((1u << w) - 1u)], 1u);
        }
        __syncthreads();
        find_bin<1>(S.h2, left, S.wsum, S.res);
        cut = (cut << w) | S.res[0], left -= S.res[1], cnt = S.res[2];
        pb += w;
    }
    if (tid == 0 && a.stats) {
        atomicAdd(&a.stats[0], 1u);
        if (pb > 32) atomicAdd(&a.stats[2], 1u);   // the cut fell between equal scores
        atomicMax(&a.stats[3], inbin);
    }
    uint32_t* bm = a.bitmap + (size_t)r * a.ldb;
    for (uint32_t i = tid; i < inbin; i += kSelThreads) {
        const int32_t p = S.cpos[i];
        if ((cand_key(S.ckey[i], p) >> (64 - pb)) >= cut) atomicOr(bm + (p >> 5), 1u << (p & 31));
    }
    __syncthreads();
    const int nw = (n + 31) >> 5, per = (nw + kSelThreads - 1) / kSelThreads;
    const int w0 = min(tid * per, nw), w1 = min(w0 + per, nw);
    uint32_t c = 0;
    for (int w = w0; w < w1; ++w) c += __popc(__ldcg(bm + w));
    uint32_t tot;
    uint32_t o = block_scan(c, S.wsum, tot);
    int32_t* out = a.sel + (size_t)r * kTopK;
    for (int w = w0; w < w1; ++w) {
        uint32_t b = __ldcg(bm + w);
        while (b) {
            out[o++] = 32 * w + __ffs(b) - 1;
            b &= b - 1;
        }
    }
}

// Prompt selection (see "scores"): arguments of the threshold and cut kernels.
struct PArgs {
    const Row* rows;
    int nrows;
    const uint32_t* bmax;
    int ld_bmax;
    YState* ys;
    uint32_t* cand;
    uint32_t* ccount;
    uint32_t* hist;
    int32_t* sel;
    uint32_t* stats;
    int round;
    int zero;   // lk zeroes each pass-1 row's histogram (a scratch that is not kept zero between launches: carve_prompt)
};

constexpr int kLkThreads = 512;

// Prompt, after pass 1, one CTA per row: the threshold (L, Lp): L = the 2048th largest block maximum (12 + 12 + 8 bits
// by histograms), then among the blocks whose maximum is L the need-th lowest block index (12 + 12 bits: fewer than
// 2^24 blocks) and Lp = its last position; and the row's selection state for pass 2.
__global__ void __launch_bounds__(kLkThreads) lk_kernel(const PArgs a) {
    __shared__ uint32_t h[kHistBins];
    __shared__ uint32_t wsum[32], res[4];
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x, tid = threadIdx.x;
    const Row row = a.rows[r];
    const int n = row.pos + 1;
    uint32_t L = 0, fl = row.pos < kTopK ? kYDone : kYDense;
    int32_t Lp = 0x7FFFFFFF;
    // The row's candidate counter (and on carve_prompt's scratch its histogram) start at zero here, so that scratch
    // need not be zero before a launch (memory other kernels use between launches).
    if (tid == 0) a.ccount[r] = 0;
    if (takes_pass1(row.pos)) {
        // the block size pass 1 used for this row's tile: from the tile's shortest row that took pass 1
        if (tid < 32) {
            const int rr = (r & ~31) + tid;
            int m = 0x7FFFFFFF;
            if (rr < a.nrows && takes_pass1(a.rows[rr].pos)) m = a.rows[rr].pos;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) m = min(m, __shfl_xor_sync(kFull, m, o));
            if (tid == 0) res[0] = (uint32_t)m;
        }
        __syncthreads();
        const int lb = ylb_of((int)res[0] + 1), ne = (n + (1 << lb) - 1) >> lb;
        __syncthreads();
        const uint32_t* bm = a.bmax + (size_t)r * a.ld_bmax;
        // bits 31..20, then 19..8 of the maxima in that bin, then 7..0
        for (int i = tid; i < kHistBins; i += kLkThreads) h[i] = 0;
        __syncthreads();
        for (int i = tid; i < ne; i += kLkThreads) atomicAdd(&h[bm[i] >> 20], 1u);
        __syncthreads();
        find_bin<kHistBins / kLkThreads, kLkThreads>(h, kTopK, wsum, res);
        const uint32_t b1 = res[0];
        uint32_t need = kTopK - res[1];
        for (int i = tid; i < kHistBins; i += kLkThreads) h[i] = 0;
        __syncthreads();
        for (int i = tid; i < ne; i += kLkThreads) {
            const uint32_t v = bm[i];
            if ((v >> 20) == b1) atomicAdd(&h[(v >> 8) & 4095u], 1u);
        }
        __syncthreads();
        find_bin<kHistBins / kLkThreads, kLkThreads>(h, need, wsum, res);
        const uint32_t hi24 = (b1 << 12) | res[0];
        need -= res[1];
        for (int i = tid; i < kHistBins; i += kLkThreads) h[i] = 0;
        __syncthreads();
        for (int i = tid; i < ne; i += kLkThreads) {
            const uint32_t v = bm[i];
            if ((v >> 8) == hi24) atomicAdd(&h[v & 255u], 1u);
        }
        __syncthreads();
        find_bin<kHistBins / kLkThreads, kLkThreads>(h, need, wsum, res);
        L = (hi24 << 8) | res[0];
        need -= res[1];
        // Among the blocks with maximum L: the need-th lowest index (bins reversed: find_bin counts from the highest).
        for (int i = tid; i < kHistBins; i += kLkThreads) h[i] = 0;
        __syncthreads();
        for (int i = tid; i < ne; i += kLkThreads)
            if (bm[i] == L) atomicAdd(&h[4095u - ((uint32_t)i >> 12)], 1u);
        __syncthreads();
        find_bin<kHistBins / kLkThreads, kLkThreads>(h, need, wsum, res);
        const uint32_t hb = 4095u - res[0];
        need -= res[1];
        for (int i = tid; i < kHistBins; i += kLkThreads) h[i] = 0;
        __syncthreads();
        for (int i = tid; i < ne; i += kLkThreads)
            if (bm[i] == L && ((uint32_t)i >> 12) == hb) atomicAdd(&h[4095u - ((uint32_t)i & 4095u)], 1u);
        __syncthreads();
        find_bin<kHistBins / kLkThreads, kLkThreads>(h, need, wsum, res);
        const int lbk = (int)((hb << 12) | (4095u - res[0]));
        Lp = min(n - 1, ((lbk + 1) << lb) - 1);
        fl = kYHist;
        if (a.zero)
            for (int i = tid; i < kHistBins / 4; i += kLkThreads)
                reinterpret_cast<uint4*>(a.hist + (size_t)r * kHistBins)[i] = make_uint4(0, 0, 0, 0);
    }
    if (tid == 0) {
        YState* y = a.ys + r;
        y->P = 0, y->Phi = 0, y->L = L, y->Lp = Lp, y->pb = 0, y->need = kTopK, y->dcnt = 0, y->flags = fl;
    }
}

// One row of a prompt cut. At most kCandCap candidates: the exact cut among them (12-bit radix passes on the 64-bit key
// in shared memory), then the 2048 positions ascending into sel (dense rows: an ordered compaction; others: the
// selected candidates join the positions selected outright, then a bitmap of the row's positions or a bitonic sort).
// More: the pass's histogram narrows the prefix for the next pass.
__device__ void ycut_row(SelSmem& S, const PArgs& a, int r) {
    const int tid = threadIdx.x;
    const int n = a.rows[r].pos + 1;
    YState* y = a.ys + r;
    const uint32_t fl = y->flags, need = y->need, dcnt = y->dcnt;
    const uint64_t P = y->P;
    const int pb = y->pb;
    const uint32_t cnt = (fl & kYDense) ? (uint32_t)n : __ldcg(a.ccount + r);
    uint32_t* gh = a.hist + (size_t)r * kHistBins;
    if (cnt > (uint32_t)kCandCap) {
        for (int i = tid; i < kHistBins; i += kSelThreads) S.hist[i] = __ldcg(gh + i), gh[i] = 0;
        __syncthreads();
        find_bin<4>(S.hist, need, S.wsum, S.res);
        if (tid == 0) {
            const uint32_t b = S.res[0], nn = need - S.res[1];
            const int tw = pb == 0 ? tie_width(y->L, n) : 0;
            bool all = S.res[2] == nn;
            uint64_t Pn, Hn;
            int pn;
            if (tw > 0 && b < (1u << tw)) {
                // The 2048th is among the keys tied with L (pass 2 counted them by position for this): prefix = L,
                // the constant top bits of ~position, its tie digit b; every key above it is selected outright.
                const int s = __clz(n - 1);
                pn = 32 + s + tw;
                Pn = ((uint64_t)y->L << (s + tw)) | (((1ull << s) - 1ull) << tw) | b;
                Hn = pn == 64 ? ~0ull : (1ull << pn) - 1ull;
            } else {
                const int w = ywidth(pb);
                Pn = (P << w) | b, Hn = (P << w) | ((1ull << w) - 1ull);
                pn = pb + w;
                if (pn == 32) {   // the top bits of ~position are ones for every position < n: skip them
                    const int s = __clz(n - 1);
                    Pn = (Pn << s) | ((1ull << s) - 1ull), Hn = (Hn << s) | ((1ull << s) - 1ull), pn += s;
                }
                if (tw > 0 && b == (y->L >> 20)) all = false;   // the keys tied with L share the bin, not its count
            }
            y->P = Pn, y->Phi = Hn, y->pb = pn, y->need = nn;
            y->flags = (fl & ~kYAll) | (all ? kYAll : 0u);
            a.ccount[r] = 0;
            if (a.stats && a.round == 0) atomicMax(&a.stats[3], cnt);
        }
        __syncthreads();
        return;
    }
    if (fl & kYDense) {
        const uint32_t* cg = a.cand + (size_t)r * (2 * kCandCap);
        for (uint32_t i = tid; i < cnt; i += kSelThreads) S.ckey[i] = __ldcg(cg + i), S.cpos[i] = (int32_t)i;
    } else {
        const uint2* cg = reinterpret_cast<const uint2*>(a.cand) + (size_t)r * kCandCap;
        for (uint32_t i = tid; i < cnt; i += kSelThreads) {
            const uint2 v = __ldcg(cg + i);
            S.ckey[i] = v.x, S.cpos[i] = (int32_t)v.y;
        }
    }
    int32_t* out = a.sel + (size_t)r * kTopK;
    for (uint32_t i = tid; i < dcnt; i += kSelThreads) S.list_a[i] = __ldcg(out + i);
    if (tid == 0) S.res[3] = dcnt;
    __syncthreads();
    uint64_t cut = P;
    int pc = pb;
    uint32_t left = need, c = cnt;
    while (c > left) {   // keys are unique in this order, so it ends by pc = 64
        const int w = min(12, 64 - pc), shift = 64 - pc - w;
        for (int i = tid; i < kHistBins; i += kSelThreads) S.hist[i] = 0;
        __syncthreads();
        for (uint32_t i = tid; i < cnt; i += kSelThreads) {
            const uint64_t k = cand_key(S.ckey[i], S.cpos[i]);
            if (pre_of(k, pc) == cut) atomicAdd(&S.hist[(uint32_t)(k >> shift) & ((1u << w) - 1u)], 1u);
        }
        __syncthreads();
        find_bin<4>(S.hist, left, S.wsum, S.res);
        cut = (cut << w) | S.res[0], left -= S.res[1], c = S.res[2];
        pc += w;
    }
    if (fl & kYDense) {
        // Candidate i is position i: one ordered compaction (each thread a run of consecutive candidates) writes the
        // selection ascending. Nothing was selected outright.
        constexpr int PER = (kCandCap + kSelThreads - 1) / kSelThreads;
        const uint32_t i0 = (uint32_t)tid * PER;
        uint32_t m = 0;
#pragma unroll
        for (int e = 0; e < PER; ++e)
            if (i0 + e < cnt && pre_of(cand_key(S.ckey[i0 + e], (int32_t)(i0 + e)), pc) >= cut) m |= 1u << e;
        uint32_t tot;
        uint32_t o = block_scan((uint32_t)__popc(m), S.wsum, tot);
        for (; m; m &= m - 1) {
            const uint32_t i = i0 + (uint32_t)(__ffs(m) - 1);
            if (o < (uint32_t)kTopK) out[o] = (int32_t)i;
            ++o;
        }
    } else {
        // The selected candidates join the positions selected outright (one shared atomic per warp), then the 2048
        // are put in order: as a bitmap of the row's positions in the candidate arrays and one ordered scan of its
        // words, or for rows past the bitmap's 2 kCandCap x 32 positions by a bitonic sort (the steps with partners
        // less than 64 apart stay inside a warp's 64 entries).
        for (uint32_t i0 = 0; i0 < cnt; i0 += kSelThreads) {
            const uint32_t i = i0 + tid;
            const bool take = i < cnt && pre_of(cand_key(S.ckey[i], S.cpos[i]), pc) >= cut;
            const uint32_t bal = __ballot_sync(kFull, take);
            uint32_t b = 0;
            if ((tid & 31) == 0 && bal) b = atomicAdd(&S.res[3], (uint32_t)__popc(bal));
            b = __shfl_sync(kFull, b, 0) + (uint32_t)__popc(bal & ((1u << (tid & 31)) - 1u));
            if (take && b < (uint32_t)kTopK) S.list_a[b] = S.cpos[i];
        }
        __syncthreads();
        if (n <= 2 * kCandCap * 32) {
            uint32_t* bw = S.ckey;
            const int nw = (n + 31) >> 5, wpt = (nw + kSelThreads - 1) / kSelThreads, w0 = tid * wpt;
            for (int i = tid; i < nw; i += kSelThreads) bw[i] = 0;
            __syncthreads();
            for (int i = tid; i < kTopK; i += kSelThreads) {
                const int32_t q = S.list_a[i];
                atomicOr(&bw[q >> 5], 1u << (q & 31));
            }
            __syncthreads();
            uint32_t pc2 = 0;
            for (int j = 0; j < wpt; ++j)
                if (w0 + j < nw) pc2 += (uint32_t)__popc(bw[w0 + j]);
            uint32_t tot;
            uint32_t o = block_scan(pc2, S.wsum, tot);
            for (int j = 0; j < wpt; ++j) {
                if (w0 + j >= nw) break;
                for (uint32_t wv = bw[w0 + j]; wv; wv &= wv - 1) {
                    if (o < (uint32_t)kTopK) out[o] = (int32_t)((w0 + j) * 32 + __ffs(wv) - 1);
                    ++o;
                }
            }
        } else {
            for (int k = 2; k <= kTopK; k <<= 1)
                for (int j = k >> 1; j > 0; j >>= 1) {
                    const int lo = ((tid & ~(j - 1)) << 1) | (tid & (j - 1)), hi = lo + j;
                    const int32_t x = S.list_a[lo], z = S.list_a[hi];
                    if ((x > z) == ((lo & k) == 0)) S.list_a[lo] = z, S.list_a[hi] = x;
                    // a barrier when this step or the next (j / 2, or j = k of the next k) reaches across warps
                    const int nj = j > 1 ? j >> 1 : k;
                    if (j >= 64 || nj >= 64 || (j == 1 && k == kTopK)) __syncthreads();
                    else __syncwarp();
                }
            for (int i = tid; i < kTopK; i += kSelThreads) out[i] = S.list_a[i];
        }
    }
    if (fl & kYHist)
        for (int i = tid; i < kHistBins / 4; i += kSelThreads) reinterpret_cast<uint4*>(gh)[i] = make_uint4(0, 0, 0, 0);
    if (tid == 0) {
        y->flags = fl | kYDone;
        if (!(fl & kYDense)) a.ccount[r] = 0;
        if (a.stats) {
            atomicAdd(&a.stats[0], 1u);
            atomicAdd(&a.stats[1], (uint32_t)a.round);   // further passes this row took
            if (pc > 32) atomicAdd(&a.stats[2], 1u);   // the cut fell between equal scores
            if (a.round == 0) atomicMax(&a.stats[3], cnt);
        }
    }
    __syncthreads();
}

// Prompt cut after each pass: the rows still open, spread over one CTA per SM (an empty round costs one read).
__global__ void __launch_bounds__(kSelThreads, 1) ycut_kernel(const PArgs a) {
    extern __shared__ __align__(16) uint8_t smraw[];
    SelSmem& S = *reinterpret_cast<SelSmem*>(smraw);
    pdl_trigger();
    pdl_wait();
    const int tid = threadIdx.x;
    for (int b0 = blockIdx.x; b0 < a.nrows; b0 += gridDim.x * kSelThreads) {
        const int r = b0 + tid * gridDim.x;
        const bool open = r < a.nrows && !(a.ys[r].flags & kYDone);
        uint32_t tot;
        const uint32_t o = block_scan((uint32_t)open, S.wsum, tot);
        if (open) S.h2[o] = (uint32_t)r;
        __syncthreads();
        for (uint32_t q = 0; q < tot; ++q) ycut_row(S, a, (int)S.h2[q]);
        __syncthreads();
    }
}

// ---------------------------------------------------------------- attention

constexpr int kChunk = 32;        // keys per pipeline step; a group is two chunks
constexpr int kAttThreads = 128;
constexpr int kPStride = 40;      // bf16 per P row (80 B: conflict-free ldmatrix)

// NST stages of K and V (32 keys x 512 B each, 16-byte piece c of key j at [j][c ^ (j & 7)]): 2 for the split form
// (decode: one group per CTA, both chunks' loads in flight at once), 1 for the per-row form (45 KB: two CTAs per SM
// hide each other's load waits; round 3's two stages, one CTA per SM, were about 30 % slower).
template <int NST>
struct AttSmem {
    uint4 K[NST][kChunk][32];
    uint4 V[NST][kChunk][32];
    float S[kHeads][kChunk];
    uint16_t Ph[kHeads][kPStride];
    uint16_t Pl[kHeads][kPStride];
    float alpha[kHeads];
    float mg[kHeads];
    float lg[kHeads];
    int32_t lst[kTopK];           // the CTA's part of the row's selection (a global read per chunk stalled every issue)
};

struct AttArgs {
    const Row* rows;
    const void* q;
    int ld_q;
    Fmt in;
    const uint8_t* kv;
    const int32_t* sel;
    float* part;
    float* out;
    int ld_out;
    uint16_t* out16;
    int ld_out16;
    int8_t* q8;
    int ld_q8;
    float* xs8;
    uint8_t* a4;
    int ld_a4;
    float* a4u;
};

// Merge of a group state (mg, lg) into the running state (M, L): the factors for the old and the new O. The same
// function in the split merge kernel and in the per-row kernel, so both give the same bits.
__device__ __forceinline__ void merge_state(float& M, float& L, float mg, float lg, float& fa, float& fb) {
    const float mn = fmaxf(M, mg);
    fa = expf(M - mn);
    fb = expf(mg - mn);
    L = fmaf(lg, fb, L * fa);
    M = mn;
}

__device__ __forceinline__ void store_out(const AttArgs& a, int r, int i, float v0, float v1) {
    if (a.out16) *reinterpret_cast<uint32_t*>(a.out16 + (size_t)r * a.ld_out16 + i) = pack_bf16(v0, v1);
    else if (a.out) *reinterpret_cast<float2*>(a.out + (size_t)r * a.ld_out + i) = make_float2(v0, v1);
}

// A row's outputs beside bf16(o), for the 64-dim step k of heads g and g + 8 (a warp's lanes 4 g .. 4 g + 3): w[head][j]
// holds the bf16 values of dims 64 k + 8 j + 2 t and + 1.
//
// The A4 rows (a4p.cuh: kern/prod's pass's bytes), u the row's unit. Lanes 4 g .. 4 g + 3 hold the pairs t of 16-value
// block b (j = 2 b + half), so a block's amax is a reduction over 4 lanes, and transpose4 turns the lanes' code bytes
// into words.
__device__ __forceinline__ void store_a4(const AttArgs& a, int r, int k, const uint32_t (&w)[2][8], float u) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    uint8_t* const qr = a.a4 + (size_t)r * a.ld_a4;
    // Both heads at once (independent work for 4 warps a CTA). A block's step is computed once, by lane t for
    // block t (a division and a reciprocal: the epilogue's dearest operations), and shared over the 4 lanes.
    float x[2][2][8];   // [head][half][2 b + e]: value 16 b + 8 half + 2 t + e of the head's step
#pragma unroll
    for (int hh = 0; hh < 2; ++hh)
#pragma unroll
        for (int b = 0; b < 4; ++b)
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const uint32_t v = w[hh][2 * b + hf];
                x[hh][hf][2 * b] = bf16_val((uint16_t)(v & 0xffffu)), x[hh][hf][2 * b + 1] = bf16_val((uint16_t)(v >> 16));
            }
    uint32_t c[2][2][2], kb[2][2];   // code words [head][term][half] (byte b: block b's pair t); block t's scale byte
#pragma unroll
    for (int tm = 0; tm < 2; ++tm)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            float lm[4];
#pragma unroll
            for (int b = 0; b < 4; ++b)
                lm[b] = fmaxf(fmaxf(fabsf(x[hh][0][2 * b]), fabsf(x[hh][0][2 * b + 1])),
                              fmaxf(fabsf(x[hh][1][2 * b]), fabsf(x[hh][1][2 * b + 1])));
            const float qt = kern::a4p::step(kern::a4p::max4_scatter(lm), u, kb[hh][tm]);
            const float it = __frcp_rn(qt);
            float q[4], inv[4];
#pragma unroll
            for (int b = 0; b < 4; ++b) q[b] = __shfl_sync(kFull, qt, b, 4), inv[b] = __shfl_sync(kFull, it, b, 4);
            c[hh][tm][0] = kern::a4p::codes4(x[hh][0], q, inv);
            c[hh][tm][1] = kern::a4p::codes4(x[hh][1], q, inv);
        }
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        const int step = 4 * (g + 8 * hh) + k;
        // lane t: the words of block t (bytes from lanes 4 g .. 4 g + 3) where a4.cuh puts them (half hf at
        // 16 (2 (t & 1) + hf) + 4 (t >> 1) of the step's 64 code bytes, term 1 at + 8), and its scale bytes
        uint8_t* const sp = qr + step * 64 + 16 * (2 * (t & 1)) + 4 * (t >> 1);
#pragma unroll
        for (int tm = 0; tm < 2; ++tm)
#pragma unroll
            for (int hf = 0; hf < 2; ++hf)
                *reinterpret_cast<uint32_t*>(sp + 16 * hf + 8 * tm) = kern::a4p::transpose4(c[hh][tm][hf]);
        qr[kQ + 8 * step + t] = (uint8_t)kb[hh][0];
        qr[kQ + 8 * step + 4 + t] = (uint8_t)kb[hh][1];
    }
}

// The W8A8 group codes of bf16(o) (q8g.cuh): head h's dims 64 k + 32 i .. + 31 (j / 4 = i) are a group, so its amax is
// two butterfly steps of fmaxf.
__device__ __forceinline__ void store_q8(const AttArgs& a, int r, int k, const uint32_t (&w)[2][8]) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    int8_t* const qr = a.q8 + (size_t)r * a.ld_q8;
    float* const sr = a.xs8 + (size_t)r * (kQ / 32);
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        const int c0 = (g + 8 * hh) * kDim + 64 * k;
        float am[2] = {0.0f, 0.0f}, p[2];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            am[j >> 2] = fmaxf(am[j >> 2], fmaxf(fabsf(bf16_val((uint16_t)(w[hh][j] & 0xffffu))), fabsf(bf16_val((uint16_t)(w[hh][j] >> 16)))));
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            am[i] = fmaxf(am[i], __shfl_xor_sync(kFull, am[i], 1));
            am[i] = fmaxf(am[i], __shfl_xor_sync(kFull, am[i], 2));
            p[i] = kern::q8g::scale(am[i]);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {   // an even dim: the pair's codes are adjacent bytes
            const float pj = p[j >> 2];
            *reinterpret_cast<uint16_t*>(qr + kern::q8g::byte(c0 + 8 * j + 2 * t)) =
                (uint16_t)(kern::q8g::code(bf16_val((uint16_t)(w[hh][j] & 0xffffu)), pj) |
                           kern::q8g::code(bf16_val((uint16_t)(w[hh][j] >> 16)), pj) << 8);
        }
        if (t == 0) sr[c0 >> 5] = p[0], sr[(c0 >> 5) + 1] = p[1];
    }
}

// Softmax attention of the 16 heads over a row's key list (its selection, or 0..pos). The list is cut into groups of
// 64 keys = 2 chunks of 32; inside a group an online softmax over the chunks, groups merged in ascending order.
// SPLIT: one CTA per group, the group state to `part` (merge_kernel finishes); else one CTA per row merging in
// registers. Per chunk (4 warps): S = Q K^T on tensor cores (Q bf16 in registers as A, K by ldmatrix as B; warp w keys
// 8 w .. 8 w + 7, k-steps in four fixed partial sums), x 1/16, to shared memory; softmax statistics by 8 threads per head (fixed
// trees); P = p as bf16 hi + lo; O = O alpha + P V (warp w dims 64 w .. 64 w + 63, V by ldmatrix.trans, hi then lo per
// k-step). K and V arrive by cp.async (KV8: e4m3 codes through registers, decoded exactly to bf16): split form two
// chunks ahead; per-row form one stage, the next chunk's K loaded once S is computed, its V once O is updated.
template <bool SPLIT, bool KV8>
__global__ void __launch_bounds__(kAttThreads, SPLIT ? 1 : 2) attend_kernel(const AttArgs a) {
    constexpr int NST = SPLIT ? 2 : 1;
    extern __shared__ __align__(16) uint8_t smraw[];
    AttSmem<NST>& S = *reinterpret_cast<AttSmem<NST>*>(smraw);
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x;
    const Row row = a.rows[r];
    if (row.pos < 0) return;
    const int len = min(row.pos + 1, kTopK);
    const bool sparse = row.pos >= kTopK;
    const int ngroups = (len + kGroup - 1) / kGroup;
    int g0 = 0, g1 = ngroups;
    if constexpr (SPLIT) {
        g0 = blockIdx.y;
        if (g0 >= ngroups) return;
        g1 = g0 + 1;
    }
    const int c0 = 2 * g0, c1 = min(2 * g1, (len + kChunk - 1) / kChunk);
    const int32_t* list = a.sel + (size_t)r * kTopK;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int hs = tid >> 3, part = tid & 7;   // softmax: head, eighth of the chunk

    if (sparse) {
        for (int i = c0 * kChunk + tid; i < min(c1 * kChunk, len); i += kAttThreads) S.lst[i] = list[i];
        __syncthreads();
    }
    auto slot_of = [&](int idx) -> size_t {
        const int p = idx < len ? (sparse ? S.lst[idx] : idx) : 0;
        return (size_t)row.base + (size_t)p;
    };
    // parts: 1 = K, 2 = V, 3 = both; one commit group.
    auto issue16 = [&](int c, int st, int parts) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int key = warp + 4 * e, idx = c * kChunk + key;
            const uint8_t* src = a.kv + slot_of(idx) * kKvRow16 + lane * 16;
            const int ph = lane ^ (key & 7);
            if (parts & 1) cp_async16(&S.K[st][key][ph], src, idx < len);
            if (parts & 2) cp_async16(&S.V[st][key][ph], src + 2 * kDim, idx < len);
        }
        cp_async_commit();
    };
    struct St8 {
        uint4 c[8];
        float s[8];
    };
    // Thread tid loads 16-byte piece tid & 15 of keys tid / 16 + 8 e (e = 0..3) of the chunk, K into c[e], V into
    // c[e + 4] (parts: 1 = K, 2 = V, 3 = both); both halves from one slot address, in the per-row form with one 16-byte
    // load of the slot's 4 scales per key (lever 48; the split form keeps a load per scale: see store8).
    auto load8 = [&](int c, St8& x, int parts) {
        const int cp = tid & 15;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int idx = c * kChunk + (tid >> 4) + 8 * e;
            if (parts & 1) x.c[e] = make_uint4(0, 0, 0, 0), x.s[e] = 0.0f;
            if (parts & 2) x.c[e + 4] = make_uint4(0, 0, 0, 0), x.s[e + 4] = 0.0f;
            if (idx < len) {
                const uint8_t* rp = a.kv + slot_of(idx) * kKvRow8;
                if (parts & 1) x.c[e] = __ldg(reinterpret_cast<const uint4*>(rp + 16 * cp));
                if (parts & 2) x.c[e + 4] = __ldg(reinterpret_cast<const uint4*>(rp + kDim + 16 * cp));
                const float* sp = reinterpret_cast<const float*>(rp + 2 * kDim);   // K lo, K hi, V lo, V hi
                if (parts == 3 && !SPLIT) {
                    const float4 sc = __ldg(reinterpret_cast<const float4*>(sp));
                    x.s[e] = cp >> 3 ? sc.y : sc.x;
                    x.s[e + 4] = cp >> 3 ? sc.w : sc.z;
                } else {
                    if (parts & 1) x.s[e] = __ldg(sp + (cp >> 3));
                    if (parts & 2) x.s[e + 4] = __ldg(sp + 2 + (cp >> 3));
                }
            }
        }
    };
    // Per-row form: one test for all of the thread's pieces, so the fast decode runs as one straight block (a test per
    // piece left the old path's code between the pieces: instruction fetch stalls). The split form (decode steps, few
    // rows) stores right after its loads: there a test over all pieces waits for every load before the first decode,
    // and the fast decode alone measured +5 % (ncu, 1 and 8 rows at 128K), so it keeps the cvt decode per piece, which
    // starts on each piece as it arrives.
    auto store8 = [&](int st, const St8& x, int parts) {   // x.c[0..3]: K pieces, x.c[4..7]: V pieces
        bool fast = !SPLIT;
#pragma unroll
        for (int e = 0; e < 8; ++e)
            if (parts & (e < 4 ? 1 : 2)) fast = fast && e4m3x16_fast_ok(x.c[e], x.s[e]);
        auto put = [&](int e, const uint32_t (&o)[8]) {
            const int key = (tid >> 4) + 8 * (e & 3), cp = tid & 15;
            uint4* dst = e >> 2 ? &S.V[st][key][0] : &S.K[st][key][0];
            dst[(2 * cp) ^ (key & 7)] = make_uint4(o[0], o[1], o[2], o[3]);
            dst[(2 * cp + 1) ^ (key & 7)] = make_uint4(o[4], o[5], o[6], o[7]);
        };
        if (fast) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (!(parts & (e < 4 ? 1 : 2))) continue;
                uint32_t o[8];
                e4m3x16_fast(x.c[e], x.s[e], o);
                put(e, o);
            }
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (!(parts & (e < 4 ? 1 : 2))) continue;
                uint32_t o[8];
                e4m3x16_slow(x.c[e], x.s[e], o);
                put(e, o);
            }
        }
    };

    // Q as A fragments: k-step s covers dims 16 s .. 16 s + 15; rows = heads.
    uint32_t qf[16][4];
    {
        const size_t qb = (size_t)r * a.ld_q;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            const int d0 = 16 * s + 2 * t;
            qf[s][0] = load_in2(a.q, a.in, qb + (size_t)g * kDim + d0);
            qf[s][1] = load_in2(a.q, a.in, qb + (size_t)(g + 8) * kDim + d0);
            qf[s][2] = load_in2(a.q, a.in, qb + (size_t)g * kDim + d0 + 8);
            qf[s][3] = load_in2(a.q, a.in, qb + (size_t)(g + 8) * kDim + d0 + 8);
        }
    }

    // KV8: the codes in flight. Split form: chunk c + 2's, loaded at the top of chunk c, stored at its end. Per-row
    // form (lever 48): chunk c + 1's K and V, each half reloaded with chunk c + 2's as soon as it is stored, so a load
    // has a whole chunk's work to arrive (loaded at the top, K had only S = Q K^T before its store).
    St8 x;
    if constexpr (KV8) {
        load8(c0, x, 3);
        store8(0, x, 3);
        if (NST == 2 && c0 + 1 < c1) load8(c0 + 1, x, 3), store8(NST - 1, x, 3);
        if (NST == 1 && c0 + 1 < c1) load8(c0 + 1, x, 3);
    } else if constexpr (NST == 2) {
        issue16(c0, 0, 3);
        if (c0 + 1 < c1) issue16(c0 + 1, 1, 3);
    } else {
        issue16(c0, 0, 1);
        issue16(c0, 0, 2);
    }

    float o[8][4], ot[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) o[j][e] = 0.0f, ot[j][e] = 0.0f;
    float m_run = -INFINITY, l_run = 0.0f;                                    // softmax thread's head hs
    float Ma = -INFINITY, La = 0.0f, Mb = -INFINITY, Lb = 0.0f;               // per-row merge: heads g, g + 8

    for (int c = c0; c < c1; ++c) {
        const int st = NST == 2 ? (c - c0) & 1 : 0;
        if constexpr (KV8) {
            if (NST == 2 && c + NST < c1) load8(c + NST, x, 3);
        } else if constexpr (NST == 2) {
            if (c + 1 < c1) cp_async_wait<1>();
            else cp_async_wait<0>();
        } else {
            cp_async_wait<1>();   // K(c); V(c) may still be on its way
        }
        __syncthreads();
        // S = Q K^T for keys 8 warp .. 8 warp + 7 of the chunk.
        float sa[4];
        {
            // Four independent accumulators (k-steps 4 q .. 4 q + 3 and 4 q + 16 ..: s2 = q, q + 4), summed (0 + 1) +
            // (2 + 3): a 16-deep mma chain per chunk was the kernel's largest stall after the list reads.
            float acc[4][4] = {};
            const int key = 8 * warp + (lane & 7);
#pragma unroll
            for (int s2 = 0; s2 < 8; ++s2) {
                uint32_t b[4];
                ldsm_x4(b, &S.K[st][key][(4 * s2 + (lane >> 3)) ^ (key & 7)]);
                mma_bf16(acc[s2 & 3], qf[2 * s2], b[0], b[1]);
                mma_bf16(acc[s2 & 3], qf[2 * s2 + 1], b[2], b[3]);
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) sa[e] = (acc[0][e] + acc[1][e]) + (acc[2][e] + acc[3][e]);
            const int kk = 8 * warp + 2 * t, idx = c * kChunk + kk;
            S.S[g][kk] = idx < len ? sa[0] * kAttScale : -INFINITY;
            S.S[g][kk + 1] = idx + 1 < len ? sa[1] * kAttScale : -INFINITY;
            S.S[g + 8][kk] = idx < len ? sa[2] * kAttScale : -INFINITY;
            S.S[g + 8][kk + 1] = idx + 1 < len ? sa[3] * kAttScale : -INFINITY;
        }
        __syncthreads();
        if (NST == 1 && c + 1 < c1) {   // every warp is past its K reads
            if constexpr (KV8) {
                store8(0, x, 1);
                if (c + 2 < c1) load8(c + 2, x, 1);
            } else {
                issue16(c + 1, 0, 1);
            }
        }
        {
            // Online softmax, 8 threads per head (4 keys each), max and sum by fixed xor trees.
            const float4 sv = *reinterpret_cast<const float4*>(&S.S[hs][4 * part]);
            float mc = fmaxf(fmaxf(sv.x, sv.y), fmaxf(sv.z, sv.w));
            mc = fmaxf(mc, __shfl_xor_sync(kFull, mc, 1));
            mc = fmaxf(mc, __shfl_xor_sync(kFull, mc, 2));
            mc = fmaxf(mc, __shfl_xor_sync(kFull, mc, 4));
            const float mn = fmaxf(m_run, mc);   // finite: the first chunk of a group has a key
            const float al = expf(m_run - mn);
            const float p0 = expf(sv.x - mn), p1 = expf(sv.y - mn), p2 = expf(sv.z - mn), p3 = expf(sv.w - mn);
            float ps = (p0 + p1) + (p2 + p3);
            ps += __shfl_xor_sync(kFull, ps, 1);
            ps += __shfl_xor_sync(kFull, ps, 2);
            ps += __shfl_xor_sync(kFull, ps, 4);
            l_run = fmaf(l_run, al, ps);
            m_run = mn;
            const float h0 = bf16_round(p0), h1 = bf16_round(p1), h2 = bf16_round(p2), h3 = bf16_round(p3);
            *reinterpret_cast<uint2*>(&S.Ph[hs][4 * part]) = make_uint2(pack_bf16(h0, h1), pack_bf16(h2, h3));
            *reinterpret_cast<uint2*>(&S.Pl[hs][4 * part]) =
                make_uint2(pack_bf16(p0 - h0, p1 - h1), pack_bf16(p2 - h2, p3 - h3));
            if (part == 0) S.alpha[hs] = al, S.mg[hs] = m_run, S.lg[hs] = l_run;
        }
        if (NST == 1 && !KV8) {   // V(c)
            if (c + 1 < c1) cp_async_wait<1>();
            else cp_async_wait<0>();
        }
        __syncthreads();
        {
            const float a0 = S.alpha[g], a1 = S.alpha[g + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) o[j][0] *= a0, o[j][1] *= a0, o[j][2] *= a1, o[j][3] *= a1;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t ph[4], pl[4];
                const int prow = (lane & 7) + 8 * ((lane >> 3) & 1), pcol = 16 * ks + 8 * (lane >> 4);
                ldsm_x4(ph, &S.Ph[prow][pcol]);
                ldsm_x4(pl, &S.Pl[prow][pcol]);
                const int key = 16 * ks + 8 * ((lane >> 3) & 1) + (lane & 7);
#pragma unroll
                for (int qd = 0; qd < 4; ++qd) {
                    uint32_t vb[4];
                    ldsm_x4_t(vb, &S.V[st][key][(8 * warp + 2 * qd + (lane >> 4)) ^ (key & 7)]);
                    mma_bf16(o[2 * qd], ph, vb[0], vb[1]);
                    mma_bf16(o[2 * qd], pl, vb[0], vb[1]);
                    mma_bf16(o[2 * qd + 1], ph, vb[2], vb[3]);
                    mma_bf16(o[2 * qd + 1], pl, vb[2], vb[3]);
                }
            }
        }
        if ((c & 1) || c + 1 == c1) {   // the group c / 2 is complete
            if constexpr (SPLIT) {
                float* P = a.part + ((size_t)r * kMaxGroups + (size_t)(c >> 1)) * kPartFloats;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d = 64 * warp + 8 * j + 2 * t;
                    *reinterpret_cast<float2*>(P + g * kDim + d) = make_float2(o[j][0], o[j][1]);
                    *reinterpret_cast<float2*>(P + (g + 8) * kDim + d) = make_float2(o[j][2], o[j][3]);
                }
                if (tid < kHeads) P[kQ + tid] = S.mg[tid], P[kQ + kHeads + tid] = S.lg[tid];
            } else {
                float fa, fb, ga, gb;
                merge_state(Ma, La, S.mg[g], S.lg[g], fa, fb);
                merge_state(Mb, Lb, S.mg[g + 8], S.lg[g + 8], ga, gb);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    ot[j][0] = fmaf(o[j][0], fb, ot[j][0] * fa);
                    ot[j][1] = fmaf(o[j][1], fb, ot[j][1] * fa);
                    ot[j][2] = fmaf(o[j][2], gb, ot[j][2] * ga);
                    ot[j][3] = fmaf(o[j][3], gb, ot[j][3] * ga);
                    o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
                }
                m_run = -INFINITY, l_run = 0.0f;
            }
        }
        __syncthreads();
        if (c + NST < c1) {   // NST 1: every warp is past its V reads
            if constexpr (KV8) {
                store8(st, x, NST == 2 ? 3 : 2);
                if (NST == 1 && c + 2 < c1) load8(c + 2, x, 2);
            } else {
                issue16(c + NST, st, NST == 2 ? 3 : 2);
            }
        }
    }
    if constexpr (!SPLIT) {
        if (a.a4) {
            // The A4 rows of bf16(o) (a4p.cuh: kern/prod's pass's bytes). The CTA holds the whole row, so its unit is a
            // CTA-wide amax (S is free after the loop's last barrier: alpha takes the warps' maxima). Warp w of head h
            // holds the 64-value step 4 h + w; in it lanes 4 g .. 4 g + 3 hold the pairs t of 16-value block b (j = 2 b +
            // half), so a block's amax is a reduction over 4 lanes, and transpose4 turns the lanes' code bytes into words.
            uint32_t w[2][8];
            float am = 0.0f;
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const float Lh = hh ? Lb : La;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    w[hh][j] = pack_bf16(ot[j][2 * hh] / Lh, ot[j][2 * hh + 1] / Lh);
                    am = fmaxf(am, fmaxf(fabsf(bf16_val((uint16_t)(w[hh][j] & 0xffffu))), fabsf(bf16_val((uint16_t)(w[hh][j] >> 16)))));
                    if (a.out16)
                        *reinterpret_cast<uint32_t*>(a.out16 + (size_t)r * a.ld_out16 + (g + 8 * hh) * kDim + 64 * warp + 8 * j + 2 * t) =
                            w[hh][j];
                }
            }
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) am = fmaxf(am, __shfl_xor_sync(kFull, am, m));
            if (lane == 0) S.alpha[warp] = am;
            __syncthreads();
            am = fmaxf(fmaxf(S.alpha[0], S.alpha[1]), fmaxf(S.alpha[2], S.alpha[3]));
            const float u = kern::a4p::unit(am);
            if (tid == 0) a.a4u[r] = u;
            store_a4(a, r, warp, w, u);
        } else if (a.q8) {
            uint32_t w[2][8];
#pragma unroll
            for (int hh = 0; hh < 2; ++hh)
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float Lh = hh ? Lb : La;
                    w[hh][j] = pack_bf16(ot[j][2 * hh] / Lh, ot[j][2 * hh + 1] / Lh);
                    if (a.out16)
                        *reinterpret_cast<uint32_t*>(a.out16 + (size_t)r * a.ld_out16 + (g + 8 * hh) * kDim + 64 * warp + 8 * j + 2 * t) =
                            w[hh][j];
                }
            store_q8(a, r, warp, w);
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = 64 * warp + 8 * j + 2 * t;
                store_out(a, r, g * kDim + d, ot[j][0] / La, ot[j][1] / La);
                store_out(a, r, (g + 8) * kDim + d, ot[j][2] / Lb, ot[j][3] / Lb);
            }
        }
    }
}

// ---------------------------------------------------------------- prompt attention in 8 bits (Layer::att8)
//
// A row's attention on the cached e4m3 codes of K and V as they are stored (the tensor cores' operands: no decode, 512 B
// instead of 1 KB per key in shared memory), with the queries and the softmax weights rounded to e4m3 as well. One warp
// per row and CTA, everything of the row in its registers, so there is no barrier and a row has the bits it has alone.
// The kernel is bound by L2's bytes (1.08 MB per row): an SM's 100 KB of shared memory hold one stage of 32 keys
// for each of five CTAs, whose halves are loaded again as soon as they are read.

// 16-byte piece c of key j's K at k[j][c ^ (j & 7)] (V at v), its 4 scales.
struct Att8Smem {
    uint4 k[kChunk][16], v[kChunk][16];
    float4 sc[kChunk];
    uint4 key[2][kChunk / 4];   // the selection's entries of chunk c at key[c & 1]
};

// Per chunk: S = Q K^T (each half of the 256 dims its own sum: a key has a scale per half), p = 2^(S - M) with M the
// warp's running maximum per head, O += P V with the V scale folded into P per half of the dims (in units of the largest
// V scale so far). M and the units change rarely after the first chunks: only then O and l are rescaled. The keys of a
// chunk are dealt to the tensor cores' columns so that the lane whose S entries are keys k .. holds the same keys as A
// entries of P: no exchange between threads.
__global__ void __launch_bounds__(32, 5) attend8_kernel(const AttArgs a) {
    extern __shared__ __align__(16) uint8_t smraw[];
    Att8Smem& S = *reinterpret_cast<Att8Smem*>(smraw);
    const int lane = threadIdx.x, g = lane >> 2, t = lane & 3;
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x;
    const Row row = a.rows[r];
    if (row.pos < 0) return;
    const int len = min(row.pos + 1, kTopK), nc = (len + kChunk - 1) / kChunk;
    const bool sparse = row.pos >= kTopK;
    const uint32_t* const list = reinterpret_cast<const uint32_t*>(a.sel) + (size_t)r * kTopK;
    const uint8_t* const kvb = a.kv + (size_t)row.base * kKvRow8;

    // The K or the V of chunk c, a key per copy (lanes: 16-byte pieces, of two keys at once); with K the scales and chunk
    // c + 1's entries of the selection, which have to be there before its own copies start.
    auto issue = [&](int c, bool vals) {
        const int i0 = c * kChunk, half = lane >> 4;
        auto at = [&](int i) { return (uint32_t)(i < len ? i : 0); };   // no selection: the keys 0 .. pos
#pragma unroll
        for (int q = 0; q < kChunk / 4; ++q) {
            const uint4 v = sparse ? S.key[c & 1][q] : make_uint4(at(i0 + 4 * q), at(i0 + 4 * q + 1), at(i0 + 4 * q + 2), at(i0 + 4 * q + 3));
            const uint32_t k[2] = {half ? v.y : v.x, half ? v.w : v.z};
#pragma unroll
            for (int f = 0; f < 2; ++f) {
                const int e = 4 * q + 2 * f + half, c16 = lane & 15;
                cp_async16(&(vals ? S.v : S.k)[e][c16 ^ (e & 7)], kvb + (size_t)k[f] * kKvRow8 + (vals ? kDim : 0) + 16 * c16, true);
            }
        }
        if (!vals) {
            const uint32_t own = sparse ? reinterpret_cast<const uint32_t*>(S.key[c & 1])[lane] : at(i0 + lane);
            cp_async16(&S.sc[lane], kvb + (size_t)own * kKvRow8 + 2 * kDim, true);
            if (sparse && c + 1 < nc && lane < kChunk / 4) cp_async16(&S.key[(c + 1) & 1][lane], list + i0 + kChunk + 4 * lane, true);
        }
        cp_async_commit();
    };
    if (sparse) {
        if (lane < kChunk / 4) S.key[0][lane] = __ldg(reinterpret_cast<const uint4*>(list) + lane);
        __syncwarp();
    }
    issue(0, false);
    issue(0, true);

    // Queries: k-step s covers dims 32 s .. 32 s + 31, rows = heads g, g + 8; one power-of-two scale per head.
    uint32_t qf[8][4];
    float fq[2];   // S / (code sums x key scale): the query scale, 1/16 and log2(e)
    {
        const size_t qb = (size_t)r * a.ld_q;
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            float v[8][8], am = 0.0f;
#pragma unroll
            for (int s = 0; s < 8; ++s)
#pragma unroll
                for (int e = 0; e < 4; ++e) {   // dims 32 s + 4 t .. + 3 and 32 s + 16 + 4 t .. + 3
                    const size_t i = qb + (size_t)(g + 8 * hh) * kDim + 32 * s + 16 * (e >> 1) + 4 * t + 2 * (e & 1);
                    float2 w;
                    if (a.in == Fmt::f32) {
                        w = *reinterpret_cast<const float2*>(static_cast<const float*>(a.q) + i);
                    } else {
                        const uint32_t u = *reinterpret_cast<const uint32_t*>(static_cast<const uint16_t*>(a.q) + i);
                        w = make_float2(bf16_val((uint16_t)(u & 0xFFFFu)), bf16_val((uint16_t)(u >> 16)));
                    }
                    v[s][2 * e] = w.x, v[s][2 * e + 1] = w.y;
                    am = fmaxf(am, fmaxf(fabsf(w.x), fabsf(w.y)));
                }
            am = fmaxf(am, __shfl_xor_sync(kFull, am, 1));
            am = fmaxf(am, __shfl_xor_sync(kFull, am, 2));
            const float sc = am > 0.0f ? pow2_scale(am) : 1.0f, inv = __frcp_rn(sc);
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                qf[s][hh] = e4m3x4(v[s][0] * inv, v[s][1] * inv, v[s][2] * inv, v[s][3] * inv);
                qf[s][hh + 2] = e4m3x4(v[s][4] * inv, v[s][5] * inv, v[s][6] * inv, v[s][7] * inv);
            }
            fq[hh] = sc * (kAttScale * 1.4426950408889634f);
        }
    }

    // Column k of P (a key of the chunk): k = 4 t + 2 b + e + 16 u is key 16 u + 8 b + 4 (t & 1) + 2 e + (b ^ (t >> 1)).
    // The 8 keys of an S tile (b, u fixed) and the 8 rows of each half of a V load (t >> 1, u fixed) then have 8 different
    // low 3 bits, so their pieces lie in different banks.
    auto key_of = [](int tt, int b, int e) { return 8 * b + 4 * (tt & 1) + 2 * e + (b ^ (tt >> 1)); };
    const int ks[2] = {key_of((lane & 7) >> 1, 0, lane & 1), key_of((lane & 7) >> 1, 1, lane & 1)};   // S tile b's column lane & 7
    const int kp = key_of((lane >> 2) & 3, (lane >> 1) & 1, lane & 1) + (lane & 16);                  // V load's row lane
    const int kl[2][2] = {{key_of(t, 0, 0), key_of(t, 0, 1)}, {key_of(t, 1, 0), key_of(t, 1, 1)}};    // the lane's keys

    float O[2 * 16][4];   // [8 dims][row g: col 2 t, 2 t + 1; row g + 8]
#pragma unroll
    for (int j = 0; j < 32; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) O[j][e] = 0.0f;
    float M[2] = {-1e30f, -1e30f}, l[2] = {0.0f, 0.0f};   // l: the lane's own keys
    float U[2] = {0.0f, 0.0f}, iu[2] = {0.0f, 0.0f};      // V unit per half of the dims, 256 / unit

    for (int c = 0; c < nc; ++c) {
        cp_async_wait<1>();   // K is there, V may still be on its way
        __syncwarp();
        // S, columns = keys: tile j = b + 2 u.
        float lo[4][4], hi[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) lo[j][e] = 0.0f, hi[j][e] = 0.0f;
#pragma unroll
        for (int s2 = 0; s2 < 4; ++s2)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int key = ks[j & 1] + 16 * (j >> 1);
                uint32_t b[4];
                ldsm_x4(b, &S.k[key][(4 * s2 + (lane >> 3)) ^ (key & 7)]);
                mma_e4m3(s2 < 2 ? lo[j] : hi[j], qf[2 * s2][0], qf[2 * s2][1], qf[2 * s2][2], qf[2 * s2][3], b[0], b[1]);
                mma_e4m3(s2 < 2 ? lo[j] : hi[j], qf[2 * s2 + 1][0], qf[2 * s2 + 1][1], qf[2 * s2 + 1][2], qf[2 * s2 + 1][3], b[2], b[3]);
            }
        float s[2][8], vs[2][8], mx[2], uc[2];   // [head][key], [half][key]
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int key = kl[j & 1][e] + 16 * (j >> 1), k = 2 * j + e;
                const float4 f = S.sc[key];
                const float off = c * kChunk + key < len ? 0.0f : -INFINITY;
#pragma unroll
                for (int hh = 0; hh < 2; ++hh)
                    s[hh][k] = fmaf(fmaf(hi[j][2 * hh + e], f.y, lo[j][2 * hh + e] * f.x), fq[hh], off);
                vs[0][k] = f.z, vs[1][k] = f.w;
            }
        __syncwarp();   // K and the scales are read
        if (c + 1 < nc) issue(c + 1, false);
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            mx[hh] = s[hh][0], uc[hh] = vs[hh][0];
#pragma unroll
            for (int k = 1; k < 8; ++k) mx[hh] = fmaxf(mx[hh], s[hh][k]), uc[hh] = fmaxf(uc[hh], vs[hh][k]);
        }
        if (__any_sync(kFull, mx[0] > M[0] || mx[1] > M[1] || uc[0] > U[0] || uc[1] > U[1])) {
            float al[2], ur[2];
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(kFull, mx[hh], 1));
                mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(kFull, mx[hh], 2));
                uc[hh] = warp_max(uc[hh]);
                const float mn = fmaxf(M[hh], mx[hh]), un = fmaxf(U[hh], uc[hh]);
                iu[hh] = 256.0f * __frcp_rn(un);
                al[hh] = ex2_ftz(M[hh] - mn), ur[hh] = U[hh] * __frcp_rn(un);
                M[hh] = mn, U[hh] = un;
                l[hh] *= al[hh];
            }
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                const float f0 = al[0] * ur[j >> 4], f1 = al[1] * ur[j >> 4];
                O[j][0] *= f0, O[j][1] *= f0, O[j][2] *= f1, O[j][3] *= f1;
            }
        }
        uint32_t pf[2][4];   // P's A fragments per half of the dims
#pragma unroll
        for (int k = 0; k < 8; ++k) vs[0][k] *= iu[0], vs[1][k] *= iu[1];
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            float p[8], sum = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) p[k] = ex2_ftz(s[hh][k] - M[hh]), sum += p[k];
            l[hh] += sum;
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                pf[hf][hh] = e4m3x4(p[0] * vs[hf][0], p[1] * vs[hf][1], p[2] * vs[hf][2], p[3] * vs[hf][3]);
                pf[hf][hh + 2] = e4m3x4(p[4] * vs[hf][4], p[5] * vs[hf][5], p[6] * vs[hf][6], p[7] * vs[hf][7]);
            }
        }
        if (c + 1 < nc) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncwarp();
#pragma unroll
        for (int d = 0; d < 16; ++d) {   // dims 16 d .. 16 d + 15
            uint32_t v[4];
            ldsm_t8(v, &S.v[kp][d ^ (kp & 7)]);
            const uint32_t (&f)[4] = pf[d >> 3];
            mma_e4m3(O[2 * d], f[0], f[1], f[2], f[3], v[0], v[2]);
            mma_e4m3(O[2 * d + 1], f[0], f[1], f[2], f[3], v[1], v[3]);
        }
        __syncwarp();   // V is read
        if (c + 1 < nc) issue(c + 1, true);
    }
    // o = O x unit / (256 l), then the outputs attend_kernel writes.
    uint32_t w[4][2][8];   // [64-dim step][head][8 dims]: bf16 pairs
    float am = 0.0f;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        l[hh] += __shfl_xor_sync(kFull, l[hh], 1);
        l[hh] += __shfl_xor_sync(kFull, l[hh], 2);
        const float il = __frcp_rn(l[hh]) * (1.0f / 256.0f);
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const float f = il * U[j >> 4], v0 = O[j][2 * hh] * f, v1 = O[j][2 * hh + 1] * f;
            const int d = (g + 8 * hh) * kDim + 8 * j + 2 * t;
            const uint32_t b = pack_bf16(v0, v1);
            w[j >> 3][hh][j & 7] = b;
            am = fmaxf(am, fmaxf(fabsf(bf16_val((uint16_t)(b & 0xFFFFu))), fabsf(bf16_val((uint16_t)(b >> 16)))));
            if (a.out16) *reinterpret_cast<uint32_t*>(a.out16 + (size_t)r * a.ld_out16 + d) = b;
            else if (a.out && !a.q8 && !a.a4) *reinterpret_cast<float2*>(a.out + (size_t)r * a.ld_out + d) = make_float2(v0, v1);
        }
    }
    if (a.a4) {
        const float u = kern::a4p::unit(warp_max(am));
        if (lane == 0) a.a4u[r] = u;
#pragma unroll
        for (int k = 0; k < 4; ++k) store_a4(a, r, k, w[k], u);
    } else if (a.q8) {
#pragma unroll
        for (int k = 0; k < 4; ++k) store_q8(a, r, k, w[k]);
    }
}

// The split form's end: per (row, head) the group states in ascending order, then O / L. Thread = dim. Every load is
// issued before the first merge step (a loop of dependent loads took about 20 us).
__global__ void __launch_bounds__(kDim) merge_kernel(const AttArgs a) {
    __shared__ float mg_s[kMaxGroups], lg_s[kMaxGroups];
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const Row row = a.rows[r];
    if (row.pos < 0) return;
    const int len = min(row.pos + 1, kTopK), ng = (len + kGroup - 1) / kGroup;
    const float* P = a.part + (size_t)r * kMaxGroups * kPartFloats;
    if (d < ng) {
        mg_s[d] = P[(size_t)d * kPartFloats + kQ + h];
        lg_s[d] = P[(size_t)d * kPartFloats + kQ + kHeads + h];
    }
    float og[kMaxGroups];
#pragma unroll
    for (int i = 0; i < kMaxGroups; ++i) og[i] = i < ng ? P[(size_t)i * kPartFloats + h * kDim + d] : 0.0f;
    __syncthreads();
    float M = -INFINITY, L = 0.0f, O = 0.0f;
#pragma unroll
    for (int i = 0; i < kMaxGroups; ++i)
        if (i < ng) {
            float fa, fb;
            merge_state(M, L, mg_s[i], lg_s[i], fa, fb);
            O = fmaf(og[i], fb, O * fa);
        }
    const float v = O / L;
    const size_t i = (size_t)h * kDim + d;
    if (a.q8) {   // the W8A8 group codes of bf16(o) too (q8g.cuh): a group of 32 dims is one warp
        const uint16_t b = bf16_bits(v);
        if (a.out16) a.out16[(size_t)r * a.ld_out16 + i] = b;
        const float f = bf16_val(b);
        float am = fabsf(f);
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) am = fmaxf(am, __shfl_xor_sync(kFull, am, m));
        const float p = kern::q8g::scale(am);
        a.q8[(size_t)r * a.ld_q8 + kern::q8g::byte((int)i)] = (int8_t)kern::q8g::code(f, p);
        if ((d & 31) == 0) a.xs8[(size_t)r * (kQ / 32) + (i >> 5)] = p;
    } else if (a.out16) {
        a.out16[(size_t)r * a.ld_out16 + i] = bf16_bits(v);
    } else if (a.out) {
        a.out[(size_t)r * a.ld_out + i] = v;
    }
}

// ---------------------------------------------------------------- index_norm

__global__ void __launch_bounds__(256) index_norm_kernel(const uint16_t* x, int ldx, const uint16_t* w,
                                                         const uint16_t* b, uint16_t* out, int ldo) {
    __shared__ float red[2][8];
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    constexpr int kPer = kHidden / 256;
    float v[kPer];
    float s = 0.0f;
#pragma unroll
    for (int e = 0; e < kPer; ++e) v[e] = bf16_val(x[(size_t)r * ldx + tid + 256 * e]), s += v[e];
    s = warp_sum(s);
    if (lane == 0) red[0][warp] = s;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += red[0][i];
    const float mu = tot / (float)kHidden;
    float s2 = 0.0f;
#pragma unroll
    for (int e = 0; e < kPer; ++e) v[e] -= mu, s2 += v[e] * v[e];
    s2 = warp_sum(s2);
    if (lane == 0) red[1][warp] = s2;
    __syncthreads();
    float tot2 = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot2 += red[1][i];
    const float rstd = 1.0f / sqrtf(tot2 / (float)kHidden + kIdxEps);
#pragma unroll
    for (int e = 0; e < kPer; ++e) {
        const int i = tid + 256 * e;
        out[(size_t)r * ldo + i] = bf16_bits(v[e] * rstd * bf16_val(w[i]) + bf16_val(b[i]));
    }
}

// ---------------------------------------------------------------- launch helpers

template <typename... Exp, typename... Act>
cudaError_t launch(void (*k)(Exp...), dim3 grid, int threads, size_t smem, cudaStream_t s, bool pdl, Act&&... args) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(threads);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = s;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = pdl ? at : nullptr;
    cfg.numAttrs = pdl ? 1 : 0;
    return cudaLaunchKernelEx(&cfg, k, static_cast<Act&&>(args)...);
}

cudaError_t smem_attrs() {   // more than 48 KB of shared memory: once per kernel
    static const cudaError_t e = [] {
        cudaError_t r = cudaFuncSetAttribute(ycut_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(SelSmem));
        if (r == cudaSuccess)
            r = cudaFuncSetAttribute(cut_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(SelSmem));
        if (r == cudaSuccess)
            r = cudaFuncSetAttribute(score_kernel<1, kModeDecode>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     (int)sizeof(ScoreSmem<1, kModeDecode>));
        if (r == cudaSuccess)
            r = cudaFuncSetAttribute(score_kernel<kPromptG, kModeMax>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     (int)sizeof(ScoreSmem<kPromptG, kModeMax>));
        if (r == cudaSuccess)
            r = cudaFuncSetAttribute(score_kernel<kPromptG, kModeFilter>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     (int)sizeof(ScoreSmem<kPromptG, kModeFilter>));
        const void* att[] = {(const void*)attend_kernel<true, false>, (const void*)attend_kernel<false, false>,
                             (const void*)attend_kernel<true, true>, (const void*)attend_kernel<false, true>,
                             (const void*)attend8_kernel};
        const int att_bytes[] = {(int)sizeof(AttSmem<2>), (int)sizeof(AttSmem<1>), (int)sizeof(AttSmem<2>),
                                 (int)sizeof(AttSmem<1>), (int)sizeof(Att8Smem)};
        for (int i = 0; i < 5; ++i)
            if (r == cudaSuccess)
                r = cudaFuncSetAttribute(att[i], cudaFuncAttributeMaxDynamicSharedMemorySize, att_bytes[i]);
        return r;
    }();
    return e;
}

int sm_count() {
    static const int n = [] {
        int dev = 0, v = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)
            return 48;
        return std::max(1, v);
    }();
    return n;
}

void mark(const Layer& L, int& i, cudaStream_t s) {
    if (L.marks && i < L.marks->n) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        (void)cudaStreamIsCapturing(s, &cs);   // in a capture: an event node of the graph
        (void)cudaEventRecordWithFlags(L.marks->ev[i], s,
                                       cs == cudaStreamCaptureStatusActive ? cudaEventRecordExternal : 0u);
    }
    ++i;
}

#define DSA_TRY(x)                                  \
    do {                                            \
        const cudaError_t e_ = (x);                 \
        if (e_ != cudaSuccess) return e_;           \
    } while (0)

AttArgs att_args(const Layer& L, const Row* rows) {
    return AttArgs{rows,     L.q,        L.ld_q, L.in,    L.kv,  L.sc.sel, L.sc.part, L.out, L.ld_out,
                   L.out16,  L.ld_out16, L.q8,   L.ld_q8, L.xs8, L.a4,     L.ld_a4,   L.a4u};
}

cudaError_t attend(const Layer& L, const Row* rows, int rows_cap, int ctx_cap, bool split, cudaStream_t s, bool pdl,
                   int& mk) {
    const AttArgs aa = att_args(L, rows);
    const bool kv8 = L.kv_fmt == KvFmt::fp8;
    if (split) {
        const int gy = (std::min(ctx_cap, kTopK) + kGroup - 1) / kGroup;
        DSA_TRY(launch(kv8 ? attend_kernel<true, true> : attend_kernel<true, false>, dim3(rows_cap, gy), kAttThreads,
                       sizeof(AttSmem<2>), s, pdl, aa));
        mark(L, mk, s);
        DSA_TRY(launch(merge_kernel, dim3(rows_cap, kHeads), kDim, 0, s, pdl, aa));
    } else if (L.att8) {
        DSA_TRY(launch(attend8_kernel, dim3(rows_cap), 32, sizeof(Att8Smem), s, pdl, aa));
    } else {
        DSA_TRY(launch(kv8 ? attend_kernel<false, true> : attend_kernel<false, false>, dim3(rows_cap), kAttThreads,
                       sizeof(AttSmem<1>), s, pdl, aa));
    }
    mark(L, mk, s);
    return cudaSuccess;
}

ScoreArgs score_args(const Layer& L, const Row* rows, int rows_cap, int bmul, int bstep, int nb, int istep) {
    return ScoreArgs{rows,      rows_cap,  L.ikc,          L.iks,    L.sc.iq,   L.sc.iw,
                     L.sc.scores, L.sc.ld_scores, L.sc.hist, bmul,     bstep,     nb,
                     istep,     L.sc.bmax, L.sc.ld_bmax,   reinterpret_cast<YState*>(L.sc.ystate), L.sc.cand,
                     L.sc.ccount, L.sc.sel};
}
SelArgs sel_args(const Layer& L, const Row* rows, int tiles) {
    return SelArgs{rows,        L.sc.scores, L.sc.ld_scores, L.sc.hist, L.sc.sel, L.sc.stats, L.sc.bitmap,
                   L.sc.ld_bitmap, L.sc.cand, L.sc.ccount, tiles};
}
PArgs p_args(const Layer& L, const Row* rows, int rows_cap, int round) {
    return PArgs{rows,        rows_cap,  L.sc.bmax, L.sc.ld_bmax, reinterpret_cast<YState*>(L.sc.ystate), L.sc.cand,
                 L.sc.ccount, L.sc.hist, L.sc.sel,  L.sc.stats,   round,         L.sc.zeroed ? 0 : 1};
}

size_t align256(size_t x) { return (x + 255) & ~(size_t)255; }
int ld_scores_of(int ctx_cap) { return (ctx_cap + 3) & ~3; }
int ld_bitmap_of(int ctx_cap) { return ((ctx_cap + 31) / 32 + 3) & ~3; }
int ld_bmax_of(int ctx_cap) {   // block maxima of a row: at most 8192 + 33 below 256K keys, (n + 31) / 32 above
    return (std::max(8192 + 64, (ctx_cap + 31) / 32) + 3) & ~3;
}

// The pieces of the scratch in carve order (bytes before 256-byte alignment). Decode scores and prompt block maxima
// share one piece (a launch is one or the other).
struct Pieces {
    size_t b[11];
};
Pieces pieces(int rows_cap, int ctx_cap) {
    const size_t R = (size_t)rows_cap, Rs = (size_t)std::min(rows_cap, kSplitRows);
    const size_t sc = std::max(Rs * (size_t)ld_scores_of(ctx_cap) * 4,
                               ctx_cap > kCandCap ? R * (size_t)ld_bmax_of(ctx_cap) * 4 : (size_t)0);
    return Pieces{{R * kIq, R * kIdxHeads * 4, sc, R * kHistBins * 4, Rs * (size_t)ld_bitmap_of(ctx_cap) * 4,
                   R * kCandCap * 8, R * 4, R * kTopK * 4, Rs * kMaxGroups * kPartFloats * 4, R * sizeof(YState), 16}};
}

}   // namespace

size_t scratch_bytes(int rows_cap, int ctx_cap) {
    const Pieces P = pieces(rows_cap, ctx_cap);
    size_t n = 0;
    for (size_t b : P.b) n += align256(b);
    return n;
}

Scratch carve(void* base, int rows_cap, int ctx_cap) {
    const Pieces P = pieces(rows_cap, ctx_cap);
    uint8_t* p = static_cast<uint8_t*>(base);
    int i = 0;
    auto take = [&] {
        uint8_t* q = p;
        p += align256(P.b[i++]);
        return q;
    };
    Scratch s;
    s.iq = take();
    s.iw = reinterpret_cast<float*>(take());
    s.ld_scores = ld_scores_of(ctx_cap);
    s.scores = reinterpret_cast<float*>(take());
    s.bmax = reinterpret_cast<uint32_t*>(s.scores);
    s.ld_bmax = ld_bmax_of(ctx_cap);
    s.hist = reinterpret_cast<uint32_t*>(take());
    s.ld_bitmap = ld_bitmap_of(ctx_cap);
    s.bitmap = reinterpret_cast<uint32_t*>(take());
    s.cand = reinterpret_cast<uint32_t*>(take());
    s.ccount = reinterpret_cast<uint32_t*>(take());
    s.sel = reinterpret_cast<int32_t*>(take());
    s.part = reinterpret_cast<float*>(take());
    s.ystate = reinterpret_cast<uint32_t*>(take());
    s.stats = reinterpret_cast<uint32_t*>(take());
    return s;
}

namespace {
// carve_prompt's pieces: iq, iw, block maxima | candidates (one row stride for both), hist, ccount, sel, ystate.
int ld_union_of(int ctx_cap) { return std::max(ld_bmax_of(ctx_cap), 2 * kCandCap); }
Pieces prompt_pieces(int rows_cap, int ctx_cap) {
    const size_t R = (size_t)rows_cap;
    return Pieces{{R * kIq, R * kIdxHeads * 4, R * (size_t)ld_union_of(ctx_cap) * 4, R * kHistBins * 4, R * 4,
                   R * kTopK * 4, R * sizeof(YState), 0, 0, 0, 0}};
}
}   // namespace

size_t prompt_scratch_bytes(int rows_cap, int ctx_cap) {
    const Pieces P = prompt_pieces(rows_cap, ctx_cap);
    size_t n = 0;
    for (size_t b : P.b) n += align256(b);
    return n;
}

Scratch carve_prompt(void* base, int rows_cap, int ctx_cap) {
    const Pieces P = prompt_pieces(rows_cap, ctx_cap);
    uint8_t* p = static_cast<uint8_t*>(base);
    int i = 0;
    auto take = [&] {
        uint8_t* q = p;
        p += align256(P.b[i++]);
        return q;
    };
    Scratch s;
    s.iq = take();
    s.iw = reinterpret_cast<float*>(take());
    s.bmax = reinterpret_cast<uint32_t*>(take());
    s.ld_bmax = ld_union_of(ctx_cap);
    s.cand = s.bmax;   // its rows at 2 kCandCap words: within the piece (ld_bmax >= that), dead by then for every row
    s.hist = reinterpret_cast<uint32_t*>(take());
    s.ccount = reinterpret_cast<uint32_t*>(take());
    s.sel = reinterpret_cast<int32_t*>(take());
    s.ystate = reinterpret_cast<uint32_t*>(take());
    s.zeroed = false;
    return s;
}

cudaError_t append(const Layer& L, const Row* rows, int rows_cap, cudaStream_t s, bool pdl) {
    if (rows_cap <= 0) return cudaSuccess;
    return launch(append_kernel, dim3(rows_cap), 256, 0, s, pdl, L, rows);
}

cudaError_t decode(const Layer& L, const Row* rows, int rows_cap, int ctx_cap, cudaStream_t s, bool pdl) {
    if (rows_cap <= 0) return cudaSuccess;
    if (rows_cap > kSplitRows || L.a4 || L.att8) return cudaErrorInvalidValue;
    DSA_TRY(smem_attrs());
    int mk = 0;
    DSA_TRY(append(L, rows, rows_cap, s, pdl));
    mark(L, mk, s);
    if (ctx_cap > kTopK) {
        // Scores: the 256-key blocks interleaved over one CTA per SM (the bits do not depend on the grid).
        const int nbt = (ctx_cap + 255) / 256;
        const int ny = std::max(1, std::min(nbt, (48 + rows_cap - 1) / rows_cap));
        const int nb = (nbt + ny - 1) / ny;
        DSA_TRY(launch(score_kernel<1, kModeDecode>, dim3(rows_cap, ny), kScoreWarps * 32,
                       sizeof(ScoreSmem<1, kModeDecode>), s, pdl, score_args(L, rows, rows_cap, 1, ny, nb, nb * ny)));
        mark(L, mk, s);
        // Filter: steps of 4096 positions, at most about four CTAs per SM.
        const int nt = (ctx_cap + kFiltTile - 1) / kFiltTile;
        int tiles = 1;
        while ((long long)rows_cap * ((nt + tiles - 1) / tiles) > 192) tiles *= 2;
        const SelArgs sa = sel_args(L, rows, tiles);
        DSA_TRY(launch(filter_kernel, dim3(rows_cap, (nt + tiles - 1) / tiles), kFiltThreads, 0, s, pdl, sa));
        mark(L, mk, s);
        DSA_TRY(launch(cut_kernel, dim3(rows_cap), kSelThreads, sizeof(SelSmem), s, pdl, sa));
        mark(L, mk, s);
    }
    return attend(L, rows, rows_cap, ctx_cap, true, s, pdl, mk);
}

cudaError_t prompt(const Layer& L, const Row* rows, int rows_cap, int ctx_cap, cudaStream_t s, bool pdl) {
    if (rows_cap <= 0) return cudaSuccess;
    if (ctx_cap > kMaxCtx) return cudaErrorInvalidValue;
    if (L.att8 && L.kv_fmt != KvFmt::fp8) return cudaErrorInvalidValue;
    if (L.a4 && (prompt_split(L, rows_cap) || L.q8 || !L.a4u || L.ld_a4 < kQ + kQ / 8 || L.ld_a4 % 16)) return cudaErrorInvalidValue;
    DSA_TRY(smem_attrs());
    int mk = 0;
    DSA_TRY(append(L, rows, rows_cap, s, pdl));
    mark(L, mk, s);
    if (ctx_cap > kTopK) {
        // Score passes: CTA (x, y) takes rows 32 x .. 32 x + 31 and the groups of 8 key blocks (128 keys each) y,
        // y + ny, ...; ny about 32 CTAs per SM for a full pass (a short tail), 8 for the later passes (few rows open,
        // cheap when none is).
        constexpr int kRowsPerTile = 16 * kPromptG, kGroupKeys = 8 * ScoreSmem<kPromptG, kModeMax>::NS * kRoundKeys;
        const int tiles = (rows_cap + kRowsPerTile - 1) / kRowsPerTile, groups = (ctx_cap + kGroupKeys - 1) / kGroupKeys;
        const int nsm = sm_count();
        const int ny1 = std::min(groups, std::max(1, (32 * nsm + tiles - 1) / tiles));
        const int ny2 = std::min(groups, std::max(1, (8 * nsm + tiles - 1) / tiles));
        if (ctx_cap > kCandCap)
            DSA_TRY(launch(score_kernel<kPromptG, kModeMax>, dim3(tiles, ny1), kScoreWarps * 32,
                           sizeof(ScoreSmem<kPromptG, kModeMax>), s, pdl, score_args(L, rows, rows_cap, 8, 1, 8, 8 * ny1)));
        DSA_TRY(launch(lk_kernel, dim3(rows_cap), kLkThreads, 0, s, pdl, p_args(L, rows, rows_cap, 0)));
        mark(L, mk, s);
        const int rounds = ctx_cap > kCandCap ? kRounds : 1;   // rows of at most kCandCap keys finish in one
        for (int rd = 0; rd < rounds; ++rd) {
            const int ny = rd == 0 ? ny1 : ny2;
            DSA_TRY(launch(score_kernel<kPromptG, kModeFilter>, dim3(tiles, ny), kScoreWarps * 32,
                           sizeof(ScoreSmem<kPromptG, kModeFilter>), s, pdl,
                           score_args(L, rows, rows_cap, 8, 1, 8, 8 * ny)));
            if (rd == 0) mark(L, mk, s);
            DSA_TRY(launch(ycut_kernel, dim3(std::min(rows_cap, nsm)), kSelThreads, sizeof(SelSmem), s, pdl,
                           p_args(L, rows, rows_cap, rd)));
        }
        mark(L, mk, s);
    }
    // Few rows: one CTA per group keeps the SMs busy (needs the split scratch); same bits either way. att8 has one form.
    return attend(L, rows, rows_cap, ctx_cap, prompt_split(L, rows_cap), s, pdl, mk);
}

cudaError_t index_norm(const uint16_t* x, int ld_x, const uint16_t* w, const uint16_t* b, uint16_t* out, int ld_out,
                       int rows, cudaStream_t s, bool pdl) {
    if (rows <= 0) return cudaSuccess;
    return launch(index_norm_kernel, dim3(rows), 256, 0, s, pdl, x, ld_x, w, b, out, ld_out);
}

namespace {
// Thread = one pair of codes (all 65,536) for every scale 2^k, k = -140 .. 20: the attend's decode of a piece of that
// pair four times against e4m3x2_bf16x2. counts[0]: registers that differ; counts[1]: pairs x scales on the fast path.
__global__ void kv8_decode_check_kernel(uint32_t* counts) {
    const uint32_t c2 = blockIdx.x * blockDim.x + threadIdx.x, wv = c2 | (c2 << 16);
    const uint4 w = make_uint4(wv, wv, wv, wv);
    uint32_t bad = 0, fast = 0;
    for (int k = -140; k <= 20; ++k) {
        const float s = ldexpf(1.0f, k);
        uint32_t o[8];
        e4m3x16_bf16(w, s, o);
        const uint32_t ref = e4m3x2_bf16x2(c2, s);
        for (int i = 0; i < 8; ++i) bad += o[i] != ref;
        const uint32_t u = __float_as_uint(s);
        fast += u - (10u << 23) <= (124u << 23) && ((c2 & 0x7Fu) != 0x7Fu) && ((c2 & 0x7F00u) != 0x7F00u);
    }
    atomicAdd(&counts[0], bad);
    atomicAdd(&counts[1], fast);
}
}  // namespace

cudaError_t kv8_decode_check(uint32_t* counts, cudaStream_t s) {
    if (const cudaError_t e = cudaMemsetAsync(counts, 0, 8, s); e != cudaSuccess) return e;
    kv8_decode_check_kernel<<<256, 256, 0, s>>>(counts);
    return cudaGetLastError();
}

}   // namespace fp4::dsa
