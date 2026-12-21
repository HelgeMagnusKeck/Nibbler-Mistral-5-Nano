// moe_sparse.cu - option moe_sparse (moe_sparse.h): the unit-major w2 layout made at load and its products.
// Decode reads only the hidden units an item's pairs use: an item is (column tile, chain of 32-unit blocks), its CTA
// walks the set bits of the pairs' non-zero mask, one 4-byte code word per unit and thread, and the 8 chains meet in a
// fixed tree. Prompt chunks run dense tensor-core tiles straight from the unit-major codes: f16 on f16 h, or FP4 on A4 h.
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdlib>

#include "src/kern/prod/ctalog.cuh"
#include "src/kern/prod/place.cuh"
#include "src/kern/prod/ptx.cuh"
#include "src/load/fragment.h"
#include "src/nano/dims.h"
#include "src/nano/moe_prompt.h"
#include "src/nano/moe_sparse.h"
#include "src/nano/moe_sparse.cuh"
#include "src/nano/pdl.cuh"

namespace fp4::nano::k {

namespace {

using namespace sparse;

// ------------------------------------------------------------------------------------------------ layout (load)

__global__ void __launch_bounds__(256) units_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ codes,
                                                    uint8_t* __restrict__ scales, int e0) {
    const int i = blockIdx.y;
    const uint8_t* sc = src + static_cast<size_t>(i) * (kExpertMatCodes + kExpertMatScales);
    const uint8_t* ss = sc + kExpertMatCodes;
    uint8_t* dc = codes + static_cast<size_t>(e0 + i) * kExpertCodes + kExpertMatCodes;
    uint8_t* ds = scales + static_cast<size_t>(e0 + i) * kExpertScales + kExpertMatScales;
    constexpr uint32_t K = kExpertHidden;
    for (uint32_t d = blockIdx.x * blockDim.x + threadIdx.x; d < kExpertMatCodes; d += gridDim.x * blockDim.x) {
        const uint32_t j = d / kUnitBytes, rb = d % kUnitBytes, cb = j >> 1;
        uint32_t out = 0;
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t r = 2 * rb + h;
            const uint8_t byte = sc[load::frag_code_word(r, cb & ~3u, K) + (cb & 3u)];
            const uint32_t nib = (j & 1) ? byte >> 4 : byte & 15u;
            out |= nib << (4 * h);
        }
        dc[d] = static_cast<uint8_t>(out);
    }
    for (uint32_t d = blockIdx.x * blockDim.x + threadIdx.x; d < static_cast<uint32_t>(kUnitScales); d += gridDim.x * blockDim.x) {
        const uint32_t b = d / kLatent, r = d % kLatent;
        ds[d] = ss[load::frag_scale_byte(r, 2 * b, K)];
    }
}

// ------------------------------------------------------------------------------------------------ product

struct SparseArgs {
    const uint8_t* codes;
    const uint8_t* scales;
    const float* scale2;
    const ExpertTile* qt;
    const int* nq;
    const int32_t* spair;
    const uint16_t* h;
    void* y;   // decode: f32 parts [pair][8][768] (times scale2); prompt: bf16 [pair][768]
};


// Decode: an item is (column tile q, chain c), a CTA of 96 threads; the chain's 16 scale blocks (12 KB) go to shared
// memory once per item; parts[pair][c][768] = scale2 x the chain's sum.
__global__ void __launch_bounds__(kLane, 6) sparse_dec_kernel(SparseArgs a) {
    FP4_CTA_MARK(1);
    pdl_begin();
    FP4_CTA_WAITED();
    __shared__ __align__(16) uint16_t sh[kDecNP][kChainUnits];
    __shared__ __align__(16) uint8_t ssc[kChainBlocks * kLatent];
    __shared__ uint32_t mask[kChainBlocks];
    const int li = threadIdx.x, o0 = 8 * li;
    const int items = *a.nq * kGroups;
    for (int item = blockIdx.x; item < items; item += gridDim.x) {
        const int q = item / kGroups, c = item - q * kGroups;
        const ExpertTile t = a.qt[q];
        const int ncols = min(t.nend - t.n0, kGroupCols);
        const uint8_t* wc = a.codes + static_cast<size_t>(t.e) * kExpertCodes + kExpertMatCodes;
        const uint8_t* ws = a.scales + static_cast<size_t>(t.e) * kExpertScales + kExpertMatScales;
        const float s2 = a.scale2[2 * t.e + 1];
        __syncthreads();   // the previous item is done with ssc
        for (int x = li; x < kChainBlocks * kLatent / 16; x += kLane) {   // 768 pieces of 16 bytes, 8 per thread
            const int i = x / (kLatent / 16), r = x - i * (kLatent / 16);
            reinterpret_cast<uint4*>(ssc)[x] = __ldg(reinterpret_cast<const uint4*>(ws + static_cast<size_t>(c + kGroups * i) * kLatent) + r);
        }
        for (int c0 = 0; c0 < ncols; c0 += kDecNP) {
            const int np = min(kDecNP, ncols - c0);
            __syncthreads();   // sh and mask are free, ssc is written
            load_h<kDecNP>(a.h, t.base + t.n0 + c0, np, c, li, sh, mask);
            __syncthreads();
            float acc[kDecNP][8] = {};
            chain<kDecNP, true>(wc, ws, ssc, mask, sh, c, o0, np, acc);
            for (int p = 0; p < np; ++p) {
                float* o = static_cast<float*>(a.y) + (static_cast<size_t>(a.spair[t.base + t.n0 + c0 + p]) * kGroups + c) * kLatent + o0;
                float4 v0, v1;
                v0.x = acc[p][0] * s2, v0.y = acc[p][1] * s2, v0.z = acc[p][2] * s2, v0.w = acc[p][3] * s2;
                v1.x = acc[p][4] * s2, v1.y = acc[p][5] * s2, v1.z = acc[p][6] * s2, v1.w = acc[p][7] * s2;
                reinterpret_cast<float4*>(o)[0] = v0;
                reinterpret_cast<float4*>(o)[1] = v1;
            }
        }
    }
}

// fy[pair][r] = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7)) of the parts.
__global__ void __launch_bounds__(256) parts_kernel(const float* __restrict__ parts, float* __restrict__ y, int npairs) {
    FP4_CTA_MARK(2);
    pdl_begin();
    FP4_CTA_WAITED();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= npairs * kLatent) return;
    const int p = i / kLatent, r = i - p * kLatent;
    const float* s = parts + static_cast<size_t>(p) * kGroups * kLatent + r;
    float g[kGroups];
#pragma unroll
    for (int k = 0; k < kGroups; ++k) g[k] = s[k * kLatent];
    y[i] = ((g[0] + g[1]) + (g[2] + g[3])) + ((g[4] + g[5]) + (g[6] + g[7]));
}

// Prompt: dense tensor-core tiles over the unit-major layout (a chunk's column tiles use most units, so skipping
// zeros does not pay there). An item is (column tile, slice of 256 outputs), a CTA of 8 warps, 32 outputs each; K steps
// of 32 units (one scale block): h [32 pairs][32] f16, the slice's codes [32 units][128 bytes] and its 256 scales by
// cp.async into 4 stages. The B fragments come straight from the codes: lane group g of warp w holds outputs
// w 32 + 4 g .. + 3 (one 16-bit word per unit), output w 32 + 4 g + j as column g of n-tile j; e2m1 x e4m3 is exact
// in f16. y = bf16(sum x scale2) by pair through shared memory.
constexpr int kMN = 256;
constexpr int kMSlices = kLatent / kMN;          // 3
constexpr int kMThreads = 256;
constexpr int kMStages = 4;
constexpr int kAPitch = 80;                      // bytes per h row: 32 f16 + 16 (no bank conflicts in ldmatrix)
constexpr int kCPitch = kMN / 2 + 16;            // 144 bytes per unit row
constexpr int kStageA = 32 * kAPitch;            // 2,560
constexpr int kStageC = 32 * kCPitch;            // 4,608
constexpr int kStage = kStageA + kStageC + kMN;  // 7,424
constexpr int kOutPitch = kMN + 8;               // bf16 per output row in the epilogue
static_assert(32 * kOutPitch * 2 <= kMStages * kStage);

__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }

// B fragments of 4 n-tiles for K pair (unit a, unit b): low half the lower unit.
__device__ __forceinline__ void bpair(uint32_t a, uint32_t b, const uint32_t (&sc)[4], uint32_t (&o)[4]) {
    const uint32_t c02 = (a & 0x0F0Fu) | ((b << 4) & 0xF0F0u);   // bytes: outputs 0, 2
    const uint32_t c13 = ((a >> 4) & 0x0F0Fu) | (b & 0xF0F0u);   // outputs 1, 3
    o[0] = kern::ptx::hmul2(kern::ptx::e2m1x2_to_f16x2(c02), sc[0]);
    o[1] = kern::ptx::hmul2(kern::ptx::e2m1x2_to_f16x2(c13), sc[1]);
    o[2] = kern::ptx::hmul2(kern::ptx::e2m1x2_to_f16x2(c02 >> 8), sc[2]);
    o[3] = kern::ptx::hmul2(kern::ptx::e2m1x2_to_f16x2(c13 >> 8), sc[3]);
}

__global__ void __launch_bounds__(kMThreads) units_mma_kernel(SparseArgs a) {
    __shared__ __align__(16) uint8_t sm[kMStages * kStage];
    const int q = blockIdx.x / kMSlices, sl = blockIdx.x - q * kMSlices;
    if (q >= *a.nq) return;
    const ExpertTile t = a.qt[q];
    const int ncols = min(t.nend - t.n0, kGroupCols);
    const uint8_t* wc = a.codes + static_cast<size_t>(t.e) * kExpertCodes + kExpertMatCodes + sl * (kMN / 2);
    const uint8_t* ws = a.scales + static_cast<size_t>(t.e) * kExpertScales + kExpertMatScales + sl * kMN;
    const float s2 = a.scale2[2 * t.e + 1];
    const int tid = threadIdx.x;
    const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(sm));
    // copies of one stage: codes piece tid (unit tid / 8), h piece tid (row tid / 4) for tid < 128, scales tid < 16
    const int cu = tid >> 3, cpc = tid & 7, hr = (tid >> 2) & 31, hpc = tid & 3;
    const uint8_t* csrc = wc + static_cast<size_t>(cu) * kUnitBytes + 16 * cpc;
    const uint8_t* hsrc = reinterpret_cast<const uint8_t*>(a.h + static_cast<size_t>(t.base + t.n0 + min(hr, ncols - 1)) * kExpertHidden) + 16 * hpc;
    const bool hok = hr < ncols;
    auto issue = [&](int ks, int st) {
        const uint32_t b = sbase + st * kStage;
        cp16(b + kStageA + cu * kCPitch + 16 * cpc, csrc + static_cast<size_t>(ks) * 32 * kUnitBytes, true);
        if (tid < 128) cp16(b + hr * kAPitch + 16 * hpc, hsrc + 64 * ks, hok);
        if (tid < 16) cp16(b + kStageA + kStageC + 16 * tid, ws + static_cast<size_t>(ks) * kLatent + 16 * tid, true);
    };
#pragma unroll
    for (int st = 0; st < kMStages - 1; ++st) {
        issue(st, st);
        cp_commit();
    }
    const int w = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const bool two = ncols > 16;
    float acc[2][4][4] = {};
    constexpr int kSteps = kExpertHidden / 32;
    for (int ks = 0; ks < kSteps; ++ks) {
        cp_wait<kMStages - 2>();
        __syncthreads();
        if (ks + kMStages - 1 < kSteps) issue(ks + kMStages - 1, (ks + kMStages - 1) % kMStages);
        cp_commit();
        const uint8_t* p = sm + (ks % kMStages) * kStage;
        const uint32_t ps = sbase + (ks % kMStages) * kStage;
        const uint32_t s4 = *reinterpret_cast<const uint32_t*>(p + kStageA + kStageC + 32 * w + 4 * g);
        const uint32_t d01 = kern::ptx::e4m3x2_to_f16x2(s4), d23 = kern::ptx::e4m3x2_to_f16x2(s4 >> 16);
        const uint32_t sc[4] = {__byte_perm(d01, 0, 0x1010), __byte_perm(d01, 0, 0x3232), __byte_perm(d23, 0, 0x1010), __byte_perm(d23, 0, 0x3232)};
        const uint8_t* cb = p + kStageA + 16 * w + 2 * g;
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int k0 = 16 * kh + 2 * tq;
            const uint32_t u0 = *reinterpret_cast<const uint16_t*>(cb + k0 * kCPitch);
            const uint32_t u1 = *reinterpret_cast<const uint16_t*>(cb + (k0 + 1) * kCPitch);
            const uint32_t u8 = *reinterpret_cast<const uint16_t*>(cb + (k0 + 8) * kCPitch);
            const uint32_t u9 = *reinterpret_cast<const uint16_t*>(cb + (k0 + 9) * kCPitch);
            uint32_t b0[4], b1[4];
            bpair(u0, u1, sc, b0);
            bpair(u8, u9, sc, b1);
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                if (mt == 1 && !two) break;
                uint32_t af[4];
                const uint32_t ad = ps + (16 * mt + (lane & 15)) * kAPitch + (16 * kh + 8 * (lane >> 4)) * 2;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3])
                             : "r"(ad));
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t bf[2] = {b0[j], b1[j]};
                    kern::ptx::mma_f16(acc[mt][j], af, bf);
                }
            }
        }
    }
    cp_wait<0>();
    __syncthreads();
    auto* out = reinterpret_cast<__nv_bfloat16*>(sm);   // [32][kOutPitch]
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                const int m = 16 * mt + g + 8 * (x >> 1), col = 32 * w + 4 * (2 * tq + (x & 1)) + j;
                out[m * kOutPitch + col] = __float2bfloat16_rn(acc[mt][j][x] * s2);
            }
    __syncthreads();
    for (int i = tid; i < ncols * (kMN / 8); i += kMThreads) {
        const int m = i / (kMN / 8), pc = i - m * (kMN / 8);
        const uint4 v = *reinterpret_cast<const uint4*>(out + m * kOutPitch + 8 * pc);
        *reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(a.y) + static_cast<size_t>(a.spair[t.base + t.n0 + m]) * kLatent + sl * kMN + 8 * pc) = v;
    }
}

// Decode, form 1 (the default): an item is (slot q, chain c), one pair per CTA, so an expert that several rows chose
// spreads over several CTAs at once (their common scale and code lines meet in L2) instead of one CTA walking its pairs
// 4 at a time. The slot's expert, pair and h load together (h is by slot, so its address needs no table); the thread's
// own scale bytes go to shared memory by cp.async and are waited for only after the first code words are in flight;
// the non-zero units become an ascending list; the sums take f16 weights and FHFMA (chain_h16). The same bits per
// pair as sparse_dec_kernel.
struct Dec1Args {
    const uint8_t* codes;
    const uint8_t* scales;
    const float* scale2;
    const int32_t* sexp;
    const int32_t* spair;
    const uint16_t* h;
    float* parts;
    int items;   // 8 x pairs
};

__global__ void __launch_bounds__(kLane, 6) sparse_dec1_kernel(Dec1Args a) {
    FP4_CTA_MARK(1);
    pdl_begin();
    FP4_CTA_WAITED();
    __shared__ __align__(16) uint16_t sh[kChainUnits];
    __shared__ __align__(16) uint8_t ssc[kChainBlocks * kLatent];   // thread li's bytes: block i at i 768 + 8 li
    __shared__ uint32_t mask[kChainBlocks];
    __shared__ uint16_t list[kChainUnits];
    const int li = threadIdx.x, o0 = 8 * li;
    const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(ssc)) + o0;
    for (int item = blockIdx.x; item < a.items; item += gridDim.x) {
        const int q = item / kGroups, c = item - q * kGroups;
        const int e = __ldg(a.sexp + q), pair = __ldg(a.spair + q);
        const float s2 = __ldg(a.scale2 + 2 * e + 1);
        const int i = li >> 2, quarter = li & 3;   // h: 64 threads, 8 units of chain block i each
        uint4 v{};
        if (li < 64) v = *reinterpret_cast<const uint4*>(a.h + static_cast<size_t>(q) * kExpertHidden + 32 * (c + kGroups * i) + 8 * quarter);
        const uint8_t* ws = a.scales + static_cast<size_t>(e) * kExpertScales + kExpertMatScales + static_cast<size_t>(c) * kLatent + o0;
#pragma unroll
        for (int b = 0; b < kChainBlocks; ++b)
            asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(sbase + b * kLatent), "l"(ws + static_cast<size_t>(b) * kGroups * kLatent) : "memory");
        cp_commit();
        __syncthreads();   // the previous item is done with sh, mask and list
        if (li < 64) {
            *reinterpret_cast<uint4*>(&sh[32 * i + 8 * quarter]) = v;
            const uint32_t w[4] = {v.x, v.y, v.z, v.w};
            uint32_t bits = 0;
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                bits |= ((w[x] & 0x7fffu) ? 1u : 0u) << (2 * x);
                bits |= ((w[x] & 0x7fff0000u) ? 1u : 0u) << (2 * x + 1);
            }
            bits <<= 8 * quarter;
            bits |= __shfl_xor_sync(0xffffffffu, bits, 1);   // the 4 lanes of a block are neighbours in one warp
            bits |= __shfl_xor_sync(0xffffffffu, bits, 2);
            if (quarter == 0) mask[i] = bits;
        }
        __syncthreads();
        const int n = compact_global(mask, list, li, c);
        __syncthreads();
        float acc[8] = {};
        chain_h16(a.codes + static_cast<size_t>(e) * kExpertCodes + kExpertMatCodes, ssc, list, n, sh, o0, acc);
        float* o = a.parts + (static_cast<size_t>(pair) * kGroups + c) * kLatent + o0;
        reinterpret_cast<float4*>(o)[0] = make_float4(acc[0] * s2, acc[1] * s2, acc[2] * s2, acc[3] * s2);
        reinterpret_cast<float4*>(o)[1] = make_float4(acc[4] * s2, acc[5] * s2, acc[6] * s2, acc[7] * s2);
    }
}

// Prompt chunks with prompt_moe4: A4 h rows (moe_prompt.h: two NVFP4 terms, unit kA4UnitH) against the unit-major
// codes on kind::mxf4nvf4, the orientation of the fused A4 kernel (weights = A rows = outputs, h = B columns = pairs).
// An item is (column tile, slice of 256 outputs), a CTA of 4 warps with 64 outputs each (4 m16 tiles) x 32 pairs
// (4 n8 tiles); K steps of 64 units, 3 stages by cp.async: the slice's codes [64 units][128 bytes], h [32][64 bytes],
// the weights' 2 scale blocks [2][256] and h's scale words [32][8]. A fragments: lane (g, t) loads one 4-byte word
// (outputs 64 w + 8 g .. + 7) of each of its 16 units (8 t .. 8 t + 7 and 32 + 8 t ..) and transposes the 8 x 8
// nibbles in registers; output 64 w + 8 g + i is row g + 8 (i & 1) of m16 tile i / 2, so the thread's 8 outputs of a
// pair are one 16-byte store. The h fragments and scales are FusedA4T's (one 16-byte load per column and step). Per
// output and pair the same mma sequence as the fused kernel's w2 jobs (steps ascending, term 0 then term 1, one
// accumulator), so the same sums.
constexpr int kQN = 256;                          // outputs per CTA
constexpr int kQSlices = kLatent / kQN;           // 3
constexpr int kQThreads = 128;
constexpr int kQStages = 3;                       // 3 CTAs per SM: 3.2-4.3 % faster than 4 stages (2 CTAs)
constexpr int kQSteps = kExpertHidden / 64;       // 64
constexpr int kQC = 64 * (kQN / 2);               // codes: 8,192 bytes (unit u's chunk c at u 128 + 16 (c ^ 2 ((u / 8) & 3)))
constexpr int kQH = kQC;                          // h: 32 rows x 64 bytes
constexpr int kQWS = kQH + kGroupCols * 64;       // weight scales: 2 blocks x 256
constexpr int kQHS = kQWS + 2 * kQN;              // h scales: 32 rows x 8 bytes (term 0 word, term 1 word)
constexpr int kQStage = kQHS + kGroupCols * 8;    // 11,008
static_assert(kQStage % 16 == 0 && kQStages * kQStage <= 48 * 1024);

__device__ __forceinline__ void cp8(uint32_t dst, const void* src, bool ok) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" ::"r"(dst), "l"(src), "r"(ok ? 8 : 0) : "memory");
}
__device__ __forceinline__ void mma_fp4(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
    asm("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}
// 8 code words of units 2k (w[2k]) and 2k + 1 (w[2k + 1]), each outputs 0..7 in nibbles 0..7 -> r[i] = output i's
// 8 units in nibbles 0..7.
__device__ __forceinline__ void transpose8(const uint32_t (&w)[8], uint32_t (&r)[8]) {
    uint32_t te[4], to[4];   // bytes b of the even / odd units: te[b] byte k = unit 2k's byte b (outputs 2b, 2b + 1)
    {
        const uint32_t x0 = __byte_perm(w[0], w[2], 0x5140), x1 = __byte_perm(w[0], w[2], 0x7362);
        const uint32_t y0 = __byte_perm(w[4], w[6], 0x5140), y1 = __byte_perm(w[4], w[6], 0x7362);
        te[0] = __byte_perm(x0, y0, 0x5410), te[1] = __byte_perm(x0, y0, 0x7632);
        te[2] = __byte_perm(x1, y1, 0x5410), te[3] = __byte_perm(x1, y1, 0x7632);
    }
    {
        const uint32_t x0 = __byte_perm(w[1], w[3], 0x5140), x1 = __byte_perm(w[1], w[3], 0x7362);
        const uint32_t y0 = __byte_perm(w[5], w[7], 0x5140), y1 = __byte_perm(w[5], w[7], 0x7362);
        to[0] = __byte_perm(x0, y0, 0x5410), to[1] = __byte_perm(x0, y0, 0x7632);
        to[2] = __byte_perm(x1, y1, 0x5410), to[3] = __byte_perm(x1, y1, 0x7632);
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        r[2 * b] = (te[b] & 0x0F0F0F0Fu) | ((to[b] << 4) & 0xF0F0F0F0u);
        r[2 * b + 1] = ((te[b] >> 4) & 0x0F0F0F0Fu) | (to[b] & 0xF0F0F0F0u);
    }
}

struct A4Args {
    const uint8_t* codes;
    const uint8_t* scales;
    const float* scale2;
    const ExpertTile* qt;
    const int* nq;
    const int32_t* spair;
    const uint8_t* hq;
    uint16_t* y;
};

__global__ void __launch_bounds__(kQThreads, 3) units_a4_kernel(A4Args a) {
    __shared__ __align__(16) uint8_t sm[kQStages * kQStage];
    const int q = blockIdx.x / kQSlices, sl = blockIdx.x - q * kQSlices;
    if (q >= *a.nq) return;
    const ExpertTile t = a.qt[q];
    const int ncols = min(t.nend - t.n0, kGroupCols);
    const uint8_t* wc = a.codes + static_cast<size_t>(t.e) * kExpertCodes + kExpertMatCodes + sl * (kQN / 2);
    const uint8_t* ws = a.scales + static_cast<size_t>(t.e) * kExpertScales + kExpertMatScales + sl * kQN;
    const int tid = threadIdx.x;
    const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(sm));
    // Copies of one stage. Codes: pieces tid + 128 j (unit tid / 8 + 16 j, chunk tid % 8). h: row tid / 4, chunk tid % 4.
    // Weight scales: tid < 32 (block tid / 16, chunk tid % 16). h scales: 32 <= tid < 64 (row tid - 32).
    const int cu = tid >> 3, cc = tid & 7;
    uint32_t cdst[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int u = cu + 16 * j;
        cdst[j] = u * (kQN / 2) + 16 * (cc ^ (2 * ((u >> 3) & 3)));
    }
    const uint8_t* csrc = wc + static_cast<size_t>(cu) * kUnitBytes + 16 * cc;
    const int hr = tid >> 2, hc = tid & 3;
    const uint8_t* hsrc = a.hq + static_cast<size_t>(t.base + t.n0 + min(hr, ncols - 1)) * kA4H + 16 * hc;
    const bool hok = hr < ncols;
    const int sr = tid - 32;
    const bool sok = sr >= 0 && sr < ncols;
    const uint8_t* ssrc = a.hq + static_cast<size_t>(t.base + t.n0 + min(max(sr, 0), ncols - 1)) * kA4H + kExpertHidden;
    auto issue = [&](int ks, int st) {
        const uint32_t b = sbase + st * kQStage;
#pragma unroll
        for (int j = 0; j < 4; ++j) cp16(b + cdst[j], csrc + (static_cast<size_t>(64 * ks) + 16 * j) * kUnitBytes, true);
        cp16(b + kQH + hr * 64 + 16 * hc, hsrc + 64 * ks, hok);
        if (tid < 32) cp16(b + kQWS + 16 * tid, ws + static_cast<size_t>(2 * ks + (tid >> 4)) * kLatent + 16 * (tid & 15), true);
        else if (tid < 64) cp8(b + kQHS + 8 * sr, ssrc + (ks >> 2) * 32 + (ks & 3) * 8, sok);
    };
#pragma unroll
    for (int st = 0; st < kQStages - 1; ++st) {
        issue(st, st);
        cp_commit();
    }
    const int w = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const int nt = (ncols + 7) >> 3;   // n8 tiles with pairs
    // this lane's code words: unit 8 tq + c (+ 32) at coff + (8 tq + c) 128 (the chunk's swizzle is 2 tq for all 16)
    const uint32_t coff = 16 * ((2 * w + (g >> 2)) ^ (2 * tq)) + 4 * (g & 3);
    // A scales: row g (lane tq 0) = output 8 g + 2 mi, row g + 8 (tq 1) = + 1: byte (2 mi + (tq & 1)) of the 8 per block
    const uint32_t b0 = tq & 1, b1 = 2 + (tq & 1);
    const uint32_t sel0 = b0 | (b0 << 4) | ((b0 + 4) << 8) | ((b0 + 4) << 12);
    const uint32_t sel1 = b1 | (b1 << 4) | ((b1 + 4) << 8) | ((b1 + 4) << 12);
    float acc[4][4][4] = {};
    for (int ks = 0; ks < kQSteps; ++ks) {
        cp_wait<kQStages - 2>();
        __syncthreads();
        if (ks + kQStages - 1 < kQSteps) issue(ks + kQStages - 1, (ks + kQStages - 1) % kQStages);
        cp_commit();
        const uint8_t* p = sm + (ks % kQStages) * kQStage;
        uint32_t lo[8], hi[8], rl[8], rh[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            lo[c] = *reinterpret_cast<const uint32_t*>(p + coff + (8 * tq + c) * (kQN / 2));
            hi[c] = *reinterpret_cast<const uint32_t*>(p + coff + (32 + 8 * tq + c) * (kQN / 2));
        }
        const uint2 s0 = *reinterpret_cast<const uint2*>(p + kQWS + 64 * w + 8 * g);
        const uint2 s1 = *reinterpret_cast<const uint2*>(p + kQWS + kQN + 64 * w + 8 * g);
        const uint32_t sfa[4] = {__byte_perm(s0.x, s1.x, sel0), __byte_perm(s0.x, s1.x, sel1), __byte_perm(s0.y, s1.y, sel0),
                                 __byte_perm(s0.y, s1.y, sel1)};
        uint4 xv[4];
        uint2 hv[4];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            xv[ni] = *reinterpret_cast<const uint4*>(p + kQH + (8 * ni + g) * 64 + 16 * tq);
            hv[ni] = *reinterpret_cast<const uint2*>(p + kQHS + (8 * ni + g) * 8);
        }
        transpose8(lo, rl);
        transpose8(hi, rh);
#pragma unroll
        for (int term = 0; term < 2; ++term)
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const uint32_t af[4] = {rl[2 * mi], rl[2 * mi + 1], rh[2 * mi], rh[2 * mi + 1]};
#pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    if (ni < nt)
                        mma_fp4(acc[mi][ni], af, term ? xv[ni].z : xv[ni].x, term ? xv[ni].w : xv[ni].y, sfa[mi],
                                term ? hv[ni].y : hv[ni].x);
            }
    }
    cp_wait<0>();
    const float s = __fmul_rn(a.scale2[2 * t.e + 1], kA4UnitH);
#pragma unroll
    for (int ni = 0; ni < 4; ++ni)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int c = 8 * ni + 2 * tq + e;
            if (c >= ncols) continue;
            uint32_t v[4];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
                v[mi] = kern::ptx::pack_bf16(__fmul_rn(acc[mi][ni][e], s), __fmul_rn(acc[mi][ni][2 + e], s));
            *reinterpret_cast<uint4*>(a.y + static_cast<size_t>(a.spair[t.base + t.n0 + c]) * kLatent + sl * kQN + 64 * w + 8 * g) =
                make_uint4(v[0], v[1], v[2], v[3]);
        }
}

constexpr int kSMs = 48;

int g_form = -1;   // experts_w2_set_form
int form_now() {
    static const int env = [] {
        const char* v = std::getenv("NIBBLER_NANO_W2DEC");
        return v && *v ? std::atoi(v) : 1;
    }();
    return g_form >= 0 ? g_form : env;
}

template <class K>
int per_sm(K kernel) {
    int v = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kernel, kLane, 0) != cudaSuccess || v < 1) v = 1;
    return v;
}

}  // namespace

void experts_w2_set_form(int f) { g_form = f; }
int experts_w2_form() { return form_now(); }

cudaError_t experts_w2_to_units(uint8_t* codes, uint8_t* scales, int n, uint8_t* scratch, int batch, cudaStream_t s) {
    const size_t pitch = kExpertMatCodes + kExpertMatScales;
    for (int e0 = 0; e0 < n; e0 += batch) {
        const int nb = std::min(batch, n - e0);
        cudaError_t e = cudaMemcpy2DAsync(scratch, pitch, codes + static_cast<size_t>(e0) * kExpertCodes + kExpertMatCodes, kExpertCodes,
                                          kExpertMatCodes, static_cast<size_t>(nb), cudaMemcpyDeviceToDevice, s);
        if (e == cudaSuccess)
            e = cudaMemcpy2DAsync(scratch + kExpertMatCodes, pitch, scales + static_cast<size_t>(e0) * kExpertScales + kExpertMatScales,
                                  kExpertScales, kExpertMatScales, static_cast<size_t>(nb), cudaMemcpyDeviceToDevice, s);
        if (e != cudaSuccess) return e;
        units_kernel<<<dim3(64, static_cast<unsigned>(nb)), 256, 0, s>>>(scratch, codes, scales, e0);
        if ((e = cudaGetLastError()) != cudaSuccess) return e;
    }
    return cudaSuccess;
}

cudaError_t experts_w2_sparse_parts(const ExpertSet& e, const MoeGroup& g, int npairs, const uint16_t* h, float* parts, cudaStream_t s) {
    if (npairs <= 0) return cudaSuccess;
    if (form_now() == 0) {   // the grouping's column tiles are at most npairs
        const SparseArgs a{e.codes, e.scales, e.scale2, g.qt, g.nq, g.spair, h, parts};
        static const int per = per_sm(sparse_dec_kernel);
        const int grid = std::min(npairs * kGroups, 2 * kSMs * per);
        go(sparse_dec_kernel, grid, kLane, kern::place::smem(sparse_dec_kernel, grid, kLane, 0, kern::place::sparse(), s), s, a);
        return cudaGetLastError();
    }
    const Dec1Args a{e.codes, e.scales, e.scale2, g.sexp, g.spair, h, parts, npairs * kGroups};
    static const int per = per_sm(sparse_dec1_kernel);
    const int grid = std::min(a.items, 2 * kSMs * per);
    go(sparse_dec1_kernel, grid, kLane, kern::place::smem(sparse_dec1_kernel, grid, kLane, 0, kern::place::sparse(), s), s, a);
    return cudaGetLastError();
}

void experts_w2_place_warm() {
    kern::place::warm(sparse_dec_kernel, kLane, 0, kern::place::sparse());
    kern::place::warm(sparse_dec1_kernel, kLane, 0, kern::place::sparse());
    kern::place::warm(parts_kernel, 256, 0, kern::place::sparse());
}

cudaError_t experts_w2_parts_sum(const float* parts, float* y, int npairs, cudaStream_t s) {
    if (npairs <= 0) return cudaSuccess;
    const int grid = (npairs * kLatent + 255) / 256;
    go(parts_kernel, grid, 256, kern::place::smem(parts_kernel, grid, 256, 0, kern::place::sparse(), s), s, parts, y, npairs);
    return cudaGetLastError();
}

cudaError_t experts_w2_units16(const ExpertSet& e, const MoeGroup& g, int max_tiles, const uint16_t* h, uint16_t* y16, cudaStream_t s) {
    if (max_tiles <= 0) return cudaSuccess;
    const SparseArgs a{e.codes, e.scales, e.scale2, g.qt, g.nq, g.spair, h, y16};
    units_mma_kernel<<<max_tiles * kMSlices, kMThreads, 0, s>>>(a);
    return cudaGetLastError();
}

cudaError_t experts_w2_units_a4(const ExpertSet& e, const MoeGroup& g, int max_tiles, const uint8_t* hq, uint16_t* y16, cudaStream_t s) {
    if (max_tiles <= 0) return cudaSuccess;
    const A4Args a{e.codes, e.scales, e.scale2, g.qt, g.nq, g.spair, hq, y16};
    units_a4_kernel<<<max_tiles * kQSlices, kQThreads, 0, s>>>(a);
    return cudaGetLastError();
}

}  // namespace fp4::nano::k

namespace fp4::ctalog {
FP4_CTALOG_SETTER(set_sparse, kSparse)
}  // namespace fp4::ctalog
