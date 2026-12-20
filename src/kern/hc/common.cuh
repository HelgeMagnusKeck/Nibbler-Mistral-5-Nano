// common.cuh - what the three hyper-connection read paths share (hc.cu: the M1 kernel, window.cu: windows of up to
// 32 rows, chunk.cu: prompt chunks): the work split that fixes the reduction orders, the per-value arithmetic and
// the launch helpers. Every path computes each row with exactly these functions (design A1, A5), so their bits agree.
#pragma once

#include "src/kern/hc/device.cuh"
#include "src/kern/hc/hc.h"

#include <cuda_fp16.h>

namespace fp4::hc::detail {

using namespace fp4::kdev;

constexpr int kWarps = kThreads / 32;
constexpr int kSegs = 3;   // K segments of W_down per 16-row tile: 16 tiles x 3 = 48 CTAs
__host__ __device__ __forceinline__ int seg_begin(int s) { return s == 0 ? 0 : s == 1 ? 43 : s == 2 ? 86 : 128; }
constexpr int kSegMax = 43 * 64;             // values of the longest K segment
constexpr int kStreamCtas = kCtas / 4;       // norm slices (CTAs of the M1 kernel) per stream
// Norm slice b (0..47): octets (8 values) [64 b / 3, 64 (b + 1) / 3), 21 or 22 of them, all inside stream b / 12.
__host__ __device__ __forceinline__ int slice_begin(int b) { return (64 * b) / 3; }
// Up quads (4 d values) of CTA b: [32 b / 3, 32 (b + 1) / 3), 10 or 11 of them.
__host__ __device__ __forceinline__ int quad_begin(int b) { return (32 * b) / 3; }

__device__ __forceinline__ float gain(uint32_t bits16) { return __fadd_rn(1.0f, bf(bits16)); }

// ---- The two weight formats (hc.h WFmt). Template flag E4 = kE4m3: the activations that meet the weights in an mma
// (xg, lo) are f16 instead of BF16, the weights decode exactly from E4M3 codes and a power-of-two scale.
constexpr size_t kE4Mat = (size_t)kRank * kWidth;   // elements of W_down and of W_up: the exponents start at this byte
constexpr size_t kE4Inj = (size_t)4 * kWidth;       // elements of the inject matrix
template <bool E4>
__device__ __forceinline__ uint32_t pack_x(float lo, float hi) {
    if constexpr (E4) {
        const __half2 h = __floats2half2_rn(lo, hi);
        return *reinterpret_cast<const uint32_t*>(&h);
    } else {
        return pack_bf16(lo, hi);
    }
}
template <bool E4>
__device__ __forceinline__ float x_lo(uint32_t w) {
    if constexpr (E4) return __half2float(__ushort_as_half((unsigned short)(w & 0xFFFFu)));
    else return bf_lo(w);
}
template <bool E4>
__device__ __forceinline__ float x_hi(uint32_t w) {
    if constexpr (E4) return __half2float(__ushort_as_half((unsigned short)(w >> 16)));
    else return bf_hi(w);
}
template <bool E4>
__device__ __forceinline__ float round_x(float v) {
    if constexpr (E4) return __half2float(__float2half_rn(v));
    else return round_bf16(v);
}
template <bool E4>
__device__ __forceinline__ uint16_t bits_x(float v) {
    if constexpr (E4) return __half_as_ushort(__float2half_rn(v));
    else {
        const __nv_bfloat16 h = __float2bfloat16_rn(v);
        return *reinterpret_cast<const uint16_t*>(&h);
    }
}
__device__ __forceinline__ void mma_f16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
template <bool E4>
__device__ __forceinline__ void mma_x(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    if constexpr (E4) mma_f16(d, a, b);
    else mma_bf16(d, a, b);
}
// mma_chunk (device.cuh) in either format: the same K slot order, the same accumulation order.
template <bool E4>
__device__ __forceinline__ void mma_chunk_x(float (&acc)[4], const uint4& a0, const uint4& a1, const uint4& b0,
                                            const uint4& b1, const uint32_t (&xw)[8]) {
    const uint32_t wa[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    const uint32_t wb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t A[4] = {wa[2 * i], wb[2 * i], wa[2 * i + 1], wb[2 * i + 1]};
        const uint32_t B[2] = {xw[2 * i], xw[2 * i + 1]};
        mma_x<E4>(acc, A, B);
    }
}
// E4M3 decode: two codes -> f16x2 (exact), times the block scale 2^(x - 15) as f16x2 (exact: every product is a
// multiple of 2^-24 with at most 4 significant bits and at most 448 * 2^7).
__device__ __forceinline__ uint32_t e4_scale2(uint32_t x) {
    const uint32_t h = x ? (x & 31u) << 10 : 0x0200u;   // 2^(x - 15) as f16; x = 0: the subnormal 2^-15
    return h | (h << 16);
}
__device__ __forceinline__ uint32_t e4_pair(uint32_t codes2, uint32_t scale2) {
    uint32_t h, d;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"((unsigned short)(codes2 & 0xFFFFu)));
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(h), "r"(scale2));
    return d;
}
// 16 codes (K positions 16 t .. 16 t + 15 of one row, byte order) with their exponent byte -> the two uint4 of f16
// pairs that mma_chunk takes for that row (a0: K + 0..7, a1: K + 8..15).
__device__ __forceinline__ void e4_dec16(const uint4& c, uint32_t x, uint4& w0, uint4& w1) {
    const uint32_t s = e4_scale2(x);
    w0 = make_uint4(e4_pair(c.x, s), e4_pair(c.x >> 16, s), e4_pair(c.y, s), e4_pair(c.y >> 16, s));
    w1 = make_uint4(e4_pair(c.z, s), e4_pair(c.z >> 16, s), e4_pair(c.w, s), e4_pair(c.w >> 16, s));
}
// Bytes of a matrix: `elems` elements in format E4 from element e0 (for prefetches and copies).
__host__ __device__ constexpr size_t wbytes(bool e4, size_t elems) { return e4 ? elems : 2 * elems; }
// L2 prefetch of [p, p + bytes) widened to 16-byte bounds (prefetch_l2 needs them).
__device__ __forceinline__ void prefetch_span(const void* p, size_t bytes) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p) & ~uintptr_t(15);
    const uintptr_t e = (reinterpret_cast<uintptr_t>(p) + bytes + 15) & ~uintptr_t(15);
    prefetch_l2(reinterpret_cast<const void*>(a), (uint32_t)(e - a));
}
// The four injection weights of one octet (flat index fi .. fi + 7) as f32 (exact in either format).
template <bool E4>
__device__ __forceinline__ void inject8(const uint16_t* inject, int fi, float (&w)[4][8]) {
    if constexpr (E4) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(inject);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint2 cv = __ldg(reinterpret_cast<const uint2*>(p + (size_t)c * kWidth + fi));
            const uint32_t s = e4_scale2(__ldg(p + kE4Inj + ((size_t)c * kWidth + fi) / 32));
            const uint32_t h[4] = {e4_pair(cv.x, s), e4_pair(cv.x >> 16, s), e4_pair(cv.y, s), e4_pair(cv.y >> 16, s)};
#pragma unroll
            for (int i = 0; i < 8; ++i) w[c][i] = (i & 1) ? x_hi<true>(h[i >> 1]) : x_lo<true>(h[i >> 1]);
        }
    } else {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint4 iv = __ldg(reinterpret_cast<const uint4*>(inject + (size_t)c * kWidth + fi));
            const uint32_t h[4] = {iv.x, iv.y, iv.z, iv.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) w[c][i] = (i & 1) ? bf_hi(h[i >> 1]) : bf_lo(h[i >> 1]);
        }
    }
}
// Prefetch of this slice's injection weights (octets [o0, o1)) into L2.
template <bool E4>
__device__ __forceinline__ void prefetch_inject(const uint16_t* inject, int c, int o0, int o1) {
    if constexpr (E4) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(inject);
        prefetch_span(p + (size_t)c * kWidth + 8 * o0, (size_t)(o1 - o0) * 8);
        prefetch_span(p + kE4Inj + ((size_t)c * kWidth + 8 * o0) / 32, (size_t)(o1 - o0) / 4 + 1);
    } else {
        prefetch_l2(inject + (size_t)c * kWidth + 8 * o0, (o1 - o0) * 16);
    }
}

__device__ __forceinline__ float warp_sum(float v) {
    // xor tree: every lane ends with the same bits (a + b == b + a), fixed for every call.
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// Embedding row of an id: embed_tokens, or the staged row of a virtual id (hc.h). Text ids: the same address as
// without staged rows.
__device__ __forceinline__ const uint16_t* embed_row(const Read& a, int id) {
    return id < kVocab ? a.emb + (size_t)id * kHidden : a.emb_x + (size_t)(id - kVocab) * kHidden;
}

// The streams before the norm, for 4 consecutive values at flat index i of row j (fold, embed or as is).
__device__ __forceinline__ float4 source4(const Read& a, int j, int i) {
    const int c = i / kHidden, d = i % kHidden;
    if (a.src == Source::kEmbed) {
        const uint2 e = *reinterpret_cast<const uint2*>(embed_row(a, a.ids[(size_t)j * a.ids_stride]) + d);
        return make_float4(bf_lo(e.x), bf_hi(e.x), bf_lo(e.y), bf_hi(e.y));
    }
    float4 r = ldcg4(a.R + (size_t)j * kWidth + i);
    if (a.src == Source::kFold) {
        const float w = ldcg(a.w_in + j * 4 + c);
        const float4 y = ldcg4(a.y + (size_t)j * kHidden + d);
        r = make_float4(__fmaf_rn(w, y.x, r.x), __fmaf_rn(w, y.y, r.y), __fmaf_rn(w, y.z, r.z), __fmaf_rn(w, y.w, r.w));
    }
    return r;
}

__device__ __forceinline__ float source1(const Read& a, int j, int c, int d) {
    if (a.src == Source::kEmbed) return bf(embed_row(a, a.ids[(size_t)j * a.ids_stride])[d]);
    const float r = ldcg(a.R + (size_t)j * kWidth + c * kHidden + d);
    return a.src == Source::kFold ? __fmaf_rn(ldcg(a.w_in + j * 4 + c), ldcg(a.y + (size_t)j * kHidden + d), r) : r;
}

// One lane's octet of a norm slice: x (8 values of the streams after the fold) -> xg = bf16(x gain) as 4 words,
// the fma chain of x^2 and the four injection chains on xg (README "Arithmetic" 2, 3, 5).
struct Octet {
    uint32_t xg[4];
    float ss, u[4];
};
template <bool E4>
__device__ __forceinline__ Octet octet(const float (&x)[8], const uint16_t* norm, const uint16_t* inject, int fi) {
    Octet o;
    const uint4 gv = __ldg(reinterpret_cast<const uint4*>(norm + fi));
    const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
#pragma unroll
    for (int i = 0; i < 8; i += 2)
        o.xg[i >> 1] = pack_x<E4>(__fmul_rn(x[i], gain(gw[i >> 1] & 0xFFFFu)), __fmul_rn(x[i + 1], gain(gw[i >> 1] >> 16)));
    o.ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) o.ss = __fmaf_rn(x[i], x[i], o.ss);
#pragma unroll
    for (int c = 0; c < 4; ++c) o.u[c] = 0.f;
    if (inject) {
        float w[4][8];
        inject8<E4>(inject, fi, w);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float xgv = (i & 1) ? x_hi<E4>(o.xg[i >> 1]) : x_lo<E4>(o.xg[i >> 1]);
#pragma unroll
            for (int c = 0; c < 4; ++c) o.u[c] = __fmaf_rn(w[c][i], xgv, o.u[c]);
        }
    }
    return o;
}

// rsqrt(mean square + eps) of one stream from its 12 slice partials, summed in slice order.
__device__ __forceinline__ float stream_scale(const float (&p)[kStreamCtas]) {
    float sum = p[0];
#pragma unroll
    for (int i = 1; i < kStreamCtas; ++i) sum = __fadd_rn(sum, p[i]);
    return __frsqrt_rn(__fadd_rn(__fmul_rn(sum, 1.0f / kHidden), 1e-6f));
}

// z from the six (segment, piece) down partials in order -> lo = silu(z / 4) as BF16 (E4: f16) bits.
// q = 2 s + p takes the scale of stream seg_begin(s) / 32 + p.
template <bool E4>
__device__ __forceinline__ uint16_t lo_value(const float (&zq)[6], const float* scale4) {
    float z = 0.f;
#pragma unroll
    for (int q = 0; q < 6; ++q) z = __fmaf_rn(scale4[(seg_begin(q >> 1) >> 5) + (q & 1)], zq[q], z);
    return bits_x<E4>(silu(__fmul_rn(z, 0.25f)));
}

// Injection weight of stream sc: u = sum over streams c in order of scale_c * (its 12 slice partials in order).
__device__ __forceinline__ float inject_weight(const float (&part)[4][kStreamCtas], const float* scale4) {
    float u = 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        float p = part[c][0];
#pragma unroll
        for (int i = 1; i < kStreamCtas; ++i) p = __fadd_rn(p, part[c][i]);
        u = __fmaf_rn(scale4[c], p, u);
    }
    return __fmul_rn(2.0f, sigmoid(__fmul_rn(u, 0.25f)));
}

// One output value of mixed from its half: lane (g, t) holds the up sums of streams mc (dlo) and mc + 2 (dhi) for
// one d and one row; the other two streams come from lane ^ 16 (README "Arithmetic" 6).
__device__ __forceinline__ float mixed_half(float dlo, float dhi, float rlo, float rhi, float slo, float shi, float glo,
                                            float ghi) {
    const float xl = __fmul_rn(__fmul_rn(rlo, slo), glo);
    const float xh = __fmul_rn(__fmul_rn(rhi, shi), ghi);
    return __fmaf_rn(sigmoid(dhi), xh, __fmul_rn(sigmoid(dlo), xl));
}
// The same with the hardware's approximate exp2 and reciprocal (two MUFU instructions, no range reduction, no exact
// division with its slow-path branch): sigmoid within a few ulp, other bits. Only where the bits are free (hc2).
__device__ __forceinline__ float sigmoid_fast(float x) {
    float e, r;
    const float t = __fmul_rn(x, -1.4426950408889634f);
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    const float d = __fadd_rn(1.0f, e);
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    return r;
}
__device__ __forceinline__ float mixed_half_fast(float dlo, float dhi, float rlo, float rhi, float slo, float shi, float glo,
                                                 float ghi) {
    const float xl = __fmul_rn(__fmul_rn(rlo, slo), glo);
    const float xh = __fmul_rn(__fmul_rn(rhi, shi), ghi);
    return __fmaf_rn(sigmoid_fast(dhi), xh, __fmul_rn(sigmoid_fast(dlo), xl));
}
__device__ __forceinline__ float mixed_join(float part, float other) { return __fmul_rn(__fadd_rn(part, other), 0.25f); }

template <class K, class... A>
cudaError_t launch(K kernel, dim3 grid, int threads, int smem, cudaStream_t stream, bool pdl, A... args) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(threads);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 1 : 0;
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}

// Sets the kernel's dynamic shared memory and checks that `ctas` CTAs are resident at once (grid barriers).
template <class K>
cudaError_t check_resident(K kernel, int threads, int smem, int ctas) {
    cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) return e;
    int per_sm = 0, sms = 0, dev = 0;
    if ((e = cudaGetDevice(&dev)) != cudaSuccess) return e;
    if ((e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, threads, smem)) != cudaSuccess) return e;
    if ((e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev)) != cudaSuccess) return e;
    return per_sm * sms >= ctas ? cudaSuccess : cudaErrorCooperativeLaunchTooLarge;
}

// Launch of kernel template K<false> or K<true> by the module's format.
#define HC_FMT(r, kern) ((r).m.fmt == WFmt::kE4m3 ? kern<true> : kern<false>)

// Setup of the other files (hc.cu calls them from setup()).
cudaError_t setup_window();
cudaError_t setup_chunk();
size_t window_workspace_bytes();
size_t window_timer_offset();   // phase stamps of the window kernel (built with HC_WIN_TIMER)
size_t chunk_timer_offset();    // phase sums of the chunk kernels in their workspace (HC_CHUNK_TIMER), else 0

}  // namespace fp4::hc::detail
