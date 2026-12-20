// kernels.cu - the vision tower's element-wise and per-row kernels (docs/spec/18-vision-tower.md): float32 -> BF16,
// LayerNorm, the merger's GELU (erf form), the position-embedding resample with the rotary table, and the
// rotation of q and k in place. All are memory-bound; the products and attention are elsewhere.
#include "src/vision/kernels.h"

#include <cuda_bf16.h>

namespace fp4::vision::kern {

namespace {

constexpr float kLnEps = 1e-6f;

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
    const __nv_bfloat162 p = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&p);
}

__device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ float bf(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }

__global__ void to_bf16_kernel(const float4* x, uint2* y, size_t n4) {
    const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i >= n4) return;
    const float4 v = x[i];
    y[i] = make_uint2(pack2(v.x, v.y), pack2(v.z, v.w));
}

// One warp per row; the 1152 values stay in registers (9 float4 per lane) between the passes. The values are
// shifted by the row's first one before summing, and centred as (x - shift) - mean': a row whose mean is far larger
// than its spread keeps its precision (a plain float32 sum lost thousands of BF16 steps in vision_kernels).
__global__ void __launch_bounds__(256) layer_norm_kernel(const float* x, const float* w, const float* b, bf16_t* y,
                                                         int rows) {
    constexpr int kVec = kHidden / 4 / 32;   // 9
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const float4* xr = reinterpret_cast<const float4*>(x + static_cast<size_t>(row) * kHidden);
    float4 v[kVec];
#pragma unroll
    for (int j = 0; j < kVec; ++j) v[j] = xr[lane + 32 * j];
    const float shift = __shfl_sync(0xffffffffu, v[0].x, 0);
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < kVec; ++j) {
        v[j].x -= shift, v[j].y -= shift, v[j].z -= shift, v[j].w -= shift;
        s += (v[j].x + v[j].y) + (v[j].z + v[j].w);
    }
    const float mean = warp_sum(s) / kHidden;   // of the shifted values
    float q = 0.f;
#pragma unroll
    for (int j = 0; j < kVec; ++j) {
        const float a = v[j].x - mean, c = v[j].y - mean, d = v[j].z - mean, e = v[j].w - mean;
        q += (a * a + c * c) + (d * d + e * e);
    }
    const float rstd = 1.f / sqrtf(warp_sum(q) / kHidden + kLnEps);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    const float4* b4 = reinterpret_cast<const float4*>(b);
    uint2* yr = reinterpret_cast<uint2*>(y + static_cast<size_t>(row) * kHidden);
#pragma unroll
    for (int j = 0; j < kVec; ++j) {
        const int c = lane + 32 * j;
        const float4 ww = w4[c], bb = b4[c];
        const float o0 = (v[j].x - mean) * rstd * ww.x + bb.x;
        const float o1 = (v[j].y - mean) * rstd * ww.y + bb.y;
        const float o2 = (v[j].z - mean) * rstd * ww.z + bb.z;
        const float o3 = (v[j].w - mean) * rstd * ww.w + bb.w;
        yr[c] = make_uint2(pack2(o0, o1), pack2(o2, o3));
    }
}

__device__ __forceinline__ float gelu_e(float x) { return 0.5f * x * (1.f + erff(x * 0.7071067811865476f)); }

__global__ void gelu_erf_kernel(uint4* x, size_t n8) {
    const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i >= n8) return;
    uint4 v = x[i];
    uint32_t* u = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) u[j] = pack2(gelu_e(bf_lo(u[j])), gelu_e(bf_hi(u[j])));
    x[i] = v;
}

// Bilinear taps and weights along one axis (spec 4.2): float32, one operation at a time, in PyTorch's order.
__device__ __forceinline__ void axis_taps(int index, int size, int& t0, int& t1, float& w0, float& w1) {
    const float src = static_cast<float>(index * (kSide - 1)) / static_cast<float>(size > 1 ? size - 1 : 1);
    const float fl = floorf(src);
    const float frac = src - fl;
    const int i0 = static_cast<int>(fl);
    t0 = i0 < kSide - 1 ? i0 : kSide - 1;
    t1 = i0 + 1 < kSide - 1 ? i0 + 1 : kSide - 1;
    w0 = fmaxf(1.f - fabsf(frac), 0.f);
    w1 = fmaxf(1.f - fabsf(frac - 1.f), 0.f);
}

// One CTA of 128 threads per row: 9 columns per thread, threads 0..35 also write the rotary pair table.
__global__ void __launch_bounds__(128) pos_rope_kernel(const ImageDesc* images, int n_images, const bf16_t* table,
                                                       float* h, float2* rope, RopeFreqs freqs) {
    const int r = blockIdx.x;
    ImageDesc im = images[0];
    for (int i = 1; i < n_images; ++i) {
        const ImageDesc c = images[i];
        if (c.start <= r) im = c;
    }
    const int within = (r - im.start) % (im.h * im.w);
    const int blocks_w = im.w / kMerge;
    const int q = within / (kMerge * kMerge);
    const int row = (q / blocks_w) * kMerge + (within / kMerge) % kMerge;
    const int col = (q % blocks_w) * kMerge + within % kMerge;

    int y0, y1, x0, x1;
    float wy0, wy1, wx0, wx1;
    axis_taps(row, im.h, y0, y1, wy0, wy1);
    axis_taps(col, im.w, x0, x1, wx0, wx1);
    const float w00 = wy0 * wx0, w01 = wy0 * wx1, w10 = wy1 * wx0, w11 = wy1 * wx1;
    const bf16_t* t00 = table + static_cast<size_t>(y0 * kSide + x0) * kHidden;
    const bf16_t* t01 = table + static_cast<size_t>(y0 * kSide + x1) * kHidden;
    const bf16_t* t10 = table + static_cast<size_t>(y1 * kSide + x0) * kHidden;
    const bf16_t* t11 = table + static_cast<size_t>(y1 * kSide + x1) * kHidden;
    float* hr = h + static_cast<size_t>(r) * kHidden;
    for (int c = threadIdx.x; c < kHidden; c += blockDim.x) {
        float p = bf(t00[c]) * w00;
        p += bf(t01[c]) * w01;
        p += bf(t10[c]) * w10;
        p += bf(t11[c]) * w11;
        hr[c] += p;
    }
    if (threadIdx.x < kRopePairs) {
        const int i = threadIdx.x;
        constexpr int kHalf = kRopePairs / 2;
        const float pos = static_cast<float>(i < kHalf ? row : col);
        const float ang = pos * freqs.f[i % kHalf];
        float sn, cs;
        sincosf(ang, &sn, &cs);
        rope[static_cast<size_t>(r) * kRopePairs + i] = make_float2(cs, sn);
    }
}

// One thread per (row, head, j): pairs 4j .. 4j + 3 of q and of k, i.e. elements 4j.. and 36 + 4j.. (8-byte words).
__global__ void __launch_bounds__(256) rope_inplace_kernel(bf16_t* qkv, const float2* rope, int rows) {
    constexpr int kQuads = kRopePairs / 4;            // 9
    constexpr int kPerRow = kHeads * kQuads;
    const size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (idx >= static_cast<size_t>(rows) * kPerRow) return;
    const int row = static_cast<int>(idx / kPerRow);
    const int rem = static_cast<int>(idx % kPerRow);
    const int head = rem / kQuads, j = rem % kQuads;
    const float4* rp = reinterpret_cast<const float4*>(rope + static_cast<size_t>(row) * kRopePairs + 4 * j);
    const float4 r01 = rp[0], r23 = rp[1];
    const float c[4] = {r01.x, r01.z, r23.x, r23.z}, sn[4] = {r01.y, r01.w, r23.y, r23.w};
#pragma unroll
    for (int part = 0; part < 2; ++part) {   // q, then k
        bf16_t* base = qkv + static_cast<size_t>(row) * (3 * kHidden) + part * kHidden + head * kHeadDim + 4 * j;
        uint2* lo_p = reinterpret_cast<uint2*>(base);
        uint2* hi_p = reinterpret_cast<uint2*>(base + kRopePairs);
        const uint2 lo = *lo_p, hi = *hi_p;
        const float x0[4] = {bf_lo(lo.x), bf_hi(lo.x), bf_lo(lo.y), bf_hi(lo.y)};
        const float x1[4] = {bf_lo(hi.x), bf_hi(hi.x), bf_lo(hi.y), bf_hi(hi.y)};
        float a[4], b[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            a[e] = x0[e] * c[e] - x1[e] * sn[e];
            b[e] = x1[e] * c[e] + x0[e] * sn[e];
        }
        *lo_p = make_uint2(pack2(a[0], a[1]), pack2(a[2], a[3]));
        *hi_p = make_uint2(pack2(b[0], b[1]), pack2(b[2], b[3]));
    }
}

unsigned blocks_for(size_t n, unsigned per) { return static_cast<unsigned>((n + per - 1) / per); }

}  // namespace

cudaError_t to_bf16(const float* x, bf16_t* y, size_t n, cudaStream_t s) {
    const size_t n4 = n / 4;
    if (n4 == 0) return cudaSuccess;
    to_bf16_kernel<<<blocks_for(n4, 256), 256, 0, s>>>(reinterpret_cast<const float4*>(x), reinterpret_cast<uint2*>(y),
                                                       n4);
    return cudaGetLastError();
}

cudaError_t layer_norm(const float* x, const float* w, const float* b, bf16_t* y, int rows, cudaStream_t s) {
    if (rows <= 0) return cudaSuccess;
    layer_norm_kernel<<<blocks_for(static_cast<size_t>(rows), 8), 256, 0, s>>>(x, w, b, y, rows);
    return cudaGetLastError();
}

cudaError_t gelu_erf(bf16_t* x, size_t n, cudaStream_t s) {
    const size_t n8 = n / 8;
    if (n8 == 0) return cudaSuccess;
    gelu_erf_kernel<<<blocks_for(n8, 256), 256, 0, s>>>(reinterpret_cast<uint4*>(x), n8);
    return cudaGetLastError();
}

cudaError_t pos_and_rope(const ImageDesc* images, int n_images, int rows, const bf16_t* pos_table, float* h,
                         float2* rope, RopeFreqs freqs, cudaStream_t s) {
    if (rows <= 0) return cudaSuccess;
    pos_rope_kernel<<<rows, 128, 0, s>>>(images, n_images, pos_table, h, rope, freqs);
    return cudaGetLastError();
}

cudaError_t rope_inplace(bf16_t* qkv, const float2* rope, int rows, cudaStream_t s) {
    const size_t n = static_cast<size_t>(rows) * kHeads * (kRopePairs / 4);
    if (n == 0) return cudaSuccess;
    rope_inplace_kernel<<<blocks_for(n, 256), 256, 0, s>>>(qkv, rope, rows);
    return cudaGetLastError();
}

}  // namespace fp4::vision::kern
