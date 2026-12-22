// pixtral_kernels.cu - the Pixtral encoder's steps between its products (pixtral_kernels.h): the patch rows to BF16,
// RMSNorm, the 2D rotary turn, attention (flash scheme, head dim 128), SwiGLU, the 2 x 2 unfold.
#include "src/vision/pixtral_kernels.h"

#include <cuda_bf16.h>

#include <cmath>

namespace fp4::vision::pix {

namespace {

__device__ __forceinline__ uint16_t to_bf(float v) {
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<const uint16_t*>(&b);
}
__device__ __forceinline__ float bf(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }
__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
    const __nv_bfloat162 p = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&p);
}

__global__ void pad_kernel(const float* __restrict__ in, uint16_t* __restrict__ out) {
    const int r = blockIdx.x;
    for (int i = threadIdx.x; i < kPatchK; i += blockDim.x)
        out[static_cast<size_t>(r) * kPatchK + i] = i < 588 ? to_bf(in[static_cast<size_t>(r) * 588 + i]) : uint16_t{0};
}

template <bool kF32>
__global__ void __launch_bounds__(256) rms_kernel(const float* x, const float* __restrict__ w, int n, float eps, void* y) {
    __shared__ float red[8];
    const float* xr = x + static_cast<size_t>(blockIdx.x) * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += 256) ss = fmaf(xr[i], xr[i], ss);
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < 8; ++i) t += red[i];
    const float inv = rsqrtf(t / static_cast<float>(n) + eps);
    if constexpr (kF32) {   // in place allowed: a thread writes only what it read itself
        float* yr = static_cast<float*>(y) + static_cast<size_t>(blockIdx.x) * n;
        for (int i = threadIdx.x; i < n; i += 256) yr[i] = xr[i] * inv * w[i];
    } else {
        uint16_t* yr = static_cast<uint16_t*>(y) + static_cast<size_t>(blockIdx.x) * n;
        for (int i = threadIdx.x; i < n; i += 256) yr[i] = to_bf(xr[i] * inv * w[i]);
    }
}

__global__ void rope_kernel(uint16_t* __restrict__ qkv, int gx, int heads, RopeFreqs f) {
    const int r = blockIdx.x, W = heads * kHeadDim;
    const float py = static_cast<float>(r / gx), px = static_cast<float>(r % gx);
    uint32_t* row = reinterpret_cast<uint32_t*>(qkv + static_cast<size_t>(r) * 3 * W);
    constexpr int half = kHeadDim / 2;   // 64 pairs per head
    for (int idx = threadIdx.x; idx < 2 * heads * half; idx += blockDim.x) {
        const int part = idx / (heads * half), rest = idx % (heads * half), h = rest / half, j = rest % half;
        const int m = j < half / 2 ? 2 * j : 2 * (j - half / 2) + 1;
        const float ang = (j < half / 2 ? py : px) * f.f[m];
        float sn, cs;
        sincosf(ang, &sn, &cs);
        uint32_t* p = row + (part * W + h * kHeadDim) / 2 + j;
        const uint32_t v = *p;
        const float a = __uint_as_float(v << 16), b = __uint_as_float(v & 0xffff0000u);
        *p = pack2(a * cs - b * sn, a * sn + b * cs);
    }
}

__global__ void swiglu_kernel(const uint16_t* __restrict__ gu, int f, uint16_t* __restrict__ act) {
    const uint16_t* row = gu + static_cast<size_t>(blockIdx.x) * 2 * f;
    for (int i = threadIdx.x; i < f; i += blockDim.x) {
        const float g = bf(row[i]), u = bf(row[f + i]);
        act[static_cast<size_t>(blockIdx.x) * f + i] = to_bf(g / (1.f + __expf(-g)) * u);
    }
}

__global__ void unfold_kernel(const uint16_t* __restrict__ x, int gx, int w, uint16_t* __restrict__ out) {
    const int mr = blockIdx.x, mx = gx / 2, by = mr / mx, bx = mr % mx;
    for (int i = threadIdx.x; i < 4 * w; i += blockDim.x) {
        const int c = i / 4, ky = (i % 4) / 2, kx = i % 2;
        out[static_cast<size_t>(mr) * 4 * w + i] = x[(static_cast<size_t>(2 * by + ky) * gx + 2 * bx + kx) * w + c];
    }
}

// ------------------------------------------------------------------------------------------------ attention

constexpr int kD = kHeadDim;      // 128
constexpr int kLd = kD + 8;       // shared row: 272 bytes = 17 chunks of 16, so ldmatrix on 8 rows is conflict-free
constexpr int kBc = 64;           // keys per step
constexpr int kRowsPerCta = 128;  // queries per CTA: 8 warps x 16
constexpr int kThreads = 256;
constexpr int kTile = kBc * kLd;  // elements of one K or V tile in shared memory
constexpr int kSmem = 4 * kTile * 2;   // K and V, two stages: 69,632 bytes

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
__device__ __forceinline__ void mma16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// grid (ceil(len / 128), heads), 256 threads; warp w owns queries q0 + 16 w .. + 15; lane = 4 g + t holds rows g and
// g + 8 of every 16 x 8 accumulator.
__global__ void __launch_bounds__(kThreads, 1)
    attention_kernel(const uint16_t* __restrict__ qkv, int len, int W, uint16_t* __restrict__ out, float scale_log2) {
    extern __shared__ __align__(128) uint16_t smem[];
    uint16_t* sk = smem;               // [2][kTile]
    uint16_t* sv = smem + 2 * kTile;   // [2][kTile]
    const int stride = 3 * W;
    const int head = blockIdx.y, q0 = blockIdx.x * kRowsPerCta;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const uint16_t* qh = qkv + head * kD;
    const uint16_t* kh = qh + W;
    const uint16_t* vh = qh + 2 * W;
    const int steps = (len + kBc - 1) / kBc;
    constexpr int kChunks = kBc * kD / 8;   // 1024 16-byte pieces per tile

    auto load_kv = [&](int step, int stage) {
        const int key0 = step * kBc;
        for (int c = threadIdx.x; c < 2 * kChunks; c += kThreads) {
            const bool is_v = c >= kChunks;
            const int cc = is_v ? c - kChunks : c;
            const int r = cc >> 4, part = cc & 15;
            const bool ok = key0 + r < len;
            const uint16_t* src = (is_v ? vh : kh) + static_cast<size_t>(ok ? key0 + r : 0) * stride + part * 8;
            uint16_t* dst = (is_v ? sv : sk) + stage * kTile + r * kLd + part * 8;
            cp_async16(smem_u32(dst), src, ok);
        }
        cp_commit();
    };
    load_kv(0, 0);

    const int r0 = q0 + warp * 16 + g, r1 = r0 + 8;
    const uint32_t* q0p = r0 < len ? reinterpret_cast<const uint32_t*>(qh + static_cast<size_t>(r0) * stride) : nullptr;
    const uint32_t* q1p = r1 < len ? reinterpret_cast<const uint32_t*>(qh + static_cast<size_t>(r1) * stride) : nullptr;
    uint32_t qa[8][4];
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        qa[kk][0] = q0p ? q0p[kk * 8 + t] : 0u;
        qa[kk][1] = q1p ? q1p[kk * 8 + t] : 0u;
        qa[kk][2] = q0p ? q0p[kk * 8 + 4 + t] : 0u;
        qa[kk][3] = q1p ? q1p[kk * 8 + 4 + t] : 0u;
    }
    float o[16][4];
#pragma unroll
    for (int d = 0; d < 16; ++d) o[d][0] = o[d][1] = o[d][2] = o[d][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

    for (int step = 0; step < steps; ++step) {
        const int stage = step & 1;
        if (step + 1 < steps) {
            load_kv(step + 1, stage ^ 1);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        float s[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
        const uint32_t kb = smem_u32(sk + stage * kTile);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
#pragma unroll
            for (int quarter = 0; quarter < 4; ++quarter) {
                uint32_t b0, b1, b2, b3;
                ldsm_x4(b0, b1, b2, b3, kb + ((n * 8 + (lane & 7)) * kLd + quarter * 32 + (lane >> 3) * 8) * 2);
                mma16(s[n], qa[quarter * 2], b0, b1);
                mma16(s[n], qa[quarter * 2 + 1], b2, b3);
            }
        }
        if ((step + 1) * kBc > len) {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int key = step * kBc + n * 8 + 2 * t;
                if (key >= len) s[n][0] = s[n][2] = -INFINITY;
                if (key + 1 >= len) s[n][1] = s[n][3] = -INFINITY;
            }
        }
        float x0 = -INFINITY, x1 = -INFINITY;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            x0 = fmaxf(x0, fmaxf(s[n][0], s[n][1]));
            x1 = fmaxf(x1, fmaxf(s[n][2], s[n][3]));
        }
        x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1));
        x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2));
        x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1));
        x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
        const float n0 = fmaxf(m0, x0 * scale_log2), n1 = fmaxf(m1, x1 * scale_log2);
        const float a0 = ex2(m0 - n0), a1 = ex2(m1 - n1);
        m0 = n0;
        m1 = n1;
        float sum0 = 0.f, sum1 = 0.f;
        uint32_t pa[4][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const float p0 = ex2(fmaf(s[n][0], scale_log2, -n0));
            const float p1 = ex2(fmaf(s[n][1], scale_log2, -n0));
            const float p2 = ex2(fmaf(s[n][2], scale_log2, -n1));
            const float p3 = ex2(fmaf(s[n][3], scale_log2, -n1));
            sum0 += p0 + p1;
            sum1 += p2 + p3;
            pa[n >> 1][(n & 1) * 2 + 0] = pack2(p0, p1);
            pa[n >> 1][(n & 1) * 2 + 1] = pack2(p2, p3);
        }
        l0 = l0 * a0 + sum0;
        l1 = l1 * a1 + sum1;
#pragma unroll
        for (int d = 0; d < 16; ++d) {
            o[d][0] *= a0;
            o[d][1] *= a0;
            o[d][2] *= a1;
            o[d][3] *= a1;
        }
        const uint32_t vb = smem_u32(sv + stage * kTile);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int key = kk * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                uint32_t b0, b1, b2, b3;
                ldsm_x4_t(b0, b1, b2, b3, vb + (key * kLd + (2 * dp + (lane >> 4)) * 8) * 2);
                mma16(o[2 * dp], pa[kk], b0, b1);
                mma16(o[2 * dp + 1], pa[kk], b2, b3);
            }
        }
        __syncthreads();
    }
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float i0 = 1.f / l0, i1 = 1.f / l1;
    if (r0 < len) {
        uint32_t* dst = reinterpret_cast<uint32_t*>(out + static_cast<size_t>(r0) * W + head * kD);
#pragma unroll
        for (int d = 0; d < 16; ++d) dst[d * 4 + t] = pack2(o[d][0] * i0, o[d][1] * i0);
    }
    if (r1 < len) {
        uint32_t* dst = reinterpret_cast<uint32_t*>(out + static_cast<size_t>(r1) * W + head * kD);
#pragma unroll
        for (int d = 0; d < 16; ++d) dst[d * 4 + t] = pack2(o[d][2] * i1, o[d][3] * i1);
    }
}

}  // namespace

cudaError_t pad_patches(const float* in, int rows, uint16_t* out, cudaStream_t s) {
    if (rows <= 0) return cudaSuccess;
    pad_kernel<<<rows, 128, 0, s>>>(in, out);
    return cudaGetLastError();
}

cudaError_t rms_rows(const float* x, const float* w, int rows, int n, float eps, uint16_t* y, cudaStream_t s) {
    if (rows <= 0) return cudaSuccess;
    rms_kernel<false><<<rows, 256, 0, s>>>(x, w, n, eps, y);
    return cudaGetLastError();
}

cudaError_t rms_rows_f32(float* x, const float* w, int rows, int n, float eps, cudaStream_t s) {
    if (rows <= 0) return cudaSuccess;
    rms_kernel<true><<<rows, 256, 0, s>>>(x, w, n, eps, x);
    return cudaGetLastError();
}

cudaError_t rope2d(uint16_t* qkv, int rows, int gx, int heads, RopeFreqs f, cudaStream_t s) {
    if (rows <= 0) return cudaSuccess;
    rope_kernel<<<rows, 256, 0, s>>>(qkv, gx, heads, f);
    return cudaGetLastError();
}

cudaError_t attention(const uint16_t* qkv, int rows, int heads, uint16_t* out, cudaStream_t s) {
    if (rows <= 0) return cudaSuccess;
    static const cudaError_t set = cudaFuncSetAttribute(attention_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
    if (set != cudaSuccess) return set;
    const float scale_log2 = static_cast<float>(1.4426950408889634 / std::sqrt(static_cast<double>(kD)));
    attention_kernel<<<dim3((rows + kRowsPerCta - 1) / kRowsPerCta, heads), kThreads, kSmem, s>>>(qkv, rows, heads * kD, out,
                                                                                                 scale_log2);
    return cudaGetLastError();
}

cudaError_t swiglu(const uint16_t* gu, int rows, int f, uint16_t* act, cudaStream_t s) {
    if (rows <= 0) return cudaSuccess;
    swiglu_kernel<<<rows, 256, 0, s>>>(gu, f, act);
    return cudaGetLastError();
}

cudaError_t unfold2(const uint16_t* x, int gy, int gx, int w, uint16_t* out, cudaStream_t s) {
    const int n = (gy / 2) * (gx / 2);
    if (n <= 0) return cudaSuccess;
    unfold_kernel<<<n, 256, 0, s>>>(x, gx, w, out);
    return cudaGetLastError();
}

}  // namespace fp4::vision::pix
