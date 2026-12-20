// mx8.cu - MXFP8 helpers for the dense prompt products (mx8.h): the gate's emulation of E4M3-per-32 activations and
// weights in bf16 values (score mode only).
#include "src/kern/prod/mx8.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace fp4::kern {
namespace {

__device__ __forceinline__ float pow2_up(float v) {   // smallest 2^e >= v (v > 0)
    int ex;
    const float f = frexpf(v, &ex);   // v = f 2^ex, f in [0.5, 1)
    return ldexpf(1.f, f == 0.5f ? ex - 1 : ex);
}
__device__ __forceinline__ float e4m3_rn(float t) {   // RN to E4M3, satfinite (448)
    const __nv_fp8_storage_t b = __nv_cvt_float_to_fp8(t, __NV_SATFINITE, __NV_E4M3);
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3)));
}
__device__ __forceinline__ float bf(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }
__device__ __forceinline__ uint16_t to_bf(float f) {   // exact here (the values fit bf16); RN for safety
    const uint32_t u = __float_as_uint(f);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
// One group's value in the form, given the group's amax a.
__device__ __forceinline__ float fake1(int form, float v, float a) {
    if (form == kFakeCopy) return v;
    if (a <= 0.f) return 0.f;
    if (form == kFakeI8G) {
        const float p = pow2_up(__fdiv_rn(a, 127.f));
        return __fmul_rn(fminf(fmaxf(rintf(__fdiv_rn(v, p)), -127.f), 127.f), p);
    }
    const float p = pow2_up(__fdiv_rn(a, 448.f));
    return __fmul_rn(e4m3_rn(__fdiv_rn(v, p)), p);
}

// One CTA of 256 threads per row, 8 values per thread and pass (4 lanes per group of 32).
__global__ void __launch_bounds__(256) fake_rows_kernel(int form, const uint16_t* in, int ldi, uint16_t* out, int ldo,
                                                        int K, int ncap, const int* n_live) {
    const int n = n_live ? min(ncap, *n_live) : ncap, r = blockIdx.x;
    if (r >= n) return;
    const uint16_t* src = in + static_cast<size_t>(r) * ldi;
    uint16_t* dst = out + static_cast<size_t>(r) * ldo;
    for (int c = 8 * threadIdx.x; c < K; c += 2048) {   // K % 256 == 0: whole warps stay together
        const uint4 u = *reinterpret_cast<const uint4*>(src + c);
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
        float v[8], a = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = bf(static_cast<uint16_t>(w[i >> 1] >> (16 * (i & 1)))), a = fmaxf(a, fabsf(v[i]));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
        uint32_t o[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            o[i] = to_bf(fake1(form, v[2 * i], a)) | static_cast<uint32_t>(to_bf(fake1(form, v[2 * i + 1], a))) << 16;
        *reinterpret_cast<uint4*>(dst + c) = make_uint4(o[0], o[1], o[2], o[3]);
    }
}

// One thread per group of 32 values.
__global__ void __launch_bounds__(256) fake_weights_kernel(uint16_t* w, size_t groups) {
    const size_t g = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (g >= groups) return;
    uint4* p = reinterpret_cast<uint4*>(w + g * 32);
    uint4 q[4];
    float a = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        q[j] = p[j];
        const uint32_t u[4] = {q[j].x, q[j].y, q[j].z, q[j].w};
#pragma unroll
        for (int i = 0; i < 8; ++i) a = fmaxf(a, fabsf(bf(static_cast<uint16_t>(u[i >> 1] >> (16 * (i & 1))))));
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t u[4] = {q[j].x, q[j].y, q[j].z, q[j].w};
        uint32_t o[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            o[i] = to_bf(fake1(kFakeMx8, bf(static_cast<uint16_t>(u[i])), a)) |
                   static_cast<uint32_t>(to_bf(fake1(kFakeMx8, bf(static_cast<uint16_t>(u[i] >> 16)), a))) << 16;
        p[j] = make_uint4(o[0], o[1], o[2], o[3]);
    }
}

}   // namespace

cudaError_t mx8_fake_rows(int form, const uint16_t* in, int ldi, uint16_t* out, int ldo, int K, int ncap,
                          const int* n_live, cudaStream_t stream) {
    if (form != kFakeI8G && form != kFakeMx8 && form != kFakeCopy) return cudaErrorInvalidValue;
    if (K % 256 || K > 8192 || ncap <= 0) return cudaErrorInvalidValue;
    fake_rows_kernel<<<ncap, 256, 0, stream>>>(form, in, ldi, out, ldo, K, ncap, n_live);
    return cudaGetLastError();
}

cudaError_t mx8_fake_weights(uint16_t* w, int M, int K, cudaStream_t stream) {
    if (K % 32 || M <= 0) return cudaErrorInvalidValue;
    const size_t groups = static_cast<size_t>(M) * K / 32;
    fake_weights_kernel<<<static_cast<unsigned>((groups + 255) / 256), 256, 0, stream>>>(w, groups);
    return cudaGetLastError();
}

}   // namespace fp4::kern
