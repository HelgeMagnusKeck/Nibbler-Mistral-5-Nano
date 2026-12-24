// mx8ref.cu - MXFP8 activation rows for the reference stage ref_mx8 (mx8ref.h): one CTA per row, 4 lanes per group of
// 32 values. Off the served path: only a load with PlanOptions::ref_mx8 makes a linear call it.
#include "src/nano/mx8ref.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace fp4::nano {
namespace {

__device__ __forceinline__ float pow2_up(float v) {   // smallest 2^e >= v (v > 0)
    int ex;
    const float f = frexpf(v, &ex);   // v = f 2^ex, f in [0.5, 1)
    return ldexpf(1.f, f == 0.5f ? ex - 1 : ex);
}

__device__ __forceinline__ float e4m3_rn(float t) {
    const __nv_fp8_storage_t b = __nv_cvt_float_to_fp8(t, __NV_SATFINITE, __NV_E4M3);
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3)));
}

template <bool F16>
__device__ __forceinline__ float load16(uint16_t u) {
    if constexpr (F16) return __half2float(__ushort_as_half(u));
    else return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

template <bool F16>
__device__ __forceinline__ uint16_t store16(float f) {   // exact in bf16 (at most 4 significant bits, scale 2^e)
    if constexpr (F16) return __half_as_ushort(__float2half_rn(f));
    else return __bfloat16_as_ushort(__float2bfloat16_rn(f));
}

template <bool F16>
__global__ void __launch_bounds__(256) mx8_rows_kernel(const uint16_t* in, int ldi, uint16_t* out, int ldo, int K) {
    const uint16_t* src = in + static_cast<size_t>(blockIdx.x) * ldi;
    uint16_t* dst = out + static_cast<size_t>(blockIdx.x) * ldo;
    for (int c = 8 * threadIdx.x; c < K; c += 2048) {   // K % 256 == 0: the 4 lanes of a group stay in one pass
        const uint4 u = *reinterpret_cast<const uint4*>(src + c);
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
        float v[8], a = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = load16<F16>(static_cast<uint16_t>(w[i >> 1] >> (16 * (i & 1)))), a = fmaxf(a, fabsf(v[i]));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
        const float p = a > 0.f ? pow2_up(__fdiv_rn(a, 448.f)) : 0.f;
        uint32_t o[4];
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
            const float q0 = p > 0.f ? __fmul_rn(e4m3_rn(__fdiv_rn(v[i], p)), p) : 0.f;
            const float q1 = p > 0.f ? __fmul_rn(e4m3_rn(__fdiv_rn(v[i + 1], p)), p) : 0.f;
            o[i >> 1] = store16<F16>(q0) | static_cast<uint32_t>(store16<F16>(q1)) << 16;
        }
        *reinterpret_cast<uint4*>(dst + c) = make_uint4(o[0], o[1], o[2], o[3]);
    }
}

}  // namespace

cudaError_t mx8_rows(bool f16, const uint16_t* in, int ldi, uint16_t* out, int ldo, int K, int n, cudaStream_t s) {
    if (!in || !out || K <= 0 || K % 256 || ldi < K || ldo < K || ldi % 8 || ldo % 8 || n < 0) return cudaErrorInvalidValue;
    if (n == 0) return cudaSuccess;
    if (f16) mx8_rows_kernel<true><<<n, 256, 0, s>>>(in, ldi, out, ldo, K);
    else mx8_rows_kernel<false><<<n, 256, 0, s>>>(in, ldi, out, ldo, K);
    return cudaGetLastError();
}

}  // namespace fp4::nano
