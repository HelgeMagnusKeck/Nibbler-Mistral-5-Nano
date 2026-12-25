// a8.cu - the clamped squared ReLU with its int8 (prompt_a8) or A4 (prompt_t4x2) quantization fused in (a8.h): one CTA
// per row holds the row's activated values in registers, then writes codes and scales by kern/prod's rules (k8.cu
// quant_row / quant_g32_step, a4.cuh quantize_row: the same operations on the same values, so the codes equal the
// separate pass's).
#include "src/nano/a8.h"

#include "src/kern/prod/a4.cuh"
#include "src/kern/prod/prod.h"
#include "src/nano/act.cuh"

namespace fp4::nano::k {

namespace {

constexpr int kThreads = 256;

using act::pow2_at_least;

__device__ __forceinline__ uint32_t pack4(int a, int b, int c, int d) {
    auto u = [](int k) { return static_cast<uint32_t>(max(-127, min(127, k))) & 0xffu; };
    return u(a) | u(b) << 8 | u(c) << 16 | u(d) << 24;
}

// Thread t holds float4 j 256 + t of the row (values 4 (j 256 + t) .. + 3): reads and code writes stay coalesced, and
// a group of 32 values is 8 neighbouring lanes.
template <int J, bool G32>
__global__ void __launch_bounds__(kThreads) sqrelu_a8_kernel(const float* __restrict__ h, int ldh, int8_t* __restrict__ q, int ldq,
                                                             float* __restrict__ xs, int kg) {
    const int row = blockIdx.x, t = threadIdx.x;
    const float* hr = h + static_cast<size_t>(row) * ldh;
    int8_t* qr = q + static_cast<size_t>(row) * ldq;
    float v[J][4];
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const float4 a = *reinterpret_cast<const float4*>(hr + 4 * (j * kThreads + t));
        v[j][0] = act::sqrelu(a.x), v[j][1] = act::sqrelu(a.y), v[j][2] = act::sqrelu(a.z), v[j][3] = act::sqrelu(a.w);
    }
    if constexpr (!G32) {
        __shared__ float wmax[kThreads / 32];
        float a = 0.f;
#pragma unroll
        for (int j = 0; j < J; ++j)
            a = fmaxf(a, fmaxf(fmaxf(fabsf(v[j][0]), fabsf(v[j][1])), fmaxf(fabsf(v[j][2]), fabsf(v[j][3]))));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
        if ((t & 31) == 0) wmax[t >> 5] = a;
        __syncthreads();
#pragma unroll
        for (int w = 0; w < kThreads / 32; ++w) a = fmaxf(a, wmax[w]);
        const float s = __fdiv_rn(a, 127.0f);   // xs = amax / 127; codes rn(v / xs) (k8.cu quant_row)
        if (t == 0) xs[row] = s;
        auto c = [&](float f) { return s > 0.f ? __float2int_rn(__fdiv_rn(f, s)) : 0; };
#pragma unroll
        for (int j = 0; j < J; ++j)
            *reinterpret_cast<uint32_t*>(qr + 4 * (j * kThreads + t)) = pack4(c(v[j][0]), c(v[j][1]), c(v[j][2]), c(v[j][3]));
    } else {
#pragma unroll
        for (int j = 0; j < J; ++j) {
            float a = fmaxf(fmaxf(fabsf(v[j][0]), fabsf(v[j][1])), fmaxf(fabsf(v[j][2]), fabsf(v[j][3])));
            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 4));
            const float p = a > 0.f ? pow2_at_least(__fdiv_rn(a, 127.0f)) : 0.f;
            const int k0 = 4 * (j * kThreads + t);
            if ((t & 7) == 0) xs[static_cast<size_t>(row) * kg + (k0 >> 5)] = p;
            // f / p as f (1 / p) while p is normal (1 / p exact), else a division (k8.cu quant_g32_step)
            const bool normal = p >= 1.17549435e-38f;
            const float inv = normal ? __frcp_rn(p) : 0.f;
            auto c = [&](float f) { return __float2int_rn(normal ? __fmul_rn(f, inv) : p > 0.f ? __fdiv_rn(f, p) : 0.f); };
            // group order within a 64-value step: value 32 i + 8 tt + b at byte 16 tt + 8 i + b
            const int w = k0 & 63, pos = (k0 & ~63) + 16 * ((w >> 3) & 3) + 8 * (w >> 5) + (w & 7);
            *reinterpret_cast<uint32_t*>(qr + pos) = pack4(c(v[j][0]), c(v[j][1]), c(v[j][2]), c(v[j][3]));
        }
    }
}

template <bool G32>
cudaError_t launch(const float* h, int ldh, int n, int cols, int8_t* q, int ldq, float* xs, cudaStream_t s) {
    const int kg = cols / 32;
    switch (cols / (4 * kThreads)) {
    case 4: sqrelu_a8_kernel<4, G32><<<n, kThreads, 0, s>>>(h, ldh, q, ldq, xs, kg); break;
    case 12: sqrelu_a8_kernel<12, G32><<<n, kThreads, 0, s>>>(h, ldh, q, ldq, xs, kg); break;
    default: return cudaErrorInvalidValue;   // 4,096 or 12,288 columns
    }
    return cudaGetLastError();
}

// prompt_t4x2: thread t holds the 8-value chunks j 256 + t of the row (two float4 each), activated, then a4.cuh's
// row quantization (the row's amax, both terms).
template <int J>
__global__ void __launch_bounds__(kThreads) sqrelu_a4_kernel(const float* __restrict__ h, int ldh, int cols, uint8_t* __restrict__ q, int ldq,
                                                             float* __restrict__ u) {
    const int row = blockIdx.x, t = threadIdx.x;
    const float* hr = h + static_cast<size_t>(row) * ldh;
    float v[J][8];
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int c = 8 * (j * kThreads + t);
        const float4* p = reinterpret_cast<const float4*>(hr + c);
        const float4 a = c < cols ? p[0] : float4{}, b = c < cols ? p[1] : float4{};
        const float f[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) v[j][i] = act::sqrelu(f[i]);
    }
    kern::a4::quantize_row<J, kThreads>(v, cols, q + static_cast<size_t>(row) * ldq, u + row);
}

}  // namespace

cudaError_t sqrelu_a4(const float* h, int ldh, int n, int cols, uint8_t* q, int ldq, float* u, cudaStream_t s) {
    if (n <= 0) return cudaSuccess;
    if (!h || !q || !u || ldh < cols || ldh % 4 || ldq < kern::a4_row_bytes(cols) || ldq % 16) return cudaErrorInvalidValue;
    if (cols % 256) return cudaErrorInvalidValue;   // whole warps of 8-value chunks
    switch ((cols + 8 * kThreads - 1) / (8 * kThreads)) {
    case 2: sqrelu_a4_kernel<2><<<n, kThreads, 0, s>>>(h, ldh, cols, q, ldq, u); break;     // 4,096
    case 4: sqrelu_a4_kernel<4><<<n, kThreads, 0, s>>>(h, ldh, cols, q, ldq, u); break;     // 7,168
    case 6: sqrelu_a4_kernel<6><<<n, kThreads, 0, s>>>(h, ldh, cols, q, ldq, u); break;     // 12,288
    case 11: sqrelu_a4_kernel<11><<<n, kThreads, 0, s>>>(h, ldh, cols, q, ldq, u); break;   // 22,528
    default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t sqrelu_a8(const float* h, int ldh, int n, int cols, int8_t* q, int ldq, float* xs, bool groups, cudaStream_t s) {
    if (n <= 0) return cudaSuccess;
    if (!h || !q || !xs || cols % 1024 || ldh < cols || ldh % 4 || ldq < cols || ldq % 16) return cudaErrorInvalidValue;
    return groups ? launch<true>(h, ldh, n, cols, q, ldq, xs, s) : launch<false>(h, ldh, n, cols, q, ldq, xs, s);
}

}  // namespace fp4::nano::k
