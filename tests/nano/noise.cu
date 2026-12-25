// noise.cu - see noise.h.
#include "tests/nano/noise.h"

#include <cmath>

namespace fp4::nano::test {
namespace {
__device__ __forceinline__ float level(int c) {
    const int m = c & 7;
    return m < 2 ? 0.5f * m : (m & 1 ? 1.5f : 1.f) * 0.5f * static_cast<float>(1 << (m >> 1));   // 0 .5 1 1.5 2 3 4 6
}
__device__ __forceinline__ uint64_t mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
// sigma <= 0: only the sums
__global__ void noise_kernel(uint8_t* p, unsigned long long n, float sigma, uint64_t seed, double* sum) {
    double d2 = 0, v2 = 0;
    for (unsigned long long i = blockIdx.x * 256ull + threadIdx.x; i < n; i += gridDim.x * 256ull) {
        const int b = p[i];
        int out = 0;
        const uint64_t h = mix(seed + 0x9E3779B97F4A7C15ull * (i + 1));
        const float u1 = (static_cast<uint32_t>(h) + 0.5f) * 0x1p-32f, u2 = (static_cast<uint32_t>(h >> 32)) * 0x1p-32f;
        const float r = sigma * sqrtf(-2.f * logf(u1));
        const float g[2] = {r * cosf(6.2831853f * u2), r * sinf(6.2831853f * u2)};
        for (int k = 0; k < 2; ++k) {
            const int c = b >> (4 * k) & 15;
            const float v = (c & 8 ? -1.f : 1.f) * level(c);
            v2 += v * v;
            if (!(sigma > 0.f)) continue;
            const float t = v + g[k], a = fabsf(t);
            int best = 0;
            for (int m = 1; m < 8; ++m)
                if (fabsf(level(m) - a) < fabsf(level(best) - a)) best = m;
            const float w = (t < 0.f ? -1.f : 1.f) * level(best);
            d2 += (w - v) * (w - v);
            out |= (best | (t < 0.f ? 8 : 0)) << (4 * k);
        }
        if (sigma > 0.f) p[i] = static_cast<uint8_t>(out);
    }
    atomicAdd(sum, d2);
    atomicAdd(sum + 1, v2);
}
}  // namespace

cudaError_t fp4_noise(uint8_t* codes, size_t bytes, double energy, uint64_t seed, double sum[2]) {
    double* d = nullptr;
    double h[2] = {};
    cudaError_t e = cudaMalloc(&d, 16);
    if (e != cudaSuccess) return e;
    auto pass = [&](float sigma) {
        cudaMemset(d, 0, 16);
        noise_kernel<<<512, 256>>>(codes, bytes, sigma, seed, d);
        return cudaMemcpy(h, d, 16, cudaMemcpyDeviceToHost);
    };
    e = pass(0.f);
    if (e == cudaSuccess) e = pass(static_cast<float>(std::sqrt(energy * h[1] / (2.0 * static_cast<double>(bytes)))));
    sum[0] += h[0], sum[1] += h[1];
    cudaFree(d);
    return e;
}
}  // namespace fp4::nano::test
