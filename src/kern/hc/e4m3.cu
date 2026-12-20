// e4m3.cu - the stage-2 weight format of the hyper-connection modules (design A6, hc.h WFmt): load-time conversion
// of down, up and inject from BF16 to E4M3 codes plus one power-of-two exponent per 32 values, in their own buffers,
// and its host reference. The kernels that read the format are hc.cu, window.cu and chunk.cu (template flag E4).
#include "src/kern/hc/common.cuh"

#include <cuda_fp8.h>

#include <cmath>
#include <cstring>

namespace fp4::hc {
namespace {

using namespace fp4::hc::detail;

constexpr size_t kMatBytes = kE4Mat * 2;   // 4,194,304: BF16 W_down or W_up

// Exponent byte x (scale 2^(x - 15)) of a block with largest magnitude amax: the smallest x in [0, 22] with
// amax <= 448 * 2^(x - 15). Exact comparisons (ldexp of a power of two), the same on host and device.
__host__ __device__ inline int block_exp(float amax) {
    int x = 0;
    while (x < 22 && amax > ldexpf(448.0f, x - 15)) ++x;
    return x;
}

// One thread per block of 32 values: src BF16 (scratch copy) -> codes (byte e) and exponents (byte n + e / 32).
__global__ void quantize_kernel(const uint16_t* src, uint8_t* dst, size_t n) {
    const size_t blk = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (blk * 32 >= n) return;
    float w[32];
    const uint4* p = reinterpret_cast<const uint4*>(src + blk * 32);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint4 u = p[q];
        const uint32_t h[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) w[8 * q + 2 * i] = bf_lo(h[i]), w[8 * q + 2 * i + 1] = bf_hi(h[i]);
    }
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(w[i]));
    const int x = block_exp(amax);
    const float inv = ldexpf(1.0f, 15 - x);   // exact: dividing by a power of two
    uint32_t c[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t v = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k)
            v |= (uint32_t)__nv_cvt_float_to_fp8(__fmul_rn(w[4 * i + k], inv), __NV_SATFINITE, __NV_E4M3) << (8 * k);
        c[i] = v;
    }
    uint4* o = reinterpret_cast<uint4*>(dst + blk * 32);
    o[0] = make_uint4(c[0], c[1], c[2], c[3]);
    o[1] = make_uint4(c[4], c[5], c[6], c[7]);
    dst[n + blk] = (uint8_t)x;
}

cudaError_t convert_one(const uint16_t* buf, size_t n, void* scratch, cudaStream_t st) {
    cudaError_t e = cudaMemcpyAsync(scratch, buf, n * 2, cudaMemcpyDeviceToDevice, st);
    if (e != cudaSuccess) return e;
    const int blocks = (int)((n / 32 + 255) / 256);
    quantize_kernel<<<blocks, 256, 0, st>>>(static_cast<const uint16_t*>(scratch),
                                            reinterpret_cast<uint8_t*>(const_cast<uint16_t*>(buf)), n);
    return cudaGetLastError();
}

// Round to nearest even E4M3 (finite: |v| <= 448 here), the host twin of __nv_cvt_float_to_fp8.
uint8_t e4m3_host(float v) {
    const uint8_t sign = std::signbit(v) ? 0x80 : 0;
    const double a = std::fabs((double)v);
    if (a == 0) return sign;
    uint8_t code;
    if (a < std::ldexp(1.0, -6)) {   // subnormal step 2^-9; 8 steps is the code of 2^-6
        code = (uint8_t)std::nearbyint(a * 512.0);
    } else {
        int ex;
        const double m = std::frexp(a, &ex);   // a = m 2^ex, m in [0.5, 1)
        int e = ex - 1;                        // a = (2 m) 2^e
        int q = (int)std::nearbyint((2 * m - 1) * 8);
        if (q == 8) q = 0, ++e;
        code = (uint8_t)(((e + 7) << 3) | q);
        if (code > 0x7E) code = 0x7E;          // saturate at 448
    }
    return sign | code;
}

}  // namespace

size_t e4m3_scratch_bytes() { return kMatBytes; }

cudaError_t convert_e4m3(Module& m, void* scratch, cudaStream_t stream) {
    if (m.fmt == WFmt::kE4m3) return cudaSuccess;
    if (!scratch) return cudaErrorInvalidValue;
    cudaError_t e;
    if ((e = convert_one(m.down, kE4Mat, scratch, stream)) != cudaSuccess) return e;
    if ((e = convert_one(m.up, kE4Mat, scratch, stream)) != cudaSuccess) return e;
    if (m.inject && (e = convert_one(m.inject, kE4Inj, scratch, stream)) != cudaSuccess) return e;
    m.fmt = WFmt::kE4m3;
    return cudaSuccess;
}

void e4m3_quantize_host(const uint16_t* w, size_t n, uint8_t* codes, uint8_t* exps) {
    for (size_t b = 0; b < n / 32; ++b) {
        float v[32], amax = 0.f;
        for (int i = 0; i < 32; ++i) {
            const uint32_t bits = (uint32_t)w[b * 32 + i] << 16;
            std::memcpy(&v[i], &bits, 4);
            amax = std::fmax(amax, std::fabs(v[i]));
        }
        const int x = block_exp(amax);
        exps[b] = (uint8_t)x;
        for (int i = 0; i < 32; ++i) codes[b * 32 + i] = e4m3_host(v[i] * std::ldexp(1.0f, 15 - x));
    }
}

size_t read_bytes(const Module& m) {
    const bool e4 = m.fmt == WFmt::kE4m3;
    const size_t mat = e4 ? kE4Mat + kE4Mat / 32 : kE4Mat * 2;
    const size_t inj = m.inject ? (e4 ? kE4Inj + kE4Inj / 32 : kE4Inj * 2) : 0;
    return (size_t)kWidth * 2 + 2 * mat + inj;
}

}  // namespace fp4::hc
