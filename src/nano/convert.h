// convert.h - the load-time kernels for Nano's checkpoint (convert.cu): the copy kernel for 2-byte-aligned tensors, and
// the trunk4 quantizer (BF16 matrix -> NVFP4 in kern/prod's fragment order). The quantizer's rounding is in inline
// functions here that host and device share, so a host reference (tests/nano/load_check) rebuilds the same bytes.
// Plain types: host C++ and CUDA.
#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "src/load/convert.h"

#if defined(__CUDACC__)
#define FP4_NANO_HD __host__ __device__
#else
#define FP4_NANO_HD
#endif

namespace fp4::nano {

// Every piece of the block: tofs, src and bytes even; layout kAsStored or kFp4Codes (cols = K). Asynchronous.
cudaError_t enqueue_convert16(const load::GpuPiece* pieces, uint32_t count, const uint8_t* block, cudaStream_t stream);

// ---- trunk4: NVFP4 at load (round to nearest; per 16 values an E4M3 scale, per matrix one f32 scale2)

// scale2 of a matrix whose largest |w| is amax: its largest block then gets E4M3's largest scale, 448 (6 x 448 = 2,688).
FP4_NANO_HD inline float nvfp4_scale2(float amax) { return amax > 0.f ? amax / 2688.f : 1.f; }

// E4M3 (OCP "fn": bias 7, no infinities, 448 the largest) of x >= 0, round to nearest even, saturating at 448.
FP4_NANO_HD inline uint8_t e4m3_rn(float x) {
    if (!(x > 0.f)) return 0;
    if (x >= 464.f) return 0x7E;   // 464 is the tie of 448 and 480 (not finite): the even mantissa, 448
    int e;
    (void)frexpf(x, &e);
    int E = e - 1 < -6 ? -6 : e - 1;   // x in [2^E, 2^(E+1)); below 2^-6 the subnormal quantum 2^-9
    int m = static_cast<int>(rintf(x / ldexpf(1.f, E - 3)));   // a division by a power of two: exact
    if (m >= 16) ++E, m = 8;
    if (m < 8) return static_cast<uint8_t>(m);   // subnormal (or 0)
    return static_cast<uint8_t>(((E + 7) << 3) | (m - 8));
}
FP4_NANO_HD inline float e4m3_value(uint8_t b) {
    const int E = (b >> 3) & 15, m = b & 7;
    return E == 0 ? ldexpf(static_cast<float>(m), -9) : ldexpf(static_cast<float>(8 + m), E - 10);
}
// E2M1 code of v: the nearest of 0, 0.5, 1, 1.5, 2, 3, 4, 6 (ties to the even code, beyond 6: 6), sign in bit 3 (never -0).
FP4_NANO_HD inline uint32_t e2m1_rn(float v) {
    const float a = fabsf(v);
    const uint32_t m = a <= 0.25f ? 0u : a < 0.75f ? 1u : a <= 1.25f ? 2u : a < 1.75f ? 3u : a <= 2.5f ? 4u : a < 3.5f ? 5u : a <= 5.f ? 6u : 7u;
    return (v < 0.f && m ? 8u : 0u) | m;
}
FP4_NANO_HD inline float e2m1_value(uint32_t c) {
    const uint32_t m = c & 7u;
    const float v = m < 4u ? 0.5f * static_cast<float>(m) : (m == 4u ? 2.f : m == 5u ? 3.f : m == 6u ? 4.f : 6.f);
    return c & 8u ? -v : v;
}
// Squared error of 16 values under the block scale byte b, codes rounded to nearest. One rounding per operation (nano's
// device code is built with --fmad=false), so host and device agree.
FP4_NANO_HD inline float nvfp4_block_err(const float x[16], uint8_t b, float scale2) {
    const float sv = e4m3_value(b) * scale2;
    float err = 0.f;
    for (int j = 0; j < 16; ++j) {
        const float q = sv > 0.f ? e2m1_value(e2m1_rn(x[j] / sv)) * sv : 0.f;
        const float d = x[j] - q;
        const float d2 = d * d;
        err = err + d2;
    }
    return err;
}
// One block of 16 values (exact BF16 values as f32): returns its E4M3 scale byte and sets codes[0] (values 0..7) and
// codes[1] (8..15), value j in bits 4 (j % 8) .. +3 (the checkpoint's order: two codes a byte, the even one low). The
// byte: e4m3(amax / 6 / scale2) (RTN); with search, of it and its two neighbours the one of least squared error
// (RTN's on a tie, then the lower).
FP4_NANO_HD inline uint8_t nvfp4_block(const float x[16], float scale2, bool search, uint32_t codes[2]) {
    float a = 0.f;
    for (int j = 0; j < 16; ++j) a = fmaxf(a, fabsf(x[j]));
    const uint8_t b0 = e4m3_rn(a / 6.f / scale2);
    uint8_t best = b0;
    if (search && b0 != 0) {
        float best_err = nvfp4_block_err(x, b0, scale2);
        for (int b = b0 - 1; b <= b0 + 1; b += 2) {
            if (b < 1 || b > 0x7E) continue;
            const float e = nvfp4_block_err(x, static_cast<uint8_t>(b), scale2);
            if (e < best_err) best_err = e, best = static_cast<uint8_t>(b);
        }
    }
    const float sv = e4m3_value(best) * scale2;
    codes[0] = codes[1] = 0;
    for (int j = 0; j < 16; ++j) codes[j >> 3] |= (sv > 0.f ? e2m1_rn(x[j] / sv) : 0u) << (4 * (j & 7));
    return best;
}

// *amax_bits (device; zeroed before, in stream order) = max over n BF16 values of their magnitude bits (they order as
// the magnitudes; there is no NaN in weights). n % 8 == 0, w 16-byte aligned. Asynchronous.
cudaError_t nvfp4_amax(const uint16_t* w, uint64_t n, unsigned* amax_bits, cudaStream_t stream);
// BF16 [M][K] row-major (16-byte aligned) -> codes (M K / 2 bytes) and E4M3 scales (M K / 16) in kern/prod's fragment
// order (prod.h "Layouts", src/load/fragment.h), each block by nvfp4_block under nvfp4_scale2(the BF16 value of
// *amax_bits); *scale2 (device) gets that scale2. M % 16 == 0, K % 256 == 0. Asynchronous.
cudaError_t nvfp4_quantize(const uint16_t* w, int M, int K, const unsigned* amax_bits, uint8_t* codes, uint8_t* scales, float* scale2,
                           bool search, cudaStream_t stream);

}  // namespace fp4::nano
