// pixtral_kernels.h - launchers of the Pixtral encoder's own kernels (pixtral_kernels.cu); the products are
// kern::gemm (kernels.h). Plain C++; BF16 data is passed as uint16_t.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace fp4::vision::pix {

inline constexpr int kHeadDim = 128;
inline constexpr int kPatchK = 592;   // 588 patch values padded to a multiple of 8 for the product

struct RopeFreqs {
    float f[kHeadDim / 2];   // freqs[m] = theta^(-2m / 128), m = 0 .. 63
};

// out[r][0 .. 588) = BF16(in[r][...]), out[r][588 .. 592) = 0.
cudaError_t pad_patches(const float* in, int rows, uint16_t* out, cudaStream_t s);
// y = BF16(x * rsqrt(mean(x^2) + eps) * w), rows of n float32 (n % 4 == 0).
cudaError_t rms_rows(const float* x, const float* w, int rows, int n, float eps, uint16_t* y, cudaStream_t s);
// The same in place, float32 out.
cudaError_t rms_rows_f32(float* x, const float* w, int rows, int n, float eps, cudaStream_t s);
// q and k of qkv [rows][3 * heads * 128] rotated in place: pair j (dims 2j, 2j+1) of a head turns by
// row * f[2j] for j < 32 and by column * f[2(j - 32) + 1] for j >= 32 (patch r: row r / gx, column r % gx).
cudaError_t rope2d(uint16_t* qkv, int rows, int gx, int heads, RopeFreqs f, cudaStream_t s);
// Full attention over all `rows` rows; q, k, v of head h at h * 128, 1 * W + h * 128, 2 * W + h * 128 of qkv rows
// (W = heads * 128); out [rows][W].
cudaError_t attention(const uint16_t* qkv, int rows, int heads, uint16_t* out, cudaStream_t s);
// act[r][i] = BF16(silu(gu[r][i]) * gu[r][f + i]).
cudaError_t swiglu(const uint16_t* gu, int rows, int f, uint16_t* act, cudaStream_t s);
// out[(by, bx)][c * 4 + ky * 2 + kx] = x[(2 by + ky) * gx + 2 bx + kx][c]: torch's unfold of 2 x 2 windows.
cudaError_t unfold2(const uint16_t* x, int gy, int gx, int w, uint16_t* out, cudaStream_t s);

}  // namespace fp4::vision::pix
