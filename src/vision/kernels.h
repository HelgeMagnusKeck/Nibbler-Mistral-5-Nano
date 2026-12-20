// kernels.h - launchers of the vision tower's own kernels (kernels.cu, attention.cu, gemm.cu): the matrix products
// and the steps between them. Plain C++ without <expected> (the .cu files include it); BF16 data is passed as uint16_t.
// Shapes are those of docs/spec/18-vision-tower.md; the widths are compile-time constants of the checkpoint.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace fp4::vision {

inline constexpr int kHidden = 1152;       // width of the tower
inline constexpr int kHeads = 16;
inline constexpr int kHeadDim = 72;
inline constexpr int kInter = 4304;        // MLP inner width
inline constexpr int kDepth = 27;          // blocks
inline constexpr int kPatch = 16;          // pixels per patch side
inline constexpr int kTemporal = 2;        // frames per patch
inline constexpr int kMerge = 2;           // 2 x 2 patches -> one LM token
inline constexpr int kRow = 3 * kTemporal * kPatch * kPatch;   // 1536 values per patch row
inline constexpr int kMergedWidth = kHidden * kMerge * kMerge; // 4608
inline constexpr int kOut = 2048;          // LM width
inline constexpr int kSide = 48;           // learned position grid 48 x 48
inline constexpr int kRopePairs = kHeadDim / 2;                 // 36 rotated pairs per head
inline constexpr int kAttnRows = 128;      // queries per attention CTA (8 warps x 16)

namespace kern {

using bf16_t = uint16_t;

// One image or video of a batch: its rows are start .. start + t*h*w - 1.
struct ImageDesc {
    int start, t, h, w;
};

// One attention CTA: queries q0 .. q0+127 (clipped to len) of the segment of `len` rows that starts at `start`.
struct AttnTile {
    int start, len, q0, unused;
};

// The 18 rotary inverse frequencies, float32 (spec 4.3).
struct RopeFreqs {
    float f[kRopePairs / 2];
};

// What a product writes: y = x . w^T + bias in BF16, the same through GELU (tanh form, gelu_pytorch_tanh), in
// float32, or added to float32 y (the residual). The bias is BF16 for the BF16 forms, float32 for the others.
enum class GemmOut : uint8_t { bf16, bf16_gelu, f32, f32_add };

// y[n][m] = x[n][k] . w[m][k]^T + bias[m] as `out` says, on BF16 tensor cores with float32 sums (gemm.cu). Any
// n >= 1; k % 8 == 0 and m % 8 == 0; x and w 16-byte aligned, rows contiguous.
cudaError_t gemm(const bf16_t* x, int n, int k, const bf16_t* w, int m, const void* bias, void* y, GemmOut out,
                 cudaStream_t s);

cudaError_t to_bf16(const float* x, bf16_t* y, size_t n, cudaStream_t s);   // n % 4 == 0

// y = LayerNorm(x) * w + b over rows of kHidden; float32 in, BF16 out (eps 1e-6).
cudaError_t layer_norm(const float* x, const float* w, const float* b, bf16_t* y, int rows, cudaStream_t s);

// The merger's GELU (erf form) in place on BF16, n % 8 == 0. The block MLP's tanh form runs in fc1's product (gemm).
cudaError_t gelu_erf(bf16_t* x, size_t n, cudaStream_t s);

// h[r] += the resampled position embedding of row r (bilinear, align_corners), and rope[r][i] = (cos, sin) of the
// rotary angle of pair i of row r, for all `rows` rows described by images[0 .. n_images-1] (device array).
cudaError_t pos_and_rope(const ImageDesc* images, int n_images, int rows, const bf16_t* pos_table, float* h,
                         float2* rope, RopeFreqs freqs, cudaStream_t s);

// Rotates q and k of every head in place in qkv [rows][3 * kHidden] (q at h * 72, k at 1152 + h * 72).
cudaError_t rope_inplace(bf16_t* qkv, const float2* rope, int rows, cudaStream_t s);

// Full (non-causal) attention inside each segment of the tile list, reading q, k, v of each head straight from
// qkv [rows][3 * kHidden]; out [rows][kHidden], head h at h * kHeadDim.
cudaError_t attention(const bf16_t* qkv, const AttnTile* tiles, int n_tiles, bf16_t* out, cudaStream_t s);

}  // namespace kern
}  // namespace fp4::vision
