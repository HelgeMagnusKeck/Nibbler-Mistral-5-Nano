// hess.h - nano_hess's GPU part (hess.cu): H += X^T X of BF16 rows in f32, for the trunk4 calibration. Only the
// 128 x 128 tiles on and above the diagonal are summed (H is symmetric), packed: tile b = the b-th pair (ti, tj >= ti)
// in row order, each 128 x 128 row-major.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace fp4::nano::test {

// Floats of the packed upper tiles of a K x K matrix (K % 128 == 0).
size_t hess_packed_floats(int K);
// H (packed, device) += X^T X over rows 0 .. n-1 of x [n][K] BF16 (row stride ld, ld % 8 == 0). Asynchronous.
cudaError_t hess_accum(const uint16_t* x, int ld, int K, int n, float* H, cudaStream_t s);
// The packed tiles -> a full K x K row-major matrix (host), the tiles below the diagonal 0.
void hess_unpack(const float* packed, int K, float* full);

}  // namespace fp4::nano::test
