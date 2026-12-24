// mx8ref.h - the reference stage ref_mx8 (lever 59; weights.h PlanOptions::ref_mx8): activation rows rounded to MXFP8
// as Mistral's release feeds its block-scaled 8-bit products, kept as 16-bit values, so our BF16 / f16 products give the
// MXFP8 x MXFP8 sums (in their own order). A reference for quality measurements, never on the served path.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace fp4::nano {

// out[r][c] = p E4M3(in[r][c] / p) for r < n, c < K, per 32 values along K: p the smallest 2^e >= amax / 448 (the
// release's activation rule, its fused read-norm kernel's ceil to UE8M0; 0 for an all-zero group), E4M3 round to
// nearest even (|v / p| <= 448, nothing saturates). Rows of bf16 (f16 false) or f16 values, strides ldi / ldo elements
// (multiples of 8, 16-byte aligned rows), K % 256 == 0; out may equal in. Exact in bf16; in f16 exact but where a
// group's smallest step (p 2^-9) lies below f16's subnormal step 2^-24 (amax below about 0.007): rounded again there.
cudaError_t mx8_rows(bool f16, const uint16_t* in, int ldi, uint16_t* out, int ldo, int K, int n, cudaStream_t s);

}  // namespace fp4::nano
