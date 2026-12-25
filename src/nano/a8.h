// a8.h - options prompt_a8 / prompt_t4x2 (forward.h): the clamped squared ReLU in front of a K8 (NVFP4) dense /
// shared w2 with the int8 (A4) quantization of its rows fused in (one pass over the f32 hidden, no bf16 rows in
// between): the codes and scales kern/prod's quantization would give for the bf16 rows k::sqrelu writes. Included by
// host C++ and the .cu file.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace fp4::nano::k {

// v = bf16(relu(16 tanh(bf16(h) / 16))^2) (act::sqrelu) for rows [n][cols] of h, quantized as k8.h's
// prod8a8_quantize (groups false: one scale per row, xs[n], codes in k order) or prod8g_quantize (groups true: a
// power-of-two scale per 32 values, xs[n][cols / 32], codes in group order) quantize the bf16 rows of those values.
// cols % 1024 == 0 (4,096: shared expert, 12,288: dense FFN); ldq % 16 == 0. Graph-capturable, no allocation.
cudaError_t sqrelu_a8(const float* h, int ldh, int n, int cols, int8_t* q, int ldq, float* xs, bool groups, cudaStream_t s);

// The same values as A4 rows (kern/prod prod.h a4_row_bytes, prod_a4_quantize of the bf16 rows): q [n] rows of ldq bytes
// (ldq % 16 == 0, >= a4_row_bytes(cols)), units u[n]. cols: Nano's 4,096 and 12,288, Flash's 7,168 and 22,528.
cudaError_t sqrelu_a4(const float* h, int ldh, int n, int cols, uint8_t* q, int ldq, float* u, cudaStream_t s);

}  // namespace fp4::nano::k
