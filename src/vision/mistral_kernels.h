#pragma once

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <cstdint>

namespace fp4::vision::mistral::kern {

cudaError_t to_bf16(const float* x, uint16_t* y, size_t n, cudaStream_t stream);
cudaError_t patch_to_bf16(const float* x, uint16_t* y, int rows, cudaStream_t stream);
cudaError_t rms_norm(const uint16_t* x, const uint16_t* weight, uint16_t* y, int rows, int width, float eps,
                     cudaStream_t stream);
cudaError_t residual(uint16_t* x, const uint16_t* y, int rows, int width, cudaStream_t stream);
cudaError_t rope(uint16_t* qkv, const float2* table, int rows, int height, int width, cudaStream_t stream);
cublasStatus_t attention(cublasHandle_t handle, const uint16_t* qkv, float* scores, uint16_t* probabilities,
                         uint16_t* packed_output, int rows, int query_rows, int query_start, cudaStream_t stream);
cudaError_t pack_attention(const uint16_t* packed, uint16_t* output, int rows, int query_rows, int query_start,
                           cudaStream_t stream);
cudaError_t swiglu(const uint16_t* x, uint16_t* y, int rows, int width, cudaStream_t stream);
cudaError_t merge(const uint16_t* x, uint16_t* y, int height, int width, cudaStream_t stream);

}  // namespace fp4::vision::mistral::kern
