#include "src/vision/mistral_kernels.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace fp4::vision::mistral::kern {

namespace {

constexpr int kDim = 2048;
constexpr int kHeads = 16;
constexpr int kHeadDim = 128;
constexpr int kInter = 6144;
constexpr int kPairs = kHeadDim / 2;
constexpr int kAxisPairs = kPairs / 2;
constexpr int kThreads = 256;
constexpr int kQueryTile = 64;
constexpr int kPatchValues = 3 * 14 * 14;
constexpr int kPatchStride = (kPatchValues + 7) & ~7;

__device__ __forceinline__ uint16_t to_bits(float x) { return __bfloat16_as_ushort(__float2bfloat16_rn(x)); }

__device__ __forceinline__ float from_bits(uint16_t x) {
    union Bits {
        uint16_t bits;
        __nv_bfloat16 value;
    } b{x};
    return __bfloat162float(b.value);
}

__global__ void convert_kernel(const float* x, uint16_t* y, size_t n) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x)
        y[i] = to_bits(x[i]);
}

__global__ void patch_convert_kernel(const float* x, uint16_t* y, int rows) {
    const size_t count = static_cast<size_t>(rows) * kPatchStride;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t row = i / kPatchStride;
        const int col = static_cast<int>(i % kPatchStride);
        y[i] = col < kPatchValues ? to_bits(x[row * kPatchValues + col]) : 0;
    }
}

__global__ void rms_kernel(const uint16_t* x, const uint16_t* w, uint16_t* y, int rows, int width, float eps) {
    __shared__ float sums[kThreads];
    const int row = blockIdx.x;
    const int t = threadIdx.x;
    if (row >= rows) return;
    const uint16_t* xr = x + static_cast<size_t>(row) * width;
    float sum = 0.f;
    for (int d = t; d < width; d += blockDim.x) {
        const float v = from_bits(xr[d]);
        sum += v * v;
    }
    sums[t] = sum;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (t < step) sums[t] += sums[t + step];
        __syncthreads();
    }
    const float scale = rsqrtf(sums[0] / static_cast<float>(width) + eps);
    uint16_t* yr = y + static_cast<size_t>(row) * width;
    for (int d = t; d < width; d += blockDim.x)
        yr[d] = to_bits(from_bits(xr[d]) * scale * from_bits(w[d]));
}

__global__ void residual_kernel(uint16_t* x, const uint16_t* y, size_t n) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x)
        x[i] = to_bits(from_bits(x[i]) + from_bits(y[i]));
}

__global__ void rope_kernel(uint16_t* qkv, const float2* table, int rows, int height, int width) {
    const int row = blockIdx.x / kHeads;
    const int head = blockIdx.x % kHeads;
    const int pair = threadIdx.x;
    if (row >= rows || pair >= kPairs) return;
    const int y = row / width;
    const int x = row % width;
    if (y >= height) return;
    const int axis = pair < kAxisPairs ? y : x;
    const float2 cs = table[axis * kPairs + pair];
    uint16_t* q0p = qkv + static_cast<size_t>(row) * 3 * kDim + head * kHeadDim + pair;
    uint16_t* q1p = q0p + kPairs;
    uint16_t* k0p = q0p + kDim;
    uint16_t* k1p = q1p + kDim;
    const float q0 = from_bits(*q0p), q1 = from_bits(*q1p);
    const float k0 = from_bits(*k0p), k1 = from_bits(*k1p);
    *q0p = to_bits(q0 * cs.x - q1 * cs.y);
    *q1p = to_bits(q0 * cs.y + q1 * cs.x);
    *k0p = to_bits(k0 * cs.x - k1 * cs.y);
    *k1p = to_bits(k0 * cs.y + k1 * cs.x);
}

__global__ void softmax_kernel(float* scores, int rows, int query_rows) {
    __shared__ float reduce[kThreads];
    const int query = blockIdx.x;
    const int head = blockIdx.y;
    const int t = threadIdx.x;
    if (query >= query_rows) return;
    float* row = scores + (static_cast<size_t>(head) * query_rows + query) * rows;
    constexpr float scale = 0.08838834764831845f;
    float local_max = -FLT_MAX;
    for (int k = t; k < rows; k += blockDim.x) local_max = fmaxf(local_max, row[k] * scale);
    reduce[t] = local_max;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (t < step) reduce[t] = fmaxf(reduce[t], reduce[t + step]);
        __syncthreads();
    }
    const float maxv = reduce[0];
    float local_sum = 0.f;
    for (int k = t; k < rows; k += blockDim.x) {
        const float v = __expf(row[k] * scale - maxv);
        row[k] = v;
        local_sum += v;
    }
    reduce[t] = local_sum;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step >>= 1) {
        if (t < step) reduce[t] += reduce[t + step];
        __syncthreads();
    }
    const float inv = 1.f / reduce[0];
    for (int k = t; k < rows; k += blockDim.x) row[k] *= inv;
}

__global__ void f32_to_bf16_kernel(const float* x, uint16_t* y, size_t n) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x)
        y[i] = to_bits(x[i]);
}

__global__ void pack_attention_kernel(const uint16_t* packed, uint16_t* output, int rows, int query_rows, int query_start) {
    const size_t count = static_cast<size_t>(query_rows) * kDim;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int query = static_cast<int>(i / kDim);
        const int dim = static_cast<int>(i % kDim);
        const int head = dim / kHeadDim;
        const int lane = dim % kHeadDim;
        output[static_cast<size_t>(query_start + query) * kDim + dim] =
            packed[(static_cast<size_t>(head) * query_rows + query) * kHeadDim + lane];
    }
    (void)rows;
}

__global__ void swiglu_kernel(const uint16_t* x, uint16_t* y, int rows) {
    const size_t n = static_cast<size_t>(rows) * kInter;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t row = i / kInter;
        const size_t col = i % kInter;
        const float gate = from_bits(x[row * (2 * kInter) + col]);
        const float up = from_bits(x[row * (2 * kInter) + kInter + col]);
        const float silu = gate / (1.f + __expf(-gate));
        y[i] = to_bits(silu * up);
    }
}

__global__ void merge_kernel(const uint16_t* x, uint16_t* y, int height, int width) {
    constexpr int kMerged = 4 * kDim;
    const int out_h = height / 2, out_w = width / 2;
    const size_t total = static_cast<size_t>(out_h) * out_w * kMerged;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t token = i / kMerged;
        const int lane = static_cast<int>(i % kMerged);
        const int channel = lane / 4;
        const int patch = lane % 4;
        const int yoff = patch / 2, xoff = patch % 2;
        const int py = static_cast<int>(token / out_w) * 2 + yoff;
        const int px = static_cast<int>(token % out_w) * 2 + xoff;
        const size_t source = (static_cast<size_t>(py) * width + px) * kDim + channel;
        y[i] = x[source];
    }
}

int blocks_for(size_t n) {
    return static_cast<int>(std::min<size_t>((n + kThreads - 1) / kThreads, 65535));
}

}  // namespace

cudaError_t to_bf16(const float* x, uint16_t* y, size_t n, cudaStream_t stream) {
    if (!x || !y || n == 0) return cudaErrorInvalidValue;
    convert_kernel<<<blocks_for(n), kThreads, 0, stream>>>(x, y, n);
    return cudaGetLastError();
}

cudaError_t patch_to_bf16(const float* x, uint16_t* y, int rows, cudaStream_t stream) {
    if (!x || !y || rows < 1) return cudaErrorInvalidValue;
    patch_convert_kernel<<<blocks_for(static_cast<size_t>(rows) * kPatchStride), kThreads, 0, stream>>>(x, y, rows);
    return cudaGetLastError();
}

cudaError_t rms_norm(const uint16_t* x, const uint16_t* weight, uint16_t* y, int rows, int width, float eps,
                     cudaStream_t stream) {
    if (!x || !weight || !y || rows < 1 || width < 8 || width % 8 || !(eps > 0.f)) return cudaErrorInvalidValue;
    rms_kernel<<<rows, kThreads, 0, stream>>>(x, weight, y, rows, width, eps);
    return cudaGetLastError();
}

cudaError_t residual(uint16_t* x, const uint16_t* y, int rows, int width, cudaStream_t stream) {
    if (!x || !y || rows < 1 || width < 1) return cudaErrorInvalidValue;
    const size_t n = static_cast<size_t>(rows) * width;
    residual_kernel<<<blocks_for(n), kThreads, 0, stream>>>(x, y, n);
    return cudaGetLastError();
}

cudaError_t rope(uint16_t* qkv, const float2* table, int rows, int height, int width, cudaStream_t stream) {
    if (!qkv || !table || rows != height * width || height < 1 || width < 1) return cudaErrorInvalidValue;
    rope_kernel<<<rows * kHeads, kPairs, 0, stream>>>(qkv, table, rows, height, width);
    return cudaGetLastError();
}

cublasStatus_t attention(cublasHandle_t handle, const uint16_t* qkv, float* scores, uint16_t* probabilities,
                         uint16_t* packed_output, int rows, int query_rows, int query_start, cudaStream_t stream) {
    if (!handle || !qkv || !scores || !probabilities || !packed_output || rows < 1 || query_rows < 1 ||
        query_rows > kQueryTile || query_start < 0 || query_start + query_rows > rows)
        return CUBLAS_STATUS_INVALID_VALUE;
    const float alpha_qk = 1.f;
    const float beta = 0.f;
    cublasStatus_t status = cublasSetStream(handle, stream);
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    status = cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, query_rows, kHeadDim, &alpha_qk,
        qkv + kDim, CUDA_R_16BF, 3 * kDim, kHeadDim,
        qkv + static_cast<size_t>(query_start) * 3 * kDim, CUDA_R_16BF, 3 * kDim, kHeadDim,
        &beta, scores, CUDA_R_32F, rows, static_cast<long long>(rows) * query_rows, kHeads, CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (status != CUBLAS_STATUS_SUCCESS) return status;
    softmax_kernel<<<dim3(query_rows, kHeads), kThreads, 0, stream>>>(scores, rows, query_rows);
    if (cudaGetLastError() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;
    const size_t prob_count = static_cast<size_t>(kHeads) * query_rows * rows;
    f32_to_bf16_kernel<<<blocks_for(prob_count), kThreads, 0, stream>>>(scores, probabilities, prob_count);
    if (cudaGetLastError() != cudaSuccess) return CUBLAS_STATUS_EXECUTION_FAILED;
    const float alpha_pv = 1.f;
    return cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_N, kHeadDim, query_rows, rows, &alpha_pv,
        qkv + 2 * kDim, CUDA_R_16BF, 3 * kDim, kHeadDim,
        probabilities, CUDA_R_16BF, rows, static_cast<long long>(rows) * query_rows,
        &beta, packed_output, CUDA_R_16BF, kHeadDim, static_cast<long long>(kHeadDim) * query_rows,
        kHeads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

cudaError_t pack_attention(const uint16_t* packed, uint16_t* output, int rows, int query_rows, int query_start,
                           cudaStream_t stream) {
    if (!packed || !output || rows < 1 || query_rows < 1 || query_start < 0 || query_start + query_rows > rows)
        return cudaErrorInvalidValue;
    const size_t count = static_cast<size_t>(query_rows) * kDim;
    pack_attention_kernel<<<blocks_for(count), kThreads, 0, stream>>>(packed, output, rows, query_rows, query_start);
    return cudaGetLastError();
}

cudaError_t swiglu(const uint16_t* x, uint16_t* y, int rows, int width, cudaStream_t stream) {
    if (!x || !y || rows < 1 || width != kInter) return cudaErrorInvalidValue;
    const size_t n = static_cast<size_t>(rows) * width;
    swiglu_kernel<<<blocks_for(n), kThreads, 0, stream>>>(x, y, rows);
    return cudaGetLastError();
}

cudaError_t merge(const uint16_t* x, uint16_t* y, int height, int width, cudaStream_t stream) {
    if (!x || !y || height < 2 || width < 2 || height % 2 || width % 2) return cudaErrorInvalidValue;
    const size_t n = static_cast<size_t>(height / 2) * (width / 2) * 4 * kDim;
    merge_kernel<<<blocks_for(n), kThreads, 0, stream>>>(x, y, height, width);
    return cudaGetLastError();
}

}  // namespace fp4::vision::mistral::kern
