// sample_dev.cu - the candidate kernel of sample_dev.h: one block of 1,024 threads per row, two passes over the
// 262,144 logits (1 MB a row, a few microseconds): the maximum, then the candidates by an atomic counter (the host
// sorts them, so their order here does not matter) and, when top-p needs it, the sum of the row's weights.
#include "src/nano/sample_dev.h"

#include <cmath>

namespace fp4::nano {

namespace {

constexpr int kThreads = 1024;

struct Out {
    CandHead* head;
    float* vals;
    int32_t* ids;
};

__global__ void __launch_bounds__(kThreads) cand_kernel(const CandArgs a, const Out o) {
    const int r = blockIdx.x;
    const float T = a.T[r];
    if (T <= 0.0f) {
        if (threadIdx.x == 0) o.head[r].count = -1;
        return;
    }
    const float* z = a.logits + static_cast<size_t>(r) * a.ld;
    __shared__ float wmax[kThreads / 32];
    __shared__ double wsum[kThreads / 32];
    __shared__ int cnt;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < a.V; i += kThreads) m = fmaxf(m, z[i]);
    for (int d = 16; d > 0; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
    if (lane == 0) wmax[warp] = m;
    if (threadIdx.x == 0) cnt = 0;
    __syncthreads();
    m = wmax[lane];
    for (int d = 16; d > 0; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
    // the host sampler's own bounds, in its float arithmetic: m - 40 T, and the caller's (tighter) m + rel
    const float floor = m + a.rel[r], floor40 = m - 40.0f * T;
    const bool want = a.want_sum[r] != 0;
    float* vals = o.vals + static_cast<size_t>(r) * kCandCap;
    int32_t* ids = o.ids + static_cast<size_t>(r) * kCandCap;
    double s = 0.0;
    for (int i = threadIdx.x; i < a.V; i += kThreads) {
        const float v = z[i];
        if (v >= floor) {
            const int k = atomicAdd(&cnt, 1);
            if (k < kCandCap) vals[k] = v, ids[k] = i;
        }
        if (want && v >= floor40) s += exp(static_cast<double>(v - m) / T);
    }
    if (want) {
        for (int d = 16; d > 0; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
        if (lane == 0) wsum[warp] = s;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0.0;
        if (want)
            for (int w = 0; w < kThreads / 32; ++w) t += wsum[w];
        o.head[r].count = cnt;
        o.head[r].max = m;
        o.head[r].sum = t;
    }
}

}  // namespace

cudaError_t CandBuffers::alloc(int rows) {
    release();
    if (rows < 1 || rows > kCandMaxRows) return cudaErrorInvalidValue;
    void *h = nullptr, *v = nullptr, *i = nullptr;
    cudaError_t e = cudaHostAlloc(&h, sizeof(CandHead) * static_cast<size_t>(rows), cudaHostAllocMapped);
    if (e == cudaSuccess) e = cudaHostAlloc(&v, sizeof(float) * kCandCap * static_cast<size_t>(rows), cudaHostAllocMapped);
    if (e == cudaSuccess) e = cudaHostAlloc(&i, sizeof(int32_t) * kCandCap * static_cast<size_t>(rows), cudaHostAllocMapped);
    head_ = static_cast<CandHead*>(h), vals_ = static_cast<float*>(v), ids_ = static_cast<int32_t*>(i);
    if (e != cudaSuccess) {
        release();
        return e;
    }
    rows_ = rows;
    return cudaSuccess;
}

void CandBuffers::release() {
    if (head_) cudaFreeHost(head_);
    if (vals_) cudaFreeHost(vals_);
    if (ids_) cudaFreeHost(ids_);
    head_ = nullptr, vals_ = nullptr, ids_ = nullptr, rows_ = 0;
}

cudaError_t CandBuffers::find(const CandArgs& a, cudaStream_t s) {
    if (a.n < 1 || a.n > rows_) return cudaErrorInvalidValue;
    Out o{};
    cudaError_t e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&o.head), head_, 0);
    if (e == cudaSuccess) e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&o.vals), vals_, 0);
    if (e == cudaSuccess) e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&o.ids), ids_, 0);
    if (e != cudaSuccess) return e;
    cand_kernel<<<a.n, kThreads, 0, s>>>(a, o);
    return cudaGetLastError();
}

}  // namespace fp4::nano
