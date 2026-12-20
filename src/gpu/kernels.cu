// kernels.cu - fp4_gpu's own kernels: the done-word writer and the read-speed probe.
#include "src/gpu/kernels.cuh"
#include "src/gpu/kernels.h"

namespace fp4::gpu {

namespace {

__global__ void done_kernel(uint32_t* word, uint32_t seq) {
    pdl_wait();
    signal_done(word, seq);
}

__device__ unsigned g_read_sink;   // keeps the probe's loads alive; never read

__global__ void read_kernel(const uint4* __restrict__ p, size_t n) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
    unsigned acc = 0;
    for (; i + 3 * stride < n; i += 4 * stride) {
        const uint4 a = __ldcs(p + i), b = __ldcs(p + i + stride), c = __ldcs(p + i + 2 * stride),
                    d = __ldcs(p + i + 3 * stride);
        acc ^= a.x ^ a.w ^ b.y ^ b.z ^ c.x ^ c.z ^ d.y ^ d.w;
    }
    for (; i < n; i += stride) {
        const uint4 a = __ldcs(p + i);
        acc ^= a.x ^ a.w;
    }
    if (acc == 0x9E3779B9u) g_read_sink = acc;
}

}  // namespace

cudaError_t enqueue_done(cudaStream_t stream, uint32_t* word, uint32_t seq, bool pdl) {
    if (pdl) return launch_pdl(done_kernel, dim3(1), dim3(1), 0, stream, word, seq);
    done_kernel<<<1, 1, 0, stream>>>(word, seq);
    return cudaGetLastError();
}

cudaError_t enqueue_read(const void* p, size_t bytes, int sms, cudaStream_t stream) {
    read_kernel<<<sms * 16, 512, 0, stream>>>(static_cast<const uint4*>(p), bytes / sizeof(uint4));
    return cudaGetLastError();
}

}  // namespace fp4::gpu
