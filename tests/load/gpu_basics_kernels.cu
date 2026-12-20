// gpu_basics_kernels.cu - a chain of PDL kernels for gpu_basics: each one triggers its dependents first, waits,
// then folds the previous kernel's value into its own slot. A wrong dependency shows as a wrong chain value.
#include "src/gpu/kernels.cuh"

namespace fp4::test {

namespace {
__global__ void chain_kernel(uint32_t* values, int k, const uint32_t* step) {
    gpu::pdl_trigger();
    gpu::pdl_wait();
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const uint32_t prev = k == 0 ? *step : values[k - 1];
        values[k] = prev * 2654435761u + static_cast<uint32_t>(k);
    }
}
}  // namespace

cudaError_t enqueue_chain(uint32_t* values, int kernels, const uint32_t* step, cudaStream_t stream) {
    for (int k = 0; k < kernels; ++k)
        if (cudaError_t e = gpu::launch_pdl(chain_kernel, dim3(48), dim3(128), 0, stream, values, k, step); e != cudaSuccess)
            return e;
    return cudaSuccess;
}

}  // namespace fp4::test
