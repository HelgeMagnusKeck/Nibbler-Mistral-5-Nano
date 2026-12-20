// pdl.cuh - launches of the Nano engine's own kernels with programmatic dependent launch (lab/graph 1): inside the
// decode graph the next kernel's blocks start while this one runs and a product streams its first weights. Every kernel
// launched through go() calls pdl_begin() before it reads or writes any global memory. NIBBLER_NANO_PDL=0 (read once):
// plain launches, for A B runs of one binary; the values are the same either way. For .cu files only.
#pragma once

#include <cuda_runtime.h>

#include <utility>

#include "src/gpu/kernels.cuh"

namespace fp4::nano::k {

bool pdl_on();   // kernels.cu

// First statement of every kernel launched by go(): let the next kernel launch, then wait until the previous one has
// finished and its writes are visible (both no-ops without the launch attribute).
__device__ __forceinline__ void pdl_begin() {
    gpu::pdl_trigger();
    gpu::pdl_wait();
}

template <class... P, class... A>
cudaError_t go(void (*kernel)(P...), dim3 grid, dim3 block, size_t smem, cudaStream_t s, A&&... args) {
    if (pdl_on()) return gpu::launch_pdl(kernel, grid, block, smem, s, std::forward<A>(args)...);
    kernel<<<grid, block, smem, s>>>(std::forward<A>(args)...);
    return cudaGetLastError();
}

}  // namespace fp4::nano::k
