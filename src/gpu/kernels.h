// kernels.h - the few kernels fp4_gpu itself owns, as plain launch functions (usable from C++23 host code and
// from .cu files alike; no Result here because nvcc compiles C++20).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace fp4::gpu {

// One thread: fence, then *word = seq. The end of a round when its last kernel does not do it itself.
cudaError_t enqueue_done(cudaStream_t stream, uint32_t* word, uint32_t seq, bool pdl);

// Reads `bytes` at `p` with 16-byte streaming loads and nothing else: the read-speed probe of placement checks.
cudaError_t enqueue_read(const void* p, size_t bytes, int sms, cudaStream_t stream);

}  // namespace fp4::gpu
