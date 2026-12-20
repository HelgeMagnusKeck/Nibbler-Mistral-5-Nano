// expert.h - the load-time conversion of the routed experts from MXFP4 (E8M0 scale per 32) to NVFP4 (E4M3 per 16,
// one f32 scale2 per matrix; docs/nano/08 3.3), in place. Plain types: included by host C++ and CUDA.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace fp4::nano {

// counters[0] blocks re-rounded (scale below E4M3's range relative to scale2), [1] codes those changed.
// For each of `matrices` expert matrices (expert slot = m / 2, w1 for even m, w2 for odd): its E8M0 scales lie as
// shipped ([rows][K/32]) in the first half of its scale slot, its codes already in fragment order. scale2 =
// 2^(max E8M0 - 127 - 8), so the largest block scale is E4M3 256 and every block within 2^-17 of it is exact; the
// slot is rewritten as E4M3 in fragment order. Smaller blocks get the smallest E4M3 scale (2^-9) and their codes
// re-rounded to it (most become 0).
cudaError_t experts_to_nvfp4(uint8_t* codes, uint8_t* scales, float* scale2, int matrices,
                             unsigned long long* counters, cudaStream_t stream);

}  // namespace fp4::nano
