// noise.h - nano_kl --noise: what a coarser format of the body would do to the answers, before there is one. Every FP4 code v
// of an NVFP4 matrix becomes the level nearest to v + g, g normal, so that the matrix changes by about `energy` of its own.
#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace fp4::nano::test {
// codes: bytes of two FP4 (E2M1) values, device, changed in place. sum (host): [0] += change^2, [1] += value^2, in code units.
cudaError_t fp4_noise(uint8_t* codes, size_t bytes, double energy, uint64_t seed, double sum[2]);
}  // namespace fp4::nano::test
