// ctalog.h - measurement only: where the CTAs of the product kernels land (SM, start, end), one record per CTA, to
// see how a decode step's kernels spread over the 48 SMs under PDL (src/nano README "CTA placement under PDL").
// The records are written only by builds with FP4_CTALOG defined for CUDA; elsewhere the setters say so.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace fp4::ctalog {

struct Rec {
    uint32_t tu, sm, block, grid, threads, tag;   // tu: the setter's unit (kProd ..); tag: the kernel's own (K, form)
    uint64_t t0, tw, t1;   // %globaltimer at the CTA's start, after its PDL wait (0: none) and at thread 0's end (ns)
};

enum Unit : uint32_t { kProd = 1, kK8 = 2, kExperts = 3, kSparse = 4 };

// rec == nullptr stops the log. cudaErrorNotSupported: this build has no records (FP4_CTALOG not defined).
cudaError_t set_prod(Rec* rec, unsigned* n, unsigned cap);
cudaError_t set_k8(Rec* rec, unsigned* n, unsigned cap);
cudaError_t set_experts(Rec* rec, unsigned* n, unsigned cap);
cudaError_t set_sparse(Rec* rec, unsigned* n, unsigned cap);

}  // namespace fp4::ctalog
