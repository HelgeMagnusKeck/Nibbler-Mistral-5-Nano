// head.h - the output head of spec 07 in stage 1 (design A15) for 1..32 rows: the full BF16 lm_head product
// (248320 x 2048, canonical K-plan of prod.h) to f32 logits, then per row the argmax, the log-sum-exp and the k
// largest logits with their log-probabilities (ties: larger value first, then the lower token id; design A14).
// PDL kernels, graph-capturable, no allocation; every row's bits are those of the row alone. See README.md.
#pragma once

#include "src/kern/prod/prod.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace fp4::kern {

inline constexpr int kHeadVocab = 248320, kHeadHidden = 2048;
inline constexpr int kHeadMaxRows = 32;
inline constexpr int kHeadMaxK = 32;                  // largest top-k per call (sampler 20, drafter 16, logprobs 20)
inline constexpr int kHeadChunks = 128, kHeadChunk = kHeadVocab / kHeadChunks;   // 1,940 ids per chunk

// Results per row i < n. Rows n..ncap-1 are not written.
struct HeadOut {
    float* logits = nullptr;       // [ncap][ldl] f32 logits z (ldl >= kHeadVocab, ldl % 4 == 0); kept for the sampler
    int ldl = kHeadVocab;
    int* argmax = nullptr;         // [ncap] largest logit, lowest id among equal ones (S07 B3)
    float* max_logit = nullptr;    // [ncap]
    float* lse = nullptr;          // [ncap] log(sum_v exp z_v), f32, fixed summation order
    int* top_id = nullptr;         // [ncap][k] the k largest logits, sorted (value desc, id asc); may be null if k = 0
    float* top_logit = nullptr;    // [ncap][k]
    float* top_logprob = nullptr;  // [ncap][k] top_logit - lse (f32)
};

// Device scratch for up to 32 rows and k <= kHeadMaxK (256-byte aligned base); overwritten by every call.
size_t head_scratch_bytes();

// The whole head: logits = lm_head h (prod, BF16, K-plan prod_chains = 1), then head_select. h rows: f32 (rounded
// to bf16 at the mma input) or bf16 (xf = x16), stride ldh elements. n = ncap, or min(ncap, *n_live) read on the
// device after the previous kernel finished. 0 <= k <= kHeadMaxK. lm_head: BF16 [248320][2048] as shipped.
cudaError_t head(const void* lm_head, XFmt xf, const void* h, int ldh, int ncap, const int* n_live, int k,
                 const HeadOut& out, void* scratch, cudaStream_t stream, bool pdl = true);

// Selection only, on logits already in out.logits (also for logits from elsewhere, e.g. after penalties): two
// kernels, per (row, chunk) then per row.
cudaError_t head_select(int ncap, const int* n_live, int k, const HeadOut& out, void* scratch, cudaStream_t stream,
                        bool pdl = true);

// head_select for the rows j < n with on[j] != 0 only (device int[ncap], read after the PDL wait; nullptr = all
// rows); the other rows' results are not written. The stage-2 head's fallback rows use it (head2.h).
cudaError_t head_select_rows(int ncap, const int* n_live, const int* on, int k, const HeadOut& out, void* scratch,
                             cudaStream_t stream, bool pdl = true);

// The ProdMatrix head() uses for lm_head (for callers that run the product themselves).
ProdMatrix head_matrix(const void* lm_head);

}  // namespace fp4::kern
