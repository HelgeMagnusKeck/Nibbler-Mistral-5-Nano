// sample_dev.h - the sampler's candidates found on the GPU: per logits row the maximum, every token that can still be
// drawn (within min-p of the maximum, else within the host sampler's 40 temperature units) and, for top-p, the sum it
// normalises by. Only these few KB per row reach the host (in pinned mapped memory, no copy), where sample.h draws
// from tens of tokens instead of copying the 1 MB row and sorting the whole vocabulary (30 tok/s sampled, 2026-12-18).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace fp4::nano {

inline constexpr int kCandCap = 1024;      // candidates kept per row; more: the row is read whole on the host
inline constexpr int kCandMaxRows = 288;   // rows per call (32 slots x a window of 9, 8 slots x a copy window of 36)

struct CandHead {
    int32_t count = 0;   // candidates found (may exceed kCandCap: then only kCandCap were stored); -1: row skipped
    float max = 0.0f;    // the row's largest logit
    double sum = 0.0;    // with want_sum: sum of exp((z - max) / T) over z >= max - 40 T
};

// Per row r < n: T[r] <= 0 skips the row; the candidates are the z >= max + rel[r] (unsorted).
struct CandArgs {
    const float* logits = nullptr;
    int ld = 0, V = 0, n = 0;
    float T[kCandMaxRows];
    float rel[kCandMaxRows];
    unsigned char want_sum[kCandMaxRows];
};

// Pinned mapped host buffers for rows x (head, kCandCap values, kCandCap ids); the kernel writes them directly.
class CandBuffers {
public:
    CandBuffers() = default;
    ~CandBuffers() { release(); }
    CandBuffers(const CandBuffers&) = delete;
    CandBuffers& operator=(const CandBuffers&) = delete;

    cudaError_t alloc(int rows);
    void release();
    int rows() const noexcept { return rows_; }
    const CandHead& head(int r) const noexcept { return head_[r]; }
    const float* vals(int r) const noexcept { return vals_ + static_cast<size_t>(r) * kCandCap; }
    const int32_t* ids(int r) const noexcept { return ids_ + static_cast<size_t>(r) * kCandCap; }

    // Launch on s; the results are valid after s has been synchronised.
    cudaError_t find(const CandArgs& a, cudaStream_t s);

private:
    int rows_ = 0;
    CandHead* head_ = nullptr;
    float* vals_ = nullptr;
    int32_t* ids_ = nullptr;
};

}  // namespace fp4::nano
