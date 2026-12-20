// tower.h - the Qwen4 vision tower on the GPU (docs/spec/18-vision-tower.md): patch rows of images and videos in,
// one 2048-wide LM embedding per 2 x 2 patches out. The BF16 weights are read once from the checkpoint into one
// device allocation; everything runs on our own kernels (kernels.h): products on BF16 tensor cores with FP32 sums.
//
// Use:  auto tower = vision::Tower::load({.model_dir = dir, .max_rows = 16384}, stream);
//       auto tokens = (*tower)->encode(rows, false, grids, stream);    // enqueues; rows = float32 [N][1536]
//       (*tower)->copy_output(host, *tokens, stream);                   // or read output() on the device
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/gpu/result.h"
#include "src/model/paths.h"
#include "src/vision/kernels.h"

namespace fp4::vision {

// One image or video in patches: t temporal patches (frame pairs), h rows, w columns; h and w even.
struct Grid {
    int t = 1, h = 0, w = 0;
};
inline int64_t rows_of(const Grid& g) { return static_cast<int64_t>(g.t) * g.h * g.w; }
inline int64_t tokens_of(const Grid& g) { return rows_of(g) / (kMerge * kMerge); }

struct TowerOptions {
    std::filesystem::path model_dir = model::dev_model_dir();
    int max_rows = 16384;   // patch rows of one encode() call, all its grids together: sizes the workspace
};

struct MemoryUse {
    uint64_t weights = 0;     // device: matrices and biases BF16 as stored, LayerNorm parameters as float32
    uint64_t workspace = 0;   // device: activations for max_rows, tables
};

class Tower {
public:
    // Reads config.json (checks every vision_config value the kernels assume), the 333 model.visual.* tensors,
    // and allocates the workspace. Uses `stream` for the uploads and returns when they are done.
    static Result<std::unique_ptr<Tower>> load(const TowerOptions& options, cudaStream_t stream);
    ~Tower();
    Tower(const Tower&) = delete;
    Tower& operator=(const Tower&) = delete;

    // Enqueues the tower for `grids` on `stream` and returns the number of LM tokens (rows / 4), in the order of
    // the rows. patches: float32 [rows][1536] in the order of spec section 1.1, in host memory or (on_device) in
    // device memory; host memory is copied before encode returns. Not thread-safe: one call at a time, and the
    // output is valid until the next call. `blocks` < kDepth stops after that many blocks without the merger
    // (tests compare hidden() then).
    Result<int> encode(const float* patches, bool on_device, std::span<const Grid> grids, cudaStream_t stream,
                       int blocks = kDepth);

    // Device BF16 [tokens][2048]: token j of a grid (in the order of the grids) is merged row (j % (h/2 * w/2)) /
    // (w/2), column j % (w/2) of temporal patch j / (h/2 * w/2): row-major over the merged grid, frame pair by pair.
    const kern::bf16_t* output() const noexcept { return out_; }
    const float* hidden() const noexcept { return h_; }     // device float32 [rows][1152], the residual stream
    // Copies the first `tokens` rows of output() to `host` as float32 and waits for `stream`.
    Result<void> copy_output(float* host, int tokens, cudaStream_t stream) const;

    // Measurements only: with profiling on, encode() records an event after every step; profile_report() waits
    // for the last encode and gives ms per kind of step, summed over the blocks.
    Result<void> set_profile(bool on);
    std::string profile_report() const;

    MemoryUse memory() const noexcept { return mem_; }
    int max_rows() const noexcept { return max_rows_; }
    double load_seconds() const noexcept { return load_s_; }

private:
    Tower() = default;
    struct BlockW {
        const kern::bf16_t *qkv, *proj, *fc1, *fc2, *qkv_b, *fc1_b;   // BF16-out products keep a BF16 bias
        const float *n1w, *n1b, *n2w, *n2b, *proj_b, *fc2_b;
    };
    // What a product writes (kern::GemmOut): BF16 (BF16 bias), BF16 through the tanh GELU, float32 (float32 bias), or
    // float32 added to y.
    using Out = kern::GemmOut;
    // y[n][m] = x[n][k] . w[m][k]^T + bias[m] as `out` says.
    Result<void> gemm(const kern::bf16_t* x, int n, int k, const kern::bf16_t* w, int m, const void* bias, void* y,
                      Out out, cudaStream_t stream);

    int max_rows_ = 0;
    double load_s_ = 0;
    MemoryUse mem_;
    void* weights_ = nullptr;   // one cudaMalloc: BF16 matrices, then the float32 vectors
    void* work_ = nullptr;      // one cudaMalloc: every activation buffer and table

    const kern::bf16_t *patch_w_ = nullptr, *pos_ = nullptr, *m1_ = nullptr, *m2_ = nullptr, *m1_b_ = nullptr,
                       *m2_b_ = nullptr;
    const float *patch_b_ = nullptr, *mnw_ = nullptr, *mnb_ = nullptr;
    BlockW blocks_[kDepth]{};
    kern::RopeFreqs freqs_{};

    float* h_ = nullptr;
    kern::bf16_t* x_ = nullptr;
    unsigned char* big_ = nullptr;
    float2* rope_ = nullptr;
    kern::bf16_t* out_ = nullptr;
    kern::ImageDesc* images_ = nullptr;
    kern::AttnTile* tiles_ = nullptr;
    size_t big_stride_ = 0;   // max_rows rounded up: offsets inside big_ are multiples of it
    std::vector<cudaEvent_t> prof_events_;   // empty: profiling off
    std::vector<int> prof_steps_;
    int prof_used_ = 0;
    std::vector<kern::ImageDesc> host_images_;
    std::vector<kern::AttnTile> host_tiles_;
};

}  // namespace fp4::vision
