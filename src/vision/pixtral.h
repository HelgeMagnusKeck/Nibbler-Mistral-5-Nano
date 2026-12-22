// pixtral.h - Mistral 5's image encoder on the GPU (params.json vision_encoder; the release's Pixtral encoder with
// its 2 x 2 patch merger and the vision-language adapter): patch rows of 14 x 14 pixels in (media.h, section
// Pixtral), one LM-wide row (3072) per 2 x 2 patches out, BF16. The BF16 weights are read once from the consolidated
// checkpoint into one device allocation; every step runs on our own kernels: the products on kern::gemm (BF16
// tensor cores, FP32 sums), attention in one pass with an online softmax (head dim 128).
//
// One layer:  x += wo . attn(rope2d(wq|wk|wv . rms(x)));  x += w2 . (silu(w1 . rms(x)) * (w3 . rms(x)))
// Then:       rms(x) with pre_mm_projector_norm -> 2 x 2 unfold (channel-major) -> merging_layer -> w_in -> GELU
//             (tanh) -> w_out.
// x is float32 (the residual stream); the products read BF16.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

#include "src/gpu/result.h"

namespace fp4::vision {

// The encoder's shape, from params.json (checked against what the kernels are built for).
struct PixtralConfig {
    int hidden = 2048, inter = 6144, layers = 30, heads = 16, patch = 14, image_size = 1540, merge = 2;
    int lm_width = 3072;   // the text model's dim: the adapter's output
    float theta = 10000.f, eps = 1e-5f, text_eps = 1e-5f;
    int image_token = 10, break_token = 12, end_token = 13;
};

// Reads params.json's vision_encoder (and the text model's dim and norm_eps).
Result<PixtralConfig> read_pixtral_config(const std::filesystem::path& model_dir);

struct PixtralOptions {
    std::filesystem::path model_dir;
    int max_rows = 12100;   // patch rows of one encode(): 110 x 110 for image_size 1540
};

class Pixtral {
public:
    static Result<std::unique_ptr<Pixtral>> load(const PixtralOptions& options, cudaStream_t stream);
    ~Pixtral();
    Pixtral(const Pixtral&) = delete;
    Pixtral& operator=(const Pixtral&) = delete;

    // One picture: patches float32 [gy * gx][588] in host memory, raster order (media::write_pixtral_patches); gy, gx
    // even. Writes (gy/2) * (gx/2) rows of lm_width BF16 to `out` (device memory), raster order of the merged grid.
    // Enqueued on `stream`; the host patches are copied before it returns. One call at a time.
    Result<void> encode(const float* patches, int gy, int gx, uint16_t* out, cudaStream_t stream);

    const PixtralConfig& config() const noexcept { return c_; }
    int max_rows() const noexcept { return max_rows_; }
    uint64_t weight_bytes() const noexcept { return weight_bytes_; }
    uint64_t workspace_bytes() const noexcept { return work_bytes_; }
    double load_seconds() const noexcept { return load_s_; }

private:
    Pixtral() = default;
    struct Layer {
        const uint16_t *qkv, *wo, *w13, *w2;   // BF16 [3W][W], [W][W], [2F][W] (w1 rows then w3 rows), [W][F]
        const float *attn_norm, *ffn_norm;
    };
    PixtralConfig c_;
    int max_rows_ = 0;
    void* weights_ = nullptr;   // one device allocation
    void* work_ = nullptr;
    uint64_t weight_bytes_ = 0, work_bytes_ = 0;
    double load_s_ = 0;
    std::unique_ptr<Layer[]> layers_;
    const uint16_t *patch_w_ = nullptr, *merge_w_ = nullptr, *ad_in_ = nullptr, *ad_out_ = nullptr;
    const float *ln_pre_ = nullptr, *pre_mm_ = nullptr;
    const void* zero_ = nullptr;   // zero biases (float32 and BF16 alike)
    float* stage_ = nullptr;       // pinned: the patches of one call
    // workspace
    float *x_ = nullptr, *pin_ = nullptr;
    uint16_t *h_ = nullptr, *qkv_ = nullptr, *att_ = nullptr, *gu_ = nullptr, *pb_ = nullptr;
};

}  // namespace fp4::vision
