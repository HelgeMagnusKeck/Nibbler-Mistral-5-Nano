// model.h - what the engine knows about the checkpoint before it reads a weight: the config values it uses, every
// tensor of the safetensors files (from their headers), the layer plan, and the description of a matrix that the
// product kernels take. Standard library, Win32 and fp4_json only; no CUDA.
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "src/gpu/result.h"

namespace fp4::model {

// ------------------------------------------------------------------------------------------------ tensors

enum class DType : uint8_t { bf16, f16, f32, u8, f8_e4m3, i64, other };

std::string_view dtype_name(DType d) noexcept;
size_t dtype_size(DType d) noexcept;   // bytes per element; 0 for other

struct TensorInfo {
    std::string name;
    DType dtype = DType::other;
    uint8_t ndim = 0;                   // 0 for a scalar
    std::array<int64_t, 6> shape{};
    uint64_t bytes = 0;
    uint32_t file = 0;                  // index into TensorIndex::files()
    uint64_t offset = 0;                // absolute offset of the data in the file

    int64_t elements() const noexcept;
    std::string shape_text() const;     // "248320x2048", "scalar" - the form of docs/spec/tensors-*.tsv
};

// Every tensor of every *.safetensors file of a folder, read from the file headers only. Checks each entry:
// known dtype, bytes = elements x dtype size, data inside the file, no two tensors overlapping.
class TensorIndex {
public:
    static Result<TensorIndex> open(const std::filesystem::path& dir);
    TensorIndex() = default;
    TensorIndex(TensorIndex&&) noexcept = default;   // moving keeps the names in place (the map views them)
    TensorIndex& operator=(TensorIndex&&) noexcept = default;
    TensorIndex(const TensorIndex&) = delete;
    TensorIndex& operator=(const TensorIndex&) = delete;

    std::span<const TensorInfo> tensors() const noexcept { return tensors_; }
    const TensorInfo* find(std::string_view name) const noexcept;
    std::span<const std::filesystem::path> files() const noexcept { return files_; }
    uint64_t file_size(uint32_t file) const noexcept { return file_sizes_[file]; }
    uint64_t total_bytes() const noexcept;
    const std::filesystem::path& dir() const noexcept { return dir_; }

private:
    std::filesystem::path dir_;
    std::vector<std::filesystem::path> files_;   // sorted by name
    std::vector<uint64_t> file_sizes_;
    std::vector<TensorInfo> tensors_;            // in file order, then by offset
    std::unordered_map<std::string_view, uint32_t> by_name_;
};

// ------------------------------------------------------------------------------------------------ configs

enum class LayerKind : uint8_t { gdn, qsa };   // linear_attention (Gated DeltaNet) / full_attention (QSA)

// text_config of the main checkpoint: the values the engine uses (docs/spec/01..07).
struct TextConfig {
    int hidden = 0;
    int layers = 0;
    int vocab = 0;
    int experts = 0;
    int experts_per_token = 0;
    int moe_intermediate = 0;
    int shared_intermediate = 0;
    int hc_count = 0;
    int hc_lowrank = 0;
    int heads = 0, kv_heads = 0, head_dim = 0;
    int linear_key_heads = 0, linear_value_heads = 0, linear_key_dim = 0, linear_value_dim = 0, linear_conv = 0;
    int ple_embed_dim = 0, ngram_size = 0, heads_per_ngram = 0, split_ngram_parts = 0, ple_conv = 0;
    int indexer_heads = 0, indexer_head_dim = 0, indexer_budget = 0, indexer_compress = 0;
    double rms_eps = 0;
    std::vector<LayerKind> layer_kind;   // per layer
    int ple_layer = -1;                  // index of the layer whose tensors hold the PLE (ple_layer_ids[0] - 1)
};
Result<TextConfig> load_text_config(const std::filesystem::path& config_json);

// The DFlash 2 drafter's config.json (docs/spec/08).
struct DrafterConfig {
    int hidden = 0, layers = 0, intermediate = 0, vocab = 0;
    int heads = 0, kv_heads = 0, head_dim = 0;
    int block_size = 0, mask_token = 0, selector_rank = 0, selector_top_k = 0, conv_kernel = 0;
    double rms_eps = 0;
    std::vector<int> target_layers;      // dflash_config.target_layer_ids
};
Result<DrafterConfig> load_drafter_config(const std::filesystem::path& config_json);

// ------------------------------------------------------------------------------------------------ matrices

// How a matrix's bytes are laid out in memory (after load).
enum class Format : uint8_t {
    bf16,         // [rows][cols] BF16 as shipped (K0)
    nvfp4_frag,   // NVFP4 codes in fragment order + E4M3 scales in K3 order (src/load/fragment.h; K3)
};

// One matrix for a product kernel. The K-plan (design A1) is added in M2.
struct MatrixDesc {
    Format fmt = Format::bf16;
    int rows = 0, cols = 0;
    const void* w = nullptr;       // device (or mapped) address
    const void* scale = nullptr;   // nvfp4_frag: block scales; else null
    float scale2 = 1.0f;           // nvfp4_frag: weight_scale_2, applied once to the f32 sum
};

}  // namespace fp4::model
