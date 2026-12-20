// config.h - Mistral 5 Nano's params.json as the engine uses it (docs/nano/00-index.md section 2) and the block
// plan built from hybrid_layer_pattern: 72 sublayers grouped into 40 blocks of a mixer plus at most one FFN
// (00 section 3). Standard library and fp4_json only; no CUDA.
#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "src/gpu/result.h"

namespace fp4::nano {

enum class Mixer : unsigned char { gdp, dsa };
enum class Ffn : unsigned char { none, dense, moe };

// One block: a mixer sublayer and its FFN. MoE tensors live under the mixer's index, dense FFN tensors under the
// FFN's own index (00 section 3).
struct Block {
    int mixer = 0;           // sublayer index of the mixer (tensors layers.<mixer>.attention*)
    Mixer kind = Mixer::gdp;
    Ffn ffn = Ffn::none;
    int ffn_sublayer = -1;   // sublayer index of the FFN letter, -1 without one
    int ffn_tensors = -1;    // index under which the FFN's tensors are stored (mixer for MoE, ffn_sublayer for dense)
    int gdp = -1, dsa = -1, moe = -1, dense = -1;   // running index of each kind
};

struct Config {
    int dim = 0, n_layers = 0, head_dim = 0, hidden_dim = 0, n_heads = 0, n_kv_heads = 0, vocab = 0;
    double norm_eps = 0;
    int dsa_topk = 0, dsa_heads = 0, dsa_head_dim = 0;
    double dsa_eps = 0;
    int experts = 0, top_k = 0, latent = 0, expert_hidden = 0, shared_experts = 0;
    double routed_scale = 0;
    int gdp_heads = 0, gdp_dk = 0, gdp_dv = 0, gdp_conv = 0, gdp_householder = 0;
    int streams = 0;
    double max_forget = 0, clamp = 0;
    std::string pattern;
    std::vector<Block> blocks;
    int n_gdp = 0, n_dsa = 0, n_moe = 0, n_dense = 0;
};

// Reads params.json and checks every value the kernels are written for (a different value is refused, not adapted:
// AGENTS "no fallbacks").
Result<Config> load_config(const std::filesystem::path& params_json);

}  // namespace fp4::nano
