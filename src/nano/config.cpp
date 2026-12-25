// config.cpp - params.json -> Config, and the 40-block plan from the hybrid pattern. Missing keys and values other
// than the ones the kernels are built for are errors (the kernels' sizes are compile-time constants, dims.h).
#include "src/nano/config.h"

#include <cstdio>
#include <format>

#include "src/json/json.h"
#include "src/nano/dims.h"

namespace fp4::nano {

namespace {

Result<std::string> read_text(const std::filesystem::path& path) {
#ifdef _MSC_VER
    std::FILE* f = _wfopen(path.c_str(), L"rb");
#else
    std::FILE* f = std::fopen(path.c_str(), "rb");
#endif
    if (!f) return fail("cannot open {}", path.string());
    std::string text;
    char buf[65536];
    for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) text.append(buf, n);
    std::fclose(f);
    return text;
}

struct Reader {
    std::string missing;
    int i(const json::Value& o, std::string_view key) {
        const json::Value* v = o.find(key);
        if (!v || !v->is_int64()) {
            missing += std::format(" {}", key);
            return 0;
        }
        return static_cast<int>(v->as_int64());
    }
    double d(const json::Value& o, std::string_view key) {
        const json::Value* v = o.find(key);
        if (!v || !v->is_number()) {
            missing += std::format(" {}", key);
            return 0;
        }
        return v->as_double();
    }
    std::string s(const json::Value& o, std::string_view key) {
        const json::Value* v = o.find(key);
        if (!v || !v->is_string()) {
            missing += std::format(" {}", key);
            return {};
        }
        return std::string(v->as_string());
    }
};

}  // namespace

Result<Config> load_config(const std::filesystem::path& params_json) {
    auto text = read_text(params_json);
    if (!text) return std::unexpected(text.error());
    json::Document doc;
    if (!doc.parse(*text)) return fail("{} is not JSON", params_json.string());
    const json::Value& p = doc.root();
    Reader r;
    Config c;
    c.dim = r.i(p, "dim");
    c.n_layers = r.i(p, "n_layers");
    c.head_dim = r.i(p, "head_dim");
    c.hidden_dim = r.i(p, "hidden_dim");
    c.n_heads = r.i(p, "n_heads");
    c.n_kv_heads = r.i(p, "n_kv_heads");
    c.vocab = r.i(p, "vocab_size");
    c.norm_eps = r.d(p, "norm_eps");
    const json::Value& dsa = p["dsa"];
    c.dsa_topk = r.i(dsa, "topk");
    c.dsa_heads = r.i(dsa, "n_heads");
    c.dsa_head_dim = r.i(dsa, "head_dim");
    c.dsa_eps = r.d(dsa, "norm_eps");
    const json::Value& moe = p["moe"];
    c.experts = r.i(moe, "num_experts");
    c.top_k = r.i(moe, "num_experts_per_tok");
    c.latent = r.i(moe, "expert_latent_dim");
    c.expert_hidden = r.i(moe, "expert_hidden_dim");
    c.shared_experts = r.i(moe, "num_shared_experts");
    c.routed_scale = r.d(moe, "routed_scale");
    const json::Value& gdp = p["gdp"];
    c.gdp_heads = r.i(gdp, "n_qk_heads");
    c.gdp_dk = r.i(gdp, "qk_head_dim");
    c.gdp_dv = r.i(gdp, "v_head_dim");
    c.gdp_conv = r.i(gdp, "conv_kernel_size");
    c.gdp_householder = r.i(gdp, "num_householder");
    const json::Value& wr = p["residual"]["wide_residual"];
    c.streams = r.i(wr, "num_residuals");
    c.max_forget = r.d(wr["retention"], "max_forget");
    c.clamp = r.d(p, "squared_relu_tanh_clamp_scale");
    c.pattern = r.s(p, "hybrid_layer_pattern");
    // The three details that differ between Nano and Flash besides the sizes (profile.h).
    const std::string bias_space = r.s(moe, "router_bias_space");
    const double decay_floor = profile::kFlash ? r.d(gdp["decay"], "lower_bound") : 0.0;
    if (!r.missing.empty()) return fail("{} lacks:{}", params_json.string(), r.missing);

    // The kernels are written for exactly these sizes (dims.h); anything else is another model.
    struct Want {
        const char* name;
        double got, want;
    };
    const Want wants[] = {
        {"dim", double(c.dim), kDim},
        {"n_layers", double(c.n_layers), kSublayers},
        {"head_dim", double(c.head_dim), kHeadDim},
        {"hidden_dim", double(c.hidden_dim), kDenseHidden},
        {"n_heads", double(c.n_heads), kHeads},
        {"n_kv_heads", double(c.n_kv_heads), 1},
        {"vocab_size", double(c.vocab), kVocab},
        {"norm_eps", c.norm_eps, 1e-5},
        {"dsa.topk", double(c.dsa_topk), kTopK},
        {"dsa.n_heads", double(c.dsa_heads), kIdxHeads},
        {"dsa.head_dim", double(c.dsa_head_dim), 128},
        {"moe.num_experts", double(c.experts), kExperts},
        {"moe.num_experts_per_tok", double(c.top_k), kExpertsPerToken},
        {"moe.expert_latent_dim", double(c.latent), kLatent},
        {"moe.expert_hidden_dim", double(c.expert_hidden), kExpertHidden},
        {"moe.num_shared_experts", double(c.shared_experts), 1},
        {"gdp.n_qk_heads", double(c.gdp_heads), kGdpHeads},
        {"gdp.qk_head_dim", double(c.gdp_dk), kGdpDk},
        {"gdp.v_head_dim", double(c.gdp_dv), kGdpDv},
        {"gdp.conv_kernel_size", double(c.gdp_conv), 4},
        {"gdp.num_householder", double(c.gdp_householder), kGdpUpdates},
        {"residual.num_residuals", double(c.streams), kStreams},
        {"residual.max_forget", c.max_forget, kMaxForget},
        {"squared_relu_tanh_clamp_scale", c.clamp, kClamp},
    };
    for (const Want& w : wants)
        if (w.got != w.want) return fail("params.json: {} is {}, this engine is built for {}", w.name, w.got, w.want);
    if (bias_space != (profile::kRouterBiasOnLogits ? "logit" : "score"))
        return fail("params.json: moe.router_bias_space is {}, this engine is built for {}", bias_space,
                    profile::kRouterBiasOnLogits ? "logit" : "score");
    if (profile::kFlash && decay_floor != double(profile::kGdpLogDecayFloor))
        return fail("params.json: gdp.decay.lower_bound is {}, this engine is built for {}", decay_floor,
                    profile::kGdpLogDecayFloor);

    // Blocks: M or * opens a block, E or - is the FFN of the block before it (V/pat, 00 section 3).
    if (static_cast<int>(c.pattern.size()) != c.n_layers)
        return fail("hybrid_layer_pattern has {} letters for {} layers", c.pattern.size(), c.n_layers);
    for (int i = 0; i < c.n_layers; ++i) {
        const char ch = c.pattern[static_cast<size_t>(i)];
        if (ch == 'M' || ch == '*') {
            Block b;
            b.mixer = i;
            b.kind = ch == 'M' ? Mixer::gdp : Mixer::dsa;
            if (b.kind == Mixer::gdp) b.gdp = c.n_gdp++;
            else b.dsa = c.n_dsa++;
            c.blocks.push_back(b);
        } else if (ch == 'E' || ch == '-') {
            if (c.blocks.empty() || c.blocks.back().ffn != Ffn::none)
                return fail("hybrid_layer_pattern: FFN letter at {} has no mixer before it", i);
            Block& b = c.blocks.back();
            b.ffn_sublayer = i;
            if (ch == 'E') {
                b.ffn = Ffn::moe;
                b.ffn_tensors = b.mixer;
                b.moe = c.n_moe++;
            } else {
                b.ffn = Ffn::dense;
                b.ffn_tensors = i;
                b.dense = c.n_dense++;
            }
        } else {
            return fail("hybrid_layer_pattern: unknown letter '{}' at {}", ch, i);
        }
    }
    if (c.blocks.size() != kBlocks || c.n_gdp != kGdpLayers || c.n_dsa != kDsaLayers || c.n_moe != kMoeLayers ||
        c.n_dense != profile::kDenseLayers)
        return fail("hybrid_layer_pattern gives {} blocks ({} GDP, {} DSA, {} MoE, {} dense), expected {} ({}, {}, {}, {})",
                    c.blocks.size(), c.n_gdp, c.n_dsa, c.n_moe, c.n_dense, kBlocks, kGdpLayers, kDsaLayers, kMoeLayers,
                    profile::kDenseLayers);
    return c;
}

}  // namespace fp4::nano
