#include "src/vision/mistral_tower.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include "src/gpu/gpu.h"
#include "src/json/json.h"
#include "src/model/model.h"
#include "src/vision/kernels.h"
#include "src/vision/mistral_kernels.h"

namespace fp4::vision::mistral {

namespace {

constexpr int kHidden = 2048;
constexpr int kHeads = 16;
constexpr int kHeadDim = 128;
constexpr int kInter = 6144;
constexpr int kDepth = 30;
constexpr int kPatch = 14;
constexpr int kMerge = 2;
constexpr int kRow = 3 * kPatch * kPatch;
constexpr int kPatchStride = (kRow + 7) & ~7;
constexpr int kOutput = 3072;
constexpr int kRopePairs = kHeadDim / 2;
constexpr int kQueryTile = 64;
constexpr size_t kAlign = 256;

using Clock = std::chrono::steady_clock;

size_t align_up(size_t n) { return (n + kAlign - 1) / kAlign * kAlign; }

Result<std::string> read_text(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return fail("cannot open {}", path.string());
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

Result<void> check_config(const std::filesystem::path& dir, int& side, float& eps, double& theta) {
    auto text = read_text(dir / "params.json");
    if (!text) return std::unexpected(text.error());
    json::Document doc;
    if (!doc.parse(*text)) return fail("{} is not JSON", (dir / "params.json").string());
    const json::Value& root = doc.root();
    const json::Value& vc = root["vision_encoder"];
    if (!vc.is_object()) return fail("{} has no vision_encoder", (dir / "params.json").string());
    const auto check_int = [&](const char* name, int want) -> Result<void> {
        const json::Value& v = vc[name];
        if (!v.is_int64() || v.as_int64() != want)
            return fail("params.json vision_encoder.{} must be {}", name, want);
        return {};
    };
    FP4_TRY(check_int("hidden_size", kHidden));
    FP4_TRY(check_int("num_hidden_layers", kDepth));
    FP4_TRY(check_int("num_attention_heads", kHeads));
    FP4_TRY(check_int("intermediate_size", kInter));
    FP4_TRY(check_int("patch_size", kPatch));
    FP4_TRY(check_int("spatial_merge_size", kMerge));
    FP4_TRY(check_int("image_size", 1540));
    FP4_TRY(check_int("num_channels", 3));
    if (root["dim"].as_int64() != kOutput) return fail("params.json dim must be {}", kOutput);
    if (vc["mm_projector_id"].as_string() != "patch_merge" || !vc["add_pre_mm_projector_layer_norm"].as_bool() ||
        vc["adapter_bias"].as_bool() || !vc["projector_gelu_tanh_approximate"].as_bool())
        return fail("params.json vision_encoder uses an unsupported projector variant");
    eps = static_cast<float>(root["norm_eps"].as_double());
    theta = vc["rope_theta"].is_number() ? vc["rope_theta"].as_double() : 10000.0;
    if (!(eps > 0.f) || !(theta > 0.0)) return fail("params.json has invalid vision normalization or RoPE values");
    side = 1540 / kPatch;
    return {};
}

struct LoadItem {
    std::string name;
    std::array<int64_t, 4> shape{};
    int dims = 0;
    size_t offset = 0;
    size_t bytes = 0;
    size_t device_offset = 0;
    int layer = -1;
};

}  // namespace

struct Tower::Impl {
    struct Block {
        const uint16_t* attention_norm = nullptr;
        const uint16_t* ffn_norm = nullptr;
        const uint16_t* qkv = nullptr;
        const uint16_t* wo = nullptr;
        const uint16_t* w13 = nullptr;
        const uint16_t* w2 = nullptr;
    };

    struct StreamItem {
        size_t host_offset = 0;
        size_t device_offset = 0;
        size_t bytes = 0;
    };

    ~Impl() {
        if (handle) cublasDestroy(handle);
        if (workspace) cudaFree(workspace);
        if (weights) cudaFree(weights);
        if (host_weights) cudaFreeHost(host_weights);
    }

    int max_rows = 0;
    int rope_side = 0;
    float eps = 1e-5f;
    MemoryUse mem;
    bool stream_weights = false;
    void* weights = nullptr;
    void* host_weights = nullptr;
    void* workspace = nullptr;
    size_t layer_weights_offset = 0;
    cublasHandle_t handle = nullptr;
    const uint16_t* patch = nullptr;
    const uint16_t* ln_pre = nullptr;
    const uint16_t* pre_norm = nullptr;
    const uint16_t* merger = nullptr;
    const uint16_t* w_in = nullptr;
    const uint16_t* w_out = nullptr;
    const uint16_t* zero_bias = nullptr;
    const float2* rope_table = nullptr;
    std::array<Block, kDepth> blocks{};
    std::array<std::vector<StreamItem>, kDepth> streamed_layers{};

    float* input = nullptr;
    uint16_t *patch_input = nullptr, *stream_a = nullptr, *stream_b = nullptr, *qkv = nullptr, *attention = nullptr,
             *mlp2 = nullptr, *mlp1 = nullptr, *merged = nullptr, *merge_out = nullptr, *projected = nullptr,
             *probabilities = nullptr, *attention_pack = nullptr;
    float* scores = nullptr;
};

Tower::Tower(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Tower::~Tower() = default;

Result<std::unique_ptr<Tower>> Tower::load(const TowerOptions& options, cudaStream_t stream) {
    const auto started = Clock::now();
    auto impl = std::make_unique<Impl>();
    if (options.max_patch_rows < 4) return fail("Mistral vision max_patch_rows {} is too small", options.max_patch_rows);
    impl->max_rows = options.max_patch_rows;
    impl->stream_weights = options.stream_weights;
    double theta = 10000.0;
    FP4_TRY(check_config(options.model_dir, impl->rope_side, impl->eps, theta));
    auto index = model::TensorIndex::open(options.model_dir);
    if (!index) return fail_with("reading the Mistral vision tensor index", index.error());

    size_t weight_bytes = 0;
    size_t fixed_device_bytes = 0;
    size_t layer_device_bytes = 0;
    std::vector<LoadItem> items;
    auto reserve_host = [&](size_t bytes) {
        const size_t offset = align_up(weight_bytes);
        weight_bytes = offset + bytes;
        return offset;
    };
    auto reserve_fixed = [&](size_t bytes) {
        const size_t offset = align_up(fixed_device_bytes);
        fixed_device_bytes = offset + bytes;
        return offset;
    };
    auto add = [&](std::string name, std::array<int64_t, 4> shape, int dims, size_t offset, size_t device_offset,
                   int layer = -1) {
        size_t elements = 1;
        for (int d = 0; d < dims; ++d) elements *= static_cast<size_t>(shape[d]);
        items.push_back({std::move(name), shape, dims, offset, elements * sizeof(uint16_t), device_offset, layer});
    };
    const size_t patch_storage = static_cast<size_t>(kHidden) * kPatchStride * sizeof(uint16_t);
    const size_t patch_off = reserve_host(patch_storage);
    const size_t patch_device_off = options.stream_weights ? reserve_fixed(patch_storage) : patch_off;
    add("vision_encoder.patch_conv.weight", {kHidden, 3, kPatch, kPatch}, 4, patch_off, patch_device_off);
    const size_t ln_pre_off = reserve_host(kHidden * sizeof(uint16_t));
    const size_t ln_pre_device_off = options.stream_weights ? reserve_fixed(kHidden * sizeof(uint16_t)) : ln_pre_off;
    add("vision_encoder.ln_pre.weight", {kHidden}, 1, ln_pre_off, ln_pre_device_off);
    struct BlockOffsets {
        size_t attention_norm, ffn_norm, qkv, wo, w13, w2;
    };
    std::array<BlockOffsets, kDepth> block_offsets{};
    BlockOffsets staged_offsets{};
    for (int i = 0; i < kDepth; ++i) {
        const std::string prefix = std::format("vision_encoder.transformer.layers.{}.", i);
        size_t stage_cursor = 0;
        auto reserve_stage = [&](size_t bytes) {
            const size_t offset = align_up(stage_cursor);
            stage_cursor = offset + bytes;
            return offset;
        };
        const size_t an = reserve_host(kHidden * sizeof(uint16_t));
        const size_t an_device = options.stream_weights ? reserve_stage(kHidden * sizeof(uint16_t)) : an;
        add(prefix + "attention_norm.weight", {kHidden}, 1, an, an_device, i);
        const size_t fn = reserve_host(kHidden * sizeof(uint16_t));
        const size_t fn_device = options.stream_weights ? reserve_stage(kHidden * sizeof(uint16_t)) : fn;
        add(prefix + "ffn_norm.weight", {kHidden}, 1, fn, fn_device, i);
        const size_t qkv = reserve_host(3ull * kHidden * kHidden * sizeof(uint16_t));
        const size_t qkv_device =
            options.stream_weights ? reserve_stage(3ull * kHidden * kHidden * sizeof(uint16_t)) : qkv;
        add(prefix + "attention.wq.weight", {kHidden, kHidden}, 2, qkv, qkv_device, i);
        add(prefix + "attention.wk.weight", {kHidden, kHidden}, 2, qkv + static_cast<size_t>(kHidden) * kHidden * 2,
            qkv_device + static_cast<size_t>(kHidden) * kHidden * 2, i);
        add(prefix + "attention.wv.weight", {kHidden, kHidden}, 2,
            qkv + static_cast<size_t>(2) * kHidden * kHidden * 2,
            qkv_device + static_cast<size_t>(2) * kHidden * kHidden * 2, i);
        const size_t wo = reserve_host(static_cast<size_t>(kHidden) * kHidden * 2);
        const size_t wo_device = options.stream_weights ? reserve_stage(static_cast<size_t>(kHidden) * kHidden * 2) : wo;
        add(prefix + "attention.wo.weight", {kHidden, kHidden}, 2, wo, wo_device, i);
        const size_t w13 = reserve_host(2ull * kInter * kHidden * 2);
        const size_t w13_device = options.stream_weights ? reserve_stage(2ull * kInter * kHidden * 2) : w13;
        add(prefix + "feed_forward.w1.weight", {kInter, kHidden}, 2, w13, w13_device, i);
        add(prefix + "feed_forward.w3.weight", {kInter, kHidden}, 2, w13 + static_cast<size_t>(kInter) * kHidden * 2,
            w13_device + static_cast<size_t>(kInter) * kHidden * 2, i);
        const size_t w2 = reserve_host(static_cast<size_t>(kHidden) * kInter * 2);
        const size_t w2_device = options.stream_weights ? reserve_stage(static_cast<size_t>(kHidden) * kInter * 2) : w2;
        add(prefix + "feed_forward.w2.weight", {kHidden, kInter}, 2, w2, w2_device, i);
        block_offsets[static_cast<size_t>(i)] = {an, fn, qkv, wo, w13, w2};
        if (i == 0) staged_offsets = {an_device, fn_device, qkv_device, wo_device, w13_device, w2_device};
        if (options.stream_weights) layer_device_bytes = std::max(layer_device_bytes, align_up(stage_cursor));
    }
    const size_t pre_off = reserve_host(kHidden * sizeof(uint16_t));
    const size_t pre_device_off = options.stream_weights ? reserve_fixed(kHidden * sizeof(uint16_t)) : pre_off;
    add("pre_mm_projector_norm.weight", {kHidden}, 1, pre_off, pre_device_off);
    const size_t merge_off = reserve_host(4ull * kHidden * kHidden * 2);
    const size_t merge_device_off =
        options.stream_weights ? reserve_fixed(4ull * kHidden * kHidden * 2) : merge_off;
    add("patch_merger.merging_layer.weight", {kHidden, 4 * kHidden}, 2, merge_off, merge_device_off);
    const size_t in_off = reserve_host(static_cast<size_t>(kOutput) * kHidden * 2);
    const size_t in_device_off =
        options.stream_weights ? reserve_fixed(static_cast<size_t>(kOutput) * kHidden * 2) : in_off;
    add("vision_language_adapter.w_in.weight", {kOutput, kHidden}, 2, in_off, in_device_off);
    const size_t out_off = reserve_host(static_cast<size_t>(kOutput) * kOutput * 2);
    const size_t out_device_off =
        options.stream_weights ? reserve_fixed(static_cast<size_t>(kOutput) * kOutput * 2) : out_off;
    add("vision_language_adapter.w_out.weight", {kOutput, kOutput}, 2, out_off, out_device_off);
    weight_bytes = align_up(weight_bytes);
    fixed_device_bytes = align_up(fixed_device_bytes);
    layer_device_bytes = align_up(layer_device_bytes);

    for (const LoadItem& item : items) {
        const model::TensorInfo* info = index->find(item.name);
        if (!info) return fail("Mistral vision checkpoint is missing {}", item.name);
        bool shape_ok = info->dtype == model::DType::bf16 && info->ndim == item.dims && info->bytes == item.bytes;
        for (int d = 0; shape_ok && d < item.dims; ++d) shape_ok = info->shape[d] == item.shape[d];
        if (!shape_ok)
            return fail("Mistral vision tensor {} is {} {}, expected BF16 {} values", item.name,
                        model::dtype_name(info->dtype), info->shape_text(), item.bytes / sizeof(uint16_t));
    }
    const size_t device_weight_bytes =
        options.stream_weights ? fixed_device_bytes + layer_device_bytes : weight_bytes;
    impl->layer_weights_offset = fixed_device_bytes;
    FP4_CUDA(cudaMalloc(&impl->weights, device_weight_bytes));
    if (options.stream_weights) FP4_CUDA(cudaHostAlloc(&impl->host_weights, weight_bytes, cudaHostAllocPortable));
    auto* device_weights = static_cast<uint8_t*>(impl->weights);
    auto* host_weights = static_cast<uint8_t*>(impl->host_weights);
    for (const LoadItem& item : items) {
        const model::TensorInfo* info = index->find(item.name);
        std::ifstream in(index->files()[info->file], std::ios::binary);
        if (!in) return fail("cannot open vision shard {}", index->files()[info->file].string());
        in.seekg(static_cast<std::streamoff>(info->offset));
        std::vector<uint8_t> host(item.bytes);
        in.read(reinterpret_cast<char*>(host.data()), static_cast<std::streamsize>(host.size()));
        if (!in || static_cast<size_t>(in.gcount()) != host.size())
            return fail("cannot read Mistral vision tensor {} from {}", item.name, index->files()[info->file].string());
        auto* dst = device_weights + item.device_offset;
        if (options.stream_weights && item.layer >= 0) {
            impl->streamed_layers[static_cast<size_t>(item.layer)].push_back(
                {item.offset, item.device_offset, item.bytes});
        }
        if (item.name == "vision_encoder.patch_conv.weight") {
            std::vector<uint16_t> padded(static_cast<size_t>(kHidden) * kPatchStride);
            for (int row = 0; row < kHidden; ++row)
                std::memcpy(padded.data() + static_cast<size_t>(row) * kPatchStride,
                            host.data() + static_cast<size_t>(row) * kRow * sizeof(uint16_t),
                            static_cast<size_t>(kRow) * sizeof(uint16_t));
            if (options.stream_weights) {
                auto* src = host_weights + item.offset;
                std::memcpy(src, padded.data(), padded.size() * sizeof(uint16_t));
                FP4_CUDA(cudaMemcpyAsync(dst, src, padded.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
            } else {
                FP4_CUDA(cudaMemcpy(dst, padded.data(), padded.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            }
        } else if (options.stream_weights) {
            auto* src = host_weights + item.offset;
            std::memcpy(src, host.data(), host.size());
            if (item.layer < 0)
                FP4_CUDA(cudaMemcpyAsync(dst, src, host.size(), cudaMemcpyHostToDevice, stream));
        } else {
            FP4_CUDA(cudaMemcpy(dst, host.data(), host.size(), cudaMemcpyHostToDevice));
        }
    }

    auto* weights = static_cast<uint8_t*>(impl->weights);
    impl->patch = reinterpret_cast<const uint16_t*>(weights + patch_device_off);
    impl->ln_pre = reinterpret_cast<const uint16_t*>(weights + ln_pre_device_off);
    impl->pre_norm = reinterpret_cast<const uint16_t*>(weights + pre_device_off);
    impl->merger = reinterpret_cast<const uint16_t*>(weights + merge_device_off);
    impl->w_in = reinterpret_cast<const uint16_t*>(weights + in_device_off);
    impl->w_out = reinterpret_cast<const uint16_t*>(weights + out_device_off);
    for (int i = 0; i < kDepth; ++i) {
        auto& dst = impl->blocks[static_cast<size_t>(i)];
        const BlockOffsets& off = options.stream_weights ? staged_offsets : block_offsets[static_cast<size_t>(i)];
        const size_t base = options.stream_weights ? impl->layer_weights_offset : 0;
        dst.attention_norm = reinterpret_cast<const uint16_t*>(weights + base + off.attention_norm);
        dst.ffn_norm = reinterpret_cast<const uint16_t*>(weights + base + off.ffn_norm);
        dst.qkv = reinterpret_cast<const uint16_t*>(weights + base + off.qkv);
        dst.wo = reinterpret_cast<const uint16_t*>(weights + base + off.wo);
        dst.w13 = reinterpret_cast<const uint16_t*>(weights + base + off.w13);
        dst.w2 = reinterpret_cast<const uint16_t*>(weights + base + off.w2);
    }
    impl->mem.weights = device_weight_bytes;
    impl->mem.host_weights = options.stream_weights ? weight_bytes : 0;

    const int max_rows = impl->max_rows;
    const int max_tokens = max_rows / 4;
    const int query_rows = std::min(max_rows, kQueryTile);
    size_t workspace_bytes = 0;
    auto alloc_ws = [&](size_t bytes) {
        const size_t offset = align_up(workspace_bytes);
        workspace_bytes = offset + bytes;
        return offset;
    };
    const size_t input_off = alloc_ws(static_cast<size_t>(max_rows) * kRow * sizeof(float));
    const size_t patch_input_off = alloc_ws(static_cast<size_t>(max_rows) * kPatchStride * sizeof(uint16_t));
    const size_t stream_a_off = alloc_ws(static_cast<size_t>(max_rows) * kHidden * sizeof(uint16_t));
    const size_t stream_b_off = alloc_ws(static_cast<size_t>(max_rows) * kHidden * sizeof(uint16_t));
    const size_t qkv_off = alloc_ws(static_cast<size_t>(max_rows) * 3 * kHidden * sizeof(uint16_t));
    const size_t attention_off = alloc_ws(static_cast<size_t>(max_rows) * kHidden * sizeof(uint16_t));
    const size_t mlp2_off = alloc_ws(static_cast<size_t>(max_rows) * 2 * kInter * sizeof(uint16_t));
    const size_t mlp1_off = alloc_ws(static_cast<size_t>(max_rows) * kInter * sizeof(uint16_t));
    const size_t merged_off = alloc_ws(static_cast<size_t>(max_tokens) * 4 * kHidden * sizeof(uint16_t));
    const size_t merge_out_off = alloc_ws(static_cast<size_t>(max_tokens) * kHidden * sizeof(uint16_t));
    const size_t projected_off = alloc_ws(static_cast<size_t>(max_tokens) * kOutput * sizeof(uint16_t));
    const size_t scores_off = alloc_ws(static_cast<size_t>(kHeads) * query_rows * max_rows * sizeof(float));
    const size_t probabilities_off = alloc_ws(static_cast<size_t>(kHeads) * query_rows * max_rows * sizeof(uint16_t));
    const size_t attention_pack_off = alloc_ws(static_cast<size_t>(kHeads) * query_rows * kHeadDim * sizeof(uint16_t));
    const size_t zero_bias_off = alloc_ws(static_cast<size_t>(2 * kInter) * sizeof(uint16_t));
    const size_t rope_off = alloc_ws(static_cast<size_t>(impl->rope_side) * kRopePairs * sizeof(float2));
    workspace_bytes = align_up(workspace_bytes);
    FP4_CUDA(cudaMalloc(&impl->workspace, workspace_bytes));
    auto* work = static_cast<uint8_t*>(impl->workspace);
    impl->input = reinterpret_cast<float*>(work + input_off);
    impl->patch_input = reinterpret_cast<uint16_t*>(work + patch_input_off);
    impl->stream_a = reinterpret_cast<uint16_t*>(work + stream_a_off);
    impl->stream_b = reinterpret_cast<uint16_t*>(work + stream_b_off);
    impl->qkv = reinterpret_cast<uint16_t*>(work + qkv_off);
    impl->attention = reinterpret_cast<uint16_t*>(work + attention_off);
    impl->mlp2 = reinterpret_cast<uint16_t*>(work + mlp2_off);
    impl->mlp1 = reinterpret_cast<uint16_t*>(work + mlp1_off);
    impl->merged = reinterpret_cast<uint16_t*>(work + merged_off);
    impl->merge_out = reinterpret_cast<uint16_t*>(work + merge_out_off);
    impl->projected = reinterpret_cast<uint16_t*>(work + projected_off);
    impl->scores = reinterpret_cast<float*>(work + scores_off);
    impl->probabilities = reinterpret_cast<uint16_t*>(work + probabilities_off);
    impl->attention_pack = reinterpret_cast<uint16_t*>(work + attention_pack_off);
    impl->zero_bias = reinterpret_cast<const uint16_t*>(work + zero_bias_off);
    impl->rope_table = reinterpret_cast<const float2*>(work + rope_off);
    FP4_CUDA(cudaMemsetAsync(const_cast<uint16_t*>(impl->zero_bias), 0, static_cast<size_t>(2 * kInter) * 2, stream));

    std::vector<float2> rope(static_cast<size_t>(impl->rope_side) * kRopePairs);
    for (int pos = 0; pos < impl->rope_side; ++pos) {
        for (int pair = 0; pair < kRopePairs; ++pair) {
            const int freq = pair < kRopePairs / 2 ? 2 * pair : 2 * (pair - kRopePairs / 2) + 1;
            const float inv = 1.f / std::pow(static_cast<float>(theta), 2.f * static_cast<float>(freq) / kHeadDim);
            const float angle = static_cast<float>(pos) * inv;
            rope[static_cast<size_t>(pos) * kRopePairs + pair] = {std::cos(angle), std::sin(angle)};
        }
    }
    FP4_CUDA(cudaMemcpyAsync(const_cast<float2*>(impl->rope_table), rope.data(), rope.size() * sizeof(float2),
                             cudaMemcpyHostToDevice, stream));
    FP4_CUDA(cudaStreamSynchronize(stream));
    cublasStatus_t bs = cublasCreate(&impl->handle);
    if (bs != CUBLAS_STATUS_SUCCESS) return fail("creating the Mistral vision cuBLAS handle failed ({})", int(bs));
    bs = cublasSetStream(impl->handle, stream);
    if (bs != CUBLAS_STATUS_SUCCESS) return fail("setting the Mistral vision cuBLAS stream failed ({})", int(bs));
    impl->mem.workspace = workspace_bytes;
    std::printf("Mistral vision: %d layers, %d-wide, %d heads, patch %d, merge %d, output %d; weights %.2f GiB, "
                "pinned-host weights %.2f GiB, workspace %.2f GiB for %d patch rows, loaded in %.1f s\n",
                kDepth, kHidden, kHeads, kPatch, kMerge, kOutput, impl->mem.weights / 1073741824.0,
                impl->mem.host_weights / 1073741824.0, impl->mem.workspace / 1073741824.0, impl->max_rows,
                std::chrono::duration<double>(Clock::now() - started).count());
    return std::unique_ptr<Tower>(new Tower(std::move(impl)));
}

Result<void> Tower::encode(const float* patches, int rows, int height, int width, uint16_t* output, cudaStream_t stream) {
    Impl& t = *impl_;
    if (!patches || !output || rows < 4 || rows > t.max_rows || height < 2 || width < 2 || height % 2 ||
        width % 2 || rows != height * width || height > t.rope_side || width > t.rope_side)
        return fail("Mistral vision image grid {}x{} ({} rows) is outside the tower workspace {}", height, width, rows,
                    t.max_rows);
    const size_t patch_values = static_cast<size_t>(rows) * kRow;
    FP4_CUDA(cudaMemcpyAsync(t.input, patches, patch_values * sizeof(float), cudaMemcpyHostToDevice, stream));
    FP4_CUDA(kern::patch_to_bf16(t.input, t.patch_input, rows, stream));
    FP4_CUDA(vision::kern::gemm(reinterpret_cast<const vision::kern::bf16_t*>(t.patch_input), rows, kPatchStride,
                                reinterpret_cast<const vision::kern::bf16_t*>(t.patch), kHidden, t.zero_bias,
                                t.stream_a, vision::kern::GemmOut::bf16, stream));

    uint16_t* residual = t.stream_a;
    uint16_t* scratch = t.stream_b;
    FP4_CUDA(kern::rms_norm(residual, t.ln_pre, scratch, rows, kHidden, t.eps, stream));
    std::swap(residual, scratch);
    for (int layer = 0; layer < kDepth; ++layer) {
        if (t.stream_weights) {
            auto* stage = static_cast<uint8_t*>(t.weights) + t.layer_weights_offset;
            const auto* host = static_cast<const uint8_t*>(t.host_weights);
            for (const Impl::StreamItem& item : t.streamed_layers[static_cast<size_t>(layer)])
                FP4_CUDA(cudaMemcpyAsync(stage + item.device_offset, host + item.host_offset, item.bytes,
                                         cudaMemcpyHostToDevice, stream));
        }
        const Impl::Block& b = t.blocks[static_cast<size_t>(layer)];
        FP4_CUDA(kern::rms_norm(residual, b.attention_norm, scratch, rows, kHidden, t.eps, stream));
        FP4_CUDA(vision::kern::gemm(reinterpret_cast<const vision::kern::bf16_t*>(scratch), rows, kHidden,
                                    reinterpret_cast<const vision::kern::bf16_t*>(b.qkv), 3 * kHidden, t.zero_bias,
                                    t.qkv, vision::kern::GemmOut::bf16, stream));
        FP4_CUDA(kern::rope(t.qkv, t.rope_table, rows, height, width, stream));
        for (int q0 = 0; q0 < rows; q0 += kQueryTile) {
            const int qn = std::min(kQueryTile, rows - q0);
            const cublasStatus_t status = kern::attention(t.handle, t.qkv, t.scores, t.probabilities,
                                                          t.attention_pack, rows, qn, q0, stream);
            if (status != CUBLAS_STATUS_SUCCESS)
                return fail("Mistral vision attention failed (cuBLAS status {})", static_cast<int>(status));
            FP4_CUDA(kern::pack_attention(t.attention_pack, t.attention, rows, qn, q0, stream));
        }
        FP4_CUDA(vision::kern::gemm(reinterpret_cast<const vision::kern::bf16_t*>(t.attention), rows, kHidden,
                                    reinterpret_cast<const vision::kern::bf16_t*>(b.wo), kHidden, t.zero_bias,
                                    scratch, vision::kern::GemmOut::bf16, stream));
        FP4_CUDA(kern::residual(residual, scratch, rows, kHidden, stream));

        FP4_CUDA(kern::rms_norm(residual, b.ffn_norm, scratch, rows, kHidden, t.eps, stream));
        FP4_CUDA(vision::kern::gemm(reinterpret_cast<const vision::kern::bf16_t*>(scratch), rows, kHidden,
                                    reinterpret_cast<const vision::kern::bf16_t*>(b.w13), 2 * kInter, t.zero_bias,
                                    t.mlp2, vision::kern::GemmOut::bf16, stream));
        FP4_CUDA(kern::swiglu(t.mlp2, t.mlp1, rows, kInter, stream));
        FP4_CUDA(vision::kern::gemm(reinterpret_cast<const vision::kern::bf16_t*>(t.mlp1), rows, kInter,
                                    reinterpret_cast<const vision::kern::bf16_t*>(b.w2), kHidden, t.zero_bias,
                                    scratch, vision::kern::GemmOut::bf16, stream));
        FP4_CUDA(kern::residual(residual, scratch, rows, kHidden, stream));
    }
    FP4_CUDA(kern::rms_norm(residual, t.pre_norm, scratch, rows, kHidden, t.eps, stream));
    FP4_CUDA(kern::merge(scratch, t.merged, height, width, stream));
    const int tokens = rows / 4;
    FP4_CUDA(vision::kern::gemm(reinterpret_cast<const vision::kern::bf16_t*>(t.merged), tokens, 4 * kHidden,
                                reinterpret_cast<const vision::kern::bf16_t*>(t.merger), kHidden, t.zero_bias,
                                t.merge_out, vision::kern::GemmOut::bf16, stream));
    FP4_CUDA(vision::kern::gemm(reinterpret_cast<const vision::kern::bf16_t*>(t.merge_out), tokens, kHidden,
                                reinterpret_cast<const vision::kern::bf16_t*>(t.w_in), kOutput, t.zero_bias,
                                t.projected, vision::kern::GemmOut::bf16_gelu, stream));
    FP4_CUDA(vision::kern::gemm(reinterpret_cast<const vision::kern::bf16_t*>(t.projected), tokens, kOutput,
                                reinterpret_cast<const vision::kern::bf16_t*>(t.w_out), kOutput, t.zero_bias,
                                output, vision::kern::GemmOut::bf16, stream));
    return {};
}

MemoryUse Tower::memory() const noexcept { return impl_->mem; }
int Tower::max_patch_rows() const noexcept { return impl_->max_rows; }

}  // namespace fp4::vision::mistral
