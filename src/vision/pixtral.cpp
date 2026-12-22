// pixtral.cpp - Pixtral (pixtral.h): params.json's vision_encoder checked, the vision_encoder.*, patch_merger.*,
// pre_mm_projector_norm and vision_language_adapter.* tensors read from the consolidated safetensors into one
// device allocation (q|k|v and w1|w3 side by side, the patch convolution as a [W][592] matrix, the norms float32),
// and the forward pass on kern::gemm and pixtral_kernels.cu.
#include "src/vision/pixtral.h"

#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif

#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <format>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

#include "src/json/json.h"
#include "src/model/model.h"
#include "src/vision/kernels.h"
#include "src/vision/pixtral_kernels.h"

namespace fp4::vision {

namespace {

// One weights file, read at offsets: pread on Linux, a FILE with 64-bit seeks on Windows (a few hundred tensors of
// up to 25 MB once at the start: the plain C runtime is fast enough, no overlapped I/O).
class File {
public:
    explicit File(const std::filesystem::path& path) {
#ifdef _WIN32
        if (_wfopen_s(&f_, path.c_str(), L"rb") != 0) f_ = nullptr;
#else
        fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
#endif
    }
    ~File() {
#ifdef _WIN32
        if (f_) std::fclose(f_);
#else
        if (fd_ >= 0) ::close(fd_);
#endif
    }
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    bool ok() const {
#ifdef _WIN32
        return f_ != nullptr;
#else
        return fd_ >= 0;
#endif
    }
    Result<void> read_at(uint64_t offset, void* dst, size_t n, const std::filesystem::path& file) {
        auto* p = static_cast<char*>(dst);
#ifdef _WIN32
        if (_fseeki64(f_, static_cast<long long>(offset), SEEK_SET) != 0) return fail("seeking {} to {}", file.string(), offset);
        if (std::fread(p, 1, n, f_) != n) return fail("reading {} at {}: short read", file.string(), offset);
#else
        while (n > 0) {
            const ssize_t got = pread(fd_, p, n, static_cast<off_t>(offset));
            if (got < 0 && errno == EINTR) continue;
            if (got < 0) return fail("reading {} at {}: {}", file.string(), offset, std::generic_category().message(errno));
            if (got == 0) return fail("reading {} at {}: the file ends here", file.string(), offset);
            p += got;
            offset += static_cast<uint64_t>(got);
            n -= static_cast<size_t>(got);
        }
#endif
        return {};
    }

private:
#ifdef _WIN32
    std::FILE* f_ = nullptr;
#else
    int fd_ = -1;
#endif
};

Result<std::string> read_text(const std::filesystem::path& path) {
#ifdef _WIN32
    std::FILE* f = nullptr;
    if (_wfopen_s(&f, path.c_str(), L"rb") != 0) f = nullptr;
#else
    std::FILE* f = std::fopen(path.c_str(), "rbe");
#endif
    if (!f) return fail("cannot open {}", path.string());
    std::string text;
    char buf[65536];
    for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) text.append(buf, n);
    std::fclose(f);
    return text;
}

float bf16_to_float(uint16_t u) {
    const uint32_t w = static_cast<uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &w, 4);
    return f;
}

Result<void> cu(cudaError_t e, const char* what) {
    if (e != cudaSuccess) return fail("pixtral: {}: {}", what, cudaGetErrorString(e));
    return {};
}

uint64_t align256(uint64_t v) { return (v + 255) & ~uint64_t{255}; }

}  // namespace

Result<PixtralConfig> read_pixtral_config(const std::filesystem::path& model_dir) {
    const auto path = model_dir / "params.json";
    auto text = read_text(path);
    if (!text) return std::unexpected(text.error());
    json::Document doc;
    if (!doc.parse(*text)) return fail("{} is not JSON", path.string());
    const json::Value& p = doc.root();
    const json::Value* ve = p.find("vision_encoder");
    if (!ve || !ve->is_object()) return fail("{} has no vision_encoder: the checkpoint reads text only", path.string());
    std::string missing;
    auto num = [&](const json::Value& o, std::string_view key) -> double {
        const json::Value* v = o.find(key);
        if (!v || !v->is_number()) {
            missing += std::format(" {}", key);
            return 0;
        }
        return v->as_double();
    };
    PixtralConfig c;
    c.hidden = static_cast<int>(num(*ve, "hidden_size"));
    c.inter = static_cast<int>(num(*ve, "intermediate_size"));
    c.layers = static_cast<int>(num(*ve, "num_hidden_layers"));
    c.heads = static_cast<int>(num(*ve, "num_attention_heads"));
    c.patch = static_cast<int>(num(*ve, "patch_size"));
    c.image_size = static_cast<int>(num(*ve, "max_image_size"));
    c.merge = static_cast<int>(num(*ve, "spatial_merge_size"));
    c.theta = static_cast<float>(num(*ve, "rope_theta"));
    c.image_token = static_cast<int>(num(*ve, "image_token_id"));
    c.break_token = static_cast<int>(num(*ve, "image_break_token_id"));
    c.end_token = static_cast<int>(num(*ve, "image_end_token_id"));
    c.lm_width = static_cast<int>(num(p, "dim"));
    c.text_eps = static_cast<float>(num(p, "norm_eps"));
    if (!missing.empty()) return fail("{} lacks:{}", path.string(), missing);
    if (const json::Value* v = ve->find("num_channels"); v && v->is_number() && v->as_double() != 3)
        return fail("vision_encoder.num_channels is {}, not 3", v->as_double());
    if (const json::Value* v = ve->find("add_pre_mm_projector_layer_norm"); v && v->is_bool() && !v->as_bool())
        return fail("vision_encoder.add_pre_mm_projector_layer_norm is false (not supported)");
    if (const json::Value* v = ve->find("projector_gelu_tanh_approximate"); !v || !v->is_bool() || !v->as_bool())
        return fail("vision_encoder.projector_gelu_tanh_approximate is not true (only the tanh GELU is supported)");
    if (const json::Value* v = ve->find("adapter_bias"); v && v->is_bool() && v->as_bool())
        return fail("vision_encoder.adapter_bias is true (not supported)");
    if (const json::Value* v = ve->find("mm_projector_id"); v && v->is_string() && v->as_string() != "patch_merge")
        return fail("vision_encoder.mm_projector_id is {} (only patch_merge is supported)", v->as_string());
    if (c.hidden != c.heads * pix::kHeadDim || c.patch != 14 || c.merge != 2 || c.hidden % 256 || c.inter % 8 ||
        c.lm_width % 8 || c.layers < 1)
        return fail("vision_encoder: hidden {}, heads {}, patch {}, merge {}: not the shape these kernels are built for",
                    c.hidden, c.heads, c.patch, c.merge);
    return c;
}

Pixtral::~Pixtral() {
    if (stage_) cudaFreeHost(stage_);
    if (work_) cudaFree(work_);
    if (host_) cudaFreeHost(host_);
    else if (weights_) cudaFree(weights_);
    if (buf_[0]) cudaFree(buf_[0]);
    for (cudaEvent_t e : {copied_[0], copied_[1], used_[0], used_[1]})
        if (e) cudaEventDestroy(e);
    if (copy_) cudaStreamDestroy(copy_);
}

Result<std::unique_ptr<Pixtral>> Pixtral::load(const PixtralOptions& o, cudaStream_t stream) {
    const auto t0 = std::chrono::steady_clock::now();
    auto cfg = read_pixtral_config(o.model_dir);
    if (!cfg) return std::unexpected(cfg.error());
    std::unique_ptr<Pixtral> P(new Pixtral);
    P->c_ = *cfg;
    const PixtralConfig& c = P->c_;
    const int W = c.hidden, F = c.inter, E = c.lm_width, L = c.layers;
    const int side = 2 * ((c.image_size + 2 * c.patch - 1) / (2 * c.patch));   // whole cells, as media's planner rounds
    P->max_rows_ = std::max(4, std::min(o.max_rows, side * side));
    auto index = model::TensorIndex::open(o.model_dir);
    if (!index) return fail_with("pixtral: reading the checkpoint's tensor index", index.error());

    // The device layout: every piece 256-byte aligned.
    struct Piece {
        std::string name;
        std::vector<int64_t> shape;
        uint64_t dst = 0;       // offset in the allocation
        int kind = 0;           // 0: BF16 as stored, 1: BF16 -> float32, 2: patch conv padded to [W][592]
        const model::TensorInfo* info = nullptr;
    };
    std::vector<Piece> pieces;
    uint64_t at = 0;
    auto add = [&](std::string name, std::vector<int64_t> shape, int kind, uint64_t bytes) -> uint64_t {
        const uint64_t a = at;
        pieces.push_back({std::move(name), std::move(shape), a, kind, nullptr});
        at = align256(at + bytes);
        return a;
    };
    // pieces that share one region (q|k|v, w1|w3) are added at explicit offsets
    auto add_at = [&](std::string name, std::vector<int64_t> shape, uint64_t dst) {
        pieces.push_back({std::move(name), std::move(shape), dst, 0, nullptr});
    };
    const uint64_t WW = uint64_t(W) * W * 2, FW = uint64_t(F) * W * 2;
    const uint64_t off_patch = add("vision_encoder.patch_conv.weight", {W, 3, c.patch, c.patch}, 2, uint64_t(W) * pix::kPatchK * 2);
    const uint64_t off_ln_pre = add("vision_encoder.ln_pre.weight", {W}, 1, uint64_t(W) * 4);
    struct LOff {
        uint64_t qkv, wo, w13, w2, an, fn;
    };
    std::vector<LOff> lo(static_cast<size_t>(L));
    for (int l = 0; l < L; ++l) {
        const std::string p = std::format("vision_encoder.transformer.layers.{}.", l);
        LOff& x = lo[static_cast<size_t>(l)];
        x.qkv = at;
        at = align256(at + 3 * WW);
        add_at(p + "attention.wq.weight", {W, W}, x.qkv);
        add_at(p + "attention.wk.weight", {W, W}, x.qkv + WW);
        add_at(p + "attention.wv.weight", {W, W}, x.qkv + 2 * WW);
        x.wo = add(p + "attention.wo.weight", {W, W}, 0, WW);
        x.w13 = at;
        at = align256(at + 2 * FW);
        add_at(p + "feed_forward.w1.weight", {F, W}, x.w13);
        add_at(p + "feed_forward.w3.weight", {F, W}, x.w13 + FW);
        x.w2 = add(p + "feed_forward.w2.weight", {W, F}, 0, FW);
        x.an = add(p + "attention_norm.weight", {W}, 1, uint64_t(W) * 4);
        x.fn = add(p + "ffn_norm.weight", {W}, 1, uint64_t(W) * 4);
    }
    const uint64_t off_pre = add("pre_mm_projector_norm.weight", {W}, 1, uint64_t(W) * 4);
    const uint64_t off_merge = add("patch_merger.merging_layer.weight", {W, 4 * W}, 0, uint64_t(W) * 4 * W * 2);
    const uint64_t off_in = add("vision_language_adapter.w_in.weight", {E, W}, 0, uint64_t(E) * W * 2);
    const uint64_t off_out = add("vision_language_adapter.w_out.weight", {E, E}, 0, uint64_t(E) * E * 2);
    const uint64_t zero_bytes = uint64_t(std::max({3 * W, 2 * F, E, 4 * W})) * 4;
    const uint64_t off_zero = at;
    at = align256(at + zero_bytes);
    P->weight_bytes_ = at;

    uint64_t largest = 0;
    for (Piece& p : pieces) {
        p.info = index->find(p.name);
        if (!p.info) return fail("pixtral: the checkpoint has no {}", p.name);
        if (p.info->dtype != model::DType::bf16) return fail("pixtral: {} is {}, not BF16", p.name, model::dtype_name(p.info->dtype));
        bool ok = p.info->ndim == p.shape.size();
        for (size_t d = 0; ok && d < p.shape.size(); ++d) ok = p.info->shape[d] == p.shape[d];
        if (!ok) return fail("pixtral: {} is {}, not the shape expected", p.name, p.info->shape_text());
        largest = std::max(largest, p.info->bytes);
    }

    if (o.host_weights) {
        FP4_TRY(cu(cudaHostAlloc(&P->host_, P->weight_bytes_, cudaHostAllocMapped | cudaHostAllocPortable),
                   "the weights in pinned host memory"));
        FP4_TRY(cu(cudaHostGetDevicePointer(&P->weights_, P->host_, 0), "the weights' device address"));
    } else {
        FP4_TRY(cu(cudaMalloc(&P->weights_, P->weight_bytes_), "the weights"));
    }
    auto* base = static_cast<uint8_t*>(P->weights_);
    auto* hbase = static_cast<uint8_t*>(P->host_);   // host_weights: tensors go straight to their place
    if (hbase) std::memset(hbase + off_zero, 0, zero_bytes);
    else FP4_TRY(cu(cudaMemsetAsync(base + off_zero, 0, zero_bytes, stream), "zero biases"));
    // reads: one tensor at a time through a pinned buffer (the largest is 25 MB)
    void* pin = nullptr;
    FP4_TRY(cu(cudaMallocHost(&pin, std::max<uint64_t>(largest, uint64_t(W) * pix::kPatchK * 2) * 2 + 4096), "a pinned buffer"));
    std::vector<std::unique_ptr<File>> files(index->files().size());
    auto done = [&] {
        files.clear();
        cudaFreeHost(pin);
    };
    for (const Piece& p : pieces) {
        const auto& path = index->files()[p.info->file];
        auto& file = files[p.info->file];
        if (!file) file = std::make_unique<File>(path);
        if (!file->ok()) {
            done();
            return fail("cannot open {}", path.string());
        }
        auto* raw = hbase && p.kind == 0 ? hbase + p.dst : static_cast<uint8_t*>(pin);
        if (auto r = file->read_at(p.info->offset, raw, p.info->bytes, path); !r) {
            done();
            return std::unexpected(r.error());
        }
        const auto* src = reinterpret_cast<const uint16_t*>(raw);
        const size_t n = p.info->bytes / 2;
        const void* up = raw;
        size_t up_bytes = p.info->bytes;
        if (p.kind == 1) {   // float32 after the raw bytes
            auto* f = reinterpret_cast<float*>(raw + align256(p.info->bytes));
            for (size_t i = 0; i < n; ++i) f[i] = bf16_to_float(src[i]);
            up = f, up_bytes = n * 4;
        } else if (p.kind == 2) {   // [W][588] -> [W][592]
            auto* d = reinterpret_cast<uint16_t*>(raw + align256(p.info->bytes));
            for (int r = 0; r < W; ++r)
                for (int i = 0; i < pix::kPatchK; ++i) d[size_t(r) * pix::kPatchK + i] = i < 588 ? src[size_t(r) * 588 + i] : 0;
            up = d, up_bytes = size_t(W) * pix::kPatchK * 2;
        }
        if (hbase) {
            if (p.kind != 0) std::memcpy(hbase + p.dst, up, up_bytes);
        } else if (auto r = cu(cudaMemcpyAsync(base + p.dst, up, up_bytes, cudaMemcpyHostToDevice, stream), "uploading a weight");
                   !r || !(r = cu(cudaStreamSynchronize(stream), "uploading a weight"))) {
            done();
            return std::unexpected(r.error());
        }
    }
    done();

    P->layers_.reset(new Layer[static_cast<size_t>(L)]);
    for (int l = 0; l < L; ++l) {
        const LOff& x = lo[static_cast<size_t>(l)];
        P->layers_[l] = {reinterpret_cast<const uint16_t*>(base + x.qkv), reinterpret_cast<const uint16_t*>(base + x.wo),
                         reinterpret_cast<const uint16_t*>(base + x.w13), reinterpret_cast<const uint16_t*>(base + x.w2),
                         reinterpret_cast<const float*>(base + x.an), reinterpret_cast<const float*>(base + x.fn)};
    }
    P->patch_w_ = reinterpret_cast<const uint16_t*>(base + off_patch);
    P->ln_pre_ = reinterpret_cast<const float*>(base + off_ln_pre);
    P->pre_mm_ = reinterpret_cast<const float*>(base + off_pre);
    P->merge_w_ = reinterpret_cast<const uint16_t*>(base + off_merge);
    P->ad_in_ = reinterpret_cast<const uint16_t*>(base + off_in);
    P->ad_out_ = reinterpret_cast<const uint16_t*>(base + off_out);
    P->zero_ = base + off_zero;
    if (hbase) {
        // piece l: layer l's tensors, laid out one after the other above; piece L: the norm, the merge and the adapter
        for (int l = 0; l < L; ++l) {
            P->from_.push_back(lo[static_cast<size_t>(l)].qkv);
            P->to_.push_back(lo[static_cast<size_t>(l)].fn + align256(uint64_t(W) * 4));
        }
        P->from_.push_back(off_pre);
        P->to_.push_back(off_zero);
        for (size_t k = 0; k < P->from_.size(); ++k) P->buf_bytes_ = std::max(P->buf_bytes_, P->to_[k] - P->from_[k]);
        FP4_TRY(cu(cudaMalloc(&P->buf_[0], 2 * P->buf_bytes_), "the layer buffers"));
        P->buf_[1] = static_cast<uint8_t*>(P->buf_[0]) + P->buf_bytes_;
        FP4_TRY(cu(cudaStreamCreateWithFlags(&P->copy_, cudaStreamNonBlocking), "the copy stream"));
        for (cudaEvent_t* e : {&P->copied_[0], &P->copied_[1], &P->used_[0], &P->used_[1]})
            FP4_TRY(cu(cudaEventCreateWithFlags(e, cudaEventDisableTiming), "an event"));
    }

    // The workspace for max_rows patch rows (n) and n / 4 merged rows:
    //   x float32 [n][W]; h BF16 [n][W]; qkv BF16 [n][3W] (also the SwiGLU output [n][F], F <= 3W, and the merged
    //   rows); att BF16 [n][W]; gu BF16 [n][2F] (also the padded patches and the adapter's hidden rows);
    //   pin float32 [n][588] (the patches on the device).
    const uint64_t n = static_cast<uint64_t>(P->max_rows_);
    if (F > 3 * W) return fail("pixtral: intermediate {} above 3 x hidden", F);
    const uint64_t sx = align256(n * W * 4), sh = align256(n * W * 2), sq = align256(n * 3 * W * 2), sa = sh;
    const uint64_t sg = align256(std::max({n * 2 * F * 2, n * pix::kPatchK * 2, n / 4 * E * 2})),
                   sp = align256(n * 588 * 4);
    // host_weights: the zero biases in GPU memory too (every product's CTAs read them), and the layer buffers counted
    const uint64_t sz = hbase ? align256(zero_bytes) : 0;
    P->work_bytes_ = sx + sh + sq + sa + sg + sp + sz;
    FP4_TRY(cu(cudaMalloc(&P->work_, P->work_bytes_), "the workspace"));
    auto* w = static_cast<uint8_t*>(P->work_);
    if (hbase) {
        P->zero_ = w + sx + sh + sq + sa + sg + sp;
        FP4_TRY(cu(cudaMemset(w + sx + sh + sq + sa + sg + sp, 0, zero_bytes), "zero biases"));
        P->work_bytes_ += 2 * P->buf_bytes_;
    }
    P->x_ = reinterpret_cast<float*>(w);
    P->h_ = reinterpret_cast<uint16_t*>(w + sx);
    P->qkv_ = reinterpret_cast<uint16_t*>(w + sx + sh);
    P->att_ = reinterpret_cast<uint16_t*>(w + sx + sh + sq);
    P->gu_ = reinterpret_cast<uint16_t*>(w + sx + sh + sq + sa);
    P->pin_ = reinterpret_cast<float*>(w + sx + sh + sq + sa + sg);
    P->pb_ = P->gu_;
    FP4_TRY(cu(cudaMallocHost(reinterpret_cast<void**>(&P->stage_), n * 588 * 4), "the patch staging buffer"));
    P->load_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return P;
}

Result<void> Pixtral::encode(const float* patches, int gy, int gx, uint16_t* out, cudaStream_t s) {
    const PixtralConfig& c = c_;
    const int W = c.hidden, F = c.inter, E = c.lm_width, H = c.heads;
    if (gy < 2 || gx < 2 || gy % 2 || gx % 2 || int64_t{gy} * gx > max_rows_)
        return fail("pixtral: a grid of {} x {} patches (at most {} rows, both sides even)", gy, gx, max_rows_);
    const int n = gy * gx, nm = n / 4;
    using kern::GemmOut;
    auto gemm = [&](const uint16_t* x, int rows, int k, const uint16_t* wt, int m, void* y, GemmOut how, const char* what) {
        return cu(kern::gemm(x, rows, k, wt, m, zero_, y, how, s), what);
    };
    // the patches: host -> pinned -> device (the caller's buffer is free when this returns)
    FP4_TRY(cu(cudaStreamSynchronize(s), "waiting for the last encode"));
    std::memcpy(stage_, patches, size_t(n) * 588 * 4);
    FP4_TRY(cu(cudaMemcpyAsync(pin_, stage_, size_t(n) * 588 * 4, cudaMemcpyHostToDevice, s), "the patches"));
    FP4_TRY(cu(pix::pad_patches(pin_, n, pb_, s), "padding the patches"));
    // patch embedding (no bias) in float32, then ln_pre in place: the residual stream
    FP4_TRY(gemm(pb_, n, pix::kPatchK, patch_w_, W, x_, GemmOut::f32, "the patch embedding"));
    FP4_TRY(cu(pix::rms_rows_f32(x_, ln_pre_, n, W, c.eps, s), "ln_pre"));
    // host_weights: piece k copied into buf_[k & 1] once that buffer's last reader (piece k - 2) is done
    const auto issue = [&](int k) -> Result<void> {
        const int b = k & 1;
        FP4_TRY(cu(cudaStreamWaitEvent(copy_, used_[b], 0), "the copy waits for its buffer"));
        FP4_TRY(cu(cudaMemcpyAsync(buf_[b], static_cast<const uint8_t*>(host_) + from_[static_cast<size_t>(k)],
                                   to_[static_cast<size_t>(k)] - from_[static_cast<size_t>(k)], cudaMemcpyHostToDevice, copy_),
                   "copying a layer's weights"));
        return cu(cudaEventRecord(copied_[b], copy_), "the copy's event");
    };
    if (host_) {
        FP4_TRY(cu(cudaEventRecord(used_[0], s), "an event"));   // both buffers free: the stream was synchronized
        FP4_TRY(cu(cudaEventRecord(used_[1], s), "an event"));
        FP4_TRY(issue(0));
        FP4_TRY(issue(1));   // pieces 0 .. layers: at least two (a layer and the tail)
    }
    const auto ready = [&](int k) { return host_ ? cu(cudaStreamWaitEvent(s, copied_[k & 1], 0), "waiting for a layer's copy") : Result<void>{}; };
    const auto done = [&](int k) -> Result<void> {   // piece k's buffer is free again; the piece two ahead goes in
        if (!host_) return {};
        FP4_TRY(cu(cudaEventRecord(used_[k & 1], s), "an event"));
        return k + 2 <= c.layers ? issue(k + 2) : Result<void>{};
    };
    pix::RopeFreqs freqs;
    for (int m = 0; m < pix::kHeadDim / 2; ++m)
        freqs.f[m] = static_cast<float>(std::pow(static_cast<double>(c.theta), -2.0 * m / pix::kHeadDim));
    for (int l = 0; l < c.layers; ++l) {
        const Layer& L = layers_[l];
        FP4_TRY(ready(l));
        FP4_TRY(cu(pix::rms_rows(x_, staged(L.attn_norm, l), n, W, c.eps, h_, s), "attention_norm"));
        FP4_TRY(gemm(h_, n, W, staged(L.qkv, l), 3 * W, qkv_, GemmOut::bf16, "wq|wk|wv"));
        FP4_TRY(cu(pix::rope2d(qkv_, n, gx, H, freqs, s), "rope"));
        FP4_TRY(cu(pix::attention(qkv_, n, H, att_, s), "attention"));
        FP4_TRY(gemm(att_, n, W, staged(L.wo, l), W, x_, GemmOut::f32_add, "wo"));
        FP4_TRY(cu(pix::rms_rows(x_, staged(L.ffn_norm, l), n, W, c.eps, h_, s), "ffn_norm"));
        FP4_TRY(gemm(h_, n, W, staged(L.w13, l), 2 * F, gu_, GemmOut::bf16, "w1|w3"));
        FP4_TRY(cu(pix::swiglu(gu_, n, F, qkv_, s), "swiglu"));
        FP4_TRY(gemm(qkv_, n, F, staged(L.w2, l), W, x_, GemmOut::f32_add, "w2"));
        FP4_TRY(done(l));
    }
    // the merge and the adapter
    const int T = c.layers;   // the tail's piece
    FP4_TRY(ready(T));
    FP4_TRY(cu(pix::rms_rows(x_, staged(pre_mm_, T), n, W, c.text_eps, h_, s), "pre_mm_projector_norm"));
    FP4_TRY(cu(pix::unfold2(h_, gy, gx, W, att_, s), "unfold"));   // [nm][4W] = n * W values: att_ holds them
    FP4_TRY(gemm(att_, nm, 4 * W, staged(merge_w_, T), W, qkv_, GemmOut::bf16, "merging_layer"));
    FP4_TRY(gemm(qkv_, nm, W, staged(ad_in_, T), E, gu_, GemmOut::bf16_gelu, "adapter w_in"));
    FP4_TRY(gemm(gu_, nm, E, staged(ad_out_, T), E, out, GemmOut::bf16, "adapter w_out"));
    return done(T);
}

}  // namespace fp4::vision
