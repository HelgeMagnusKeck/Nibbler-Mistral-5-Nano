// gpu_tower.cpp - open_gpu_tower (gpu_tower.h): src/vision's Pixtral (Mistral 5's image encoder) on a stream of its
// own, its output rows written straight into the embedding cache's blocks. Every call runs on the server's vision worker thread.
#include "src/server/gpu_tower.h"

#include <cuda_runtime.h>

#include <format>
#include <vector>

#include "src/gpu/gpu.h"
#include "src/gpu/stream.h"
#include "src/vision/pixtral.h"

namespace fp4::server {

namespace {

class GpuTower final : public TowerBackend {
public:
    ~GpuTower() override { gpu::note_held(-tower_device_, -tower_pinned_); }
    std::shared_ptr<uint16_t> arena() const override { return arena_; }
    int64_t arena_rows() const override { return rows_; }
    int64_t max_patch_rows() const override { return tower_->max_rows(); }
    std::string describe() const override { return text_; }

    Result<void> encode(const float* patches, std::span<const media::Grid> grids, std::span<uint16_t* const> out) override {
        if (grids.size() != out.size()) return fail("gpu tower: {} grids, {} outputs", grids.size(), out.size());
        // one picture at a time, its rows written by the adapter's last product straight into its cache block
        const float* p = patches;
        for (size_t i = 0; i < grids.size(); ++i) {
            const media::Grid& g = grids[i];
            if (g.t != 1) return fail("gpu tower: a grid of {} frames", g.t);
            FP4_TRY(tower_->encode(p, g.h, g.w, out[i], stream_.get()));
            p += int64_t{g.h} * g.w * kPatchValues;
        }
        return stream_.sync();   // the rows are complete before the engine is handed them (engine_api.h MediaRows)
    }

    static Result<std::unique_ptr<TowerBackend>> open(const GpuTowerOptions& o) {
        std::unique_ptr<GpuTower> t(new GpuTower);
        auto st = gpu::Stream::create(0);   // normal priority; the engine's stream has the highest
        if (!st) return std::unexpected(st.error());
        t->stream_ = std::move(*st);
        vision::PixtralOptions to;
        to.model_dir = o.model_dir;
        to.max_rows = static_cast<int>(o.max_patch_rows);
        auto tower = vision::Pixtral::load(to, t->stream_.get());
        if (!tower) return fail_with("loading the image encoder", tower.error());
        t->tower_ = std::move(*tower);
        if (t->tower_->config().lm_width != kVisionWidth)
            return fail("the image encoder writes rows of {}, the server expects {}", t->tower_->config().lm_width, kVisionWidth);
        const bool host = t->tower_->weights_on_host();
        const uint64_t weights = t->tower_->weight_bytes(), workspace = t->tower_->workspace_bytes();
        // The tower's memory and the cache's in the process's own count (gpu::held, GET /health): the workspace (and the
        // layer buffers) in GPU memory, the weights pinned; the cache may outlive this backend (shared), so its deleter
        // takes its bytes off.
        t->tower_device_ = static_cast<int64_t>(workspace + (host ? 0 : weights));
        t->tower_pinned_ = static_cast<int64_t>(host ? weights : 0);
        gpu::note_held(t->tower_device_, t->tower_pinned_);
        // The embedding cache in pinned mapped host memory too, out of the GPU share the engine fits its context to:
        // the encoder writes a picture's rows once, the engine's media_rows kernel reads each row once per prompt read.
        void* host_rows = nullptr;
        void* rows = nullptr;
        const size_t bytes = static_cast<size_t>(o.cache_rows) * kVisionWidth * sizeof(uint16_t);
        FP4_CUDA(cudaHostAlloc(&host_rows, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
        if (const cudaError_t e = cudaHostGetDevicePointer(&rows, host_rows, 0); e != cudaSuccess) {
            cudaFreeHost(host_rows);
            return fail("the embedding cache's device address: {}", cudaGetErrorString(e));
        }
        gpu::note_held(0, static_cast<int64_t>(bytes));
        t->arena_ = std::shared_ptr<uint16_t>(static_cast<uint16_t*>(rows), [bytes, host_rows](uint16_t*) {
            cudaFreeHost(host_rows);
            gpu::note_held(0, -static_cast<int64_t>(bytes));
        });
        t->rows_ = o.cache_rows;
        constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
        t->text_ = std::format("Pixtral on the GPU: weights {:.2f} GiB {}, GPU memory {:.2f} GiB (workspace for {} patch "
                               "rows{}), embedding cache {} MiB in pinned host memory, loaded in {:.1f} s",
                               static_cast<double>(weights) / kGiB,
                               host ? "in pinned host memory (a layer at a time copied to the GPU)" : "in GPU memory",
                               static_cast<double>(workspace) / kGiB, t->tower_->max_rows(), host ? ", two layer buffers" : "",
                               bytes >> 20, t->tower_->load_seconds());
        return std::unique_ptr<TowerBackend>(std::move(t));
    }

private:
    GpuTower() = default;
    gpu::Stream stream_;
    std::unique_ptr<vision::Pixtral> tower_;
    std::shared_ptr<uint16_t> arena_;
    int64_t rows_ = 0;
    int64_t tower_device_ = 0, tower_pinned_ = 0;   // noted in gpu::held
    std::string text_;
};

}  // namespace

Result<std::unique_ptr<TowerBackend>> open_gpu_tower(const GpuTowerOptions& options) { return GpuTower::open(options); }

}  // namespace fp4::server
