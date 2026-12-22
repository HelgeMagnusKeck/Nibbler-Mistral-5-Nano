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
    ~GpuTower() override { gpu::note_held(-tower_bytes_, 0); }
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
        struct {
            uint64_t weights, workspace;
        } mem{t->tower_->weight_bytes(), t->tower_->workspace_bytes()};
        // The tower's device memory and the cache's in the process's own count (gpu::held, GET /health); the cache
        // may outlive this backend (shared), so its deleter takes its bytes off.
        t->tower_bytes_ = static_cast<int64_t>(mem.weights + mem.workspace);
        gpu::note_held(t->tower_bytes_, 0);
        void* p = nullptr;
        const size_t bytes = static_cast<size_t>(o.cache_rows) * kVisionWidth * sizeof(uint16_t);
        FP4_CUDA(cudaMalloc(&p, bytes));
        gpu::note_held(static_cast<int64_t>(bytes), 0);
        t->arena_ = std::shared_ptr<uint16_t>(static_cast<uint16_t*>(p), [bytes](uint16_t* q) {
            cudaFree(q);
            gpu::note_held(-static_cast<int64_t>(bytes), 0);
        });
        t->rows_ = o.cache_rows;
        constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
        t->text_ = std::format("Pixtral on the GPU: weights {:.2f} GiB, workspace {:.2f} GiB for {} patch rows, "
                               "embedding cache {} MiB, loaded in {:.1f} s",
                               static_cast<double>(mem.weights) / kGiB, static_cast<double>(mem.workspace) / kGiB,
                               t->tower_->max_rows(), bytes >> 20, t->tower_->load_seconds());
        return std::unique_ptr<TowerBackend>(std::move(t));
    }

private:
    GpuTower() = default;
    gpu::Stream stream_;
    std::unique_ptr<vision::Pixtral> tower_;
    std::shared_ptr<uint16_t> arena_;
    int64_t rows_ = 0;
    int64_t tower_bytes_ = 0;   // noted in gpu::held
    std::string text_;
};

}  // namespace

Result<std::unique_ptr<TowerBackend>> open_gpu_tower(const GpuTowerOptions& options) { return GpuTower::open(options); }

}  // namespace fp4::server
