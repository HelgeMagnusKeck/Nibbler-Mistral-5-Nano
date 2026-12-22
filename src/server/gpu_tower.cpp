// gpu_tower.cpp - the Mistral vision tower behind the server's media path.
#include "src/server/gpu_tower.h"

#include <cuda_runtime.h>

#include <format>
#include <vector>

#include "src/gpu/gpu.h"
#include "src/gpu/stream.h"
#include "src/vision/mistral_tower.h"

namespace fp4::server {

namespace {

class GpuTower final : public TowerBackend {
public:
    ~GpuTower() override { gpu::note_held(-tower_bytes_, 0); }
    std::shared_ptr<uint16_t> arena() const override { return arena_; }
    int64_t arena_rows() const override { return rows_; }
    int64_t max_patch_rows() const override { return tower_->max_patch_rows(); }
    std::string describe() const override { return text_; }

    Result<void> encode(const float* patches, std::span<const media::Grid> grids, std::span<uint16_t* const> out) override {
        if (grids.size() != out.size()) return fail("gpu tower: {} grids, {} outputs", grids.size(), out.size());
        const float* src = patches;
        for (size_t i = 0; i < grids.size(); ++i) {
            const media::Grid& g = grids[i];
            if (g.t != 1) return fail("Mistral vision does not accept temporal grids");
            const int64_t rows = int64_t{g.h} * g.w;
            FP4_TRY(tower_->encode(src, static_cast<int>(rows), g.h, g.w, out[i], stream_.get()));
            src += rows * media::kMistralRowValues;
        }
        return stream_.sync();
    }

    static Result<std::unique_ptr<TowerBackend>> open(const GpuTowerOptions& o) {
        static_assert(kVisionWidth == 3072);
        std::unique_ptr<GpuTower> t(new GpuTower);
        auto st = gpu::Stream::create(0);   // normal priority; the engine's stream has the highest
        if (!st) return std::unexpected(st.error());
        t->stream_ = std::move(*st);
        vision::mistral::TowerOptions to;
        to.model_dir = o.model_dir;
        to.max_patch_rows = static_cast<int>(o.max_patch_rows);
        to.stream_weights = true;
        auto tower = vision::mistral::Tower::load(to, t->stream_.get());
        if (!tower) return fail_with("loading the vision tower", tower.error());
        t->tower_ = std::move(*tower);
        const vision::mistral::MemoryUse mem = t->tower_->memory();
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
        t->text_ = std::format("Mistral vision on the GPU: weights {:.2f} GiB, pinned-host weights {:.2f} GiB, "
                               "workspace {:.2f} GiB for {} patch rows, embedding cache {} MiB",
                               static_cast<double>(mem.weights) / kGiB, static_cast<double>(mem.host_weights) / kGiB,
                               static_cast<double>(mem.workspace) / kGiB, t->tower_->max_patch_rows(), bytes >> 20);
        return std::unique_ptr<TowerBackend>(std::move(t));
    }

private:
    GpuTower() = default;
    gpu::Stream stream_;
    std::unique_ptr<vision::mistral::Tower> tower_;
    std::shared_ptr<uint16_t> arena_;
    int64_t rows_ = 0;
    int64_t tower_bytes_ = 0;   // noted in gpu::held
    std::string text_;
};

}  // namespace

Result<std::unique_ptr<TowerBackend>> open_gpu_tower(const GpuTowerOptions& options) { return GpuTower::open(options); }

}  // namespace fp4::server
