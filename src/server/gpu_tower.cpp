// gpu_tower.cpp - open_gpu_tower (gpu_tower.h): src/vision's Tower on a stream of its own, and its output rows
// converted to BF16 straight into the embedding cache's blocks. Every call runs on the server's vision worker thread.
#include "src/server/gpu_tower.h"

#include <cuda_runtime.h>

#include <format>
#include <vector>

#include "src/gpu/gpu.h"
#include "src/gpu/stream.h"
#include "src/vision/kernels.h"
#include "src/vision/tower.h"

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
        grids_.clear();
        for (const media::Grid& g : grids) grids_.push_back({g.t, g.h, g.w});
        auto tokens = tower_->encode(patches, false, grids_, stream_.get());
        if (!tokens) return std::unexpected(tokens.error());
        // The tower's rows are BF16 [tokens][2048] in the order of the grids, valid until the next encode: each grid's
        // rows are copied into its own cache block (device to device, about 4 KiB a row).
        static_assert(sizeof(vision::kern::bf16_t) == sizeof(uint16_t));
        const vision::kern::bf16_t* y = tower_->output();
        int64_t at = 0;
        for (size_t i = 0; i < grids.size(); ++i) {
            const int64_t n = vision::tokens_of(grids_[i]);
            FP4_CUDA(cudaMemcpyAsync(out[i], y + at * vision::kOut, static_cast<size_t>(n) * vision::kOut * sizeof(uint16_t),
                                     cudaMemcpyDeviceToDevice, stream_.get()));
            at += n;
        }
        if (at != *tokens) return fail("gpu tower: {} rows for grids of {} rows", *tokens, at);
        return stream_.sync();   // the rows are complete before the engine is handed them (engine_api.h MediaRows)
    }

    static Result<std::unique_ptr<TowerBackend>> open(const GpuTowerOptions& o) {
        static_assert(vision::kOut == kVisionWidth);
        std::unique_ptr<GpuTower> t(new GpuTower);
        auto st = gpu::Stream::create(0);   // normal priority; the engine's stream has the highest
        if (!st) return std::unexpected(st.error());
        t->stream_ = std::move(*st);
        vision::TowerOptions to;
        to.model_dir = o.model_dir;
        to.max_rows = static_cast<int>(o.max_patch_rows);
        auto tower = vision::Tower::load(to, t->stream_.get());
        if (!tower) return fail_with("loading the vision tower", tower.error());
        t->tower_ = std::move(*tower);
        const vision::MemoryUse mem = t->tower_->memory();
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
        t->text_ = std::format("src/vision on the GPU: weights {:.2f} GiB, workspace {:.2f} GiB for {} patch rows, "
                               "embedding cache {} MiB, loaded in {:.1f} s",
                               static_cast<double>(mem.weights) / kGiB, static_cast<double>(mem.workspace) / kGiB,
                               t->tower_->max_rows(), bytes >> 20, t->tower_->load_seconds());
        return std::unique_ptr<TowerBackend>(std::move(t));
    }

private:
    GpuTower() = default;
    gpu::Stream stream_;
    std::unique_ptr<vision::Tower> tower_;
    std::shared_ptr<uint16_t> arena_;
    int64_t rows_ = 0;
    int64_t tower_bytes_ = 0;   // noted in gpu::held
    std::string text_;
    std::vector<vision::Grid> grids_;
};

}  // namespace

Result<std::unique_ptr<TowerBackend>> open_gpu_tower(const GpuTowerOptions& options) { return GpuTower::open(options); }

}  // namespace fp4::server
