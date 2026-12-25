// vq_load.h - Flash's routed experts from the hVQ release's parts into one device region (docs/flash/README.md):
// which tensors of which part go where (placement, before any byte is read), then one sequential O_DIRECT pass over
// each part through a pinned ring, every matrix tiled in place (vq_moe.h vq_tile), and the per-layer pointer tables
// vq_moe.h reads.
//
// Residuals (format version 2 parts): `residual` loads them for every expert, as the release ships; without it every
// layer runs R13. `hot` (optional, per expert layer a [kExperts] mask) keeps them only for the experts marked: the
// hot / cold split, --vq-hot.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <vector>

#include "src/gpu/result.h"
#include "src/nano/vq_gguf.h"
#include "src/nano/vq_moe.h"

namespace fp4::nano::vq {

struct Placement {
    static constexpr int kExpertsAll = 512;
    static constexpr uint64_t kNone = ~0ull;
    struct Run {
        uint32_t file;
        uint64_t src, bytes, dst;   // file offset, length, region offset
    };
    std::vector<std::filesystem::path> paths;   // per expert layer (the MTP head's last)
    std::vector<int> versions;                  // per expert layer: 1 or 2
    std::vector<Run> runs;                      // file order within each file, files in layer order
    std::vector<uint64_t> book, rbook;          // per expert layer: region offsets (rbook kNone: no residual loaded)
    std::vector<uint64_t> mats;                 // per expert layer [kExperts][4] (w1, w2, w1r, w2r): offset or kNone
    uint64_t bytes = 0;                         // the region
    uint64_t residual_bytes = 0;                // of which residual indices and books
    int residual_experts = 0;                   // expert layers x experts with their residual loaded
    size_t layers() const { return paths.size(); }
    size_t pointer_bytes() const { return layers() * 4 * static_cast<size_t>(kExpertsAll) * sizeof(void*); }
    static constexpr size_t kLiveBytes = static_cast<size_t>(kExpertsAll) * k::kVqRowGroups * 2;   // per layer: VqLayer::live
    size_t table_bytes() const { return pointer_bytes() + layers() * kLiveBytes; }
};

// `parts` per expert layer: the checkpoint's layer number of its MoE block, or -1 for the MTP head's part.
Result<Placement> place(const std::filesystem::path& dir, const std::vector<int>& parts, bool residual,
                        const std::vector<std::vector<char>>* hot = nullptr);

struct Loaded {
    std::vector<k::VqLayer> layers;
    double seconds = 0;
    double dead = 0;           // share of the experts' hidden units that are dead (vq_moe.h vq_pack_w1)
    uint64_t read_bytes = 0;   // from the disk (whole aligned chunks that hold a run)
};
// Reads every run into `region` (device), writes the pointer tables to `tables` (device, table_bytes()).
// tables null: no tables (nano_hold). held: the region is already filled (hold.h), only the tables are written.
Result<Loaded> load(const Placement& p, uint8_t* region, const uint8_t** tables, cudaStream_t s, bool held = false);

}  // namespace fp4::nano::vq
