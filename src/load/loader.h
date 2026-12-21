// loader.h - reads the original safetensors files (main model and DFlash 2 drafter) straight into their places
// (design F5, A9): unbuffered overlapped reads of 4 MiB into a ring of pinned mapped buffers, one GPU conversion
// kernel per block that copies each tensor piece to the device block or to mapped host memory and permutes the
// routed experts into fragment order on the way (fragment.h). No converter, no derived file.
//
// Use:  auto plan = load::make_plan(options);                        // headers only, ~0.1 s
//       auto arena = gpu::Arena::create(plan->device_bytes() + rest); // the weights' block first (F2)
//       auto weights = load::load(std::move(*plan), *arena, stream);  // reads everything
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "src/gpu/arena.h"
#include "src/model/model.h"
#include "src/model/paths.h"

namespace fp4::load {

struct LoadOptions {
    std::filesystem::path main_dir = model::dev_model_dir();        // the engine sets both (CoreOptions)
    std::filesystem::path drafter_dir = model::dev_drafter_dir();   // empty: no drafter
    uint32_t slots = 24;                 // pinned read buffers (96 MiB)
    uint32_t in_flight = 16;             // reads in flight (S15: 16 x 4 MiB); the other buffers wait for conversion
    uint32_t block_bytes = 4u << 20;     // read size
    // The gather tables (embedding, n-gram table, drafter codebooks; ~20.3 GiB) in the device block instead of mapped
    // host memory (CoreOptions::tables_gpu, server --tables-gpu): for a machine whose GPU can map too little of
    // Windows' RAM (a 64 GB machine: about half of it). Only kernels read them, through Region::ptr, so the place
    // changes no reader; there is still one copy.
    bool tables_device = false;
    bool skip_ngram = false;             // --ngram-ssd: the n-gram table stays on the SSD (plan skips its region)
};

enum class Where : uint8_t { device, mapped, skip };
enum class Layout : uint8_t { as_stored, fp4_codes, fp4_scales };

// A destination: one piece of the device block, or one mapped allocation.
struct Region {
    std::string tag;
    Where where = Where::device;
    uint64_t bytes = 0;
    void* ptr = nullptr;    // after load: device address (mapped: the device-side pointer)
    void* host = nullptr;   // after load, mapped only: CPU address
    bool table = false;     // a gather table (LoadOptions::tables_device decides its place)
};

// Where one tensor goes.
struct Placed {
    uint32_t region = 0;
    uint64_t offset = 0;      // of the tensor's byte 0 (any layout) in its region
    Where where = Where::skip;
    Layout layout = Layout::as_stored;
    uint32_t cols = 0;        // K for the FP4 layouts
};

struct Chunk {
    uint32_t file = 0;        // index into LoadPlan::files()
    uint64_t offset = 0;      // multiple of 4096
    uint32_t bytes = 0;       // multiple of 4096, <= block_bytes
    uint32_t need = 0;        // bytes that must arrive (the last needed byte, relative to offset)
    uint32_t first_piece = 0, pieces = 0;
};

struct Piece {
    uint32_t region = 0;
    uint64_t dst_offset = 0;  // the tensor's byte 0 in the region
    uint64_t tofs = 0;        // tensor-relative first byte
    uint32_t src = 0;         // offset in the chunk
    uint32_t bytes = 0;
    Layout layout = Layout::as_stored;
    uint32_t cols = 0;
};

// Everything decided before a byte of weights is read: configs, tensor indexes, regions, read blocks, pieces.
class LoadPlan {
public:
    LoadOptions options;
    model::TextConfig config;
    model::DrafterConfig drafter_config;
    model::TensorIndex main;
    model::TensorIndex drafter;              // empty without a drafter
    std::vector<Placed> main_placed;         // per tensor of `main`
    std::vector<Placed> drafter_placed;
    std::vector<Region> regions;
    std::vector<std::filesystem::path> files;   // main files, then the drafter's; in read order: see chunks
    std::vector<Chunk> chunks;               // in read order
    std::vector<Piece> pieces;
    uint32_t max_pieces = 0;                 // per chunk
    uint32_t ngram_region = UINT32_MAX, embedding_region = UINT32_MAX;
    uint32_t expert_codes = UINT32_MAX, expert_scales = UINT32_MAX, expert_scale2 = UINT32_MAX,
             expert_input_scale = UINT32_MAX;

    uint64_t device_bytes() const;   // the device block the weights need (regions with their alignment)
    uint64_t mapped_bytes() const;   // mapped regions (without the loader's own ring)
    uint64_t table_bytes() const;    // the gather tables, mapped or in the device block (LoadOptions::tables_device)
    uint64_t read_bytes() const;     // what the chunks read from disk
};

Result<LoadPlan> make_plan(const LoadOptions& options = {});

struct LoadStats {
    double total_s = 0;          // load(): from the first allocation to the last byte converted
    double io_s = 0;             // first read submitted -> last read completed
    double mapped_alloc_s = 0;   // cudaHostAlloc of the mapped regions (before the reads: it blocks CUDA meanwhile);
                                 // Linux: their pinning (Arena::mapped), before the reads or beside them
    double gpu_wait_s = 0;       // time the read loop waited for a conversion kernel because no buffer was free
    double tail_s = 0;           // after the last read: last kernels + copies of the host constants
    uint64_t read_bytes = 0;
    uint64_t device_bytes = 0, mapped_bytes = 0;
    uint32_t chunks = 0;
    std::vector<std::pair<const char*, double>> marks;   // seconds since load() began, per step
    std::string read_path;       // Linux: which way the bytes came (ReadQueue::how); empty on Windows, where there is one
    std::string pin_how;         // Linux: how the mapped memory was pinned (Arena::pin_how), and whether beside the reads
    double pin_wait_s = 0;       // Linux, pinning beside the reads: how long the read loop waited for it
    double gbps() const { return total_s > 0 ? read_bytes / total_s / 1e9 : 0; }
    std::string steps() const;   // the marks: " what s;" each
    std::string text() const;
};

// One tensor after load.
struct WeightRef {
    const model::TensorInfo* info = nullptr;
    Where where = Where::skip;
    Layout layout = Layout::as_stored;
    void* ptr = nullptr;    // the address kernels use (device block, or mapped memory's device pointer)
    void* host = nullptr;   // CPU address: mapped tensors, and the small constants copied back (I64, F32 outside experts)
};

// The routed experts of one layer. Expert e's codes are at codes + e * code_stride: the fused gate_up matrix
// (2 I rows x H cols: gate rows 0..I-1, up rows I..2I-1) in fragment order, then down (H rows x I cols) at
// + down_codes. Scales likewise (K3 scale order). scale2 / input_scale: f32 [experts][3] (gate, up, down).
struct ExpertLayer {
    const uint8_t* codes = nullptr;
    const uint8_t* scales = nullptr;
    const float* scale2 = nullptr;
    const float* input_scale = nullptr;
    std::span<const float> scale2_host, input_scale_host;
    uint64_t code_stride = 0, scale_stride = 0, down_codes = 0, down_scales = 0;
    int rows_gate_up = 0, hidden = 0, intermediate = 0;
};

class Weights {
public:
    const WeightRef* find(std::string_view name) const;           // main checkpoint names
    const WeightRef* find_drafter(std::string_view name) const;   // drafter names
    ExpertLayer experts(int layer) const;
    // A 2-D main tensor as a matrix: BF16 as shipped, or for an expert's {gate,up,down}_proj.weight its
    // fragment-ordered codes with scales and weight_scale_2. Rows 0 if the name is not a matrix.
    model::MatrixDesc matrix(std::string_view name) const;

    const LoadPlan& plan() const noexcept { return plan_; }
    std::span<const Region> regions() const noexcept { return plan_.regions; }
    const LoadStats& stats() const noexcept { return stats_; }

private:
    friend Result<std::unique_ptr<Weights>> load(LoadPlan&& plan, gpu::Arena& arena, cudaStream_t stream);
    LoadPlan plan_;
    LoadStats stats_;
    std::vector<WeightRef> main_, drafter_;
    std::vector<std::vector<uint8_t>> constants_;   // host copies of the small constants
    std::vector<float> scale2_host_, input_scale_host_;
};

// Allocates the plan's device regions from `arena` (call it right after Arena::create, before anything else),
// the mapped regions and the read ring, reads every chunk and converts it on `stream`. Returns when all is done.
Result<std::unique_ptr<Weights>> load(LoadPlan&& plan, gpu::Arena& arena, cudaStream_t stream);

}  // namespace fp4::load
