// gpu_tower.h - src/vision's tower behind the server's TowerBackend (vision.h): loaded before the engine, so the
// automatic KV pool is sized from what is left (design 5 step 7); its own normal-priority stream next to the
// engine's high-priority one; the embedding cache's arena in device memory; the tower's float32 rows turned into
// the BF16 rows the engine reads. Linked into nibbler.exe only (CUDA), never into the CPU tests.
#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "src/gpu/result.h"
#include "src/server/vision.h"

namespace fp4::server {

struct GpuTowerOptions {
    std::string model_dir;              // the checkpoint: its vision_encoder.* and adapter tensors
    int64_t max_patch_rows = 12100;     // the encoder's workspace: patch rows of one call (the largest picture)
    int64_t cache_rows = 43690;         // the embedding cache: rows of kVisionWidth BF16 (main.cpp sets it from the MiB)
};

// Loads the tower and allocates the cache, on a GPU started before (main calls gpu::start first, so a driver or
// device fault is reported as the machine's, not the tower's). Errors are sentences for the start-up message.
Result<std::unique_ptr<TowerBackend>> open_gpu_tower(const GpuTowerOptions& options);

}  // namespace fp4::server
