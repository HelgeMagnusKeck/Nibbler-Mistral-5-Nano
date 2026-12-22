// Mistral 5 Nano's Pixtral-style vision tower.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <memory>

#include "src/gpu/result.h"

namespace fp4::vision::mistral {

struct MemoryUse {
    uint64_t weights = 0;
    uint64_t host_weights = 0;
    uint64_t workspace = 0;
};

struct TowerOptions {
    std::filesystem::path model_dir;
    int max_patch_rows = 12100;
    bool stream_weights = false;
};

class Tower {
public:
    static Result<std::unique_ptr<Tower>> load(const TowerOptions& options, cudaStream_t stream);
    ~Tower();
    Tower(const Tower&) = delete;
    Tower& operator=(const Tower&) = delete;

    Result<void> encode(const float* patches, int rows, int height, int width, uint16_t* output, cudaStream_t stream);
    MemoryUse memory() const noexcept;
    int max_patch_rows() const noexcept;

private:
    struct Impl;
    explicit Tower(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace fp4::vision::mistral
