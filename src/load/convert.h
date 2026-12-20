// convert.h - the load-time conversion kernel: takes one read block (in pinned mapped memory) and writes every
// piece of a tensor it holds to its place, as stored or permuted into fragment order (fragment.h). Plain types only:
// included by C++23 host code and by the CUDA file.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace fp4::load {

enum PieceLayout : uint32_t {
    kAsStored = 0,    // dst[b] = tensor byte b
    kFp4Codes = 1,    // codes [R][K/2] -> fragment order
    kFp4Scales = 2,   // scales [R][K/16] -> K3 scale order
};

// One piece: the part of one tensor that lies in one read block. 32 bytes; the table lives in mapped memory.
struct GpuPiece {
    uint64_t dst;     // device address of the tensor's destination (its byte 0, whatever the layout)
    uint64_t tofs;    // tensor-relative byte of the piece's first byte (a multiple of 4)
    uint32_t src;     // offset of that byte in the block
    uint32_t bytes;   // a multiple of 4
    uint32_t layout;  // PieceLayout
    uint32_t cols;    // K (columns of the matrix) for the FP4 layouts
};
static_assert(sizeof(GpuPiece) == 32);

// Converts all `count` pieces of the block at `block` (device-visible). Asynchronous on `stream`.
cudaError_t enqueue_convert(const GpuPiece* pieces, uint32_t count, const uint8_t* block, cudaStream_t stream);

}  // namespace fp4::load
