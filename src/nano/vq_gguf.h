// vq_gguf.h - the expert parts of Flash's hVQ release (Baekpica/NemoChonk-Flash-422B-A24B-Preview-VQ-GGUF, its
// FORMAT.md; docs/flash/README.md): a GGUF v3 reader for the headers (metadata, tensor table) and the layout of one MoE
// layer's routed experts. Host code, standard library only; the bytes themselves are read by the loader.
//
// A part `layer-NN-experts.gguf` (NN = the checkpoint's layers.NN; mtp-00-experts.gguf for the MTP head) holds the
// E4M3 codebook [8192][8] (`layers.N.vq_codebook`), in format version 2 the residual codebook [256][8]
// (`layers.N.vq_codebook_residual`), and per expert E: `layers.N.experts.E.w1.weight` [7168][1536] and `.w2.weight`
// [1536][7168] as GVQ1 matrices, in version 2 also `….w1.weight_residual`, `….w2.weight_residual` (GVR1). A GVQ1
// matrix is kept as stored, its 128-byte header included: the kernels read gain = +128, low12 = +align128(128 + 2R),
// high1 = low12 + R C 3/16; a GVR1 matrix's indices start at +128.
//
//   W[r][8j + d] = gain[r] * (C1[i1[r][j]][d] (+ C2[i2[r][j]][d]))     i1: 13 bits (low12 | high1 << 12), i2: 8 bits
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "src/gpu/result.h"

namespace fp4::nano::vq {

inline constexpr uint32_t kTypeGvq1 = 0x47565138u;    // GVQ1 matrix
inline constexpr uint32_t kTypeGvr8 = 0x47565238u;    // GVR8 residual index matrix
inline constexpr uint32_t kTypeBook = 0x47564342u;    // [K][8] E4M3FN codebook
inline constexpr int kVec = 8;                        // weights per codeword
inline constexpr int kBookRows = 8192;                // 13-bit indices
inline constexpr int kResBookRows = 256;              // 8-bit residual indices
inline constexpr uint64_t kBookBytes = uint64_t{kBookRows} * kVec;       // 65,536
inline constexpr uint64_t kResBookBytes = uint64_t{kResBookRows} * kVec; // 2,048

struct Tensor {
    std::string name;
    uint32_t type = 0;
    std::vector<uint64_t> dims;   // GGUF order (reversed PyTorch shape)
    uint64_t offset = 0;          // absolute file offset of the first byte
    uint64_t bytes = 0;           // up to the next tensor (or the file's end): payload and its alignment padding
};

struct File {
    std::filesystem::path path;
    uint64_t size = 0;
    uint32_t alignment = 32;
    uint64_t data = 0;            // start of the data section
    std::unordered_map<std::string, std::string> strings;   // string metadata
    std::unordered_map<std::string, uint64_t> ints;         // unsigned / signed integer metadata (as u64)
    std::vector<Tensor> tensors;  // in file order
    std::unordered_map<std::string, size_t> by_name;
    const Tensor* find(std::string_view name) const;
};

// Reads the header, the metadata and the tensor table (no tensor bytes).
Result<File> read(const std::filesystem::path& path);

// One GVQ1 / GVR1 matrix's payload size from its 128-byte header (the `total bytes` field), checked against the table.
struct MatHeader {
    uint32_t rows = 0, cols = 0, k = 0, index_bits = 0, book_id = 0;
    uint64_t gain = 0, low12 = 0, high1 = 0, total = 0;   // offsets inside the payload (GVR1: low12 = its indices)
    bool residual = false;
};
Result<MatHeader> parse_mat(const uint8_t* header128, std::string_view name);

// An expert part's layout: which layer, whether it carries residuals, the tensors of each expert.
struct Layer {
    int layer = 0;                // the checkpoint's layer number (metadata)
    bool mtp = false;             // the MTP head's part (tensors mtp_layers.0.*)
    int version = 0;              // 1: R13, 2: R13+8
    const Tensor* book = nullptr;
    const Tensor* rbook = nullptr;            // version 2
    std::vector<const Tensor*> w1, w2;        // [512]
    std::vector<const Tensor*> w1r, w2r;      // [512], version 2
};
// Checks the part's metadata (nemochonk_vq namespace, variant, layer, index bits) and every expert tensor's name,
// type and shape for `latent` x `hidden`; `experts` experts.
Result<Layer> layout(const File& f, int experts, int latent, int hidden);

}  // namespace fp4::nano::vq
