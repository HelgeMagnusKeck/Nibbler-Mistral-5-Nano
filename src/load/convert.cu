// convert.cu - the load-time conversion kernel. One launch per read block (4 MiB): every CTA walks the block's
// pieces and takes a grid-stride share of each, so a block with one 4 MiB piece and one with 40 small ones both use
// the whole GPU. Reads come from pinned mapped memory, writes go to the device block or to mapped memory.
#include "src/load/convert.h"
#include "src/load/fragment.h"

namespace fp4::load {

namespace {

constexpr int kThreads = 256;
constexpr int kBlocks = 96;   // 2 CTAs per SM: plenty for a copy that is bound by the pinned read

// As stored: the widest access both addresses allow (they are 4-aligned; co-aligned to 16 for most tensors).
template <class V>
__device__ void copy_words(uint8_t* dst, const uint8_t* src, uint32_t bytes, uint32_t tid, uint32_t nthreads) {
    const uint32_t n = bytes / sizeof(V);
    const V* s = reinterpret_cast<const V*>(src);
    V* d = reinterpret_cast<V*>(dst);
    for (uint32_t i = tid; i < n; i += nthreads) d[i] = s[i];
}

__device__ void copy_piece(uint8_t* dst, const uint8_t* src, uint32_t bytes, uint32_t tid, uint32_t nthreads) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(dst), b = reinterpret_cast<uintptr_t>(src);
    if (((a ^ b) & 15) == 0) {
        // head up to 16-byte alignment, body in 16-byte words, tail
        const uint32_t head = static_cast<uint32_t>((16 - (a & 15)) & 15) < bytes ? static_cast<uint32_t>((16 - (a & 15)) & 15) : bytes;
        copy_words<uint32_t>(dst, src, head, tid, nthreads);
        const uint32_t body = (bytes - head) & ~15u;
        copy_words<uint4>(dst + head, src + head, body, tid, nthreads);
        copy_words<uint32_t>(dst + head + body, src + head + body, bytes - head - body, tid, nthreads);
    } else if (((a ^ b) & 7) == 0) {
        const uint32_t head = (a & 7) ? (4u < bytes ? 4u : bytes) : 0u;
        copy_words<uint32_t>(dst, src, head, tid, nthreads);
        const uint32_t body = (bytes - head) & ~7u;
        copy_words<uint2>(dst + head, src + head, body, tid, nthreads);
        copy_words<uint32_t>(dst + head + body, src + head + body, bytes - head - body, tid, nthreads);
    } else {
        copy_words<uint32_t>(dst, src, bytes, tid, nthreads);
    }
}

__global__ void __launch_bounds__(kThreads) convert_kernel(const GpuPiece* __restrict__ pieces, uint32_t count,
                                                            const uint8_t* __restrict__ block) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x, nthreads = gridDim.x * blockDim.x;
    for (uint32_t p = 0; p < count; ++p) {
        const GpuPiece pc = pieces[p];
        uint8_t* dst = reinterpret_cast<uint8_t*>(pc.dst);
        const uint8_t* src = block + pc.src;
        if (pc.layout == kAsStored) {
            copy_piece(dst + pc.tofs, src, pc.bytes, tid, nthreads);
            continue;
        }
        const uint32_t K = pc.cols, words = pc.bytes / 4;
        if (pc.layout == kFp4Codes) {
            const uint32_t row_bytes = K / 2;
            for (uint32_t w = tid; w < words; w += nthreads) {
                const uint32_t v = reinterpret_cast<const uint32_t*>(src)[w];
                const uint64_t b = pc.tofs + 4ull * w;
                const uint32_t row = static_cast<uint32_t>(b / row_bytes), cb = static_cast<uint32_t>(b % row_bytes);
                *reinterpret_cast<uint32_t*>(dst + frag_code_word(row, cb, K)) = v;
            }
        } else {   // kFp4Scales: one word = the 4 block scales of one row and one step
            const uint32_t row_bytes = K / 16;
            for (uint32_t w = tid; w < words; w += nthreads) {
                const uint32_t v = reinterpret_cast<const uint32_t*>(src)[w];
                const uint64_t b = pc.tofs + 4ull * w;
                const uint32_t row = static_cast<uint32_t>(b / row_bytes), blk = static_cast<uint32_t>(b % row_bytes);
                // blocks 0 and 2 of the step go to entry lo = 0, blocks 1 and 3 to lo = 1 (fragment.h)
                *reinterpret_cast<uint16_t*>(dst + frag_scale_byte(row, blk, K)) =
                    static_cast<uint16_t>((v & 0xFF) | ((v >> 8) & 0xFF00));
                *reinterpret_cast<uint16_t*>(dst + frag_scale_byte(row, blk + 1, K)) =
                    static_cast<uint16_t>(((v >> 8) & 0xFF) | ((v >> 16) & 0xFF00));
            }
        }
    }
}

}  // namespace

cudaError_t enqueue_convert(const GpuPiece* pieces, uint32_t count, const uint8_t* block, cudaStream_t stream) {
    convert_kernel<<<kBlocks, kThreads, 0, stream>>>(pieces, count, block);
    return cudaGetLastError();
}

}  // namespace fp4::load
