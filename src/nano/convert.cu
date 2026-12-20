// convert.cu - the load-time copy kernel for Nano's checkpoint. Mistral's consolidated shards place most tensors at
// offsets of 2 mod 4 (43,540 of 60,861), so src/load's 4-byte-word kernel cannot read them; this one moves 16-bit
// units: as stored, or MXFP4 codes into kern/prod's fragment order (src/load/fragment.h, the 4-byte code word that
// holds the unit, plus its byte offset inside it). Same piece table as src/load (GpuPiece), one launch per read block.
// Also trunk4's quantizer: one thread per block of 16 values (load time only: simple, a few ms per matrix).
#include "src/load/fragment.h"
#include "src/nano/convert.h"

namespace fp4::nano {

namespace {

constexpr int kThreads = 256;
constexpr int kBlocks = 96;

__global__ void __launch_bounds__(kThreads) convert_kernel(const load::GpuPiece* __restrict__ pieces, uint32_t count,
                                                            const uint8_t* __restrict__ block) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x, nthreads = gridDim.x * blockDim.x;
    for (uint32_t p = 0; p < count; ++p) {
        const load::GpuPiece pc = pieces[p];
        uint8_t* dst = reinterpret_cast<uint8_t*>(pc.dst);
        const uint16_t* src = reinterpret_cast<const uint16_t*>(block + pc.src);
        const uint32_t units = pc.bytes / 2;
        if (pc.layout == load::kAsStored) {
            uint16_t* d = reinterpret_cast<uint16_t*>(dst + pc.tofs);
            for (uint32_t u = tid; u < units; u += nthreads) d[u] = src[u];
        } else {   // kFp4Codes
            const uint32_t K = pc.cols, row_bytes = K / 2;
            for (uint32_t u = tid; u < units; u += nthreads) {
                const uint64_t b = pc.tofs + 2ull * u;
                const uint32_t row = static_cast<uint32_t>(b / row_bytes), cb = static_cast<uint32_t>(b % row_bytes);
                *reinterpret_cast<uint16_t*>(dst + load::frag_code_word(row, cb & ~3u, K) + (cb & 2u)) = src[u];
            }
        }
    }
}

__global__ void __launch_bounds__(kThreads) amax_kernel(const uint16_t* __restrict__ w, uint64_t n8, unsigned* amax) {
    unsigned m = 0;
    for (uint64_t i = blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x; i < n8; i += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
        const uint4 u = reinterpret_cast<const uint4*>(w)[i];
        const unsigned v[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) m = max(m, max(v[j] & 0x7FFFu, (v[j] >> 16) & 0x7FFFu));
    }
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) atomicMax(amax, m);
}

// Thread = block `blk` of 16 values of row r: its scale byte and its two code words (stored bytes 8 blk .. 8 blk + 7),
// each to its place in the fragment order (src/load/fragment.h, as the loader places the routed experts' codes).
__global__ void __launch_bounds__(kThreads) quantize_kernel(const uint16_t* __restrict__ w, int M, int K, const unsigned* amax_bits,
                                                             uint8_t* __restrict__ codes, uint8_t* __restrict__ scales, float* scale2_out,
                                                             bool search) {
    const uint32_t nb = static_cast<uint32_t>(K) / 16;
    const uint64_t id = blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x;
    if (id >= static_cast<uint64_t>(M) * nb) return;
    const uint32_t r = static_cast<uint32_t>(id / nb), blk = static_cast<uint32_t>(id % nb);
    const float scale2 = nvfp4_scale2(__uint_as_float(*amax_bits << 16));
    if (id == 0) *scale2_out = scale2;
    const uint4* p = reinterpret_cast<const uint4*>(w + static_cast<uint64_t>(r) * K + 16ull * blk);
    const uint4 a = p[0], b = p[1];
    const unsigned u[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float x[16];
#pragma unroll
    for (int j = 0; j < 8; ++j) x[2 * j] = __uint_as_float(u[j] << 16), x[2 * j + 1] = __uint_as_float(u[j] & 0xFFFF0000u);
    uint32_t c[2];
    scales[load::frag_scale_byte(r, blk, static_cast<uint32_t>(K))] = nvfp4_block(x, scale2, search, c);
    *reinterpret_cast<uint32_t*>(codes + load::frag_code_word(r, 8 * blk, static_cast<uint32_t>(K))) = c[0];
    *reinterpret_cast<uint32_t*>(codes + load::frag_code_word(r, 8 * blk + 4, static_cast<uint32_t>(K))) = c[1];
}

}  // namespace

cudaError_t enqueue_convert16(const load::GpuPiece* pieces, uint32_t count, const uint8_t* block, cudaStream_t stream) {
    convert_kernel<<<kBlocks, kThreads, 0, stream>>>(pieces, count, block);
    return cudaGetLastError();
}

cudaError_t nvfp4_amax(const uint16_t* w, uint64_t n, unsigned* amax_bits, cudaStream_t stream) {
    if (!w || !amax_bits || n % 8) return cudaErrorInvalidValue;
    amax_kernel<<<48 * 8, kThreads, 0, stream>>>(w, n / 8, amax_bits);
    return cudaGetLastError();
}

cudaError_t nvfp4_quantize(const uint16_t* w, int M, int K, const unsigned* amax_bits, uint8_t* codes, uint8_t* scales, float* scale2,
                           bool search, cudaStream_t stream) {
    if (!w || !amax_bits || !codes || !scales || !scale2 || M < 16 || M % 16 || K < 256 || K % 256) return cudaErrorInvalidValue;
    const uint64_t n = static_cast<uint64_t>(M) * (K / 16);
    quantize_kernel<<<static_cast<unsigned>((n + kThreads - 1) / kThreads), kThreads, 0, stream>>>(w, M, K, amax_bits, codes, scales, scale2,
                                                                                                    search);
    return cudaGetLastError();
}

}  // namespace fp4::nano
