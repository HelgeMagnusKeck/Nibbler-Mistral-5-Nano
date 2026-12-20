// hess.cu - the accumulation kernel of nano_hess (hess.h), after the Qwen engine's hess_accum (src/engine/kernels.cu):
// one CTA (8 warps) per 128 x 128 tile (ti <= tj) of H, 32 rows of X per step through shared memory, warp w owns the
// 64 x 32 piece (w / 4, w % 4) as 4 x 2 wmma bf16 accumulators (f32). Calibration only: simple, not tuned.
#include <cuda_bf16.h>
#include <mma.h>

#include <cstring>

#include "tests/nano/hess.h"

namespace fp4::nano::test {

namespace {

constexpr int kHt = 128, kHr = 32, kHld = kHt + 8;

__global__ void __launch_bounds__(256) hess_kernel(const __nv_bfloat16* __restrict__ x, int ld, int K, int n, float* __restrict__ H) {
    using namespace nvcuda;
    const int T = K / kHt;
    int b = blockIdx.x, ti = 0;
    while (b >= T - ti) b -= T - ti, ++ti;
    const int tj = ti + b, i0 = ti * kHt, j0 = tj * kHt;
    __shared__ __align__(32) __nv_bfloat16 As[kHr][kHld], Bs[kHr][kHld];
    const int warp = threadIdx.x >> 5, wi = warp >> 2, wj = warp & 3;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4][2];
    for (int a = 0; a < 4; ++a)
        for (int c = 0; c < 2; ++c) wmma::fill_fragment(acc[a][c], 0.f);
    for (int r0 = 0; r0 < n; r0 += kHr) {
        // 32 rows x 128 columns = 512 uint4 per tile; rows past n as zeros
        for (int q = threadIdx.x; q < kHr * kHt / 8; q += 256) {
            const int r = q / (kHt / 8), c = (q % (kHt / 8)) * 8;
            uint4 va = make_uint4(0, 0, 0, 0), vb = va;
            if (r0 + r < n) {
                const __nv_bfloat16* row = x + static_cast<size_t>(r0 + r) * ld;
                va = *reinterpret_cast<const uint4*>(row + i0 + c);
                vb = *reinterpret_cast<const uint4*>(row + j0 + c);
            }
            *reinterpret_cast<uint4*>(&As[r][c]) = va;
            *reinterpret_cast<uint4*>(&Bs[r][c]) = vb;
        }
        __syncthreads();
        for (int kk = 0; kk < kHr; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::col_major> fa[4];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> fb[2];
            for (int a = 0; a < 4; ++a) wmma::load_matrix_sync(fa[a], &As[kk][wi * 64 + a * 16], kHld);
            for (int c = 0; c < 2; ++c) wmma::load_matrix_sync(fb[c], &Bs[kk][wj * 32 + c * 16], kHld);
            for (int a = 0; a < 4; ++a)
                for (int c = 0; c < 2; ++c) wmma::mma_sync(acc[a][c], fa[a], fb[c], acc[a][c]);
        }
        __syncthreads();
    }
    float* tile = H + static_cast<size_t>(blockIdx.x) * kHt * kHt;
    for (int a = 0; a < 4; ++a)
        for (int c = 0; c < 2; ++c) {
            float* h = tile + static_cast<size_t>(wi * 64 + a * 16) * kHt + wj * 32 + c * 16;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> old;
            wmma::load_matrix_sync(old, h, kHt, wmma::mem_row_major);
            for (int e = 0; e < old.num_elements; ++e) old.x[e] += acc[a][c].x[e];
            wmma::store_matrix_sync(h, old, kHt, wmma::mem_row_major);
        }
}

}  // namespace

size_t hess_packed_floats(int K) {
    const size_t T = static_cast<size_t>(K / kHt);
    return T * (T + 1) / 2 * kHt * kHt;
}

cudaError_t hess_accum(const uint16_t* x, int ld, int K, int n, float* H, cudaStream_t s) {
    if (K % kHt || ld % 8 || n < 1) return cudaErrorInvalidValue;
    const int T = K / kHt;
    hess_kernel<<<T * (T + 1) / 2, 256, 0, s>>>(reinterpret_cast<const __nv_bfloat16*>(x), ld, K, n, H);
    return cudaGetLastError();
}

void hess_unpack(const float* packed, int K, float* full) {
    const int T = K / kHt;
    std::memset(full, 0, static_cast<size_t>(K) * K * 4);
    size_t b = 0;
    for (int ti = 0; ti < T; ++ti)
        for (int tj = ti; tj < T; ++tj, ++b)
            for (int r = 0; r < kHt; ++r)
                std::memcpy(full + static_cast<size_t>(ti * kHt + r) * K + static_cast<size_t>(tj) * kHt, packed + (b * kHt + r) * kHt, kHt * 4);
}

}  // namespace fp4::nano::test
