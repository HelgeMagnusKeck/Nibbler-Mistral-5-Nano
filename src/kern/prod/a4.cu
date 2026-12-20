// a4.cu - dense products on A4 rows (prod.h prod_a4_quantize, prod_a4_rows): one quantization pass per input
// (a CTA per row: the row's amax, then a4.cuh's two terms), then tile_core.cuh's kFP4x2 tiles over the NVFP4 matrix as
// stored, the row units and weight_scale_2 in the store.
#include "src/kern/prod/a4.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>

#include "src/kern/prod/prod.h"
#include "src/kern/prod/prod_core.cuh"
#include "src/kern/prod/tile_core.cuh"

namespace fp4::kern {
namespace {

using prodcore::kFP4x2;
using prodcore::TileRef;
constexpr int kSMs = 48;

// ---------------------------------------------------------------------------------------------- quantization

constexpr int kQThreads = 256;

// One CTA per row; thread t loads the chunks j 256 + t (8 values, one 16-byte load each) of a row of J 256 chunks at
// most.
template <int J, bool F16>
__global__ void __launch_bounds__(kQThreads) quantize_kernel(const uint16_t* __restrict__ x, int ldx, int K, uint8_t* __restrict__ q,
                                                             int ldq, float* __restrict__ u, int ncap, const int* n_live) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const int n = n_live ? min(ncap, *n_live) : ncap;
    const int r = static_cast<int>(blockIdx.x);
    if (r >= n) return;
    const uint16_t* xr = x + static_cast<size_t>(r) * ldx;
    const int t = static_cast<int>(threadIdx.x), nch = K >> 3;
    float v[J][8];
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int c = j * kQThreads + t;
        uint4 w = make_uint4(0, 0, 0, 0);
        if (c < nch) w = *reinterpret_cast<const uint4*>(xr + 8 * c);
        const uint32_t p[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if constexpr (F16) {
                const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&p[i]));
                v[j][2 * i] = f.x, v[j][2 * i + 1] = f.y;
            } else {
                v[j][2 * i] = __uint_as_float(p[i] << 16), v[j][2 * i + 1] = __uint_as_float(p[i] & 0xffff0000u);
            }
        }
    }
    a4::quantize_row<J, kQThreads>(v, K, q + static_cast<size_t>(r) * ldq, u + r);
}

template <bool F16>
cudaError_t quantize_j(const uint16_t* x, int ldx, int K, uint8_t* q, int ldq, float* u, int ncap, const int* n_live,
                       cudaStream_t s, bool pdl) {
    const int j = (K / 8 + kQThreads - 1) / kQThreads;
    switch (j) {
    case 1: return prodcore::launch(quantize_kernel<1, F16>, ncap, kQThreads, 0, s, pdl, x, ldx, K, q, ldq, u, ncap, n_live);
    case 2: return prodcore::launch(quantize_kernel<2, F16>, ncap, kQThreads, 0, s, pdl, x, ldx, K, q, ldq, u, ncap, n_live);
    case 3: return prodcore::launch(quantize_kernel<3, F16>, ncap, kQThreads, 0, s, pdl, x, ldx, K, q, ldq, u, ncap, n_live);
    case 4: return prodcore::launch(quantize_kernel<4, F16>, ncap, kQThreads, 0, s, pdl, x, ldx, K, q, ldq, u, ncap, n_live);
    default: return prodcore::launch(quantize_kernel<6, F16>, ncap, kQThreads, 0, s, pdl, x, ldx, K, q, ldq, u, ncap, n_live);
    }
}

// ---------------------------------------------------------------------------------------------- tiles

// DenseTile (prod.cu) on A4 rows: the job order groups m-tiles so CTAs in flight share their activation rows and a
// weight panel of about 6 MB in L2; the store multiplies the raw sum by scale2, then by the row's unit.
struct DenseA4 {
    const uint8_t* w;
    const uint8_t* s;
    float scale2;
    int M, K;
    const uint8_t* q;
    int ldq;
    const float* u;
    float* y;
    int ldy;
    const int* n_live;
    int n;                  // ncap until jobs()
    int bm16, bn, mt, gm;   // m16 tiles per job, columns per job, m-tiles, m-tiles per raster group
    int ntn = 0;

    __device__ int jobs() {
        if (n_live) n = min(n, *n_live);
        ntn = (n + bn - 1) / bn;
        return mt * ntn;
    }
    __device__ tilecore::Job job(int i) const {
        const int grp = i / (gm * ntn), m0 = grp * gm, gs = min(gm, mt - m0), l = i - grp * gm * ntn;
        return {(m0 + l % gs) * bm16, (l / gs) * bn, 0};
    }
    __device__ bool m16_valid(const tilecore::Job&, int m16) const { return m16 * 16 < M; }
    __device__ TileRef tile(const tilecore::Job&, int m16) const { return prodcore::tile_nvfp4(w, s, K, m16); }
    __device__ const uint16_t* xrow(const tilecore::Job&, int col) const {
        return col < n ? reinterpret_cast<const uint16_t*>(q + static_cast<size_t>(col) * ldq) : nullptr;
    }
    // hoisted epilogue: per column the row's unit (or -1: no row), per value two multiplies
    __device__ float epilogue(const tilecore::Job&) const { return scale2; }
    __device__ float column(float, int col) const { return col < n ? u[col] : -1.f; }
    __device__ void store(float s2, float uc, int m16, int col, int r, float a, float b) const {
        if (!(uc >= 0.f)) return;
        float* yc = y + static_cast<size_t>(col) * ldy;
        const int row = m16 * 16 + r;
        if (row < M) yc[row] = __fmul_rn(__fmul_rn(a, s2), uc);
        if (row + 8 < M) yc[row + 8] = __fmul_rn(__fmul_rn(b, s2), uc);
    }
};

template <int WM, int WN, int MI, int NI, int ST, int U>
cudaError_t tiles(const ProdMatrix& m, const uint8_t* q, int ldq, const float* u, float* y, int ldy, int ncap, const int* n_live,
                  cudaStream_t st, bool pdl) {
    using G = tilecore::Cfg<kFP4x2, 1, WM, WN, MI, NI, ST, 1, 1, U>;
    const int mt = (m.M + G::BM - 1) / G::BM, ntn = (ncap + G::BN - 1) / G::BN;
    const double panel = static_cast<double>(G::BM) * m.K * 0.5625;
    const int gm = std::max(1, std::min(mt, static_cast<int>(6.0e6 / panel)));
    DenseA4 p{static_cast<const uint8_t*>(m.w), static_cast<const uint8_t*>(m.s), m.scale2, m.M, m.K, q, ldq, u, y, ldy, n_live,
              ncap, G::M16, G::BN, mt, gm};
    // as many persistent CTAs as fit at once (one per SM for every shape here: 138-255 registers a thread)
    static int per = 0;
    if (per == 0) {
        int v = 0;
        if (const cudaError_t e = tilecore::resident_per_sm<G, DenseA4>(v); e != cudaSuccess) return e;
        per = std::max(1, v);
    }
    return tilecore::launch<G>(p, m.K, std::min(mt * ntn, kSMs * per), st, pdl);
}

}  // namespace

cudaError_t prod_a4_quantize(bool f16, const uint16_t* x, int ldx, int K, uint8_t* q, int ldq, float* u, int ncap,
                             const int* n_live, cudaStream_t stream, bool pdl) {
    if (!x || !q || !u || ncap < 1 || K < 256 || K % 256 || K > 12288 || ldx < K || ldx % 8 || ldq < a4_row_bytes(K) || ldq % 16)
        return cudaErrorInvalidValue;
    return f16 ? quantize_j<true>(x, ldx, K, q, ldq, u, ncap, n_live, stream, pdl)
               : quantize_j<false>(x, ldx, K, q, ldq, u, ncap, n_live, stream, pdl);
}

cudaError_t prod_a4_rows(const ProdMatrix& m, const uint8_t* q, int ldq, const float* u, float* y, int ldy, int ncap,
                         const int* n_live, cudaStream_t stream, bool pdl, int shape) {
    if (m.fmt != WFmt::nvfp4 || !m.w || !m.s || m.M < 16 || m.M % 16 || m.K < 256 || m.K % 256 || !q || !u || !y || ncap < 1 ||
        ldq < a4_row_bytes(m.K) || ldq % 16 || ldy < m.M)
        return cudaErrorInvalidValue;
    // Default (kern_prod_tests a4speed, Nano's block linears, README "A4 rows"): from 512 rows 256 x 128 fastest or within
    // 4 % (4,096 rows: GDP in 138 TFLOPS against 125 for 128 x 128), but K = 768 (128 x 128, 5 stages: 4 % faster at
    // 4,096); up to 256 rows 128 x 128 (too few 256 x 128 jobs for 48 SMs: the sum over the shapes 8-15 % below 64 x 128
    // and 256 x 128 at 128 and 256 rows).
    if (shape == 0) shape = ncap <= 256 ? 1 : m.K <= 768 ? 2 : 7;
    switch (shape) {
    case 1: return tiles<2, 4, 4, 4, 4, 2>(m, q, ldq, u, y, ldy, ncap, n_live, stream, pdl);
    case 2: return tiles<2, 4, 4, 4, 5, 1>(m, q, ldq, u, y, ldy, ncap, n_live, stream, pdl);
    case 3: return tiles<2, 4, 2, 4, 4, 2>(m, q, ldq, u, y, ldy, ncap, n_live, stream, pdl);
    case 4: return tiles<4, 2, 2, 4, 4, 2>(m, q, ldq, u, y, ldy, ncap, n_live, stream, pdl);
    case 5: return tiles<4, 2, 4, 8, 4, 2>(m, q, ldq, u, y, ldy, ncap, n_live, stream, pdl);
    case 6: return tiles<2, 4, 4, 4, 5, 2>(m, q, ldq, u, y, ldy, ncap, n_live, stream, pdl);
    case 7: return tiles<4, 2, 4, 8, 4, 1>(m, q, ldq, u, y, ldy, ncap, n_live, stream, pdl);
    case 8: return tiles<4, 2, 4, 8, 5, 2>(m, q, ldq, u, y, ldy, ncap, n_live, stream, pdl);
    default: return cudaErrorInvalidValue;
    }
}

}  // namespace fp4::kern
