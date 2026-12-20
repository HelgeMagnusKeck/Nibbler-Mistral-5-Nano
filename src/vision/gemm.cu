// gemm.cu - the vision tower's matrix products on BF16 tensor cores (mma.sync m16n8k16, FP32 sums): y[n][m] =
// x[n][k] . w[m][k]^T + bias[m], with the step after the product fused into the store (BF16, BF16 through the tanh
// GELU, float32, or float32 added to y). Our own code in place of cuBLASLt, whose 344 MB DLL the release no longer ships.
#include "src/vision/kernels.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace fp4::vision::kern {

namespace {

constexpr int kBK = 32;   // K per pipeline stage: shared rows of 64 bytes, 4 chunks of 16 bytes

// Shared tiles are [rows][32] BF16; chunk c of row r sits at chunk c ^ ((r >> 1) & 3) of its row. One ldmatrix phase
// reads chunk c of 8 consecutive rows: two rows per 128 bytes and four XOR patterns make that 8 distinct 16-byte
// bank groups, no conflicts.
__device__ __forceinline__ uint32_t swz(int r, int c) {
    return static_cast<uint32_t>(r * 64 + ((c ^ ((r >> 1) & 3)) << 4));
}

// 16 bytes global -> shared without waiting; `valid` false writes zeros and reads nothing (rows past n or m, K past k).
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

// Four 8 x 8 BF16 matrices from shared memory; lanes 8q .. 8q+7 give the row addresses of matrix q, lane (g, t)
// receives row g, columns 2t and 2t+1 of each.
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

// D(16x8) += A(16x16) B(16x8): a = rows g, g+8 at K 2t.. and 8+2t..; b = column g at K 2t.. (b0) and 8+2t.. (b1).
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    uint32_t d;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
    return d;
}

// gelu_pytorch_tanh: 0.5 x (1 + tanh(u)) = x / (1 + exp(-2u)), u = sqrt(2/pi) (x + 0.044715 x^3). __expf is a few
// float32 steps off, far below the BF16 step of the result (vision_kernels checks the form against float64).
__device__ __forceinline__ float gelu_tanh(float x) {
    const float u = 0.7978845608028654f * (x + 0.044715f * (x * x * x));
    return x / (1.f + __expf(-2.f * u));
}

// One CTA computes a BM x BN tile of y (BM rows of x, BN rows of w) with (BM/WM) x (BN/WN) warps of WM x WN; K runs
// through a STAGES-deep cp.async ring of BK-wide slices.
template <int BM, int BN, int WM, int WN, int STAGES, GemmOut OUT>
__global__ void __launch_bounds__((BM / WM) * (BN / WN) * 32, 2)
    gemm_kernel(const bf16_t* __restrict__ x, const bf16_t* __restrict__ w, const void* __restrict__ bias, void* y,
                int n, int k, int m) {
    constexpr int kWarpsN = BN / WN, kThreads = (BM / WM) * kWarpsN * 32;
    constexpr int MI = WM / 16, NI = WN / 8;
    constexpr int kABytes = BM * kBK * 2, kStage = (BM + BN) * kBK * 2;
    static_assert(NI % 2 == 0 && (BM * 4) % kThreads == 0 && (BN * 4) % kThreads == 0);
    extern __shared__ __align__(128) unsigned char smem[];
    const uint32_t base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / kWarpsN, wn = warp % kWarpsN;
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    const int kt_count = (k + kBK - 1) / kBK;

    auto load = [&](int slot, int kt) {
        const uint32_t sa = base + slot * kStage, sb = sa + kABytes;
        const int k0 = kt * kBK;
#pragma unroll
        for (int i = tid; i < BM * 4; i += kThreads) {
            const int r = i >> 2, c = i & 3, gr = row0 + r, gk = k0 + c * 8;
            const bool ok = gr < n && gk < k;
            cp16(sa + swz(r, c), ok ? x + static_cast<size_t>(gr) * k + gk : x, ok);
        }
#pragma unroll
        for (int i = tid; i < BN * 4; i += kThreads) {
            const int r = i >> 2, c = i & 3, gr = col0 + r, gk = k0 + c * 8;
            const bool ok = gr < m && gk < k;
            cp16(sb + swz(r, c), ok ? w + static_cast<size_t>(gr) * k + gk : w, ok);
        }
    };

    float acc[MI][NI][4];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NI; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < kt_count) load(s, s);
        cp_commit();
    }
    for (int kt = 0; kt < kt_count; ++kt) {
        cp_wait<STAGES - 2>();
        __syncthreads();   // slice kt is in; every warp is done with the slot the next load overwrites
        const int next = kt + STAGES - 1;
        if (next < kt_count) load(next % STAGES, next);
        cp_commit();
        const uint32_t sa = base + (kt % STAGES) * kStage, sb = sa + kABytes;
#pragma unroll
        for (int kk = 0; kk < kBK / 16; ++kk) {
            uint32_t af[MI][4], bq[NI / 2][4];
#pragma unroll
            for (int i = 0; i < MI; ++i)   // matrices: rows 0-7 / 8-15 at K 0-7, then the same at K 8-15
                ldsm4(af[i], sa + swz(wm * WM + i * 16 + (lane & 15), kk * 2 + (lane >> 4)));
#pragma unroll
            for (int j = 0; j < NI / 2; ++j)   // matrices: w rows 0-7 at K 0-7 / 8-15, rows 8-15 at K 0-7 / 8-15
                ldsm4(bq[j], sb + swz(wn * WN + j * 16 + (lane & 7) + ((lane >> 4) << 3), kk * 2 + ((lane >> 3) & 1)));
#pragma unroll
            for (int i = 0; i < MI; ++i)
#pragma unroll
                for (int j = 0; j < NI; ++j) mma(acc[i][j], af[i], bq[j >> 1][(j & 1) * 2], bq[j >> 1][(j & 1) * 2 + 1]);
        }
    }
    cp_wait<0>();

    // Lane (g, t) holds columns 2t, 2t+1 of rows g and g+8 of every 16 x 8 piece; m % 8 == 0, so a piece is either
    // inside y or wholly past its last column.
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int j = 0; j < NI; ++j) {
        const int col = col0 + wn * WN + j * 8 + 2 * t;
        if (col >= m) continue;
        float b0, b1;
        if constexpr (OUT == GemmOut::f32 || OUT == GemmOut::f32_add) {
            const float2 b = *reinterpret_cast<const float2*>(static_cast<const float*>(bias) + col);
            b0 = b.x, b1 = b.y;
        } else {
            const uint32_t b = *reinterpret_cast<const uint32_t*>(static_cast<const bf16_t*>(bias) + col);
            b0 = __uint_as_float(b << 16), b1 = __uint_as_float(b & 0xffff0000u);
        }
#pragma unroll
        for (int i = 0; i < MI; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = row0 + wm * WM + i * 16 + g + h * 8;
                if (row >= n) continue;
                float v0 = acc[i][j][2 * h] + b0, v1 = acc[i][j][2 * h + 1] + b1;
                const size_t at = static_cast<size_t>(row) * m + col;
                if constexpr (OUT == GemmOut::f32) {
                    *reinterpret_cast<float2*>(static_cast<float*>(y) + at) = make_float2(v0, v1);
                } else if constexpr (OUT == GemmOut::f32_add) {
                    float2* p = reinterpret_cast<float2*>(static_cast<float*>(y) + at);
                    const float2 o = *p;
                    *p = make_float2(o.x + v0, o.y + v1);
                } else {
                    if constexpr (OUT == GemmOut::bf16_gelu) v0 = gelu_tanh(v0), v1 = gelu_tanh(v1);
                    *reinterpret_cast<uint32_t*>(static_cast<bf16_t*>(y) + at) = pack_bf16(v0, v1);
                }
            }
    }
}

template <int BM, int BN, int WM, int WN, int STAGES, GemmOut OUT>
cudaError_t launch(const bf16_t* x, int n, int k, const bf16_t* w, int m, const void* bias, void* y, cudaStream_t s) {
    constexpr int kThreads = (BM / WM) * (BN / WN) * 32, kSmem = STAGES * (BM + BN) * kBK * 2;
    auto* fn = gemm_kernel<BM, BN, WM, WN, STAGES, OUT>;
    static const cudaError_t set = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
    if (set != cudaSuccess) return set;
    const dim3 grid((m + BN - 1) / BN, (n + BM - 1) / BM);
    fn<<<grid, kThreads, kSmem, s>>>(x, w, bias, y, n, k, m);
    return cudaGetLastError();
}

template <GemmOut OUT>
cudaError_t pick(const bf16_t* x, int n, int k, const bf16_t* w, int m, const void* bias, void* y, cudaStream_t s) {
    return launch<128, 128, 64, 32, 3, OUT>(x, n, k, w, m, bias, y, s);
}

}  // namespace

cudaError_t gemm(const bf16_t* x, int n, int k, const bf16_t* w, int m, const void* bias, void* y, GemmOut out,
                 cudaStream_t s) {
    if (n < 1 || k < 8 || m < 8 || k % 8 || m % 8 || reinterpret_cast<uintptr_t>(x) % 16 ||
        reinterpret_cast<uintptr_t>(w) % 16)
        return cudaErrorInvalidValue;
    switch (out) {
        case GemmOut::bf16: return pick<GemmOut::bf16>(x, n, k, w, m, bias, y, s);
        case GemmOut::bf16_gelu: return pick<GemmOut::bf16_gelu>(x, n, k, w, m, bias, y, s);
        case GemmOut::f32: return pick<GemmOut::f32>(x, n, k, w, m, bias, y, s);
        case GemmOut::f32_add: return pick<GemmOut::f32_add>(x, n, k, w, m, bias, y, s);
    }
    return cudaErrorInvalidValue;
}

}  // namespace fp4::vision::kern
