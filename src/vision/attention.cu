// attention.cu - full (non-causal) attention of the vision tower inside each segment (one frame of one image),
// in one pass with an online softmax (the flash-attention scheme), so a 16K-row segment needs no score matrix.
// BF16 mma.sync with FP32 sums; head dim 72 = 4 k-steps of 16 + one of 8 for Q K^T, 9 column tiles of 8 for P V.
#include "src/vision/kernels.h"

#include <cuda_bf16.h>

namespace fp4::vision::kern {

namespace {

constexpr int kD = kHeadDim;           // 72: a row is 144 bytes = 9 chunks of 16; rows 144 B apart hit 8 different
                                       // 16-byte bank groups, so ldmatrix on 8 consecutive rows is conflict-free
constexpr int kBc = 64;                // keys per step; a CTA takes kAttnRows = 128 queries, 16 per warp
constexpr int kThreads = 256;
constexpr int kChunks = kBc * kD * 2 / 16;   // 576 16-byte pieces per K or V tile
constexpr int kStride = 3 * kHidden;         // elements per qkv row

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// 16 bytes global -> shared; with valid == false the 16 bytes are zero-filled (keys past the segment end).
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
    const int n = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(n) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
__device__ __forceinline__ void ldsm_x2_t(uint32_t& r0, uint32_t& r1, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void mma16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma8(float (&c)[4], const uint32_t (&a)[2], uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b0));
}

__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
    const __nv_bfloat162 p = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&p);
}

// grid (tiles, heads), 256 threads. Warp w owns queries q0 + 16 w .. q0 + 16 w + 15 of its tile; lane = 4 g + t
// holds rows g and g + 8 of every 16 x 8 accumulator (the mma fragment layout). Q, K and V of a head are 144-byte
// pieces of the qkv rows (row stride kStride), so K and V tiles load as 16-byte pieces like a dense array.
__global__ void __launch_bounds__(kThreads, 2)
    attention_kernel(const bf16_t* __restrict__ qkv, const AttnTile* __restrict__ tiles, bf16_t* __restrict__ out,
                     float scale_log2) {
    __shared__ __align__(128) bf16_t sk[2][kBc * kD];
    __shared__ __align__(128) bf16_t sv[2][kBc * kD];

    const AttnTile tile = tiles[blockIdx.x];
    const int head = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const bf16_t* qh = qkv + static_cast<size_t>(tile.start) * kStride + head * kD;
    const bf16_t* kh = qh + kHidden;
    const bf16_t* vh = qh + 2 * kHidden;
    const int len = tile.len;
    const int steps = (len + kBc - 1) / kBc;

    auto load_kv = [&](int step, int stage) {
        const int key0 = step * kBc;
        for (int c = threadIdx.x; c < 2 * kChunks; c += kThreads) {
            const bool is_v = c >= kChunks;
            const int cc = is_v ? c - kChunks : c;
            const int r = cc / 9, part = cc % 9;
            const bool ok = key0 + r < len;
            const bf16_t* src = (is_v ? vh : kh) + static_cast<size_t>(ok ? key0 + r : 0) * kStride + part * 8;
            bf16_t* dst = (is_v ? sv[stage] : sk[stage]) + r * kD + part * 8;
            cp_async16(smem_u32(dst), src, ok);
        }
        cp_commit();
    };

    load_kv(0, 0);

    // Q fragments straight from global memory (read once per CTA): rows past the segment end are zero.
    const int r0 = tile.q0 + warp * 16 + g, r1 = r0 + 8;
    const uint32_t* q0p = r0 < len ? reinterpret_cast<const uint32_t*>(qh + static_cast<size_t>(r0) * kStride) : nullptr;
    const uint32_t* q1p = r1 < len ? reinterpret_cast<const uint32_t*>(qh + static_cast<size_t>(r1) * kStride) : nullptr;
    uint32_t qa[4][4], qb[2];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        qa[kk][0] = q0p ? q0p[kk * 8 + t] : 0u;
        qa[kk][1] = q1p ? q1p[kk * 8 + t] : 0u;
        qa[kk][2] = q0p ? q0p[kk * 8 + 4 + t] : 0u;
        qa[kk][3] = q1p ? q1p[kk * 8 + 4 + t] : 0u;
    }
    qb[0] = q0p ? q0p[32 + t] : 0u;
    qb[1] = q1p ? q1p[32 + t] : 0u;

    float o[9][4];
#pragma unroll
    for (int d = 0; d < 9; ++d) o[d][0] = o[d][1] = o[d][2] = o[d][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

    for (int step = 0; step < steps; ++step) {
        const int stage = step & 1;
        if (step + 1 < steps) {
            load_kv(step + 1, stage ^ 1);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        // S = Q K^T for 64 keys: 8 column tiles of 8 keys.
        float s[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
        const uint32_t kb = smem_u32(sk[stage]);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                uint32_t b0, b1, b2, b3;
                ldsm_x4(b0, b1, b2, b3, kb + ((n * 8 + (lane & 7)) * kD + half * 32 + (lane >> 3) * 8) * 2);
                mma16(s[n], qa[half * 2], b0, b1);
                mma16(s[n], qa[half * 2 + 1], b2, b3);
            }
        }
#pragma unroll
        for (int nb = 0; nb < 8; nb += 4) {   // dims 64..71 of four key tiles at once
            uint32_t b0, b1, b2, b3;
            ldsm_x4(b0, b1, b2, b3, kb + (((nb + (lane >> 3)) * 8 + (lane & 7)) * kD + 64) * 2);
            mma8(s[nb + 0], qb, b0);
            mma8(s[nb + 1], qb, b1);
            mma8(s[nb + 2], qb, b2);
            mma8(s[nb + 3], qb, b3);
        }
        if ((step + 1) * kBc > len) {   // the last, partial step: keys past the end do not exist
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int key = step * kBc + n * 8 + 2 * t;
                if (key >= len) s[n][0] = s[n][2] = -INFINITY;
                if (key + 1 >= len) s[n][1] = s[n][3] = -INFINITY;
            }
        }

        // Online softmax in the log2 domain; the four lanes of a quad share a row.
        float x0 = -INFINITY, x1 = -INFINITY;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            x0 = fmaxf(x0, fmaxf(s[n][0], s[n][1]));
            x1 = fmaxf(x1, fmaxf(s[n][2], s[n][3]));
        }
        x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1));
        x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2));
        x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1));
        x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
        const float n0 = fmaxf(m0, x0 * scale_log2), n1 = fmaxf(m1, x1 * scale_log2);
        const float a0 = ex2(m0 - n0), a1 = ex2(m1 - n1);
        m0 = n0;
        m1 = n1;
        float sum0 = 0.f, sum1 = 0.f;
        uint32_t pa[4][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const float p0 = ex2(fmaf(s[n][0], scale_log2, -n0));
            const float p1 = ex2(fmaf(s[n][1], scale_log2, -n0));
            const float p2 = ex2(fmaf(s[n][2], scale_log2, -n1));
            const float p3 = ex2(fmaf(s[n][3], scale_log2, -n1));
            sum0 += p0 + p1;
            sum1 += p2 + p3;
            pa[n >> 1][(n & 1) * 2 + 0] = pack2(p0, p1);
            pa[n >> 1][(n & 1) * 2 + 1] = pack2(p2, p3);
        }
        l0 = l0 * a0 + sum0;
        l1 = l1 * a1 + sum1;
#pragma unroll
        for (int d = 0; d < 9; ++d) {
            o[d][0] *= a0;
            o[d][1] *= a0;
            o[d][2] *= a1;
            o[d][3] *= a1;
        }

        // O += P V: 4 k-steps of 16 keys, 9 column tiles of 8 dims (V read transposed by ldmatrix).
        const uint32_t vb = smem_u32(sv[stage]);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int key = kk * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
#pragma unroll
            for (int dp = 0; dp < 4; ++dp) {
                uint32_t b0, b1, b2, b3;
                ldsm_x4_t(b0, b1, b2, b3, vb + (key * kD + (2 * dp + (lane >> 4)) * 8) * 2);
                mma16(o[2 * dp], pa[kk], b0, b1);
                mma16(o[2 * dp + 1], pa[kk], b2, b3);
            }
            uint32_t b0, b1;
            ldsm_x2_t(b0, b1, vb + (key * kD + 64) * 2);
            mma16(o[8], pa[kk], b0, b1);
        }
        __syncthreads();
    }

    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float i0 = 1.f / l0, i1 = 1.f / l1;
    if (r0 < len) {
        uint32_t* dst = reinterpret_cast<uint32_t*>(out + static_cast<size_t>(tile.start + r0) * kHidden + head * kD);
#pragma unroll
        for (int d = 0; d < 9; ++d) dst[d * 4 + t] = pack2(o[d][0] * i0, o[d][1] * i0);
    }
    if (r1 < len) {
        uint32_t* dst = reinterpret_cast<uint32_t*>(out + static_cast<size_t>(tile.start + r1) * kHidden + head * kD);
#pragma unroll
        for (int d = 0; d < 9; ++d) dst[d * 4 + t] = pack2(o[d][2] * i1, o[d][3] * i1);
    }
}

}  // namespace

cudaError_t attention(const bf16_t* qkv, const AttnTile* tiles, int n_tiles, bf16_t* out, cudaStream_t s) {
    if (n_tiles <= 0) return cudaSuccess;
    // softmax(x / sqrt(72)) as 2^(x * log2(e) / sqrt(72) - max)
    const float scale_log2 = static_cast<float>(1.4426950408889634 / 8.48528137423857);
    attention_kernel<<<dim3(n_tiles, kHeads), kThreads, 0, s>>>(qkv, tiles, out, scale_log2);
    return cudaGetLastError();
}

}  // namespace fp4::vision::kern
