// kernels.cu - the Nano engine's own kernels (kernels.h). One CTA per row where a row needs a reduction; f32 inside,
// BF16 where the reference rounds (docs/nano/09 section 2). Compiled with --fmad=false: every fusion is an fmaf.
#include "src/kern/prod/a4.cuh"
#include "src/kern/prod/prod.h"
#include "src/nano/act.cuh"
#include "src/nano/dims.h"
#include "src/nano/kernels.h"
#include "src/nano/pdl.cuh"

#include <algorithm>
#include <cstdlib>

namespace fp4::nano::k {

namespace {

using act::bf;
using act::rbf;
using act::to_bf;
using act::to_h;

// Sum over the CTA (blockDim.x a multiple of 32, <= 1024); every thread gets the result.
__device__ float block_sum(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[w] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < nw; ++i) t += red[i];   // fixed order: the same bits in every thread
    return t;
}

// ------------------------------------------------------------------------------------------------ residual

constexpr int kRowThreads = 256;
constexpr int kPer = kDim / kRowThreads;   // 12

__global__ void __launch_bounds__(kRowThreads) embed_kernel(const uint16_t* __restrict__ table, const int32_t* __restrict__ ids,
                                                             uint16_t* __restrict__ R) {
    pdl_begin();
    // The table lies in pinned host memory, where a load is a long round trip: every load of the thread is in flight
    // before the first store (the 2-byte load-store loop before waited for each of its 12 loads in turn: 15-25 us of
    // the step's first kernel, lever 45's trace).
    constexpr int kPieces = kDim / 4, kVecs = (kPieces + kRowThreads - 1) / kRowThreads;   // 8-byte pieces per thread: 3 (Flash 5 or 6)
    const int r = blockIdx.x;
    const uint2* e = reinterpret_cast<const uint2*>(table + static_cast<size_t>(ids[r]) * kDim);
    uint2* o = reinterpret_cast<uint2*>(R + static_cast<size_t>(r) * kStreams * kDim);
    uint2 v[kVecs];
#pragma unroll
    for (int j = 0; j < kVecs; ++j)
        if (kPieces % kRowThreads == 0 || threadIdx.x + j * kRowThreads < kPieces) v[j] = e[threadIdx.x + j * kRowThreads];
#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
        const int c = threadIdx.x + j * kRowThreads;
        if (kPieces % kRowThreads && c >= kPieces) break;
        o[c] = v[j];
        o[kDim / 4 + c] = v[j];
        o[2 * kDim / 4 + c] = v[j];
    }
}

// Rows whose pointer is set take those 3072 BF16 values (a picture's encoder row) in all three streams in place of
// the token's embedding (embed() wrote them first).
__global__ void __launch_bounds__(kRowThreads) media_rows_kernel(const uint64_t* __restrict__ rows, uint16_t* __restrict__ R) {
    pdl_begin();
    const int r = blockIdx.x;
    const uint16_t* e = reinterpret_cast<const uint16_t*>(rows[r]);
    if (!e) return;
    uint16_t* o = R + static_cast<size_t>(r) * kStreams * kDim;
    for (int c = threadIdx.x; c < kDim; c += kRowThreads) {
        const uint16_t v = e[c];
        o[c] = v;
        o[kDim + c] = v;
        o[2 * kDim + c] = v;
    }
}

// A write (kWrite) and then up to two reads of the streams as written, in one pass over R: a write's new bf16 values
// go to the reads in registers (the values a read loads back after it), each read with its own map and sums (element
// c = thread + 256 j, ss in j order, block_sum), so a fused write + read has the bits of the two kernels. Fusing the
// write before a read saves the read's 18 KB per row (both run at DRAM speed).
// kQ = kQA4 (prompt_t4x2, lever 29): read 0's bf16 values also go through shared memory to a4.cuh's row quantizer
// (thread t then holds 8-value chunks, as kern/prod's quantization pass loads them): the A4 rows of the rows written,
// without that pass reading them back. kQ = kQ8 (prompt_a8 2, lever 67): read 0's values as kern/prod k8.cu's group
// quantization of them (quant_g32_step); value c = 32 w + lane + 256 j is lane `lane` of warp w, so a group of 32 is
// one warp's values of one j (as in the latent combine's G32 form).
constexpr int kQNone = 0, kQA4 = 1, kQ8 = 2;
template <bool kWrite, int kReads, int kQ = kQNone>
__global__ void __launch_bounds__(kRowThreads) rw_kernel(uint16_t* __restrict__ R, const float* __restrict__ u1, int ld1,
                                                         const float* __restrict__ u2, int ld2, Write3 w, ReadTo q0,
                                                         ReadTo q1, A4To a4, Q8To q8) {
    pdl_begin();
    __shared__ float red[2][32];
    const int r = blockIdx.x;
    uint16_t* s = R + static_cast<size_t>(r) * kStreams * kDim;
    [[maybe_unused]] const float* a = kWrite ? u1 + static_cast<size_t>(r) * ld1 : nullptr;
    [[maybe_unused]] const float* b = kWrite && u2 ? u2 + static_cast<size_t>(r) * ld2 : nullptr;
    [[maybe_unused]] float x0[kPer], x1[kPer];
    [[maybe_unused]] float ss0 = 0.f, ss1 = 0.f;
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int c = threadIdx.x + j * kRowThreads;
        float v0 = bf(s[c]), v1 = bf(s[kDim + c]), v2 = bf(s[2 * kDim + c]);
        if constexpr (kWrite) {
            float u = rbf(a[c]);
            if (b) u += rbf(b[c]);
            const uint16_t n0 = to_bf(fmaf(u, w.g0, v0 * w.k0));
            const uint16_t n1 = to_bf(fmaf(u, w.g1, v1 * w.k1));
            const uint16_t n2 = to_bf(fmaf(u, w.g2, v2 * w.k2));
            s[c] = n0, s[kDim + c] = n1, s[2 * kDim + c] = n2;
            v0 = bf(n0), v1 = bf(n1), v2 = bf(n2);
        }
        if constexpr (kReads >= 1) {
            float m = q0.r.a0 * v0;
            m = fmaf(q0.r.a1, v1, m);
            m = fmaf(q0.r.a2, v2, m);
            x0[j] = rbf(m);   // rounded before the norm (V/wr:77)
            ss0 = fmaf(x0[j], x0[j], ss0);
        }
        if constexpr (kReads >= 2) {
            float m = q1.r.a0 * v0;
            m = fmaf(q1.r.a1, v1, m);
            m = fmaf(q1.r.a2, v2, m);
            x1[j] = rbf(m);
            ss1 = fmaf(x1[j], x1[j], ss1);
        }
    }
    if constexpr (kReads >= 1) {
        const float rs = rsqrtf(block_sum(ss0, red[0]) / static_cast<float>(kDim) + kNormEps);
        uint16_t* o = q0.out + static_cast<size_t>(r) * kDim;
        if constexpr (kQ == kQA4) {
            __shared__ float row[kDim];
#pragma unroll
            for (int j = 0; j < kPer; ++j) {
                const int c = threadIdx.x + j * kRowThreads;
                const uint16_t b = to_bf(x0[j] * rs * bf(q0.r.w[c]));
                if (a4.keep16) o[c] = b;
                row[c] = bf(b);
            }
            __syncthreads();
            constexpr int J = (kDim / 8 + kRowThreads - 1) / kRowThreads;   // 2: chunks 0 .. 383
            float v[J][8];
#pragma unroll
            for (int j = 0; j < J; ++j) {
                const int ch = j * kRowThreads + threadIdx.x;
                if (ch < kDim / 8) {
                    const float4 lo = *reinterpret_cast<const float4*>(row + 8 * ch), hi = *reinterpret_cast<const float4*>(row + 8 * ch + 4);
                    v[j][0] = lo.x, v[j][1] = lo.y, v[j][2] = lo.z, v[j][3] = lo.w, v[j][4] = hi.x, v[j][5] = hi.y, v[j][6] = hi.z, v[j][7] = hi.w;
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) v[j][i] = 0.f;
                }
            }
            kern::a4::quantize_row<J, kRowThreads>(v, kDim, a4.q + static_cast<size_t>(r) * a4.ldq, a4.u + r);
        } else if constexpr (kQ == kQ8) {
            int8_t* qr = q8.q + static_cast<size_t>(r) * q8.ldq;
            float* sr = q8.s + static_cast<size_t>(r) * (kDim / 32);
#pragma unroll
            for (int j = 0; j < kPer; ++j) {
                const int c = threadIdx.x + j * kRowThreads;
                const uint16_t b = to_bf(x0[j] * rs * bf(q0.r.w[c]));
                if (q8.keep16) o[c] = b;
                const float f = bf(b);
                float am = fabsf(f);
#pragma unroll
                for (int m = 16; m > 0; m >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, m));
                const float p = am > 0.f ? act::pow2_at_least(__fdiv_rn(am, 127.0f)) : 0.f;
                if ((threadIdx.x & 31) == 0) sr[c >> 5] = p;
                // f / p as f (1 / p) while p is normal (1 / p exact), else a division (quant_g32_step)
                const bool normal = p >= 1.17549435e-38f;
                const int k = __float2int_rn(normal ? __fmul_rn(f, __frcp_rn(p)) : p > 0.f ? __fdiv_rn(f, p) : 0.f);
                // group order within a 64-value step: value 32 i + 8 tt + b at byte 16 tt + 8 i + b
                const int wc = c & 63;
                qr[(c & ~63) + 16 * ((wc >> 3) & 3) + 8 * (wc >> 5) + (wc & 7)] = static_cast<int8_t>(max(-127, min(127, k)));
            }
        } else {
#pragma unroll
            for (int j = 0; j < kPer; ++j) {
                const int c = threadIdx.x + j * kRowThreads;
                o[c] = to_bf(x0[j] * rs * bf(q0.r.w[c]));
            }
        }
    }
    if constexpr (kReads >= 2) {
        const float rs = rsqrtf(block_sum(ss1, red[1]) / static_cast<float>(kDim) + kNormEps);
        uint16_t* o = q1.out + static_cast<size_t>(r) * kDim;
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            const int c = threadIdx.x + j * kRowThreads;
            o[c] = to_bf(x1[j] * rs * bf(q1.r.w[c]));
        }
    }
}

// Release / acquire over the cluster (every thread of every CTA).
__device__ __forceinline__ void cluster_sync() {
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
// Distributed shared memory may be written only once every CTA of the cluster runs: each thread arrives at the start
// (cluster_arrive_relaxed) and waits (cluster_wait) just before its first store to another CTA, which by then costs
// nothing.
__device__ __forceinline__ void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
// v to the same shared-memory place as `local` in CTA `rank` of the cluster. Each CTA stores its partials into every
// CTA of the cluster before one cluster_sync, so every CTA then sums them from its own shared memory, and no CTA's
// shared memory is read after that barrier (one barrier instead of two).
__device__ __forceinline__ void st_cluster_f32(float* local, int rank, float v) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(local));
    unsigned ra;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(a), "r"(rank));
    asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(ra), "f"(v) : "memory");
}

// Decode rows (lever 2): rw_kernel without kA4, a row spread over a cluster of 8 CTAs instead of one CTA. CTA k takes
// the 384 columns 32 k + l + 256 j (l < 32, j < 12) of warp k of rw_kernel, so its warp 0 forms that warp's partial sum
// of squares of each read (the same values in the same lanes, j in order) and the 8 partials meet over distributed
// shared memory in block_sum's order: the same bits. The norm weights do not depend on the previous kernel: they are
// loaded before the PDL wait. Thread (warp v, lane l) takes the slices j = v, v + 4, v + 8.
constexpr int kRwCta = 8, kRwThreads = 128, kRwJ = (kPer + kRwThreads / 32 - 1) / (kRwThreads / 32);   // 3 slices per thread (Flash: 22 slices, 6 or 5)
// whether a thread has the slice j (all have the same number unless kPer is no multiple of the warps)
__device__ __forceinline__ bool rw_slice(int j) { return kPer % (kRwThreads / 32) == 0 || j < kPer; }
template <bool kWrite, int kReads>
__global__ void __cluster_dims__(kRwCta, 1, 1) __launch_bounds__(kRwThreads)
    rw8_kernel(uint16_t* __restrict__ R, const float* __restrict__ u1, int ld1, const float* __restrict__ u2, int ld2, Write3 w,
               ReadTo q0, ReadTo q1) {
    __shared__ float xs[2][kPer][32];
    __shared__ float part[2][kRwCta];   // part[q][i]: CTA i's partial of read q
    unsigned crank;
    asm("mov.u32 %0, %%cluster_ctarank;" : "=r"(crank));
    const int k = static_cast<int>(crank), r = blockIdx.x / kRwCta, lane = threadIdx.x & 31, v = threadIdx.x >> 5;
    if constexpr (kReads >= 1) cluster_arrive_relaxed();
    [[maybe_unused]] float nw0[kRwJ], nw1[kRwJ];
#pragma unroll
    for (int i = 0; i < kRwJ; ++i) {
        const int c = 32 * k + lane + kRowThreads * (v + 4 * i);
        if (!rw_slice(v + 4 * i)) break;
        if constexpr (kReads >= 1) nw0[i] = bf(q0.r.w[c]);
        if constexpr (kReads >= 2) nw1[i] = bf(q1.r.w[c]);
    }
    pdl_begin();
    uint16_t* s = R + static_cast<size_t>(r) * kStreams * kDim;
    [[maybe_unused]] const float* a = kWrite ? u1 + static_cast<size_t>(r) * ld1 : nullptr;
    [[maybe_unused]] const float* b = kWrite && u2 ? u2 + static_cast<size_t>(r) * ld2 : nullptr;
    [[maybe_unused]] float x0[kRwJ], x1[kRwJ];
#pragma unroll
    for (int i = 0; i < kRwJ; ++i) {
        const int j = v + 4 * i, c = 32 * k + lane + kRowThreads * j;
        if (!rw_slice(j)) break;
        float v0 = bf(s[c]), v1 = bf(s[kDim + c]), v2 = bf(s[2 * kDim + c]);
        if constexpr (kWrite) {
            float u = rbf(a[c]);
            if (b) u += rbf(b[c]);
            const uint16_t n0 = to_bf(fmaf(u, w.g0, v0 * w.k0));
            const uint16_t n1 = to_bf(fmaf(u, w.g1, v1 * w.k1));
            const uint16_t n2 = to_bf(fmaf(u, w.g2, v2 * w.k2));
            s[c] = n0, s[kDim + c] = n1, s[2 * kDim + c] = n2;
            v0 = bf(n0), v1 = bf(n1), v2 = bf(n2);
        }
        if constexpr (kReads >= 1) {
            float m = q0.r.a0 * v0;
            m = fmaf(q0.r.a1, v1, m);
            m = fmaf(q0.r.a2, v2, m);
            x0[i] = rbf(m);
            xs[0][j][lane] = x0[i];
        }
        if constexpr (kReads >= 2) {
            float m = q1.r.a0 * v0;
            m = fmaf(q1.r.a1, v1, m);
            m = fmaf(q1.r.a2, v2, m);
            x1[i] = rbf(m);
            xs[1][j][lane] = x1[i];
        }
    }
    if constexpr (kReads >= 1) {
        __syncthreads();
        cluster_wait();   // every CTA of the cluster runs
        if (v < kReads) {   // warp q: read q's partial (rw_kernel's thread 32 k + lane: ss over j in order)
            float ss = 0.f;
#pragma unroll
            for (int j = 0; j < kPer; ++j) ss = fmaf(xs[v][j][lane], xs[v][j][lane], ss);
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            if (lane < kRwCta) st_cluster_f32(&part[v][k], lane, ss);   // lane i: to CTA i
        }
        cluster_sync();   // every CTA's partials are in every CTA
        float t0 = 0.f, t1 = 0.f;
#pragma unroll
        for (int i = 0; i < kRwCta; ++i) {
            t0 += part[0][i];
            if constexpr (kReads >= 2) t1 += part[1][i];
        }
        const float rs0 = rsqrtf(t0 / static_cast<float>(kDim) + kNormEps);
        [[maybe_unused]] const float rs1 = rsqrtf(t1 / static_cast<float>(kDim) + kNormEps);
#pragma unroll
        for (int i = 0; i < kRwJ; ++i) {
            const int c = 32 * k + lane + kRowThreads * (v + 4 * i);
            if (!rw_slice(v + 4 * i)) break;
            q0.out[static_cast<size_t>(r) * kDim + c] = to_bf(x0[i] * rs0 * nw0[i]);
            if constexpr (kReads >= 2) q1.out[static_cast<size_t>(r) * kDim + c] = to_bf(x1[i] * rs1 * nw1[i]);
        }
    }
}

__global__ void __launch_bounds__(kRowThreads) norm_rows_kernel(const NormRows j) {
    pdl_begin();
    __shared__ float red[32];
    const int r = blockIdx.x;
    const float* a = j.a ? j.a + static_cast<size_t>(r) * j.lda : nullptr;
    const float* b = j.b ? j.b + static_cast<size_t>(r) * j.ldb : nullptr;
    const uint16_t* c = nullptr;
    if (j.c) {
        const int cr = j.c_rows ? j.c_rows[r] : r;
        c = cr >= 0 ? j.c + static_cast<size_t>(cr) * j.ldc : j.c2 + static_cast<size_t>(-1 - cr) * j.ldc;
    }
    float x[kPer];
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        const int col = threadIdx.x + k * kRowThreads;
        float v = 0.f;
        bool have = false;
        if (a) v = rbf(a[col]), have = true;
        if (b) v = have ? rbf(v + rbf(b[col])) : rbf(b[col]), have = true;
        if (c) v = have ? rbf(v + bf(c[col])) : bf(c[col]);
        x[k] = v;
        ss = fmaf(v, v, ss);
    }
    if (j.sum) {
        uint16_t* o = j.sum + static_cast<size_t>(r) * j.lds;
#pragma unroll
        for (int k = 0; k < kPer; ++k) o[threadIdx.x + k * kRowThreads] = to_bf(x[k]);
    }
    if (!j.o1 && !j.o2) return;
    const float rs = rsqrtf(block_sum(ss, red) / static_cast<float>(kDim) + kNormEps);
    if (j.o1) {
        uint16_t* o = j.o1 + static_cast<size_t>(r) * j.ld1;
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            const int col = threadIdx.x + k * kRowThreads;
            o[col] = to_bf(x[k] * rs * bf(j.w1[col]));
        }
    }
    if (j.o2) {
        uint16_t* o = j.o2 + static_cast<size_t>(r) * j.ld2;
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            const int col = threadIdx.x + k * kRowThreads;
            o[col] = to_bf(x[k] * rs * bf(j.w2[col]));
        }
    }
}

// ------------------------------------------------------------------------------------------------ activation

__global__ void sqrelu_kernel(const float* __restrict__ h, int ldh, int n, int cols, uint16_t* __restrict__ out, int ldo, bool f16) {
    pdl_begin();
    const long long total = static_cast<long long>(n) * cols;
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < total; i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int r = static_cast<int>(i / cols), c = static_cast<int>(i % cols);
        const float a = act::sqrelu(h[static_cast<size_t>(r) * ldh + c]);
        out[static_cast<size_t>(r) * ldo + c] = f16 ? to_h(a) : to_bf(a);
    }
}

__global__ void adapter_gate_kernel(const float* __restrict__ y, int ldy, const float* __restrict__ bias, int R, int n, uint16_t* __restrict__ out, int ldo) {
    pdl_begin();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n * R; i += gridDim.x * blockDim.x) {
        const int r = i / R, j = i % R;
        const float u = y[static_cast<size_t>(r) * ldy + j] + bias[j], v = y[static_cast<size_t>(r) * ldy + R + j] + bias[R + j];
        out[static_cast<size_t>(r) * ldo + j] = to_bf(u / (1.f + expf(-u)) * v);
    }
}

// A CTA of 256 threads per row.
__global__ void __launch_bounds__(256) adapter_add_kernel(const uint16_t* __restrict__ m, const float* __restrict__ d, int K, uint16_t* __restrict__ out) {
    pdl_begin();
    __shared__ float part[8];
    const size_t r = static_cast<size_t>(blockIdx.x) * K;
    float e = 0.f;
    for (int i = threadIdx.x; i < K; i += 256) {
        const float v = act::bf(m[r + i]);
        e += v * v;
    }
    for (int k = 16; k; k >>= 1) e += __shfl_xor_sync(0xFFFFFFFFu, e, k);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = e;
    __syncthreads();
    e = 0.f;
    for (int k = 0; k < 8; ++k) e += part[k];
    const float s = sqrtf(e / static_cast<float>(K));
    for (int i = threadIdx.x; i < K; i += 256) out[r + i] = to_bf(act::bf(m[r + i]) + d[r + i] * s);
}

// ------------------------------------------------------------------------------------------------ MoE

// One CTA of 512 threads per row: thread e holds expert e.
__global__ void __launch_bounds__(kExperts) route_kernel(const float* __restrict__ z, const float* __restrict__ bias,
                                                          int32_t* __restrict__ ids, float* __restrict__ wts) {
    pdl_begin();
    __shared__ float kv[32];
    __shared__ int ki[32];
    __shared__ int chosen[kExpertsPerToken];
    __shared__ float score[kExperts];
    const int r = blockIdx.x, e = threadIdx.x;
    const float sc = 1.f / (1.f + expf(-z[static_cast<size_t>(r) * kExperts + e]));
    score[e] = sc;
    // moe.router_bias_space (profile.h): the bias on the sigmoid score (Nano) or on the logit (Flash).
    float key = (profile::kRouterBiasOnLogits ? z[static_cast<size_t>(r) * kExperts + e] : sc) + bias[e];
    for (int k = 0; k < kExpertsPerToken; ++k) {
        float bv = key;
        int bi = e;
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
        }
        if ((e & 31) == 0) kv[e >> 5] = bv, ki[e >> 5] = bi;
        __syncthreads();
        if (e == 0) {
            float v = kv[0];
            int i = ki[0];
            for (int w = 1; w < kExperts / 32; ++w)
                if (kv[w] > v || (kv[w] == v && ki[w] < i)) v = kv[w], i = ki[w];
            chosen[k] = i;
        }
        __syncthreads();
        if (e == chosen[k]) key = -INFINITY;
    }
    if (e == 0) {
        float sum = 0.f;
        for (int k = 0; k < kExpertsPerToken; ++k) sum += score[chosen[k]];
        for (int k = 0; k < kExpertsPerToken; ++k) {
            ids[r * kExpertsPerToken + k] = chosen[k];
            wts[r * kExpertsPerToken + k] = score[chosen[k]] / sum * kRoutedScale;
        }
    }
}

__global__ void gather_kernel(const float* __restrict__ x, int ldx, int cols, const int32_t* __restrict__ rows,
                              uint16_t* __restrict__ out) {
    pdl_begin();
    const int pr = blockIdx.x;
    const float* s = x + static_cast<size_t>(rows ? rows[pr] : pr) * ldx;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) out[static_cast<size_t>(pr) * cols + c] = to_h(rbf(s[c]));
}

constexpr int kCombThreads = 256;

// Y16: y holds bf16(y) already (the value read below), so both forms give the same bits.
// G32 (prompt_a8 2, lever 29): out's rows also as kern/prod k8.cu's group quantization of them (quant_g32_step): value
// c = 32 w + lane + 256 j is lane `lane` of warp w, so a group of 32 is one warp's values of one j.
template <bool Y16, bool G32 = false>
__global__ void __launch_bounds__(kCombThreads) combine_kernel(const void* __restrict__ yv, const int32_t* __restrict__ slot,
                                                                const float* __restrict__ wts, const uint16_t* __restrict__ lnorm,
                                                                uint16_t* __restrict__ out, int8_t* __restrict__ q8,
                                                                float* __restrict__ xs8) {
    pdl_begin();
    __shared__ float red[32];
    const int r = blockIdx.x;
    constexpr int per = kLatent / kCombThreads;   // 3
    float x[per];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < per; ++j) {
        const int c = threadIdx.x + j * kCombThreads;
        float acc = 0.f;
        for (int k = 0; k < kExpertsPerToken; ++k) {
            const int p = r * kExpertsPerToken + k;
            const size_t i = static_cast<size_t>(slot ? slot[p] : p) * kLatent + c;
            const float y = Y16 ? bf(static_cast<const uint16_t*>(yv)[i]) : rbf(static_cast<const float*>(yv)[i]);
            acc = fmaf(wts[p], y, acc);
        }
        x[j] = rbf(acc);
        ss = fmaf(x[j], x[j], ss);
    }
    const float var = block_sum(ss, red) / static_cast<float>(kLatent);
    const float rs = rsqrtf(var + kNormEps);
#pragma unroll
    for (int j = 0; j < per; ++j) {
        const int c = threadIdx.x + j * kCombThreads;
        const uint16_t b = to_bf(rbf(x[j] * rs) * bf(lnorm[c]));
        out[static_cast<size_t>(r) * kLatent + c] = b;
        if constexpr (G32) {
            const float f = bf(b);
            float a = fabsf(f);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
            const float p = a > 0.f ? act::pow2_at_least(__fdiv_rn(a, 127.0f)) : 0.f;
            if ((threadIdx.x & 31) == 0) xs8[static_cast<size_t>(r) * (kLatent / 32) + (c >> 5)] = p;
            // f / p as f (1 / p) while p is normal (1 / p exact), else a division (quant_g32_step)
            const bool normal = p >= 1.17549435e-38f;
            const int k = __float2int_rn(normal ? __fmul_rn(f, __frcp_rn(p)) : p > 0.f ? __fdiv_rn(f, p) : 0.f);
            // group order within a 64-value step: value 32 i + 8 tt + b at byte 16 tt + 8 i + b
            const int wc = c & 63;
            q8[static_cast<size_t>(r) * kLatent + (c & ~63) + 16 * ((wc >> 3) & 3) + 8 * (wc >> 5) + (wc & 7)] =
                static_cast<int8_t>(max(-127, min(127, k)));
        }
    }
}

// Decode with moe_sparse (lever 3): moe_combine of y = the tree of the w2 parts (experts_w2_parts_sum's value), without
// writing y. Reading a row's 10 x 8 parts (240 KB) is too much for one CTA, so a cluster of 8 CTAs takes a row: CTA k
// takes the 96 columns 32 k + l + 256 j (l < 32, j < 3) that warp k of combine_kernel took, so its warp 0 forms that
// warp's partial sum of squares (the same values in the same lanes), and the 8 partials meet over distributed shared
// memory in block_sum's order. Warp kk loads pair kk's 24 values per lane at once (one round trip). The same bits as
// experts_w2_parts_sum + moe_combine.
constexpr int kCpCta = 8;                             // CTAs per row (a cluster)
constexpr int kCpCols = kLatent / kCpCta;             // 96 columns per CTA
constexpr int kCpThreads = 32 * kExpertsPerToken;     // a warp per pair

__global__ void __cluster_dims__(kCpCta, 1, 1) __launch_bounds__(kCpThreads)
    combine_parts_kernel(const float* __restrict__ parts, const float* __restrict__ wts, const uint16_t* __restrict__ lnorm,
                         uint16_t* __restrict__ out) {
    __shared__ float y[kExpertsPerToken][kCpCols];   // bf16(y) of each pair, column (j, l) at 32 j + l
    __shared__ float x[kCpCols];
    __shared__ float part[kCpCta];
    unsigned crank;
    asm("mov.u32 %0, %%cluster_ctarank;" : "=r"(crank));
    const int k = static_cast<int>(crank), r = blockIdx.x / kCpCta;
    const int t = threadIdx.x, lane = t & 31, kk = t >> 5;
    cluster_arrive_relaxed();
    pdl_begin();
    {
        const float* s = parts + static_cast<size_t>(r * kExpertsPerToken + kk) * 8 * kLatent + 32 * k + lane;
        float g[3][8];
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int q = 0; q < 8; ++q) g[j][q] = s[q * kLatent + 256 * j];
#pragma unroll
        for (int j = 0; j < 3; ++j)
            y[kk][32 * j + lane] = rbf(((g[j][0] + g[j][1]) + (g[j][2] + g[j][3])) + ((g[j][4] + g[j][5]) + (g[j][6] + g[j][7])));
    }
    __syncthreads();
    if (t < kCpCols) {
        float acc = 0.f;
        for (int q = 0; q < kExpertsPerToken; ++q) acc = fmaf(wts[r * kExpertsPerToken + q], y[q][t], acc);
        x[t] = rbf(acc);
    }
    __syncthreads();
    cluster_wait();   // every CTA of the cluster runs
    if (kk == 0) {
        float ss = 0.f;
#pragma unroll
        for (int j = 0; j < 3; ++j) ss = fmaf(x[32 * j + lane], x[32 * j + lane], ss);
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane < kCpCta) st_cluster_f32(&part[k], lane, ss);   // lane i: to CTA i
    }
    cluster_sync();   // every CTA's partial is in every CTA
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < kCpCta; ++i) tot += part[i];
    const float rs = rsqrtf(tot / static_cast<float>(kLatent) + kNormEps);
    if (t < kCpCols) {
        const int c = 32 * k + (t & 31) + 256 * (t >> 5);
        out[static_cast<size_t>(r) * kLatent + c] = to_bf(rbf(x[t] * rs) * bf(lnorm[c]));
    }
}

// ------------------------------------------------------------------------------------------------ argmax

constexpr int kArgThreads = 1024;

__global__ void __launch_bounds__(kArgThreads) argmax_kernel(const float* __restrict__ logits, int ld, int V, int32_t* __restrict__ out) {
    pdl_begin();
    __shared__ float bv_s[32];
    __shared__ int bi_s[32];
    const float* l = logits + static_cast<size_t>(blockIdx.x) * ld;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < V; i += kArgThreads) {
        const float v = l[i];
        if (v > bv) bv = v, bi = i;   // ascending i per thread: the first of equal values stays
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    if ((threadIdx.x & 31) == 0) bv_s[threadIdx.x >> 5] = bv, bi_s[threadIdx.x >> 5] = bi;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < kArgThreads / 32; ++w)
            if (bv_s[w] > bv_s[0] || (bv_s[w] == bv_s[0] && bi_s[w] < bi_s[0])) bv_s[0] = bv_s[w], bi_s[0] = bi_s[w];
        out[blockIdx.x] = bi_s[0];
    }
}

// The index as argmax_kernel finds it (the same comparisons), plus a running softmax sum per thread (m, s: s = sum of
// exp(v - m) over the values seen), merged like the index. A thread's first value starts its sum at 1.
__device__ __forceinline__ void merge_sum(float& m, float& s, float om, float os) {
    if (om == -INFINITY) return;
    if (m == -INFINITY) {
        m = om, s = os;
        return;
    }
    const float n = fmaxf(m, om);
    s = s * __expf(m - n) + os * __expf(om - n);
    m = n;
}

__global__ void __launch_bounds__(kArgThreads) argmax_p_kernel(const float* __restrict__ logits, int ld, int V, int32_t* __restrict__ out,
                                                               float* __restrict__ prob) {
    pdl_begin();
    __shared__ float bv_s[32], bs_s[32];
    __shared__ int bi_s[32];
    const float* l = logits + static_cast<size_t>(blockIdx.x) * ld;
    float bv = -INFINITY, sm = 0.f;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < V; i += kArgThreads) {
        const float v = l[i];
        if (v > bv) {
            sm = bv == -INFINITY ? 1.f : sm * __expf(bv - v) + 1.f;
            bv = v, bi = i;
        } else if (bv != -INFINITY) {   // v <= bv = -inf adds nothing (and -inf - -inf would be NaN)
            sm += __expf(v - bv);
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o), os = __shfl_xor_sync(0xffffffffu, sm, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        float m = bv;
        merge_sum(m, sm, ov, os);
        if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    if ((threadIdx.x & 31) == 0) bv_s[threadIdx.x >> 5] = bv, bs_s[threadIdx.x >> 5] = sm, bi_s[threadIdx.x >> 5] = bi;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = bv_s[0], s = bs_s[0];
        for (int w = 1; w < kArgThreads / 32; ++w) {
            merge_sum(m, s, bv_s[w], bs_s[w]);
            if (bv_s[w] > bv_s[0] || (bv_s[w] == bv_s[0] && bi_s[w] < bi_s[0])) bv_s[0] = bv_s[w], bi_s[0] = bi_s[w];
        }
        out[blockIdx.x] = bi_s[0];
        prob[blockIdx.x] = s > 0.f ? 1.f / s : 0.f;
    }
}

// ------------------------------------------------------------------------------------------------ hot rows

__global__ void gather16_kernel(const uint4* __restrict__ src, int k16, const int32_t* __restrict__ rows, uint4* __restrict__ dst) {
    const uint4* a = src + static_cast<size_t>(rows[blockIdx.x]) * k16;
    uint4* b = dst + static_cast<size_t>(blockIdx.x) * k16;
    for (int i = threadIdx.x; i < k16; i += blockDim.x) b[i] = a[i];
}

// K8 fragment order keeps 16 values of one row together (k8_offset: b = c & 15 contiguous): move them as one uint4.
__global__ void gather8_kernel(const uint8_t* __restrict__ src, const float* __restrict__ ssrc, int K, const int32_t* __restrict__ rows,
                               uint8_t* __restrict__ dst, float* __restrict__ sdst) {
    const int r = blockIdx.x, from = rows[r];
    for (int c = threadIdx.x * 16; c < K; c += blockDim.x * 16)
        *reinterpret_cast<uint4*>(dst + kern::k8_offset(r, c, K)) = *reinterpret_cast<const uint4*>(src + kern::k8_offset(from, c, K));
    if (threadIdx.x == 0) sdst[r] = ssrc[from];
}

int grid_for(long long work, int threads) {
    const long long g = (work + threads - 1) / threads;
    return static_cast<int>(g < 48 * 32 ? (g < 1 ? 1 : g) : 48 * 32);
}

}  // namespace

bool pdl_on() {
    static const bool on = [] {
        const char* e = std::getenv("NIBBLER_NANO_PDL");
        return !(e && e[0] == '0');
    }();
    return on;
}

namespace {

// NIBBLER_NANO_RWFUSE=0 (read once): reads and write_read run every read as a kernel of its own (the same bits), for
// A B runs of one binary.
bool fuse_rw() {
    static const bool on = [] {
        const char* e = std::getenv("NIBBLER_NANO_RWFUSE");
        return !(e && e[0] == '0');
    }();
    return on;
}

// Rows up to which reads and write_read run as clusters (rw8_kernel; rw_cluster_rows). Read at launch: a graph keeps
// the form it captured.
int g_rw8_rows = kRw8Rows;

// The cluster form of rw_kernel<kWrite, nr> (no A4 or int8 rows): n x 8 CTAs.
cudaError_t rw8(bool write, int nr, uint16_t* R, int n, const float* u1, int ld1, const float* u2, int ld2, Write3 w, const ReadTo* q,
                cudaStream_t s) {
    const ReadTo a = nr > 0 ? q[0] : ReadTo{}, b = nr > 1 ? q[1] : ReadTo{};
    const int g = n * kRwCta;
    if (write) {
        if (nr == 0) go(rw8_kernel<true, 0>, g, kRwThreads, 0, s, R, u1, ld1, u2, ld2, w, a, b);
        else if (nr == 1) go(rw8_kernel<true, 1>, g, kRwThreads, 0, s, R, u1, ld1, u2, ld2, w, a, b);
        else go(rw8_kernel<true, 2>, g, kRwThreads, 0, s, R, u1, ld1, u2, ld2, w, a, b);
    } else if (nr == 1) go(rw8_kernel<false, 1>, g, kRwThreads, 0, s, R, nullptr, 0, nullptr, 0, w, a, b);
    else go(rw8_kernel<false, 2>, g, kRwThreads, 0, s, R, nullptr, 0, nullptr, 0, w, a, b);
    return cudaGetLastError();
}

// One rw_kernel launch: the write (kWrite) and q[0 .. nr), q[0]'s codes of kind kQ (a4 / q8 read by that kind only).
template <bool kWrite, int kQ>
void rw_go(uint16_t* R, int n, const float* u1, int ld1, const float* u2, int ld2, Write3 w, const ReadTo* q, int nr,
           const A4To& a4, const Q8To& q8, cudaStream_t s) {
    if (nr == 0) go(rw_kernel<kWrite, 0>, n, kRowThreads, 0, s, R, u1, ld1, u2, ld2, w, ReadTo{}, ReadTo{}, A4To{}, Q8To{});
    else if (nr == 1) go(rw_kernel<kWrite, 1, kQ>, n, kRowThreads, 0, s, R, u1, ld1, u2, ld2, w, q[0], ReadTo{}, a4, q8);
    else go(rw_kernel<kWrite, 2, kQ>, n, kRowThreads, 0, s, R, u1, ld1, u2, ld2, w, q[0], q[1], a4, q8);
}

template <bool kWrite>
void rw_go(uint16_t* R, int n, const float* u1, int ld1, const float* u2, int ld2, Write3 w, const ReadTo* q, int nr,
           const A4To* a4, const Q8To* q8, cudaStream_t s) {
    if (a4) rw_go<kWrite, kQA4>(R, n, u1, ld1, u2, ld2, w, q, nr, *a4, Q8To{}, s);
    else if (q8) rw_go<kWrite, kQ8>(R, n, u1, ld1, u2, ld2, w, q, nr, A4To{}, *q8, s);
    else rw_go<kWrite, kQNone>(R, n, u1, ld1, u2, ld2, w, q, nr, A4To{}, Q8To{}, s);
}

bool codes_ok(const A4To* a4, const Q8To* q8) {
    if (a4 && q8) return false;
    if (a4 && (!a4->q || !a4->u || a4->ldq % 16 || a4->ldq < kern::a4_row_bytes(kDim))) return false;
    return !(q8 && (!q8->q || !q8->s || q8->ldq % 16 || q8->ldq < kDim));
}

}  // namespace

void rw_cluster_rows(int rows) { g_rw8_rows = rows < 0 ? kRw8Rows : rows; }

cudaError_t embed(const uint16_t* table, const int32_t* ids, int n, uint16_t* R, cudaStream_t s) {
    if (n <= 0) return cudaSuccess;
    go(embed_kernel, n, kRowThreads, 0, s, table, ids, R);
    return cudaGetLastError();
}

cudaError_t media_rows(const uint64_t* rows, int n, uint16_t* R, cudaStream_t s) {
    if (n <= 0) return cudaSuccess;
    go(media_rows_kernel, n, kRowThreads, 0, s, rows, R);
    return cudaGetLastError();
}

cudaError_t read(const uint16_t* R, int n, Read3 r, uint16_t* out, cudaStream_t s) {
    const ReadTo q{r, out};
    return reads(R, n, &q, 1, s);
}

cudaError_t reads(const uint16_t* R, int n, const ReadTo* q, int nr, cudaStream_t s, const A4To* a4, const Q8To* q8) {
    if (n <= 0 || nr <= 0) return cudaSuccess;
    if (nr > 2 || !codes_ok(a4, q8)) return cudaErrorInvalidValue;
    uint16_t* const r = const_cast<uint16_t*>(R);   // not written (kWrite false)
    if (!a4 && !q8 && n <= g_rw8_rows && fuse_rw()) return rw8(false, nr, r, n, nullptr, 0, nullptr, 0, Write3{}, q, s);
    if (nr == 2 && !fuse_rw()) {   // q[0] with its codes, then q[1]
        rw_go<false>(r, n, nullptr, 0, nullptr, 0, Write3{}, q, 1, a4, q8, s);
        rw_go<false>(r, n, nullptr, 0, nullptr, 0, Write3{}, q + 1, 1, nullptr, nullptr, s);
    } else {
        rw_go<false>(r, n, nullptr, 0, nullptr, 0, Write3{}, q, nr, a4, q8, s);
    }
    return cudaGetLastError();
}

cudaError_t norm_rows(const NormRows& j, int n, cudaStream_t s) {
    if (n <= 0) return cudaSuccess;
    go(norm_rows_kernel, n, kRowThreads, 0, s, j);
    return cudaGetLastError();
}

cudaError_t write(uint16_t* R, int n, const float* u1, int ld1, const float* u2, int ld2, Write3 w, cudaStream_t s) {
    return write_read(R, n, u1, ld1, u2, ld2, w, nullptr, 0, s);
}

cudaError_t write_read(uint16_t* R, int n, const float* u1, int ld1, const float* u2, int ld2, Write3 w, const ReadTo* q,
                       int nr, cudaStream_t s, const A4To* a4, const Q8To* q8) {
    if (n <= 0) return cudaSuccess;
    if (nr < 0 || nr > 2) return cudaErrorInvalidValue;
    if (nr == 0) a4 = nullptr, q8 = nullptr;
    if (!codes_ok(a4, q8)) return cudaErrorInvalidValue;
    if (!a4 && !q8 && n <= g_rw8_rows && fuse_rw()) return rw8(true, nr, R, n, u1, ld1, u2, ld2, w, q, s);
    if (nr > 0 && !fuse_rw()) {
        rw_go<true>(R, n, u1, ld1, u2, ld2, w, q, 0, nullptr, nullptr, s);
        return reads(R, n, q, nr, s, a4, q8);
    }
    rw_go<true>(R, n, u1, ld1, u2, ld2, w, q, nr, a4, q8, s);
    return cudaGetLastError();
}

cudaError_t sqrelu(const float* h, int ldh, int n, int cols, uint16_t* out, int ldo, bool f16, cudaStream_t s) {
    if (n <= 0) return cudaSuccess;
    go(sqrelu_kernel, grid_for(static_cast<long long>(n) * cols, 256), 256, 0, s, h, ldh, n, cols, out, ldo, f16);
    return cudaGetLastError();
}

cudaError_t adapter_gate(const float* y, int ldy, const float* bias, int R, int n, uint16_t* out, int ldo, cudaStream_t s) {
    if (n <= 0) return cudaSuccess;
    go(adapter_gate_kernel, grid_for(static_cast<long long>(n) * R, 256), 256, 0, s, y, ldy, bias, R, n, out, ldo);
    return cudaGetLastError();
}

cudaError_t adapter_add(const uint16_t* m, const float* d, int K, int n, uint16_t* out, cudaStream_t s) {
    if (n <= 0) return cudaSuccess;
    go(adapter_add_kernel, n, 256, 0, s, m, d, K, out);
    return cudaGetLastError();
}

cudaError_t route(const float* z, int n, const float* bias, int32_t* ids, float* wts, cudaStream_t s) {
    if (n <= 0) return cudaSuccess;
    go(route_kernel, n, kExperts, 0, s, z, bias, ids, wts);
    return cudaGetLastError();
}

cudaError_t gather_f16(const float* x, int ldx, int cols, const int32_t* rows, int npairs, uint16_t* out, cudaStream_t s) {
    if (npairs <= 0) return cudaSuccess;
    go(gather_kernel, npairs, 256, 0, s, x, ldx, cols, rows, out);
    return cudaGetLastError();
}

cudaError_t moe_combine(const float* y, const int32_t* slot, const float* wts, int n, const uint16_t* lnorm, uint16_t* out, cudaStream_t s) {
    if (n <= 0) return cudaSuccess;
    go(combine_kernel<false>, n, kCombThreads, 0, s, y, slot, wts, lnorm, out, nullptr, nullptr);
    return cudaGetLastError();
}

cudaError_t moe_combine_parts(const float* parts, const float* wts, int n, const uint16_t* lnorm, uint16_t* out, cudaStream_t s) {
    if (n <= 0) return cudaSuccess;
    go(combine_parts_kernel, n * kCpCta, kCpThreads, 0, s, parts, wts, lnorm, out);
    return cudaGetLastError();
}

cudaError_t moe_combine16(const uint16_t* y16, const float* wts, int n, const uint16_t* lnorm, uint16_t* out, cudaStream_t s) {
    if (n <= 0) return cudaSuccess;
    go(combine_kernel<true>, n, kCombThreads, 0, s, y16, nullptr, wts, lnorm, out, nullptr, nullptr);
    return cudaGetLastError();
}

cudaError_t moe_combine16_g32(const uint16_t* y16, const float* wts, int n, const uint16_t* lnorm, uint16_t* out, int8_t* q,
                              float* xs, cudaStream_t s) {
    if (n <= 0) return cudaSuccess;
    if (!q || !xs) return cudaErrorInvalidValue;
    go(combine_kernel<true, true>, n, kCombThreads, 0, s, y16, nullptr, wts, lnorm, out, q, xs);
    return cudaGetLastError();
}

cudaError_t gather_rows16(const uint16_t* src, int K, const int32_t* rows, int n, uint16_t* dst, cudaStream_t s) {
    if (n <= 0) return cudaSuccess;
    if (K % 8 != 0) return cudaErrorInvalidValue;
    gather16_kernel<<<n, 256, 0, s>>>(reinterpret_cast<const uint4*>(src), K / 8, rows, reinterpret_cast<uint4*>(dst));
    return cudaGetLastError();
}

cudaError_t gather_rows8(const kern::K8Matrix& src, const int32_t* rows, int n, uint8_t* dst_w, float* dst_scale, cudaStream_t s) {
    if (n <= 0) return cudaSuccess;
    if (n % 16 != 0 || src.K % 256 != 0) return cudaErrorInvalidValue;
    gather8_kernel<<<n, 192, 0, s>>>(src.w, src.scale, src.K, rows, dst_w, dst_scale);
    return cudaGetLastError();
}

namespace {
__global__ void round_bf16_kernel(const float* __restrict__ x, size_t count, uint16_t* __restrict__ out) {
    pdl_begin();
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < count; i += static_cast<size_t>(gridDim.x) * blockDim.x)
        out[i] = to_bf(x[i]);
}
}  // namespace

cudaError_t round_bf16(const float* x, size_t count, uint16_t* out, cudaStream_t s) {
    if (count == 0) return cudaSuccess;
    const size_t blocks = std::min<size_t>((count + 255) / 256, 96 * 8);
    go(round_bf16_kernel, static_cast<unsigned>(blocks), 256, 0, s, x, count, out);
    return cudaGetLastError();
}

cudaError_t argmax(const float* logits, int ld, int n, int V, int32_t* out, cudaStream_t s) {
    if (n <= 0) return cudaSuccess;
    go(argmax_kernel, n, kArgThreads, 0, s, logits, ld, V, out);
    return cudaGetLastError();
}

cudaError_t argmax_p(const float* logits, int ld, int n, int V, int32_t* out, float* prob, cudaStream_t s) {
    if (n <= 0) return cudaSuccess;
    go(argmax_p_kernel, n, kArgThreads, 0, s, logits, ld, V, out, prob);
    return cudaGetLastError();
}

}  // namespace fp4::nano::k
