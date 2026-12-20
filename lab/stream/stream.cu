// stream.cu - how close to the memory read ceiling do real "matrix times a few vectors" kernels get on this GPU?
// y[N x M] = x[N x K] W^T for N = 1..16 tokens with W in NVFP4 (K1: mxf4nvf4, activations quantised to NVFP4;
// K3: FP4 decoded to f16 in registers + f16 mma; K3F: the same decode + plain FMA) or in BF16 as shipped (K0).
#include "lab/common/lab.h"
#include "lab/mma/mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

using namespace fp4::mma;

namespace {

enum Kind : int { K1 = 0, K3 = 1, K0 = 2, K3F = 3 };
const char* kKindName[] = {"K1", "K3", "K0", "K3F"};

// One launch multiplies the same activations with C matrices. Matrix c lives at base + idx[c] * mat_stride
// (idx == nullptr: c); its output is y + c * N * M, laid out [N][M].
struct Args {
    const uint8_t* base;
    size_t mat_stride;
    const int* idx;
    int C, M, K, N;
    const void* x;     // K1: fragment-ordered NVFP4 (see quant_x), K3/K0: f16/bf16 [16][K], K3F: f32 [NT][K]
    const float* gx;   // K1: per-token global scale of the activations
    float gw;          // the weights' global scale (FP4 kinds), 1 for K0
    float* y;
};

// Weight loads: 16 bytes, read once, kept out of L1 (the weights are streamed, the activations stay in L1).
// LD 0: ld.global.nc.L1::no_allocate, 1: ld.global.cs (evict-first), 2: plain ld.global.nc.
template <int LD>
__device__ __forceinline__ uint4 ldw(const uint8_t* p) {
    uint4 r;
    if constexpr (LD == 0)
        asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                     : "l"(p));
    else if constexpr (LD == 1)
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    else
        asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

template <int I>
__device__ __forceinline__ uint32_t comp(const uint4& v) {
    if constexpr (I == 0) return v.x;
    else if constexpr (I == 1) return v.y;
    else if constexpr (I == 2) return v.z;
    else return v.w;
}

// Compile-time loop: f(integral_constant<int, 0>) ... f(integral_constant<int, N-1>).
template <int N, class F>
__device__ __forceinline__ void sfor(F&& f) {
    [&]<int... J>(std::integer_sequence<int, J...>) { (f(std::integral_constant<int, J>{}), ...); }(
        std::make_integer_sequence<int, N>{});
}

// A unit is the work between two loads of a warp: 16 rows x G steps of 64 values.
// FP4 layouts (K1, K3, K3F): per (tile of 16 rows, group of G steps) one contiguous block of 576 G bytes: G code
// chunks of 512 bytes in fragment order (lane l's 16 bytes at 16 l = {a0, a1, a2, a3} of lab/mma), then a scale chunk
// of 64 G bytes laid out for the kernel (see build_fp4). K0: row-major BF16 as shipped; a unit is G 64-value chunks.
template <int KIND, int G>
struct Unit {
    static constexpr int NW = KIND == K0 ? 4 * G : KIND == K1 ? G + 1 : G + G / 4;
    uint4 w[NW];
};

struct Pos {
    int c, tile, grp;
    const uint8_t* m;
};

// Stream-K: the units of all C matrices are numbered tile-major, and warp w takes the contiguous range
// [U w / W, U (w+1) / W). Perfect balance for every shape, and every warp streams contiguous memory. A tile that
// a warp owns completely is stored; a tile shared by two warps is added with atomics (y must be zero then).
template <int KIND, int NT, int G, int LD>
__global__ void __launch_bounds__(256) gemv(const Args a) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int wpc = blockDim.x >> 5;
    const long long Wt = (long long)gridDim.x * wpc, wi = (long long)blockIdx.x * wpc + (threadIdx.x >> 5);
    const int T = a.M >> 4, Gr = a.K / (64 * G);
    const long long per = (long long)T * Gr, U = per * a.C;
    const long long ub = U * wi / Wt, ue = U * (wi + 1) / Wt;
    // PDL (no-ops without the launch attribute): let the next kernel launch now; stream this kernel's first two
    // units of weights, and wait for the previous kernel only before the activations are read (lab/graph).
    asm volatile("griddepcontrol.launch_dependents;");
    if (ub >= ue) return;
    const size_t rs = (size_t)a.K * 2;   // K0 row stride in bytes
    auto mat = [&](int c) { return a.base + (size_t)(a.idx ? __ldg(a.idx + c) : c) * a.mat_stride; };
    Pos p;
    p.c = (int)(ub / per);
    {
        const int rem = (int)(ub - (long long)p.c * per);
        p.tile = rem / Gr;
        p.grp = rem - p.tile * Gr;
    }
    p.m = mat(p.c);
    auto adv = [&](Pos& q) {
        if (++q.grp == Gr) {
            q.grp = 0;
            if (++q.tile == T) {
                q.tile = 0;
                if (++q.c < a.C) q.m = mat(q.c);
            }
        }
    };
    auto load = [&](Unit<KIND, G>& u, const Pos& q) {
        if constexpr (KIND == K0) {
            const uint8_t* ra = q.m + ((size_t)q.tile * 16 + g) * rs + (size_t)q.grp * G * 128 + 32 * t;
            const uint8_t* rb = ra + 8 * rs;
#pragma unroll
            for (int j = 0; j < G; ++j) {
                u.w[4 * j] = ldw<LD>(ra + 128 * j);
                u.w[4 * j + 1] = ldw<LD>(ra + 128 * j + 16);
                u.w[4 * j + 2] = ldw<LD>(rb + 128 * j);
                u.w[4 * j + 3] = ldw<LD>(rb + 128 * j + 16);
            }
        } else {
            const uint8_t* b = q.m + ((size_t)q.tile * Gr + q.grp) * (576 * G);
#pragma unroll
            for (int j = 0; j < G; ++j) u.w[j] = ldw<LD>(b + 512 * j + 16 * lane);
            if constexpr (KIND == K1) {
                u.w[G] = ldw<LD>(b + 512 * G + 16 * ((g * 2 + (t & 1)) * (G / 4) + (G == 8 ? t >> 1 : 0)));
            } else {
#pragma unroll
                for (int h = 0; h < G / 4; ++h) u.w[G + h] = ldw<LD>(b + 512 * G + (g * 2 + (t >> 1)) * 4 * G + 16 * h);
            }
        }
    };

    float d[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) d[n][i] = 0.f;

    auto flush = [&](const Pos& q, long long ui) {
        const long long t0 = ui - q.grp;
        const bool full = t0 >= ub && t0 + Gr - 1 < ue;
        float* y = a.y + (size_t)q.c * a.N * a.M;
        const int r0 = q.tile * 16;
        auto out = [&](float* o, float v) {
            if (full) *o = v;
            else atomicAdd(o, v);
        };
        if constexpr (KIND == K3F) {
#pragma unroll
            for (int n = 0; n < NT; ++n)
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    float v = d[n][i];
                    v += __shfl_xor_sync(0xffffffffu, v, 1);
                    v += __shfl_xor_sync(0xffffffffu, v, 2);
                    d[n][i] = v;
                }
            if (t == 0)
#pragma unroll
                for (int n = 0; n < NT; ++n)
                    if (n < a.N) {
                        out(y + (size_t)n * a.M + r0 + g, d[n][0] * a.gw);
                        out(y + (size_t)n * a.M + r0 + g + 8, d[n][1] * a.gw);
                    }
        } else {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int row = r0 + g + 8 * (i >> 1), col = 8 * nt + 2 * t + (i & 1);
                    if (col < a.N) {
                        float v = d[nt][i] * a.gw;
                        if constexpr (KIND == K1) v *= __ldg(a.gx + col);
                        out(y + (size_t)col * a.M + row, v);
                    }
                }
        }
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) d[n][i] = 0.f;
    };

    auto work = [&](const Unit<KIND, G>& u, const Pos& q, long long ui) {
        if constexpr (KIND == K1) {
            const uint4* X = (const uint4*)a.x;
            sfor<G>([&](auto J) {
                constexpr int j = decltype(J)::value;
                const uint32_t A[4] = {u.w[j].x, u.w[j].y, u.w[j].z, u.w[j].w};
                const uint32_t sfa = comp<j % 4>(u.w[G]);
                const size_t s = (size_t)q.grp * G + j;
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const uint4 xb = __ldg(X + (s * NT + nt) * 32 + lane);
                    const uint32_t B[2] = {xb.x, xb.y};
                    mma_nvf4<(G == 8 ? j / 4 : 0), 0>(d[nt], A, B, sfa, xb.z);
                }
            });
        } else if constexpr (KIND == K3) {
            const __half* X = (const __half*)a.x;
            sfor<G>([&](auto J) {
                constexpr int j = decltype(J)::value;
                const uint32_t s4 = comp<j % 4>(u.w[G + j / 4]);
                const uint32_t c01 = e4m3x2_to_f16x2(s4), c23 = e4m3x2_to_f16x2(s4 >> 16);
                const uint32_t sc[4] = {__byte_perm(c01, 0, 0x1010), __byte_perm(c23, 0, 0x1010),
                                        __byte_perm(c01, 0, 0x3232), __byte_perm(c23, 0, 0x3232)};
                const uint32_t wv[4] = {u.w[j].x, u.w[j].y, u.w[j].z, u.w[j].w};
                uint32_t h[4][4];
#pragma unroll
                for (int jj = 0; jj < 4; ++jj)
#pragma unroll
                    for (int pp = 0; pp < 4; ++pp) h[jj][pp] = hmul2(e2m1x2_to_f16x2(wv[jj] >> (8 * pp)), sc[jj]);
                const size_t k0 = ((size_t)q.grp * G + j) * 64 + 8 * t;
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const __half* xr = X + (size_t)(g + 8 * nt) * a.K + k0;
                    const uint4 qv = __ldg((const uint4*)xr), rv = __ldg((const uint4*)(xr + 32));
                    const uint32_t xb[4][2] = {{qv.x, qv.y}, {qv.z, qv.w}, {rv.x, rv.y}, {rv.z, rv.w}};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int wr = i < 2 ? 0 : 2, pp = 2 * (i & 1);
                        const uint32_t A[4] = {h[wr][pp], h[wr + 1][pp], h[wr][pp + 1], h[wr + 1][pp + 1]};
                        const uint32_t B[2] = {xb[i][0], xb[i][1]};
                        mma_f16(d[nt], A, B);
                    }
                }
            });
        } else if constexpr (KIND == K0) {
            const __nv_bfloat16* X = (const __nv_bfloat16*)a.x;
            sfor<G>([&](auto J) {
                constexpr int j = decltype(J)::value;
                const uint32_t wa[8] = {u.w[4 * j].x,     u.w[4 * j].y,     u.w[4 * j].z,     u.w[4 * j].w,
                                        u.w[4 * j + 1].x, u.w[4 * j + 1].y, u.w[4 * j + 1].z, u.w[4 * j + 1].w};
                const uint32_t wb[8] = {u.w[4 * j + 2].x, u.w[4 * j + 2].y, u.w[4 * j + 2].z, u.w[4 * j + 2].w,
                                        u.w[4 * j + 3].x, u.w[4 * j + 3].y, u.w[4 * j + 3].z, u.w[4 * j + 3].w};
                const size_t k0 = ((size_t)q.grp * G + j) * 64 + 16 * t;
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const __nv_bfloat16* xr = X + (size_t)(g + 8 * nt) * a.K + k0;
                    const uint4 xa = __ldg((const uint4*)xr), xc = __ldg((const uint4*)(xr + 8));
                    const uint32_t xw[8] = {xa.x, xa.y, xa.z, xa.w, xc.x, xc.y, xc.z, xc.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t A[4] = {wa[2 * i], wb[2 * i], wa[2 * i + 1], wb[2 * i + 1]};
                        const uint32_t B[2] = {xw[2 * i], xw[2 * i + 1]};
                        mma_bf16(d[nt], A, B);
                    }
                }
            });
        } else {   // K3F: plain FMA, lane (g, t) sums rows g and g+8 over K 8t..8t+7 and 32+8t..39+8t of each step
            const float* X = (const float*)a.x;
            sfor<G>([&](auto J) {
                constexpr int j = decltype(J)::value;
                const uint32_t s4 = comp<j % 4>(u.w[G + j / 4]);
                const uint32_t c01 = e4m3x2_to_f16x2(s4), c23 = e4m3x2_to_f16x2(s4 >> 16);
                const float2 sg = __half22float2(*(const __half2*)&c01), s8 = __half22float2(*(const __half2*)&c23);
                const uint32_t wv[4] = {u.w[j].x, u.w[j].y, u.w[j].z, u.w[j].w};
                float wf[4][8];
#pragma unroll
                for (int jj = 0; jj < 4; ++jj)
#pragma unroll
                    for (int pp = 0; pp < 4; ++pp) {
                        const uint32_t hv = e2m1x2_to_f16x2(wv[jj] >> (8 * pp));
                        const float2 f = __half22float2(*(const __half2*)&hv);
                        wf[jj][2 * pp] = f.x;
                        wf[jj][2 * pp + 1] = f.y;
                    }
                const size_t k0 = ((size_t)q.grp * G + j) * 64 + 8 * t;
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const float4* xr = (const float4*)(X + (size_t)n * a.K + k0);
                    const float4 x0 = __ldg(xr), x1 = __ldg(xr + 1), x2 = __ldg(xr + 8), x3 = __ldg(xr + 9);
                    const float xq[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                    const float xs[8] = {x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w};
                    float pr[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        pr[0] = fmaf(wf[0][e], xq[e], pr[0]);
                        pr[1] = fmaf(wf[1][e], xq[e], pr[1]);
                        pr[2] = fmaf(wf[2][e], xs[e], pr[2]);
                        pr[3] = fmaf(wf[3][e], xs[e], pr[3]);
                    }
                    d[n][0] = fmaf(pr[0], sg.x, fmaf(pr[2], sg.y, d[n][0]));
                    d[n][1] = fmaf(pr[1], s8.x, fmaf(pr[3], s8.y, d[n][1]));
                }
            });
        }
        if (q.grp == Gr - 1 || ui + 1 == ue) flush(q, ui);
    };

    // Two units in registers: the next unit's loads are in flight while the current one is computed.
    Unit<KIND, G> A, B;
    load(A, p);
    long long u = ub;
    bool waited = false;
    for (;;) {
        Pos q = p;
        adv(q);
        const bool more = u + 1 < ue;
        if (more) load(B, q);
        if (!waited) {
            asm volatile("griddepcontrol.wait;" ::: "memory");
            waited = true;
        }
        work(A, p, u);
        if (!more) break;
        ++u;
        p = q;
        adv(q);
        const bool more2 = u + 1 < ue;
        if (more2) load(A, q);
        work(B, p, u);
        if (!more2) break;
        ++u;
        p = q;
    }
}

// A second ceiling: one call reads one matrix and computes nothing, with the gemv's work split (contiguous range
// per warp, 512-byte rows of 16 bytes per lane, 8 loads in flight) and its PDL pattern (first loads before the wait).
__global__ void __launch_bounds__(256) read_chunks(const uint8_t* base, size_t bytes, unsigned* out) {
    asm volatile("griddepcontrol.launch_dependents;");
    const int lane = threadIdx.x & 31, wpc = blockDim.x >> 5;
    const long long Wt = (long long)gridDim.x * wpc, wi = (long long)blockIdx.x * wpc + (threadIdx.x >> 5);
    const long long R = (long long)(bytes / 512), rb = R * wi / Wt, re = R * (wi + 1) / Wt;
    unsigned acc = 0;
    bool waited = false;
    for (long long r = rb; r < re; r += 8) {
        uint4 v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (r + i < re) v[i] = ldw<0>(base + (size_t)(r + i) * 512 + 16 * lane);
            else v[i] = make_uint4(0, 0, 0, 0);
        if (!waited) {
            asm volatile("griddepcontrol.wait;" ::: "memory");
            waited = true;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) acc ^= v[i].x ^ v[i].w;
    }
    if (acc == 0x9E3779B9u) out[0] = acc;
}

// Activations to NVFP4 (K1): per token g = amax / (6 * 448), per 16 values the UE4M3 scale RN(blockmax / (6 g)),
// codes RN(x / (scale g)), saturating. Output in fragment order: entry (step s, n-tile nt, lane 4 gg + t) is 16 bytes
// {b0, b1, scale word of token 8 nt + gg for step s, 0}. One block per token.
__device__ __forceinline__ uint32_t f32x2_to_e2m1x2(float hi, float lo) {
    uint32_t d;
    asm("{ .reg .b8 q; .reg .b16 h; cvt.rn.satfinite.e2m1x2.f32 q, %1, %2; mov.b16 h, {q, 0}; cvt.u32.u16 %0, h; }"
        : "=r"(d)
        : "f"(hi), "f"(lo));
    return d;
}

__device__ __forceinline__ uint32_t f32_to_e4m3(float v) {
    uint16_t h;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h) : "f"(0.f), "f"(v));
    return h & 0xFFu;
}

__global__ void quant_x(const __half* x, int K, int NT, uint8_t* Xf, float* gx) {
    // one pass: thread b holds block b (16 values) in registers; blockDim.x = K / 16
    const int n = blockIdx.x, b = threadIdx.x;
    const __half* xr = x + (size_t)n * K;
    asm volatile("griddepcontrol.launch_dependents;");
    asm volatile("griddepcontrol.wait;" ::: "memory");   // x comes from the previous kernel
    float v[16], bm = 0.f;
    {
        const uint4 r0 = *(const uint4*)(xr + 16 * b), r1 = *(const uint4*)(xr + 16 * b + 8);
        const uint32_t hw[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 f = __half22float2(*(const __half2*)&hw[i]);
            v[2 * i] = f.x;
            v[2 * i + 1] = f.y;
        }
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) bm = fmaxf(bm, fabsf(v[i]));
    float m = bm;
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    __shared__ float red[32];
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    m = 0.f;
    for (int i = 0; i < (int)(blockDim.x >> 5); ++i) m = fmaxf(m, red[i]);
    const float gs = m > 0.f ? m / (6.f * 448.f) : 1.f;
    if (threadIdx.x == 0) gx[n] = gs;
    const int nt = n >> 3, gg = n & 7;
    {
        const uint32_t sb = f32_to_e4m3(bm / (6.f * gs));
        const uint32_t sh = e4m3x2_to_f16x2(sb);
        const float sq = __half2float(*(const __half*)&sh);
        uint32_t w0 = 0, w1 = 0;
        if (sq > 0.f) {
            const float inv = 1.f / (sq * gs);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                w0 |= f32x2_to_e2m1x2(v[2 * i + 1] * inv, v[2 * i] * inv) << (8 * i);
                w1 |= f32x2_to_e2m1x2(v[8 + 2 * i + 1] * inv, v[8 + 2 * i] * inv) << (8 * i);
            }
        }
        const int s = b >> 2, j = b & 3, t0 = 2 * (j & 1);
        uint8_t* e = Xf + (((size_t)s * NT + nt) * 32 + gg * 4) * 16;
        uint32_t* c0 = (uint32_t*)(e + 16 * t0) + (j >> 1);
        uint32_t* c1 = (uint32_t*)(e + 16 * (t0 + 1)) + (j >> 1);
        *c0 = w0;
        *c1 = w1;
#pragma unroll
        for (int tt = 0; tt < 4; ++tt) e[16 * tt + 8 + j] = (uint8_t)sb;
    }
}

// ------------------------------------------------------------------------------------------------ host side
struct Rng {
    uint64_t s;
    uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    double uni() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }
    double gauss() {
        const double u1 = uni() + 1e-300, u2 = uni();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
};

const double kE2M1[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
double e2m1v(int nib) { return (nib & 8 ? -1.0 : 1.0) * kE2M1[nib & 7]; }
double e4m3v(int b) {
    const int e = (b >> 3) & 15, m = b & 7;
    return e == 0 ? m * std::ldexp(1.0, -9) : (1.0 + m / 8.0) * std::ldexp(1.0, e - 7);
}
double bf16v(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
double f16v(uint16_t h) {
    const int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
    const double v = e == 0 ? m * std::ldexp(1.0, -24) : (1.0 + m / 1024.0) * std::ldexp(1.0, e - 15);
    return s ? -v : v;
}
// Round to nearest, ties to the even code; saturate. Codes are monotonic in value, so a scan finds the nearest.
int e4m3_rn(float s) {
    if (!(s > 0.f)) return 0;
    if (s >= 448.f) return 0x7E;
    int best = 0;
    double bd = 1e300;
    for (int b = 0; b <= 0x7E; ++b) {
        const double dd = std::fabs(e4m3v(b) - (double)s);
        if (dd < bd || (dd == bd && (b & 1) == 0)) bd = dd, best = b;
    }
    return best;
}
int e2m1_rn(float v) {
    const int sg = std::signbit(v) ? 8 : 0;
    const double a = std::fabs((double)v);
    if (a >= 6.0) return sg | 7;
    int best = 0;
    double bd = 1e300;
    for (int c = 0; c < 8; ++c) {
        const double dd = std::fabs(kE2M1[c] - a);
        if (dd < bd || (dd == bd && (c & 1) == 0)) bd = dd, best = c;
    }
    return sg | best;
}

struct Shape {
    const char* name;
    int M, K, experts;
};
const Shape kShapes[] = {{"8192x2048", 8192, 2048, 0},  {"2048x4096", 2048, 4096, 0},
                         {"4096x2048", 4096, 2048, 0},  {"512x2048", 512, 2048, 0},
                         {"248320x2048", 248320, 2048, 0}, {"moe8x512x2048", 512, 2048, 8}};

struct Cfg {
    int cps, wpc, G, ld;
};

int g_sms = 48;
int g_fail = 0;

// ---- launch dispatch
template <int KIND, int NT, int G>
void launch3(dim3 grid, int block, const Args& a, cudaStream_t s, int ld) {
    if (ld == 0) gemv<KIND, NT, G, 0><<<grid, block, 0, s>>>(a);
    else if (ld == 1) gemv<KIND, NT, G, 1><<<grid, block, 0, s>>>(a);
    else gemv<KIND, NT, G, 2><<<grid, block, 0, s>>>(a);
}
template <int KIND, int NT>
void launch2(int G, dim3 grid, int block, const Args& a, cudaStream_t s, int ld) {
    if constexpr (KIND == K0) {
        if (G == 1) launch3<KIND, NT, 1>(grid, block, a, s, ld);
        else launch3<KIND, NT, 2>(grid, block, a, s, ld);
    } else {
        if (G == 4) launch3<KIND, NT, 4>(grid, block, a, s, ld);
        else launch3<KIND, NT, 8>(grid, block, a, s, ld);
    }
}
template <int KIND>
void launch1(int NT, int G, dim3 grid, int block, const Args& a, cudaStream_t s, int ld) {
    if (NT == 1) launch2<KIND, 1>(G, grid, block, a, s, ld);
    else launch2<KIND, 2>(G, grid, block, a, s, ld);
}
const void* kernel_ptr(int kind, int NT, int G, int ld);

// The same launch with programmatic dependent launch allowed (the kernel overlaps the previous one's tail).
void launch_pdl(const void* f, dim3 grid, int block, void** args, cudaStream_t s) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(block);
    cfg.stream = s;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    CK(cudaLaunchKernelExC(&cfg, f, args));
}

void launch(int kind, int NT, const Cfg& c, const Args& a, cudaStream_t s) {
    const dim3 grid(g_sms * c.cps);
    const int block = 32 * c.wpc;
    switch (kind) {
    case K1: launch1<K1>(NT, c.G, grid, block, a, s, c.ld); break;
    case K3: launch1<K3>(NT, c.G, grid, block, a, s, c.ld); break;
    case K0: launch1<K0>(NT, c.G, grid, block, a, s, c.ld); break;
    default: launch1<K3F>(NT, c.G, grid, block, a, s, c.ld); break;
    }
}
template <int KIND, int NT, int G>
const void* fptr(int ld) {
    return ld == 0 ? (const void*)gemv<KIND, NT, G, 0> : ld == 1 ? (const void*)gemv<KIND, NT, G, 1> : (const void*)gemv<KIND, NT, G, 2>;
}
const void* kernel_ptr(int kind, int NT, int G, int ld) {
#define FP(K)                                                                                                        \
    if (kind == K) {                                                                                                 \
        if constexpr (K == K0) return NT == 1 ? (G == 1 ? fptr<K, 1, 1>(ld) : fptr<K, 1, 2>(ld))                     \
                                              : (G == 1 ? fptr<K, 2, 1>(ld) : fptr<K, 2, 2>(ld));                    \
        else return NT == 1 ? (G == 4 ? fptr<K, 1, 4>(ld) : fptr<K, 1, 8>(ld))                                       \
                            : (G == 4 ? fptr<K, 2, 4>(ld) : fptr<K, 2, 8>(ld));                                      \
    }
    FP(K1) FP(K3) FP(K0) FP(K3F)
#undef FP
    return nullptr;
}

// ---- host copies of the weights (one or more distinct base matrices) and CPU references
struct Base {
    std::vector<uint8_t> codes, scales;   // FP4: [M][K/2], [M][K/16]
    std::vector<uint16_t> w16;            // K0: bf16 [M][K]
};

struct Problem {
    int kind, M, K, experts;
    int P = 0, B = 1;   // matrices in the pool, distinct base contents (matrix p: base p % B, sign flipped if (p/B) odd)
    size_t matbytes = 0;
    std::vector<Base> base;
    std::vector<int> rows;   // rows checked against the CPU
    // CPU references per base for the 16 tokens: exact (A16 / bf16) and, for K1, with the quantised activations
    std::vector<std::vector<double>> ref, sab, refq, sabq;
};

std::vector<uint8_t> build_layout(const Problem& pr, int b, bool neg, int G) {
    const Base& bs = pr.base[b];
    const int M = pr.M, K = pr.K;
    std::vector<uint8_t> out(pr.matbytes);
    if (pr.kind == K0) {
        const uint16_t f = neg ? 0x8000 : 0;
        uint16_t* o = (uint16_t*)out.data();
        for (size_t i = 0; i < (size_t)M * K; ++i) o[i] = bs.w16[i] ^ f;
        return out;
    }
    const uint8_t fx = neg ? 0x88 : 0;
    const int KB = K / 2, KS = K / 16, Gr = K / (64 * G), T = M / 16;
    for (int tile = 0; tile < T; ++tile)
        for (int grp = 0; grp < Gr; ++grp) {
            uint8_t* u = out.data() + ((size_t)tile * Gr + grp) * (576 * G);
            const int r0 = tile * 16;
            for (int j = 0; j < G; ++j) {
                const int s = grp * G + j;
                for (int l = 0; l < 32; ++l) {
                    const int g = l >> 2, t = l & 3;
                    const uint8_t* ra = bs.codes.data() + (size_t)(r0 + g) * KB + 32 * s;
                    const uint8_t* rb = ra + 8 * (size_t)KB;
                    uint8_t* o = u + 512 * j + 16 * l;
                    for (int i = 0; i < 4; ++i) {
                        o[i] = ra[4 * t + i] ^ fx;
                        o[4 + i] = rb[4 * t + i] ^ fx;
                        o[8 + i] = ra[16 + 4 * t + i] ^ fx;
                        o[12 + i] = rb[16 + 4 * t + i] ^ fx;
                    }
                }
            }
            uint8_t* sc = u + 512 * G;
            if (pr.kind == K1) {
                // entry (g, row half tt, step half hh): the 16 stored scale bytes of row r0+g+8tt for steps
                // grp*G + 4hh .. +3. Lane (g, t) loads the entry of tt = t & 1, hh = t >> 1 (G = 8) or hh = 0 (G = 4).
                for (int g = 0; g < 8; ++g)
                    for (int tt = 0; tt < 2; ++tt)
                        for (int hh = 0; hh < G / 4; ++hh) {
                            const int e = (g * 2 + tt) * (G / 4) + hh;
                            const uint8_t* srow = bs.scales.data() + (size_t)(r0 + g + 8 * tt) * KS + 4 * (grp * G + 4 * hh);
                            std::memcpy(sc + 16 * e, srow, 16);
                        }
            } else {
                // entry (g, lo): per step j the word {row g block lo, row g block lo+2, row g+8 block lo, ... lo+2}
                for (int g = 0; g < 8; ++g)
                    for (int lo = 0; lo < 2; ++lo)
                        for (int j = 0; j < G; ++j) {
                            const int s = grp * G + j;
                            const uint8_t* sa = bs.scales.data() + (size_t)(r0 + g) * KS + 4 * s;
                            const uint8_t* sb = sa + 8 * (size_t)KS;
                            uint8_t* o = sc + (g * 2 + lo) * 4 * G + 4 * j;
                            o[0] = sa[lo], o[1] = sa[lo + 2], o[2] = sb[lo], o[3] = sb[lo + 2];
                        }
            }
        }
    return out;
}

constexpr int kTok = 16;
constexpr float kGw = 1.7e-3f;

struct Acts {
    std::vector<uint16_t> x16;    // f16 [16][K], Gaussian
    std::vector<uint16_t> xb16;   // bf16 [16][K], the same values rounded to bf16
    std::vector<float> xf;        // f32 of x16
    std::vector<uint8_t> qcode;   // K1 CPU quantisation: codes [16][K] (one per byte), scale bytes [16][K/16], gx
    std::vector<uint8_t> qscale;
    std::vector<float> qgx;
};

Acts make_acts(int K) {
    Acts a;
    Rng r{0x1234567ull};
    a.x16.resize((size_t)kTok * K);
    a.xb16.resize((size_t)kTok * K);
    a.xf.resize((size_t)kTok * K);
    for (size_t i = 0; i < a.x16.size(); ++i) {
        const float v = (float)r.gauss();
        const __half h = __float2half_rn(v);
        std::memcpy(&a.x16[i], &h, 2);
        a.xf[i] = (float)f16v(a.x16[i]);
        const __nv_bfloat16 bb = __float2bfloat16_rn(a.xf[i]);
        std::memcpy(&a.xb16[i], &bb, 2);
    }
    // the CPU twin of quant_x, same float operations in the same order
    a.qcode.resize((size_t)kTok * K);
    a.qscale.resize((size_t)kTok * K / 16);
    a.qgx.resize(kTok);
    for (int n = 0; n < kTok; ++n) {
        const float* xr = a.xf.data() + (size_t)n * K;
        float m = 0.f;
        for (int k = 0; k < K; ++k) m = std::max(m, std::fabs(xr[k]));
        const float gs = m > 0.f ? m / (6.f * 448.f) : 1.f;
        a.qgx[n] = gs;
        for (int b = 0; b < K / 16; ++b) {
            float bm = 0.f;
            for (int i = 0; i < 16; ++i) bm = std::max(bm, std::fabs(xr[16 * b + i]));
            const int sb = e4m3_rn(bm / (6.f * gs));
            a.qscale[(size_t)n * K / 16 + b] = (uint8_t)sb;
            const float sq = (float)e4m3v(sb);
            for (int i = 0; i < 16; ++i) {
                int c = 0;
                if (sq > 0.f) {
                    const float inv = 1.f / (sq * gs);
                    c = e2m1_rn(xr[16 * b + i] * inv);
                }
                a.qcode[(size_t)n * K + 16 * b + i] = (uint8_t)c;
            }
        }
    }
    return a;
}

void make_problem(Problem& pr, const Acts& ac) {
    const int M = pr.M, K = pr.K;
    pr.matbytes = pr.kind == K0 ? (size_t)M * K * 2 : (size_t)M * K * 9 / 16;
    if (pr.experts) {
        pr.P = 4 * 256;   // four layers of 256 experts
        pr.B = 8;
    } else {
        pr.P = (int)std::max<size_t>(1, (512000000 + pr.matbytes - 1) / pr.matbytes);
        pr.B = 1;
    }
    pr.base.resize(pr.B);
    for (int b = 0; b < pr.B; ++b) {
        Rng r{0x9E3779B97F4A7C15ull ^ (uint64_t)(b * 7919 + 1)};
        Base& bs = pr.base[b];
        if (pr.kind == K0) {
            bs.w16.resize((size_t)M * K);
            for (auto& w : bs.w16) {
                const uint64_t v = r.next();
                // sign, exponent 2^-8 .. 2^-1, 7 random mantissa bits
                w = (uint16_t)(((v >> 63) << 15) | ((119 + (v >> 20) % 8) << 7) | (v & 127));
            }
        } else {
            bs.codes.resize((size_t)M * K / 2);
            bs.scales.resize((size_t)M * K / 16);
            size_t i = 0;
            for (; i + 8 <= bs.codes.size(); i += 8) {
                const uint64_t v = r.next();
                std::memcpy(&bs.codes[i], &v, 8);
            }
            for (auto& s : bs.scales) s = (uint8_t)(1 + (r.next() >> 33) % 126);   // every valid UE4M3, subnormals too
        }
    }
    // rows to check: all when the matrix has at most 128 tiles, else the first 4, the last 4 and 120 random tiles
    const int T = M / 16;
    std::vector<int> tiles;
    if (T <= 128)
        for (int t = 0; t < T; ++t) tiles.push_back(t);
    else {
        Rng r{777};
        for (int t = 0; t < 4; ++t) tiles.push_back(t), tiles.push_back(T - 1 - t);
        for (int i = 0; i < 120; ++i) tiles.push_back(4 + (int)((r.next() >> 20) % (uint64_t)(T - 8)));
    }
    for (int t : tiles)
        for (int i = 0; i < 16; ++i) pr.rows.push_back(16 * t + i);
    // CPU references for the sampled rows, all 16 tokens
    const size_t R = pr.rows.size();
    pr.ref.assign(pr.B, std::vector<double>(R * kTok));
    pr.sab.assign(pr.B, std::vector<double>(R * kTok));
    if (pr.kind == K1) {
        pr.refq.assign(pr.B, std::vector<double>(R * kTok));
        pr.sabq.assign(pr.B, std::vector<double>(R * kTok));
    }
    std::vector<double> wrow(K), xq((size_t)kTok * K);
    for (int n = 0; n < kTok; ++n)
        for (int k = 0; k < K; ++k)
            xq[(size_t)n * K + k] = e2m1v(ac.qcode[(size_t)n * K + k]) * e4m3v(ac.qscale[((size_t)n * K + k) / 16]) * ac.qgx[n];
    for (int b = 0; b < pr.B; ++b) {
        const Base& bs = pr.base[b];
        for (size_t ri = 0; ri < R; ++ri) {
            const int row = pr.rows[ri];
            if (pr.kind == K0)
                for (int k = 0; k < K; ++k) wrow[k] = bf16v(bs.w16[(size_t)row * K + k]);
            else
                for (int k = 0; k < K; ++k)
                    wrow[k] = e2m1v((bs.codes[(size_t)row * K / 2 + k / 2] >> (4 * (k & 1))) & 15) *
                              e4m3v(bs.scales[(size_t)row * K / 16 + k / 16]) * (double)kGw;
            for (int n = 0; n < kTok; ++n) {
                double s = 0, sa = 0;
                if (pr.kind == K0)
                    for (int k = 0; k < K; ++k) {
                        const double pp = wrow[k] * bf16v(ac.xb16[(size_t)n * K + k]);
                        s += pp, sa += std::fabs(pp);
                    }
                else
                    for (int k = 0; k < K; ++k) {
                        const double pp = wrow[k] * ac.xf[(size_t)n * K + k];
                        s += pp, sa += std::fabs(pp);
                    }
                pr.ref[b][ri * kTok + n] = s;
                pr.sab[b][ri * kTok + n] = sa;
                if (pr.kind == K1) {
                    double q = 0, qa = 0;
                    for (int k = 0; k < K; ++k) {
                        const double pp = wrow[k] * xq[(size_t)n * K + k];
                        q += pp, qa += std::fabs(pp);
                    }
                    pr.refq[b][ri * kTok + n] = q;
                    pr.sabq[b][ri * kTok + n] = qa;
                }
            }
        }
    }
}

struct ErrStat {
    int bad = 0, n = 0;
    double mx = 0, mxa16 = 0, suma16 = 0;
};

// Compares one matrix's output y ([N][M], host copy) with the CPU. The tolerance follows the number of chained
// truncating mma (lab/mma: <= 2 x 2^-24 of sum|p| each) plus a few f32 roundings for split tiles and the scales.
void check_mat(const Problem& pr, int p, const float* y, int N, ErrStat& st) {
    const int b = p % pr.B;
    const double sg = (p / pr.B) % 2 ? -1.0 : 1.0;
    const int K = pr.K;
    const double chain = pr.kind == K1 ? K / 64.0 : pr.kind == K3F ? K / 4.0 : K / 16.0;
    const double tol = 2.0 * (chain + 8) / 16777216.0;
    for (size_t ri = 0; ri < pr.rows.size(); ++ri)
        for (int n = 0; n < N; ++n) {
            const double v = y[(size_t)n * pr.M + pr.rows[ri]];
            const size_t i = ri * kTok + n;
            const double ref = pr.kind == K1 ? pr.refq[b][i] : pr.ref[b][i];
            const double sa = pr.kind == K1 ? pr.sabq[b][i] : pr.sab[b][i];
            const double e = std::fabs(v - sg * ref) / sa;
            st.mx = std::max(st.mx, e);
            ++st.n;
            if (!(e <= tol)) {
                if (st.bad < 4)
                    std::printf("  mismatch matrix %d row %d token %d: gpu %.9g cpu %.9g\n", p, pr.rows[ri], n, v, sg * ref);
                ++st.bad;
            }
            if (pr.kind == K1) {
                const double ea = std::fabs(v - sg * pr.ref[b][i]) / pr.sab[b][i];
                st.mxa16 = std::max(st.mxa16, ea);
                st.suma16 += ea;
            }
        }
}

// ---- device state for one problem
struct Dev {
    uint8_t* pool = nullptr;
    size_t poolbytes = 0;
    int layoutG = -1;
    void* x = nullptr;   // activations in the kernel's form
    float* gx = nullptr;
    __half* x16 = nullptr;
    float* y = nullptr;
    size_t ybytes = 0;
    int* idx = nullptr;   // experts: calls x 8 expert numbers
    unsigned* scratch = nullptr;
    double ceiling = 0;   // raw read GB/s, best, on this pool
};

void fill_pool(const Problem& pr, Dev& dv, int G) {
    const int G0 = pr.kind == K0 ? 0 : G;
    if (dv.layoutG == G0) return;
    const int distinct = std::min(pr.P, 2 * pr.B);
    for (int p = 0; p < distinct; ++p) {
        const std::vector<uint8_t> l = build_layout(pr, p % pr.B, (p / pr.B) % 2 == 1, G);
        CK(cudaMemcpy(dv.pool + (size_t)p * pr.matbytes, l.data(), pr.matbytes, cudaMemcpyHostToDevice));
    }
    for (int p = distinct; p < pr.P; ++p)
        CK(cudaMemcpy(dv.pool + (size_t)p * pr.matbytes, dv.pool + (size_t)(p % distinct) * pr.matbytes, pr.matbytes,
                      cudaMemcpyDeviceToDevice));
    CK(cudaDeviceSynchronize());
    dv.layoutG = G0;
}

void setup(Problem& pr, Dev& dv, const Acts& ac) {
    dv.poolbytes = (size_t)pr.P * pr.matbytes;
    CK(cudaMalloc(&dv.pool, dv.poolbytes));
    CK(cudaMalloc(&dv.scratch, 64));
    const int K = pr.K;
    CK(cudaMalloc(&dv.x16, (size_t)kTok * K * 2));
    CK(cudaMemcpy(dv.x16, ac.x16.data(), (size_t)kTok * K * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dv.gx, kTok * 4));
    const size_t xbytes = pr.kind == K1 ? (size_t)K / 64 * 2 * 32 * 16 : pr.kind == K3F ? (size_t)kTok * K * 4 : (size_t)kTok * K * 2;
    CK(cudaMalloc(&dv.x, xbytes));
    if (pr.kind == K3) CK(cudaMemcpy(dv.x, ac.x16.data(), xbytes, cudaMemcpyHostToDevice));
    if (pr.kind == K0) CK(cudaMemcpy(dv.x, ac.xb16.data(), xbytes, cudaMemcpyHostToDevice));
    if (pr.kind == K3F) CK(cudaMemcpy(dv.x, ac.xf.data(), xbytes, cudaMemcpyHostToDevice));
    const size_t flatC = pr.experts ? (size_t)pr.P : (size_t)pr.P;
    dv.ybytes = flatC * kTok * pr.M * 4;
    CK(cudaMalloc(&dv.y, dv.ybytes));
    if (pr.experts) {
        // call i uses layer i % 4 and eight experts of a random permutation of that layer: every expert once per pass
        const int calls = pr.P / 8;
        std::vector<int> idx(pr.P);
        Rng r{4242};
        std::vector<std::vector<int>> perm(4, std::vector<int>(256));
        for (int L = 0; L < 4; ++L) {
            for (int e = 0; e < 256; ++e) perm[L][e] = L * 256 + e;
            for (int e = 255; e > 0; --e) std::swap(perm[L][e], perm[L][(int)((r.next() >> 20) % (uint64_t)(e + 1))]);
        }
        for (int i = 0; i < calls; ++i)
            for (int e = 0; e < 8; ++e) idx[(size_t)i * 8 + e] = perm[i % 4][(i / 4) * 8 + e];
        CK(cudaMalloc(&dv.idx, pr.P * 4));
        CK(cudaMemcpy(dv.idx, idx.data(), pr.P * 4, cudaMemcpyHostToDevice));
    }
}

void teardown(Dev& dv) {
    for (void* p : {(void*)dv.pool, (void*)dv.scratch, (void*)dv.x16, (void*)dv.gx, (void*)dv.x, (void*)dv.y, (void*)dv.idx})
        if (p) CK(cudaFree(p));
    dv = Dev{};
}

int ntiles(int N) { return N > 8 ? 2 : 1; }

// K1: quantise on the GPU and compare with the CPU twin (decoded values; -0 counts as 0).
void quant_and_check(const Problem& pr, Dev& dv, const Acts& ac, int N) {
    const int K = pr.K, NT = ntiles(N);
    CK(cudaMemset(dv.x, 0, (size_t)K / 64 * NT * 32 * 16));
    quant_x<<<N, K / 16>>>(dv.x16, K, NT, (uint8_t*)dv.x, dv.gx);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<uint8_t> xf((size_t)K / 64 * NT * 32 * 16);
    std::vector<float> gx(N);
    CK(cudaMemcpy(xf.data(), dv.x, xf.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(gx.data(), dv.gx, N * 4, cudaMemcpyDeviceToHost));
    int bad = 0;
    for (int n = 0; n < N; ++n) {
        if (gx[n] != ac.qgx[n]) ++bad;
        const int nt = n >> 3, gg = n & 7;
        for (int k = 0; k < K; ++k) {
            const int s = k / 64, kk = k % 64, t = (kk % 32) / 8, half = kk / 32, i = kk % 8;
            const uint8_t* e = xf.data() + (((size_t)s * NT + nt) * 32 + gg * 4 + t) * 16;
            const int code = (e[4 * half + i / 2] >> (4 * (i & 1))) & 15;
            const int want = ac.qcode[(size_t)n * K + k];
            if (e2m1v(code) != e2m1v(want)) {
                if (bad < 4) std::printf("  quant code token %d k %d: gpu %d cpu %d\n", n, k, code, want);
                ++bad;
            }
            const int sb = e[8 + (kk / 16)];
            if (sb != ac.qscale[((size_t)n * K + k) / 16]) {
                if (bad < 4) std::printf("  quant scale token %d k %d: gpu %d cpu %d\n", n, k, sb, ac.qscale[((size_t)n * K + k) / 16]);
                ++bad;
            }
        }
    }
    std::printf("CHECK quant_x K=%d N=%d against the CPU: %s (%d differences)\n", K, N, bad ? "FAIL" : "ok", bad);
    if (bad) g_fail = 1;
}

Args make_args(const Problem& pr, const Dev& dv, int N, bool flat, int call) {
    Args a{};
    a.M = pr.M, a.K = pr.K, a.N = N;
    a.x = dv.x, a.gx = dv.gx, a.gw = pr.kind == K0 ? 1.f : kGw, a.y = dv.y;
    a.mat_stride = pr.matbytes;
    if (pr.experts) {
        a.base = dv.pool;
        a.idx = dv.idx + (flat ? 0 : (size_t)call * 8);
        a.C = flat ? pr.P : 8;
    } else {
        a.base = flat ? dv.pool : dv.pool + (size_t)call * pr.matbytes;
        a.idx = nullptr;
        a.C = flat ? pr.P : 1;
    }
    return a;
}

// Runs one call (or the flat launch) and checks matrices against the CPU. Returns false on a mismatch.
bool check_run(const Problem& pr, Dev& dv, int N, const Cfg& c, bool flat, ErrStat& st) {
    const int NT = pr.kind == K3F ? N : ntiles(N);
    std::vector<int> calls = flat ? std::vector<int>{0} : (pr.P > 1 ? std::vector<int>{0, 1} : std::vector<int>{0});
    std::vector<int> idx;
    if (pr.experts) {
        idx.resize(pr.P);
        CK(cudaMemcpy(idx.data(), dv.idx, pr.P * 4, cudaMemcpyDeviceToHost));
    }
    const int before = st.bad;
    for (int call : calls) {
        CK(cudaMemset(dv.y, 0, dv.ybytes));
        const Args a = make_args(pr, dv, N, flat, call);
        launch(pr.kind, NT, c, a, nullptr);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        // which outputs to check: (output slot c, matrix p)
        std::vector<std::pair<int, int>> outs;
        if (pr.experts) {
            if (flat) outs = {{0, idx[0]}, {pr.P - 1, idx[pr.P - 1]}, {pr.P / 2 + 3, idx[pr.P / 2 + 3]}};
            else
                for (int e = 0; e < 8; ++e) outs.push_back({e, idx[(size_t)call * 8 + e]});
        } else {
            if (flat) outs = {{0, 0}, {pr.P - 1, pr.P - 1}};
            else outs = {{0, call}};
        }
        std::vector<float> y((size_t)N * pr.M);
        for (auto [slot, p] : outs) {
            CK(cudaMemcpy(y.data(), dv.y + (size_t)slot * N * pr.M, y.size() * 4, cudaMemcpyDeviceToHost));
            check_mat(pr, p, y.data(), N, st);
        }
    }
    return st.bad == before;
}

// A PDL graph of all calls, each call writing its own output slot, run once; then calls 0, 1, middle and last
// are checked against the CPU. Proves that the chained, overlapping kernels still read and use every weight.
bool check_pdl_graph(const Problem& pr, Dev& dv, int N, const Cfg& c, ErrStat& st) {
    const int NT = pr.kind == K3F ? N : ntiles(N);
    const int calls = pr.experts ? pr.P / 8 : pr.P, per = pr.experts ? 8 : 1;
    std::vector<int> idx;
    if (pr.experts) {
        idx.resize(pr.P);
        CK(cudaMemcpy(idx.data(), dv.idx, pr.P * 4, cudaMemcpyDeviceToHost));
    }
    cudaStream_t cs;
    CK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
    CK(cudaMemset(dv.y, 0, dv.ybytes));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < calls; ++i) {
        Args a = make_args(pr, dv, N, false, i);
        a.y = dv.y + (size_t)i * per * N * pr.M;
        void* args[] = {(void*)&a};
        launch_pdl(kernel_ptr(pr.kind, NT, c.G, c.ld), dim3(g_sms * c.cps), 32 * c.wpc, args, cs);
    }
    CK(cudaStreamEndCapture(cs, &graph));
    CK(cudaGraphInstantiate(&exec, graph, 0));
    CK(cudaGraphLaunch(exec, cs));
    CK(cudaStreamSynchronize(cs));
    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(graph));
    CK(cudaStreamDestroy(cs));
    const int before = st.bad;
    std::vector<float> y((size_t)N * pr.M);
    for (int i : {0, std::min(1, calls - 1), calls / 2, calls - 1})
        for (int e = 0; e < per; ++e) {
            const int slot = i * per + e, mat = pr.experts ? idx[(size_t)slot] : i;
            CK(cudaMemcpy(y.data(), dv.y + (size_t)slot * N * pr.M, y.size() * 4, cudaMemcpyDeviceToHost));
            check_mat(pr, mat, y.data(), N, st);
        }
    return st.bad == before;
}

struct Meas {
    lab::Timing t;
    double bytes;
    int calls;
};

// Times the work of one pass over the pool: "graph" = one kernel per call captured in a CUDA graph (K1 with q: the
// activation quantisation before each call), "flat" = all matrices in one launch, "quant" = the quantisation alone.
Meas time_mode(const Problem& pr, Dev& dv, int N, const Cfg& c, const char* mode) {
    const int NT = pr.kind == K3F ? N : ntiles(N);
    const bool flat = std::strcmp(mode, "flat") == 0,
               withq = std::strcmp(mode, "graph+q") == 0 || std::strcmp(mode, "pdl+q") == 0,
               qonly = std::strcmp(mode, "quant") == 0, pdl = std::strncmp(mode, "pdl", 3) == 0,
               rd = std::strcmp(mode, "readpdl") == 0;
    const int calls = pr.experts ? pr.P / 8 : pr.P;
    cudaStream_t cs;
    CK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
    CK(cudaMemset(dv.y, 0, dv.ybytes));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
    if (flat) launch(pr.kind, NT, c, make_args(pr, dv, N, true, 0), cs);
    else
        for (int i = 0; i < calls; ++i) {
            if (withq || qonly) {
                if (pdl) {
                    const __half* px = dv.x16;
                    int K = pr.K;
                    uint8_t* pxf = (uint8_t*)dv.x;
                    float* pg = dv.gx;
                    void* args[] = {(void*)&px, (void*)&K, (void*)&NT, (void*)&pxf, (void*)&pg};
                    launch_pdl((const void*)quant_x, dim3(N), pr.K / 16, args, cs);
                } else quant_x<<<N, pr.K / 16, 0, cs>>>(dv.x16, pr.K, NT, (uint8_t*)dv.x, dv.gx);
            }
            if (qonly) continue;
            Args a = make_args(pr, dv, N, false, i);
            if (rd) {
                // the bytes this call's gemv reads: one matrix, or for experts the 8 picked (adjacent here)
                const uint8_t* pb = pr.experts ? dv.pool + (size_t)i * 8 * pr.matbytes : a.base;
                size_t nb = pr.experts ? 8 * pr.matbytes : pr.matbytes;
                unsigned* sc = dv.scratch;
                void* args[] = {(void*)&pb, (void*)&nb, (void*)&sc};
                launch_pdl((const void*)read_chunks, dim3(g_sms * c.cps), 32 * c.wpc, args, cs);
                continue;
            }
            if (pdl) {
                void* args[] = {(void*)&a};
                launch_pdl(kernel_ptr(pr.kind, NT, c.G, c.ld), dim3(g_sms * c.cps), 32 * c.wpc, args, cs);
            } else launch(pr.kind, NT, c, a, cs);
        }
    CK(cudaStreamEndCapture(cs, &graph));
    CK(cudaGraphInstantiate(&exec, graph, 0));
    Meas m;
    m.t = lab::time_gpu([&] { CK(cudaGraphLaunch(exec, nullptr)); });
    m.bytes = qonly ? 0 : (double)pr.P * pr.matbytes;
    m.calls = calls;
    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(graph));
    CK(cudaStreamDestroy(cs));
    return m;
}

void row(const Problem& pr, const char* shape, int N, const char* mode, const Cfg& c, const Meas& m, const Dev& dv) {
    char name[96];
    std::snprintf(name, sizeof name, "%s %s N%d %s c%dw%dG%dL%d", kKindName[pr.kind], shape, N, mode, c.cps, c.wpc, c.G, c.ld);
    if (m.bytes > 0) {
        lab::report(name, m.bytes, m.t);
        const double gb = m.bytes / m.t.best_ms / 1e6, gbm = m.bytes / m.t.median_ms / 1e6;
        std::printf("ROW %-4s %-14s N%-2d %-7s c%dw%dG%dL%d | %6.1f GB/s best %6.1f median | %5.1f %% of ceiling %5.1f | "
                    "%8.2f us/call best %8.2f median\n",
                    kKindName[pr.kind], shape, N, mode, c.cps, c.wpc, c.G, c.ld, gb, gbm, 100.0 * gb / dv.ceiling, dv.ceiling,
                    1000.0 * m.t.best_ms / m.calls, 1000.0 * m.t.median_ms / m.calls);
    } else {
        std::printf("ROW %-4s %-14s N%-2d %-7s | %8.2f us/call best %8.2f median\n", kKindName[pr.kind], shape, N, mode,
                    1000.0 * m.t.best_ms / m.calls, 1000.0 * m.t.median_ms / m.calls);
    }
    std::fflush(stdout);
}

// Best launch configurations found by `sweep` (see README); used by `run` when no configuration is given.
// {cps, wpc, G}: CTAs per SM, warps per CTA, steps (FP4) or 64-value chunks (K0) per unit. Index: kernel, shape (order of
// kShapes), n-tile class (K3F: N = 1 / 2; others: N <= 8 / N = 16). Plain graph, from `sweep ... graph` on 2026-12-08.
const int kCfgGraph[4][6][2][3] = {
    {{{12, 4, 8}, {12, 8, 4}}, {{6, 8, 4}, {6, 8, 4}}, {{6, 8, 4}, {24, 4, 4}}, {{4, 4, 4}, {8, 2, 4}}, {{1, 8, 4}, {24, 4, 8}}, {{6, 8, 4}, {8, 8, 4}}},
    {{{12, 8, 4}, {24, 4, 4}}, {{16, 4, 4}, {24, 4, 4}}, {{16, 4, 4}, {24, 4, 4}}, {{4, 4, 4}, {2, 4, 4}}, {{12, 8, 8}, {2, 2, 4}}, {{16, 4, 4}, {24, 4, 4}}},
    {{{12, 8, 2}, {24, 4, 2}}, {{12, 8, 2}, {24, 4, 2}}, {{24, 4, 2}, {24, 4, 1}}, {{24, 2, 1}, {24, 4, 1}}, {{1, 4, 2}, {1, 2, 2}}, {{24, 4, 2}, {12, 8, 2}}},
    {{{24, 4, 4}, {24, 4, 4}}, {{24, 2, 4}, {24, 4, 4}}, {{24, 2, 4}, {24, 4, 4}}, {{4, 4, 4}, {4, 4, 4}}, {{12, 4, 8}, {16, 4, 8}}, {{24, 2, 4}, {24, 4, 4}}}};
// The same for graphs with programmatic dependent launch, from `sweep ... pdl`.
const int kCfgPdl[4][6][2][3] = {
    {{{8, 8, 4}, {24, 2, 4}}, {{16, 2, 4}, {6, 2, 4}}, {{6, 4, 8}, {12, 2, 4}}, {{1, 4, 4}, {8, 2, 4}}, {{6, 8, 8}, {1, 8, 8}}, {{16, 2, 4}, {6, 2, 4}}},
    {{{12, 4, 8}, {12, 4, 8}}, {{2, 8, 4}, {24, 4, 4}}, {{8, 2, 8}, {4, 4, 4}}, {{2, 2, 4}, {4, 2, 4}}, {{4, 4, 8}, {4, 8, 8}}, {{6, 4, 8}, {8, 2, 4}}},
    {{{24, 4, 2}, {24, 4, 2}}, {{24, 4, 2}, {12, 8, 1}}, {{24, 4, 2}, {24, 4, 1}}, {{6, 4, 2}, {24, 4, 2}}, {{1, 2, 2}, {1, 2, 2}}, {{24, 4, 2}, {12, 8, 2}}},
    {{{8, 8, 8}, {16, 2, 8}}, {{12, 4, 8}, {4, 8, 8}}, {{4, 8, 8}, {8, 2, 8}}, {{2, 2, 4}, {1, 2, 8}}, {{12, 8, 8}, {12, 8, 8}}, {{4, 8, 8}, {8, 2, 8}}}};

Cfg default_cfg(int kind, const Shape& s, int N, bool pdl) {
    const int si = (int)(&s - kShapes), nc = kind == K3F ? N - 1 : (N > 8 ? 1 : 0);
    const int* c = pdl ? kCfgPdl[kind][si][nc] : kCfgGraph[kind][si][nc];
    return {c[0], c[1], c[2], 0};
}

int kind_of(const char* s) {
    if (!std::strcmp(s, "k1")) return K1;
    if (!std::strcmp(s, "k3")) return K3;
    if (!std::strcmp(s, "k0")) return K0;
    if (!std::strcmp(s, "k3f")) return K3F;
    std::fprintf(stderr, "unknown kernel %s (k1 k3 k0 k3f)\n", s);
    std::exit(2);
}

std::vector<int> parse_list(const char* s) {
    std::vector<int> v;
    for (const char* p = s; *p;) {
        v.push_back(std::atoi(p));
        while (*p && *p != ',') ++p;
        if (*p == ',') ++p;
    }
    return v;
}

std::vector<const Shape*> shapes_of(const char* s) {
    std::vector<const Shape*> v;
    for (const Shape& sh : kShapes)
        if (!std::strcmp(s, "all") || !std::strcmp(s, sh.name)) v.push_back(&sh);
    if (v.empty()) {
        std::fprintf(stderr, "unknown shape %s\n", s);
        std::exit(2);
    }
    return v;
}

void print_regs(int kind, int NT, const Cfg& c) {
    cudaFuncAttributes fa;
    CK(cudaFuncGetAttributes(&fa, kernel_ptr(kind, NT, c.G, c.ld)));
    int occ = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernel_ptr(kind, NT, c.G, c.ld), 32 * c.wpc, 0));
    std::printf("INFO %s NT%d G%d L%d: %d registers, %d local bytes, %d CTAs of %d warps fit per SM\n", kKindName[kind], NT,
                c.G, c.ld, fa.numRegs, (int)fa.localSizeBytes, occ, c.wpc);
}

}   // namespace

// usage:
//   lab_stream run   <k1|k3|k0|k3f> <shape|all> <N list, e.g. 1,2,4,8,16> [cps wpc G ld]   (ld 0: .nc.L1::no_allocate, 1: .cs, 2: .nc)
//   lab_stream sweep <k1|k3|k0|k3f> <shape> <N list> [graph|pdl|flat|readpdl]   (default graph)
// shapes: 8192x2048 2048x4096 4096x2048 512x2048 248320x2048 moe8x512x2048
int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: lab_stream run|sweep <k1|k3|k0|k3f> <shape|all> <N,N,..> [cps wpc G ld | graph|flat]\n");
        return 2;
    }
    CK(cudaDeviceGetAttribute(&g_sms, cudaDevAttrMultiProcessorCount, 0));
    const bool sweep = !std::strcmp(argv[1], "sweep");
    const int kind = kind_of(argv[2]);
    const std::vector<const Shape*> shapes = shapes_of(argv[3]);
    const std::vector<int> Ns = parse_list(argv[4]);
    for (const Shape* sh : shapes) {
        const Acts ac = make_acts(sh->K);
        Problem pr;
        pr.kind = kind, pr.M = sh->M, pr.K = sh->K, pr.experts = sh->experts;
        make_problem(pr, ac);
        Dev dv;
        setup(pr, dv, ac);
        std::printf("SHAPE %s %s: %d matrices of %.3f MB in the pool (%.1f MB), %d per call\n", kKindName[kind], sh->name,
                    pr.P, pr.matbytes / 1e6, dv.poolbytes / 1e6, pr.experts ? 8 : 1);
        bool ceiling_done = false;
        for (int N : Ns) {
            if (kind == K3F && N > 2) continue;
            const int NT = kind == K3F ? N : ntiles(N);
            if (kind == K1) quant_and_check(pr, dv, ac, N);
            std::vector<Cfg> cfgs;
            std::vector<int> role;   // run: 0 = plain-graph rows, 1 = PDL and flat rows, 2 = all rows
            if (!sweep) {
                if (argc >= 9) {
                    cfgs.push_back({std::atoi(argv[5]), std::atoi(argv[6]), std::atoi(argv[7]), std::atoi(argv[8])});
                    role.push_back(2);
                } else {
                    cfgs.push_back(default_cfg(kind, *sh, N, false));
                    cfgs.push_back(default_cfg(kind, *sh, N, true));
                    role = {0, 1};
                }
            } else {
                const int Gs[2] = {kind == K0 ? 1 : 4, kind == K0 ? 2 : 8};
                for (int G : Gs)
                    for (int wpc : {2, 4, 8})
                        for (int cps : {1, 2, 4, 6, 8, 12, 16, 24})
                            if (cps * wpc <= 96) cfgs.push_back({cps, wpc, G, 0});
            }
            const char* smode = argc >= 6 && sweep ? argv[5] : "graph";
            int lastG = -1;
            double bestgb = 0;
            Cfg best{};
            for (size_t ci = 0; ci < cfgs.size(); ++ci) {
                const Cfg& c = cfgs[ci];
                const int rl = sweep ? 2 : role[ci];
                fill_pool(pr, dv, c.G);
                if (!ceiling_done) {
                    dv.ceiling = (double)dv.poolbytes / lab::raw_read(dv.pool, dv.poolbytes, dv.scratch).best_ms / 1e6;
                    ceiling_done = true;
                }
                if (c.G != lastG) print_regs(kind, NT, c);
                // every configuration is proven before it is timed
                ErrStat st;
                const bool ok = check_run(pr, dv, N, c, false, st) &&
                                (sweep || (check_run(pr, dv, N, c, true, st) && check_pdl_graph(pr, dv, N, c, st)));
                if (c.G != lastG || !ok) {
                    std::printf("CHECK %s %s N%d c%dw%dG%dL%d against the CPU (%d outputs): %s (%d bad, max %.3g sum|p|)", kKindName[kind],
                                sh->name, N, c.cps, c.wpc, c.G, c.ld, st.n, ok ? "ok" : "FAIL", st.bad, st.mx);
                    if (kind == K1) std::printf("; vs exact A16: max %.4g mean %.4g of sum|p|", st.mxa16, st.suma16 / std::max(1, st.n));
                    std::printf("\n");
                }
                lastG = c.G;
                if (!ok) {
                    g_fail = 1;
                    continue;
                }
                if (sweep) {
                    const Meas m = time_mode(pr, dv, N, c, smode);
                    row(pr, sh->name, N, smode, c, m, dv);
                    const double gb = m.bytes / m.t.best_ms / 1e6;
                    if (gb > bestgb) bestgb = gb, best = c;
                } else {
                    const bool g = rl != 1, pd = rl != 0;
                    if (g) row(pr, sh->name, N, "graph", c, time_mode(pr, dv, N, c, "graph"), dv);
                    if (g && kind == K1) row(pr, sh->name, N, "graph+q", c, time_mode(pr, dv, N, c, "graph+q"), dv);
                    if (pd) {
                        row(pr, sh->name, N, "pdl", c, time_mode(pr, dv, N, c, "pdl"), dv);
                        row(pr, sh->name, N, "readpdl", c, time_mode(pr, dv, N, c, "readpdl"), dv);
                        if (kind == K1) {
                            row(pr, sh->name, N, "pdl+q", c, time_mode(pr, dv, N, c, "pdl+q"), dv);
                            row(pr, sh->name, N, "quant", c, time_mode(pr, dv, N, c, "quant"), dv);
                        }
                        row(pr, sh->name, N, "flat", c, time_mode(pr, dv, N, c, "flat"), dv);
                    }
                }
            }
            if (sweep && bestgb > 0)
                std::printf("BEST %s %s N%d %s: c%dw%dG%d %.1f GB/s (%.1f %% of %.1f)\n", kKindName[kind], sh->name, N, smode,
                            best.cps, best.wpc, best.G, bestgb, 100.0 * bestgb / dv.ceiling, dv.ceiling);
            std::fflush(stdout);
        }
        teardown(dv);
    }
    std::printf("%s\n", g_fail ? "FAILED" : "all checks ok");
    std::fflush(stdout);
    return g_fail;
}
