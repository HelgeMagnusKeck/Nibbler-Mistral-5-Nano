// mk.cu - Nano lever 7: can one persistent kernel per decode step beat a CUDA graph of separate kernels with PDL?
// A synthetic step shaped like Nano's: a chain of dependent stages per sublayer (RMSNorm + int8 quantize on one CTA,
// a GEMV of the int8 row against 1-38 MB of int8 weights, squared-ReLU gate + quantize on one CTA, a GEMV back, the
// residual add), run as graph kernels (plain, PDL) and as one persistent kernel (grid.sync, an atomic barrier, a
// counter + flag; the next weights fetched into registers or L2 before the barrier). Every variant's final stream is
// checked bit for bit against a CPU twin that repeats the GPU's order of operations.
#include "lab/common/lab.h"

#include <cooperative_groups.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <chrono>
#include <thread>

namespace cg = cooperative_groups;

constexpr int kT = 256;       // threads of every CTA (the reductions' order depends on it)
constexpr int kMaxK = 6144;   // longest weight row in bytes, longest int8 activation row
constexpr int kMaxD = 3072;   // stream width: the norm keeps 12 values per thread in registers
constexpr int kWb = 8;        // uint4 per lane in registers per batch: a 4 KB piece of a row per warp
constexpr float kSc = 1.0f / 4096.0f;

enum Kind : int { kInit, kNorm, kGemv, kAct, kResid };
enum Pro : int { kFromX, kFromNorm, kFromAct };   // where a GEMV's activation row comes from
enum Out : int { kToY, kToY2, kAddH };            // where its result goes

struct Stage {
    int kind;
    int N, K;              // gemv: N rows of K int8; init/norm/resid: N = D; act: N = N1 (its output N1 / 2)
    const int8_t* W;
    uint32_t seed;
    int pro, in_sel, out;  // gemv: prologue, input when kFromX (0 xq, 1 x2), epilogue
    int next_w;            // the next stage with weights (S if none)
};

struct Bufs {
    float* h;
    const float* h0;
    int8_t* xq;
    float* qs;
    float* y;
    int8_t* x2;
    float* qs2;
    float* y2;
    int D;
};

struct alignas(128) Sync {
    unsigned ctr;
    unsigned pad0[31];
    unsigned flag;
    unsigned pad1[31];
};

__host__ __device__ inline uint32_t mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}
__host__ __device__ inline uint32_t wword(uint32_t seed, uint32_t i) { return mix32(i * 0x9E3779B9u + seed); }

// ---------------------------------------------------------------- device primitives

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ unsigned ld_acq(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void red_rel(unsigned* p, unsigned v) {
    asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void st_rel(unsigned* p, unsigned v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint4 ldw(const uint4* p) { return __ldcs(p); }
__device__ __forceinline__ float ldf(const float* p) { return __ldcg(p); }
__device__ __forceinline__ void pf_bulk(const void* p, unsigned bytes) {
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
}
__device__ __forceinline__ void pf_line(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }

struct Smem {
    alignas(16) int8_t x[kMaxK];
    float red[8];
    float qs;
};

// All 256 threads; every thread returns the same value (a butterfly in each warp, then one over the 8 warp sums).
__device__ float block_sum(float v, float* red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = v + __shfl_xor_sync(~0u, v, o);
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float t = lane < 8 ? red[lane] : 0.f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) t = t + __shfl_xor_sync(~0u, t, o);
    __syncthreads();
    return t;
}
__device__ float block_max(float v, float* red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, o));
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float t = lane < 8 ? red[lane] : 0.f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) t = fmaxf(t, __shfl_xor_sync(~0u, t, o));
    __syncthreads();
    return t;
}
__host__ __device__ inline int8_t q8(float v) {
    float r = rintf(v);
    r = fminf(fmaxf(r, -127.f), 127.f);
    return static_cast<int8_t>(static_cast<int>(r));
}

// RMSNorm of the stream h (D values, D a multiple of 256, at most kMaxD) and int8 quantization into sm.x / sm.qs.
__device__ void norm_to_smem(const float* h, int D, Smem& sm) {
    const int t = threadIdx.x, J = D / kT;
    float hv[kMaxD / kT];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kMaxD / kT; ++j)
        if (j < J) {
            hv[j] = ldf(h + t + j * kT);
            ss = ss + hv[j] * hv[j];
        }
    ss = block_sum(ss, sm.red);
    const float rinv = 1.0f / sqrtf(ss / static_cast<float>(D) + 1e-5f);
    float am = 0.f;
#pragma unroll
    for (int j = 0; j < kMaxD / kT; ++j)
        if (j < J) {
            hv[j] = hv[j] * rinv;
            am = fmaxf(am, fabsf(hv[j]));
        }
    am = block_max(am, sm.red);
    const float inv = 127.0f / am;
#pragma unroll
    for (int j = 0; j < kMaxD / kT; ++j)
        if (j < J) sm.x[t + j * kT] = q8(hv[j] * inv);
    if (t == 0) sm.qs = am / 127.0f;
    __syncthreads();
}

// relu(a)^2 * b over the two halves of y (N1 values) and int8 quantization of the N1 / 2 results. The values are
// computed twice (y read twice from L2) instead of kept in 24 KB of shared memory: with 6 KB per CTA the next
// kernel's CTAs fit beside a running one (this GPU has 100 KB of shared memory per SM).
__device__ __forceinline__ float act_val(const float* y, int H, int i) {
    const float a = ldf(y + i), b = ldf(y + H + i), r = fmaxf(a, 0.f);
    return (r * r) * b;
}
__device__ void act_to_smem(const float* y, int N1, Smem& sm) {
    const int H = N1 / 2;
    float am = 0.f;
    for (int i = threadIdx.x; i < H; i += kT) am = fmaxf(am, fabsf(act_val(y, H, i)));
    am = block_max(am, sm.red);
    const float inv = 127.0f / am;
    for (int i = threadIdx.x; i < H; i += kT) sm.x[i] = q8(act_val(y, H, i) * inv);
    if (threadIdx.x == 0) sm.qs = am / 127.0f;
    __syncthreads();
}

__device__ __forceinline__ void slice(const Stage& st, int cta, int ncta, int& r0, int& r1) {
    r0 = static_cast<int>(static_cast<long long>(st.N) * cta / ncta);
    r1 = static_cast<int>(static_cast<long long>(st.N) * (cta + 1) / ncta);
}

// This CTA's first `bytes` of its rows of st's weights into L2 (method 1: bulk prefetches of 8 KB, 2: one
// prefetch.global.L2 per 128-byte line).
__device__ void prefetch_slice(const Stage& st, int cta, int ncta, int bytes, int method) {
    int r0, r1;
    slice(st, cta, ncta, r0, r1);
    const int8_t* p = st.W + static_cast<size_t>(r0) * st.K;
    const long long have = static_cast<long long>(r1 - r0) * st.K;
    const int n = static_cast<int>(have < bytes ? have : bytes) & ~15;
    if (method == 1) {
        for (int off = threadIdx.x * 8192; off < n; off += kT * 8192) pf_bulk(p + off, static_cast<unsigned>(n - off < 8192 ? n - off : 8192));
    } else {
        for (int off = threadIdx.x * 128; off < n; off += kT * 128) pf_line(p + off);
    }
}

// One CTA's rows of y = W x: warp w takes rows r0 + w, r0 + w + 8, ...; lane l the 16-byte pieces l, l + 32, ...
// With PRE the first piece batch of each warp's first row is loaded before wait() (the PDL wait or the barrier).
template <bool PRE, class Wait>
__device__ void gemv(const Stage& st, const Bufs& b, int cta, int ncta, Smem& sm, Wait&& wait) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int K = st.K, KC = K >> 9;
    int r0, r1;
    slice(st, cta, ncta, r0, r1);
    uint4 w[kWb];
    auto load = [&](int r, int j0) {
        const uint4* p = reinterpret_cast<const uint4*>(st.W + static_cast<size_t>(r) * K) + lane;
#pragma unroll
        for (int j = 0; j < kWb; ++j)
            if (j0 + j < KC) w[j] = ldw(p + (j0 + j) * 32);
    };
    int row = r0 + warp;
    const bool pre = PRE && row < r1;
    if (pre) load(row, 0);
    wait();
    if (st.pro == kFromX) {
        const int8_t* x = st.in_sel ? b.x2 : b.xq;
        for (int i = threadIdx.x; i < (K >> 4); i += kT) reinterpret_cast<uint4*>(sm.x)[i] = __ldcg(reinterpret_cast<const uint4*>(x) + i);
        if (threadIdx.x == 0) sm.qs = ldf(st.in_sel ? b.qs2 : b.qs);
        __syncthreads();
    } else if (st.pro == kFromNorm) {
        norm_to_smem(b.h, K, sm);
    } else {
        act_to_smem(b.y, 2 * K, sm);
    }
    const float mult = kSc * sm.qs;
    bool first = pre;
    for (; row < r1; row += 8) {
        int acc = 0;
        for (int j0 = 0; j0 < KC; j0 += kWb) {
            if (!(first && j0 == 0)) load(row, j0);
#pragma unroll
            for (int j = 0; j < kWb; ++j)
                if (j0 + j < KC) {
                    const uint4 xv = reinterpret_cast<const uint4*>(sm.x)[(j0 + j) * 32 + lane];
                    acc = __dp4a(static_cast<int>(w[j].x), static_cast<int>(xv.x), acc);
                    acc = __dp4a(static_cast<int>(w[j].y), static_cast<int>(xv.y), acc);
                    acc = __dp4a(static_cast<int>(w[j].z), static_cast<int>(xv.z), acc);
                    acc = __dp4a(static_cast<int>(w[j].w), static_cast<int>(xv.w), acc);
                }
        }
        first = false;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(~0u, acc, o);
        if (lane == 0) {
            const float v = static_cast<float>(acc) * mult;
            if (st.out == kToY) b.y[row] = v;
            else if (st.out == kToY2) b.y2[row] = v;
            else b.h[row] = ldf(b.h + row) + v;
        }
    }
    __syncthreads();   // sm.x is read until here; the next stage may overwrite it
}

// Norm or act of the split list on one CTA, its result to global memory.
__device__ void tiny(const Stage& st, const Bufs& b, Smem& sm) {
    int8_t* dst;
    float* qd;
    int n;
    if (st.kind == kNorm) {
        norm_to_smem(b.h, b.D, sm);
        dst = b.xq, qd = b.qs, n = b.D;
    } else {
        act_to_smem(b.y, st.N, sm);
        dst = b.x2, qd = b.qs2, n = st.N / 2;
    }
    for (int i = threadIdx.x; i < (n >> 4); i += kT) reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(sm.x)[i];
    if (threadIdx.x == 0) *qd = sm.qs;
}

__device__ void elem(const Stage& st, const Bufs& b, int gtid, int gthreads) {
    for (int i = gtid; i < b.D; i += gthreads) {
        if (st.kind == kInit) b.h[i] = __ldg(b.h0 + i);
        else b.h[i] = ldf(b.h + i) + ldf(b.y2 + i);
    }
}

// ---------------------------------------------------------------- separate kernels (graph, PDL)

// Mode "resid": on which SM each GEMV CTA ran (stage-major, 48 SMs), filled while g_hist_on is set.
constexpr int kHistStages = 1024;
__device__ unsigned g_hist[kHistStages * 48];
__device__ int g_hist_on;

template <bool PRE>
__global__ void __launch_bounds__(kT) k_gemv(const Stage* st, int s, Bufs b, int pf_bytes, int pf_method) {
    __shared__ Smem sm;
    pdl_trigger();
    if (g_hist_on && threadIdx.x == 0 && s < kHistStages) {
        unsigned smid;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        atomicAdd(&g_hist[s * 48 + (smid % 48)], 1u);
    }
    const Stage stg = st[s];
    if (pf_bytes > 0) prefetch_slice(stg, blockIdx.x, gridDim.x, pf_bytes, pf_method);
    gemv<PRE>(stg, b, blockIdx.x, gridDim.x, sm, [] { pdl_wait(); });
}
// A small kernel fetches the first `bytes` of every slice of the next product's weights into L2 (the product runs on
// gG CTAs): what the persistent kernel does at its barriers, done by the small kernel that stands in the gap.
__device__ void prefetch_next_product(const Stage* st, int s, int gG, int bytes) {
    const Stage g = st[st[s].next_w];
    if (g.kind != kGemv) return;
    for (int c = blockIdx.x * kT + threadIdx.x; c < gG; c += gridDim.x * kT) {
        int r0, r1;
        slice(g, c, gG, r0, r1);
        const int8_t* p = g.W + static_cast<size_t>(r0) * g.K;
        const long long have = static_cast<long long>(r1 - r0) * g.K;
        const int n = static_cast<int>(have < bytes ? have : bytes) & ~15;
        for (int off = 0; off < n; off += 8192) pf_bulk(p + off, static_cast<unsigned>(n - off < 8192 ? n - off : 8192));
    }
}
// tpf_mode 1: the prefetch before the PDL wait (as soon as the kernel is resident), 2: after it (when the gap starts)
__global__ void __launch_bounds__(kT) k_tiny(const Stage* st, int s, Bufs b, int tpf, int tpf_mode, int gG) {
    __shared__ Smem sm;
    pdl_trigger();
    if (tpf_mode == 1) prefetch_next_product(st, s, gG, tpf);
    pdl_wait();
    if (tpf_mode == 2) prefetch_next_product(st, s, gG, tpf);
    tiny(st[s], b, sm);
}
__global__ void __launch_bounds__(kT) k_elem(const Stage* st, int s, Bufs b, int tpf, int tpf_mode, int gG) {
    pdl_trigger();
    if (tpf_mode == 1) prefetch_next_product(st, s, gG, tpf);
    pdl_wait();
    if (tpf_mode == 2) prefetch_next_product(st, s, gG, tpf);
    elem(st[s], b, blockIdx.x * kT + threadIdx.x, gridDim.x * kT);
}

// ---------------------------------------------------------------- one persistent kernel

// SYNC 0: cooperative groups grid.sync() after every stage. 1: hand-written split barrier (arrive at the end of a
// stage, prefetch the next weights, wait at the next stage's first read). 2: as 1, but a one-CTA stage (norm, act)
// waits for the counter on CTA 0 alone and publishes a flag the other CTAs spin on (reduce, then broadcast).
template <int SYNC, bool PRE, int MINB>
__global__ void __launch_bounds__(kT, MINB) k_persist(const Stage* st, int S, Bufs b, Sync* sy, int pf_bytes, int pf_method) {
    __shared__ Smem sm;
    const int cta = blockIdx.x, G = gridDim.x, tid = threadIdx.x;
    unsigned arrives = 0, flags = 0;
    bool prev_tiny = false;
    int last_pf = -1;
    auto arrive = [&] {
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            red_rel(&sy->ctr, 1u);
        }
        ++arrives;
    };
    auto wait_ctr = [&] {
        if (tid == 0) {
            const unsigned target = arrives * static_cast<unsigned>(G);
            while (ld_acq(&sy->ctr) < target) {
            }
        }
        __syncthreads();
    };
    auto wait_flag = [&] {
        if (tid == 0)
            while (ld_acq(&sy->flag) < flags) {
            }
        __syncthreads();
    };
    auto wait_prev = [&](int s) {
        if (SYNC == 0 || s == 0) return;
        if (SYNC == 2 && prev_tiny) wait_flag();
        else wait_ctr();
    };
    auto prefetch_next = [&](const Stage& stg) {
        const int g = stg.next_w;
        if (pf_bytes > 0 && g < S && g != last_pf) {
            prefetch_slice(st[g], cta, G, pf_bytes, pf_method);
            last_pf = g;
        }
    };
    auto end_stage = [&](const Stage& stg) {
        if (SYNC == 0) {
            prefetch_next(stg);
            cg::this_grid().sync();
        } else {
            arrive();
            prefetch_next(stg);
        }
    };
    for (int s = 0; s < S; ++s) {
        const Stage stg = st[s];
        if (stg.kind == kGemv) {
            gemv<PRE>(stg, b, cta, G, sm, [&] { wait_prev(s); });
            end_stage(stg);
            prev_tiny = false;
        } else if (stg.kind == kNorm || stg.kind == kAct) {
            if (SYNC == 2) {
                ++flags;
                if (cta == 0) {
                    wait_ctr();
                    prefetch_next(stg);
                    tiny(stg, b, sm);
                    __syncthreads();
                    if (tid == 0) {
                        __threadfence();
                        st_rel(&sy->flag, flags);
                    }
                } else {
                    prefetch_next(stg);
                }
                prev_tiny = true;
            } else {
                wait_prev(s);
                if (cta == 0) tiny(stg, b, sm);
                end_stage(stg);
                prev_tiny = false;
            }
        } else {
            wait_prev(s);
            elem(stg, b, cta * kT + tid, G * kT);
            end_stage(stg);
            prev_tiny = false;
        }
    }
}

// ---------------------------------------------------------------- empty stages: what a boundary alone costs

__global__ void k_empty(int) {
    pdl_trigger();
    pdl_wait();
}
template <int SYNC>
__global__ void __launch_bounds__(kT) k_empty_persist(int S, Sync* sy) {
    const int G = gridDim.x, tid = threadIdx.x;
    unsigned arrives = 0;
    for (int s = 0; s < S; ++s) {
        if (SYNC == 0) {
            cg::this_grid().sync();
            continue;
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            red_rel(&sy->ctr, 1u);
        }
        ++arrives;
        if (SYNC == 1 || blockIdx.x == 0) {
            if (tid == 0) {
                while (ld_acq(&sy->ctr) < arrives * static_cast<unsigned>(G)) {
                }
                if (SYNC == 2) st_rel(&sy->flag, arrives);
            }
        } else if (tid == 0) {
            while (ld_acq(&sy->flag) < arrives) {
            }
        }
        __syncthreads();
    }
}

__global__ void k_genw(uint32_t* w, size_t words, uint32_t seed) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < words; i += static_cast<size_t>(gridDim.x) * blockDim.x)
        w[i] = wword(seed, static_cast<uint32_t>(i));
}

// ---------------------------------------------------------------- host

static int g_pad = 0;   // dynamic shared memory added to every separate kernel: sets how many CTAs share an SM

template <class... P, class... A>
static void launch(void (*k)(P...), int grid, bool pdl, bool coop, cudaStream_t s, A... args) {
    cudaLaunchAttribute at[2];
    unsigned n = 0;
    if (pdl) {
        at[n].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[n].val.programmaticStreamSerializationAllowed = 1;
        ++n;
    }
    if (coop) {
        at[n].id = cudaLaunchAttributeCooperative;
        at[n].val.cooperative = 1;
        ++n;
    }
    cudaLaunchConfig_t c{};
    c.gridDim = dim3(grid);
    c.dynamicSmemBytes = coop ? 0 : static_cast<size_t>(g_pad);
    c.blockDim = dim3(kT);
    c.stream = s;
    c.attrs = at;
    c.numAttrs = n;
    CK(cudaLaunchKernelEx(&c, k, args...));
}

struct Cfg {
    const char* name;
    int D;
    std::vector<int> n1s;
    int L;
};

// The host twin of the GPU's arithmetic: same operations in the same order, so the streams must agree bit for bit.
static void bfly(float* v) {
    for (int o = 16; o > 0; o >>= 1) {
        float n[32];
        for (int l = 0; l < 32; ++l) n[l] = v[l] + v[l ^ o];
        std::memcpy(v, n, sizeof n);
    }
}
static float cpu_block_sum(const float* p) {
    float t[32] = {};
    for (int w = 0; w < 8; ++w) {
        float v[32];
        std::memcpy(v, p + 32 * w, sizeof v);
        bfly(v);
        t[w] = v[0];
    }
    bfly(t);
    return t[0];
}
static void cpu_norm(const float* h, int D, int8_t* x, float* qs) {
    float p[kT] = {};
    for (int t = 0; t < kT; ++t)
        for (int i = t; i < D; i += kT) p[t] = p[t] + h[i] * h[i];
    const float ss = cpu_block_sum(p);
    const float rinv = 1.0f / std::sqrt(ss / static_cast<float>(D) + 1e-5f);
    float am = 0.f;
    std::vector<float> u(D);
    for (int i = 0; i < D; ++i) {
        u[i] = h[i] * rinv;
        am = std::fmax(am, std::fabs(u[i]));
    }
    const float inv = 127.0f / am;
    for (int i = 0; i < D; ++i) x[i] = q8(u[i] * inv);
    *qs = am / 127.0f;
}
static void cpu_act(const float* y, int N1, int8_t* x, float* qs) {
    const int H = N1 / 2;
    std::vector<float> v(H);
    float am = 0.f;
    for (int i = 0; i < H; ++i) {
        const float r = std::fmax(y[i], 0.f);
        v[i] = (r * r) * y[H + i];
        am = std::fmax(am, std::fabs(v[i]));
    }
    const float inv = 127.0f / am;
    for (int i = 0; i < H; ++i) x[i] = q8(v[i] * inv);
    *qs = am / 127.0f;
}
static void cpu_gemv(uint32_t seed, int N, int K, const int8_t* x, float qs, float* out, bool add) {
    const float mult = kSc * qs;
    const unsigned nt = 16;
    std::vector<std::thread> th;
    for (unsigned t = 0; t < nt; ++t)
        th.emplace_back([=] {
            for (int n = static_cast<int>(t); n < N; n += static_cast<int>(nt)) {
                int acc = 0;
                const uint32_t base = static_cast<uint32_t>(static_cast<size_t>(n) * K / 4);
                for (int k = 0; k < K; k += 4) {
                    const uint32_t wd = wword(seed, base + static_cast<uint32_t>(k / 4));
                    for (int j = 0; j < 4; ++j) acc += static_cast<int>(static_cast<int8_t>(wd >> (8 * j))) * x[k + j];
                }
                const float v = static_cast<float>(acc) * mult;
                out[n] = add ? out[n] + v : v;
            }
        });
    for (auto& t : th) t.join();
}

struct Chain {
    Cfg cfg;
    std::vector<Stage> split, fused, gemvs;   // the three stage lists
    Stage *d_split = nullptr, *d_fused = nullptr, *d_gemvs = nullptr;
    int8_t* wbuf = nullptr;
    size_t wbytes = 0;
    Bufs b{};
    Sync* sy = nullptr;
    std::vector<float> ref;   // the CPU's final stream
};

static void link_next(std::vector<Stage>& v) {
    int next = static_cast<int>(v.size());
    for (int i = static_cast<int>(v.size()) - 1; i >= 0; --i) {
        v[i].next_w = next;
        if (v[i].kind == kGemv) next = i;
    }
}

static void build(Chain& c) {
    const Cfg& f = c.cfg;
    const int D = f.D;
    // weights: GEMV-in (N1 x D) and GEMV-out (D x N1/2) per sublayer, 512-byte aligned, one allocation
    std::vector<size_t> off;
    size_t total = 0;
    for (int l = 0; l < f.L; ++l) {
        const int n1 = f.n1s[l % f.n1s.size()];
        off.push_back(total);
        total += static_cast<size_t>(n1) * D;
        off.push_back(total);
        total += static_cast<size_t>(D) * (n1 / 2);
    }
    c.wbytes = total;
    CK(cudaMalloc(&c.wbuf, total));
    auto gemv = [&](int g, int N, int K, int pro, int in_sel, int out) {
        Stage s{};
        s.kind = kGemv, s.N = N, s.K = K, s.W = c.wbuf + off[g], s.seed = mix32(static_cast<uint32_t>(g) * 7919u + 17u);
        s.pro = pro, s.in_sel = in_sel, s.out = out;
        return s;
    };
    auto simple = [&](int kind, int N) {
        Stage s{};
        s.kind = kind, s.N = N;
        return s;
    };
    c.split.push_back(simple(kInit, D));
    c.fused.push_back(simple(kInit, D));
    for (int l = 0; l < f.L; ++l) {
        const int n1 = f.n1s[l % f.n1s.size()];
        c.split.push_back(simple(kNorm, D));
        c.split.push_back(gemv(2 * l, n1, D, kFromX, 0, kToY));
        c.split.push_back(simple(kAct, n1));
        c.split.push_back(gemv(2 * l + 1, D, n1 / 2, kFromX, 1, kToY2));
        c.split.push_back(simple(kResid, D));
        c.fused.push_back(gemv(2 * l, n1, D, kFromNorm, 0, kToY));
        c.fused.push_back(gemv(2 * l + 1, D, n1 / 2, kFromAct, 0, kAddH));
        // GEMVs alone: each reads the (unchanging) xq row, no tiny stages; for the GEMV kernel's own speed
        c.gemvs.push_back(gemv(2 * l, n1, D, kFromX, 0, kToY));
        c.gemvs.push_back(gemv(2 * l + 1, D, n1 / 2, kFromX, 0, kToY2));
    }
    link_next(c.split);
    link_next(c.fused);
    link_next(c.gemvs);
    for (size_t g = 0; g < off.size(); ++g) {
        const size_t end = g + 1 < off.size() ? off[g + 1] : total;
        k_genw<<<384, 256>>>(reinterpret_cast<uint32_t*>(c.wbuf + off[g]), (end - off[g]) / 4, mix32(static_cast<uint32_t>(g) * 7919u + 17u));
    }
    CK(cudaGetLastError());
    auto up = [](const std::vector<Stage>& v, Stage*& d) {
        CK(cudaMalloc(&d, v.size() * sizeof(Stage)));
        CK(cudaMemcpy(d, v.data(), v.size() * sizeof(Stage), cudaMemcpyHostToDevice));
    };
    up(c.split, c.d_split);
    up(c.fused, c.d_fused);
    up(c.gemvs, c.d_gemvs);
    std::vector<float> h0(D);
    for (int i = 0; i < D; ++i) h0[i] = static_cast<float>(mix32(static_cast<uint32_t>(i) + 99u) & 0xFFFF) / 32768.f - 1.f;
    // h, h0, y2: D floats; y: up to 2 kMaxK floats; xq, x2: up to kMaxK bytes
    float *h, *h0d, *y, *y2, *qs;
    int8_t *xq, *x2;
    CK(cudaMalloc(&h, D * sizeof(float)));
    CK(cudaMalloc(&h0d, D * sizeof(float)));
    CK(cudaMalloc(&y, 2 * kMaxK * sizeof(float)));
    CK(cudaMalloc(&y2, D * sizeof(float)));
    CK(cudaMalloc(&qs, 64 * sizeof(float)));
    CK(cudaMalloc(&xq, kMaxK));
    CK(cudaMalloc(&x2, kMaxK));
    CK(cudaMemcpy(h0d, h0.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemset(xq, 1, kMaxK));
    CK(cudaMemset(qs, 0, 64 * sizeof(float)));
    c.b = Bufs{h, h0d, xq, qs, y, x2, qs + 32, y2, D};
    CK(cudaMalloc(&c.sy, sizeof(Sync)));
    CK(cudaMemset(c.sy, 0, sizeof(Sync)));
    CK(cudaDeviceSynchronize());

    // the CPU twin of the split list
    std::vector<float> hh(D), yy(2 * kMaxK), y2v(D);
    std::vector<int8_t> xqv(kMaxK), x2v(kMaxK);
    float qsv = 0, qs2v = 0;
    for (const Stage& s : c.split) {
        switch (s.kind) {
        case kInit: hh = h0; break;
        case kNorm: cpu_norm(hh.data(), D, xqv.data(), &qsv); break;
        case kAct: cpu_act(yy.data(), s.N, x2v.data(), &qs2v); break;
        case kResid:
            for (int i = 0; i < D; ++i) hh[i] = hh[i] + y2v[i];
            break;
        default:
            if (s.in_sel == 0) cpu_gemv(s.seed, s.N, s.K, xqv.data(), qsv, yy.data(), false);
            else cpu_gemv(s.seed, s.N, s.K, x2v.data(), qs2v, y2v.data(), false);
        }
    }
    c.ref = hh;
}

// one runnable form of a chain: a graph exec, timed and checked
struct Var {
    std::string name;
    int list;        // 0 split, 1 fused, 2 gemvs only
    int mode;        // 0 graph plain, 1 graph PDL, 2 persistent
    int sync = 1;    // persistent: 0 grid.sync, 1 atomic barrier, 2 counter + flag
    bool pre = true; // first weights in registers before the wait
    int G = 96;
    int pf = 0;      // L2 prefetch bytes per CTA
    int pfm = 1;     // 1 bulk, 2 lines
    int pad = 0;     // separate kernels: dynamic shared memory bytes per CTA
    int tpf = 0;     // separate kernels: the small kernels fetch this many bytes of each slice of the next product
    int tpf_mode = 0;
};

using PersistFn = void (*)(const Stage*, int, Bufs, Sync*, int, int);
template <int SYNC, bool PRE>
static PersistFn pick_minb(int minb) {
    if (minb == 1) return k_persist<SYNC, PRE, 1>;
    if (minb == 2) return k_persist<SYNC, PRE, 2>;
    if (minb == 3) return k_persist<SYNC, PRE, 3>;
    return k_persist<SYNC, PRE, 4>;
}
static PersistFn pick(int sync, bool pre, int minb) {
    if (sync == 0) return pre ? pick_minb<0, true>(minb) : pick_minb<0, false>(minb);
    if (sync == 1) return pre ? pick_minb<1, true>(minb) : pick_minb<1, false>(minb);
    return pre ? pick_minb<2, true>(minb) : pick_minb<2, false>(minb);
}

static int g_fail = 0;
struct Med {
    std::string name;
    double med, over;
    int S;
};
static std::vector<Med> g_medians;
static double g_best_raw = 1e30;

// The GPU's speed drifts by up to 8 % within a run (heat, clocks): every timed chain is paired with a raw read of
// the same weights just before it, and the chain is judged by its difference to that read.
struct Paired {
    std::vector<double> ms, raw, diff;   // each sorted
};
template <class F, class R>
static Paired time_paired(F&& fn, R&& raw, int reps, cudaStream_t s) {
    cudaEvent_t a, b, c;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    CK(cudaEventCreate(&c));
    fn();
    fn();
    CK(cudaStreamSynchronize(s));
    Paired p;
    for (int r = 0; r < reps; ++r) {
        CK(cudaEventRecord(a, s));
        raw();
        CK(cudaEventRecord(b, s));
        fn();
        CK(cudaEventRecord(c, s));
        CK(cudaEventSynchronize(c));
        float t0 = 0, t1 = 0;
        CK(cudaEventElapsedTime(&t0, a, b));
        CK(cudaEventElapsedTime(&t1, b, c));
        p.raw.push_back(t0);
        p.ms.push_back(t1);
        p.diff.push_back(t1 - t0);
    }
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    CK(cudaEventDestroy(c));
    return p;
}

static void run_var(Chain& c, const Var& v, int reps, cudaStream_t s, unsigned* scratch) {
    const std::vector<Stage>& hs = v.list == 0 ? c.split : v.list == 1 ? c.fused : c.gemvs;
    const Stage* ds = v.list == 0 ? c.d_split : v.list == 1 ? c.d_fused : c.d_gemvs;
    const int S = static_cast<int>(hs.size());
    cudaGraph_t g;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    g_pad = v.pad;
    if (v.mode < 2) {
        const bool pdl = v.mode == 1;
        for (int i = 0; i < S; ++i) {
            const bool p = pdl && i > 0;
            const int k = hs[i].kind;
            if (k == kGemv) {
                if (v.pre) launch(k_gemv<true>, v.G, p, false, s, ds, i, c.b, v.pf, v.pfm);
                else launch(k_gemv<false>, v.G, p, false, s, ds, i, c.b, v.pf, v.pfm);
            } else if (k == kNorm || k == kAct) {
                launch(k_tiny, 1, p, false, s, ds, i, c.b, v.tpf, v.tpf_mode, v.G);
            } else {
                launch(k_elem, (c.b.D + kT - 1) / kT, p, false, s, ds, i, c.b, v.tpf, v.tpf_mode, v.G);
            }
        }
    } else {
        const int minb = v.G / 48;
        PersistFn fn = pick(v.sync, v.pre, minb);
        int nb = 0;
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, fn, kT, 0));
        if (nb * 48 < v.G) {
            cudaStreamEndCapture(s, &g);
            std::printf("SKIP   %-52s | only %d CTAs per SM fit\n", v.name.c_str(), nb);
            return;
        }
        CK(cudaMemsetAsync(c.sy, 0, sizeof(Sync), s));
        launch(fn, v.G, false, true, s, ds, S, c.b, c.sy, v.pf, v.pfm);
    }
    CK(cudaStreamEndCapture(s, &g));
    cudaGraphExec_t ex;
    CK(cudaGraphInstantiate(&ex, g, 0));
    CK(cudaGraphUpload(ex, s));
    CK(cudaMemsetAsync(c.b.h, 0, c.b.D * sizeof(float), s));
    int sms = 0;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    const Paired pr = time_paired([&] { CK(cudaGraphLaunch(ex, s)); },
                                  [&] { lab::raw_read_kernel<<<sms * 16, 512, 0, s>>>(reinterpret_cast<const uint4*>(c.wbuf), c.wbytes / 16, scratch); },
                                  reps, s);
    // pairs whose raw read ran slow (the GPU throttled by heat) are left out: raw more than 2 % above the best raw
    for (double r : pr.raw) g_best_raw = std::fmin(g_best_raw, r);
    std::vector<double> ms, raw, diff;
    for (size_t i = 0; i < pr.ms.size(); ++i)
        if (pr.raw[i] <= 1.02 * g_best_raw) ms.push_back(pr.ms[i]), raw.push_back(pr.raw[i]), diff.push_back(pr.diff[i]);
    const int kept = static_cast<int>(ms.size());
    // too few left (short chains swing more than 2 % run to run): all pairs; the differences stay paired
    if (kept < 5) ms = pr.ms, raw = pr.raw, diff = pr.diff;
    std::sort(ms.begin(), ms.end());
    std::sort(raw.begin(), raw.end());
    std::sort(diff.begin(), diff.end());
    const size_t n = ms.size();
    const double p10 = ms[n / 10], med = ms[n / 2], p90 = ms[n * 9 / 10], rawm = raw[n / 2], over = diff[n / 2];
    const char* chk = "unchecked";
    if (v.list != 2) {
        std::vector<float> h(c.b.D);
        CK(cudaMemcpy(h.data(), c.b.h, c.b.D * sizeof(float), cudaMemcpyDeviceToHost));
        if (std::memcmp(h.data(), c.ref.data(), h.size() * sizeof(float)) == 0) {
            chk = "same bits";
        } else {
            double md = 0;
            for (int i = 0; i < c.b.D; ++i) md = std::fmax(md, std::fabs(h[i] - c.ref[i]));
            std::printf("  MISMATCH max |diff| %.3g (h[0] %.9g vs %.9g)\n", md, h[0], c.ref[0]);
            chk = "MISMATCH";
            ++g_fail;
        }
    }
    std::printf("RESULT %-48s | S %3d | kept %2d/%2zu | p10 %7.3f | median %7.3f | p90 %7.3f ms | raw %7.3f | over raw %+6.3f ms (%+5.1f %%) | %+5.2f us/boundary | %s\n",
                v.name.c_str(), S, kept, pr.ms.size(), p10, med, p90, rawm, over, 100.0 * over / rawm, over * 1000.0 / (S - 1), chk);
    g_medians.push_back({v.name, med, over, S});
    std::this_thread::sleep_for(std::chrono::milliseconds(200));   // a short cool-down
    std::fflush(stdout);
    CK(cudaGraphExecDestroy(ex));
    CK(cudaGraphDestroy(g));
}

static void print_regs() {
    auto one = [](const char* n, const void* f) {
        cudaFuncAttributes a{};
        CK(cudaFuncGetAttributes(&a, f));
        std::printf("kernel %-28s regs %3d  local %4zu B  static smem %6zu B\n", n, a.numRegs, a.localSizeBytes, a.sharedSizeBytes);
    };
    one("k_gemv<pre>", reinterpret_cast<const void*>(k_gemv<true>));
    one("k_tiny", reinterpret_cast<const void*>(k_tiny));
    one("k_persist<1,pre,1>", reinterpret_cast<const void*>(k_persist<1, true, 1>));
    one("k_persist<1,pre,2>", reinterpret_cast<const void*>(k_persist<1, true, 2>));
    one("k_persist<1,pre,4>", reinterpret_cast<const void*>(k_persist<1, true, 4>));
    one("k_persist<0,pre,2>", reinterpret_cast<const void*>(k_persist<0, true, 2>));
}

static int chain_mode(const Cfg& cfg, const std::vector<Var>& vars, int reps) {
    Chain c;
    c.cfg = cfg;
    build(c);
    std::printf("chain '%s': D %d, %d sublayers, split %zu stages, fused %zu, weights %.1f MB\n", cfg.name, cfg.D, cfg.L, c.split.size(),
                c.fused.size(), c.wbytes / 1e6);
    unsigned* scratch;
    CK(cudaMalloc(&scratch, 64));
    for (int i = 0; i < 150; ++i) lab::raw_read_kernel<<<48 * 16, 512>>>(reinterpret_cast<const uint4*>(c.wbuf), c.wbytes / 16, scratch);   // ~2 s warm-up
    CK(cudaDeviceSynchronize());
    const lab::Timing raw = lab::raw_read(c.wbuf, c.wbytes, scratch, 20);
    const double floor_ms = raw.best_ms;
    g_best_raw = floor_ms;
    std::printf("floor = raw read of the chain's weights, best: %.3f ms (%.1f GB/s); at 270 GB/s: %.3f ms\n", floor_ms, c.wbytes / floor_ms / 1e6,
                c.wbytes / 270e6);
    std::printf("each chain run is paired with a raw read of the same bytes just before it; 'over raw' = median of the differences\n");
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    // forward, then backward (A B B A over the whole list): drift in the GPU's state shows as a difference
    std::printf("-- forward\n");
    for (const Var& v : vars) run_var(c, v, reps, s, scratch);
    std::printf("-- backward\n");
    for (size_t i = vars.size(); i-- > 0;) run_var(c, vars[i], reps, s, scratch);
    const lab::Timing raw2 = lab::raw_read(c.wbuf, c.wbytes, scratch, 20);
    std::printf("raw read again at the end: best %.3f ms\n", raw2.best_ms);
    std::printf("-- summary: means of the two passes; 'at floor' = %.3f ms + over raw\n", floor_ms);
    for (const Var& v : vars) {
        double sm = 0, so = 0;
        int n = 0, S = 0;
        for (const Med& m : g_medians)
            if (m.name == v.name) sm += m.med, so += m.over, ++n, S = m.S;
        if (!n) continue;
        sm /= n, so /= n;
        std::printf("SUMMARY %-48s | median %7.3f ms | over raw %+6.3f ms (%+5.1f %%) | at floor %7.3f ms | %+5.2f us/boundary\n", v.name.c_str(), sm, so,
                    100.0 * so / floor_ms, floor_ms + so, so * 1000.0 / (S - 1));
    }
    return g_fail ? 1 : 0;
}

static std::vector<Var> default_vars() {
    std::vector<Var> v;
    auto add = [&](const char* n, int list, int mode, int sync, bool pre, int G, int pf, int pfm = 1, int pad = 0, int tpf = 0, int tpfm = 0) {
        v.push_back(Var{n, list, mode, sync, pre, G, pf, pfm, pad, tpf, tpfm});
    };
    // split list: 5 stages per sublayer, as separate kernels would be. "pad 25K": 25 KB of dynamic shared memory
    // per separate CTA (31 KB in all), which changes how the CTAs of overlapping PDL kernels share the SMs.
    // "small-pf": the small kernels fetch the next product's first 64 KB per CTA slice into L2.
    add("split  1 graph plain        G96", 0, 0, 0, true, 96, 0);
    add("split  2 graph PDL          G96 no prefetch", 0, 1, 0, false, 96, 0);
    add("split  2 graph PDL          G96 regs", 0, 1, 0, true, 96, 0);
    add("split  2 graph PDL          G96 regs pad 25K", 0, 1, 0, true, 96, 0, 1, 25600);
    add("split  2 graph PDL          G96 regs+L2 32K pad 25K", 0, 1, 0, true, 96, 32768, 1, 25600);
    add("split  2 graph PDL          G96 regs pad 25K small-pf", 0, 1, 0, true, 96, 0, 1, 25600, 65536, 1);
    add("split  2 graph PDL          G96 regs pad 40K", 0, 1, 0, true, 96, 0, 1, 40960);
    add("split  2 graph PDL          G96 regs+L2 32K pad 40K", 0, 1, 0, true, 96, 32768, 1, 40960);
    add("split  2 graph PDL          G192 regs", 0, 1, 0, true, 192, 0);
    add("split  3 persist grid.sync  G96", 0, 2, 0, false, 96, 0);
    add("split  3 persist atomic     G96", 0, 2, 1, false, 96, 0);
    add("split  4 persist atomic     G96 regs", 0, 2, 1, true, 96, 0);
    add("split  4 persist atomic     G96 regs+L2 16K", 0, 2, 1, true, 96, 16384);
    add("split  4 persist atomic     G96 regs+L2 64K", 0, 2, 1, true, 96, 65536);
    add("split  4 persist atomic     G96 regs+L2 256K", 0, 2, 1, true, 96, 262144);
    add("split  4 persist atomic     G48 regs+L2 64K", 0, 2, 1, true, 48, 65536);
    add("split  4 persist atomic     G144 regs+L2 64K", 0, 2, 1, true, 144, 65536);
    add("split  4 persist atomic     G144 regs+L2 256K", 0, 2, 1, true, 144, 262144);
    add("split  4 persist grid.sync  G96 regs+L2 64K", 0, 2, 0, true, 96, 65536);
    add("split  5 persist flag       G144 regs+L2 64K", 0, 2, 2, true, 144, 65536);
    // fused list: norm and act done redundantly by every CTA in the GEMV's prologue, residual in its epilogue
    add("fused  2 graph PDL          G96 regs", 1, 1, 0, true, 96, 0);
    add("fused  4 persist atomic     G144 regs+L2 64K", 1, 2, 1, true, 144, 65536);
    // GEMVs alone, no tiny stages: the product kernel's own speed with boundaries (output unchecked)
    add("gemvs  2 graph PDL          G96 regs pad 25K", 2, 1, 0, true, 96, 0, 1, 25600);
    add("gemvs  2 graph PDL          G96 regs pad 40K", 2, 1, 0, true, 96, 0, 1, 40960);
    add("gemvs  4 persist atomic     G144 regs+L2 64K", 2, 2, 1, true, 144, 65536);
    return v;
}

// How evenly the CTAs of each GEMV spread over the 48 SMs when PDL kernels overlap, by the shared memory per CTA.
static int resid_mode(const Cfg& cfg) {
    Chain c;
    c.cfg = cfg;
    build(c);
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    const int S = static_cast<int>(c.split.size());
    for (int pad : {0, 25600, 40960}) {
        for (bool pdl : {false, true}) {
            g_pad = pad;
            cudaGraph_t g;
            CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            for (int i = 0; i < S; ++i) {
                const bool p = pdl && i > 0;
                const int k = c.split[i].kind;
                if (k == kGemv) launch(k_gemv<true>, 96, p, false, s, c.d_split, i, c.b, 0, 1);
                else if (k == kNorm || k == kAct) launch(k_tiny, 1, p, false, s, c.d_split, i, c.b, 0, 0, 96);
                else launch(k_elem, (c.b.D + kT - 1) / kT, p, false, s, c.d_split, i, c.b, 0, 0, 96);
            }
            CK(cudaStreamEndCapture(s, &g));
            cudaGraphExec_t ex;
            CK(cudaGraphInstantiate(&ex, g, 0));
            for (int r = 0; r < 3; ++r) CK(cudaGraphLaunch(ex, s));
            CK(cudaStreamSynchronize(s));
            std::vector<unsigned> zero(kHistStages * 48, 0);
            CK(cudaMemcpyToSymbol(g_hist, zero.data(), zero.size() * 4));
            const int on = 1, off = 0;
            CK(cudaMemcpyToSymbol(g_hist_on, &on, 4));
            CK(cudaGraphLaunch(ex, s));
            CK(cudaStreamSynchronize(s));
            CK(cudaMemcpyToSymbol(g_hist_on, &off, 4));
            std::vector<unsigned> h(kHistStages * 48);
            CK(cudaMemcpyFromSymbol(h.data(), g_hist, h.size() * 4));
            int ngemv = 0, uneven = 0;
            double sum_max = 0, sum_idle = 0;
            unsigned worst = 0;
            for (int i = 0; i < S; ++i) {
                if (c.split[i].kind != kGemv) continue;
                unsigned mx = 0, idle = 0;
                for (int m = 0; m < 48; ++m) mx = std::max(mx, h[i * 48 + m]), idle += h[i * 48 + m] == 0;
                ++ngemv, sum_max += mx, sum_idle += idle, uneven += mx > 2, worst = std::max(worst, mx);
            }
            std::printf("RESULT resid pad %5d B %-5s | GEMVs of 96 CTAs: mean of the busiest SM's CTAs %.2f (even: 2), worst %u, "
                        "SMs without a CTA %.1f on average, GEMVs with an SM of 3+ CTAs: %d of %d\n",
                        pad, pdl ? "PDL" : "plain", sum_max / ngemv, worst, sum_idle / ngemv, uneven, ngemv);
            std::fflush(stdout);
            CK(cudaGraphExecDestroy(ex));
            CK(cudaGraphDestroy(g));
        }
    }
    g_pad = 0;
    return 0;
}

static int barrier_mode() {
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    Sync* sy;
    CK(cudaMalloc(&sy, sizeof(Sync)));
    const int S = 2000;
    for (int G : {48, 96, 192}) {
        auto time_graph = [&](const char* name, auto&& capture) {
            cudaGraph_t g;
            CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            capture();
            CK(cudaStreamEndCapture(s, &g));
            cudaGraphExec_t ex;
            CK(cudaGraphInstantiate(&ex, g, 0));
            CK(cudaGraphUpload(ex, s));
            const lab::Timing t = lab::time_gpu([&] { CK(cudaGraphLaunch(ex, s)); }, 20, s);
            std::printf("RESULT %-44s G %3d | %d stages | median %7.3f ms | %6.3f us per boundary (best %6.3f)\n", name, G, S, t.median_ms,
                        t.median_ms * 1000.0 / S, t.best_ms * 1000.0 / S);
            std::fflush(stdout);
            CK(cudaGraphExecDestroy(ex));
            CK(cudaGraphDestroy(g));
        };
        time_graph("empty kernels, graph plain", [&] {
            for (int i = 0; i < S; ++i) launch(k_empty, G, false, false, s, 0);
        });
        time_graph("empty kernels, graph PDL", [&] {
            for (int i = 0; i < S; ++i) launch(k_empty, G, i > 0, false, s, 0);
        });
        time_graph("persistent, grid.sync", [&] {
            CK(cudaMemsetAsync(sy, 0, sizeof(Sync), s));
            launch(k_empty_persist<0>, G, false, true, s, S, sy);
        });
        time_graph("persistent, atomic barrier", [&] {
            CK(cudaMemsetAsync(sy, 0, sizeof(Sync), s));
            launch(k_empty_persist<1>, G, false, true, s, S, sy);
        });
        time_graph("persistent, all->CTA0->flag->all", [&] {
            CK(cudaMemsetAsync(sy, 0, sizeof(Sync), s));
            launch(k_empty_persist<2>, G, false, true, s, S, sy);
        });
    }
    return 0;
}

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "check";
    print_regs();
    int smsm = 0, l2 = 0;
    CK(cudaDeviceGetAttribute(&smsm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, 0));
    CK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, 0));
    std::printf("shared memory per SM %d KB, L2 %d KB\n", smsm / 1024, l2 / 1024);
    if (mode == "barrier") return barrier_mode();
    if (mode == "resid") return resid_mode(Cfg{"nano", 3072, {1024, 2048, 4096, 6144, 8192, 12288}, 120});
    const Cfg nano{"nano", 3072, {1024, 2048, 4096, 6144, 8192, 12288}, 120};
    const Cfg small{"small", 1024, {1024, 2048, 4096, 8192}, 120};
    const Cfg check{"check", 1024, {1024, 2048, 6144, 12288}, 8};
    if (mode == "nano") return chain_mode(nano, default_vars(), 19);
    if (mode == "small") return chain_mode(small, default_vars(), 25);
    if (mode == "check") return chain_mode(check, default_vars(), 5);
    std::printf("usage: lab_mk check|nano|small|barrier|resid\n");
    return 2;
}
