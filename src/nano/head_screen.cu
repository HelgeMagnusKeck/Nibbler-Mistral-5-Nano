// head_screen.cu - the head screen's kernels (head_screen.h): the load-time build (NVFP4 of the K8 head's values and
// the per-id bound), and per decode step the row prep, the seeds, the survivors' collection, and the rescoring's
// gather and scatter around kern/prod's own K8 product. Simple kernels: they read a few MB per step.
#include "src/nano/head_screen.h"

#include <cuda_fp16.h>

#include <cmath>

#include "src/load/fragment.h"
#include "src/nano/convert.h"
#include "src/nano/dims.h"
#include "src/nano/pdl.cuh"

namespace fp4::nano {

namespace {

constexpr int kBlocks16 = kDim / 16;   // 192 NVFP4 blocks per row
constexpr uint64_t kCodes = static_cast<uint64_t>(kVocab) * kDim / 2;
constexpr uint64_t kScales = static_cast<uint64_t>(kVocab) * kDim / 16;
constexpr uint64_t kBoundAt = kCodes + kScales;
constexpr uint64_t kWordsAt = kBoundAt + static_cast<uint64_t>(kVocab) * 4;

// --------------------------------------------------------------------------------------------------- build

// Row v (one CTA, a thread per block of 16): |q| max times the row scale, the largest value of the K8 head.
__global__ void __launch_bounds__(kBlocks16) amax_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scale,
                                                         unsigned* amax_bits) {
    const int v = blockIdx.x, t = threadIdx.x;
    const uint4 u = *reinterpret_cast<const uint4*>(w + kern::k8_offset(v, 16 * t, kDim));
    const uint32_t b[4] = {u.x, u.y, u.z, u.w};
    int m = 0;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) m = max(m, abs(static_cast<int>((b[i] >> (8 * j)) & 255u) - 128));
    for (int o = 16; o > 0; o >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
    __shared__ int wm[kBlocks16 / 32];
    if ((t & 31) == 0) wm[t >> 5] = m;
    __syncthreads();
    if (t == 0) {
        for (int i = 1; i < kBlocks16 / 32; ++i) m = max(m, wm[i]);
        const float a = static_cast<float>(m) * scale[v];
        atomicMax(amax_bits, __float_as_uint(a));   // non-negative floats order as their bits
    }
}

__device__ double block_sum(double x, double* sh) {
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    const int t = threadIdx.x;
    if ((t & 31) == 0) sh[t >> 5] = x;
    __syncthreads();
    double s = 0.0;
    for (int i = 0; i < kBlocks16 / 32; ++i) s += sh[i];
    __syncthreads();
    return s;
}

// Row v: the NVFP4 blocks of its K8 values (codes and scale bytes in fragment order) and E_v (head_screen.h).
__global__ void __launch_bounds__(kBlocks16) build_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scale,
                                                          const unsigned* amax_bits, uint8_t* __restrict__ codes,
                                                          uint8_t* __restrict__ scales, float* __restrict__ bound, float* scale2_out) {
    __shared__ double sh[kBlocks16 / 32];
    const int v = blockIdx.x, t = threadIdx.x;
    const float scale2 = nvfp4_scale2(__uint_as_float(*amax_bits));
    if (v == 0 && t == 0) *scale2_out = scale2;
    const float s = scale[v];
    const uint4 u = *reinterpret_cast<const uint4*>(w + kern::k8_offset(v, 16 * t, kDim));
    const uint32_t b[4] = {u.x, u.y, u.z, u.w};
    int q[16];
    float x[16];
    for (int j = 0; j < 16; ++j) {
        q[j] = static_cast<int>((b[j >> 2] >> (8 * (j & 3))) & 255u) - 128;   // excess-128 (k8.h)
        x[j] = static_cast<float>(q[j]) * s;
    }
    uint32_t c[2];
    const uint8_t sb = nvfp4_block(x, scale2, true, c);
    scales[load::frag_scale_byte(static_cast<uint32_t>(v), static_cast<uint32_t>(t), kDim)] = sb;
    *reinterpret_cast<uint32_t*>(codes + load::frag_code_word(static_cast<uint32_t>(v), 8u * t, kDim)) = c[0];
    *reinterpret_cast<uint32_t*>(codes + load::frag_code_word(static_cast<uint32_t>(v), 8u * t + 4u, kDim)) = c[1];
    // exact values in double: w8 = s q (the K8 product's real value), w4 = e2m1 e4m3 scale2 (the screen's)
    const double sv = static_cast<double>(e4m3_value(sb)) * static_cast<double>(scale2);
    double r2 = 0.0, a2 = 0.0, b2 = 0.0;
    for (int j = 0; j < 16; ++j) {
        const double w8 = static_cast<double>(q[j]) * static_cast<double>(s);
        const double w4 = static_cast<double>(e2m1_value((c[j >> 3] >> (4 * (j & 7))) & 15u)) * sv;
        r2 += (w8 - w4) * (w8 - w4), a2 += w8 * w8, b2 += w4 * w4;
    }
    r2 = block_sum(r2, sh);
    a2 = block_sum(a2, sh);
    b2 = block_sum(b2, sh);
    if (t == 0) bound[v] = __double2float_ru((sqrt(r2) + 1e-3 * (sqrt(a2) + sqrt(b2))) * (1.0 + 1e-6));
}

// --------------------------------------------------------------------------------------------------- decode

constexpr int kRowThreads = 256;

// f16 of a bf16 value is exact unless it lies above f16's range (flagged) or below its normal range (an error of at
// most 2^-25 per value, |dy| <= 2^-25 sqrt(K) ||w4|| < 2e-6 ||w4||: inside E_v's 1e-3 ||w4|| X margin, X >= 1).
__global__ void __launch_bounds__(kRowThreads) prep_kernel(const uint16_t* __restrict__ x, uint16_t* __restrict__ x16, float* __restrict__ xn,
                                                           int32_t* __restrict__ count) {
    k::pdl_begin();
    __shared__ double sh[kRowThreads / 32];
    __shared__ int bad_s;
    const int r = blockIdx.x, t = threadIdx.x;
    if (t == 0) bad_s = 0, count[r] = 0;
    __syncthreads();
    const uint16_t* a = x + static_cast<size_t>(r) * kDim;
    __half* o = reinterpret_cast<__half*>(x16) + static_cast<size_t>(r) * kDim;
    double s = 0.0;
    bool bad = false;
    for (int i = t; i < kDim; i += kRowThreads) {
        const float v = __uint_as_float(static_cast<uint32_t>(a[i]) << 16);
        const float m = fabsf(v);
        bad = bad || !(m <= 65504.f);
        o[i] = __float2half_rn(v);
        s += static_cast<double>(v) * v;
    }
    if (bad) bad_s = 1;
    for (int k = 16; k > 0; k >>= 1) s += __shfl_xor_sync(0xffffffffu, s, k);
    if ((t & 31) == 0) sh[t >> 5] = s;
    __syncthreads();
    if (t == 0) {
        double tot = 0.0;
        for (int i = 0; i < kRowThreads / 32; ++i) tot += sh[i];
        const float X = __double2float_ru(fmax(1.0, sqrt(tot) * (1.0 + 1e-6)));
        xn[r] = bad_s ? INFINITY : X;
    }
}

// The seeds in two passes (one CTA per row over all 262,144 values took 290 us): the 4 best of each 4,096 ids, then
// the 4 best of those 256. Order: larger value first, ties to the lower id; NaN never picked.
constexpr int kSeedThreads = 256, kSeedIds = 4096, kSeedParts = kVocab / kSeedIds;
struct SeedPick {
    float v;
    int i;
};

// The 4 best of the CTA's candidates (thread t: values vs, ids is; ids < 0 and NaN values never picked) in one pass
// (lever 45, as Qwen's head tau: a sort instead of rank rounds): each thread keeps its own 4 best, sorted; the lists
// meet in a butterfly over the warp and then over the warps, two sorted lists of 4 giving the 4 best of both by a
// bitonic step (the first of one against the last of the other, ...) and a sort of 4. Order: larger value first, ties
// to the lower id: a strict order on distinct ids, so this is the set and order the 4 argmax rounds took before (the
// same picks; exhausted places {-inf, -1}).
struct Best4 {
    float v[kScreenSeeds];
    int i[kScreenSeeds];
};

__device__ __forceinline__ bool seed_better(float va, int ia, float vb, int ib) { return va > vb || (va == vb && ia < ib); }

__device__ __forceinline__ void seed_cx(Best4& b, int x, int y) {   // b.(x) before b.(y)
    if (seed_better(b.v[y], b.i[y], b.v[x], b.i[x])) {
        const float tv = b.v[x];
        const int ti = b.i[x];
        b.v[x] = b.v[y], b.i[x] = b.i[y], b.v[y] = tv, b.i[y] = ti;
    }
}

// a, o sorted: a becomes the 4 best of both, sorted
__device__ __forceinline__ void seed_merge(Best4& a, const Best4& o) {
#pragma unroll
    for (int k = 0; k < kScreenSeeds; ++k)
        if (seed_better(o.v[kScreenSeeds - 1 - k], o.i[kScreenSeeds - 1 - k], a.v[k], a.i[k]))
            a.v[k] = o.v[kScreenSeeds - 1 - k], a.i[k] = o.i[kScreenSeeds - 1 - k];
    seed_cx(a, 0, 2), seed_cx(a, 1, 3);
    seed_cx(a, 0, 1), seed_cx(a, 2, 3);
}

__device__ __forceinline__ void seed_shfl_merge(Best4& a, int lanemask) {
    Best4 o;
#pragma unroll
    for (int k = 0; k < kScreenSeeds; ++k)
        o.v[k] = __shfl_xor_sync(0xffffffffu, a.v[k], lanemask), o.i[k] = __shfl_xor_sync(0xffffffffu, a.i[k], lanemask);
    seed_merge(a, o);
}

template <int per>
__device__ void best4(const float (&vs)[per], const int (&is)[per], SeedPick* out) {
    __shared__ Best4 warp_best[kSeedThreads / 32];
    const int t = threadIdx.x, lane = t & 31;
    Best4 b;
#pragma unroll
    for (int k = 0; k < kScreenSeeds; ++k) b.v[k] = -INFINITY, b.i[k] = 0x7fffffff;
#pragma unroll
    for (int j = 0; j < per; ++j) {
        const float v = vs[j];
        const int id = is[j];
        if (id < 0 || v != v || !seed_better(v, id, b.v[kScreenSeeds - 1], b.i[kScreenSeeds - 1])) continue;
        b.v[kScreenSeeds - 1] = v, b.i[kScreenSeeds - 1] = id;
        seed_cx(b, 2, 3), seed_cx(b, 1, 2), seed_cx(b, 0, 1);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) seed_shfl_merge(b, o);
    if (lane == 0) warp_best[t >> 5] = b;
    __syncthreads();
    if (t < 32) {
        constexpr int kWarps = kSeedThreads / 32;
        if (lane < kWarps) b = warp_best[lane];
        else
#pragma unroll
            for (int k = 0; k < kScreenSeeds; ++k) b.v[k] = -INFINITY, b.i[k] = 0x7fffffff;
#pragma unroll
        for (int o = kWarps / 2; o > 0; o >>= 1) seed_shfl_merge(b, o);
        if (lane < kScreenSeeds) {
            float v = b.v[0];
            int id = b.i[0];
#pragma unroll
            for (int k = 1; k < kScreenSeeds; ++k)
                if (lane == k) v = b.v[k], id = b.i[k];
            out[lane] = SeedPick{v, id < kVocab ? id : -1};   // none left (NaN): -1
        }
    }
    __syncthreads();
}

__global__ void __launch_bounds__(kSeedThreads) seeds_part_kernel(const float* __restrict__ y, int ldy, SeedPick* __restrict__ part) {
    k::pdl_begin();
    const int r = blockIdx.y, b = blockIdx.x, t = threadIdx.x;
    const float* l = y + static_cast<size_t>(r) * ldy + b * kSeedIds;
    constexpr int per = kSeedIds / kSeedThreads;
    float vs[per];
    int is[per];
    for (int j = 0; j < per; ++j) vs[j] = l[t + j * kSeedThreads], is[j] = b * kSeedIds + t + j * kSeedThreads;
    best4<per>(vs, is, part + (static_cast<size_t>(r) * kSeedParts + b) * kScreenSeeds);
}

__global__ void __launch_bounds__(kSeedThreads) seeds_merge_kernel(const SeedPick* __restrict__ part, int32_t* __restrict__ seeds) {
    k::pdl_begin();
    __shared__ SeedPick best[kScreenSeeds];
    const int r = blockIdx.x, t = threadIdx.x;
    constexpr int per = kSeedParts * kScreenSeeds / kSeedThreads;
    float vs[per];
    int is[per];
    for (int j = 0; j < per; ++j) {
        const SeedPick p = part[static_cast<size_t>(r) * kSeedParts * kScreenSeeds + t + j * kSeedThreads];
        vs[j] = p.v, is[j] = p.i;
    }
    best4<per>(vs, is, best);
    // a row of NaN (no pick): any id; the bound then keeps every id and the row reads the full head
    if (t < kScreenSeedRows) {
        const int k = t < kScreenSeeds && best[t].i >= 0 ? t : 0;
        seeds[r * kScreenSeedRows + t] = best[k].i >= 0 ? best[k].i : 0;
    }
}

constexpr int kCollectThreads = 256, kCollectIds = 4096;

__global__ void __launch_bounds__(kCollectThreads) collect_kernel(const float* __restrict__ y, int ldy, const float* __restrict__ bound,
                                                                  const float* __restrict__ xn, const float* __restrict__ seedz, int ldz,
                                                                  const float* __restrict__ margin, int32_t* __restrict__ list, int cap,
                                                                  int32_t* __restrict__ count) {
    k::pdl_begin();
    const int r = blockIdx.y, t = threadIdx.x, lane = t & 31;
    const float* z = seedz + static_cast<size_t>(r) * ldz + r * kScreenSeedRows;
    float L = z[0];
    for (int j = 1; j < kScreenSeeds; ++j) L = fmaxf(L, z[j]);   // NaN in z: L NaN, every id survives below
    // |L| < 1024 and every upper bound < 1536 (else the full head): then |M| < 1536, and the sampler's f32 floor
    // max + rel lies within 2^-24 1536 < 1e-4 of its exact value, inside screen_margin's slack
    const double thr = fabsf(L) < 1024.f ? static_cast<double>(L) - static_cast<double>(margin[r]) : -INFINITY;
    const double X = xn[r];
    const float* l = y + static_cast<size_t>(r) * ldy;
    int32_t* out = list + static_cast<size_t>(r) * cap;
    const int v0 = blockIdx.x * kCollectIds;
    for (int i = t; i < kCollectIds; i += kCollectThreads) {
        const int v = v0 + i;
        const double ub = static_cast<double>(l[v]) + static_cast<double>(bound[v]) * X;
        const bool keep = !(ub < thr);   // NaN anywhere: kept
        if (!(ub < 1536.0)) atomicMax(count + r, 1 << 30);   // over any cap: the full head (rare; atomicAdds stay < 2^31)
        const unsigned m = __ballot_sync(0xffffffffu, keep);
        if (!m) continue;
        int base = 0;
        if (lane == 0) base = atomicAdd(count + r, __popc(m));
        base = __shfl_sync(0xffffffffu, base, 0);
        const int k = base + __popc(m & ((1u << lane) - 1u));
        if (keep && k < cap) out[k] = v;
    }
}

__global__ void finish_kernel(int n, int32_t* list, int cap, const int32_t* count, int32_t* out) {
    k::pdl_begin();
    const int r = threadIdx.x;
    if (r >= n) return;
    const int c = count[r];
    out[r] = c;
    if (c < 1 || c > cap) return;
    int32_t* l = list + static_cast<size_t>(r) * cap;
    const int end = (c + 15) / 16 * 16;
    for (int k = c; k < end && k < cap; ++k) l[k] = l[0];
}

// One CTA per destination row: segment found by its offset (few segments), the source row's 16-byte pieces copied.
__global__ void gather_kernel(const uint8_t* __restrict__ src, const float* __restrict__ ssrc, const int32_t* __restrict__ list, int cap,
                              const k::ScreenSegs g, uint8_t* __restrict__ dst, float* __restrict__ sdst) {
    k::pdl_begin();
    const int d = blockIdx.x;
    int i = 0;
    while (i + 1 < g.n && g.off[i + 1] <= d) ++i;
    const int from = list[static_cast<size_t>(g.row[i]) * cap + g.lo[i] + (d - g.off[i])];
    for (int c = threadIdx.x * 16; c < kDim; c += blockDim.x * 16)
        *reinterpret_cast<uint4*>(dst + kern::k8_offset(d, c, kDim)) = *reinterpret_cast<const uint4*>(src + kern::k8_offset(from, c, kDim));
    if (threadIdx.x == 0) sdst[d] = ssrc[from];
}

__global__ void scatter_kernel(const float* __restrict__ z, const int32_t* __restrict__ list, int cap, const k::ScreenSegs g,
                               float* __restrict__ logits, int ld) {
    k::pdl_begin();
    const int i = blockIdx.y;
    const int32_t* l = list + static_cast<size_t>(g.row[i]) * cap + g.lo[i];
    float* out = logits + static_cast<size_t>(g.row[i]) * ld;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < g.cnt[i]; j += gridDim.x * blockDim.x) out[l[j]] = z[g.off[i] + j];
}

}  // namespace

size_t head_screen_bytes() { return kWordsAt + 256; }

cudaError_t head_screen_build(const kern::K8Matrix& head, void* region, HeadScreen& out, cudaStream_t s) {
    if (head.M != kVocab || head.K != kDim || !head.w || !head.scale || !region) return cudaErrorInvalidValue;
    auto* base = static_cast<uint8_t*>(region);
    auto* words = reinterpret_cast<unsigned*>(base + kWordsAt);   // [0] amax bits, [1] scale2
    cudaError_t e = cudaMemsetAsync(words, 0, 8, s);
    if (e != cudaSuccess) return e;
    amax_kernel<<<kVocab, kBlocks16, 0, s>>>(head.w, head.scale, words);
    if ((e = cudaGetLastError()) != cudaSuccess) return e;
    build_kernel<<<kVocab, kBlocks16, 0, s>>>(head.w, head.scale, words, base, base + kCodes, reinterpret_cast<float*>(base + kBoundAt),
                                              reinterpret_cast<float*>(words + 1));
    if ((e = cudaGetLastError()) != cudaSuccess) return e;
    float scale2 = 0.f;
    if ((e = cudaMemcpyAsync(&scale2, words + 1, 4, cudaMemcpyDeviceToHost, s)) != cudaSuccess) return e;
    if ((e = cudaStreamSynchronize(s)) != cudaSuccess) return e;
    out.m = kern::ProdMatrix{kern::WFmt::nvfp4, kVocab, kDim, kern::prod_chains(kern::WFmt::nvfp4, kVocab, kDim), base, base + kCodes, scale2};
    out.bound = reinterpret_cast<const float*>(base + kBoundAt);
    return cudaSuccess;
}

namespace k {

cudaError_t screen_prep(const uint16_t* x, int n, uint16_t* x16, float* xn, int32_t* count, cudaStream_t s) {
    if (n <= 0) return cudaSuccess;
    go(prep_kernel, n, kRowThreads, 0, s, x, x16, xn, count);
    return cudaGetLastError();
}

size_t screen_seed_scratch(int n) { return static_cast<size_t>(n) * kSeedParts * kScreenSeeds * sizeof(SeedPick); }

cudaError_t screen_seeds(const float* y, int ldy, int n, void* scratch, int32_t* seeds, cudaStream_t s) {
    if (n <= 0) return cudaSuccess;
    auto* part = static_cast<SeedPick*>(scratch);
    go(seeds_part_kernel, dim3(kSeedParts, static_cast<unsigned>(n)), kSeedThreads, 0, s, y, ldy, part);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;
    go(seeds_merge_kernel, n, kSeedThreads, 0, s, part, seeds);
    return cudaGetLastError();
}

cudaError_t screen_collect(const float* y, int ldy, int n, const float* bound, const float* xn, const float* seedz, int ldz,
                           const float* margin, int32_t* list, int cap, int32_t* count, cudaStream_t s) {
    if (n <= 0) return cudaSuccess;
    return go(collect_kernel, dim3(kVocab / kCollectIds, static_cast<unsigned>(n)), kCollectThreads, 0, s, y, ldy, bound, xn, seedz, ldz,
              margin, list, cap, count);
}

cudaError_t screen_finish(int n, int32_t* list, int cap, const int32_t* count, int32_t* out, cudaStream_t s) {
    if (n <= 0) return cudaSuccess;
    if (n > 1024) return cudaErrorInvalidValue;
    go(finish_kernel, 1, 1024, 0, s, n, list, cap, count, out);
    return cudaGetLastError();
}

cudaError_t screen_gather(const kern::K8Matrix& head, const int32_t* list, int cap, const ScreenSegs& g, uint8_t* dst_w,
                          float* dst_scale, cudaStream_t s) {
    if (g.n <= 0) return cudaSuccess;
    const int rows = g.off[g.n - 1] + (g.cnt[g.n - 1] + 15) / 16 * 16;
    go(gather_kernel, rows, 192, 0, s, head.w, head.scale, list, cap, g, dst_w, dst_scale);
    return cudaGetLastError();
}

cudaError_t screen_scatter(const float* z, const int32_t* list, int cap, const ScreenSegs& g, float* logits, int ld, cudaStream_t s) {
    if (g.n <= 0) return cudaSuccess;
    int most = 1;
    for (int i = 0; i < g.n; ++i) most = most > g.cnt[i] ? most : g.cnt[i];
    go(scatter_kernel, dim3(static_cast<unsigned>((most + 255) / 256), static_cast<unsigned>(g.n)), 256, 0, s, z, list, cap, g, logits, ld);
    return cudaGetLastError();
}

}  // namespace k

}  // namespace fp4::nano
