// head_screen.cu - the head screen's kernels (head_screen.h): the load-time build (NVFP4 of the K8 head's values and
// the per-id bound), and per decode step the row prep, the seeds, the survivors' collection, and the rescoring's
// gather and scatter around kern/prod's own K8 product. Simple kernels: they read a few MB per step.
#include "src/nano/head_screen.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>

#include "src/load/fragment.h"
#include "src/nano/convert.h"
#include "src/nano/dims.h"
#include "src/nano/pdl.cuh"

namespace fp4::nano {

namespace {

constexpr int kBlocks16 = kDim / 16;   // 192 NVFP4 blocks per row (Flash 352)
// The f32 sums of both products against their exact values: kDim additions at <= 2 ulp (2^-22) each, at most
// kDim 2^-22 sum_j |a_j| (Nano 7.3e-4, Flash 1.34e-3); E_v takes this constant times (||w8|| + ||w4||).
constexpr double kSumErr = kDim <= 3072 ? 1e-3 : 2e-3;
static_assert(kDim * 0x1p-22 < kSumErr, "the head screen's bound covers the sums' rounding at this width");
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

// The int4 screen's scale2 (lever 92): its largest block gets the scale 112 for levels up to 7.5 s (kern/prod's int4
// decode needs scales of at most 125). 112 = 448 / 4: the study's scales (448 at the top) two binades lower, the same
// values times scale2 for every block above E4M3's subnormals (2^-6, 13 binades below the top).
__host__ __device__ inline float int4_scale2(float amax) { return amax > 0.f ? amax / 840.f : 1.f; }

// One int4 block of 16 values (the lever 8 study's quantizer): for f = 0.7, 0.8, 0.9, 1 the scale byte e4m3(f amax /
// 7.5 / scale2) (at most 112: 0x6E) and codes u = clamp(floor(x / s), -8, 7) + 8, the nearest mid-rise levels
// (u - 7.5) s; the f of least squared error, the first of equals. Returns the scale byte; u[j] the codes (8 under a
// zero scale: value 0).
__device__ uint8_t int4_block(const float x[16], float scale2, uint32_t u[16]) {
    float a = 0.f;
    for (int j = 0; j < 16; ++j) a = fmaxf(a, fabsf(x[j]));
    uint8_t best = 0;
    float best_err = INFINITY;
    for (int i = 0; i < 4; ++i) {
        const float f = 0.7f + 0.1f * static_cast<float>(i);
        const uint8_t b = static_cast<uint8_t>(min(static_cast<int>(e4m3_rn(f * a / 7.5f / scale2)), 0x6E));
        const float sv = e4m3_value(b) * scale2;
        float err = 0.f;
        for (int j = 0; j < 16; ++j) {
            const float c = sv > 0.f ? fminf(fmaxf(floorf(x[j] / sv), -8.f), 7.f) : 0.f;
            const float d = x[j] - (c + 0.5f) * sv;
            err = err + d * d;
        }
        if (err < best_err) best_err = err, best = b;
    }
    const float sv = e4m3_value(best) * scale2;
    for (int j = 0; j < 16; ++j)
        u[j] = sv > 0.f ? static_cast<uint32_t>(fminf(fmaxf(floorf(x[j] / sv), -8.f), 7.f) + 8.f) : 8u;
    return best;
}

// Row v: the screen blocks of its K8 values (codes and scale bytes in fragment order) and E_v (head_screen.h). NVFP4,
// or with I4 the int4 levels (kern/prod WFmt::int4: a code word's values 2p, 2p + 1 at its nibbles p, 4 + p).
template <bool I4>
__global__ void __launch_bounds__(kBlocks16) build_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scale,
                                                          const unsigned* amax_bits, uint8_t* __restrict__ codes,
                                                          uint8_t* __restrict__ scales, float* __restrict__ bound, float* scale2_out) {
    __shared__ double sh[kBlocks16 / 32];
    const int v = blockIdx.x, t = threadIdx.x;
    const float scale2 = I4 ? int4_scale2(__uint_as_float(*amax_bits)) : nvfp4_scale2(__uint_as_float(*amax_bits));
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
    uint32_t c[2] = {0, 0}, u4[16] = {};
    uint8_t sb;
    if constexpr (I4) {
        sb = int4_block(x, scale2, u4);
        for (int j = 0; j < 16; ++j) c[j >> 3] |= u4[j] << ((j & 1) ? 16 + 2 * (j & 6) : 2 * (j & 6));
    } else {
        sb = nvfp4_block(x, scale2, true, c);
    }
    scales[load::frag_scale_byte(static_cast<uint32_t>(v), static_cast<uint32_t>(t), kDim)] = sb;
    *reinterpret_cast<uint32_t*>(codes + load::frag_code_word(static_cast<uint32_t>(v), 8u * t, kDim)) = c[0];
    *reinterpret_cast<uint32_t*>(codes + load::frag_code_word(static_cast<uint32_t>(v), 8u * t + 4u, kDim)) = c[1];
    // exact values in double: w8 = s q (the K8 product's real value), w4 = e2m1 (or u - 7.5) e4m3 scale2 (the screen's)
    const double sv = static_cast<double>(e4m3_value(sb)) * static_cast<double>(scale2);
    double r2 = 0.0, a2 = 0.0, b2 = 0.0;
    for (int j = 0; j < 16; ++j) {
        const double w8 = static_cast<double>(q[j]) * static_cast<double>(s);
        const double w4 = (I4 ? static_cast<double>(u4[j]) - 7.5 : static_cast<double>(e2m1_value((c[j >> 3] >> (4 * (j & 7))) & 15u))) * sv;
        r2 += (w8 - w4) * (w8 - w4), a2 += w8 * w8, b2 += w4 * w4;
    }
    r2 = block_sum(r2, sh);
    a2 = block_sum(a2, sh);
    b2 = block_sum(b2, sh);
    if (t == 0) bound[v] = __double2float_ru((sqrt(r2) + kSumErr * (sqrt(a2) + sqrt(b2))) * (1.0 + 1e-6));
}

// --------------------------------------------------------------------------------------------------- decode

constexpr int kRowThreads = 256;

// f16 of a bf16 value is exact unless it lies above f16's range (flagged) or below its normal range (an error of at
// most 2^-25 per value, |dy| <= 2^-25 sqrt(K) ||w4|| < 3e-6 ||w4|| up to K = 5,632: inside E_v's kSumErr ||w4|| X
// margin, X >= 1).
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

bool head_screen_int4() {
    static const bool i4 = [] {
        const char* v = std::getenv("NIBBLER_NANO_SCREEN_I4");
        return !(v && v[0] == '0');
    }();
    return i4;
}

cudaError_t head_screen_build(const kern::K8Matrix& head, void* region, HeadScreen& out, cudaStream_t s, bool i4) {
    if (head.M != kVocab || head.K != kDim || !head.w || !head.scale || !region) return cudaErrorInvalidValue;
    auto* base = static_cast<uint8_t*>(region);
    auto* words = reinterpret_cast<unsigned*>(base + kWordsAt);   // [0] amax bits, [1] scale2
    cudaError_t e = cudaMemsetAsync(words, 0, 8, s);
    if (e != cudaSuccess) return e;
    amax_kernel<<<kVocab, kBlocks16, 0, s>>>(head.w, head.scale, words);
    if ((e = cudaGetLastError()) != cudaSuccess) return e;
    const kern::WFmt fmt = i4 ? kern::WFmt::int4 : kern::WFmt::nvfp4;
    auto* bound = reinterpret_cast<float*>(base + kBoundAt);
    auto* scale2_out = reinterpret_cast<float*>(words + 1);
    if (i4) build_kernel<true><<<kVocab, kBlocks16, 0, s>>>(head.w, head.scale, words, base, base + kCodes, bound, scale2_out);
    else build_kernel<false><<<kVocab, kBlocks16, 0, s>>>(head.w, head.scale, words, base, base + kCodes, bound, scale2_out);
    if ((e = cudaGetLastError()) != cudaSuccess) return e;
    float scale2 = 0.f;
    if ((e = cudaMemcpyAsync(&scale2, words + 1, 4, cudaMemcpyDeviceToHost, s)) != cudaSuccess) return e;
    if ((e = cudaStreamSynchronize(s)) != cudaSuccess) return e;
    out.m = kern::ProdMatrix{fmt, kVocab, kDim, kern::prod_chains(fmt, kVocab, kDim), base, base + kCodes, scale2};
    out.bound = reinterpret_cast<const float*>(base + kBoundAt);
    return cudaSuccess;
}

namespace k {

// lab/screenrows (best of 10, one process, ms; NVFP4, prod_rows before): 17-32 rows prod() with 4 steps per load, 1.80
// against 1.84 at 32 (equal at 17-24); 33-64 the 128 x 64 tiles, 1.82-2.03 against 2.87-3.06 (prod_rows pads every count
// to 128 columns of 64 x 128 tiles); 65-96 the 256 x 96 tiles, 2.13-2.31 against 3.10-3.31; 97-128 256 x 128, 2.65-2.79
// against 3.26-3.43; above 128 rows 256 x 96 again in 2 or 3 column passes (144-192 rows 3.77-3.89 against 6.29-6.31,
// 224-264 5.45-5.55 against 6.43-9.33). Every form gave prod()'s bits at every count tried. The int4 screen takes the
// same forms: as fast to 64 rows, 0-7 % slower above (its decode has one more operation a pair).
cudaError_t screen_product(const HeadScreen& hs, const uint16_t* x16, int n, float* y, int ldy, cudaStream_t s) {
    static const bool on = [] {
        const char* e = std::getenv("NIBBLER_NANO_SCREEN_ROWS");
        return !(e && e[0] == '0');
    }();
    if (!on || n <= 16) return kern::prod_rows(hs.m, kern::XFmt::x16, x16, kDim, y, ldy, n, nullptr, s);
    if (n <= 32) return kern::prod(hs.m, kern::XFmt::x16, x16, kDim, y, ldy, n, nullptr, s, true, kern::ProdLaunch{0, 0, 4});
    const int shape = n <= 64 || hs.m.chains != 1 ? 2 : n <= 96 ? 4 : n <= 128 ? 5 : 4;
    return kern::prod_rows_tiles(hs.m, x16, kDim, y, ldy, n, nullptr, s, true, kern::ProdTileLaunch{shape});
}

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

cudaError_t screen_rescore(const kern::K8Matrix& head, const int32_t* list, int cap, const int32_t* count, int n, int C, const uint16_t* x,
                           int ldx, uint8_t* dst_w, float* dst_scale, float* z, float* logits, int ld, cudaStream_t s, bool pdl_products) {
    if (C < 16 || C % 16) return cudaErrorInvalidValue;
    ScreenSegs g;
    int fill = 0;
    auto flush = [&]() -> cudaError_t {
        if (g.n == 0) return cudaSuccess;
        cudaError_t e = screen_gather(head, list, cap, g, dst_w, dst_scale, s);
        for (int i = 0; e == cudaSuccess && i < g.n; ++i) {
            const int m16 = (g.cnt[i] + 15) / 16 * 16;
            const kern::K8Matrix m{m16, kDim, head.chains, dst_w + static_cast<size_t>(g.off[i]) * kDim, dst_scale + g.off[i]};
            e = kern::prod8(m, kern::XFmt::x16, x + static_cast<size_t>(g.row[i]) * ldx, ldx, z + g.off[i], m16, 1, nullptr, s, pdl_products);
        }
        if (e == cudaSuccess) e = screen_scatter(z, list, cap, g, logits, ld, s);
        g.n = 0, fill = 0;
        return e;
    };
    for (int r = 0; r < n; ++r) {
        const int c = count[r];
        if (c < 1 || c > cap) return cudaErrorInvalidValue;
        for (int lo = 0; lo < c;) {   // pieces of the row's list that fit the batch (lo stays a multiple of 16)
            if (g.n == 128 || fill == C)
                if (const cudaError_t e = flush(); e != cudaSuccess) return e;
            const int piece = std::min(c - lo, C - fill);
            g.row[g.n] = r, g.cnt[g.n] = piece, g.off[g.n] = fill, g.lo[g.n] = lo;
            ++g.n;
            fill += (piece + 15) / 16 * 16;
            lo += piece;
        }
    }
    return flush();
}

}  // namespace k

}  // namespace fp4::nano
