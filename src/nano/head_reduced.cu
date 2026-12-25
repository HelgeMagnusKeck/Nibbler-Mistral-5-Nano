// head_reduced.cu - the reduced head screen (head_screen.h "Reduced"): its build at load from the K8 head and a basis
// file, and per decode step the choice of the ids to rescore by rank.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "src/load/fragment.h"
#include "src/nano/convert.h"
#include "src/nano/dims.h"
#include "src/nano/head_screen.h"
#include "src/nano/pdl.cuh"

namespace fp4::nano {

namespace {

constexpr int kBlocks16 = kDim / 16;
constexpr int kBuildRows = 4096;   // ids per piece of the build
constexpr uint64_t up256(uint64_t b) { return (b + 255) / 256 * 256; }
constexpr uint64_t codes_of(int d) { return static_cast<uint64_t>(kVocab) * d / 2; }
constexpr uint64_t scales_of(int d) { return static_cast<uint64_t>(kVocab) * d / 16; }

// ids v0 + block: bf16(s_v q_v - mean).
__global__ void __launch_bounds__(kBlocks16) centre_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scale,
                                                           const float* __restrict__ mean, int v0, uint16_t* __restrict__ out) {
    const int b = blockIdx.x, v = v0 + b, t = threadIdx.x;
    const uint4 u = *reinterpret_cast<const uint4*>(w + kern::k8_offset(v, 16 * t, kDim));
    const uint32_t q[4] = {u.x, u.y, u.z, u.w};
    for (int j = 0; j < 16; ++j) {
        const float c = static_cast<float>(static_cast<int>((q[j >> 2] >> (8 * (j & 3))) & 255u) - 128) * scale[v] - mean[16 * t + j];
        uint32_t bits = __float_as_uint(c);
        bits += 0x7FFFu + ((bits >> 16) & 1u);
        out[static_cast<size_t>(b) * kDim + 16 * t + j] = static_cast<uint16_t>(bits >> 16);
    }
}
__global__ void amax_f32_kernel(const float* __restrict__ y, int d, unsigned* amax_bits) {
    float m = 0.f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) m = fmaxf(m, fabsf(y[static_cast<size_t>(blockIdx.x) * d + i]));
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) atomicMax(amax_bits, __float_as_uint(m));
}
// Row v0 + block of the screen: a thread per NVFP4 block of 16, in fragment order.
__global__ void quant_kernel(const float* __restrict__ y, int d, int v0, float scale2, uint8_t* __restrict__ codes, uint8_t* __restrict__ scales) {
    const uint32_t v = v0 + blockIdx.x;
    for (int b = threadIdx.x; b < d / 16; b += blockDim.x) {
        float x[16];
        for (int j = 0; j < 16; ++j) x[j] = y[static_cast<size_t>(blockIdx.x) * d + 16 * b + j];
        uint32_t c[2];
        scales[load::frag_scale_byte(v, b, d)] = nvfp4_block(x, scale2, true, c);
        *reinterpret_cast<uint32_t*>(codes + load::frag_code_word(v, 8u * b, d)) = c[0];
        *reinterpret_cast<uint32_t*>(codes + load::frag_code_word(v, 8u * b + 4u, d)) = c[1];
    }
}

// ---- decode

constexpr int kT = 256, kIds = 4096;   // ids per CTA
// The bin of an id: its distance below the row's best screened value in sixteenths. The same expression in both kernels.
__device__ __forceinline__ int bin_of(float best, float y) {
    const float d = (best - y) * 16.f;
    return d >= 0.f ? (d < static_cast<float>(kReducedBins) ? static_cast<int>(d) : kReducedBins) : kReducedBins;   // NaN: the last
}
__device__ __forceinline__ float best_of(const float* y, int ldy, const int32_t* seeds, int r) {
    return y[static_cast<size_t>(r) * ldy + seeds[r * kScreenSeedRows]];
}

__global__ void zero_kernel(int32_t* hist, int32_t* count) {
    k::pdl_begin();
    const int r = blockIdx.x;
    for (int i = threadIdx.x; i < kReducedBins; i += blockDim.x) hist[r * kReducedBins + i] = 0;
    if (threadIdx.x == 0) count[r] = 0;
}

__global__ void __launch_bounds__(kT) hist_kernel(const float* __restrict__ y, int ldy, const int32_t* __restrict__ seeds, int32_t* hist) {
    k::pdl_begin();
    __shared__ int h[kReducedBins + 1];
    const int r = blockIdx.y, t = threadIdx.x;
    for (int i = t; i <= kReducedBins; i += kT) h[i] = 0;
    __syncthreads();
    const float best = best_of(y, ldy, seeds, r);
    const float* l = y + static_cast<size_t>(r) * ldy + blockIdx.x * kIds;
    for (int i = t; i < kIds; i += kT)
        if (const int b = bin_of(best, l[i]); b < kReducedBins) atomicAdd(h + b, 1);
    __syncthreads();
    for (int i = t; i < kReducedBins; i += kT)
        if (h[i]) atomicAdd(hist + r * kReducedBins + i, h[i]);
}

// cut[r]: the ids of bins below it are rescored, as many bins as hold at most the row's share of ids. The full head
// (count over any cap) when the ids left out come too near the row's threshold, or nothing finite is there.
__global__ void cut_kernel(int n, const float* __restrict__ y, int ldy, const int32_t* __restrict__ seeds, const float* __restrict__ seedz, int ldz,
                           const float* __restrict__ margin, const float* __restrict__ xr, int ldr, const int32_t* __restrict__ hist,
                           int32_t* __restrict__ cut, int32_t* __restrict__ count) {
    k::pdl_begin();
    const int r = threadIdx.x;
    if (r >= n) return;
    const float* z = seedz + static_cast<size_t>(r) * ldz + r * kScreenSeedRows;
    float L = z[0];
    for (int j = 1; j < kScreenSeeds; ++j) L = fmaxf(L, z[j]);
    const float m = margin[r], best = best_of(y, ldy, seeds, r), shift = xr[static_cast<size_t>(r) * ldr + ldr - kReducedPad];
    const int C = m > 0.f ? (m <= kReducedNear ? kReducedSampled / 2 : kReducedSampled) : kReducedGreedy;
    int c = 0, sum = 0;
    while (c < kReducedBins && sum + hist[r * kReducedBins + c] <= C) sum += hist[r * kReducedBins + c++];
    const float left = best - static_cast<float>(c) / 16.f + shift;   // no id left out lies above
    const bool ok = c > 0 && fabsf(L) < 1024.f && left <= L - m - kReducedSlack;   // false for NaN
    cut[r] = ok ? c : 0;
    if (!ok) count[r] = 1 << 30;
}

// The rows' ids below the cut into their lists; the others keep their screened value plus the row's shift.
__global__ void __launch_bounds__(kT) pick_kernel(float* __restrict__ y, int ldy, const float* __restrict__ best4, const int32_t* __restrict__ cut,
                                                  const float* __restrict__ xr, int ldr, int32_t* __restrict__ list, int cap, int32_t* __restrict__ count) {
    k::pdl_begin();
    const int r = blockIdx.y, t = threadIdx.x, lane = t & 31, c = cut[r];
    if (c == 0) return;   // the full head writes this row
    const float best = best4[r], shift = xr[static_cast<size_t>(r) * ldr + ldr - kReducedPad];
    float* l = y + static_cast<size_t>(r) * ldy;
    for (int i = t; i < kIds; i += kT) {
        const int v = blockIdx.x * kIds + i;
        const bool keep = bin_of(best, l[v]) < c;
        l[v] = l[v] + shift;
        const unsigned m = __ballot_sync(0xffffffffu, keep);
        if (!m) continue;
        int base = 0;
        if (lane == 0) base = atomicAdd(count + r, __popc(m));
        base = __shfl_sync(0xffffffffu, base, 0);
        const int k = base + __popc(m & ((1u << lane) - 1u));
        if (keep && k < cap) list[static_cast<size_t>(r) * cap + k] = v;
    }
}
// pick_kernel overwrites the best value it compares with: each row's copy of it first.
__global__ void best_kernel(int n, const float* __restrict__ y, int ldy, const int32_t* __restrict__ seeds, float* __restrict__ best) {
    k::pdl_begin();
    if (static_cast<int>(threadIdx.x) < n) best[threadIdx.x] = best_of(y, ldy, seeds, threadIdx.x);
}

// Rows ids[0..H) of the screen as an NVFP4 matrix of its own: the fragment order keeps 8 values of a row in a word.
__global__ void gather4_kernel(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales, int d, const int32_t* __restrict__ ids,
                               uint8_t* __restrict__ dc, uint8_t* __restrict__ ds) {
    const uint32_t to = blockIdx.x, from = ids[to];
    for (int b = threadIdx.x; b < d / 16; b += blockDim.x) {
        ds[load::frag_scale_byte(to, b, d)] = scales[load::frag_scale_byte(from, b, d)];
        for (uint32_t h = 0; h < 8; h += 4)
            *reinterpret_cast<uint32_t*>(dc + load::frag_code_word(to, 8u * b + h, d)) =
                *reinterpret_cast<const uint32_t*>(codes + load::frag_code_word(from, 8u * b + h, d));
    }
}

// One CTA per row over its V values: the C best (whole bins of 1/16, at least the best bin's first C) into list[r][C],
// filled up with the best one; every value plus the row's shift. The order in the list is not fixed.
__global__ void __launch_bounds__(kT) draft_pick_kernel(float* __restrict__ y, int ldy, int V, const float* __restrict__ xr, int ldr, int C,
                                                        int32_t* __restrict__ list) {
    k::pdl_begin();
    __shared__ int h[kReducedBins + 1];
    __shared__ float ws[kT / 32];
    __shared__ int cut, cnt, first;
    const int r = blockIdx.x, t = threadIdx.x;
    float* l = y + static_cast<size_t>(r) * ldy;
    int32_t* out = list + static_cast<size_t>(r) * C;
    const float shift = xr[static_cast<size_t>(r) * ldr + ldr - kReducedPad];
    float best = -INFINITY;
    for (int i = t; i < V; i += kT) best = fmaxf(best, l[i]);
    for (int o = 16; o > 0; o >>= 1) best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, o));
    if ((t & 31) == 0) ws[t >> 5] = best;
    for (int i = t; i <= kReducedBins; i += kT) h[i] = 0;
    if (t == 0) cnt = 0, first = 0;
    __syncthreads();
    for (int w = 0; w < kT / 32; ++w) best = fmaxf(best, ws[w]);
    for (int i = t; i < V; i += kT) atomicAdd(h + bin_of(best, l[i]), 1);
    __syncthreads();
    if (t == 0) {
        int c = 1, sum = h[0];
        while (c < kReducedBins && sum + h[c] <= C) sum += h[c++];
        cut = c;
    }
    __syncthreads();
    for (int i = t; i < V; i += kT) {
        if (bin_of(best, l[i]) < cut) {
            if (const int k = atomicAdd(&cnt, 1); k < C) out[k] = i;
            if (l[i] == best) first = i;   // any of them
        }
        l[i] = l[i] + shift;
    }
    __syncthreads();
    for (int i = t; i < C; i += kT)
        if (i >= cnt) out[i] = first;
}

}  // namespace

cudaError_t head_reduced_rows(const HeadScreen& h, const int32_t* ids, int H, uint8_t* dst, kern::ProdMatrix& out, cudaStream_t s) {
    const int d = h.m.K;
    if (!h.reduced() || H < 16 || H % 16) return cudaErrorInvalidValue;
    uint8_t* ds = dst + static_cast<size_t>(H) * d / 2;
    gather4_kernel<<<H, 128, 0, s>>>(static_cast<const uint8_t*>(h.m.w), static_cast<const uint8_t*>(h.m.s), d, ids, dst, ds);
    out = kern::ProdMatrix{kern::WFmt::nvfp4, H, d, kern::prod_chains(kern::WFmt::nvfp4, H, d), dst, ds, h.m.scale2};
    return cudaGetLastError();
}

size_t head_reduced_bytes(int d) {
    return up256(codes_of(d) + scales_of(d)) + static_cast<size_t>(d + kReducedPad) * kDim * 2;
}

cudaError_t head_reduced_build(const kern::K8Matrix& head, const HeadBasis& hb, void* region, HeadScreen& out, cudaStream_t s) {
    const int d = hb.d;
    if (head.M != kVocab || head.K != kDim || !head.w || !head.scale || !region || d < 256 || d % 256 || d > kDim ||
        hb.mean.size() != static_cast<size_t>(kDim) || hb.bw.size() != static_cast<size_t>(d) * kDim || hb.bx.size() != hb.bw.size())
        return cudaErrorInvalidValue;
    auto* base = static_cast<uint8_t*>(region);
    uint8_t *codes = base, *scales = base + codes_of(d), *bx = base + up256(codes_of(d) + scales_of(d));
    // x's basis with the mean row behind it, bf16: row d gives the shift every id shares
    std::vector<uint16_t> bxm(static_cast<size_t>(d + kReducedPad) * kDim, 0);
    std::copy(hb.bx.begin(), hb.bx.end(), bxm.begin());
    for (int j = 0; j < kDim; ++j) {
        uint32_t u;
        std::memcpy(&u, &hb.mean[static_cast<size_t>(j)], 4);
        bxm[static_cast<size_t>(d) * kDim + j] = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    }
    struct Tmp {   // freed on every way out
        void* p = nullptr;
        ~Tmp() { if (p) cudaFree(p); }
    } tmp;
    const size_t a = up256(hb.bw.size() * 2), b = up256(static_cast<size_t>(kDim) * 4), c = up256(static_cast<size_t>(kBuildRows) * kDim * 2);
    cudaError_t e = cudaMalloc(&tmp.p, a + b + c + up256(static_cast<size_t>(kBuildRows) * d * 4) + 256);
    if (e != cudaSuccess) return e;
    auto* t = static_cast<uint8_t*>(tmp.p);
    auto* mean = reinterpret_cast<float*>(t + a);
    auto* rows = reinterpret_cast<uint16_t*>(t + a + b);
    auto* y = reinterpret_cast<float*>(t + a + b + c);
    auto* bits = reinterpret_cast<unsigned*>(t + a + b + c + up256(static_cast<size_t>(kBuildRows) * d * 4));
    if ((e = cudaMemcpyAsync(t, hb.bw.data(), hb.bw.size() * 2, cudaMemcpyHostToDevice, s)) != cudaSuccess) return e;
    if ((e = cudaMemcpyAsync(mean, hb.mean.data(), hb.mean.size() * 4, cudaMemcpyHostToDevice, s)) != cudaSuccess) return e;
    if ((e = cudaMemcpyAsync(bx, bxm.data(), bxm.size() * 2, cudaMemcpyHostToDevice, s)) != cudaSuccess) return e;
    if ((e = cudaMemsetAsync(bits, 0, 4, s)) != cudaSuccess) return e;
    if ((e = cudaStreamSynchronize(s)) != cudaSuccess) return e;
    const kern::ProdMatrix bw{kern::WFmt::bf16, d, kDim, kern::prod_chains(kern::WFmt::bf16, d, kDim), t};
    float scale2 = 0.f;
    for (int pass = 0; pass < 2; ++pass) {   // the largest value first, then the codes
        for (int v0 = 0; v0 < kVocab; v0 += kBuildRows) {
            const int n = std::min(kBuildRows, kVocab - v0);
            centre_kernel<<<n, kBlocks16, 0, s>>>(head.w, head.scale, mean, v0, rows);
            if ((e = cudaGetLastError()) != cudaSuccess) return e;
            if ((e = kern::prod_rows(bw, kern::XFmt::x16, rows, kDim, y, d, n, nullptr, s, false)) != cudaSuccess) return e;
            if (pass == 0) amax_f32_kernel<<<n, 256, 0, s>>>(y, d, bits);
            else quant_kernel<<<n, 128, 0, s>>>(y, d, v0, scale2, codes, scales);
            if ((e = cudaGetLastError()) != cudaSuccess) return e;
        }
        if (pass == 0) {
            float amax = 0.f;
            if ((e = cudaMemcpyAsync(&amax, bits, 4, cudaMemcpyDeviceToHost, s)) != cudaSuccess) return e;
            if ((e = cudaStreamSynchronize(s)) != cudaSuccess) return e;
            scale2 = nvfp4_scale2(amax);
        }
    }
    if ((e = cudaStreamSynchronize(s)) != cudaSuccess) return e;
    out = HeadScreen{};
    out.m = kern::ProdMatrix{kern::WFmt::nvfp4, kVocab, d, kern::prod_chains(kern::WFmt::nvfp4, kVocab, d), codes, scales, scale2};
    out.bx = kern::ProdMatrix{kern::WFmt::bf16, d + kReducedPad, kDim, kern::prod_chains(kern::WFmt::bf16, d + kReducedPad, kDim), bx};
    return cudaSuccess;
}

namespace k {

cudaError_t reduced_seed_prep(int n, int32_t* hist, int32_t* count, cudaStream_t s) {
    return n <= 0 ? cudaSuccess : go(zero_kernel, n, 256, 0, s, hist, count);
}

cudaError_t reduced_pick(float* y, int ldy, int n, const int32_t* seeds, const float* seedz, int ldz, const float* margin, const float* xr, int ldr,
                         int32_t* hist, float* best, int32_t* cut, int32_t* list, int cap, int32_t* count, cudaStream_t s) {
    if (n <= 0) return cudaSuccess;
    if (n > 256 || cap < kReducedSampled) return cudaErrorInvalidValue;
    const dim3 grid(kVocab / kIds, static_cast<unsigned>(n));
    if (const cudaError_t e = go(hist_kernel, grid, kT, 0, s, y, ldy, seeds, hist); e != cudaSuccess) return e;
    if (const cudaError_t e = go(cut_kernel, 1, 256, 0, s, n, y, ldy, seeds, seedz, ldz, margin, xr, ldr, hist, cut, count); e != cudaSuccess) return e;
    if (const cudaError_t e = go(best_kernel, 1, 256, 0, s, n, y, ldy, seeds, best); e != cudaSuccess) return e;
    return go(pick_kernel, grid, kT, 0, s, y, ldy, best, cut, xr, ldr, list, cap, count);
}

cudaError_t reduced_draft_pick(float* y, int ldy, int V, int n, const float* xr, int ldr, int C, int32_t* list, cudaStream_t s) {
    return n <= 0 ? cudaSuccess : go(draft_pick_kernel, n, kT, 0, s, y, ldy, V, xr, ldr, C, list);
}

}  // namespace k

}  // namespace fp4::nano
