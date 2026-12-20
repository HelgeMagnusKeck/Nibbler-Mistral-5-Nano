// hc.cu - the hyper-connection read as one kernel of 48 CTAs (one per SM) with one grid barrier. The order of the
// work follows the order in which the weights can arrive: the down matrix streams into registers from the kernel's
// start, and the down and inject products run on bf16(R * gain) per stream, so they need no norm first (the
// stream's rsqrt(ms + eps) multiplies their f32 sums after the barrier); as soon as a CTA has its down weights it
// asks the TMA unit to prefetch its up tiles into L2, so memory streams the up matrix while the barrier, the scales
// and lo are computed. Arithmetic per row is fixed and independent of the number of rows (design A1, A5): see
// README.md for every rounding point and reduction order. This is the M1 kernel (read_m1, up to 8 rows); window.cu
// and chunk.cu compute the same bits for windows and prompt chunks.
#include "src/kern/hc/common.cuh"

namespace fp4::hc {
namespace {

using namespace fp4::hc::detail;

constexpr int kLoStride = kRank + 8;              // BF16 per lo row in shared memory (528 B)
constexpr int kXsStride = kSegMax + 8;            // BF16 per row of the down product's B operand (5,520 B)

// Shared memory.
constexpr int kSmXs = 0;                                             // [8 rows][kXsStride] bf16(R * gain), K segment
constexpr int kSmRed = kSmXs + kMaxRows * kXsStride * 2;             // [8 warps][2 pieces][32 lanes] float4
constexpr int kSmLo = kSmRed + 8 * 2 * 32 * 16;                      // [8 rows][kLoStride] bf16 lo
constexpr int kSmScale = kSmLo + kMaxRows * kLoStride * 2;           // [8 rows][4 streams] rsqrt(ms + eps)
constexpr int kSmem = kSmScale + kMaxRows * 4 * 4;

// Workspace (bytes).
constexpr size_t kWsPsq = 128;                                            // [48 CTAs][8 rows] sums of squares
constexpr size_t kWsZ = kWsPsq + kCtas * kMaxRows * 4;                    // [3 seg][2 pieces][8 rows][256] partial z
constexpr size_t kWsU = kWsZ + (size_t)kSegs * 2 * kMaxRows * kRank * 4;  // [48][8][4] partial injection dots
constexpr size_t kWsBytes = kWsU + (size_t)kCtas * kMaxRows * 4 * 4;

template <bool E4>
__global__ void __launch_bounds__(kThreads, 1) read_kernel(const Read a) {
    extern __shared__ __align__(16) uint8_t sm[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int b = blockIdx.x;
    uint8_t* ws = static_cast<uint8_t*>(a.work);
    unsigned* bar = reinterpret_cast<unsigned*>(ws);
    float* psq = reinterpret_cast<float*>(ws + kWsPsq);
    float* zp = reinterpret_cast<float*>(ws + kWsZ);
    float* upart = reinterpret_cast<float*>(ws + kWsU);
    const bool inj = a.m.inject != nullptr;

    pdl_trigger();

    // ---- Before the wait: the down weights into registers, the small weights into L2. ---------------------------
    // Down product: CTA b owns rows 16T..16T+15 and K chunks [c0, c1) of 64 values; warp w takes chunks c0 + w + 16 m.
    const int T = b / kSegs, s = b % kSegs, c0 = seg_begin(s), c1 = seg_begin(s + 1);
    // Norm slice: octets (8 values) [1024 b / 48, 1024 (b + 1) / 48), all inside stream b / 12.
    const int o0 = (64 * b) / 3, o1 = (64 * (b + 1)) / 3;
    // Up product: quads [512 b / 48, 512 (b + 1) / 48) of 4 d values; warp w takes quad q0 + w, a 16-row tile whose
    // row r = 4 c + e is W_up row c * 2048 + 4 q + e (so lane (g, t) gets streams g / 4 and g / 4 + 2 of one d).
    const int q0 = (32 * b) / 3, nq = (32 * (b + 1)) / 3 - q0;
    // E4: wd[m][0] and wd[m][2] hold the 16 codes of rows g and g + 8, decoded right before their mma; we their
    // exponent bytes.
    uint4 wd[3][4];
    uint32_t we[3][2] = {{0, 0}, {0, 0}, {0, 0}};
    if constexpr (E4) {
        const uint8_t* d8 = reinterpret_cast<const uint8_t*>(a.m.down);
        const uint8_t* r0 = d8 + (size_t)(16 * T + g) * kWidth + 16 * t;
        const uint8_t* e0 = d8 + kE4Mat + (size_t)(16 * T + g) * (kWidth / 32) + (t >> 1);
#pragma unroll
        for (int m = 0; m < 3; ++m) {
            const int c = c0 + warp + kWarps * m;
            wd[m][1] = wd[m][3] = make_uint4(0, 0, 0, 0);
            if (c < c1) {
                wd[m][0] = ldw(r0 + 64 * c), wd[m][2] = ldw(r0 + 8 * (size_t)kWidth + 64 * c);
                we[m][0] = __ldg(e0 + 2 * c), we[m][1] = __ldg(e0 + 8 * (kWidth / 32) + 2 * c);
            } else {
                wd[m][0] = wd[m][2] = make_uint4(0, 0, 0, 0);
            }
        }
    } else {
        const uint16_t* r0 = a.m.down + (size_t)(16 * T + g) * kWidth + 16 * t;
        const uint16_t* r8 = r0 + 8 * (size_t)kWidth;
#pragma unroll
        for (int m = 0; m < 3; ++m) {
            const int c = c0 + warp + kWarps * m;
            if (c < c1) {
                wd[m][0] = ldw(r0 + 64 * c), wd[m][1] = ldw(r0 + 64 * c + 8);
                wd[m][2] = ldw(r8 + 64 * c), wd[m][3] = ldw(r8 + 64 * c + 8);
            } else {
                wd[m][0] = wd[m][1] = wd[m][2] = wd[m][3] = make_uint4(0, 0, 0, 0);
            }
        }
    }
    if (tid == 0) prefetch_l2(a.m.norm, kWidth * 2);
    if (inj && tid >= 32 && tid < 36) prefetch_inject<E4>(a.m.inject, tid - 32, o0, o1);

    pdl_wait();
    const int W = min(max(*reinterpret_cast<const volatile int32_t*>(a.nrows), 0), kMaxRows);

    // ---- Phase 1. -----------------------------------------------------------------------------------------------
    // (a) The down product's B operand: bf16(R * gain) of this CTA's K segment for every row.
    uint16_t* xs = reinterpret_cast<uint16_t*>(sm + kSmXs);
    {
        const int nk4 = (c1 - c0) * 16;   // groups of 4 values
        for (int p = tid; p < W * nk4; p += kThreads) {
            const int j = p / nk4, k = 4 * (p % nk4), i = 64 * c0 + k;
            const float4 x = source4(a, j, i);
            const uint2 gw = __ldg(reinterpret_cast<const uint2*>(a.m.norm + i));
            const uint2 o = make_uint2(pack_x<E4>(__fmul_rn(x.x, gain(gw.x & 0xFFFFu)), __fmul_rn(x.y, gain(gw.x >> 16))),
                                       pack_x<E4>(__fmul_rn(x.z, gain(gw.y & 0xFFFFu)), __fmul_rn(x.w, gain(gw.y >> 16))));
            *reinterpret_cast<uint2*>(xs + j * kXsStride + k) = o;
        }
    }
    // (b) The norm slice (warp j = row j, lane l = octet o0 + l): streams stored back, sum of squares, and the
    // injection dots on bf16(R * gain).
    if (warp < W) {
        const int j = warp, fi = 8 * (o0 + lane);
        float ss = 0.f, u[4] = {0.f, 0.f, 0.f, 0.f};
        if (lane < o1 - o0) {
            const float4 xa = source4(a, j, fi), xb = source4(a, j, fi + 4);
            const float x[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            const uint4 gv = __ldg(reinterpret_cast<const uint4*>(a.m.norm + fi));
            const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
            float iw[4][8];
            if (inj) inject8<E4>(a.m.inject, fi, iw);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                ss = __fmaf_rn(x[i], x[i], ss);
                if (inj) {
                    const float xg = round_x<E4>(__fmul_rn(x[i], gain((i & 1) ? gw[i >> 1] >> 16 : gw[i >> 1] & 0xFFFFu)));
#pragma unroll
                    for (int c = 0; c < 4; ++c) u[c] = __fmaf_rn(iw[c][i], xg, u[c]);
                }
            }
        }
        ss = warp_sum(ss);
        if (lane == 0) psq[b * kMaxRows + j] = ss;
        if (inj)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float v = warp_sum(u[c]);
                if (lane == 0) upart[(b * kMaxRows + j) * 4 + c] = v;
            }
    }
    __syncthreads();
    // (c) Down product partials, one accumulator per stream piece of the segment (a segment spans two streams).
    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int m = 0; m < 3; ++m) {
        const int c = c0 + warp + kWarps * m;
        if (c < c1) {
            uint32_t xw[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (g < W) {
                const uint4 l0 = *reinterpret_cast<const uint4*>(xs + g * kXsStride + 64 * (c - c0) + 16 * t);
                const uint4 l1 = *reinterpret_cast<const uint4*>(xs + g * kXsStride + 64 * (c - c0) + 16 * t + 8);
                xw[0] = l0.x, xw[1] = l0.y, xw[2] = l0.z, xw[3] = l0.w, xw[4] = l1.x, xw[5] = l1.y, xw[6] = l1.z, xw[7] = l1.w;
            }
            uint4 a0 = wd[m][0], a1 = wd[m][1], b0 = wd[m][2], b1 = wd[m][3];
            if constexpr (E4) e4_dec16(wd[m][0], we[m][0], a0, a1), e4_dec16(wd[m][2], we[m][1], b0, b1);
            if ((c >> 5) == (c0 >> 5)) mma_chunk_x<E4>(acc[0], a0, a1, b0, b1, xw);
            else mma_chunk_x<E4>(acc[1], a0, a1, b0, b1, xw);
        }
    }
    // The streams this CTA's mixed values need, read before the barrier: nothing writes R before it, and after it
    // CTA 0 writes w_out, which may alias w_in. Each (row, stream, d) belongs to exactly one lane of the grid here.
    const int mc = g >> 2, md = 4 * (q0 + warp) + (g & 3);
    float rlo[2] = {0.f, 0.f}, rhi[2] = {0.f, 0.f};
    if (warp < nq)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int j = 2 * t + h;
            if (j < W) rlo[h] = source1(a, j, mc, md), rhi[h] = source1(a, j, mc + 2, md);
        }
    // This CTA's down weights are in: memory may move on to its up tiles.
    if constexpr (E4) {
        const uint8_t* u8 = reinterpret_cast<const uint8_t*>(a.m.up);
        if (tid < 4) prefetch_l2(u8 + ((size_t)tid * kHidden + 4 * q0) * kRank, nq * 4 * kRank);
        else if (tid < 8) prefetch_l2(u8 + kE4Mat + ((size_t)(tid - 4) * kHidden + 4 * q0) * (kRank / 32), nq * 4 * (kRank / 32));
    } else if (tid < 4) {
        prefetch_l2(a.m.up + ((size_t)tid * kHidden + 4 * q0) * kRank, nq * 4 * kRank * 2);
    }
    // Warp partials in a fixed tree: (w + w8), then + (w4 ..), + (w2 ..), + (w1 ..).
    {
        float4* red = reinterpret_cast<float4*>(sm + kSmRed);
        for (int h = kWarps / 2; h >= 1; h >>= 1) {
            if (warp >= h && warp < 2 * h)
#pragma unroll
                for (int p = 0; p < 2; ++p)
                    red[((warp - h) * 2 + p) * 32 + lane] = make_float4(acc[p][0], acc[p][1], acc[p][2], acc[p][3]);
            __syncthreads();
            if (warp < h)
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const float4 o = red[(warp * 2 + p) * 32 + lane];
                    acc[p][0] = __fadd_rn(acc[p][0], o.x), acc[p][1] = __fadd_rn(acc[p][1], o.y);
                    acc[p][2] = __fadd_rn(acc[p][2], o.z), acc[p][3] = __fadd_rn(acc[p][3], o.w);
                }
            __syncthreads();
        }
        if (warp == 0) {
            const int r = 16 * T + g;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                float* zs = zp + (size_t)(s * 2 + p) * kMaxRows * kRank;
                zs[(2 * t) * kRank + r] = acc[p][0];
                zs[(2 * t + 1) * kRank + r] = acc[p][1];
                zs[(2 * t) * kRank + r + 8] = acc[p][2];
                zs[(2 * t + 1) * kRank + r + 8] = acc[p][3];
            }
        }
    }
    grid_sync(bar);

    // ---- Phase 2. -----------------------------------------------------------------------------------------------
    // Small loads first (L2 hits), then the up tile (it waits for memory), so that the small ones are not queued
    // behind it: the scales' partials, the z partials, the streams for mixed.
    float* s_sh = reinterpret_cast<float*>(sm + kSmScale);
    float pq[kStreamCtas];
    const int sj = tid >> 2, sc = tid & 3;
    if (tid < 4 * kMaxRows && sj < W)
#pragma unroll
        for (int i = 0; i < kStreamCtas; ++i) pq[i] = ldcg(psq + (kStreamCtas * sc + i) * kMaxRows + sj);
    float zv[4][6];
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int i = tid + kThreads * n, j = i / kRank, k = i % kRank;
        if (j < W)
#pragma unroll
            for (int q = 0; q < 6; ++q) zv[n][q] = ldcg(zp + ((size_t)q * kMaxRows + j) * kRank + k);
    }
    uint32_t pg_lo = 0, pg_hi = 0;
    if (warp < nq) {
        // The streams after the fold (or the embedding) go back to R by their only owner.
        if (a.src != Source::kStreams)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int j = 2 * t + h;
                if (j < W) {
                    a.R[(size_t)j * kWidth + mc * kHidden + md] = rlo[h];
                    a.R[(size_t)j * kWidth + (mc + 2) * kHidden + md] = rhi[h];
                }
            }
        pg_lo = __ldg(a.m.norm + mc * kHidden + md);
        pg_hi = __ldg(a.m.norm + (mc + 2) * kHidden + md);
    }
    asm volatile("" ::: "memory");
    uint4 wu[4][4];
    uint2 eu[2] = {make_uint2(0, 0), make_uint2(0, 0)};   // E4: the 8 exponent bytes of each of the two rows
    if (warp < nq) {
        if constexpr (E4) {
            const uint8_t* u8 = reinterpret_cast<const uint8_t*>(a.m.up);
            const size_t row = (size_t)mc * kHidden + md, row8 = row + 2 * (size_t)kHidden;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                wu[c][0] = ldw(u8 + row * kRank + 64 * c + 16 * t), wu[c][2] = ldw(u8 + row8 * kRank + 64 * c + 16 * t);
                wu[c][1] = wu[c][3] = make_uint4(0, 0, 0, 0);
            }
            eu[0] = __ldg(reinterpret_cast<const uint2*>(u8 + kE4Mat + row * (kRank / 32)));
            eu[1] = __ldg(reinterpret_cast<const uint2*>(u8 + kE4Mat + row8 * (kRank / 32)));
        } else {
            const uint16_t* rg = a.m.up + ((size_t)mc * kHidden + md) * kRank + 16 * t;
            const uint16_t* r8 = rg + 2 * (size_t)kHidden * kRank;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                wu[c][0] = ldw(rg + 64 * c), wu[c][1] = ldw(rg + 64 * c + 8);
                wu[c][2] = ldw(r8 + 64 * c), wu[c][3] = ldw(r8 + 64 * c + 8);
            }
        }
    }
    // Scales: the 12 partials of a stream in CTA order.
    if (tid < 4 * kMaxRows) {
        float v = 0.f;
        if (sj < W) {
            float sum = pq[0];
#pragma unroll
            for (int i = 1; i < kStreamCtas; ++i) sum = __fadd_rn(sum, pq[i]);
            v = __frsqrt_rn(__fadd_rn(__fmul_rn(sum, 1.0f / kHidden), 1e-6f));
        }
        s_sh[sj * 4 + sc] = v;
    }
    __syncthreads();
    // z = sum over (segment, piece) in order of scale(stream) * partial; lo = silu(z / 4) as BF16.
    uint16_t* lo_sh = reinterpret_cast<uint16_t*>(sm + kSmLo);
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int i = tid + kThreads * n, j = i / kRank, k = i % kRank;
        float v = 0.f;
        if (j < W) {
            float z = 0.f;
#pragma unroll
            for (int q = 0; q < 6; ++q) z = __fmaf_rn(s_sh[j * 4 + (seg_begin(q >> 1) >> 5) + (q & 1)], zv[n][q], z);
            v = silu(__fmul_rn(z, 0.25f));
        }
        lo_sh[j * kLoStride + k] = bits_x<E4>(v);
    }
    // Injection weights: u = sum over streams in order of scale * (its 12 partials in CTA order).
    if (inj && b == 0 && tid < 4 * kMaxRows && sj < W) {
        float u = 0.f;
        for (int c = 0; c < 4; ++c) {
            float part = ldcg(upart + ((kStreamCtas * c) * kMaxRows + sj) * 4 + sc);
            for (int i = 1; i < kStreamCtas; ++i)
                part = __fadd_rn(part, ldcg(upart + ((kStreamCtas * c + i) * kMaxRows + sj) * 4 + sc));
            u = __fmaf_rn(s_sh[sj * 4 + c], part, u);
        }
        a.w_out[sj * 4 + sc] = __fmul_rn(2.0f, sigmoid(__fmul_rn(u, 0.25f)));
    }
    __syncthreads();
    if (warp < nq) {
        float d4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint4 l0 = *reinterpret_cast<const uint4*>(lo_sh + g * kLoStride + 64 * c + 16 * t);
            const uint4 l1 = *reinterpret_cast<const uint4*>(lo_sh + g * kLoStride + 64 * c + 16 * t + 8);
            const uint32_t xw[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
            uint4 a0 = wu[c][0], a1 = wu[c][1], b0 = wu[c][2], b1 = wu[c][3];
            if constexpr (E4) {
                const int eb = 8 * (2 * c + (t >> 1));   // bit offset of exponent byte 2 c + t / 2
                e4_dec16(wu[c][0], (uint32_t)(((uint64_t)eu[0].y << 32 | eu[0].x) >> eb) & 0xFFu, a0, a1);
                e4_dec16(wu[c][2], (uint32_t)(((uint64_t)eu[1].y << 32 | eu[1].x) >> eb) & 0xFFu, b0, b1);
            }
            mma_chunk_x<E4>(d4, a0, a1, b0, b1, xw);
        }
        // Row g is (stream g / 4, d), row g + 8 is (stream g / 4 + 2, d). mixed = ((g0 x0 + g2 x2) + (g1 x1 + g3 x3)) / 4,
        // the two halves from lanes l and l ^ 16; xn = (R * scale) * gain in f32.
        const float glo = gain(pg_lo), ghi = gain(pg_hi);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int j = 2 * t + h;
            float part = 0.f;
            if (j < W) {
                const float xl = __fmul_rn(__fmul_rn(rlo[h], s_sh[j * 4 + mc]), glo);
                const float xh = __fmul_rn(__fmul_rn(rhi[h], s_sh[j * 4 + mc + 2]), ghi);
                part = __fmaf_rn(sigmoid(d4[2 + h]), xh, __fmul_rn(sigmoid(d4[h]), xl));
            }
            const float other = __shfl_xor_sync(0xffffffffu, part, 16);
            if (g < 4 && j < W) a.mixed[(size_t)j * kHidden + md] = __fmul_rn(__fadd_rn(part, other), 0.25f);
        }
    }
}

}  // namespace

size_t workspace_bytes() { return kWsBytes > detail::window_workspace_bytes() ? kWsBytes : detail::window_workspace_bytes(); }

cudaError_t setup() {
    cudaError_t e;
    if ((e = check_resident(read_kernel<false>, kThreads, kSmem, kCtas)) != cudaSuccess) return e;
    if ((e = check_resident(read_kernel<true>, kThreads, kSmem, kCtas)) != cudaSuccess) return e;
    if ((e = detail::setup_window()) != cudaSuccess) return e;
    return detail::setup_chunk();
}

cudaError_t read_m1(const Read& r, cudaStream_t stream, bool pdl) {
    return launch(HC_FMT(r, read_kernel), dim3(kCtas), kThreads, kSmem, stream, pdl, r);
}

cudaError_t read(const Read& r, cudaStream_t stream, bool pdl) { return read_m1(r, stream, pdl); }

}  // namespace fp4::hc
