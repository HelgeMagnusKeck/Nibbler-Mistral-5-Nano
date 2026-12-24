// head3.cu - src/nano lever 91's lab check: can the head screen's product read a 3-bit plane (the top 3 bits of an
// int4 code per weight, an E4M3 scale per 16 values) at the memory rate at 1..32 rows, and what do the 1-bit plane's
// refinement reads cost (a list of ids gathered, or the whole plane streamed)? Timed against today's NVFP4 screen
// product (kern/prod prod_rows, the engine's own call) at 1..264 rows over the head's 262,144 x 3,072. README.md.
#include "lab/common/lab.h"
#include "src/kern/prod/prod.h"
#include "src/kern/prod/ptx.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace fp4::kern;

constexpr int kM = 262144, kK = 3072, kS = kK / 64, kQ = kS / 4, kTiles = kM / 16;   // ids, width, steps, groups of 4 steps, tiles
constexpr size_t kNvCodes = size_t(kM) * kK / 2, kScales = size_t(kM) * kK / 16, k3Codes = size_t(kM) * kK * 3 / 8;
constexpr int kRec = kK / 16 + kK / 8;   // an id's record: its 192 scale bytes, then its 384 bytes of the 1-bit plane
constexpr int kMaxRows = 264;

template <int I>
__device__ __forceinline__ uint32_t comp(const uint4& v) {
    if constexpr (I == 0) return v.x;
    else if constexpr (I == 1) return v.y;
    else if constexpr (I == 2) return v.z;
    else return v.w;
}
template <int N, class F>
__device__ __forceinline__ void sfor(F&& f) {
    [&]<int... J>(std::integer_sequence<int, J...>) { (f(std::integral_constant<int, J>{}), ...); }(std::make_integer_sequence<int, N>{});
}
// Four E4M3 bytes to two f16 pairs (bytes 0, 1 -> lo; 2, 3 -> hi). Exact.
__device__ __forceinline__ void e4m3x4_to_f16x2(uint32_t w, uint32_t& lo, uint32_t& hi) {
    asm("{ .reg .b16 a, b; mov.b32 {a, b}, %2; cvt.rn.f16x2.e4m3x2 %0, a; cvt.rn.f16x2.e4m3x2 %1, b; }" : "=r"(lo), "=r"(hi) : "r"(w));
}
__device__ __forceinline__ uint32_t hsub2(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}
__device__ __forceinline__ uint32_t hfma2(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// ------------------------------------------------------------------------------------------------ the products
// A warp computes one 16-id tile over all of K (one chain, as the screen's K-plan), two units of G steps in registers
// (the next unit's loads in flight), the A fragment decoded to f16 and multiplied with up to 4 n8 tiles of f16 rows
// (x through L1, as prod's loop). FMT:
//   0 NVFP4 in prod's fragment order (512 code bytes per tile and step; scales 256 B per tile and group of 4 steps,
//     lane (g, t)'s 16 at 16 (2 g + t/2): per step {g blk t/2, g blk 2+t/2, g+8 blk t/2, g+8 blk 2+t/2}): prod's decode
//   1 the 3-bit plane in fragment order: per tile and group of 4 steps three chunks of 512 bytes, lane l's 16 bytes of
//     chunk i = word i of each of its 4 steps; scales as FMT 0
//   2 the same codes, scales from the id records (192 B at the start of each id's 576): 2 loads per group, one prmt
//   3 the whole 1-bit plane from the id records (the refinement's fallback): delta = sum s (b - 1/2) x
//   4 a uniform int4 screen in NVFP4's bytes and layout (the nested design's fine stage alone): code c = q + 8 per
//     weight, value (q + 1/2) s; in a register's word element pair p sits at nibbles p and 4 + p
// A lane's 32 codes of a step (rows g, g + 8; values 8t..8t+7 and 32+8t..39+8t; register r = 2 (k >= 32) + (row g+8),
// element e) are 3-bit u = h + 4 (h = the int4 code's arithmetic top 3 bits, -4..3), value (2u - 7) s. In the step's
// words w0, w1, w2: group gi = 2 r + e / 4, byte b = e % 4. Groups 0..5: word gi / 2, bits 8b + 3 (gi % 2) .. + 2.
// Group 6: bits 8b + 6, 8b + 7 of w0, bit 8b + 6 of w1. Group 7: bit 8b + 7 of w1, bits 8b + 6, 8b + 7 of w2.
// Decode: u into an E4M3 byte 0x38 | u (= 1 + u/8), cvt to f16, then fma (1 + u/8) 16 s - 23 s = (2u - 7) s: exact
// (16 s, 23 s, the product and the result all fit f16's 11 bits), one rounding of an exact value.
template <int FMT, int NT, int G>
__global__ void __launch_bounds__(256) prod_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ s, float scale2,
                                                   const uint16_t* __restrict__ x, int ldx, float* __restrict__ y, int ldy, int n) {
    static_assert(G == 4 || G == 8);
    constexpr bool kRecS = FMT == 2 || FMT == 3;                    // scales from the id records
    constexpr int NC = FMT == 1 || FMT == 2 ? 3 * G / 4 : G;       // code / bit loads per unit
    constexpr int NS = kRecS ? G / 2 : G / 4;                      // scale loads per unit
    constexpr int U = kS / G;
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int tile = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (tile >= kTiles) return;
    const uint8_t* wt = FMT == 0 || FMT == 4 ? w + size_t(tile) * kS * 512 + lane * 16
                      : FMT == 3 ? w + size_t(tile * 16 + g) * kRec + 192
                                 : w + size_t(tile) * kQ * 1536 + lane * 16;
    const uint8_t* st = kRecS ? s + size_t(tile * 16 + g) * kRec : s + size_t(tile) * kQ * 256 + (g * 2 + (t >> 1)) * 16;
    auto load = [&](uint4 (&u)[NC + NS], int j) {
        if constexpr (FMT == 3) {
#pragma unroll
            for (int h = 0; h < G / 4; ++h) {
                const int q = j * (G / 4) + h;
                u[4 * h] = ptx::ldw(wt + q * 32), u[4 * h + 1] = ptx::ldw(wt + q * 32 + 16);
                u[4 * h + 2] = ptx::ldw(wt + 8 * kRec + q * 32), u[4 * h + 3] = ptx::ldw(wt + 8 * kRec + q * 32 + 16);
            }
        } else {
#pragma unroll
            for (int c = 0; c < NC; ++c) u[c] = ptx::ldw(wt + (size_t(j) * NC + c) * 512);
        }
#pragma unroll
        for (int h = 0; h < G / 4; ++h) {
            const int q = j * (G / 4) + h;
            if constexpr (kRecS) u[NC + 2 * h] = ptx::ldw(st + q * 16), u[NC + 2 * h + 1] = ptx::ldw(st + 8 * kRec + q * 16);
            else u[NC + h] = ptx::ldw(st + q * 256);
        }
    };
    float d[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) d[nt][0] = d[nt][1] = d[nt][2] = d[nt][3] = 0.f;
    const uint16_t* xp[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) xp[nt] = 8 * nt + g < n ? x + size_t(8 * nt + g) * ldx : nullptr;

    auto work = [&](const uint4 (&u)[NC + NS], int j) {
        sfor<G>([&](auto J) {
            constexpr int jj = decltype(J)::value, q = jj / 4, js = jj % 4;
            const int k0 = (j * G + jj) * 64;
            uint32_t s4;
            if constexpr (kRecS) s4 = __byte_perm(comp<js>(u[NC + 2 * q]), comp<js>(u[NC + 2 * q + 1]), 0x6420 + (t >> 1) * 0x1111);
            else s4 = comp<js>(u[NC + q]);
            const uint32_t c01 = ptx::e4m3x2_to_f16x2(s4), c23 = ptx::e4m3x2_to_f16x2(s4 >> 16);
            uint32_t h[4][4];
            if constexpr (FMT == 0 || FMT == 3 || FMT == 4) {
                const uint32_t sc[4] = {__byte_perm(c01, 0, 0x1010), __byte_perm(c23, 0, 0x1010), __byte_perm(c01, 0, 0x3232),
                                        __byte_perm(c23, 0, 0x3232)};
                if constexpr (FMT == 0) {
                    const uint32_t wv[4] = {u[jj].x, u[jj].y, u[jj].z, u[jj].w};
#pragma unroll
                    for (int r = 0; r < 4; ++r)
#pragma unroll
                        for (int p = 0; p < 4; ++p) h[r][p] = ptx::hmul2(ptx::e2m1x2_to_f16x2(wv[r] >> (8 * p)), sc[r]);
                } else if constexpr (FMT == 4) {
                    // int4 c = q + 8 (q -8..7), value (q + 1/2) s; element pair p's codes at bits 4p and 16 + 4p of the
                    // register's word: 1024 + c by the exponent trick, minus 1032 = q, then q s + s/2 (all exact)
                    const uint32_t wv[4] = {u[jj].x, u[jj].y, u[jj].z, u[jj].w};
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const uint32_t half = ptx::hmul2(sc[r], 0x38003800u);
#pragma unroll
                        for (int p = 0; p < 4; ++p) h[r][p] = hfma2(hsub2(((wv[r] >> (4 * p)) & 0x000F000Fu) | 0x64006400u, 0x64086408u), sc[r], half);
                    }
                } else {
                    // bits of row g / g + 8: bytes 8 js + t (values 8t..) and 8 js + 4 + t (32 + 8t..) of the group's 32
                    const uint4& ga = u[4 * q + js / 2];
                    const uint4& gb = u[4 * q + 2 + js / 2];
                    const uint32_t wa0 = js % 2 ? ga.z : ga.x, wa1 = js % 2 ? ga.w : ga.y;
                    const uint32_t wb0 = js % 2 ? gb.z : gb.x, wb1 = js % 2 ? gb.w : gb.y;
                    const uint32_t by[4] = {~(wa0 >> (8 * t)), ~(wb0 >> (8 * t)), ~(wa1 >> (8 * t)), ~(wb1 >> (8 * t))};
#pragma unroll
                    for (int r = 0; r < 4; ++r)
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            // +-1/2 by the bit: the f16 sign set where the bit is 0
                            const uint32_t hp = ((by[r] << (15 - 2 * p)) & 0x00008000u) | ((by[r] << (30 - 2 * p)) & 0x80000000u) | 0x38003800u;
                            h[r][p] = ptx::hmul2(hp, sc[r]);
                        }
                }
            } else {
                const uint32_t m01 = ptx::hmul2(c01, 0x4C004C00u), m23 = ptx::hmul2(c23, 0x4C004C00u);   // 16 s
                const uint32_t a01 = ptx::hmul2(c01, 0xCDC0CDC0u), a23 = ptx::hmul2(c23, 0xCDC0CDC0u);   // -23 s
                const uint32_t mul[4] = {__byte_perm(m01, 0, 0x1010), __byte_perm(m23, 0, 0x1010), __byte_perm(m01, 0, 0x3232),
                                         __byte_perm(m23, 0, 0x3232)};
                const uint32_t add[4] = {__byte_perm(a01, 0, 0x1010), __byte_perm(a23, 0, 0x1010), __byte_perm(a01, 0, 0x3232),
                                         __byte_perm(a23, 0, 0x3232)};
                const uint32_t w0 = comp<js>(u[3 * q]), w1 = comp<js>(u[3 * q + 1]), w2 = comp<js>(u[3 * q + 2]);
                constexpr uint32_t F = 0x07070707u, E = 0x38383838u;
                const uint32_t e[8] = {(w0 & F) | E,
                                       ((w0 >> 3) & F) | E,
                                       (w1 & F) | E,
                                       ((w1 >> 3) & F) | E,
                                       (w2 & F) | E,
                                       ((w2 >> 3) & F) | E,
                                       ((w0 >> 6) & 0x03030303u) | ((w1 >> 4) & 0x04040404u) | E,
                                       ((w1 >> 7) & 0x01010101u) | ((w2 >> 5) & 0x06060606u) | E};
#pragma unroll
                for (int gi = 0; gi < 8; ++gi) {
                    const int r = gi >> 1, p0 = 2 * (gi & 1);
                    uint32_t lo, hi;
                    e4m3x4_to_f16x2(e[gi], lo, hi);
                    h[r][p0] = hfma2(lo, mul[r], add[r]);
                    h[r][p0 + 1] = hfma2(hi, mul[r], add[r]);
                }
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                if (nt > 0 && 8 * nt >= n) break;
                uint32_t xb[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                if (xp[nt]) {
                    const uint4 a = __ldg(reinterpret_cast<const uint4*>(xp[nt] + k0 + 8 * t));
                    const uint4 b = __ldg(reinterpret_cast<const uint4*>(xp[nt] + k0 + 32 + 8 * t));
                    xb[0] = a.x, xb[1] = a.y, xb[2] = a.z, xb[3] = a.w, xb[4] = b.x, xb[5] = b.y, xb[6] = b.z, xb[7] = b.w;
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int wr = i < 2 ? 0 : 2, p = 2 * (i & 1);
                    const uint32_t A[4] = {h[wr][p], h[wr + 1][p], h[wr][p + 1], h[wr + 1][p + 1]};
                    const uint32_t B[2] = {xb[2 * i], xb[2 * i + 1]};
                    ptx::mma_f16(d[nt], A, B);
                }
            }
        });
    };
    uint4 A[NC + NS], B[NC + NS];
    load(A, 0);
    for (int j = 0; j < U; j += 2) {
        load(B, j + 1);
        work(A, j);
        if (j + 2 < U) load(A, j + 2);
        work(B, j + 1);
    }
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int col = 8 * nt + 2 * t + p;
            if (col >= n) continue;
            float* yc = y + size_t(col) * ldy + tile * 16;
            yc[g] = d[nt][p] * scale2, yc[g + 8] = d[nt][p + 2] * scale2;
        }
}

template <int FMT, int NT, int G>
void launch_prod(const uint8_t* w, const uint8_t* s, float scale2, const uint16_t* x, float* y, int n) {
    const int warps = n <= 8 ? 4 : 8;
    prod_kernel<FMT, NT, G><<<kTiles / warps, 32 * warps>>>(w, s, scale2, x, kK, y, kM, n);
    CK(cudaGetLastError());
}
template <int FMT, int G>
void run_prod(const uint8_t* w, const uint8_t* s, float scale2, const uint16_t* x, float* y, int n) {
    switch ((n + 7) / 8) {
    case 1: return launch_prod<FMT, 1, G>(w, s, scale2, x, y, n);
    case 2: return launch_prod<FMT, 2, G>(w, s, scale2, x, y, n);
    case 3: return launch_prod<FMT, 3, G>(w, s, scale2, x, y, n);
    default: return launch_prod<FMT, 4, G>(w, s, scale2, x, y, n);
    }
}

// ------------------------------------------------------------------------------------------------ the gathers
// delta[i] = sum_k s_{v, k/16} (b_{v,k} - 1/2) x_k for v = ids[i] (one row x). One warp per id, lane l on values
// 96 l .. 96 l + 95 (its 12 bit bytes are one coalesced 384-byte read per warp). SC 0: scales from the record (its 576
// bytes are 18 whole sectors); SC 1: scales from the screen's fragment order (a 32-byte sector per id and group of 4
// steps, half of it the scales of the id 8 rows away).
template <int SC>
__global__ void __launch_bounds__(256) refine_kernel(const uint8_t* __restrict__ rec, const uint8_t* __restrict__ fs,
                                                     const int* __restrict__ ids, int count, const uint16_t* __restrict__ x,
                                                     float* __restrict__ delta) {
    __shared__ float xs[kK + kK / 96];   // value k at k + k / 96: lanes 96 apart fall in different banks
    for (int i = threadIdx.x; i < kK; i += blockDim.x) xs[i + i / 96] = __half2float(__ushort_as_half(x[i]));
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int i = blockIdx.x * 8 + warp; i < count; i += gridDim.x * 8) {
        const int v = ids[i];
        const uint8_t* r = rec + size_t(v) * kRec;
        const uint32_t* bw = reinterpret_cast<const uint32_t*>(r + 192 + 12 * lane);
        const uint32_t b[3] = {__ldg(bw), __ldg(bw + 1), __ldg(bw + 2)};
        uint32_t sb[6];
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const int B = 6 * lane + k;   // block of 16 values
            if constexpr (SC == 0) {
                sb[k] = __ldg(r + B);
            } else {
                const int tile = v >> 4, rho = v & 15, gg = rho & 7, up = rho >> 3, st = B >> 2, bb = B & 3;
                sb[k] = __ldg(fs + size_t(tile) * kQ * 256 + ((st >> 2) * 16 + gg * 2 + (bb & 1)) * 16 + (st & 3) * 4 + (bb >> 1) + 2 * up);
            }
        }
        float acc = 0.f;
        const float* xl = xs + 97 * lane;
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            const float sv = __half2float(__ushort_as_half(static_cast<unsigned short>(ptx::e4m3x2_to_f16x2(sb[k]) & 0xFFFFu)));
            const uint32_t bits = b[k >> 1] >> (16 * (k & 1));
            float part = 0.f;
#pragma unroll
            for (int j = 0; j < 16; ++j) part += ((bits >> j) & 1u ? 0.5f : -0.5f) * xl[16 * k + j];
            acc += sv * part;
        }
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (lane == 0) delta[i] = acc;
    }
}

// ------------------------------------------------------------------------------------------------ data
__device__ __forceinline__ uint32_t mix(uint64_t z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return static_cast<uint32_t>(z ^ (z >> 31));
}
// mode 0: random words; 1: four E4M3 scale bytes 0x28..0x47 (2^-2 .. 1.875 x 2^1), none NaN
__global__ void fill_kernel(uint32_t* p, size_t n, uint64_t seed, int mode) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        uint32_t v = mix(seed * 0x100000001B3ull + i);
        if (mode == 1) v = (v & 0x1F1F1F1Fu) + 0x28282828u;
        p[i] = v;
    }
}
// The records' scale bytes: the same values as the fragment-order scales (so FMT 1 and 2 compute the same products).
__global__ void rec_scales_kernel(const uint8_t* fs, uint8_t* rec) {
    const size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    if (i >= size_t(kM) * (kK / 16)) return;
    const int v = static_cast<int>(i / (kK / 16)), B = static_cast<int>(i % (kK / 16));
    const int tile = v >> 4, rho = v & 15, gg = rho & 7, up = rho >> 3, st = B >> 2, bb = B & 3;
    rec[size_t(v) * kRec + B] = fs[size_t(tile) * kQ * 256 + ((st >> 2) * 16 + gg * 2 + (bb & 1)) * 16 + (st & 3) * 4 + (bb >> 1) + 2 * up];
}
void fill(void* p, size_t bytes, uint64_t seed, int mode) {
    fill_kernel<<<48 * 32, 256>>>(static_cast<uint32_t*>(p), bytes / 4, seed, mode);
    CK(cudaGetLastError());
}

// ------------------------------------------------------------------------------------------------ host reference
double e4m3_value(uint8_t b) {
    const int E = (b >> 3) & 15, m = b & 7;
    const double v = E == 0 ? m * std::ldexp(1.0, -9) : (8 + m) * std::ldexp(1.0, E - 10);
    return (b & 0x80) ? -v : v;
}
double e2m1_value(int c) {
    static const double t[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    return (c & 8) ? -t[c & 7] : t[c & 7];
}
struct Host {
    std::vector<uint8_t> nv, sc, c3, rec;   // the tiles under test only (copied back)
};
struct Frag {   // where value (tile row rho, column k) sits for lane (g, t)
    int lane, r, e, s, b, up, g;
};
Frag frag(int rho, int k) {
    const int kk = k & 63, g = rho & 7, up = rho >> 3, hi = kk >= 32, t = (kk & 31) >> 3;
    return {4 * g + t, 2 * hi + up, kk & 7, k >> 6, kk >> 4, up, g};
}
// the scale byte of (rho, k) in a tile's 12 x 256 scale bytes
size_t frag_scale(const Frag& f) { return size_t((f.s >> 2) * 16 + f.g * 2 + (f.b & 1)) * 16 + (f.s & 3) * 4 + (f.b >> 1) + 2 * f.up; }
double w_nv(const uint8_t* codes, const uint8_t* sc, int rho, int k) {
    const Frag f = frag(rho, k);
    const uint8_t byte = codes[size_t(f.s) * 512 + f.lane * 16 + f.r * 4 + f.e / 2];
    return e2m1_value(f.e & 1 ? byte >> 4 : byte & 15) * e4m3_value(sc[frag_scale(f)]);
}
int u3(const uint8_t* c3, int rho, int k) {
    const Frag f = frag(rho, k);
    auto word = [&](int i) {
        uint32_t w;
        std::memcpy(&w, c3 + size_t(f.s >> 2) * 1536 + i * 512 + f.lane * 16 + (f.s & 3) * 4, 4);
        return w;
    };
    const int gi = 2 * f.r + (f.e >> 2), b = f.e & 3;
    if (gi < 6) return (word(gi / 2) >> (8 * b + 3 * (gi % 2))) & 7;
    if (gi == 6) return ((word(0) >> (8 * b + 6)) & 3) | (((word(1) >> (8 * b + 6)) & 1) << 2);
    return ((word(1) >> (8 * b + 7)) & 1) | (((word(2) >> (8 * b + 6)) & 3) << 1);
}
double w_3(const uint8_t* c3, const uint8_t* sc, int rho, int k) { return (2 * u3(c3, rho, k) - 7) * e4m3_value(sc[frag_scale(frag(rho, k))]); }
double w_4(const uint8_t* codes, const uint8_t* sc, int rho, int k) {
    const Frag f = frag(rho, k);
    uint32_t w;
    std::memcpy(&w, codes + size_t(f.s) * 512 + f.lane * 16 + f.r * 4, 4);
    const int c = (w >> (4 * (f.e / 2 + 4 * (f.e % 2)))) & 15;
    return (c - 8 + 0.5) * e4m3_value(sc[frag_scale(f)]);
}
double w_1(const uint8_t* rec, int k) {   // (b - 1/2) s of one id's record
    const int b = (rec[192 + k / 8] >> (k % 8)) & 1;
    return (b ? 0.5 : -0.5) * e4m3_value(rec[k / 16]);
}

int fails = 0;
void check(const char* what, double got, double want, double scale) {
    const double tol = 4e-5 * scale + 1e-30;
    if (!(std::fabs(got - want) <= tol)) {
        if (fails < 8) std::printf("MISMATCH %s: got %.9g want %.9g (tol %.3g)\n", what, got, want, tol);
        ++fails;
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<int> rows = {1, 2, 4, 8, 16, 32, 64, 128, 264};
    if (argc > 1) {
        rows.clear();
        for (const char* p = argv[1]; *p;) {
            rows.push_back(std::atoi(p));
            while (*p && *p != ',') ++p;
            if (*p == ',') ++p;
        }
    }
    const int reps = argc > 2 ? std::atoi(argv[2]) : 10;
    const float scale2 = 1.0f / 3.0f;
    uint8_t *nv, *sc, *c3, *rec;
    uint16_t* x;
    float *y, *y2;
    int* ids;
    unsigned* scratch;
    CK(cudaMalloc(&nv, kNvCodes));
    CK(cudaMalloc(&sc, kScales));
    CK(cudaMalloc(&c3, k3Codes));
    CK(cudaMalloc(&rec, size_t(kM) * kRec));
    CK(cudaMalloc(&x, size_t(kMaxRows) * kK * 2));
    CK(cudaMalloc(&y, size_t(kMaxRows) * kM * 4));
    CK(cudaMalloc(&y2, size_t(32) * kM * 4));
    CK(cudaMalloc(&ids, size_t(kM) * 4));
    CK(cudaMalloc(&scratch, 64));
    fill(nv, kNvCodes, 1, 0);
    fill(sc, kScales, 2, 1);
    fill(c3, k3Codes, 3, 0);
    fill(rec, size_t(kM) * kRec, 4, 0);
    rec_scales_kernel<<<static_cast<unsigned>((size_t(kM) * (kK / 16) + 255) / 256), 256>>>(sc, rec);
    CK(cudaGetLastError());
    std::vector<uint16_t> hx(size_t(kMaxRows) * kK);
    std::vector<double> xd(hx.size());
    {
        std::mt19937 rng(7);
        std::uniform_real_distribution<float> dist(-2.f, 2.f);
        for (size_t i = 0; i < hx.size(); ++i) {
            const __half h = __float2half_rn(dist(rng));
            std::memcpy(&hx[i], &h, 2);
            xd[i] = __half2float(h);
        }
    }
    CK(cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());

    const ProdMatrix m{WFmt::nvfp4, kM, kK, prod_chains(WFmt::nvfp4, kM, kK), nv, sc, scale2};
    std::printf("head %d x %d: NVFP4 %.1f MB (codes %.1f + scales %.1f), 3-bit plane %.1f MB (codes %.1f + the same scales), "
                "1-bit plane %.1f MB (+ scales %.1f); screen K-plan chains %d\n",
                kM, kK, (kNvCodes + kScales) / 1e6, kNvCodes / 1e6, kScales / 1e6, (k3Codes + kScales) / 1e6, k3Codes / 1e6,
                size_t(kM) * kK / 8 / 1e6, kScales / 1e6, m.chains);

    // ---- correctness: our NVFP4 loop against prod (bits), the 3-bit products and the refinement against the host
    const int test_tiles[] = {0, 1, 7777, kTiles - 1};
    Host H;
    auto fetch = [&](int tile) {
        H.nv.resize(size_t(kS) * 512), H.sc.resize(size_t(kQ) * 256), H.c3.resize(size_t(kQ) * 1536), H.rec.resize(size_t(16) * kRec);
        CK(cudaMemcpy(H.nv.data(), nv + size_t(tile) * kS * 512, H.nv.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(H.sc.data(), sc + size_t(tile) * kQ * 256, H.sc.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(H.c3.data(), c3 + size_t(tile) * kQ * 1536, H.c3.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(H.rec.data(), rec + size_t(tile) * 16 * kRec, H.rec.size(), cudaMemcpyDeviceToHost));
    };
    std::vector<float> hy(size_t(32) * kM), hy2(size_t(32) * kM);
    long long checked = 0;
    for (int n : {1, 3, 8, 13, 32}) {
        // FMT 0 against prod: the same mma sequence, so the same bits
        CK(prod(m, XFmt::x16, x, kK, y, kM, n, nullptr, nullptr, false, ProdLaunch{0, 0, 0, 0, -1}));
        run_prod<0, 8>(nv, sc, scale2, x, y2, n);
        CK(cudaMemcpy(hy.data(), y, size_t(n) * kM * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hy2.data(), y2, size_t(n) * kM * 4, cudaMemcpyDeviceToHost));
        size_t diff = 0;
        for (size_t i = 0; i < size_t(n) * kM; ++i) diff += std::memcmp(&hy[i], &hy2[i], 4) != 0;
        if (diff) std::printf("MISMATCH FMT 0 vs prod at %d rows: %zu values differ\n", n, diff), ++fails;
        checked += static_cast<long long>(n) * kM;
        for (int fmt : {1, 2, 3, 4}) {
            for (int G : {4, 8}) {
                if (fmt == 1) G == 4 ? run_prod<1, 4>(c3, sc, scale2, x, y2, n) : run_prod<1, 8>(c3, sc, scale2, x, y2, n);
                if (fmt == 2) G == 4 ? run_prod<2, 4>(c3, rec, scale2, x, y2, n) : run_prod<2, 8>(c3, rec, scale2, x, y2, n);
                if (fmt == 3) G == 4 ? run_prod<3, 4>(rec, rec, scale2, x, y2, n) : run_prod<3, 8>(rec, rec, scale2, x, y2, n);
                if (fmt == 4) G == 4 ? run_prod<4, 4>(nv, sc, scale2, x, y2, n) : run_prod<4, 8>(nv, sc, scale2, x, y2, n);
                CK(cudaMemcpy(hy2.data(), y2, size_t(n) * kM * 4, cudaMemcpyDeviceToHost));
                std::vector<double> wrow(kK);
                for (int tile : test_tiles) {
                    fetch(tile);
                    for (int rho = 0; rho < 16; ++rho) {
                        for (int k = 0; k < kK; ++k)
                            wrow[k] = fmt == 3   ? w_1(H.rec.data() + size_t(rho) * kRec, k)
                                      : fmt == 4 ? w_4(H.nv.data(), H.sc.data(), rho, k)
                                                 : w_3(H.c3.data(), H.sc.data(), rho, k);
                        for (int c = 0; c < n; ++c) {
                            double sum = 0, mag = 0;
                            for (int k = 0; k < kK; ++k) sum += wrow[k] * xd[size_t(c) * kK + k], mag += std::fabs(wrow[k] * xd[size_t(c) * kK + k]);
                            char what[64];
                            std::snprintf(what, sizeof what, "FMT %d G %d rows %d tile %d id %d col %d", fmt, G, n, tile, rho, c);
                            check(what, hy2[size_t(c) * kM + tile * 16 + rho], sum * scale2, mag * scale2);
                            ++checked;
                        }
                    }
                }
            }
        }
        // the NVFP4 values themselves once (prod is tested elsewhere; this checks the host decode of the layout)
        if (n == 1)
            for (int tile : test_tiles) {
                fetch(tile);
                for (int rho = 0; rho < 16; ++rho) {
                    double sum = 0, mag = 0;
                    for (int k = 0; k < kK; ++k) {
                        const double wv = w_nv(H.nv.data(), H.sc.data(), rho, k);
                        sum += wv * xd[k], mag += std::fabs(wv * xd[k]);
                    }
                    check("NVFP4 host decode", hy[size_t(tile) * 16 + rho], sum * scale2, mag * scale2);
                }
            }
    }
    // the gathers against the host, on a list of ids
    std::vector<int> hids(kM);
    {
        std::mt19937 rng(11);
        std::vector<int> all(kM);
        for (int i = 0; i < kM; ++i) all[i] = i;
        std::shuffle(all.begin(), all.end(), rng);
        hids = all;
    }
    {
        const int cnt = 4096;
        std::vector<int> l(hids.begin(), hids.begin() + cnt);
        std::sort(l.begin(), l.end());
        CK(cudaMemcpy(ids, l.data(), cnt * 4, cudaMemcpyHostToDevice));
        std::vector<uint8_t> r(kRec);
        for (int SC : {0, 1}) {
            if (SC == 0) refine_kernel<0><<<48 * 4, 256>>>(rec, sc, ids, cnt, x, y2);
            else refine_kernel<1><<<48 * 4, 256>>>(rec, sc, ids, cnt, x, y2);
            CK(cudaGetLastError());
            std::vector<float> dl(cnt);
            CK(cudaMemcpy(dl.data(), y2, cnt * 4, cudaMemcpyDeviceToHost));
            for (int i = 0; i < cnt; i += 61) {
                CK(cudaMemcpy(r.data(), rec + size_t(l[i]) * kRec, kRec, cudaMemcpyDeviceToHost));
                double sum = 0, mag = 0;
                for (int k = 0; k < kK; ++k) sum += w_1(r.data(), k) * xd[k], mag += std::fabs(w_1(r.data(), k) * xd[k]);
                check(SC ? "refine (fragment scales)" : "refine (record scales)", dl[i], sum, mag);
                ++checked;
            }
        }
    }
    std::printf("CHECK %lld values: %s\n", checked, fails ? "FAIL" : "ok");
    if (fails) return 1;

    // ---- speed
    lab::raw_read(nv, kNvCodes, scratch, reps);
    const double bnv = double(kNvCodes + kScales), b3 = double(k3Codes + kScales), b1 = double(size_t(kM) * kRec);
    for (int n : rows) {
        char name[96];
        std::snprintf(name, sizeof name, "prod_rows NVFP4 (today's screen) n=%d", n);
        lab::report(name, bnv, lab::time_gpu([&] { CK(prod_rows(m, XFmt::x16, x, kK, y, kM, n, nullptr, nullptr, false)); }, reps));
        if (n > 32) continue;
        std::snprintf(name, sizeof name, "lab loop NVFP4 G8 n=%d", n);
        lab::report(name, bnv, lab::time_gpu([&] { run_prod<0, 8>(nv, sc, scale2, x, y, n); }, reps));
        std::snprintf(name, sizeof name, "lab loop NVFP4 G4 n=%d", n);
        lab::report(name, bnv, lab::time_gpu([&] { run_prod<0, 4>(nv, sc, scale2, x, y, n); }, reps));
        std::snprintf(name, sizeof name, "lab loop int4 (same bytes) G8 n=%d", n);
        lab::report(name, bnv, lab::time_gpu([&] { run_prod<4, 8>(nv, sc, scale2, x, y, n); }, reps));
        std::snprintf(name, sizeof name, "lab loop int4 (same bytes) G4 n=%d", n);
        lab::report(name, bnv, lab::time_gpu([&] { run_prod<4, 4>(nv, sc, scale2, x, y, n); }, reps));
        std::snprintf(name, sizeof name, "lab loop 3-bit G4 n=%d", n);
        lab::report(name, b3, lab::time_gpu([&] { run_prod<1, 4>(c3, sc, scale2, x, y, n); }, reps));
        std::snprintf(name, sizeof name, "lab loop 3-bit G8 n=%d", n);
        lab::report(name, b3, lab::time_gpu([&] { run_prod<1, 8>(c3, sc, scale2, x, y, n); }, reps));
        std::snprintf(name, sizeof name, "lab loop 3-bit rec scales G8 n=%d", n);
        lab::report(name, b3, lab::time_gpu([&] { run_prod<2, 8>(c3, rec, scale2, x, y, n); }, reps));
        std::snprintf(name, sizeof name, "lab whole 1-bit plane + scales G8 n=%d", n);
        lab::report(name, b1, lab::time_gpu([&] { run_prod<3, 8>(rec, rec, scale2, x, y, n); }, reps));
    }
    for (int cnt : {1024, 8192, 32768, 131072, 262144}) {
        std::vector<int> l(hids.begin(), hids.begin() + cnt);
        std::sort(l.begin(), l.end());
        CK(cudaMemcpy(ids, l.data(), size_t(cnt) * 4, cudaMemcpyHostToDevice));
        const int grid = std::min((cnt + 7) / 8, 48 * 8);
        char name[96];
        std::snprintf(name, sizeof name, "refine gather, record scales, %d ids", cnt);
        lab::report(name, double(cnt) * kRec, lab::time_gpu([&] { refine_kernel<0><<<grid, 256>>>(rec, sc, ids, cnt, x, y2); }, reps));
        std::snprintf(name, sizeof name, "refine gather, fragment scales, %d ids", cnt);
        lab::report(name, double(cnt) * (384 + 384), lab::time_gpu([&] { refine_kernel<1><<<grid, 256>>>(rec, sc, ids, cnt, x, y2); }, reps));
    }
    return 0;
}
