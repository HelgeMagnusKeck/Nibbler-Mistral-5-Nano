// head2.cu - the stage-2 output head (design A15, spec 07 7.2): two byte planes of an int16 fixed-point head in
// place of the BF16 lm_head. Pass 1 multiplies the high plane, pass 2 rescores with both planes the ids whose upper
// bound reaches the K-th largest lower bound (proof in README "Stage 2"), the full pass multiplies both planes for
// rows that need every logit. Every product of a weight row is one function of that row and the activation row (the
// same mma chain in pass 1, the rescoring and the full pass), so a row's results never depend on n or the others.
#include "src/kern/head/head2.h"
#include "src/kern/prod/prod_core.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>

namespace fp4::kern {
namespace {

constexpr int V = kHeadVocab, H = kHeadHidden, R = kHeadMaxRows, M = kHead2MaxCand;
constexpr int kChunks = 485, kChunk = V / kChunks;   // 512 ids (32 tiles) per selection chunk
static_assert(kChunk * kChunks == V);
constexpr int kSteps = H / 64;                       // 32 chunks of 64 values along K
constexpr uint32_t kLoOff = 32768;                   // low plane of a tile, after the high plane
// Slack of the bound beyond the low plane (README "Stage 2", condition 1): eps = s (min(e2 n2, 128 n1) + kKappa n1).
// gamma = 4 (K/16 + 8 + 1) 2^-24 bounds one f32 mma chain over K = 2048 relative to sum |p| (2x the prod bound);
// kKappa = 512 * 127 gamma (two high-plane chains) + 128 gamma (low chain) + 3.03 * 32768 * 2^-24 (final roundings).
constexpr float kKappa = 2.14f;

struct Scr {
    uint16_t* x16;   // [R][H] f16 activation rows
    float2* norms;   // [R] {n1, n2} of the f16 rows, rounded up
    uint2* cstat;    // [R][kChunks] {max lo, max up} as ordered integers (enc), atomically by pass 1
    float* tau;      // [R]
    int* cnt;        // [R] candidates collected (may exceed M)
    int* need;       // [R] the row runs the full pass
    int* ctr;        // tiles claimed by pass 1 beyond the first per warp
    int* cand;       // [R][M]
    float* candz;    // [R][M]
    void* sel;       // stage-1 selection scratch (head_scratch_bytes)
};
constexpr size_t kOffX = 0, kOffN = kOffX + size_t(R) * H * 2, kOffC = kOffN + 256, kOffT = kOffC + size_t(R) * kChunks * 8,
                 kOffCnt = kOffT + 256, kOffNeed = kOffCnt + 256, kOffCand = kOffNeed + 256,
                 kOffZ = kOffCand + size_t(R) * M * 4, kOffSel = kOffZ + size_t(R) * M * 4;
Scr split(void* base) {
    char* b = static_cast<char*>(base);
    return {reinterpret_cast<uint16_t*>(b + kOffX), reinterpret_cast<float2*>(b + kOffN), reinterpret_cast<uint2*>(b + kOffC),
            reinterpret_cast<float*>(b + kOffT),    reinterpret_cast<int*>(b + kOffCnt),  reinterpret_cast<int*>(b + kOffNeed),
            reinterpret_cast<int*>(b + kOffNeed + 128), reinterpret_cast<int*>(b + kOffCand),   reinterpret_cast<float*>(b + kOffZ),  b + kOffSel};
}

__device__ __forceinline__ int live(int ncap, const int* n_live) { return n_live ? min(ncap, *n_live) : ncap; }
// f32 <-> unsigned with the same order (for atomicMax of floats); -0 < +0, fine for maxima.
__device__ __forceinline__ uint32_t enc(float f) {
    const uint32_t b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : b | 0x80000000u;
}
__device__ __forceinline__ float dec(uint32_t u) { return __uint_as_float((u & 0x80000000u) ? u & 0x7fffffffu : ~u); }
__device__ __forceinline__ int krow(const int* k_row, int k, int j) { return k_row ? max(1, min(k, k_row[j])) : k; }
__device__ __forceinline__ bool better(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }

// Two offset-binary bytes of w (selector 0x4140: bytes 0, 1; 0x4342: bytes 2, 3) -> f16x2 of (byte - 128), exact:
// f16 0x64bb is 1024 + bb, minus 1152.
__device__ __forceinline__ uint32_t dec2(uint32_t w, uint32_t sel) {
    uint32_t r = __byte_perm(w, 0x64646464u, sel), d;
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(r), "r"(0x64806480u));
    return d;
}

// The interval half-width of id v for one activation row (rounded up at every step).
__device__ __forceinline__ float eps_of(float2 sv, float2 nm) {
    const float m = fminf(__fmul_ru(sv.y, nm.y), __fmul_ru(128.f, nm.x));
    return __fmul_ru(sv.x, __fadd_ru(m, __fmul_ru(kKappa, nm.x)));
}

// ---- The canonical chain of one 16-row tile (rows may be gathered): lane (g, t) holds row g's and row g + 8's 16 bytes
// of chunk c at 64 c + 16 t; mma i takes K 64 c + 16 t + 4 i .. + 3 (the K0 slot order of prod_core). P_h (high plane)
// and P_l (low plane) are two accumulators, each in ascending k: pass 1 runs only the first, with the same steps.
template <int PLANES, int G>
struct Unit {
    uint4 w[G * PLANES * 2];
};

template <int PLANES, int G>
__device__ __forceinline__ void load_unit(Unit<PLANES, G>& u, const uint8_t* rg, const uint8_t* rg8, int s0, int t) {
#pragma unroll
    for (int jj = 0; jj < G; ++jj) {
        const int off = (s0 + jj) * 64 + 16 * t;
        u.w[(jj * PLANES) * 2] = ptx::ldw(rg + off);
        u.w[(jj * PLANES) * 2 + 1] = ptx::ldw(rg8 + off);
        if constexpr (PLANES == 2) {
            u.w[(jj * 2 + 1) * 2] = ptx::ldw(rg + kLoOff + off);
            u.w[(jj * 2 + 1) * 2 + 1] = ptx::ldw(rg8 + kLoOff + off);
        }
    }
}

template <int PLANES, int NT, int G>
__device__ __forceinline__ void work_unit(const Unit<PLANES, G>& u, int s0, const uint16_t* const (&xp)[NT], int ncol, int t,
                                          float (&dh)[NT][4], float (&dl)[NT][4]) {
#pragma unroll
    for (int jj = 0; jj < G; ++jj) {
        const int k0 = (s0 + jj) * 64;
        uint32_t ah[4][4], al[4][4];
        {
            const uint4 a = u.w[(jj * PLANES) * 2], b = u.w[(jj * PLANES) * 2 + 1];
            const uint32_t wa[4] = {a.x, a.y, a.z, a.w}, wb[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
                ah[i][0] = dec2(wa[i], 0x4140), ah[i][1] = dec2(wb[i], 0x4140), ah[i][2] = dec2(wa[i], 0x4342),
                ah[i][3] = dec2(wb[i], 0x4342);
        }
        if constexpr (PLANES == 2) {
            const uint4 a = u.w[(jj * 2 + 1) * 2], b = u.w[(jj * 2 + 1) * 2 + 1];
            const uint32_t wa[4] = {a.x, a.y, a.z, a.w}, wb[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
                al[i][0] = dec2(wa[i], 0x4140), al[i][1] = dec2(wb[i], 0x4140), al[i][2] = dec2(wa[i], 0x4342),
                al[i][3] = dec2(wb[i], 0x4342);
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            if (nt > 0 && 8 * nt >= ncol) break;
            uint32_t xb[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (xp[nt]) {
                prodcore::ldx8<prodcore::kNVFP4>(xp[nt] + k0 + 16 * t, xb);
                prodcore::ldx8<prodcore::kNVFP4>(xp[nt] + k0 + 16 * t + 8, xb + 4);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t B[2] = {xb[2 * i], xb[2 * i + 1]};
                ptx::mma_f16(dh[nt], ah[i], B);
                if constexpr (PLANES == 2) ptx::mma_f16(dl[nt], al[i], B);
            }
        }
    }
}

// The whole chain of one tile with two units in flight. `before` runs after the first unit's loads are issued
// (the PDL wait and the column setup for static weights); it fills xp and ncol.
template <int PLANES, int NT, int G, class F>
__device__ __forceinline__ void tile_chain(const uint8_t* rg, const uint8_t* rg8, int t, const uint16_t* (&xp)[NT], int& ncol,
                                           float (&dh)[NT][4], float (&dl)[NT][4], F&& before) {
    constexpr int NU = kSteps / G;
    static_assert(NU % 2 == 0);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) dh[nt][i] = dl[nt][i] = 0.f;
    Unit<PLANES, G> A, B;
    load_unit<PLANES, G>(A, rg, rg8, 0, t);
    load_unit<PLANES, G>(B, rg, rg8, G, t);
    before();
#pragma unroll 1
    for (int u = 0; u < NU; u += 2) {
        work_unit<PLANES, NT, G>(A, u * G, xp, ncol, t, dh, dl);
        if (u + 2 < NU) load_unit<PLANES, G>(A, rg, rg8, (u + 2) * G, t);
        work_unit<PLANES, NT, G>(B, (u + 1) * G, xp, ncol, t, dh, dl);
        if (u + 3 < NU) load_unit<PLANES, G>(B, rg, rg8, (u + 3) * G, t);
    }
}

__device__ __forceinline__ float value_a(float s, float ph) { return __fmul_rn(s, __fmul_rn(256.f, ph)); }
__device__ __forceinline__ float value_z(float s, float ph, float pl) { return __fmul_rn(s, __fadd_rn(__fmul_rn(256.f, ph), pl)); }

// ---- prep: f16 rows, their norms, the per-row state of the selection.
template <class XT>
__global__ void __launch_bounds__(256) prep_kernel(const XT* x, int ldx, int ncap, const int* n_live, const int* full_rows,
                                                   int full_all, Scr s) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const int j = blockIdx.x, tid = threadIdx.x;
    if (j == 0 && tid == 0) *s.ctr = 0;
    if (j >= live(ncap, n_live)) return;
    float v[8];
    if constexpr (sizeof(XT) == 4) {
        const float4 a = *reinterpret_cast<const float4*>(x + size_t(j) * ldx + 8 * tid);
        const float4 b = *reinterpret_cast<const float4*>(x + size_t(j) * ldx + 8 * tid + 4);
        v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
    } else {   // bf16 rows
        const uint4 a = *reinterpret_cast<const uint4*>(x + size_t(j) * ldx + 8 * tid);
        const uint32_t w[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) v[2 * i] = __uint_as_float(w[i] << 16), v[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
    }
    uint32_t o[4];
    double s1 = 0, s2 = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        o[i] = ptx::pack_f16(v[2 * i], v[2 * i + 1]);
        const __half2 hh = *reinterpret_cast<const __half2*>(&o[i]);
        const double a = __low2float(hh), b = __high2float(hh);
        s1 += fabs(a) + fabs(b), s2 += a * a + b * b;
    }
    *reinterpret_cast<uint4*>(s.x16 + size_t(j) * H + 8 * tid) = make_uint4(o[0], o[1], o[2], o[3]);
#pragma unroll
    for (int d = 16; d; d >>= 1) s1 += __shfl_xor_sync(0xffffffffu, s1, d), s2 += __shfl_xor_sync(0xffffffffu, s2, d);
    __shared__ double r1[8], r2[8];
    if ((tid & 31) == 0) r1[tid >> 5] = s1, r2[tid >> 5] = s2;
    __syncthreads();
    if (tid == 0) {
        double a = 0, b = 0;
        for (int w = 0; w < 8; ++w) a += r1[w], b += r2[w];
        // n1, n2 only enter the bounds: rounded up (a slack of 1e-9 relative covers the double sums' own rounding)
        s.norms[j] = make_float2(__double2float_ru(a * (1 + 1e-9)), __double2float_ru(__dsqrt_ru(b * (1 + 1e-9))));
        s.cnt[j] = 0;
        s.need[j] = full_all || (full_rows && full_rows[j] != 0);
        s.tau[j] = -INFINITY;
    }
    for (int c = tid; c < kChunks; c += 256) s.cstat[size_t(j) * kChunks + c] = make_uint2(enc(-INFINITY), enc(-INFINITY));
}

// ---- pass 1, persistent: warp w starts with tile w, then claims tiles from a counter (reset by prep); the unit
// pipeline runs on across tile boundaries, so a warp never drains between tiles.
// With STATS the epilogue also folds each tile's lower and upper bounds into its chunk's maxima (selection step 1).
template <int NT, int G, bool STATS>
__global__ void __launch_bounds__(256) pass1p_kernel(const uint8_t* planes, const float2* table, int ncap,
                                                     const int* n_live, Scr s, float* out, int ldo) {
    constexpr int NU = kSteps / G;
    ptx::pdl_trigger();
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int wpb = blockDim.x >> 5, nw = gridDim.x * wpb;
    int Ta = blockIdx.x * wpb + (threadIdx.x >> 5), ua = 0;
    int next = -1;   // the tile after the current one (claimed after the wait)
    auto rows = [&](int T, const uint8_t*& rg, const uint8_t*& rg8) {
        const uint8_t* tile = planes + size_t(T) * kHead2TileBytes;
        rg = tile + g * 2048, rg8 = tile + (g + 8) * 2048;
    };
    auto claim = [&]() {
        int v = 0;
        if (lane == 0) v = nw + atomicAdd(s.ctr, 1);
        return __shfl_sync(0xffffffffu, v, 0);
    };
    Unit<1, G> A, B;
    const uint8_t *ra, *ra8, *rb, *rb8;
    rows(Ta, ra, ra8);
    load_unit<1, G>(A, ra, ra8, 0, t);
    int Tb = Ta, ub = 1;
    rb = ra, rb8 = ra8;
    load_unit<1, G>(B, rb, rb8, G, t);
    ptx::pdl_wait();
    const int n = live(ncap, n_live);
    const uint16_t* xp[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) xp[nt] = 8 * nt + g < n ? s.x16 + size_t(8 * nt + g) * H : nullptr;
    next = claim();
    float2 nm[NT][2];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int p = 0; p < 2; ++p) nm[nt][p] = STATS && 8 * nt + 2 * t + p < n ? s.norms[8 * nt + 2 * t + p] : make_float2(0.f, 0.f);
    float dh[NT][4], dl[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) dh[nt][i] = dl[nt][i] = 0.f;
    auto finish = [&](int T) {
        const int v0 = T * 16 + g;
        const float2 t0 = table[v0], t8 = table[v0 + 8];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            if (nt > 0 && 8 * nt >= n) break;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int col = 8 * nt + 2 * t + p;
                const float a0 = value_a(t0.x, dh[nt][p]), a8 = value_a(t8.x, dh[nt][p + 2]);
                if (col < n) out[size_t(col) * ldo + v0] = a0, out[size_t(col) * ldo + v0 + 8] = a8;
                if constexpr (STATS) {
                    const float e0 = eps_of(t0, nm[nt][p]), e8 = eps_of(t8, nm[nt][p]);
                    float lo = fmaxf(__fsub_rd(a0, e0), __fsub_rd(a8, e8)), up = fmaxf(__fadd_ru(a0, e0), __fadd_ru(a8, e8));
#pragma unroll
                    for (int d = 4; d < 32; d <<= 1)
                        lo = fmaxf(lo, __shfl_xor_sync(0xffffffffu, lo, d)), up = fmaxf(up, __shfl_xor_sync(0xffffffffu, up, d));
                    if (g == 0 && col < n) {
                        uint2* cs = s.cstat + size_t(col) * kChunks + (T >> 5);
                        atomicMax(&cs->x, enc(lo));
                        atomicMax(&cs->y, enc(up));
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) dh[nt][i] = 0.f;
        }
    };
    // advance (T, u) by one unit; a new tile takes `next` and claims the one after it
    auto advance = [&](int& T, int& u, const uint8_t*& r, const uint8_t*& r8) {
        if (++u == NU) {
            u = 0, T = next;
            if (T < kHead2Tiles) {
                rows(T, r, r8);
                next = claim();
            }
        }
    };
#pragma unroll 1
    for (;;) {   // A holds (Ta, ua); B holds its successor (Tb, ub) unless Tb is past the end
        work_unit<1, NT, G>(A, ua * G, xp, n, t, dh, dl);
        if (ua == NU - 1) finish(Ta);
        if (Tb >= kHead2Tiles) break;
        Ta = Tb, ua = ub, ra = rb, ra8 = rb8;
        advance(Ta, ua, ra, ra8);
        if (Ta < kHead2Tiles) load_unit<1, G>(A, ra, ra8, ua * G, t);
        work_unit<1, NT, G>(B, ub * G, xp, n, t, dh, dl);
        if (ub == NU - 1) finish(Tb);
        if (Ta >= kHead2Tiles) break;
        Tb = Ta, ub = ua, rb = ra, rb8 = ra8;
        advance(Tb, ub, rb, rb8);
        if (Tb < kHead2Tiles) load_unit<1, G>(B, rb, rb8, ub * G, t);
    }
}

// ---- full pass for the rows with need[j]: persistent warps over all tiles, both planes, z into out[j].
// approx: out holds the screen's y; an id with y < tau of its row gets -inf (read before the same thread writes it).
// ex (Head2::exact_full, may be null): rows with ex[j] != 0 keep every exact logit (no screen, no tau).
template <int NT>
__global__ void __launch_bounds__(256) full_kernel(const uint8_t* planes, const float2* table, int ncap, const int* n_live,
                                                   Scr s, float* out, int ldo, int approx, const int* ex) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    __shared__ int fl[R], nf;
    const int n = live(ncap, n_live);
    if (threadIdx.x == 0) {
        int c = 0;
        for (int j = 0; j < n; ++j)
            if (s.need[j]) fl[c++] = j;
        nf = c;
    }
    __syncthreads();
    const int nc = nf;
    if (nc == 0) return;
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int wpb = blockDim.x >> 5;
    for (int T = blockIdx.x * wpb + (threadIdx.x >> 5); T < kHead2Tiles; T += gridDim.x * wpb) {
        const uint8_t* tile = planes + size_t(T) * kHead2TileBytes;
        const uint16_t* xp[NT];
        int ncol = nc;
        float dh[NT][4], dl[NT][4];
        tile_chain<2, NT, 2>(tile + g * 2048, tile + (g + 8) * 2048, t, xp, ncol, dh, dl, [&] {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) xp[nt] = 8 * nt + g < nc ? s.x16 + size_t(fl[8 * nt + g]) * H : nullptr;
        });
        const int v0 = T * 16 + g;
        const float s0 = table[v0].x, s8 = table[v0 + 8].x;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int col = 8 * nt + 2 * t + p;
                if (col < nc) {
                    float* o = out + size_t(fl[col]) * ldo;
                    float z0 = value_z(s0, dh[nt][p], dl[nt][p]), z8 = value_z(s8, dh[nt][p + 2], dl[nt][p + 2]);
                    if (approx && !(ex && ex[fl[col]])) {
                        const float tau = s.tau[fl[col]];
                        if (o[v0] < tau) z0 = -INFINITY;
                        if (o[v0 + 8] < tau) z8 = -INFINITY;
                    }
                    o[v0] = z0;
                    o[v0 + 8] = z8;
                }
            }
    }
}

// ---- selection 2: tau = the k-th largest lower bound of the row. L = the k-th largest chunk maximum (bitonic sort of
// the 485 maxima, thread c = chunk c) is a lower bound of it; the lower bounds >= L are gathered and ranked. If there
// are too many (near-constant rows), tau = L, which is still valid (k ids have lo >= L), only less tight.
constexpr int kTauCap = 2048, kTauThreads = 512, kStatThreads = 256;
// approx > 0 (Head2::approx): a holds the screen's y, no interval (eps = 0), K = approx, and full rows get tau too
// (their full pass keeps only the ids with y >= tau).
__global__ void __launch_bounds__(kTauThreads) tau_kernel(const float* a, int lda, const float2* table, int ncap, const int* n_live,
                                                          int k, const int* k_row, Scr s, int approx, const int* ex) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const int j = blockIdx.x, c = threadIdx.x;
    if (j >= live(ncap, n_live) || (s.need[j] && (!approx || (ex && ex[j])))) return;
    const int K = approx ? approx : krow(k_row, k, j);
    __shared__ float srt[kTauThreads];
    __shared__ int qual[kChunks];
    __shared__ float cv[kTauCap];
    __shared__ int ci[kTauCap];
    __shared__ int nq, ncand;
    const float m = c < kChunks ? dec(s.cstat[size_t(j) * kChunks + c].x) : -INFINITY;
    srt[c] = m;
    if (c == 0) nq = 0, ncand = 0;
    __syncthreads();
    for (int size = 2; size <= kTauThreads; size <<= 1)   // descending bitonic sort
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int o = c ^ stride;
            if (o > c) {
                const float x = srt[c], y = srt[o];
                const bool desc = (c & size) == 0;
                if (desc ? x < y : x > y) srt[c] = y, srt[o] = x;
            }
            __syncthreads();
        }
    const float L = srt[K - 1];
    if (c < kChunks && m >= L) qual[atomicAdd(&nq, 1)] = c;
    __syncthreads();
    // Thread c takes id c of every qualifying chunk, kTauU chunks' loads in flight at once (one dependent L2 round trip
    // per chunk made this loop most of the kernel's ~50 us at 1 row). The candidates' order in cv / ci depends on the
    // atomics anyway; the rank below is a total order, so tau does not.
    static_assert(kChunk == kTauThreads);
    constexpr int kTauU = 8;
    const float2 nm = s.norms[j];
    const float* aj = a + size_t(j) * lda;
    for (int q0 = 0; q0 < nq; q0 += kTauU) {
        float lo[kTauU];
#pragma unroll
        for (int u = 0; u < kTauU; ++u)
            if (q0 + u < nq) {
                const int v = qual[q0 + u] * kChunk + c;
                lo[u] = approx ? aj[v] : __fsub_rd(aj[v], eps_of(table[v], nm));
            }
#pragma unroll
        for (int u = 0; u < kTauU; ++u)
            if (q0 + u < nq && lo[u] >= L) {
                const int slot = atomicAdd(&ncand, 1);
                if (slot < kTauCap) cv[slot] = lo[u], ci[slot] = qual[q0 + u] * kChunk + c;
            }
    }
    __syncthreads();
    const int cnt = ncand;
    if (cnt > kTauCap) {
        if (c == 0) s.tau[j] = L;
        return;
    }
    // rank of each candidate (the number that are better), a thread's up to kTauCap / kTauThreads candidates in one
    // pass over the list
    constexpr int kPer = kTauCap / kTauThreads;
    float mv[kPer];
    int mi[kPer], rank[kPer];
#pragma unroll
    for (int e = 0; e < kPer; ++e) {
        const int i = c + e * kTauThreads;
        mv[e] = i < cnt ? cv[i] : 0.f, mi[e] = i < cnt ? ci[i] : 0, rank[e] = 0;
    }
    for (int q = 0; q < cnt; ++q) {
        const float qv = cv[q];
        const int qi = ci[q];
#pragma unroll
        for (int e = 0; e < kPer; ++e) rank[e] += better(qv, qi, mv[e], mi[e]);
    }
#pragma unroll
    for (int e = 0; e < kPer; ++e)
        if (c + e * kTauThreads < cnt && rank[e] == K - 1) s.tau[j] = mv[e];
}

// ---- selection 3: every id with up >= tau into the row's candidate list (any order; the ranking below is total).
__global__ void __launch_bounds__(kStatThreads) collect_kernel(const float* a, int lda, const float2* table, int ncap,
                                                               const int* n_live, Scr s, int approx) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const int j = blockIdx.x / kChunks, c = blockIdx.x % kChunks, tid = threadIdx.x;
    if (j >= live(ncap, n_live) || s.need[j]) return;
    const float tau = s.tau[j];
    if (dec(s.cstat[size_t(j) * kChunks + c].y) < tau) return;
    const float2 nm = s.norms[j];
    for (int i = tid; i < kChunk; i += kStatThreads) {
        const int v = c * kChunk + i;
        if ((approx ? a[size_t(j) * lda + v] : __fadd_ru(a[size_t(j) * lda + v], eps_of(table[v], nm))) >= tau) {
            const int slot = atomicAdd(&s.cnt[j], 1);
            if (slot < M) s.cand[size_t(j) * M + slot] = v;
        }
    }
}

// ---- approximate head, selection 1: the chunk maxima of the screen's y (both halves of cstat: no interval).
constexpr int kCmThreads = 128;
__global__ void __launch_bounds__(kCmThreads) chunkmax_kernel(const float* a, int lda, int ncap, const int* n_live, Scr s) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const int c = blockIdx.x, j = blockIdx.y, tid = threadIdx.x;
    if (j >= live(ncap, n_live)) return;
    const float4 q = *reinterpret_cast<const float4*>(a + size_t(j) * lda + size_t(c) * kChunk + 4 * tid);
    float m = fmaxf(fmaxf(q.x, q.y), fmaxf(q.z, q.w));
#pragma unroll
    for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
    __shared__ float w[kCmThreads / 32];
    if ((tid & 31) == 0) w[tid >> 5] = m;
    __syncthreads();
    if (tid == 0) {
        const uint32_t e = enc(fmaxf(fmaxf(w[0], w[1]), fmaxf(w[2], w[3])));
        s.cstat[size_t(j) * kChunks + c] = make_uint2(e, e);
    }
}
static_assert(kChunk == 4 * kCmThreads);

// ---- rescoring: exact two-plane values of listed ids (gathered 16-row tiles, column 0 = the row's f16 activations).
// ids: [ncap][ldi]; count per row = cnt ? cnt[j] : fixed. A row with need[j] (or a count above M) is skipped and
// marked need (CTA (j, 0)).
constexpr int kRsWarps = 4, kRsY = 8;
__global__ void __launch_bounds__(32 * kRsWarps) rescore_kernel(const uint8_t* planes, const float2* table, int ncap,
                                                                const int* n_live, const uint16_t* x16, const int* ids, int ldi,
                                                                const int* cnt, int fixed, int* need, float* z, int ldz) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const int j = blockIdx.x;
    if (j >= live(ncap, n_live)) return;
    const int c = cnt ? cnt[j] : fixed;
    if (need) {
        if (need[j]) return;
        if (c > M) {
            if (blockIdx.y == 0 && threadIdx.x == 0) need[j] = 1;
            return;
        }
    }
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int* row_ids = ids + size_t(j) * ldi;
    const int q0 = blockIdx.y * kRsWarps + (threadIdx.x >> 5);
    // every row this warp will rescore into L2 first (2 KB per plane): the chains below then wait for L2, not DRAM
    for (int q = q0; 16 * q < c; q += kRsY * kRsWarps)
        if (lane < 16 && 16 * q + lane < c) {
            const uint8_t* r = planes + size_t(row_ids[16 * q + lane] >> 4) * kHead2TileBytes + (row_ids[16 * q + lane] & 15) * 2048;
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], 2048;" ::"l"(r) : "memory");
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], 2048;" ::"l"(r + kLoOff) : "memory");
        }
    for (int q = q0; 16 * q < c; q += kRsY * kRsWarps) {
        const int ia = 16 * q + g, ib = ia + 8;
        const int va = ia < c ? row_ids[ia] : 0, vb = ib < c ? row_ids[ib] : 0;
        auto row_ptr = [&](int v) { return planes + size_t(v >> 4) * kHead2TileBytes + (v & 15) * 2048; };
        const uint16_t* xp[1];
        int ncol = 1;
        float dh[1][4], dl[1][4];
        tile_chain<2, 1, 4>(row_ptr(va), row_ptr(vb), t, xp, ncol, dh, dl,
                            [&] { xp[0] = g == 0 ? x16 + size_t(j) * H : nullptr; });
        // column 0 lives in lanes t = 0: d[0] = row g, d[2] = row g + 8
        if (t == 0) {
            if (ia < c) z[size_t(j) * ldz + ia] = value_z(table[va].x, dh[0][0], dl[0][0]);
            if (ib < c) z[size_t(j) * ldz + ib] = value_z(table[vb].x, dh[0][2], dl[0][2]);
        }
    }
}

// ---- rank: the screened rows' top-k among their candidates by (z desc, id asc), argmax and max_logit.
constexpr int kRankThreads = 512;
__global__ void __launch_bounds__(kRankThreads) rank_kernel(int ncap, const int* n_live, int k, const int* k_row, Scr s,
                                                            HeadOut out, int* full_out) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const int j = blockIdx.x, c = threadIdx.x;
    if (j >= live(ncap, n_live)) return;
    const int full = s.need[j];
    if (full_out && c == 0) full_out[j] = full;
    if (full) return;
    __shared__ float zv[M];
    __shared__ int zi[M];
    const int cnt = min(s.cnt[j], M), K = krow(k_row, k, j);
    for (int i = c; i < cnt; i += kRankThreads) zv[i] = s.candz[size_t(j) * M + i], zi[i] = s.cand[size_t(j) * M + i];
    __syncthreads();
    for (int i = c; i < cnt; i += kRankThreads) {
        int rank = 0;
        for (int q = 0; q < cnt; ++q) rank += better(zv[q], zi[q], zv[i], zi[i]);
        if (rank < K) {
            const size_t o = size_t(j) * k + rank;
            out.top_id[o] = zi[i], out.top_logit[o] = zv[i], out.top_logprob[o] = __int_as_float(0x7fffffff);
        }
        if (rank == 0) out.argmax[j] = zi[i], out.max_logit[j] = zv[i], out.lse[j] = __int_as_float(0x7fffffff);
    }
    for (int r = min(cnt, K) + c; r < k; r += kRankThreads) {   // ranks past the row's K (cnt >= K always)
        const size_t o = size_t(j) * k + r;
        out.top_id[o] = -1, out.top_logit[o] = -INFINITY, out.top_logprob[o] = __int_as_float(0x7fffffff);
    }
}

// ---- conversion: one CTA (16 warps) per tile, warp = row; reads the tile's 64 KB, then writes the two planes.
__global__ void __launch_bounds__(512) convert_kernel(uint8_t* head, float2* table) {
    const int T = blockIdx.x, r = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint8_t* tile = head + size_t(T) * kHead2TileBytes;
    const uint16_t* row = reinterpret_cast<const uint16_t*>(tile) + r * H;   // BF16 row r of the tile
    float w[64];
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const uint4 u = *reinterpret_cast<const uint4*>(row + 256 * q + 8 * lane);
        const uint32_t ww[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int i = 0; i < 4; ++i)
            w[8 * q + 2 * i] = __uint_as_float(ww[i] << 16), w[8 * q + 2 * i + 1] = __uint_as_float(ww[i] & 0xFFFF0000u);
    }
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 64; ++i) amax = fmaxf(amax, fabsf(w[i]));
#pragma unroll
    for (int d = 16; d; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
    const float sc = amax > 0.f ? __fdiv_rn(amax, float(kHead2CodeMax)) : 1.f;
    uint32_t hw[16], lw[16];
    int ssq = 0;
#pragma unroll
    for (int i = 0; i < 64; i += 4) {
        uint32_t hb = 0, lb = 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            int cde = __float2int_rn(__fdiv_rn(w[i + e], sc));
            cde = max(-kHead2CodeMax, min(kHead2CodeMax, cde));
            const int h = (cde + 128) >> 8, l = cde - 256 * h;
            ssq += l * l;
            hb |= uint32_t(h + 128) << (8 * e), lb |= uint32_t(l + 128) << (8 * e);
        }
        hw[i >> 2] = hb, lw[i >> 2] = lb;
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) ssq += __shfl_xor_sync(0xffffffffu, ssq, d);
    __syncthreads();   // every row of the tile is in registers: the tile's bytes may be overwritten
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        *reinterpret_cast<uint2*>(tile + r * 2048 + 256 * q + 8 * lane) = make_uint2(hw[2 * q], hw[2 * q + 1]);
        *reinterpret_cast<uint2*>(tile + kLoOff + r * 2048 + 256 * q + 8 * lane) = make_uint2(lw[2 * q], lw[2 * q + 1]);
    }
    if (lane == 0) table[T * 16 + r] = make_float2(sc, __double2float_ru(__dsqrt_rn(double(ssq) + 1.0)));
}

template <class Kn, class... A>
cudaError_t go(Kn kernel, dim3 grid, int block, cudaStream_t st, bool pdl, A... args) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(block);
    cfg.stream = st;
    cfg.attrs = pdl ? attr : nullptr;
    cfg.numAttrs = pdl ? 1 : 0;
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}

cudaError_t launch_prep(XFmt xf, const void* h, int ldh, int ncap, const int* n_live, const int* full_rows, int full_all,
                        const Scr& s, cudaStream_t st, bool pdl) {
    if (xf == XFmt::f32)
        return go(prep_kernel<float>, dim3(ncap), 256, st, pdl, static_cast<const float*>(h), ldh, ncap, n_live, full_rows, full_all, s);
    return go(prep_kernel<uint16_t>, dim3(ncap), 256, st, pdl, static_cast<const uint16_t*>(h), ldh, ncap, n_live, full_rows,
              full_all, s);
}

template <bool STATS>
cudaError_t launch_pass1(const Head2& m, int ncap, const int* n_live, const Scr& s, float* out, int ldo, cudaStream_t st, bool pdl) {
    const uint8_t* p = static_cast<const uint8_t*>(m.planes);
    // Default (sweep in tests/kern/head, mode sweep): up to 8 rows one CTA of 4 warps per SM (fewer streams read the
    // high plane faster: 255-269 GB/s against 235-246 with one tile per warp); above, compute needs 2 CTAs per SM.
    const int ctas = g_head2_p1_ctas > 0 ? g_head2_p1_ctas : (ncap <= 8 ? 1 : 2);
    const int grid = 48 * ctas, th = 32 * g_head2_p1_warps;
    if (g_head2_p1_g == 16) {
        switch ((ncap + 7) / 8) {
        case 1: return go(pass1p_kernel<1, 16, STATS>, dim3(grid), th, st, pdl, p, m.table, ncap, n_live, s, out, ldo);
        case 2: return go(pass1p_kernel<2, 16, STATS>, dim3(grid), th, st, pdl, p, m.table, ncap, n_live, s, out, ldo);
        case 3: return go(pass1p_kernel<3, 16, STATS>, dim3(grid), th, st, pdl, p, m.table, ncap, n_live, s, out, ldo);
        default: return go(pass1p_kernel<4, 16, STATS>, dim3(grid), th, st, pdl, p, m.table, ncap, n_live, s, out, ldo);
        }
    }
    switch ((ncap + 7) / 8) {
    case 1: return go(pass1p_kernel<1, 8, STATS>, dim3(grid), th, st, pdl, p, m.table, ncap, n_live, s, out, ldo);
    case 2: return go(pass1p_kernel<2, 8, STATS>, dim3(grid), th, st, pdl, p, m.table, ncap, n_live, s, out, ldo);
    case 3: return go(pass1p_kernel<3, 8, STATS>, dim3(grid), th, st, pdl, p, m.table, ncap, n_live, s, out, ldo);
    default: return go(pass1p_kernel<4, 8, STATS>, dim3(grid), th, st, pdl, p, m.table, ncap, n_live, s, out, ldo);
    }
}

constexpr int kFullCtas = 48 * 8;   // persistent: 8 warps each, about 5 tiles per warp
cudaError_t launch_full(const Head2& m, int ncap, const int* n_live, const Scr& s, float* out, int ldo, const int* ex,
                        cudaStream_t st, bool pdl) {
    const uint8_t* p = static_cast<const uint8_t*>(m.planes);
    const int ap = m.approx;
    switch ((ncap + 7) / 8) {
    case 1: return go(full_kernel<1>, dim3(kFullCtas), 256, st, pdl, p, m.table, ncap, n_live, s, out, ldo, ap, ex);
    case 2: return go(full_kernel<2>, dim3(kFullCtas), 256, st, pdl, p, m.table, ncap, n_live, s, out, ldo, ap, ex);
    case 3: return go(full_kernel<3>, dim3(kFullCtas), 256, st, pdl, p, m.table, ncap, n_live, s, out, ldo, ap, ex);
    default: return go(full_kernel<4>, dim3(kFullCtas), 256, st, pdl, p, m.table, ncap, n_live, s, out, ldo, ap, ex);
    }
}

bool valid_approx(const Head2& m) {
    return m.approx == 0 || (m.approx >= 1 && m.approx <= kHead2ApproxMax && m.screen.fmt == WFmt::nvfp4 && m.screen.M == V &&
                             m.screen.K == H && m.screen.w && m.screen.s);
}

// The approximate head's screen and threshold (Head2::approx): y of every id into out (prod on the f16 rows of prep),
// the chunk maxima, tau = the approx-th largest y of each row (screened and full rows).
// screened: y is there already (head2_screen_rows).
cudaError_t launch_screen(const Head2& m, int ncap, const int* n_live, const Scr& s, float* out, int ldo, int k,
                          const int* k_row, const int* ex, cudaStream_t st, bool pdl, bool screened = false) {
    cudaError_t e;
    if (!screened && (e = prod(m.screen, XFmt::x16, s.x16, H, out, ldo, ncap, n_live, st, pdl)) != cudaSuccess) return e;
    if ((e = go(chunkmax_kernel, dim3(kChunks, ncap), kCmThreads, st, pdl, static_cast<const float*>(out), ldo, ncap, n_live, s)) !=
        cudaSuccess)
        return e;
    return go(tau_kernel, dim3(ncap), kTauThreads, st, pdl, static_cast<const float*>(out), ldo, m.table, ncap, n_live, k, k_row, s,
              m.approx, ex);
}

bool valid_out(const HeadOut& o, int k) {
    return o.logits && o.ldl >= V && o.ldl % 4 == 0 && o.argmax && o.max_logit && o.lse &&
           (k == 0 || (o.top_id && o.top_logit && o.top_logprob));
}

}  // namespace

int g_head2_p1_ctas = -1, g_head2_p1_warps = 4, g_head2_p1_g = 8;

size_t head2_table_bytes() { return size_t(V) * sizeof(float2); }
size_t head2_scratch_bytes() { return kOffSel + head_scratch_bytes(); }
const int* head2_debug_counts(const void* scratch) { return split(const_cast<void*>(scratch)).cnt; }
const float* head2_debug_tau(const void* scratch) { return split(const_cast<void*>(scratch)).tau; }

void head2_convert_row_host(const uint16_t* w, uint8_t* hi, uint8_t* lo, float2* sv) {
    auto f = [](uint16_t b) {
        const uint32_t u = uint32_t(b) << 16;
        float x;
        std::memcpy(&x, &u, 4);
        return x;
    };
    float amax = 0.f;
    for (int i = 0; i < H; ++i) amax = std::fmax(amax, std::fabs(f(w[i])));
    const float sc = amax > 0.f ? amax / float(kHead2CodeMax) : 1.f;
    long long ssq = 0;
    for (int i = 0; i < H; ++i) {
        int c = static_cast<int>(std::nearbyint(f(w[i]) / sc));
        c = std::max(-kHead2CodeMax, std::min(kHead2CodeMax, c));
        const int h = (c + 128) >> 8, l = c - 256 * h;
        ssq += l * l;
        hi[i] = static_cast<uint8_t>(h + 128), lo[i] = static_cast<uint8_t>(l + 128);
    }
    const double r = std::sqrt(double(ssq) + 1.0);
    float e = static_cast<float>(r);
    if (double(e) < r) e = std::nextafter(e, INFINITY);
    *sv = make_float2(sc, e);
}

cudaError_t head2_convert(void* lm_head, float2* table, cudaStream_t st) {
    if (!lm_head || !table) return cudaErrorInvalidValue;
    convert_kernel<<<kHead2Tiles, 512, 0, st>>>(static_cast<uint8_t*>(lm_head), table);
    return cudaGetLastError();
}

cudaError_t head2(const Head2& m, XFmt xf, const void* h, int ldh, int ncap, const int* n_live, int k, const int* k_row,
                  const int* full_rows, const HeadOut& out, int* full_out, void* scratch, cudaStream_t st, bool pdl,
                  bool screened) {
    if (!m.planes || !m.table || !h || ncap < 1 || ncap > R || k < 1 || k > kHeadMaxK || !valid_out(out, k) || !scratch ||
        ldh < H || ldh % 8 || !valid_approx(m) || (screened && !m.approx))
        return cudaErrorInvalidValue;
    const Scr s = split(scratch);
    const uint8_t* p = static_cast<const uint8_t*>(m.planes);
    cudaError_t e;
    const int* ex = m.exact_full ? full_rows : nullptr;   // full rows (logprobs) keep the exact head
    if ((e = launch_prep(xf, h, ldh, ncap, n_live, full_rows, 0, s, st, pdl)) != cudaSuccess) return e;
    if (m.approx) {
        if ((e = launch_screen(m, ncap, n_live, s, out.logits, out.ldl, k, k_row, ex, st, pdl, screened)) != cudaSuccess)
            return e;
    } else {
        if ((e = launch_pass1<true>(m, ncap, n_live, s, out.logits, out.ldl, st, pdl)) != cudaSuccess) return e;
        if ((e = go(tau_kernel, dim3(ncap), kTauThreads, st, pdl, static_cast<const float*>(out.logits), out.ldl, m.table, ncap,
                    n_live, k, k_row, s, 0, nullptr)) != cudaSuccess)
            return e;
    }
    if ((e = go(collect_kernel, dim3(ncap * kChunks), kStatThreads, st, pdl, static_cast<const float*>(out.logits), out.ldl,
                m.table, ncap, n_live, s, m.approx)) != cudaSuccess)
        return e;
    if ((e = go(rescore_kernel, dim3(ncap, kRsY), 32 * kRsWarps, st, pdl, p, m.table, ncap, n_live,
                static_cast<const uint16_t*>(s.x16), static_cast<const int*>(s.cand), M, static_cast<const int*>(s.cnt), 0, s.need,
                s.candz, M)) != cudaSuccess)
        return e;
    if ((e = go(rank_kernel, dim3(ncap), kRankThreads, st, pdl, ncap, n_live, k, k_row, s, out, full_out)) != cudaSuccess) return e;
    if ((e = launch_full(m, ncap, n_live, s, out.logits, out.ldl, ex, st, pdl)) != cudaSuccess) return e;
    return head_select_rows(ncap, n_live, s.need, k, out, s.sel, st, pdl);
}

// prep's f16 rows are cvt.rn of the f32 values, the rounding prod_round_rows(WFmt::nvfp4) does inside prod_rows; and
// prod_rows gives every row prod's bits. So y equals launch_screen's product row by row.
cudaError_t head2_screen_rows(const Head2& m, const float* h, int ldh, int ncap, const int* n_live, float* y, int ldy,
                              uint16_t* x16, cudaStream_t st, bool pdl) {
    if (!m.approx || !valid_approx(m) || !h || !y || !x16 || ncap < 1 || ldh < H || ldh % 8 || ldy < V || ldy % 4)
        return cudaErrorInvalidValue;
    return prod_rows(m.screen, XFmt::f32, h, ldh, y, ldy, ncap, n_live, st, pdl, x16);
}

cudaError_t head2_full(const Head2& m, XFmt xf, const void* h, int ldh, int ncap, const int* n_live, int k, const HeadOut& out,
                       void* scratch, cudaStream_t st, bool pdl, const int* full_rows) {
    if (!m.planes || !m.table || !h || ncap < 1 || ncap > R || k < 0 || k > kHeadMaxK || !valid_out(out, k) || !scratch ||
        ldh < H || ldh % 8 || !valid_approx(m))
        return cudaErrorInvalidValue;
    const Scr s = split(scratch);
    cudaError_t e;
    if ((e = launch_prep(xf, h, ldh, ncap, n_live, nullptr, 1, s, st, pdl)) != cudaSuccess) return e;
    const int* ex = m.exact_full ? full_rows : nullptr;
    if (m.approx && (e = launch_screen(m, ncap, n_live, s, out.logits, out.ldl, k, nullptr, ex, st, pdl)) != cudaSuccess) return e;
    if ((e = launch_full(m, ncap, n_live, s, out.logits, out.ldl, ex, st, pdl)) != cudaSuccess) return e;
    return head_select_rows(ncap, n_live, s.need, k, out, s.sel, st, pdl);
}

cudaError_t head2_scores(const Head2& m, XFmt xf, const void* h, int ldh, int ncap, const int* n_live, float* scores, int lds,
                         void* scratch, cudaStream_t st, bool pdl) {
    if (!m.planes || !m.table || !h || !scores || ncap < 1 || ncap > R || lds < V || !scratch || ldh < H || ldh % 8)
        return cudaErrorInvalidValue;
    const Scr s = split(scratch);
    cudaError_t e;
    if ((e = launch_prep(xf, h, ldh, ncap, n_live, nullptr, 0, s, st, pdl)) != cudaSuccess) return e;
    return launch_pass1<false>(m, ncap, n_live, s, scores, lds, st, pdl);
}

cudaError_t head2_rescore_ids(const Head2& m, XFmt xf, const void* h, int ldh, int ncap, const int* n_live, const int* ids,
                              int n_ids, float* z, void* scratch, cudaStream_t st, bool pdl, const int* row_n) {
    if (!m.planes || !m.table || !h || !ids || !z || ncap < 1 || ncap > R || n_ids < 1 || n_ids > M || !scratch || ldh < H ||
        ldh % 8)
        return cudaErrorInvalidValue;
    const Scr s = split(scratch);
    cudaError_t e;
    if ((e = launch_prep(xf, h, ldh, ncap, n_live, nullptr, 0, s, st, pdl)) != cudaSuccess) return e;
    return go(rescore_kernel, dim3(ncap, kRsY), 32 * kRsWarps, st, pdl, static_cast<const uint8_t*>(m.planes), m.table, ncap,
              n_live, static_cast<const uint16_t*>(s.x16), ids, n_ids, row_n, n_ids,
              static_cast<int*>(nullptr), z, n_ids);
}

}  // namespace fp4::kern
