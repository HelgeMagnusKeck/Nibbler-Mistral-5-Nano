// mma_rate.cu - how many tensor-core instructions this GPU executes per second (operands in registers, dense issue,
// several independent accumulators per warp), and what it costs to decode FP4 weights to f16 in registers through a
// byte -> f16x2 table in shared memory before f16 mma (kernel family K3: W4 x A16). The K3 step is first proven
// against a CPU sum; every rate kernel's accumulators must end at exactly 0 (operands alternate with their negation).
#include "lab/common/lab.h"
#include "lab/mma/mma.cuh"

#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace fp4::mma;

enum Kind : int { F16 = 0, BF16 = 1, NVF4 = 2, MXF8 = 3, F8F6F4 = 4, E4PLAIN = 5, E4F8 = 6, E4MX = 7, S8 = 8 };
static const char* kName[] = {"f16 m16n8k16",        "bf16 m16n8k16",        "mxf4nvf4 m16n8k64",
                              "mxf8f6f4 e2m1xe4m3 k32", "f8f6f4 e2m1xe4m3 k32", "e4m3 plain k32",
                              "f8f6f4 e4m3 k32",     "mxf8f6f4 e4m3 unit k32", "s8 k32"};
static const int kFlops[] = {2 * 16 * 8 * 16, 2 * 16 * 8 * 16, 2 * 16 * 8 * 64, 2 * 16 * 8 * 32,
                             2 * 16 * 8 * 32, 2 * 16 * 8 * 32, 2 * 16 * 8 * 32, 2 * 16 * 8 * 32,
                             2 * 16 * 8 * 32};
__constant__ uint32_t kNeg[] = {0x80008000u, 0x80008000u, 0x88888888u, 0x20202020u,
                                0x20202020u, 0x80808080u, 0x80808080u, 0x80808080u, 0u};   // sign bits of A (s8: negated)

// ------------------------------------------------------------------------------------------------ mma rate
// src per lane (stride 32 words): a[4], b[8][2], sfa (word 20), sfb (word 21).
template <int KIND, int CH>
__global__ void __launch_bounds__(1024) rate_kernel(const uint32_t* src, int iters, float* out, long long* cyc) {
    const int l = threadIdx.x & 31;
    const uint32_t* s = src + l * 32;
    uint32_t a[4], an[4], b[CH][2];
    for (int i = 0; i < 4; ++i) a[i] = s[i], an[i] = KIND == S8 ? __vsub4(0u, s[i]) : s[i] ^ kNeg[KIND];
    for (int c = 0; c < CH; ++c) b[c][0] = s[4 + 2 * c], b[c][1] = s[5 + 2 * c];
    const uint32_t sfa = s[20], sfb = s[21];
    float d[CH][4];
    for (int c = 0; c < CH; ++c) d[c][0] = d[c][1] = d[c][2] = d[c][3] = 0;
    __syncthreads();
    const long long t0 = clock64();
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int c = 0; c < CH; ++c) {
            if constexpr (KIND == F16) mma_f16(d[c], a, b[c]);
            else if constexpr (KIND == BF16) mma_bf16(d[c], a, b[c]);
            else if constexpr (KIND == NVF4) mma_nvf4<0, 0>(d[c], a, b[c], sfa, sfb);
            else if constexpr (KIND == MXF8) mma_mxf8_e2m1_e4m3<0, 0, 0, 0>(d[c], a, b[c], sfa, sfb);
            else if constexpr (KIND == E4PLAIN) mma_e4m3_plain(d[c], a, b[c]);
            else if constexpr (KIND == E4F8) mma_f8f6f4_e4m3(d[c], a, b[c]);
            else if constexpr (KIND == E4MX) mma_mxf8_e4m3<0, 0, 0, 0>(d[c], a, b[c], sfa, sfb);
            else if constexpr (KIND == S8) mma_s8(d[c], a, b[c]);
            else mma_f8f6f4_e2m1_e4m3(d[c], a, b[c]);
        }
#pragma unroll
        for (int c = 0; c < CH; ++c) {
            if constexpr (KIND == F16) mma_f16(d[c], an, b[c]);
            else if constexpr (KIND == BF16) mma_bf16(d[c], an, b[c]);
            else if constexpr (KIND == NVF4) mma_nvf4<0, 0>(d[c], an, b[c], sfa, sfb);
            else if constexpr (KIND == MXF8) mma_mxf8_e2m1_e4m3<0, 0, 0, 0>(d[c], an, b[c], sfa, sfb);
            else if constexpr (KIND == E4PLAIN) mma_e4m3_plain(d[c], an, b[c]);
            else if constexpr (KIND == E4F8) mma_f8f6f4_e4m3(d[c], an, b[c]);
            else if constexpr (KIND == E4MX) mma_mxf8_e4m3<0, 0, 0, 0>(d[c], an, b[c], sfa, sfb);
            else if constexpr (KIND == S8) mma_s8(d[c], an, b[c]);
            else mma_f8f6f4_e2m1_e4m3(d[c], an, b[c]);
        }
    }
    __syncthreads();
    const long long t1 = clock64();
    if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
    float m = 0;
    for (int c = 0; c < CH; ++c)
        for (int i = 0; i < 4; ++i) m = fmaxf(m, fabsf(d[c][i]) + (d[c][i] != d[c][i] ? 1.f : 0.f));
    out[blockIdx.x * blockDim.x + threadIdx.x] = m;
}

// ------------------------------------------------------------------------------------------------ K3: W4 x A16
// One step = 16 weight rows x 64 values x 8 tokens, the work of one mxf4nvf4. Lane (g, t) holds the weight words of
// the FP4 A fragment (w0 = row g bytes 4t..4t+3, w1 = row g+8, w2 = row g bytes 16+4t.., w3 = row g+8), the two scale
// words of rows g and g+8 for this step, and the activations x[g][8t..8t+7] (q) and x[g][32+8t..39+8t] (r) as f16.
// Decoding gives code pairs in index order, so f16 mma i takes byte 2(i&1) (K slots 2t, 2t+1) and 2(i&1)+1 (slots
// 8+2t, 9+2t) of word w0/w1 (i < 2) or w2/w3 (i >= 2); the activations are arranged to match.
enum K3Mode : int { TAB1K = 0, TAB32K = 1, CVT = 2 };

template <int MODE>
__device__ __forceinline__ uint32_t k3_dec(uint32_t w, int p, const uint32_t* tab, int lane) {
    if constexpr (MODE == CVT) return e2m1x2_to_f16x2(w >> (8 * p));
    else {
        const uint32_t byte = __byte_perm(w, 0, 0x4440 + p);
        if constexpr (MODE == TAB1K) return tab[byte];
        else return tab[byte * 32 + lane];
    }
}

// selS: the prmt selector that gathers bytes t/2 and 2 + t/2 of both scale words (constant per lane).
template <int MODE>
__device__ __forceinline__ void k3_step(float (&d)[4], const uint32_t (&w)[4], uint32_t sw0, uint32_t sw1, uint32_t selS,
                                        const uint4& q, const uint4& r, const uint32_t* tab, int lane) {
    const uint32_t s4 = __byte_perm(sw0, sw1, selS);
    const uint32_t c01 = e4m3x2_to_f16x2(s4), c23 = e4m3x2_to_f16x2(s4 >> 16);
    const uint32_t sc[4] = {__byte_perm(c01, 0, 0x1010), __byte_perm(c23, 0, 0x1010), __byte_perm(c01, 0, 0x3232),
                            __byte_perm(c23, 0, 0x3232)};
    uint32_t h[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int p = 0; p < 4; ++p) h[j][p] = hmul2(k3_dec<MODE>(w[j], p, tab, lane), sc[j]);
    const uint32_t xb[4][2] = {{q.x, q.y}, {q.z, q.w}, {r.x, r.y}, {r.z, r.w}};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int wr = i < 2 ? 0 : 2, p = 2 * (i & 1);
        const uint32_t a[4] = {h[wr][p], h[wr + 1][p], h[wr][p + 1], h[wr + 1][p + 1]};
        const uint32_t b[2] = {xb[i][0], xb[i][1]};
        mma_f16(d, a, b);
    }
}

template <int MODE>
__device__ void k3_load_table(uint32_t* tab, const uint32_t* gtab) {
    const int n = MODE == TAB32K ? 256 * 32 : 256;
    for (int i = threadIdx.x; i < n; i += blockDim.x) tab[i] = gtab[MODE == TAB32K ? i / 32 : i];
    __syncthreads();
}

// Scale word bytes: [row g: chunk t/2, chunk 2 + t/2, row g+8: chunk t/2, chunk 2 + t/2].
__device__ __forceinline__ uint32_t k3_sel(int t) {
    const uint32_t lo = (uint32_t)(t >> 1), hi = 2 + lo;
    return lo | (hi << 4) | ((4 + lo) << 8) | ((4 + hi) << 12);
}

// Correctness: Y[R][8] = dequant(W) * X^T with W in checkpoint storage (codes [R][K/2], E4M3 scales [R][K/16]) and X
// f16 [8][K]. One warp per 16 rows.
template <int MODE>
__global__ void k3_gemv(const uint8_t* W, const uint8_t* SW, const __half* X, const uint32_t* gtab, float* Y, int R, int K) {
    extern __shared__ uint32_t tab[];
    if constexpr (MODE != CVT) k3_load_table<MODE>(tab, gtab);
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, l = threadIdx.x & 31, g = l >> 2, t = l & 3;
    const int r0 = warp * 16;
    if (r0 >= R) return;
    const int KB = K / 2, KS = K / 16;
    float d[4] = {0, 0, 0, 0};
    for (int s = 0; s < K / 64; ++s) {
        const uint8_t* w = W + (size_t)(r0 + g) * KB + 32 * s + 4 * t;
        const uint32_t wd[4] = {*(const uint32_t*)w, *(const uint32_t*)(w + 8 * (size_t)KB), *(const uint32_t*)(w + 16),
                                *(const uint32_t*)(w + 8 * (size_t)KB + 16)};
        const uint32_t sw0 = *(const uint32_t*)(SW + (size_t)(r0 + g) * KS + 4 * s);
        const uint32_t sw1 = *(const uint32_t*)(SW + (size_t)(r0 + g + 8) * KS + 4 * s);
        const uint4 q = *(const uint4*)(X + (size_t)g * K + 64 * s + 8 * t);
        const uint4 r = *(const uint4*)(X + (size_t)g * K + 64 * s + 32 + 8 * t);
        k3_step<MODE>(d, wd, sw0, sw1, k3_sel(t), q, r, tab, l);
    }
    Y[(r0 + g) * 8 + 2 * t] = d[0];
    Y[(r0 + g) * 8 + 2 * t + 1] = d[1];
    Y[(r0 + g + 8) * 8 + 2 * t] = d[2];
    Y[(r0 + g + 8) * 8 + 2 * t + 1] = d[3];
}

// Rate: TL independent 16-row tiles per warp, everything in registers. Every iteration negates the codes (one xor
// per word) and rotates the scale words (one prmt each; all four bytes are equal, so the value stays) so that the
// compiler cannot hoist the decode out of the loop; the sums alternate +P, -P and must end at exactly 0.
template <int MODE, int TL>
__global__ void __launch_bounds__(1024) k3_rate(const uint32_t* src, const uint32_t* gtab, int iters, float* out,
                                                long long* cyc) {
    extern __shared__ uint32_t tab[];
    if constexpr (MODE != CVT) k3_load_table<MODE>(tab, gtab);
    const int l = threadIdx.x & 31, t = l & 3;
    const uint32_t* s = src + l * 32;
    uint32_t w[TL][4], sw0[TL], sw1[TL];
    for (int u = 0; u < TL; ++u) {
        for (int i = 0; i < 4; ++i) w[u][i] = s[(4 * u + i) & 7];
        sw0[u] = s[8 + (2 * u & 3)], sw1[u] = s[9 + (2 * u & 3)];
    }
    const uint4 q = make_uint4(s[12], s[13], s[14], s[15]), r = make_uint4(s[16], s[17], s[18], s[19]);
    const uint32_t sel = k3_sel(t);
    float d[TL][4];
    for (int u = 0; u < TL; ++u) d[u][0] = d[u][1] = d[u][2] = d[u][3] = 0;
    __syncthreads();
    const long long t0 = clock64();
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int u = 0; u < TL; ++u) {
            k3_step<MODE>(d[u], w[u], sw0[u], sw1[u], sel, q, r, tab, l);
#pragma unroll
            for (int i = 0; i < 4; ++i) w[u][i] ^= 0x88888888u;
            sw0[u] = __byte_perm(sw0[u], 0, 0x0321);
            sw1[u] = __byte_perm(sw1[u], 0, 0x0321);
        }
    }
    __syncthreads();
    const long long t1 = clock64();
    if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
    float m = 0;
    for (int u = 0; u < TL; ++u)
        for (int i = 0; i < 4; ++i) m = fmaxf(m, fabsf(d[u][i]) + (d[u][i] != d[u][i] ? 1.f : 0.f));
    out[blockIdx.x * blockDim.x + threadIdx.x] = m;
}

// ------------------------------------------------------------------------------------------------ host
static const double kE2M1[16] = {0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6};
static double e4m3v(uint32_t b) {
    if ((b & 0x7F) == 0x7F) return NAN;
    const int e = (b >> 3) & 15, m = b & 7;
    const double v = e ? std::ldexp(8 + m, e - 10) : std::ldexp(m, -9);
    return (b & 0x80) ? -v : v;
}
static uint16_t f16_bits(double v) {   // exact values only (all used here are)
    const __half h = __float2half((float)v);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}
static double f16_val(uint16_t u) {
    __half h;
    std::memcpy(&h, &u, 2);
    return (double)__half2float(h);
}

static std::mt19937_64 rng(7);
static uint32_t rnd(uint32_t n) { return (uint32_t)(rng() % n); }

static int g_fail = 0;
static int g_sms = 0;
static double g_need_per_sm = 0;   // FP4 steps (576 weight bytes each) per SM per second at the measured read ceiling
static double g_nvf4_best = 0;

struct RateResult {
    double per_sm, per_clk_sm, ghz;
};

// Picks the iteration count for about 30 ms per run, times 5 runs, checks the accumulators.
template <class Launch>
static RateResult measure(const char* name, int warps_per_sm, double work_per_warp_iter, Launch&& launch, float* dout,
                          long long* dcyc, int nblocks, int threads) {
    int iters = 256;
    {
        cudaEvent_t a, b;
        CK(cudaEventCreate(&a));
        CK(cudaEventCreate(&b));
        launch(iters);
        CK(cudaEventRecord(a));
        launch(iters);
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, a, b));
        CK(cudaEventDestroy(a));
        CK(cudaEventDestroy(b));
        iters = (int)std::max(256.0, std::min(1e8, iters * 30.0 / std::max(ms, 0.001f)));
        iters &= ~1;
    }
    const lab::Timing t = lab::time_gpu([&] { launch(iters); }, 5);
    CK(cudaGetLastError());
    std::vector<float> o((size_t)nblocks * threads);
    std::vector<long long> cyc(nblocks);
    CK(cudaMemcpy(o.data(), dout, sizeof(float) * o.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(cyc.data(), dcyc, sizeof(long long) * nblocks, cudaMemcpyDeviceToHost));
    float worst = 0;
    for (float v : o) worst = std::max(worst, v);
    if (worst != 0) {
        std::printf("FAIL  %s: accumulators did not return to 0 (max |acc| %g)\n", name, worst);
        g_fail = 1;
    }
    const double per_sm = warps_per_sm * work_per_warp_iter * iters;   // work per SM per run
    long long cmax = 0;
    for (long long c : cyc) cmax = std::max(cmax, c);
    lab::report(name, 0, t);
    return {per_sm / (t.best_ms * 1e-3), per_sm / (double)cmax, (double)cmax / (t.best_ms * 1e6)};
}

template <int KIND, int CH>
static void rate_one(const uint32_t* dsrc, float* dout, long long* dcyc, int wps) {
    const int threads = 32 * wps, blocks = g_sms;
    char name[96];
    std::snprintf(name, sizeof name, "%s w%d c%d", kName[KIND], wps, CH);
    const RateResult r = measure(
        name, wps, 2.0 * CH, [&](int iters) { rate_kernel<KIND, CH><<<blocks, threads>>>(dsrc, iters, dout, dcyc); }, dout,
        dcyc, blocks, threads);
    std::printf("RATE  %-24s warps/SM %2d chains %d | %9.4g mma/s/SM | %9.4g mma/s GPU | %6.1f TFLOPS | %6.3f mma/clk/SM | "
                "%.2f GHz | %6.1fx the FP4 stream's need\n",
                kName[KIND], wps, CH, r.per_sm, r.per_sm * g_sms, r.per_sm * g_sms * kFlops[KIND] / 1e12, r.per_clk_sm,
                r.ghz, r.per_sm * (kFlops[KIND] / (double)kFlops[NVF4]) / g_need_per_sm);
    if (KIND == NVF4) g_nvf4_best = std::max(g_nvf4_best, r.per_sm);
}

template <int MODE, int TL>
static void k3_rate_one(const uint32_t* dsrc, const uint32_t* dtab, float* dout, long long* dcyc, int wps) {
    const int threads = 32 * wps, blocks = g_sms;
    const size_t smem = MODE == TAB32K ? 256 * 32 * 4 : MODE == TAB1K ? 1024 : 0;
    static const char* mn[] = {"table 1 KB", "table 32 KB per-lane", "cvt.e2m1x2"};
    char name[96];
    std::snprintf(name, sizeof name, "K3 %s w%d tiles%d", mn[MODE], wps, TL);
    const RateResult r = measure(
        name, wps, TL, [&](int iters) { k3_rate<MODE, TL><<<blocks, threads, smem>>>(dsrc, dtab, iters, dout, dcyc); },
        dout, dcyc, blocks, threads);
    std::printf("K3    %-24s warps/SM %2d tiles %d | %9.4g steps/s/SM (4 f16 mma each) | %6.3f steps/clk/SM | %.2f GHz | "
                "%5.3fx mxf4nvf4 best | %5.2fx the FP4 stream's need\n",
                mn[MODE], wps, TL, r.per_sm, r.per_clk_sm, r.ghz, r.per_sm / g_nvf4_best, r.per_sm / g_need_per_sm);
}

template <int MODE>
static void k3_check(const uint32_t* dtab) {
    const int R = 64, K = 1024, KB = K / 2, KS = K / 16;
    std::vector<uint8_t> W(R * KB), SW(R * KS);
    std::vector<uint16_t> X(8 * K);
    for (auto& x : W) x = (uint8_t)rnd(256);
    for (auto& x : SW) x = (uint8_t)(1 + rnd(126));   // all valid UE4M3 bytes, subnormals included
    for (auto& x : X) x = (uint16_t)((rnd(2) << 15) | ((10 + rnd(10)) << 10) | rnd(1024));   // 2^-5 .. 2^5
    std::vector<double> ref(R * 8), sab(R * 8);
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < 8; ++c) {
            double s = 0, a = 0;
            for (int k = 0; k < K; ++k) {
                const double p = kE2M1[(W[r * KB + k / 2] >> (4 * (k & 1))) & 15] * e4m3v(SW[r * KS + k / 16]) *
                                 f16_val(X[c * K + k]);
                s += p, a += std::fabs(p);
            }
            ref[r * 8 + c] = s, sab[r * 8 + c] = a;
        }
    uint8_t *dW, *dSW;
    __half* dX;
    float* dY;
    CK(cudaMalloc(&dW, W.size()));
    CK(cudaMalloc(&dSW, SW.size()));
    CK(cudaMalloc(&dX, X.size() * 2));
    CK(cudaMalloc(&dY, R * 8 * 4));
    CK(cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dSW, SW.data(), SW.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dX, X.data(), X.size() * 2, cudaMemcpyHostToDevice));
    const size_t smem = MODE == TAB32K ? 256 * 32 * 4 : MODE == TAB1K ? 1024 : 0;
    k3_gemv<MODE><<<1, 128, smem>>>(dW, dSW, dX, dtab, dY, R, K);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<float> Y(R * 8);
    CK(cudaMemcpy(Y.data(), dY, R * 8 * 4, cudaMemcpyDeviceToHost));
    // Each of the 4 * K/64 chained f16 mma truncates its FP32 result (mma_probe), so the bound grows with the chain:
    // 2 x 2^-24 of the sum of |products| per mma. A layout error is off by ~0.1.
    const double tol = 2.0 * (4 * K / 64) / 16777216.0;
    int bad = 0;
    double mx = 0;
    for (int i = 0; i < R * 8; ++i) {
        const double e = std::fabs(Y[i] - ref[i]) / sab[i];
        mx = std::max(mx, e);
        if (!(e <= tol)) {
            if (bad < 4) std::printf("  K3 mode %d output %d: gpu %.9g cpu %.9g\n", MODE, i, Y[i], ref[i]);
            ++bad;
        }
    }
    std::printf("CHECK K3 mode %d (W4 x A16 GEMV 64 x 1024 x 8 against the CPU)  %s (%d off by > %.2g sum|p|; max %.3g)\n",
                MODE, bad ? "FAIL" : "ok", bad, tol, mx);
    if (bad) g_fail = 1;
    for (void* p : {(void*)dW, (void*)dSW, (void*)dX, (void*)dY}) CK(cudaFree(p));
}

int main(int argc, char** argv) {
    const bool quick = argc > 1 && std::strcmp(argv[1], "quick") == 0;
    const bool fp8 = argc > 1 && std::strcmp(argv[1], "fp8") == 0;   // only the 8-bit rate question (2026-12-09)
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    g_sms = prop.multiProcessorCount;
    std::printf("mma_rate: %s, %d SMs\n", prop.name, g_sms);
    CK(cudaFuncSetAttribute(k3_rate<TAB32K, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 32768));
    CK(cudaFuncSetAttribute(k3_rate<TAB32K, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 32768));

    // The read ceiling of this run, and what the FP4 weight stream needs from the tensor cores: one 16 x 64 step
    // (512 code bytes + 64 scale bytes) when the weights are operand A.
    {
        const size_t bytes = size_t(1) << 30;
        void* buf;
        unsigned* scratch;
        CK(cudaMalloc(&buf, bytes));
        CK(cudaMalloc(&scratch, 4));
        CK(cudaMemset(buf, 1, bytes));
        const lab::Timing t = lab::raw_read(buf, bytes, scratch);
        g_need_per_sm = bytes / (t.best_ms * 1e-3) / 576.0 / g_sms;
        std::printf("NEED  at %.1f GB/s the FP4 weights (576 B per 16 x 64 step) need %.4g steps/s/SM = %.4g/s GPU\n",
                    bytes / t.best_ms / 1e6, g_need_per_sm, g_need_per_sm * g_sms);
        CK(cudaFree(buf));
        CK(cudaFree(scratch));
    }

    // Operands: small exact values so that +P - P returns to exactly 0.
    std::vector<uint32_t> src[9];
    for (int kind = 0; kind < 9; ++kind) {
        src[kind].assign(32 * 32, 0);
        for (int l = 0; l < 32; ++l) {
            uint32_t* s = &src[kind][l * 32];
            for (int i = 0; i < 20; ++i) {
                uint32_t w = 0;
                if (kind == F16) w = f16_bits((int)rnd(17) - 8) | (uint32_t)f16_bits(((int)rnd(17) - 8) / 4.0) << 16;
                else if (kind == BF16) {
                    const float x = (float)((int)rnd(17) - 8), y = (float)(((int)rnd(17) - 8) / 4.0);
                    uint32_t ux, uy;
                    std::memcpy(&ux, &x, 4);
                    std::memcpy(&uy, &y, 4);
                    w = (ux >> 16) | (uy & 0xFFFF0000u);
                } else if (kind == NVF4) w = (uint32_t)rng();
                else if (kind >= E4PLAIN)
                    for (int j = 0; j < 4; ++j)   // A and B: E4M3 0x30..0x47 (0.5 .. 3.75), random sign
                        w |= ((0x30 + rnd(24)) | (rnd(2) << 7)) << (8 * j);
                else
                    for (int j = 0; j < 4; ++j)   // A: E2M1 in bits 5..2; B: E4M3 0x30..0x47 (0.5 .. 3.75), random sign
                        w |= (i < 4 ? rnd(16) << 2 : (0x30 + rnd(24)) | (rnd(2) << 7)) << (8 * j);
                s[i] = w;
            }
            s[20] = kind == NVF4 ? 0x38303840u : 0x7F7F7F7Fu;
            s[21] = kind == NVF4 ? 0x40383038u : 0x7F7F7F7Fu;
        }
    }
    uint32_t* dsrc[9];
    for (int k = 0; k < 9; ++k) {
        CK(cudaMalloc(&dsrc[k], 32 * 32 * 4));
        CK(cudaMemcpy(dsrc[k], src[k].data(), 32 * 32 * 4, cudaMemcpyHostToDevice));
    }
    float* dout;
    long long* dcyc;
    CK(cudaMalloc(&dout, sizeof(float) * 64 * 1024 * 4));
    CK(cudaMalloc(&dcyc, sizeof(long long) * 4096));

    if (fp8) {   // f16 against the three spellings of E4M3 x E4M3 (and E2M1 x E4M3), 4 / 8 / 16 warps, 4 chains
        const int w8[] = {4, 8, 16};
        for (int rep = 0; rep < 2; ++rep)
            for (int w : w8) {
                rate_one<F16, 4>(dsrc[F16], dout, dcyc, w);
                rate_one<E4PLAIN, 4>(dsrc[E4PLAIN], dout, dcyc, w);
                rate_one<E4F8, 4>(dsrc[E4F8], dout, dcyc, w);
                rate_one<E4MX, 4>(dsrc[E4MX], dout, dcyc, w);
                rate_one<S8, 4>(dsrc[S8], dout, dcyc, w);
                rate_one<MXF8, 4>(dsrc[MXF8], dout, dcyc, w);
                rate_one<NVF4, 4>(dsrc[NVF4], dout, dcyc, w);
            }
        std::printf("%s\n", g_fail ? "mma_rate: FAIL" : "mma_rate: all checks passed");
        return g_fail;
    }
    // mma rates: warps per SM 1..32 with 4 chains each, then other chain counts.
    const int wfull[] = {1, 2, 4, 8, 16, 32}, wquick[] = {4};
    const int* wl = quick ? wquick : wfull;
    const int nw = quick ? 1 : 6;
    for (int i = 0; i < nw; ++i) rate_one<NVF4, 4>(dsrc[NVF4], dout, dcyc, wl[i]);
    for (int i = 0; i < nw; ++i) rate_one<F16, 4>(dsrc[F16], dout, dcyc, wl[i]);
    for (int i = 0; i < nw; ++i) rate_one<BF16, 4>(dsrc[BF16], dout, dcyc, wl[i]);
    for (int i = 0; i < nw; ++i) rate_one<MXF8, 4>(dsrc[MXF8], dout, dcyc, wl[i]);
    for (int i = 0; i < nw; ++i) rate_one<F8F6F4, 4>(dsrc[F8F6F4], dout, dcyc, wl[i]);
    if (!quick) {
        rate_one<NVF4, 1>(dsrc[NVF4], dout, dcyc, 1);
        rate_one<NVF4, 8>(dsrc[NVF4], dout, dcyc, 1);
        rate_one<NVF4, 1>(dsrc[NVF4], dout, dcyc, 4);
        rate_one<NVF4, 2>(dsrc[NVF4], dout, dcyc, 4);
        rate_one<NVF4, 8>(dsrc[NVF4], dout, dcyc, 4);
        rate_one<F16, 1>(dsrc[F16], dout, dcyc, 1);
        rate_one<F16, 8>(dsrc[F16], dout, dcyc, 1);
        rate_one<F16, 8>(dsrc[F16], dout, dcyc, 4);
    }

    // K3: decode table (f16x2 of the two codes of a byte, low nibble in the low half) and the correctness checks.
    std::vector<uint32_t> tab(256);
    for (int b = 0; b < 256; ++b) tab[b] = f16_bits(kE2M1[b & 15]) | (uint32_t)f16_bits(kE2M1[b >> 4]) << 16;
    uint32_t* dtab;
    CK(cudaMalloc(&dtab, 1024));
    CK(cudaMemcpy(dtab, tab.data(), 1024, cudaMemcpyHostToDevice));
    k3_check<TAB1K>(dtab);
    k3_check<TAB32K>(dtab);
    k3_check<CVT>(dtab);

    // K3 operands: random codes, scale words with four equal bytes (1.0 or 0.5), small dyadic f16 activations.
    std::vector<uint32_t> ks(32 * 32, 0);
    for (int l = 0; l < 32; ++l) {
        uint32_t* s = &ks[l * 32];
        for (int i = 0; i < 8; ++i) s[i] = (uint32_t)rng();
        for (int i = 8; i < 12; ++i) s[i] = rnd(2) ? 0x38383838u : 0x30303030u;
        for (int i = 12; i < 20; ++i)
            s[i] = f16_bits(((int)rnd(17) - 8) / 4.0) | (uint32_t)f16_bits(((int)rnd(17) - 8) / 4.0) << 16;
    }
    uint32_t* dks;
    CK(cudaMalloc(&dks, 32 * 32 * 4));
    CK(cudaMemcpy(dks, ks.data(), 32 * 32 * 4, cudaMemcpyHostToDevice));
    const int kfull[] = {4, 8, 16, 32}, kquick[] = {8};
    const int* kw = quick ? kquick : kfull;
    const int nk = quick ? 1 : 4;
    for (int i = 0; i < nk; ++i) k3_rate_one<TAB1K, 2>(dks, dtab, dout, dcyc, kw[i]);
    for (int i = 0; i < nk; ++i) k3_rate_one<TAB32K, 2>(dks, dtab, dout, dcyc, kw[i]);
    for (int i = 0; i < nk; ++i) k3_rate_one<CVT, 2>(dks, dtab, dout, dcyc, kw[i]);
    if (!quick) {
        k3_rate_one<TAB1K, 1>(dks, dtab, dout, dcyc, 16);
        k3_rate_one<CVT, 1>(dks, dtab, dout, dcyc, 16);
    }

    std::printf("%s\n", g_fail ? "mma_rate: FAIL" : "mma_rate: all checks passed");
    return g_fail;
}
