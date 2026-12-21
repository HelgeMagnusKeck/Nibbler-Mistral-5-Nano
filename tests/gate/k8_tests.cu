// k8_tests.cu - K8 (src/kern/prod/k8.h) on real checkpoint matrices: the load-time quantization against a host
// recomputation (every code byte and scale), the 1..32-row product bit for bit against K0 (prod()) on the expanded
// weights times the row scale (design A1), every launch shape, f32 and bf16 rows, the many-row paths (32-row slices,
// int8 tiles in every shape) and n_live in a PDL graph bit for bit against the 32-row product, the error against a
// double sum of the original BF16 weights, and the read speed of a PDL graph of K8 products next to K0's.
//   k8_tests            all checks + speed
//   k8_tests check      checks only
//   k8_tests speed      speed only
//   k8_tests occ [rounds]   1..32 rows: launch shapes and CTAs per SM (Prod8Launch) against one CTA per SM, interleaved
//   k8_tests a8g [N ..]     W8A8 groups (prod8g_*): checks against the host, then speed (a8gcheck: checks only)
//   k8_tests tiles [N ..]   prompt-chunk speed (default N = 1,024 and 4,096): K8 int8 tiles in shapes 1-3 against
//                       stage 1 (K0 tiles on the BF16 weights, the stage-1 K-plan and default shape) and the old K8
//                       form (expansion to bf16 + K0 tiles of shape 1); median of 10 graph runs, TFLOPS = 2 M K N / t
#include "src/kern/prod/k8.h"
#include "src/kern/prod/prod.h"
#include "tests/kern/prod/kt.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

using namespace fp4::kern;

namespace {

int g_fail = 0;

struct Mat {
    std::string name;
    int M, K;
    std::vector<uint16_t> w;    // BF16 as shipped
    uint8_t* w8 = nullptr;      // device codes + scales
    float* scale = nullptr;
    std::vector<uint8_t> h8;    // host copy of the codes
    std::vector<float> hs;      // host scales
    uint16_t* e16 = nullptr;    // device: the expanded matrix (bf16 of q)
    K8Matrix k8() const { return K8Matrix{M, K, prod8_chains(M, K), w8, scale}; }
    ProdMatrix k0() const { return ProdMatrix{WFmt::bf16, M, K, prod8_chains(M, K), e16, nullptr, 1.f}; }
    ProdMatrix k0s() const { return ProdMatrix{WFmt::bf16, M, K, prod_chains(WFmt::bf16, M, K), e16, nullptr, 1.f}; }
};

// Several tensors stacked by rows (the engine's fused GDN in_proj [a; b; qkv; z]).
Mat load_stack(const kt::Ckpt& ck, const std::string& name, const std::vector<std::pair<std::string, int>>& parts, int K) {
    Mat m{name, 0, K};
    for (const auto& [t, rows] : parts) {
        std::vector<uint8_t> raw = ck.read(t);
        if (raw.size() != static_cast<size_t>(rows) * K * 2) {
            std::printf("FAIL %s has %zu bytes\n", t.c_str(), raw.size());
            std::exit(1);
        }
        m.w.resize(static_cast<size_t>(m.M + rows) * K);
        std::memcpy(m.w.data() + static_cast<size_t>(m.M) * K, raw.data(), raw.size());
        m.M += rows;
    }
    return m;
}

Mat load_mat(const kt::Ckpt& ck, const std::string& name, int M, int K) {
    Mat m{name, M, K};
    std::vector<uint8_t> raw = ck.read(name);
    if (raw.size() != static_cast<size_t>(M) * K * 2) {
        std::printf("FAIL %s has %zu bytes\n", name.c_str(), raw.size());
        std::exit(1);
    }
    m.w.resize(static_cast<size_t>(M) * K);
    std::memcpy(m.w.data(), raw.data(), raw.size());
    return m;
}

// Quantize on the GPU, compare with the host's own quantization, build the expanded matrix.
void quantize(Mat& m) {
    uint16_t* src = kt::dev_upload(m.w);
    CK(cudaMalloc(&m.w8, k8_bytes(m.M, m.K)));
    m.scale = reinterpret_cast<float*>(m.w8 + static_cast<size_t>(m.M) * m.K);
    CK(prod8_quantize(src, m.M, m.K, m.w8, m.scale, nullptr));
    CK(cudaDeviceSynchronize());
    CK(cudaFree(src));
    m.h8 = kt::dev_download(m.w8, static_cast<size_t>(m.M) * m.K);
    m.hs = kt::dev_download(m.scale, static_cast<size_t>(m.M));
    size_t bad_c = 0, bad_s = 0;
    std::vector<uint16_t> e(static_cast<size_t>(m.M) * m.K);
    for (int r = 0; r < m.M; ++r) {
        float amax = 0;
        for (int c = 0; c < m.K; ++c) amax = std::max(amax, std::fabs(kt::bf16_to_f(m.w[static_cast<size_t>(r) * m.K + c])));
        const float s = amax / 127.0f;
        if (std::memcmp(&s, &m.hs[r], 4) != 0) ++bad_s;
        for (int c = 0; c < m.K; ++c) {
            const float v = kt::bf16_to_f(m.w[static_cast<size_t>(r) * m.K + c]);
            int q = s > 0 ? static_cast<int>(std::nearbyint(v / s)) : 0;
            q = std::max(-127, std::min(127, q));
            if (m.h8[k8_offset(r, c, m.K)] != static_cast<uint8_t>(q + 128)) ++bad_c;
            e[static_cast<size_t>(r) * m.K + c] = kt::f_to_bf16(static_cast<float>(q));
        }
    }
    std::printf("CHECK %-48s quantization: %zu scales and %zu codes differ from the host: %s\n", m.name.c_str(), bad_s,
                bad_c, bad_s || bad_c ? "FAIL" : "ok");
    if (bad_s || bad_c) ++g_fail;
    m.e16 = kt::dev_upload(e);
}

bool same_bits(const float* a, const float* b, size_t n, size_t* bad) {
    *bad = 0;
    for (size_t i = 0; i < n; ++i)
        if (std::memcmp(a + i, b + i, 4) != 0) ++*bad;
    return *bad == 0;
}

void check(Mat& m) {
    const int M = m.M, K = m.K, N = 32;
    kt::Rng rng{0x1234567ull + static_cast<uint64_t>(M) * 31 + K};
    std::vector<float> x(static_cast<size_t>(N) * K);
    for (float& v : x) v = static_cast<float>(rng.gauss() * 1.5);
    std::vector<uint16_t> x16(x.size());
    for (size_t i = 0; i < x.size(); ++i) x16[i] = kt::f_to_bf16(x[i]);
    float* dx = kt::dev_upload(x);
    uint16_t* dx16 = kt::dev_upload(x16);
    float *y8, *yk;
    CK(cudaMalloc(&y8, static_cast<size_t>(N) * M * 4));
    CK(cudaMalloc(&yk, static_cast<size_t>(N) * M * 4));
    const K8Matrix k8 = m.k8();
    // K0 on the expanded weights, scaled on the host: the definition of K8's bits
    CK(prod(m.k0(), XFmt::f32, dx, K, yk, M, N, nullptr, nullptr, false));
    CK(cudaDeviceSynchronize());
    std::vector<float> ref = kt::dev_download(yk, static_cast<size_t>(N) * M);
    for (int i = 0; i < N; ++i)
        for (int r = 0; r < M; ++r) ref[static_cast<size_t>(i) * M + r] *= m.hs[r];
    // error of the K8 product against a double sum of the original BF16 weights (bf16-rounded x), rows 0..3
    double err = 0, mag = 0;
    for (int i = 0; i < 4; ++i)
        for (int r = 0; r < M; ++r) {
            double s = 0;
            for (int c = 0; c < K; ++c)
                s += static_cast<double>(kt::bf16_to_f(m.w[static_cast<size_t>(r) * K + c])) * kt::bf16_to_f(x16[static_cast<size_t>(i) * K + c]);
            const double d = ref[static_cast<size_t>(i) * M + r] - s;
            err += d * d, mag += s * s;
        }
    int bad_cases = 0;
    size_t bad = 0;
    int cases = 0;
    const int S = K / 64 / k8.chains;
    for (int n : {1, 2, 3, 5, 8, 11, 16, 32})
        for (int G : {2, 4, 8})
            for (int groups : {0, 1, 2})
                for (int xf = 0; xf < 2; ++xf) {
                    if (S % G || (groups && k8.chains * groups > 8)) continue;
                    CK(cudaMemset(y8, 0xFF, static_cast<size_t>(N) * M * 4));
                    CK(prod8(k8, xf ? XFmt::x16 : XFmt::f32, xf ? static_cast<const void*>(dx16) : dx, K, y8, M, n, nullptr,
                             nullptr, false, 0, Prod8Launch{groups, G}));
                    CK(cudaDeviceSynchronize());
                    const std::vector<float> y = kt::dev_download(y8, static_cast<size_t>(n) * M);
                    ++cases;
                    if (!same_bits(y.data(), ref.data(), y.size(), &bad)) {
                        if (++bad_cases <= 3)
                            std::printf("  %s: n %d G %d groups %d %s: %zu values differ\n", m.name.c_str(), n, G, groups,
                                        xf ? "bf16 rows" : "f32 rows", bad);
                    }
                }
    std::printf("CHECK %-48s 1..32 rows == K0 on the expanded weights x scale, %d shapes: %s (rel. error vs BF16 %.2e)\n",
                m.name.c_str(), cases, bad_cases ? "FAIL" : "ok", std::sqrt(err / mag));
    if (bad_cases) ++g_fail;

    // many rows: slices and tiles against 32-row slices of prod8
    const int NM = 1000;
    std::vector<uint16_t> xr(static_cast<size_t>(NM) * K);
    for (auto& v : xr) v = kt::f_to_bf16(static_cast<float>(rng.gauss()));
    uint16_t* dxr = kt::dev_upload(xr);
    float *yr, *yt;
    CK(cudaMalloc(&yr, static_cast<size_t>(NM) * M * 4));
    CK(cudaMalloc(&yt, static_cast<size_t>(NM) * M * 4));
    for (int r0 = 0; r0 < NM; r0 += 32)
        CK(prod8(k8, XFmt::x16, dxr, K, yr, M, std::min(32, NM - r0), nullptr, nullptr, false, r0));
    CK(cudaDeviceSynchronize());
    const std::vector<float> want = kt::dev_download(yr, static_cast<size_t>(NM) * M);
    uint16_t* w16;
    CK(cudaMalloc(&w16, prod8_rows_scratch(k8)));
    int* nl;
    CK(cudaMalloc(&nl, 4));
    bad_cases = 0, cases = 0;
    for (int n : {33, 64, 100, 256, 1000})
        for (int loop : {32, 1 << 30})
            for (int shape = 0; shape <= (loop == 32 ? 3 : 0); ++shape) {
                if (loop > 32 && n > 256) continue;
                CK(cudaMemset(yt, 0xFF, static_cast<size_t>(NM) * M * 4));
                CK(prod8_rows(k8, dxr, K, yt, M, n, nullptr, nullptr, false, nullptr, Prod8RowsLaunch{loop, shape}));
                CK(cudaDeviceSynchronize());
                const std::vector<float> y = kt::dev_download(yt, static_cast<size_t>(n) * M);
                ++cases;
                if (!same_bits(y.data(), want.data(), y.size(), &bad) && ++bad_cases <= 3)
                    std::printf("  %s: %d rows (%s, shape %d): %zu values differ\n", m.name.c_str(), n,
                                loop == 32 ? "tiles" : "slices", shape, bad);
            }
    // the old prompt form (expansion to bf16 + the K0 tiles with the K8 K-plan) still gives the same bits
    {
        CK(prod8_expand(k8, w16, nullptr, false));
        ProdMatrix e{WFmt::bf16, M, K, k8.chains, w16, nullptr, 1.f};
        CK(cudaMemset(yt, 0xFF, static_cast<size_t>(NM) * M * 4));
        CK(prod_rows_tiles(e, dxr, K, yt, M, NM, nullptr, nullptr, false, ProdTileLaunch{1}));
        CK(cudaDeviceSynchronize());
        std::vector<float> y = kt::dev_download(yt, static_cast<size_t>(NM) * M);
        for (int i = 0; i < NM; ++i)
            for (int r = 0; r < M; ++r) y[static_cast<size_t>(i) * M + r] *= m.hs[r];
        ++cases;
        if (!same_bits(y.data(), want.data(), y.size(), &bad) && ++bad_cases <= 3)
            std::printf("  %s: expansion + K0 tiles: %zu values differ\n", m.name.c_str(), bad);
    }
    // n_live in a PDL graph: 700 live of a 1024-row capacity, tiles and slices
    for (int loop : {32, 1 << 30}) {
        const int live = loop == 32 ? 700 : 90, cap = loop == 32 ? 1000 : 128;
        CK(cudaMemcpy(nl, &live, 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(yt, 0xFF, static_cast<size_t>(NM) * M * 4));
        kt::run_graph_once([&](cudaStream_t s) { CK(prod8_rows(k8, dxr, K, yt, M, cap, nl, s, true, nullptr, Prod8RowsLaunch{loop})); });
        const std::vector<float> y = kt::dev_download(yt, static_cast<size_t>(cap) * M);
        size_t extra = 0;
        for (size_t i = static_cast<size_t>(live) * M; i < y.size(); ++i) {
            uint32_t u;
            std::memcpy(&u, &y[i], 4);
            if (u != 0xFFFFFFFFu) ++extra;
        }
        ++cases;
        if ((!same_bits(y.data(), want.data(), static_cast<size_t>(live) * M, &bad) || extra) && ++bad_cases <= 3)
            std::printf("  %s: n_live %d of %d (%s): %zu values differ, %zu written beyond\n", m.name.c_str(), live, cap,
                        loop == 32 ? "tiles" : "slices", bad, extra);
    }
    std::printf("CHECK %-48s many rows (slices, tiles, n_live in a graph), %d cases == 32-row products: %s\n",
                m.name.c_str(), cases, bad_cases ? "FAIL" : "ok");
    if (bad_cases) ++g_fail;
    // behind a row gate (prod.h RowGate): a writer publishes the rows 8 at a time, the gated tiles wait for them; in
    // a PDL graph twice in a row (the words are zeroed by the product) and in stream order; all rows and 700 of 1000
    {
        uint16_t* dst;
        unsigned* words;
        CK(cudaMalloc(&dst, static_cast<size_t>(NM) * K * 2));
        CK(cudaMalloc(&words, 64 * 4));
        CK(cudaMemset(words, 0, 64 * 4));
        int gcases = 0, gbad = 0;
        for (int shape : {1, 3})
            for (int live : {NM, 700})
                for (int rep = 0; rep < 3; ++rep) {
                    const bool pdl = rep < 2;
                    CK(cudaMemcpy(nl, &live, 4, cudaMemcpyHostToDevice));
                    const RowGate gate{words, 32, words + 32};
                    ++gcases;
                    if (!kt::gate_case(dxr, dst, K, M, NM, live, yt, want.data(), words, pdl,
                                       [&](cudaStream_t s, bool p) {
                                           CK(prod8_rows(k8, dst, K, yt, M, NM, nl, s, p, nullptr,
                                                         Prod8RowsLaunch{64, shape}, &gate));
                                       },
                                       &bad) &&
                        ++gbad <= 3)
                        std::printf("  %s: gated, shape %d, %d live, %s: %zu values or words differ\n", m.name.c_str(),
                                    shape, live, pdl ? "PDL graph" : "stream order", bad);
                }
        std::printf("CHECK %-48s behind a row gate (writer + gated tiles, %d cases) == 32-row products: %s\n",
                    m.name.c_str(), gcases, gbad ? "FAIL" : "ok");
        if (gbad) ++g_fail;
        CK(cudaFree(dst));
        CK(cudaFree(words));
    }
    CK(cudaFree(dx));
    CK(cudaFree(dx16));
    CK(cudaFree(dxr));
    CK(cudaFree(y8));
    CK(cudaFree(yk));
    CK(cudaFree(yr));
    CK(cudaFree(yt));
    CK(cudaFree(w16));
    CK(cudaFree(nl));
}

// Speed: a PDL graph of P products, each on its own copy (>= 512 MB of distinct weights), GB/s of weight bytes.
void speed(Mat& m) {
    const size_t b8 = k8_bytes(m.M, m.K), b0 = static_cast<size_t>(m.M) * m.K * 2;
    const int P8 = static_cast<int>(std::max<size_t>(2, 512000000 / b8 + 1)), P0 = static_cast<int>(std::max<size_t>(2, 512000000 / b0 + 1));
    uint8_t *p8, *p0;
    CK(cudaMalloc(&p8, b8 * P8));
    CK(cudaMalloc(&p0, b0 * P0));
    for (int i = 0; i < P8; ++i) CK(cudaMemcpy(p8 + b8 * i, m.w8, b8, cudaMemcpyDeviceToDevice));
    for (int i = 0; i < P0; ++i) CK(cudaMemcpy(p0 + b0 * i, m.e16, b0, cudaMemcpyDeviceToDevice));
    float *x, *y;
    CK(cudaMalloc(&x, 32ull * m.K * 4));
    CK(cudaMemset(x, 0, 32ull * m.K * 4));
    CK(cudaMalloc(&y, 32ull * m.M * 4));
    const double raw = kt::raw_read_gbs(p8, b8 * P8);
    std::printf("SPEED %-40s raw read %.0f GB/s; GB/s (%% of raw) K8 | K0:", m.name.c_str(), raw);
    for (int N : {1, 2, 4, 8, 16, 32}) {
        K8Matrix k = m.k8();
        const kt::Timing t8 = kt::time_graph([&](cudaStream_t s) {
            for (int i = 0; i < P8; ++i) {
                k.w = p8 + b8 * i;
                k.scale = reinterpret_cast<const float*>(k.w + static_cast<size_t>(m.M) * m.K);
                CK(prod8(k, XFmt::f32, x, m.K, y, m.M, N, nullptr, s, true));
            }
        });
        ProdMatrix k0 = m.k0s();
        const kt::Timing t0 = kt::time_graph([&](cudaStream_t s) {
            for (int i = 0; i < P0; ++i) {
                k0.w = p0 + b0 * i;
                CK(prod(k0, XFmt::f32, x, m.K, y, m.M, N, nullptr, s, true));
            }
        });
        const double g8 = static_cast<double>(b8) * P8 / t8.best_ms / 1e6, g0 = static_cast<double>(b0) * P0 / t0.best_ms / 1e6;
        std::printf("  N=%d %.0f (%.0f%%) %.1f us | %.0f (%.0f%%) %.1f us", N, g8, 100 * g8 / raw, 1000 * t8.best_ms / P8, g0,
                    100 * g0 / raw, 1000 * t0.best_ms / P0);
    }
    std::printf("\n");
    CK(cudaFree(p8));
    CK(cudaFree(p0));
    CK(cudaFree(x));
    CK(cudaFree(y));
}

// Prompt-chunk speed at N rows: TFLOPS of the K8 int8 tiles (shapes 1-3), of stage 1 (K0 tiles on the BF16
// weights with the stage-1 K-plan and prod.cu's default shape) and of the old K8 form (expand + K0 tiles, shape 1).
void tiles(Mat& m, const std::vector<int>& ns) {
    const int nmax = *std::max_element(ns.begin(), ns.end());
    uint16_t* w0 = kt::dev_upload(m.w);
    uint16_t *x, *w16;
    float* y;
    std::vector<uint16_t> hx(static_cast<size_t>(nmax) * m.K);
    kt::Rng rng{77};
    for (auto& v : hx) v = kt::f_to_bf16(static_cast<float>(rng.gauss()));
    x = kt::dev_upload(hx);
    CK(cudaMalloc(&y, static_cast<size_t>(nmax) * m.M * 4));
    CK(cudaMalloc(&w16, prod8_rows_scratch(m.k8())));
    const ProdMatrix s1{WFmt::bf16, m.M, m.K, prod_chains(WFmt::bf16, m.M, m.K), w0, nullptr, 1.f};
    const ProdMatrix e{WFmt::bf16, m.M, m.K, m.k8().chains, w16, nullptr, 1.f};
    for (int N : ns) {
        const double fl = 2.0 * m.M * m.K * N;
        auto tf = [&](const std::function<void(cudaStream_t)>& f) {
            constexpr int P = 4;   // calls per graph
            const kt::Timing t = kt::time_graph([&](cudaStream_t s) {
                for (int i = 0; i < P; ++i) f(s);
            });
            return fl * P / (t.median_ms * 1e-3) / 1e12;
        };
        std::vector<std::function<void(cudaStream_t)>> v;
        v.push_back([&](cudaStream_t s) { CK(prod_rows_tiles(s1, x, m.K, y, m.M, N, nullptr, s, true, {})); });
        v.push_back([&](cudaStream_t s) {
            CK(prod8_expand(m.k8(), w16, s, true));
            CK(prod_rows_tiles(e, x, m.K, y, m.M, N, nullptr, s, true, ProdTileLaunch{1}));
        });
        v.push_back([&](cudaStream_t s) {   // K0 tiles of shape 3 on the expanded weights with the K8 K-plan
            CK(prod_rows_tiles(e, x, m.K, y, m.M, N, nullptr, s, true, ProdTileLaunch{3}));
        });
        for (int shape = 0; shape <= 3; ++shape)
            v.push_back([&, shape](cudaStream_t s) {
                CK(prod8_rows(m.k8(), x, m.K, y, m.M, N, nullptr, s, true, nullptr, Prod8RowsLaunch{64, shape}));
            });
        // rounds interleaved (the machine's speed drifts), median per form
        constexpr int R = 5;
        std::vector<std::vector<double>> r(v.size());
        for (int k = 0; k < R; ++k)
            for (size_t i = 0; i < v.size(); ++i) r[i].push_back(tf(v[i]));
        auto med = [&](size_t i) {
            std::sort(r[i].begin(), r[i].end());
            return r[i][R / 2];
        };
        std::printf("TILES %-44s N=%d TFLOPS (median of %d rounds): stage 1 %.1f | old K8 %.1f | K0 s3, K8 chains %.1f | "
                    "K8 tiles default %.1f, s1 %.1f s2 %.1f s3 %.1f\n",
                    m.name.c_str(), N, R, med(0), med(1), med(2), med(3), med(4), med(5), med(6));
    }
    CK(cudaFree(w0));
    CK(cudaFree(x));
    CK(cudaFree(y));
    CK(cudaFree(w16));
}

// W8A8 (prod8a8_*): the activation quantization against the host (every code and scale), every tile shape against a
// host int64 sum times the scales (bit for bit), then the prompt-chunk speed against the K8 tiles: TFLOPS of the
// tiles alone and with the quantization kernel in front (interleaved rounds, medians).
void a8(Mat& m, const std::vector<int>& ns, bool check_only) {
    const int nmax = std::max(*std::max_element(ns.begin(), ns.end()), 100);
    std::vector<uint16_t> hx(static_cast<size_t>(nmax) * m.K);
    kt::Rng rng{91};
    for (auto& v : hx) v = kt::f_to_bf16(static_cast<float>(rng.gauss() * (rng.uni() < 0.01 ? 8.0 : 1.0)));
    for (int c = 0; c < m.K; ++c) hx[static_cast<size_t>(5) * m.K + c] = 0;   // an all-zero row
    uint16_t* x = kt::dev_upload(hx);
    int8_t* q;
    float *xs, *y;
    CK(cudaMalloc(&q, static_cast<size_t>(nmax) * m.K));
    CK(cudaMalloc(&xs, static_cast<size_t>(nmax) * 4));
    CK(cudaMalloc(&y, static_cast<size_t>(nmax) * m.M * 4));
    const K8Matrix k = m.k8();
    {   // checks on 100 rows
        const int N = 100;
        CK(prod8a8_quantize(XFmt::x16, x, m.K, m.K, q, m.K, xs, N, nullptr, nullptr, false));
        CK(cudaDeviceSynchronize());
        std::vector<int8_t> hq(static_cast<size_t>(N) * m.K);
        CK(cudaMemcpy(hq.data(), q, hq.size(), cudaMemcpyDeviceToHost));
        const std::vector<float> hs = kt::dev_download(xs, N);
        size_t bad_q = 0;
        for (int n = 0; n < N; ++n) {
            float a = 0;
            for (int c = 0; c < m.K; ++c) a = std::max(a, std::fabs(kt::bf16_to_f(hx[static_cast<size_t>(n) * m.K + c])));
            const float sc = a / 127.0f;
            if (std::memcmp(&sc, &hs[n], 4)) ++bad_q;
            for (int c = 0; c < m.K; ++c) {
                const float v = kt::bf16_to_f(hx[static_cast<size_t>(n) * m.K + c]);
                int qq = sc > 0 ? static_cast<int>(std::nearbyint(v / sc)) : 0;
                qq = std::max(-127, std::min(127, qq));
                if (hq[static_cast<size_t>(n) * m.K + c] != qq) ++bad_q;
            }
        }
        // host reference: exact int sums
        std::vector<int8_t> wq(static_cast<size_t>(m.M) * m.K);
        for (int r = 0; r < m.M; ++r)
            for (int c = 0; c < m.K; ++c) wq[static_cast<size_t>(r) * m.K + c] = static_cast<int8_t>(static_cast<int>(m.h8[k8_offset(r, c, m.K)]) - 128);
        std::vector<float> ref(static_cast<size_t>(N) * m.M);
        for (int n = 0; n < N; ++n)
            for (int r = 0; r < m.M; ++r) {
                const int8_t* a = hq.data() + static_cast<size_t>(n) * m.K;
                const int8_t* b = wq.data() + static_cast<size_t>(r) * m.K;
                int acc = 0;
                for (int c = 0; c < m.K; ++c) acc += a[c] * b[c];
                ref[static_cast<size_t>(n) * m.M + r] = static_cast<float>(acc) * m.hs[r] * hs[n];
            }
        int bad_shapes = 0;
        for (int shape = 1; shape <= 7; ++shape) {
            CK(cudaMemset(y, 0xff, static_cast<size_t>(nmax) * m.M * 4));
            CK(prod8a8_rows(k, q, m.K, xs, y, m.M, N, nullptr, nullptr, false, Prod8RowsLaunch{64, shape}));
            CK(cudaDeviceSynchronize());
            const std::vector<float> hy = kt::dev_download(y, static_cast<size_t>(N) * m.M);
            size_t bad = 0;
            same_bits(hy.data(), ref.data(), hy.size(), &bad);
            if (bad) ++bad_shapes, std::printf("  shape %d: %zu values differ\n", shape, bad);
        }
        // the 1..32-row loop (decode) and 32-row slices: f32 rows quantized (rounded to bf16 first: the same codes),
        // several launch shapes, n_live: the same bits as the tiles
        {
            std::vector<float> xf(static_cast<size_t>(N) * m.K);
            for (size_t i = 0; i < xf.size(); ++i) xf[i] = kt::bf16_to_f(hx[i]);
            float* dxf = kt::dev_upload(xf);
            int8_t* q2;
            float* xs2;
            int* nl;
            CK(cudaMalloc(&q2, static_cast<size_t>(N) * m.K));
            CK(cudaMalloc(&xs2, static_cast<size_t>(N) * 4));
            CK(cudaMalloc(&nl, 4));
            const int live = 77;
            CK(cudaMemcpy(nl, &live, 4, cudaMemcpyHostToDevice));
            CK(prod8a8_quantize(XFmt::f32, dxf, m.K, m.K, q2, m.K, xs2, N, nullptr, nullptr, false));
            CK(cudaDeviceSynchronize());
            std::vector<int8_t> hq2(hq.size());
            CK(cudaMemcpy(hq2.data(), q2, hq2.size(), cudaMemcpyDeviceToHost));
            if (std::memcmp(hq2.data(), hq.data(), hq.size()) || kt::dev_download(xs2, N) != hs) ++bad_q;
            int cases = 0;
            auto cmp = [&](int rows, const char* what) {
                CK(cudaDeviceSynchronize());
                const std::vector<float> hy = kt::dev_download(y, static_cast<size_t>(N) * m.M);
                size_t bad = 0, extra = 0;
                for (size_t i = 0; i < hy.size(); ++i) {
                    if (i < static_cast<size_t>(rows) * m.M) bad += std::memcmp(&hy[i], &ref[i], 4) != 0;
                    else extra += !std::isnan(hy[i]);
                }
                ++cases;
                if (bad || extra) ++bad_shapes, std::printf("  %s, %d rows: %zu differ, %zu written beyond\n", what, rows, bad, extra);
            };
            for (int n : {1, 3, 8, 13, 16, 24, 32})
                for (Prod8Launch L : {Prod8Launch{}, Prod8Launch{1, 2, 2}, Prod8Launch{0, 4, 1}, Prod8Launch{0, 8, 2}}) {
                    if (L.G && (m.K / 64 / k.chains) % L.G) continue;
                    CK(cudaMemset(y, 0xff, static_cast<size_t>(nmax) * m.M * 4));
                    CK(prod8a8(k, q2, m.K, xs2, y, m.M, n, nullptr, nullptr, false, 0, L));
                    cmp(n, "prod8a8");
                }
            CK(cudaMemset(y, 0xff, static_cast<size_t>(nmax) * m.M * 4));
            CK(prod8a8_rows(k, q2, m.K, xs2, y, m.M, N, nullptr, nullptr, false, Prod8RowsLaunch{128, 0}));
            cmp(N, "slices");
            CK(cudaMemset(y, 0xff, static_cast<size_t>(nmax) * m.M * 4));
            CK(prod8a8_rows(k, q2, m.K, xs2, y, m.M, N, nl, nullptr, true, Prod8RowsLaunch{128, 0}));
            cmp(live, "slices, n_live");
            CK(cudaMemset(y, 0xff, static_cast<size_t>(nmax) * m.M * 4));
            CK(prod8a8_rows(k, q2, m.K, xs2, y, m.M, N, nl, nullptr, true, Prod8RowsLaunch{64, 3}));
            cmp(live, "tiles, n_live");
            // behind a row gate: writer -> gated quantization -> gated tiles (the engine's out_proj behind the scan),
            // PDL graph twice and stream order, all rows and 77 of 100; every gate word zero again
            {
                uint16_t* dst;
                unsigned* words;
                CK(cudaMalloc(&dst, static_cast<size_t>(N) * m.K * 2));
                CK(cudaMalloc(&words, 64 * 4));
                CK(cudaMemset(words, 0, 64 * 4));
                const RowGate gin{words, 32, words + 32}, gout{words + 40, 16, words + 56};
                for (int shape : {1, 3})
                    for (int lv : {N, live})
                        for (int rep = 0; rep < 3; ++rep) {
                            const bool pdl = rep < 2;
                            CK(cudaMemcpy(nl, &lv, 4, cudaMemcpyHostToDevice));
                            size_t bad = 0;
                            const bool ok = kt::gate_case(x, dst, m.K, m.M, N, lv, y, ref.data(), words, pdl,
                                                          [&](cudaStream_t s, bool p) {
                                                              CK(prod8a8_quantize_gated(dst, m.K, m.K, q2, m.K, xs2, N, nl,
                                                                                        gin, gout, s, p));
                                                              CK(prod8a8_rows(k, q2, m.K, xs2, y, m.M, N, nl, s, p,
                                                                              Prod8RowsLaunch{64, shape}, &gout));
                                                          },
                                                          &bad);
                            std::vector<unsigned> wv(64);
                            CK(cudaMemcpy(wv.data(), words, 64 * 4, cudaMemcpyDeviceToHost));
                            for (unsigned w : wv) bad += w != 0;
                            ++cases;
                            if (!ok || bad) {
                                ++bad_shapes;
                                std::printf("  gated: shape %d, %d live, %s: %zu values or words differ\n", shape, lv,
                                            pdl ? "PDL graph" : "stream order", bad);
                                CK(cudaMemset(words, 0, 64 * 4));
                            }
                        }
                CK(cudaFree(dst));
                CK(cudaFree(words));
            }
            std::printf("CHECK %-48s W8A8 1..32-row loop, slices, n_live: %d cases == tiles\n", m.name.c_str(), cases);
            CK(cudaFree(dxf));
            CK(cudaFree(q2));
            CK(cudaFree(xs2));
            CK(cudaFree(nl));
        }
        // error of W8A8 against the BF16 product (relative to the row's rms of the exact result)
        double e2 = 0, r2 = 0;
        for (int n = 0; n < 8; ++n)
            for (int r = 0; r < m.M; ++r) {
                double d = 0;
                for (int c = 0; c < m.K; ++c)
                    d += static_cast<double>(kt::bf16_to_f(m.w[static_cast<size_t>(r) * m.K + c])) * kt::bf16_to_f(hx[static_cast<size_t>(n) * m.K + c]);
                const double e = ref[static_cast<size_t>(n) * m.M + r] - d;
                e2 += e * e, r2 += d * d;
            }
        std::printf("CHECK %-48s W8A8: quantization %zu differ, 7 tile shapes x 100 rows == host int sums: %s; "
                    "rel. rms error vs BF16 %.2f %%\n", m.name.c_str(), bad_q, bad_q || bad_shapes ? "FAIL" : "ok",
                    100 * std::sqrt(e2 / r2));
        if (bad_q || bad_shapes) ++g_fail;
    }
    if (check_only) {
        CK(cudaFree(x));
    CK(cudaFree(q));
    CK(cudaFree(xs));
    CK(cudaFree(y));
        return;
    }
    for (int N : ns) {
        const double fl = 2.0 * m.M * m.K * N;
        auto tf = [&](const std::function<void(cudaStream_t)>& f) {
            constexpr int P = 4;
            const kt::Timing t = kt::time_graph([&](cudaStream_t s) {
                for (int i = 0; i < P; ++i) f(s);
            });
            return fl * P / (t.median_ms * 1e-3) / 1e12;
        };
        std::vector<std::pair<std::string, std::function<void(cudaStream_t)>>> v;
        v.push_back({"K8 tiles", [&](cudaStream_t s) { CK(prod8_rows(k, x, m.K, y, m.M, N, nullptr, s, true, nullptr, {})); }});
        v.push_back({"quant+A8", [&](cudaStream_t s) {
                         CK(prod8a8_quantize(XFmt::x16, x, m.K, m.K, q, m.K, xs, N, nullptr, s, true));
                         CK(prod8a8_rows(k, q, m.K, xs, y, m.M, N, nullptr, s, true));
                     }});
        v.push_back({"quant", [&](cudaStream_t s) { CK(prod8a8_quantize(XFmt::x16, x, m.K, m.K, q, m.K, xs, N, nullptr, s, true)); }});
        for (int shape = 1; shape <= 7; ++shape)
            v.push_back({"A8 s" + std::to_string(shape),
                         [&, shape](cudaStream_t s) { CK(prod8a8_rows(k, q, m.K, xs, y, m.M, N, nullptr, s, true, Prod8RowsLaunch{64, shape})); }});
        constexpr int R = 5;
        std::vector<std::vector<double>> r(v.size());
        for (int it = 0; it < R; ++it)
            for (size_t i = 0; i < v.size(); ++i) r[i].push_back(tf(v[i].second));
        std::printf("A8 %-44s N=%d TFLOPS-equiv (median of %d):", m.name.c_str(), N, R);
        for (size_t i = 0; i < v.size(); ++i) {
            std::sort(r[i].begin(), r[i].end());
            const double t = r[i][R / 2];
            if (v[i].first == "quant") std::printf(" | quant %.1f us", fl / t / 1e6);
            else std::printf(" | %s %.1f", v[i].first.c_str(), t);
        }
        std::printf("\n");
        std::fflush(stdout);
    }
    CK(cudaFree(x));
    CK(cudaFree(q));
    CK(cudaFree(xs));
    CK(cudaFree(y));
}

// W8A8 groups (prod8g_*): the quantization against the host (every code in group order and every group scale), every
// tile shape, the 1..32-row loop (launch shapes, f32 rows), slices, n_live and the gated path against a host
// recomputation of the defined arithmetic (per chain: groups ascending, acc += float(s_G) p_G; the pairwise tree; the
// row scale), bit for bit; then the speed against the row form (D1) and the K8 tiles.
float pow2_at_least_h(float v) {
    int ex;
    const float f = std::frexp(v, &ex);
    return std::ldexp(1.f, f == 0.5f ? ex - 1 : ex);
}
void a8g(Mat& m, const std::vector<int>& ns, bool check_only) {
    const int nmax = std::max(*std::max_element(ns.begin(), ns.end()), 100), kg = m.K / 32;
    std::vector<uint16_t> hx(static_cast<size_t>(nmax) * m.K);
    kt::Rng rng{91};
    for (auto& v : hx) v = kt::f_to_bf16(static_cast<float>(rng.gauss() * (rng.uni() < 0.01 ? 8.0 : 1.0)));
    for (int c = 0; c < m.K; ++c) hx[static_cast<size_t>(5) * m.K + c] = 0;   // an all-zero row
    for (int c = 32; c < 64; ++c) hx[static_cast<size_t>(6) * m.K + c] = 0;   // an all-zero group
    for (int c = 64; c < 96; ++c) hx[static_cast<size_t>(7) * m.K + c] = kt::f_to_bf16(1e-30f * (c - 80));   // tiny
    for (int c = 96; c < 128; ++c) hx[static_cast<size_t>(8) * m.K + c] = kt::f_to_bf16(1e-37f * (c - 110));   // subnormal p
    uint16_t* x = kt::dev_upload(hx);
    int8_t *q, *q1;
    float *xs, *xs1, *y;
    CK(cudaMalloc(&q, static_cast<size_t>(nmax) * m.K));
    CK(cudaMalloc(&q1, static_cast<size_t>(nmax) * m.K));
    CK(cudaMalloc(&xs, static_cast<size_t>(nmax) * kg * 4));
    CK(cudaMalloc(&xs1, static_cast<size_t>(nmax) * 4));
    CK(cudaMalloc(&y, static_cast<size_t>(nmax) * m.M * 4));
    const K8Matrix k = m.k8();
    {
        const int N = 100;
        CK(prod8g_quantize(XFmt::x16, x, m.K, m.K, q, m.K, xs, N, nullptr, nullptr, false));
        CK(cudaDeviceSynchronize());
        std::vector<int8_t> hq(static_cast<size_t>(N) * m.K);
        CK(cudaMemcpy(hq.data(), q, hq.size(), cudaMemcpyDeviceToHost));
        const std::vector<float> hs = kt::dev_download(xs, static_cast<size_t>(N) * kg);
        std::vector<int8_t> aq(static_cast<size_t>(N) * m.K);   // host codes, natural k order
        std::vector<float> ap(static_cast<size_t>(N) * kg);
        size_t bad_q = 0;
        for (int n = 0; n < N; ++n)
            for (int G = 0; G < kg; ++G) {
                const uint16_t* v = hx.data() + static_cast<size_t>(n) * m.K + 32 * G;
                float a = 0;
                for (int i = 0; i < 32; ++i) a = std::max(a, std::fabs(kt::bf16_to_f(v[i])));
                const float p = a > 0 ? pow2_at_least_h(a / 127.0f) : 0.f;
                ap[static_cast<size_t>(n) * kg + G] = p;
                if (std::memcmp(&p, &hs[static_cast<size_t>(n) * kg + G], 4)) ++bad_q;
                for (int i = 0; i < 32; ++i) {
                    int qq = p > 0 ? static_cast<int>(std::nearbyint(kt::bf16_to_f(v[i]) / p)) : 0;
                    qq = std::max(-127, std::min(127, qq));
                    const int kk = 32 * G + i, w = kk & 63;
                    aq[static_cast<size_t>(n) * m.K + kk] = static_cast<int8_t>(qq);
                    const size_t pos = (kk & ~63) + 16 * ((w >> 3) & 3) + 8 * (w >> 5) + (w & 7);
                    if (hq[static_cast<size_t>(n) * m.K + pos] != qq) ++bad_q;
                }
            }
        std::vector<int8_t> wq(static_cast<size_t>(m.M) * m.K);
        for (int r = 0; r < m.M; ++r)
            for (int c = 0; c < m.K; ++c) wq[static_cast<size_t>(r) * m.K + c] = static_cast<int8_t>(static_cast<int>(m.h8[k8_offset(r, c, m.K)]) - 128);
        const int C = k.chains, S = m.K / 64 / C;
        std::vector<float> ref(static_cast<size_t>(N) * m.M);
        for (int n = 0; n < N; ++n)
            for (int r = 0; r < m.M; ++r) {
                const int8_t* a = aq.data() + static_cast<size_t>(n) * m.K;
                const int8_t* b = wq.data() + static_cast<size_t>(r) * m.K;
                float part[8];
                for (int c = 0; c < C; ++c) {
                    float acc = 0.f;
                    for (int G = 2 * c * S; G < 2 * (c + 1) * S; ++G) {
                        int s = 0;
                        for (int i = 32 * G; i < 32 * G + 32; ++i) s += a[i] * b[i];
                        const volatile float prod = static_cast<float>(s) * ap[static_cast<size_t>(n) * kg + G];   // exact
                        acc = acc + prod;
                    }
                    part[c] = acc;
                }
                for (int st = 1; st < C; st *= 2)
                    for (int i = 0; i + st < C; i += 2 * st) part[i] = part[i] + part[i + st];
                ref[static_cast<size_t>(n) * m.M + r] = part[0] * m.hs[r];
            }
        int bad_shapes = 0;
        for (int shape = 1; shape <= 6; ++shape) {
            CK(cudaMemset(y, 0xff, static_cast<size_t>(nmax) * m.M * 4));
            CK(prod8g_rows(k, q, m.K, xs, y, m.M, N, nullptr, nullptr, false, Prod8RowsLaunch{64, shape}));
            CK(cudaDeviceSynchronize());
            const std::vector<float> hy = kt::dev_download(y, static_cast<size_t>(N) * m.M);
            size_t bad = 0;
            same_bits(hy.data(), ref.data(), hy.size(), &bad);
            if (bad) ++bad_shapes, std::printf("  shape %d: %zu values differ\n", shape, bad);
        }
        int cases = 0;
        {
            std::vector<float> xf(static_cast<size_t>(N) * m.K);
            for (size_t i = 0; i < xf.size(); ++i) xf[i] = kt::bf16_to_f(hx[i]);
            float* dxf = kt::dev_upload(xf);
            int8_t* q2;
            float* xs2;
            int* nl;
            CK(cudaMalloc(&q2, static_cast<size_t>(N) * m.K));
            CK(cudaMalloc(&xs2, static_cast<size_t>(N) * kg * 4));
            CK(cudaMalloc(&nl, 4));
            const int live = 77;
            CK(cudaMemcpy(nl, &live, 4, cudaMemcpyHostToDevice));
            CK(prod8g_quantize(XFmt::f32, dxf, m.K, m.K, q2, m.K, xs2, N, nullptr, nullptr, false));
            CK(cudaDeviceSynchronize());
            std::vector<int8_t> hq2(hq.size());
            CK(cudaMemcpy(hq2.data(), q2, hq2.size(), cudaMemcpyDeviceToHost));
            if (std::memcmp(hq2.data(), hq.data(), hq.size()) || kt::dev_download(xs2, static_cast<size_t>(N) * kg) != hs) ++bad_q;
            // decode windows (<= 64 rows) take a warp per 256-value step (k8.cu quant_g32s_kernel): the same codes and
            // scales as the row form above, bf16 and f32 rows, with and without n_live (rows past it stay untouched)
            for (int n : {1, 5, 8, 17, 32, 64})
                for (int f32 = 0; f32 < 2; ++f32)
                    for (int lv : {n, (n + 1) / 2}) {
                        CK(cudaMemset(q2, 0x55, static_cast<size_t>(N) * m.K));
                        CK(cudaMemset(xs2, 0x55, static_cast<size_t>(N) * kg * 4));
                        CK(cudaMemcpy(nl, &lv, 4, cudaMemcpyHostToDevice));
                        CK(prod8g_quantize(f32 ? XFmt::f32 : XFmt::x16, f32 ? static_cast<const void*>(dxf) : x, m.K, m.K,
                                           q2, m.K, xs2, n, lv < n ? nl : nullptr, nullptr, false));
                        CK(cudaDeviceSynchronize());
                        CK(cudaMemcpy(hq2.data(), q2, static_cast<size_t>(n) * m.K, cudaMemcpyDeviceToHost));
                        const std::vector<float> hs2 = kt::dev_download(xs2, static_cast<size_t>(n) * kg);
                        const size_t live_q = static_cast<size_t>(lv) * m.K, live_s = static_cast<size_t>(lv) * kg;
                        bool bad = std::memcmp(hq2.data(), hq.data(), live_q) || std::memcmp(hs2.data(), hs.data(), live_s * 4);
                        for (size_t i = live_q; i < static_cast<size_t>(n) * m.K; ++i) bad |= hq2[i] != 0x55;
                        if (bad) ++bad_q, std::printf("  split quantize: %d rows (%d live), %s: differs\n", n, lv, f32 ? "f32" : "bf16");
                    }
            // the comparisons below read q2 / xs2 of all N rows again, and live rows from nl
            CK(prod8g_quantize(XFmt::f32, dxf, m.K, m.K, q2, m.K, xs2, N, nullptr, nullptr, false));
            CK(cudaMemcpy(nl, &live, 4, cudaMemcpyHostToDevice));
            auto cmp = [&](int rows, const char* what) {
                CK(cudaDeviceSynchronize());
                const std::vector<float> hy = kt::dev_download(y, static_cast<size_t>(N) * m.M);
                size_t bad = 0, extra = 0;
                for (size_t i = 0; i < hy.size(); ++i) {
                    if (i < static_cast<size_t>(rows) * m.M) bad += std::memcmp(&hy[i], &ref[i], 4) != 0;
                    else extra += !std::isnan(hy[i]);
                }
                ++cases;
                if (bad || extra) ++bad_shapes, std::printf("  %s, %d rows: %zu differ, %zu written beyond\n", what, rows, bad, extra);
            };
            for (int n : {1, 3, 8, 13, 16, 24, 32})
                for (Prod8Launch L : {Prod8Launch{}, Prod8Launch{1, 2, 2}, Prod8Launch{0, 4, 1}, Prod8Launch{0, 8, 2}}) {
                    if (L.G && (m.K / 64 / k.chains) % L.G) continue;
                    CK(cudaMemset(y, 0xff, static_cast<size_t>(nmax) * m.M * 4));
                    CK(prod8g(k, q2, m.K, xs2, y, m.M, n, nullptr, nullptr, false, 0, L));
                    cmp(n, "prod8g");
                }
            CK(cudaMemset(y, 0xff, static_cast<size_t>(nmax) * m.M * 4));
            CK(prod8g_rows(k, q2, m.K, xs2, y, m.M, N, nullptr, nullptr, false, Prod8RowsLaunch{128, 0}));
            cmp(N, "slices");
            CK(cudaMemset(y, 0xff, static_cast<size_t>(nmax) * m.M * 4));
            CK(prod8g_rows(k, q2, m.K, xs2, y, m.M, N, nl, nullptr, true, Prod8RowsLaunch{128, 0}));
            cmp(live, "slices, n_live");
            for (int shape : {1, 3, 4, 6}) {
                CK(cudaMemset(y, 0xff, static_cast<size_t>(nmax) * m.M * 4));
                CK(prod8g_rows(k, q2, m.K, xs2, y, m.M, N, nl, nullptr, true, Prod8RowsLaunch{64, shape}));
                cmp(live, "tiles, n_live");
            }
            {
                uint16_t* dst;
                unsigned* words;
                CK(cudaMalloc(&dst, static_cast<size_t>(N) * m.K * 2));
                CK(cudaMalloc(&words, 64 * 4));
                CK(cudaMemset(words, 0, 64 * 4));
                const RowGate gin{words, 32, words + 32}, gout{words + 40, 16, words + 56};
                for (int shape : {1, 3, 6})
                    for (int lv : {N, live})
                        for (int rep = 0; rep < 3; ++rep) {
                            const bool pdl = rep < 2;
                            CK(cudaMemcpy(nl, &lv, 4, cudaMemcpyHostToDevice));
                            size_t bad = 0;
                            const bool ok = kt::gate_case(x, dst, m.K, m.M, N, lv, y, ref.data(), words, pdl,
                                                          [&](cudaStream_t s, bool p) {
                                                              CK(prod8g_quantize_gated(dst, m.K, m.K, q2, m.K, xs2, N, nl,
                                                                                       gin, gout, s, p));
                                                              CK(prod8g_rows(k, q2, m.K, xs2, y, m.M, N, nl, s, p,
                                                                             Prod8RowsLaunch{64, shape}, &gout));
                                                          },
                                                          &bad);
                            std::vector<unsigned> wv(64);
                            CK(cudaMemcpy(wv.data(), words, 64 * 4, cudaMemcpyDeviceToHost));
                            for (unsigned w : wv) bad += w != 0;
                            ++cases;
                            if (!ok || bad) {
                                ++bad_shapes;
                                std::printf("  gated: shape %d, %d live, %s: %zu values or words differ\n", shape, lv,
                                            pdl ? "PDL graph" : "stream order", bad);
                                CK(cudaMemset(words, 0, 64 * 4));
                            }
                        }
                CK(cudaFree(dst));
                CK(cudaFree(words));
            }
            CK(cudaFree(dxf));
            CK(cudaFree(q2));
            CK(cudaFree(xs2));
            CK(cudaFree(nl));
        }
        double e2 = 0, r2 = 0;
        for (int n = 8; n < 16; ++n)
            for (int r = 0; r < m.M; ++r) {
                double d = 0;
                for (int c = 0; c < m.K; ++c)
                    d += static_cast<double>(kt::bf16_to_f(m.w[static_cast<size_t>(r) * m.K + c])) * kt::bf16_to_f(hx[static_cast<size_t>(n) * m.K + c]);
                const double e = ref[static_cast<size_t>(n) * m.M + r] - d;
                e2 += e * e, r2 += d * d;
            }
        std::printf("CHECK %-48s W8A8 groups: quantization %zu differ, 6 tile shapes + %d loop/slice/gated cases == "
                    "host: %s; rel. rms error vs BF16 %.2f %%\n", m.name.c_str(), bad_q, cases,
                    bad_q || bad_shapes ? "FAIL" : "ok", 100 * std::sqrt(e2 / r2));
        if (bad_q || bad_shapes) ++g_fail;
    }
    if (!check_only)
        for (int N : ns) {
            const double fl = 2.0 * m.M * m.K * N;
            auto tf = [&](const std::function<void(cudaStream_t)>& f) {
                constexpr int P = 4;
                const kt::Timing t = kt::time_graph([&](cudaStream_t s) {
                    for (int i = 0; i < P; ++i) f(s);
                });
                return fl * P / (t.median_ms * 1e-3) / 1e12;
            };
            std::vector<std::pair<std::string, std::function<void(cudaStream_t)>>> v;
            v.push_back({"K8 tiles", [&](cudaStream_t s) { CK(prod8_rows(k, x, m.K, y, m.M, N, nullptr, s, true, nullptr, {})); }});
            v.push_back({"row q+A8", [&](cudaStream_t s) {
                             CK(prod8a8_quantize(XFmt::x16, x, m.K, m.K, q1, m.K, xs1, N, nullptr, s, true));
                             CK(prod8a8_rows(k, q1, m.K, xs1, y, m.M, N, nullptr, s, true));
                         }});
            v.push_back({"row A8", [&](cudaStream_t s) { CK(prod8a8_rows(k, q1, m.K, xs1, y, m.M, N, nullptr, s, true)); }});
            v.push_back({"grp q+A8", [&](cudaStream_t s) {
                             CK(prod8g_quantize(XFmt::x16, x, m.K, m.K, q, m.K, xs, N, nullptr, s, true));
                             CK(prod8g_rows(k, q, m.K, xs, y, m.M, N, nullptr, s, true));
                         }});
            v.push_back({"quant", [&](cudaStream_t s) { CK(prod8g_quantize(XFmt::x16, x, m.K, m.K, q, m.K, xs, N, nullptr, s, true)); }});
            for (int shape = 1; shape <= 6; ++shape)
                v.push_back({"grp s" + std::to_string(shape),
                             [&, shape](cudaStream_t s) { CK(prod8g_rows(k, q, m.K, xs, y, m.M, N, nullptr, s, true, Prod8RowsLaunch{64, shape})); }});
            constexpr int R = 5;
            std::vector<std::vector<double>> r(v.size());
            for (int it = 0; it < R; ++it)
                for (size_t i = 0; i < v.size(); ++i) r[i].push_back(tf(v[i].second));
            std::printf("A8G %-43s N=%d C%d TFLOPS-equiv (median of %d):", m.name.c_str(), N, k.chains, R);
            for (size_t i = 0; i < v.size(); ++i) {
                std::sort(r[i].begin(), r[i].end());
                const double t = r[i][R / 2];
                if (v[i].first == "quant") std::printf(" | quant %.1f us", fl / t / 1e6);
                else std::printf(" | %s %.1f", v[i].first.c_str(), t);
            }
            std::printf("\n");
            std::fflush(stdout);
        }
    CK(cudaFree(x));
    CK(cudaFree(q));
    CK(cudaFree(q1));
    CK(cudaFree(xs));
    CK(cudaFree(xs1));
    CK(cudaFree(y));
}

// Sweep: chains (the K-plan: legal for any fixed choice), steps per load, groups per CTA; us per product.
void sweep(Mat& m) {
    const size_t b8 = k8_bytes(m.M, m.K);
    const int P8 = static_cast<int>(std::max<size_t>(2, 512000000 / b8 + 1));
    uint8_t* p8;
    CK(cudaMalloc(&p8, b8 * P8));
    for (int i = 0; i < P8; ++i) CK(cudaMemcpy(p8 + b8 * i, m.w8, b8, cudaMemcpyDeviceToDevice));
    float *x, *y;
    CK(cudaMalloc(&x, 32ull * m.K * 4));
    CK(cudaMemset(x, 0, 32ull * m.K * 4));
    CK(cudaMalloc(&y, 32ull * m.M * 4));
    for (int N : {1, 8, 16}) {
        std::printf("SWEEP %-40s N=%d:", m.name.c_str(), N);
        for (int C : {1, 2, 4, 8})
            for (int G : {2, 4, 8})
                for (int groups : {1, 2, 4, 8}) {
                    const int S = m.K / 64 / C;
                    if (S % G || C * groups > 8 || S < 2) continue;
                    K8Matrix k = m.k8();
                    k.chains = C;
                    const kt::Timing t8 = kt::time_graph([&](cudaStream_t s) {
                        for (int i = 0; i < P8; ++i) {
                            k.w = p8 + b8 * i;
                            k.scale = reinterpret_cast<const float*>(k.w + static_cast<size_t>(m.M) * m.K);
                            CK(prod8(k, XFmt::f32, x, m.K, y, m.M, N, nullptr, s, true, 0, Prod8Launch{groups, G}));
                        }
                    });
                    std::printf(" C%dG%dR%d %.1f", C, G, groups, 1000 * t8.best_ms / P8);
                }
        std::printf("\n");
    }
    CK(cudaFree(p8));
    CK(cudaFree(x));
    CK(cudaFree(y));
}

// CTAs per SM and launch shape at the matrix's own K-plan (bits fixed): each candidate against one CTA per SM (the
// register barrier id of the old kernels), interleaved over `rounds` rounds, median of each round's best of 5 graph
// runs. Rows below 16 as f32, from 16 as bf16 (the engine's kX16Rows).
void occ(Mat& m, int rounds) {
    const size_t b8 = k8_bytes(m.M, m.K);
    const int P8 = static_cast<int>(std::max<size_t>(2, 512000000 / b8 + 1));
    uint8_t* p8;
    CK(cudaMalloc(&p8, b8 * P8));
    for (int i = 0; i < P8; ++i) CK(cudaMemcpy(p8 + b8 * i, m.w8, b8, cudaMemcpyDeviceToDevice));
    float *x, *y;
    CK(cudaMalloc(&x, 32ull * m.K * 4));
    CK(cudaMemset(x, 0, 32ull * m.K * 4));
    CK(cudaMalloc(&y, 32ull * m.M * 4));
    const K8Matrix k0 = m.k8();
    const int C = k0.chains, S = m.K / 64 / C, dg = C >= 8 ? 1 : 8 / C;
    struct Cfg {
        const char* name;
        Prod8Launch L;
    };
    std::vector<Cfg> cfgs = {{"one/SM", {dg, 2, 1}}, {"free", {dg, 2, 2}}, {"g1", {1, 2, 2}}};
    if (dg > 2) cfgs.push_back({"g2", {2, 2, 2}});
    if (S % 4 == 0) cfgs.push_back({"G4", {dg, 4, 2}}), cfgs.push_back({"g1G4", {1, 4, 2}});
    for (int N : {1, 2, 4, 8, 16, 24, 32}) {
        const XFmt xf = N >= 16 ? XFmt::x16 : XFmt::f32;
        std::vector<std::vector<double>> t(cfgs.size());
        for (int r = 0; r < rounds; ++r)
            for (size_t c = 0; c < cfgs.size(); ++c) {
                K8Matrix k = k0;
                const kt::Timing tm = kt::time_graph([&](cudaStream_t s) {
                    for (int i = 0; i < P8; ++i) {
                        k.w = p8 + b8 * i;
                        k.scale = reinterpret_cast<const float*>(k.w + static_cast<size_t>(m.M) * m.K);
                        CK(prod8(k, xf, x, m.K, y, m.M, N, nullptr, s, true, 0, cfgs[c].L));
                    }
                }, 5);
                t[c].push_back(1000.0 * tm.best_ms / P8);
            }
        std::printf("OCC %-40s C%d N=%-2d", m.name.c_str(), C, N);
        double base = 0;
        for (size_t c = 0; c < cfgs.size(); ++c) {
            std::sort(t[c].begin(), t[c].end());
            const double med = t[c][t[c].size() / 2];
            if (c == 0) base = med;
            std::printf("  %s %.2f us", cfgs[c].name, med);
            if (c) std::printf(" (%+.1f%%)", 100.0 * (base / med - 1));
        }
        std::printf("\n");
        std::fflush(stdout);
    }
    CK(cudaFree(p8));
    CK(cudaFree(x));
    CK(cudaFree(y));
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "all";
    kt::Ckpt ck(FP4_REPO_DIR);
    std::vector<Mat> mats;
    const std::string g0 = "model.language_model.layers.0.linear_attn.";
    mats.push_back(load_stack(ck, "layer 0 GDN in_proj [a; b; qkv; z] (fused)",
                              {{g0 + "in_proj_a.weight", 32}, {g0 + "in_proj_b.weight", 32}, {g0 + "in_proj_qkv.weight", 8192},
                               {g0 + "in_proj_z.weight", 4096}},
                              2048));
    mats.push_back(load_mat(ck, "model.language_model.layers.0.linear_attn.in_proj_qkv.weight", 8192, 2048));
    mats.push_back(load_mat(ck, "model.language_model.layers.0.linear_attn.out_proj.weight", 2048, 4096));
    mats.push_back(load_mat(ck, "model.language_model.layers.3.self_attn.k_proj.weight", 512, 2048));
    mats.push_back(load_mat(ck, "model.language_model.layers.3.self_attn.o_proj.weight", 2048, 4096));
    for (Mat& m : mats) quantize(m);
    if (mode == "all" || mode == "check")
        for (Mat& m : mats) check(m);
    if (mode == "all" || mode == "speed")
        for (Mat& m : mats) speed(m);
    if (mode == "sweep")
        for (Mat& m : mats) sweep(m);
    if (mode == "occ")
        for (Mat& m : mats) occ(m, argc > 2 ? std::atoi(argv[2]) : 5);
    if (mode == "a8" || mode == "a8check" || mode == "a81") {   // W8A8: a8 [N ..]; a8check: checks only; a81: first matrix
        std::vector<int> ns;
        for (int i = 2; i < argc; ++i) ns.push_back(std::atoi(argv[i]));
        if (ns.empty()) ns = {4096, 8192};
        for (size_t i = 0; i < (mode == "a81" ? 1 : mats.size()); ++i) a8(mats[i], ns, mode == "a8check");
    }
    if (mode == "a8g" || mode == "a8gcheck" || mode == "a8g1") {   // W8A8 groups: a8g [N ..]; a8gcheck; a8g1: first matrix
        std::vector<int> ns;
        for (int i = 2; i < argc; ++i) ns.push_back(std::atoi(argv[i]));
        if (ns.empty()) ns = {4096, 8192};
        for (size_t i = 0; i < (mode == "a8g1" ? 1 : mats.size()); ++i) a8g(mats[i], ns, mode == "a8gcheck");
    }
    if (mode == "tiles" || mode == "tiles1") {   // tiles1: the first matrix only (profilers)
        std::vector<int> ns;
        for (int i = 2; i < argc; ++i) ns.push_back(std::atoi(argv[i]));
        if (ns.empty()) ns = {1024, 4096};
        for (size_t i = 0; i < (mode == "tiles1" ? 1 : mats.size()); ++i) tiles(mats[i], ns);
    }
    std::printf("RESULT %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
