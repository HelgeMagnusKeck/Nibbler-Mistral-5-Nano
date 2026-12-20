// fakecheck.cu - checks the gate's D3 emulation path (src/kern/prod mx8.h) on random data: the BF16 tiles and the
// K8 tiles on emulated activation rows against a host product of the same values. One question: does each product
// compute what the emulation means it to? Prints the relative RMS errors; exit 1 if one is above 1e-3.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "src/kern/prod/k8.h"
#include "src/kern/prod/mx8.h"
#include "src/kern/prod/prod.h"

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));        \
            return 1;                                                                                      \
        }                                                                                                  \
    } while (0)

using namespace fp4::kern;

static float bf(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static uint16_t tobf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

int main() {
    const int M = 2048, K = 2048, N = 512;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> w(static_cast<size_t>(M) * K), x(static_cast<size_t>(N) * K);
    for (auto& v : w) v = tobf(0.02f * nd(rng));
    for (size_t i = 0; i < x.size(); ++i) x[i] = tobf(nd(rng) * ((i % 97) == 0 ? 8.f : 1.f));
    uint16_t *dw, *dx, *dq, *dw8raw;
    float* dy;
    uint8_t* d8;
    CK(cudaMalloc(&dw, w.size() * 2));
    CK(cudaMalloc(&dw8raw, w.size() * 2));
    CK(cudaMalloc(&dx, x.size() * 2));
    CK(cudaMalloc(&dq, x.size() * 2));
    CK(cudaMalloc(&dy, static_cast<size_t>(N) * M * 4));
    CK(cudaMalloc(&d8, k8_bytes(M, K)));
    CK(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw8raw, w.data(), w.size() * 2, cudaMemcpyHostToDevice));
    CK(prod8_quantize(dw8raw, M, K, d8, reinterpret_cast<float*>(d8 + static_cast<size_t>(M) * K), nullptr));
    const ProdMatrix pm{WFmt::bf16, M, K, prod_chains(WFmt::bf16, M, K), dw, nullptr, 1.f};
    const K8Matrix km{M, K, prod8_chains(M, K), d8, reinterpret_cast<const float*>(d8 + static_cast<size_t>(M) * K)};
    std::vector<float> scale(M);
    std::vector<uint8_t> h8(static_cast<size_t>(M) * K);
    CK(cudaMemcpy(scale.data(), km.scale, M * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h8.data(), d8, h8.size(), cudaMemcpyDeviceToHost));
    std::vector<float> w8(static_cast<size_t>(M) * K);   // K8's weights as values
    for (int r = 0; r < M; ++r)
        for (int c = 0; c < K; ++c) w8[static_cast<size_t>(r) * K + c] = (static_cast<int>(h8[k8_offset(r, c, K)]) - 128) * scale[r];
    std::vector<float> y(static_cast<size_t>(N) * M);
    bool ok = true;
    const char* fname[] = {"none", "i8g32", "mx8", "copy"};
    for (int form : {kFakeCopy, kFakeI8G, kFakeMx8}) {
        CK(mx8_fake_rows(form, dx, K, dq, K, K, N, nullptr, nullptr));
        std::vector<uint16_t> q(x.size());
        CK(cudaMemcpy(q.data(), dq, q.size() * 2, cudaMemcpyDeviceToHost));
        double dxe = 0, dxn = 0;   // error of the emulated rows against x
        for (size_t i = 0; i < x.size(); ++i) dxe += std::pow(bf(q[i]) - bf(x[i]), 2), dxn += std::pow(bf(x[i]), 2);
        for (int path = 0; path < 2; ++path) {
            if (path == 0) CK(prod_rows(pm, XFmt::x16, dq, K, dy, M, N, nullptr, nullptr, false));
            else CK(prod8_rows(km, dq, K, dy, M, N, nullptr, nullptr, false, nullptr, Prod8RowsLaunch{64}));
            CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
            double e = 0, nn = 0;
            for (int n = 0; n < N; n += 7)
                for (int r = 0; r < M; r += 3) {
                    double s = 0;
                    for (int c = 0; c < K; ++c)
                        s += static_cast<double>(bf(q[static_cast<size_t>(n) * K + c])) *
                             (path == 0 ? bf(w[static_cast<size_t>(r) * K + c]) : w8[static_cast<size_t>(r) * K + c]);
                    e += std::pow(y[static_cast<size_t>(n) * M + r] - s, 2), nn += s * s;
                }
            const double rel = std::sqrt(e / nn);
            std::printf("form %-6s rows err %.4f  %s tiles vs host of the same values: rel rms %.2e\n", fname[form],
                        std::sqrt(dxe / dxn), path == 0 ? "BF16" : "K8  ", rel);
            ok = ok && rel < 1e-3;
        }
    }
    std::printf("RESULT %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
