// head_reduced_check.cpp - the reduced head screen (src/nano/head_screen.h) against the whole K8 head, without the model.
//
// usage: nano_head_reduced <head.bf16: output.weight as stored> <basis file> [--skip S] [--rows N] [--every E] <h.bin ...>
// h.bin: hidden rows (nano_run --dump-h, bf16 [n][K]); from each file the rows S, S + E, .. at most N of them. Runs a
// decode step's screen_pass (forward.cpp) in batches of 4 rows, margin 0 and margin 3, and reports per margin the rows
// that go to the full head and the rows that lose an id the exact head has within the margin. FAILs only on what must
// hold: a row's list and values alone = in the batch; an id left out lies below the row's threshold.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "src/nano/dims.h"
#include "src/nano/head_screen.h"
#include "src/nano/kernels.h"
#include "src/nano/weights.h"

using namespace fp4;
using namespace fp4::nano;

#define CK(x)                                                                                   \
    do {                                                                                        \
        const cudaError_t e_ = (x);                                                             \
        if (e_ != cudaSuccess) {                                                                \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

namespace {

template <class T>
T* dev(size_t n) {
    void* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T) + 256));
    return static_cast<T*>(p);
}
constexpr int kMax = 4, kCap = 65536;

struct Work {   // forward.cpp's buffers for kMax rows
    uint16_t *x = dev<uint16_t>(static_cast<size_t>(kMax) * kDim), *x16 = dev<uint16_t>(static_cast<size_t>(kMax) * kDim);
    float *y = dev<float>(static_cast<size_t>(kMax) * kVocab), *xr = dev<float>(static_cast<size_t>(kMax) * kDim), *xn = dev<float>(kMax);
    int32_t *hist = dev<int32_t>(static_cast<size_t>(kMax) * kReducedBins), *cut = dev<int32_t>(kMax), *count = dev<int32_t>(kMax);
    int32_t *seeds = dev<int32_t>(kMax * kScreenSeedRows), *list = dev<int32_t>(static_cast<size_t>(kMax) * kCap);
    float* seedz = dev<float>(kMax * kMax * kScreenSeedRows);
    void* seedc = dev<uint8_t>(k::screen_seed_scratch(kMax));
    uint8_t* sw = dev<uint8_t>(static_cast<size_t>(kMax) * kScreenSeedRows * kDim);
    float *ss = dev<float>(kMax * kScreenSeedRows), *margin = dev<float>(kMax);

    void run(const kern::K8Matrix& head, const HeadScreen& H, int n, cudaStream_t s) {
        const int SR = n * kScreenSeedRows, ldr = H.bx.M;
        if (H.reduced()) {
            CK(k::reduced_seed_prep(n, hist, count, s));
            CK(kern::prod_rows(H.bx, kern::XFmt::x16, x, kDim, xr, ldr, n, nullptr, s));
            CK(kern::prod_rows(H.m, kern::XFmt::f32, xr, ldr, y, kVocab, n, nullptr, s, true, x16));
        } else {
            CK(k::screen_prep(x, n, x16, xn, count, s));
            CK(kern::prod_rows(H.m, kern::XFmt::x16, x16, kDim, y, kVocab, n, nullptr, s));
        }
        CK(k::screen_seeds(y, kVocab, n, seedc, seeds, s));
        CK(k::gather_rows8(head, seeds, SR, sw, ss, s));
        CK(kern::prod8_rows(kern::K8Matrix{SR, kDim, head.chains, sw, ss}, x, kDim, seedz, SR, n, nullptr, s, false, nullptr));
        if (H.reduced()) CK(k::reduced_pick(y, kVocab, n, seeds, seedz, SR, margin, xr, ldr, hist, xn, cut, list, kCap, count, s));
        else CK(k::screen_collect(y, kVocab, n, H.bound, xn, seedz, SR, margin, list, kCap, count, s));
    }
};

double pct(std::vector<int> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[static_cast<size_t>(p * static_cast<double>(v.size() - 1))];
}

}  // namespace

int main(int argc, char** argv) {
    size_t skip = 0, rows = 400, every = 1;
    std::vector<std::string> f;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--skip") skip = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--rows") rows = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--every") every = std::strtoull(argv[++i], nullptr, 10);
        else f.push_back(a);
    }
    if (f.size() < 3) return std::fprintf(stderr, "usage: nano_head_reduced <head.bf16> <basis> [--skip S] [--rows N] [--every E] <h.bin ...>\n"), 2;
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    // the K8 head
    auto* w8 = dev<uint8_t>(static_cast<size_t>(kVocab) * kDim);
    auto* sc = dev<float>(kVocab);
    {
        constexpr int R = 16384;
        std::ifstream in(f[0], std::ios::binary);
        void* host = nullptr;
        CK(cudaMallocHost(&host, static_cast<size_t>(R) * kDim * 2));
        auto* b = dev<uint16_t>(static_cast<size_t>(R) * kDim);
        for (int r = 0; r < kVocab; r += R) {
            in.read(static_cast<char*>(host), static_cast<std::streamsize>(R) * kDim * 2);
            if (!in) return std::fprintf(stderr, "%s: too short\n", f[0].c_str()), 1;
            CK(cudaMemcpyAsync(b, host, static_cast<size_t>(R) * kDim * 2, cudaMemcpyHostToDevice, s));
            CK(kern::prod8_quantize(b, R, kDim, w8 + static_cast<size_t>(r) * kDim, sc + r, s));   // tiles of 16 rows: a run of rows is a run of bytes
            CK(cudaStreamSynchronize(s));
        }
        CK(cudaFree(b));
        CK(cudaFreeHost(host));
    }
    const kern::K8Matrix head{kVocab, kDim, kern::prod8_chains(kVocab, kDim), w8, sc};
    HeadBasis hb;
    if (auto r = read_head_basis(f[1], hb); !r) return std::fprintf(stderr, "%s\n", r.error().message.c_str()), 1;
    HeadScreen H, X;
    const auto t0 = std::chrono::steady_clock::now();
    CK(head_reduced_build(head, hb, dev<uint8_t>(head_reduced_bytes(hb.d)), H, s));
    std::printf("reduced screen: %d dimensions, %.0f MB, built in %.2f s\n", hb.d, static_cast<double>(head_reduced_bytes(hb.d)) / 1e6,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    CK(head_screen_build(head, dev<uint8_t>(head_screen_bytes()), X, s));

    std::vector<uint16_t> h;
    for (size_t i = 2; i < f.size(); ++i) {
        std::ifstream in(f[i], std::ios::binary);
        std::vector<uint16_t> row(kDim);
        for (size_t k = 0; k < rows; ++k) {
            in.seekg(static_cast<std::streamoff>((skip + k * every) * kDim * 2));
            if (!in.read(reinterpret_cast<char*>(row.data()), kDim * 2)) break;
            h.insert(h.end(), row.begin(), row.end());
        }
    }
    const int n = static_cast<int>(h.size() / kDim) / kMax * kMax;
    if (n == 0) return std::fprintf(stderr, "no rows\n"), 1;
    Work P;
    auto* z = dev<float>(static_cast<size_t>(kMax) * kVocab);
    std::vector<float> zh(static_cast<size_t>(kMax) * kVocab), yh(zh.size()), y1(kVocab);
    std::vector<int32_t> lh(static_cast<size_t>(kMax) * kCap), l1(kCap);
    int bad = 0;
    for (const float m : {0.f, 3.f}) {
        int full = 0, lost = 0, lost_top = 0, over = 0, alone = 0;
        double worst = 0;
        std::vector<int> kept;
        for (int r0 = 0; r0 < n; r0 += kMax) {
            const float ms[kMax] = {m, m, m, m};
            int32_t c[kMax], c1 = 0;
            CK(cudaMemcpy(P.margin, ms, sizeof ms, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(P.x, h.data() + static_cast<size_t>(r0) * kDim, static_cast<size_t>(kMax) * kDim * 2, cudaMemcpyHostToDevice));
            CK(kern::prod8_rows(head, P.x, kDim, z, kVocab, kMax, nullptr, s, false, nullptr));
            P.run(head, H, kMax, s);
            CK(cudaStreamSynchronize(s));
            CK(cudaMemcpy(zh.data(), z, zh.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(yh.data(), P.y, yh.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(lh.data(), P.list, lh.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(c, P.count, sizeof c, cudaMemcpyDeviceToHost));
            for (int r = 0; r < kMax; ++r) {
                const float *zr = zh.data() + static_cast<size_t>(r) * kVocab, *yr = yh.data() + static_cast<size_t>(r) * kVocab;
                if (c[r] > kCap) {
                    ++full;
                    continue;
                }
                kept.push_back(c[r]);
                int32_t* l = lh.data() + static_cast<size_t>(r) * kCap;
                std::sort(l, l + c[r]);
                const float M = *std::max_element(zr, zr + kVocab);
                double all = 0, miss = 0;
                bool top = false;
                float L = -INFINITY;
                for (int i = 0; i < c[r]; ++i) L = std::max(L, zr[l[i]]);
                for (int v = 0, i = 0; v < kVocab; ++v) {
                    const bool in = i < c[r] && l[i] == v;
                    i += in;
                    if (!in && !(yr[v] < L - m)) ++over;   // it would pass for a candidate with its screened value
                    if (zr[v] < M - m) continue;
                    const double p = std::exp(static_cast<double>(zr[v] - M));
                    all += p;
                    if (!in) miss += p, top = top || zr[v] == M;
                }
                lost += miss > 0, lost_top += top, worst = std::max(worst, miss / all);
            }
            if (r0 % 64 == 0) {   // the batch's last row alone
                const int r = kMax - 1;
                CK(cudaMemcpy(P.x, h.data() + static_cast<size_t>(r0 + r) * kDim, static_cast<size_t>(kDim) * 2, cudaMemcpyHostToDevice));
                P.run(head, H, 1, s);
                CK(cudaStreamSynchronize(s));
                CK(cudaMemcpy(&c1, P.count, 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(y1.data(), P.y, y1.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(l1.data(), P.list, l1.size() * 4, cudaMemcpyDeviceToHost));
                bool same = (c1 > kCap) == (c[r] > kCap) && std::memcmp(y1.data(), yh.data() + static_cast<size_t>(r) * kVocab, y1.size() * 4) == 0;
                if (same && c1 <= kCap) {
                    std::sort(l1.begin(), l1.begin() + c1);
                    same = c1 == c[r] && std::memcmp(l1.data(), lh.data() + static_cast<size_t>(r) * kCap, static_cast<size_t>(c1) * 4) == 0;
                }
                alone += !same;
            }
        }
        std::printf("margin %.0f: %d rows, %d (%.2f %%) to the full head, rescored ids p50 %.0f p99 %.0f; rows that lose their best id %d, any id "
                    "within the margin %d (at most %.4f of its share)\n",
                    m, n, full, 100.0 * full / n, pct(kept, .5), pct(kept, .99), lost_top, lost, worst);
        std::printf("  %s ids left out above the threshold %d, rows that differ alone %d\n", over || alone ? "FAIL" : "PASS", over, alone);
        bad += over + alone;
    }
    for (const int r : {1, 2, 4})
        for (const HeadScreen* q : {&X, &H}) {
            CK(cudaMemcpy(P.x, h.data(), static_cast<size_t>(kMax) * kDim * 2, cudaMemcpyHostToDevice));
            CK(cudaStreamSynchronize(s));
            std::vector<double> t;
            for (int i = 0; i < 40; ++i) {
                const auto a = std::chrono::steady_clock::now();
                P.run(head, *q, r, s);
                CK(cudaStreamSynchronize(s));
                t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
            }
            std::sort(t.begin(), t.end());
            std::printf("%d rows, %s screen: %.2f ms\n", r, q->reduced() ? "reduced" : "exact", t[t.size() / 2]);
        }
    std::printf("%s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
