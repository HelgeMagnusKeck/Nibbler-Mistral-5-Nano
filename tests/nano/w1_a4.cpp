// w1_a4.cpp - nano_w1_a4: prompt_moe4's A4 w1 with moe_sparse (experts_w1_grouped_a4q) on 512 synthetic experts and one
// prompt chunk's routing, no model: every form writes the A4 rows of h (hq) of the first form byte for byte, and each
// form's time per call (alternating calls, medians), against the bytes the call must read and write.
// Run: pwsh -File tools\gpu.ps1 -TimeoutSec 120 build\<name>\bin\nano_w1_a4.exe [--rows 8192] [--reps 15] [--forms 2,1,0]
// Forms: moe_prompt.h kW1Defer 2 (the requantization inside the CTA's next job), kW1Wide 1 (at the job's end),
// kW1Narrow 0 (Qwen's 128 x 32 tiles). Routing: 10 distinct experts per row drawn by a log-normal popularity (the
// real layers' tiles are uneven too), latent rows normal, weights random codes with E4M3 block scales.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "src/nano/dims.h"
#include "src/nano/moe_prompt.h"

namespace {

using namespace fp4;
using namespace fp4::nano;

struct Rng {
    uint64_t s;
    uint64_t next() {
        s ^= s << 13, s ^= s >> 7, s ^= s << 17;
        return s;
    }
    double uni() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
    double normal() {   // Box-Muller
        const double u = std::max(uni(), 1e-300), v = uni();
        return std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v);
    }
};

std::vector<int> parse_list(const std::string& s) {
    std::vector<int> v;
    for (size_t p = 0; p < s.size();) {
        v.push_back(std::atoi(s.c_str() + p));
        const size_t q = s.find(',', p);
        if (q == std::string::npos) break;
        p = q + 1;
    }
    return v;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0 : v[v.size() / 2];
}

#define CK(x)                                                                                    \
    do {                                                                                         \
        const cudaError_t e_ = (x);                                                              \
        if (e_ != cudaSuccess) return std::printf("FAIL %s: %s\n", #x, cudaGetErrorString(e_)), 1; \
    } while (0)

int run(int argc, char** argv) {
    int rows = 8192, reps = 15;
    std::vector<int> forms = {k::kW1Defer, k::kW1Wide, k::kW1Narrow};
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i], v = argv[i + 1];
        if (a == "--rows") rows = std::atoi(v.c_str());
        else if (a == "--reps") reps = std::atoi(v.c_str());
        else if (a == "--forms") forms = parse_list(v);
        else return std::printf("FAIL unknown argument %s\n", a.c_str()), 1;
    }
    if (rows < 1 || forms.empty()) return std::printf("FAIL --rows %d, %zu forms\n", rows, forms.size()), 1;
    for (const int f : forms)
        if (f != k::kW1Narrow && f != k::kW1Wide && f != k::kW1Defer) return std::printf("FAIL form %d\n", f), 1;
    const int P = rows * kExpertsPerToken;
    Rng rng{0x2545F4914F6CDD1Dull};

    // experts: random w1 codes, E4M3 block scales 2^-2 .. 2^2, scale2 1/32 (h about 4 rms: both sides of the squared
    // ReLU, its tanh clamp reached now and then); only the w1 halves are read
    uint8_t *codes = nullptr, *scales = nullptr;
    float* scale2 = nullptr;
    CK(cudaMalloc(&codes, kExperts * kExpertCodes));
    CK(cudaMalloc(&scales, kExperts * kExpertScales));
    CK(cudaMalloc(&scale2, kExperts * 2 * sizeof(float)));
    {
        std::vector<uint8_t> hc(kExpertMatCodes), hs(kExpertMatScales);
        for (int e = 0; e < kExperts; ++e) {
            for (size_t i = 0; i < hc.size(); i += 8) {
                const uint64_t r = rng.next();
                std::memcpy(&hc[i], &r, 8);
            }
            for (size_t i = 0; i < hs.size(); ++i) hs[i] = static_cast<uint8_t>(0x28 + rng.next() % 0x28);
            CK(cudaMemcpy(codes + e * kExpertCodes, hc.data(), hc.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(scales + e * kExpertScales, hs.data(), hs.size(), cudaMemcpyHostToDevice));
        }
        std::vector<float> s2(kExperts * 2, 1.0f / 32);
        CK(cudaMemcpy(scale2, s2.data(), s2.size() * 4, cudaMemcpyHostToDevice));
    }
    const k::ExpertSet set{codes, scales, scale2, 1, 8};

    // routing: popularity exp(N(0, 1)) per expert, 10 distinct experts per row
    std::vector<double> cdf(kExperts);
    double acc = 0;
    for (int e = 0; e < kExperts; ++e) cdf[static_cast<size_t>(e)] = acc += std::exp(rng.normal());
    std::vector<int32_t> ids(static_cast<size_t>(P));
    for (int r = 0; r < rows; ++r) {
        int pick[kExpertsPerToken];
        for (int k2 = 0; k2 < kExpertsPerToken;) {
            const double u = rng.uni() * acc;
            const int e = static_cast<int>(std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
            if (e < kExperts && std::find(pick, pick + k2, e) == pick + k2) pick[k2++] = e;
        }
        for (int k2 = 0; k2 < kExpertsPerToken; ++k2) ids[static_cast<size_t>(r * kExpertsPerToken + k2)] = pick[k2];
    }
    std::vector<float> x(static_cast<size_t>(rows) * kLatent);
    for (float& v : x) v = static_cast<float>(rng.normal());

    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    const size_t gbytes = k::moe_group_bytes(P);
    void* gmem = nullptr;
    int32_t* dids = nullptr;
    float *dx = nullptr, *xu = nullptr;
    uint8_t* xq = nullptr;
    CK(cudaMalloc(&gmem, gbytes));
    CK(cudaMalloc(&dids, sizeof(int32_t) * P));
    CK(cudaMalloc(&dx, sizeof(float) * x.size()));
    CK(cudaMalloc(&xq, static_cast<size_t>(rows) * k::kA4X));
    CK(cudaMalloc(&xu, sizeof(float) * rows));
    const size_t hbytes = static_cast<size_t>(P) * k::kA4H;
    const int NF = static_cast<int>(forms.size());
    std::vector<uint8_t*> hq(static_cast<size_t>(NF));
    for (auto& h : hq) CK(cudaMalloc(&h, hbytes));
    CK(cudaMemcpy(dids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    const k::MoeGroup g = k::moe_group(gmem, P);
    CK(k::moe_group_build(dids, P, g, s));
    CK(k::experts_a4_x(dx, rows, xq, xu, s));
    int nq2 = 0;
    CK(cudaMemcpyAsync(&nq2, g.nq2, 4, cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    // bytes: every expert's w1 codes and scales once, the x rows once, hq written once
    const double mb = (kExperts * (kExpertMatCodes + kExpertMatScales) + static_cast<double>(rows) * k::kA4X + static_cast<double>(hbytes)) / 1e6;
    std::printf("nano_w1_a4: %d rows, %d pairs, %d wide tiles of %d, %.0f MB per call (weights, x rows, hq)\n", rows, P, nq2,
                k::kGroupCols2, mb);

    // bits: every form's hq (filled with 0xA5 first, so a byte left unwritten shows) against the first form's
    bool ok = true;
    std::vector<uint8_t> h0(hbytes), h1(hbytes);
    for (int fi = 0; fi < NF; ++fi) {
        CK(cudaMemsetAsync(hq[static_cast<size_t>(fi)], 0xA5, hbytes, s));
        CK(k::experts_w1_grouped_a4q(set, g, xq, xu, hq[static_cast<size_t>(fi)], s, forms[static_cast<size_t>(fi)]));
    }
    CK(cudaStreamSynchronize(s));
    CK(cudaMemcpy(h0.data(), hq[0], hbytes, cudaMemcpyDeviceToHost));
    for (int fi = 1; fi < NF; ++fi) {
        CK(cudaMemcpy(h1.data(), hq[static_cast<size_t>(fi)], hbytes, cudaMemcpyDeviceToHost));
        size_t bad = 0;
        for (size_t i = 0; i < hbytes; ++i) bad += h0[i] != h1[i];
        std::printf("  form %d: hq %s form %d's (%zu of %zu bytes differ)\n", forms[static_cast<size_t>(fi)], bad ? "DIFFERS from" : "the same as",
                    forms[0], bad, hbytes);
        ok = ok && bad == 0;
    }
    // a row's hq is never the fill: every slot's 4,608 bytes were written
    size_t fill = 0;
    for (int p = 0; p < P; ++p) {
        bool all = true;
        for (int i = 0; i < k::kA4H && all; ++i) all = h0[static_cast<size_t>(p) * k::kA4H + static_cast<size_t>(i)] == 0xA5;
        fill += all;
    }
    std::printf("  form %d: %zu of %d slots left unwritten\n", forms[0], fill, P);
    ok = ok && fill == 0;

    // timing: the forms in turn, reps rounds, an event pair per call
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    std::vector<std::vector<double>> t(static_cast<size_t>(NF));
    for (int r = 0; r < reps + 1; ++r)
        for (int fi = 0; fi < NF; ++fi) {
            const int f = (r & 1) ? NF - 1 - fi : fi;   // A B .. B A
            CK(cudaEventRecord(e0, s));
            CK(k::experts_w1_grouped_a4q(set, g, xq, xu, hq[static_cast<size_t>(f)], s, forms[static_cast<size_t>(f)]));
            CK(cudaEventRecord(e1, s));
            CK(cudaEventSynchronize(e1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            if (r > 0) t[static_cast<size_t>(f)].push_back(ms);   // round 0 warms up
        }
    for (int fi = 0; fi < NF; ++fi) {
        const double m = median(t[static_cast<size_t>(fi)]);
        std::printf("  form %d: %.3f ms per call (median of %d; min %.3f), %.0f GB/s\n", forms[static_cast<size_t>(fi)], m, reps,
                    *std::min_element(t[static_cast<size_t>(fi)].begin(), t[static_cast<size_t>(fi)].end()), mb / m);
    }
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) { return run(argc, argv); }
