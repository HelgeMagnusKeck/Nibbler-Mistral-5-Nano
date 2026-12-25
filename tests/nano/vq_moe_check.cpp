// vq_moe_check.cpp - src/nano/vq_moe.h on real experts of one hVQ part against a CPU decode (FP64), no model.
//
// usage: nano_vq_moe <layer-NN-experts.gguf> [--pool P] [--rows N] [--cold C] [--tiled]
// Loads P experts of the part (default 12; only their tensors are read), routes N rows (default 40) to 10 distinct
// experts of the pool each (so an expert gets up to N pairs: column tiles of 32 split and NT = 4 runs), random f16
// inputs. Checks:
//   w1 raw   W1 x per (pair, row) against FP64 over the decoded codewords, error / sum |w x| (the MMA accumulates
//            in FP32)
//   h        f16(sqrelu(v)) of the GPU's own v, within one bf16 step
//   w2       W2 h per (pair, row) against FP64 on the GPU's h
//   w2 bf16  vq_w2_16 (the prompt form) is bf16 of vq_w2's f32 bit for bit
//   A1       row 0 alone (10 pairs, one per tile) gives the bits of the batch for its pairs (h and y)
// --tiled: the payloads go through vq_tile first; --byvec: w2 through vq_by_vector (the order the loader gives them).
// --cold C: on a residual layer the last C pool experts run without their residual (hot / cold), the reference too.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#include "src/nano/dims.h"
#include "src/nano/moe_prompt.h"
#include "src/nano/vq_gguf.h"
#include "src/nano/vq_moe.h"

namespace {

using namespace fp4::nano;

#define CK(x)                                                                                   \
    do {                                                                                        \
        const cudaError_t e_ = (x);                                                             \
        if (e_ != cudaSuccess) {                                                                \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

float e4m3(uint8_t c) {
    const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
    const float v = e == 0 ? std::ldexp(static_cast<float>(m) / 8.0f, -6) : std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
    return s ? -v : v;
}
float h2f(uint16_t h) {
    const int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 0 ? std::ldexp(static_cast<float>(m), -24) : e == 31 ? INFINITY : std::ldexp(1.0f + static_cast<float>(m) / 1024.0f, e - 15);
    return s ? -v : v;
}
uint16_t f2h(float f) {   // round to nearest even, finite inputs within f16 range
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const float a = std::fabs(f);
    if (a < std::ldexp(1.0f, -14)) {   // subnormal: multiples of 2^-24
        const float q = std::nearbyint(a * 16777216.0f);
        return static_cast<uint16_t>(s | static_cast<uint32_t>(q));
    }
    int ex;
    const float fr = std::frexp(a, &ex);            // a = fr 2^ex, fr in [0.5, 1)
    float q = std::nearbyint(fr * 2048.0f);         // 11 significant bits
    if (q == 2048.0f) q = 1024.0f, ++ex;
    const uint32_t e = static_cast<uint32_t>(ex - 1 + 15), m = static_cast<uint32_t>(q) - 1024u;
    return static_cast<uint16_t>(s | (e << 10) | m);
}
float rbf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    u &= 0xFFFF0000u;
    std::memcpy(&f, &u, 4);
    return f;
}
float sqrelu(float h) {
    const float v = rbf(h);
    const float t = std::fmax(16.f * std::tanh(v / 16.f), 0.f);
    return rbf(t * t);
}

struct Mat {
    std::vector<uint8_t> main, res;   // payloads
    vq::MatHeader h;
};

// Row r of a matrix as floats (gain applied), from the payload.
void decode_row(const Mat& m, const float* C1, const float* C2, int r, float* out) {
    const uint32_t V = m.h.cols / 8;
    uint16_t gh;
    std::memcpy(&gh, m.main.data() + m.h.gain + 2ull * r, 2);
    const float g = h2f(gh);
    for (uint32_t j = 0; j < V; ++j) {
        const uint64_t v = static_cast<uint64_t>(r) * V + j;
        const uint8_t* lo = m.main.data() + m.h.low12 + (v / 2) * 3;
        const uint32_t low = (v & 1) ? ((lo[1] >> 4) | (static_cast<uint32_t>(lo[2]) << 4)) : (lo[0] | (static_cast<uint32_t>(lo[1] & 15) << 8));
        const uint32_t idx = low | (((m.main[m.h.high1 + v / 8] >> (v % 8)) & 1u) << 12);
        for (int d = 0; d < 8; ++d) {
            float w = C1[idx * 8 + d];
            if (!m.res.empty()) w = static_cast<float>(h2f(f2h(w + C2[m.res[128 + v] * 8 + d])));   // the f16 sum of the kernel
            out[j * 8 + d] = w * g;
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    const char* part = nullptr;
    int pool = 12, rows = 40, cold = 0;
    bool tiled = false, byvec = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--pool") && i + 1 < argc) pool = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--rows") && i + 1 < argc) rows = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--cold") && i + 1 < argc) cold = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--tiled")) tiled = true;
        else if (!std::strcmp(argv[i], "--byvec")) tiled = byvec = true;
        else part = argv[i];
    }
    if (!part || pool < kExpertsPerToken || pool > kExperts || rows < 1 || cold < 0 || cold > pool) {
        std::fprintf(stderr, "usage: nano_vq_moe <layer-NN-experts.gguf> [--pool P] [--rows N] [--cold C] [--tiled | --byvec (no residuals)]\n");
        return 2;
    }
    auto file = vq::read(part);
    if (!file) return std::fprintf(stderr, "%s\n", file.error().message.c_str()), 1;
    auto lay = vq::layout(*file, kExperts, kLatent, kExpertHidden);
    if (!lay) return std::fprintf(stderr, "%s\n", lay.error().message.c_str()), 1;
    const vq::Layer& L = *lay;
    std::FILE* f = std::fopen(part, "rb");
    if (!f) return std::fprintf(stderr, "cannot open %s\n", part), 1;
    auto rd = [&](const vq::Tensor* t, std::vector<uint8_t>& v) {
        v.resize(t->bytes);
        if (fseeko(f, static_cast<off_t>(t->offset), SEEK_SET) || std::fread(v.data(), 1, v.size(), f) != v.size()) {
            std::fprintf(stderr, "read %s\n", t->name.c_str());
            std::exit(1);
        }
    };
    std::vector<uint8_t> book, rbook;
    rd(L.book, book);
    if (L.rbook) rd(L.rbook, rbook);
    std::vector<float> C1(8192 * 8), C2(256 * 8);
    for (int i = 0; i < 8192 * 8; ++i) C1[i] = e4m3(book[i]);
    for (int i = 0; L.rbook && i < 256 * 8; ++i) C2[i] = e4m3(rbook[i]);

    // the pool: experts spread over the layer
    std::vector<int> ex(pool);
    for (int i = 0; i < pool; ++i) ex[i] = (i * 41 + 7) % kExperts;
    std::vector<Mat> w1(pool), w2(pool);
    for (int i = 0; i < pool; ++i) {
        const int e = ex[i];
        rd(L.w1[e], w1[i].main);
        rd(L.w2[e], w2[i].main);
        if (L.version == 2 && i < pool - cold) rd(L.w1r[e], w1[i].res), rd(L.w2r[e], w2[i].res);
        w1[i].h = *vq::parse_mat(w1[i].main.data(), L.w1[e]->name);
        w2[i].h = *vq::parse_mat(w2[i].main.data(), L.w2[e]->name);
    }
    std::fclose(f);
    std::printf("layer %d, version %d: pool of %d experts (%d cold), %d rows\n", L.layer, L.version, pool, cold, rows);

    // device: codebooks, the pool's payloads (256-byte aligned), the pointer table
    auto up = [](const std::vector<uint8_t>& v) -> uint8_t* {
        if (v.empty()) return nullptr;
        uint8_t* p = nullptr;
        CK(cudaMalloc(&p, v.size()));
        CK(cudaMemcpy(p, v.data(), v.size(), cudaMemcpyHostToDevice));
        return p;
    };
    uint8_t* scratch = nullptr;
    std::vector<const uint8_t*> table(4ull * kExperts, nullptr);
    for (int i = 0; i < pool; ++i) {
        table[4 * ex[i] + 0] = up(w1[i].main);
        table[4 * ex[i] + 1] = up(w2[i].main);
        table[4 * ex[i] + 2] = up(w1[i].res);
        table[4 * ex[i] + 3] = up(w2[i].res);
        if (tiled) {
            if (!scratch) CK(cudaMalloc(&scratch, k::kVqTileScratch));
            auto** t = const_cast<uint8_t**>(&table[4 * ex[i]]);
            CK(k::vq_tile(true, t[0], t[2], scratch, nullptr));
            if (!byvec || i % 2) CK(k::vq_tile(false, t[1], t[3], scratch, nullptr));
            if (byvec) CK(k::vq_by_vector(t[1], i % 2, scratch, nullptr));   // from either order
        }
    }
    CK(cudaDeviceSynchronize());
    const uint8_t** dtable = nullptr;
    CK(cudaMalloc(&dtable, table.size() * sizeof(void*)));
    CK(cudaMemcpy(dtable, table.data(), table.size() * sizeof(void*), cudaMemcpyHostToDevice));
    k::VqLayer VL{up(book), L.rbook ? up(rbook) : nullptr, dtable, tiled, byvec};

    // routes and inputs
    std::mt19937 rng(1234);
    const int P = rows * kExpertsPerToken;
    std::vector<int32_t> ids(P);
    std::vector<int> pidx(P);   // pool index of pair p
    for (int r = 0; r < rows; ++r) {
        std::vector<int> perm(pool);
        for (int i = 0; i < pool; ++i) perm[i] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int k = 0; k < kExpertsPerToken; ++k) pidx[r * kExpertsPerToken + k] = perm[k], ids[r * kExpertsPerToken + k] = ex[perm[k]];
    }
    std::uniform_real_distribution<float> U(-1.f, 1.f);
    std::vector<uint16_t> x(static_cast<size_t>(rows) * kLatent);
    for (auto& v : x) v = f2h(U(rng));

    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    void* gbase = nullptr;
    CK(cudaMalloc(&gbase, k::moe_group_bytes(P)));
    const k::MoeGroup G = k::moe_group(gbase, P);
    int32_t* dids;
    uint16_t *dx, *dh, *dy16;
    float *dv, *dy;
    CK(cudaMalloc(&dids, P * 4));
    CK(cudaMalloc(&dx, x.size() * 2));
    CK(cudaMalloc(&dh, static_cast<size_t>(P) * kExpertHidden * 2));
    CK(cudaMalloc(&dv, static_cast<size_t>(P) * kExpertHidden * 4));
    CK(cudaMalloc(&dy, static_cast<size_t>(P) * kLatent * 4));
    CK(cudaMalloc(&dy16, static_cast<size_t>(P) * kLatent * 2));
    CK(cudaMemcpy(dids, ids.data(), P * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice));

    auto run = [&](int npairs, std::vector<int32_t>& spair, std::vector<float>& v, std::vector<uint16_t>& h, std::vector<float>& y) {
        CK(cudaMemsetAsync(dv, 0xFF, static_cast<size_t>(npairs) * kExpertHidden * 4, s));
        CK(cudaMemsetAsync(dy, 0xFF, static_cast<size_t>(npairs) * kLatent * 4, s));
        CK(k::moe_group_build(dids, npairs, G, s));
        CK(k::vq_w1_raw(VL, G, npairs, dx, dv, s));
        CK(k::vq_w1(VL, G, npairs, dx, dh, s));
        CK(k::vq_w2(VL, G, npairs, dh, dy, s));
        CK(k::vq_w2_16(VL, G, npairs, dh, dy16, s));
        CK(cudaStreamSynchronize(s));
        spair.resize(npairs), v.resize(static_cast<size_t>(npairs) * kExpertHidden), h.resize(v.size()), y.resize(static_cast<size_t>(npairs) * kLatent);
        CK(cudaMemcpy(spair.data(), G.spair, npairs * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(v.data(), dv, v.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h.data(), dh, h.size() * 2, cudaMemcpyDeviceToHost));
        if (byvec) {   // two planes to f16, exact
            const std::vector<uint16_t> planes = h;
            for (size_t i = 0; i < h.size(); ++i) h[i] = f2h(k::vq_h(&planes[i / kExpertHidden * kExpertHidden], static_cast<int>(i % kExpertHidden)));
        }
        CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
    };
    std::vector<int32_t> spair;
    std::vector<float> v, y;
    std::vector<uint16_t> h;
    int fails = 0;
    if (byvec) {   // the dead rows' gains to 0, then packed: the same bits, in decode's and the prompt's kernels
        std::vector<uint16_t> live(static_cast<size_t>(kExperts) * k::kVqRowGroups, 0xFFFF), g(kExpertHidden);
        int dead = 0;
        std::vector<int32_t> s0;
        std::vector<float> v0, y0;
        std::vector<uint16_t> h0;
        run(P, s0, v0, h0, y0);
        for (int i = 0; i < pool; ++i) {
            auto* w = const_cast<uint8_t*>(table[4 * ex[i]]);
            CK(cudaMemcpy(g.data(), w + 128, g.size() * 2, cudaMemcpyDeviceToHost));
            dead += k::vq_live(g.data(), false, live.data() + static_cast<size_t>(ex[i]) * k::kVqRowGroups);
            CK(cudaMemcpy(w + 128, g.data(), g.size() * 2, cudaMemcpyHostToDevice));
            std::memcpy(w1[i].main.data() + 128, g.data(), g.size() * 2);   // the reference below too
            std::vector<uint16_t> again(k::kVqRowGroups), g2 = g;
            if (k::vq_live(g2.data(), true, again.data()) != 0 && std::memcmp(again.data(), live.data() + static_cast<size_t>(ex[i]) * k::kVqRowGroups, again.size() * 2)) ++fails;
        }
        std::vector<int32_t> sa, sb;
        std::vector<float> va, vb, ya, yb;
        std::vector<uint16_t> ha, hb;
        run(P, sa, va, ha, ya);
        const uint8_t* dl = up(std::vector<uint8_t>(reinterpret_cast<uint8_t*>(live.data()), reinterpret_cast<uint8_t*>(live.data() + live.size())));
        for (int i = 0; i < pool; ++i)
            CK(k::vq_pack_w1(const_cast<uint8_t*>(table[4 * ex[i]]), reinterpret_cast<const uint16_t*>(dl) + static_cast<size_t>(ex[i]) * k::kVqRowGroups, scratch, nullptr));
        CK(cudaDeviceSynchronize());
        VL.live = reinterpret_cast<const uint16_t*>(dl);
        run(P, sb, vb, hb, yb);
        std::vector<int> at(P);   // the slots of an expert's pairs may come in another order
        for (int sl = 0; sl < P; ++sl) at[sb[sl]] = sl;
        bool same = !std::memcmp(ya.data(), yb.data(), ya.size() * 4);
        for (int sl = 0; sl < P; ++sl) same = same && !std::memcmp(&ha[static_cast<size_t>(sl) * kExpertHidden], &hb[static_cast<size_t>(at[sa[sl]]) * kExpertHidden], kExpertHidden * 2);
        double num = 0, den = 0;
        for (size_t i = 0; i < y0.size(); ++i) num += (ya[i] - y0[i]) * (ya[i] - y0[i]), den += y0[i] * y0[i];
        std::printf("  info dead rows' gains to 0: relative energy of the change in y %.2e\n", num / den);
        std::printf("  %s packed: %.3f of the rows dead, h and y the same bits\n", same ? "ok  " : "FAIL", static_cast<double>(dead) / pool / kExpertHidden);
        fails += !same;
    }
    run(P, spair, v, h, y);
    std::vector<uint16_t> y16(static_cast<size_t>(P) * kLatent);
    CK(cudaMemcpy(y16.data(), dy16, y16.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<int> slot_of(P, -1);
    for (int sl = 0; sl < P; ++sl) slot_of[spair[sl]] = sl;

    auto report = [&](const char* what, bool ok, const char* fmt, double a, double b) {
        std::printf("  %s %-8s ", ok ? "ok  " : "FAIL", what);
        std::printf(fmt, a, b);
        std::printf("\n");
        fails += !ok;
    };

    // reference over every pair of a few experts' sampled pairs: all pairs of pool experts 0, 1 and the last one
    double w1err = 0, w2err = 0, herr = 0;
    long long nonfinite = 0, hbad = 0;
    std::vector<float> row(std::max(kLatent, kExpertHidden));
    for (int pi : {0, 1, pool - 1}) {
        std::vector<int> pairs;
        for (int p = 0; p < P; ++p)
            if (pidx[p] == pi) pairs.push_back(p);
        for (int r = 0; r < kExpertHidden; ++r) {   // w1: rows of W1
            decode_row(w1[pi], C1.data(), C2.data(), r, row.data());
            for (int p : pairs) {
                const uint16_t* xr = &x[static_cast<size_t>(p / kExpertsPerToken) * kLatent];
                double sum = 0, mag = 0;
                for (int c = 0; c < kLatent; ++c) sum += static_cast<double>(row[c]) * h2f(xr[c]), mag += std::fabs(static_cast<double>(row[c]) * h2f(xr[c]));
                const float g = v[static_cast<size_t>(slot_of[p]) * kExpertHidden + r];
                if (!std::isfinite(g)) { ++nonfinite; continue; }
                w1err = std::max(w1err, std::fabs(g - sum) / std::max(mag, 1e-30));
                const float hr = sqrelu(g), hg = h2f(h[static_cast<size_t>(slot_of[p]) * kExpertHidden + r]);
                const double d = std::fabs(static_cast<double>(hg) - hr);
                herr = std::max(herr, d / std::max(static_cast<double>(std::fabs(hr)), 1e-6));
                hbad += d > std::ldexp(std::fabs(hr), -7) + (byvec ? 3.1e-5 : 1e-6);   // the planes' last step is 2^-14
            }
        }
        for (int r = 0; r < kLatent; ++r) {   // w2 on the GPU's h
            decode_row(w2[pi], C1.data(), C2.data(), r, row.data());
            for (int p : pairs) {
                const uint16_t* hr = &h[static_cast<size_t>(slot_of[p]) * kExpertHidden];
                double sum = 0, mag = 0;
                for (int c = 0; c < kExpertHidden; ++c) sum += static_cast<double>(row[c]) * h2f(hr[c]), mag += std::fabs(static_cast<double>(row[c]) * h2f(hr[c]));
                const float g = y[static_cast<size_t>(p) * kLatent + r];
                if (!std::isfinite(g)) { ++nonfinite; continue; }
                w2err = std::max(w2err, std::fabs(g - sum) / std::max(mag, 1e-30));
            }
        }
    }
    report("written", nonfinite == 0, "%.0f values not written (NaN sentinel)%.0s", static_cast<double>(nonfinite), 0);
    report("w1 raw", w1err < 2e-5, "max |gpu - fp64| / sum |w x| = %.3g%.0s", w1err, 0);
    report("h", hbad == 0, "max relative step %.3g, %.0f beyond one bf16 step", herr, static_cast<double>(hbad));
    report("w2", w2err < 2e-5, "max |gpu - fp64| / sum |w h| = %.3g%.0s", w2err, 0);

    long long y16bad = 0;
    for (size_t i = 0; i < y16.size(); ++i) {
        const float r = rbf(y[i]);
        uint32_t u;
        std::memcpy(&u, &r, 4);
        y16bad += y16[i] != static_cast<uint16_t>(u >> 16);
    }
    report("w2 bf16", y16bad == 0, "vq_w2_16 == bf16(vq_w2): %.0f of %.0f differ", static_cast<double>(y16bad), static_cast<double>(y16.size()));

    // The FP8 prompt form (tiled layers): its y against the f16 form's, energy of the difference; E4M3's own rounding of x
    // and h is all it may differ by (a relative step of 2^-4 at most, 3e-4 of the energy per rounding).
    if (k::vq_has8(VL)) {
        std::vector<float> xf(x.size());
        for (size_t i = 0; i < x.size(); ++i) xf[i] = h2f(x[i]);
        float *dxf, *dxu;
        uint8_t *dxq, *dxp, *dh8;
        const size_t h8b = k::vq_pack8_bytes(P, kExpertHidden);
        CK(cudaMalloc(&dxp, k::vq_pack8_bytes(P, kLatent)));
        CK(cudaMalloc(&dxf, xf.size() * 4));
        CK(cudaMalloc(&dxu, rows * 4));
        CK(cudaMalloc(&dxq, xf.size()));
        CK(cudaMalloc(&dh8, h8b));
        CK(cudaMemcpy(dxf, xf.data(), xf.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemsetAsync(dh8, 0xFF, h8b, s));
        CK(cudaMemsetAsync(dy16, 0xFF, y16.size() * 2, s));
        CK(k::moe_group_build(dids, P, G, s));
        CK(k::vq_x8(dxf, G, P, dxq, dxu, dxp, s));
        CK(k::vq_w1_8(VL, G, P, dxp, dxu, dh8, s));
        CK(k::vq_w2_8(VL, G, P, dh8, dy16, s));
        CK(cudaStreamSynchronize(s));
        std::vector<uint16_t> y8(y16.size());
        CK(cudaMemcpy(y8.data(), dy16, y8.size() * 2, cudaMemcpyDeviceToHost));
        double yd = 0, ye = 0;
        for (size_t i = 0; i < y8.size(); ++i) {
            const uint32_t u = static_cast<uint32_t>(y8[i]) << 16;
            float g;
            std::memcpy(&g, &u, 4);
            const double d = std::isfinite(g) ? g - static_cast<double>(y[i]) : 1e9;
            yd += d * d, ye += static_cast<double>(y[i]) * y[i];
        }
        report("fp8", yd < 0.004 * ye, "error energy of y against f16: %.2e%.0s", yd / ye, 0);
    }

    // A1: row 0 alone
    std::vector<int32_t> spair1;
    std::vector<float> v1, y1;
    std::vector<uint16_t> h1;
    run(kExpertsPerToken, spair1, v1, h1, y1);
    long long diff = 0;
    for (int sl = 0; sl < kExpertsPerToken; ++sl) {
        const int p = spair1[sl];
        diff += std::memcmp(&h1[static_cast<size_t>(sl) * kExpertHidden], &h[static_cast<size_t>(slot_of[p]) * kExpertHidden], kExpertHidden * 2) != 0;
        diff += std::memcmp(&y1[static_cast<size_t>(p) * kLatent], &y[static_cast<size_t>(p) * kLatent], kLatent * 4) != 0;
    }
    report("A1", diff == 0, "row 0 alone vs in the batch of %.0f rows: %.0f of 20 (h, y) differ", static_cast<double>(rows), static_cast<double>(diff));
    std::printf("%s: %d failed\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
