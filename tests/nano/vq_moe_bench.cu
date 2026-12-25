// vq_moe_bench.cu - the forms of src/nano/vq_moe.h on synthetic experts, no model and no files: the same bits, their
// speed against a plain read of the same bytes.
//
// usage: nano_vq_bench [--check] [--experts E] [--rows 1,3,8,16] [--groups G] [--reps R] [--res] [--hot] [--tiled]
// --tiled: only the tiled layers of the engine, no other form and no bits (a prompt chunk's many rows, up to 4,096: use
// --experts 512 --groups 1; the pairs' h alone takes 143 KB a row).
// --hot: every expert is expert 0 (its weights stay in L2): the time the kernels need without the memory.
// E experts (default 192) with random indices in device memory, G different groupings (default 16) of the rows' pairs:
// a pass runs w1 and w2 of every grouping, so a pass reads far more than L2 holds. Rows choose 10 distinct experts at
// random, independently (the worst case: real rows share more). --res: every expert has a residual.
//   bits    h and y of the other forms against form 0 on one grouping per row count
//   speed   ms per layer (w1 + w2), weight bytes / s, and the plain read's bytes / s; forms alternate within a
//           repetition (0 1 2 read, then back), medians over the repetitions. --check: the bits only.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "src/nano/dims.h"
#include "src/nano/moe_prompt.h"
#include "src/nano/vq_moe.h"

using namespace fp4::nano;

#define CK(x)                                                                                       \
    do {                                                                                            \
        const cudaError_t e_ = (x);                                                                 \
        if (e_ != cudaSuccess) {                                                                    \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            std::exit(1);                                                                           \
        }                                                                                           \
    } while (0)

// Every thread loads 16 bytes at a time over `len` bytes of each of n matrices; the sum keeps the loads alive.
__global__ void read_kernel(const uint8_t* const* mats, const int* which, int n, size_t len, unsigned* out) {
    const size_t me = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x, step = static_cast<size_t>(gridDim.x) * blockDim.x;
    unsigned a = 0, b = 0, c = 0, d = 0;
    for (int m = 0; m < n; ++m) {
        const uint4* p = reinterpret_cast<const uint4*>(mats[which[m]]);
        for (size_t i = me; i < len / 16; i += step) {
            const uint4 v = __ldg(p + i);
            a ^= v.x, b ^= v.y, c ^= v.z, d ^= v.w;
        }
    }
    if ((a ^ b ^ c ^ d) == 0x9E3779B9u) *out = a;   // practically never, unknown to the compiler
}

namespace {

constexpr int kForms = 3;   // forms 0 and 1, and 2: the layer in the order the loader gives it (without residuals h and y have other bits, nano_vq_moe checks them); kForms: the plain read; then the FP8 form (32 and 64 columns)

constexpr size_t kWeights = 1ull * kLatent * kExpertHidden;
constexpr size_t align128(size_t x) { return (x + 127) / 128 * 128; }
// The payload of a matrix with M rows (vq_gguf.h: header, gains, low12, high1).
constexpr size_t main_bytes(size_t M) { return align128(align128(128 + 2 * M) + kWeights * 3 / 16) + kWeights / 64; }
constexpr size_t kResBytes = 128 + kWeights / 8;

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
    int E = 192, G = 16, reps = 7;
    bool res = false, check = false, hot = false, only = false;
    std::vector<int> rows{1, 3, 8, 16};
    for (int i = 1; i < argc; ++i) {
        const bool more = i + 1 < argc;
        if (!std::strcmp(argv[i], "--res")) res = true;
        else if (!std::strcmp(argv[i], "--check")) check = true;
        else if (!std::strcmp(argv[i], "--hot")) hot = true;
        else if (!std::strcmp(argv[i], "--tiled")) only = true;
        else if (!std::strcmp(argv[i], "--experts") && more) E = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--groups") && more) G = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--reps") && more) reps = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--rows") && more) {
            rows.clear();
            for (const char* p = argv[++i]; *p;) {
                char* end = nullptr;
                rows.push_back(static_cast<int>(std::strtol(p, &end, 10)));
                if (end == p) break;
                p = *end == ',' ? end + 1 : end;
            }
        } else E = 0;
    }
    const int R = rows.empty() ? 0 : *std::max_element(rows.begin(), rows.end());
    if (E < kExpertsPerToken || E > kExperts || G < 1 || reps < 1 || R < 1 || R > (only ? 4096 : 64) || (only && check) || *std::min_element(rows.begin(), rows.end()) < 1) {
        std::fprintf(stderr, "usage: nano_vq_bench [--check] [--experts 10..%d] [--rows 1,3,8,16] [--groups G] [--reps R] [--res] [--hot] [--tiled]\n", kExperts);
        return 2;
    }
    const size_t b1 = main_bytes(kExpertHidden), b2 = main_bytes(kLatent);
    const size_t s1 = (b1 + 255) / 256 * 256, s2 = (b2 + 255) / 256 * 256, sr = res ? (kResBytes + 255) / 256 * 256 : 0;
    const size_t per = s1 + s2 + 2 * sr;
    size_t freeb = 0, totalb = 0;
    CK(cudaMemGetInfo(&freeb, &totalb));
    std::printf("%d experts, %.2f GB of weights%s; %.1f GB free\n", E, E * per / 1e9, res ? " with residuals" : "", freeb / 1e9);

    // random indices: one host matrix set per 8 experts is enough, the addresses differ
    std::mt19937_64 rng(1);
    std::vector<uint8_t> host(8 * per);
    for (size_t i = 0; i + 8 <= host.size(); i += 8) {
        const uint64_t v = rng();
        std::memcpy(&host[i], &v, 8);
    }
    for (int e = 0; e < 8; ++e) {   // gains 1.0
        const uint16_t one = 0x3C00;
        for (int r = 0; r < kExpertHidden; ++r) std::memcpy(&host[e * per + 128 + 2 * r], &one, 2);
        for (int r = 0; r < kLatent; ++r) std::memcpy(&host[e * per + s1 + 128 + 2 * r], &one, 2);
    }
    uint8_t* w = nullptr;
    CK(cudaMalloc(&w, E * per));
    for (int e = 0; e < E; e += 8) CK(cudaMemcpy(w + e * per, host.data(), std::min(8, E - e) * per, cudaMemcpyHostToDevice));
    auto up = [](const void* p, size_t n) {
        void* d = nullptr;
        CK(cudaMalloc(&d, n));
        CK(cudaMemcpy(d, p, n, cudaMemcpyHostToDevice));
        return d;
    };
    std::vector<uint8_t> book(8192 * 8 + 256 * 8);
    for (auto& c : book) c = static_cast<uint8_t>(rng() & 0xB7);   // E4M3 below 2^0, no NaN
    std::vector<const uint8_t*> table(4ull * kExperts, nullptr);
    for (int e = 0; e < E; ++e) {
        table[4 * e] = w + e * per;
        table[4 * e + 1] = w + e * per + s1;
        if (res) table[4 * e + 2] = w + e * per + s1 + s2, table[4 * e + 3] = w + e * per + s1 + s2 + sr;
    }
    if (hot)
        for (int e = 1; e < E; ++e)
            for (int m = 0; m < 4; ++m) table[4 * e + m] = table[m];
    const auto* dtable = static_cast<const uint8_t* const*>(up(table.data(), table.size() * sizeof(void*)));
    const auto* dbook = static_cast<const uint8_t*>(up(book.data(), book.size()));
    const k::VqLayer L{dbook, res ? dbook + 8192 * 8 : nullptr, dtable};

    // the same experts in tile order
    uint8_t *wt = nullptr, *scratch = nullptr;
    CK(cudaMalloc(&wt, E * per));
    CK(cudaMalloc(&scratch, k::kVqTileScratch));
    CK(cudaMemcpy(wt, w, E * per, cudaMemcpyDeviceToDevice));
    for (int e = 0; e < E; ++e) {
        uint8_t* p = wt + e * per;
        CK(k::vq_tile(true, p, res ? p + s1 + s2 : nullptr, scratch, nullptr));
        if (!res) CK(k::vq_by_vector(p + s1, false, scratch, nullptr));
        else CK(k::vq_tile(false, p + s1, p + s1 + s2 + sr, scratch, nullptr));
    }
    CK(cudaDeviceSynchronize());
    for (auto& t : table)
        if (t) t = wt + (t - w);
    const k::VqLayer LT{L.book, L.rbook, static_cast<const uint8_t* const*>(up(table.data(), table.size() * sizeof(void*))), true, !res};
    auto layer = [&](int f) -> const k::VqLayer& { return f == 2 ? LT : L; };
    auto form = [&](int f) { k::vq_set_form(f == 0 ? 0 : 1); };

    const int P = R * kExpertsPerToken;
    std::vector<uint16_t> x(static_cast<size_t>(R) * kLatent);
    for (auto& v : x) v = static_cast<uint16_t>(0x3000 | (rng() & 0x83FF));   // +- 0.125 .. 0.25
    const auto* dx = static_cast<const uint16_t*>(up(x.data(), x.size() * 2));
    uint16_t* dh = nullptr;
    float* dy = nullptr;
    unsigned* dout = nullptr;
    CK(cudaMalloc(&dh, std::max(static_cast<size_t>(P) * kExpertHidden * 2, k::vq_pack8_bytes(P, kExpertHidden))));
    CK(cudaMalloc(&dy, static_cast<size_t>(P) * kLatent * 4));
    CK(cudaMalloc(&dout, 4));
    // the FP8 form's input: the same x
    std::vector<float> xf(x.size());
    for (size_t i = 0; i < x.size(); ++i) xf[i] = (x[i] & 0x8000 ? -1.f : 1.f) * std::ldexp(1.f + (x[i] & 1023) / 1024.f, (x[i] >> 10 & 31) - 15);
    const auto* dxf = static_cast<const float*>(up(xf.data(), xf.size() * 4));
    uint8_t *dxq = nullptr, *dxp = nullptr;
    CK(cudaMalloc(&dxp, k::vq_pack8_bytes(P, kLatent)));
    float* dxu = nullptr;
    CK(cudaMalloc(&dxq, x.size()));
    CK(cudaMalloc(&dxu, static_cast<size_t>(R) * 4));
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    std::vector<k::MoeGroup> grp(G);
    for (auto& g : grp) {
        void* base = nullptr;
        CK(cudaMalloc(&base, k::moe_group_bytes(P)));
        g = k::moe_group(base, P);
    }

    int fails = 0;
    for (const int n : rows) {
        const int np = n * kExpertsPerToken;
        std::vector<int> which;   // the matrices a pass reads, each expert of a grouping once
        std::vector<int> perm(E);
        for (int i = 0; i < E; ++i) perm[i] = i;
        for (int g = 0; g < G; ++g) {
            std::vector<int32_t> ids;
            std::vector<char> seen(E, 0);
            for (int r = 0; r < n; ++r) {
                for (int i = 0; i < kExpertsPerToken; ++i) std::swap(perm[i], perm[i + static_cast<int>(rng() % static_cast<uint64_t>(E - i))]);
                for (int i = 0; i < kExpertsPerToken; ++i) {
                    ids.push_back(perm[i]);
                    if (!seen[perm[i]]) seen[perm[i]] = 1, which.push_back(perm[i]);
                }
            }
            void* dids = up(ids.data(), ids.size() * 4);
            CK(k::moe_group_build(static_cast<const int32_t*>(dids), np, grp[g], s));
            CK(cudaStreamSynchronize(s));
            CK(cudaFree(dids));
        }

        // bits
        std::vector<uint16_t> h0, h(only ? 0 : static_cast<size_t>(np) * kExpertHidden);
        std::vector<float> y0, y(only ? 0 : static_cast<size_t>(np) * kLatent);
        for (int f = 0; f < kForms && !only; ++f) {
            form(f);
            CK(cudaMemsetAsync(dh, 0xFF, h.size() * 2, s));
            CK(cudaMemsetAsync(dy, 0xFF, y.size() * 4, s));
            CK(k::vq_w1(layer(f), grp[0], np, dx, dh, s));
            CK(k::vq_w2(layer(f), grp[0], np, dh, dy, s));
            CK(cudaStreamSynchronize(s));
            CK(cudaMemcpy(h.data(), dh, h.size() * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
            long long bad = 0, nz = 0;
            for (const uint16_t v : h) bad += (v & 0x7C00) == 0x7C00, nz += v != 0;
            for (const float v : y) bad += !std::isfinite(v);
            const bool same = f == 0 || (f == 2 && !res) || (!std::memcmp(h.data(), h0.data(), h.size() * 2) && !std::memcmp(y.data(), y0.data(), y.size() * 4));
            const bool ok = same && bad == 0 && nz > 0;
            std::printf("  %s rows %2d form %d: %s, %lld values not finite, %.0f %% of h non-zero\n", ok ? "ok  " : "FAIL", n, f,
                        f == 0 ? "reference" : same ? "the bits of form 0" : "OTHER BITS", bad, 100.0 * nz / h.size());
            fails += !ok;
            if (f == 0) h0 = h, y0 = y;
        }
        if (check) continue;

        const auto* dw1 = static_cast<const int*>([&] {
            std::vector<int> m;
            for (const int e : which) m.push_back(4 * e);
            return up(m.data(), m.size() * 4);
        }());
        const auto* dw2 = static_cast<const int*>([&] {
            std::vector<int> m;
            for (const int e : which) m.push_back(4 * e + 1);
            return up(m.data(), m.size() * 4);
        }());
        const int nw = static_cast<int>(which.size());
        const double bytes = static_cast<double>(nw) * (b1 + b2 + (res ? 2 * kResBytes : 0)), plain = static_cast<double>(nw) * (b1 + b2);
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        int part = 3;   // 1: w1 alone, 2: w2 alone, 3: both
        auto pass = [&](int f) {   // ms; f kForms: the plain read (main payloads)
            if (f < kForms) form(f);
            CK(cudaEventRecord(e0, s));
            if (f == kForms) {
                read_kernel<<<48 * 4, 256, 0, s>>>(dtable, dw1, nw, b1, dout);
                read_kernel<<<48 * 4, 256, 0, s>>>(dtable, dw2, nw, b2, dout);
                CK(cudaGetLastError());
            } else if (f > kForms) {
                for (int g = 0; g < G; ++g) {
                    if (part & 1) CK(k::vq_x8(dxf, grp[g], np, dxq, dxu, dxp, s));
                    if (part & 1) CK(k::vq_w1_8(LT, grp[g], np, dxp, dxu, reinterpret_cast<uint8_t*>(dh), s));
                    if (part & 2) CK(k::vq_w2_8(LT, grp[g], np, reinterpret_cast<uint8_t*>(dh), reinterpret_cast<uint16_t*>(dy), s));
                }
            } else {
                for (int g = 0; g < G; ++g) {
                    if (part & 1) CK(k::vq_w1(layer(f), grp[g], np, dx, dh, s));
                    if (part & 2) CK(k::vq_w2(layer(f), grp[g], np, dh, dy, s));
                }
            }
            CK(cudaEventRecord(e1, s));
            CK(cudaEventSynchronize(e1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            return static_cast<double>(ms);
        };
        if (only) {
            const auto med = [&](int f) {
                std::vector<double> v;
                for (int r = 0; r <= reps; ++r)
                    if (const double m = pass(f); r) v.push_back(m / G);
                return median(v);
            };
            const double both = med(2), rd = med(kForms);
            part = 1;
            const double w1 = med(2);
            part = 2;
            const double w2 = med(2);
            std::printf("rows %4d: %.1f experts per layer, %.2f pairs each, %.0f MB; %.2f ms per layer (w1 %.2f, w2 %.2f), one plain read %.2f ms; "
                        "the experts of %d such layers alone: %.0f rows/s\n",
                        n, static_cast<double>(nw) / G, static_cast<double>(np) * G / nw, bytes / G / 1e6, both, w1, w2, rd, kMoeLayers, n / (both * kMoeLayers) * 1e3);
            if (k::vq_has8(LT)) {
                const double w2_8 = med(kForms + 1);   // part 2
                part = 1;
                const double w1_8 = med(kForms + 1);
                part = 3;
                const double b8 = med(kForms + 1);
                std::printf("     fp8: %.2f ms per layer (w1 with x %.2f, w2 %.2f), %.2f x f16; %.0f rows/s\n", b8, w1_8, w2_8, both / b8, n / (b8 * kMoeLayers) * 1e3);
            }
            CK(cudaFree(const_cast<int*>(dw1)));
            CK(cudaFree(const_cast<int*>(dw2)));
            continue;
        }
        for (int f = 0; f <= kForms; ++f) pass(f);   // warm
        std::vector<double> t[kForms + 1];
        for (int r = 0; r < reps; ++r)
            for (int i = 0; i < 2 * kForms + 2; ++i) {
                const int f = i <= kForms ? i : 2 * kForms + 1 - i;
                t[f].push_back(pass(f));
            }
        const double rd = median(t[kForms]);
        std::printf("rows %2d: %.1f experts per layer, %.1f MB; plain read %.0f GB/s\n", n, static_cast<double>(nw) / G, bytes / G / 1e6, plain / rd / 1e6);
        for (int f = 0; f < kForms; ++f) {
            const double m = median(t[f]), lo = *std::min_element(t[f].begin(), t[f].end()), hi = *std::max_element(t[f].begin(), t[f].end());
            std::printf("  form %d: %.3f ms per layer (%.3f .. %.3f), %.0f GB/s, %.2f x form 0%s\n", f, m / G, lo / G, hi / G, bytes / m / 1e6,
                        median(t[0]) / m, f == 2 ? " (tiled)" : "");
        }
        for (part = 1; part < 3; ++part) {
            std::vector<double> v[kForms];
            for (int r = 0; r < std::min(reps, 5) + 1; ++r)
                for (int f = 0; f < kForms; ++f) {
                    const double m = pass(f);
                    if (r) v[f].push_back(m);
                }
            std::printf("  w%d alone:", part);
            for (int f = 0; f < kForms; ++f) std::printf(" %.3f", median(v[f]) / G);
            std::printf(" ms (forms 0 ..)\n");
        }
        CK(cudaFree(const_cast<int*>(dw1)));
        CK(cudaFree(const_cast<int*>(dw2)));
    }
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
