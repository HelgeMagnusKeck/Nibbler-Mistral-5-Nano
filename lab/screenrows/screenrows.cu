// screenrows.cu - src/nano levers 93 and 92's lab: the head screen's product (NVFP4 or int4 262,144 x 3,072 in kern/prod's
// fragment order, one K-chain) at 1..264 f16 rows, in forms that keep prod()'s bits for each row alone: prod_rows as
// before (prod() to 32 rows, the 64 x 128 tiles above), prod() with other launch shapes and in 32-row slices, kern/prod's
// tile shapes and a few more tile_core shapes, and the form src/nano's head_screen.cu now picks by row count, for both
// code forms (the same bytes read as int4 levels). Every value of every form is compared with prod() of its code form
// bit for bit before any timing. README.md.
#include "lab/common/lab.h"
#include "src/kern/prod/prod.h"
#include "src/kern/prod/tile_core.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace fp4::kern;

constexpr int kM = 262144, kK = 3072, kS = kK / 64, kQ = kS / 4, kTiles = kM / 16;
constexpr size_t kCodes = size_t(kM) * kK / 2, kScales = size_t(kM) * kK / 16;
constexpr int kMaxRows = 264;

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
void fill(void* p, size_t bytes, uint64_t seed, int mode) {
    fill_kernel<<<48 * 32, 256>>>(static_cast<uint32_t*>(p), bytes / 4, seed, mode);
    CK(cudaGetLastError());
}
// Words of a[0..n) that differ from b (bit patterns), into *out.
__global__ void diff_kernel(const uint32_t* a, const uint32_t* b, size_t n, unsigned long long* out) {
    unsigned long long c = 0;
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) c += a[i] != b[i];
    for (int o = 16; o > 0; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
    if ((threadIdx.x & 31) == 0 && c) atomicAdd(out, c);
}

// ---- host decode of the fragment order (one id's 3,072 values), for the reference's own check
double e4m3_value(uint8_t b) {
    const int E = (b >> 3) & 15, m = b & 7;
    const double v = E == 0 ? m * std::ldexp(1.0, -9) : (8 + m) * std::ldexp(1.0, E - 10);
    return (b & 0x80) ? -v : v;
}
double e2m1_value(int c) {
    static const double t[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    return (c & 8) ? -t[c & 7] : t[c & 7];
}
// value (tile row rho, column k) of a tile's codes (kS x 512 bytes) and scales (kQ x 256 bytes)
double w_nv(const uint8_t* codes, const uint8_t* sc, int rho, int k) {
    const int kk = k & 63, g = rho & 7, up = rho >> 3, hi = kk >= 32, t = (kk & 31) >> 3, s = k >> 6, b = kk >> 4;
    const int lane = 4 * g + t, r = 2 * hi + up, e = kk & 7;
    const uint8_t byte = codes[size_t(s) * 512 + lane * 16 + r * 4 + e / 2];
    const size_t si = size_t((s >> 2) * 16 + g * 2 + (b & 1)) * 16 + (s & 3) * 4 + (b >> 1) + 2 * up;
    return e2m1_value(e & 1 ? byte >> 4 : byte & 15) * e4m3_value(sc[si]);
}
// the same place read as int4 (prod.h WFmt::int4): the word's value e at nibble e / 2 (+ 4 if e is odd), (u - 7.5) s
double w_i4(const uint8_t* codes, const uint8_t* sc, int rho, int k) {
    const int kk = k & 63, g = rho & 7, up = rho >> 3, hi = kk >= 32, t = (kk & 31) >> 3, s = k >> 6, b = kk >> 4;
    const int lane = 4 * g + t, r = 2 * hi + up, e = kk & 7;
    uint32_t word;
    std::memcpy(&word, codes + size_t(s) * 512 + lane * 16 + r * 4, 4);
    const int u = (word >> (4 * ((e >> 1) + 4 * (e & 1)))) & 15;
    const size_t si = size_t((s >> 2) * 16 + g * 2 + (b & 1)) * 16 + (s & 3) * 4 + (b >> 1) + 2 * up;
    return (u - 7.5) * e4m3_value(sc[si]);
}

struct Form {
    const char* name;
    int lo, hi;                                  // row counts it runs
    std::function<cudaError_t(int n, float* y)> run;
    bool i4 = false;                             // reads the codes as int4 (compared with int4's prod())
};

// Other tile shapes than prod_rows_tiles' three: prod.cu's dense NVFP4 tile policy (m-tiles in groups of about 6 MB
// of weights, the m-tile fastest), tile_core's Cfg as a template, and the CTAs per SM.
struct LabTile {
    const uint8_t* w;
    const uint8_t* s;
    float scale2;
    const uint16_t* x;
    float* y;
    int n;
    int bm16, bn, mt, gm;
    int ntn = 0;
    __device__ int jobs() {
        ntn = (n + bn - 1) / bn;
        return mt * ntn;
    }
    __device__ tilecore::Job job(int i) const {
        const int grp = i / (gm * ntn), m0 = grp * gm, gs = min(gm, mt - m0), l = i - grp * gm * ntn;
        return {(m0 + l % gs) * bm16, (l / gs) * bn, 0};
    }
    __device__ bool m16_valid(const tilecore::Job&, int m16) const { return m16 * 16 < kM; }
    __device__ prodcore::TileRef tile(const tilecore::Job&, int m16) const { return prodcore::tile_nvfp4(w, s, kK, m16); }
    __device__ const uint16_t* xrow(const tilecore::Job&, int col) const { return col < n ? x + size_t(col) * kK : nullptr; }
    __device__ void store(const tilecore::Job&, int m16, int col, int r, float a, float b) const {
        if (col >= n) return;
        float* yc = y + size_t(col) * kM + m16 * 16 + r;
        yc[0] = a * scale2, yc[8] = b * scale2;
    }
};
template <int WM, int WN, int MI, int NI, int ST, int PER = 1>
cudaError_t lab_tiles(const ProdMatrix& m, const uint16_t* x, float* y, int n) {
    using G = tilecore::Cfg<prodcore::kNVFP4, 1, WM, WN, MI, NI, ST, PER>;
    const int mt = kM / G::BM, ntn = (n + G::BN - 1) / G::BN;
    const int gm = std::max(1, std::min(mt, static_cast<int>(6.0e6 / (double(G::BM) * kK * 0.5625))));
    LabTile p{static_cast<const uint8_t*>(m.w), static_cast<const uint8_t*>(m.s), m.scale2, x, y, n, G::M16, G::BN, mt, gm};
    return tilecore::launch<G>(p, kK, std::min(mt * ntn, 48 * PER), nullptr, false);
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<int> rows = {16, 24, 32, 33, 40, 48, 56, 64, 72, 96, 128, 160, 192, 264};
    if (argc > 1) {
        rows.clear();
        for (const char* p = argv[1]; *p;) {
            rows.push_back(std::atoi(p));
            while (*p && *p != ',') ++p;
            if (*p == ',') ++p;
        }
    }
    const int reps = argc > 2 ? std::atoi(argv[2]) : 10;
    const std::string only = argc > 3 ? argv[3] : "";
    const float scale2 = 1.0f / 3.0f;
    uint8_t *codes, *sc;
    uint16_t* x;
    float *y, *yref, *yref4;
    unsigned* scratch;
    unsigned long long* ndiff;
    CK(cudaMalloc(&codes, kCodes));
    CK(cudaMalloc(&sc, kScales));
    CK(cudaMalloc(&x, size_t(kMaxRows) * kK * 2));
    CK(cudaMalloc(&y, size_t(kMaxRows) * kM * 4));
    CK(cudaMalloc(&yref, size_t(kMaxRows) * kM * 4));
    CK(cudaMalloc(&yref4, size_t(kMaxRows) * kM * 4));
    CK(cudaMalloc(&scratch, 64));
    CK(cudaMalloc(&ndiff, 8));
    fill(codes, kCodes, 1, 0);
    fill(sc, kScales, 2, 1);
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
    const ProdMatrix m{WFmt::nvfp4, kM, kK, prod_chains(WFmt::nvfp4, kM, kK), codes, sc, scale2};
    const ProdMatrix m4{WFmt::int4, kM, kK, prod_chains(WFmt::int4, kM, kK), codes, sc, scale2};
    std::printf("screen %d x %d NVFP4 / int4 %.1f MB, K-plan chains %d / %d\n", kM, kK, (kCodes + kScales) / 1e6, m.chains, m4.chains);
    if (m.chains != 1 || m4.chains != 1) return std::printf("FAIL: the screen's K-plan should be one chain\n"), 1;

    // the reference: prod() (its default launch) in 32-row slices, each row's bits as alone (A1)
    auto ref_of = [&](const ProdMatrix& mm, int n, float* out) -> cudaError_t {
        for (int r0 = 0; r0 < n; r0 += 32) {
            const cudaError_t e = prod(mm, XFmt::x16, x + size_t(r0) * kK, kK, out + size_t(r0) * kM, kM, std::min(32, n - r0), nullptr,
                                       nullptr, false);
            if (e != cudaSuccess) return e;
        }
        return cudaSuccess;
    };
    auto ref = [&](int n, float* out) { return ref_of(m, n, out); };
    // src/nano head_screen.cu k::screen_product's choice by row count (the same calls; keep the two in step)
    auto chosen_of = [&](const ProdMatrix& mm, int n, float* o) -> cudaError_t {
        if (n <= 16) return prod_rows(mm, XFmt::x16, x, kK, o, kM, n, nullptr, nullptr, false);
        if (n <= 32) return prod(mm, XFmt::x16, x, kK, o, kM, n, nullptr, nullptr, false, ProdLaunch{0, 0, 4});
        const int shape = n <= 64 ? 2 : n <= 96 ? 4 : n <= 128 ? 5 : 4;
        return prod_rows_tiles(mm, x, kK, o, kM, n, nullptr, nullptr, false, ProdTileLaunch{shape});
    };
    auto chosen = [&](int n, float* o) { return chosen_of(m, n, o); };
    // Runs 1-3 (README) also had the staged rows kernel of the Qwen engine's kern/prod (rows_core.cuh, the rows through
    // shared memory once per CTA and K step; a copy, not kept here): equal to the 128 x 64 tiles at 33-64 rows, slower
    // above, also in 64- or 128-row slices. Run 2 had 128 x 64 tiles with 5 stages, with 3 stages and 2 CTAs per SM, as
    // 8 x 1 warps of 16 x 64, and 64 x 64 tiles with 2 CTAs per SM: none faster than the 128 x 64 tiles anywhere.
    std::vector<Form> forms = {
        {"today prod_rows", 1, 1 << 20, [&](int n, float* o) { return prod_rows(m, XFmt::x16, x, kK, o, kM, n, nullptr, nullptr, false); }},
        {"head_screen.cu's choice", 1, 1 << 20, chosen},
        {"prod G4", 9, 32, [&](int n, float* o) { return prod(m, XFmt::x16, x, kK, o, kM, n, nullptr, nullptr, false, ProdLaunch{0, 0, 4}); }},
        {"prod G4 8 warps", 9, 32, [&](int n, float* o) { return prod(m, XFmt::x16, x, kK, o, kM, n, nullptr, nullptr, false, ProdLaunch{8, 0, 4}); }},
        {"prod G8 8 warps", 17, 32, [&](int n, float* o) { return prod(m, XFmt::x16, x, kK, o, kM, n, nullptr, nullptr, false, ProdLaunch{8, 0, 8}); }},
        {"prod 32-row slices", 33, 1 << 20, [&](int n, float* o) { return ref(n, o); }},
        {"tiles 64x128 (shape 1)", 33, 1 << 20, [&](int n, float* o) { return prod_rows_tiles(m, x, kK, o, kM, n, nullptr, nullptr, false, {1}); }},
        {"tiles 128x64 (shape 2)", 33, 1 << 20, [&](int n, float* o) { return prod_rows_tiles(m, x, kK, o, kM, n, nullptr, nullptr, false, {2}); }},
        {"tiles 128x128 (shape 3)", 33, 1 << 20, [&](int n, float* o) { return prod_rows_tiles(m, x, kK, o, kM, n, nullptr, nullptr, false, {3}); }},
        {"tiles 256x96 (shape 4)", 33, 1 << 20, [&](int n, float* o) { return prod_rows_tiles(m, x, kK, o, kM, n, nullptr, nullptr, false, {4}); }},
        {"tiles 256x128 (shape 5)", 33, 1 << 20, [&](int n, float* o) { return prod_rows_tiles(m, x, kK, o, kM, n, nullptr, nullptr, false, {5}); }},
        {"T 256x64 4x2", 33, 1 << 20, [&](int n, float* o) { return lab_tiles<4, 2, 4, 4, 4>(m, x, o, n); }},
        {"T 128x96 4x2", 65, 1 << 20, [&](int n, float* o) { return lab_tiles<4, 2, 2, 6, 4>(m, x, o, n); }},
        {"T 128x128 4x2", 65, 1 << 20, [&](int n, float* o) { return lab_tiles<4, 2, 2, 8, 4>(m, x, o, n); }},
        // lever 92: the same bytes as int4 levels, in the engine's forms and prod_rows' own
        {"int4 choice", 1, 1 << 20, [&](int n, float* o) { return chosen_of(m4, n, o); }, true},
        {"int4 prod_rows", 1, 1 << 20, [&](int n, float* o) { return prod_rows(m4, XFmt::x16, x, kK, o, kM, n, nullptr, nullptr, false); }, true},
        {"int4 prod G8", 1, 32, [&](int n, float* o) { return prod(m4, XFmt::x16, x, kK, o, kM, n, nullptr, nullptr, false, ProdLaunch{0, 0, 8}); }, true},
        {"int4 tiles 64x128 (shape 1)", 33, 1 << 20, [&](int n, float* o) { return prod_rows_tiles(m4, x, kK, o, kM, n, nullptr, nullptr, false, {1}); }, true},
        {"int4 tiles 128x128 (shape 3)", 33, 1 << 20, [&](int n, float* o) { return prod_rows_tiles(m4, x, kK, o, kM, n, nullptr, nullptr, false, {3}); }, true},
    };

    // forms named by the third argument (comma-separated parts of their names; today's always), all without it
    auto picked = [&](const std::string& name) {
        if (only.empty() || name == "today prod_rows") return true;
        for (size_t a = 0; a <= only.size();) {
            const size_t b = std::min(only.find(',', a), only.size());
            if (b > a && name.find(only.substr(a, b - a)) != std::string::npos) return true;
            a = b + 1;
        }
        return false;
    };

    // ---- correctness: the reference against a host sum on a few ids, then every form against the reference
    int fails = 0;
    long long checked = 0;
    for (int i4 = 0; i4 < 2; ++i4) {
        CK(ref_of(i4 ? m4 : m, 8, yref));
        std::vector<float> hy(size_t(8) * kM);
        CK(cudaMemcpy(hy.data(), yref, hy.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<uint8_t> hc(size_t(kS) * 512), hs(size_t(kQ) * 256);
        for (int tile : {0, 7777, kTiles - 1}) {
            CK(cudaMemcpy(hc.data(), codes + size_t(tile) * kS * 512, hc.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hs.data(), sc + size_t(tile) * kQ * 256, hs.size(), cudaMemcpyDeviceToHost));
            for (int rho = 0; rho < 16; ++rho)
                for (int c = 0; c < 8; ++c) {
                    double sum = 0, mag = 0;
                    for (int k = 0; k < kK; ++k) {
                        const double w = i4 ? w_i4(hc.data(), hs.data(), rho, k) : w_nv(hc.data(), hs.data(), rho, k);
                        const double v = w * xd[size_t(c) * kK + k];
                        sum += v, mag += std::fabs(v);
                    }
                    const double got = hy[size_t(c) * kM + tile * 16 + rho], want = sum * scale2, tol = 4e-5 * mag * scale2;
                    if (!(std::fabs(got - want) <= tol)) {
                        if (fails < 8)
                            std::printf("MISMATCH %s reference tile %d id %d col %d: %.9g vs host %.9g\n", i4 ? "int4" : "NVFP4", tile, rho, c, got, want);
                        ++fails;
                    }
                    ++checked;
                }
        }
    }
    for (int n : rows) {
        CK(ref(n, yref));
        CK(ref_of(m4, n, yref4));
        for (const Form& f : forms) {
            if (n < f.lo || n > f.hi || !picked(f.name)) continue;
            CK(cudaMemset(y, 0xFF, size_t(n) * kM * 4));
            CK(f.run(n, y));
            CK(cudaMemset(ndiff, 0, 8));
            diff_kernel<<<48 * 16, 256>>>(reinterpret_cast<const uint32_t*>(y), reinterpret_cast<const uint32_t*>(f.i4 ? yref4 : yref),
                                          size_t(n) * kM, ndiff);
            CK(cudaGetLastError());
            unsigned long long d = 0;
            CK(cudaMemcpy(&d, ndiff, 8, cudaMemcpyDeviceToHost));
            checked += static_cast<long long>(n) * kM;
            if (d)
                std::printf("MISMATCH %s at %d rows: %llu of %lld values differ from prod() of its code form\n", f.name, n, d,
                            static_cast<long long>(n) * kM), ++fails;
        }
    }
    std::printf("CHECK %lld values: %s\n", checked, fails ? "FAIL" : "ok (every form gives prod()'s bits)");
    if (fails) return 1;

    // ---- speed
    lab::raw_read(codes, kCodes, scratch, reps);
    const double bytes = double(kCodes + kScales);
    for (int n : rows)
        for (const Form& f : forms) {
            if (n < f.lo || n > f.hi) continue;
            if (!picked(f.name)) continue;
            char name[96];
            std::snprintf(name, sizeof name, "%s n=%d", f.name, n);
            lab::report(name, bytes, lab::time_gpu([&] { CK(f.run(n, y)); }, reps));
        }
    return 0;
}
