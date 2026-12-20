// kernels_test.cpp - the vision tower's own kernels one at a time against float64 on the host, with random data
// (no checkpoint needed): float32 -> BF16, LayerNorm, the merger's GELU, the products (gemm.cu) with the form of
// their GELU epilogue, the position resample with the rotary table, the rotation in place, and attention over
// segments of odd lengths.
// The whole-tower test cannot see a GELU form or a small rotary slip (both stay below its noise); this one can.
//
// usage: vision_kernels        (through tools\gpu.ps1; prints every check, exit 0 when all pass)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "src/gpu/gpu.h"
#include "src/gpu/stream.h"
#include "src/vision/kernels.h"

using namespace fp4;
using namespace fp4::vision;
using kern::bf16_t;

namespace {

int failures = 0;

void verdict(bool ok, const char* fmt, auto... args) {
    std::printf("  ");
    std::printf(fmt, args...);
    std::printf("  %s\n", ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}

#define CK(expr)                                                                                     \
    do {                                                                                             \
        const cudaError_t e_ = (expr);                                                               \
        if (e_ != cudaSuccess) {                                                                     \
            std::printf("FAIL: %s: %s\n", #expr, cudaGetErrorString(e_));                            \
            std::exit(1);                                                                            \
        }                                                                                            \
    } while (0)

float bf(bf16_t u) {
    const uint32_t w = static_cast<uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &w, 4);
    return f;
}
bf16_t to_bf(float f) {   // round to nearest even, as __float2bfloat16_rn (no NaN inputs here)
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<bf16_t>(u >> 16);
}
// One BF16 step at the magnitude of x: a correctly rounded result lies within half of it.
double ulp_bf(double x) {
    int e = 0;
    std::frexp(std::max(std::fabs(x), 1e-38), &e);
    return std::ldexp(1.0, e - 8);
}

template <class T>
struct Dev {
    T* p = nullptr;
    explicit Dev(size_t n) { CK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T))); }
    ~Dev() { cudaFree(p); }
    void put(const std::vector<T>& h) { CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    void get(std::vector<T>& h) const { CK(cudaMemcpy(h.data(), p, h.size() * sizeof(T), cudaMemcpyDeviceToHost)); }
};

void test_to_bf16(cudaStream_t s, std::mt19937& rng) {
    std::vector<float> x(1 << 16);
    std::normal_distribution<float> nd(0.f, 3.f);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = nd(rng);
        if (i % 8 == 0) {   // exact halfway cases: the low 16 bits are 0x8000
            uint32_t u;
            std::memcpy(&u, &x[i], 4);
            u = (u & 0xffff0000u) | 0x8000u;
            std::memcpy(&x[i], &u, 4);
        }
    }
    Dev<float> dx(x.size());
    Dev<bf16_t> dy(x.size());
    dx.put(x);
    CK(kern::to_bf16(dx.p, dy.p, x.size(), s));
    CK(cudaStreamSynchronize(s));
    std::vector<bf16_t> y(x.size());
    dy.get(y);
    size_t bad = 0;
    for (size_t i = 0; i < x.size(); ++i) bad += y[i] != to_bf(x[i]);
    verdict(bad == 0, "to_bf16: %zu values (1 in 8 exactly halfway), %zu differ from round-to-nearest-even", x.size(),
            bad);
}

void test_layer_norm(cudaStream_t s, std::mt19937& rng) {
    // Rows with large means and very different spreads: the two-pass variance must not cancel.
    const int rows = 777;
    std::vector<float> x(static_cast<size_t>(rows) * kHidden), w(kHidden), b(kHidden);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(-1.f, 1.f);
    for (int c = 0; c < kHidden; ++c) w[c] = 1.f + 0.5f * ud(rng), b[c] = 0.2f * ud(rng);
    for (int r = 0; r < rows; ++r) {
        const float mean = 300.f * ud(rng), spread = std::pow(10.f, 3.f * ud(rng));   // 1e-3 .. 1e3
        for (int c = 0; c < kHidden; ++c) x[static_cast<size_t>(r) * kHidden + c] = mean + spread * nd(rng);
    }
    Dev<float> dx(x.size()), dw(kHidden), db(kHidden);
    Dev<bf16_t> dy(x.size());
    dx.put(x), dw.put(w), db.put(b);
    CK(kern::layer_norm(dx.p, dw.p, db.p, dy.p, rows, s));
    CK(cudaStreamSynchronize(s));
    std::vector<bf16_t> y(x.size());
    dy.get(y);
    double worst = 0;   // in BF16 steps
    size_t beyond_half = 0;
    for (int r = 0; r < rows; ++r) {
        const float* xr = &x[static_cast<size_t>(r) * kHidden];
        double mean = 0, var = 0;
        for (int c = 0; c < kHidden; ++c) mean += xr[c];
        mean /= kHidden;
        for (int c = 0; c < kHidden; ++c) var += (xr[c] - mean) * (xr[c] - mean);
        const double rstd = 1.0 / std::sqrt(var / kHidden + 1e-6);
        for (int c = 0; c < kHidden; ++c) {
            const double ref = (xr[c] - mean) * rstd * w[c] + b[c];
            const double e = std::fabs(bf(y[static_cast<size_t>(r) * kHidden + c]) - ref) / ulp_bf(ref);
            worst = std::max(worst, e);
            beyond_half += e > 0.5 + 1e-3;
        }
    }
    verdict(worst <= 1.0, "layer_norm: %d rows (means up to 300, spreads 1e-3 .. 1e3), worst %.3f BF16 steps from "
            "float64, %zu of %zu not the nearest BF16", rows, worst, beyond_half, x.size());
}

double gelu_tanh_ref(double x) { return 0.5 * x * (1 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x))); }
double gelu_erf_ref(double x) { return 0.5 * x * (1 + std::erf(x / std::sqrt(2.0))); }

// Every finite BF16 value with |x| <= 12, padded to a multiple of 64.
std::vector<bf16_t> gelu_inputs() {
    std::vector<bf16_t> v;
    for (uint32_t u = 0; u < 65536; ++u) {
        const float f = bf(static_cast<bf16_t>(u));
        if (std::isfinite(f) && std::fabs(f) <= 12.f) v.push_back(static_cast<bf16_t>(u));
    }
    while (v.size() % 64) v.push_back(0);
    return v;
}

// Of the inputs in [-3.5, -1.5] (float32 is still exact enough there) where the nearest BF16 values of the two forms
// differ, how many outputs are the nearest BF16 of each form.
void form_votes(const std::vector<bf16_t>& in, const std::vector<bf16_t>& out, int& tanh_votes, int& erf_votes,
                int& cases) {
    tanh_votes = erf_votes = cases = 0;
    for (size_t i = 0; i < in.size(); ++i) {
        const double x = bf(in[i]);
        if (x < -3.5 || x > -1.5) continue;
        const bf16_t t = to_bf(static_cast<float>(gelu_tanh_ref(x))), e = to_bf(static_cast<float>(gelu_erf_ref(x)));
        if (t == e) continue;
        ++cases;
        tanh_votes += out[i] == t;
        erf_votes += out[i] == e;
    }
}

void test_gelu_erf(cudaStream_t s) {
    const std::vector<bf16_t> in = gelu_inputs();
    Dev<bf16_t> d(in.size());
    d.put(in);
    CK(kern::gelu_erf(d.p, in.size(), s));
    CK(cudaStreamSynchronize(s));
    std::vector<bf16_t> out(in.size());
    d.get(out);
    double worst = 0;
    for (size_t i = 0; i < in.size(); ++i) {
        const double x = bf(in[i]), ref = gelu_erf_ref(x);
        // float32 sums 1 + erf near -1 for x < -3, as PyTorch does: allow its few 1e-7 absolute.
        worst = std::max(worst, std::fabs(bf(out[i]) - ref) / (ulp_bf(ref) + 4e-7 * std::fabs(x)));
    }
    int tv, ev, cases;
    form_votes(in, out, tv, ev, cases);
    verdict(worst <= 1.0 && cases > 20 && ev >= 0.75 * cases && tv <= 0.05 * cases,
            "gelu_erf (merger): %zu BF16 inputs |x| <= 12, worst %.3f BF16 steps from float64; of %d inputs where the "
            "forms round apart, %d match erf, %d match tanh", in.size(), worst, cases, ev, tv);
}

// The tower's fc1 epilogue: y = gelu(x . I + 0) on the same inputs, BF16 out. The block MLP needs the tanh form
// (spec 18 section 4.4).
void test_gemm_gelu(cudaStream_t s) {
    const std::vector<bf16_t> in = gelu_inputs();
    const int k = 64, m = 64, n = static_cast<int>(in.size()) / k;
    std::vector<bf16_t> eye(static_cast<size_t>(m) * k, 0), bias(m, 0), out(in.size());
    for (int i = 0; i < m; ++i) eye[static_cast<size_t>(i) * k + i] = to_bf(1.f);
    Dev<bf16_t> dx(in.size()), dw(eye.size()), db(bias.size()), dy(in.size());
    dx.put(in), dw.put(eye), db.put(bias);
    CK(kern::gemm(dx.p, n, k, dw.p, m, db.p, dy.p, kern::GemmOut::bf16_gelu, s));
    CK(cudaStreamSynchronize(s));
    dy.get(out);
    int tv, ev, cases;
    form_votes(in, out, tv, ev, cases);
    double worst_t = 0;
    for (size_t i = 0; i < in.size(); ++i) {
        const double x = bf(in[i]), ref = gelu_tanh_ref(x);
        worst_t = std::max(worst_t, std::fabs(bf(out[i]) - ref) / (ulp_bf(ref) + 4e-7 * std::fabs(x)));
    }
    verdict(worst_t <= 1.0 && cases > 20 && tv >= 0.75 * cases && ev <= 0.05 * cases,
            "gemm GELU epilogue: worst %.3f BF16 steps from the tanh form; of %d inputs where the forms round apart, "
            "%d match tanh, %d match erf", worst_t, cases, tv, ev);
}

// The products of the tower, every call site's k x m, against float64 for n = 1, 17, 1000 and 4096 rows (tile
// edges in rows, columns and K), each in all four output forms. Rows past n must stay untouched. A float32 result may
// be off by its float32 sums: at most 2^-17 of the sum of the magnitudes of its terms (bias and old y included); a
// BF16 result by that plus half a BF16 step (rounding), the GELU form by twice that plus its 4e-7 |x|.
void test_gemm(cudaStream_t s, std::mt19937& rng) {
    struct Shape {
        const char* name;
        int k, m;
    } shapes[] = {{"patch embed", kRow, kHidden},  {"qkv", kHidden, 3 * kHidden},
                  {"proj", kHidden, kHidden},      {"fc1", kHidden, kInter},
                  {"fc2", kInter, kHidden},        {"merger fc1", kMergedWidth, kMergedWidth},
                  {"merger fc2", kMergedWidth, kOut}};
    const int ns[] = {1, 17, 1000, 4096};
    int failed = 0;
    constexpr int kMaxN = 4096;
    const kern::GemmOut forms[] = {kern::GemmOut::bf16, kern::GemmOut::bf16_gelu, kern::GemmOut::f32,
                                   kern::GemmOut::f32_add};
    const char* form_names[] = {"bf16", "bf16+gelu", "f32", "f32 +="};
    std::normal_distribution<float> nd(0.f, 1.f);
    for (const Shape& sh : shapes) {
        const int k = sh.k, m = sh.m;
        const float wscale = 1.f / std::sqrt(static_cast<float>(k));
        std::vector<bf16_t> x(static_cast<size_t>(kMaxN) * k), w(static_cast<size_t>(m) * k), bias_b(m);
        std::vector<float> bias_f(m), y0(static_cast<size_t>(kMaxN + 1) * m);
        for (bf16_t& v : x) v = to_bf(nd(rng));
        for (bf16_t& v : w) v = to_bf(nd(rng) * wscale);
        for (int c = 0; c < m; ++c) bias_f[c] = 0.5f * nd(rng), bias_b[c] = to_bf(0.5f * nd(rng));
        for (float& v : y0) v = 2.f * nd(rng);
        std::vector<float> xf(x.size()), wf(w.size());
        for (size_t i = 0; i < x.size(); ++i) xf[i] = bf(x[i]);
        for (size_t i = 0; i < w.size(); ++i) wf[i] = bf(w[i]);
        Dev<bf16_t> dx(x.size()), dw(w.size()), dbb(m);
        Dev<float> dbf(m), dy(y0.size());   // y with one canary row past the largest n
        dx.put(x), dw.put(w), dbb.put(bias_b), dbf.put(bias_f);

        // float64 dot products and sums of |terms| of the rows checked: all for small n, else 40 spread over the
        // rows (the first and last 8, and both sides of the 128-row tile edges).
        std::vector<std::vector<int>> checked(std::size(ns));
        std::vector<int> all_rows;
        for (size_t ni = 0; ni < std::size(ns); ++ni) {
            const int n = ns[ni];
            std::vector<int>& rs = checked[ni];
            if (n <= 17) {
                for (int r = 0; r < n; ++r) rs.push_back(r);
            } else {
                for (int r = 0; r < 8; ++r) rs.push_back(r), rs.push_back(n - 1 - r);
                for (int i = 0; i < 24; ++i) {
                    const int edge = static_cast<int>((static_cast<int64_t>(i) * (n - 128) / 24) / 128 * 128 + 128);
                    rs.push_back(std::min(edge - (i & 1), n - 1));
                }
            }
            std::sort(rs.begin(), rs.end());
            rs.erase(std::unique(rs.begin(), rs.end()), rs.end());
            all_rows.insert(all_rows.end(), rs.begin(), rs.end());
        }
        std::sort(all_rows.begin(), all_rows.end());
        all_rows.erase(std::unique(all_rows.begin(), all_rows.end()), all_rows.end());
        std::vector<double> dot(all_rows.size() * m), mag(all_rows.size() * m);
        for (size_t ri = 0; ri < all_rows.size(); ++ri) {
            const float* xr = &xf[static_cast<size_t>(all_rows[ri]) * k];
            for (int c = 0; c < m; ++c) {
                const float* wr = &wf[static_cast<size_t>(c) * k];
                double d = 0, a = 0;
                for (int e = 0; e < k; ++e) {
                    const double t = static_cast<double>(xr[e]) * wr[e];
                    d += t, a += std::fabs(t);
                }
                dot[ri * m + c] = d, mag[ri * m + c] = a;
            }
        }

        std::vector<float> got_f(y0.size());
        std::vector<bf16_t> got_b(y0.size());
        for (size_t ni = 0; ni < std::size(ns); ++ni) {
            const int n = ns[ni];
            for (size_t fi = 0; fi < std::size(forms); ++fi) {
                const kern::GemmOut form = forms[fi];
                const bool is_f32 = form == kern::GemmOut::f32 || form == kern::GemmOut::f32_add;
                // Start values: y0 for +=; the canary row n holds y0's values as well (BF16 forms: their low halves).
                dy.put(y0);
                CK(kern::gemm(dx.p, n, k, dw.p, m, is_f32 ? static_cast<const void*>(dbf.p) : dbb.p, dy.p, form, s));
                CK(cudaStreamSynchronize(s));
                CK(cudaMemcpy(got_f.data(), dy.p, got_f.size() * 4, cudaMemcpyDeviceToHost));
                std::memcpy(got_b.data(), got_f.data(), got_b.size() * 2);
                // Untouched: everything after the n rows y holds in this form.
                const size_t used = static_cast<size_t>(n) * m;
                size_t touched = 0;
                if (is_f32) {
                    for (size_t i = used; i < y0.size(); ++i) touched += std::memcmp(&got_f[i], &y0[i], 4) != 0;
                } else {
                    const auto* y0b = reinterpret_cast<const bf16_t*>(y0.data());
                    for (size_t i = used; i < used + m; ++i) touched += got_b[i] != y0b[i];
                }
                double worst = 0;   // error / allowed
                size_t not_nearest = 0, count = 0;
                for (int r : checked[ni]) {
                    const size_t ri = std::lower_bound(all_rows.begin(), all_rows.end(), r) - all_rows.begin();
                    for (int c = 0; c < m; ++c) {
                        const size_t at = static_cast<size_t>(r) * m + c;
                        const double d = dot[ri * m + c];
                        double magn = mag[ri * m + c], ref, g, allowed;
                        if (is_f32) {
                            ref = d + bias_f[c];
                            magn += std::fabs(bias_f[c]);
                            if (form == kern::GemmOut::f32_add) ref += y0[at], magn += std::fabs(y0[at]);
                            g = got_f[at];
                            allowed = std::ldexp(magn, -17);
                        } else {
                            const double v = d + bf(bias_b[c]);
                            magn += std::fabs(bf(bias_b[c]));
                            ref = form == kern::GemmOut::bf16_gelu ? gelu_tanh_ref(v) : v;
                            g = bf(got_b[at]);
                            allowed = 0.5 * ulp_bf(ref) + std::ldexp(magn, form == kern::GemmOut::bf16_gelu ? -16 : -17) +
                                      (form == kern::GemmOut::bf16_gelu ? 4e-7 * std::fabs(v) : 0.0);
                            not_nearest += got_b[at] != to_bf(static_cast<float>(ref));
                        }
                        worst = std::max(worst, std::fabs(g - ref) / allowed);
                        ++count;
                    }
                }
                const bool ok = worst <= 1.0 && touched == 0;
                if (!ok || n == 4096)
                    std::printf("    %-11s k %4d m %4d  n %4d  %-9s: %7zu values, worst %.3f of the bound, %zu not the "
                                "nearest BF16, %zu past n changed  %s\n",
                                sh.name, k, m, n, form_names[fi], count, worst, not_nearest, touched, ok ? "ok" : "FAIL");
                failed += !ok;
            }
        }
    }
    verdict(failed == 0, "gemm: 7 product shapes x n = 1, 17, 1000, 4096 x 4 output forms against float64 "
            "(rows past n untouched); %d of 112 failed", failed);
}

// Host model of the kernel's position arithmetic (float32 like PyTorch, spec 4.2); sums in float64.
void axis_taps(int index, int size, int& t0, int& t1, float& w0, float& w1) {
    const float src = static_cast<float>(index * (kSide - 1)) / static_cast<float>(size > 1 ? size - 1 : 1);
    const float fl = std::floor(src);
    const float frac = src - fl;
    const int i0 = static_cast<int>(fl);
    t0 = std::min(i0, kSide - 1);
    t1 = std::min(i0 + 1, kSide - 1);
    w0 = std::max(1.f - std::fabs(frac), 0.f);
    w1 = std::max(1.f - std::fabs(frac - 1.f), 0.f);
}

void test_pos_rope(cudaStream_t s, std::mt19937& rng) {
    const kern::ImageDesc shapes[] = {{0, 1, 16, 16}, {0, 2, 8, 12}, {0, 1, 100, 62}, {0, 1, 2, 2}, {0, 3, 2, 200},
                                      {0, 1, 48, 48}};
    std::vector<kern::ImageDesc> images;
    int rows = 0;
    for (kern::ImageDesc d : shapes) {
        d.start = rows;
        images.push_back(d);
        rows += d.t * d.h * d.w;
    }
    std::vector<bf16_t> table(static_cast<size_t>(kSide) * kSide * kHidden);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (bf16_t& v : table) v = to_bf(nd(rng));
    std::vector<float> h(static_cast<size_t>(rows) * kHidden);
    for (float& v : h) v = nd(rng);
    kern::RopeFreqs freqs{};
    for (int j = 0; j < kRopePairs / 2; ++j)
        freqs.f[j] = static_cast<float>(std::pow(10000.0, -2.0 * j / static_cast<double>(kRopePairs)));

    Dev<kern::ImageDesc> dimg(images.size());
    Dev<bf16_t> dtab(table.size());
    Dev<float> dh(h.size());
    Dev<float2> drope(static_cast<size_t>(rows) * kRopePairs);
    dimg.put(images), dtab.put(table), dh.put(h);
    CK(kern::pos_and_rope(dimg.p, static_cast<int>(images.size()), rows, dtab.p, dh.p, drope.p, freqs, s));
    CK(cudaStreamSynchronize(s));
    std::vector<float> got(h.size());
    std::vector<float2> rope(static_cast<size_t>(rows) * kRopePairs);
    dh.get(got), drope.get(rope);

    double worst_h = 0, worst_rope = 0;
    int bad_rows = 0;
    for (const kern::ImageDesc& im : images) {
        for (int r = 0; r < im.t * im.h * im.w; ++r) {
            // Row order (t, bh, bw, ih, iw), spec 1.1.
            const int within = r % (im.h * im.w), q = within / 4, bw = im.w / 2;
            const int row = (q / bw) * 2 + (within / 2) % 2, col = (q % bw) * 2 + within % 2;
            int y0, y1, x0, x1;
            float wy0, wy1, wx0, wx1;
            axis_taps(row, im.h, y0, y1, wy0, wy1);
            axis_taps(col, im.w, x0, x1, wx0, wx1);
            const size_t g = static_cast<size_t>(im.start + r);
            double row_err = 0;
            for (int c = 0; c < kHidden; ++c) {
                auto t = [&](int y, int x) { return static_cast<double>(bf(table[(static_cast<size_t>(y) * kSide + x) * kHidden + c])); };
                const double p = t(y0, x0) * (wy0 * wx0) + t(y0, x1) * (wy0 * wx1) + t(y1, x0) * (wy1 * wx0) +
                                 t(y1, x1) * (wy1 * wx1);
                row_err = std::max(row_err, std::fabs(got[g * kHidden + c] - (h[g * kHidden + c] + p)));
            }
            worst_h = std::max(worst_h, row_err);
            bad_rows += row_err > 2e-6;
            for (int i = 0; i < kRopePairs; ++i) {
                const float ang = static_cast<float>(i < kRopePairs / 2 ? row : col) * freqs.f[i % (kRopePairs / 2)];
                const float2 rc = rope[g * kRopePairs + i];
                worst_rope = std::max({worst_rope, std::fabs(rc.x - std::cos(static_cast<double>(ang))),
                                       std::fabs(rc.y - std::sin(static_cast<double>(ang)))});
            }
        }
    }
    verdict(bad_rows == 0 && worst_rope <= 1e-6,
            "pos_and_rope: %d rows of 6 grids (2x2 .. 100x62, t up to 3), worst |h - float64| %.2e (%d rows over "
            "2e-6), worst |cos, sin - float64| %.2e", rows, worst_h, bad_rows, worst_rope);
}

void test_rope_inplace(cudaStream_t s, std::mt19937& rng) {
    const int rows = 1000;
    std::vector<bf16_t> qkv(static_cast<size_t>(rows) * 3 * kHidden);
    std::normal_distribution<float> nd(0.f, 2.f);
    std::uniform_real_distribution<double> ang(-60.0, 60.0);
    for (bf16_t& v : qkv) v = to_bf(nd(rng));
    std::vector<float2> rope(static_cast<size_t>(rows) * kRopePairs);
    for (float2& r : rope) {
        const double a = ang(rng);
        r = make_float2(static_cast<float>(std::cos(a)), static_cast<float>(std::sin(a)));
    }
    Dev<bf16_t> dq(qkv.size());
    Dev<float2> dr(rope.size());
    dq.put(qkv), dr.put(rope);
    CK(kern::rope_inplace(dq.p, dr.p, rows, s));
    CK(cudaStreamSynchronize(s));
    std::vector<bf16_t> got(qkv.size());
    dq.get(got);
    double worst = 0;
    size_t v_changed = 0;
    for (int r = 0; r < rows; ++r) {
        const size_t base = static_cast<size_t>(r) * 3 * kHidden;
        for (int part = 0; part < 2; ++part)
            for (int hd = 0; hd < kHeads; ++hd)
                for (int i = 0; i < kRopePairs; ++i) {
                    const size_t lo = base + part * kHidden + hd * kHeadDim + i, hi = lo + kRopePairs;
                    const double x0 = bf(qkv[lo]), x1 = bf(qkv[hi]);
                    const double c = rope[static_cast<size_t>(r) * kRopePairs + i].x,
                                 sn = rope[static_cast<size_t>(r) * kRopePairs + i].y;
                    const double a = x0 * c - x1 * sn, b = x1 * c + x0 * sn;   // rotate_half: (-x1, x0)
                    worst = std::max({worst, std::fabs(bf(got[lo]) - a) / (ulp_bf(a) + 1e-6),
                                      std::fabs(bf(got[hi]) - b) / (ulp_bf(b) + 1e-6)});
                }
        for (int c = 2 * kHidden; c < 3 * kHidden; ++c) v_changed += got[base + c] != qkv[base + c];
    }
    verdict(worst <= 1.0 && v_changed == 0,
            "rope_inplace: %d rows x 16 heads, q and k: worst %.3f BF16 steps from float64; v untouched (%zu changed)",
            rows, worst, v_changed);
}

void test_attention(cudaStream_t s, std::mt19937& rng) {
    // Segments of odd lengths at odd starts, with unowned rows between them that must stay as they are. The last
    // segment has larger q and k (logits with a spread of about 9) for the online softmax's rescaling.
    struct Seg {
        int start, len;
        float sigma;
    };
    const int lens[] = {4, 100, 128, 300, 1000, 1500, 257};
    std::vector<Seg> segs;
    int rows = 3;
    for (size_t i = 0; i < std::size(lens); ++i) {
        segs.push_back({rows, lens[i], i + 1 == std::size(lens) ? 3.f : 1.5f});
        rows += lens[i] + 5;
    }
    std::vector<bf16_t> qkv(static_cast<size_t>(rows) * 3 * kHidden);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (bf16_t& v : qkv) v = to_bf(nd(rng));
    for (const Seg& sg : segs)   // q and k scaled per segment
        for (int r = sg.start; r < sg.start + sg.len; ++r)
            for (int c = 0; c < 2 * kHidden; ++c) {
                bf16_t& v = qkv[static_cast<size_t>(r) * 3 * kHidden + c];
                v = to_bf(bf(v) * sg.sigma);
            }
    std::vector<kern::AttnTile> tiles;
    for (const Seg& sg : segs)
        for (int q0 = 0; q0 < sg.len; q0 += kAttnRows) tiles.push_back({sg.start, sg.len, q0, 0});
    const bf16_t canary = 0x7e57;
    std::vector<bf16_t> out(static_cast<size_t>(rows) * kHidden, canary);
    Dev<bf16_t> dq(qkv.size()), dout(out.size());
    Dev<kern::AttnTile> dt(tiles.size());
    dq.put(qkv), dout.put(out), dt.put(tiles);
    CK(kern::attention(dq.p, dt.p, static_cast<int>(tiles.size()), dout.p, s));
    CK(cudaStreamSynchronize(s));
    dout.get(out);

    std::vector<bool> owned(rows, false);
    for (const Seg& sg : segs)
        for (int r = sg.start; r < sg.start + sg.len; ++r) owned[r] = true;
    size_t touched = 0;
    for (int r = 0; r < rows; ++r)
        if (!owned[r])
            for (int c = 0; c < kHidden; ++c) touched += out[static_cast<size_t>(r) * kHidden + c] != canary;

    // float64 reference for every 5th query and the first and last 130 of each segment, all 16 heads.
    const double scale = 1.0 / std::sqrt(static_cast<double>(kHeadDim));
    std::vector<double> p;
    bool all_ok = true;
    for (const Seg& sg : segs) {
        double err2 = 0, ref2 = 0, max_err = 0, max_ref = 0;
        int checked = 0;
        p.resize(sg.len);
        for (int i = 0; i < sg.len; ++i) {
            if (i % 5 && i >= 130 && i < sg.len - 130) continue;
            ++checked;
            const size_t qr = static_cast<size_t>(sg.start + i) * 3 * kHidden;
            for (int hd = 0; hd < kHeads; ++hd) {
                double mx = -1e300;
                for (int j = 0; j < sg.len; ++j) {
                    const size_t kr = static_cast<size_t>(sg.start + j) * 3 * kHidden + kHidden + hd * kHeadDim;
                    double d = 0;
                    for (int e = 0; e < kHeadDim; ++e) d += bf(qkv[qr + hd * kHeadDim + e]) * bf(qkv[kr + e]);
                    p[j] = d * scale;
                    mx = std::max(mx, p[j]);
                }
                double sum = 0;
                for (int j = 0; j < sg.len; ++j) sum += (p[j] = std::exp(p[j] - mx));
                for (int e = 0; e < kHeadDim; ++e) {
                    double o = 0;
                    for (int j = 0; j < sg.len; ++j)
                        o += p[j] * bf(qkv[static_cast<size_t>(sg.start + j) * 3 * kHidden + 2 * kHidden + hd * kHeadDim + e]);
                    o /= sum;
                    const double g = bf(out[static_cast<size_t>(sg.start + i) * kHidden + hd * kHeadDim + e]);
                    err2 += (g - o) * (g - o), ref2 += o * o;
                    max_err = std::max(max_err, std::fabs(g - o)), max_ref = std::max(max_ref, std::fabs(o));
                }
            }
        }
        // BF16 P and BF16 output: each about 2^-9 relative. Room of 3x for the sums over a segment.
        const double rel_rms = std::sqrt(err2 / ref2);
        const bool ok = rel_rms <= 0.008 && max_err <= 0.02 * max_ref;
        all_ok &= ok;
        std::printf("    segment of %4d rows at row %4d (q, k sd %.1f): %4d queries x 16 heads, rel rms %.5f, max abs "
                    "%.2e (max |ref| %.3f)  %s\n",
                    sg.len, sg.start, sg.sigma, checked, rel_rms, max_err, max_ref, ok ? "ok" : "FAIL");
    }
    verdict(all_ok && touched == 0,
            "attention: %zu segments, %zu tiles, float64 reference; rows outside every segment untouched (%zu changed)",
            segs.size(), tiles.size(), touched);
}

}  // namespace

int main() {
    auto dev = gpu::start();
    if (!dev) return std::printf("FAIL: %s\n", dev.error().message.c_str()), 1;
    auto stream = gpu::Stream::create();
    if (!stream) return std::printf("FAIL: %s\n", stream.error().message.c_str()), 1;
    const cudaStream_t s = stream->get();
    std::mt19937 rng(20261211);
    std::printf("vision kernels against float64 on the host:\n");
    test_to_bf16(s, rng);
    test_layer_norm(s, rng);
    test_gelu_erf(s);
    test_gemm_gelu(s);
    test_gemm(s, rng);
    test_pos_rope(s, rng);
    test_rope_inplace(s, rng);
    test_attention(s, rng);
    std::printf("%s (%d failed)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
