// resize.cpp - the resize of Qwen4's processor: torchvision resizes the uint8 picture with BICUBIC and antialias on
// the CPU, which runs ATen's separable kernel: Keys' cubic (a = -0.5) stretched by the scale when shrinking, weights
// normalised per output pixel and rounded to int16 with one fixed-point precision per pass, width pass first, each
// pass rounded and clamped to uint8. Rebuilt step for step from reading ATen's UpSampleKernel.cpp; checked bit-exact
// against a numpy rebuild (tools/media/media_ref.py), not against torch itself (docs/spec/17-media-input.md 6).
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

#include "src/media/internal.h"

// The weights must round as ATen's do: no fused multiply-add in the double arithmetic below.
#pragma fp_contract(off)

namespace fp4::media::detail {

namespace {
std::atomic<int> g_max_threads{8};
}  // namespace

void set_max_threads(int threads) { g_max_threads = std::max(1, threads); }
int max_threads() {
    static const int hw = int(std::max(1u, std::thread::hardware_concurrency()));
    return std::min(g_max_threads.load(), hw);
}

namespace {

double cubic(double x) {
    constexpr double a = -0.5;
    x = std::abs(x);
    if (x < 1.0) return ((a + 2) * x - (a + 3)) * x * x + 1;
    if (x < 2.0) return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a;
    return 0.0;
}

inline uint8_t clamp8(int32_t v) { return uint8_t(v < 0 ? 0 : v > 255 ? 255 : v); }

// Threads for a pass of `work` multiply-adds: one per ~2 M, at most max_threads() (docs/spec/17).
int threads_for(double work) { return std::max(1, std::min(max_threads(), int(work / 2e6) + 1)); }

void pass_width(const uint8_t* src, int w, int h, uint8_t* dst, int ow, const ResizeTaps& t) {
    const int32_t bias = int32_t(1) << (t.precision - 1);
    const int prec = t.precision;
    parallel_ranges(h, threads_for(double(h) * ow * 3 * t.stride), [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            const uint8_t* row = src + size_t(y) * size_t(w) * 3;
            uint8_t* out = dst + size_t(y) * size_t(ow) * 3;
            for (int x = 0; x < ow; ++x) {
                const int16_t* wt = &t.weights[size_t(x) * size_t(t.stride)];
                const uint8_t* p = row + size_t(t.first[size_t(x)]) * 3;
                int32_t r = bias, g = bias, b = bias;
                const int n = t.count[size_t(x)];
                for (int j = 0; j < n; ++j) {
                    const int32_t k = wt[j];
                    r += int32_t(p[3 * j]) * k;
                    g += int32_t(p[3 * j + 1]) * k;
                    b += int32_t(p[3 * j + 2]) * k;
                }
                out[3 * x] = clamp8(r >> prec);
                out[3 * x + 1] = clamp8(g >> prec);
                out[3 * x + 2] = clamp8(b >> prec);
            }
        }
    });
}

void pass_height(const uint8_t* src, int w, uint8_t* dst, int oh, const ResizeTaps& t) {
    const size_t row_bytes = size_t(w) * 3;
    const int32_t bias = int32_t(1) << (t.precision - 1);
    const int prec = t.precision;
    parallel_ranges(oh, threads_for(double(oh) * double(row_bytes) * t.stride), [&](int y0, int y1) {
        std::vector<int32_t> acc(row_bytes);
        for (int y = y0; y < y1; ++y) {
            std::fill(acc.begin(), acc.end(), bias);
            const int16_t* wt = &t.weights[size_t(y) * size_t(t.stride)];
            const int n = t.count[size_t(y)];
            for (int j = 0; j < n; ++j) {
                const uint8_t* row = src + size_t(t.first[size_t(y)] + j) * row_bytes;
                const int32_t k = wt[j];
                int32_t* a = acc.data();
                for (size_t x = 0; x < row_bytes; ++x) a[x] += int32_t(row[x]) * k;
            }
            uint8_t* out = dst + size_t(y) * row_bytes;
            for (size_t x = 0; x < row_bytes; ++x) out[x] = clamp8(acc[x] >> prec);
        }
    });
}

}  // namespace

ResizeTaps resize_taps(int in_size, int out_size) {
    ResizeTaps t;
    const double scale = double(in_size) / double(out_size);
    const double support = scale >= 1.0 ? (4 * 0.5) * scale : 4 * 0.5;
    t.stride = int(std::ceil(support)) * 2 + 1;
    const double invscale = scale >= 1.0 ? 1.0 / scale : 1.0;
    t.first.resize(size_t(out_size));
    t.count.resize(size_t(out_size));
    std::vector<double> w(size_t(out_size) * size_t(t.stride), 0.0);
    double wt_max = 0.0;
    for (int64_t i = 0; i < out_size; ++i) {
        const double center = scale * (i + 0.5);
        const int64_t lo = std::max(static_cast<int64_t>(center - support + 0.5), int64_t(0));
        int64_t size = std::min(static_cast<int64_t>(center + support + 0.5), int64_t(in_size)) - lo;
        size = std::clamp(size, int64_t(0), int64_t(t.stride));
        double* wi = &w[size_t(i) * size_t(t.stride)];
        double total = 0.0;
        for (int64_t j = 0; j < size; ++j) {
            const double v = cubic((j + lo - center + 0.5) * invscale);
            wi[j] = v;
            total += v;
        }
        if (total != 0.0) {
            for (int64_t j = 0; j < size; ++j) {
                wi[j] /= total;
                wt_max = std::max(wt_max, wi[j]);
            }
        }
        t.first[size_t(i)] = int32_t(lo);
        t.count[size_t(i)] = int32_t(size);
    }
    // The most fractional bits for which the largest weight still fits int16 with a bit to spare.
    int prec = 0;
    for (prec = 0; prec < 22; ++prec) {
        const int next = static_cast<int>(0.5 + wt_max * (1 << (prec + 1)));
        if (next >= (1 << 15)) break;
    }
    t.precision = prec;
    t.weights.resize(w.size());
    for (size_t k = 0; k < w.size(); ++k) {
        const double v = w[k] * (1 << prec);
        t.weights[k] = int16_t(v < 0 ? static_cast<int>(-0.5 + v) : static_cast<int>(0.5 + v));
    }
    return t;
}

void resize_rgb(const uint8_t* src, int src_w, int src_h, uint8_t* dst, int dst_w, int dst_h) {
    const bool do_w = src_w != dst_w, do_h = src_h != dst_h;
    if (!do_w && !do_h) {
        std::memcpy(dst, src, size_t(src_w) * size_t(src_h) * 3);
        return;
    }
    if (!do_h) {
        pass_width(src, src_w, src_h, dst, dst_w, resize_taps(src_w, dst_w));
        return;
    }
    const uint8_t* mid = src;
    std::vector<uint8_t> tmp;
    if (do_w) {
        tmp.resize(size_t(dst_w) * size_t(src_h) * 3);
        pass_width(src, src_w, src_h, tmp.data(), dst_w, resize_taps(src_w, dst_w));
        mid = tmp.data();
    }
    pass_height(mid, dst_w, dst, dst_h, resize_taps(src_h, dst_h));
}

}  // namespace fp4::media::detail
