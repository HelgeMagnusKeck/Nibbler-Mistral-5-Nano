// preprocess.cpp - a decoded picture becomes the vision tower's input as Qwen2VLImageProcessor makes it: the size
// rule (smart_resize), the resize (resize.cpp), rescale and normalise in one table lookup, and the patch rows in
// transformers' order: 2x2 merge windows in reading order, each row channel x time x 16 x 16, the picture repeated
// in time to fill the temporal patch of 2.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

#include "src/media/internal.h"

#pragma fp_contract(off)

namespace fp4::media {

namespace {

// Python's round(x / 32) for the factor 32: x / 32 is exact in a double, and nearbyint rounds half to even.
int64_t round_div(int64_t x, int f) { return int64_t(std::nearbyint(double(x) / double(f))); }

}  // namespace

Result<ImageSize> smart_resize(int height, int width, int64_t min_pixels, int64_t max_pixels) {
    if (height <= 0 || width <= 0) return fail("picture of {}x{} pixels", width, height);
    if (double(std::max(height, width)) / double(std::min(height, width)) > 200)
        return fail("aspect ratio of {}x{} is above 200", width, height);
    const int f = kFactor;
    int64_t hb = round_div(height, f) * f;
    int64_t wb = round_div(width, f) * f;
    if (hb * wb > max_pixels) {
        const double beta = std::sqrt(double(int64_t(height) * width) / double(max_pixels));
        hb = std::max<int64_t>(f, int64_t(std::floor(double(height) / beta / f)) * f);
        wb = std::max<int64_t>(f, int64_t(std::floor(double(width) / beta / f)) * f);
    } else if (hb * wb < min_pixels) {
        const double beta = std::sqrt(double(min_pixels) / double(int64_t(height) * width));
        hb = int64_t(std::ceil(double(height) * beta / f)) * f;
        wb = int64_t(std::ceil(double(width) * beta / f)) * f;
    }
    if (hb < f || wb < f) return fail("picture of {}x{} rounds to nothing (min_pixels {})", width, height, min_pixels);
    if (hb > 1'000'000 || wb > 1'000'000) return fail("picture of {}x{} resizes to {}x{}", width, height, wb, hb);
    return ImageSize{int(wb), int(hb)};
}

Result<ImagePlan> plan_image(int width, int height, const ImageOptions& options) {
    auto size = smart_resize(height, width, options.min_pixels, options.max_pixels);
    if (!size) return std::unexpected(size.error());
    ImagePlan plan;
    plan.width = size->width;
    plan.height = size->height;
    plan.grid = Grid{1, size->height / kPatch, size->width / kPatch};
    return plan;
}

namespace detail {

const float* normalize_table() {
    static const std::array<float, 256> table = [] {
        std::array<float, 256> t{};
        const float m = 127.5f;   // 0.5 * 255 (mean and std times 1/rescale_factor)
        for (int i = 0; i < 256; ++i) t[size_t(i)] = (float(i) - m) / m;
        return t;
    }();
    return table.data();
}

void write_patches(std::span<const uint8_t* const> frames, int w, int h, float* out) {
    const float* lut = normalize_table();
    const int gh = h / kPatch, gw = w / kPatch;
    const int steps = int(frames.size()) / kTemporalPatch;
    const size_t stride = size_t(w) * 3;
    // One unit of work = one row of merge windows of one temporal step (2 patch rows of the picture).
    const int units = steps * (gh / kMerge);
    const int64_t rows_per_unit = int64_t(kMerge) * gw;
    const auto work = [&](int u0, int u1) {
        for (int u = u0; u < u1; ++u) {
            const int step = u / (gh / kMerge), bh = u % (gh / kMerge);
            float* row = out + (int64_t(step) * gh * gw + int64_t(bh) * rows_per_unit) * kRowValues;
            for (int bw = 0; bw < gw / kMerge; ++bw) {
                for (int mh = 0; mh < kMerge; ++mh) {
                    for (int mw = 0; mw < kMerge; ++mw, row += kRowValues) {
                        const size_t y0 = size_t(bh * kMerge + mh) * kPatch, x0 = size_t(bw * kMerge + mw) * kPatch;
                        for (int t = 0; t < kTemporalPatch; ++t) {
                            const uint8_t* frame = frames[size_t(step * kTemporalPatch + t)];
                            if (t > 0 && frame == frames[size_t(step * kTemporalPatch)]) {
                                // a picture: the same frame twice, copy the values just written
                                for (int c = 0; c < 3; ++c) {
                                    float* dst = row + c * (kTemporalPatch * kPatch * kPatch) + t * kPatch * kPatch;
                                    std::memcpy(dst, dst - t * kPatch * kPatch, sizeof(float) * kPatch * kPatch);
                                }
                                continue;
                            }
                            for (int c = 0; c < 3; ++c) {
                                float* dst = row + c * (kTemporalPatch * kPatch * kPatch) + t * kPatch * kPatch;
                                const uint8_t* src = frame + y0 * stride + x0 * 3 + size_t(c);
                                for (int y = 0; y < kPatch; ++y, src += stride, dst += kPatch)
                                    for (int x = 0; x < kPatch; ++x) dst[x] = lut[src[3 * x]];
                            }
                        }
                    }
                }
            }
        }
    };
    // 6 KB written per patch row: a thread per 512 rows, at most max_threads() (docs/spec/17).
    const int64_t rows = int64_t(units) * rows_per_unit;
    parallel_ranges(units, std::max(1, std::min(max_threads(), int(rows / 512) + 1)), work);
}

}  // namespace detail

Result<void> write_image_patches(const Image& image, const ImagePlan& plan, std::span<float> out) {
    if (image.width <= 0 || image.height <= 0 || image.rgb.size() != size_t(image.width) * image.height * 3)
        return fail("picture buffer does not match its {}x{} size", image.width, image.height);
    if (plan.width % kFactor || plan.height % kFactor || plan.width <= 0 || plan.height <= 0 ||
        plan.grid.t != 1 || plan.grid.h * kPatch != plan.height || plan.grid.w * kPatch != plan.width)
        return fail("not a picture plan: {}x{}, grid {}x{}x{}", plan.width, plan.height, plan.grid.t, plan.grid.h,
                    plan.grid.w);
    if (out.size() < size_t(plan.rows()) * kRowValues)
        return fail("patch buffer of {} floats, {} needed", out.size(), size_t(plan.rows()) * kRowValues);
    const uint8_t* pixels = image.rgb.data();
    std::vector<uint8_t> resized;
    if (plan.width != image.width || plan.height != image.height) {
        resized.resize(size_t(plan.width) * plan.height * 3);
        detail::resize_rgb(image.rgb.data(), image.width, image.height, resized.data(), plan.width, plan.height);
        pixels = resized.data();
    }
    const uint8_t* const frames[2] = {pixels, pixels};
    detail::write_patches(frames, plan.width, plan.height, out.data());
    return {};
}

Result<Patches> preprocess_image(const Image& image, const ImageOptions& options) {
    auto plan = plan_image(image.width, image.height, options);
    if (!plan) return std::unexpected(plan.error());
    Patches p;
    p.rows = plan->rows();
    p.grid = plan->grid;
    p.width = plan->width;
    p.height = plan->height;
    p.values = std::make_unique_for_overwrite<float[]>(size_t(p.rows) * kRowValues);
    auto r = write_image_patches(image, *plan, {p.values.get(), size_t(p.rows) * kRowValues});
    if (!r) return std::unexpected(r.error());
    return p;
}

}  // namespace fp4::media
