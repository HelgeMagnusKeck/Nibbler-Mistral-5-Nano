// Mistral 5 Nano image sizing and patch layout follow mistral-common's ImageEncoder.
#include "src/media/internal.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace fp4::media {

namespace {

constexpr float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
constexpr float kStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};
constexpr int64_t kMaxImageSide = 1540;

int token_side(int pixels) {
    return (pixels - 1) / kMistralFactor + 1;
}

float resize_channel(const uint8_t* src, int sw, int sh, int dw, int dh, int x, int y, int channel) {
    const double sx = static_cast<double>(sw) / dw;
    const double sy = static_cast<double>(sh) / dh;
    const double left = x * sx, right = (x + 1) * sx;
    const double top = y * sy, bottom = (y + 1) * sy;
    const int x0 = std::max(0, static_cast<int>(std::floor(left)));
    const int x1 = std::min(sw - 1, static_cast<int>(std::ceil(right)) - 1);
    const int y0 = std::max(0, static_cast<int>(std::floor(top)));
    const int y1 = std::min(sh - 1, static_cast<int>(std::ceil(bottom)) - 1);
    float sum = 0.f;
    for (int iy = y0; iy <= y1; ++iy) {
        const double wy = std::max(0.0, std::min(bottom, static_cast<double>(iy + 1)) -
                                            std::max(top, static_cast<double>(iy)));
        for (int ix = x0; ix <= x1; ++ix) {
            const double wx = std::max(0.0, std::min(right, static_cast<double>(ix + 1)) -
                                                std::max(left, static_cast<double>(ix)));
            const float pixel = static_cast<float>(src[(static_cast<size_t>(iy) * sw + ix) * 3 + channel]);
            sum += pixel * static_cast<float>(wx * wy / (sx * sy));
        }
    }
    return sum;
}

}  // namespace

Result<MistralImagePlan> plan_mistral_image(int width, int height, const MistralImageOptions& options) {
    if (width <= 0 || height <= 0) return fail("image dimensions must be positive");
    if (options.max_pixels < int64_t{kMistralFactor} * kMistralFactor)
        return fail("image_max_pixels must allow at least one merged image patch ({} pixels)", kMistralFactor * kMistralFactor);
    const double aspect = static_cast<double>(std::max(width, height)) / std::min(width, height);
    if (aspect > 200.0) return fail("image aspect ratio {} exceeds the supported limit of 200", aspect);

    const double scale =
        std::max({1.0, static_cast<double>(std::max(width, height)) / kMaxImageSide,
                  std::sqrt(static_cast<double>(width) * height / options.max_pixels)});
    const int scaled_w = std::max(1, static_cast<int>(std::nearbyint(width / scale)));
    const int scaled_h = std::max(1, static_cast<int>(std::nearbyint(height / scale)));
    int token_w = token_side(scaled_w), token_h = token_side(scaled_h);
    while (int64_t{token_w} * token_h * kMistralFactor * kMistralFactor > options.max_pixels &&
           (token_w > 1 || token_h > 1)) {
        if (token_w >= token_h && token_w > 1)
            --token_w;
        else if (token_h > 1)
            --token_h;
    }
    const int resized_w = token_w * kMistralFactor, resized_h = token_h * kMistralFactor;
    MistralImagePlan plan;
    plan.width = resized_w;
    plan.height = resized_h;
    plan.grid = {1, token_h * kMistralMerge, token_w * kMistralMerge};
    return plan;
}

Result<void> write_mistral_image_patches(const Image& image, const MistralImagePlan& plan, std::span<float> out) {
    if (image.width <= 0 || image.height <= 0 ||
        image.rgb.size() != static_cast<size_t>(image.width) * image.height * 3)
        return fail("image RGB buffer does not match its dimensions");
    if (plan.width < kMistralFactor || plan.height < kMistralFactor ||
        plan.width % kMistralFactor != 0 || plan.height % kMistralFactor != 0 ||
        plan.grid.t != 1 || plan.grid.h != plan.height / kMistralPatch || plan.grid.w != plan.width / kMistralPatch)
        return fail("invalid Mistral image plan");
    const size_t rows = static_cast<size_t>(plan.grid.h) * plan.grid.w;
    if (out.size() < rows * kMistralRowValues) return fail("Mistral patch output buffer is too small");

    if (image.width <= 0 || image.height <= 0) return fail("invalid source image size");
    for (int py = 0; py < plan.grid.h; ++py) {
        for (int px = 0; px < plan.grid.w; ++px) {
            float* patch = out.data() + (static_cast<size_t>(py) * plan.grid.w + px) * kMistralRowValues;
            for (int c = 0; c < 3; ++c) {
                for (int y = 0; y < kMistralPatch; ++y) {
                    for (int x = 0; x < kMistralPatch; ++x) {
                        const int image_x = px * kMistralPatch + x;
                        const int image_row = py * kMistralPatch + y;
                        const float pixel = resize_channel(image.rgb.data(), image.width, image.height, plan.width,
                                                           plan.height, image_x, image_row, c) /
                                            255.f;
                        patch[c * kMistralPatch * kMistralPatch + y * kMistralPatch + x] =
                            (pixel - kMean[c]) / kStd[c];
                    }
                }
            }
        }
    }
    return {};
}

Result<MistralPatches> preprocess_mistral_image(const Image& image, const MistralImageOptions& options) {
    auto plan = plan_mistral_image(image.width, image.height, options);
    if (!plan) return std::unexpected(plan.error());
    MistralPatches patches;
    patches.grid = plan->grid;
    patches.width = plan->width;
    patches.height = plan->height;
    patches.rows = int64_t{patches.grid.h} * patches.grid.w;
    patches.values = std::make_unique<float[]>(static_cast<size_t>(patches.rows) * kMistralRowValues);
    if (auto r = write_mistral_image_patches(image, *plan,
                                              {patches.values.get(), static_cast<size_t>(patches.rows) * kMistralRowValues});
        !r)
        return std::unexpected(r.error());
    return patches;
}

}  // namespace fp4::media
