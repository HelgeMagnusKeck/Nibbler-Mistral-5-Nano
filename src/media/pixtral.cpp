// pixtral.cpp - Mistral 5's image preprocessing (media.h, section Pixtral): mistral_common's ImageEncoder as the
// release ships it. The cubic taps and their order (across over every source row, then down) are cv2's for a float
// picture, as Basalt's port of the same encoder computes them (src/models/mistral5/vision.cpp, MIT).
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "src/media/media.h"

namespace fp4::media {

namespace {

constexpr float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};   // mistral_common DATASET_MEAN
constexpr float kStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};   // DATASET_STD

void cubic_weights(float x, float w[4]) {   // cv2 interpolateCubic, A = -0.75
    const float A = -0.75f;
    w[0] = ((A * (x + 1) - 5 * A) * (x + 1) + 8 * A) * (x + 1) - 4 * A;
    w[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
    w[2] = ((A + 2) * (1 - x) - (A + 3)) * (1 - x) * (1 - x) + 1;
    w[3] = 1.f - w[0] - w[1] - w[2];
}

struct Taps {
    std::vector<int> at;   // 4 source indices per output index, clamped (cv2's replicated border)
    std::vector<float> w;
};

Taps taps(int src, int dst) {
    Taps t;
    t.at.resize(static_cast<size_t>(dst) * 4);
    t.w.resize(static_cast<size_t>(dst) * 4);
    const double scale = static_cast<double>(src) / dst;
    for (int d = 0; d < dst; ++d) {
        float f = static_cast<float>((d + 0.5) * scale - 0.5);
        const int s = static_cast<int>(std::floor(f));
        f -= static_cast<float>(s);
        cubic_weights(f, &t.w[static_cast<size_t>(d) * 4]);
        for (int k = 0; k < 4; ++k) t.at[static_cast<size_t>(d) * 4 + k] = std::clamp(s - 1 + k, 0, src - 1);
    }
    return t;
}

}  // namespace

Result<ImagePlan> plan_pixtral(int width, int height, int image_size) {
    if (width < 1 || height < 1) return fail("a picture of {} x {} pixels", width, height);
    if (image_size < kPixtralCell) return fail("an image size of {}", image_size);
    double fw = width, fh = height;
    const double ratio = std::max(fh / image_size, fw / image_size);
    if (ratio > 1) {
        fw = std::max(std::nearbyint(fw / ratio), 1.0);   // the default rounding mode: half to even, as Python's round
        fh = std::max(std::nearbyint(fh / ratio), 1.0);
    }
    const int cols = (static_cast<int>(fw) - 1) / kPixtralCell + 1, rows = (static_cast<int>(fh) - 1) / kPixtralCell + 1;
    ImagePlan p;
    p.grid = {1, 2 * rows, 2 * cols};
    p.width = cols * kPixtralCell;
    p.height = rows * kPixtralCell;
    return p;
}

Result<void> write_pixtral_patches(const Image& src, const ImagePlan& p, std::span<float> out) {
    const int W = p.width, H = p.height, sw = src.width, sh = src.height;
    const int gx = p.grid.w, gy = p.grid.h;
    if (sw < 1 || sh < 1 || src.rgb.size() != static_cast<size_t>(sw) * sh * 3) return fail("a picture without its pixels");
    if (gx * kPixtralPatch != W || gy * kPixtralPatch != H) return fail("a Pixtral plan that does not fit its picture");
    if (out.size() < static_cast<size_t>(gx) * gy * kPixtralRow) return fail("a patch buffer of {} floats", out.size());
    const bool same = W == sw && H == sh;   // cv2 copies a picture already at its size
    std::vector<float> across(static_cast<size_t>(sh) * W * 3);
    if (same) {
        for (size_t i = 0; i < across.size(); ++i) across[i] = src.rgb[i];
    } else {
        const Taps tx = taps(sw, W);
        for (int y = 0; y < sh; ++y)
            for (int x = 0; x < W; ++x)
                for (int c = 0; c < 3; ++c) {
                    const size_t b = static_cast<size_t>(x) * 4;
                    float v = 0.f;
                    for (int k = 0; k < 4; ++k)
                        v += static_cast<float>(src.rgb[(static_cast<size_t>(y) * sw + tx.at[b + k]) * 3 + c]) * tx.w[b + k];
                    across[(static_cast<size_t>(y) * W + x) * 3 + c] = v;
                }
    }
    const Taps ty = same ? Taps{} : taps(sh, H);
    constexpr int P = kPixtralPatch, PP = P * P;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const int py = y / P, px = x / P, ky = y % P, kx = x % P;
            float* row = out.data() + (static_cast<size_t>(py) * gx + px) * kPixtralRow;
            for (int c = 0; c < 3; ++c) {
                float v;
                if (same) {
                    v = across[(static_cast<size_t>(y) * W + x) * 3 + c];
                } else {
                    const size_t b = static_cast<size_t>(y) * 4;
                    v = 0.f;
                    for (int k = 0; k < 4; ++k) v += across[(static_cast<size_t>(ty.at[b + k]) * W + x) * 3 + c] * ty.w[b + k];
                }
                float n = v / 255.f;
                n -= kMean[c];
                n /= kStd[c];
                row[c * PP + ky * P + kx] = n;
            }
        }
    return {};
}

int64_t pixtral_max_patch_rows(int image_size) {
    const int64_t side = 2 * ((static_cast<int64_t>(std::max(image_size, 1)) + kPixtralCell - 1) / kPixtralCell);
    return side * side;
}

Result<Patches> preprocess_pixtral(const Image& image, int image_size) {
    auto plan = plan_pixtral(image.width, image.height, image_size);
    if (!plan) return std::unexpected(plan.error());
    Patches p;
    p.rows = plan->rows();
    p.grid = plan->grid;
    p.width = plan->width;
    p.height = plan->height;
    p.values.reset(new float[static_cast<size_t>(p.rows) * kPixtralRow]);
    auto r = write_pixtral_patches(image, *plan, std::span<float>(p.values.get(), static_cast<size_t>(p.rows) * kPixtralRow));
    if (!r) return std::unexpected(r.error());
    return p;
}

}  // namespace fp4::media
