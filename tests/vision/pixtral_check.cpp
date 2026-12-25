// pixtral_check.cpp - Mistral 5's image encoder (src/vision/pixtral.h) on one picture, for the comparison with the
// release's own code (tools/vision/pixtral_ref.py: mistral_common's preprocessing, the encoder in PyTorch):
//   pixtral_check <checkpoint dir> <picture> <out prefix> [image size]
// writes <out>.patches.f32 (float32 [rows][588], raster order), <out>.rows.bf16 (BF16 [rows / 4][lm_width: Nano 3072, Flash 5632]) and
// <out>.json (grid, sizes, time of each encode).
//   pixtral_check <checkpoint dir> --compare [data dir]
// --gpu-weights (anywhere): the weights in the GPU share instead of pinned host memory, to compare the two.
// the test: tests/vision/data/pixtral_shapes.png against the float32 reference's rows kept beside it (BF16,
// pixtral_ref.py with REF_SAVE): every row's cosine and the relative error; exits 0 when they pass, else 1.
// The encoder runs BF16 products with a float32 residual stream: on this picture cosine 0.9994 mean, 0.9935 the
// least, 3.5 % relative error (PyTorch's BF16 encoder: 10.8 %). The limits leave room for that and catch a broken
// layer, rope or merge (a cosine of 0.3-0.9).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <string_view>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <vector>

#include "src/gpu/gpu.h"
#include "src/media/media.h"
#include "src/vision/pixtral.h"

using namespace fp4;

namespace {

bool g_gpu_weights = false;   // --gpu-weights: the weights in the GPU's own memory (cudaMalloc) instead of pinned host memory

float bf16(uint16_t u) {
    const uint32_t w = uint32_t(u) << 16;
    float f;
    std::memcpy(&f, &w, 4);
    return f;
}

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

}  // namespace

int compare(const char* ckpt, const std::string& dir) {
    const auto bytes = read_file(dir + "/pixtral_shapes.png");
    const auto refb = read_file(dir + "/pixtral_shapes.ref.bf16");
    if (bytes.empty() || refb.empty()) return std::fprintf(stderr, "FAIL: no %s/pixtral_shapes.png or .ref.bf16\n", dir.c_str()), 1;
    auto img = media::decode_image(bytes);
    if (!img) return std::fprintf(stderr, "FAIL decode: %s\n", img.error().message.c_str()), 1;
    auto p = media::preprocess_pixtral(*img, media::kPixtralImageSize);
    if (!p) return std::fprintf(stderr, "FAIL preprocess: %s\n", p.error().message.c_str()), 1;
    if (auto d = gpu::start(); !d) return std::fprintf(stderr, "FAIL gpu: %s\n", d.error().message.c_str()), 1;
    cudaStream_t s;
    cudaStreamCreate(&s);
    auto enc = vision::Pixtral::load({ckpt, 12100, !g_gpu_weights}, s);
    if (!enc) return std::fprintf(stderr, "FAIL load: %s\n", enc.error().message.c_str()), 1;
    const int gy = p->grid.h, gx = p->grid.w, nm = gy * gx / 4, E = (*enc)->config().lm_width;
    // mistral_common's grid of this 300 x 200 picture: 16 x 22 patches (224 x 308 pixels)
    if (gy != 16 || gx != 22 || refb.size() != size_t(nm) * E * 2)
        return std::fprintf(stderr, "FAIL: grid %d x %d, reference %zu bytes\n", gy, gx, refb.size()), 1;
    uint16_t* out = nullptr;
    cudaMalloc(&out, size_t(nm) * E * 2);
    const auto t0 = std::chrono::steady_clock::now();
    if (auto r = (*enc)->encode(p->values.get(), gy, gx, out, s); !r)
        return std::fprintf(stderr, "FAIL encode: %s\n", r.error().message.c_str()), 1;
    cudaStreamSynchronize(s);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (cudaGetLastError() != cudaSuccess) return std::fprintf(stderr, "FAIL: CUDA error\n"), 1;
    std::vector<uint16_t> rows(size_t(nm) * E);
    cudaMemcpy(rows.data(), out, rows.size() * 2, cudaMemcpyDeviceToHost);
    const auto* ref = reinterpret_cast<const uint16_t*>(refb.data());
    double cmin = 2, csum = 0, err = 0, norm = 0;
    for (int r = 0; r < nm; ++r) {
        double ab = 0, aa = 0, bb = 0;
        for (int i = 0; i < E; ++i) {
            const double a = bf16(rows[size_t(r) * E + i]), b = bf16(ref[size_t(r) * E + i]);
            ab += a * b, aa += a * a, bb += b * b, err += (a - b) * (a - b);
        }
        norm += bb;
        const double c = ab / std::sqrt(aa * bb + 1e-30);
        cmin = std::min(cmin, c), csum += c;
    }
    const double cmean = csum / nm, rel = std::sqrt(err / norm);
    const bool ok = cmean >= 0.998 && cmin >= 0.98 && rel <= 0.06;
    std::printf("pixtral: %d rows against the float32 reference: cosine mean %.5f (>= 0.998), least %.5f (>= 0.98), "
                "relative error %.2f %% (<= 6 %%); encode %.1f ms, load %.1f s, weights in %s: %s\n",
                nm, cmean, cmin, rel * 100, ms, (*enc)->load_seconds(), (*enc)->weights_on_host() ? "pinned host memory" : "the GPU share",
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int main(int argc, char** argv) {
    // --gpu-weights anywhere: the weights in the GPU share, for a comparison of the two placements
    for (int i = 1; i < argc; ++i)
        if (std::string_view(argv[i]) == "--gpu-weights") {
            g_gpu_weights = true;
            for (int j = i; j + 1 < argc; ++j) argv[j] = argv[j + 1];
            --argc;
            break;
        }
    if (argc >= 3 && std::string_view(argv[2]) == "--compare") return compare(argv[1], argc > 3 ? argv[3] : "tests/vision/data");
    if (argc < 4) {
        std::fprintf(stderr, "usage: pixtral_check [--gpu-weights] <checkpoint dir> <picture> <out prefix> [image size]\n"
                             "       pixtral_check [--gpu-weights] <checkpoint dir> --compare [tests/vision/data]\n");
        return 2;
    }
    const int image_size = argc > 4 ? std::atoi(argv[4]) : media::kPixtralImageSize;
    std::ifstream in(argv[2], std::ios::binary);
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    auto img = media::decode_image(bytes);
    if (!img) return std::fprintf(stderr, "decode: %s\n", img.error().message.c_str()), 1;
    auto p = media::preprocess_pixtral(*img, image_size);
    if (!p) return std::fprintf(stderr, "preprocess: %s\n", p.error().message.c_str()), 1;
    if (auto d = gpu::start(); !d) return std::fprintf(stderr, "gpu: %s\n", d.error().message.c_str()), 1;
    cudaStream_t s;
    cudaStreamCreate(&s);
    auto enc = vision::Pixtral::load({argv[1], 12100, !g_gpu_weights}, s);
    if (!enc) return std::fprintf(stderr, "load: %s\n", enc.error().message.c_str()), 1;
    const int gy = p->grid.h, gx = p->grid.w, nm = gy * gx / 4, E = (*enc)->config().lm_width;
    uint16_t* out = nullptr;
    cudaMalloc(&out, size_t(nm) * E * 2);
    std::vector<double> ms;
    for (int rep = 0; rep < 3; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        if (auto r = (*enc)->encode(p->values.get(), gy, gx, out, s); !r)
            return std::fprintf(stderr, "encode: %s\n", r.error().message.c_str()), 1;
        cudaStreamSynchronize(s);
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    if (cudaGetLastError() != cudaSuccess) return std::fprintf(stderr, "cuda error\n"), 1;
    std::vector<uint16_t> rows(size_t(nm) * E);
    cudaMemcpy(rows.data(), out, rows.size() * 2, cudaMemcpyDeviceToHost);
    const std::string o = argv[3];
    std::ofstream(o + ".patches.f32", std::ios::binary)
        .write(reinterpret_cast<const char*>(p->values.get()), std::streamsize(p->rows) * media::kPixtralRow * 4);
    std::ofstream(o + ".rows.bf16", std::ios::binary).write(reinterpret_cast<const char*>(rows.data()), std::streamsize(rows.size()) * 2);
    std::FILE* f = std::fopen((o + ".json").c_str(), "w");
    std::fprintf(f, "{\"gy\": %d, \"gx\": %d, \"width\": %d, \"height\": %d, \"src_w\": %d, \"src_h\": %d, \"lm\": %d, "
                    "\"load_s\": %.2f, \"ms\": [%.2f, %.2f, %.2f]}\n",
                 gy, gx, p->width, p->height, img->width, img->height, E, (*enc)->load_seconds(), ms[0], ms[1], ms[2]);
    std::fclose(f);
    std::printf("grid %d x %d patches (%d rows), picture %d x %d -> %d x %d, encode %.1f / %.1f / %.1f ms, load %.1f s, weights in %s\n", gy,
                gx, nm, img->width, img->height, p->width, p->height, ms[0], ms[1], ms[2], (*enc)->load_seconds(),
                (*enc)->weights_on_host() ? "pinned host memory" : "the GPU share");
    return 0;
}
