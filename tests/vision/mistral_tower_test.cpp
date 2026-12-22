// Mistral vision tower against tools/vision/mistral_ref.py's BF16 NumPy golden.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "src/gpu/gpu.h"
#include "src/gpu/stream.h"
#include "src/media/media.h"
#include "src/vision/mistral_tower.h"
#include "tests/vision/golden.h"

#ifndef FP4_REPO_DIR
#error FP4_REPO_DIR must be set by CMake
#endif

namespace {

constexpr int kWidth = 3072;
constexpr int kRows = 400;
constexpr int kTokens = kRows / 4;

float from_bf16(uint16_t value) {
    const uint32_t bits = static_cast<uint32_t>(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

}  // namespace

int main(int argc, char** argv) {
    std::filesystem::path golden =
        std::filesystem::path(FP4_REPO_DIR) / "tests/vision/data/mistral_blue.safetensors";
    std::filesystem::path model_dir;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--golden")) golden = argv[i + 1];
        else if (!std::strcmp(argv[i], "--model-dir")) model_dir = argv[i + 1];
    }
    if (model_dir.empty()) return std::printf("FAIL: --model-dir is required\n"), 1;

    auto ref = fp4::vision::test::read_safetensors(golden);
    if (!ref) return std::printf("FAIL: %s\n", ref.error().message.c_str()), 1;
    const auto patches_ref = ref->find("blue.patches");
    const auto grid_ref = ref->find("blue.grid");
    const auto output_ref = ref->find("blue.out");
    if (patches_ref == ref->end() || grid_ref == ref->end() || output_ref == ref->end())
        return std::printf("FAIL: golden file is missing a blue-image tensor\n"), 1;
    if (patches_ref->second.dtype != "F32" || grid_ref->second.dtype != "I64" ||
        output_ref->second.dtype != "F32" || patches_ref->second.shape != std::vector<int64_t>{kRows, 588} ||
        grid_ref->second.shape != std::vector<int64_t>{2} ||
        output_ref->second.shape != std::vector<int64_t>{kTokens, kWidth})
        return std::printf("FAIL: golden tensor types or shapes are invalid\n"), 1;

    fp4::media::Image image;
    image.width = image.height = 256;
    image.rgb.resize(256 * 256 * 3);
    for (size_t i = 0; i < image.rgb.size(); i += 3) image.rgb[i + 2] = 255;
    auto patches = fp4::media::preprocess_mistral_image(image);
    if (!patches) return std::printf("FAIL: %s\n", patches.error().message.c_str()), 1;
    const int height = static_cast<int>(grid_ref->second.as<int64_t>()[0]);
    const int width = static_cast<int>(grid_ref->second.as<int64_t>()[1]);
    if (patches->rows != kRows || patches->grid.h != height || patches->grid.w != width)
        return std::printf("FAIL: preprocessor grid is %dx%d, golden is %dx%d\n", patches->grid.h, patches->grid.w,
                           height, width),
               1;
    double patch_max = 0.0;
    for (size_t i = 0; i < patches->span().size(); ++i)
        patch_max = std::fmax(patch_max, std::fabs(patches->span()[i] - patches_ref->second.as<float>()[i]));
    std::printf("preprocessed patches: max abs %.3e %s\n", patch_max, patch_max < 1e-6 ? "ok" : "FAIL");
    if (!(patch_max < 1e-6)) return 1;

    auto device = fp4::gpu::start();
    if (!device) return std::printf("FAIL: %s\n", device.error().message.c_str()), 1;
    auto stream = fp4::gpu::Stream::create();
    if (!stream) return std::printf("FAIL: %s\n", stream.error().message.c_str()), 1;
    fp4::vision::mistral::TowerOptions options;
    options.model_dir = model_dir;
    options.max_patch_rows = kRows;
    options.stream_weights = true;
    auto tower = fp4::vision::mistral::Tower::load(options, stream->get());
    if (!tower) return std::printf("FAIL: %s\n", tower.error().message.c_str()), 1;

    const size_t output_elements = static_cast<size_t>(kTokens) * kWidth;
    uint16_t* device_output = nullptr;
    if (cudaMalloc(&device_output, output_elements * sizeof(uint16_t)) != cudaSuccess)
        return std::printf("FAIL: output allocation\n"), 1;
    auto encoded = (*tower)->encode(patches->values.get(), kRows, height, width, device_output, stream->get());
    if (!encoded) {
        cudaFree(device_output);
        return std::printf("FAIL: %s\n", encoded.error().message.c_str()), 1;
    }
    if (auto sync = stream->sync(); !sync) {
        cudaFree(device_output);
        return std::printf("FAIL: %s\n", sync.error().message.c_str()), 1;
    }
    std::vector<uint16_t> host_output(output_elements);
    const cudaError_t copy = cudaMemcpy(host_output.data(), device_output, output_elements * sizeof(uint16_t),
                                        cudaMemcpyDeviceToHost);
    cudaFree(device_output);
    if (copy != cudaSuccess) return std::printf("FAIL: output copy: %s\n", cudaGetErrorString(copy)), 1;
    std::vector<float> output(host_output.size());
    for (size_t i = 0; i < host_output.size(); ++i) output[i] = from_bf16(host_output[i]);
    const auto diff = fp4::vision::test::compare(output.data(), output_ref->second.as<float>(), kTokens, kWidth);
    std::printf("projected embeddings: max abs %.6g, rel rms %.6g, min row cosine %.8f (threshold max abs < 1e-2)\n",
                diff.max_abs, diff.rel_rms, diff.min_cos);
    if (!(diff.max_abs < 1e-2)) return std::printf("FAIL: projected embeddings exceed the parity threshold\n"), 1;
    std::printf("PASS\n");
    return 0;
}
