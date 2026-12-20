// bench.cpp - how fast the vision tower encodes one image of about 448 to 2048 pixels a side (28 x 28 to 128 x 128
// patches), how much of it is attention, and how much device memory the tower holds. 28, 64 and 128 are the sizes of
// the task; 40 and 96 lie between them. Synthetic input (the numbers do not depend on pixel values). Prints numbers
// only; exit 1 on an error.
//
// usage: vision_bench [--model-dir DIR] [--reps N] [--max-side S] [--profile]   (tools\gpu.ps1)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "src/gpu/gpu.h"
#include "src/gpu/stream.h"
#include "src/vision/tower.h"

using namespace fp4;
using namespace fp4::vision;

namespace {

#define CHECK(expr)                                                                         \
    do {                                                                                    \
        const auto& r_ = (expr);                                                            \
        if (!r_) return std::printf("FAIL: %s\n", r_.error().message.c_str()), 1;           \
    } while (0)

double tflop_per_image(int side) {
    const double n = static_cast<double>(side) * side;
    const double linear = 2.0 * n * kHidden * (3 * kHidden + kHidden + 2 * kInter) * kDepth;
    const double attn = 4.0 * n * n * kHidden * kDepth;
    const double rest = 2.0 * n * kRow * kHidden + 2.0 * (n / 4) * kMergedWidth * (kMergedWidth + kOut);
    return (linear + attn + rest) / 1e12;
}

}  // namespace

int main(int argc, char** argv) {
    TowerOptions opt;
    int reps = 3, max_side = 128;
    bool profile = false;
    for (int i = 1; i < argc; ++i)
        if (!std::strcmp(argv[i], "--profile")) profile = true;
    for (int i = 1; i + 1 < argc; ++i) {
        if (!std::strcmp(argv[i], "--model-dir")) opt.model_dir = argv[i + 1];
        else if (!std::strcmp(argv[i], "--reps")) reps = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--max-side")) max_side = std::atoi(argv[i + 1]);
    }
    opt.max_rows = max_side * max_side;
    auto dev = gpu::start();
    CHECK(dev);
    std::printf("%s\n", gpu::describe(*dev).c_str());
    auto stream = gpu::Stream::create();
    CHECK(stream);
    const cudaStream_t s = stream->get();
#ifdef _WIN32
    auto before = gpu::process_memory();
    CHECK(before);
#endif   // Linux does not count a process's GPU memory (src/gpu/gpu.h: process_memory is an error there)

    auto tower = Tower::load(opt, s);
    CHECK(tower);
    Tower& t = **tower;
#ifdef _WIN32
    auto after = gpu::process_memory();
    CHECK(after);
#endif
    std::printf("load %.2f s; weights %.1f MiB, workspace %.1f MiB (max %d rows, %.2f KiB per row)\n",
                t.load_seconds(), t.memory().weights / 1048576.0, t.memory().workspace / 1048576.0, t.max_rows(),
                t.memory().workspace / 1024.0 / t.max_rows());
#ifdef _WIN32
    std::printf("process GPU memory: dedicated +%.1f MiB, shared +%.1f MiB after load\n",
                (static_cast<double>(after->dedicated) - before->dedicated) / 1048576.0,
                (static_cast<double>(after->shared) - before->shared) / 1048576.0);
#else
    std::printf("process GPU memory: not counted on Linux (the tower's own sums are in the line above)\n");
#endif

    // Input rows in device memory, values in [-1, 1].
    const size_t max_values = static_cast<size_t>(t.max_rows()) * kRow;
    std::vector<float> host(max_values);
    uint32_t x = 12345;
    for (float& v : host) x = x * 1664525u + 1013904223u, v = static_cast<float>(x >> 8) / 8388608.f - 1.f;
    float* d_in = nullptr;
    if (cudaMalloc(&d_in, max_values * 4) != cudaSuccess ||
        cudaMemcpy(d_in, host.data(), max_values * 4, cudaMemcpyHostToDevice) != cudaSuccess)
        return std::printf("FAIL: input buffer\n"), 1;
    auto timer = gpu::EventTimer::create();
    CHECK(timer);

    for (int side : {28, 40, 64, 96, 128}) {
        if (side > max_side) continue;
        const Grid grid{1, side, side};
        const std::span<const Grid> grids(&grid, 1);
        auto best_of = [&](std::vector<double>& ms) -> int {
            CHECK(t.encode(d_in, true, grids, s));   // warm-up
            CHECK(stream->sync());
            ms.clear();
            for (int r = 0; r < reps; ++r) {
                CHECK(timer->start(s));
                CHECK(t.encode(d_in, true, grids, s));
                CHECK(timer->stop(s));
                auto m = timer->ms();
                CHECK(m);
                ms.push_back(*m);
            }
            std::sort(ms.begin(), ms.end());
            return 0;
        };
        std::vector<double> ms;
        if (best_of(ms)) return 1;
        // Host input: the same with the pageable float32 copy in front.
        CHECK(timer->start(s));
        CHECK(t.encode(host.data(), false, grids, s));
        CHECK(timer->stop(s));
        auto mh = timer->ms();
        CHECK(mh);
        const double tf = tflop_per_image(side);
        std::printf("%4d x %-4d patches (%5d px a side, %5d rows -> %4d tokens): best %.2f ms, median %.2f ms "
                    "(%.1f TFLOPS); host input %.2f ms\n",
                    side, side, side * kPatch, side * side, side * side / 4, ms.front(), ms[ms.size() / 2],
                    tf / (ms.front() / 1e3), *mh);
        if (profile) {   // one more encode with an event after every step
            CHECK(t.set_profile(true));
            CHECK(t.encode(d_in, true, grids, s));
            std::printf("%s", t.profile_report().c_str());
            CHECK(t.set_profile(false));
        }
    }

    // Attention alone at each size: random qkv rows, one segment, 27 launches (one per block).
    std::printf("attention kernel alone (27 launches = one tower):\n");
    for (int side : {28, 64, 128}) {
        if (side > max_side) continue;
        const int rows = side * side;
        const size_t elems = static_cast<size_t>(rows) * 3 * kHidden;
        kern::bf16_t *qkv = nullptr, *o = nullptr;
        kern::AttnTile* tiles = nullptr;
        std::vector<kern::AttnTile> ht;
        for (int q0 = 0; q0 < rows; q0 += kAttnRows) ht.push_back({0, rows, q0, 0});
        std::vector<kern::bf16_t> hq(elems);   // values of magnitude 1 to 2, random signs
        for (auto& e : hq) x = x * 1664525u + 1013904223u, e = static_cast<kern::bf16_t>(0x3f80 + ((x >> 16) & 0x7f) + ((x >> 31) << 15));
        if (cudaMalloc(&qkv, elems * 2) || cudaMalloc(&o, static_cast<size_t>(rows) * kHidden * 2) ||
            cudaMalloc(&tiles, ht.size() * sizeof(kern::AttnTile)) ||
            cudaMemcpy(qkv, hq.data(), elems * 2, cudaMemcpyHostToDevice) ||
            cudaMemcpy(tiles, ht.data(), ht.size() * sizeof(kern::AttnTile), cudaMemcpyHostToDevice))
            return std::printf("FAIL: attention buffers\n"), 1;
        if (kern::attention(qkv, tiles, static_cast<int>(ht.size()), o, s) != cudaSuccess) return 1;
        CHECK(timer->start(s));
        for (int b = 0; b < kDepth; ++b) kern::attention(qkv, tiles, static_cast<int>(ht.size()), o, s);
        CHECK(timer->stop(s));
        auto m = timer->ms();
        CHECK(m);
        const double flop = 4.0 * rows * static_cast<double>(rows) * kHidden * kDepth;
        std::printf("  %4d x %-4d: %.2f ms (%.1f TFLOPS)\n", side, side, *m, flop / (*m / 1e3) / 1e12);
        cudaFree(qkv), cudaFree(o), cudaFree(tiles);
    }
    cudaFree(d_in);
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) return std::printf("FAIL: CUDA error %s\n", cudaGetErrorString(e)), 1;
    return 0;
}
