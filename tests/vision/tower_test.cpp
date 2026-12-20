// tower_test.cpp - the GPU vision tower against the float64 numpy reference (tools/vision/vision_ref.py golden):
// each golden case alone, all cases in one batched call, and the device-input path. Prints every number it checks;
// exit 0 when all pass. Tolerances and why: docs/spec/18-vision-tower.md section 6.
//
// usage: vision_tower [--golden FILE] [--model-dir DIR]     (through tools\gpu.ps1)
//        a golden file written with --debug also holds <case>.h0 / .h1 / .h27: the residual stream is shown too.
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "src/gpu/gpu.h"
#include "src/gpu/stream.h"
#include "src/vision/tower.h"
#include "tests/vision/golden.h"

using namespace fp4;
using namespace fp4::vision;

namespace {

// BF16 everywhere a product reads its input: about 1 % relative RMS from the exact result (the reference's own
// BF16 emulation lies 0.84-1.11 % away, min row cosine 0.99938; the GPU 0.6-1.0 %, min 0.9989). A layout, rotary or
// segment mistake gives a relative RMS of 0.48 or more and cosines of 0.25-0.51 (spec 18 section 6.3). The limits
// leave about 2x room above the measured spread; a few rows of small norm decide the minimum cosine.
constexpr double kMaxRelRms = 0.025;
constexpr double kMinCos = 0.995;
constexpr double kMaxRelMax = 0.05;

int failures = 0;

void report(const char* what, const test::Diff& d, bool strict = true) {
    const bool ok = !strict || (d.rel_rms <= kMaxRelRms && d.min_cos >= kMinCos && d.rel_max() <= kMaxRelMax);
    std::printf("  %-34s max abs %.3e  max abs/max|ref| %.4f  rel rms %.4f  row cosine min %.6f (row %d) mean %.6f  %s\n",
                what, d.max_abs, d.rel_max(), d.rel_rms, d.min_cos, d.worst_row, d.mean_cos,
                ok ? (strict ? "ok" : "(info)") : "FAIL");
    if (!ok) ++failures;
}

std::vector<float> to_input(const test::Tensor& u8) {
    std::vector<float> x(static_cast<size_t>(u8.elements()));
    const auto* p = u8.as<uint8_t>();
    for (size_t i = 0; i < x.size(); ++i) x[i] = (static_cast<float>(p[i]) - 127.5f) / 127.5f;   // spec 17 4.3
    return x;
}

}  // namespace

int main(int argc, char** argv) {
    std::filesystem::path golden = std::filesystem::path(FP4_REPO_DIR) / "tests/vision/data/golden.safetensors";
    TowerOptions opt;
    opt.max_rows = 2048;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--golden")) golden = argv[i + 1];
        else if (!std::strcmp(argv[i], "--model-dir")) opt.model_dir = argv[i + 1];
    }
    auto dev = gpu::start();
    if (!dev) return std::printf("FAIL: %s\n", dev.error().message.c_str()), 1;
    auto stream = gpu::Stream::create();
    if (!stream) return std::printf("FAIL: %s\n", stream.error().message.c_str()), 1;
    const cudaStream_t s = stream->get();

    auto g = test::read_safetensors(golden);
    if (!g) return std::printf("FAIL: %s\n", g.error().message.c_str()), 1;
    auto tower = Tower::load(opt, s);
    if (!tower) return std::printf("FAIL: %s\n", tower.error().message.c_str()), 1;
    Tower& t = **tower;
    std::printf("vision tower loaded in %.2f s: weights %.1f MiB, workspace %.1f MiB for %d rows; golden %s\n",
                t.load_seconds(), t.memory().weights / 1048576.0, t.memory().workspace / 1048576.0, t.max_rows(),
                golden.string().c_str());

    struct Case {
        std::string name;
        Grid grid;
        std::vector<float> input;
        const test::Tensor* ref;
        std::vector<float> got;
    };
    std::vector<Case> cases;
    for (const char* name : {"a", "b", "c"}) {
        const std::string n(name);
        const auto gi = g->find(n + ".grid"), pi = g->find(n + ".patches"), oi = g->find(n + ".out");
        if (gi == g->end() || pi == g->end() || oi == g->end())
            return std::printf("FAIL: case %s missing from the golden file\n", name), 1;
        const int64_t* gr = gi->second.as<int64_t>();
        cases.push_back({n, Grid{static_cast<int>(gr[0]), static_cast<int>(gr[1]), static_cast<int>(gr[2])},
                         to_input(pi->second), &oi->second, {}});
    }

    std::printf("each case alone (host input):\n");
    for (Case& c : cases) {
        auto tokens = t.encode(c.input.data(), false, std::span<const Grid>(&c.grid, 1), s);
        if (!tokens) return std::printf("FAIL: %s\n", tokens.error().message.c_str()), 1;
        if (*tokens != c.ref->shape[0] || c.ref->shape[1] != kOut)
            return std::printf("FAIL: case %s: %d tokens, golden has %lld\n", c.name.c_str(), *tokens,
                               static_cast<long long>(c.ref->shape[0])), 1;
        c.got.resize(static_cast<size_t>(*tokens) * kOut);
        if (auto r = t.copy_output(c.got.data(), *tokens, s); !r) return std::printf("FAIL: %s\n", r.error().message.c_str()), 1;
        const std::string what = std::format("case {} grid {}x{}x{} ({} tokens)", c.name, c.grid.t, c.grid.h, c.grid.w, *tokens);
        report(what.c_str(), test::compare(c.got.data(), c.ref->as<float>(), *tokens, kOut));
    }

    std::printf("all cases in one call (batched, host input):\n");
    {
        std::vector<float> all;
        std::vector<Grid> grids;
        for (const Case& c : cases) all.insert(all.end(), c.input.begin(), c.input.end()), grids.push_back(c.grid);
        auto tokens = t.encode(all.data(), false, grids, s);
        if (!tokens) return std::printf("FAIL: %s\n", tokens.error().message.c_str()), 1;
        std::vector<float> got(static_cast<size_t>(*tokens) * kOut);
        if (auto r = t.copy_output(got.data(), *tokens, s); !r) return std::printf("FAIL: %s\n", r.error().message.c_str()), 1;
        size_t at = 0;
        for (const Case& c : cases) {
            const int n = static_cast<int>(c.ref->shape[0]);
            const std::string w1 = std::format("batch slice {} vs golden", c.name);
            report(w1.c_str(), test::compare(got.data() + at, c.ref->as<float>(), n, kOut));
            const std::string w2 = std::format("batch slice {} vs alone", c.name);
            report(w2.c_str(), test::compare(got.data() + at, c.got.data(), n, kOut), false);
            at += static_cast<size_t>(n) * kOut;
        }
    }

    std::printf("device input (case b):\n");
    {
        const Case& c = cases[1];
        float* d = nullptr;
        const size_t bytes = c.input.size() * sizeof(float);
        if (cudaMalloc(&d, bytes) != cudaSuccess || cudaMemcpy(d, c.input.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess)
            return std::printf("FAIL: device input buffer\n"), 1;
        auto tokens = t.encode(d, true, std::span<const Grid>(&c.grid, 1), s);
        std::vector<float> got(c.got.size());
        if (!tokens || !t.copy_output(got.data(), *tokens, s)) return std::printf("FAIL: device-input encode\n"), 1;
        cudaFree(d);
        const bool same = std::memcmp(got.data(), c.got.data(), got.size() * sizeof(float)) == 0;
        std::printf("  device input gives the same bits as host input: %s\n", same ? "ok" : "FAIL");
        if (!same) ++failures;
    }

    for (const Case& c : cases) {
        if (!g->contains(c.name + ".h0")) continue;
        std::printf("residual stream of case %s (debug golden):\n", c.name.c_str());
        const int rows = static_cast<int>(rows_of(c.grid));
        std::vector<float> h(static_cast<size_t>(rows) * kHidden);
        for (int blocks : {0, 1, kDepth}) {
            const auto it = g->find(std::format("{}.h{}", c.name, blocks));
            if (it == g->end()) continue;
            auto r = t.encode(c.input.data(), false, std::span<const Grid>(&c.grid, 1), s, blocks);
            if (!r || cudaMemcpyAsync(h.data(), t.hidden(), h.size() * 4, cudaMemcpyDeviceToHost, s) != cudaSuccess ||
                cudaStreamSynchronize(s) != cudaSuccess)
                return std::printf("FAIL: hidden after %d blocks\n", blocks), 1;
            const std::string what = std::format("after {} blocks", blocks);
            report(what.c_str(), test::compare(h.data(), it->second.as<float>(), rows, kHidden), false);
        }
    }

    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) return std::printf("FAIL: CUDA error %s\n", cudaGetErrorString(e)), 1;
    std::printf("thresholds: rel rms <= %.3f, row cosine >= %.3f, max abs/max|ref| <= %.3f\n", kMaxRelRms, kMinCos,
                kMaxRelMax);
    std::printf("%s (%d failed)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
