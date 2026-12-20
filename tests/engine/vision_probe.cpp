// vision_probe.cpp - how sensitive the engine's results on an image fixture are to its own rounding (a measurement for
// tests/forward/vision T5, not a pass/fail test): the fixture (tools/ref/vision_fixtures.py) in score mode with its
// routing forced, once per KV format (BF16 cells, stage 1; int8 cells, kv8) and once with the image rows moved by one
// BF16 step in a random half of their values. Per region and at chosen cells: KL over {the fixture's 256 ids, rest}
// against the exact reference, and between the runs. Loads the model: run through tools\gpu.ps1.
//   engine_vision_probe [vision|vision_long] [--at c,c,..] [--model-dir D]
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "src/engine/core.h"
#include "src/engine/mrope.h"
#include "src/json/json.h"
#include "src/model/devdirs.h"

namespace {

using namespace fp4;
constexpr int kH = 2048, kK = engine::kScoreTop, kE = engine::kLayers * 8;

struct Tensors {
    std::string raw;
    std::map<std::string, std::pair<size_t, std::vector<int64_t>>> at;
    bool open(const std::string& path) {
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        std::fseek(f, 0, SEEK_END);
        raw.resize(static_cast<size_t>(std::ftell(f)));
        std::fseek(f, 0, SEEK_SET);
        const bool ok = std::fread(raw.data(), 1, raw.size(), f) == raw.size();
        std::fclose(f);
        if (!ok || raw.size() < 8) return false;
        uint64_t n = 0;
        std::memcpy(&n, raw.data(), 8);
        json::Document d;
        if (!d.parse(std::string_view(raw).substr(8, n))) return false;
        for (const json::Member& m : d.root().members()) {
            if (m.key == "__metadata__") continue;
            std::vector<int64_t> shape;
            for (const json::Value& s : m.value["shape"].items()) shape.push_back(s.as_int64());
            at[std::string(m.key)] = {8 + n + static_cast<size_t>(m.value["data_offsets"][0].as_int64()), shape};
        }
        return true;
    }
    template <class T>
    const T* get(const std::string& name) const {
        return reinterpret_cast<const T*>(raw.data() + at.at(name).first);
    }
    int64_t dim(const std::string& name, int i) const { return at.at(name).second.at(static_cast<size_t>(i)); }
};

// KL over {the reference's 256 ids, rest} per cell: p = the reference (lp, rest), q = the run's gather rows.
std::vector<double> kl_cells(const float* lp_ref, const float* rest_ref, const engine::ScoreRows& q, int T) {
    std::vector<double> kl(static_cast<size_t>(T));
    for (int i = 0; i < T; ++i) {
        const float* lr = lp_ref + static_cast<size_t>(i) * kK;
        const float* le = q.gather_lp.data() + static_cast<size_t>(i) * kK;
        double s = 0;
        for (int k = 0; k < kK; ++k) s += std::exp(static_cast<double>(lr[k])) * (static_cast<double>(lr[k]) - le[k]);
        const double rr = rest_ref[i], re = q.gather_rest[static_cast<size_t>(i)];
        if (rr > 0) s += rr * (std::log(rr) - std::log(std::max(re, 1e-30)));
        kl[static_cast<size_t>(i)] = s;
    }
    return kl;
}

void print_kl(const char* what, const std::vector<double>& kl, int img0, int img1, const std::vector<int>& at) {
    auto region = [&](int c0, int c1) {
        double mx = 0, sum = 0;
        int arg = -1;
        for (int i = c0; i < c1; ++i) {
            sum += kl[static_cast<size_t>(i)];
            if (kl[static_cast<size_t>(i)] > mx) mx = kl[static_cast<size_t>(i)], arg = i;
        }
        std::vector<double> v(kl.begin() + c0, kl.begin() + c1);
        std::nth_element(v.begin(), v.begin() + static_cast<long long>(v.size() / 2), v.end());
        std::printf(" | max %.2e (cell %d) mean %.2e median %.2e", mx, arg, c1 > c0 ? sum / (c1 - c0) : 0.0,
                    v.empty() ? 0.0 : v[v.size() / 2]);
    };
    std::printf("  %-34s before", what);
    region(0, img0);
    std::printf("; image");
    region(img0, img1);
    std::printf("; after");
    region(img1, static_cast<int>(kl.size()));
    std::printf("\n   ");
    for (int c : at) std::printf(" %d: %.1e", c, kl[static_cast<size_t>(c)]);
    std::printf("\n");
}

}  // namespace

int main(int argc, char** argv) {
    std::string name = "vision", model_dir = model::dev_model_dir();
    std::vector<int> at;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--at" && i + 1 < argc) {
            for (const char* p = argv[++i]; *p;) {
                at.push_back(static_cast<int>(std::strtol(p, const_cast<char**>(&p), 10)));
                while (*p == ',') ++p;
            }
        } else if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
        else name = a;
    }
    Tensors t;
    const std::string path = std::string(FP4_REPO_DIR) + "/tests/forward/fixtures/" + name + ".safetensors";
    if (!t.open(path)) return std::printf("ERROR: cannot read %s\n", path.c_str()), 1;
    const int T = static_cast<int>(t.dim("token_ids", 0));
    const std::span<const int32_t> ids(t.get<int32_t>("token_ids"), static_cast<size_t>(T));
    std::vector<engine::MediaSpan> spans;
    size_t total = 0;
    for (int s = 0; s < t.dim("spans", 0); ++s) {
        const int32_t* sp = t.get<int32_t>("spans") + 3 * s;
        spans.push_back({sp[0], sp[1], sp[2]});
        total += static_cast<size_t>(engine::span_rows(spans.back()));
    }
    const int img0 = spans.front().cell, img1 = engine::span_end(spans.back());
    const std::span<const int32_t> top_id(t.get<int32_t>("top_id"), static_cast<size_t>(T) * kK);
    const float* top_lp = t.get<float>("top_lp");
    const float* rest = t.get<float>("rest");
    std::vector<uint8_t> force(static_cast<size_t>(T) * kE);
    for (size_t i = 0; i < force.size(); ++i) force[i] = static_cast<uint8_t>(t.get<int32_t>("experts")[i]);
    const uint16_t* host_rows = t.get<uint16_t>("rows");
    // the rows moved by one BF16 step (the last mantissa bit flipped) in a random half of their values
    std::vector<uint16_t> moved(host_rows, host_rows + total * kH);
    uint32_t seed = 7;
    for (auto& v : moved)
        if (((seed = seed * 1664525u + 1013904223u) >> 31) && (v & 0x7F80) != 0x7F80) v ^= 1;
    uint16_t *dev = nullptr, *dev_moved = nullptr;
    if (cudaMalloc(&dev, total * kH * 2) != cudaSuccess || cudaMalloc(&dev_moved, total * kH * 2) != cudaSuccess ||
        cudaMemcpy(dev, host_rows, total * kH * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(dev_moved, moved.data(), total * kH * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess)   // the rows complete before the engine's stream reads them
        return std::printf("ERROR: device rows\n"), 1;
    auto rows_of = [&](uint16_t* base) {
        std::vector<const uint16_t*> r;
        size_t off = 0;
        for (const auto& s : spans) r.push_back(base + off * kH), off += static_cast<size_t>(engine::span_rows(s));
        return r;
    };
    const std::vector<const uint16_t*> r0 = rows_of(dev), r1 = rows_of(dev_moved);
    std::printf("%s: %d cells, image rows %d..%d\n", name.c_str(), T, img0, img1 - 1);
    engine::Core::pin_launch_thread();
    engine::ScoreRows base;
    for (const unsigned stage : {0u, static_cast<unsigned>(engine::kStageKv8)}) {
        engine::CoreOptions o;
        o.model_dir = model_dir;
        o.slots = 1, o.max_context = 4096, o.kv_gib = 0.5, o.score = true, o.drafter = false, o.verbose = false;
        o.debug = true;   // step_debug: decode windows with the routing forced
        o.stage2 = static_cast<int>(stage), o.prompt_k8 = 0, o.prompt_chunk = 64;
        std::string err;
        auto core = engine::Core::open(o, &err);
        if (!core) return std::printf("ERROR: %s\n", err.c_str()), 1;
        for (int run = 0; run < (stage == 0 ? 2 : 1); ++run) {
            const engine::MediaPlan plan{spans, run == 0 ? r0 : r1};
            engine::ScoreRows out;
            if (!core->reset(0, &err) || !core->score(0, ids, top_id, force, &out, &err, &plan))
                return std::printf("ERROR: score: %s\n", err.c_str()), 1;
            const std::string what = std::string(engine::stage_name(core->stage2())) + (run ? ", rows moved 1 step" : "");
            print_kl((what + " vs exact").c_str(), kl_cells(top_lp, rest, out, T), img0, img1, at);
            // the dumped cells after the image through decode windows (forced routing), as vision_tests ref does
            if (t.at.contains("positions")) {
                const int P = static_cast<int>(t.dim("positions", 0)), first = T - P;
                engine::ScoreRows pre;
                if (!core->reset(0, &err) ||
                    !core->score(0, ids.first(static_cast<size_t>(first)), top_id.first(static_cast<size_t>(first) * kK),
                                 std::span<const uint8_t>(force).first(static_cast<size_t>(first) * kE), &pre, &err, &plan))
                    return std::printf("ERROR: score: %s\n", err.c_str()), 1;
                std::vector<float> logits(engine::kVocab);
                const float* lref = t.get<float>("logits");
                const int32_t* ex = t.get<int32_t>("experts");
                std::printf("    windows, logits max |d| vs exact:");
                for (int k = 0; k < P; ++k) {
                    const int c = first + k;
                    if (!core->step_debug(0, ids[static_cast<size_t>(c)], ex + static_cast<size_t>(c) * kE, nullptr, nullptr, &err) ||
                        !core->read_logits(logits.data(), &err))
                        return std::printf("ERROR: %s\n", err.c_str()), 1;
                    double d = 0;
                    for (int v = 0; v < engine::kVocab; ++v)
                        d = std::max(d, static_cast<double>(std::fabs(logits[static_cast<size_t>(v)] -
                                                                     lref[static_cast<size_t>(k) * engine::kVocab + v])));
                    std::printf(" %d: %.3f", c, d);
                }
                std::printf("\n");
            }
            if (stage == 0 && run == 0) {
                base = out;
                continue;
            }
            // the run against the BF16-cell run: the reference's ids, the BF16 run's log p as p
            print_kl((what + " vs the stage-1 run").c_str(), kl_cells(base.gather_lp.data(), base.gather_rest.data(), out, T),
                     img0, img1, at);
        }
    }
    cudaFree(dev), cudaFree(dev_moved);
    return 0;
}
