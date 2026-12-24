// screen_test.cpp - nano_screen_test: the head screen (src/nano/head_screen.h) keeps its promise, greedy and min-p rows
// with top_p 1 get the tokens of the full head. Two parts (and the bound itself between them, bound_part):
// 1. The rescoring (k::screen_rescore, what Forward::screen_finish runs after each screened step) on a synthetic K8
//    head of 65,536 rows in mapped host memory, no model: random survivor lists for 8 rows, gathered, multiplied and
//    scattered, against the full K8 product of the same rows (the same bits, A1). Launched one by one (as the engine
//    does) and as a CUDA graph (where PDL lets a kernel start beside the one before it on any driver; launched one by
//    one under Windows and WSL it does not, on a DGX Spark it does). Each first in the form before the fix (the
//    products with PDL: they stream their first weights, the rows the gather is still writing, before their PDL wait),
//    which reports whether the race shows (information, not a failure; in the graph form under Windows it does), then
//    in the served form, which must match in every iteration.
// 2. The whole model with the reporter's options (trunk8, head8 + head screen, mtp 2 over 32,768 hot ids, copy 32,
//    kv8, moe_sparse, prompt_a8 2, prompt_moe4; 6 slots): three prompts (prose, code, a rewrite that copy drafts
//    take), --n tokens each, greedy and sampled (T 0.3, min_p 0.05, top_p 1, a seed), screened alone and five at once
//    against the same request with top_logprobs, which reads the full head (forward.h screen_margin -1).
// Exit 0/1.
// Run: pwsh -File tools\gpu.ps1 -TimeoutSec 150 build\<name>\bin\nano_screen_test.exe [--models dir] [--n 256]
//      [--iters 1500] [--kernels-only] [--no-old]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <mutex>
#include <random>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "src/kern/prod/k8.h"
#include "src/nano/dims.h"
#include "src/nano/engine.h"
#include "src/nano/head_screen.h"
#include "src/text/tokenizer.h"

namespace {

using namespace fp4;
using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

bool cuda_ok(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::printf("FAIL %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

uint16_t to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);   // round to nearest even (finite values only here)
    return static_cast<uint16_t>(u >> 16);
}

// ------------------------------------------------------------------------------------------------ part 1

struct RescoreRun {
    int iters = 0, bad_iters = 0;
    long long values = 0, bad_values = 0;
};

// Returns false on a CUDA error (printed); the counts in `out`.
bool rescore_part(int iters, bool pdl_products, bool graph, RescoreRun& out) {
    constexpr int M = 65536, K = nano::kDim, R = 8, C = 1024, cap = 4 * C;
    std::mt19937 rng(pdl_products ? 11 : 12);
    // the head: K8 codes in fragment order (any bytes 1..255 are codes of -127..127) and positive row scales, in
    // pinned mapped host memory as the head screen keeps it
    uint8_t* host = nullptr;
    if (!cuda_ok(cudaHostAlloc(reinterpret_cast<void**>(&host), kern::k8_bytes(M, K), cudaHostAllocMapped | cudaHostAllocPortable), "head"))
        return false;
    struct HostFree {
        void* p;
        ~HostFree() { cudaFreeHost(p); }
    } host_free{host};
    for (size_t i = 0; i < static_cast<size_t>(M) * K; i += 4) {
        const uint32_t v = static_cast<uint32_t>(rng());
        for (int b = 0; b < 4; ++b) host[i + b] = static_cast<uint8_t>(1 + ((v >> (8 * b)) & 255u) % 255u);
    }
    auto* hscale = reinterpret_cast<float*>(host + static_cast<size_t>(M) * K);
    std::uniform_real_distribution<float> us(0.5e-3f, 2e-3f);
    for (int r = 0; r < M; ++r) hscale[r] = us(rng);
    uint8_t* dev = nullptr;
    if (!cuda_ok(cudaHostGetDevicePointer(reinterpret_cast<void**>(&dev), host, 0), "head device pointer")) return false;
    const kern::K8Matrix head{M, K, kern::prod8_chains(nano::kVocab, K), dev, reinterpret_cast<const float*>(dev + static_cast<size_t>(M) * K)};

    // device buffers: x rows, the reference, lists, the rescoring's gathered rows and values, the logits rows
    std::vector<uint16_t> hx(static_cast<size_t>(R) * K);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : hx) v = to_bf16(nd(rng));
    uint16_t* x = nullptr;
    float *zref = nullptr, *gs = nullptr, *z = nullptr, *logits = nullptr;
    int32_t* list = nullptr;
    uint8_t* gw = nullptr;
    int32_t* plist = nullptr;   // pinned host lists
    bool ok = cuda_ok(cudaMalloc(&x, hx.size() * 2), "x") && cuda_ok(cudaMalloc(&zref, static_cast<size_t>(R) * M * 4), "reference") &&
              cuda_ok(cudaMalloc(&gs, C * 4), "gathered scales") && cuda_ok(cudaMalloc(&z, C * 4), "values") &&
              cuda_ok(cudaMalloc(&logits, static_cast<size_t>(R) * M * 4), "logits") &&
              cuda_ok(cudaMalloc(&list, static_cast<size_t>(R) * cap * 4), "lists") && cuda_ok(cudaMalloc(&gw, static_cast<size_t>(C) * K), "gathered rows") &&
              cuda_ok(cudaMallocHost(&plist, static_cast<size_t>(R) * cap * 4), "host lists");
    struct DevFree {
        std::vector<void*> d;
        void* h;
        ~DevFree() {
            for (void* p : d) cudaFree(p);
            if (h) cudaFreeHost(h);
        }
    } dev_free{{x, zref, gs, z, logits, list, gw}, plist};
    if (!ok) return false;
    cudaStream_t s = nullptr;
    if (!cuda_ok(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream")) return false;
    struct StreamFree {
        cudaStream_t s;
        ~StreamFree() { cudaStreamDestroy(s); }
    } stream_free{s};
    if (!cuda_ok(cudaMemcpyAsync(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice, s), "x copy") ||
        !cuda_ok(kern::prod8_rows(head, x, K, zref, M, R, nullptr, s, false, nullptr), "reference product"))
        return false;
    std::vector<float> ref(static_cast<size_t>(R) * M), got(static_cast<size_t>(R) * M);
    if (!cuda_ok(cudaMemcpyAsync(ref.data(), zref, ref.size() * 4, cudaMemcpyDeviceToHost, s), "reference copy") ||
        !cuda_ok(cudaStreamSynchronize(s), "reference"))
        return false;

    std::uniform_int_distribution<int> uid(0, M - 1), small(1, 200), big(201, cap), coin(0, 9);
    int32_t count[R];
    for (int it = 0; it < iters; ++it) {
        for (int r = 0; r < R; ++r) {   // mostly few survivors (one wave of the gather, as greedy rows have), some many
            const int c = coin(rng) < 8 ? small(rng) : big(rng);
            count[r] = c;
            int32_t* l = plist + static_cast<size_t>(r) * cap;
            for (int k = 0; k < c; ++k) l[k] = uid(rng);
            for (int k = c; k < (c + 15) / 16 * 16 && k < cap; ++k) l[k] = l[0];   // screen_finish's padding
        }
        // as Forward::screen_finish: after the step's sync, the batches, then a sync
        if (!cuda_ok(cudaMemcpyAsync(list, plist, static_cast<size_t>(R) * cap * 4, cudaMemcpyHostToDevice, s), "lists copy") ||
            !cuda_ok(cudaMemsetAsync(logits, 0xff, static_cast<size_t>(R) * M * 4, s), "logits poison") ||
            !cuda_ok(cudaStreamSynchronize(s), "lists"))
            return false;
        if (graph) {   // the same launches as one CUDA graph (PDL edges between its kernel nodes)
            cudaGraph_t gr = nullptr;
            cudaGraphExec_t ge = nullptr;
            if (!cuda_ok(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "capture") ||
                !cuda_ok(nano::k::screen_rescore(head, list, cap, count, R, C, x, K, gw, gs, z, logits, M, s, pdl_products), "screen_rescore") ||
                !cuda_ok(cudaStreamEndCapture(s, &gr), "capture end") || !cuda_ok(cudaGraphInstantiate(&ge, gr, 0), "instantiate"))
                return false;
            cudaGraphDestroy(gr);
            const bool launched = cuda_ok(cudaGraphLaunch(ge, s), "graph launch") && cuda_ok(cudaStreamSynchronize(s), "graph");
            cudaGraphExecDestroy(ge);
            if (!launched) return false;
        } else if (!cuda_ok(nano::k::screen_rescore(head, list, cap, count, R, C, x, K, gw, gs, z, logits, M, s, pdl_products), "screen_rescore")) {
            return false;
        }
        if (!cuda_ok(cudaStreamSynchronize(s), "rescoring") ||
            !cuda_ok(cudaMemcpy(got.data(), logits, got.size() * 4, cudaMemcpyDeviceToHost), "logits copy"))
            return false;
        long long bad = 0;
        for (int r = 0; r < R; ++r)
            for (int k = 0; k < count[r]; ++k) {
                const size_t at = static_cast<size_t>(r) * M + static_cast<size_t>(plist[static_cast<size_t>(r) * cap + k]);
                bad += std::memcmp(&got[at], &ref[at], 4) != 0;
                ++out.values;
            }
        out.bad_values += bad;
        out.bad_iters += bad > 0;
        ++out.iters;
    }
    return true;
}

// ------------------------------------------------------------------------------------------------ part 1b

// The bound itself (head_screen.h), for both screen forms: a synthetic K8 head of the vocabulary's size in device
// memory (codes of a triangular spread, row scales 0.5e-3 .. 2e-3), the screen built by head_screen_build (int4, lever
// 92; NVFP4), 160 random bf16 rows. Every id's screened value y (k::screen_product at 160 rows) against the K8
// product z (kern::prod8_rows): |z - y| <= E_v X_r for every id and row, and k::screen_product at 8, 24, 48, 80 and
// 112 rows (every launch form, lever 93) gives each of its rows the bits it has at 160. Returns false on a CUDA error.
bool bound_part(bool& good) {
    constexpr int M = nano::kVocab, K = nano::kDim, R = 160;
    std::vector<uint8_t> hw(kern::k8_bytes(M, K));
    uint64_t z = 0x9E3779B97F4A7C15ull;
    for (size_t i = 0; i < static_cast<size_t>(M) * K; i += 4) {   // four codes of (a + b - 255) / 2 + 128 (1 .. 255)
        z ^= z << 13, z ^= z >> 7, z ^= z << 17;
        for (int b = 0; b < 4; ++b) {
            const int a = static_cast<int>((z >> (16 * b)) & 255u), c = static_cast<int>((z >> (16 * b + 8)) & 255u);
            hw[i + b] = static_cast<uint8_t>((a + c - 255) / 2 + 128);
        }
    }
    auto* hscale = reinterpret_cast<float*>(hw.data() + static_cast<size_t>(M) * K);
    std::mt19937 rng(21);
    std::uniform_real_distribution<float> us(0.5e-3f, 2e-3f);
    for (int r = 0; r < M; ++r) hscale[r] = us(rng);
    std::vector<uint16_t> hx(static_cast<size_t>(R) * K);
    std::normal_distribution<float> nd(0.f, 2.f);
    for (auto& v : hx) v = to_bf16(nd(rng));

    uint8_t *w = nullptr, *region = nullptr;
    uint16_t *x = nullptr, *x16 = nullptr;
    float *zd = nullptr, *yd = nullptr, *xn = nullptr;
    int32_t* count = nullptr;
    bool ok = cuda_ok(cudaMalloc(&w, hw.size()), "bound head") && cuda_ok(cudaMalloc(&region, nano::head_screen_bytes()), "bound screen") &&
              cuda_ok(cudaMalloc(&x, hx.size() * 2), "bound x") && cuda_ok(cudaMalloc(&x16, hx.size() * 2), "bound x16") &&
              cuda_ok(cudaMalloc(&zd, static_cast<size_t>(R) * M * 4), "bound z") && cuda_ok(cudaMalloc(&yd, static_cast<size_t>(R) * M * 4), "bound y") &&
              cuda_ok(cudaMalloc(&xn, R * 4), "bound X") && cuda_ok(cudaMalloc(&count, R * 4), "bound counts");
    struct DevFree {
        std::vector<void*> d;
        ~DevFree() {
            for (void* p : d) cudaFree(p);
        }
    } dev_free{{w, region, x, x16, zd, yd, xn, count}};
    if (!ok) return false;
    cudaStream_t s = nullptr;
    if (!cuda_ok(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "bound stream")) return false;
    struct StreamFree {
        cudaStream_t s;
        ~StreamFree() { cudaStreamDestroy(s); }
    } stream_free{s};
    const kern::K8Matrix head{M, K, kern::prod8_chains(M, K), w, reinterpret_cast<const float*>(w + static_cast<size_t>(M) * K)};
    std::vector<float> zh(static_cast<size_t>(R) * M), y160(zh.size()), yn(zh.size()), bound(M), X(R);
    if (!cuda_ok(cudaMemcpyAsync(w, hw.data(), hw.size(), cudaMemcpyHostToDevice, s), "bound head copy") ||
        !cuda_ok(cudaMemcpyAsync(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice, s), "bound x copy") ||
        !cuda_ok(kern::prod8_rows(head, x, K, zd, M, R, nullptr, s, false, nullptr), "bound K8 product") ||
        !cuda_ok(nano::k::screen_prep(x, R, x16, xn, count, s), "bound rows") ||
        !cuda_ok(cudaMemcpyAsync(zh.data(), zd, zh.size() * 4, cudaMemcpyDeviceToHost, s), "bound z copy") ||
        !cuda_ok(cudaMemcpyAsync(X.data(), xn, R * 4, cudaMemcpyDeviceToHost, s), "bound X copy") || !cuda_ok(cudaStreamSynchronize(s), "bound"))
        return false;
    double mean_e[2] = {0, 0};
    for (int i4 = 1; i4 >= 0; --i4) {
        const char* form = i4 ? "int4" : "NVFP4";
        nano::HeadScreen hs;
        if (!cuda_ok(nano::head_screen_build(head, region, hs, s, i4 != 0), "head_screen_build") ||
            !cuda_ok(nano::k::screen_product(hs, x16, R, yd, M, s), "screen_product") ||
            !cuda_ok(cudaMemcpyAsync(y160.data(), yd, y160.size() * 4, cudaMemcpyDeviceToHost, s), "bound y copy") ||
            !cuda_ok(cudaMemcpyAsync(bound.data(), hs.bound, M * 4, cudaMemcpyDeviceToHost, s), "bound E copy") ||
            !cuda_ok(cudaStreamSynchronize(s), "bound screen"))
            return false;
        const bool fmt_ok = hs.m.fmt == (i4 ? kern::WFmt::int4 : kern::WFmt::nvfp4);
        long long over = 0;
        double worst = 0;
        for (int r = 0; r < R; ++r)
            for (int v = 0; v < M; ++v) {
                const size_t at = static_cast<size_t>(r) * M + v;
                const double d = std::fabs(static_cast<double>(zh[at]) - static_cast<double>(y160[at]));
                const double lim = static_cast<double>(bound[v]) * static_cast<double>(X[r]);
                over += !(d <= lim);
                worst = std::max(worst, d / lim);
            }
        for (float e : bound) mean_e[i4] += e;
        mean_e[i4] /= M;
        int bad_n = 0;
        for (int n : {8, 24, 48, 80, 112}) {
            if (!cuda_ok(nano::k::screen_product(hs, x16, n, yd, M, s), "screen_product") ||
                !cuda_ok(cudaMemcpyAsync(yn.data(), yd, static_cast<size_t>(n) * M * 4, cudaMemcpyDeviceToHost, s), "bound y copy") ||
                !cuda_ok(cudaStreamSynchronize(s), "bound rows"))
                return false;
            if (std::memcmp(yn.data(), y160.data(), static_cast<size_t>(n) * M * 4) != 0) ++bad_n;
        }
        const bool pass = fmt_ok && over == 0 && bad_n == 0;
        good = good && pass;
        std::printf("%s bound (%s screen, synthetic K8 head): %lld of %lld values beyond E_v X (largest |z - y| / E_v X %.3f), mean E_v %.4f; "
                    "8, 24, 48, 80, 112 rows %s\n",
                    pass ? "ok  " : "FAIL", form, over, static_cast<long long>(R) * M, worst, mean_e[i4],
                    bad_n ? "NOT the bits of 160 rows" : "with the bits of 160 rows");
    }
    std::printf("info mean E_v int4 / NVFP4 %.3f\n", mean_e[1] / mean_e[0]);
    return true;
}

// ------------------------------------------------------------------------------------------------ part 2

class Collect final : public Sink {
public:
    void progress(const Progress&) override {}
    void tokens(std::span<const int32_t> ids, std::span<const TokenInfo>) override {
        std::lock_guard lock(mu_);
        out.insert(out.end(), ids.begin(), ids.end());
    }
    void done(Finish f) override {
        std::lock_guard lock(mu_);
        fin = f;
        finished = true;
        cv_.notify_all();
    }
    bool wait(int seconds) {
        std::unique_lock lock(mu_);
        return cv_.wait_for(lock, std::chrono::seconds(seconds), [&] { return finished; });
    }
    std::vector<int32_t> out;
    Finish fin;
    bool finished = false;

private:
    std::mutex mu_;
    std::condition_variable cv_;
};

// The rewrite's code (copy drafts take its unchanged lines).
const char* kCode = R"(struct Counter {
    std::vector<int> buckets;
    int count = 0;
    void add(int v) {
        if (v < 0) return;
        if (static_cast<size_t>(v) >= buckets.size()) buckets.resize(static_cast<size_t>(v) + 1, 0);
        ++buckets[static_cast<size_t>(v)];
        ++count;
    }
    int most() const {
        int best = 0;
        for (size_t i = 1; i < buckets.size(); ++i)
            if (buckets[i] > buckets[static_cast<size_t>(best)]) best = static_cast<int>(i);
        return best;
    }
    double mean() const {
        if (count == 0) return 0.0;
        double sum = 0.0;
        for (size_t i = 0; i < buckets.size(); ++i) sum += static_cast<double>(i) * buckets[i];
        return sum / count;
    }
    void clear() {
        buckets.clear();
        count = 0;
    }
};)";

int engine_part(const std::string& models, int n) {
    nano::EngineOptions o;
    if (!models.empty()) o.model_dir = models;
    text::Tokenizer tok;
    std::string terr;
    if (!tok.load(o.model_dir, &terr)) return std::printf("FAIL tokenizer: %s\n", terr.c_str()), 1;
    const std::string head = "<s>[INST]", tail = "[/INST]";
    const std::string texts[3] = {
        "Explain in about 150 words why the sky is blue.",
        "Write a C++ function that parses an ISO 8601 date string into a struct with year, month, day, hour, minute and "
        "second, and explain each step.",
        std::string("```cpp\n") + kCode + "\n```\n\nReturn this code unchanged except that every `count` is renamed to `total`. Output only the code.",
    };
    std::vector<int32_t> prompts[3];
    for (int p = 0; p < 3; ++p) tok.encode_with_special(head + texts[p] + tail, prompts[p]);

    o.max_context = 4096;
    o.slots = 6;
    o.trunk8 = o.head8 = true;
    o.head_screen = 16384;
    o.mtp = 2;
    o.mtp_hot = 32768;
    o.copy = 32;
    o.kv8 = true;
    o.moe_sparse = true;
    o.prompt_a8 = 2;
    o.prompt_moe4 = true;
    const auto t0 = Clock::now();
    auto eng = nano::open_engine(o);
    if (!eng) return std::printf("FAIL open: %s\n", eng.error().message.c_str()), 1;
    Engine& E = **eng;
    std::printf("engine: trunk8, head8 + head screen 16384, mtp 2 (hot 32768), copy 32, kv8, moe_sparse, prompt_a8 2, prompt_moe4, "
                "6 slots; open %.1f s\n", ms_since(t0) / 1000.0);

    Sampling greedy;
    greedy.temperature = 0.0f;
    Sampling sampled;
    sampled.temperature = 0.3f, sampled.min_p = 0.05f, sampled.top_p = 1.0f, sampled.seed = 42;
    struct Kind {
        const char* name;
        Sampling sp;
    };
    const Kind kinds[2] = {{"greedy", greedy}, {"sampled (T 0.3, min_p 0.05, seed 42)", sampled}};
    // one wave of requests at once; top_lp >= 0: the full head for the whole step
    auto wave = [&](const std::vector<int>& which, const Sampling& sp, int top_lp, std::vector<std::vector<int32_t>>& outs, double& tok_s) -> bool {
        std::vector<Collect> sinks(which.size());
        for (size_t k = 0; k < which.size(); ++k) {
            RequestSpec r;
            r.ids = prompts[which[k]];
            r.sampling = sp;
            r.max_tokens = n;
            r.top_logprobs = top_lp;
            if (!E.submit(r, &sinks[k])) return std::printf("FAIL submit\n"), false;
        }
        outs.assign(which.size(), {});
        double toks = 0, ms = 0;
        for (size_t k = 0; k < which.size(); ++k) {
            if (!sinks[k].wait(120)) return std::printf("FAIL a request did not finish\n"), false;
            if (sinks[k].fin.reason == FinishReason::error) return std::printf("FAIL a request ended with an error\n"), false;
            outs[k] = sinks[k].out;
            toks += sinks[k].fin.predicted_n;
            ms = std::max(ms, sinks[k].fin.predicted_ms);
        }
        tok_s = ms > 0 ? toks * 1000.0 / ms : 0;
        return true;
    };
    bool ok = true;
    int same = 0, total = 0;
    for (const Kind& kd : kinds) {
        std::vector<std::vector<int32_t>> ref(3);
        for (int p = 0; p < 3; ++p) {
            std::vector<std::vector<int32_t>> o1;
            double ts = 0;
            if (!wave({p}, kd.sp, 0, o1, ts)) return 1;
            ref[static_cast<size_t>(p)] = o1[0];
        }
        auto first_diff = [](const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
            size_t i = 0;
            while (i < a.size() && i < b.size() && a[i] == b[i]) ++i;
            return i;
        };
        for (int p = 0; p < 3; ++p) {   // alone
            std::vector<std::vector<int32_t>> o1;
            double ts = 0;
            if (!wave({p}, kd.sp, -1, o1, ts)) return 1;
            const bool eq = o1[0] == ref[static_cast<size_t>(p)];
            same += eq, ++total, ok = ok && eq;
            std::printf("%s %s, prompt %d alone: %zu tokens (%.0f tok/s)%s\n", eq ? "ok  " : "FAIL", kd.name, p, o1[0].size(), ts,
                        eq ? ", the full head's" : std::format(", differs from the full head's at token {}", first_diff(o1[0], ref[static_cast<size_t>(p)])).c_str());
        }
        const std::vector<int> five = {0, 1, 2, 0, 1};
        std::vector<std::vector<int32_t>> o5;
        double ts = 0;
        if (!wave(five, kd.sp, -1, o5, ts)) return 1;
        int eq5 = 0;
        for (size_t k = 0; k < five.size(); ++k) eq5 += o5[k] == ref[static_cast<size_t>(five[k])];
        same += eq5, total += 5, ok = ok && eq5 == 5;
        std::printf("%s %s, five at once: %d of 5 the full head's tokens (%.0f tok/s in all)\n", eq5 == 5 ? "ok  " : "FAIL", kd.name, eq5, ts);
    }
    std::printf("%s screened requests with the full head's tokens: %d of %d (%d tokens at most each, %.1f s in all)\n", ok ? "ok  " : "FAIL", same,
                total, n, ms_since(t0) / 1000.0);
    return ok ? 0 : 1;
}

int run(int argc, char** argv) {
    std::string models;
    int n = 256, iters = 1500;
    bool kernels_only = false, old = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const bool has = i + 1 < argc;
        if (a == "--models" && has) models = argv[++i];
        else if (a == "--n" && has) n = std::atoi(argv[++i]);
        else if (a == "--iters" && has) iters = std::atoi(argv[++i]);
        else if (a == "--kernels-only") kernels_only = true;
        else if (a == "--no-old") old = false;
        else return std::printf("FAIL unknown argument %s\n", a.c_str()), 1;
    }
    bool ok = true;
    // the launches one by one (as Forward::screen_finish makes them), then as one CUDA graph, where PDL edges let a
    // kernel start beside the one before it on any driver: the form before the fix only informs, the served form must
    // be exact in both
    for (int graph = 0; graph < 2; ++graph) {
        const char* form = graph ? "as a CUDA graph" : "launched one by one";
        const int it = graph ? std::max(1, iters / 5) : iters;   // a capture per iteration
        if (old) {
            RescoreRun r;
            const auto t0 = Clock::now();
            if (!rescore_part(it, true, graph != 0, r)) return 1;
            std::printf("info rescoring %s, products with PDL (the form before the fix): %d of %d iterations with wrong values (%lld of %lld values), "
                        "%.1f s%s\n", form, r.bad_iters, r.iters, r.bad_values, r.values, ms_since(t0) / 1000.0,
                        r.bad_iters ? ": the race shows here" : ": the race did not show here");
        }
        RescoreRun r;
        const auto t0 = Clock::now();
        if (!rescore_part(it, false, graph != 0, r)) return 1;
        const bool good = r.bad_iters == 0 && r.values > 0;
        ok = ok && good;
        std::printf("%s rescoring %s as served (k::screen_rescore): %d of %d iterations with wrong values (%lld of %lld values), %.1f s\n",
                    good ? "ok  " : "FAIL", form, r.bad_iters, r.iters, r.bad_values, r.values, ms_since(t0) / 1000.0);
    }
    {
        const auto t0 = Clock::now();
        if (!bound_part(ok)) return 1;
        std::printf("info bound part %.1f s\n", ms_since(t0) / 1000.0);
    }
    if (!kernels_only && engine_part(models, n) != 0) ok = false;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) { return run(argc, argv); }
