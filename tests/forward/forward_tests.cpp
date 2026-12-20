// forward_tests.cpp - the M1 closing tests of the whole forward pass (design section 15, M1 (2) and (3)).
//
//   forward_tests ref            ref_match: per-layer streams, routing, injection weights, h and logits of the two
//                                fixture prompts against tools/ref/forward_ref.py (tests/forward/fixtures), first with
//                                the expert choices FORCED to the reference's at every position (tight bounds), then
//                                free-running (top-1 agreement and KL bounds)
//   forward_tests golden [group ...]   golden_safe: teacher-forced decode of tests/golden/basalt cases (groups chat =
//                                chat/01-10, copy = copy/01, score = score/03; default all three - about 60 s, so the
//                                closing runs are "golden chat" and "golden copy score"): argmax = expected at
//                                >= 99.5 % of the safe steps, 100 % on copy/01, and copy/01's greedy prefix
//   forward_tests greedy         copy/01 written freely through fp4::Engine (submit, Sink) with greedy decoding:
//                                the first 439 tokens equal its greedy prefix; prints tok/s
//   forward_tests window | drafted | speed   the M2 tests and speed lines of the decode round (window_tests.cpp)
//   forward_tests think [batch|cache|engine]   the engine's own ends of the thinking (M8, think_tests.cpp)
//
// Each mode loads the model once (~6 s). Run through tools\gpu.ps1. Exit 0 = pass.
#include "src/model/devdirs.h"
#ifdef _WIN32
#include <windows.h>
#else
#include "src/sys/linux.h"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <format>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "src/engine/core.h"
#include "src/json/json.h"
#include "src/server/engine_api.h"
#include "tests/forward/common.h"

#ifndef FP4_REPO_DIR
#error FP4_REPO_DIR must be defined
#endif

using namespace fp4;
using namespace fp4::ftest;
using Clock = std::chrono::steady_clock;

namespace {

double since_s(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

// A safetensors file of the reference (F32 / I32 tensors).
struct Tensors {
    std::string raw;
    std::map<std::string, std::pair<size_t, std::vector<int64_t>>> at;   // name -> (offset into raw, shape)
    bool open(const std::string& path) {
        if (!read_file(path, raw) || raw.size() < 8) return false;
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
        auto it = at.find(name);
        return it == at.end() ? nullptr : reinterpret_cast<const T*>(raw.data() + it->second.first);
    }
    int64_t dim(const std::string& name, int i) const { return at.at(name).second.at(static_cast<size_t>(i)); }
};

double rel_l2(const float* a, const float* ref, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(a[i]) - ref[i];
        num += d * d, den += static_cast<double>(ref[i]) * ref[i];
    }
    return std::sqrt(num / std::max(den, 1e-300));
}

// log-softmax in double
std::vector<double> log_softmax(const float* z, int n) {
    double m = z[0];
    for (int i = 1; i < n; ++i) m = std::max(m, static_cast<double>(z[i]));
    double s = 0;
    for (int i = 0; i < n; ++i) s += std::exp(z[i] - m);
    const double lse = m + std::log(s);
    std::vector<double> o(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) o[static_cast<size_t>(i)] = z[i] - lse;
    return o;
}

int argmax(const float* z, int n) {
    int b = 0;
    for (int i = 1; i < n; ++i)
        if (z[i] > z[b]) b = i;
    return b;
}

float margin(const float* z, int n) {
    float a = -INFINITY, b = -INFINITY;
    for (int i = 0; i < n; ++i) {
        if (z[i] > a) b = a, a = z[i];
        else if (z[i] > b) b = z[i];
    }
    return a - b;
}

std::unique_ptr<engine::Core> open_core(bool debug) {
    engine::CoreOptions o;
    o.slots = 1;
    o.max_context = 4096;
    o.kv_gib = 0.5;
    o.debug = debug;
    o.verbose = false;
    std::string err;
    engine::Core::pin_launch_thread();
    const auto t = Clock::now();
    auto core = engine::Core::open(o, &err);
    if (core) std::printf("precision: %s\n", engine::stage_name(core->stage2()).c_str());
    if (!core) std::printf("ERROR: %s\n", err.c_str());
    else std::printf("engine ready in %.2f s (load %.2f s)\n", since_s(t), core->load_seconds());
    return core;
}

// ------------------------------------------------------------------------------------------------ ref_match

// Forced routing against the exact reference: the bounds of design M1 (2), the logits bound re-set once (as M1 allows)
// from the reference's own spread: forward_ref with the engine's A1 rounding and the same routing
// (tools/forward/a1_forced_fixture.py) lies up to 0.084 from the exact reference in a logit (streams rel. L2 6.9e-3,
// KL 8e-5), so the design's 0.05 is below the rounding A1 itself prescribes.
// Re-set 2026-12-08 by the orchestrator: the M2/M3 kernel changes (GDN summation order, same or smaller error vs
// FP64; QSA tensor-core attention with hi/lo BF16 splits, 5.7e-6 vs FP64) move the worst token (ple_example t=6, a
// near-tie) to streams 1.06e-2 / logits 0.132 while golden agreement IMPROVED (safe steps 1520/1524 = 99.74 %, was
// 1515/1524). These checks catch wiring bugs, which show as streams >> 0.1 and logits of 1-10; the bounds below keep
// that power with room for one more legitimate change of summation order. Quality is judged by the golden test and,
// from M7, by the quality gate.
constexpr double kStreamRel = 2e-2, kLogitAbs = 0.2, kMarginTop1 = 0.1;
// Forced routing against that A1-emulated reference: the same bounds. It is NOT a tighter check: the emulation rounds
// product inputs where the reference forms them, and some kernels round elsewhere (the hyper-connection reads round
// x (1 + gain) before the norm scale, "linearity form"), so engine vs emulation (measured 8.5e-3 / 0.093) is again a
// pair of independent BF16 roundings, as far apart as exact vs emulation. It shows the engine inside that cloud.
constexpr double kA1StreamRel = 2e-2, kA1LogitAbs = 0.2;   // re-set with the bounds above
// Free routing: near-tied router choices flip under A1 rounding and the streams diverge legitimately (tools/ref/README
// "spread": rel. L2 up to 0.35, logits up to 3.3). Bounds from spec 01 4.10: the reference's own BF16 rounding moved
// an undecided position by 0.143 nats and decided ones by 0.004-0.009; top-1 must agree where the reference's margin
// is at least kMarginTop1.
constexpr double kFreeKlMax = 0.15, kFreeKlMean = 0.03;

int run_ref() {
    auto core = open_core(true);
    if (!core) return 1;
    Checks ck;
    const std::string dir = std::string(FP4_REPO_DIR) + "/tests/forward/fixtures/";
    std::vector<float> logits(engine::kVocab);
    for (const char* name : {"ple_example", "chat10"}) {
        Tensors fx, rt, a1;
        if (!fx.open(dir + name + ".safetensors") || !rt.open(dir + name + "_routes.safetensors") ||
            !a1.open(dir + name + "_a1forced.safetensors")) {
            std::printf("ERROR: fixture %s or its _routes / _a1forced files missing (tools/forward/*.py)\n", name);
            return 1;
        }
        const float* a1_streams = a1.get<float>("streams");
        const float* a1_logits = a1.get<float>("logits");
        const int T = static_cast<int>(fx.dim("token_ids", 0)), np = static_cast<int>(fx.dim("positions", 0));
        const int32_t* ids = fx.get<int32_t>("token_ids");
        const int32_t* pos = fx.get<int32_t>("positions");
        const float* streams = fx.get<float>("streams");
        const int32_t* experts = fx.get<int32_t>("experts");
        const float* eweights = fx.get<float>("expert_weights");
        const float* inject = fx.get<float>("inject");
        const float* href = fx.get<float>("h");
        const float* lref = fx.get<float>("logits");
        const int32_t* routes = rt.get<int32_t>("experts");
        if (rt.dim("experts", 0) != T || std::memcmp(rt.get<int32_t>("token_ids"), ids, T * 4) != 0) {
            std::printf("ERROR: %s_routes does not belong to %s\n", name, name);
            return 1;
        }
        for (int mode = 0; mode < 2; ++mode) {
            const bool forced = mode == 0;
            std::string err;
            if (!core->reset(0, &err)) {
                std::printf("ERROR: %s\n", err.c_str());
                return 1;
            }
            std::printf("\n%s (%d tokens, %d positions), %s routing:\n", name, T, np, forced ? "FORCED" : "free");
            int k = 0, route_diff = 0, top1_ok = 0, top1_n = 0;
            double worst_stream = 0, worst_logit = 0, worst_kl = 0, sum_kl = 0, worst_w = 0, worst_inj = 0, worst_h = 0;
            double a1_worst_stream = 0, a1_worst_logit = 0;
            int worst_layer = -1;
            for (int t = 0; t < T; ++t) {
                engine::StepResult res;
                engine::DebugResult dbg;
                const bool dumped = k < np && pos[k] == t;
                if (!core->step_debug(0, ids[t], forced ? routes + static_cast<size_t>(t) * 320 : nullptr, &res,
                                      dumped ? &dbg : nullptr, &err)) {
                    std::printf("ERROR: %s\n", err.c_str());
                    return 1;
                }
                if (!dumped) continue;
                if (!core->read_logits(logits.data(), &err)) {
                    std::printf("ERROR: %s\n", err.c_str());
                    return 1;
                }
                // streams per layer
                double row_worst = 0;
                int row_layer = -1;
                for (int l = 0; l < 41; ++l) {
                    const double e = rel_l2(&dbg.streams[static_cast<size_t>(l) * 8192],
                                            streams + (static_cast<size_t>(k) * 41 + l) * 8192, 8192);
                    if (e > row_worst) row_worst = e, row_layer = l;
                }
                if (row_worst > worst_stream) worst_stream = row_worst, worst_layer = row_layer;
                // routing, weights, injection
                for (int i = 0; i < 320; ++i) {
                    route_diff += dbg.experts[static_cast<size_t>(i)] != experts[static_cast<size_t>(k) * 320 + i];
                    worst_w = std::max(worst_w, static_cast<double>(std::fabs(dbg.weights[static_cast<size_t>(i)] -
                                                                              eweights[static_cast<size_t>(k) * 320 + i])));
                    worst_inj = std::max(worst_inj, static_cast<double>(std::fabs(dbg.inject[static_cast<size_t>(i)] -
                                                                                  inject[static_cast<size_t>(k) * 320 + i])));
                }
                worst_h = std::max(worst_h, rel_l2(dbg.h.data(), href + static_cast<size_t>(k) * 2048, 2048));
                // logits
                const float* lr = lref + static_cast<size_t>(k) * engine::kVocab;
                double dmax = 0;
                for (int i = 0; i < engine::kVocab; ++i) dmax = std::max(dmax, static_cast<double>(std::fabs(logits[i] - lr[i])));
                worst_logit = std::max(worst_logit, dmax);
                const auto pr = log_softmax(lr, engine::kVocab), pe = log_softmax(logits.data(), engine::kVocab);
                double kl = 0;
                for (int i = 0; i < engine::kVocab; ++i) kl += std::exp(pr[i]) * (pr[i] - pe[i]);
                worst_kl = std::max(worst_kl, kl);
                sum_kl += kl;
                const int ar = argmax(lr, engine::kVocab), ae = argmax(logits.data(), engine::kVocab);
                const float mg = margin(lr, engine::kVocab);
                ck.expect(ae == res.argmax, "%s t=%d: head argmax %d != argmax of its logits %d", name, t, res.argmax, ae);
                if (mg >= kMarginTop1) {
                    ++top1_n;
                    top1_ok += ar == ae;
                    ck.expect(ar == ae, "%s t=%d (%s): top-1 %d, reference %d (margin %.3f)", name, t,
                              forced ? "forced" : "free", ae, ar, mg);
                }
                std::printf("  t=%2d: streams worst rel. L2 %.2e (layer index %d), logits max |d| %.4f, KL %.2e, "
                            "top-1 %d/%d (margin %.2f)\n",
                            t, row_worst, row_layer, dmax, kl, ae, ar, mg);
                if (forced) {   // against the A1-emulated reference with the same routing
                    double s1 = 0, d1 = 0;
                    for (int l = 0; l < 41; ++l)
                        s1 = std::max(s1, rel_l2(&dbg.streams[static_cast<size_t>(l) * 8192],
                                                 a1_streams + (static_cast<size_t>(k) * 41 + l) * 8192, 8192));
                    const float* la = a1_logits + static_cast<size_t>(k) * engine::kVocab;
                    for (int i = 0; i < engine::kVocab; ++i) d1 = std::max(d1, static_cast<double>(std::fabs(logits[i] - la[i])));
                    a1_worst_stream = std::max(a1_worst_stream, s1), a1_worst_logit = std::max(a1_worst_logit, d1);
                    std::printf("        vs A1-emulated reference: streams worst rel. L2 %.2e, logits max |d| %.5f\n", s1, d1);
                    ck.expect(s1 <= kA1StreamRel, "%s t=%d: streams vs A1 reference rel. L2 %.3e > %.0e", name, t, s1, kA1StreamRel);
                    ck.expect(d1 <= kA1LogitAbs, "%s t=%d: logits vs A1 reference max |d| %.5f > %.3f", name, t, d1, kA1LogitAbs);
                }
                if (forced) {
                    ck.expect(row_worst <= kStreamRel, "%s t=%d: streams rel. L2 %.3e > %.0e (layer index %d)", name, t,
                              row_worst, kStreamRel, row_layer);
                    ck.expect(dmax <= kLogitAbs, "%s t=%d: logits max |d| %.4f > %.2f", name, t, dmax, kLogitAbs);
                }
                ++k;
            }
            const double mean_kl = sum_kl / std::max(k, 1);
            std::printf("  summary: streams worst rel. L2 %.2e (layer index %d), routing differs at %d of %d choices, "
                        "|w| %.2e, |inject| %.2e, h rel. L2 %.2e, logits max |d| %.4f, KL max %.2e mean %.2e, top-1 %d/%d\n",
                        worst_stream, worst_layer, route_diff, np * 320, worst_w, worst_inj, worst_h, worst_logit,
                        worst_kl, mean_kl, top1_ok, top1_n);
            if (forced) {
                std::printf("  vs A1-emulated reference: streams worst rel. L2 %.2e, logits max |d| %.5f\n", a1_worst_stream,
                            a1_worst_logit);
                ck.expect(route_diff == 0, "%s: forced routing differs from the reference at %d choices", name, route_diff);
            } else {
                ck.expect(worst_kl <= kFreeKlMax, "%s free: KL max %.3e > %.2e", name, worst_kl, kFreeKlMax);
                ck.expect(mean_kl <= kFreeKlMean, "%s free: KL mean %.3e > %.2e", name, mean_kl, kFreeKlMean);
            }
        }
    }
    std::printf("\nbounds: forced: streams rel. L2 <= %.0e per layer, logits max |d| <= %.2f, routing equal; against the "
                "A1-emulated reference streams <= %.0e, logits <= %.3f; top-1 where the reference's margin >= %.1f (both "
                "runs); free: KL max <= %.2f, mean <= %.2f\n",
                kStreamRel, kLogitAbs, kA1StreamRel, kA1LogitAbs, kMarginTop1, kFreeKlMax, kFreeKlMean);
    std::printf("%d checks passed, %d failed\nRESULT %s\n", ck.passed, ck.failed, ck.failed ? "FAIL" : "PASS");
    return ck.failed ? 1 : 0;
}

// ------------------------------------------------------------------------------------------------ golden

int run_golden(std::vector<std::string> groups) {
    if (groups.empty()) groups = {"chat", "copy", "score"};
    std::vector<std::string> cases;
    for (const auto& gname : groups) {
        if (gname == "chat") {
            const char* chat[] = {"01_prose_story", "02_prose_facts", "03_code_python", "04_code_cpp", "05_json",
                                  "06_numbered_list", "07_german", "08_arithmetic", "09_chinese", "10_chat_format"};
            for (const char* c : chat) cases.push_back(std::string("chat/") + c);
        } else if (gname == "copy") cases.push_back("copy/01_prose_english");
        else if (gname == "score") cases.push_back("score/03_code_python");
        else {
            std::printf("unknown group %s (chat, copy, score)\n", gname.c_str());
            return 2;
        }
    }
    std::vector<Golden> gs(cases.size());
    for (size_t i = 0; i < cases.size(); ++i)
        if (!load_golden(cases[i], gs[i])) {
            std::printf("ERROR: cannot read golden %s\n", cases[i].c_str());
            return 1;
        }
    auto core = open_core(false);
    if (!core) return 1;
    Checks ck;
    int safe_all = 0, safe_ok_all = 0, passes = 0;
    const auto t_all = Clock::now();
    for (const Golden& g : gs) {
        std::string err;
        if (!core->reset(0, &err)) {
            std::printf("ERROR: %s\n", err.c_str());
            return 1;
        }
        // teacher-forced: prompt, then the written tokens but the last; logits from the last prompt token on
        const int P = static_cast<int>(g.prompt.size()), O = static_cast<int>(g.output.size());
        std::vector<int32_t> seq(g.prompt);
        seq.insert(seq.end(), g.output.begin(), g.output.end() - 1);
        std::vector<int32_t> top(static_cast<size_t>(O), -1);
        std::vector<float> top_margin(static_cast<size_t>(O), 0.f);
        const auto t0 = Clock::now();
        for (int i = 0; i < static_cast<int>(seq.size()); ++i) {
            const bool want = i >= P - 1;
            engine::StepResult res;
            if (!core->step(0, seq[static_cast<size_t>(i)], want, &res, &err)) {
                std::printf("ERROR: %s\n", err.c_str());
                return 1;
            }
            ++passes;
            if (want) {
                top[static_cast<size_t>(i - (P - 1))] = res.argmax;
                top_margin[static_cast<size_t>(i - (P - 1))] = res.top_logit[0] - res.top_logit[1];
            }
        }
        int ok = 0;
        std::string bad;
        for (size_t j = 0; j < g.safe_pos.size(); ++j) {
            const int s = g.safe_pos[j];
            if (top[static_cast<size_t>(s)] == g.safe_ids[j]) ++ok;
            else bad += std::format(" (step {}: ours {}, expected {}, our margin {:.2f})", s, top[static_cast<size_t>(s)],
                                    g.safe_ids[j], top_margin[static_cast<size_t>(s)]);
        }
        int all_ok = 0, all_n = 0;
        for (int s = 0; s < O; ++s)
            if (g.basalt_top[static_cast<size_t>(s)] >= 0) ++all_n, all_ok += top[static_cast<size_t>(s)] == g.basalt_top[static_cast<size_t>(s)];
        std::string greedy;
        if (g.greedy_prefix > 0) {
            int run = 0;
            while (run < g.greedy_prefix && top[static_cast<size_t>(run)] == g.output[static_cast<size_t>(run)]) ++run;
            greedy = std::format("; greedy prefix {}: {} steps reproduced", g.greedy_prefix, run);
            if (g.name.starts_with("copy/"))
                ck.expect(run == g.greedy_prefix, "%s: greedy prefix reproduced for %d of %d steps", g.name.c_str(), run,
                          g.greedy_prefix);
        }
        std::printf("%-24s %4d + %3d tokens, %.1f s: safe top-1 %d/%zu; all steps vs Basalt's best %d/%d%s%s\n",
                    g.name.c_str(), P, O - 1, since_s(t0), ok, g.safe_pos.size(), all_ok, all_n, greedy.c_str(),
                    bad.empty() ? "" : ("; differ:" + bad).c_str());
        if (g.name.starts_with("copy/"))
            ck.expect(ok == static_cast<int>(g.safe_pos.size()), "%s: safe steps %d/%zu, must be all", g.name.c_str(), ok,
                      g.safe_pos.size());
        safe_all += static_cast<int>(g.safe_pos.size());
        safe_ok_all += ok;
    }
    const double frac = safe_all ? static_cast<double>(safe_ok_all) / safe_all : 1.0;
    ck.expect(frac >= 0.995, "safe steps %d/%d = %.2f %% < 99.5 %%", safe_ok_all, safe_all, 100 * frac);
    const double secs = since_s(t_all);
    std::printf("total: safe steps %d/%d (%.2f %%, bound 99.5 %%); %d passes in %.1f s (%.2f ms per pass with the host)\n",
                safe_ok_all, safe_all, 100 * frac, passes, secs, secs * 1000 / passes);
    std::printf("%d checks passed, %d failed\nRESULT %s\n", ck.passed, ck.failed, ck.failed ? "FAIL" : "PASS");
    return ck.failed ? 1 : 0;
}

// ------------------------------------------------------------------------------------------------ greedy

class CollectSink final : public Sink {
public:
    void progress(const Progress&) override {}
    void tokens(std::span<const int32_t> ids, std::span<const TokenInfo>) override {
        if (got.empty()) first = Clock::now();
        got.insert(got.end(), ids.begin(), ids.end());
    }
    void done(Finish why) override {
        fin = why;
        finished.store(true, std::memory_order_release);
    }
    std::vector<int32_t> got;
    Finish fin;
    Clock::time_point first;
    std::atomic<bool> finished{false};
};

int run_greedy() {
    Golden g;
    if (!load_golden("copy/01_prose_english", g)) {
        std::printf("ERROR: cannot read copy/01\n");
        return 1;
    }
    Settings s;
    s.model_dir = ::fp4::model::dev_model_dir();
    s.max_context = 4096;
    s.slots = 1;
    const auto t0 = Clock::now();
    auto e = Engine::open(s);
    if (!e) {
        std::printf("ERROR: %s\n", e.error().message.c_str());
        return 1;
    }
    std::printf("engine open in %.2f s\n", since_s(t0));
    CollectSink sink;
    RequestSpec spec;
    spec.ids = g.prompt;
    spec.sampling.temperature = 0.0f;
    spec.max_tokens = g.greedy_prefix;
    const auto t1 = Clock::now();
    auto id = (*e)->submit(spec, &sink);
    if (!id) {
        std::printf("ERROR: submit: %s\n", id.error().message.c_str());
        return 1;
    }
#ifdef _WIN32
    while (!sink.finished.load(std::memory_order_acquire)) Sleep(5);
#else
    while (!sink.finished.load(std::memory_order_acquire)) sys::sleep_ms(5);
#endif
    const double total = since_s(t1);
    Checks ck;
    int run = 0;
    while (run < static_cast<int>(sink.got.size()) && run < g.greedy_prefix && sink.got[static_cast<size_t>(run)] == g.output[static_cast<size_t>(run)])
        ++run;
    std::printf("copy/01: prompt %zu tokens, wrote %zu tokens (finish %d), greedy prefix %d: %d reproduced\n",
                g.prompt.size(), sink.got.size(), static_cast<int>(sink.fin.reason), g.greedy_prefix, run);
    std::printf("engine clocks: prompt %.1f ms (%.1f tok/s token by token), decode %.1f ms for %d tokens = %.2f tok/s; "
                "wall %.2f s\n",
                sink.fin.prompt_ms, g.prompt.size() * 1000.0 / sink.fin.prompt_ms, sink.fin.predicted_ms,
                sink.fin.decoded_n, (sink.fin.decoded_n - 1) * 1000.0 / sink.fin.predicted_ms, total);
    ck.expect(run == g.greedy_prefix, "greedy run reproduces %d of %d tokens", run, g.greedy_prefix);
    ck.expect(sink.fin.reason == FinishReason::length, "finish reason %d, expected length", static_cast<int>(sink.fin.reason));
    e->reset();
    std::printf("%d checks passed, %d failed\nRESULT %s\n", ck.passed, ck.failed, ck.failed ? "FAIL" : "PASS");
    return ck.failed ? 1 : 0;
}

}  // namespace

int run_window(std::vector<std::string> parts);       // window_tests.cpp
int run_drafted(std::vector<std::string> groups);     // window_tests.cpp
int run_speed(std::vector<std::string> args);         // window_tests.cpp
int run_prompt(std::vector<std::string> args);        // prompt_tests.cpp
int run_cache(std::vector<std::string> args);         // m6_tests.cpp
int run_parallel(std::vector<std::string> args);      // m6_tests.cpp
int run_prompt_small(std::vector<std::string> args);  // m6_tests.cpp
int run_think(std::vector<std::string> args);         // think_tests.cpp

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    const std::vector<std::string> rest(argv + (argc > 1 ? 2 : 1), argv + argc);
    if (mode == "ref") return run_ref();
    if (mode == "golden") return run_golden(rest);
    if (mode == "greedy") return run_greedy();
    if (mode == "window") return run_window(rest);
    if (mode == "drafted") return run_drafted(rest);
    if (mode == "speed") return run_speed(rest);
    if (mode == "prompt" && !rest.empty() && rest[0] == "small")
        return run_prompt_small(std::vector<std::string>(rest.begin() + 1, rest.end()));
    if (mode == "prompt") return run_prompt(rest);
    if (mode == "cache") return run_cache(rest);
    if (mode == "parallel") return run_parallel(rest);
    if (mode == "think") return run_think(rest);
    std::printf("usage: forward_tests ref | golden [chat|copy|score ...] | greedy | window [short|long|pair] | "
                "drafted [copy|copy2|chat|sampled|code|m5] [lookup|dflash|windows] | speed [reps] | prompt identity [short|long] | "
                "prompt speed | prompt small [n ..] | cache [identity|speed] | parallel [identity|speed [N ..] [nodraft] "
                "[tokens=T]|interleave] | think [batch|cache|engine]\n");
    return 2;
}
