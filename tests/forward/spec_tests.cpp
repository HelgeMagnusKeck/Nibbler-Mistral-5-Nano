// spec_tests.cpp - speculative sampling (design A14 "rs", src/engine/README "Speculative sampling"):
//
//   spec_tests stat     the accept kernel alone on synthetic rows (no model, ~2 s): per row j, the tokens of the trials
//                       that reach row j against the target's distribution p_j (chi-square), for drafts drawn on the
//                       host from proposal rows q_j that depend on the previous draft, with the speed test's sampler
//                       and with penalties + min-p; the first draft's keep rate against sum min(p, q); rows whose
//                       DraftQ does not match and greedy slots give the sample-and-match tokens; a control: the
//                       drafts themselves against p_0 must fail the same test.
//   spec_tests draw     the drafter (model loaded): 1,000 drafter blocks for one anchor with different seeds; d_1
//                       against q_1 and d_2 against q_2(. | d_1) (chi-square); q rows repeatable; the drafts and shares
//                       the round returns equal the DraftQ's.
//   spec_tests engine   the option through engine::Batch with the conversation cache: two sampled rs requests and two
//                       greedy ones at once (greedy tokens equal each alone without rs), a second turn of a sampled
//                       conversation from the cache, all without errors; drafts kept printed.
// Loads the model for draw and engine: run through tools\gpu.ps1.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "src/engine/batch.h"
#include "src/engine/cache.h"
#include "src/engine/core.h"
#include "src/engine/generate.h"
#include "src/engine/kernels.h"
#include "src/text/tokenizer.h"
#include "tests/forward/common.h"

using namespace fp4;
using namespace fp4::ftest;
using Clock = std::chrono::steady_clock;

namespace {

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// Chi-square of observed counts against expected counts; bins are merged from the smallest expected count up until
// every merged bin expects >= 5; z by Wilson-Hilferty.
struct Chi {
    double x2 = 0, z = 0;
    int df = 0;
    double n = 0;
};
Chi chi_square(const std::map<int, double>& obs, const std::map<int, double>& expct) {
    Chi c;
    std::map<int, double> all = expct;
    for (const auto& [k, v] : obs) all.emplace(k, 0.0);
    std::vector<std::pair<double, double>> b;   // (expected, observed)
    for (const auto& [k, e] : all) {
        const auto it = obs.find(k);
        b.push_back({e, it == obs.end() ? 0.0 : it->second});
        c.n += b.back().second;
    }
    std::sort(b.begin(), b.end());
    std::vector<std::pair<double, double>> m;
    double pe = 0, po = 0;
    for (const auto& [e, o] : b) {
        pe += e, po += o;
        if (pe >= 5) m.push_back({pe, po}), pe = po = 0;
    }
    if (pe > 0 || po > 0) {   // the rest joins the last merged bin (or stands alone)
        if (m.empty()) m.push_back({pe, po});
        else m.back().first += pe, m.back().second += po;
    }
    int bins = 0;
    for (const auto& [e, o] : m) {
        c.x2 += e > 0 ? (o - e) * (o - e) / e : o * 1e6;
        ++bins;
    }
    c.df = std::max(1, bins - 1);
    const double k = c.df, h = 2.0 / (9.0 * k);
    c.z = (std::cbrt(c.x2 / k) - (1.0 - h)) / std::sqrt(h);
    return c;
}

// ------------------------------------------------------------------------------------------------ stat

constexpr int kCand = engine::kAcceptCand;   // 20
constexpr int kLd = 64;                      // history row length (positions < 64)
constexpr int kPos0 = 40;

struct Sampler {
    float temperature = 1.0f, top_p = 0.95f, min_p = 0.0f;
    int top_k = 20;
    float presence = 0, frequency = 0, repetition = 1;
    int last_n = 64;
};

// The host's p of one row: the kernel's steps (penalties over hist[0..pos], temperature, top-k, top-p, min-p) in f32.
std::map<int, double> target_p(const int32_t* tid, const float* tz, const int32_t* hist, int pos, const Sampler& s) {
    struct C {
        int32_t id;
        float z;
    };
    std::vector<C> c(kCand);
    for (int i = 0; i < kCand; ++i) c[static_cast<size_t>(i)] = {tid[i], tz[i]};
    const bool penal = s.presence != 0 || s.frequency != 0 || s.repetition != 1;
    if (penal && s.last_n != 0) {
        const int have = pos + 1, n = s.last_n < 0 ? have : std::min(have, s.last_n);
        for (C& x : c) {
            int cnt = 0;
            for (int q = have - n; q < have; ++q) cnt += hist[q] == x.id;
            if (!cnt) continue;
            if (s.repetition != 1) x.z = x.z > 0 ? x.z / s.repetition : x.z * s.repetition;
            x.z = x.z - (s.frequency * static_cast<float>(cnt) + s.presence);
        }
        std::stable_sort(c.begin(), c.end(), [](const C& a, const C& b) { return a.z > b.z || (a.z == b.z && a.id < b.id); });
    }
    const int k = s.top_k <= 0 || s.top_k > kCand ? kCand : s.top_k;
    std::vector<float> pr(static_cast<size_t>(k));
    float total = 0;
    for (int i = 0; i < k; ++i) total += pr[static_cast<size_t>(i)] = std::exp((c[static_cast<size_t>(i)].z - c[0].z) / s.temperature);
    int keep = k;
    if (s.top_p < 1) {
        float cum = 0;
        for (int i = 0; i < k; ++i) {
            cum += pr[static_cast<size_t>(i)];
            if (cum >= s.top_p * total) {
                keep = i + 1;
                break;
            }
        }
    }
    if (s.min_p > 0)
        for (int i = 1; i < keep; ++i)
            if (pr[static_cast<size_t>(i)] < s.min_p * pr[0]) {
                keep = i;
                break;
            }
    double sum = 0;
    for (int i = 0; i < keep; ++i) sum += pr[static_cast<size_t>(i)];
    std::map<int, double> p;
    for (int i = 0; i < keep; ++i) p[c[static_cast<size_t>(i)].id] = pr[static_cast<size_t>(i)] / sum;
    return p;
}

struct StatCase {
    const char* name;
    int rows;          // anchor + rows - 1 drafts
    Sampler s;
    bool history;      // candidate ids in the history (penalties change p)
    double q_sharp;    // proposal: 0 = weights unrelated to p, 1 = q close to p
    int leaves = 0;    // leaves beside d_1 (the tree), after the chain's rows
    int stop = 0;      // drafts offered: 0 all; 1 a stopping rule on d_{j-1}; 2 one that looks at d_j (must fail)
};

// Row j's candidates: 20 ids (row-dependent), logits decreasing with some noise; ids far from the end tokens.
void make_rows(int rows, std::vector<int32_t>& tid, std::vector<float>& tz) {
    std::mt19937_64 g(7);
    tid.assign(static_cast<size_t>(rows) * kCand, 0), tz.assign(static_cast<size_t>(rows) * kCand, 0);
    for (int j = 0; j < rows; ++j) {
        std::vector<int32_t> ids;
        while (ids.size() < static_cast<size_t>(kCand)) {
            const int32_t v = 1000 + static_cast<int32_t>(g() % 60);
            if (std::find(ids.begin(), ids.end(), v) == ids.end()) ids.push_back(v);
        }
        float z = 4.0f;
        for (int i = 0; i < kCand; ++i) {
            tid[static_cast<size_t>(j) * kCand + i] = ids[static_cast<size_t>(i)];
            tz[static_cast<size_t>(j) * kCand + i] = z;
            z -= 0.05f + 0.3f * static_cast<float>(g() % 1000) / 1000.0f;
        }
        // value desc, id asc (the head's order)
        std::vector<std::pair<float, int32_t>> v;
        for (int i = 0; i < kCand; ++i) v.push_back({tz[static_cast<size_t>(j) * kCand + i], tid[static_cast<size_t>(j) * kCand + i]});
        std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        for (int i = 0; i < kCand; ++i) tz[static_cast<size_t>(j) * kCand + i] = v[static_cast<size_t>(i)].first, tid[static_cast<size_t>(j) * kCand + i] = v[static_cast<size_t>(i)].second;
    }
}

// The proposal row for draft e+1 given the previous token `prev`: up to 11 ids of p's support (the drafter's
// candidates mostly overlap the target's), then ids from the 60-id range (some outside p's support), in a shuffled
// order; weights from a generator keyed by (e, prev), mixed with p's own weights by q_sharp; exact f32 values.
void make_q(int e, int32_t prev, const std::map<int, double>& p, double sharp, int32_t* id, float* q) {
    std::mt19937_64 g(1000003ull * static_cast<uint64_t>(e + 1) + static_cast<uint64_t>(prev));
    std::vector<int32_t> ids;
    for (const auto& [k, v] : p)
        if (ids.size() < 11 && g() % 8 != 0) ids.push_back(k);
    while (ids.size() < 16) {
        const int32_t v = 1000 + static_cast<int32_t>(g() % 60);
        if (std::find(ids.begin(), ids.end(), v) == ids.end()) ids.push_back(v);
    }
    std::shuffle(ids.begin(), ids.end(), g);
    double w[16], s = 0;
    for (int c = 0; c < 16; ++c) {
        const auto it = p.find(ids[static_cast<size_t>(c)]);
        const double pp = it == p.end() ? 0.0 : it->second;
        const double r = std::pow(static_cast<double>(g() % 1000 + 1) / 1000.0, 3.0);
        w[c] = sharp * pp + (1 - sharp) * r + 1e-3;
        s += w[c];
    }
    if (g() % 3 == 0) s -= w[15], w[15] = 0;   // a candidate the drafter's sampler cut (q stays normalised)
    for (int c = 0; c < 16; ++c) id[c] = ids[static_cast<size_t>(c)], q[c] = static_cast<float>(w[c] / s);
}

int32_t draw_q(const int32_t* id, const float* q, std::mt19937_64& g) {
    double s = 0;
    for (int c = 0; c < 16; ++c) s += q[c];
    double u = std::uniform_real_distribution<double>(0, s)(g);
    for (int c = 0; c < 16; ++c) {
        if (u < q[c]) return id[c];
        u -= q[c];
    }
    for (int c = 15; c >= 0; --c)
        if (q[c] > 0) return id[c];
    return id[0];
}

#define CK(x)                                                                                    \
    do {                                                                                         \
        const cudaError_t e_ = (x);                                                              \
        if (e_ != cudaSuccess) {                                                                 \
            std::printf("ERROR: %s: %s\n", #x, cudaGetErrorString(e_));                          \
            return 1;                                                                            \
        }                                                                                        \
    } while (0)

template <class T>
T* dev(const std::vector<T>& h) {
    T* d = nullptr;
    if (cudaMalloc(&d, h.size() * sizeof(T)) != cudaSuccess) return nullptr;
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}

// One launch of n trials of a case; returns the AcceptOut per trial. spec: AcceptSlot::spec; stale: every 4th trial's
// DraftQ gets a wrong position (falls back to the match rule). Per trial the drafts offered follow sc.stop (all, or
// a stopping rule on the drafts before), then sc.leaves leaves beside d_1 (rows after the chain; ids: the best of
// p_0 other than d_1, a choice that depends on d_1 like the engine's). nchain[i]: the trial's chain rows.
int run_accept(const StatCase& sc, int n, uint32_t seed_base, int spec, bool stale, bool greedy,
               const std::vector<int32_t>& tid, const std::vector<float>& tz, std::vector<std::vector<int32_t>>& drafts,
               std::vector<int32_t>& hist, std::vector<engine::DraftQView>& qt, std::vector<int>& nchain,
               std::vector<engine::AcceptOut>& out, bool make) {
    const int W = sc.rows, S = sc.rows + sc.leaves;   // rows per trial: chain (at most W) + leaves
    if (make) {
        std::mt19937_64 g(seed_base * 31ull + 5);
        drafts.assign(static_cast<size_t>(n), std::vector<int32_t>(static_cast<size_t>(S), 0));
        hist.assign(static_cast<size_t>(n) * kLd, 0);
        qt.assign(static_cast<size_t>(n), engine::DraftQView{});
        nchain.assign(static_cast<size_t>(n), W);
        for (int i = 0; i < n; ++i) {
            int32_t* h = hist.data() + static_cast<size_t>(i) * kLd;
            for (int q = 0; q < kPos0; ++q) h[q] = sc.history ? 1000 + static_cast<int32_t>((q * 7) % 60) : 5;
            std::vector<int32_t>& d = drafts[static_cast<size_t>(i)];
            d[0] = 77;   // the anchor
            h[kPos0] = d[0];
            engine::DraftQView& Q = qt[static_cast<size_t>(i)];
            Q.pos = kPos0, Q.on = 1;
            for (int e = 0; e + 1 < W; ++e) {
                // q_e is built around row e's p (as the drafter targets it), keyed by the previous token
                const auto p = target_p(tid.data() + static_cast<size_t>(e) * kCand, tz.data() + static_cast<size_t>(e) * kCand, h,
                                        kPos0 + e, sc.s);
                make_q(e, d[static_cast<size_t>(e)], p, sc.q_sharp, Q.id[e], Q.q[e]);
                d[static_cast<size_t>(e) + 1] = draw_q(Q.id[e], Q.q[e], g);
                Q.draft[e] = d[static_cast<size_t>(e) + 1];
                h[kPos0 + e + 1] = d[static_cast<size_t>(e) + 1];
            }
            // the stopping rule: draft j (row j - 1 of Q) offered while every earlier one was
            auto share = [&](int e, int32_t id) {
                for (int c = 0; c < 16; ++c)
                    if (Q.id[e][c] == id) return Q.q[e][c];
                return 0.0f;
            };
            int nd = W - 1;
            for (int j = 1; j < W; ++j) {
                bool offer = true;
                if (sc.stop == 1 && j >= 2) offer = share(j - 2, d[static_cast<size_t>(j) - 1]) >= 0.15f;   // looks at d_{j-1}
                if (sc.stop == 2) offer = share(j - 1, d[static_cast<size_t>(j)]) == *std::max_element(Q.q[j - 1], Q.q[j - 1] + 16);   // at d_j: biased
                if (!offer) {
                    nd = j - 1;
                    break;
                }
            }
            nchain[static_cast<size_t>(i)] = 1 + nd;
            if (sc.leaves && nd >= 1) {   // the best ids of p_0 other than d_1
                const auto p0 = target_p(tid.data(), tz.data(), h, kPos0, sc.s);
                std::vector<std::pair<double, int32_t>> by;
                for (const auto& [k, v] : p0)
                    if (k != d[1]) by.push_back({-v, k});
                std::sort(by.begin(), by.end());
                for (int l = 0; l < sc.leaves; ++l) d[static_cast<size_t>(W + l)] = by[static_cast<size_t>(l)].second;
            }
            if (stale && i % 4 == 3) Q.pos = kPos0 + 1;
        }
    }
    std::vector<engine::AcceptSlot> slots(static_cast<size_t>(n));
    std::vector<int32_t> ids(static_cast<size_t>(n) * S), am(static_cast<size_t>(n) * S);
    std::vector<int32_t> tidn(static_cast<size_t>(n) * S * kCand);
    std::vector<float> tzn(static_cast<size_t>(n) * S * kCand);
    for (int i = 0; i < n; ++i) {
        const int nc = nchain[static_cast<size_t>(i)], nl = nc >= 2 ? sc.leaves : 0;
        engine::AcceptSlot& a = slots[static_cast<size_t>(i)];
        a = engine::AcceptSlot{};
        a.row0 = i * S, a.nrows = nc + nl, a.nleaf = nl, a.pos0 = kPos0, a.state = i, a.mode = engine::kAcceptMatch, a.budget = 32;
        a.temperature = greedy ? 0.0f : sc.s.temperature, a.top_p = sc.s.top_p, a.min_p = sc.s.min_p, a.top_k = sc.s.top_k;
        a.presence = sc.s.presence, a.frequency = sc.s.frequency, a.repetition = sc.s.repetition, a.last_n = sc.s.last_n;
        a.seed_lo = seed_base + static_cast<uint32_t>(i), a.seed_hi = 0x5eedu;
        a.spec = spec;
        for (int r = 0; r < nc + nl; ++r) {
            const int j = r < nc ? r : W + (r - nc);   // the row's synthetic head results (leaf rows after the chain's)
            ids[static_cast<size_t>(i) * S + r] = drafts[static_cast<size_t>(i)][static_cast<size_t>(j)];
            am[static_cast<size_t>(i) * S + r] = tid[static_cast<size_t>(j) * kCand];
            std::copy(tid.begin() + j * kCand, tid.begin() + (j + 1) * kCand, tidn.begin() + (static_cast<ptrdiff_t>(i) * S + r) * kCand);
            std::copy(tz.begin() + j * kCand, tz.begin() + (j + 1) * kCand, tzn.begin() + (static_cast<ptrdiff_t>(i) * S + r) * kCand);
        }
    }
    std::vector<int32_t> keep(static_cast<size_t>(n), 0);
    engine::AcceptArgs a;
    a.slots = dev(slots), a.max_slots = n, a.ids = dev(ids), a.argmax = dev(am), a.top_id = dev(tidn), a.top_logit = dev(tzn);
    a.history = dev(hist), a.ld_history = kLd;
    a.gdn_keep = dev(keep), a.gdn_stride = 1, a.qsa_keep = dev(keep), a.qsa_stride = 1;
    out.assign(static_cast<size_t>(n), engine::AcceptOut{});
    a.out = dev(out);
    a.qtab = dev(qt);
    if (!a.slots || !a.ids || !a.history || !a.out || !a.qtab) return std::printf("ERROR: cudaMalloc\n"), 1;
    CK(engine::accept(a, nullptr));
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(out.data(), a.out, out.size() * sizeof(engine::AcceptOut), cudaMemcpyDeviceToHost));
    for (const void* p : {(const void*)a.slots, (const void*)a.ids, (const void*)a.argmax, (const void*)a.top_id,
                          (const void*)a.top_logit, (const void*)a.history, (const void*)a.gdn_keep,
                          (const void*)a.qsa_keep, (const void*)a.out, a.qtab})
        cudaFree(const_cast<void*>(p));
    return 0;
}

int run_stat() {
    Checks ck;
    const StatCase cases[] = {
        {"speed test sampler (T 1, top-p 0.95, top-k 20), q unrelated to p", 5, Sampler{}, false, 0.0},
        {"speed test sampler, q close to p", 5, Sampler{}, false, 0.8},
        {"T 0.7, top-k 8, top-p 0.9, min-p 0.05, penalties over the history", 4,
         Sampler{0.7f, 0.9f, 0.05f, 8, 0.2f, 0.1f, 1.3f, 64}, true, 0.5},
        {"speed test sampler, q close to p, 2 leaves beside d_1", 5, Sampler{}, false, 0.6, 2},
        {"T 0.7 with penalties, 1 leaf", 4, Sampler{0.7f, 0.9f, 0.05f, 8, 0.2f, 0.1f, 1.3f, 64}, true, 0.5, 1},
        {"speed test sampler, a stopping rule on d_{j-1} (q share >= 0.15), 2 leaves", 6, Sampler{}, false, 0.5, 2, 1},
        {"CONTROL: draft j offered only when it is q_j's best (a rule that looks at d_j)", 5, Sampler{}, false, 0.0, 0, 2},
    };
    constexpr int kN = 65536, kLaunches = 3;
    const auto t0 = Clock::now();
    for (const StatCase& sc : cases) {
        const bool control = sc.stop == 2;
        const int W = sc.rows;
        std::vector<int32_t> tid;
        std::vector<float> tz;
        make_rows(W + sc.leaves, tid, tz);
        std::vector<std::map<int, double>> obs(static_cast<size_t>(W)), ex(static_cast<size_t>(W));
        std::map<int, double> ctrl_obs, ctrl_ex, leaf_obs, leaf_ex;
        double kept0 = 0, kept0_ex = 0, var0 = 0;
        long long stale_n = 0, stale_eq = 0, greedy_eq = 0, greedy_n = 0, trials = 0, offered = 0, taken = 0, take_ok = 0,
                  take_n = 0, missed = 0;
        for (int L = 0; L < kLaunches; ++L) {
            std::vector<std::vector<int32_t>> drafts;
            std::vector<int32_t> hist;
            std::vector<engine::DraftQView> qt;
            std::vector<int> nchain;
            std::vector<engine::AcceptOut> rs, match, gr_rs, gr_match;
            const uint32_t sb = 1u + static_cast<uint32_t>(L) * 1000003u;
            if (run_accept(sc, kN, sb, engine::kSpecRs, true, false, tid, tz, drafts, hist, qt, nchain, rs, true)) return 1;
            if (run_accept(sc, kN, sb, 0, true, false, tid, tz, drafts, hist, qt, nchain, match, false)) return 1;
            if (L == 0) {
                if (run_accept(sc, kN, sb, engine::kSpecRs, true, true, tid, tz, drafts, hist, qt, nchain, gr_rs, false)) return 1;
                if (run_accept(sc, kN, sb, 0, true, true, tid, tz, drafts, hist, qt, nchain, gr_match, false)) return 1;
                for (int i = 0; i < kN; ++i) {
                    const auto& x = gr_rs[static_cast<size_t>(i)];
                    const auto& y = gr_match[static_cast<size_t>(i)];
                    ++greedy_n;
                    greedy_eq += x.emitted == y.emitted && x.take == y.take && std::equal(x.token, x.token + x.emitted, y.token);
                }
            }
            for (int i = 0; i < kN; ++i) {
                const engine::AcceptOut& o = rs[static_cast<size_t>(i)];
                const std::vector<int32_t>& d = drafts[static_cast<size_t>(i)];
                const int32_t* h = hist.data() + static_cast<size_t>(i) * kLd;
                const int nc = nchain[static_cast<size_t>(i)], nl = nc >= 2 ? sc.leaves : 0;
                if (i % 4 == 3) {   // stale DraftQ: the match rule, token for token
                    const engine::AcceptOut& m = match[static_cast<size_t>(i)];
                    ++stale_n;
                    stale_eq += o.emitted == m.emitted && o.take == m.take && std::equal(o.token, o.token + o.emitted, m.token);
                    continue;
                }
                ++trials;
                offered += nc - 1;
                for (int j = 0; j < o.emitted && j < W; ++j) {
                    if (j == 1 && o.take) {   // a leaf's row: its own draw, given the leaf at position pos0 + 1
                        std::vector<int32_t> hl(h, h + kLd);
                        hl[kPos0 + 1] = d[static_cast<size_t>(W + o.take - 1)];
                        const auto p = target_p(tid.data() + static_cast<size_t>(W + o.take - 1) * kCand,
                                                tz.data() + static_cast<size_t>(W + o.take - 1) * kCand, hl.data(), kPos0 + 1, sc.s);
                        leaf_obs[o.token[1]] += 1;
                        for (const auto& [k, v] : p) leaf_ex[k] += v;
                        continue;
                    }
                    // row j is reached with the drafts d_1..d_j kept: its history is the anchor and those drafts
                    const auto p = target_p(tid.data() + static_cast<size_t>(j) * kCand, tz.data() + static_cast<size_t>(j) * kCand, h,
                                            kPos0 + j, sc.s);
                    obs[static_cast<size_t>(j)][o.token[j]] += 1;
                    for (const auto& [k, v] : p) ex[static_cast<size_t>(j)][k] += v;
                    if (j == 0 && nc >= 2) {
                        double acc = 0;   // P(keep d_1) = sum_x min(p(x), q(x)) for this trial's q row 0
                        const engine::DraftQView& Q = qt[static_cast<size_t>(i)];
                        for (int c = 0; c < 16; ++c) {
                            const auto it = p.find(Q.id[0][c]);
                            if (it != p.end()) acc += std::min(it->second, static_cast<double>(Q.q[0][c]));
                        }
                        // keep >= 2 with d_1 kept: budget 32, no stop ids; a taken leaf also has keep 2
                        kept0 += o.keep >= 2 && !o.take;
                        kept0_ex += acc, var0 += acc * (1 - acc);
                        ctrl_obs[d[1]] += 1;
                        for (const auto& [k, v] : p) ctrl_ex[k] += v;
                    }
                }
                if (nl) {   // a leaf is taken exactly when d_1 was refused and the rule drew its id
                    const bool refused = o.emitted >= 1 && o.token[0] != d[1];
                    int want = 0;
                    for (int l = 0; l < nl && refused; ++l)
                        if (o.token[0] == d[static_cast<size_t>(W + l)]) want = l + 1;
                    ++take_n;
                    take_ok += o.take == want && (!want || (o.emitted == 2 && o.keep == 2));
                    taken += o.take > 0;
                    missed += o.take == 0 && want > 0;
                }
            }
        }
        std::printf("%s: %lld trials, %.2f drafts offered per trial%s\n", sc.name, trials, double(offered) / std::max(1ll, trials),
                    sc.leaves ? std::format(", leaf taken in {} ({:.1f} %)", taken, 100.0 * taken / std::max(1ll, take_n)).c_str() : "");
        double zmax = 0;
        for (int j = 0; j < W; ++j) {
            const Chi c = chi_square(obs[static_cast<size_t>(j)], ex[static_cast<size_t>(j)]);
            std::printf("  row %d: %.0f tokens, chi2 %.1f df %d, z %.2f\n", j, c.n, c.x2, c.df, c.z);
            if (c.n >= 200 && !control) ck.expect(c.z < 4.5, "%s: row %d tokens differ from p (z %.2f)", sc.name, j, c.z);
            if (c.n >= 200) zmax = std::max(zmax, c.z);
        }
        if (control) {   // the rule that looks at d_j must be caught
            ck.expect(zmax > 10, "%s: not detected (largest z %.1f): the test has no power", sc.name, zmax);
            continue;
        }
        if (sc.leaves) {
            const Chi c = chi_square(leaf_obs, leaf_ex);
            std::printf("  leaf rows (t_1 after a taken leaf): %.0f tokens, chi2 %.1f df %d, z %.2f; leaf taken exactly when "
                        "drawn: %lld of %lld\n", c.n, c.x2, c.df, c.z, take_ok, take_n);
            ck.expect(c.n >= 200, "%s: only %.0f leaves taken", sc.name, c.n);
            ck.expect(c.z < 4.5, "%s: the leaf rows' tokens differ from their p (z %.2f)", sc.name, c.z);
            ck.expect(take_ok == take_n && missed == 0, "%s: leaf taken wrongly in %lld trials", sc.name, take_n - take_ok);
        }
        const double sd = std::sqrt(var0);
        std::printf("  first draft kept %.0f, expected sum min(p, q) %.1f (%.2f sd)\n", kept0, kept0_ex, (kept0 - kept0_ex) / sd);
        ck.expect(std::abs(kept0 - kept0_ex) < 5 * sd, "%s: first draft kept %.0f, expected %.1f", sc.name, kept0, kept0_ex);
        const Chi cc = chi_square(ctrl_obs, ctrl_ex);
        std::printf("  control (the drafts d_1 against p_0): chi2 %.1f df %d, z %.1f\n", cc.x2, cc.df, cc.z);
        ck.expect(cc.z > 10, "%s: the control does not fail (z %.1f): the test has no power", sc.name, cc.z);
        std::printf("  stale DraftQ: %lld of %lld equal to match; greedy slots with the flag: %lld of %lld equal\n", stale_eq,
                    stale_n, greedy_eq, greedy_n);
        ck.expect(stale_eq == stale_n, "%s: stale DraftQ rows differ from the match rule", sc.name);
        ck.expect(greedy_eq == greedy_n, "%s: greedy slots differ with the rs flag", sc.name);
    }
    std::printf("stat: %.1f s\n%d checks passed, %d failed\nRESULT %s\n", ms_since(t0) / 1000, ck.passed, ck.failed,
                ck.failed ? "FAIL" : "PASS");
    return ck.failed ? 1 : 0;
}

// ------------------------------------------------------------------------------------------------ model tests

std::unique_ptr<engine::Core> open_core(int slots, int snapshots) {
    engine::CoreOptions o;
    o.slots = slots, o.max_context = 4096, o.kv_gib = 1.0, o.test_hooks = true, o.snapshots = snapshots;
    o.chunk_parts = slots > 1, o.multi_draft = slots > 1, o.verbose = false;
    std::string err;
    engine::Core::pin_launch_thread();
    auto core = engine::Core::open(o, &err);
    if (!core) std::printf("ERROR: %s\n", err.c_str());
    else std::printf("precision: %s\n", engine::stage_name(core->stage2()).c_str());
    return core;
}

int run_draw() {
    Golden g;
    if (!load_golden("chat/03_code_python", g)) return std::printf("ERROR: golden\n"), 1;
    auto core = open_core(1, 0);
    if (!core) return 1;
    std::string err;
    Checks ck;
    if (!core->reset(0, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
    const std::span<const int32_t> prompt(g.prompt);
    if (!core->prompt(0, prompt.first(prompt.size() - 1), nullptr, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
    const int32_t anchor = g.prompt.back();
    const int pos0 = core->position(0);
    constexpr int kRounds = 1000;
    std::map<int, double> o1, e1, o2, e2;
    engine::DraftQView first{};
    int same_q = 0, out_eq = 0, pos_ok = 0;
    const auto t0 = Clock::now();
    for (int r = 0; r < kRounds; ++r) {
        engine::DecodeParams dp;
        dp.temperature = 1.0f, dp.top_p = 0.95f, dp.top_k = 20, dp.seed = 1000 + static_cast<uint64_t>(r);
        engine::WindowIn wi{0, std::span(&anchor, 1), &dp};
        wi.force_keep = 0;   // nothing committed: every round drafts for the same anchor and position
        wi.draft = true;
        wi.spec = engine::kSpecDraw;
        engine::WindowOut wo[1];
        if (!core->window(std::span(&wi, 1), engine::Mode::decode, wo, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
        engine::DraftQView Q;
        if (!core->draft_q(0, &Q, &err)) return std::printf("ERROR: %s\n", err.c_str()), 1;
        if (r == 0) first = Q;
        pos_ok += Q.on == 1 && Q.pos == pos0 && core->position(0) == pos0;
        same_q += std::memcmp(Q.id[0], first.id[0], sizeof(Q.id[0])) == 0 && std::memcmp(Q.q[0], first.q[0], sizeof(Q.q[0])) == 0;
        float mx = 0;
        for (int c = 0; c < 16; ++c) mx = std::max(mx, Q.q[0][c]);
        out_eq += std::equal(wo[0].draft, wo[0].draft + engine::kDraftCount, Q.draft) && wo[0].draft_q[0] == mx;
        o1[Q.draft[0]] += 1;
        for (int c = 0; c < 16; ++c) e1[Q.id[0][c]] += Q.q[0][c];
        o2[Q.draft[1]] += 1;
        for (int c = 0; c < 16; ++c) e2[Q.id[1][c]] += Q.q[1][c];
    }
    const Chi c1 = chi_square(o1, e1), c2 = chi_square(o2, e2);
    std::printf("%d drafter blocks in %.1f s; q row 1: %d ids with q > 0, largest share %.3f\n", kRounds, ms_since(t0) / 1000,
                static_cast<int>(std::count_if(first.q[0], first.q[0] + 16, [](float v) { return v > 0; })),
                *std::max_element(first.q[0], first.q[0] + 16));
    std::printf("d_1 against q_1: chi2 %.1f df %d z %.2f; d_2 against q_2(. | d_1): chi2 %.1f df %d z %.2f\n", c1.x2, c1.df,
                c1.z, c2.x2, c2.df, c2.z);
    ck.expect(pos_ok == kRounds, "DraftQ position / slot position wrong in %d rounds", kRounds - pos_ok);
    ck.expect(same_q == kRounds, "q row 1 changed between rounds (%d of %d equal)", same_q, kRounds);
    ck.expect(out_eq == kRounds, "the round's drafts or shares differ from the DraftQ (%d of %d equal)", out_eq, kRounds);
    ck.expect(c1.z < 4.5, "d_1 not drawn from q_1 (z %.2f)", c1.z);
    ck.expect(c2.z < 4.5, "d_2 not drawn from q_2 (z %.2f)", c2.z);
    std::printf("%d checks passed, %d failed\nRESULT %s\n", ck.passed, ck.failed, ck.failed ? "FAIL" : "PASS");
    return ck.failed ? 1 : 0;
}

struct Outcome {
    std::vector<int32_t> tokens;
    engine::BatchDone done;
    bool finished = false;
};

bool run_batch(engine::Core& core, engine::ConvCache* cache, const std::vector<std::pair<std::vector<int32_t>, engine::GenConfig>>& jobs,
               std::vector<Outcome>& out) {
    engine::BatchConfig bc;
    engine::Batch batch(core, cache, bc);
    out.assign(jobs.size(), Outcome{});
    for (size_t i = 0; i < jobs.size(); ++i) {
        engine::BatchRequest r;
        r.prompt = jobs[i].first;
        r.cfg = jobs[i].second;
        r.tokens = [&out, i](const engine::Round& rd) { out[i].tokens.insert(out[i].tokens.end(), rd.tokens.begin(), rd.tokens.end()); };
        r.done = [&out, i](const engine::BatchDone& d) { out[i].done = d, out[i].finished = true; };
        batch.add(std::move(r));
    }
    for (;;) {
        bool all = true;
        for (const Outcome& o : out) all = all && o.finished;
        if (all) break;
        std::string err;
        if (!batch.step(&err)) {
            std::printf("ERROR: batch: %s\n", err.c_str());
            return false;
        }
    }
    return true;
}

int run_engine() {
    const char* names[4] = {"chat/03_code_python", "chat/07_german", "chat/04_code_cpp", "chat/01_prose_story"};
    Golden g[4];
    for (int i = 0; i < 4; ++i)
        if (!load_golden(names[i], g[i])) return std::printf("ERROR: golden %s\n", names[i]), 1;
    auto core = open_core(4, 12);
    if (!core) return 1;
    engine::ConvCache cache(*core);
    Checks ck;
    auto cfg = [](bool sampled, uint64_t seed, int spec) {
        engine::GenConfig c;
        c.max_tokens = 160;
        c.spec = spec;
        if (sampled) c.sampling.temperature = 1.0f, c.sampling.top_p = 0.95f, c.sampling.top_k = 20, c.sampling.seed = seed;
        return c;
    };
    std::vector<std::pair<std::vector<int32_t>, engine::GenConfig>> jobs = {
        {g[0].prompt, cfg(true, 42, 1)}, {g[1].prompt, cfg(true, 7, 1)}, {g[2].prompt, cfg(false, 0, 1)}, {g[3].prompt, cfg(false, 0, 1)}};
    std::vector<Outcome> at_once;
    const auto t0 = Clock::now();
    if (!run_batch(*core, &cache, jobs, at_once)) return 1;
    std::printf("4 at once (2 sampled rs, 2 greedy with spec = rs) in %.1f s\n", ms_since(t0) / 1000);
    for (size_t i = 0; i < jobs.size(); ++i) {
        const engine::BatchDone& d = at_once[i].done;
        std::printf("  %-22s %s: %zu tokens, %d rounds, drafts %lld offered %lld kept, finish %d%s\n", names[i],
                    i < 2 ? "rs     " : "greedy", at_once[i].tokens.size(), d.rounds, static_cast<long long>(d.drafts_offered),
                    static_cast<long long>(d.drafts_accepted), d.finish, d.error.empty() ? "" : (" error " + d.error).c_str());
        ck.expect(d.finish == engine::kFinishStop || d.finish == engine::kFinishLength, "%s: finish %d (%s)", names[i], d.finish,
                  d.error.c_str());
        ck.expect(d.finish != engine::kFinishLength || at_once[i].tokens.size() == 160, "%s: %zu tokens at length", names[i],
                  at_once[i].tokens.size());
        if (i < 2) ck.expect(d.drafts_accepted > 0, "%s: no draft kept", names[i]);
    }
    // the greedy ones alone, without rs: the same tokens
    for (size_t i = 2; i < 4; ++i) {
        std::vector<Outcome> alone;
        if (!run_batch(*core, nullptr, {{g[i].prompt, cfg(false, 0, 0)}}, alone)) return 1;
        ck.expect(alone[0].tokens == at_once[i].tokens, "%s: greedy tokens differ with rs requests beside it", names[i]);
    }
    // a second turn of the first sampled conversation through the cache
    std::vector<int32_t> p2 = g[0].prompt;
    std::vector<int32_t> rep = at_once[0].tokens;
    if (!rep.empty() && rep.back() == engine::kEndOfTurn) rep.pop_back();
    p2.insert(p2.end(), rep.begin(), rep.end());
    text::Tokenizer tok;
    std::string err;
    if (!tok.load(engine::CoreOptions{}.model_dir, &err)) return std::printf("ERROR: tokenizer: %s\n", err.c_str()), 1;
    std::vector<int32_t> tail;
    tok.encode_with_special("<|im_end|>\n<|im_start|>user\nThanks. Now explain in two sentences what you just did.<|im_end|>\n"
                            "<|im_start|>assistant\n", tail);
    p2.insert(p2.end(), tail.begin(), tail.end());
    std::vector<Outcome> turn2;
    if (!run_batch(*core, &cache, {{p2, cfg(true, 43, 1)}, {g[1].prompt, cfg(true, 8, 1)}}, turn2)) return 1;
    for (size_t i = 0; i < turn2.size(); ++i) {
        const engine::BatchDone& d = turn2[i].done;
        std::printf("  turn %s: %d prompt tokens, %d cached, %zu tokens, drafts %lld offered %lld kept, finish %d\n",
                    i ? "1 again (cached)" : "2", d.prompt_tokens, d.cached, turn2[i].tokens.size(),
                    static_cast<long long>(d.drafts_offered), static_cast<long long>(d.drafts_accepted), d.finish);
        ck.expect(d.finish == engine::kFinishStop || d.finish == engine::kFinishLength, "turn2 %zu: finish %d (%s)", i, d.finish,
                  d.error.c_str());
        ck.expect(d.cached > 0, "turn2 %zu: nothing from the cache", i);
    }
    std::printf("%d checks passed, %d failed\nRESULT %s\n", ck.passed, ck.failed, ck.failed ? "FAIL" : "PASS");
    return ck.failed ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "stat";
    if (mode == "stat") return run_stat();
    if (mode == "draw") return run_draw();
    if (mode == "engine") return run_engine();
    std::printf("usage: spec_tests stat | draw | engine\n");
    return 2;
}
