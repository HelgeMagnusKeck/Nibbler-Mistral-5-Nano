// think.cpp - nano_think: lever 87's question, measured on the whole model with the App's fastest options. After a read
// the first token is [THINK] (id 34) almost always; could its row join the read's last pass, so the second token (the
// client's first text) comes at once? Today that row is the first decode window's row 0, in the decode form; a row in
// the read's pass has the prompt form (prompt_a8, prompt_moe4, prompt_t4x2: other kernels and number formats). Per
// prompt (each user message at reasoning efforts "low" and "high"): the read alone (the first token, the hit rate),
// the [THINK] row as a decode step (today's logits for the second token, the full head) and as an extra row of the
// read (logits for its last 2 rows), compared: greedy second tokens that differ, sampled ones (the server's default
// sampling, 16 seeds), the largest logit difference; the read's first row must be the same bytes either way. Then
// what each form costs or saves: the read with and without the extra row; the 1-row decode step of [THINK] against the
// first MTP round as the engine runs it (draft of depth d over the head's pending row, verify window of d + 1 rows,
// argmax), d = 1..3, every slot state restored from a snapshot taken at the read's end. Prints the counts and medians.
// Run: pwsh -File tools\gpu.ps1 -TimeoutSec 300 build\l87\bin\nano_think.exe [--models dir] [--trunk4-file f]
//      [--prompts tests\nano\hot_prompts_build.txt] [--n 40] [--reps 1] [--follow 0 [--follow-cases 40]] [--probe N]
//      [--live N]
// --follow N: for the first --follow-cases cases, N greedy tokens after the second one from each form (plain decode
// steps): where the answers part (the prompt form's [THINK] row also changes the state every later token reads).
// --prompt-forms 0: prompt_a8, prompt_moe4 and prompt_t4x2 off. Then prompt rows have the decode form's bits without
// moe_sparse (--moe-sparse 0: the extra row's logits are the decode row's, byte for byte), not with it (forward.h
// moe_sparse: the routed experts' w2 sums differ, lever 89). --kv8 0, --moe-sparse 0, --trunk4 none (or other groups):
// those options off, to find which one parts a prompt row from a decode row; --expert-s2 0 (with moe_sparse: E4M3
// expert scales), --ablate N (Forward::ablate for the decode steps, e.g. 1048576: the experts' w1 without the
// dead-unit mask).
// --probe N (lever 89): instead of the measurement, for the first N cases: the [THINK] row as the read's extra row
// (prompt form) against the decode step, layer by layer through Forward::probe (passes without graphs): the streams
// after every sublayer, each sublayer's output (u1; u2 = the shared expert), each MoE layer's shortcut read, router
// choice and weights, the combine's rows (latent up's input) and the decode step's expert h. Where the streams part
// first, and inside that MoE layer both forms' kernels replayed on the same values (latent down and its f16 rounding,
// w1: prompt experts_w1_grouped / decode experts_w1_dec, w2: prompt experts_w2_units16 / decode
// experts_w2_sparse_parts + the parts' tree, the combine of each) against what the two passes produced. With
// --prompt-forms 0 and moe_sparse the forms part at the routed experts' w2 alone: a fixed f32 chain sum per pair
// against f16 tensor-core tiles, other sums, which a few bf16 outputs per layer round differently.
// --live N (lever 89): instead of the measurement, for the first N cases: a conversation that goes on from the slot's
// own state past 8 written tokens (decode rows) against a cold read of the same ids (prompt rows), the last row's
// logits.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "src/gpu/gpu.h"
#include "src/gpu/stream.h"
#include "src/nano/dims.h"
#include "src/nano/forward.h"
#include "src/nano/kernels.h"
#include "src/nano/moe_decode.h"
#include "src/nano/moe_prompt.h"
#include "src/nano/moe_sparse.h"
#include "src/nano/sample.h"
#include "src/nano/weights.h"
#include "src/text/tokenizer.h"

namespace {

using namespace fp4;
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

double median(std::vector<double> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
double pct(std::vector<double> v, double q) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, static_cast<size_t>(q * static_cast<double>(v.size())))];
}

int32_t argmax_host(const std::vector<float>& r) {
    int32_t b = 0;
    for (int32_t i = 1; i < static_cast<int32_t>(r.size()); ++i)
        if (r[static_cast<size_t>(i)] > r[static_cast<size_t>(b)]) b = i;
    return b;
}

float from_bf16(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t to_bf16(float f) {   // round to nearest even (finite values)
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
template <class T>
bool same(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}
template <class T>
size_t ndiff(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) return std::max(a.size(), b.size());
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) n += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
    return n;
}
double maxd_bf(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    double m = 0;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) m = std::max(m, std::fabs(static_cast<double>(from_bf16(a[i])) - from_bf16(b[i])));
    return m;
}
double maxd_f(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) m = std::max(m, std::fabs(static_cast<double>(a[i]) - b[i]));
    return m;
}

// --probe: what one pass gives for the [THINK] row (host copies)
struct Rec {
    std::vector<std::vector<uint16_t>> st;        // [sublayer + 1][3 x 3072]: the streams after the sublayer's write
    std::vector<std::vector<float>> u1, u2;       // [sublayer][3072]: what it wrote (u2: the shared expert)
    std::vector<std::vector<uint16_t>> xs, lat;   // [moe]: the shortcut read [3072], the combine's rows [768]
    std::vector<std::vector<int32_t>> ids;        // [moe][10]
    std::vector<std::vector<float>> wts;          // [moe][10]
    std::vector<std::vector<uint16_t>> h;         // [moe][10 x 4096]: decode only, f16 by the grouping's slot
    std::vector<float> logits;
    void init(size_t subs, size_t moes) {
        st.assign(subs + 1, {}), u1.assign(subs, {}), u2.assign(subs, {});
        xs.assign(moes, {}), lat.assign(moes, {}), ids.assign(moes, {}), wts.assign(moes, {}), h.assign(moes, {});
    }
};

#define PK(x)                                                                                              \
    do {                                                                                                   \
        const cudaError_t e_ = (x);                                                                        \
        if (e_ != cudaSuccess) return std::printf("FAIL %s: %s\n", #x, cudaGetErrorString(e_)), 1;        \
    } while (0)

// --probe N: the layer-by-layer comparison above; prints per case and a tally. 0 when every pass ran.
int probe_run(nano::Forward& F, const nano::Weights& W, const std::vector<std::vector<int32_t>>& cases, int nprobe) {
    using namespace nano;
    const Config& cfg = W.config;
    const size_t subs = cfg.pattern.size(), moes = W.moe.size();
    std::vector<int> moe_of(subs, -1);   // tensor layer -> MoE index
    std::vector<const Block*> block_of(subs, nullptr);
    for (const Block& b : cfg.blocks) {
        if (b.ffn == Ffn::moe && b.ffn_tensors >= 0) moe_of[static_cast<size_t>(b.ffn_tensors)] = b.moe;
        block_of[static_cast<size_t>(b.mixer)] = &b;
        if (b.ffn_sublayer >= 0) block_of[static_cast<size_t>(b.ffn_sublayer)] = &b;
    }
    cudaStream_t s = F.stream();
    Rec* rec = nullptr;
    int tpos = 0, cp0 = 0, cn = 0;
    auto rowof = [&](int p0, int n) { const int r = tpos - p0; return rec && r >= 0 && r < n ? r : -1; };
    auto get = [&](void* dst, const void* src, size_t bytes) {
        cudaStreamSynchronize(s);
        cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost);
    };
    Probe pr;
    pr.streams = [&](int sub, int p0, int n, const uint16_t* R) {
        if (sub < 0) cp0 = p0, cn = n;   // the pass's rows, for input (which has no positions)
        const int r = rowof(p0, n);
        if (r < 0) return;
        auto& v = rec->st[static_cast<size_t>(sub + 1)];
        v.resize(static_cast<size_t>(kStreams) * kDim);
        get(v.data(), R + static_cast<size_t>(r) * v.size(), v.size() * 2);
    };
    pr.output = [&](int sub, int p0, int n, const float* u1, const float* u2) {
        const int r = rowof(p0, n);
        if (r < 0) return;
        rec->u1[static_cast<size_t>(sub)].resize(kDim);
        get(rec->u1[static_cast<size_t>(sub)].data(), u1 + static_cast<size_t>(r) * kDim, kDim * 4);
        if (!u2) return;
        rec->u2[static_cast<size_t>(sub)].resize(kDim);
        get(rec->u2[static_cast<size_t>(sub)].data(), u2 + static_cast<size_t>(r) * kDim, kDim * 4);
    };
    pr.router = [&](int moe, int p0, int n, const int32_t* ids, const float* wts) {
        const int r = rowof(p0, n);
        if (r < 0) return;
        rec->ids[static_cast<size_t>(moe)].assign(ids + kExpertsPerToken * r, ids + kExpertsPerToken * (r + 1));
        rec->wts[static_cast<size_t>(moe)].assign(wts + kExpertsPerToken * r, wts + kExpertsPerToken * (r + 1));
    };
    pr.input = [&](int kind, int layer, int n, const uint16_t* x, int ld, int K) {
        if (kind != kInLatDown && kind != kInLatUp) return;
        const int r = rowof(cp0, cn);
        if (r < 0 || n != cn || layer < 0 || static_cast<size_t>(layer) >= subs || moe_of[static_cast<size_t>(layer)] < 0) return;
        auto& v = (kind == kInLatDown ? rec->xs : rec->lat)[static_cast<size_t>(moe_of[static_cast<size_t>(layer)])];
        v.resize(static_cast<size_t>(K));
        get(v.data(), x + static_cast<size_t>(r) * static_cast<size_t>(ld), static_cast<size_t>(K) * 2);
    };
    pr.expert_h = [&](int moe, int npairs, const uint16_t* h) {
        if (!rec || npairs != kExpertsPerToken) return;   // the decode step of one row
        auto& v = rec->h[static_cast<size_t>(moe)];
        v.resize(static_cast<size_t>(npairs) * kExpertHidden);
        get(v.data(), h, v.size() * 2);
    };

    // the replay's device buffers: one row, its 10 pairs
    constexpr int P = kExpertsPerToken;
    const size_t HN = static_cast<size_t>(P) * kExpertHidden;
    uint16_t *dxs = nullptr, *dx16 = nullptr, *dh_pr = nullptr, *dh_dec = nullptr, *dh_nm = nullptr, *dy16 = nullptr, *dyb = nullptr;
    uint16_t *dlat_pr = nullptr, *dlat_dec = nullptr, *dlat_x = nullptr;
    float *dflat = nullptr, *dparts = nullptr, *dy = nullptr, *dwts = nullptr;
    int32_t* dids = nullptr;
    void* gmem = nullptr;
    PK(cudaMalloc(&dxs, kDim * 2));
    PK(cudaMalloc(&dx16, kLatent * 2));
    PK(cudaMalloc(&dh_pr, HN * 2));
    PK(cudaMalloc(&dh_dec, HN * 2));
    PK(cudaMalloc(&dh_nm, HN * 2));
    PK(cudaMalloc(&dy16, P * kLatent * 2));
    PK(cudaMalloc(&dyb, P * kLatent * 2));
    PK(cudaMalloc(&dlat_pr, kLatent * 2));
    PK(cudaMalloc(&dlat_dec, kLatent * 2));
    PK(cudaMalloc(&dlat_x, kLatent * 2));
    PK(cudaMalloc(&dflat, kLatent * 4));
    PK(cudaMalloc(&dparts, static_cast<size_t>(P) * 8 * kLatent * 4));
    PK(cudaMalloc(&dy, P * kLatent * 4));
    PK(cudaMalloc(&dwts, P * 4));
    PK(cudaMalloc(&dids, P * 4));
    PK(cudaMalloc(&gmem, k::moe_group_bytes(P) + 256));
    const k::MoeGroup g = k::moe_group(reinterpret_cast<void*>((reinterpret_cast<uintptr_t>(gmem) + 255) & ~uintptr_t(255)), P);

    const int32_t kThink = text::tekken::kThink;
    const size_t V = static_cast<size_t>(kVocab);
    const std::vector<int> s0{0};
    int ran = 0, logits_differ = 0, probes_clean = 0, first_moe_w2 = 0, w1_same = 0, w2_differ = 0, replay_ok = 0;
    std::vector<int> first_at;
    for (int ci = 0; ci < nprobe && ci < static_cast<int>(cases.size()); ++ci) {
        const std::vector<int32_t>& ids = cases[static_cast<size_t>(ci)];
        std::vector<int32_t> ids2(ids);
        ids2.push_back(kThink);
        tpos = static_cast<int>(ids.size());
        Rec dec, prm;
        dec.init(subs, moes), prm.init(subs, moes);
        std::vector<float> lg_dec(V), lg_prm(V);
        F.screen(0, -1.f);
        F.probe = {};
        // the read and its snapshot; the decode step through its graph, then again from the snapshot with the probes
        if (!F.reset(0) || !F.run_snap(0, std::span<const int32_t>(ids), 1, {}) || !F.snapshot(0, 0)) return std::printf("FAIL read\n"), 1;
        if (!F.step(s0, std::span<const int32_t>(&kThink, 1))) return std::printf("FAIL step\n"), 1;
        get(lg_dec.data(), F.logits(), V * 4);
        if (!F.restore(0, 0)) return std::printf("FAIL restore\n"), 1;
        F.probe = pr, rec = &dec;
        const bool sd = static_cast<bool>(F.step(s0, std::span<const int32_t>(&kThink, 1)));
        rec = nullptr, F.probe = {};
        if (!sd) return std::printf("FAIL probed step\n"), 1;
        dec.logits.resize(V);
        get(dec.logits.data(), F.logits(), V * 4);
        // the read with the extra row, without and with the probes (logits of its last 2 rows; the [THINK] row's is 1)
        if (!F.reset(0) || !F.run_snap(0, std::span<const int32_t>(ids2), 2, {})) return std::printf("FAIL read + row\n"), 1;
        get(lg_prm.data(), F.logits() + V, V * 4);
        F.probe = pr, rec = &prm;
        const bool sp = F.reset(0) && F.run_snap(0, std::span<const int32_t>(ids2), 2, {});
        rec = nullptr, F.probe = {};
        if (!sp) return std::printf("FAIL probed read\n"), 1;
        prm.logits.resize(V);
        get(prm.logits.data(), F.logits() + V, V * 4);
        ++ran;
        const bool clean = same(lg_dec, dec.logits) && same(lg_prm, prm.logits);
        probes_clean += clean;
        logits_differ += !same(dec.logits, prm.logits);
        std::printf("case %d (%zu tokens): [THINK] row's logits %s (largest difference %.3f); probed passes as without probes: %s\n", ci,
                    ids.size(), same(dec.logits, prm.logits) ? "the same bits" : "differ", maxd_f(dec.logits, prm.logits), clean ? "yes" : "NO");
        // the sublayers in the order they run: the embedding (-1), then each block's mixer and FFN
        int first = -2;
        if (!same(dec.st[0], prm.st[0])) first = -1;
        int last_same = -1;
        for (const Block& b : cfg.blocks) {
            for (int sub : {b.mixer, b.ffn_sublayer}) {
                if (sub < 0 || first != -2) continue;
                if (dec.st[static_cast<size_t>(sub + 1)].empty() || prm.st[static_cast<size_t>(sub + 1)].empty())
                    return std::printf("FAIL no streams probed at sublayer %d\n", sub), 1;
                if (!same(dec.st[static_cast<size_t>(sub + 1)], prm.st[static_cast<size_t>(sub + 1)])) first = sub;
                else last_same = sub;
            }
        }
        first_at.push_back(first);
        if (first == -2) {
            std::printf("  the streams have the same bits after every sublayer\n");
            continue;
        }
        if (first < 0) {
            std::printf("  the embedding's streams differ\n");
            continue;
        }
        const Block& fb = *block_of[static_cast<size_t>(first)];
        const bool is_ffn = first == fb.ffn_sublayer;
        const char* what = !is_ffn ? (fb.kind == Mixer::gdp ? "GDP mixer" : "DSA mixer") : fb.ffn == Ffn::moe ? "MoE FFN" : "dense FFN";
        const size_t fs = static_cast<size_t>(first);
        std::printf("  streams: the same bits through sublayer %d; first difference after sublayer %d '%c' (%s%s): %zu of %zu values, largest %.4g\n",
                    last_same, first, cfg.pattern[fs], what, fb.ffn == Ffn::moe && is_ffn ? (" " + std::to_string(fb.moe)).c_str() : "",
                    ndiff(dec.st[fs + 1], prm.st[fs + 1]), dec.st[fs + 1].size(), maxd_bf(dec.st[fs + 1], prm.st[fs + 1]));
        if (!(is_ffn && fb.ffn == Ffn::moe)) {
            std::printf("  its output u1: %zu of %zu differ\n", ndiff(dec.u1[fs], prm.u1[fs]), dec.u1[fs].size());
            continue;
        }
        const int m = fb.moe;
        const size_t ms = static_cast<size_t>(m);
        const bool xs_same = same(dec.xs[ms], prm.xs[ms]), ids_same = same(dec.ids[ms], prm.ids[ms]), wts_same = same(dec.wts[ms], prm.wts[ms]);
        std::printf("  MoE %d: shortcut read %s, router ids %s, weights %s; shared expert (u2) %s; combine rows %zu of %zu differ (largest %.4g); "
                    "routed out (u1) %zu of %zu differ (largest %.4g)\n",
                    m, xs_same ? "same" : "DIFFER", ids_same ? "same" : "DIFFER", wts_same ? "same" : "DIFFER",
                    same(dec.u2[fs], prm.u2[fs]) ? "same" : "DIFFERS", ndiff(dec.lat[ms], prm.lat[ms]), dec.lat[ms].size(),
                    maxd_bf(dec.lat[ms], prm.lat[ms]), ndiff(dec.u1[fs], prm.u1[fs]), dec.u1[fs].size(), maxd_f(dec.u1[fs], prm.u1[fs]));
        if (!xs_same || !ids_same || !wts_same || dec.h[ms].size() != HN || dec.xs[ms].size() != static_cast<size_t>(kDim)) continue;
        // replay inside MoE m on the decode step's values: latent down (one row), the f16 rounding, the grouping of its
        // 10 experts, then each form's kernels
        const MoeW& M = W.moe[ms];
        const k::ExpertSet set{M.codes, M.scales, M.scale2, M.w1_chains, M.w2_chains, M.s2, M.esc};
        const k::ExpertSet set_mask{M.codes, M.scales, M.scale2, M.w1_chains, M.w2_chains, M.s2, M.esc, M.alive};
        PK(cudaMemcpy(dxs, dec.xs[ms].data(), kDim * 2, cudaMemcpyHostToDevice));
        PK(cudaMemcpy(dids, dec.ids[ms].data(), P * 4, cudaMemcpyHostToDevice));
        PK(cudaMemcpy(dwts, dec.wts[ms].data(), P * 4, cudaMemcpyHostToDevice));
        PK(linear(M.down, dxs, kDim, dflat, kLatent, 1, s));
        PK(k::gather_f16(dflat, kLatent, kLatent, nullptr, 1, dx16, s));
        PK(k::moe_group_build(dids, P, g, s));
        PK(k::experts_w1_grouped(set, g, dx16, dh_pr, s));          // the prompt chunk's w1 (A16 tiles)
        PK(k::experts_w1_dec(set_mask, g, P, dx16, dh_dec, s));     // the decode step's (with the dead-unit mask)
        PK(k::experts_w1_dec(set, g, P, dx16, dh_nm, s));           // the decode kernel without the mask
        PK(k::experts_w2_units16(set, g, std::min(P, kExperts + P / k::kGroupCols), dh_pr, dy16, s));   // prompt w2
        PK(k::moe_combine16(dy16, dwts, 1, M.lnorm, dlat_pr, s));
        PK(k::experts_w2_sparse_parts(set_mask, g, P, dh_dec, dparts, s));   // decode w2: chains, then the tree
        PK(k::experts_w2_parts_sum(dparts, dy, P, s));
        PK(k::moe_combine_parts(dparts, dwts, 1, M.lnorm, dlat_dec, s));
        PK(cudaStreamSynchronize(s));
        std::vector<uint16_t> h_pr(HN), h_dec(HN), h_nm(HN), y16(static_cast<size_t>(P) * kLatent), lat_pr(kLatent), lat_dec(kLatent), lat_x(kLatent);
        std::vector<float> y(static_cast<size_t>(P) * kLatent);
        PK(cudaMemcpy(h_pr.data(), dh_pr, HN * 2, cudaMemcpyDeviceToHost));
        PK(cudaMemcpy(h_dec.data(), dh_dec, HN * 2, cudaMemcpyDeviceToHost));
        PK(cudaMemcpy(h_nm.data(), dh_nm, HN * 2, cudaMemcpyDeviceToHost));
        PK(cudaMemcpy(y16.data(), dy16, y16.size() * 2, cudaMemcpyDeviceToHost));
        PK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
        PK(cudaMemcpy(lat_pr.data(), dlat_pr, kLatent * 2, cudaMemcpyDeviceToHost));
        PK(cudaMemcpy(lat_dec.data(), dlat_dec, kLatent * 2, cudaMemcpyDeviceToHost));
        // the combine of the decode's y rounded to bf16, through the prompt's combine kernel
        std::vector<uint16_t> yb(y.size());
        for (size_t i = 0; i < y.size(); ++i) yb[i] = to_bf16(y[i]);
        PK(cudaMemcpy(dyb, yb.data(), yb.size() * 2, cudaMemcpyHostToDevice));
        PK(k::moe_combine16(dyb, dwts, 1, M.lnorm, dlat_x, s));
        PK(cudaStreamSynchronize(s));
        PK(cudaMemcpy(lat_x.data(), dlat_x, kLatent * 2, cudaMemcpyDeviceToHost));
        size_t dead_only = 0, other = 0;   // prompt w1 against decode w1 with the mask: where they differ
        for (size_t i = 0; i < HN; ++i)
            if (h_pr[i] != h_dec[i]) (h_dec[i] == 0 ? dead_only : other)++;
        double ymax = 0;
        for (float v : y) ymax = std::max(ymax, std::fabs(static_cast<double>(v)));
        const size_t yd = ndiff(yb, y16);
        const bool rep_dec = same(h_dec, dec.h[ms]) && same(lat_dec, dec.lat[ms]), rep_prm = same(lat_pr, prm.lat[ms]);
        const bool w1s = same(h_pr, h_nm) && other == 0;
        w1_same += w1s, w2_differ += yd > 0, replay_ok += rep_dec && rep_prm, first_moe_w2 += w1s && yd > 0 && rep_dec && rep_prm;
        std::printf("  replay in MoE %d (one row, 10 experts): w1 prompt kernel against the decode kernel without the mask: %s; with the mask: %zu "
                    "values differ, %zu of them where the mask wrote 0 (dead units, whose w2 codes are all 0)\n",
                    m, same(h_pr, h_nm) ? "the same bits" : (std::to_string(ndiff(h_pr, h_nm)) + " values DIFFER").c_str(), dead_only + other, dead_only);
        std::printf("    decode chain (w1 with the mask, sparse w2, parts' tree in the combine) gives the decode step's h and combine rows: %s; prompt "
                    "chain (A16 w1, units16 w2, combine16) gives the read's combine rows: %s\n",
                    rep_dec ? "yes" : "NO", rep_prm ? "yes" : "NO");
        std::printf("    w2 on the same h: bf16(sparse chains) against units16 tiles: %zu of %zu values differ (largest |y| %.4g, largest difference %.4g); "
                    "the combine of bf16(sparse y) through combine16 = the decode's combine rows: %s\n",
                    yd, yb.size(), ymax, maxd_bf(yb, y16), same(lat_x, lat_dec) ? "yes" : "NO");
    }
    cudaFree(dxs), cudaFree(dx16), cudaFree(dh_pr), cudaFree(dh_dec), cudaFree(dh_nm), cudaFree(dy16), cudaFree(dyb);
    cudaFree(dlat_pr), cudaFree(dlat_dec), cudaFree(dlat_x), cudaFree(dflat), cudaFree(dparts), cudaFree(dy), cudaFree(dwts), cudaFree(dids), cudaFree(gmem);
    std::string at;
    for (int x : first_at) at += " " + std::to_string(x);
    std::printf("\nprobe: %d cases; [THINK] row's logits differ in %d; probed passes give the unprobed logits in %d; first differing sublayer per case:%s\n",
                ran, logits_differ, probes_clean, at.empty() ? " -" : at.c_str());
    std::printf("probe: w1 forms the same bits in %d; w2 forms differ in %d; both replays reproduce their pass in %d; all of that (the forms part at "
                "w2 alone) in %d of %d\n",
                w1_same, w2_differ, replay_ok, first_moe_w2, ran);
    std::printf("PASS (measurement)\n");
    return 0;
}

// --live N: for the first N cases, a conversation that goes on from the slot's own state past written tokens (the
// engine's live resume: no restore, the new ids read in the prompt form) against a cold read of the same ids: the read,
// `gen` greedy decode steps (the written tokens' rows in the decode form), then `more` ids read from there; the cold
// read takes all of them in the prompt form. The last row's logits compared.
int live_run(nano::Forward& F, const std::vector<std::vector<int32_t>>& cases, int nlive) {
    const size_t V = static_cast<size_t>(nano::kVocab);
    const std::vector<int> s0{0};
    constexpr int gen = 8;
    const std::vector<int32_t> more = {3, 1091, 1044, 1117, 1046, 4};   // [INST] + 4 text ids + [/INST]
    std::vector<float> a(V), b(V);
    int ran = 0, differ = 0;
    std::vector<double> md;
    F.screen(0, -1.f);
    for (int ci = 0; ci < nlive && ci < static_cast<int>(cases.size()); ++ci) {
        std::vector<int32_t> all(cases[static_cast<size_t>(ci)]);
        if (!F.reset(0) || !F.run_snap(0, std::span<const int32_t>(all), 1, {})) return std::printf("FAIL read\n"), 1;
        // the written tokens but the last fed as decode steps (what a finished request leaves in its slot); the next
        // request continues all of them: its read starts with the last written token
        std::vector<int32_t> rest;
        for (int g = 0; g < gen; ++g) {
            int32_t t = 0;
            if (!F.argmax(std::span<int32_t>(&t, 1))) return std::printf("FAIL argmax\n"), 1;
            all.push_back(t);
            if (g + 1 == gen) rest.push_back(t);
            else if (!F.step(s0, std::span<const int32_t>(&t, 1))) return std::printf("FAIL step\n"), 1;
        }
        rest.insert(rest.end(), more.begin(), more.end());
        if (!F.run_snap(0, std::span<const int32_t>(rest), 1, {})) return std::printf("FAIL live read\n"), 1;
        if (cudaMemcpy(a.data(), F.logits(), V * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return std::printf("FAIL logits\n"), 1;
        all.insert(all.end(), more.begin(), more.end());
        if (!F.reset(0) || !F.run_snap(0, std::span<const int32_t>(all), 1, {})) return std::printf("FAIL cold read\n"), 1;
        if (cudaMemcpy(b.data(), F.logits(), V * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return std::printf("FAIL logits\n"), 1;
        ++ran;
        const bool d = !same(a, b);
        differ += d;
        md.push_back(maxd_f(a, b));
        std::printf("case %d (%zu + %d written + %zu tokens): live resume against cold read: %s (largest logit difference %.3f, argmax %d / %d)\n", ci,
                    cases[static_cast<size_t>(ci)].size(), gen, more.size(), d ? "differ" : "the same bits", md.back(), argmax_host(a), argmax_host(b));
    }
    std::printf("\nlive: %d of %d live resumes past written tokens differ from the cold read; largest logit difference median %.3f, max %.3f\n", differ,
                ran, median(md), pct(md, 1.0));
    std::printf("PASS (measurement)\n");
    return 0;
}

std::vector<std::string> read_lines(const std::string& path) {
    std::vector<std::string> out;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return out;
    std::string all;
    char buf[4096];
    for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) all.append(buf, n);
    std::fclose(f);
    for (size_t p = 0; p < all.size();) {
        size_t q = all.find('\n', p);
        if (q == std::string::npos) q = all.size();
        std::string line = all.substr(p, q - p);
        p = q + 1;
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (!line.empty() && line[0] != '#') out.push_back(line);
    }
    return out;
}

int run(int argc, char** argv) {
#ifdef _WIN32
    std::string models = "D:\\Models\\Mistral-5-Nano-95B-A7B-Preview";
    // the App's download of the 4-bit side file (--trunk4-file for another)
    const char* local = std::getenv("LOCALAPPDATA");
    std::string t4file = std::string(local ? local : "") + "\\Nibbler-Mistral\\models\\trunk4\\trunk-nvfp4.safetensors";
    std::string prompts_file = "tests\\nano\\hot_prompts_build.txt";
#else
    std::string models = "/mnt/d/Models/Mistral-5-Nano-95B-A7B-Preview";
    const char* user = std::getenv("USER");   // WSL's user name is the Windows one on this machine
    std::string t4file = "/mnt/c/Users/" + std::string(user ? user : "") + "/AppData/Local/Nibbler-Mistral/models/trunk4/trunk-nvfp4.safetensors";
    std::string prompts_file = "tests/nano/hot_prompts_build.txt";
#endif
    int nprompts = 40, reps = 1, follow = 0, follow_cases = 40;
    bool prompt_forms = true, kv8 = true, moe_sparse = true, expert_s2 = true;
    int ablate = 0, nprobe = 0, nlive = 0;
    std::string t4groups = "gdp,dsa,dense,shared,mtp";
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i], v = argv[i + 1];
        if (a == "--models") models = v;
        else if (a == "--trunk4-file") t4file = v;
        else if (a == "--prompts") prompts_file = v;
        else if (a == "--n") nprompts = std::atoi(v.c_str());
        else if (a == "--reps") reps = std::max(1, std::atoi(v.c_str()));
        else if (a == "--follow") follow = std::max(0, std::atoi(v.c_str()));
        else if (a == "--follow-cases") follow_cases = std::atoi(v.c_str());
        else if (a == "--prompt-forms") prompt_forms = std::atoi(v.c_str()) != 0;
        else if (a == "--kv8") kv8 = std::atoi(v.c_str()) != 0;
        else if (a == "--expert-s2") expert_s2 = std::atoi(v.c_str()) != 0;
        else if (a == "--ablate") ablate = std::atoi(v.c_str());
        else if (a == "--moe-sparse") moe_sparse = std::atoi(v.c_str()) != 0;
        else if (a == "--trunk4") t4groups = v;
        else if (a == "--probe") nprobe = std::max(0, std::atoi(v.c_str()));
        else if (a == "--live") nlive = std::max(0, std::atoi(v.c_str()));
        else return std::printf("FAIL unknown argument %s\n", a.c_str()), 1;
    }
    const std::vector<std::string> lines = read_lines(prompts_file);
    if (lines.empty()) return std::printf("FAIL no prompts in %s\n", prompts_file.c_str()), 1;
    text::Tokenizer tok;
    std::string terr;
    if (!tok.load(models, &terr)) return std::printf("FAIL tokenizer: %s\n", terr.c_str()), 1;
    struct Case {
        std::vector<int32_t> ids;
        const char* effort;
    };
    std::vector<Case> cases;
    for (int q = 0; q < nprompts && q < static_cast<int>(lines.size()); ++q)
        for (const char* e : {"low", "high"}) {
            Case c;
            c.effort = e;
            tok.encode_with_special(std::string("<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"") + e + "\"}[/MODEL_SETTINGS][INST]" +
                                        lines[static_cast<size_t>(q)] + "[/INST]",
                                    c.ids);
            cases.push_back(std::move(c));
        }

    auto dev = gpu::start();
    if (!dev) return std::printf("FAIL %s\n", dev.error().message.c_str()), 1;
    // the App's fastest options (the server's command line of the lever's measurement)
    nano::PlanOptions po;
    po.trunk8 = true, po.head8 = true, po.head_screen = true, po.mtp = true;
    const int t4 = t4groups == "none" ? 0 : nano::parse_trunk4(t4groups);
    if (t4 < 0) return std::printf("FAIL --trunk4 %s\n", t4groups.c_str()), 1;
    po.trunk4 = static_cast<unsigned>(t4);
    if (t4) po.trunk4_file = t4file;
    po.h16_rows = 4096;
    po.moe_sparse = moe_sparse, po.expert_s2 = moe_sparse && expert_s2;
    auto plan = nano::make_plan(models, po);
    if (!plan) return std::printf("FAIL %s\n", plan.error().message.c_str()), 1;
    nano::ForwardOptions fo;
    fo.max_chunk = 4096;
    fo.slots = 2;
    fo.max_logit_rows = 2;
    fo.max_context = 8192;
    fo.mtp = 3, fo.mtp_prob = true, fo.mtp_hot = 32768;
    fo.copy = 127;
    fo.step_rows = 2 * 33 > 128 ? 2 * 33 : 128;
    fo.head_screen = 16384;
    fo.prompt_a8 = prompt_forms ? 2 : 0, fo.prompt_moe4 = prompt_forms, fo.prompt_t4x2 = prompt_forms;
    fo.kv8 = kv8, fo.moe_sparse = moe_sparse;
    fo.snapshots = 1;
    auto arena = gpu::Arena::create(plan->device_bytes() + nano::Forward::device_bytes(fo));
    if (!arena) return std::printf("FAIL %s\n", arena.error().message.c_str()), 1;
    auto stream = gpu::Stream::create(dev->priority_greatest);
    if (!stream) return std::printf("FAIL %s\n", stream.error().message.c_str()), 1;
    const auto tl = Clock::now();
    auto wr = nano::load(std::move(*plan), **arena, stream->get());
    if (!wr) return std::printf("FAIL load: %s\n", wr.error().message.c_str()), 1;
    auto fr = nano::Forward::create(**wr, **arena, fo, stream->get());
    if (!fr) return std::printf("FAIL %s\n", fr.error().message.c_str()), 1;
    nano::Forward& F = **fr;
    F.ablate = ablate;
    std::printf("loaded in %.1f s; trunk8, head8 + screen, trunk4 %s%s%s%s, %s, mtp 3 (hot 32768), decode ablate %d; %zu cases (%d prompts x low / high)\n",
                ms_since(tl) / 1000, t4 ? nano::trunk4_text(po.trunk4).c_str() : "none", kv8 ? ", kv8" : "", moe_sparse ? ", moe_sparse" : "",
                po.expert_s2 ? " (expert_s2)" : "",
                prompt_forms ? "prompt_a8 2, prompt_moe4, prompt_t4x2" : "no prompt-row options", ablate, cases.size(),
                nprompts);
    std::fflush(stdout);
    if (nprobe > 0 || nlive > 0) {
        std::vector<std::vector<int32_t>> ids;
        for (const Case& c : cases) ids.push_back(c.ids);
        if (nprobe > 0 && probe_run(F, **wr, ids, nprobe) != 0) return 1;
        return nlive > 0 ? live_run(F, ids, nlive) : 0;
    }

    const int32_t kThink = text::tekken::kThink;
    const size_t V = static_cast<size_t>(nano::kVocab);
    std::vector<float> r_first(V), r_first2(V), r_dec(V), r_prm(V);
    const std::vector<int> s0{0};
    nano::Sampler sampler;
    nano::SampleParams sp;
    sp.temperature = 1.0f, sp.top_p = 1.0f, sp.min_p = 0.005f, sp.top_k = 0;   // the server's default (api.h)
    const float margin0 = 0.f;
    int hits = 0, greedy_diff = 0, first_diff = 0, row_diff = 0, sampled_n = 0, sampled_diff = 0, hit_greedy_diff = 0;
    int followed = 0, follow_same = 0;
    std::vector<double> part_at;   // per followed case whose answers part: the index of the first differing token
    std::vector<int32_t> fa, fb;
    // n greedy tokens after `t` (screened head, margin 0: the argmax exact)
    auto follow_tokens = [&](int32_t t, std::vector<int32_t>& out) -> bool {
        out.clear();
        out.push_back(t);
        F.screen(0, 0.f);
        for (int g = 0; g < follow; ++g) {
            int32_t nx = 0;
            if (!F.step(s0, std::span<const int32_t>(&t, 1)) || !F.argmax(std::span<int32_t>(&nx, 1))) return false;
            out.push_back(t = nx);
        }
        F.screen(0, -1.f);
        return true;
    };
    std::vector<double> maxdiff, t_read, t_read2, t_extra, t_step1, t_draft[4], t_ver[4], t_round[4];
    auto get_row = [&](int r, std::vector<float>& out) -> bool {
        return cudaMemcpy(out.data(), F.logits() + static_cast<size_t>(r) * V, V * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
    };
    // a warm-up read and step (graphs, kernels loaded)
    for (int w = 0; w < 2; ++w) {
        if (!F.reset(0) || !F.run_snap(0, cases[0].ids, 1, {}) || !F.step(s0, std::span<const int32_t>(&kThink, 1)))
            return std::printf("FAIL warm-up\n"), 1;
    }
    for (int rep = 0; rep < reps; ++rep)
        for (size_t ci = 0; ci < cases.size(); ++ci) {
            const Case& c = cases[ci];
            const std::span<const int32_t> ids(c.ids);
            std::vector<int32_t> ids2(c.ids);
            ids2.push_back(kThink);
            // A: the read as today, its last row's logits (the first token), a snapshot at its end
            F.screen(0, -1.f);
            if (!F.reset(0)) return std::printf("FAIL reset\n"), 1;
            auto t0 = Clock::now();
            if (!F.run_snap(0, ids, 1, {})) return std::printf("FAIL read\n"), 1;
            const double ta = ms_since(t0);
            if (!get_row(0, r_first)) return std::printf("FAIL logits\n"), 1;
            const int32_t t1 = argmax_host(r_first);
            if (rep == 0) hits += t1 == kThink;
            if (!F.snapshot(0, 0)) return std::printf("FAIL snapshot\n"), 1;
            // today's second-token logits: [THINK] as a decode row (the full head, so the whole row compares)
            if (!F.step(s0, std::span<const int32_t>(&kThink, 1)) || !get_row(0, r_dec)) return std::printf("FAIL decode row\n"), 1;
            const bool fol = rep == 0 && follow > 0 && static_cast<int>(ci) < follow_cases;
            if (fol && !follow_tokens(argmax_host(r_dec), fa)) return std::printf("FAIL follow\n"), 1;
            // B: the read with [THINK] as one more row, logits for its last 2 rows (prompt form)
            if (!F.reset(0)) return std::printf("FAIL reset\n"), 1;
            t0 = Clock::now();
            if (!F.run_snap(0, std::span<const int32_t>(ids2), 2, {})) return std::printf("FAIL read + row\n"), 1;
            const double tb = ms_since(t0);
            if (!get_row(0, r_first2) || !get_row(1, r_prm)) return std::printf("FAIL logits\n"), 1;
            if (fol) {
                if (!follow_tokens(argmax_host(r_prm), fb)) return std::printf("FAIL follow\n"), 1;
                ++followed;
                size_t at = 0;
                while (at < fa.size() && fa[at] == fb[at]) ++at;
                if (at == fa.size()) ++follow_same;
                else part_at.push_back(static_cast<double>(at));
            }
            // A again (the read's time on both sides of B)
            if (!F.reset(0)) return std::printf("FAIL reset\n"), 1;
            t0 = Clock::now();
            if (!F.run_snap(0, ids, 1, {})) return std::printf("FAIL read\n"), 1;
            const double ta2 = ms_since(t0);
            t_read.push_back(0.5 * (ta + ta2));
            t_read2.push_back(tb);
            t_extra.push_back(tb - 0.5 * (ta + ta2));
            if (rep == 0) {
                first_diff += std::memcmp(r_first.data(), r_first2.data(), V * 4) != 0;
                row_diff += std::memcmp(r_dec.data(), r_prm.data(), V * 4) != 0;
                const int32_t gd = argmax_host(r_dec), gp = argmax_host(r_prm);
                greedy_diff += gd != gp;
                if (t1 == kThink) hit_greedy_diff += gd != gp;
                float md = 0;
                for (size_t v = 0; v < V; ++v) md = std::max(md, std::fabs(r_dec[v] - r_prm[v]));
                maxdiff.push_back(md);
                std::vector<int32_t> hist(c.ids);
                hist.push_back(kThink);
                for (uint64_t seed = 1; seed <= 16; ++seed) {
                    sp.seed = seed;
                    const uint32_t at = static_cast<uint32_t>(hist.size());
                    const int32_t a = sampler.choose(r_dec, sp, hist, at), b = sampler.choose(r_prm, sp, hist, at);
                    ++sampled_n, sampled_diff += a != b;
                }
                if (gd != gp) {
                    std::string sa, sb;
                    tok.decode(std::span<const int32_t>(&gd, 1), sa);
                    tok.decode(std::span<const int32_t>(&gp, 1), sb);
                    std::printf("case %zu (%s, %zu tokens, first %d): second token decode form %d '%s' (%.3f), prompt form %d '%s' (%.3f)\n", ci, c.effort,
                                c.ids.size(), t1, gd, sa.c_str(), r_dec[static_cast<size_t>(gd)], gp, sb.c_str(), r_prm[static_cast<size_t>(gp)]);
                }
            }
            // costs from the read's end (snapshot restored: position T, the head's pending row T - 1), greedy margins
            F.screen(0, margin0);
            int32_t am[4] = {};
            if (!F.restore(0, 0)) return std::printf("FAIL restore\n"), 1;
            t0 = Clock::now();
            if (!F.step(s0, std::span<const int32_t>(&kThink, 1)) || !F.argmax(std::span<int32_t>(am, 1))) return std::printf("FAIL step\n"), 1;
            t_step1.push_back(ms_since(t0));
            for (int d = 1; d <= 3; ++d) {
                if (!F.restore(0, 0)) return std::printf("FAIL restore\n"), 1;
                int32_t dr[3] = {};
                float pr[3] = {};
                t0 = Clock::now();
                if (!F.draft(s0, std::span<const int32_t>(&kThink, 1), d, std::span<int32_t>(dr, static_cast<size_t>(d)), std::span<float>(pr, static_cast<size_t>(d))))
                    return std::printf("FAIL draft\n"), 1;
                const auto t1c = Clock::now();
                int32_t win[4] = {kThink, dr[0], dr[1], dr[2]};
                if (!F.step(s0, std::span<const int32_t>(win, static_cast<size_t>(d + 1)), d + 1) || !F.argmax(std::span<int32_t>(am, static_cast<size_t>(d + 1))))
                    return std::printf("FAIL verify\n"), 1;
                const double tr = ms_since(t0);
                if (!F.accept(0, 1)) return std::printf("FAIL accept\n"), 1;
                t_draft[d].push_back(std::chrono::duration<double, std::milli>(t1c - t0).count());
                t_ver[d].push_back(tr - t_draft[d].back());
                t_round[d].push_back(tr);
            }
        }
    const int N = static_cast<int>(cases.size());
    std::printf("\nfirst token [THINK]: %d of %d reads (%.1f %%)\n", hits, N, 100.0 * hits / N);
    std::printf("the read's last row with and without the extra row: %d of %d differ (0 expected: causal rows)\n", first_diff, N);
    std::printf("the [THINK] row's logits, extra row against decode row: %d of %d cases not the same bytes\n", row_diff, N);
    std::printf("second token, greedy: prompt form differs from the decode form in %d of %d cases (%d of the %d where the first token is [THINK])\n",
                greedy_diff, N, hit_greedy_diff, hits);
    std::printf("second token, sampled (T 1, min_p 0.005, 16 seeds each): %d of %d draws differ (%.2f %%)\n", sampled_diff, sampled_n,
                100.0 * sampled_diff / std::max(1, sampled_n));
    if (followed > 0) {
        std::string at;
        for (double x : part_at) at += " " + std::to_string(static_cast<int>(x));
        std::printf("answers of %d greedy tokens after the [THINK] row (second token included): %d of %d the same in both forms; the others part at token%s\n",
                    follow + 1, follow_same, followed, at.empty() ? " -" : at.c_str());
    }
    std::printf("largest logit difference per case: median %.3f, 90th %.3f, max %.3f\n", median(maxdiff), pct(maxdiff, 0.9), pct(maxdiff, 1.0));
    std::printf("\nread (wall, ms; medians of %zu): alone %.2f, with the extra row and 2 logit rows %.2f, difference median %.2f (10th %.2f, 90th %.2f)\n",
                t_read.size(), median(t_read), median(t_read2), median(t_extra), pct(t_extra, 0.1), pct(t_extra, 0.9));
    std::printf("from the read's end (wall, ms, medians): [THINK] as a 1-row decode step + argmax %.2f\n", median(t_step1));
    for (int d = 1; d <= 3; ++d)
        std::printf("  first round of depth %d: draft %.2f + verify window of %d rows + argmax %.2f = %.2f (the 1-row step saves %.2f)\n", d,
                    median(t_draft[d]), d + 1, median(t_ver[d]), median(t_round[d]), median(t_round[d]) - median(t_step1));
    std::printf("PASS (measurement; nothing to compare against)\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) { return run(argc, argv); }
