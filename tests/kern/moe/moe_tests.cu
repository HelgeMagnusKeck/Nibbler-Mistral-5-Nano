// moe_tests.cu - proves fp4_kern_moe on the real weights of layers 0 and 20: routing, weights and outputs of 32
// rows against the numpy reference of gen_moe.py (data/moe_L*.bin, itself checked against spec 04 4.7); every row
// of an n-row call equal bit for bit to the row alone (n = 1..32, permuted, n_live, identical and near-identical
// rows sharing experts: design A4); a PDL graph equal to plain launches; then time per layer against the byte model.
//   kern_moe_tests            everything
//   kern_moe_tests check      checks only
//   kern_moe_tests speed      speed lines only (layer 0)
//   kern_moe_tests prompt     prompt path (moe_prompt) at 4,096 rows: identity to moe() and time per layer
//   kern_moe_tests prompt16   the same with y stored as f16 (stage 2 moe_y) in both paths
//   kern_moe_tests prompta8q  stage 2 moe_a8 (W4A8): y vs a host emulation, moe() == moe_prompt per row, every tile shape
//                             (form H4), and E2, E1
//   kern_moe_tests prompta8   the same (H4, one shape) and the routed stage / block A16 vs H4 / E2 / E1 at 4,096 and
//                             8,192 rows
//   kern_moe_tests storea8    the routed stage of H4 with transcoded vs stored (simulated) weights, 4,096 / 8,192 rows
//   kern_moe_tests reala8     decode (speed real, y f16): A16, H4, E2, E1, two rounds
//   kern_moe_tests promptk4   prompt_k4x2 (MoeLayer::a4): y vs a host emulation of the same arithmetic, layers 0 and 20
//   kern_moe_tests speedk4    the routed stage and the block, H4 vs k4x2, at 4,096 / 8,192 / 16,384 rows (A B B A)
#include "src/kern/moe/moe.h"
#include "src/kern/prod/prod.h"
#include "tests/kern/prod/kt.h"

using namespace fp4::kern;

namespace {

int g_fail = 0;
const int kNs[] = {1, 2, 3, 4, 5, 8, 11, 16, 32};
constexpr size_t kDenseBytes = 256ull * 2048 * 2 + 2048 * 2 + 3ull * 512 * 2048 * 2;   // router, gate vec, shared
constexpr size_t kExpertBytes = 3ull * (512 * 1024 + 512 * 128);                        // 1,769,472

struct Weights {
    MoeLayer L;
    std::vector<void*> allocs;
    void* dev(const std::vector<uint8_t>& v) {
        void* p = kt::dev_upload(v);
        allocs.push_back(p);
        return p;
    }
    void release() {
        for (void* p : allocs) CK(cudaFree(p));
        allocs.clear();
    }
};

// Reads one layer from the checkpoint and builds the load-time layouts of moe.h (a stand-in for src/load).
Weights load_layer(const kt::Ckpt& ck, int layer) {
    const std::string P = "model.language_model.layers." + std::to_string(layer) + ".mlp.";
    Weights w;
    w.L.router = w.dev(ck.read(P + "gate.weight"));
    w.L.gate_vec = w.dev(ck.read(P + "shared_expert_gate.weight"));
    {
        const std::vector<uint8_t> g = ck.read(P + "shared_expert.gate_proj.weight"), u = ck.read(P + "shared_expert.up_proj.weight");
        std::vector<uint8_t> f(g.size() * 2);
        moe_interleave_gate_up(g.data(), u.data(), 2048 * 2, f.data());
        w.L.sh_gu = w.dev(f);
    }
    w.L.sh_down = w.dev(ck.read(P + "shared_expert.down_proj.weight"));
    std::vector<uint8_t> guc(256 * kMoeGuCodeBytes), gus(256 * kMoeGuScaleBytes), dnc(256 * kMoeDnCodeBytes),
        dns(256 * kMoeDnScaleBytes);
    std::vector<float> s2g(256), s2d(256), isg(256), isd(256);
    std::atomic<int> bad{0};
    kt::parallel_for(256, [&](int e) {
        const std::string X = P + "experts." + std::to_string(e) + ".";
        const std::vector<uint8_t> gc = ck.read(X + "gate_proj.weight"), gs = ck.read(X + "gate_proj.weight_scale"),
                                   uc = ck.read(X + "up_proj.weight"), us = ck.read(X + "up_proj.weight_scale"),
                                   dc = ck.read(X + "down_proj.weight"), ds = ck.read(X + "down_proj.weight_scale");
        std::vector<uint8_t> fc(gc.size() * 2), fs(gs.size() * 2);
        moe_interleave_gate_up(gc.data(), uc.data(), 1024, fc.data());
        moe_interleave_gate_up(gs.data(), us.data(), 128, fs.data());
        prod_nvfp4_layout(fc.data(), fs.data(), 1024, 2048, &guc[e * kMoeGuCodeBytes], &gus[e * kMoeGuScaleBytes]);
        prod_nvfp4_layout(dc.data(), ds.data(), 2048, 512, &dnc[e * kMoeDnCodeBytes], &dns[e * kMoeDnScaleBytes]);
        s2g[e] = ck.scalar_f32(X + "gate_proj.weight_scale_2");
        s2d[e] = ck.scalar_f32(X + "down_proj.weight_scale_2");
        if (ck.scalar_f32(X + "up_proj.weight_scale_2") != s2g[e]) ++bad;
        isg[e] = ck.scalar_f32(X + "gate_proj.input_scale");
        isd[e] = ck.scalar_f32(X + "down_proj.input_scale");
        if (ck.scalar_f32(X + "up_proj.input_scale") != isg[e]) ++bad;
    });
    w.L.sx = isg[0], w.L.sh = isd[0];   // k4x2 units (S04 3.4: one value per layer)
    for (int e = 1; e < 256; ++e)
        if (isg[e] != isg[0] || isd[e] != isd[0]) ++bad;
    if (bad) {
        std::printf("FAIL layer %d: %d experts with gate scale_2 != up scale_2 or input scales not one per layer\n", layer,
                    bad.load());
        g_fail = 1;
    }
    w.L.gu_codes = w.dev(guc), w.L.gu_scales = w.dev(gus), w.L.dn_codes = w.dev(dnc), w.L.dn_scales = w.dev(dns);
    float* a = kt::dev_upload(s2g);
    float* b = kt::dev_upload(s2d);
    w.allocs.push_back(a), w.allocs.push_back(b);
    w.L.gu_scale2 = a, w.L.dn_scale2 = b;
    return w;
}

struct RefRow {
    int top9[9];
    double p9[9], w[8], l[256], z, out[2048];
};
struct Fixture {
    int layer = 0, R = 0;
    std::vector<float> x;   // [R][2048]
    std::vector<RefRow> ref;
};
Fixture read_fixture(int layer) {
    Fixture f;
    const std::string path = std::string(FP4_REPO_DIR) + "/tests/kern/moe/data/moe_L" + std::to_string(layer) + ".bin";
    FILE* fp = std::fopen(path.c_str(), "rb");
    char magic[4];
    int hdr[2];
    if (!fp || std::fread(magic, 1, 4, fp) != 4 || std::memcmp(magic, "MOE1", 4) || std::fread(hdr, 4, 2, fp) != 2) {
        std::printf("FAIL cannot read %s (run gen_moe.py)\n", path.c_str());
        std::exit(1);
    }
    f.layer = hdr[0], f.R = hdr[1];
    f.x.resize(static_cast<size_t>(f.R) * 2048);
    f.ref.resize(f.R);
    bool ok = std::fread(f.x.data(), 4, f.x.size(), fp) == f.x.size();
    for (RefRow& r : f.ref)
        ok = ok && std::fread(r.top9, 4, 9, fp) == 9 && std::fread(r.p9, 8, 9, fp) == 9 && std::fread(r.w, 8, 8, fp) == 8 &&
             std::fread(r.l, 8, 256, fp) == 256 && std::fread(&r.z, 8, 1, fp) == 1 && std::fread(r.out, 8, 2048, fp) == 2048;
    std::fclose(fp);
    if (!ok) {
        std::printf("FAIL short fixture %s\n", path.c_str());
        std::exit(1);
    }
    return f;
}

struct Result {
    std::vector<float> out, w, logits;
    std::vector<int> idx;
};

struct Run {
    void* scratch_mem = nullptr;
    MoeScratch s{};
    float* x = nullptr;
    float* out = nullptr;
    int* nl = nullptr;
    Run() {
        CK(cudaMalloc(&scratch_mem, moe_scratch_bytes()));
        s = moe_scratch(scratch_mem);
        CK(cudaMalloc(&x, 32 * 2048 * 4));
        CK(cudaMalloc(&out, 32 * 2048 * 4));
        CK(cudaMalloc(&nl, 4));
    }
    ~Run() {
        for (void* p : {scratch_mem, static_cast<void*>(x), static_cast<void*>(out), static_cast<void*>(nl)}) cudaFree(p);
    }
    // rows: indices into the fixture's x; n_live < 0: none
    Result go(const MoeLayer& L, const std::vector<float>& X, const std::vector<int>& rows, int ncap, int n_live = -1) {
        std::vector<float> hx(rows.size() * 2048);
        for (size_t i = 0; i < rows.size(); ++i) std::memcpy(&hx[i * 2048], &X[static_cast<size_t>(rows[i]) * 2048], 2048 * 4);
        CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(out, 0xFF, 32 * 2048 * 4));
        if (n_live >= 0) CK(cudaMemcpy(nl, &n_live, 4, cudaMemcpyHostToDevice));
        CK(moe(L, x, 2048, out, 2048, ncap, n_live >= 0 ? nl : nullptr, s, nullptr, false));
        CK(cudaDeviceSynchronize());
        Result r;
        r.out = kt::dev_download(out, 32 * 2048);
        r.w = kt::dev_download(s.w, 32 * 8);
        r.idx = kt::dev_download(s.idx, 32 * 8);
        r.logits = kt::dev_download(s.logits, 32 * kMoeLogitsLd);
        return r;
    }
};

bool same(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * 4) == 0; }

void check_layer(const kt::Ckpt& ck, int layer, bool identity) {
    const Fixture fx = read_fixture(layer);
    Weights W = load_layer(ck, layer);
    Run run;
    std::vector<int> all(fx.R);
    for (int i = 0; i < fx.R; ++i) all[i] = i;
    // A. 32 rows against the numpy reference
    const Result r = run.go(W.L, fx.x, all, 32);
    int route_bad = 0, ties = 0, out_bad = 0;
    double mx_w = 0, mx_l = 0, mx_out = 0;
    for (int i = 0; i < fx.R; ++i) {
        const RefRow& f = fx.ref[i];
        bool same_route = true;
        for (int k = 0; k < 8; ++k) {
            const int g = r.idx[i * 8 + k];
            if (g == f.top9[k]) continue;
            same_route = false;
            int j = -1;
            for (int q = 0; q < 9; ++q)
                if (f.top9[q] == g) j = q;
            if (j < 0 || std::fabs(f.p9[j] - f.p9[k]) > 1e-6 * f.p9[k]) ++route_bad;
        }
        if (!same_route) {
            ++ties;
            continue;
        }
        for (int k = 0; k < 8; ++k) mx_w = std::max(mx_w, std::fabs(r.w[i * 8 + k] - f.w[k]));
        for (int e = 0; e < 256; ++e) mx_l = std::max(mx_l, std::fabs(r.logits[i * kMoeLogitsLd + e] - f.l[e]));
        mx_l = std::max(mx_l, std::fabs(r.logits[i * kMoeLogitsLd + 256] - f.z));
        double rms = 0, mx = 0;
        for (int c = 0; c < 2048; ++c) rms += f.out[c] * f.out[c], mx = std::max(mx, std::fabs(r.out[i * 2048 + c] - f.out[c]));
        rms = std::sqrt(rms / 2048);
        mx_out = std::max(mx_out, mx / rms);
        if (!(mx <= 2e-4 * rms)) ++out_bad;
    }
    const bool okA = route_bad == 0 && out_bad == 0 && mx_w <= 1e-5 && mx_l <= 1e-4;
    std::printf("CHECK layer %d, 32 rows vs numpy (gen_moe.py): routing %s (%d near-tie rows), max |w - ref| %.2g, max |logit - "
                "ref| %.2g, out max err %.2g of rms (bound 2e-4): %s\n",
                layer, route_bad ? "FAIL" : "ok", ties, mx_w, mx_l, mx_out, okA ? "ok" : "FAIL");
    if (!okA) g_fail = 1;
    // spec 04 4.7 row (row 0 is the check row): the experts of the table
    if (!identity) {
        W.release();
        return;
    }
    // B. rows identical: each row alone, then in every n and order
    std::vector<Result> one(fx.R);
    for (int i = 0; i < fx.R; ++i) one[i] = run.go(W.L, fx.x, {i}, 1);
    int nonid = 0, cases = 0;
    auto cmp = [&](const Result& got, const std::vector<int>& rows, int n, const char* what) {
        for (int i = 0; i < n; ++i) {
            const Result& o = one[rows[i]];
            ++cases;
            if (!same(&got.out[i * 2048], o.out.data(), 2048) || !same(&got.w[i * 8], o.w.data(), 8) ||
                std::memcmp(&got.idx[i * 8], o.idx.data(), 32) || !same(&got.logits[i * kMoeLogitsLd], o.logits.data(), 257)) {
                if (nonid < 4) std::printf("  layer %d: %s row %d (fixture row %d) differs from the row alone\n", layer, what, i, rows[i]);
                ++nonid;
            }
        }
    };
    for (int N : kNs) {
        std::vector<int> rows(all.begin(), all.begin() + N);
        cmp(run.go(W.L, fx.x, rows, N), rows, N, "n-row call");
    }
    {
        std::vector<int> perm = all;
        kt::Rng rg{static_cast<uint64_t>(layer) + 3};
        for (int i = 31; i > 0; --i) std::swap(perm[i], perm[rg.below(i + 1)]);
        cmp(run.go(W.L, fx.x, perm, 32), perm, 32, "permuted");
        cmp(run.go(W.L, fx.x, perm, 32, 7), perm, 7, "n_live 7 of 32");
        // the same row many times: one expert group of 16 identical columns
        std::vector<int> same16(16, 5);
        cmp(run.go(W.L, fx.x, same16, 16), same16, 16, "one row 16 times");
    }
    // C. PDL graph (two calls sharing the scratch) equals the plain calls
    {
        std::vector<int> a(all.begin(), all.begin() + 11), b(all.begin() + 11, all.end());
        const Result ra = run.go(W.L, fx.x, a, 11), rb = run.go(W.L, fx.x, b, 21);
        float *x2, *o2;
        CK(cudaMalloc(&x2, 32 * 2048 * 4));
        CK(cudaMalloc(&o2, 32 * 2048 * 4));
        std::vector<float> ha(fx.x.begin(), fx.x.begin() + 11 * 2048), hb(fx.x.begin() + 11 * 2048, fx.x.end());
        CK(cudaMemcpy(run.x, ha.data(), ha.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(x2, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice));
        auto diffs = [](const std::vector<float>& g, const std::vector<float>& r) {
            int d = 0;
            for (size_t i = 0; i < g.size(); ++i) d += std::memcmp(&g[i], &r[i], 4) != 0;
            return d;
        };
        bool ok = true;
        for (int v = 0; v < 3; ++v) {   // 0: graph with PDL, 1: graph without, 2: stream with PDL
            CK(cudaMemset(run.out, 0xFF, 11 * 2048 * 4));
            CK(cudaMemset(o2, 0xFF, 21 * 2048 * 4));
            auto rec = [&](cudaStream_t s) {
                CK(moe(W.L, run.x, 2048, run.out, 2048, 11, nullptr, run.s, s, v != 1));
                CK(moe(W.L, x2, 2048, o2, 2048, 21, nullptr, run.s, s, v != 1));
            };
            if (v < 2) kt::run_graph_once(rec);
            else {
                rec(nullptr);
                CK(cudaDeviceSynchronize());
            }
            const std::vector<float> ga = kt::dev_download(run.out, 11 * 2048), gb = kt::dev_download(o2, 21 * 2048);
            const int da = diffs(ga, std::vector<float>(ra.out.begin(), ra.out.begin() + ga.size())),
                      db = diffs(gb, std::vector<float>(rb.out.begin(), rb.out.begin() + gb.size()));
            if (da || db) {
                ok = false;
                std::printf("  layer %d: %s: %d of %zu values of call 1 and %d of %zu of call 2 differ\n", layer,
                            v == 0 ? "graph with PDL" : v == 1 ? "graph without PDL" : "stream with PDL", da, ga.size(), db, gb.size());
            }
        }
        if (!ok) ++nonid;
        std::printf("CHECK layer %d: two calls sharing the scratch (graph with and without PDL, stream) equal plain launches: %s\n",
                    layer, ok ? "ok" : "FAIL");
        CK(cudaFree(x2));
        CK(cudaFree(o2));
    }
    std::printf("CHECK layer %d: rows identical to the row alone (n in 1..32, permuted, n_live, a row 16 times; out, w, idx, "
                "logits; %d rows): %s\n",
                layer, cases, nonid ? "FAIL" : "ok");
    if (nonid) g_fail = 1;
    W.release();
}

// ---- prompt chunks: moe_prompt over N rows equals moe() in 32-row calls (itself equal to each row alone), bit for
// bit: out, idx, w, router logits. Rows: the fixture's 32 real rows, copies of them, perturbed copies and random
// rows. Also n_live inside a PDL graph. Then time per layer at N rows.
void check_prompt(const kt::Ckpt& ck, int layer, int N, bool timing, int yf = kMoeYf32) {
    Weights W = load_layer(ck, layer);
    W.L.yfmt = yf;   // moe() and moe_prompt() alike (stage 2 moe_y: y as f16)
    const char* yt = yf == kMoeYf16 ? ", y f16" : "";
    const Fixture f = read_fixture(layer);
    std::vector<float> hx(static_cast<size_t>(N) * 2048);
    kt::Rng r{777 + static_cast<uint64_t>(layer)};
    for (int i = 0; i < N; ++i) {
        float* row = &hx[static_cast<size_t>(i) * 2048];
        const int kind = i < 32 ? 0 : r.below(4);
        const float* src = &f.x[static_cast<size_t>(r.below(f.R)) * 2048];
        for (int k = 0; k < 2048; ++k) {
            if (i < 32) row[k] = f.x[static_cast<size_t>(i) * 2048 + k];
            else if (kind == 0) row[k] = src[k];
            else if (kind == 1) row[k] = src[k] * static_cast<float>(1.0 + 1e-3 * r.gauss());
            else row[k] = static_cast<float>(r.gauss() * 1.16);
        }
    }
    float* x = kt::dev_upload(hx);
    float *out, *ref;
    const size_t no = static_cast<size_t>(N) * 2048;
    CK(cudaMalloc(&out, no * 4));
    CK(cudaMalloc(&ref, no * 4));
    void *dm, *pm;
    CK(cudaMalloc(&dm, moe_scratch_bytes()));
    CK(cudaMalloc(&pm, moe_prompt_scratch_bytes(N)));
    const MoeScratch ds = moe_scratch(dm);
    const MoePromptScratch ps = moe_prompt_scratch(pm, N);
    // x rounded by the canonical rounding (prod_round_rows), for the x16 form of moe_prompt
    uint16_t *xb16, *xh16;
    CK(cudaMalloc(&xb16, static_cast<size_t>(N) * 2048 * 2));
    CK(cudaMalloc(&xh16, static_cast<size_t>(N) * 2048 * 2));
    CK(prod_round_rows(WFmt::bf16, x, 2048, xb16, 2048, 2048, N, nullptr, nullptr, false));
    CK(prod_round_rows(WFmt::nvfp4, x, 2048, xh16, 2048, 2048, N, nullptr, nullptr, false));
    std::vector<int> ridx(static_cast<size_t>(N) * 8);
    std::vector<float> rw(static_cast<size_t>(N) * 8), rl(static_cast<size_t>(N) * kMoeLogitsLd);
    for (int i = 0; i < N; i += 32) {
        const int n = std::min(32, N - i);
        CK(moe(W.L, x + static_cast<size_t>(i) * 2048, 2048, ref + static_cast<size_t>(i) * 2048, 2048, n, nullptr, ds, nullptr, false));
        CK(cudaMemcpy(&ridx[static_cast<size_t>(i) * 8], ds.idx, n * 8 * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&rw[static_cast<size_t>(i) * 8], ds.w, n * 8 * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&rl[static_cast<size_t>(i) * kMoeLogitsLd], ds.logits, static_cast<size_t>(n) * kMoeLogitsLd * 4,
                      cudaMemcpyDeviceToHost));
    }
    const std::vector<float> want = kt::dev_download(ref, no);
    int bad = 0;
    auto compare = [&](const char* what, int n) {
        const std::vector<float> got = kt::dev_download(out, no);
        const std::vector<int> gi = kt::dev_download(ps.idx, static_cast<size_t>(n) * 8);
        const std::vector<float> gw = kt::dev_download(ps.w, static_cast<size_t>(n) * 8);
        const std::vector<float> gl = kt::dev_download(ps.logits, static_cast<size_t>(n) * kMoeLogitsLd);
        size_t d = 0, dr = 0;
        for (size_t i = 0; i < static_cast<size_t>(n) * 2048; ++i) d += std::memcmp(&got[i], &want[i], 4) != 0;
        for (size_t i = 0; i < static_cast<size_t>(n) * 8; ++i) dr += gi[i] != ridx[i] || std::memcmp(&gw[i], &rw[i], 4) != 0;
        for (int i = 0; i < n; ++i) dr += std::memcmp(&gl[static_cast<size_t>(i) * kMoeLogitsLd], &rl[static_cast<size_t>(i) * kMoeLogitsLd], 257 * 4) != 0;
        bool untouched = true;
        for (size_t i = static_cast<size_t>(n) * 2048; i < no && untouched; ++i) {
            uint32_t u;
            std::memcpy(&u, &got[i], 4);
            untouched = u == 0xFFFFFFFFu;
        }
        if (d || dr || !untouched) {
            std::printf("  layer %d %s n = %d: %zu outputs, %zu routing values differ%s\n", layer, what, n, d, dr,
                        untouched ? "" : ", rows beyond n written");
            ++bad;
        }
    };
    for (int n : {33, 300, N}) {
        CK(cudaMemset(out, 0xFF, no * 4));
        CK(moe_prompt(W.L, x, 2048, out, 2048, n, nullptr, ps, nullptr, false));
        CK(cudaDeviceSynchronize());
        compare("plain", n);
        CK(cudaMemset(out, 0xFF, no * 4));
        CK(moe_prompt(W.L, xb16, xh16, 2048, out, 2048, n, nullptr, ps, nullptr, false));
        CK(cudaDeviceSynchronize());
        compare("x16 rows", n);
    }
    {
        int* nl;
        const int live = N - 77;
        CK(cudaMalloc(&nl, 4));
        CK(cudaMemcpy(nl, &live, 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(out, 0xFF, no * 4));
        kt::run_graph_once([&](cudaStream_t s) {
            CK(moe_prompt(W.L, x, 2048, out, 2048, N, nl, ps, s, true));
            CK(moe_prompt(W.L, x, 2048, out, 2048, N, nl, ps, s, true));   // shared scratch, twice
        });
        compare("PDL graph, n_live", live);
        CK(cudaMemset(out, 0xFF, no * 4));
        kt::run_graph_once([&](cudaStream_t s) {   // the x16 form after itself: the counters it leaves are zero
            CK(moe_prompt(W.L, xb16, xh16, 2048, out, 2048, N, nl, ps, s, true));
            CK(moe_prompt(W.L, xb16, xh16, 2048, out, 2048, N, nl, ps, s, true));
        });
        compare("PDL graph, n_live, x16 rows", live);
        CK(cudaFree(nl));
    }
    int used = 0;
    {
        std::vector<int> cnt = kt::dev_download(ps.cnt, 256);
        int left = 0;
        for (int c : cnt) left += c != 0;
        if (left) std::printf("  layer %d: %d expert counters not zero after the call\n", layer, left), ++bad;
        std::vector<char> seen(256, 0);
        for (int e : ridx) seen[static_cast<size_t>(e & 255)] = 1;
        for (char c : seen) used += c;
    }
    std::printf("CHECK layer %d prompt path%s: moe_prompt (f32 rows and x16 rows) for n = 33, 300, %d and n_live in a "
                "PDL graph equals moe() per row (out, idx, w, logits; %d experts used): %s\n",
                layer, yt, N, used, bad ? "FAIL" : "ok");
    std::fflush(stdout);
    if (bad) g_fail = 1;
    if (timing) {
        for (int n : {256, 1024, N}) {
            if (n > N) continue;
            const kt::Timing t = kt::time_graph([&](cudaStream_t s) {
                for (int k = 0; k < 4; ++k) CK(moe_prompt(W.L, x, 2048, out, 2048, n, nullptr, ps, s, true));
            }, 5);
            const kt::Timing t16 = kt::time_graph([&](cudaStream_t s) {
                for (int k = 0; k < 4; ++k) CK(moe_prompt(W.L, xb16, xh16, 2048, out, 2048, n, nullptr, ps, s, true));
            }, 5);
            std::printf("SPEED moe_prompt layer %d N=%-5d x16 rows%s: %8.1f us/layer (median %8.1f)\n", layer, n, yt,
                        1000.0 * t16.best_ms / 4, 1000.0 * t16.median_ms / 4);
            const double us = 1000.0 * t.best_ms / 4;
            const double fl = 2.0 * n * (257.0 * 2048 + 1024.0 * 2048 + 2048.0 * 512 + 8 * (1024.0 * 2048 + 2048.0 * 512));
            std::printf("SPEED moe_prompt layer %d N=%-5d: %8.1f us/layer (median %8.1f), %6.2f us/row, %5.1f TFLOPS, "
                        "40 layers %6.1f ms = %5.2f us per token\n",
                        layer, n, us, 1000.0 * t.median_ms / 4, us / n, fl / us / 1e6, 40 * us / 1000, 40 * us / n);
            std::fflush(stdout);
        }
    }
    for (void* p : {static_cast<void*>(x), static_cast<void*>(out), static_cast<void*>(ref), dm, pm, static_cast<void*>(xb16),
                    static_cast<void*>(xh16)})
        CK(cudaFree(p));
    W.release();
}

// ---- stage 2 moe_a8 (W4A8 routed experts, moe_a8.cuh) -------------------------------------------------------
// Host emulation of the A8 arithmetic (moe_a8.cuh header): E4M3 round to nearest even with saturation, the MX block
// exponent, the weight transcode.
double e4m3_rn(double v) {
    static std::vector<double> pos = [] {
        std::vector<double> p;
        for (int b = 0; b < 0x7F; ++b) p.push_back(kt::e4m3(b));
        return p;
    }();
    const double a = std::fabs(v);
    double r;
    if (a >= 448.0) r = 448.0;
    else {
        const size_t hi = std::upper_bound(pos.begin(), pos.end(), a) - pos.begin();   // pos[hi - 1] <= a < pos[hi]
        const double lo_v = pos[hi - 1], hi_v = pos[hi];
        if (a - lo_v < hi_v - a) r = lo_v;
        else if (a - lo_v > hi_v - a) r = hi_v;
        else r = ((hi - 1) & 1) == 0 ? lo_v : hi_v;
    }
    return v < 0 ? -r : r;
}
int mx_k_host(float amax) {
    int e;
    const float m = std::frexp(amax * (1.0f / 448.0f), &e);
    const int k = m == 0.5f ? e - 1 : e;
    return std::max(-127, std::min(127, k));
}
// v quantised in blocks of 32 to MXFP8 and back.
void mx_round(std::vector<double>& v) {
    for (size_t b = 0; b < v.size(); b += 32) {
        float a = 0;
        for (size_t i = b; i < b + 32; ++i) a = std::max(a, std::fabs(static_cast<float>(v[i])));
        if (!(a > 0)) {
            for (size_t i = b; i < b + 32; ++i) v[i] = 0;
            continue;
        }
        const double s = std::ldexp(1.0, mx_k_host(a));
        for (size_t i = b; i < b + 32; ++i) v[i] = e4m3_rn(static_cast<float>(v[i]) / s) * s;
    }
}
// An NVFP4 matrix [M][K] (codes [M][K/2], scales [M][K/16] as in the checkpoint) transcoded to the A8 weights.
std::vector<float> transcode(const std::vector<uint8_t>& c, const std::vector<uint8_t>& s, int M, int K) {
    std::vector<float> w(static_cast<size_t>(M) * K);
    for (int r = 0; r < M; ++r)
        for (int b = 0; b < K / 32; ++b) {
            const double sa = kt::e4m3(s[static_cast<size_t>(r) * (K / 16) + 2 * b]), sb = kt::e4m3(s[static_cast<size_t>(r) * (K / 16) + 2 * b + 1]);
            int ex;
            std::frexp(std::max(sa, sb), &ex);
            const double p2 = std::ldexp(1.0, ex - 1);   // 2^floor(log2 max)
            const double ra = e4m3_rn(sa / p2), rb = e4m3_rn(sb / p2);
            for (int k = 32 * b; k < 32 * b + 32; ++k) {
                const int nib = (c[static_cast<size_t>(r) * (K / 2) + k / 2] >> (4 * (k & 1))) & 15;
                w[static_cast<size_t>(r) * K + k] = static_cast<float>(e4m3_rn(kt::e2m1(nib) * (k - 32 * b < 16 ? ra : rb)) * p2);
            }
        }
    return w;
}
// H4 (tests/gate "h forms", act_fake kAfI8G / wfake_i8): the smallest power of two >= v (v > 0) as frexp gives it,
// and blocks of 32 values as int8 with the power of two >= amax / 127 (f32 division, RN), codes RN clamped.
float pow2_at_least_host(float v) {
    int ex;
    const float f = std::frexp(v, &ex);
    return std::ldexp(1.f, f == 0.5f ? ex - 1 : ex);
}
void i8_round(double* v, int n) {
    for (int b = 0; b < n; b += 32) {
        float m = 0;
        for (int i = b; i < b + 32; ++i) m = std::max(m, std::fabs(static_cast<float>(v[i])));
        const float p = m > 0 ? pow2_at_least_host(m / 127.f) : 0.f;
        for (int i = b; i < b + 32; ++i)
            v[i] = p > 0 ? std::min(127.f, std::max(-127.f, std::nearbyint(static_cast<float>(v[i]) / p))) * static_cast<double>(p) : 0.0;
    }
}
// The same matrix as NVFP4 decodes it (E2's down runs on the A16 kernels).
std::vector<float> dequant(const std::vector<uint8_t>& c, const std::vector<uint8_t>& s, int M, int K) {
    std::vector<float> w(static_cast<size_t>(M) * K);
    for (int r = 0; r < M; ++r)
        for (int k = 0; k < K; ++k) {
            const int nib = (c[static_cast<size_t>(r) * (K / 2) + k / 2] >> (4 * (k & 1))) & 15;
            w[static_cast<size_t>(r) * K + k] = static_cast<float>(kt::e2m1(nib) * kt::e4m3(s[static_cast<size_t>(r) * (K / 16) + k / 16]));
        }
    return w;
}

// moe_prompt with L.a8 against the host emulation of y for the pairs of the first 16 rows, and against A16 (the
// block's output difference, for information); then the routed stage alone and the block, A16 vs A8, at N rows.
// form (MoeLayer::a8form): H4 (h and down int8), E1 (down W4A8, h MXFP8), E2 (h f16, down A16).
// store: the timing compares H4 with the stored-weight simulations (MoeLayer::a8sim) instead of the shapes.
void prompt_a8(const kt::Ckpt& ck, int layer, int N, bool timing, int v = 1, int form = kMoeA8H4, bool store = false) {
    Weights W = load_layer(ck, layer);
    W.L.yfmt = kMoeYf16;   // as served (moe_y)
    const Fixture f = read_fixture(layer);
    std::vector<float> hx(static_cast<size_t>(N) * 2048);
    kt::Rng r{777 + static_cast<uint64_t>(layer)};
    for (int i = 0; i < N; ++i) {
        float* row = &hx[static_cast<size_t>(i) * 2048];
        const int kind = i < 32 ? 0 : r.below(4);
        const float* src = &f.x[static_cast<size_t>(r.below(f.R)) * 2048];
        for (int k = 0; k < 2048; ++k) {
            if (i < 32) row[k] = f.x[static_cast<size_t>(i) * 2048 + k];
            else if (kind == 0) row[k] = src[k];
            else if (kind == 1) row[k] = src[k] * static_cast<float>(1.0 + 1e-3 * r.gauss());
            else row[k] = static_cast<float>(r.gauss() * 1.16);
        }
    }
    float* x = kt::dev_upload(hx);
    float *out16, *out8;
    const size_t no = static_cast<size_t>(N) * 2048;
    CK(cudaMalloc(&out16, no * 4));
    CK(cudaMalloc(&out8, no * 4));
    void* pm;
    CK(cudaMalloc(&pm, moe_prompt_scratch_bytes(N, kMoeYf16)));
    const MoePromptScratch ps = moe_prompt_scratch(pm, N, kMoeYf16);
    MoeLayer L8 = W.L;
    L8.a8 = v, L8.a8form = form;
    const char* fname = form == kMoeA8E1 ? "E1" : form == kMoeA8E2 ? "E2" : "H4";
    CK(moe_prompt(W.L, x, 2048, out16, 2048, N, nullptr, ps, nullptr, false));
    CK(moe_prompt(L8, x, 2048, out8, 2048, N, nullptr, ps, nullptr, false));
    CK(cudaDeviceSynchronize());
    const std::vector<float> o16 = kt::dev_download(out16, no), o8 = kt::dev_download(out8, no);
    const std::vector<int> idx = kt::dev_download(ps.idx, static_cast<size_t>(N) * 8);
    const std::vector<uint16_t> yg = kt::dev_download(reinterpret_cast<const uint16_t*>(ps.y), static_cast<size_t>(N) * 8 * 2048);
    {
        double d2 = 0, r2 = 0;
        int bad = 0;
        for (size_t i = 0; i < no; ++i) {
            d2 += (static_cast<double>(o8[i]) - o16[i]) * (static_cast<double>(o8[i]) - o16[i]), r2 += static_cast<double>(o16[i]) * o16[i];
            bad += !std::isfinite(o8[i]);
        }
        std::printf("INFO layer %d N=%d: A8 %s block output vs A16: rel. rms %.4g, %d non-finite values\n", layer, N, fname, std::sqrt(d2 / r2), bad);
        if (bad) g_fail = 1;
    }
    {   // moe() with a8 (calls of 1..32 rows) gives every row the bits of moe_prompt with a8 (A1)
        void* dm;
        CK(cudaMalloc(&dm, moe_scratch_bytes()));
        const MoeScratch ds = moe_scratch(dm);
        const int M = std::min(N, 1024);
        float* dref;
        CK(cudaMalloc(&dref, static_cast<size_t>(M) * 2048 * 4));
        const int sizes[] = {32, 5, 17, 1, 32, 9, 24};
        int calls = 0;
        for (int i = 0, k = 0; i < M; ++k) {
            const int n = std::min(sizes[k % 7], M - i);
            CK(moe(L8, x + static_cast<size_t>(i) * 2048, 2048, dref + static_cast<size_t>(i) * 2048, 2048, n, nullptr, ds, nullptr, false));
            i += n, ++calls;
        }
        CK(cudaDeviceSynchronize());
        const std::vector<float> dr = kt::dev_download(dref, static_cast<size_t>(M) * 2048);
        size_t d = 0;
        for (size_t i = 0; i < dr.size(); ++i) d += std::memcmp(&dr[i], &o8[i], 4) != 0;
        std::printf("CHECK layer %d moe_a8 %s shape %d: moe() in %d calls of 1..32 rows equals moe_prompt per row (%d rows): %zu "
                    "differing values: %s\n", layer, fname, v, calls, M, d, d ? "FAIL" : "ok");
        if (d) g_fail = 1;
        CK(cudaFree(dm));
        CK(cudaFree(dref));
    }
    // Host emulation for the pairs of rows 0..15, grouped by expert.
    const std::string P = "model.language_model.layers." + std::to_string(layer) + ".mlp.experts.";
    constexpr int kRows = 16;
    std::vector<std::vector<int>> by(256);
    for (int p = 0; p < kRows * 8; ++p) by[idx[p]].push_back(p);
    std::vector<int> used;
    for (int e = 0; e < 256; ++e)
        if (!by[e].empty()) used.push_back(e);
    std::vector<double> err2(kRows * 8, 0), ref2(kRows * 8, 0), emax(kRows * 8, 0);
    kt::parallel_for(static_cast<int>(used.size()), [&](int ui) {
        const int e = used[ui];
        const std::string X = P + std::to_string(e) + ".";
        const std::vector<float> wg = transcode(ck.read(X + "gate_proj.weight"), ck.read(X + "gate_proj.weight_scale"), 512, 2048);
        const std::vector<float> wu = transcode(ck.read(X + "up_proj.weight"), ck.read(X + "up_proj.weight_scale"), 512, 2048);
        std::vector<float> wd = (form == kMoeA8E1 ? transcode : dequant)(ck.read(X + "down_proj.weight"), ck.read(X + "down_proj.weight_scale"), 2048, 512);
        if (form == kMoeA8H4) {   // wfake_i8: per row and 32 values of the exact NVFP4 weights
            std::vector<double> row(512);
            for (int o = 0; o < 2048; ++o) {
                for (int j = 0; j < 512; ++j) row[j] = wd[static_cast<size_t>(o) * 512 + j];
                i8_round(row.data(), 512);
                for (int j = 0; j < 512; ++j) wd[static_cast<size_t>(o) * 512 + j] = static_cast<float>(row[j]);
            }
        }
        const double c = ck.scalar_f32(X + "gate_proj.weight_scale_2"), cd = ck.scalar_f32(X + "down_proj.weight_scale_2");
        for (int p : by[e]) {
            std::vector<double> xv(2048), h(512);
            for (int k = 0; k < 2048; ++k) xv[k] = kt::f16_round(hx[static_cast<size_t>(p / 8) * 2048 + k]);
            mx_round(xv);
            for (int u = 0; u < 512; ++u) {
                double gs = 0, us = 0;
                for (int k = 0; k < 2048; ++k) gs += wg[static_cast<size_t>(u) * 2048 + k] * xv[k], us += wu[static_cast<size_t>(u) * 2048 + k] * xv[k];
                const double gv = c * gs;
                h[u] = static_cast<float>(gv / (1.0 + std::exp(-gv)) * (c * us));
            }
            if (form == kMoeA8E1) mx_round(h);
            else
                for (double& hv : h) hv = kt::f16_round(static_cast<float>(hv));
            if (form == kMoeA8H4) i8_round(h.data(), 512);
            for (int o = 0; o < 2048; ++o) {
                double s = 0;
                for (int j = 0; j < 512; ++j) s += wd[static_cast<size_t>(o) * 512 + j] * h[j];
                const double want = cd * s, got = kt::f16_to_f(yg[static_cast<size_t>(p) * 2048 + o]);
                err2[p] += (got - want) * (got - want), ref2[p] += want * want;
                emax[p] = std::max(emax[p], std::fabs(got - want));
            }
        }
    });
    double worst = 0, sum_e = 0, sum_r = 0, worst_max = 0;
    for (int p = 0; p < kRows * 8; ++p) {
        worst = std::max(worst, std::sqrt(err2[p] / ref2[p]));
        worst_max = std::max(worst_max, emax[p] / std::sqrt(ref2[p] / 2048));
        sum_e += err2[p], sum_r += ref2[p];
    }
    const bool ok = std::sqrt(sum_e / sum_r) < 3e-3 && worst < 1e-2;
    std::printf("CHECK layer %d moe_a8 %s y of %d pairs (%zu experts) vs host emulation: rel. rms %.3g (worst pair %.3g, max "
                "error %.3g of the pair's rms): %s\n",
                layer, fname, kRows * 8, used.size(), std::sqrt(sum_e / sum_r), worst, worst_max, ok ? "ok" : "FAIL");
    if (!ok) g_fail = 1;
    std::fflush(stdout);
    if (timing) {   // A16, H4 in the 3 shapes (a8 = 1: 8 warps x 1 m16, 2: 4 x 2, 3: 2 x 4), E2 and E1 4 x 2; 2 rounds
        constexpr int kV = 6;
        const int va0[kV] = {0, 1, 2, 3, 2, 2}, vf0[kV] = {0, kMoeA8H4, kMoeA8H4, kMoeA8H4, kMoeA8E2, kMoeA8E1};
        const int va1[kV] = {0, 2, 2, 2, 2, 2}, vf1[kV] = {0, kMoeA8H4, kMoeA8H4, kMoeA8H4, kMoeA8H4, kMoeA8E1};
        const int vs[kV] = {0, 0, 1, 2, 3, 0};
        const int* va = store ? va1 : va0;
        const int* vf = store ? vf1 : vf0;
        const char* vn0[kV] = {"A16      ", "A8 H4 8x1", "A8 H4 4x2", "A8 H4 2x4", "A8 E2 4x2", "A8 E1 4x2"};
        const char* vn1[kV] = {"A16                    ", "H4 4x2 (transcode)     ", "H4, down stored int8   ",
                               "H4, gate+up stored E4M3", "H4, both stored        ", "E1 4x2 (transcode)     "};
        const char* const* vn = store ? vn1 : vn0;
        for (int n : {4096, 8192}) {
            if (n > N) continue;
            std::vector<double> st[kV], bl[kV];
            for (int round = 0; round < 2; ++round)
                for (int a = 0; a < kV; ++a) {
                    MoeLayer La = W.L;
                    La.a8 = va[a], La.a8form = vf[a], La.a8sim = store ? vs[a] : 0;
                    CK(moe_prompt(La, x, 2048, out8, 2048, n, nullptr, ps, nullptr, false));
                    const kt::Timing ts = kt::time_graph([&](cudaStream_t s) {
                        for (int k = 0; k < 4; ++k) CK(moe_prompt_routed(La, n, ps, s));
                    }, 5);
                    const kt::Timing tb = kt::time_graph([&](cudaStream_t s) {
                        for (int k = 0; k < 4; ++k) CK(moe_prompt(La, x, 2048, out8, 2048, n, nullptr, ps, s, true));
                    }, 5);
                    st[a].push_back(1000.0 * ts.median_ms / 4), bl[a].push_back(1000.0 * tb.median_ms / 4);
                }
            for (int a = 0; a < kV; ++a) {
                const double s0 = std::min(st[a][0], st[a][1]), b0 = std::min(bl[a][0], bl[a][1]);
                const double s16 = std::min(st[0][0], st[0][1]), b16 = std::min(bl[0][0], bl[0][1]);
                std::printf("SPEED layer %d N=%-5d %s: routed stage %8.1f / %8.1f us (%.2fx), block %8.1f / %8.1f us (%.2fx)\n", layer, n,
                            vn[a], st[a][0], st[a][1], s16 / s0,
                            bl[a][0], bl[a][1], b16 / b0);
            }
            std::fflush(stdout);
        }
    }
    for (void* p : {static_cast<void*>(x), static_cast<void*>(out16), static_cast<void*>(out8), pm}) CK(cudaFree(p));
    W.release();
}

// ---- prompt_k4x2 (MoeLayer::a4, moe_a8.cuh "k4x2") ------------------------------------------------------------
double e2m1_rn_host(float a) {   // RN to E2M1 (ties to the even code), satfinite, sign kept
    const float x = std::fabs(a);
    const double r = x <= 0.25f ? 0 : x < 0.75f ? 0.5 : x <= 1.25f ? 1 : x < 1.75f ? 1.5 : x <= 2.5f ? 2 : x < 3.5f ? 3 : x <= 5.f ? 4 : 6;
    return a < 0 ? -r : r;
}
// v (f32 values) in blocks of 16 as two NVFP4 terms, the kernel's arithmetic: eff = c0 k0 + c1 k1 (the mma's operand
// values, without the unit s).
void k4_round(std::vector<double>& v, float s) {
    const float r6 = 1.0f / (6.0f * s);
    for (size_t b = 0; b < v.size(); b += 16) {
        float r[16];
        double eff[16] = {};
        for (int i = 0; i < 16; ++i) r[i] = static_cast<float>(v[b + i]);
        for (int term = 0; term < 2; ++term) {
            float m = 0;
            for (float x : r) m = std::max(m, std::fabs(x));
            const double kv = e4m3_rn(static_cast<double>(m * r6));
            const float q = static_cast<float>(kv) * s;
            const float inv = q > 0 ? 1.0f / q : 0.0f;
            for (int i = 0; i < 16; ++i) {
                const double cv = e2m1_rn_host(r[i] * inv);
                eff[i] += cv * kv;
                r[i] = std::fma(static_cast<float>(-cv), q, r[i]);
            }
        }
        for (int i = 0; i < 16; ++i) v[b + i] = eff[i];
    }
}

// moe_prompt with L.a4 against the host emulation of y for the pairs of the first 16 rows (layer's own input scales),
// the block against A16 and H4 (for information); timing: the routed stage and the block, H4 vs k4x2, A B B A.
void prompt_k4(const kt::Ckpt& ck, int layer, int N, bool check, bool timing) {
    Weights W = load_layer(ck, layer);
    W.L.yfmt = kMoeYf16;   // as served (moe_y)
    std::printf("INFO layer %d: input_scale gate/up %.6g, down %.6g\n", layer, W.L.sx, W.L.sh);
    const Fixture f = read_fixture(layer);
    std::vector<float> hx(static_cast<size_t>(N) * 2048);
    kt::Rng r{991 + static_cast<uint64_t>(layer)};
    for (int i = 0; i < N; ++i) {
        float* row = &hx[static_cast<size_t>(i) * 2048];
        const int kind = i < 32 ? 0 : r.below(4);
        const float* src = &f.x[static_cast<size_t>(r.below(f.R)) * 2048];
        for (int k = 0; k < 2048; ++k) {
            if (i < 32) row[k] = f.x[static_cast<size_t>(i) * 2048 + k];
            else if (kind == 0) row[k] = src[k];
            else if (kind == 1) row[k] = src[k] * static_cast<float>(1.0 + 1e-3 * r.gauss());
            else row[k] = static_cast<float>(r.gauss() * 1.16);
        }
    }
    float* x = kt::dev_upload(hx);
    float *outa, *outb;
    const size_t no = static_cast<size_t>(N) * 2048;
    CK(cudaMalloc(&outa, no * 4));
    CK(cudaMalloc(&outb, no * 4));
    void* pm;
    CK(cudaMalloc(&pm, moe_prompt_scratch_bytes(N, kMoeYf16)));
    const MoePromptScratch ps = moe_prompt_scratch(pm, N, kMoeYf16);
    MoeLayer L8 = W.L, L4 = W.L;
    L8.a8 = 2, L8.a8form = kMoeA8H4;
    L4.a4 = 1;
    if (check) {
        CK(moe_prompt(W.L, x, 2048, outa, 2048, N, nullptr, ps, nullptr, false));
        const std::vector<float> o16 = kt::dev_download(outa, no);
        CK(moe_prompt(L8, x, 2048, outa, 2048, N, nullptr, ps, nullptr, false));
        const std::vector<float> o8 = kt::dev_download(outa, no);
        CK(moe_prompt(L4, x, 2048, outb, 2048, N, nullptr, ps, nullptr, false));
        CK(cudaDeviceSynchronize());
        const std::vector<float> o4 = kt::dev_download(outb, no);
        const std::vector<int> idx = kt::dev_download(ps.idx, static_cast<size_t>(N) * 8);
        const std::vector<uint16_t> yg = kt::dev_download(reinterpret_cast<const uint16_t*>(ps.y), static_cast<size_t>(N) * 8 * 2048);
        {
            double d4 = 0, d8 = 0, r2 = 0;
            int bad = 0;
            for (size_t i = 0; i < no; ++i) {
                d4 += (static_cast<double>(o4[i]) - o16[i]) * (static_cast<double>(o4[i]) - o16[i]);
                d8 += (static_cast<double>(o8[i]) - o16[i]) * (static_cast<double>(o8[i]) - o16[i]);
                r2 += static_cast<double>(o16[i]) * o16[i];
                bad += !std::isfinite(o4[i]);
            }
            std::printf("INFO layer %d N=%d: block output vs A16: k4x2 rel. rms %.4g, H4 %.4g; %d non-finite k4x2 values\n", layer,
                        N, std::sqrt(d4 / r2), std::sqrt(d8 / r2), bad);
            if (bad) g_fail = 1;
        }
        {   // the same call twice gives the same bits (no race between the h quantiser and the down jobs)
            CK(moe_prompt(L4, x, 2048, outa, 2048, N, nullptr, ps, nullptr, false));
            CK(cudaDeviceSynchronize());
            const std::vector<float> o4b = kt::dev_download(outa, no);
            size_t d = 0;
            for (size_t i = 0; i < no; ++i) d += std::memcmp(&o4[i], &o4b[i], 4) != 0;
            std::printf("CHECK layer %d k4x2 N=%d: a second call gives the same bits: %zu differing values: %s\n", layer, N, d,
                        d ? "FAIL" : "ok");
            if (d) g_fail = 1;
        }
        const std::string P = "model.language_model.layers." + std::to_string(layer) + ".mlp.experts.";
        constexpr int kRows = 16;
        std::vector<std::vector<int>> by(256);
        for (int p = 0; p < kRows * 8; ++p) by[idx[p]].push_back(p);
        std::vector<int> used;
        for (int e = 0; e < 256; ++e)
            if (!by[e].empty()) used.push_back(e);
        std::vector<double> err2(kRows * 8, 0), ref2(kRows * 8, 0), emax(kRows * 8, 0);
        kt::parallel_for(static_cast<int>(used.size()), [&](int ui) {
            const int e = used[ui];
            const std::string X = P + std::to_string(e) + ".";
            const std::vector<float> wg = dequant(ck.read(X + "gate_proj.weight"), ck.read(X + "gate_proj.weight_scale"), 512, 2048);
            const std::vector<float> wu = dequant(ck.read(X + "up_proj.weight"), ck.read(X + "up_proj.weight_scale"), 512, 2048);
            const std::vector<float> wd = dequant(ck.read(X + "down_proj.weight"), ck.read(X + "down_proj.weight_scale"), 2048, 512);
            const float scg = ck.scalar_f32(X + "gate_proj.weight_scale_2") * W.L.sx;   // RN f32, as the kernel
            const float scd = ck.scalar_f32(X + "down_proj.weight_scale_2") * W.L.sh;
            for (int p : by[e]) {
                std::vector<double> xv(2048), h(512);
                for (int k = 0; k < 2048; ++k) xv[k] = kt::f16_round(hx[static_cast<size_t>(p / 8) * 2048 + k]);
                k4_round(xv, W.L.sx);
                for (int u = 0; u < 512; ++u) {
                    double gs = 0, us = 0;
                    for (int k = 0; k < 2048; ++k) gs += wg[static_cast<size_t>(u) * 2048 + k] * xv[k], us += wu[static_cast<size_t>(u) * 2048 + k] * xv[k];
                    const float gv = scg * static_cast<float>(gs), uv = scg * static_cast<float>(us);
                    h[u] = kt::f16_round(gv / (1.0f + std::exp(-gv)) * uv);
                }
                k4_round(h, W.L.sh);
                for (int o = 0; o < 2048; ++o) {
                    double sum = 0;
                    for (int j = 0; j < 512; ++j) sum += wd[static_cast<size_t>(o) * 512 + j] * h[j];
                    const double want = scd * sum, got = kt::f16_to_f(yg[static_cast<size_t>(p) * 2048 + o]);
                    err2[p] += (got - want) * (got - want), ref2[p] += want * want;
                    emax[p] = std::max(emax[p], std::fabs(got - want));
                }
            }
        });
        double worst = 0, sum_e = 0, sum_r = 0, worst_max = 0;
        for (int p = 0; p < kRows * 8; ++p) {
            worst = std::max(worst, std::sqrt(err2[p] / ref2[p]));
            worst_max = std::max(worst_max, emax[p] / std::sqrt(ref2[p] / 2048));
            sum_e += err2[p], sum_r += ref2[p];
        }
        const bool ok = std::sqrt(sum_e / sum_r) < 1e-3 && worst < 3e-3;
        std::printf("CHECK layer %d k4x2 y of %d pairs (%zu experts) vs host emulation of the same arithmetic: rel. rms %.3g "
                    "(worst pair %.3g, max error %.3g of the pair's rms): %s\n",
                    layer, kRows * 8, used.size(), std::sqrt(sum_e / sum_r), worst, worst_max, ok ? "ok" : "FAIL");
        if (!ok) g_fail = 1;
        std::fflush(stdout);
    }
    if (timing) {   // H4 (A) vs k4x2 (B), A B B A twice per size; the routed stage (x quantiser + kernel) x 4 per graph
        for (int n : {4096, 8192, 16384}) {
            if (n > N) continue;
            std::vector<double> st[2], bl[2];
            const int order[8] = {0, 1, 1, 0, 0, 1, 1, 0};
            for (int a : order) {
                const MoeLayer& La = a ? L4 : L8;
                CK(moe_prompt(La, x, 2048, outa, 2048, n, nullptr, ps, nullptr, false));
                const kt::Timing ts = kt::time_graph([&](cudaStream_t s) {
                    for (int k = 0; k < 4; ++k) CK(moe_prompt_routed(La, n, ps, s));
                }, 5);
                const kt::Timing tb = kt::time_graph([&](cudaStream_t s) {
                    for (int k = 0; k < 2; ++k) CK(moe_prompt(La, x, 2048, outa, 2048, n, nullptr, ps, s, true));
                }, 5);
                st[a].push_back(1000.0 * ts.best_ms / 4), bl[a].push_back(1000.0 * tb.best_ms / 2);
            }
            for (int a = 0; a < 2; ++a) {
                std::string ss, sb;
                for (double v : st[a]) ss += std::to_string(static_cast<int>(v + 0.5)) + " ";
                for (double v : bl[a]) sb += std::to_string(static_cast<int>(v + 0.5)) + " ";
                std::printf("SPEED layer %d N=%-5d %s routed stage best %8.1f us (runs: %s), block best %8.1f us (runs: %s)\n", layer, n,
                            a ? "k4x2" : "H4  ", *std::min_element(st[a].begin(), st[a].end()), ss.c_str(),
                            *std::min_element(bl[a].begin(), bl[a].end()), sb.c_str());
            }
            const double s8 = *std::min_element(st[0].begin(), st[0].end()), s4 = *std::min_element(st[1].begin(), st[1].end());
            const double b8 = *std::min_element(bl[0].begin(), bl[0].end()), b4 = *std::min_element(bl[1].begin(), bl[1].end());
            std::printf("SPEED layer %d N=%-5d k4x2 vs H4: routed stage %+.1f %%, block %+.1f %% (%.2f vs %.2f us per row)\n", layer, n,
                        100.0 * (s4 / s8 - 1), 100.0 * (b4 / b8 - 1), b4 / n, b8 / n);
            std::fflush(stdout);
        }
    }
    for (void* p : {static_cast<void*>(x), static_cast<void*>(outa), static_cast<void*>(outb), pm}) CK(cudaFree(p));
    W.release();
}

// Time per layer call: a graph of 40 calls, each with its own copy of the dense weights (router, gate vector,
// shared expert) and its own rows (so its own routing), all over the 256 experts of one layer.
// clustered ("speed real"): the rows of a call share one random vector and come in groups of 4 around a second one
// (x = 0.6 common + 0.6 group + 0.53 noise, each N(0, 1.16)), like a decode round's slots of 4 draft rows: the
// expert counts are then the engine's (batch_probe: about 55 experts at 32 rows; random rows use about twice as many).
void speed(const kt::Ckpt& ck, bool clustered, int a8 = -1, int form = kMoeA8H4) {   // a8 >= 0: y f16, MoeLayer::a8 = a8
    Weights W = load_layer(ck, 0);
    const int C = 40;
    if (a8 >= 0) W.L.a8 = a8, W.L.a8form = form, W.L.yfmt = kMoeYf16;
    std::vector<MoeLayer> Ls(C, W.L);
    std::vector<void*> extra;
    auto copy = [&](const void* src, size_t bytes) {
        void* p;
        CK(cudaMalloc(&p, bytes));
        CK(cudaMemcpy(p, src, bytes, cudaMemcpyDeviceToDevice));
        extra.push_back(p);
        return p;
    };
    for (int c = 1; c < C; ++c) {
        Ls[c].router = copy(W.L.router, 256 * 2048 * 2);
        Ls[c].gate_vec = copy(W.L.gate_vec, 2048 * 2);
        Ls[c].sh_gu = copy(W.L.sh_gu, 1024 * 2048 * 2);
        Ls[c].sh_down = copy(W.L.sh_down, 2048 * 512 * 2);
    }
    void* smem;
    CK(cudaMalloc(&smem, moe_scratch_bytes()));
    const MoeScratch s = moe_scratch(smem);
    float *x, *out;
    CK(cudaMalloc(&x, static_cast<size_t>(C) * 32 * 2048 * 4));
    CK(cudaMalloc(&out, static_cast<size_t>(C) * 32 * 2048 * 4));
    std::vector<float> hx(static_cast<size_t>(C) * 32 * 2048);
    kt::Rng r{12345};
    for (auto& v : hx) v = static_cast<float>(r.gauss() * 1.16);
    if (clustered) {
        const float ca = 0.6f, cb = 0.6f, cn = 0.53f;
        std::vector<float> g(hx.begin(), hx.begin() + 2048 * C);   // one common vector per call
        for (auto& v : g) v = static_cast<float>(r.gauss() * 1.16);
        for (size_t row = 0; row < hx.size() / 2048; ++row)
            for (size_t k = 0; k < 2048; ++k)
                hx[row * 2048 + k] = ca * g[(row / 32) * 2048 + k] + cb * hx[(row & ~static_cast<size_t>(3)) * 2048 + k] +
                                     static_cast<float>(cn * 1.16 * r.gauss());
    }
    CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    for (int N : {1, 2, 4, 8, 16, 32}) {
        if (clustered && N < 4) continue;
        // the expert union of every call, from the jobs of a plain run
        double ex = 0;
        for (int c = 0; c < C; ++c) {
            CK(moe(Ls[c], x + static_cast<size_t>(c) * 32 * 2048, 2048, out, 2048, N, nullptr, s, nullptr, false));
            int nj = 0;
            CK(cudaMemcpy(&nj, s.nexp, 4, cudaMemcpyDeviceToHost));
            ex += nj;
        }
        const kt::Timing t = kt::time_graph([&](cudaStream_t st) {
            for (int c = 0; c < C; ++c)
                CK(moe(Ls[c], x + static_cast<size_t>(c) * 32 * 2048, 2048, out + static_cast<size_t>(c) * 32 * 2048, 2048, N,
                       nullptr, s, st, true));
        });
        const double bytes = C * static_cast<double>(kDenseBytes) + ex * kExpertBytes;
        const double us = 1000.0 * t.best_ms / C, gbs = bytes / t.best_ms / 1e6;
        std::printf("SPEED moe%s%s N=%-2d: %7.2f us/layer (median %7.2f), %5.1f experts/layer, %6.2f MB/layer, %6.1f GB/s; at 280 GB/s "
                    "%6.2f us\n",
                    clustered ? " real" : "", a8 > 0 ? (form == kMoeA8E1 ? " a8 E1 (y f16)" : form == kMoeA8E2 ? " a8 E2 (y f16)" : " a8 H4 (y f16)") : a8 == 0 ? " a16 (y f16)" : "", N, us, 1000.0 * t.median_ms / C, ex / C, bytes / C / 1e6, gbs, bytes / C / 280e3);
        std::fflush(stdout);
    }
    for (void* p : extra) CK(cudaFree(p));
    CK(cudaFree(smem));
    CK(cudaFree(x));
    CK(cudaFree(out));
    W.release();
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "all";
    const kt::Ckpt ck(FP4_REPO_DIR);
    {
        const MoePlans p = moe_plans();
        std::printf("INFO K-plans (chains): router %d, shared gate+up %d, shared down %d, routed gate+up %d, routed down %d\n",
                    p.router, p.sh_gu, p.sh_down, p.gu, p.dn);
    }
    if (mode == "all" || mode == "check") {
        check_layer(ck, 0, true);
        check_layer(ck, 20, false);
    }
    if (mode == "all" || mode == "check" || mode == "prompt") check_prompt(ck, 0, mode == "prompt" ? 4096 : 1024, mode == "prompt");
    if (mode == "prompt") check_prompt(ck, 20, 4096, false);
    if (mode == "prompt16") check_prompt(ck, 0, 4096, true, kMoeYf16), check_prompt(ck, 20, 4096, false, kMoeYf16);
    if (mode == "prompta8") prompt_a8(ck, 0, 8192, true), prompt_a8(ck, 20, 1024, false);
    if (mode == "storea8") prompt_a8(ck, 0, 8192, true, 2, kMoeA8H4, true);   // stored-weight simulations (timing)
    if (mode == "prompta8q") {   // correctness of every A8 shape (H4), and E2, E1, layer 0
        for (int v = 1; v <= 3; ++v) prompt_a8(ck, 0, 1024, false, v);
        prompt_a8(ck, 0, 1024, false, 2, kMoeA8E2);
        prompt_a8(ck, 0, 1024, false, 2, kMoeA8E1);
    }
    if (mode == "reala8")   // decode: A16, H4, E2, E1 (y f16 in all), interleaved
        for (int r = 0; r < 2; ++r)
            speed(ck, true, 0), speed(ck, true, 2), speed(ck, true, 2, kMoeA8E2), speed(ck, true, 2, kMoeA8E1);
    if (mode == "promptk4") prompt_k4(ck, 0, 1024, true, false), prompt_k4(ck, 20, 1024, true, false);
    if (mode == "speedk4") prompt_k4(ck, 0, 16384, false, true);
    if (mode == "all" || mode == "speed") speed(ck, false);
    if (mode == "all" || mode == "speed" || mode == "real") speed(ck, true);
    std::printf("%s\n", g_fail ? "FAILED" : "all checks ok");
    return g_fail;
}
