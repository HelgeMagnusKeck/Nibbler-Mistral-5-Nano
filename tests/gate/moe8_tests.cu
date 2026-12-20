// moe8_tests.cu - the MoE block with its shared expert as K8 (stage 2 kStageShared, src/kern/moe README "Shared
// expert as K8") on layer 0 of the checkpoint: (1) the scale path is exact - shared weights that are integers times
// 2^-6 (row scale 2^-6 exactly) give the BF16 block's bits in moe() and moe_prompt(); (2) real weights quantized by
// prod8_quantize: every row of an n-row moe() equals the row alone, moe_prompt (f32 and x16 rows, n = 33, 300, 1,024,
// n_live in a PDL graph) equals moe() per row, and its int8 tiles equal the M9 path (expansion to bf16 + BF16 tiles,
// MoePromptScratch::w16) value for value; (3) the error of the K8 block against the BF16 block; (4) us per layer of
// moe() (graph of 40 calls with their own dense weights), BF16 and K8 shared expert, and of moe_prompt (BF16, K8 int8
// tiles, K8 expanded).
//   moe8_tests [all|check|speed]
#include "src/kern/moe/moe.h"
#include "src/kern/prod/k8.h"
#include "src/kern/prod/prod.h"
#include "tests/kern/prod/kt.h"

using namespace fp4::kern;

namespace {

int g_fail = 0;
constexpr int kGuRows = 1024, kH = kMoeHidden, kI = kMoeInner;

struct Layer {
    MoeLayer L;          // BF16 shared expert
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

Layer load_layer(const kt::Ckpt& ck, int layer) {
    const std::string P = "model.language_model.layers." + std::to_string(layer) + ".mlp.";
    Layer w;
    w.L.router = w.dev(ck.read(P + "gate.weight"));
    w.L.gate_vec = w.dev(ck.read(P + "shared_expert_gate.weight"));
    {
        const std::vector<uint8_t> g = ck.read(P + "shared_expert.gate_proj.weight"), u = ck.read(P + "shared_expert.up_proj.weight");
        std::vector<uint8_t> f(g.size() * 2);
        moe_interleave_gate_up(g.data(), u.data(), kH * 2, f.data());
        w.L.sh_gu = w.dev(f);
    }
    w.L.sh_down = w.dev(ck.read(P + "shared_expert.down_proj.weight"));
    std::vector<uint8_t> guc(256 * kMoeGuCodeBytes), gus(256 * kMoeGuScaleBytes), dnc(256 * kMoeDnCodeBytes),
        dns(256 * kMoeDnScaleBytes);
    std::vector<float> s2g(256), s2d(256);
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
    });
    w.L.gu_codes = w.dev(guc), w.L.gu_scales = w.dev(gus), w.L.dn_codes = w.dev(dnc), w.L.dn_scales = w.dev(dns);
    float* a = kt::dev_upload(s2g);
    float* b = kt::dev_upload(s2d);
    w.allocs.push_back(a), w.allocs.push_back(b);
    w.L.gu_scale2 = a, w.L.dn_scale2 = b;
    return w;
}

// K8 of a BF16 [M][K] device matrix with the given K-plan (the engine's convert_stage2 for kStageShared).
K8Matrix to_k8(const void* bf16, int M, int K, int chains, std::vector<void*>& allocs) {
    uint8_t* w8;
    CK(cudaMalloc(&w8, k8_bytes(M, K)));
    allocs.push_back(w8);
    float* sc = reinterpret_cast<float*>(w8 + static_cast<size_t>(M) * K);
    CK(prod8_quantize(static_cast<const uint16_t*>(bf16), M, K, w8, sc, nullptr));
    CK(cudaDeviceSynchronize());
    return K8Matrix{M, K, chains, w8, sc};
}
MoeLayer with_k8(const MoeLayer& L, std::vector<void*>& allocs) {
    const MoePlans pl = moe_plans();
    MoeLayer k = L;
    k.sh_gu8 = to_k8(L.sh_gu, kGuRows, kH, pl.sh_gu, allocs);
    k.sh_dn8 = to_k8(L.sh_down, kH, kI, pl.sh_down, allocs);
    return k;
}

// Integers in [-127, 127] times 2^-6, every row with one +-127: K8's row scale is 2^-6 exactly, its codes the integers.
std::vector<uint8_t> integer_matrix(int M, int K, kt::Rng& r) {
    std::vector<uint16_t> v(static_cast<size_t>(M) * K);
    for (int i = 0; i < M; ++i) {
        const int peak = r.below(K);
        for (int c = 0; c < K; ++c) {
            const int q = c == peak ? (r.below(2) ? 127 : -127) : r.below(255) - 127;
            v[static_cast<size_t>(i) * K + c] = kt::f_to_bf16(std::ldexp(static_cast<float>(q), -6));
        }
    }
    std::vector<uint8_t> b(v.size() * 2);
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}

size_t differ(const std::vector<float>& a, const std::vector<float>& b, size_t n) {
    size_t d = 0;
    for (size_t i = 0; i < n; ++i) d += std::memcmp(&a[i], &b[i], 4) != 0;
    return d;
}

struct Bufs {
    float *x, *out, *ref;
    uint16_t *xb, *xh;
    void *dm, *pm;
    MoeScratch ds;
    MoePromptScratch ps;
    int N;
    explicit Bufs(int n, uint64_t seed) : N(n) {
        std::vector<float> hx(static_cast<size_t>(N) * kH);
        kt::Rng r{seed};
        for (auto& v : hx) v = static_cast<float>(r.gauss() * 1.16);
        x = kt::dev_upload(hx);
        CK(cudaMalloc(&out, hx.size() * 4));
        CK(cudaMalloc(&ref, hx.size() * 4));
        CK(cudaMalloc(&xb, hx.size() * 2));
        CK(cudaMalloc(&xh, hx.size() * 2));
        CK(prod_round_rows(WFmt::bf16, x, kH, xb, kH, kH, N, nullptr, nullptr, false));
        CK(prod_round_rows(WFmt::nvfp4, x, kH, xh, kH, kH, N, nullptr, nullptr, false));
        CK(cudaMalloc(&dm, moe_scratch_bytes()));
        CK(cudaMalloc(&pm, moe_prompt_scratch_bytes(N)));
        ds = moe_scratch(dm);
        ps = moe_prompt_scratch(pm, N);
        CK(cudaMemset(ps.cnt, 0, 256 * 4));
    }
    ~Bufs() {
        for (void* p : {static_cast<void*>(x), static_cast<void*>(out), static_cast<void*>(ref), static_cast<void*>(xb),
                        static_cast<void*>(xh), dm, pm})
            CK(cudaFree(p));
    }
    // moe() over all N rows in batches of 32 -> ref (host copy)
    std::vector<float> decode(const MoeLayer& L) {
        for (int i = 0; i < N; i += 32)
            CK(moe(L, x + static_cast<size_t>(i) * kH, kH, ref + static_cast<size_t>(i) * kH, kH, std::min(32, N - i), nullptr,
                   ds, nullptr, false));
        CK(cudaDeviceSynchronize());
        return kt::dev_download(ref, static_cast<size_t>(N) * kH);
    }
    std::vector<float> prompt(const MoeLayer& L, int n, bool x16) {
        CK(cudaMemset(out, 0xFF, static_cast<size_t>(N) * kH * 4));
        if (x16) CK(moe_prompt(L, xb, xh, kH, out, kH, n, nullptr, ps, nullptr, false));
        else CK(moe_prompt(L, x, kH, out, kH, n, nullptr, ps, nullptr, false));
        CK(cudaDeviceSynchronize());
        return kt::dev_download(out, static_cast<size_t>(N) * kH);
    }
};

void check(const kt::Ckpt& ck) {
    Layer W = load_layer(ck, 0);
    std::vector<void*> allocs;
    const int N = 1024;
    Bufs B(N, 4242);
    // (1) integer weights: K8 == BF16 bit for bit, decode and prompt
    {
        kt::Rng r{99};
        MoeLayer Li = W.L;
        Li.sh_gu = W.dev(integer_matrix(kGuRows, kH, r));
        Li.sh_down = W.dev(integer_matrix(kH, kI, r));
        const MoeLayer L8 = with_k8(Li, allocs);
        const std::vector<float> s8 = kt::dev_download(L8.sh_gu8.scale, 4);
        const bool exact_scale = s8[0] == std::ldexp(1.0f, -6);
        const std::vector<float> a = B.decode(Li), b = B.decode(L8);
        const size_t dd = differ(a, b, a.size());
        const std::vector<float> pa = B.prompt(Li, 300, true), pb = B.prompt(L8, 300, true);
        const size_t dp = differ(pa, pb, 300ull * kH);
        size_t dpd = differ(pb, a, 300ull * kH);
        std::printf("CHECK integer shared weights (row scale 2^-6%s): K8 block == BF16 block, moe() %d rows: %zu values differ; "
                    "moe_prompt 300 rows: %zu differ (and %zu from moe()): %s\n",
                    exact_scale ? "" : " NOT exact", N, dd, dp, dpd, exact_scale && !dd && !dp && !dpd ? "ok" : "FAIL");
        if (!exact_scale || dd || dp || dpd) ++g_fail;
    }
    // (2) real weights
    const MoeLayer L8 = with_k8(W.L, allocs);
    const std::vector<float> want = B.decode(L8);
    {
        size_t bad = 0;
        std::vector<float> one(kH);
        for (int n : {1, 2, 3, 5, 8, 11, 16, 32}) {
            CK(moe(L8, B.x, kH, B.out, kH, n, nullptr, B.ds, nullptr, false));
            CK(cudaDeviceSynchronize());
            const std::vector<float> got = kt::dev_download(B.out, static_cast<size_t>(n) * kH);
            for (int i = 0; i < n; ++i) {   // row i alone
                CK(moe(L8, B.x + static_cast<size_t>(i) * kH, kH, B.out, kH, 1, nullptr, B.ds, nullptr, false));
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(one.data(), B.out, kH * 4, cudaMemcpyDeviceToHost));
                bad += std::memcmp(one.data(), &got[static_cast<size_t>(i) * kH], kH * 4) != 0;
            }
        }
        std::printf("CHECK K8 shared expert, moe() n = 1..32: every row equals the row alone: %zu rows differ: %s\n", bad,
                    bad ? "FAIL" : "ok");
        if (bad) ++g_fail;
    }
    {
        size_t bad = 0;
        for (int n : {33, 300, N})
            for (bool x16 : {false, true}) {
                const std::vector<float> got = B.prompt(L8, n, x16);
                const size_t d = differ(got, want, static_cast<size_t>(n) * kH);
                if (d) std::printf("  moe_prompt n = %d %s: %zu values differ\n", n, x16 ? "x16" : "f32", d);
                bad += d;
            }
        int* nl;
        const int live = N - 77;
        CK(cudaMalloc(&nl, 4));
        CK(cudaMemcpy(nl, &live, 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(B.out, 0xFF, static_cast<size_t>(N) * kH * 4));
        kt::run_graph_once([&](cudaStream_t s) {   // twice in a PDL graph
            CK(moe_prompt(L8, B.xb, B.xh, kH, B.out, kH, N, nl, B.ps, s, true));
            CK(moe_prompt(L8, B.xb, B.xh, kH, B.out, kH, N, nl, B.ps, s, true));
        });
        const std::vector<float> got = kt::dev_download(B.out, static_cast<size_t>(N) * kH);
        const size_t d = differ(got, want, static_cast<size_t>(live) * kH);
        size_t beyond = 0;
        for (size_t i = static_cast<size_t>(live) * kH; i < got.size(); ++i) {
            uint32_t u;
            std::memcpy(&u, &got[i], 4);
            beyond += u != 0xFFFFFFFFu;
        }
        if (d || beyond) std::printf("  PDL graph, n_live %d: %zu values differ, %zu written beyond\n", live, d, beyond);
        bad += d + beyond;
        CK(cudaFree(nl));
        std::printf("CHECK K8 shared expert, moe_prompt (f32 and x16 rows, n = 33, 300, %d, n_live in a PDL graph) equals "
                    "moe() per row: %zu values differ: %s\n", N, bad, bad ? "FAIL" : "ok");
        if (bad) ++g_fail;
    }
    // (2b) the int8 tiles against the M9 reference path (both K8 matrices expanded to bf16, then the BF16 tiles)
    {
        uint16_t* w16;
        CK(cudaMalloc(&w16, (static_cast<size_t>(kGuRows) * kH + static_cast<size_t>(kH) * kI) * 2));
        size_t bad = 0;
        int cases = 0;
        for (int n : {33, 300, N})
            for (bool x16 : {false, true}) {
                B.ps.w16 = nullptr;
                const std::vector<float> a = B.prompt(L8, n, x16);
                B.ps.w16 = w16;
                const std::vector<float> b = B.prompt(L8, n, x16);
                const size_t d = differ(a, b, static_cast<size_t>(n) * kH);
                if (d) std::printf("  moe_prompt n = %d %s: int8 tiles vs expanded: %zu values differ\n", n, x16 ? "x16" : "f32", d);
                bad += d, ++cases;
            }
        B.ps.w16 = nullptr;
        // both paths in one PDL graph with n_live, each twice, alternating
        int* nl;
        const int live = N - 5;
        CK(cudaMalloc(&nl, 4));
        CK(cudaMemcpy(nl, &live, 4, cudaMemcpyHostToDevice));
        float* out2;
        CK(cudaMalloc(&out2, static_cast<size_t>(N) * kH * 4));
        CK(cudaMemset(B.out, 0xFF, static_cast<size_t>(N) * kH * 4));
        CK(cudaMemset(out2, 0xFF, static_cast<size_t>(N) * kH * 4));
        MoePromptScratch px = B.ps;
        px.w16 = w16;
        kt::run_graph_once([&](cudaStream_t s) {
            for (int k = 0; k < 2; ++k) {
                CK(moe_prompt(L8, B.xb, B.xh, kH, out2, kH, N, nl, px, s, true));
                CK(moe_prompt(L8, B.xb, B.xh, kH, B.out, kH, N, nl, B.ps, s, true));
            }
        });
        const std::vector<float> a = kt::dev_download(B.out, static_cast<size_t>(N) * kH),
                                 b = kt::dev_download(out2, static_cast<size_t>(N) * kH);
        const size_t d = differ(a, b, a.size());   // rows past the live count: 0xFF in both
        if (d) std::printf("  PDL graph, n_live %d: int8 tiles vs expanded: %zu values differ\n", live, d);
        bad += d, ++cases;
        CK(cudaFree(out2));
        CK(cudaFree(nl));
        CK(cudaFree(w16));
        std::printf("CHECK K8 shared expert, moe_prompt int8 tiles == expansion to bf16 + BF16 tiles (M9 path), %d cases "
                    "(n = 33, 300, %d, f32 and x16 rows; PDL graph with n_live): %zu values differ: %s\n",
                    cases, N, bad, bad ? "FAIL" : "ok");
        if (bad) ++g_fail;
    }
    // (2c) dense_a8: the shared expert on int8 activations. moe() rows equal the row alone, moe_prompt (f32 and x16
    // rows, n = 33, 300, N, n_live in a PDL graph) equals moe() per row; the error against K8 and BF16 (report)
    {
        int8_t* q;
        float* qs;
        CK(cudaMalloc(&q, static_cast<size_t>(N) * (kH + kI)));
        CK(cudaMalloc(&qs, static_cast<size_t>(N) * 8));
        MoeScratch ds0 = B.ds;
        MoePromptScratch ps0 = B.ps;
        B.ds.a8x = q, B.ds.a8xs = qs, B.ds.a8h = q + static_cast<size_t>(N) * kH, B.ds.a8hs = qs + N;
        B.ps.a8x = q, B.ps.a8xs = qs, B.ps.a8h = q + static_cast<size_t>(N) * kH, B.ps.a8hs = qs + N;
        const std::vector<float> wa8 = B.decode(L8);
        size_t bad = 0;
        std::vector<float> one(kH);
        for (int n : {1, 3, 8, 13, 32}) {
            CK(moe(L8, B.x, kH, B.out, kH, n, nullptr, B.ds, nullptr, false));
            CK(cudaDeviceSynchronize());
            const std::vector<float> got = kt::dev_download(B.out, static_cast<size_t>(n) * kH);
            for (int i = 0; i < n; ++i) {
                CK(moe(L8, B.x + static_cast<size_t>(i) * kH, kH, B.out, kH, 1, nullptr, B.ds, nullptr, false));
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(one.data(), B.out, kH * 4, cudaMemcpyDeviceToHost));
                bad += std::memcmp(one.data(), &got[static_cast<size_t>(i) * kH], kH * 4) != 0;
            }
        }
        for (int n : {33, 300, N})
            for (bool x16 : {false, true}) {
                const std::vector<float> got = B.prompt(L8, n, x16);
                const size_t d = differ(got, wa8, static_cast<size_t>(n) * kH);
                if (d) std::printf("  W8A8 moe_prompt n = %d %s: %zu values differ\n", n, x16 ? "x16" : "f32", d);
                bad += d;
            }
        int* nl;
        const int live = N - 77;
        CK(cudaMalloc(&nl, 4));
        CK(cudaMemcpy(nl, &live, 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(B.out, 0xFF, static_cast<size_t>(N) * kH * 4));
        kt::run_graph_once([&](cudaStream_t s) {
            CK(moe_prompt(L8, B.xb, B.xh, kH, B.out, kH, N, nl, B.ps, s, true));
            CK(moe_prompt(L8, B.xb, B.xh, kH, B.out, kH, N, nl, B.ps, s, true));
        });
        const std::vector<float> got = kt::dev_download(B.out, static_cast<size_t>(N) * kH);
        bad += differ(got, wa8, static_cast<size_t>(live) * kH);
        for (size_t i = static_cast<size_t>(live) * kH; i < got.size(); ++i) {
            uint32_t u;
            std::memcpy(&u, &got[i], 4);
            bad += u != 0xFFFFFFFFu;
        }
        CK(cudaFree(nl));
        B.ds = ds0, B.ps = ps0;
        const std::vector<float> bf = B.decode(W.L);
        double e8 = 0, ea = 0, r2 = 0;
        for (size_t i = 0; i < bf.size(); ++i) {
            e8 += (static_cast<double>(want[i]) - bf[i]) * (static_cast<double>(want[i]) - bf[i]);
            ea += (static_cast<double>(wa8[i]) - bf[i]) * (static_cast<double>(wa8[i]) - bf[i]);
            r2 += static_cast<double>(bf[i]) * bf[i];
        }
        std::printf("CHECK W8A8 shared expert: moe() rows == row alone, moe_prompt == moe() per row (f32, x16, n_live in a "
                    "PDL graph): %zu differ: %s; block rel. rms error vs BF16: K8 %.3e, W8A8 %.3e\n",
                    bad, bad ? "FAIL" : "ok", std::sqrt(e8 / r2), std::sqrt(ea / r2));
        if (bad) ++g_fail;
        CK(cudaFree(q));
        CK(cudaFree(qs));
    }
    // (3) error against the BF16 block (report)
    {
        const std::vector<float> bf = B.decode(W.L);
        double e2 = 0, r2 = 0, emax = 0;
        for (size_t i = 0; i < bf.size(); ++i) {
            const double d = static_cast<double>(want[i]) - bf[i];
            e2 += d * d, r2 += static_cast<double>(bf[i]) * bf[i], emax = std::max(emax, std::fabs(d));
        }
        std::printf("INFO K8 shared expert against BF16, layer 0, %d random rows: block output rel. rms error %.3e, max abs %.3e\n",
                    N, std::sqrt(e2 / r2), emax);
    }
    for (void* p : allocs) CK(cudaFree(p));
    W.release();
}

void speed(const kt::Ckpt& ck) {
    Layer W = load_layer(ck, 0);
    const int C = 40;
    std::vector<void*> extra;
    auto copy = [&](const void* src, size_t bytes) {
        void* p;
        CK(cudaMalloc(&p, bytes));
        CK(cudaMemcpy(p, src, bytes, cudaMemcpyDeviceToDevice));
        extra.push_back(p);
        return p;
    };
    std::vector<MoeLayer> Lb(C, W.L), L8(C);
    for (int c = 0; c < C; ++c) {
        if (c) {
            Lb[c].router = copy(W.L.router, 256 * kH * 2);
            Lb[c].gate_vec = copy(W.L.gate_vec, kH * 2);
            Lb[c].sh_gu = copy(W.L.sh_gu, static_cast<size_t>(kGuRows) * kH * 2);
            Lb[c].sh_down = copy(W.L.sh_down, static_cast<size_t>(kH) * kI * 2);
        }
        L8[c] = with_k8(Lb[c], extra);
    }
    Bufs B(32 * C, 12345);
    int8_t* q8;
    float* qs;
    CK(cudaMalloc(&q8, 4096ull * (kH + kI)));
    CK(cudaMalloc(&qs, 4096ull * 8));
    MoeScratch dsa = B.ds;
    dsa.a8x = q8, dsa.a8xs = qs, dsa.a8h = q8 + 4096ull * kH, dsa.a8hs = qs + 4096;
    for (int N : {1, 2, 4, 8, 16, 32}) {
        double us[3], med[3];
        for (int k = 0; k < 3; ++k) {   // BF16, K8, K8 W8A8 (dense_a8)
            const std::vector<MoeLayer>& Ls = k ? L8 : Lb;
            const MoeScratch& ds = k == 2 ? dsa : B.ds;
            const kt::Timing t = kt::time_graph([&](cudaStream_t st) {
                for (int c = 0; c < C; ++c)
                    CK(moe(Ls[c], B.x + static_cast<size_t>(c) * 32 * kH, kH, B.out + static_cast<size_t>(c) * 32 * kH, kH, N,
                           nullptr, ds, st, true));
            });
            us[k] = 1000.0 * t.best_ms / C, med[k] = 1000.0 * t.median_ms / C;
        }
        std::printf("SPEED moe N=%-2d: BF16 shared %7.2f us/layer (median %7.2f), K8 shared %7.2f (median %7.2f): %+6.2f us, "
                    "W8A8 %7.2f (median %7.2f)\n", N, us[0], med[0], us[1], med[1], us[1] - us[0], us[2], med[2]);
        std::fflush(stdout);
    }
    Bufs P(4096, 777);
    uint16_t* w16;
    CK(cudaMalloc(&w16, (static_cast<size_t>(kGuRows) * kH + static_cast<size_t>(kH) * kI) * 2));
    for (int n : {256, 1024, 4096}) {
        double us[4], med[4];
        for (int k = 0; k < 4; ++k) {   // BF16, K8 int8 tiles, K8 expanded (M9 path), W8A8
            const MoeLayer& L = k ? L8[0] : Lb[0];
            MoePromptScratch ps = P.ps;
            ps.w16 = k == 2 ? w16 : nullptr;
            if (k == 3) ps.a8x = q8, ps.a8xs = qs, ps.a8h = q8 + 4096ull * kH, ps.a8hs = qs + 4096;
            const kt::Timing t = kt::time_graph([&](cudaStream_t s) {
                for (int i = 0; i < 4; ++i) CK(moe_prompt(L, P.xb, P.xh, kH, P.out, kH, n, nullptr, ps, s, true));
            }, 5);
            us[k] = 1000.0 * t.best_ms / 4, med[k] = 1000.0 * t.median_ms / 4;
        }
        std::printf("SPEED moe_prompt N=%-4d: BF16 shared %8.1f us/layer (median %8.1f), K8 int8 tiles %8.1f (%8.1f), "
                    "K8 expanded %8.1f (%8.1f), W8A8 %8.1f (%8.1f)\n", n, us[0], med[0], us[1], med[1], us[2], med[2], us[3],
                    med[3]);
        std::fflush(stdout);
    }
    CK(cudaFree(w16));
    CK(cudaFree(q8));
    CK(cudaFree(qs));
    for (void* p : extra) CK(cudaFree(p));
    W.release();
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "all";
    kt::Ckpt ck(FP4_REPO_DIR);
    if (mode == "all" || mode == "check") check(ck);
    if (mode == "all" || mode == "speed") speed(ck);
    std::printf("RESULT %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
