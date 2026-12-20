// head_tests.cu - proves fp4_kern_head on the real lm_head (248320 x 2048 BF16): logits of three rows against a CPU
// double sum over the full vocabulary; argmax, log-sum-exp and top-k of 32 rows against a CPU selection on the GPU's
// logits; the tie rule (value desc, id asc) on logits with many equal values; every row of an n-row call equal bit
// for bit to the row alone; a PDL graph equal to plain launches; then time per call against the byte model.
//   kern_head_tests            everything
//   kern_head_tests check      checks only
//   kern_head_tests speed      speed lines only
#include "src/kern/head/head.h"
#include "tests/kern/prod/kt.h"

using namespace fp4::kern;

namespace {

int g_fail = 0;
constexpr int V = kHeadVocab, H = kHeadHidden;

struct Dev {
    float* logits;
    int *argmax, *top_id;
    float *max_logit, *lse, *top_logit, *top_lp;
    void* scratch;
    HeadOut out() const {
        HeadOut o;
        o.logits = logits, o.ldl = V, o.argmax = argmax, o.max_logit = max_logit, o.lse = lse, o.top_id = top_id,
        o.top_logit = top_logit, o.top_logprob = top_lp;
        return o;
    }
    Dev() {
        CK(cudaMalloc(&logits, static_cast<size_t>(32) * V * 4));
        CK(cudaMalloc(&argmax, 32 * 4));
        CK(cudaMalloc(&top_id, 32 * kHeadMaxK * 4));
        CK(cudaMalloc(&max_logit, 32 * 4));
        CK(cudaMalloc(&lse, 32 * 4));
        CK(cudaMalloc(&top_logit, 32 * kHeadMaxK * 4));
        CK(cudaMalloc(&top_lp, 32 * kHeadMaxK * 4));
        CK(cudaMalloc(&scratch, head_scratch_bytes()));
    }
    ~Dev() {
        for (void* p : {static_cast<void*>(logits), static_cast<void*>(argmax), static_cast<void*>(top_id),
                        static_cast<void*>(max_logit), static_cast<void*>(lse), static_cast<void*>(top_logit),
                        static_cast<void*>(top_lp), scratch})
            cudaFree(p);
    }
};

struct Res {   // one call's results for its n rows
    int n = 0, k = 0;
    std::vector<float> logits, max_logit, lse, top_logit, top_lp;
    std::vector<int> argmax, top_id;
};
Res fetch(const Dev& d, int n, int k, bool with_logits = true) {
    Res r;
    r.n = n, r.k = k;
    if (with_logits) r.logits = kt::dev_download(d.logits, static_cast<size_t>(n) * V);
    r.argmax = kt::dev_download(d.argmax, n);
    r.max_logit = kt::dev_download(d.max_logit, n);
    r.lse = kt::dev_download(d.lse, n);
    if (k > 0) {
        r.top_id = kt::dev_download(d.top_id, static_cast<size_t>(n) * k);
        r.top_logit = kt::dev_download(d.top_logit, static_cast<size_t>(n) * k);
        r.top_lp = kt::dev_download(d.top_lp, static_cast<size_t>(n) * k);
    }
    return r;
}

bool same_row(const Res& a, int ia, const Res& b, int ib) {
    const int k = a.k;
    return std::memcmp(&a.logits[static_cast<size_t>(ia) * V], &b.logits[static_cast<size_t>(ib) * V], V * 4ull) == 0 &&
           a.argmax[ia] == b.argmax[ib] && std::memcmp(&a.max_logit[ia], &b.max_logit[ib], 4) == 0 &&
           std::memcmp(&a.lse[ia], &b.lse[ib], 4) == 0 &&
           (k == 0 || (std::memcmp(&a.top_id[ia * k], &b.top_id[ib * k], k * 4) == 0 &&
                       std::memcmp(&a.top_logit[ia * k], &b.top_logit[ib * k], k * 4) == 0 &&
                       std::memcmp(&a.top_lp[ia * k], &b.top_lp[ib * k], k * 4) == 0));
}

// CPU selection on one row of logits: argmax and top-k by (value desc, id asc), lse in double.
struct Sel {
    int argmax;
    double lse;
    std::vector<int> top;
};
Sel cpu_select(const float* z, int k) {
    Sel s;
    std::vector<int> ids(V);
    for (int i = 0; i < V; ++i) ids[i] = i;
    const auto cmp = [&](int a, int b) { return z[a] > z[b] || (z[a] == z[b] && a < b); };
    std::partial_sort(ids.begin(), ids.begin() + std::max(k, 1), ids.end(), cmp);
    s.argmax = ids[0];
    s.top.assign(ids.begin(), ids.begin() + k);
    double sum = 0;
    for (int i = 0; i < V; ++i) sum += std::exp(static_cast<double>(z[i]) - z[s.argmax]);
    s.lse = z[s.argmax] + std::log(sum);
    return s;
}

// Selection of one call against the CPU: returns rows wrong; max |lse - ref| into mx.
int check_selection(const Res& r, double& mx) {
    int bad = 0;
    for (int i = 0; i < r.n; ++i) {
        const float* z = &r.logits[static_cast<size_t>(i) * V];
        const Sel s = cpu_select(z, r.k);
        bool ok = r.argmax[i] == s.argmax && r.max_logit[i] == z[s.argmax];
        mx = std::max(mx, std::fabs(r.lse[i] - s.lse));
        ok = ok && std::fabs(r.lse[i] - s.lse) <= 1e-5 * std::max(1.0, std::fabs(s.lse));
        for (int j = 0; j < r.k; ++j) {
            const int id = r.top_id[i * r.k + j];
            ok = ok && id == s.top[j] && r.top_logit[i * r.k + j] == z[s.top[j]] &&
                 r.top_lp[i * r.k + j] == r.top_logit[i * r.k + j] - r.lse[i];
        }
        if (!ok) {
            if (bad < 3)
                std::printf("  row %d: argmax %d (cpu %d), lse %.7g (cpu %.7g), top0 %d (cpu %d)\n", i, r.argmax[i], s.argmax,
                            r.lse[i], s.lse, r.k ? r.top_id[i * r.k] : -1, r.k ? s.top[0] : -1);
            ++bad;
        }
    }
    return bad;
}

std::vector<uint16_t> load_head() {
    const kt::Ckpt ck(FP4_REPO_DIR);
    const kt::Tensor& t = ck.find("lm_head.weight");
    std::vector<uint16_t> w(t.bytes / 2);
    ck.read_into(t, w.data());
    return w;
}

// 32 rows of h, bf16, norm about 105 (spec 07 3.3: 67 to 155): row 9 = row 4 (identical rows).
std::vector<uint16_t> make_h() {
    std::vector<uint16_t> h(32 * H);
    kt::Rng r{777};
    for (auto& v : h) v = kt::f_to_bf16(static_cast<float>(r.gauss() * 2.3));
    std::memcpy(&h[9 * H], &h[4 * H], H * 2);
    return h;
}

void check(const std::vector<uint16_t>& W, const uint16_t* dW) {
    Dev d;
    const std::vector<uint16_t> hh = make_h();
    uint16_t* dh = kt::dev_upload(hh);
    const int K = 20;
    // A. logits of three rows against a CPU double sum
    CK(head(dW, XFmt::x16, dh, H, 32, nullptr, K, d.out(), d.scratch, nullptr, false));
    CK(cudaDeviceSynchronize());
    const Res r32 = fetch(d, 32, K);
    {
        const double bound_f = 2.0 * (H / 16 + 8 + 1) / 16777216.0;
        double worst = 0;
        int bad = 0;
        for (int row : {0, 7, 31}) {
            std::vector<float> hf(H);
            for (int i = 0; i < H; ++i) hf[i] = kt::bf16_to_f(hh[row * H + i]);
            std::atomic<int> nb{0};
            std::vector<double> wr(V);
            kt::parallel_for(V / 256, [&](int b) {
                for (int v = b * 256; v < b * 256 + 256; ++v) {
                    const uint16_t* w = &W[static_cast<size_t>(v) * H];
                    double s = 0, a = 0;
                    for (int i = 0; i < H; ++i) {
                        const double p = static_cast<double>(kt::bf16_to_f(w[i])) * hf[i];
                        s += p, a += std::fabs(p);
                    }
                    const double e = std::fabs(r32.logits[static_cast<size_t>(row) * V + v] - s);
                    wr[v] = a > 0 ? e / a : 0;
                    if (e > bound_f * a) ++nb;
                }
            });
            worst = std::max(worst, *std::max_element(wr.begin(), wr.end()));
            bad += nb;
        }
        std::printf("CHECK logits of rows 0, 7, 31 (%d values) vs CPU double sum: max err %.2g of sum|p| (bound %.2g): %s\n",
                    3 * V, worst, bound_f, bad ? "FAIL" : "ok");
        if (bad) g_fail = 1;
    }
    // B. selection of all 32 rows against the CPU on the GPU's logits
    {
        double mx = 0;
        const int bad = check_selection(r32, mx);
        double top = 0;
        for (int i = 0; i < 32; ++i) top = std::max(top, static_cast<double>(r32.max_logit[i]));
        std::printf("CHECK selection, 32 rows, k = %d: argmax, top-k ids/logits/logprobs exact, max |lse - cpu| %.2g "
                    "(largest logit %.1f): %s\n",
                    K, mx, top, bad ? "FAIL" : "ok");
        if (bad) g_fail = 1;
    }
    // C. the tie rule on logits with many equal values (steps of 1/4 as bf16 logits have, a constant row, the max at
    //    the last id), k = 32, 7 and 0
    {
        std::vector<float> z(static_cast<size_t>(32) * V);
        kt::Rng r{99};
        for (auto& v : z) v = static_cast<float>(std::round(r.gauss() * 8) / 4);
        std::fill(z.begin() + 3ull * V, z.begin() + 4ull * V, 1.5f);
        z[5ull * V + V - 1] = 100.f;
        for (int i = 0; i < V; i += 1940) z[6ull * V + i] = 50.f;   // one tie per chunk at its first id
        CK(cudaMemcpy(d.logits, z.data(), z.size() * 4, cudaMemcpyHostToDevice));
        int bad = 0;
        double mx = 0;
        for (int k : {32, 7, 0}) {
            CK(head_select(32, nullptr, k, d.out(), d.scratch, nullptr, false));
            CK(cudaDeviceSynchronize());
            bad += check_selection(fetch(d, 32, k), mx);
        }
        std::printf("CHECK tie rule (value desc, id asc) on 32 rows of 1/4-step logits, k = 32, 7, 0: %s (max |lse - cpu| %.2g)\n",
                    bad ? "FAIL" : "ok", mx);
        if (bad) g_fail = 1;
    }
    // D. rows identical to the row alone, n in 1..32, permuted, n_live, f32 input
    {
        std::vector<Res> one(32);
        for (int i = 0; i < 32; ++i) {
            CK(head(dW, XFmt::x16, dh + static_cast<size_t>(i) * H, H, 1, nullptr, K, d.out(), d.scratch, nullptr, false));
            CK(cudaDeviceSynchronize());
            one[i] = fetch(d, 1, K);
        }
        int nonid = 0, cases = 0;
        auto cmp = [&](const Res& got, const std::vector<int>& rows, int n, const char* what) {
            for (int i = 0; i < n; ++i, ++cases)
                if (!same_row(got, i, one[rows[i]], 0)) {
                    if (nonid < 4) std::printf("  %s: row %d (h row %d) differs from the row alone\n", what, i, rows[i]);
                    ++nonid;
                }
        };
        std::vector<int> all(32);
        for (int i = 0; i < 32; ++i) all[i] = i;
        cmp(r32, all, 32, "n 32");
        for (int n : {2, 3, 5, 8, 11, 16}) {
            CK(head(dW, XFmt::x16, dh, H, n, nullptr, K, d.out(), d.scratch, nullptr, false));
            CK(cudaDeviceSynchronize());
            cmp(fetch(d, n, K), all, n, "n-row call");
        }
        std::vector<int> perm = all;
        kt::Rng rg{5};
        for (int i = 31; i > 0; --i) std::swap(perm[i], perm[rg.below(i + 1)]);
        std::vector<uint16_t> hp(32 * H);
        std::vector<float> hf(32 * H);
        for (int i = 0; i < 32; ++i) std::memcpy(&hp[i * H], &hh[perm[i] * H], H * 2);
        for (int i = 0; i < 32 * H; ++i) hf[i] = kt::bf16_to_f(hp[i]);
        uint16_t* dp = kt::dev_upload(hp);
        float* df = kt::dev_upload(hf);
        int* nl = kt::dev_upload(std::vector<int>{13});
        CK(head(dW, XFmt::x16, dp, H, 32, nullptr, K, d.out(), d.scratch, nullptr, false));
        CK(cudaDeviceSynchronize());
        cmp(fetch(d, 32, K), perm, 32, "permuted");
        CK(head(dW, XFmt::f32, df, H, 32, nl, K, d.out(), d.scratch, nullptr, false));
        CK(cudaDeviceSynchronize());
        cmp(fetch(d, 13, K), perm, 13, "f32 rows, n_live 13 of 32");
        std::printf("CHECK rows identical to the row alone (n in 1..32, permuted, f32 input, n_live; logits, argmax, lse, "
                    "top-k; %d rows): %s\n",
                    cases, nonid ? "FAIL" : "ok");
        if (nonid) g_fail = 1;
        // E. PDL graph of two calls sharing the scratch equals the plain calls
        Dev d2;
        kt::run_graph_once([&](cudaStream_t s) {
            CK(head(dW, XFmt::x16, dh, H, 5, nullptr, K, d.out(), d.scratch, s, true));
            CK(head(dW, XFmt::x16, dp, H, 32, nullptr, K, d2.out(), d.scratch, s, true));
        });
        const Res ga = fetch(d, 5, K), gb = fetch(d2, 32, K);
        int gbad = 0;
        for (int i = 0; i < 5; ++i) gbad += !same_row(ga, i, one[i], 0);
        for (int i = 0; i < 32; ++i) gbad += !same_row(gb, i, one[perm[i]], 0);
        std::printf("CHECK PDL graph of two calls sharing the scratch equals plain launches: %s\n", gbad ? "FAIL" : "ok");
        if (gbad) g_fail = 1;
        CK(cudaFree(dp));
        CK(cudaFree(df));
        CK(cudaFree(nl));
    }
    CK(cudaFree(dh));
}

void speed(const uint16_t* dW) {
    Dev d;
    const std::vector<uint16_t> hh = make_h();
    uint16_t* dh = kt::dev_upload(hh);
    const double bytes = 2.0 * V * H;
    const double raw = kt::raw_read_gbs(dW, static_cast<size_t>(bytes));
    std::printf("INFO raw read of the 1,017 MB lm_head: %.1f GB/s\n", raw);
    const int C = 6;
    for (int n : {1, 2, 4, 8, 16, 32}) {
        const kt::Timing t = kt::time_graph([&](cudaStream_t s) {
            for (int c = 0; c < C; ++c) CK(head(dW, XFmt::x16, dh, H, n, nullptr, 20, d.out(), d.scratch, s, true));
        }, 5);
        const kt::Timing ts = kt::time_graph([&](cudaStream_t s) {
            for (int c = 0; c < C; ++c) CK(head_select(n, nullptr, 20, d.out(), d.scratch, s, true));
        }, 5);
        const double us = 1000.0 * t.best_ms / C;
        std::printf("SPEED head N=%-2d k=20: %7.1f us/call (median %7.1f), %5.1f GB/s = %5.1f %% of raw; byte model at 280 GB/s "
                    "%6.1f us; selection alone %5.1f us\n",
                    n, us, 1000.0 * t.median_ms / C, bytes / (us * 1e3), 100.0 * bytes / (us * 1e3) / raw, bytes / 280e3,
                    1000.0 * ts.best_ms / C);
        std::fflush(stdout);
    }
    CK(cudaFree(dh));
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "all";
    const std::vector<uint16_t> W = load_head();
    uint16_t* dW = kt::dev_upload(W);
    std::printf("INFO lm_head K-plan: %d chain(s); scratch %zu bytes\n", head_matrix(dW).chains, head_scratch_bytes());
    if (mode == "all" || mode == "check") check(W, dW);
    if (mode == "all" || mode == "speed") speed(dW);
    CK(cudaFree(dW));
    std::printf("%s\n", g_fail ? "FAILED" : "all checks ok");
    return g_fail;
}
