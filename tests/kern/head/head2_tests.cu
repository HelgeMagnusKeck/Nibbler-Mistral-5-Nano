// head2_tests.cu - proves the stage-2 head (src/kern/head/head2.h) on the real lm_head: the in-place conversion equals
// the host reference byte for byte; head_screen: on 10,016 rows (the 34 real h of spec 07 plus rows derived from them
// and random rows) the screened top-K equals the full two-plane top-K (ids and values, bit for bit) for K = 1, 20, 32;
// logit error of the two-plane head against the BF16 head and against float64 logits; rows identical to the row alone;
// the fallback rows; a PDL graph; the drafter's high-plane top-16 and the exact rescoring of given ids; then speed per
// pass against the stage-1 head measured in the same run.
//   kern_head2_tests [all|check|speed] [rows]      rows: head_screen rows (default 10016)
//   kern_head2_tests approx [rows] [h.f32]         the approximate head (Head2::approx, README "Approximate head") for
//     C = 32, 64, 128: screened rows == full rows (masked) bit for bit, the masked full rows' finite logits == the exact
//     full pass, top-K against the exact head (rows: the h.f32 file's rows, f32 [n][2048], e.g. gate_run with
//     NIBBLER_DUMP_H, every n/rows-th; else make_rows), rows identical to the row alone, and speed against head2.
#include "src/kern/draft/draft.h"
#include "src/kern/head/head2.h"
#include <cstdarg>
#include "tests/kern/prod/kt.h"

using namespace fp4::kern;

namespace {

int g_fail = 0;
constexpr int V = kHeadVocab, H = kHeadHidden;
#ifdef _WIN32
const char* kRealH = "<ref>/scratch/07-output-head-verify/H64.npy";   // 34 x 2048 f64, spec 07
const char* kRealZ = "<ref>/scratch/07-output-head-verify/Z64.npy";   // 34 x 248320 f64 logits
#else
// Linux: the folder with the same two files is named by NIBBLER_SPEC07_DIR; not set, the test runs on random rows only.
const std::string kRealDir = std::getenv("NIBBLER_SPEC07_DIR") ? std::getenv("NIBBLER_SPEC07_DIR") : ".";
const std::string kRealHPath = kRealDir + "/H64.npy", kRealZPath = kRealDir + "/Z64.npy";
const char* kRealH = kRealHPath.c_str();
const char* kRealZ = kRealZPath.c_str();
#endif

void check(bool ok, const char* fmt, ...) {
    std::printf("CHECK %s ", ok ? "ok  " : "FAIL");
    va_list ap;
    va_start(ap, fmt);
    std::vprintf(fmt, ap);
    va_end(ap);
    std::printf("\n");
    std::fflush(stdout);
    if (!ok) g_fail = 1;
}

std::vector<double> read_npy_f64(const char* path, size_t count) {
    std::vector<double> v;
    FILE* f = std::fopen(path, "rb");
    if (!f) return v;
    unsigned char hdr[10];
    if (std::fread(hdr, 1, 10, f) == 10 && std::memcmp(hdr + 1, "NUMPY", 5) == 0) {
        const int hl = hdr[8] | (hdr[9] << 8);
        std::fseek(f, 10 + hl, SEEK_SET);
        v.resize(count);
        if (std::fread(v.data(), 8, count, f) != count) v.clear();
    }
    std::fclose(f);
    return v;
}

struct Dev {
    float* logits;
    int *argmax, *top_id, *full;
    float *max_logit, *lse, *top_logit, *top_lp;
    HeadOut out() const {
        HeadOut o;
        o.logits = logits, o.ldl = V, o.argmax = argmax, o.max_logit = max_logit, o.lse = lse, o.top_id = top_id,
        o.top_logit = top_logit, o.top_logprob = top_lp;
        return o;
    }
    Dev() {
        CK(cudaMalloc(&logits, size_t(32) * V * 4));
        CK(cudaMalloc(&argmax, 32 * 4));
        CK(cudaMalloc(&full, 32 * 4));
        CK(cudaMalloc(&top_id, 32 * kHeadMaxK * 4));
        CK(cudaMalloc(&max_logit, 32 * 4));
        CK(cudaMalloc(&lse, 32 * 4));
        CK(cudaMalloc(&top_logit, 32 * kHeadMaxK * 4));
        CK(cudaMalloc(&top_lp, 32 * kHeadMaxK * 4));
    }
    ~Dev() {
        for (void* p : {(void*)logits, (void*)argmax, (void*)full, (void*)top_id, (void*)max_logit, (void*)lse, (void*)top_logit,
                        (void*)top_lp})
            cudaFree(p);
    }
};

struct Res {
    int n = 0, k = 0;
    std::vector<float> logits, max_logit, lse, top_logit, top_lp;
    std::vector<int> argmax, top_id, full;
};
Res fetch(const Dev& d, int n, int k, bool logits = false) {
    Res r;
    r.n = n, r.k = k;
    if (logits) r.logits = kt::dev_download(d.logits, size_t(n) * V);
    r.argmax = kt::dev_download(d.argmax, n);
    r.full = kt::dev_download(d.full, n);
    r.max_logit = kt::dev_download(d.max_logit, n);
    r.lse = kt::dev_download(d.lse, n);
    r.top_id = kt::dev_download(d.top_id, size_t(n) * k);
    r.top_logit = kt::dev_download(d.top_logit, size_t(n) * k);
    r.top_lp = kt::dev_download(d.top_lp, size_t(n) * k);
    return r;
}
// argmax, max_logit, top ids and values equal (bits)
bool same_top(const Res& a, int ia, const Res& b, int ib) {
    const int k = a.k;
    return a.argmax[ia] == b.argmax[ib] && std::memcmp(&a.max_logit[ia], &b.max_logit[ib], 4) == 0 &&
           std::memcmp(&a.top_id[size_t(ia) * k], &b.top_id[size_t(ib) * k], k * 4) == 0 &&
           std::memcmp(&a.top_logit[size_t(ia) * k], &b.top_logit[size_t(ib) * k], k * 4) == 0;
}

// The h rows: 34 real rows of spec 07 (f64 -> f32), then derived and random rows (norms 67-155 as measured).
std::vector<float> make_rows(int n, const std::vector<double>& real) {
    std::vector<float> h(size_t(n) * H);
    const int nr = real.empty() ? 0 : 34;
    kt::Rng r{20261208};
    auto norm_to = [&](float* x, double target) {
        double s = 0;
        for (int i = 0; i < H; ++i) s += double(x[i]) * x[i];
        const double f = target / std::sqrt(s);
        for (int i = 0; i < H; ++i) x[i] = float(x[i] * f);
    };
    for (int j = 0; j < n; ++j) {
        float* x = &h[size_t(j) * H];
        if (j < nr) {
            for (int i = 0; i < H; ++i) x[i] = float(real[size_t(j) * H + i]);
            continue;
        }
        const int type = nr ? j % 4 : 3;
        const double* a = nr ? &real[size_t(r.below(nr)) * H] : nullptr;
        const double* b = nr ? &real[size_t(r.below(nr)) * H] : nullptr;
        double na = 0;
        if (a)
            for (int i = 0; i < H; ++i) na += a[i] * a[i];
        const double sa = std::sqrt(na / H);
        if (type == 0) {   // mix of two real rows plus 5% noise
            const double w = r.uni();
            for (int i = 0; i < H; ++i) x[i] = float(w * a[i] + (1 - w) * b[i] + 0.05 * sa * r.gauss());
        } else if (type == 1) {   // a real row with 20% noise
            for (int i = 0; i < H; ++i) x[i] = float(a[i] + 0.2 * sa * r.gauss());
        } else if (type == 2) {   // a real row, 2% noise
            for (int i = 0; i < H; ++i) x[i] = float(a[i] + 0.02 * sa * r.gauss());
        } else {   // random
            for (int i = 0; i < H; ++i) x[i] = float(r.gauss());
        }
        norm_to(x, 67.0 + 88.0 * r.uni());
    }
    return h;
}

// Logits of the BF16 head (stage 1, kern::head) for rows of h.
std::vector<float> stage1_logits(const uint16_t* dW, const std::vector<float>& h, int rows) {
    Dev d;
    void* scr;
    CK(cudaMalloc(&scr, head_scratch_bytes()));
    std::vector<float> z(size_t(rows) * V);
    float* dh = kt::dev_upload(h);
    for (int j0 = 0; j0 < rows; j0 += 32) {
        const int n = std::min(32, rows - j0);
        CK(head(dW, XFmt::f32, dh + size_t(j0) * H, H, n, nullptr, 1, d.out(), scr, nullptr, false));
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(&z[size_t(j0) * V], d.logits, size_t(n) * V * 4, cudaMemcpyDeviceToHost));
    }
    CK(cudaFree(dh));
    CK(cudaFree(scr));
    return z;
}

void speed_stage1(const uint16_t* dW, const std::vector<float>& h, std::vector<double>& us1) {
    Dev d;
    void* scr;
    CK(cudaMalloc(&scr, head_scratch_bytes()));
    float* dh = kt::dev_upload(std::vector<float>(h.begin(), h.begin() + 32 * H));
    const int C = 6;
    for (int n : {1, 2, 4, 8, 16, 32}) {
        const kt::Timing t = kt::time_graph([&](cudaStream_t s) {
            for (int c = 0; c < C; ++c) CK(head(dW, XFmt::f32, dh, H, n, nullptr, 20, d.out(), scr, s, true));
        }, 5);
        us1.push_back(1000.0 * t.best_ms / C);
        std::printf("SPEED stage-1 head (BF16) N=%-2d k=20: %7.1f us/pass (median %7.1f)\n", n, us1.back(), 1000.0 * t.median_ms / C);
    }
    CK(cudaFree(dh));
    CK(cudaFree(scr));
}

double kl_softmax(const float* p_logits, const float* q_logits) {   // KL(p || q) over the full vocabulary
    double mp = -1e30, mq = -1e30;
    for (int v = 0; v < V; ++v) mp = std::max(mp, double(p_logits[v])), mq = std::max(mq, double(q_logits[v]));
    double sp = 0, sq = 0;
    for (int v = 0; v < V; ++v) sp += std::exp(p_logits[v] - mp), sq += std::exp(q_logits[v] - mq);
    const double lp = mp + std::log(sp), lq = mq + std::log(sq);
    double kl = 0;
    for (int v = 0; v < V; ++v) {
        const double a = p_logits[v] - lp, b = q_logits[v] - lq;
        kl += std::exp(a) * (a - b);
    }
    return kl;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "all";
    const int nscreen = argc > 2 ? std::atoi(argv[2]) : 10016;
    const bool do_check = mode == "all" || mode == "check", do_speed = mode == "all" || mode == "speed";
    std::vector<uint16_t> W;
    {
        const kt::Ckpt ck(FP4_REPO_DIR);
        const kt::Tensor& t = ck.find("lm_head.weight");
        W.resize(t.bytes / 2);
        ck.read_into(t, W.data());
    }
    uint16_t* dW = kt::dev_upload(W);
    const std::vector<double> real = read_npy_f64(kRealH, size_t(34) * H);
    std::printf("INFO real h rows of spec 07: %s\n", real.empty() ? "not found (random rows only)" : "34 loaded");
    const std::vector<float> hs = make_rows(std::max(nscreen, 128), real);

    // ---- before the conversion: stage-1 speed and reference logits of 64 rows ----
    std::vector<double> us1;
    if (do_speed) speed_stage1(dW, hs, us1);
    const int kRef = 64;
    std::vector<float> z1;
    if (do_check) z1 = stage1_logits(dW, hs, kRef);

    // ---- the approximate head's NVFP4 screen, from the BF16 head (before the conversion) ----
    ProdMatrix screen{};
    void* screen_buf = nullptr;
    if (mode == "approx") {
        CK(cudaMalloc(&screen_buf, draft_screen_bytes(0)));
        DraftModel tmp{};
        tmp.w.lm_head = dW;
        CK(draft_screen_build(tmp, screen_buf, nullptr, 0));
        screen = tmp.screen;
    }

    // ---- conversion in place ----
    float2* table;
    CK(cudaMalloc(&table, head2_table_bytes()));
    CK(head2_convert(dW, table, nullptr));
    CK(cudaDeviceSynchronize());
    const Head2 m{dW, table};
    void* scr;
    CK(cudaMalloc(&scr, head2_scratch_bytes()));
    std::printf("INFO head2 scratch %zu B, table %zu B\n", head2_scratch_bytes(), head2_table_bytes());

    if (do_check) {
        // A. conversion against the host reference, every row; weight error against BF16
        {
            const std::vector<uint8_t> planes = kt::dev_download(reinterpret_cast<const uint8_t*>(dW), size_t(V) * H * 2);
            const std::vector<float2> tab = kt::dev_download(table, V);
            std::atomic<long long> bad{0};
            std::vector<double> er(V), erel(V);
            kt::parallel_for(V / 16, [&](int T) {
                for (int r = 0; r < 16; ++r) {
                    const int v = T * 16 + r;
                    uint8_t hi[H], lo[H];
                    float2 sv;
                    head2_convert_row_host(&W[size_t(v) * H], hi, lo, &sv);
                    const uint8_t* ph = &planes[size_t(T) * kHead2TileBytes + r * 2048];
                    if (std::memcmp(hi, ph, H) || std::memcmp(lo, ph + 32768, H) || std::memcmp(&sv, &tab[v], 8)) ++bad;
                    double e = 0, n = 0;
                    for (int i = 0; i < H; ++i) {
                        const double w = kt::bf16_to_f(W[size_t(v) * H + i]);
                        const double q = double(sv.x) * (256.0 * (hi[i] - 128) + (lo[i] - 128));
                        e += (q - w) * (q - w), n += w * w;
                    }
                    er[v] = std::sqrt(e), erel[v] = std::sqrt(e / n);
                }
            });
            std::sort(er.begin(), er.end());
            std::sort(erel.begin(), erel.end());
            check(bad == 0, "conversion in place equals the host reference (planes and {s, e2}) in every one of %d rows "
                  "(%lld differ); weight error per row ||q - w||_2: median %.3g, max %.3g (relative median %.2g, max %.2g)",
                  V, bad.load(), er[V / 2], er[V - 1], erel[V / 2], erel[V - 1]);
        }
        Dev d, f;
        // B. logit error: two-plane full logits vs the BF16 head (64 rows) and vs float64 logits (34 real rows)
        {
            float* dh = kt::dev_upload(std::vector<float>(hs.begin(), hs.begin() + size_t(kRef) * H));
            std::vector<float> z2(size_t(kRef) * V);
            for (int j0 = 0; j0 < kRef; j0 += 32) {
                CK(head2_full(m, XFmt::f32, dh + size_t(j0) * H, H, 32, nullptr, 20, f.out(), scr, nullptr, false));
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(&z2[size_t(j0) * V], f.logits, size_t(32) * V * 4, cudaMemcpyDeviceToHost));
            }
            double mx = 0, mxreal = 0, klmax = 0, klsum = 0;
            int top1 = 0, top20 = 0;
            for (int j = 0; j < kRef; ++j) {
                const float* a = &z1[size_t(j) * V];
                const float* b = &z2[size_t(j) * V];
                for (int v = 0; v < V; ++v) {
                    mx = std::max(mx, double(std::fabs(a[v] - b[v])));
                    if (j < 34) mxreal = std::max(mxreal, double(std::fabs(a[v] - b[v])));
                }
                std::vector<int> ia(V), ib(V);
                for (int v = 0; v < V; ++v) ia[v] = ib[v] = v;
                auto ca = [&](int x, int y) { return a[x] > a[y] || (a[x] == a[y] && x < y); };
                auto cb = [&](int x, int y) { return b[x] > b[y] || (b[x] == b[y] && x < y); };
                std::partial_sort(ia.begin(), ia.begin() + 20, ia.end(), ca);
                std::partial_sort(ib.begin(), ib.begin() + 20, ib.end(), cb);
                top1 += ia[0] == ib[0];
                top20 += std::equal(ia.begin(), ia.begin() + 20, ib.begin());
                const double kl = kl_softmax(a, b);
                klmax = std::max(klmax, kl), klsum += kl;
            }
            std::printf("INFO two-plane vs BF16 head (h f16 vs bf16 at the product input), %d rows: max |dz| %.4g (34 real "
                        "rows %.4g), same argmax %d/%d, same ordered top-20 %d/%d, KL mean %.2e max %.2e nats\n",
                        kRef, mx, mxreal, top1, kRef, top20, kRef, klsum / kRef, klmax);
            check(top1 >= kRef - 1 && klmax < 1e-3, "two-plane head close to the BF16 head (argmax %d/%d, KL max %.2e)", top1,
                  kRef, klmax);
            const std::vector<double> z64 = real.empty() ? std::vector<double>() : read_npy_f64(kRealZ, size_t(34) * V);
            if (!z64.empty()) {
                double e1 = 0, e2 = 0;
                int t1 = 0, t2 = 0;
                for (int j = 0; j < 34; ++j) {
                    int a64 = 0;
                    for (int v = 0; v < V; ++v) {
                        const double r = z64[size_t(j) * V + v];
                        e1 = std::max(e1, std::fabs(z1[size_t(j) * V + v] - r));
                        e2 = std::max(e2, std::fabs(z2[size_t(j) * V + v] - r));
                        if (r > z64[size_t(j) * V + a64]) a64 = v;
                    }
                    int b1 = 0, b2 = 0;
                    for (int v = 1; v < V; ++v) {
                        if (z1[size_t(j) * V + v] > z1[size_t(j) * V + b1]) b1 = v;
                        if (z2[size_t(j) * V + v] > z2[size_t(j) * V + b2]) b2 = v;
                    }
                    t1 += b1 == a64, t2 += b2 == a64;
                }
                std::printf("INFO against float64 logits of the 34 real rows (spec 07 Z64): BF16 head max |dz| %.4g, argmax "
                            "%d/34; two-plane head max |dz| %.4g, argmax %d/34\n", e1, t1, e2, t2);
                check(e2 < 0.03, "two-plane logits within 0.03 of float64 on the 34 real rows (spec 07 7.2 proves 0.023 + "
                      "f16 input rounding): %.4g", e2);
            }
            CK(cudaFree(dh));
        }
        // C. head_screen: screened top-K == full two-plane top-K, K = 1, 20, 32, on nscreen rows
        {
            float* dh = kt::dev_upload(hs);
            const int Ks[3] = {1, 20, 32};
            std::vector<int> counts[3];
            int bad = 0, rows = 0, fall = 0, ovf[3] = {0, 0, 0};
            for (int j0 = 0, b = 0; j0 < nscreen; j0 += 32, ++b) {
                const int n = std::min(32, nscreen - j0), K = Ks[b % 3];
                CK(head2(m, XFmt::f32, dh + size_t(j0) * H, H, n, nullptr, K, nullptr, nullptr, d.out(), d.full, scr, nullptr, true));
                CK(cudaDeviceSynchronize());
                const Res rs = fetch(d, n, K);
                const std::vector<int> cnt = kt::dev_download(head2_debug_counts(scr), n);
                CK(head2_full(m, XFmt::f32, dh + size_t(j0) * H, H, n, nullptr, K, f.out(), scr, nullptr, true));
                CK(cudaDeviceSynchronize());
                const Res rf = fetch(f, n, K);
                for (int j = 0; j < n; ++j, ++rows) {
                    if (rs.full[j]) ++fall, ++ovf[b % 3];
                    else counts[b % 3].push_back(cnt[j]);
                    if (!same_top(rs, j, rf, j)) {
                        if (bad < 4)
                            std::printf("  row %d K %d: argmax %d vs %d, top0 %d vs %d, candidates %d\n", j0 + j, K, rs.argmax[j],
                                        rf.argmax[j], rs.top_id[size_t(j) * K], rf.top_id[size_t(j) * K], cnt[j]);
                        ++bad;
                    }
                }
            }
            check(bad == 0, "head_screen: %d rows (34 real, the rest derived or random), K = 1, 20, 32: screened top-K == full "
                  "two-plane top-K, ids and values bit for bit (%d rows differ; %d rows took the full pass)", rows, bad, fall);
            for (int i = 0; i < 3; ++i) {
                auto& c = counts[i];
                std::sort(c.begin(), c.end());
                if (c.empty()) continue;
                std::printf("INFO rescored ids per row, K = %d: median %d, p90 %d, p99 %d, max %d (%zu rows; %d overflowed "
                            "%d and ran the full pass)\n", Ks[i], c[c.size() / 2], c[c.size() * 9 / 10], c[c.size() * 99 / 100],
                            c.back(), c.size(), ovf[i], kHead2MaxCand);
            }
            // the real rows alone
            std::vector<int> cr;
            for (int K : {1, 20}) {
                CK(head2(m, XFmt::f32, dh, H, 32, nullptr, K, nullptr, nullptr, d.out(), d.full, scr, nullptr, true));
                CK(cudaDeviceSynchronize());
                std::vector<int> c = kt::dev_download(head2_debug_counts(scr), 32);
                std::sort(c.begin(), c.end());
                std::printf("INFO real rows 0-31, K = %d: rescored median %d, max %d (spec 07 7.2 int16 high plane: K=1 3/15, "
                            "K=20 123/432)\n", K, c[16], c[31]);
            }
            CK(cudaFree(dh));
        }
        // C2. per-row K (k_row): row j gets the top min(k, max(1, k_row[j])) of the full pass, the remaining ranks id -1
        {
            float* dh = kt::dev_upload(std::vector<float>(hs.begin() + 34 * H, hs.begin() + 66 * H));
            const int K = 20;
            std::vector<int> kr(32);
            for (int j = 0; j < 32; ++j) kr[j] = (j * 7) % 26 - 3;   // -3 .. 22: below 1 and above k included
            int* dkr = kt::dev_upload(kr);
            CK(head2(m, XFmt::f32, dh, H, 32, nullptr, K, dkr, nullptr, d.out(), d.full, scr, nullptr, true));
            CK(cudaDeviceSynchronize());
            const Res rs = fetch(d, 32, K);
            CK(head2_full(m, XFmt::f32, dh, H, 32, nullptr, K, f.out(), scr, nullptr, true));
            CK(cudaDeviceSynchronize());
            const Res rf = fetch(f, 32, K);
            int bad = 0;
            for (int j = 0; j < 32; ++j) {
                const int kj = std::max(1, std::min(K, kr[j]));
                const size_t o = size_t(j) * K;
                bad += rs.argmax[j] != rf.argmax[j] || std::memcmp(&rs.top_id[o], &rf.top_id[o], kj * 4) != 0 ||
                       std::memcmp(&rs.top_logit[o], &rf.top_logit[o], kj * 4) != 0;
                if (!rs.full[j])
                    for (int r = kj; r < K; ++r) bad += rs.top_id[o + r] != -1;
            }
            check(bad == 0, "per-row K (k_row -3..22, k = 20): each row's top-K_j equals the full pass, ranks past K_j are -1 "
                  "(%d differ)", bad);
            CK(cudaFree(dh));
            CK(cudaFree(dkr));
        }
        // D. special rows: h = 0 (every logit 0: every id ties, the candidate set overflows -> full pass), constant rows,
        //    and rows flagged full_rows: equal to head2_full including lse and log-probabilities
        {
            std::vector<float> hx(hs.begin(), hs.begin() + 32 * H);
            std::fill(hx.begin() + 3 * H, hx.begin() + 4 * H, 0.f);
            std::fill(hx.begin() + 7 * H, hx.begin() + 8 * H, 1.f);
            float* dh = kt::dev_upload(hx);
            std::vector<int> fr(32, 0);
            fr[5] = fr[20] = fr[31] = 1;
            int* dfr = kt::dev_upload(fr);
            const int K = 20;
            CK(head2(m, XFmt::f32, dh, H, 32, nullptr, K, nullptr, dfr, d.out(), d.full, scr, nullptr, true));
            CK(cudaDeviceSynchronize());
            const Res rs = fetch(d, 32, K, true);
            CK(head2_full(m, XFmt::f32, dh, H, 32, nullptr, K, f.out(), scr, nullptr, true));
            CK(cudaDeviceSynchronize());
            const Res rf = fetch(f, 32, K, true);
            int bad = 0, fullbad = 0;
            for (int j = 0; j < 32; ++j) {
                bad += !same_top(rs, j, rf, j);
                if (rs.full[j])
                    fullbad += std::memcmp(&rs.lse[j], &rf.lse[j], 4) != 0 ||
                               std::memcmp(&rs.top_lp[size_t(j) * K], &rf.top_lp[size_t(j) * K], K * 4) != 0 ||
                               std::memcmp(&rs.logits[size_t(j) * V], &rf.logits[size_t(j) * V], size_t(V) * 4) != 0;
            }
            const bool flags = rs.full[3] && rs.full[5] && rs.full[20] && rs.full[31];
            int nfull = 0;
            for (int j = 0; j < 32; ++j) nfull += rs.full[j];
            check(bad == 0 && fullbad == 0 && flags,
                  "fallback: zero row (all ids tie) overflows to the full pass, rows 5, 20, 31 flagged full: top-K equal to the "
                  "full pass (%d differ), full rows' logits, lse and log-probabilities bit-identical (%d differ); %d rows full",
                  bad, fullbad, nfull);
            CK(cudaFree(dh));
            CK(cudaFree(dfr));
        }
        // E. rows identical to the row alone: n = 1, 5, 32 permuted, f32 and bf16 inputs, n_live
        {
            const int K = 20;
            std::vector<float> h32(hs.begin() + 34 * H, hs.begin() + 66 * H);
            float* dh = kt::dev_upload(h32);
            std::vector<Res> one(32);
            for (int j = 0; j < 32; ++j) {
                CK(head2(m, XFmt::f32, dh + size_t(j) * H, H, 1, nullptr, K, nullptr, nullptr, d.out(), d.full, scr, nullptr, true));
                CK(cudaDeviceSynchronize());
                one[j] = fetch(d, 1, K);
            }
            std::vector<int> perm(32);
            for (int i = 0; i < 32; ++i) perm[i] = i;
            kt::Rng rg{5};
            for (int i = 31; i > 0; --i) std::swap(perm[i], perm[rg.below(i + 1)]);
            std::vector<float> hp(32 * H);
            for (int i = 0; i < 32; ++i) std::memcpy(&hp[size_t(i) * H], &h32[size_t(perm[i]) * H], H * 4);
            float* dp = kt::dev_upload(hp);
            int* nl = kt::dev_upload(std::vector<int>{13});
            int bad = 0, cases = 0;
            CK(head2(m, XFmt::f32, dh, H, 5, nullptr, K, nullptr, nullptr, d.out(), d.full, scr, nullptr, true));
            CK(cudaDeviceSynchronize());
            Res r = fetch(d, 5, K);
            for (int i = 0; i < 5; ++i, ++cases) bad += !same_top(r, i, one[i], 0);
            CK(head2(m, XFmt::f32, dp, H, 32, nullptr, K, nullptr, nullptr, d.out(), d.full, scr, nullptr, true));
            CK(cudaDeviceSynchronize());
            r = fetch(d, 32, K);
            for (int i = 0; i < 32; ++i, ++cases) bad += !same_top(r, i, one[perm[i]], 0);
            CK(head2(m, XFmt::f32, dp, H, 32, nl, K, nullptr, nullptr, d.out(), d.full, scr, nullptr, true));
            CK(cudaDeviceSynchronize());
            r = fetch(d, 13, K);
            for (int i = 0; i < 13; ++i, ++cases) bad += !same_top(r, i, one[perm[i]], 0);
            // bf16 rows equal f32 rows holding the same (bf16) values
            std::vector<uint16_t> hb(32 * H);
            std::vector<float> hbf(32 * H);
            for (size_t i = 0; i < hb.size(); ++i) hb[i] = kt::f_to_bf16(h32[i]), hbf[i] = kt::bf16_to_f(hb[i]);
            uint16_t* db = kt::dev_upload(hb);
            float* dbf = kt::dev_upload(hbf);
            CK(head2(m, XFmt::x16, db, H, 32, nullptr, K, nullptr, nullptr, d.out(), d.full, scr, nullptr, true));
            CK(cudaDeviceSynchronize());
            const Res rb = fetch(d, 32, K);
            CK(head2(m, XFmt::f32, dbf, H, 32, nullptr, K, nullptr, nullptr, d.out(), d.full, scr, nullptr, true));
            CK(cudaDeviceSynchronize());
            const Res rbf = fetch(d, 32, K);
            for (int i = 0; i < 32; ++i, ++cases) bad += !same_top(rb, i, rbf, i);
            check(bad == 0, "rows identical to the row alone (n = 5, 32 permuted, n_live 13 of 32) and bf16 rows equal to "
                  "f32 rows of the same values: %d of %d rows differ", bad, cases);
            // F. a PDL graph of two calls sharing the scratch equals plain launches
            Dev d2;
            kt::run_graph_once([&](cudaStream_t s) {
                CK(head2(m, XFmt::f32, dh, H, 5, nullptr, K, nullptr, nullptr, d.out(), d.full, scr, s, true));
                CK(head2(m, XFmt::f32, dp, H, 32, nullptr, K, nullptr, nullptr, d2.out(), d2.full, scr, s, true));
            });
            const Res ga = fetch(d, 5, K), gb = fetch(d2, 32, K);
            int gbad = 0;
            for (int i = 0; i < 5; ++i) gbad += !same_top(ga, i, one[i], 0);
            for (int i = 0; i < 32; ++i) gbad += !same_top(gb, i, one[perm[i]], 0);
            check(gbad == 0, "PDL graph of two head2 calls sharing the scratch equals plain launches (%d rows differ)", gbad);
            // G. rescoring of given ids equals the full logits; the drafter's high-plane top-16 against the exact top-16
            CK(head2_full(m, XFmt::f32, dh, H, 32, nullptr, 16, f.out(), scr, nullptr, true));
            CK(cudaDeviceSynchronize());
            const Res rf = fetch(f, 32, 16, true);
            std::vector<int> ids(32 * 64);
            kt::Rng ri{11};
            for (int j = 0; j < 32; ++j)
                for (int i = 0; i < 64; ++i) ids[j * 64 + i] = i < 16 ? rf.top_id[j * 16 + i] : ri.below(V);
            int* di = kt::dev_upload(ids);
            float* dz;
            CK(cudaMalloc(&dz, 32 * 64 * 4));
            CK(head2_rescore_ids(m, XFmt::f32, dh, H, 32, nullptr, di, 64, dz, scr, nullptr, true));
            CK(cudaDeviceSynchronize());
            const std::vector<float> zz = kt::dev_download(dz, 32 * 64);
            int rbad = 0;
            for (int j = 0; j < 32; ++j)
                for (int i = 0; i < 64; ++i) rbad += std::memcmp(&zz[j * 64 + i], &rf.logits[size_t(j) * V + ids[j * 64 + i]], 4) != 0;
            check(rbad == 0, "head2_rescore_ids: 32 rows x 64 ids equal the full pass's logits bit for bit (%d differ)", rbad);
            CK(head2_scores(m, XFmt::f32, dh, H, 32, nullptr, d.logits, V, scr, nullptr, true));
            CK(head_select(32, nullptr, 16, d.out(), static_cast<char*>(scr) + (head2_scratch_bytes() - head_scratch_bytes()),
                           nullptr, true));
            CK(cudaDeviceSynchronize());
            const Res rd = fetch(d, 32, 16);
            int inter = 0, first = 0;
            for (int j = 0; j < 32; ++j) {
                first += rd.top_id[j * 16] == rf.top_id[j * 16];
                for (int a = 0; a < 16; ++a)
                    for (int b = 0; b < 16; ++b) inter += rd.top_id[j * 16 + a] == rf.top_id[j * 16 + b];
            }
            std::printf("INFO drafter candidates from the high plane alone (head2_scores + head_select k = 16) vs the exact "
                        "top-16: %.1f%% of ids shared, same first id in %d/32 rows\n", 100.0 * inter / (32 * 16), first);
            CK(cudaFree(di));
            CK(cudaFree(dz));
            CK(cudaFree(dh));
            CK(cudaFree(dp));
            CK(cudaFree(nl));
            CK(cudaFree(db));
            CK(cudaFree(dbf));
        }
    }

    if (mode == "approx") {
        std::vector<float> ha = hs;
        int na = nscreen;
        if (argc > 3) {   // real rows from a file (gate_run NIBBLER_DUMP_H): every (total / nscreen)-th
            FILE* fh = std::fopen(argv[3], "rb");
            if (!fh) return std::printf("FAIL cannot open %s\n", argv[3]), 1;
            std::fseek(fh, 0, SEEK_END);
#ifdef _MSC_VER
            const long long total = _ftelli64(fh) / (4LL * H);
#else   // glibc: ftello and fseeko with their 64-bit off_t
            const long long total = ftello(fh) / (4LL * H);
#endif
            const long long stride = std::max(1LL, total / nscreen);
            na = int(std::min<long long>(nscreen, total));
            ha.assign(size_t(na) * H, 0.f);
            for (int i = 0; i < na; ++i) {
#ifdef _MSC_VER
                _fseeki64(fh, (long long)i * stride * H * 4, SEEK_SET);
#else
                fseeko(fh, (off_t)i * stride * H * 4, SEEK_SET);
#endif
                if (std::fread(&ha[size_t(i) * H], 4, H, fh) != size_t(H)) return std::printf("FAIL short read\n"), 1;
            }
            std::fclose(fh);
            std::printf("INFO %d real rows of %s (every %lld-th of %lld)\n", na, argv[3], stride, total);
        } else {
            std::printf("INFO %d rows of make_rows (34 real of spec 07, the rest derived or random)\n", na);
        }
        float* dh = kt::dev_upload(ha);
        Dev d, f, e;
        for (int C : {32, 64, 128}) {
            Head2 ma = m;
            ma.screen = screen, ma.approx = C;
            const int Ks[3] = {1, 20, 32};
            int bad = 0, maskbad = 0, rows = 0, fall = 0, diff[3] = {0, 0, 0}, argdiff = 0, nrow[3] = {0, 0, 0};
            std::vector<int> fin;
            for (int j0 = 0, b = 0; j0 < na; j0 += 32, ++b) {
                const int n = std::min(32, na - j0), K = Ks[b % 3];
                CK(head2(ma, XFmt::f32, dh + size_t(j0) * H, H, n, nullptr, K, nullptr, nullptr, d.out(), d.full, scr, nullptr, true));
                CK(cudaDeviceSynchronize());
                const Res rs = fetch(d, n, K);
                CK(head2_full(ma, XFmt::f32, dh + size_t(j0) * H, H, n, nullptr, K, f.out(), scr, nullptr, true));
                CK(cudaDeviceSynchronize());
                const Res rf = fetch(f, n, K, true);
                CK(head2_full(m, XFmt::f32, dh + size_t(j0) * H, H, n, nullptr, K, e.out(), scr, nullptr, true));
                CK(cudaDeviceSynchronize());
                const Res re = fetch(e, n, K, true);
                for (int j = 0; j < n; ++j, ++rows) {
                    fall += rs.full[j];
                    if (!same_top(rs, j, rf, j)) {
                        if (bad < 4)
                            std::printf("  C %d row %d K %d: argmax %d vs %d, top0 %d vs %d\n", C, j0 + j, K, rs.argmax[j], rf.argmax[j],
                                        rs.top_id[size_t(j) * K], rf.top_id[size_t(j) * K]);
                        ++bad;
                    }
                    int nf = 0;
                    for (int v = 0; v < V; ++v) {
                        const float a = rf.logits[size_t(j) * V + v];
                        if (a == -INFINITY) continue;
                        ++nf;
                        maskbad += std::memcmp(&a, &re.logits[size_t(j) * V + v], 4) != 0;
                    }
                    fin.push_back(nf);
                    ++nrow[b % 3];
                    argdiff += rf.argmax[j] != re.argmax[j];
                    diff[b % 3] += std::memcmp(&rf.top_id[size_t(j) * K], &re.top_id[size_t(j) * K], K * 4) != 0;
                }
            }
            std::sort(fin.begin(), fin.end());
            check(bad == 0 && maskbad == 0 && fin.front() >= C,
                  "approx C = %d, %d rows, K = 1, 20, 32: screened == full (masked) bit for bit (%d differ, %d took the full "
                  "pass); kept logits == the exact full pass (%d differ); kept ids per row min %d median %d max %d", C, rows, bad,
                  fall, maskbad, fin.front(), fin[fin.size() / 2], fin.back());
            std::printf("INFO approx C = %d against the exact head: argmax differs in %d of %d rows; top-K ids differ in %d of %d "
                        "(K = 1), %d of %d (K = 20), %d of %d (K = 32)\n", C, argdiff, rows, diff[0], nrow[0], diff[1], nrow[1],
                        diff[2], nrow[2]);
        }
        {   // rows identical to the row alone (C = 128, K = 20): 32 rows at once, n_live 13 of 32, against n = 1
            Head2 ma = m;
            ma.screen = screen, ma.approx = 128;
            const int K = 20;
            int* nl;
            CK(cudaMalloc(&nl, 4));
            const int thirteen = 13;
            CK(cudaMemcpy(nl, &thirteen, 4, cudaMemcpyHostToDevice));
            CK(head2(ma, XFmt::f32, dh, H, 32, nullptr, K, nullptr, nullptr, d.out(), d.full, scr, nullptr, true));
            CK(cudaDeviceSynchronize());
            const Res r32 = fetch(d, 32, K);
            CK(head2(ma, XFmt::f32, dh, H, 32, nl, K, nullptr, nullptr, d.out(), d.full, scr, nullptr, true));
            CK(cudaDeviceSynchronize());
            const Res r13 = fetch(d, 13, K);
            int ibad = 0;
            for (int j = 0; j < 32; ++j) {
                CK(head2(ma, XFmt::f32, dh + size_t(j) * H, H, 1, nullptr, K, nullptr, nullptr, d.out(), d.full, scr, nullptr, true));
                CK(cudaDeviceSynchronize());
                const Res r1 = fetch(d, 1, K);
                ibad += !same_top(r32, j, r1, 0);
                if (j < 13) ibad += !same_top(r13, j, r1, 0);
            }
            check(ibad == 0, "approx C = 128: rows of n = 32 and n_live 13 of 32 equal the row alone (%d differ)", ibad);
            CK(cudaFree(nl));
        }
        {   // speed: head2 exact vs approx, N = 1..32, k = 20 and 1
            const int Cn = 6;
            for (int n : {1, 2, 4, 8, 16, 32}) {
                double us[2][2];
                for (int a = 0; a < 2; ++a) {
                    Head2 ma = m;
                    if (a) ma.screen = screen, ma.approx = 128;
                    int c = 0;
                    for (int K : {20, 1}) {
                        const kt::Timing t = kt::time_graph([&](cudaStream_t s) {
                            for (int q = 0; q < Cn; ++q)
                                CK(head2(ma, XFmt::f32, dh, H, n, nullptr, K, nullptr, nullptr, d.out(), d.full, scr, s, true));
                        }, 5);
                        us[a][c++] = 1000.0 * t.best_ms / Cn;
                    }
                }
                std::printf("SPEED N=%-2d head2 exact k=20 %7.1f us, k=1 %7.1f | approx C=128 k=20 %7.1f, k=1 %7.1f | saved %6.1f / %6.1f\n",
                            n, us[0][0], us[0][1], us[1][0], us[1][1], us[0][0] - us[1][0], us[0][1] - us[1][1]);
                std::fflush(stdout);
            }
        }
        CK(cudaFree(dh));
        CK(cudaFree(screen_buf));
    }
    if (mode == "prof") {   // for Nsight Systems: a graph of head2 calls, N = 1 and 32, k = 20
        Dev d;
        float* dh = kt::dev_upload(std::vector<float>(hs.begin() + 34 * H, hs.begin() + 66 * H));
        for (int n : {1, 32})
            kt::time_graph([&](cudaStream_t s) {
                for (int q = 0; q < 3; ++q) CK(head2(m, XFmt::f32, dh, H, n, nullptr, 20, nullptr, nullptr, d.out(), d.full, scr, s, true));
            }, 2);
        CK(cudaFree(dh));
    }
    if (mode == "sweep") {   // pass-1 launch shapes
        Dev d;
        float* dh = kt::dev_upload(std::vector<float>(hs.begin() + 34 * H, hs.begin() + 66 * H));
        const int shapes[][3] = {{1, 2, 8}, {1, 4, 8}, {1, 8, 8}, {2, 2, 8}, {1, 2, 16}, {1, 4, 16}, {2, 4, 16}};
        for (const auto& sh : shapes)
            for (int n : {1, 8, 32}) {
                g_head2_p1_ctas = sh[0], g_head2_p1_warps = sh[1], g_head2_p1_g = sh[2];
                const kt::Timing t = kt::time_graph([&](cudaStream_t s) {
                    for (int q = 0; q < 6; ++q) CK(head2_scores(m, XFmt::f32, dh, H, n, nullptr, d.logits, V, scr, s, true));
                }, 5);
                std::printf("SWEEP pass 1 ctas/SM %d warps %d G %2d N=%-2d: %7.1f us (%5.1f GB/s)\n", sh[0], sh[1], sh[2], n,
                            1000.0 * t.best_ms / 6, double(V) * H / (t.best_ms / 6 * 1e6));
            }
        g_head2_p1_ctas = -1, g_head2_p1_warps = 4, g_head2_p1_g = 8;
        CK(cudaFree(dh));
    }
    if (do_speed) {
        Dev d;
        float* dh = kt::dev_upload(std::vector<float>(hs.begin() + 34 * H, hs.begin() + 66 * H));
        const int C = 6;
        const double b1 = double(V) * H, b2 = 2.0 * V * H;
        const int ns[6] = {1, 2, 4, 8, 16, 32};
        for (int i = 0; i < 6; ++i) {
            const int n = ns[i];
            double us[4];
            int c = 0;
            for (int K : {20, 1}) {
                const kt::Timing t = kt::time_graph([&](cudaStream_t s) {
                    for (int q = 0; q < C; ++q) CK(head2(m, XFmt::f32, dh, H, n, nullptr, K, nullptr, nullptr, d.out(), d.full, scr, s, true));
                }, 5);
                us[c++] = 1000.0 * t.best_ms / C;
            }
            {
                const kt::Timing t = kt::time_graph([&](cudaStream_t s) {
                    for (int q = 0; q < C; ++q) CK(head2_scores(m, XFmt::f32, dh, H, n, nullptr, d.logits, V, scr, s, true));
                }, 5);
                us[c++] = 1000.0 * t.best_ms / C;
            }
            {
                const kt::Timing t = kt::time_graph([&](cudaStream_t s) {
                    for (int q = 0; q < C; ++q) CK(head2_full(m, XFmt::f32, dh, H, n, nullptr, 20, d.out(), scr, s, true));
                }, 5);
                us[c++] = 1000.0 * t.best_ms / C;
            }
            std::printf("SPEED head2 N=%-2d: k=20 %7.1f us/pass, k=1 %7.1f; pass 1 alone %7.1f (%5.1f GB/s); full two-plane %7.1f "
                        "(%5.1f GB/s)%s\n", n, us[0], us[1], us[2], b1 / (us[2] * 1e3), us[3], b2 / (us[3] * 1e3),
                        us1.empty() ? "" : "");
            if (!us1.empty())
                std::printf("SPEED   vs stage-1 head %7.1f us: saved %7.1f us per pass (k=20), %7.1f (k=1)\n", us1[i],
                            us1[i] - us[0], us1[i] - us[1]);
            std::fflush(stdout);
        }
        CK(cudaFree(dh));
    }
    CK(cudaFree(scr));
    CK(cudaFree(table));
    CK(cudaFree(dW));
    std::printf("%s\n", g_fail ? "FAILED" : "all checks ok");
    return g_fail;
}
