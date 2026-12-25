// prod_tests.cu - proves fp4_kern_prod before it is timed: real checkpoint matrices of every product shape of the
// model (BF16 and NVFP4, subnormal scales included) against a CPU sum in double; row r of an n-row product equal
// bit for bit to the 1-row product for n = 1..32, any companions, any launch shape and both activation forms
// (design A1); a PDL chain inside a graph equal to plain launches; then GB/s against the byte model and the read
// ceiling. Exit 1 on any mismatch.
//   kern_prod_tests              correctness + speed lines
//   kern_prod_tests speed        speed lines only
//   kern_prod_tests flash [N,..]                         the Flash trunk's matrices, a decode step added up
//   kern_prod_tests sweep <bf16|nvfp4> <M> <K> <N,N,..>   launch-shape sweep for one shape
//   kern_prod_tests rows [nmax]   many-row (tile) products equal to the decode product, bit for bit
//   kern_prod_tests tiles [N,N,..] [shape]   many-row speed in TFLOPS
//   kern_prod_tests occ [N,..] [rounds] [tags]   1..32 rows: launch shapes and CTAs per SM against one CTA per SM
//   kern_prod_tests a4 [nmax]     A4 rows (prod_a4_quantize, prod_a4_rows) against the CPU, shapes, row identity
//   kern_prod_tests a4speed [N] [shapes] [names]   Nano's block linears at N rows: K3 x f16, A4 (tile shapes, e.g.
//                                 0,5), int8 rows / groups; names: only those matrices (e.g. "GDP in,DSA wo")
#include "src/kern/prod/k8.h"
#include "src/kern/prod/prod.h"
#include "tests/kern/prod/kt.h"

using namespace fp4::kern;

namespace {

int g_fail = 0;
XFmt g_xf = XFmt::f32;   // activation form of the speed and sweep runs
const int kNs[] = {1, 2, 3, 4, 5, 8, 11, 16, 32};

struct Mat {
    std::string name;
    WFmt fmt = WFmt::bf16;
    int M = 0, K = 0;
    std::vector<uint16_t> w16;               // BF16 [M][K]
    std::vector<uint8_t> codes, scales;      // NVFP4 as stored
    float scale2 = 1.f;
    ProdMatrix dev;
    std::vector<void*> allocs;

    double w(int r, int k) const {
        if (fmt == WFmt::bf16) return kt::bf16_to_f(w16[static_cast<size_t>(r) * K + k]);
        const int nib = (codes[static_cast<size_t>(r) * K / 2 + k / 2] >> (4 * (k & 1))) & 15;
        return kt::e2m1(nib) * kt::e4m3(scales[static_cast<size_t>(r) * K / 16 + k / 16]) * scale2;
    }
    void upload(int chains) {
        dev.fmt = fmt, dev.M = M, dev.K = K, dev.chains = chains, dev.scale2 = scale2;
        if (fmt == WFmt::bf16) {
            void* p = kt::dev_upload(w16);
            dev.w = p;
            allocs.push_back(p);
        } else {
            std::vector<uint8_t> cf(codes.size()), sf(scales.size());
            prod_nvfp4_layout(codes.data(), scales.data(), M, K, cf.data(), sf.data());
            void* a = kt::dev_upload(cf);
            void* b = kt::dev_upload(sf);
            dev.w = a, dev.s = b;
            allocs.push_back(a), allocs.push_back(b);
        }
    }
    void release() {
        for (void* p : allocs) CK(cudaFree(p));
        allocs.clear();
    }
};

Mat bf16_real(const kt::Ckpt& ck, const std::string& name, int M, int K) {
    Mat m;
    m.name = name.substr(name.find("layers."));
    m.fmt = WFmt::bf16, m.M = M, m.K = K;
    const std::vector<uint8_t> b = ck.read(name);
    m.w16.resize(static_cast<size_t>(M) * K);
    std::memcpy(m.w16.data(), b.data(), b.size());
    return m;
}

Mat nvfp4_real(const kt::Ckpt& ck, const std::string& p, const std::vector<std::string>& parts, int M, int K) {
    Mat m;
    m.name = p.substr(p.find("layers.")) + (parts.size() > 1 ? "gate+up" : parts[0]);
    m.fmt = WFmt::nvfp4, m.M = M, m.K = K;
    for (const std::string& part : parts) {
        const std::vector<uint8_t> c = ck.read(p + part + ".weight"), s = ck.read(p + part + ".weight_scale");
        m.codes.insert(m.codes.end(), c.begin(), c.end());
        m.scales.insert(m.scales.end(), s.begin(), s.end());
        const float s2 = ck.scalar_f32(p + part + ".weight_scale_2");
        if (part != parts[0] && s2 != m.scale2) {
            std::printf("FAIL %s: gate and up weight_scale_2 differ\n", m.name.c_str());
            g_fail = 1;
        }
        m.scale2 = s2;
    }
    return m;
}

Mat synth(WFmt fmt, int M, int K, uint64_t seed) {
    Mat m;
    char nm[64];
    std::snprintf(nm, sizeof nm, "synthetic %s %dx%d", fmt == WFmt::bf16 ? "bf16" : "nvfp4", M, K);
    m.name = nm, m.fmt = fmt, m.M = M, m.K = K;
    kt::Rng r{seed};
    if (fmt == WFmt::bf16) {
        m.w16.resize(static_cast<size_t>(M) * K);
        for (auto& w : m.w16) {
            const uint64_t v = r.next();   // sign, exponent 2^-8 .. 2^-1, 7 random mantissa bits
            w = static_cast<uint16_t>(((v >> 63) << 15) | ((119 + (v >> 20) % 8) << 7) | (v & 127));
        }
    } else {
        m.codes.resize(static_cast<size_t>(M) * K / 2);
        m.scales.resize(static_cast<size_t>(M) * K / 16);
        for (auto& c : m.codes) c = static_cast<uint8_t>(r.next() >> 40);
        for (auto& s : m.scales) s = static_cast<uint8_t>(1 + (r.next() >> 33) % 126);
        m.scale2 = 1.7e-3f;
    }
    return m;
}

// Rows checked against the CPU: all when the matrix has at most 64 tiles, else the first and last 4 tiles and 56
// random ones (every row of a tile, so both halves g and g + 8 of every lane are covered).
std::vector<int> check_rows(int M, uint64_t seed) {
    const int T = (M + 15) / 16;
    std::vector<int> tiles;
    if (T <= 64)
        for (int t = 0; t < T; ++t) tiles.push_back(t);
    else {
        kt::Rng r{seed};
        for (int t = 0; t < 4; ++t) tiles.push_back(t), tiles.push_back(T - 1 - t);
        for (int i = 0; i < 56; ++i) tiles.push_back(4 + r.below(T - 8));
    }
    std::vector<int> rows;
    for (int t : tiles)
        for (int i = 0; i < 16 && 16 * t + i < M; ++i) rows.push_back(16 * t + i);
    return rows;
}

struct Acts {
    std::vector<float> x;       // f32 [32][K]
    std::vector<uint16_t> x16;  // rounded to bf16 or f16 for the matrix
    std::vector<double> xr;     // the rounded values
};
Acts make_acts(const Mat& m, uint64_t seed) {
    Acts a;
    const size_t n = static_cast<size_t>(32) * m.K;
    a.x.resize(n), a.x16.resize(n), a.xr.resize(n);
    kt::Rng r{seed};
    for (size_t i = 0; i < n; ++i) {
        a.x[i] = static_cast<float>(r.gauss() * 1.3);
        a.x16[i] = m.fmt == WFmt::bf16 ? kt::f_to_bf16(a.x[i]) : kt::f_to_f16(a.x[i]);
        a.xr[i] = m.fmt == WFmt::bf16 ? kt::bf16_to_f(a.x16[i]) : kt::f16_to_f(a.x16[i]);
    }
    return a;
}

bool same_bits(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * 4) == 0; }

// One matrix: CPU check for every n, row identity against 1-row runs, launch shapes, x16 form, n_live.
void check_matrix(Mat& m, uint64_t seed, int chains_set = 0) {
    const int chains = chains_set ? chains_set : prod_chains(m.fmt, m.M, m.K);
    m.upload(chains);
    const Acts ac = make_acts(m, seed);
    const std::vector<int> rows = check_rows(m.M, seed + 1);
    const int R = static_cast<int>(rows.size());
    std::vector<double> ref(static_cast<size_t>(R) * 32), sab(ref.size());
    kt::parallel_for(R, [&](int i) {
        std::vector<double> wr(m.K);
        for (int k = 0; k < m.K; ++k) wr[k] = m.w(rows[i], k);
        for (int n = 0; n < 32; ++n) {
            double s = 0, sa = 0;
            const double* xr = ac.xr.data() + static_cast<size_t>(n) * m.K;
            for (int k = 0; k < m.K; ++k) {
                const double p = wr[k] * xr[k];
                s += p, sa += std::fabs(p);
            }
            ref[static_cast<size_t>(i) * 32 + n] = s, sab[static_cast<size_t>(i) * 32 + n] = sa;
        }
    });
    float *x, *x16, *y, *y1;
    const size_t ysz = static_cast<size_t>(32) * m.M;
    CK(cudaMalloc(&x, ac.x.size() * 4));
    CK(cudaMalloc(&x16, ac.x16.size() * 2));
    CK(cudaMalloc(&y, ysz * 4));
    CK(cudaMalloc(&y1, ysz * 4));
    CK(cudaMemcpy(x, ac.x.data(), ac.x.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(x16, ac.x16.data(), ac.x16.size() * 2, cudaMemcpyHostToDevice));
    // 1-row products of all 32 rows, each alone
    for (int n = 0; n < 32; ++n)
        CK(prod(m.dev, XFmt::f32, x + static_cast<size_t>(n) * m.K, m.K, y1 + static_cast<size_t>(n) * m.M, m.M, 1,
                nullptr, nullptr, false));
    CK(cudaDeviceSynchronize());
    const std::vector<float> h1 = kt::dev_download(y1, ysz);
    // CPU bound: 2 x 2^-24 of sum|p| per chained truncating mma (lab/mma), plus the tree's additions and slack.
    const double tol = 2.0 * (m.K / 16.0 + 8 + chains) / 16777216.0;
    double mx = 0;
    int bad = 0, nonid = 0, checked = 0;
    for (int i = 0; i < R; ++i)
        for (int n = 0; n < 32; ++n) {
            const double v = h1[static_cast<size_t>(n) * m.M + rows[i]];
            const double e = std::fabs(v - ref[static_cast<size_t>(i) * 32 + n]) / (sab[static_cast<size_t>(i) * 32 + n] + 1e-30);
            mx = std::max(mx, e);
            ++checked;
            if (!(e <= tol)) {
                if (bad < 3)
                    std::printf("  mismatch %s row %d x%d: gpu %.9g cpu %.9g\n", m.name.c_str(), rows[i], n, v,
                                ref[static_cast<size_t>(i) * 32 + n]);
                ++bad;
            }
        }
    // n-row products: row n equal to its 1-row product, bit for bit (every output row of the matrix)
    std::vector<float> hy(ysz);
    for (int N : kNs) {
        CK(cudaMemset(y, 0xFF, ysz * 4));
        CK(prod(m.dev, XFmt::f32, x, m.K, y, m.M, N, nullptr, nullptr, false));
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(hy.data(), y, ysz * 4, cudaMemcpyDeviceToHost));
        if (!same_bits(hy.data(), h1.data(), static_cast<size_t>(N) * m.M)) {
            if (nonid < 3) std::printf("  %s: n = %d rows differ from 1-row products\n", m.name.c_str(), N);
            ++nonid;
        }
    }
    // other companions: 32 rows in a random order
    {
        std::vector<int> perm(32);
        for (int i = 0; i < 32; ++i) perm[i] = i;
        kt::Rng r{seed + 7};
        for (int i = 31; i > 0; --i) std::swap(perm[i], perm[r.below(i + 1)]);
        std::vector<float> xp(ac.x.size());
        for (int i = 0; i < 32; ++i)
            std::memcpy(&xp[static_cast<size_t>(i) * m.K], &ac.x[static_cast<size_t>(perm[i]) * m.K], m.K * 4);
        float* xpd = kt::dev_upload(xp);
        CK(prod(m.dev, XFmt::f32, xpd, m.K, y, m.M, 32, nullptr, nullptr, false));
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(hy.data(), y, ysz * 4, cudaMemcpyDeviceToHost));
        for (int i = 0; i < 32; ++i)
            if (!same_bits(&hy[static_cast<size_t>(i) * m.M], &h1[static_cast<size_t>(perm[i]) * m.M], m.M)) {
                if (nonid < 3) std::printf("  %s: permuted row %d differs\n", m.name.c_str(), i);
                ++nonid;
            }
        CK(cudaFree(xpd));
    }
    // 16-bit activations: the same bits as f32 rows rounded inside
    for (int N : {1, 8, 32}) {
        CK(prod(m.dev, XFmt::x16, x16, m.K, y, m.M, N, nullptr, nullptr, false));
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(hy.data(), y, ysz * 4, cudaMemcpyDeviceToHost));
        if (!same_bits(hy.data(), h1.data(), static_cast<size_t>(N) * m.M)) {
            if (nonid < 3) std::printf("  %s: x16 form differs at n = %d\n", m.name.c_str(), N);
            ++nonid;
        }
    }
    // every valid launch shape gives the same bits
    int shapes = 0;
    for (int N : {1, 11, 32})
        for (int G : m.fmt == WFmt::bf16 ? std::vector<int>{1, 2} : std::vector<int>{4, 8})
            for (int grp : {1, 2, 4, 8})
                for (int ctas : {0, 7, 48}) {
                    if (chains * grp > 8 || (m.K / 64 / chains) % G) continue;
                    ProdLaunch L{grp, ctas, G};
                    CK(cudaMemset(y, 0xFF, ysz * 4));
                    CK(prod(m.dev, XFmt::f32, x, m.K, y, m.M, N, nullptr, nullptr, false, L));
                    CK(cudaDeviceSynchronize());
                    CK(cudaMemcpy(hy.data(), y, ysz * 4, cudaMemcpyDeviceToHost));
                    ++shapes;
                    if (!same_bits(hy.data(), h1.data(), static_cast<size_t>(N) * m.M)) {
                        if (nonid < 3) std::printf("  %s: launch g%d c%d G%d n = %d differs\n", m.name.c_str(), grp, ctas, G, N);
                        ++nonid;
                    }
                }
    // NVFP4: the activations staged per CTA (prod.cu stg, x16 rows): every n, n_live 5 and 21 of 32, rows past n
    // untouched; with all resident clusters and with 1 or 3 (several tile groups per cluster: the barrier phases)
    if (m.fmt == WFmt::nvfp4) {
        int* nl;
        CK(cudaMalloc(&nl, 4));
        auto staged = [&](int cap, int N, int live) {
            ProdLaunch L{};
            L.staged = 1, L.ctas = cap;
            if (live) CK(cudaMemcpy(nl, &live, 4, cudaMemcpyHostToDevice));
            CK(cudaMemset(y, 0xFF, ysz * 4));
            CK(prod(m.dev, XFmt::x16, x16, m.K, y, m.M, N, live ? nl : nullptr, nullptr, false, L));
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(hy.data(), y, ysz * 4, cudaMemcpyDeviceToHost));
            ++shapes;
            const int n = live ? live : N;
            bool ok = same_bits(hy.data(), h1.data(), static_cast<size_t>(n) * m.M);
            for (size_t i = static_cast<size_t>(n) * m.M; i < ysz; ++i) {
                uint32_t u;
                std::memcpy(&u, &hy[i], 4);
                ok = ok && u == 0xFFFFFFFFu;
            }
            if (!ok) {
                if (nonid < 3) std::printf("  %s: staged (cap %d) n = %d n_live %d differs\n", m.name.c_str(), cap, N, live);
                ++nonid;
            }
        };
        for (int cap : {0, 1, 3}) {
            for (int N : {1, 2, 3, 4, 5, 8, 11, 16, 17, 23, 24, 25, 31, 32}) staged(cap, N, 0);
            for (int live : {5, 21}) staged(cap, 32, live);
        }
        CK(cudaFree(nl));
    }
    // live row count from device memory: rows < n written and equal, rows >= n untouched
    {
        int* nl;
        const int live = 5;
        CK(cudaMalloc(&nl, 4));
        CK(cudaMemcpy(nl, &live, 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(y, 0xFF, ysz * 4));
        CK(prod(m.dev, XFmt::f32, x, m.K, y, m.M, 32, nl, nullptr, false));
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(hy.data(), y, ysz * 4, cudaMemcpyDeviceToHost));
        bool ok = same_bits(hy.data(), h1.data(), static_cast<size_t>(live) * m.M);
        for (size_t i = static_cast<size_t>(live) * m.M; i < ysz; ++i) {
            uint32_t u;
            std::memcpy(&u, &hy[i], 4);
            ok = ok && u == 0xFFFFFFFFu;
        }
        if (!ok) {
            std::printf("  %s: n_live = 5 of 32 wrong\n", m.name.c_str());
            ++nonid;
        }
        CK(cudaFree(nl));
    }
    std::printf("CHECK %-44s M=%-6d K=%-5d chains %d: CPU %s (%d outputs, max %.2g of sum|p|, bound %.2g); rows identical "
                "for n in 1..32, permuted, x16, %d launch shapes, n_live: %s\n",
                m.name.c_str(), m.M, m.K, chains, bad ? "FAIL" : "ok", checked, mx, tol, shapes, nonid ? "FAIL" : "ok");
    std::fflush(stdout);
    if (bad || nonid) g_fail = 1;
    for (void* p : {static_cast<void*>(x), static_cast<void*>(x16), static_cast<void*>(y), static_cast<void*>(y1)})
        CK(cudaFree(p));
    m.release();
}

// A chain of products in one graph with PDL (each reads the previous one's output, buffers reused three times)
// must equal the same chain launched plainly with a sync after every call.
void check_pdl_chain() {
    Mat a = synth(WFmt::bf16, 4096, 2048, 11), b = synth(WFmt::bf16, 2048, 4096, 12), c = synth(WFmt::nvfp4, 512, 2048, 13),
        d = synth(WFmt::bf16, 2048, 512, 14);
    // tame the gains so that 12 products stay in f16 range: weights of rms about 1 / sqrt(K)
    for (Mat* m : {&a, &b, &d}) {
        const int e0 = 127 - static_cast<int>(std::lround(0.5 * std::log2(static_cast<double>(m->K))));
        kt::Rng r{static_cast<uint64_t>(m->K) * 31 + m->M};
        for (auto& w : m->w16) {
            const uint64_t v = r.next();
            w = static_cast<uint16_t>(((v >> 63) << 15) | ((e0 - 1 + (v >> 20) % 2) << 7) | (v & 127));
        }
    }
    for (auto& sc : c.scales) sc = 0x38;   // 1.0
    c.scale2 = static_cast<float>(1.0 / (3.2 * std::sqrt(2048.0)));
    for (Mat* m : {&a, &b, &c, &d}) m->upload(prod_chains(m->fmt, m->M, m->K));
    const int N = 11;
    std::vector<float> hx(static_cast<size_t>(N) * 2048);
    kt::Rng r{99};
    for (auto& v : hx) v = static_cast<float>(r.gauss());
    float* x0 = kt::dev_upload(hx);
    float *ya, *yb, *yc, *yd;
    CK(cudaMalloc(&ya, static_cast<size_t>(N) * 4096 * 4));
    CK(cudaMalloc(&yb, static_cast<size_t>(N) * 2048 * 4));
    CK(cudaMalloc(&yc, static_cast<size_t>(N) * 512 * 4));
    CK(cudaMalloc(&yd, static_cast<size_t>(N) * 2048 * 4));
    auto chain = [&](cudaStream_t s, bool pdl, bool sync) {
        const float* in = x0;
        for (int rep = 0; rep < 3; ++rep) {
            CK(prod(a.dev, XFmt::f32, in, 2048, ya, 4096, N, nullptr, s, pdl));
            if (sync) CK(cudaStreamSynchronize(s));
            CK(prod(b.dev, XFmt::f32, ya, 4096, yb, 2048, N, nullptr, s, pdl));
            if (sync) CK(cudaStreamSynchronize(s));
            CK(prod(c.dev, XFmt::f32, yb, 2048, yc, 512, N, nullptr, s, pdl));
            if (sync) CK(cudaStreamSynchronize(s));
            CK(prod(d.dev, XFmt::f32, yc, 512, yd, 2048, N, nullptr, s, pdl));
            if (sync) CK(cudaStreamSynchronize(s));
            in = yd;
        }
    };
    chain(nullptr, false, true);
    const std::vector<float> want = kt::dev_download(yd, static_cast<size_t>(N) * 2048);
    CK(cudaMemset(yd, 0, static_cast<size_t>(N) * 2048 * 4));
    kt::run_graph_once([&](cudaStream_t s) { chain(s, true, false); });
    const std::vector<float> got = kt::dev_download(yd, static_cast<size_t>(N) * 2048);
    bool finite = true;
    double mag = 0;
    for (float v : want) finite = finite && std::isfinite(v), mag = std::max(mag, static_cast<double>(std::fabs(v)));
    int diff = 0;
    for (size_t i = 0; i < want.size(); ++i) diff += std::memcmp(&want[i], &got[i], 4) != 0;
    std::printf("  chain output: finite %d, largest |y| %.3g, %d of %zu values differ\n", finite ? 1 : 0, mag, diff, want.size());
    const bool ok = finite && same_bits(want.data(), got.data(), want.size());
    std::printf("CHECK PDL chain of 12 products in one graph (bf16, bf16, nvfp4, bf16 x 3, n = %d) equals plain launches: %s\n",
                N, ok ? "ok" : "FAIL");
    if (!ok) g_fail = 1;
    for (float* p : {x0, ya, yb, yc, yd}) CK(cudaFree(p));
    for (Mat* m : {&a, &b, &c, &d}) m->release();
}

// ---- speed: one PDL graph of calls, each on its own copy of the matrix, >= 512 MB of distinct weights per pass.
struct Pool {
    uint8_t* w = nullptr;
    uint8_t* s = nullptr;
    size_t wb = 0, sb = 0;
    int P = 0;
};
Pool make_pool(const Mat& m) {
    Pool p;
    p.wb = m.fmt == WFmt::bf16 ? static_cast<size_t>(m.M) * m.K * 2 : static_cast<size_t>(m.M) * m.K / 2;
    p.sb = m.fmt == WFmt::bf16 ? 0 : static_cast<size_t>(m.M) * m.K / 16;
    p.P = static_cast<int>(std::max<size_t>(2, (512000000 + p.wb + p.sb - 1) / (p.wb + p.sb)));
    CK(cudaMalloc(&p.w, p.wb * p.P));
    if (p.sb) CK(cudaMalloc(&p.s, p.sb * p.P));
    std::vector<uint8_t> cf, sf;
    if (m.fmt == WFmt::bf16) {
        CK(cudaMemcpy(p.w, m.w16.data(), p.wb, cudaMemcpyHostToDevice));
    } else {
        cf.resize(p.wb), sf.resize(p.sb);
        prod_nvfp4_layout(m.codes.data(), m.scales.data(), m.M, m.K, cf.data(), sf.data());
        CK(cudaMemcpy(p.w, cf.data(), p.wb, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(p.s, sf.data(), p.sb, cudaMemcpyHostToDevice));
    }
    for (int i = 1; i < p.P; ++i) {
        CK(cudaMemcpy(p.w + p.wb * i, p.w, p.wb, cudaMemcpyDeviceToDevice));
        if (p.sb) CK(cudaMemcpy(p.s + p.sb * i, p.s, p.sb, cudaMemcpyDeviceToDevice));
    }
    CK(cudaDeviceSynchronize());
    return p;
}

double time_pool(const Mat& m, const Pool& p, int chains, int N, const ProdLaunch& L, const float* x, float* y,
                 double* us_call) {
    ProdMatrix pm{m.fmt, m.M, m.K, chains, nullptr, nullptr, m.scale2};
    const kt::Timing t = kt::time_graph([&](cudaStream_t s) {
        for (int i = 0; i < p.P; ++i) {
            pm.w = p.w + p.wb * i;
            pm.s = p.sb ? p.s + p.sb * i : nullptr;
            CK(prod(pm, g_xf, x, m.K, y, m.M, N, nullptr, s, true, L));
        }
    });
    if (us_call) *us_call = 1000.0 * t.best_ms / p.P;
    return static_cast<double>(p.wb + p.sb) * p.P / t.best_ms / 1e6;
}

void speed(const std::vector<int>& Ns) {
    struct Sh {
        WFmt f;
        int M, K;
    };
    const Sh shapes[] = {{WFmt::bf16, 8192, 2048}, {WFmt::bf16, 4096, 2048}, {WFmt::bf16, 2048, 4096},
                         {WFmt::bf16, 512, 2048},  {WFmt::bf16, 2048, 512},  {WFmt::bf16, 256, 2048},
                         {WFmt::bf16, 256, 8192},  {WFmt::bf16, 8192, 256},  {WFmt::nvfp4, 8192, 2048},
                         {WFmt::nvfp4, 1024, 2048}, {WFmt::nvfp4, 512, 2048}, {WFmt::nvfp4, 2048, 512}};
    float *x, *y;
    CK(cudaMalloc(&x, static_cast<size_t>(32) * 8192 * 4));
    CK(cudaMalloc(&y, static_cast<size_t>(32) * 8192 * 4));
    std::vector<float> hx(static_cast<size_t>(32) * 8192);
    kt::Rng r{5};
    for (auto& v : hx) v = static_cast<float>(r.gauss());
    CK(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    for (const Sh& sh : shapes) {
        Mat m = synth(sh.f, sh.M, sh.K, 77);
        const Pool p = make_pool(m);
        const double ceil = kt::raw_read_gbs(p.w, p.wb * p.P);
        const int chains = prod_chains(m.fmt, m.M, m.K);
        for (int N : Ns) {
            double us = 0;
            ProdMatrix pm{m.fmt, m.M, m.K, chains, p.w, p.s, m.scale2};
            const ProdLaunch L = prod_default_launch(pm, N);
            const double gb = time_pool(m, p, chains, N, {}, x, y, &us);
            std::printf("SPEED %-5s%s %6dx%-5d N=%-2d chains %d g%d G%d: %6.1f GB/s  %5.1f %% of read %5.1f  %8.2f us/call\n",
                        m.fmt == WFmt::bf16 ? "bf16" : "nvfp4", g_xf == XFmt::x16 ? " x16" : "", m.M, m.K, N, chains, L.groups, L.G, gb, 100 * gb / ceil, ceil,
                        us);
            std::fflush(stdout);
        }
        CK(cudaFree(p.w));
        if (p.s) CK(cudaFree(p.s));
    }
    CK(cudaFree(x));
    CK(cudaFree(y));
}

// The trunk of Mistral 5 Flash (src/nano/profile.h) in NVFP4, router BF16: default launches on x16 rows, and the
// products of one decode step added up against a plain read of the same bytes. Head and small rows left out.
void flash_trunk(const std::vector<int>& Ns) {
    struct Sh {
        const char* name;
        WFmt f;
        int M, K, per_step;
    };
    const Sh shapes[] = {{"gdp in", WFmt::nvfp4, 30720, 5632, 40},   {"gdp out", WFmt::nvfp4, 5632, 2560, 40},
                         {"dsa in", WFmt::nvfp4, 8704, 5632, 12},    {"dsa out", WFmt::nvfp4, 5632, 8192, 12},
                         {"shared w1", WFmt::nvfp4, 7168, 5632, 36}, {"shared w2", WFmt::nvfp4, 5632, 7168, 36},
                         {"dense w1", WFmt::nvfp4, 22528, 5632, 4},  {"dense w2", WFmt::nvfp4, 5632, 22528, 4},
                         {"down", WFmt::nvfp4, 1536, 5632, 36},      {"up", WFmt::nvfp4, 5632, 1536, 36},
                         {"router", WFmt::bf16, 512, 5632, 36}};
    g_xf = XFmt::x16;
    std::vector<double> total(Ns.size(), 0.0), floor_ms(Ns.size(), 0.0);
    float *x, *y;
    CK(cudaMalloc(&x, static_cast<size_t>(32) * 22528 * 4));
    CK(cudaMalloc(&y, static_cast<size_t>(32) * 30720 * 4));
    std::vector<uint16_t> hx(static_cast<size_t>(32) * 22528);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = static_cast<uint16_t>(0x3000 + (i * 2654435761u >> 24));
    CK(cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    for (const Sh& sh : shapes) {
        Mat m = synth(sh.f, sh.M, sh.K, 77);
        const Pool p = make_pool(m);
        const double ceil = kt::raw_read_gbs(p.w, p.wb * p.P);
        const int chains = prod_chains(sh.f, sh.M, sh.K);
        for (size_t i = 0; i < Ns.size(); ++i) {
            double us = 0;
            const double gb = time_pool(m, p, chains, Ns[i], {}, x, y, &us);
            std::printf("FLASH %-10s %6dx%-5d N=%-2d chains %d: %6.1f GB/s, read %5.1f (%5.1f %%), %8.2f us\n", sh.name, sh.M, sh.K, Ns[i], chains, gb,
                        ceil, 100 * gb / ceil, us);
            total[i] += us * sh.per_step / 1000, floor_ms[i] += static_cast<double>(p.wb + p.sb) * sh.per_step / ceil / 1e6;
        }
        std::fflush(stdout);
        CK(cudaFree(p.w));
        if (p.s) CK(cudaFree(p.s));
    }
    for (size_t i = 0; i < Ns.size(); ++i) std::printf("STEP N=%-2d: products %.1f ms, plain read %.1f ms\n", Ns[i], total[i], floor_ms[i]);
    CK(cudaFree(x));
    CK(cudaFree(y));
}

void sweep(WFmt f, int M, int K, const std::vector<int>& Ns) {
    Mat m = synth(f, M, K, 77);
    const Pool p = make_pool(m);
    const int chains = prod_chains(f, M, K);
    float *x, *y;
    CK(cudaMalloc(&x, static_cast<size_t>(32) * K * 4));
    CK(cudaMalloc(&y, static_cast<size_t>(32) * M * 4));
    CK(cudaMemset(x, 0, static_cast<size_t>(32) * K * 4));
    const double ceil = kt::raw_read_gbs(p.w, p.wb * p.P);
    for (int N : Ns) {
        double best = 0;
        ProdLaunch bl{};
        for (int G : f == WFmt::bf16 ? std::vector<int>{1, 2} : std::vector<int>{4, 8})
            for (int grp : {1, 2, 4, 8})
                for (int ctas : {0, 48, 96, 192, 384, 768}) {
                    if (chains * grp > 8 || (K / 64 / chains) % G) continue;
                    const ProdLaunch L{grp, ctas, G};
                    double us = 0;
                    const double gb = time_pool(m, p, chains, N, L, x, y, &us);
                    std::printf("SWEEP%s %dx%d N=%d chains %d g%d c%d G%d: %6.1f GB/s %5.1f %% %8.2f us\n", g_xf == XFmt::x16 ? " x16" : "", M, K, N, chains, grp,
                                ctas, G, gb, 100 * gb / ceil, us);
                    if (gb > best) best = gb, bl = L;
                }
        std::printf("BEST %dx%d N=%d: g%d c%d G%d %.1f GB/s (%.1f %% of %.1f)\n", M, K, N, bl.groups, bl.ctas, bl.G, best,
                    100 * best / ceil, ceil);
        std::fflush(stdout);
    }
}

// ---- CTAs per SM and launch shape at the matrix's own K-plan (bits fixed): each candidate against one CTA per SM
// (the register barrier id of the old kernels), interleaved over `rounds` rounds, median of each round's best of 5
// graph runs. Rows below 16 as f32, from 16 as 16-bit rows (the engine's kX16Rows).
void occ(const std::vector<int>& Ns, int rounds, const char* only) {
    struct Sh {
        WFmt f;
        int M, K;
    };
    const Sh shapes[] = {{WFmt::bf16, 8192, 2048}, {WFmt::bf16, 4096, 2048}, {WFmt::bf16, 2048, 4096},
                         {WFmt::bf16, 2048, 2048}, {WFmt::bf16, 640, 2048},  {WFmt::bf16, 512, 2048},
                         {WFmt::bf16, 2048, 512},  {WFmt::bf16, 256, 2048},  {WFmt::bf16, 256, 8192},
                         {WFmt::bf16, 8192, 256},  {WFmt::nvfp4, 8192, 2048}, {WFmt::nvfp4, 2048, 10240},
                         {WFmt::nvfp4, 1024, 2048}, {WFmt::nvfp4, 512, 2048}, {WFmt::nvfp4, 2048, 512},
                         {WFmt::nvfp4, 12352, 2048}, {WFmt::nvfp4, 2048, 4096}};
    float *x, *y;
    CK(cudaMalloc(&x, static_cast<size_t>(32) * 10240 * 4));
    CK(cudaMalloc(&y, static_cast<size_t>(32) * 12352 * 4));
    CK(cudaMemset(x, 0, static_cast<size_t>(32) * 10240 * 4));
    for (const Sh& sh : shapes) {
        char tag[32];
        std::snprintf(tag, sizeof tag, "%s%dx%d", sh.f == WFmt::bf16 ? "bf16:" : "nvfp4:", sh.M, sh.K);
        if (only && *only && std::string(only).find(tag) == std::string::npos) continue;
        Mat m = synth(sh.f, sh.M, sh.K, 77);
        const Pool p = make_pool(m);
        const int chains = prod_chains(m.fmt, m.M, m.K), S = m.K / 64 / chains;
        for (int N : Ns) {
            ProdMatrix pm{m.fmt, m.M, m.K, chains, p.w, p.s, m.scale2};
            const ProdLaunch D = prod_default_launch(pm, N);
            struct Cfg {
                std::string name;
                ProdLaunch L;
            };
            std::vector<Cfg> cfgs = {{"one/SM", {D.groups, 0, D.G, 1, -1}}, {"free", {D.groups, 0, D.G, 2, -1}}};
            for (int g : {1, 2, 4, 8})
                if (g != D.groups && chains * g <= 8) cfgs.push_back({"g" + std::to_string(g), {g, 0, D.G, 2, -1}});
            const int G2 = m.fmt == WFmt::bf16 ? 3 - D.G : 12 - D.G;
            if (S % G2 == 0) cfgs.push_back({"G" + std::to_string(G2), {D.groups, 0, G2, 2, -1}});
            const XFmt xf = N >= 16 || g_xf == XFmt::x16 ? XFmt::x16 : XFmt::f32;
            if (m.fmt == WFmt::nvfp4 && xf == XFmt::x16)   // the activations staged per CTA (prod.cu stg)
                cfgs.push_back({"staged", {D.groups, 0, D.G, 2, 1}});
            std::vector<std::vector<double>> t(cfgs.size());
            for (int r = 0; r < rounds; ++r)
                for (size_t c = 0; c < cfgs.size(); ++c) {
                    const kt::Timing tm = kt::time_graph([&](cudaStream_t s) {
                        for (int i = 0; i < p.P; ++i) {
                            pm.w = p.w + p.wb * i;
                            pm.s = p.sb ? p.s + p.sb * i : nullptr;
                            CK(prod(pm, xf, x, m.K, y, m.M, N, nullptr, s, true, cfgs[c].L));
                        }
                    }, 5);
                    t[c].push_back(1000.0 * tm.best_ms / p.P);
                }
            std::printf("OCC %-17s C%d N=%-2d g%d G%d", tag, chains, N, D.groups, D.G);
            double base = 0;
            for (size_t c = 0; c < cfgs.size(); ++c) {
                std::sort(t[c].begin(), t[c].end());
                const double med = t[c][t[c].size() / 2];
                if (c == 0) base = med;
                std::printf("  %s %.2f", cfgs[c].name.c_str(), med);
                if (c) std::printf(" (%+.1f%%)", 100.0 * (base / med - 1));
            }
            std::printf("\n");
            std::fflush(stdout);
        }
        CK(cudaFree(p.w));
        if (p.s) CK(cudaFree(p.s));
    }
    CK(cudaFree(x));
    CK(cudaFree(y));
}


// ---- many rows (prod_rows, tile_core.cuh): every value of an n-row tile product equal to the decode product of
// the same row (prod at ncap 32, itself proven equal to the 1-row product above), for n in {33, 100, 4096}, both tile
// shapes, the f32 form through prod_round_rows, and n_live.
void check_rows_matrix(Mat& m, uint64_t seed, int nmax) {
    const int chains = prod_chains(m.fmt, m.M, m.K);
    m.upload(chains);
    const size_t nx = static_cast<size_t>(nmax) * m.K, ny = static_cast<size_t>(nmax) * m.M;
    std::vector<float> hx(nx);
    kt::Rng r{seed};
    for (auto& v : hx) v = static_cast<float>(r.gauss() * 1.3);
    float* x = kt::dev_upload(hx);
    uint16_t* x16;
    float *y, *yref;
    CK(cudaMalloc(&x16, nx * 2));
    CK(cudaMalloc(&y, ny * 4));
    CK(cudaMalloc(&yref, ny * 4));
    CK(prod_round_rows(m.fmt, x, m.K, x16, m.K, m.K, nmax, nullptr, nullptr, false));
    for (int i = 0; i < nmax; i += 32)
        CK(prod(m.dev, XFmt::x16, x16 + static_cast<size_t>(i) * m.K, m.K, yref + static_cast<size_t>(i) * m.M, m.M,
                std::min(32, nmax - i), nullptr, nullptr, false));
    CK(cudaDeviceSynchronize());
    const std::vector<float> want = kt::dev_download(yref, ny);
    std::vector<float> got(ny);
    int bad = 0, runs = 0;
    auto run = [&](const char* what, int n, auto&& call) {
        CK(cudaMemset(y, 0xFF, ny * 4));
        call(n);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(got.data(), y, ny * 4, cudaMemcpyDeviceToHost));
        ++runs;
        size_t diff = 0;
        for (size_t i = 0; i < static_cast<size_t>(n) * m.M; ++i) diff += std::memcmp(&got[i], &want[i], 4) != 0;
        bool untouched = true;
        for (size_t i = static_cast<size_t>(n) * m.M; i < ny && untouched; ++i) {
            uint32_t u;
            std::memcpy(&u, &got[i], 4);
            untouched = u == 0xFFFFFFFFu;
        }
        if (diff || !untouched) {
            if (bad < 4) std::printf("  %s: %s n = %d: %zu values differ%s\n", m.name.c_str(), what, n, diff, untouched ? "" : ", rows beyond n written");
            ++bad;
        }
    };
    for (int n : {33, 100, nmax})
        for (int shape : {1, 2, 3})
            run(shape == 1 ? "tiles 64x128" : shape == 2 ? "tiles 128x64" : "tiles 128x128", n, [&](int nn) {
                CK(prod_rows_tiles(m.dev, x16, m.K, y, m.M, nn, nullptr, nullptr, false, ProdTileLaunch{shape}));
            });
    run("f32 rows via prod_rows", nmax, [&](int nn) {
        uint16_t* scr;
        CK(cudaMalloc(&scr, static_cast<size_t>(nn) * m.K * 2));
        CK(prod_rows(m.dev, XFmt::f32, x, m.K, y, m.M, nn, nullptr, nullptr, false, scr));
        CK(cudaDeviceSynchronize());
        CK(cudaFree(scr));
    });
    {
        int* nl;
        const int live = nmax / 2 + 3;
        CK(cudaMalloc(&nl, 4));
        CK(cudaMemcpy(nl, &live, 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(y, 0xFF, ny * 4));
        kt::run_graph_once([&](cudaStream_t s) { CK(prod_rows(m.dev, XFmt::x16, x16, m.K, y, m.M, nmax, nl, s, true)); });
        CK(cudaMemcpy(got.data(), y, ny * 4, cudaMemcpyDeviceToHost));
        ++runs;
        bool ok = std::memcmp(got.data(), want.data(), static_cast<size_t>(live) * m.M * 4) == 0;
        for (size_t i = static_cast<size_t>(live) * m.M; i < ny && ok; ++i) {
            uint32_t u;
            std::memcpy(&u, &got[i], 4);
            ok = u == 0xFFFFFFFFu;
        }
        if (!ok) {
            std::printf("  %s: n_live %d of %d in a PDL graph wrong\n", m.name.c_str(), live, nmax);
            ++bad;
        }
        CK(cudaFree(nl));
    }
    // behind a row gate (prod.h RowGate, BF16 only): a writer publishes the rows 8 at a time, the gated tiles wait
    // for them; twice in a PDL graph (the product zeroes the words) and once in stream order; all rows and a part
    bool gated = false;
    if (m.fmt == WFmt::bf16 && m.K % 32 == 0) {
        gated = true;
        uint16_t* dst;
        unsigned* words;
        int* nl;
        CK(cudaMalloc(&dst, nx * 2));
        CK(cudaMalloc(&words, 64 * 4));
        CK(cudaMalloc(&nl, 4));
        CK(cudaMemset(words, 0, 64 * 4));
        for (int live : {nmax, nmax / 2 + 5})
            for (int rep = 0; rep < 3; ++rep) {
                const bool pdl = rep < 2;
                CK(cudaMemcpy(nl, &live, 4, cudaMemcpyHostToDevice));
                const RowGate gate{words, 32, words + 32};
                size_t diff = 0;
                ++runs;
                if (!kt::gate_case(x16, dst, m.K, m.M, nmax, live, y, want.data(), words, pdl,
                                   [&](cudaStream_t s, bool p) {
                                       CK(prod_rows_gated(m.dev, dst, m.K, y, m.M, nmax, nl, s, p, gate));
                                   },
                                   &diff)) {
                    if (bad < 4) std::printf("  %s: gated, %d live, %s: %zu values or words differ\n", m.name.c_str(), live,
                                             pdl ? "PDL graph" : "stream order", diff);
                    ++bad;
                }
            }
        CK(cudaFree(dst));
        CK(cudaFree(words));
        CK(cudaFree(nl));
    }
    std::printf("CHECK rows %-40s M=%-6d K=%-5d chains %d: tile products equal the decode product for n = 33, 100, %d "
                "(3 shapes), f32 rows, n_live in a graph%s (%d runs): %s\n",
                m.name.c_str(), m.M, m.K, chains, nmax, gated ? ", behind a row gate" : "", runs, bad ? "FAIL" : "ok");
    std::fflush(stdout);
    if (bad) g_fail = 1;
    for (void* p : {static_cast<void*>(x), static_cast<void*>(x16), static_cast<void*>(y), static_cast<void*>(yref)})
        CK(cudaFree(p));
    m.release();
}

// ---- many-row speed: TFLOPS of prod_rows_tiles at n rows, x16 rows, one graph of `calls` products.
void tile_speed(const std::vector<int>& Ns, int shape) {
    struct Sh {
        WFmt f;
        int M, K;
        const char* what;
    };
    const Sh shapes[] = {{WFmt::bf16, 12352, 2048, "GDN in (fused)"}, {WFmt::bf16, 2048, 4096, "GDN/QSA out"},
                         {WFmt::bf16, 8192, 2048, "QSA q, PLE key"}, {WFmt::bf16, 640, 2048, "QSA index qk"},
                         {WFmt::bf16, 512, 2048, "QSA k, v"},       {WFmt::bf16, 1024, 2048, "shared gate+up"},
                         {WFmt::bf16, 2048, 512, "shared down"},    {WFmt::bf16, 256, 2048, "router"},
                         {WFmt::nvfp4, 1024, 2048, "expert gate+up"}, {WFmt::nvfp4, 2048, 512, "expert down"}};
    const int nmax = *std::max_element(Ns.begin(), Ns.end());
    uint16_t* x;
    float* y;
    CK(cudaMalloc(&x, static_cast<size_t>(nmax) * 4096 * 2));
    CK(cudaMalloc(&y, static_cast<size_t>(nmax) * 12352 * 4));
    {
        std::vector<uint16_t> hx(static_cast<size_t>(nmax) * 4096);
        kt::Rng r{3};
        for (auto& v : hx) v = kt::f_to_f16(static_cast<float>(r.gauss() * 0.5));
        CK(cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    }
    for (const Sh& sh : shapes) {
        Mat m = synth(sh.f, sh.M, sh.K, 77);
        const int chains = prod_chains(m.fmt, m.M, m.K, sh.f == WFmt::nvfp4 ? 8 : 1);
        m.upload(chains);
        for (int N : Ns) {
            const int calls = 4;
            const kt::Timing t = kt::time_graph([&](cudaStream_t s) {
                for (int c = 0; c < calls; ++c)
                    CK(prod_rows_tiles(m.dev, x, m.K, y, m.M, N, nullptr, s, true, ProdTileLaunch{shape}));
            }, 5);
            const double us = 1000.0 * t.best_ms / calls, fl = 2.0 * sh.M * sh.K * N;
            std::printf("TILES %-5s %-16s %5dx%-5d chains %d N=%-5d shape %d: %8.1f us/call (median %8.1f)  %6.1f TFLOPS\n",
                        sh.f == WFmt::bf16 ? "bf16" : "nvfp4", sh.what, sh.M, sh.K, chains, N, shape, us,
                        1000.0 * t.median_ms / calls, fl / us / 1e6);
            std::fflush(stdout);
        }
        m.release();
    }
    CK(cudaFree(x));
    CK(cudaFree(y));
}

void rows_checks(const kt::Ckpt& ck, int nmax) {
    const std::string L0 = "model.language_model.layers.0.";
    struct B {
        const char* n;
        int M, K;
    };
    const B bf[] = {{"linear_attn.in_proj_qkv.weight", 8192, 2048},  {"linear_attn.in_proj_z.weight", 4096, 2048},
                    {"linear_attn.out_proj.weight", 2048, 4096},     {"mlp.gate.weight", 256, 2048},
                    {"mlp.shared_expert.down_proj.weight", 2048, 512}, {"linear_attn.in_proj_a.weight", 32, 2048},
                    {"mlp.shared_expert_gate.weight", 1, 2048},
                    {"attn_hyper_connection.input_mix_weight_up.weight", 8192, 256}};
    uint64_t seed = 5000;
    for (const B& b : bf) {
        Mat m = bf16_real(ck, L0 + b.n, b.M, b.K);
        check_rows_matrix(m, seed++, nmax);
    }
    const std::string E = "model.language_model.layers.";
    {
        Mat m = nvfp4_real(ck, E + "9.mlp.experts.215.", {"down_proj"}, 2048, 512);
        check_rows_matrix(m, seed++, nmax);
    }
    {
        Mat m = nvfp4_real(ck, E + "20.mlp.experts.7.", {"gate_proj", "up_proj"}, 1024, 2048);
        check_rows_matrix(m, seed++, nmax);
    }
    {
        Mat m = synth(WFmt::nvfp4, 512, 8192, 9);
        check_rows_matrix(m, seed++, nmax);
    }
}

// ---- A4 rows (prod.h prod_a4_quantize, prod_a4_rows; src/nano prompt_t4x2): the quantization decoded on the host
// against the input (the two terms' error), the product against a CPU double sum over the decoded A4 values and
// weights (the mma's truncating sums: within 2e-5 of sum |w x|), every shape's values equal bit for bit (the sum's
// order is fixed per value), row identity for n = 33, 100, nmax, n_live in a PDL graph; and against K3 x f16 rows of
// the same input (how far the A4 product moves a value; information only).

// The A4 row value k of a host copy of the row (prod.h a4_row_bytes layout), times its unit.
double a4_value(const uint8_t* row, int K, float u, int k) {
    const int s = k >> 6, w = k & 63, hi = w >> 5, t = (w >> 3) & 3, i = w & 7;
    const uint8_t* cb = row + s * 64 + 16 * t + 4 * hi + (i >> 1);
    const int c0 = (cb[0] >> (4 * (i & 1))) & 15, c1 = (cb[8] >> (4 * (i & 1))) & 15;
    const uint8_t* sb = row + K + (s >> 2) * 32 + (s & 3) * 8 + ((w >> 4) & 3);
    return static_cast<double>(u) * (kt::e2m1(c0) * kt::e4m3(sb[0]) + kt::e2m1(c1) * kt::e4m3(sb[4]));
}

void check_a4_matrix(Mat& m, uint64_t seed, int nmax) {
    m.upload(prod_chains(m.fmt, m.M, m.K));
    const int K = m.K, M = m.M, ld = a4_row_bytes(K);
    const size_t nx = static_cast<size_t>(nmax) * K, ny = static_cast<size_t>(nmax) * M;
    // bf16 rows: gaussian, every 97th column 30x larger (outlier channels), every 13th row 1e-3x (small rows)
    std::vector<uint16_t> hx(nx);
    kt::Rng r{seed};
    for (int i = 0; i < nmax; ++i)
        for (int k = 0; k < K; ++k)
            hx[static_cast<size_t>(i) * K + k] =
                kt::f_to_bf16(static_cast<float>(r.gauss() * (k % 97 == 5 ? 30.0 : 1.0) * (i % 13 == 7 ? 1e-3 : 1.0)));
    uint16_t* x = kt::dev_upload(hx);
    uint8_t* q;
    float *u, *y, *y2;
    CK(cudaMalloc(&q, static_cast<size_t>(nmax) * ld));
    CK(cudaMalloc(&u, static_cast<size_t>(nmax) * 4));
    CK(cudaMalloc(&y, ny * 4));
    CK(cudaMalloc(&y2, ny * 4));
    CK(prod_a4_quantize(false, x, K, K, q, ld, u, nmax, nullptr, nullptr, false));
    CK(cudaMemset(y, 0xFF, ny * 4));
    CK(prod_a4_rows(m.dev, q, ld, u, y, M, nmax, nullptr, nullptr, false, 1));
    CK(cudaDeviceSynchronize());
    const std::vector<uint8_t> hq = kt::dev_download(q, static_cast<size_t>(nmax) * ld);
    const std::vector<float> hu = kt::dev_download(u, static_cast<size_t>(nmax));
    const std::vector<float> want = kt::dev_download(y, ny);
    int bad = 0;
    // quantization error per row (relative L2 of the decoded row against its bf16 values)
    double qmax = 0, qsum = 0;
    std::vector<double> xa(nx);
    for (int i = 0; i < nmax; ++i) {
        double num = 0, den = 0;
        for (int k = 0; k < K; ++k) {
            const double a = a4_value(hq.data() + static_cast<size_t>(i) * ld, K, hu[static_cast<size_t>(i)], k);
            const double b = kt::bf16_to_f(hx[static_cast<size_t>(i) * K + k]);
            xa[static_cast<size_t>(i) * K + k] = a;
            num += (a - b) * (a - b), den += b * b;
        }
        const double e = den > 0 ? std::sqrt(num / den) : 0;
        qmax = std::max(qmax, e), qsum += e;
    }
    if (qmax > 0.03) ++bad;
    // the product against the CPU, sampled rows of W, 40 activation rows
    const std::vector<int> rows = check_rows(M, seed + 1);
    double worst = 0;
    for (int ii = 0; ii < 40; ++ii) {
        const int i = ii < 20 ? ii : nmax - 40 + ii;
        for (int rr : rows) {
            double sum = 0, mag = 0;
            for (int k = 0; k < K; ++k) {
                const double p = m.w(rr, k) * xa[static_cast<size_t>(i) * K + k];
                sum += p, mag += std::fabs(p);
            }
            const double e = std::fabs(want[static_cast<size_t>(i) * M + rr] - sum) / (mag + 1e-30);
            worst = std::max(worst, std::isnan(e) ? 1.0 : e);
        }
    }
    if (worst > 2e-5) ++bad;
    // the other shapes, fewer rows, n_live in a graph: the same bits
    std::vector<float> got(ny);
    int runs = 0;
    auto cmp = [&](const char* what, int n) {
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(got.data(), y2, ny * 4, cudaMemcpyDeviceToHost));
        ++runs;
        size_t diff = 0;
        for (size_t v = 0; v < static_cast<size_t>(n) * M; ++v) diff += std::memcmp(&got[v], &want[v], 4) != 0;
        bool untouched = true;
        for (size_t v = static_cast<size_t>(n) * M; v < ny && untouched; ++v) {
            uint32_t w;
            std::memcpy(&w, &got[v], 4);
            untouched = w == 0xFFFFFFFFu;
        }
        if (diff || !untouched) {
            std::printf("  %s: %s n = %d: %zu values differ%s\n", m.name.c_str(), what, n, diff, untouched ? "" : ", rows beyond n written");
            ++bad;
        }
    };
    for (int n : {33, 100, nmax})
        for (int shape : {1, 2, 3, 4, 5, 6, 7, 8}) {
            CK(cudaMemset(y2, 0xFF, ny * 4));
            CK(prod_a4_rows(m.dev, q, ld, u, y2, M, n, nullptr, nullptr, false, shape));
            char what[32];
            std::snprintf(what, sizeof what, "shape %d", shape);
            cmp(what, n);
        }
    {
        int* nl;
        const int live = nmax / 2 + 3;
        CK(cudaMalloc(&nl, 4));
        CK(cudaMemcpy(nl, &live, 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(y2, 0xFF, ny * 4));
        CK(cudaMemset(q, 0, static_cast<size_t>(nmax) * ld));
        kt::run_graph_once([&](cudaStream_t s) {
            CK(prod_a4_quantize(false, x, K, K, q, ld, u, nmax, nl, s, true));
            CK(prod_a4_rows(m.dev, q, ld, u, y2, M, nmax, nl, s, true));
        });
        cmp("quantization + product, n_live in a PDL graph", live);
    }
    // against K3 x f16 rows of the same bf16 values
    double knum = 0, kden = 0;
    {
        std::vector<uint16_t> h16(nx);
        for (size_t v = 0; v < nx; ++v) h16[v] = kt::f_to_f16(kt::bf16_to_f(hx[v]));
        uint16_t* x16 = kt::dev_upload(h16);
        CK(prod_rows(m.dev, XFmt::x16, x16, K, y2, M, nmax, nullptr, nullptr, false));
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(got.data(), y2, ny * 4, cudaMemcpyDeviceToHost));
        for (size_t v = 0; v < ny; ++v) knum += (static_cast<double>(want[v]) - got[v]) * (static_cast<double>(want[v]) - got[v]), kden += static_cast<double>(got[v]) * got[v];
        CK(cudaFree(x16));
    }
    std::printf("CHECK a4 %-40s M=%-6d K=%-5d: rows' A4 error mean %.2f %% max %.2f %% (bound 3 %%); product vs CPU worst %.1e of "
                "sum|p| (bound 2e-5); 8 shapes x n = 33, 100, %d and n_live in a graph equal (%d runs); vs K3 x f16 rows %.2f %% "
                "rel. L2: %s\n",
                m.name.c_str(), M, K, 100.0 * qsum / nmax, 100.0 * qmax, worst, nmax, runs, 100.0 * std::sqrt(knum / kden), bad ? "FAIL" : "ok");
    std::fflush(stdout);
    if (bad) g_fail = 1;
    for (void* p : {static_cast<void*>(x), static_cast<void*>(q), static_cast<void*>(u), static_cast<void*>(y), static_cast<void*>(y2)})
        CK(cudaFree(p));
    m.release();
}

void a4_checks(int nmax) {
    const kt::Ckpt ck(FP4_REPO_DIR);
    const std::string E = "model.language_model.layers.";
    {
        Mat m = nvfp4_real(ck, E + "20.mlp.experts.7.", {"gate_proj", "up_proj"}, 1024, 2048);
        check_a4_matrix(m, 7100, nmax);
    }
    {   // subnormal scale bytes
        Mat m = nvfp4_real(ck, E + "9.mlp.experts.215.", {"down_proj"}, 2048, 512);
        check_a4_matrix(m, 7101, nmax);
    }
    for (const auto& [M, K] : std::vector<std::pair<int, int>>{{4608, 3072}, {3072, 1536}, {1072, 4096}, {768, 768}}) {
        Mat m = synth(WFmt::nvfp4, M, K, 7200 + M);
        check_a4_matrix(m, 7300 + K, nmax);
    }
}

// Nano's block linears at N rows: K3 x f16 (prod_rows_tiles), A4 (quantization, each tile shape), and the K8 int8 forms
// of prompt_a8 (row scale, groups of 32) on a K8 copy of a bf16 matrix of the same shape; one graph of 4 calls each.
void a4_speed(int N, const std::vector<int>& tshapes, const char* only) {
    struct Sh {
        int M, K;
        const char* what;
    };
    // names containing "Qwen": Qwen4-35B-A3B's dense matrices instead (its prompt chunks run them K8 x int8 rows;
    // dense_w4 holds them as NVFP4): the fused GDN in_proj (a, b, qkv, z), out_proj, attention q, k, v, o, index q/k,
    // the shared expert's gate|up and down.
    const Sh qwen_shapes[] = {{12352, 2048, "Qwen GDN in"},  {2048, 4096, "Qwen GDN out"},   {8192, 2048, "Qwen attn q"},
                              {512, 2048, "Qwen attn k"},    {512, 2048, "Qwen attn v"},     {640, 2048, "Qwen index qk"},
                              {2048, 4096, "Qwen attn o"},   {1024, 2048, "Qwen shared gu"}, {2048, 512, "Qwen shared down"}};
    const Sh nano_shapes[] = {{18528, 3072, "GDP in"},   {3072, 1536, "GDP wo"},     {4608, 3072, "DSA in"},
                         {3072, 4096, "DSA wo"},    {12288, 3072, "dense w1"},  {3072, 12288, "dense w2"},
                         {4096, 3072, "shared w1"}, {3072, 4096, "shared w2"},  {768, 3072, "latent down"},
                         {3072, 768, "latent up"}};
    const int Kmax = 12288, Mmax = 18528;
    uint16_t *xb, *xh;
    uint8_t* q;
    int8_t* q8;
    float *u, *y, *xs;
    CK(cudaMalloc(&xb, static_cast<size_t>(N) * Kmax * 2));
    CK(cudaMalloc(&xh, static_cast<size_t>(N) * Kmax * 2));
    CK(cudaMalloc(&q, static_cast<size_t>(N) * a4_row_bytes(Kmax)));
    CK(cudaMalloc(&q8, static_cast<size_t>(N) * Kmax));
    CK(cudaMalloc(&u, static_cast<size_t>(N) * 4));
    CK(cudaMalloc(&xs, static_cast<size_t>(N) * (Kmax / 32) * 4));
    CK(cudaMalloc(&y, static_cast<size_t>(N) * Mmax * 4));
    {
        std::vector<uint16_t> hb(static_cast<size_t>(N) * Kmax), hh(hb.size());
        kt::Rng r{3};
        for (size_t i = 0; i < hb.size(); ++i) {
            hb[i] = kt::f_to_bf16(static_cast<float>(r.gauss() * 0.5));
            hh[i] = kt::f_to_f16(kt::bf16_to_f(hb[i]));
        }
        CK(cudaMemcpy(xb, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(xh, hh.data(), hh.size() * 2, cudaMemcpyHostToDevice));
    }
    const int calls = 4;
    auto line = [&](const Sh& sh, const char* form, const kt::Timing& t, bool flops) {
        const double us = 1000.0 * t.best_ms / calls, fl = 2.0 * sh.M * sh.K * N;
        std::printf("A4SPEED %-11s %5dx%-5d N=%-5d %-26s %8.1f us (median %8.1f)", sh.what, sh.M, sh.K, N, form, us, 1000.0 * t.median_ms / calls);
        if (flops) std::printf("  %6.1f TFLOPS", fl / us / 1e6);
        std::printf("\n");
        std::fflush(stdout);
    };
    double tot[4] = {};   // per chunk sums over the shapes: K3, A4 (default shape) + quantization, int8 rows, int8 groups
    const bool qwen = only && std::strstr(only, "Qwen");
    const Sh* shapes = qwen ? qwen_shapes : nano_shapes;
    const size_t nshapes = qwen ? std::size(qwen_shapes) : std::size(nano_shapes);
    for (size_t si = 0; si < nshapes; ++si) {
        const Sh& sh = shapes[si];
        if (only && !qwen && !std::strstr(only, sh.what)) continue;
        Mat m = synth(WFmt::nvfp4, sh.M, sh.K, 77);
        m.upload(prod_chains(m.fmt, m.M, m.K));
        const int ld = a4_row_bytes(sh.K);
        CK(prod_a4_quantize(false, xb, Kmax, sh.K, q, ld, u, N, nullptr, nullptr, false));
        auto k3 = kt::time_graph([&](cudaStream_t s) {
            for (int c = 0; c < calls; ++c) CK(prod_rows_tiles(m.dev, xh, Kmax, y, sh.M, N, nullptr, s, true, {}));
        }, 5);
        line(sh, "K3 x f16", k3, true);
        if (sh.K <= 4096) tot[0] += k3.best_ms / calls;
        auto aq = kt::time_graph([&](cudaStream_t s) {
            for (int c = 0; c < calls; ++c) CK(prod_a4_quantize(false, xb, Kmax, sh.K, q, ld, u, N, nullptr, s, true));
        }, 5);
        line(sh, "A4 quantization", aq, false);
        double a4best = 1e30;
        for (int shape : tshapes) {
            auto t = kt::time_graph([&](cudaStream_t s) {
                for (int c = 0; c < calls; ++c) CK(prod_a4_rows(m.dev, q, ld, u, y, sh.M, N, nullptr, s, true, shape));
            }, 5);
            char form[32];
            std::snprintf(form, sizeof form, "A4 tiles shape %d", shape);
            line(sh, form, t, true);
            if (shape == tshapes.front()) a4best = t.best_ms / calls;
        }
        if (sh.K <= 4096) tot[1] += a4best + aq.best_ms / calls;
        m.release();
        if (sh.K > 4096) continue;   // the int8 forms' quantization: K <= 4,096 (dense w2 quantizes inside its activation)
        // K8 of a bf16 matrix of the same shape
        Mat b = synth(WFmt::bf16, sh.M, sh.K, 78);
        b.upload(1);
        uint8_t* w8;
        CK(cudaMalloc(&w8, k8_bytes(sh.M, sh.K)));
        CK(prod8_quantize(static_cast<const uint16_t*>(b.dev.w), sh.M, sh.K, w8, reinterpret_cast<float*>(w8 + static_cast<size_t>(sh.M) * sh.K), nullptr));
        const K8Matrix k8{sh.M, sh.K, prod8_chains(sh.M, sh.K), w8, reinterpret_cast<const float*>(w8 + static_cast<size_t>(sh.M) * sh.K)};
        b.release();
        auto r1 = kt::time_graph([&](cudaStream_t s) {
            for (int c = 0; c < calls; ++c) {
                CK(prod8a8_quantize(XFmt::x16, xb, Kmax, sh.K, q8, sh.K, xs, N, nullptr, s, true));
                CK(prod8a8_rows(k8, q8, sh.K, xs, y, sh.M, N, nullptr, s, true));
            }
        }, 5);
        line(sh, "int8 rows + quantization", r1, true);
        tot[2] += r1.best_ms / calls;
        auto r2 = kt::time_graph([&](cudaStream_t s) {
            for (int c = 0; c < calls; ++c) {
                CK(prod8g_quantize(XFmt::x16, xb, Kmax, sh.K, q8, sh.K, xs, N, nullptr, s, true));
                CK(prod8g_rows(k8, q8, sh.K, xs, y, sh.M, N, nullptr, s, true));
            }
        }, 5);
        line(sh, "int8 groups + quantization", r2, true);
        tot[3] += r2.best_ms / calls;
        CK(cudaFree(w8));
    }
    std::printf("A4SPEED sum of the shapes with K <= 4,096 once, ms: K3 x f16 %.2f, A4 + quantization %.2f, int8 rows + q. %.2f, int8 groups + q. %.2f\n",
                tot[0], tot[1], tot[2], tot[3]);
    for (void* p : {static_cast<void*>(xb), static_cast<void*>(xh), static_cast<void*>(q), static_cast<void*>(q8), static_cast<void*>(u),
                    static_cast<void*>(xs), static_cast<void*>(y)})
        CK(cudaFree(p));
}

std::vector<int> parse_list(const char* s) {
    std::vector<int> v;
    for (const char* q = s; *q;) {
        v.push_back(std::atoi(q));
        while (*q && *q != ',') ++q;
        if (*q == ',') ++q;
    }
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "all";
    if (mode == "flash") return flash_trunk(argc > 2 ? parse_list(argv[2]) : std::vector<int>{1, 3, 8, 16}), 0;
    if (mode == "sweep" && argc >= 6) {
        if (argc >= 7 && std::string(argv[6]) == "x16") g_xf = XFmt::x16;
        sweep(std::string(argv[2]) == "nvfp4" ? WFmt::nvfp4 : WFmt::bf16, std::atoi(argv[3]), std::atoi(argv[4]),
              parse_list(argv[5]));
        return 0;
    }
    if (mode == "all") {
        const kt::Ckpt ck(FP4_REPO_DIR);
        const std::string L0 = "model.language_model.layers.0.";
        struct B {
            const char* n;
            int M, K;
        };
        const B bf[] = {{"linear_attn.in_proj_qkv.weight", 8192, 2048},
                        {"linear_attn.in_proj_z.weight", 4096, 2048},
                        {"linear_attn.out_proj.weight", 2048, 4096},
                        {"mlp.gate.weight", 256, 2048},
                        {"mlp.shared_expert.down_proj.weight", 2048, 512},
                        {"linear_attn.in_proj_a.weight", 32, 2048},
                        {"mlp.shared_expert_gate.weight", 1, 2048},
                        {"attn_hyper_connection.input_mix_weight_down.weight", 256, 8192},
                        {"attn_hyper_connection.input_mix_weight_up.weight", 8192, 256},
                        {"attn_hyper_connection.block_inject_weight.weight", 4, 8192}};
        uint64_t seed = 1000;
        for (const B& b : bf) {
            Mat m = bf16_real(ck, L0 + b.n, b.M, b.K);
            check_matrix(m, seed++);
        }
        const std::string E = "model.language_model.layers.";
        {
            Mat m = nvfp4_real(ck, E + "0.mlp.experts.0.", {"gate_proj"}, 512, 2048);
            check_matrix(m, seed++);
        }
        {
            Mat m = nvfp4_real(ck, E + "0.mlp.experts.0.", {"down_proj"}, 2048, 512);
            check_matrix(m, seed++);
        }
        {   // 188 and 158 subnormal scale bytes (S05 3.3)
            Mat m = nvfp4_real(ck, E + "9.mlp.experts.215.", {"gate_proj"}, 512, 2048);
            check_matrix(m, seed++);
            Mat d = nvfp4_real(ck, E + "9.mlp.experts.215.", {"down_proj"}, 2048, 512);
            check_matrix(d, seed++);
        }
        {
            Mat m = nvfp4_real(ck, E + "20.mlp.experts.7.", {"gate_proj", "up_proj"}, 1024, 2048);
            check_matrix(m, seed++);
        }
        {
            Mat m = synth(WFmt::nvfp4, 8192, 2048, 5);
            check_matrix(m, seed++);
        }
        check_pdl_chain();
    }
    if (mode == "staged") {   // the staged NVFP4 path (prod.cu stg) at the dense_w4 shapes and every chain count
        struct Sh {
            int M, K, C;
        };
        const Sh shapes[] = {{2048, 4096, 8}, {512, 2048, 8}, {8192, 2048, 4}, {12352, 2048, 4}, {2048, 512, 2},
                             {1024, 2048, 1}, {2048, 4096, 2}, {640, 1024, 1}};
        uint64_t seed = 3000;
        for (const Sh& sh : shapes) {
            Mat m = synth(WFmt::nvfp4, sh.M, sh.K, seed);
            check_matrix(m, seed++, sh.C);
        }
        std::printf("%s\n", g_fail ? "FAILED" : "all checks ok");
        return g_fail;
    }
    if (mode == "occ") {   // occ [N,N,..] [rounds] [shape tags, e.g. bf16:8192x2048,nvfp4:512x2048] [x16]
        if (argc > 5 && std::string(argv[5]) == "x16") g_xf = XFmt::x16;
        occ(argc > 2 ? parse_list(argv[2]) : std::vector<int>{1, 2, 4, 8, 16, 24, 32}, argc > 3 ? std::atoi(argv[3]) : 5,
            argc > 4 ? argv[4] : nullptr);
        return 0;
    }
    if (mode == "all" || mode == "rows") rows_checks(kt::Ckpt(FP4_REPO_DIR), argc > 2 && mode == "rows" ? std::atoi(argv[2]) : 1024);
    if (mode == "tiles") tile_speed(argc > 2 ? parse_list(argv[2]) : std::vector<int>{256, 1024, 4096}, argc > 3 ? std::atoi(argv[3]) : 1);
    if (mode == "chain") check_pdl_chain();
    if (mode == "a4") a4_checks(argc > 2 ? std::atoi(argv[2]) : 512);
    if (mode == "a4speed")
        a4_speed(argc > 2 ? std::atoi(argv[2]) : 4096, argc > 3 ? parse_list(argv[3]) : std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7, 8},
                 argc > 4 ? argv[4] : nullptr);
    if (mode == "speed16") g_xf = XFmt::x16;
    if (mode == "all" || mode == "speed" || mode == "speed16") speed({1, 2, 4, 8, 16, 32});
    std::printf("%s\n", g_fail ? "FAILED" : "all checks ok");
    return g_fail;
}
