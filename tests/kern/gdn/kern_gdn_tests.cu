// kern_gdn_tests: the Gated DeltaNet kernels against the FP64 reference of spec 02 (fixtures from make_fixture.py,
// real weights of layers 0 and 1), bit-identity of windows, commits and prompt chunks with single-row decoding (design
// A2, A16), a CPU twin of the step (bit for bit), then us per layer and state GB/s for windows and us per token for
// prompt chunks. Exit 0 only if every check passed.
//   kern_gdn_tests [check] [wy] [speed] [prof N] [prompt C] [data dir]     (no section named: check + wy + speed)
//   wy: the chunked form chunk_wy against chunk() and FP64 (tolerances, printed errors), then its prompt timing.
//   prompt C: only the prompt timing for chunks of C rows (prep + window and chunk), no checks: for Nsight Compute.
//   prof N: one slot of N rows, prep + window + commit (or chunk with N < 0), twice, no checks: for Nsight Compute.
// Fixture layout (little-endian): "GDNF", int32 version, layer, T; u16 conv[8192*4], A_log[32], dt_bias[32], norm[128];
// f32 m[T][8192], z[T][4096], b[T][32], a[T][32]; f64 r[T][4096], o[T][4096], S[32][128][128], hist[3][8192].
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "src/kern/gdn/gdn.h"

#ifndef FP4_REPO_DIR
#error FP4_REPO_DIR must be set by CMake
#endif

using namespace fp4::gdn;

#define CK(x)                                                                                                    \
    do {                                                                                                         \
        cudaError_t e_ = (x);                                                                                    \
        if (e_ != cudaSuccess) {                                                                                 \
            std::printf("FAIL %s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));                \
            std::exit(1);                                                                                        \
        }                                                                                                        \
    } while (0)

namespace {

long long g_checks = 0, g_fails = 0;
bool expect(bool ok, const char* fmt, ...) {
    ++g_checks;
    if (ok) return true;
    if (++g_fails <= 30) {
        std::va_list ap;
        va_start(ap, fmt);
        std::printf("  FAIL ");
        std::vprintf(fmt, ap);
        std::printf("\n");
        va_end(ap);
    }
    return false;
}

struct Fixture {
    int layer = 0, T = 0;
    std::vector<uint16_t> conv, a_log, dt_bias, norm;
    std::vector<float> m, z, b, a;
    std::vector<double> r, o, S, hist;
};

template <class V>
bool rd(std::FILE* f, V& v, size_t n) {
    v.resize(n);
    return std::fread(v.data(), sizeof(v[0]), n, f) == n;
}

bool load_fixture(const std::string& path, Fixture& fx) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    char magic[4];
    int32_t hdr[3];
    bool ok = std::fread(magic, 1, 4, f) == 4 && std::memcmp(magic, "GDNF", 4) == 0 && std::fread(hdr, 4, 3, f) == 3 &&
              hdr[0] == 1;
    if (ok) {
        fx.layer = hdr[1];
        fx.T = hdr[2];
        const size_t T = (size_t)fx.T;
        ok = rd(f, fx.conv, (size_t)kQkv * kTaps) && rd(f, fx.a_log, kHeads) && rd(f, fx.dt_bias, kHeads) &&
             rd(f, fx.norm, kDim) && rd(f, fx.m, T * kQkv) && rd(f, fx.z, T * kValue) && rd(f, fx.b, T * kHeads) &&
             rd(f, fx.a, T * kHeads) && rd(f, fx.r, T * kValue) && rd(f, fx.o, T * kValue) && rd(f, fx.S, kStateS) &&
             rd(f, fx.hist, 3 * (size_t)kQkv);
    }
    std::fclose(f);
    return ok;
}

template <class T>
T* dalloc(size_t n) {
    T* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    CK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}
template <class T>
void up(T* d, const std::vector<T>& h) { CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); }
template <class T>
std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

struct Err {
    double max_abs = 0, max_ref = 0, sum_d2 = 0, sum_r2 = 0;
    void add(double got, double want) {
        const double d = got - want;
        max_abs = std::max(max_abs, std::fabs(d));
        max_ref = std::max(max_ref, std::fabs(want));
        sum_d2 += d * d;
        sum_r2 += want * want;
    }
    double rel_max() const { return max_ref > 0 ? max_abs / max_ref : max_abs; }
    double rel_rms() const { return sum_r2 > 0 ? std::sqrt(sum_d2 / sum_r2) : std::sqrt(sum_d2); }
};

// ------------------------------------------------------------------------------------------------------------------
// The CPU twin of the step: the same operations in the same order as the kernel's step (std::fmaf for __fmaf_rn;
// README "The step"): row lane rg of a column holds rows i = 4 (cc * 8 + rg) + e, accumulator e of the lane sums its
// rows in ascending cc, the lane gives (a0 + a1) + (a2 + a3), the column ((x0 + x4) + (x2 + x6)) + ((x1 + x5) + (x3 + x7)).
// Fed with the GPU's staged rows, it must give the GPU's bits.
float twin_lane(const float* acc) { return (acc[0] + acc[1]) + (acc[2] + acc[3]); }
float twin_col(const float* x) { return ((x[0] + x[4]) + (x[2] + x[6])) + ((x[1] + x[5]) + (x[3] + x[7])); }
float twin_step(float* col, const float* kn, const float* qs, float v, float dec, float beta) {
    float part[8];
    for (int rg = 0; rg < 8; ++rg) {
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (int cc = 0; cc < 4; ++cc)
            for (int e = 0; e < 4; ++e) {
                const int i = 4 * (cc * 8 + rg) + e;
                col[i] = col[i] * dec;
                acc[e] = std::fmaf(col[i], kn[i], acc[e]);
            }
        part[rg] = twin_lane(acc);
    }
    const float p = twin_col(part);
    const float d = (v - p) * beta;
    for (int rg = 0; rg < 8; ++rg) {
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (int cc = 0; cc < 4; ++cc)
            for (int e = 0; e < 4; ++e) {
                const int i = 4 * (cc * 8 + rg) + e;
                col[i] = std::fmaf(kn[i], d, col[i]);
                acc[e] = std::fmaf(col[i], qs[i], acc[e]);
            }
        part[rg] = twin_lane(acc);
    }
    return twin_col(part);
}

// ------------------------------------------------------------------------------------------------------------------
struct Bench {
    const Fixture& fx;
    int T;
    cudaStream_t st{};
    uint16_t *d_conv, *d_alog, *d_dtb, *d_norm;
    float *d_m, *d_z, *d_b, *d_a;          // real inputs, row t = token t
    float *d_mx, *d_zx, *d_bx, *d_ax;      // a window's inputs (real rows, then rejected rows from other tokens)
    float *d_state, *d_stage, *d_stage_b, *d_qs, *d_out, *d_out2, *d_odbg;
    Slot* d_slots;
    static constexpr int kStates = 8, kMaxSlots = 5;

    explicit Bench(const Fixture& f) : fx(f), T(f.T) {
        CK(cudaStreamCreate(&st));
        d_conv = dalloc<uint16_t>(fx.conv.size());
        d_alog = dalloc<uint16_t>(kHeads);
        d_dtb = dalloc<uint16_t>(kHeads);
        d_norm = dalloc<uint16_t>(kDim);
        up(d_conv, fx.conv);
        up(d_alog, fx.a_log);
        up(d_dtb, fx.dt_bias);
        up(d_norm, fx.norm);
        d_m = dalloc<float>(fx.m.size());
        d_z = dalloc<float>(fx.z.size());
        d_b = dalloc<float>(fx.b.size());
        d_a = dalloc<float>(fx.a.size());
        up(d_m, fx.m);
        up(d_z, fx.z);
        up(d_b, fx.b);
        up(d_a, fx.a);
        d_mx = dalloc<float>(fx.m.size());
        d_zx = dalloc<float>(fx.z.size());
        d_bx = dalloc<float>(fx.b.size());
        d_ax = dalloc<float>(fx.a.size());
        d_state = dalloc<float>(kStates * kStateFloats);
        d_stage = dalloc<float>((size_t)T * kRowFloats);
        d_stage_b = dalloc<float>((size_t)T * kRowFloats);
        d_qs = dalloc<float>((size_t)T * 2048);
        d_out = dalloc<float>((size_t)T * kValue);
        d_out2 = dalloc<float>((size_t)T * kValue);
        d_odbg = dalloc<float>((size_t)T * kValue);
        d_slots = dalloc<Slot>(kMaxSlots);
    }
    ~Bench() {
        for (void* p : {(void*)d_conv, (void*)d_alog, (void*)d_dtb, (void*)d_norm, (void*)d_m, (void*)d_z, (void*)d_b,
                        (void*)d_a, (void*)d_mx, (void*)d_zx, (void*)d_bx, (void*)d_ax, (void*)d_state,
                        (void*)d_stage, (void*)d_stage_b, (void*)d_qs, (void*)d_out, (void*)d_out2, (void*)d_odbg,
                        (void*)d_slots})
            cudaFree(p);
        cudaStreamDestroy(st);
    }
    Layer layer(bool mixed, float* out, int nslots) const {
        Layer L{};
        L.w = {d_conv, d_alog, d_dtb, d_norm};
        L.m = mixed ? d_mx : d_m;
        L.ld_m = kQkv;
        L.z = mixed ? d_zx : d_z;
        L.ld_z = kValue;
        L.b = mixed ? d_bx : d_b;
        L.ld_b = kHeads;
        L.a = mixed ? d_ax : d_a;
        L.ld_a = kHeads;
        L.state_base = d_state;
        L.state_stride = kStateFloats;
        L.stage = d_stage;
        L.stage_b = d_stage_b;
        L.qs = d_qs;
        L.out = out;
        L.ld_out = kValue;
        L.o_debug = d_odbg;
        L.slots = d_slots;
        L.max_slots = nslots;
        return L;
    }
    // One round: prep, window, commit for the given slot table.
    void round(const std::vector<Slot>& slots, bool mixed, float* out) {
        CK(cudaMemcpyAsync(d_slots, slots.data(), slots.size() * sizeof(Slot), cudaMemcpyHostToDevice, st));
        const Layer L = layer(mixed, out, (int)slots.size());
        CK(prep(L, T, st));
        CK(window(L, st));
        CK(commit(L, st));
        CK(cudaStreamSynchronize(st));
        CK(cudaGetLastError());
    }
    // One round of the lazy commit (README "Lazy commit"): prep and window only; the window replays the pending rows.
    void lazy_round(const std::vector<Slot>& slots, bool mixed, float* out) {
        CK(cudaMemcpyAsync(d_slots, slots.data(), slots.size() * sizeof(Slot), cudaMemcpyHostToDevice, st));
        const Layer L = layer(mixed, out, (int)slots.size());
        CK(prep(L, T, st));
        CK(window(L, st));
        CK(cudaStreamSynchronize(st));
        CK(cudaGetLastError());
    }
    // One prompt chunk launch (chunk(), no prep, no stage, no qs) for the given slot table.
    // `done`: the row gate's progress words (Layer::done, [slots][32]).
    void chunk_round(const std::vector<Slot>& slots, bool mixed, float* out, unsigned* done = nullptr) {
        CK(cudaMemcpyAsync(d_slots, slots.data(), slots.size() * sizeof(Slot), cudaMemcpyHostToDevice, st));
        Layer L = layer(mixed, out, (int)slots.size());
        L.stage = nullptr;
        L.qs = nullptr;
        L.done = done;
        CK(chunk(L, st));
        CK(cudaStreamSynchronize(st));
        CK(cudaGetLastError());
    }
    float* state(int i) const { return d_state + (size_t)i * kStateFloats; }
    void set_state(int i, const std::vector<float>& h) {
        CK(cudaMemcpy(state(i), h.data(), kStateBytes, cudaMemcpyHostToDevice));
    }
    std::vector<float> get_state(int i) const { return down(state(i), kStateFloats); }
    // rows [r0, r0 + n) of the window inputs <- rows [src, src + n) of the real inputs
    void copy_rows(int r0, int src, int n) {
        if (n <= 0) return;
        CK(cudaMemcpy(d_mx + (size_t)r0 * kQkv, d_m + (size_t)src * kQkv, (size_t)n * kQkv * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(d_zx + (size_t)r0 * kValue, d_z + (size_t)src * kValue, (size_t)n * kValue * 4,
                      cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(d_bx + (size_t)r0 * kHeads, d_b + (size_t)src * kHeads, (size_t)n * kHeads * 4,
                      cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(d_ax + (size_t)r0 * kHeads, d_a + (size_t)src * kHeads, (size_t)n * kHeads * 4,
                      cudaMemcpyDeviceToDevice));
    }
};

bool same_bits(const float* a, const float* b, size_t n, size_t* first = nullptr) {
    for (size_t i = 0; i < n; ++i)
        if (std::memcmp(a + i, b + i, 4) != 0) {
            if (first) *first = i;
            return false;
        }
    return true;
}

// ------------------------------------------------------------------------------------------------------------------
// The correctness suite for one fixture. Returns false on any failure.
bool check(const Fixture& fx, bool verbose) {
    const long long fails0 = g_fails, checks0 = g_checks;
    Bench B(fx);
    const int T = fx.T, t0 = 40;
    const size_t RV = kValue;

    // 1. Sequential decode: one in-place row per round, from S = 0, hist = 0. Saves the state after t tokens.
    std::vector<std::vector<float>> saved(T + 1);
    saved[0] = B.get_state(0);
    for (int t = 0; t < T; ++t) {
        B.round({Slot{t, 1, 0, kInPlace, 1, {}}}, false, B.d_out);
        saved[t + 1] = B.get_state(0);
    }
    const std::vector<float> out_seq = down(B.d_out, (size_t)T * RV), o_seq = down(B.d_odbg, (size_t)T * RV);
    Err er, eo, es, eh;
    for (size_t i = 0; i < out_seq.size(); ++i) er.add(out_seq[i], fx.r[i]);
    for (size_t i = 0; i < o_seq.size(); ++i) eo.add(o_seq[i], fx.o[i]);
    for (size_t i = 0; i < kStateS; ++i) es.add(saved[T][i], fx.S[i]);
    for (size_t i = 0; i < 3 * (size_t)kQkv; ++i) eh.add(saved[T][kStateS + i], fx.hist[i]);
    expect(er.rel_max() <= 1e-5 && er.rel_rms() <= 3e-6, "layer %d r vs FP64: max %.2e rms %.2e", fx.layer,
           er.rel_max(), er.rel_rms());
    expect(eo.rel_max() <= 1e-5 && eo.rel_rms() <= 3e-6, "layer %d o vs FP64: max %.2e rms %.2e", fx.layer,
           eo.rel_max(), eo.rel_rms());
    expect(es.rel_max() <= 1e-5 && es.rel_rms() <= 3e-6, "layer %d S vs FP64: max %.2e rms %.2e", fx.layer,
           es.rel_max(), es.rel_rms());
    expect(eh.max_abs == 0, "layer %d hist differs from the last 3 m rows (max %.2e)", fx.layer, eh.max_abs);
    bool finite = true;
    for (float v : out_seq) finite = finite && std::isfinite(v);
    expect(finite, "layer %d: non-finite output", fx.layer);
    if (verbose)
        std::printf("  layer %d, %d tokens one by one vs FP64: r max %.2e rms %.2e | o max %.2e rms %.2e | "
                    "S max %.2e rms %.2e | hist exact\n",
                    fx.layer, T, er.rel_max(), er.rel_rms(), eo.rel_max(), eo.rel_rms(), es.rel_max(), es.rel_rms());

    // 2. Windows: from the state after t0 tokens, W rows, keep k; real rows, and real rows + rejected rows.
    std::vector<int> Ws;
    for (int w = 1; w <= 16; ++w) Ws.push_back(w);
    Ws.push_back(24);
    Ws.push_back(32);
    int combos = 0, rows_cmp = 0;
    for (int W : Ws) {
        std::vector<int> ks;
        if (W <= 16)
            for (int k = 0; k <= W; ++k) ks.push_back(k);
        else
            ks = {0, 1, 2, 3, 15, 16, 17, W - 1, W};
        for (int k : ks) {
            for (int rejected = 0; rejected < 2; ++rejected) {
                if (rejected && k == W) continue;
                B.copy_rows(t0, t0, W);
                if (rejected) B.copy_rows(t0 + k, (t0 + k + 29) % (T - W), W - k);   // other tokens after row k
                B.set_state(1, saved[t0]);
                CK(cudaMemset(B.d_out2, 0xff, (size_t)T * RV * 4));
                B.round({Slot{t0, W, 1, 0, k, {}}}, true, B.d_out2);
                const std::vector<float> o2 = down(B.d_out2 + (size_t)t0 * RV, (size_t)W * RV);
                const int nreal = rejected ? k : W;
                expect(same_bits(o2.data(), out_seq.data() + (size_t)t0 * RV, (size_t)nreal * RV),
                       "layer %d W=%d k=%d%s: window rows differ from single rows", fx.layer, W, k,
                       rejected ? " (rejected rows)" : "");
                const std::vector<float> s1 = B.get_state(1);
                size_t at = 0;
                expect(same_bits(s1.data(), saved[t0 + k].data(), kStateFloats, &at),
                       "layer %d W=%d k=%d%s: state after commit differs from %d single steps (float %zu)", fx.layer,
                       W, k, rejected ? " (rejected rows)" : "", k, at);
                ++combos;
                rows_cmp += nreal;
            }
        }
    }
    if (verbose)
        std::printf("  layer %d: %d windows (W = 1..16, 24, 32; every k for W <= 16; with and without rejected rows): "
                    "%d rows and every state bit-identical to single-row decoding\n",
                    fx.layer, combos, rows_cmp);

    // 3. CPU twin of the step on the GPU's staged rows of a W = 16 window: o and S bit for bit.
    {
        const int W = 16;
        B.copy_rows(t0, t0, W);
        B.set_state(1, saved[t0]);
        B.round({Slot{t0, W, 1, 0, W, {}}}, true, B.d_out2);
        const std::vector<float> stage = down(B.d_stage + (size_t)t0 * kRowFloats, (size_t)W * kRowFloats);
        const std::vector<float> qs = down(B.d_qs + (size_t)t0 * 2048, (size_t)W * 2048);
        const std::vector<float> og = down(B.d_odbg + (size_t)t0 * RV, (size_t)W * RV);
        std::vector<float> S = saved[t0];
        long long mism_o = 0, mism_s = 0;
        float col[kDim];
        for (int h = 0; h < kHeads; ++h)
            for (int j = 0; j < kDim; ++j) {
                for (int i = 0; i < kDim; ++i) col[i] = S[((size_t)h * kDim + i) * kDim + j];
                for (int t = 0; t < W; ++t) {
                    const float* r = stage.data() + (size_t)t * kRowFloats;
                    const float o = twin_step(col, r + kRowKn + (h / 2) * kDim, qs.data() + (size_t)t * 2048 + (h / 2) * kDim,
                                              r[kRowV + h * kDim + j], r[kRowDec + h], r[kRowBeta + h]);
                    if (std::memcmp(&o, &og[(size_t)t * RV + h * kDim + j], 4) != 0) ++mism_o;
                }
                for (int i = 0; i < kDim; ++i)
                    if (std::memcmp(&col[i], &saved[t0 + W][((size_t)h * kDim + i) * kDim + j], 4) != 0) ++mism_s;
            }
        expect(mism_o == 0 && mism_s == 0, "layer %d CPU twin: %lld of %d o and %lld of %zu S values differ", fx.layer,
               mism_o, W * kValue, mism_s, kStateS);
        if (verbose)
            std::printf("  layer %d: CPU twin of the step, 16 rows: %d o and %zu S values bit-identical\n",
                        fx.layer, W * kValue, kStateS);
    }

    // 4. Several slots in one window: each as if alone. Slot 0: 6 rows keep 4; slot 1: a cancelled 1-row slot
    // (flags 0, keep 0: no write); slot 2: idle; slot 3: 9 rows keep 9; slot 4: a 1-row in-place slot.
    {
        B.copy_rows(0, 0, T);
        B.set_state(1, saved[40]);
        B.set_state(2, saved[46]);
        std::vector<float> junk(kStateFloats, 0.25f);
        B.set_state(3, junk);
        B.set_state(4, saved[47]);
        B.set_state(5, saved[56]);
        CK(cudaMemset(B.d_out2, 0xff, (size_t)T * RV * 4));
        B.round({Slot{40, 6, 1, 0, 4, {}}, Slot{46, 1, 2, 0, 0, {}}, Slot{0, 0, 3, kInPlace, 0, {}},
                 Slot{47, 9, 4, 0, 9, {}}, Slot{56, 1, 5, kInPlace, 1, {}}},
                true, B.d_out2);
        const std::vector<float> o2 = down(B.d_out2, (size_t)T * RV);
        expect(same_bits(o2.data() + 40 * RV, out_seq.data() + 40 * RV, 17 * RV),
               "layer %d multi-slot: rows 40..56 differ from single rows", fx.layer);
        expect(same_bits(B.get_state(1).data(), saved[44].data(), kStateFloats), "layer %d multi-slot: slot 0 state",
               fx.layer);
        expect(same_bits(B.get_state(2).data(), saved[46].data(), kStateFloats),
               "layer %d multi-slot: cancelled slot was written", fx.layer);
        expect(same_bits(B.get_state(3).data(), junk.data(), kStateFloats), "layer %d multi-slot: idle slot was written",
               fx.layer);
        expect(same_bits(B.get_state(4).data(), saved[56].data(), kStateFloats), "layer %d multi-slot: slot 3 state",
               fx.layer);
        expect(same_bits(B.get_state(5).data(), saved[57].data(), kStateFloats), "layer %d multi-slot: in-place slot",
               fx.layer);
        bool rest = true;   // rows not in any slot are not written
        for (size_t i = 0; i < 40 * RV && rest; ++i) rest = std::isnan(o2[i]);
        expect(rest, "layer %d multi-slot: a padded row was written", fx.layer);
    }

    // 5. Prompt chunks: one in-place slot of 40 rows (several tiles), twice: tokens 0..39, then 40..79.
    {
        B.set_state(1, saved[0]);
        CK(cudaMemset(B.d_out2, 0xff, (size_t)T * RV * 4));
        B.round({Slot{0, 40, 1, kInPlace, 0, {}}}, true, B.d_out2);
        B.round({Slot{40, 40, 1, kInPlace, 0, {}}}, true, B.d_out2);
        const std::vector<float> o2 = down(B.d_out2, (size_t)80 * RV);
        expect(same_bits(o2.data(), out_seq.data(), 80 * RV), "layer %d prompt chunks: rows differ", fx.layer);
        expect(same_bits(B.get_state(1).data(), saved[80].data(), kStateFloats), "layer %d prompt chunks: state",
               fx.layer);
        if (verbose)
            std::printf("  layer %d: 5 slots in one window (keep 4, cancelled, idle, keep 9, in place) and two 40-row "
                        "in-place windows: rows and states bit-identical\n",
                        fx.layer);
    }

    // 6. The prompt path, chunk() (prep fused, no stage, no qs): (a) the whole sequence in chunks with boundaries at
    // odd places (sizes 1, 2, 1, 7, 1, 28, 17, 39: inside and across tiles, conv history from hist and from the chunk);
    // (b) all T tokens in one chunk with flags 0 (chunk ignores flags); (c) two chunks of different slots in one launch
    // next to an idle slot. Rows r, o and every state after a chunk bit-identical to single-row decoding.
    {
        const int cuts[] = {0, 1, 3, 4, 11, 12, 40, 57, T};
        B.set_state(1, saved[0]);
        CK(cudaMemset(B.d_out2, 0xff, (size_t)T * RV * 4));
        CK(cudaMemset(B.d_odbg, 0xff, (size_t)T * RV * 4));
        int nchunks = 0;
        for (size_t c = 0; c + 1 < std::size(cuts); ++c) {
            B.chunk_round({Slot{cuts[c], cuts[c + 1] - cuts[c], 1, kInPlace, 0, {}}}, true, B.d_out2);
            size_t at = 0;
            expect(same_bits(B.get_state(1).data(), saved[cuts[c + 1]].data(), kStateFloats, &at),
                   "layer %d chunk [%d, %d): state differs from single steps (float %zu)", fx.layer, cuts[c],
                   cuts[c + 1], at);
            ++nchunks;
        }
        const std::vector<float> o2 = down(B.d_out2, (size_t)T * RV), od = down(B.d_odbg, (size_t)T * RV);
        expect(same_bits(o2.data(), out_seq.data(), (size_t)T * RV), "layer %d chunks: rows r differ", fx.layer);
        expect(same_bits(od.data(), o_seq.data(), (size_t)T * RV), "layer %d chunks: rows o differ", fx.layer);

        B.set_state(2, saved[0]);
        CK(cudaMemset(B.d_out2, 0xff, (size_t)T * RV * 4));
        B.chunk_round({Slot{0, T, 2, 0, 0, {}}}, true, B.d_out2);
        expect(same_bits(down(B.d_out2, (size_t)T * RV).data(), out_seq.data(), (size_t)T * RV),
               "layer %d one %d-row chunk: rows differ", fx.layer, T);
        expect(same_bits(B.get_state(2).data(), saved[T].data(), kStateFloats), "layer %d one %d-row chunk: state",
               fx.layer, T);

        std::vector<float> junk(kStateFloats, 0.5f);
        B.set_state(3, saved[0]);
        B.set_state(4, junk);
        B.set_state(5, saved[50]);
        CK(cudaMemset(B.d_out2, 0xff, (size_t)T * RV * 4));
        unsigned* words;   // with the row gate's progress words (Layer::done): every word ends at kRowsDone
        CK(cudaMalloc(&words, 3 * kHeads * 4));
        CK(cudaMemset(words, 0, 3 * kHeads * 4));
        B.chunk_round({Slot{0, 30, 3, kInPlace, 0, {}}, Slot{0, 0, 4, kInPlace, 0, {}}, Slot{50, 46, 5, kInPlace, 0, {}}},
                      true, B.d_out2, words);
        std::vector<unsigned> wv(3 * kHeads);
        CK(cudaMemcpy(wv.data(), words, wv.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaFree(words));
        expect(std::all_of(wv.begin(), wv.end(), [](unsigned v) { return v == 0x40000000u; }),
               "layer %d chunk: progress words not all done", fx.layer);
        const std::vector<float> o3 = down(B.d_out2, (size_t)T * RV);
        expect(same_bits(o3.data(), out_seq.data(), 30 * RV) &&
                   same_bits(o3.data() + 50 * RV, out_seq.data() + 50 * RV, 46 * RV),
               "layer %d two chunks in one launch: rows differ", fx.layer);
        expect(same_bits(B.get_state(3).data(), saved[30].data(), kStateFloats) &&
                   same_bits(B.get_state(5).data(), saved[96].data(), kStateFloats),
               "layer %d two chunks in one launch: states differ", fx.layer);
        expect(same_bits(B.get_state(4).data(), junk.data(), kStateFloats), "layer %d chunk: idle slot was written",
               fx.layer);
        bool rest = true;   // rows not in any slot are not written
        for (size_t i = 30 * RV; i < 50 * RV && rest; ++i) rest = std::isnan(o3[i]);
        expect(rest, "layer %d chunk: a row outside the slots was written", fx.layer);
        if (verbose)
            std::printf("  layer %d: prompt chunks (chunk()): %d chunks of 1..39 rows, one of %d rows, 2 slots + idle in "
                        "one launch: r, o and states bit-identical to single-row decoding\n",
                        fx.layer, nchunks, T);
    }
    // 7. The lazy commit (README "Lazy commit"): window A (buffer 0, keep k1, no commit), window B (buffer 1) replays
    // A's k1 kept rows before its own W2 rows (in place for W2 = 1), then a flush entry (nrows 0) replays B's k2 kept
    // rows. Rows of A and B equal single rows; the state after B (pending only, or with B's row in place) and after the
    // flush equals single steps (S and hist). Also: A with two leaves whose second is taken (palt), and a window with
    // one slot's own rows next to another slot's flush entry.
    {
        auto lazy = [](int row0, int nrows, int state, int flags, int nleaf, int buf, int pk, int prow0, int palt) {
            Slot s{row0, nrows, state, flags, 0, nleaf, 0};
            s.buf = buf, s.pkeep = pk, s.prow0 = prow0, s.palt = palt;
            return s;
        };
        int combos = 0;
        for (int W1 : {2, 3, 5, 8, 9, 16, 17, 32}) {
            std::vector<int> k1s = {1, 2, W1 / 2, W1};
            std::sort(k1s.begin(), k1s.end());
            k1s.erase(std::unique(k1s.begin(), k1s.end()), k1s.end());
            for (int k1 : k1s) {
                for (int W2 : {1, 4, 11})
                    for (int k2 : {1, W2}) {
                        if (W2 == 1 && k2 != 1) continue;
                        for (int rejected = 0; rejected < 2; ++rejected) {
                            if (rejected && k1 == W1) continue;
                            B.copy_rows(t0, t0, W1);
                            if (rejected) B.copy_rows(t0 + k1, (t0 + k1 + 29) % (T - W1), W1 - k1);
                            B.set_state(1, saved[t0]);
                            CK(cudaMemset(B.d_out2, 0xff, (size_t)T * RV * 4));
                            B.lazy_round({lazy(t0, W1, 1, 0, 0, 0, 0, 0, 1)}, true, B.d_out2);
                            const int nreal = rejected ? k1 : W1;
                            expect(same_bits(down(B.d_out2 + (size_t)t0 * RV, (size_t)nreal * RV).data(),
                                             out_seq.data() + (size_t)t0 * RV, (size_t)nreal * RV),
                                   "layer %d lazy W1=%d k1=%d: window A rows differ", fx.layer, W1, k1);
                            expect(same_bits(B.get_state(1).data(), saved[t0].data(), kStateFloats),
                                   "layer %d lazy W1=%d: window A wrote the state", fx.layer, W1);
                            const int t1 = t0 + k1;   // B's rows: the next tokens, at window rows t1.. (buffer 1)
                            B.copy_rows(t1, t1, W2);
                            CK(cudaMemset(B.d_out2, 0xff, (size_t)T * RV * 4));
                            B.lazy_round({lazy(t1, W2, 1, W2 == 1 ? kInPlace : 0, 0, 1, k1, t0, 1)}, true, B.d_out2);
                            expect(same_bits(down(B.d_out2 + (size_t)t1 * RV, (size_t)W2 * RV).data(),
                                             out_seq.data() + (size_t)t1 * RV, (size_t)W2 * RV),
                                   "layer %d lazy W1=%d k1=%d W2=%d%s: window B rows differ", fx.layer, W1, k1, W2,
                                   rejected ? " (rejected rows)" : "");
                            size_t at = 0;
                            const int done = W2 == 1 ? t1 + 1 : t1;
                            expect(same_bits(B.get_state(1).data(), saved[done].data(), kStateFloats, &at),
                                   "layer %d lazy W1=%d k1=%d W2=%d%s: state after B differs (float %zu)", fx.layer, W1,
                                   k1, W2, rejected ? " (rejected rows)" : "", at);
                            if (W2 > 1) {
                                B.lazy_round({lazy(0, 0, 1, 0, 0, 0, k2, t1, 1)}, true, B.d_out2);
                                expect(same_bits(B.get_state(1).data(), saved[t1 + k2].data(), kStateFloats, &at),
                                       "layer %d lazy W1=%d k1=%d W2=%d k2=%d: state after the flush differs (float %zu)",
                                       fx.layer, W1, k1, W2, k2, at);
                            }
                            ++combos;
                        }
                    }
            }
        }
        // A with leaves: rows [t0, other x (nchain - 1), other leaf, leaf = token t0 + 1]; the leaf is taken: keep 2,
        // the second kept row at offset palt = nchain + 1. Its row equals token t0 + 1's; B replays (t0, leaf).
        for (int nchain : {2, 4, 8}) {
            const int W1 = nchain + 2;
            B.copy_rows(t0, t0, 1);
            B.copy_rows(t0 + 1, 70, nchain);         // chain rows 1.. and leaf 0: other tokens
            B.copy_rows(t0 + nchain + 1, t0 + 1, 1);   // leaf 1: the real next token
            B.set_state(1, saved[t0]);
            CK(cudaMemset(B.d_out2, 0xff, (size_t)T * RV * 4));
            B.lazy_round({lazy(t0, W1, 1, 0, 2, 0, 0, 0, 1)}, true, B.d_out2);
            expect(same_bits(down(B.d_out2 + (size_t)(t0 + nchain + 1) * RV, RV).data(), out_seq.data() + (size_t)(t0 + 1) * RV, RV),
                   "layer %d lazy leaves nchain=%d: the leaf row differs", fx.layer, nchain);
            const int t1 = t0 + 2;
            B.copy_rows(t1, t1, 4);
            CK(cudaMemset(B.d_out2, 0xff, (size_t)T * RV * 4));
            B.lazy_round({lazy(t1, 4, 1, 0, 0, 1, 2, t0, nchain + 1)}, true, B.d_out2);
            expect(same_bits(down(B.d_out2 + (size_t)t1 * RV, 4 * RV).data(), out_seq.data() + (size_t)t1 * RV, 4 * RV),
                   "layer %d lazy leaves nchain=%d: window B rows differ", fx.layer, nchain);
            expect(same_bits(B.get_state(1).data(), saved[t1].data(), kStateFloats),
                   "layer %d lazy leaves nchain=%d: state after B differs", fx.layer, nchain);
            ++combos;
        }
        // Two slots: A holds both (slot 1: 6 rows keep 3 at t0; slot 2: 5 rows keep 5 at 60); B holds slot 1's next 3
        // rows and a flush entry of slot 2 (nrows 0). Then slot 1's state = 3 steps, slot 2's = 5 steps.
        {
            B.copy_rows(0, 0, T);
            B.set_state(1, saved[t0]);
            B.set_state(2, saved[60]);
            B.lazy_round({lazy(t0, 6, 1, 0, 0, 0, 0, 0, 1), lazy(60, 5, 2, 0, 0, 0, 0, 0, 1)}, true, B.d_out2);
            CK(cudaMemset(B.d_out2, 0xff, (size_t)T * RV * 4));
            B.lazy_round({lazy(t0 + 3, 3, 1, 0, 0, 1, 3, t0, 1), lazy(0, 0, 2, 0, 0, 1, 5, 60, 1)}, true, B.d_out2);
            expect(same_bits(down(B.d_out2 + (size_t)(t0 + 3) * RV, 3 * RV).data(), out_seq.data() + (size_t)(t0 + 3) * RV, 3 * RV),
                   "layer %d lazy two slots: rows differ", fx.layer);
            expect(same_bits(B.get_state(1).data(), saved[t0 + 3].data(), kStateFloats) &&
                       same_bits(B.get_state(2).data(), saved[65].data(), kStateFloats),
                   "layer %d lazy two slots: states differ", fx.layer);
            ++combos;
        }
        if (verbose)
            std::printf("  layer %d: lazy commit, %d window pairs (replay before own rows, in place, flush entries, a "
                        "taken leaf, two slots): rows and states bit-identical to single-row decoding\n",
                        fx.layer, combos);
    }
    const long long nf = g_fails - fails0;
    std::printf("check layer %d: %lld checks, %lld failed\n", fx.layer, g_checks - checks0, nf);
    return nf == 0;
}

// ------------------------------------------------------------------------------------------------------------------
// The chunked form (chunk_wy, src/kern/gdn README "Chunked form on tensor cores"). Not bit-identical, so checked within
// tolerances: against the serial chunk() on the same inputs (the fixture's real rows in a shuffled order, the start
// state = the FP64 reference state after T tokens: realistic magnitudes), at lengths that are and are not multiples of
// the 16-row run, with a snapshot point inside a run, with the state operand as one f16 half and as hi + lo halves;
// from S = 0 against the FP64 fixture itself; hist (a copy of m rows) exactly; the same launch twice gives the same
// bits; two slots and an idle one in one launch with progress words.
constexpr double kWyTolRms = 1e-2, kWyTolMax = 5e-2;   // relative to the reference's rms / largest value

bool wy_ok(const Err& e) { return e.rel_rms() <= kWyTolRms && e.rel_max() <= kWyTolMax; }

bool check_wy(const Fixture& fx) {
    const long long fails0 = g_fails, checks0 = g_checks;
    constexpr int kMaxC = 4096, kStates = 4;
    const int T = fx.T;
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    uint16_t* d_conv = dalloc<uint16_t>(fx.conv.size());
    uint16_t* d_alog = dalloc<uint16_t>(kHeads);
    uint16_t* d_dtb = dalloc<uint16_t>(kHeads);
    uint16_t* d_norm = dalloc<uint16_t>(kDim);
    up(d_conv, fx.conv);
    up(d_alog, fx.a_log);
    up(d_dtb, fx.dt_bias);
    up(d_norm, fx.norm);
    // inputs: row r = fixture row (37 r + 11) mod T (37 is prime to 96: every row, in another order each cycle)
    std::vector<float> m((size_t)kMaxC * kQkv), z((size_t)kMaxC * kValue), ba((size_t)kMaxC * 64);
    for (int r = 0; r < kMaxC; ++r) {
        const int src = (37 * r + 11) % T;
        std::memcpy(&m[(size_t)r * kQkv], &fx.m[(size_t)src * kQkv], kQkv * 4);
        std::memcpy(&z[(size_t)r * kValue], &fx.z[(size_t)src * kValue], kValue * 4);
        for (int h = 0; h < kHeads; ++h) {
            ba[(size_t)r * 64 + h] = fx.b[(size_t)src * kHeads + h];
            ba[(size_t)r * 64 + 32 + h] = fx.a[(size_t)src * kHeads + h];
        }
    }
    float* d_m = dalloc<float>(m.size());
    float* d_z = dalloc<float>(z.size());
    float* d_ba = dalloc<float>(ba.size());
    up(d_m, m);
    up(d_z, z);
    up(d_ba, ba);
    float* d_states = dalloc<float>((size_t)kStates * kStateFloats);
    float* d_snap = dalloc<float>(kStateFloats);
    float *d_out[2], *d_od[2];
    for (int i = 0; i < 2; ++i) d_out[i] = dalloc<float>((size_t)kMaxC * kValue), d_od[i] = dalloc<float>((size_t)kMaxC * kValue);
    Slot* d_slots = dalloc<Slot>(3);
    unsigned* d_done = dalloc<unsigned>(3 * kHeads);
    std::vector<float> s0(kStateFloats);   // the FP64 reference state after T tokens, as f32
    for (size_t i = 0; i < kStateS; ++i) s0[i] = (float)fx.S[i];
    for (size_t i = 0; i < 3 * (size_t)kQkv; ++i) s0[kStateS + i] = (float)fx.hist[i];
    auto set_state = [&](int i, const std::vector<float>& h) {
        CK(cudaMemcpy(d_states + (size_t)i * kStateFloats, h.data(), kStateBytes, cudaMemcpyHostToDevice));
    };
    auto get_state = [&](int i) { return down(d_states + (size_t)i * kStateFloats, kStateFloats); };
    // form: 0 chunk(), 1 chunk_wy one half, 2 chunk_wy hi + lo
    auto run = [&](int form, const std::vector<Slot>& tab, int k, unsigned* done = nullptr) {
        CK(cudaMemcpyAsync(d_slots, tab.data(), tab.size() * sizeof(Slot), cudaMemcpyHostToDevice, st));
        Layer L{};
        L.w = {d_conv, d_alog, d_dtb, d_norm};
        L.m = d_m, L.ld_m = kQkv, L.z = d_z, L.ld_z = kValue;
        L.b = d_ba, L.ld_b = 64, L.a = d_ba + 32, L.ld_a = 64;
        L.state_base = d_states, L.state_stride = kStateFloats;
        L.out = d_out[k], L.ld_out = kValue, L.o_debug = d_od[k];
        L.slots = d_slots, L.max_slots = (int)tab.size();
        L.snap = d_snap;
        L.done = done;
        CK(form == 0 ? chunk(L, st) : chunk_wy(L, st, true, form - 1));
        CK(cudaStreamSynchronize(st));
        CK(cudaGetLastError());
    };
    auto slot = [](int row0, int nrows, int state, int snap) {
        Slot s{};
        s.row0 = row0, s.nrows = nrows, s.state = state, s.flags = kInPlace, s.snap = snap;
        return s;
    };
    auto errs = [](const float* got, const float* want, size_t n) {
        Err e;
        for (size_t i = 0; i < n; ++i) e.add(got[i], want[i]);
        return e;
    };
    const size_t RV = kValue;
    struct Case {
        int C, snap;
    };
    const Case cases[] = {{16, 16}, {37, 21}, {300, 150}, {1000, 997}, {kMaxC, kMaxC - 3}};
    double worst_r = 0, worst_o = 0, worst_s = 0;
    for (const Case& c : cases) {
        // the serial scan: the reference of this case
        set_state(0, s0);
        CK(cudaMemset(d_snap, 0, kStateBytes));
        run(0, {slot(0, c.C, 0, c.snap)}, 0);
        const std::vector<float> r_a = down(d_out[0], (size_t)c.C * RV), o_a = down(d_od[0], (size_t)c.C * RV);
        const std::vector<float> s_a = get_state(0), n_a = down(d_snap, kStateFloats);
        for (int form = 1; form <= 2; ++form) {
            set_state(0, s0);
            CK(cudaMemset(d_snap, 0, kStateBytes));
            CK(cudaMemset(d_out[1], 0xff, (size_t)kMaxC * RV * 4));
            run(form, {slot(0, c.C, 0, c.snap)}, 1);
            const std::vector<float> r_b = down(d_out[1], (size_t)kMaxC * RV), o_b = down(d_od[1], (size_t)c.C * RV);
            const std::vector<float> s_b = get_state(0), n_b = down(d_snap, kStateFloats);
            const Err er = errs(r_b.data(), r_a.data(), (size_t)c.C * RV), eo = errs(o_b.data(), o_a.data(), (size_t)c.C * RV);
            const Err es = errs(s_b.data(), s_a.data(), kStateS), en = errs(n_b.data(), n_a.data(), kStateS);
            std::printf("  layer %d wy %s C=%4d snap %4d: r %.2e / %.2e, o %.2e / %.2e, S %.2e / %.2e, snapshot S "
                        "%.2e / %.2e (max / rms, relative)\n",
                        fx.layer, form == 2 ? "hi+lo" : "f16  ", c.C, c.snap, er.rel_max(), er.rel_rms(), eo.rel_max(),
                        eo.rel_rms(), es.rel_max(), es.rel_rms(), en.rel_max(), en.rel_rms());
            expect(wy_ok(er) && wy_ok(eo), "layer %d wy C=%d form %d: rows off (r %.2e / %.2e, o %.2e / %.2e)", fx.layer,
                   c.C, form, er.rel_max(), er.rel_rms(), eo.rel_max(), eo.rel_rms());
            expect(wy_ok(es) && wy_ok(en), "layer %d wy C=%d form %d: state off (S %.2e / %.2e, snap %.2e / %.2e)", fx.layer,
                   c.C, form, es.rel_max(), es.rel_rms(), en.rel_max(), en.rel_rms());
            expect(same_bits(s_b.data() + kStateS, s_a.data() + kStateS, 3 * (size_t)kQkv) &&
                       same_bits(n_b.data() + kStateS, n_a.data() + kStateS, 3 * (size_t)kQkv),
                   "layer %d wy C=%d form %d: hist differs", fx.layer, c.C, form);
            bool clean = true;   // rows after the chunk not written
            for (size_t i = (size_t)c.C * RV; i < r_b.size() && clean; ++i) clean = std::isnan(r_b[i]);
            expect(clean, "layer %d wy C=%d: rows after the chunk written", fx.layer, c.C);
            if (form == 1) {
                worst_r = std::max(worst_r, er.rel_max());
                worst_o = std::max(worst_o, eo.rel_max());
                worst_s = std::max(worst_s, es.rel_max());
            }
        }
    }
    // the same launch twice: the same bits (deterministic: fixed fragment and summation orders)
    {
        set_state(0, s0);
        run(1, {slot(0, 300, 0, 0)}, 0);
        const std::vector<float> r1 = down(d_out[0], 300 * RV), s1 = get_state(0);
        set_state(0, s0);
        run(1, {slot(0, 300, 0, 0)}, 1);
        expect(same_bits(down(d_out[1], 300 * RV).data(), r1.data(), 300 * RV) &&
                   same_bits(get_state(0).data(), s1.data(), kStateFloats),
               "layer %d wy: two equal launches differ", fx.layer);
    }
    // two slots (100 rows from state 1, 157 rows from state 3) and an idle one (state 2) in one launch, progress words
    {
        std::vector<float> s0b = s0;   // another start state for slot 3: the reference state scaled
        for (size_t i = 0; i < kStateS; ++i) s0b[i] = 0.5f * s0[i];
        const std::vector<Slot> tab = {slot(0, 100, 1, 0), slot(100, 0, 2, 0), slot(100, 157, 3, 0)};
        std::vector<float> st_a[2], r_a;
        for (int form = 0; form <= 1; ++form) {
            set_state(1, s0), set_state(2, s0), set_state(3, s0b);
            CK(cudaMemset(d_done, 0, 3 * kHeads * 4));
            run(form, tab, form, d_done);
            const std::vector<unsigned> dn = down(d_done, 3 * kHeads);
            bool all = true;
            for (unsigned w : dn) all = all && w == 0x40000000u;
            expect(all, "layer %d wy slots: form %d progress words not all done", fx.layer, form);
            expect(same_bits(get_state(2).data(), s0.data(), kStateFloats), "layer %d wy slots: form %d idle state written",
                   fx.layer, form);
            if (form == 0) {
                st_a[0] = get_state(1), st_a[1] = get_state(3), r_a = down(d_out[0], 257 * RV);
            } else {
                const Err er = errs(down(d_out[1], 257 * RV).data(), r_a.data(), 257 * RV);
                const Err e1 = errs(get_state(1).data(), st_a[0].data(), kStateS), e3 = errs(get_state(3).data(), st_a[1].data(), kStateS);
                std::printf("  layer %d wy two slots + idle: r %.2e / %.2e, S %.2e / %.2e and %.2e / %.2e\n", fx.layer,
                            er.rel_max(), er.rel_rms(), e1.rel_max(), e1.rel_rms(), e3.rel_max(), e3.rel_rms());
                expect(wy_ok(er) && wy_ok(e1) && wy_ok(e3), "layer %d wy slots: rows or states off", fx.layer);
            }
        }
    }
    // from S = 0 over the fixture's T rows in order, against the FP64 reference (both forms printed)
    {
        up(d_m, fx.m);   // rows 0..T-1 in order (the shuffled rows are not needed after this)
        up(d_z, fx.z);
        for (int r = 0; r < T; ++r)
            for (int h = 0; h < kHeads; ++h) {
                ba[(size_t)r * 64 + h] = fx.b[(size_t)r * kHeads + h];
                ba[(size_t)r * 64 + 32 + h] = fx.a[(size_t)r * kHeads + h];
            }
        up(d_ba, ba);
        for (int form = 0; form <= 2; ++form) {
            set_state(0, std::vector<float>(kStateFloats, 0.f));
            run(form, {slot(0, T, 0, 0)}, 0);
            const std::vector<float> r = down(d_out[0], (size_t)T * RV), o = down(d_od[0], (size_t)T * RV), s = get_state(0);
            Err er, eo, es;
            for (size_t i = 0; i < r.size(); ++i) er.add(r[i], fx.r[i]), eo.add(o[i], fx.o[i]);
            for (size_t i = 0; i < kStateS; ++i) es.add(s[i], fx.S[i]);
            std::printf("  layer %d %s from S = 0, %d rows, against FP64: r %.2e / %.2e, o %.2e / %.2e, S %.2e / %.2e\n",
                        fx.layer, form == 0 ? "chunk (serial)  " : form == 1 ? "chunk_wy f16    " : "chunk_wy hi+lo  ",
                        T, er.rel_max(), er.rel_rms(), eo.rel_max(), eo.rel_rms(), es.rel_max(), es.rel_rms());
            expect(wy_ok(er) && wy_ok(eo) && wy_ok(es), "layer %d form %d against FP64: off", fx.layer, form);
        }
    }
    std::printf("  layer %d wy, worst over the cases with one f16 half: r %.2e, o %.2e, S %.2e (max, relative; "
                "tolerance %.0e max, %.0e rms)\n",
                fx.layer, worst_r, worst_o, worst_s, kWyTolMax, kWyTolRms);
    for (void* p : {(void*)d_conv, (void*)d_alog, (void*)d_dtb, (void*)d_norm, (void*)d_m, (void*)d_z, (void*)d_ba,
                    (void*)d_states, (void*)d_snap, (void*)d_out[0], (void*)d_out[1],
                    (void*)d_od[0], (void*)d_od[1], (void*)d_slots, (void*)d_done})
        cudaFree(p);
    CK(cudaStreamDestroy(st));
    const long long nf = g_fails - fails0;
    std::printf("wy layer %d: %lld checks, %lld failed\n", fx.layer, g_checks - checks0, nf);
    return nf == 0;
}

// ------------------------------------------------------------------------------------------------------------------
// Speed: 30 layers (layer-0 weights, real inputs), `slots` slots of N rows each, captured as graphs with PDL:
// graph W = 30 x (prep, window), graph C = 30 x commit (keep = N). Best and median of 20 launches.
__global__ void raw_read(const uint4* __restrict__ p, size_t n, unsigned* out) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    unsigned acc = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint4 v = __ldcs(p + i);
        acc ^= v.x ^ v.w;
    }
    if (acc == 0x9E3779B9u) out[0] = acc;
}

// The SM clock while busy: one thread per SM counts clock64 over 2 ms of %globaltimer (ns).
__global__ void clock_probe(long long* out) {
    unsigned long long t0, t1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    const long long c0 = clock64();
    do {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
    } while (t1 - t0 < 2000000ull);
    const long long c1 = clock64();
    if (threadIdx.x == 0) out[blockIdx.x * 2] = c1 - c0, out[blockIdx.x * 2 + 1] = (long long)(t1 - t0);
}

// FP32 multiply-add rate: 16 independent chains per thread, scalar fma.rn.f32 or packed fma.rn.f32x2 (2 per instr).
template <bool PACKED>
__global__ void fma_probe(float* out, int iters, float a) {
    float x[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) x[i] = threadIdx.x * 1e-3f + i;
    for (int it = 0; it < iters; ++it) {
        if constexpr (PACKED) {
            const unsigned long long av = ((unsigned long long)__float_as_uint(a) << 32) | __float_as_uint(a);
#pragma unroll
            for (int i = 0; i < 16; i += 2) {
                unsigned long long v = ((unsigned long long)__float_as_uint(x[i + 1]) << 32) | __float_as_uint(x[i]);
                asm volatile("fma.rn.f32x2 %0, %0, %1, %1;" : "+l"(v) : "l"(av));
                x[i] = __uint_as_float((unsigned)v);
                x[i + 1] = __uint_as_float((unsigned)(v >> 32));
            }
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) x[i] = __fmaf_rn(x[i], a, a);
        }
    }
    float s = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) s += x[i];
    if (s == 1.2345f) out[0] = s;
}

struct Timing {
    double best_us, median_us;
};
template <class F>
Timing time_us(F&& fn, cudaStream_t s, int reps = 20) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    for (int i = 0; i < 3; ++i) fn();
    CK(cudaStreamSynchronize(s));
    std::vector<double> v;
    for (int r = 0; r < reps; ++r) {
        CK(cudaEventRecord(a, s));
        fn();
        CK(cudaEventRecord(b, s));
        CK(cudaEventSynchronize(b));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, a, b));
        v.push_back(ms * 1000.0);
    }
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    std::sort(v.begin(), v.end());
    return {v.front(), v[v.size() / 2]};
}

double g_ceiling = 0;   // GB/s of a plain read in this run

void speed(const Fixture& fx, int N, int slots, bool pdl_graph = true) {
    constexpr int NL = 30;
    const int rows = N * slots;
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    uint16_t* d_conv = dalloc<uint16_t>(fx.conv.size());
    uint16_t* d_alog = dalloc<uint16_t>(kHeads);
    uint16_t* d_dtb = dalloc<uint16_t>(kHeads);
    uint16_t* d_norm = dalloc<uint16_t>(kDim);
    up(d_conv, fx.conv);
    up(d_alog, fx.a_log);
    up(d_dtb, fx.dt_bias);
    up(d_norm, fx.norm);
    float* d_m = dalloc<float>((size_t)rows * kQkv);
    float* d_z = dalloc<float>((size_t)rows * kValue);
    float* d_ba = dalloc<float>((size_t)rows * 64);
    CK(cudaMemcpy(d_m, fx.m.data(), (size_t)rows * kQkv * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_z, fx.z.data(), (size_t)rows * kValue * 4, cudaMemcpyHostToDevice));
    float* d_states = dalloc<float>((size_t)slots * NL * kStateFloats);
    {
        std::vector<float> s0(kStateFloats);   // realistic magnitudes: the reference state after T tokens
        for (size_t i = 0; i < kStateS; ++i) s0[i] = (float)fx.S[i];
        for (size_t i = 0; i < 3 * (size_t)kQkv; ++i) s0[kStateS + i] = (float)fx.hist[i];
        for (int i = 0; i < slots * NL; ++i)
            CK(cudaMemcpy(d_states + (size_t)i * kStateFloats, s0.data(), kStateBytes, cudaMemcpyHostToDevice));
    }
    float* d_stage = dalloc<float>((size_t)NL * rows * kRowFloats);
    float* d_qs = dalloc<float>((size_t)rows * 2048);
    float* d_out = dalloc<float>((size_t)rows * kValue);
    Slot* d_slots = dalloc<Slot>(slots);
    std::vector<Slot> tab;
    for (int s = 0; s < slots; ++s) tab.push_back(Slot{s * N, N, s, N == 1 ? kInPlace : 0, N, {}});
    up(d_slots, tab);
    std::vector<float> ba((size_t)rows * 64);
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < kHeads; ++h) {
            ba[(size_t)r * 64 + h] = fx.b[(size_t)r * kHeads + h];
            ba[(size_t)r * 64 + 32 + h] = fx.a[(size_t)r * kHeads + h];
        }
    up(d_ba, ba);
    auto layer = [&](int l) {
        Layer L{};
        L.w = {d_conv, d_alog, d_dtb, d_norm};
        L.m = d_m;
        L.ld_m = kQkv;
        L.z = d_z;
        L.ld_z = kValue;
        L.b = d_ba;
        L.ld_b = 64;
        L.a = d_ba + 32;
        L.ld_a = 64;
        L.state_base = d_states + (size_t)l * kStateFloats;   // slot-major: [slot][layer]
        L.state_stride = (size_t)NL * kStateFloats;
        L.stage = d_stage + (size_t)l * rows * kRowFloats;
        L.qs = d_qs;
        L.out = d_out;
        L.ld_out = kValue;
        L.o_debug = nullptr;
        L.slots = d_slots;
        L.max_slots = slots;
        return L;
    };
    // mode bits: 1 prep, 2 window, 4 commit
    auto capture = [&](int mode) {
        cudaGraph_t g;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        for (int l = 0; l < NL; ++l) {
            const Layer L = layer(l);
            if (mode & 1) CK(prep(L, rows, st, pdl_graph));
            if (mode & 2) CK(window(L, st, pdl_graph));
            if (mode & 4) CK(commit(L, st, pdl_graph));
        }
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&ge, g, 0));
        CK(cudaGraphDestroy(g));
        return ge;
    };
    cudaGraphExec_t gw = capture(3), gc = capture(4), gp = capture(1), gwo = capture(2);
    const Timing tw = time_us([&] { CK(cudaGraphLaunch(gw, st)); }, st);
    const Timing tp = time_us([&] { CK(cudaGraphLaunch(gp, st)); }, st);
    const Timing two = time_us([&] { CK(cudaGraphLaunch(gwo, st)); }, st);
    Timing tc{0, 0};
    if (N > 1) tc = time_us([&] { CK(cudaGraphLaunch(gc, st)); }, st);
    CK(cudaGetLastError());
    // State bytes per layer and slot: the window reads S and hist; in place it also writes them. The commit reads and
    // writes S and hist.
    const double sh = (double)kStateS * 4 + 3.0 * kQkv * 4;
    const double bw = slots * (N == 1 ? 2 * sh : sh), bc = slots * 2 * sh;
    std::printf("RESULT gdn%s N=%d slots=%d | window+prep %6.2f us/layer (median %6.2f) %6.1f GB/s state",
                pdl_graph ? "" : " nopdl", N, slots, tw.best_us / NL,
                tw.median_us / NL, bw / (tw.best_us / NL) / 1e3);
    if (N > 1)
        std::printf(" | commit %6.2f us/layer (median %6.2f) %6.1f GB/s | round %6.2f us/layer", tc.best_us / NL,
                    tc.median_us / NL, bc / (tc.best_us / NL) / 1e3, (tw.best_us + tc.best_us) / NL);
    std::printf(" | byte model %5.2f us/layer at %.0f GB/s | alone: prep %5.2f window %5.2f\n",
                (N == 1 ? bw : bw + bc) / g_ceiling / 1e3, g_ceiling, tp.best_us / NL, two.best_us / NL);
    std::fflush(stdout);
    CK(cudaGraphExecDestroy(gw));
    CK(cudaGraphExecDestroy(gc));
    CK(cudaGraphExecDestroy(gp));
    CK(cudaGraphExecDestroy(gwo));
    for (void* p : {(void*)d_conv, (void*)d_alog, (void*)d_dtb, (void*)d_norm, (void*)d_m, (void*)d_z, (void*)d_ba,
                    (void*)d_states, (void*)d_stage, (void*)d_qs, (void*)d_out, (void*)d_slots})
        cudaFree(p);
    CK(cudaStreamDestroy(st));
}

// Prompt speed: one slot reads a chunk of C rows (the fixture's rows repeated), NL layers (layer-0 weights, own states)
// in one graph with PDL: (a) prep + in-place window, the path before chunk(); (b) chunk(); then the chunked form
// chunk_wy (one f16 half, hi + lo). Best of a few launches.
// Byte model per token and layer: m and z read, r written (64 KB); the state (4.4 MB per chunk) is not in it.
void prompt_speed(const Fixture& fx, int C, bool with_wy = true) {
    constexpr int NL = 4;
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    uint16_t* d_conv = dalloc<uint16_t>(fx.conv.size());
    uint16_t* d_alog = dalloc<uint16_t>(kHeads);
    uint16_t* d_dtb = dalloc<uint16_t>(kHeads);
    uint16_t* d_norm = dalloc<uint16_t>(kDim);
    up(d_conv, fx.conv);
    up(d_alog, fx.a_log);
    up(d_dtb, fx.dt_bias);
    up(d_norm, fx.norm);
    std::vector<float> m((size_t)C * kQkv), z((size_t)C * kValue), ba((size_t)C * 64);
    for (int r = 0; r < C; ++r) {
        const int src = r % fx.T;
        std::memcpy(&m[(size_t)r * kQkv], &fx.m[(size_t)src * kQkv], kQkv * 4);
        std::memcpy(&z[(size_t)r * kValue], &fx.z[(size_t)src * kValue], kValue * 4);
        for (int h = 0; h < kHeads; ++h) {
            ba[(size_t)r * 64 + h] = fx.b[(size_t)src * kHeads + h];
            ba[(size_t)r * 64 + 32 + h] = fx.a[(size_t)src * kHeads + h];
        }
    }
    float* d_m = dalloc<float>(m.size());
    float* d_z = dalloc<float>(z.size());
    float* d_ba = dalloc<float>(ba.size());
    up(d_m, m);
    up(d_z, z);
    up(d_ba, ba);
    float* d_states = dalloc<float>((size_t)NL * kStateFloats);
    float* d_stage = dalloc<float>((size_t)C * kRowFloats);   // shared by the layers: timing only
    float* d_qs = dalloc<float>((size_t)C * 2048);
    float* d_out = dalloc<float>((size_t)C * kValue);
    Slot* d_slots = dalloc<Slot>(1);
    up(d_slots, std::vector<Slot>{Slot{0, C, 0, kInPlace, 0, {}}});
    auto layer = [&](int l) {
        Layer L{};
        L.w = {d_conv, d_alog, d_dtb, d_norm};
        L.m = d_m;
        L.ld_m = kQkv;
        L.z = d_z;
        L.ld_z = kValue;
        L.b = d_ba;
        L.ld_b = 64;
        L.a = d_ba + 32;
        L.ld_a = 64;
        L.state_base = d_states + (size_t)l * kStateFloats;
        L.state_stride = kStateFloats;
        L.stage = d_stage;
        L.qs = d_qs;
        L.out = d_out;
        L.ld_out = kValue;
        L.o_debug = nullptr;
        L.slots = d_slots;
        L.max_slots = 1;
        return L;
    };
    // kind: 0 prep + window, 1 chunk, 2 chunk_wy, 3 chunk_wy hi + lo
    auto capture = [&](int kind) {
        cudaGraph_t g;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        for (int l = 0; l < NL; ++l) {
            const Layer L = layer(l);
            if (kind == 1) {
                CK(chunk(L, st));
            } else if (kind >= 2) {
                CK(chunk_wy(L, st, true, kind == 3 ? 1 : 0));
            } else {
                CK(prep(L, C, st));
                CK(window(L, st));
            }
        }
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&ge, g, 0));
        CK(cudaGraphDestroy(g));
        return ge;
    };
    cudaGraphExec_t ga = capture(0), gb = capture(1);
    const int reps = C >= 1024 ? 5 : 10;
    const Timing ta = time_us([&] { CK(cudaGraphLaunch(ga, st)); }, st, reps);
    const Timing tb = time_us([&] { CK(cudaGraphLaunch(gb, st)); }, st, reps);
    CK(cudaGetLastError());
    double tk[4] = {};   // best us per token and layer of kinds 2..3
    for (int kind = 2; kind <= (with_wy ? 3 : 1); ++kind) {
        cudaGraphExec_t gk = capture(kind);
        tk[kind] = time_us([&] { CK(cudaGraphLaunch(gk, st)); }, st, reps).best_us / NL / C;
        CK(cudaGraphExecDestroy(gk));
    }
    CK(cudaGetLastError());
    const double per_a = ta.best_us / NL / C, per_b = tb.best_us / NL / C;
    const double bytes = (double)(kQkv + kValue + kValue) * 4;
    std::printf("RESULT gdn prompt C=%4d | prep+window %6.3f us/token/layer | chunk %6.3f us/token/layer (median %6.3f), "
                "%5.2f us/token for 30 layers (%.0f tok/s GDN alone), %.0f GB/s of m, z, r | byte model %5.3f\n",
                C, per_a, per_b, tb.median_us / NL / C, per_b * 30, 1e6 / (per_b * 30), bytes / (per_b * 1e3),
                bytes / g_ceiling / 1e3);
    if (with_wy)
        std::printf("RESULT gdn prompt C=%4d us/token/layer | chunk %6.3f | chunk_wy %6.3f (%.2fx), hi+lo %6.3f (%.2fx) | "
                    "chunk_wy %5.2f us/token for 30 layers\n",
                    C, per_b, tk[2], per_b / tk[2], tk[3], per_b / tk[3], tk[2] * 30);
    std::fflush(stdout);
    CK(cudaGraphExecDestroy(ga));
    CK(cudaGraphExecDestroy(gb));
    for (void* p : {(void*)d_conv, (void*)d_alog, (void*)d_dtb, (void*)d_norm, (void*)d_m, (void*)d_z, (void*)d_ba,
                    (void*)d_states, (void*)d_stage, (void*)d_qs, (void*)d_out, (void*)d_slots})
        cudaFree(p);
    CK(cudaStreamDestroy(st));
}

void measure_ceiling() {
    const size_t bytes = (size_t)512 << 20;
    uint4* p = dalloc<uint4>(bytes / 16);
    unsigned* o = dalloc<unsigned>(1);
    int sms = 0;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    const Timing t = time_us([&] { raw_read<<<sms * 16, 512>>>(p, bytes / 16, o); }, nullptr, 10);
    g_ceiling = bytes / t.best_us / 1e3;
    int khz = 0;
    CK(cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, 0));
    std::printf("RESULT raw read (ceiling) %.1f GB/s best (512 MB); %d SMs, clock attribute %.2f GHz\n", g_ceiling, sms,
                khz / 1e6);
    cudaFree(p);
    cudaFree(o);
    long long* d_clk = dalloc<long long>(2 * sms);
    for (int i = 0; i < 3; ++i) clock_probe<<<sms, 32>>>(d_clk);
    CK(cudaDeviceSynchronize());
    const std::vector<long long> clk = down(d_clk, 2 * (size_t)sms);
    double ghz = 0;
    for (int i = 0; i < sms; ++i) ghz += (double)clk[2 * i] / (double)clk[2 * i + 1] / sms;
    std::printf("RESULT SM clock while busy %.3f GHz (clock64 over 2 ms of globaltimer, mean of %d SMs)\n", ghz, sms);
    for (bool packed : {false, true}) {   // FP32 multiply-adds per clock and SM
        const int iters = 4096, threads = 1024;
        float* d_o = dalloc<float>(1);
        auto run = [&] {
            if (packed) fma_probe<true><<<sms * 2, threads>>>(d_o, iters, 0.999f);
            else fma_probe<false><<<sms * 2, threads>>>(d_o, iters, 0.999f);
        };
        const Timing t = time_us(run, nullptr, 5);
        const double fmas = 2.0 * sms * threads * (double)iters * 16;
        std::printf("RESULT FP32 %s: %.1f fma per clock and SM (%.2f T fma/s)\n", packed ? "fma.rn.f32x2" : "fma.rn.f32",
                    fmas / (t.best_us * 1e-6) / (ghz * 1e9) / sms, fmas / (t.best_us * 1e-6) / 1e12);
        cudaFree(d_o);
    }
    cudaFree(d_clk);
}

}   // namespace

int main(int argc, char** argv) {
    bool do_check = false, do_speed = false, do_wy = false;
    int prof_rows = 0, prompt_rows = 0;
    std::string dir = std::string(FP4_REPO_DIR) + "/tests/kern/gdn/data";
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "check")) do_check = true;
        else if (!std::strcmp(argv[i], "speed")) do_speed = true;
        else if (!std::strcmp(argv[i], "wy")) do_wy = true;
        else if (!std::strcmp(argv[i], "prof") && i + 1 < argc) prof_rows = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "prompt") && i + 1 < argc) prompt_rows = std::atoi(argv[++i]);
        else dir = argv[i];
    }
    if (!do_check && !do_speed && !do_wy) do_check = do_speed = do_wy = true;
    Fixture fx[2];
    for (int l = 0; l < 2; ++l) {
        const std::string p = dir + "/gdn_L" + std::to_string(l) + ".bin";
        if (!load_fixture(p, fx[l])) {
            std::printf("FAIL cannot read %s (run make_fixture.py)\n", p.c_str());
            return 1;
        }
    }
    if (prof_rows != 0) {   // for Nsight Compute: rounds of one slot, no checks, no result
        Bench B(fx[0]);
        const int n = std::min(std::abs(prof_rows), fx[0].T);
        for (int rep = 0; rep < 2; ++rep) {
            if (prof_rows > 0) B.round({Slot{0, n, 0, n == 1 ? kInPlace : 0, n, {}}}, false, B.d_out);
            else B.chunk_round({Slot{0, n, 0, kInPlace, 0, {}}}, false, B.d_out);
        }
        std::printf("prof: 2 %s of %d rows done (not a test)\n", prof_rows > 0 ? "rounds" : "chunks", n);
        return 0;
    }
    if (prompt_rows > 0) {   // for Nsight Compute and quick comparisons: prompt timing only, no checks
        measure_ceiling();
        prompt_speed(fx[0], prompt_rows);
        std::printf("prompt: timing only, not a test\n");
        return 0;
    }
    // Correctness first, always: speed numbers of kernels that are not proven are not printed.
    bool ok = true;
    if (do_check || do_speed)   // speed numbers only after the exactness checks
        for (int l = 0; l < 2; ++l) ok = check(fx[l], true) && ok;
    if (do_wy)
        for (int l = 0; l < 2; ++l) ok = check_wy(fx[l]) && ok;
    if (!ok) {
        std::printf("FAILED: %lld of %lld checks\n", g_fails, g_checks);
        return 1;
    }
    if (do_speed) {
        measure_ceiling();
        for (int N : {1, 4, 8, 16, 32}) speed(fx[0], N, 1);
        for (int N : {1, 4}) speed(fx[0], N, 4);
        for (int C : {64, 256, 1024, 4096}) prompt_speed(fx[0], C, do_wy);   // chunk_wy only once checked
    } else if (do_wy) {
        measure_ceiling();
        for (int C : {1024, 4096}) prompt_speed(fx[0], C);
    }
    std::printf("PASSED: %lld checks\n", g_checks);
    return 0;
}
