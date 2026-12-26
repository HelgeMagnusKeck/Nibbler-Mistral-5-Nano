// kern_gdp_tests: the GDP kernel (src/kern/gdp) against an FP64 CPU reference written from docs/nano/02-gdp.md
// section 4 (random weights and inputs), prompt == single-row decode bit for bit, chunked prompts, batched decode with
// a row -> state table, input and output formats, the window form (the state after every row, for speculative
// rollback), the W8A8 group codes of the output (q8) against kern/prod's quantizer, the lazy commit (pending rows
// replayed from staged rows: windows of 1..33 rows, every kept count, several slots, flushes, decode launches, both
// lazy forms and form switches), a4_follow's A4 rows beside the prompt launch against kern/prod's pass, the chunked
// form (prompt_chunked) against FP64 and the serial one, then the decode, window, prompt and a4_follow timings.
// Exit 0 only if every check passed.
//   kern_gdp_tests [check] [speed] [prof] [follow] [wy]   (none named: check + speed; prof: two launches for Nsight Compute;
//   follow: only speed's a4_follow part; wy: only the chunked form's checks and its times beside the split kernel's)
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "src/kern/gdp/gdp.h"
#include "src/kern/prod/k8.h"
#include "src/kern/prod/prod.h"

using namespace fp4::gdp;

#define CK(x)                                                                                                    \
    do {                                                                                                         \
        cudaError_t e_ = (x);                                                                                    \
        if (e_ != cudaSuccess) {                                                                                 \
            std::printf("FAIL %s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));                \
            std::exit(1);                                                                                        \
        }                                                                                                        \
    } while (0)

namespace {

int g_fail = 0;
int g_checks = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        std::printf("  FAIL %s\n", what);
    }
}

// ---- bf16 on the host ----
uint16_t f2bf(float x) {   // round to nearest even (finite values)
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
float bf2f(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}
double rbf16d(double x) {   // double straight to the nearest bf16 (8 significant bits), ties to even
    if (x == 0.0 || !std::isfinite(x)) return x;
    int e;
    const double m = std::frexp(x, &e);
    return std::ldexp(std::nearbyint(m * 256.0) / 256.0, e);
}
// Distance of x to the nearest bf16 rounding tie, relative to |x|: below ~2^-22 the GPU's f32 conv / SiLU and this
// FP64 reference may round to different bf16 neighbours (one bf16 step, 2^-8 relative, in one channel).
double tie_dist(double x) {
    if (x == 0.0 || !std::isfinite(x)) return 1.0;
    int e;
    const double m = std::frexp(x, &e) * 256.0;   // [128, 256)
    const double f = m - std::floor(m);
    return std::fabs(f - 0.5) / std::fabs(m);
}
long long g_near_ties = 0, g_conv_values = 0;

// ---- model inputs ----
constexpr int kM = kConv;           // stacked q | k | v row
constexpr int kAB = kA + kB;        // stacked a | b row

struct HostW {
    std::vector<uint16_t> qc, kc, vc, alog, dtb, onorm;
};

struct Rows {   // bf16 bits, stacked
    int n = 0;
    std::vector<uint16_t> m, z, ab;
};

double silu_d(double x) { return x / (1.0 + std::exp(-x)); }

// ---- FP64 reference of spec 02 section 4 (one token) ----
struct RefState {
    std::vector<double> S = std::vector<double>(kStateS, 0.0);   // [h][d][i]
    std::vector<float> hist = std::vector<float>(3 * (size_t)kConv, 0.0f);
};

void ref_token(const HostW& w, const uint16_t* m, const uint16_t* z, const uint16_t* ab, RefState& st, double* n_out,
               double* o_out, bool round_o) {
    // Step 2: conv over the raw inputs (zeros before the first token), SiLU, bf16.
    std::vector<double> y(kConv);
    for (int c = 0; c < kConv; ++c) {
        const uint16_t* wp = c < kQ ? &w.qc[(size_t)c * 4] : c < kQ + kK ? &w.kc[(size_t)(c - kQ) * 4]
                                                                          : &w.vc[(size_t)(c - kQ - kK) * 4];
        const double x = bf2f(m[c]);
        const double u = bf2f(wp[0]) * (double)st.hist[c] + bf2f(wp[1]) * (double)st.hist[kConv + c] +
                         bf2f(wp[2]) * (double)st.hist[2 * kConv + c] + bf2f(wp[3]) * x;
        const double sv = silu_d(u);
        g_near_ties += tie_dist(sv) < 0x1p-22;
        ++g_conv_values;
        y[c] = rbf16d(sv);
        st.hist[c] = st.hist[kConv + c];
        st.hist[kConv + c] = st.hist[2 * kConv + c];
        st.hist[2 * kConv + c] = (float)x;
    }
    const double scale = 1.0 / std::sqrt(128.0);
    for (int h = 0; h < kHeads; ++h) {
        // Step 3 + 4: split, L2 norms.
        double qs[kDk], kn[kUpd][kDk], v[kUpd][kDv];
        double ss = 0.0;
        for (int i = 0; i < kDk; ++i) ss += y[h * kDk + i] * y[h * kDk + i];
        for (int i = 0; i < kDk; ++i) qs[i] = y[h * kDk + i] / std::sqrt(ss + 1e-6) * scale;
        for (int j = 0; j < kUpd; ++j) {
            const double* kr = &y[kQ + (size_t)(h * kUpd + j) * kDk];
            double sk = 0.0;
            for (int i = 0; i < kDk; ++i) sk += kr[i] * kr[i];
            for (int i = 0; i < kDk; ++i) kn[j][i] = kr[i] / std::sqrt(sk + 1e-6);
            for (int d = 0; d < kDv; ++d) v[j][d] = y[kQ + kK + (size_t)(h * kUpd + j) * kDv + d];
        }
        // Step 5: gates.
        const double x = (double)bf2f(ab[h]) + (double)bf2f(w.dtb[h]);
        const double sp = x > 20.0 ? x : std::log1p(std::exp(x));
        const double g = -std::exp((double)bf2f(w.alog[h])) * sp;
        double beta[kUpd];
        for (int j = 0; j < kUpd; ++j) beta[j] = 1.0 / (1.0 + std::exp(-(double)bf2f(ab[kA + h * kUpd + j])));
        // Step 6: decay once, three sequential updates, read.
        double* S = &st.S[(size_t)h * kDv * kDk];
        const double eg = std::exp(g);
        for (int e = 0; e < kDv * kDk; ++e) S[e] *= eg;
        for (int j = 0; j < kUpd; ++j) {
            for (int d = 0; d < kDv; ++d) {
                double p = 0.0;
                for (int i = 0; i < kDk; ++i) p += S[d * kDk + i] * kn[j][i];
                const double u = beta[j] * (v[j][d] - p);
                for (int i = 0; i < kDk; ++i) S[d * kDk + i] += u * kn[j][i];
            }
        }
        double o[kDv], r[kDv], s2 = 0.0;
        for (int d = 0; d < kDv; ++d) {
            double acc = 0.0;
            for (int i = 0; i < kDk; ++i) acc += S[d * kDk + i] * qs[i];
            o[d] = acc;
            if (o_out) o_out[h * kDv + d] = acc;
        }
        // Step 7: gate first, then the RMS norm over the head's 64.
        for (int d = 0; d < kDv; ++d) {
            const double od = round_o ? rbf16d(o[d]) : o[d];
            r[d] = od * silu_d(bf2f(z[h * kDv + d]));
            s2 += r[d] * r[d];
        }
        const double inv = 1.0 / std::sqrt(s2 / kDv + 1e-5);
        for (int d = 0; d < kDv; ++d) n_out[h * kDv + d] = r[d] * inv * bf2f(w.onorm[h * kDv + d]);
    }
}

// ---- error statistics ----
struct Err {
    double max_abs = 0, max_ref = 0, s2 = 0, r2 = 0;
    void add(double got, double ref) {
        const double e = std::fabs(got - ref);
        max_abs = std::max(max_abs, e);
        max_ref = std::max(max_ref, std::fabs(ref));
        s2 += e * e;
        r2 += ref * ref;
    }
    double rel_max() const { return max_ref > 0 ? max_abs / max_ref : max_abs; }
    double rel_rms() const { return r2 > 0 ? std::sqrt(s2 / r2) : std::sqrt(s2); }
};

void report(const char* what, const Err& e, double tol_max, double tol_rms) {
    std::printf("  %-44s max %.2e  rms %.2e  (of max %.3g; tol %.0e / %.0e)\n", what, e.rel_max(), e.rel_rms(),
                e.max_ref, tol_max, tol_rms);
    check(e.rel_max() <= tol_max && e.rel_rms() <= tol_rms, what);
}

template <class T>
bool same(const std::vector<T>& a, const std::vector<T>& b, const char* what) {
    ++g_checks;
    if (a.size() != b.size() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) != 0) {
        size_t i = 0;
        while (i < std::min(a.size(), b.size()) && std::memcmp(&a[i], &b[i], sizeof(T)) == 0) ++i;
        std::printf("  FAIL %s: differs (first at element %zu of %zu)\n", what, i, a.size());
        ++g_fail;
        return false;
    }
    return true;
}

// ---- device side ----
struct Dev {
    uint16_t *qc, *kc, *vc, *alog, *dtb, *onorm;
    uint16_t *m, *z, *ab;   // bf16 rows
    float *mf, *zf, *abf;   // f32 rows (format test)
    float *out, *o;
    uint16_t* out16;
    float* state;
    int32_t* table;         // row_state or Seq, mapped
    int rows, slots;
};

template <class T>
T* dalloc(size_t n) {
    T* p;
    CK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}
template <class T>
void up(T* d, const std::vector<T>& h) {
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
}
template <class T>
std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

Layer make_layer(const Dev& D, int row_off, bool f32_in, bool out16) {
    Layer L{};
    L.w = {D.qc, D.kc, D.vc, D.alog, D.dtb, D.onorm};
    if (f32_in) {
        L.in = Fmt::f32;
        const float* m = D.mf + (size_t)row_off * kM;
        L.q = m, L.k = m + kQ, L.v = m + kQ + kK;
        L.z = D.zf + (size_t)row_off * kZ;
        L.a = D.abf + (size_t)row_off * kAB, L.b = D.abf + (size_t)row_off * kAB + kA;
    } else {
        L.in = Fmt::bf16;
        const uint16_t* m = D.m + (size_t)row_off * kM;
        L.q = m, L.k = m + kQ, L.v = m + kQ + kK;
        L.z = D.z + (size_t)row_off * kZ;
        L.a = D.ab + (size_t)row_off * kAB, L.b = D.ab + (size_t)row_off * kAB + kA;
    }
    L.ld_q = L.ld_k = L.ld_v = kM;
    L.ld_z = kZ;
    L.ld_a = L.ld_b = kAB;
    L.state_base = D.state;
    L.state_stride = kStateFloats;
    if (out16) {
        L.out16 = D.out16 + (size_t)row_off * kOut;
        L.ld_out16 = kOut;
    } else {
        L.out = D.out + (size_t)row_off * kOut;
        L.ld_out = kOut;
    }
    L.o_debug = D.o + (size_t)row_off * kOut;
    L.ld_o = kOut;
    return L;
}

// Host copy of the GPU state of one slot.
std::vector<float> get_state(const Dev& D, int slot) {
    return down(D.state + (size_t)slot * kStateFloats, kStateFloats);
}

void compare_state(const std::vector<float>& g, const RefState& r, Err& eS, int& hist_bad) {
    for (size_t e = 0; e < kStateS; ++e) eS.add(g[e], r.S[e]);
    const uint16_t* hb = reinterpret_cast<const uint16_t*>(g.data() + kStateS);
    for (size_t c = 0; c < 3 * (size_t)kConv; ++c)
        if (bf2f(hb[c]) != r.hist[c]) ++hist_bad;
}

void run_prompt(const Dev& D, const Layer& L, const std::vector<Seq>& seqs) {
    std::memcpy(D.table, seqs.data(), seqs.size() * sizeof(Seq));
    CK(prompt(L, reinterpret_cast<const Seq*>(D.table), (int)seqs.size(), 0, false));
    CK(cudaDeviceSynchronize());
}
void run_decode(const Dev& D, const Layer& L, const std::vector<int32_t>& rs) {
    std::memcpy(D.table, rs.data(), rs.size() * sizeof(int32_t));
    CK(decode(L, D.table, (int)rs.size(), 0, false));
    CK(cudaDeviceSynchronize());
}

// Section 9 (src/nano README "GDP lazy commit"). Three slots with two state banks each run rounds of windows as
// src/nano's step() and accept() do, in three forms: 0 eager (each row's state in its bank, windows of at most 2
// rows; Forward::gdp_lazy off), 1 (the last row's state into the other bank, rows staged, fewer kept: pending; src/nano
// measured it and kept form 2, but its tables, a stored row beside staging and pending rows, stay legal), 2 (no row
// stored, the kept rows always pending, committed by the next window before its own rows: Forward::gdp_lazy). A window's rows: the first
// `keep` are the slot's true next rows, the rest other rows (refused drafts). Reference: per slot a state fed only its
// true rows by prompt_cta (decode's kernel). Checked: every kept row's output == the reference's (so every replay left
// the state of the true prefix), and after a flush (a window launch with no rows of its own: one slot in the run, all
// slots in one launch at the end, as Forward's) the state itself == the reference's, bit for bit. Rounds also run 1-row decode launches with pending rows, slots left out of a
// launch (their staged rows must survive the others' staging), 1-row windows, early state reads with PDL, and random
// switches between the forms.
void lazy_checks(Dev& D) {
    std::printf("9. lazy commit: 3 slots x 2 banks, windows of 1..33 rows with every kept count (forms 1, 2), forms switched\n"
                "   at random (0, 1, 2; windows of 1-2 rows), decode launches, slots left out, flushes: against a reference fed\n"
                "   only the true rows (kept outputs, flushed states bit for bit)\n");
    constexpr int kNS = 3, kWmax = 33, kScratch = 900, kSrcRows = 880, kBanks = 2;
    constexpr int kBankBase = 70, kRefBase = 80;   // state indices: slot s bank k at 70 + 2 s + k; reference 80 + s
    const size_t sbytes = kStateFloats * 4;
    const int ld_stage = kStageRow;   // the least: kern/gdp's layout must fit it exactly
    uint16_t* stage = dalloc<uint16_t>((size_t)kNS * kWmax * ld_stage);
    CK(cudaMemset(stage, 0xFF, (size_t)kNS * kWmax * ld_stage * 2));   // NaN bits: a replay of an unstaged value shows
    int32_t* const t_seq = D.table, *const t_out = D.table + 64, *const t_pend = D.table + 256, *const t_rows = D.table + 320;
    const Layer base = make_layer(D, kScratch, true, false);   // f32 rows, as the engine's
    std::mt19937 rng(9009);
    // copies source row `src` (of the f32 rows) to scratch row `dst`
    auto put_row = [&](int dst, int src) {
        const size_t d = (size_t)(kScratch + dst), q = (size_t)src;
        CK(cudaMemcpy(D.mf + d * kM, D.mf + q * kM, kM * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(D.zf + d * kZ, D.zf + q * kZ, kZ * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(D.abf + d * kAB, D.abf + q * kAB, kAB * 4, cudaMemcpyDeviceToDevice));
    };
    auto true_row = [](int s, int p) { return (37 * s + 5 * p + p / 7) % kSrcRows; };
    auto junk_row = [](int s, int p, int j) { return (311 + 101 * s + 13 * p + 29 * j) % kSrcRows; };
    for (int run = 0; run < 3; ++run) {   // run 0: form 1, run 1: form 2, run 2: forms switched at random (0, 1, 2)
        CK(cudaMemset(D.state + (size_t)kBankBase * kStateFloats, 0, sbytes * 2 * kNS));
        CK(cudaMemset(D.state + (size_t)kRefBase * kStateFloats, 0, sbytes * kNS));
        int bank[kNS] = {}, pend[kNS] = {}, pos[kNS] = {};
        // (W, keep) pairs: every W 2..33 with every keep 1..W, dealt to the slots in turn; run 2 windows of up to 2
        std::vector<std::pair<int, int>> pairs;
        if (run < 2) {
            for (int W = 2; W <= kWmax; ++W)
                for (int k = 1; k <= W; ++k) pairs.push_back({W, k});
        } else {
            for (int i = 0; i < 240; ++i) pairs.push_back({1 + (int)(rng() % 2), 0});
        }
        std::shuffle(pairs.begin(), pairs.end(), rng);
        size_t next = 0;
        int rounds = 0, out_bad = 0, flushes = 0, flush_bad = 0, decodes = 0, replays = 0, skipped = 0;
        // the pending rows of slot s (all slots: s < 0) into their states, one launch, then the states against the reference
        auto flush = [&](int s) {
            int nf = 0;
            for (int t = s < 0 ? 0 : s; t < (s < 0 ? kNS : s + 1); ++t) {
                if (pend[t] <= 0) continue;
                const Seq q{0, 0, kBankBase + 2 * t + bank[t], 0};
                const Pend pe{t * kWmax, pend[t], -1, kPendStore};
                std::memcpy(t_seq + 4 * nf, &q, sizeof q);
                std::memcpy(t_pend + 4 * nf, &pe, sizeof pe);
                ++nf;
            }
            if (nf > 0) {
                Layer L = base;
                L.stage = stage, L.ld_stage = ld_stage, L.pend = reinterpret_cast<const Pend*>(t_pend);
                CK(window(L, reinterpret_cast<const Seq*>(t_seq), nf, t_out, 0, false));
                CK(cudaDeviceSynchronize());
            }
            for (int t = s < 0 ? 0 : s; t < (s < 0 ? kNS : s + 1); ++t) {
                pend[t] = 0;
                ++flushes, ++g_checks;
                if (std::memcmp(get_state(D, kBankBase + 2 * t + bank[t]).data(), get_state(D, kRefBase + t).data(), sbytes) != 0) ++flush_bad, ++g_fail;
            }
        };
        while (next < pairs.size()) {
            ++rounds;
            const int lm = run == 0 ? 1 : run == 1 ? 2 : (int)(rng() % 3);
            const bool early = rounds % 2 == 0;
            // a 1-row decode launch of every slot now and then (with their pending rows); else a window launch, some
            // slots left out, some with one row
            if (rounds % 11 == 0) {
                for (int s = 0; s < kNS; ++s) {
                    put_row(s, true_row(s, pos[s]));
                    t_rows[s] = kBankBase + 2 * s + bank[s];
                    const Pend pe{s * kWmax, pend[s], -1, 0};
                    std::memcpy(t_pend + 4 * s, &pe, sizeof pe);
                    replays += pend[s] > 0;
                }
                Layer L = base;
                L.stage = stage, L.ld_stage = ld_stage, L.pend = reinterpret_cast<const Pend*>(t_pend), L.early = early;
                CK(decode(L, t_rows, kNS, 0, early));
                CK(cudaDeviceSynchronize());
                const auto got = down(D.out + (size_t)kScratch * kOut, (size_t)kNS * kOut);
                for (int s = 0; s < kNS; ++s) {
                    const Seq q{s, 1, kRefBase + s, 0};
                    std::memcpy(t_seq, &q, sizeof q);
                    CK(prompt_cta(base, reinterpret_cast<const Seq*>(t_seq), 1, 0, false));
                    CK(cudaDeviceSynchronize());
                    const auto want = down(D.out + (size_t)(kScratch + s) * kOut, kOut);
                    ++g_checks;
                    if (std::memcmp(got.data() + (size_t)s * kOut, want.data(), kOut * 4) != 0) ++out_bad, ++g_fail;
                    pend[s] = 0, ++pos[s];
                }
                ++decodes;
                continue;
            }
            int W[kNS], keep[kNS], r0[kNS], nseq = 0, rows = 0;
            int ids[kNS];   // the launch's sequences: slot of each
            for (int s = 0; s < kNS; ++s) {
                W[s] = 0;
                if (rounds % 5 == 0 && s == rounds % kNS) {   // left out of this launch: its pending rows wait
                    ++skipped;
                    continue;
                }
                if (rounds % 7 == 0 && s == (rounds / 7) % kNS) {
                    W[s] = 1, keep[s] = 1;
                } else if (next < pairs.size()) {
                    W[s] = pairs[next].first, keep[s] = pairs[next].second;
                    ++next;
                    if (keep[s] == 0) keep[s] = 1 + (int)(rng() % W[s]);
                } else {
                    continue;
                }
                if (lm == 0 && W[s] > kBanks) W[s] = kBanks, keep[s] = std::min(keep[s], kBanks);
                r0[s] = rows, rows += W[s], ids[nseq++] = s;
            }
            if (nseq == 0) continue;
            for (int i = 0; i < nseq; ++i) {
                const int s = ids[i];
                for (int j = 0; j < W[s]; ++j) put_row(r0[s] + j, j < keep[s] ? true_row(s, pos[s] + j) : junk_row(s, pos[s], j));
                const Seq q{r0[s], W[s], kBankBase + 2 * s + bank[s], 0};
                std::memcpy(t_seq + 4 * i, &q, sizeof q);
                Pend pe{s * kWmax, pend[s], -1, 0};
                if (lm > 0 && W[s] > 1) pe.put = s * kWmax, pe.flags = pend[s] > 0 ? kPendStore : 0;
                std::memcpy(t_pend + 4 * i, &pe, sizeof pe);
                replays += pend[s] > 0;
                for (int j = 0; j < W[s]; ++j) {
                    int o = -1;
                    if (lm == 0) o = j < kBanks ? kBankBase + 2 * s + (bank[s] + 1 + j) % kBanks : -1;
                    else if (j == W[s] - 1 && (lm == 1 || W[s] == 1)) o = kBankBase + 2 * s + (bank[s] + 1) % kBanks;
                    t_out[r0[s] + j] = o;
                }
            }
            Layer L = base;
            L.stage = stage, L.ld_stage = ld_stage, L.pend = reinterpret_cast<const Pend*>(t_pend), L.early = early;
            CK(window(L, reinterpret_cast<const Seq*>(t_seq), nseq, t_out, 0, early));
            CK(cudaDeviceSynchronize());
            const auto got = down(D.out + (size_t)kScratch * kOut, (size_t)rows * kOut);
            for (int i = 0; i < nseq; ++i) {   // the kept rows against the reference fed only the true rows
                const int s = ids[i];
                const Seq q{r0[s], keep[s], kRefBase + s, 0};
                std::memcpy(t_seq, &q, sizeof q);
                CK(prompt_cta(base, reinterpret_cast<const Seq*>(t_seq), 1, 0, false));
                CK(cudaDeviceSynchronize());
                const auto want = down(D.out + (size_t)(kScratch + r0[s]) * kOut, (size_t)keep[s] * kOut);
                ++g_checks;
                if (std::memcmp(got.data() + (size_t)r0[s] * kOut, want.data(), want.size() * 4) != 0) {
                    if (out_bad < 4) std::printf("  form %d, slot %d: window of %d keeping %d after %d pending: outputs differ\n", lm, s, W[s], keep[s], pend[s]);
                    ++out_bad, ++g_fail;
                }
                // accept(keep), as Forward::accept
                pend[s] = 0;
                if (lm > 0) {
                    if (keep[s] == W[s] && (lm == 1 || W[s] == 1)) bank[s] = (bank[s] + 1) % kBanks;
                    else pend[s] = keep[s];
                } else {
                    bank[s] = (bank[s] + keep[s]) % kBanks;
                }
                pos[s] += keep[s];
            }
            if (rounds % 13 == 0) flush((int)(rng() % kNS));
        }
        flush(-1);
        const char* name = run == 0 ? "form 1" : run == 1 ? "form 2" : "forms 0 / 1 / 2 at random";
        std::printf("  %s: %d rounds (%d decode launches), %d slot entries replayed pending rows, %d slots left out, %d flushed states\n",
                    name, rounds, decodes, replays, skipped, flushes);
        std::printf("  %s: kept rows' outputs == the reference's: %d differ; flushed states (S + hist) == the reference's: %d of %d differ\n",
                    name, out_bad, flush_bad, flushes);
    }
    CK(cudaFree(stage));
}

// Section 10 (src/nano README "GDP wo's A4 rows beside the GDP core", lever 47's GDP half): a4_follow launched right
// after each prompt launch (Layer::done set) writes the A4 rows and units of the launch's out16 rows that kern/prod's
// prod_a4_quantize writes, in the forms src/nano launches: one sequence (a plain chunk), several sequences in one launch
// and in two launches cut at a point (lever 78's packed chunks), one sequence in several launches (run_snap's pieces,
// short ones among them). Each form runs twice on the same rows and states (the second pass continues the sequences:
// other values in the same rows, as the next GDP layer of a chunk reuses the row words its follower set back to 0),
// with both prompt kernels, with PDL and without, launched on the stream (the follower then runs after the launch: no
// overlap without a graph on this machine), and split + PDL as a graph per launch, as src/nano launches it (one exec
// updated with each capture while earlier launches are still queued: beside the launch). Checked: the second pass's
// A4 rows == prod_a4_quantize of its out16 (all 1,728 bytes of every launch row, units bit for bit), the gap behind
// each row and rows outside the launches untouched, out16 and the states == a run without the follower, every row word
// 0 at the end.
void follow_checks(Dev& D) {
    std::printf("10. a4_follow beside the prompt launch: A4 rows and units == kern/prod prod_a4_quantize of out16, in 4 forms\n"
                "    (one sequence; 4 sequences in one launch; 2 sequences in 2 launches; one sequence in 4 launches), each run\n"
                "    twice on the same rows, split, one-CTA and chunked kernels, PDL and none, split / chunked + follower as a graph per launch\n"
                "    (one exec updated while earlier launches are queued); out16, states as without it; row words 0\n");
    constexpr int kRowB = fp4::kern::a4_row_bytes(kOut), kLdq = kRowB + 32;   // and a gap the follower must not write
    const int rows = D.rows;
    const size_t nq = (size_t)rows * kLdq, sbytes = kStateFloats * 4;
    uint8_t *q_ref = dalloc<uint8_t>(nq), *q_got = dalloc<uint8_t>(nq);
    float *u_ref = dalloc<float>(rows), *u_got = dalloc<float>(rows);
    unsigned* done = dalloc<unsigned>(rows);
    CK(cudaMemset(done, 0, (size_t)rows * 4));
    const int base = 64;   // states 64..67
    struct Form {
        const char* name;
        std::vector<std::vector<Seq>> launches;
    };
    const std::vector<Form> forms = {
        {"one sequence, 1000 rows", {{{0, 1000, base, 0}}}},
        {"4 sequences in one launch (1000, 13, idle, 11 rows)",
         {{{0, 1000, base, 0}, {1000, 13, base + 1, 0}, {0, 0, base + 2, 0}, {1013, 11, base + 3, 0}}}},
        {"2 sequences in 2 launches (400 + 13, then 600 + idle)",
         {{{0, 400, base, 0}, {1000, 13, base + 1, 0}}, {{400, 600, base, 0}, {1013, 0, base + 1, 0}}}},
        {"one sequence in 4 launches (301, 5, 600, 117 rows)",
         {{{0, 301, base, 0}}, {{301, 5, base, 0}}, {{306, 600, base, 0}}, {{906, 117, base, 0}}}},
    };
    const Layer L0 = make_layer(D, 0, true, true);   // f32 rows in, as src/nano's
    cudaStream_t gs;
    CK(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
    cudaGraphExec_t gx = nullptr;
    // Every launch's table at its own place in the mapped table (the launches are queued before any runs).
    auto put_tables = [&](const Form& f) {
        std::vector<const Seq*> tabs;
        size_t at = 0;
        for (const auto& l : f.launches) {
            std::memcpy(D.table + 4 * at, l.data(), l.size() * sizeof(Seq));
            tabs.push_back(reinterpret_cast<const Seq*>(D.table + 4 * at));
            at += l.size();
        }
        return tabs;
    };
    for (const Form& f : forms) {
        const auto tabs = put_tables(f);
        std::vector<char> in(rows, 0);   // rows some launch writes
        for (const auto& l : f.launches)
            for (const Seq& s : l)
                for (int r = 0; r < s.nrows; ++r) in[s.row0 + r] = 1;
        for (int core = 0; core < 3; ++core) {   // the scan, the chunked form, and a table cut by rows between the two
        const bool wy = core > 0;
        auto prompt_core = [&](const Layer& X, const Seq* tab, int ns, cudaStream_t st) -> cudaError_t {
            if (core == 1) return prompt_chunked(X, tab, ns, st, true);
            Layer A = X, B = X;
            A.rows_max = 512, B.rows_min = 513;
            const cudaError_t e = prompt_split(A, tab, ns, st, true);
            return e != cudaSuccess ? e : prompt_chunked(B, tab, ns, st, true);
        };
        // the reference: the same launches without the follower, then the pass over every row of out16
        CK(cudaMemset(D.state + (size_t)base * kStateFloats, 0, sbytes * 4));
        CK(cudaMemset(D.out16, 0, (size_t)rows * kOut * 2));
        for (int pass = 0; pass < 2; ++pass)
            for (size_t x = 0; x < f.launches.size(); ++x)
                CK(wy ? prompt_core(L0, tabs[x], (int)f.launches[x].size(), 0)
                      : prompt_split(L0, tabs[x], (int)f.launches[x].size(), 0, true));
        CK(cudaDeviceSynchronize());
        const auto o16_ref = down(D.out16, (size_t)rows * kOut);
        std::vector<std::vector<float>> st_ref;
        for (int k = 0; k < 4; ++k) st_ref.push_back(get_state(D, base + k));
        CK(fp4::kern::prod_a4_quantize(false, D.out16, kOut, kOut, q_ref, kLdq, u_ref, rows, nullptr, 0, false));
        CK(cudaDeviceSynchronize());
        const auto qr = down(q_ref, nq);
        const auto ur = down(u_ref, (size_t)rows);
        std::vector<uint8_t> q_want(nq, 0x5A);
        std::vector<float> u_want(rows);
        std::memset(u_want.data(), 0xFF, (size_t)rows * 4);
        for (int r = 0; r < rows; ++r)
            if (in[r]) std::memcpy(&q_want[(size_t)r * kLdq], &qr[(size_t)r * kLdq], kRowB), u_want[r] = ur[r];
        // forms 0..3: split / one-CTA kernel, PDL / none, eager launches; 4: split with PDL, each pair captured into a
        // graph that updates one exec, launched with the earlier ones still queued (src/nano's form); chunked: 0, 1, 4
        for (int form = 0; form < 5; ++form) {
            if (wy && (form == 2 || form == 3)) continue;
            const bool split = form < 2 || form == 4, pdl = (form & 1) == 0, graph = form == 4;
            Layer L = L0;
            L.done = done;
            CK(cudaMemset(D.state + (size_t)base * kStateFloats, 0, sbytes * 4));
            CK(cudaMemset(D.out16, 0, (size_t)rows * kOut * 2));
            CK(cudaMemset(q_got, 0x5A, nq));
            CK(cudaMemset(u_got, 0xFF, (size_t)rows * 4));   // NaN: a unit left unwritten differs
            CK(cudaDeviceSynchronize());
            for (int pass = 0; pass < 2; ++pass)
                for (size_t x = 0; x < f.launches.size(); ++x) {
                    const int ns = (int)f.launches[x].size();
                    if (graph) CK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeThreadLocal));
                    cudaStream_t st = graph ? gs : 0;
                    CK(wy ? prompt_core(L, tabs[x], ns, st) : split ? prompt_split(L, tabs[x], ns, st, true) : prompt_cta(L, tabs[x], ns, st, true));
                    CK(a4_follow(D.out16, kOut, q_got, kLdq, u_got, done, tabs[x], ns, st, pdl));
                    if (graph) {
                        cudaGraph_t g;
                        CK(cudaStreamEndCapture(gs, &g));
                        cudaGraphExecUpdateResultInfo info{};
                        if (gx && cudaGraphExecUpdate(gx, g, &info) != cudaSuccess) {
                            cudaGetLastError();
                            CK(cudaGraphExecDestroy(gx));
                            gx = nullptr;
                        }
                        if (!gx) CK(cudaGraphInstantiate(&gx, g, 0));
                        CK(cudaGraphDestroy(g));
                        CK(cudaGraphLaunch(gx, gs));
                    }
                }
            CK(cudaDeviceSynchronize());
            char what[160];
            const char* kf = core == 2 ? graph ? "split + chunked by rows, a graph per launch" : "split + chunked by rows"
                                : wy ? graph ? "chunked, a graph per launch" : "chunked"
                                : graph ? "split, a graph per launch" : split ? "split" : "one-CTA";
            const char* pf = pdl ? "PDL" : "no PDL";
            std::snprintf(what, sizeof what, "%s, %s, %s: A4 rows == prod_a4_quantize(out16), the rest untouched", f.name, kf, pf);
            same(down(q_got, nq), q_want, what);
            std::snprintf(what, sizeof what, "%s, %s, %s: units == prod_a4_quantize(out16), the rest untouched", f.name, kf, pf);
            same(down(u_got, (size_t)rows), u_want, what);
            std::snprintf(what, sizeof what, "%s, %s, %s: out16 == without the follower", f.name, kf, pf);
            same(down(D.out16, (size_t)rows * kOut), o16_ref, what);
            for (int k = 0; k < 4; ++k) {
                std::snprintf(what, sizeof what, "%s, %s, %s: state %d == without the follower", f.name, kf, pf, k);
                same(get_state(D, base + k), st_ref[(size_t)k], what);
            }
            std::snprintf(what, sizeof what, "%s, %s, %s: every row word back at 0", f.name, kf, pf);
            same(down(done, (size_t)rows), std::vector<unsigned>(rows, 0u), what);
        }
        }
    }
    if (gx) CK(cudaGraphExecDestroy(gx));
    CK(cudaStreamDestroy(gs));
    CK(cudaFree(q_ref));
    CK(cudaFree(q_got));
    CK(cudaFree(u_ref));
    CK(cudaFree(u_got));
    CK(cudaFree(done));
}

void checks(Dev& D, const HostW& W, const Rows& R) {
    const int T = 48;
    const size_t sbytes = kStateFloats * 4;
    // ---- 1. prompt of T rows from zero state against FP64 ----
    std::printf("1. prompt, %d rows, one sequence, from zero state, against FP64 (spec 02 section 4)\n", T);
    CK(cudaMemset(D.state, 0, sbytes * D.slots));
    CK(cudaMemset(D.out, 0, (size_t)D.rows * kOut * 4));
    Layer L = make_layer(D, 0, false, false);
    run_prompt(D, L, {{0, T, 0, 0}});
    const auto out_p = down(D.out, (size_t)T * kOut), o_p = down(D.o, (size_t)T * kOut);
    const auto st_p = get_state(D, 0);
    RefState ref;
    std::vector<double> n_ref((size_t)T * kOut), o_ref((size_t)T * kOut);
    for (int t = 0; t < T; ++t)
        ref_token(W, &R.m[(size_t)t * kM], &R.z[(size_t)t * kZ], &R.ab[(size_t)t * kAB], ref, &n_ref[(size_t)t * kOut],
                  &o_ref[(size_t)t * kOut], true);
    {
        Err eo, en, eS;
        for (size_t e = 0; e < o_p.size(); ++e) eo.add(o_p[e], o_ref[e]), en.add(out_p[e], n_ref[e]);
        int hb = 0;
        compare_state(st_p, ref, eS, hb);
        std::printf("  conv outputs within 2^-22 of a bf16 rounding tie (may round the other way in f32): %lld of %lld\n",
                    g_near_ties, g_conv_values);
        report("o (before the gated norm)", eo, 2e-3, 2e-4);
        report("out f32 (gated norm)", en, 1e-2, 1e-3);
        report("S after the prompt", eS, 2e-3, 2e-4);
        std::printf("  hist after the prompt: %d of %d values differ\n", hb, 3 * kConv);
        check(hb == 0, "hist after the prompt");
    }
    // Last rows alone (long history, all paths warm): a finer look.
    {
        Err en;
        for (size_t e = (size_t)(T - 8) * kOut; e < (size_t)T * kOut; ++e) en.add(out_p[e], n_ref[e]);
        report("out f32, last 8 rows", en, 1e-2, 1e-3);
    }

    // ---- 2. the same rows as T single-row decode steps: bit-identical ----
    std::printf("2. the same %d rows as single-row decode steps (state slot 1): bits equal to the prompt\n", T);
    CK(cudaMemset(D.state + kStateFloats, 0, sbytes));
    CK(cudaMemset(D.out, 0, (size_t)D.rows * kOut * 4));
    CK(cudaMemset(D.o, 0, (size_t)D.rows * kOut * 4));
    for (int t = 0; t < T; ++t) run_decode(D, make_layer(D, t, false, false), {1});
    {
        const auto out_d = down(D.out, (size_t)T * kOut), o_d = down(D.o, (size_t)T * kOut);
        const auto st_d = get_state(D, 1);
        same(out_d, out_p, "decode out == prompt out");
        same(o_d, o_p, "decode o == prompt o");
        same(st_d, st_p, "decode state (S + hist) == prompt state");
    }
    // ---- 3. the same rows in chunks of 1..16, early = true, PDL on ----
    std::printf("3. the same rows as prompt chunks 1,2,3,5,8,13,16 (early state read, PDL): bits equal\n");
    CK(cudaMemset(D.state + 2 * kStateFloats, 0, sbytes));
    CK(cudaMemset(D.out, 0, (size_t)D.rows * kOut * 4));
    {
        const int cuts[] = {1, 2, 3, 5, 8, 13, 16};
        int r0 = 0;
        for (int c : cuts) {
            Layer Lc = make_layer(D, 0, false, false);
            Lc.early = true;
            const Seq q{r0, c, 2, 0};
            std::memcpy(D.table, &q, sizeof(Seq));
            CK(prompt(Lc, reinterpret_cast<const Seq*>(D.table), 1, 0, true));
            CK(cudaDeviceSynchronize());
            r0 += c;
        }
        check(r0 == T, "chunk lengths add up");
        same(down(D.out, (size_t)T * kOut), out_p, "chunked out == prompt out");
        same(get_state(D, 2), st_p, "chunked state == prompt state");
    }

    // ---- 4. batched decode: 32 rows, row -> state table with skipped rows ----
    std::printf("4. batched decode: 32 rows over 40 states with different histories, 5 rows skipped\n");
    {
        const int nst = 40, rows = 32;
        std::mt19937 rng(7);
        std::vector<RefState> refs(nst);
        CK(cudaMemset(D.state, 0, sbytes * nst));
        // Give every state a prefix of 0..9 rows (input rows off .. off + len - 1): one launch for all.
        std::vector<Seq> pre;
        std::vector<double> scratch(kOut);
        for (int s = 0; s < nst; ++s) {
            const int len = s % 10, off = s % 7;
            pre.push_back({off, len, s, 0});
            for (int t = 0; t < len; ++t)
                ref_token(W, &R.m[(size_t)(off + t) * kM], &R.z[(size_t)(off + t) * kZ], &R.ab[(size_t)(off + t) * kAB],
                          refs[s], scratch.data(), nullptr, true);
        }
        run_prompt(D, make_layer(D, 0, false, false), pre);
        // Decode input rows T..T+31; row r -> a shuffled state, every 7th row skipped.
        std::vector<int32_t> perm(nst);
        for (int s = 0; s < nst; ++s) perm[s] = s;
        std::shuffle(perm.begin(), perm.end(), rng);
        std::vector<int32_t> rs(rows);
        for (int r = 0; r < rows; ++r) rs[r] = (r % 7 == 3) ? -1 : perm[r];
        std::vector<std::vector<float>> before(nst);
        for (int s = 0; s < nst; ++s) before[s] = get_state(D, s);
        const float sentinel = 12345.0f;
        std::vector<float> fill((size_t)D.rows * kOut, sentinel);
        up(D.out, fill);
        run_decode(D, make_layer(D, T, false, false), rs);
        const auto out_b = down(D.out + (size_t)T * kOut, (size_t)rows * kOut);
        Err en, eS;
        int hb = 0, skipped_bad = 0, untouched_bad = 0;
        std::vector<bool> used(nst, false);
        for (int r = 0; r < rows; ++r) {
            if (rs[r] < 0) {
                for (int c = 0; c < kOut; ++c) skipped_bad += out_b[(size_t)r * kOut + c] != sentinel;
                continue;
            }
            used[rs[r]] = true;
            ref_token(W, &R.m[(size_t)(T + r) * kM], &R.z[(size_t)(T + r) * kZ], &R.ab[(size_t)(T + r) * kAB],
                      refs[rs[r]], scratch.data(), nullptr, true);
            for (int c = 0; c < kOut; ++c) en.add(out_b[(size_t)r * kOut + c], scratch[c]);
            compare_state(get_state(D, rs[r]), refs[rs[r]], eS, hb);
        }
        for (int s = 0; s < nst; ++s)
            if (!used[s] && std::memcmp(get_state(D, s).data(), before[s].data(), sbytes) != 0) ++untouched_bad;
        report("batched decode out f32", en, 1e-2, 1e-3);
        report("batched decode S", eS, 2e-3, 2e-4);
        std::printf("  hist: %d values differ; skipped rows written: %d values; unused states changed: %d\n", hb,
                    skipped_bad, untouched_bad);
        check(hb == 0, "batched decode hist");
        check(skipped_bad == 0, "skipped rows untouched");
        check(untouched_bad == 0, "unused states untouched");

        // The same rows as 1-row sequences of one prompt launch (from the same states): bits equal.
        for (int s = 0; s < nst; ++s)   // restore the states before the decode
            CK(cudaMemcpy(D.state + (size_t)s * kStateFloats, before[s].data(), sbytes, cudaMemcpyHostToDevice));
        std::vector<Seq> ones;
        for (int r = 0; r < rows; ++r) ones.push_back({r, rs[r] < 0 ? 0 : 1, rs[r] < 0 ? 0 : rs[r], 0});
        up(D.out, fill);
        run_prompt(D, make_layer(D, T, false, false), ones);
        same(down(D.out + (size_t)T * kOut, (size_t)rows * kOut), out_b, "1-row prompt sequences == batched decode");
    }

    // ---- 5. formats: f32 inputs, bf16 output, round_o = false ----
    std::printf("5. formats: f32 input rows (not on the bf16 grid), bf16 output, o kept in f32\n");
    {
        CK(cudaMemset(D.state, 0, sbytes));
        run_prompt(D, make_layer(D, 0, true, false), {{0, T, 0, 0}});
        same(down(D.out, (size_t)T * kOut), out_p, "f32 inputs (rounded when read) == bf16 inputs");
        same(get_state(D, 0), st_p, "f32 inputs: state == bf16 inputs");
        CK(cudaMemset(D.state, 0, sbytes));
        run_prompt(D, make_layer(D, 0, false, true), {{0, T, 0, 0}});
        const auto o16 = down(D.out16, (size_t)T * kOut);
        std::vector<uint16_t> want(o16.size());
        for (size_t e = 0; e < want.size(); ++e) want[e] = f2bf(out_p[e]);
        same(o16, want, "out16 == bf16(out f32)");
        Err e16;
        for (size_t e = 0; e < o16.size(); ++e) e16.add(bf2f(o16[e]), n_ref[e]);
        report("out16 against FP64", e16, 1e-2, 3e-3);

        CK(cudaMemset(D.state, 0, sbytes));
        Layer Lf = make_layer(D, 0, false, false);
        Lf.round_o = false;
        run_prompt(D, Lf, {{0, T, 0, 0}});
        RefState rf;
        Err en;
        const auto outf = down(D.out, (size_t)T * kOut);
        for (int t = 0; t < T; ++t)
            ref_token(W, &R.m[(size_t)t * kM], &R.z[(size_t)t * kZ], &R.ab[(size_t)t * kAB], rf, &n_ref[(size_t)t * kOut],
                      nullptr, false);
        for (size_t e = 0; e < outf.size(); ++e) en.add(outf[e], n_ref[e]);
        report("out f32 with round_o = false", en, 1e-2, 1e-3);
    }

    // ---- 6. window: the state after every row, for speculative rollback ----
    std::printf("6. window: sequence A 4 rows after a 5-row prefix (its last row into its own read state), B 3 rows from\n"
                "   zero (its last row not stored), one launch: every stored state == a prompt up to that row\n");
    {
        CK(cudaMemset(D.state, 0, sbytes * 24));
        const Layer L0 = make_layer(D, 0, false, false);
        run_prompt(D, L0, {{0, 5, 3, 0}});   // A's prefix, rows 0..4, in state 3
        for (int t = 0; t < 4; ++t) run_prompt(D, L0, {{0, 6 + t, 12 + t, 0}});   // A's references: rows 0 .. 5 + t
        for (int t = 0; t < 3; ++t) run_prompt(D, L0, {{9, 1 + t, 16 + t, 0}});   // B's: rows 9 .. 9 + t from zero
        run_prompt(D, L0, {{9, 3, 19, 0}});
        const auto out_b = down(D.out + (size_t)9 * kOut, (size_t)3 * kOut);
        const auto before7 = get_state(D, 7);
        const std::vector<Seq> ws = {{5, 4, 3, 0}, {9, 3, 7, 0}};
        int32_t* const rout = D.table + 64;   // row -> target state, by launch row, after the Seq table
        const int32_t targets[12] = {-1, -1, -1, -1, -1, 4, 5, 6, 3, 8, 9, -1};
        std::memcpy(D.table, ws.data(), ws.size() * sizeof(Seq));
        std::memcpy(rout, targets, sizeof targets);
        CK(cudaMemset(D.out, 0, (size_t)D.rows * kOut * 4));
        CK(window(L0, reinterpret_cast<const Seq*>(D.table), 2, rout, 0, false));
        CK(cudaDeviceSynchronize());
        same(get_state(D, 4), get_state(D, 12), "A: state after window row 0 == prompt of rows 0..5");
        same(get_state(D, 5), get_state(D, 13), "A: after row 1 == prompt of rows 0..6");
        same(get_state(D, 6), get_state(D, 14), "A: after row 2 == prompt of rows 0..7");
        same(get_state(D, 3), get_state(D, 15), "A: after row 3, into its own read state == prompt of rows 0..8");
        same(get_state(D, 8), get_state(D, 16), "B: after row 0 == prompt of row 9");
        same(get_state(D, 9), get_state(D, 17), "B: after row 1 == prompt of rows 9..10");
        check(std::memcmp(get_state(D, 7).data(), before7.data(), sbytes) == 0, "B: its read state untouched (last row not stored)");
        const std::vector<float> out_a_ref(out_p.begin() + (size_t)5 * kOut, out_p.begin() + (size_t)9 * kOut);
        same(down(D.out + (size_t)5 * kOut, (size_t)4 * kOut), out_a_ref, "A: window out == prompt out");
        same(down(D.out + (size_t)9 * kOut, (size_t)3 * kOut), out_b, "B: window out == prompt out");
    }

    // ---- 7. the split prompt kernel (prompt's form) against the one-CTA kernel (decode's) on long prompts ----
    std::printf("7. split prompt kernel == one-CTA kernel: 4 sequences in one launch (1000, 13, idle, 11 rows) from states\n"
                "   after a 21-row prefix; f32 in / f32 out + o, then bf16 in / bf16 out: out, o, S, hist bit-identical\n");
    for (int form = 0; form < 2; ++form) {
        const bool f32 = form == 0;
        const int base_a = 30, base_b = 40;   // states: the one-CTA run's, the split run's
        CK(cudaMemset(D.state + (size_t)base_a * kStateFloats, 0, sbytes * 4));
        const Layer L0 = make_layer(D, 0, f32, !f32);
        for (int q = 0; q < 4; ++q) {   // a prefix in each state (rows 500 + 3 q .., distinct histories)
            const Seq p{500 + 3 * q, 21, base_a + q, 0};
            std::memcpy(D.table, &p, sizeof(Seq));
            CK(prompt_cta(L0, reinterpret_cast<const Seq*>(D.table), 1, 0, false));
        }
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(D.state + (size_t)base_b * kStateFloats, D.state + (size_t)base_a * kStateFloats, sbytes * 4,
                      cudaMemcpyDeviceToDevice));
        auto run = [&](bool split_form, int base, std::vector<float>& out, std::vector<uint16_t>& out16, std::vector<float>& o) {
            const std::vector<Seq> seqs = {{0, 1000, base, 0}, {1000, 13, base + 1, 0}, {0, 0, base + 2, 0}, {1013, 11, base + 3, 0}};
            std::memcpy(D.table, seqs.data(), seqs.size() * sizeof(Seq));
            CK(cudaMemset(D.out, 0, (size_t)D.rows * kOut * 4));
            CK(cudaMemset(D.out16, 0, (size_t)D.rows * kOut * 2));
            CK(cudaMemset(D.o, 0, (size_t)D.rows * kOut * 4));
            const Seq* tab = reinterpret_cast<const Seq*>(D.table);
            CK(split_form ? prompt_split(L0, tab, 4, 0, true) : prompt_cta(L0, tab, 4, 0, true));
            CK(cudaDeviceSynchronize());
            out = down(D.out, (size_t)1024 * kOut), out16 = down(D.out16, (size_t)1024 * kOut), o = down(D.o, (size_t)1024 * kOut);
        };
        std::vector<float> out_a, out_b, o_a, o_b;
        std::vector<uint16_t> o16_a, o16_b;
        run(false, base_a, out_a, o16_a, o_a);
        run(true, base_b, out_b, o16_b, o_b);
        char what[96];
        if (f32) same(out_b, out_a, "f32: split out == one-CTA out");
        else same(o16_b, o16_a, "bf16: split out16 == one-CTA out16");
        std::snprintf(what, sizeof what, "%s: split o == one-CTA o", f32 ? "f32" : "bf16");
        same(o_b, o_a, what);
        for (int q = 0; q < 4; ++q) {
            std::snprintf(what, sizeof what, "%s: split state %d (S + hist) == one-CTA state%s", f32 ? "f32" : "bf16", q,
                          q == 2 ? " (idle: the prefix state)" : "");
            same(get_state(D, base_b + q), get_state(D, base_a + q), what);
        }
    }

    // ---- 8. q8: the W8A8 group codes of the output from the gated norm (src/nano lever 47's int8 twin) ----
    std::printf("8. q8: codes and scales written by the gated norm == kern/prod prod8g_quantize of out16 (the pass they\n"
                "   replace), one-CTA and split, with and without out16; out16 and the states as without q8\n");
    {
        const size_t nv = (size_t)D.rows * kOut, ns = nv / 32;
        int8_t *q_ref = dalloc<int8_t>(nv), *q_got = dalloc<int8_t>(nv);
        float *s_ref = dalloc<float>(ns), *s_got = dalloc<float>(ns);
        const int base = 60;   // states 60..63, from zero
        const std::vector<Seq> seqs = {{0, 1000, base, 0}, {1000, 13, base + 1, 0}, {0, 0, base + 2, 0}, {1013, 11, base + 3, 0}};
        for (int form = 0; form < 2; ++form) {
            const bool split = form == 1;
            auto run = [&](const Layer& L) {
                CK(cudaMemset(D.state + (size_t)base * kStateFloats, 0, sbytes * 4));
                std::memcpy(D.table, seqs.data(), seqs.size() * sizeof(Seq));
                const Seq* tab = reinterpret_cast<const Seq*>(D.table);
                CK(split ? prompt_split(L, tab, 4, 0, true) : prompt_cta(L, tab, 4, 0, true));
                CK(cudaDeviceSynchronize());
            };
            const Layer L16 = make_layer(D, 0, false, true);
            CK(cudaMemset(D.out16, 0, nv * 2));
            run(L16);
            const auto o16 = down(D.out16, nv);
            const auto st = get_state(D, base + 3);
            CK(fp4::kern::prod8g_quantize(fp4::kern::XFmt::x16, D.out16, kOut, kOut, q_ref, kOut, s_ref, D.rows, nullptr, 0, false));
            CK(cudaDeviceSynchronize());
            const auto qr = down(q_ref, nv);
            const auto sr = down(s_ref, ns);
            for (const bool keep16 : {true, false}) {
                Layer L = L16;
                L.q8 = q_got, L.ld_q8 = kOut, L.xs8 = s_got;
                if (!keep16) L.out16 = nullptr;
                CK(cudaMemset(D.out16, keep16 ? 0 : 0x77, nv * 2));
                CK(cudaMemset(q_got, 0x5A, nv));
                CK(cudaMemset(s_got, 0xFF, ns * 4));   // NaN: a scale left unwritten differs
                run(L);
                char what[96];
                const char* f = split ? "split" : "one-CTA";
                const char* w = keep16 ? "with out16" : "q8 only";
                std::snprintf(what, sizeof what, "%s, %s: codes == prod8g_quantize(out16)", f, w);
                same(down(q_got, nv), qr, what);
                std::snprintf(what, sizeof what, "%s, %s: scales == prod8g_quantize(out16)", f, w);
                same(down(s_got, ns), sr, what);
                std::snprintf(what, sizeof what, "%s, %s: %s", f, w, keep16 ? "out16 == without q8" : "out16 untouched");
                same(down(D.out16, nv), keep16 ? o16 : std::vector<uint16_t>(nv, 0x7777), what);
                std::snprintf(what, sizeof what, "%s, %s: state == without q8", f, w);
                same(get_state(D, base + 3), st, what);
            }
        }
        CK(cudaFree(q_ref));
        CK(cudaFree(q_got));
        CK(cudaFree(s_ref));
        CK(cudaFree(s_got));
    }

    // ---- 9. the lazy commit: pending rows replayed from staged rows ----
    lazy_checks(D);

    // ---- 10. a4_follow: the A4 rows of GDP wo beside the prompt launch ----
    follow_checks(D);
}

// Section 11 (README "Chunked form"): prompt_chunked against decode's kernel (prompt_cta) and the FP64 reference. Its bits are
// not decode's: r, o and S within a tolerance, hist and everything a launch must not touch exactly.
void wy_checks(Dev& D, const HostW& W, const Rows& R) {
    std::printf("11. the chunked form (prompt_chunked): against FP64 and against the serial form\n");
    const size_t sbytes = kStateFloats * 4;
    const auto tab = [&] { return reinterpret_cast<const Seq*>(D.table); };
    {   // from zero, 300 rows (18 full runs and 12 rows), both forms against FP64
        const int T = 300, st = 90;
        RefState ref;
        std::vector<double> n_ref((size_t)T * kOut), o_ref((size_t)T * kOut);
        for (int r = 0; r < T; ++r)
            ref_token(W, &R.m[(size_t)r * kM], &R.z[(size_t)r * kZ], &R.ab[(size_t)r * kAB], ref, &n_ref[(size_t)r * kOut],
                      &o_ref[(size_t)r * kOut], true);
        for (int form = 0; form < 2; ++form) {
            CK(cudaMemset(D.state + (size_t)st * kStateFloats, 0, sbytes));
            const Seq q{0, T, st, 0};
            std::memcpy(D.table, &q, sizeof q);
            const Layer L = make_layer(D, 0, true, false);
            CK(form ? prompt_chunked(L, tab(), 1, 0, true) : prompt_cta(L, tab(), 1, 0, true));
            CK(cudaDeviceSynchronize());
            const auto n = down(D.out, n_ref.size()), o = down(D.o, o_ref.size());
            Err en, eo, eS;
            for (size_t e = 0; e < n.size(); ++e) en.add(n[e], n_ref[e]), eo.add(o[e], o_ref[e]);
            int hb = 0;
            compare_state(get_state(D, st), ref, eS, hb);
            report(form ? "chunked, 300 rows from zero: o" : "serial, 300 rows from zero: o", eo, form ? 1e-2 : 1e-2, form ? 2e-3 : 1e-3);
            report(form ? "chunked: out" : "serial: out", en, 2e-2, 3e-3);
            report(form ? "chunked: S after the last row" : "serial: S after the last row", eS, 1e-2, 2e-3);
            check(hb == 0, "hist exact");
        }
    }
    for (int form = 0; form < 2; ++form) {   // several sequences in one launch, from states after a 21-row prefix
        const bool f32 = form == 0;
        const int a = 90, b = 94, c = 98;   // states: serial, chunked, chunked again
        CK(cudaMemset(D.state + (size_t)a * kStateFloats, 0, sbytes * 4));
        const Layer L0 = make_layer(D, 0, f32, !f32);
        for (int q = 0; q < 4; ++q) {
            const Seq p{500 + 3 * q, 21, a + q, 0};
            std::memcpy(D.table, &p, sizeof p);
            CK(prompt_cta(L0, tab(), 1, 0, false));
            CK(cudaDeviceSynchronize());
        }
        for (int to : {b, c})
            CK(cudaMemcpy(D.state + (size_t)to * kStateFloats, D.state + (size_t)a * kStateFloats, sbytes * 4, cudaMemcpyDeviceToDevice));
        struct Got {
            std::vector<float> out, o;
            std::vector<uint16_t> out16;
        };
        auto run = [&](bool wy, int base) {
            const std::vector<Seq> seqs = {{0, 970, base, 0}, {970, 37, base + 1, 0}, {0, 0, base + 2, 0}, {1007, 1, base + 3, 0}};
            std::memcpy(D.table, seqs.data(), seqs.size() * sizeof(Seq));
            CK(cudaMemset(D.out, 0x55, (size_t)D.rows * kOut * 4));
            CK(cudaMemset(D.out16, 0x55, (size_t)D.rows * kOut * 2));
            CK(cudaMemset(D.o, 0, (size_t)D.rows * kOut * 4));
            CK(wy ? prompt_chunked(L0, tab(), 4, 0, true) : prompt_cta(L0, tab(), 4, 0, true));
            CK(cudaDeviceSynchronize());
            const size_t nv = (size_t)D.rows * kOut;
            return Got{down(D.out, nv), down(D.o, nv), down(D.out16, nv)};
        };
        const Got gs = run(false, a), gw = run(true, b), gw2 = run(true, c);
        const char* f = f32 ? "f32 rows" : "bf16 rows";
        char what[128];
        Err en, eo;
        const size_t live = (size_t)1008 * kOut;
        for (size_t e = 0; e < live; ++e) {
            en.add(f32 ? gw.out[e] : bf2f(gw.out16[e]), f32 ? gs.out[e] : bf2f(gs.out16[e]));
            eo.add(gw.o[e], gs.o[e]);
        }
        std::snprintf(what, sizeof what, "%s, 4 sequences: o against serial", f);
        report(what, eo, 1e-2, 2e-3);
        std::snprintf(what, sizeof what, "%s: out against serial", f);
        report(what, en, 2e-2, 3e-3);
        check(std::memcmp(gs.out.data() + live, gw.out.data() + live, (gs.out.size() - live) * 4) == 0 &&
                  std::memcmp(gs.out16.data() + live, gw.out16.data() + live, (gs.out16.size() - live) * 2) == 0,
              "no row outside the launch written");
        same(gw2.out, gw.out, "the same launch again: out");
        same(gw2.out16, gw.out16, "the same launch again: out16");
        {   // one table, two launches cut by rows (Layer::rows_min / rows_max): 970 rows chunked, 37 and 1 in the scan
            for (int q = 0; q < 4; ++q) {   // the states before the launches again
                const Seq p{500 + 3 * q, 21, c + 4 + q, 0};
                CK(cudaMemset(D.state + (size_t)p.state * kStateFloats, 0, sbytes));
                CK(cudaDeviceSynchronize());
                std::memcpy(D.table, &p, sizeof p);
                CK(prompt_cta(L0, tab(), 1, 0, false));
                CK(cudaDeviceSynchronize());
            }
            const std::vector<Seq> seqs = {{0, 970, c + 4, 0}, {970, 37, c + 5, 0}, {0, 0, c + 6, 0}, {1007, 1, c + 7, 0}};
            std::memcpy(D.table, seqs.data(), seqs.size() * sizeof(Seq));
            CK(cudaMemset(D.out, 0x55, (size_t)D.rows * kOut * 4));
            CK(cudaMemset(D.out16, 0x55, (size_t)D.rows * kOut * 2));
            CK(cudaMemset(D.o, 0, (size_t)D.rows * kOut * 4));
            Layer Ls = L0, Lc = L0;
            Ls.rows_max = 512, Lc.rows_min = 513;
            CK(prompt_split(Ls, tab(), 4, 0, true));
            CK(prompt_chunked(Lc, tab(), 4, 0, true));
            CK(cudaDeviceSynchronize());
            const auto o = down(D.o, (size_t)D.rows * kOut);
            const size_t cut = (size_t)970 * kOut;
            check(std::memcmp(o.data(), gw.o.data(), cut * 4) == 0 && std::memcmp(o.data() + cut, gs.o.data() + cut, (o.size() - cut) * 4) == 0,
                  "one table cut by rows: o of 970 rows == chunked, the others == serial");
            bool eq = true;
            for (int q = 0; q < 4; ++q) eq = eq && get_state(D, c + 4 + q) == get_state(D, (q == 0 ? b : a) + q);
            check(eq, "one table cut by rows: the states likewise");
        }
        for (int q = 0; q < 4; ++q) {
            const auto x = get_state(D, a + q), y = get_state(D, b + q);
            same(get_state(D, c + q), y, "the same launch again: state");
            if (q == 2) {
                same(y, x, "the idle sequence's state untouched");
                continue;
            }
            Err eS;
            for (size_t e = 0; e < kStateS; ++e) eS.add(y[e], x[e]);
            std::snprintf(what, sizeof what, "%s, sequence %d: S against serial", f, q);
            report(what, eS, 1e-2, 2e-3);
            check(std::memcmp(x.data() + kStateS, y.data() + kStateS, sbytes - kStateS * 4) == 0, "hist == serial");
        }
    }
}

// ---- timing ----
__global__ void flush_kernel(float* p, size_t n, float v) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        p[i] = p[i] * 0.5f + v;
}

// (e) a4_follow (src/nano lever 47's GDP half) at a chunk's 8,192 rows (the inputs repeat the 1,024 random rows), one
// sequence, f32 rows in: the split prompt alone, with Layer::done (row words zeroed before, outside the time), with the
// follower beside it (PDL) in a few launch shapes, the follower after it (no PDL), and kern/prod's pass behind it (PDL,
// as lin() runs it outside profiles). Every form once per round, in turn, 12 rounds after a warm-up; medians.
void follow_speed(Dev& D, cudaStream_t s) {
    const int T = 8192, R = D.rows;
    constexpr int kLdq = fp4::kern::a4_row_bytes(4096);   // src/nano's A4 row stride (kA4Ld)
    float *mf = nullptr, *zf = nullptr, *abf = nullptr, *u = nullptr;
    uint16_t* o16 = nullptr;
    uint8_t* q = nullptr;
    unsigned* done = nullptr;
    if (cudaMalloc(&mf, (size_t)T * kM * 4) != cudaSuccess || cudaMalloc(&zf, (size_t)T * kZ * 4) != cudaSuccess ||
        cudaMalloc(&abf, (size_t)T * kAB * 4) != cudaSuccess || cudaMalloc(&o16, (size_t)T * kOut * 2) != cudaSuccess ||
        cudaMalloc(&q, (size_t)T * kLdq) != cudaSuccess || cudaMalloc(&u, (size_t)T * 4) != cudaSuccess ||
        cudaMalloc(&done, (size_t)T * 4) != cudaSuccess) {
        std::printf("  a4_follow at %d rows: skipped (no room for its 0.65 GB of rows)\n", T);
        cudaGetLastError();
        cudaFree(mf), cudaFree(zf), cudaFree(abf), cudaFree(o16), cudaFree(q), cudaFree(u), cudaFree(done);
        return;
    }
    for (int k = 0; k < T / R; ++k) {
        CK(cudaMemcpy(mf + (size_t)k * R * kM, D.mf, (size_t)R * kM * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(zf + (size_t)k * R * kZ, D.zf, (size_t)R * kZ * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(abf + (size_t)k * R * kAB, D.abf, (size_t)R * kAB * 4, cudaMemcpyDeviceToDevice));
    }
    CK(cudaMemset(done, 0, (size_t)T * 4));
    Dev D8 = D;
    D8.mf = mf, D8.zf = zf, D8.abf = abf, D8.out16 = o16;
    Layer L = make_layer(D8, 0, true, true);
    L.o_debug = nullptr;
    const Seq sq{0, T, 0, 0};
    std::memcpy(D.table, &sq, sizeof(Seq));
    const Seq* tab = reinterpret_cast<const Seq*>(D.table);
    struct V {
        const char* name;
        int kind;          // 0 alone, 1 with done, 2 follower, 3 the pass
        bool pdl;
        int ctas, smem;
        bool cta = false;     // the one-CTA prompt kernel instead of the split one
        bool graph = false;   // both launches captured in a CUDA graph
        int reps = 1;         // the launches this many times in a row (as a chunk's layers queue them); time per rep
        bool recap = false;   // each time captured into a graph, one graph exec updated with it, launched
    };
    const V vs[] = {{"eager: prompt alone", 0, true, 0, -1, false, false, 8},
                    {"eager: prompt with Layer::done", 1, true, 0, -1, false, false, 8},
                    {"eager: + kern/prod's pass (PDL)", 3, true, 0, -1, false, false, 8},
                    {"eager: + follower (PDL), 48 CTAs, 4 KB", 2, true, 0, -1, false, false, 8},
                    {"eager: + follower (PDL), 96 CTAs, no smem", 2, true, 96, 0, false, false, 8},
                    {"graph per launch: prompt alone", 0, true, 0, -1, false, false, 8, true},
                    {"graph per launch: + kern/prod's pass", 3, true, 0, -1, false, false, 8, true},
                    {"graph per launch: + follower, 48, 4 KB", 2, true, 0, -1, false, false, 8, true},
                    {"graph per launch: + follower, 48, no smem", 2, true, 48, 0, false, false, 8, true},
                    {"graph per launch: + follower, 24, 4 KB", 2, true, 24, -1, false, false, 8, true},
                    {"one graph x 8: prompt alone", 0, true, 0, -1, false, true, 8},
                    {"one graph x 8: + follower, 48, 4 KB", 2, true, 0, -1, false, true, 8},
                    {"one graph x 8: + kern/prod's pass", 3, true, 0, -1, false, true, 8}};
    constexpr int kV = sizeof(vs) / sizeof(vs[0]);
    auto enqueue = [&](const V& v) {
        Layer Lv = L;
        if (v.kind == 1 || v.kind == 2) Lv.done = done;
        CK(v.cta ? prompt_cta(Lv, tab, 1, s, true) : prompt_split(Lv, tab, 1, s, true));
        if (v.kind == 2) CK(a4_follow(o16, kOut, q, kLdq, u, done, tab, 1, s, v.pdl, v.ctas, v.smem));
        if (v.kind == 3) CK(fp4::kern::prod_a4_quantize(false, o16, kOut, kOut, q, kLdq, u, T, nullptr, s, true));
    };
    cudaGraphExec_t ge[kV] = {};
    for (int v = 0; v < kV; ++v) {
        if (!vs[v].graph) continue;
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        enqueue(vs[v]);
        CK(cudaStreamEndCapture(s, &g));
        CK(cudaGraphInstantiate(&ge[v], g, 0));
        CK(cudaGraphDestroy(g));
        CK(cudaGraphUpload(ge[v], s));
    }
    cudaGraphExec_t rex = nullptr;
    double host_us = 0;
    int host_n = 0;
    auto recap = [&](const V& v) {
        const auto h0 = std::chrono::steady_clock::now();
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        enqueue(v);
        CK(cudaStreamEndCapture(s, &g));
        if (rex) {
            cudaGraphExecUpdateResultInfo info{};
            if (cudaGraphExecUpdate(rex, g, &info) != cudaSuccess) {
                cudaGetLastError();
                CK(cudaGraphExecDestroy(rex));
                rex = nullptr;
            }
        }
        if (!rex) CK(cudaGraphInstantiate(&rex, g, 0));
        CK(cudaGraphDestroy(g));
        CK(cudaGraphLaunch(rex, s));
        host_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - h0).count(), ++host_n;
    };
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    std::vector<float> t[kV];
    for (int it = 0; it < 13; ++it)
        for (int v = 0; v < kV; ++v) {
            CK(cudaMemsetAsync(done, 0, (size_t)T * 4, s));   // kind 1 leaves them counted
            CK(cudaEventRecord(e0, s));
            for (int r = 0; r < vs[v].reps; ++r) {
                if (vs[v].graph) CK(cudaGraphLaunch(ge[v], s));
                else if (vs[v].recap) recap(vs[v]);
                else enqueue(vs[v]);
            }
            CK(cudaEventRecord(e1, s));
            CK(cudaEventSynchronize(e1));
            float ms;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            if (it >= 1) t[v].push_back(ms * 1000.0f / vs[v].reps);
        }
    for (int v = 0; v < kV; ++v)
        if (ge[v]) CK(cudaGraphExecDestroy(ge[v]));
    if (rex) CK(cudaGraphExecDestroy(rex));
    auto med = [](std::vector<float> x) {
        std::sort(x.begin(), x.end());
        return x[x.size() / 2];
    };
    const float a = med(t[0]);
    cudaDeviceProp pr{};
    CK(cudaGetDeviceProperties(&pr, 0));
    std::printf("  SM: %zu B shared memory (%zu reserved per CTA), %d registers, %d threads\n", pr.sharedMemPerMultiprocessor,
                pr.reservedSharedMemPerBlock, pr.regsPerMultiprocessor, pr.maxThreadsPerMultiProcessor);
    std::printf("  a4_follow, prompt of %d rows, one sequence, split kernel, chains of 8 launches between two events (us per\n"
                "  launch, medians of %zu rounds; against the first):\n", T, t[0].size());
    for (int v = 0; v < kV; ++v) std::printf("    %-46s %7.1f  %+7.1f\n", vs[v].name, med(t[v]), med(t[v]) - a);
    if (host_n) std::printf("    host time of a re-capture + exec update + launch: %.1f us (mean of %d)\n", host_us / host_n, host_n);
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    for (void* p : {(void*)mf, (void*)zf, (void*)abf, (void*)o16, (void*)q, (void*)u, (void*)done}) CK(cudaFree(p));
}

// prompt_chunked against prompt_split: one sequence of D.rows rows and one of 8,192 (the inputs repeated), f32 and bf16 rows in,
// the forms in turn, medians.
void wy_speed(Dev& D, cudaStream_t s) {
    const int T = 8192, R = D.rows;
    float *mf = dalloc<float>((size_t)T * (kM + kZ + kAB));   // rows of q k v | z | a b as src/nano's product writes them
    uint16_t* mh = dalloc<uint16_t>((size_t)T * (kM + kZ + kAB));
    uint16_t* o16 = dalloc<uint16_t>((size_t)T * kOut);
    constexpr int ld = kM + kZ + kAB;
    for (int k = 0; k < T / R; ++k) {
        const size_t at = (size_t)k * R * ld;
        auto put = [&](auto* dst, const auto* a, const auto* b, const auto* c) {
            const size_t e = sizeof(*dst);
            CK(cudaMemcpy2D(dst + at, ld * e, a, kM * e, kM * e, R, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy2D(dst + at + kM, ld * e, b, kZ * e, kZ * e, R, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy2D(dst + at + kM + kZ, ld * e, c, kAB * e, kAB * e, R, cudaMemcpyDeviceToDevice));
        };
        put(mf, D.mf, D.zf, D.abf);
        put(mh, D.m, D.z, D.ab);
    }
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    for (const int n : {R, T})
        for (const bool f32 : {true, false}) {
            const Seq q{0, n, 0, 0};
            CK(cudaStreamSynchronize(s));
            std::memcpy(D.table, &q, sizeof q);
            Layer L = make_layer(D, 0, f32, true);
            const char* p = f32 ? reinterpret_cast<const char*>(mf) : reinterpret_cast<const char*>(mh);
            const size_t e = f32 ? 4 : 2;
            L.q = p, L.k = p + kQ * e, L.v = p + (kQ + kK) * e, L.z = p + kM * e, L.a = p + (kM + kZ) * e, L.b = p + (kM + kZ + kA) * e;
            L.ld_q = L.ld_k = L.ld_v = L.ld_z = L.ld_a = L.ld_b = ld;
            L.out16 = o16, L.o_debug = nullptr;
            std::vector<float> t[2];
            for (int it = 0; it < 13; ++it)
                for (int f = 0; f < 2; ++f) {
                    CK(cudaEventRecord(e0, s));
                    for (int k = 0; k < 4; ++k)
                        CK(f ? prompt_chunked(L, reinterpret_cast<const Seq*>(D.table), 1, s) : prompt_split(L, reinterpret_cast<const Seq*>(D.table), 1, s));
                    CK(cudaEventRecord(e1, s));
                    CK(cudaEventSynchronize(e1));
                    float ms;
                    CK(cudaEventElapsedTime(&ms, e0, e1));
                    if (it >= 1) t[f].push_back(ms * 1000.0f / 4);
                }
            for (auto& v : t) std::sort(v.begin(), v.end());
            const float a = t[0][t[0].size() / 2], b = t[1][t[1].size() / 2];
            std::printf("  prompt %5d %s rows: serial %6.0f us (%.3f us per token), chunked %6.0f (%.3f), best %.3f / %.3f; %.0f GB/s in\n", n,
                        f32 ? "f32 " : "bf16", a, a / n, b, b / n, t[0][0] / n, t[1][0] / n, (double)n * ld * e / (b * 1e3));
        }
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    for (void* p : {(void*)mf, (void*)mh, (void*)o16}) CK(cudaFree(p));
}

void speed(Dev& D) {
    std::printf("speed (GPU otherwise idle; laptop state as it is)\n");
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    const size_t nflush = (size_t)64 << 20;   // 256 MB: larger than L2 by far
    float* flush = dalloc<float>(nflush);
    CK(cudaMemset(flush, 0, nflush * 4));
    const int32_t rs1 = 0;
    std::memcpy(D.table, &rs1, 4);

    // (a) one decode layer, 1 row, cold L2: a flush kernel before each launch.
    {
        Layer L = make_layer(D, 0, false, true);
        std::vector<float> t;
        for (int it = 0; it < 12; ++it) {
            flush_kernel<<<192, 256, 0, s>>>(flush, nflush, 1.0f);
            CK(cudaEventRecord(e0, s));
            CK(decode(L, D.table, 1, s, false));
            CK(cudaEventRecord(e1, s));
            CK(cudaEventSynchronize(e1));
            float ms;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            if (it >= 2) t.push_back(ms * 1000.0f);
        }
        std::sort(t.begin(), t.end());
        std::printf("  decode 1 row, one layer, cold L2 (events around one launch): best %.1f us, median %.1f us\n",
                    t[0], t[t.size() / 2]);
    }
    // (b) graphs of `layers` decode layers with PDL, each layer its own state block (as the engine), rows rows.
    auto graph_time = [&](int layers, int rows, bool early, const char* what) {
        std::vector<int32_t> rs(rows);
        for (int r = 0; r < rows; ++r) rs[r] = r;
        std::memcpy(D.table, rs.data(), rows * 4);
        cudaGraph_t g;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        for (int l = 0; l < layers; ++l) {
            Layer L = make_layer(D, 0, false, true);
            L.state_base = D.state + (size_t)l * rows * kStateFloats;
            L.early = early;
            CK(decode(L, D.table, rows, s, true));
        }
        CK(cudaStreamEndCapture(s, &g));
        CK(cudaGraphInstantiate(&ge, g, 0));
        CK(cudaGraphUpload(ge, s));
        std::vector<float> t;
        for (int it = 0; it < 15; ++it) {
            CK(cudaEventRecord(e0, s));
            CK(cudaGraphLaunch(ge, s));
            CK(cudaEventRecord(e1, s));
            CK(cudaEventSynchronize(e1));
            float ms;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            if (it >= 3) t.push_back(ms * 1000.0f / layers);
        }
        std::sort(t.begin(), t.end());
        const double bytes = 2.0 * rows * kStateBytes;   // state read + write per layer
        std::printf("  %-52s best %6.1f us, median %6.1f us per layer (state %.0f GB/s at best)\n", what, t[0],
                    t[t.size() / 2], bytes / (t[0] * 1e3));
        CK(cudaGraphExecDestroy(ge));
        CK(cudaGraphDestroy(g));
    };
    graph_time(32, 1, false, "decode 1 row, 32 layers in a graph, PDL");
    graph_time(32, 1, true, "decode 1 row, 32 layers in a graph, PDL, early state");
    graph_time(8, 4, true, "decode 4 rows, 8 layers in a graph, PDL, early state");
    graph_time(8, 32, true, "decode 32 rows, 8 layers in a graph, PDL, early state");

    // (b2) the lazy commit's window forms in their steady round (src/nano gdp_lazy): 2-row windows of `ns` slots, 32
    // layers in a graph (each its own states, 2 banks per slot, and staged rows), PDL, early; the same tables every
    // round. Eager: both rows' states stored. Form 1 keeping 2: the last row's state only; keeping 1: one row replayed
    // and committed in place, then the last row's state. Form 2: the kept rows replayed and committed, no row stored.
    // Only the GDP core: in the engine the replay and its store run before the PDL wait, beside the input product.
    {
        constexpr int kL = 32;
        const int nsm = 8;
        float* st = dalloc<float>((size_t)kL * nsm * 2 * kStateFloats);
        uint16_t* stg = dalloc<uint16_t>((size_t)kL * nsm * 2 * kStageRow);
        CK(cudaMemset(st, 0, (size_t)kL * nsm * 2 * kStateBytes));
        CK(cudaMemset(stg, 0, (size_t)kL * nsm * 2 * kStageRow * 2));
        int32_t* const t_seq = D.table, *const t_out = D.table + 64, *const t_pend = D.table + 256;
        auto lazy_time = [&](int ns, int form, int keep, const char* what) {
            for (int q = 0; q < ns; ++q) {
                const Seq sq{2 * q, 2, 2 * q, 0};
                std::memcpy(t_seq + 4 * q, &sq, sizeof sq);
                Pend pe{2 * q, 0, -1, 0};
                if (form == 0) {
                    t_out[2 * q] = 2 * q + 1, t_out[2 * q + 1] = 2 * q;
                } else {
                    pe.put = 2 * q;
                    pe.nrows = form == 1 ? (keep == 2 ? 0 : keep) : keep;
                    pe.flags = pe.nrows > 0 ? kPendStore : 0;
                    t_out[2 * q] = -1, t_out[2 * q + 1] = form == 1 ? 2 * q + 1 : -1;
                }
                std::memcpy(t_pend + 4 * q, &pe, sizeof pe);
            }
            cudaGraph_t g;
            cudaGraphExec_t ge;
            CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            for (int l = 0; l < kL; ++l) {
                Layer L = make_layer(D, 0, true, true);
                L.state_base = st + (size_t)l * nsm * 2 * kStateFloats;
                L.stage = stg + (size_t)l * nsm * 2 * kStageRow, L.ld_stage = kStageRow;
                L.pend = reinterpret_cast<const Pend*>(t_pend);
                L.early = true;
                CK(window(L, reinterpret_cast<const Seq*>(t_seq), ns, t_out, s, true));
            }
            CK(cudaStreamEndCapture(s, &g));
            CK(cudaGraphInstantiate(&ge, g, 0));
            CK(cudaGraphUpload(ge, s));
            std::vector<float> t;
            for (int it = 0; it < 15; ++it) {
                CK(cudaEventRecord(e0, s));
                CK(cudaGraphLaunch(ge, s));
                CK(cudaEventRecord(e1, s));
                CK(cudaEventSynchronize(e1));
                float ms;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                if (it >= 3) t.push_back(ms * 1000.0f / kL);
            }
            std::sort(t.begin(), t.end());
            std::printf("  window %d x 2, %-44s best %6.1f us, median %6.1f us per layer\n", ns, what, t[0], t[t.size() / 2]);
            CK(cudaGraphExecDestroy(ge));
            CK(cudaGraphDestroy(g));
        };
        for (const int ns : {1, 8}) {
            lazy_time(ns, 0, 2, "eager (2 states stored)");
            lazy_time(ns, 1, 2, "form 1 keeping 2 (1 state, no replay)");
            lazy_time(ns, 1, 1, "form 1 keeping 1 (replay 1 + 2 stores)");
            lazy_time(ns, 2, 2, "form 2 keeping 2 (replay 2 + 1 store)");
            lazy_time(ns, 2, 1, "form 2 keeping 1 (replay 1 + 1 store)");
            lazy_time(ns, 0, 2, "eager again");
        }
        CK(cudaFree(st));
        CK(cudaFree(stg));
    }

    // (c) prompt: one sequence of D.rows rows, one layer per launch, both forms in the order cta split split cta (the
    // GPU's clock drifts), f32 input rows as the engine's.
    for (int k = 0; k < 4; ++k) {
        const bool split_form = k == 1 || k == 2;
        const int T = D.rows;
        const Seq q{0, T, 0, 0};
        std::memcpy(D.table, &q, sizeof(Seq));
        Layer L = make_layer(D, 0, true, true);
        std::vector<float> t;
        for (int it = 0; it < 6; ++it) {
            CK(cudaEventRecord(e0, s));
            CK(split_form ? prompt_split(L, reinterpret_cast<const Seq*>(D.table), 1, s, false)
                          : prompt_cta(L, reinterpret_cast<const Seq*>(D.table), 1, s, false));
            CK(cudaEventRecord(e1, s));
            CK(cudaEventSynchronize(e1));
            float ms;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            if (it >= 1) t.push_back(ms * 1000.0f);
        }
        std::sort(t.begin(), t.end());
        std::printf("  prompt %d rows, one layer, %-7s best %4.0f us = %.3f us per token and layer (%.1f us per token for 32)\n",
                    T, split_form ? "split:" : "one-CTA:", t[0], t[0] / T, 32.0 * t[0] / T);
    }
    // (d) q8 (src/nano qcore8): the split prompt writing bf16 rows and kern/prod's int8 group pass over them, against the
    // prompt writing the int8 rows itself (no bf16 rows); the three launches in turn, medians.
    {
        const int T = D.rows;
        int8_t* q8 = dalloc<int8_t>((size_t)T * kOut);
        float* xs8 = dalloc<float>((size_t)T * kOut / 32);
        const Seq q{0, T, 0, 0};
        std::memcpy(D.table, &q, sizeof(Seq));
        const Seq* tab = reinterpret_cast<const Seq*>(D.table);
        const Layer L16 = make_layer(D, 0, true, true);
        Layer L8 = L16;
        L8.out16 = nullptr, L8.q8 = q8, L8.ld_q8 = kOut, L8.xs8 = xs8;
        cudaEvent_t e2, e3;
        CK(cudaEventCreate(&e2));
        CK(cudaEventCreate(&e3));
        std::vector<float> tc, tp, tq;
        for (int it = 0; it < 16; ++it) {
            CK(cudaEventRecord(e0, s));
            CK(prompt_split(L16, tab, 1, s, false));
            CK(cudaEventRecord(e1, s));
            CK(fp4::kern::prod8g_quantize(fp4::kern::XFmt::x16, D.out16, kOut, kOut, q8, kOut, xs8, T, nullptr, s, false));
            CK(cudaEventRecord(e2, s));
            CK(prompt_split(L8, tab, 1, s, false));
            CK(cudaEventRecord(e3, s));
            CK(cudaEventSynchronize(e3));
            float a, b, c;
            CK(cudaEventElapsedTime(&a, e0, e1));
            CK(cudaEventElapsedTime(&b, e1, e2));
            CK(cudaEventElapsedTime(&c, e2, e3));
            if (it >= 1) tc.push_back(a * 1000.0f), tp.push_back(b * 1000.0f), tq.push_back(c * 1000.0f);
        }
        auto med = [](std::vector<float> v) {
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        const float c = med(tc), p = med(tp), w = med(tq);
        std::printf("  prompt %d rows, split, q8 (medians of %zu): bf16 rows %.0f us + int8 pass %.1f us = %.0f us; int8 rows "
                    "written by the prompt %.0f us (%+.1f us, %+.2f %% of the two)\n",
                    T, tc.size(), c, p, c + p, w, w - c - p, 100.0 * (w - c - p) / (c + p));
        CK(cudaEventDestroy(e2));
        CK(cudaEventDestroy(e3));
        CK(cudaFree(q8));
        CK(cudaFree(xs8));
    }
    follow_speed(D, s);
    CK(cudaFree(flush));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    CK(cudaStreamDestroy(s));
}

}   // namespace

int main(int argc, char** argv) {
    bool do_check = false, do_speed = false, do_prof = false, do_follow = false, do_wy = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "check")) do_check = true;
        else if (!std::strcmp(argv[i], "speed")) do_speed = true;
        else if (!std::strcmp(argv[i], "prof")) do_prof = true;
        else if (!std::strcmp(argv[i], "follow")) do_follow = true;
        else if (!std::strcmp(argv[i], "wy")) do_wy = true;
        else {
            std::printf("usage: kern_gdp_tests [check] [speed] [prof] [follow] [wy]\n");
            return 1;
        }
    }
    if (!do_check && !do_speed && !do_prof && !do_follow && !do_wy) do_check = do_speed = true;

    // Random weights in the checkpoint's ranges (spec 00 [C3]: A_log -4.47..7.84, dt_bias -10.2..3.8), inputs ~ N(0, 1).
    std::mt19937 rng(20261218);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    HostW W;
    W.qc.resize((size_t)kQ * 4), W.kc.resize((size_t)kK * 4), W.vc.resize((size_t)kV * 4);
    for (auto* v : {&W.qc, &W.kc, &W.vc})
        for (auto& x : *v) x = f2bf(0.35f * nd(rng));
    W.alog.resize(kHeads), W.dtb.resize(kHeads), W.onorm.resize(kZ);
    for (int h = 0; h < kHeads; ++h) {
        W.alog[h] = f2bf(-4.47f + 9.0f * ud(rng));
        W.dtb[h] = f2bf(-10.2f + 14.0f * ud(rng));
    }
    W.alog[5] = f2bf(7.84f);    // exp(g) underflows to 0: the head forgets everything
    W.alog[6] = f2bf(-4.47f);   // almost no decay
    W.dtb[6] = f2bf(3.8f);
    W.dtb[7] = f2bf(25.0f);     // softplus in its linear range
    for (auto& x : W.onorm) x = f2bf(0.4f + 1.9f * ud(rng));

    const int rows = 1024;
    Rows R;
    R.n = rows;
    std::vector<float> mf((size_t)rows * kM), zf((size_t)rows * kZ), abf((size_t)rows * kAB);
    for (auto& x : mf) x = nd(rng);
    for (auto& x : zf) x = 1.5f * nd(rng);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < kAB; ++c) abf[(size_t)r * kAB + c] = (c < kA ? 2.0f : 2.5f) * nd(rng);
    R.m.resize(mf.size()), R.z.resize(zf.size()), R.ab.resize(abf.size());
    for (size_t e = 0; e < mf.size(); ++e) R.m[e] = f2bf(mf[e]);
    for (size_t e = 0; e < zf.size(); ++e) R.z[e] = f2bf(zf[e]);
    for (size_t e = 0; e < abf.size(); ++e) R.ab[e] = f2bf(abf[e]);

    Dev D{};
    D.rows = rows;
    D.slots = 256;   // speed: 32 layers x 1 row, 8 layers x 32 rows
    D.qc = dalloc<uint16_t>(W.qc.size()), D.kc = dalloc<uint16_t>(W.kc.size()), D.vc = dalloc<uint16_t>(W.vc.size());
    D.alog = dalloc<uint16_t>(kHeads), D.dtb = dalloc<uint16_t>(kHeads), D.onorm = dalloc<uint16_t>(kZ);
    up(D.qc, W.qc), up(D.kc, W.kc), up(D.vc, W.vc), up(D.alog, W.alog), up(D.dtb, W.dtb), up(D.onorm, W.onorm);
    D.m = dalloc<uint16_t>(R.m.size()), D.z = dalloc<uint16_t>(R.z.size()), D.ab = dalloc<uint16_t>(R.ab.size());
    up(D.m, R.m), up(D.z, R.z), up(D.ab, R.ab);
    D.mf = dalloc<float>(mf.size()), D.zf = dalloc<float>(zf.size()), D.abf = dalloc<float>(abf.size());
    up(D.mf, mf), up(D.zf, zf), up(D.abf, abf);
    D.out = dalloc<float>((size_t)rows * kOut), D.o = dalloc<float>((size_t)rows * kOut);
    D.out16 = dalloc<uint16_t>((size_t)rows * kOut);
    D.state = dalloc<float>((size_t)D.slots * kStateFloats);
    CK(cudaMemset(D.state, 0, (size_t)D.slots * kStateBytes));
    CK(cudaHostAlloc(&D.table, 4096, cudaHostAllocMapped));

    if (do_check) checks(D, W, R);
    if (do_check || do_wy) wy_checks(D, W, R);
    if (do_speed) speed(D);
    if (do_follow && !do_speed) {   // only section (e) of speed
        cudaStream_t s;
        CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        follow_speed(D, s);
        CK(cudaStreamDestroy(s));
    }
    if (do_speed || do_wy) {
        cudaStream_t s;
        CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        wy_speed(D, s);
        CK(cudaStreamDestroy(s));
    }
    if (do_prof) {   // one prompt launch of all rows and one 1-row decode, nothing checked: for Nsight Compute
        const Seq q{0, D.rows, 0, 0};
        std::memcpy(D.table, &q, sizeof(Seq));
        CK(prompt(make_layer(D, 0, false, true), reinterpret_cast<const Seq*>(D.table), 1, 0, false));
        CK(cudaDeviceSynchronize());
        const int32_t r1 = 1;
        std::memcpy(D.table, &r1, 4);
        CK(decode(make_layer(D, 0, false, true), D.table, 1, 0, false));
        CK(cudaDeviceSynchronize());
        std::printf("prof: one prompt launch of %d rows, one 1-row decode\n", D.rows);
    }
    if (do_check || do_wy) std::printf("%s: %d checks, %d failed\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
