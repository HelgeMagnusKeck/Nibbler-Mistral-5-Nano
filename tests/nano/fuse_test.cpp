// fuse_test.cpp - nano_fuse_test: the decode step's fused small kernels against the launches they replace, no model.
// Lever 1: k::route_group against k::route + k::moe_group_build (the same ids and weights bit for bit; the same tiles,
// ranges and per-expert pairs), on random logits and on logits with many tied keys, at 1 .. 264 rows, twice in a row
// (the ticket is left at zero), the experts ascending and in a shuffled order (lever 58's `ord`). Lever 3:
// k::moe_combine_parts against experts_w2_parts_sum + moe_combine (the same bits). Lever 2: k::reads / k::write_read as
// clusters (k::rw_cluster_rows) against the one-CTA form (the same streams and reads). Levers 67 and 24: the int8 rows
// the prompt's reads write (each read's Q8To, alone and together) against kern::prod8g_quantize of the bf16 rows (the
// same codes and scales). Then the speed of each form as CUDA graphs of 28 layers (PDL launches as in the decode graph),
// medians of alternating replays.
// Run: pwsh -File tools\gpu.ps1 -TimeoutSec 120 build\<name>\bin\nano_fuse_test.exe [--reps 21]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "src/kern/prod/k8.h"
#include "src/nano/dims.h"
#include "src/nano/kernels.h"
#include "src/nano/moe_prompt.h"
#include "src/nano/moe_sparse.h"

namespace {

using namespace fp4;
using namespace fp4::nano;

struct Rng {
    uint64_t s;
    uint64_t next() {
        s ^= s << 13, s ^= s >> 7, s ^= s << 17;
        return s;
    }
    double uni() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
    double gauss() {
        const double u = std::max(uni(), 1e-300), v = uni();
        return std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v);
    }
};

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0 : v[v.size() / 2];
}

uint16_t to_bf16(float f) {   // round to nearest even (no NaN here)
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

#define CK(x)                                                                                    \
    do {                                                                                         \
        const cudaError_t e_ = (x);                                                              \
        if (e_ != cudaSuccess) return std::printf("FAIL %s: %s\n", #x, cudaGetErrorString(e_)), 1; \
    } while (0)

constexpr int kMaxRows = 264;   // the decode graphs' most rows (8 slots x 33)
constexpr int kMaxPairs = kMaxRows * kExpertsPerToken;

struct Groups {
    int nq = 0, nq2 = 0;
    std::vector<k::ExpertTile> qt, qt2;
    std::vector<int> qdone;
    std::vector<int32_t> spair, sexp;
};

int read_groups(const k::MoeGroup& g, int npairs, Groups& o) {
    CK(cudaMemcpy(&o.nq, g.nq, 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&o.nq2, g.nq2, 4, cudaMemcpyDeviceToHost));
    if (o.nq < 0 || o.nq > npairs + kExperts || o.nq2 < 0 || o.nq2 > npairs + kExperts) return std::printf("FAIL tile counts %d %d\n", o.nq, o.nq2), 1;
    o.qt.resize(static_cast<size_t>(o.nq));
    o.qt2.resize(static_cast<size_t>(o.nq2));
    o.qdone.resize(static_cast<size_t>(o.nq));
    o.spair.resize(static_cast<size_t>(npairs));
    o.sexp.resize(static_cast<size_t>(npairs));
    CK(cudaMemcpy(o.qt.data(), g.qt, o.qt.size() * sizeof(k::ExpertTile), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o.qt2.data(), g.qt2, o.qt2.size() * sizeof(k::ExpertTile), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o.qdone.data(), g.qdone, o.qdone.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o.spair.data(), g.spair, o.spair.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o.sexp.data(), g.sexp, o.sexp.size() * 4, cudaMemcpyDeviceToHost));
    return 0;
}

bool same_tile(const k::ExpertTile& a, const k::ExpertTile& b) { return a.e == b.e && a.n0 == b.n0 && a.nend == b.nend && a.base == b.base; }

// The groups of two launches agree: the tiles, the ranges, each range's set of pairs, every slot's expert.
bool same_groups(const Groups& a, const Groups& b, const std::vector<int32_t>& ids, std::string& why) {
    if (a.nq != b.nq || a.nq2 != b.nq2) return why = "tile counts", false;
    for (size_t i = 0; i < a.qt.size(); ++i)
        if (!same_tile(a.qt[i], b.qt[i])) return why = "tile " + std::to_string(i), false;
    for (size_t i = 0; i < a.qt2.size(); ++i)
        if (!same_tile(a.qt2[i], b.qt2[i])) return why = "wide tile " + std::to_string(i), false;
    for (int v : b.qdone)
        if (v != 0) return why = "qdone not zero", false;
    for (const k::ExpertTile& t : a.qt) {
        if (t.n0 != 0) continue;
        std::vector<int32_t> x(a.spair.begin() + t.base, a.spair.begin() + t.base + t.nend), y(b.spair.begin() + t.base, b.spair.begin() + t.base + t.nend);
        std::sort(x.begin(), x.end());
        std::sort(y.begin(), y.end());
        if (x != y) return why = "pairs of expert " + std::to_string(t.e), false;
    }
    for (size_t sl = 0; sl < b.sexp.size(); ++sl)
        if (b.sexp[sl] != ids[static_cast<size_t>(b.spair[sl])]) return why = "slot expert " + std::to_string(sl), false;
    return true;
}

// The tiles take the chosen experts in the order ord (ascending without one), each expert's pairs in one range, the
// ranges one after another.
bool in_order(const Groups& g, const std::vector<int32_t>& ids, const std::vector<uint16_t>* ord) {
    int cnt[kExperts] = {};
    for (int32_t e : ids) ++cnt[e];
    size_t q = 0, q2 = 0;
    int base = 0;
    for (int i = 0; i < kExperts; ++i) {
        const int e = ord ? (*ord)[static_cast<size_t>(i)] : i, c = cnt[e];
        for (int n0 = 0; n0 < c; n0 += k::kGroupCols, ++q)
            if (q >= g.qt.size() || !same_tile(g.qt[q], {e, n0, c, base})) return false;
        for (int n0 = 0; n0 < c; n0 += k::kGroupCols2, ++q2)
            if (q2 >= g.qt2.size() || !same_tile(g.qt2[q2], {e, n0, c, base})) return false;
        base += c;
    }
    return q == g.qt.size() && q2 == g.qt2.size();
}

int run(int argc, char** argv) {
    int reps = 21;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--reps") reps = std::max(3, std::atoi(argv[i + 1]));
        else return std::printf("FAIL unknown argument %s\n", argv[i]), 1;
    }
    cudaStream_t s = nullptr;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    float *z = nullptr, *bias = nullptr, *wts0 = nullptr, *wts1 = nullptr, *parts = nullptr, *y = nullptr;
    int32_t *ids0 = nullptr, *ids1 = nullptr, *seq = nullptr;
    int* ticket = nullptr;
    uint16_t *lnorm = nullptr, *out0 = nullptr, *out1 = nullptr;
    void *gb0 = nullptr, *gb1 = nullptr;
    float* flat = nullptr;
    uint16_t *lat0 = nullptr, *lat1 = nullptr;
    CK(cudaMalloc(&flat, static_cast<size_t>(kMaxRows) * kLatent * 4));
    CK(cudaMalloc(&lat0, static_cast<size_t>(kMaxRows) * kLatent * 2));
    CK(cudaMalloc(&lat1, static_cast<size_t>(kMaxRows) * kLatent * 2));
    CK(cudaMalloc(&z, static_cast<size_t>(kMaxRows) * kExperts * 4));
    CK(cudaMalloc(&bias, kExperts * 4));
    CK(cudaMalloc(&wts0, kMaxPairs * 4));
    CK(cudaMalloc(&wts1, kMaxPairs * 4));
    CK(cudaMalloc(&ids0, kMaxPairs * 4));
    CK(cudaMalloc(&ids1, kMaxPairs * 4));
    CK(cudaMalloc(&seq, kMaxPairs * 4));
    CK(cudaMalloc(&ticket, 64));
    CK(cudaMemset(ticket, 0, 64));
    CK(cudaMalloc(&parts, static_cast<size_t>(kMaxPairs) * 8 * kLatent * 4));
    CK(cudaMalloc(&y, static_cast<size_t>(kMaxPairs) * kLatent * 4));
    CK(cudaMalloc(&lnorm, kLatent * 2));
    CK(cudaMalloc(&out0, static_cast<size_t>(kMaxRows) * kLatent * 2));
    CK(cudaMalloc(&out1, static_cast<size_t>(kMaxRows) * kLatent * 2));
    const size_t gbytes = k::moe_group_bytes(kMaxPairs);
    CK(cudaMalloc(&gb0, gbytes));
    CK(cudaMalloc(&gb1, gbytes));
    CK(cudaMemset(gb0, 0, gbytes));
    CK(cudaMemset(gb1, 0x5a, gbytes));   // qdone must come back zero
    const k::MoeGroup g0 = k::moe_group(gb0, kMaxPairs), g1 = k::moe_group(gb1, kMaxPairs);
    {
        std::vector<int32_t> sq(kMaxPairs);
        for (int i = 0; i < kMaxPairs; ++i) sq[static_cast<size_t>(i)] = i;
        CK(cudaMemcpy(seq, sq.data(), sq.size() * 4, cudaMemcpyHostToDevice));
    }
    Rng rng{0x9e3779b97f4a7c15ull};
    std::vector<float> hb(kExperts);
    for (float& v : hb) v = static_cast<float>(0.05 * rng.gauss());
    CK(cudaMemcpy(bias, hb.data(), kExperts * 4, cudaMemcpyHostToDevice));
    std::vector<uint16_t> hl(kLatent);
    for (uint16_t& v : hl) v = to_bf16(static_cast<float>(1.0 + 0.3 * rng.gauss()));
    CK(cudaMemcpy(lnorm, hl.data(), kLatent * 2, cudaMemcpyHostToDevice));

    std::vector<uint16_t> ho(kExperts);   // a shuffled order of the experts
    for (int e = 0; e < kExperts; ++e) ho[static_cast<size_t>(e)] = static_cast<uint16_t>(e);
    for (int e = kExperts - 1; e > 0; --e) std::swap(ho[static_cast<size_t>(e)], ho[static_cast<size_t>(rng.next() % static_cast<uint64_t>(e + 1))]);
    uint16_t* dord = nullptr;
    CK(cudaMalloc(&dord, kExperts * 2));
    CK(cudaMemcpy(dord, ho.data(), kExperts * 2, cudaMemcpyHostToDevice));

    // ---- lever 1: route + grouping
    int checks = 0;
    const int rows_list[] = {1, 2, 3, 8, 16, 33, 64, 264};
    for (int form = 0; form < 3; ++form) {   // 0: random logits, 1: few levels (tied keys, bias 0), 2: one expert set for all rows
        if (form == 1) CK(cudaMemset(bias, 0, kExperts * 4));
        if (form == 2) CK(cudaMemcpy(bias, hb.data(), kExperts * 4, cudaMemcpyHostToDevice));
        for (int n : rows_list) {
            std::vector<float> hz(static_cast<size_t>(n) * kExperts);
            for (int r = 0; r < n; ++r)
                for (int e = 0; e < kExperts; ++e) {
                    float v = static_cast<float>(2.0 * rng.gauss() - 1.0);
                    if (form == 1) v = static_cast<float>(static_cast<int>(rng.uni() * 4)) - 1.f;   // 4 levels: ties everywhere
                    if (form == 2) v = static_cast<float>(e % 37 == 3 ? 4.0 + 0.01 * (e % 11) : -2.0 + 0.1 * rng.gauss());
                    hz[static_cast<size_t>(r) * kExperts + static_cast<size_t>(e)] = v;
                }
            CK(cudaMemcpy(z, hz.data(), hz.size() * 4, cudaMemcpyHostToDevice));
            std::vector<float> hx(static_cast<size_t>(n) * kLatent);
            for (float& v : hx) v = static_cast<float>(rng.gauss() * (rng.uni() < 0.02 ? 1e4 : 1.0));   // some past f16's range
            CK(cudaMemcpy(flat, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
            const int P = n * kExpertsPerToken;
            for (int pass = 0; pass < 3; ++pass) {   // 0: without the rounding, 1: with it, 2: with it in the shuffled order
                const bool twice = pass > 0;
                const uint16_t* ord = pass == 2 ? dord : nullptr;
                CK(k::route(z, n, bias, ids0, wts0, s));
                CK(k::moe_group_build(ids0, P, g0, s, ord));
                CK(k::gather_f16(flat, kLatent, kLatent, nullptr, n, lat0, s));
                CK(k::route_group(z, n, bias, ids1, wts1, g1, ticket, s, twice ? flat : nullptr, lat1, ord));
                CK(cudaStreamSynchronize(s));
                if (twice) {
                    std::vector<uint16_t> la(static_cast<size_t>(n) * kLatent), lb(la.size());
                    CK(cudaMemcpy(la.data(), lat0, la.size() * 2, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(lb.data(), lat1, lb.size() * 2, cudaMemcpyDeviceToHost));
                    if (la != lb) return std::printf("FAIL latent rounding in route_group, %d rows\n", n), 1;
                }
                std::vector<int32_t> a(static_cast<size_t>(P)), b(static_cast<size_t>(P));
                std::vector<uint32_t> wa(static_cast<size_t>(P)), wb(static_cast<size_t>(P));
                CK(cudaMemcpy(a.data(), ids0, a.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(b.data(), ids1, b.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(wa.data(), wts0, wa.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(wb.data(), wts1, wb.size() * 4, cudaMemcpyDeviceToHost));
                if (a != b) return std::printf("FAIL route ids, form %d, %d rows\n", form, n), 1;
                if (wa != wb) return std::printf("FAIL route weights, form %d, %d rows\n", form, n), 1;
                Groups ga, gb;
                if (read_groups(g0, P, ga) || read_groups(g1, P, gb)) return 1;
                std::string why;
                if (!same_groups(ga, gb, a, why)) return std::printf("FAIL grouping, form %d, %d rows: %s\n", form, n, why.c_str()), 1;
                if (!in_order(ga, a, ord ? &ho : nullptr)) return std::printf("FAIL grouping order, form %d, %d rows, pass %d\n", form, n, pass), 1;
                int tk = -1;
                CK(cudaMemcpy(&tk, ticket, 4, cudaMemcpyDeviceToHost));
                if (tk != 0) return std::printf("FAIL ticket %d after %d rows\n", tk, n), 1;
                ++checks;
            }
        }
    }
    std::printf("route_group: ids, weights, tiles, ranges and pairs equal to route + moe_group_build, the latent rows to gather_f16's: "
                "%d launches (3 kinds of logits x 1..264 rows x without and with the rounding, and in a shuffled order of the "
                "experts), ticket back at 0\n", checks);

    // ---- lever 3: combine with the parts' sum
    int cchecks = 0;
    for (int n : rows_list) {
        const int P = n * kExpertsPerToken;
        std::vector<float> hp(static_cast<size_t>(P) * 8 * kLatent);
        for (float& v : hp) v = rng.uni() < 0.3 ? 0.f : static_cast<float>(0.02 * rng.gauss() * (rng.uni() < 0.05 ? 30.0 : 1.0));
        CK(cudaMemcpy(parts, hp.data(), hp.size() * 4, cudaMemcpyHostToDevice));
        std::vector<float> hw(static_cast<size_t>(P));
        for (float& v : hw) v = static_cast<float>(0.1 + 0.5 * rng.uni());
        CK(cudaMemcpy(wts0, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
        CK(k::experts_w2_parts_sum(parts, y, P, s));
        CK(k::moe_combine(y, seq, wts0, n, lnorm, out0, s));
        CK(k::moe_combine_parts(parts, wts0, n, lnorm, out1, s));
        CK(cudaStreamSynchronize(s));
        std::vector<uint16_t> a(static_cast<size_t>(n) * kLatent), b(a.size());
        CK(cudaMemcpy(a.data(), out0, a.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data(), out1, b.size() * 2, cudaMemcpyDeviceToHost));
        if (a != b) {
            size_t i = 0;
            while (a[i] == b[i]) ++i;
            return std::printf("FAIL combine with parts, %d rows: row %zu column %zu %04x against %04x\n", n, i / kLatent, i % kLatent, b[i], a[i]), 1;
        }
        ++cchecks;
    }
    std::printf("moe_combine_parts: the bits of experts_w2_parts_sum + moe_combine at %d row counts (1..264)\n", cchecks);

    // ---- lever 2: reads and write_read of few rows as clusters
    uint16_t *R0 = nullptr, *R1 = nullptr, *o00 = nullptr, *o01 = nullptr, *o10 = nullptr, *o11 = nullptr, *nw0 = nullptr, *nw1 = nullptr;
    float *u1 = nullptr, *u2 = nullptr;
    constexpr int kRwRows = 64;
    const size_t rbytes = static_cast<size_t>(kRwRows) * kStreams * kDim * 2, obytes = static_cast<size_t>(kRwRows) * kDim * 2;
    CK(cudaMalloc(&R0, rbytes));
    CK(cudaMalloc(&R1, rbytes));
    for (uint16_t** o : {&o00, &o01, &o10, &o11}) CK(cudaMalloc(o, obytes));
    CK(cudaMalloc(&nw0, kDim * 2));
    CK(cudaMalloc(&nw1, kDim * 2));
    CK(cudaMalloc(&u1, static_cast<size_t>(kRwRows) * kDim * 4));
    CK(cudaMalloc(&u2, static_cast<size_t>(kRwRows) * kDim * 4));
    {
        std::vector<uint16_t> hr(static_cast<size_t>(kRwRows) * kStreams * kDim), hn(kDim);
        for (uint16_t& v : hr) v = to_bf16(static_cast<float>(rng.gauss() * (rng.uni() < 0.01 ? 40.0 : 1.0)));
        CK(cudaMemcpy(R0, hr.data(), rbytes, cudaMemcpyHostToDevice));
        for (uint16_t& v : hn) v = to_bf16(static_cast<float>(1.0 + 0.2 * rng.gauss()));
        CK(cudaMemcpy(nw0, hn.data(), kDim * 2, cudaMemcpyHostToDevice));
        for (uint16_t& v : hn) v = to_bf16(static_cast<float>(0.5 + 0.2 * rng.gauss()));
        CK(cudaMemcpy(nw1, hn.data(), kDim * 2, cudaMemcpyHostToDevice));
        std::vector<float> hu(static_cast<size_t>(kRwRows) * kDim);
        for (float& v : hu) v = static_cast<float>(0.3 * rng.gauss());
        CK(cudaMemcpy(u1, hu.data(), hu.size() * 4, cudaMemcpyHostToDevice));
        for (float& v : hu) v = static_cast<float>(0.1 * rng.gauss());
        CK(cudaMemcpy(u2, hu.data(), hu.size() * 4, cudaMemcpyHostToDevice));
    }
    const k::Write3 w3{0.7f, -0.4f, 1.1f, 0.95f, 1.0f, 0.9f};
    int rchecks = 0;
    for (int n : {1, 2, 3, 8, 17, 32}) {
        for (int nr = 0; nr <= 2; ++nr)
            for (int mode = 0; mode < 3; ++mode) {   // 0: write with u1, 1: write with u1 + u2, 2: reads alone
                if (mode == 2 && nr == 0) continue;
                const k::ReadTo qa[2] = {{k::Read3{0.3f, 0.5f, 0.2f, nw0}, o00}, {k::Read3{-0.1f, 0.8f, 0.4f, nw1}, o01}};
                const k::ReadTo qb[2] = {{k::Read3{0.3f, 0.5f, 0.2f, nw0}, o10}, {k::Read3{-0.1f, 0.8f, 0.4f, nw1}, o11}};
                CK(cudaMemcpy(R1, R0, rbytes, cudaMemcpyDeviceToDevice));
                CK(cudaMemset(o00, 0, obytes));
                CK(cudaMemset(o01, 0, obytes));
                CK(cudaMemset(o10, 0xff, obytes));
                CK(cudaMemset(o11, 0xff, obytes));
                CK(cudaDeviceSynchronize());   // the memsets are the null stream's, s does not wait for it
                const float* b = mode == 1 ? u2 : nullptr;
                k::rw_cluster_rows(0);
                if (mode == 2) CK(k::reads(R0, n, qa, nr, s));
                else CK(k::write_read(R0, n, u1, kDim, b, kDim, w3, qa, nr, s));
                k::rw_cluster_rows(-1);
                if (mode == 2) CK(k::reads(R1, n, qb, nr, s));
                else CK(k::write_read(R1, n, u1, kDim, b, kDim, w3, qb, nr, s));
                CK(cudaStreamSynchronize(s));
                std::vector<uint16_t> ra(rbytes / 2), rb(rbytes / 2), xa(static_cast<size_t>(n) * kDim), xb(xa.size());
                CK(cudaMemcpy(ra.data(), R0, rbytes, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(rb.data(), R1, rbytes, cudaMemcpyDeviceToHost));
                if (ra != rb) return std::printf("FAIL cluster write, %d rows, %d reads, mode %d: streams differ\n", n, nr, mode), 1;
                for (int q = 0; q < nr; ++q) {
                    CK(cudaMemcpy(xa.data(), q ? o01 : o00, xa.size() * 2, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(xb.data(), q ? o11 : o10, xb.size() * 2, cudaMemcpyDeviceToHost));
                    if (xa != xb) {
                        size_t i = 0;
                        while (xa[i] == xb[i]) ++i;
                        return std::printf("FAIL cluster read %d, %d rows, %d reads, mode %d: row %zu column %zu %04x against %04x\n", q, n, nr, mode,
                                           i / kDim, i % kDim, xb[i], xa[i]), 1;
                    }
                }
                CK(cudaMemcpy(R0, R1, rbytes, cudaMemcpyDeviceToDevice));   // the next case from the streams as written
                ++rchecks;
            }
    }
    std::printf("reads / write_read as clusters: the streams and reads of the one-CTA form, %d cases (1..32 rows, 0..2 reads, "
                "with and without a second update, reads alone)\n", rchecks);

    // ---- levers 67 and 24: the reads' int8 rows, bit 0 the first read's and bit 1 the second's
    int8_t* qc[3] = {};   // the first read's, the second's, the pass's
    float* qs[3] = {};
    const size_t cbytes = static_cast<size_t>(kRwRows) * kDim, sbytes = static_cast<size_t>(kRwRows) * (kDim / 32) * 4;
    for (int i = 0; i < 3; ++i) {
        CK(cudaMalloc(&qc[i], cbytes));
        CK(cudaMalloc(&qs[i], sbytes));
    }
    int qchecks = 0;
    for (int n : {1, 7, 64})
        for (int which = 1; which <= 3; ++which)
            for (int mode = 0; mode < 4; ++mode) {   // bit 0: write_read, else reads; bit 1: the bf16 rows not kept
                const k::ReadTo qa[2] = {{k::Read3{0.3f, 0.5f, 0.2f, nw0}, o00}, {k::Read3{-0.1f, 0.8f, 0.4f, nw1}, o01}};
                const k::ReadTo qb[2] = {{qa[0].r, o10}, {qa[1].r, o11}};
                const bool keep = (mode & 2) == 0;
                const k::Q8To t0{qc[0], kDim, qs[0], keep}, t1{qc[1], kDim, qs[1], keep};
                const k::Q8To *q8 = which & 1 ? &t0 : nullptr, *q8b = which & 2 ? &t1 : nullptr;
                CK(cudaMemcpy(R1, R0, rbytes, cudaMemcpyDeviceToDevice));
                CK(cudaMemset(o10, 0xff, obytes));
                CK(cudaMemset(o11, 0xff, obytes));
                if (mode & 1) {
                    CK(k::write_read(R0, n, u1, kDim, u2, kDim, w3, qa, 2, s));
                    CK(k::write_read(R1, n, u1, kDim, u2, kDim, w3, qb, 2, s, nullptr, q8, q8b));
                } else {
                    CK(k::reads(R0, n, qa, 2, s));
                    CK(k::reads(R1, n, qb, 2, s, nullptr, q8, q8b));
                }
                CK(cudaStreamSynchronize(s));
                const size_t nx = static_cast<size_t>(n) * kDim, ns = static_cast<size_t>(n) * (kDim / 32);
                for (int q = 0; q < 2; ++q) {
                    const bool codes = (which >> q) & 1;
                    std::vector<uint16_t> xa(nx), xb(nx);
                    CK(cudaMemcpy(xa.data(), q ? o01 : o00, nx * 2, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(xb.data(), q ? o11 : o10, nx * 2, cudaMemcpyDeviceToHost));
                    if (codes && !keep) std::fill(xa.begin(), xa.end(), uint16_t{0xffff});   // untouched
                    if (xa != xb) return std::printf("FAIL int8 reads (%d), %d rows, mode %d: read %d's bf16 rows\n", which, n, mode, q), 1;
                    if (!codes) continue;
                    CK(kern::prod8g_quantize(kern::XFmt::x16, q ? o01 : o00, kDim, kDim, qc[2], kDim, qs[2], n, nullptr, s));
                    CK(cudaStreamSynchronize(s));
                    std::vector<int8_t> ca(nx), cb(nx);
                    std::vector<float> sa(ns), sb(ns);
                    CK(cudaMemcpy(ca.data(), qc[2], nx, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(cb.data(), qc[q], nx, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(sa.data(), qs[2], ns * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(sb.data(), qs[q], ns * 4, cudaMemcpyDeviceToHost));
                    if (ca != cb || std::memcmp(sa.data(), sb.data(), ns * 4) != 0)
                        return std::printf("FAIL int8 reads (%d), %d rows, mode %d: read %d's codes or scales\n", which, n, mode, q), 1;
                }
                ++qchecks;
            }
    std::printf("the reads' int8 rows: the codes and scales of prod8g_quantize, %d cases (1..64 rows, either read and both, "
                "reads and write_read, bf16 rows kept or not)\n", qchecks);

    // ---- speed: graphs of 28 layers per form, replays alternating
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    auto capture = [&](auto&& body, cudaGraphExec_t& ge) -> cudaError_t {
        cudaError_t e = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
        if (e != cudaSuccess) return e;
        for (int l = 0; l < kMoeLayers; ++l) body();
        cudaGraph_t gr = nullptr;
        e = cudaStreamEndCapture(s, &gr);
        if (e != cudaSuccess) return e;
        e = cudaGraphInstantiate(&ge, gr, 0);
        cudaGraphDestroy(gr);
        return e;
    };
    auto timed = [&](cudaGraphExec_t ge, double& us) -> cudaError_t {
        cudaError_t e = cudaEventRecord(e0, s);
        if (e == cudaSuccess) e = cudaGraphLaunch(ge, s);
        if (e == cudaSuccess) e = cudaEventRecord(e1, s);
        if (e == cudaSuccess) e = cudaEventSynchronize(e1);
        float ms = 0;
        if (e == cudaSuccess) e = cudaEventElapsedTime(&ms, e0, e1);
        us = 1000.0 * ms / kMoeLayers;
        return e;
    };
    std::printf("\nspeed (us per layer: a graph of %d layers, median of %d alternating replays)\n", kMoeLayers, reps);
    std::printf("%5s | %9s %9s %9s %9s | %9s %9s %9s   (all three: route + grouping + latent rounding)\n", "rows", "route", "group", "all three",
                "fused", "parts", "combine", "fused");
    for (int n : {1, 2, 8}) {
        const int P = n * kExpertsPerToken;
        cudaGraphExec_t gr = nullptr, gg = nullptr, gb = nullptr, gf = nullptr, gp = nullptr, gc = nullptr, gcf = nullptr;
        CK(capture([&] { k::route(z, n, bias, ids0, wts0, s); }, gr));
        CK(capture([&] { k::moe_group_build(ids0, P, g0, s); }, gg));
        CK(capture([&] { k::route(z, n, bias, ids0, wts0, s), k::moe_group_build(ids0, P, g0, s), k::gather_f16(flat, kLatent, kLatent, nullptr, n, lat0, s); }, gb));
        CK(capture([&] { k::route_group(z, n, bias, ids1, wts1, g1, ticket, s, flat, lat1); }, gf));
        CK(capture([&] { k::experts_w2_parts_sum(parts, y, P, s); }, gp));
        CK(capture([&] { k::moe_combine(y, seq, wts0, n, lnorm, out0, s); }, gc));
        CK(capture([&] { k::moe_combine_parts(parts, wts0, n, lnorm, out1, s); }, gcf));
        cudaGraphExec_t all[7] = {gr, gg, gb, gf, gp, gc, gcf};
        std::vector<double> t[7];
        for (int rep = 0; rep < reps + 2; ++rep)
            for (int f = 0; f < 7; ++f) {
                double us = 0;
                CK(timed(all[f], us));
                if (rep >= 2) t[f].push_back(us);
            }
        std::printf("%5d | %9.2f %9.2f %9.2f %9.2f | %9.2f %9.2f %9.2f\n", n, median(t[0]), median(t[1]), median(t[2]), median(t[3]),
                    median(t[4]), median(t[5]), median(t[6]));
        for (cudaGraphExec_t g : all) cudaGraphExecDestroy(g);
    }
    std::printf("\nspeed of the stream write + 2 reads (u1 + u2, the MoE block's), us per launch (graphs of %d)\n", kMoeLayers);
    std::printf("%5s | %9s %9s | %9s %9s\n", "rows", "1 CTA", "cluster", "read 1 CTA", "cluster");
    for (int n : {1, 2, 8}) {
        const k::ReadTo qa[2] = {{k::Read3{0.3f, 0.5f, 0.2f, nw0}, o00}, {k::Read3{-0.1f, 0.8f, 0.4f, nw1}, o01}};
        cudaGraphExec_t ga = nullptr, gb = nullptr, gc = nullptr, gd = nullptr;
        k::rw_cluster_rows(0);
        CK(capture([&] { k::write_read(R1, n, u1, kDim, u2, kDim, w3, qa, 2, s); }, ga));
        CK(capture([&] { k::reads(R1, n, qa, 1, s); }, gc));
        k::rw_cluster_rows(-1);
        CK(capture([&] { k::write_read(R1, n, u1, kDim, u2, kDim, w3, qa, 2, s); }, gb));
        CK(capture([&] { k::reads(R1, n, qa, 1, s); }, gd));
        cudaGraphExec_t all[4] = {ga, gb, gc, gd};
        std::vector<double> t[4];
        for (int rep = 0; rep < reps + 2; ++rep)
            for (int f = 0; f < 4; ++f) {
                double us = 0;
                CK(timed(all[f], us));
                if (rep >= 2) t[f].push_back(us);
            }
        std::printf("%5d | %9.2f %9.2f | %9.2f %9.2f\n", n, median(t[0]), median(t[1]), median(t[2]), median(t[3]));
        for (cudaGraphExec_t g : all) cudaGraphExecDestroy(g);
    }
    int tk = -1;
    CK(cudaMemcpy(&tk, ticket, 4, cudaMemcpyDeviceToHost));
    if (tk != 0) return std::printf("FAIL ticket %d after the graphs\n", tk), 1;
    std::printf("PASS\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) { return run(argc, argv); }
