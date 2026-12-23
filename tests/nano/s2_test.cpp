// s2_test.cpp - nano_s2_test: option expert_s2 (lever 61, the routed experts' scales as 2-bit steps over a base per
// row) on synthetic experts with the checkpoint's kinds of scales (no model): the load's conversion against today's
// (the same codes, scale2 and block scales), the decode kernels that read the 2-bit form against today's form (grouped
// w1, sparse w2 forms 0 and 1: the same bits), and their speed per row count as graphs of 28 layers (A B alternating
// replays, medians); then the prompt chunk's expert tiles of moe_sparse (w1 f16 and A4 in every form, w2 units16 and
// units A4) on one chunk of --prompt rows, routed uniformly: the same bits, time per call (A B alternating, medians).
// Run: pwsh -File tools\gpu.ps1 -TimeoutSec 120 build\<name>\bin\nano_s2_test.exe [--rows 1,2,4,8] [--reps 15]
//      [--pool 128] [--zero 88] [--sets 2] [--prompt 4096 (0: none)] [--route file] [--w1ab F,F]
// --route file: the prompt chunk's routing from a real read (nano_long --dump-route: int32 magic 'NRT1', layers, rows,
// then ids [layers][rows][10]); --prompt is then the file's rows, and the timed calls take the layers in turn.
// --w1ab F,F: after the kinds, those moe_prompt.h w1 forms on the 2-bit form alternating in one loop (hq the same
// bytes as the first form's, time per call), e.g. 2,1 for kW1Defer against kW1Wide.
// Scales per matrix (the counts of the checkpoint, src/nano/LEVERS.md row 61): w1 rows within 3 steps, 1.35 % of rows
// far below the matrix's largest (re-rounded at load); w2 rows mostly within 2 steps, 0.1 % with one block up to 17
// steps lower (escape entries), 1 block in 20,000 far below (re-rounded).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "src/kern/prod/prod.h"
#include "src/load/fragment.h"
#include "src/nano/dims.h"
#include "src/nano/expert.h"
#include "src/nano/moe_decode.h"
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
    int below(int n) { return static_cast<int>(next() % static_cast<uint64_t>(n)); }
};

std::vector<int> parse_list(const std::string& s) {
    std::vector<int> v;
    for (size_t p = 0; p < s.size();) {
        v.push_back(std::atoi(s.c_str() + p));
        const size_t q = s.find(',', p);
        if (q == std::string::npos) break;
        p = q + 1;
    }
    return v;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0 : v[v.size() / 2];
}

#define CK(x)                                                                                    \
    do {                                                                                         \
        const cudaError_t e_ = (x);                                                              \
        if (e_ != cudaSuccess) return std::printf("FAIL %s: %s\n", #x, cudaGetErrorString(e_)), 1; \
    } while (0)

// E8M0 scales of one expert matrix as shipped ([R][K/32]), with the kinds of rows the checkpoint has.
void make_scales(Rng& rng, bool w2, std::vector<uint8_t>& mx) {
    const int R = w2 ? kLatent : kExpertHidden, C = (w2 ? kExpertHidden : kLatent) / 32;
    const int top = 121 + rng.below(3);
    for (int r = 0; r < R; ++r) {
        uint8_t* row = mx.data() + static_cast<size_t>(r) * C;
        if (!w2 && rng.uni() < 0.0135) {   // a row far below the largest: every block re-rounded at load
            const int b = top - 26 - rng.below(4);
            for (int c = 0; c < C; ++c) row[c] = static_cast<uint8_t>(b - rng.below(2));
            continue;
        }
        const int base = top - 1 - rng.below(w2 ? 3 : 6);
        const int span = rng.uni() < 0.0002 ? 3 : rng.uni() < 0.1 ? 2 : 1;
        for (int c = 0; c < C; ++c) row[c] = static_cast<uint8_t>(base + rng.below(span + 1));
        if (w2 && rng.uni() < 0.001) row[rng.below(C)] = static_cast<uint8_t>(base - 4 - rng.below(14));   // escape
        if (w2)
            for (int c = 0; c < C; ++c)
                if (rng.uni() < 0.00005) row[c] = static_cast<uint8_t>(top - 40);   // re-rounded
    }
    for (int c = 0; c < C; ++c) mx[static_cast<size_t>(c)] = static_cast<uint8_t>(top - rng.below(2));   // row 0 holds the largest
    mx[0] = static_cast<uint8_t>(top);
}

// rel of an E4M3 power of two (today's scale bytes)
int e4m3_rel(int v) { return v >= 8 ? (v >> 3) - 7 : v == 4 ? -7 : v == 2 ? -8 : -9; }

int run(int argc, char** argv) {
    std::vector<int> rows = {1, 2, 4, 8};
    int reps = 15, zero_pct = 88, pool = 128, sets = 2, prompt = 4096;
    std::string route;
    std::vector<int> w1ab;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i], v = argv[i + 1];
        if (a == "--rows") rows = parse_list(v);
        else if (a == "--reps") reps = std::atoi(v.c_str());
        else if (a == "--zero") zero_pct = std::atoi(v.c_str());
        else if (a == "--pool") pool = std::atoi(v.c_str());
        else if (a == "--sets") sets = std::max(1, std::atoi(v.c_str()));
        else if (a == "--prompt") prompt = std::max(0, std::atoi(v.c_str()));
        else if (a == "--route") route = v;
        else if (a == "--w1ab") w1ab = parse_list(v);
        else return std::printf("FAIL unknown argument %s\n", a.c_str()), 1;
    }
    pool = std::clamp(pool, kExpertsPerToken, kExperts);
    constexpr int L = kMoeLayers;
    const int NE = sets * kExperts;
    bool ok = true;

    // ---- the experts in both forms: today's (experts_to_nvfp4) and the 2-bit form (experts_to_s2), same E8M0 bytes
    uint8_t *codesA = nullptr, *codesB = nullptr, *scalesA = nullptr, *s2 = nullptr, *esc = nullptr, *mx = nullptr;
    float *scale2A = nullptr, *scale2B = nullptr;
    unsigned long long* cnt = nullptr;
    CK(cudaMalloc(&codesA, NE * kExpertCodes));
    CK(cudaMalloc(&codesB, NE * kExpertCodes));
    CK(cudaMalloc(&scalesA, NE * kExpertScales));
    CK(cudaMalloc(&s2, NE * kExpertS2));
    CK(cudaMalloc(&esc, kS2EscMax * kS2EscBytes));
    CK(cudaMalloc(&mx, NE * 2 * kExpertMatMx));
    CK(cudaMalloc(&scale2A, NE * 2 * sizeof(float)));
    CK(cudaMalloc(&scale2B, NE * 2 * sizeof(float)));
    CK(cudaMallocManaged(&cnt, 2 * 16 * sizeof(unsigned long long)));
    std::memset(cnt, 0, 2 * 16 * sizeof(unsigned long long));
    Rng rng{0x9E3779B97F4A7C15ull};
    std::vector<uint8_t> hmx[2] = {std::vector<uint8_t>(kExpertMatMx), std::vector<uint8_t>(kExpertMatMx)};
    {
        std::vector<uint8_t> frag(kExpertCodes);   // random codes, taken as fragment order (both forms get the same bytes)
        for (int e = 0; e < NE; ++e) {
            for (size_t i = 0; i < frag.size(); i += 8) {
                const uint64_t r = rng.next();
                std::memcpy(&frag[i], &r, 8);
            }
            for (int w = 0; w < 2; ++w) {
                make_scales(rng, w == 1, hmx[w]);
                CK(cudaMemcpy(scalesA + e * kExpertScales + w * kExpertMatScales, hmx[w].data(), kExpertMatMx, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(mx + (2 * static_cast<size_t>(e) + w) * kExpertMatMx, hmx[w].data(), kExpertMatMx, cudaMemcpyHostToDevice));
            }
            CK(cudaMemcpy(codesA + e * kExpertCodes, frag.data(), kExpertCodes, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(codesB + e * kExpertCodes, frag.data(), kExpertCodes, cudaMemcpyHostToDevice));
        }
    }
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    uint8_t* scratch = nullptr;
    constexpr int kBatch = 64;
    CK(cudaMalloc(&scratch, kBatch * (kExpertMatCodes + kExpertMatScales)));
    CK(experts_to_nvfp4(codesA, scalesA, scale2A, 2 * NE, cnt, s));
    CK(k::experts_w2_to_units(codesA, scalesA, NE, scratch, kBatch, s));
    CK(experts_to_s2(codesB, mx, s2, scale2B, esc, reinterpret_cast<unsigned*>(cnt + 24), NE, cnt + 16, s));
    CK(k::experts_w2_to_units(codesB, nullptr, NE, scratch, kBatch, s));
    CK(cudaStreamSynchronize(s));
    CK(cudaFree(scratch));
    CK(cudaFree(mx));
    const unsigned nesc = *reinterpret_cast<const unsigned*>(cnt + 24);
    std::printf("nano_s2_test: %d x 512 synthetic experts; today's form %llu blocks re-rounded (%llu codes changed); 2-bit form %llu "
                "(%llu), w1 rows over 3 steps %llu, escape entries %u (over the table %llu); scales %.1f MB -> %.1f MB\n",
                sets, cnt[0], cnt[1], cnt[16], cnt[17], cnt[18], nesc, cnt[19], NE * kExpertScales / 1e6, NE * kExpertS2 / 1e6);
    {
        const bool c_ok = cnt[0] == cnt[16] && cnt[1] == cnt[17] && cnt[18] == 0 && cnt[19] == 0;
        std::printf("%s load counters (re-rounded blocks and codes alike, no wide w1 row, escapes fit)\n", c_ok ? "ok  " : "FAIL");
        ok = ok && c_ok;
    }
    // codes and scale2: the same bytes
    {
        std::vector<uint8_t> a(kExpertCodes), b(kExpertCodes);
        size_t bad = 0;
        for (int e = 0; e < NE; ++e) {
            CK(cudaMemcpy(a.data(), codesA + e * kExpertCodes, kExpertCodes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), codesB + e * kExpertCodes, kExpertCodes, cudaMemcpyDeviceToHost));
            bad += std::memcmp(a.data(), b.data(), kExpertCodes) != 0;
        }
        std::vector<float> sa(NE * 2), sb(NE * 2);
        CK(cudaMemcpy(sa.data(), scale2A, sa.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sb.data(), scale2B, sb.size() * 4, cudaMemcpyDeviceToHost));
        const bool s_ok = std::memcmp(sa.data(), sb.data(), sa.size() * 4) == 0;
        std::printf("%s codes after the load: %zu of %d experts differ; scale2 %s\n", bad == 0 ? "ok  " : "FAIL", bad, NE, s_ok ? "the same" : "DIFFER");
        ok = ok && bad == 0 && s_ok;
    }
    // every block scale: the 2-bit form's against today's E4M3 bytes (w1 fragment order, w2 unit-major)
    {
        std::vector<uint8_t> sa(kExpertScales), sb(kExpertS2), he(kS2EscMax * kS2EscBytes);
        CK(cudaMemcpy(he.data(), esc, he.size(), cudaMemcpyDeviceToHost));
        size_t bad1 = 0, bad2 = 0, n1 = 0, n2 = 0;
        const int check = std::min(NE, 128);
        for (int e = 0; e < check; ++e) {
            CK(cudaMemcpy(sa.data(), scalesA + e * kExpertScales, kExpertScales, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(sb.data(), s2 + e * kExpertS2, kExpertS2, cudaMemcpyDeviceToHost));
            for (int r = 0; r < kExpertHidden; ++r)
                for (int b = 0; b < kLatent / 32; ++b, ++n1) {
                    const int ra = e4m3_rel(sa[load::frag_scale_byte(static_cast<uint32_t>(r), static_cast<uint32_t>(2 * b), kLatent)]);
                    const int ra2 = e4m3_rel(sa[load::frag_scale_byte(static_cast<uint32_t>(r), static_cast<uint32_t>(2 * b + 1), kLatent)]);
                    bad1 += ra != ra2 || ra != s2_w1_rel(sb.data(), r, b);
                }
            for (int r = 0; r < kLatent; ++r)
                for (int b = 0; b < kExpertHidden / 32; ++b, ++n2)
                    bad2 += e4m3_rel(sa[kExpertMatScales + static_cast<size_t>(b) * kLatent + r]) != s2_w2_rel(sb.data() + kS2W1, he.data(), r, b);
        }
        std::printf("%s block scales of %d experts: w1 %zu of %zu differ, w2 %zu of %zu differ\n", bad1 + bad2 == 0 ? "ok  " : "FAIL", check, bad1,
                    n1, bad2, n2);
        ok = ok && bad1 + bad2 == 0;
    }
    CK(cudaFree(codesB));   // the codes are the same bytes: both forms read codesA from here on

    const int w1c = kern::prod_chains(kern::WFmt::nvfp4, kExpertHidden, kLatent, kExpertsPerToken);
    const int w2c = kern::prod_chains(kern::WFmt::nvfp4, kLatent, kExpertHidden, kExpertsPerToken);
    auto set_of = [&](int l, bool b) {
        const size_t o = static_cast<size_t>(l % sets) * kExperts;
        return b ? k::ExpertSet{codesA + o * kExpertCodes, s2 + o * kExpertS2, scale2B + 2 * o, w1c, w2c, true, esc}
                 : k::ExpertSet{codesA + o * kExpertCodes, scalesA + o * kExpertScales, scale2A + 2 * o, w1c, w2c, false, nullptr};
    };
    k::experts_w2_place_warm();

    const int R = *std::max_element(rows.begin(), rows.end());
    const int PM = R * kExpertsPerToken;
    const size_t gbytes = (k::moe_group_bytes(PM) + 255) & ~size_t(255);
    uint8_t* gmem = nullptr;
    int32_t* dids = nullptr;
    uint16_t *dx = nullptr, *dh = nullptr, *h1[2] = {nullptr, nullptr};
    float *parts[2] = {nullptr, nullptr}, *yy[2] = {nullptr, nullptr};
    CK(cudaMalloc(&gmem, gbytes * L));
    CK(cudaMalloc(&dids, sizeof(int32_t) * PM * L));
    CK(cudaMalloc(&dx, sizeof(uint16_t) * static_cast<size_t>(R) * kLatent));
    CK(cudaMalloc(&dh, sizeof(uint16_t) * static_cast<size_t>(PM) * kExpertHidden * L));
    for (int f = 0; f < 2; ++f) {
        CK(cudaMalloc(&h1[f], sizeof(uint16_t) * static_cast<size_t>(PM) * kExpertHidden * L));
        CK(cudaMalloc(&parts[f], sizeof(float) * static_cast<size_t>(PM) * 8 * kLatent * L));
        CK(cudaMalloc(&yy[f], sizeof(float) * static_cast<size_t>(PM) * kLatent * L));
    }
    std::vector<k::MoeGroup> groups;
    for (int l = 0; l < L; ++l) groups.push_back(k::moe_group(gmem + gbytes * l, PM));
    {   // latent rows: f16 values of a normal-ish spread
        std::vector<uint16_t> x(static_cast<size_t>(R) * kLatent);
        for (auto& v : x) v = static_cast<uint16_t>(0x2000 + rng.below(0x2400) + (rng.below(2) << 15));
        CK(cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
    }
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    std::printf("%5s %8s | %-34s | %-34s | %-34s\n", "rows", "distinct", "w1 grouped: today / 2-bit us/layer", "w2 sparse form 0", "w2 sparse form 1");

    for (const int nr : rows) {
        const int P = nr * kExpertsPerToken;
        std::vector<int32_t> ids(static_cast<size_t>(P) * L);
        std::vector<uint16_t> h(static_cast<size_t>(P) * kExpertHidden * L);
        for (int l = 0; l < L; ++l) {
            std::vector<int> pl(kExperts);
            for (int e = 0; e < kExperts; ++e) pl[static_cast<size_t>(e)] = e;
            for (int e = 0; e < pool; ++e) std::swap(pl[static_cast<size_t>(e)], pl[static_cast<size_t>(e + rng.below(kExperts - e))]);
            for (int r = 0; r < nr; ++r) {
                int pick[kExpertsPerToken];
                for (int k2 = 0; k2 < kExpertsPerToken;) {
                    const int e = pl[static_cast<size_t>(rng.below(pool))];
                    if (std::find(pick, pick + k2, e) == pick + k2) pick[k2++] = e;
                }
                for (int k2 = 0; k2 < kExpertsPerToken; ++k2) ids[static_cast<size_t>(l * P + r * kExpertsPerToken + k2)] = pick[k2];
            }
            for (size_t i = 0; i < static_cast<size_t>(P) * kExpertHidden; ++i) {
                uint16_t v = 0;
                if (rng.uni() * 100 >= zero_pct) {
                    const uint64_t r = rng.next();
                    v = static_cast<uint16_t>((r & 15) ? 0x1000 + (r >> 4) % 0x4800 : 1 + (r >> 4) % 0x3ff);
                }
                h[static_cast<size_t>(l) * P * kExpertHidden + i] = v;
            }
        }
        long long distinct = 0;
        for (int l = 0; l < L; ++l) {
            std::vector<int32_t> v(ids.begin() + l * P, ids.begin() + (l + 1) * P);
            std::sort(v.begin(), v.end());
            distinct += std::unique(v.begin(), v.end()) - v.begin();
        }
        CK(cudaMemcpy(dids, ids.data(), static_cast<size_t>(P) * L * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dh, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
        for (int l = 0; l < L; ++l) CK(k::moe_group_build(dids + l * P, P, groups[static_cast<size_t>(l)], s));
        CK(cudaStreamSynchronize(s));

        // graphs: [kind][form]: kind 0 w1, 1 w2 sparse form 0, 2 w2 sparse form 1; form 0 today, 1 the 2-bit form
        auto enqueue = [&](int kind, int f) -> cudaError_t {
            for (int l = 0; l < L; ++l) {
                const k::ExpertSet es = set_of(l, f == 1);
                const k::MoeGroup& g = groups[static_cast<size_t>(l)];
                cudaError_t r;
                if (kind == 0) {
                    r = k::experts_w1_dec(es, g, P, dx, h1[f] + static_cast<size_t>(l) * P * kExpertHidden, s);
                } else {
                    k::experts_w2_set_form(kind - 1);
                    r = k::experts_w2_sparse_parts(es, g, P, dh + static_cast<size_t>(l) * P * kExpertHidden,
                                                   parts[f] + static_cast<size_t>(l) * P * 8 * kLatent, s);
                }
                if (r != cudaSuccess) return r;
            }
            return cudaSuccess;
        };
        cudaGraphExec_t ex[3][2];
        for (int kind = 0; kind < 3; ++kind)
            for (int f = 0; f < 2; ++f) {
                CK(enqueue(kind, f));   // once outside a capture (placement queries)
                CK(cudaStreamSynchronize(s));
                cudaGraph_t g;
                CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                const cudaError_t er = enqueue(kind, f);
                CK(cudaStreamEndCapture(s, &g));
                CK(er);
                CK(cudaGraphInstantiate(&ex[kind][f], g, 0));
                CK(cudaGraphDestroy(g));
            }
        k::experts_w2_set_form(-1);
        // bits: each kind's outputs of the 2-bit form against today's
        char bits[3][48];
        for (int kind = 0; kind < 3; ++kind) {
            for (int f = 0; f < 2; ++f) CK(cudaGraphLaunch(ex[kind][f], s));
            CK(cudaStreamSynchronize(s));
            size_t n, bad = 0;
            if (kind == 0) {
                n = static_cast<size_t>(P) * kExpertHidden * L;
                std::vector<uint16_t> a(n), b(n);
                CK(cudaMemcpy(a.data(), h1[0], n * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(b.data(), h1[1], n * 2, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < n; ++i) bad += a[i] != b[i];
            } else {
                n = static_cast<size_t>(P) * 8 * kLatent * L;
                std::vector<uint32_t> a(n), b(n);
                CK(cudaMemcpy(a.data(), parts[0], n * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(b.data(), parts[1], n * 4, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < n; ++i) bad += a[i] != b[i];
            }
            std::snprintf(bits[kind], sizeof bits[kind], "%s", bad ? "DIFFER" : "same bits");
            if (bad) std::printf("  kind %d (%s): %zu of %zu values differ\n", kind, kind == 0 ? "w1" : "w2 sparse", bad, n);
            ok = ok && bad == 0;
        }
        // timing: A B alternating replays per kind
        double med[3][2];
        for (int kind = 0; kind < 3; ++kind) {
            std::vector<double> t[2];
            for (int rep = 0; rep < reps; ++rep)
                for (int q = 0; q < 2; ++q) {
                    const int f = (rep & 1) ? 1 - q : q;
                    CK(cudaEventRecord(e0, s));
                    CK(cudaGraphLaunch(ex[kind][f], s));
                    CK(cudaEventRecord(e1, s));
                    CK(cudaEventSynchronize(e1));
                    float ms = 0;
                    CK(cudaEventElapsedTime(&ms, e0, e1));
                    t[f].push_back(ms * 1000.0 / L);
                }
            med[kind][0] = median(t[0]), med[kind][1] = median(t[1]);
            for (int f = 0; f < 2; ++f) CK(cudaGraphExecDestroy(ex[kind][f]));
        }
        std::printf("%5d %8.1f |", nr, static_cast<double>(distinct) / L);
        for (int kind = 0; kind < 3; ++kind)
            std::printf(" %6.2f / %6.2f (%+5.1f %%) %-9s |", med[kind][0], med[kind][1], 100.0 * (med[kind][1] / med[kind][0] - 1), bits[kind]);
        std::printf("\n");
    }

    // ---- a prompt chunk's expert tiles (moe_sparse): today's form against the 2-bit form, set 0
    std::vector<int32_t> rids;   // --route: [layers][rows][10]
    int rlayers = 0;
    if (!route.empty()) {
        FILE* f = std::fopen(route.c_str(), "rb");
        int32_t hdr[3] = {};
        if (!f || std::fread(hdr, 4, 3, f) != 3 || hdr[0] != 0x3154524E || hdr[1] < 1 || hdr[2] < 1)
            return std::printf("FAIL --route %s: not a routing dump\n", route.c_str()), 1;
        rlayers = hdr[1], prompt = hdr[2];
        rids.resize(static_cast<size_t>(rlayers) * prompt * kExpertsPerToken);
        const size_t got = std::fread(rids.data(), 4, rids.size(), f);
        std::fclose(f);
        if (got != rids.size()) return std::printf("FAIL --route %s: short file\n", route.c_str()), 1;
    }
    if (prompt > 0) {
        const int N = prompt, P = N * kExpertsPerToken, tiles = std::min(P, kExperts + P / k::kGroupCols);
        uint8_t *gm = nullptr, *xq = nullptr, *hq[2] = {nullptr, nullptr}, *hqin = nullptr;
        int32_t* pids = nullptr;
        float *x32 = nullptr, *xu = nullptr;
        uint16_t *x16 = nullptr, *hin = nullptr, *hx[2] = {nullptr, nullptr}, *yx[2] = {nullptr, nullptr};
        CK(cudaMalloc(&gm, k::moe_group_bytes(P)));
        CK(cudaMalloc(&pids, sizeof(int32_t) * P));
        CK(cudaMalloc(&x32, sizeof(float) * static_cast<size_t>(N) * kLatent));
        CK(cudaMalloc(&x16, sizeof(uint16_t) * static_cast<size_t>(N) * kLatent));
        CK(cudaMalloc(&xq, static_cast<size_t>(N) * k::kA4X));
        CK(cudaMalloc(&xu, sizeof(float) * N));
        CK(cudaMalloc(&hin, sizeof(uint16_t) * static_cast<size_t>(P) * kExpertHidden));
        CK(cudaMalloc(&hqin, static_cast<size_t>(P) * k::kA4H));
        for (int f = 0; f < 2; ++f) {
            CK(cudaMalloc(&hx[f], sizeof(uint16_t) * static_cast<size_t>(P) * kExpertHidden));
            CK(cudaMalloc(&hq[f], static_cast<size_t>(P) * k::kA4H));
            CK(cudaMalloc(&yx[f], sizeof(uint16_t) * static_cast<size_t>(P) * kLatent));
        }
        const k::MoeGroup G2 = k::moe_group(gm, P);
        // --route: one grouping per layer of the dump (the timed calls take them in turn), G2 = layer 0's
        std::vector<k::MoeGroup> GL;
        if (rlayers > 0) {
            uint8_t* gl = nullptr;
            int32_t* lids = nullptr;
            const size_t gb = (k::moe_group_bytes(P) + 255) & ~size_t(255);
            CK(cudaMalloc(&gl, gb * rlayers));
            CK(cudaMalloc(&lids, sizeof(int32_t) * rids.size()));
            CK(cudaMemcpy(lids, rids.data(), rids.size() * 4, cudaMemcpyHostToDevice));
            for (int l = 0; l < rlayers; ++l) {
                GL.push_back(k::moe_group(gl + gb * l, P));
                CK(k::moe_group_build(lids + static_cast<size_t>(l) * P, P, GL.back(), s));
            }
            // tile fill of the wide (64-pair) and narrow (32-pair) column tiles, over the layers
            double pairs = 0, w64 = 0, w32 = 0, n8 = 0, emax = 0, used = 0;
            for (int l = 0; l < rlayers; ++l) {
                std::vector<int> c(kExperts, 0);
                for (int i = 0; i < P; ++i) ++c[static_cast<size_t>(rids[static_cast<size_t>(l) * P + i])];
                for (const int v : c) {
                    pairs += v, w64 += (v + 63) / 64 * 64, w32 += (v + 31) / 32 * 32, n8 += (v + 7) / 8 * 8;
                    emax = std::max(emax, static_cast<double>(v)), used += v > 0;
                }
            }
            std::printf("routing %s: %d layers of %d rows; %.0f experts used per layer, most pairs of one expert %.0f; tile fill: "
                        "64-pair tiles %.1f %%, 32-pair %.1f %%, n8 tiles %.1f %%\n",
                        route.c_str(), rlayers, N, used / rlayers, emax, 100 * pairs / w64, 100 * pairs / w32, 100 * pairs / n8);
        }
        auto grp = [&](int rep) -> const k::MoeGroup& { return GL.empty() ? G2 : GL[static_cast<size_t>(rep % rlayers)]; };
        {
            std::vector<int32_t> ids(static_cast<size_t>(P));
            for (int r = 0; r < N; ++r)
                for (int k2 = 0; k2 < kExpertsPerToken;) {
                    const int e = rng.below(kExperts);
                    int32_t* row = ids.data() + static_cast<size_t>(r) * kExpertsPerToken;
                    if (std::find(row, row + k2, e) == row + k2) row[k2++] = e;
                }
            if (rlayers > 0) std::copy(rids.begin(), rids.begin() + P, ids.begin());
            CK(cudaMemcpy(pids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
            std::vector<float> xf(static_cast<size_t>(N) * kLatent);
            std::vector<uint16_t> xh(xf.size());
            for (size_t i = 0; i < xf.size(); ++i) {
                xf[i] = static_cast<float>(rng.uni() * 4 - 2);
                xh[i] = static_cast<uint16_t>(0x2000 + rng.below(0x2400) + (rng.below(2) << 15));
            }
            CK(cudaMemcpy(x32, xf.data(), xf.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(x16, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice));
            std::vector<uint16_t> hh(static_cast<size_t>(P) * kExpertHidden);   // h >= 0 (after the squared ReLU), half zero
            for (auto& v : hh) v = rng.below(2) ? 0 : static_cast<uint16_t>(0x1000 + rng.below(0x4400));
            CK(cudaMemcpy(hin, hh.data(), hh.size() * 2, cudaMemcpyHostToDevice));
        }
        CK(k::moe_group_build(pids, P, G2, s));
        CK(k::experts_a4_x(x32, N, xq, xu, s));
        CK(k::experts_w1_grouped_a4q(set_of(0, false), G2, xq, xu, hqin, s, k::kW1Defer));   // w2 A4's input
        CK(cudaStreamSynchronize(s));
        const char* names[7] = {"w1 f16", "w1 A4 (f16 h)", "w1 A4q defer", "w1 A4q wide", "w1 A4q narrow", "w2 units16", "w2 units A4"};
        auto call = [&](int kind, int f, const k::MoeGroup& gg) -> cudaError_t {
            const k::ExpertSet es = set_of(0, f == 1);
            switch (kind) {
            case 0: return k::experts_w1_grouped(es, gg, x16, hx[f], s);
            case 1: return k::experts_w1_grouped_a4(es, gg, xq, xu, hx[f], s);
            case 2: return k::experts_w1_grouped_a4q(es, gg, xq, xu, hq[f], s, k::kW1Defer);
            case 3: return k::experts_w1_grouped_a4q(es, gg, xq, xu, hq[f], s, k::kW1Wide);
            case 4: return k::experts_w1_grouped_a4q(es, gg, xq, xu, hq[f], s, k::kW1Narrow);
            case 5: return k::experts_w2_units16(es, gg, tiles, hin, yx[f], s);
            default: return k::experts_w2_units_a4(es, gg, tiles, hqin, yx[f], s);
            }
        };
        std::printf("prompt chunk of %d rows (%d pairs, %s), us per call: today / 2-bit\n", N, P,
                    rlayers > 0 ? "the dump's routing, layers in turn" : "uniform routing");
        for (int kind = 0; kind < 7; ++kind) {
            const bool w1h = kind <= 1, w1q = kind >= 2 && kind <= 4;
            const size_t bytes = w1h ? static_cast<size_t>(P) * kExpertHidden * 2 : w1q ? static_cast<size_t>(P) * k::kA4H : static_cast<size_t>(P) * kLatent * 2;
            for (int f = 0; f < 2; ++f) {
                CK(cudaMemsetAsync(w1h ? static_cast<void*>(hx[f]) : w1q ? static_cast<void*>(hq[f]) : static_cast<void*>(yx[f]), 0, bytes, s));
                CK(call(kind, f, G2));
            }
            CK(cudaStreamSynchronize(s));
            std::vector<uint8_t> a(bytes), b(bytes);
            for (int f = 0; f < 2; ++f) {
                const void* src = w1h ? static_cast<const void*>(hx[f]) : w1q ? static_cast<const void*>(hq[f]) : static_cast<const void*>(yx[f]);
                CK(cudaMemcpy(f ? b.data() : a.data(), src, bytes, cudaMemcpyDeviceToHost));
            }
            size_t bad = 0;
            for (size_t i = 0; i < bytes; ++i) bad += a[i] != b[i];
            std::vector<double> t[2];
            for (int rep = 0; rep < reps; ++rep)
                for (int q = 0; q < 2; ++q) {
                    const int f = (rep & 1) ? 1 - q : q;
                    CK(cudaEventRecord(e0, s));
                    CK(call(kind, f, grp(rep)));
                    CK(cudaEventRecord(e1, s));
                    CK(cudaEventSynchronize(e1));
                    float ms = 0;
                    CK(cudaEventElapsedTime(&ms, e0, e1));
                    t[f].push_back(ms * 1000.0);
                }
            const double m0 = median(t[0]), m1 = median(t[1]);
            std::printf("  %-15s %9.1f / %9.1f (%+5.1f %%) %s\n", names[kind], m0, m1, 100.0 * (m1 / m0 - 1),
                        bad ? "DIFFER" : "same bits");
            if (bad) std::printf("    %zu of %zu bytes differ\n", bad, bytes);
            ok = ok && bad == 0;
        }
        // --w1ab: w1 forms on the 2-bit form in one alternating loop, hq against the first form's bytes
        if (w1ab.size() >= 2) {
            const size_t bytes = static_cast<size_t>(P) * k::kA4H;
            const int NF = static_cast<int>(w1ab.size());
            std::vector<uint8_t*> hf(static_cast<size_t>(NF));
            for (auto& h : hf) CK(cudaMalloc(&h, bytes));
            const k::ExpertSet es = set_of(0, true);
            std::vector<uint8_t> a(bytes), b(bytes);
            size_t bad = 0;
            for (int l = 0; l < std::max(1, rlayers); ++l) {   // bits on every layer's grouping
                for (int fi = 0; fi < NF; ++fi) {
                    CK(cudaMemsetAsync(hf[static_cast<size_t>(fi)], 0xA5, bytes, s));
                    CK(k::experts_w1_grouped_a4q(es, grp(l), xq, xu, hf[static_cast<size_t>(fi)], s, w1ab[static_cast<size_t>(fi)]));
                }
                CK(cudaStreamSynchronize(s));
                CK(cudaMemcpy(a.data(), hf[0], bytes, cudaMemcpyDeviceToHost));
                for (int fi = 1; fi < NF; ++fi) {
                    CK(cudaMemcpy(b.data(), hf[static_cast<size_t>(fi)], bytes, cudaMemcpyDeviceToHost));
                    for (size_t i = 0; i < bytes; ++i) bad += a[i] != b[i];
                }
            }
            std::vector<std::vector<double>> t(static_cast<size_t>(NF));
            for (int rep = 0; rep < reps; ++rep)
                for (int q = 0; q < NF; ++q) {
                    const int fi = (rep & 1) ? NF - 1 - q : q;
                    CK(cudaEventRecord(e0, s));
                    CK(k::experts_w1_grouped_a4q(es, grp(rep), xq, xu, hf[static_cast<size_t>(fi)], s, w1ab[static_cast<size_t>(fi)]));
                    CK(cudaEventRecord(e1, s));
                    CK(cudaEventSynchronize(e1));
                    float ms = 0;
                    CK(cudaEventElapsedTime(&ms, e0, e1));
                    t[static_cast<size_t>(fi)].push_back(ms * 1000.0);
                }
            std::printf("w1 forms on the 2-bit form, alternating (us per call, median of %d):", reps);
            for (int fi = 0; fi < NF; ++fi) std::printf(" form %d %.1f", w1ab[static_cast<size_t>(fi)], median(t[static_cast<size_t>(fi)]));
            std::printf(" (%+.1f %% last against first); hq %s\n", 100.0 * (median(t[static_cast<size_t>(NF - 1)]) / median(t[0]) - 1),
                        bad ? "DIFFERS" : "the same bytes");
            if (bad) std::printf("    %zu bytes differ\n", bad);
            ok = ok && bad == 0;
            for (auto& h : hf) CK(cudaFree(h));
        }
    }
    std::printf("%s nano_s2_test\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) { return run(argc, argv); }
