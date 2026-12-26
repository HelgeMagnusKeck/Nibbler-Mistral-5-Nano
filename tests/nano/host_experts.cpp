// host_experts.cpp - nano_host_experts: lever 58. What do the routed-expert kernels cost when an expert's codes lie in
// pinned mapped host memory instead of the GPU share, and what does a decode step's grouping with the host experts first
// (moe_prompt.h `ord`) save?
// Synthetic experts in the App's form (moe_sparse + expert_s2: codes in fragment order with w2 unit-major, the 2-bit
// scales; no model), the codes once on the device and once in host memory; the scales, scale2 and the dead-unit mask
// stay on the device (59 KB of an expert's 3.2 MB). Decode: the step's expert kernels (grouped w1 with the mask, sparse
// w2 form 1) as graphs of 28 layers: all codes in the share (twice: the noise), all on the host, all in the share
// through the codes table (its own cost), and one chosen expert in --split on the host, spread over the grouping or
// first in it. Prompt: one chunk's w1 A4q (kW1Defer) and w2 units A4 on uniform routing, one expert in --psplit on the
// host, and w2 on a real chunk's routing (--route) with the ranking's coldest --cold GiB on the host. Every placement
// gives the same bits per pair, and so does the prompt chunk in pieces of 32 rows, whose w2 tiles hold at most 32 pairs
// instead of 128 (lever 102). Times are medians of rotating replays, differences the medians of the differences within a
// round.
// Run: pwsh -File tools\gpu.ps1 -TimeoutSec 120 build\<name>\bin\nano_host_experts.exe [--sets 2] [--rows 1,2,4,8,16,32]
//      [--reps 21] [--zero 88] [--pool 512] [--split 10] [--psplit 2] [--prompt 4096 (0: none)]
//      [--route FILE [--cold 8,16,24] [--route-reps 9]]
// --sets S: S x 512 experts (3.2 MB each: S = 2 pins 3 GiB of host memory); layer l reads set l mod S. --route: a
// routing dump of nano_long --dump-route.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "src/kern/prod/prod.h"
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

double median_diff(std::vector<double> a, const std::vector<double>& b) {
    for (size_t i = 0; i < a.size(); ++i) a[i] -= b[i];
    return median(a);
}

#define CK(x)                                                                                    \
    do {                                                                                         \
        const cudaError_t e_ = (x);                                                              \
        if (e_ != cudaSuccess) return std::printf("FAIL %s: %s\n", #x, cudaGetErrorString(e_)), 1; \
    } while (0)

// E8M0 scales of one expert matrix as shipped, rows within a few steps of a top value (the checkpoint's usual rows;
// the escape and re-rounding cases do not change where the codes are read from)
void make_scales(Rng& rng, bool w2, std::vector<uint8_t>& mx) {
    const int R = w2 ? kLatent : kExpertHidden, C = (w2 ? kExpertHidden : kLatent) / 32;
    const int top = 121 + rng.below(3);
    for (int r = 0; r < R; ++r) {
        const int base = top - 1 - rng.below(3);
        for (int c = 0; c < C; ++c) mx[static_cast<size_t>(r) * C + c] = static_cast<uint8_t>(base + rng.below(2));
    }
    mx[0] = static_cast<uint8_t>(top);
}

// Where a placement's codes lie: 0 the share, 1 host memory, 2 the share through the codes table, 3 the table with some
// experts on the host. first: the grouping takes the host experts first.
struct Place {
    const char* name;
    int tab;
    bool first = false;
};
const Place kPlaces[] = {{"share", 0}, {"share again", 0}, {"host", 1}, {"table", 2}, {"spread", 3}, {"host first", 3, true}};
const Place kPromptPlaces[] = {{"share", 0}, {"share again", 0}, {"host", 1}, {"spread", 3}};
const Place kRoutePlaces[] = {{"share", 0}, {"share again", 0}, {"cold", 3}};
constexpr uint16_t kRank[] = {
#include "src/nano/expert_rank.inc"
};
constexpr int kN = static_cast<int>(std::size(kPlaces)), kPN = static_cast<int>(std::size(kPromptPlaces)), kRN = static_cast<int>(std::size(kRoutePlaces));

// Of n experts in the grouping's order, which lie on the host: one in `split` (at least one), spread evenly.
std::vector<char> host_set(int n, int split) {
    const int k = std::clamp((n + split / 2) / split, 1, n);
    std::vector<char> on(static_cast<size_t>(n), 0);
    for (int j = 0; j < k; ++j) on[static_cast<size_t>((2 * j + 1) * n / (2 * k))] = 1;
    return on;
}

int run(int argc, char** argv) {
    std::vector<int> rows = {1, 2, 4, 8, 16, 32};
    int reps = 21, zero_pct = 88, pool = kExperts, sets = 2, prompt = 4096, split = 10, psplit = 2, rreps = 9;
    std::string route;
    std::vector<int> cold = {8, 16, 24};
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i], v = argv[i + 1];
        if (a == "--rows") rows = parse_list(v);
        else if (a == "--reps") reps = std::max(1, std::atoi(v.c_str()));
        else if (a == "--zero") zero_pct = std::atoi(v.c_str());
        else if (a == "--pool") pool = std::atoi(v.c_str());
        else if (a == "--sets") sets = std::max(1, std::atoi(v.c_str()));
        else if (a == "--prompt") prompt = std::max(0, std::atoi(v.c_str()));
        else if (a == "--split") split = std::max(1, std::atoi(v.c_str()));
        else if (a == "--route") route = v;
        else if (a == "--cold") cold = parse_list(v);
        else if (a == "--route-reps") rreps = std::max(1, std::atoi(v.c_str()));
        else if (a == "--psplit") psplit = std::max(1, std::atoi(v.c_str()));
        else return std::printf("FAIL unknown argument %s\n", a.c_str()), 1;
    }
    pool = std::clamp(pool, kExpertsPerToken, kExperts);
    constexpr int L = kMoeLayers;
    const int NE = sets * kExperts;
    const size_t code_bytes = static_cast<size_t>(NE) * kExpertCodes;
    bool ok = true;

    // ---- the experts: random codes, 2-bit scales from E8M0 bytes, w2 unit-major, the dead-unit mask
    uint8_t *codes = nullptr, *s2 = nullptr, *esc = nullptr, *mx = nullptr;
    float* scale2 = nullptr;
    uint32_t* alive = nullptr;
    unsigned long long* cnt = nullptr;
    CK(cudaMalloc(&codes, code_bytes));
    CK(cudaMalloc(&s2, NE * kExpertS2));
    CK(cudaMalloc(&esc, kS2EscMax * kS2EscBytes));
    CK(cudaMalloc(&mx, NE * 2 * kExpertMatMx));
    CK(cudaMalloc(&scale2, NE * 2 * sizeof(float)));
    CK(cudaMalloc(&alive, static_cast<size_t>(NE) * kExpertAliveWords * 4));
    CK(cudaMalloc(&cnt, 32 * sizeof(unsigned long long)));
    CK(cudaMemset(cnt, 0, 32 * sizeof(unsigned long long)));
    Rng rng{0x9E3779B97F4A7C15ull};
    {
        std::vector<uint8_t> frag(kExpertCodes), hmx(kExpertMatMx);
        for (int e = 0; e < NE; ++e) {
            for (size_t i = 0; i < frag.size(); i += 8) {
                const uint64_t r = rng.next();
                std::memcpy(&frag[i], &r, 8);
            }
            CK(cudaMemcpy(codes + e * kExpertCodes, frag.data(), kExpertCodes, cudaMemcpyHostToDevice));
            for (int w = 0; w < 2; ++w) {
                make_scales(rng, w == 1, hmx);
                CK(cudaMemcpy(mx + (2 * static_cast<size_t>(e) + w) * kExpertMatMx, hmx.data(), kExpertMatMx, cudaMemcpyHostToDevice));
            }
        }
    }
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    {
        uint8_t* scratch = nullptr;
        constexpr int kBatch = 64;
        CK(cudaMalloc(&scratch, kBatch * (kExpertMatCodes + kExpertMatScales)));
        CK(experts_to_s2(codes, mx, s2, scale2, esc, reinterpret_cast<unsigned*>(cnt + 8), NE, cnt, s));
        CK(k::experts_w2_to_units(codes, nullptr, NE, scratch, kBatch, s));
        CK(k::experts_alive_mask(codes, NE, alive, s));
        CK(cudaStreamSynchronize(s));
        CK(cudaFree(scratch));
        CK(cudaFree(mx));
    }
    // the same codes in pinned mapped host memory, read by the kernels through its device address
    uint8_t* hcodes = nullptr;
    void* hdev = nullptr;
    CK(cudaHostAlloc(reinterpret_cast<void**>(&hcodes), code_bytes, cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostGetDevicePointer(&hdev, hcodes, 0));
    CK(cudaMemcpy(hdev, codes, code_bytes, cudaMemcpyDeviceToDevice));
    std::printf("nano_host_experts: %d x 512 synthetic experts (moe_sparse + expert_s2), codes %.2f GiB in the share and in pinned "
                "mapped host memory; spread / host first: one chosen expert in %d (prompt: in %d) on the host\n",
                sets, code_bytes / 1073741824.0, split, psplit);
    // codes tables: [NE] all device; [L][512] the decode layers' (made per row count from its choices, for --route per
    // --cold); [512] the prompt's (every expert of set 0 is used)
    const size_t tab_n = static_cast<size_t>(NE) + static_cast<size_t>(L + 1) * kExperts;
    auto tab_of = [&](int l) { return static_cast<size_t>(NE) + static_cast<size_t>(l) * kExperts; };   // l = L: the prompt's
    const uint8_t** tabs = nullptr;
    CK(cudaMalloc(reinterpret_cast<void**>(&tabs), tab_n * sizeof(void*)));
    std::vector<const uint8_t*> tab(tab_n);
    auto code_at = [&](size_t e, bool host) { return (host ? static_cast<const uint8_t*>(hdev) : codes) + e * kExpertCodes; };
    for (int e = 0; e < NE; ++e) tab[static_cast<size_t>(e)] = code_at(static_cast<size_t>(e), false);
    {
        const std::vector<char> on = host_set(kExperts, psplit);
        for (size_t e = 0; e < kExperts; ++e) tab[tab_of(L) + e] = code_at(e, on[e]);
    }

    const int w1c = kern::prod_chains(kern::WFmt::nvfp4, kExpertHidden, kLatent, kExpertsPerToken);
    const int w2c = kern::prod_chains(kern::WFmt::nvfp4, kLatent, kExpertHidden, kExpertsPerToken);
    // the decode layers' grouping orders [L][512]: the table's host experts first
    uint16_t* ords = nullptr;
    CK(cudaMalloc(&ords, static_cast<size_t>(L) * kExperts * 2));
    std::vector<uint16_t> ord(static_cast<size_t>(L) * kExperts);
    // layer l < L, or L: the prompt's tables (set 0)
    auto set_of = [&](int l, const Place& pl) {
        const size_t o = static_cast<size_t>(l == L ? 0 : l % sets) * kExperts;
        const uint8_t* c = (pl.tab == 1 ? static_cast<const uint8_t*>(hdev) : codes) + o * kExpertCodes;
        const uint8_t* const* t = pl.tab < 2 ? nullptr : tabs + (pl.tab == 2 ? o : tab_of(l));
        return k::ExpertSet{t ? nullptr : c, s2 + o * kExpertS2, scale2 + 2 * o, w1c, w2c, true, esc, alive + o * kExpertAliveWords, t};
    };
    k::experts_w2_place_warm();

    const int R = *std::max_element(rows.begin(), rows.end());
    const int PM = R * kExpertsPerToken;
    const size_t gbytes = (k::moe_group_bytes(PM) + 255) & ~size_t(255);
    uint8_t* gmem = nullptr;
    int32_t* dids = nullptr;
    uint16_t *dx = nullptr, *dh = nullptr, *h1 = nullptr;
    float* parts = nullptr;
    CK(cudaMalloc(&gmem, gbytes * L * 2));
    CK(cudaMalloc(&dids, sizeof(int32_t) * PM * L));
    CK(cudaMalloc(&dx, sizeof(uint16_t) * static_cast<size_t>(R) * kLatent));
    CK(cudaMalloc(&dh, sizeof(uint16_t) * static_cast<size_t>(PM) * kExpertHidden * L * 2));
    CK(cudaMalloc(&h1, sizeof(uint16_t) * static_cast<size_t>(PM) * kExpertHidden * L));
    CK(cudaMalloc(&parts, sizeof(float) * static_cast<size_t>(PM) * 8 * kLatent * L));
    std::vector<k::MoeGroup> groups;   // [2][L]: experts ascending, host experts first
    for (int l = 0; l < 2 * L; ++l) groups.push_back(k::moe_group(gmem + gbytes * l, PM));
    {
        std::vector<uint16_t> x(static_cast<size_t>(R) * kLatent);
        for (auto& v : x) v = static_cast<uint16_t>(0x2000 + rng.below(0x2400) + (rng.below(2) << 15));
        CK(cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
    }
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    std::printf("decode, us per layer (median of %d graph replays of %d layers), w1 + w2: one graph with both kernels per layer\n", reps, L);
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
            v.erase(std::unique(v.begin(), v.end()), v.end());
            distinct += static_cast<long long>(v.size());
            {   // which of this layer's distinct experts lie on the host
                const std::vector<char> on = host_set(static_cast<int>(v.size()), split);
                const size_t t0 = tab_of(l), o = static_cast<size_t>(l % sets) * kExperts;
                for (size_t e = 0; e < kExperts; ++e) tab[t0 + e] = code_at(o + e, false);
                for (size_t i = 0; i < v.size(); ++i) tab[t0 + v[i]] = code_at(o + v[i], on[i]);
                size_t q = static_cast<size_t>(l) * kExperts;
                for (const bool host : {true, false})
                    for (size_t e = 0; e < kExperts; ++e)
                        if ((tab[t0 + e] != code_at(o + e, false)) == host) ord[q++] = static_cast<uint16_t>(e);
            }
        }
        CK(cudaMemcpy(tabs, tab.data(), tab_n * sizeof(void*), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(ords, ord.data(), ord.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dids, ids.data(), static_cast<size_t>(P) * L * 4, cudaMemcpyHostToDevice));
        for (int g = 0; g < 2; ++g)
            for (int l = 0; l < L; ++l)
                CK(k::moe_group_build(dids + l * P, P, groups[static_cast<size_t>(g * L + l)], s, g ? ords + static_cast<size_t>(l) * kExperts : nullptr));
        CK(cudaStreamSynchronize(s));
        // w2's input h lies by slot, and the slots depend on the grouping: pair p's row of h goes to its slot
        std::vector<int32_t> slots(static_cast<size_t>(P) * L * 2);   // [group set][layer][slot] -> pair
        const size_t hrow = kExpertHidden, hset = static_cast<size_t>(P) * L * hrow;
        for (int g = 0; g < 2; ++g) {
            std::vector<uint16_t> hs(hset);
            for (int l = 0; l < L; ++l) {
                int32_t* sp = &slots[static_cast<size_t>(g * L + l) * P];
                CK(cudaMemcpy(sp, groups[static_cast<size_t>(g * L + l)].spair, static_cast<size_t>(P) * 4, cudaMemcpyDeviceToHost));
                for (int i = 0; i < P; ++i) std::memcpy(&hs[(static_cast<size_t>(l) * P + i) * hrow], &h[(static_cast<size_t>(l) * P + sp[i]) * hrow], hrow * 2);
            }
            CK(cudaMemcpy(dh + g * hset, hs.data(), hset * 2, cudaMemcpyHostToDevice));
        }

        auto enqueue = [&](int kind, int f) -> cudaError_t {   // kind 0: w1, 1: w2, 2: both, layer by layer
            const Place& pl = kPlaces[f];
            for (int l = 0; l < L; ++l) {
                const k::ExpertSet es = set_of(l, pl);
                const k::MoeGroup& g = groups[static_cast<size_t>((pl.first ? L : 0) + l)];
                const size_t at = static_cast<size_t>(l) * P;
                cudaError_t r = cudaSuccess;
                if (kind != 1) r = k::experts_w1_dec(es, g, P, dx, h1 + at * hrow, s);
                if (r == cudaSuccess && kind != 0)
                    r = k::experts_w2_sparse_parts(es, g, P, dh + (pl.first ? hset : 0) + at * hrow, parts + at * 8 * kLatent, s);
                if (r != cudaSuccess) return r;
            }
            return cudaSuccess;
        };
        cudaGraphExec_t ex[3][kN];
        for (int kind = 0; kind < 3; ++kind)
            for (int f = 0; f < kN; ++f) {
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
        // the same bits per pair from every placement (the same code bytes, only read from elsewhere or in another order)
        bool same = true;
        {
            const size_t yrow = 8 * kLatent, yset = static_cast<size_t>(P) * L * yrow;
            std::vector<uint16_t> h0(hset), hb(hset);
            std::vector<float> y0(yset), yb(yset);
            for (int f = 0; f < kN; ++f) {
                CK(cudaMemsetAsync(h1, 0x55, hset * 2, s));
                CK(cudaMemsetAsync(parts, 0x55, yset * 4, s));
                CK(cudaGraphLaunch(ex[2][f], s));
                CK(cudaStreamSynchronize(s));
                CK(cudaMemcpy(hb.data(), h1, hset * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(f ? yb.data() : y0.data(), parts, yset * 4, cudaMemcpyDeviceToHost));
                bool eq = f == 0 || std::memcmp(y0.data(), yb.data(), yset * 4) == 0;
                for (int l = 0; l < L; ++l)
                    for (int i = 0; i < P; ++i) {
                        const int pr = slots[static_cast<size_t>((kPlaces[f].first ? L : 0) + l) * P + i];
                        uint16_t* r0 = &h0[(static_cast<size_t>(l) * P + pr) * hrow];
                        const uint16_t* rb = &hb[(static_cast<size_t>(l) * P + i) * hrow];
                        if (f == 0) std::memcpy(r0, rb, hrow * 2);
                        else eq = eq && std::memcmp(r0, rb, hrow * 2) == 0;
                    }
                if (!eq) std::printf("DIFFER: %s\n", kPlaces[f].name);
                same = same && eq;
            }
            ok = ok && same;
        }
        double med[3][kN], dif[3][kN];   // dif: against the share's replay of the same round
        for (int kind = 0; kind < 3; ++kind) {
            std::vector<double> t[kN];
            for (int rep = 0; rep < reps; ++rep)
                for (int q = 0; q < kN; ++q) {
                    const int f = (q + rep) % kN;   // a rotating order: no placement always first after another
                    CK(cudaEventRecord(e0, s));
                    CK(cudaGraphLaunch(ex[kind][f], s));
                    CK(cudaEventRecord(e1, s));
                    CK(cudaEventSynchronize(e1));
                    float ms = 0;
                    CK(cudaEventElapsedTime(&ms, e0, e1));
                    t[f].push_back(ms * 1000.0 / L);
                }
            for (int f = 0; f < kN; ++f) {
                med[kind][f] = median(t[f]);
                dif[kind][f] = median_diff(t[f], t[0]);
                CK(cudaGraphExecDestroy(ex[kind][f]));
            }
        }
        const double dl = static_cast<double>(distinct) / L;
        const double w1b = dl * (kExpertMatCodes + kS2W1);
        std::printf("%d rows a step, %.1f experts a layer, %s; w1 codes GB/s share / host %.0f / %.0f\n", nr, dl, same ? "same bits" : "DIFFER",
                    w1b / (med[0][0] * 1e3), w1b / (med[0][1] * 1e3));
        std::printf("  %-16s %9s %9s %9s   %s\n", "", "w1", "w2", "w1 + w2", "per step of 28 layers against the share, us: w1, w2, w1 + w2");
        for (int f = 0; f < kN; ++f)
            std::printf("  %-16s %9.2f %9.2f %9.2f   %+7.0f %+7.0f %+7.0f\n", kPlaces[f].name, med[0][f], med[1][f], med[2][f],
                        dif[0][f] * L, dif[1][f] * L, dif[2][f] * L);
    }

    // ---- a prompt chunk: w1 A4q (the engine's kW1Defer) and w2 units A4, set 0, uniform routing
    if (prompt > 0) {
        const int N = prompt, P = N * kExpertsPerToken;
        uint8_t *gm = nullptr, *xq = nullptr, *hq = nullptr, *hqin = nullptr;
        int32_t* pids = nullptr;
        float *x32 = nullptr, *xu = nullptr;
        uint16_t* yx = nullptr;
        CK(cudaMalloc(&gm, k::moe_group_bytes(P)));
        CK(cudaMalloc(&hqin, static_cast<size_t>(P) * k::kA4H));
        CK(cudaMalloc(&pids, sizeof(int32_t) * P));
        CK(cudaMalloc(&x32, sizeof(float) * static_cast<size_t>(N) * kLatent));
        CK(cudaMalloc(&xq, static_cast<size_t>(N) * k::kA4X));
        CK(cudaMalloc(&xu, sizeof(float) * N));
        CK(cudaMalloc(&hq, static_cast<size_t>(P) * k::kA4H));
        CK(cudaMalloc(&yx, sizeof(uint16_t) * static_cast<size_t>(P) * kLatent));
        const k::MoeGroup G = k::moe_group(gm, P);
        {
            std::vector<int32_t> ids(static_cast<size_t>(P));
            for (int r = 0; r < N; ++r)
                for (int k2 = 0; k2 < kExpertsPerToken;) {
                    const int e = rng.below(kExperts);
                    int32_t* row = ids.data() + static_cast<size_t>(r) * kExpertsPerToken;
                    if (std::find(row, row + k2, e) == row + k2) row[k2++] = e;
                }
            CK(cudaMemcpy(pids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
            std::vector<float> xf(static_cast<size_t>(N) * kLatent);
            for (auto& v : xf) v = static_cast<float>(rng.uni() * 4 - 2);
            CK(cudaMemcpy(x32, xf.data(), xf.size() * 4, cudaMemcpyHostToDevice));
        }
        CK(cudaMemcpy(tabs, tab.data(), tab_n * sizeof(void*), cudaMemcpyHostToDevice));
        CK(k::experts_a4_x(x32, N, xq, xu, s));
        CK(k::moe_group_build(pids, P, G, s));
        CK(k::experts_w1_grouped_a4q(set_of(L, kPromptPlaces[0]), G, xq, xu, hqin, s, k::kW1Defer));   // w2's input: the real h of w1
        // a chunk's MoE layer reads one set
        auto call = [&](int kind, int f) -> cudaError_t {
            const k::ExpertSet es = set_of(L, kPromptPlaces[f]);
            return kind == 0 ? k::experts_w1_grouped_a4q(es, G, xq, xu, hq, s, k::kW1Defer) : k::experts_w2_units_a4(es, G, P, hqin, yx, s);
        };
        std::printf("prompt chunk of %d rows (%d pairs, uniform routing: all 512 experts, %.0f pairs each), us per call:\n", N, P,
                    static_cast<double>(P) / kExperts);
        for (int kind = 0; kind < 2; ++kind) {
            const size_t row = kind == 0 ? k::kA4H : kLatent * 2, bytes = static_cast<size_t>(P) * row;
            std::vector<uint8_t> a(bytes), b(bytes);
            bool same = true;
            for (int f = 0; f < kPN; ++f) {
                CK(cudaMemsetAsync(kind == 0 ? static_cast<void*>(hq) : static_cast<void*>(yx), 0, bytes, s));
                CK(call(kind, f));
                CK(cudaStreamSynchronize(s));
                CK(cudaMemcpy(b.data(), kind == 0 ? static_cast<const void*>(hq) : yx, bytes, cudaMemcpyDeviceToHost));
                if (f == 0) a = b;
                const bool eq = a == b;
                if (!eq) std::printf("DIFFER: %s\n", kPromptPlaces[f].name);
                same = same && eq;
            }
            if (kind == 1) {   // the chunk in pieces of 32 rows: at most 32 pairs per expert and w2 tile
                constexpr int kPiece = 32;
                CK(cudaMemsetAsync(yx, 0, bytes, s));
                for (int r0 = 0; r0 < N; r0 += kPiece) {
                    const int np = std::min(kPiece, N - r0) * kExpertsPerToken;
                    const size_t p0 = static_cast<size_t>(r0) * kExpertsPerToken;
                    const k::ExpertSet es = set_of(L, kPromptPlaces[0]);
                    CK(k::moe_group_build(pids + p0, np, G, s));
                    CK(k::experts_w1_grouped_a4q(es, G, xq + static_cast<size_t>(r0) * k::kA4X, xu + r0, hq, s, k::kW1Defer));
                    CK(k::experts_w2_units_a4(es, G, np, hq, yx + p0 * kLatent, s));
                }
                CK(k::moe_group_build(pids, P, G, s));   // the whole chunk's grouping again: the slots of hqin
                CK(k::experts_w1_grouped_a4q(set_of(L, kPromptPlaces[0]), G, xq, xu, hqin, s, k::kW1Defer));
                CK(cudaStreamSynchronize(s));
                CK(cudaMemcpy(b.data(), yx, bytes, cudaMemcpyDeviceToHost));
                const bool eq = a == b;
                std::printf("%s w2 of the chunk in pieces of %d rows: %s\n", eq ? "ok  " : "FAIL", kPiece, eq ? "the same bits" : "DIFFER");
                same = same && eq;
            }
            ok = ok && same;
            std::vector<double> t[kPN];
            for (int rep = 0; rep < reps; ++rep)
                for (int q = 0; q < kPN; ++q) {
                    const int f = (q + rep) % kPN;
                    CK(cudaEventRecord(e0, s));
                    CK(call(kind, f));
                    CK(cudaEventRecord(e1, s));
                    CK(cudaEventSynchronize(e1));
                    float ms = 0;
                    CK(cudaEventElapsedTime(&ms, e0, e1));
                    t[f].push_back(ms * 1000.0);
                }
            const double cb = static_cast<double>(kExperts) * kExpertMatCodes;   // every expert's codes of this matrix
            const double m0 = median(t[0]);
            std::printf("  %s, %s\n", kind == 0 ? "w1 A4q defer" : "w2 units A4", same ? "same bits" : "DIFFER");
            for (int f = 0; f < kPN; ++f) {
                const double m = median(t[f]);
                std::printf("    %-16s %8.1f us (%+6.1f %%, codes %3.0f GB/s)\n", kPromptPlaces[f].name, m, 100.0 * (m / m0 - 1), cb / (m * 1e3));
            }
        }
    }
    // ---- a real chunk's routing with the ranking's coldest --cold GiB on the host: w2 of all layers, layer by layer, the
    // synthetic experts of set l mod S
    if (!route.empty()) {
        FILE* f = std::fopen(route.c_str(), "rb");
        int32_t hd[3] = {};
        if (!f || std::fread(hd, 4, 3, f) != 3 || hd[0] != 0x3154524e || hd[1] != L || hd[2] < 1)
            return std::printf("FAIL --route %s: not a routing dump of %d layers\n", route.c_str(), L), 1;
        const int N = hd[2], P = N * kExpertsPerToken;
        std::vector<int32_t> ids(static_cast<size_t>(L) * P);
        const size_t got = std::fread(ids.data(), 4, ids.size(), f);
        std::fclose(f);
        if (got != ids.size()) return std::printf("FAIL --route %s: short file\n", route.c_str()), 1;
        uint8_t *gm = nullptr, *xq = nullptr, *hq = nullptr;
        int32_t* pids = nullptr;
        float *x32 = nullptr, *xu = nullptr;
        uint16_t* yx = nullptr;
        CK(cudaMalloc(&gm, k::moe_group_bytes(P)));
        CK(cudaMalloc(&pids, ids.size() * 4));
        CK(cudaMalloc(&x32, sizeof(float) * static_cast<size_t>(N) * kLatent));
        CK(cudaMalloc(&xq, static_cast<size_t>(N) * k::kA4X));
        CK(cudaMalloc(&xu, sizeof(float) * N));
        CK(cudaMalloc(&hq, static_cast<size_t>(P) * k::kA4H));
        CK(cudaMalloc(&yx, sizeof(uint16_t) * static_cast<size_t>(P) * kLatent));
        CK(cudaMemcpy(pids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
        {
            std::vector<float> xf(static_cast<size_t>(N) * kLatent);
            for (auto& v : xf) v = static_cast<float>(rng.uni() * 4 - 2);
            CK(cudaMemcpy(x32, xf.data(), xf.size() * 4, cudaMemcpyHostToDevice));
        }
        CK(k::experts_a4_x(x32, N, xq, xu, s));
        const k::MoeGroup G = k::moe_group(gm, P);
        for (const int gib : cold) {
            const size_t n = std::min<size_t>((static_cast<size_t>(gib) << 30) / kExpertCodes, std::size(kRank));
            std::vector<char> on(std::size(kRank), 0);
            for (size_t i = 0; i < n; ++i) on[kRank[i]] = 1;
            double hp = 0;
            for (int l = 0; l < L; ++l) {
                const size_t o = static_cast<size_t>(l % sets) * kExperts, t0 = tab_of(l);
                for (size_t e = 0; e < kExperts; ++e) tab[t0 + e] = code_at(o + e, on[static_cast<size_t>(l) * kExperts + e]);
                for (int i = 0; i < P; ++i) hp += on[static_cast<size_t>(l) * kExperts + ids[static_cast<size_t>(l) * P + i]];
            }
            CK(cudaMemcpy(tabs, tab.data(), tab_n * sizeof(void*), cudaMemcpyHostToDevice));
            double sum[kRN] = {}, dif[kRN] = {};
            bool same = true;
            std::vector<uint8_t> y0(static_cast<size_t>(P) * kLatent * 2), y1(y0.size());
            for (int l = 0; l < L; ++l) {
                CK(k::moe_group_build(pids + static_cast<size_t>(l) * P, P, G, s));
                CK(k::experts_w1_grouped_a4q(set_of(l, kRoutePlaces[0]), G, xq, xu, hq, s, k::kW1Defer));
                for (int fp = 0; fp < kRN; ++fp) {
                    CK(cudaMemsetAsync(yx, 0, y0.size(), s));
                    CK(k::experts_w2_units_a4(set_of(l, kRoutePlaces[fp]), G, P, hq, yx, s));
                    CK(cudaStreamSynchronize(s));
                    CK(cudaMemcpy(fp ? y1.data() : y0.data(), yx, y0.size(), cudaMemcpyDeviceToHost));
                    same = same && (fp == 0 || y0 == y1);
                }
                std::vector<double> t[kRN];
                for (int r = 0; r < rreps; ++r)
                    for (int q = 0; q < kRN; ++q) {
                        const int fp = (q + r) % kRN;
                        CK(cudaEventRecord(e0, s));
                        CK(k::experts_w2_units_a4(set_of(l, kRoutePlaces[fp]), G, P, hq, yx, s));
                        CK(cudaEventRecord(e1, s));
                        CK(cudaEventSynchronize(e1));
                        float ms = 0;
                        CK(cudaEventElapsedTime(&ms, e0, e1));
                        t[fp].push_back(ms);
                    }
                for (int fp = 0; fp < kRN; ++fp) {
                    sum[fp] += median(t[fp]);
                    dif[fp] += median_diff(t[fp], t[0]);
                }
            }
            ok = ok && same;
            std::printf("route: %d rows, %d GiB cold (%zu experts, %.1f %% of the chunk's pairs), %s; w2, ms per chunk of %d layers\n", N, gib, n,
                        100 * hp / (static_cast<double>(P) * L), same ? "same bits" : "DIFFER", L);
            for (int fp = 0; fp < kRN; ++fp)
                std::printf("    %-16s %7.1f (%+5.1f ms, %+5.1f %%)\n", kRoutePlaces[fp].name, sum[fp], dif[fp], 100 * dif[fp] / sum[0]);
        }
    }
    CK(cudaFreeHost(hcodes));
    CK(cudaFree(tabs));
    std::printf("%s nano_host_experts\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) { return run(argc, argv); }
