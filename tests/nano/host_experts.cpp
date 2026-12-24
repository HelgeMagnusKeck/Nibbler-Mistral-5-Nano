// host_experts.cpp - nano_host_experts: lever 58 measured before it is built. What do the routed-expert kernels cost
// when an expert's codes lie in pinned mapped host memory (cudaHostAlloc Mapped, as the head screen's K8 rows) instead
// of the GPU share? Synthetic experts in the App's form (moe_sparse + expert_s2: codes in fragment order with w2
// unit-major, the 2-bit scales; no model), the codes once on the device and once in host memory; the scales, scale2 and
// the dead-unit mask stay on the device (59 KB of an expert's 3.2 MB). Decode: the step's expert kernels (grouped w1
// with the mask, sparse w2 form 1) as graphs of 28 layers, codes from the device, from host memory, and with --mix K
// every K-th layer from host memory (the share of cold choices a split would leave), and the engine's form of a split
// (ExpertSet::ctab, lever 58): a per-expert codes table, once with every expert on the device (the table's own cost)
// and once with every --split K-th expert in host memory; prompt: one chunk's w1 A4q (kW1Defer) and w2 units A4 on
// uniform routing, the table split there every --psplit K-th expert. Every placement gives the same bits; times are
// medians of rotating replays.
// Run: pwsh -File tools\gpu.ps1 -TimeoutSec 120 build\<name>\bin\nano_host_experts.exe [--sets 2] [--rows 1,2,4,8,16,32]
//      [--reps 21] [--zero 88] [--pool 512] [--mix 10] [--split 10] [--psplit 2] [--prompt 4096 (0: none)]
// --sets S: S x 512 experts (3.2 MB each: S = 2 pins 3 GiB of host memory); layer l reads set l mod S.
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

constexpr int kPlaces = 5;   // 0 device, 1 host, 2 mix (layers), 3 table (all device), 4 table split (experts)

int run(int argc, char** argv) {
    std::vector<int> rows = {1, 2, 4, 8, 16, 32};
    int reps = 21, zero_pct = 88, pool = kExperts, sets = 2, prompt = 4096, mix = 10, split = 10, psplit = 2;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i], v = argv[i + 1];
        if (a == "--rows") rows = parse_list(v);
        else if (a == "--reps") reps = std::max(1, std::atoi(v.c_str()));
        else if (a == "--zero") zero_pct = std::atoi(v.c_str());
        else if (a == "--pool") pool = std::atoi(v.c_str());
        else if (a == "--sets") sets = std::max(1, std::atoi(v.c_str()));
        else if (a == "--prompt") prompt = std::max(0, std::atoi(v.c_str()));
        else if (a == "--mix") mix = std::max(0, std::atoi(v.c_str()));
        else if (a == "--split") split = std::max(1, std::atoi(v.c_str()));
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
    CK(cudaMemcpy(hcodes, codes, code_bytes, cudaMemcpyDeviceToHost));
    std::printf("nano_host_experts: %d x 512 synthetic experts (moe_sparse + expert_s2), codes %.2f GiB on the device and in "
                "pinned mapped host memory (scales, scale2, mask on the device); mix: every %d-th layer from host memory; "
                "split: every %d-th expert (prompt: every %d-th) from host memory through the codes table\n",
                sets, code_bytes / 1073741824.0, mix, split, psplit);
    // codes tables [3][NE]: all device, decode split, prompt split
    const uint8_t** tabs = nullptr;
    CK(cudaMalloc(reinterpret_cast<void**>(&tabs), 3 * static_cast<size_t>(NE) * sizeof(void*)));
    {
        std::vector<const uint8_t*> t(3 * static_cast<size_t>(NE));
        for (int e = 0; e < NE; ++e) {
            const size_t o = static_cast<size_t>(e) * kExpertCodes;
            const uint8_t* hd = static_cast<const uint8_t*>(hdev) + o;
            t[static_cast<size_t>(e)] = codes + o;
            t[static_cast<size_t>(NE + e)] = e % split == 0 ? hd : codes + o;
            t[static_cast<size_t>(2 * NE + e)] = e % psplit == 0 ? hd : codes + o;
        }
        CK(cudaMemcpy(tabs, t.data(), t.size() * sizeof(void*), cudaMemcpyHostToDevice));
    }

    const int w1c = kern::prod_chains(kern::WFmt::nvfp4, kExpertHidden, kLatent, kExpertsPerToken);
    const int w2c = kern::prod_chains(kern::WFmt::nvfp4, kLatent, kExpertHidden, kExpertsPerToken);
    // place 5: the prompt split's table
    auto set_of = [&](int l, int place) {
        const size_t o = static_cast<size_t>(l % sets) * kExperts;
        const bool host = place == 1 || (place == 2 && mix > 0 && l % mix == 0);
        const uint8_t* c = (host ? static_cast<const uint8_t*>(hdev) : codes) + o * kExpertCodes;
        const uint8_t* const* tab = place >= 3 ? tabs + static_cast<size_t>(place - 3) * NE + o : nullptr;
        return k::ExpertSet{tab ? nullptr : c, s2 + o * kExpertS2, scale2 + 2 * o, w1c, w2c, true, esc, alive + o * kExpertAliveWords, tab};
    };
    int host_layers = 0;
    for (int l = 0; l < L; ++l) host_layers += mix > 0 && l % mix == 0;
    k::experts_w2_place_warm();

    const int R = *std::max_element(rows.begin(), rows.end());
    const int PM = R * kExpertsPerToken;
    const size_t gbytes = (k::moe_group_bytes(PM) + 255) & ~size_t(255);
    uint8_t* gmem = nullptr;
    int32_t* dids = nullptr;
    uint16_t *dx = nullptr, *dh = nullptr, *h1[kPlaces] = {};
    float* parts[kPlaces] = {};
    CK(cudaMalloc(&gmem, gbytes * L));
    CK(cudaMalloc(&dids, sizeof(int32_t) * PM * L));
    CK(cudaMalloc(&dx, sizeof(uint16_t) * static_cast<size_t>(R) * kLatent));
    CK(cudaMalloc(&dh, sizeof(uint16_t) * static_cast<size_t>(PM) * kExpertHidden * L));
    for (int f = 0; f < kPlaces; ++f) {
        CK(cudaMalloc(&h1[f], sizeof(uint16_t) * static_cast<size_t>(PM) * kExpertHidden * L));
        CK(cudaMalloc(&parts[f], sizeof(float) * static_cast<size_t>(PM) * 8 * kLatent * L));
    }
    std::vector<k::MoeGroup> groups;
    for (int l = 0; l < L; ++l) groups.push_back(k::moe_group(gmem + gbytes * l, PM));
    {
        std::vector<uint16_t> x(static_cast<size_t>(R) * kLatent);
        for (auto& v : x) v = static_cast<uint16_t>(0x2000 + rng.below(0x2400) + (rng.below(2) << 15));
        CK(cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
    }
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    std::printf("decode, us per layer (median of %d graph replays of %d layers; mix = %d of %d layers from host memory):\n", reps, L,
                host_layers, L);
    std::printf("%5s %8s | %-60s | %-60s | %s\n", "rows", "distinct", "w1 grouped: device / host / mix / table / split",
                "w2 sparse form 1: device / host / mix / table / split",
                "host - device per distinct expert (w1 + w2), w1 codes GB/s device / host; (table, split) - device per step (w1 + w2, 28 layers)");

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

        auto enqueue = [&](int kind, int f) -> cudaError_t {
            for (int l = 0; l < L; ++l) {
                const k::ExpertSet es = set_of(l, f);
                const k::MoeGroup& g = groups[static_cast<size_t>(l)];
                const cudaError_t r = kind == 0 ? k::experts_w1_dec(es, g, P, dx, h1[f] + static_cast<size_t>(l) * P * kExpertHidden, s)
                                                : k::experts_w2_sparse_parts(es, g, P, dh + static_cast<size_t>(l) * P * kExpertHidden,
                                                                             parts[f] + static_cast<size_t>(l) * P * 8 * kLatent, s);
                if (r != cudaSuccess) return r;
            }
            return cudaSuccess;
        };
        cudaGraphExec_t ex[2][kPlaces];
        for (int kind = 0; kind < 2; ++kind)
            for (int f = 0; f < kPlaces; ++f) {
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
        // the same bits from every placement (the same code bytes, only read from elsewhere)
        bool same[2] = {true, true};
        for (int kind = 0; kind < 2; ++kind) {
            for (int f = 0; f < kPlaces; ++f) CK(cudaGraphLaunch(ex[kind][f], s));
            CK(cudaStreamSynchronize(s));
            const size_t bytes = kind == 0 ? static_cast<size_t>(P) * kExpertHidden * L * 2 : static_cast<size_t>(P) * 8 * kLatent * L * 4;
            std::vector<uint8_t> a(bytes), b(bytes);
            CK(cudaMemcpy(a.data(), kind == 0 ? static_cast<const void*>(h1[0]) : parts[0], bytes, cudaMemcpyDeviceToHost));
            for (int f = 1; f < kPlaces; ++f) {
                CK(cudaMemcpy(b.data(), kind == 0 ? static_cast<const void*>(h1[f]) : parts[f], bytes, cudaMemcpyDeviceToHost));
                same[kind] = same[kind] && std::memcmp(a.data(), b.data(), bytes) == 0;
            }
            ok = ok && same[kind];
        }
        double med[2][kPlaces];
        for (int kind = 0; kind < 2; ++kind) {
            std::vector<double> t[kPlaces];
            for (int rep = 0; rep < reps; ++rep)
                for (int q = 0; q < kPlaces; ++q) {
                    const int f = (q + rep) % kPlaces;   // a rotating order: no placement always first after another
                    CK(cudaEventRecord(e0, s));
                    CK(cudaGraphLaunch(ex[kind][f], s));
                    CK(cudaEventRecord(e1, s));
                    CK(cudaEventSynchronize(e1));
                    float ms = 0;
                    CK(cudaEventElapsedTime(&ms, e0, e1));
                    t[f].push_back(ms * 1000.0 / L);
                }
            for (int f = 0; f < kPlaces; ++f) {
                med[kind][f] = median(t[f]);
                CK(cudaGraphExecDestroy(ex[kind][f]));
            }
        }
        const double dl = static_cast<double>(distinct) / L;
        const double per = (med[0][1] - med[0][0] + med[1][1] - med[1][0]) / dl;
        const double w1b = dl * (kExpertMatCodes + kS2W1);
        std::printf("%5d %8.1f | %7.2f / %7.2f / %7.2f / %7.2f / %7.2f %s | %7.2f / %7.2f / %7.2f / %7.2f / %7.2f %s | %6.2f us; %5.0f / %5.0f; "
                    "%+6.1f / %+6.1f us\n",
                    nr, dl, med[0][0], med[0][1], med[0][2], med[0][3], med[0][4], same[0] ? "same bits" : "DIFFER   ", med[1][0], med[1][1],
                    med[1][2], med[1][3], med[1][4], same[1] ? "same bits" : "DIFFER   ", per, w1b / (med[0][0] * 1e3), w1b / (med[0][1] * 1e3),
                    (med[0][3] - med[0][0] + med[1][3] - med[1][0]) * L, (med[0][4] - med[0][0] + med[1][4] - med[1][0]) * L);
    }

    // ---- a prompt chunk: w1 A4q (the engine's kW1Defer) and w2 units A4, set 0, uniform routing
    if (prompt > 0) {
        const int N = prompt, P = N * kExpertsPerToken, tiles = std::min(P, kExperts + P / k::kGroupCols);
        constexpr int kPp = 4;   // device, host, table (all device), table split every psplit-th expert
        const int pplace[kPp] = {0, 1, 3, 5};
        const char* pname[kPp] = {"device", "host", "table", "split"};
        uint8_t *gm = nullptr, *xq = nullptr, *hq[kPp] = {}, *hqin = nullptr;
        int32_t* pids = nullptr;
        float *x32 = nullptr, *xu = nullptr;
        uint16_t* yx[kPp] = {};
        CK(cudaMalloc(&gm, k::moe_group_bytes(P)));
        CK(cudaMalloc(&pids, sizeof(int32_t) * P));
        CK(cudaMalloc(&x32, sizeof(float) * static_cast<size_t>(N) * kLatent));
        CK(cudaMalloc(&xq, static_cast<size_t>(N) * k::kA4X));
        CK(cudaMalloc(&xu, sizeof(float) * N));
        CK(cudaMalloc(&hqin, static_cast<size_t>(P) * k::kA4H));
        for (int f = 0; f < kPp; ++f) {
            CK(cudaMalloc(&hq[f], static_cast<size_t>(P) * k::kA4H));
            CK(cudaMalloc(&yx[f], sizeof(uint16_t) * static_cast<size_t>(P) * kLatent));
        }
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
        CK(k::moe_group_build(pids, P, G, s));
        CK(k::experts_a4_x(x32, N, xq, xu, s));
        CK(k::experts_w1_grouped_a4q(set_of(0, 0), G, xq, xu, hqin, s, k::kW1Defer));   // w2's input: the real h of w1
        CK(cudaStreamSynchronize(s));
        // a chunk's MoE layer reads one set
        auto call = [&](int kind, int f) -> cudaError_t {
            const k::ExpertSet es = set_of(0, pplace[f]);
            return kind == 0 ? k::experts_w1_grouped_a4q(es, G, xq, xu, hq[f], s, k::kW1Defer)
                             : k::experts_w2_units_a4(es, G, tiles, hqin, yx[f], s);
        };
        std::printf("prompt chunk of %d rows (%d pairs, uniform routing: all 512 experts, %.0f pairs each), us per call:\n", N, P,
                    static_cast<double>(P) / kExperts);
        for (int kind = 0; kind < 2; ++kind) {
            const size_t bytes = kind == 0 ? static_cast<size_t>(P) * k::kA4H : static_cast<size_t>(P) * kLatent * 2;
            for (int f = 0; f < kPp; ++f) {
                CK(cudaMemsetAsync(kind == 0 ? static_cast<void*>(hq[f]) : static_cast<void*>(yx[f]), 0, bytes, s));
                CK(call(kind, f));
            }
            CK(cudaStreamSynchronize(s));
            std::vector<uint8_t> a(bytes), b(bytes);
            CK(cudaMemcpy(a.data(), kind == 0 ? static_cast<const void*>(hq[0]) : yx[0], bytes, cudaMemcpyDeviceToHost));
            bool same = true;
            for (int f = 1; f < kPp; ++f) {
                CK(cudaMemcpy(b.data(), kind == 0 ? static_cast<const void*>(hq[f]) : yx[f], bytes, cudaMemcpyDeviceToHost));
                same = same && std::memcmp(a.data(), b.data(), bytes) == 0;
            }
            ok = ok && same;
            std::vector<double> t[kPp];
            for (int rep = 0; rep < reps; ++rep)
                for (int q = 0; q < kPp; ++q) {
                    const int f = (q + rep) % kPp;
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
            std::printf("  %-14s", kind == 0 ? "w1 A4q defer" : "w2 units A4");
            for (int f = 0; f < kPp; ++f) {
                const double m = median(t[f]);
                std::printf(" %s %8.1f us (%+6.1f %%, %3.0f GB/s)%s", pname[f], m, 100.0 * (m / m0 - 1), cb / (m * 1e3), f + 1 < kPp ? " /" : "");
            }
            std::printf(" %s\n", same ? "same bits" : "DIFFER");
        }
    }
    CK(cudaFreeHost(hcodes));
    CK(cudaFree(tabs));
    std::printf("%s nano_host_experts\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) { return run(argc, argv); }
