// w2_sparse.cpp - nano_w2_sparse: moe_sparse's decode w2 (experts_w2_sparse_parts + experts_w2_parts_sum) on
// synthetic experts (4 sets of 512, the layers in turn), no model: every kernel form gives the bits of form 0 (the
// first kernel) on the same grouping, and the forms' speed per row count as a graph of 28 layers (A B alternating
// replays, medians) against the bytes they need.
// Run: pwsh -File tools\gpu.ps1 -TimeoutSec 120 build\<name>\bin\nano_w2_sparse.exe [--rows 1,2,4,8,16] [--reps 15]
//      [--forms 0,1] [--zero 88] [--pool 128] [--replay file[;file..]]
// --replay: the layers of one real step instead (nano_rows --dump-w2: per MoE layer npairs, the experts in slot order,
// h by slot), one line per file; --rows is then ignored.
// Rows of 10 distinct experts each from a pool of --pool experts per layer (128 gives about the distinct experts of
// real code steps at 8 rows: ~58 per layer), h values non-zero with probability 1 - zero % (real: 87-89 % zero).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "src/nano/dims.h"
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

int run(int argc, char** argv) {
    std::vector<int> rows = {1, 2, 4, 8, 16}, forms = {0, 1};
    int reps = 15, zero_pct = 88, pool = 128;
    std::string replay;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i], v = argv[i + 1];
        if (a == "--rows") rows = parse_list(v);
        else if (a == "--forms") forms = parse_list(v);
        else if (a == "--reps") reps = std::atoi(v.c_str());
        else if (a == "--zero") zero_pct = std::atoi(v.c_str());
        else if (a == "--pool") pool = std::atoi(v.c_str());
        else if (a == "--replay") replay = v;
        else return std::printf("FAIL unknown argument %s\n", a.c_str()), 1;
    }
    pool = std::clamp(pool, kExpertsPerToken, kExperts);
    constexpr int L = kMoeLayers;
    std::vector<std::vector<int32_t>> rp_ids;   // --replay a;b;..: per file [L][P] experts by slot, h [L][P][4096] by slot
    std::vector<std::vector<uint16_t>> rp_h;
    if (!replay.empty()) {
        rows.clear();
        for (size_t p0 = 0; p0 < replay.size();) {
            size_t p1 = replay.find(';', p0);
            if (p1 == std::string::npos) p1 = replay.size();
            const std::string fn = replay.substr(p0, p1 - p0);
            p0 = p1 + 1;
            FILE* f = std::fopen(fn.c_str(), "rb");
            if (!f) return std::printf("FAIL cannot open %s\n", fn.c_str()), 1;
            std::vector<int32_t> ids;
            std::vector<uint16_t> h;
            int P0 = 0;
            for (int l = 0; l < L; ++l) {
                int32_t np = 0;
                if (std::fread(&np, 4, 1, f) != 1 || np <= 0 || np % kExpertsPerToken || (P0 && np != P0)) return std::printf("FAIL %s: layer %d\n", fn.c_str(), l), 1;
                P0 = np;
                const size_t i0 = ids.size(), h0 = h.size();
                ids.resize(i0 + np);
                h.resize(h0 + static_cast<size_t>(np) * kExpertHidden);
                if (std::fread(ids.data() + i0, 4, np, f) != static_cast<size_t>(np) ||
                    std::fread(h.data() + h0, 2, static_cast<size_t>(np) * kExpertHidden, f) != static_cast<size_t>(np) * kExpertHidden)
                    return std::printf("FAIL %s: short\n", fn.c_str()), 1;
            }
            std::fclose(f);
            rows.push_back(P0 / kExpertsPerToken);
            rp_ids.push_back(std::move(ids));
            rp_h.push_back(std::move(h));
            std::printf("replay %s: %d rows per layer\n", fn.c_str(), rows.back());
        }
    }
    const int R = *std::max_element(rows.begin(), rows.end());
    const int PM = R * kExpertsPerToken;

    // experts: random w2 codes, finite non-negative E4M3 scales, scale2 a power of two (only the w2 halves are read);
    // kSets sets of 512 for the layers in turn, so a layer does not find the previous layers' experts in L2
    constexpr int kSets = 4;
    uint8_t *codes = nullptr, *scales = nullptr;
    float* scale2 = nullptr;
    CK(cudaMalloc(&codes, kSets * kExperts * kExpertCodes));
    CK(cudaMalloc(&scales, kSets * kExperts * kExpertScales));
    CK(cudaMalloc(&scale2, kExperts * 2 * sizeof(float)));
    Rng rng{0x9E3779B97F4A7C15ull};
    {
        std::vector<uint8_t> hc(kExpertMatCodes), hs(kExpertMatScales);
        for (int e = 0; e < kSets * kExperts; ++e) {
            for (size_t i = 0; i < hc.size(); i += 8) {
                const uint64_t r = rng.next();
                std::memcpy(&hc[i], &r, 8);
            }
            for (size_t i = 0; i < hs.size(); ++i) hs[i] = static_cast<uint8_t>(0x28 + rng.next() % 0x28);   // 2^-2 .. 2^2
            CK(cudaMemcpy(codes + e * kExpertCodes + kExpertMatCodes, hc.data(), hc.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(scales + e * kExpertScales + kExpertMatScales, hs.data(), hs.size(), cudaMemcpyHostToDevice));
        }
        std::vector<float> s2(kExperts * 2, 1.0f / 64);
        CK(cudaMemcpy(scale2, s2.data(), s2.size() * 4, cudaMemcpyHostToDevice));
    }
    auto set_of = [&](int l) {
        const size_t o = static_cast<size_t>(l % kSets) * kExperts;
        return k::ExpertSet{codes + o * kExpertCodes, scales + o * kExpertScales, scale2, 0, 0};
    };

    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    k::experts_w2_place_warm();

    // per layer: ids, grouping, h (by slot), parts, y per form
    const size_t gbytes = (k::moe_group_bytes(PM) + 255) & ~size_t(255);
    uint8_t* gmem = nullptr;
    int32_t* dids = nullptr;
    uint16_t* dh = nullptr;
    float* parts = nullptr;
    CK(cudaMalloc(&gmem, gbytes * L));
    CK(cudaMalloc(&dids, sizeof(int32_t) * PM * L));
    CK(cudaMalloc(&dh, sizeof(uint16_t) * static_cast<size_t>(PM) * kExpertHidden * L));
    CK(cudaMalloc(&parts, sizeof(float) * static_cast<size_t>(PM) * 8 * kLatent));
    const int NF = static_cast<int>(forms.size());
    std::vector<float*> ys(static_cast<size_t>(NF));
    for (auto& y : ys) CK(cudaMalloc(&y, sizeof(float) * static_cast<size_t>(PM) * kLatent * L));
    std::vector<k::MoeGroup> groups;
    for (int l = 0; l < L; ++l) groups.push_back(k::moe_group(gmem + gbytes * l, PM));

    std::printf("nano_w2_sparse: %d x 512 synthetic experts, %d layers, pool %d experts per layer, h %d %% zero; forms", kSets, L, pool, zero_pct);
    for (int f : forms) std::printf(" %d", f);
    std::printf("\n%5s %8s %9s %9s |", "rows", "distinct", "MB/step", "bits");
    for (int f : forms) std::printf("  form %d us/layer GB/s", f);
    std::printf("\n");

    bool ok = true;
    for (size_t ci = 0; ci < rows.size(); ++ci) {
        const int nr = rows[ci];
        const int P = nr * kExpertsPerToken;
        // routing and h; the bytes a step needs (per expert: units used by any of its pairs x 384 B + used 32-blocks x 768 B)
        std::vector<int32_t> ids(static_cast<size_t>(P) * L);
        std::vector<uint16_t> h(static_cast<size_t>(P) * kExpertHidden * L);
        long long distinct = 0;
        double need = 0;
        if (!replay.empty()) ids = rp_ids[ci], h = rp_h[ci];   // ids by slot: the grouping keeps that order up to ties
        for (int l = 0; l < L && replay.empty(); ++l) {
            std::vector<int> pl(kExperts);
            for (int e = 0; e < kExperts; ++e) pl[static_cast<size_t>(e)] = e;
            for (int e = 0; e < pool; ++e) std::swap(pl[static_cast<size_t>(e)], pl[static_cast<size_t>(e + rng.next() % (kExperts - e))]);
            for (int r = 0; r < nr; ++r) {
                int pick[kExpertsPerToken];
                for (int k2 = 0; k2 < kExpertsPerToken;) {
                    const int e = pl[static_cast<size_t>(rng.next() % pool)];
                    if (std::find(pick, pick + k2, e) == pick + k2) pick[k2++] = e;
                }
                for (int k2 = 0; k2 < kExpertsPerToken; ++k2) ids[static_cast<size_t>(l * P + r * kExpertsPerToken + k2)] = pick[k2];
            }
            for (size_t i = 0; i < static_cast<size_t>(P) * kExpertHidden; ++i) {
                uint16_t v = 0;
                if (rng.uni() * 100 >= zero_pct) {   // positive halfs, 1 in 16 subnormal
                    const uint64_t r = rng.next();
                    v = static_cast<uint16_t>((r & 15) ? 0x1000 + (r >> 4) % 0x4800 : 1 + (r >> 4) % 0x3ff);
                }
                h[static_cast<size_t>(l) * P * kExpertHidden + i] = v;
            }
        }
        CK(cudaMemcpy(dids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dh, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
        for (int l = 0; l < L; ++l) CK(k::moe_group_build(dids + l * P, P, groups[static_cast<size_t>(l)], s));
        CK(cudaStreamSynchronize(s));
        // bytes from the grouping's slot order: slot -> pair, h is by slot
        for (int l = 0; l < L; ++l) {
            std::vector<int32_t> sp(static_cast<size_t>(P));
            CK(cudaMemcpy(sp.data(), groups[static_cast<size_t>(l)].spair, sp.size() * 4, cudaMemcpyDeviceToHost));
            for (int a = 0; a < P;) {
                const int e = ids[static_cast<size_t>(l * P + sp[static_cast<size_t>(a)])];
                int b = a;
                while (b < P && ids[static_cast<size_t>(l * P + sp[static_cast<size_t>(b)])] == e) ++b;
                ++distinct;
                for (int blk = 0; blk < kExpertHidden / 32; ++blk) {
                    int used = 0;
                    for (int u = 32 * blk; u < 32 * blk + 32; ++u) {
                        bool any = false;
                        for (int q = a; q < b && !any; ++q) any = h[(static_cast<size_t>(l) * P + q) * kExpertHidden + u] != 0;
                        used += any;
                    }
                    need += used * 384.0 + (used ? 768.0 : 0.0);
                }
                a = b;
            }
        }
        // one graph per form: 28 layers of (sparse parts, parts sum)
        std::vector<cudaGraphExec_t> ex(static_cast<size_t>(NF));
        for (int fi = 0; fi < NF; ++fi) {
            k::experts_w2_set_form(forms[static_cast<size_t>(fi)]);
            for (int l = 0; l < L; ++l) {   // once outside a capture (placement queries), then captured
                CK(k::experts_w2_sparse_parts(set_of(l), groups[static_cast<size_t>(l)], P, dh + static_cast<size_t>(l) * P * kExpertHidden, parts, s));
                CK(k::experts_w2_parts_sum(parts, ys[static_cast<size_t>(fi)] + static_cast<size_t>(l) * P * kLatent, P, s));
            }
            CK(cudaStreamSynchronize(s));
            cudaGraph_t g;
            CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            for (int l = 0; l < L; ++l) {
                CK(k::experts_w2_sparse_parts(set_of(l), groups[static_cast<size_t>(l)], P, dh + static_cast<size_t>(l) * P * kExpertHidden, parts, s));
                CK(k::experts_w2_parts_sum(parts, ys[static_cast<size_t>(fi)] + static_cast<size_t>(l) * P * kLatent, P, s));
            }
            CK(cudaStreamEndCapture(s, &g));
            CK(cudaGraphInstantiate(&ex[static_cast<size_t>(fi)], g, 0));
            CK(cudaGraphDestroy(g));
        }
        // bits against the first form
        std::vector<float> y0(static_cast<size_t>(P) * kLatent * L), y1(y0.size());
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(y0.data(), ys[0], y0.size() * 4, cudaMemcpyDeviceToHost));
        bool same = true;
        for (int fi = 1; fi < NF; ++fi) {
            CK(cudaMemcpy(y1.data(), ys[static_cast<size_t>(fi)], y1.size() * 4, cudaMemcpyDeviceToHost));
            if (std::memcmp(y0.data(), y1.data(), y0.size() * 4) != 0) {
                size_t bad = 0;
                for (size_t i = 0; i < y0.size(); ++i) bad += std::memcmp(&y0[i], &y1[i], 4) != 0;
                std::printf("  form %d: %zu of %zu values differ from form %d\n", forms[static_cast<size_t>(fi)], bad, y0.size(), forms[0]);
                same = false;
            }
        }
        ok = ok && same;
        // timing: replays alternating A B B A .. over the forms (event pairs per replay)
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        std::vector<std::vector<double>> t(static_cast<size_t>(NF));
        for (int rep = 0; rep < 2 * reps + 2; ++rep)
            for (int j = 0; j < NF; ++j) {
                const int fi = (rep & 1) ? NF - 1 - j : j;
                CK(cudaEventRecord(e0, s));
                CK(cudaGraphLaunch(ex[static_cast<size_t>(fi)], s));
                CK(cudaEventRecord(e1, s));
                CK(cudaEventSynchronize(e1));
                float ms = 0;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                if (rep >= 2) t[static_cast<size_t>(fi)].push_back(ms);
            }
        CK(cudaEventDestroy(e0));
        CK(cudaEventDestroy(e1));
        std::printf("%5d %8.1f %9.2f %9s |", nr, static_cast<double>(distinct) / L, need / 1e6, same ? "same" : "DIFFER");
        for (int fi = 0; fi < NF; ++fi) {
            const double ms = median(t[static_cast<size_t>(fi)]);
            std::printf("  %16.1f %5.0f", 1000 * ms / L, need / (ms * 1e6));
        }
        std::printf("\n");
        std::fflush(stdout);
        for (auto x : ex) cudaGraphExecDestroy(x);
    }
    k::experts_w2_set_form(-1);
    std::printf("%s nano_w2_sparse: %s\n", ok ? "PASS" : "FAIL", ok ? "every form gives form 0's bits at every row count" : "a form differs");
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) { return run(argc, argv); }
