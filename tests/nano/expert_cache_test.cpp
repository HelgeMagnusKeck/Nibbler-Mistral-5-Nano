// expert_cache_test.cpp - nano_expert_cache_test: the expert cache's look and copy (src/nano/expert_cache.h, lever 60)
// without the model. Four made-up MoE layers whose 2,048 experts' codes lie in 64 pieces of pinned mapped host memory
// (a quarter of the experts are "in the share": the cache must leave them alone); passes of 1 to 80 rows with a skewed
// choice as real text has, and prompt chunks that use nearly every expert, over caches of 24 to 1,000 places. After
// every look the test reads the tables back and checks:
//   - every expert the layer uses: the codes at its table address are its codes, byte for byte;
//   - an expert without a place is read at its own address, a place belongs to one expert, no expert has two;
//   - a use of the last look is never pushed out by it, a place is left empty only when nothing was missing;
//   - the stamps are those of the decayed sum of uses, and nothing with a later stamp than an expert that stayed was
//     pushed out (up to the classes, 32 looks here);
//   - a prompt chunk's experts go before anything the replies used;
//   - the counts.
// Run: pwsh -File tools\gpu.ps1 build\<name>\bin\nano_expert_cache_test.exe
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <format>
#include <random>
#include <vector>

#include "src/gpu/gpu.h"
#include "src/gpu/stream.h"
#include "src/nano/dims.h"
#include "src/nano/expert_cache.h"
#include "src/nano/moe_prompt.h"

namespace {

using namespace fp4;
using nano::kExpertCodes;
using nano::kExperts;
constexpr int kLayers = 4, kAll = kLayers * kExperts, kPieces = 64, kMaxRows = 2048, K = nano::kExpertsPerToken;

#define CU(x)                                                                                                    \
    do {                                                                                                         \
        if (const cudaError_t e_ = (x); e_ != cudaSuccess)                                                       \
            return std::printf("FAIL %s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)), 1;        \
    } while (0)

int run() {
    auto dev = gpu::start();
    if (!dev) return std::printf("FAIL %s\n", dev.error().message.c_str()), 1;
    auto stream = gpu::Stream::create();
    if (!stream) return std::printf("FAIL %s\n", stream.error().message.c_str()), 1;
    cudaStream_t s = stream->get();

    // the master: 64 pieces of codes with different bytes; expert x is piece (x * 37) % 64
    uint8_t* host = nullptr;
    CU(cudaHostAlloc(&host, kPieces * kExpertCodes, cudaHostAllocMapped | cudaHostAllocPortable));
    for (int p = 0; p < kPieces; ++p) {
        uint64_t v = 0x9E3779B97F4A7C15ull * static_cast<uint64_t>(p + 1);
        auto* w = reinterpret_cast<uint64_t*>(host + static_cast<size_t>(p) * kExpertCodes);
        for (size_t i = 0; i < kExpertCodes / 8; ++i) v ^= v << 13, v ^= v >> 7, v ^= v << 17, w[i] = v;
    }
    const auto piece = [](int x) { return x * 37 % kPieces; };
    const auto in_share = [](int x) { return x % 4 == 3; };
    uint8_t* share = nullptr;   // stands for the experts that live on the card (never read here)
    CU(cudaMalloc(&share, 256));
    uint8_t** table = nullptr;
    int32_t* ids = nullptr;
    void* grp = nullptr;
    CU(cudaMalloc(&table, kAll * sizeof(void*)));
    CU(cudaMalloc(&ids, kMaxRows * K * 4));
    CU(cudaMalloc(&grp, nano::k::moe_group_bytes(kMaxRows * K)));
    std::vector<uint8_t*> home(kAll);
    for (int x = 0; x < kAll; ++x) home[static_cast<size_t>(x)] = in_share(x) ? share : host + static_cast<size_t>(piece(x)) * kExpertCodes;

    std::mt19937 rng(60);
    int checks = 0;
    for (const int places : {24, 200, 1000}) {
        CU(cudaMemcpy(table, home.data(), home.size() * sizeof(void*), cudaMemcpyHostToDevice));
        void* tables = nullptr;
        uint8_t* mem = nullptr;
        CU(cudaMalloc(&tables, nano::k::expert_cache_table_bytes(kAll, places)));
        CU(cudaMalloc(&mem, static_cast<size_t>(places) * kExpertCodes));
        const nano::k::ExpertCache c = nano::k::expert_cache_view(tables, mem, kAll, places, table);
        CU(nano::k::expert_cache_reset(c, host, kPieces * kExpertCodes, s));

        std::vector<int32_t> place(kAll), owner(static_cast<size_t>(places)), owner0(static_cast<size_t>(places));
        std::vector<uint32_t> stamp(kAll), stamp0(kAll);
        std::vector<uint8_t*> tab(kAll);
        std::vector<uint8_t> got(kExpertCodes);
        nano::k::ExpertCacheState st{};
        auto read = [&]() -> int {
            CU(cudaStreamSynchronize(s));
            CU(cudaMemcpy(place.data(), c.place, place.size() * 4, cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(owner.data(), c.owner, owner.size() * 4, cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(stamp.data(), c.stamp, stamp.size() * 4, cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(tab.data(), c.ctab, tab.size() * sizeof(void*), cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(&st, c.state, sizeof st, cudaMemcpyDeviceToHost));
            return 0;
        };
        if (read()) return 1;

        unsigned long long n_used[2] = {}, n_brought[2] = {}, n_there[2] = {};
        const auto grp_v = nano::k::moe_group(grp, kMaxRows * K);
        std::vector<int32_t> pick(static_cast<size_t>(kMaxRows * K));
        const int looks = places == 24 ? 60 : 120;
        for (int look = 0; look < looks; ++look) {
            const int layer = look % kLayers, first = layer * kExperts;
            const bool prompt = look % 15 == 14;
            const int rows = prompt ? kMaxRows : look % 5 == 4 ? 80 : 1 + static_cast<int>(rng() % 8);
            // a row's ten different experts, the low numbers more often (a different order per layer)
            std::vector<char> in(kExperts, 0);
            for (int r = 0; r < rows; ++r) {
                std::vector<int> mine;
                while (static_cast<int>(mine.size()) < K) {
                    const double u = (rng() % 100000) / 100000.0;
                    const int e = (static_cast<int>(kExperts * u * u * (prompt ? 1.0 : u)) * 101 + 17 * layer) % kExperts;
                    if (std::find(mine.begin(), mine.end(), e) == mine.end()) mine.push_back(e), in[static_cast<size_t>(e)] = 1;
                }
                std::copy(mine.begin(), mine.end(), pick.begin() + static_cast<ptrdiff_t>(r) * K);
            }
            owner0 = owner, stamp0 = stamp;
            const std::vector<int32_t> place0 = place;
            CU(cudaMemcpyAsync(ids, pick.data(), static_cast<size_t>(rows) * K * 4, cudaMemcpyHostToDevice, s));
            CU(cudaStreamSynchronize(s));
            CU(nano::k::moe_group_build(ids, rows * K, grp_v, s));
            CU(nano::k::expert_cache_bring(c, grp_v, first, prompt, s));
            if (read()) return 1;
            const char* what = nullptr;
            int at = -1, miss = 0, hit = 0, brought = 0;
            auto bad = [&](const char* w, int x) {
                if (!what) what = w, at = x;
            };
            for (int e = 0; e < kExperts; ++e) {
                const int x = first + e;
                if (!in[static_cast<size_t>(e)]) continue;
                if (in_share(x)) {
                    if (place[static_cast<size_t>(x)] != -1 || tab[static_cast<size_t>(x)] != share) bad("an expert of the share was moved", x);
                    continue;
                }
                const bool was = place0[static_cast<size_t>(x)] >= 0;
                if (!prompt) {   // the use weighs 1, those before half as much every 448 looks (expert_cache.cu)
                    const double ahead = (static_cast<double>(stamp0[static_cast<size_t>(x)]) - static_cast<double>(st.now)) / 448.0;
                    const double want = static_cast<double>(st.now) + 448.0 * std::log2(1.0 + std::exp2(ahead));
                    if (std::abs(static_cast<double>(stamp[static_cast<size_t>(x)]) - want) > 1.5) bad("a use's stamp", x);
                } else if (stamp[static_cast<size_t>(x)] != (was || place[static_cast<size_t>(x)] < 0 ? stamp0[static_cast<size_t>(x)] : nano::k::kExpertCacheLow)) {
                    bad("a prompt chunk's stamp", x);
                }
                was ? ++hit : ++miss;
                const int p = place[static_cast<size_t>(x)];
                if (was && p != place0[static_cast<size_t>(x)]) bad("an expert in use lost its place", x);
                if (!was && p >= 0) ++brought;
                if (p >= 0 && (tab[static_cast<size_t>(x)] != mem + static_cast<size_t>(p) * kExpertCodes || owner[static_cast<size_t>(p)] != x)) bad("table, place and owner disagree", x);
                if (p < 0 && tab[static_cast<size_t>(x)] != home[static_cast<size_t>(x)]) bad("an expert without a place is not read at home", x);
                if (p >= 0 && (look % 6 == 0 || !was)) {   // the bytes behind the address
                    CU(cudaMemcpy(got.data(), tab[static_cast<size_t>(x)], kExpertCodes, cudaMemcpyDeviceToHost));
                    if (std::memcmp(got.data(), host + static_cast<size_t>(piece(x)) * kExpertCodes, kExpertCodes) != 0) bad("a copy's bytes differ", x);
                    ++checks;
                }
            }
            std::vector<char> seen(kAll, 0);
            uint32_t gone_last = 0, kept_first = 0xFFFFFFFFu;   // the latest stamp pushed out, the earliest kept
            constexpr uint32_t kLow = nano::k::kExpertCacheLow;
            bool gone_low = true, low_left = false, empty_left = false;
            for (int p = 0; p < places; ++p) {
                const size_t P = static_cast<size_t>(p);
                const int x = owner[P], x0 = owner0[P];
                if (x >= 0 && (seen[static_cast<size_t>(x)]++ || place[static_cast<size_t>(x)] != p)) bad("a place's owner has another place", x);
                if (x < 0) empty_left = true;
                const bool mine = x >= first && x < first + kExperts && in[static_cast<size_t>(x - first)];
                if (x != x0) {
                    if (x0 >= 0 && tab[static_cast<size_t>(x0)] != home[static_cast<size_t>(x0)]) bad("a pushed out expert is not read at home", x0);
                    const uint32_t u = x0 >= 0 ? stamp0[static_cast<size_t>(x0)] : kLow;
                    if (u != kLow) gone_low = false, gone_last = std::max(gone_last, u);
                } else if (!mine && x >= 0) {
                    const uint32_t u = stamp0[static_cast<size_t>(x)];
                    if (u == kLow) low_left = true;
                    else kept_first = std::min(kept_first, u);
                }
            }
            for (int x = 0; x < kAll; ++x)
                if (place[static_cast<size_t>(x)] < 0 && tab[static_cast<size_t>(x)] != home[static_cast<size_t>(x)]) bad("an expert without a place is not at home", x);
            if (miss > brought && brought + hit < places) bad("a place was left while an expert was read at home", -1);
            if (empty_left && brought < miss) bad("an empty place was left", -1);
            if (!gone_low && low_left) bad("a reply's expert went before a prompt chunk's", -1);
            if (!gone_low && kept_first != 0xFFFFFFFFu && gone_last > kept_first + 32) bad("a later stamp went before an earlier one", static_cast<int>(gone_last - kept_first));
            const int kind = prompt;
            n_used[kind] += static_cast<unsigned long long>(hit + miss), n_brought[kind] += static_cast<unsigned long long>(brought);
            n_there[kind] += static_cast<unsigned long long>(miss - brought);
            if (st.c.used[kind] != n_used[kind] || st.c.brought[kind] != n_brought[kind] || st.c.in_place[kind] != n_there[kind]) bad("the counts", -1);
            if (what)
                return std::printf("FAIL %d places, look %d (%s, %d rows; %d hits, %d missing, %d brought): %s (%d)\n", places, look,
                                   prompt ? "prompt" : "step", rows, hit, miss, brought, what, at), 1;
        }
        std::printf("%4d places: %d looks, %llu of %llu experts of steps brought (%llu read at home), %llu of %llu of prompt chunks (%llu)\n", places,
                    looks, n_brought[0], n_used[0], n_there[0], n_brought[1], n_used[1], n_there[1]);
        CU(cudaFree(mem));
        CU(cudaFree(tables));
    }

    // what a look and its copies cost: a step whose experts are all there, 1 to 280 missing
    {
        constexpr int P = 1000;
        CU(cudaMemcpy(table, home.data(), home.size() * sizeof(void*), cudaMemcpyHostToDevice));
        void* tables = nullptr;
        uint8_t* mem = nullptr;
        CU(cudaMalloc(&tables, nano::k::expert_cache_table_bytes(kAll, P)));
        CU(cudaMalloc(&mem, static_cast<size_t>(P) * kExpertCodes));
        const nano::k::ExpertCache c = nano::k::expert_cache_view(tables, mem, kAll, P, table);
        const auto grp_v = nano::k::moe_group(grp, kMaxRows * K);
        cudaEvent_t a = nullptr, b = nullptr;
        CU(cudaEventCreate(&a));
        CU(cudaEventCreate(&b));
        for (const int m : {0, 1, 10, 80, 280}) {
            std::vector<float> ms;
            for (int rep = 0; rep < 9; ++rep) {
                CU(cudaMemcpy(table, home.data(), home.size() * sizeof(void*), cudaMemcpyHostToDevice));
                CU(nano::k::expert_cache_reset(c, host, kPieces * kExpertCodes, s));
                std::vector<int32_t> pick;
                for (int e = 0; static_cast<int>(pick.size()) < (m ? m : 10); ++e)
                    if (!in_share(e)) pick.push_back(e);
                CU(cudaMemcpy(ids, pick.data(), pick.size() * 4, cudaMemcpyHostToDevice));
                CU(nano::k::moe_group_build(ids, static_cast<int>(pick.size()), grp_v, s));
                if (m == 0) CU(nano::k::expert_cache_bring(c, grp_v, 0, false, s));   // they are there then
                CU(cudaEventRecord(a, s));
                CU(nano::k::expert_cache_bring(c, grp_v, 0, false, s));
                CU(cudaEventRecord(b, s));
                CU(cudaStreamSynchronize(s));
                float t = 0;
                CU(cudaEventElapsedTime(&t, a, b));
                ms.push_back(t);
            }
            std::sort(ms.begin(), ms.end());
            const double us = ms[ms.size() / 2] * 1e3;
            std::printf("a look with %3d experts to bring: %7.1f us%s\n", m, us,
                        m ? std::format(" ({:.0f} GB/s)", static_cast<double>(m) * kExpertCodes / us / 1e3).c_str() : "");
        }
    }
    std::printf("PASS nano_expert_cache_test: %d copies compared byte for byte\n", checks);
    return 0;
}

}  // namespace

int main() { return run(); }
