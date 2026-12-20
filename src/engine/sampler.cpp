// sampler.cpp - host sampling of M1 from the head's top-k list (see sampler.h).
#include "src/engine/sampler.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace fp4::engine {

std::array<uint32_t, 4> philox4x32_10(std::array<uint32_t, 4> c, std::array<uint32_t, 2> k) {
    constexpr uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u, W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
    for (int round = 0; round < 10; ++round) {
        if (round) k[0] += W0, k[1] += W1;
        const uint64_t p0 = static_cast<uint64_t>(M0) * c[0], p1 = static_cast<uint64_t>(M1) * c[2];
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32), lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32), lo1 = static_cast<uint32_t>(p1);
        c = {hi1 ^ c[1] ^ k[0], lo1, hi0 ^ c[3] ^ k[1], lo0};
    }
    return c;
}

bool philox_selftest() {
    // Random123 kat_vectors, philox4x32 10 rounds
    const auto a = philox4x32_10({0, 0, 0, 0}, {0, 0});
    const auto b = philox4x32_10({0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu}, {0xffffffffu, 0xffffffffu});
    const auto c = philox4x32_10({0x243f6a88u, 0x85a308d3u, 0x13198a2eu, 0x03707344u}, {0xa4093822u, 0x299f31d0u});
    return a == std::array<uint32_t, 4>{0x6627e8d5u, 0xe169c58du, 0xbc57ac4cu, 0x9b00dbd8u} &&
           b == std::array<uint32_t, 4>{0x408f276du, 0x41c83b0eu, 0xa20bc7c6u, 0x6d5451fdu} &&
           c == std::array<uint32_t, 4>{0xd16cfe09u, 0x94fdccebu, 0x5001e420u, 0x24126ea1u};
}

float uniform_at(uint64_t seed, uint32_t position) {
    const auto x = philox4x32_10({position, 0, 0, 0}, {static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32)});
    return static_cast<float>(x[0] >> 8) * (1.0f / 16777216.0f);
}

int32_t choose_token(const StepResult& r, const SamplerParams& p, std::span<const int32_t> history, uint32_t position) {
    struct Cand {
        int32_t id;
        float z;
    };
    Cand c[kTopK];
    for (int i = 0; i < kTopK; ++i) c[i] = {r.top_id[i], r.top_logit[i]};
    const bool penal = p.presence != 0.0f || p.frequency != 0.0f || p.repetition != 1.0f;
    if (penal && p.last_n != 0) {
        std::unordered_map<int32_t, int> count;
        const size_t n = p.last_n < 0 ? history.size() : std::min(history.size(), static_cast<size_t>(p.last_n));
        for (size_t i = history.size() - n; i < history.size(); ++i) ++count[history[i]];
        for (Cand& x : c) {
            const auto it = count.find(x.id);
            if (it == count.end()) continue;
            if (p.repetition != 1.0f) x.z = x.z > 0 ? x.z / p.repetition : x.z * p.repetition;
            x.z -= p.frequency * static_cast<float>(it->second) + p.presence;
        }
        std::stable_sort(c, c + kTopK, [](const Cand& a, const Cand& b) { return a.z > b.z || (a.z == b.z && a.id < b.id); });
    }
    if (p.temperature <= 0.0f) return penal ? c[0].id : r.argmax;
    const int k = p.top_k <= 0 || p.top_k > kTopK ? kTopK : p.top_k;
    float pr[kTopK];
    float total = 0.0f;
    for (int i = 0; i < k; ++i) pr[i] = std::exp((c[i].z - c[0].z) / p.temperature), total += pr[i];
    int keep = k;
    if (p.top_p < 1.0f) {   // smallest prefix whose sum reaches p
        float cum = 0.0f;
        for (int i = 0; i < k; ++i) {
            cum += pr[i];
            if (cum >= p.top_p * total) {
                keep = i + 1;
                break;
            }
        }
    }
    if (p.min_p > 0.0f)
        for (int i = 1; i < keep; ++i)
            if (pr[i] < p.min_p * pr[0]) {
                keep = i;
                break;
            }
    float sum = 0.0f;
    for (int i = 0; i < keep; ++i) sum += pr[i];
    const float u = uniform_at(p.seed, position) * sum;
    float cum = 0.0f;
    for (int i = 0; i < keep; ++i) {
        cum += pr[i];
        if (u < cum) return c[i].id;
    }
    return c[keep - 1].id;
}

}  // namespace fp4::engine
