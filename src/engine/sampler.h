// sampler.h - the M1 token choice on the host from the head's top-k list (design A14 order: penalties, temperature,
// top-k, top-p, min-p, draw by inverse CDF with Philox4x32-10 keyed by (seed, position)). Greedy = the head's argmax.
// Limit of M1: candidates are the head's kTopK (20) largest logits, so top_k <= 0 or > 20 acts as 20, and penalties
// change only those candidates (the device sampler of M5 works on the full row).
#pragma once

#include <array>
#include <cstdint>
#include <span>

#include "src/engine/core.h"

namespace fp4::engine {

struct SamplerParams {
    float temperature = 1.0f, top_p = 0.95f, min_p = 0.0f;
    int32_t top_k = 20;
    uint64_t seed = 0;
    float presence = 0.0f, frequency = 0.0f, repetition = 1.0f;
    int32_t last_n = 64;
};

// Philox4x32-10 (Salmon et al. 2011, the Random123 definition), counter (c0, c1, c2, c3), key (k0, k1).
std::array<uint32_t, 4> philox4x32_10(std::array<uint32_t, 4> ctr, std::array<uint32_t, 2> key);

// u in [0, 1) for the token drawn at absolute `position` (A14: (x0 >> 8) * 2^-24).
float uniform_at(uint64_t seed, uint32_t position);

// The token for one row. history = the sequence's earlier tokens (prompt and written), for the penalties.
int32_t choose_token(const StepResult& r, const SamplerParams& p, std::span<const int32_t> history, uint32_t position);

// Philox known-answer vectors of Random123 (kat_vectors): true when they match.
bool philox_selftest();

}  // namespace fp4::engine
