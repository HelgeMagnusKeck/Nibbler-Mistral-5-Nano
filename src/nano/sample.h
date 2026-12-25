// sample.h - the token choice on the host from one f32 logits row over the whole vocabulary: penalties over the last
// last_n tokens, temperature, top-k, top-p, min-p (the order of the Qwen engine's sampler), then a draw from a
// counter-based generator keyed by (seed, position), so a request's tokens never depend on what ran before it.
// Also the log-probabilities the server's logprobs option asks for. Plain C++, no CUDA.
#pragma once

#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace fp4::nano {

struct SampleParams {
    float temperature = 1.0f, top_p = 0.95f, min_p = 0.0f;
    int32_t top_k = 20;        // <= 0: every token
    uint64_t seed = 0;
    float presence = 0.0f, frequency = 0.0f, repetition = 1.0f;
    int32_t last_n = 64;       // tokens of the history the penalties look at
    // How the token is drawn from the kept candidates; the same distribution both ways. false: one u per position walks
    // down their probabilities. true: every token has a noise of its own per (seed, position) and the largest log p + noise
    // wins (Gumbel). A draft head that adds the same noise to its own row (draft()) then meets the model's token more often.
    bool noise = false;
    bool penalized() const { return presence != 0.0f || frequency != 0.0f || repetition != 1.0f; }
};

class Sampler {
public:
    // The token for the row. temperature <= 0: the largest (penalised) logit, ties to the lower id. history: the
    // sequence's earlier tokens (prompt and written). position: the absolute position of the token drawn.
    int32_t choose(std::span<const float> logits, const SampleParams& p, std::span<const int32_t> history, uint32_t position);

    // The same choice from candidates found on the GPU (sample_dev.h): the row's maximum and every token that can be
    // drawn (any order). Exact for top_p = 1; for top_p < 1, sum_all is the row's sum over max - 40 T (top_k <= 0 only).
    // No penalties: a penalised row goes through choose().
    int32_t choose_from(std::span<const float> vals, std::span<const int32_t> ids, float max, double sum_all,
                        const SampleParams& p, uint32_t position);

    // The draft for `position` from a draft head's row over the tokens `ids` (empty: column = token), for p.noise: the
    // column whose log p, sharpened a little, plus the noise choose() will use there is the largest. *share: how sure, 0 .. 1.
    // Penalties are left out. The tokens written stay choose()'s own.
    int32_t draft(std::span<const float> row, std::span<const int32_t> ids, const SampleParams& p, uint32_t position, float* share);

    // The Gumbel noise of token `id` at (seed, position).
    static double gumbel(uint64_t seed, uint32_t position, int32_t id);

    // Natural log-probabilities from the raw row (before penalties and temperature): returns that of `id` and writes
    // the n_top most likely ids and theirs (most likely first, ties to the lower id).
    static float logprobs(std::span<const float> logits, int32_t id, int n_top, int32_t* top_ids, float* top_lp);

    // u in [0, 1) for (seed, position): splitmix64 of the pair, 53 bits.
    static double uniform(uint64_t seed, uint32_t position);

private:
    int32_t draw(float m, const SampleParams& p, uint32_t position, double sum_all);

    std::vector<float> l_;
    std::vector<std::pair<float, int32_t>> c_;
};

}  // namespace fp4::nano
