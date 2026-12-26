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
    bool penalized() const { return presence != 0.0f || frequency != 0.0f || repetition != 1.0f; }
};

// Sampled drafts (option mtp_sample, lever 18; README "Sampled drafts"): the distribution q one draft was drawn from.
// choose() and choose_from() given it keep the draft d with probability min(1, p(d) / q(d)), p what the row's token is
// drawn from, else draw the token from max(p - q, 0), normalised: the token is distributed as p, whatever q is. That
// needs q fixed before d was drawn, and nothing that decides whether d is offered may have seen d.
struct DraftQ {
    int64_t position = -1;       // the token's absolute position (-1: no draft drawn)
    int32_t token = -1, top = -1;   // d, and the head's first choice (what the draft would be without sampling)
    std::vector<std::pair<int32_t, double>> q;   // id, probability; ids ascending, the rest 0
    double at(int32_t id) const;
};

class Sampler {
public:
    // The token for the row. temperature <= 0: the largest (penalised) logit, ties to the lower id. history: the
    // sequence's earlier tokens (prompt and written). position: the absolute position of the token drawn. q (with
    // temperature > 0): the draft at that position was drawn from it (its token comes back if it is kept).
    int32_t choose(std::span<const float> logits, const SampleParams& p, std::span<const int32_t> history, uint32_t position,
                   const DraftQ* q = nullptr);

    // The same choice from candidates found on the GPU (sample_dev.h): the row's maximum and every token that can be
    // drawn (any order). Exact for top_p = 1; for top_p < 1, sum_all is the row's sum over max - 40 T (top_k <= 0 only).
    // No penalties: a penalised row goes through choose().
    int32_t choose_from(std::span<const float> vals, std::span<const int32_t> ids, float max, double sum_all,
                        const SampleParams& p, uint32_t position, const DraftQ* q = nullptr);

    // A draft for `position` from the draft head's candidates (its largest logit `max` and every token within
    // draft_rel(p) of it), drawn by p's temperature, top-k, top-p and min-p, a little sharper; q what it was drawn from.
    // depth: the draft's place in its window: a later window drafts the same position again, at a smaller depth and with
    // a draw of its own (what the engine did since may have seen the first one).
    int32_t draft(std::span<const float> vals, std::span<const int32_t> ids, float max, const SampleParams& p, uint32_t position, int depth, DraftQ& q);
    static float draft_rel(const SampleParams& p);

    // Natural log-probabilities from the raw row (before penalties and temperature): returns that of `id` and writes
    // the n_top most likely ids and theirs (most likely first, ties to the lower id).
    static float logprobs(std::span<const float> logits, int32_t id, int n_top, int32_t* top_ids, float* top_lp);

    // u in [0, 1) for (seed, position): splitmix64 of the pair, 53 bits.
    static double uniform(uint64_t seed, uint32_t position);

private:
    // c_ from raw logits to the weights the token is drawn by, most likely first: their number and sum
    size_t shape(float m, const SampleParams& p, double sum_all, double& tot);
    int32_t draw(float m, const SampleParams& p, uint32_t position, double sum_all, const DraftQ* q);

    std::vector<float> l_;
    std::vector<std::pair<float, int32_t>> c_;
};

}  // namespace fp4::nano
