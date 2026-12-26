// sample.cpp - the host sampler of sample.h. One pass over the row for the maximum, one to collect the candidates
// that can matter: a token below the maximum by more than 40 temperature units has probability under e^-40 relative
// to the top one, and all such tokens of the 262,144 together stay below 1e-12, far under the draw's resolution.
#include "src/nano/sample.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace fp4::nano {

namespace {

bool before(const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
    return a.first > b.first || (a.first == b.first && a.second < b.second);
}

// Sampled drafts: draws of their own beside the token's draw (the seed itself): the test of a draft, the token in place
// of a refused one, the draft's (one per depth). Independent of each other, so a draft tells nothing about its test.
uint64_t stream_seed(uint64_t seed, uint64_t stream) {
    uint64_t z = seed ^ (stream * 0xD6E8FEB86659FD93ull);
    z = (z ^ (z >> 32)) * 0xD6E8FEB86659FD93ull;
    z = (z ^ (z >> 32)) * 0xD6E8FEB86659FD93ull;
    return z ^ (z >> 32);
}
constexpr uint64_t kStreamTest = 1, kStreamRest = 2, kStreamDraft = 3;

// q = the head's row at the request's temperature / kDraftSharp, down to kDraftMinP of its largest. Measured on the rows
// of 2,548 positions of sampled text (README): sum min(p, q) is flat from 1.1 to 1.5 and from 0 to 0.05.
constexpr float kDraftSharp = 1.2f, kDraftMinP = 0.005f;

}  // namespace

double Sampler::uniform(uint64_t seed, uint32_t position) {
    uint64_t z = seed + 0x9E3779B97F4A7C15ull * (static_cast<uint64_t>(position) + 1);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

double DraftQ::at(int32_t id) const {
    const auto it = std::lower_bound(q.begin(), q.end(), id, [](const std::pair<int32_t, double>& a, int32_t b) { return a.first < b; });
    return it != q.end() && it->first == id ? it->second : 0.0;
}

int32_t Sampler::choose(std::span<const float> logits, const SampleParams& p, std::span<const int32_t> history, uint32_t position, const DraftQ* q) {
    const int V = static_cast<int>(logits.size());
    std::span<const float> l = logits;
    if (p.penalized() && !history.empty()) {
        l_.assign(logits.begin(), logits.end());
        const size_t n = std::min(history.size(), static_cast<size_t>(std::max(p.last_n, 0)));
        std::unordered_map<int32_t, int> count;
        for (size_t i = history.size() - n; i < history.size(); ++i) ++count[history[i]];
        for (const auto& [id, c] : count) {
            if (id < 0 || id >= V) continue;
            float& v = l_[static_cast<size_t>(id)];
            if (p.repetition != 1.0f) v = v > 0 ? v / p.repetition : v * p.repetition;
            v -= static_cast<float>(c) * p.frequency + p.presence;
        }
        l = l_;
    }
    int best = 0;
    for (int i = 1; i < V; ++i)
        if (l[static_cast<size_t>(i)] > l[static_cast<size_t>(best)]) best = i;
    if (p.temperature <= 0.0f) return best;
    const float m = l[static_cast<size_t>(best)], T = p.temperature, floor = m - 40.0f * T;
    c_.clear();
    for (int i = 0; i < V; ++i)
        if (l[static_cast<size_t>(i)] >= floor) c_.emplace_back(l[static_cast<size_t>(i)], i);
    return draw(m, p, position, -1.0, q);
}

int32_t Sampler::choose_from(std::span<const float> vals, std::span<const int32_t> ids, float max, double sum_all,
                             const SampleParams& p, uint32_t position, const DraftQ* q) {
    c_.clear();
    for (size_t i = 0; i < vals.size() && i < ids.size(); ++i) c_.emplace_back(vals[i], ids[i]);
    return draw(max, p, position, sum_all, q);
}

float Sampler::draft_rel(const SampleParams& p) {
    return p.temperature / kDraftSharp * (std::log(std::max(kDraftMinP, p.min_p)) - 1e-3f);
}

int32_t Sampler::draft(std::span<const float> vals, std::span<const int32_t> ids, float max, const SampleParams& p, uint32_t position, int depth, DraftQ& q) {
    c_.clear();
    for (size_t i = 0; i < vals.size() && i < ids.size(); ++i) c_.emplace_back(vals[i], ids[i]);
    SampleParams h = p;
    h.temperature = p.temperature / kDraftSharp;
    h.min_p = std::max(kDraftMinP, p.min_p);
    double tot = 0;
    const size_t keep = shape(max, h, -1.0, tot);
    q.position = position, q.top = c_[0].second, q.token = c_[keep - 1].second;
    q.q.clear();
    double u = uniform(stream_seed(p.seed, kStreamDraft + static_cast<uint64_t>(depth)), position) * tot;
    bool drawn = false;
    for (size_t i = 0; i < keep; ++i) {
        q.q.emplace_back(c_[i].second, c_[i].first / tot);
        u -= c_[i].first;
        if (!drawn && u < 0) q.token = c_[i].second, drawn = true;
    }
    std::sort(q.q.begin(), q.q.end());
    return q.token;
}

// c_ holds the candidates (raw logits, any order); m is the row's maximum.
size_t Sampler::shape(float m, const SampleParams& p, double sum_all, double& tot) {
    const float T = p.temperature;
    const size_t k = p.top_k > 0 ? std::min(c_.size(), static_cast<size_t>(p.top_k)) : c_.size();
    if (k < c_.size()) {
        std::nth_element(c_.begin(), c_.begin() + static_cast<ptrdiff_t>(k), c_.end(), before);
        c_.resize(k);
    }
    std::sort(c_.begin(), c_.end(), before);
    double sum = 0;
    for (auto& [v, id] : c_) sum += (v = static_cast<float>(std::exp(static_cast<double>(v - m) / T)));
    const double norm = sum_all >= 0 ? sum_all : sum;   // top-p: over every candidate the row had
    size_t keep = c_.size();
    if (p.top_p < 1.0f) {   // the shortest prefix whose mass reaches top_p
        double acc = 0;
        for (size_t i = 0; i < c_.size(); ++i) {
            acc += c_[i].first / norm;
            if (acc >= p.top_p) {
                keep = i + 1;
                break;
            }
        }
    }
    if (p.min_p > 0.0f)
        while (keep > 1 && c_[keep - 1].first < p.min_p * c_[0].first) --keep;
    tot = 0;
    for (size_t i = 0; i < keep; ++i) tot += c_[i].first;
    return keep;
}

int32_t Sampler::draw(float m, const SampleParams& p, uint32_t position, double sum_all, const DraftQ* q) {
    double tot = 0;
    const size_t keep = shape(m, p, sum_all, tot);
    if (q) {
        double pd = 0;
        for (size_t i = 0; i < keep; ++i)
            if (c_[i].second == q->token) pd = c_[i].first / tot;
        if (uniform(stream_seed(p.seed, kStreamTest), position) * q->at(q->token) < pd) return q->token;
        // refused, so p(d) < q(d) and d has nothing left: what p has over q, and it is not empty
        double left = 0;
        for (size_t i = 0; i < keep; ++i) left += std::max(0.0, c_[i].first / tot - q->at(c_[i].second));
        double v = uniform(stream_seed(p.seed, kStreamRest), position) * left;
        int32_t id = c_[0].second;
        for (size_t i = 0; i < keep; ++i) {
            const double r = c_[i].first / tot - q->at(c_[i].second);
            if (r <= 0) continue;
            id = c_[i].second;
            v -= r;
            if (v < 0) break;
        }
        return id;
    }
    double u = uniform(p.seed, position) * tot;
    for (size_t i = 0; i < keep; ++i) {
        u -= c_[i].first;
        if (u < 0) return c_[i].second;
    }
    return c_[keep - 1].second;
}

float Sampler::logprobs(std::span<const float> logits, int32_t id, int n_top, int32_t* top_ids, float* top_lp) {
    const int V = static_cast<int>(logits.size());
    float m = -INFINITY;
    for (float v : logits) m = std::max(m, v);
    double s = 0;
    for (float v : logits) s += std::exp(static_cast<double>(v - m));
    const double lse = m + std::log(s);
    // the n_top largest by insertion into a short sorted list
    std::pair<float, int32_t> top[32];
    int nt = 0;
    n_top = std::clamp(n_top, 0, 32);
    for (int i = 0; i < V && n_top > 0; ++i) {
        const std::pair<float, int32_t> e{logits[static_cast<size_t>(i)], i};
        if (nt == n_top && !before(e, top[nt - 1])) continue;
        int j = nt < n_top ? nt++ : nt - 1;
        while (j > 0 && before(e, top[j - 1])) top[j] = top[j - 1], --j;
        top[j] = e;
    }
    for (int i = 0; i < nt; ++i) {
        top_ids[i] = top[i].second;
        top_lp[i] = static_cast<float>(top[i].first - lse);
    }
    return id >= 0 && id < V ? static_cast<float>(logits[static_cast<size_t>(id)] - lse) : -INFINITY;
}

}  // namespace fp4::nano
