// draft_depth.h - how many MTP drafts a round makes and how many of them it feeds (engine.cpp, EngineOptions::mtp_depth
// adaptive), up to the option's mtp. A row more in the verify step costs its own ten experts in every MoE layer: about a
// millisecond in Nano, about five in Flash, so a draft that is probably wrong is dropped instead of verified.
// Each draft comes with q, the head's softmax share of it. The rule keeps three things, all learnt from the rounds:
//   chance    of a draft to be kept once those before it were, by its q (16 bins, greedy and sampled apart)
//   cost      of a step, a + b rows, and of one more draft pass
//   rate      tokens per ms of the rounds so far, by the number of writing slots: what a ms is worth elsewhere
// A draft is fed while (chance that it and all before it are kept) >= rate x b, and another pass is made while what it
// can be expected to add over that is worth its time. The tokens do not depend on any of it: they are verified as ever.
// Host only, without the engine: tests/nano/draft_depth_test.cpp runs it on the CPU.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace fp4::nano {

class DraftDepth {
public:
    static constexpr int kBins = 16, kDepths = 8, kSlots = 32;

    // The costs before anything is measured: a step of R rows base + row x R ms, a draft pass `draft` ms.
    DraftDepth(double base, double row, double draft) : base0_(base), row0_(row), draft_(draft) {
        for (auto& c : ok_)
            for (int b = 0; b < kBins; ++b) c[static_cast<size_t>(b)] = kPrior * (0.05 + 0.9 * (b + 0.5) / kBins);
        for (auto& c : bad_)
            for (int b = 0; b < kBins; ++b) c[static_cast<size_t>(b)] = kPrior * (0.95 - 0.9 * (b + 0.5) / kBins);
        for (auto& h : hist_) h.fill(0.25);
        for (int n = 1; n <= kSlots; ++n) {   // a guess of 2 drafts fed and 1.2 of them kept, worth a few rounds
            tok_[static_cast<size_t>(n)] = 5 * 2.2 * n;
            ms_[static_cast<size_t>(n)] = 5 * (base + row * 3 * n + 2 * draft);
        }
    }

    double chance(bool sampled, float q) const {
        const size_t c = sampled, b = bin(q);
        return ok_[c][b] / (ok_[c][b] + bad_[c][b]);
    }
    double rate(int slots) const {
        const size_t n = static_cast<size_t>(std::clamp(slots, 1, kSlots));
        return tok_[n] / ms_[n];
    }
    // ms a row adds to a step: the measured slope, held to the first guess while the steps seen differ little in rows.
    double row_ms() const {
        if (w_ <= 0) return row0_;
        const double sxx = xx_ - x_ * x_ / w_, sxy = xy_ - x_ * y_ / w_;
        return std::clamp((sxy + kHold * row0_) / (sxx + kHold), 0.25 * row0_, 4 * row0_);
    }
    double step_ms(int rows) const { return w_ <= 0 ? base0_ + row0_ * rows : y_ / w_ + row_ms() * (rows - x_ / w_); }
    double draft_ms() const { return draft_; }

    // How many of a slot's `made` drafts with shares q to feed, with `slots` slots writing. *kept: the chance that all
    // fed ones are kept; *expect: the tokens the slot is expected to get.
    int feed(bool sampled, const float* q, int made, int slots, double* kept = nullptr, double* expect = nullptr) const {
        const double need = rate(slots) * row_ms();
        double c = 1, e = 1;
        int d = 0;
        for (; d < made; ++d) {
            const double next = c * chance(sampled, q[d]);
            if (next < need) break;
            c = next, e += c;
        }
        if (kept) *kept = c;
        if (expect) *expect = e;
        return d;
    }
    // Tokens that draft number `depth` (0-based, not made yet) of a slot is expected to add over the cost of its row,
    // when the ones before it are all fed and kept with chance c.
    double worth(bool sampled, int depth, double c, int slots) const {
        const auto& h = hist_[static_cast<size_t>(std::min(depth, kDepths - 1))];
        const double need = rate(slots) * row_ms();
        double v = 0, n = 0;
        for (int b = 0; b < kBins; ++b) {
            v += h[static_cast<size_t>(b)] * std::max(0.0, c * chance(sampled, (static_cast<float>(b) + 0.5f) / kBins) - need);
            n += h[static_cast<size_t>(b)];
        }
        return v / n;
    }
    // Whether another draft pass for all slots pays, `sum` being the slots' worth() together.
    bool more(double sum, int slots) const { return sum > rate(slots) * draft_; }

    // A draft was made at this depth with share q.
    void made(int depth, float q) {
        auto& h = hist_[static_cast<size_t>(std::min(depth, kDepths - 1))];
        for (double& x : h) x *= kFade;
        h[bin(q)] += 1;
    }
    // Whether the token chosen in the draft's place was the draft, the ones before it all kept. A draft that was made
    // and not fed counts too: the row before it has chosen its place's token.
    void seen(bool sampled, float q, bool same) {
        const size_t c = sampled, b = bin(q);
        const double f = 1 - 1 / kMemory;
        ok_[c][b] = ok_[c][b] * f + same;
        bad_[c][b] = bad_[c][b] * f + !same;
    }
    void draft_took(double ms) {
        if (ms > 0) draft_ += 0.1 * (std::min(ms, 4 * draft_) - draft_);
    }
    // A round of `slots` slots: `rows` rows verified in `step` ms, `round` ms in all, `tokens` written.
    void round(int slots, int rows, double step, double round, int tokens) {
        if (!(step > 0) || !(round > 0)) return;
        w_ *= kFade, x_ *= kFade, y_ *= kFade, xx_ *= kFade, xy_ *= kFade;
        w_ += 1, x_ += rows, y_ += step, xx_ += 1.0 * rows * rows, xy_ += step * rows;
        const size_t n = static_cast<size_t>(std::clamp(slots, 1, kSlots));
        tok_[n] = tok_[n] * kFade + tokens;
        ms_[n] = ms_[n] * kFade + round;
    }

private:
    static constexpr double kPrior = 3;      // rounds the first guess of a bin's chance is worth
    static constexpr double kMemory = 96;    // drafts a bin remembers
    static constexpr double kFade = 0.98;    // rounds: costs, rate, shares
    static constexpr double kHold = 5;       // rows^2: how firmly the slope holds to its first guess
    static size_t bin(float q) { return static_cast<size_t>(std::clamp(static_cast<int>(q * kBins), 0, kBins - 1)); }

    double base0_, row0_, draft_;
    std::array<std::array<double, kBins>, 2> ok_{}, bad_{};
    std::array<std::array<double, kBins>, kDepths> hist_{};
    std::array<double, kSlots + 1> tok_{}, ms_{};
    double w_ = 0, x_ = 0, y_ = 0, xx_ = 0, xy_ = 0;
};

}  // namespace fp4::nano
