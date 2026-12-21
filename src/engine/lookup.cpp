// lookup.cpp - prompt-lookup drafting and the window rule (see lookup.h).
#include "src/engine/lookup.h"

#include <algorithm>

#include "src/engine/core.h"

namespace fp4::engine {

void PromptLookup::clear() {
    seq_.clear();
    prev_.clear();
    side_.clear();
    side_prev_.clear();
    last_.clear();
}

void PromptLookup::set_side(std::span<const int32_t> side) {
    side_.assign(side.begin(), side.end());
    side_prev_.resize(side_.size());
    for (size_t k = 0; k < side_.size(); ++k) {
        const auto it = last_.find(side_[k]);
        side_prev_[k] = it == last_.end() ? -1 : it->second;
        last_[side_[k]] = -2 - static_cast<int32_t>(k);
    }
}

void PromptLookup::push(int32_t token) {
    const auto it = last_.find(token);
    prev_.push_back(it == last_.end() ? -1 : it->second);
    last_[token] = static_cast<int32_t>(seq_.size());
    seq_.push_back(token);
}

void PromptLookup::push(std::span<const int32_t> tokens) {
    for (int32_t t : tokens) push(t);
}

PromptLookup::Match PromptLookup::find() const {
    Match best;
    const int n = static_cast<int>(seq_.size());
    if (n < 1) return best;
    const int32_t* s = seq_.data();
    const int32_t* side = side_.data();
    const int sn = static_cast<int>(side_.size());
    int tries = 0;
    for (int32_t p = prev_[static_cast<size_t>(n) - 1]; p != -1 && tries < kMaxTries; ++tries) {
        int len = 1;   // the token at p equals s[n - 1]
        if (p >= 0) {
            const int j = p;
            while (len < kMaxMatch && j - len >= 0 && s[j - len] == s[n - 1 - len]) ++len;
            if (len > best.length) {
                best = {len, j + 1, n - 1 - j, false};
                if (len == kMaxMatch) break;
            }
            p = prev_[static_cast<size_t>(j)];
        } else {   // a place in the side text: the match stays inside it, and its last token proposes nothing
            const int k = -2 - p;
            while (len < kMaxMatch && k - len >= 0 && n - 1 - len >= 0 && side[k - len] == s[n - 1 - len]) ++len;
            if (k + 1 < sn && len > best.length) {
                best = {len, k + 1, sn - 1 - k, true};
                if (len == kMaxMatch) break;
            }
            p = side_prev_[static_cast<size_t>(k)];
        }
    }
    return best;
}

// ------------------------------------------------------------------------------------------------ window rule

namespace {

// Prior acceptance per class (match length 1, 2, 3, 4-5, 6-8, 9-15, 16+) and its weight in rounds' worth of drafts.
// 16+ is optimistic on purpose (0.95, was 0.90): at 0.90 a 31-draft lookup window never beat an 8-row DFlash round
// that keeps all 7 drafts, so a verbatim copy was never tried and the class never learnt its real rate (near 1); a
// wrong try costs one round and the class learns from it (README "Draft source choice").
// The confirmed class (lookup.h): 0.99, so the first wide round after a held copy is tried; it learns from there.
constexpr double kPrior[WindowPolicy::kClasses] = {0.20, 0.35, 0.50, 0.60, 0.70, 0.80, 0.95, 0.99};
constexpr double kPriorWeight = 4.0;
constexpr double kMemory = 64.0;   // counts are scaled down beyond this many observations (recent rounds weigh more)

}  // namespace

WindowPolicy::WindowPolicy() {
    for (int c = 0; c < kClasses; ++c) ok_[c] = kPrior[c] * kPriorWeight, bad_[c] = (1.0 - kPrior[c]) * kPriorWeight;
}

int WindowPolicy::length_class(int L, bool confirmed) {
    if (confirmed && L >= 16) return kConfirmed;
    return L <= 3 ? std::max(L, 1) - 1 : L <= 5 ? 3 : L <= 8 ? 4 : L <= 15 ? 5 : 6;
}

double WindowPolicy::acceptance(int L, bool confirmed) const {
    const int c = length_class(L, confirmed);
    return ok_[c] / (ok_[c] + bad_[c]);
}

int WindowPolicy::drafts(int L, int max_drafts, const RoundCost& cost, bool drafter, double* value, bool confirmed) const {
    double best = 1.0 / cost.ms(1, drafter);
    int best_d = 0;
    if (L > 0 && max_drafts > 0) {
        const double a = acceptance(L, confirmed);
        double e = 1.0, term = 1.0;
        for (int d = 1; d <= max_drafts; ++d) {
            term *= a;
            e += term;
            const double v = e / cost.ms(1 + d, drafter);
            if (v > best) best = v, best_d = d;
        }
    }
    if (value) *value = best;
    return best_d;
}

void WindowPolicy::update(int L, int offered, int accepted, bool rejected, bool confirmed) {
    if (offered <= 0) return;
    const int c = length_class(L, confirmed);
    ok_[c] += accepted;
    bad_[c] += rejected ? 1.0 : 0.0;
    const double total = ok_[c] + bad_[c];
    if (total > kMemory) ok_[c] *= kMemory / total, bad_[c] *= kMemory / total;
}

// ------------------------------------------------------------------------------------------------ copy runs

namespace {
// Prior of the copy survival (README "Wide round policy"): Pareto with c = 16 tokens, worth 2 runs. At age 32 it says
// P(31 more) 0.61, P(63 more) 0.43; the 15 writing requests of the app benchmark (2026-12-17, 32 finished runs) show
// 0.65 / 0.46 there, 0.85 / 0.69 at age 128-256.
constexpr double kRunC = 16.0;
constexpr double kPriorRuns = 2.0;
}  // namespace

void CopyRuns::observe(int length) {
    if (length <= 0) return;
    len_[n_ % kMax] = length;
    ++n_;
}

double CopyRuns::survive(int age, int x) const {
    if (x <= 0) return 1.0;
    double num = kPriorRuns * (age + kRunC) / (age + x + kRunC), den = kPriorRuns;
    for (int i = 0, m = n_ < kMax ? n_ : kMax; i < m; ++i)
        if (len_[i] >= age) {
            den += 1.0;
            if (len_[i] >= age + x) num += 1.0;
        }
    return num / den;
}

int wide_rows(const CopyRuns& runs, int age, int max_drafts, int wide, const RoundCost& cost, bool drafter, double* saved) {
    int best_w = kMaxWindow;
    double best = 0.0;
    for (int w : {64, 128}) {
        if (w > wide) break;
        const int d = std::min(w - 1, max_drafts);
        if (d + 1 <= kMaxWindow) break;   // too few drafts to fill more than a narrow round
        // the 32-row rounds over the same span: round m starts at draft 32 m (it exists if the copy gets there)
        double narrow = 0.0;
        for (int m = 0; 32 * m <= d; ++m) narrow += cost.ms(kMaxWindow, drafter) * runs.survive(age, 32 * m);
        const double s = narrow - cost.ms(d + 1, drafter);
        if (s > best) best = s, best_w = w;
    }
    if (saved) *saved = best;
    return best_w;
}

}  // namespace fp4::engine
