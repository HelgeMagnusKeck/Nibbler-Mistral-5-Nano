// policy.h - the window rule of design A13 for the DFlash 2 drafts: the walk's share q_j of each draft is calibrated
// online into a survival chance (16 bins of q per class greedy / sampled, counted from every round's outcome), the
// round time T(W) is a measured table corrected by an online offset, and the number of rows maximises the expected
// tokens per millisecond E(w) / T(w). The same T serves the prompt-lookup drafts (lookup.h), so the source with the
// higher E/T wins a round.
#pragma once

#include <array>
#include <span>

namespace fp4::engine {

// T(W): ms of a decode round of W rows of one slot, with or without the drafter block. A fixed prior table (measured,
// README) plus one offset per form, an EWMA of (measured - prior) over the rounds of the request: the offset follows
// the context length and the machine's state, the table keeps the shape in W.
//
// Several slots (M8, Batch): set_slots(n) with n >= 2 switches to the table T(n, R) of rounds with n slots and R rows in
// all (measured, README; the drafter block for every slot), times one learnt factor per form (an EWMA of measured /
// prior over the rounds of any slot count: the machine's state scales every entry alike). With many slots a row costs
// 2-3x what it costs one slot (more experts in the union, more attention), which the one-slot table with an offset
// does not see. set_slots(1) (the default) is the one-slot rule above, unchanged.
//
// Wide copy rounds (core.h kMaxWide, one slot): a round of more than 32 rows costs the 32-row round (prior + its form's
// offset) plus the extra of its bucket (64 or 128 rows: a prior, measured, plus an offset learnt from the wide rounds
// alone), so the narrow forms' offsets never see a wide round.
class RoundCost {
public:
    double ms(int rows, bool drafter) const;
    void observe(int rows, bool drafter, double ms);
    static double prior(int rows, bool drafter);
    void set_slots(int n) { slots_ = n < 1 ? 1 : n; }
    int slots() const { return slots_; }
    // T(n, R) of rounds with n >= 2 slots (R >= n rows in all; n = 1: prior(R, drafter)).
    static double prior_slots(int n, int rows, bool drafter);

private:
    double offset_[2]{};
    int seen_[2]{};
    int slots_ = 1;
    double scale_[2] = {1.0, 1.0};
    int seen_multi_[2]{};
    double wide_off_[2]{};   // per wide bucket (64, 128)
    int wide_seen_[2]{};
};

// f_class(q): the chance that a DFlash draft is accepted given the one before it was, by the walk's share q.
class DraftCalibration {
public:
    static constexpr int kBins = 16;
    DraftCalibration();
    double survival(bool sampled, float q) const;
    // A round that offered `offered` drafts with shares q[0..offered-1] and kept `accepted`; `rejected`: draft
    // accepted + 1 was seen and refused (false when the round ended at a stop token or the budget).
    void update(bool sampled, std::span<const float> q, int offered, int accepted, bool rejected);

private:
    static int bin(float q);
    std::array<std::array<double, kBins>, 2> ok_{}, bad_{};
};

// The draft tree (README "Draft tree"): the chance that the target draws the selector's k-th runner-up for the first
// draft (k = 0: second candidate, 1: third), by that candidate's share of the walk's first softmax row. 16 bins per
// class and candidate, prior 0.8 x share worth 3 rounds, memory 96; learnt from every drafted round (the draw t_0 is
// known whether the leaves were offered or not).
class AltCalibration {
public:
    static constexpr int kBins = 16, kAlts = 2;
    AltCalibration();
    double chance(bool sampled, int k, float share) const;
    void update(bool sampled, int k, float share, bool drawn);

private:
    std::array<std::array<std::array<double, kBins>, kAlts>, 2> ok_{}, bad_{};
};

// The best tree: d DFlash drafts plus `*leaves` (0..max_leaves) leaves beside the first draft (only with d >= 1),
// maximising E / T(1 + d + leaves), E = 1 + sum_j prod_{i <= j} f(q_i) + sum_{k < leaves} a_k. Returns d.
int best_tree(const DraftCalibration& cal, const AltCalibration& alt, const RoundCost& cost, bool sampled,
              std::span<const float> q, std::span<const float> alt_q, int max_rows, int max_leaves, bool drafter,
              int* leaves, double* value);

// The best number of DFlash drafts to offer: maximises E(w) / T(w), E(w) = 1 + sum_{j < w} prod_{i <= j} f(q_i);
// returns the drafts (0 .. max_drafts) and their E/T in *value (tokens per ms).
int best_dflash(const DraftCalibration& cal, const RoundCost& cost, bool sampled, std::span<const float> q,
                int max_drafts, bool drafter, double* value);

// The same as a stopping rule, for speculative sampling (design A14 "rs"): there draft j is drawn from q_j, and the
// rule stays exact only if the decision to offer draft j does not depend on d_j itself. q_j (the row's largest share)
// depends on d_1..d_{j-1} only, so draft j is offered when, with q_1..q_j known and the chances after j extrapolated
// by f(q_j) per draft, some window that includes it beats stopping before it; the first refusal ends the window.
// *value: E/T of the result; *first: the best E/T judged from q_1 alone (for the choice between DFlash and lookup
// drafts, which must not depend on d_1 either).
int stop_dflash(const DraftCalibration& cal, const RoundCost& cost, bool sampled, std::span<const float> q,
                int max_drafts, bool drafter, double* value, double* first);

// Leaves for a window of `rows` rows (anchor + drafts) that expects e tokens: the number l (0..max_leaves, rows + l <=
// max_rows) maximising (e + sum_{k < l} chance_k) / T(rows + l). Speculative sampling uses it after stop_dflash: a leaf
// only gives a row to the token the rule draws anyway, so its choice may depend on d_1 (README "Speculative sampling").
int best_leaves(const AltCalibration& alt, const RoundCost& cost, bool sampled, double e, int rows,
                std::span<const float> alt_q, int max_leaves, int max_rows, bool drafter);

}  // namespace fp4::engine
