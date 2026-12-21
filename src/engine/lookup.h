// lookup.h - prompt-lookup drafting on the host (beside the DFlash 2 drafter; design A13 "lookup drafts"): the longest recent suffix match of the sequence (prompt + output) in its own earlier text proposes the
// tokens that followed it, and a small cost rule picks how many of them go into the next window.
#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

#include "src/engine/policy.h"

namespace fp4::engine {

class PromptLookup {
public:
    static constexpr int kMaxMatch = 64;      // suffix lengths are counted up to this
    static constexpr int kMaxTries = 4096;    // earlier occurrences of the last token looked at (newest first)

    void clear();
    void push(int32_t token);
    void push(std::span<const int32_t> tokens);
    std::span<const int32_t> tokens() const { return seq_; }
    // A side text (RequestSpec::prediction, src/engine/README.md "Prediction field"), set once right after the
    // prompt: its places count as newer than the prompt's and older than the tokens pushed after it, so the newest-first
    // walk reaches it before the prompt's many repeats of common tokens and ties go to it. A match never runs across its
    // ends and proposes only its own next tokens. It is not part of tokens(): the sequence stays prompt + written.
    void set_side(std::span<const int32_t> side);

    // The longest suffix of the sequence that also ends at an earlier position j (newest j on ties), and the tokens
    // that followed it there: seq[j + 1 .. n - 1] (avail of them; they may overlap the suffix itself), or with `side`,
    // side[j + 1 .. end].
    struct Match {
        int length = 0;    // 0: the last token never occurred before
        int start = 0;     // index of the first proposed token (in the side text when `side`)
        int avail = 0;
        bool side = false; // found in the side text
    };
    Match find() const;
    // The tokens a match proposes (avail of them).
    std::span<const int32_t> proposal(const Match& m) const {
        const std::vector<int32_t>& v = m.side ? side_ : seq_;
        return std::span<const int32_t>(v).subspan(static_cast<size_t>(m.start), static_cast<size_t>(m.avail));
    }

private:
    // Places are indices into seq_ (>= 0) or side places k coded as -2 - k; -1: none.
    std::vector<int32_t> seq_;
    std::vector<int32_t> prev_;                   // previous place with the same token, -1 if none
    std::vector<int32_t> side_;
    std::vector<int32_t> side_prev_;              // the same for the side text's places
    std::unordered_map<int32_t, int32_t> last_;   // token -> its newest place
};

// How many drafts to offer: maximise the expected tokens per millisecond of the round,
//   E(D) / T(1 + D),  E(D) = 1 + a + a^2 + .. + a^D,
// where a is the estimated chance that a draft is accepted given the one before it was (a geometric model, kept per
// class of match length: 1, 2, 3, 4-5, 6-8, 9-15, 16+ tokens, from a prior plus every round's outcome), and T(W) is
// the round cost of policy.h (measured table + online offset). D <= max_drafts.
// `confirmed` (wide copy rounds, core.h kMaxWide): a 16+ match right after a lookup round that kept all of its many
// drafts has a class of its own (the 8th): a copy that just held tends to go on much longer than the 16+ class's
// geometric rate says, and only that class lets a round grow past 32 rows.
class WindowPolicy {
public:
    static constexpr int kClasses = 8;
    static constexpr int kConfirmed = 7;
    WindowPolicy();
    static int length_class(int match_length, bool confirmed = false);
    // The best D and its E/T (tokens per ms) in *value; drafter: the round also runs the DFlash 2 block.
    int drafts(int match_length, int max_drafts, const RoundCost& cost, bool drafter, double* value = nullptr,
               bool confirmed = false) const;
    // A round that offered `offered` drafts of a match of `match_length` and kept `accepted` of them; `rejected`:
    // draft accepted + 1 was seen and refused (false when the round ended at a stop token or the budget).
    void update(int match_length, int offered, int accepted, bool rejected, bool confirmed = false);
    double acceptance(int match_length, bool confirmed = false) const;

private:
    std::array<double, kClasses> ok_{}, bad_{};
};

// Wide copy rounds (README "Wide copy rounds", "Wide round policy"): how long a confirmed copy goes on. A copy run is
// the tokens a request copies from its context in one piece: it starts with the first lookup round that keeps all of
// >= 15 drafts and ends at the first lookup round that refuses a draft (an edit). Copies are not geometric: they hold
// for tens to hundreds of tokens and the longer one has held, the longer it tends to go on. The survival
//   S(age, x) = P(run >= age + x | run >= age)
// mixes a prior (Pareto: (age + c) / (age + x + c), worth kPriorRuns runs, a little below the benchmark's copies) with
// the runs this request has finished so far.
class CopyRuns {
public:
    void clear() { n_ = 0; }
    void observe(int length);                     // a run that ended (its copied tokens)
    double survive(int age, int x) const;

private:
    static constexpr int kMax = 64;               // the newest runs kept
    int len_[kMax]{};
    int n_ = 0;                                   // runs seen (the newest kMax kept, ring)
};

// The rows of a confirmed lookup round (wide copy rounds): 32, 64 or 128 (<= wide), the one that saves the most time
// against 32-row rounds over the same span: a W-row round of D = min(W - 1, max_drafts) drafts costs T(W) and keeps
// the copy up to its break; the 32-row rounds that would copy the same tokens cost T(32) each, the m-th of them
// (m = 0, 1, ..) only if the copy reaches it: T(32) S(age, 32 m). Both kinds of round end at the same token, so what
// comes after is the same. T is the round cost (policy.h RoundCost: the learnt 32-row time plus the learnt extra of
// the wide bucket). Returns the rows (<= 32: no wide round) and the expected saving in ms in *saved.
int wide_rows(const CopyRuns& runs, int age, int max_drafts, int wide, const RoundCost& cost, bool drafter,
              double* saved = nullptr);

}  // namespace fp4::engine
