// generate.cpp - one request on one Core slot: the prompt read (chunks or windows), decode rounds with DFlash 2 or
// prompt-lookup drafts chosen by the A13 rule.
#include "src/engine/generate.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace fp4::engine {
namespace {

// Prompts of more tokens than this go through the chunk path (design A16); shorter ones through 32-row windows.
constexpr int kChunkMin = kMaxWindow;
// A round whose lookup drafts are this long and this likely to hold skips the DFlash 2 block: if they hold, the next
// round continues the copy from the lookup; if not, it runs one row and the block (src/engine/README.md, measured).
constexpr int kSkipDrafterRows = 8;
constexpr double kSkipDrafterAcceptance = 0.8;
constexpr int32_t kThinkEnd = 248069;   // </think>
// Wide copy rounds (core.h kMaxWide): a lookup round that kept all of at least this many drafts makes the next 16+
// match a confirmed one (lookup.h WindowPolicy), the only class that may grow a round past 32 rows.
constexpr int kConfirmDrafts = 15;

}  // namespace

bool Generator::begin(std::span<const int32_t> prompt, const GenConfig& cfg, std::string* error) {
    cfg_ = cfg;
    cfg_.max_window = std::clamp(cfg_.max_window, 1, kMaxWindow);
    cfg_.prompt_window = std::clamp(cfg_.prompt_window, 1, kMaxWindow);
    if (cfg_.n_ctx <= 0 || cfg_.n_ctx > core_.max_context()) cfg_.n_ctx = core_.max_context();
    generated_ = rounds_ = 0;
    offered_ = accepted_ = pred_kept_ = 0;
    std::fill(std::begin(by_source_), std::end(by_source_), 0);
    policy_ = WindowPolicy();
    cost_ = RoundCost();
    calib_ = DraftCalibration();
    alt_cal_ = AltCalibration();
    tree_ = cfg_.tree;
    if (tree_ < 0) {
        const char* e = std::getenv("NIBBLER_TREE");
        tree_ = e && *e ? std::clamp(std::atoi(e), 0, 2) : 1;
    }
    dflash_ = cfg_.dflash && core_.has_drafter();
    int spec = cfg_.spec;
    if (spec < 0) {
        const char* e = std::getenv("NIBBLER_SPEC");
        spec = e && std::string_view(e) == "rs" ? 1 : 0;
    }
    rs_ = spec == 1 && dflash_ && cfg_.sampling.temperature > 0.0f;
    have_drafts_ = have_alt_ = false;
    wide_ = core_.wide_rows();
    confirmed_ = plan_confirmed_ = false;
    runs_.clear();
    run_age_ = 0;
    lookup_.clear();
    if (prompt.empty()) {
        if (error) *error = "empty prompt";
        return false;
    }
    if (static_cast<int>(prompt.size()) >= cfg_.n_ctx) {
        if (error) *error = "the prompt does not fit into the context";
        return false;
    }
    lookup_.push(prompt);
    // the prediction right after the prompt (README "Prediction field"); its copy in cfg_ is not needed again
    if (!cfg_.prediction.empty()) {
        lookup_.set_side(cfg_.prediction);
        std::vector<int32_t>().swap(cfg_.prediction);
    }
    anchor_ = prompt.back();
    in_think_ = cfg_.think.thinking;
    thought_ = run_n_ = 0;
    run_id_ = -1;
    forced_.clear();
    forced_at_ = 0;
    forced_round_ = false;
    think_stops_.clear();
    if (in_think_ && !cfg_.think.after.empty()) {
        think_stops_.push_back(kThinkEnd);
        think_stops_.insert(think_stops_.end(), cfg_.stop_ids.begin(), cfg_.stop_ids.end());
    }
    return true;
}

bool Generator::start(std::span<const int32_t> prompt, const GenConfig& cfg, const std::function<bool(int)>& progress,
                      std::string* error) {
    if (!begin(prompt, cfg, error)) return false;
    if (!core_.reset(slot_, error)) return false;
    const int body = static_cast<int>(prompt.size()) - 1;
    if (cfg_.prompt_chunks && core_.prompt_chunk() > 0 && body > kChunkMin) {
        if (!core_.prompt(slot_, prompt.first(static_cast<size_t>(body)), progress, error)) return false;
        return true;
    }
    WindowOut wo[1];
    for (int i = 0; i < body;) {
        const int n = std::min(cfg_.prompt_window, body - i);
        const WindowIn wi{slot_, prompt.subspan(static_cast<size_t>(i), static_cast<size_t>(n))};
        if (!core_.window(std::span(&wi, 1), Mode::prompt, wo, error)) return false;
        i += n;
        if (progress && !progress(i)) {
            if (error) error->clear();
            return false;
        }
    }
    return true;
}

Generator::Proposal Generator::propose(int max_rows, const RoundCost* cost_in) {
    Proposal p;
    const RoundCost& cost = cost_in ? *cost_in : cost_;
    const int pos0 = core_.position(slot_);
    // tokens this round may emit: max_tokens and the context end (the last emitted token sits at n_ctx - 1)
    int budget = cfg_.n_ctx - 1 - pos0;
    if (cfg_.max_tokens > 0) budget = std::min(budget, cfg_.max_tokens - generated_);
    p.budget = std::max(0, budget);
    match_ = PromptLookup::Match{};
    if (budget <= 0) return p;
    if (forced_pending() > 0) {   // ThinkControl: the engine's own ids go in as forced rows, no drafts
        p.forced = std::max(0, std::min({forced_pending(), kMaxWindow - 1, max_rows - 1, budget - 1}));
        p.drafter = dflash_ && p.forced == forced_pending();
        return p;
    }
    budget = std::min(budget, think_cap());   // inside the thinking the round ends where the engine may take over
    const int max_drafts = std::max(0, std::min({cfg_.max_window - 1, budget - 1, max_rows - 1}));
    const bool sampled = cfg_.sampling.temperature > 0.0f;
    // design A13: each source's best number of drafts and its expected tokens per ms; the higher one wins
    double v_flash = 0, v_look = 0;
    int d_flash = 0, d_look = 0;
    int l_flash = 0;
    if (dflash_ && have_drafts_) {
        const std::span<const float> q(drafts_q_, static_cast<size_t>(std::min(max_drafts, kDraftCount)));
        // the tree only for sampled requests: greedy (code) rarely takes a leaf under stage 2 (m5 -2 %)
        const bool tree = tree_ == 2 || (tree_ == 1 && sampled);
        const int max_leaves = tree && have_alt_ && budget >= 2 ? kMaxLeaves : 0;
        if (rs_) {   // a stopping rule: offering draft j must not depend on d_j (policy.h stop_dflash)
            double sel = 0;
            d_flash = stop_dflash(calib_, cost, sampled, q, max_drafts, true, &sel, &v_flash);
            // leaves after the drafts: they may depend on d_1, so they stay out of v_flash (the source choice)
            const int max_rows_t = std::min(cfg_.max_window, max_rows);
            if (d_flash >= 1 && max_leaves)
                l_flash = tree_ == 2 ? std::clamp(max_rows_t - 1 - d_flash, 0, max_leaves)
                                     : best_leaves(alt_cal_, cost, sampled, sel * cost.ms(1 + d_flash, true), 1 + d_flash,
                                                   std::span<const float>(alt_q_, kMaxLeaves), max_leaves, max_rows_t, true);
        } else if (max_leaves && tree_ == 2 && max_drafts >= 1) {   // tests: the drafts of the plain rule plus both leaves
            d_flash = std::max(1, best_dflash(calib_, cost, sampled, q, max_drafts, true, &v_flash));
            l_flash = std::clamp(std::min(cfg_.max_window, max_rows) - 1 - d_flash, 0, max_leaves);
        } else if (max_leaves) {
            d_flash = best_tree(calib_, alt_cal_, cost, sampled, q, std::span<const float>(alt_q_, kMaxLeaves),
                                std::min(cfg_.max_window, max_rows), max_leaves, true, &l_flash, &v_flash);
        } else {
            d_flash = best_dflash(calib_, cost, sampled, q, max_drafts, true, &v_flash);
        }
    }
    // wide copy rounds: lookup drafts may fill up to the wide rows (not when the request itself narrowed its rounds)
    const bool wide = wide_ > 0 && cfg_.wide && max_rows > kMaxWindow && cfg_.max_window >= kMaxWindow;
    const int max_look = wide ? std::max(0, std::min({std::min(max_rows, wide_) - 1, budget - 1})) : max_drafts;
    const bool confirmed = wide && confirmed_;
    if (cfg_.draft) {
        match_ = lookup_.find();
        // Only a confirmed copy may grow past 32 rows (README "Wide round policy"); the plain 16+ class once did too
        // (master 0a02a0a: right after an edit its learnt ~0.99 sent a 128-row round that kept 1-20 tokens).
        d_look = policy_.drafts(match_.length, std::min(match_.avail, max_drafts), cost, dflash_, &v_look, confirmed);
    }
    // (rs: v_flash is judged from q_1 alone, so the choice does not depend on d_1)
    if (d_flash > 0 && (d_look == 0 || v_flash >= v_look)) p.source = kSourceDflash, p.drafts = d_flash, p.leaves = l_flash;
    else if (d_look > 0) p.source = kSourceLookup, p.drafts = d_look;
    // the drafter block runs unless a long, reliable lookup copy makes its drafts unlikely to be wanted next round
    auto skip_drafter = [&] {
        return p.source == kSourceLookup && p.drafts + 1 >= kSkipDrafterRows &&
               policy_.acceptance(match_.length, confirmed) >= kSkipDrafterAcceptance;
    };
    p.drafter = dflash_ && !skip_drafter();
    // A confirmed copy that the 32-row rule takes with a full window: 64 or 128 rows when the copy's expected length
    // (CopyRuns: the age of this run, the runs this request has finished) saves time against 32-row rounds at the
    // learnt round costs.
    if (confirmed && p.source == kSourceLookup && p.drafts >= std::min(match_.avail, max_drafts) &&
        p.drafts >= kConfirmDrafts) {
        const int d_max = std::min(match_.avail, max_look);
        const int w = wide_rows(runs_, run_age_, d_max, std::min(max_rows, wide_), cost, p.drafter);
        if (w > kMaxWindow) {
            p.drafts = std::min(d_max, w - 1);
            p.drafter = dflash_ && !skip_drafter();
        }
    }
    p.confirmed = confirmed && p.source == kSourceLookup;
    stat_dstar_ = -1;
    if (p.source == kSourceDflash && core_.expert_stats() && !rs_) {   // measurement: offer every draft, log the rule's
        stat_dstar_ = p.drafts, p.drafts = std::min(max_drafts, kDraftCount), p.leaves = 0;
    }
    double c = 1.0;
    if (p.source == kSourceDflash) {
        for (int j = 0; j < p.drafts; ++j) c *= calib_.survival(sampled, drafts_q_[j]), p.chance[j] = c;
        for (int k = 0; k < kMaxLeaves && have_alt_ && (tree_ == 2 || (tree_ == 1 && sampled)); ++k) p.leaf_chance[k] = alt_cal_.chance(sampled, k, alt_q_[k]);
        p.leaves_always = tree_ == 2 && have_alt_;
    }
    else if (p.source == kSourceLookup) {
        const double a = policy_.acceptance(match_.length, confirmed);
        for (int j = 0; j < p.drafts; ++j) c *= a, p.chance[j] = c;
    }
    return p;
}

WindowIn Generator::plan(const Proposal& p, int drafts, int leaves) {
    plan_ = p;
    plan_drafts_ = std::clamp(drafts, 0, p.drafts);
    plan_leaves_ = 0;
    plan_confirmed_ = p.confirmed;
    plan_alt_ = have_drafts_ && have_alt_;
    rows_.assign(1, anchor_);
    forced_round_ = forced_pending() > 0;
    if (forced_round_) {   // ThinkControl: forced rows, every row kept (Core force_keep)
        plan_drafts_ = 0;
        const auto f = static_cast<ptrdiff_t>(std::clamp(p.forced, 0, forced_pending()));
        const auto at = forced_.begin() + static_cast<ptrdiff_t>(forced_at_);
        rows_.insert(rows_.end(), at, at + f);
        plan_.drafter = p.drafter && f == forced_pending();
    } else if (p.source == kSourceDflash) {
        rows_.insert(rows_.end(), drafts_, drafts_ + plan_drafts_);
        if (plan_drafts_ >= 1 && have_alt_)   // the tree: leaves beside the first draft
            plan_leaves_ = std::clamp(leaves < 0 ? p.leaves : leaves, 0, kMaxLeaves);
        // two leaves only if they differ (the selector's candidates are distinct ids; checked anyway)
        if (plan_leaves_ == 2 && alt_[1] == alt_[0]) plan_leaves_ = 1;
        for (int k = 0; k < plan_leaves_; ++k)
            if (alt_[k] < 0 || alt_[k] >= kVocab || alt_[k] == drafts_[0]) plan_leaves_ = k;
    }
    else if (p.source == kSourceLookup) {
        const std::span<const int32_t> from = lookup_.proposal(match_);
        rows_.insert(rows_.end(), from.begin(), from.begin() + plan_drafts_);
    }
    dp_ = cfg_.sampling;
    dp_.budget = std::min(p.budget, think_cap());
    dp_.stop_ids = in_think_ && !think_stops_.empty() ? std::span<const int32_t>(think_stops_) : cfg_.stop_ids;
    WindowIn wi{slot_, rows_, &dp_};
    wi.draft = plan_.drafter;
    if (rs_) {   // the drafter draws this slot's drafts from q; DFlash drafts of such a block are accepted by the rule
        wi.spec = kSpecDraw;
        if (!forced_round_ && p.source == kSourceDflash && plan_drafts_ > 0) wi.spec |= kSpecAccept;
    }
    wi.leaves = std::span<const int32_t>(alt_, static_cast<size_t>(plan_leaves_));
    if (forced_round_) wi.force_keep = static_cast<int>(rows_.size());
    return wi;
}

bool Generator::round(bool want_info, Round* out, std::string* error) {
    *out = Round{};
    const Proposal p = propose(wide_ > 0 ? wide_ : kMaxWindow, nullptr);
    if (p.budget <= 0) {
        if (error) *error = "nothing left to generate (max_tokens or context)";
        return false;
    }
    WindowIn wi = plan(p, p.drafts);
    wi.full_head = want_info;
    WindowOut wo[1];
    const auto t0 = std::chrono::steady_clock::now();
    if (!core_.window(std::span(&wi, 1), Mode::decode, wo, error)) return false;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return finish(wo[0], 0, ms, true, want_info, out, error);   // the leaves' rows follow the chain's
}

bool Generator::finish(const WindowOut& o, int row0, double ms, bool observe, bool want_info, Round* out,
                       std::string* error) {
    *out = Round{};
    out->ms = ms;
    const int d = plan_drafts_;
    const int source = d > 0 ? plan_.source : kSourceNone;
    const bool sampled = cfg_.sampling.temperature > 0.0f;
    const int W = static_cast<int>(rows_.size());
    if (forced_round_) {
        // every row kept, nothing emitted by the device: the forced ids, then the model's choice after the last one
        if (o.keep != W) {
            if (error) *error = "a forced round did not keep its rows";
            return false;
        }
        out->tokens.assign(rows_.begin() + 1, rows_.end());
        out->forced.assign(static_cast<size_t>(W - 1), 1);
        if (want_info) out->info.assign(static_cast<size_t>(W - 1), StepResult{});
        forced_at_ += static_cast<size_t>(W - 1);
        if (forced_pending() > 0) {
            take_forced(out, want_info);   // more to come: the model's choice gives way to the next forced id
        } else {
            const int32_t t = o.choice[W - 1];
            out->tokens.push_back(t);
            out->forced.push_back(0);
            if (want_info) {
                out->info.emplace_back();
                if (!core_.row_result(row0 + W - 1, &out->info.back(), error)) return false;
            }
            if (t == kEndOfTurn || t == kEndOfText || std::find(cfg_.stop_ids.begin(), cfg_.stop_ids.end(), t) != cfg_.stop_ids.end())
                out->finish = kFinishStop;
        }
    } else {
        if (o.emitted < 1 || o.keep != o.emitted) {
            if (error) *error = "the round emitted nothing";
            return false;
        }
        int e = o.emitted;
        out->finish = o.finish;
        // stop ids beyond the first kMaxStopIds: cut on the host (the state has committed past the cut, like a stop
        // string)
        const std::span<const int32_t> stops = dp_.stop_ids;
        if (stops.size() > static_cast<size_t>(kMaxStopIds))
            for (int j = 0; j < e; ++j)
                if (std::find(stops.begin() + kMaxStopIds, stops.end(), o.token[j]) != stops.end()) {
                    e = j + 1;
                    out->finish = kFinishStop;
                    break;
                }
        out->tokens.assign(o.token, o.token + e);
        if (want_info) {
            out->info.resize(static_cast<size_t>(e));
            for (int j = 0; j < e; ++j) {   // a kept leaf's row sits after the chain's rows
                const int row = j == 1 && o.taken ? row0 + W + o.taken - 1 : row0 + j;
                if (!core_.row_result(row, &out->info[static_cast<size_t>(j)], error)) return false;
            }
        }
        if (out->finish == kFinishLength && e < plan_.budget) out->finish = kFinishNone;   // the thinking's cap
        if (in_think_) think_tokens(out, want_info);
    }
    const int e = static_cast<int>(out->tokens.size());
    if (out->finish == kFinishNone && e >= plan_.budget) out->finish = kFinishLength;
    out->rows = W + plan_leaves_;
    out->drafts = d;
    out->leaves = plan_leaves_;
    out->taken = o.taken;
    out->accepted = forced_round_ ? 0 : o.keep - 1;
    out->match = match_.length;
    out->source = source;
    out->drafter = plan_.drafter;
    const bool rejected = o.finish == kFinishNone && out->accepted < d;
    if (observe) cost_.observe(out->rows, plan_.drafter, out->ms);
    if (const int32_t* xs = core_.expert_stats(); xs && stat_dstar_ >= 0 && source == kSourceDflash && row0 == 0) {
        static FILE* f = [] { return std::fopen(std::getenv("NIBBLER_TRIM_STATS"), "a"); }();
        if (f) {   // R dstar drafts accepted ms | c_1..c_d | q_1..q_d | per row, per layer 8 experts
            std::fprintf(f, "R %d %d %d %.4f |", stat_dstar_, d, o.taken ? 0 : out->accepted, out->ms);
            double c = 1.0;
            for (int j = 0; j < d; ++j) c *= calib_.survival(sampled, drafts_q_[j]), std::fprintf(f, " %.4f", c);
            std::fprintf(f, " |");
            for (int j = 0; j < d; ++j) std::fprintf(f, " %.4f", drafts_q_[j]);
            std::fprintf(f, " |");
            for (int r = 0; r < W; ++r)
                for (int l = 0; l < 40; ++l)
                    for (int k = 0; k < 8; ++k) std::fprintf(f, " %d", xs[(l * 32 + r) * 8 + k]);
            std::fprintf(f, "\n");
            std::fflush(f);
        }
    }
    if (source == kSourceLookup) policy_.update(match_.length, d, out->accepted, rejected, plan_confirmed_);
    if (source == kSourceLookup && match_.side) pred_kept_ += out->accepted;
    confirmed_ = source == kSourceLookup && d >= kConfirmDrafts && out->accepted == d;
    // the copy run (CopyRuns): its age grows with every full lookup round; a refused draft ends it
    if (confirmed_) run_age_ += e;
    else {
        if (run_age_ > 0 && source == kSourceLookup && rejected) runs_.observe(run_age_ + out->accepted);
        run_age_ = 0;
    }
    if (source == kSourceDflash)   // a kept leaf: the first draft was refused
        calib_.update(sampled, std::span<const float>(drafts_q_, kDraftCount), d, o.taken ? 0 : out->accepted,
                      rejected || o.taken);
    // the alternatives against the draw t_0, every drafted round (rs: only rounds that offered d_1, since there t_0
    // depends on whether d_1 was offered: a leaf's id is drawn only after d_1 was refused)
    if (plan_alt_ && !forced_round_ && o.emitted >= 1 && (!rs_ || (source == kSourceDflash && d >= 1)))
        for (int k = 0; k < kMaxLeaves; ++k) alt_cal_.update(sampled, k, alt_q_[k], o.token[0] == alt_[k]);
    // the drafter block drafted for the device's last choice: useless when a forced id took its place
    have_drafts_ = o.drafted && (out->forced.empty() || !out->forced.back());
    if (have_drafts_) {
        std::copy(o.draft, o.draft + kDraftCount, drafts_);
        std::copy(o.draft_q, o.draft_q + kDraftCount, drafts_q_);
        std::copy(o.alt, o.alt + kDraftAlt, alt_);
        std::copy(o.alt_q, o.alt_q + kDraftAlt, alt_q_);
    }
    have_alt_ = have_drafts_;
    lookup_.push(out->tokens);
    anchor_ = out->tokens.back();
    generated_ += e;
    ++rounds_;
    ++by_source_[source];
    offered_ += d;
    accepted_ += out->accepted;
    return true;
}

// ThinkControl (M8): tokens per round inside the thinking at most, so a wrap-up or close lands right after the token
// that calls for it (the budget's last thinking token, or the loop's limit if the run goes on).
int Generator::think_cap() const {
    if (!in_think_) return INT_MAX;
    int cap = INT_MAX;
    if (cfg_.think.budget > 0) cap = std::max(1, cfg_.think.budget - thought_);
    if (cfg_.think.loop_tokens > 0) cap = std::min(cap, std::max(1, cfg_.think.loop_tokens - run_n_));
    return cap;
}

void Generator::force(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    if (forced_at_ >= forced_.size()) forced_.clear(), forced_at_ = 0;
    forced_.insert(forced_.end(), a.begin(), a.end());
    forced_.insert(forced_.end(), b.begin(), b.end());
}

// Delivers the next forced id in place of the model's last choice (which is not delivered and not yet committed: it
// would have been the next round's anchor, so the forced id becomes that anchor).
void Generator::take_forced(Round* out, bool want_info) {
    if (out->forced.empty()) out->forced.assign(out->tokens.size(), 0);
    out->tokens.push_back(forced_[forced_at_++]);
    out->forced.push_back(1);
    if (want_info) out->info.emplace_back();
}

// The model's tokens of a round that began inside the thinking. The round's cap and the device stop at </think>
// (when `after` follows it) leave every trigger on the round's last token.
void Generator::think_tokens(Round* out, bool want_info) {
    const ThinkConfig& t = cfg_.think;
    std::vector<int32_t>& tok = out->tokens;
    const bool end_token = out->finish == kFinishStop && !t.close.empty() && (tok.back() == kEndOfTurn || tok.back() == kEndOfText);
    const size_t n = tok.size() - (end_token ? 1 : 0);
    for (size_t j = 0; j < n && in_think_; ++j) {
        const int32_t id = tok[j];
        if (id == kThinkEnd) {
            in_think_ = false;
            force({}, t.after);
            if (out->finish == kFinishStop && j + 1 == tok.size() &&
                std::find(cfg_.stop_ids.begin(), cfg_.stop_ids.end(), kThinkEnd) == cfg_.stop_ids.end())
                out->finish = kFinishNone;   // our own stop at </think>, for `after`
            break;
        }
        ++thought_;
        run_n_ = id == run_id_ ? run_n_ + 1 : 1;
        run_id_ = id;
        if (t.budget > 0 && thought_ >= t.budget) in_think_ = false, force(t.wrap, t.after);
        else if (t.loop_tokens > 0 && run_n_ >= t.loop_tokens) in_think_ = false, force(t.close, t.after);
    }
    if (end_token && in_think_) {   // the turn ended inside the thinking: `close` instead, and the model goes on
        tok.pop_back();
        if (want_info) out->info.pop_back();
        in_think_ = false;
        force(t.close, t.after);
        out->finish = kFinishNone;
        take_forced(out, want_info);
    }
}

}  // namespace fp4::engine
