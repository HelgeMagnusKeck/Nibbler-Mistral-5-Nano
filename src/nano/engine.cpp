// engine.cpp - the Nano engine of engine.h: N slots, a scheduler on the launch thread. Each round reads one prompt
// chunk of one slot that is reading (round robin) and runs one decode step for every slot that is writing (one row
// each, forward.h: every row has the bits it has alone, so a request's tokens do not depend on the others); with
// mtp, the step is a draft + a verifying window of mtp + 1 rows per slot + accept; with copy, a slot whose text ends
// with tokens it held before verifies the tokens that followed them there instead (CopyIndex, a window of its own
// width per slot). The conversation cache keeps each
// slot's fed tokens after its request (engine.h) and starts a new request where its prompt leaves them. ThinkControl:
// the engine ends the thinking itself, its own ids fed as the slot's next rows (as drafts with mtp), so the request
// never stops for a second pass that would read the whole conversation again. Every
// CUDA call and every Sink call is made on the launch thread; submit, cancel and status only touch the queue and the
// snapshot under their mutexes.
#include "src/nano/engine.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <format>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>
#include <thread>
#include <unordered_map>

#include "src/gpu/gpu.h"
#include "src/gpu/stream.h"
#include "src/nano/forward.h"
#include "src/nano/sample.h"
#include "src/nano/sample_dev.h"
#include "src/nano/slot_pick.h"
#include "src/nano/weights.h"
#include "src/text/tokenizer.h"

namespace fp4::nano {

namespace {

using Clock = std::chrono::steady_clock;
namespace tk = text::tekken;
double ms_between(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

// Copy drafts: the text so far (prompt and written tokens) and, per 3-gram, where it ended before. find() takes the
// latest earlier place whose tokens before it match the end of the text the furthest back (up to kMaxMatch); the
// tokens that followed it are the proposal (where they reach the end of the text, they go on with the period of the
// repeat).
class CopyIndex {
public:
    static constexpr int kGram = 3;        // a match is at least the last 3 tokens
    static constexpr int kMaxMatch = 64;   // matches are compared this far back
    static constexpr int kTries = 256;     // earlier places looked at, newest first

    void clear() {
        seq_.clear(), prev_.clear(), last_.clear();
    }
    void push(int32_t t) {
        const int32_t i = static_cast<int32_t>(seq_.size());
        seq_.push_back(t);
        int32_t before = -1;
        if (i >= kGram - 1) {
            auto [it, fresh] = last_.try_emplace(key(i), i);
            if (!fresh) before = it->second, it->second = i;
        }
        prev_.push_back(before);
    }
    struct Match {
        int length = 0;   // 0: none
        int end = -1;     // the earlier place's last token
    };
    Match find() const {
        Match m;
        const int n = static_cast<int>(seq_.size());
        if (n < kGram) return m;
        int tries = kTries;
        for (int j = prev_[static_cast<size_t>(n - 1)]; j >= 0 && tries > 0; j = prev_[static_cast<size_t>(j)], --tries) {
            int L = kGram;   // the 3-gram key is exact
            while (L < kMaxMatch && j - L >= 0 && seq_[static_cast<size_t>(j - L)] == seq_[static_cast<size_t>(n - 1 - L)]) ++L;
            if (L > m.length) m.length = L, m.end = j;
            if (L >= kMaxMatch) break;
        }
        return m;
    }
    // The k tokens after m.end into out.
    void propose(const Match& m, int k, int32_t* out) const {
        const int n = static_cast<int>(seq_.size()), period = n - 1 - m.end;
        for (int q = 0; q < k; ++q) {
            int idx = m.end + 1 + q;
            while (idx >= n) idx -= period;
            out[q] = seq_[static_cast<size_t>(idx)];
        }
    }

private:
    uint64_t key(int32_t i) const {   // token ids are below 2^18 (Nano's vocabulary): the key holds all three exactly
        return (static_cast<uint64_t>(static_cast<uint32_t>(seq_[static_cast<size_t>(i - 2)])) << 40) ^
               (static_cast<uint64_t>(static_cast<uint32_t>(seq_[static_cast<size_t>(i - 1)])) << 20) ^ static_cast<uint32_t>(seq_[static_cast<size_t>(i)]);
    }
    std::vector<int32_t> seq_, prev_;
    std::unordered_map<uint64_t, int32_t> last_;
};

// Copy window widths are powers of two (few step shapes, so few decode graphs). The width is chosen by cost
// (choose_widths): the tokens a window is expected to keep (the slot's copy acceptance, per draft) against the round
// time its rows add (a running table of round time by the step's total rows), the width (or the MTP window) with the
// most tokens per ms of the whole round wins. NIBBLER_NANO_COPY_RULE=double: the earlier rule (the first window of a
// copy takes kCopyStart drafts, a window kept whole doubles the next one up to the option's copy, any refused draft
// goes back to kCopyStart), to compare.
constexpr int kCopyStart = 4;
constexpr int kChunkShort = 4096, kChunkLong = 8192;   // prompt_chunk 0 (auto): the long one where it fits
// prompt_chunk 0: the long chunk is kept if it fits with this context (or the one asked for, when smaller); a larger
// context asked for is then fitted with the long chunk's work memory counted
constexpr int kChunkLongCtx = 131072;
constexpr int kCopyMin = 2;
constexpr double kCopyDecay = 0.97;    // copy acceptance: earlier rounds' counts fade by this per copy round
constexpr int kCopyBuckets = 5;        // copy acceptance by match length: < 8, < 16, < 32, < 64, 64 (CopyIndex::kMaxMatch)
int copy_bucket(int match) { return match < 8 ? 0 : match < 16 ? 1 : match < 32 ? 2 : match < 64 ? 3 : 4; }
constexpr double kRowPriorMs = 1.0;    // round time per extra row where the table has no measurement yet
constexpr double kBasePriorMs = 20.0;  // round time of a step never measured (no table entry at all)

// Round time (draft + step + choices) by the step's total rows, as measured (an average that follows drift); rows not
// measured yet are interpolated between measured neighbours, beyond them extended by kRowPriorMs per row.
class RoundCost {
public:
    void add(int rows, double ms) {
        if (rows < 1 || rows >= kN || !(ms > 0)) return;
        double& m = ms_[static_cast<size_t>(rows)];
        m = n_[static_cast<size_t>(rows)]++ == 0 ? ms : 0.8 * m + 0.2 * ms;
    }
    double at(int rows) const {
        rows = std::clamp(rows, 1, kN - 1);
        if (n_[static_cast<size_t>(rows)] > 0) return ms_[static_cast<size_t>(rows)];
        int lo = rows - 1, hi = rows + 1;
        while (lo >= 1 && n_[static_cast<size_t>(lo)] == 0) --lo;
        while (hi < kN && n_[static_cast<size_t>(hi)] == 0) ++hi;
        const bool has_lo = lo >= 1, has_hi = hi < kN;
        if (has_lo && has_hi) {
            const double a = ms_[static_cast<size_t>(lo)], b = ms_[static_cast<size_t>(hi)];
            return a + (b - a) * (rows - lo) / (hi - lo);
        }
        if (has_lo) return ms_[static_cast<size_t>(lo)] + kRowPriorMs * (rows - lo);
        if (has_hi) return std::max(1.0, ms_[static_cast<size_t>(hi)] - kRowPriorMs * (hi - rows));
        return kBasePriorMs + kRowPriorMs * rows;
    }

private:
    static constexpr int kN = kCandMaxRows + 1;
    std::array<double, kN> ms_{};
    std::array<int, kN> n_{};
};

// Tokens a window of d drafts is expected to give, each draft kept with probability p once those before it were:
// 1 + p + p^2 + .. + p^d.
double window_tokens(double p, int d) {
    double t = 1, q = 1;
    for (int k = 0; k < d; ++k) q *= p, t += q;
    return t;
}

// A picture's row j as an id: at or above the vocabulary, from the span's key (the server's hash of the picture's
// bytes and grid) and j, so the conversation cache matches a prompt's pictures as it matches its text.
int32_t picture_key(uint64_t key, int64_t j) {
    uint64_t h = key ^ (static_cast<uint64_t>(j) + 1) * 0x9E3779B97F4A7C15ull;
    h ^= h >> 31;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 29;
    return static_cast<int32_t>(0x40000000u | static_cast<uint32_t>(h & 0x3FFFFFFFu));
}
inline int32_t as_token(int32_t id) { return id >= kVocab || id < 0 ? text::tekken::kImg : id; }

struct Job {
    SlotId id = 0;
    std::vector<int32_t> ids;     // picture rows as picture_key()s
    std::vector<MediaRows> media;                 // the server's rows (their owners keep them alive)
    std::vector<const uint16_t*> rows;            // per prompt position: its picture row, or null (empty: no pictures)
    SampleParams sp;
    int32_t max_tokens = 0;
    std::vector<int32_t> stop_ids;
    int32_t top_logprobs = -1;
    Sink* sink = nullptr;
    std::string salt;   // cache_salt: shares cached tokens only with the same salt
    bool cache = true;  // cache_prompt: false reads cold, keeps no snapshots and leaves nothing cached in its slot
    std::vector<int32_t> prediction;   // RequestSpec::prediction: a copy source after the prompt (option copy)
    // ThinkControl (engine_api.h), copied at submit; think false: the server ends the thinking itself
    bool think = false;
    int32_t budget = 0, loop_tokens = 0;
    std::vector<int32_t> wrap, close, after;
    std::atomic<bool> cancel{false};
    Clock::time_point submitted;
};

// A request in a slot, as the launch thread sees it.
struct Slot {
    std::shared_ptr<Job> job;   // null: free
    SlotState state = SlotState::idle;
    int32_t prefill_done = 0, generated = 0;
    int32_t reused = 0;             // prompt tokens taken from the conversation cache
    // snap_stride: stride points lie every snap_stride tokens after the last cut (where the read started, or the fork
    // point); fork: where the prompt leaves the slot's cached tokens, a snapshot point of its own (-1: none)
    int32_t cut = 0, fork = -1;
    bool reading = false;           // a prompt chunk has run (read_start is set)
    double ttft_ms = -1, prompt_ms = -1, read_ms = 0;
    Clock::time_point read_start, decode_start;
    std::vector<int32_t> history;   // prompt and written tokens (penalties)
    int32_t next = 0;               // writing: the token the next step feeds
    bool device_greedy = false;     // greedy without penalties: the device argmax
    int32_t rounds = 0;             // decode rounds (tokens per round = generated / rounds with mtp)
    int64_t drafted = 0, accepted = 0;   // MTP drafts fed and kept (the API's draft_n / draft_n_accepted)
    // copy drafts (option copy): the text so far, the next copy window's width, counts for the trace
    CopyIndex copy;
    int copy_width = kCopyStart;                // NIBBLER_NANO_COPY_RULE=double: the next window's width
    int copy_match = 0;                          // the proposal's match length (tests' oracle: CopyIndex::kMaxMatch)
    double mtp_q = 0.6;                          // MTP acceptance per draft, a running average
    int64_t copy_rounds = 0, copy_offered = 0, copy_kept = 0;
    double copy_ms = 0, other_ms = 0;    // trace: time of its copy rounds and of its other decode rounds
    // the request's prediction in the copy index (positions pred_begin .. pred_end - 1); whether the current copy
    // window was copied from it, and the drafts it gave that were kept (Finish::prediction_accepted)
    int32_t pred_begin = 0, pred_end = 0;
    bool copy_pred = false;
    int64_t pred_kept = 0;
    int64_t other_rounds = 0, other_tokens = 0;
    // ThinkControl: where the reply stands as src/chat's parser reads it, the thinking tokens counted (the markers
    // not), the run of one token, whether the budget was spent; the ids the engine writes next (fq[fq_at ..])
    enum class Reply : uint8_t { content, reasoning, name, args, ended } reply = Reply::content;
    int32_t thought = 0, run_n = 0, run_id = -1;
    bool spent = false;
    std::vector<int32_t> fq;
    size_t fq_at = 0;
    size_t forced_left() const { return fq.size() - fq_at; }
    CacheDivergence divergence;   // lever 47: where the prompt left the conversation it continues (note_divergence)
};

// What a slot's caches hold between requests: the tokens at positions 0 .. pos - 1 (its snapshots are the Forward's).
struct Cached {
    std::vector<int32_t> ids;
    std::string salt;
    uint64_t used = 0;     // round of its last request (least recently used goes first)
    int32_t prompt = 0;    // how many of ids its last request's prompt was (slot_pick.h same_ending; lever 47's cache_divergence)
    bool valid = false;    // false: nothing usable (never used, a request is running, or the last one failed)
};

// choose_slot (slot_pick.h): a takeover must reuse more than this many times the tokens it drops of the slot's idle
// conversation, else the request takes an empty slot (or the least recently used one). The dropped part is read again
// by its owner's next turn, and that turn may take the slot back and drop the taker's part in turn.
constexpr int kSlotKeep = 4;

// Where a request starts in a slot: from the slot's own position (live), a snapshot, or position 0.
struct Pick {
    int r = 0;        // the first position read
    int snap = -1;    // the snapshot restored, -1: none
    int m = 0;        // tokens shared with the slot's cached ones (snapshots past it are stale afterwards)
    int lost = 0;     // tokens of the slot's idle conversation past m: gone when the request takes the slot
    bool live = false;
};

class NanoEngine final : public Engine {
public:
    explicit NanoEngine(const EngineOptions& o) : o_(o), slots_(static_cast<size_t>(o.slots)), cached_(static_cast<size_t>(o.slots)) {}

    ~NanoEngine() override {
        stopping_ = true;   // requests in the slots end as cancelled at their next round
        {
            std::lock_guard lock(mu_);
            quit_ = true;
        }
        cv_.notify_one();
        if (thread_.joinable()) thread_.join();
    }

    NanoEngine(const NanoEngine&) = delete;
    NanoEngine& operator=(const NanoEngine&) = delete;

    Result<void> start() {
        std::future<std::string> f = ready_.get_future();
        thread_ = std::thread([this] { run(ready_); });
        const std::string err = f.get();
        if (!err.empty()) {
            thread_.join();
            return fail("{}", err);
        }
        return {};
    }

    Result<SlotId> submit(const RequestSpec& spec, Sink* sink) override {
        if (!sink) return fail("submit without a sink");
        if (spec.ids.empty()) return fail("the prompt is empty");
        if (static_cast<int>(spec.ids.size()) >= o_.max_context)
            return fail("the prompt has {} tokens; this engine holds {} in all", spec.ids.size(), o_.max_context);
        auto j = std::make_shared<Job>();
        j->id = next_id_.fetch_add(1);
        j->ids.assign(spec.ids.begin(), spec.ids.end());
        // Pictures (src/chat/media.h): row r * gw + c of a span is the [IMG] at cell + r * (gw + 1) + c.
        if (!spec.media.empty()) {
            const size_t T = j->ids.size();
            j->rows.assign(T, nullptr);
            for (const MediaRows& m : spec.media) {
                if (!m.rows || m.gh < 1 || m.gw < 1 || m.cell < 0 ||
                    static_cast<int64_t>(m.cell) + int64_t{m.gh} * (m.gw + 1) > static_cast<int64_t>(T))
                    return fail("a picture of {} x {} rows at token {} does not fit the prompt of {}", m.gh, m.gw, m.cell, T);
                for (int32_t r = 0; r < m.gh; ++r)
                    for (int32_t c = 0; c < m.gw; ++c) {
                        const size_t at = static_cast<size_t>(m.cell) + static_cast<size_t>(r) * (m.gw + 1) + c;
                        const int64_t row = int64_t{r} * m.gw + c;
                        if (j->ids[at] != text::tekken::kImg) return fail("a picture's row {} is not an [IMG] token", row);
                        j->ids[at] = picture_key(m.key, row);
                        j->rows[at] = m.rows + row * kDim;
                    }
            }
            j->media.assign(spec.media.begin(), spec.media.end());
        }
        const Sampling& s = spec.sampling;
        j->sp.temperature = s.temperature, j->sp.top_p = s.top_p, j->sp.min_p = s.min_p, j->sp.top_k = s.top_k;
        j->sp.seed = s.seed, j->sp.presence = s.pen.presence, j->sp.frequency = s.pen.frequency;
        j->sp.repetition = s.pen.repetition, j->sp.last_n = s.pen.last_n;
        j->max_tokens = spec.max_tokens;
        j->stop_ids.assign(spec.stop_ids.begin(), spec.stop_ids.end());
        j->top_logprobs = std::min(spec.top_logprobs, kMaxTopLogprobs);
        j->sink = sink;
        j->salt.assign(spec.cache_salt.begin(), spec.cache_salt.end());
        j->cache = spec.cache_prompt;
        if (o_.copy > 0)   // without copy drafts nothing reads it; more than the context could never be repeated
            j->prediction.assign(spec.prediction.begin(),
                                 spec.prediction.begin() + std::min<ptrdiff_t>(std::ssize(spec.prediction), o_.max_context));
        if (think_ && spec.think.thinking) {
            j->think = true;
            j->budget = std::max(0, spec.think.budget);
            j->loop_tokens = std::max(0, spec.think.loop_tokens);
            j->wrap.assign(spec.think.wrap.begin(), spec.think.wrap.end());
            j->close.assign(spec.think.close.begin(), spec.think.close.end());
            j->after.assign(spec.think.after.begin(), spec.think.after.end());
        }
        j->submitted = Clock::now();
        {
            std::lock_guard lock(mu_);
            if (quit_) return fail("the engine is stopping");
            incoming_.push_back(j);
            live_.push_back(j);
        }
        cv_.notify_one();
        return j->id;
    }

    void cancel(SlotId id) override {
        std::lock_guard lock(mu_);
        for (auto& j : live_)
            if (j->id == id) j->cancel = true;
    }

    StatusSnapshot status() const override {
        std::lock_guard lock(snap_mu_);
        return snap_;
    }

    bool think_control() const override { return think_; }

private:
    void publish() {
        StatusSnapshot s;
        s.round = round_;
        s.n_ctx = o_.max_context;
        s.total_slots = static_cast<int32_t>(slots_.size());
        {
            std::lock_guard lock(mu_);
            s.queued = static_cast<int32_t>(incoming_.size());
        }
        for (size_t i = 0; i < slots_.size(); ++i) {
            const Slot& l = slots_[i];
            SlotStatus& st = s.slots[i];
            if (!l.job) continue;
            st.request = l.job->id;
            st.state = l.state;
            st.prompt_tokens = static_cast<int32_t>(l.job->ids.size());
            st.prefill_done = l.prefill_done;
            st.reused = l.reused;
            st.generated = l.generated;
            st.max_tokens = l.job->max_tokens;
            st.ctx_used = F_->pos(static_cast<int>(i));
            const double dms = l.generated > 1 ? ms_between(l.decode_start, Clock::now()) : 0;
            st.tok_s = dms > 0 ? static_cast<float>((l.generated - 1) * 1000.0 / dms) : 0.0f;
            st.draft_len = l.rounds > 0 ? static_cast<float>(l.generated - 1) / static_cast<float>(l.rounds) : (l.generated > 0 ? 1.0f : 0.0f);
            st.drafts_offered = l.drafted;
            st.drafts_accepted = l.accepted;
            st.ttft_s = l.ttft_ms >= 0 ? l.ttft_ms / 1000.0 : -1.0;
            st.prompt_ms = l.prompt_ms;
            st.read_ms = l.read_ms;
        }
        // the conversation cache in the Qwen engine's counters (engine_api.h CacheStatus): one conversation per slot,
        // the slot's own snapshots; no host tier
        s.cache = cstats_;
        const int K = F_ ? F_->snapshots() : 0;
        for (size_t i = 0; i < slots_.size(); ++i) {
            const bool idle = cached_[i].valid && !cached_[i].ids.empty();
            const bool held = slots_[i].job && o_.cache && slots_[i].job->cache;   // kept when its request ends
            s.cache.idle += idle;
            s.cache.conversations += idle || held;
            for (int k = 0; k < K; ++k) s.cache.snapshots_used += F_->snap_pos(static_cast<int>(i), k) >= 0;
        }
        s.cache.snapshots = K * static_cast<int32_t>(slots_.size());
        std::lock_guard lock(snap_mu_);
        snap_ = s;
    }

    // Ends the request in slot i: done() with the engine's clocks, the slot free again.
    void finish(int i, FinishReason why, const char* err = nullptr) {
        Slot& l = slots_[static_cast<size_t>(i)];
        Finish f;
        f.reason = why;
        f.error = err;
        f.slot = i;
        f.prompt_tokens = static_cast<int32_t>(l.job->ids.size());
        f.cached_tokens = l.reused;
        f.predicted_n = f.decoded_n = l.generated;
        f.draft_n = static_cast<int32_t>(l.drafted);
        f.draft_accepted = static_cast<int32_t>(l.accepted);
        f.prediction_accepted = static_cast<int32_t>(l.pred_kept);
        f.divergence = l.divergence;
        f.prompt_ms = l.prompt_ms > 0 ? l.prompt_ms : l.read_ms;
        if (l.generated > 0) f.predicted_ms = ms_between(l.decode_start, Clock::now());
        if (trace_ && o_.copy > 0)
            std::printf("nano copy: request %llu, %d tokens in %.0f ms: %lld copy rounds (%lld drafts offered, %lld kept, %lld of them from %zu predicted tokens, "
                        "%.1f ms a round), %lld other rounds (%.2f tokens, %.1f ms a round)\n",
                        static_cast<unsigned long long>(l.job->id), l.generated, f.predicted_ms, static_cast<long long>(l.copy_rounds),
                        static_cast<long long>(l.copy_offered), static_cast<long long>(l.copy_kept),
                        static_cast<long long>(l.pred_kept), l.job->prediction.size(),
                        l.copy_rounds ? l.copy_ms / static_cast<double>(l.copy_rounds) : 0.0, static_cast<long long>(l.other_rounds),
                        l.other_rounds ? static_cast<double>(l.other_tokens) / static_cast<double>(l.other_rounds) : 0.0,
                        l.other_rounds ? l.other_ms / static_cast<double>(l.other_rounds) : 0.0),
                std::fflush(stdout);
        Cached& c = cached_[static_cast<size_t>(i)];
        // the slot's caches hold the fed tokens: prompt and written but the last (not kept with cache_prompt false)
        if (o_.cache && l.job->cache && why != FinishReason::error) {
            const size_t pos = std::min(static_cast<size_t>(F_->pos(i)), l.history.size());
            c.ids.assign(l.history.begin(), l.history.begin() + static_cast<ptrdiff_t>(pos));
            c.salt = l.job->salt;
            c.prompt = static_cast<int32_t>(std::min(pos, l.job->ids.size()));
            c.used = round_;
            c.valid = true;
        } else {
            c = Cached{};
            for (int k = 0; k < F_->snapshots(); ++k) F_->drop_snap(i, k);
        }
        const std::shared_ptr<Job> j = std::move(l.job);
        l = Slot{};
        {
            std::lock_guard lock(mu_);
            std::erase_if(live_, [&](const std::shared_ptr<Job>& p) { return p == j; });
        }
        j->sink->done(f);
    }

    // Delivers slot i's token; fed_pos: the slot's position once it is fed (the context limit). False when the request
    // ended with it.
    // How a request ends with token id as its generated-th, the slot at fed_pos once it is fed (none: nullopt).
    std::optional<FinishReason> ends(const Job& j, int32_t id, int32_t generated, int fed_pos) const {
        if (std::find(o_.end_ids.begin(), o_.end_ids.end(), id) != o_.end_ids.end() ||
            std::find(j.stop_ids.begin(), j.stop_ids.end(), id) != j.stop_ids.end())
            return FinishReason::stop;
        if ((j.max_tokens > 0 && generated >= j.max_tokens) || fed_pos + 1 > o_.max_context) return FinishReason::length;
        return std::nullopt;
    }

    bool emit(int i, int32_t id, const TokenInfo* info, int fed_pos) {
        Slot& l = slots_[static_cast<size_t>(i)];
        Job& j = *l.job;
        if (l.generated == 0) {
            l.decode_start = Clock::now();
            l.ttft_ms = ms_between(j.submitted, l.decode_start);
        }
        ++l.generated;
        ++emitted_;
        l.history.push_back(id);
        if (o_.copy > 0) l.copy.push(id);
        l.next = id;
        j.sink->tokens(std::span<const int32_t>(&id, 1), info ? std::span<const TokenInfo>(info, 1) : std::span<const TokenInfo>());
        if (const auto why = ends(j, id, l.generated, fed_pos)) {
            finish(i, *why);
            return false;
        }
        return true;
    }

    // ThinkControl: ids the engine writes after the token being delivered.
    static void force(Slot& l, std::span<const int32_t> ids) {
        if (l.fq_at >= l.fq.size()) l.fq.clear(), l.fq_at = 0;
        l.fq.insert(l.fq.end(), ids.begin(), ids.end());
    }

    // The reply's state after a delivered token, as src/chat's Parser moves it (markers [THINK] [/THINK] [TOOL_CALLS]
    // [ARGS], </s> ends it); `after` follows a [/THINK] that leaves the thinking.
    static void follow(Slot& l, int32_t id) {
        using R = Slot::Reply;
        if (l.reply == R::ended) return;
        if (id == tk::kEos) {
            l.reply = R::ended;
            return;
        }
        switch (l.reply) {
            case R::content:
            case R::reasoning:
                if (id == tk::kThink) l.reply = R::reasoning;
                else if (id == tk::kThinkEnd) {
                    if (l.reply == R::reasoning) force(l, l.job->after);
                    l.reply = R::content;
                } else if (id == tk::kToolCalls) l.reply = R::name;
                break;
            case R::name:
                if (id == tk::kArgs) l.reply = R::args;
                break;
            case R::args:
                if (id == tk::kToolCalls) l.reply = R::name;
                break;
            case R::ended: break;
        }
    }

    // ThinkControl on the model's token `id` (the rules the server applies with a second pass otherwise,
    // src/server/generate.cpp watch_thinking): </s> inside the thinking becomes `close` (that </s> is not delivered;
    // own: the delivered id is the engine's); after `budget` thinking tokens `wrap`, after `loop_tokens` equal ones in a
    // row `close`, and thinking opened again after the wrap-up is closed at once. Returns the id delivered.
    int32_t watch(Slot& l, int32_t id, bool& own) {
        const Job& j = *l.job;
        const bool was_in = l.reply == Slot::Reply::reasoning;
        own = false;
        if (was_in && id == tk::kEos && !j.close.empty()) {
            own = true;
            force(l, std::span<const int32_t>(j.close).subspan(1));
            follow(l, j.close[0]);
            return j.close[0];
        }
        follow(l, id);
        if (l.reply != Slot::Reply::reasoning) return id;
        if (l.spent) {
            force(l, j.close);
            return id;
        }
        if (!was_in) return id;   // the [THINK] itself
        ++l.thought;
        l.run_n = id == l.run_id ? l.run_n + 1 : 1;
        l.run_id = id;
        if (j.budget > 0 && l.thought >= j.budget) {
            l.spent = true;
            force(l, j.wrap);
        } else if (j.loop_tokens > 0 && l.run_n >= j.loop_tokens) {
            force(l, j.close);
        }
        return id;
    }

    // The tokens of the logits rows of the last pass: slot who[s]'s windows[s] rows one after the other's (no windows:
    // one row each), at positions after pos - windows[s]. A window of W > 1 (an MTP or copy round): its W - 1 drafts,
    // in order after the earlier slots' in `drafts`, were fed in rows 1 .. W - 1; the slot's tokens are chosen row by
    // row as without drafts and kept while each equals the draft fed after it; then accept() and the tokens delivered.
    // copy_d[s] > 0: slot s ran a copy window of that many drafts (its width policy learns from the round).
    void choose_and_emit(std::span<const int> who, std::span<const int> windows = {}, std::span<const int32_t> drafts = {},
                         std::span<const int> copy_d = {}) {
        const int ns = static_cast<int>(who.size());
        auto win = [&](int s) { return windows.empty() ? 1 : windows[static_cast<size_t>(s)]; };
        int n = 0;
        row0_.assign(static_cast<size_t>(ns), 0);
        dr0_.assign(static_cast<size_t>(ns), 0);
        for (int s = 0, d = 0; s < ns; d += win(s) - 1, n += win(s), ++s) row0_[static_cast<size_t>(s)] = n, dr0_[static_cast<size_t>(s)] = d;
        greedy_.assign(static_cast<size_t>(n), 0);
        bool any_greedy = false;
        for (int i : who) any_greedy = any_greedy || slots_[static_cast<size_t>(i)].device_greedy;
        if (any_greedy && !F_->argmax(greedy_)) {
            for (int i : who) finish(i, FinishReason::error, "the argmax failed");
            return;
        }
        // Sampled rows without penalties or logprobs: the candidates from the GPU (sample_dev.h) instead of the whole row.
        cand_slot_.assign(static_cast<size_t>(ns), 0);
        bool any_cand = false;
        if (n <= cand_.rows()) {
            CandArgs a;
            a.logits = F_->logits(), a.ld = kVocab, a.V = kVocab, a.n = n;
            for (int s = 0; s < ns; ++s) {
                const Slot& l = slots_[static_cast<size_t>(who[static_cast<size_t>(s)])];
                const SampleParams& sp = l.job->sp;
                const bool use = !l.device_greedy && l.job->top_logprobs < 0 && sp.temperature > 0.0f && !sp.penalized() &&
                                 !(sp.top_p < 1.0f && sp.top_k > 0);
                cand_slot_[static_cast<size_t>(s)] = use;
                any_cand = any_cand || use;
                // min-p keeps z >= max + T ln(min_p); the margin keeps every token the host's float test could keep
                const float rel = -40.0f * sp.temperature, relp = sp.min_p > 0.0f ? sp.temperature * (std::log(sp.min_p) - 1e-3f) : rel;
                for (int k = 0; k < win(s); ++k) {
                    const int r = row0_[static_cast<size_t>(s)] + k;
                    a.T[r] = use ? sp.temperature : 0.0f;
                    a.rel[r] = std::max(rel, relp);
                    a.want_sum[r] = use && sp.top_p < 1.0f;
                }
            }
            if (any_cand && (cand_.find(a, F_->stream()) != cudaSuccess || cudaStreamSynchronize(F_->stream()) != cudaSuccess)) {
                for (int i : who) finish(i, FinishReason::error, "the sampler's candidates could not be found");
                return;
            }
        }
        for (int s = 0; s < ns; ++s) {
            const int i = who[static_cast<size_t>(s)];
            Slot& l = slots_[static_cast<size_t>(i)];
            const Job& j = *l.job;
            const bool cand = cand_slot_[static_cast<size_t>(s)] != 0;
            const int W = win(s);
            const int p0 = F_->pos(i) - W;   // position of the slot's first row
            ids_.clear();
            infos_.clear();
            const size_t h0 = l.history.size();
            bool bad = false;
            for (int k = 0; k < W; ++k) {
                const int r = row0_[static_cast<size_t>(s)] + k;
                TokenInfo info;   // an id the engine writes itself: logprob 0, no alternatives (engine_api.h)
                int32_t id = 0;
                if (l.forced_left() > 0) {   // ThinkControl: the engine's own id in place of the row's choice
                    id = l.fq[l.fq_at++];
                    follow(l, id);
                } else {
                    // a flat row with more candidates than kept: read whole, as without the GPU's candidates
                    const bool fits = cand && cand_.head(r).count >= 0 && cand_.head(r).count <= kCandCap;
                    const bool need_row = fits ? false : !l.device_greedy || j.top_logprobs >= 0;
                    if (need_row && cudaMemcpy(row_.data(), F_->logits() + static_cast<size_t>(r) * kVocab, row_.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
                        bad = true;
                        break;
                    }
                    const uint32_t at = static_cast<uint32_t>(l.history.size());
                    id = l.device_greedy ? greedy_[static_cast<size_t>(r)]
                         : fits ? sampler_.choose_from(std::span<const float>(cand_.vals(r), static_cast<size_t>(cand_.head(r).count)),
                                                       std::span<const int32_t>(cand_.ids(r), static_cast<size_t>(cand_.head(r).count)),
                                                       cand_.head(r).max, j.sp.top_p < 1.0f ? cand_.head(r).sum : -1.0, j.sp, at)
                                : sampler_.choose(row_, j.sp, l.history, at);
                    bool own = false;
                    if (j.think) id = watch(l, id, own);
                    if (j.top_logprobs >= 0 && !own) {
                        info.n_top = j.top_logprobs;
                        info.logprob = Sampler::logprobs(row_, id, info.n_top, info.top_ids.data(), info.top_logprobs.data());
                    }
                }
                ids_.push_back(id);
                infos_.push_back(info);
                l.history.push_back(id);   // the next row's choice sees it (penalties); emit() records it for good
                if (k + 1 == W || id != drafts[static_cast<size_t>(dr0_[static_cast<size_t>(s)] + k)]) break;
            }
            l.history.resize(h0);
            if (bad) {
                finish(i, FinishReason::error, "the logits could not be read");
                continue;
            }
            // the rows up to the request's last token only: the slot then holds exactly the fed tokens of its history
            // (the conversation cache), not drafts past a stop
            int keep = static_cast<int>(ids_.size());
            for (int k = 0; k < keep; ++k)
                if (ends(j, ids_[static_cast<size_t>(k)], l.generated + k + 1, p0 + k + 1)) keep = k + 1;
            if (!F_->accept(i, keep)) {
                finish(i, FinishReason::error, "the engine could not keep the verified rows");
                continue;
            }
            if (W > 1 || l.generated > 0) ++l.rounds;
            if (W > 1) {   // keep - 1 of the W - 1 drafts were kept (the first row's token is no draft)
                l.drafted += W - 1;
                l.accepted += std::max(0, keep - 1);
            }
            if (const int D = copy_d.empty() ? 0 : copy_d[static_cast<size_t>(s)]; D > 0) {   // a copy that held grows
                const int kept = std::max(0, keep - 1);
                l.copy_width = kept == D ? std::min(o_.copy, std::max(l.copy_width, 2 * D)) : kCopyStart;
                const size_t b = static_cast<size_t>(copy_bucket(l.copy_match));
                copy_kept_w_[b] = copy_kept_w_[b] * kCopyDecay + kept;
                copy_refused_w_[b] = copy_refused_w_[b] * kCopyDecay + (kept < D && keep == static_cast<int>(ids_.size()) ? 1 : 0);
                ++l.copy_rounds, l.copy_offered += D, l.copy_kept += kept;
                if (l.copy_pred) l.pred_kept += kept;
            } else if (W > 1) {
                l.mtp_q = 0.9 * l.mtp_q + 0.1 * static_cast<double>(std::max(0, keep - 1)) / (W - 1);
            }
            bool live = true;
            for (int k = 0; k < keep && live; ++k) live = emit(i, ids_[static_cast<size_t>(k)], j.top_logprobs >= 0 ? &infos_[static_cast<size_t>(k)] : nullptr, p0 + k + 1);
            if (live) l.state = SlotState::decoding;
        }
    }

    // Copy drafts for slot l's next window: the tokens after the latest earlier place its text ends like, up to the
    // option's copy (at most `room` and the tokens the request may still write after the window's first) into out;
    // returns how many (the width, a power of two up to that, is chosen by choose_widths), 0: no copy window.
    // mtp_d0 >= 0: the MTP head's first draft, which the copy must agree with (when the head expects another token the
    // copy is about to break). n_mtp: the MTP drafts a plain window has; a copy window must have more.
    int copy_propose(Slot& l, int32_t mtp_d0, int room, int n_mtp, int32_t* out) {
        int D = std::min(o_.copy, room);
        if (l.job->max_tokens > 0) D = std::min(D, l.job->max_tokens - l.generated - 1);
        if (D < kCopyMin || D <= n_mtp) return 0;
        const int t = o_.test_copy ? o_.test_copy(l.job->id, l.generated, std::span<int32_t>(out, static_cast<size_t>(D))) : -1;
        l.copy_pred = false;
        if (t >= 0) {
            D = std::min(D, t);
            l.copy_match = CopyIndex::kMaxMatch;
            if (D < kCopyMin || D <= n_mtp) return 0;
        } else {
            const CopyIndex::Match m = l.copy.find();
            l.copy_match = m.length;
            if (m.length < CopyIndex::kGram) return 0;
            l.copy.propose(m, D, out);
            l.copy_pred = m.end + 1 >= l.pred_begin && m.end + 1 < l.pred_end;
        }
        if (mtp_d0 >= 0 && out[0] != mtp_d0) {
            l.copy_width = kCopyStart;
            return 0;
        }
        return D;
    }
    // The earlier rule's width (NIBBLER_NANO_COPY_RULE=double) for a proposal of `avail` drafts: 0: the MTP window.
    static int pow2_below(int d) {
        while (d & (d - 1)) d &= d - 1;
        return d;
    }
    int doubling_width(const Slot& l, int avail, int n_mtp) const {
        const int D = pow2_below(std::min(l.copy_width, avail));
        return D >= kCopyMin && D > n_mtp ? D : 0;
    }
    // The copy widths of a round into copy_d_ (0: the slot's MTP window of W rows), from the proposals in avail_. By
    // cost: every slot starts with its MTP window (1 + its MTP acceptance x drafts expected), then slot by slot the
    // width (a power of two up to its proposal) or MTP that gives the whole round the most expected tokens per ms of
    // round time (cost_ at the round's total rows). Acceptance only decides the width; the tokens are verified as ever.
    void choose_widths(std::span<const int> who, int W) {
        const size_t ns = who.size();
        const int N = W - 1;
        if (rule_double_) {
            for (size_t k = 0; k < ns; ++k)
                copy_d_[k] = avail_[k] > 0 ? doubling_width(slots_[static_cast<size_t>(who[k])], avail_[k], N) : 0;
            return;
        }
        double E = 0;
        int R = static_cast<int>(ns) * W;
        auto mtp_tokens = [&](const Slot& l) { return 1.0 + (N > 0 ? l.mtp_q * N : 0.0); };
        for (size_t k = 0; k < ns; ++k) E += mtp_tokens(slots_[static_cast<size_t>(who[k])]);
        for (size_t k = 0; k < ns; ++k) {
            copy_d_[k] = 0;
            if (avail_[k] <= 0) continue;
            const Slot& l = slots_[static_cast<size_t>(who[k])];
            const size_t b = static_cast<size_t>(copy_bucket(l.copy_match));
            const double p = copy_kept_w_[b] / (copy_kept_w_[b] + copy_refused_w_[b]);
            const double e0 = mtp_tokens(l);
            double best = E / cost_.at(R);
            int best_d = 0;
            for (int D = kCopyMin; D <= avail_[k] && R - W + D + 1 <= kCandMaxRows; D *= 2) {
                if (D <= N) continue;
                const double v = (E - e0 + window_tokens(p, D)) / cost_.at(R - W + D + 1);
                if (v > best) best = v, best_d = D;
            }
            if (best_d > 0) {
                E += window_tokens(p, best_d) - e0;
                R += best_d + 1 - W;
                copy_d_[k] = best_d;
            }
        }
    }

    // Conversation cache: where job j would start in free slot i.
    Pick pick_for(int i, const Job& j) const {
        Pick p;
        const Cached& c = cached_[static_cast<size_t>(i)];
        if (c.valid) p.lost = static_cast<int>(c.ids.size());
        if (!o_.cache || !j.cache || !c.valid || c.salt != j.salt) return p;
        const size_t L = c.ids.size(), T = j.ids.size(), lim = std::min(L, T);
        size_t m = 0;
        while (m < lim && c.ids[m] == j.ids[m]) ++m;
        p.m = static_cast<int>(m);
        p.lost = static_cast<int>(L - m);
        // nobody comes back to what it drops when the prompt is the conversation's own next turn whose copy of the last
        // answer differs from the written tokens (an answer cut at max_tokens is spelled anew), a new answer to its last
        // prompt, or a new version of that prompt (an edit earlier on, the same end)
        if (p.lost > 0 && (p.m >= c.prompt || same_ending(c.ids, c.prompt, j.ids))) p.lost = 0;
        if (L > 0 && m == L && T > L) {   // the prompt goes on from all of it: the slot's own state
            p.r = static_cast<int>(L), p.live = true;
            return p;
        }
        for (int k = 0; k < F_->snapshots(); ++k) {   // the latest snapshot inside the shared part, at least one token left
            const int q = F_->snap_pos(i, k);
            if (q >= 1 && q <= p.m && q <= static_cast<int>(T) - 1 && q > p.r) p.r = q, p.snap = k;
        }
        return p;
    }

    // The free slot for job j (slot_pick.h): the reused tokens against what taking the slot destroys of its idle
    // conversation, slot_keep_ times (0: the earlier rule, the most reused tokens); else an empty slot, then the least
    // recently used one (other conversations stay cached longest).
    int choose_slot(const Job& j, Pick& out) const {
        std::array<SlotCand, 32> c{};
        std::array<Pick, 32> p{};
        const size_t S = slots_.size();
        for (size_t i = 0; i < S; ++i) {
            if (slots_[i].job) continue;
            p[i] = pick_for(static_cast<int>(i), j);
            const Cached& a = cached_[i];
            c[i] = SlotCand{true, !a.valid || a.ids.empty(), p[i].r, p[i].lost, a.used};
        }
        const int best = pick_slot(std::span<const SlotCand>(c.data(), S), slot_keep_);
        if (best >= 0) out = p[static_cast<size_t>(best)];
        return best;
    }

    // The fork point is taken only this far past where the read starts (an eighth of the stride, at least 16: 1,024
    // at 8,192, the Qwen engine's kForkMin; closer, the next question reads little anyway) and before the last token.
    int fork_min() const { return std::max(16, o_.snap_stride / 8); }

    // A snapshot of slot i at its position, unless one is there: into an empty entry, else over one of the others
    // (the lowest position, the conversation's first, stays): the one whose neighbours, the new position counted, lie
    // closest together (of equal gaps the lowest), so the kept ones stay spread over the conversation and an edit
    // anywhere in it finds one near (lever 32; with 2 per slot this is the newer one, as before). False on a GPU error.
    bool keep_snapshot(int i) {
        const int K = F_->snapshots(), b = F_->pos(i);
        if (K <= 0 || b < 1) return true;
        int dst = -1;
        for (int k = 0; k < K; ++k) {
            const int q = F_->snap_pos(i, k);
            if (q == b) return true;
            if (q < 0 && dst < 0) dst = k;
        }
        if (dst < 0 && K == 1) dst = 0;
        if (dst < 0) {
            std::array<std::pair<int, int>, 9> e;   // (position, entry; -1: the new one), by position
            for (int k = 0; k < K; ++k) e[static_cast<size_t>(k)] = {F_->snap_pos(i, k), k};
            e[static_cast<size_t>(K)] = {b, -1};
            std::sort(e.begin(), e.begin() + K + 1);
            int gap = 0;
            for (int s = 1; s <= K; ++s) {
                if (e[static_cast<size_t>(s)].second < 0) continue;
                const int g = e[static_cast<size_t>(s < K ? s + 1 : s)].first - e[static_cast<size_t>(s - 1)].first;
                if (dst < 0 || g < gap) dst = e[static_cast<size_t>(s)].second, gap = g;
            }
            ++cstats_.snapshots_thinned;
        }
        if (F_->snapshot(i, dst)) return ++cstats_.snapshots_taken, true;
        F_->drop_snap(i, dst);
        return false;
    }

    // Lever 47 (engine_api.h cache_divergence, as the Qwen engine's ConvCache::find): the idle conversation the request
    // in slot i continues (the longest common prefix with its salt, the newest of equals; slot i's own still counts,
    // start_slot has not dropped it yet), compared where the match stopped; counted, and kept for its Finish. p.r: where
    // the read restarts.
    void note_divergence(int i, const Pick& p) {
        Slot& l = slots_[static_cast<size_t>(i)];
        const Job& j = *l.job;
        if (!o_.cache || !j.cache) return;
        int parent = -1;
        size_t lcp = 0;
        for (size_t k = 0; k < cached_.size(); ++k) {
            const Cached& c = cached_[k];
            if (!c.valid || c.salt != j.salt) continue;
            const size_t lim = std::min(c.ids.size(), j.ids.size());
            size_t m = 0;
            while (m < lim && c.ids[m] == j.ids[m]) ++m;
            if (m > 0 && (m > lcp || (m == lcp && c.used > cached_[static_cast<size_t>(parent)].used)))
                parent = static_cast<int>(k), lcp = m;
        }
        if (parent < 0) return;
        const Cached& c = cached_[static_cast<size_t>(parent)];
        CacheDivergence d = cache_divergence(c.ids, c.prompt, j.ids, static_cast<int32_t>(lcp));
        if (d.ideal < 0) return;
        d.resume = p.r;
        d.lost = std::max(0, d.end - d.resume);
        ++cstats_.divergences, cstats_.divergence_tokens_lost += d.lost;
        cstats_.divergence_last_at = d.at, cstats_.divergence_last_ideal = d.ideal;
        l.divergence = d;
    }

    // A new request in slot i: from the slot's position, a snapshot, or position 0.
    void start_slot(int i, const Pick& p) {
        Slot& l = slots_[static_cast<size_t>(i)];
        note_divergence(i, p);
        l.state = SlotState::prefill;
        l.history = l.job->ids;
        if (o_.copy > 0) {
            for (int32_t t : l.job->ids) l.copy.push(as_token(t));
            // the prediction after the prompt: newer than it, so the lookup (newest places first, kTries of them)
            // reaches it before the prompt's many repeats of common 3-grams, and the written text right after it goes
            // on from it. The 3-grams across its two ends are junk the window policy pays for once or twice.
            l.pred_begin = static_cast<int32_t>(l.job->ids.size());
            for (int32_t t : l.job->prediction) l.copy.push(t);
            l.pred_end = l.pred_begin + static_cast<int32_t>(l.job->prediction.size());
        }
        l.device_greedy = l.job->sp.temperature <= 0.0f && !(l.job->sp.penalized() && l.job->sp.last_n > 0);
        l.reply = o_.test_think_open && l.job->think ? Slot::Reply::reasoning : Slot::Reply::content;
        {   // head_screen: the margin the slot's choice needs (choose_and_emit: device argmax, or candidates with top_p 1)
            const SampleParams& sp = l.job->sp;
            const bool whole = sp.penalized() || l.job->top_logprobs >= 0 || (sp.top_p < 1.0f && sp.top_k > 0);
            F_->screen(i, Forward::screen_margin(l.device_greedy, sp.temperature, sp.min_p, sp.top_p, whole));
        }
        Result<void> r = p.live ? Result<void>{} : p.snap >= 0 ? F_->restore(i, p.snap) : F_->reset(i);
        for (int k = 0; k < F_->snapshots(); ++k)   // past the shared tokens they hold another conversation's state
            if (F_->snap_pos(i, k) > p.m) F_->drop_snap(i, k);
        Cached& c = cached_[static_cast<size_t>(i)];
        if (o_.cache && l.job->cache) {   // counted as the Qwen engine counts (cache_prompt false: no lookup)
            ++cstats_.lookups;
            if (p.r > 0) ++cstats_.hits, cstats_.tokens_reused += p.r;
        }
        // another conversation takes the slot: all of the idle one, or (a takeover for a snapshot inside a shared part)
        // what it held past that part, which its owner's next turn reads again (evictions_branched)
        if (c.valid && !c.ids.empty() && (p.r == 0 || p.lost > 0)) ++cstats_.evictions, cstats_.evictions_branched += p.r > 0;
        if (slot_trace_)
            std::printf("nano slot: request %llu (%zu ids) -> slot %d: reads from %d (shares %d), drops %d tokens of an idle conversation%s\n",
                        static_cast<unsigned long long>(l.job->id), l.job->ids.size(), i, p.r, p.m, c.valid ? p.lost : 0,
                        p.live ? " (live)" : ""), std::fflush(stdout);
        c.valid = false;
        c.used = round_;
        l.reused = l.prefill_done = l.cut = p.r;
        // snap_stride's fork point (the Qwen engine's, src/engine README "Snapshots along long reads"): where this
        // prompt leaves the slot's cached tokens, when that lies well past where the read starts, so the next prompt
        // that shares it (a third question about the same document) resumes right there. The cut costs a shorter
        // chunk (its weights read once more), not bits (every row has the bits it has alone)
        const int T = static_cast<int>(l.job->ids.size());
        l.fork = o_.snap_stride > 0 && o_.cache && l.job->cache && p.m - p.r >= fork_min() && p.m < T - 1 ? p.m : -1;
        if (!r) finish(i, FinishReason::error, "the engine could not prepare a slot");
    }

    void run(std::promise<std::string>& ready) {
        auto dev = gpu::start();
        if (!dev) return ready.set_value(dev.error().message);
        (void)gpu::pin_launch_thread();
        // k8_tma (lever 49): the kernel's choice is process-wide and read at each launch or capture, so it is set
        // before the load and Forward::create capture anything; -1 leaves it to NIBBLER_K8_TMA
        if (o_.k8_tma >= 0) kern::prod8g_tma_select(o_.k8_tma);
        const int nb = 40;
        PlanOptions po;
        po.end_block = std::clamp(o_.end_block, 1, nb);
        po.head = o_.end_block < nb ? 1 : -1;
        po.trunk8 = o_.trunk8, po.head8 = o_.head8, po.trunk4 = o_.trunk4, po.mtp = o_.mtp > 0;
        po.trunk4_skip = o_.trunk4_skip, po.trunk4_file = o_.trunk4_file;
        po.head_screen = o_.head8 && o_.head_screen > 0;
        po.moe_sparse = o_.moe_sparse;
        if (o_.head_screen > 0 && !po.head_screen) std::printf("nano engine: head_screen needs head8: off\n");
        // prompt_chunk 0: kChunkLong where it leaves the context asked for, or kChunkLongCtx when more is asked for
        // (8,192-row chunks read 16K / 64K about 9-10 % faster than 4,096, but take about 0.8 GiB more work memory:
        // reading speed before the last 16K of context per slot), else kChunkShort
        const bool auto_chunk = o_.prompt_chunk <= 0;
        if (auto_chunk) o_.prompt_chunk = kChunkShort;
        // trunk4's f16 rows: a whole chunk at K = 4,096; with prompt_t4x2 the chunks' NVFP4 products take A4 rows, so
        // only decode steps and the head use them (linear() runs longer inputs in pieces)
        const bool h16_chunk = !(o_.trunk4 != 0 && o_.prompt_t4x2);
        po.h16_rows = h16_chunk ? std::max(1, o_.prompt_chunk) : kChunkShort;
        auto plan = make_plan(o_.model_dir, po);
        if (!plan) return ready.set_value(plan.error().message);
        ForwardOptions fo;
        fo.max_chunk = std::max(1, o_.prompt_chunk);
        fo.max_logit_rows = o_.slots;
        fo.max_context = o_.max_context;
        fo.slots = o_.slots;
        fo.mtp = o_.mtp;
        fo.mtp_hot = o_.mtp_hot;
        fo.copy = o_.copy;
        fo.head_screen = po.head_screen ? o_.head_screen : 0;
        fo.prompt_a8 = o_.trunk8 ? o_.prompt_a8 : 0;   // it changes only K8 block linears
        fo.prompt_moe4 = o_.prompt_moe4;
        fo.prompt_t4x2 = o_.trunk4 != 0 && o_.prompt_t4x2;   // it changes only NVFP4 block linears
        fo.kv8 = o_.kv8;
        fo.moe_sparse = o_.moe_sparse;
        fo.snapshots = o_.cache ? std::clamp(o_.snapshots, 0, 8) : 0;
        const size_t per_token = Forward::cache_bytes_per_token(fo);
        // Context auto-fit: weights (and the K8 staging of the load), caches, snapshots and work memory must fit the
        // free GPU memory less kFitReserve; else the largest context below that fits (a multiple of 4,096, at least
        // 8,192). The reserve covers what the process takes beyond the arena after this point (kernel code loaded at
        // first use, graph captures, the driver's stack: 0.14-0.21 GiB at -Best, README "Context"); the load's
        // staging is freed after the load and stays free as headroom (1 GiB until 2026-12-20, when the dsa stack fix
        // had freed the 0.9 GiB the driver's stack took of it)
        {
            // Unified memory (Linux on the DGX Spark): cudaMalloc, pinned memory and the page cache share the kernel's
            // RAM, and what a start can have is MemAvailable (share_bytes - adapter_dedicated_used there), the page
            // cache the kernel gives back included. cudaMemGetInfo's free figure counts that cache as used: after
            // another server's files were read it said 72 GiB where about 112 were available, and the context shrank
            // (issue #8); the Qwen engine's plan counts MemAvailable too. The weights' pinned host memory comes out of
            // the same pool there, so it counts with the device block.
            const bool unified = gpu::device().unified_memory;
            uint64_t free_b = o_.test_gpu_free;
            if (free_b == 0) {   // what CUDA can have, within what the share has free (the arena's own limit)
                const uint64_t share = gpu::device().share_bytes;
                const auto used = gpu::adapter_dedicated_used();
                free_b = used && share > *used ? share - *used : share;
                if (!unified) {
                    size_t cf = 0, ct = 0;
                    if (cudaMemGetInfo(&cf, &ct) != cudaSuccess) cf = 0;
                    free_b = std::min<uint64_t>(cf, free_b);
                }
            }
            constexpr uint64_t kFitReserve = 512ull << 20;
            const uint64_t budget = free_b > kFitReserve ? free_b - kFitReserve : 0;
            const auto fixed_of = [&](const Plan& pl) {
                return pl.device_bytes() + pl.stage_bytes() + (unified ? pl.mapped_bytes() : 0);
            };
            uint64_t fixed = fixed_of(*plan);
            if (auto_chunk) {   // the f16 scratch of a longer chunk: at most (kChunkLong - kChunkShort) rows x 4,096 x 2 bytes more
                ForwardOptions t = fo;
                t.max_chunk = kChunkLong;
                t.max_context = std::min(fo.max_context, kChunkLongCtx);
                const uint64_t h16_more = h16_chunk ? static_cast<uint64_t>(kChunkLong - kChunkShort) * 4096 * 2 : 0;
                if (fixed + h16_more + Forward::device_bytes(t) <= budget) {
                    if (h16_chunk) {
                        po.h16_rows = kChunkLong;
                        auto p2 = make_plan(o_.model_dir, po);
                        if (!p2) return ready.set_value(p2.error().message);
                        plan = std::move(p2);
                        fixed = fixed_of(*plan);
                    }
                    o_.prompt_chunk = fo.max_chunk = kChunkLong;
                }
            }
            auto need = [&](int ctx) {
                ForwardOptions t = fo;
                t.max_context = ctx;
                return fixed + Forward::device_bytes(t);
            };
            if (need(fo.max_context) > budget) {
                int ctx = (fo.max_context - 1) / 4096 * 4096;
                while (ctx >= 8192 && need(ctx) > budget) ctx -= 4096;
                const std::string why = std::format(
                    "{:.2f} GiB free{}, 0.5 GiB kept free; weights {:.2f} GiB with the load's staging {:.2f} GiB{}, caches {} bytes "
                    "per token x {} slots, snapshots {:.2f} GiB",
                    free_b / 1073741824.0, unified && o_.test_gpu_free == 0 ? " (MemAvailable)" : "", fixed / 1073741824.0,
                    plan->stage_bytes() / 1073741824.0,
                    unified ? std::format(" and {:.2f} GiB pinned host memory", plan->mapped_bytes() / 1073741824.0) : std::string(),
                    per_token, o_.slots, static_cast<double>(Forward::snapshot_bytes(fo)) * fo.snapshots * o_.slots / 1073741824.0);
                if (ctx < 8192)
                    return ready.set_value(std::format("the weights and a context of 8192 do not fit the free GPU memory ({})", why));
                if (o_.ctx_strict)
                    return ready.set_value(std::format("context {} does not fit the free GPU memory ({}): {} would; --ctx-strict "
                                                       "starts with the context asked for or not at all",
                                                       fo.max_context, why, ctx));
                std::printf("nano engine: context %d does not fit the free GPU memory (%s): context %d\n", fo.max_context,
                            why.c_str(), ctx);
                std::fflush(stdout);
                o_.max_context = fo.max_context = ctx;
            }
        }
        // the caches grow with context x slots: say what they ask for when the share does not hold them
        const double cache_gib = static_cast<double>(per_token) * o_.max_context * o_.slots / 1073741824.0;
        auto arena = gpu::Arena::create(plan->device_bytes() + Forward::device_bytes(fo));
        if (!arena)
            return ready.set_value(std::format("{} (weights {:.2f} GiB; caches {:.2f} GiB = context {} x {} slots x {} bytes per token)",
                                               arena.error().message, plan->device_bytes() / 1073741824.0, cache_gib, o_.max_context,
                                               o_.slots, per_token));
        auto stream = gpu::Stream::create(dev->priority_greatest);
        if (!stream) return ready.set_value(stream.error().message);
        auto w = load(std::move(*plan), **arena, stream->get());
        if (!w) return ready.set_value("load: " + w.error().message);
        auto f = Forward::create(**w, **arena, fo, stream->get());
        if (!f) return ready.set_value(f.error().message);
        F_ = f->get();
        // without them every sampled row is read whole (slow, not wrong): say so and go on. NIBBLER_SAMPLE_HOST=1: the
        // whole rows on purpose (the old path, to compare: with top_p = 1 both choose the same tokens)
        if (std::getenv("NIBBLER_SAMPLE_HOST")) {
            std::printf("nano engine: NIBBLER_SAMPLE_HOST: sampled rows are read whole\n");
        } else if (cand_.alloc(std::min(kCandMaxRows, o_.slots * (std::max(o_.mtp, o_.copy) + 1))) != cudaSuccess) {
            std::printf("nano engine: no pinned memory for the sampler's candidates; sampled rows are read whole\n");
            (void)cudaGetLastError();
        }
        std::string t4 = o_.trunk4 ? ", trunk4 " + trunk4_text(o_.trunk4) : std::string();
        if (o_.trunk4 && o_.trunk4_skip) t4 += " (blocks " + blocks_text(o_.trunk4_skip) + " left out)";
        if (o_.trunk4 && !o_.trunk4_file.empty())
            t4 += std::format(" ({} of {} NVFP4 matrices calibrated, from {})", (*w)->stats.t4_file_mats, (*w)->plan().n_q4, o_.trunk4_file);
        const char* a8 = fo.prompt_a8 == 1 ? ", prompt_a8 (scale per row)"
                         : fo.prompt_a8 == 2 ? (kern::prod8g_tma_enabled() ? ", prompt_a8 (scale per 32 values)"
                                                                           : ", prompt_a8 (scale per 32 values, k8 tma off)")
                                             : "";
        if (o_.prompt_a8 > 0 && !o_.trunk8) std::printf("nano engine: prompt_a8 needs trunk8 (it runs K8 block linears): off\n");
        if (o_.prompt_t4x2 && !o_.trunk4) std::printf("nano engine: prompt_t4x2 needs trunk4 (it runs NVFP4 block linears): off\n");
        const std::string h8 = !o_.head8 ? std::string() : fo.head_screen ? std::format(", head8 (screened, {} ids per row)", fo.head_screen) : ", head8";
        std::printf("nano engine: %d blocks%s%s%s%s%s%s%s loaded in %.1f s, GPU arena %.2f GiB, %d slots, context %d (caches %zu bytes per token%s, "
                    "%.2f GiB), prompt chunk %d, mtp %d (hot ids %d), copy %d, conversation cache %s (%d snapshots per slot, %.1f MB each; stride %d)\n",
                    (*w)->end_block(), (*w)->complete() ? "" : " (truncated model)", o_.trunk8 ? ", trunk8" : "", a8, o_.prompt_moe4 ? ", prompt_moe4" : "", h8.c_str(), t4.c_str(),
                    fo.prompt_t4x2 ? ", prompt_t4x2" : "",
                    (*w)->stats.total_s, (*arena)->device_used() / 1073741824.0, o_.slots, o_.max_context, per_token, fo.kv8 ? (fo.moe_sparse ? ", kv8, moe_sparse" : ", kv8") : (fo.moe_sparse ? ", moe_sparse" : ""), cache_gib, o_.prompt_chunk, o_.mtp, F_->mtp_hot(), o_.copy,
                    o_.cache ? "on" : "off", fo.snapshots, Forward::snapshot_bytes(fo) / 1e6, o_.snap_stride);
        publish();   // before ready: the server reads n_ctx from the first status
        if (graph_mem_) graph_mem(0, 0);
        ready.set_value(std::string());
        const int S = static_cast<int>(slots_.size());
        int rr = 0;   // round robin over the slots that read
        // NIBBLER_NANO_STEPLOG=<file>: one line per round with its parts' times (diagnostics; off by default)
        FILE* steplog = nullptr;
        if (const char* path = std::getenv("NIBBLER_NANO_STEPLOG"); path && *path) {
            steplog = std::fopen(path, "w");
            if (steplog)
                std::fprintf(steplog, "t_ms\tround\twall_ms\tjoined\tchunk_slot\tchunk_n\tchunk_ms\tslots\tW\tdraft_ms\tstep_ms\temit_ms\t"
                                      "captures\tcapture_ms\tfinished\tpublish_ms\ttokens\n");
        }
        const Clock::time_point log0 = Clock::now();
        for (;;) {
            // 1. New requests into free slots; sleep while there is nothing to do.
            std::vector<std::shared_ptr<Job>> got;
            {
                std::unique_lock lock(mu_);
                const auto busy = [&] { return std::any_of(slots_.begin(), slots_.end(), [](const Slot& l) { return l.job != nullptr; }); };
                if (!busy() && incoming_.empty()) {
                    if (quit_) break;
                    lock.unlock();
                    publish();
                    lock.lock();
                    cv_.wait(lock, [&] { return quit_ || !incoming_.empty(); });
                    if (quit_) break;
                }
                int free_slots = 0;
                for (const Slot& l : slots_) free_slots += l.job ? 0 : 1;
                for (; free_slots > 0 && !incoming_.empty(); --free_slots) {
                    got.push_back(incoming_.front());
                    incoming_.pop_front();
                }
            }
            const Clock::time_point r0 = Clock::now();
            const Forward::GraphStats g0 = F_->graph_stats();
            const uint64_t e0 = emitted_;
            int lg_chunk_slot = -1, lg_chunk_n = 0, lg_slots = 0, lg_W = 0, lg_finished = 0;
            double lg_chunk_ms = 0, lg_draft_ms = 0, lg_step_ms = 0, lg_emit_ms = 0;
            int busy0 = 0;
            for (const Slot& l : slots_) busy0 += l.job ? 1 : 0;
            busy0 += static_cast<int>(got.size());
            for (auto& j : got) {   // in arrival order, each to the free slot it shares the most with
                Pick p;
                const int i = choose_slot(*j, p);
                slots_[static_cast<size_t>(i)].job = j;
                start_slot(i, p);
            }
            // 2. Cancel flags, latched at the start of the round: nothing more is delivered for them.
            for (int i = 0; i < S; ++i) {
                const Slot& l = slots_[static_cast<size_t>(i)];
                if (l.job && (l.job->cancel.load() || stopping_.load())) finish(i, FinishReason::cancelled);
            }
            // 3. One prompt chunk of one reading slot; its last chunk gives the slot's first token.
            for (int k = 0; k < S; ++k) {
                const int i = (rr + k) % S;
                Slot& l = slots_[static_cast<size_t>(i)];
                if (!l.job || l.state != SlotState::prefill) continue;
                rr = (i + 1) % S;
                Job& j = *l.job;
                const int T = static_cast<int>(j.ids.size()), b = l.prefill_done, stride = o_.snap_stride;
                if (!l.reading) l.read_start = Clock::now(), l.reading = true;
                const Clock::time_point c0 = Clock::now();
                int n = std::min(o_.prompt_chunk, T - b);
                // prompt_budget: while other slots write, a long prompt goes in pieces over rounds (same values: a
                // row's bits do not depend on where the chunks are cut), so the writers keep stepping
                if (o_.prompt_budget > 0 &&
                    std::any_of(slots_.begin(), slots_.end(), [](const Slot& s) { return s.job && s.state == SlotState::decoding; }))
                    n = std::min(n, o_.prompt_budget);
                // stride points every snap_stride tokens after the last cut: from a read's start (position 0 or a
                // snapshot, so at whole chunks: the chunks a read cuts anyway) and from the fork point
                if (b == l.fork) l.cut = b;
                const int next = stride > 0 ? l.cut + ((b - l.cut) / stride + 1) * stride : T;
                if (next < T) n = std::min(n, next - b);
                if (l.fork > b) n = std::min(n, l.fork - b);
                // snapshots: where the prompt's last chunk starts (a prompt that leaves this one inside its last chunk,
                // or asks it again, reads one chunk), every snap_stride tokens and at the fork point
                if (j.cache && b > 0 && (n == T - b || (stride > 0 && (b - l.cut) % stride == 0)) && !keep_snapshot(i)) {
                    finish(i, FinishReason::error, "the engine could not keep a snapshot");
                    break;
                }
                // the head only for the prompt's last row (about 6 ms a chunk)
                F_->media_rows = j.rows.empty() ? nullptr : j.rows.data() + l.prefill_done;
                const bool ran = static_cast<bool>(
                    F_->run(i, std::span<const int32_t>(j.ids.data() + l.prefill_done, static_cast<size_t>(n)), l.prefill_done + n == T ? 1 : 0));
                F_->media_rows = nullptr;
                if (!ran) {
                    finish(i, FinishReason::error, "the forward pass failed while reading the prompt");
                    break;
                }
                l.prefill_done += n;
                l.read_ms = ms_between(l.read_start, Clock::now());
                Progress pr;
                pr.total = T, pr.cached = l.reused, pr.processed = l.prefill_done, pr.ms = l.read_ms;
                j.sink->progress(pr);
                if (l.prefill_done == T) {
                    l.prompt_ms = l.read_ms;
                    const int who = i;
                    choose_and_emit(std::span<const int>(&who, 1));   // the prompt's last row: position pos - 1
                }
                lg_chunk_slot = i, lg_chunk_n = n, lg_chunk_ms = ms_between(c0, Clock::now());
                break;
            }
            // 4. One decode step for every writing slot.
            std::vector<int> who;
            std::vector<int32_t> ids;
            for (int i = 0; i < S; ++i) {
                const Slot& l = slots_[static_cast<size_t>(i)];
                if (l.job && l.state == SlotState::decoding) who.push_back(i), ids.push_back(l.next);
            }
            lg_slots = static_cast<int>(who.size());
            if (!who.empty() && o_.mtp == 0 && o_.copy == 0) {
                lg_W = 1;
                const Clock::time_point d0 = Clock::now();
                if (!F_->step(who, ids)) {
                    for (int i : who) finish(i, FinishReason::error, "the forward pass failed while writing");
                } else {
                    const Clock::time_point d1 = Clock::now();
                    lg_step_ms = ms_between(d0, d1);
                    choose_and_emit(who);
                    lg_emit_ms = ms_between(d1, Clock::now());
                }
            } else if (!who.empty()) {
                // MTP round: one window for all writing slots, shortened at the context's end; with copy, a slot whose
                // text repeats verifies a copy window of its own width instead
                const auto t0 = Clock::now();
                int W = o_.mtp + 1;
                for (int i : who) W = std::min(W, o_.max_context - F_->pos(i));
                const int N = W - 1;
                const size_t ns = who.size();
                drafts_.assign(ns * static_cast<size_t>(N), 0);
                lg_W = W;
                const Clock::time_point d0 = Clock::now();
                bool ok = o_.mtp == 0 || static_cast<bool>(F_->draft(who, ids, N, drafts_));
                const Clock::time_point d1 = Clock::now();
                lg_draft_ms = ms_between(d0, d1);
                if (ok && o_.test_drafts && N > 0)
                    for (size_t k = 0; k < ns; ++k) {
                        const Slot& l = slots_[static_cast<size_t>(who[k])];
                        o_.test_drafts(l.job->id, l.generated, std::span<int32_t>(drafts_.data() + k * N, static_cast<size_t>(N)));
                    }
                // ThinkControl: a slot with ids of the engine's own to come feeds them as its drafts (they are kept as
                // its tokens, so they pass the check) and runs no copy window this round
                for (size_t k = 0; ok && k < ns; ++k) {
                    const Slot& l = slots_[static_cast<size_t>(who[k])];
                    for (size_t q = 0; q < static_cast<size_t>(N) && q < l.forced_left(); ++q) drafts_[k * N + q] = l.fq[l.fq_at + q];
                }
                wins_.assign(ns, W);
                copy_d_.assign(ns, 0);
                rows_.clear();
                fed_.clear();
                // copy proposals (up to `copy` drafts per slot), then the widths
                const size_t cw = static_cast<size_t>(std::max(1, o_.copy));
                copy_buf_.assign(ns * cw, 0);
                avail_.assign(ns, 0);
                for (size_t k = 0; ok && o_.copy > 0 && k < ns; ++k) {
                    const int i = who[k];
                    Slot& l = slots_[static_cast<size_t>(i)];
                    if (l.forced_left() == 0)
                        avail_[k] = copy_propose(l, N > 0 ? drafts_[k * N] : -1, o_.max_context - F_->pos(i) - 1, N, copy_buf_.data() + k * cw);
                }
                if (ok && o_.copy > 0) choose_widths(who, W);
                for (size_t k = 0; ok && k < ns; ++k) {
                    const int32_t* d = drafts_.data() + k * N;
                    if (const int D = copy_d_[k]; D > 0) d = copy_buf_.data() + k * cw, wins_[k] = D + 1;
                    rows_.push_back(ids[k]);
                    rows_.insert(rows_.end(), d, d + (wins_[k] - 1));
                    fed_.insert(fed_.end(), d, d + (wins_[k] - 1));
                }
                bool any_window = false;
                for (int wk : wins_) any_window = any_window || wk > 1;
                ok = ok && (any_window ? F_->step(who, rows_, wins_) : F_->step(who, ids));
                const Clock::time_point d2 = Clock::now();
                lg_step_ms = ms_between(d1, d2);
                if (!ok) {
                    for (int i : who) finish(i, FinishReason::error, "the forward pass failed while writing");
                } else {
                    std::vector<int64_t> before(ns);
                    for (size_t k = 0; k < ns; ++k) before[k] = slots_[static_cast<size_t>(who[k])].generated;
                    choose_and_emit(who, wins_, fed_, copy_d_);
                    lg_emit_ms = ms_between(d2, Clock::now());
                    cost_.add(static_cast<int>(rows_.size()), ms_between(d0, Clock::now()));
                    if (trace_) {   // the round's time to each slot that is still writing
                        const double ms = ms_between(t0, Clock::now());
                        for (size_t k = 0; k < ns; ++k) {
                            Slot& l = slots_[static_cast<size_t>(who[k])];
                            if (!l.job || l.generated < before[k]) continue;
                            if (copy_d_[k] > 0) l.copy_ms += ms;
                            else l.other_ms += ms, ++l.other_rounds, l.other_tokens += l.generated - before[k];
                        }
                    }
                }
            }
            ++round_;
            const Clock::time_point p0 = Clock::now();
            publish();
            if (graph_mem_) graph_mem(lg_chunk_n, lg_slots);
            if (steplog) {
                const Clock::time_point r1 = Clock::now();
                int busy1 = 0;
                for (const Slot& l : slots_) busy1 += l.job ? 1 : 0;
                lg_finished = busy0 - busy1;
                const Forward::GraphStats& g1 = F_->graph_stats();
                std::fprintf(steplog, "%.1f\t%llu\t%.2f\t%d\t%d\t%d\t%.2f\t%d\t%d\t%.2f\t%.2f\t%.2f\t%lld\t%.1f\t%d\t%.2f\t%llu\n",
                             ms_between(log0, r0), static_cast<unsigned long long>(round_), ms_between(r0, r1), static_cast<int>(got.size()),
                             lg_chunk_slot, lg_chunk_n, lg_chunk_ms, lg_slots, lg_W, lg_draft_ms, lg_step_ms, lg_emit_ms,
                             g1.captures - g0.captures, g1.capture_ms - g0.capture_ms, lg_finished, ms_between(p0, r1),
                             static_cast<unsigned long long>(emitted_ - e0));
                std::fflush(steplog);
            }
        }
        if (steplog) std::fclose(steplog);
        // Stopping: the requests in the slots and in the queue end as cancelled.
        for (int i = 0; i < S; ++i)
            if (slots_[static_cast<size_t>(i)].job) finish(i, FinishReason::cancelled);
        std::deque<std::shared_ptr<Job>> left;
        {
            std::lock_guard lock(mu_);
            left.swap(incoming_);
            live_.clear();
        }
        for (auto& j : left) {
            Finish fin;
            fin.reason = FinishReason::cancelled;
            fin.prompt_tokens = static_cast<int32_t>(j->ids.size());
            fin.clocks = false;
            j->sink->done(fin);
        }
        cand_.release();
        F_ = nullptr;
    }

    EngineOptions o_;
    std::thread thread_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<Job>> incoming_;
    std::vector<std::shared_ptr<Job>> live_;   // submitted and not done (cancel)
    bool quit_ = false;
    std::atomic<bool> stopping_{false};
    std::promise<std::string> ready_;   // the load's result: empty, or why it failed
    std::atomic<uint64_t> next_id_{1};
    mutable std::mutex snap_mu_;
    StatusSnapshot snap_;
    // launch thread only
    std::vector<Slot> slots_;
    std::vector<Cached> cached_;
    CacheStatus cstats_;     // the cache's running counts (lookups, hits, evictions, snapshots taken)
    // NIBBLER_GRAPH_MEM=1 (development, as src/gpu's for the Qwen engine): one stderr line whenever the driver's
    // per-thread stack limit (cudaLimitStackSize: grown at a launch to the largest stack a kernel needs, for every
    // thread of the GPU at once, 72 KiB per byte) or the free GPU memory (graph captures, ...) changed by 16 MiB or
    // more since the last line, with the round that did it
    const bool graph_mem_ = std::getenv("NIBBLER_GRAPH_MEM") != nullptr;
    size_t gm_stack_ = 0, gm_free_ = 0;
    void graph_mem(int chunk_rows, int writers) {
        size_t stack = 0, fr = 0, total = 0;
        (void)cudaDeviceGetLimit(&stack, cudaLimitStackSize);
        (void)cudaMemGetInfo(&fr, &total);
        const double d = static_cast<double>(fr) - static_cast<double>(gm_free_);
        if (stack == gm_stack_ && std::abs(d) < 16.0 * 1048576.0) return;
        std::fprintf(stderr, "nano graph mem: round %llu (prompt rows %d, %d slots writing): stack limit %zu B (was %zu), free %.3f GiB (%+.1f MiB)\n",
                     static_cast<unsigned long long>(round_), chunk_rows, writers, stack, gm_stack_, fr / 1073741824.0,
                     gm_free_ ? d / 1048576.0 : 0.0);
        std::fflush(stderr);
        gm_stack_ = stack, gm_free_ = fr;
    }
    Forward* F_ = nullptr;
    uint64_t round_ = 0;
    uint64_t emitted_ = 0;   // tokens delivered so far (the step log)
    // ThinkControl honoured (EngineOptions::think_control; NIBBLER_THINK_CONTROL=0 turns it off, to compare)
    const bool think_ = o_.think_control && !(std::getenv("NIBBLER_THINK_CONTROL") && std::getenv("NIBBLER_THINK_CONTROL")[0] == '0');
    Sampler sampler_;
    std::vector<float> row_ = std::vector<float>(kVocab);
    CandBuffers cand_;
    std::vector<unsigned char> cand_slot_;
    std::vector<int32_t> greedy_, ids_, drafts_;
    std::vector<TokenInfo> infos_;
    std::vector<int> row0_, dr0_, wins_, copy_d_;    // a round's windows: first rows, first drafts, widths, copy drafts
    std::vector<int32_t> rows_, fed_, copy_buf_;      // its rows' ids, the drafts fed, the slots' copy proposals (copy each)
    std::vector<int> avail_;                          // drafts in each slot's copy proposal (0: none)
    RoundCost cost_;                                  // round time by total rows (choose_widths)
    // copy acceptance per draft by match length, all slots together: drafts kept and windows refused (start 4 : 1)
    std::array<double, kCopyBuckets> copy_kept_w_ = {4, 4, 4, 4, 4}, copy_refused_w_ = {1, 1, 1, 1, 1};
    const bool rule_double_ = std::getenv("NIBBLER_NANO_COPY_RULE") && std::string_view(std::getenv("NIBBLER_NANO_COPY_RULE")) == "double";
    bool trace_ = std::getenv("NIBBLER_NANO_COPY_TRACE") != nullptr;   // a line per request on its copy rounds
    // choose_slot: a takeover's loss counts this many times against its reuse (EngineOptions::slot_keep, < 0:
    // NIBBLER_NANO_SLOT_PICK, else kSlotKeep; 0: the earlier rule). NIBBLER_NANO_SLOT_TRACE: a line per request
    const int slot_keep_ = o_.slot_keep >= 0 ? o_.slot_keep
                           : std::getenv("NIBBLER_NANO_SLOT_PICK") ? std::max(0, std::atoi(std::getenv("NIBBLER_NANO_SLOT_PICK"))) : kSlotKeep;
    const bool slot_trace_ = std::getenv("NIBBLER_NANO_SLOT_TRACE") != nullptr;
};

}  // namespace

Result<std::unique_ptr<Engine>> open_engine(const EngineOptions& options) {
    EngineOptions o = options;
    o.max_context = std::clamp(o.max_context, 2, 1 << 21);
    o.prompt_chunk = o.prompt_chunk <= 0 ? 0 : std::min(o.prompt_chunk, 16384);   // 0: auto (run())
    o.slots = std::clamp(o.slots, 1, 32);
    o.snapshots = std::clamp(o.snapshots, 0, 8);
    o.snap_stride = std::max(0, o.snap_stride);
    o.prompt_a8 = std::clamp(o.prompt_a8, 0, 2);
    o.copy = o.copy < kCopyMin ? 0 : std::min(o.copy, 32);
    // every row of a step gets its sampler candidates on the GPU (sample_dev.h): the windows of all slots must fit
    if (const int cap = kCandMaxRows / o.slots - 1; o.copy > cap) {
        std::printf("nano engine: copy %d with %d slots is more rows per step than %d: copy %d\n", o.copy, o.slots, kCandMaxRows, cap);
        o.copy = cap < kCopyMin ? 0 : cap;
    }
    auto e = std::make_unique<NanoEngine>(o);
    FP4_TRY(e->start());
    return std::unique_ptr<Engine>(std::move(e));
}

bool k8_tma_enabled() { return kern::prod8g_tma_enabled(); }

Result<std::unique_ptr<Engine>> open_engine(const Settings& s) {
    EngineOptions o;
    if (!s.model_dir.empty()) o.model_dir = s.model_dir;
    if (s.max_context > 0) o.max_context = s.max_context;
    if (s.prompt_chunk > 0) o.prompt_chunk = s.prompt_chunk;
    if (s.slots > 0) o.slots = s.slots;
    if (s.snap_stride > 0) o.snap_stride = s.snap_stride;
    return open_engine(o);
}

}  // namespace fp4::nano
