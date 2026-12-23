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
#include "src/nano/ctx_fit.h"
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

// Copy windows are 4, 8, 16 or 32 rows (3, 7, 15, 31 drafts; few step shapes, so few decode graphs), and with
// copy_wide 64 or 128 (lever 15, README "Wide copy windows"). Rows, not drafts, are powers of two: kern/prod's K8
// product runs up to 32 rows in one pass over the weights, and a 33-row step (32 drafts) cost 66.9 ms against 53.1 for
// 32 rows (nano_rows, the App's formats; 59.1 since 33 rows take the int8 tiles, weights.cpp k8_loop_rows).
// NIBBLER_NANO_COPY_POW2D=1: the earlier widths of 2, 4, 8, 16, 32 drafts. The
// width is chosen by cost (choose_widths): the tokens a window is expected to keep (the slot's copy acceptance, per
// draft) against the round time its rows add (a running table of round time by the step's total rows), the width (or
// the MTP window) with the most tokens per ms of the whole round wins. NIBBLER_NANO_COPY_RULE=double: the earlier rule
// (the first window of a copy takes kCopyStart drafts, a window kept whole doubles the next one up to the option's
// copy, any refused draft goes back to kCopyStart), to compare.
constexpr int kCopyStart = 4;
constexpr int kChunkShort = 4096, kChunkLong = 8192;   // prompt_chunk 0 (auto): the long one where it fits
// prompt_chunk 0: the long chunk is kept if it fits with this context (or the one asked for, when smaller); a larger
// context asked for is then fitted with the long chunk's work memory counted
constexpr int kChunkLongCtx = 131072;
constexpr int kCopyMin = 2;
// Lever 15: a copy round that kept all of its >= kConfirmDrafts drafts confirms the copy; only a confirmed copy may take
// a wide window (64 or 128 rows), and its windows are priced by the survival of copy runs (CopyRuns) instead of the
// per-draft acceptance, since copies are not geometric: they hold for tens to hundreds of tokens, then break at an edit.
constexpr int kConfirmDrafts = 15;
constexpr double kCopyDecay = 0.97;    // copy acceptance: earlier rounds' counts fade by this per copy round
constexpr int kCopyBuckets = 5;        // copy acceptance by match length: < 8, < 16, < 32, < 64, 64 (CopyIndex::kMaxMatch)
int copy_bucket(int match) { return match < 8 ? 0 : match < 16 ? 1 : match < 32 ? 2 : match < 64 ? 3 : 4; }
// A read keeps a snapshot this many rows before the prompt's end, inside its last piece or where that starts
// (Forward::run_snap: no extra pass): the same prompt again, or a next turn whose history leaves the written tokens
// right after the prompt (a client that drops the thinking), reads only these rows. Every prompt row is read in the
// prompt form (run_snap, also a single row: with the prompt-row options prompt_a8, prompt_moe4 and prompt_t4x2 a
// decode row has other bits), and no piece of a read leaves a single row (the read loop), so a read's last piece has
// 2 rows at least unless the whole read is one row (a conversation that goes on by one token). Every resume from a
// snapshot leaves this many as well, so resumed reads are cut as cold ones are.
constexpr int kTailRest = 2;
// Lever 69: a snapshot where the head the server writes before the conversation ends - <s>, the system prompt, the
// tool list and the settings, up to the first [INST] (src/chat render) - when that is at least this long (the Qwen
// engine's snapshot_root_min): a new conversation behind the same system prompt and tools resumes there, in this slot
// or from a copy in another (choose_slot).
constexpr int kSysMin = 256;
// What a snapshot entry holds (kind_): a point of the conversation (where a read starts, a long read's last chunk
// start, stride and fork points; thinned by spread, lever 32), the tail of a read (kTailRest before its end; replaces
// only other tails), the end of the system head (kSysMin; the slot's guard, never thinned while it is there unless it
// is the slot's only entry, `snapshots` 1).
enum : uint8_t { kPoint = 0, kTail = 1, kSys = 2 };
constexpr double kRowPriorMs = 1.0;    // round time per extra row where the table has no measurement yet
// past 32 rows: nano_rows, the App's formats, one slot: 32 / 65 / 96 / 128 rows 53.1 / 80.3 / 98.8 / 110.6 ms (the
// experts the rows share), so a wide window is not priced out before it was ever tried (lever 15)
constexpr double kWideRowPriorMs = 0.6;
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
        if (has_lo) return ms_[static_cast<size_t>(lo)] + extra(lo, rows);
        if (has_hi) return std::max(1.0, ms_[static_cast<size_t>(hi)] - kRowPriorMs * (hi - rows));
        return kBasePriorMs + extra(0, rows);
    }

private:
    // the prior's time from rows a to rows b > a
    static double extra(int a, int b) {
        const int narrow = std::max(0, std::min(b, 32) - a);
        return kRowPriorMs * narrow + kWideRowPriorMs * (b - a - narrow);
    }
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

// Lever 15: how long a confirmed copy goes on. A copy run is the tokens a slot copies in one piece: consecutive copy
// rounds that each kept all of >= kConfirmDrafts drafts, up to the round that refuses one. Its survival S(age, x) =
// P(run >= age + x | run >= age) mixes a Pareto prior, (age + c) / (age + x + c) worth kPriorRuns runs, with the runs
// the engine has seen end (all slots, the newest kMax). The prior's c is the Qwen engine's (its wide round policy, the
// same App tests); this engine's own runs replace it as they come.
class CopyRuns {
public:
    void observe(int length) {
        if (length <= 0) return;
        len_[static_cast<size_t>(n_ % kMax)] = length;
        ++n_;
    }
    double survive(int age, int x) const {
        if (x <= 0) return 1.0;
        double num = kPriorRuns * (age + kC) / (age + x + kC), den = kPriorRuns;
        for (int i = 0, m = n_ < kMax ? n_ : kMax; i < m; ++i)
            if (len_[static_cast<size_t>(i)] >= age) den += 1.0, num += len_[static_cast<size_t>(i)] >= age + x ? 1.0 : 0.0;
        return num / den;
    }
    // tokens a window of d drafts gives a copy run of this age: 1 + sum over its drafts of the chance the run gets there
    double window_tokens(int age, int d) const {
        double t = 1;
        for (int x = 1; x <= d; ++x) t += survive(age, x);
        return t;
    }

private:
    static constexpr int kMax = 64;
    static constexpr double kC = 16.0, kPriorRuns = 2.0;
    std::array<int, kMax> len_{};
    int n_ = 0;
};

// Lever 56 (option mtp_auto): how often draft j is kept, by the bin of its own probability under the head (the softmax
// of its logit over the hot ids, forward.h mtp_prob), given the drafts before it were kept (acc / tot); and how often
// draft j is kept given draft j - 1 was, by the bin of draft j - 1's probability (nacc / ntot: the look-ahead before
// draft j's pass, whose probability is not known yet). The counts start from the replay's tables (tools/nano/
// mtp_replay.py on records of code and prose, greedy and sampled, README "Draft depth by the drafts' probability") as
// kPriorN observations per bin and learn from every MTP window; past kCap observations a bin's counts halve, so they
// follow a change of text.
class DepthTables {
public:
    static constexpr int kDepth = 3, kBins = 10;
    DepthTables() {
        for (int j = 0; j < kDepth; ++j)
            for (int b = 0; b < kBins; ++b) {
                acc_[j][b] = kPriorN * kPrior[j][b], tot_[j][b] = kPriorN;
                nacc_[j][b] = kPriorN * kAhead[j][b], ntot_[j][b] = kPriorN;
            }
    }
    static int bin(float p) {
        int b = 0;
        while (b + 1 < kBins && p >= kEdge[static_cast<size_t>(b + 1)]) ++b;
        return b;
    }
    double a(int j, float p) const { return acc_[j][bin(p)] / tot_[j][bin(p)]; }
    double ahead(int j, float prev) const { return nacc_[j][bin(prev)] / ntot_[j][bin(prev)]; }
    // A window's `fed` drafts with probabilities p, the first `kept` of them kept (the drafts after a refused one were
    // never checked).
    void learn(const float* p, int fed, int kept) {
        for (int j = 0; j < fed && j < kDepth && j <= kept; ++j) {
            const double ok = j < kept ? 1.0 : 0.0;
            add(acc_[j][bin(p[j])], tot_[j][bin(p[j])], ok);
            if (j > 0) add(nacc_[j][bin(p[j - 1])], ntot_[j][bin(p[j - 1])], ok);
        }
    }

private:
    static void add(double& a, double& t, double ok) {
        a += ok, t += 1;
        if (t > kCap) a *= 0.5, t *= 0.5;
    }
    static constexpr double kPriorN = 8, kCap = 4096;
    static constexpr std::array<float, kBins + 1> kEdge = {0.f, .3f, .5f, .6f, .7f, .8f, .9f, .95f, .98f, .995f, 2.f};
    // acceptance by bin from the records (draft 1, 2, 3; mtp_replay.py tables on the four records of 2026-12-23: code
    // and prose, greedy and sampled, 19,770 positions; recorded again on lever 46's hot set with its ring, which keeps
    // more of the drafts in every bin)
    static constexpr double kPrior[kDepth][kBins] = {
        {0.120, 0.258, 0.397, 0.465, 0.557, 0.646, 0.734, 0.822, 0.880, 0.988},
        {0.113, 0.254, 0.368, 0.414, 0.548, 0.636, 0.713, 0.774, 0.874, 0.983},
        {0.145, 0.266, 0.343, 0.435, 0.500, 0.623, 0.695, 0.756, 0.869, 0.974},
    };
    // look-ahead: draft j kept given draft j - 1 was, by draft j - 1's bin (row 0 unused)
    static constexpr double kAhead[kDepth][kBins] = {
        {0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
        {0.412, 0.446, 0.440, 0.510, 0.472, 0.543, 0.533, 0.552, 0.625, 0.819},
        {0.369, 0.404, 0.505, 0.506, 0.536, 0.512, 0.551, 0.631, 0.645, 0.767},
    };
    double acc_[kDepth][kBins], tot_[kDepth][kBins], nacc_[kDepth][kBins], ntot_[kDepth][kBins];
};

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
    bool one_call = false;             // RequestSpec::one_call: a [TOOL_CALLS] in a call's arguments ends the request
    bool think_calls = true;           // RequestSpec::think_calls: a [TOOL_CALLS] in the thinking opens a call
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
    int32_t sys = -1;               // the end of the system head (kSysMin) when the read passes it, else -1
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
    int run_age = 0;                             // lever 15: tokens of the confirmed copy run so far (0: not confirmed)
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
    CallPlace place = CallPlace::outside;   // one_call: where the reply stands in a call (engine_api.h call_place)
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

// Where a request starts in a slot: from the slot's own position (live), a snapshot, a copy of another slot's
// snapshot and the cache entries below it, or position 0.
struct Pick {
    int r = 0;        // the first position read
    int snap = -1;    // the snapshot restored, -1: none
    int m = 0;        // tokens shared with the slot's cached ones (snapshots past it are stale afterwards)
    int lost = 0;     // tokens of the slot's idle conversation past m: gone when the request takes the slot
    bool live = false;
    // lever 69: r comes from slot copy_src's snapshot copy_k (copy_m: the tokens the prompt shares with that slot);
    // own_r: where the request would have started from the slot's own state (the cache's counters)
    int copy_src = -1, copy_k = -1, copy_m = 0, own_r = 0;
};

// A resume point in some slot for a request (best_copy): its snapshot k at position q, m tokens shared with it.
struct CopyFrom {
    int src = -1, k = -1, q = 0, m = 0;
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
        j->one_call = spec.one_call;
        j->think_calls = spec.think_calls;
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

    // How a request ends with token id as its generated-th, the slot at fed_pos once it is fed (none: nullopt);
    // place: where the reply stands in a call before id (one_call).
    std::optional<FinishReason> ends(const Job& j, int32_t id, int32_t generated, int fed_pos, CallPlace place) const {
        if (std::find(o_.end_ids.begin(), o_.end_ids.end(), id) != o_.end_ids.end() ||
            std::find(j.stop_ids.begin(), j.stop_ids.end(), id) != j.stop_ids.end() || (j.one_call && second_call(place, id)))
            return FinishReason::stop;
        if ((j.max_tokens > 0 && generated >= j.max_tokens) || fed_pos + 1 > o_.max_context) return FinishReason::length;
        return std::nullopt;
    }

    // Delivers slot i's token; fed_pos: the slot's position once it is fed (the context limit). False when the request
    // ended with it.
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
        if (const auto why = ends(j, id, l.generated, fed_pos, l.place)) {
            finish(i, *why);
            return false;
        }
        l.place = call_place(l.place, id, j.think_calls);
        return true;
    }

    // ThinkControl: ids the engine writes after the token being delivered.
    static void force(Slot& l, std::span<const int32_t> ids) {
        if (l.fq_at >= l.fq.size()) l.fq.clear(), l.fq_at = 0;
        l.fq.insert(l.fq.end(), ids.begin(), ids.end());
    }

    // The reply's state after a delivered token, as src/chat's Parser moves it (markers [THINK] [/THINK] [TOOL_CALLS]
    // [ARGS], </s> ends it; a [TOOL_CALLS] in the thinking only where RequestSpec::think_calls); `after` follows a
    // [/THINK] that leaves the thinking. (A call the parser turns into text, a name no client offered, is a call here.)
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
                } else if (id == tk::kToolCalls && (l.reply == R::content || l.job->think_calls)) l.reply = R::name;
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
            CallPlace place = l.place;
            for (int k = 0; k < keep; ++k) {
                if (ends(j, ids_[static_cast<size_t>(k)], l.generated + k + 1, p0 + k + 1, place)) keep = k + 1;
                place = call_place(place, ids_[static_cast<size_t>(k)], j.think_calls);
            }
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
                l.copy_width = kept == D ? std::min(o_.copy, std::max(l.copy_width, next_width(D))) : kCopyStart;
                const size_t b = static_cast<size_t>(copy_bucket(l.copy_match));
                copy_kept_w_[b] = copy_kept_w_[b] * kCopyDecay + kept;
                copy_refused_w_[b] = copy_refused_w_[b] * kCopyDecay + (kept < D && keep == static_cast<int>(ids_.size()) ? 1 : 0);
                ++l.copy_rounds, l.copy_offered += D, l.copy_kept += kept;
                if (l.copy_pred) l.pred_kept += kept;
                // lever 15: a window kept whole (15+ drafts) confirms the copy and adds to its run; a refused draft ends
                // the run, whose length the survival model learns
                if (kept == D && D >= kConfirmDrafts) {
                    l.run_age += keep;
                } else {
                    if (l.run_age > 0 && kept < D && keep == static_cast<int>(ids_.size())) runs_.observe(l.run_age + kept);
                    l.run_age = 0;
                }
            } else if (W > 1 && o_.mtp_auto && fedp_.size() == drafts.size()) {
                // lever 56: the tables learn the window's drafts (not when ThinkControl's own ids were fed); mtp_q the
                // first draft's acceptance, which the copy choice weighs as with mtp 1
                const int d0 = dr0_[static_cast<size_t>(s)];
                int matched = 0;
                while (matched < W - 1 && matched < static_cast<int>(ids_.size()) && ids_[static_cast<size_t>(matched)] == drafts[static_cast<size_t>(d0 + matched)]) ++matched;
                if (!dforced_[static_cast<size_t>(s)]) dt_.learn(fedp_.data() + d0, W - 1, matched);
                l.mtp_q = 0.9 * l.mtp_q + 0.1 * (matched > 0 ? 1.0 : 0.0);
            } else if (W > 1) {
                l.mtp_q = 0.9 * l.mtp_q + 0.1 * static_cast<double>(std::max(0, keep - 1)) / (W - 1);
            }
            if (copy_d.empty() || copy_d[static_cast<size_t>(s)] == 0) {   // a round without a copy window ends a copy run
                if (l.run_age > 0) runs_.observe(l.run_age);
                l.run_age = 0;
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
        int D = std::min(copy_max_, room);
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
        const int D = width_below(std::min({l.copy_width, avail, o_.copy}));
        return D >= kCopyMin && D > n_mtp ? D : 0;
    }
    // The copy widths in drafts: windows of 4, 8, 16, .. rows (3, 7, 15, .. drafts); NIBBLER_NANO_COPY_POW2D=1: 2, 4,
    // 8, .. drafts (the widths before lever 15)
    int first_width() const { return pow2d_ ? kCopyMin : 3; }
    int next_width(int d) const { return pow2d_ ? 2 * d : 2 * d + 1; }
    int width_below(int d) const { return pow2d_ ? pow2_below(d) : d < 3 ? 0 : pow2_below(d + 1) - 1; }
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
            // lever 15 (copy_wide): a confirmed copy is priced by the survival of copy runs, and may take a wide window
            const bool conf = wide_ > 0 && l.run_age > 0;
            const int dmax = std::min(avail_[k], conf ? copy_max_ : o_.copy);
            double best = E / cost_.at(R), best_e = 0;
            int best_d = 0;
            for (int D = first_width(); D <= dmax && R - W + D + 1 <= step_rows_; D = next_width(D)) {
                if (D <= N) continue;
                const double e = conf ? runs_.window_tokens(l.run_age, D) : window_tokens(p, D);
                const double v = (E - e0 + e) / cost_.at(R - W + D + 1);
                if (v > best) best = v, best_d = D, best_e = e;
            }
            if (best_d > 0) {
                E += best_e - e0;
                R += best_d + 1 - W;
                copy_d_[k] = best_d;
            }
        }
    }

    // Lever 56 (mtp_auto). A round's drafts are chosen pass by pass inside Forward::draft (depth_more is its `more`),
    // then the windows (depth_windows). Draft j of a slot is fed when the chance that it and the drafts before it are
    // kept (dt_ by their probabilities) beats the recent rate of tokens per ms times the verify row it adds
    // (step_cost_); a deeper pass runs for a slot when the look-ahead chance of its next draft beats the rate times that
    // pass's share (pass_cost_) and the row. The rate is that of rounds without a copy window: what a drafted token saves
    // where no copy runs. The copy windows are chosen after the first pass as with mtp 1 (choose_widths with windows
    // of 2 rows; their slots draft no deeper).
    void depth_start(std::span<const int> who, int N) {
        const size_t ns = who.size();
        dprob_.assign(ns * static_cast<size_t>(N), 0.f);
        dmade_.assign(ns, 0);
        dchain_.assign(ns, 1.0);
        dforced_.assign(ns, 0);
        dtest_.assign(ns, -1);
        for (size_t q = 0; q < ns; ++q) {
            const Slot& l = slots_[static_cast<size_t>(who[q])];
            dforced_[q] = l.forced_left() > 0;
            if (o_.test_depth) dtest_[q] = std::min(N, o_.test_depth(l.job->id, l.generated));
        }
        dpass_k_ = -1, dpass_n_ = 0, drows_ = 0;
    }
    template <class PlanCopies>
    bool depth_more(std::span<const int> who, int s, int k, float p, PlanCopies& plan_copies) {
        const Clock::time_point now = Clock::now();
        const size_t ns = who.size();
        if (k != dpass_k_) {   // the first call after a pass
            if (k > 0 && dpass_n_ > 0) pass_cost_.add(dpass_n_, ms_between(dcb_, now));   // that pass ran dpass_n_ rows
            if (k == 0) {
                plan_copies(1, 2);
                drows_ = 0;
                for (size_t q = 0; q < ns; ++q) drows_ += copy_d_[q] > 0 ? copy_d_[q] + 1 : 1;
            }
            dpass_k_ = k, dpass_n_ = 0;
        }
        const size_t si = static_cast<size_t>(s);
        const Slot& l = slots_[static_cast<size_t>(who[si])];
        bool go = false;
        if (copy_d_[si] > 0) {
            go = false;
        } else if (dforced_[si]) {   // ThinkControl's own ids become the drafts: room for all of them
            go = l.forced_left() > static_cast<size_t>(k + 1);
        } else if (dtest_[si] >= 0) {
            go = k + 1 < dtest_[si];
        } else {
            const double R = rate_tok_ / rate_ms_;
            const double c = dchain_[si] * dt_.a(k, p);   // draft k and those before it kept
            if (c > R * (step_cost_.at(drows_ + 1) - step_cost_.at(drows_))) {
                ++drows_;
                dchain_[si] = c;
                const double pass = dpass_n_ == 0 ? pass_cost_.at(1) : pass_cost_.at(dpass_n_ + 1) - pass_cost_.at(dpass_n_);
                go = c * dt_.ahead(k + 1, p) > R * (pass + step_cost_.at(drows_ + 1) - step_cost_.at(drows_));
            }
        }
        if (go) ++dpass_n_;
        dcb_ = Clock::now();
        return go;
    }
    // The drafts each slot's MTP window feeds (wins_): by chance of being kept, all slots together, while a draft beats
    // the rate times the row it adds; ThinkControl's own ids all.
    void depth_windows(std::span<const int> who, int N) {
        const size_t ns = who.size();
        const double R = rate_tok_ / rate_ms_;
        dcand_.clear();
        int rows = 0;
        std::array<int, 32> fed{};
        for (size_t q = 0; q < ns; ++q) {
            if (copy_d_[q] > 0) {
                rows += copy_d_[q] + 1;
                continue;
            }
            ++rows;
            if (dtest_[q] >= 0 && !dforced_[q]) {
                fed[q] = std::min(dmade_[q], dtest_[q]);
                rows += fed[q];
                continue;
            }
            if (dforced_[q]) {
                fed[q] = std::min(dmade_[q], static_cast<int>(std::min<size_t>(static_cast<size_t>(N), slots_[static_cast<size_t>(who[q])].forced_left())));
                rows += fed[q];
                continue;
            }
            double c = 1.0;
            for (int j = 0; j < dmade_[q]; ++j) {
                c *= dt_.a(j, dprob_[q * static_cast<size_t>(N) + static_cast<size_t>(j)]);
                dcand_.push_back({c, static_cast<int>(q), j});
            }
        }
        std::sort(dcand_.begin(), dcand_.end(), [](const DCand& a, const DCand& b) { return a.c > b.c; });
        for (const DCand& d : dcand_) {
            if (fed[static_cast<size_t>(d.s)] != d.j || rows + 1 > step_rows_) continue;
            if (d.c > R * (step_cost_.at(rows + 1) - step_cost_.at(rows))) ++fed[static_cast<size_t>(d.s)], ++rows;
        }
        for (size_t q = 0; q < ns; ++q)
            if (copy_d_[q] == 0) wins_[q] = 1 + fed[q];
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
        // the latest snapshot inside the shared part with at least kTailRest tokens left (cut as a cold read is)
        for (int k = 0; k < F_->snapshots(); ++k) {
            const int q = F_->snap_pos(i, k);
            if (q >= 1 && q <= p.m && q <= static_cast<int>(T) - kTailRest && q > p.r) p.r = q, p.snap = k;
        }
        return p;
    }

    // Lever 69 (the Qwen engine's ConvCache::find, which matches every conversation, cached or running): the latest
    // snapshot of any slot at or before the part job j shares with that slot's tokens - its idle conversation, or the
    // prompt of the request running there (a slot writes only at and past its position, so the cache entries below
    // its snapshots stay those of their tokens) - with at least kTailRest tokens left; the same salt only.
    CopyFrom best_copy(const Job& j) const {
        CopyFrom best;
        if (!o_.cache || !j.cache) return best;
        const int T = static_cast<int>(j.ids.size()), K = F_->snapshots();
        for (size_t s = 0; s < slots_.size(); ++s) {
            const std::vector<int32_t>* ids = nullptr;
            if (const std::shared_ptr<Job>& r = slots_[s].job) {
                if (r->cache && r->salt == j.salt) ids = &r->ids;
            } else if (cached_[s].valid && cached_[s].salt == j.salt) {
                ids = &cached_[s].ids;
            }
            if (!ids) continue;
            int top = 0;   // only a slot with a snapshot past the best so far needs the comparison
            for (int k = 0; k < K; ++k) top = std::max(top, F_->snap_pos(static_cast<int>(s), k));
            if (top <= best.q) continue;
            const size_t lim = std::min(ids->size(), j.ids.size());
            size_t m = 0;
            while (m < lim && (*ids)[m] == j.ids[m]) ++m;
            for (int k = 0; k < K; ++k) {
                const int q = F_->snap_pos(static_cast<int>(s), k);
                if (q >= 1 && q <= static_cast<int>(m) && q <= T - kTailRest && q > best.q) best = {static_cast<int>(s), k, q, static_cast<int>(m)};
            }
        }
        return best;
    }

    // The free slot for job j (slot_pick.h): the reused tokens against what taking the slot destroys of its idle
    // conversation, slot_keep_ times (0: the earlier rule, the most reused tokens); else an empty slot, then the least
    // recently used one (other conversations stay cached longest). Lever 69: that fallback may start from a copy of
    // another slot's snapshot (best_copy) instead of reading from 0, so a new conversation behind a shared system
    // prompt keeps the other conversations where they are (the Qwen engine shares the pages instead; here each slot
    // has its own cache region). The earlier rule takes no copies (it is kept to compare).
    int choose_slot(const Job& j, Pick& out) const {
        std::array<SlotCand, 32> c{};
        std::array<Pick, 32> p{};
        const size_t S = slots_.size();
        const CopyFrom cp = slot_keep_ > 0 ? best_copy(j) : CopyFrom{};
        for (size_t i = 0; i < S; ++i) {
            if (slots_[i].job) continue;
            p[i] = pick_for(static_cast<int>(i), j);
            const Cached& a = cached_[i];
            c[i] = SlotCand{true, !a.valid || a.ids.empty(), p[i].r, p[i].lost, a.used, cp.src == static_cast<int>(i) ? 0 : cp.q};
        }
        const int best = pick_slot(std::span<const SlotCand>(c.data(), S), slot_keep_);
        if (best < 0) return best;
        out = p[static_cast<size_t>(best)];
        // pick_slot gives the copy to the fallback only, and only when it reuses more than the slot's own state
        if (cp.src >= 0 && cp.src != best && cp.q > out.r) {
            out.own_r = out.r;
            out.r = cp.q, out.snap = -1, out.live = false;
            out.copy_src = cp.src, out.copy_k = cp.k, out.copy_m = cp.m;
        }
        return best;
    }

    // The fork point is taken only this far past where the read starts (an eighth of the stride, at least 16: 1,024
    // at 8,192, the Qwen engine's kForkMin; closer, the next question reads little anyway) and before the last token.
    int fork_min() const { return std::max(16, o_.snap_stride / 8); }

    // The entry the thinning never takes (README "Which entry"): the slot's system head end (new conversations come
    // back to it), else its lowest snapshot (the conversation's first). -1: none.
    int guard(int i) const {
        const int K = F_->snapshots();
        int lo = -1;
        for (int k = 0; k < K; ++k) {
            const int q = F_->snap_pos(i, k);
            if (q < 0) continue;
            if (kind_[static_cast<size_t>(i * K + k)] == kSys) return k;
            if (lo < 0 || q < F_->snap_pos(i, lo)) lo = k;
        }
        return lo;
    }

    // With every entry of slot i taken: the one a new snapshot at b replaces, never the guard (unless it is the only
    // entry; `g` >= 0: that entry, a system head end planned for this chunk) nor `except` (an entry already planned for
    // this chunk). Of all kinds: the one whose neighbours, b counted,
    // lie closest together (of equal gaps the lowest; position 0 counts as the lowest's left neighbour), so the kept
    // ones stay spread over the conversation and an edit anywhere in it finds one near (lever 32; with 2 per slot this
    // is the newer one). tails_only: the lowest tail - the newer ones are where this turn's read started (the last
    // turn's tail) and the next turn's resume point, the snapshots its client most likely comes back to (review of
    // lever 68: the spread rule kept an old tail and dropped the read start). -1: none.
    int thin(int i, int b, int except, bool tails_only, int g = -1) const {
        const int K = F_->snapshots();
        if (g < 0) g = guard(i);
        if (tails_only) {
            int dst = -1;
            for (int k = 0; k < K; ++k) {
                const int q = F_->snap_pos(i, k);
                if (q < 0 || k == except || (k == g && K > 1) || kind_[static_cast<size_t>(i * K + k)] != kTail) continue;
                if (dst < 0 || q < F_->snap_pos(i, dst)) dst = k;
            }
            return dst;
        }
        std::array<std::pair<int, int>, 9> e;   // (position, entry; -1: the new one), by position
        int n = 0;
        for (int k = 0; k < K; ++k)
            if (F_->snap_pos(i, k) >= 0) e[static_cast<size_t>(n++)] = {F_->snap_pos(i, k), k};
        e[static_cast<size_t>(n++)] = {b, -1};
        std::sort(e.begin(), e.begin() + n);
        int dst = -1, gap = 0;
        for (int s = 0; s < n; ++s) {
            const int k = e[static_cast<size_t>(s)].second;
            if (k < 0 || k == except || (k == g && K > 1)) continue;
            const int left = s > 0 ? e[static_cast<size_t>(s - 1)].first : 0, right = e[static_cast<size_t>(s + 1 < n ? s + 1 : s)].first;
            if (dst < 0 || right - left < gap) dst = k, gap = right - left;
        }
        return dst;
    }

    // Where a snapshot of slot i at position b goes: -2 when an entry holds b already; an empty entry (not `except`);
    // else thin()'s choice. -1: none.
    int entry_for(int i, int b, int except) const {
        const int K = F_->snapshots();
        int dst = -1;
        for (int k = 0; k < K; ++k) {
            const int q = F_->snap_pos(i, k);
            if (q == b) return -2;
            if (q < 0 && dst < 0 && k != except) dst = k;
        }
        return dst >= 0 || K <= 0 ? dst : thin(i, b, except, false);
    }

    // A snapshot of slot i at its position, of `kind`, unless one is there (a system head end there makes it the
    // guard): entry_for's entry (a tail: tail_entry's), never `except`. False on a GPU error.
    bool keep_snapshot(int i, uint8_t kind, int except = -1) {
        const int K = F_->snapshots(), b = F_->pos(i);
        if (K <= 0 || b < 1) return true;
        const int dst = kind == kTail ? tail_entry(i, b, except) : entry_for(i, b, except);
        if (dst == -2 && kind == kSys)
            for (int k = 0; k < K; ++k)
                if (F_->snap_pos(i, k) == b) kind_[static_cast<size_t>(i * K + k)] = kSys;
        if (dst < 0) return true;
        const bool had = F_->snap_pos(i, dst) >= 0;
        kind_[static_cast<size_t>(i * K + dst)] = kind;
        if (F_->snapshot(i, dst)) return ++cstats_.snapshots_taken, cstats_.snapshots_thinned += had, true;
        F_->drop_snap(i, dst);
        return false;
    }

    // The entry for a read's tail at position `at` (kTailRest before its end): an empty one (not `except`), else the
    // slot's lowest tail other than the guard (thin(); `g` >= 0: the guard is that entry, the system head end planned in
    // the same chunk), else none (-1). A tail never thins the others: they mark points along the conversation (the
    // system head end, where reads start, stride and fork points) that later questions and edits come back to, while a
    // tail serves mainly the next request.
    int tail_entry(int i, int at, int except, int g = -1) const {
        const int K = F_->snapshots();
        int dst = -1;
        for (int k = 0; k < K; ++k) {
            const int q = F_->snap_pos(i, k);
            if (q == at) return -1;
            if (q < 0 && dst < 0 && k != except) dst = k;
        }
        return dst >= 0 || K <= 0 ? dst : thin(i, at, except, true, g);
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

    // A new request in slot i: from the slot's position, a snapshot, a copy of another slot's snapshot (lever 69), or
    // position 0.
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
        // the drafts' hot set takes the prompt's ids outside it (a topic word the reply will repeat), the prediction's last
        // (forward.h hot_note; nothing without mtp_hot's ring)
        if (o_.mtp > 0) {
            F_->hot_note(l.job->ids);
            F_->hot_note(l.job->prediction);
        }
        l.device_greedy = l.job->sp.temperature <= 0.0f && !(l.job->sp.penalized() && l.job->sp.last_n > 0);
        l.place = call_place_start(l.job->ids);
        l.reply = o_.test_think_open && l.job->think ? Slot::Reply::reasoning : Slot::Reply::content;
        {   // head_screen: the margin the slot's choice needs (choose_and_emit: device argmax, or candidates with top_p 1)
            const SampleParams& sp = l.job->sp;
            const bool whole = sp.penalized() || l.job->top_logprobs >= 0 || (sp.top_p < 1.0f && sp.top_k > 0);
            F_->screen(i, Forward::screen_margin(l.device_greedy, sp.temperature, sp.min_p, sp.top_p, whole));
        }
        const int K = F_->snapshots(), T = static_cast<int>(l.job->ids.size());
        for (int k = 0; k < K; ++k)   // past the shared tokens they hold another conversation's state
            if (F_->snap_pos(i, k) > p.m) F_->drop_snap(i, k);
        int from = p.snap;   // the entry the read resumes from
        Result<void> r{};
        if (p.copy_src >= 0) {
            bool copied = false;
            // lever 69: the source's cache entries below the snapshot and the snapshot into one of this slot's entries
            // (it stays there: the slot can be the source of the next copy, and keeps the guard a system head end is),
            // then a restore from it: about 10 KB a token and 28.4 MB on the GPU, against reading those tokens again
            from = entry_for(i, p.r, -1);
            if (from >= 0) {
                cstats_.snapshots_thinned += F_->snap_pos(i, from) >= 0;
                kind_[static_cast<size_t>(i * K + from)] = kind_[static_cast<size_t>(p.copy_src * K + p.copy_k)];
                r = F_->copy_rows(p.copy_src, i, p.r);
                if (r) r = F_->copy_snap(p.copy_src, p.copy_k, i, from);
                copied = static_cast<bool>(r);
            } else if (from == -2) {   // an entry of this slot holds that position already (its own tokens up to there)
                for (int k = 0; k < K; ++k)
                    if (F_->snap_pos(i, k) == p.r) from = k;
            } else {
                r = fail("no snapshot entry for a copy");
            }
            if (r) r = F_->restore(i, from);
            cstats_.forks += copied && r;   // copies made (not an entry the slot had already, not a failed one)
        } else {
            r = p.live ? Result<void>{} : p.snap >= 0 ? F_->restore(i, p.snap) : F_->reset(i);
        }
        // a tail a long read starts from marks where that turn begins (a document, a long tool result): a point now,
        // which later tails do not replace (review of lever 68)
        if (r && from >= 0 && T - p.r > o_.prompt_chunk && kind_[static_cast<size_t>(i * K + from)] == kTail)
            kind_[static_cast<size_t>(i * K + from)] = kPoint;
        Cached& c = cached_[static_cast<size_t>(i)];
        if (o_.cache && l.job->cache) {   // counted as the Qwen engine counts (cache_prompt false: no lookup)
            ++cstats_.lookups;
            if (p.r > 0) ++cstats_.hits, cstats_.tokens_reused += p.r;
        }
        // another conversation takes the slot: all of the idle one, or (a takeover for a snapshot inside a shared part)
        // what it held past that part, which its owner's next turn reads again (evictions_branched); a copy counts the
        // slot's own reuse
        const int own = p.copy_src >= 0 ? p.own_r : p.r;
        if (c.valid && !c.ids.empty() && (own == 0 || p.lost > 0)) ++cstats_.evictions, cstats_.evictions_branched += own > 0;
        if (slot_trace_) {
            const std::string from_copy = p.copy_src >= 0 ? std::format(" (a copy of slot {}'s snapshot, shares {} with it)", p.copy_src, p.copy_m) : "";
            std::printf("nano slot: request %llu (%zu ids) -> slot %d: reads from %d%s (shares %d), drops %d tokens of an idle conversation%s\n",
                        static_cast<unsigned long long>(l.job->id), l.job->ids.size(), i, p.r, from_copy.c_str(), p.m, c.valid ? p.lost : 0,
                        p.live ? " (live)" : ""), std::fflush(stdout);
        }
        c.valid = false;
        c.used = round_;
        l.reused = l.prefill_done = l.cut = p.r;
        // snap_stride's fork point (the Qwen engine's, src/engine README "Snapshots along long reads"): where this
        // prompt leaves the slot's cached tokens (with a copy: the source's), when that lies well past where the read
        // starts, so the next prompt that shares it (a third question about the same document) resumes right there. The
        // cut costs a shorter chunk (its weights read once more), not bits (every row has the bits it has alone)
        const int fm = p.copy_src >= 0 ? p.copy_m : p.m;
        l.fork = o_.snap_stride > 0 && o_.cache && l.job->cache && fm - p.r >= fork_min() && fm < T - 1 ? fm : -1;
        // lever 69: the end of the system head (the first [INST]), a snapshot point when the read passes it
        l.sys = -1;
        if (o_.cache && l.job->cache) {
            const auto inst = std::find(l.job->ids.begin(), l.job->ids.end(), tk::kInst);
            const int s = static_cast<int>(inst - l.job->ids.begin());
            if (inst != l.job->ids.end() && s >= kSysMin && s > p.r && s <= T - kTailRest) l.sys = s;
        }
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
        po.expert_s2 = o_.moe_sparse && o_.expert_s2;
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
        fo.mtp_prob = o_.mtp_auto && o_.mtp > 0;
        fo.mtp_hot = o_.mtp_hot;
        fo.copy = copy_max_;
        fo.step_rows = step_rows_;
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
        // 8,192), or with ctx_strict an error (ctx_fit.h). The reserve covers what the process takes beyond the arena
        // after this point (kernel code loaded at first use, graph captures, the driver's stack: 0.14-0.21 GiB at
        // -Best, README "Context"; unified memory keeps kFitUnifiedKeep more for what is not counted there); the
        // load's staging is freed after the load and stays free as headroom (1 GiB until 2026-12-20, when the dsa stack
        // fix had freed the 0.9 GiB the driver's stack took of it)
        {
            // On unified memory (the DGX Spark) MemAvailable less the pinned host memory the load takes, one pool there,
            // and less kFitUnifiedKeep; elsewhere what CUDA and the share have free (ctx_fit.h says why)
            FitMemory fm;
            fm.unified = gpu::device().unified_memory;
            fm.share = gpu::device().share_bytes;
            if (auto used = gpu::adapter_dedicated_used()) fm.used = *used;
            size_t cf = 0, ct = 0;
            if (cudaMemGetInfo(&cf, &ct) != cudaSuccess) cf = 0, (void)cudaGetLastError();
            fm.cuda_free = cf;
            fm.pinned = plan->pinned_bytes();
            const uint64_t free_b = o_.test_gpu_free ? o_.test_gpu_free : fit_free(fm);
            constexpr uint64_t kFitReserve = 512ull << 20;
            const uint64_t budget = fit_budget(fm, free_b, kFitReserve);   // the plan made below pins the same
            uint64_t fixed = plan->device_bytes() + plan->stage_bytes();
            if (auto_chunk) {   // the f16 scratch of a longer chunk: at most (kChunkLong - kChunkShort) rows x 4,096 x 2 bytes more
                const uint64_t h16_more = h16_chunk ? static_cast<uint64_t>(kChunkLong - kChunkShort) * 4096 * 2 : 0;
                const auto need_long = [&](int ctx) {
                    ForwardOptions t = fo;
                    t.max_chunk = kChunkLong;
                    t.max_context = ctx;
                    return fixed + h16_more + Forward::device_bytes(t);
                };
                if (fit_long_chunk(fo.max_context, kChunkLongCtx, o_.ctx_strict, budget, need_long)) {
                    if (h16_chunk) {
                        po.h16_rows = kChunkLong;
                        auto p2 = make_plan(o_.model_dir, po);
                        if (!p2) return ready.set_value(p2.error().message);
                        plan = std::move(p2);
                        fixed = plan->device_bytes() + plan->stage_bytes();
                    }
                    o_.prompt_chunk = fo.max_chunk = kChunkLong;
                }
            }
            auto need = [&](int ctx) {
                ForwardOptions t = fo;
                t.max_context = ctx;
                return fixed + Forward::device_bytes(t);
            };
            const FitChoice fit = fit_context(fo.max_context, budget, fm.unified, o_.ctx_strict, need);
            if (fit.largest != fo.max_context) {
                constexpr double kGiB = 1073741824.0;
                // The figures behind the choice. Unified: MemAvailable, and cudaMemGetInfo's figure beside it, which
                // leaves the page cache out (issue 8's reports carry both); then the pinned memory taken off it first
                const std::string source = o_.test_gpu_free ? std::string()
                                           : fm.used        ? std::format(" (MemAvailable; cudaMemGetInfo {:.2f} GiB)", cf / kGiB)
                                                            : std::string(" (cudaMemGetInfo: no MemAvailable)");
                const uint64_t kept = kFitReserve + (fm.unified ? kFitUnifiedKeep : 0);
                const std::string mem = !fm.unified ? std::format("{:.2f} GiB free", free_b / kGiB)
                                                    : std::format("{:.2f} GiB free{}, {:.2f} GiB of it for pinned host memory",
                                                                  free_b / kGiB, source, fm.pinned / kGiB);
                const std::string why = std::format("{}, {:.1f} GiB kept free; weights {:.2f} GiB with the load's staging {:.2f} GiB, "
                                                    "caches {} bytes per token x {} slots, snapshots {:.2f} GiB",
                                                    mem, kept / kGiB, fixed / kGiB, plan->stage_bytes() / kGiB, per_token, o_.slots,
                                                    static_cast<double>(Forward::snapshot_bytes(fo)) * fo.snapshots * o_.slots / kGiB);
                if (fit.refuse) {
                    // what the user can do about it: on Windows the share to set (the bytes in use now plus the start's)
#ifdef _WIN32
                    const std::string advice =
                        std::format("Give the GPU a larger memory share (NVIDIA app > System > Advanced > GPU memory, at least {} GB, "
                                    "then restart the computer) or close other programs that use the GPU (another Nibbler server?)",
                                    fit_share_gb(fm.share, free_b, need(fo.max_context) + kept));
#else
                    const std::string advice =
                        fm.unified ? "The GPU and all programs share this computer's memory: close other programs (another Nibbler "
                                     "server?) and start again"
                                   : "Close other programs that use the GPU (another Nibbler server?) and start again";
#endif
                    const int least = std::min(fo.max_context, kFitMin);
                    if (!o_.ctx_strict)   // unified memory, not even `least` fits (ctx_fit.h)
                        return ready.set_value(std::format("not enough free memory for the model: the weights and a context of {} need "
                                                           "{:.2f} GiB ({}). {}",
                                                           least, (need(least) + kept + fm.pinned) / kGiB, why, advice));
                    const std::string largest = fit.largest > 0           ? std::format(": the largest that fits is {}", fit.largest)
                                                : fo.max_context > kFitMin ? std::format(": not even {} fits", kFitMin)
                                                                           : std::string();
                    return ready.set_value(std::format("context {} does not fit the free GPU memory ({}){}; --ctx-strict starts with "
                                                       "the context asked for or not at all. {}, or ask for a smaller --ctx",
                                                       fo.max_context, why, largest, advice));
                }
                if (fit.largest > 0) {
                    std::printf("nano engine: context %d does not fit the free GPU memory (%s): context %d\n", fo.max_context,
                                why.c_str(), fit.context);
                    std::fflush(stdout);
                    o_.max_context = fo.max_context = fit.context;
                }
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
        kind_.assign(static_cast<size_t>(o_.slots * F_->snapshots()), kPoint);
        // without them every sampled row is read whole (slow, not wrong): say so and go on. NIBBLER_SAMPLE_HOST=1: the
        // whole rows on purpose (the old path, to compare: with top_p = 1 both choose the same tokens)
        if (std::getenv("NIBBLER_SAMPLE_HOST")) {
            std::printf("nano engine: NIBBLER_SAMPLE_HOST: sampled rows are read whole\n");
        } else if (cand_.alloc(step_rows_) != cudaSuccess) {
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
        std::printf("nano engine: %d blocks%s%s%s%s%s%s%s%s loaded in %.1f s, GPU arena %.2f GiB, %d slots, context %d (caches %zu bytes per token%s, "
                    "%.2f GiB), prompt chunk %d, mtp %d (hot ids %d, ring %d), copy %d%s, conversation cache %s (%d snapshots per slot, %.1f MB each; stride %d)\n",
                    (*w)->end_block(), (*w)->complete() ? "" : " (truncated model)", o_.trunk8 ? ", trunk8" : "", a8, o_.prompt_moe4 ? ", prompt_moe4" : "", h8.c_str(), t4.c_str(),
                    fo.prompt_t4x2 ? ", prompt_t4x2" : "", po.expert_s2 ? ", expert_s2" : "",
                    (*w)->stats.total_s, (*arena)->device_used() / 1073741824.0, o_.slots, o_.max_context, per_token, fo.kv8 ? (fo.moe_sparse ? ", kv8, moe_sparse" : ", kv8") : (fo.moe_sparse ? ", moe_sparse" : ""), cache_gib, o_.prompt_chunk, o_.mtp, F_->mtp_hot(), F_->hot_ring(), o_.copy,
                    wide_ == 128 ? " (wide 128)" : wide_ == 64 ? " (wide 64)" : "", o_.cache ? "on" : "off", fo.snapshots, Forward::snapshot_bytes(fo) / 1e6, o_.snap_stride);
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
        // NIBBLER_NANO_ROUNDS=<file>: one line per writing slot and round (lever 15's copy-run study, tools/nano/copy_model.py):
        // its window, copy drafts, the proposal, the tokens it kept, the step's rows and the round's time
        if (const char* path = std::getenv("NIBBLER_NANO_ROUNDS"); path && *path) {
            rounds_log_ = std::fopen(path, "w");
            if (rounds_log_) std::fprintf(rounds_log_, "round\trequest\tgenerated\tslots\trows\twindow\tcopy_d\tavail\tmatch\tkept\trun_age\tround_ms\tstep_ms\n");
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
                // no piece leaves a single row (a chunk, budget or stride cut at T - 1; the fork point lies before it):
                // the read's last piece has 2 rows at least, so the tail lies inside it or where it starts, as in a
                // resumed read. A row's bits do not depend on the cut.
                if (T - b - n == 1) n = n > 2 ? n - 1 : n + 1;
                // Snapshots (README "Which entry"). Where the chunk starts: the system head end when a cut put it
                // there; where the read starts (the slot's own position: the end of the last reply, where an edit of
                // the last message comes back to; a snapshot the read resumed from is there already); stride points
                // every snap_stride tokens after the last cut and the fork point.
                const int K = F_->snapshots(), tail = T - kTailRest;
                const bool last = n == T - b;
                bool kept = true;
                if (j.cache) {
                    if (b == l.sys) kept = keep_snapshot(i, kSys);
                    if (kept && b > 0 && (b == l.reused || (stride > 0 && (b - l.cut) % stride == 0))) kept = keep_snapshot(i, kPoint);
                    // a last piece of 2 rows starts at the tail
                    if (kept && last && b == tail && b != l.sys) kept = keep_snapshot(i, kTail);
                }
                // Inside the chunk (Forward::run_snap, no extra pass): the system head end (new conversations behind
                // the same system prompt and tools), and in the read's last chunk its tail (the same prompt again, or a
                // next turn whose history leaves the written tokens right after the prompt); with both, the planned
                // system head end is the guard the tail must not take (it may replace an older tail below it).
                int k_sys = -1, k_tail = -1;
                const bool sys_in = j.cache && l.sys > b && l.sys < b + n, tail_in = j.cache && last && tail > b && tail != l.sys;
                const auto place = [&] {
                    k_sys = sys_in ? std::max(-1, entry_for(i, l.sys, -1)) : -1;
                    k_tail = tail_in ? tail_entry(i, tail, k_sys, k_sys) : -1;
                };
                if (kept) place();
                // The last chunk's start when the read has more than one (a prompt that leaves this one inside its last
                // chunk): kept when nothing inside the chunk takes an entry, else only into an entry those leave empty;
                // never in place of where the read started (an edit anywhere in this turn comes back to that one).
                if (kept && j.cache && last && b > l.reused) {
                    int empty = 0, start = -1;
                    for (int e = 0; e < K; ++e) {
                        empty += F_->snap_pos(i, e) < 0 && e != k_sys && e != k_tail;
                        if (l.reused > 0 && F_->snap_pos(i, e) == l.reused) start = e;
                    }
                    if ((k_sys < 0 && k_tail < 0) || empty > 0) {
                        kept = keep_snapshot(i, kPoint, start);
                        if (kept) place();   // that snapshot may have taken a planned entry
                    }
                }
                if (!kept) {
                    finish(i, FinishReason::error, "the engine could not keep a snapshot");
                    break;
                }
                std::array<Forward::SnapAt, Forward::kSnapsInChunk> in{};
                std::array<uint8_t, Forward::kSnapsInChunk> in_kind{};
                int nin = 0, had = 0;
                if (k_sys >= 0) in[static_cast<size_t>(nin)] = {k_sys, l.sys - b}, in_kind[static_cast<size_t>(nin++)] = kSys;
                if (k_tail >= 0) in[static_cast<size_t>(nin)] = {k_tail, tail - b}, in_kind[static_cast<size_t>(nin++)] = kTail;
                for (int x = 0; x < nin; ++x) {
                    had += F_->snap_pos(i, in[static_cast<size_t>(x)].k) >= 0;
                    kind_[static_cast<size_t>(i * K + in[static_cast<size_t>(x)].k)] = in_kind[static_cast<size_t>(x)];
                }
                // the head only for the prompt's last row (about 6 ms a chunk)
                F_->media_rows = j.rows.empty() ? nullptr : j.rows.data() + l.prefill_done;
                const std::span<const int32_t> rows(j.ids.data() + l.prefill_done, static_cast<size_t>(n));
                const int logit_rows = l.prefill_done + n == T ? 1 : 0;
                // run_snap, also without points: every row in the prompt form (run() reads one row as a decode step)
                const bool ran = static_cast<bool>(F_->run_snap(i, rows, logit_rows, std::span<const Forward::SnapAt>(in.data(), static_cast<size_t>(nin))));
                F_->media_rows = nullptr;
                if (!ran) {
                    finish(i, FinishReason::error, "the forward pass failed while reading the prompt");
                    break;
                }
                cstats_.snapshots_taken += nin, cstats_.snapshots_thinned += had;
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
                // lever 56 (mtp_auto): each slot's drafts chosen from their probabilities, the copy windows as with mtp 1
                const bool aut = o_.mtp_auto && N > 0;
                wins_.assign(ns, W);
                copy_d_.assign(ns, 0);
                rows_.clear();
                fed_.clear();
                fedp_.clear();
                const size_t cw = static_cast<size_t>(std::max(1, copy_max_));
                copy_buf_.assign(ns * cw, 0);
                avail_.assign(ns, 0);
                // copy proposals (up to `copy` drafts per slot, each agreeing with the slot's first draft), then the widths
                auto plan_copies = [&](int n_mtp, int Wc) {
                    for (size_t k = 0; o_.copy > 0 && k < ns; ++k) {
                        const int i = who[k];
                        Slot& l = slots_[static_cast<size_t>(i)];
                        if (l.forced_left() == 0)
                            avail_[k] = copy_propose(l, N > 0 ? drafts_[k * N] : -1, o_.max_context - F_->pos(i) - 1, n_mtp, copy_buf_.data() + k * cw);
                    }
                    if (o_.copy > 0) choose_widths(who, Wc);
                };
                if (aut) depth_start(who, N);
                const Clock::time_point d0 = Clock::now();
                bool ok = o_.mtp == 0 ||
                          static_cast<bool>(aut ? F_->draft(who, ids, N, drafts_, dprob_,
                                                            [&](int s, int k, float p) { return depth_more(who, s, k, p, plan_copies); }, dmade_)
                                                : F_->draft(who, ids, N, drafts_));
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
                if (ok && aut) {
                    if (dpass_k_ < 0) plan_copies(1, 2);   // no callback ran (every slot at depth 1): the copies as with mtp 1
                    depth_windows(who, N);
                } else if (ok) {
                    plan_copies(N, W);
                }
                for (size_t k = 0; ok && k < ns; ++k) {
                    const int32_t* d = drafts_.data() + k * N;
                    if (const int D = copy_d_[k]; D > 0) d = copy_buf_.data() + k * cw, wins_[k] = D + 1;
                    rows_.push_back(ids[k]);
                    rows_.insert(rows_.end(), d, d + (wins_[k] - 1));
                    fed_.insert(fed_.end(), d, d + (wins_[k] - 1));
                    if (aut)
                        for (int q = 0; q < wins_[k] - 1; ++q) fedp_.push_back(copy_d_[k] > 0 ? 1.f : dprob_[k * N + static_cast<size_t>(q)]);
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
                    if (aut) {   // the verify step by its rows; the rate of rounds without a copy window
                        step_cost_.add(static_cast<int>(rows_.size()), lg_step_ms);
                        bool copied = false;
                        int64_t gained = 0;
                        for (size_t k = 0; k < ns; ++k) {
                            copied = copied || copy_d_[k] > 0;
                            const Slot& l = slots_[static_cast<size_t>(who[k])];
                            gained += l.job ? l.generated - before[k] : 1;
                        }
                        if (!copied) rate_tok_ = 0.98 * rate_tok_ + static_cast<double>(gained), rate_ms_ = 0.98 * rate_ms_ + ms_between(t0, Clock::now());
                    }
                    if (rounds_log_) {
                        const double ms = ms_between(t0, Clock::now());
                        for (size_t k = 0; k < ns; ++k) {
                            const Slot& l = slots_[static_cast<size_t>(who[k])];
                            std::fprintf(rounds_log_, "%llu\t%llu\t%lld\t%zu\t%zu\t%d\t%d\t%d\t%d\t%lld\t%d\t%.3f\t%.3f\n",
                                         static_cast<unsigned long long>(round_), l.job ? static_cast<unsigned long long>(l.job->id) : 0ull,
                                         static_cast<long long>(before[k]), ns, rows_.size(), wins_[k], copy_d_[k], avail_[k], l.copy_match,
                                         l.job ? static_cast<long long>(l.generated - before[k]) : -1ll, l.run_age, ms, lg_step_ms);
                        }
                    }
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
        if (rounds_log_) std::fclose(rounds_log_), rounds_log_ = nullptr;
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
    std::vector<uint8_t> kind_;   // [slots][snapshots]: what the entry holds (kPoint, kTail, kSys), while it holds one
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
    // lever 56 (mtp_auto): acceptance tables, verify step time by total rows, a deeper draft pass by its rows (a prior
    // for one row until measured), the rate of rounds without copy windows (tokens, ms, decayed); a round's draft
    // probabilities [slots][mtp], drafts made, chance kept so far, ThinkControl slots, the pass being chosen and its
    // rows so far, the planned rows, when the last choice ended; probabilities of the drafts fed (as fed_)
    DepthTables dt_;
    RoundCost step_cost_;
    RoundCost pass_cost_ = [] {
        RoundCost c;
        c.add(1, 0.8);
        return c;
    }();
    double rate_tok_ = 1.7, rate_ms_ = 18.0;
    std::vector<float> dprob_, fedp_;
    std::vector<int> dmade_;
    std::vector<double> dchain_;
    std::vector<uint8_t> dforced_;
    std::vector<int> dtest_;   // EngineOptions::test_depth's depth per slot of the round (-1: the policy's)
    int dpass_k_ = -1, dpass_n_ = 0, drows_ = 0;
    Clock::time_point dcb_;
    struct DCand {
        double c;
        int s, j;
    };
    std::vector<DCand> dcand_;
    // copy acceptance per draft by match length, all slots together: drafts kept and windows refused (start 4 : 1)
    std::array<double, kCopyBuckets> copy_kept_w_ = {4, 4, 4, 4, 4}, copy_refused_w_ = {1, 1, 1, 1, 1};
    const bool rule_double_ = std::getenv("NIBBLER_NANO_COPY_RULE") && std::string_view(std::getenv("NIBBLER_NANO_COPY_RULE")) == "double";
    const bool pow2d_ = std::getenv("NIBBLER_NANO_COPY_POW2D") && std::getenv("NIBBLER_NANO_COPY_POW2D")[0] == '1';
    // lever 15: wide copy windows' rows (0 off), the most drafts a proposal holds, a step's rows at most (every slot's
    // widest narrow window, or one wide window), the copy runs seen end
    const int wide_ = o_.copy > 0 ? o_.copy_wide : 0;
    const int copy_max_ = std::max(o_.copy, wide_ > 0 ? wide_ - 1 : 0);
    const int step_rows_ = std::min(kCandMaxRows, std::max(o_.slots * (std::max(o_.mtp, o_.copy) + 1), wide_));
    CopyRuns runs_;
    bool trace_ = std::getenv("NIBBLER_NANO_COPY_TRACE") != nullptr;   // a line per request on its copy rounds
    FILE* rounds_log_ = nullptr;   // NIBBLER_NANO_ROUNDS: a line per writing slot and round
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
    // wide copy windows: 64 or 128 rows, after a confirmed copy (windows of 16+ rows)
    o.copy_wide = o.copy <= kConfirmDrafts ? 0 : o.copy_wide >= 128 ? 128 : o.copy_wide >= 64 ? 64 : 0;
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
