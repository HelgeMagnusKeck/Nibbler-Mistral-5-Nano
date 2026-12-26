// engine.cpp - the Nano engine of engine.h: N slots, a scheduler on the launch thread. Each round reads one prompt
// chunk of one slot that is reading (the fewest rows left first, lever 54) and runs one decode step for every slot
// that is writing (one row each, forward.h: every row has the bits it has alone, so a request's tokens do not depend
// on the others); with mtp, the step is a draft + a verifying window of mtp + 1 rows per slot + accept; with copy, a
// slot whose text ends with tokens it held before verifies the tokens that followed them there instead (CopyIndex, a
// window of its own width per slot). The conversation cache keeps each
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
#include <cstring>
#include <deque>
#include <format>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>
#include <thread>
#include <unordered_map>

#include "src/gpu/gpu.h"
#include "src/gpu/stream.h"
#include "src/nano/copy_index.h"
#include "src/nano/copy_views.h"
#include "src/nano/ctx_fit.h"
#include "src/nano/disk_store.h"
#include "src/nano/forward.h"
#include "src/nano/read_ahead.h"
#include "src/nano/row_price.h"
#include "src/nano/sample.h"
#include "src/nano/sample_dev.h"
#include "src/nano/shelf.h"
#include "src/nano/slot_pick.h"
#include "src/nano/weights.h"
#include "src/text/tokenizer.h"

namespace fp4::nano {

namespace {

using Clock = std::chrono::steady_clock;
namespace tk = text::tekken;
double ms_between(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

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
// prompt form (run_snap, also a single row: with the prompt-row options prompt_a8, prompt_moe4, prompt_t4x2, prompt_dsa8
// and with moe_sparse a decode row has other bits; lever 89), and no piece of a read leaves a single row (the read loop), so a
// read's last piece has 2 rows at least unless the whole read is one row (a conversation that goes on by one token).
// Every resume from a snapshot leaves this many as well, so resumed reads are cut as cold ones are.
constexpr int kTailRest = 2;
// Exact repeats (README "Exact repeats"): the GDP inputs a read keeps are those of its last kTailRest rows, the rows
// after its tail, so the tail plus their replay is the state at the read's end.
static_assert(kTailRest == Forward::kEndRows);
// Lever 69: a snapshot where the head the server writes before the conversation ends - <s>, the system prompt, the
// tool list and the settings, up to the first [INST] (src/chat render) - when that is at least this long (the Qwen
// engine's snapshot_root_min): a new conversation behind the same system prompt and tools resumes there, in this slot
// or from a copy in another (choose_slot).
constexpr int kSysMin = 256;
// What a snapshot entry holds (kind_): a point of the conversation (where a read starts, a long read's last chunk
// start, stride and fork points; thinned by spread, lever 32), the tail of a read (kTailRest before its end; replaces
// other tails, else a point other than the guard and the newest entry: lever 90), the end of the system head (kSysMin;
// the slot's guard, never thinned while it is there unless it is the slot's only entry, `snapshots` 1).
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
    bool slope_cap = true;   // lever 86: past the measured rows at most their slope per row (NIBBLER_NANO_CAPTURE_SKIP=0 off)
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
        if (has_lo) {
            // lever 86: past the rows measured, no more per row than the measured rows' own slope (lowest to highest,
            // 3 rows apart at least). A model whose rows cost far less than the priors (the tests' truncated one, a few
            // hundredths of a ms) reached rows past its measured ones only while the first steps' graph captures padded
            // the measured times; without them nano_engine_test's wide copy window was not tried in 2 of 3 runs
            // (measured())
            int f = 1;
            while (f < lo && n_[static_cast<size_t>(f)] == 0) ++f;
            const double s = slope_cap && lo - f >= 3
                                 ? std::max(0.0, (ms_[static_cast<size_t>(lo)] - ms_[static_cast<size_t>(f)]) / (lo - f))
                                 : -1.0;
            return ms_[static_cast<size_t>(lo)] + extra(lo, rows, s);
        }
        if (has_hi) return std::max(1.0, ms_[static_cast<size_t>(hi)] - kRowPriorMs * (hi - rows));
        return kBasePriorMs + extra(0, rows);
    }

private:
    // the prior's time from rows a to rows b > a; slope >= 0: at most that per row
    static double extra(int a, int b, double slope = -1.0) {
        const int narrow = std::max(0, std::min(b, 32) - a);
        const double rn = slope >= 0 ? std::min(kRowPriorMs, slope) : kRowPriorMs;
        const double rw = slope >= 0 ? std::min(kWideRowPriorMs, slope) : kWideRowPriorMs;
        return rn * narrow + rw * (b - a - narrow);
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
    // levers 83-85: the prompt's copy views by kind (copy_views.h), made at submit for the slot's view indices
    // (start_slot); empty: none. What they hold and their time
    ViewTokens view_tokens;
    ViewStats view_stats;
    double view_ms = 0;
    bool one_call = false;             // RequestSpec::one_call: a [TOOL_CALLS] in a call's arguments ends the request
    bool think_calls = true;           // RequestSpec::think_calls: a [TOOL_CALLS] in the thinking opens a call
    TextCall text_call;                // RequestSpec::text_call: which calls the parser writes out as text (lever 70)
    // ThinkControl (engine_api.h), copied at submit; think false: the server ends the thinking itself
    bool think = false;
    int32_t budget = 0, loop_tokens = 0;
    std::vector<int32_t> wrap, close, after;
    std::atomic<bool> cancel{false};
    Clock::time_point submitted;
    bool ahead = false;   // lever 53: the engine's own read ahead (no client; nothing written, its slot idle afterwards)
    int32_t ahead_from = 0;   // and where its first part started (a part stopped by a request goes on from its end)
    bool ahead_spare = false;   // and it runs in another slot than the reply's (a copy nobody depends on)
    int ahead_src = -1;         // the reply's slot and its prompt's length
    int32_t ahead_t = 0;
};

// Lever 53: a reply queued for a read ahead. The prompt, and the content ids the form is made of (ready: `ids` holds
// the form itself: a test's, or a stopped read ahead's queued again); src: the slot that holds the reply; own: it runs
// there (the prompt shows a client that sends replies back without their thinking: read_ahead.h holds_reply).
struct AheadJob {
    int src = -1;
    std::vector<int32_t> prompt, ids;
    bool ready = false;
    bool own = false;
    int tries = 0;     // times a request stopped it
    int from = -1;     // where its first part started (-1: not started)
    std::string salt;
};

// The read ahead's sink: it has no client.
class NullSink final : public Sink {
public:
    void progress(const Progress&) override {}
    void tokens(std::span<const int32_t>, std::span<const TokenInfo>) override {}
    void done(Finish) override {}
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
    bool end = false;               // an exact repeat: the first token from the slot's kept end (start_slot, answer_end)
    std::vector<int32_t> history;   // prompt and written tokens (penalties)
    int32_t next = 0;               // writing: the token the next step feeds
    bool device_greedy = false;     // greedy without penalties: the device argmax
    int32_t rounds = 0;             // decode rounds (tokens per round = generated / rounds with mtp)
    int64_t drafted = 0, accepted = 0;   // MTP drafts fed and kept (the API's draft_n / draft_n_accepted)
    int64_t hot_noted0 = 0;              // the hot ring's ids put in before this request (NIBBLER_NANO_HOT_TRACE)
    // copy drafts (option copy): the text so far, the next copy window's width, counts for the trace
    CopyIndex copy;
    int copy_width = kCopyStart;                // NIBBLER_NANO_COPY_RULE=double: the next window's width
    int run_age = 0;                             // lever 15: tokens of the confirmed copy run so far (0: not confirmed)
    int run_src = 0;                             // levers 83-85: its last window's source (pick_copy; runs_ by source)
    int copy_match = 0;                          // the proposal's match length (tests' oracle: CopyIndex::kMaxMatch)
    double mtp_q = 0.6;                          // MTP acceptance per draft, a running average
    int64_t copy_rounds = 0, copy_offered = 0, copy_kept = 0;
    double copy_ms = 0, other_ms = 0;    // trace: time of its copy rounds and of its other decode rounds
    // the request's prediction in the copy index (positions pred_begin .. pred_end - 1); whether the current copy
    // window was copied from it, and the drafts it gave that were kept (Finish::prediction_accepted)
    int32_t pred_begin = 0, pred_end = 0;
    bool copy_pred = false;
    int64_t pred_kept = 0;
    // levers 83-85: the prompt's views by kind (kept for the slot's next request as `copy` is: a next turn indexes only
    // its new views), the source that last won a contested lookup (pick_copy), the current copy window's source (0 the
    // text, k + 1 view k), the rounds from views and their kept drafts (trace)
    std::array<CopyIndex, kViewKinds> views;
    int view_form = 0;
    int copy_src = 0;
    int64_t view_rounds = 0, view_kept = 0;
    int64_t corpus_rounds = 0, corpus_kept = 0;   // lever 75: copy rounds from the corpus and their kept drafts (trace)
    int64_t other_rounds = 0, other_tokens = 0;
    // ThinkControl: where the reply stands as src/chat's parser reads it (lever 70: a call that went out as text puts
    // it back where it stood) and whether it ended, the thinking tokens counted (the markers not), the run of one
    // token, whether the budget was spent; the ids the engine writes next (fq[fq_at ..])
    CallTrack reply;
    bool reply_end = false;
    int32_t thought = 0, run_n = 0, run_id = -1;
    bool spent = false;
    std::vector<int32_t> fq;
    size_t fq_at = 0;
    size_t forced_left() const { return fq.size() - fq_at; }
    CallTrack place;   // one_call: where the reply stands in a call (engine_api.h call_step, with lever 70's text calls)
    CacheDivergence divergence;   // lever 47: where the prompt left the conversation it continues (note_divergence)
    // Lever 54 (read order, README "Read order"): rows read in all when the request got its slot (read_total_ then). A
    // follower (started false: start_slot not run yet) waits for slot `lead`'s request `lead_id` to read up to
    // `lead_at`, where this prompt leaves that one, then starts from the snapshot there; pick_r: where its pick at
    // admission started (its rank until then). A leader's read is cut at `sibs` (its followers' points, ascending).
    int64_t wait_from = 0;
    bool started = true;
    int lead = -1, lead_at = 0, pick_r = 0;
    SlotId lead_id = 0;
    std::vector<int> sibs;
};

// What a slot's caches hold between requests: the tokens at positions 0 .. pos - 1 (its snapshots are the Forward's).
struct Cached {
    std::vector<int32_t> ids;
    std::string salt;
    uint64_t used = 0;     // round of its last request (least recently used goes first)
    int32_t prompt = 0;    // how many of ids its last request's prompt was (slot_pick.h same_ending; lever 47's cache_divergence)
    bool valid = false;    // false: nothing usable (never used, a request is running, or the last one failed)
    // lever 53: a read ahead nobody has taken yet (whole, or stopped part way), read from position ahead_from on; spare:
    // in another slot than the reply's (whose conversation still holds the reply): the slot choice counts it as empty,
    // so it goes first when a request needs a slot. In the reply's own slot it is that conversation.
    bool ahead = false, spare = false;
    int32_t ahead_from = 0;
    int32_t ahead_src = -1, ahead_t = 0;   // a spare's reply: its slot and its prompt's length
    bool fork = false;   // lever 31: the beginning of another conversation, made for a request that has not started yet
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
    bool end = false;   // an exact repeat of the slot's last read (r = the whole prompt): its kept end (end_ok)
    int disk = -1;      // lever 65: r comes from this stored conversation, read into the slot first (disk_take)
};

// Lever 65: where a request would go on in a stored conversation (disk_pick): its index, the position, the state there
// (the last one, the conversation's own end, when the prompt goes on from all of it).
struct DiskPick {
    int c = -1, q = 0, state = -1;
};
// A stored conversation is read back only when it saves this many tokens over what the slots hold (reading a tail that
// short costs less than the file).
constexpr int kDiskMin = 256;
// The disk store's staging buffer (pinned; made when a conversation is first written or read back).
constexpr size_t kDiskStage = 64u << 20;

// Exact repeats: what slot's last read kept (Forward::end_at / end_rows) as the engine knows it is still valid. T: the
// read's end (-1: nothing valid); k: the snapshot entry at T - kTailRest the kept rows go on from, with its generation
// (Forward::snap_gen) when they were kept (-1: none); live: the slot has stayed at T since (its request wrote at most
// one token, or an exact repeat brought it back there and wrote at most one).
struct KeptEnd {
    int T = -1, k = -1;
    uint32_t gen = 0;
    bool live = false;
};

// A resume point in some slot for a request (best_copy): its snapshot k at position q, m tokens shared with it.
struct CopyFrom {
    int src = -1, k = -1, q = 0, m = 0;
};

// The options as open_engine takes them: clamped to the engine's ranges. `note`: a copy cut to what the sampler's rows
// hold (open_engine prints it; plan_start leaves stdout to the server's JSON).
EngineOptions normalized(const EngineOptions& options, std::string* note) {
    EngineOptions o = options;
    o.max_context = std::clamp(o.max_context, 2, 1 << 21);
    o.prompt_chunk = o.prompt_chunk <= 0 ? 0 : std::min(o.prompt_chunk, 16384);   // 0: auto (fit_start)
    o.slots = std::clamp(o.slots, 1, 32);
    o.snapshots = std::clamp(o.snapshots, 0, 8);
    o.snap_stride = std::max(0, o.snap_stride);
    o.prompt_a8 = std::clamp(o.prompt_a8, 0, 2);
    o.copy = o.copy < kCopyMin ? 0 : std::min(o.copy, 32);
    // wide copy windows: 64 or 128 rows, after a confirmed copy (windows of 16+ rows)
    o.copy_wide = o.copy <= kConfirmDrafts ? 0 : o.copy_wide >= 128 ? 128 : o.copy_wide >= 64 ? 64 : 0;
    // every row of a step gets its sampler candidates on the GPU (sample_dev.h): the windows of all slots must fit
    if (const int cap = kCandMaxRows / o.slots - 1; o.copy > cap) {
        if (note) *note = std::format("copy {} with {} slots is more rows per step than {}: copy {}", o.copy, o.slots, kCandMaxRows, cap);
        o.copy = cap < kCopyMin ? 0 : cap;
    }
    o.mtp_sample = o.mtp_sample && o.mtp > 0;
    // lever 75: the copy corpus only feeds copy drafts
    o.copy_corpus_mib = o.copy > 0 ? std::clamp(o.copy_corpus_mib, 0, 4096) : 0;
    return o;
}

// lever 15: wide copy windows' rows (0 off), the most drafts a proposal holds, a step's rows at most (every slot's
// widest narrow window, or one wide window)
int wide_of(const EngineOptions& o) { return o.copy > 0 ? o.copy_wide : 0; }
int copy_max_of(const EngineOptions& o) { return std::max(o.copy, wide_of(o) > 0 ? wide_of(o) - 1 : 0); }
int step_rows_of(const EngineOptions& o) { return std::min(kCandMaxRows, std::max(o.slots * (std::max(o.mtp, o.copy) + 1), wide_of(o))); }
// exact repeats (EngineOptions::repeat; < 0: NIBBLER_NANO_REPEAT=0 turns them off), with the conversation cache only
bool repeat_of(const EngineOptions& o) {
    return o.cache && (o.repeat >= 0 ? o.repeat != 0 : !(std::getenv("NIBBLER_NANO_REPEAT") && std::getenv("NIBBLER_NANO_REPEAT")[0] == '0'));
}
// EngineOptions::slot_keep (< 0: NIBBLER_NANO_SLOT_PICK, else kSlotKeep; 0: the earlier rule)
int slot_keep_of(const EngineOptions& o) {
    const char* e = std::getenv("NIBBLER_NANO_SLOT_PICK");
    return o.slot_keep >= 0 ? o.slot_keep : e ? std::max(0, std::atoi(e)) : kSlotKeep;
}
// lever 31: the shelves, holders of conversations beside the slots (EngineOptions::kv_share). As many as there are
// snapshots: a conversation on a shelf needs one to be gone on from
int shelves_of(const EngineOptions& o) {
    const char* e = std::getenv("NIBBLER_NANO_KV_SHARE");
    const bool on = o.kv_share >= 0 ? o.kv_share != 0 : !(e && e[0] == '0');
    return on && o.kv_pool && o.cache && slot_keep_of(o) > 0 ? std::min(o.slots * o.snapshots, 128 - o.slots) : 0;
}
// lever 53, read ahead (EngineOptions::read_ahead; < 0: NIBBLER_NANO_READ_AHEAD=0 turns it off): it goes on from the
// reply's tail snapshot, so the cache with snapshots only
bool read_ahead_of(const EngineOptions& o) {
    const char* e = std::getenv("NIBBLER_NANO_READ_AHEAD");
    return o.cache && o.snapshots > 0 && (o.read_ahead >= 0 ? o.read_ahead != 0 : !(e && e[0] == '0'));
}
// A reply's content shorter than this is not read ahead: the next turn reads it in the chunk of its own new rows, about
// 0.4 ms a row past a chunk's fixed cost (some 13 ms for 32), not worth a slot.
constexpr int kAheadMin = 32;
// A stopped read ahead is queued again (it goes on from where it stopped) at most this many times.
constexpr int kAheadTries = 4;

// What a start takes and the context it runs with (README "Context"): the weights' plan, the forward pass's options
// with the prompt chunk and the context fitted to the memory `fm` by ctx_fit.h's rules, and what the start says about
// it. run() and plan_start() (the server's --plan) share it, so the plan is the start's own choice. No CUDA call:
// make_plan reads the checkpoint's headers.
struct StartFit {
    Plan plan;
    PlanOptions po;
    ForwardOptions fo;
    int prompt_chunk = 0;   // the chunk taken (0 asked for: kChunkLong where it fits, else kChunkShort)
    FitChoice fit;          // fit.largest == fo.max_context asked for when it fits as asked
    uint64_t free = 0, kept = 0, fixed = 0;
    // kv_pool: the pool's bytes (fo.kv_pool_bytes) and the most one request can hold in it (at most fo.max_context)
    uint64_t pool = 0;
    int n_ctx = 0;
    std::string note;       // a shortened context: the line the start prints (after "nano engine: ")
    std::string error;      // a refused start: its message
};

// The reserve: what the process takes beyond the arena after the fit (kernel code loaded at first use, graph captures,
// the driver's stack: 0.14-0.21 GiB at -Best, README "Context"; unified memory keeps kFitUnifiedKeep more for what is
// not counted there); the load's staging is freed after the load and stays free as headroom (1 GiB until 2026-12-20,
// when the dsa stack fix had freed the 0.9 GiB the driver's stack took of it)
constexpr uint64_t kFitReserve = 512ull << 20;

Result<StartFit> fit_start(const EngineOptions& o, const FitMemory& memory) {
    StartFit s;
    const int nb = 40;
    PlanOptions& po = s.po;
    po.end_block = std::clamp(o.end_block, 1, nb);
    po.head = o.end_block < nb ? 1 : -1;
    po.trunk8 = o.trunk8, po.head8 = o.head8, po.trunk4 = o.trunk4, po.mtp = o.mtp > 0;
    po.router8 = o.trunk8 && o.router8;
    po.trunk4_skip = o.trunk4_skip, po.trunk4_file = o.trunk4_file;
    po.head_screen = o.head8 && o.head_screen > 0;
    po.moe_sparse = o.moe_sparse;
    po.expert_s2 = o.moe_sparse && o.expert_s2;
    po.experts_host = po.expert_s2 ? o.experts_host : 0;
    po.experts_cache = po.experts_host ? o.experts_cache : 0;
    // prompt_chunk 0: kChunkLong where it leaves the context asked for, or kChunkLongCtx when more is asked for
    // (8,192-row chunks read 16K / 64K about 9-10 % faster than 4,096, but take about 0.8 GiB more work memory:
    // reading speed before the last 16K of context per slot), else kChunkShort
    const bool auto_chunk = o.prompt_chunk <= 0;
    s.prompt_chunk = auto_chunk ? kChunkShort : o.prompt_chunk;
    // trunk4's f16 rows: a whole chunk at K = 4,096; with prompt_t4x2 the chunks' NVFP4 products take A4 rows, so
    // only decode steps and the head use them (linear() runs longer inputs in pieces)
    const bool h16_chunk = !(o.trunk4 != 0 && o.prompt_t4x2);
    po.h16_rows = h16_chunk ? std::max(1, s.prompt_chunk) : kChunkShort;
    auto plan = make_plan(o.model_dir, po);
    if (!plan) return std::unexpected(plan.error());
    ForwardOptions& fo = s.fo;
    fo.max_chunk = std::max(1, s.prompt_chunk);
    fo.max_logit_rows = o.slots;
    fo.max_context = o.max_context;
    fo.slots = o.slots;
    fo.mtp = o.mtp;
    fo.mtp_prob = o.mtp_auto && o.mtp > 0;
    fo.mtp_hot = o.mtp_hot;
    fo.copy = copy_max_of(o);
    fo.step_rows = step_rows_of(o);
    fo.head_screen = po.head_screen ? o.head_screen : 0;
    fo.prompt_a8 = o.trunk8 ? o.prompt_a8 : 0;   // it changes only K8 block linears
    fo.prompt_moe4 = o.prompt_moe4;
    fo.prompt_t4x2 = o.trunk4 != 0 && o.prompt_t4x2;   // it changes only NVFP4 block linears
    fo.prompt_gdpc = o.prompt_gdpc;
    fo.kv8 = o.kv8;
    fo.prompt_dsa8 = o.kv8 && o.prompt_dsa8;   // it runs on the FP8 codes
    fo.moe_sparse = o.moe_sparse;
    fo.snapshots = o.cache ? std::clamp(o.snapshots, 0, 8) : 0;
    fo.keep_end = repeat_of(o);
    fo.kv_pool = o.kv_pool;
    fo.shelves = shelves_of(o);
    const size_t per_token = Forward::cache_bytes_per_token(fo);
    // kv_pool (levers 20 / 33): the caches are not in device_bytes; a start takes at least a pool that holds one request
    // of the context asked for (ctx_strict) or of up to kFitMin, and the long chunks are kept where the pool beside them
    // still holds one whole request
    const auto pool_for = [&](const ForwardOptions& t, int rows) -> uint64_t {
        return t.kv_pool ? KvPool::chunks_for(Forward::kv_layout(t), rows) * KvPool::kChunk : 0;
    };
    const auto pool_least = [&](const ForwardOptions& t) {
        return pool_for(t, o.ctx_strict ? t.max_context : std::min(t.max_context, kFitMin));
    };
    // Context auto-fit: weights (and the K8 staging of the load), caches, snapshots and work memory must fit the
    // free memory less kFitReserve; else the largest context below that fits (a multiple of 4,096, at least 8,192),
    // or with ctx_strict an error (ctx_fit.h). On unified memory (the DGX Spark) the free memory is MemAvailable less
    // the pinned host memory the load takes, one pool there, and less kFitUnifiedKeep; elsewhere what CUDA and the
    // share have free (ctx_fit.h says why)
    FitMemory fm = memory;
    fm.pinned = plan->pinned_bytes();
    const uint64_t free_b = o.test_gpu_free ? o.test_gpu_free : fit_free(fm);
    const uint64_t budget = fit_budget(fm, free_b, kFitReserve);   // the plan made below pins the same
    s.free = free_b;
    s.kept = kFitReserve + (fm.unified ? kFitUnifiedKeep : 0);
    uint64_t fixed = plan->device_bytes() + plan->stage_bytes();
    if (auto_chunk) {   // the f16 scratch of a longer chunk: at most (kChunkLong - kChunkShort) rows x 4,096 x 2 bytes more
        const uint64_t h16_more = h16_chunk ? static_cast<uint64_t>(kChunkLong - kChunkShort) * 4096 * 2 : 0;
        const auto need_long = [&](int ctx) {
            ForwardOptions t = fo;
            t.max_chunk = kChunkLong;
            t.max_context = ctx;
            return fixed + h16_more + Forward::device_bytes(t) + pool_for(t, ctx);
        };
        const bool long_ok = fo.kv_pool ? need_long(fo.max_context) <= budget
                                        : fit_long_chunk(fo.max_context, kChunkLongCtx, o.ctx_strict, budget, need_long);
        if (long_ok) {
            if (h16_chunk) {
                po.h16_rows = kChunkLong;
                auto p2 = make_plan(o.model_dir, po);
                if (!p2) return std::unexpected(p2.error());
                plan = std::move(p2);
                fixed = plan->device_bytes() + plan->stage_bytes();
            }
            s.prompt_chunk = fo.max_chunk = kChunkLong;
        }
    }
    s.fixed = fixed;
    auto need = [&](int ctx) {
        ForwardOptions t = fo;
        t.max_context = ctx;
        return fixed + Forward::device_bytes(t) + pool_least(t);
    };
    const FitChoice fit = fit_context(fo.max_context, budget, fm.unified, o.ctx_strict, need);
    s.fit = fit;
    if (fit.largest != fo.max_context) {
        constexpr double kGiB = 1073741824.0;
        // The figures behind the choice. Unified: MemAvailable, and cudaMemGetInfo's figure beside it, which
        // leaves the page cache out (issue 8's reports carry both); then the pinned memory taken off it first
        const std::string source = o.test_gpu_free ? std::string()
                                   : fm.used       ? std::format(" (MemAvailable; cudaMemGetInfo {:.2f} GiB)", fm.cuda_free / kGiB)
                                                   : std::string(" (cudaMemGetInfo: no MemAvailable)");
        const uint64_t kept = s.kept;
        const std::string mem = !fm.unified ? std::format("{:.2f} GiB free", free_b / kGiB)
                                            : std::format("{:.2f} GiB free{}, {:.2f} GiB of it for pinned host memory",
                                                          free_b / kGiB, source, fm.pinned / kGiB);
        const std::string why = std::format("{}, {:.1f} GiB kept free; weights {:.2f} GiB with the load's staging {:.2f} GiB, "
                                            "caches {} bytes per token x {} slots, snapshots {:.2f} GiB",
                                            mem, kept / kGiB, fixed / kGiB, plan->stage_bytes() / kGiB, per_token, o.slots,
                                            static_cast<double>(Forward::snapshot_bytes(fo)) * fo.snapshots * o.slots / kGiB);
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
            if (!o.ctx_strict)   // unified memory, not even `least` fits (ctx_fit.h)
                s.error = std::format("not enough free memory for the model: the weights and a context of {} need "
                                      "{:.2f} GiB ({}). {}",
                                      least, (need(least) + kept + fm.pinned) / kGiB, why, advice);
            else {
                const std::string largest = fit.largest > 0           ? std::format(": the largest that fits is {}", fit.largest)
                                            : fo.max_context > kFitMin ? std::format(": not even {} fits", kFitMin)
                                                                       : std::string();
                s.error = std::format("context {} does not fit the free GPU memory ({}){}; --ctx-strict starts with "
                                      "the context asked for or not at all. {}, or ask for a smaller --ctx",
                                      fo.max_context, why, largest, advice);
            }
        } else if (fit.largest > 0) {
            s.note = std::format("context {} does not fit the free GPU memory ({}): context {}", fo.max_context, why, fit.context);
            fo.max_context = fit.context;
        }
    }
    s.n_ctx = fo.max_context;
    if (fo.kv_pool) {
        // the pool: what the fixed caches would have taken, all that the budget leaves beside the weights and the
        // buffers (at least the least pool: a start that cannot have it fails at the arena or the pool's own allocation)
        const uint64_t other = fixed + Forward::device_bytes(fo);
        const uint64_t room = budget > other ? budget - other : 0;
        uint64_t bytes = o.test_kv_pool ? o.test_kv_pool : std::max(room, pool_least(fo));
        bytes = bytes / KvPool::kChunk * KvPool::kChunk;
        s.pool = bytes;
        fo.kv_pool_bytes = bytes;
        s.n_ctx = std::min(fo.max_context, KvPool::capacity(Forward::kv_layout(fo), bytes / KvPool::kChunk));
    }
    s.plan = std::move(*plan);
    return s;
}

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
        j->text_call = spec.text_call;
        if (o_.copy > 0)   // without copy drafts nothing reads it; more than the context could never be repeated
            j->prediction.assign(spec.prediction.begin(),
                                 spec.prediction.begin() + std::min<ptrdiff_t>(std::ssize(spec.prediction), o_.max_context));
        if (o_.copy > 0 && views_ && o_.tokenizer) {   // levers 83-85: here on the caller's thread, not the launch thread
            const Clock::time_point t0 = Clock::now();
            build_copy_views(*o_.tokenizer, spec.ids, views_, 2 * static_cast<size_t>(o_.max_context), j->view_tokens, &j->view_stats,
                             &view_cache_);
            j->view_ms = ms_between(t0, Clock::now());
        }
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
            if (!l.job || l.job->ahead) continue;   // a read ahead is no request (lever 53)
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
        // the slot's own snapshots (lever 31: and those on the shelves, a snapshot of several counted once); no host tier
        s.cache = cstats_;
        const int K = F_ ? F_->snapshots() : 0;
        for (size_t i = 0; i < cached_.size(); ++i) {
            const bool idle = cached_[i].valid && !cached_[i].ids.empty();
            const bool held = job_in(static_cast<int>(i)) && o_.cache && slots_[i].job->cache;   // kept when its request ends
            s.cache.idle += idle;
            s.cache.conversations += idle || held;
            for (int k = 0; k < K && !shelved_; ++k) s.cache.snapshots_used += F_->snap_pos(static_cast<int>(i), k) >= 0;
        }
        if (shelved_) s.cache.snapshots_used = K * static_cast<int32_t>(slots_.size()) - F_->snap_free();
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
        const bool ahead = l.job->ahead;
        if (!ahead && ahead_on_ && l.started) {
            queue_ahead(i, why);
            idle_from_ = Clock::now();   // a read ahead waits read_ahead_ms from here
        }
        if (ahead) end_ahead(i, why);
        if (hot_trace_ && F_->hot_ring() > 0 && !ahead)   // lever 46d: how fast the shared ring turns over while a request lives
            std::printf("nano hot: request %llu, slot %d, %zu prompt tokens, %d written, MTP drafts %lld of %lld kept: %lld ids into the ring of %d "
                        "while it ran (%lld in all)\n",
                        static_cast<unsigned long long>(l.job->id), i, l.job->ids.size(), l.generated, static_cast<long long>(l.accepted),
                        static_cast<long long>(l.drafted), F_->hot_stats().noted - l.hot_noted0, F_->hot_ring(), F_->hot_stats().noted),
                std::fflush(stdout);
        if (trace_ && o_.copy > 0 && !ahead)
            std::printf("nano copy: request %llu, %d tokens in %.0f ms: %lld copy rounds (%lld drafts offered, %lld kept, %lld of them from %zu predicted tokens, "
                        "%.1f ms a round), %lld other rounds (%.2f tokens, %.1f ms a round)\n",
                        static_cast<unsigned long long>(l.job->id), l.generated, f.predicted_ms, static_cast<long long>(l.copy_rounds),
                        static_cast<long long>(l.copy_offered), static_cast<long long>(l.copy_kept),
                        static_cast<long long>(l.pred_kept), l.job->prediction.size(),
                        l.copy_rounds ? l.copy_ms / static_cast<double>(l.copy_rounds) : 0.0, static_cast<long long>(l.other_rounds),
                        l.other_rounds ? static_cast<double>(l.other_tokens) / static_cast<double>(l.other_rounds) : 0.0,
                        l.other_rounds ? l.other_ms / static_cast<double>(l.other_rounds) : 0.0),
                std::printf("nano copy views: request %llu, %zu view tokens of %d pieces (%d numbered, %d cached%s) made in %.2f ms; %lld copy rounds from them, %lld drafts kept\n",
                            static_cast<unsigned long long>(l.job->id), l.job->view_stats.tokens, l.job->view_stats.pieces,
                            l.job->view_stats.numbered, l.job->view_stats.cached, l.job->view_stats.diff ? ", diff" : "", l.job->view_ms,
                            static_cast<long long>(l.view_rounds), static_cast<long long>(l.view_kept)),
                std::fflush(stdout);
        // lever 75: what the request wrote, behind its prompt's new tail, into the copy corpus for the requests after it
        // (also when cancelled: a client that stops a reply and asks again is the retry it is for). Not with a salt (it
        // would let them time each other) or cache_prompt false (it asks to leave nothing behind), not after an error.
        if (corpus_ && l.generated > 0 && l.job->salt.empty() && l.job->cache && why != FinishReason::error) {
            const Clock::time_point t0 = Clock::now();
            const size_t T = std::min(l.job->ids.size(), l.history.size());
            const size_t fresh = T - std::min(T, static_cast<size_t>(std::max(0, l.reused)));
            size_t from = T - std::min(T, std::clamp<size_t>(fresh, CopyIndex::kMaxMatch, CopyCorpus::kPromptMax));
            for (size_t k = T; k-- > from;)   // a picture's rows (ids past the vocabulary) are no text: only what follows them
                if (l.history[k] >= kVocab || l.history[k] < 0) {
                    from = k + 1;
                    break;
                }
            corpus_->add(std::span<const int32_t>(l.history).subspan(from));
            if (trace_)
                std::printf("nano copy corpus: request %llu, %lld copy rounds from it, %lld drafts kept; added %zu prompt and %zu written tokens "
                            "in %.3f ms, it holds %zu of %zu tokens (%.1f MiB)\n",
                            static_cast<unsigned long long>(l.job->id), static_cast<long long>(l.corpus_rounds),
                            static_cast<long long>(l.corpus_kept), T - from, l.history.size() - T, ms_between(t0, Clock::now()),
                            corpus_->tokens(), corpus_->capacity(), corpus_->bytes() / 1048576.0),
                    std::fflush(stdout);
        } else if (trace_ && corpus_) {
            std::printf("nano copy corpus: request %llu, %lld copy rounds from it, %lld drafts kept; nothing added%s\n",
                        static_cast<unsigned long long>(l.job->id), static_cast<long long>(l.corpus_rounds), static_cast<long long>(l.corpus_kept),
                        !l.job->salt.empty() ? " (cache_salt: neither added nor read)" : ""),
                std::fflush(stdout);
        }
        Cached& c = cached_[static_cast<size_t>(i)];
        // the slot's caches hold the fed tokens: prompt and written but the last (not kept with cache_prompt false)
        if (!l.started) {
            // a follower that never started (lever 54): the slot's idle conversation stays as it was
        } else if (o_.cache && l.job->cache && why != FinishReason::error) {
            const size_t pos = std::min(static_cast<size_t>(F_->pos(i)), l.history.size());
            c.ids.assign(l.history.begin(), l.history.begin() + static_cast<ptrdiff_t>(pos));
            c.salt = l.job->salt;
            c.prompt = static_cast<int32_t>(std::min(pos, l.job->ids.size()));
            c.used = round_;
            c.valid = true;
            c.ahead = ahead, c.spare = ahead && l.job->ahead_spare, c.ahead_from = ahead ? l.job->ahead_from : 0;
            c.ahead_src = c.spare ? l.job->ahead_src : -1, c.ahead_t = c.spare ? l.job->ahead_t : 0;
        } else {
            c = Cached{};
            for (int k = 0; k < F_->snapshots(); ++k) F_->drop_snap(i, k);
            end_[static_cast<size_t>(i)] = KeptEnd{};
        }
        const std::shared_ptr<Job> j = std::move(l.job);
        CopyIndex copy = std::move(l.copy);   // kept for the slot's next request (start_slot; lever 88)
        std::array<CopyIndex, kViewKinds> views = std::move(l.views);   // and its views (levers 83-85)
        l = Slot{};
        l.copy = std::move(copy);
        l.views = std::move(views);
        if (!ahead) {   // a read ahead was never submitted (and is stopped with mu_ held: lever 53's stop_ahead)
            std::lock_guard lock(mu_);
            std::erase_if(live_, [&](const std::shared_ptr<Job>& p) { return p == j; });
        }
        j->sink->done(f);
    }

    // Lever 53 (README "Read ahead"): queues a read ahead of the reply request i just wrote, when it is worth one
    // (read_ahead.h ahead_content, or the tests' test_ahead): the prompt and the reply's content ids, the form made
    // when it starts. A newer reply of the same conversation replaces an older one still queued; at most `slots` wait.
    void queue_ahead(int i, FinishReason why) {
        const Slot& l = slots_[static_cast<size_t>(i)];
        const Job& j = *l.job;
        if (!o_.cache || !j.cache || !j.rows.empty() || why == FinishReason::error || why == FinishReason::cancelled) return;
        const size_t T = j.ids.size();
        if (l.history.size() <= T) return;
        const std::span<const int32_t> w(l.history.data() + T, l.history.size() - T);
        AheadJob a;
        if (o_.test_ahead) {
            if (!o_.test_ahead(j.id, w, a.ids) || a.ids.empty()) return;
            a.ready = true;
        } else {
            // a reply cut at max_tokens goes back as the client got it, its content and </s>
            if (why != FinishReason::stop && why != FinishReason::length) return;
            const AheadSpan c = ahead_content(j.ids, w, o_.end_ids, why == FinishReason::length, o_.test_think_open && j.think, kAheadMin);
            if (c.begin == c.end) return;
            a.ids.assign(w.begin() + c.begin, w.begin() + c.end);
        }
        a.src = i;
        a.own = holds_reply(j.ids);
        a.prompt = j.ids;
        a.salt = j.salt;
        const size_t before = ahead_q_.size();
        std::erase_if(ahead_q_, [&](const AheadJob& q) {   // that slot moved on, or an older turn of this conversation
            return q.src == i || (q.salt == a.salt && q.prompt.size() <= T && shared_prefix(q.prompt, a.prompt) == q.prompt.size());
        });
        cstats_.ahead_dropped += static_cast<int64_t>(before - ahead_q_.size());
        if (ahead_q_.size() >= slots_.size()) ahead_q_.pop_front(), ++cstats_.ahead_dropped;
        ahead_q_.push_back(std::move(a));
    }

    // Lever 53: the end of the read ahead in slot i (finish keeps its tokens as the slot's idle conversation, marked
    // `ahead`): counted when it read all of its rows; stopped by a request, it is queued again to go on from there.
    // Its rows and time count either way.
    void end_ahead(int i, FinishReason why) {
        const Slot& l = slots_[static_cast<size_t>(i)];
        ahead_slot_ = -1;
        const int T = static_cast<int>(l.job->ids.size());
        const double ms = ms_between(ahead_t0_, Clock::now());
        cstats_.ahead_tokens += l.prefill_done - l.reused;
        cstats_.ahead_ms += ms;
        if (why == FinishReason::stop && l.prefill_done == T) {
            ++cstats_.ahead_reads;
            if (slot_trace_)
                std::printf("nano slot: read ahead in slot %d: %d tokens from %d to %d in %.1f ms (%d pieces, the longest %.1f ms)\n", i,
                            T - l.reused, l.reused, T, ms, ahead_pieces_, ahead_piece_max_), std::fflush(stdout);
        } else if (why == FinishReason::cancelled) {
            ++cstats_.ahead_cancelled;
            if (slot_trace_)
                std::printf("nano slot: read ahead in slot %d stopped at %d of %d after %.1f ms (a request came; %d pieces, the longest %.1f ms)\n", i,
                            l.prefill_done, T, ms, ahead_pieces_, ahead_piece_max_), std::fflush(stdout);
            if (!stopping_ && ahead_cur_.tries < kAheadTries) {
                ++ahead_cur_.tries;
                ahead_q_.push_front(std::move(ahead_cur_));
            } else {
                ++cstats_.ahead_dropped;
            }
        } else {
            ++cstats_.ahead_dropped;
        }
    }

    // Lever 53: the slot a read ahead of job j (its prompt the first T of j.ids) takes, -1: none, -2: a slot holds all
    // of it already. own: the reply's own slot `src` (its client sends replies back without their thinking, so the
    // reply as written is what nobody sends; the slot goes on from its tail, or from a part read before). Else (a
    // conversation's first reply: the client is not known) only what no request would want: a slot holding a part of
    // this read ahead (it goes on from there), an empty slot, or another conversation's spare read ahead nobody took
    // (the oldest). Not the reply's own slot then: it holds the reply as written, what a client that sends it back that
    // way goes on from; with every slot holding a conversation, none.
    int ahead_target(const Job& j, int T, int src, bool own) const {
        if (own) {   // lever 31: only while the reply is still there (its conversation may have gone on a shelf)
            const Cached& c = cached_[static_cast<size_t>(src)];
            const bool there = !shelved_ || (c.valid && c.salt == j.salt && shared_prefix(c.ids, j.ids) >= static_cast<size_t>(T));
            return slots_[static_cast<size_t>(src)].job || !there ? -1 : src;
        }
        int best = -1, rank = 0;
        uint64_t used = 0;
        for (size_t s = 0; s < slots_.size(); ++s) {
            const Cached& c = cached_[s];
            if (static_cast<int>(s) == src || slots_[s].job) continue;
            const size_t m = c.valid && c.salt == j.salt ? shared_prefix(c.ids, j.ids) : 0;
            if (c.valid && c.salt == j.salt && m == j.ids.size()) return -2;
            int r = 0;
            if (!c.valid || c.ids.empty()) r = 2;
            else if (c.salt == j.salt && c.ahead && m == c.ids.size() && m > static_cast<size_t>(T - kTailRest)) r = 3;
            else if (c.spare) r = 1;
            if (r > rank || (r == rank && r > 0 && c.used < used)) best = static_cast<int>(s), rank = r, used = c.used;
        }
        return best;
    }

    // Lever 53: starts the first queued read ahead that has a form, a slot and the reply's tail to start from (the
    // engine is idle: no request in any slot, none queued). The slot goes on from its own state or a copy of the tail
    // snapshot before the reply (lever 69's copy), and reads the reply's form in pieces (the read loop).
    void start_ahead() {
        while (!ahead_q_.empty()) {
            ahead_cur_ = std::move(ahead_q_.front());
            ahead_q_.pop_front();
            AheadJob& a = ahead_cur_;
            if (!a.ready) {
                std::vector<int32_t> form;
                if (!ahead_form(o_.tokenizer, a.ids, form)) {
                    ++cstats_.ahead_dropped;
                    continue;
                }
                a.ids = std::move(form), a.ready = true;
            }
            const int T = static_cast<int>(a.prompt.size()), N = T + static_cast<int>(a.ids.size());
            auto j = std::make_shared<Job>();
            j->ids = a.prompt;
            j->ids.insert(j->ids.end(), a.ids.begin(), a.ids.end());
            j->salt = a.salt;
            j->ahead = true;
            j->max_tokens = 1;
            j->sink = &null_sink_;
            j->submitted = Clock::now();
            const int t = N < o_.max_context ? ahead_target(*j, T, a.src, a.own) : -1;
            if (t == -2) continue;   // read already
            const Pick p = t >= 0 ? repick(t, *j) : Pick{};
            // from the reply's tail or past it (a part read before): the reply's conversation still holds its tail
            // (lever 31: nor where another conversation shares the rows it would write)
            if (t < 0 || p.end || p.r < T - kTailRest || (p.copy_src < 0 && !F_->kv_own(t, p.r - 1))) {
                ++cstats_.ahead_dropped;
                continue;
            }
            // kv_pool: a read ahead takes only free memory (never a conversation's, never what a running request holds
            // past its needs); without it the reply is not read ahead
            if (pooled_ && F_->kv_room(t) < N + 1) {
                const bool fork = shelved_ && p.copy_src >= 0 && F_->kv_room(t) == 0;   // sharing the reply's rows
                auto g = fork ? F_->kv_grow(t, N + 1, p.copy_src, p.r) : F_->kv_grow(t, N + 1);
                if (!g) std::printf("nano engine: %s\n", g.error().message.c_str());
                if (!g || !*g) {
                    ++cstats_.ahead_dropped;
                    continue;
                }
            }
            if (a.from < 0) a.from = p.r;
            j->ahead_from = a.from;
            j->ahead_spare = t != a.src;
            j->ahead_src = a.src, j->ahead_t = T;
            Slot& l = slots_[static_cast<size_t>(t)];
            l.job = j;
            l.wait_from = read_total_;
            ahead_t0_ = Clock::now();
            ahead_pieces_ = 0, ahead_piece_max_ = 0;
            ahead_slot_ = t;
            start_slot(t, p);
            if (!l.job) ahead_slot_ = -1;   // the slot could not be prepared (finish ran)
            return;
        }
    }

    // Lever 53: a request came (or the engine stops): the read ahead ends after the piece that ran (end_ahead queues it
    // again). Called with mu_ held: finish takes it only for a submitted request.
    void stop_ahead() {
        if (ahead_slot_ >= 0 && slots_[static_cast<size_t>(ahead_slot_)].job) finish(ahead_slot_, FinishReason::cancelled);
        ahead_slot_ = -1;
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
        if (const auto why = ends(j, id, l.generated, fed_pos, l.place.at)) {
            finish(i, *why);
            return false;
        }
        call_step(l.place, id, j.think_calls, j.text_call);
        return true;
    }

    // ThinkControl: ids the engine writes after the token being delivered.
    static void force(Slot& l, std::span<const int32_t> ids) {
        if (l.fq_at >= l.fq.size()) l.fq.clear(), l.fq_at = 0;
        l.fq.insert(l.fq.end(), ids.begin(), ids.end());
    }

    // The reply's state after a delivered token, as src/chat's Parser moves it (markers [THINK] [/THINK] [TOOL_CALLS]
    // [ARGS], </s> ends it; a [TOOL_CALLS] in the thinking only where RequestSpec::think_calls; lever 70: a call the
    // parser turns into text, a name no client offered, puts it back where it stood); `after` follows a [/THINK] that
    // leaves the thinking.
    static void follow(Slot& l, int32_t id) {
        if (l.reply_end) return;
        if (id == tk::kEos) {
            l.reply_end = true;
            return;
        }
        const bool was_in = l.reply.at == CallPlace::thinking;
        call_step(l.reply, id, l.job->think_calls, l.job->text_call);
        if (id == tk::kThinkEnd && was_in && l.reply.at == CallPlace::outside) force(l, l.job->after);
    }

    // ThinkControl on the model's token `id` (the rules the server applies with a second pass otherwise,
    // src/server/generate.cpp watch_thinking): </s> inside the thinking becomes `close` (that </s> is not delivered;
    // own: the delivered id is the engine's); after `budget` thinking tokens `wrap`, after `loop_tokens` equal ones in a
    // row `close`, and thinking opened again after the wrap-up is closed at once. Returns the id delivered.
    int32_t watch(Slot& l, int32_t id, bool& own) {
        const Job& j = *l.job;
        const bool was_in = l.reply.at == CallPlace::thinking;
        own = false;
        if (was_in && id == tk::kEos && !j.close.empty()) {
            own = true;
            force(l, std::span<const int32_t>(j.close).subspan(1));
            follow(l, j.close[0]);
            return j.close[0];
        }
        follow(l, id);
        if (l.reply.at != CallPlace::thinking) return id;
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
    // mtp_sample: a row whose draft was drawn (dq_) is chosen against the distribution it was drawn from, not by the
    // match; copy drafts, and rows whose draft something else put there (drawn_drop), have none.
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
                    const DraftQ* q = k + 1 < W && copy_d[static_cast<size_t>(s)] == 0 ? drawn(s, k) : nullptr;
                    id = l.device_greedy ? greedy_[static_cast<size_t>(r)]
                         : fits ? sampler_.choose_from(std::span<const float>(cand_.vals(r), static_cast<size_t>(cand_.head(r).count)),
                                                       std::span<const int32_t>(cand_.ids(r), static_cast<size_t>(cand_.head(r).count)),
                                                       cand_.head(r).max, j.sp.top_p < 1.0f ? cand_.head(r).sum : -1.0, j.sp, at, q)
                                : sampler_.choose(row_, j.sp, l.history, at, q);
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
            place_ = l.place;   // a copy into the engine's own (its name's capacity kept from round to round)
            for (int k = 0; k < keep; ++k) {
                if (ends(j, ids_[static_cast<size_t>(k)], l.generated + k + 1, p0 + k + 1, place_.at)) keep = k + 1;
                call_step(place_, ids_[static_cast<size_t>(k)], j.think_calls, j.text_call);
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
                const size_t b = static_cast<size_t>(copy_bucket(l.copy_match)), v = static_cast<size_t>(l.copy_src);
                copy_kept_w_[v][b] = copy_kept_w_[v][b] * kCopyDecay + kept;
                copy_refused_w_[v][b] = copy_refused_w_[v][b] * kCopyDecay + (kept < D && keep == static_cast<int>(ids_.size()) ? 1 : 0);
                ++l.copy_rounds, l.copy_offered += D, l.copy_kept += kept;
                if (l.copy_pred) l.pred_kept += kept;
                if (l.copy_src == kCorpusSource) ++l.corpus_rounds, l.corpus_kept += kept;
                else if (l.copy_src > 0) ++l.view_rounds, l.view_kept += kept;
                // lever 15: a window kept whole (15+ drafts) confirms the copy and adds to its run; a refused draft ends
                // the run, whose length the survival model learns
                if (kept == D && D >= kConfirmDrafts) {
                    l.run_age += keep;
                    l.run_src = l.copy_src;
                } else {
                    if (l.run_age > 0 && kept < D && keep == static_cast<int>(ids_.size())) runs_[v].observe(l.run_age + kept);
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
                if (l.run_age > 0) runs_[static_cast<size_t>(l.run_src)].observe(l.run_age);
                l.run_age = 0;
            }
            bool live = true;
            for (int k = 0; k < keep && live; ++k) live = emit(i, ids_[static_cast<size_t>(k)], j.top_logprobs >= 0 ? &infos_[static_cast<size_t>(k)] : nullptr, p0 + k + 1);
            if (live) l.state = SlotState::decoding;
        }
    }

    // Lever 18 (mtp_sample). One draft pass's hook: the temperatures and candidate bounds of the slots `who` (greedy
    // ones 0) and the draw of each draft, whose distribution stays in dq_ [slots][N] until its row is chosen.
    // Whether a drawn draft is fed must not depend on which token it is, or the tokens are no longer distributed as the
    // model's: the copies are held against the head's first choice (first_choice), mtp_auto's chances come from that
    // choice's probability, and a draft is fed or not before anything drafted after it is looked at (depth_windows: the
    // chances only fall along a window).
    DraftPick draw_start(std::span<const int> who, int N) {
        const size_t ns = who.size();
        dq_n_ = static_cast<size_t>(N);
        if (dq_.size() < ns * dq_n_) dq_.resize(ns * dq_n_);
        for (DraftQ& q : dq_) q.position = -1;
        dT_.assign(ns, 0.f), drel_.assign(ns, 0.f);
        for (size_t k = 0; k < ns; ++k) {
            const SampleParams& sp = slots_[static_cast<size_t>(who[k])].job->sp;
            if (sp.temperature > 0.0f) dT_[k] = sp.temperature, drel_[k] = Sampler::draft_rel(sp);
        }
        return DraftPick{qcand_, dT_, drel_, [this, who](int i, int k, std::span<const float> vals, std::span<const int32_t> ids, float max) {
                             const Slot& l = slots_[static_cast<size_t>(who[static_cast<size_t>(i)])];
                             return sampler_.draft(vals, ids, max, l.job->sp, static_cast<uint32_t>(l.history.size()) + static_cast<uint32_t>(k), k,
                                                   dq_[static_cast<size_t>(i) * dq_n_ + static_cast<size_t>(k)]);
                         }};
    }
    // what draft k of the round's slot s was drawn from (null: it was not drawn)
    const DraftQ* drawn(int s, int k) const {
        const size_t q = static_cast<size_t>(s) * dq_n_ + static_cast<size_t>(k);
        return o_.mtp_sample && q < dq_.size() && dq_[q].position >= 0 ? &dq_[q] : nullptr;
    }
    // slot s's drafts were put there by something else than the draw (ThinkControl, a test)
    void drawn_drop(size_t s) {
        for (size_t k = 0; o_.mtp_sample && k < dq_n_; ++k) dq_[s * dq_n_ + k].position = -1;
    }
    // the head's first choice for slot s's next token: its first draft, but for a drawn one
    int32_t first_choice(size_t s, int N) const {
        const DraftQ* q = drawn(static_cast<int>(s), 0);
        return q ? q->top : drafts_[s * static_cast<size_t>(N)];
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
        l.copy_src = 0;
        if (t >= 0) {
            D = std::min(D, t);
            l.copy_match = CopyIndex::kMaxMatch;
            if (D < kCopyMin || D <= n_mtp) return 0;
        } else {
            // levers 83-85: the slot's text or one of the prompt's views, whichever matches the text's end the furthest
            // back; lever 75: or the copy corpus (not for a request with a cache_salt)
            const CopyPick p = pick_copy(l.copy, l.views, l.view_form, corpus_ && l.job->salt.empty() ? corpus_.get() : nullptr);
            l.copy_match = p.match.length;
            if (p.source < 0) return 0;
            if (p.source == 0) {
                l.copy.propose(p.match, D, out);
                l.copy_pred = p.match.end + 1 >= l.pred_begin && p.match.end + 1 < l.pred_end;
            } else if (p.source == kCorpusSource) {
                D = corpus_->propose(CopyCorpus::Match{p.match, p.half}, D, out);
                l.copy_src = p.source;
                if (D < kCopyMin || D <= n_mtp) return 0;
            } else {
                D = l.views[static_cast<size_t>(p.source - 1)].propose_piece(p.match, D, out);
                l.copy_src = p.source;
                if (D < kCopyMin || D <= n_mtp) return 0;
            }
        }
        // lever 75: a corpus copy that matches the full 64 tokens back (a retry, the same task sent again: another
        // request's reply that this one has followed so far) goes on where the head expects another token. The head is
        // wrong in about a third of the rounds, and each such refusal cost a round and broke the copy run (a greedy
        // retry, nano_copy_test: 21 of its 58 rounds)
        const bool sure = l.copy_src == kCorpusSource && l.copy_match >= CopyIndex::kMaxMatch;
        if (mtp_d0 >= 0 && out[0] != mtp_d0 && !sure) {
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
            const size_t b = static_cast<size_t>(copy_bucket(l.copy_match)), src = static_cast<size_t>(l.copy_src);
            const double p = copy_kept_w_[src][b] / (copy_kept_w_[src][b] + copy_refused_w_[src][b]);
            const double e0 = mtp_tokens(l);
            // lever 15 (copy_wide): a confirmed copy is priced by the survival of copy runs, and may take a wide window
            const bool conf = wide_ > 0 && l.run_age > 0;
            const int dmax = std::min(avail_[k], conf ? copy_max_ : o_.copy);
            double best = E / cost_.at(R), best_e = 0;
            int best_d = 0;
            for (int D = first_width(); D <= dmax && R - W + D + 1 <= step_rows_; D = next_width(D)) {
                if (D <= N) continue;
                const double e = conf ? runs_[src].window_tokens(l.run_age, D) : window_tokens(p, D);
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
    // (row_price_, by the slots writing); a deeper pass runs for a slot when the look-ahead chance of its next draft
    // beats the rate times that pass's share (pass_price_) and the row. The rate is that of rounds without a copy window:
    // what a drafted token saves where no copy runs. The copy windows are chosen after the first pass as with mtp 1
    // (choose_widths with windows of 2 rows; their slots draft no deeper).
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
        dpass_k_ = -1, dpass_n_ = 0;
        drow_ms_ = row_price_[ns].per_row();
    }
    template <class PlanCopies>
    bool depth_more(std::span<const int> who, int s, int k, float p, PlanCopies& plan_copies) {
        const Clock::time_point now = Clock::now();
        if (k != dpass_k_) {   // the first call after a pass
            // that pass ran dpass_n_ rows; not when it captured its graph (lever 86, measured())
            if (k > 0 && dpass_n_ > 0 && measured(dcap_)) pass_price_.add(dpass_n_, ms_between(dcb_, now));
            if (k == 0) plan_copies(1, 2);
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
            if (c > R * drow_ms_) {
                dchain_[si] = c;
                const double pass = dpass_n_ == 0 ? pass_price_.at(1) : pass_price_.per_row();
                go = c * dt_.ahead(k + 1, p) > R * (pass + drow_ms_);
            }
        }
        if (go) ++dpass_n_;
        dcb_ = Clock::now();
        dcap_ = F_->graph_stats().captures;
        return go;
    }
    // Lever 86: whether the time since the graph capture count was `before` measures the rows that ran. A step or MTP
    // pass of a shape not seen yet (rows, slots, window form) captures its graph first, about 3 ms of host time that
    // comes once per shape. A cost table (cost_; then also one of the steps and one of the passes) keeps a shape's first
    // time until it is measured again, and a row count that looks that dear is not chosen again: one capture in the
    // first rounds kept 2 at once from feeding MTP drafts in 87 % of its slot rounds and 8 at once in 99 % (README "Cost
    // tables without graph captures"). NIBBLER_NANO_CAPTURE_SKIP=0: such times counted as before.
    bool measured(long long before) const { return !skip_capture_ || F_->graph_stats().captures == before; }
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
            if (d.c > R * drow_ms_) ++fed[static_cast<size_t>(d.s)], ++rows;
        }
        for (size_t q = 0; q < ns; ++q)
            if (copy_d_[q] == 0) wins_[q] = 1 + fed[q];
    }

    // Exact repeats: whether slot i can give the first token after T tokens from its kept end, bit for bit as its tail
    // read again would. The caller has checked that the slot's cached tokens hold the prompt (T of them); start_slot
    // drops the kept end whenever a request leaves those tokens, so they are the read's. Either the slot is still at T
    // (live), or the snapshot at T - 2 is the one the kept rows go on from (its generation unchanged).
    bool end_ok(int i, int T) const {
        const KeptEnd& e = end_[static_cast<size_t>(i)];
        if (!repeat_ || e.T != T || F_->end_at(i) != T) return false;
        if (e.live && F_->pos(i) == T) return true;
        return e.k >= 0 && F_->end_rows(i) == T - kTailRest && F_->snap_pos(i, e.k) == T - kTailRest && F_->snap_gen(i, e.k) == e.gen;
    }

    // Conversation cache: where job j would start in free slot i (lever 31: or with the conversation of shelf i).
    Pick pick_for(int i, const Job& j) const {
        Pick p;
        const Cached& c = cached_[static_cast<size_t>(i)];
        if (c.valid) p.lost = static_cast<int>(c.ids.size());
        if (!o_.cache || !j.cache || !c.valid || c.salt != j.salt) return p;
        const size_t L = c.ids.size(), T = j.ids.size();
        const size_t m = shared_prefix(c.ids, j.ids);
        p.m = static_cast<int>(m);
        p.lost = static_cast<int>(L - m);
        // nobody comes back to what it drops when the prompt is the conversation's own next turn whose copy of the last
        // answer differs from the written tokens (an answer cut at max_tokens is spelled anew), a new answer to its last
        // prompt, or a new version of that prompt (an edit earlier on, the same end)
        if (p.lost > 0 && (p.m >= c.prompt || same_ending(c.ids, c.prompt, j.ids))) p.lost = 0;
        // an exact repeat: the prompt is all of the tokens the slot's last read ended with, its kept end still valid
        if (m == T && i < static_cast<int>(slots_.size()) && end_ok(i, static_cast<int>(T))) {
            p.r = static_cast<int>(T), p.end = true;
            return p;
        }
        const bool stands = !shelved_ || (i < static_cast<int>(slots_.size()) && F_->pos(i) == static_cast<int>(L));   // not on a shelf, no fork not started
        if (L > 0 && m == L && T > L && stands) {   // the prompt goes on from all of it: the slot's own state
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
        for (size_t s = 0; s < cached_.size(); ++s) {   // lever 31: the shelves too
            const std::vector<int32_t>* ids = nullptr;
            const std::shared_ptr<Job> r = s < slots_.size() ? slots_[s].job : nullptr;
            // a follower not started yet (lever 54) holds its idle conversation still; no fork of it (lever 31): the
            // follower may go on from a row the fork would share
            if (r && slots_[s].started) {
                if (r->cache && r->salt == j.salt) ids = &r->ids;
            } else if (r && shelved_) {
                continue;
            } else if (cached_[s].valid && cached_[s].salt == j.salt) {
                ids = &cached_[s].ids;
            }
            if (!ids) continue;
            int top = 0;   // only a slot with a snapshot past the best so far needs the comparison
            for (int k = 0; k < K; ++k) top = std::max(top, F_->snap_pos(static_cast<int>(s), k));
            if (top <= best.q) continue;
            const size_t m = shared_prefix(*ids, j.ids);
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
        CopyFrom cp = slot_keep_ > 0 ? best_copy(j) : CopyFrom{};
        DiskPick dk;
        if (disk_ && !disk_->convs().empty()) {   // lever 65: a stored conversation takes the copy's place in the choice
            int mem = cp.q;
            for (size_t i = 0; i < S; ++i)
                if (!slots_[i].job) mem = std::max(mem, pick_for(static_cast<int>(i), j).r);
            dk = disk_pick(j);
            if (dk.q < mem + (mem > 0 ? kDiskMin : 1)) dk = DiskPick{};
            if (dk.c >= 0) cp = CopyFrom{}, cp.q = dk.q;
        }
        for (size_t i = 0; i < S; ++i) {
            if (slots_[i].job) continue;
            p[i] = pick_for(static_cast<int>(i), j);
            const Cached& a = cached_[i];
            // an untaken spare read ahead (lever 53) counts as empty: the first to go, unless this request goes on from it
            c[i] = SlotCand{true, !a.valid || a.ids.empty() || a.spare, p[i].r, p[i].lost, a.used, cp.src == static_cast<int>(i) ? 0 : cp.q};
        }
        const int best = pick_slot(std::span<const SlotCand>(c.data(), S), slot_keep_);
        if (best < 0) return best;
        out = p[static_cast<size_t>(best)];
        // pick_slot gives the copy to the fallback only, and only when it reuses more than the slot's own state
        if (cp.src >= 0 && cp.src != best && cp.q > out.r) {
            out.own_r = out.r;
            out.r = cp.q, out.snap = -1, out.live = false;
            out.copy_src = cp.src, out.copy_k = cp.k, out.copy_m = cp.m;
        } else if (dk.c >= 0 && dk.q > out.r) {
            out = Pick{};
            out.r = dk.q, out.disk = dk.c;
        }
        return best;
    }

    // ---- Lever 65: the disk store (disk_store.h, README "Conversations kept across a restart") ----

    // Where job j could go on in a stored conversation: at its end when the prompt goes on from all of it (as from a
    // slot's own state), else from the latest state inside the shared part with kTailRest tokens left (as pick_for).
    DiskPick disk_pick(const Job& j) const {
        DiskPick best;
        if (!o_.cache || !j.cache) return best;
        const int T = static_cast<int>(j.ids.size());
        for (size_t c = 0; c < disk_->convs().size(); ++c) {
            const DiskConv& d = disk_->convs()[c];
            if (d.salt != j.salt || static_cast<int>(d.tokens.size()) <= best.q) continue;
            const int L = static_cast<int>(d.tokens.size()), m = static_cast<int>(shared_prefix(d.tokens, j.ids));
            for (size_t s = 0; s < d.states.size(); ++s) {
                const DiskState& st = d.states[s];
                const bool end = st.kind == kDiskLive && m == L && T > L;
                if ((end || (st.pos <= m && st.pos <= T - kTailRest)) && st.pos > best.q)
                    best = {static_cast<int>(c), st.pos, static_cast<int>(s)};
            }
        }
        return best;
    }

    // The staging buffer, on first use. Empty: no pinned memory.
    std::span<uint8_t> disk_stage() {
        if (!stage_) {
            void* p = nullptr;
            if (cudaHostAlloc(&p, kDiskStage, cudaHostAllocDefault) != cudaSuccess) {
                (void)cudaGetLastError();
                return {};
            }
            stage_ = static_cast<uint8_t*>(p);
            gpu::note_held(0, static_cast<int64_t>(kDiskStage));
        }
        return {stage_, kDiskStage};
    }
    void disk_close() {
        if (stage_) cudaFreeHost(stage_), stage_ = nullptr, gpu::note_held(0, -static_cast<int64_t>(kDiskStage));
        disk_.reset();
    }

    // What the stored bytes depend on: the server's version (its kernels), the checkpoint, the calibrated side file and
    // every option that changes a cache row's or a state's bits or form. Not in it: what gives the same bits (slots,
    // context, prompt chunk, expert_s2, experts_host, experts_cache, kv_pool, copy, the head's form) - a restart may change those.
    std::string disk_fingerprint(const ForwardOptions& fo, int end_block) const {
        const char* w2a4 = std::getenv("NIBBLER_NANO_W2A4");
        std::string s = std::format("nano {}; blocks {}; trunk8 {}; trunk4 {} skip {:x}; prompt a8 {} moe4 {} t4x2 {} w2a4 {}; kv8 {}; moe_sparse {}; mtp {}; ",
                                    o_.version.empty() ? "dev" : o_.version, end_block, o_.trunk8, o_.trunk4, o_.trunk4 ? o_.trunk4_skip : 0,
                                    fo.prompt_a8, fo.prompt_moe4, fo.prompt_t4x2, w2a4 && *w2a4 ? w2a4 : "1", fo.kv8, fo.moe_sparse, fo.mtp > 0);
        if (o_.trunk8 && o_.router8) s += "router8; ";
        s += "model " + model_identity(o_.model_dir);
        if (fo.prompt_gdpc) s += "; prompt gdpc; ";
        if (fo.prompt_dsa8) s += "; prompt dsa8; ";   // only when on: files written before the option stay valid
        if (o_.trunk4 && !o_.trunk4_file.empty()) s += "trunk4 " + file_identity(o_.trunk4_file);
        return s;
    }

    void disk_open(const ForwardOptions& fo, int end_block) {
        if (o_.kv_disk_dir.empty()) return;
        if (!o_.cache) {
            std::printf("nano engine: disk store: off, it keeps the conversation cache, which is off\n");
            return;
        }
        const Clock::time_point t0 = Clock::now();
        state_b_ = Forward::snapshot_bytes(fo);
        const DiskLayout lay{Forward::cache_bytes_per_token(fo) * kDiskRows, (state_b_ + 4095) / 4096 * 4096};
        std::string err;
        disk_ = DiskStore::open(o_.kv_disk_dir, disk_fingerprint(fo, end_block), lay,
                                static_cast<uint64_t>(std::max(0.0, o_.kv_disk_gib) * 1073741824.0), &err);
        if (!disk_) {
            std::printf("nano engine: disk store: off: %s\n", err.c_str());
            return;
        }
        std::printf("nano engine: disk store %s: %s, up to %g GiB (%.2f s)\n", o_.kv_disk_dir.c_str(), disk_->note().c_str(), o_.kv_disk_gib,
                    ms_between(t0, Clock::now()) / 1000.0);
    }

    // Free slot i with nothing in it: no conversation, no snapshots, position 0 (its cache memory stays).
    bool slot_clear(int i) {
        cached_[static_cast<size_t>(i)] = Cached{};
        for (int k = 0; k < F_->snapshots(); ++k) F_->drop_snap(i, k);
        end_[static_cast<size_t>(i)] = KeptEnd{};
        return static_cast<bool>(F_->reset(i));
    }

    // Slot i (just given to job j, its cache memory there) takes the stored conversation p.disk up to where the prompt
    // goes on from it: the cache rows below, the state there as the slot's own, and the states up to there into the
    // slot's snapshot entries. The slot is then as if that conversation had just ended in it, and p is chosen anew. A
    // conversation taken whole leaves the store (the slot's goes back at the stop), one taken in part stays for its own
    // next turn. A damaged file is deleted, and the request reads what the slots do not hold, as without the store.
    void disk_take(int i, const Job& j, Pick& p) {
        const Clock::time_point t0 = Clock::now();
        const size_t ci = static_cast<size_t>(p.disk);
        const DiskConv& d = disk_->convs()[ci];
        const DiskPick at = disk_pick(j);   // the same choice as choose_slot's, with its state
        Cached& c = cached_[static_cast<size_t>(i)];
        if (c.valid && !c.ids.empty() && !c.spare) ++cstats_.evictions;
        const size_t B = d.blocks(), need = static_cast<size_t>((at.q + kDiskRows - 1) / kDiskRows);
        const int K = F_->snapshots(), n = static_cast<int>(d.tokens.size()), q = at.q;
        const bool whole = q == n;
        // the entries: the snapshots up to q, the lowest first (a new conversation comes back to it), then from the highest down
        std::vector<int> entry(d.states.size(), -1);
        std::vector<size_t> pieces;
        for (size_t b = 0; b < need; ++b) pieces.push_back(b);
        {
            std::vector<size_t> can;
            for (size_t s = 0; s < d.states.size(); ++s)
                if (d.states[s].kind != kDiskLive && d.states[s].pos <= q) can.push_back(s);
            if (static_cast<int>(can.size()) > K) can.erase(can.begin() + (K > 0 ? 1 : 0), can.end() - std::max(0, K - 1));
            for (size_t k = 0; k < can.size() && k < static_cast<size_t>(K); ++k) entry[can[k]] = static_cast<int>(k);
            for (size_t s = 0; s < d.states.size(); ++s)
                if (entry[s] >= 0 || static_cast<int>(s) == at.state) pieces.push_back(B + s);
        }
        const auto ok = [](const Result<void>& r, std::string* e) { return r ? true : (*e = r.error().message, false); };
        DiskMover to;
        to.move = [&](size_t piece, uint8_t* host, std::string* e) {
            if (piece < B) {
                const int from = static_cast<int>(piece) * kDiskRows;
                return ok(F_->rows_from_host(i, from, std::min(kDiskRows, q - from), kDiskRows, host), e);
            }
            const size_t s = piece - B;
            if (entry[s] >= 0) {
                (void)own_entry(i, entry[s]);
                if (!ok(F_->state_from_host(i, entry[s], d.states[s].pos, host), e)) return false;
                kind_[static_cast<size_t>(i * K + entry[s])] = static_cast<uint8_t>(d.states[s].kind);
            }
            return static_cast<int>(s) != at.state || ok(F_->state_from_host(i, -1, q, host), e);
        };
        to.wait = [&](std::string* e) { return ok(F_->sync(), e); };
        std::string err;
        const std::span<uint8_t> stage = disk_stage();
        const bool cleared = slot_clear(i);
        if (stage.empty()) {   // the file is not at fault: it stays
            std::printf("nano engine: disk store: off, no pinned memory for its buffer\n");
            disk_.reset();
        } else if (cleared && disk_->read(ci, pieces, stage, to, &err)) {
            c.ids.assign(d.tokens.begin(), d.tokens.begin() + q);
            c.salt = d.salt;
            c.prompt = std::min(d.prompt, q);
            c.used = round_;
            c.valid = true;
            size_t bytes = need * disk_->layout().block + (pieces.size() - need) * disk_->layout().state;
            std::printf("nano engine: disk store: a conversation read back (%s, %d of %d tokens, %.1f MB) in %.1f ms\n", whole ? "whole" : "part",
                        q, n, static_cast<double>(bytes) / 1e6, ms_between(t0, Clock::now()));
            if (whole) disk_->remove(ci);
        } else {
            std::printf("nano engine: disk store: a conversation could not be read back, its file is deleted: %s\n", err.c_str());
            disk_->remove(ci);
            (void)slot_clear(i);
        }
        std::fflush(stdout);
        p = repick(i, j);
    }

    // The clean stop: every idle conversation (lever 31: on the shelves too) to its file, the most recently used first
    // while the cap has room; earlier files no request has read stay while there is room after those.
    void disk_save() {
        if (!disk_) return;
        const Clock::time_point t0 = Clock::now();
        struct Item {
            int slot;
            DiskConv c;
            std::vector<int> entry;   // per state: its snapshot entry, -1: the slot's own
        };
        std::vector<int> idle;
        for (int i = 0; i < static_cast<int>(cached_.size()); ++i) {
            const Cached& c = cached_[static_cast<size_t>(i)];
            // not a reply nobody goes on from (lever 53: its client went on from a read ahead without the thinking)
            if (!job_in(i) && c.valid && !c.ids.empty() && !(c.spare && !c.ahead)) idle.push_back(i);
        }
        std::ranges::stable_sort(idle, [&](int a, int b) { return cached_[static_cast<size_t>(a)].used > cached_[static_cast<size_t>(b)].used; });
        uint64_t room = disk_->cap();
        std::vector<Item> items;
        for (const int i : idle) {
            const Cached& c = cached_[static_cast<size_t>(i)];
            Item it{i, {}, {}};
            const int n = static_cast<int>(c.ids.size());
            for (int k = 0; k < F_->snapshots(); ++k)
                if (const int at = F_->snap_pos(i, k); at >= 1 && at <= n) it.entry.push_back(k);
            std::ranges::sort(it.entry, [&](int a, int b) { return F_->snap_pos(i, a) < F_->snap_pos(i, b); });
            for (const int k : it.entry) it.c.states.push_back({F_->snap_pos(i, k), kind_[static_cast<size_t>(i * F_->snapshots() + k)], 0});
            if (i < static_cast<int>(slots_.size()) && F_->pos(i) == n) {
                if (auto r = F_->settle(i); r) it.entry.push_back(-1), it.c.states.push_back({n, kDiskLive, 0});
                else std::printf("nano engine: disk store: slot %d's end is not stored: %s\n", i, r.error().message.c_str());
            }
            if (it.c.states.empty()) continue;   // nothing to go on from
            it.c.tokens.assign(c.ids.begin(), c.ids.begin() + it.c.states.back().pos);
            it.c.salt = c.salt;
            it.c.prompt = std::min(c.prompt, it.c.states.back().pos);
            it.c.name = disk_name(it.c.salt, it.c.tokens);
            const uint64_t b = disk_->file_bytes(it.c.tokens.size(), it.c.salt.size(), it.c.states.size());
            if (b > room || std::ranges::any_of(items, [&](const Item& o) { return o.c.name == it.c.name; })) continue;
            room -= b;
            items.push_back(std::move(it));
        }
        // the earlier files first: those that must go make room on the disk before anything is written
        const uint64_t base = disk_->newest_stamp();
        int kept = 0, deleted = 0;
        for (size_t c = 0; c < disk_->convs().size();) {
            const DiskConv& d = disk_->convs()[c];
            if (std::ranges::any_of(items, [&](const Item& o) { return o.c.name == d.name; })) ++c;   // written anew
            else if (d.bytes <= room) room -= d.bytes, ++kept, ++c;
            else disk_->remove(c), ++deleted;
        }
        int wrote = 0;
        uint64_t bytes = 0;
        const std::span<uint8_t> stage = items.empty() ? std::span<uint8_t>{} : disk_stage();
        if (!items.empty() && stage.empty()) std::printf("nano engine: disk store: no pinned memory for its buffer, nothing written\n"), items.clear();
        const auto ok = [](const Result<void>& r, std::string* e) { return r ? true : (*e = r.error().message, false); };
        for (size_t k = 0; k < items.size(); ++k) {
            Item& it = items[k];
            const size_t B = it.c.blocks();
            const int n = static_cast<int>(it.c.tokens.size());
            it.c.stamp = base + (items.size() - k);
            DiskMover from;
            from.move = [&](size_t piece, uint8_t* host, std::string* e) {
                if (piece >= B) {
                    std::memset(host + state_b_, 0, disk_->layout().state - state_b_);
                    return ok(F_->state_to_host(it.slot, it.entry[piece - B], host), e);
                }
                const int at = static_cast<int>(piece) * kDiskRows;
                return ok(F_->rows_to_host(it.slot, at, std::min(kDiskRows, n - at), kDiskRows, host), e);
            };
            from.wait = [&](std::string* e) { return ok(F_->sync(), e); };
            std::string err;
            if (disk_->write(it.c, stage, from, &err)) ++wrote, bytes += it.c.bytes;
            else std::printf("nano engine: disk store: a conversation was not stored: %s\n", err.c_str());
        }
        std::printf("nano engine: disk store: wrote %d conversations (%.2f GB), kept %d older files, deleted %d, in %.2f s\n", wrote,
                    static_cast<double>(bytes) / 1e9, kept, deleted, ms_between(t0, Clock::now()) / 1000.0);
        std::fflush(stdout);
    }

    // The fork point is taken only this far past where the read starts (an eighth of the stride, at least 16: 1,024
    // at 8,192, the Qwen engine's kForkMin; closer, the next question reads little anyway) and before the last token.
    int fork_min() const { return std::max(16, o_.snap_stride / 8); }

    // Lever 54 (README "Read order"; the Qwen engine's lever 55, its src/engine/read_order.h): the reading slot whose
    // chunk the round runs. Rank = rows left after the cache match less the rows read for other slots since the request
    // got its slot = T - reused - (rows read in all since then): every row read lowers every waiting rank by one, so
    // the order of those admitted stays (the shortest first, each read to its end), and a later arrival goes first only
    // while its own rest is smaller than what an earlier one still has to wait (the cap: once the rows read for others
    // reach its rest, nothing that comes later overtakes it). Ties to the earlier request. A leader takes the rank of
    // its most urgent waiting follower (as that would rank with its pick at admission), so a short request that waits
    // for a long read's shared part does not wait behind other reads too. -1: no slot reads.
    int next_read() const {
        const int S = static_cast<int>(slots_.size());
        const std::array<int64_t, 32> rank = read_ranks();
        int best = -1;
        for (int i = 0; i < S; ++i) {
            const Slot& l = slots_[static_cast<size_t>(i)];
            if (!l.job || l.state != SlotState::prefill || !l.started || l.end) continue;
            const int64_t r = rank[static_cast<size_t>(i)], b = best >= 0 ? rank[static_cast<size_t>(best)] : 0;
            if (best < 0 || r < b || (r == b && l.job->id < slots_[static_cast<size_t>(best)].job->id)) best = i;
        }
        return best;
    }
    // next_read's ranks by slot (a leader's the lowest of its own and its followers'; INT64_MAX: no read of its own)
    std::array<int64_t, 32> read_ranks() const {
        const int S = static_cast<int>(slots_.size());
        std::array<int64_t, 32> rank;
        rank.fill(INT64_MAX);
        for (int i = 0; i < S; ++i) {
            const Slot& l = slots_[static_cast<size_t>(i)];
            if (!l.job || l.state != SlotState::prefill) continue;
            const int64_t r = std::ssize(l.job->ids) - (l.started ? l.reused : l.pick_r) - (read_total_ - l.wait_from);
            const int at = l.started ? i : l.lead;
            rank[static_cast<size_t>(at)] = std::min(rank[static_cast<size_t>(at)], r);
        }
        return rank;
    }

    // One read's piece of a round's chunk (round step 3): plan_read decides its rows and its snapshots (those before
    // the chunk taken right there, those inside it planned), read_done counts it once the chunk ran.
    struct ReadPlan {
        int i = -1, n = 0, T = 0, logit_rows = 0, nin = 0, had = 0;
        bool keep_end = false;
        std::array<Forward::SnapAt, Forward::kSnapsInChunk> in{};
    };
    // The rows of slot i's next piece: a chunk, prompt_budget's piece while others write, cut at the next stride point,
    // the fork point and a follower's point; plan_read's rows, without moving the slot's last cut.
    int piece_rows(int i, bool writers) const {
        const Slot& l = slots_[static_cast<size_t>(i)];
        const int T = static_cast<int>(l.job->ids.size()), b = l.prefill_done, stride = o_.snap_stride;
        int n = std::min(o_.prompt_chunk, T - b);
        // prompt_budget: while other slots write, a long prompt goes in pieces over rounds (same values: a row's bits
        // do not depend on where the chunks are cut), so the writers keep stepping
        if (o_.prompt_budget > 0 && writers) n = std::min(n, o_.prompt_budget);
        // lever 53: a read ahead goes in pieces, so a request that comes waits for one at most
        if (l.job->ahead) n = std::min(n, std::max(2, o_.read_ahead_piece));
        // stride points every snap_stride tokens after the last cut: from a read's start (position 0 or a snapshot, so
        // at whole chunks: the chunks a read cuts anyway) and from the fork point (and from a follower's point, lever
        // 54: a cut like the fork point, so a snapshot is taken there)
        const int cut = b == l.fork || std::ranges::binary_search(l.sibs, b) ? b : l.cut;
        const int next = stride > 0 ? cut + ((b - cut) / stride + 1) * stride : T;
        if (next < T) n = std::min(n, next - b);
        if (l.fork > b) n = std::min(n, l.fork - b);
        if (const auto s = std::ranges::upper_bound(l.sibs, b); s != l.sibs.end()) n = std::min(n, *s - b);
        // no piece leaves a single row (a chunk, budget or stride cut at T - 1; the fork point lies before it): the
        // read's last piece has 2 rows at least, so the tail lies inside it or where it starts, as in a resumed read. A
        // row's bits do not depend on the cut.
        if (T - b - n == 1) n = n > 2 ? n - 1 : n + 1;
        return n;
    }
    // false: a snapshot could not be kept (the caller finishes the request)
    bool plan_read(int i, bool writers, ReadPlan& rp) {
        Slot& l = slots_[static_cast<size_t>(i)];
        const Job& j = *l.job;
        const int T = static_cast<int>(j.ids.size()), b = l.prefill_done, stride = o_.snap_stride;
        if (!l.reading) l.read_start = Clock::now(), l.reading = true;
        if (b == l.fork || std::ranges::binary_search(l.sibs, b)) l.cut = b;
        const int n = piece_rows(i, writers);
        // Snapshots (README "Which entry"). Where the chunk starts: the system head end when a cut put it there; where
        // the read starts (the slot's own position: the end of the last reply, where an edit of the last message comes
        // back to; a snapshot the read resumed from is there already); stride points every snap_stride tokens after the
        // last cut and the fork point.
        const int K = F_->snapshots(), tail = T - kTailRest;
        const bool last = n == T - b;
        // lever 53: a read ahead keeps no snapshot (the next turn goes on from the slot's own state, and takes its own
        // read start there), writes no logits row and keeps no end
        const bool snaps = j.cache && !j.ahead;
        bool kept = true;
        if (snaps) {
            if (b == l.sys) kept = keep_snapshot(i, kSys);
            if (kept && b > 0 && (b == l.reused || (stride > 0 && (b - l.cut) % stride == 0)))
                kept = keep_snapshot(i, kPoint, -1, b == l.cut && b > l.reused ? kSnapLast : kSnapSecond);
            // a last piece of 2 rows starts at the tail
            if (kept && last && b == tail && b != l.sys) kept = keep_snapshot(i, kTail);
        }
        // Inside the chunk (Forward::run_snap, no extra pass): the system head end (new conversations behind the same
        // system prompt and tools), and in the read's last chunk its tail (the same prompt again, or a next turn whose
        // history leaves the written tokens right after the prompt); with both, the planned system head end is the
        // guard the tail must not take (it may replace an older tail below it).
        int k_sys = -1, k_tail = -1;
        const bool sys_in = snaps && l.sys > b && l.sys < b + n, tail_in = snaps && last && tail > b && tail != l.sys;
        const auto place = [&] {
            k_sys = sys_in ? std::max(-1, entry_for(i, l.sys, -1)) : -1;
            k_tail = tail_in ? tail_entry(i, tail, k_sys, k_sys) : -1;
        };
        if (kept) place();
        // The last chunk's start when the read has more than one (a prompt that leaves this one inside its last chunk):
        // kept when nothing inside the chunk takes an entry, else only into an entry those leave empty; never in place
        // of where the read started (an edit anywhere in this turn comes back to that one).
        if (kept && snaps && last && b > l.reused) {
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
        if (!kept) return false;
        rp = ReadPlan{};
        rp.i = i, rp.n = n, rp.T = T;
        std::array<uint8_t, Forward::kSnapsInChunk> in_kind{};
        if (k_sys >= 0) rp.in[static_cast<size_t>(rp.nin)] = {k_sys, l.sys - b}, in_kind[static_cast<size_t>(rp.nin++)] = kSys;
        if (k_tail >= 0) rp.in[static_cast<size_t>(rp.nin)] = {k_tail, tail - b}, in_kind[static_cast<size_t>(rp.nin++)] = kTail;
        for (int x = 0; x < rp.nin; ++x) {
            rp.had += F_->snap_pos(i, rp.in[static_cast<size_t>(x)].k) >= 0;
            if (!own_entry(i, rp.in[static_cast<size_t>(x)].k)) return false;
            kind_[static_cast<size_t>(i * K + rp.in[static_cast<size_t>(x)].k)] = in_kind[static_cast<size_t>(x)];
        }
        rp.logit_rows = last && !j.ahead ? 1 : 0;  // the head only for the prompt's last row (about 6 ms a chunk)
        rp.keep_end = repeat_ && snaps && last;    // the read's last piece keeps its end for exact repeats
        return true;
    }
    // After the chunk ran: snapshot counts, the kept end, the read's counters and progress. True: the read ended (the
    // caller then chooses its first token from the piece's logits row).
    bool read_done(const ReadPlan& rp) {
        const int i = rp.i, T = rp.T, K = F_->snapshots();
        Slot& l = slots_[static_cast<size_t>(i)];
        Job& j = *l.job;
        cstats_.snapshots_taken += rp.nin, cstats_.snapshots_thinned += rp.had;
        if (rp.keep_end) {   // the slot's kept end is this read's now, with the snapshot its last 2 rows go on from
            KeptEnd& e = end_[static_cast<size_t>(i)];
            e = KeptEnd{};
            if (F_->end_at(i) == T) {
                e.T = T, e.live = true;
                for (int s = 0; s < K && F_->end_rows(i) == T - kTailRest; ++s)
                    if (F_->snap_pos(i, s) == T - kTailRest) e.k = s, e.gen = F_->snap_gen(i, s);
            }
        }
        l.prefill_done += rp.n;
        read_total_ += rp.n;
        l.read_ms = ms_between(l.read_start, Clock::now());
        Progress pr;
        pr.total = T, pr.cached = l.reused, pr.processed = l.prefill_done, pr.ms = l.read_ms;
        j.sink->progress(pr);
        if (j.ahead) {   // lever 53
            if (o_.test_ahead_piece) o_.test_ahead_piece(l.prefill_done, T);
            if (l.prefill_done == T) finish(i, FinishReason::stop);   // the slot idles, holding the read ahead
            return false;
        }
        if (l.prefill_done != T) return false;
        l.prompt_ms = l.read_ms;
        return true;
    }
    // Lever 78 (README "Prompts of several slots in one pass"): pack_ holds the round's first piece; the whole rests of
    // other reads (text only, each read to its end in this chunk) join it in the read order while joining pays. A read
    // left out is read in a later round, after this chunk and a writers' round: joining moves it, and every read that
    // would wait behind it, up by its own chunk and that round less what it adds to this chunk (chunk_ms(R + b) -
    // chunk_ms(R)), and moves the reads already packed back by the latter. Every row has the bits it has read alone
    // (Forward::run_packed), so only the times change. At most the chunk's rows (prompt_budget's while others write,
    // NIBBLER_NANO_PACK's).
    void pack_reads(bool writers) {
        const int S = static_cast<int>(slots_.size());
        int cap = std::min(o_.prompt_chunk, pack_rows_);
        if (o_.prompt_budget > 0 && writers) cap = std::min(cap, o_.prompt_budget);
        int R = pack_[0].n;
        if (R >= cap) return;
        const std::array<int64_t, 32> rank = read_ranks();
        const auto before = [&](int a, int b) {   // a reads before b (ties: the earlier request)
            const int64_t ra = rank[static_cast<size_t>(a)], rb = rank[static_cast<size_t>(b)];
            return ra < rb || (ra == rb && slots_[static_cast<size_t>(a)].job->id < slots_[static_cast<size_t>(b)].job->id);
        };
        const auto rest = [&](int c) {
            const Slot& q = slots_[static_cast<size_t>(c)];
            return static_cast<int>(q.job->ids.size()) - q.prefill_done;
        };
        const auto packed = [&](int c) { return std::ranges::any_of(pack_, [c](const ReadPlan& p) { return p.i == c; }); };
        std::vector<int> cand;
        for (int c = 0; c < S; ++c) {
            const Slot& q = slots_[static_cast<size_t>(c)];
            if (packed(c) || !q.job || q.state != SlotState::prefill || !q.started || q.end || !q.job->rows.empty() || q.job->ahead)
                continue;
            // kv_pool: only a read whose rows have their memory (admission gave it; the guard in the read loop is not run here)
            if (pooled_ && F_->kv_room(c) < static_cast<int>(q.job->ids.size())) continue;
            if (const int b = rest(c); b >= 1 && b <= cap - R && piece_rows(c, writers) == b) cand.push_back(c);
        }
        std::ranges::sort(cand, before);
        // the writers' part of a round: slots that write now, and the reads that end in this chunk (they step in this
        // round's decode step already; without it seven cold prompts of 60 rows went as six and one)
        double round = writers || pack_[0].logit_rows > 0 ? writer_ms_ : 0.0;
        for (const int c : cand) {
            const int b = rest(c);
            if (R + b > cap) continue;
            int behind = 0;   // reads that wait for c's piece when it goes alone: those after it, followers of reads after it or of it
            for (int o = 0; o < S; ++o) {
                const Slot& q = slots_[static_cast<size_t>(o)];
                if (o == c || !q.job || q.state != SlotState::prefill || q.end) continue;
                const int at = q.started ? o : q.lead;
                if (at == c || (!packed(at) && slots_[static_cast<size_t>(at)].job && before(c, at))) ++behind;
            }
            const double add = chunk_ms(R + b) - chunk_ms(R);
            if ((1 + behind) * (round + chunk_ms(b) - add) <= static_cast<double>(pack_.size()) * add) continue;
            ReadPlan rp;
            if (!plan_read(c, writers, rp)) {
                finish(c, FinishReason::error, "the engine could not keep a snapshot");
                continue;
            }
            pack_.push_back(rp);
            R += rp.n;
            round = writer_ms_;
        }
    }
    // Lever 78: a prompt chunk's time by its rows (README "Read order": the App's fastest settings, one request at a
    // time, the steplog's chunk ms, medians of three), interpolated, past the table at its last slope; pack_reads weighs
    // only differences and ratios of it.
    static double chunk_ms(int rows) {
        static constexpr std::array<std::pair<int, double>, 16> t = {{{2, 31.9},
                                                                     {4, 36.0},
                                                                     {8, 43.6},
                                                                     {16, 58.0},
                                                                     {32, 71.8},
                                                                     {48, 76.2},
                                                                     {64, 85.9},
                                                                     {96, 101.2},
                                                                     {128, 106.3},
                                                                     {192, 132.0},
                                                                     {256, 154.5},
                                                                     {384, 179.1},
                                                                     {512, 213.0},
                                                                     {1024, 313.1},
                                                                     {2048, 514.5},
                                                                     {4096, 922.7}}};
        if (rows <= t[0].first) return t[0].second;
        for (size_t k = 1; k < t.size(); ++k)
            if (rows <= t[k].first)
                return t[k - 1].second + (t[k].second - t[k - 1].second) * (rows - t[k - 1].first) / (t[k].first - t[k - 1].first);
        const auto& a = t[t.size() - 2];
        const auto& z = t[t.size() - 1];
        return z.second + (z.second - a.second) * (rows - z.first) / (z.first - a.first);
    }

    // Lever 54, one leader per shared prefix (the SGLang study 2026-12-21; the Qwen engine's open_read point (6)): job j,
    // just given slot i with pick p, shares more of its prompt with a read in progress than the cache gives it now. It
    // waits (a follower) until that read stands at the point where the two prompts part, the leader keeps a snapshot
    // there, and the follower starts from a copy of it (lever 69) instead of reading the shared part too. The point is
    // one the leader's read takes anyway (its system head end, fork point, another follower's point, its tail) when one
    // lies within fork_min below where they part; else the leader's read is cut there (a pass more for it, so the wait
    // must save fork_min rows; a point it takes anyway, kLeadMin). False: no such read, start now.
    static constexpr int kLeadMin = 16;
    bool follow(int i, const Pick& p) {
        Slot& l = slots_[static_cast<size_t>(i)];
        const Job& j = *l.job;
        if (read_rr_ || p.end || !o_.cache || !j.cache || o_.snap_stride <= 0 || F_->snapshots() <= 0 || slot_keep_ <= 0) return false;
        const int T = static_cast<int>(j.ids.size()), fm = fork_min();
        int lead = -1, at = 0;
        bool cut = false;
        for (size_t s = 0; s < slots_.size(); ++s) {
            const Slot& o = slots_[s];
            if (static_cast<int>(s) == i || !o.job || !o.started || o.state != SlotState::prefill || o.end || !o.job->cache || o.job->salt != j.salt)
                continue;
            const int To = static_cast<int>(o.job->ids.size()), b = o.prefill_done, tail = To - kTailRest;
            int q = std::min({static_cast<int>(shared_prefix(o.job->ids, j.ids)), T - kTailRest, tail});
            if (q <= b) continue;   // read past it already: best_copy saw its snapshots
            int fp = q == tail ? q : -1;
            for (const int x : {o.sys, o.fork})
                if (x > b && x <= q) fp = std::max(fp, x);
            for (const int x : o.sibs)
                if (x > b && x <= q) fp = std::max(fp, x);
            const bool c = fp < 0 || q - fp >= fm;
            if (!c) q = fp;
            if (q - p.r < (c ? fm : kLeadMin) || q <= at) continue;
            lead = static_cast<int>(s), at = q, cut = c;
        }
        if (lead < 0) return false;
        Slot& o = slots_[static_cast<size_t>(lead)];
        l.state = SlotState::prefill;
        l.started = false;
        l.lead = lead, l.lead_id = o.job->id, l.lead_at = at, l.pick_r = p.r;
        if (cut && !std::ranges::binary_search(o.sibs, at)) o.sibs.insert(std::ranges::upper_bound(o.sibs, at), at);
        if (slot_trace_)
            std::printf("nano slot: request %llu (%zu ids) -> slot %d: waits for slot %d's read to reach %d (its pick: %d)\n",
                        static_cast<unsigned long long>(j.id), j.ids.size(), i, lead, at, p.r), std::fflush(stdout);
        return true;
    }

    // A follower's start (lever 54): its slot's own pick, or a copy of another slot's snapshot when that reuses more (as
    // choose_slot's fallback, now that its leader has read the shared part).
    Pick repick(int i, const Job& j) const {
        Pick p = pick_for(i, j);
        if (p.end || slot_keep_ <= 0) return p;
        // (lever 31: a copy writes the slot's rows, so not over rows it shares with others than the source)
        if (const CopyFrom cp = best_copy(j); cp.src >= 0 && cp.src != i && cp.q > p.r && F_->kv_copies(cp.src, i)) {
            p.own_r = p.r;
            p.r = cp.q, p.snap = -1, p.live = false;
            p.copy_src = cp.src, p.copy_k = cp.k, p.copy_m = cp.m;
        }
        return p;
    }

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
    // this chunk) nor `keep` (tail_entry's newest entry). Of all kinds: the one whose neighbours, b counted,
    // lie closest together (of equal gaps the lowest; position 0 counts as the lowest's left neighbour), so the kept
    // ones stay spread over the conversation and an edit anywhere in it finds one near (lever 32; with 2 per slot this
    // is the newer one). tails_only: the lowest tail - the newer ones are where this turn's read started (the last
    // turn's tail) and the next turn's resume point, the snapshots its client most likely comes back to (review of
    // lever 68: the spread rule kept an old tail and dropped the read start). -1: none.
    int thin(int i, int b, int except, bool tails_only, int g = -1, int keep = -1) const {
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
            if (k < 0 || k == except || k == keep || (k == g && K > 1)) continue;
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
    // guard): entry_for's entry (a tail: tail_entry's), never `except`. False on a GPU error. (Lever 31: none of kind
    // kPoint when only another conversation's kSnapLast could make room for it, unless a request waits for it: most.)
    bool keep_snapshot(int i, uint8_t kind, int except = -1, SnapRank most = kSnapSecond) {
        const int K = F_->snapshots(), b = F_->pos(i);
        if (K <= 0 || b < 1) return true;
        const int dst = kind == kTail ? tail_entry(i, b, except) : entry_for(i, b, except);
        if (dst == -2 && kind == kSys)
            for (int k = 0; k < K; ++k)
                if (F_->snap_pos(i, k) == b) kind_[static_cast<size_t>(i * K + k)] = kSys;
        if (dst < 0) return true;
        const bool had = F_->snap_pos(i, dst) >= 0;
        if (!own_entry(i, dst, kind == kPoint ? most : kSnapLast)) return kind == kPoint;
        kind_[static_cast<size_t>(i * K + dst)] = kind;
        if (F_->snapshot(i, dst)) return ++cstats_.snapshots_taken, cstats_.snapshots_thinned += had, true;
        F_->drop_snap(i, dst);
        return false;
    }

    // The entry for a read's tail at position `at` (kTailRest before its end): an empty one (not `except`), else the
    // slot's lowest tail other than the guard (thin(); `g` >= 0: the guard is that entry, the system head end planned in
    // the same chunk), else (lever 90) a point by the spread rule, but never the guard nor the slot's newest entry, else
    // none (-1). Points mark places along the conversation (the system head end, where reads start, stride and fork
    // points) that later questions and edits come back to, the newest of them where a new question about what was just
    // read resumes (the last stride point, the fork point); the tail is where the next turn resumes when its client
    // sends the last reply back otherwise (drops the thinking, spells it anew) and where the same prompt again does. A
    // long read's stride points used to fill every entry, so with 3 per slot no tail was kept and every such turn read
    // all turns since the last point again (up to the fork point's eighth of the stride, plus the turn).
    int tail_entry(int i, int at, int except, int g = -1) const {
        const int K = F_->snapshots();
        int dst = -1, top = -1;
        for (int k = 0; k < K; ++k) {
            const int q = F_->snap_pos(i, k);
            if (q == at) return -1;
            if (q < 0 && dst < 0 && k != except) dst = k;
            if (q >= 0 && k != except && (top < 0 || q > F_->snap_pos(i, top))) top = k;
        }
        if (dst >= 0 || K <= 0) return dst;
        dst = thin(i, at, except, true, g);
        return dst >= 0 ? dst : thin(i, at, except, false, g, top);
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
            if (!c.valid || c.fork || c.salt != j.salt) continue;   // (lever 31: a fork made for this request is no turn of its own)
            const size_t m = shared_prefix(c.ids, j.ids);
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

    // Levers 20 / 33 (kv_pool, README "One cache pool shared by all slots"). A slot's memory runs this many rows ahead
    // of what it needs, so the pool maps in batches (a map costs tens of microseconds of host time, lab/kvpool) rather
    // than in many rounds.
    static constexpr int kKvAhead = 4096;
    // The most rows slot i may hold now: the context, or where its cache memory ends (without the pool: the context).
    int lim(int i) const { return std::min(o_.max_context, F_->kv_room(i)); }
    // The rows slot s must keep: a reader its prompt and the first row it writes (and a follower that has not started
    // the idle conversation its start may go on from), a writer its next round's widest window, an idle slot its cached
    // conversation, an empty one none; lever 31: a conversation on a shelf what its snapshots go on from.
    int kv_keep(int s) const {
        const int pos = s < static_cast<int>(slots_.size()) ? F_->pos(s) : 0, C = F_->max_context();
        if (job_in(s)) {
            const Slot& l = slots_[static_cast<size_t>(s)];
            if (l.state == SlotState::decoding) return std::min(C, pos + F_->max_window() + 1);
            return std::min(C, std::max(static_cast<int>(l.job->ids.size()) + 1, pos));
        }
        return !cached_[static_cast<size_t>(s)].valid ? 0 : shelved_ ? std::max(pos, top_snap(s)) : pos;
    }
    // Slot s down to the rows it must keep: what it holds past them is no conversation's (a reply's rows ahead, an
    // earlier conversation's tail). An empty slot is reset first (its position goes to 0 with its memory).
    bool kv_trim(int s) {
        const int keep = kv_keep(s);
        if (F_->kv_room(s) <= keep) return true;
        if (s < static_cast<int>(slots_.size()) && keep < F_->pos(s)) {
            if (!F_->reset(s)) return false;
            end_[static_cast<size_t>(s)] = KeptEnd{};
        }
        auto r = F_->kv_shrink(s, keep);
        if (!r) std::printf("nano engine: %s\n", r.error().message.c_str());
        return static_cast<bool>(r);
    }
    // An idle conversation gives its memory back: the slot as if it had never held it (its snapshots and kept end go);
    // `snap`: for want of snapshots, not of cache memory (the counters).
    bool kv_evict(int s, bool snap = false) {
        cached_[static_cast<size_t>(s)] = Cached{};
        for (int k = 0; k < F_->snapshots(); ++k) F_->drop_snap(s, k);
        const bool slot = s < static_cast<int>(slots_.size());
        ++cstats_.evictions, ++(snap ? cstats_.evictions_snapshots : cstats_.evictions_pages);
        if (slot_trace_) std::printf("nano slot: %s's idle conversation gives its cache memory back\n", holder_name(s).c_str()), std::fflush(stdout);
        if (slot) end_[static_cast<size_t>(s)] = KeptEnd{};
        if (slot && !F_->reset(s)) return false;
        auto r = F_->kv_shrink(s, 0);
        if (!r) std::printf("nano engine: %s\n", r.error().message.c_str());
        return static_cast<bool>(r);
    }
    // The most rows up to `want` that slot i reaches with the chunks it holds and the free ones (at least its kv_room),
    // with `share` > 0 (an empty slot) as a fork of so many rows of holder src's.
    int kv_reach(int i, int want, int src, int share) const {
        const size_t free = F_->kv_free_chunks();
        int lo = std::max(F_->kv_room(i), share), hi = std::min(want, F_->max_context());
        if (share > 0 && F_->kv_grow_chunks(i, share, src, share) > free) return 0;
        while (lo < hi) {   // kv_grow_chunks grows with the rows asked for
            const int mid = lo + (hi - lo + 1) / 2;
            if (F_->kv_grow_chunks(i, mid, share > 0 ? src : -1, share) <= free) lo = mid;
            else hi = mid - 1;
        }
        return lo;
    }
    // Slot i gets cache memory up to `want` rows, at least up to `must`: what the free chunks reach first, then what
    // other slots hold past what they keep (nothing lost), then the idle conversations', least recently used first
    // (never slot `keep`'s, whose rows a copy is about to read). Others give only when the free chunks do not reach
    // `must`, so two writers in a full pool do not take each other's rows ahead round by round. False: not even `must`
    // (the pool is full of what running requests hold), or the driver refused (printed). Lever 31: the holders are the
    // slots and the shelves, old versions go before the other conversations, and share > 0 makes the empty slot a fork
    // of that many rows of holder keep's, which it shares.
    bool kv_make_room(int i, int want, int must, int keep, int share = 0) {
        want = std::min(want, F_->max_context());
        must = std::min(must, want);
        bool failed = false;
        const auto grow = [&](int n) {
            if (F_->kv_room(i) >= n) return true;
            auto g = share > 0 && F_->kv_room(i) == 0 ? F_->kv_grow(i, n, keep, share) : F_->kv_grow(i, n);
            if (!g) std::printf("nano engine: %s\n", g.error().message.c_str()), failed = true;
            return g && *g;
        };
        // all of want, else as far as the free chunks reach when that is far enough
        const auto take = [&] {
            if (grow(want)) return true;
            const int n = kv_reach(i, want, keep, F_->kv_room(i) == 0 ? share : 0);
            return !failed && n >= must && grow(n);
        };
        if (take()) return true;
        // the shelves first (a writer maps its rows ahead again), and only until `must` fits: an unmap is the dear part
        const int S = static_cast<int>(cached_.size());
        const auto need = [&] { return F_->kv_grow_chunks(i, must, share > 0 ? keep : -1, share); };
        for (int s = S - 1; s >= 0 && !failed && need() > F_->kv_free_chunks(); --s)
            if (s != i && !kv_trim(s)) failed = true;
        if (failed) return false;
        if (take()) return true;
        std::vector<int> idle;
        for (int s = 0; s < S; ++s)
            if (s != i && s != keep && !job_in(s) && cached_[static_cast<size_t>(s)].valid) idle.push_back(s);
        std::ranges::sort(idle, [&](int a, int b) {
            const Cached &x = cached_[static_cast<size_t>(a)], &y = cached_[static_cast<size_t>(b)];
            return shelved_ && x.spare != y.spare ? x.spare : x.used < y.used;
        });
        // no conversation is given up for nothing: all of them together must make room
        if (F_->kv_free_chunks() + F_->kv_gain(idle) < need()) return false;
        for (const int s : idle) {
            // an empty slot takes the memory of the conversation that goes as it is mapped (an unmap is the dear part)
            if (shelved_ && share == 0 && F_->kv_room(i) == 0 && F_->kv_own(s, 0)) F_->exchange_rows(i, s);
            if (!kv_evict(s) || failed) return false;
            if (take()) return true;
        }
        return false;
    }
    // A request's prompt gets its memory when it takes slot i (pick p): every row it reads and its first written row,
    // so a read never stops for memory halfway. A copy's source keeps its rows; when that is what leaves too little, the
    // slot's own pick is tried without the copy. False: the job waits in the queue.
    bool kv_admit(int i, const Job& j, Pick& p) {
        const int T = static_cast<int>(j.ids.size());
        if (kv_make_room(i, T + kKvAhead, T + 1, p.copy_src)) return true;
        if (p.copy_src < 0) return false;
        Pick own = pick_for(i, j);
        if (!kv_make_room(i, T + kKvAhead, T + 1, -1)) return false;
        p = own;
        return true;
    }

    // ---- Lever 31: conversations on shelves (README "Conversations shared by all slots"; the choices: shelf.h) ----

    // Holders 0 .. slots - 1 are the slots, those from there on the shelves (Forward::holders).
    bool job_in(int h) const { return h < static_cast<int>(slots_.size()) && slots_[static_cast<size_t>(h)].job != nullptr; }
    std::string holder_name(int h) const {
        const int S = static_cast<int>(slots_.size());
        return h < S ? std::format("slot {}", h) : std::format("shelf {}", h - S);
    }
    // holder h's highest snapshot, -1: none
    int top_snap(int h) const {
        int top = -1;
        for (int k = 0; k < F_->snapshots(); ++k) top = std::max(top, F_->snap_pos(h, k));
        return top;
    }

    // Entry k of slot i about to be written: memory for it, from what is worth no more than `most` elsewhere (pick_snap)
    // when none is free. There is always some for a slot: the entries' memory is slots x snapshots, and what no running
    // request holds may go. (Without shelves the entry's memory is its own.)
    bool own_entry(int i, int k, SnapRank most = kSnapLast) {
        while (shelved_ && !F_->snap_own(i, k))
            if (!evict_snap(i, most)) return false;
        return true;
    }
    // The tokens and the salt of holder h's conversation (a running request's prompt), null: none
    const std::vector<int32_t>* tokens_of(int h, const std::string*& salt) const {
        if (job_in(h)) {
            const Job& j = *slots_[static_cast<size_t>(h)].job;
            return salt = &j.salt, j.cache ? &j.ids : nullptr;
        }
        const Cached& c = cached_[static_cast<size_t>(h)];
        return salt = &c.salt, c.valid ? &c.ids : nullptr;
    }
    // HeldConv::kin of holder h's conversation; false: no other one begins with the tokens up to its first snapshot.
    bool count_kin(int h, HeldConv& v) const {
        const std::string *salt = nullptr, *other = nullptr;
        const std::vector<int32_t>* a = tokens_of(h, salt);
        const size_t p = static_cast<size_t>(std::max(0, F_->snap_pos(h, guard(h))));
        if (!a || p < 1 || a->size() < p) return false;
        for (int o = 0; o < static_cast<int>(cached_.size()); ++o) {
            const std::vector<int32_t>* b = o == h ? nullptr : tokens_of(o, other);
            if (!b || b->size() < p || *other != *salt || !std::equal(a->begin(), a->begin() + static_cast<std::ptrdiff_t>(p), b->begin())) continue;
            ++v.kin, v.kin_used = std::max(v.kin_used, job_in(o) ? UINT64_MAX : cached_[static_cast<size_t>(o)].used);
        }
        return v.kin > 0;
    }
    bool evict_snap(int i, SnapRank most) {
        std::vector<HeldConv> convs;
        std::vector<int> at;   // their holders
        const int S = static_cast<int>(slots_.size()), K = F_->snapshots();
        for (int h = 0; h < static_cast<int>(cached_.size()); ++h) {
            const Cached& c = cached_[static_cast<size_t>(h)];
            HeldConv v;
            for (int k = 0; k < K; ++k)
                if (const int m = F_->snap_mem(h, k); m >= 0) v.snaps[static_cast<size_t>(v.n++)] = {F_->snap_pos(h, k), m};
            if (v.n == 0) continue;
            std::sort(v.snaps.begin(), v.snaps.begin() + v.n, [](const HeldSnap& a, const HeldSnap& b) { return a.pos < b.pos; });
            v.running = job_in(h), v.asks = v.running && h == i ? F_->pos(i) : -1;
            v.pinned = h == pin_ || (v.running && !slots_[static_cast<size_t>(h)].started);
            v.old = !v.running && c.spare;
            v.used = v.running ? UINT64_MAX : c.used;
            v.guard = F_->snap_mem(h, guard(h));
            v.tail = c.prompt - kTailRest, v.end = static_cast<int>(c.ids.size());
            convs.push_back(v), at.push_back(h);
        }
        SnapVictim v = pick_snap(convs);
        // a first one: whether others begin with it is looked up only when it would go (a comparison of tokens)
        for (size_t n = 0; n < convs.size() && v.mem >= 0 && v.rank < kSnapLast; ++n) {
            const auto c = std::ranges::find_if(convs, [&](const HeldConv& a) { return a.guard == v.mem && a.kin == 0; });
            if (c == convs.end() || !count_kin(at[static_cast<size_t>(c - convs.begin())], *c)) break;
            v = pick_snap(convs);
        }
        if (v.mem < 0 || v.rank > most) return false;
        ++cstats_.snapshots_dropped;
        if (slot_trace_) std::printf("nano slot: slot %d takes a snapshot's memory (rank %d)\n", i, v.rank), std::fflush(stdout);
        for (int h = 0; h < static_cast<int>(cached_.size()); ++h) {
            bool had = false;
            for (int k = 0; k < K; ++k)
                if (F_->snap_mem(h, k) == v.mem) F_->drop_snap(h, k), had = true;
            if (had && h >= S && top_snap(h) < 1) (void)kv_evict(h, true);   // nothing left to go on from
        }
        return true;
    }

    // The conversations of slot i and shelf e change places (i's own state goes with the move: a pick from a snapshot,
    // or a read from 0, follows).
    bool swap_shelf(int i, int e) {
        const auto r = F_->exchange(i, e);
        if (!r) return std::printf("nano engine: %s\n", r.error().message.c_str()), false;
        std::swap(cached_[static_cast<size_t>(i)], cached_[static_cast<size_t>(e)]);
        for (int k = 0; k < F_->snapshots(); ++k)
            std::swap(kind_[static_cast<size_t>(i * F_->snapshots() + k)], kind_[static_cast<size_t>(e * F_->snapshots() + k)]);
        end_[static_cast<size_t>(i)] = KeptEnd{};
        return true;
    }
    // Before free slot i's conversation goes on a shelf: the state at its end becomes a snapshot when the reply is worth
    // it and an entry is to be had for something worth less (shelf.h end_entry, kSnapMiddle). False: nothing to go on
    // from is left of it, or nobody comes back to it, and it was dropped.
    static constexpr int kEndMin = 32;   // rows read again in the next turn's own chunk instead (as kAheadMin)
    bool to_shelf(int i) {
        const Cached& c = cached_[static_cast<size_t>(i)];
        const int K = F_->snapshots(), L = F_->pos(i);
        const bool held = c.valid && !c.ids.empty() && (!c.spare || i == pin_);
        if (held && L == static_cast<int>(c.ids.size()) && L - top_snap(i) > kEndMin) {
            std::array<int, 8> pos{};
            for (int k = 0; k < K; ++k) pos[static_cast<size_t>(k)] = F_->snap_pos(i, k);
            const int k = end_entry(std::span<const int>(pos.data(), static_cast<size_t>(K)), guard(i));
            if (k >= 0 && own_entry(i, k, kSnapMiddle)) {
                kind_[static_cast<size_t>(i * K + k)] = kPoint;
                if (F_->snapshot(i, k)) ++cstats_.snapshots_taken;
                else F_->drop_snap(i, k);
            }
        }
        if (held && top_snap(i) >= 1) return true;
        cstats_.evictions += held;
        if (c.valid || L > 0) (void)slot_clear(i);
        return false;
    }
    // An empty shelf for slot i's conversation, -1: none (its own is the one that goes). When all are taken, an old
    // version goes, else the least recently used.
    int free_shelf(int i) {
        int best = -1;
        for (int e = static_cast<int>(slots_.size()); e < static_cast<int>(cached_.size()); ++e) {
            const Cached& c = cached_[static_cast<size_t>(e)];
            if (!c.valid) return e;
            if (e == pin_) continue;
            const Cached* b = best >= 0 ? &cached_[static_cast<size_t>(best)] : nullptr;
            if (!b || (c.spare != b->spare ? c.spare : c.used < b->used)) best = e;
        }
        if (best < 0) return -1;
        const Cached& b = cached_[static_cast<size_t>(best)];
        if (i != pin_ && !b.spare && b.used > cached_[static_cast<size_t>(i)].used) return -1;
        return kv_evict(best, true) ? best : -1;   // (there are as many shelves as snapshots)
    }
    // Free slot i without a conversation: its own on a shelf (the shelf's number, for a fork of it), or dropped (-1).
    int empty_slot(int i) {
        if (!to_shelf(i)) return -1;
        const int e = free_shelf(i);
        if (e < 0) return ++cstats_.evictions, (void)slot_clear(i), -1;
        return swap_shelf(i, e) ? e : -1;
    }
    // Whether `rows` rows can be had now for holder h's conversation (h < 0: for an emptied slot, `share` of them a fork
    // of holder src's): the free chunks, those others hold past what they need (given back here), and the idle
    // conversations' but h's and src's. Asked before anything is moved, so that a request that waits changes nothing.
    bool kv_fits(int rows, int h, int src, int share) {
        const auto need = [&] { return h >= 0 ? F_->kv_grow_chunks(h, rows) : F_->kv_new_chunks(rows, share); };
        if (need() <= F_->kv_free_chunks()) return true;
        std::vector<int> idle;
        for (int s = static_cast<int>(cached_.size()) - 1; s >= 0; --s) {   // as kv_make_room: no more than it takes
            if (s == h) continue;
            if (!kv_trim(s)) return false;
            if (need() <= F_->kv_free_chunks()) return true;
            if (s != src && !job_in(s) && cached_[static_cast<size_t>(s)].valid) idle.push_back(s);
        }
        return need() <= F_->kv_free_chunks() + F_->kv_gain(idle);
    }
    // The seat of job j (a slot is free): its slot i, holding the conversation it goes on in - one it may have as it is,
    // a fork of another, a stored one still to be read (p.disk), or none - with the cache memory for its prompt, and p,
    // where it starts there. False: the pool has no room for it now (i: a free slot).
    bool seat(const Job& j, int& i, Pick& p) {
        const int S = static_cast<int>(slots_.size()), H = static_cast<int>(cached_.size()), T = static_cast<int>(j.ids.size());
        std::vector<HolderCand> c(static_cast<size_t>(H));
        std::vector<Pick> picks(static_cast<size_t>(H));
        int mem = 0;
        for (int h = 0; h < H; ++h) {
            if (job_in(h)) continue;
            const Cached& a = cached_[static_cast<size_t>(h)];
            const Pick q = picks[static_cast<size_t>(h)] = pick_for(h, j);
            c[static_cast<size_t>(h)] = {true, !a.valid || a.ids.empty() || a.spare, q.r > 0 && q.lost == 0 && F_->kv_own(h, q.r - 1), q.r, a.used};
            mem = std::max(mem, q.r);
        }
        CopyFrom cp = best_copy(j);
        DiskPick dk;
        if (disk_ && !disk_->convs().empty()) {   // as choose_slot
            mem = std::max(mem, cp.q);
            dk = disk_pick(j);
            if (dk.q < mem + (mem > 0 ? kDiskMin : 1)) dk = DiskPick{};
            if (dk.c >= 0) cp = CopyFrom{};
        }
        const SeatPick at = pick_seat(c, S, std::max(cp.q, dk.q));
        i = at.slot;
        int take = at.take, src = take < 0 ? cp.src : -1;
        if (take >= 0 && !kv_fits(T + 1, take, -1, 0)) return false;
        if (src >= 0 && !kv_fits(T + 1, -1, src, cp.q)) {
            // no room for both: the request takes the other conversation itself, when it is idle
            if (job_in(src) || !F_->kv_own(src, cp.q - 1) || !kv_fits(T + 1, src, -1, 0)) take = -1;
            else take = src, i = src < S ? src : i;
            src = -1;
        }
        if (take < 0 && src < 0 && !kv_fits(T + 1, -1, -1, 0)) return false;
        const auto moved = [&](const char* how, int h) {
            if (slot_trace_)
                std::printf("nano slot: request %llu (%d ids) -> slot %d: %s %s\n", static_cast<unsigned long long>(j.id), T, i, how,
                            holder_name(h).c_str()), std::fflush(stdout);
        };
        if (take >= 0) {
            if (take >= S) {
                moved("the conversation of", take);
                pin_ = take;
                (void)to_shelf(i);
                pin_ = -1;
                if (!swap_shelf(i, take)) return false;
            }
            p = pick_for(i, j);
            return kv_make_room(i, T + kKvAhead, T + 1, -1);
        }
        const bool old = src >= 0 && !job_in(src) && picks[static_cast<size_t>(src)].lost == 0;
        pin_ = src;
        const int e = empty_slot(i);
        if (src == i) src = e;
        // a fork shares rows with an empty slot only; no slot writes over rows it shares
        bool ok = F_->kv_room(i) == 0 || (src < 0 && F_->kv_own(i, 0)) || F_->kv_shrink(i, 0);
        ok = ok && kv_make_room(i, T + kKvAhead, T + 1, src, src >= 0 ? cp.q : 0);
        if (ok && src >= 0) {
            moved("a fork of", src);
            take_fork(i, src, cp, j);
            if (old) cached_[static_cast<size_t>(src)].spare = true;   // its next turn is this one
        }
        pin_ = -1;
        p = Pick{};
        if (dk.c >= 0) p.r = dk.q, p.disk = dk.c;
        else if (src >= 0) p = pick_for(i, j);
        return ok;
    }
    // Slot i, whose rows below cp.q are holder src's (kv_make_room), becomes a conversation of its own: the tokens job j
    // has in common with src's, and the snapshot at cp.q. As its only one that is its first (guard()), so it stays: where
    // the two part is where the next sub-agent starts, or the parent goes on.
    void take_fork(int i, int src, const CopyFrom& cp, const Job& j) {
        const int K = F_->snapshots();
        if (F_->copy_snap(src, cp.k, i, 0)) kind_[static_cast<size_t>(i * K)] = kind_[static_cast<size_t>(src * K + cp.k)];
        Cached& c = cached_[static_cast<size_t>(i)];
        c = Cached{};
        c.ids.assign(j.ids.begin(), j.ids.begin() + cp.m);
        c.salt = j.salt;
        c.prompt = cp.q;
        c.used = round_;
        c.valid = c.fork = true;
        ++cstats_.forks;
    }

    // A new request in slot i: from the slot's position, a snapshot, a copy of another slot's snapshot (lever 69), or
    // position 0.
    void start_slot(int i, const Pick& p) {
        Slot& l = slots_[static_cast<size_t>(i)];
        // lever 53: a read ahead leaves the copy index, the views and the hot ids as its slot's last request left them
        // (the next request takes them back to what it shares, as from any other conversation), and is no lookup
        const bool ahead = l.job->ahead;
        if (!ahead) note_divergence(i, p);
        l.state = SlotState::prefill;
        l.history = l.job->ids;
        if (o_.copy > 0 && !ahead) {
            // the slot's index from its last request, taken back to the part this prompt shares with it (lever 88: a
            // conversation's next turn indexes only its new tokens; the same index as one built anew)
            l.copy.start(l.job->ids, as_token);
            // the prediction after the prompt: newer than it, so the lookup (newest places first, kTries of them)
            // reaches it before the prompt's many repeats of common 3-grams, and the written text right after it goes
            // on from it. The 3-grams across its two ends are junk the window policy pays for once or twice.
            l.pred_begin = static_cast<int32_t>(l.job->ids.size());
            for (int32_t t : l.job->prediction) l.copy.push(t);
            l.pred_end = l.pred_begin + static_cast<int32_t>(l.job->prediction.size());
            // levers 83-85: the views as the copy index, from the slot's last request's (the same views up to where the
            // prompts' pieces part); then the job's tokens are not needed
            for (size_t k = 0; k < kViewKinds; ++k) {
                l.views[k].start(l.job->view_tokens[k], [](int32_t t) { return t; });
                std::vector<int32_t>().swap(l.job->view_tokens[k]);
            }
        }
        // the drafts' hot set takes the prompt's ids outside it (a topic word the reply will repeat), the prediction's last
        // (forward.h hot_note; nothing without mtp_hot's ring)
        if (o_.mtp > 0 && !ahead) {
            l.hot_noted0 = F_->hot_stats().noted;
            F_->hot_note(l.job->ids);
            F_->hot_note(l.job->prediction);
        }
        l.device_greedy = l.job->sp.temperature <= 0.0f && !(l.job->sp.penalized() && l.job->sp.last_n > 0);
        l.place = call_track_start(l.job->ids);
        // lever 70: ThinkControl starts where one_call does (a pass that goes on from the server's [TOOL_CALLS] or a
        // forced opening starts in that call), not in the answer
        l.reply = o_.test_think_open && l.job->think ? CallTrack{CallPlace::thinking} : call_track_start(l.job->ids);
        {   // head_screen: the margin the slot's choice needs (choose_and_emit: device argmax, or candidates with top_p 1)
            const SampleParams& sp = l.job->sp;
            const bool whole = sp.penalized() || l.job->top_logprobs >= 0 || (sp.top_p < 1.0f && sp.top_k > 0);
            F_->screen(i, Forward::screen_margin(l.device_greedy, sp.temperature, sp.min_p, sp.top_p, whole));
        }
        const int K = F_->snapshots(), T = static_cast<int>(l.job->ids.size());
        for (int k = 0; k < K; ++k)   // past the shared tokens they hold another conversation's state
            if (F_->snap_pos(i, k) > p.m) F_->drop_snap(i, k);
        // exact repeats: the slot's kept end stays valid while the requests that take the slot keep its tokens up to there
        // (they rewrite nothing below it, or the same rows: end_ok), not after a copy into the slot, whose cache entries
        // may come from rows read in another form; the slot leaves the end's position
        KeptEnd& e = end_[static_cast<size_t>(i)];
        if (!p.end) {
            if (p.copy_src >= 0 || p.m < e.T) e = KeptEnd{};
            e.live = false;
        }
        int from = p.snap;   // the entry the read resumes from
        Result<void> r{};
        if (p.end) {
            // the read's end again (answer_end runs the head): the slot is still there, or back from the tail and the 2
            // rows replayed on the GDP states. Its time counts as the read's
            l.read_start = Clock::now(), l.reading = true;
            if (!(e.live && F_->pos(i) == T)) {
                r = F_->end_restore(i, e.k);
                e.live = static_cast<bool>(r);
            }
        } else if (p.copy_src >= 0) {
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
        if (o_.cache && l.job->cache && !ahead) {   // counted as the Qwen engine counts (cache_prompt false: no lookup)
            ++cstats_.lookups;
            if (p.r > 0) ++cstats_.hits, cstats_.tokens_reused += p.r;
        }
        // lever 53: an untaken read ahead in the slot: used when this request goes on past where it started (its tokens
        // that the request did not read), else given up
        const int own = p.copy_src >= 0 ? p.own_r : p.r;
        if (c.valid && c.ahead) {
            if (!ahead && own > c.ahead_from) {
                ++cstats_.ahead_hits, cstats_.ahead_used += own - c.ahead_from;
                // a spare's client went on without the reply as written: what the reply's slot still holds past its
                // prompt is what nobody sends, so that slot is a spare now too (the first to go; its snapshots stay)
                if (c.spare && c.ahead_src >= 0 && c.ahead_src != i && !slots_[static_cast<size_t>(c.ahead_src)].job) {
                    Cached& rc = cached_[static_cast<size_t>(c.ahead_src)];
                    if (rc.valid && !rc.ahead && rc.salt == l.job->salt && rc.prompt == c.ahead_t && rc.ids.size() > static_cast<size_t>(c.ahead_t) &&
                        shared_prefix(rc.ids, l.job->ids) >= static_cast<size_t>(c.ahead_t))
                        rc.spare = true;
                }
                // a part stopped by this request: the rest is read now, its queued remainder is done with
                std::erase_if(ahead_q_, [&](const AheadJob& q) {
                    return q.ready && q.salt == l.job->salt && q.prompt.size() + q.ids.size() <= l.job->ids.size() &&
                           std::equal(q.prompt.begin(), q.prompt.end(), l.job->ids.begin()) &&
                           std::equal(q.ids.begin(), q.ids.end(), l.job->ids.begin() + static_cast<ptrdiff_t>(q.prompt.size()));
                });
            } else if (shared_prefix(c.ids, l.job->ids) < c.ids.size()) {
                ++cstats_.ahead_dropped;   // (not a part this one goes on from)
            }
        }
        // another conversation takes the slot: all of the idle one, or (a takeover for a snapshot inside a shared part)
        // what it held past that part, which its owner's next turn reads again (evictions_branched); a copy counts the
        // slot's own reuse. A spare read ahead is no conversation of anybody's, and a read ahead leaves its own (lever 53)
        if (c.valid && !c.ids.empty() && !c.spare && !ahead && (own == 0 || p.lost > 0)) ++cstats_.evictions, cstats_.evictions_branched += own > 0;
        if (slot_trace_) {
            const std::string from_copy = p.copy_src >= 0 ? std::format(" (a copy of slot {}'s snapshot, shares {} with it)", p.copy_src, p.copy_m) : "";
            const std::string who = ahead ? std::string("read ahead") : std::format("request {}", l.job->id);
            std::printf("nano slot: %s (%zu ids) -> slot %d: reads from %d%s (shares %d), drops %d tokens of an idle conversation%s%s\n",
                        who.c_str(), l.job->ids.size(), i, p.r, from_copy.c_str(), p.m, c.valid ? p.lost : 0,
                        p.end ? " (exact repeat: the head on the kept row)" : p.live ? " (live)" : "",
                        c.valid && c.ahead ? (ahead ? " (an untaken read ahead)" : " (a read ahead)") : ""), std::fflush(stdout);
        }
        c.valid = false;
        c.ahead = c.spare = c.fork = false;
        c.used = round_;
        l.end = p.end;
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

    // Exact repeats: slot i's first token from the head over the row its last read kept (start_slot put the slot back at
    // that read's end): the logits of the read's last row, so the token, the logprobs and the slot's state are those
    // of the tail read again; one progress for the whole prompt, all of it cached.
    void answer_end(int i) {
        Slot& l = slots_[static_cast<size_t>(i)];
        Job& j = *l.job;
        if (!F_->end_head(i)) {
            finish(i, FinishReason::error, "the head failed on the kept row");
            return;
        }
        const int T = static_cast<int>(j.ids.size());
        l.read_ms = l.prompt_ms = ms_between(l.read_start, Clock::now());
        Progress pr;
        pr.total = T, pr.cached = l.reused, pr.processed = T, pr.ms = l.read_ms;
        j.sink->progress(pr);
        const int who = i;
        choose_and_emit(std::span<const int>(&who, 1));
    }

    void run(std::promise<std::string>& ready) {
        auto dev = gpu::start();
        if (!dev) return ready.set_value(dev.error().message);
        (void)gpu::pin_launch_thread();
        if (o_.head_screen > 0 && !o_.head8) std::printf("nano engine: head_screen needs head8: off\n");
        // The memory the fit starts from (ctx_fit.h): what CUDA and the share have free, on unified memory (the DGX
        // Spark) MemAvailable; fit_start counts the weights, caches, snapshots and work memory into it
        FitMemory mem;
        mem.unified = gpu::device().unified_memory;
        mem.share = gpu::device().share_bytes;
        if (auto used = gpu::adapter_dedicated_used()) mem.used = *used;
        size_t cf = 0, ct = 0;
        if (cudaMemGetInfo(&cf, &ct) != cudaSuccess) cf = 0, (void)cudaGetLastError();
        mem.cuda_free = cf;
        auto sf = fit_start(o_, mem);
        if (!sf) return ready.set_value(sf.error().message);
        if (!sf->error.empty()) return ready.set_value(sf->error);
        if (!sf->note.empty()) {
            std::printf("nano engine: %s\n", sf->note.c_str());
            std::fflush(stdout);
        }
        const PlanOptions po = sf->po;
        const ForwardOptions fo = sf->fo;
        o_.prompt_chunk = sf->prompt_chunk;
        o_.max_context = sf->n_ctx;   // kv_pool: what one request can hold (Forward's rows per slot: fo.max_context)
        pooled_ = fo.kv_pool;
        Plan plan = std::move(sf->plan);
        const size_t per_token = Forward::cache_bytes_per_token(fo);
        // the caches grow with context x slots: say what they ask for when the share does not hold them
        const double cache_gib = fo.kv_pool ? static_cast<double>(fo.kv_pool_bytes) / 1073741824.0
                                            : static_cast<double>(per_token) * o_.max_context * o_.slots / 1073741824.0;
        auto arena = gpu::Arena::create(plan.device_bytes() + Forward::device_bytes(fo));
        if (!arena)
            return ready.set_value(std::format("{} (weights {:.2f} GiB; caches {:.2f} GiB = context {} x {} slots x {} bytes per token)",
                                               arena.error().message, plan.device_bytes() / 1073741824.0, cache_gib, o_.max_context,
                                               o_.slots, per_token));
        auto stream = gpu::Stream::create(dev->priority_greatest);
        if (!stream) return ready.set_value(stream.error().message);
        auto w = load(std::move(plan), **arena, stream->get());
        if (!w) return ready.set_value("load: " + w.error().message);
        auto f = Forward::create(**w, **arena, fo, stream->get());
        if (!f) return ready.set_value(f.error().message);
        F_ = f->get();
        kind_.assign(static_cast<size_t>(F_->holders() * F_->snapshots()), kPoint);
        cached_.resize(static_cast<size_t>(F_->holders()));   // lever 31: the slots', then the shelves'
        shelved_ = F_->holders() > o_.slots;
        end_.assign(static_cast<size_t>(o_.slots), KeptEnd{});
        // without them every sampled row is read whole (slow, not wrong): say so and go on. NIBBLER_SAMPLE_HOST=1: the
        // whole rows on purpose (the old path, to compare: with top_p = 1 both choose the same tokens)
        if (std::getenv("NIBBLER_SAMPLE_HOST")) {
            std::printf("nano engine: NIBBLER_SAMPLE_HOST: sampled rows are read whole\n");
        } else if (cand_.alloc(step_rows_) != cudaSuccess) {
            std::printf("nano engine: no pinned memory for the sampler's candidates; sampled rows are read whole\n");
            (void)cudaGetLastError();
        }
        if (o_.mtp_sample && qcand_.alloc(o_.slots) != cudaSuccess) {
            std::printf("nano engine: no pinned memory for the drafts' candidates; mtp_sample is off\n");
            (void)cudaGetLastError();
            o_.mtp_sample = false;
        }
        if (o_.experts_host && !po.experts_host) std::printf("nano engine: experts_host needs moe_sparse and expert_s2: off\n");
        if (const int he = (*w)->stats.host_experts; he > 0)
            std::printf("nano engine: experts_host: %d routed experts' codes (%.2f GiB) in pinned host memory, the least chosen first\n", he,
                        he * static_cast<double>(kExpertCodes) / 1073741824.0);
        if (o_.experts_cache && !po.experts_cache) std::printf("nano engine: experts_cache needs experts_host: off\n");
        if (const int cp = (*w)->stats.cache_places; cp > 0)
            std::printf("nano engine: experts_cache: copies of up to %d of them (%.2f GiB) in the GPU memory, those in use\n", cp,
                        cp * static_cast<double>(kExpertCodes) / 1073741824.0);
        std::string t4 = o_.trunk4 ? ", trunk4 " + trunk4_text(o_.trunk4) : std::string();
        if (o_.trunk4 && o_.trunk4_skip) t4 += " (blocks " + blocks_text(o_.trunk4_skip) + " left out)";
        if (o_.trunk4 && !o_.trunk4_file.empty())
            t4 += std::format(" ({} of {} NVFP4 matrices calibrated, from {})", (*w)->stats.t4_file_mats, (*w)->plan().n_q4, o_.trunk4_file);
        const char* a8 = fo.prompt_a8 == 1 ? ", prompt_a8 (scale per row)"
                         : fo.prompt_a8 == 2 ? (kern::prod8g_tma_enabled() ? ", prompt_a8 (scale per 32 values)"
                                                                           : ", prompt_a8 (scale per 32 values, no tensor-map encoder: k8 tma off)")
                                             : "";
        if (o_.prompt_a8 > 0 && !o_.trunk8) std::printf("nano engine: prompt_a8 needs trunk8 (it runs K8 block linears): off\n");
        if (o_.router8 && !o_.trunk8) std::printf("nano engine: router8 needs trunk8: off\n");
        if (o_.prompt_t4x2 && !o_.trunk4) std::printf("nano engine: prompt_t4x2 needs trunk4 (it runs NVFP4 block linears): off\n");
        if (o_.prompt_dsa8 && !o_.kv8) std::printf("nano engine: prompt_dsa8 needs kv8 (it runs on the FP8 caches): off\n");
        const std::string h8 = !o_.head8 ? std::string() : fo.head_screen ? std::format(", head8 (screened, {} ids per row)", fo.head_screen) : ", head8";
        std::printf("nano engine: %d blocks%s%s%s%s%s%s%s%s%s loaded in %.1f s, GPU arena %.2f GiB, %d slots, context %d (caches %zu bytes per token%s, "
                    "%.2f GiB), prompt chunk %d, mtp %d (hot ids %d, ring %d), copy %d%s, conversation cache %s (%d snapshots per slot, %.1f MB each; stride %d)\n",
                    (*w)->end_block(), (*w)->complete() ? "" : " (truncated model)", o_.trunk8 ? po.router8 ? ", trunk8, router8" : ", trunk8" : "", a8, o_.prompt_moe4 ? ", prompt_moe4" : "", h8.c_str(), t4.c_str(),
                    fo.prompt_t4x2 ? fo.prompt_gdpc ? ", prompt_t4x2, prompt_gdpc" : ", prompt_t4x2" : fo.prompt_gdpc ? ", prompt_gdpc" : "", fo.prompt_dsa8 ? ", prompt_dsa8" : "", po.expert_s2 ? ", expert_s2" : "",
                    (*w)->stats.total_s, (*arena)->device_used() / 1073741824.0, o_.slots, o_.max_context, per_token, fo.kv8 ? (fo.moe_sparse ? ", kv8, moe_sparse" : ", kv8") : (fo.moe_sparse ? ", moe_sparse" : ""), cache_gib, o_.prompt_chunk, o_.mtp, F_->mtp_hot(), F_->hot_ring(), o_.copy,
                    wide_ == 128 ? " (wide 128)" : wide_ == 64 ? " (wide 64)" : "", o_.cache ? "on" : "off", fo.snapshots, Forward::snapshot_bytes(fo) / 1e6, o_.snap_stride);
        if (pooled_)
            std::printf("nano engine: KV pool %.2f GiB for all %d slots (%llu tokens of %zu bytes; one request up to %d, of %d asked for), "
                        "chunks of %zu MiB\n",
                        cache_gib, o_.slots, static_cast<unsigned long long>(fo.kv_pool_bytes / per_token), per_token, o_.max_context,
                        fo.max_context, KvPool::kChunk >> 20);
        if (shelved_)
            std::printf("nano engine: up to %d conversations in the pool, any slot goes on with any of them, forks share their beginning\n",
                        F_->holders());
        if (corpus_)
            std::printf("nano engine: copy corpus %d MiB (%.1f MiB of host memory, up to %zu tokens of earlier requests' replies and prompt tails as "
                        "copy drafts for the others; requests with a cache_salt neither add nor read)\n",
                        o_.copy_corpus_mib, corpus_->bytes() / 1048576.0, corpus_->capacity());
        disk_open(fo, (*w)->end_block());
        std::fflush(stdout);
        publish();   // before ready: the server reads n_ctx from the first status
        if (graph_mem_) graph_mem(0, 0);
        ready.set_value(std::string());
        const int S = static_cast<int>(slots_.size());
        int rr = 0;   // round robin over the slots that read
        cost_.slope_cap = skip_capture_;   // lever 86 (RoundCost::at)
        // NIBBLER_NANO_STEPLOG=<file>: one line per round with its parts' times (diagnostics; off by default)
        FILE* steplog = nullptr;
        if (const char* path = std::getenv("NIBBLER_NANO_STEPLOG"); path && *path) {
            steplog = std::fopen(path, "w");
            if (steplog)
                std::fprintf(steplog, "t_ms\tround\twall_ms\tjoined\tchunk_slot\tchunk_n\tchunk_ms\tslots\tW\tdraft_ms\tstep_ms\temit_ms\t"
                                      "captures\tcapture_ms\tfinished\tpublish_ms\ttokens\tpack\n");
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
                const auto come = [&] { return quit_ || !incoming_.empty(); };
                // lever 53: a request (or the end) stops a read ahead after the piece that ran
                if (ahead_slot_ >= 0 && come()) stop_ahead();
                const auto busy = [&] { return std::any_of(slots_.begin(), slots_.end(), [](const Slot& l) { return l.job != nullptr; }); };
                if (!busy() && incoming_.empty()) {
                    if (quit_) break;
                    lock.unlock();
                    publish();
                    lock.lock();
                    // lever 53: a queued read ahead starts once the engine has idled read_ahead_ms since the last request
                    // ended (a client that sends its next request at once never meets one)
                    if (!ahead_q_.empty() && !come() &&
                        !cv_.wait_until(lock, idle_from_ + std::chrono::milliseconds(o_.read_ahead_ms), come)) {
                        lock.unlock();
                        start_ahead();
                        lock.lock();
                        if (ahead_slot_ >= 0 && come()) stop_ahead();
                    }
                    if (!busy()) cv_.wait(lock, come);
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
            int lg_chunk_slot = -1, lg_chunk_n = 0, lg_slots = 0, lg_W = 0, lg_finished = 0, lg_pack = 0;
            double lg_chunk_ms = 0, lg_draft_ms = 0, lg_step_ms = 0, lg_emit_ms = 0;
            int busy0 = 0;
            for (const Slot& l : slots_) busy0 += l.job ? 1 : 0;
            busy0 += static_cast<int>(got.size());
            for (size_t g = 0; g < got.size(); ++g) {   // in arrival order, each to the free slot it shares the most with
                const std::shared_ptr<Job>& j = got[g];
                Pick p;
                int i = -1;
                const bool seated = !shelved_ || seat(*j, i, p);   // lever 31: its conversation into the slot, and its memory
                if (!shelved_) i = choose_slot(*j, p);
                slots_[static_cast<size_t>(i)].job = j;
                // kv_pool: the prompt's memory first; without it the job and those behind it wait at the queue's front
                // (a job alone in an empty pool always fits: submit refused prompts longer than n_ctx)
                if (!seated || (pooled_ && !shelved_ && !kv_admit(i, *j, p))) {
                    slots_[static_cast<size_t>(i)].job = nullptr;
                    const bool alone = std::none_of(slots_.begin(), slots_.end(), [](const Slot& l) { return l.job != nullptr; });
                    if (alone) {   // nothing will free memory: say so rather than wait for ever
                        slots_[static_cast<size_t>(i)].job = j;
                        slots_[static_cast<size_t>(i)].started = true;
                        finish(i, FinishReason::error, "the KV pool cannot hold this prompt");
                        continue;
                    }
                    std::lock_guard lock(mu_);
                    for (size_t k = got.size(); k-- > g;) incoming_.push_front(got[k]);
                    break;
                }
                if (p.disk >= 0) disk_take(i, *j, p);
                slots_[static_cast<size_t>(i)].wait_from = read_total_;
                if (!follow(i, p)) start_slot(i, p);   // lever 54: or it waits for a read it shares a long prefix with
            }
            // 2. Cancel flags, latched at the start of the round: nothing more is delivered for them.
            for (int i = 0; i < S; ++i) {
                const Slot& l = slots_[static_cast<size_t>(i)];
                if (l.job && (l.job->cancel.load() || stopping_.load())) finish(i, FinishReason::cancelled);
            }
            // 2b. Lever 54: a follower starts once its leader's read stands at its point (the leader's snapshot there
            // taken now when no chunk has taken it yet), has passed it, or is gone; from what the cache holds then.
            for (int i = 0; i < S; ++i) {
                Slot& l = slots_[static_cast<size_t>(i)];
                if (!l.job || l.started) continue;
                Slot& o = slots_[static_cast<size_t>(l.lead)];
                const bool same = o.job && o.job->id == l.lead_id && o.state == SlotState::prefill;
                if (same && o.prefill_done < l.lead_at) continue;
                if (same && o.prefill_done == l.lead_at &&
                    !keep_snapshot(l.lead, l.lead_at == static_cast<int>(o.job->ids.size()) - kTailRest ? kTail : kPoint))
                    finish(l.lead, FinishReason::error, "the engine could not keep a snapshot");
                l.started = true;
                start_slot(i, repick(i, *l.job));
            }
            // 3a. Exact repeats: the first token from the slot's kept end, the head's pass alone (before any chunk, so a
            // long read in another slot does not hold it up a round).
            for (int i = 0; i < S; ++i) {
                const Slot& l = slots_[static_cast<size_t>(i)];
                if (l.job && l.state == SlotState::prefill && l.end) answer_end(i);
            }
            // 3. One prompt chunk: one reading slot's piece (its last piece gives the slot's first token), and with it
            // (lever 78, pack_reads) the whole rests of other short reads, packed into the same chunk. Which slot
            // first: lever 54's rank (next_read), or round robin (NIBBLER_NANO_READ_ORDER=rr).
            const int first = read_rr_ ? -1 : next_read();
            for (int k = 0; k < S; ++k) {
                const int i = first >= 0 ? first : (rr + k) % S;
                Slot& l = slots_[static_cast<size_t>(i)];
                if (!l.job || l.state != SlotState::prefill || !l.started) continue;
                rr = (i + 1) % S;
                const Clock::time_point c0 = Clock::now();
                const bool writers = std::any_of(slots_.begin(), slots_.end(), [](const Slot& s) { return s.job && s.state == SlotState::decoding; });
                // kv_pool: the prompt's rows got their memory at admission (a read ahead at its start) and kv_trim keeps
                // them; a guard all the same, before the piece's snapshots are planned
                if (pooled_) {
                    const int b = l.prefill_done, n = piece_rows(i, writers);
                    if (F_->kv_room(i) < b + n && !kv_make_room(i, static_cast<int>(l.job->ids.size()) + 1, b + n, -1)) {
                        finish(i, FinishReason::error, "no cache memory for the prompt");
                        break;
                    }
                }
                pack_.clear();
                pack_.emplace_back();
                if (!plan_read(i, writers, pack_[0])) {
                    finish(i, FinishReason::error, "the engine could not keep a snapshot");
                    break;
                }
                if (pack_rows_ > 0 && l.job->rows.empty() && !l.job->ahead) pack_reads(writers);
                bool ran = true;
                int rows = 0;
                if (pack_.size() == 1) {
                    const ReadPlan& rp = pack_[0];
                    Job& j = *l.job;
                    F_->media_rows = j.rows.empty() ? nullptr : j.rows.data() + l.prefill_done;
                    // run_snap, also without points: every row in the prompt form (run() reads one row as a decode
                    // step); the read's last piece keeps its end for exact repeats
                    ran = static_cast<bool>(F_->run_snap(i, std::span<const int32_t>(j.ids.data() + l.prefill_done, static_cast<size_t>(rp.n)),
                                                         rp.logit_rows, std::span<const Forward::SnapAt>(rp.in.data(), static_cast<size_t>(rp.nin)),
                                                         rp.keep_end));
                    F_->media_rows = nullptr;
                    if (j.ahead && ran) {   // lever 53: the piece's own time, the longest a request that comes now waits
                        ran = cudaStreamSynchronize(F_->stream()) == cudaSuccess;
                        const double ms = ms_between(c0, Clock::now());
                        ++ahead_pieces_;
                        ahead_piece_max_ = std::max(ahead_piece_max_, ms);
                        cstats_.ahead_part_max_ms = std::max(cstats_.ahead_part_max_ms, ms);
                    }
                } else {
                    pieces_.clear();
                    for (const ReadPlan& rp : pack_) {
                        const Slot& q = slots_[static_cast<size_t>(rp.i)];
                        pieces_.push_back({rp.i, std::span<const int32_t>(q.job->ids.data() + q.prefill_done, static_cast<size_t>(rp.n)),
                                           rp.logit_rows, std::span<const Forward::SnapAt>(rp.in.data(), static_cast<size_t>(rp.nin)), rp.keep_end});
                    }
                    ran = static_cast<bool>(F_->run_packed(pieces_));
                    ++pstats_.chunks, pstats_.pieces += static_cast<int64_t>(pack_.size());
                    if (slot_trace_) {
                        std::string t;
                        for (const ReadPlan& rp : pack_) t += std::format(" {}:{}", rp.i, rp.n);
                        std::printf("nano read: one chunk for %zu reads (slot:rows%s), %.1f ms; packed chunks %lld, pieces %lld\n", pack_.size(),
                                    t.c_str(), ms_between(c0, Clock::now()), static_cast<long long>(pstats_.chunks),
                                    static_cast<long long>(pstats_.pieces));
                    }
                }
                std::vector<int> ended;
                for (const ReadPlan& rp : pack_) {
                    rows += rp.n;
                    if (!ran) finish(rp.i, FinishReason::error, "the forward pass failed while reading the prompt");
                    else if (read_done(rp)) ended.push_back(rp.i);
                }
                if (ran && pack_.size() > 1 && o_.test_pack) o_.test_pack(static_cast<int>(pack_.size()), rows);
                // the prompts' last rows (position pos - 1 of each slot), the logits rows in the pieces' order
                if (!ended.empty()) choose_and_emit(ended);
                lg_chunk_slot = i, lg_chunk_n = rows, lg_chunk_ms = ms_between(c0, Clock::now());
                lg_pack = pack_.size() > 1 ? static_cast<int>(pack_.size()) : 0;
                break;
            }
            // 4a. kv_pool: every writer's memory for its next round (its widest window, kKvAhead more); a writer the full
            // pool leaves no row for ends here, as at the end of the context
            for (int i = 0; pooled_ && i < S; ++i) {
                const Slot& l = slots_[static_cast<size_t>(i)];
                if (!l.job || l.state != SlotState::decoding) continue;
                const int pos = F_->pos(i), wide = pos + F_->max_window() + 1;
                if (F_->kv_room(i) >= std::min(F_->max_context(), wide)) continue;
                if (!kv_make_room(i, wide + kKvAhead, pos + 1, -1)) finish(i, FinishReason::length);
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
                for (int i : who) W = std::min(W, lim(i) - F_->pos(i));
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
                            avail_[k] = copy_propose(l, N > 0 ? first_choice(k, N) : -1, lim(i) - F_->pos(i) - 1, n_mtp, copy_buf_.data() + k * cw);
                    }
                    if (o_.copy > 0) choose_widths(who, Wc);
                };
                if (aut) depth_start(who, N);
                const Clock::time_point d0 = Clock::now();
                const long long cap0 = F_->graph_stats().captures;   // lever 86: captures before the draft and the step
                const std::optional<DraftPick> pick = o_.mtp_sample && N > 0 ? std::optional<DraftPick>(draw_start(who, N)) : std::nullopt;
                const DraftPick* pk = pick ? &*pick : nullptr;
                bool ok = o_.mtp == 0 ||
                          static_cast<bool>(aut ? F_->draft(who, ids, N, drafts_, dprob_,
                                                            [&](int s, int k, float p) { return depth_more(who, s, k, p, plan_copies); }, dmade_, pk)
                                                : F_->draft(who, ids, N, drafts_, {}, {}, {}, pk));
                const Clock::time_point d1 = Clock::now();
                const long long cap1 = F_->graph_stats().captures;
                lg_draft_ms = ms_between(d0, d1);
                if (ok && o_.test_drafts && N > 0)
                    for (size_t k = 0; k < ns; ++k) {
                        const Slot& l = slots_[static_cast<size_t>(who[k])];
                        o_.test_drafts(l.job->id, l.generated, std::span<int32_t>(drafts_.data() + k * N, static_cast<size_t>(N)));
                        drawn_drop(k);
                    }
                // ThinkControl: a slot with ids of the engine's own to come feeds them as its drafts (they are kept as
                // its tokens, so they pass the check) and runs no copy window this round
                for (size_t k = 0; ok && k < ns; ++k) {
                    const Slot& l = slots_[static_cast<size_t>(who[k])];
                    for (size_t q = 0; q < static_cast<size_t>(N) && q < l.forced_left(); ++q) drafts_[k * N + q] = l.fq[l.fq_at + q];
                    if (l.forced_left() > 0) drawn_drop(k);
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
                    // lever 86: a round whose draft or step captured a graph is no measure of its rows (measured())
                    const bool clean = measured(cap0);
                    if (clean) cost_.add(static_cast<int>(rows_.size()), ms_between(d0, Clock::now()));
                    if (aut) {   // the verify step's rows and the rate, from rounds without a copy window
                        bool copied = false;
                        int64_t gained = 0;
                        for (size_t k = 0; k < ns; ++k) {
                            copied = copied || copy_d_[k] > 0;
                            const Slot& l = slots_[static_cast<size_t>(who[k])];
                            gained += l.job ? l.generated - before[k] : 1;
                        }
                        if (!copied && measured(cap1)) row_price_[ns].add(static_cast<int>(rows_.size()), lg_step_ms);
                        if (!copied && clean) rate_tok_ = 0.98 * rate_tok_ + static_cast<double>(gained), rate_ms_ = 0.98 * rate_ms_ + ms_between(t0, Clock::now());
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
            // lever 78: what the writers' part of a round costs (a read left out of a pack waits for one more)
            if (lg_slots > 0 && lg_step_ms > 0) writer_ms_ = 0.8 * writer_ms_ + 0.2 * (lg_draft_ms + lg_step_ms + lg_emit_ms);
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
                std::fprintf(steplog, "%.1f\t%llu\t%.2f\t%d\t%d\t%d\t%.2f\t%d\t%d\t%.2f\t%.2f\t%.2f\t%lld\t%.1f\t%d\t%.2f\t%llu\t%d\n",
                             ms_between(log0, r0), static_cast<unsigned long long>(round_), ms_between(r0, r1), static_cast<int>(got.size()),
                             lg_chunk_slot, lg_chunk_n, lg_chunk_ms, lg_slots, lg_W, lg_draft_ms, lg_step_ms, lg_emit_ms,
                             g1.captures - g0.captures, g1.capture_ms - g0.capture_ms, lg_finished, ms_between(p0, r1),
                             static_cast<unsigned long long>(emitted_ - e0), lg_pack);
                std::fflush(steplog);
            }
        }
        if (steplog) std::fclose(steplog);
        if (rounds_log_) std::fclose(rounds_log_), rounds_log_ = nullptr;
        if (auto cc = F_->expert_cache_counts(); cc && cc->used[0] + cc->used[1] > 0) {   // experts_cache: how often it had them
            const auto pct = [](unsigned long long b, unsigned long long u) { return u ? 100.0 * static_cast<double>(b) / static_cast<double>(u) : 0.0; };
            std::printf("nano engine: experts_cache: %.1f %% of the host experts written rows used were brought (%llu), %.1f %% of those "
                        "prompt chunks used (%llu)\n",
                        pct(cc->brought[0] + cc->in_place[0], cc->used[0]), cc->brought[0], pct(cc->brought[1] + cc->in_place[1], cc->used[1]), cc->brought[1]);
        }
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
        disk_save();   // lever 65: after the last callback, so nobody waits for it but the stop
        disk_close();
        cand_.release();
        qcand_.release();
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
    std::vector<Cached> cached_;  // [holders]: the slots' (lever 31: and the shelves')
    std::vector<uint8_t> kind_;   // [holders][snapshots]: what the entry holds (kPoint, kTail, kSys), while it holds one
    std::vector<KeptEnd> end_;    // [slots]: exact repeats, the end each slot's last read kept while it is valid
    std::unique_ptr<DiskStore> disk_;   // lever 65, with kv_disk_dir: the stored conversations
    uint8_t* stage_ = nullptr;          // its pinned staging buffer (disk_stage)
    size_t state_b_ = 0;                // a state's bytes (in the files padded to whole 4 KiB)
    CacheStatus cstats_;     // the cache's running counts (lookups, hits, evictions, snapshots taken)
    bool pooled_ = false;    // kv_pool: the caches are one pool (Forward::kv_grow / kv_shrink, the methods kv_*)
    bool shelved_ = false;   // lever 31: conversations on shelves too (cached_ and kind_ hold the slots', then theirs)
    int pin_ = -1;           // the holder a fork is being made of: nothing of its conversation goes meanwhile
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
    const bool repeat_ = repeat_of(o_);   // exact repeats
    // lever 53, read ahead: on (read_ahead_of), the replies queued, the one running (slot, its job, when it started, its
    // pieces and the longest), when the last request ended
    const bool ahead_on_ = read_ahead_of(o_);
    std::deque<AheadJob> ahead_q_;
    AheadJob ahead_cur_;
    int ahead_slot_ = -1;
    Clock::time_point ahead_t0_, idle_from_;
    int ahead_pieces_ = 0;
    double ahead_piece_max_ = 0;
    NullSink null_sink_;
    Sampler sampler_;
    std::vector<float> row_ = std::vector<float>(kVocab);
    CandBuffers cand_;
    std::vector<unsigned char> cand_slot_;
    // lever 18 (mtp_sample): the draft head's candidates (a row per slot), the round's drawn drafts [slots][dq_n_], their
    // temperatures and candidate bounds
    CandBuffers qcand_;
    std::vector<DraftQ> dq_;
    size_t dq_n_ = 0;
    std::vector<float> dT_, drel_;
    std::vector<int32_t> greedy_, ids_, drafts_;
    std::vector<TokenInfo> infos_;
    CallTrack place_;                                 // choose_and_emit: a slot's place stepped over its round's tokens
    std::vector<int> row0_, dr0_, wins_, copy_d_;    // a round's windows: first rows, first drafts, widths, copy drafts
    std::vector<int32_t> rows_, fed_, copy_buf_;      // its rows' ids, the drafts fed, the slots' copy proposals (copy each)
    std::vector<int> avail_;                          // drafts in each slot's copy proposal (0: none)
    RoundCost cost_;                                  // round time by total rows (choose_widths)
    // lever 56 (mtp_auto): acceptance tables, a verify row's price by the slots writing (this round's: drow_ms_), a
    // deeper draft pass by its rows (0.8 ms for one row until measured), the rate of rounds without copy windows
    // (tokens, ms, decayed); a round's draft probabilities [slots][mtp], drafts made, chance kept so far, ThinkControl
    // slots, the pass being chosen and its rows so far, when the last choice ended; probabilities of the drafts fed (as
    // fed_)
    DepthTables dt_;
    std::array<RowPrice, 33> row_price_;   // [slots writing], 32 at most
    double drow_ms_ = 0;
    RowPrice pass_price_{0.05, 0.8};
    double rate_tok_ = 1.7, rate_ms_ = 18.0;
    std::vector<float> dprob_, fedp_;
    std::vector<int> dmade_;
    std::vector<double> dchain_;
    std::vector<uint8_t> dforced_;
    std::vector<int> dtest_;   // EngineOptions::test_depth's depth per slot of the round (-1: the policy's)
    int dpass_k_ = -1, dpass_n_ = 0;
    Clock::time_point dcb_;
    long long dcap_ = 0;   // lever 86: graph captures when dcb_ was taken
    // lever 86: cost tables without the rounds and passes that captured a graph (measured(); NIBBLER_NANO_CAPTURE_SKIP=0 off)
    const bool skip_capture_ = !(std::getenv("NIBBLER_NANO_CAPTURE_SKIP") && std::getenv("NIBBLER_NANO_CAPTURE_SKIP")[0] == '0');
    struct DCand {
        double c;
        int s, j;
    };
    std::vector<DCand> dcand_;
    // copy acceptance per draft by match length, all slots together: drafts kept and windows refused (start 4 : 1). By
    // source (levers 83-85; [0] the slot's text, [k + 1] view k), as runs_: a view of a file rewritten whole holds far
    // longer than a text copy or a patch's lines. With one table a text copy that breaks at every line (an edit's
    // functions written dedented) was priced by the views' runs (a replay: 1,402 drafts offered, 243 kept), with one
    // for all views a patch by the rewrites' runs before it (660 offered, 88 kept). [kCorpusSource]: the copy corpus
    // (lever 75), whose copies of another request's text hold as long as that request's reply goes on as this one
    static constexpr size_t kCopySources = kCopySourceCount;
    std::array<std::array<double, kCopyBuckets>, kCopySources> copy_kept_w_ = [] {
        std::array<std::array<double, kCopyBuckets>, kCopySources> a;
        for (auto& t : a) t.fill(4);
        return a;
    }();
    std::array<std::array<double, kCopyBuckets>, kCopySources> copy_refused_w_ = [] {
        std::array<std::array<double, kCopyBuckets>, kCopySources> a;
        for (auto& t : a) t.fill(1);
        return a;
    }();
    const bool rule_double_ = std::getenv("NIBBLER_NANO_COPY_RULE") && std::string_view(std::getenv("NIBBLER_NANO_COPY_RULE")) == "double";
    const bool pow2d_ = std::getenv("NIBBLER_NANO_COPY_POW2D") && std::getenv("NIBBLER_NANO_COPY_POW2D")[0] == '1';
    // lever 15: wide copy windows' rows (0 off), the most drafts a proposal holds, a step's rows at most (wide_of and
    // the others above, which fit_start sizes the step with), the copy runs seen end
    const int wide_ = wide_of(o_);
    const int copy_max_ = copy_max_of(o_);
    const int step_rows_ = step_rows_of(o_);
    std::array<CopyRuns, kCopySources> runs_;   // by source as copy_kept_w_
    bool trace_ = std::getenv("NIBBLER_NANO_COPY_TRACE") != nullptr;   // a line per request on its copy rounds
    const bool hot_trace_ = std::getenv("NIBBLER_NANO_HOT_TRACE") != nullptr;   // a line per request on the hot ring (46d)
    const unsigned views_ = copy_views_from_env();   // levers 83-85: the copy views made (kView*; with o_.tokenizer)
    // their pieces as made before (any submit thread): a conversation's next turn makes only its new pieces' views
    ViewCache view_cache_{std::max<size_t>(size_t{1} << 20, 8 * static_cast<size_t>(o_.max_context))};
    // lever 75: the copy corpus (EngineOptions::copy_corpus_mib; null: off), written in finish() and read in
    // copy_propose, both on the launch thread
    std::unique_ptr<CopyCorpus> corpus_ = o_.copy_corpus_mib > 0 ? std::make_unique<CopyCorpus>(int64_t{o_.copy_corpus_mib} << 20) : nullptr;
    FILE* rounds_log_ = nullptr;   // NIBBLER_NANO_ROUNDS: a line per writing slot and round
    // choose_slot: a takeover's loss counts this many times against its reuse (EngineOptions::slot_keep, < 0:
    // NIBBLER_NANO_SLOT_PICK, else kSlotKeep; 0: the earlier rule). NIBBLER_NANO_SLOT_TRACE: a line per request
    const int slot_keep_ = slot_keep_of(o_);
    const bool slot_trace_ = std::getenv("NIBBLER_NANO_SLOT_TRACE") != nullptr;
    // lever 54: the read order (EngineOptions::read_order; round robin with NIBBLER_NANO_READ_ORDER=rr), prompt rows
    // read in all (the ranks' clock)
    const bool read_rr_ = o_.read_order >= 0 ? o_.read_order == 0
                                             : std::getenv("NIBBLER_NANO_READ_ORDER") && std::string_view(std::getenv("NIBBLER_NANO_READ_ORDER")) == "rr";
    int64_t read_total_ = 0;
    // lever 78: a packed chunk's rows at most (EngineOptions::pack; 0: no packing), the round's pieces and the
    // Forward's view of them, the writers' part of a round (pack_reads' price of a read left out), packed chunks and
    // their pieces so far
    const int pack_rows_ = [this] {
        int v = o_.pack;
        if (v < 0) {
            const char* e = std::getenv("NIBBLER_NANO_PACK");
            v = e && *e ? std::max(0, std::atoi(e)) : 1;
        }
        return v == 1 ? std::numeric_limits<int>::max() : v;   // 1: on, up to the chunk
    }();
    std::vector<ReadPlan> pack_;
    std::vector<Forward::Piece> pieces_;
    double writer_ms_ = 25.0;
    struct PackStats {
        int64_t chunks = 0, pieces = 0;
    } pstats_;
};

}  // namespace

Result<std::unique_ptr<Engine>> open_engine(const EngineOptions& options) {
    std::string note;
    const EngineOptions o = normalized(options, &note);
    if (!note.empty()) std::printf("nano engine: %s\n", note.c_str());
    auto e = std::make_unique<NanoEngine>(o);
    FP4_TRY(e->start());
    return std::unique_ptr<Engine>(std::move(e));
}

Result<std::unique_ptr<Engine>> open_engine(const Settings& s) {
    EngineOptions o;
    if (!s.model_dir.empty()) o.model_dir = s.model_dir;
    if (s.max_context > 0) o.max_context = s.max_context;
    if (s.prompt_chunk > 0) o.prompt_chunk = s.prompt_chunk;
    if (s.slots > 0) o.slots = s.slots;
    if (s.snap_stride > 0) o.snap_stride = s.snap_stride;
    return open_engine(o);
}

Result<StartPlan> plan_start(const EngineOptions& options, const FitMemory& m) {
    const EngineOptions o = normalized(options, nullptr);
    auto sf = fit_start(o, m);
    if (!sf) return std::unexpected(sf.error());
    const ForwardOptions& fo = sf->fo;
    StartPlan p;
    p.asked = o.max_context;
    p.context = sf->n_ctx;
    p.slots = o.slots;
    p.snapshots = fo.snapshots;
    p.prompt_chunk = sf->prompt_chunk;
    p.free = sf->free;
    p.kept = sf->kept;
    p.weights = sf->plan.device_bytes();
    p.stage = sf->plan.stage_bytes();
    p.engine = Forward::device_bytes(fo);
    p.per_token = Forward::cache_bytes_per_token(fo);
    p.kv = p.per_token * static_cast<uint64_t>(fo.max_context) * static_cast<uint64_t>(o.slots);
    p.kv_tokens = static_cast<uint64_t>(fo.max_context) * static_cast<uint64_t>(o.slots);
    if (fo.kv_pool) {   // the pool is not in device_bytes: the engine's buffers with it, as the fixed caches were
        p.kv_pool = true;
        p.kv = sf->pool;
        p.kv_tokens = sf->pool / p.per_token;
        p.engine += sf->pool;
    }
    p.slot_state = static_cast<uint64_t>(Forward::snapshot_bytes(fo)) * static_cast<uint64_t>(fo.snapshots) * static_cast<uint64_t>(o.slots);
    ForwardOptions step = fo;   // a decode step's work memory: the chunk's beyond it is the prompt's
    step.max_chunk = 1;
    const uint64_t engine_step = Forward::device_bytes(step) + (fo.kv_pool ? sf->pool : 0);
    p.prompt = p.engine > engine_step ? p.engine - engine_step : 0;
    p.pinned = sf->plan.pinned_bytes();
    p.pinned_tables = sf->plan.mapped_bytes();
    if (sf->plan.r_hcodes != Plan::kNone) p.pinned_experts = sf->plan.regions[sf->plan.r_hcodes].bytes;
    if (sf->plan.r_cache != Plan::kNone) p.expert_cache = sf->plan.regions[sf->plan.r_cache].bytes;
    const auto need = [&](int ctx) {
        ForwardOptions t = fo;
        t.max_context = ctx;
        const uint64_t pool = t.kv_pool ? KvPool::chunks_for(Forward::kv_layout(t), o.ctx_strict ? ctx : std::min(ctx, kFitMin)) * KvPool::kChunk : 0;
        return sf->fixed + Forward::device_bytes(t) + pool + sf->kept;
    };
    p.least_need = need(o.ctx_strict ? o.max_context : std::min(o.max_context, kFitMin));
    p.asked_need = need(o.max_context);
    p.error = sf->error;
    p.note = sf->note;
    p.ok = p.error.empty();
    // Nothing fits and the start goes on with the context asked for (Windows, WSL; ctx_fit.h): Arena::create then
    // tests the device block alone against what is free
    if (p.ok && sf->fit.largest == 0 && p.weights + p.engine > sf->free) {
        constexpr double kGiB = 1073741824.0;
        p.ok = false;
        p.error = std::format("not enough GPU memory: the model needs {:.1f} GiB of GPU memory with a context of {}, but only "
                              "{:.1f} GiB are free",
                              (p.weights + p.engine) / kGiB, p.context, sf->free / kGiB);
    }
    return p;
}

}  // namespace fp4::nano
