// batch.cpp - several requests on the Core's slots: queue, cache match, interleaved prompt reads, joint decode
// rounds (see batch.h).
#include "src/engine/batch.h"

#include "src/engine/route_rows.h"
#include "src/server/routes.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <format>

namespace fp4::engine {
namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

constexpr int32_t kImStart = 248045;   // <|im_start|>
constexpr int kMinDraftRows = 3;       // rows left for drafts below which a round runs no drafter block (batch-tp)
// snap_stride: the fork point (4) is taken only this far past the restart point (a cut costs a ring commit and a
// snapshot entry; a shorter rest is cheap to read again)
constexpr int kForkMin = 1024;

}  // namespace

bool media_check(std::span<const int32_t> prompt, std::span<const MediaInput> media, std::string* why) {
    if (media.empty()) return true;
    auto fail = [&](std::string s) {
        if (why) *why = std::move(s);
        return false;
    };
    const int P = static_cast<int>(prompt.size());
    std::vector<MediaSpan> spans;
    spans.reserve(media.size());
    for (const MediaInput& m : media) spans.push_back(m.span);
    std::string err;
    if (!spans_valid(spans, P, &err)) return fail("media: " + err);
    size_t k = 0;   // the first span that ends after cell c
    for (int c = 0; c < P; ++c) {
        while (k < spans.size() && span_end(spans[k]) <= c) ++k;
        const bool in = k < spans.size() && spans[k].cell <= c;
        const int32_t t = prompt[static_cast<size_t>(c)];
        const bool pad = t == kImagePad || t == kVideoPad;
        if (!in) {
            if (pad) return fail(std::format("media: prompt cell {} holds a pad id outside every image", c));
            continue;
        }
        if (spans[k].gh == 0) continue;   // the test form: any ids
        if (!pad) return fail(std::format("media: cell {} of the image at {} holds id {}, not a pad", c, spans[k].cell, t));
        if (t != prompt[static_cast<size_t>(spans[k].cell)])
            return fail(std::format("media: the image at {} mixes image and video pads", spans[k].cell));
    }
    for (size_t i = 0; i < media.size(); ++i)
        if (!media[i].rows) return fail(std::format("media: the image at {} has no rows", spans[i].cell));
    // the last prompt token is read by the first decode window: its group start must lie after every image
    if (((P - 1) & ~3) < span_end(spans.back()))
        return fail(std::format("media: the prompt ends at {}, within 4 cells of an image ending at {}", P,
                                span_end(spans.back())));
    return true;
}

struct Batch::Running {
    uint64_t id = 0;
    BatchRequest req;
    State state = State::waiting;
    std::unique_ptr<Generator> gen;
    int conv = -2;                  // conversation in the cache (-2: none)
    int cached = 0;                 // prompt tokens taken from the cache
    CacheDivergence divergence;     // lever 47: where the prompt left the conversation it continues (ConvCache::find)
    std::vector<int> points;        // snapshot positions inside the read, ascending
    int staged = -1;                // the point the running chunk read takes inside its chunks (-1: none), read_piece
    bool windows = false;           // the whole read goes through 32-row windows (else the chunk path), see start_read
    bool w4 = false;                // prompt_k8: the read is shorter than prompt_k8_min: NVFP4 chunks, see start_read
    bool preparing = false;         // host tier: the cache's copies for this request are in flight (prepare_read)
    // images (docs/design/vision.md 2-4): the prompt with media keys in its image cells (what the cache matches; the
    // Core reads the pad ids), and req.media's spans and rows (the MediaPlan of every chunk of the read). Empty: text.
    std::vector<int32_t> match;
    std::vector<MediaSpan> spans;
    std::vector<const uint16_t*> rows;
    Clock::time_point added, read_start, decode_start;
    double queued_ms = 0, prompt_ms = -1, ttft_ms = -1;
    // From read_start to the last step that moved the position: /slots' read_ms, so that a reading speed taken from
    // its changes and prefill_done's always pairs tokens with the time they took (a chunk part moves neither).
    double read_ms = 0;
};

Batch::Batch(Core& core, ConvCache* cache, const BatchConfig& cfg) : core_(core), cache_(cache), cfg_(cfg) {
    int n = cfg_.slots > 0 ? std::min(cfg_.slots, core_.slots()) : core_.slots();
    n = std::clamp(n, 1, kMaxWindowSlots);
    slots_.resize(static_cast<size_t>(n));
    if (cache_ && !cache_->enabled()) cache_ = nullptr;
}

Batch::~Batch() = default;

uint64_t Batch::add(BatchRequest r) {
    auto run = std::make_unique<Running>();
    run->id = next_id_++;
    run->req = std::move(r);
    run->added = Clock::now();
    const uint64_t id = run->id;
    queue_.push_back(std::move(run));
    return id;
}

bool Batch::busy() const { return !queue_.empty() || running() > 0; }

int Batch::running() const {
    int n = 0;
    for (const auto& r : slots_) n += r != nullptr;
    return n;
}

Batch::SlotView Batch::view(int s) const {
    SlotView v;
    if (s < 0 || s >= slots() || !slots_[static_cast<size_t>(s)]) return v;
    const Running& r = *slots_[static_cast<size_t>(s)];
    v.id = r.id;
    v.state = r.state;
    v.prompt = static_cast<int>(r.req.prompt.size());
    v.cached = r.cached;
    v.max_tokens = r.req.cfg.max_tokens;
    v.pos = r.state == State::waiting ? 0 : core_.position(s);
    v.read = r.state == State::decoding ? v.prompt : std::min(v.pos, v.prompt);
    v.ttft_ms = r.ttft_ms;
    v.prompt_ms = r.prompt_ms;
    v.read_ms = r.state == State::waiting ? 0.0 : r.state == State::decoding ? r.prompt_ms : r.read_ms;
    if (r.gen) {
        v.generated = r.gen->generated();
        v.drafts_offered = r.gen->drafts_offered(), v.drafts_accepted = r.gen->drafts_accepted();
        if (r.gen->rounds()) v.tokens_per_round = static_cast<float>(v.generated) / static_cast<float>(r.gen->rounds());
        if (r.state == State::decoding) {
            const double ms = ms_since(r.decode_start);
            v.tok_s = ms > 0 ? v.generated * 1000.0 / ms : 0;
        }
    }
    return v;
}

void Batch::admit() {
    for (size_t s = 0; s < slots_.size() && !queue_.empty(); ++s) {
        if (slots_[s]) continue;
        slots_[s] = std::move(queue_.front());
        queue_.pop_front();
        Running& r = *slots_[s];
        r.state = State::waiting;
        r.queued_ms = ms_since(r.added);
        read_order_.push_back(static_cast<int>(s));
    }
}

// The request's conversation: a cache match (A17) or a fresh slot, the snapshot points of its read, the Generator.
bool Batch::start_read(int s, std::string* error) {
    Running& r = *slots_[static_cast<size_t>(s)];
    const std::span<const int32_t> ids = r.req.prompt;
    r.read_start = Clock::now();
    r.gen = std::make_unique<Generator>(core_, s);
    std::string err;
    if (!r.gen->begin(ids, r.req.cfg, &err)) {
        complete(s, kDoneError, err);
        return true;
    }
    // images: the cache matches their cells by content key and row (design 4), the chunks read their rows
    r.match.clear(), r.spans.clear(), r.rows.clear();
    if (!r.req.media.empty()) {
        r.match.assign(ids.begin(), ids.end());
        for (const MediaInput& m : r.req.media) {
            r.spans.push_back(m.span);
            r.rows.push_back(m.rows);
            const bool video = ids[static_cast<size_t>(m.span.cell)] == kVideoPad;
            for (int j = 0; j < span_rows(m.span); ++j)
                r.match[static_cast<size_t>(m.span.cell + j)] = media_key(video, m.key, j);
        }
    }
    // host tier: copies back or out first, beside the rounds (prepare_read); none for cache_prompt false (open_read
    // bypasses the cache; make_room may still copy idle conversations out)
    if (cache_ && cache_->host_enabled() && r.req.cache) {
        r.preparing = true;
        r.state = State::reading;
        reading_ = s;
        return prepare_read(s, false, error);
    }
    return open_read(s, error);
}

// Host tier (README "Host tier"): the cache's copies for this request, until it says ready; then the read opens.
// wait: nothing else runs (no decoding slot), so the host waits for the copies instead of returning.
bool Batch::prepare_read(int s, bool wait, std::string* error) {
    Running& r = *slots_[static_cast<size_t>(s)];
    const std::span<const int32_t> ids = r.req.prompt;
    const std::span<const int32_t> mids = r.match.empty() ? ids : std::span<const int32_t>(r.match);
    const int P = static_cast<int>(ids.size());
    const int read_pages = (std::min(P + kMaxWindow, r.gen->config().n_ctx) + 255) / 256;
    std::string err;
    for (;;) {
        bool ready = false;
        if (!cache_->prepare(mids, P - 1, read_pages, &ready, &err, r.req.salt)) {
            *error = err;   // a failed copy: the GPU is in trouble
            return false;
        }
        if (ready) break;
        if (!wait) return true;
        if (!cache_->wait_copies(&err)) {
            *error = err;
            return false;
        }
    }
    r.preparing = false;
    if (!open_read(s, error)) return false;
    // everything came from the cache: the slot decodes from here (as in step()); open_read may have ended the request
    if (reading_ == s && slots_[static_cast<size_t>(s)] && core_.position(s) >= P - 1) {
        Running& q = *slots_[static_cast<size_t>(s)];
        q.state = State::decoding;
        q.prompt_ms = q.read_ms = ms_since(q.read_start);
        q.decode_start = Clock::now();
        if (q.req.prompt_read) q.req.prompt_read(s);
        reading_ = -1;
    }
    return true;
}

// The cache match (or a fresh slot), the KV pages, the snapshot points and the form of the read.
bool Batch::open_read(int s, std::string* error) {
    Running& r = *slots_[static_cast<size_t>(s)];
    const std::span<const int32_t> ids = r.req.prompt;
    const int P = static_cast<int>(ids.size());
    const int n_ctx = r.gen->config().n_ctx;
    std::string err;
    const std::span<const int32_t> mids = r.match.empty() ? ids : std::span<const int32_t>(r.match);
    int common = 0;   // where the prompt leaves the longest prefix the cache has seen (snap_stride's fork point)
    // cache_prompt false (BatchRequest::cache): as without a cache, a reset slot and no conversation (conv -2), so no
    // match, no snapshot points (below) and nothing to close at the end; the other slots' conversations are untouched
    if (cache_ && r.req.cache) {
        const ConvCache::Match m = cache_->find(mids, P - 1, r.req.salt, &r.divergence);
        common = m.common;
        r.conv = cache_->open(s, mids, m, &err, r.req.salt);
        if (r.conv == -1) {
            complete(s, kDoneError, "resuming the conversation failed: " + err);
            return true;
        }
        r.cached = m.conv >= 0 ? m.pos : 0;
    } else {
        if (!core_.reset(s, error)) return false;
    }
    // KV pages for the prompt and the first rounds (A17: idle conversations make room)
    const int need = (std::min(P + kMaxWindow, n_ctx) + 255) / 256 - static_cast<int>(core_.slot_pages(s).size());
    if (need > core_.kv_free_pages() && !(cache_ && cache_->make_room(need))) {
        complete(s, kDoneError, "the KV pool is full");
        return true;
    }
    // snapshot points (design A17): (1) the end of the first turn (the system prompt), (2) the start of the last turn
    // header (the end of the last user/tool turn); (3) the end of the reply comes with close()
    r.points.clear();
    if (cache_ && r.conv >= 0) {
        std::vector<int> pts;
        for (int i = 0; i < P - 1; ++i)
            if (ids[static_cast<size_t>(i)] == kEndOfTurn) {
                if (i + 1 >= cfg_.snapshot_root_min) pts.push_back(i + 1);
                break;
            }
        for (int i = P - 2; i > 0; --i)
            if (ids[static_cast<size_t>(i)] == kImStart) {
                pts.push_back(i);
                break;
            }
        // snap_stride (README "Snapshots along long reads"): (4) where the prompt leaves the longest prefix the cache
        // has seen, when that lies well past the restart point: the next prompt that shares it (another question
        // about the same document) resumes right there
        const bool stride = cfg_.snap_stride > 0 && core_.prompt_chunk() > 0;
        if (stride && common - r.cached >= kForkMin) pts.push_back(common);
        std::sort(pts.begin(), pts.end());
        int last = r.cached;
        for (int p : pts)
            if (p - last >= cfg_.snapshot_min_gap && p < P - 1) r.points.push_back(p), last = p;
        // (5) every `step` tokens after each cut (the restart point and every point): the ends of whole chunks of a
        // read that starts at that cut, so the chunks are the ones the read cuts anyway (the same rows, the same bits)
        if (stride) {
            const int c = core_.prompt_chunk();
            const int step = (cfg_.snap_stride + c - 1) / c * c;
            std::vector<int> cuts{r.cached};
            cuts.insert(cuts.end(), r.points.begin(), r.points.end());
            cuts.push_back(P - 1);
            for (size_t k = 0; k + 1 < cuts.size(); ++k)
                for (int q = cuts[k] + step; cuts[k + 1] - q >= cfg_.snapshot_min_gap; q += step) r.points.push_back(q);
            std::sort(r.points.begin(), r.points.end());
        }
    }
    // Chunk path or windows: one choice for the whole read, from the request alone (its prompt and cached prefix,
    // as Generator::start). With prompt_k8 the two forms give different bits (src/engine README "prompt_k8"), so the
    // choice must not follow the pieces the read is cut into (snapshot points, interleave_chunk, other slots).
    // Without prompt_k8 both forms are the same bits and the pieces decide, as before (a short piece is faster as a
    // window).
    // prompt_k8_min: a rest shorter than it reads NVFP4 chunks, the windows' bits: then, as without prompt_k8, the
    // pieces may choose windows or chunks.
    const int left = P - 1 - core_.position(s);
    r.w4 = core_.prompt_k8() && left < core_.prompt_k8_min();
    const bool k8 = core_.prompt_k8() && !r.w4;
    r.windows = core_.prompt_chunk() == 0 || !r.req.cfg.prompt_chunks || (k8 && left <= cfg_.window_prompt_max);
    // images (docs/design/vision.md 3.4): rows whose own or group-start cell lies in an image have three-axis
    // positions only the chunk table gives; such a read goes through chunks (its pieces after the images may still
    // be windows as above, with the slot's delta)
    if (media_touches(r.spans, core_.position(s), P - 1)) {
        if (core_.prompt_chunk() == 0) {
            complete(s, kDoneError, "images need the prompt chunk path (prompt_chunk is 0)");
            return true;
        }
        r.windows = false;
    }
    r.state = State::reading;
    reading_ = s;
    if (r.req.progress) r.req.progress(r.cached, P, r.cached);
    return true;
}

// One piece of the reading slot's prompt: a window of up to 32 rows, or a whole chunk (alone) / one chunk part.
bool Batch::read_piece(Running& r, bool alone, std::string* error) {
    const int s = reading_;
    if (r.preparing) return prepare_read(s, alone, error);   // host tier copies first
    const std::span<const int32_t> ids = r.req.prompt;
    const int P = static_cast<int>(ids.size());
    const int body = P - 1;
    std::string err;
    if (core_.prompt_slot() == s) {
        int read = 0;
        bool fin = false;
        if (!core_.prompt_run(alone ? 0 : 1, &read, &fin, &err)) {
            *error = err;
            return false;
        }
    } else {
        const int pos = core_.position(s);
        // windows or the chunk path for the piece [pos, b): only chunks read image rows (start_read)
        const auto windows = [&](int b) {
            return !media_touches(r.spans, pos, b) &&
                   (r.windows || ((!core_.prompt_k8() || r.w4) && b - pos <= cfg_.window_prompt_max));
        };
        const int cap = !alone && cfg_.interleave_chunk > 0 ? pos + cfg_.interleave_chunk : body;
        const auto next = std::upper_bound(r.points.begin(), r.points.end(), pos);
        int seg = next != r.points.end() ? *next : body, snap = -1;
        // The last point, when it lies near the end (the end of the user turn, ~3 tokens before it), is taken inside
        // the chunk that reads it instead of ending a piece there (README "Snapshot inside the chunk"): the tail
        // after it cost a whole 64-row chunk graph. Same rows, same arithmetic; only chunk-path pieces.
        if (next != r.points.end() && next + 1 == r.points.end() && body - *next <= core_.snapshot_reach()) {
            const int wide = std::min(body, cap);
            if (wide > *next && !windows(wide)) snap = *next, seg = wide;
        }
        seg = std::min(seg, cap);
        const int len = seg - pos;
        if (len > 0 && windows(seg)) {
            const int n = std::min({len, kMaxWindow, r.req.cfg.prompt_window > 0 ? r.req.cfg.prompt_window : kMaxWindow});
            const WindowIn wi{s, ids.subspan(static_cast<size_t>(pos), static_cast<size_t>(n))};
            WindowOut wo[1];
            if (!core_.window(std::span(&wi, 1), Mode::prompt, wo, &err)) {
                *error = err;
                return false;
            }
        } else if (len > 0) {
            const MediaPlan plan{r.spans, r.rows};
            if (!core_.prompt_start(s, ids.subspan(static_cast<size_t>(pos), static_cast<size_t>(len)), &err, r.w4 ? 1 : 0,
                                    r.spans.empty() ? nullptr : &plan, snap)) {
                complete(s, kDoneError, err);
                return true;
            }
            r.staged = snap;
            int read = 0;
            bool fin = false;
            if (!core_.prompt_run(alone || len <= cfg_.whole_prompt_max ? 0 : 1, &read, &fin, &err)) {
                *error = err;
                return false;
            }
        }
    }
    if (core_.prompt_slot() == s) {   // inside a segment
        // A segment is often the whole prompt (32K: four 8K chunks): without this, return_progress clients and the
        // agents view saw 0 % until the read was over. After every whole chunk the position is how far the read is.
        if (!core_.prompt_mid_chunk()) {
            r.read_ms = ms_since(r.read_start);
            if (r.req.progress) r.req.progress(core_.position(s), P, r.cached);
        }
        return true;
    }
    const int pos = core_.position(s);
    r.read_ms = ms_since(r.read_start);
    if (r.staged >= 0) {   // the point the read took inside its chunks (before any later snapshot: ascending)
        const int p = r.staged;
        r.staged = -1;
        if (!cache_->snapshot_staged(r.conv, p, &err)) {
            *error = err;
            return false;
        }
    }
    if (std::find(r.points.begin(), r.points.end(), pos) != r.points.end())
        if (!cache_->snapshot(r.conv, &err)) {
            *error = err;
            return false;
        }
    if (r.req.progress) r.req.progress(pos, P, r.cached);
    if (pos >= body) {
        r.state = State::decoding;
        r.prompt_ms = r.read_ms = ms_since(r.read_start);
        r.decode_start = Clock::now();
        reading_ = -1;
        if (r.req.prompt_read) r.req.prompt_read(s);
    }
    return true;
}

bool Batch::prompt_slice(bool alone, std::string* error) {
    const auto t0 = Clock::now();
    do {
        Running& r = *slots_[static_cast<size_t>(reading_)];
        if (!read_piece(r, alone, error)) return false;
    } while (!alone && reading_ >= 0 && slots_[static_cast<size_t>(reading_)] && ms_since(t0) < cfg_.prompt_slice_ms);
    return true;
}

// One decode round over every decoding slot (design A18): the rows of all of them in one window.
bool Batch::decode_round(std::string* error) {
    std::vector<int> ds;
    for (size_t s = 0; s < slots_.size(); ++s)
        if (slots_[s] && slots_[s]->state == State::decoding) ds.push_back(static_cast<int>(s));
    const int n = static_cast<int>(ds.size());
    cost_.set_slots(cfg_.slot_costs ? n : 1);   // T(n, R) per slot count (M8), or the one-slot table + offset (M6)
    std::vector<Generator::Proposal> prop(static_cast<size_t>(n));
    std::vector<int> drafts(static_cast<size_t>(n), 0), leaves(static_cast<size_t>(n), 0);
    // wide copy rounds (core.h kMaxWide): one decoding slot and no prompt being read (a read's chunk shares the wide
    // window's scratch, and its slices alternate with these rounds)
    const int max_rows = n == 1 && reading_ < 0 && core_.wide_rows() > 0 ? core_.wide_rows() : kMaxWindow;
    for (int i = 0; i < n; ++i) {
        prop[static_cast<size_t>(i)] = slots_[static_cast<size_t>(ds[static_cast<size_t>(i)])]->gen->propose(max_rows, n > 1 ? &cost_ : nullptr);
        if (prop[static_cast<size_t>(i)].budget <= 0) {
            complete(ds[static_cast<size_t>(i)], kFinishLength, "");
            return true;
        }
    }
    // forced rows (ThinkControl, generate.h) come before any draft; the last slots give way when the window is full
    int forced = 0;
    for (const auto& p : prop) forced += p.forced;
    for (int i = n - 1; i >= 0 && n + forced > kMaxWindow; --i) {
        Generator::Proposal& p = prop[static_cast<size_t>(i)];
        const int cut = std::min(p.forced, n + forced - kMaxWindow);
        p.forced -= cut, forced -= cut;
        if (cut > 0) p.drafter = false;   // its last choice will be replaced by a forced id
    }
    if (n == 1) {
        drafts[0] = prop[0].drafts;
        leaves[0] = std::min(prop[0].leaves, core_.leaf_capacity());
    } else {
        // design A13 joint: add rows by the largest chance while  c * T(R) >= E(R) * (T(R + 1) - T(R)), 32 in all
        bool drafter = false;
        for (const auto& p : prop) drafter |= p.drafter;
        // the draft tree: a slot's next leaf (with >= 1 draft) competes by its chance, core_.leaf_capacity() in all
        int R = n + forced, free_leaves = core_.leaf_capacity();
        double E = n;
        for (;;) {
            int best = -1;
            bool leaf = false;
            double c = 0;
            for (int i = 0; i < n; ++i) {
                const auto& p = prop[static_cast<size_t>(i)];
                const int d = drafts[static_cast<size_t>(i)], l = leaves[static_cast<size_t>(i)];
                if (d < p.drafts && p.chance[d] > c) c = p.chance[d], best = i, leaf = false;
                if (d >= 1 && l < kMaxLeaves && free_leaves > 0 && p.leaf_chance[l] > c)
                    c = p.leaf_chance[l], best = i, leaf = true;
            }
            if (best < 0 || R + 1 > kMaxWindow) break;
            const double t = cost_.ms(R, drafter), t1 = cost_.ms(R + 1, drafter);
            if (c * t < E * (t1 - t)) break;
            ++(leaf ? leaves : drafts)[static_cast<size_t>(best)];
            free_leaves -= leaf;
            ++R;
            E += c;
        }
        for (int i = 0; i < n; ++i) {   // tree = 2 (tests): both leaves for every drafted slot while they fit
            int& l = leaves[static_cast<size_t>(i)];
            while (prop[static_cast<size_t>(i)].leaves_always && drafts[static_cast<size_t>(i)] >= 1 && l < kMaxLeaves &&
                   free_leaves > 0 && R + 1 <= kMaxWindow)
                ++l, --free_leaves, ++R;
        }
    }
    // The drafter block drafts for the next round, whose window has kMaxWindow - n rows for drafts: it serves at most
    // that many slots (and at most kDraftSlotsPerCall), none when fewer than kMinDraftRows rows are left (a block for
    // one or two slots costs more than the drafts it could add to a round of ~30 slots). Up to 16 slots this keeps
    // every slot's block. The first slots in window order keep theirs.
    {
        const int spare = kMaxWindow - n;
        int allow = spare >= kMinDraftRows ? std::min(kDraftSlotsPerCall, spare) : 0;
        for (auto& p : prop)
            if (p.drafter) {
                if (allow > 0) --allow;
                else p.drafter = false;
            }
    }
    // KV pages for the rows of this round (a slot crosses at most one page boundary per round)
    int need = 0;
    for (int i = 0; i < n; ++i) {
        const int s = ds[static_cast<size_t>(i)];
        const int upto = core_.position(s) + 1 + drafts[static_cast<size_t>(i)] + prop[static_cast<size_t>(i)].forced;
        need += std::max(0, (upto + 255) / 256 - static_cast<int>(core_.slot_pages(s).size()));
    }
    if (need > core_.kv_free_pages() && !(cache_ && cache_->make_room(need))) {
        // the pool is full of running conversations: the newest one ends (context full)
        complete(ds.back(), kFinishLength, "");
        return true;
    }
    // drafted slots first (the drafter block serves the window's first slots)
    std::vector<int> order(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) order[static_cast<size_t>(i)] = i;
    std::stable_partition(order.begin(), order.end(), [&](int i) { return prop[static_cast<size_t>(i)].drafter; });
    std::vector<WindowIn> in;
    std::vector<int> row0(static_cast<size_t>(n));
    int rows = 0;
    bool any_drafter = false;
    for (int i : order) {
        Generator& g = *slots_[static_cast<size_t>(ds[static_cast<size_t>(i)])]->gen;
        in.push_back(g.plan(prop[static_cast<size_t>(i)], drafts[static_cast<size_t>(i)], leaves[static_cast<size_t>(i)]));
        in.back().full_head = slots_[static_cast<size_t>(ds[static_cast<size_t>(i)])]->req.want_info;
        row0[static_cast<size_t>(i)] = rows;
        rows += static_cast<int>(in.back().tokens.size() + in.back().leaves.size());   // a slot's leaves follow its chain
        any_drafter |= in.back().draft;
    }
    std::vector<WindowOut> out(in.size());
    std::string err;
    const auto t0 = Clock::now();
    if (!core_.window(in, Mode::decode, out, &err)) {
        *error = err;
        return false;
    }
    const double ms = ms_since(t0);
    ++rounds_;
    last_round_ms_ = ms, last_round_rows_ = rows;
    if (n > 1) cost_.observe(rows, any_drafter, ms);
    // the model view: the kept rows of every slot with the tokens they processed, taken before finish() (which
    // overwrites the leaves the spans point at); recorded after it, cut to the tokens it delivered
    // (a wide round, more than 32 rows, records no routes: its MoE runs the prompt kernels)
    const uint8_t* route = routes_ && routes_->watched() && rows <= kMaxWindow ? core_.routes() : nullptr;
    int route_row[kMaxWindow], route_n[kMaxWindowSlots]{}, route_off[kMaxWindowSlots]{};
    int32_t route_tok[kMaxWindow];
    if (route)
        for (size_t k = 0, at = 0; k < order.size() && k < static_cast<size_t>(kMaxWindowSlots); ++k) {
            route_n[k] = route_rows(in[k], out[k], row0[static_cast<size_t>(order[k])], kMaxWindow, route_row + at,
                                    route_tok + at);
            route_n[k] = std::min(route_n[k], kMaxWindow - static_cast<int>(at));
            route_off[k] = static_cast<int>(at);
            at += static_cast<size_t>(route_n[k]);
        }
    for (size_t k = 0; k < order.size(); ++k) {
        const int i = order[k];
        const int s = ds[static_cast<size_t>(i)];
        Running& r = *slots_[static_cast<size_t>(s)];
        Round rd;
        if (!r.gen->finish(out[k], row0[static_cast<size_t>(i)], ms, n == 1, r.req.want_info, &rd, &err)) {
            complete(s, kDoneError, err);
            continue;
        }
        if (r.ttft_ms < 0) r.ttft_ms = ms_since(r.added);
        if (route && k < static_cast<size_t>(kMaxWindowSlots)) {
            const int nr = std::min(route_n[k], static_cast<int>(rd.tokens.size()) + 1);
            for (int j = route_off[k]; j < route_off[k] + nr; ++j)
                routes_->push(r.req.route_tag, s, route_tok[j], route + static_cast<size_t>(route_row[j]) * kLayers * 8);
        }
        if (r.req.tokens) r.req.tokens(rd);
        if (rd.finish != kFinishNone) complete(s, rd.finish, "");
    }
    return true;
}

void Batch::complete(int s, int finish, const std::string& error) {
    std::unique_ptr<Running> run = std::move(slots_[static_cast<size_t>(s)]);
    if (!run) return;
    Running& r = *run;
    BatchDone d;
    d.finish = finish;
    d.error = error;
    d.slot = s;
    d.prompt_tokens = static_cast<int>(r.req.prompt.size());
    d.cached = r.cached;
    d.divergence = r.divergence;
    d.queued_ms = r.queued_ms;
    d.prompt_ms = r.prompt_ms;
    d.ttft_ms = r.ttft_ms;
    if (r.gen) {
        d.generated = r.gen->generated(), d.rounds = r.gen->rounds();
        d.drafts_offered = r.gen->drafts_offered(), d.drafts_accepted = r.gen->drafts_accepted();
        d.prediction_accepted = r.gen->prediction_accepted();
    }
    if (r.state == State::decoding) d.decode_ms = ms_since(r.decode_start);
    const bool mid = core_.prompt_slot() == s && core_.prompt_mid_chunk();
    if (core_.prompt_slot() == s) core_.prompt_abort();
    if (cache_ && r.conv >= 0) {
        std::string err;
        if (finish == kDoneError || r.state == State::waiting) {
            cache_->drop(r.conv);
        } else {
            std::span<const int32_t> seq = r.gen ? r.gen->sequence() : std::span<const int32_t>(r.req.prompt);
            std::vector<int32_t> keyed;   // images: the cache keeps their cells' keys (start_read)
            if (!r.match.empty()) {
                keyed.assign(seq.begin(), seq.end());
                std::copy_n(r.match.begin(), std::min(keyed.size(), r.match.size()), keyed.begin());
                seq = keyed;
            }
            if (!cache_->close(r.conv, seq, !mid, &err)) std::fprintf(stderr, "engine: cache: %s\n", err.c_str());
        }
    }
    std::string err;
    if (r.state != State::waiting) core_.reset(s, &err);
    if (reading_ == s) reading_ = -1;
    std::erase(read_order_, s);
    if (r.req.done) r.req.done(d);
}

void Batch::fail_all(const std::string& error) {
    for (size_t s = 0; s < slots_.size(); ++s)
        if (slots_[s]) complete(static_cast<int>(s), kDoneError, error);
}

bool Batch::step(std::string* error) {
    // cancellation per request (A12: between rounds; a round in flight completes, its tokens are dropped)
    for (auto it = queue_.begin(); it != queue_.end();) {
        if ((*it)->req.cancelled && (*it)->req.cancelled()) {
            std::unique_ptr<Running> r = std::move(*it);
            it = queue_.erase(it);
            BatchDone d;
            d.finish = kDoneCancelled;
            d.prompt_tokens = static_cast<int>(r->req.prompt.size());
            if (r->req.done) r->req.done(d);
        } else {
            ++it;
        }
    }
    for (size_t s = 0; s < slots_.size(); ++s)
        if (slots_[s] && slots_[s]->req.cancelled && slots_[s]->req.cancelled()) complete(static_cast<int>(s), kDoneCancelled, "");
    admit();
    std::string err;
    while (reading_ < 0 && !read_order_.empty()) {
        const int s = read_order_.front();
        read_order_.pop_front();
        if (!slots_[static_cast<size_t>(s)]) continue;
        if (!start_read(s, &err)) {
            fail_all(err);
            *error = err;
            return false;
        }
        if (reading_ >= 0) {
            Running& r = *slots_[static_cast<size_t>(reading_)];
            if (!r.preparing && core_.position(reading_) >= static_cast<int>(r.req.prompt.size()) - 1) {   // all cached
                r.state = State::decoding;
                r.prompt_ms = r.read_ms = ms_since(r.read_start);
                r.decode_start = Clock::now();
                if (r.req.prompt_read) r.req.prompt_read(reading_);
                reading_ = -1;
            }
        }
    }
    int decoders = 0;
    for (const auto& r : slots_) decoders += r && r->state == State::decoding;
    bool ok = true;
    if (reading_ >= 0 && decoders > 0) {
        if (last_was_decode_) ok = prompt_slice(false, &err);
        else ok = decode_round(&err);
        last_was_decode_ = !last_was_decode_;
    } else if (reading_ >= 0) {
        ok = prompt_slice(true, &err);
    } else if (decoders > 0) {
        ok = decode_round(&err);
        last_was_decode_ = true;
    }
    if (!ok) {
        fail_all(err);
        *error = err;
    }
    return ok;
}

}  // namespace fp4::engine
