// cache.cpp - the conversation cache of design A17: matching, resume (fork or takeover), snapshots, LRU eviction,
// and the host tier (README "Host tier"): evicted conversations copied to pinned Windows RAM and back.
#include "src/engine/cache.h"

#include "src/engine/snap_victim.h"

#include <algorithm>
#include <chrono>
#include <cstdio>

namespace fp4::engine {
namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

int common_prefix(std::span<const int32_t> a, std::span<const int32_t> b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return static_cast<int>(i);
}

}  // namespace

ConvCache::ConvCache(Core& core, int max_snaps) : core_(core), max_snaps_(std::max(2, max_snaps)) {
    snap_ref_.assign(static_cast<size_t>(std::max(0, core_.snapshot_count())), 0);
    set_host(true);
}

ConvCache::~ConvCache() {
    std::string err;
    wait_copies(&err);   // no copy left in flight into or out of pages and entries the core hands out again
}

void ConvCache::set_host(bool on) {
    std::string err;
    wait_copies(&err);   // copies out still hold pages and entries: they go back first
    host_on_ = on && enabled() && core_.host_blocks() > 0;
    host_.clear();
    host_free_.clear();
    if (!host_on_) return;
    // a stack handed out from the top: blocks 0, 1, 2, .. first, so a conversation's pages lie in runs (one copy each)
    for (int b = core_.host_blocks() - 1; b >= 0; --b) host_free_.push_back(b);
}

int ConvCache::new_conv() {
    for (size_t i = 0; i < convs_.size(); ++i)
        if (!convs_[i].used) {
            convs_[i] = Conv{};
            convs_[i].used = true;
            return static_cast<int>(i);
        }
    convs_.push_back(Conv{});
    convs_.back().used = true;
    return static_cast<int>(convs_.size()) - 1;
}

ConvCache::Match ConvCache::find(std::span<const int32_t> ids, int limit, std::string_view salt, CacheDivergence* div) const {
    if (!enabled()) return Match{};
    ++st_.lookups;
    int parent = -1, parent_lcp = 0;
    const Match best = find_gpu(ids, limit, salt, &parent, &parent_lcp);
    if (best.conv >= 0) ++st_.hits, st_.tokens_reused += best.pos;
    // lever 47: the conversation this prompt continues, compared where the match stopped (nothing more on the
    // normal path, a prompt that holds the whole conversation)
    if (parent >= 0) {
        const Conv& v = convs_[static_cast<size_t>(parent)];
        CacheDivergence d = cache_divergence(v.tokens, v.prompt, ids, parent_lcp);
        if (d.ideal >= 0) {
            d.resume = best.conv >= 0 ? best.pos : 0;
            d.lost = std::max(0, d.end - d.resume);
            ++st_.divergences, st_.divergence_tokens_lost += d.lost;
            st_.divergence_last_at = d.at, st_.divergence_last_ideal = d.ideal;
            if (div) *div = d;
        }
    }
    return best;
}

ConvCache::Match ConvCache::find_gpu(std::span<const int32_t> ids, int limit, std::string_view salt, int* parent,
                                     int* parent_lcp) const {
    Match best;
    int common = 0;
    if (parent) *parent = -1, *parent_lcp = 0;
    for (size_t c = 0; c < convs_.size(); ++c) {
        const Conv& v = convs_[c];
        if (!v.used || v.salt != salt) continue;
        const int lcp = common_prefix(ids, v.tokens);
        common = std::max(common, std::min(lcp, limit));
        if (parent && !v.live && lcp > 0 &&
            (lcp > *parent_lcp || (lcp == *parent_lcp && v.stamp > convs_[static_cast<size_t>(*parent)].stamp)))
            *parent = static_cast<int>(c), *parent_lcp = lcp;
        if (v.snaps.empty()) continue;
        int upto = std::min(lcp, limit);
        if (v.live) upto = std::min(upto, core_.position(v.slot));
        int pos = -1, snap = -1;
        for (const auto& [p, e] : v.snaps)
            if (p <= upto && p > pos) pos = p, snap = e;
        if (snap < 0 || pos <= 0) continue;
        const bool takeover = !v.live && lcp == static_cast<int>(v.tokens.size());
        if (pos > best.pos || (pos == best.pos && takeover && !best.takeover))
            best = Match{static_cast<int>(c), pos, snap, lcp, takeover};
    }
    best.common = common;
    return best;
}

int ConvCache::open(int slot, std::span<const int32_t> ids, const Match& m, std::string* error, std::string_view salt) {
    if (m.conv < 0 || !enabled()) {
        if (!core_.reset(slot, error)) return -1;
        if (!enabled()) return -2;   // no cache: nothing to track
        const int c = new_conv();
        Conv& v = convs_[static_cast<size_t>(c)];
        v.live = true, v.slot = slot, v.stamp = ++clock_;
        v.tokens.assign(ids.begin(), ids.end());
        v.prompt = static_cast<int>(ids.size());
        v.salt = salt;
        return c;
    }
    const auto t0 = Clock::now();
    Conv& src = convs_[static_cast<size_t>(m.conv)];
    const int need = (m.pos + 255) / 256;
    // Core::resume copies a partly filled shared page into a fresh one: make room for it first (idle conversations
    // go, never the source); without this a full pool failed the request (the speed test after a 128K read, int16)
    if (m.pos % 256)
        while (core_.kv_free_pages() < 1 && evict_lru(m.conv)) {}
    if (m.takeover) {
        ++st_.takeovers;
        // the request continues this idle conversation: its pages move to the slot, later snapshots are dropped
        std::vector<int> pages = std::move(src.pages);
        src.pages.clear();
        // the cache matches image cells by their keys (mrope.h media_key); the Core's history holds the pad ids
        const bool ok = core_.resume(slot, m.snap, media_unkeyed(src.tokens), pages, true, error);
        std::vector<std::pair<int, int>> keep;
        for (const auto& s : src.snaps)
            if (s.first <= m.pos) keep.push_back(s);
            else release_snap(s.second);
        src.snaps = std::move(keep);
        if (!ok) {   // the pages were consumed by the slot (released with it); forget the rest
            for (const auto& s : src.snaps) release_snap(s.second);
            src = Conv{};
            return -1;
        }
        src.live = true, src.slot = slot, src.stamp = ++clock_, src.whole = true, src.superseded = false;
        src.tokens.assign(ids.begin(), ids.end());
        src.prompt = static_cast<int>(ids.size());
        st_.restore_ms += ms_since(t0);
        return m.conv;
    }
    // fork: share the full pages below the restart point, the partly filled one is copied by Core::resume
    std::vector<int> pages;
    if (src.live) {
        const std::span<const int> sp = core_.slot_pages(src.slot);
        pages.assign(sp.begin(), sp.begin() + std::min<size_t>(sp.size(), static_cast<size_t>(need)));
    } else {
        pages.assign(src.pages.begin(), src.pages.begin() + std::min<size_t>(src.pages.size(), static_cast<size_t>(need)));
    }
    const std::vector<int32_t> history = media_unkeyed(
        std::span<const int32_t>(src.tokens).first(std::min<size_t>(src.tokens.size(), static_cast<size_t>(m.pos))));
    std::vector<std::pair<int, int>> inherit;
    for (const auto& s : src.snaps)
        if (s.first <= m.pos) inherit.push_back(s);
    src.stamp = ++clock_;
    if (!core_.resume(slot, m.snap, history, pages, false, error)) return -1;
    ++st_.forks;
    src.branched = true;
    // from where the source's own next turn would have resumed, or later: the source is an older version of this
    // conversation (a client that renders the last reply anew forks every turn there), not a shared system prompt
    if (const int ri = snap_resume_index(src); !src.live && ri >= 0 && m.pos >= src.snaps[static_cast<size_t>(ri)].first)
        src.superseded = true;
    const int c = new_conv();
    Conv& v = convs_[static_cast<size_t>(c)];
    v.live = true, v.slot = slot, v.stamp = ++clock_;
    v.tokens.assign(ids.begin(), ids.end());
    v.prompt = static_cast<int>(ids.size());
    v.salt = salt;
    v.snaps = std::move(inherit);
    for (const auto& s : v.snaps) ++snap_ref_[static_cast<size_t>(s.second)];
    st_.restore_ms += ms_since(t0);
    return c;
}

void ConvCache::release_snap(int e) {
    if (e >= 0 && e < static_cast<int>(snap_ref_.size()) && snap_ref_[static_cast<size_t>(e)] > 0) --snap_ref_[static_cast<size_t>(e)];
}

void ConvCache::evict(int c) {
    Conv& v = convs_[static_cast<size_t>(c)];
    core_.release_pages(v.pages);
    for (const auto& s : v.snaps) release_snap(s.second);
    v = Conv{};
    ++st_.evictions;
}

// The oldest idle conversation a later request branched off, else the oldest idle one. A branched conversation is an
// older version of one that went on (agents whose template renders the last answer anew fork on every turn: issue #6,
// 56 of 56 hits): its child shares the snapshots below the branch point, and only a request going back to the older
// version needs the rest. The fork also made it the newest (open), so by age alone it outlived the current
// conversations of agents that wait while others write.
int ConvCache::lru(int except, bool superseded_only) const {
    int best = -1;
    for (size_t i = 0; i < convs_.size(); ++i) {
        const Conv& v = convs_[i];
        if (!v.used || v.live || static_cast<int>(i) == except || (superseded_only && !v.superseded)) continue;
        if (best < 0) {
            best = static_cast<int>(i);
            continue;
        }
        const Conv& b = convs_[static_cast<size_t>(best)];
        if (v.branched != b.branched ? v.branched : v.stamp < b.stamp) best = static_cast<int>(i);
    }
    return best;
}

bool ConvCache::evict_lru(int except, int wait, bool for_snap, bool superseded_only) {
    const int best = lru(except, superseded_only);
    if (best < 0) return false;
    ++(for_snap ? st_.evictions_snapshots : st_.evictions_pages);
    st_.evictions_branched += convs_[static_cast<size_t>(best)].branched;
    if (!host_on_) {
        evict(best);
        return true;
    }
    uint64_t fs = 0, fp = 0;
    std::string err;
    if (!evict_host(best, &fs, &fp, &err)) {   // the GPU is in trouble: no host tier from here on
        std::fprintf(stderr, "engine: cache: host tier off: %s\n", err.c_str());
        host_on_ = false;
        if (convs_[static_cast<size_t>(best)].used) evict(best);
        return true;
    }
    if (wait > 0 && !wait_fence(wait == 1 ? fs : fp, &err)) {
        std::fprintf(stderr, "engine: cache: host tier off: %s\n", err.c_str());
        host_on_ = false;
    }
    return true;
}

// A free pool entry with one reference. Order (lever 35, README "Snapshot entries before conversations"): idle
// conversations a later request branched off at their resume point (older versions of conversations that went on:
// what they hold alone is the old reply; a fork at a shared system prompt does not count); the older entries of
// idle conversations (snap_victim.h ranks 0 and 1); the asking conversation's middle entries (it keeps its first and
// newest: the new entry lies past them all); of each idle conversation's newest two the one its next turn is less
// likely to resume from (rank 2); whole idle conversations (LRU); last the asking conversation's newest but one.
// Other running conversations keep theirs. Before, a full pool evicted a whole
// idle conversation for every entry: 12 agents on 32 entries read 27 turns again from the start.
int ConvCache::alloc_snap(int keep_conv) {
    for (;;) {
        for (size_t e = 0; e < snap_ref_.size(); ++e)
            if (snap_ref_[e] == 0) {
                snap_ref_[e] = 1;
                return static_cast<int>(e);
            }
        if (host_on_ && !drains_.empty()) {   // entries a copy out still reads come free when it is done
            std::string err;
            if (wait_fence(drains_.back().fence, &err)) continue;
            std::fprintf(stderr, "engine: cache: host tier off: %s\n", err.c_str());
            host_on_ = false;
        }
        if (evict_lru(keep_conv, 1, true, true)) continue;
        if (drop_idle_snap(keep_conv, 1)) continue;
        Conv& v = convs_[static_cast<size_t>(keep_conv)];
        if (v.snaps.size() < 3 && (drop_idle_snap(keep_conv, 2) || evict_lru(keep_conv, 1, true))) continue;
        if (v.snaps.size() < 2) return -1;
        release_snap(v.snaps[1].second);   // keep the root and the newest
        ++st_.snapshots_thinned;
        v.snaps.erase(v.snaps.begin() + 1);
    }
}

bool ConvCache::drop_idle_snap(int except, int max_rank) {
    const SnapVictim d = pick_snap_victim(std::span<const Conv>(convs_), std::span<const int>(snap_ref_), except, max_rank);
    if (d.conv < 0) return false;
    Conv& v = convs_[static_cast<size_t>(d.conv)];
    release_snap(v.snaps[static_cast<size_t>(d.index)].second);
    v.snaps.erase(v.snaps.begin() + d.index);
    ++st_.snapshots_dropped;
    return true;
}

bool ConvCache::snapshot(int conv, std::string* error) {
    if (!enabled() || conv < 0) return true;
    return save(conv, core_.position(convs_[static_cast<size_t>(conv)].slot), false, error);
}

bool ConvCache::snapshot_staged(int conv, int pos, std::string* error) {
    if (!enabled() || conv < 0) return true;
    return save(conv, pos, true, error);
}

bool ConvCache::save(int conv, int pos, bool staged, std::string* error) {
    Conv& v = convs_[static_cast<size_t>(conv)];
    if (pos <= 0 || (!v.snaps.empty() && v.snaps.back().first >= pos)) return true;
    if (static_cast<int>(v.snaps.size()) >= max_snaps_) {   // keep the root and the newest ones
        release_snap(v.snaps[1].second);
        ++st_.snapshots_thinned;
        v.snaps.erase(v.snaps.begin() + 1);
    }
    const int e = alloc_snap(conv);
    if (e < 0) return true;
    const auto t0 = Clock::now();
    if (!(staged ? core_.snapshot_save_staged(v.slot, e, error) : core_.snapshot_save(v.slot, e, error))) {
        release_snap(e);
        return false;
    }
    st_.save_ms += ms_since(t0);
    ++st_.snapshots_taken;
    v.snaps.emplace_back(pos, e);
    return true;
}

bool ConvCache::close(int conv, std::span<const int32_t> committed, bool consistent, std::string* error) {
    if (!enabled() || conv < 0) return true;
    Conv& v0 = convs_[static_cast<size_t>(conv)];
    const int pos = core_.position(v0.slot);
    bool ok = true;
    if (consistent && static_cast<int>(committed.size()) >= pos) ok = snapshot(conv, error);
    Conv& v = convs_[static_cast<size_t>(conv)];
    const int len = consistent && static_cast<int>(committed.size()) >= pos ? pos : (v.snaps.empty() ? 0 : v.snaps.back().first);
    if (!ok || v.snaps.empty() || len <= 0) {
        drop(conv);
        return ok;
    }
    if (consistent && static_cast<int>(committed.size()) >= pos) v.tokens.assign(committed.begin(), committed.begin() + len);
    else v.tokens.resize(std::min(v.tokens.size(), static_cast<size_t>(len)));
    const std::span<const int> sp = core_.slot_pages(v.slot);
    v.pages.assign(sp.begin(), sp.begin() + std::min<size_t>(sp.size(), static_cast<size_t>((len + 255) / 256)));
    core_.retain_pages(v.pages);
    v.live = false, v.slot = -1, v.stamp = ++clock_;
    return true;
}

void ConvCache::drop(int conv) {
    if (conv < 0 || conv >= static_cast<int>(convs_.size()) || !convs_[static_cast<size_t>(conv)].used) return;
    Conv& v = convs_[static_cast<size_t>(conv)];
    core_.release_pages(v.pages);
    for (const auto& s : v.snaps) release_snap(s.second);
    v = Conv{};
}

bool ConvCache::make_room(int pages) {
    while (core_.kv_free_pages() < pages) {
        if (host_on_ && !drains_.empty()) {   // pages a copy out still reads come free when it is done
            std::string err;
            if (wait_fence(drains_.back().fence, &err)) continue;
            std::fprintf(stderr, "engine: cache: host tier off: %s\n", err.c_str());
            host_on_ = false;
        }
        if (!evict_lru(-1)) return false;
    }
    return true;
}

// ------------------------------------------------------------------------------------------------ host tier

// Blocks for a conversation of n blocks: the least recently used host conversations go (never the one coming back).
// Empty when n is more than the tier holds.
std::vector<int> ConvCache::host_alloc(int n) {
    if (n <= 0 || n > core_.host_blocks()) return {};
    while (static_cast<int>(host_free_.size()) < n) {
        int best = -1;
        for (size_t h = 0; h < host_.size(); ++h)
            if (host_[h].used && static_cast<int>(h) != restore_.host &&
                (best < 0 || host_[h].stamp < host_[static_cast<size_t>(best)].stamp))
                best = static_cast<int>(h);
        if (best < 0) return {};
        host_free(best);
        ++st_.host_drops;
    }
    std::vector<int> b(host_free_.end() - n, host_free_.end());
    std::reverse(b.begin(), b.end());
    host_free_.resize(host_free_.size() - static_cast<size_t>(n));
    return b;
}

void ConvCache::host_free(int h) {
    HostConv& v = host_[static_cast<size_t>(h)];
    for (const HostSnap& s : v.snaps) host_free_.insert(host_free_.end(), s.blocks.rbegin(), s.blocks.rend());
    host_free_.insert(host_free_.end(), v.blocks.rbegin(), v.blocks.rend());
    v = HostConv{};
}

int ConvCache::coming_pages() const {
    int n = 0;
    for (const Drain& d : drains_)
        for (int p : d.pages) n += core_.page_refs(p) == 1;
    return n;
}

int ConvCache::free_entries() const {
    int n = 0;
    for (int r : snap_ref_) n += r == 0;
    for (const Drain& d : drains_)
        for (int e : d.entries) n += snap_ref_[static_cast<size_t>(e)] == 1;
    return n;
}

// Idle conversation c to the host tier: its snapshots first (a fence of their own: alloc_snap waits only for them),
// then its KV pages. The GPU pages and entries stay aside (drains_) until their copies are done.
bool ConvCache::evict_host(int c, uint64_t* fence_snaps, uint64_t* fence_pages, std::string* error) {
    Conv& v = convs_[static_cast<size_t>(c)];
    const int sb = core_.host_snapshot_blocks();
    const int n = static_cast<int>(v.pages.size() + v.snaps.size() * static_cast<size_t>(sb));
    std::vector<int> blocks = host_alloc(n);
    *fence_snaps = *fence_pages = 0;
    if (blocks.empty()) {   // larger than the whole tier
        ++st_.host_too_large;
        evict(c);
        return true;
    }
    HostConv h;
    h.used = true;
    h.stamp = v.stamp;
    Drain ds, dp;
    size_t at = 0;
    for (const auto& [pos, e] : v.snaps) {
        HostSnap s{pos, core_.snapshot_info(e), std::vector<int>(blocks.begin() + static_cast<std::ptrdiff_t>(at),
                                                                 blocks.begin() + static_cast<std::ptrdiff_t>(at + sb))};
        at += static_cast<size_t>(sb);
        if (!core_.host_put_snapshot(e, s.blocks, error)) return false;
        h.snaps.push_back(std::move(s));
        ds.entries.push_back(e);
    }
    if (!core_.host_fence(&ds.fence, error)) return false;
    h.blocks.assign(blocks.begin() + static_cast<std::ptrdiff_t>(at), blocks.end());
    if (!h.blocks.empty() && !core_.host_put_pages(v.pages, h.blocks, error)) return false;
    if (!core_.host_fence(&dp.fence, error)) return false;
    h.tokens = std::move(v.tokens);
    h.prompt = v.prompt;
    h.salt = std::move(v.salt);
    dp.pages = std::move(v.pages);
    *fence_snaps = ds.fence, *fence_pages = dp.fence;
    drains_.push_back(std::move(ds));
    drains_.push_back(std::move(dp));
    size_t slot = 0;
    while (slot < host_.size() && host_[slot].used) ++slot;
    if (slot == host_.size()) host_.emplace_back();
    host_[slot] = std::move(h);
    v = Conv{};
    ++st_.evictions, ++st_.host_saves;
    st_.host_out_gb += static_cast<double>(n) * static_cast<double>(core_.host_block_bytes()) / 1e9;
    return true;
}

// Copies that are done: the GPU pages and entries of copies out go back; with `restore`, a finished restore becomes an
// idle conversation (pages and entries with the cache's references, its stamp the newest). Only callers that hold no
// reference into convs_ pass restore (prepare, wait_copies): new_conv may move the vector.
bool ConvCache::collect(bool restore, std::string* error) {
    size_t k = 0;
    for (; k < drains_.size() && core_.host_done(drains_[k].fence); ++k) {
        core_.release_pages(drains_[k].pages);
        for (int e : drains_[k].entries) release_snap(e);
    }
    drains_.erase(drains_.begin(), drains_.begin() + static_cast<std::ptrdiff_t>(k));
    if (restore && restore_.host >= 0 && core_.host_done(restore_.fence)) {
        const int h = restore_.host;
        const int c = new_conv();
        Conv& v = convs_[static_cast<size_t>(c)];
        v.tokens = std::move(host_[static_cast<size_t>(h)].tokens);
        v.prompt = host_[static_cast<size_t>(h)].prompt;
        v.salt = std::move(host_[static_cast<size_t>(h)].salt);
        v.pages = std::move(restore_.pages);
        v.snaps = std::move(restore_.snaps);
        v.stamp = ++clock_;
        st_.host_restore_ms += ms_since(restore_.start);
        ++st_.host_restores;
        restore_ = Restore{};
        host_free(h);
    }
    return core_.host_wait(0, error);   // only reports a failed copy
}

bool ConvCache::wait_fence(uint64_t fence, std::string* error, bool restore) {
    const auto t0 = Clock::now();
    const bool ok = core_.host_wait(fence, error) && collect(restore, error);
    st_.host_wait_ms += ms_since(t0);
    return ok;
}

bool ConvCache::wait_copies(std::string* error) {
    if (!host_on_) return true;
    uint64_t f = restore_.host >= 0 ? restore_.fence : 0;
    if (!drains_.empty()) f = std::max(f, drains_.back().fence);
    return f == 0 || wait_fence(f, error, true);
}

bool ConvCache::evict_all_to_host(std::string* error) {
    if (!host_on_) return true;
    uint64_t fs = 0, fp = 0;
    for (int c; (c = lru(-1)) >= 0;)
        if (!evict_host(c, &fs, &fp, error)) return false;
    return wait_copies(error);
}

bool ConvCache::prepare(std::span<const int32_t> ids, int limit, int read_pages, bool* ready, std::string* error,
                        std::string_view salt) {
    *ready = true;
    if (!host_on_) return true;
    if (!collect(true, error)) return false;
    if (restore_.host >= 0) {   // this request's restore is still in flight
        *ready = false;
        return true;
    }
    const Match g = find_gpu(ids, limit, salt);
    // the best host-tier conversation, ranked as find() ranks the GPU tier's
    int hb = -1, hpos = 0;
    for (size_t h = 0; h < host_.size(); ++h) {
        const HostConv& v = host_[h];
        if (!v.used || v.salt != salt) continue;   // cache_salt: as the GPU tier
        const int upto = std::min(common_prefix(ids, v.tokens), limit);
        for (const HostSnap& s : v.snaps)
            if (s.pos <= upto && s.pos > hpos) hpos = s.pos, hb = static_cast<int>(h);
    }
    if (hb >= 0 && hpos > g.pos && static_cast<int>(host_[static_cast<size_t>(hb)].blocks.size()) >= (hpos + 255) / 256) {
        HostConv& v = host_[static_cast<size_t>(hb)];
        const int np = (hpos + 255) / 256;
        int ns = 0;
        for (const HostSnap& s : v.snaps) ns += s.pos <= hpos;
        // room in the GPU pool: idle conversations go to the host tier, their copies beside the rounds
        while ((core_.kv_free_pages() + coming_pages() < np || free_entries() < ns) &&
               evict_lru(-1, 0, core_.kv_free_pages() + coming_pages() >= np)) {}
        int fe = 0;
        for (int r : snap_ref_) fe += r == 0;
        if (core_.kv_free_pages() >= np && fe >= ns) {
            Restore& r = restore_;
            r.host = hb;
            r.start = Clock::now();
            r.pages = core_.take_pages(np);
            if (!core_.host_get_pages(std::span<const int>(v.blocks).first(static_cast<size_t>(np)), r.pages, error))
                return false;
            size_t e = 0;
            for (const HostSnap& s : v.snaps) {
                if (s.pos > hpos) continue;
                while (snap_ref_[e] != 0) ++e;
                snap_ref_[e] = 1;
                if (!core_.host_get_snapshot(s.blocks, s.info, static_cast<int>(e), error)) return false;
                r.snaps.emplace_back(s.pos, static_cast<int>(e));
            }
            if (!core_.host_fence(&r.fence, error)) return false;
            st_.host_in_gb += static_cast<double>(np + ns * core_.host_snapshot_blocks()) *
                              static_cast<double>(core_.host_block_bytes()) / 1e9;
            *ready = false;
            return true;
        }
        if (!drains_.empty()) {   // the copies out make the room
            *ready = false;
            return true;
        }
        // the GPU pool cannot take it (running requests hold it): this read goes without it
    }
    // the read's pages beyond what the resume brings: idle conversations go to the host tier beside the rounds
    const int need = read_pages - (g.conv >= 0 ? (g.pos + 255) / 256 - (g.pos % 256 ? 1 : 0) : 0);
    while (core_.kv_free_pages() + coming_pages() < need && evict_lru(g.conv, 0)) {}
    if (core_.kv_free_pages() < need && !drains_.empty()) *ready = false;
    return true;
}

ConvCache::Stats ConvCache::stats() const {
    Stats s = st_;
    s.conversations = s.idle = s.snapshots_used = 0;
    for (const Conv& v : convs_)
        if (v.used) ++s.conversations, s.idle += v.live ? 0 : 1;
    for (int r : snap_ref_) s.snapshots_used += r > 0;
    s.snapshots = static_cast<int>(snap_ref_.size());
    s.host_conversations = 0;
    for (const HostConv& h : host_) s.host_conversations += h.used;
    s.host_blocks = host_on_ ? core_.host_blocks() : 0;
    s.host_blocks_used = host_on_ ? s.host_blocks - static_cast<int>(host_free_.size()) : 0;
    return s;
}

}  // namespace fp4::engine
