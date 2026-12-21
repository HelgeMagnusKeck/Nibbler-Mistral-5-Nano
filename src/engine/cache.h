// cache.h - the conversation cache of design A17 (M6): conversations keep their KV cells in place in the paged pool
// (pages reference counted, src/engine/core.h) and their other state in snapshots in the pinned host pool. A new
// request matches the longest common token-id prefix with a cached or running conversation, resumes from the latest
// snapshot at or before it and reads only the rest. Exact by F4: a resumed slot holds the same bits as a fresh read.
// Host bookkeeping only; every GPU copy is a Core call. Used on the launch thread.
#pragma once

#include <chrono>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/engine/core.h"
#include "src/server/engine_api.h"

namespace fp4::engine {

class ConvCache {
public:
    // max_snaps: snapshots one conversation keeps at most (its first, the root, and the newest ones).
    explicit ConvCache(Core& core, int max_snaps = 4);
    ~ConvCache();   // waits for the host tier's copies in flight

    bool enabled() const { return core_.snapshot_count() > 0; }

    struct Match {
        int conv = -1;          // -1: nothing usable
        int pos = 0;            // the restart position (a snapshot's position)
        int snap = -1;
        int lcp = 0;            // common prefix with that conversation
        bool takeover = false;  // an idle conversation the request continues as a whole: it is reused, not copied
        int common = 0;         // the longest common prefix with any conversation of the same salt, snapshot or not
                                // (<= limit): where the prompt leaves what the cache has seen
    };
    // The best restart point for a prompt: the latest snapshot <= min(common prefix, limit) of any conversation with
    // the same salt (the request's cache_salt; empty: none). Different salts never share cells.
    // div (lever 47): when the prompt leaves the idle conversation it continues (the one with the longest common
    // prefix) before that conversation's end, what fp4::cache_divergence says, with resume = the match's position;
    // counted in Stats either way. Untouched otherwise.
    Match find(std::span<const int32_t> ids, int limit, std::string_view salt = {}, CacheDivergence* div = nullptr) const;

    // Token ids here (find, open, close) are the ones the cache matches: image and video cells hold their media keys
    // (mrope.h media_key), so only the same media in the same cells match; Core::resume gets the pad ids back.
    // Opens the conversation of a request in `slot`: resumes it from `m` (Core::resume) or, without a match, resets
    // the slot. `ids` = the request's prompt. Returns the conversation id (>= 0), -2 when the cache is disabled (the
    // slot was reset, nothing is tracked), or -1 with *error. `salt`: the request's cache_salt (the match came from
    // find with the same one); the conversation keeps it.
    int open(int slot, std::span<const int32_t> ids, const Match& m, std::string* error, std::string_view salt = {});
    // Snapshot of a running conversation at its slot's position (design A17 points: root, end of the last turn).
    // A full pool gives up idle conversations' older entries first and evicts whole idle conversations only when each
    // is down to the entry its next turn resumes from (alloc_snap); false only on a GPU error. Skipped (true) when no entry can
    // be had or the position already has one.
    bool snapshot(int conv, std::string* error);
    // The same at position `pos` < the slot's position, from the snapshot the slot's last read took inside its chunks
    // (Core::snapshot_save_staged; call it right after that read).
    bool snapshot_staged(int conv, int pos, std::string* error);
    // The request ended: the conversation becomes idle (evictable) with its committed tokens, references on its
    // pages and, if `consistent` (the slot is not in the middle of a chunk), a snapshot at its end (design A17 (3)).
    // The caller resets the slot afterwards.
    bool close(int conv, std::span<const int32_t> committed, bool consistent, std::string* error);
    // Forgets a running conversation (its snapshots are released; the slot keeps its pages until reset).
    void drop(int conv);
    // Evicts idle conversations, least recently used first, until `pages` KV pages are free. False if impossible.
    // With the host tier the evicted ones go there (the call waits for their copies).
    bool make_room(int pages);

    // Host tier (Core::host_blocks, README "Host tier"): an evicted conversation's KV pages and snapshots are copied
    // to pinned Windows RAM (LRU there too) and copied back when a later request matches it best. The copies run
    // beside the rounds: before a request's find/open the batch calls prepare() until it says ready (false: copies are
    // in flight, back or out to make room; call again after the next round, or wait_copies() when nothing else runs).
    // Without the host tier prepare() is always ready and nothing changes.
    bool host_enabled() const { return host_on_; }
    void set_host(bool on);   // tests: a core with the host tier, the cache without it (on needs the core's tier)
    // ids, limit: as find(); read_pages: the KV pages the slot will hold for the read (prompt and first rounds).
    // salt: the request's cache_salt, as find()
    bool prepare(std::span<const int32_t> ids, int limit, int read_pages, bool* ready, std::string* error,
                 std::string_view salt = {});
    bool wait_copies(std::string* error);
    // Tests: every idle conversation to the host tier (waits for the copies). False on a copy error.
    bool evict_all_to_host(std::string* error);

    struct Stats {
        int conversations = 0, idle = 0, snapshots_used = 0, snapshots = 0;
        int64_t lookups = 0, hits = 0, tokens_reused = 0, evictions = 0, snapshots_taken = 0;
        // why (issue #6, 2026-12-20): hits that continued an idle conversation in place / that branched off one (the
        // source stays as it was); evictions for a snapshot entry / for KV pages, and of those, conversations a later
        // request had branched off (older versions of a conversation that went on); older snapshots a conversation let
        // go (its limit, or a full pool with nothing idle to evict)
        int64_t takeovers = 0, forks = 0, evictions_snapshots = 0, evictions_pages = 0, evictions_branched = 0;
        int64_t snapshots_thinned = 0;
        // entries a full pool took from idle conversations instead of evicting one (snap_victim.h; lever 35)
        int64_t snapshots_dropped = 0;
        // lever 47: requests that left the conversation they continue before its end (find's div), the tokens read
        // again for it, and the newest one's positions
        int64_t divergences = 0, divergence_tokens_lost = 0;
        int divergence_last_at = -1, divergence_last_ideal = -1;
        double save_ms = 0, restore_ms = 0;   // totals
        // host tier: conversations kept there now and the blocks they use; copies out (evictions that kept the
        // conversation), copies back, conversations dropped from it (its LRU) or too large for it; bytes and the
        // time from queueing a restore to seeing it done (host clock, the copies run beside the rounds)
        int host_conversations = 0, host_blocks_used = 0, host_blocks = 0;
        int64_t host_saves = 0, host_restores = 0, host_drops = 0, host_too_large = 0;
        double host_out_gb = 0, host_in_gb = 0, host_restore_ms = 0, host_wait_ms = 0;
    };
    Stats stats() const;

private:
    struct Conv {
        bool used = false, live = false;
        int slot = -1;
        std::vector<int32_t> tokens;                // live: the request's prompt; idle: the committed ids
        int prompt = 0;                             // its last request's prompt length (lever 47)
        std::vector<int> pages;                     // idle only: references held by the cache
        std::vector<std::pair<int, int>> snaps;     // (position, pool entry), ascending
        uint64_t stamp = 0;
        std::string salt;                           // cache_salt of its requests (empty: none)
        bool branched = false;                      // a request branched off it: evicted first (lru), Stats
        bool whole = false;                         // its last turn continued it as a whole (takeover): its client
                                                    // sends replies back as written (snap_victim.h)
        bool superseded = false;                    // a request branched off it at its resume point or later: an
                                                    // older version of a conversation that went on (alloc_snap)
    };
    int new_conv();
    bool save(int conv, int pos, bool staged, std::string* error);
    int alloc_snap(int keep_conv);
    // one entry of an idle conversation back to the pool, of snap_victim.h's ranks up to max_rank
    bool drop_idle_snap(int except, int max_rank);
    void release_snap(int e);
    void evict(int c);
    // wait: with the host tier, 1 waits until the evicted conversation's snapshot entries are free, 2 its pages too.
    // for_snap: the room is for a snapshot entry, not KV pages (Stats); superseded_only: only an older version of a
    // conversation that went on (Conv::superseded)
    bool evict_lru(int except, int wait = 2, bool for_snap = false, bool superseded_only = false);
    int lru(int except, bool superseded_only = false) const;
    // find() without the stats; parent, parent_lcp: the idle conversation with the longest common prefix (the newest
    // of equals) and that prefix, -1 / 0 without one
    Match find_gpu(std::span<const int32_t> ids, int limit, std::string_view salt, int* parent = nullptr,
                   int* parent_lcp = nullptr) const;

    // host tier
    struct HostSnap {
        int pos = 0;
        SnapshotInfo info;
        std::vector<int> blocks;
    };
    struct HostConv {
        bool used = false;
        std::vector<int32_t> tokens;     // the committed ids, as the idle conversation had them
        int prompt = 0;                  // Conv::prompt
        std::vector<int> blocks;         // its KV pages (positions 0, 256, ..)
        std::vector<HostSnap> snaps;     // ascending
        uint64_t stamp = 0;              // the idle conversation's stamp (LRU across both tiers)
        std::string salt;                // the idle conversation's cache_salt
    };
    // GPU pages and snapshot entries a copy out still reads: released (the cache's references) once its fence is done
    struct Drain {
        uint64_t fence = 0;
        std::vector<int> pages, entries;
    };
    // The copy back in flight (one at a time): the pages and entries it fills, then the idle conversation they become
    struct Restore {
        int host = -1;
        uint64_t fence = 0;
        std::vector<int> pages;
        std::vector<std::pair<int, int>> snaps;   // (position, entry)
        std::chrono::steady_clock::time_point start;
    };
    bool evict_host(int c, uint64_t* fence_snaps, uint64_t* fence_pages, std::string* error);
    bool collect(bool restore, std::string* error);
    bool wait_fence(uint64_t fence, std::string* error, bool restore = false);
    std::vector<int> host_alloc(int n);
    void host_free(int h);
    int coming_pages() const;
    int free_entries() const;

    Core& core_;
    int max_snaps_;
    std::vector<Conv> convs_;
    std::vector<int> snap_ref_;
    uint64_t clock_ = 0;
    mutable Stats st_{};
    bool host_on_ = false;
    std::vector<HostConv> host_;
    std::vector<int> host_free_;     // free blocks
    std::vector<Drain> drains_;      // fence order
    Restore restore_;
};

}  // namespace fp4::engine
