// copy_index.h - the copy drafts' index (engine.cpp, option copy): a slot's text so far and, per 3-gram, where it ended
// before. Host only, so tests/nano/setup_test.cpp checks it on the CPU. Lever 88: a slot keeps its index from one request
// to the next and start() takes it back to the part the new prompt shares with it, so the next turn of a conversation
// indexes only its new tokens instead of the whole prompt again (nano_setup_test: 0.5-1 ms at 14K tokens, 6-17 ms at
// 128K before; 0.02-0.1 ms at 128K now).
#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace fp4::nano {

// How many tokens a and b share from their start: memcmp over blocks (the shared part of a long conversation is most of
// it), then the block that differs element by element. choose_slot's comparisons for a 128K next turn: 0.08-0.17 ms
// with the element loop alone, 0.02-0.03 with this.
inline size_t shared_prefix(std::span<const int32_t> a, std::span<const int32_t> b) {
    constexpr size_t kBlock = 256;
    const size_t lim = std::min(a.size(), b.size());
    size_t m = 0;
    while (m + kBlock <= lim && std::memcmp(a.data() + m, b.data() + m, kBlock * sizeof(int32_t)) == 0) m += kBlock;
    while (m < lim && a[m] == b[m]) ++m;
    return m;
}

// Copy drafts: the text so far (prompt and written tokens) and, per 3-gram, where it ended before. find() takes the
// latest earlier place whose tokens before it match the end of the text the furthest back (up to kMaxMatch); the
// tokens that followed it are the proposal (where they reach the end of the text, they go on with the period of the
// repeat).
class CopyIndex {
public:
    static constexpr int kGram = 3;        // a match is at least the last 3 tokens
    static constexpr int kMaxMatch = 64;   // matches are compared this far back
    static constexpr int kTries = 256;     // earlier places looked at, newest first

    // Empty, its memory kept (the table's entries of the old generation read as empty).
    void clear() {
        seq_.clear(), prev_.clear();
        used_ = 0;
        if (++gen_ == 0) {   // after 2^32 clears: the old generations' marks could come back
            for (Entry& e : table_) e.gen = 0;
            gen_ = 1;
        }
    }
    void push(int32_t t) {
        const int32_t i = static_cast<int32_t>(seq_.size());
        seq_.push_back(t);
        int32_t before = -1;
        if (i >= kGram - 1) {
            if ((used_ + 1) * 2 > table_.size()) grow((used_ + 1) * 2);
            const uint64_t k = key(i);
            Entry& e = entry(k);
            if (e.gen == gen_) before = e.at, e.at = i;   // at -1: undone by truncate, no earlier place
            else e = {k, i, gen_}, ++used_;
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

    // Levers 83-85 (copy_views.h): an index of the prompt's views, separate pieces each ended by kPieceEnd (no token
    // equals it, and the 3-gram key still holds it exactly: ids are below 2^18, a key's fields 20 bits). find_end_of
    // takes this index's latest place whose tokens before it match the end of `text` (a slot's text so far) the
    // furthest back, as find() does in the text itself; propose_piece writes up to k of the tokens after it, never past
    // its piece's end, and returns how many.
    static constexpr int32_t kPieceEnd = 1 << 18;
    Match find_end_of(const CopyIndex& text) const {
        Match m;
        const int n = text.size();
        if (n < kGram || table_.empty()) return m;
        const Entry& e = table_[place(text.key(n - 1))];
        if (e.gen != gen_) return m;
        int tries = kTries;
        for (int j = e.at; j >= 0 && tries > 0; j = prev_[static_cast<size_t>(j)], --tries) {
            int L = kGram;
            while (L < kMaxMatch && j - L >= 0 && seq_[static_cast<size_t>(j - L)] == text.seq_[static_cast<size_t>(n - 1 - L)]) ++L;
            if (L > m.length) m.length = L, m.end = j;
            if (L >= kMaxMatch) break;
        }
        return m;
    }
    int propose_piece(const Match& m, int k, int32_t* out) const {
        int q = 0;
        for (size_t idx = static_cast<size_t>(m.end) + 1; q < k && idx < seq_.size() && seq_[idx] != kPieceEnd; ++idx) out[q++] = seq_[idx];
        return q;
    }

    int size() const { return static_cast<int>(seq_.size()); }

    // Lever 75 (copy_corpus.h): room for `tokens` pushes after a clear() without a reallocation or a rehash, and the
    // bytes the index holds (its capacity).
    void reserve(size_t tokens) {
        seq_.reserve(tokens), prev_.reserve(tokens);
        if ((tokens + 1) * 2 > table_.size()) grow((tokens + 1) * 2);
    }
    size_t bytes() const { return (seq_.capacity() + prev_.capacity()) * sizeof(int32_t) + table_.capacity() * sizeof(Entry); }

    // Back to its first n tokens, as if only those had been pushed: from the end back, each 3-gram's key points again at
    // the place before it (prev_), or goes where there was none (a later push of the key was undone first, so the key
    // points at this place).
    void truncate(int n) {
        for (int i = size() - 1; i >= std::max(n, 0); --i) {
            if (i >= kGram - 1) entry(key(i)).at = prev_[static_cast<size_t>(i)];
            seq_.pop_back(), prev_.pop_back();
        }
    }

    // A new request's prompt (each id through as_token): the index keeps the tokens it holds that the prompt starts with
    // and takes the rest, the same index as pushing the whole prompt into an empty one. When most of what it holds is
    // past that shared part (another conversation's), it is cleared instead (fewer steps than undoing each). Returns how
    // many tokens it kept.
    template <class AsToken>
    int start(std::span<const int32_t> ids, AsToken&& as_token) {
        const size_t lim = std::min(seq_.size(), ids.size());
        // the raw ids first (memcmp blocks); a picture row's key differs from the [IMG] the index holds, so from the first
        // difference the ids go through as_token
        size_t m = shared_prefix(std::span<const int32_t>(seq_.data(), lim), ids.first(lim));
        while (m < lim && seq_[m] == as_token(ids[m])) ++m;
        const int keep = static_cast<int>(m);
        if (size() - keep > keep) clear();
        else truncate(keep);
        const int kept = size();
        if (ids.size() * 2 > table_.size()) grow(ids.size() * 2);   // no rehash while the prompt goes in
        for (size_t k = seq_.size(); k < ids.size(); ++k) push(as_token(ids[k]));
        return kept;
    }

    // Tests: the same text, places and keys with a place (lever 88's incremental index against one built anew).
    bool same_as(const CopyIndex& o) const {
        if (seq_ != o.seq_ || prev_ != o.prev_) return false;
        size_t a = 0, b = 0;
        for (const Entry& e : table_)
            if (e.gen == gen_ && e.at >= 0) {
                ++a;
                const Entry& f = o.table_[o.place(e.key)];
                if (f.gen != o.gen_ || f.at != e.at) return false;
            }
        for (const Entry& f : o.table_) b += f.gen == o.gen_ && f.at >= 0;
        return a == b;
    }

private:
    uint64_t key(int32_t i) const {   // token ids are below 2^18 (Nano's vocabulary): the key holds all three exactly
        return (static_cast<uint64_t>(static_cast<uint32_t>(seq_[static_cast<size_t>(i - 2)])) << 40) ^
               (static_cast<uint64_t>(static_cast<uint32_t>(seq_[static_cast<size_t>(i - 1)])) << 20) ^ static_cast<uint32_t>(seq_[static_cast<size_t>(i)]);
    }
    // Each 3-gram's latest place: open addressing with linear probing over a power-of-two table at most half full. An
    // entry is there while its gen is the index's (clear() starts a new generation); at -1: a key whose places were all
    // undone (truncate), read as absent. std::unordered_map (a node per key) took 35-130 ns a token at 14K-128K tokens
    // and up to 45 more to free its nodes at the request's end; this table 6-30, and clear() frees nothing.
    struct Entry {
        uint64_t key = 0;
        int32_t at = -1;
        uint32_t gen = 0;
    };
    size_t place(uint64_t k) const {   // the key's entry, or the empty one where it goes (the table is never empty here)
        const size_t mask = table_.size() - 1;
        size_t i = static_cast<size_t>((k * 0x9E3779B97F4A7C15ull) >> shift_);
        while (table_[i].gen == gen_ && table_[i].key != k) i = (i + 1) & mask;
        return i;
    }
    Entry& entry(uint64_t k) { return table_[place(k)]; }
    void grow(size_t want) {   // at least `want` entries; the keys without a place are left behind
        size_t cap = std::max<size_t>(table_.size(), 1024);
        while (cap < want) cap *= 2;
        std::vector<Entry> old(cap);
        old.swap(table_);
        shift_ = 64 - std::countr_zero(cap);
        used_ = 0;
        for (const Entry& e : old)
            if (e.gen == gen_ && e.at >= 0) entry(e.key) = e, ++used_;
    }
    std::vector<int32_t> seq_, prev_;
    std::vector<Entry> table_;
    size_t used_ = 0;   // entries of this generation, those without a place counted
    uint32_t gen_ = 1;
    int shift_ = 54;   // 64 - log2 of the table size
};

}  // namespace fp4::nano
