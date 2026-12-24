// copy_corpus.h - the copy drafts' source shared across requests (lever 75, the Qwen engine's lever 12; README "Copy
// corpus"; an option, off by default: --copy-corpus <MiB>): what earlier requests wrote, each behind the tail of the
// prompt it answered, one more source for every slot's copy lookup (pick_copy). A retry, the same agent task sent
// again, a file another request already wrote copy text that only an earlier request has seen. A request whose text
// goes on like another's is faster, so this is a timing side channel between users: requests with a cache_salt neither
// add nor read (engine.cpp). Host only, the launch thread alone (tests/nano/corpus_test.cpp checks it on the CPU).
#pragma once

#include <algorithm>
#include <cstdint>
#include <span>
#include <utility>

#include "src/nano/copy_index.h"

namespace fp4::nano {

class CopyCorpus {
public:
    // A corpus match proposes only from this many tokens on: a short match of common code in another request's text
    // rarely goes on as this one does, and it would displace the slot's own shorter but surer proposal (the Qwen
    // engine's kCorpusMinMatch; nano_corpus_test's control replay).
    static constexpr int kMinMatch = 12;
    // A piece's prompt part: what the request read new (past its cached part), at least the last kMaxMatch tokens (a
    // retry's first window matches the prompt's end), at most kPromptMax (prompts are long, replies are what the
    // others copy; an index token costs about 40 bytes here against the Qwen ring's 16).
    static constexpr int kPromptMax = 2048;

    // Two halves, each a CopyIndex reserved once (a table of E entries, at most E / 2 - 1 tokens: the index stays at
    // most half full, so no push rehashes); E the largest power of two whose two halves fit in `bytes` (16 bytes an
    // entry, 8 a token: about 40 bytes a token), at least 4,096. New pieces go into the newer half; when it has no room
    // the older one is emptied (CopyIndex::clear, no work) and the halves change roles, so the corpus holds the newest
    // one to two halves of text and never stops to rebuild.
    explicit CopyCorpus(int64_t bytes) {
        int bits = 12;
        while (bits < 28 && 2 * (int64_t{1} << (bits + 1)) * 20 <= bytes) ++bits;
        half_tokens_ = (size_t{1} << bits) / 2 - 1;
        for (CopyIndex& h : halves_) h.reserve(half_tokens_);
    }

    // One piece (a request's prompt tail and reply): a match never runs across its start, a proposal never past its
    // end (each piece ends with CopyIndex::kPieceEnd). A piece larger than a half keeps its tail (what a later request
    // copies next).
    void add(std::span<const int32_t> tokens) {
        if (tokens.size() + 1 > half_tokens_) tokens = tokens.last(half_tokens_ - 1);
        if (tokens.empty()) return;
        if (static_cast<size_t>(halves_[newer_].size()) + tokens.size() + 1 > half_tokens_) {
            newer_ ^= 1;
            halves_[newer_].clear();
            ++turns_;
        }
        CopyIndex& h = halves_[newer_];
        for (const int32_t t : tokens) h.push(t);
        h.push(CopyIndex::kPieceEnd);
        added_ += static_cast<int64_t>(tokens.size());
    }

    // The place whose tokens before it match the end of `text` (a slot's text so far) the furthest back, of the two
    // halves (CopyIndex::find_end_of, the newer on a tie); length 0 when shorter than min_match (tests try others).
    struct Match {
        CopyIndex::Match m;
        int half = -1;
    };
    Match find_end_of(const CopyIndex& text, int min_match = kMinMatch) const {
        Match r;
        for (const int h : {newer_, newer_ ^ 1}) {
            const CopyIndex::Match m = halves_[h].find_end_of(text);
            if (m.length > r.m.length) r.m = m, r.half = h;
        }
        if (r.m.length < min_match) r = Match{};
        return r;
    }
    // Up to k of the tokens after the match, never past its piece's end; how many.
    int propose(const Match& m, int k, int32_t* out) const {
        return m.half < 0 ? 0 : halves_[m.half].propose_piece(m.m, k, out);
    }

    size_t capacity() const { return 2 * half_tokens_; }   // tokens the two halves hold at most (separators counted)
    size_t tokens() const { return static_cast<size_t>(halves_[0].size() + halves_[1].size()); }
    size_t bytes() const { return halves_[0].bytes() + halves_[1].bytes(); }
    int64_t added() const { return added_; }   // tokens added since the start
    int64_t turns() const { return turns_; }   // times the older half was emptied

private:
    CopyIndex halves_[2];
    int newer_ = 0;
    size_t half_tokens_ = 0;
    int64_t added_ = 0, turns_ = 0;
};

}  // namespace fp4::nano
