// Byte-pair merging of one pre-split piece, tiktoken's rule: a piece that is a token is that token; otherwise start
// from single bytes and repeatedly join the adjacent pair whose joined bytes have the lowest rank (the leftmost such
// pair if the same bytes occur twice) until no adjacent pair joins to a token. Ids stand in for ranks (tekken: id =
// rank + 1000), so "rank" below is the id.
#include <algorithm>
#include <cstring>
#include <memory>

#include "src/text/hash.h"
#include "src/text/split.h"
#include "src/text/tokenizer.h"

namespace fp4::text {

namespace {

constexpr std::uint32_t kNone = 0xFFFFFFFFu;  // "these bytes are not a token": above every rank
constexpr std::size_t kShort = 64;            // pieces up to this many bytes merge on the stack, longer ones on a heap
constexpr std::uint32_t kArity = 4;           // children per heap node: 4 measured 1.3x to 2x faster than 2 on 1 MiB pieces

// Scratch for long pieces, kept per thread so that encoding allocates only when a piece is longer than any before.
struct LongScratch {
    std::vector<std::uint32_t> next, prev, pos;
    std::vector<std::uint64_t> heap;
};
thread_local LongScratch t_long;

// Pieces that are not one token cost a merge (about twenty table lookups); the same words come back again and again
// (identifiers in code, words in prose), so each thread keeps the last result per hash slot. Direct-mapped, fixed
// size, allocated on the thread's first merge.
constexpr std::size_t kCacheBytes = 32;    // longer pieces are not kept
constexpr std::size_t kCacheIds = 8;       // nor pieces of more tokens
constexpr std::size_t kCacheEntries = 8192;
struct CacheEntry {
    std::uint64_t hash;
    std::uint8_t len;    // 0 = empty
    std::uint8_t count;
    TokenId ids[kCacheIds];
    std::uint8_t bytes[kCacheBytes];
};
thread_local std::unique_ptr<CacheEntry[]> t_cache;

}  // namespace

TokenId Tokenizer::lookup(const std::uint8_t* p, std::size_t n) const {
    return lookup_hashed(p, n, detail::hash_bytes(p, n));
}

TokenId Tokenizer::lookup_hashed(const std::uint8_t* p, std::size_t n, std::uint64_t h) const {
    const auto tag = static_cast<std::uint32_t>(h);
    for (std::uint32_t i = static_cast<std::uint32_t>(h >> 32) & slot_mask_;; i = (i + 1) & slot_mask_) {
        const Slot s = slots_[i];
        if (s.info == 0) return -1;
        if (s.tag == tag && (s.info >> kIdBits) == n) {
            const std::uint32_t id = s.info & kIdMask;
            if (std::memcmp(blob_.data() + offset_[id], p, n) == 0) return static_cast<TokenId>(id);
        }
    }
}

void Tokenizer::encode_valid(const std::uint8_t* s, std::size_t n, std::vector<TokenId>& out) const {
    std::size_t p = 0;
    detail::Splitter split;
    while (p < n) {
        const std::size_t e = split.next(s, p, n);
        encode_piece(s + p, e - p, out);
        p = e;
    }
}

void Tokenizer::encode_piece(const std::uint8_t* p, std::size_t n, std::vector<TokenId>& out) const {
    if (n == 1) {
        out.push_back(byte_id_[p[0]]);
        return;
    }
    const std::uint64_t h = detail::hash_bytes(p, n);
    if (n <= max_len_) {
        const TokenId r = lookup_hashed(p, n, h);
        if (r >= 0) {
            out.push_back(r);
            return;
        }
    }
    if (n > kShort) {
        merge_long(p, n, out);
        return;
    }
    if (n > kCacheBytes) {
        merge_short(p, n, out);
        return;
    }
    if (!t_cache) t_cache = std::make_unique<CacheEntry[]>(kCacheEntries);
    CacheEntry& e = t_cache[(h >> 17) & (kCacheEntries - 1)];
    if (e.hash == h && e.len == n && std::memcmp(e.bytes, p, n) == 0) {
        out.insert(out.end(), e.ids, e.ids + e.count);
        return;
    }
    const std::size_t before = out.size();
    merge_short(p, n, out);
    const std::size_t count = out.size() - before;
    if (count <= kCacheIds) {
        e.hash = h;
        e.len = static_cast<std::uint8_t>(n);
        e.count = static_cast<std::uint8_t>(count);
        std::memcpy(e.ids, out.data() + before, count * sizeof(TokenId));
        std::memcpy(e.bytes, p, n);
    }
}

// tiktoken's own loop: parts as start offsets, the rank of each adjacent pair cached, a linear scan for the lowest.
void Tokenizer::merge_short(const std::uint8_t* p, std::size_t n, std::vector<TokenId>& out) const {
    std::uint32_t start[kShort + 1];  // start[i] = first byte of part i; start[count] = n
    std::uint32_t pair[kShort];       // pair[i] = rank of parts i and i + 1 joined, or kNone
    std::uint32_t part[kShort];       // part[i] = rank of part i
    const auto rank_of = [&](std::uint32_t a, std::uint32_t b) -> std::uint32_t {
        if (b - a > max_len_) return kNone;
        const TokenId r = lookup(p + a, b - a);
        return r < 0 ? kNone : static_cast<std::uint32_t>(r);
    };
    std::size_t count = n;
    for (std::size_t i = 0; i <= n; ++i) start[i] = static_cast<std::uint32_t>(i);
    for (std::size_t i = 0; i < n; ++i) part[i] = static_cast<std::uint32_t>(byte_id_[p[i]]);
    for (std::size_t i = 0; i + 1 < n; ++i) pair[i] = rank_of(start[i], start[i + 2]);
    while (count > 1) {
        std::uint32_t best = kNone;
        std::size_t at = 0;
        for (std::size_t i = 0; i + 1 < count; ++i) {
            if (pair[i] < best) {
                best = pair[i];
                at = i;
            }
        }
        if (best == kNone) break;
        // join parts at and at + 1
        part[at] = best;
        std::memmove(start + at + 1, start + at + 2, (count - at - 1) * sizeof(std::uint32_t));
        std::memmove(part + at + 1, part + at + 2, (count - at - 2) * sizeof(std::uint32_t));
        if (count >= at + 3) std::memmove(pair + at + 1, pair + at + 2, (count - at - 3) * sizeof(std::uint32_t));
        --count;
        if (at + 1 < count) pair[at] = rank_of(start[at], start[at + 2]);
        if (at > 0) pair[at - 1] = rank_of(start[at - 1], start[at + 1]);
    }
    for (std::size_t i = 0; i < count; ++i) out.push_back(static_cast<TokenId>(part[i]));
}

// The same rule in O(n log n) for long pieces (a run of 100,000 letters is one piece): parts in a linked list, the
// adjacent pairs in a min-heap ordered by (rank, start offset), which picks the same pair as the linear scan. Part i
// is the part that starts at byte i, so node index = start offset and ties go to the leftmost pair.
void Tokenizer::merge_long(const std::uint8_t* p, std::size_t n, std::vector<TokenId>& out) const {
    if (n >= kNone) {  // offsets are 32-bit; a single piece of 4 GiB is cut (not reachable through the server)
        merge_long(p, kNone - 1, out);
        encode_valid(p + (kNone - 1), n - (kNone - 1), out);
        return;
    }
    LongScratch& sc = t_long;
    sc.next.resize(n);
    sc.prev.resize(n);
    sc.heap.resize(n);
    sc.pos.resize(n);
    std::uint32_t* next = sc.next.data();
    std::uint32_t* prev = sc.prev.data();
    // heap entries are keys rank << 32 | node, so a comparison reads only the heap; rank kNone never enters it
    std::uint64_t* heap = sc.heap.data();
    std::uint32_t* pos = sc.pos.data();  // place of node i in the heap, kNone if not there
    const auto n32 = static_cast<std::uint32_t>(n);
    const auto end_of = [&](std::uint32_t i) { return next[i] == kNone ? n32 : next[i]; };
    const auto key_of = [&](std::uint32_t a) -> std::uint64_t {  // key of the pair (a, next[a]); kNone rank if none
        const std::uint32_t b = next[a];
        std::uint32_t r = kNone;
        if (b != kNone && end_of(b) - a <= max_len_) {
            const TokenId t = lookup(p + a, end_of(b) - a);
            if (t >= 0) r = static_cast<std::uint32_t>(t);
        }
        return static_cast<std::uint64_t>(r) << 32 | a;
    };
    std::uint32_t size = 0;
    const auto sift_up = [&](std::uint32_t at, std::uint64_t key) {
        while (at > 0) {
            const std::uint32_t up = (at - 1) / kArity;
            if (heap[up] <= key) break;
            heap[at] = heap[up];
            pos[static_cast<std::uint32_t>(heap[at])] = at;
            at = up;
        }
        heap[at] = key;
        pos[static_cast<std::uint32_t>(key)] = at;
    };
    const auto sift_down = [&](std::uint32_t at, std::uint64_t key) {
        for (;;) {
            const std::uint32_t first = kArity * at + 1;
            if (first >= size) break;
            const std::uint32_t last = std::min(first + kArity, size);
            std::uint32_t c = first;
            for (std::uint32_t k = first + 1; k < last; ++k)
                if (heap[k] < heap[c]) c = k;
            if (heap[c] >= key) break;
            heap[at] = heap[c];
            pos[static_cast<std::uint32_t>(heap[at])] = at;
            at = c;
        }
        heap[at] = key;
        pos[static_cast<std::uint32_t>(key)] = at;
    };
    // put a node's new key in place: move it, add it or drop it
    const auto set_key = [&](std::uint32_t node, std::uint64_t key) {
        const std::uint32_t at = pos[node];
        if ((key >> 32) == kNone) {
            if (at == kNone) return;
            pos[node] = kNone;
            const std::uint64_t last = heap[--size];
            if (at == size) return;
            if (last < heap[at]) sift_up(at, last);
            else sift_down(at, last);
        } else if (at == kNone) {
            sift_up(size++, key);
        } else if (key < heap[at]) {
            sift_up(at, key);
        } else {
            sift_down(at, key);
        }
    };

    for (std::uint32_t i = 0; i < n32; ++i) {
        next[i] = i + 1 < n32 ? i + 1 : kNone;
        prev[i] = i > 0 ? i - 1 : kNone;
        pos[i] = kNone;
    }
    for (std::uint32_t i = 0; i + 1 < n32; ++i) {
        const std::uint64_t key = key_of(i);
        if ((key >> 32) != kNone) heap[size++] = key;
    }
    for (std::uint32_t at = size / kArity + 1; at-- > 0;)
        if (at < size) sift_down(at, heap[at]);
    for (std::uint32_t at = 0; at < size; ++at) pos[static_cast<std::uint32_t>(heap[at])] = at;

    while (size > 0) {
        const auto i = static_cast<std::uint32_t>(heap[0]);
        const std::uint32_t j = next[i];
        // join i and j: j leaves the list and the heap; the pairs of i and of its left neighbour change
        set_key(j, static_cast<std::uint64_t>(kNone) << 32 | j);
        next[i] = next[j];
        if (next[j] != kNone) prev[next[j]] = i;
        set_key(i, key_of(i));
        if (prev[i] != kNone) set_key(prev[i], key_of(prev[i]));
    }
    for (std::uint32_t i = 0; i != kNone; i = next[i]) out.push_back(lookup(p + i, end_of(i) - i));

    // a very long piece must not pin its scratch for the life of the thread
    if (n > (1u << 20)) t_long = LongScratch{};
}

}  // namespace fp4::text
