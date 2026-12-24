// copy_views.h - the copy drafts' views of the prompt (levers 83-85, README "Copy views"): the prompt's text in the
// forms a reply writes it in when it is not the form the prompt shows. A read tool shows a file with line numbers, the
// reply writes it without (85); a tool call's arguments carry it as a JSON string, with \n, \" and \\ (83); a patch
// carries its lines behind ' ', '-' or '+' (84). Copied from the prompt as it stands, such a reply breaks at every
// line; the engine (engine.cpp copy_propose) also looks for the reply's last tokens in these views. They are text
// tokenized anew (escaped text tokenizes differently from plain text: the separator fuses with what follows), and they
// change drafts only: every draft is checked against the token the model chooses. Host only (tests/nano/views_test.cpp).
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "src/nano/copy_corpus.h"
#include "src/nano/copy_index.h"
#include "src/text/tokenizer.h"

namespace fp4::nano {

// Which views: NIBBLER_NANO_COPY_VIEWS unset or empty all, "0" none, else letters: n line numbers (85), j JSON (83),
// d diff prefixes (84).
inline constexpr unsigned kViewNumbers = 1, kViewJson = 2, kViewDiff = 4, kViewsAll = 7;
inline unsigned copy_views_from_env() {
    const char* v = std::getenv("NIBBLER_NANO_COPY_VIEWS");
    if (!v || !*v) return kViewsAll;
    unsigned w = 0;
    for (const char* p = v; *p; ++p) w |= *p == 'n' ? kViewNumbers : *p == 'j' ? kViewJson : *p == 'd' ? kViewDiff : 0u;
    return w;
}

// The views by kind, each an index of its own (a slot's kViewKinds CopyIndex): within a line the forms hold the same
// tokens, so in one index the newer form would win every tie and break at the line's end where the reply takes the
// other (pick_copy settles ties by the form the reply is in).
inline constexpr int kViewKinds = 3;   // 0 line numbers off, 1 JSON strings, 2 patch lines
using ViewTokens = std::array<std::vector<int32_t>, kViewKinds>;

namespace views {

// A read tool's line-number prefix: optional spaces, 1-9 digits, then a tab (cat -n, nl -ba), "→" (U+2192), ":" or
// "|" (" |" too), one space after ":" and "|" belonging to it ("     1\t", "     1→", "1: ", "   1 | ", "00001| ").
// sep 0: none.
struct NumberPrefix {
    int64_t number = 0;
    int sep = 0;
    size_t length = 0;
};
inline NumberPrefix number_prefix(std::string_view line) {
    NumberPrefix p;
    size_t i = 0;
    const size_t n = line.size();
    while (i < n && i < 16 && line[i] == ' ') ++i;
    const size_t d0 = i;
    int64_t v = 0;
    while (i < n && line[i] >= '0' && line[i] <= '9' && i - d0 < 9) v = v * 10 + (line[i++] - '0');
    if (i == d0 || (i < n && line[i] >= '0' && line[i] <= '9')) return p;
    if (i + 1 < n && line[i] == ' ' && line[i + 1] == '|') ++i;
    if (i >= n) return p;
    int sep = 0;
    if (line[i] == '\t') sep = 1, i += 1;
    else if (line.substr(i, 3) == "\xE2\x86\x92") sep = 2, i += 3;
    else if (line[i] == ':') sep = 3, i += 1;
    else if (line[i] == '|') sep = 4, i += 1;
    else return p;
    if ((sep == 3 || sep == 4) && i < n && line[i] == ' ') ++i;
    p.number = v, p.sep = sep, p.length = i;
    return p;
}

// Lever 85: `text` with the prefixes of every run of at least two lines numbered n, n + 1, .. with one separator
// taken off (a gap or another separator ends a run; grep -n's scattered lines are no file); the other lines as they
// are. False (out untouched): no such run.
inline bool strip_numbers(std::string_view text, std::string& out) {
    struct Line {
        size_t begin, end;
        NumberPrefix p;
    };
    std::vector<Line> lines;
    for (size_t pos = 0; pos < text.size();) {
        const size_t nl = text.find('\n', pos);
        const size_t end = nl == std::string_view::npos ? text.size() : nl + 1;
        lines.push_back({pos, end, number_prefix(text.substr(pos, end - pos))});
        pos = end;
    }
    // a line keeps its prefix unless its run (same separator, consecutive numbers) has two lines or more
    std::vector<uint8_t> strip(lines.size(), 0);
    bool any = false;
    for (size_t a = 0; a < lines.size();) {
        if (lines[a].p.sep == 0) {
            ++a;
            continue;
        }
        size_t b = a + 1;
        while (b < lines.size() && lines[b].p.sep == lines[a].p.sep && lines[b].p.number == lines[b - 1].p.number + 1) ++b;
        if (b - a >= 2) {
            for (size_t k = a; k < b; ++k) strip[k] = 1;
            any = true;
        }
        a = b;
    }
    if (!any) return false;
    out.clear();
    out.reserve(text.size());
    for (size_t k = 0; k < lines.size(); ++k)
        out.append(text.substr(lines[k].begin + (strip[k] ? lines[k].p.length : 0),
                               lines[k].end - lines[k].begin - (strip[k] ? lines[k].p.length : 0)));
    return true;
}

// Lever 83: `text` as the inside of a JSON string, as JSON writers escape it (", \ and the control characters; "/"
// and non-ASCII as they are).
inline void json_escape(std::string_view text, std::string& out) {
    out.reserve(out.size() + text.size() + text.size() / 8);
    for (const char ch : text) {
        const auto c = static_cast<unsigned char>(ch);
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            default:
                if (c < 0x20) {
                    char u[8];
                    std::snprintf(u, sizeof u, "\\u%04x", c);
                    out += u;
                } else {
                    out += ch;
                }
        }
    }
}

// Lever 84: `text` with c before every line (a patch's context ' ', removed '-' or added '+' lines).
inline void prefix_lines(std::string_view text, char c, std::string& out) {
    out.reserve(out.size() + text.size() + text.size() / 16);
    bool start = true;
    for (const char ch : text) {
        if (start) out += c;
        out += ch;
        start = ch == '\n';
    }
}

// A prompt that may get a patch for an answer: a patch format named (Codex's apply_patch, *** Begin Patch), a unified
// diff's hunk header, or the words. The diff views cost three more views of the text, so only then.
inline bool diff_hint(std::string_view t) {
    return t.find("*** Begin Patch") != std::string_view::npos || t.find("apply_patch") != std::string_view::npos ||
           t.find("\n@@ -") != std::string_view::npos || t.starts_with("@@ -") || t.find("nified diff") != std::string_view::npos;
}

inline uint64_t hash_ids(std::span<const int32_t> ids) {   // FNV-1a over the ids
    uint64_t h = 1469598103934665603ull;
    for (const int32_t t : ids) h = (h ^ static_cast<uint32_t>(t)) * 1099511628211ull;
    return h;
}

}  // namespace views

// A piece's views as made before (a conversation's turns repeat their earlier pieces), by the hash of its ids: whether
// it holds a diff hint, and its views for the flags they were made with. The least recently used go first beyond
// max_tokens. Any thread (a mutex); a hash collision gives wrong drafts only.
class ViewCache {
public:
    explicit ViewCache(size_t max_tokens) : max_(max_tokens) {}
    struct Piece {
        bool hint = false;
        unsigned flags = ~0u;   // the views' flags (which | diff << 3 | tools << 4); ~0: none made
        ViewTokens views;
    };
    bool get(uint64_t key, Piece& out) {
        std::lock_guard lock(mu_);
        auto it = map_.find(key);
        if (it == map_.end()) return false;
        it->second.used = ++clock_;
        out = it->second.piece;
        return true;
    }
    void put(uint64_t key, const Piece& p) {
        size_t n = 1;   // a piece without views counts one
        for (const auto& v : p.views) n += v.size();
        std::lock_guard lock(mu_);
        Entry& e = map_[key];
        total_ += n - e.n;
        e.piece = p, e.n = n, e.used = ++clock_;
        if (total_ <= max_) return;
        // down to three quarters, oldest first (one sort per eviction round, not per insert)
        std::vector<std::pair<uint64_t, uint64_t>> by_age;
        by_age.reserve(map_.size());
        for (const auto& [k, x] : map_) by_age.emplace_back(x.used, k);
        std::sort(by_age.begin(), by_age.end());
        for (const auto& [used, k] : by_age) {
            if (total_ <= max_ / 4 * 3 || k == key) break;
            auto it = map_.find(k);
            total_ -= it->second.n;
            map_.erase(it);
        }
    }
    size_t tokens() const {
        std::lock_guard lock(mu_);
        return total_;
    }

private:
    struct Entry {
        Piece piece;
        size_t n = 0;
        uint64_t used = 0;
    };
    mutable std::mutex mu_;
    std::unordered_map<uint64_t, Entry> map_;
    size_t total_ = 0, max_;
    uint64_t clock_ = 0;
};

// What build_copy_views made (the trace).
struct ViewStats {
    int pieces = 0;      // text pieces with a view
    int numbered = 0;    // of them with line numbers taken off
    int cached = 0;      // of them taken from the cache
    bool diff = false;   // the diff views were made (views::diff_hint)
    size_t tokens = 0;   // view tokens kept, all kinds (separators counted)
};

// The views of a prompt (`which`: kView*) as tokens by kind, each view ended by CopyIndex::kPieceEnd, in prompt order,
// at most `cap` tokens a kind (the newest pieces kept: a reply copies mostly what it read last). The prompt's text
// pieces are the base tokens between two control tokens, each tokenized as a whole as src/chat's encoder does; the
// tool list, the settings, a call's name and its arguments (already JSON) get no view. Per piece: the text with its
// line numbers taken off (85: when it has some; the base of the others), that as a JSON string (83: when it has a line
// break), and with the diff hint (anywhere in the prompt) its lines behind '+', '-' and ' ' (84; ' ', the most common,
// newest, so it wins ties among them), as JSON strings when the request offers tools (Mistral's calls carry a patch in
// their JSON arguments), else plain (a ```diff answer). `cache`: pieces seen before are not decoded nor tokenized again.
inline void build_copy_views(const text::Tokenizer& tok, std::span<const int32_t> ids, unsigned which, size_t cap, ViewTokens& out,
                             ViewStats* stats = nullptr, ViewCache* cache = nullptr) {
    namespace tk = text::tekken;
    for (auto& v : out) v.clear();
    ViewStats st;
    if (which == 0 || cap == 0) {
        if (stats) *stats = st;
        return;
    }
    struct Piece {
        size_t begin, end;
        bool text, held;
        uint64_t key;
        ViewCache::Piece c;
        std::string s;   // decoded (when not held)
    };
    std::vector<Piece> pieces;
    bool tools = false;
    int32_t opener = tk::kBos;
    for (size_t i = 0; i < ids.size();) {
        if (ids[i] < tk::kSpecialCount) {
            tools = tools || ids[i] == tk::kTools;
            opener = ids[i++];
            continue;
        }
        size_t e = i;
        while (e < ids.size() && ids[e] >= tk::kSpecialCount) ++e;
        Piece p;
        p.begin = i, p.end = e;
        p.text = opener != tk::kTools && opener != tk::kSettings && opener != tk::kToolCalls && opener != tk::kArgs && opener != tk::kCallId;
        p.key = views::hash_ids(ids.subspan(i, e - i));
        p.held = cache && cache->get(p.key, p.c);
        if (!p.held) {
            tok.decode(ids.subspan(i, e - i), p.s);
            p.c.hint = views::diff_hint(p.s);
        }
        st.diff = st.diff || ((which & kViewDiff) && p.c.hint);
        pieces.push_back(std::move(p));
        i = e;
    }
    const unsigned flags = which | (st.diff ? 8u : 0u) | (tools ? 16u : 0u);
    std::array<size_t, kViewKinds> total{};
    std::string stripped, view, pre;
    size_t first = pieces.size();   // the oldest piece within the cap
    for (size_t k = pieces.size(); k-- > 0;) {
        Piece& p = pieces[k];
        if (!p.text) continue;
        const bool reused = p.held && p.c.flags == flags;
        if (!reused) {
            if (p.held) tok.decode(ids.subspan(p.begin, p.end - p.begin), p.s);
            ViewTokens& pv = p.c.views;
            for (auto& v : pv) v.clear();
            const auto add = [&](int kind, std::string_view v) {
                tok.encode(v, pv[static_cast<size_t>(kind)]);
                pv[static_cast<size_t>(kind)].push_back(CopyIndex::kPieceEnd);
            };
            const bool numbered = (which & kViewNumbers) && views::strip_numbers(p.s, stripped);
            const std::string_view base = numbered ? std::string_view(stripped) : std::string_view(p.s);
            if (numbered) add(0, base);
            if (base.find('\n') != std::string_view::npos) {
                if (which & kViewJson) {
                    view.clear();
                    views::json_escape(base, view);
                    add(1, view);
                }
                if (st.diff)
                    for (const char c : {'+', '-', ' '}) {
                        pre.clear();
                        views::prefix_lines(base, c, pre);
                        if (tools) {
                            view.clear();
                            views::json_escape(pre, view);
                            add(2, view);
                        } else {
                            add(2, pre);
                        }
                    }
            }
            p.c.flags = flags;
            if (cache) cache->put(p.key, p.c);
        }
        bool any = false;
        for (int kind = 0; kind < kViewKinds; ++kind) {
            total[static_cast<size_t>(kind)] += p.c.views[static_cast<size_t>(kind)].size();
            any = any || !p.c.views[static_cast<size_t>(kind)].empty();
        }
        if (!any) continue;
        st.numbered += !p.c.views[0].empty();
        st.cached += reused;
        ++st.pieces;
        first = k;
        if (*std::max_element(total.begin(), total.end()) >= cap) break;
    }
    // non-text pieces and the ones not looked at above still go into the cache with their hint (the next turn's
    // diff check reads them from there)
    if (cache)
        for (size_t k = 0; k < pieces.size(); ++k)
            if (!pieces[k].held && (!pieces[k].text || k < first)) cache->put(pieces[k].key, pieces[k].c);
    for (int kind = 0; kind < kViewKinds; ++kind) {
        std::vector<int32_t>& v = out[static_cast<size_t>(kind)];
        v.reserve(total[static_cast<size_t>(kind)]);
        for (size_t k = first; k < pieces.size(); ++k)
            if (pieces[k].text) v.insert(v.end(), pieces[k].c.views[static_cast<size_t>(kind)].begin(), pieces[k].c.views[static_cast<size_t>(kind)].end());
        if (v.size() > cap) v.erase(v.begin(), v.begin() + static_cast<ptrdiff_t>(v.size() - cap));
        st.tokens += v.size();
    }
    if (stats) *stats = st;
}

// Where a copy proposal comes from (levers 83-85): source -1 none, 0 the slot's own text (CopyIndex::find), 1 + kind
// a view (find_end_of), kCorpusSource the copy corpus shared across requests (lever 75, copy_corpus.h; matches from
// CopyCorpus::kMinMatch on). The longest match wins. A tie goes to `form`, the source that last won a contested lookup
// (both matched, one further back): within a line the forms hold the same tokens and tie, at the line's end only the
// one the reply is written in goes on; a strict win where only one source matched tells nothing about the form. Else
// the first by source (the corpus last: it holds the slot's own earlier turns too, and its own text is surer).
inline constexpr int kCorpusSource = 1 + kViewKinds;
inline constexpr int kCopySourceCount = kCorpusSource + 1;
struct CopyPick {
    int source = -1;
    CopyIndex::Match match;
    int half = -1;   // kCorpusSource: the corpus half it came from (CopyCorpus::Match)
};
inline CopyPick pick_copy(const CopyIndex& text, std::span<const CopyIndex> views, int& form, const CopyCorpus* corpus = nullptr,
                          int corpus_min = CopyCorpus::kMinMatch) {
    std::array<CopyIndex::Match, kCopySourceCount> m{};
    m[0] = text.find();
    for (size_t k = 0; k < views.size() && k < kViewKinds; ++k)
        if (views[k].size() > 0) m[k + 1] = views[k].find_end_of(text);
    CopyCorpus::Match cm;
    if (corpus) cm = corpus->find_end_of(text, corpus_min), m[kCorpusSource] = cm.m;
    int best = -1, second = 0;
    for (int s = 0; s < kCopySourceCount; ++s) {
        const int L = m[static_cast<size_t>(s)].length;
        if (L < CopyIndex::kGram) continue;
        if (best < 0 || L > m[static_cast<size_t>(best)].length) {
            if (best >= 0) second = m[static_cast<size_t>(best)].length;
            best = s;
        } else {
            second = std::max(second, L);
        }
    }
    CopyPick p;
    if (best < 0) return p;
    const int L = m[static_cast<size_t>(best)].length;
    if (second == L) {
        if (m[static_cast<size_t>(form)].length == L) best = form;
    } else if (second >= CopyIndex::kGram) {
        form = best;
    }
    p.source = best, p.match = m[static_cast<size_t>(best)];
    if (best == kCorpusSource) p.half = cm.half;
    return p;
}

}  // namespace fp4::nano
