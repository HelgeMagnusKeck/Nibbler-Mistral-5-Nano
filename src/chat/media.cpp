// media.cpp - expand_media (media.h): each picture's one [IMG] widened to mistral_common's image tokens (gw x [IMG]
// and [IMG_BREAK] per row of cells, [IMG_END] after the last row), and every token offset of the prompt moved with
// them. A span's rows are gh * gw; row j sits at token cell + (j / gw) * (gw + 1) + j % gw (the breaks between).
#include "src/chat/media.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace fp4::chat {

namespace {

namespace tk = text::tekken;
constexpr int64_t kMaxRowsPerSpan = int64_t{1} << 24;     // far above any grid src/media makes (16,384 rows)
constexpr int64_t kMaxPromptTokens = int64_t{1} << 31;    // token offsets are uint32_t

bool fail(std::string* error, std::string message) {
    if (error) *error = std::move(message);
    return false;
}

}  // namespace

bool expand_media(Prompt& p, std::span<const MediaShape> shapes, const text::Tokenizer& tok,
                  std::vector<MediaSpan>& spans, std::string* error) {
    spans.clear();
    if (shapes.size() != p.media.size())
        return fail(error, "expand_media: " + std::to_string(shapes.size()) + " shapes for " +
                               std::to_string(p.media.size()) + " media parts");
    if (p.media.empty()) return true;
    (void)tok;

    // Each part's replacement, checked before anything of the prompt changes.
    std::vector<TokenId> repl;                 // all replacements, one after the other
    std::vector<size_t> repl_end(p.media.size());
    std::vector<MediaSpan> local;              // cells relative to the part's replacement, fixed below
    int64_t total = static_cast<int64_t>(p.ids.size());
    uint32_t prev_pad = 0;
    for (size_t k = 0; k < p.media.size(); ++k) {
        const Media& m = p.media[k];
        const MediaShape& s = shapes[k];
        const std::string at = "media part " + std::to_string(k) + " (message " + std::to_string(m.message) +
                               ", part " + std::to_string(m.part) + ")";
        if (m.kind != MediaKind::image) return fail(error, "expand_media: " + at + " is a video (this model reads images only)");
        // The encoder writes one [IMG] per picture (two pictures side by side are two [IMG] in a row).
        if (m.token >= p.ids.size() || p.ids[m.token] != tk::kImg || (k > 0 && m.token <= prev_pad))
            return fail(error, "expand_media: " + at + " does not name its [IMG] token");
        prev_pad = m.token;
        const int64_t rows = int64_t{s.gh} * s.gw;
        if (s.gh < 1 || s.gw < 1 || rows > kMaxRowsPerSpan || s.groups != 1)
            return fail(error, "expand_media: " + at + " has a grid of " + std::to_string(s.gh) + " x " +
                                   std::to_string(s.gw) + " rows");
        // mistral_common's image tokens: per row of cells gw x [IMG] and [IMG_BREAK]; the last row ends in [IMG_END]
        const size_t begin = repl.size();
        local.push_back({0, s.gh, s.gw, static_cast<uint32_t>(k), 0});
        for (int32_t r = 0; r < s.gh; ++r) {
            repl.insert(repl.end(), static_cast<size_t>(s.gw), tk::kImg);
            repl.push_back(r + 1 < s.gh ? tk::kImgBreak : tk::kImgEnd);
        }
        repl_end[k] = repl.size();
        total += static_cast<int64_t>(repl.size() - begin) - 1;
        if (total >= kMaxPromptTokens) return fail(error, "expand_media: the widened prompt has more than 2^31 tokens");
    }

    // The new ids: the text between pads as it is, each pad replaced. delta[k] = tokens added by parts 0..k.
    std::vector<TokenId> ids;
    ids.reserve(static_cast<size_t>(total));
    std::vector<int64_t> delta(p.media.size());
    size_t from = 0, r0 = 0, li = 0;
    int64_t added = 0;
    for (size_t k = 0; k < p.media.size(); ++k) {
        Media& m = p.media[k];
        ids.insert(ids.end(), p.ids.begin() + static_cast<std::ptrdiff_t>(from),
                   p.ids.begin() + static_cast<std::ptrdiff_t>(m.token));
        const auto base = static_cast<uint32_t>(ids.size());
        ids.insert(ids.end(), repl.begin() + static_cast<std::ptrdiff_t>(r0), repl.begin() + static_cast<std::ptrdiff_t>(repl_end[k]));
        for (; li < local.size() && local[li].media == k; ++li) {
            MediaSpan sp = local[li];
            sp.cell += base;
            spans.push_back(sp);
        }
        added += static_cast<int64_t>(repl_end[k] - r0) - 1;
        delta[k] = added;
        from = m.token + 1;
        r0 = repl_end[k];
    }
    ids.insert(ids.end(), p.ids.begin() + static_cast<std::ptrdiff_t>(from), p.ids.end());

    // A boundary b (an index between tokens) moves by the tokens added at the pads before it: pads p < b.
    const auto move = [&](uint32_t b) {
        const auto it = std::lower_bound(p.media.begin(), p.media.end(), b,
                                         [](const Media& m, uint32_t x) { return m.token < x; });
        const size_t n = static_cast<size_t>(it - p.media.begin());
        return n == 0 ? b : static_cast<uint32_t>(b + delta[n - 1]);
    };
    for (Segment& s : p.segments) {
        s.token_begin = move(s.token_begin);
        s.token_end = move(s.token_end);
    }
    for (Turn& t : p.turns) {
        t.token_begin = move(t.token_begin);
        t.token_end = move(t.token_end);
    }
    // media[k].token last: move() reads the old pad indices.
    size_t first = 0;
    for (size_t k = 0; k < p.media.size(); ++k) {
        while (first < spans.size() && spans[first].media != k) ++first;
        p.media[k].token = spans[first].cell;
    }
    p.ids.swap(ids);
    return true;
}

}  // namespace fp4::chat
