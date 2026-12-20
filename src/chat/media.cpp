// media.cpp - expand_media (media.h): the pads of images and videos widened to their rows, and every token offset of
// the prompt moved with them. Qwen4's layout, kept for the server's vision path: the Mistral encoder refuses images
// (Prompt::media stays empty) and tekken has no <|image_pad|>, so this refuses any media until Mistral's image layout
// ([IMG] per patch, [IMG_BREAK] per row, [IMG_END]) is a task of its own.
#include "src/chat/media.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace fp4::chat {

namespace {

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
    const TokenId image_pad = tok.special_id("<|image_pad|>"), video_pad = tok.special_id("<|video_pad|>");
    const TokenId vision_start = tok.special_id("<|vision_start|>"), vision_end = tok.special_id("<|vision_end|>");
    if (image_pad < 0 || video_pad < 0 || vision_start < 0 || vision_end < 0)
        return fail(error, "expand_media: the tokenizer has no vision tokens");

    // Each part's replacement, checked before anything of the prompt changes.
    std::vector<TokenId> repl;                 // all replacements, one after the other
    std::vector<size_t> repl_end(p.media.size());
    std::vector<MediaSpan> local;              // cells relative to the part's replacement, fixed below
    std::string text;
    int64_t total = static_cast<int64_t>(p.ids.size());
    uint32_t prev_pad = 0;
    for (size_t k = 0; k < p.media.size(); ++k) {
        const Media& m = p.media[k];
        const MediaShape& s = shapes[k];
        const bool image = m.kind == MediaKind::image;
        const TokenId pad = image ? image_pad : video_pad;
        const std::string at = "media part " + std::to_string(k) + " (message " + std::to_string(m.message) +
                               ", part " + std::to_string(m.part) + ")";
        // The encoder's marker is <|vision_start|> pad <|vision_end|>; a widened one no longer looks like that.
        if (m.token == 0 || m.token + 1 >= p.ids.size() || p.ids[m.token] != pad || p.ids[m.token - 1] != vision_start ||
            p.ids[m.token + 1] != vision_end || (k > 0 && m.token <= prev_pad))
            return fail(error, "expand_media: " + at + " does not name its pad token (the prompt was widened already?)");
        prev_pad = m.token;
        const int64_t rows = int64_t{s.gh} * s.gw;
        if (s.gh < 1 || s.gw < 1 || rows > kMaxRowsPerSpan)
            return fail(error, "expand_media: " + at + " has a grid of " + std::to_string(s.gh) + " x " +
                                   std::to_string(s.gw) + " rows");
        const size_t begin = repl.size();
        if (image) {
            if (s.groups != 1) return fail(error, "expand_media: " + at + " is an image with " + std::to_string(s.groups) + " groups");
            local.push_back({0, s.gh, s.gw, static_cast<uint32_t>(k), 0});
            repl.insert(repl.end(), static_cast<size_t>(rows), image_pad);
        } else {
            if (s.groups < 1 || static_cast<size_t>(s.groups) != s.stamps.size())
                return fail(error, "expand_media: " + at + " is a video of " + std::to_string(s.groups) + " groups with " +
                                       std::to_string(s.stamps.size()) + " timestamps");
            if (rows * s.groups > kMaxRowsPerSpan)
                return fail(error, "expand_media: " + at + " has " + std::to_string(rows * s.groups) + " rows");
            // The processor's replacement string, tokenized whole with special tokens read (PQ:171-201, 591-617).
            text.clear();
            for (int32_t g = 0; g < s.groups; ++g) {
                text += s.stamps[static_cast<size_t>(g)];
                text += "<|vision_start|>";
                for (int64_t r = 0; r < rows; ++r) text += "<|video_pad|>";
                text += "<|vision_end|>";
            }
            tok.encode_with_special(text, repl);
            // Find each group's run again: a timestamp that tokenized to a control token would break the layout.
            size_t i = begin;
            for (int32_t g = 0; g < s.groups; ++g) {
                while (i < repl.size() && repl[i] != vision_start) {
                    if (repl[i] == video_pad || repl[i] == image_pad || repl[i] == vision_end) {
                        repl.resize(begin);
                        return fail(error, "expand_media: " + at + ": the timestamp text of group " + std::to_string(g) +
                                               " holds vision tokens");
                    }
                    ++i;
                }
                if (i + static_cast<size_t>(rows) + 1 >= repl.size()) break;
                local.push_back({static_cast<uint32_t>(i + 1 - begin), s.gh, s.gw, static_cast<uint32_t>(k),
                                 static_cast<uint32_t>(g)});
                bool run = repl[i + static_cast<size_t>(rows) + 1] == vision_end;
                for (int64_t r = 0; r < rows && run; ++r) run = repl[i + 1 + static_cast<size_t>(r)] == video_pad;
                if (!run) break;
                i += static_cast<size_t>(rows) + 2;
            }
            if (i != repl.size() || local.size() < static_cast<size_t>(s.groups) ||
                local[local.size() - static_cast<size_t>(s.groups)].media != k) {
                return fail(error, "expand_media: " + at + ": the video's replacement did not tokenize to " +
                                       std::to_string(s.groups) + " groups of " + std::to_string(rows) + " pads");
            }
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
