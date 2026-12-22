// media.cpp - expand_media keeps Qwen4's marker layout; expand_mistral_media widens Nano's <pad> placeholders into
// still-image spans, including timestamped independent frames for video.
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

bool expand_mistral_media(Prompt& p, std::span<const MediaShape> shapes, const text::Tokenizer& tok,
                          std::vector<MediaSpan>& spans, std::string* error) {
    spans.clear();
    if (shapes.size() != p.media.size())
        return fail(error, "expand_mistral_media: " + std::to_string(shapes.size()) + " shapes for " +
                               std::to_string(p.media.size()) + " media parts");
    if (p.media.empty()) return true;

    const TokenId pad = text::tekken::kPad;
    const TokenId image = tok.special_id("[IMG]");
    const TokenId row_break = tok.special_id("[IMG_BREAK]");
    const TokenId image_end = tok.special_id("[IMG_END]");
    if (pad < 0 || image < 0 || row_break < 0 || image_end < 0)
        return fail(error, "expand_mistral_media: the tokenizer has no Mistral image tokens");

    std::vector<TokenId> replacement;
    std::vector<size_t> ends(p.media.size());
    std::vector<size_t> local_starts(p.media.size());
    std::vector<size_t> local_ends(p.media.size());
    std::vector<MediaSpan> local;
    std::vector<int64_t> delta(p.media.size());
    int64_t total = static_cast<int64_t>(p.ids.size());
    uint32_t previous = 0;
    for (size_t k = 0; k < p.media.size(); ++k) {
        const Media& m = p.media[k];
        const MediaShape& shape = shapes[k];
        const bool is_image = m.kind == MediaKind::image;
        const std::string at = std::string(is_image ? "image" : "video") + " part " + std::to_string(k) +
                               " (message " + std::to_string(m.message) + ")";
        if (is_image ? (shape.groups != 1 || !shape.stamps.empty())
                     : (shape.groups < 1 || shape.groups > 768 ||
                        static_cast<size_t>(shape.groups) != shape.stamps.size()))
            return fail(error, "expand_mistral_media: " + at + " has inconsistent frame groups");
        if (m.token >= p.ids.size() || p.ids[m.token] != pad || (k > 0 && m.token <= previous))
            return fail(error, "expand_mistral_media: " + at + " does not name its <pad> placeholder");
        previous = m.token;
        const int64_t rows = int64_t{shape.gh} * shape.gw;
        if (shape.gh < 1 || shape.gw < 1 || rows > kMaxRowsPerSpan)
            return fail(error, "expand_mistral_media: " + at + " has an invalid grid");
        if (!is_image && rows * shape.groups > kMaxRowsPerSpan)
            return fail(error, "expand_mistral_media: " + at + " has too many image rows");

        const size_t begin = replacement.size();
        local_starts[k] = local.size();
        if (is_image) {
            local.push_back({0, shape.gh, shape.gw, static_cast<uint32_t>(k), 0});
            for (int32_t y = 0; y < shape.gh; ++y) {
                replacement.insert(replacement.end(), static_cast<size_t>(shape.gw), image);
                if (y + 1 < shape.gh) replacement.push_back(row_break);
            }
            replacement.push_back(image_end);
        } else {
            for (int32_t group = 0; group < shape.groups; ++group) {
                std::vector<TokenId> timestamp;
                tok.encode_with_special(shape.stamps[static_cast<size_t>(group)], timestamp);
                for (TokenId id : timestamp) {
                    if (id == image || id == row_break || id == image_end || id == pad)
                        return fail(error, "expand_mistral_media: " + at + " has vision markers in timestamp text");
                }
                replacement.insert(replacement.end(), timestamp.begin(), timestamp.end());
                local.push_back({static_cast<uint32_t>(replacement.size() - begin), shape.gh, shape.gw,
                                 static_cast<uint32_t>(k), static_cast<uint32_t>(group)});
                for (int32_t y = 0; y < shape.gh; ++y) {
                    replacement.insert(replacement.end(), static_cast<size_t>(shape.gw), image);
                    if (y + 1 < shape.gh) {
                        replacement.push_back(row_break);
                    }
                }
                replacement.push_back(image_end);
            }
        }
        local_ends[k] = local.size();
        ends[k] = replacement.size();
        total += static_cast<int64_t>(replacement.size() - begin) - 1;
        if (total >= kMaxPromptTokens)
            return fail(error, "expand_mistral_media: the widened prompt has more than 2^31 tokens");
        delta[k] = total - static_cast<int64_t>(p.ids.size());
    }

    std::vector<TokenId> ids;
    ids.reserve(static_cast<size_t>(total));
    size_t from = 0, r0 = 0;
    for (size_t k = 0; k < p.media.size(); ++k) {
        const Media& m = p.media[k];
        ids.insert(ids.end(), p.ids.begin() + static_cast<std::ptrdiff_t>(from),
                   p.ids.begin() + static_cast<std::ptrdiff_t>(m.token));
        const uint32_t base = static_cast<uint32_t>(ids.size());
        ids.insert(ids.end(), replacement.begin() + static_cast<std::ptrdiff_t>(r0),
                   replacement.begin() + static_cast<std::ptrdiff_t>(ends[k]));
        for (size_t j = local_starts[k]; j < local_ends[k]; ++j) {
            local[j].cell += base;
            spans.push_back(local[j]);
        }
        from = m.token + 1;
        r0 = ends[k];
    }
    ids.insert(ids.end(), p.ids.begin() + static_cast<std::ptrdiff_t>(from), p.ids.end());

    const auto move = [&](uint32_t boundary) {
        const auto it = std::lower_bound(p.media.begin(), p.media.end(), boundary,
                                         [](const Media& media, uint32_t value) { return media.token < value; });
        const size_t n = static_cast<size_t>(it - p.media.begin());
        return n == 0 ? boundary : static_cast<uint32_t>(boundary + delta[n - 1]);
    };
    for (Segment& segment : p.segments) {
        segment.token_begin = move(segment.token_begin);
        segment.token_end = move(segment.token_end);
    }
    for (Turn& turn : p.turns) {
        turn.token_begin = move(turn.token_begin);
        turn.token_end = move(turn.token_end);
    }
    size_t first = 0;
    for (size_t k = 0; k < p.media.size(); ++k) {
        while (first < spans.size() && spans[first].media < k) ++first;
        p.media[k].token = spans[first].cell;
    }
    p.ids.swap(ids);
    return true;
}

}  // namespace fp4::chat
