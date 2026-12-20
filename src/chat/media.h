// media.h - images and videos in the prompt: the one pad the encoder writes per media part, widened to the
// picture's rows as the checkpoint's processor does it in token space (docs/spec/16-vision-in-the-model.md 2.2,
// processing_qwen4.py `_expand_pad_ids`). The server calls it once src/media knows every part's grid.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "src/chat/chat.h"
#include "src/text/tokenizer.h"

namespace fp4::chat {

// What the media side found for one Prompt::media entry, in the merged grid (one tower row per 2 x 2 patches).
struct MediaShape {
    int32_t groups = 1;                    // 1 for an image; a video's temporal groups (frame pairs)
    int32_t gh = 0, gw = 0;                // merged rows and columns of the image or of each group
    std::span<const std::string> stamps;   // a video: one timestamp text per group, "<0.5 seconds>"
};

// One run of pads after widening: an image, or one frame group of a video. Its tower rows are gh * gw, row j at
// merged cell (j / gw, j % gw) (S16 4.1).
struct MediaSpan {
    uint32_t cell = 0;     // index of the first pad in Prompt::ids
    int32_t gh = 0, gw = 0;
    uint32_t media = 0;    // index in Prompt::media
    uint32_t group = 0;    // the frame group of a video; 0 for an image
};

// Widens every pad of `prompt` (as Encoder::encode left it: one pad per Prompt::media entry), with `shapes[k]` for
// `prompt.media[k]`:
// - an image's pad becomes gh * gw image pads;
// - a video's pad becomes, per group, its timestamp text, <|vision_start|>, gh * gw video pads, <|vision_end|>,
//   tokenized as one string with special tokens read (the processor's `tokenize_segment(..., allow_special=True)`).
//   With the template's own markers around it the vision markers of a video are nested (S16 2.2).
// The token offsets of `segments`, `turns` and `media[].token` (now the first pad) move with the added tokens; a
// widened marker stays one special segment. `text` and the byte offsets keep the marker form.
// `spans` gets one entry per image and per video group, in prompt order. False, with a sentence in *error and the
// prompt unchanged, when the shapes do not fit the prompt.
bool expand_media(Prompt& prompt, std::span<const MediaShape> shapes, const text::Tokenizer& tok,
                  std::vector<MediaSpan>& spans, std::string* error);

}  // namespace fp4::chat
