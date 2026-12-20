// mrope.h - the three-axis rotary positions of a sequence with images and video frame groups (docs/spec/16 3.3, 3.7)
// and the conversation-cache keys of their cells (docs/design/vision.md 4). Pure host code: the prompt chunks fill
// the QSA position table with it, the Batch decides chunks or windows with it, the tests check it against
// tools/ref/mrope_ref.py.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace fp4::engine {

inline constexpr int32_t kImagePad = 248056;   // <|image_pad|>
inline constexpr int32_t kVideoPad = 248057;   // <|video_pad|>

// One run of pad cells: an image, or one frame group of a video. Its rows are cells cell .. cell + gh * gw - 1; row j
// is merged grid cell (j / gw, j % gw) and sits at (s, s + j / gw, s + j % gw), s = cell + D(cell). Test form gh == 0
// (design T2, never made by the server): gw rows that keep text positions (and shift nothing).
struct MediaSpan {
    int32_t cell = 0, gh = 0, gw = 0;
};
inline int span_rows(const MediaSpan& m) { return m.gh == 0 ? m.gw : m.gh * m.gw; }
inline int span_end(const MediaSpan& m) { return m.cell + span_rows(m); }
// What a span moves later text by: max(gh, gw) - gh * gw (never positive; 0 for the test form).
inline int span_shift(const MediaSpan& m) { return m.gh == 0 ? 0 : (m.gh > m.gw ? m.gh : m.gw) - m.gh * m.gw; }

// Spans in ascending cells, not overlapping, each with at least one row, all below n_cells; else false with *why.
bool spans_valid(std::span<const MediaSpan> spans, int n_cells, std::string* why);

// D(cell): the shift of the spans that end at or before `cell` (a text cell sits at cell + D on all three axes; a
// span's start s = its cell + D(cell)). 0 without spans.
int mrope_delta(std::span<const MediaSpan> spans, int cell);
// The end (one past the last row) of the last span that starts before `cell`; 0 if none. A row whose cell or group
// start (cell & ~3) is below it may have a three-axis position: only the chunk table gives those (design 3.4).
int media_end(std::span<const MediaSpan> spans, int cell);
// True when a span overlaps cells [c0 & ~3, c1): rows c0 .. c1 - 1 then need the position table (their own or their
// group start's position is a span row's, or D changes inside them). False for c1 <= c0.
bool media_touches(std::span<const MediaSpan> spans, int c0, int c1);
// The (t, h, w) of one cell.
void mrope_pos(std::span<const MediaSpan> spans, int cell, int32_t out[3]);

// The QSA prep kernel's position table (qsa::Layer::pos3, design 3.2): per row its own (t, h, w) in words 0-2, the
// (t, h, w) of its group start cell & ~3 (the indexer's group key rotation, spec 16 3.7) in words 3-5, 0 in 6 and 7.
inline constexpr int kPos3Words = 8;
// Rows for cells c0 .. c0 + n - 1 into out[0 .. n - 1]. O(n + spans).
void mrope_rows(std::span<const MediaSpan> spans, int c0, int n, int32_t (*out)[kPos3Words]);

// Conversation-cache keys (design 4): a pad cell's id in the ids the cache matches is a key >= 2^30 (real ids are
// below 2^18) made from the media's content hash and the row, so different images never match and the same image
// in the same place always does. kind bit: video.
inline constexpr int32_t kMediaKeyBit = 0x40000000;
inline constexpr int32_t kMediaVideoBit = 0x20000000;
int32_t media_key(bool video, uint64_t hash, int row);
inline bool is_media_key(int32_t v) { return v >= kMediaKeyBit; }
inline int32_t media_unkey(int32_t v) { return v >= kMediaKeyBit ? (v & kMediaVideoBit ? kVideoPad : kImagePad) : v; }
// `ids` with every key turned back into its pad id (what the Core reads).
std::vector<int32_t> media_unkeyed(std::span<const int32_t> ids);

}  // namespace fp4::engine
