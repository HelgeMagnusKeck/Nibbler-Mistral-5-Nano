// mrope.cpp - three-axis positions of media spans and their cache keys (mrope.h): the closed form of
// docs/spec/16-vision-in-the-model.md 3.3, walked once per call over the few spans of a request.
#include "src/engine/mrope.h"

#include <format>

namespace fp4::engine {
namespace {

// Positions of ascending cells, one span list walk for all of them (cells must not decrease between calls).
class Cursor {
public:
    explicit Cursor(std::span<const MediaSpan> spans) : spans_(spans) {}
    void at(int cell, int32_t* out) {
        while (k_ < spans_.size() && span_end(spans_[k_]) <= cell) shift_ += span_shift(spans_[k_++]);
        if (k_ < spans_.size() && cell >= spans_[k_].cell && spans_[k_].gh > 0) {
            const MediaSpan& m = spans_[k_];
            const int s = m.cell + shift_, j = cell - m.cell;
            out[0] = s, out[1] = s + j / m.gw, out[2] = s + j % m.gw;
            return;
        }
        out[0] = out[1] = out[2] = cell + shift_;   // text (and the test form gh == 0)
    }

private:
    std::span<const MediaSpan> spans_;
    size_t k_ = 0;
    int shift_ = 0;
};

uint64_t mix64(uint64_t x) {   // splitmix64's finaliser
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

}  // namespace

bool spans_valid(std::span<const MediaSpan> spans, int n_cells, std::string* why) {
    int end = 0;
    for (size_t k = 0; k < spans.size(); ++k) {
        const MediaSpan& m = spans[k];
        std::string e;
        if (m.gh < 0 || m.gw <= 0 || (m.gh > 0 && m.gh > (1 << 20) / m.gw)) e = std::format("a grid of {} x {}", m.gh, m.gw);
        else if (m.cell < end) e = std::format("cell {} overlaps the span before or is out of order", m.cell);
        else if (span_end(m) > n_cells) e = std::format("cells {} .. {} beyond the {} cells", m.cell, span_end(m) - 1, n_cells);
        if (!e.empty()) {
            if (why) *why = std::format("media span {}: {}", k, e);
            return false;
        }
        end = span_end(m);
    }
    return true;
}

int mrope_delta(std::span<const MediaSpan> spans, int cell) {
    int d = 0;
    for (const MediaSpan& m : spans) {
        if (span_end(m) > cell) break;
        d += span_shift(m);
    }
    return d;
}

int media_end(std::span<const MediaSpan> spans, int cell) {
    int e = 0;
    for (const MediaSpan& m : spans) {
        if (m.cell >= cell) break;
        e = span_end(m);
    }
    return e;
}

bool media_touches(std::span<const MediaSpan> spans, int c0, int c1) {
    if (c1 <= c0) return false;
    const int lo = c0 & ~3;
    for (const MediaSpan& m : spans) {
        if (m.cell >= c1) break;
        if (span_end(m) > lo) return true;
    }
    return false;
}

void mrope_pos(std::span<const MediaSpan> spans, int cell, int32_t out[3]) { Cursor(spans).at(cell, out); }

void mrope_rows(std::span<const MediaSpan> spans, int c0, int n, int32_t (*out)[kPos3Words]) {
    Cursor own(spans), group(spans);
    for (int i = 0; i < n; ++i) {
        const int c = c0 + i;
        own.at(c, out[i]);
        group.at(c & ~3, out[i] + 3);
        out[i][6] = 0, out[i][7] = 0;
    }
}

int32_t media_key(bool video, uint64_t hash, int row) {
    const uint64_t h = mix64(hash ^ mix64(static_cast<uint64_t>(row) + 1));
    return kMediaKeyBit | (video ? kMediaVideoBit : 0) | static_cast<int32_t>(h & 0x1FFFFFFFu);
}

std::vector<int32_t> media_unkeyed(std::span<const int32_t> ids) {
    std::vector<int32_t> v(ids.begin(), ids.end());
    for (int32_t& t : v) t = media_unkey(t);
    return v;
}

}  // namespace fp4::engine
