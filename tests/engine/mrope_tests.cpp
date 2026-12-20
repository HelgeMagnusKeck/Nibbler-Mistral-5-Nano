// mrope_tests.cpp - design T3 (docs/design/vision.md 7): src/engine/mrope.cpp against the reference positions of
// tools/ref/mrope_ref.py (tests/engine/mrope_cases.txt): every cell's (t, h, w), the chunk table rows for many splits
// (own and group-start positions), D, media_end and media_touches against brute force, the worked examples of spec 16
// 3.4, decode positions, and the cache keys. CPU only, no model. Prints what it checked; exit 0 = all passed.
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "src/engine/mrope.h"

using namespace fp4::engine;

namespace {

long long g_checks = 0, g_fails = 0;

bool expect(bool ok, const char* fmt, ...) {
    ++g_checks;
    if (ok) return true;
    if (++g_fails <= 25) {
        std::va_list ap;
        va_start(ap, fmt);
        std::printf("  FAIL ");
        std::vprintf(fmt, ap);
        std::printf("\n");
        va_end(ap);
    }
    return false;
}

struct Case {
    std::string name;
    int cells = 0, delta = 0;
    std::vector<MediaSpan> spans;
    std::vector<int32_t> pos;   // [cells][3]
};

bool read_cases(const char* path, std::vector<Case>& out) {
    std::FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    std::string text;
    char buf[1 << 16];
    for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) text.append(buf, n);
    std::fclose(f);
    size_t at = 0;
    auto word = [&]() -> std::string {
        while (at < text.size() && (text[at] == ' ' || text[at] == '\n' || text[at] == '\r')) ++at;
        const size_t b = at;
        while (at < text.size() && text[at] != ' ' && text[at] != '\n' && text[at] != '\r') ++at;
        return text.substr(b, at - b);
    };
    auto num = [&]() { return std::atoi(word().c_str()); };
    while (at < text.size()) {
        while (at < text.size() && (text[at] == ' ' || text[at] == '\n' || text[at] == '\r')) ++at;
        if (at < text.size() && text[at] == '#') {
            while (at < text.size() && text[at] != '\n') ++at;
            continue;
        }
        const std::string w = word();
        if (w.empty()) break;
        if (w != "case") return false;
        Case c;
        c.name = word();
        c.cells = num();
        const int ns = num();
        c.delta = num();
        for (int k = 0; k < ns; ++k) {
            if (word() != "span") return false;
            MediaSpan m;
            m.cell = num(), m.gh = num(), m.gw = num();
            c.spans.push_back(m);
        }
        if (word() != "pos") return false;
        c.pos.resize(static_cast<size_t>(c.cells) * 3);
        for (int32_t& v : c.pos) v = num();
        out.push_back(std::move(c));
    }
    return !out.empty();
}

bool inside_span(const std::vector<MediaSpan>& spans, int cell) {
    for (const MediaSpan& m : spans)
        if (cell >= m.cell && cell < span_end(m)) return true;
    return false;
}

// One case: every function of mrope.h against the reference positions and brute force.
void check_case(const Case& c, unsigned& rng) {
    std::string why;
    expect(spans_valid(c.spans, c.cells, &why), "%s: spans_valid: %s", c.name.c_str(), why.c_str());
    const auto P = [&](int cell, int a) { return c.pos[static_cast<size_t>(cell) * 3 + static_cast<size_t>(a)]; };
    int bad = 0;
    for (int cell = 0; cell < c.cells; ++cell) {
        int32_t p[3];
        mrope_pos(c.spans, cell, p);
        if (p[0] != P(cell, 0) || p[1] != P(cell, 1) || p[2] != P(cell, 2)) ++bad;
        if (!inside_span(c.spans, cell)) {   // a text cell sits at cell + D(cell) on all axes
            const int d = mrope_delta(c.spans, cell);
            if (p[0] != cell + d || p[1] != cell + d || p[2] != cell + d) ++bad;
        }
        // media_end: the end of the last span that starts before the cell
        int me = 0;
        for (const MediaSpan& m : c.spans)
            if (m.cell < cell) me = span_end(m);
        if (media_end(c.spans, cell) != me) ++bad;
    }
    expect(bad == 0, "%s: %d cells with a wrong position, D or media_end", c.name.c_str(), bad);
    expect(mrope_delta(c.spans, c.cells) == c.delta, "%s: rope_delta %d, the reference %d", c.name.c_str(),
           mrope_delta(c.spans, c.cells), c.delta);
    // decode: the cells after the prompt sit at cell + rope_delta
    for (int k = 0; k < 6; ++k) {
        int32_t p[3];
        mrope_pos(c.spans, c.cells + k, p);
        expect(p[0] == c.cells + k + c.delta && p[1] == p[0] && p[2] == p[0], "%s: decode cell %d at (%d, %d, %d)",
               c.name.c_str(), c.cells + k, p[0], p[1], p[2]);
    }
    // the chunk table for splits of 1, 3, 4, 64 rows, a random cut and the whole: own rows and group starts
    std::vector<int> sizes = {1, 3, 4, 64, c.cells};
    rng = rng * 1103515245u + 12345u;
    sizes.push_back(1 + static_cast<int>((rng >> 8) % static_cast<unsigned>(c.cells)));
    std::vector<int32_t> table(static_cast<size_t>(c.cells) * kPos3Words);
    for (int sz : sizes) {
        int wrong = 0;
        for (int c0 = 0; c0 < c.cells; c0 += sz) {
            const int n = std::min(sz, c.cells - c0);
            auto* rows = reinterpret_cast<int32_t(*)[kPos3Words]>(table.data());
            mrope_rows(c.spans, c0, n, rows);
            for (int i = 0; i < n; ++i) {
                const int cell = c0 + i, g = cell & ~3;
                for (int a = 0; a < 3; ++a) wrong += rows[i][a] != P(cell, a) || rows[i][3 + a] != P(g, a);
                wrong += rows[i][6] != 0 || rows[i][7] != 0;
            }
            // media_touches against brute force for this piece
            bool touch = false;
            for (int x = c0 & ~3; x < c0 + n && !touch; ++x) touch = inside_span(c.spans, x);
            wrong += media_touches(c.spans, c0, c0 + n) != touch;
        }
        expect(wrong == 0, "%s: table in pieces of %d rows: %d wrong values", c.name.c_str(), sz, wrong);
    }
}

void check_examples() {
    // spec 16 3.4 example 1: 3 text, <|vision_start|>, image gh=2 gw=3 at cells 4..9, <|vision_end|>, 2 text
    const MediaSpan e1[] = {{4, 2, 3}};
    const int32_t want1[13][3] = {{0, 0, 0}, {1, 1, 1}, {2, 2, 2}, {3, 3, 3}, {4, 4, 4}, {4, 4, 5}, {4, 4, 6},
                                  {4, 5, 4}, {4, 5, 5}, {4, 5, 6}, {7, 7, 7}, {8, 8, 8}, {9, 9, 9}};
    int bad = 0;
    for (int c = 0; c < 13; ++c) {
        int32_t p[3];
        mrope_pos(e1, c, p);
        bad += p[0] != want1[c][0] || p[1] != want1[c][1] || p[2] != want1[c][2];
    }
    expect(bad == 0 && mrope_delta(e1, 13) == -3, "spec 16 example 1: %d cells wrong, delta %d", bad, mrope_delta(e1, 13));
    // example 2: video groups at cells 6..9 and 14..17 (2 x 2 each); delta -4; group 2 starts at 12
    const MediaSpan e2[] = {{6, 2, 2}, {14, 2, 2}};
    int32_t p[3];
    mrope_pos(e2, 14, p);
    expect(p[0] == 12 && p[1] == 12 && p[2] == 12, "spec 16 example 2: group 2 starts at (%d, %d, %d)", p[0], p[1], p[2]);
    mrope_pos(e2, 17, p);
    expect(p[0] == 12 && p[1] == 13 && p[2] == 13, "spec 16 example 2: cell 17 at (%d, %d, %d)", p[0], p[1], p[2]);
    mrope_pos(e2, 20, p);
    expect(p[0] == 16 && mrope_delta(e2, 21) == -4, "spec 16 example 2: cell 20 at %d, delta %d", p[0], mrope_delta(e2, 21));
    // the test form gh == 0 keeps text positions and shifts nothing
    const MediaSpan t2[] = {{40, 0, 220}};
    bad = 0;
    for (int c = 0; c < 300; ++c) {
        mrope_pos(t2, c, p);
        bad += p[0] != c || p[1] != c || p[2] != c;
    }
    expect(bad == 0 && mrope_delta(t2, 300) == 0 && media_touches(t2, 256, 260) && !media_touches(t2, 260, 264),
           "test form gh == 0: %d cells off their text position", bad);
    // invalid span lists are refused
    const MediaSpan overlap[] = {{4, 2, 2}, {6, 1, 1}};
    const MediaSpan beyond[] = {{4, 3, 3}};
    const MediaSpan empty_grid[] = {{4, 2, 0}};
    std::string why;
    expect(!spans_valid(overlap, 100, &why) && !spans_valid(beyond, 12, &why) && !spans_valid(empty_grid, 100, &why),
           "spans_valid accepts a bad span list");
}

void check_keys() {
    int bad = 0;
    for (int row = 0; row < 20000; ++row) {
        const int32_t ki = media_key(false, 0x1234567890ABCDEFull, row), kv = media_key(true, 0x1234567890ABCDEFull, row);
        bad += !is_media_key(ki) || !is_media_key(kv) || media_unkey(ki) != kImagePad || media_unkey(kv) != kVideoPad;
        bad += ki != media_key(false, 0x1234567890ABCDEFull, row);   // the same image, the same keys
    }
    expect(bad == 0, "media keys: %d rows not a key, not stable or not mapped back to their pad", bad);
    int same = 0;
    for (int row = 0; row < 20000; ++row) same += media_key(false, 1, row) == media_key(false, 2, row);
    expect(same <= 2, "media keys: two images share %d of 20000 row keys", same);
    expect(!is_media_key(248319) && media_unkey(248319) == 248319 && media_unkey(kImagePad) == kImagePad,
           "a real id counts as a media key");
    const std::vector<int32_t> ids = {5, media_key(false, 9, 0), media_key(true, 9, 1), 248046};
    const std::vector<int32_t> real = media_unkeyed(ids);
    expect(real == std::vector<int32_t>{5, kImagePad, kVideoPad, 248046}, "media_unkeyed");
}

}  // namespace

int main() {
    const std::string path = std::string(FP4_REPO_DIR) + "/tests/engine/mrope_cases.txt";
    std::vector<Case> cases;
    if (!read_cases(path.c_str(), cases)) {
        std::printf("FAIL cannot read %s (python -I tools/ref/mrope_ref.py writes it)\n", path.c_str());
        return 1;
    }
    unsigned rng = 16;
    long long cells = 0;
    int spans = 0;
    for (const Case& c : cases) {
        check_case(c, rng);
        cells += c.cells, spans += static_cast<int>(c.spans.size());
    }
    std::printf("reference positions (tools/ref/mrope_ref.py): %zu cases, %lld cells, %d spans: every cell, D, "
                "media_end, decode cells, the chunk table in 6 splits each with media_touches\n",
                cases.size(), cells, spans);
    check_examples();
    std::printf("spec 16 3.4 worked examples, the test form gh == 0, invalid span lists\n");
    check_keys();
    std::printf("cache keys: 20000 rows per kind, stable, mapped back, distinct between images\n");
    std::printf("%s: %lld checks, %lld failed\n", g_fails ? "FAIL" : "ok", g_checks, g_fails);
    return g_fails ? 1 : 0;
}
