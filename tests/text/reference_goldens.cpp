// tests/text/golden.bin (written by make_golden.py with the tekken reference tools/nano/tekken_ref.py): every text
// in both modes, decoding back, the UTF-8 stream against Python's "replace" decoding, and the class of every code point.
#include <cstring>
#include <map>

#include "src/text/split.h"
#include "src/text/utf8.h"
#include "tests/text/check.h"

namespace fp4::text::test {

namespace {

class Reader {
public:
    explicit Reader(const std::string& s) : p_(s.data()), end_(s.data() + s.size()) {}
    bool ok() const { return ok_; }
    std::uint32_t u32() {
        std::uint32_t v = 0;
        if (end_ - p_ < 4) return ok_ = false, 0;
        std::memcpy(&v, p_, 4);
        p_ += 4;
        return v;
    }
    std::uint8_t u8() {
        if (p_ >= end_) return ok_ = false, 0;
        return static_cast<std::uint8_t>(*p_++);
    }
    std::string_view bytes(std::uint32_t n) {
        if (static_cast<std::size_t>(end_ - p_) < n) return ok_ = false, std::string_view{};
        std::string_view v(p_, n);
        p_ += n;
        return v;
    }
    void ids(std::vector<TokenId>& out) {
        const std::uint32_t n = u32();
        out.clear();
        for (std::uint32_t i = 0; i < n && ok_; ++i) {
            std::uint32_t v = 0;
            for (int shift = 0;; shift += 7) {
                const std::uint8_t b = u8();
                v |= static_cast<std::uint32_t>(b & 0x7F) << shift;
                if (!(b & 0x80) || !ok_ || shift > 28) break;
            }
            out.push_back(static_cast<TokenId>(v));
        }
    }
    bool at_end() const { return p_ == end_; }

private:
    const char* p_;
    const char* end_;
    bool ok_ = true;
};

struct Group {
    long long texts = 0, bytes = 0, tokens = 0, plain_ok = 0, special_ok = 0;
};

}  // namespace

void test_reference_goldens(const Tokenizer& tok, const std::string& dir) {
    std::string file;
    if (!expect(read_all(dir + "/golden.bin", file), "cannot read golden.bin (run make_golden.py)")) return;
    Reader r(file);
    if (!expect(r.bytes(8) == "FP4TOKG2", "golden.bin: bad magic")) return;

    std::map<std::string, Group> groups;
    std::vector<TokenId> plain, special, got;
    std::string back, clean;
    long long decode_ok = 0, n_cases = r.u32();
    for (long long c = 0; c < n_cases && r.ok(); ++c) {
        const std::uint8_t flags = r.u8();
        const std::string name(r.bytes(r.u32()));
        const std::string_view text = r.bytes(r.u32());
        r.ids(plain);
        if (flags & 1) r.ids(special);
        else special = plain;
        if (!r.ok()) break;
        Group& g = groups[name.substr(0, name.find(':'))];
        ++g.texts;
        g.bytes += static_cast<long long>(text.size());
        g.tokens += static_cast<long long>(plain.size());
        got.clear();
        tok.encode(text, got);
        if (expect(got == plain, "reference %s (plain): %zu tokens, golden %zu, first difference at %zu", name.c_str(),
                   got.size(), plain.size(), first_difference(got, plain)))
            ++g.plain_ok;
        got.clear();
        tok.encode_with_special(text, got);
        if (expect(got == special, "reference %s (special): %zu tokens, golden %zu, first difference at %zu",
                   name.c_str(), got.size(), special.size(), first_difference(got, special)))
            ++g.special_ok;
        // decoding gives the text back, or, for invalid UTF-8, the text with U+FFFD where Python puts it
        back.clear();
        clean.clear();
        tok.decode(plain, back);
        utf8_sanitize(text, clean);
        bool same = back == clean;
        back.clear();
        tok.decode(special, back);
        same = same && back == clean;
        if (expect(same, "reference %s: decode does not give the text", name.c_str())) ++decode_ok;
    }
    Group all;
    for (const auto& [name, g] : groups) {
        std::printf("  reference %-12s %6lld texts %9lld bytes %8lld tokens: plain %lld/%lld, special %lld/%lld exact\n",
                    name.c_str(), g.texts, g.bytes, g.tokens, g.plain_ok, g.texts, g.special_ok, g.texts);
        all.texts += g.texts, all.bytes += g.bytes, all.tokens += g.tokens;
        all.plain_ok += g.plain_ok, all.special_ok += g.special_ok;
    }
    std::printf("reference golden.bin: %lld texts, %lld bytes, %lld tokens: plain %lld/%lld, special %lld/%lld, "
                "decode %lld/%lld exact\n",
                all.texts, all.bytes, all.tokens, all.plain_ok, all.texts, all.special_ok, all.texts, decode_ok, all.texts);

    // the UTF-8 stream: fed one token at a time, then the same bytes cut at every third byte boundary
    const long long n_streams = r.u32();
    long long stream_ok = 0;
    for (long long s = 0; s < n_streams && r.ok(); ++s) {
        r.ids(plain);
        const std::string_view want = r.bytes(r.u32());
        Utf8Stream a(tok), b(tok);
        std::string out_a, out_b, bytes;
        bool pieces_valid = true;
        for (const TokenId id : plain) {
            const std::size_t before = out_a.size();
            a.push(id, out_a);
            pieces_valid = pieces_valid && utf8_valid(std::string_view(out_a).substr(before));
            bytes.append(tok.token_bytes(id));
        }
        a.finish(out_a);
        for (std::size_t i = 0; i < bytes.size(); i += 3) {
            const std::size_t before = out_b.size();
            b.push_bytes(std::string_view(bytes).substr(i, 3), out_b);
            pieces_valid = pieces_valid && utf8_valid(std::string_view(out_b).substr(before));
        }
        b.finish(out_b);
        if (expect(out_a == want && out_b == want && pieces_valid, "stream %lld: text differs from Python's", s))
            ++stream_ok;
    }
    std::printf("reference streams: %lld/%lld id sequences decode to Python's text (token by token and in 3-byte "
                "cuts), every piece valid UTF-8\n",
                stream_ok, n_streams);

    // the scanner's class table against the regex module, code point by code point
    const std::uint32_t n_runs = r.u32();
    std::vector<std::pair<std::uint32_t, std::uint8_t>> runs;
    for (std::uint32_t i = 0; i < n_runs && r.ok(); ++i) {
        const std::uint32_t start = r.u32();
        runs.emplace_back(start, r.u8());
    }
    expect(r.ok() && r.at_end(), "golden.bin: truncated or trailing bytes");
    long long class_bad = 0;
    std::size_t run = 0;
    for (std::uint32_t cp = 0; cp < 0x110000 && !runs.empty(); ++cp) {
        while (run + 1 < runs.size() && runs[run + 1].first <= cp) ++run;
        if (detail::class_of(cp) != runs[run].second) ++class_bad;
    }
    expect(class_bad == 0, "class table: %lld code points differ from the regex module", class_bad);
    std::printf("reference classes: %zu runs, %lld of 1114112 code points differ from the regex module\n", runs.size(),
                class_bad);
}

}  // namespace fp4::text::test
