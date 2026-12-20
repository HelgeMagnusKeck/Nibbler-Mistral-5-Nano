// Properties that need no golden file: the special tokens both ways, bad ids, round trips, random bytes, hostile long
// pieces, the UTF-8 stream in random cuts, threads, and loading errors.
#include <random>
#include <thread>

#include "src/text/utf8.h"
#include "tests/text/check.h"

namespace fp4::text::test {

namespace {

std::vector<TokenId> enc(const Tokenizer& tok, std::string_view s, bool special = false) {
    std::vector<TokenId> v;
    if (special) tok.encode_with_special(s, v);
    else tok.encode(s, v);
    return v;
}

std::string random_bytes(std::mt19937_64& rng, std::size_t n, int mode) {
    std::string s(n, '\0');
    for (char& c : s) {
        const auto r = rng();
        if (mode == 0) c = static_cast<char>(r);                                         // uniform bytes
        else if (mode == 1) c = static_cast<char>((r & 7) ? (r >> 8) % 128 : 128 + (r >> 8) % 128);  // mostly ASCII
        else c = "[INST]</s>THINK/ \n\xE4\xB8\xAD\xF0\x9F\x98\x80"[(r >> 8) % 23];       // pieces of names and UTF-8
    }
    return s;
}

// A random valid UTF-8 string of code points from all planes (no surrogates).
std::string random_text(std::mt19937_64& rng, std::size_t chars) {
    std::string s;
    for (std::size_t i = 0; i < chars; ++i) {
        const auto r = rng();
        std::uint32_t cp;
        switch (r % 4) {
            case 0: cp = static_cast<std::uint32_t>((r >> 8) % 128); break;
            case 1: cp = static_cast<std::uint32_t>((r >> 8) % 0x800); break;
            case 2: cp = static_cast<std::uint32_t>((r >> 8) % 0x10000); break;
            default: cp = static_cast<std::uint32_t>((r >> 8) % 0x110000); break;
        }
        if (cp >= 0xD800 && cp < 0xE000) cp = 'x';
        if (cp < 0x80) s += static_cast<char>(cp);
        else if (cp < 0x800) s += static_cast<char>(0xC0 | cp >> 6), s += static_cast<char>(0x80 | (cp & 63));
        else if (cp < 0x10000)
            s += static_cast<char>(0xE0 | cp >> 12), s += static_cast<char>(0x80 | ((cp >> 6) & 63)),
                s += static_cast<char>(0x80 | (cp & 63));
        else
            s += static_cast<char>(0xF0 | cp >> 18), s += static_cast<char>(0x80 | ((cp >> 12) & 63)),
                s += static_cast<char>(0x80 | ((cp >> 6) & 63)), s += static_cast<char>(0x80 | (cp & 63));
    }
    return s;
}

void specials(const Tokenizer& tok) {
    // every special token: name <-> id, encode_with_special gives the id, encode never gives a special id
    bool all = true;
    int filler = 0;
    for (TokenId id = 0; id < tok.special_tokens(); ++id) {
        const std::string_view name = tok.token_bytes(id);
        all = all && tok.special_id(name) == id && tok.is_special(id) && enc(tok, name, true) == std::vector<TokenId>{id};
        for (const TokenId t : enc(tok, name)) all = all && t >= tok.special_tokens();
        filler += name == "<SPECIAL_" + std::to_string(id) + ">";
    }
    expect(all, "special tokens: name <-> id, encode_with_special gives the id, encode never does");
    expect(filler == 1000 - 28, "28 named special tokens and 972 <SPECIAL_n>, got %d <SPECIAL_n>", filler);
    expect(!tok.is_special(-1) && !tok.is_special(1000) && tok.is_special(0) && tok.is_special(999), "is_special range");
    expect(tok.special_id("[INST") == -1 && tok.special_id("") == -1 && tok.special_id("<SPECIAL_1000>") == -1 &&
               tok.special_id("[inst]") == -1 && tok.special_id("<|im_end|>") == -1,
           "special_id of a non-special text is -1");
    // encode_with_special: the text between names is encoded on its own; near misses stay text
    std::vector<TokenId> want = {tekken::kBos, tekken::kInst};
    for (TokenId t : enc(tok, "Hi")) want.push_back(t);
    want.push_back(tekken::kInstEnd);
    expect(enc(tok, "<s>[INST]Hi[/INST]", true) == want, "encode_with_special of a prompt head");
    want = {tekken::kToolCalls};
    for (TokenId t : enc(tok, "get_weather")) want.push_back(t);
    want.push_back(tekken::kArgs);
    expect(enc(tok, "[TOOL_CALLS]get_weather[ARGS]", true) == want, "encode_with_special of a forced call opening");
    want = enc(tok, "[");
    want.push_back(tekken::kThink);
    for (TokenId t : enc(tok, "]")) want.push_back(t);
    expect(enc(tok, "[[THINK]]", true) == want, "a name inside brackets");
    expect(enc(tok, "[THINK ][think]<SPECIAL_1000>", true) == enc(tok, "[THINK ][think]<SPECIAL_1000>"),
           "near misses of names stay text");
    std::string out;
    const std::vector<TokenId> bad = {-1, tok.vocab_size(), 1 << 30, 21424};
    expect(!tok.decode(bad, out) && out == "Hello", "decode skips ids outside the vocabulary and says so");
    expect(tok.token_bytes(-5).empty() && tok.token_bytes(tok.vocab_size()).empty(), "token_bytes of a bad id is empty");
    out.clear();
    const std::vector<TokenId> ctl = {tekken::kThink, 21424, tekken::kThinkEnd};
    expect(tok.decode(ctl, out) && out == "[THINK]Hello[/THINK]", "decode writes special tokens as their names");
    std::printf("special tokens: all 1000 both ways (28 named, %d <SPECIAL_n>), encode_with_special on prompts and near "
                "misses, bad ids\n", filler);
}

void round_trips(const Tokenizer& tok) {
    std::mt19937_64 rng(42);
    long long n = 0, bytes = 0;
    std::string back, clean;
    for (int i = 0; i < 3000; ++i) {
        const std::string text = (i % 3 == 0) ? random_text(rng, rng() % 200) : random_bytes(rng, rng() % 400, i % 3);
        clean.clear();
        utf8_sanitize(text, clean);
        const bool valid = utf8_valid(text);
        expect(valid == (clean == text), "round trip %d: utf8_valid and utf8_sanitize disagree", i);
        for (const bool special : {false, true}) {
            const std::vector<TokenId> ids = enc(tok, text, special);
            bool in_range = true;
            for (const TokenId t : ids) in_range = in_range && t >= (special ? 0 : tok.special_tokens()) && t < tok.vocab_size();
            back.clear();
            tok.decode(ids, back);
            expect(in_range && back == clean && ids == enc(tok, clean, special),
                   "round trip %d (%s): decode(encode(x)) is not x with U+FFFD", i, special ? "special" : "plain");
        }
        ++n;
        bytes += static_cast<long long>(text.size());
    }
    // the UTF-8 stream fed random bytes in random cuts gives what one-shot replacement gives
    long long streams = 0;
    for (int i = 0; i < 2000; ++i) {
        const std::string bytes_in = random_bytes(rng, rng() % 300, i % 3);
        clean.clear();
        utf8_sanitize(bytes_in, clean);
        Utf8Stream st(tok);
        std::string out;
        bool valid = true;
        for (std::size_t at = 0; at < bytes_in.size();) {
            const std::size_t take = std::min<std::size_t>(bytes_in.size() - at, rng() % 6);
            const std::size_t before = out.size();
            st.push_bytes(std::string_view(bytes_in).substr(at, take), out);
            valid = valid && utf8_valid(std::string_view(out).substr(before)) && st.pending() < 4;
            at += take;
        }
        st.finish(out);
        streams += expect(valid && out == clean, "stream %d: random cuts differ from one-shot replacement", i);
    }
    std::printf("round trips: %lld random texts and byte strings (%lld bytes) both modes: ids in range, "
                "decode(encode(x)) == x (U+FFFD for invalid bytes); %lld random-cut streams valid and equal\n",
                n, bytes, streams);
}

void hostile(const Tokenizer& tok) {
    struct Case {
        const char* name;
        std::string text;
    };
    std::mt19937_64 rng(9);
    std::string letters(1 << 20, 'a'), mixed(1 << 20, 'a');
    for (char& c : mixed) c = static_cast<char>('a' + rng() % 26);
    std::vector<Case> cases = {
        {"1 MiB of 'a' (one piece)", letters},
        {"1 MiB of random letters (one piece)", mixed},
        {"1 MiB of 'A' (one piece)", std::string(1 << 20, 'A')},
        {"1 MiB of one CJK character", [] { std::string s; for (int i = 0; i < (1 << 20) / 3; ++i) s += "\xE4\xB8\xAD"; return s; }()},
        {"1 MiB of spaces", std::string(1 << 20, ' ')},
        {"1 MiB of newlines", std::string(1 << 20, '\n')},
        {"1 MiB of '!'", std::string(1 << 20, '!')},
        {"1 MiB of digits", std::string(1 << 20, '7')},
        {"1 MiB of Arabic digits", [] { std::string s; for (int i = 0; i < (1 << 19); ++i) s += "\xD9\xA3"; return s; }()},
        {"1 MiB of combining marks", [] { std::string s; for (int i = 0; i < (1 << 19); ++i) s += "\xCC\x81"; return s; }()},
        {"1 MiB of 'A' + modifier letter", [] { std::string s; while (s.size() < (1u << 20)) s += "AAAA\xCA\xB0"; return s; }()},
        {"1 MiB of '['", std::string(1 << 20, '[')},
        {"1 MiB of \"[INST\"", [] { std::string s; while (s.size() < (1u << 20)) s += "[INST"; return s; }()},
        {"1 MiB of 0xFF", std::string(1 << 20, '\xFF')},
        {"1 MiB of random bytes", random_bytes(rng, 1 << 20, 0)},
        {"1 MiB of random digits and letters", [&] { std::string s(1 << 20, '0'); for (char& c : s) c = "0123456789abcdefXYZ"[rng() % 19]; return s; }()},
    };
    std::string back, clean;
    for (const Case& c : cases) {
        const double t0 = now_s();
        std::vector<TokenId> ids;
        tok.encode(c.text, ids);
        const double t1 = now_s();
        std::vector<TokenId> ids2;
        tok.encode_with_special(c.text, ids2);
        back.clear();
        clean.clear();
        tok.decode(ids, back);
        utf8_sanitize(c.text, clean);
        expect(back == clean && ids == ids2, "hostile %s: round trip", c.name);
        expect(t1 - t0 < 5.0, "hostile %s: %.1f s", c.name, t1 - t0);
        std::printf("  hostile %-38s %8zu tokens, %7.1f ms (%.0f MB/s)\n", c.name, ids.size(), (t1 - t0) * 1e3,
                    static_cast<double>(c.text.size()) / (t1 - t0) / 1e6);
    }
    std::printf("hostile inputs: %zu long texts encoded both ways, decoded back\n", cases.size());
}

void threads(const Tokenizer& tok) {
    std::mt19937_64 rng(5);
    std::vector<std::string> texts;
    for (int i = 0; i < 64; ++i) texts.push_back(random_text(rng, 2000 + rng() % 4000) + std::string(300 + i * 40, 'q'));
    std::vector<std::vector<TokenId>> want;
    for (const auto& t : texts) want.push_back(enc(tok, t));
    std::vector<int> ok(8, 0);
    std::vector<std::thread> pool;
    for (int k = 0; k < 8; ++k) {
        pool.emplace_back([&, k] {
            int good = 0;
            for (int rep = 0; rep < 4; ++rep)
                for (std::size_t i = 0; i < texts.size(); ++i) good += enc(tok, texts[(i + k) % texts.size()]) == want[(i + k) % texts.size()];
            ok[k] = good;
        });
    }
    for (auto& t : pool) t.join();
    bool all = true;
    for (const int g : ok) all = all && g == 4 * static_cast<int>(texts.size());
    expect(all, "threads: an encode from 8 threads at once differs");
    std::printf("threads: 8 threads encoding the same 64 texts at once agree with one thread\n");
}

void load_errors() {
    Tokenizer t;
    std::string error;
    const bool loaded = t.load("C:/this/folder/does/not/exist", &error);
    expect(!loaded && !error.empty(), "loading from a missing folder fails with a reason");
    std::vector<TokenId> ids;
    t.encode("text", ids);
    expect(ids.empty() && t.special_id("[INST]") == -1, "an unloaded tokenizer encodes nothing");
    std::printf("load errors: a missing folder gives \"%s\"; an unloaded tokenizer is inert\n", error.c_str());
}

}  // namespace

void test_properties(const Tokenizer& tok) {
    specials(tok);
    round_trips(tok);
    hostile(tok);
    threads(tok);
    load_errors();
}

}  // namespace fp4::text::test
