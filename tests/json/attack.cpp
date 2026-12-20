// attack.cpp - the reviewer's tests: the reader's fast paths against references written here independently of
// src/json (a byte-at-a-time string decoder, a UTF-8 decoder that computes code points, strtod for numbers),
// with the tricky bytes put at every place around the 16- and 64-byte blocks the reader works in.
#include "src/json/json.h"
#include "tests/json/check.h"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>

using namespace fp4::json;

namespace {

const test::Guarded& guarded() {
    static const test::Guarded memory(1 << 20);
    return memory;
}

// ---- references -----------------------------------------------------------------------------------------------

// Length of the UTF-8 character at p, or 0 if the bytes there are not one: decodes the code point and checks it
// against the rules (shortest form, no surrogate, at most U+10FFFF) instead of using tables of byte ranges.
size_t ref_utf8_char(const unsigned char* p, size_t avail) {
    const unsigned lead = p[0];
    size_t n;
    unsigned cp;
    if (lead < 0x80) return 1;
    if ((lead & 0xE0) == 0xC0) {
        n = 2;
        cp = lead & 0x1F;
    } else if ((lead & 0xF0) == 0xE0) {
        n = 3;
        cp = lead & 0x0F;
    } else if ((lead & 0xF8) == 0xF0) {
        n = 4;
        cp = lead & 0x07;
    } else {
        return 0;
    }
    if (avail < n) return 0;
    for (size_t i = 1; i < n; ++i) {
        if ((p[i] & 0xC0) != 0x80) return 0;
        cp = cp << 6 | (p[i] & 0x3F);
    }
    static constexpr unsigned kLeast[] = {0, 0, 0x80, 0x800, 0x10000};
    if (cp < kLeast[n] || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return 0;
    return n;
}

int hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

// \uXXXX at s[i] (s[i] is the backslash): the number, or -1.
long hex4_at(std::string_view s, size_t i) {
    if (i + 6 > s.size() || s[i] != '\\' || s[i + 1] != 'u') return -1;
    long v = 0;
    for (size_t k = 2; k < 6; ++k) {
        const int d = hex_digit(s[i + k]);
        if (d < 0) return -1;
        v = v * 16 + d;
    }
    return v;
}

// What the reader must make of the bytes between two quotes: the unescaped text, or nothing if they are not a
// JSON string. Lone surrogates become U+FFFD, as src/json decided (see README.md there).
std::optional<std::string> ref_string(std::string_view s) {
    std::string out;
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c == '"' || c < 0x20) return std::nullopt;
        if (c >= 0x80) {
            const size_t n = ref_utf8_char(reinterpret_cast<const unsigned char*>(s.data() + i), s.size() - i);
            if (n == 0) return std::nullopt;
            out.append(s.substr(i, n));
            i += n;
            continue;
        }
        if (c != '\\') {
            out += static_cast<char>(c);
            ++i;
            continue;
        }
        if (i + 1 >= s.size()) return std::nullopt;
        const char e = s[i + 1];
        const char* const simple = std::strchr("\"\\/bfnrt", e);
        if (e != 0 && simple != nullptr) {
            static constexpr char kMeaning[] = "\"\\/\b\f\n\r\t";
            out += kMeaning[simple - "\"\\/bfnrt"];
            i += 2;
            continue;
        }
        if (e != 'u') return std::nullopt;
        long cp = hex4_at(s, i);
        if (cp < 0) return std::nullopt;
        i += 6;
        if (cp >= 0xD800 && cp <= 0xDBFF) {
            const long low = hex4_at(s, i);
            if (low >= 0xDC00 && low <= 0xDFFF) {
                cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                i += 6;
            } else {
                cp = 0xFFFD;
            }
        } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
            cp = 0xFFFD;
        }
        test::append_utf8(out, static_cast<unsigned>(cp));
    }
    return out;
}

// ---- strings --------------------------------------------------------------------------------------------------

void append_hex4(std::string& s, unsigned v, bool upper) {
    const char* digits = upper ? "0123456789ABCDEF" : "0123456789abcdef";
    s += "\\u";
    for (int shift = 12; shift >= 0; shift -= 4) s += digits[v >> shift & 15];
}

// The inside of a JSON string, made of the pieces where a fast reader can go wrong.
std::string string_content(test::Random& random) {
    std::string s;
    const size_t pieces = random.below(14);
    for (size_t k = 0; k < pieces; ++k) {
        const size_t kind = random.below(100);
        if (kind < 30) {
            s.append(random.below(40), static_cast<char>('a' + random.below(26)));
        } else if (kind < 45) {
            static constexpr const char* kSimple[] = {"\\\"", "\\\\", "\\/", "\\b", "\\f", "\\n", "\\r", "\\t"};
            s += kSimple[random.below(std::size(kSimple))];
        } else if (kind < 55) {
            const unsigned ranges[][2] = {{0, 0x80}, {0x80, 0x800}, {0x800, 0xD800}, {0xE000, 0x10000}};
            const auto& r = ranges[random.below(4)];
            append_hex4(s, r[0] + static_cast<unsigned>(random.below(r[1] - r[0])), random.chance(30));
        } else if (kind < 65) {
            const unsigned high = 0xD800 + static_cast<unsigned>(random.below(0x400));
            const unsigned low = 0xDC00 + static_cast<unsigned>(random.below(0x400));
            switch (random.below(6)) {
            case 0: append_hex4(s, high, false); append_hex4(s, low, random.chance(50)); break;   // a pair
            case 1: append_hex4(s, high, false); break;                                            // high alone
            case 2: append_hex4(s, low, false); break;                                             // low alone
            case 3: append_hex4(s, high, false); append_hex4(s, high, false); break;
            case 4: append_hex4(s, high, false); s += "\\n"; break;
            default: append_hex4(s, low, false); append_hex4(s, high, false); break;
            }
        } else if (kind < 80) {
            static constexpr unsigned kChars[] = {0xE9, 0x7FF, 0x800, 0x4E2D, 0xFFFD, 0xFFFF, 0x10000, 0x1F600, 0x10FFFF};
            test::append_utf8(s, kChars[random.below(std::size(kChars))]);
        } else if (kind < 88) {
            // broken: a stray byte, a cut sequence, an overlong form, an encoded surrogate, beyond U+10FFFF
            static constexpr const char* kBroken[] = {"\x80", "\xBF", "\xC0\x80", "\xC1\xBF", "\xC2", "\xE0\x80\x80",
                                                      "\xE0\xA0", "\xED\xA0\x80", "\xED\xBF\xBF", "\xF0\x80\x80\x80",
                                                      "\xF0\x9F\x98", "\xF4\x90\x80\x80", "\xF5\x80\x80\x80", "\xFF",
                                                      "\xFE", "\xF8\x88\x80\x80\x80"};
            s += kBroken[random.below(std::size(kBroken))];
        } else if (kind < 93) {
            static constexpr const char* kBadEscapes[] = {"\\x", "\\a", "\\'", "\\U0041", "\\u12", "\\uGHIJ", "\\u 123",
                                                          "\\u-123", "\\", "\\\xC3\xA9"};
            s += kBadEscapes[random.below(std::size(kBadEscapes))];
        } else if (kind < 96) {
            s += static_cast<char>(random.below(0x20));   // a raw control character
        } else if (kind < 98) {
            s += '\x7F';   // DEL is allowed raw
        } else {
            s += '"';   // ends the string early
        }
    }
    return s;
}

void strings() {
    test::Random random(0x5EED'0001);
    Document document;
    size_t accepted = 0, rejected = 0, views = 0;
    const size_t rounds = 400000;
    for (size_t round = 0; round < rounds; ++round) {
        const std::string content = string_content(random);
        const std::optional<std::string> expected = ref_string(content);
        // Three places for the string: alone after up to 40 blanks, as an array element, as an object key.
        const size_t place = random.below(3);
        std::string text(random.below(41), ' ');
        if (place == 0) text += '"' + content + '"';
        else if (place == 1) text += "[0,\"" + content + "\"]";
        else text += "{\"" + content + "\":0}";
        std::snprintf(test::context, sizeof test::context, "string %zu: %s", round, test::printable(text, 160).c_str());
        const std::string_view placed = random.below(2) == 0 ? guarded().place(text) : [&] {
            std::memcpy(guarded().head(), text.data(), text.size());
            return std::string_view(guarded().head(), text.size());
        }();
        test::input = placed;
        const bool ok = document.parse(placed);
        CHECK(ok == expected.has_value());
        if (!ok) {
            ++rejected;
            CHECK(document.error().offset <= placed.size());
            continue;
        }
        ++accepted;
        const std::string_view got = place == 0   ? document.root().as_string()
                                     : place == 1 ? document.root()[1].as_string()
                                                  : (document.root().size() == 1 ? document.root().members()[0].key
                                                                                 : std::string_view());
        CHECK_TEXT(got, *expected);
        // Nothing to unescape: the string is a view into the text, not a copy.
        if (content.find('\\') == std::string::npos) {
            CHECK(got.empty() || (got.data() >= placed.data() && got.data() + got.size() <= placed.data() + placed.size()));
            ++views;
        }
    }
    std::printf("  strings: %zu texts at every alignment against a byte-at-a-time decoder: %zu accepted (%zu of them\n"
                "    views into the text), %zu rejected, each as the reference decided\n",
                rounds, accepted, views, rejected);
}

// ---- UTF-8 around the block edges ----------------------------------------------------------------------------

// Every byte sequence of interest put at every distance from the start of the string and with ASCII of many
// lengths behind it: the 64-byte ASCII shortcut and the zero-filled last block of the checker meet the open
// sequence there.
void utf8_edges() {
    Document document;
    size_t texts = 0;
    std::string content, text;
    const auto one = [&](size_t before, std::string_view sequence, size_t after) {
        content.assign(before, 'a');
        content += sequence;
        content.append(after, 'b');
        text = '"' + content + '"';
        const std::string_view placed = guarded().place(text);
        test::input = placed;
        const bool ok = document.parse(placed);
        const bool valid = ref_string(content).has_value();
        if (ok != valid) {
            std::snprintf(test::context, sizeof test::context, "UTF-8 at %zu, then %zu bytes: %s", before, after,
                          test::printable(sequence).c_str());
        }
        CHECK(ok == valid);
        if (ok) CHECK(document.root().as_string() == content);
        ++texts;
    };
    // all two-byte sequences from a byte >= 0x80 on, around the first block edges
    char seq[4];
    for (unsigned b0 = 0x80; b0 < 0x100; ++b0) {
        for (unsigned b1 = 0; b1 < 0x100; ++b1) {
            if (b1 == '"' || b1 == '\\' || b1 < 0x20) continue;
            seq[0] = static_cast<char>(b0);
            seq[1] = static_cast<char>(b1);
            for (const size_t before : {0u, 14u, 15u, 63u}) one(before, {seq, 2}, 70);
        }
    }
    // all three-byte sequences with a lead E0..EF; the third byte from the corners of the continuation range
    static constexpr unsigned char kThird[] = {0x00 + 'x', 0x7F, 0x80, 0x8F, 0x90, 0x9F, 0xA0, 0xBF, 0xC0, 0xFF};
    for (unsigned b0 = 0xE0; b0 < 0xF0; ++b0) {
        for (unsigned b1 = 0x20; b1 < 0x100; ++b1) {
            if (b1 == '"' || b1 == '\\') continue;
            for (const unsigned char b2 : kThird) {
                seq[0] = static_cast<char>(b0);
                seq[1] = static_cast<char>(b1);
                seq[2] = static_cast<char>(b2);
                for (const size_t before : {1u, 14u, 62u}) one(before, {seq, 3}, 66);
            }
        }
    }
    // four-byte sequences with a lead F0..FF
    static constexpr unsigned char kCont[] = {'x', 0x80, 0x8F, 0x90, 0xBF, 0xC0};
    for (unsigned b0 = 0xF0; b0 < 0x100; ++b0) {
        for (unsigned b1 = 0x7F; b1 < 0xC2; ++b1) {
            for (const unsigned char b2 : kCont) {
                for (const unsigned char b3 : kCont) {
                    seq[0] = static_cast<char>(b0);
                    seq[1] = static_cast<char>(b1);
                    seq[2] = static_cast<char>(b2);
                    seq[3] = static_cast<char>(b3);
                    for (const size_t before : {13u, 61u}) one(before, {seq, 4}, 67);
                }
            }
        }
    }
    // a sequence cut short, then ASCII of every length up to beyond two 64-byte blocks, from every distance
    static constexpr std::string_view kOpen[] = {"\xC3", "\xE2\x82", "\xE2", "\xF0\x9F\x98", "\xF0\x9F", "\xF0",
                                                 "\xC3\xA9", "\xE2\x82\xAC", "\xF0\x9F\x98\x80"};
    for (size_t before = 0; before < 140; ++before) {
        for (const std::string_view sequence : kOpen) {
            for (size_t after = 0; after < 140; after += (after < 20 ? 1 : 7)) one(before, sequence, after);
        }
    }
    std::printf("  UTF-8: %zu strings with every 2-byte and the corners of 3- and 4-byte sequences around the block\n"
                "    edges, and cut sequences before ASCII of every length: accepted exactly when valid\n", texts);
}

// ---- numbers --------------------------------------------------------------------------------------------------

void numbers_vs_strtod() {
    test::Random random(0x5EED'0002);
    Document document;
    size_t integers = 0, doubles = 0, rejected = 0;
    std::string text;
    const auto digits = [&](size_t n, bool lead_nonzero) {
        for (size_t i = 0; i < n; ++i) text += static_cast<char>('0' + (i == 0 && lead_nonzero ? 1 + random.below(9) : random.below(10)));
    };
    const size_t rounds = 600000;
    for (size_t round = 0; round < rounds; ++round) {
        text.clear();
        if (random.chance(40)) text += '-';
        // integer part: 0, or 1 to 25 digits, sometimes exactly 19 or 20 (the edge of the exact fast path)
        const size_t kind = random.below(10);
        if (kind == 0) text += '0';
        else digits(kind == 1 ? 19 : kind == 2 ? 20 : kind < 6 ? 1 + random.below(17) : 1 + random.below(25), true);
        bool real = false;
        if (random.chance(60)) {
            text += '.';
            digits(random.chance(10) ? 20 + random.below(30) : 1 + random.below(18), false);
            real = true;
        }
        if (random.chance(50)) {
            text += random.chance(50) ? 'e' : 'E';
            if (random.chance(60)) text += random.chance(50) ? '-' : '+';
            const size_t e = random.below(10);
            text += std::to_string(e < 5 ? random.below(23) : e < 8 ? random.below(330) : random.below(100000));
            real = true;
        }
        std::snprintf(test::context, sizeof test::context, "number %s", text.c_str());
        const std::string_view placed = guarded().place(text);
        const bool ok = document.parse(placed);
        if (!real) {
            errno = 0;
            const long long expected = std::strtoll(text.c_str(), nullptr, 10);
            if (errno == 0) {
                CHECK(ok && document.root().is_int64() && document.root().as_int64() == expected);
            } else {
                // beyond int64: kept as its digits while it fits a double
                const double d = std::strtod(text.c_str(), nullptr);
                if (d - d == 0) CHECK(ok && document.root().integer_text() == text);
                else CHECK(!ok && document.error().code == Errc::number_out_of_range);
            }
            ++integers;
            continue;
        }
        const double expected = std::strtod(text.c_str(), nullptr);
        if (expected - expected != 0) {   // infinite: refused
            CHECK(!ok && document.error().code == Errc::number_out_of_range);
            ++rejected;
            continue;
        }
        CHECK(ok && document.root().is_real());
        const double got = document.root().as_double();
        uint64_t a, b;
        std::memcpy(&a, &got, 8);
        std::memcpy(&b, &expected, 8);
        CHECK(a == b);
        ++doubles;
    }
    std::printf("  numbers: %zu integers and %zu doubles read exactly as strtoll and strtod read them, %zu beyond the\n"
                "    range of a double refused\n", integers, doubles, rejected);
}

// ---- repeated keys -------------------------------------------------------------------------------------------

void repeated_keys() {
    Document document;
    // 70000 members with one key: the sorting path; the first place keeps the last value
    std::string text = "{";
    for (int i = 0; i < 70000; ++i) text += (i != 0 ? ",\"k\":" : "\"k\":") + std::to_string(i);
    text += ",\"z\":true}";
    CHECK(document.parse(text) && document.root().size() == 2 && document.root().members()[0].key == "k" &&
          document.root()["k"].as_int64() == 69999 && document.root().members()[1].key == "z");
    // two keys taking turns, one of them escaped differently each time
    text = "{";
    for (int i = 0; i < 1000; ++i) text += std::string(i != 0 ? "," : "") + (i % 2 == 0 ? "\"ab\":" : (i % 4 == 1 ? "\"\\u0061b\":" : "\"a\\u0062\":")) + std::to_string(i);
    text += ",\"x\":0}";
    CHECK(document.parse(text) && document.root().size() == 2 && document.root()["ab"].as_int64() == 999);
    // the most members the node limit allows, all keys distinct, is still read
    text = "{";
    for (int i = 0; i < 1 << 19; ++i) text += (i != 0 ? ",\"" : "\"") + std::to_string(i) + "\":0";
    text += "}";
    CHECK(document.parse(text, {.max_nodes = 1u << 20}) && document.root().size() == 1u << 19);
    CHECK(!document.parse(text, {.max_nodes = (1u << 20) - 1}) && document.error().code == Errc::too_many_nodes);
    std::printf("  repeated keys: 70000 of one key, two keys spelled three ways, 2^19 distinct keys at the node limit\n");
}

}  // namespace

void test_attack() {
    std::printf("attack: the reader against independent references\n");
    strings();
    utf8_edges();
    numbers_vs_strtod();
    repeated_keys();
}
