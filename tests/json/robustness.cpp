// robustness.cpp - arbitrary bytes. Noise, JSON-shaped noise and damaged documents must not fault and must not
// touch memory outside their buffers: every text lies against pages that cannot be accessed. Whatever the
// reader accepts must print and read back unchanged. The writer is driven with random calls into buffers of
// random size and checked against the reader and the printer.
#include "src/json/json.h"
#include "src/json/writer.h"
#include "tests/json/check.h"

#include <cmath>
#include <cstring>

using namespace fp4::json;
using namespace std::string_view_literals;

namespace {

struct Tally {
    size_t accepted = 0;
    size_t rejected = 0;
    size_t by_code[32] = {};
};

// Parses one text; accepted ones are printed, read again and printed again.
void feed(std::string_view input, test::Random& random, Tally& tally) {
    static const test::Guarded memory(1 << 16);
    static Document document, again;
    static std::string out, second;
    // Mostly against the page behind, where a read past the end faults; sometimes against the page in front.
    std::string_view text;
    if (random.below(4) == 0) {
        std::memcpy(memory.head(), input.data(), input.size());
        text = {memory.head(), input.size()};
    } else {
        text = memory.place(input);
    }
    test::input = text;
    ParseOptions options;
    if (random.below(8) == 0) {   // tight limits reach the code that enforces them
        options.max_depth = static_cast<uint32_t>(random.below(6));
        options.max_nodes = static_cast<uint32_t>(random.below(24));
    }
    if (!document.parse(text, options)) {
        ++tally.rejected;
        ++tally.by_code[static_cast<size_t>(document.error().code) % std::size(tally.by_code)];
        CHECK(document.error().code != Errc::ok && document.error().offset <= text.size() && document.root().is_null());
        return;
    }
    ++tally.accepted;
    for (const bool ascii : {false, true}) {
        out.clear();
        CHECK(dump(document.root(), out, {.ensure_ascii = ascii}) == Errc::ok);
        CHECK(again.parse(out));
        second.clear();
        CHECK(dump(again.root(), second, {.ensure_ascii = ascii}) == Errc::ok);
        CHECK(second == out);
    }
}

constexpr std::string_view kPieces[] = {
    "{"sv,       "}"sv,      "["sv,          "]"sv,       ","sv,        ":"sv,          "\""sv,        "\\"sv,
    " "sv,       "\n"sv,     "\t"sv,         "0"sv,       "1"sv,        "9"sv,          "-"sv,         "+"sv,
    "."sv,       "e"sv,      "E"sv,          "true"sv,    "false"sv,    "null"sv,       "\"a\""sv,     "\"\""sv,
    "\\u"sv,     "\\n"sv,    "\\\""sv,       "d83d"sv,    "\\ud83d"sv,  "\\ude00"sv,    "00e9"sv,      "\xC3\xA9"sv,
    "\xE4\xB8\xAD"sv, "\xF0\x9F\x98\x80"sv, "\xFF"sv,  "\x80"sv,     "\xED\xA0\x80"sv, "\x00"sv,     "\x1f"sv,
    "abc"sv,     "1e5"sv,    "1.5"sv,        "123456789012345678901234567890"sv,       "[]"sv,        "{}"sv,
    "{\"k\":"sv, "[1,"sv,    "\xEF\xBB\xBF"sv, "/"sv,     "x"sv,        "0123456789abcdef"sv,          "\x7f"sv,
    "1e400"sv,   "\\\\"sv,   "\"k\":"sv,     "-0"sv,      "0.0"sv,      "\xC3"sv,       "\xE4\xB8"sv,  "tru"sv,
};

constexpr std::string_view kStringPieces[] = {
    "abc"sv,    "\\n"sv,    "\\\""sv,     "\\\\"sv,      "\\u00e9"sv,          "\\ud83d\\ude00"sv, "\\ud83d"sv, "\\ude00"sv,
    "\xC3\xA9"sv, "\xE4\xB8\xAD"sv, "\xF0\x9F\x98\x80"sv, " "sv,  "0123456789abcdef"sv, "\\/"sv,            "\\u0000"sv, "\x7f"sv,
    "x"sv,      "\\t\\t"sv, "key"sv,      "\\u0041"sv,   "\\r\\n"sv,           "\\b\\f"sv,         "/"sv,       "\\uD83D\\uDE00"sv,
};

void random_string(test::Random& random, std::string& out) {
    out += '"';
    for (size_t n = random.below(random.below(8) == 0 ? 30 : 5); n > 0; --n) out += kStringPieces[random.below(std::size(kStringPieces))];
    out += '"';
}

void random_space(test::Random& random, std::string& out) {
    if (random.below(6) == 0) out += " \n\t\r  "sv.substr(0, random.below(6));
}

// A valid JSON text, built at random.
void random_document(test::Random& random, std::string& out, int depth) {
    random_space(random, out);
    switch (random.below(depth > 0 ? 11 : 7)) {
    case 0: out += "null"; break;
    case 1: out += random.below(2) != 0 ? "true" : "false"; break;
    case 2: {
        if (random.below(3) == 0) out += '-';
        out += static_cast<char>('1' + random.below(9));
        for (size_t n = random.below(random.below(6) == 0 ? 30 : 6); n > 0; --n) out += static_cast<char>('0' + random.below(10));
        break;
    }
    case 3: {
        if (random.below(3) == 0) out += '-';
        out += std::to_string(random.below(1000)) + "." + std::to_string(random.below(100000));
        if (random.below(3) == 0) out += (random.below(2) != 0 ? "e" : "E-") + std::to_string(random.below(310));
        break;
    }
    case 4:
    case 5:
    case 6: random_string(random, out); break;
    case 7:
    case 8: {
        out += '[';
        for (size_t n = random.below(5), i = 0; i < n; ++i) {
            if (i != 0) out += ',';
            random_document(random, out, depth - 1);
        }
        random_space(random, out);
        out += ']';
        break;
    }
    default: {
        out += '{';
        for (size_t n = random.below(5), i = 0; i < n; ++i) {
            if (i != 0) out += ',';
            random_space(random, out);
            random_string(random, out);
            random_space(random, out);
            out += ':';
            random_document(random, out, depth - 1);
        }
        random_space(random, out);
        out += '}';
        break;
    }
    }
    random_space(random, out);
}

void damage(test::Random& random, std::string& text) {
    for (size_t edits = 1 + random.below(3); edits > 0 && !text.empty(); --edits) {
        const size_t at = random.below(text.size());
        switch (random.below(6)) {
        case 0: text.erase(at, 1 + random.below(4)); break;
        case 1: text.insert(at, kPieces[random.below(std::size(kPieces))]); break;
        case 2: text.replace(at, 1, kPieces[random.below(std::size(kPieces))]); break;
        case 3: text[at] = static_cast<char>(text[at] ^ (1 << random.below(8))); break;
        case 4: text.resize(at); break;
        default: text.insert(at, text.substr(at, 1 + random.below(20))); break;
        }
    }
}

double random_double(test::Random& random) {
    const uint64_t bits = random.next();
    double value;
    std::memcpy(&value, &bits, sizeof value);
    return std::isfinite(value) ? value : 0.5;
}

// A random valid value through the writer's calls.
void random_write(Writer& w, test::Random& random, int depth) {
    switch (random.below(depth > 0 ? 12 : 8)) {
    case 0: w.null(); break;
    case 1: w.boolean(random.below(2) != 0); break;
    case 2: w.integer(static_cast<int64_t>(random.next()) >> random.below(64)); break;
    case 3: w.unsigned_integer(random.next() >> random.below(64)); break;
    case 4: w.number(random.below(4) == 0 ? static_cast<double>(random.below(1000)) / 8 : random_double(random)); break;
    case 5:
    case 6:
    case 7: w.string(test::random_text(random, random.below(random.below(10) == 0 ? 400 : 20), true)); break;
    case 8:
    case 9:
        w.begin_array();
        for (size_t n = random.below(5); n > 0; --n) random_write(w, random, depth - 1);
        w.end_array();
        break;
    default:
        w.begin_object();
        for (size_t n = random.below(5), i = 0; i < n; ++i) {
            w.key(std::to_string(i) + test::random_text(random, random.below(6), true));   // the digit keeps keys apart
            random_write(w, random, depth - 1);
        }
        w.end_object();
        break;
    }
}

}  // namespace

void test_robustness() {
    std::printf("robustness\n");
    test::Random random(20261207);
    Tally tally;
    std::string text;

    std::snprintf(test::context, sizeof test::context, "parsing random bytes");
    char noise[256];
    for (int i = 0; i < 300000; ++i) {
        const size_t n = random.below(i % 16 == 0 ? 200 : 24);
        for (size_t k = 0; k < n; ++k) noise[k] = static_cast<char>(random.next());
        feed({noise, n}, random, tally);
    }
    const size_t after_noise = tally.accepted + tally.rejected;

    std::snprintf(test::context, sizeof test::context, "parsing random pieces of JSON");
    for (int i = 0; i < 400000; ++i) {
        text.clear();
        for (size_t n = random.below(i % 8 == 0 ? 60 : 12); n > 0; --n) text += kPieces[random.below(std::size(kPieces))];
        feed(text, random, tally);
    }
    const size_t after_pieces = tally.accepted + tally.rejected;

    std::snprintf(test::context, sizeof test::context, "parsing random documents, whole and damaged");
    for (int i = 0; i < 500000; ++i) {
        text.clear();
        random_document(random, text, static_cast<int>(random.below(6)));
        if (i % 3 != 0) damage(random, text);
        if (text.size() > 60000) continue;
        feed(text, random, tally);
    }
    const size_t total = tally.accepted + tally.rejected;
    test::input = {};
    std::printf("  reader: %zu texts of random bytes, %zu of random JSON pieces, %zu random documents (two of three damaged):\n"
                "  no fault, no access outside the text; %zu accepted, each printed, read again and printed again unchanged\n",
                after_noise, after_pieces - after_noise, total - after_pieces, tally.accepted);
    std::printf("  rejected %zu:", tally.rejected);
    size_t reasons = 0;
    for (size_t code = 0; code < std::size(tally.by_code); ++code) {
        if (tally.by_code[code] == 0) continue;
        std::printf("%s %zu x \"%s\"", reasons++ % 2 == 0 ? "\n   " : ",", tally.by_code[code], message(static_cast<Errc>(code)));
    }
    std::printf("\n");
    // every reason a text can be rejected for was met, except the two that need gigabytes
    for (size_t code = static_cast<size_t>(Errc::unexpected_end); code <= static_cast<size_t>(Errc::too_many_nodes); ++code) {
        CHECK(tally.by_code[code] != 0);
    }

    // The writer: the same random calls once into a large buffer and once into one of random size.
    static const test::Guarded memory(1 << 20);
    static char large[1 << 20];
    Document document;
    std::string printed;
    size_t fitted = 0, cut = 0;
    for (uint64_t seed = 1; seed <= 150000; ++seed) {
        std::snprintf(test::context, sizeof test::context, "writing random values, seed %llu", static_cast<unsigned long long>(seed));
        test::Random first(seed);
        Writer reference(large, sizeof large);
        random_write(reference, first, static_cast<int>(seed % 5));
        CHECK(reference.ok());
        const std::string_view expected = reference.view();
        // what the writer wrote is what the reader reads and the printer prints in the compact form
        CHECK(document.parse(expected));
        printed.clear();
        CHECK(dump(document.root(), printed, {.ensure_ascii = false, .item_separator = ",", .key_separator = ":"}) == Errc::ok);
        CHECK(printed == expected);

        const size_t capacity = random.below(4) == 0 ? expected.size() + random.below(3) : random.below(expected.size() + 20);
        test::Random second(seed);
        Writer tight(memory.tail(capacity), capacity);
        random_write(tight, second, static_cast<int>(seed % 5));
        CHECK(tight.ok() == (capacity >= expected.size()) && tight.size() <= capacity);
        CHECK(expected.substr(0, tight.size()) == tight.view());
        if (tight.ok()) ++fitted;
        else ++cut;
    }
    std::printf("  writer: %zu random values: read back and printed again byte for byte; into buffers of random size\n"
                "  %zu fitted, %zu did not and failed without writing past the end\n",
                fitted + cut, fitted, cut);
}
