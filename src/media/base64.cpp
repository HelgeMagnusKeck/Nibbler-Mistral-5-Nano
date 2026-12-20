// base64.cpp - base64 and data: URLs, the form in which OpenAI-style requests carry pictures ("image_url": {"url":
// "data:image/png;base64,..."}). A table lookup per character; whitespace is skipped because some clients wrap lines.
#include <array>
#include <cctype>

#include "src/media/media.h"

namespace fp4::media {

namespace {

constexpr uint8_t kSkip = 0xFE;   // whitespace
constexpr uint8_t kBad = 0xFF;

constexpr std::array<uint8_t, 256> make_table() {
    std::array<uint8_t, 256> t{};
    for (auto& v : t) v = kBad;
    for (int i = 0; i < 26; ++i) {
        t[size_t('A' + i)] = uint8_t(i);
        t[size_t('a' + i)] = uint8_t(26 + i);
    }
    for (int i = 0; i < 10; ++i) t[size_t('0' + i)] = uint8_t(52 + i);
    t['+'] = 62;
    t['/'] = 63;
    t['-'] = 62;   // URL-safe alphabet
    t['_'] = 63;
    t[' '] = t['\t'] = t['\r'] = t['\n'] = t['\f'] = t['\v'] = kSkip;
    return t;
}
constexpr std::array<uint8_t, 256> kTable = make_table();

int hex_value(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

std::string lower(std::string_view s) {
    std::string out(s);
    for (char& c : out) c = char(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
    return s;
}

}  // namespace

Result<std::vector<uint8_t>> decode_base64(std::string_view text) {
    std::vector<uint8_t> out;
    out.reserve(text.size() / 4 * 3 + 3);
    uint32_t acc = 0;
    int have = 0;      // sextets in acc
    size_t pad = 0;    // '=' seen
    for (size_t i = 0; i < text.size(); ++i) {
        const auto c = static_cast<unsigned char>(text[i]);
        if (c == '=') {
            ++pad;
            continue;
        }
        const uint8_t v = kTable[c];
        if (v == kSkip) continue;
        if (v == kBad) return fail("base64: character 0x{:02x} at offset {} is not base64", unsigned(c), i);
        if (pad) return fail("base64: data after '=' padding at offset {}", i);
        acc = (acc << 6) | v;
        if (++have == 4) {
            out.push_back(uint8_t(acc >> 16));
            out.push_back(uint8_t(acc >> 8));
            out.push_back(uint8_t(acc));
            acc = 0;
            have = 0;
        }
    }
    // A last group of 2 or 3 characters carries 1 or 2 bytes; padding, if present, must complete it to 4.
    if (have == 1) return fail("base64: the text ends with a lone character (truncated data)");
    if (pad && (pad > 2 || have + pad != 4)) return fail("base64: wrong '=' padding");
    if (have == 2) {
        out.push_back(uint8_t(acc >> 4));
    } else if (have == 3) {
        out.push_back(uint8_t(acc >> 10));
        out.push_back(uint8_t(acc >> 2));
    }
    return out;
}

Result<DataUrl> parse_data_url(std::string_view url) {
    if (url.size() < 5 || lower(url.substr(0, 5)) != "data:") return fail("not a data: URL");
    const size_t comma = url.find(',');
    if (comma == std::string_view::npos) return fail("data: URL without ','");
    std::string_view meta = url.substr(5, comma - 5);
    const std::string_view data = url.substr(comma + 1);

    DataUrl out;
    bool base64 = false;
    // The first field is the media type (may be empty); then ;name=value parameters; ;base64 last.
    size_t pos = 0;
    bool first = true;
    while (pos <= meta.size()) {
        const size_t semi = meta.find(';', pos);
        const std::string_view field = trim(meta.substr(pos, semi == std::string_view::npos ? meta.size() - pos
                                                                                             : semi - pos));
        if (first) {
            out.mime = lower(field);
            first = false;
        } else if (lower(field) == "base64") {
            base64 = true;
        }
        if (semi == std::string_view::npos) break;
        pos = semi + 1;
    }
    if (base64) {
        auto bytes = decode_base64(data);
        if (!bytes) return fail_with("data: URL", bytes.error());
        out.bytes = std::move(*bytes);
        return out;
    }
    out.bytes.reserve(data.size());
    for (size_t i = 0; i < data.size(); ++i) {
        if (data[i] == '%' && i + 2 < data.size() && hex_value(data[i + 1]) >= 0 && hex_value(data[i + 2]) >= 0) {
            out.bytes.push_back(uint8_t(hex_value(data[i + 1]) * 16 + hex_value(data[i + 2])));
            i += 2;
        } else {
            out.bytes.push_back(static_cast<uint8_t>(data[i]));
        }
    }
    return out;
}

}  // namespace fp4::media
