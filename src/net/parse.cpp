// parse.cpp - request heads and chunk framing, byte by byte and strict: what is not plainly HTTP/1.1 is refused,
// because a lenient parser behind a proxy is how requests get smuggled. Nothing here reads outside the range it
// is given, whatever the bytes are.
#include "src/net/parse.h"

#include <array>
#include <cstring>

namespace fp4::net {
namespace detail {
namespace {

constexpr uint8_t kTokenChar = 1;  // RFC 9110 5.6.2 tchar
constexpr uint8_t kFieldChar = 2;  // HTAB, SP, visible ASCII, obs-text

constexpr std::array<uint8_t, 256> kClass = [] {
    std::array<uint8_t, 256> t{};
    for (unsigned c = 0; c < 256; ++c) {
        const bool alnum = (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
        t[c] = uint8_t((alnum ? kTokenChar : 0) | ((c == '\t' || (c >= 0x20 && c != 0x7f)) ? kFieldChar : 0));
    }
    for (const char c : std::string_view("!#$%&'*+-.^_`|~")) t[static_cast<unsigned char>(c)] |= kTokenChar;
    return t;
}();

inline bool is_token(char c) noexcept { return (kClass[static_cast<unsigned char>(c)] & kTokenChar) != 0; }
inline bool is_field(char c) noexcept { return (kClass[static_cast<unsigned char>(c)] & kFieldChar) != 0; }
inline bool is_blank(char c) noexcept { return c == ' ' || c == '\t'; }
inline bool is_digit(char c) noexcept { return c >= '0' && c <= '9'; }
inline char lower(char c) noexcept { return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + 32) : c; }

inline int hex_value(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    const char l = lower(c);
    return (l >= 'a' && l <= 'f') ? l - 'a' + 10 : -1;
}

// a in any case against b, which is lower case already
bool equals_lower(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (lower(a[i]) != b[i]) return false;
    return true;
}

bool to_method(std::string_view t, Method& m) noexcept {
    static constexpr struct {
        std::string_view name;
        Method method;
    } kMethods[] = {{"GET", Method::kGet},       {"POST", Method::kPost},       {"HEAD", Method::kHead},
                    {"OPTIONS", Method::kOptions}, {"PUT", Method::kPut},       {"DELETE", Method::kDelete},
                    {"PATCH", Method::kPatch}};
    for (const auto& k : kMethods)
        if (t == k.name) {
            m = k.method;
            return true;
        }
    return false;
}

// Digits only: no sign, no blanks, no list. 19 digits always fit into 64 bits.
bool to_length(std::string_view v, uint64_t& out) noexcept {
    if (v.empty() || v.size() > 19) return false;
    uint64_t n = 0;
    for (const char c : v) {
        if (!is_digit(c)) return false;
        n = n * 10 + static_cast<uint64_t>(c - '0');
    }
    out = n;
    return true;
}

// "close" among the comma-separated options of a Connection field
bool has_close(std::string_view v) noexcept {
    while (!v.empty()) {
        const size_t comma = v.find(',');
        std::string_view item = v.substr(0, comma);
        while (!item.empty() && is_blank(item.front())) item.remove_prefix(1);
        while (!item.empty() && is_blank(item.back())) item.remove_suffix(1);
        if (equals_lower(item, "close")) return true;
        if (comma == std::string_view::npos) break;
        v.remove_prefix(comma + 1);
    }
    return false;
}

// Splits the request target into path and query. The origin form is what clients send; the absolute form must be
// accepted too (RFC 9112 3.2.2), and "*" is for OPTIONS only.
bool split_target(std::string_view target, Method method, Request& req) noexcept {
    std::string_view rest = target;
    if (rest.front() != '/') {
        if (rest == "*") {
            req.path = rest;
            return method == Method::kOptions;
        }
        size_t scheme = 0;
        if (rest.size() > 7 && equals_lower(rest.substr(0, 7), "http://")) scheme = 7;
        else if (rest.size() > 8 && equals_lower(rest.substr(0, 8), "https://")) scheme = 8;
        if (scheme == 0) return false;
        rest.remove_prefix(scheme);
        const size_t start = rest.find_first_of("/?");
        if (start == 0) return false;  // no host
        if (start == std::string_view::npos || rest[start] == '?') {
            req.path = "/";
            req.query = start == std::string_view::npos ? std::string_view() : rest.substr(start + 1);
            return true;
        }
        rest.remove_prefix(start);
    }
    const size_t q = rest.find('?');
    req.path = rest.substr(0, q);
    req.query = q == std::string_view::npos ? std::string_view() : rest.substr(q + 1);
    return true;
}

}  // namespace

int find_head_end(const char* data, uint32_t size, const Limits& limits, HeadScan& scan) noexcept {
    // A request starts with its method. Anything else, a TLS handshake for one, is refused at its first byte
    // and not after the time a slow head is given.
    if (size != 0 && !is_token(data[0])) return -400;
    uint32_t i = scan.pos;
    while (i < size) {
        const void* const hit = std::memchr(data + i, '\n', size - i);
        if (hit == nullptr) {
            i = size;
            break;
        }
        const uint32_t nl = static_cast<uint32_t>(static_cast<const char*>(hit) - data);
        if (nl == 0 || data[nl - 1] != '\r') return -400;  // a bare LF does not end a line here
        if (!scan.first_line) {
            if (nl - 1 > limits.max_request_line) return -414;
            scan.first_line = true;
        }
        if (nl >= 3 && data[nl - 2] == '\n' && data[nl - 3] == '\r') {
            const uint32_t length = nl + 1;
            return length > limits.max_header_bytes ? -431 : static_cast<int>(length);
        }
        i = nl + 1;
    }
    scan.pos = i;
    // The CR of the request line may be the last byte so far, hence the + 1.
    if (!scan.first_line && size > limits.max_request_line + 1) return -414;
    if (size >= limits.max_header_bytes) return -431;
    return 0;
}

int parse_head(char* data, uint32_t size, const Limits& limits, Request& req, Header* headers, Head& head) noexcept {
    char* p = data;
    char* const end = data + size;

    // request-line = method SP request-target SP HTTP-version CRLF
    const char* const method_begin = p;
    while (p < end && is_token(*p)) ++p;
    if (p == method_begin || p == end || *p != ' ') return 400;
    const std::string_view method_text(method_begin, static_cast<size_t>(p - method_begin));
    ++p;
    const char* const target_begin = p;
    while (p < end && *p > 0x20 && *p < 0x7f) ++p;  // visible ASCII only: char is signed, so bytes above 127 stop too
    if (p == target_begin || p == end || *p != ' ') return 400;
    req.target = std::string_view(target_begin, static_cast<size_t>(p - target_begin));
    ++p;
    if (end - p < 10) return 400;
    if (std::memcmp(p, "HTTP/", 5) != 0 || !is_digit(p[5]) || p[6] != '.' || !is_digit(p[7])) return 400;
    if (p[8] != '\r' || p[9] != '\n') return 400;
    if (p[5] != '1' || (p[7] != '0' && p[7] != '1')) return 505;
    req.http_minor = static_cast<uint8_t>(p[7] - '0');
    p += 10;

    const bool known_method = to_method(method_text, req.method);

    // *( field-name ":" OWS field-value OWS CRLF ) CRLF
    uint32_t count = 0;
    uint32_t hosts = 0;
    bool has_length = false;
    for (;;) {
        if (end - p < 2) return 400;
        if (p[0] == '\r' && p[1] == '\n') break;
        char* const name_begin = p;
        while (p < end && is_token(*p)) {
            *p = lower(*p);
            ++p;
        }
        // No blank before the colon and no continuation lines: both are refused, as RFC 9112 5 asks of a server.
        if (p == name_begin || p == end || *p != ':') return 400;
        const std::string_view name(name_begin, static_cast<size_t>(p - name_begin));
        ++p;
        while (p < end && is_blank(*p)) ++p;
        const char* const value_begin = p;
        while (p < end && is_field(*p)) ++p;
        if (end - p < 2 || p[0] != '\r' || p[1] != '\n') return 400;
        const char* value_end = p;
        while (value_end > value_begin && is_blank(value_end[-1])) --value_end;
        const std::string_view value(value_begin, static_cast<size_t>(value_end - value_begin));
        p += 2;

        if (count == limits.max_headers) return 431;
        headers[count++] = Header{name, value};

        switch (name.size()) {
        case 4:
            if (name == "host") ++hosts;
            break;
        case 6:
            if (name == "expect") {
                if (!equals_lower(value, "100-continue")) return 417;
                head.expect_continue = true;
            }
            break;
        case 10:
            if (name == "connection" && has_close(value)) head.close = true;
            break;
        case 13:
            if (name == "authorization" && head.authorization.data() == nullptr) head.authorization = value;
            break;
        case 14:
            if (name == "content-length") {
                // A second Content-Length is how two parsers come to disagree about where a request ends.
                if (has_length || !to_length(value, head.content_length)) return 400;
                has_length = true;
            }
            break;
        case 17:
            if (name == "transfer-encoding") {
                if (head.chunked) return 400;
                if (!equals_lower(value, "chunked")) return 501;  // no other coding is implemented
                head.chunked = true;
            }
            break;
        default:
            break;
        }
    }
    head.count = count;

    if (!known_method) return 501;
    if (head.chunked && (has_length || req.http_minor == 0)) return 400;
    if (req.http_minor == 1 && hosts != 1) return 400;  // RFC 9112 3.2
    if (req.http_minor == 0) head.expect_continue = false;  // RFC 9110 10.1.1: ignore it from HTTP/1.0
    if (!split_target(req.target, req.method, req)) return 400;
    return 0;
}

namespace {
enum : uint8_t {
    kSize,          // hex digits of a chunk size
    kExtension,     // after ';' up to the CR
    kSizeLf,        // the LF that ends the size line
    kPayload,       // chunk data: the caller takes it
    kPayloadCr,     // the CR after chunk data
    kPayloadLf,
    kTrailerStart,  // after the last chunk: at the start of a trailer field or of the final CRLF
    kTrailer,       // inside a trailer field
    kTrailerLf,
    kEndLf,         // the LF of the final CRLF
    kEnd,
    kBroken,
};
constexpr uint32_t kMaxSizeLine = 256;  // nobody needs chunk extensions; this bounds them and leading zeros
constexpr uint32_t kMaxTrailer = 8 * 1024;
}  // namespace

Chunk ChunkDecoder::next(const char*& p, const char* end) noexcept {
    const auto bad = [this] {
        state = kBroken;
        return Chunk::kBad;
    };
    for (;;) {
        if (state == kPayload) {
            if (remaining != 0) return Chunk::kData;
            state = kPayloadCr;
        }
        if (state == kEnd) return Chunk::kDone;
        if (state == kBroken) return Chunk::kBad;
        if (p == end) return Chunk::kMore;
        const char c = *p++;
        switch (state) {
        case kSize: {
            if (++line > kMaxSizeLine) return bad();
            const int digit = hex_value(c);
            if (digit >= 0) {
                if ((remaining >> 60) != 0) return bad();  // would not fit into 64 bits
                remaining = (remaining << 4) | static_cast<uint64_t>(digit);
                any = true;
            } else if (!any) {
                return bad();
            } else if (c == ';') {
                state = kExtension;
            } else if (c == '\r') {
                state = kSizeLf;
            } else {
                return bad();
            }
            break;
        }
        case kExtension:
            if (++line > kMaxSizeLine) return bad();
            if (c == '\r') state = kSizeLf;
            else if (!is_field(c)) return bad();
            break;
        case kSizeLf:
            if (c != '\n') return bad();
            line = 0;
            any = false;
            state = remaining != 0 ? kPayload : kTrailerStart;
            break;
        case kPayloadCr:
            if (c != '\r') return bad();
            state = kPayloadLf;
            break;
        case kPayloadLf:
            if (c != '\n') return bad();
            state = kSize;
            break;
        case kTrailerStart:
            if (c == '\r') {
                state = kEndLf;
                break;
            }
            state = kTrailer;
            [[fallthrough]];
        case kTrailer:
            if (++trailer > kMaxTrailer) return bad();
            if (c == '\r') state = kTrailerLf;
            else if (!is_field(c)) return bad();
            break;
        case kTrailerLf:
            if (c != '\n') return bad();
            state = kTrailerStart;
            break;
        case kEndLf:
            if (c != '\n') return bad();
            state = kEnd;
            return Chunk::kDone;
        default:
            return bad();
        }
    }
}

bool valid_field_value(std::string_view text, size_t max) noexcept {
    if (text.size() > max) return false;
    for (const char c : text)
        if (!is_field(c)) return false;
    return true;
}

bool valid_token(std::string_view text) noexcept {
    if (text.empty()) return false;
    for (const char c : text)
        if (!is_token(c)) return false;
    return true;
}

}  // namespace detail

std::string_view Request::header(std::string_view name) const noexcept {
    for (const Header& h : headers)
        if (detail::equals_lower(name, h.name)) return h.value;
    return {};
}

std::string_view Request::query_value(std::string_view key) const noexcept {
    std::string_view rest = query;
    while (!rest.empty()) {
        const size_t amp = rest.find('&');
        const std::string_view pair = rest.substr(0, amp);
        const size_t eq = pair.find('=');
        if (pair.substr(0, eq) == key && !key.empty())
            return eq == std::string_view::npos ? pair.substr(pair.size()) : pair.substr(eq + 1);
        if (amp == std::string_view::npos) break;
        rest.remove_prefix(amp + 1);
    }
    return {};
}

size_t percent_decode(char* text, size_t size, bool plus_is_space) noexcept {
    size_t out = 0;
    for (size_t i = 0; i < size; ++i) {
        char c = text[i];
        if (c == '%' && size - i > 2) {
            const int hi = detail::hex_value(text[i + 1]);
            const int lo = detail::hex_value(text[i + 2]);
            if (hi >= 0 && lo >= 0) {
                c = static_cast<char>(hi * 16 + lo);
                i += 2;
            }
        } else if (c == '+' && plus_is_space) {
            c = ' ';
        }
        text[out++] = c;
    }
    return out;
}

}  // namespace fp4::net
