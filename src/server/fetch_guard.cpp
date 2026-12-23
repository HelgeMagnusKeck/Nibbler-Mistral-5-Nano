// fetch_guard.cpp - the address rules of fetch_guard.h: the IANA special-purpose registries for IPv4 and IPv6 as
// tables of prefixes, a parser for hosts written as addresses, and libcurl's proxy choice from the environment.
#include "src/server/fetch_guard.h"

#include <algorithm>
#include <array>
#include <cstring>

namespace fp4::server {

namespace {

char lower(char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; }

bool equal_ci(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (lower(a[i]) != lower(b[i])) return false;
    return true;
}

// The first `bits` bits of a and b agree.
bool same_prefix(const uint8_t* a, const uint8_t* b, int bits) {
    for (int i = 0; bits > 0; ++i, bits -= 8) {
        const int n = bits >= 8 ? 8 : bits;
        const auto mask = static_cast<uint8_t>(0xFF00 >> n);
        if ((a[i] & mask) != (b[i] & mask)) return false;
    }
    return true;
}

struct Range4 {
    uint8_t net[4];
    int bits;
    AddressKind kind;
};

// IANA IPv4 Special-Purpose Address Registry (RFC 6890 and later), the ranges a public server never is.
constexpr Range4 kRanges4[] = {
    {{0, 0, 0, 0}, 8, AddressKind::kUnspecified},        // "this network"
    {{10, 0, 0, 0}, 8, AddressKind::kPrivate},
    {{100, 64, 0, 0}, 10, AddressKind::kShared},
    {{127, 0, 0, 0}, 8, AddressKind::kLoopback},
    {{169, 254, 0, 0}, 16, AddressKind::kLinkLocal},
    {{172, 16, 0, 0}, 12, AddressKind::kPrivate},
    {{192, 0, 0, 0}, 24, AddressKind::kReserved},        // IETF protocol assignments
    {{192, 0, 2, 0}, 24, AddressKind::kReserved},        // documentation
    {{192, 88, 99, 0}, 24, AddressKind::kReserved},      // 6to4 relay anycast, deprecated
    {{192, 168, 0, 0}, 16, AddressKind::kPrivate},
    {{198, 18, 0, 0}, 15, AddressKind::kReserved},       // benchmarking
    {{198, 51, 100, 0}, 24, AddressKind::kReserved},     // documentation
    {{203, 0, 113, 0}, 24, AddressKind::kReserved},      // documentation
    {{224, 0, 0, 0}, 4, AddressKind::kMulticast},
    {{240, 0, 0, 0}, 4, AddressKind::kReserved},         // and 255.255.255.255, the broadcast
};

struct Range6 {
    uint8_t net[16];
    int bits;
    AddressKind kind;
};

// The special-purpose ranges inside 2000::/3 (everything outside it is not global unicast and never public).
constexpr Range6 kRanges6[] = {
    {{0x20, 0x01, 0x00, 0x00}, 32, AddressKind::kReserved},         // Teredo
    {{0x20, 0x01, 0x00, 0x02, 0x00, 0x00}, 48, AddressKind::kReserved},   // benchmarking
    {{0x20, 0x01, 0x00, 0x10}, 28, AddressKind::kReserved},         // ORCHID
    {{0x20, 0x01, 0x0d, 0xb8}, 32, AddressKind::kReserved},         // documentation
    {{0x3f, 0xff}, 20, AddressKind::kReserved},                     // documentation (RFC 9637)
};

// Digits of one IPv4 part as inet_aton reads them: 0x.. hex, 0.. octal, else decimal; false past 32 bits.
bool ipv4_part(std::string_view s, uint64_t& v) {
    int base = 10;
    if (s.size() > 2 && s[0] == '0' && lower(s[1]) == 'x') {
        base = 16;
        s.remove_prefix(2);
    } else if (s.size() > 1 && s[0] == '0') {
        base = 8;
        s.remove_prefix(1);
    }
    if (s.empty()) return false;
    v = 0;
    for (const char c0 : s) {
        const char c = lower(c0);
        int d = 0;
        if (c >= '0' && c <= '9') d = c - '0';
        else if (base == 16 && c >= 'a' && c <= 'f') d = c - 'a' + 10;
        else return false;
        if (d >= base) return false;
        v = v * static_cast<uint64_t>(base) + static_cast<uint64_t>(d);
        if (v > 0xFFFFFFFFull) return false;
    }
    return true;
}

// a, a.b, a.b.c, a.b.c.d: the last part fills the bytes the others leave (inet_aton, and so getaddrinfo).
bool parse_ipv4(std::string_view s, uint8_t out[4]) {
    uint64_t parts[4] = {};
    int n = 0;
    for (;;) {
        const size_t dot = s.find('.');
        if (n == 4 || !ipv4_part(s.substr(0, dot), parts[n])) return false;
        ++n;
        if (dot == std::string_view::npos) break;
        s.remove_prefix(dot + 1);
    }
    for (int i = 0; i < n - 1; ++i)
        if (parts[i] > 255) return false;
    const int last_bytes = 5 - n;   // 4, 3, 2 or 1
    if (last_bytes < 4 && parts[n - 1] >> (8 * last_bytes)) return false;
    uint32_t v = static_cast<uint32_t>(parts[n - 1]);
    for (int i = 0; i < n - 1; ++i) v |= static_cast<uint32_t>(parts[i]) << (24 - 8 * i);
    for (int i = 0; i < 4; ++i) out[i] = static_cast<uint8_t>(v >> (24 - 8 * i));
    return true;
}

// RFC 4291 text: eight groups of hex, one "::" for a run of zeros, an IPv4 tail in the last 32 bits.
bool parse_ipv6(std::string_view s, uint8_t out[16]) {
    std::array<uint16_t, 8> head{}, tail{};
    int nh = 0, nt = 0;
    bool gap = false;
    if (s.starts_with("::")) {
        gap = true;
        s.remove_prefix(2);
    }
    while (!s.empty()) {
        const size_t colon = s.find(':');
        const std::string_view group = s.substr(0, colon);
        int& n = gap ? nt : nh;
        auto& groups = gap ? tail : head;
        if (group.find('.') != std::string_view::npos) {   // the IPv4 tail: last, and two groups
            uint8_t v4[4] = {};
            if (colon != std::string_view::npos || n > 6 || group.find_first_not_of("0123456789.") != std::string_view::npos ||
                !parse_ipv4(group, v4) || std::count(group.begin(), group.end(), '.') != 3)
                return false;
            groups[n++] = static_cast<uint16_t>(v4[0] << 8 | v4[1]);
            groups[n++] = static_cast<uint16_t>(v4[2] << 8 | v4[3]);
            s = {};
            break;
        }
        if (group.empty() || group.size() > 4 || n == 8) return false;
        uint32_t v = 0;
        for (const char c0 : group) {
            const char c = lower(c0);
            if (c >= '0' && c <= '9') v = v * 16 + static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v = v * 16 + static_cast<uint32_t>(c - 'a' + 10);
            else return false;
        }
        groups[n++] = static_cast<uint16_t>(v);
        if (colon == std::string_view::npos) break;
        s.remove_prefix(colon + 1);
        if (s.starts_with(":")) {   // "::" in the middle
            if (gap) return false;
            gap = true;
            s.remove_prefix(1);
        } else if (s.empty()) {
            return false;   // a trailing single ':'
        }
    }
    if (gap ? nh + nt > 7 : nh != 8) return false;
    std::array<uint16_t, 8> all{};
    for (int i = 0; i < nh; ++i) all[static_cast<size_t>(i)] = head[static_cast<size_t>(i)];
    for (int i = 0; i < nt; ++i) all[static_cast<size_t>(8 - nt + i)] = tail[static_cast<size_t>(i)];
    for (int i = 0; i < 8; ++i) {
        out[2 * i] = static_cast<uint8_t>(all[static_cast<size_t>(i)] >> 8);
        out[2 * i + 1] = static_cast<uint8_t>(all[static_cast<size_t>(i)]);
    }
    return true;
}

// "[addr]" or "addr", without a zone ("%eth0", "%25eth0").
std::string_view strip_ipv6(std::string_view host) {
    if (host.size() >= 2 && host.front() == '[' && host.back() == ']') host = host.substr(1, host.size() - 2);
    if (const size_t pct = host.find('%'); pct != std::string_view::npos) host = host.substr(0, pct);
    return host;
}

// An address and prefix length of a no_proxy entry against the host's address (libcurl's cidr4/cidr6 match: no
// bits, all of them).
bool cidr_match(std::string_view entry, const uint8_t* addr, bool v6) {
    int bits = v6 ? 128 : 32;
    if (const size_t slash = entry.find('/'); slash != std::string_view::npos) {
        const std::string_view b = entry.substr(slash + 1);
        entry = entry.substr(0, slash);
        int n = 0;
        if (b.empty() || b.size() > 3) return false;
        for (const char c : b) {
            if (c < '0' || c > '9') return false;
            n = n * 10 + (c - '0');
        }
        if (n > bits) return false;
        if (n > 0) bits = n;
    }
    uint8_t net[16] = {};
    if (v6 ? !parse_ipv6(strip_ipv6(entry), net) : !parse_ipv4(entry, net)) return false;
    return same_prefix(addr, net, bits);
}

bool no_proxy_match(std::string_view host, std::string_view list) {
    if (host.empty() || list.empty()) return false;
    if (list == "*") return true;
    uint8_t addr[16] = {};
    int type = 0;   // 0 name, 4 IPv4, 6 IPv6
    if (host.front() == '[' || host.find(':') != std::string_view::npos) {
        if (!parse_ipv6(strip_ipv6(host), addr)) return false;
        type = 6;
    } else if (host.find_first_not_of("0123456789.") == std::string_view::npos && parse_ipv4(host, addr)) {
        type = 4;
    } else if (host.back() == '.') {
        host.remove_suffix(1);
    }
    while (!list.empty()) {
        while (!list.empty() && (list.front() == ' ' || list.front() == '\t')) list.remove_prefix(1);
        size_t end = 0;
        while (end < list.size() && list[end] != ' ' && list[end] != '\t' && list[end] != ',') ++end;
        std::string_view token = list.substr(0, end);
        list.remove_prefix(end);
        if (!token.empty()) {
            if (type == 0) {
                if (token.back() == '.') token.remove_suffix(1);
                if (!token.empty() && token.front() == '.') token.remove_prefix(1);
                if (token.size() == host.size() ? equal_ci(token, host)
                                                : token.size() < host.size() && host[host.size() - token.size() - 1] == '.' &&
                                                      equal_ci(token, host.substr(host.size() - token.size())))
                    return true;
            } else if (cidr_match(token, addr, type == 6)) {
                return true;
            }
        }
        while (!list.empty() && (list.front() == ' ' || list.front() == '\t')) list.remove_prefix(1);
        if (list.empty() || list.front() != ',') break;   // libcurl: only commas go on to the next entry
        while (!list.empty() && list.front() == ',') list.remove_prefix(1);
    }
    return false;
}

}  // namespace

const char* address_kind_name(AddressKind kind) noexcept {
    switch (kind) {
        case AddressKind::kPublic: return "public";
        case AddressKind::kUnspecified: return "unspecified";
        case AddressKind::kLoopback: return "loopback";
        case AddressKind::kPrivate: return "private network";
        case AddressKind::kShared: return "shared (carrier-grade NAT) network";
        case AddressKind::kLinkLocal: return "link-local";
        case AddressKind::kMulticast: return "multicast";
        case AddressKind::kReserved: return "reserved";
    }
    return "reserved";
}

AddressKind ipv4_kind(const uint8_t a[4]) noexcept {
    for (const Range4& r : kRanges4)
        if (same_prefix(a, r.net, r.bits)) return r.kind;
    return AddressKind::kPublic;
}

AddressKind ipv6_kind(const uint8_t a[16]) noexcept {
    static constexpr uint8_t kZero[16] = {};
    static constexpr uint8_t kMapped[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF};
    static constexpr uint8_t kTranslated[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF, 0, 0};
    static constexpr uint8_t kNat64[12] = {0x00, 0x64, 0xFF, 0x9B};
    static constexpr uint8_t kNat64Local[6] = {0x00, 0x64, 0xFF, 0x9B, 0x00, 0x01};
    if (std::memcmp(a, kZero, 16) == 0) return AddressKind::kUnspecified;
    if (std::memcmp(a, kZero, 15) == 0 && a[15] == 1) return AddressKind::kLoopback;
    // An IPv4 address inside: mapped (the form a dual-stack socket connects to 127.0.0.1 with), translated,
    // compatible (deprecated, ::/96), NAT64's well-known prefix.
    if (std::memcmp(a, kMapped, 12) == 0 || std::memcmp(a, kTranslated, 12) == 0 || std::memcmp(a, kZero, 12) == 0 ||
        std::memcmp(a, kNat64, 12) == 0)
        return ipv4_kind(a + 12);
    if (std::memcmp(a, kNat64Local, 6) == 0) return AddressKind::kPrivate;   // 64:ff9b:1::/48, local NAT64
    if (a[0] == 0x20 && a[1] == 0x02) return ipv4_kind(a + 2);              // 6to4: 2002:AABB:CCDD::
    if (a[0] == 0xFF) return AddressKind::kMulticast;
    if ((a[0] & 0xFE) == 0xFC) return AddressKind::kPrivate;                // fc00::/7, unique local
    if (a[0] == 0xFE && (a[1] & 0xC0) == 0x80) return AddressKind::kLinkLocal;   // fe80::/10
    if (a[0] == 0xFE && (a[1] & 0xC0) == 0xC0) return AddressKind::kPrivate;     // fec0::/10, site-local (deprecated)
    if ((a[0] & 0xE0) != 0x20) return AddressKind::kReserved;               // outside 2000::/3: not global unicast
    for (const Range6& r : kRanges6)
        if (same_prefix(a, r.net, r.bits)) return r.kind;
    return AddressKind::kPublic;
}

std::optional<AddressKind> host_address_kind(std::string_view host) noexcept {
    if (host.empty()) return std::nullopt;
    uint8_t a[16] = {};
    if (host.front() == '[' || host.find(':') != std::string_view::npos) {
        if (!parse_ipv6(strip_ipv6(host), a)) return std::nullopt;
        return ipv6_kind(a);
    }
    if (host.back() == '.') host.remove_suffix(1);   // "127.0.0.1." resolves like "127.0.0.1"
    // A name is not an address even when its labels are digits and hex ("0x7f.example" is a name): only the
    // characters of numbers are read as one.
    if (host.find_first_not_of("0123456789abcdefABCDEFxX.") != std::string_view::npos || !parse_ipv4(host, a)) return std::nullopt;
    return ipv4_kind(a);
}

bool localhost_name(std::string_view host) noexcept {
    if (!host.empty() && host.back() == '.') host.remove_suffix(1);
    constexpr std::string_view kLocal = "localhost";
    if (equal_ci(host, kLocal)) return true;
    return host.size() > kLocal.size() + 1 && host[host.size() - kLocal.size() - 1] == '.' &&
           equal_ci(host.substr(host.size() - kLocal.size()), kLocal);
}

std::string proxy_for(std::string_view scheme, std::string_view host, const GetEnv& getenv) {
    const auto get = [&](const char* name) -> const char* {   // curl_getenv: an empty variable is no variable
        const char* v = getenv(name);
        return v && *v ? v : nullptr;
    };
    const char* no = get("no_proxy");
    if (!no) no = get("NO_PROXY");
    if (no && no_proxy_match(host, no)) return {};
    const char* proxy = nullptr;
    if (equal_ci(scheme, "http")) proxy = get("http_proxy");
    else if (equal_ci(scheme, "https")) proxy = get("https_proxy") ? get("https_proxy") : get("HTTPS_PROXY");
    if (!proxy) proxy = get("all_proxy");
    if (!proxy) proxy = get("ALL_PROXY");
    return proxy ? std::string(proxy) : std::string();
}

}  // namespace fp4::server
