// fetch_guard.cpp - the address rules of fetch_guard.h: the IANA special-purpose registries for IPv4 and IPv6 as
// tables of prefixes, this machine's networks (interface addresses and on-link routes), parsers for hosts written as
// addresses, international names in their ASCII form, a name lookup with a time limit, libcurl's proxy choice from the
// environment, a WinHTTP proxy list, and a redirect's Location made absolute.
#include "src/server/fetch_guard.h"

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#include <iphlpapi.h>
#include <windows.h>
#else
#include <arpa/inet.h>
#include <curl/curl.h>
#include <ifaddrs.h>
#include <locale.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <thread>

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

// IANA IPv4 Special-Purpose Address Registry (RFC 6890 and later) and the multicast block: every range in it, also the
// few marked globally reachable (AS112, AMT): a picture is never served from them, and a short complete table is
// easier to check than a judgement per entry. Azure's platform address is public by its number but answers only
// inside Azure, as 169.254.169.254 does elsewhere.
constexpr Range4 kRanges4[] = {
    {{0, 0, 0, 0}, 8, AddressKind::kUnspecified},        // "this network"; Linux connects 0.0.0.0 to itself
    {{10, 0, 0, 0}, 8, AddressKind::kPrivate},
    {{100, 64, 0, 0}, 10, AddressKind::kShared},
    {{127, 0, 0, 0}, 8, AddressKind::kLoopback},
    {{168, 63, 129, 16}, 32, AddressKind::kReserved},    // Azure's WireServer (VM agent, DHCP, DNS)
    {{169, 254, 0, 0}, 16, AddressKind::kLinkLocal},
    {{172, 16, 0, 0}, 12, AddressKind::kPrivate},
    {{192, 0, 0, 0}, 24, AddressKind::kReserved},        // IETF protocol assignments (DS-Lite, PCP, TURN, NAT64 discovery)
    {{192, 0, 2, 0}, 24, AddressKind::kReserved},        // documentation
    {{192, 31, 196, 0}, 24, AddressKind::kReserved},     // AS112
    {{192, 52, 193, 0}, 24, AddressKind::kReserved},     // AMT
    {{192, 88, 99, 0}, 24, AddressKind::kReserved},      // 6to4 relay anycast, deprecated
    {{192, 168, 0, 0}, 16, AddressKind::kPrivate},
    {{192, 175, 48, 0}, 24, AddressKind::kReserved},     // AS112 direct delegation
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

// The special-purpose ranges inside 2000::/3 (everything outside it is not global unicast and never public; 6to4
// 2002::/16 is judged by its IPv4 address before this table).
constexpr Range6 kRanges6[] = {
    {{0x20, 0x01, 0x00, 0x00}, 23, AddressKind::kReserved},         // IETF protocol assignments: Teredo 2001::/32,
                                                                    // benchmarking, AMT, AS112, ORCHID(v2), drone ID
    {{0x20, 0x01, 0x0d, 0xb8}, 32, AddressKind::kReserved},         // documentation
    {{0x26, 0x20, 0x00, 0x4f, 0x80, 0x00}, 48, AddressKind::kReserved},   // AS112 direct delegation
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

// The IPv4 tail of an IPv6 address: four decimal parts, 0..255, no leading zeros (inet_pton). A looser reading
// would differ from the parsers that see the same text later ("010" is 8 to inet_aton, 10 to others).
bool parse_ipv4_strict(std::string_view s, uint8_t out[4]) {
    for (int i = 0; i < 4; ++i) {
        const size_t dot = s.find('.');
        if ((i < 3) != (dot != std::string_view::npos)) return false;
        const std::string_view part = s.substr(0, dot);
        if (part.empty() || part.size() > 3 || (part.size() > 1 && part[0] == '0')) return false;
        int v = 0;
        for (const char c : part) {
            if (c < '0' || c > '9') return false;
            v = v * 10 + (c - '0');
        }
        if (v > 255) return false;
        out[i] = static_cast<uint8_t>(v);
        if (dot != std::string_view::npos) s.remove_prefix(dot + 1);
    }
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
            if (colon != std::string_view::npos || n > 6 || !parse_ipv4_strict(group, v4)) return false;
            groups[static_cast<size_t>(n++)] = static_cast<uint16_t>(v4[0] << 8 | v4[1]);
            groups[static_cast<size_t>(n++)] = static_cast<uint16_t>(v4[2] << 8 | v4[3]);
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
        groups[static_cast<size_t>(n++)] = static_cast<uint16_t>(v);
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

std::string_view strip_brackets(std::string_view host) {
    if (host.size() >= 2 && host.front() == '[' && host.back() == ']') host = host.substr(1, host.size() - 2);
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

// RFC 3986 section 5.2.4.
std::string remove_dot_segments(std::string in) {
    std::string out;
    const auto pop = [&] {
        const size_t slash = out.rfind('/');
        out.resize(slash == std::string::npos ? 0 : slash);
    };
    while (!in.empty()) {
        if (in.starts_with("../")) {
            in.erase(0, 3);
        } else if (in.starts_with("./") || in.starts_with("/./")) {
            in.erase(0, 2);
        } else if (in == "/.") {
            in = "/";
        } else if (in.starts_with("/../")) {
            in.erase(0, 3);
            pop();
        } else if (in == "/..") {
            in = "/";
            pop();
        } else if (in == "." || in == "..") {
            in.clear();
        } else {
            const size_t end = in.find('/', 1);
            const size_t n = end == std::string::npos ? in.size() : end;
            out.append(in, 0, n);
            in.erase(0, n);
        }
    }
    return out;
}

#ifdef _WIN32
void sockets_ready() {   // getaddrinfo needs Winsock started; WSAStartup counts its callers, so once is enough
    static std::once_flag once;
    std::call_once(once, [] {
        WSADATA w;
        (void)WSAStartup(MAKEWORD(2, 2), &w);
    });
}

std::wstring widen(std::string_view s) {   // UTF-8 to UTF-16; empty for bytes that are not UTF-8
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<size_t>(n > 0 ? n : 0), L'\0');
    if (n > 0) MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}
#endif

std::optional<std::vector<IpAddress>> lookup_now(const std::string& host) {
    std::vector<IpAddress> out;
    const auto add = [&](const sockaddr* sa, size_t len) {
        if (const auto a = address_of(sa, len); a && std::find(out.begin(), out.end(), *a) == out.end()) out.push_back(*a);
    };
#ifdef _WIN32
    sockets_ready();
    const std::wstring w = widen(host);
    ADDRINFOW hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    ADDRINFOW* res = nullptr;
    if (w.empty() || GetAddrInfoW(w.c_str(), nullptr, &hints, &res) != 0) return std::nullopt;
    for (const ADDRINFOW* p = res; p; p = p->ai_next) add(p->ai_addr, p->ai_addrlen);
    FreeAddrInfoW(res);
#else
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res = nullptr;
    if (getaddrinfo(host.c_str(), nullptr, &hints, &res) != 0) return std::nullopt;
    for (const addrinfo* p = res; p; p = p->ai_next) add(p->ai_addr, p->ai_addrlen);
    freeaddrinfo(res);
#endif
    if (out.empty()) return std::nullopt;
    return out;
}

std::string with_tail(std::string sentence) { return sentence + "; --image-fetch-private allows it"; }

// Letters, digits, '-', '_' and '.': what a host name (or an IPv4 address) can hold. Anything else, a '%' that a
// proxy would decode, a blank, a byte over 0x7F left after the ASCII conversion, is refused before a proxy sees it.
bool name_chars(std::string_view host) {
    for (const char c : host)
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.'))
            return false;
    return true;
}

// The last label is a number (all digits, or 0x and hex digits): the host is meant as an IPv4 address, as URL
// parsers read it (WHATWG "ends in a number"), never as a name; one that does not parse is no valid host.
bool ends_in_number(std::string_view host) {
    if (!host.empty() && host.back() == '.') host.remove_suffix(1);
    const size_t dot = host.rfind('.');
    std::string_view last = dot == std::string_view::npos ? host : host.substr(dot + 1);
    if (last.empty()) return false;
    if (last.size() >= 2 && last[0] == '0' && lower(last[1]) == 'x') {
        last.remove_prefix(2);
        return std::all_of(last.begin(), last.end(), [](char c) {
            const char l = lower(c);
            return (l >= '0' && l <= '9') || (l >= 'a' && l <= 'f');
        });
    }
    return std::all_of(last.begin(), last.end(), [](char c) { return c >= '0' && c <= '9'; });
}

// The bits an on-link prefix or route must have at least to count as one: a real link is never wider, and a
// misreported prefix of a few bits, or a VPN's catch-all routes (0.0.0.0/1, 2000::/3), would make most of the
// internet "this machine's network". An interface address with a shorter prefix counts as the address alone.
constexpr int kMinLinkBits4 = 8, kMinLinkBits6 = 32;

// The /64 around an IPv6 address of this machine is on its link whatever prefix the address came with (DHCPv6 gives
// a /128; the router announces the /64 as a route only).
constexpr int kLinkBits6 = 64;

#ifndef _WIN32
// One 32-hex-digit IPv6 address of /proc/net/ipv6_route.
bool hex_ipv6(std::string_view s, uint8_t out[16]) {
    if (s.size() != 32) return false;
    for (int i = 0; i < 16; ++i) {
        int v = 0;
        for (int k = 0; k < 2; ++k) {
            const char c = lower(s[static_cast<size_t>(2 * i + k)]);
            if (c >= '0' && c <= '9') v = v * 16 + (c - '0');
            else if (c >= 'a' && c <= 'f') v = v * 16 + (c - 'a' + 10);
            else return false;
        }
        out[i] = static_cast<uint8_t>(v);
    }
    return true;
}

// The routes without a gateway in /proc/net/route (IPv4: destination and mask in hex, host byte order) and
// /proc/net/ipv6_route (destination, prefix length, ..., next hop, metric, refcount, use, flags). False: unreadable.
bool proc_routes(std::vector<LocalNetwork>& out) {
    constexpr unsigned kGateway = 0x0002, kReject = 0x0200;   // RTF_GATEWAY, RTF_REJECT
    std::FILE* f = std::fopen("/proc/net/route", "r");
    if (!f) return false;
    char line[512];
    bool header = true;
    while (std::fgets(line, sizeof line, f)) {
        if (std::exchange(header, false)) continue;
        char iface[64];
        unsigned dest = 0, gateway = 0, flags = 0, mask = 0;
        if (std::sscanf(line, "%63s %x %x %x %*s %*s %*s %x", iface, &dest, &gateway, &flags, &mask) != 5) continue;
        if (gateway != 0 || (flags & (kGateway | kReject))) continue;
        LocalNetwork n;
        n.address.size = 4;
        std::memcpy(n.address.bytes, &dest, 4);   // the kernel's own byte order, which is the address's in memory
        uint8_t m[4];
        std::memcpy(m, &mask, 4);
        for (const uint8_t b : m) n.prefix_bits += std::popcount(b);
        n.route = true;
        out.push_back(n);
    }
    std::fclose(f);
    f = std::fopen("/proc/net/ipv6_route", "r");
    if (!f) return errno == ENOENT;   // a kernel without IPv6
    while (std::fgets(line, sizeof line, f)) {
        char dest[33], src[33], next[33];
        unsigned bits = 0, src_bits = 0, metric = 0, refs = 0, use = 0, flags = 0;
        if (std::sscanf(line, "%32s %x %32s %x %32s %x %x %x %x", dest, &bits, src, &src_bits, next, &metric, &refs, &use,
                        &flags) != 9)
            continue;
        if ((flags & (kGateway | kReject)) || std::string_view(next).find_first_not_of('0') != std::string_view::npos) continue;
        LocalNetwork n;
        if (!hex_ipv6(dest, n.address.bytes) || bits > 128) continue;
        n.address.size = 16;
        n.prefix_bits = static_cast<int>(bits);
        n.route = true;
        out.push_back(n);
    }
    std::fclose(f);
    return true;
}
#endif

}  // namespace

const char* address_kind_name(AddressKind kind) noexcept {
    switch (kind) {
        case AddressKind::kPublic: return "a public address";
        case AddressKind::kUnspecified: return "an unspecified address";
        case AddressKind::kLoopback: return "a loopback address";
        case AddressKind::kPrivate: return "a private network address";
        case AddressKind::kShared: return "a shared (carrier-grade NAT) network address";
        case AddressKind::kLinkLocal: return "a link-local address";
        case AddressKind::kMulticast: return "a multicast address";
        case AddressKind::kReserved: return "a reserved address";
        case AddressKind::kThisMachine: return "an address of this machine";
        case AddressKind::kLocalNetwork: return "an address on this machine's local network";
        case AddressKind::kUnverified: return "a public address that could not be checked (this machine's network list is unavailable)";
    }
    return "a reserved address";
}

std::string IpAddress::text() const {
    char buf[INET6_ADDRSTRLEN] = {};
    if (size == 4) inet_ntop(AF_INET, bytes, buf, sizeof buf);
    else if (size == 16) inet_ntop(AF_INET6, bytes, buf, sizeof buf);
    return buf;
}

std::string IpAddress::url_text() const { return size == 16 ? "[" + text() + "]" : text(); }

AddressKind ipv4_kind(const uint8_t a[4]) noexcept {
    for (const Range4& r : kRanges4)
        if (same_prefix(a, r.net, r.bits)) return r.kind;
    return AddressKind::kPublic;
}

AddressKind ipv6_kind(const uint8_t a[16]) noexcept {
    static constexpr uint8_t kZero[16] = {};
    static constexpr uint8_t kNat64Local[6] = {0x00, 0x64, 0xFF, 0x9B, 0x00, 0x01};
    if (std::memcmp(a, kZero, 16) == 0) return AddressKind::kUnspecified;
    if (std::memcmp(a, kZero, 15) == 0 && a[15] == 1) return AddressKind::kLoopback;
    IpAddress v6;
    std::memcpy(v6.bytes, a, 16);
    v6.size = 16;
    if (const auto v4 = embedded_ipv4(v6)) return ipv4_kind(v4->bytes);
    if (std::memcmp(a, kNat64Local, 6) == 0) return AddressKind::kPrivate;   // 64:ff9b:1::/48, local NAT64
    if (a[0] == 0xFF) return AddressKind::kMulticast;
    if ((a[0] & 0xFE) == 0xFC) return AddressKind::kPrivate;                // fc00::/7, unique local
    if (a[0] == 0xFE && (a[1] & 0xC0) == 0x80) return AddressKind::kLinkLocal;   // fe80::/10
    if (a[0] == 0xFE && (a[1] & 0xC0) == 0xC0) return AddressKind::kPrivate;     // fec0::/10, site-local (deprecated)
    if ((a[0] & 0xE0) != 0x20) return AddressKind::kReserved;               // outside 2000::/3: not global unicast
    for (const Range6& r : kRanges6)
        if (same_prefix(a, r.net, r.bits)) return r.kind;
    return AddressKind::kPublic;
}

AddressKind address_kind(const IpAddress& a) noexcept {
    if (a.size == 4) return ipv4_kind(a.bytes);
    if (a.size == 16) return ipv6_kind(a.bytes);
    return AddressKind::kReserved;
}

std::optional<IpAddress> embedded_ipv4(const IpAddress& a) noexcept {
    static constexpr uint8_t kZero[12] = {};
    static constexpr uint8_t kMapped[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF};
    static constexpr uint8_t kTranslated[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF, 0, 0};
    static constexpr uint8_t kNat64[12] = {0x00, 0x64, 0xFF, 0x9B};
    if (a.size != 16) return std::nullopt;
    IpAddress v4;
    v4.size = 4;
    // mapped (the form a dual-stack socket reaches 127.0.0.1 with), translated, compatible (deprecated, ::/96),
    // NAT64's well-known prefix (the translator connects to the IPv4 address it carries)
    if (std::memcmp(a.bytes, kMapped, 12) == 0 || std::memcmp(a.bytes, kTranslated, 12) == 0 ||
        std::memcmp(a.bytes, kZero, 12) == 0 || std::memcmp(a.bytes, kNat64, 12) == 0) {
        std::memcpy(v4.bytes, a.bytes + 12, 4);
        return v4;
    }
    if (a.bytes[0] == 0x20 && a.bytes[1] == 0x02) {   // 6to4: 2002:AABB:CCDD::, the relay delivers to AA.BB.CC.DD
        std::memcpy(v4.bytes, a.bytes + 2, 4);
        return v4;
    }
    return std::nullopt;
}

IpAddress unmapped(const IpAddress& a) noexcept {
    static constexpr uint8_t kMapped[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF};
    if (a.size != 16 || std::memcmp(a.bytes, kMapped, 12) != 0) return a;
    IpAddress v4;
    v4.size = 4;
    std::memcpy(v4.bytes, a.bytes + 12, 4);
    return v4;
}

std::optional<IpAddress> parse_host_address(std::string_view host) noexcept {
    if (host.empty()) return std::nullopt;
    IpAddress a;
    if (host.front() == '[' || host.find(':') != std::string_view::npos) {
        if (!parse_ipv6(strip_ipv6(host), a.bytes)) return std::nullopt;
        a.size = 16;
        return a;
    }
    if (host.back() == '.') host.remove_suffix(1);   // "127.0.0.1." resolves like "127.0.0.1"
    // A name is not an address even when its labels are digits and hex ("0x7f.example" is a name): only the
    // characters of numbers are read as one.
    if (host.find_first_not_of("0123456789abcdefABCDEFxX.") != std::string_view::npos || !parse_ipv4(host, a.bytes))
        return std::nullopt;
    a.size = 4;
    return a;
}

std::optional<AddressKind> host_address_kind(std::string_view host) noexcept {
    const auto a = parse_host_address(host);
    if (!a) return std::nullopt;
    return address_kind(*a);
}

bool localhost_name(std::string_view host) noexcept {
    if (!host.empty() && host.back() == '.') host.remove_suffix(1);
    constexpr std::string_view kLocal = "localhost";
    if (equal_ci(host, kLocal)) return true;
    return host.size() > kLocal.size() + 1 && host[host.size() - kLocal.size() - 1] == '.' &&
           equal_ci(host.substr(host.size() - kLocal.size()), kLocal);
}

std::optional<std::string> ascii_host(std::string_view host) {
    if (std::all_of(host.begin(), host.end(), [](char c) { return static_cast<unsigned char>(c) < 0x80; }))
        return std::string(host);
    // Only a host goes in: characters that end or split a URL's authority would make it another one.
    if (host.find_first_of("/?#@:[]\\ ") != std::string_view::npos) return std::nullopt;
#ifdef _WIN32
    const std::wstring w = widen(host);
    if (w.empty()) return std::nullopt;   // not UTF-8
    const int n = IdnToAscii(0, w.data(), static_cast<int>(w.size()), nullptr, 0);
    if (n <= 0) return std::nullopt;
    std::wstring out(static_cast<size_t>(n), L'\0');
    if (IdnToAscii(0, w.data(), static_cast<int>(w.size()), out.data(), n) != n) return std::nullopt;
    std::string ascii;
    for (const wchar_t c : out) {
        if (c >= 0x80 || c == 0) return std::nullopt;
        ascii += static_cast<char>(c);
    }
    return ascii;
#else
    // libcurl converts with libidn2, which reads its input in the thread's locale; the server runs in the C locale,
    // where nothing beyond ASCII converts, so this thread takes C.UTF-8 for the call (uselocale: this thread only).
    static const locale_t utf8 = newlocale(LC_CTYPE_MASK, "C.UTF-8", static_cast<locale_t>(nullptr));
    if (!utf8) return std::nullopt;
    const auto host_of = [](const std::string& url, unsigned flags) -> std::optional<std::string> {
        CURLU* u = curl_url();
        char* text = nullptr;
        std::optional<std::string> out;
        if (u && curl_url_set(u, CURLUPART_URL, url.c_str(), 0) == CURLUE_OK &&
            curl_url_get(u, CURLUPART_HOST, &text, flags) == CURLUE_OK && text)
            out = text;
        curl_free(text);
        curl_url_cleanup(u);
        return out;
    };
    const locale_t was = uselocale(utf8);
    const auto converted = host_of("http://" + std::string(host) + "/", CURLU_PUNYCODE);
    uselocale(was);
    if (!converted) return std::nullopt;
    // libcurl writes an IPv4 address in dotted decimal only when it reads a URL, so the converted host ("０ｘ７ｆ.１"
    // is "0x7f.1") is read once more to the form a request with it would carry.
    return host_of("http://" + *converted + "/", 0);
#endif
}

std::optional<IpAddress> address_of(const void* sa, size_t len) noexcept {
    sockaddr_storage ss{};
    std::memcpy(&ss, sa, std::min(len, sizeof ss));
    IpAddress a;
    if (ss.ss_family == AF_INET && len >= sizeof(sockaddr_in)) {
        std::memcpy(a.bytes, &reinterpret_cast<const sockaddr_in&>(ss).sin_addr, 4);
        a.size = 4;
        return a;
    }
    if (ss.ss_family == AF_INET6 && len >= sizeof(sockaddr_in6)) {
        std::memcpy(a.bytes, &reinterpret_cast<const sockaddr_in6&>(ss).sin6_addr, 16);
        a.size = 16;
        return a;
    }
    return std::nullopt;
}

std::optional<std::vector<LocalNetwork>> local_networks() {
    std::vector<LocalNetwork> out;
#ifdef _WIN32
    constexpr ULONG kFlags = GAA_FLAG_SKIP_ANYCAST | GAA_FLAG_SKIP_MULTICAST | GAA_FLAG_SKIP_DNS_SERVER | GAA_FLAG_SKIP_FRIENDLY_NAME;
    ULONG size = 16 * 1024;
    std::vector<uint8_t> buf;
    ULONG rc = ERROR_BUFFER_OVERFLOW;
    for (int tries = 0; tries < 3 && rc == ERROR_BUFFER_OVERFLOW; ++tries) {   // adapters can appear between two calls
        buf.resize(size);
        rc = GetAdaptersAddresses(AF_UNSPEC, kFlags, nullptr, reinterpret_cast<IP_ADAPTER_ADDRESSES*>(buf.data()), &size);
    }
    if (rc != ERROR_SUCCESS && rc != ERROR_NO_DATA) return std::nullopt;
    if (rc == ERROR_SUCCESS)
        for (const IP_ADAPTER_ADDRESSES* ad = reinterpret_cast<const IP_ADAPTER_ADDRESSES*>(buf.data()); ad; ad = ad->Next)
            for (const IP_ADAPTER_UNICAST_ADDRESS* u = ad->FirstUnicastAddress; u; u = u->Next)
                if (const auto a = address_of(u->Address.lpSockaddr, static_cast<size_t>(u->Address.iSockaddrLength)))
                    out.push_back({*a, static_cast<int>(u->OnLinkPrefixLength)});
    // Routes without a next hop: on a link of this machine, also where no interface address carries the prefix.
    MIB_IPFORWARD_TABLE2* routes = nullptr;
    if (GetIpForwardTable2(AF_UNSPEC, &routes) != NO_ERROR) return std::nullopt;
    for (ULONG i = 0; i < routes->NumEntries; ++i) {
        const MIB_IPFORWARD_ROW2& r = routes->Table[i];
        const SOCKADDR_INET& hop = r.NextHop;
        const bool on_link = hop.si_family == AF_INET    ? hop.Ipv4.sin_addr.s_addr == 0
                             : hop.si_family == AF_INET6 ? IN6_IS_ADDR_UNSPECIFIED(&hop.Ipv6.sin6_addr)
                                                         : false;
        const SOCKADDR_INET& dest = r.DestinationPrefix.Prefix;
        const size_t len = dest.si_family == AF_INET6 ? sizeof(sockaddr_in6) : sizeof(sockaddr_in);
        if (const auto a = address_of(&dest, len); a && on_link)
            out.push_back({*a, static_cast<int>(r.DestinationPrefix.PrefixLength), true});
    }
    FreeMibTable(routes);
#else
    ifaddrs* list = nullptr;
    if (getifaddrs(&list) != 0) return std::nullopt;
    for (const ifaddrs* p = list; p; p = p->ifa_next) {
        if (!p->ifa_addr) continue;
        const size_t len = p->ifa_addr->sa_family == AF_INET6 ? sizeof(sockaddr_in6) : sizeof(sockaddr_in);
        const auto a = address_of(p->ifa_addr, len);
        if (!a) continue;
        int bits = a->size * 8;   // no netmask: the address alone
        if (p->ifa_netmask) {
            if (const auto m = address_of(p->ifa_netmask, len); m && m->size == a->size) {
                bits = 0;
                for (int i = 0; i < m->size && m->bytes[i] == 0xFF; ++i) bits += 8;
                if (bits < a->size * 8) bits += std::countl_one(m->bytes[bits / 8]);
            }
        }
        out.push_back({*a, bits});
    }
    freeifaddrs(list);
    if (!proc_routes(out)) return std::nullopt;
#endif
    return out;
}

NetworkCache::NetworkCache(Source source, std::chrono::milliseconds refresh, std::chrono::milliseconds stale)
    : source_(std::move(source)), refresh_(refresh), stale_(stale) {}

std::shared_ptr<const std::vector<LocalNetwork>> NetworkCache::get() {
    std::lock_guard lock(mu_);
    const auto now = std::chrono::steady_clock::now();
    if (kept_ && now - read_at_ < refresh_) return kept_;
    if (auto fresh = source_ ? source_() : std::nullopt) {
        std::vector<LocalNetwork> pub;
        for (const LocalNetwork& n : *fresh)
            if (address_kind(n.address) == AddressKind::kPublic) pub.push_back(n);
        kept_ = std::make_shared<const std::vector<LocalNetwork>>(std::move(pub));
        read_at_ = now;
    } else if (kept_ && now - read_at_ >= stale_) {
        kept_.reset();   // failing for long: an old list may lack an address this machine has now
    }
    return kept_;
}

NetworkCache& NetworkCache::system() {
    static NetworkCache cache([] { return local_networks(); });
    return cache;
}

Result<std::vector<IpAddress>> lookup_host(std::string_view host, uint32_t timeout_ms, bool* transient,
                                           const Resolver& resolver) {
    if (transient) *transient = true;   // every way out but "no address"
    // Lookups that outlive their wait keep their threads until the resolver answers; a resolver that hangs on every
    // name would otherwise gather threads without end.
    static std::atomic<int> pending{0};
    constexpr int kMaxPending = 32;
    if (pending.fetch_add(1) >= kMaxPending) {
        pending.fetch_sub(1);
        return fail("too many name lookups are waiting on a slow name server");
    }
    struct State {
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        std::optional<std::vector<IpAddress>> found;
    };
    std::shared_ptr<State> st;
    try {
        st = std::make_shared<State>();
        // Detached: a lookup that outlives the wait ends on its own; the state it writes stays alive with it.
        std::thread([st, name = std::string(host), resolver] {
            std::optional<std::vector<IpAddress>> found;
            try {
                found = resolver ? resolver(name) : lookup_now(name);
            } catch (...) {   // nothing may leave the thread (that would end the server); no answer instead
            }
            {
                std::lock_guard lock(st->mu);
                st->found = std::move(found);
                st->done = true;
            }
            st->cv.notify_one();
            pending.fetch_sub(1);
        }).detach();
    } catch (const std::exception&) {   // no thread to be had (std::system_error), or no memory for its state
        pending.fetch_sub(1);
        return fail("the lookup could not be started");
    }
    std::unique_lock lock(st->mu);
    if (!st->cv.wait_for(lock, std::chrono::milliseconds(timeout_ms), [&] { return st->done; }))
        return fail("no answer within {} s", (timeout_ms + 999) / 1000);
    if (transient) *transient = false;
    if (!st->found || st->found->empty()) return fail("no address");
    return std::move(*st->found);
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

bool proxy_list_has(std::string_view list, const IpAddress& to, uint32_t timeout_ms) {
    const IpAddress want = unmapped(to);
    while (!list.empty()) {
        const size_t end = list.find_first_of("; \t");
        std::string_view entry = list.substr(0, end);
        list = end == std::string_view::npos ? std::string_view{} : list.substr(end + 1);
        if (const size_t eq = entry.find('='); eq != std::string_view::npos && entry.find_first_of(":/[") > eq)
            entry.remove_prefix(eq + 1);   // "https=proxy:8080"
        if (const size_t s = entry.find("://"); s != std::string_view::npos) entry.remove_prefix(s + 3);
        std::string_view host = entry;
        if (host.starts_with("[")) host = host.substr(0, host.find(']') + 1);
        else host = host.substr(0, host.find(':'));
        if (host.empty()) continue;
        if (const auto a = parse_host_address(host)) {
            if (unmapped(*a) == want) return true;
        } else if (const auto r = lookup_host(host, timeout_ms)) {
            for (const IpAddress& x : *r)
                if (unmapped(x) == want) return true;
        }
    }
    return false;
}

std::optional<std::string> resolve_redirect(std::string_view base, std::string_view location) {
    const size_t colon = base.find(':');
    if (colon == std::string_view::npos || base.substr(colon, 3) != "://") return std::nullopt;
    std::string scheme(base.substr(0, colon));
    for (char& c : scheme) c = lower(c);
    if (scheme != "http" && scheme != "https") return std::nullopt;
    std::string_view rest = base.substr(colon + 3);
    rest = rest.substr(0, rest.find('#'));
    const size_t auth_end = rest.find_first_of("/?");
    const std::string_view authority = rest.substr(0, auth_end);
    if (authority.empty()) return std::nullopt;
    const std::string_view after = auth_end == std::string_view::npos ? std::string_view{} : rest.substr(auth_end);
    const size_t q = after.find('?');
    std::string_view path = after.substr(0, q);
    const std::string_view query = q == std::string_view::npos ? std::string_view{} : after.substr(q);
    if (path.empty()) path = "/";
    const std::string origin = scheme + "://" + std::string(authority);

    std::string_view loc = location;
    while (!loc.empty() && (loc.front() == ' ' || loc.front() == '\t')) loc.remove_prefix(1);
    while (!loc.empty() && (loc.back() == ' ' || loc.back() == '\t')) loc.remove_suffix(1);
    loc = loc.substr(0, loc.find('#'));   // a fragment is not sent
    // A scheme: a letter, then letters, digits, "+", "-", "." up to the first ':' (before any '/', '?').
    if (!loc.empty() && ((loc[0] >= 'a' && loc[0] <= 'z') || (loc[0] >= 'A' && loc[0] <= 'Z'))) {
        size_t i = 1;
        while (i < loc.size() && ((loc[i] >= 'a' && loc[i] <= 'z') || (loc[i] >= 'A' && loc[i] <= 'Z') ||
                                  (loc[i] >= '0' && loc[i] <= '9') || loc[i] == '+' || loc[i] == '-' || loc[i] == '.'))
            ++i;
        if (i < loc.size() && loc[i] == ':') return std::string(loc);
    }
    if (loc.starts_with("//")) return scheme + ":" + std::string(loc);
    if (loc.empty()) return origin + std::string(path) + std::string(query);
    const size_t lq = loc.find('?');
    const std::string_view lpath = loc.substr(0, lq);
    const std::string_view lquery = lq == std::string_view::npos ? std::string_view{} : loc.substr(lq);
    if (lpath.empty()) return origin + std::string(path) + std::string(lquery);
    if (lpath.front() == '/') return origin + remove_dot_segments(std::string(lpath)) + std::string(lquery);
    std::string merged(path.substr(0, path.rfind('/') + 1));
    merged += lpath;
    return origin + remove_dot_segments(std::move(merged)) + std::string(lquery);
}

std::string host_line(std::string_view host, uint16_t port, bool https) {
    if (port == (https ? 443 : 80)) return std::string(host);
    return std::string(host) + ":" + std::to_string(port);
}

const IpAddress& pin_for_proxy(const std::vector<IpAddress>& checked) noexcept {
    for (const IpAddress& a : checked)
        if (a.size == 4) return a;
    return checked.front();
}

AddressGuard::AddressGuard(const FetchLimits& lim) : active_(!lim.allow_private), log_(lim.log) {
    const auto each = [](std::string_view list, auto&& fn) {   // comma-separated entries
        while (!list.empty()) {
            const size_t comma = list.find(',');
            fn(list.substr(0, comma));
            if (comma == std::string_view::npos) break;
            list.remove_prefix(comma + 1);
        }
    };
    each(lim.test_public, [&](std::string_view e) {
        if (const auto a = parse_host_address(e)) test_public_.push_back(*a);
    });
    if (!lim.test_pin.empty()) test_pin_ = parse_host_address(lim.test_pin);
    for (const std::string& entry : lim.test_hosts) {   // "name=address,address", "name=", "name=timeout"
        const size_t eq = entry.find('=');
        if (eq == std::string::npos) continue;
        TestHost t{entry.substr(0, eq), {}, entry.substr(eq + 1) == "timeout"};
        if (!t.timeout)
            each(std::string_view(entry).substr(eq + 1), [&](std::string_view e) {
                if (const auto a = parse_host_address(e)) t.addresses.push_back(*a);
            });
        test_hosts_.push_back(std::move(t));
    }
    if (!lim.test_local.empty()) {
        std::vector<LocalNetwork> nets;
        for (const std::string& entry : lim.test_local) {   // "address/bits", "route address/bits", "unavailable"
            if (entry == "unavailable") test_unavailable_ = true;
            std::string_view e = entry;
            const bool route = e.starts_with("route ");
            if (route) e.remove_prefix(6);
            const size_t slash = e.find('/');
            const auto a = parse_host_address(e.substr(0, slash));
            if (!a) continue;
            int bits = a->size * 8;
            if (slash != std::string_view::npos) bits = std::atoi(std::string(e.substr(slash + 1)).c_str());
            nets.push_back({*a, bits, route});
        }
        test_local_ = std::make_shared<const std::vector<LocalNetwork>>(std::move(nets));
    }
}

void AddressGuard::log(const std::string& line) const {
    if (log_) log_(line);
    else std::fprintf(stderr, "nibbler: %s\n", line.c_str());
}

AddressKind AddressGuard::kind(const IpAddress& a) const {
    const bool test_public = std::find(test_public_.begin(), test_public_.end(), a) != test_public_.end();
    const AddressKind k = test_public ? AddressKind::kPublic : address_kind(a);
    if (k != AddressKind::kPublic) return k;
    const std::shared_ptr<const std::vector<LocalNetwork>> nets =
        test_unavailable_ ? nullptr : test_local_ ? test_local_ : NetworkCache::system().get();
    if (!nets) return AddressKind::kUnverified;   // no list: a public address cannot be told from one of ours
    // the address, and the IPv4 address it carries (::ffff:<ours> and 2002:<ours>:: end at ours too)
    const std::optional<IpAddress> inner = embedded_ipv4(a);
    const IpAddress* forms[2] = {&a, inner ? &*inner : nullptr};
    for (const IpAddress* f : forms)
        for (const LocalNetwork& n : *nets)
            if (f && !n.route && n.address == *f) return AddressKind::kThisMachine;
    for (const IpAddress* f : forms) {
        if (!f) continue;
        for (const LocalNetwork& n : *nets) {
            const int min_bits = n.address.size == 4 ? kMinLinkBits4 : kMinLinkBits6;
            int bits = n.prefix_bits;
            if (!n.route && n.address.size == 16) bits = std::min(bits, kLinkBits6);
            if (n.address.size == f->size && bits >= min_bits && bits <= f->size * 8 && same_prefix(f->bytes, n.address.bytes, bits))
                return AddressKind::kLocalNetwork;
        }
    }
    return AddressKind::kPublic;
}

const std::vector<IpAddress>* AddressGuard::test_addresses(std::string_view host) const noexcept {
    for (const TestHost& t : test_hosts_)
        if (equal_ci(t.name, host) && !t.timeout) return &t.addresses;
    return nullptr;
}

std::string AddressGuard::refusal(std::string_view host, const IpAddress& address, bool redirect, std::string_view note) const {
    // One sentence whatever the kind: which kind of address a name has inside this network (link-local for a
    // metadata name, this machine, its /64) is not the client's to learn. The log has it, and the address.
    const char* what = address_kind_name(kind(address));
    const std::string shown(strip_brackets(host));
    const bool literal = parse_host_address(host).has_value();
    std::string s = redirect ? "a redirect leads to " + shown + (literal ? ", not a public address" : ", which does not lead to a public address")
                             : shown + (literal ? " is not a public address" : " does not lead to a public address");
    log("picture URL refused: " + shown + (redirect ? " (a redirect)" : "") + " -> " + address.text() + ", " + what +
        (note.empty() ? "" : "; " + std::string(note)));
    return with_tail(std::move(s));
}

Result<std::vector<IpAddress>> AddressGuard::check_host(std::string_view host, bool redirect, bool lookup,
                                                         uint32_t timeout_ms, bool* transient) const {
    if (transient) *transient = false;
    const std::string shown(strip_brackets(host));
    // "a redirect leads to <host>, which <does>" or "<host> <does>"
    const auto subject = [&](std::string_view does) {
        return redirect ? "a redirect leads to " + shown + ", which " + std::string(does) : shown + " " + std::string(does);
    };
    const auto refuse = [&](const std::string& sentence) {
        log("picture URL refused: " + sentence);
        return fail("{}", with_tail(sentence));
    };
    // A non-public address refuses the hop; one refused only because this machine's network list is missing (it may
    // come back at the next refresh) is not kept as the URL's answer.
    const auto refuse_address = [&](const IpAddress& a) {
        if (transient && kind(a) == AddressKind::kUnverified) *transient = true;
        return std::unexpected(Error{refusal(host, a, redirect)});
    };
    if (host.empty()) return refuse(redirect ? "a redirect leads to a URL without a host" : "the URL names no host");
    if (host.front() == '[' || host.find(':') != std::string_view::npos) {
        if (!parse_host_address(host)) return refuse(subject("is not a valid IPv6 address"));
    } else if (!name_chars(host)) {
        return refuse(subject("holds characters a host name cannot have"));
    }
    if (localhost_name(host)) return refuse(subject("names this machine, not a public address"));
    if (const auto a = parse_host_address(host)) {
        if (kind(*a) != AddressKind::kPublic) return refuse_address(*a);
        // Spelled otherwise than a.b.c.d, the same text can mean another address to a proxy that reads it ("010" is
        // 8 to inet_aton and 10 to others); libcurl rewrites it to a.b.c.d before a proxy sees it, WinHTTP does not.
        if (a->size == 4 && host != a->text())
            return refuse(subject("is an IPv4 address in an unusual spelling (as four decimal numbers: " + a->text() + ")"));
        return std::vector<IpAddress>{*a};
    }
    if (ends_in_number(host)) return refuse(subject("is neither a host name nor a valid IPv4 address"));
    if (!lookup) return std::vector<IpAddress>{};
    // A name: its addresses as this machine resolves them. Every one must be public (a connection may go to any of
    // them, and a proxy resolves the name again); and there must be one, or nothing is known of where it leads.
    std::vector<IpAddress> found;
    std::string why;
    const auto t = std::find_if(test_hosts_.begin(), test_hosts_.end(), [&](const TestHost& x) { return equal_ci(x.name, host); });
    bool passing = false;   // a refusal that may not hold for long: not kept as the URL's answer
    if (t != test_hosts_.end()) {
        if (t->timeout) {
            why = std::format("no answer within {} s", (timeout_ms + 999) / 1000);
            passing = true;
        } else {
            found = t->addresses;
        }
    } else if (auto r = lookup_host(host, timeout_ms, &passing)) {
        found = std::move(*r);
    } else {
        why = std::move(r.error().message);
    }
    if (transient) *transient = found.empty() && passing;
    if (found.empty()) {
        if (why.empty()) why = "no address";
        return refuse(subject("could not be resolved here (" + why + "), so its addresses could not be checked"));
    }
    for (const IpAddress& a : found)
        if (kind(a) != AddressKind::kPublic) return refuse_address(a);
    return found;
}

}  // namespace fp4::server
