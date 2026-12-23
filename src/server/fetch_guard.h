// fetch_guard.h - which addresses the URL fetcher (fetch.h) may connect to. A client that sends a picture URL makes
// the server open a connection; without a rule it could point the server at the machine itself (127.0.0.1, a local
// admin page), the local network (10/8, 192.168/16) or a cloud's metadata service (169.254.169.254). So by default
// the fetcher connects only to public addresses, and --image-fetch-private allows the others.
//
// The rule is applied to the address a connection is actually opened to, after the name lookup and on every
// redirect hop (fetch_linux.cpp: libcurl's open-socket callback), so a name that resolves to 127.0.0.1, or one whose
// answer changes between two lookups, gains nothing. Through a proxy the proxy makes the connection: then the
// server checks the URL's host as written (an address or a localhost name), and the name lookup is the proxy's.
//
// Portable: no libcurl and no system headers, so the tests check the tables on their own.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>

namespace fp4::server {

enum class AddressKind : uint8_t {
    kPublic,
    kUnspecified,   // 0.0.0.0/8, ::
    kLoopback,      // 127/8, ::1
    kPrivate,       // 10/8, 172.16/12, 192.168/16, fc00::/7, fec0::/10, 64:ff9b:1::/48
    kShared,        // 100.64/10 (carrier-grade NAT, also used by VPNs such as Tailscale)
    kLinkLocal,     // 169.254/16 (cloud metadata services), fe80::/10
    kMulticast,     // 224/4, ff00::/8
    kReserved,      // the rest of the special-purpose ranges: documentation, benchmarking, 240/4, broadcast, ...
};

// A few words for an error message: "loopback", "private network", ...
const char* address_kind_name(AddressKind kind) noexcept;

// a[0] is the first byte as written (127 of 127.0.0.1).
AddressKind ipv4_kind(const uint8_t a[4]) noexcept;
// IPv6; the forms that carry an IPv4 address (IPv4-mapped ::ffff:0:0/96, IPv4-translated ::ffff:0:0:0/96,
// IPv4-compatible ::/96, NAT64 64:ff9b::/96, 6to4 2002::/16) are judged by that address. Only global unicast
// (2000::/3) can be public.
AddressKind ipv6_kind(const uint8_t a[16]) noexcept;

// The kind of a host written as an address: dotted IPv4 in the forms a name lookup accepts (127.1, 0x7f.0.0.1,
// 2130706433), or IPv6 with or without brackets and zone ("[::1]", "fe80::1%eth0"). nullopt: not an address.
std::optional<AddressKind> host_address_kind(std::string_view host) noexcept;

// "localhost", a name under .localhost (RFC 6761: they never leave the machine) and the same with a trailing dot.
bool localhost_name(std::string_view host) noexcept;

// The proxy libcurl would take from the environment for a URL (lib/url.c's detect_proxy and noproxy.c): no_proxy
// (or NO_PROXY) first, "*" or a list of names, domains (".example.com" or "example.com" with its subdomains),
// addresses and address/bits ranges, separated by commas or blanks; then <scheme>_proxy (for https also
// HTTPS_PROXY; for http the lowercase name only, as libcurl, since HTTP_PROXY can be set by a CGI request header),
// then all_proxy, ALL_PROXY. Empty: no proxy. `getenv` is the environment (the tests give their own).
using GetEnv = std::function<const char*(const char*)>;
std::string proxy_for(std::string_view scheme, std::string_view host, const GetEnv& getenv);

}  // namespace fp4::server
