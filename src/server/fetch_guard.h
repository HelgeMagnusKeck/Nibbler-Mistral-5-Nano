// fetch_guard.h - which addresses the URL fetcher (fetch.h) may connect to. A client that sends a picture URL makes
// the server open a connection; without a rule it could point the server at the machine itself (127.0.0.1, a local
// admin page), the local network (10/8, 192.168/16) or a cloud's metadata service (169.254.169.254) and read the
// answer back. So by default the fetcher connects to public addresses only, on every redirect hop, and
// --image-fetch-private (FetchLimits::allow_private) allows the others.
//
// "Public" is decided on addresses, never on spellings: the IANA special-purpose registries for IPv4 and IPv6 (the
// IPv6 forms that carry an IPv4 address judged by that address), then this machine's own networks, which are not
// public for this server even when they are globally routable (a router's admin page in our own /64, a service of
// ours on all interfaces): its interface addresses, the on-link prefix of each, the /64 around each IPv6 address (a
// DHCPv6 address comes as a /128), and the routes the system sends without a gateway. When the system gives no list
// of them, no address counts as public. Every hop's host is first brought to the form the request will carry (an
// international name in its ASCII form; on Windows IPv4 in dotted decimal, which libcurl writes itself), and a host
// that cannot be (characters no host name has, an unusual IPv4 spelling a proxy might read otherwise) is refused.
// The client is told only that a host does not lead to a public address; which kind of address, and the address
// itself, go to the server's log (what a name resolves to inside this network is not the client's to learn).
//
// Where the check is made, before a hop's request:
// - Linux, direct: libcurl's open-socket callback sees every address it is about to connect to, after its own name
//   lookup, so a name that resolves to 127.0.0.1, or to another address on a second lookup, gains nothing.
// - Windows, direct: WinHTTP has no connect hook, so the name is looked up here, every address checked, and the
//   request held to a checked address: plain http by the address in the URL and the name in the Host line, https by
//   WINHTTP_OPTION_RESOLUTION_HOSTNAME (TLS name and certificate stay the URL's). The address connected to is read
//   back after the request is sent and must be a checked one, a public one or the proxy's. The certificate check
//   fetches nothing (WINHTTP_SERVER_CERT_CHAIN_DISABLE_AIA): Windows would otherwise GET the issuer URL a server's
//   certificate names, anywhere, inside WinHttpSendRequest. Linux (OpenSSL) never fetches one.
// - Through a proxy, on both: the proxy is the machine owner's choice, so its own address is not checked. The URL's
//   host is looked up here and every address must be public; a name that does not resolve here is refused (the
//   proxy might resolve it to anything). The proxy is then held to a checked address where the protocol lets it:
//   plain http by the address in the request line (Host line: the name); https on Linux by CURLOPT_CONNECT_TO (the
//   CONNECT or SOCKS target is the address, SNI and certificate stay the name's). WinHTTP sends an https CONNECT with
//   the URL's name and cannot be told otherwise, so through a Windows proxy https rests on the check here and on the
//   proxy: a name whose answer changes between our lookup and the proxy's (DNS rebinding), or that the proxy's own
//   DNS answers otherwise (split horizon), reaches what the proxy reaches. A proxy reaches more than this machine
//   does in other ways too: a local agent proxy (a zero-trust client on 127.0.0.1) reaches private applications by
//   their public-looking names. Such a proxy must refuse private destinations itself.
//
// What no check here can see: this machine's public WAN address behind a NAT router belongs to the router, not to an
// interface, and is taken as public; a client learns it from the first picture request it points at its own server,
// and many routers answer their admin pages and forwarded ports on it (hairpin NAT). Routed internal networks with
// global addresses that are not on a link of this machine (another /64 behind the home router, a VPN's split routes
// through a gateway, a company's IPv6) are not recognised either. NAT64 with a network-specific prefix (RFC 6052) is
// not recognised: only the well-known prefix 64:ff9b::/96 is judged by the IPv4 address it carries; learning a
// network's own prefix needs a DNS query (RFC 7050) on the request path and trusts its unauthenticated answer, and
// such networks are rare for this server (a laptop or a DGX Spark).
//
// The classifier and the parsers are tested on their own (tests/server/fetch_guard_tests.cpp).
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/gpu/result.h"
#include "src/server/fetch.h"

namespace fp4::server {

enum class AddressKind : uint8_t {
    kPublic,
    kUnspecified,    // 0.0.0.0/8, ::
    kLoopback,       // 127/8, ::1
    kPrivate,        // 10/8, 172.16/12, 192.168/16, fc00::/7, fec0::/10, 64:ff9b:1::/48
    kShared,         // 100.64/10 (carrier-grade NAT, also used by VPNs such as Tailscale)
    kLinkLocal,      // 169.254/16 (cloud metadata services), fe80::/10
    kMulticast,      // 224/4, ff00::/8
    kReserved,       // the other special-purpose ranges: documentation, benchmarking, 240/4, 2001::/23, Azure's ...
    kThisMachine,    // one of this machine's interface addresses (AddressGuard only)
    kLocalNetwork,   // on a link of this machine: an interface's prefix, its /64, an on-link route (AddressGuard only)
    kUnverified,     // public by the registries, but this machine's networks could not be read (AddressGuard only)
};

// A few words for the log, with the article: "a loopback address", "an address of this machine".
const char* address_kind_name(AddressKind kind) noexcept;

// An IPv4 or IPv6 address in network byte order.
struct IpAddress {
    uint8_t bytes[16] = {};
    uint8_t size = 0;   // 4: IPv4, 16: IPv6
    bool operator==(const IpAddress&) const = default;
    std::string text() const;       // "127.0.0.1", "::1" (the system's inet_ntop form)
    std::string url_text() const;   // as a URL's host: "127.0.0.1", "[::1]"
};

// a[0] is the first byte as written (127 of 127.0.0.1).
AddressKind ipv4_kind(const uint8_t a[4]) noexcept;
// IPv6; the forms that carry an IPv4 address (IPv4-mapped ::ffff:0:0/96, IPv4-translated ::ffff:0:0:0/96,
// IPv4-compatible ::/96, NAT64 64:ff9b::/96, 6to4 2002::/16) are judged by that address. Only global unicast
// (2000::/3) can be public, and not its special ranges (2001::/23 with Teredo, documentation, ...).
AddressKind ipv6_kind(const uint8_t a[16]) noexcept;
AddressKind address_kind(const IpAddress& a) noexcept;
// The IPv4 address an IPv6 address of one of those forms carries (a connection to it ends at that IPv4 address).
std::optional<IpAddress> embedded_ipv4(const IpAddress& a) noexcept;
// The same address in the form sockets compare: an IPv4-mapped address (::ffff:a.b.c.d, what a dual-stack socket
// reports for an IPv4 peer) as its IPv4 address, any other as it is.
IpAddress unmapped(const IpAddress& a) noexcept;

// A host written as an address: dotted IPv4 in the forms a name lookup accepts (127.1, 0x7f.0.0.1, 0177.0.0.1,
// 2130706433, a trailing dot), or IPv6 with or without brackets and zone ("[::1]", "fe80::1%eth0"). nullopt: a name.
std::optional<IpAddress> parse_host_address(std::string_view host) noexcept;
std::optional<AddressKind> host_address_kind(std::string_view host) noexcept;

// "localhost", a name under .localhost (RFC 6761: they never leave the machine), and the same with a trailing dot.
bool localhost_name(std::string_view host) noexcept;

// A host name in the ASCII form a request carries: an international name (UTF-8) converted by the system's IDNA
// rules (Windows IdnToAscii, libcurl's libidn2 on Linux), which also map look-alikes ("ｌｏｃａｌｈｏｓｔ" is
// "localhost", "①⓪.⓪.⓪.①" is "10.0.0.1"); an ASCII host as it is. nullopt: it has no ASCII form.
std::optional<std::string> ascii_host(std::string_view host);

// The address in a sockaddr_in or sockaddr_in6 (`sa` points at one of `len` bytes); nullopt for other families.
std::optional<IpAddress> address_of(const void* sa, size_t len) noexcept;

// One of this machine's networks: an interface address with the length of its on-link prefix, or (route) a prefix the
// system sends to without a gateway.
struct LocalNetwork {
    IpAddress address;
    int prefix_bits = 0;
    bool route = false;
};
// This machine's networks as the system lists them now (GetAdaptersAddresses and GetIpForwardTable2; getifaddrs,
// /proc/net/route and /proc/net/ipv6_route); nullopt when the system gives no list.
std::optional<std::vector<LocalNetwork>> local_networks();

// The networks the guard compares with: a source's list (local_networks() for the system's), its public entries
// only (the others are refused by their kind already), read again when older than `refresh`. A failed read is not
// kept: the next call reads again, and meanwhile the last list is used until it is older than `stale`, then none.
class NetworkCache {
public:
    using Source = std::function<std::optional<std::vector<LocalNetwork>>()>;
    explicit NetworkCache(Source source, std::chrono::milliseconds refresh = std::chrono::seconds(5),
                          std::chrono::milliseconds stale = std::chrono::seconds(60));
    // The list, or null when there is none to go by.
    std::shared_ptr<const std::vector<LocalNetwork>> get();
    static NetworkCache& system();

private:
    Source source_;
    std::chrono::milliseconds refresh_, stale_;
    std::mutex mu_;
    std::shared_ptr<const std::vector<LocalNetwork>> kept_;
    std::chrono::steady_clock::time_point read_at_;   // of the list kept
};

// The addresses the system's resolver (or `resolver`, for the tests) gives `host` (a name), waiting at most
// timeout_ms, on a thread of its own (a resolver that hangs costs the wait and no more; at most 32 lookups are pending
// at once). The error is a sentence: no address, no answer in time, too many pending; `transient` (when given) says
// whether the same lookup may well answer later (all but "no address").
using Resolver = std::function<std::optional<std::vector<IpAddress>>(const std::string&)>;
Result<std::vector<IpAddress>> lookup_host(std::string_view host, uint32_t timeout_ms, bool* transient = nullptr,
                                           const Resolver& resolver = {});

// The proxy libcurl would take from the environment for a URL (lib/url.c's detect_proxy and noproxy.c): no_proxy
// (or NO_PROXY) first, "*" or a list of names, domains (".example.com" or "example.com" with its subdomains),
// addresses and address/bits ranges, separated by commas (blanks around an entry are skipped; one between two
// entries ends the list, as in libcurl); then <scheme>_proxy (for https also HTTPS_PROXY; for http the lowercase name
// only, as libcurl, since HTTP_PROXY can be set by a CGI request header), then all_proxy, ALL_PROXY. Empty: no proxy.
// `getenv` is the environment (the tests give their own). The Linux fetcher sets the result on libcurl itself, so it
// knows whether a hop connects to the URL's host (checked at connect) or to a proxy.
using GetEnv = std::function<const char*(const char*)>;
std::string proxy_for(std::string_view scheme, std::string_view host, const GetEnv& getenv);

// Whether `to` is an address of a proxy in a WinHTTP proxy list ("[scheme=][scheme://]host[:port]" entries between
// ';' or blanks; a name looked up within timeout_ms), compared in the unmapped form.
bool proxy_list_has(std::string_view list, const IpAddress& to, uint32_t timeout_ms);

// A redirect's Location resolved against the URL it came from (RFC 3986 section 5.2: absolute, //authority,
// /path, ?query or a relative path with dot segments), without a fragment; nullopt when `base` is not an absolute
// http(s) URL. The scheme rules (http and https only, never from https to http) are the caller's.
std::optional<std::string> resolve_redirect(std::string_view base, std::string_view location);

// The Host line's value for host:port (the port left out when it is the scheme's default).
std::string host_line(std::string_view host, uint16_t port, bool https);
// The checked address a proxied hop is held to: the first IPv4 address (a proxy reaches IPv4 more surely), else the
// first. `checked` is not empty.
const IpAddress& pin_for_proxy(const std::vector<IpAddress>& checked) noexcept;

// The rule as one fetcher applies it: FetchLimits::allow_private and the tests' hooks.
class AddressGuard {
public:
    explicit AddressGuard(const FetchLimits& lim);

    bool active() const noexcept { return active_; }   // false: --image-fetch-private, every address allowed

    // address_kind (lim.test_public counting as public), then, for a public address, this machine's networks
    // (NetworkCache::system(), or lim.test_local in its place): kUnverified when there is no list to go by.
    AddressKind kind(const IpAddress& a) const;

    // Before a hop's request, `host` in its ASCII form (ascii_host): its spelling, then a localhost name or an
    // address in any spelling; then, with `lookup`, a name's addresses within timeout_ms (lim.test_hosts first, then
    // the system's resolver): at least one, every one public. The addresses (for an address, itself; empty: a name
    // not looked up), or the sentence that refuses the hop; `transient` (when given) is set when the refusal may not
    // hold for long (a lookup that did not answer in time or could not start, or an address refused only because the
    // machine's network list is unavailable), so it is not kept as the URL's answer.
    Result<std::vector<IpAddress>> check_host(std::string_view host, bool redirect, bool lookup, uint32_t timeout_ms,
                                              bool* transient = nullptr) const;

    // The sentence for a connection to a non-public `address` that `host` led to (connect time): that the host does
    // not lead to a public address; the kind of address and the address go to the log, with `note` when not empty.
    std::string refusal(std::string_view host, const IpAddress& address, bool redirect, std::string_view note = {}) const;

    // lim.test_hosts' addresses for `host`, or nullptr: what libcurl is told to resolve it to (CURLOPT_RESOLVE).
    const std::vector<IpAddress>* test_addresses(std::string_view host) const noexcept;
    // lim.test_pin: the address a request is held to in place of the checked one.
    const std::optional<IpAddress>& test_pin() const noexcept { return test_pin_; }

private:
    struct TestHost {
        std::string name;
        std::vector<IpAddress> addresses;
        bool timeout = false;   // "name=timeout": a lookup that does not answer in time
    };
    void log(const std::string& line) const;

    bool active_ = true;
    std::vector<IpAddress> test_public_;
    std::optional<IpAddress> test_pin_;
    std::vector<TestHost> test_hosts_;
    std::shared_ptr<const std::vector<LocalNetwork>> test_local_;   // null: the system's list
    bool test_unavailable_ = false;                                 // lim.test_local "unavailable": no list at all
    std::function<void(std::string_view)> log_;
};

}  // namespace fp4::server
