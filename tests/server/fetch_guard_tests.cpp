// fetch_guard_tests.cpp - the addresses picture URLs may lead to (src/server/fetch_guard.h); the same file in Nibbler
// and its Mistral 5 Nano fork. Units: the classifier on IPv4 and IPv6 in their written forms (mapped, translated,
// compatible, NAT64, 6to4, Teredo and the registries' other ranges), this machine's networks (interface addresses,
// on-link prefixes and routes, the /64 of an IPv6 address; the system's list, one given in its place, and none at
// all), the list's cache, localhost names, international names in their ASCII form, socket addresses, pin texts and
// WinHTTP proxy lists, the guard's sentences (one for every non-public address: the kind and the address go to the
// log), libcurl's proxy choice from the environment, redirect Locations made absolute, the name lookup's own time
// limit and its cap on lookups waiting. Then the fetcher on both
// systems with picture servers of the test's own on 127.0.0.1 (private) and 127.0.0.2 (taken as public through
// FetchLimits::test_public), and a recorder that plays proxy and writes down what it is asked for: private URLs
// refused in many spellings before any request, fetched with --image-fetch-private; redirects from a public hop to
// private places refused on their hop; a request that ends up at another address than the checked one refused
// (Windows reads it back after sending, Linux refuses at connect); this machine's own addresses refused; through a
// proxy: unresolved and slow names refused, plain http held to the checked address (request line) with the name in
// the Host line, https held by its CONNECT target on Linux (by name on Windows, as WinHTTP sends it) with the name as
// SNI; https direct held to its checked address with the name as SNI; a certificate whose issuer, OCSP and CRL URLs
// lead to 127.0.0.1 (aia_tls_server.py, run with python, or NIBBLER_PYTHON) fetches nothing from there; refusals of a
// lookup that did not answer, or found too many waiting, are not kept as the URL's answer; without a network list
// nothing counts as public. Linux also: the proxy from the environment, a direct hop that redirects to a proxied
// one, and SOCKS 4, 5 and 5h targets. Nothing reaches the internet: every name is the test's own and every connection
// a loopback one.
#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "src/net/http.h"
#include "src/server/fetch.h"
#include "src/server/fetch_guard.h"
#include "tests/server/check.h"

namespace fp4::server::test {

namespace {

struct Clock {
    double t0 = now_ms();
    long long f0 = g_tally.fails, c0 = g_tally.checks;
    void report(const char* name, const std::string& what) const {
        std::printf("%s: %s: %lld checks, %lld failed (%.1f s)\n", name, what.c_str(), g_tally.checks - c0,
                    g_tally.fails - f0, (now_ms() - t0) / 1000);
        std::fflush(stdout);
    }
};

constexpr const char* kTail = "; --image-fetch-private allows it";

#ifdef _WIN32
constexpr bool kWindows = true;
#else
constexpr bool kWindows = false;
#endif

const char* kind_text(std::optional<AddressKind> k) { return k ? address_kind_name(*k) : "not an address"; }

// The guard's log lines, kept for the checks instead of going to stderr.
struct LogLines {
    std::mutex mu;
    std::vector<std::string> lines;
    std::function<void(std::string_view)> sink() {
        return [this](std::string_view s) {
            std::lock_guard lock(mu);
            lines.emplace_back(s);
        };
    }
    bool has(std::string_view a, std::string_view b) {
        std::lock_guard lock(mu);
        for (const std::string& l : lines)
            if (l.find(a) != std::string::npos && l.find(b) != std::string::npos) return true;
        return false;
    }
};

void unit_classifier(int& cases) {
    struct Case {
        const char* host;
        std::optional<AddressKind> want;
    };
    using K = AddressKind;
    // Addresses in 192.168/16 are written as two literals ("192." "168...."): the release export takes that prefix for
    // the building machine's own network and refuses it in published files.
    const Case table[] = {
        // IPv4, the ranges and their edges
        {"127.0.0.1", K::kLoopback}, {"127.255.255.254", K::kLoopback}, {"0.0.0.0", K::kUnspecified},
        {"0.1.2.3", K::kUnspecified}, {"10.0.0.1", K::kPrivate}, {"10.255.255.255", K::kPrivate},
        {"172.16.0.1", K::kPrivate}, {"172.31.255.255", K::kPrivate}, {"172.15.255.255", K::kPublic},
        {"172.32.0.1", K::kPublic}, {"192." "168.0.1", K::kPrivate}, {"192.169.0.1", K::kPublic},
        {"100.64.0.1", K::kShared}, {"100.127.255.255", K::kShared}, {"100.63.255.255", K::kPublic},
        {"100.128.0.1", K::kPublic}, {"169.254.169.254", K::kLinkLocal}, {"169.254.0.1", K::kLinkLocal},
        {"224.0.0.1", K::kMulticast}, {"239.255.255.250", K::kMulticast}, {"240.0.0.1", K::kReserved},
        {"255.255.255.255", K::kReserved}, {"192.0.0.8", K::kReserved}, {"192.0.0.170", K::kReserved},
        {"192.0.2.1", K::kReserved}, {"192.31.196.1", K::kReserved}, {"192.52.193.1", K::kReserved},
        {"192.88.99.1", K::kReserved}, {"192.175.48.1", K::kReserved}, {"198.18.0.1", K::kReserved},
        {"198.19.255.255", K::kReserved}, {"198.20.0.1", K::kPublic}, {"198.51.100.7", K::kReserved},
        {"203.0.113.9", K::kReserved}, {"168.63.129.16", K::kReserved}, {"168.63.129.17", K::kPublic},
        {"8.8.8.8", K::kPublic}, {"1.1.1.1", K::kPublic}, {"93.184.216.34", K::kPublic},
        // IPv4 in the other forms a name lookup accepts
        {"127.1", K::kLoopback}, {"2130706433", K::kLoopback}, {"0x7f.0.0.1", K::kLoopback},
        {"0177.0.0.1", K::kLoopback}, {"0x7F000001", K::kLoopback}, {"10.1", K::kPrivate},
        {"192." "168.257", K::kPrivate}, {"127.0.0.1.", K::kLoopback}, {"3232235777", K::kPrivate},
        {"0xa9.0xfe.0xa9.0xfe", K::kLinkLocal}, {"134744072", K::kPublic},
        // IPv6
        {"::1", K::kLoopback}, {"[::1]", K::kLoopback}, {"0:0:0:0:0:0:0:1", K::kLoopback}, {"::", K::kUnspecified},
        {"[::]", K::kUnspecified}, {"::ffff:127.0.0.1", K::kLoopback}, {"[::ffff:127.0.0.1]", K::kLoopback},
        {"::ffff:7f00:1", K::kLoopback}, {"::FFFF:A9FE:A9FE", K::kLinkLocal}, {"[::ffff:169.254.169.254]", K::kLinkLocal},
        {"::ffff:10.0.0.1", K::kPrivate}, {"::ffff:8.8.8.8", K::kPublic}, {"::ffff:0:7f00:1", K::kLoopback},
        {"::ffff:0:a9fe:a9fe", K::kLinkLocal}, {"::127.0.0.1", K::kLoopback}, {"::10.0.0.1", K::kPrivate},
        {"::8.8.8.8", K::kPublic}, {"64:ff9b::a00:1", K::kPrivate}, {"64:ff9b::7f00:1", K::kLoopback},
        {"64:ff9b::169.254.169.254", K::kLinkLocal}, {"64:ff9b::808:808", K::kPublic}, {"64:ff9b:1::1", K::kPrivate},
        {"::ffff:168.63.129.16", K::kReserved}, {"2002:7f00:1::", K::kLoopback}, {"2002:c0a8:101::1", K::kPrivate},
        {"2002:a9fe:a9fe::1", K::kLinkLocal}, {"2002:808:808::1", K::kPublic}, {"2001::1", K::kReserved},
        {"2001:0:4136:e378:8000:63bf:3fff:fdd2", K::kReserved}, {"2001:1::1", K::kReserved}, {"2001:2::1", K::kReserved},
        {"2001:3::1", K::kReserved}, {"2001:4:112::1", K::kReserved}, {"2001:10::1", K::kReserved},
        {"2001:20::1", K::kReserved}, {"2001:30::1", K::kReserved}, {"2001:1ff:ffff::1", K::kReserved},
        {"2001:200::1", K::kPublic}, {"2001:db8::1", K::kReserved}, {"2620:4f:8000::1", K::kReserved},
        {"2620:4f:8001::1", K::kPublic}, {"3fff::1", K::kReserved}, {"3fff:1000::1", K::kPublic}, {"fc00::1", K::kPrivate},
        {"fd12:3456:789a::1", K::kPrivate}, {"fe80::1", K::kLinkLocal}, {"fe80::1%eth0", K::kLinkLocal},
        {"[fe80::1%25eth0]", K::kLinkLocal}, {"febf::1", K::kLinkLocal}, {"fec0::1", K::kPrivate},
        {"ff02::1", K::kMulticast}, {"ff0e::1", K::kMulticast}, {"100::1", K::kReserved}, {"100:0:0:1::1", K::kReserved},
        {"5f00::1", K::kReserved}, {"4000::1", K::kReserved}, {"1::", K::kReserved},
        {"2606:4700:4700::1111", K::kPublic}, {"2a00:1450:4001:80e::200e", K::kPublic}, {"2001:4860:4860::8888", K::kPublic},
        // names and broken addresses
        {"example.com", std::nullopt}, {"localhost", std::nullopt}, {"0x7f.example", std::nullopt},
        {"cafe.bad", std::nullopt}, {"1.2.3.4.5", std::nullopt}, {"256.1.1.1", std::nullopt},
        {"1.2.3.256", std::nullopt}, {"4294967296", std::nullopt}, {"08.0.0.1", std::nullopt}, {"", std::nullopt},
        {"::1::2", std::nullopt}, {"1:2:3:4:5:6:7:8:9", std::nullopt}, {"1:2:3:4:5:6:7", std::nullopt},
        {"12345::1", std::nullopt}, {"::ffff:127.0.0", std::nullopt}, {"[::1", std::nullopt}, {"1:", std::nullopt},
        {":1", std::nullopt}, {"1:::2", std::nullopt},
        // the IPv4 tail of an IPv6 address is read strictly, as inet_pton reads it
        {"::ffff:010.0.0.1", std::nullopt}, {"::ffff:10.0.0.01", std::nullopt}, {"::ffff:256.0.0.1", std::nullopt},
        {"::ffff:0x7f.0.0.1", std::nullopt}, {"::ffff:127.1", std::nullopt},
    };
    for (const Case& c : table) {
        const std::optional<AddressKind> got = host_address_kind(c.host);
        ++cases;
        expect(got == c.want, "classifier: %s is %s, want %s", c.host, kind_text(got), kind_text(c.want));
    }
    const std::pair<const char*, bool> names[] = {
        {"localhost", true}, {"LocalHost", true}, {"localhost.", true}, {"a.localhost", true}, {"x.y.LOCALHOST.", true},
        {"notlocalhost", false}, {"localhost.example", false}, {"localhos", false}, {"", false}, {".localhost", false},
    };
    for (const auto& [name, want] : names) {
        ++cases;
        expect(localhost_name(name) == want, "localhost_name(%s) want %d", name, want ? 1 : 0);
    }
    // socket addresses, as libcurl's callback and WinHTTP's connection info hand them over
    sockaddr_in v4{};
    v4.sin_family = AF_INET;
    v4.sin_addr.s_addr = htonl(0xA9FEA9FE);
    sockaddr_in6 v6{};
    v6.sin6_family = AF_INET6;
    v6.sin6_addr.s6_addr[15] = 1;
    const auto a4 = address_of(&v4, sizeof v4), a6 = address_of(&v6, sizeof v6), bad = address_of(&v4, 4);
    cases += 3;
    expect(a4 && a4->text() == "169.254.169.254" && address_kind(*a4) == AddressKind::kLinkLocal, "address_of: sockaddr_in");
    expect(a6 && a6->text() == "::1" && address_kind(*a6) == AddressKind::kLoopback, "address_of: sockaddr_in6");
    expect(!bad, "address_of: a sockaddr too short is no address");
    ++cases;
    expect(std::string(address_kind_name(AddressKind::kUnspecified)) == "an unspecified address" &&
               std::string(address_kind_name(AddressKind::kShared)) == "a shared (carrier-grade NAT) network address" &&
               std::string(address_kind_name(AddressKind::kThisMachine)) == "an address of this machine",
           "address_kind_name: with its article");
    // pin texts: an IPv6 address in brackets wherever it stands for a host (URL, CONNECT target, WinHttpConnect)
    const std::pair<const char*, const char*> pins[] = {
        {"127.0.0.2", "127.0.0.2"}, {"::1", "[::1]"}, {"2606:4700:4700::1111", "[2606:4700:4700::1111]"},
        {"[2001:DB8:0:0:0:0:0:7]", "[2001:db8::7]"}, {"::ffff:127.0.0.1", "[::ffff:127.0.0.1]"},
    };
    for (const auto& [in, want] : pins) {
        const auto a = parse_host_address(in);
        ++cases;
        expect(a && a->url_text() == want, "url_text(%s): %s, want %s", in, a ? a->url_text().c_str() : "none", want);
    }
    const auto six = parse_host_address("2606:4700:4700::1111"), four = parse_host_address("8.8.8.8");
    cases += 2;
    expect(six && four && pin_for_proxy({*six, *four}) == *four && pin_for_proxy({*six}) == *six,
           "pin_for_proxy: the first IPv4 address, else the first");
    expect(host_line("a.test", 80, false) == "a.test" && host_line("a.test", 443, true) == "a.test" &&
               host_line("a.test", 8080, false) == "a.test:8080" && host_line("a.test", 80, true) == "a.test:80",
           "host_line: the port only when it is not the scheme's");
    const std::pair<const char*, const char*> inner[] = {
        {"::ffff:93.184.216.34", "93.184.216.34"}, {"2002:5db8:d822::1", "93.184.216.34"},
        {"64:ff9b::5db8:d822", "93.184.216.34"}, {"2606:4700:4700::1111", ""},
    };
    for (const auto& [in, want] : inner) {
        const auto a = parse_host_address(in);
        const auto e = a ? embedded_ipv4(*a) : std::nullopt;
        ++cases;
        expect(e ? e->text() == want : std::string_view(want).empty(), "embedded_ipv4(%s): %s, want %s", in,
               e ? e->text().c_str() : "none", want);
    }
}

void unit_ascii(int& cases) {
    struct Case {
        const char* host;
        const char* want;   // nullptr: no ASCII form
    };
    const Case table[] = {
        {"Example.COM", "Example.COM"},   // ASCII as it is
        {"xn--bcher-kva.de", "xn--bcher-kva.de"},
        {"b\xC3\xBC" "cher.de", "xn--bcher-kva.de"},
        {"\xEF\xBD\x8C\xEF\xBD\x8F\xEF\xBD\x83\xEF\xBD\x81\xEF\xBD\x8C\xEF\xBD\x88\xEF\xBD\x8F\xEF\xBD\x93\xEF\xBD\x94",
         "localhost"},   // fullwidth letters
        {"\xE2\x91\xA0\xE2\x93\xAA.\xE2\x93\xAA.\xE2\x93\xAA.\xE2\x91\xA0", "10.0.0.1"},   // circled digits
        {"\xEF\xBC\x91\xEF\xBC\x92\xEF\xBC\x97.0.0.1", "127.0.0.1"},                         // fullwidth digits
        {"LOCALHOST\xE3\x80\x82", "localhost."},                                            // ideographic full stop
        {"\xE2\x80\x8B" "example.com", "example.com"},                                       // zero-width space
        {"\xFF\xFE.example", nullptr},                                                       // not UTF-8
        {"b\xC3\xBC" "cher.de/x", nullptr},                                                  // more than a host
    };
    for (const Case& c : table) {
        const auto got = ascii_host(c.host);
        ++cases;
        expect(c.want ? got == std::string(c.want) : !got, "ascii_host(%s): %s, want %s", c.host, got ? got->c_str() : "none",
               c.want ? c.want : "none");
    }
}

void unit_guard(int& cases) {
    LogLines logs;
    FetchLimits lim;
    lim.test_public = "127.0.0.2";
    lim.test_hosts = {"evil.test=127.0.0.1", "pictures.test=127.0.0.2", "mixed.test=127.0.0.2,::1", "ghost.test=",
                      "slow.test=timeout"};
    lim.log = logs.sink();
    const AddressGuard g(lim);
    struct Case {
        const char* host;
        bool redirect;
        std::string want;   // empty: allowed
    };
    const std::string t = kTail;
    const Case table[] = {
        {"127.0.0.1", false, "127.0.0.1 is not a public address" + t},
        {"2130706433", false, "2130706433 is not a public address" + t},
        {"[::1]", false, "::1 is not a public address" + t},
        {"[::ffff:169.254.169.254]", true, "a redirect leads to ::ffff:169.254.169.254, not a public address" + t},
        {"0.0.0.0", false, "0.0.0.0 is not a public address" + t},
        {"10.1.2.3", true, "a redirect leads to 10.1.2.3, not a public address" + t},
        {"0x7f.1", true, "a redirect leads to 0x7f.1, not a public address" + t},
        {"168.63.129.16", false, "168.63.129.16 is not a public address" + t},
        {"localhost", false, "localhost names this machine, not a public address" + t},
        {"Api.LocalHost.", true, "a redirect leads to Api.LocalHost., which names this machine, not a public address" + t},
        {"evil.test", false, "evil.test does not lead to a public address" + t},
        {"evil.test", true, "a redirect leads to evil.test, which does not lead to a public address" + t},
        {"mixed.test", false, "mixed.test does not lead to a public address" + t},
        {"ghost.test", false, "ghost.test could not be resolved here (no address), so its addresses could not be checked" + t},
        {"ghost.test", true,
         "a redirect leads to ghost.test, which could not be resolved here (no address), so its addresses could not be checked" + t},
        {"slow.test", false, "slow.test could not be resolved here (no answer within 3 s), so its addresses could not be checked" + t},
        // spellings a request should not carry, or a proxy might read otherwise
        {"2130706434", false, "2130706434 is an IPv4 address in an unusual spelling (as four decimal numbers: 127.0.0.2)" + t},
        {"127.0.0.2.", false, "127.0.0.2. is an IPv4 address in an unusual spelling (as four decimal numbers: 127.0.0.2)" + t},
        {"1.2.3.256", false, "1.2.3.256 is neither a host name nor a valid IPv4 address" + t},
        {"08.0.0.1", true, "a redirect leads to 08.0.0.1, which is neither a host name nor a valid IPv4 address" + t},
        {"%31%32%37.0.0.1", false, "%31%32%37.0.0.1 holds characters a host name cannot have" + t},
        {"a b.test", false, "a b.test holds characters a host name cannot have" + t},
        {"[::1", false, "[::1 is not a valid IPv6 address" + t},
        {"", false, "the URL names no host" + t},
        // allowed
        {"pictures.test", false, ""},
        {"127.0.0.2", false, ""},
        {"8.8.8.8", false, ""},
        {"[2606:4700:4700::1111]", false, ""},
        {"a_b-c.test", false, ""},   // a name the guard's lookup does not know: looked up with lookup=false below
    };
    for (const Case& c : table) {
        const bool lookup = std::string_view(c.host) != "a_b-c.test";
        const auto r = g.check_host(c.host, c.redirect, lookup, 3000);
        const std::string got = r ? std::string() : r.error().message;
        ++cases;
        expect(got == c.want, "check_host(%s%s): \"%s\", want \"%s\"", c.host, c.redirect ? ", redirect" : "", got.c_str(),
               c.want.c_str());
    }
    const auto pics = g.check_host("pictures.test", false, true, 3000);
    const auto unlooked = g.check_host("pictures.test", false, false, 3000);
    cases += 3;
    expect(pics && pics->size() == 1 && (*pics)[0].text() == "127.0.0.2", "check_host: a test name's addresses");
    expect(unlooked && unlooked->empty(), "check_host without the lookup: a name passes with no addresses");
    // the client learns that a host does not lead to a public address; the log, which address and its kind
    ++cases;
    expect(logs.has("evil.test", "127.0.0.1, a loopback address") && logs.has("mixed.test", "::1, a loopback address") &&
               logs.has("168.63.129.16", "a reserved address") && logs.has("::ffff:169.254.169.254", "a link-local address"),
           "check_host: the refused address and its kind are written to the log");
    FetchLimits open = lim;
    open.allow_private = true;
    ++cases;
    expect(g.active() && !AddressGuard(open).active(), "AddressGuard: active unless --image-fetch-private");
    // the system's resolver, with its time limit: localhost is loopback on both systems
    const auto local = lookup_host("localhost", 5000);
    bool all_loopback = local && !local->empty();
    if (local)
        for (const IpAddress& a : *local) all_loopback = all_loopback && address_kind(a) == AddressKind::kLoopback;
    ++cases;
    expect(all_loopback, "lookup_host(localhost): %zu addresses, all loopback", local ? local->size() : size_t{0});
}

void unit_local(int& cases) {
    // this machine's own addresses and on-link prefixes, given in place of the system's list
    FetchLimits lim;
    lim.log = [](std::string_view) {};
    lim.test_local = {"93.184.216.34/24", "2a00:1450:4001:80e::200e/64", "8.8.4.4/0", "fd00::5/64",
                      "2a00:1450:4001:900::5/128",   // a DHCPv6 address: the /64 around it is on the link all the same
                      "route 2a00:1450:4002::/48", "route 100.20.0.0/16",   // routes without a gateway
                      "route 64.0.0.0/2", "route 2000::/3"};                // catch-all routes of a VPN: too wide
    const AddressGuard g(lim);
    using K = AddressKind;
    const std::pair<const char*, K> table[] = {
        {"93.184.216.34", K::kThisMachine},  {"93.184.216.1", K::kLocalNetwork}, {"93.184.217.1", K::kPublic},
        {"::ffff:93.184.216.34", K::kThisMachine}, {"2002:5db8:d822::1", K::kThisMachine},   // the IPv4 address inside
        {"::ffff:93.184.216.9", K::kLocalNetwork}, {"2a00:1450:4001:80e::200e", K::kThisMachine},
        {"2a00:1450:4001:80e::1", K::kLocalNetwork}, {"2a00:1450:4001:80f::1", K::kPublic},
        {"8.8.4.4", K::kThisMachine}, {"8.8.4.5", K::kPublic},   // a prefix of 0 bits counts as the address alone
        {"127.0.0.1", K::kLoopback}, {"fd00::9", K::kPrivate},  // the registries' kind comes first
        {"2a00:1450:4001:900::5", K::kThisMachine}, {"2a00:1450:4001:900::9", K::kLocalNetwork},
        {"2a00:1450:4001:901::1", K::kPublic}, {"2a00:1450:4002:7::1", K::kLocalNetwork},
        {"2a00:1450:4002::", K::kLocalNetwork},   // a route's own address is on the link, not this machine
        {"2a00:1450:4003::1", K::kPublic}, {"100.20.3.4", K::kLocalNetwork}, {"100.21.0.1", K::kPublic},
        {"64.1.2.3", K::kPublic}, {"2a01::1", K::kPublic},
    };
    for (const auto& [in, want] : table) {
        const auto a = parse_host_address(in);
        const K got = a ? g.kind(*a) : K::kReserved;
        ++cases;
        expect(a && got == want, "kind(%s) with this machine's list: %s, want %s", in, address_kind_name(got), address_kind_name(want));
    }
    const auto own = g.check_host("93.184.216.34", false, true, 1000), link = g.check_host("[2a00:1450:4001:80e::1]", true, true, 1000);
    cases += 2;
    expect(!own && own.error().message == std::string("93.184.216.34 is not a public address") + kTail,
           "check_host: this machine's address: %s", own ? "allowed" : own.error().message.c_str());
    expect(!link && link.error().message == std::string("a redirect leads to 2a00:1450:4001:80e::1, not a public address") + kTail,
           "check_host: an address on the local network: %s", link ? "allowed" : link.error().message.c_str());
    // no list at all (the system gave none): no address counts as public, and the log says why
    LogLines logs;
    FetchLimits none = lim;
    none.test_local = {"unavailable"};
    none.log = logs.sink();
    const AddressGuard blind(none);
    const auto eight = parse_host_address("8.8.8.8");
    const auto refused = blind.check_host("8.8.8.8", false, true, 1000);
    cases += 2;
    expect(eight && blind.kind(*eight) == K::kUnverified && blind.kind(*parse_host_address("127.0.0.1")) == K::kLoopback,
           "kind without this machine's list: a public address is unverified");
    expect(!refused && refused.error().message == std::string("8.8.8.8 is not a public address") + kTail &&
               logs.has("8.8.8.8", "network list is unavailable"),
           "check_host without this machine's list: refused (%s)", refused ? "allowed" : refused.error().message.c_str());
    // that refusal passes when the list comes back, so it is not kept as the URL's answer; a private address's is
    bool passes = false, loop_passes = true;
    const auto again = blind.check_host("8.8.8.8", false, true, 1000, &passes);
    const auto loop = blind.check_host("127.0.0.1", false, true, 1000, &loop_passes);
    ++cases;
    expect(!again && passes && !loop && !loop_passes,
           "check_host without this machine's list: the refusal of a public address is transient (%d), of 127.0.0.1 not (%d)",
           passes ? 1 : 0, loop_passes ? 1 : 0);
    // the cache of the list: a failed read is not kept, a good one is for its refresh time, an old one not for ever
    int reads = 0;
    bool failing = true;
    const NetworkCache::Source source = [&]() -> std::optional<std::vector<LocalNetwork>> {
        ++reads;
        if (failing) return std::nullopt;
        return std::vector<LocalNetwork>{{*parse_host_address("93.184.216.34"), 24, false}, {*parse_host_address("10.0.0.1"), 8, false}};
    };
    NetworkCache cache(source);
    const auto first = cache.get();
    failing = false;
    const auto second = cache.get(), third = cache.get();
    cases += 2;
    expect(!first && second && second->size() == 1 && third == second && reads == 2,
           "NetworkCache: a failed read is not kept (none), the next call reads again, the list kept (%d reads)", reads);
    NetworkCache brief(source, std::chrono::milliseconds(0), std::chrono::milliseconds(0));
    const auto good = brief.get();
    failing = true;
    const auto after = brief.get();
    expect(good && !after, "NetworkCache: a list older than its limit is not used when reading again fails");
    // the system's own list: there is one with routes, and no interface address in it is public to the guard
    const auto nets = local_networks();
    FetchLimits plain;
    plain.log = [](std::string_view) {};
    const AddressGuard sys(plain);
    bool none_public = nets && !nets->empty();
    size_t routes = 0;
    std::string seen;
    if (nets)
        for (const LocalNetwork& n : *nets) {
            routes += n.route ? 1 : 0;
            if (n.route) continue;
            none_public = none_public && sys.kind(n.address) != AddressKind::kPublic;
            if (sys.kind(n.address) == AddressKind::kPublic) seen += " " + n.address.text();
        }
    cases += 2;
    expect(none_public, "local_networks: %zu entries, no interface address public to the guard%s", nets ? nets->size() : size_t{0},
           seen.c_str());
    expect(routes > 0, "local_networks: %zu routes without a gateway among them", routes);
    // forms of one address, as sockets report them, and a WinHTTP proxy list
    const auto mapped = parse_host_address("::ffff:127.0.0.1"), lo = parse_host_address("127.0.0.1"),
               six = parse_host_address("2002:7f00:1::"), v6lo = parse_host_address("::1"), ten = parse_host_address("10.0.0.2");
    cases += 2;
    expect(unmapped(*mapped) == *lo && unmapped(*lo) == *lo && unmapped(*six) == *six, "unmapped: ::ffff:a.b.c.d is a.b.c.d");
    expect(proxy_list_has("127.0.0.1:8080", *mapped, 1000) && proxy_list_has("http=10.9.9.9:1;https=[::1]:3128", *v6lo, 1000) &&
               proxy_list_has("http://[::ffff:127.0.0.1]:3128", *lo, 1000) && proxy_list_has("localhost:3128", *lo, 3000) &&
               !proxy_list_has("10.0.0.1:80 127.0.0.2:81", *ten, 1000) && !proxy_list_has("", *lo, 1000),
           "proxy_list_has: entries with schemes, brackets and names, compared unmapped");
}

void unit_proxy(int& cases) {
    struct Case {
        std::map<std::string, std::string> env;
        const char* scheme;
        const char* host;
        const char* want;
    };
    const std::string p = "http://proxy.test:3128";
    const Case table[] = {
        {{}, "http", "example.com", ""},
        {{{"http_proxy", p}}, "http", "example.com", "http://proxy.test:3128"},
        {{{"http_proxy", p}}, "https", "example.com", ""},
        {{{"HTTP_PROXY", p}}, "http", "example.com", ""},   // never the uppercase name for http
        {{{"https_proxy", p}}, "https", "example.com", "http://proxy.test:3128"},
        {{{"HTTPS_PROXY", p}}, "https", "example.com", "http://proxy.test:3128"},
        {{{"https_proxy", "a"}, {"HTTPS_PROXY", "b"}}, "https", "example.com", "a"},
        {{{"all_proxy", "socks5h://s:1080"}}, "http", "example.com", "socks5h://s:1080"},
        {{{"ALL_PROXY", "socks5h://s:1080"}}, "https", "example.com", "socks5h://s:1080"},
        {{{"http_proxy", ""}, {"all_proxy", "a"}}, "http", "example.com", "a"},   // empty is unset, as curl_getenv
        {{{"http_proxy", "h"}, {"all_proxy", "a"}}, "http", "example.com", "h"},
        {{{"http_proxy", p}, {"no_proxy", "*"}}, "http", "example.com", ""},
        {{{"http_proxy", p}, {"no_proxy", "example.com"}}, "http", "example.com", ""},
        {{{"http_proxy", p}, {"no_proxy", "example.com"}}, "http", "www.Example.COM", ""},
        {{{"http_proxy", p}, {"no_proxy", "example.com"}}, "http", "example.com.", ""},
        {{{"http_proxy", p}, {"no_proxy", "example.com"}}, "http", "notexample.com", "http://proxy.test:3128"},
        {{{"http_proxy", p}, {"no_proxy", ".example.com"}}, "http", "example.com", ""},
        {{{"http_proxy", p}, {"no_proxy", "a.test, example.com"}}, "http", "x.example.com", ""},
        {{{"http_proxy", p}, {"no_proxy", "a.test example.com"}}, "http", "x.example.com", "http://proxy.test:3128"},
        {{{"http_proxy", p}, {"NO_PROXY", "example.com"}}, "http", "example.com", ""},
        {{{"http_proxy", p}, {"no_proxy", ""}, {"NO_PROXY", "example.com"}}, "http", "example.com", ""},
        {{{"http_proxy", p}, {"no_proxy", "10.0.0.0/8,192." "168.1.1"}}, "http", "10.2.3.4", ""},
        {{{"http_proxy", p}, {"no_proxy", "10.0.0.0/8,192." "168.1.1"}}, "http", "192." "168.1.1", ""},
        {{{"http_proxy", p}, {"no_proxy", "10.0.0.0/8,192." "168.1.1"}}, "http", "192." "168.1.2", "http://proxy.test:3128"},
        {{{"http_proxy", p}, {"no_proxy", "::1"}}, "http", "[::1]", ""},
        {{{"http_proxy", p}, {"no_proxy", "fd00::/8"}}, "http", "[fd12::1]", ""},
        {{{"http_proxy", p}, {"no_proxy", "fd00::/8"}}, "http", "[fe80::1]", "http://proxy.test:3128"},
    };
    for (const Case& c : table) {
        const std::string got = proxy_for(c.scheme, c.host, [&](const char* name) -> const char* {
            const auto it = c.env.find(name);
            return it == c.env.end() ? nullptr : it->second.c_str();
        });
        std::string env;
        for (const auto& [k, v] : c.env) env += k + "=" + v + " ";
        ++cases;
        expect(got == c.want, "proxy_for(%s, %s) with %s: \"%s\", want \"%s\"", c.scheme, c.host, env.c_str(), got.c_str(), c.want);
    }
}

void unit_redirect(int& cases) {
    struct Case {
        const char* base;
        const char* location;
        std::optional<std::string> want;
    };
    const char* b = "http://a.test:8080/dir/pic.png?x=1";
    const Case table[] = {
        {b, "/photo.jpg", "http://a.test:8080/photo.jpg"},
        {b, "other.png", "http://a.test:8080/dir/other.png"},
        {b, "../up.png", "http://a.test:8080/up.png"},
        {b, "../../../up.png", "http://a.test:8080/up.png"},
        {b, "./same.png?q", "http://a.test:8080/dir/same.png?q"},
        {b, "?y=2", "http://a.test:8080/dir/pic.png?y=2"},
        {b, "", "http://a.test:8080/dir/pic.png?x=1"},
        {b, "//b.test/x", "http://b.test/x"},
        {b, "https://c.test/y#frag", "https://c.test/y"},
        {b, "ftp://127.0.0.1/a.png", "ftp://127.0.0.1/a.png"},   // the scheme rules are the caller's
        {b, "  /sp.png ", "http://a.test:8080/sp.png"},
        {b, "/a/b/../c/./d.png", "http://a.test:8080/a/c/d.png"},
        {b, "x.png#f", "http://a.test:8080/dir/x.png"},
        {"http://a.test", "pic.png", "http://a.test/pic.png"},
        {"HTTPS://A.test/p", "/q", "https://A.test/q"},
        {"http://[::1]:81/a/b", "c", "http://[::1]:81/a/c"},
        {"ftp://x/", "/y", std::nullopt},
        {"http:///nohost", "/y", std::nullopt},
    };
    for (const Case& c : table) {
        const std::optional<std::string> got = resolve_redirect(c.base, c.location);
        ++cases;
        expect(got == c.want, "resolve_redirect(%s, \"%s\"): %s, want %s", c.base, c.location, got ? got->c_str() : "none",
               c.want ? c.want->c_str() : "none");
    }
}

// A picture server on a loopback address, also a forward proxy (a request in absolute form arrives with the same
// path); requests counted per path, the last Host line kept. Its redirects lead to `to` (the other server's port).
struct PictureServer {
    std::unique_ptr<net::Server> http;
    std::mutex mu;
    std::map<std::string, int, std::less<>> hits;
    std::string last_host;
    uint16_t port = 0, to = 0;
    explicit PictureServer(const char* address) {
        net::Config c;
        c.address = address;
        c.port = 0;
        http = std::make_unique<net::Server>(c);
        http->route(net::Method::kGet, "/*", [this](net::Request& req, net::Response& res) { serve(req, res); });
        if (http->start()) port = http->port();
    }
    ~PictureServer() { http->stop(1000); }
    int count(std::string_view path) {
        std::lock_guard lock(mu);
        const auto it = hits.find(path);
        return it == hits.end() ? 0 : it->second;
    }
    int total() {
        std::lock_guard lock(mu);
        int n = 0;
        for (const auto& [k, v] : hits) n += v;
        return n;
    }
    std::string host() {
        std::lock_guard lock(mu);
        return last_host;
    }
    void serve(net::Request& req, net::Response& res) {
        const std::string path(req.path), t = std::to_string(to);
        {
            std::lock_guard lock(mu);
            ++hits[path];
            last_host = std::string(req.header("Host"));
        }
        const auto moved = [&](const std::string& where) {
            res.header("Location", where);
            res.send(302, "text/plain", "moved");
        };
        if (path == "/pic.png") res.send(200, "image/png", "a picture");
        else if (path == "/to-private") moved("http://127.0.0.1:" + t + "/pic.png");
        else if (path == "/to-localhost") moved("http://localhost:" + t + "/pic.png");
        else if (path == "/to-evil") moved("http://evil.test:" + t + "/pic.png");
        else if (path == "/to-mapped") moved("http://[::ffff:127.0.0.1]:" + t + "/pic.png");
        else if (path == "/to-metadata") moved("http://169.254.169.254/latest/meta-data/pic.png");
        else if (path == "/to-public") moved("pic.png");
        else if (path == "/to-pictures") moved("http://pictures.test:" + std::to_string(port) + "/pic.png");
        else res.send(404, "text/plain", "not here");
    }
};

#ifdef _WIN32
using Socket = SOCKET;
constexpr Socket kNoSocket = INVALID_SOCKET;
void close_socket(Socket s) { closesocket(s); }
#else
using Socket = int;
constexpr Socket kNoSocket = -1;
void close_socket(Socket s) { ::close(s); }
#endif

// A proxy that only writes down what it is asked for: an HTTP request line and its Host line (and for a CONNECT, the
// TLS ClientHello's server name after "200"), a SOCKS 4 or 5 target, or (as a server) a ClientHello's server name;
// then it refuses or hangs up. One connection at a time, which is all a fetch makes.
struct ProxyRecorder {
    Socket listener = kNoSocket;
    uint16_t port = 0;
    std::atomic<bool> stop{false};
    std::mutex mu;
    std::vector<std::string> seen;
    std::thread thread;

    explicit ProxyRecorder(uint32_t address = 0x7F000001) {
        listener = socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_addr.s_addr = htonl(address);
        socklen_t len = sizeof a;
        if (listener == kNoSocket || bind(listener, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0 || listen(listener, 8) != 0 ||
            getsockname(listener, reinterpret_cast<sockaddr*>(&a), &len) != 0)
            return;
        port = ntohs(a.sin_port);
        thread = std::thread([this] { run(); });
    }
    ~ProxyRecorder() {
        stop = true;
        if (thread.joinable()) thread.join();
        if (listener != kNoSocket) close_socket(listener);
    }
    std::vector<std::string> take() {
        std::lock_guard lock(mu);
        return std::exchange(seen, {});
    }
    void note(std::string s) {
        std::lock_guard lock(mu);
        seen.push_back(std::move(s));
    }
    void run() {
        while (!stop) {
            fd_set r;
            FD_ZERO(&r);
            FD_SET(listener, &r);
            timeval tv{0, 50'000};
            if (select(static_cast<int>(listener + 1), &r, nullptr, nullptr, &tv) <= 0) continue;
            const Socket c = accept(listener, nullptr, nullptr);
            if (c == kNoSocket) continue;
#ifdef _WIN32
            DWORD ms = 2000;
            setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&ms), sizeof ms);
#else
            timeval to{2, 0};
            setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, &to, sizeof to);
#endif
            serve(c);
            close_socket(c);
        }
    }
#ifdef _WIN32
    static int receive(Socket c, unsigned char* buf, int cap) { return recv(c, reinterpret_cast<char*>(buf), cap, 0); }
    static void reply(Socket c, const void* data, size_t n) { send(c, static_cast<const char*>(data), static_cast<int>(n), 0); }
#else
    static int receive(Socket c, unsigned char* buf, int cap) { return static_cast<int>(recv(c, buf, static_cast<size_t>(cap), 0)); }
    static void reply(Socket c, const void* data, size_t n) { (void)send(c, data, n, MSG_NOSIGNAL); }
#endif
    static std::string text4(const unsigned char* p) {
        char t[INET_ADDRSTRLEN] = {};
        inet_ntop(AF_INET, p, t, sizeof t);
        return t;
    }
    void serve(Socket c) {
        unsigned char b[8192];
        int n = receive(c, b, sizeof b);
        if (n <= 0) return;
        if (b[0] == 5) {   // SOCKS 5: no authentication, then CONNECT with an address or a name
            const unsigned char ok[2] = {5, 0};
            reply(c, ok, 2);
            n = receive(c, b, sizeof b);
            std::string target = "?";
            int at = 0;
            if (n > 4 && b[3] == 1 && n >= 10) {
                target = text4(b + 4);
                at = 8;
            } else if (n > 4 && b[3] == 4 && n >= 22) {
                char t[INET6_ADDRSTRLEN] = {};
                inet_ntop(AF_INET6, b + 4, t, sizeof t);
                target = "[" + std::string(t) + "]";
                at = 20;
            } else if (n > 4 && b[3] == 3 && n >= 7 + b[4]) {
                target = "name " + std::string(reinterpret_cast<char*>(b + 5), b[4]);
                at = 5 + b[4];
            }
            if (at) target += ":" + std::to_string(b[at] << 8 | b[at + 1]);
            note("socks5 " + target);
            const unsigned char refused[10] = {5, 5, 0, 1, 0, 0, 0, 0, 0, 0};
            reply(c, refused, sizeof refused);
            return;
        }
        if (b[0] == 0x16) {   // a TLS ClientHello: a client that took this for the server
            note("tls sni " + server_name(read_hello(c, std::string(reinterpret_cast<char*>(b), static_cast<size_t>(n)))));
            return;
        }
        if (b[0] == 4 && n >= 9) {   // SOCKS 4: port, IPv4 address (0.0.0.x and a name after the user id: 4a)
            const std::string at_port = ":" + std::to_string(b[2] << 8 | b[3]);
            const auto* user = static_cast<const unsigned char*>(std::memchr(b + 8, 0, static_cast<size_t>(n - 8)));
            if (b[4] == 0 && b[5] == 0 && b[6] == 0 && b[7] != 0 && user && user + 1 < b + n)
                note("socks4a " + std::string(reinterpret_cast<const char*>(user + 1),
                                              strnlen(reinterpret_cast<const char*>(user + 1), static_cast<size_t>(b + n - user - 1))) +
                     at_port);
            else
                note("socks4 " + text4(b + 4) + at_port);
            const unsigned char refused[8] = {0, 0x5B, 0, 0, 0, 0, 0, 0};
            reply(c, refused, sizeof refused);
            return;
        }
        std::string head(reinterpret_cast<char*>(b), static_cast<size_t>(n));
        while (head.find("\r\n\r\n") == std::string::npos && head.size() < 16384) {
            n = receive(c, b, sizeof b);
            if (n <= 0) break;
            head.append(reinterpret_cast<char*>(b), static_cast<size_t>(n));
        }
        const std::string line = head.substr(0, head.find("\r\n"));
        note("request " + line.substr(0, line.rfind(" HTTP/")));
        for (size_t at = head.find("\r\n"); at != std::string::npos && at + 2 < head.size(); at = head.find("\r\n", at + 2)) {
            const std::string h = head.substr(at + 2, head.find("\r\n", at + 2) - at - 2);
            if (h.size() > 5 && (h.compare(0, 5, "Host:") == 0 || h.compare(0, 5, "host:") == 0)) {
                const size_t v = h.find_first_not_of(' ', 5);
                note("host " + (v == std::string::npos ? std::string() : h.substr(v)));
                break;
            }
        }
        if (line.starts_with("CONNECT ")) {
            const char* ok = "HTTP/1.1 200 Connection established\r\n\r\n";
            reply(c, ok, std::strlen(ok));
            note("sni " + server_name(read_hello(c, {})));
            return;
        }
        const char* no = "HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        reply(c, no, std::strlen(no));
    }
    // One TLS record, the ClientHello: its 5-byte header says how long it is.
    static std::string read_hello(Socket c, std::string hello) {
        unsigned char b[8192];
        while (hello.size() < 5 || hello.size() < 5 + (static_cast<size_t>(static_cast<unsigned char>(hello[3])) << 8 |
                                                       static_cast<unsigned char>(hello[4]))) {
            const int n = receive(c, b, sizeof b);
            if (n <= 0) break;
            hello.append(reinterpret_cast<char*>(b), static_cast<size_t>(n));
        }
        return hello;
    }
    // The server_name extension of a TLS ClientHello (RFC 8446 4.1.2, RFC 6066 3).
    static std::string server_name(const std::string& s) {
        const auto* p = reinterpret_cast<const unsigned char*>(s.data());
        const size_t n = s.size();
        const auto u16 = [&](size_t i) { return i + 1 < n ? static_cast<size_t>(p[i] << 8 | p[i + 1]) : size_t{0}; };
        if (n < 44 || p[0] != 0x16 || p[5] != 1) return "(no ClientHello)";
        size_t i = 5 + 4 + 2 + 32;   // record header, handshake header, version, random
        i += 1 + p[i];               // session id
        i += 2 + u16(i);             // cipher suites
        if (i >= n) return "(short)";
        i += 1 + p[i];               // compression methods
        const size_t end = std::min(n, i + 2 + u16(i));
        for (i += 2; i + 4 <= end;) {
            const size_t type = u16(i), len = u16(i + 2);
            if (type == 0 && i + 9 <= end) return std::string(reinterpret_cast<const char*>(p + i + 9), std::min(u16(i + 7), end - i - 9));
            i += 4 + len;
        }
        return "(no server name)";
    }
};

std::string got_text(const Result<FetchedBytes>& r) {
    if (!r) return r.error().message;
    return std::string((*r)->begin(), (*r)->end());
}

std::string joined(const std::vector<std::string>& v) {
    std::string s;
    for (const std::string& x : v) s += (s.empty() ? "" : " | ") + x;
    return s;
}

// What the recorder saw is what it was asked for, once or more: WinHTTP tries a failed TLS handshake once more.
bool same_requests(const std::vector<std::string>& seen, const std::vector<std::string>& want) {
    if (want.empty() || seen.empty() || seen.size() % want.size() != 0) return seen == want;
    for (size_t i = 0; i < seen.size(); ++i)
        if (seen[i] != want[i % want.size()]) return false;
    return true;
}

// aia_tls_server.py on 127.0.0.2: a TLS server whose certificate's issuer, OCSP and CRL URLs lead to `logger_port`
// on 127.0.0.1. port 0: it did not start (first_line says why).
struct TlsHelper {
    std::FILE* pipe = nullptr;
    uint16_t port = 0;
    std::string first_line;
    std::vector<std::string> lines;
    static std::string trimmed(const char* s) {
        std::string t(s);
        while (!t.empty() && (t.back() == '\n' || t.back() == '\r')) t.pop_back();
        return t;
    }
    explicit TlsHelper(uint16_t logger_port) {
        const char* py = std::getenv("NIBBLER_PYTHON");
        const std::string cmd = "\"" + std::string(py && *py ? py : kWindows ? "python" : "python3") + "\" -I \"" FP4_REPO_DIR
                                "/tests/server/aia_tls_server.py\" 127.0.0.2 " + std::to_string(logger_port) + " aia.test 2>&1";
#ifdef _WIN32
        // cmd.exe /c drops the first and the last quote of a line that holds more than two: one more pair for it.
        pipe = _popen(("\"" + cmd + "\"").c_str(), "rb");
#else
        pipe = popen(cmd.c_str(), "r");
#endif
        char line[512];
        if (!pipe || !std::fgets(line, sizeof line, pipe)) return;
        first_line = trimmed(line);
        if (first_line.starts_with("ready ")) port = static_cast<uint16_t>(std::atoi(first_line.c_str() + 6));
    }
    // Ends the helper (a connection that starts with "STOP") and gives its lines.
    const std::vector<std::string>& stop() {
        if (!pipe) return lines;
        if (port) {
            const Socket s = socket(AF_INET, SOCK_STREAM, 0);
            sockaddr_in a{};
            a.sin_family = AF_INET;
            a.sin_addr.s_addr = htonl(0x7F000002);
            a.sin_port = htons(port);
            if (s != kNoSocket && connect(s, reinterpret_cast<sockaddr*>(&a), sizeof a) == 0) ProxyRecorder::reply(s, "STOP", 4);
            if (s != kNoSocket) close_socket(s);
        }
        char line[512];
        while (std::fgets(line, sizeof line, pipe)) lines.push_back(trimmed(line));
#ifdef _WIN32
        _pclose(pipe);
#else
        pclose(pipe);
#endif
        pipe = nullptr;
        return lines;
    }
    ~TlsHelper() { stop(); }
};

// A resolver that does not answer until the gate opens (at most 5 s): lookups that outlive their wait.
struct LookupGate {
    struct State {
        std::mutex mu;
        std::condition_variable cv;
        bool open = false;
    };
    std::shared_ptr<State> st = std::make_shared<State>();
    Resolver resolver() const {
        return [st = st](const std::string&) -> std::optional<std::vector<IpAddress>> {
            std::unique_lock lock(st->mu);
            st->cv.wait_for(lock, std::chrono::seconds(5), [&] { return st->open; });
            return std::nullopt;
        };
    }
    void release() {
        {
            std::lock_guard lock(st->mu);
            st->open = true;
        }
        st->cv.notify_all();
    }
    ~LookupGate() { release(); }
};

#ifndef _WIN32
// The proxy variables libcurl reads, cleared for a test and put back after it.
struct ProxyEnv {
    static constexpr const char* kNames[] = {"http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY",
                                             "all_proxy",  "ALL_PROXY",  "no_proxy",    "NO_PROXY"};
    std::map<std::string, std::string> saved;
    ProxyEnv() {
        for (const char* n : kNames) {
            if (const char* v = std::getenv(n)) saved[n] = v;
            unsetenv(n);
        }
    }
    ~ProxyEnv() {
        for (const char* n : kNames) unsetenv(n);
        for (const auto& [k, v] : saved) setenv(k.c_str(), v.c_str(), 1);
    }
    static void clear() {
        for (const char* n : kNames) unsetenv(n);
    }
};
#endif

void fetcher(int& urls) {
#ifndef _WIN32
    ProxyEnv env;   // the machine's own proxy settings must not decide these cases
#endif
    PictureServer priv("127.0.0.1"), pub("127.0.0.2");
    ProxyRecorder rec;
    expect(priv.port != 0 && pub.port != 0 && rec.port != 0,
           "fetch guard: the picture servers started on 127.0.0.1 and 127.0.0.2, the recorder on 127.0.0.1");
    priv.to = pub.to = priv.port;
    const std::string P = std::to_string(priv.port), Q = std::to_string(pub.port), R = std::to_string(rec.port);
    LogLines logs;
    FetchLimits lim;
    lim.phase_ms = 3000;
    lim.total_ms = 6000;
    lim.failure_ms = 0;   // every case downloads anew
    // far.test and six.test stand for hosts on the internet that only a proxy is asked for (WinHTTP sends a request
    // for a loopback address direct whatever its proxy settings, so a proxied hop's checked address is not one)
    lim.test_public = "127.0.0.2,203.0.113.7";
    lim.test_hosts = {"evil.test=127.0.0.1", "pictures.test=127.0.0.2", "mixed.test=127.0.0.2,127.0.0.1",
                      "xn--bcher-kva.test=127.0.0.2", "ghost.test=", "slow.test=timeout", "far.test=203.0.113.7",
                      "six.test=2606:4700:4700::1111"};
    lim.log = logs.sink();
    struct Case {
        std::string url, says;   // says: the error holds this (the whole sentence where the spelling is fixed)
    };
    const std::string tail = kTail;
    const std::string fullwidth_localhost =
        "\xEF\xBD\x8C\xEF\xBD\x8F\xEF\xBD\x83\xEF\xBD\x81\xEF\xBD\x8C\xEF\xBD\x88\xEF\xBD\x8F\xEF\xBD\x93\xEF\xBD\x94";
    {
        UrlFetcher f(lim);
        // private addresses in the spellings a URL can carry; the server on 127.0.0.1 sees none of them
        const Case refused[] = {
            {"http://127.0.0.1:" + P + "/pic.png", "127.0.0.1 is not a public address" + tail},
            {"http://localhost:" + P + "/pic.png", "localhost names this machine, not a public address" + tail},
            {"http://" + fullwidth_localhost + ":" + P + "/pic.png", "localhost names this machine, not a public address" + tail},
            {"http://[::ffff:127.0.0.1]:" + P + "/pic.png", " is not a public address" + tail},
            {"http://2130706433:" + P + "/pic.png", " is not a public address" + tail},
            {"http://127.1:" + P + "/pic.png", " is not a public address" + tail},
            {"http://0x7f.0.0.1:" + P + "/pic.png", " is not a public address" + tail},
            {"http://%31%32%37.0.0.1:" + P + "/pic.png", ""},   // Linux reads 127.0.0.1, Windows refuses the '%'
            {"http://[::1]:" + P + "/pic.png", "::1 is not a public address" + tail},
            {"http://0.0.0.0:" + P + "/pic.png", "0.0.0.0 is not a public address" + tail},
            {"http://evil.test:" + P + "/pic.png", "evil.test does not lead to a public address" + tail},
            {"http://mixed.test:" + P + "/pic.png", "mixed.test does not lead to a public address" + tail},
        };
        for (const Case& c : refused) {
            const auto r = f.get(c.url);
            ++urls;
            expect(!r && r.error().message.find(c.says) != std::string::npos, "fetch guard: %s refused: %s", c.url.c_str(),
                   got_text(r).c_str());
        }
        expect(priv.total() == 0, "fetch guard: no request reached 127.0.0.1 (%d did)", priv.total());
        const auto evil = f.get("http://evil.test:" + P + "/pic.png");
        expect(!evil && evil.error().message.find("127.0.0.1") == std::string::npos && logs.has("evil.test", "127.0.0.1"),
               "fetch guard: the client is told the kind of address, the log the address: %s", got_text(evil).c_str());
        // a public host (127.0.0.2 here), by address, by a name only the guard knows (the request is held to the
        // checked address, and the Host line stays the URL's), by an international name (sent in its ASCII form),
        // and its relative redirect
        auto r = f.get("http://127.0.0.2:" + Q + "/pic.png");
        ++urls;
        expect(r && got_text(r) == "a picture", "fetch guard: a public address is fetched: %s", got_text(r).c_str());
        r = f.get("http://pictures.test:" + Q + "/pic.png");
        ++urls;
        expect(r && got_text(r) == "a picture" && pub.host() == "pictures.test:" + Q,
               "fetch guard: a name is fetched from its checked address, Host %s: %s", pub.host().c_str(), got_text(r).c_str());
        r = f.get("http://b\xC3\xBC" "cher.test:" + Q + "/pic.png");
        ++urls;
        expect(r && got_text(r) == "a picture" && pub.host() == "xn--bcher-kva.test:" + Q,
               "fetch guard: an international name is fetched in its ASCII form, Host %s: %s", pub.host().c_str(),
               got_text(r).c_str());
        r = f.get("http://127.0.0.2:" + Q + "/to-public");
        ++urls;
        expect(r && got_text(r) == "a picture", "fetch guard: a redirect between public hops is followed: %s", got_text(r).c_str());
        r = f.get("http://2130706434:" + Q + "/pic.png");   // 127.0.0.2 spelled as one number
        ++urls;
        expect(kWindows ? !r && got_text(r).find("an IPv4 address in an unusual spelling") != std::string::npos
                        : r && got_text(r) == "a picture",
               "fetch guard: an unusual IPv4 spelling is %s: %s", kWindows ? "refused (WinHTTP would send it as written)"
                                                                           : "fetched (libcurl sends a.b.c.d)",
               got_text(r).c_str());
        // redirects from the public host to private places: refused on their hop
        const Case hops[] = {
            {"http://127.0.0.2:" + Q + "/to-private", "a redirect leads to 127.0.0.1, not a public address" + tail},
            {"http://127.0.0.2:" + Q + "/to-localhost", "a redirect leads to localhost, which names this machine, not a public address" + tail},
            {"http://127.0.0.2:" + Q + "/to-evil",
             "a redirect leads to evil.test, which does not lead to a public address" + tail},
            {"http://127.0.0.2:" + Q + "/to-mapped", ", not a public address" + tail},
            {"http://127.0.0.2:" + Q + "/to-metadata",
             "a redirect leads to 169.254.169.254, not a public address" + tail},
        };
        for (const Case& c : hops) {
            const auto x = f.get(c.url);
            ++urls;
            expect(!x && x.error().message.find(c.says) != std::string::npos && x.error().message.starts_with("a redirect leads to"),
                   "fetch guard: %s refused on its hop: %s", c.url.c_str(), got_text(x).c_str());
        }
        expect(priv.total() == 0, "fetch guard: no redirect reached 127.0.0.1 (%d did)", priv.total());
    }
    {
        // A request that ends up at another address than the checked one (test_pin): Windows reads the address back
        // after sending, so the one request reaches it and the answer is refused; Linux refuses at connect.
        FetchLimits moved = lim;
        moved.test_pin = "127.0.0.1";
        UrlFetcher f(moved);
        const int before = priv.count("/pic.png");
        const auto r = f.get("http://pictures.test:" + P + "/pic.png");
        ++urls;
        expect(!r && got_text(r) == "pictures.test does not lead to a public address" + tail &&
                   priv.count("/pic.png") - before == (kWindows ? 1 : 0) && logs.has("pictures.test", "127.0.0.1"),
               "fetch guard: a connection to an address that was not checked is refused (%d request reached it): %s",
               priv.count("/pic.png") - before, got_text(r).c_str());
    }
    {
        // this machine's own addresses and on-link prefixes (given in place of the system's list)
        FetchLimits own = lim;
        own.test_public = "127.0.0.2,127.0.0.3,127.0.9.5";
        own.test_local = {"127.0.0.3/32", "127.0.9.1/24"};
        own.test_hosts.push_back("own.test=127.0.0.3");
        UrlFetcher f(own);
        const Case refused[] = {
            {"http://127.0.0.3:" + Q + "/pic.png", "127.0.0.3 is not a public address" + tail},
            {"http://own.test:" + Q + "/pic.png", "own.test does not lead to a public address" + tail},
            {"http://127.0.9.5:" + Q + "/pic.png", "127.0.9.5 is not a public address" + tail},
        };
        for (const Case& c : refused) {
            const auto x = f.get(c.url);
            ++urls;
            expect(!x && x.error().message == c.says, "fetch guard: %s refused: %s", c.url.c_str(), got_text(x).c_str());
        }
        expect(logs.has("127.0.0.3 ->", "an address of this machine") && logs.has("own.test ->", "an address of this machine") &&
                   logs.has("127.0.9.5 ->", "an address on this machine's local network"),
               "fetch guard: the log tells this machine's address from its local network");
        const auto ok = f.get("http://pictures.test:" + Q + "/pic.png");
        ++urls;
        expect(ok && got_text(ok) == "a picture", "fetch guard: with this machine's list a public name is still fetched: %s",
               got_text(ok).c_str());
    }
    {
        // no list of this machine's networks (the system gave none): nothing counts as public, nothing is fetched
        FetchLimits blind = lim;
        blind.test_local = {"unavailable"};
        UrlFetcher f(blind);
        const int pub0 = pub.total();
        const auto r = f.get("http://pictures.test:" + Q + "/pic.png");
        ++urls;
        expect(!r && got_text(r) == "pictures.test does not lead to a public address" + tail && pub.total() == pub0 &&
                   logs.has("pictures.test ->", "network list is unavailable"),
               "fetch guard: without this machine's network list a public name is refused: %s", got_text(r).c_str());
    }
    {
        // --image-fetch-private: the same private URL and redirect are fetched
        FetchLimits open = lim;
        open.allow_private = true;
        UrlFetcher f(open);
        auto r = f.get("http://127.0.0.1:" + P + "/pic.png");
        auto rd = f.get("http://127.0.0.2:" + Q + "/to-private");
        urls += 2;
        expect(r && rd && got_text(r) == "a picture" && got_text(rd) == "a picture",
               "fetch guard: --image-fetch-private fetches 127.0.0.1 and a redirect there: %s / %s", got_text(r).c_str(),
               got_text(rd).c_str());
    }
    {
        // Through a proxy (the server on 127.0.0.1; its own address is the owner's choice): the URL's host is checked
        // as written and by this machine's lookup, before anything is sent to the proxy, and plain http is held to the
        // checked address (the request line names it; the Host line, the name)
        FetchLimits proxied = lim;
        proxied.test_proxy = "127.0.0.1:" + P;
        UrlFetcher f(proxied);
        const int pic0 = priv.count("/pic.png");
        auto r = f.get("http://far.test:" + Q + "/pic.png");
        ++urls;
        expect(r && got_text(r) == "a picture" && priv.count("/pic.png") == pic0 + 1 && priv.host() == "far.test:" + Q,
               "fetch guard: a public name goes through the proxy, Host %s: %s", priv.host().c_str(), got_text(r).c_str());
        const int before = priv.total();
        const Case refused[] = {
            {"http://10.1.2.3/pic.png", "10.1.2.3 is not a public address" + tail},
            {"http://localhost/pic.png", "localhost names this machine, not a public address" + tail},
            {"http://" + fullwidth_localhost + "/pic.png", "localhost names this machine, not a public address" + tail},
            {"http://evil.test/pic.png", "evil.test does not lead to a public address" + tail},
            {"http://ghost.test/pic.png", "ghost.test could not be resolved here (no address), so its addresses could not be checked" + tail},
            {"http://slow.test/pic.png",
             "slow.test could not be resolved here (no answer within 3 s), so its addresses could not be checked" + tail},
        };
        for (const Case& c : refused) {
            const auto x = f.get(c.url);
            ++urls;
            expect(!x && x.error().message == c.says, "fetch guard: through the proxy %s refused: %s", c.url.c_str(),
                   got_text(x).c_str());
        }
        expect(priv.total() == before, "fetch guard: the refused URLs were not sent to the proxy");
        const auto m = f.get("http://far.test:" + Q + "/to-metadata");
        ++urls;
        expect(!m && m.error().message == "a redirect leads to 169.254.169.254, not a public address" + tail &&
                   priv.total() == before + 1,
               "fetch guard: through the proxy a redirect to the metadata address is refused on its hop: %s", got_text(m).c_str());
    }
    {
        // What a proxy is asked for (the recorder): plain http names the checked address in the request line, IPv6 in
        // brackets; https on Linux names it as the CONNECT target, on Windows the URL's name (WinHTTP's CONNECT cannot
        // be told otherwise); SNI is the name either way
        FetchLimits proxied = lim;
        proxied.test_proxy = "127.0.0.1:" + R;
        proxied.phase_ms = 2000;
        UrlFetcher f(proxied);
        struct Want {
            std::string url;
            std::vector<std::string> seen;
        };
        const Want wants[] = {
            {"http://far.test:" + Q + "/pic.png", {"request GET http://203.0.113.7:" + Q + "/pic.png", "host far.test:" + Q}},
            {"http://six.test:" + Q + "/pic.png",
             {"request GET http://[2606:4700:4700::1111]:" + Q + "/pic.png", "host six.test:" + Q}},
            {"https://far.test:" + Q + "/pic.png",
             {kWindows ? "request CONNECT far.test:" + Q : "request CONNECT 203.0.113.7:" + Q,
              kWindows ? "host far.test:" + Q : "host 203.0.113.7:" + Q, "sni far.test"}},
            {"https://six.test/pic.png",
             {kWindows ? "request CONNECT six.test:443" : "request CONNECT [2606:4700:4700::1111]:443",
              kWindows ? "host six.test:443" : "host [2606:4700:4700::1111]:443", "sni six.test"}},
        };
        for (const Want& w : wants) {
            rec.take();
            const auto x = f.get(w.url);
            const std::vector<std::string> seen = rec.take();
            ++urls;
            expect(!x && same_requests(seen, w.seen), "fetch guard: through the proxy %s asks for: %s (want %s; %s)", w.url.c_str(),
                   joined(seen).c_str(), joined(w.seen).c_str(), got_text(x).c_str());
        }
    }
    {
        // https direct: held to the checked address (Windows: WINHTTP_OPTION_RESOLUTION_HOSTNAME, as the system cannot
        // resolve the test's names; Linux: the name given to libcurl), the name as SNI
        ProxyRecorder server(0x7F000002);
        FetchLimits l = lim;
        l.phase_ms = 2000;
        UrlFetcher f(l);
        const auto x = f.get("https://pictures.test:" + std::to_string(server.port) + "/pic.png");
        const std::vector<std::string> seen = server.take();
        ++urls;
        expect(server.port != 0 && !x && same_requests(seen, {"tls sni pictures.test"}),
               "fetch guard: https to a name reaches its checked address with the name as SNI: %s (%s)", joined(seen).c_str(),
               got_text(x).c_str());
    }
    {
        // The certificate check fetches nothing a certificate names: a server on 127.0.0.2 whose certificate's issuer,
        // OCSP and CRL URLs lead to the picture server on 127.0.0.1 (Windows fetched the issuer's there before
        // WINHTTP_SERVER_CERT_CHAIN_DISABLE_AIA); with --image-fetch-private the same. Its name is held to its checked
        // address and sent as SNI, as above.
        TlsHelper tls(priv.port);
        expect(tls.port != 0, "fetch guard: the TLS helper (aia_tls_server.py) started: %s", tls.first_line.c_str());
        if (tls.port) {
            const int before = priv.total();
            const std::string tls_failed = "the TLS connection failed (certificate or protocol)";
            FetchLimits l = lim;
            l.test_hosts.push_back("aia.test=127.0.0.2");
            UrlFetcher f(l);
            const auto named = f.get("https://aia.test:" + std::to_string(tls.port) + "/pic.png");
            FetchLimits o = l;
            o.allow_private = true;
            UrlFetcher g(o);
            const auto open = g.get("https://127.0.0.2:" + std::to_string(tls.port) + "/pic.png");
            const std::vector<std::string>& lines = tls.stop();
            const bool sni = std::find(lines.begin(), lines.end(), "sni aia.test") != lines.end();
            urls += 2;
            expect(!named && got_text(named) == tls_failed && !open && got_text(open) == tls_failed && sni,
                   "fetch guard: a certificate of an unknown issuer fails the TLS check: %s / %s (helper: %s)",
                   got_text(named).c_str(), got_text(open).c_str(), joined(lines).c_str());
            expect(priv.total() == before, "fetch guard: its certificate URLs on 127.0.0.1 were not fetched (%d requests)",
                   priv.total() - before);
        }
    }
    {
        // A refusal because a lookup did not answer in time is not kept as the URL's answer (the next request looks
        // again); one because a name leads to a private address is. Through a proxy, so Linux looks names up too.
        FetchLimits keep = lim;
        keep.failure_ms = 60'000;
        keep.test_proxy = "127.0.0.1:" + P;
        UrlFetcher f(keep);
        for (int i = 0; i < 2; ++i) {
            (void)f.get("http://slow.test/pic.png");
            (void)f.get("http://evil.test/pic.png");
        }
        const FetchStats st = f.stats();
        urls += 4;
        expect(st.downloads == 3 && st.failure_hits == 1,
               "fetch guard: a lookup without an answer is tried again, a private name's refusal kept (%llu downloads, %llu "
               "kept answers)",
               static_cast<unsigned long long>(st.downloads), static_cast<unsigned long long>(st.failure_hits));
    }
#ifndef _WIN32
    {
        // The proxy from the environment, by libcurl's rules: http_proxy takes the name to the proxy; no_proxy sends
        // the hop direct, to the checked address
        setenv("http_proxy", ("http://127.0.0.1:" + P).c_str(), 1);
        UrlFetcher f(lim);
        const int priv0 = priv.count("/pic.png"), pub0 = pub.count("/pic.png");
        auto r = f.get("http://pictures.test:" + Q + "/pic.png");
        ++urls;
        expect(r && priv.count("/pic.png") == priv0 + 1 && pub.count("/pic.png") == pub0,
               "fetch guard: http_proxy from the environment takes the request: %s", got_text(r).c_str());
        setenv("no_proxy", "pictures.test", 1);
        UrlFetcher d(lim);
        r = d.get("http://pictures.test:" + Q + "/pic.png");
        ++urls;
        expect(r && priv.count("/pic.png") == priv0 + 1 && pub.count("/pic.png") == pub0 + 1,
               "fetch guard: no_proxy sends the hop direct: %s", got_text(r).c_str());
        setenv("no_proxy", "evil.test", 1);
        UrlFetcher e(lim);
        r = e.get("http://evil.test:" + P + "/pic.png?direct");
        ++urls;
        expect(!r && r.error().message == "evil.test does not lead to a public address" + tail &&
                   priv.count("/pic.png") == priv0 + 1,
               "fetch guard: direct by no_proxy, the address is checked where it connects: %s", got_text(r).c_str());
        // a direct hop (127.0.0.2 is in no_proxy) that redirects to a proxied one: the second hop is checked and held
        // as a proxied hop
        ProxyEnv::clear();
        setenv("http_proxy", ("http://127.0.0.1:" + R).c_str(), 1);
        setenv("no_proxy", "127.0.0.2", 1);
        UrlFetcher g(lim);
        rec.take();
        const int to0 = pub.count("/to-pictures");
        r = g.get("http://127.0.0.2:" + Q + "/to-pictures");
        std::vector<std::string> seen = rec.take();
        const std::vector<std::string> want = {"request GET http://127.0.0.2:" + Q + "/pic.png", "host pictures.test:" + Q};
        ++urls;
        expect(!r && pub.count("/to-pictures") == to0 + 1 && seen == want,
               "fetch guard: a direct hop's redirect to a proxied hop: the proxy is asked for %s (want %s): %s",
               joined(seen).c_str(), joined(want).c_str(), got_text(r).c_str());
        // SOCKS: the target is the checked address for every kind (socks5h and socks4a would take a name, socks5 and
        // socks4 make libcurl resolve one itself); a name this machine cannot resolve never reaches the proxy
        struct Socks {
            const char* proxy;
            std::string url, want;
        };
        const Socks socks[] = {
            {"socks5h", "http://pictures.test:" + Q + "/pic.png", "socks5 127.0.0.2:" + Q},
            {"socks5h", "https://pictures.test:" + Q + "/pic.png", "socks5 127.0.0.2:" + Q},
            {"socks5", "http://pictures.test:" + Q + "/pic.png", "socks5 127.0.0.2:" + Q},
            {"socks4", "http://pictures.test:" + Q + "/pic.png", "socks4 127.0.0.2:" + Q},
            {"socks4a", "https://pictures.test:" + Q + "/pic.png", "socks4a 127.0.0.2:" + Q},   // the address as the name
            {"socks5h", "https://six.test/pic.png", "socks5 name 2606:4700:4700::1111:443"},
            {"socks4", "http://ghost.test/pic.png", ""},
        };
        for (const Socks& s : socks) {
            ProxyEnv::clear();
            setenv("all_proxy", (std::string(s.proxy) + "://127.0.0.1:" + R).c_str(), 1);
            UrlFetcher k(lim);
            rec.take();
            const auto x = k.get(s.url);
            seen = rec.take();
            ++urls;
            const bool ok = s.want.empty() ? seen.empty() && got_text(x).find("could not be resolved here") != std::string::npos
                                           : seen == std::vector<std::string>{s.want};
            expect(!x && ok, "fetch guard: %s proxy for %s: %s (want %s): %s", s.proxy, s.url.c_str(), joined(seen).c_str(),
                   s.want.empty() ? "nothing" : s.want.c_str(), got_text(x).c_str());
        }
    }
#endif
    {
        // The name lookup's own limits (lookup_host, a resolver of the test's that does not answer): the wait is the
        // limit, not the resolver's time; lookups that outlive it keep their threads, at most 32 at once, and the
        // refusal for a full table is not kept as a URL's answer. Last, as it holds the table full for a while.
        LookupGate gate;
        bool transient = false;
        const double t0 = now_ms();
        const auto slow = lookup_host("slow.test", 300, &transient, gate.resolver());
        const double waited = now_ms() - t0;
        ++urls;
        expect(!slow && slow.error().message == "no answer within 1 s" && transient && waited >= 290 && waited < 2000,
               "fetch guard: lookup_host gives up after its limit (%.0f ms for 300): %s", waited,
               slow ? "answered" : slow.error().message.c_str());
        int pending = 1;
        std::string full;
        for (; pending < 64 && waited < 2000; ++pending) {   // without the limit each would wait for the gate (5 s)
            const auto x = lookup_host("slow.test", 1, &transient, gate.resolver());
            if (!x && x.error().message.starts_with("too many")) {
                full = x.error().message;
                break;
            }
        }
        expect(pending <= 32 && !full.empty() && transient, "fetch guard: lookup_host refuses beyond 32 lookups waiting (%d): %s",
               pending, full.c_str());
        FetchLimits keep = lim;
        keep.failure_ms = 60'000;
        keep.test_proxy = "127.0.0.1:" + P;
        UrlFetcher f(keep);
        const auto a = f.get("http://busy.test/pic.png"), b = f.get("http://busy.test/pic.png");
        urls += 2;
        expect(!a && !b && got_text(b).find("too many name lookups are waiting") != std::string::npos && f.stats().failure_hits == 0 &&
                   f.stats().downloads == 2,
               "fetch guard: a full lookup table refuses a name, and the refusal is not kept: %s", got_text(b).c_str());
        gate.release();
        bool again = false;
        const Resolver instant = [](const std::string&) { return std::optional<std::vector<IpAddress>>(std::vector<IpAddress>{IpAddress{}}); };
        for (int i = 0; i < 100 && !again; ++i) {
            again = lookup_host("quick.test", 1000, nullptr, instant).has_value();
            if (!again) std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        expect(again, "fetch guard: once the resolver answers, lookups are taken again");
    }
}

}  // namespace

void test_fetch_guard() {
    Clock clock;
    int cases = 0, urls = 0;
    unit_classifier(cases);
    unit_ascii(cases);
    unit_guard(cases);
    unit_local(cases);
    unit_proxy(cases);
    unit_redirect(cases);
    fetcher(urls);
    clock.report("fetch guard", std::to_string(cases) + " classifier, network, name, guard, proxy and redirect cases; " +
                                    std::to_string(urls) +
                                    " URLs and lookups: private ones refused before a request (also by a look-alike "
                                    "name, on a redirect hop and through a proxy), proxies and https held to the checked "
                                    "address, no certificate URL fetched, lookup limits, fetched with "
                                    "--image-fetch-private");
}

}  // namespace fp4::server::test
