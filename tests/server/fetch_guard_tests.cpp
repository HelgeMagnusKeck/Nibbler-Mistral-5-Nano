// fetch_guard_tests.cpp - the addresses picture URLs may lead to (src/server/fetch_guard.h): the classifier on IPv4
// and IPv6 in their written forms, localhost names, libcurl's proxy choice from the environment; then, on Linux,
// through the server with the CPU fake encoder and a picture server of our own on 127.0.0.1: a URL to it (as an
// address, as "localhost", as an IPv4-mapped IPv6 address, as one decimal number) is refused by default without a
// connection, and fetched with --image-fetch-private; behind a proxy (the picture server again, as a forward proxy)
// a name goes through, a private address or localhost in the URL is refused before the request, and a redirect to
// the metadata address is refused on its hop. Nothing reaches the internet.
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <optional>

#include "src/net/http.h"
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

const char* kind_text(std::optional<AddressKind> k) { return k ? address_kind_name(*k) : "not an address"; }

void unit_classifier(int& cases) {
    struct Case {
        const char* host;
        std::optional<AddressKind> want;
    };
    using K = AddressKind;
    const Case table[] = {
        // IPv4, the ranges
        {"127.0.0.1", K::kLoopback}, {"127.255.255.254", K::kLoopback}, {"0.0.0.0", K::kUnspecified},
        {"0.1.2.3", K::kUnspecified}, {"10.0.0.1", K::kPrivate}, {"10.255.255.255", K::kPrivate},
        {"172.16.0.1", K::kPrivate}, {"172.31.255.255", K::kPrivate}, {"172.15.255.255", K::kPublic},
        {"172.32.0.1", K::kPublic}, {"192.168.0.1", K::kPrivate}, {"192.169.0.1", K::kPublic},
        {"100.64.0.1", K::kShared}, {"100.127.255.255", K::kShared}, {"100.63.255.255", K::kPublic},
        {"100.128.0.1", K::kPublic}, {"169.254.169.254", K::kLinkLocal}, {"169.254.0.1", K::kLinkLocal},
        {"224.0.0.1", K::kMulticast}, {"239.255.255.250", K::kMulticast}, {"240.0.0.1", K::kReserved},
        {"255.255.255.255", K::kReserved}, {"192.0.0.8", K::kReserved}, {"192.0.2.1", K::kReserved},
        {"198.18.0.1", K::kReserved}, {"198.19.255.255", K::kReserved}, {"198.20.0.1", K::kPublic},
        {"198.51.100.7", K::kReserved}, {"203.0.113.9", K::kReserved}, {"8.8.8.8", K::kPublic},
        {"1.1.1.1", K::kPublic}, {"93.184.216.34", K::kPublic},
        // IPv4 in the other forms a name lookup accepts
        {"127.1", K::kLoopback}, {"2130706433", K::kLoopback}, {"0x7f.0.0.1", K::kLoopback},
        {"0177.0.0.1", K::kLoopback}, {"0x7F000001", K::kLoopback}, {"10.1", K::kPrivate},
        {"192.168.257", K::kPrivate}, {"127.0.0.1.", K::kLoopback}, {"3232235777", K::kPrivate},
        {"134744072", K::kPublic},
        // IPv6
        {"::1", K::kLoopback}, {"[::1]", K::kLoopback}, {"0:0:0:0:0:0:0:1", K::kLoopback}, {"::", K::kUnspecified},
        {"[::]", K::kUnspecified}, {"::ffff:127.0.0.1", K::kLoopback}, {"[::ffff:127.0.0.1]", K::kLoopback},
        {"::ffff:7f00:1", K::kLoopback}, {"::FFFF:A9FE:A9FE", K::kLinkLocal}, {"[::ffff:169.254.169.254]", K::kLinkLocal},
        {"::ffff:10.0.0.1", K::kPrivate}, {"::ffff:8.8.8.8", K::kPublic}, {"::ffff:0:7f00:1", K::kLoopback},
        {"::127.0.0.1", K::kLoopback}, {"::8.8.8.8", K::kPublic}, {"64:ff9b::a00:1", K::kPrivate},
        {"64:ff9b::808:808", K::kPublic}, {"64:ff9b:1::1", K::kPrivate}, {"2002:7f00:1::", K::kLoopback},
        {"2002:a9fe:a9fe::1", K::kLinkLocal}, {"2002:808:808::1", K::kPublic}, {"fc00::1", K::kPrivate},
        {"fd12:3456:789a::1", K::kPrivate}, {"fe80::1", K::kLinkLocal}, {"fe80::1%eth0", K::kLinkLocal},
        {"[fe80::1%25eth0]", K::kLinkLocal}, {"febf::1", K::kLinkLocal}, {"fec0::1", K::kPrivate},
        {"ff02::1", K::kMulticast}, {"ff0e::1", K::kMulticast}, {"2001:db8::1", K::kReserved},
        {"2001::1", K::kReserved}, {"2001:2::1", K::kReserved}, {"3fff::1", K::kReserved}, {"100::1", K::kReserved},
        {"4000::1", K::kReserved}, {"1::", K::kReserved}, {"2606:4700:4700::1111", K::kPublic},
        {"2a00:1450:4001:80e::200e", K::kPublic}, {"2001:4860:4860::8888", K::kPublic},
        // names and broken addresses
        {"example.com", std::nullopt}, {"localhost", std::nullopt}, {"0x7f.example", std::nullopt},
        {"cafe.bad", std::nullopt}, {"1.2.3.4.5", std::nullopt}, {"256.1.1.1", std::nullopt},
        {"1.2.3.256", std::nullopt}, {"4294967296", std::nullopt}, {"08.0.0.1", std::nullopt}, {"", std::nullopt},
        {"::1::2", std::nullopt}, {"1:2:3:4:5:6:7:8:9", std::nullopt}, {"1:2:3:4:5:6:7", std::nullopt},
        {"12345::1", std::nullopt}, {"::ffff:127.0.0", std::nullopt}, {"[::1", std::nullopt}, {"1:", std::nullopt},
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
        {{{"http_proxy", p}, {"no_proxy", "10.0.0.0/8,192.168.1.1"}}, "http", "10.2.3.4", ""},
        {{{"http_proxy", p}, {"no_proxy", "10.0.0.0/8,192.168.1.1"}}, "http", "192.168.1.1", ""},
        {{{"http_proxy", p}, {"no_proxy", "10.0.0.0/8,192.168.1.1"}}, "http", "192.168.1.2", "http://proxy.test:3128"},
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

#ifndef _WIN32
// A 24-bit BMP of n x n grey pixels.
std::string bmp(int n) {
    const int stride = (n * 3 + 3) & ~3;
    const auto data = static_cast<uint32_t>(stride * n), size = 54 + data;
    std::string b(size, '\x80');
    auto put32 = [&](size_t at, uint32_t v) { std::memcpy(&b[at], &v, 4); };
    auto put16 = [&](size_t at, uint16_t v) { std::memcpy(&b[at], &v, 2); };
    std::memset(b.data(), 0, 54);
    b[0] = 'B';
    b[1] = 'M';
    put32(2, size);
    put32(10, 54);
    put32(14, 40);
    put32(18, static_cast<uint32_t>(n));
    put32(22, static_cast<uint32_t>(n));
    put16(26, 1);
    put16(28, 24);
    put32(34, data);
    return b;
}

std::string jstr(std::string_view s) {
    std::string q;
    json::dump(json::Value::string(s), q);
    return q;
}

std::string error_message(const std::string& body) {
    J b(body);
    const json::Value& e = b["error"];
    return std::string(e.is_object() ? e["message"].as_string() : e.as_string());
}

std::string chat_image(std::string_view url) {
    return R"({"max_tokens": 8, "reasoning_effort": "low", "messages": [{"role": "user", "content": [{"type": "text", "text": "What is this?"}, {"type": "image_url", "image_url": {"url": )" +
           jstr(url) + "}}]}]}";
}

// The picture on a free loopback port; also a forward proxy (a request in absolute form arrives with the same
// path). Requests counted per path.
struct PictureServer {
    std::unique_ptr<net::Server> http;
    std::mutex mu;
    std::map<std::string, int, std::less<>> hits;
    std::string picture = bmp(64);
    uint16_t port = 0;
    PictureServer() {
        net::Config c;
        c.address = "127.0.0.1";
        c.port = 0;
        http = std::make_unique<net::Server>(c);
        http->route(net::Method::kGet, "/*", [this](net::Request& req, net::Response& res) {
            const std::string path(req.path);
            {
                std::lock_guard lock(mu);
                ++hits[path];
            }
            if (path == "/pic.bmp") {
                res.send(200, "image/bmp", picture);
            } else if (path == "/to-metadata") {
                res.header("Location", "http://169.254.169.254/latest/meta-data/pic.bmp");
                res.send(302, "text/plain", "moved");
            } else if (path == "/to-public-name") {
                res.header("Location", "http://other.example/pic.bmp");
                res.send(302, "text/plain", "moved");
            } else {
                res.send(404, "text/plain", "not here");
            }
        });
        if (http->start()) port = http->port();
    }
    ~PictureServer() { http->stop(1000); }
    int total() {
        std::lock_guard lock(mu);
        int n = 0;
        for (const auto& [k, v] : hits) n += v;
        return n;
    }
    std::string base() const { return "http://127.0.0.1:" + std::to_string(port); }
};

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
};

void through_server(const text::Tokenizer& tok, int& requests) {
    ProxyEnv env;
    PictureServer pics;
    expect(pics.port != 0, "fetch guard: the picture server started");
    FakeOptions fo;
    fo.decode_tok_s = 20000;
    fo.prompt_tok_s = 1e7;
    ServerConfig cfg;
    cfg.vision.image_fetch = true;
    cfg.vision.fetch.phase_ms = 3000;
    cfg.vision.fetch.total_ms = 6000;
    const std::string chat = "/v1/chat/completions";
    const std::string port = std::to_string(pics.port);
    {
        Rig rig(tok, fo, cfg, true);
        struct Case {
            const char* what;
            std::string url, says;
        };
        const Case refused[] = {
            {"loopback address", pics.base() + "/pic.bmp", "127.0.0.1, a loopback address"},
            {"localhost (a name the lookup turns into 127.0.0.1)", "http://localhost:" + port + "/pic.bmp", "loopback address"},
            {"IPv4-mapped IPv6", "http://[::ffff:127.0.0.1]:" + port + "/pic.bmp", "loopback address"},
            {"one decimal number", "http://2130706433:" + port + "/pic.bmp", "127.0.0.1, a loopback address"},
            {"127.1", "http://127.1:" + port + "/pic.bmp", "127.0.0.1, a loopback address"},
        };
        const uint64_t sub0 = rig.engine->counters().submitted;
        for (const Case& c : refused) {
            const HttpResult x = rig.post(chat, chat_image(c.url));
            const std::string msg = error_message(x.body);
            ++requests;
            expect(x.status == 400 && msg.find(c.says) != std::string::npos && msg.find("--image-fetch-private") != std::string::npos,
                   "fetch guard: %s refused by default: HTTP %d %s", c.what, x.status, x.body.substr(0, 300).c_str());
        }
        expect(pics.total() == 0, "fetch guard: no request reached the picture server (%d did)", pics.total());
        expect(rig.engine->counters().submitted == sub0, "fetch guard: no refused picture reached the engine");
    }
    {
        ServerConfig open = cfg;
        open.vision.fetch.private_addresses = true;
        Rig rig(tok, fo, open, true);
        const HttpResult x = rig.post(chat, chat_image(pics.base() + "/pic.bmp"));
        const auto seen = rig.engine->seen();
        ++requests;
        expect(x.status == 200 && !seen.empty() && seen.back().media.size() == 1 && pics.hits["/pic.bmp"] == 1,
               "fetch guard: --image-fetch-private fetches from 127.0.0.1: HTTP %d %s", x.status, x.body.substr(0, 300).c_str());
    }
    {
        // The picture server as the proxy: its own address (loopback) is the machine owner's choice and allowed;
        // the URL's host is what is checked.
        setenv("http_proxy", pics.base().c_str(), 1);
        Rig rig(tok, fo, cfg, true);
        const int pic0 = pics.hits["/pic.bmp"];
        HttpResult x = rig.post(chat, chat_image("http://pictures.example/pic.bmp"));
        ++requests;
        expect(x.status == 200 && pics.hits["/pic.bmp"] == pic0 + 1, "fetch guard: a name through the proxy: HTTP %d %s",
               x.status, x.body.substr(0, 300).c_str());
        const int before = pics.total();
        x = rig.post(chat, chat_image("http://10.1.2.3/pic.bmp"));
        ++requests;
        expect(x.status == 400 && error_message(x.body).find("10.1.2.3, a private network address") != std::string::npos,
               "fetch guard: a private address through the proxy: HTTP %d %s", x.status, x.body.substr(0, 300).c_str());
        x = rig.post(chat, chat_image("http://localhost/pic.bmp"));
        ++requests;
        expect(x.status == 400 && error_message(x.body).find("localhost, this machine") != std::string::npos,
               "fetch guard: localhost through the proxy: HTTP %d %s", x.status, x.body.substr(0, 300).c_str());
        expect(pics.total() == before, "fetch guard: the refused hosts were not sent to the proxy");
        x = rig.post(chat, chat_image("http://pictures.example/to-metadata"));
        ++requests;
        expect(x.status == 400 && error_message(x.body).find("169.254.169.254, a link-local address") != std::string::npos &&
                   pics.total() == before + 1,
               "fetch guard: a redirect to the metadata address refused on its hop: HTTP %d %s", x.status,
               x.body.substr(0, 300).c_str());
        x = rig.post(chat, chat_image("http://pictures.example/to-public-name"));
        ++requests;
        expect(x.status == 200 && pics.hits["/pic.bmp"] == pic0 + 2, "fetch guard: a redirect to a name, through the proxy: HTTP %d %s",
               x.status, x.body.substr(0, 300).c_str());
        // no_proxy: the fetch goes direct, and the address is checked where it connects
        setenv("no_proxy", "127.0.0.1", 1);
        x = rig.post(chat, chat_image(pics.base() + "/pic.bmp?direct"));
        ++requests;
        expect(x.status == 400 && error_message(x.body).find("127.0.0.1, a loopback address") != std::string::npos,
               "fetch guard: no_proxy: direct and refused: HTTP %d %s", x.status, x.body.substr(0, 300).c_str());
    }
}
#endif

}  // namespace

void test_fetch_guard(const text::Tokenizer& tok) {
    Clock clock;
    int cases = 0, requests = 0;
    unit_classifier(cases);
    unit_proxy(cases);
#ifndef _WIN32
    through_server(tok, requests);
    clock.report("fetch guard", std::to_string(cases) + " classifier and proxy cases; " + std::to_string(requests) +
                                    " picture URLs through the server: loopback refused in five forms, allowed with "
                                    "--image-fetch-private; through a proxy: names pass, addresses, localhost and a "
                                    "redirect to 169.254.169.254 refused");
#else
    (void)tok;
    (void)requests;
    clock.report("fetch guard", std::to_string(cases) + " classifier and proxy cases (Windows: the server does not "
                                                        "apply them, fetch.cpp)");
#endif
}

}  // namespace fp4::server::test
