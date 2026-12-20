// fetch_tests.cpp - pictures by http(s) URL (fetch.h) and pictures a client's fetch tool read as text
// (tool_images.h), with a picture server of our own on a free loopback port (fp4_net) and a listening socket that
// never answers: the tool-result rewrite on Cline's exact shapes (unit), the fetcher and its cache (downloads counted
// on the picture server), the limits (size, 404, scheme, time); through the server (text only for Mistral 5 Nano) an
// http image_url is refused and a tool result with a picture goes as sent, nothing downloaded. Nothing reaches the
// internet.
#ifdef _WIN32
#include <winsock2.h>
#include <windows.h>
#else
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include "src/sys/linux.h"
#endif

#include <atomic>
#include <cstdlib>
#include <map>
#include <mutex>
#include <thread>

#include "src/net/http.h"
#include "src/server/fetch.h"
#include "src/server/tool_images.h"
#include "src/server/vision.h"
#include "src/text/utf8.h"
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

std::string jstr(std::string_view s) {
    std::string q;
    json::dump(json::Value::string(s), q, {.ensure_ascii = false});
    return q;
}

// The text Cline's fetch_web_content makes of a download: the header lines, then the body decoded as UTF-8 (U+FFFD
// for each bad sequence), cut at 50,000 characters.
std::string cline_result(std::string_view url, std::string_view type, std::string_view body) {
    std::string decoded;
    text::utf8_sanitize(body, decoded);
    size_t chars = 0, cut = 0;
    for (; cut < decoded.size(); ++cut) {
        if ((static_cast<unsigned char>(decoded[cut]) & 0xC0) == 0x80) continue;
        if (chars++ == 50000) break;
    }
    decoded.resize(cut);
    return "URL: " + std::string(url) + "\nContent-Type: " + std::string(type) + "\nSize: " + std::to_string(body.size()) +
           " bytes\n\n--- Content ---\n" + decoded;
}

// The tool message content as the AI SDK's openai-compatible provider sends it: JSON.stringify of
// [{"query": url, "result": text}, ...] (no blanks between the tokens).
std::string sdk_json(const std::vector<std::pair<std::string, std::string>>& results) {
    std::string s = "[";
    for (size_t i = 0; i < results.size(); ++i)
        s += (i ? ",{\"query\":" : "{\"query\":") + jstr(results[i].first) + ",\"result\":" + jstr(results[i].second) + "}";
    return s + "]";
}

std::string head_of(std::string_view url, std::string_view type, size_t size) {
    return "URL: " + std::string(url) + "\nContent-Type: " + std::string(type) + "\nSize: " + std::to_string(size) +
           " bytes\n\n--- Content ---\n";
}

std::string note_ok(std::string_view type, int n) {
    return "[" + std::string(type) + " picture, not text: the server fetched it from the URL above and shows it after "
           "this tool result as image " + std::to_string(n) + "]";
}

// A picture server on a free loopback port: fixed bodies by path, downloads counted per path.
struct PictureServer {
    std::unique_ptr<net::Server> http;
    std::mutex mu;
    std::map<std::string, int, std::less<>> hits;
    std::map<std::string, std::pair<std::string, std::string>, std::less<>> files;   // path -> type, body
    std::string big = std::string(size_t{21} << 20, 'x');
    uint16_t port = 0;

    PictureServer() {
        net::Config c;
        c.address = "127.0.0.1";
        c.port = 0;
        http = std::make_unique<net::Server>(c);
        http->route(net::Method::kGet, "/*", [this](net::Request& req, net::Response& res) { serve(req, res); });
    }
    bool start() {
        if (!http->start()) return false;
        port = http->port();
        return true;
    }
    ~PictureServer() { http->stop(1000); }
    void add(std::string path, std::string type, std::string body) { files[std::move(path)] = {std::move(type), std::move(body)}; }
    std::string url(std::string_view path) const { return "http://127.0.0.1:" + std::to_string(port) + std::string(path); }
    int count(std::string_view path) {
        std::lock_guard lock(mu);
        const auto it = hits.find(path);
        return it == hits.end() ? 0 : it->second;
    }

    void serve(net::Request& req, net::Response& res) {
        const std::string path(req.path);
        {
            std::lock_guard lock(mu);
            ++hits[path];
        }
        if (path == "/redirect") {
            res.header("Location", "/photo.jpg");
            res.send(302, "text/plain", "moved");
        } else if (path.starts_with("/hop/")) {   // /hop/N: N more redirects after this one, then the photo
            const int n = std::atoi(path.c_str() + 5);
            res.header("Location", n > 0 ? "/hop/" + std::to_string(n - 1) : std::string("/photo.jpg"));
            static constexpr int kStatus[] = {301, 302, 303, 307, 308};   // each kind of redirect once in five hops
            res.send(kStatus[n % 5], "text/plain", "moved");
        } else if (path == "/moved-nowhere") {   // a redirect that names no place
            res.send(302, "text/plain", "moved");
        } else if (path == "/moved-to-ftp") {
            res.header("Location", "ftp://127.0.0.1/a.png");
            res.send(302, "text/plain", "moved");
        } else if (path == "/gzip") {   // "hello, gzip: " and 40 times "abc", compressed
            static constexpr char kGz[] = "\x1f\x8b\x08\x00\x00\x00\x00\x00\x02\xff\xcb\x48\xcd\xc9\xc9\xd7\x51\x48\xaf\xca\x2c\xb0\x52\x48\x4c\x4a\x1e\x10\x04\x00\x3b\x32\x88\x54\x85\x00\x00\x00";
            res.header("Content-Encoding", "gzip");
            res.send(200, "image/png", std::string_view(kGz, sizeof kGz - 1));
        } else if (path == "/big") {   // 21 MiB with a Content-Length
            res.send(200, "image/png", big);
        } else if (path == "/big-chunked") {   // 21 MiB in chunks, no length known before
            if (!res.begin(200, "image/png")) return;
            for (size_t at = 0; at < big.size(); at += size_t{1} << 20)
                if (!res.write(std::string_view(big).substr(at, size_t{1} << 20))) return;
        } else if (path == "/drip") {   // a byte every 300 ms for 15 s
            if (!res.begin(200, "image/png")) return;
            for (int i = 0; i < 50; ++i) {
                if (!res.write("x")) return;
#ifdef _WIN32
                Sleep(300);
#else
                sys::sleep_ms(300);
#endif
            }
        } else if (const auto it = files.find(path); it != files.end()) {
            res.send(200, it->second.first, it->second.second);
        } else {
            res.send(404, "text/plain", "not here");
        }
    }
};

// A server that takes every connection and the request on it, and never answers: the time limit's test.
#ifdef _WIN32
struct SilentPort {
    SOCKET s = INVALID_SOCKET;
    uint16_t port = 0;
    std::mutex mu;
    std::vector<SOCKET> held;
    std::atomic<int> accepted{0};
    std::thread taker;
    SilentPort() {
        s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        int len = sizeof a;
        if (bind(s, reinterpret_cast<sockaddr*>(&a), sizeof a) == 0 && listen(s, 8) == 0 &&
            getsockname(s, reinterpret_cast<sockaddr*>(&a), &len) == 0)
            port = ntohs(a.sin_port);
        taker = std::thread([this] {
            for (;;) {
                const SOCKET c = accept(s, nullptr, nullptr);
                if (c == INVALID_SOCKET) return;   // the listening socket was closed
                ++accepted;
                std::lock_guard lock(mu);
                held.push_back(c);
            }
        });
    }
    ~SilentPort() {
        closesocket(s);
        taker.join();
        for (SOCKET c : held) closesocket(c);
    }
};
#else
struct SilentPort {
    int s = -1;
    uint16_t port = 0;
    std::mutex mu;
    std::vector<int> held;
    std::atomic<int> accepted{0};
    std::thread taker;
    SilentPort() {
        s = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, IPPROTO_TCP);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        socklen_t len = sizeof a;
        if (bind(s, reinterpret_cast<sockaddr*>(&a), sizeof a) == 0 && listen(s, 8) == 0 &&
            getsockname(s, reinterpret_cast<sockaddr*>(&a), &len) == 0)
            port = ntohs(a.sin_port);
        taker = std::thread([this] {
            for (;;) {
                const int c = accept4(s, nullptr, nullptr, SOCK_CLOEXEC);
                if (c < 0) return;   // the listening socket was shut down
                ++accepted;
                std::lock_guard lock(mu);
                held.push_back(c);
            }
        });
    }
    ~SilentPort() {
        // close() alone leaves a thread asleep in accept() on Linux; shutdown() ends its wait with an error
        shutdown(s, SHUT_RDWR);
        taker.join();
        close(s);
        for (int c : held) close(c);
    }
};
#endif

std::string error_message(const std::string& body) {
    J b(body);
    const json::Value& e = b["error"];
    return std::string(e.is_object() ? e["message"].as_string() : e.as_string());
}

std::string chat_image(std::string_view image_url) {
    return R"({"max_tokens": 8, "messages": [{"role": "user", "content": [{"type": "text", "text": "What is this?"}, {"type": "image_url", "image_url": {"url": )" +
           jstr(image_url) + "}}]}]}";
}

// A Cline turn: the user's link, the model's fetch_web_content call and the tool's answer (`content`: a JSON text).
std::string chat_tool(std::string_view url, std::string_view content, std::string_view extra = "\"max_tokens\": 8") {
    const std::string args = R"({"requests":[{"url":")" + std::string(url) + R"(","prompt":"Describe the picture"}]})";
    return R"({)" + std::string(extra) + R"(, "tools": [{"type": "function", "function": {"name": "fetch_web_content", "parameters": {"type": "object", "properties": {"requests": {"type": "array"}}}}}], "messages": [{"role": "user", "content": "What is on )" +
           std::string(url) + R"(?"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "fetch_web_content", "arguments": )" +
           jstr(args) + R"(}}]}, {"role": "tool", "tool_call_id": "call_1", "content": )" + std::string(content) + "}]}";
}

const json::Value& vstats(J& m) { return m["engine"]["vision"]; }

// ---------------------------------------------------------------------------------------------------- unit

void unit_rewrite() {
    const std::string jpeg_bytes = std::string("\xFF\xD8\xFF\xE0\x00\x10JFIF\x00\x01\x01\x00\x00\x01", 18) + "\x80\x81 abc \xC3\x28 end";
    const PictureCheck check = [](std::string_view url) -> std::string {
        if (url.find("ok") != std::string_view::npos) return {};
        return "the server answered HTTP 404";
    };
    // 1. The AI SDK's JSON form: [{"query","result"}] with \n, \u0000 and raw U+FFFD inside the result's string.
    {
        const std::string url = "https://example.test/ok.jpg";
        const std::string result = cline_result(url, "image/jpeg", jpeg_bytes);
        const std::string content = sdk_json({{url, result}});
        expect(content.find("\\u0000") != std::string::npos && content.find("\\n") != std::string::npos &&
                   content.find("\xEF\xBF\xBD") != std::string::npos,
               "unit: the Cline content has \\n, \\u0000 and U+FFFD");
        std::string out;
        std::vector<std::string> urls;
        ToolImageCount n;
        const bool ok = rewrite_tool_text(content, check, 1, out, urls, n);
        J parsed(out);
        const std::string want = head_of(url, "image/jpeg", jpeg_bytes.size()) + note_ok("image/jpeg", 1);
        expect(ok && parsed.ok && parsed.root().is_array() && parsed.root()[0]["result"].as_string() == want &&
                   parsed.root()[0]["query"].as_string() == url,
               "unit JSON form: the result's body is the note, its head lines kept: %s", out.substr(0, 300).c_str());
        const std::string prefix = "[{\"query\":" + jstr(url) + ",\"result\":\"";
        expect(out.starts_with(prefix) && out.ends_with("\"}]") && content.starts_with(prefix),
               "unit JSON form: the bytes around the result are as sent");
        expect(urls.size() == 1 && urls[0] == url && n.attached == 1 && n.failed == 0, "unit JSON form: one picture, its URL");
        std::string again;
        std::vector<std::string> u2;
        ToolImageCount n2;
        expect(rewrite_tool_text(content, check, 1, again, u2, n2) && again == out, "unit JSON form: the same bytes twice");
    }
    // 2. The plain form (the result text itself).
    {
        const std::string url = "http://example.test/ok.png";
        std::string out;
        std::vector<std::string> urls;
        ToolImageCount n;
        const bool ok = rewrite_tool_text(cline_result(url, "image/png", jpeg_bytes), check, 1, out, urls, n);
        expect(ok && out == head_of(url, "image/png", jpeg_bytes.size()) + note_ok("image/png", 1) && urls.size() == 1,
               "unit plain form: %s", out.c_str());
    }
    // 3. Two results in one message, a picture and an HTML page: the page byte for byte, the picture a note.
    {
        const std::string pic = "https://example.test/ok.png", page = "https://example.test/index.html";
        const std::string html = cline_result(page, "text/html; charset=utf-8", "<html><body>Hello</body></html>");
        const std::string content = sdk_json({{pic, cline_result(pic, "image/png", jpeg_bytes)}, {page, html}});
        std::string out;
        std::vector<std::string> urls;
        ToolImageCount n;
        const bool ok = rewrite_tool_text(content, check, 1, out, urls, n);
        J parsed(out);
        expect(ok && parsed.ok && parsed.root()[1]["result"].as_string() == html &&
                   parsed.root()[0]["result"].as_string() == head_of(pic, "image/png", jpeg_bytes.size()) + note_ok("image/png", 1) &&
                   out.ends_with("," + std::string("{\"query\":") + jstr(page) + ",\"result\":" + jstr(html) + "}]") &&
                   urls.size() == 1,
               "unit two results: the HTML page as sent, the picture a note: %s", out.substr(0, 400).c_str());
        // the same two as plain text, one after the other: the picture's body ends where the page's head begins
        const std::string plain = cline_result(pic, "image/png", jpeg_bytes) + "\n\n" + html;
        std::string out2;
        std::vector<std::string> u2;
        ToolImageCount n2;
        expect(rewrite_tool_text(plain, check, 1, out2, u2, n2) &&
                   out2 == head_of(pic, "image/png", jpeg_bytes.size()) + note_ok("image/png", 1) + "\n\n" + html,
               "unit two results as plain text: %s", out2.substr(0, 400).c_str());
    }
    // 4. Left alone: an SVG (text), an ftp URL, a page, no Content-Type line.
    {
        struct Case {
            const char* what;
            std::string text;
        };
        const Case cases[] = {
            {"svg", sdk_json({{"https://example.test/ok.svg", cline_result("https://example.test/ok.svg", "image/svg+xml", "<svg/>")}})},
            {"svg plain", cline_result("https://example.test/ok.svg", "image/svg+xml; charset=utf-8", "<svg/>")},
            {"ftp", cline_result("ftp://example.test/ok.png", "image/png", jpeg_bytes)},
            {"html", sdk_json({{"https://example.test/ok", cline_result("https://example.test/ok", "text/html", "<p>hi</p>")}})},
            {"no type", "URL: https://example.test/ok.png\nSize: 3 bytes\n\n--- Content ---\nabc"},
            {"text", "Hello, the build passed."},
        };
        for (const Case& c : cases) {
            std::string out = "untouched";
            std::vector<std::string> urls;
            ToolImageCount n;
            expect(!rewrite_tool_text(c.text, check, 1, out, urls, n) && out == "untouched" && urls.empty(),
                   "unit: %s left alone", c.what);
        }
    }
    // 5. A picture the server cannot fetch: the body cut, a note with the reason, no image.
    {
        const std::string url = "https://example.test/gone.jpg";
        std::string out;
        std::vector<std::string> urls;
        ToolImageCount n;
        const bool ok = rewrite_tool_text(sdk_json({{url, cline_result(url, "image/jpeg", jpeg_bytes)}}), check, 1, out, urls, n);
        J parsed(out);
        expect(ok && urls.empty() && n.failed == 1 &&
                   parsed.root()[0]["result"].as_string() ==
                       head_of(url, "image/jpeg", jpeg_bytes.size()) +
                           "[image/jpeg picture, not text: the server could not fetch it: the server answered HTTP 404]",
               "unit failed fetch: the note says why: %s", out.c_str());
    }
    // 6. attach_tool_images on a whole request: tool messages with string and part contents, numbering per message,
    //    the other messages untouched, `root` itself when nothing changes, the same tree twice.
    {
        const std::string a = "https://example.test/ok-a.jpg", b = "https://example.test/ok-b.png";
        const std::string two = sdk_json({{a, cline_result(a, "image/jpeg", jpeg_bytes)}, {b, cline_result(b, "image/png", jpeg_bytes)}});
        const std::string req = R"({"messages": [{"role": "user", "content": "look"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "fetch_web_content", "arguments": "{}"}}, {"id": "c2", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}, {"role": "tool", "tool_call_id": "c1", "content": )" +
                                jstr(two) + R"(}, {"role": "tool", "tool_call_id": "c2", "content": [{"type": "text", "text": )" +
                                jstr(cline_result(a, "image/jpeg", jpeg_bytes)) + R"(}]}, {"role": "user", "content": "and?"}]})";
        J r(req);
        JsonStore st1, st2;
        ToolImageCount n;
        const json::Value out1 = attach_tool_images(r.root(), check, st1, &n);
        const json::Value out2 = attach_tool_images(r.root(), check, st2);
        const std::string d1 = dump(out1), d2 = dump(out2);
        J o(d1);
        const json::Value& m = o["messages"];
        const json::Value& c2 = m[2]["content"];
        const json::Value& c3 = m[3]["content"];
        expect(d1 == d2 && n.attached == 3 && m.size() == 5, "unit attach: same tree twice, three pictures (%zu)", n.attached);
        expect(c2.size() == 3 && c2[0]["type"].as_string() == "text" && c2[1]["image_url"]["url"].as_string() == a &&
                   c2[2]["image_url"]["url"].as_string() == b && c2[1]["type"].as_string() == "image_url" &&
                   c2[0]["text"].as_string().find(note_ok("image/png", 2)) != std::string_view::npos,
               "unit attach: string content -> text part, then both pictures in order: %s", dump(c2).substr(0, 300).c_str());
        expect(c3.size() == 2 && c3[0]["text"].as_string() == head_of(a, "image/jpeg", jpeg_bytes.size()) + note_ok("image/jpeg", 1) &&
                   c3[1]["image_url"]["url"].as_string() == a,
               "unit attach: part content edited in place, numbering starts again per message");
        expect(dump(m[0]) == dump(r["messages"][0]) && dump(m[1]) == dump(r["messages"][1]) && dump(m[4]) == dump(r["messages"][4]) &&
                   m[2]["tool_call_id"].as_string() == "c1",
               "unit attach: the other messages and members as sent");
        J plain(R"({"messages": [{"role": "tool", "content": "URL: https://example.test/ok.png\nContent-Type: text/plain\n\n--- Content ---\nhi"}]})");
        JsonStore st3;
        const json::Value same = attach_tool_images(plain.root(), check, st3);
        expect(same.members().data() == plain.root().members().data() && st3.objects.empty(), "unit attach: nothing to do -> root itself");
    }
}

}  // namespace

void test_fetch(const text::Tokenizer& tok, const std::string& repo) {
    Clock clock;
    unit_rewrite();

    const std::string data = repo + "/tests/media/data/";
    std::string photo, png;
    expect(read_file(data + "photo_120x80.jpg", photo) && read_file(data + "exact_64x32.png", png), "fetch: tests/media/data pictures");
    PictureServer pics;
    pics.add("/photo.jpg", "image/jpeg", photo);
    pics.add("/pic.png", "image/png", png);
    pics.add("/page.html", "text/html; charset=utf-8", "<html><body>Hello pictures</body></html>");
    pics.add("/logo.svg", "image/svg+xml", "<svg xmlns=\"http://www.w3.org/2000/svg\"/>");
    pics.add("/not-a-picture.png", "image/png", "hello, I am text");
    if (!expect(pics.start(), "fetch: the picture server starts")) return;
    SilentPort silent;
    expect(silent.port != 0, "fetch: a silent port");
    const std::string silent_url = "http://127.0.0.1:" + std::to_string(silent.port) + "/never.png";

    // ---- the fetcher alone: cache, failures not kept, eviction, limits
    {
        FetchLimits lim;
        lim.phase_ms = 1500;
        lim.total_ms = 8000;
        lim.cache_bytes = photo.size() + png.size() / 2;   // room for the photo, not for both
        UrlFetcher f(lim);
        const int p0 = pics.count("/photo.jpg");
        auto r1 = f.get(pics.url("/photo.jpg"));
        auto r2 = f.get(pics.url("/photo.jpg"));
        expect(r1 && r2 && **r1 == std::vector<uint8_t>(photo.begin(), photo.end()) && *r1 == *r2 &&
                   pics.count("/photo.jpg") == p0 + 1,
               "fetcher: the photo's bytes, the second get from the cache (downloads %d)", pics.count("/photo.jpg") - p0);
        auto r3 = f.get(pics.url("/pic.png"));   // evicts the photo
        auto r4 = f.get(pics.url("/photo.jpg"));
        const FetchStats s = f.stats();
        expect(r3 && r4 && pics.count("/photo.jpg") == p0 + 2 && s.evictions >= 1 && s.entries == 1 && s.hits == 1,
               "fetcher: a cache of one picture evicts the older (evictions %llu, entries %llu)",
               static_cast<unsigned long long>(s.evictions), static_cast<unsigned long long>(s.entries));
        // a failure is kept for failure_ms (here 400 ms): the same error again without a download, then a new try
        {
            FetchLimits fl = lim;
            fl.failure_ms = 400;
            UrlFetcher nf(fl);
            const int m0 = pics.count("/missing.png");
            auto e1 = nf.get(pics.url("/missing.png"));
            auto e2 = nf.get(pics.url("/missing.png"));
            const FetchStats s1 = nf.stats();
            expect(!e1 && !e2 && e1.error().message == "the server answered HTTP 404" &&
                       e2.error().message == e1.error().message && pics.count("/missing.png") == m0 + 1 &&
                       s1.failure_hits == 1 && s1.failures_kept == 1 && s1.downloads == 1,
                   "fetcher: a 404 is a sentence, given again without a download (downloads %d, %s)",
                   pics.count("/missing.png") - m0, e2 ? "ok" : e2.error().message.c_str());
#ifdef _WIN32
            Sleep(450);
#else
            sys::sleep_ms(450);
#endif
            auto e3 = nf.get(pics.url("/missing.png"));
            expect(!e3 && e3.error().message == e1.error().message && pics.count("/missing.png") == m0 + 2 &&
                       nf.stats().failure_hits == 1,
                   "fetcher: after the failure's 400 ms the URL is tried again (downloads %d)", pics.count("/missing.png") - m0);
            // at most failures_kept failures: the oldest goes first
            FetchLimits few = lim;
            few.failures_kept = 2;
            UrlFetcher kf(few);
            const int a0 = pics.count("/gone-a.png");
            for (const char* p : {"/gone-a.png", "/gone-b.png", "/gone-c.png"}) (void)kf.get(pics.url(p));
            (void)kf.get(pics.url("/gone-c.png"));   // kept
            (void)kf.get(pics.url("/gone-a.png"));   // dropped: downloaded again
            expect(kf.stats().failures_kept == 2 && kf.stats().failure_hits == 1 && pics.count("/gone-a.png") == a0 + 2,
                   "fetcher: two failures kept, the oldest dropped (kept %llu)",
                   static_cast<unsigned long long>(kf.stats().failures_kept));
        }
        auto rd = f.get(pics.url("/redirect"));
        expect(rd && **rd == std::vector<uint8_t>(photo.begin(), photo.end()), "fetcher: a redirect is followed");
        // the redirect rules: five in a row are followed, a sixth is refused, and so is one without a place or to ftp
        auto hop5 = f.get(pics.url("/hop/4"));
        auto hop6 = f.get(pics.url("/hop/5"));
        expect(hop5 && **hop5 == std::vector<uint8_t>(photo.begin(), photo.end()) && !hop6 &&
                   hop6.error().message == "a redirect was refused (from https to http, or more than 5)",
               "fetcher: five redirects followed (%s), six refused: %s", hop5 ? "ok" : hop5.error().message.c_str(),
               hop6 ? "ok" : hop6.error().message.c_str());
        auto nowhere = f.get(pics.url("/moved-nowhere"));
        auto to_ftp = f.get(pics.url("/moved-to-ftp"));
        expect(!nowhere && !to_ftp && nowhere.error().message == hop6.error().message && to_ftp.error().message == hop6.error().message,
               "fetcher: a redirect without a Location (%s) and one to ftp (%s) are refused",
               nowhere ? "ok" : nowhere.error().message.c_str(), to_ftp ? "ok" : to_ftp.error().message.c_str());
        // a compressed body arrives as its content
        auto gz = f.get(pics.url("/gzip"));
        std::string gz_want = "hello, gzip: ";
        for (int i = 0; i < 40; ++i) gz_want += "abc";
        expect(gz && std::string((*gz)->begin(), (*gz)->end()) == gz_want, "fetcher: a gzip body is decoded (%zu bytes)",
               gz ? (*gz)->size() : size_t{0});
        auto big = f.get(pics.url("/big"));
        expect(!big && big.error().message.find("more than the 20 MiB") != std::string::npos, "fetcher: 21 MiB with a length: %s",
               big ? "ok" : big.error().message.c_str());
        auto chunked = f.get(pics.url("/big-chunked"));
        expect(!chunked && chunked.error().message.find("larger than the 20 MiB") != std::string::npos,
               "fetcher: 21 MiB in chunks: %s", chunked ? "ok" : chunked.error().message.c_str());
        auto ftp = f.get("ftp://127.0.0.1/a.png");
        expect(!ftp && ftp.error().message.find("only http and https") != std::string::npos, "fetcher: ftp refused");
        // WinHTTP fires its timeouts on a coarse timer: a 1.5 s limit ends the wait after about 4 s
        double t0 = now_ms();
        auto slow = f.get(silent_url);
        const double waited = now_ms() - t0;
        expect(!slow && slow.error().message.find("did not answer in time (2 s per wait)") != std::string::npos &&
                   waited > 1400 && waited < 5500 && silent.accepted.load() == 1,
               "fetcher: a server that never answers: %s after %.0f ms", slow ? "ok" : slow.error().message.c_str(), waited);
        // a server that sends a byte every 300 ms: within every wait, but the total of 2.5 s ends it
        FetchLimits drip_lim = lim;
        drip_lim.total_ms = 2500;
        UrlFetcher d(drip_lim);
        t0 = now_ms();
        auto drip = d.get(pics.url("/drip"));
        const double dripped = now_ms() - t0;
        expect(!drip && drip.error().message == "the download took longer than 3 s" && dripped > 2400 && dripped < 4500,
               "fetcher: a slow drip ends at the total limit: %s after %.0f ms", drip ? "ok" : drip.error().message.c_str(), dripped);
        std::printf("fetch: a silent server fails after %.0f ms (wait limit 1500 ms), a drip after %.0f ms (total 2500 ms)\n",
                    waited, dripped);
        // several connection threads at once on one URL: the same bytes for all
        UrlFetcher g(lim);
        std::vector<FetchedBytes> got(6);
        std::vector<std::thread> threads;
        for (size_t i = 0; i < got.size(); ++i)
            threads.emplace_back([&, i] {
                if (auto r = g.get(pics.url("/pic.png"))) got[i] = *r;
            });
        for (std::thread& t : threads) t.join();
        bool same = true;
        for (const FetchedBytes& b : got) same = same && b && *b == std::vector<uint8_t>(png.begin(), png.end());
        expect(same && g.stats().entries == 1, "fetcher: six threads at once get the same bytes (downloads %llu)",
               static_cast<unsigned long long>(g.stats().downloads));
    }

    // ---- through the server: Mistral 5 Nano is served for text only, so the server fetches nothing. An http image_url
    //      part is refused; a tool result with a picture read as text goes to the model as sent.
    FakeOptions fo;
    fo.decode_tok_s = 20000;
    fo.prompt_tok_s = 1e7;
    Rig rig(tok, fo);
    const auto last_seen = [](Rig& g) {
        const std::vector<FakeEngine::Seen> all = g.engine->seen();
        return all.empty() ? FakeEngine::Seen{} : all.back();
    };
    {
        J h(rig.get("/health").body);
        expect(h["images"].is_bool() && !h["images"].as_bool() && !h["image_fetch"].as_bool(),
               "text only: /health images and image_fetch false");
    }
    const int downloads0 = pics.count("/photo.jpg") + pics.count("/pic.png");
    const std::string photo_url = pics.url("/photo.jpg"), page_url = pics.url("/page.html");
    {
        const uint64_t sub0 = rig.engine->counters().submitted;
        const HttpResult x = rig.post("/v1/chat/completions", chat_image(photo_url));
        expect(x.status == 400 && error_message(x.body).find("images") != std::string::npos,
               "text only: an http image_url refused: HTTP %d %s", x.status, x.body.substr(0, 200).c_str());
        const HttpResult y = rig.post("/v1/messages", R"({"model": "x", "max_tokens": 8, "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "url", "url": )" +
                                                          jstr(pics.url("/pic.png")) + R"(}}, {"type": "text", "text": "What is this?"}]}]})");
        expect(y.status == 400 && error_message(y.body).find("images") != std::string::npos,
               "text only: a messages url source refused: HTTP %d %s", y.status, y.body.substr(0, 200).c_str());
        expect(rig.engine->counters().submitted == sub0, "text only: the refusals never reached the engine");
    }
    // Cline's tool result with the photo read as text, and an HTML page in the same message: as sent
    const std::string page_text = cline_result(page_url, "text/html; charset=utf-8", "<html><body>Hello pictures</body></html>");
    const std::string tool_content = sdk_json({{photo_url, cline_result(photo_url, "image/jpeg", photo)}, {page_url, page_text}});
    const std::string tool_req = chat_tool(photo_url, jstr(tool_content));
    {
        HttpResult r = rig.post("/v1/chat/completions", tool_req);
        const FakeEngine::Seen s = last_seen(rig);
        J t(rig.post("/apply-template", tool_req).body);
        const std::string_view text = t["prompt"].as_string();
        expect(r.status == 200 && s.prompt_tokens > 0 && text.find("\xEF\xBF\xBD") != std::string_view::npos &&
                   text.find("picture, not text") == std::string_view::npos &&
                   text.find("<html><body>Hello pictures</body></html>") != std::string_view::npos,
               "text only: the tool result as sent, the page in it, no note (HTTP %d)", r.status);
        J usage(r.body);
        expect(usage["usage"]["prompt_tokens"].as_int64() == t["token_count"].as_int64(),
               "text only: the request's prompt is apply-template's (%lld tokens)",
               static_cast<long long>(usage["usage"]["prompt_tokens"].as_int64()));
        // the same as a tool_result block over /v1/messages
        const std::string req = R"({"model": "x", "max_tokens": 8, "messages": [{"role": "user", "content": "What is on the picture?"}, {"role": "assistant", "content": [{"type": "tool_use", "id": "tu1", "name": "fetch_web_content", "input": {"requests": [{"url": )" +
                                jstr(pics.url("/pic.png")) + R"(}]}}]}, {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu1", "content": )" +
                                jstr(sdk_json({{pics.url("/pic.png"), cline_result(pics.url("/pic.png"), "image/png", png)}})) +
                                R"(}]}], "tools": [{"name": "fetch_web_content", "input_schema": {"type": "object"}}]})";
        r = rig.post("/v1/messages", req);
        expect(r.status == 200, "text only: a tool_result block with a picture as text over /v1/messages (HTTP %d %s)", r.status,
               r.body.substr(0, 200).c_str());
    }
    expect(pics.count("/photo.jpg") + pics.count("/pic.png") == downloads0, "text only: the server downloaded nothing (%d)",
           pics.count("/photo.jpg") + pics.count("/pic.png") - downloads0);
    J mf(rig.get("/metrics").body);
    const json::Value& v = vstats(mf);
    expect(!v["image_fetch"].as_bool() && v["tool_images"].as_int64() == 0, "/metrics vision: nothing fetched %s", dump(v).c_str());

    char what[160];
    std::snprintf(what, sizeof what, "rewrite (unit), fetcher (cache, 404, redirect, 21 MiB, ftp, silent); through the server text "
                                     "only (image_url refused, tool results as sent); picture server downloads %d",
                  pics.count("/photo.jpg") + pics.count("/pic.png"));
    clock.report("fetch", what);
}

}  // namespace fp4::server::test
