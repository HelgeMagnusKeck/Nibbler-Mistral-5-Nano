// net_tests.cpp - starts the HTTP server on free loopback ports and attacks it over real sockets: requests of
// every kind, hostile bytes, slow and vanishing clients, 32 connections at once, shutdown under load, and curl.exe
// as an independent client. Prints what it checked and measured; the exit code is 0 only if all of it held.
// usage: net_tests [part of a test name] [normal]
//   normal: do not raise the priority of the process (see main)
#include "src/net/http.h"
#include "src/net/parse.h"
#include "tests/net/support.h"

#include <functional>
#include <memory>
#include <stdexcept>
#include <thread>

#ifndef _WIN32
#include <csetjmp>
#include <sys/mman.h>
#endif

using namespace fp4::net;
using t::Client;
using t::Out;
using t::Reply;
using t::ms_since;
using t::ticks;
using t::us_between;

namespace {

template <class T, size_t N>
constexpr uint32_t count_of(T (&)[N]) {
    return static_cast<uint32_t>(N);
}

// ---------------------------------------------------------------------------------------------------------------
// What the handlers and the tests share

std::vector<char> g_blob;          // 64 MiB of pseudo-random bytes: the large bodies
Server* g_main = nullptr;          // the server most tests talk to (default settings)
uint16_t g_port = 0;

std::atomic<int> g_inside{0};      // handlers that are waiting inside /sleep, /forever, /stuck, /flood
std::atomic<int> g_cancel_seen{0}; // of those, how many saw cancelled() turn true
std::atomic<int> g_flood_failed{0};
std::atomic<int> g_gate{0};
std::atomic<int> g_gate_peak{0};
std::atomic<int> g_big_done{0};
std::atomic<bool> g_big_ok{false};
std::atomic<int64_t> g_big_us{0};

struct StreamRun {  // one timed /events run
    std::vector<int64_t> t_send;   // just before event()
    std::vector<int64_t> t_done;   // just after
    std::atomic<int> false_cancels{0};
    std::atomic<bool> finished{false};
};
std::atomic<StreamRun*> g_run{nullptr};

struct WatchRun {  // one /watch run
    std::atomic<int64_t> t_close{0};   // set by the client just before it closes
    std::atomic<int64_t> t_detect{0};  // when the handler knew
    std::atomic<int> sent_after_close{0};
    std::atomic<bool> noticed{false};
    std::atomic<bool> finished{false};
    double cost_ns = 0;
};
std::atomic<WatchRun*> g_watch{nullptr};

int64_t query_int(const Request& req, std::string_view key, int64_t fallback) {
    const std::string_view v = req.query_value(key);
    if (v.empty()) return fallback;
    int64_t n = 0;
    for (const char c : v) {
        if (c < '0' || c > '9') return fallback;
        n = n * 10 + (c - '0');
    }
    return n;
}

std::string text_or(std::string_view v, const char* none) {
    if (v.data() == nullptr) return none;
    return v.empty() ? "[]" : std::string(v);
}

// ---------------------------------------------------------------------------------------------------------------
// The handlers

void h_hello(Request&, Response& r) { r.send(200, "text/plain", "hello"); }

void h_echo(Request& q, Response& r) {
    const std::string_view type = q.header("Content-Type");
    r.header("X-Body-Bytes", std::to_string(q.body.size()));
    r.send(200, type.data() != nullptr ? type : "application/octet-stream",
           std::string_view(q.body.data(), q.body.size()));
}

// Uses the body the way an in-place parser would: checks the padding behind it, then overwrites it.
void h_inplace(Request& q, Response& r) {
    bool padded = true;
    for (size_t i = 0; i < kBodyPadding; ++i) padded = padded && q.body.data()[q.body.size() + i] == 0;
    const bool aligned = (reinterpret_cast<uintptr_t>(q.body.data()) & 63) == 0;
    for (char& c : q.body)
        if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 32);
    r.header("X-Padding", padded ? "zero" : "dirty");
    r.header("X-Aligned", aligned ? "yes" : "no");
    r.send(200, "text/plain", std::string_view(q.body.data(), q.body.size()));
}

void h_hash(Request& q, Response& r) {
    char text[64];
    const int n = std::snprintf(text, sizeof text, "size=%zu hash=%016llx", q.body.size(),
                                static_cast<unsigned long long>(t::hash_bytes(q.body.data(), q.body.size())));
    r.send(200, "text/plain", std::string_view(text, static_cast<size_t>(n)));
}

void h_size(Request& q, Response& r) {
    char text[32];
    const int n = std::snprintf(text, sizeof text, "%zu", q.body.size());
    r.send(200, "text/plain", std::string_view(text, static_cast<size_t>(n)));
}

void h_big(Request& q, Response& r) {
    const size_t n = std::min<size_t>(static_cast<size_t>(query_int(q, "n", 0)), g_blob.size());
    const int64_t t0 = ticks();
    const bool ok = r.send(200, "application/octet-stream", std::string_view(g_blob.data(), n));
    g_big_us.store(static_cast<int64_t>(us_between(t0, ticks())));
    g_big_ok.store(ok);
    g_big_done.fetch_add(1);
}

// Everything a handler is told about a request, as text.
void h_info(Request& q, Response& r) {
    std::string b(q.query_value("b"));
    b.resize(percent_decode(b.data(), b.size()));
    std::string text;
    text += "method=" + std::to_string(static_cast<int>(q.method)) + "\n";
    text += "minor=" + std::to_string(q.http_minor) + "\n";
    text += "target=" + std::string(q.target) + "\n";
    text += "path=" + std::string(q.path) + "\n";
    text += "query=" + std::string(q.query) + "\n";
    text += "fields=" + std::to_string(q.headers.size()) + "\n";
    text += "host=" + text_or(q.header("HOST"), "<none>") + "\n";
    text += "x-test=" + text_or(q.header("x-TEST"), "<none>") + "\n";
    text += "x-empty=" + text_or(q.header("x-empty"), "<none>") + "\n";
    text += "x-none=" + text_or(q.header("x-none"), "<none>") + "\n";
    text += "x-dup=" + text_or(q.header("x-dup"), "<none>") + "\n";
    text += "a=" + text_or(q.query_value("a"), "<none>") + "\n";
    text += "b=" + b + "\n";
    text += "flag=" + text_or(q.query_value("flag"), "<none>") + "\n";
    text += "e=" + text_or(q.query_value("e"), "<none>") + "\n";
    text += "zz=" + text_or(q.query_value("zz"), "<none>") + "\n";
    text += "body=" + std::to_string(q.body.size()) + "\n";
    r.header("X-Remote", q.remote);
    r.send(200, "text/plain", text);
}

// Which fields a handler may add to its response.
void h_fields(Request&, Response& r) {
    std::string flags;
    flags += r.header("X-One", "1") ? '1' : '0';
    flags += r.header("Bad Name", "x") ? '1' : '0';
    flags += r.header("X-Split", "a\r\nInjected: yes") ? '1' : '0';
    flags += r.header("Content-Length", "999") ? '1' : '0';
    flags += r.header("transfer-ENCODING", "chunked") ? '1' : '0';
    flags += r.header("X-Two", "") ? '1' : '0';
    r.send(201, "text/plain", flags);
    r.header("X-Late", "1");  // too late: must not show up anywhere
}

void h_chunks(Request&, Response& r) {
    r.begin(200, "text/plain");
    r.write("alpha,");
    r.write("");  // must not end the body
    r.write("beta,");
    r.write(std::string_view(g_blob.data(), 3u << 20));  // longer than one send slice
    r.write(",omega");
}

void h_named(Request&, Response& r) {
    r.begin_events();
    r.event("message_start", "{\"a\":1}");
    r.event("two\nlines");
    r.event("x", "cr\r\nlf\rend");
    r.event("");
    r.event("bad\nname", "never sent");
}

void h_abort(Request&, Response& r) {
    r.begin(200, "text/plain");
    r.write("partial");
    r.abort();
    r.write("never sent");
}

void h_throw_late(Request&, Response& r) {
    r.begin(200, "text/plain");
    r.write("partial");
    throw std::runtime_error("late");
}

void h_sleep(Request& q, Response& r) {
    g_inside.fetch_add(1);
    t::sleep_ms(static_cast<unsigned>(query_int(q, "ms", 100)));
    g_inside.fetch_sub(1);
    r.send(200, "text/plain", "slept");
}

// Answers when `n` requests are inside at once (or after 5 s alone).
void h_gate(Request& q, Response& r) {
    const int want = static_cast<int>(query_int(q, "n", 32));
    const int now = g_gate.fetch_add(1) + 1;
    for (int peak = g_gate_peak.load(); peak < now && !g_gate_peak.compare_exchange_weak(peak, now);) {}
    const int64_t t0 = ticks();
    while (g_gate_peak.load() < want && ms_since(t0) < 5000) t::sleep_ms(1);
    r.send(200, "text/plain", g_gate_peak.load() >= want ? "together" : "alone");
    g_gate.fetch_sub(1);
}

// Events every 5 ms until the client is gone or the server gives up on its handlers.
void h_forever(Request&, Response& r) {
    g_inside.fetch_add(1);
    r.begin_events();
    const int64_t t0 = ticks();
    while (ms_since(t0) < 20000) {
        if (r.cancelled()) {
            g_cancel_seen.fetch_add(1);
            r.event("cancelled");
            break;
        }
        if (!r.event("tick")) break;
        t::sleep_us(5000);
    }
    g_inside.fetch_sub(1);
}

// Sends nothing and only asks cancelled(), like a handler in a long prefill.
void h_stuck(Request&, Response& r) {
    g_inside.fetch_add(1);
    const int64_t t0 = ticks();
    while (!r.cancelled() && ms_since(t0) < 20000) t::sleep_ms(1);
    if (r.cancelled()) g_cancel_seen.fetch_add(1);
    r.send(200, "text/plain", "cancelled");
    g_inside.fetch_sub(1);
}

// Writes as fast as it can: against a client that does not read, it ends up blocked in a send.
void h_flood(Request&, Response& r) {
    g_inside.fetch_add(1);
    r.begin(200, "application/octet-stream");
    const int64_t t0 = ticks();
    while (r.write(std::string_view(g_blob.data(), 65536)) && ms_since(t0) < 20000) {}
    g_flood_failed.fetch_add(1);
    g_inside.fetch_sub(1);
}

// A stream of n events like the chunks of a chat completion, `gap` microseconds apart, each timed.
void h_events(Request& q, Response& r) {
    const int n = static_cast<int>(query_int(q, "n", 10));
    const int64_t gap = query_int(q, "gap", 1000);
    const bool spin = query_int(q, "spin", 0) != 0;
    const size_t bytes = static_cast<size_t>(query_int(q, "bytes", 160));
    StreamRun* const run = g_run.load();
    std::string payload = "{\"seq\":1000000,\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"";
    while (payload.size() + 5 < bytes) payload += 'x';
    payload += "\"}}]}";
    r.begin_events();
    int64_t next = ticks();
    for (int i = 0; i < n; ++i) {
        next += t::ticks_from_us(gap);
        if (spin) t::spin_until(next);
        else t::sleep_us(gap);
        std::snprintf(payload.data() + 7, 8, "%07d", (1000000 + i) % 10000000);  // seven digits whatever n is
        payload[14] = ',';
        const int64_t t0 = ticks();
        const bool ok = r.event(payload);
        const int64_t t1 = ticks();
        if (run != nullptr) {
            run->t_send[static_cast<size_t>(i)] = t0;
            run->t_done[static_cast<size_t>(i)] = t1;
            if (r.cancelled()) run->false_cancels.fetch_add(1);
        }
        if (!ok) break;
    }
    r.event("[DONE]");
    if (run != nullptr) run->finished.store(true);
}

// Waits for the client to go away, in the way the mode says, and notes when it knew.
void h_watch(Request& q, Response& r) {
    WatchRun* const run = g_watch.load();
    const int mode = static_cast<int>(query_int(q, "mode", 0));
    r.begin_events();
    if (run == nullptr) return;
    if (mode == 3) {  // what one call costs while the client is there
        const int calls = 20'000'000;
        int hits = 0;
        const int64_t t0 = ticks();
        for (int i = 0; i < calls; ++i) hits += r.cancelled() ? 1 : 0;
        run->cost_ns = us_between(t0, ticks()) * 1000.0 / calls;
        run->noticed.store(hits != 0);
        r.event("ready");
        run->finished.store(true);
        return;
    }
    r.event("ready");
    const int64_t t0 = ticks();
    if (mode == 0) {  // the handler's own thread asks, without pause
        while (!r.cancelled() && ms_since(t0) < 5000) {}
        run->t_detect.store(ticks());
        run->noticed.store(r.cancelled());
    } else if (mode == 1) {  // the handler's thread sleeps in the kernel, another thread asks
#ifdef _WIN32
        const HANDLE done = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        std::thread other([&] {
            while (!r.cancelled() && ms_since(t0) < 5000) {}
            run->t_detect.store(ticks());
            run->noticed.store(r.cancelled());
            SetEvent(done);
        });
        WaitForSingleObject(done, INFINITE);
        other.join();
        CloseHandle(done);
#else
        std::thread other([&] {
            while (!r.cancelled() && ms_since(t0) < 5000) {}
            run->t_detect.store(ticks());
            run->noticed.store(r.cancelled());
        });
        other.join();  // waiting for a thread's end is a sleep in the kernel
#endif
    } else {  // nobody asks: an event every half millisecond until a send fails
        while (ms_since(t0) < 5000) {
            t::sleep_us(500);
            if (!r.event("tick")) {
                run->noticed.store(true);
                break;
            }
            if (run->t_close.load() != 0) run->sent_after_close.fetch_add(1);
        }
        run->t_detect.store(ticks());
    }
    run->finished.store(true);
}

void add_routes(Server& s) {
    s.route(Method::kGet, "/hello", h_hello);
    s.route(Method::kPost, "/echo", h_echo);
    s.route(Method::kPost, "/inplace", h_inplace);
    s.route(Method::kPost, "/hash", h_hash);
    s.route(Method::kPost, "/size", h_size);
    s.route(Method::kGet, "/big", h_big);
    s.route(Method::kGet, "/info", h_info);
    s.route(Method::kGet, "/fields", h_fields);
    s.route(Method::kGet, "/chunks", h_chunks);
    s.route(Method::kGet, "/named", h_named);
    s.route(Method::kGet, "/abort", h_abort);
    s.route(Method::kGet, "/none", [](Request&, Response&) {});
    s.route(Method::kGet, "/throw", [](Request&, Response&) { throw std::runtime_error("boom"); });
    s.route(Method::kGet, "/throw-late", h_throw_late);
    s.route(Method::kGet, "/sleep", h_sleep);
    s.route(Method::kGet, "/gate", h_gate);
    s.route(Method::kGet, "/forever", h_forever);
    s.route(Method::kGet, "/stuck", h_stuck);
    s.route(Method::kGet, "/flood", h_flood);
    s.route(Method::kGet, "/events", h_events);
    s.route(Method::kGet, "/watch", h_watch);
    s.route(Method::kGet, "/v1/models", [](Request&, Response& r) { r.send(200, "text/plain", "list"); });
    s.route(Method::kGet, "/v1/models/*", [](Request& q, Response& r) {
        r.send(200, "text/plain", "model " + std::string(q.path.substr(11)));
    });
    s.route(Method::kGet, "/v1/*", [](Request& q, Response& r) { r.send(200, "text/plain", "v1 " + std::string(q.path)); });
    s.route(Method::kDelete, "/v1/models/*", [](Request&, Response& r) { r.send(204, {}, {}); });
}

std::unique_ptr<Server> start(Config cfg) {
    cfg.port = 0;
    auto server = std::make_unique<Server>(std::move(cfg));
    add_routes(*server);
    if (!CHECK(server->start())) std::printf("    start: %s\n", server->error());
    return server;
}

std::string GET(std::string_view target, std::string_view fields = {}) {
    std::string r = "GET ";
    r += target;
    r += " HTTP/1.1\r\nHost: t\r\n";
    r += fields;
    r += "\r\n";
    return r;
}

std::string POST(std::string_view target, std::string_view body, std::string_view fields = {}) {
    std::string r = "POST ";
    r += target;
    r += " HTTP/1.1\r\nHost: t\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    r += fields;
    r += "\r\n";
    r += body;
    return r;
}

std::string chunked_post(std::string_view target, std::string_view encoded, std::string_view fields = {}) {
    std::string r = "POST ";
    r += target;
    r += " HTTP/1.1\r\nHost: t\r\nTransfer-Encoding: chunked\r\n";
    r += fields;
    r += "\r\n";
    r += encoded;
    return r;
}

bool exchange(Client& c, std::string_view request, Reply& r, bool to_head = false) {
    return c.send(request) && c.reply(r, to_head);
}

// One request on a connection of its own. `closed` tells whether the server then closed the connection.
// A reply that did not arrive whole comes back with its status negated.
Reply once(uint16_t port, std::string_view request, bool* closed = nullptr, bool half_close = false) {
    Client c;
    Reply r;
    if (!c.open(port)) return r;
    c.send(request);
    if (half_close) c.half_close();
    if (!c.reply(r)) r.status = -r.status;
    if (closed != nullptr) *closed = c.closed_within(3000);
    return r;
}

std::string hash_text(const char* p, size_t n) {
    char text[64];
    std::snprintf(text, sizeof text, "size=%zu hash=%016llx", n, static_cast<unsigned long long>(t::hash_bytes(p, n)));
    return text;
}

bool wait_for(const std::function<bool()>& condition, double limit_ms) {
    const int64_t t0 = ticks();
    while (!condition()) {
        if (ms_since(t0) > limit_ms) return false;
        t::sleep_ms(1);
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// The byte-level parts, without sockets

// Memory that ends right at an inaccessible page and starts right behind one: a parser that reads one byte too
// far in either direction faults at once.
struct Guarded {
    char* region = nullptr;
    size_t page = 4096;
    size_t room = 0;
#ifdef _WIN32
    explicit Guarded(size_t bytes) {
        SYSTEM_INFO info;
        GetSystemInfo(&info);
        page = info.dwPageSize;
        room = (bytes + page - 1) / page * page;
        region = static_cast<char*>(VirtualAlloc(nullptr, room + 2 * page, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
        DWORD old = 0;
        VirtualProtect(region, page, PAGE_NOACCESS, &old);
        VirtualProtect(region + page + room, page, PAGE_NOACCESS, &old);
    }
    ~Guarded() { VirtualFree(region, 0, MEM_RELEASE); }
#else
    explicit Guarded(size_t bytes) {
        page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        room = (bytes + page - 1) / page * page;
        region = static_cast<char*>(
            mmap(nullptr, room + 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        mprotect(region, page, PROT_NONE);
        mprotect(region + page + room, page, PROT_NONE);
    }
    ~Guarded() { munmap(region, room + 2 * page); }
#endif
    Guarded(const Guarded&) = delete;
    Guarded& operator=(const Guarded&) = delete;
    char* at_end(size_t n) const { return region + page + room - n; }
    char* at_start() const { return region + page; }
};

struct FuzzState {
    t::Rng rng{20261207};
    Guarded guard{1 << 16};
    std::string input;
    Header headers[16];
    uint64_t rounds = 0;
    uint64_t heads_ok = 0;
    uint64_t heads_refused = 0;
    uint64_t chunked_ok = 0;
    uint64_t chunked_bad = 0;
    bool invariant_broken = false;
};

const char* const kSeedHeads[] = {
    "GET /hello HTTP/1.1\r\nHost: t\r\n\r\n",
    "POST /v1/chat/completions?stream=true HTTP/1.1\r\nHost: 127.0.0.1:8085\r\nContent-Type: application/json\r\n"
    "Content-Length: 1234\r\nAuthorization: Bearer key\r\nAccept: text/event-stream\r\nConnection: keep-alive\r\n\r\n",
    "POST /echo HTTP/1.1\r\nHost: t\r\nTransfer-Encoding: chunked\r\nExpect: 100-continue\r\n\r\n",
    "OPTIONS * HTTP/1.1\r\nHost: t\r\n\r\n",
    "GET http://t/x?y=1 HTTP/1.0\r\nConnection: close\r\n\r\n",
};
const char* const kSeedBodies[] = {
    "5\r\nhello\r\n0\r\n\r\n",
    "a;x=y\r\n0123456789\r\n3\r\nabc\r\n0\r\nTrailer: v\r\n\r\n",
    "0\r\n\r\n",
    "FfF\r\n",
};

// Changes a few bytes of a valid input, or makes one up from bytes that matter to the parsers.
void mutate(t::Rng& rng, std::string& s) {
    static const char kAlphabet[] = "\r\n\r\n :;,/?*%=0123456789abcdefABCDEFGHTPxX\t\0\x7f\x80\xff";
    const uint32_t letters = count_of(kAlphabet) - 1;
    const uint32_t kind = rng.below(10);
    if (kind == 0) {  // all random
        s.resize(rng.below(300));
        for (char& c : s) c = static_cast<char>(rng.next());
        return;
    }
    if (kind == 1) {  // random, but from the alphabet of the grammar
        s.resize(rng.below(300));
        for (char& c : s) c = kAlphabet[rng.below(letters)];
        return;
    }
    const uint32_t edits = 1 + rng.below(4);
    for (uint32_t e = 0; e < edits && !s.empty(); ++e) {
        const size_t at = rng.below(static_cast<uint32_t>(s.size()));
        switch (rng.below(6)) {
        case 0: s[at] = static_cast<char>(rng.next()); break;
        case 1: s[at] = kAlphabet[rng.below(letters)]; break;
        case 2: s.erase(at, 1 + rng.below(4)); break;
        case 3: s.insert(at, 1, kAlphabet[rng.below(letters)]); break;
        case 4: s.resize(at); break;
        default: s.insert(at, s.substr(at, 1 + rng.below(40))); break;
        }
    }
}

bool within(std::string_view v, const char* begin, const char* end) {
    return v.data() == nullptr || v.empty() || (v.data() >= begin && v.data() + v.size() <= end);
}

// One round: a head and a chunked body, each parsed at the end of the guarded memory and at its start.
void fuzz_round(void* context) {
    FuzzState& f = *static_cast<FuzzState*>(context);
    const detail::Limits limits{200, 1000, 16};
    ++f.rounds;

    f.input = kSeedHeads[f.rng.below(count_of(kSeedHeads))];
    mutate(f.rng, f.input);
    for (int place = 0; place < 2; ++place) {
        const uint32_t size = static_cast<uint32_t>(f.input.size());
        char* const data = place == 0 ? f.guard.at_end(size) : f.guard.at_start();
        std::memcpy(data, f.input.data(), size);
        // found in one go and found byte by byte must agree
        detail::HeadScan whole;
        const int at_once = detail::find_head_end(data, size, limits, whole);
        detail::HeadScan steps;
        int stepwise = 0;
        for (uint32_t n = 1; n <= size && stepwise == 0; ++n) stepwise = detail::find_head_end(data, n, limits, steps);
        if (at_once > 0 && stepwise != at_once) f.invariant_broken = true;
        if (at_once < 0 && stepwise >= 0) f.invariant_broken = true;
        // parse what was found, and also the raw bytes whether or not they are a head
        for (int raw = 0; raw < 2; ++raw) {
            if (raw == 0 && at_once <= 0) continue;
            const uint32_t length = raw == 0 ? static_cast<uint32_t>(at_once) : size;
            char* const head_data = place == 0 ? f.guard.at_end(length) : f.guard.at_start();
            std::memmove(head_data, data, length);
            Request req;
            detail::Head head;
            const int status = detail::parse_head(head_data, length, limits, req, f.headers, head);
            if (status == 0) {
                ++f.heads_ok;
                const char* const b = head_data;
                const char* const e = head_data + length;
                if (head.count > limits.max_headers || req.path.empty() || !within(req.target, b, e) ||
                    !within(req.query, b, e) || (req.path != "/" && !within(req.path, b, e)))
                    f.invariant_broken = true;
                for (uint32_t i = 0; i < head.count; ++i)
                    if (!within(f.headers[i].name, b, e) || !within(f.headers[i].value, b, e)) f.invariant_broken = true;
            } else {
                ++f.heads_refused;
                if (status != 400 && status != 417 && status != 431 && status != 501 && status != 505)
                    f.invariant_broken = true;
            }
            std::memcpy(data, f.input.data(), size);  // parse_head wrote lower case into it, or it was moved over
        }
    }

    f.input = kSeedBodies[f.rng.below(count_of(kSeedBodies))];
    mutate(f.rng, f.input);
    for (int place = 0; place < 2; ++place) {
        const size_t size = f.input.size();
        char* const data = place == 0 ? f.guard.at_end(size) : f.guard.at_start();
        std::memcpy(data, f.input.data(), size);
        detail::ChunkDecoder decoder;
        const char* p = data;
        const char* const end = data + size;
        for (;;) {
            // feed it in pieces of random length
            const char* const upto = p + f.rng.below(static_cast<uint32_t>(end - p) + 1);
            const detail::Chunk c = decoder.next(p, upto);
            if (p > upto) f.invariant_broken = true;
            if (c == detail::Chunk::kDone) {
                ++f.chunked_ok;
                break;
            }
            if (c == detail::Chunk::kBad) {
                ++f.chunked_bad;
                break;
            }
            if (c == detail::Chunk::kData) {
                if (decoder.remaining == 0) f.invariant_broken = true;
                const uint64_t take = std::min<uint64_t>(decoder.remaining, static_cast<uint64_t>(upto - p));
                p += take;
                decoder.remaining -= take;
            }
            if (p == end && upto == end && (c != detail::Chunk::kData || decoder.remaining != 0)) break;  // wants more
        }
    }
}

// Runs a step and reports an access violation instead of dying of it.
#ifdef _WIN32
bool survives(void (*step)(void*), void* context) {
    __try {
        step(context);
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}
#else
// On Linux an access outside the mapped pages is the signal SIGSEGV (SIGBUS in some cases), delivered to the thread
// that did it: its handler jumps back to where the step was started. A fault of any other thread, or of this one
// outside a step, is not ours: for it the signal gets its usual effect back, and the access, tried again, ends
// the process.
thread_local sigjmp_buf t_step_start;
thread_local volatile bool t_in_step = false;

void on_fault(int signal_number) {
    if (t_in_step) siglongjmp(t_step_start, 1);
    signal(signal_number, SIG_DFL);
}

bool survives(void (*step)(void*), void* context) {
    static const bool installed = [] {
        struct sigaction action {};
        action.sa_handler = on_fault;
        action.sa_flags = SA_NODEFER;  // the jump leaves the handler without returning: the signal must stay open
        sigemptyset(&action.sa_mask);
        return sigaction(SIGSEGV, &action, nullptr) == 0 && sigaction(SIGBUS, &action, nullptr) == 0;
    }();
    if (!installed) return false;
    if (sigsetjmp(t_step_start, 0) != 0) {  // 0: the signal mask is not saved, which would be a system call per step
        t_in_step = false;
        return false;
    }
    t_in_step = true;
    step(context);
    t_in_step = false;
    return true;
}
#endif

std::string encode_chunked(t::Rng& rng, std::string_view payload, bool extras) {
    std::string out;
    while (!payload.empty()) {
        const size_t n = 1 + rng.below(static_cast<uint32_t>(std::min<size_t>(payload.size(), 3000)));
        char size_line[40];
        const int len = rng.below(2) != 0 ? std::snprintf(size_line, sizeof size_line, "%zx", n)
                                          : std::snprintf(size_line, sizeof size_line, "%zX", n);
        out.append(size_line, static_cast<size_t>(len));
        if (extras && rng.below(4) == 0) out += ";name=value";
        out += "\r\n";
        out.append(payload.substr(0, n));
        out += "\r\n";
        payload.remove_prefix(n);
    }
    out += "0\r\n";
    if (extras && rng.below(2) == 0) out += "X-Checksum: 1234\r\nX-More: yes\r\n";
    out += "\r\n";
    return out;
}

void test_parser(Out& out) {
    using namespace fp4::net::detail;
    const Limits limits{8192, 32768, 100};
    std::vector<Header> headers(limits.max_headers);

    // a head as an agent sends it
    const std::string agent =
        "POST /v1/chat/completions?stream=true&x=a%20b HTTP/1.1\r\nHost: localhost:8085\r\n"
        "User-Agent: opencode/1.0\r\nAccept: text/event-stream\r\nContent-Type: application/json\r\n"
        "CONTENT-LENGTH: 1234\r\nAuthorization: Bearer secret\r\nConnection: keep-alive, Close\r\n"
        "Expect: 100-Continue\r\nX-Empty:\r\nX-Blanks:  \t a b \t \r\nAccept-Encoding: gzip, deflate, br\r\n\r\n";
    {
        std::string h = agent;
        HeadScan scan;
        const int n = find_head_end(h.data(), static_cast<uint32_t>(h.size()), limits, scan);
        CHECK_EQ(n, static_cast<int>(h.size()));
        HeadScan slow;
        int found = 0;
        uint32_t fed = 0;
        while (found == 0 && fed < h.size()) found = find_head_end(h.data(), ++fed, limits, slow);
        CHECK_EQ(found, n);                              // byte by byte: the same answer,
        CHECK_EQ(fed, static_cast<uint32_t>(h.size()));  // and not before the last byte
        Request req;
        Head head;
        CHECK_EQ(parse_head(h.data(), static_cast<uint32_t>(n), limits, req, headers.data(), head), 0);
        req.headers = std::span<const Header>(headers.data(), head.count);
        CHECK(req.method == Method::kPost);
        CHECK_EQ(req.http_minor, 1);
        CHECK_EQ(req.target, "/v1/chat/completions?stream=true&x=a%20b");
        CHECK_EQ(req.path, "/v1/chat/completions");
        CHECK_EQ(req.query, "stream=true&x=a%20b");
        CHECK_EQ(req.query_value("stream"), "true");
        CHECK_EQ(req.query_value("x"), "a%20b");
        CHECK(req.query_value("y").data() == nullptr);
        CHECK_EQ(head.count, 11u);
        CHECK_EQ(head.content_length, 1234ull);
        CHECK(head.close && head.expect_continue && !head.chunked);
        CHECK_EQ(head.authorization, "Bearer secret");
        CHECK_EQ(req.header("content-type"), "application/json");
        CHECK_EQ(req.header("Content-Length"), "1234");
        CHECK_EQ(req.header("X-BLANKS"), "a b");
        CHECK(req.header("x-empty").data() != nullptr && req.header("x-empty").empty());
        CHECK(req.header("x-missing").data() == nullptr);
        CHECK_EQ(headers[0].name, "host");  // names are stored in lower case
    }

    // limits
    {
        const Limits tight{64, 256, 4};
        HeadScan a;
        const std::string long_line = "GET /" + std::string(100, 'a');
        CHECK_EQ(find_head_end(long_line.data(), static_cast<uint32_t>(long_line.size()), tight, a), -414);
        HeadScan b;
        const std::string many = "GET / HTTP/1.1\r\n" + std::string(300, 'h');
        CHECK_EQ(find_head_end(many.data(), static_cast<uint32_t>(many.size()), tight, b), -431);
        HeadScan c;
        const std::string bare = "GET / HTTP/1.1\nHost: t\n\n";
        CHECK_EQ(find_head_end(bare.data(), static_cast<uint32_t>(bare.size()), tight, c), -400);
        HeadScan d;
        const std::string tls("\x16\x03\x01\x02\x00\x01\x00\x01\xfc\x03\x03", 11);
        CHECK_EQ(find_head_end(tls.data(), 1, tight, d), -400);  // not a method: refused at the first byte
        std::string five = "GET / HTTP/1.1\r\nHost: t\r\nA: 1\r\nB: 2\r\nC: 3\r\nD: 4\r\n\r\n";
        Request req;
        Head head;
        CHECK_EQ(parse_head(five.data(), static_cast<uint32_t>(five.size()), tight, req, headers.data(), head), 431);
    }

    // chunk framing: 3000 random bodies, cut into random chunks, fed in random pieces, must come out unchanged
    {
        t::Rng rng(7);
        int wrong = 0;
        for (int round = 0; round < 3000; ++round) {
            std::string payload(rng.below(5000), '\0');
            for (char& c : payload) c = static_cast<char>(rng.next());
            const std::string wire = encode_chunked(rng, payload, true) + "NEXT";
            ChunkDecoder decoder;
            std::string decoded;
            const char* p = wire.data();
            const char* const end = wire.data() + wire.size();
            Chunk c = Chunk::kMore;
            while (c != Chunk::kDone && c != Chunk::kBad && p < end) {
                const char* const upto = p + 1 + rng.below(static_cast<uint32_t>(std::min<ptrdiff_t>(end - p, 700)));
                while (p < upto) {
                    c = decoder.next(p, upto);
                    if (c != Chunk::kData) break;
                    const size_t take =
                        static_cast<size_t>(std::min<uint64_t>(decoder.remaining, static_cast<uint64_t>(upto - p)));
                    decoded.append(p, take);
                    p += take;
                    decoder.remaining -= take;
                }
            }
            if (c != Chunk::kDone || decoded != payload || std::string_view(p, static_cast<size_t>(end - p)) != "NEXT")
                ++wrong;
        }
        CHECK_EQ(wrong, 0);
        const char* const bad[] = {"Z\r\n", "\r\n", "5\rhello", "5\r\nhelloXX", "5 \r\nhello\r\n", "11111111111111111\r\n",
                                   "5\nhello\n0\n\n", "0\r\nBad\x01Trailer: x\r\n\r\n", "-5\r\nhello\r\n", "0x5\r\nhello\r\n"};
        for (const char* text : bad) {
            ChunkDecoder decoder;
            const char* p = text;
            const char* const end = text + std::strlen(text);
            Chunk c = decoder.next(p, end);
            if (c == Chunk::kData) {
                p += std::min<size_t>(static_cast<size_t>(decoder.remaining), static_cast<size_t>(end - p));
                decoder.remaining = 0;
                c = decoder.next(p, end);
            }
            if (!CHECK(c == Chunk::kBad)) std::printf("      accepted: %s\n", t::show(text).c_str());
        }
        const std::string zeros = std::string(300, '0') + "5\r\nhello\r\n0\r\n\r\n";  // leading zeros are bounded
        ChunkDecoder decoder;
        const char* p = zeros.data();
        CHECK(decoder.next(p, zeros.data() + zeros.size()) == Chunk::kBad);
    }

    // percent-decoding
    {
        const auto decode = [](std::string s, bool plus) {
            s.resize(percent_decode(s.data(), s.size(), plus));
            return s;
        };
        CHECK_EQ(decode("a%20b%2Fc%2fd", false), "a b/c/d");
        CHECK_EQ(decode("100%", false), "100%");
        CHECK_EQ(decode("%zz%4", false), "%zz%4");
        CHECK_EQ(decode("a+b", true), "a b");
        CHECK_EQ(decode("a+b", false), "a+b");
        CHECK_EQ(decode("%00x", false), std::string("\0x", 2));
    }

    // arbitrary bytes, with inaccessible pages on both sides of them
    {
        FuzzState fuzz;
        const int64_t t0 = ticks();
        bool alive = true;
        while (alive && ms_since(t0) < 1500) {
            for (int i = 0; i < 2000 && alive; ++i) alive = survives(fuzz_round, &fuzz);
        }
        if (!CHECK(alive)) std::printf("      access violation on input %s\n", t::show(fuzz.input).c_str());
        CHECK(!fuzz.invariant_broken);
        CHECK(fuzz.heads_ok > 1000 && fuzz.heads_refused > 1000 && fuzz.chunked_ok > 1000 && fuzz.chunked_bad > 1000);
        out.line("fuzz: %llu mutated heads and chunked bodies in %.1f s, each placed against an inaccessible page on",
                 static_cast<unsigned long long>(fuzz.rounds), ms_since(t0) / 1000);
        out.line("either side: no access outside the input; heads: %llu accepted, %llu refused; chunked bodies: %llu",
                 static_cast<unsigned long long>(fuzz.heads_ok), static_cast<unsigned long long>(fuzz.heads_refused),
                 static_cast<unsigned long long>(fuzz.chunked_ok));
        out.line("accepted, %llu refused; finding a head in one piece and byte by byte agreed every time",
                 static_cast<unsigned long long>(fuzz.chunked_bad));
    }

    // what a head costs
    {
        std::string work(agent.size(), '\0');
        const int rounds = 200000;
        uint32_t fields = 0;
        const int64_t t0 = ticks();
        for (int i = 0; i < rounds; ++i) {
            std::memcpy(work.data(), agent.data(), agent.size());
            HeadScan scan;
            const int n = find_head_end(work.data(), static_cast<uint32_t>(work.size()), limits, scan);
            Request req;
            Head head;
            parse_head(work.data(), static_cast<uint32_t>(n), limits, req, headers.data(), head);
            fields += head.count;
        }
        const double ns = us_between(t0, ticks()) * 1000.0 / rounds;
        CHECK_EQ(fields, 11u * static_cast<uint32_t>(rounds));
        out.line("a %zu-byte head with 11 fields is found and parsed in %.0f ns (%.2f GB/s)", agent.size(), ns,
                 static_cast<double>(agent.size()) / ns);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Requests and responses

void test_basic(Out& out) {
    Client c;
    if (!CHECK(c.open(g_port))) return;
    Reply r;

    CHECK(exchange(c, GET("/hello"), r));
    CHECK_EQ(r.status, 200);
    CHECK_EQ(r.body, "hello");
    CHECK_EQ(r.header("content-type"), "text/plain");
    CHECK_EQ(r.header("content-length"), "5");
    CHECK_EQ(r.headers.size(), size_t{2});  // nothing else: no CORS, no Connection, no Server

    CHECK(exchange(c, POST("/echo", "{\"a\":1}", "Content-Type: application/json\r\n"), r));
    CHECK_EQ(r.status, 200);
    CHECK_EQ(r.body, "{\"a\":1}");
    CHECK_EQ(r.header("content-type"), "application/json");
    CHECK_EQ(r.header("x-body-bytes"), "7");

    // HEAD: the fields of GET, no body, and the connection stays in step
    CHECK(exchange(c, "HEAD /hello HTTP/1.1\r\nHost: t\r\n\r\n", r, true));
    CHECK_EQ(r.status, 200);
    CHECK_EQ(r.header("content-length"), "5");
    CHECK(exchange(c, GET("/hello"), r));
    CHECK_EQ(r.body, "hello");

    // OPTIONS is answered from the routes
    CHECK(exchange(c, "OPTIONS /echo HTTP/1.1\r\nHost: t\r\n\r\n", r));
    CHECK_EQ(r.status, 204);
    CHECK_EQ(r.header("allow"), "POST, OPTIONS");
    CHECK(!r.has("content-length") && !r.has("access-control-allow-origin"));
    CHECK(exchange(c, "OPTIONS /hello HTTP/1.1\r\nHost: t\r\n\r\n", r));
    CHECK_EQ(r.header("allow"), "GET, HEAD, OPTIONS");
    CHECK(exchange(c, "OPTIONS * HTTP/1.1\r\nHost: t\r\n\r\n", r));
    CHECK_EQ(r.status, 204);
    CHECK_EQ(r.header("allow"), "GET, HEAD, POST, DELETE, OPTIONS");

    // unknown path, known path with the wrong method
    CHECK(exchange(c, GET("/nope"), r));
    CHECK_EQ(r.status, 404);
    CHECK_EQ(r.header("content-type"), "application/json");
    CHECK_EQ(r.body, "{\"error\":{\"message\":\"Not Found\",\"code\":404}}");
    CHECK(exchange(c, "DELETE /hello HTTP/1.1\r\nHost: t\r\n\r\n", r));
    CHECK_EQ(r.status, 405);
    CHECK_EQ(r.header("allow"), "GET, HEAD, OPTIONS");
    CHECK(exchange(c, GET("/echo"), r));
    CHECK_EQ(r.status, 405);
    CHECK_EQ(r.header("allow"), "POST, OPTIONS");

    // what a handler is told
    CHECK(exchange(c,
                   "GET /info?a=1&b=two%20words&flag&e= HTTP/1.1\r\nhOsT: t\r\nX-Test:   padded value \t\r\n"
                   "X-Empty:\r\nX-Dup: 1\r\nX-Dup: 2\r\n\r\n",
                   r));
    CHECK_EQ(r.body, "method=0\nminor=1\ntarget=/info?a=1&b=two%20words&flag&e=\npath=/info\n"
                     "query=a=1&b=two%20words&flag&e=\nfields=5\nhost=t\nx-test=padded value\nx-empty=[]\n"
                     "x-none=<none>\nx-dup=1\na=1\nb=two words\nflag=[]\ne=[]\nzz=<none>\nbody=0\n");
    CHECK(r.header("x-remote").rfind("127.0.0.1:", 0) == 0);

    // routes: the exact path first, then the longest prefix
    CHECK(exchange(c, GET("/v1/models"), r));
    CHECK_EQ(r.body, "list");
    CHECK(exchange(c, GET("/v1/models/qwen4"), r));
    CHECK_EQ(r.body, "model qwen4");
    CHECK(exchange(c, GET("/v1/props"), r));
    CHECK_EQ(r.body, "v1 /v1/props");
    CHECK(exchange(c, "DELETE /v1/models/qwen4 HTTP/1.1\r\nHost: t\r\n\r\n", r));
    CHECK_EQ(r.status, 204);
    CHECK(!r.has("content-length"));

    // handlers that misbehave
    CHECK(exchange(c, GET("/none"), r));
    CHECK_EQ(r.status, 500);
    CHECK(r.body.find("the handler sent no response") != std::string::npos);
    CHECK(exchange(c, GET("/throw"), r));
    CHECK_EQ(r.status, 500);
    CHECK(r.body.find("the handler threw") != std::string::npos);

    // the body: contiguous, aligned, writable, zeros behind it
    CHECK(exchange(c, POST("/inplace", "hello json 123"), r));
    CHECK_EQ(r.body, "HELLO JSON 123");
    CHECK_EQ(r.header("x-padding"), "zero");
    CHECK_EQ(r.header("x-aligned"), "yes");
    CHECK(exchange(c, POST("/inplace", ""), r));
    CHECK_EQ(r.status, 200);
    CHECK_EQ(r.body, "");
    CHECK_EQ(r.header("x-padding"), "zero");

    // fields a handler adds; what it may not add
    CHECK(exchange(c, GET("/fields"), r));
    CHECK_EQ(r.status, 201);
    CHECK_EQ(r.body, "100001");
    CHECK_EQ(r.header("x-one"), "1");
    CHECK(r.has("x-two") && !r.has("injected") && !r.has("x-split") && !r.has("x-late"));
    CHECK_EQ(r.header("content-length"), "6");

    // absolute form of the target, empty lines before a request
    CHECK(exchange(c, "GET http://t/hello?x=1 HTTP/1.1\r\nHost: t\r\n\r\n", r));
    CHECK_EQ(r.body, "hello");
    CHECK(exchange(c, "\r\n\r\nGET /hello HTTP/1.1\r\nHost: t\r\n\r\n", r));
    CHECK_EQ(r.body, "hello");

    // Connection: close
    CHECK(exchange(c, GET("/hello", "Connection: close\r\n"), r));
    CHECK_EQ(r.status, 200);
    CHECK_EQ(r.header("connection"), "close");
    CHECK(c.closed_within(3000));

    // HTTP/1.0: answered and closed
    bool closed = false;
    r = once(g_port, "GET /hello HTTP/1.0\r\n\r\n", &closed);
    CHECK_EQ(r.status, 200);
    CHECK_EQ(r.body, "hello");
    CHECK_EQ(r.header("connection"), "close");
    CHECK(closed);

    // a client that closes its sending side right after the request still gets its answer
    r = once(g_port, GET("/hello"), &closed, true);
    CHECK_EQ(r.status, 200);
    CHECK_EQ(r.body, "hello");
    CHECK(closed);
    out.line("GET, POST, HEAD, OPTIONS, 404, 405 with Allow, query and header lookup, routes by path and prefix,");
    out.line("handlers that send nothing or throw (500), body in place with zero padding, added fields, HTTP/1.0");
}

void test_keepalive(Out& out) {
    const Stats before = g_main->stats();
    Client c;
    if (!CHECK(c.open(g_port))) return;
    Reply r;
    const std::string request = GET("/hello");
    for (int i = 0; i < 200; ++i) exchange(c, request, r);
    std::vector<double> times;
    int good = 0;
    for (int i = 0; i < 3000; ++i) {
        const int64_t t0 = ticks();
        const bool ok = exchange(c, request, r);
        times.push_back(us_between(t0, ticks()));
        good += ok && r.status == 200 && r.body == "hello";
    }
    CHECK_EQ(good, 3000);
    c.close();
    const Stats after = g_main->stats();
    CHECK_EQ(after.accepted - before.accepted, 1ull);
    CHECK_EQ(after.requests - before.requests, 3200ull);
    const t::Dist kept = t::dist(times);

    times.clear();
    good = 0;
    for (int i = 0; i < 400; ++i) {
        const int64_t t0 = ticks();
        Client fresh;
        const bool ok = fresh.open(g_port) && exchange(fresh, request, r);
        fresh.close();
        times.push_back(us_between(t0, ticks()));
        good += ok && r.status == 200;
    }
    CHECK_EQ(good, 400);
    const t::Dist opened = t::dist(times);
    out.line("3000 requests on one connection: median %.1f us each, p99 %.1f us, worst %.1f us", kept.median, kept.p99,
             kept.worst);
    out.line("400 requests, each on a new connection (a new thread): median %.1f us, p99 %.1f us, worst %.1f us",
             opened.median, opened.p99, opened.worst);
}

// Sends a 64 MiB body to a path and returns the milliseconds until the answer is there.
double upload(Client& c, const char* path, std::string_view body, Reply& r) {
    const int64_t t0 = ticks();
    CHECK(c.send("POST " + std::string(path) + " HTTP/1.1\r\nHost: t\r\nContent-Length: " + std::to_string(body.size()) +
                 "\r\n\r\n"));
    CHECK(c.send(body));
    CHECK(c.reply(r));
    return ms_since(t0);
}

void test_big(Out& out) {
    const size_t n = g_blob.size();
    const std::string_view blob(g_blob.data(), n);
    const std::string size_text = std::to_string(n);
    const double mib = static_cast<double>(n) / (1 << 20);
    Config cfg;
    cfg.keep_body_ms = 300;  // 2 s by default: too long to wait for here
    const auto server = start(cfg);
    Client c;
    if (!CHECK(c.open(server->port(), false, 30000))) return;
    Reply r;

    // 64 MiB up: every byte must arrive (the handler hashes them). For the first large body on a connection the
    // memory is committed as the bytes come in.
    const double first_ms = upload(c, "/hash", blob, r);
    CHECK_EQ(r.status, 200);
    CHECK_EQ(r.body, hash_text(g_blob.data(), n));
    int64_t t0 = ticks();
    const uint64_t h = t::hash_bytes(g_blob.data(), n);
    const double hash_ms = ms_since(t0);
    CHECK(h != 0);
    // again, to a handler that only looks at the size: the memory is still there, this is the transport alone
    const double kept_ms = upload(c, "/size", blob, r);
    CHECK_EQ(r.body, size_text);
    const double kept2_ms = upload(c, "/size", blob, r);
    CHECK_EQ(r.body, size_text);

    // 64 MiB down, straight into a buffer
    std::vector<char> down(n);
    t0 = ticks();
    CHECK(c.send(GET("/big?n=" + size_text)));
    CHECK(c.head(r));
    CHECK_EQ(r.header("content-length"), size_text);
    size_t got = std::min(c.buf.size(), n);
    std::memcpy(down.data(), c.buf.data(), got);
    c.buf.clear();
    while (got < n) {
        const int m = recv(c.s, down.data() + got, static_cast<int>(std::min<size_t>(n - got, 1u << 20)), 0);
        if (m <= 0) break;
        got += static_cast<size_t>(m);
    }
    const double down_ms = ms_since(t0);
    CHECK_EQ(got, n);
    CHECK(t::hash_bytes(down.data(), n) == t::hash_bytes(g_blob.data(), n));

    // bodies of the sizes agents send
    const auto median_upload = [&](size_t bytes, int times) {
        std::vector<double> ms;
        for (int i = 0; i < times; ++i) ms.push_back(upload(c, "/size", blob.substr(0, bytes), r));
        CHECK_EQ(r.body, std::to_string(bytes));
        return t::dist(ms).median;
    };
    const double quarter_ms = median_upload(256u << 10, 200);
    const double eight_ms = median_upload(8u << 20, 20);

    // the connection idles: the memory of the large bodies goes back, and the next large body commits it anew
    const uint64_t held = t::committed_bytes();
    t::sleep_ms(800);
    const uint64_t left = t::committed_bytes();
    CHECK(held > left && held - left > (60ull << 20));
    const double fresh_ms = upload(c, "/size", blob, r);
    CHECK_EQ(r.body, size_text);
    const double eight_fresh_ms = [&] {
        t::sleep_ms(800);
        return upload(c, "/size", blob.substr(0, 8u << 20), r);
    }();
    // and the connection is still good for a small request
    CHECK(exchange(c, POST("/echo", "after"), r));
    CHECK_EQ(r.body, "after");

    out.line("64 MiB request body with Content-Length, first on its connection, hashed by the handler: arrived");
    out.line("unchanged in %.0f ms (the hash alone: %.0f ms); again, the handler reading only its size: %.0f ms =", first_ms,
             hash_ms, kept_ms);
    out.line("%.0f MiB/s, and %.0f ms = %.0f MiB/s", mib * 1000 / kept_ms, kept2_ms, mib * 1000 / kept2_ms);
    out.line("after 800 ms without a request (keep_body_ms 300) the connection had given back %.0f MiB; the next",
             static_cast<double>(held - left) / (1 << 20));
    out.line("64 MiB body, into newly committed memory: %.0f ms = %.0f MiB/s", fresh_ms, mib * 1000 / fresh_ms);
    out.line("256 KiB request body: median %.0f us = %.0f MiB/s; 8 MiB: median %.2f ms = %.0f MiB/s (into newly",
             quarter_ms * 1000, 0.25 * 1000 / quarter_ms, eight_ms, 8 * 1000 / eight_ms);
    out.line("committed memory: %.2f ms)", eight_fresh_ms);
    out.line("64 MiB response body: %.0f ms = %.0f MiB/s, arrived unchanged", down_ms, mib * 1000 / down_ms);
}

void test_chunked(Out& out) {
    Client c;
    if (!CHECK(c.open(g_port, false, 30000))) return;
    Reply r;
    CHECK(exchange(c, chunked_post("/echo", "5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n"), r));
    CHECK_EQ(r.status, 200);
    CHECK_EQ(r.body, "hello world");
    CHECK(exchange(c, chunked_post("/echo", "5;ext=1;other\r\nhello\r\n0\r\nX-Trailer: v\r\nX-More: w\r\n\r\n"), r));
    CHECK_EQ(r.body, "hello");
    CHECK(exchange(c, chunked_post("/echo", "0\r\n\r\n"), r));
    CHECK_EQ(r.status, 200);
    CHECK_EQ(r.body, "");
    CHECK(exchange(c, chunked_post("/echo", "A\r\n0123456789\r\na\r\nabcdefghij\r\n0005\r\nhello\r\n0\r\n\r\n"), r));
    CHECK_EQ(r.body, "0123456789abcdefghijhello");
    CHECK(exchange(c, chunked_post("/inplace", "3\r\nabc\r\n0\r\n\r\n"), r));
    CHECK_EQ(r.body, "ABC");
    CHECK_EQ(r.header("x-padding"), "zero");
    CHECK_EQ(r.header("x-aligned"), "yes");

    // one byte per send
    const std::string slow = chunked_post("/echo", "5\r\nhello\r\n6;x\r\n world\r\n0\r\nT: 1\r\n\r\n");
    for (const char ch : slow) c.send(std::string_view(&ch, 1));
    CHECK(c.reply(r));
    CHECK_EQ(r.body, "hello world");

    // a chunked request and the next request in the same send
    CHECK(c.send(chunked_post("/echo", "3\r\nabc\r\n0\r\n\r\n") + GET("/hello")));
    CHECK(c.reply(r));
    CHECK_EQ(r.body, "abc");
    CHECK(c.reply(r));
    CHECK_EQ(r.body, "hello");

    // 16 MiB in chunks of random sizes
    t::Rng rng(11);
    const size_t n = 16u << 20;
    std::string wire;
    wire.reserve(n + n / 64);
    for (size_t at = 0; at < n;) {
        const size_t len = std::min<size_t>(n - at, 1 + rng.below(100000));
        char size_line[24];
        const int digits = std::snprintf(size_line, sizeof size_line, "%zx\r\n", len);
        wire.append(size_line, static_cast<size_t>(digits));
        wire.append(g_blob.data() + at, len);
        wire += "\r\n";
        at += len;
    }
    wire += "0\r\n\r\n";
    const int64_t t0 = ticks();
    CHECK(c.send(chunked_post("/hash", "")));
    CHECK(c.send(wire));
    CHECK(c.reply(r));
    const double ms = ms_since(t0);
    CHECK_EQ(r.body, hash_text(g_blob.data(), n));
    CHECK(exchange(c, GET("/hello"), r));
    CHECK_EQ(r.body, "hello");
    out.line("chunked request bodies: extensions, trailers, hex in both cases, one byte per send, a pipelined");
    out.line("request behind one; 16 MiB in chunks of 1 to 100000 bytes, hashed by the handler: %.0f ms = %.0f MiB/s", ms,
             16000 / ms);
}

void test_pipelined(Out& out) {
    // twelve requests of different kinds as one piece of bytes
    const std::string batch = GET("/hello") + POST("/echo", "abc") + "HEAD /hello HTTP/1.1\r\nHost: t\r\n\r\n" + GET("/nope") +
                              chunked_post("/echo", "2\r\nxy\r\n0\r\n\r\n") + GET("/named") + POST("/inplace", "up") +
                              "OPTIONS /echo HTTP/1.1\r\nHost: t\r\n\r\n" + GET("/v1/models/a") + POST("/echo", "") +
                              GET("/none") + GET("/hello");
    const auto check_batch = [](Client& c) {
        Reply r;
        int ok = 0;
        ok += c.reply(r) && r.status == 200 && r.body == "hello";
        ok += c.reply(r) && r.status == 200 && r.body == "abc";
        ok += c.reply(r, true) && r.status == 200 && r.header("content-length") == "5";
        ok += c.reply(r) && r.status == 404;
        ok += c.reply(r) && r.status == 200 && r.body == "xy";
        ok += c.reply(r) && r.status == 200 && r.header("content-type") == "text/event-stream";
        ok += c.reply(r) && r.status == 200 && r.body == "UP";
        ok += c.reply(r) && r.status == 204;
        ok += c.reply(r) && r.status == 200 && r.body == "model a";
        ok += c.reply(r) && r.status == 200 && r.body.empty();
        ok += c.reply(r) && r.status == 500;
        ok += c.reply(r) && r.status == 200 && r.body == "hello";
        return ok;
    };
    {
        Client c;
        if (!CHECK(c.open(g_port))) return;
        CHECK(c.send(batch));
        CHECK_EQ(check_batch(c), 12);
    }
    {  // the same bytes in pieces of 1 to 40 bytes, with a pause now and then
        Client c;
        if (!CHECK(c.open(g_port))) return;
        t::Rng rng(3);
        std::thread sender([&] {
            for (size_t at = 0; at < batch.size();) {
                const size_t len = std::min<size_t>(batch.size() - at, 1 + rng.below(40));
                c.send(std::string_view(batch.data() + at, len));
                at += len;
                if (rng.below(8) == 0) t::sleep_us(1000);
            }
        });
        CHECK_EQ(check_batch(c), 12);
        sender.join();
    }
    double burst_ms = 0;
    {  // a thousand requests in one burst
        Client c;
        if (!CHECK(c.open(g_port))) return;
        std::string burst;
        for (int i = 0; i < 1000; ++i) burst += GET("/hello");
        const int64_t t0 = ticks();
        std::thread sender([&] { c.send(burst); });
        int ok = 0;
        Reply r;
        for (int i = 0; i < 1000; ++i) ok += c.reply(r) && r.status == 200 && r.body == "hello";
        burst_ms = ms_since(t0);
        sender.join();
        CHECK_EQ(ok, 1000);
    }
    {  // two requests, then the client closes its sending side: both are answered, then the server closes
        Client c;
        if (!CHECK(c.open(g_port))) return;
        CHECK(c.send(GET("/hello") + POST("/echo", "last")));
        c.half_close();
        Reply r;
        CHECK(c.reply(r) && r.body == "hello");
        CHECK(c.reply(r) && r.body == "last");
        CHECK(c.closed_within(3000));
    }
    {  // a request, then rubbish: the request is answered, the rubbish gets a 400 and the connection is closed
        Client c;
        if (!CHECK(c.open(g_port))) return;
        CHECK(c.send(GET("/hello") + "RUBBISH\r\n\r\n"));
        Reply r;
        CHECK(c.reply(r) && r.status == 200);
        CHECK(c.reply(r) && r.status == 400);
        CHECK_EQ(r.header("connection"), "close");
        CHECK(c.closed_within(3000));
    }
    out.line("12 mixed requests in one send, and in pieces of 1 to 40 bytes: answered in order; 1000 GETs in one");
    out.line("burst: %.1f ms (%.1f us per request); requests before a half-close and before rubbish are answered",
             burst_ms, burst_ms);
}

void test_expect(Out& out) {
    Client c;
    if (!CHECK(c.open(g_port))) return;
    Reply r;
    CHECK(exchange(c, GET("/hello"), r));  // so that the time below is not that of a new connection
    // the client waits for the go-ahead
    const int64_t t0 = ticks();
    CHECK(c.send("POST /echo HTTP/1.1\r\nHost: t\r\nContent-Length: 5\r\nExpect: 100-continue\r\n\r\n"));
    CHECK(c.head(r));
    const double go_us = us_between(t0, ticks());
    CHECK_EQ(r.status, 100);
    CHECK(r.headers.empty());
    CHECK(c.send("hello"));
    CHECK(c.reply(r));
    CHECK_EQ(r.status, 200);
    CHECK_EQ(r.body, "hello");
    // the same with a chunked body
    CHECK(c.send("POST /echo HTTP/1.1\r\nHost: t\r\nTransfer-Encoding: chunked\r\nexpect: 100-CONTINUE\r\n\r\n"));
    CHECK(c.head(r));
    CHECK_EQ(r.status, 100);
    CHECK(c.send("5\r\nhello\r\n0\r\n\r\n"));
    CHECK(c.reply(r));
    CHECK_EQ(r.body, "hello");
    // a client that does not wait: with or without the interim response, the answer must be right
    CHECK(c.send("POST /echo HTTP/1.1\r\nHost: t\r\nContent-Length: 5\r\nExpect: 100-continue\r\n\r\nhello"));
    CHECK(c.reply(r));
    if (r.status == 100) CHECK(c.reply(r));
    CHECK_EQ(r.status, 200);
    CHECK_EQ(r.body, "hello");
    CHECK(exchange(c, GET("/hello"), r));
    CHECK_EQ(r.body, "hello");

    // refused from the head alone: the final status comes instead of the go-ahead, and the connection is closed
    bool closed = false;
    r = once(g_port, "POST /echo HTTP/1.1\r\nHost: t\r\nContent-Length: 300000000\r\nExpect: 100-continue\r\n\r\n", &closed);
    CHECK_EQ(r.status, 413);
    CHECK_EQ(r.header("connection"), "close");
    CHECK(closed);
    r = once(g_port, "POST /nope HTTP/1.1\r\nHost: t\r\nContent-Length: 5\r\nExpect: 100-continue\r\n\r\n", &closed);
    CHECK_EQ(r.status, 404);
    CHECK(closed);
    r = once(g_port, "POST /echo HTTP/1.1\r\nHost: t\r\nContent-Length: 5\r\nExpect: 200-ok\r\n\r\nhello", &closed);
    CHECK_EQ(r.status, 417);
    CHECK(closed);
    // HTTP/1.0 cannot be sent an interim response: the expectation is ignored
    r = once(g_port, "POST /echo HTTP/1.0\r\nContent-Length: 5\r\nExpect: 100-continue\r\n\r\nhello", &closed);
    CHECK_EQ(r.status, 200);
    CHECK_EQ(r.body, "hello");
    out.line("Expect: 100-continue: go-ahead after %.0f us, then the body; with chunked; 413, 404 and 417 come", go_us);
    out.line("instead of the go-ahead and close the connection; ignored from HTTP/1.0");
}

void test_auth(Out& out) {
    Config cfg;
    cfg.api_key = "test-key-123";
    const auto server = start(cfg);
    const uint16_t port = server->port();
    bool closed = false;
    Reply r = once(port, GET("/hello"));
    CHECK_EQ(r.status, 401);
    CHECK_EQ(r.header("www-authenticate"), "Bearer");
    CHECK_EQ(r.body, "{\"error\":{\"message\":\"Unauthorized\",\"code\":401}}");
    CHECK_EQ(once(port, GET("/hello", "Authorization: Bearer wrong-key-12\r\n")).status, 401);
    CHECK_EQ(once(port, GET("/hello", "Authorization: Bearer test-key-1234\r\n")).status, 401);
    CHECK_EQ(once(port, GET("/hello", "Authorization: Bearer test-key-12\r\n")).status, 401);
    CHECK_EQ(once(port, GET("/hello", "Authorization: Basic dGVzdC1rZXktMTIz\r\n")).status, 401);
    CHECK_EQ(once(port, GET("/hello", "Authorization: test-key-123\r\n")).status, 401);
    CHECK_EQ(once(port, GET("/hello", "Authorization: Bearer\r\n")).status, 401);
    CHECK_EQ(once(port, GET("/hello", "X-Api-Key: test-key-123\r\n")).status, 401);
    CHECK_EQ(once(port, GET("/nope")).status, 401);  // no hint which paths exist
    CHECK_EQ(once(port, "OPTIONS /hello HTTP/1.1\r\nHost: t\r\n\r\n").status, 401);
    r = once(port, GET("/hello", "Authorization: Bearer test-key-123\r\n"));
    CHECK_EQ(r.status, 200);
    CHECK_EQ(r.body, "hello");
    CHECK_EQ(once(port, GET("/hello", "authorization: bearer   test-key-123  \r\n")).status, 200);
    CHECK_EQ(once(port, GET("/nope", "Authorization: Bearer test-key-123\r\n")).status, 404);
    // a body is not read from a client without the key
    r = once(port, "POST /echo HTTP/1.1\r\nHost: t\r\nContent-Length: 200000000\r\n\r\n", &closed);
    CHECK_EQ(r.status, 401);
    CHECK(closed);
    // on one connection: refused, then accepted
    Client c;
    if (CHECK(c.open(port))) {
        CHECK(exchange(c, GET("/hello"), r));
        CHECK_EQ(r.status, 401);
        CHECK(exchange(c, GET("/hello", "Authorization: Bearer test-key-123\r\n"), r));
        CHECK_EQ(r.status, 200);
    }
    out.line("with an API key: 401 and WWW-Authenticate without it, with a wrong, shorter or longer one, with another");
    out.line("scheme, also for unknown paths and OPTIONS; 200 with it; a body is not read without it");
}

void test_config(Out& out) {
    // lines for every response, as a server that wants CORS would set them
    Config cfg;
    cfg.extra_headers = "Access-Control-Allow-Origin: *\r\nX-Served-By: fp4\r\n";
    const auto server = start(cfg);
    const uint16_t port = server->port();
    Reply r = once(port, GET("/hello"));
    CHECK_EQ(r.header("access-control-allow-origin"), "*");
    CHECK_EQ(r.header("x-served-by"), "fp4");
    r = once(port, GET("/nope"));
    CHECK_EQ(r.status, 404);
    CHECK_EQ(r.header("access-control-allow-origin"), "*");
    r = once(port, "OPTIONS /echo HTTP/1.1\r\nHost: t\r\n\r\n");
    CHECK_EQ(r.status, 204);
    CHECK_EQ(r.header("access-control-allow-origin"), "*");
    r = once(port, GET("/named"));
    CHECK_EQ(r.header("content-type"), "text/event-stream");
    CHECK_EQ(r.header("access-control-allow-origin"), "*");

    // start() refuses settings that would break the responses
    int refused = 0;
    const char* const bad_lines[] = {"NoColon\r\n", "Name: value", "Na me: v\r\n", "A: b\r\n\r\n", "X: a\nInjected: b\r\n"};
    for (const char* bad : bad_lines) {
        Config c2;
        c2.port = 0;
        c2.extra_headers = bad;
        Server s(c2);
        refused += !s.start() && std::strlen(s.error()) > 10;
    }
    CHECK_EQ(refused, 5);
    {
        Config c2;
        c2.port = 0;
        c2.api_key = "line\nbreak";
        Server s(c2);
        CHECK(!s.start());
    }
    // start() twice, routes after start()
    CHECK(!server->start());
    server->route(Method::kGet, "/late", h_hello);
    CHECK_EQ(once(port, GET("/late")).status, 404);
    CHECK_EQ(once(port, GET("/hello")).status, 200);

    // small limits, as configured
    Config tight;
    tight.max_request_line = 100;
    tight.max_header_bytes = 300;
    tight.max_headers = 3;
    const auto small_server = start(tight);
    const uint16_t p2 = small_server->port();
    CHECK_EQ(once(p2, GET("/hello")).status, 200);
    CHECK_EQ(once(p2, GET("/hello?" + std::string(90, 'q'))).status, 414);
    CHECK_EQ(once(p2, GET("/hello", "A: 1\r\nB: 2\r\n")).status, 200);
    CHECK_EQ(once(p2, GET("/hello", "A: 1\r\nB: 2\r\nC: 3\r\n")).status, 431);
    CHECK_EQ(once(p2, GET("/hello", "A: " + std::string(280, 'v') + "\r\n")).status, 431);
    out.line("extra_headers appear on every response (also 404, OPTIONS, streams); start() refuses malformed");
    out.line("extra_headers and API keys; a second start() and late routes are ignored; configured limits hold");
}

// ---------------------------------------------------------------------------------------------------------------
// Streams

struct StreamResult {
    Reply head;
    std::vector<int64_t> t_recv;  // per event, by its number: when the recv that completed it returned
    int events = 0;
    int recvs = 0;
    int partial = 0;         // recvs that ended in the middle of a chunk
    int most_per_recv = 0;
    bool ordered = true;
    bool ended = false;      // the final chunk came
    bool done_event = false;
};

// Reads a /events stream to its end. With spin, the client does not sleep in recv but asks without pause, which
// takes the wake-up of the client's thread out of the measured delay.
bool read_stream(Client& c, int n, StreamResult& res, bool spin = false) {
    res.t_recv.assign(static_cast<size_t>(n), 0);
    if (!c.head(res.head)) return false;
    std::string raw = std::move(c.buf);
    c.buf.clear();
    std::string text;
    int64_t at = ticks();
    const int64_t give_up = at + t::ticks_from_us(15'000'000);
#ifdef _WIN32
    u_long mode = spin ? 1 : 0;
    ioctlsocket(c.s, FIONBIO, &mode);
#endif
    bool ok = true;
    char chunk[65536];
    for (;;) {
        for (;;) {  // whole chunks become event text
            const size_t eol = raw.find("\r\n");
            if (eol == std::string::npos) break;
            const size_t len = static_cast<size_t>(std::strtoull(raw.c_str(), nullptr, 16));
            if (raw.size() < eol + 2 + len + 2) break;
            if (len == 0) {
                res.ended = true;
                c.buf.assign(raw, eol + 4, std::string::npos);  // the next response may have come in the same read
                raw.clear();
                break;
            }
            text.append(raw, eol + 2, len);
            raw.erase(0, eol + 2 + len + 2);
        }
        int now = 0;
        for (size_t e; (e = text.find("\n\n")) != std::string::npos;) {
            const std::string_view ev(text.data(), e);
            if (ev == "data: [DONE]") {
                res.done_event = true;
            } else if (ev.rfind("data: {\"seq\":", 0) == 0) {
                const int seq = std::atoi(ev.data() + 13) - 1000000;
                if (seq != res.events) res.ordered = false;
                if (seq >= 0 && seq < n) res.t_recv[static_cast<size_t>(seq)] = at;
                ++res.events;
            } else {
                res.ordered = false;
            }
            text.erase(0, e + 2);
            ++now;
        }
        res.most_per_recv = std::max(res.most_per_recv, now);
        if (res.ended) break;
        if (!raw.empty()) ++res.partial;
        int got;
        for (;;) {
#ifdef _WIN32
            got = recv(c.s, chunk, sizeof chunk, 0);
            at = ticks();
            if (got >= 0 || !spin || WSAGetLastError() != WSAEWOULDBLOCK || at > give_up) break;
            YieldProcessor();
#else
            // no mode of the socket to switch: each call says whether it may wait
            got = static_cast<int>(recv(c.s, chunk, sizeof chunk, spin ? MSG_DONTWAIT : 0));
            at = ticks();
            if (got >= 0 || !spin || errno != EAGAIN || at > give_up) break;
            fp4::sys::cpu_pause();
#endif
        }
        if (got <= 0) {
            ok = false;
            break;
        }
        ++res.recvs;
        raw.append(chunk, static_cast<size_t>(got));
    }
#ifdef _WIN32
    mode = 0;
    ioctlsocket(c.s, FIONBIO, &mode);
#endif
    return ok;
}

struct Latency {
    t::Dist delay;  // handler's write to client's read
    t::Dist cost;   // the event() call itself
    StreamResult res;
    bool ok = false;
};

Latency timed_stream(uint16_t port, int n, int gap_us, bool spin_handler, bool spin_client) {
    Latency l;
    auto run = std::make_unique<StreamRun>();
    run->t_send.assign(static_cast<size_t>(n), 0);
    run->t_done.assign(static_cast<size_t>(n), 0);
    g_run.store(run.get());
    Client c;
    if (CHECK(c.open(port, false, 15000))) {
        c.send(GET("/events?n=" + std::to_string(n) + "&gap=" + std::to_string(gap_us) + "&spin=" +
                   (spin_handler ? "1" : "0")));
        const bool read = read_stream(c, n, l.res, spin_client);
        CHECK(read);
    }
    const bool finished = wait_for([&] { return run->finished.load(); }, 15000);
    g_run.store(nullptr);
    if (!CHECK(finished)) {
        (void)run.release();  // the handler may still write to it
        return l;
    }
    CHECK_EQ(l.res.events, n);
    CHECK(l.res.ordered && l.res.ended && l.res.done_event);
    CHECK_EQ(run->false_cancels.load(), 0);  // cancelled() never fired while the client was reading
    std::vector<double> delay, cost;
    for (size_t i = 0; i < static_cast<size_t>(n); ++i) {
        if (l.res.t_recv[i] == 0) continue;
        delay.push_back(us_between(run->t_send[i], l.res.t_recv[i]));
        cost.push_back(us_between(run->t_send[i], run->t_done[i]));
    }
    l.delay = t::dist(delay);
    l.cost = t::dist(cost);
    l.ok = l.res.events == n;
    return l;
}

void print_latency(Out& out, const char* what, const Latency& l) {
    out.line("%s", what);
    out.line("  write to read: median %.1f us, p99 %.1f us, worst %.1f us; event() itself: median %.1f, p99 %.1f, worst %.1f us",
             l.delay.median, l.delay.p99, l.delay.worst, l.cost.median, l.cost.p99, l.cost.worst);
}

void test_stream(Out& out) {
    Client c;
    if (!CHECK(c.open(g_port))) return;
    Reply r;

    // the head of an event stream, and its content
    CHECK(exchange(c, GET("/named"), r));
    CHECK_EQ(r.status, 200);
    CHECK_EQ(r.header("content-type"), "text/event-stream");
    CHECK_EQ(r.header("cache-control"), "no-cache");
    CHECK_EQ(r.header("transfer-encoding"), "chunked");
    CHECK(!r.has("content-length") && !r.has("connection"));
    CHECK_EQ(r.body, "event: message_start\ndata: {\"a\":1}\n\n"
                     "data: two\ndata: lines\n\n"
                     "event: x\ndata: cr\ndata: lf\ndata: end\n\n"
                     "data: \n\n");
    // chunks, an empty write, one longer than a send slice
    CHECK(exchange(c, GET("/chunks"), r));
    CHECK_EQ(r.body.size(), size_t{6 + 5 + (3u << 20) + 6});
    CHECK(r.body.rfind("alpha,beta,", 0) == 0 && r.body.compare(r.body.size() - 6, 6, ",omega") == 0);
    CHECK(std::memcmp(r.body.data() + 11, g_blob.data(), 3u << 20) == 0);
    // HEAD of a stream: the head only, and the connection stays in step
    CHECK(exchange(c, "HEAD /events?n=3 HTTP/1.1\r\nHost: t\r\n\r\n", r, true));
    CHECK_EQ(r.status, 200);
    CHECK_EQ(r.header("content-type"), "text/event-stream");
    CHECK(exchange(c, GET("/hello"), r));
    CHECK_EQ(r.body, "hello");
    c.close();

    // to an HTTP/1.0 client: no chunks, the stream ends with the connection
    bool closed = false;
    r = once(g_port, "GET /events?n=5&gap=500 HTTP/1.0\r\n\r\n", &closed);
    CHECK_EQ(r.status, 200);
    CHECK(!r.has("transfer-encoding"));
    CHECK_EQ(r.header("connection"), "close");
    CHECK(r.body.rfind("data: {\"seq\":1000000,", 0) == 0);
    CHECK(r.body.size() > 14 && r.body.compare(r.body.size() - 14, 14, "data: [DONE]\n\n") == 0);
    CHECK(closed);

    // a stream that the handler gives up, and one whose handler throws: what was sent arrives, the final chunk
    // does not, so the client knows that the response is incomplete
    for (const char* path : {"/abort", "/throw-late"}) {
        Client broken;
        if (!CHECK(broken.open(g_port))) continue;
        CHECK(broken.send(GET(path)));
        CHECK(!broken.reply(r));
        CHECK_EQ(r.status, 200);
        CHECK_EQ(r.body, "partial");
        CHECK_EQ(broken.err, 0);  // an orderly end, not a reset
    }
    {  // to an HTTP/1.0 client the body ends with the connection: there only a reset can say "incomplete"
        Client broken;
        if (CHECK(broken.open(g_port))) {
            CHECK(broken.send("GET /abort HTTP/1.0\r\n\r\n"));
            broken.reply(r);
            CHECK(t::was_reset(broken.err));
        }
    }
    CHECK(wait_for([] { return g_main->stats().active == 0; }, 3000));

    // the delay of an event, as a streaming client sees it
    const Latency slept = timed_stream(g_port, 1000, 2000, false, false);
    const Latency spun = timed_stream(g_port, 2000, 250, true, false);
    const Latency slept_seen = timed_stream(g_port, 500, 2000, false, true);
    const Latency spun_seen = timed_stream(g_port, 2000, 250, true, true);
    out.line("events, chunks and HEAD of a stream as specified; HTTP/1.0 gets it unchunked; after abort() or a throw");
    out.line("the final chunk is missing (HTTP/1.0: the connection is reset)");
    print_latency(out, "1000 events of 160 bytes, 2 ms apart, handler asleep in between, client blocked in recv:", slept);
    out.line("  %d events arrived in %d reads, at most %d in one read, %d reads ended inside an event", slept.res.events,
             slept.res.recvs, slept.res.most_per_recv, slept.res.partial);
    print_latency(out, "2000 events, 250 us apart, handler spinning in between, client blocked in recv:", spun);
    print_latency(out, "500 events, 2 ms apart, handler asleep in between, client asking without pause:", slept_seen);
    print_latency(out, "2000 events, 250 us apart, handler spinning, client asking without pause:", spun_seen);
    CHECK(slept.ok && slept.delay.median < 5000);
    CHECK(spun.ok && spun.delay.median < 5000);
    CHECK(slept_seen.ok && spun_seen.ok);
    CHECK_EQ(slept.res.partial, 0);  // one send per event: no read ever ended inside one

    // what TCP_NODELAY is worth
    Config nagle;
    nagle.tcp_nodelay = false;
    const auto server = start(nagle);
    const Latency delayed = timed_stream(server->port(), 300, 2000, false, false);
    print_latency(out, "the first stream again, 300 events, on a server without TCP_NODELAY:", delayed);
}

struct Gone {
    std::vector<double> latency;  // close to knowing
    std::vector<double> close_call;
    int still_sent = 0;           // most events that went out after the close
    int failed = 0;
};

void watch_trial(int mode, bool reset, Gone& g) {
    auto* run = new WatchRun;
    g_watch.store(run);
    Client c;
    bool ready = c.open(g_port) && c.send(GET("/watch?mode=" + std::to_string(mode)));
    while (ready && c.buf.find("data: ready\n\n") == std::string::npos) ready = c.more();
    if (!ready) {
        ++g.failed;
        return;  // run is left alone: its handler may still use it
    }
    t::sleep_us(3000);  // the handler is in its loop now (and its helper thread runs)
    if (reset) {
        const linger hard{1, 0};
        setsockopt(c.s, SOL_SOCKET, SO_LINGER, reinterpret_cast<const char*>(&hard), sizeof hard);
    }
    const int64_t t0 = ticks();
    run->t_close.store(t0);
#ifdef _WIN32
    closesocket(c.s);
    const int64_t t1 = ticks();
    c.s = INVALID_SOCKET;
#else
    close(c.s);
    const int64_t t1 = ticks();
    c.s = -1;
#endif
    const bool finished = wait_for([&] { return run->finished.load(); }, 7000);
    g_watch.store(nullptr);
    if (!finished) {
        ++g.failed;
        return;
    }
    if (!run->noticed.load()) ++g.failed;
    g.latency.push_back(us_between(t0, run->t_detect.load()));
    g.close_call.push_back(us_between(t0, t1));
    g.still_sent = std::max(g.still_sent, run->sent_after_close.load());
    delete run;
}

void test_disconnect(Out& out) {
    // what a call costs
    {
        auto* run = new WatchRun;
        g_watch.store(run);
        Client c;
        Reply r;
        if (CHECK(c.open(g_port)) && CHECK(exchange(c, GET("/watch?mode=3"), r))) {
            CHECK(run->finished.load());
            CHECK(!run->noticed.load());  // 20 million calls, the client there: never true
            out.line("cancelled() while the client is there: %.2f ns per call (20 million calls, none true)", run->cost_ns);
            g_watch.store(nullptr);
            delete run;
        }
    }
    const char* const who[] = {"the handler's thread asks without pause",
                               "the handler's thread is blocked, another thread asks",
                               "nobody asks, an event goes out every 0.5 ms"};
    for (int mode = 0; mode < 3; ++mode) {
        for (int reset = 0; reset < 2; ++reset) {
            Gone g;
            const int trials = mode == 2 ? 30 : 60;
            for (int i = 0; i < trials; ++i) watch_trial(mode, reset != 0, g);
            CHECK_EQ(g.failed, 0);
            const t::Dist d = t::dist(g.latency);
            const t::Dist close_call = t::dist(g.close_call);
            if (mode < 2) {
                out.line("client %s, %s (%d times):", reset != 0 ? "resets" : "closes", who[mode], trials);
                out.line("  cancelled() true after median %.0f us, p99 %.0f us, worst %.0f us (the client's closesocket(): %.0f us)",
                         d.median, d.p99, d.worst, close_call.median);
                CHECK(d.worst < 500000);
            } else {
                out.line("client %s, %s (%d times):", reset != 0 ? "resets" : "closes with events unread", who[mode], trials);
                out.line("  a send fails after median %.0f us, worst %.0f us; at most %d events still went out", d.median,
                         d.worst, g.still_sent);
                CHECK(d.worst < 1000000);
            }
        }
    }

    // bytes of a next request that arrive during a stream are not a client going away
    {
        auto run = std::make_unique<StreamRun>();
        run->t_send.assign(40, 0);
        run->t_done.assign(40, 0);
        g_run.store(run.get());
        Client c;
        StreamResult res;
        if (CHECK(c.open(g_port))) {
            CHECK(c.send(GET("/events?n=40&gap=2000")));
            t::sleep_ms(20);                     // the stream is running
            CHECK(c.send(GET("/hello")));  // pipelined behind it
            CHECK(read_stream(c, 40, res));
            CHECK_EQ(res.events, 40);
            Reply r;
            CHECK(c.reply(r));
            CHECK_EQ(r.body, "hello");
        }
        CHECK(wait_for([&] { return run->finished.load(); }, 5000));
        g_run.store(nullptr);
        CHECK_EQ(run->false_cancels.load(), 0);
        out.line("a request pipelined behind a running stream does not cancel it and is answered after it");
    }

    // a client that closes only its sending side counts as gone, as documented, and the stream still ends properly
    {
        auto* run = new WatchRun;
        g_watch.store(run);
        Client c;
        if (CHECK(c.open(g_port))) {
            CHECK(c.send(GET("/watch?mode=0")));
            c.half_close();
            Reply r;
            CHECK(c.reply(r));
            CHECK_EQ(r.body, "data: ready\n\n");
            CHECK(wait_for([&] { return run->finished.load(); }, 6000));
            CHECK(run->noticed.load());
            g_watch.store(nullptr);
            delete run;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Hostile and broken input

void test_malformed(Out& out) {
    struct Case {
        std::string bytes;
        int status;
        const char* what;
    };
    const std::string ok_head = "POST /echo HTTP/1.1\r\nHost: t\r\n";
    std::string many_fields = "GET /hello HTTP/1.1\r\nHost: t\r\n";
    for (int i = 0; i < 100; ++i) many_fields += "X-" + std::to_string(i) + ": v\r\n";
    const std::vector<Case> cases = {
        {std::string("\x16\x03\x01\x02\x00\x01\x00\x01\xfc\x03\x03", 11) + std::string(64, '\x5a'), 400, "a TLS hello"},
        {std::string(200, '\0'), 400, "200 zero bytes"},
        {"GET /hello\r\n\r\n", 400, "no version"},
        {"GET /hello HTTP/1.1 \r\nHost: t\r\n\r\n", 400, "blank after the version"},
        {"GET  /hello HTTP/1.1\r\nHost: t\r\n\r\n", 400, "two blanks"},
        {"GET /hello HTTX/1.1\r\nHost: t\r\n\r\n", 400, "not HTTP"},
        {"GET /hello HTTP/2.0\r\nHost: t\r\n\r\n", 505, "HTTP/2.0"},
        {"GET /hello HTTP/1.2\r\nHost: t\r\n\r\n", 505, "HTTP/1.2"},
        {"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n", 505, "the HTTP/2 preface"},
        {"get /hello HTTP/1.1\r\nHost: t\r\n\r\n", 501, "method in lower case"},
        {"BREW /hello HTTP/1.1\r\nHost: t\r\n\r\n", 501, "unknown method"},
        {"CONNECT t:443 HTTP/1.1\r\nHost: t\r\n\r\n", 501, "CONNECT"},
        {"G@T /hello HTTP/1.1\r\nHost: t\r\n\r\n", 400, "method with @"},
        {" GET /hello HTTP/1.1\r\nHost: t\r\n\r\n", 400, "blank before the method"},
        {"GET /hello HTTP/1.1\r\n\r\n", 400, "no Host"},
        {"GET /hello HTTP/1.1\r\nHost: a\r\nHost: b\r\n\r\n", 400, "two Hosts"},
        {"GET /hello HTTP/1.1\r\nHost : t\r\n\r\n", 400, "blank before the colon"},
        {"GET /hello HTTP/1.1\r\nHost: t\r\n folded: x\r\n\r\n", 400, "folded line"},
        {"GET /hello HTTP/1.1\r\nHost: t\r\nNoColon\r\n\r\n", 400, "field without colon"},
        {"GET /hello HTTP/1.1\r\nHost: t\r\n: novalue\r\n\r\n", 400, "field without name"},
        {std::string("GET /hello HTTP/1.1\r\nHost: t\r\nX: a\x01" "b\r\n\r\n"), 400, "control character in a value"},
        {std::string("GET /hello HTTP/1.1\r\nHost: t\r\nX: a\0b\r\n\r\n", 40), 400, "NUL in a value"},
        {"GET /hello HTTP/1.1\r\nHost: t\r\nX: a\rb\r\n\r\n", 400, "bare CR in a value"},
        {"GET /hello HTTP/1.1\nHost: t\n\n", 400, "bare LF line ends"},
        {"GET /hello HTTP/1.1\r\nHost: t\r\nX: 1\n\r\n", 400, "one bare LF"},
        {"GET /he llo HTTP/1.1\r\nHost: t\r\n\r\n", 400, "blank in the target"},
        {"GET /h\x80llo HTTP/1.1\r\nHost: t\r\n\r\n", 400, "byte above 127 in the target"},
        {"GET hello HTTP/1.1\r\nHost: t\r\n\r\n", 400, "target without slash"},
        {"GET * HTTP/1.1\r\nHost: t\r\n\r\n", 400, "* without OPTIONS"},
        {"GET ftp://t/hello HTTP/1.1\r\nHost: t\r\n\r\n", 400, "ftp target"},
        {ok_head + "Content-Length: abc\r\n\r\n", 400, "Content-Length: abc"},
        {ok_head + "Content-Length: -1\r\n\r\n", 400, "Content-Length: -1"},
        {ok_head + "Content-Length: +5\r\n\r\nhello", 400, "Content-Length: +5"},
        {ok_head + "Content-Length: 1 2\r\n\r\n", 400, "Content-Length: 1 2"},
        {ok_head + "Content-Length: 5, 5\r\n\r\nhello", 400, "Content-Length: 5, 5"},
        {ok_head + "Content-Length: 0x5\r\n\r\nhello", 400, "Content-Length: 0x5"},
        {ok_head + "Content-Length: 99999999999999999999\r\n\r\n", 400, "Content-Length of 20 digits"},
        {ok_head + "Content-Length: 5\r\nContent-Length: 5\r\n\r\nhello", 400, "two Content-Lengths"},
        {ok_head + "Content-Length: 5\r\nTransfer-Encoding: chunked\r\n\r\n", 400, "length and chunked"},
        {ok_head + "Transfer-Encoding: gzip\r\n\r\n", 501, "Transfer-Encoding: gzip"},
        {ok_head + "Transfer-Encoding: gzip, chunked\r\n\r\n", 501, "gzip, chunked"},
        {ok_head + "Transfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n\r\n", 400, "chunked twice"},
        {"POST /echo HTTP/1.0\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n", 400, "chunked from HTTP/1.0"},
        {ok_head + "Transfer-Encoding: chunked\r\n\r\nZZ\r\n", 400, "chunk size ZZ"},
        {ok_head + "Transfer-Encoding: chunked\r\n\r\n5\r\nhelloXX", 400, "no CRLF behind chunk data"},
        {ok_head + "Transfer-Encoding: chunked\r\n\r\n11111111111111111\r\n", 400, "chunk size of 17 digits"},
        {ok_head + "Transfer-Encoding: chunked\r\n\r\nFFFFFFFFFFFFFFFF\r\n", 413, "chunk of 16 EiB"},
        {ok_head + "Transfer-Encoding: chunked\r\n\r\n5 \r\nhello\r\n0\r\n\r\n", 400, "blank behind a chunk size"},
        {ok_head + "Transfer-Encoding: chunked\r\n\r\n5\nhello\n0\n\n", 400, "chunks with bare LF"},
        {ok_head + "Transfer-Encoding: chunked\r\n\r\n5\r\nhel", 400, "chunked body cut off"},
        {ok_head + "Transfer-Encoding: chunked\r\n\r\n0\r\nX: " + std::string(9000, 't') + "\r\n\r\n", 400, "9 KB of trailers"},
        {ok_head + "Content-Length: 10\r\n\r\nshort", 400, "body shorter than its length"},
        {ok_head + "Content-Length: 5\r\nExpect: 200-ok\r\n\r\nhello", 417, "unknown expectation"},
        {ok_head + "Content-Length: 268435457\r\n\r\n", 413, "body one byte over the limit"},
        {"GET /" + std::string(9000, 'a') + " HTTP/1.1\r\nHost: t\r\n\r\n", 414, "request line of 9 KB"},
        {"GET /" + std::string(9000, 'a'), 414, "9 KB without a line end"},
        {"GET /hello HTTP/1.1\r\nHost: t\r\nX-Long: " + std::string(40000, 'v') + "\r\n\r\n", 431, "a 40 KB field"},
        {many_fields + "\r\n", 431, "101 fields"},
        {"GET /hello HTTP/1.1\r\nHost: t\r\nX: incompl", 400, "head cut off"},
    };
    int right = 0;
    for (const Case& k : cases) {
        bool closed = false;
        const Reply r = once(g_port, k.bytes, &closed, true);
        const bool json = r.header("content-type") == "application/json" && r.body.rfind("{\"error\":{\"message\":\"", 0) == 0;
        if (r.status == k.status && closed && json && r.header("connection") == "close") {
            ++right;
        } else {
            t::fail_at(__FILE__, __LINE__, k.what);
            std::printf("      got status %d (expected %d), closed %d, body %s\n", r.status, k.status, closed,
                        t::show(r.body).c_str());
        }
    }
    t::g_checks.fetch_add(static_cast<int>(cases.size()));
    // a TLS hello is refused at once, without waiting for more of it or for the end of the connection
    {
        Client c;
        Reply r;
        if (CHECK(c.open(g_port))) {
            const int64_t t0 = ticks();
            CHECK(c.send(std::string_view("\x16\x03\x01\x02\x00\x01\x00\x01\xfc\x03\x03", 11)));
            CHECK(c.reply(r));
            CHECK_EQ(r.status, 400);
            CHECK(ms_since(t0) < 1000);
        }
    }
    // 100 fields are allowed
    Reply r = once(g_port, many_fields.substr(0, many_fields.size() - 9) + "\r\n");
    CHECK_EQ(r.status, 200);
    // and after all that the server answers as before
    r = once(g_port, GET("/hello"));
    CHECK_EQ(r.status, 200);
    CHECK_EQ(r.body, "hello");

    // a server with a 1 MiB body limit: one byte more is refused, announced or chunked
    Config cfg;
    cfg.max_body_bytes = 1 << 20;
    const auto limited = start(cfg);
    const std::string mib(g_blob.data(), 1 << 20);
    r = once(limited->port(), POST("/hash", mib));
    CHECK_EQ(r.status, 200);
    CHECK_EQ(r.body, hash_text(mib.data(), mib.size()));
    bool closed = false;
    r = once(limited->port(), "POST /hash HTTP/1.1\r\nHost: t\r\nContent-Length: 1048577\r\n\r\n", &closed);
    CHECK_EQ(r.status, 413);
    CHECK(closed);
    std::string chunks;
    for (int i = 0; i < 17; ++i) chunks += "10000\r\n" + mib.substr(0, 65536) + "\r\n";
    {
        Client c;
        if (CHECK(c.open(limited->port()))) {
            std::thread sender([&] { c.send(chunked_post("/hash", chunks + "0\r\n\r\n")); });
            CHECK(c.reply(r));
            CHECK_EQ(r.status, 413);
            sender.join();
        }
    }
    r = once(limited->port(), chunked_post("/hash", chunks.substr(0, 16 * (7 + 65536 + 2)) + "0\r\n\r\n"));
    CHECK_EQ(r.status, 200);
    std::string sixteen;
    for (int i = 0; i < 16; ++i) sixteen += mib.substr(0, 65536);
    CHECK_EQ(r.body, hash_text(sixteen.data(), sixteen.size()));
    out.line("%d of %zu malformed and oversized requests got the expected 400, 413, 414, 417, 431, 501 or 505 as JSON",
             right, cases.size());
    out.line("and a closed connection; limits hold to the byte (100 fields yes, 101 no; 1 MiB yes, 1 MiB + 1 no)");
}

void test_fuzz(Out& out) {
    const Stats before = g_main->stats();
    const char* const seeds[] = {
        "GET /hello HTTP/1.1\r\nHost: t\r\n\r\n",
        "POST /echo HTTP/1.1\r\nHost: t\r\nContent-Length: 11\r\nContent-Type: text/plain\r\n\r\nhello world",
        "POST /echo HTTP/1.1\r\nHost: t\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n",
        "HEAD /hello HTTP/1.1\r\nHost: t\r\nConnection: close\r\n\r\n",
        "OPTIONS * HTTP/1.1\r\nHost: t\r\n\r\n",
        "POST /inplace HTTP/1.1\r\nHost: t\r\nContent-Length: 3\r\nExpect: 100-continue\r\n\r\nabc",
        "GET /named HTTP/1.1\r\nHost: t\r\n\r\nGET /hello HTTP/1.1\r\nHost: t\r\n\r\n",
    };
    const int threads = 8;
    const int rounds = 400;
    std::atomic<int> hung{0};
    std::atomic<int> strange{0};
    std::atomic<int> answered{0};
    std::atomic<int> silent{0};
    std::atomic<int> by_class[6] = {};
    const int64_t t0 = ticks();
    std::vector<std::thread> pool;
    for (int k = 0; k < threads; ++k) {
        pool.emplace_back([&, k] {
            t::Rng rng(1000 + static_cast<uint64_t>(k));
            std::string bytes;
            for (int i = 0; i < rounds; ++i) {
                bytes = seeds[rng.below(count_of(seeds))];
                mutate(rng, bytes);
                Client c;
                if (!c.open(g_port, false, 5000)) {
                    hung.fetch_add(1);
                    continue;
                }
                c.send(bytes);
                c.half_close();
                while (c.more()) {}  // until the server closes
                if (c.err == t::kTimedOut) hung.fetch_add(1);
                if (c.buf.rfind("HTTP/1.1 ", 0) == 0 && c.buf.size() >= 12) {
                    answered.fetch_add(1);
                    by_class[std::clamp(c.buf[9] - '0', 0, 5)].fetch_add(1);
                } else if (c.buf.empty()) {
                    silent.fetch_add(1);
                } else {
                    strange.fetch_add(1);  // bytes that are not a response
                }
            }
        });
    }
    for (std::thread& th : pool) th.join();
    const double ms = ms_since(t0);
    CHECK_EQ(hung.load(), 0);
    CHECK_EQ(strange.load(), 0);
    CHECK(wait_for([] { return g_main->stats().active == 0; }, 3000));  // every connection was let go of
    const Reply r = once(g_port, GET("/hello"));
    CHECK_EQ(r.status, 200);
    const Stats after = g_main->stats();
    out.line("%d mutated requests, %d connections at a time, in %.1f s: none hung; %d were answered, %d (empty ones)",
             threads * rounds, threads, ms / 1000, answered.load(), silent.load());
    out.line("closed without a word; first status 1xx %d, 2xx %d, 4xx %d, 5xx %d; %llu connections, none left open",
             by_class[1].load(), by_class[2].load(), by_class[4].load(), by_class[5].load(),
             static_cast<unsigned long long>(after.accepted - before.accepted));
}

// ---------------------------------------------------------------------------------------------------------------
// Time

void test_timeouts(Out& out) {
    Config cfg;
    cfg.idle_timeout_ms = 300;
    cfg.read_timeout_ms = 400;
    cfg.write_timeout_ms = 400;
    const auto server = start(cfg);
    const uint16_t port = server->port();
    Reply r;
    double idle_ms = 0, idle2_ms = 0, body_ms = 0, chunk_ms = 0;
    {  // connected, nothing sent
        Client c;
        if (CHECK(c.open(port))) {
            const int64_t t0 = ticks();
            CHECK(c.closed_within(3000));
            idle_ms = ms_since(t0);
            CHECK(idle_ms > 250 && idle_ms < 900);
        }
    }
    {  // idle after a request
        Client c;
        if (CHECK(c.open(port)) && CHECK(exchange(c, GET("/hello"), r))) {
            const int64_t t0 = ticks();
            CHECK(c.closed_within(3000));
            idle2_ms = ms_since(t0);
            CHECK(idle2_ms > 250 && idle2_ms < 900);
        }
    }
    {  // a body that stops coming
        Client c;
        if (CHECK(c.open(port))) {
            const int64_t t0 = ticks();
            CHECK(c.send("POST /echo HTTP/1.1\r\nHost: t\r\nContent-Length: 100\r\n\r\n0123456789"));
            CHECK(c.reply(r));
            body_ms = ms_since(t0);
            CHECK_EQ(r.status, 408);
            CHECK(body_ms > 350 && body_ms < 1000);
            CHECK(c.closed_within(3000));
        }
    }
    {  // a chunked body that stops coming
        Client c;
        if (CHECK(c.open(port))) {
            const int64_t t0 = ticks();
            CHECK(c.send(chunked_post("/echo", "5\r\nhel")));
            CHECK(c.reply(r));
            chunk_ms = ms_since(t0);
            CHECK_EQ(r.status, 408);
            CHECK(chunk_ms > 350 && chunk_ms < 1000);
        }
    }
    double write_ms = 0;
    {  // a client that asks for 64 MiB and does not read
        Client c;
        const int done_before = g_big_done.load();
        if (CHECK(c.open(port))) {
            CHECK(c.send(GET("/big?n=67108864")));
            CHECK(wait_for([&] { return g_big_done.load() != done_before; }, 5000));
            write_ms = static_cast<double>(g_big_us.load()) / 1000;
            CHECK(!g_big_ok.load());  // the handler was told that its send failed
            CHECK(write_ms > 350 && write_ms < 2000);
        }
    }
    r = once(port, GET("/hello"));
    CHECK_EQ(r.status, 200);
    out.line("idle_timeout 300 ms: closed without a word after %.0f ms, and %.0f ms after a request", idle_ms, idle2_ms);
    out.line("read_timeout 400 ms: 408 after %.0f ms for a stalled body, %.0f ms for a stalled chunk", body_ms, chunk_ms);
    out.line("write_timeout 400 ms: the handler's send of 64 MiB to a client that does not read failed after %.0f ms",
             write_ms);
}

// The slow clients take 3.5 s of waiting: they are started before all tests and looked at after them.
struct SlowRun {
    std::unique_ptr<Server> server;
    std::thread patient, endless, other;
    double served_ms = 0, cut_ms = 0;
    int served_status = 0, cut_status = 0, cut_sent = 0, good = 0;
    std::string served_body;
    bool cut_closed = false;
    std::vector<double> times;
};
SlowRun* g_slow = nullptr;

void slow_begin() {
    auto* s = new SlowRun;
    Config cfg;
    cfg.header_timeout_ms = 3000;
    s->server = start(cfg);
    const uint16_t port = s->server->port();
    s->patient = std::thread([s, port] {  // 23 bytes, 2.3 s: within the limit
        Client c;
        if (!c.open(port)) return;
        const std::string request = "GET /hello HTTP/1.0\r\n\r\n";
        const int64_t t0 = ticks();
        for (const char ch : request) {
            c.send(std::string_view(&ch, 1));
            t::sleep_ms(100);
        }
        Reply r;
        if (c.reply(r)) {
            s->served_status = r.status;
            s->served_body = r.body;
        }
        s->served_ms = ms_since(t0);
    });
    s->endless = std::thread([s, port] {  // a field that never ends
        Client c;
        if (!c.open(port)) return;
        const std::string first = "GET /hello HTTP/1.1\r\nHost: t\r\nX-Slow: ";
        const int64_t t0 = ticks();
        for (int i = 0; i < 80; ++i) {
            const char ch = i < static_cast<int>(first.size()) ? first[static_cast<size_t>(i)] : 'a';
            if (!c.send(std::string_view(&ch, 1))) break;
            ++s->cut_sent;
#ifdef _WIN32
            fd_set readable;
            FD_ZERO(&readable);
            FD_SET(c.s, &readable);
            timeval wait{0, 100000};
            if (select(0, &readable, nullptr, nullptr, &wait) == 1) break;  // the server has spoken
#else
            pollfd readable{c.s, POLLIN, 0};
            if (poll(&readable, 1, 100) == 1) break;  // the server has spoken
#endif
        }
        s->cut_ms = ms_since(t0);
        Reply r;
        if (c.reply(r)) s->cut_status = r.status;
        s->cut_closed = c.closed_within(3000);
    });
    s->other = std::thread([s, port] {  // meanwhile the server serves others as if nothing were going on
        t::sleep_ms(500);
        Client c;
        if (!c.open(port)) return;
        Reply r;
        for (int i = 0; i < 200; ++i) {
            const int64_t t0 = ticks();
            s->good += exchange(c, GET("/hello"), r) && r.status == 200;
            s->times.push_back(us_between(t0, ticks()));
            t::sleep_us(5000);
        }
    });
    g_slow = s;
}

void test_slow(Out& out) {
    SlowRun* const s = g_slow;
    if (!CHECK(s != nullptr)) return;
    s->patient.join();
    s->endless.join();
    s->other.join();
    CHECK_EQ(s->good, 200);
    CHECK_EQ(s->served_status, 200);
    CHECK_EQ(s->served_body, "hello");
    CHECK_EQ(s->cut_status, 408);
    CHECK(s->cut_closed);
    CHECK(s->cut_ms > 2800 && s->cut_ms < 3600);
    const t::Dist d = t::dist(s->times);
    out.line("one byte per 100 ms, header_timeout 3 s: a 23-byte request is served (200 after %.0f ms); a head that",
             s->served_ms);
    out.line("never ends gets 408 after %.0f ms (%d bytes sent) and is closed; 200 requests of another client",
             s->cut_ms, s->cut_sent);
    out.line("meanwhile: median %.0f us, worst %.0f us", d.median, d.worst);
    g_slow = nullptr;
    delete s;
}

// ---------------------------------------------------------------------------------------------------------------
// Many at once

void test_concurrency(Out& out) {
    const int n = 32;
    g_gate.store(0);
    g_gate_peak.store(0);
    std::atomic<int> together{0};
    std::atomic<int> hashed{0};
    std::vector<std::thread> pool;
    const int64_t t0 = ticks();
    for (int i = 0; i < n; ++i) {
        pool.emplace_back([&, i] {
            Client c;
            Reply r;
            if (!c.open(g_port)) return;
            if (exchange(c, GET("/gate?n=32"), r) && r.status == 200 && r.body == "together") together.fetch_add(1);
            // then each sends its own megabyte, all at the same time
            const char* const mine = g_blob.data() + (static_cast<size_t>(i) << 20);
            if (exchange(c, POST("/hash", std::string_view(mine, 1 << 20)), r) && r.body == hash_text(mine, 1 << 20))
                hashed.fetch_add(1);
        });
    }
    for (std::thread& th : pool) th.join();
    const double gate_ms = ms_since(t0);
    pool.clear();
    CHECK_EQ(together.load(), n);  // each handler answered only once all 32 were inside at the same time
    CHECK_EQ(g_gate_peak.load(), n);
    CHECK_EQ(hashed.load(), n);

    std::atomic<int> streams{0};
    for (int i = 0; i < n; ++i) {
        pool.emplace_back([&] {
            Client c;
            StreamResult res;
            if (c.open(g_port) && c.send(GET("/events?n=100&gap=1000")) && read_stream(c, 100, res) && res.events == 100 &&
                res.ordered && res.done_event)
                streams.fetch_add(1);
        });
    }
    for (std::thread& th : pool) th.join();
    CHECK_EQ(streams.load(), n);
    CHECK(wait_for([] { return g_main->stats().active == 0; }, 3000));
    out.line("32 connections, each handler waiting until all 32 are inside, then 32 bodies of 1 MiB at once: all");
    out.line("answered and hashed right after %.0f ms; 32 streams of 100 events at once: all complete and in order",
             gate_ms);
}

void test_limits(Out& out) {
    Config cfg;
    cfg.max_connections = 4;
    const auto server = start(cfg);
    const uint16_t port = server->port();
    Client held[4];
    Reply r;
    int ok = 0;
    for (Client& c : held) ok += c.open(port) && exchange(c, GET("/hello"), r) && r.status == 200;
    CHECK_EQ(ok, 4);
    int refused = 0;
    for (int i = 0; i < 20; ++i) {  // more than the 16 that may wait for their close
        bool closed = false;
        r = once(port, GET("/hello"), &closed);
        refused += r.status == 503 && r.header("retry-after") == "1" && r.header("connection") == "close" && closed &&
                   r.body == "{\"error\":{\"message\":\"Service Unavailable: too many connections\",\"code\":503}}";
    }
    CHECK_EQ(refused, 20);
    CHECK_EQ(server->stats().rejected, 20ull);
    CHECK_EQ(server->stats().active, 4u);
    // the four that are in are served as before
    ok = 0;
    for (Client& c : held) ok += exchange(c, GET("/hello"), r) && r.status == 200;
    CHECK_EQ(ok, 4);
    // one leaves, one can come
    held[2].close();
    CHECK(wait_for([&] { return server->stats().active == 3; }, 2000));
    r = once(port, GET("/hello"));
    CHECK_EQ(r.status, 200);
    out.line("max_connections 4: 20 further connections each got 503 with Retry-After and were closed, the four");
    out.line("inside were served on; after one left, the next was let in");
}

// ---------------------------------------------------------------------------------------------------------------
// Shutdown

void test_shutdown(Out& out) {
    double graceful_ms = 0, hard_ms = 0, restart_ms = 0;
    {  // handlers get the time they need
        const auto server = start(Config{});
        const uint16_t port = server->port();
        g_inside.store(0);
        std::atomic<int> served{0};
        std::atomic<int> told_close{0};
        std::vector<std::thread> pool;
        for (int i = 0; i < 4; ++i) {
            pool.emplace_back([&] {
                Client c;
                Reply r;
                if (c.open(port) && exchange(c, GET("/sleep?ms=300"), r) && r.status == 200 && r.body == "slept") {
                    served.fetch_add(1);
                    if (r.header("connection") == "close" && c.closed_within(2000)) told_close.fetch_add(1);
                }
            });
        }
        Client idle, fresh, partial_head, partial_body;
        Reply r;
        CHECK(idle.open(port) && exchange(idle, GET("/hello"), r));
        CHECK(fresh.open(port));
        CHECK(partial_head.open(port) && partial_head.send("GET /hel"));
        CHECK(partial_body.open(port) && partial_body.send("POST /echo HTTP/1.1\r\nHost: t\r\nContent-Length: 100\r\n\r\nabc"));
        CHECK(wait_for([] { return g_inside.load() == 4; }, 3000));
        t::sleep_ms(30);
        CHECK_EQ(server->stats().active, 8u);
        const int64_t t0 = ticks();
        server->stop(5000);
        graceful_ms = ms_since(t0);
        for (std::thread& th : pool) th.join();
        CHECK_EQ(served.load(), 4);       // every running handler finished and its client got the whole answer,
        CHECK_EQ(told_close.load(), 4);   // which said that the connection ends, and then it ended
        CHECK(graceful_ms > 150 && graceful_ms < 1500);
        CHECK(idle.closed_within(1000));  // connections between requests were closed
        CHECK(fresh.closed_within(1000));
        CHECK(partial_head.reply(r));     // a request that was arriving is told why it is not served
        CHECK_EQ(r.status, 503);
        CHECK(partial_body.reply(r));
        CHECK_EQ(r.status, 503);
        CHECK_EQ(server->stats().active, 0u);
        CHECK(!t::can_connect(port, 300));  // nobody listens any more
        server->stop(0);                    // a second stop does nothing
    }
    {  // handlers that would never end are cancelled when the grace period is over
        const auto server = start(Config{});
        const uint16_t port = server->port();
        g_inside.store(0);
        g_cancel_seen.store(0);
        g_flood_failed.store(0);
        std::atomic<int> ended{0};
        std::atomic<int> told{0};
        std::vector<std::thread> pool;
        for (int i = 0; i < 4; ++i) {
            pool.emplace_back([&] {  // streams that go on until cancelled
                Client c;
                Reply r;
                if (c.open(port) && c.send(GET("/forever")) && c.reply(r)) {
                    ended.fetch_add(1);
                    if (r.body.size() > 17 && r.body.compare(r.body.size() - 17, 17, "data: cancelled\n\n") == 0)
                        told.fetch_add(1);
                }
            });
        }
        pool.emplace_back([&] {  // a handler that sends nothing and only asks cancelled()
            Client c;
            Reply r;
            if (c.open(port) && exchange(c, GET("/stuck"), r) && r.body == "cancelled") ended.fetch_add(1);
        });
        Client deaf;  // its handler is blocked in a send, because this client never reads
        CHECK(deaf.open(port) && deaf.send(GET("/flood")));
        CHECK(wait_for([] { return g_inside.load() == 6; }, 3000));
        t::sleep_ms(100);
        const int64_t t0 = ticks();
        server->stop(200);
        hard_ms = ms_since(t0);
        for (std::thread& th : pool) th.join();
        CHECK(hard_ms > 150 && hard_ms < 1500);
        CHECK_EQ(g_cancel_seen.load(), 5);   // cancelled() turned true in every handler that asked
        CHECK_EQ(g_flood_failed.load(), 1);  // and the blocked send failed
        CHECK_EQ(ended.load(), 5);           // what the handlers still sent arrived, and the responses were ended
        CHECK_EQ(told.load(), 4);
        CHECK_EQ(g_inside.load(), 0);
        CHECK_EQ(server->stats().active, 0u);
    }
    {  // destroying a running server stops it
        auto server = start(Config{});
        Client c;
        Reply r;
        CHECK(c.open(server->port()) && exchange(c, GET("/hello"), r));
        const int64_t t0 = ticks();
        server.reset();
        CHECK(ms_since(t0) < 1000);
        CHECK(c.closed_within(1000));
    }
    {  // an address that cannot be used is an error, not a crash; a port is taken exclusively and free after stop()
        Config cfg;
        cfg.address = "not an address";
        Server bad(cfg);
        CHECK(!bad.start());
        CHECK(std::strlen(bad.error()) > 10);
        const auto first = start(Config{});
        Config same;
        same.port = first->port();
        {
            Server second(same);
            CHECK(!second.start());
#ifdef _WIN32
            CHECK(std::strstr(second.error(), "10048") != nullptr || std::strstr(second.error(), "10013") != nullptr);
#else
            CHECK(std::strstr(second.error(), "Address already in use") != nullptr);
#endif
        }
        Client c;
        Reply r;
        CHECK(c.open(same.port) && exchange(c, GET("/hello"), r));  // the first one still serves, with a client on it
        first->stop(0);
        const int64_t t0 = ticks();
        Server third(same);
        add_routes(third);
        if (!CHECK(third.start())) std::printf("      restart on the same port: %s\n", third.error());
        restart_ms = ms_since(t0);
        CHECK_EQ(once(same.port, GET("/hello")).status, 200);
    }
    out.line("stop(5000) with 4 handlers that need 300 ms, an idle, an unused and two half-sent connections: back");
    out.line("after %.0f ms; the 4 answers complete and marked Connection: close, idle ones closed, half-sent", graceful_ms);
    out.line("requests told 503, port closed. stop(200) with 4 endless streams, a handler that only asks cancelled()");
    out.line("and one blocked in a send: back after %.0f ms; all six ended, their last events arrived.", hard_ms);
    out.line("destructor, unusable address, port in use; a new server on the port of a stopped one starts in %.1f ms",
             restart_ms);
}

void test_localhost(Out& out) {
    Config cfg;
    cfg.address = "localhost";
    const auto server = start(cfg);
    const uint16_t port = server->port();
    Client v4, v6;
    Reply r;
    CHECK(v4.open(port, false) && exchange(v4, GET("/info"), r));
    CHECK(r.header("x-remote").rfind("127.0.0.1:", 0) == 0);
    const bool has_v6 = v6.open(port, true);
    if (CHECK(has_v6)) {
        CHECK(exchange(v6, GET("/info"), r));
        CHECK_EQ(r.status, 200);
        CHECK(r.header("x-remote").rfind("[::1]:", 0) == 0);
    }
    Config only6;
    only6.address = "::1";
    const auto six = start(only6);
    Client c;
    CHECK(c.open(six->port(), true) && exchange(c, GET("/hello"), r) && r.body == "hello");
    out.line("address \"localhost\": one port on 127.0.0.1 and on [::1], both answer; \"::1\" alone works too");
}

// ---------------------------------------------------------------------------------------------------------------
// The reviewer's attacks

// Limits to the byte, requests hidden in bodies, a pipeline larger than the input window, a body that trickles in,
// connections that vanish in every state, a Response driven from a second thread, and stop() while clients keep
// connecting.
void test_attack(Out& out) {
    Reply r;
    // ---- limits to the byte: the request line (8 KiB without its CRLF) and the whole head (32 KiB with it)
    {
        const auto line_of = [](size_t length) {  // "GET " + target + " HTTP/1.1" is `length` bytes
            return "GET /" + std::string(length - 14, 'a') + " HTTP/1.1\r\nHost: t\r\n\r\n";
        };
        CHECK_EQ(once(g_port, line_of(8192)).status, 404);
        CHECK_EQ(once(g_port, line_of(8193)).status, 414);
        const std::string start_of = "GET /hello HTTP/1.1\r\nHost: t\r\nX: ";
        const auto head_of = [&](size_t total) { return start_of + std::string(total - start_of.size() - 4, 'v') + "\r\n\r\n"; };
        CHECK_EQ(head_of(32768).size(), size_t{32768});
        CHECK_EQ(once(g_port, head_of(32768)).status, 200);
        CHECK_EQ(once(g_port, head_of(32769)).status, 431);
    }
    // ---- requests inside bodies are bodies, and what follows a body is the next request
    {
        const std::string inner = GET("/hello");
        Client c;
        if (CHECK(c.open(g_port))) {
            char rest[16];
            std::snprintf(rest, sizeof rest, "%zx", inner.size() - 5);  // chunk sizes are hexadecimal
            CHECK(c.send(POST("/echo", inner) +
                         chunked_post("/echo", "5\r\nGET /\r\n" + std::string(rest) + "\r\n" + inner.substr(5) + "\r\n0\r\n\r\n") +
                         GET("/v1/models")));
            CHECK(c.reply(r) && r.status == 200 && r.body == inner);
            CHECK(c.reply(r) && r.status == 200 && r.body == inner);
            CHECK(c.reply(r) && r.status == 200 && r.body == "list");
            c.timeout(300);
            CHECK(!c.more() && c.err == t::kTimedOut && c.buf.empty());  // nothing else was answered
        }
    }
    // ---- a pipeline ten times the size of the server's input window, read while it is being sent
    double flood_ms = 0;
    const int kFlood = 10000;
    {
        Client c;
        if (CHECK(c.open(g_port))) {
            std::string burst;
            for (int i = 0; i < kFlood; ++i) burst += i % 3 == 0 ? GET("/v1/models/m" + std::to_string(i)) : GET("/hello");
            const int64_t t0 = ticks();
            std::thread sender([&] { c.send(burst); });
            int ok = 0;
            for (int i = 0; i < kFlood; ++i) {
                if (!c.reply(r)) break;
                ok += r.status == 200 && r.body == (i % 3 == 0 ? "model m" + std::to_string(i) : std::string("hello"));
            }
            flood_ms = ms_since(t0);
            sender.join();
            CHECK_EQ(ok, kFlood);
        }
    }
    // ---- a body that trickles in: each byte within read_timeout is enough
    double trickle_ms = 0;
    {
        Client c;
        if (CHECK(c.open(g_port))) {
            const int64_t t0 = ticks();
            CHECK(c.send("POST /size HTTP/1.1\r\nHost: t\r\nContent-Length: 12\r\n\r\n"));
            for (int i = 0; i < 12; ++i) {
                t::sleep_us(50000);
                CHECK(c.send("x"));
            }
            CHECK(c.reply(r) && r.status == 200 && r.body == "12");
            trickle_ms = ms_since(t0);
        }
    }
    // ---- header lookup: any case, the first of repeated fields, blanks trimmed, bytes above 127 kept
    {
        std::string head = "GET /p?q=1 HTTP/1.1\r\nHost: t\r\nX-Dup: one \t\r\nx-DUP:two\r\nX-Obs: caf\xC3\xA9\r\nX-Empty:\r\n\r\n";
        const detail::Limits limits{8192, 32768, 100};
        Request req;
        Header fields[100];
        detail::Head h;
        CHECK_EQ(detail::parse_head(head.data(), static_cast<uint32_t>(head.size()), limits, req, fields, h), 0);
        req.headers = std::span<const Header>(fields, h.count);
        CHECK_EQ(h.count, 5u);
        CHECK_EQ(req.header("X-DUP"), std::string_view("one"));
        CHECK_EQ(req.header("x-obs"), std::string_view("caf\xC3\xA9"));
        CHECK(req.header("X-Empty").data() != nullptr && req.header("X-Empty").empty());
        CHECK(req.header("X-Missing").data() == nullptr);
        CHECK_EQ(req.query_value("q"), std::string_view("1"));
    }
    // ---- connections that vanish in every state; afterwards nothing is left open and the server answers
    int churned = 0;
    uint64_t accepted_churn = 0;
    {
        const auto server = start(Config{});
        const uint16_t port = server->port();
        for (int i = 0; i < 600; ++i) {
            Client c;
            if (!c.open(port)) continue;
            ++churned;
            switch (i % 4) {
            case 0: c.close(); break;                                                      // nothing sent
            case 1: c.send("GET /hel"); c.reset(); break;                                 // half a head, reset
            case 2: c.send("POST /echo HTTP/1.1\r\nHost: t\r\nContent-Length: 9\r\n\r\nabc"); c.reset(); break;
            default: c.send(GET("/big?n=4000000")); c.reset(); break;                     // reset while answered
            }
        }
        CHECK(wait_for([&] { return server->stats().active == 0; }, 5000));
        // A connection reset before the server takes it from the backlog never reaches the server.
        accepted_churn = server->stats().accepted;
        CHECK(accepted_churn > 0 && accepted_churn <= static_cast<uint64_t>(churned));
        CHECK_EQ(once(port, GET("/hello")).body, "hello");
    }
    // ---- a Response driven by a second thread while the handler's thread asks cancelled()
    double gone_ms = -1;
    {
        std::atomic<int> sent{0};
        std::atomic<bool> polled_true{false};
        std::atomic<int64_t> t_noticed{0};
        std::atomic<bool> handler_done{false};
        Config any_port;
        any_port.port = 0;
        Server server(any_port);
        server.route(Method::kGet, "/thread", [&](Request& q, Response& resp) {
            const int64_t n = query_int(q, "n", 40);
            std::atomic<bool> done{false};
            std::thread worker([&] {
                for (int64_t i = 0; i < n && !resp.cancelled(); ++i) {
                    if (!resp.event("{\"i\":" + std::to_string(i) + "}")) break;
                    sent.fetch_add(1);
                    t::sleep_us(2000);
                }
                done.store(true);
            });
            while (!done.load()) {
                if (resp.cancelled() && !polled_true.exchange(true)) t_noticed.store(ticks());
                t::sleep_ms(1);
            }
            // The worker asks cancelled() too and may end within one Sleep(1) of the close, before this loop's next
            // look: ask once more (a cancel stays true until the handler returns).
            if (resp.cancelled() && !polled_true.exchange(true)) t_noticed.store(ticks());
            worker.join();
            handler_done.store(true);
        });
        if (CHECK(server.start())) {
            Client c;
            if (CHECK(c.open(server.port())) && CHECK(c.send(GET("/thread?n=40")))) {
                CHECK(c.reply(r) && r.status == 200);
                size_t events = 0;
                for (size_t at = 0; (at = r.body.find("data: {\"i\":", at)) != std::string::npos; ++at) ++events;
                CHECK_EQ(events, size_t{40});
                CHECK(wait_for([&] { return handler_done.load(); }, 2000));
                CHECK(!polled_true.load());
            }
            sent.store(0);
            handler_done.store(false);
            Client d;
            if (CHECK(d.open(server.port())) && CHECK(d.send(GET("/thread?n=100000")))) {
                CHECK(d.head(r) && r.status == 200);
                while (d.buf.find("\"i\":4}") == std::string::npos && d.more()) {}
                const int64_t t_close = ticks();
                d.close();
                CHECK(wait_for([&] { return handler_done.load(); }, 3000));
                CHECK(polled_true.load());
                if (polled_true.load()) gone_ms = us_between(t_close, t_noticed.load()) / 1000;
                CHECK(sent.load() < 1000);
            }
        }
        server.stop(1000);
    }
    // ---- stop() while eight clients keep connecting and asking
    int answered = 0, refused = 0, cut = 0;
    double worst_stop_ms = 0;
    for (int round = 0; round < 5; ++round) {
        const auto server = start(Config{});
        const uint16_t port = server->port();
        std::atomic<bool> stopping{false};
        std::atomic<int> a{0}, b{0}, c{0};
        std::vector<std::thread> pool;
        for (int k = 0; k < 8; ++k) {
            pool.emplace_back([&] {
                while (!stopping.load()) {
                    Client cl;
                    Reply rr;
                    if (!cl.open(port, false, 3000)) {
                        b.fetch_add(1);
                        continue;
                    }
                    for (int i = 0; i < 3; ++i) {
                        if (!exchange(cl, GET(i == 1 ? "/sleep?ms=20" : "/hello"), rr)) {
                            c.fetch_add(1);
                            break;
                        }
                        if (rr.status == 200) a.fetch_add(1);
                        else if (rr.status == 503) b.fetch_add(1);
                        else c.fetch_add(1);
                        if (rr.header("connection") == "close") break;
                    }
                }
            });
        }
        t::sleep_ms(60);
        stopping.store(true);
        const int64_t t0 = ticks();
        server->stop(1000);
        worst_stop_ms = std::max(worst_stop_ms, ms_since(t0));
        for (std::thread& th : pool) th.join();
        CHECK_EQ(server->stats().active, 0u);
        answered += a.load();
        refused += b.load();
        cut += c.load();
    }
    CHECK(answered > 0);
    CHECK(worst_stop_ms < 1500);
    out.line("limits to the byte: an 8192-byte request line is served, 8193 get 414; a 32768-byte head is served,");
    out.line("32769 get 431. Requests inside a body (with Content-Length and chunked) stay body bytes; only what");
    out.line("follows the body is answered. %d pipelined GETs (%.0f KB, 3.4 times the input window) in %.0f ms, all",
             kFlood, kFlood * 33.0 / 1024, flood_ms);
    out.line("answered in order. A 12-byte body sent one byte per 50 ms was served after %.0f ms. Header lookup:", trickle_ms);
    out.line("any case, the first of repeated fields, blanks trimmed, bytes above 127 kept. %d connections that", churned);
    out.line("closed or reset in every state (%llu reached the server, the rest were reset in its backlog): none left",
             static_cast<unsigned long long>(accepted_churn));
    out.line("open, and the server answers on. A Response driven by a second thread");
    out.line("while the handler asks cancelled(): 40 events arrive, no false alarm; the client closes: cancelled()");
    out.line("true after %.2f ms (asked once per millisecond). stop() under 8 connecting clients, 5 times: at most", gone_ms);
    out.line("%.0f ms; %d answers, %d refusals or 503, %d exchanges cut short, no connection left open",
             worst_stop_ms, answered, refused, cut);
}

// ---------------------------------------------------------------------------------------------------------------
// curl as the client

std::string temp_file(const char* name, std::string_view content) {
#ifdef _WIN32
    char dir[MAX_PATH];
    GetTempPathA(sizeof dir, dir);
    const std::string path = std::string(dir) + "fp4_net_tests_" + std::to_string(GetCurrentProcessId()) + "_" + name;
#else
    const char* const dir = std::getenv("TMPDIR");
    const std::string path = std::string(dir != nullptr && dir[0] != '\0' ? dir : "/tmp") + "/fp4_net_tests_" +
                             std::to_string(getpid()) + "_" + name;
#endif
    FILE* f = std::fopen(path.c_str(), "wb");
    if (f != nullptr) {
        std::fwrite(content.data(), 1, content.size(), f);
        std::fclose(f);
    }
    return path;
}

bool ends_with(const std::string& text, std::string_view tail) {
    return text.size() >= tail.size() && text.compare(text.size() - tail.size(), tail.size(), tail) == 0;
}

void test_curl(Out& out) {
    const std::string curl = "\"" + t::curl_path() + "\"";
    const std::string base = "http://127.0.0.1:" + std::to_string(g_port);
    std::vector<t::Piece> pieces;
    int code = t::run(curl + " --version", pieces);
    if (!CHECK_EQ(code, 0)) {
        out.line("curl.exe could not be run: %s", t::curl_path().c_str());
        return;
    }
    std::string version = t::joined(pieces);
    version.resize(std::min(version.find(" ("), version.size()));

    // GET, with the response head
    code = t::run(curl + " -sS -D - " + base + "/hello", pieces);
    std::string text = t::joined(pieces);
    CHECK_EQ(code, 0);
    CHECK(text.rfind("HTTP/1.1 200 OK\r\n", 0) == 0);
    CHECK(text.find("Content-Length: 5\r\n") != std::string::npos);
    CHECK(ends_with(text, "\r\n\r\nhello"));

    // POST of a small JSON body
    const std::string json = "{\"model\":\"qwen4\",\"messages\":[{\"role\":\"user\",\"content\":\"hi \\\"there\\\"\"}],\"stream\":true}";
    const std::string json_file = temp_file("small.json", json);
    code = t::run(curl + " -sS -H \"Content-Type: application/json\" --data-binary \"@" + json_file + "\" " + base + "/echo",
                  pieces);
    CHECK_EQ(code, 0);
    CHECK_EQ(t::joined(pieces), json);

    // POST of 2 MiB: curl asks with Expect: 100-continue and waits for the go-ahead
    const std::string big_file = temp_file("big.bin", std::string_view(g_blob.data(), 2u << 20));
    const std::string expected = hash_text(g_blob.data(), 2u << 20);
    code = t::run(curl + " -sS -D - -H \"Expect: 100-continue\" -H \"Content-Type: application/octet-stream\" --data-binary \"@" +
                      big_file + "\" " + base + "/hash",
                  pieces);
    text = t::joined(pieces);
    CHECK_EQ(code, 0);
    CHECK(text.rfind("HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200 OK\r\n", 0) == 0);
    CHECK(ends_with(text, expected));

    // the same body, chunked by curl
    code = t::run(curl + " -sS -H \"Transfer-Encoding: chunked\" -H \"Expect:\" --data-binary \"@" + big_file + "\" " + base +
                      "/hash",
                  pieces);
    CHECK_EQ(code, 0);
    CHECK_EQ(t::joined(pieces), expected);

    // a stream with -N: the events must come out of curl while the handler is still sending
    code = t::run(curl + " -sS -N \"" + base + "/events?n=10&gap=50000\"", pieces);
    text = t::joined(pieces);
    CHECK_EQ(code, 0);
    int events = 0;
    for (size_t at = 0; (at = text.find("data: {\"seq\":", at)) != std::string::npos; ++at) ++events;
    CHECK_EQ(events, 10);
    CHECK(ends_with(text, "data: [DONE]\n\n"));
    const double spread = pieces.empty() ? 0 : pieces.back().at_ms - pieces.front().at_ms;
    CHECK(pieces.size() >= 5);
    CHECK(spread > 300);  // ten events 50 ms apart: the first came out long before the last
    const size_t stream_pieces = pieces.size();

    // HEAD
    code = t::run(curl + " -sS -I " + base + "/hello", pieces);
    text = t::joined(pieces);
    CHECK_EQ(code, 0);
    CHECK(text.rfind("HTTP/1.1 200 OK\r\n", 0) == 0 && text.find("Content-Length: 5\r\n") != std::string::npos);

    // two requests in one run: curl must be able to use the connection again
    const Stats before = g_main->stats();
    code = t::run(curl + " -sS " + base + "/hello " + base + "/v1/models", pieces);
    CHECK_EQ(code, 0);
    CHECK_EQ(t::joined(pieces), "hellolist");
    const Stats after = g_main->stats();
    CHECK_EQ(after.accepted - before.accepted, 1ull);
    CHECK_EQ(after.requests - before.requests, 2ull);

    // HTTP/1.0: the stream ends with the connection
    code = t::run(curl + " -sS -N --http1.0 \"" + base + "/events?n=5&gap=1000\"", pieces);
    text = t::joined(pieces);
    CHECK_EQ(code, 0);
    CHECK(ends_with(text, "data: [DONE]\n\n"));

    // an error status, and a stream that the handler gives up: curl must notice
    code = t::run(curl + " -sS -o " + t::kNowhere + " -w %{http_code} " + base + "/nope", pieces);
    CHECK_EQ(code, 0);
    CHECK_EQ(t::joined(pieces), "404");
    code = t::run(curl + " -sS " + base + "/abort", pieces);
    CHECK_EQ(code, 18);  // curl: "transfer closed with outstanding read data remaining"
    CHECK(t::joined(pieces).find("partial") != std::string::npos);  // what was sent before abort() arrived

    // with a key
    Config cfg;
    cfg.api_key = "curl-key";
    const auto keyed = start(cfg);
    const std::string keyed_base = "http://127.0.0.1:" + std::to_string(keyed->port());
    int key_code = t::run(curl + " -sS -o " + t::kNowhere + " -w %{http_code} " + keyed_base + "/hello", pieces);
    CHECK_EQ(key_code, 0);
    CHECK_EQ(t::joined(pieces), "401");
    key_code = t::run(curl + " -sS -H \"Authorization: Bearer curl-key\" " + keyed_base + "/hello", pieces);
    CHECK_EQ(key_code, 0);
    CHECK_EQ(t::joined(pieces), "hello");

#ifdef _WIN32
    DeleteFileA(json_file.c_str());
    DeleteFileA(big_file.c_str());
#else
    unlink(json_file.c_str());
    unlink(big_file.c_str());
#endif
    out.line("%s: GET with head, POST of JSON, POST of 2 MiB with Expect: 100-continue, the same chunked,", version.c_str());
    out.line("HEAD, two requests on one connection, HTTP/1.0, 404, bearer key; a stream with -N came out in %zu pieces",
             stream_pieces);
    out.line("over %.0f ms while the handler was sending; an aborted stream makes curl fail with code %d", spread, code);
}

// ---------------------------------------------------------------------------------------------------------------

struct Test {
    const char* name;
    const char* what;
    void (*run)(Out&);
    void (*begin)();  // called before all tests, for one whose waiting runs beside the others
};

const Test kTests[] = {
    {"parser", "request heads, chunk framing and percent-decoding without sockets", test_parser, nullptr},
    {"basic", "requests, responses and routing", test_basic, nullptr},
    {"keepalive", "many requests on one connection, and one connection per request", test_keepalive, nullptr},
    {"big", "64 MiB bodies in both directions", test_big, nullptr},
    {"chunked", "chunked request bodies", test_chunked, nullptr},
    {"pipelined", "pipelined requests", test_pipelined, nullptr},
    {"expect", "Expect: 100-continue", test_expect, nullptr},
    {"auth", "the bearer key", test_auth, nullptr},
    {"config", "extra headers, refused settings, configured limits", test_config, nullptr},
    {"stream", "streamed responses, and the delay of an event", test_stream, nullptr},
    {"disconnect", "a client that goes away during a stream", test_disconnect, nullptr},
    {"malformed", "malformed and oversized requests", test_malformed, nullptr},
    {"fuzz", "mutated requests over sockets", test_fuzz, nullptr},
    {"timeouts", "idle, stalled and deaf clients", test_timeouts, nullptr},
    {"concurrency", "32 connections at once", test_concurrency, nullptr},
    {"limits", "more connections than allowed", test_limits, nullptr},
    {"shutdown", "shutdown while requests are in flight", test_shutdown, nullptr},
    {"localhost", "IPv4 and IPv6 loopback", test_localhost, nullptr},
    {"attack", "the reviewer's attacks: limits to the byte, smuggling, floods, churn, threads, stop", test_attack, nullptr},
    {"curl", "curl.exe as the client", test_curl, nullptr},
    {"slow", "a client that sends one byte per 100 ms (ran beside the tests above)", test_slow, slow_begin},
};

#ifdef _WIN32
DWORD WINAPI watchdog(void*) {
    Sleep(90000);
    std::printf("\nFAILED: the tests did not end within 90 s\n");
    std::fflush(stdout);
    ExitProcess(1);
}
#else
void* watchdog(void*) {
    t::sleep_ms(90000);
    std::printf("\nFAILED: the tests did not end within 90 s\n");
    std::fflush(stdout);
    _exit(1);
}
#endif

}  // namespace

int main(int argc, char** argv) {
    const char* filter = argc > 1 ? argv[1] : "";
    bool high = true;
    if (std::strcmp(argv[argc - 1], "normal") == 0) {
        high = false;
        if (argc == 2) filter = "";
    }
    // Server and clients share this process, and the times measured here are meant to be theirs. When other
    // programs keep every core busy, each wake-up of a thread at normal priority waits for a scheduler quantum
    // (15 ms and more); at high priority the tests see the machine as if it were idle.
#ifdef _WIN32
    if (high) SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    std::setvbuf(stdout, nullptr, _IOFBF, 1 << 16);
    CloseHandle(CreateThread(nullptr, 0, watchdog, nullptr, 0, nullptr));
    WSADATA wsa;
    WSAStartup(MAKEWORD(2, 2), &wsa);
#else
    // A higher priority is a lower nice value, which every thread started from here on inherits. Linux grants it
    // only to root or within RLIMIT_NICE; when it is refused, the tests run at normal priority and say so.
    if (high && setpriority(PRIO_PROCESS, 0, -10) != 0) high = false;
    std::setvbuf(stdout, nullptr, _IOFBF, 1 << 16);
    pthread_t dog;
    if (pthread_create(&dog, nullptr, watchdog, nullptr) == 0) pthread_detach(dog);
#endif
    const int64_t t0 = ticks();
    const t::Load run_load = t::Load::now();

    g_blob.resize(64u << 20);
    t::Rng rng(1);
    for (size_t i = 0; i < g_blob.size(); i += 8) {
        const uint64_t v = rng.next();
        std::memcpy(g_blob.data() + i, &v, 8);
    }

    auto main_server = start(Config{});
    g_main = main_server.get();
    g_port = main_server->port();
    std::printf("net_tests: fp4::net::Server on 127.0.0.1:%u, and on further ports with other settings; this process\n"
                "runs at %s priority\n", g_port, high ? "high" : "normal");
    std::fflush(stdout);

    for (const Test& test : kTests)
        if (std::strstr(test.name, filter) != nullptr && test.begin != nullptr) test.begin();
    int ran = 0;
    for (const Test& test : kTests) {
        if (std::strstr(test.name, filter) == nullptr) continue;
        ++ran;
        std::printf("[%s] %s\n", test.name, test.what);
        std::fflush(stdout);
        Out out;
        const int failed_before = t::g_failed.load();
        const int64_t started = ticks();
        const t::Load load = t::Load::now();
        test.run(out);
        const t::Cores cores = t::cores_since(load);
        const double ms = ms_since(started);
        std::printf("%s    %s (%.0f ms", out.text.c_str(), t::g_failed.load() == failed_before ? "ok" : "FAILED", ms);
        // the counters behind this tick 64 times a second: no use for a short test
        if (ms >= 400) std::printf("; cores busy meanwhile: %.1f here, %.1f in other programs", cores.own, cores.others);
        std::printf(")\n");
        std::fflush(stdout);
    }
    const Stats stats = main_server->stats();
    const int64_t t_stop = ticks();
    main_server->stop(1000);
    const double stop_ms = ms_since(t_stop);
    std::printf("main server: %llu connections, %llu requests, %llu of them answered with an error by the server itself;\n"
                "    stop() of the idle server took %.2f ms\n",
                static_cast<unsigned long long>(stats.accepted), static_cast<unsigned long long>(stats.requests),
                static_cast<unsigned long long>(stats.errors), stop_ms);
    main_server.reset();
#ifdef _WIN32
    WSACleanup();
#endif

    const int failed = t::g_failed.load();
    const t::Cores cores = t::cores_since(run_load);
#ifdef _WIN32
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    std::printf("machine: %lu cores; on average %.1f busy with these tests and %.1f with other programs\n",
                info.dwNumberOfProcessors, cores.own, cores.others);
#else
    std::printf("machine: %ld cores; on average %.1f busy with these tests and %.1f with other programs\n",
                sysconf(_SC_NPROCESSORS_ONLN), cores.own, cores.others);
#endif
    std::printf("%s: %d tests, %d checks, %d failed, %.1f s\n", failed == 0 && ran > 0 ? "PASSED" : "FAILED", ran,
                t::g_checks.load(), failed, ms_since(t0) / 1000);
    return failed == 0 && ran > 0 ? 0 : 1;
}
