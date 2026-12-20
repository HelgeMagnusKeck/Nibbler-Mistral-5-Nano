// http.h - the HTTP/1.1 server in front of the engine: one thread per connection on Winsock. A handler gets the
// request with its body as one contiguous buffer it may parse in place, and answers with a fixed body, with chunks
// or with server-sent events that each leave in one send. Response::cancelled() tells it, for the price of a
// load, that the client has gone away.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>

namespace fp4::net {

namespace detail {
struct Conn;
struct ServerImpl;
}  // namespace detail

enum class Method : uint8_t { kGet, kHead, kPost, kPut, kDelete, kOptions, kPatch };

struct Header {
    std::string_view name;   // lower case
    std::string_view value;  // without the blanks around it
};

// Every request body is followed by this many zero bytes, so a parser may load whole blocks past the end or rely
// on a terminating NUL.
inline constexpr size_t kBodyPadding = 64;

// Everything in a Request points into the connection's buffers and is valid until the handler returns.
struct Request {
    Method method = Method::kGet;
    uint8_t http_minor = 1;           // 1: HTTP/1.1, 0: HTTP/1.0
    std::string_view target;          // as sent: "/v1/models?limit=5"
    std::string_view path;            // "/v1/models", not percent-decoded
    std::string_view query;           // "limit=5", not percent-decoded; empty without '?'
    std::span<const Header> headers;  // in the order sent
    std::span<char> body;             // complete and contiguous, 64-byte aligned, the handler's to overwrite
    std::string_view remote;          // "127.0.0.1:50123" or "[::1]:50123"

    // Value of the first field with this name, in any case. data() == nullptr when there is none.
    std::string_view header(std::string_view name) const noexcept;
    // Undecoded value of the first "key=value" (or bare "key") of the query. data() == nullptr when there is none.
    std::string_view query_value(std::string_view key) const noexcept;
};

// The answer to one request: either send() once, or begin()/begin_events() and then write()/event() per piece.
// Every call returns false once the response cannot go on (client gone, client too slow, server stopping); the
// handler should then stop producing. One thread at a time may use a Response, and it need not be the handler's
// own thread; cancelled() alone may be called from any thread at any time until the handler returns.
class Response {
public:
    // Adds a field to a response that has not started. False if it has started, if the handler's fields exceed
    // 4 KiB or if name or value hold bytes that may not appear in a header.
    bool header(std::string_view name, std::string_view value) noexcept;

    // A complete response. Head and body leave in one send and the body is not copied.
    bool send(int status, std::string_view content_type, std::string_view body) noexcept;

    // Starts a streamed response and sends its head at once (chunked; to an HTTP/1.0 client: until close).
    bool begin(int status, std::string_view content_type) noexcept;
    // One piece of a streamed response: one chunk in one send, not copied.
    bool write(std::string_view data) noexcept;

    // Starts a text/event-stream response. event() does it with status 200 if the handler has not.
    bool begin_events(int status = 200) noexcept;
    // One server-sent event, "data: <data>" after "event: <name>" if a name is given, as one chunk in one send.
    // Data is not copied unless it holds line breaks, which are sent as the format demands (one "data:" line each).
    bool event(std::string_view data) noexcept;
    bool event(std::string_view name, std::string_view data) noexcept;

    // Ends a streamed response. Implied when the handler returns.
    bool end() noexcept;
    // Gives up in the middle of a streamed response: it stays without its final chunk and the connection is
    // closed (reset, for an HTTP/1.0 client), so the client sees that the response is incomplete.
    void abort() noexcept;

    // True once the client has closed or reset the connection (a client that only closes its sending side counts
    // as gone too) or the server is shutting down and its grace period is over. One or two loads from one cache
    // line, no system call: call it as often as you like, from any thread. See README.md for how soon it turns true.
    bool cancelled() const noexcept;

    Response(const Response&) = delete;
    Response& operator=(const Response&) = delete;

private:
    friend struct detail::Conn;
    explicit Response(detail::Conn& conn) noexcept : conn_(conn) {}
    detail::Conn& conn_;
};

// Runs on the connection's thread. It must not throw across this border; if it does anyway the client gets a 500
// (or a reset when the response had started) and the server goes on.
using Handler = std::function<void(Request&, Response&)>;

struct Config {
    // An IPv4 or IPv6 address: "127.0.0.1", "0.0.0.0" (every IPv4 interface: the LAN), "::1", "::" (every interface,
    // IPv4 and IPv6). Or "localhost" for 127.0.0.1 and ::1 together, which spares clients that try ::1 first
    // the 2 s Windows takes to refuse a connection.
    std::string address = "127.0.0.1";
    uint16_t port = 8080;        // 0: any free port; Server::port() tells which
    std::string api_key;         // not empty: every request must carry "Authorization: Bearer <api_key>"
    std::string extra_headers;   // whole lines "Name: value\r\n" for every response, e.g. CORS headers; none by default

    uint32_t max_connections = 64;          // further connections are answered 503 by the accepting thread
    uint32_t max_request_line = 8 * 1024;   // longer: 414
    uint32_t max_header_bytes = 32 * 1024;  // the whole head; longer: 431
    uint32_t max_headers = 100;             // more fields: 431
    uint64_t max_body_bytes = 256ull << 20; // larger: 413
    uint64_t keep_body_bytes = 1ull << 20;  // body memory a connection keeps for good; what a larger body needed
    uint32_t keep_body_ms = 2'000;          // beyond it is given back when no request follows within this time

    uint32_t idle_timeout_ms = 120'000;     // waiting for the first byte of a request: then the connection is closed
    uint32_t header_timeout_ms = 10'000;    // from the first byte to the end of the head, in total: then 408
    uint32_t read_timeout_ms = 30'000;      // longest wait for more bytes of a body: then 408
    uint32_t write_timeout_ms = 30'000;     // longest wait for the client to take data: then the response fails
    uint32_t linger_ms = 1'000;             // after "Connection: close": how long to wait for the client's close

    bool tcp_nodelay = true;                // off only to measure what it is worth
};

struct Stats {
    uint64_t accepted = 0;  // connections taken from the listening sockets
    uint64_t rejected = 0;  // of those, answered 503 because max_connections were open
    uint64_t requests = 0;  // request heads that parsed
    uint64_t errors = 0;    // answers with status >= 400 that the server itself gave
    uint32_t active = 0;    // connections open now
};

class Server {
public:
    explicit Server(Config config);
    ~Server();  // stop(0)

    // Registers a handler; before start() only. The path is compared byte by byte with the request's, or as a
    // prefix when it ends in '*' (an exact route wins over a prefix, a longer prefix over a shorter one).
    // HEAD goes to the GET handler with the body left out, and OPTIONS is answered with an Allow field, unless
    // they have routes of their own.
    void route(Method method, std::string_view path, Handler handler);

    // Binds, listens and starts the accepting thread. False, with error() saying why, if that is not possible.
    bool start() noexcept;
    const char* error() const noexcept;
    uint16_t port() const noexcept;

    // Stops accepting and closes connections that are between requests. Handlers that are running get grace_ms to
    // finish; after that cancelled() is true for them and their sends fail. Returns when every thread has ended,
    // which needs the handlers to return. Not to be called from a handler. A stopped server cannot start again.
    void stop(uint32_t grace_ms = 5'000) noexcept;

    Stats stats() const noexcept;

    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;

private:
    detail::ServerImpl* impl_;
};

// Decodes %XX escapes in place (and '+' to a blank if asked) and returns the new length. Escapes that are not two
// hex digits stay as they are.
size_t percent_decode(char* text, size_t size, bool plus_is_space = false) noexcept;

}  // namespace fp4::net
