// client.h - a small blocking HTTP/1.1 client over Winsock (Linux: POSIX sockets) for the server tests: whole requests, and streams read
// piece by piece (de-chunked) that a test can drop in the middle, by a close or a reset.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace fp4::server::test {

struct HttpResult {
    int status = 0;                                       // 0: no answer (connection or timeout failure)
    std::vector<std::pair<std::string, std::string>> headers;   // names lower case
    std::string body;                                     // de-chunked
    double ms = 0;                                        // from connect to the last byte
    std::string header(std::string_view name) const;
};

void net_init();

// One request on a new connection ("Connection: close"). `extra` holds whole header lines ("Name: value\r\n").
HttpResult request(uint16_t port, std::string_view method, std::string_view path, std::string_view body = {},
                   std::string_view extra = {}, uint32_t timeout_ms = 10'000);

// A request whose answer is read as it arrives.
class Stream {
public:
    Stream() = default;
    ~Stream();
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;

    bool open(uint16_t port, std::string_view method, std::string_view path, std::string_view body,
              std::string_view extra = {});
    // Reads what arrives within timeout_ms (at least one recv); appends de-chunked body bytes to body().
    // False once the connection has ended (end of body or close) or failed.
    bool pump(uint32_t timeout_ms);
    // Reads until the body is complete or the deadline passes. True if complete.
    bool finish(uint32_t timeout_ms);
    void close();   // graceful close
    void reset();   // abortive close (RST)

    int status() const { return status_; }
    const std::string& body() const { return body_; }
    const std::string& head() const { return head_; }
    bool complete() const { return complete_; }

private:
    bool parse();
    uintptr_t sock_ = ~uintptr_t{0};
    std::string raw_, head_, body_;
    int status_ = 0;
    bool head_done_ = false, chunked_ = false, complete_ = false, closed_ = false;
    size_t pos_ = 0;           // parse position in raw_ after the head
    int64_t length_ = -1;      // Content-Length, -1 unknown
};

// Server-sent events: the "data: " payloads in order; comments (": keep-alive") counted.
struct Sse {
    std::vector<std::string> data;
    int comments = 0;
    bool done = false;   // a "data: [DONE]" was seen (not in `data`)
    bool well_formed = true;
};
Sse parse_sse(std::string_view body);

}  // namespace fp4::server::test
