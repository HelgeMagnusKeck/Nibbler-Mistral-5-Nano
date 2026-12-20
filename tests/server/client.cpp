// client.cpp - the test client of client.h.
#include "tests/server/client.h"

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <strings.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <csignal>
#endif

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>

namespace fp4::server::test {

namespace {

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

#ifdef _WIN32
SOCKET connect_to(uint16_t port) {
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return s;
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(s, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0) {
        closesocket(s);
        return INVALID_SOCKET;
    }
    BOOL one = TRUE;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof one);
    return s;
}

bool send_all(SOCKET s, std::string_view data) {
    while (!data.empty()) {
        const int n = send(s, data.data(), static_cast<int>(std::min<size_t>(data.size(), size_t{1} << 20)), 0);
        if (n <= 0) return false;
        data.remove_prefix(static_cast<size_t>(n));
    }
    return true;
}
#else
// -1: no connection.
int connect_to(uint16_t port) {
    const int s = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, IPPROTO_TCP);
    if (s < 0) return -1;
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(s, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0) {
        close(s);
        return -1;
    }
    const int one = 1;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    return s;
}

bool send_all(int s, std::string_view data) {
    while (!data.empty()) {
        const ssize_t n = send(s, data.data(), data.size(), MSG_NOSIGNAL);   // a closed peer is an error, not SIGPIPE
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        data.remove_prefix(static_cast<size_t>(n));
    }
    return true;
}
#endif

std::string request_text(std::string_view method, std::string_view path, std::string_view body, std::string_view extra) {
    std::string r;
    r.reserve(body.size() + 256);
    // `extra` may carry its own Host or Content-Type (the Host and Origin checks): then the default is left out.
    auto has = [&](std::string_view name) {
        for (size_t at = 0; at < extra.size();) {
            const size_t e = extra.find("\r\n", at);
            const std::string_view line = extra.substr(at, e == std::string_view::npos ? std::string_view::npos : e - at);
#ifdef _MSC_VER
            if (line.size() > name.size() && line[name.size()] == ':' && _strnicmp(line.data(), name.data(), name.size()) == 0)
                return true;
#else
            if (line.size() > name.size() && line[name.size()] == ':' && strncasecmp(line.data(), name.data(), name.size()) == 0)
                return true;
#endif
            if (e == std::string_view::npos) break;
            at = e + 2;
        }
        return false;
    };
    r.append(method).append(" ").append(path).append(" HTTP/1.1\r\n");
    if (!has("Host")) r += "Host: 127.0.0.1\r\n";
    r += "Connection: close\r\n";
    if (!body.empty() || method == "POST") {
        if (!has("Content-Type")) r += "Content-Type: application/json\r\n";
        r += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    }
    r.append(extra).append("\r\n").append(body);
    return r;
}

std::string lower(std::string_view s) {
    std::string out(s);
    for (char& c : out)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    return out;
}

}  // namespace

std::string HttpResult::header(std::string_view name) const {
    const std::string n = lower(name);
    for (const auto& [k, v] : headers)
        if (k == n) return v;
    return {};
}

#ifdef _WIN32
void net_init() {
    WSADATA w;
    WSAStartup(MAKEWORD(2, 2), &w);
}
#else
// The servers under test run in this process: as nibbler's main() does, a write to a connection the other side
// closed must fail with an error, not end the process.
void net_init() { std::signal(SIGPIPE, SIG_IGN); }
#endif

Stream::~Stream() { close(); }

bool Stream::open(uint16_t port, std::string_view method, std::string_view path, std::string_view body,
                  std::string_view extra) {
    close();
    raw_.clear();
    head_.clear();
    body_.clear();
    status_ = 0;
    head_done_ = chunked_ = complete_ = closed_ = false;
    pos_ = 0;
    length_ = -1;
#ifdef _WIN32
    const SOCKET s = connect_to(port);
    if (s == INVALID_SOCKET) return false;
    sock_ = s;
#else
    const int s = connect_to(port);
    if (s < 0) return false;
    sock_ = static_cast<uintptr_t>(s);
#endif
    return send_all(s, request_text(method, path, body, extra));
}

bool Stream::parse() {
    if (!head_done_) {
        const size_t e = raw_.find("\r\n\r\n");
        if (e == std::string::npos) return true;
        head_ = raw_.substr(0, e);
        head_done_ = true;
        pos_ = e + 4;
        if (head_.size() > 12) status_ = std::atoi(head_.c_str() + 9);
        const std::string h = lower(head_);
        chunked_ = h.find("\r\ntransfer-encoding: chunked") != std::string::npos;
        const size_t cl = h.find("\r\ncontent-length:");
        if (cl != std::string::npos) length_ = std::atoll(h.c_str() + cl + 17);
    }
    if (chunked_) {
        for (;;) {
            const size_t le = raw_.find("\r\n", pos_);
            if (le == std::string::npos) return true;
            const size_t size = std::strtoull(raw_.c_str() + pos_, nullptr, 16);
            if (raw_.size() < le + 2 + size + 2) return true;
            if (size == 0) {
                complete_ = true;
                return false;
            }
            body_.append(raw_, le + 2, size);
            pos_ = le + 2 + size + 2;
        }
    }
    if (pos_ < raw_.size()) {
        body_.append(raw_, pos_, std::string::npos);
        pos_ = raw_.size();
    }
    if (length_ >= 0 && static_cast<int64_t>(body_.size()) >= length_) {
        complete_ = true;
        return false;
    }
    return true;
}

bool Stream::pump(uint32_t timeout_ms) {
    if (sock_ == ~uintptr_t{0} || closed_ || complete_) return false;
#ifdef _WIN32
    const SOCKET s = static_cast<SOCKET>(sock_);
    fd_set set;
    FD_ZERO(&set);
    FD_SET(s, &set);
    timeval tv{static_cast<long>(timeout_ms / 1000), static_cast<long>((timeout_ms % 1000) * 1000)};
    const int r = select(0, &set, nullptr, nullptr, &tv);
    if (r == 0) return true;   // nothing yet
    if (r < 0) return false;
    char buf[65536];
    const int n = recv(s, buf, sizeof buf, 0);
#else
    const int s = static_cast<int>(sock_);
    pollfd p{s, POLLIN, 0};
    const int r = poll(&p, 1, static_cast<int>(timeout_ms));
    if (r == 0 || (r < 0 && errno == EINTR)) return true;   // nothing yet
    if (r < 0) return false;
    char buf[65536];
    const ssize_t n = recv(s, buf, sizeof buf, 0);
#endif
    if (n <= 0) {
        closed_ = true;
        if (!chunked_ && length_ < 0 && head_done_) complete_ = true;   // HTTP/1.0 style: ends with the close
        return false;
    }
    raw_.append(buf, static_cast<size_t>(n));
    return parse();
}

bool Stream::finish(uint32_t timeout_ms) {
    const double end = now_ms() + timeout_ms;
    while (!complete_ && !closed_) {
        const double left = end - now_ms();
        if (left <= 0) break;
        pump(static_cast<uint32_t>(std::min(left, 200.0)) + 1);
    }
    return complete_;
}

void Stream::close() {
    if (sock_ == ~uintptr_t{0}) return;
#ifdef _WIN32
    closesocket(static_cast<SOCKET>(sock_));
#else
    ::close(static_cast<int>(sock_));
#endif
    sock_ = ~uintptr_t{0};
}

void Stream::reset() {
    if (sock_ == ~uintptr_t{0}) return;
    linger l{1, 0};
#ifdef _WIN32
    setsockopt(static_cast<SOCKET>(sock_), SOL_SOCKET, SO_LINGER, reinterpret_cast<const char*>(&l), sizeof l);
#else
    setsockopt(static_cast<int>(sock_), SOL_SOCKET, SO_LINGER, &l, sizeof l);
#endif
    close();
}

HttpResult request(uint16_t port, std::string_view method, std::string_view path, std::string_view body,
                   std::string_view extra, uint32_t timeout_ms) {
    HttpResult res;
    const double t0 = now_ms();
    Stream st;
    if (!st.open(port, method, path, body, extra)) return res;
    st.finish(timeout_ms);
    res.ms = now_ms() - t0;
    if (!st.complete() && method != "HEAD") return res;
    res.status = st.status();
    res.body = st.body();
    const std::string& h = st.head();
    size_t at = h.find("\r\n");
    while (at != std::string::npos) {
        const size_t e = h.find("\r\n", at + 2);
        const std::string line = h.substr(at + 2, e == std::string::npos ? std::string::npos : e - at - 2);
        const size_t c = line.find(':');
        if (c != std::string::npos) {
            size_t v = c + 1;
            while (v < line.size() && line[v] == ' ') ++v;
            res.headers.emplace_back(lower(line.substr(0, c)), line.substr(v));
        }
        at = e;
    }
    return res;
}

Sse parse_sse(std::string_view body) {
    Sse out;
    size_t at = 0;
    while (at < body.size()) {
        const size_t e = body.find("\n\n", at);
        if (e == std::string_view::npos) {
            out.well_formed = false;   // an event without its blank line
            break;
        }
        const std::string_view ev = body.substr(at, e - at);
        at = e + 2;
        if (ev.starts_with(":")) {
            ++out.comments;
        } else if (ev.starts_with("data: ")) {
            const std::string_view d = ev.substr(6);
            if (d.find('\n') != std::string_view::npos) out.well_formed = false;
            if (d == "[DONE]") {
                out.done = true;
                if (at != body.size()) out.well_formed = false;   // [DONE] is last
            } else {
                out.data.emplace_back(d);
            }
        } else {
            out.well_formed = false;
        }
    }
    return out;
}

}  // namespace fp4::server::test
