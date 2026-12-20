// server.cpp - sockets, threads and the life of a connection: read a head, check it, read the body, run the
// handler, send the answer. All socket I/O is overlapped with an event, so that every wait has a deadline and ends
// when the server stops, and so that only the connection's own thread ever touches its socket. The read that waits
// for the client's next bytes while a handler runs is also what tells the handler that the client has gone.
//
// On Linux (the #else sides) the sockets are non-blocking: an operation is tried at once, and only when it cannot
// go on does the thread wait in poll(), for the socket and for an eventfd that stop() makes readable. No read is
// in flight while a handler runs. Instead every connection's socket is in the accepting thread's epoll for a single
// event, the client's FIN or a reset, and that thread sets the flag that cancelled() reads.
#include "src/net/http.h"
#include "src/net/parse.h"

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#else
#include "src/sys/linux.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <new>
#include <string>
#include <vector>

namespace fp4::net {
namespace detail {
namespace {

constexpr uint32_t kWindow = 64 * 1024;      // room behind the longest head for bytes read ahead
constexpr uint32_t kLowSpace = 4 * 1024;     // less free room than this: move the unparsed bytes down first
constexpr uint32_t kMaxRecv = 1u << 20;      // one receive of a body
constexpr uint32_t kSendSlice = 1u << 20;    // one send of a long body, so the write timeout means "no progress"
constexpr uint32_t kHeaderRoom = 4 * 1024;   // fields a handler may add to a response
constexpr uint32_t kMaxContentType = 256;
constexpr uint32_t kFixedHead = 512;         // status line and the fields the server writes itself
constexpr uint64_t kCommitStep = 64 * 1024;  // the body buffer grows and shrinks in these steps
constexpr size_t kMaxEvent = 1u << 30;       // WSABUF lengths are 32 bits
constexpr uint32_t kMaxParked = 16;          // refused connections waiting to be closed
constexpr uint32_t kParkMs = 500;
constexpr int kSilent = -1;                  // close the connection without an answer

enum : uint8_t { kWatchOff, kWatchArmed, kWatchGone };
enum : uint8_t { kSlotFree, kSlotRunning, kSlotDone };
enum : uint8_t { kNotStarted, kStreaming, kFinished };
enum class Io : uint8_t { kOk, kPending, kEof, kTimeout, kStop, kFull, kError };
enum class Next : uint8_t { kRequest, kClose, kLinger };

#ifdef _WIN32
inline uint64_t now_ms() noexcept { return GetTickCount64(); }

inline DWORD ms_until(uint64_t deadline) noexcept {
    const uint64_t now = now_ms();
    return deadline <= now ? 0 : static_cast<DWORD>(std::min<uint64_t>(deadline - now, 0x7fffffffu));
}
#else
inline uint64_t now_ms() noexcept { return sys::monotonic_ns() / 1'000'000; }

// As poll() and epoll_wait() take it.
inline int ms_until(uint64_t deadline) noexcept {
    const uint64_t now = now_ms();
    return deadline <= now ? 0 : static_cast<int>(std::min<uint64_t>(deadline - now, 0x7fffffffu));
}

// Waits until the socket can be read (POLLIN) or written (POLLOUT), until `stop`, one of the server's two eventfds,
// is readable, or until the deadline. kOk also for a socket with an error or a client that hung up: the call that
// follows tells which. The socket is looked at first, so bytes that have arrived are still taken while the server
// stops.
Io wait_socket(int s, short what, int stop, uint64_t deadline) noexcept {
    pollfd fds[2] = {{s, what, 0}, {stop, POLLIN, 0}};
    for (;;) {
        const int n = poll(fds, 2, ms_until(deadline));
        if (n == 0) return Io::kTimeout;
        if (n > 0) return fds[0].revents != 0 ? Io::kOk : Io::kStop;
        if (errno != EINTR) return Io::kError;
    }
}

// Makes one of the server's eventfds readable, for good: nobody ever reads it.
inline void set_event(int fd) noexcept { eventfd_write(fd, 1); }

// What an event of the accepting thread's epoll is about: one of these, or kTagConn + the connection's slot.
enum : uint64_t { kTagDrain, kTagKill, kTagListener, kTagConn };
#endif

inline uint64_t round_up(uint64_t n, uint64_t step) noexcept { return (n + step - 1) / step * step; }

inline uint8_t bit(Method m) noexcept { return static_cast<uint8_t>(1u << static_cast<unsigned>(m)); }

inline char* put(char* p, std::string_view s) noexcept {
    if (!s.empty()) std::memcpy(p, s.data(), s.size());
    return p + s.size();
}

inline char* put_number(char* p, uint64_t v) noexcept { return std::to_chars(p, p + 20, v).ptr; }

// One piece of a send that gathers several: what WSASend and sendmsg take an array of.
#ifdef _WIN32
using Piece = WSABUF;
inline Piece as_piece(const char* data, size_t size) noexcept {
    return WSABUF{static_cast<ULONG>(size), const_cast<char*>(data)};
}
#else
using Piece = iovec;
inline Piece as_piece(const char* data, size_t size) noexcept { return iovec{const_cast<char*>(data), size}; }
#endif
inline Piece as_piece(std::string_view s) noexcept { return as_piece(s.data(), s.size()); }

std::string_view reason(int status) noexcept {
    switch (status) {
    case 100: return "Continue";
    case 200: return "OK";
    case 201: return "Created";
    case 202: return "Accepted";
    case 204: return "No Content";
    case 304: return "Not Modified";
    case 400: return "Bad Request";
    case 401: return "Unauthorized";
    case 403: return "Forbidden";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 408: return "Request Timeout";
    case 409: return "Conflict";
    case 413: return "Content Too Large";
    case 414: return "URI Too Long";
    case 415: return "Unsupported Media Type";
    case 417: return "Expectation Failed";
    case 422: return "Unprocessable Content";
    case 429: return "Too Many Requests";
    case 431: return "Request Header Fields Too Large";
    case 500: return "Internal Server Error";
    case 501: return "Not Implemented";
    case 503: return "Service Unavailable";
    case 505: return "HTTP Version Not Supported";
    default: return status < 400 ? "OK" : status < 500 ? "Client Error" : "Server Error";
    }
}

// "Authorization: Bearer <key>". Every byte of the key is compared whatever the outcome, so the time taken does
// not tell where a wrong key first differs.
bool authorized(std::string_view field, std::string_view key) noexcept {
    static constexpr std::string_view kScheme = "bearer ";
    if (field.size() < kScheme.size()) return false;
    for (size_t i = 0; i < kScheme.size(); ++i)
        if ((field[i] | 0x20) != kScheme[i]) return false;
    field.remove_prefix(kScheme.size());
    while (!field.empty() && field.front() == ' ') field.remove_prefix(1);
    if (field.size() != key.size()) return false;
    unsigned diff = 0;
    for (size_t i = 0; i < key.size(); ++i)
        diff |= static_cast<unsigned>(static_cast<unsigned char>(field[i]) ^ static_cast<unsigned char>(key[i]));
    return diff == 0;
}

// The methods a path answers to, as the value of an Allow field. out needs 48 bytes.
std::string_view allow_text(uint8_t allowed, char* out) noexcept {
    static constexpr std::string_view kNames[] = {"GET", "HEAD", "POST", "PUT", "DELETE", "OPTIONS", "PATCH"};
    allowed |= bit(Method::kOptions);
    if ((allowed & bit(Method::kGet)) != 0) allowed |= bit(Method::kHead);
    char* p = out;
    for (unsigned i = 0; i < 7; ++i) {
        if ((allowed & (1u << i)) == 0) continue;
        if (p != out) p = put(p, ", ");
        p = put(p, kNames[i]);
    }
    return std::string_view(out, static_cast<size_t>(p - out));
}

struct Route {
    Method method;
    bool prefix;
    std::string path;
    Handler handler;
};

struct Parked {
#ifdef _WIN32
    SOCKET s;
#else
    int s;
#endif
    uint64_t until;
};

}  // namespace

struct ServerImpl {
    Config cfg;
    Limits limits;
    std::vector<Route> routes;
    uint8_t all_methods = 0;

    Conn* conns = nullptr;
    uint32_t in_cap = 0;        // bytes of a connection's input window
    size_t block_bytes = 0;     // one allocation per slot: window, response head, handler fields
    uint64_t body_reserve = 0;  // address space per slot for a body
    uint64_t body_keep = 0;     // of it, what stays committed between requests

#ifdef _WIN32
    SOCKET listener[2] = {INVALID_SOCKET, INVALID_SOCKET};
    HANDLE listen_ev[2] = {nullptr, nullptr};
    uint32_t listeners = 0;
    HANDLE drain_ev = nullptr;  // set by stop(): nothing new starts
    HANDLE kill_ev = nullptr;   // set when the grace period is over: sends of running handlers fail
    HANDLE accept_thread = nullptr;
#else
    int listener[2] = {-1, -1};
    uint32_t listeners = 0;
    int drain_fd = -1;  // an eventfd, readable from stop() on: nothing new starts
    int kill_fd = -1;   // an eventfd, readable once the grace period is over: sends of running handlers fail
    int watch_fd = -1;  // the accepting thread's epoll: the listeners, the two eventfds, every open connection
    pthread_t accept_thread{};
    std::atomic<uint32_t> accepting{0};  // 1 until the accepting thread has stopped accepting; stop() waits on it
#endif
    std::atomic<bool> draining{false};
    std::atomic<bool> stopped{false};
    uint16_t port = 0;
    bool wsa = false;
    bool start_called = false;
    bool started = false;
    int last_error = 0;
    char error[256] = "";

    Parked lot[kMaxParked] = {};  // the accepting thread's: connections answered 503, not yet closed
    uint32_t parked = 0;

    std::atomic<uint64_t> accepted{0};
    std::atomic<uint64_t> rejected{0};
    std::atomic<uint64_t> requests{0};
    std::atomic<uint64_t> errors{0};
    std::atomic<uint32_t> active{0};

    ~ServerImpl();
    bool fail(const char* what, int code = 0) noexcept;
    bool open_listener(int family, const char* address, uint16_t want, uint16_t& bound) noexcept;
    void close_listeners() noexcept;
    bool open_listeners() noexcept;
    const Route* find(Method method, std::string_view path, uint8_t& allowed) const noexcept;
    void accept_loop() noexcept;
#ifdef _WIN32
    void dispatch(SOCKET s, const sockaddr_storage& peer) noexcept;
    void refuse_busy(SOCKET s) noexcept;
#else
    void dispatch(int s, const sockaddr_storage& peer) noexcept;
    void refuse_busy(int s) noexcept;
#endif
    void expire_parked(bool all) noexcept;
};

#pragma warning(push)
#pragma warning(disable : 4324)  // padded for alignment: intended
struct Conn {
    // Read by cancelled() from any thread. The kernel stores the outcome of the read that is in flight into
    // rd_ov; nothing else on this cache line changes while a handler runs.
#ifdef _WIN32
    alignas(64) WSAOVERLAPPED rd_ov{};
#else
    // Linux: no read is in flight. The accepting thread sets `gone` when its epoll says that the client has closed
    // its side or that the connection is reset, and it stays set for the rest of the connection.
    alignas(64) std::atomic<bool> gone{false};
#endif
    mutable std::atomic<uint8_t> watch{kWatchOff};
    std::atomic<bool> kill{false};

    // From here on: the connection's thread only (the accepting thread while the slot is not running).
    alignas(64) ServerImpl* srv = nullptr;
#ifdef _WIN32
    SOCKET s = INVALID_SOCKET;
    HANDLE rd_ev = nullptr;
    HANDLE wr_ev = nullptr;
    WSAOVERLAPPED wr_ov{};
#else
    int s = -1;
#endif

    char* in = nullptr;       // input window: the head being served, then unparsed bytes, then room to read ahead
    uint32_t in_pos = 0;      // first unparsed byte
    uint32_t in_end = 0;      // end of the received bytes
    uint32_t floor = 0;       // bytes below belong to the head being served and stay where they are
    bool rd_pending = false;  // a receive into in[in_end..] is in flight (never on Linux)
    bool eof = false;         // the client sends no more

    char* body = nullptr;     // reserved for the largest body, committed as far as needed
    uint64_t body_committed = 0;

    Header* headers = nullptr;
    char* out = nullptr;      // response head
    char* hdr = nullptr;      // fields the handler added
    uint32_t hdr_len = 0;
    uint8_t response = kNotStarted;
    bool chunked = false;     // the streamed response is chunked (not for HTTP/1.0)
    bool head_only = false;
    bool close_after = false;
    bool broken = false;      // a send failed: nothing more can be sent
    bool aborted = false;

    Request req;
#ifdef _WIN32
    HANDLE thread = nullptr;
#else
    pthread_t thread{};
    bool has_thread = false;  // `thread` is still to be joined
#endif
    std::atomic<uint8_t> slot{kSlotFree};
    uint32_t remote_len = 0;
    char remote[72] = "";

    bool prepare(ServerImpl& server) noexcept;
    void release() noexcept;
#ifdef _WIN32
    void open(SOCKET socket, const sockaddr_storage& peer) noexcept;
#else
    void open(int socket, const sockaddr_storage& peer) noexcept;
#endif
    void run() noexcept;
    Next serve() noexcept;
    Next refuse(int status, std::string_view detail = {}) noexcept;
    void shut(bool graceful) noexcept;

    void make_room() noexcept;
    Io issue_read() noexcept;
    Io wait_read(uint64_t deadline) noexcept;
    Io fill(uint64_t deadline) noexcept;
    Io recv_into(char* to, uint32_t size, uint32_t& got, uint64_t deadline) noexcept;
    int read_head(uint32_t& head_len) noexcept;
    int read_fixed(uint64_t size) noexcept;
    int read_chunked() noexcept;
    bool body_room(uint64_t bytes) noexcept;
    void trim_body() noexcept;

    void arm_watch() noexcept;
#ifdef _WIN32
    bool resolve_watch() const noexcept;
#endif
    bool cancelled() const noexcept;

#ifdef _WIN32
    bool send_bufs(WSABUF* bufs, DWORD count) noexcept;
#else
    bool send_bufs(Piece* bufs, uint32_t count) noexcept;
#endif
    uint32_t format_head(int status, std::string_view type, bool with_length, uint64_t length, bool events) noexcept;
    bool add_header(std::string_view name, std::string_view value) noexcept;
    bool send(int status, std::string_view type, std::string_view content) noexcept;
    bool begin(int status, std::string_view type, bool events) noexcept;
    bool write(std::string_view data) noexcept;
    bool event(std::string_view name, std::string_view data) noexcept;
    bool event_lines(std::string_view name, std::string_view data) noexcept;
    bool end() noexcept;
    void abort() noexcept;
    void answer(int status, uint8_t allowed, std::string_view detail = {}) noexcept;
};
#pragma warning(pop)

// ---------------------------------------------------------------------------------------------------------------
// Receiving

// Makes room at the end of the window by moving the unparsed bytes down to the floor. Only without a read in
// flight: that read's bytes will land where the window ended when it was started.
void Conn::make_room() noexcept {
    if (rd_pending) return;
    if (in_pos == in_end) {
        in_pos = in_end = floor;
    } else if (in_pos > floor && srv->in_cap - in_end < kLowSpace) {
        const uint32_t n = in_end - in_pos;
        std::memmove(in + floor, in + in_pos, n);
        in_pos = floor;
        in_end = floor + n;
    }
}

#ifdef _WIN32
// Starts a receive into the free end of the window. kOk and kEof: it completed at once.
Io Conn::issue_read() noexcept {
    make_room();
    const uint32_t space = srv->in_cap - in_end;
    if (space == 0) return Io::kFull;
    WSABUF buf{space, in + in_end};
    DWORD n = 0;
    DWORD flags = 0;
    if (WSARecv(s, &buf, 1, &n, &flags, &rd_ov, nullptr) == 0) {
        if (n == 0) {
            eof = true;
            return Io::kEof;
        }
        in_end += n;
        return Io::kOk;
    }
    if (WSAGetLastError() == WSA_IO_PENDING) {
        rd_pending = true;
        return Io::kPending;
    }
    eof = true;
    return Io::kError;
}

// Waits for the receive in flight. On kTimeout and kStop it stays in flight; shut() cancels it.
Io Conn::wait_read(uint64_t deadline) noexcept {
    for (;;) {
        const HANDLE handles[2] = {rd_ev, srv->drain_ev};
        const DWORD w = WaitForMultipleObjects(2, handles, FALSE, ms_until(deadline));
        if (w == WAIT_TIMEOUT) return Io::kTimeout;
        if (w != WAIT_OBJECT_0) return Io::kStop;
        DWORD n = 0;
        DWORD flags = 0;
        if (WSAGetOverlappedResult(s, &rd_ov, &n, FALSE, &flags)) {
            rd_pending = false;
            if (n == 0) {
                eof = true;
                return Io::kEof;
            }
            in_end += n;
            return Io::kOk;
        }
        // The kernel stores the result before it sets the event, so "incomplete" cannot happen here. Should it
        // ever, wait again; resetting the event instead could lose the completion.
        if (WSAGetLastError() == WSA_IO_INCOMPLETE) {
            Sleep(1);
            continue;
        }
        rd_pending = false;
        eof = true;
        return Io::kError;
    }
}
#else
// Takes what has arrived into the free end of the window. kPending: nothing has. Unlike on Windows no read is in
// flight then (rd_pending stays false); wait_read() waits for the socket and takes the bytes.
Io Conn::issue_read() noexcept {
    make_room();
    const uint32_t space = srv->in_cap - in_end;
    if (space == 0) return Io::kFull;
    for (;;) {
        const ssize_t n = recv(s, in + in_end, space, 0);
        if (n > 0) {
            in_end += static_cast<uint32_t>(n);
            return Io::kOk;
        }
        if (n == 0) {
            eof = true;
            return Io::kEof;
        }
        if (errno == EINTR) continue;
        if (errno == EAGAIN) return Io::kPending;
        eof = true;
        return Io::kError;
    }
}

// Waits until the socket has bytes, or its end, and takes them.
Io Conn::wait_read(uint64_t deadline) noexcept {
    for (;;) {
        const Io w = wait_socket(s, POLLIN, srv->drain_fd, deadline);
        if (w != Io::kOk) {
            if (w == Io::kError) eof = true;
            return w;
        }
        const Io r = issue_read();
        if (r != Io::kPending) return r;  // kPending: woken for nothing
    }
}
#endif

// More bytes into the window: kOk when in_end has grown.
Io Conn::fill(uint64_t deadline) noexcept {
    if (!rd_pending) {
        if (eof) return Io::kEof;
        const Io r = issue_read();
        if (r != Io::kPending) return r;
    }
    return wait_read(deadline);
}

#ifdef _WIN32
// Receives straight into a body. Needs the window empty and no read in flight. Unlike fill() it leaves nothing in
// flight: the destination may be decommitted afterwards.
Io Conn::recv_into(char* to, uint32_t size, uint32_t& got, uint64_t deadline) noexcept {
    WSABUF buf{size, to};
    DWORD n = 0;
    DWORD flags = 0;
    if (WSARecv(s, &buf, 1, &n, &flags, &rd_ov, nullptr) != 0) {
        if (WSAGetLastError() != WSA_IO_PENDING) {
            eof = true;
            return Io::kError;
        }
        const HANDLE handles[2] = {rd_ev, srv->drain_ev};
        const DWORD w = WaitForMultipleObjects(2, handles, FALSE, ms_until(deadline));
        if (w != WAIT_OBJECT_0) CancelIoEx(reinterpret_cast<HANDLE>(s), &rd_ov);
        const BOOL ok = WSAGetOverlappedResult(s, &rd_ov, &n, TRUE, &flags);
        if (w != WAIT_OBJECT_0) return w == WAIT_TIMEOUT ? Io::kTimeout : Io::kStop;
        if (!ok) {
            eof = true;
            return Io::kError;
        }
    }
    if (n == 0) {
        eof = true;
        return Io::kEof;
    }
    got = n;
    return Io::kOk;
}
#else
// Receives straight into a body. Needs the window empty.
Io Conn::recv_into(char* to, uint32_t size, uint32_t& got, uint64_t deadline) noexcept {
    for (;;) {
        const ssize_t n = recv(s, to, size, 0);
        if (n > 0) {
            got = static_cast<uint32_t>(n);
            return Io::kOk;
        }
        if (n == 0) {
            eof = true;
            return Io::kEof;
        }
        if (errno == EINTR) continue;
        if (errno != EAGAIN) {
            eof = true;
            return Io::kError;
        }
        const Io w = wait_socket(s, POLLIN, srv->drain_fd, deadline);
        if (w != Io::kOk) {
            if (w == Io::kError) eof = true;
            return w;
        }
    }
}
#endif

// Reads until the window holds a complete head at in_pos. Returns 0, an HTTP status, or kSilent.
int Conn::read_head(uint32_t& head_len) noexcept {
    const Config& cfg = srv->cfg;
    uint64_t deadline = now_ms() + cfg.idle_timeout_ms;
    // The memory of a large body stays for the next request (committing it anew costs more than receiving into
    // it) and is given back when none comes soon.
    uint64_t trim_at = body_committed > srv->body_keep ? now_ms() + cfg.keep_body_ms : UINT64_MAX;
    bool started = false;
    HeadScan scan;
    for (;;) {
        if (!started) {
            // RFC 9112 2.2: empty lines before a request line are ignored.
            while (in_end - in_pos >= 2 && in[in_pos] == '\r' && in[in_pos + 1] == '\n') in_pos += 2;
            const uint32_t have = in_end - in_pos;
            if (have >= 2 || (have == 1 && in[in_pos] != '\r')) {
                started = true;  // from the first byte the client has header_timeout_ms for the whole head
                deadline = now_ms() + cfg.header_timeout_ms;
            }
        }
        if (started) {
            const int r = find_head_end(in + in_pos, in_end - in_pos, srv->limits, scan);
            if (r > 0) {
                head_len = static_cast<uint32_t>(r);
                return 0;
            }
            if (r < 0) return -r;
        }
        switch (fill(std::min(deadline, trim_at))) {
        case Io::kOk: break;
        case Io::kEof: return started ? 400 : kSilent;
        case Io::kTimeout:
            if (trim_at != UINT64_MAX) {  // the read stays in flight: it goes into the window, not into the body
                trim_body();
                trim_at = UINT64_MAX;
                break;
            }
            return started ? 408 : kSilent;
        case Io::kStop: return started ? 503 : kSilent;
        default: return kSilent;
        }
    }
}

// Commits the body buffer up to `bytes`.
bool Conn::body_room(uint64_t bytes) noexcept {
    if (bytes <= body_committed) return true;
    if (bytes > srv->body_reserve) return false;
    // At least double, so that a chunked body of unknown length commits in few steps.
    uint64_t target = std::max(round_up(bytes, kCommitStep), std::min(body_committed * 2, srv->body_reserve));
#ifdef _WIN32
    if (VirtualAlloc(body + body_committed, target - body_committed, MEM_COMMIT, PAGE_READWRITE) == nullptr) {
        target = round_up(bytes, kCommitStep);
        if (VirtualAlloc(body + body_committed, target - body_committed, MEM_COMMIT, PAGE_READWRITE) == nullptr)
            return false;
    }
#else
    // The reserved pages become usable, and from here on they count as this process's memory where the kernel
    // keeps such a count. Each page is taken from the system when it is first written to.
    if (mprotect(body + body_committed, target - body_committed, PROT_READ | PROT_WRITE) != 0) {
        target = round_up(bytes, kCommitStep);
        if (mprotect(body + body_committed, target - body_committed, PROT_READ | PROT_WRITE) != 0) return false;
    }
#endif
    body_committed = target;
    return true;
}

// Gives back what a large body needed beyond what a connection keeps.
void Conn::trim_body() noexcept {
    if (body_committed <= srv->body_keep) return;
#ifdef _WIN32
    VirtualFree(body + srv->body_keep, body_committed - srv->body_keep, MEM_DECOMMIT);
#else
    // Mapping the range anew drops its pages and leaves reserved address space, as before body_room(), in one call.
    if (mmap(body + srv->body_keep, body_committed - srv->body_keep, PROT_NONE,
             MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0) == MAP_FAILED)
        return;  // out of something: the memory stays as it is
#endif
    body_committed = srv->body_keep;
}

// A body of known length: what the window holds is copied (at most one window), the rest is received in place.
// Memory is committed as the bytes arrive, not as they are announced: a Content-Length alone costs nothing.
int Conn::read_fixed(uint64_t size) noexcept {
    uint64_t got = 0;
    while (got < size) {
        if (in_pos < in_end) {
            const uint32_t take = static_cast<uint32_t>(std::min<uint64_t>(size - got, in_end - in_pos));
            if (!body_room(got + take + kBodyPadding)) return 503;
            std::memcpy(body + got, in + in_pos, take);
            got += take;
            in_pos += take;
            continue;
        }
        const uint64_t deadline = now_ms() + srv->cfg.read_timeout_ms;
        Io r;
        if (rd_pending) {
            r = wait_read(deadline);  // a read started while an earlier, pipelined request ran: its bytes come first
        } else if (eof) {
            r = Io::kEof;
        } else {
            const uint32_t want = static_cast<uint32_t>(std::min<uint64_t>(size - got, kMaxRecv));
            if (!body_room(got + want + kBodyPadding)) return 503;
            uint32_t n = 0;
            r = recv_into(body + got, want, n, deadline);
            got += n;
        }
        switch (r) {
        case Io::kOk: break;
        case Io::kEof: return 400;
        case Io::kTimeout: return 408;
        case Io::kStop: return 503;
        default: return kSilent;
        }
    }
    std::memset(body + size, 0, kBodyPadding);
    req.body = std::span<char>(body, static_cast<size_t>(size));
    return 0;
}

// A chunked body: its bytes pass through the window, the payload is copied out into the body buffer.
int Conn::read_chunked() noexcept {
    const uint64_t max = srv->cfg.max_body_bytes;
    ChunkDecoder decoder;
    uint64_t size = 0;
    for (;;) {
        const char* p = in + in_pos;
        const char* const end = in + in_end;
        const Chunk c = decoder.next(p, end);
        in_pos = static_cast<uint32_t>(p - in);
        if (c == Chunk::kBad) return 400;
        if (c == Chunk::kDone) break;
        if (c == Chunk::kData) {
            if (decoder.remaining > max - size) return 413;
            if (p != end) {
                const uint32_t take = static_cast<uint32_t>(std::min<uint64_t>(decoder.remaining, end - p));
                if (!body_room(size + take + kBodyPadding)) return 503;
                std::memcpy(body + size, p, take);
                size += take;
                decoder.remaining -= take;
                in_pos += take;
                continue;
            }
        }
        switch (fill(now_ms() + srv->cfg.read_timeout_ms)) {
        case Io::kOk: break;
        case Io::kEof: return 400;
        case Io::kTimeout: return 408;
        case Io::kStop: return 503;
        default: return kSilent;
        }
    }
    std::memset(body + size, 0, kBodyPadding);
    req.body = std::span<char>(body, static_cast<size_t>(size));
    return 0;
}

// ---------------------------------------------------------------------------------------------------------------
// The watch: has the client gone while the handler runs?

#ifdef _WIN32
// Before a handler runs, a read for the client's next bytes is put in flight. It is the read that the next request
// needs anyway, and it completes with nothing when the client closes, or with an error when the connection is
// reset. Its status word is what cancelled() looks at.
void Conn::arm_watch() noexcept {
    for (;;) {
        if (rd_pending) {
            watch.store(kWatchArmed, std::memory_order_relaxed);
            return;
        }
        if (eof) {
            watch.store(kWatchGone, std::memory_order_relaxed);
            return;
        }
        if (issue_read() == Io::kFull) return;  // a window full of pipelined requests: nothing to watch with
        // kPending: armed. kOk: bytes were waiting already, look for more. kEof, kError: gone.
    }
}

// The watching read has completed: with bytes of a next request (the client is still there, but nothing watches
// any more) or with the end of the connection. Any thread may get here, several at once.
bool Conn::resolve_watch() const noexcept {
    // The kernel sets the event after it has stored both result words, so wait for it before reading the second.
    WaitForSingleObject(rd_ev, INFINITE);
    const bool gone = rd_ov.Internal != 0 || rd_ov.InternalHigh == 0;
    uint8_t expected = kWatchArmed;
    watch.compare_exchange_strong(expected, gone ? kWatchGone : kWatchOff, std::memory_order_relaxed);
    return watch.load(std::memory_order_relaxed) == kWatchGone;
}

bool Conn::cancelled() const noexcept {
    if (kill.load(std::memory_order_relaxed)) return true;
    const uint8_t w = watch.load(std::memory_order_relaxed);
    if (w != kWatchArmed) return w == kWatchGone;
    if (*static_cast<const volatile ULONG_PTR*>(&rd_ov.Internal) == static_cast<ULONG_PTR>(STATUS_PENDING))
        return false;
    return resolve_watch();
}
#else
// Nothing is put in flight before a handler runs: the socket has been in the accepting thread's epoll since the
// connection was accepted, for the one event that says the client has closed its side or the connection is reset,
// and that thread then sets `gone` (ServerImpl::accept_loop). Bytes of a next request do not raise that event, so
// a client that pipelines stays watched. cancelled() is three loads from one cache line that is written once.
void Conn::arm_watch() noexcept { watch.store(eof ? kWatchGone : kWatchArmed, std::memory_order_relaxed); }

bool Conn::cancelled() const noexcept {
    if (kill.load(std::memory_order_relaxed)) return true;
    const uint8_t w = watch.load(std::memory_order_relaxed);
    if (w != kWatchArmed) return w == kWatchGone;
    return gone.load(std::memory_order_relaxed);
}
#endif

// ---------------------------------------------------------------------------------------------------------------
// Sending

#ifdef _WIN32
// Sends all the buffers in one system call and without copying them (the array itself is used up). A full socket
// buffer makes it wait, at most write_timeout_ms or until the server gives up on its handlers.
bool Conn::send_bufs(WSABUF* bufs, DWORD count) noexcept {
    if (broken) return false;
    while (count != 0) {
        DWORD sent = 0;
        if (WSASend(s, bufs, count, &sent, 0, &wr_ov, nullptr) != 0) {
            bool ok = WSAGetLastError() == WSA_IO_PENDING;
            if (ok) {
                const HANDLE handles[2] = {wr_ev, srv->kill_ev};
                const DWORD w = WaitForMultipleObjects(2, handles, FALSE, srv->cfg.write_timeout_ms);
                if (w != WAIT_OBJECT_0) CancelIoEx(reinterpret_cast<HANDLE>(s), &wr_ov);
                DWORD flags = 0;
                ok = WSAGetOverlappedResult(s, &wr_ov, &sent, TRUE, &flags) && w == WAIT_OBJECT_0;
            }
            if (!ok) sent = 0;
        }
        if (sent == 0) {
            broken = true;
            watch.store(kWatchGone, std::memory_order_relaxed);  // whoever polls cancelled() learns it too
            return false;
        }
        // A stream socket takes everything or fails; should it ever take less, go on behind what it took.
        while (count != 0 && sent >= bufs->len) {
            sent -= bufs->len;
            ++bufs;
            --count;
        }
        if (count != 0) {
            bufs->buf += sent;
            bufs->len -= sent;
        }
    }
    return true;
}
#else
// Sends all the pieces in one system call and without copying them (the array itself is used up). A socket buffer
// that is full takes a part or nothing; this then waits for room, each time at most write_timeout_ms or until the
// server gives up on its handlers. MSG_NOSIGNAL: a client that has gone fails the send, it does not raise SIGPIPE.
bool Conn::send_bufs(Piece* bufs, uint32_t count) noexcept {
    if (broken) return false;
    msghdr message{};
    while (count != 0) {
        message.msg_iov = bufs;
        message.msg_iovlen = count;
        const ssize_t n = sendmsg(s, &message, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN &&
                wait_socket(s, POLLOUT, srv->kill_fd, now_ms() + srv->cfg.write_timeout_ms) == Io::kOk)
                continue;
            broken = true;
            watch.store(kWatchGone, std::memory_order_relaxed);  // whoever polls cancelled() learns it too
            return false;
        }
        size_t sent = static_cast<size_t>(n);
        while (count != 0 && sent >= bufs->iov_len) {
            sent -= bufs->iov_len;
            ++bufs;
            --count;
        }
        if (count != 0) {
            bufs->iov_base = static_cast<char*>(bufs->iov_base) + sent;
            bufs->iov_len -= sent;
        }
    }
    return true;
}
#endif

uint32_t Conn::format_head(int status, std::string_view type, bool with_length, uint64_t length,
                           bool events) noexcept {
    if (status < 100 || status > 999) status = 500;
    char* p = out;
    p = put(p, "HTTP/1.1 ");
    p = put_number(p, static_cast<uint64_t>(status));
    *p++ = ' ';
    p = put(p, reason(status));
    p = put(p, "\r\n");
    if (!type.empty() && valid_field_value(type, kMaxContentType)) {
        p = put(p, "Content-Type: ");
        p = put(p, type);
        p = put(p, "\r\n");
    }
    if (chunked) {
        p = put(p, "Transfer-Encoding: chunked\r\n");
    } else if (with_length) {
        p = put(p, "Content-Length: ");
        p = put_number(p, length);
        p = put(p, "\r\n");
    }
    if (events) p = put(p, "Cache-Control: no-cache\r\n");
    if (close_after) p = put(p, "Connection: close\r\n");
    p = put(p, srv->cfg.extra_headers);
    p = put(p, std::string_view(hdr, hdr_len));
    p = put(p, "\r\n");
    return static_cast<uint32_t>(p - out);
}

bool Conn::add_header(std::string_view name, std::string_view value) noexcept {
    if (response != kNotStarted || !valid_token(name) || !valid_field_value(value, kHeaderRoom)) return false;
    // The framing of a response is the server's business.
    char lowered[20] = "";
    if (name.size() < sizeof lowered) {
        for (size_t i = 0; i < name.size(); ++i) lowered[i] = static_cast<char>(name[i] | 0x20);
        const std::string_view l(lowered, name.size());
        if (l == "content-length" || l == "transfer-encoding" || l == "connection") return false;
    }
    const size_t need = name.size() + value.size() + 4;
    if (need > kHeaderRoom - hdr_len) return false;
    char* p = hdr + hdr_len;
    p = put(p, name);
    p = put(p, ": ");
    p = put(p, value);
    p = put(p, "\r\n");
    hdr_len = static_cast<uint32_t>(p - hdr);
    return true;
}

bool Conn::send(int status, std::string_view type, std::string_view content) noexcept {
    if (response != kNotStarted) return false;
    response = kFinished;
    chunked = false;
    if (srv->draining.load(std::memory_order_relaxed)) close_after = true;  // tell the client: no next request
    const bool bodiless = status < 200 || status == 204 || status == 304;
    const uint32_t head = format_head(status, type, !bodiless, content.size(), false);
    if (head_only || bodiless) content = {};
    size_t done = 0;
    do {
        const size_t part = std::min<size_t>(content.size() - done, kSendSlice);
        Piece bufs[2];
        uint32_t count = 0;
        if (done == 0) bufs[count++] = as_piece(out, head);
        if (part != 0) bufs[count++] = as_piece(content.substr(done, part));
        if (!send_bufs(bufs, count)) return false;
        done += part;
    } while (done < content.size());
    return true;
}

bool Conn::begin(int status, std::string_view type, bool events) noexcept {
    if (response != kNotStarted) return false;
    response = kFinished;
    chunked = req.http_minor >= 1;
    // HTTP/1.0 knows no chunks: the body ends where the connection ends.
    if (!chunked || srv->draining.load(std::memory_order_relaxed)) close_after = true;
    Piece buf = as_piece(out, format_head(status, type, false, 0, events));
    if (!send_bufs(&buf, 1) || head_only) return false;
    response = kStreaming;
    return true;
}

bool Conn::write(std::string_view data) noexcept {
    if (response != kStreaming) return false;
    while (!data.empty()) {
        const std::string_view piece = data.substr(0, kSendSlice);
        char size_line[20];
        Piece bufs[3];
        uint32_t count = 0;
        if (chunked) {
            char* p = std::to_chars(size_line, size_line + 16, piece.size(), 16).ptr;
            *p++ = '\r';
            *p++ = '\n';
            bufs[count++] = as_piece(size_line, static_cast<size_t>(p - size_line));
        }
        bufs[count++] = as_piece(piece);
        if (chunked) bufs[count++] = as_piece("\r\n");
        if (!send_bufs(bufs, count)) return false;
        data.remove_prefix(piece.size());
    }
    return !broken;
}

// One event as one chunk: size line and field name from the stack, name and data from where they are.
bool Conn::event(std::string_view name, std::string_view data) noexcept {
    if (response == kNotStarted && !begin(200, "text/event-stream", true)) return false;
    if (response != kStreaming || data.size() > kMaxEvent || name.size() > kMaxContentType) return false;
    if (name.find_first_of("\r\n") != std::string_view::npos) return false;
    if (!data.empty() && (std::memchr(data.data(), '\n', data.size()) != nullptr ||
                          std::memchr(data.data(), '\r', data.size()) != nullptr))
        return event_lines(name, data);

    char lead[32];
    char* p = lead;
    Piece bufs[5];
    uint32_t count = 0;
    if (chunked) {
        const size_t size = (name.empty() ? 0 : name.size() + 8) + data.size() + 8;
        p = std::to_chars(p, p + 16, size, 16).ptr;
        *p++ = '\r';
        *p++ = '\n';
    }
    if (name.empty()) {
        p = put(p, "data: ");
        bufs[count++] = as_piece(lead, static_cast<size_t>(p - lead));
    } else {
        p = put(p, "event: ");
        bufs[count++] = as_piece(lead, static_cast<size_t>(p - lead));
        bufs[count++] = as_piece(name);
        bufs[count++] = as_piece("\ndata: ");
    }
    if (!data.empty()) bufs[count++] = as_piece(data);
    bufs[count++] = as_piece(chunked ? std::string_view("\n\n\r\n") : std::string_view("\n\n"));
    return send_bufs(bufs, count);
}

// Data with line breaks: the format wants one "data:" line per line, so this event is put together in a buffer.
// Tokens of a model arrive as JSON without line breaks and never come here.
bool Conn::event_lines(std::string_view name, std::string_view data) noexcept {
    try {
        std::string text;
        text.reserve(data.size() + name.size() + 64);
        if (!name.empty()) text.append("event: ").append(name).append("\n");
        for (;;) {
            const size_t eol = data.find_first_of("\r\n");
            text.append("data: ").append(data.substr(0, eol)).append("\n");
            if (eol == std::string_view::npos) break;
            const bool crlf = data[eol] == '\r' && eol + 1 < data.size() && data[eol + 1] == '\n';
            data.remove_prefix(eol + (crlf ? 2 : 1));
        }
        text.append("\n");
        return write(text);
    } catch (...) {
        return false;
    }
}

bool Conn::end() noexcept {
    if (response != kStreaming) return false;
    response = kFinished;
    if (!chunked) return !broken;
    Piece last = as_piece("0\r\n\r\n");
    return send_bufs(&last, 1);
}

// The stream stays without its end. For a chunked body that alone tells the client (no final chunk), and what was
// sent before still arrives. A body that ends with the connection can only be marked incomplete by a reset.
void Conn::abort() noexcept {
    if (response != kStreaming) return;
    response = kFinished;
    aborted = true;
    broken = true;  // nothing more is sent
    watch.store(kWatchGone, std::memory_order_relaxed);
}

// An answer of the server's own: nothing for 2xx, else a small JSON body that says what the status says.
void Conn::answer(int status, uint8_t allowed, std::string_view detail) noexcept {
    if (status >= 400) srv->errors.fetch_add(1, std::memory_order_relaxed);
    hdr_len = 0;
    char methods[48];
    if (status == 204 || status == 405) add_header("Allow", allow_text(allowed, methods));
    if (status == 401) add_header("WWW-Authenticate", "Bearer");
    if (status < 300) {
        send(status, {}, {});
        return;
    }
    char text[200];
    char* p = put(text, "{\"error\":{\"message\":\"");
    p = put(p, reason(status));
    if (!detail.empty() && detail.size() <= 96) {
        p = put(p, ": ");
        p = put(p, detail);
    }
    p = put(p, "\",\"code\":");
    p = put_number(p, static_cast<uint64_t>(status));
    p = put(p, "}}");
    send(status, "application/json", std::string_view(text, static_cast<size_t>(p - text)));
}

// ---------------------------------------------------------------------------------------------------------------
// One connection

// The request cannot be served and the connection cannot go on: answer and close.
Next Conn::refuse(int status, std::string_view detail) noexcept {
    close_after = true;
    answer(status, 0, detail);
    return broken ? Next::kClose : Next::kLinger;
}

Next Conn::serve() noexcept {
    const Config& cfg = srv->cfg;
    floor = 0;
    hdr_len = 0;
    response = kNotStarted;
    chunked = false;
    head_only = false;
    close_after = false;
    watch.store(kWatchOff, std::memory_order_relaxed);
    req = Request{};

    uint32_t head_len = 0;
    int status = read_head(head_len);
    if (status == kSilent) return Next::kClose;
    if (status != 0) return refuse(status, status == 503 ? "shutting down" : "");
    // A request that arrived before the server began to stop but was not looked at yet is told so, not dropped.
    if (srv->draining.load(std::memory_order_relaxed)) return refuse(503, "shutting down");

    make_room();  // a head far up in the window moves down, so there is room behind it to read ahead
    Head head;
    status = parse_head(in + in_pos, head_len, srv->limits, req, headers, head);
    in_pos += head_len;
    floor = in_pos;
    if (status != 0) return refuse(status);
    srv->requests.fetch_add(1, std::memory_order_relaxed);
    req.headers = std::span<const Header>(headers, head.count);
    req.remote = std::string_view(remote, remote_len);
    close_after = head.close || req.http_minor == 0;
    head_only = req.method == Method::kHead;
    const bool has_body = head.chunked || head.content_length != 0;

    // What the head alone decides is decided before the body is read: a client that asked with
    // "Expect: 100-continue" then need not send it, and nobody uploads 256 MB to a wrong path or with a wrong key.
    const Route* route = nullptr;
    uint8_t allowed = 0;
    if (!cfg.api_key.empty() && !authorized(head.authorization, cfg.api_key)) {
        status = 401;
    } else if (req.path == "*") {
        allowed = srv->all_methods;
        status = 204;
    } else {
        route = srv->find(req.method, req.path, allowed);
        if (route == nullptr) status = allowed == 0 ? 404 : req.method == Method::kOptions ? 204 : 405;
        else if (head.content_length > cfg.max_body_bytes) status = 413;
    }
    if (status != 0) {
        if (has_body) close_after = true;  // the body is not read, so nothing can follow it on this connection
        answer(status, allowed);
        return broken ? Next::kClose : close_after ? Next::kLinger : Next::kRequest;
    }

    std::memset(body, 0, kBodyPadding);
    req.body = std::span<char>(body, 0);
    if (has_body) {
        if (head.expect_continue && in_pos == in_end) {
            Piece go = as_piece("HTTP/1.1 100 Continue\r\n\r\n");
            if (!send_bufs(&go, 1)) return Next::kClose;
        }
        status = head.chunked ? read_chunked() : read_fixed(head.content_length);
        if (status == kSilent) return Next::kClose;
        if (status != 0) return refuse(status, status == 503 ? "shutting down or out of memory" : "");
    }

    arm_watch();
    bool threw = false;
    {
        Response resp(*this);
        try {
            route->handler(req, resp);
        } catch (...) {
            threw = true;
        }
    }
    if (response == kNotStarted) answer(500, 0, threw ? "the handler threw" : "the handler sent no response");
    else if (response == kStreaming && threw) abort();
    else if (response == kStreaming) end();
    floor = 0;
    if (aborted) return chunked ? Next::kLinger : Next::kClose;
    if (broken) return Next::kClose;
    return close_after ? Next::kLinger : Next::kRequest;
}

void Conn::shut(bool graceful) noexcept {
    if (graceful && !eof) {
        // The answer is out. Close our side and wait for the client to close its own: closing while it still
        // sends would reset the connection, and a reset can take the unread answer with it. (While the server
        // stops there is no waiting: fill() returns at once, and only what has arrived already is taken.)
#ifdef _WIN32
        shutdown(s, SD_SEND);
#else
        shutdown(s, SHUT_WR);
#endif
        const uint64_t deadline = now_ms() + srv->cfg.linger_ms;
        floor = 0;
        for (;;) {
            if (!rd_pending) in_pos = in_end = 0;
            if (fill(deadline) != Io::kOk) break;
        }
    }
#ifdef _WIN32
    if (rd_pending) {
        CancelIoEx(reinterpret_cast<HANDLE>(s), &rd_ov);
        DWORD n = 0;
        DWORD flags = 0;
        WSAGetOverlappedResult(s, &rd_ov, &n, TRUE, &flags);
        rd_pending = false;
    }
#endif
    if (aborted && !chunked) {
        const linger reset{1, 0};
        setsockopt(s, SOL_SOCKET, SO_LINGER, reinterpret_cast<const char*>(&reset), sizeof reset);
    }
#ifdef _WIN32
    closesocket(s);
    s = INVALID_SOCKET;
#else
    // Out of the accepting thread's epoll before the socket is closed. Closing alone would do it too, but not while
    // a child process that is just being started still holds a copy of the socket; an event for it could then be
    // taken for the next connection in this slot.
    epoll_ctl(srv->watch_fd, EPOLL_CTL_DEL, s, nullptr);
    close(s);
    s = -1;
#endif
}

void Conn::run() noexcept {
    Next next = Next::kRequest;
    while (next == Next::kRequest) next = serve();  // ends when the server stops: read_head() then returns at once
    shut(next == Next::kLinger);
    trim_body();
    srv->active.fetch_sub(1, std::memory_order_relaxed);
    slot.store(kSlotDone, std::memory_order_release);
}

#ifdef _WIN32
// The memory of a slot is set up when the slot is first used and kept for the connections that follow.
bool Conn::prepare(ServerImpl& server) noexcept {
    if (in != nullptr) return true;
    srv = &server;
    rd_ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    wr_ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    headers = new (std::nothrow) Header[server.limits.max_headers];
    body = static_cast<char*>(VirtualAlloc(nullptr, server.body_reserve, MEM_RESERVE, PAGE_NOACCESS));
    const bool committed =
        body != nullptr && VirtualAlloc(body, server.body_keep, MEM_COMMIT, PAGE_READWRITE) != nullptr;
    char* const block =
        static_cast<char*>(VirtualAlloc(nullptr, server.block_bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
    if (rd_ev == nullptr || wr_ev == nullptr || headers == nullptr || !committed || block == nullptr) {
        if (block != nullptr) VirtualFree(block, 0, MEM_RELEASE);
        release();
        return false;
    }
    in = block;
    out = block + server.in_cap;
    hdr = out + kFixedHead + kMaxContentType + server.cfg.extra_headers.size() + kHeaderRoom;
    body_committed = server.body_keep;
    rd_ov.hEvent = rd_ev;
    wr_ov.hEvent = wr_ev;
    return true;
}

void Conn::release() noexcept {
    if (in != nullptr) VirtualFree(in, 0, MEM_RELEASE);
    if (body != nullptr) VirtualFree(body, 0, MEM_RELEASE);
    delete[] headers;
    if (rd_ev != nullptr) CloseHandle(rd_ev);
    if (wr_ev != nullptr) CloseHandle(wr_ev);
    in = nullptr;
    body = nullptr;
    headers = nullptr;
    rd_ev = nullptr;
    wr_ev = nullptr;
}
#else
// The memory of a slot is set up when the slot is first used and kept for the connections that follow.
bool Conn::prepare(ServerImpl& server) noexcept {
    if (in != nullptr) return true;
    srv = &server;
    headers = new (std::nothrow) Header[server.limits.max_headers];
    // Address space for the largest body, of which body_room() makes memory as the bytes arrive.
    void* const space =
        mmap(nullptr, server.body_reserve, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    body = space == MAP_FAILED ? nullptr : static_cast<char*>(space);
    const bool committed = body != nullptr && mprotect(body, server.body_keep, PROT_READ | PROT_WRITE) == 0;
    void* const block = mmap(nullptr, server.block_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (headers == nullptr || !committed || block == MAP_FAILED) {
        if (block != MAP_FAILED) munmap(block, server.block_bytes);
        release();
        return false;
    }
    in = static_cast<char*>(block);
    out = in + server.in_cap;
    hdr = out + kFixedHead + kMaxContentType + server.cfg.extra_headers.size() + kHeaderRoom;
    body_committed = server.body_keep;
    return true;
}

void Conn::release() noexcept {
    if (in != nullptr) munmap(in, srv->block_bytes);
    if (body != nullptr) munmap(body, srv->body_reserve);
    delete[] headers;
    in = nullptr;
    body = nullptr;
    headers = nullptr;
}
#endif

#ifdef _WIN32
void Conn::open(SOCKET socket, const sockaddr_storage& peer) noexcept {
#else
void Conn::open(int socket, const sockaddr_storage& peer) noexcept {
    gone.store(false, std::memory_order_relaxed);  // before the socket goes into the epoll that sets it
#endif
    s = socket;
    in_pos = in_end = floor = 0;
    rd_pending = false;
    eof = false;
    broken = false;
    aborted = false;
    watch.store(kWatchOff, std::memory_order_relaxed);
    char ip[INET6_ADDRSTRLEN] = "?";
    int n = 0;
    if (peer.ss_family == AF_INET) {
        const sockaddr_in& a = reinterpret_cast<const sockaddr_in&>(peer);
        inet_ntop(AF_INET, &a.sin_addr, ip, sizeof ip);
        n = std::snprintf(remote, sizeof remote, "%s:%u", ip, static_cast<unsigned>(ntohs(a.sin_port)));
    } else {
        const sockaddr_in6& a = reinterpret_cast<const sockaddr_in6&>(peer);
        inet_ntop(AF_INET6, &a.sin6_addr, ip, sizeof ip);
        n = std::snprintf(remote, sizeof remote, "[%s]:%u", ip, static_cast<unsigned>(ntohs(a.sin6_port)));
    }
    remote_len = n > 0 ? static_cast<uint32_t>(n) : 0;
}

namespace {

#ifdef _WIN32
DWORD WINAPI conn_main(void* arg) noexcept {
    SetThreadDescription(GetCurrentThread(), L"fp4-net-connection");
    static_cast<Conn*>(arg)->run();
    return 0;
}

DWORD WINAPI accept_main(void* arg) noexcept {
    SetThreadDescription(GetCurrentThread(), L"fp4-net-accept");
    static_cast<ServerImpl*>(arg)->accept_loop();
    return 0;
}
#else
void* conn_main(void* arg) noexcept {
    sys::name_thread("fp4-net-conn");
    static_cast<Conn*>(arg)->run();
    return nullptr;
}

void* accept_main(void* arg) noexcept {
    sys::name_thread("fp4-net-accept");
    static_cast<ServerImpl*>(arg)->accept_loop();
    return nullptr;
}
#endif

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// The server

ServerImpl::~ServerImpl() {
    close_listeners();
    if (conns != nullptr) {
        for (uint32_t i = 0; i < cfg.max_connections; ++i) conns[i].release();
        delete[] conns;
    }
#ifdef _WIN32
    if (drain_ev != nullptr) CloseHandle(drain_ev);
    if (kill_ev != nullptr) CloseHandle(kill_ev);
    if (wsa) WSACleanup();
#else
    if (drain_fd >= 0) close(drain_fd);
    if (kill_fd >= 0) close(kill_fd);
    if (watch_fd >= 0) close(watch_fd);
#endif
}

bool ServerImpl::fail(const char* what, int code) noexcept {
#ifdef _WIN32
    if (code != 0) std::snprintf(error, sizeof error, "%s (Winsock error %d)", what, code);
#else
    char text[96];
    if (code != 0)
        std::snprintf(error, sizeof error, "%s (error %d: %s)", what, code, strerror_r(code, text, sizeof text));
#endif
    else std::snprintf(error, sizeof error, "%s", what);
    return false;
}

#ifdef _WIN32
bool ServerImpl::open_listener(int family, const char* address, uint16_t want, uint16_t& bound) noexcept {
    sockaddr_storage where{};
    int length = 0;
    if (family == AF_INET) {
        sockaddr_in& a = reinterpret_cast<sockaddr_in&>(where);
        a.sin_family = AF_INET;
        a.sin_port = htons(want);
        if (inet_pton(AF_INET, address, &a.sin_addr) != 1) return false;
        length = sizeof a;
    } else {
        sockaddr_in6& a = reinterpret_cast<sockaddr_in6&>(where);
        a.sin6_family = AF_INET6;
        a.sin6_port = htons(want);
        if (inet_pton(AF_INET6, address, &a.sin6_addr) != 1) return false;
        length = sizeof a;
    }
    // Not inheritable: a child process of the server must not keep the port bound after the server has gone.
    const SOCKET l = WSASocketW(family, SOCK_STREAM, IPPROTO_TCP, nullptr, 0,
                                WSA_FLAG_OVERLAPPED | WSA_FLAG_NO_HANDLE_INHERIT);
    if (l == INVALID_SOCKET) {
        last_error = WSAGetLastError();
        return false;
    }
    // Without this another program could bind the same port and take our connections.
    const BOOL exclusive = TRUE;
    setsockopt(l, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&exclusive), sizeof exclusive);
    if (family == AF_INET6) {
        const DWORD v6_only = std::strcmp(address, "::") == 0 ? 0 : 1;  // "::" takes IPv4 clients too
        setsockopt(l, IPPROTO_IPV6, IPV6_V6ONLY, reinterpret_cast<const char*>(&v6_only), sizeof v6_only);
    }
    const HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (ev == nullptr || bind(l, reinterpret_cast<const sockaddr*>(&where), length) != 0 ||
        listen(l, SOMAXCONN) != 0 || getsockname(l, reinterpret_cast<sockaddr*>(&where), &length) != 0 ||
        WSAEventSelect(l, ev, FD_ACCEPT) != 0) {
        last_error = WSAGetLastError();
        closesocket(l);
        if (ev != nullptr) CloseHandle(ev);
        return false;
    }
    bound = ntohs(family == AF_INET ? reinterpret_cast<const sockaddr_in&>(where).sin_port
                                    : reinterpret_cast<const sockaddr_in6&>(where).sin6_port);
    listener[listeners] = l;
    listen_ev[listeners] = ev;
    ++listeners;
    return true;
}

void ServerImpl::close_listeners() noexcept {
    for (uint32_t i = 0; i < listeners; ++i) {
        closesocket(listener[i]);
        CloseHandle(listen_ev[i]);
        listener[i] = INVALID_SOCKET;
        listen_ev[i] = nullptr;
    }
    listeners = 0;
}
#else
bool ServerImpl::open_listener(int family, const char* address, uint16_t want, uint16_t& bound) noexcept {
    sockaddr_storage where{};
    socklen_t length = 0;
    if (family == AF_INET) {
        sockaddr_in& a = reinterpret_cast<sockaddr_in&>(where);
        a.sin_family = AF_INET;
        a.sin_port = htons(want);
        if (inet_pton(AF_INET, address, &a.sin_addr) != 1) return false;
        length = sizeof a;
    } else {
        sockaddr_in6& a = reinterpret_cast<sockaddr_in6&>(where);
        a.sin6_family = AF_INET6;
        a.sin6_port = htons(want);
        if (inet_pton(AF_INET6, address, &a.sin6_addr) != 1) return false;
        length = sizeof a;
    }
    // Close-on-exec: a child process of the server must not keep the port bound after the server has gone.
    // Non-blocking: the accepting thread takes connections until none is left.
    const int l = socket(family, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, IPPROTO_TCP);
    if (l < 0) {
        last_error = errno;
        return false;
    }
    // Linux lets no second socket listen on the port (that would take SO_REUSEPORT on both), so no other program
    // can take our connections. SO_REUSEADDR is what lets a new server bind the port at once while connections of
    // the server before it are still closing down, as on Windows.
    const int on = 1;
    setsockopt(l, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on);
    if (family == AF_INET6) {
        const int v6_only = std::strcmp(address, "::") == 0 ? 0 : 1;  // "::" takes IPv4 clients too
        setsockopt(l, IPPROTO_IPV6, IPV6_V6ONLY, &v6_only, sizeof v6_only);
    }
    if (bind(l, reinterpret_cast<const sockaddr*>(&where), length) != 0 || listen(l, SOMAXCONN) != 0 ||
        getsockname(l, reinterpret_cast<sockaddr*>(&where), &length) != 0) {
        last_error = errno;
        close(l);
        return false;
    }
    bound = ntohs(family == AF_INET ? reinterpret_cast<const sockaddr_in&>(where).sin_port
                                    : reinterpret_cast<const sockaddr_in6&>(where).sin6_port);
    listener[listeners] = l;
    ++listeners;
    return true;
}

void ServerImpl::close_listeners() noexcept {
    for (uint32_t i = 0; i < listeners; ++i) {
        close(listener[i]);
        listener[i] = -1;
    }
    listeners = 0;
}
#endif

bool ServerImpl::open_listeners() noexcept {
    const char* const address = cfg.address.c_str();
    if (cfg.address != "localhost") {
        in6_addr probe{};
        const int family = inet_pton(AF_INET, address, &probe) == 1    ? AF_INET
                           : inet_pton(AF_INET6, address, &probe) == 1 ? AF_INET6
                                                                       : 0;
        if (family == 0) return fail("the address must be an IPv4 address, an IPv6 address or \"localhost\"");
        if (!open_listener(family, address, cfg.port, port)) return fail("cannot listen on the address", last_error);
        return true;
    }
    // Both loopback addresses on one port. With port 0 the port that IPv4 hands out may be taken on IPv6: try again.
    for (int attempt = 0; attempt < 16; ++attempt) {
        uint16_t port6 = 0;
        if (!open_listener(AF_INET, "127.0.0.1", cfg.port, port)) return fail("cannot listen on 127.0.0.1", last_error);
        if (open_listener(AF_INET6, "::1", port, port6)) return true;
#ifdef _WIN32
        if (last_error == WSAEAFNOSUPPORT || last_error == WSAEADDRNOTAVAIL) return true;  // a machine without IPv6
        close_listeners();
        if (cfg.port != 0 || last_error != WSAEADDRINUSE) break;
#else
        if (last_error == EAFNOSUPPORT || last_error == EADDRNOTAVAIL) return true;  // a machine without IPv6
        close_listeners();
        if (cfg.port != 0 || last_error != EADDRINUSE) break;
#endif
    }
    return fail("cannot listen on ::1", last_error);
}

// The best route for the request: an exact path before a prefix, a longer prefix before a shorter one. `allowed`
// collects the methods that the path has routes for, for the Allow field of a 405 or an OPTIONS answer.
const Route* ServerImpl::find(Method method, std::string_view path, uint8_t& allowed) const noexcept {
    const Route* best = nullptr;
    const Route* best_get = nullptr;  // HEAD without a route of its own goes to GET
    size_t score = 0;
    size_t score_get = 0;
    allowed = 0;
    for (const Route& r : routes) {
        size_t match = SIZE_MAX;
        if (r.prefix) {
            if (!path.starts_with(r.path)) continue;
            match = r.path.size() + 1;
        } else if (path != r.path) {
            continue;
        }
        allowed |= bit(r.method);
        if (r.method == method && match > score) {
            best = &r;
            score = match;
        }
        if (r.method == Method::kGet && match > score_get) {
            best_get = &r;
            score_get = match;
        }
    }
    return best == nullptr && method == Method::kHead ? best_get : best;
}

void ServerImpl::expire_parked(bool all) noexcept {
    const uint64_t now = now_ms();
    uint32_t keep = 0;
    for (uint32_t i = 0; i < parked; ++i) {
#ifdef _WIN32
        if (all || lot[i].until <= now) closesocket(lot[i].s);
#else
        if (all || lot[i].until <= now) close(lot[i].s);
#endif
        else lot[keep++] = lot[i];
    }
    parked = keep;
}

// No slot is free. The answer fits into the empty send buffer of a new connection, so this never blocks. The
// socket is closed a little later: closing it now, with the client's request unread, would reset the connection
// and could take the answer with it.
#ifdef _WIN32
void ServerImpl::refuse_busy(SOCKET s) noexcept {
#else
void ServerImpl::refuse_busy(int s) noexcept {
#endif
#define FP4_NET_BUSY_BODY "{\"error\":{\"message\":\"Service Unavailable: too many connections\",\"code\":503}}"
    static constexpr std::string_view kBusy =
        "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: 76\r\n"
        "Retry-After: 1\r\nConnection: close\r\n\r\n" FP4_NET_BUSY_BODY;
    static_assert(sizeof(FP4_NET_BUSY_BODY) - 1 == 76, "the Content-Length above");
#undef FP4_NET_BUSY_BODY
    rejected.fetch_add(1, std::memory_order_relaxed);
    errors.fetch_add(1, std::memory_order_relaxed);
#ifdef _WIN32
    ::send(s, kBusy.data(), static_cast<int>(kBusy.size()), 0);
    shutdown(s, SD_SEND);
#else
    ::send(s, kBusy.data(), kBusy.size(), MSG_NOSIGNAL);  // the client may have gone already: no SIGPIPE for that
    shutdown(s, SHUT_WR);
#endif
    if (parked == kMaxParked) {
#ifdef _WIN32
        closesocket(lot[0].s);
#else
        close(lot[0].s);
#endif
        std::memmove(&lot[0], &lot[1], (kMaxParked - 1) * sizeof(Parked));
        --parked;
    }
    lot[parked++] = Parked{s, now_ms() + kParkMs};
}

#ifdef _WIN32
void ServerImpl::dispatch(SOCKET s, const sockaddr_storage& peer) noexcept {
    accepted.fetch_add(1, std::memory_order_relaxed);
    Conn* conn = nullptr;
    for (uint32_t i = 0; i < cfg.max_connections && conn == nullptr; ++i)
        if (conns[i].slot.load(std::memory_order_acquire) != kSlotRunning) conn = &conns[i];
    if (conn != nullptr && conn->thread != nullptr) {  // its last connection is over: the thread is ending
        WaitForSingleObject(conn->thread, INFINITE);
        CloseHandle(conn->thread);
        conn->thread = nullptr;
    }
    if (conn == nullptr || !conn->prepare(*this)) {
        refuse_busy(s);
        return;
    }
    WSAEventSelect(s, nullptr, 0);  // the listener's event selection is inherited; all I/O here is overlapped
    SetHandleInformation(reinterpret_cast<HANDLE>(s), HANDLE_FLAG_INHERIT, 0);  // as for the listener
    if (cfg.tcp_nodelay) {
        const BOOL on = TRUE;
        setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&on), sizeof on);
    }
    conn->open(s, peer);
    conn->slot.store(kSlotRunning, std::memory_order_release);
    active.fetch_add(1, std::memory_order_relaxed);
    conn->thread = CreateThread(nullptr, 0, conn_main, conn, 0, nullptr);
    if (conn->thread == nullptr) {
        conn->slot.store(kSlotFree, std::memory_order_release);
        active.fetch_sub(1, std::memory_order_relaxed);
        refuse_busy(s);
    }
}

void ServerImpl::accept_loop() noexcept {
    const HANDLE handles[3] = {drain_ev, listen_ev[0], listen_ev[1]};
    bool retry = false;
    for (;;) {
        const DWORD w = WaitForMultipleObjects(1 + listeners, handles, FALSE, (parked != 0 || retry) ? 50 : INFINITE);
        if (w == WAIT_OBJECT_0 || w == WAIT_FAILED) break;
        expire_parked(false);
        retry = false;
        for (uint32_t i = 0; i < listeners; ++i) {
            WSANETWORKEVENTS seen;  // resets the event; a connection that arrives from here on sets it again
            WSAEnumNetworkEvents(listener[i], listen_ev[i], &seen);
            for (;;) {
                sockaddr_storage peer{};
                int length = sizeof peer;
                const SOCKET s = accept(listener[i], reinterpret_cast<sockaddr*>(&peer), &length);
                if (s != INVALID_SOCKET) {
                    dispatch(s, peer);
                    continue;
                }
                const int e = WSAGetLastError();
                if (e == WSAECONNRESET) continue;  // that client gave up while it waited
                retry = e != WSAEWOULDBLOCK;       // out of something: try again shortly
                break;
            }
        }
    }
    expire_parked(true);
}
#else
void ServerImpl::dispatch(int s, const sockaddr_storage& peer) noexcept {
    accepted.fetch_add(1, std::memory_order_relaxed);
    Conn* conn = nullptr;
    for (uint32_t i = 0; i < cfg.max_connections && conn == nullptr; ++i)
        if (conns[i].slot.load(std::memory_order_acquire) != kSlotRunning) conn = &conns[i];
    if (conn != nullptr && conn->has_thread) {  // its last connection is over: the thread is ending
        pthread_join(conn->thread, nullptr);
        conn->has_thread = false;
    }
    if (conn == nullptr || !conn->prepare(*this)) {
        refuse_busy(s);
        return;
    }
    if (cfg.tcp_nodelay) {
        const int on = 1;
        setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &on, sizeof on);
    }
    conn->open(s, peer);
    // The one thing this thread watches the socket for: the client has closed its side (EPOLLRDHUP), or the
    // connection is reset or closed both ways (always reported). Edge-triggered, so it is told once and the socket
    // can stay in the epoll for good; bytes that arrive do not wake this thread.
    epoll_event watch{};
    watch.events = EPOLLRDHUP | EPOLLET;
    watch.data.u64 = kTagConn + static_cast<uint64_t>(conn - conns);
    if (epoll_ctl(watch_fd, EPOLL_CTL_ADD, s, &watch) != 0) {
        refuse_busy(s);
        return;
    }
    conn->slot.store(kSlotRunning, std::memory_order_release);
    active.fetch_add(1, std::memory_order_relaxed);
    if (pthread_create(&conn->thread, nullptr, conn_main, conn) != 0) {
        conn->slot.store(kSlotFree, std::memory_order_release);
        active.fetch_sub(1, std::memory_order_relaxed);
        epoll_ctl(watch_fd, EPOLL_CTL_DEL, s, nullptr);
        refuse_busy(s);
        return;
    }
    conn->has_thread = true;
}

// On Linux the accepting thread has a second task: its epoll holds every open connection's socket, and the event
// that says a client has gone sets that connection's flag for cancelled(). One thread does both, and looks at the
// events before it accepts, so that a slot cannot go to a new connection between an event's arrival and its use.
// When the server stops, the thread stops accepting and says so, but goes on watching while handlers use their
// grace period. The kill event ends it; stop() sets that when the grace period is over (from then on cancelled()
// is true anyway) or when the last connection's thread has ended.
void ServerImpl::accept_loop() noexcept {
    const auto stop_accepting = [this] {
        expire_parked(true);
        accepting.store(0);
        sys::wake_all(&accepting);  // stop() waits for this
    };
    bool open = true;  // still accepting
    bool retry = false;
    for (;;) {
        epoll_event events[64];
        const int n = epoll_wait(watch_fd, events, 64, open && (parked != 0 || retry) ? 50 : -1);
        if (n < 0 && errno != EINTR) break;
        bool incoming = retry;
        bool drain = false;
        bool kill = false;
        for (int i = 0; i < n; ++i) {
            const uint64_t tag = events[i].data.u64;
            if (tag >= kTagConn) conns[tag - kTagConn].gone.store(true, std::memory_order_relaxed);
            else if (tag == kTagListener) incoming = true;
            else if (tag == kTagDrain) drain = true;
            else kill = true;
        }
        if (kill) break;
        if (!open) continue;
        if (drain) {
            // Out of the epoll: the listeners, which stop() now closes, and the drain event, which stays readable.
            epoll_ctl(watch_fd, EPOLL_CTL_DEL, drain_fd, nullptr);
            for (uint32_t i = 0; i < listeners; ++i) epoll_ctl(watch_fd, EPOLL_CTL_DEL, listener[i], nullptr);
            stop_accepting();
            open = false;
            continue;
        }
        expire_parked(false);
        retry = false;
        if (!incoming) continue;
        // A listener is reported once per arrival (edge-triggered, so that being out of descriptors makes this
        // thread wait 50 ms and not spin): take every connection that waits, on both.
        for (uint32_t i = 0; i < listeners; ++i) {
            for (;;) {
                sockaddr_storage peer{};
                socklen_t length = sizeof peer;
                const int s = accept4(listener[i], reinterpret_cast<sockaddr*>(&peer), &length,
                                      SOCK_NONBLOCK | SOCK_CLOEXEC);
                if (s >= 0) {
                    dispatch(s, peer);
                    continue;
                }
                if (errno == ECONNABORTED || errno == EINTR) continue;  // that client gave up while it waited
                retry = retry || errno != EAGAIN;                       // out of something: try again shortly
                break;
            }
        }
    }
    if (open) stop_accepting();
}
#endif

}  // namespace detail

// ---------------------------------------------------------------------------------------------------------------
// The public classes

bool Response::header(std::string_view name, std::string_view value) noexcept { return conn_.add_header(name, value); }
bool Response::send(int status, std::string_view content_type, std::string_view body) noexcept {
    return conn_.send(status, content_type, body);
}
bool Response::begin(int status, std::string_view content_type) noexcept {
    return conn_.begin(status, content_type, false);
}
bool Response::write(std::string_view data) noexcept { return conn_.write(data); }
bool Response::begin_events(int status) noexcept { return conn_.begin(status, "text/event-stream", true); }
bool Response::event(std::string_view data) noexcept { return conn_.event({}, data); }
bool Response::event(std::string_view name, std::string_view data) noexcept { return conn_.event(name, data); }
bool Response::end() noexcept { return conn_.end(); }
void Response::abort() noexcept { conn_.abort(); }
bool Response::cancelled() const noexcept { return conn_.cancelled(); }

Server::Server(Config config) : impl_(new detail::ServerImpl) { impl_->cfg = std::move(config); }

Server::~Server() {
    stop(0);
    delete impl_;
}

void Server::route(Method method, std::string_view path, Handler handler) {
    detail::ServerImpl& m = *impl_;
    if (m.started || !handler || path.empty()) return;
    const bool prefix = path.back() == '*';
    if (prefix) path.remove_suffix(1);
    m.routes.push_back(detail::Route{method, prefix, std::string(path), std::move(handler)});
    m.all_methods |= detail::bit(method);
}

bool Server::start() noexcept {
    using namespace detail;
    ServerImpl& m = *impl_;
    Config& cfg = m.cfg;
    if (m.start_called) return m.fail("start() was called before");
    m.start_called = true;

    cfg.max_connections = std::clamp<uint32_t>(cfg.max_connections, 1, 4096);
    cfg.max_header_bytes = std::clamp<uint32_t>(cfg.max_header_bytes, 256, 1u << 20);
    cfg.max_request_line = std::clamp<uint32_t>(cfg.max_request_line, 64, cfg.max_header_bytes);
    cfg.max_headers = std::clamp<uint32_t>(cfg.max_headers, 1, 4096);
    cfg.max_body_bytes = std::min<uint64_t>(cfg.max_body_bytes, 1ull << 32);
    cfg.idle_timeout_ms = std::max<uint32_t>(cfg.idle_timeout_ms, 1);
    cfg.header_timeout_ms = std::max<uint32_t>(cfg.header_timeout_ms, 1);
    cfg.read_timeout_ms = std::max<uint32_t>(cfg.read_timeout_ms, 1);
    cfg.write_timeout_ms = std::max<uint32_t>(cfg.write_timeout_ms, 1);
    if (!valid_field_value(cfg.api_key, 4096)) return m.fail("the API key holds control characters or is too long");
    // extra_headers: whole lines, each ending in CRLF, no line break inside a line
    if (cfg.extra_headers.size() > 16 * 1024) return m.fail("extra_headers is longer than 16 KiB");
    for (std::string_view rest = cfg.extra_headers; !rest.empty();) {
        const size_t eol = rest.find("\r\n");
        const std::string_view line = rest.substr(0, eol);
        const size_t colon = line.find(':');
        if (eol == std::string_view::npos || colon == std::string_view::npos || !valid_token(line.substr(0, colon)) ||
            !valid_field_value(line.substr(colon + 1), 8192))
            return m.fail("extra_headers must be lines of the form \"Name: value\\r\\n\"");
        rest.remove_prefix(eol + 2);
    }

    m.limits = Limits{cfg.max_request_line, cfg.max_header_bytes, cfg.max_headers};
    m.in_cap = static_cast<uint32_t>(round_up(cfg.max_header_bytes + kWindow, 64));
    m.block_bytes = m.in_cap + kFixedHead + kMaxContentType + cfg.extra_headers.size() + 2 * kHeaderRoom;
    m.body_reserve = round_up(cfg.max_body_bytes + kBodyPadding, kCommitStep);
    m.body_keep = std::min(round_up(cfg.keep_body_bytes + kBodyPadding, kCommitStep), m.body_reserve);

#ifdef _WIN32
    WSADATA data;
    const int wsa = WSAStartup(MAKEWORD(2, 2), &data);
    if (wsa != 0) return m.fail("WSAStartup failed", wsa);
    m.wsa = true;
    m.drain_ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    m.kill_ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    m.conns = new (std::nothrow) Conn[cfg.max_connections];
    if (m.drain_ev == nullptr || m.kill_ev == nullptr || m.conns == nullptr) return m.fail("out of memory or handles");
    if (!m.open_listeners()) return false;
    m.accept_thread = CreateThread(nullptr, 0, accept_main, &m, 0, nullptr);
    if (m.accept_thread == nullptr) {
        m.close_listeners();
        return m.fail("cannot start the accepting thread");
    }
#else
    m.drain_fd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
    m.kill_fd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
    m.watch_fd = epoll_create1(EPOLL_CLOEXEC);
    m.conns = new (std::nothrow) Conn[cfg.max_connections];
    if (m.drain_fd < 0 || m.kill_fd < 0 || m.watch_fd < 0 || m.conns == nullptr)
        return m.fail("out of memory or handles");
    if (!m.open_listeners()) return false;
    const auto watch = [&m](int fd, uint32_t events, uint64_t tag) {
        epoll_event e{};
        e.events = events;
        e.data.u64 = tag;
        return epoll_ctl(m.watch_fd, EPOLL_CTL_ADD, fd, &e) == 0;
    };
    bool watched = watch(m.drain_fd, EPOLLIN, kTagDrain) && watch(m.kill_fd, EPOLLIN, kTagKill);
    for (uint32_t i = 0; i < m.listeners; ++i) watched = watched && watch(m.listener[i], EPOLLIN | EPOLLET, kTagListener);
    m.accepting.store(1);
    if (!watched || pthread_create(&m.accept_thread, nullptr, accept_main, &m) != 0) {
        m.close_listeners();
        return m.fail(watched ? "cannot start the accepting thread" : "out of memory or handles");
    }
#endif
    m.started = true;
    return true;
}

const char* Server::error() const noexcept { return impl_->error; }
uint16_t Server::port() const noexcept { return impl_->port; }

void Server::stop(uint32_t grace_ms) noexcept {
    using namespace detail;
    ServerImpl& m = *impl_;
    if (!m.started || m.stopped.exchange(true)) return;
#ifdef _WIN32
    m.draining.store(true, std::memory_order_relaxed);
    SetEvent(m.drain_ev);
    WaitForSingleObject(m.accept_thread, INFINITE);
    CloseHandle(m.accept_thread);
    m.accept_thread = nullptr;
    m.close_listeners();

    // The accepting thread has ended, so the slots' threads are ours to join.
    const uint64_t deadline = now_ms() + grace_ms;
    bool killed = false;
    for (uint32_t i = 0; i < m.cfg.max_connections; ++i) {
        Conn& c = m.conns[i];
        if (c.thread == nullptr) continue;
        if (!killed && WaitForSingleObject(c.thread, ms_until(deadline)) != WAIT_OBJECT_0) {
            for (uint32_t k = 0; k < m.cfg.max_connections; ++k) m.conns[k].kill.store(true, std::memory_order_relaxed);
            SetEvent(m.kill_ev);
            killed = true;
        }
        if (killed) WaitForSingleObject(c.thread, INFINITE);
        CloseHandle(c.thread);
        c.thread = nullptr;
    }
#else
    m.draining.store(true, std::memory_order_relaxed);
    set_event(m.drain_fd);
    // The accepting thread stops accepting and says so; it goes on watching for clients that go away.
    while (m.accepting.load() != 0) sys::wait_on_word(&m.accepting, 1);
    m.close_listeners();

    // The accepting thread starts no more threads, so the slots' threads are ours to join.
    timespec until;
    clock_gettime(CLOCK_MONOTONIC, &until);
    until.tv_sec += grace_ms / 1000;
    until.tv_nsec += static_cast<long>(grace_ms % 1000) * 1'000'000L;
    if (until.tv_nsec >= 1'000'000'000L) {
        until.tv_nsec -= 1'000'000'000L;
        ++until.tv_sec;
    }
    bool killed = false;
    for (uint32_t i = 0; i < m.cfg.max_connections; ++i) {
        Conn& c = m.conns[i];
        if (!c.has_thread) continue;
        bool joined = false;
        if (!killed) {
            joined = pthread_clockjoin_np(c.thread, nullptr, CLOCK_MONOTONIC, &until) == 0;
            if (!joined) {
                for (uint32_t k = 0; k < m.cfg.max_connections; ++k)
                    m.conns[k].kill.store(true, std::memory_order_relaxed);
                set_event(m.kill_fd);
                killed = true;
            }
        }
        if (!joined) pthread_join(c.thread, nullptr);
        c.has_thread = false;
    }
    if (!killed) set_event(m.kill_fd);  // nobody is left to be told: this only ends the accepting thread
    pthread_join(m.accept_thread, nullptr);
#endif
}

Stats Server::stats() const noexcept {
    const detail::ServerImpl& m = *impl_;
    Stats s;
    s.accepted = m.accepted.load(std::memory_order_relaxed);
    s.rejected = m.rejected.load(std::memory_order_relaxed);
    s.requests = m.requests.load(std::memory_order_relaxed);
    s.errors = m.errors.load(std::memory_order_relaxed);
    s.active = m.active.load(std::memory_order_relaxed);
    return s;
}

}  // namespace fp4::net
