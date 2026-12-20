# src/net - the HTTP/1.1 server

Library target `fp4_net` (Win32 and Winsock only; links `ws2_32`). A server for a local model server with at most a
few dozen connections (coding agents, a controller, a monitor), built for the latency of each streamed token and
for robustness against any bytes, not for connection count. Tests: `tests/net` (target `net_tests`).

## Interface (`src/net/http.h`)

| What | Meaning |
|---|---|
| `Server(Config)`, `route(method, path, handler)` | Routes before `start()`. `path` is compared byte by byte, or as a prefix when it ends in `*`; an exact route wins over a prefix, a longer prefix over a shorter. HEAD goes to the GET handler (body left out), OPTIONS is answered with `Allow`, unless they have routes of their own. Unknown path: 404; known path, other method: 405 with `Allow`. |
| `start()`, `error()`, `port()` | Binds, listens, starts the accepting thread. `port = 0` takes a free port. |
| `stop(grace_ms = 5000)` | Stops accepting, closes connections between requests, tells half-received requests 503, gives running handlers `grace_ms`, then makes `cancelled()` true and their sends fail; returns when every thread has ended (handlers must return). Not from a handler. `~Server` calls `stop(0)`. |
| `stats()` | Connections accepted and refused (503), requests parsed, error answers, connections open. |
| `Request` | `method`, `http_minor`, `target`, `path`, `query` (not percent-decoded), `headers` (names lower case, in order), `header(name)` (any case, first match; `data() == nullptr` if absent), `query_value(key)`, `remote`, and `body`: contiguous, 64-byte aligned, followed by `kBodyPadding` (64) zero bytes, the handler's to modify (parse in place). Valid until the handler returns. |
| `Response` | Either `send(status, type, body)` once (head and body in one send, body not copied), or `begin(status, type)` + `write(data)` (one chunk per call), or `begin_events()` + `event(data)` / `event(name, data)` (one SSE event, one chunk, one send; data with line breaks becomes one `data:` line per line). `end()` is implied when the handler returns; `abort()` leaves the stream without its final chunk. `header(name, value)` before the response starts (not the framing fields). Every call returns false once the response cannot go on: stop producing then. |
| `Response::cancelled()` | True once the client has closed or reset the connection (or half-closed it), a send failed, or the server's grace period is over. One or two loads, no system call; callable from any thread until the handler returns. One thread at a time may drive the other calls, not necessarily the handler's. |
| `percent_decode(text, size, plus_is_space)` | In place, for paths and query values. |

`Config` (defaults): `address` `"127.0.0.1"` (`"0.0.0.0"` for the LAN, `"::"`, `"::1"`, or `"localhost"` for 127.0.0.1 and ::1 on one port), `port` 8080, `api_key` (set: every request needs `Authorization: Bearer <key>`, else 401; compared in constant time), `extra_headers` (whole lines for every response, e.g. CORS; none by default), `max_connections` 64 (more get 503 with `Retry-After`), `max_request_line` 8 KiB (414), `max_header_bytes` 32 KiB (431), `max_headers` 100 (431), `max_body_bytes` 256 MiB (413, at most 4 GiB), `keep_body_bytes` 1 MiB and `keep_body_ms` 2000 (body memory kept between requests), `idle_timeout_ms` 120 s (closed silently), `header_timeout_ms` 10 s for the whole head (408), `read_timeout_ms` 30 s per wait inside a body (408), `write_timeout_ms` 30 s per send of up to 1 MiB (response fails), `linger_ms` 1 s, `tcp_nodelay` true.

### Usage

```cpp
#include "src/net/http.h"
#include "src/json/json.h"

using namespace fp4::net;

Config cfg;                     // 127.0.0.1:8080
cfg.port = 8085;
Server server(cfg);
server.route(Method::kGet, "/health", [](Request&, Response& res) {
    res.send(200, "application/json", R"({"status":"ok"})");
});
server.route(Method::kPost, "/v1/chat/completions", [&](Request& req, Response& res) {
    fp4::json::Document doc;
    if (!doc.parse({req.body.data(), req.body.size()})) {
        res.send(400, "application/json", R"({"error":{"message":"send a JSON object"}})");
        return;
    }
    res.begin_events();                                   // 200, text/event-stream, chunked
    while (more_tokens()) {
        if (res.cancelled()) break;                       // the client has gone: stop generating
        if (!res.event(next_chunk_json())) break;         // one event, one send, on the wire at once
    }
    res.event("[DONE]");
});                                                       // returning ends the stream (final chunk)
if (!server.start()) std::fprintf(stderr, "%s\n", server.error());
// ...
server.stop(5000);
```

## Threading: one thread per connection

At most a few dozen connections, and what counts is the delay of each token. With a thread per connection the
handler runs on the connection's thread and its `event()` is the system call that puts the bytes on the wire: no
queue, no hand-off, no wake-up of another thread between the token and the socket. Blocking code in handlers (a
wait for the GPU, a long prefill) cannot stall other connections. The price is a thread start per new connection
(about 0.2 ms on an idle machine; agents keep connections alive) and 1 MiB of reserved stack each. Slots are
fixed (`max_connections`) and their memory is set up once and reused, so a burst of connections cannot exhaust
memory; the accepting thread answers 503 itself when all slots are taken.

## Design in ten lines

1. Every socket operation is overlapped with a manual-reset event and waited for together with the server's drain and kill events, so every wait has a deadline and ends at `stop()`; only the connection's own thread touches its socket.
2. Each connection has an input window (the longest head + 64 KiB): heads are found with one `memchr` pass over each byte however they arrive, parsed in place (field names lowercased), and pipelined bytes stay for the next request.
3. The parser is strict (RFC 9110/9112): CRLF only, no folding, no blank before a colon, one `Content-Length` of digits, `Content-Length` with `Transfer-Encoding` refused, only `chunked`, `Host` required on 1.1; whatever is not plainly HTTP/1.1 gets a JSON 4xx/5xx and a closed connection, so the server cannot be used to smuggle requests.
4. Route, key and body size are decided from the head before the body is read; only then is `100 Continue` sent.
5. Each slot reserves address space for the largest body and commits it as bytes arrive (64 KiB steps, doubling), so a body is one contiguous, aligned buffer with zero padding; large bodies are received straight into it, and memory beyond `keep_body_bytes` is given back after `keep_body_ms` without a request.
6. A fixed response is one `WSASend` of two buffers (head and body, not copied); a chunk or an event is one `WSASend` gathering size line, field name, data and tail; `TCP_NODELAY` is on.
7. While a handler runs, the read for the client's next request is already in flight; it completes with 0 bytes on a FIN and with an error on a reset. `cancelled()` reads that read's status word in the `OVERLAPPED` (one load from a cache line nothing else writes), so it costs about 1 ns and needs no system call.
8. A failed send also marks the connection gone; `abort()` or a throwing handler leave a chunked stream without its last chunk (HTTP/1.0: a reset) so the client sees it is incomplete.
9. Timeouts: idle until the first byte, header time for the whole head (slow heads cannot hold a slot), read time per wait in a body, write time per 1 MiB send, a short linger after `Connection: close` so the answer is not lost to a reset.
10. `stop()` sets the drain event (idle and half-received connections end at once), waits `grace_ms` for handlers, then sets every connection's kill flag and the kill event (sends fail, `cancelled()` is true), and joins all threads.

## How soon `cancelled()` turns true

Measured by `net_tests disconnect` on loopback, 60 trials each (first run: the machine nearly idle; second: other
agents kept 19 of 20 cores busy):

| The client... and the handler | median | worst | under full load: median / worst |
|---|---|---|---|
| closes; the handler's thread asks without pause | 16 us | 59 us | 32 us / 71 us |
| resets; the handler's thread asks without pause | 37 us | 83 us | 29 us / 37 us |
| closes; the handler is blocked, another thread asks | 74 us | 214 us | 1.4 ms / 14.7 ms |
| resets; the handler is blocked, another thread asks | 54 us | 161 us | 1.4 ms / 12.5 ms |
| closes / resets with events unread; nobody asks, an event every 0.5 ms: a send fails after | 0.57 / 0.60 ms | 1.2 / 1.6 ms | 0.51 / 0.51 ms, worst 1.0 / 1.1 ms |

The time is the kernel's delivery of the FIN or RST to the read in flight, plus the asking thread's next look;
the client's own `closesocket()` takes 50-100 us of it. A call costs 0.9-1.1 ns. Not covered: a client that has
pipelined a further request behind the running one; its bytes complete the watching read, and from then on only
a failing send tells (within about one event).

## Measurements (`net_tests`, loopback, process at high priority)

| What | nearly idle machine | 19 of 20 cores busy elsewhere |
|---|---|---|
| streamed event, handler's `event()` to client's `recv` (1000 events 2 ms apart, both threads asleep in between): median / p99 / worst | 65.7 / 259 / 444 us | 10.8 / 38.7 / 110 us |
| the same, handler and client spinning (2000 events 250 us apart) | 1.7 / 3.4 / 75.8 us | 4.2 / 7.9 / 181 us |
| the first case without `TCP_NODELAY` | 48.5 / 291 / 341 us | 22.1 / 59.9 / 91.9 us |
| one request on a kept-alive connection: median / p99 | 18.5 / 54.1 us | 34.2 / 61.3 us |
| one request on a new connection (thread start included): median / p99 | 223 / 612 us | 4.1 / 16.3 ms |
| 1000 pipelined GETs in one burst | 2.7 ms | 17.8 ms |
| 64 MiB request body, received in place (connection's memory already committed) | 16-25 ms (2544-3893 MiB/s) | 15-25 ms |
| 64 MiB response body | 63 ms (1 GiB/s) | 162 ms |
| chunked request body, 16 MiB in chunks of 1 to 100,000 bytes | 364 MiB/s | 317 MiB/s |
| a 337-byte head with 11 fields found and parsed | 256 ns | 278 ns |

The delay of an event is mostly the wake-up of the client's thread: when both sides spin it is 2-4 us. The idle
numbers above come from the run before the review's additions; the loaded ones from the final run.

## Tests (`net_tests [name] [normal]`, 16 s on an idle machine, 36 s with every core busy elsewhere)

A test program that starts servers on free loopback ports and attacks them over real sockets: the parser without
sockets (1.7 million mutated heads and chunked bodies against guard pages); GET, POST, HEAD, OPTIONS, routing,
405/404; 3000 keep-alive requests and 400 new connections; 64 MiB bodies both ways; chunked bodies; pipelining;
`Expect: 100-continue`; the bearer key; configuration; streams with the write-to-read delay; client disconnects
(close and reset, polled and blocked); 59 malformed and oversized requests; 3200 mutated requests over sockets;
idle, stalled and deaf clients; 32 connections at once; `max_connections`; shutdown with handlers in flight;
IPv4/IPv6 loopback; `curl.exe` as an independent client (GET, POST, 100-continue, chunked, HEAD, keep-alive,
HTTP/1.0, bearer, a stream with `-N`, an aborted stream); a client that sends one byte per 100 ms. The review
added `attack`: the request-line and head limits to the byte, requests hidden in bodies, 10,000 pipelined
requests (3.4 times the input window), a body that trickles in, 600 connections that vanish in every state,
a `Response` driven from a second thread while the handler polls `cancelled()`, and `stop()` while eight clients
keep connecting.

## Known limits

- A body that keeps trickling (one byte just inside `read_timeout_ms`) holds its connection for as long as it
  lasts; only the head has a total deadline. `idle_timeout_ms` lets idle keep-alive connections hold a slot for
  up to 2 minutes, so `max_connections` idle clients can make the server answer 503 to others. Both matter only
  if the server is open to the LAN.
- No TLS, no HTTP/2, no compression, no keep-alive for HTTP/1.0 clients (they get `Connection: close`).
