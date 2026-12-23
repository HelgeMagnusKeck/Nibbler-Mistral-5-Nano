// fetch.h - pictures and videos by http(s) URL for the vision path (vision.h): one GET with WinHTTP (the system's
// proxy settings, redirects, gzip and deflate; limits on size and time) and the bodies kept by exact URL, so an agent
// that resends its whole history every round gets the same bytes (and so the same prompt) without a new download.
// On Linux the GET is libcurl's (fetch_linux.cpp), with the proxy of the environment and the same limits and rules.
// On both, connections go to public addresses only, on every redirect hop, unless FetchLimits::allow_private
// (fetch_guard.h).
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "src/gpu/result.h"

namespace fp4::server {

struct FetchLimits {
    uint64_t max_bytes = 20ull << 20;    // a larger body fails, and is not read further
    uint32_t phase_ms = 10'000;          // name lookup, connect, send, and each wait for the answer's bytes
    uint32_t total_ms = 20'000;          // the whole download, checked between the phases and the reads
    uint32_t max_redirects = 5;          // followed by the fetcher itself, never from https to http
    uint64_t cache_bytes = 64ull << 20;  // the bodies kept by URL, least recently used dropped first
    // A failed URL's error is given again for this long without a download: an agent resends its whole history every
    // round, and a dead link in it would otherwise cost its wait (about 12 s) on every one.
    uint32_t failure_ms = 60'000;
    uint32_t failures_kept = 256;        // the oldest failure is dropped beyond this many
    // --image-fetch-private: connect to any address. Off (the default), a URL, or a redirect, that leads to a
    // loopback, private, link-local or other non-public address is refused before its request (fetch_guard.h): an
    // API that others reach must not become their way into this machine or its network.
    bool allow_private = false;
    // Where a refusal is written with the address behind it (the client is told only the kind of address, since an
    // internal name's answer is not its to learn); empty: stderr, as the server's other log lines.
    std::function<void(std::string_view)> log;
    // Tests only (main never sets them). test_hosts: "name=address[,address]", names the guard looks up as these
    // addresses (Linux: libcurl is told the same), so a name can lead to 127.0.0.1 without DNS; "name=" does not
    // resolve, "name=timeout" stands for a lookup that does not answer in time. test_public: addresses (commas between
    // them) taken as public, so a picture server on 127.0.0.2 stands in for a host on the internet. test_local:
    // "address/bits" entries in place of this machine's interface addresses and on-link prefixes. test_pin: the
    // address a request is held to in place of the checked one (a connection that ends up elsewhere). test_proxy:
    // "host:port" (or "scheme://host:port" on Linux), the proxy in place of the system's (Windows) or the
    // environment's (Linux).
    std::vector<std::string> test_hosts, test_local;
    std::string test_public, test_pin, test_proxy;
};

// A downloaded body; shared, so the cache can drop it while a request still copies from it.
using FetchedBytes = std::shared_ptr<const std::vector<uint8_t>>;

struct FetchStats {
    uint64_t downloads = 0, failures = 0, bytes_downloaded = 0;   // failures: of the downloads
    uint64_t hits = 0, entries = 0, bytes_cached = 0, evictions = 0;
    uint64_t failure_hits = 0, failures_kept = 0;   // errors given again without a download; failures kept now
    double download_ms = 0;
};

class UrlFetcher {
public:
    explicit UrlFetcher(const FetchLimits& limits);
    ~UrlFetcher();
    UrlFetcher(const UrlFetcher&) = delete;
    UrlFetcher& operator=(const UrlFetcher&) = delete;

    // The body at `url` (http or https only), from the cache or downloaded and then kept; a sentence for the client
    // when it cannot be had, which is kept for failure_ms and given again without a download until then.
    // Thread-safe: the connection threads call it at once; no lock is held during a download, and when two download
    // the same URL at once the first body kept is the one both get.
    Result<FetchedBytes> get(std::string_view url);

    FetchStats stats() const;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace fp4::server
