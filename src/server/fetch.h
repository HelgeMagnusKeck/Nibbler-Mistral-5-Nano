// fetch.h - pictures and videos by http(s) URL for the vision path (vision.h): one GET with WinHTTP (the system's
// proxy settings, redirects, gzip and deflate; limits on size and time) and the bodies kept by exact URL, so an agent
// that resends its whole history every round gets the same bytes (and so the same prompt) without a new download.
// On Linux the GET is libcurl's (fetch_linux.cpp), with the proxy of the environment and the same limits and rules,
// and connections to loopback, private, link-local and other non-public addresses refused (fetch_guard.h) unless
// FetchLimits::private_addresses.
#pragma once

#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

#include "src/gpu/result.h"

namespace fp4::server {

struct FetchLimits {
    uint64_t max_bytes = 20ull << 20;    // a larger body fails, and is not read further
    uint32_t phase_ms = 10'000;          // name lookup, connect, send, and each wait for the answer's bytes
    uint32_t total_ms = 20'000;          // the whole download, checked between the phases and the reads
    uint32_t max_redirects = 5;          // WinHTTP's own policy otherwise (it refuses https -> http)
    uint64_t cache_bytes = 64ull << 20;  // the bodies kept by URL, least recently used dropped first
    // A failed URL's error is given again for this long without a download: an agent resends its whole history every
    // round, and a dead link in it would otherwise cost its wait (about 12 s) on every one.
    uint32_t failure_ms = 60'000;
    uint32_t failures_kept = 256;        // the oldest failure is dropped beyond this many
    // --image-fetch-private: connect to any address. Off (the default), connections only to public addresses
    // (fetch_guard.h), checked on the address connected to, after the name lookup and on every redirect hop. Linux
    // only: the WinHTTP side connects to any address either way.
    bool private_addresses = false;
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
