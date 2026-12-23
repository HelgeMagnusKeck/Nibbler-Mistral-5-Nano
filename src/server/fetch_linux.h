// fetch_linux.h - the Linux download behind UrlFetcher (fetch.cpp keeps the cache and the failures on both systems):
// one GET with the system's libcurl under the limits, redirect rules and error sentences of the WinHTTP side.
// Included only from the Linux side of fetch.cpp and from fetch_linux.cpp.
#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

#include "src/gpu/result.h"
#include "src/server/fetch.h"

namespace fp4::server {

// libcurl handles kept between downloads, so a connection to a host and the loaded certificate store are used again
// (what the one WinHTTP session does on Windows).
struct FetchSession;

// Null when libcurl could not start.
FetchSession* fetch_session_open();
void fetch_session_close(FetchSession* session) noexcept;

// The body at `url`, or a sentence for the client; `transient` is set when that sentence may not hold for long (an
// address check whose name lookup did not answer in time), so it is not kept as the URL's answer. Thread-safe: every
// call downloads with handles of its own.
Result<std::vector<uint8_t>> fetch_download(FetchSession& session, std::string_view url, const FetchLimits& lim,
                                            bool& transient);

}  // namespace fp4::server
