// fetch.cpp - UrlFetcher (fetch.h): WinHTTP in its synchronous mode on the request's own connection thread, one
// session for the server (opened on first use, so the system proxy is looked up once), the bodies by URL in one LRU
// list with a map into it, and failed URLs with their error and expiry in another; one short lock around each
// lookup and each insert, never around a download. On Linux the download is fetch_linux.cpp (libcurl); the cache
// and the failures are this file on both systems.
// FetchLimits::private_addresses is not applied here: WinHTTP connects to any address, as before. WinHTTP has no
// hook between its name lookup and its connect, and it follows redirects itself, so the check of fetch_linux.cpp
// (every hop, the address connected to) would need the redirects followed by hand and the connected address
// checked before the request is sent; until that is done and tested on Windows, --no-image-fetch is the way to keep
// a Windows server reachable by others from fetching inside its network.
#include "src/server/fetch.h"

#ifdef _WIN32
#include <windows.h>
#include <winhttp.h>
#else
#include "src/server/fetch_linux.h"
#endif

#include <algorithm>
#include <chrono>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>

namespace fp4::server {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

#ifdef _WIN32
bool starts_with_ci(std::string_view s, std::string_view prefix) {
    if (s.size() < prefix.size()) return false;
    for (size_t i = 0; i < prefix.size(); ++i) {
        char c = s[i];
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        if (c != prefix[i]) return false;
    }
    return true;
}

std::wstring widen(std::string_view s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<size_t>(n > 0 ? n : 0), L'\0');
    if (n > 0) MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

std::string mib(uint64_t bytes) { return std::to_string((bytes + (1u << 20) - 1) >> 20) + " MiB"; }

// WinHTTP's errors in words a client can act on.
std::string why(DWORD e, const FetchLimits& lim) {
    switch (e) {
        case ERROR_WINHTTP_TIMEOUT:
            return "the server did not answer in time (" + std::to_string((lim.phase_ms + 999) / 1000) + " s per wait)";
        case ERROR_WINHTTP_NAME_NOT_RESOLVED: return "the host name could not be resolved";
        case ERROR_WINHTTP_CANNOT_CONNECT: return "the connection could not be made";
        case ERROR_WINHTTP_CONNECTION_ERROR: return "the connection was reset";
        case ERROR_WINHTTP_SECURE_FAILURE:
        case ERROR_WINHTTP_SECURE_INVALID_CERT:
        case ERROR_WINHTTP_SECURE_CERT_DATE_INVALID:
        case ERROR_WINHTTP_SECURE_CERT_CN_INVALID:
        case ERROR_WINHTTP_SECURE_INVALID_CA:
        case ERROR_WINHTTP_SECURE_CERT_REVOKED:
        case ERROR_WINHTTP_SECURE_CHANNEL_ERROR: return "the TLS connection failed (certificate or protocol)";
        case ERROR_WINHTTP_REDIRECT_FAILED:
            return "a redirect was refused (from https to http, or more than " + std::to_string(lim.max_redirects) + ")";
        case ERROR_WINHTTP_INVALID_URL:
        case ERROR_WINHTTP_UNRECOGNIZED_SCHEME: return "the URL is not valid";
        case ERROR_WINHTTP_INVALID_SERVER_RESPONSE:
        case ERROR_WINHTTP_HEADER_NOT_FOUND: return "the answer was not valid HTTP";
        case ERROR_WINHTTP_AUTO_PROXY_SERVICE_ERROR:
        case ERROR_WINHTTP_UNABLE_TO_DOWNLOAD_SCRIPT:
        case ERROR_WINHTTP_BAD_AUTO_PROXY_SCRIPT: return "the system proxy settings could not be applied";
        default: return "WinHTTP error " + std::to_string(e);
    }
}

struct Handle {
    HINTERNET h = nullptr;
    explicit Handle(HINTERNET x) : h(x) {}
    ~Handle() {
        if (h) WinHttpCloseHandle(h);
    }
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
};

Result<std::vector<uint8_t>> download(HINTERNET session, std::string_view url, const FetchLimits& lim) {
    const auto t0 = Clock::now();
    const auto too_long = [&] { return ms_since(t0) > lim.total_ms; };
    const auto too_long_error = [&] {
        return fail("the download took longer than {} s", (lim.total_ms + 999) / 1000);
    };
    if (!starts_with_ci(url, "http://") && !starts_with_ci(url, "https://")) return fail("only http and https URLs are fetched");
    if (url.size() > 8192) return fail("the URL is longer than 8,192 characters");
    for (const char c : url)
        if (static_cast<unsigned char>(c) < 0x20 || c == 0x7F) return fail("the URL holds control characters");
    std::wstring w = widen(url);
    if (const size_t hash = w.find(L'#'); hash != std::wstring::npos) w.resize(hash);   // a fragment is not sent
    URL_COMPONENTS uc{};
    uc.dwStructSize = sizeof uc;
    uc.dwHostNameLength = uc.dwUrlPathLength = uc.dwExtraInfoLength = static_cast<DWORD>(-1);
    if (!WinHttpCrackUrl(w.c_str(), static_cast<DWORD>(w.size()), 0, &uc)) return fail("the URL is not valid");
    if (uc.nScheme != INTERNET_SCHEME_HTTP && uc.nScheme != INTERNET_SCHEME_HTTPS) return fail("only http and https URLs are fetched");
    if (uc.lpszHostName == nullptr || uc.dwHostNameLength == 0) return fail("the URL names no host");
    const std::wstring host(uc.lpszHostName, uc.dwHostNameLength);
    std::wstring path;
    if (uc.lpszUrlPath) path.assign(uc.lpszUrlPath, uc.dwUrlPathLength);
    if (uc.lpszExtraInfo) path.append(uc.lpszExtraInfo, uc.dwExtraInfoLength);
    if (path.empty() || path[0] != L'/') path.insert(path.begin(), L'/');

    const Handle conn(WinHttpConnect(session, host.c_str(), uc.nPort, 0));
    if (!conn.h) return fail("{}", why(GetLastError(), lim));
    const Handle req(WinHttpOpenRequest(conn.h, L"GET", path.c_str(), nullptr, WINHTTP_NO_REFERER,
                                        WINHTTP_DEFAULT_ACCEPT_TYPES,
                                        uc.nScheme == INTERNET_SCHEME_HTTPS ? WINHTTP_FLAG_SECURE : 0));
    if (!req.h) return fail("{}", why(GetLastError(), lim));
    // Every wait gets the phase limit or what is left of the total, whichever is less, so a server that sends a byte
    // now and then cannot stretch the download. WinHTTP fires its timeouts on a coarse timer (measured: a limit of
    // 0.5 to 2 s fires after 4 s, one of 6 s after 8 s), so a wait ends up to 4 s after its limit.
    const auto wait_ms = [&] {
        const double left = static_cast<double>(lim.total_ms) - ms_since(t0);
        return static_cast<int>(std::max(1.0, std::min(static_cast<double>(lim.phase_ms), left)));
    };
    const auto failed = [&] {   // after a WinHTTP call returned FALSE
        const DWORD e = GetLastError();
        if (e == ERROR_WINHTTP_TIMEOUT && too_long()) return too_long_error();
        return fail("{}", why(e, lim));
    };
    const int w0 = wait_ms();
    WinHttpSetTimeouts(req.h, w0, w0, w0, w0);
    DWORD v = static_cast<DWORD>(w0);   // the wait for the answer's head has an option of its own (90 s by default)
    WinHttpSetOption(req.h, WINHTTP_OPTION_RECEIVE_RESPONSE_TIMEOUT, &v, sizeof v);
    v = lim.max_redirects;
    WinHttpSetOption(req.h, WINHTTP_OPTION_MAX_HTTP_AUTOMATIC_REDIRECTS, &v, sizeof v);
    v = WINHTTP_DECOMPRESSION_FLAG_ALL;
    WinHttpSetOption(req.h, WINHTTP_OPTION_DECOMPRESSION, &v, sizeof v);

    if (!WinHttpSendRequest(req.h, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0)) return failed();
    if (too_long()) return too_long_error();
    v = static_cast<DWORD>(wait_ms());
    WinHttpSetOption(req.h, WINHTTP_OPTION_RECEIVE_RESPONSE_TIMEOUT, &v, sizeof v);
    if (!WinHttpReceiveResponse(req.h, nullptr)) return failed();
    if (too_long()) return too_long_error();
    DWORD status = 0, size = sizeof status;
    if (!WinHttpQueryHeaders(req.h, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_HEADER_NAME_BY_INDEX,
                             &status, &size, WINHTTP_NO_HEADER_INDEX))
        return fail("the answer has no status");
    if (status < 200 || status > 299) return fail("the server answered HTTP {}", status);
    uint64_t declared = 0;
    size = sizeof declared;
    const bool has_length = WinHttpQueryHeaders(req.h, WINHTTP_QUERY_CONTENT_LENGTH | WINHTTP_QUERY_FLAG_NUMBER64,
                                                WINHTTP_HEADER_NAME_BY_INDEX, &declared, &size, WINHTTP_NO_HEADER_INDEX);
    if (has_length && declared > lim.max_bytes)
        return fail("the answer has {} bytes, more than the {} this server fetches", declared, mib(lim.max_bytes));
    std::vector<uint8_t> body;
    if (has_length) body.reserve(static_cast<size_t>(declared));
    for (;;) {
        v = static_cast<DWORD>(wait_ms());
        WinHttpSetOption(req.h, WINHTTP_OPTION_RECEIVE_TIMEOUT, &v, sizeof v);
        DWORD avail = 0;
        if (!WinHttpQueryDataAvailable(req.h, &avail)) return failed();
        if (avail == 0) break;
        const size_t at = body.size();
        if (at + avail > lim.max_bytes) return fail("the answer is larger than the {} this server fetches", mib(lim.max_bytes));
        body.resize(at + avail);
        DWORD got = 0;
        if (!WinHttpReadData(req.h, body.data() + at, avail, &got)) return failed();
        body.resize(at + got);
        if (too_long()) return too_long_error();
    }
    return body;
}
#endif

}  // namespace

struct UrlFetcher::Impl {
    FetchLimits lim;
    std::once_flag opened;
#ifdef _WIN32
    HINTERNET session = nullptr;
    DWORD open_error = 0;
#else
    FetchSession* session = nullptr;
#endif

    mutable std::mutex mu;
    std::list<std::pair<std::string, FetchedBytes>> lru;   // newest first
    std::unordered_map<std::string_view, std::list<std::pair<std::string, FetchedBytes>>::iterator> map;   // keys view into lru
    // Failed URLs: their error until a time, newest first, at most lim.failures_kept.
    struct Failure {
        std::string url, message;
        Clock::time_point until;
    };
    std::list<Failure> failed;
    std::unordered_map<std::string_view, std::list<Failure>::iterator> failed_map;   // keys view into failed
    FetchStats st;

    void forget_failure(std::list<Failure>::iterator it) {
        failed_map.erase(it->url);
        failed.erase(it);
    }

    void keep_failure(std::string_view url, const std::string& message) {
        if (lim.failure_ms == 0 || lim.failures_kept == 0) return;
        std::lock_guard lock(mu);
        if (const auto it = failed_map.find(url); it != failed_map.end()) forget_failure(it->second);
        while (failed.size() >= lim.failures_kept) forget_failure(std::prev(failed.end()));
        failed.push_front({std::string(url), message, Clock::now() + std::chrono::milliseconds(lim.failure_ms)});
        failed_map.emplace(failed.front().url, failed.begin());
    }

    // Keeps `b` under `url` and gives back what is kept there: `b`, or the body another request kept first.
    FetchedBytes keep(std::string_view url, FetchedBytes b) {
        std::lock_guard lock(mu);
        if (const auto it = map.find(url); it != map.end()) {
            lru.splice(lru.begin(), lru, it->second);
            return it->second->second;
        }
        const uint64_t n = b->size();
        if (n > lim.cache_bytes) return b;   // larger than the whole cache: used once, not kept
        while (!lru.empty() && st.bytes_cached + n > lim.cache_bytes) {
            st.bytes_cached -= lru.back().second->size();
            map.erase(lru.back().first);
            lru.pop_back();
            ++st.evictions;
        }
        lru.emplace_front(std::string(url), b);
        map.emplace(lru.front().first, lru.begin());
        st.bytes_cached += n;
        return b;
    }
};

UrlFetcher::UrlFetcher(const FetchLimits& limits) : impl_(std::make_unique<Impl>()) { impl_->lim = limits; }

UrlFetcher::~UrlFetcher() {
#ifdef _WIN32
    if (impl_->session) WinHttpCloseHandle(impl_->session);
#else
    fetch_session_close(impl_->session);
#endif
}

Result<FetchedBytes> UrlFetcher::get(std::string_view url) {
    Impl& m = *impl_;
    {
        std::lock_guard lock(m.mu);
        if (const auto it = m.map.find(url); it != m.map.end()) {
            m.lru.splice(m.lru.begin(), m.lru, it->second);
            ++m.st.hits;
            return it->second->second;
        }
        if (const auto it = m.failed_map.find(url); it != m.failed_map.end()) {
            if (Clock::now() < it->second->until) {
                ++m.st.failure_hits;
                return std::unexpected(Error{it->second->message});
            }
            m.forget_failure(it->second);   // expired: try again
        }
    }
#ifdef _WIN32
    std::call_once(m.opened, [&] {
        // A plain name and nothing about this machine; the system's proxy settings (and its automatic proxy
        // script) as every other program here uses them.
        m.session = WinHttpOpen(L"Nibbler", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_NO_PROXY_NAME,
                                WINHTTP_NO_PROXY_BYPASS, 0);
        if (!m.session) m.open_error = GetLastError();
    });
    if (!m.session) return fail("WinHTTP could not start (error {})", m.open_error);
    const auto t0 = Clock::now();
    Result<std::vector<uint8_t>> r = download(m.session, url, m.lim);
#else
    std::call_once(m.opened, [&] { m.session = fetch_session_open(); });
    if (!m.session) return fail("libcurl could not start");
    const auto t0 = Clock::now();
    Result<std::vector<uint8_t>> r = fetch_download(*m.session, url, m.lim);
#endif
    {
        std::lock_guard lock(m.mu);
        ++m.st.downloads;
        m.st.download_ms += ms_since(t0);
        if (!r) ++m.st.failures;
        else m.st.bytes_downloaded += r->size();
    }
    if (!r) {
        m.keep_failure(url, r.error().message);
        return std::unexpected(std::move(r.error()));
    }
    return m.keep(url, std::make_shared<const std::vector<uint8_t>>(std::move(*r)));
}

FetchStats UrlFetcher::stats() const {
    std::lock_guard lock(impl_->mu);
    FetchStats s = impl_->st;
    s.entries = impl_->map.size();
    s.failures_kept = impl_->failed.size();
    return s;
}

}  // namespace fp4::server
