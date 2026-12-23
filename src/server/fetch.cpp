// fetch.cpp - UrlFetcher (fetch.h): WinHTTP in its synchronous mode on the request's own connection thread, one
// session for the server (opened on first use, so the system proxy is looked up once), the bodies by URL in one LRU
// list with a map into it, and failed URLs with their error and expiry in another; one short lock around each
// lookup and each insert, never around a download. On Linux the download is fetch_linux.cpp (libcurl); the cache
// and the failures are this file on both systems.
//
// Addresses (fetch_guard.h), unless FetchLimits::allow_private: WinHTTP has no hook between its name lookup and its
// connect, and its own redirects would reach a hop before anything here sees it. So redirects are followed here, one
// request per hop, and every hop is checked before its request: the host in its ASCII form (IdnToAscii, which maps
// look-alikes as WinHTTP's own lookup would) and its spelling, then its addresses by a lookup of our own (at least
// one, all public: whether the system's proxy settings send the request through a proxy is known only after it is
// sent, so a name this machine cannot resolve is refused as a proxy might resolve it to anything). The request is then
// held to a checked address: plain http by that address in the URL and the name in the Host line, which a direct
// connection and a proxy's request line both carry; https by WINHTTP_OPTION_RESOLUTION_HOSTNAME, which WinHTTP
// resolves instead of the name (TLS name and certificate check stay the URL's), so a name whose answer changes after
// the check (DNS rebinding) still reaches only the checked address. A proxy's https CONNECT names the URL's host
// whatever is set (measured 2026-12-23); that hop rests on the check and on the proxy's own rules. After the request is
// sent, the address connected to is read back (WINHTTP_OPTION_CONNECTION_INFO) and must be a checked one, a public
// one, or an address of the proxy the request handle names (WINHTTP_OPTION_PROXY); an unreadable answer refuses. The
// read-back comes after the request is sent, as WinHTTP has no hook before its connect: with the pin it is the second
// line, not the first. The certificate check is told to fetch nothing (WINHTTP_SERVER_CERT_CHAIN_DISABLE_AIA on every
// https request; on the session WinHTTP refuses it): Windows' chain building would otherwise GET the issuer URL (AIA) a
// server's certificate names, any address at all, inside WinHttpSendRequest, where no check here sees it (measured
// 2026-12-23 with a certificate pointing at 127.0.0.1). The cost, the same as with OpenSSL on Linux: a server that
// leaves out its intermediate certificate fails unless Windows has that certificate already.
#include "src/server/fetch.h"

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <winhttp.h>

#include "src/server/fetch_guard.h"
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

std::string narrow(std::wstring_view w) {
    if (w.empty()) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    std::string s(static_cast<size_t>(n > 0 ? n : 0), '\0');
    if (n > 0) WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), s.data(), n, nullptr, nullptr);
    return s;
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
    explicit Handle(HINTERNET x = nullptr) : h(x) {}
    ~Handle() {
        if (h) WinHttpCloseHandle(h);
    }
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    Handle& operator=(Handle&& o) noexcept {
        if (this != &o) {
            if (h) WinHttpCloseHandle(h);
            h = std::exchange(o.h, nullptr);
        }
        return *this;
    }
};

bool redirect_status(DWORD status) { return status == 301 || status == 302 || status == 303 || status == 307 || status == 308; }

// The address a sent request is connected to: the server's, or the proxy's.
std::optional<IpAddress> connected_address(HINTERNET req) {
    WINHTTP_CONNECTION_INFO ci{};
    ci.cbSize = sizeof ci;
    DWORD n = sizeof ci;
    if (!WinHttpQueryOption(req, WINHTTP_OPTION_CONNECTION_INFO, &ci, &n)) return std::nullopt;
    return address_of(&ci.RemoteAddress, sizeof ci.RemoteAddress);
}

// Whether `to` is an address of the proxy that took the request, as the request handle names it once it is sent
// (measured 2026-12-23: NAMED_PROXY and the proxy's list through a proxy, NO_PROXY for a direct request of the
// automatic-proxy session).
bool proxy_address(HINTERNET req, const IpAddress& to, uint32_t timeout_ms) {
    WINHTTP_PROXY_INFO pi{};
    DWORD n = sizeof pi;
    if (!WinHttpQueryOption(req, WINHTTP_OPTION_PROXY, &pi, &n)) return false;
    const bool named = pi.dwAccessType == WINHTTP_ACCESS_TYPE_NAMED_PROXY && pi.lpszProxy;
    const std::string list = named ? narrow(pi.lpszProxy) : std::string();
    if (pi.lpszProxy) GlobalFree(pi.lpszProxy);
    if (pi.lpszProxyBypass) GlobalFree(pi.lpszProxyBypass);
    return proxy_list_has(list, to, timeout_ms);
}

// `transient`: the failure may not hold for long (fetch_guard.h, check_host), so it is not kept as the URL's answer.
Result<std::vector<uint8_t>> download(HINTERNET session, std::string_view url, const FetchLimits& lim,
                                      const AddressGuard& guard, bool& transient) {
    const auto t0 = Clock::now();
    const auto too_long = [&] { return ms_since(t0) > lim.total_ms; };
    const auto too_long_error = [&] {
        return fail("the download took longer than {} s", (lim.total_ms + 999) / 1000);
    };
    const auto redirect_error = [&] {
        return fail("a redirect was refused (from https to http, or more than {})", lim.max_redirects);
    };
    if (!starts_with_ci(url, "http://") && !starts_with_ci(url, "https://")) return fail("only http and https URLs are fetched");
    if (url.size() > 8192) return fail("the URL is longer than 8,192 characters");
    for (const char c : url)
        if (static_cast<unsigned char>(c) < 0x20 || c == 0x7F) return fail("the URL holds control characters");
    // Every wait gets the phase limit or what is left of the total, whichever is less, so a server that sends a byte
    // now and then cannot stretch the download. WinHTTP fires its timeouts on a coarse timer (measured: a limit of
    // 0.5 to 2 s fires after 4 s, one of 6 s after 8 s), so a wait ends up to 4 s after its limit.
    const auto wait_ms = [&] {
        const double left = static_cast<double>(lim.total_ms) - ms_since(t0);
        return static_cast<int>(std::max(1.0, std::min(static_cast<double>(lim.phase_ms), left)));
    };
    const auto failed = [&](DWORD e) {   // after a WinHTTP call returned FALSE with error e
        if (e == ERROR_WINHTTP_TIMEOUT && too_long()) return too_long_error();
        return fail("{}", why(e, lim));
    };

    std::string current(url.substr(0, url.find('#')));   // a fragment is not sent
    bool from_https = false;
    // One request per hop (WinHTTP's own following is off), so each hop is checked as the first is, under the rules
    // WinHTTP had: http and https only, never from https to http, at most max_redirects.
    for (uint32_t redirects = 0;; ++redirects) {
        const bool redirect = redirects > 0;
        const std::wstring w = widen(current);
        URL_COMPONENTS uc{};
        uc.dwStructSize = sizeof uc;
        uc.dwHostNameLength = uc.dwUrlPathLength = uc.dwExtraInfoLength = static_cast<DWORD>(-1);
        if (!WinHttpCrackUrl(w.c_str(), static_cast<DWORD>(w.size()), 0, &uc)) {
            if (redirect) return redirect_error();
            return fail("the URL is not valid");
        }
        if (uc.nScheme != INTERNET_SCHEME_HTTP && uc.nScheme != INTERNET_SCHEME_HTTPS) {
            if (redirect) return redirect_error();
            return fail("only http and https URLs are fetched");
        }
        if (redirect && from_https && uc.nScheme == INTERNET_SCHEME_HTTP) return redirect_error();
        from_https = uc.nScheme == INTERNET_SCHEME_HTTPS;
        if (uc.lpszHostName == nullptr || uc.dwHostNameLength == 0) return fail("the URL names no host");
        const std::wstring host(uc.lpszHostName, uc.dwHostNameLength);
        std::wstring path;
        if (uc.lpszUrlPath) path.assign(uc.lpszUrlPath, uc.dwUrlPathLength);
        if (uc.lpszExtraInfo) path.append(uc.lpszExtraInfo, uc.dwExtraInfoLength);
        if (path.empty() || path[0] != L'/') path.insert(path.begin(), L'/');
        const bool https = uc.nScheme == INTERNET_SCHEME_HTTPS;

        // The host the request names (its ASCII form) and its checked addresses, tried in turn while a connection
        // cannot be made, as WinHTTP tries a name's addresses; without the guard, WinHTTP's own lookup of the URL's host.
        std::string name = narrow(host);
        if (name.find(':') != std::string::npos && !name.starts_with("[")) name = "[" + name + "]";   // IPv6
        std::vector<IpAddress> checked;
        if (guard.active()) {
            const auto ascii = ascii_host(name);
            if (!ascii) return fail("the host name {} has no ASCII form (an international name that does not convert)", name);
            name = *ascii;
            auto c = guard.check_host(name, redirect, true, static_cast<uint32_t>(wait_ms()), &transient);
            if (!c) return std::unexpected(std::move(c.error()));
            checked = std::move(*c);
            if (too_long()) return too_long_error();
        }

        Handle conn, req;
        DWORD send_error = 0;
        for (size_t i = 0; i < std::max<size_t>(checked.size(), 1); ++i) {
            // Held to a checked address: plain http by that address in the URL and the name in the Host line, https
            // by WINHTTP_OPTION_RESOLUTION_HOSTNAME (the header comment says what each holds through a proxy).
            std::optional<IpAddress> pin;
            if (guard.active()) pin = guard.test_pin() ? *guard.test_pin() : checked[i];
            const bool by_url = pin && !https;
            const std::wstring server = by_url ? widen(pin->url_text()) : guard.active() ? widen(name) : host;
            req = Handle();
            conn = Handle(WinHttpConnect(session, server.c_str(), uc.nPort, 0));
            if (!conn.h) return fail("{}", why(GetLastError(), lim));
            req = Handle(WinHttpOpenRequest(conn.h, L"GET", path.c_str(), nullptr, WINHTTP_NO_REFERER,
                                            WINHTTP_DEFAULT_ACCEPT_TYPES, https ? WINHTTP_FLAG_SECURE : 0));
            if (!req.h) return fail("{}", why(GetLastError(), lim));
            const int w0 = wait_ms();
            WinHttpSetTimeouts(req.h, w0, w0, w0, w0);
            DWORD v = static_cast<DWORD>(w0);   // the wait for the answer's head has an option of its own (90 s by default)
            WinHttpSetOption(req.h, WINHTTP_OPTION_RECEIVE_RESPONSE_TIMEOUT, &v, sizeof v);
            v = WINHTTP_OPTION_REDIRECT_POLICY_NEVER;
            WinHttpSetOption(req.h, WINHTTP_OPTION_REDIRECT_POLICY, &v, sizeof v);
            v = WINHTTP_DECOMPRESSION_FLAG_ALL;
            WinHttpSetOption(req.h, WINHTTP_OPTION_DECOMPRESSION, &v, sizeof v);
            // Every https request, also with --image-fetch-private: the certificate check fetches no URL a server
            // names. (A plain http request has no certificate; WinHTTP refuses the option there, error 12019.)
            v = WINHTTP_SERVER_CERT_CHAIN_DISABLE_AIA;
            if (https && !WinHttpSetOption(req.h, WINHTTP_OPTION_SERVER_CERT_CHAIN_BUILD_FLAGS, &v, sizeof v))
                return fail("WinHTTP could not be kept from fetching certificate URLs (error {})", GetLastError());
            if (by_url) {
                const std::wstring line = L"Host: " + widen(host_line(name, uc.nPort, false));
                if (!WinHttpAddRequestHeaders(req.h, line.c_str(), static_cast<DWORD>(-1L),
                                              WINHTTP_ADDREQ_FLAG_ADD | WINHTTP_ADDREQ_FLAG_REPLACE))
                    return fail("WinHTTP could not be held to the checked address (error {})", GetLastError());
            } else if (pin) {
                std::wstring text = widen(pin->text());
                if (!WinHttpSetOption(req.h, WINHTTP_OPTION_RESOLUTION_HOSTNAME, text.data(),
                                      static_cast<DWORD>(text.size() * sizeof(wchar_t))))
                    return fail("WinHTTP could not be held to the checked address (error {})", GetLastError());
            }
            if (WinHttpSendRequest(req.h, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0)) {
                send_error = 0;
                break;
            }
            send_error = GetLastError();
            if (send_error != ERROR_WINHTTP_CANNOT_CONNECT && send_error != ERROR_WINHTTP_TIMEOUT) break;
            if (too_long()) break;
        }
        if (send_error != 0) return failed(send_error);
        if (guard.active()) {
            // The address connected to: a checked one (the pin held), a public one, or the proxy's, the machine
            // owner's choice, which a request in its hands goes to. Anything else is a connection nothing checked,
            // whatever the request handle says about proxies (a bypass entry, a script's DIRECT); unreadable: refused.
            const auto to = connected_address(req.h);
            if (!to) return fail("the address connected to could not be read, so it could not be checked");
            const bool was_checked = std::any_of(checked.begin(), checked.end(),
                                                 [&](const IpAddress& c) { return unmapped(c) == unmapped(*to); });
            if (!was_checked && guard.kind(*to) != AddressKind::kPublic &&
                !proxy_address(req.h, *to, static_cast<uint32_t>(wait_ms())))
                return fail("{}", guard.refusal(name, *to, redirect, "connected to an address that was not checked"));
        }
        if (too_long()) return too_long_error();
        DWORD v = static_cast<DWORD>(wait_ms());
        WinHttpSetOption(req.h, WINHTTP_OPTION_RECEIVE_RESPONSE_TIMEOUT, &v, sizeof v);
        if (!WinHttpReceiveResponse(req.h, nullptr)) return failed(GetLastError());
        if (too_long()) return too_long_error();
        DWORD status = 0, size = sizeof status;
        if (!WinHttpQueryHeaders(req.h, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_HEADER_NAME_BY_INDEX,
                                 &status, &size, WINHTTP_NO_HEADER_INDEX))
            return fail("the answer has no status");
        if (redirect_status(status)) {
            // The Location, made absolute against this hop's URL; the next hop's scheme is checked as it is cracked.
            DWORD bytes = 0;
            WinHttpQueryHeaders(req.h, WINHTTP_QUERY_LOCATION, WINHTTP_HEADER_NAME_BY_INDEX, WINHTTP_NO_OUTPUT_BUFFER,
                                &bytes, WINHTTP_NO_HEADER_INDEX);
            if (bytes == 0 || redirects >= lim.max_redirects) return redirect_error();
            std::wstring location(bytes / sizeof(wchar_t), L'\0');
            if (!WinHttpQueryHeaders(req.h, WINHTTP_QUERY_LOCATION, WINHTTP_HEADER_NAME_BY_INDEX, location.data(), &bytes,
                                     WINHTTP_NO_HEADER_INDEX))
                return redirect_error();
            location.resize(bytes / sizeof(wchar_t));
            const auto next = resolve_redirect(current, narrow(location));
            if (!next || next->size() > 8192) return redirect_error();
            for (const char c : *next)
                if (static_cast<unsigned char>(c) < 0x20 || c == 0x7F) return redirect_error();
            current = *next;
            continue;
        }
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
            if (!WinHttpQueryDataAvailable(req.h, &avail)) return failed(GetLastError());
            if (avail == 0) break;
            const size_t at = body.size();
            if (at + avail > lim.max_bytes) return fail("the answer is larger than the {} this server fetches", mib(lim.max_bytes));
            body.resize(at + avail);
            DWORD got = 0;
            if (!WinHttpReadData(req.h, body.data() + at, avail, &got)) return failed(GetLastError());
            body.resize(at + got);
            if (too_long()) return too_long_error();
        }
        return body;
    }
}
#endif

}  // namespace

struct UrlFetcher::Impl {
    FetchLimits lim;
    std::once_flag opened;
#ifdef _WIN32
    HINTERNET session = nullptr;
    DWORD open_error = 0;
    std::unique_ptr<AddressGuard> guard;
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
        // script) as every other program here uses them; the tests' proxy instead when they name one (WinHTTP sends a
        // request for a loopback address direct even then, measured 2026-12-23, so the tests' proxied hosts are not).
        if (m.lim.test_proxy.empty())
            m.session = WinHttpOpen(L"Nibbler", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_NO_PROXY_NAME,
                                    WINHTTP_NO_PROXY_BYPASS, 0);
        else
            m.session = WinHttpOpen(L"Nibbler", WINHTTP_ACCESS_TYPE_NAMED_PROXY, widen(m.lim.test_proxy).c_str(),
                                    WINHTTP_NO_PROXY_BYPASS, 0);
        if (!m.session) m.open_error = GetLastError();
        m.guard = std::make_unique<AddressGuard>(m.lim);
    });
    if (!m.session) return fail("WinHTTP could not start (error {})", m.open_error);
    const auto t0 = Clock::now();
    bool transient = false;
    Result<std::vector<uint8_t>> r = download(m.session, url, m.lim, *m.guard, transient);
#else
    std::call_once(m.opened, [&] { m.session = fetch_session_open(); });
    if (!m.session) return fail("libcurl could not start");
    const auto t0 = Clock::now();
    bool transient = false;
    Result<std::vector<uint8_t>> r = fetch_download(*m.session, url, m.lim, transient);
#endif
    {
        std::lock_guard lock(m.mu);
        ++m.st.downloads;
        m.st.download_ms += ms_since(t0);
        if (!r) ++m.st.failures;
        else m.st.bytes_downloaded += r->size();
    }
    if (!r) {
        // A refusal for a name lookup that did not answer in time, or found too many lookups waiting, says nothing
        // lasting about the URL: kept, it would refuse the URL for failure_ms after the name server recovered.
        if (!transient) m.keep_failure(url, r.error().message);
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
