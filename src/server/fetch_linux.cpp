// fetch_linux.cpp - the download of fetch_linux.h: libcurl's multi interface driven on the request's own connection
// thread, so the waits are ours: every wait (name lookup, connect, TLS, the answer's head, each read) gets the phase
// limit or what is left of the total, as the WinHTTP side gives its waits. Redirects are followed here, one request
// per hop, so WinHTTP's rule (never from https to http, at most max_redirects) holds on every hop.
//
// Every hop's host is brought to its ASCII form first (ascii_host: an international name converted as libidn2 does,
// which also maps look-alikes such as "ｌｏｃａｌｈｏｓｔ"), and the request carries that form, so the name checked,
// looked up and held to is the one sent. Addresses (fetch_guard.h), unless FetchLimits::allow_private, are checked on
// every hop before its request. The proxy is chosen here with libcurl's rules (proxy_for) and set on the handle, with
// libcurl's own no_proxy reading off, so it is known which of two cases a hop is. Direct: the host as written first,
// then libcurl's open-socket callback sees each address libcurl is about to connect to, after its own name lookup,
// and refuses the ones that are not public (libcurl then tries the name's next address), so a name that resolves to
// 127.0.0.1, or to another address on a second lookup, gains nothing. Through a proxy: the connection is the
// proxy's, the machine owner's choice, so its address is not checked; the URL's host is looked up here, every
// address must be public, and a name that does not resolve here is refused (the proxy, or libcurl itself for a SOCKS
// proxy that takes addresses, would resolve it unchecked). The proxy is then held to a checked address: plain http by
// a URL with that address and the name in the Host line (an HTTP proxy gets it in the request line, a SOCKS proxy as
// its target; CURLOPT_CONNECT_TO would make libcurl tunnel plain http with CONNECT, which proxies often refuse for
// port 80), https by CURLOPT_CONNECT_TO (the CONNECT or SOCKS target is the address; SNI and the certificate check stay
// the name's; measured with libcurl 8.5, 2026-12-23). A redirect's Location is resolved against the URL as the client
// wrote it, never against the address a request was held to.
#include "src/server/fetch_linux.h"

#include <curl/curl.h>
#include <sys/socket.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <format>
#include <mutex>
#include <string>

#include "src/server/fetch_guard.h"

namespace fp4::server {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

bool starts_with_ci(std::string_view s, std::string_view prefix) {
    if (s.size() < prefix.size()) return false;
    for (size_t i = 0; i < prefix.size(); ++i) {
        char c = s[i];
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        if (c != prefix[i]) return false;
    }
    return true;
}

std::string mib(uint64_t bytes) { return std::to_string((bytes + (1u << 20) - 1) >> 20) + " MiB"; }

// libcurl's errors in the words the WinHTTP side uses for the same failures.
std::string why(CURLcode e, const FetchLimits& lim) {
    switch (e) {
        case CURLE_OPERATION_TIMEDOUT:
            return "the server did not answer in time (" + std::to_string((lim.phase_ms + 999) / 1000) + " s per wait)";
        case CURLE_COULDNT_RESOLVE_HOST: return "the host name could not be resolved";
        case CURLE_COULDNT_CONNECT: return "the connection could not be made";
        case CURLE_SEND_ERROR:
        case CURLE_RECV_ERROR:
        case CURLE_GOT_NOTHING:
        case CURLE_PARTIAL_FILE: return "the connection was reset";
        case CURLE_SSL_CONNECT_ERROR:
        case CURLE_PEER_FAILED_VERIFICATION:
        case CURLE_SSL_CERTPROBLEM:
        case CURLE_SSL_CIPHER:
        case CURLE_SSL_CACERT_BADFILE:
        case CURLE_SSL_ISSUER_ERROR:
        case CURLE_SSL_INVALIDCERTSTATUS:
        case CURLE_SSL_PINNEDPUBKEYNOTMATCH:
        case CURLE_USE_SSL_FAILED: return "the TLS connection failed (certificate or protocol)";
        case CURLE_TOO_MANY_REDIRECTS:
            return "a redirect was refused (from https to http, or more than " + std::to_string(lim.max_redirects) + ")";
        case CURLE_URL_MALFORMAT:
        case CURLE_UNSUPPORTED_PROTOCOL: return "the URL is not valid";
        case CURLE_WEIRD_SERVER_REPLY:
        case CURLE_BAD_CONTENT_ENCODING: return "the answer was not valid HTTP";
        case CURLE_COULDNT_RESOLVE_PROXY: return "the system proxy settings could not be applied";
        default: return "libcurl error " + std::to_string(static_cast<int>(e)) + " (" + curl_easy_strerror(e) + ")";
    }
}

// A URL taken apart by libcurl's own parser, the one the request will use.
struct Url {
    CURLU* h = curl_url();
    ~Url() { curl_url_cleanup(h); }
    Url() = default;
    Url(const Url&) = delete;
    Url& operator=(const Url&) = delete;
    std::string part(CURLUPart what, unsigned flags = 0) const {
        char* text = nullptr;
        std::string out;
        if (h && curl_url_get(h, what, &text, flags) == CURLUE_OK && text) out = text;
        curl_free(text);
        return out;
    }
};

bool redirect_status(long status) { return status == 301 || status == 302 || status == 303 || status == 307 || status == 308; }

// One hop's state, as the callbacks see it.
struct Hop {
    CURL* easy = nullptr;
    const FetchLimits* lim = nullptr;
    std::vector<uint8_t>* body = nullptr;
    Clock::time_point moved;    // when the transfer last got somewhere: the phase limit counts from here
    int64_t declared = -1;      // Content-Length of the head being read, -1: none
    bool redirect = false;      // the head read last is a redirect's: its body is not kept
    std::string location;       // the Location line of the head read last
    std::string error;          // set by a callback that ends the transfer
    // The address check of a direct hop (open_public_socket): the guard, the URL's host, whether a redirect led here,
    // the sentence for the first address refused, and how many addresses were let through.
    const AddressGuard* guard = nullptr;
    std::string host;
    bool after_redirect = false;
    std::string refused;
    int allowed = 0;
};

// libcurl's open-socket callback on a direct hop: the address it is about to connect to, after its name lookup.
// CURL_SOCKET_BAD makes libcurl try the name's next address, or fail to connect.
curl_socket_t open_public_socket(void* user, curlsocktype purpose, curl_sockaddr* a) {
    Hop& hop = *static_cast<Hop*>(user);
    try {   // a C callback: nothing may leave it (the interface list is read, and may allocate, in kind())
        // a->addr is declared a sockaddr, and libcurl keeps room for a sockaddr_in6 behind it
        const auto to = address_of(reinterpret_cast<const char*>(a) + offsetof(curl_sockaddr, addr), a->addrlen);
        if (purpose != CURLSOCKTYPE_IPCXN || !to || hop.guard->kind(*to) != AddressKind::kPublic) {
            if (hop.refused.empty())
                hop.refused = to ? hop.guard->refusal(hop.host, *to, hop.after_redirect)
                                 : "the connection would go to an address that is neither IPv4 nor IPv6; "
                                   "--image-fetch-private allows it";
            return CURL_SOCKET_BAD;
        }
    } catch (...) {
        if (hop.refused.empty()) hop.refused = "the address could not be checked";
        return CURL_SOCKET_BAD;
    }
    ++hop.allowed;
    return socket(a->family, a->socktype | SOCK_CLOEXEC, a->protocol);
}

// A head arrives line by line; an empty line ends it. What WinHTTP's caller checks after the head is checked here,
// before a byte of the body is read: the status first, then a declared length over the limit.
size_t on_head(char* data, size_t size, size_t count, void* user) {
    Hop& hop = *static_cast<Hop*>(user);
    const std::string_view line(data, size * count);
    hop.moved = Clock::now();
    if (starts_with_ci(line, "http/")) {   // a new head (after a 100 Continue, say)
        hop.declared = -1;
        hop.location.clear();
    } else if (starts_with_ci(line, "location:")) {
        std::string_view v = line.substr(9);
        while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.remove_prefix(1);
        while (!v.empty() && (v.back() == '\r' || v.back() == '\n' || v.back() == ' ' || v.back() == '\t')) v.remove_suffix(1);
        hop.location.assign(v);
    } else if (starts_with_ci(line, "content-length:")) {
        size_t at = 15;
        while (at < line.size() && (line[at] == ' ' || line[at] == '\t')) ++at;
        if (at < line.size() && line[at] >= '0' && line[at] <= '9')
            hop.declared = static_cast<int64_t>(std::strtoull(std::string(line.substr(at)).c_str(), nullptr, 10));
    } else if (line == "\r\n" || line == "\n") {
        long status = 0;
        curl_easy_getinfo(hop.easy, CURLINFO_RESPONSE_CODE, &status);
        if (status >= 100 && status <= 199) return line.size();   // the real head follows
        hop.redirect = redirect_status(status);
        if (hop.redirect) return line.size();   // followed, or reported, when the hop is over
        if (status < 200 || status > 299) {
            hop.error = std::format("the server answered HTTP {}", status);
            return 0;
        }
        if (hop.declared >= 0 && static_cast<uint64_t>(hop.declared) > hop.lim->max_bytes) {
            hop.error = std::format("the answer has {} bytes, more than the {} this server fetches", hop.declared,
                                    mib(hop.lim->max_bytes));
            return 0;
        }
        if (hop.declared > 0) hop.body->reserve(static_cast<size_t>(hop.declared));
    }
    return line.size();
}

// The body as libcurl hands it over, already decompressed, so the limit counts what would be kept.
size_t on_body(char* data, size_t size, size_t count, void* user) {
    Hop& hop = *static_cast<Hop*>(user);
    const size_t n = size * count;
    hop.moved = Clock::now();
    if (hop.redirect) return n;
    if (hop.body->size() + n > hop.lim->max_bytes) {
        hop.error = std::format("the answer is larger than the {} this server fetches", mib(hop.lim->max_bytes));
        return 0;
    }
    const auto* bytes = reinterpret_cast<const uint8_t*>(data);
    hop.body->insert(hop.body->end(), bytes, bytes + n);
    return n;
}

// How many of the steps before the answer are behind the transfer: name lookup, connect, TLS, request sent.
int steps_done(CURL* easy) {
    int n = 0;
    for (const CURLINFO what : {CURLINFO_NAMELOOKUP_TIME_T, CURLINFO_CONNECT_TIME_T, CURLINFO_APPCONNECT_TIME_T,
                                CURLINFO_PRETRANSFER_TIME_T}) {
        curl_off_t t = 0;
        if (curl_easy_getinfo(easy, what, &t) == CURLE_OK && t > 0) ++n;
    }
    return n;
}

}  // namespace

struct FetchSession {
    // A multi handle owns the connections it has open and its certificate store; the easy handle is the request.
    struct Handles {
        CURLM* multi = nullptr;
        CURL* easy = nullptr;
    };
    static constexpr size_t kKept = 4;   // idle pairs kept; more requests at once make their own and drop them after
    std::mutex mu;
    std::vector<Handles> idle;
    curl_slist* headers = nullptr;   // read-only after open, shared by every request

    Handles take() {
        {
            std::lock_guard lock(mu);
            if (!idle.empty()) {
                const Handles h = idle.back();
                idle.pop_back();
                return h;
            }
        }
        Handles h{curl_multi_init(), curl_easy_init()};
        if (!h.multi || !h.easy) {
            drop(h);
            return {};
        }
        return h;
    }
    void give_back(Handles h) {
        {
            std::lock_guard lock(mu);
            if (idle.size() < kKept) {
                idle.push_back(h);
                return;
            }
        }
        drop(h);
    }
    static void drop(Handles h) {
        if (h.easy) curl_easy_cleanup(h.easy);
        if (h.multi) curl_multi_cleanup(h.multi);
    }
};

FetchSession* fetch_session_open() {
    if (curl_global_init(CURL_GLOBAL_DEFAULT) != CURLE_OK) return nullptr;
    auto* s = new FetchSession;
    // WinHTTP sends no Accept line; libcurl would send "Accept: */*". The same request on both systems, so a server
    // that chooses a picture's format by it gives both the same bytes (and the prompt the same pads).
    s->headers = curl_slist_append(nullptr, "Accept:");
    return s;
}

void fetch_session_close(FetchSession* session) noexcept {
    if (!session) return;
    for (const FetchSession::Handles& h : session->idle) FetchSession::drop(h);
    curl_slist_free_all(session->headers);
    delete session;
}

Result<std::vector<uint8_t>> fetch_download(FetchSession& session, std::string_view url, const FetchLimits& lim,
                                            bool& transient) {
    transient = false;
    const auto t0 = Clock::now();
    const auto too_long_error = [&] { return fail("the download took longer than {} s", (lim.total_ms + 999) / 1000); };
    const auto redirect_error = [&] {
        return fail("a redirect was refused (from https to http, or more than {})", lim.max_redirects);
    };
    // The same checks in the same order as the WinHTTP side makes before it opens a connection.
    if (!starts_with_ci(url, "http://") && !starts_with_ci(url, "https://")) return fail("only http and https URLs are fetched");
    if (url.size() > 8192) return fail("the URL is longer than 8,192 characters");
    for (const char c : url)
        if (static_cast<unsigned char>(c) < 0x20 || c == 0x7F) return fail("the URL holds control characters");
    std::string current(url.substr(0, url.find('#')));   // a fragment is not sent
    std::string scheme;
    {
        Url u;
        // CURLU_URLENCODE: blanks and bytes over 0x7F in the path are sent percent-encoded, as WinHTTP sends them
        const CURLUcode rc = u.h ? curl_url_set(u.h, CURLUPART_URL, current.c_str(), CURLU_URLENCODE) : CURLUE_OUT_OF_MEMORY;
        if (rc == CURLUE_NO_HOST) return fail("the URL names no host");
        if (rc != CURLUE_OK) return fail("the URL is not valid");
        if (u.part(CURLUPART_HOST).empty()) return fail("the URL names no host");
        scheme = u.part(CURLUPART_SCHEME);
        current = u.part(CURLUPART_URL);
    }

    const FetchSession::Handles h = session.take();
    if (!h.easy) return fail("libcurl could not start");
    struct Return {   // the handles go back on every way out
        FetchSession& s;
        FetchSession::Handles h;
        ~Return() { s.give_back(h); }
    } give_back{session, h};

    const AddressGuard guard(lim);
    std::vector<uint8_t> body;
    for (uint32_t redirects = 0;; ++redirects) {
        Hop hop;
        hop.easy = h.easy;
        hop.lim = &lim;
        hop.body = &body;
        hop.moved = Clock::now();
        hop.guard = &guard;
        hop.after_redirect = redirects > 0;
        curl_easy_reset(h.easy);   // options only: the connections and the certificate store stay
        curl_easy_setopt(h.easy, CURLOPT_PROTOCOLS_STR, "http,https");
        curl_easy_setopt(h.easy, CURLOPT_HTTP_VERSION, static_cast<long>(CURL_HTTP_VERSION_1_1));   // what WinHTTP speaks
        curl_easy_setopt(h.easy, CURLOPT_USERAGENT, "Nibbler");   // a plain name and nothing about this machine
        curl_easy_setopt(h.easy, CURLOPT_ACCEPT_ENCODING, "gzip, deflate");   // asked for and decoded, as on Windows
        curl_easy_setopt(h.easy, CURLOPT_FOLLOWLOCATION, 0L);   // redirects are followed below, under our rules
        curl_easy_setopt(h.easy, CURLOPT_NOSIGNAL, 1L);         // threads: no SIGALRM for the name lookup
        curl_easy_setopt(h.easy, CURLOPT_SUPPRESS_CONNECT_HEADERS, 1L);   // a proxy's CONNECT answer is not the head
        curl_easy_setopt(h.easy, CURLOPT_HEADERFUNCTION, on_head);
        curl_easy_setopt(h.easy, CURLOPT_HEADERDATA, &hop);
        curl_easy_setopt(h.easy, CURLOPT_WRITEFUNCTION, on_body);
        curl_easy_setopt(h.easy, CURLOPT_WRITEDATA, &hop);

        // The URL as the request carries it: the host in its ASCII form. libcurl would convert an international name
        // itself only in a UTF-8 locale, and then after the check; converted here, the name checked is the name sent.
        std::string request_url = current, port_text;
        {
            Url u;
            if (!u.h || curl_url_set(u.h, CURLUPART_URL, current.c_str(), 0) != CURLUE_OK) return fail("the URL is not valid");
            const std::string raw = u.part(CURLUPART_HOST);
            const auto ascii = ascii_host(raw);
            if (!ascii) return fail("the host name {} has no ASCII form (an international name that does not convert)", raw);
            hop.host = *ascii;
            if (hop.host != raw) {
                if (curl_url_set(u.h, CURLUPART_HOST, hop.host.c_str(), 0) != CURLUE_OK) return fail("the URL is not valid");
                request_url = u.part(CURLUPART_URL);
            }
            port_text = u.part(CURLUPART_PORT, CURLU_DEFAULT_PORT);
        }
        // This hop's CURLOPT_RESOLVE or CURLOPT_CONNECT_TO entry and its own header list, freed after the transfer is
        // off the handle (declared before `remove` below, so destroyed after it).
        curl_slist* pins = nullptr;
        curl_slist* headers = nullptr;
        struct FreeLists {
            curl_slist*& a;
            curl_slist*& b;
            ~FreeLists() {
                curl_slist_free_all(a);
                curl_slist_free_all(b);
            }
        } free_lists{pins, headers};
        // The proxy is the one of the environment (http_proxy, https_proxy, no_proxy): what other programs on a Linux
        // system use, as the WinHTTP side uses the Windows proxy settings. libcurl reads it itself only with
        // --image-fetch-private; otherwise proxy_for below reads it by libcurl's rules.
        if (guard.active() || !lim.test_proxy.empty()) {
            // Chosen here and set ("" for none), never left to libcurl's lookup: so it is known whether this hop
            // connects to the URL's host or to a proxy. CURLOPT_NOPROXY "" keeps libcurl from reading no_proxy
            // itself: where its reading and proxy_for's differed, a hop given a proxy here would go direct unchecked.
            const std::string proxy =
                !lim.test_proxy.empty()
                    ? (lim.test_proxy.find("://") != std::string::npos ? lim.test_proxy : "http://" + lim.test_proxy)
                    : proxy_for(scheme, hop.host, [](const char* name) -> const char* { return std::getenv(name); });
            curl_easy_setopt(h.easy, CURLOPT_PROXY, proxy.c_str());
            curl_easy_setopt(h.easy, CURLOPT_NOPROXY, "");
            if (guard.active()) {
                const bool direct = proxy.empty();
                // Direct: the host as written now, its addresses at connect. Through a proxy: as written, and by this
                // machine's lookup, the only look at the name the server gets.
                const double left = std::min(static_cast<double>(lim.phase_ms), static_cast<double>(lim.total_ms) - ms_since(t0));
                auto checked = guard.check_host(hop.host, hop.after_redirect, !direct, static_cast<uint32_t>(std::max(1.0, left)),
                                                &transient);
                if (!checked) return std::unexpected(std::move(checked.error()));
                const bool name = !parse_host_address(hop.host);
                if (direct) {
                    // The tests' names (and their test_pin) as libcurl's lookup answers; "+": such an entry ages out
                    // of the multi handle's name cache as a looked-up one does, instead of staying for good.
                    std::vector<IpAddress> to;
                    if (guard.test_pin()) to = {*guard.test_pin()};
                    else if (const auto* t = guard.test_addresses(hop.host)) to = *t;
                    if (name && !to.empty()) {
                        std::string entry = "+" + hop.host + ":" + port_text + ":";
                        for (size_t i = 0; i < to.size(); ++i) entry += (i ? "," : "") + to[i].url_text();
                        pins = curl_slist_append(nullptr, entry.c_str());
                        curl_easy_setopt(h.easy, CURLOPT_RESOLVE, pins);
                    }
                    curl_easy_setopt(h.easy, CURLOPT_OPENSOCKETFUNCTION, open_public_socket);
                    curl_easy_setopt(h.easy, CURLOPT_OPENSOCKETDATA, &hop);
                } else if (name) {
                    const IpAddress pin = guard.test_pin() ? *guard.test_pin() : pin_for_proxy(*checked);
                    if (scheme == "http") {
                        Url u;
                        if (!u.h || curl_url_set(u.h, CURLUPART_URL, request_url.c_str(), 0) != CURLUE_OK ||
                            curl_url_set(u.h, CURLUPART_HOST, pin.url_text().c_str(), 0) != CURLUE_OK)
                            return fail("the URL is not valid");
                        request_url = u.part(CURLUPART_URL);
                        const std::string line =
                            "Host: " + host_line(hop.host, static_cast<uint16_t>(std::atoi(port_text.c_str())), false);
                        headers = curl_slist_append(curl_slist_append(nullptr, "Accept:"), line.c_str());
                    } else {
                        // Empty host and port: this hop's, whatever spelling libcurl compares (a trailing dot, case).
                        const std::string entry = "::" + pin.url_text() + ":" + port_text;
                        pins = curl_slist_append(nullptr, entry.c_str());
                        curl_easy_setopt(h.easy, CURLOPT_CONNECT_TO, pins);
                    }
                }
            }
        }
        curl_easy_setopt(h.easy, CURLOPT_URL, request_url.c_str());
        curl_easy_setopt(h.easy, CURLOPT_HTTPHEADER, headers ? headers : session.headers);

        if (curl_multi_add_handle(h.multi, h.easy) != CURLM_OK) return fail("libcurl could not start");
        struct Remove {   // taking the request off the multi handle ends a transfer that is still running
            FetchSession::Handles h;
            ~Remove() { curl_multi_remove_handle(h.multi, h.easy); }
        } remove{h};

        CURLcode result = CURLE_OK;
        int steps = 0;
        for (bool done = false; !done;) {
            int running = 0;
            if (const CURLMcode mc = curl_multi_perform(h.multi, &running); mc != CURLM_OK)
                return fail("libcurl error: {}", curl_multi_strerror(mc));
            int queued = 0;
            while (const CURLMsg* msg = curl_multi_info_read(h.multi, &queued)) {
                if (msg->msg == CURLMSG_DONE && msg->easy_handle == h.easy) {
                    result = msg->data.result;
                    done = true;
                }
            }
            if (done) break;
            if (const int now_done = steps_done(h.easy); now_done != steps) {
                steps = now_done;
                hop.moved = Clock::now();
            }
            const double total_left = static_cast<double>(lim.total_ms) - ms_since(t0);
            const double phase_left = static_cast<double>(lim.phase_ms) - ms_since(hop.moved);
            if (total_left <= 0) return too_long_error();
            if (phase_left <= 0) return fail("{}", why(CURLE_OPERATION_TIMEDOUT, lim));
            // Sleeps until a socket has something, libcurl's own timers are due, or the nearer limit passes.
            curl_multi_poll(h.multi, nullptr, 0, static_cast<int>(std::min(total_left, phase_left)) + 1, nullptr);
        }
        if (!hop.error.empty()) return std::unexpected(Error{std::move(hop.error)});
        if (result != CURLE_OK) {
            // The refusal when the address check turned an address down and no connection was made (every address
            // refused, or the allowed ones did not answer): the URL leads to a non-public address, and that is what
            // its sender can act on. When a connection was made and then failed (TLS, a reset), that failure.
            if (!hop.refused.empty() && (hop.allowed == 0 || result == CURLE_COULDNT_CONNECT))
                return std::unexpected(Error{std::move(hop.refused)});
            return fail("{}", why(result, lim));
        }
        if (ms_since(t0) > lim.total_ms) return too_long_error();

        long status = 0;
        curl_easy_getinfo(h.easy, CURLINFO_RESPONSE_CODE, &status);
        if (!redirect_status(status)) {
            if (status < 200 || status > 299) return fail("the server answered HTTP {}", status);
            return body;
        }
        // WinHTTP refuses a redirect it cannot follow, whatever the reason: one more than max_redirects, one
        // without a Location, one to another scheme, one from https to http. The Location is made absolute against
        // the URL of this hop as written (a request held to an address carries that address in its URL).
        if (hop.location.empty() || redirects >= lim.max_redirects) return redirect_error();
        const auto next = resolve_redirect(current, hop.location);
        if (!next || next->size() > 8192) return redirect_error();
        for (const char c : *next)
            if (static_cast<unsigned char>(c) < 0x20 || c == 0x7F) return redirect_error();
        Url u;
        if (!u.h || curl_url_set(u.h, CURLUPART_URL, next->c_str(), CURLU_URLENCODE) != CURLUE_OK) return redirect_error();
        const std::string to = u.part(CURLUPART_SCHEME);
        if ((to != "http" && to != "https") || (scheme == "https" && to == "http")) return redirect_error();
        scheme = to;
        curl_url_set(u.h, CURLUPART_FRAGMENT, nullptr, 0);
        current = u.part(CURLUPART_URL);
        body.clear();
    }
}

}  // namespace fp4::server
