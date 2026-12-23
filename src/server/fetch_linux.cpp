// fetch_linux.cpp - the download of fetch_linux.h: libcurl's multi interface driven on the request's own connection
// thread, so the waits are ours: every wait (name lookup, connect, TLS, the answer's head, each read) gets the phase
// limit or what is left of the total, as the WinHTTP side gives its waits. Redirects are followed here, one request
// per hop, so WinHTTP's rule (never from https to http, at most max_redirects) holds on every hop.
//
// Addresses (fetch_guard.h), unless FetchLimits::private_addresses: every hop is checked where its connection is
// made. Without a proxy, libcurl's open-socket callback sees each address it is about to connect to, after the name
// lookup (and for each address it tries), and refuses the ones that are not public, so a name that resolves to
// 127.0.0.1, or to another address the second time it is looked up, is refused too. With a proxy the connection is
// the proxy's: the proxy is the machine owner's choice (http_proxy and the rest), so its address is not checked,
// and the URL's host is checked as written (an address, or a localhost name) before the request; a name is looked
// up by the proxy, which this server cannot see, so behind a proxy its own rules decide what a name reaches (or
// no_proxy keeps the fetch direct and fully checked). To know which of the two a hop is, the proxy is chosen here
// with libcurl's rules (fetch_guard.h proxy_for) and given to libcurl, never left to its own lookup.
#include "src/server/fetch_linux.h"

#include <arpa/inet.h>
#include <curl/curl.h>
#include <netinet/in.h>
#include <sys/socket.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstring>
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
    std::string part(CURLUPart what) const {
        char* text = nullptr;
        std::string out;
        if (h && curl_url_get(h, what, &text, 0) == CURLUE_OK && text) out = text;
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
    std::string error;          // set by a callback that ends the transfer
    std::string refused;        // the first address the open-socket callback refused, and why
};

std::string refusal(std::string_view address, AddressKind kind) {
    return std::format("it leads to {}, a {} address, and this server fetches from public addresses only (it was "
                       "not started with --image-fetch-private)",
                       address, address_kind_name(kind));
}

// libcurl's open-socket callback (no proxy, private addresses refused): the address it is about to connect to,
// after the name lookup. CURL_SOCKET_BAD makes libcurl try the name's next address, or fail to connect.
curl_socket_t open_public_socket(void* user, curlsocktype purpose, curl_sockaddr* a) {
    Hop& hop = *static_cast<Hop*>(user);
    // a->addr is declared a sockaddr, and libcurl keeps room for a sockaddr_in6 behind it
    sockaddr_storage ss{};
    std::memcpy(&ss, reinterpret_cast<const char*>(a) + offsetof(curl_sockaddr, addr),
                std::min<size_t>(a->addrlen, sizeof ss));
    AddressKind kind = AddressKind::kReserved;
    char text[INET6_ADDRSTRLEN] = "an address of another family";
    if (a->family == AF_INET && a->addrlen >= sizeof(sockaddr_in)) {
        const auto& in = reinterpret_cast<const sockaddr_in&>(ss);
        kind = ipv4_kind(reinterpret_cast<const uint8_t*>(&in.sin_addr));
        inet_ntop(AF_INET, &in.sin_addr, text, sizeof text);
    } else if (a->family == AF_INET6 && a->addrlen >= sizeof(sockaddr_in6)) {
        const auto& in6 = reinterpret_cast<const sockaddr_in6&>(ss);
        kind = ipv6_kind(reinterpret_cast<const uint8_t*>(&in6.sin6_addr));
        inet_ntop(AF_INET6, &in6.sin6_addr, text, sizeof text);
    }
    if (purpose != CURLSOCKTYPE_IPCXN || kind != AddressKind::kPublic) {
        if (hop.refused.empty()) hop.refused = refusal(text, kind);
        return CURL_SOCKET_BAD;
    }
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

Result<std::vector<uint8_t>> fetch_download(FetchSession& session, std::string_view url, const FetchLimits& lim) {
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

    std::vector<uint8_t> body;
    for (uint32_t redirects = 0;; ++redirects) {
        Hop hop;
        hop.easy = h.easy;
        hop.lim = &lim;
        hop.body = &body;
        hop.moved = Clock::now();
        curl_easy_reset(h.easy);   // options only: the connections and the certificate store stay
        curl_easy_setopt(h.easy, CURLOPT_URL, current.c_str());
        curl_easy_setopt(h.easy, CURLOPT_PROTOCOLS_STR, "http,https");
        curl_easy_setopt(h.easy, CURLOPT_HTTP_VERSION, static_cast<long>(CURL_HTTP_VERSION_1_1));   // what WinHTTP speaks
        curl_easy_setopt(h.easy, CURLOPT_USERAGENT, "Nibbler");   // a plain name and nothing about this machine
        curl_easy_setopt(h.easy, CURLOPT_HTTPHEADER, session.headers);
        curl_easy_setopt(h.easy, CURLOPT_ACCEPT_ENCODING, "gzip, deflate");   // asked for and decoded, as on Windows
        curl_easy_setopt(h.easy, CURLOPT_FOLLOWLOCATION, 0L);   // redirects are followed below, under our rules
        curl_easy_setopt(h.easy, CURLOPT_NOSIGNAL, 1L);         // threads: no SIGALRM for the name lookup
        curl_easy_setopt(h.easy, CURLOPT_HEADERFUNCTION, on_head);
        curl_easy_setopt(h.easy, CURLOPT_HEADERDATA, &hop);
        curl_easy_setopt(h.easy, CURLOPT_WRITEFUNCTION, on_body);
        curl_easy_setopt(h.easy, CURLOPT_WRITEDATA, &hop);
        // The proxy is the one of the environment (http_proxy, https_proxy, no_proxy), libcurl's default: what
        // other programs on a Linux system use, as the WinHTTP side uses the Windows proxy settings.
        if (!lim.private_addresses) {
            // Chosen here with libcurl's rules and set ("" for none), so it is known whether this hop connects to
            // the URL's host (then every address is checked) or to a proxy (then the host as written).
            Url u;
            if (!u.h || curl_url_set(u.h, CURLUPART_URL, current.c_str(), 0) != CURLUE_OK) return fail("the URL is not valid");
            const std::string host = u.part(CURLUPART_HOST);
            const std::string proxy = proxy_for(u.part(CURLUPART_SCHEME), host, [](const char* name) { return std::getenv(name); });
            curl_easy_setopt(h.easy, CURLOPT_PROXY, proxy.c_str());
            if (proxy.empty()) {
                curl_easy_setopt(h.easy, CURLOPT_OPENSOCKETFUNCTION, open_public_socket);
                curl_easy_setopt(h.easy, CURLOPT_OPENSOCKETDATA, &hop);
            } else if (localhost_name(host)) {
                return fail("it names {}, this machine, and this server fetches from public addresses only (it was "
                            "not started with --image-fetch-private)", host);
            } else if (const auto kind = host_address_kind(host); kind && *kind != AddressKind::kPublic) {
                return fail("{}", refusal(host, *kind));
            }
        }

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
        if (result != CURLE_OK && !hop.refused.empty()) return std::unexpected(Error{std::move(hop.refused)});
        if (result != CURLE_OK) return fail("{}", why(result, lim));
        if (ms_since(t0) > lim.total_ms) return too_long_error();

        long status = 0;
        curl_easy_getinfo(h.easy, CURLINFO_RESPONSE_CODE, &status);
        if (!redirect_status(status)) {
            if (status < 200 || status > 299) return fail("the server answered HTTP {}", status);
            return body;
        }
        // WinHTTP refuses a redirect it cannot follow, whatever the reason: one more than max_redirects, one
        // without a Location, one to another scheme, one from https to http.
        const char* next = nullptr;   // the Location, made absolute by libcurl; owned by the easy handle
        curl_easy_getinfo(h.easy, CURLINFO_REDIRECT_URL, &next);
        if (!next || redirects >= lim.max_redirects) return redirect_error();
        Url u;
        if (!u.h || curl_url_set(u.h, CURLUPART_URL, next, CURLU_URLENCODE) != CURLUE_OK) return redirect_error();
        const std::string to = u.part(CURLUPART_SCHEME);
        if ((to != "http" && to != "https") || (scheme == "https" && to == "http")) return redirect_error();
        scheme = to;
        curl_url_set(u.h, CURLUPART_FRAGMENT, nullptr, 0);
        current = u.part(CURLUPART_URL);
        body.clear();
    }
}

}  // namespace fp4::server
