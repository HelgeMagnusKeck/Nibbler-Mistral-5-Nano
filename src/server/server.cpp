// server.cpp - ApiServer: one catch-all route on fp4_net and our own dispatch (so a trailing slash, the 404/405/501
// bodies and the key rule are Basalt's), the status routes from the engine's snapshot and the server's own records,
// and the helper routes the tests use (/apply-template, /tokenize, /detokenize); without a key Basalt's Host and Origin
// checks (S14 2.2); the dashboard page at / (dashboard.html, compiled in).
#include "src/server/server.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "dashboard_html.h"   // generated from dashboard.html by embed.cmake
#include "src/json/json.h"
#include "src/server/agents.h"
#include "src/server/api.h"
#include "src/server/util.h"
#include "src/text/utf8.h"

namespace fp4::server {

namespace {

net::Config net_config(const ServerConfig& c) {
    net::Config n;
    n.address = c.address;
    n.port = c.port;
    n.max_connections = c.max_connections;
    // Streams can be quiet for a long time while a prompt is read or a request waits for a slot; keep-alive comments
    // keep them going, so only an idle connection between requests is closed.
    return n;
}

std::string_view slot_state(SlotState s) {
    switch (s) {
        case SlotState::prefill: return "prefill";
        case SlotState::decoding: return "decoding";
        default: return "idle";
    }
}

bool constant_time_equal(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    unsigned char d = 0;
    for (size_t i = 0; i < a.size(); ++i) d |= static_cast<unsigned char>(a[i] ^ b[i]);
    return d == 0;
}

// The routes that only take a POST, for the 405 of a GET.
constexpr std::string_view kPostRoutes[] = {"/v1/chat/completions", "/v1/completions",  "/v1/messages",
                                            "/v1/messages/count_tokens", "/v1/responses", "/apply-template",
                                            "/tokenize",           "/detokenize",       "/api/monitor/clear"};

constexpr std::string_view kServed = "this server serves /v1/chat/completions, /v1/completions, /v1/messages and /v1/responses";

// OpenAI families this server does not serve: 501 (S14 2.10).
std::string_view unsupported_family(std::string_view path) {
    constexpr std::string_view kFamilies[] = {"/v1/embeddings", "/v1/audio",   "/v1/images",      "/v1/moderations",
                                              "/v1/files",      "/v1/batches", "/v1/fine_tuning", "/v1/assistants",
                                              "/v1/threads",    "/v1/realtime"};
    for (std::string_view f : kFamilies)
        if (path == f || (path.starts_with(f) && path.size() > f.size() && path[f.size()] == '/')) return f;
    return {};
}

std::string lower(std::string_view s) {
    std::string out(s);
    for (char& c : out)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    return out;
}

// The name in a Host header or an origin's authority, without the port (and an IPv6 address without its brackets).
std::string host_name(std::string_view host) {
    if (host.starts_with('[')) {
        const size_t close = host.find(']');
        return lower(host.substr(1, close == std::string_view::npos ? std::string_view::npos : close - 1));
    }
    if (const size_t colon = host.rfind(':'); colon != std::string_view::npos && host.find(':') == colon)
        host = host.substr(0, colon);
    while (!host.empty() && host.back() == '.') host.remove_suffix(1);
    return lower(host);
}

bool is_ip(std::string_view name) {
    if (name.find(':') != std::string_view::npos) {   // IPv6: hex digits, colons, dots (a v4 tail), a zone
        for (char c : name)
            if (!(std::isxdigit(static_cast<unsigned char>(c)) || c == ':' || c == '.' || c == '%')) return false;
        return true;
    }
    int parts = 0;
    size_t i = 0;
    while (i <= name.size()) {
        size_t j = i;
        while (j < name.size() && name[j] >= '0' && name[j] <= '9') ++j;
        if (j == i || j - i > 3 || std::atoi(std::string(name.substr(i, j - i)).c_str()) > 255) return false;
        ++parts;
        if (j == name.size()) break;
        if (name[j] != '.') return false;
        i = j + 1;
    }
    return parts == 4;
}

bool loopback_name(std::string_view name) {
    return name == "localhost" || name.ends_with(".localhost") || name == "127.0.0.1" || name == "::1";
}

// A name from --allowed-host: "*" any, ".example.com" it and every name below it, else that name.
bool listed(const std::vector<std::string>& list, std::string_view name) {
    for (const std::string& raw : list) {
        const std::string e = lower(raw);
        if (e == "*" || e == name) return true;
        if (e.starts_with('.') && (name == std::string_view(e).substr(1) || name.ends_with(e))) return true;
    }
    return false;
}

// The dashboard page. It needs no key: it holds no data, asks for the key and sends it with every request it makes.
// Its policy lets it load nothing but its own inline code and talk to nothing but this server.
void send_dashboard(net::Response& res) {
    res.header("Cache-Control", "no-cache");
    res.header("X-Content-Type-Options", "nosniff");
    res.header("Referrer-Policy", "no-referrer");
    res.header("Content-Security-Policy",
               "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; "
               "img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'");
    res.send(200, "text/html; charset=utf-8",
             std::string_view(reinterpret_cast<const char*>(kDashboardHtml), static_cast<size_t>(kDashboardHtmlSize)));
}

}  // namespace

void send_json(net::Response& res, int status, std::string_view body, std::string_view request_id) {
    if (!request_id.empty()) res.header("X-Request-Id", request_id);
    res.send(status, "application/json", body);
}

void send_error(net::Response& res, int status, std::string_view type, std::string_view message, std::string_view code) {
    send_json(res, status, error_body(type, message, code, {}, !code.empty()));
}

// Images through vision.h (video is refused: Mistral 5 reads pictures only).
ApiServer::Impl::Impl(const ServerConfig& c, Engine& e, const text::Tokenizer& t, TowerBackend* tower)
    : cfg(c), engine(e), tok(t), encoder(t), metrics(unix_now()), vision(c.vision, tower), since(unix_now()),
      http(net_config(c)) {
    n_ctx = engine.status().n_ctx;
    // The server's own names for the Host check: the listen address, the loopback names, this PC's name (and its
    // mDNS name); host.docker.internal when containers can reach it (bound beyond loopback).
    for (const char* n : {"localhost", "127.0.0.1", "::1"}) host_names.insert(n);
    host_names.insert(host_name(cfg.address));
#ifdef _WIN32
    char pc[256];
    DWORD len = sizeof(pc);
    if (GetComputerNameExA(ComputerNameDnsHostname, pc, &len) && len > 0) {
        host_names.insert(lower(std::string_view(pc, len)));
        host_names.insert(lower(std::string_view(pc, len)) + ".local");
    }
    len = sizeof(pc);
    if (GetComputerNameExA(ComputerNameDnsFullyQualified, pc, &len) && len > 0) host_names.insert(lower(std::string_view(pc, len)));
#else
    // The kernel's host name: its first label is this computer's name (and its mDNS name with .local); the whole of
    // it too, when it was set fully qualified. No resolver is asked: a start must not wait for a name server.
    char pc[256] = {};
    if (gethostname(pc, sizeof pc - 1) == 0 && pc[0] != '\0') {
        const std::string full = lower(pc);
        const std::string first = full.substr(0, full.find('.'));
        if (!first.empty()) {
            host_names.insert(first);
            host_names.insert(first + ".local");
        }
        host_names.insert(full);
    }
#endif
    if (!loopback_name(host_name(cfg.address))) host_names.insert("host.docker.internal");
    routes();
}

bool ApiServer::Impl::host_allowed(const net::Request& req, net::Response& res) const {
    if (!cfg.api_key.empty()) return true;
    const std::string_view host = req.header("host");
    if (!host.data() || host.empty()) return true;
    const std::string name = host_name(host);
    if (is_ip(name) || loopback_name(name) || host_names.contains(name) || listed(cfg.allowed_hosts, name)) return true;
    send_error(res, 403, "forbidden",
               "Host '" + std::string(host) + "' is not allowed: use an IP address or localhost, or start the server "
               "with --allowed-host or an API key (a guard against DNS rebinding)");
    return false;
}

bool ApiServer::Impl::origin_allowed(const net::Request& req, net::Response& res, std::string_view path) const {
    if (!cfg.api_key.empty()) return true;
    if (!path.starts_with("/v1/") && path != "/tokenize" && path != "/detokenize") return true;
    const std::string_view origin = req.header("origin");
    if (!origin.data()) return true;   // not a web page: curl, the SDKs, the agents
    bool ok = listed(cfg.trusted_origins, lower(origin));
    for (const std::string& t : cfg.trusted_origins) ok = ok || t == "*";
    const std::string o = lower(origin);
    const size_t sep = o.find("://");
    if (!ok && sep != std::string::npos && o.compare(0, sep, "http") != 0 && o.compare(0, sep, "https") != 0)
        ok = true;   // an app's own scheme (an editor, an extension), not a page on the web
    if (!ok && sep != std::string::npos) {
        std::string_view authority = std::string_view(o).substr(sep + 3);
        authority = authority.substr(0, authority.find('/'));
        const std::string_view host = req.header("host");
        const std::string name = host_name(authority);
        // The page the server itself serves, a page on this PC by name, or one of the server's own names. An IP is
        // never trusted here: any page can name one.
        ok = (host.data() && lower(host) == authority) || ((loopback_name(name) || host_names.contains(name)) && !is_ip(name));
    }
    if (!ok) {
        send_error(res, 403, "forbidden",
                   "Origin '" + std::string(origin) + "' is not allowed: start the server with --trusted-origin or an "
                   "API key to serve web pages");
        return false;
    }
    const std::string_view ct = req.header("content-type");
    if (!ct.data() || !lower(ct).starts_with("application/json")) {
        send_json(res, 415, R"({"error": {"message": "send application/json"}})");
        return false;
    }
    return true;
}

void ApiServer::Impl::routes() {
    auto handler = [this](net::Request& req, net::Response& res) { dispatch(req, res); };
    http.route(net::Method::kGet, "/*", handler);
    http.route(net::Method::kPost, "/*", handler);
}

bool ApiServer::Impl::authorized(const net::Request& req) const {
    if (cfg.api_key.empty()) return true;   // no key: an Authorization header is ignored (LiteLLM sends "none")
    std::string_view auth = req.header("authorization");
    if (auth.data() && auth.size() > 7 && (auth.substr(0, 7) == "Bearer " || auth.substr(0, 7) == "bearer ") &&
        constant_time_equal(auth.substr(7), cfg.api_key))
        return true;
    const std::string_view x = req.header("x-api-key");
    return x.data() && constant_time_equal(x, cfg.api_key);
}

void ApiServer::Impl::dispatch(net::Request& req, net::Response& res) {
    std::string_view path = req.path;
    while (path.size() > 1 && path.back() == '/') path.remove_suffix(1);   // "/v1/chat/completions/" is the route
    const bool get = req.method == net::Method::kGet || req.method == net::Method::kHead;
    if (path.starts_with("/v1/v1/")) path.remove_prefix(3);   // clients that add /v1 to a base URL that has it

    if (!host_allowed(req, res)) return;
    if (get && (path == "/health" || path == "/api/health")) return health(res);
    if (get && (path == "/" || path == "/dashboard")) return send_dashboard(res);
    if (!authorized(req)) return send_error(res, 401, "authentication_error", "missing or wrong API key");
    // Responses are not kept (stateless, S14 2.6): a stored one is never found.
    if (path.starts_with("/v1/responses/"))
        return send_json(res, 404, responses_error_body("this server keeps no responses (stateless); send the whole "
                                                        "conversation to POST /v1/responses",
                                                        "invalid_request_error", {}, "not_found"));

    if (get) {
        if (path == "/props") return props(res);
        if (path == "/slots") return slots(res);
        if (path == "/metrics") return metrics_route(res);
        if (path == "/v1/status") return status_route(res);   // not /status: Basalt's is another object
        if (path == "/api/monitor") return monitor_route(req, res);
        if (path == "/api/agents" || path == "/api/agents/detail") return agents_route(req, res, path);
        if (path == "/api/routes") return routes_route(req, res);
        if (path == "/v1/models" || path == "/models") return models(res, {});
        if (path.starts_with("/v1/models/")) return models(res, path.substr(11));
        for (std::string_view p : kPostRoutes) {
            if (path == p) {
                res.header("Allow", "POST");
                return send_error(res, 405, "invalid_request_error",
                                  std::string(path) + " answers a POST, not a GET");
            }
        }
        if (const std::string_view f = unsupported_family(path); !f.empty())
            return send_json(res, 501, error_body("unsupported",
                                                  std::string(f) + " is not implemented: " + std::string(kServed),
                                                  "unsupported_endpoint", {}, true));
        return send_json(res, 404, R"({"error": {"message": "not found"}})");
    }

    if (!origin_allowed(req, res, path)) return;
    if (path == "/v1/chat/completions") return generate(req, res, Api::chat);
    if (path == "/v1/completions") return generate(req, res, Api::completions);
    if (path == "/v1/messages") return generate(req, res, Api::messages);
    if (path == "/v1/messages/count_tokens") return count_tokens(req, res);
    if (path == "/v1/responses") return generate(req, res, Api::responses);
    if (path == "/apply-template") return apply_template(req, res);
    if (path == "/tokenize") return tokenize(req, res);
    if (path == "/detokenize") return detokenize(req, res);
    if (path == "/api/monitor/clear") {
        std::string body;
        JsonOut(body).obj().kv_int("remaining", static_cast<int64_t>(monitor.clear())).end_obj();
        return send_json(res, 200, body);
    }
    if (const std::string_view f = unsupported_family(path); !f.empty())
        return send_json(res, 501, error_body("unsupported", std::string(f) + " is not implemented: " + std::string(kServed),
                                              "unsupported_endpoint", {}, true));
    if (path.starts_with("/v1/"))
        return send_json(res, 404, error_body("invalid_request_error", "Invalid URL (POST " + std::string(path) + ")",
                                              "unknown_url", {}, true));
    send_json(res, 404, R"({"error": {"message": "not found"}})");
}

void ApiServer::Impl::health(net::Response& res) {
    std::string s;
    JsonOut j(s);
    j.obj().kv("status", "ok").kv_int("max_context", n_ctx).kv("model", cfg.model_id).kv_bool("images", vision.images());
    j.kv_bool("image_fetch", vision.image_fetch());
    j.kv_bool("api_key", !cfg.api_key.empty()).kv_bool("loaded", true).kv_bool("loading", false).kv("service", "nibbler");
    j.kv_null("percent").kv_null("swap");
    if (cfg.held_memory) {
        const gpu::Held m = cfg.held_memory();
        j.key("memory").obj().kv_int("device", static_cast<int64_t>(m.device));
        j.kv_int("pinned", static_cast<int64_t>(m.pinned)).end_obj();
    }
    j.end_obj();
    send_json(res, 200, s);
}

void ApiServer::Impl::props(net::Response& res) {
    const StatusSnapshot st = engine.status();
    std::string s;
    JsonOut j(s);
    j.obj().key("default_generation_settings").obj().kv_int("n_ctx", n_ctx).key("params").obj();
    j.kv_num("temperature", round_to(default_sampling().temperature, 6)).kv_num("top_p", round_to(default_sampling().top_p, 6));
    j.kv_num("min_p", round_to(default_sampling().min_p, 6)).kv_int("top_k", default_sampling().top_k).kv_int("n_predict", -1);
    j.end_obj().end_obj();
    j.kv_int("total_slots", st.total_slots).kv("model_alias", cfg.model_id);
    j.kv("chat_template", "mistral tekken v15 encoder (src/chat)");
    j.key("modalities").obj().kv_bool("vision", vision.images()).kv_bool("video", false).end_obj();
    j.kv_bool("models_autoload", false).kv_bool("is_sleeping", false);
    j.key("chat_template_caps").obj().kv_bool("supports_tool_calls", true).kv_bool("supports_parallel_tool_calls", true);
    j.kv_bool("supports_reasoning_effort", true).kv_bool("supports_system_role", true);
    j.kv_bool("supports_preserve_reasoning", true).end_obj();
    j.kv("model_path", cfg.model_path).kv("build_info", cfg.build_info);
    j.key("nibbler").obj().kv("version", kVersion).key("capabilities").arr().str("logprobs");
    if (vision.images()) j.str("vision");
    j.end_arr().end_obj();
    j.end_obj();
    send_json(res, 200, s);
}

void ApiServer::Impl::slots(net::Response& res) {
    const StatusSnapshot st = engine.status();
    std::string s;
    s.reserve(512 * static_cast<size_t>(st.total_slots));
    JsonOut j(s);
    j.arr();
    std::lock_guard lock(active_mu);
    for (int32_t r = 0; r < st.total_slots && r < kMaxSlots; ++r) {
        const SlotStatus& row = st.slots[static_cast<size_t>(r)];
        const bool busy = row.request != 0;
        const auto it = busy ? active.find(row.request) : active.end();
        const ActiveRequest* a = it != active.end() ? &it->second : nullptr;
        j.obj().kv_int("id", r).kv_int("n_ctx", n_ctx).kv_bool("is_processing", busy).kv("state", slot_state(row.state));
        if (a) j.kv("api", a->api).kv("model", a->model);
        else j.kv_null("api").kv_null("model");
        j.kv_num("tok_s", busy ? round_to(row.tok_s, 1) : 0.0).kv_int("generated", busy ? row.generated : 0);
        if (busy) j.kv_int("max_tokens", row.max_tokens);
        else j.kv_null("max_tokens");
        j.kv_int("prompt_tokens", busy ? row.prompt_tokens : 0).kv_int("prefill_done", busy ? row.prefill_done : 0);
        if (busy) j.kv_int("reused", row.reused);
        else j.kv_null("reused");
        if (busy && row.ttft_s >= 0) j.kv_num("ttft_s", round_to(row.ttft_s, 3));
        else j.kv_null("ttft_s");
        if (busy && row.draft_len > 0) j.kv_num("draft_len", round_to(row.draft_len, 2));
        else j.kv_null("draft_len");
        j.kv_int("ctx_used", busy ? row.ctx_used : 0);
        if (busy) j.kv_int("drafts_offered", row.drafts_offered).kv_int("drafts_accepted", row.drafts_accepted);
        else j.kv_null("drafts_offered").kv_null("drafts_accepted");
        if (a) j.kv_num("started", a->started).kv("path", a->path);
        else j.kv_null("started").kv_null("path");
        if (busy && row.prompt_ms >= 0) j.kv_num("prompt_ms", round_to(row.prompt_ms, 1));
        else j.kv_null("prompt_ms");
        // Reading time paired with prefill_done (both move when a step of the read ends): a reading speed from two
        // polls is d(prefill_done - reused) / d(read_ms), not over the time between the polls, which a whole chunk of
        // 8,192 tokens (about 1.4 s) would make 0 or 8,192 tokens a second.
        if (busy) j.kv_num("read_ms", round_to(row.read_ms, 1));
        else j.kv_null("read_ms");
        j.kv_null("accept_pos").kv_null("accept_hist").kv_null("hit").end_obj();
    }
    j.end_arr();
    send_json(res, 200, s);
}

void ApiServer::Impl::models(net::Response& res, std::string_view id) {
    std::string row;
    JsonOut r(row);
    r.obj().kv("id", cfg.model_id).kv("object", "model").kv_int("created", static_cast<int64_t>(since)).kv("owned_by", "nibbler");
    r.key("status").obj().kv("value", "loaded").end_obj().kv_bool("asleep", false);
    r.key("meta").obj().kv_int("n_ctx", n_ctx).end_obj();
    r.key("architecture").obj().key("input_modalities").arr().str("text");
    if (vision.images()) r.str("image");
    r.end_arr();
    r.key("output_modalities").arr().str("text").end_arr().end_obj().end_obj();
    if (!id.empty()) {
        if (id != cfg.model_id)
            return send_json(res, 404, error_body("invalid_request_error", "model '" + std::string(id) + "' is not served",
                                                  "model_not_found", "model", true));
        return send_json(res, 200, row);
    }
    std::string s;
    JsonOut j(s);
    j.obj().kv("object", "list").key("data").arr().raw(row).end_arr().key("models").arr().raw(row).end_arr().end_obj();
    send_json(res, 200, s);
}

// GET /v1/status: the part of Basalt's object that tools read to wait until the server is idle or to see whether
// others used it meanwhile. concurrency: running (requests in a slot), queued (every other request being handled: still
// being prepared before the engine, in the engine's queue, not yet picked up, between two passes, or finished by the
// engine with its end not yet processed by the connection thread), serving (the slots). activity: requests (every
// request the engine took, so it only grows; equal to /metrics totals.requests once those have ended) and in_flight
// (running + queued, as Basalt's). The counts are the server's own (Impl::preparing, taken, ended), which a client's
// answer cannot outrun; the engine's snapshot only splits them into running and queued. A request refused before the
// engine is in queued while it is checked, never in requests. checkpoint: the checkpoint folder's name beside model,
// the alias (--alias), so a client can tell which weights answer; the name only, never the path.
void ApiServer::Impl::status_route(net::Response& res) {
    // In this order: a request moves from preparing to taken to ended, so it is never missed, at worst counted twice
    // for a moment.
    const int64_t preparing_n = preparing.load();
    const int64_t ended_n = ended.load();
    const int64_t taken_n = taken.load();
    const int64_t in_engine = taken_n - ended_n;
    const StatusSnapshot st = engine.status();
    int64_t busy = 0;
    for (int32_t r = 0; r < st.total_slots && r < kMaxSlots; ++r) busy += st.slots[static_cast<size_t>(r)].request != 0;
    const int64_t running = std::min(busy, in_engine);   // a slot the snapshot still shows after the answer went out
    const int64_t queued = in_engine - running + preparing_n;
    std::string s;
    JsonOut j(s);
    j.obj().kv("engine", std::string("nibbler ") + kVersion).kv("model", cfg.model_id);
    if (cfg.checkpoint.empty()) j.kv_null("checkpoint");
    else j.kv("checkpoint", cfg.checkpoint);
    j.key("concurrency").obj().kv_int("running", running).kv_int("queued", queued).kv_int("serving", st.total_slots);
    j.end_obj().key("activity").obj().kv_int("requests", taken_n).kv_int("in_flight", running + queued).end_obj();
    j.key("context").obj().kv_int("native", n_ctx).kv_int("max_positions", n_ctx).end_obj();
    j.key("dialects").arr().str("/v1/chat/completions").str("/v1/messages").str("/v1/responses").end_arr();
    j.end_obj();
    send_json(res, 200, s);
}

void ApiServer::Impl::metrics_route(net::Response& res) {
    const StatusSnapshot st = engine.status();
    std::string engine_json;
    JsonOut j(engine_json);
    j.obj().key("eos_ids").arr().integer(text::tekken::kEos).end_arr().kv_int("slots", st.total_slots);
    j.kv_int("queued", st.queued).kv_int("rounds", static_cast<int64_t>(st.round)).kv_int("text_prompt", 0);
    // the conversation cache (engine_api.h CacheStatus): hit rate, tokens not read again, evictions, snapshot pool
    const CacheStatus& c = st.cache;
    j.key("cache").obj().kv_int("conversations", c.conversations).kv_int("idle", c.idle);
    j.kv_int("lookups", c.lookups).kv_int("hits", c.hits).kv_int("tokens_reused", c.tokens_reused);
    j.kv_int("evictions", c.evictions).kv_int("snapshots_used", c.snapshots_used).kv_int("snapshots", c.snapshots);
    j.kv_int("snapshots_taken", c.snapshots_taken).kv_int("host_conversations", c.host_conversations);
    j.kv_int("host_saves", c.host_saves).kv_int("host_restores", c.host_restores);
    j.kv_int("takeovers", c.takeovers).kv_int("forks", c.forks).kv_int("evictions_snapshots", c.evictions_snapshots);
    j.kv_int("evictions_pages", c.evictions_pages).kv_int("evictions_branched", c.evictions_branched);
    j.kv_int("snapshots_thinned", c.snapshots_thinned).kv_int("snapshots_dropped", c.snapshots_dropped);
    j.kv_int("divergences", c.divergences).kv_int("divergence_tokens_lost", c.divergence_tokens_lost);
    j.kv_int("divergence_last_at", c.divergence_last_at).kv_int("divergence_last_ideal", c.divergence_last_ideal);
    j.kv_int("ahead_reads", c.ahead_reads).kv_int("ahead_tokens", c.ahead_tokens).kv_int("ahead_hits", c.ahead_hits);
    j.kv_int("ahead_used", c.ahead_used).kv_int("ahead_cancelled", c.ahead_cancelled);
    j.kv_int("ahead_dropped", c.ahead_dropped).kv_num("ahead_ms", c.ahead_ms);
    j.kv_num("ahead_part_max_ms", c.ahead_part_max_ms).end_obj();
    j.key("vision").raw(vision.stats_json()).end_obj();
    send_json(res, 200, metrics.json(engine_json));
}

void ApiServer::Impl::monitor_route(net::Request& req, net::Response& res) {
    const std::string_view id = req.query_value("id");
    if (id.data()) {
        std::string out;
        if (!monitor.detail_json(id, out)) return send_json(res, 404, R"({"error": {"message": "request not found"}})");
        return send_json(res, 200, out);
    }
    send_json(res, 200, monitor.list_json());
}

// GET /api/routes?since=N: the model view (README "Model view"), the routed experts of the tokens the engine ran
// since record N. Polled 15-30 times a second while the app shows it: buffers per thread, kept between calls.
void ApiServer::Impl::routes_route(net::Request& req, net::Response& res) {
    constexpr size_t kMaxAnswer = 512;
    uint64_t from = 0;
    if (const std::string_view v = req.query_value("since"); v.data() && !v.empty()) {
        for (char c : v) {
            if (c < '0' || c > '9' || from > (UINT64_MAX - 9) / 10)
                return send_error(res, 400, "invalid_request_error", "since: send the next value of the last answer");
            from = from * 10 + static_cast<uint64_t>(c - '0');
        }
    }
    thread_local std::vector<RouteRecord> recs(kMaxAnswer);
    thread_local std::string body, bytes, text;
    RouteRead rd;
    const size_t n = engine.routes(from, std::span<RouteRecord>(recs.data(), kMaxAnswer), &rd);
    body.clear();
    body.reserve(256 + n * (200 + 5 * kRouteLayers * kRouteTopK));
    JsonOut j(body);
    j.obj().kv_int("layers", kRouteLayers).kv_int("experts", kRouteExperts);
    j.kv_int("next", static_cast<int64_t>(rd.next)).kv_bool("dropped", rd.dropped).key("tokens").arr();
    for (size_t i = 0; i < n; ++i) {
        const RouteRecord& r = recs[i];
        bytes.assign(tok.token_bytes(r.token));
        text.clear();
        text::utf8_sanitize(bytes, text);   // a token may hold part of a character: U+FFFD then
        j.obj().kv_int("seq", static_cast<int64_t>(r.seq)).kv_int("request", static_cast<int64_t>(r.request));
        j.kv_int("slot", r.slot).kv_int("id", r.token).kv("text", text).key("experts").arr();
        for (int l = 0; l < kRouteLayers; ++l)
            for (int k = 0; k < kRouteTopK; ++k) j.integer(r.experts[l][k]);
        j.end_arr().end_obj();
    }
    j.end_arr().end_obj();
    send_json(res, 200, body);
}

// GET /api/agents?window=S (default 3 hours) and /api/agents/detail?key=K: the monitor's requests as agents
// (agents.h), for the dashboard page. The details are not wrapped: the page wraps them.
void ApiServer::Impl::agents_route(net::Request& req, net::Response& res, std::string_view path) {
    std::string s;
    JsonOut j(s);
    if (path == "/api/agents/detail") {
        const std::string_view key = req.query_value("key");
        if (!key.data() || key.empty()) return send_json(res, 400, R"({"error": {"message": "key is missing"}})");
        const std::vector<DetailLine> lines = agent_details(monitor, key, 0);
        if (lines.empty()) return send_json(res, 404, R"({"error": {"message": "agent not found"}})");
        static constexpr std::string_view kinds[] = {"text", "thinking", "answer", "call", "info"};
        j.obj().kv("key", key).key("lines").arr();
        for (const DetailLine& l : lines) j.obj().kv("kind", kinds[l.kind]).kv("s", l.s).end_obj();
        j.end_arr().end_obj();
        return send_json(res, 200, s);
    }
    double window = 3 * 3600;
    if (const std::string_view w = req.query_value("window"); w.data()) {
        const std::string text(w);
        char* end = nullptr;
        window = std::strtod(text.c_str(), &end);
        if (text.empty() || end != text.c_str() + text.size() || !(window >= 0) || window > 1e9)
            return send_json(res, 400, R"({"error": {"message": "window: seconds, a number from 0 on"}})");
    }
    const double now = unix_now();
    j.obj().kv_num("now", round_to(now, 3)).key("agents").arr();
    for (const AgentRow& a : list_agents(monitor, now, window, 1000)) {
        j.obj().kv("key", a.key).kv("title", a.title).kv("state", a.state).kv("kind", a.kind);
        j.kv_int("requests", a.requests).kv_int("tools", a.tools).kv_int("ctx_tokens", a.ctx_tokens);
        if (a.slot >= 0)
            j.kv_int("slot", a.slot);
        else
            j.kv_null("slot");
        j.kv_num("started_at", round_to(a.started_at, 3)).kv_num("last_at", round_to(a.last_at, 3));
        j.kv_bool("active", a.active).end_obj();
    }
    j.end_arr().end_obj();
    send_json(res, 200, s);
}

namespace {

// The body of a helper route as a JSON object ({} when empty). False after answering 400.
bool parse_body(net::Request& req, net::Response& res, json::Document& doc, const json::Value*& root) {
    static const json::Value kEmpty = json::Value::object({});
    const std::string_view body(req.body.data(), req.body.size());
    if (body.find_first_not_of(" \t\r\n") == std::string_view::npos) {
        root = &kEmpty;
        return true;
    }
    if (!doc.parse(body)) {
        send_error(res, 400, "invalid_request_error", json::message(doc.error().code));
        return false;
    }
    if (!doc.root().is_object()) {
        send_error(res, 400, "invalid_request_error", "send a JSON object");
        return false;
    }
    root = &doc.root();
    return true;
}

}  // namespace

void ApiServer::Impl::apply_template(net::Request& req, net::Response& res) {
    json::Document doc;
    const json::Value* root = nullptr;
    if (!parse_body(req, res, doc, root)) return;
    chat::Prompt prompt;
    std::string err;
    std::vector<json::Member> members;
    std::vector<json::Value> items;
    JsonStore pictures;
    // the order of the tools and the tool results' pictures as the generating routes render them
    const json::Value arranged = vision.attach_tool_images(arrange_tools(*root, members, items), pictures);
    if (!encoder.encode(arranged, prompt, &err, {.want_text = true})) return send_error(res, 400, "invalid_request_error", err);
    std::string s;
    JsonOut(s).obj().kv("prompt", prompt.text).kv_int("token_count", static_cast<int64_t>(prompt.ids.size())).end_obj();
    send_json(res, 200, s);
}

void ApiServer::Impl::tokenize(net::Request& req, net::Response& res) {
    json::Document doc;
    const json::Value* root = nullptr;
    if (!parse_body(req, res, doc, root)) return;
    const json::Value& content = (*root)["content"];
    if (!content.is_string()) return send_error(res, 400, "invalid_request_error", "content: send a string");
    const json::Value& ps = (*root)["parse_special"];
    std::vector<int32_t> ids;
    if (ps.is_null() || ps.as_bool())
        tok.encode_with_special(content.as_string(), ids);
    else
        tok.encode(content.as_string(), ids);
    std::string s;
    JsonOut j(s);
    j.obj().key("tokens").arr();
    for (int32_t id : ids) j.integer(id);
    j.end_arr().end_obj();
    send_json(res, 200, s);
}

void ApiServer::Impl::detokenize(net::Request& req, net::Response& res) {
    json::Document doc;
    const json::Value* root = nullptr;
    if (!parse_body(req, res, doc, root)) return;
    std::vector<int32_t> ids;
    for (const json::Value& v : (*root)["tokens"].items()) {
        if (!v.is_int64() || v.as_int64() < 0 || v.as_int64() >= tok.vocab_size())
            return send_error(res, 400, "invalid_request_error", "tokens: send a list of token ids");
        ids.push_back(static_cast<int32_t>(v.as_int64()));
    }
    std::string bytes, text;
    tok.decode(ids, bytes);
    text::utf8_sanitize(bytes, text);
    std::string s;
    JsonOut(s).obj().kv("content", text).end_obj();
    send_json(res, 200, s);
}

ApiServer::ApiServer(const ServerConfig& config, Engine& engine, const text::Tokenizer& tok, TowerBackend* tower)
    : impl_(std::make_unique<Impl>(config, engine, tok, tower)) {}

ApiServer::~ApiServer() { stop(0); }

bool ApiServer::start() { return impl_->http.start(); }
const char* ApiServer::error() const { return impl_->http.error(); }
uint16_t ApiServer::port() const { return impl_->http.port(); }
void ApiServer::stop(uint32_t grace_ms) { impl_->http.stop(grace_ms); }

}  // namespace fp4::server
