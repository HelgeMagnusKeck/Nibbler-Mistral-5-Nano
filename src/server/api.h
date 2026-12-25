// api.h - the inside of ApiServer, shared by server.cpp (routing, status and helper routes) and generate.cpp (the
// generating routes of the four families). Not part of the component's interface.
#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "src/chat/chat.h"
#include "src/net/http.h"
#include "src/server/dialects.h"
#include "src/server/engine_api.h"
#include "src/server/monitor.h"
#include "src/server/server.h"
#include "src/server/tool_order.h"
#include "src/server/vision.h"
#include "src/text/tokenizer.h"

namespace fp4::server {

// Mistral's recommended sampling for Mistral 5 Nano: what a request gets for every field it does not set, and what
// /props shows. top_k 0 is off (every token).
inline constexpr Sampling kDefaultSampling{.temperature = 1.0f, .top_p = 1.0f, .min_p = 0.005f, .top_k = 0};
// The defaults in effect: the ones above unless the start's --temp / --min-p changed them (main.cpp, before the server).
inline Sampling& default_sampling() {
    static Sampling s = kDefaultSampling;
    return s;
}

// What the server knows of a running request beyond the engine's snapshot, for its /slots row.
struct ActiveRequest {
    double started = 0;       // when the server began to work on it (after its checks), seconds since 1970
    std::string path, model;
    int32_t max_tokens = 0;
    std::string_view api = "openai";
};

struct ApiServer::Impl {
    Impl(const ServerConfig& c, Engine& e, const text::Tokenizer& t, TowerBackend* tower);

    ServerConfig cfg;
    Engine& engine;
    const text::Tokenizer& tok;
    chat::Encoder encoder;
    Monitor monitor;
    Metrics metrics;
    Vision vision;                                   // images; vision.images() false when off
    ToolOrder tool_order;
    double since;
    int32_t n_ctx = 0;
    std::set<std::string, std::less<>> host_names;   // names this server answers to without a key (Host check)
    net::Server http;

    std::mutex active_mu;
    std::unordered_map<SlotId, ActiveRequest> active;

    // /v1/status's counts, kept by the connection threads on the server's side of the answer. preparing: requests
    // checked, encoded, fetched or run through the image encoder before the engine has them (generate.cpp
    // PrepareCount). taken: requests the engine took (Generation::count_taken, once the first pass is submitted);
    // ended: those that ended (Generation::finish, before the answer's end goes out, or the destructor after an
    // exception). The engine's snapshot is published after a round, so it can still show a request whose answer a
    // client already has, or not show one just taken; these cannot. taken and ended only grow, ended <= taken; a
    // request moves from preparing to taken before it leaves preparing.
    std::atomic<int64_t> preparing{0}, taken{0}, ended{0};

    void routes();
    void dispatch(net::Request& req, net::Response& res);
    bool authorized(const net::Request& req) const;
    // Without a key: the DNS-rebinding check of Host, and the web-page check of Origin (S14 2.2). False after the
    // refusal was sent.
    bool host_allowed(const net::Request& req, net::Response& res) const;
    bool origin_allowed(const net::Request& req, net::Response& res, std::string_view path) const;

    // generate.cpp
    void generate(net::Request& req, net::Response& res, Api api);
    void count_tokens(net::Request& req, net::Response& res);
    // The request's tools in Basalt's stable order: `root` itself, or a copy whose "tools" is reordered (its members
    // and items live in the two vectors).
    json::Value arrange_tools(const json::Value& root, std::vector<json::Member>& members, std::vector<json::Value>& items);

    // status and helper routes (server.cpp)
    void health(net::Response& res);
    void props(net::Response& res);
    void slots(net::Response& res);
    void models(net::Response& res, std::string_view id);
    void metrics_route(net::Response& res);
    void status_route(net::Response& res);
    void monitor_route(net::Request& req, net::Response& res);
    void agents_route(net::Request& req, net::Response& res, std::string_view path);
    void routes_route(net::Request& req, net::Response& res);
    void apply_template(net::Request& req, net::Response& res);
    void tokenize(net::Request& req, net::Response& res);
    void detokenize(net::Request& req, net::Response& res);
};

// A JSON answer with Content-Length (and X-Request-Id when given).
void send_json(net::Response& res, int status, std::string_view body, std::string_view request_id = {});
void send_error(net::Response& res, int status, std::string_view type, std::string_view message,
                std::string_view code = {});

}  // namespace fp4::server
