// check.h - shared helpers of the server tests: failure counting, files, JSON texts kept with their trees, a server
// with a FakeEngine on a free port, and the sections.
#pragma once

#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "src/json/json.h"
#include "src/server/fake_engine.h"
#include "src/server/server.h"
#include "src/text/tokenizer.h"
#include "tests/server/client.h"

namespace fp4::server::test {

struct Tally {
    long long checks = 0, fails = 0;
};
inline Tally g_tally;

inline bool expect(bool ok, const char* fmt, ...) {
    ++g_tally.checks;
    if (ok) return true;
    if (++g_tally.fails <= 40) {
        std::va_list ap;
        va_start(ap, fmt);
        std::printf("  FAIL ");
        std::vprintf(fmt, ap);
        std::printf("\n");
        va_end(ap);
        std::fflush(stdout);
    }
    return false;
}

inline double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline bool read_file(const std::string& path, std::string& out) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    out.clear();
    char buf[1 << 16];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) out.append(buf, n);
    std::fclose(f);
    return true;
}

// A JSON text and its tree, which keeps views into the text.
struct J {
    std::string text;
    json::Document doc;
    bool ok = false;
    J() = default;
    explicit J(std::string_view t) { parse(t); }
    bool parse(std::string_view t) {
        text.assign(t);
        json::ParseOptions o;
        o.max_nodes = 1u << 26;
        ok = doc.parse(text, o);
        return ok;
    }
    bool load(const std::string& path) {
        std::string t;
        if (!read_file(path, t)) return ok = false;
        return parse(t);
    }
    const json::Value& operator[](std::string_view k) const { return doc.root()[k]; }
    const json::Value& root() const { return doc.root(); }
};

inline std::string dump(const json::Value& v) {
    std::string s;
    json::dump(v, s, {.ensure_ascii = false});
    return s;
}

inline std::vector<std::string> keys(const json::Value& v) {
    std::vector<std::string> k;
    for (const json::Member& m : v.members()) k.emplace_back(m.key);
    return k;
}

inline std::string join(const std::vector<std::string>& v) {
    std::string s;
    for (const auto& x : v) s += (s.empty() ? "" : ",") + x;
    return s;
}

inline bool is_hex_id(std::string_view s, std::string_view prefix, size_t digits) {
    if (!s.starts_with(prefix) || s.size() != prefix.size() + digits) return false;
    for (char c : s.substr(prefix.size()))
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    return true;
}

// A tool call id as Mistral clients check it: 9 characters of [a-zA-Z0-9].
inline bool is_call_id(std::string_view s) {
    if (s.size() != 9) return false;
    for (char c : s)
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'))) return false;
    return true;
}

// JSON text in the compact form (no spaces), to compare call arguments however they are spaced; "<not JSON> text"
// for a text that does not parse.
inline std::string compact_json(std::string_view text) {
    json::Document d;
    if (!d.parse(text)) return "<not JSON> " + std::string(text);
    std::string s;
    json::dump(d.root(), s, {.ensure_ascii = false, .item_separator = ",", .key_separator = ":"});
    return s;
}

// A FakeEngine and an ApiServer on a free loopback port.
struct Rig {
    std::unique_ptr<FakeEngine> engine;
    std::unique_ptr<TowerBackend> tower;   // vision: the CPU fake encoder
    std::unique_ptr<ApiServer> server;
    uint16_t port = 0;
    Rig(const text::Tokenizer& tok, const FakeOptions& fo, ServerConfig cfg = {}, bool vision = false) {
        cfg.port = 0;
        engine = std::make_unique<FakeEngine>(tok, fo);
        if (vision) tower = make_fake_tower(4096, 12100);
        server = std::make_unique<ApiServer>(cfg, *engine, tok, tower.get());
        if (!server->start()) std::printf("  cannot start the server: %s\n", server->error());
        port = server->port();
    }
    ~Rig() {
        server->stop(1000);
        server.reset();
        engine.reset();
    }
    HttpResult get(std::string_view path) { return request(port, "GET", path); }
    HttpResult post(std::string_view path, std::string_view body, std::string_view extra = {}) {
        return request(port, "POST", path, body, extra, 30'000);
    }
};

// What a chat stream came to, put together as a client does.
struct StreamReply {
    bool parsed = true, done = false, well_formed = true;
    int comments = 0;
    std::string id, object, model;
    int64_t created = 0;
    bool same_head = true;       // id, object, created and model alike in every chunk
    bool role_first = false;
    std::string reasoning, content, finish;
    struct Call {
        std::string id, name, args;
    };
    std::vector<Call> calls;
    std::vector<std::string> kinds;   // per chunk: role, progress, reasoning, content, call_start, call_args, finish, usage, error
    std::string usage, timings, error;   // JSON text
    bool finish_usage_null = false;
    std::vector<std::string> chunks;     // the data payloads
    // logprob entries per category, in order, as JSON texts of {"token", "logprob", ...}
    std::vector<std::string> lp_content, lp_reasoning, lp_calls;
};
StreamReply read_chat_stream(std::string_view body);

// A captured Basalt request (tests/golden/basalt/agent and chat, golden.cpp) in Mistral 5 Nano's tokens: the prompt
// our encoder makes of its body, and Basalt's answer as Mistral writes it ([THINK] reasoning [/THINK], the content,
// each call as [TOOL_CALLS]name[ARGS]arguments with json.dumps' spacing, </s> unless Basalt's answer was cut by the
// cap), cut at the request's max_tokens. Scripted into the FakeEngine with made-up log-probabilities.
struct Golden {
    std::string name;                     // "agent/01_off_call"
    std::unique_ptr<J> file;              // the capture
    std::vector<int32_t> prompt;
    std::vector<int32_t> reply;           // at most max_tokens ids
    std::vector<TokenInfo> info;          // one per reply id
    bool cut = false;                     // the Mistral reply was longer than max_tokens
    // What the client must get: Basalt's answer, or for a cut reply what the parser reads in the cut reply.
    std::string content, reasoning, finish;
    struct Call {
        std::string name, args;           // args: compact JSON
    };
    std::vector<Call> calls;
};
// The 27 captures in name order; false (with a failed check) if one cannot be read or encoded.
bool load_goldens(const text::Tokenizer& tok, const std::string& repo, std::vector<Golden>& out);
// The made-up log-probability of reply position k with id `id` (TokenInfo of the scripts: 20 alternatives).
TokenInfo golden_info(int32_t id, size_t k);

// The sections.
void test_golden(const text::Tokenizer& tok, const std::string& repo);
void test_routes(const text::Tokenizer& tok, const std::string& repo);
void test_errors(const text::Tokenizer& tok);
void test_stream(const text::Tokenizer& tok, const std::string& repo);
void test_cancel(const text::Tokenizer& tok);
void test_parallel(const text::Tokenizer& tok);
void test_curl(const text::Tokenizer& tok);
void test_dialects(const text::Tokenizer& tok, const std::string& repo);
void test_dialect_details(const text::Tokenizer& tok);
void test_tool_order(const text::Tokenizer& tok);
void test_think(const text::Tokenizer& tok);
void test_security(const text::Tokenizer& tok);
void test_dialect_curl(const text::Tokenizer& tok);
void test_agents(const text::Tokenizer& tok);
void test_dashboard(const text::Tokenizer& tok);
void test_vision(const text::Tokenizer& tok, const std::string& repo);
void test_model_view(const text::Tokenizer& tok);
void test_cache_salt(const text::Tokenizer& tok);
void test_cache_prompt(const text::Tokenizer& tok);
void test_cache_divergence(const text::Tokenizer& tok);
void test_prediction(const text::Tokenizer& tok);
void test_tool_rules(const text::Tokenizer& tok);
void test_fetch_guard();

}  // namespace fp4::server::test
