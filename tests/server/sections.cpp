// sections.cpp - the server tests beyond the goldens: the status and helper routes, refusals before the engine,
// stream details (progress, keep-alive, stop strings, caps, forced calls, errors mid-stream, raw completions),
// cancellation, parallel requests with status polling, and curl.exe (Linux: curl) as an independent client.
#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>

#include "src/sys/linux.h"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <thread>

#include "src/chat/chat.h"
#include "tests/server/check.h"

namespace fp4::server::test {

namespace {

std::string chat_body(std::string_view user, std::string_view extra = {}) {
    std::string b = "{\"messages\": [{\"role\": \"user\", \"content\": ";
    std::string q;
    json::dump(json::Value::string(user), q);
    b += q + "}]";
    if (!extra.empty()) b += std::string(", ") + std::string(extra);
    return b + "}";
}

double median(std::vector<double> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// /metrics once it has recorded n requests: a request is recorded just after its answer goes out, and a test's next
// request comes on a new connection, which can overtake that (waits up to 2 s).
std::string metrics_with(Rig& rig, int64_t n) {
    std::string body;
    for (const double t0 = now_ms(); now_ms() - t0 < 2000;) {
        body = rig.get("/metrics").body;
        if (J(body)["totals"]["requests"].as_int64() >= n) break;
    }
    return body;
}

// The counts of GET /v1/status (-1: not read).
struct StatusCounts {
    int64_t running = -1, queued = -1, requests = -1, in_flight = -1;
};

StatusCounts status_counts(Rig& rig) {
    J st(rig.get("/v1/status").body);
    return {st["concurrency"]["running"].as_int64(), st["concurrency"]["queued"].as_int64(),
            st["activity"]["requests"].as_int64(), st["activity"]["in_flight"].as_int64()};
}

struct SectionClock {
    const char* name;
    double t0 = now_ms();
    long long f0 = g_tally.fails, c0 = g_tally.checks;
    explicit SectionClock(const char* n) : name(n) {}
    void report(const std::string& what) const {
        std::printf("%s: %s: %lld checks, %lld failed (%.1f s)\n", name, what.c_str(), g_tally.checks - c0,
                    g_tally.fails - f0, (now_ms() - t0) / 1000);
        std::fflush(stdout);
    }
};

}  // namespace

void test_routes(const text::Tokenizer& tok, const std::string& repo) {
    SectionClock clock("routes");
    FakeOptions fo;
    fo.slots = 8;
    fo.decode_tok_s = 50000;
    ServerConfig cfg;
    cfg.model_path = "C:/models/x";
    cfg.checkpoint = "x";
    Rig rig(tok, fo, cfg);

    HttpResult r = rig.get("/health");
    J h(r.body);
    expect(r.status == 200 && h["status"].as_string() == "ok" && h["max_context"].as_int64() == 524288 &&
               h["model"].as_string() == cfg.model_id && !h["api_key"].as_bool(),
           "health: %d %s", r.status, r.body.c_str());
    expect(rig.get("/api/health").status == 200, "/api/health");
    expect(!h.root().find("memory") && !gpu::held_from_health(r.body), "health: no memory count without held_memory");
    {
        // A nibbler with the engine reports what it holds (gpu::held); --plan beside it on Linux reads it back
        // (gpu::held_from_health in server_on_port) and counts it as free.
        ServerConfig mc = cfg;
        mc.held_memory = [] { return gpu::Held{45'000'000'000ull, 25'100'000'123ull}; };
        Rig held(tok, fo, mc);
        const HttpResult hr = held.get("/health");
        const auto m = gpu::held_from_health(hr.body);
        expect(hr.status == 200 && m && m->device == 45'000'000'000ull && m->pinned == 25'100'000'123ull,
               "health: memory {device, pinned} as held_memory says, read back by held_from_health: %s", hr.body.c_str());
        const auto spaced = gpu::held_from_health("{\"memory\" : { \"pinned\" :\t7, \"device\": 9 }}");
        expect(spaced && spaced->device == 9 && spaced->pinned == 7, "held_from_health: spaces, keys in any order");
        expect(!gpu::held_from_health("{\"memory\": {\"device\": 9}}") && !gpu::held_from_health(""),
               "held_from_health: a field missing, or no answer: nothing");
    }

    r = rig.get("/props");
    J p(r.body);
    const json::Value& dp = p["default_generation_settings"]["params"];
    expect(r.status == 200 && p["build_info"].as_string().starts_with("basalt") && p["total_slots"].as_int64() == 8 &&
               p["model_alias"].as_string() == cfg.model_id && !p.root().find("role") &&
               p["default_generation_settings"]["n_ctx"].as_int64() == 524288,
           "props: %s", r.body.substr(0, 300).c_str());
    // Mistral's recommended sampling, in /props and for every field a request leaves out
    expect(dp["temperature"].as_double() == 1.0 && dp["top_p"].as_double() == 1.0 && dp["min_p"].as_double() == 0.005 &&
               dp["top_k"].as_int64() == 0,
           "props sampling defaults: %s", dump(dp).c_str());
    r = rig.post("/v1/chat/completions", chat_body("hi fake:tokens=2", "\"reasoning_effort\": \"off\""));
    Sampling got = rig.engine->seen().empty() ? Sampling{} : rig.engine->seen().back().sampling;
    expect(r.status == 200 && got.temperature == 1.0f && got.top_p == 1.0f && got.min_p == 0.005f && got.top_k == 0,
           "sampling defaults reach the engine: T %g top_p %g min_p %g top_k %d", got.temperature, got.top_p, got.min_p, got.top_k);
    r = rig.post("/v1/chat/completions", chat_body("hi fake:tokens=2", "\"reasoning_effort\": \"off\", \"temperature\": 0.3, \"top_k\": 40"));
    got = rig.engine->seen().empty() ? Sampling{} : rig.engine->seen().back().sampling;
    expect(r.status == 200 && got.temperature == 0.3f && got.top_p == 1.0f && got.min_p == 0.005f && got.top_k == 40,
           "sampling: the request's own fields, the rest default: T %g top_p %g min_p %g top_k %d", got.temperature, got.top_p,
           got.min_p, got.top_k);

    r = rig.get("/slots");
    J s(r.body);
    bool rows_ok = r.status == 200 && s.root().size() == 8;
    for (size_t i = 0; rows_ok && i < s.root().size(); ++i) {
        const json::Value& row = s.root()[i];
        rows_ok = row["id"].as_int64() == static_cast<int64_t>(i) && row["is_processing"].is_bool() &&
                  row["n_ctx"].as_int64() == 524288 && row["generated"].is_integer() && row.find("reused") &&
                  row.find("prompt_tokens") && row.find("prefill_done") && row.find("started") && row.find("tok_s") &&
                  row.find("read_ms");
    }
    expect(rows_ok, "slots: %d %s", r.status, r.body.substr(0, 300).c_str());

    for (const char* path : {"/v1/models", "/models"}) {
        r = rig.get(path);
        J m(r.body);
        expect(r.status == 200 && m["object"].as_string() == "list" && m["data"][0]["id"].as_string() == cfg.model_id &&
                   m["models"].size() == 1,
               "%s: %s", path, r.body.c_str());
    }
    r = rig.get("/v1/models/" + cfg.model_id);
    expect(r.status == 200 && J(r.body)["id"].as_string() == cfg.model_id, "/v1/models/<id>: %d", r.status);
    expect(rig.get("/v1/models/other").status == 404, "/v1/models/other");

    // Paths: 404, 405 with Allow, 501 for unserved families, trailing slash and query string on the chat route.
    r = rig.get("/nope");
    expect(r.status == 404 && J(r.body)["error"]["message"].as_string() == "not found", "GET /nope: %d %s", r.status, r.body.c_str());
    r = rig.get("/v1/chat/completions");
    expect(r.status == 405 && r.header("allow") == "POST", "GET chat: %d allow '%s'", r.status, r.header("allow").c_str());
    r = rig.post("/v1/nope", "{}");
    expect(r.status == 404 && J(r.body)["error"]["code"].as_string() == "unknown_url", "POST /v1/nope: %d %s", r.status, r.body.c_str());
    r = rig.post("/nope", "{}");
    expect(r.status == 404, "POST /nope: %d", r.status);
    r = rig.post("/v1/embeddings", "{}");
    expect(r.status == 501 && J(r.body)["error"]["code"].as_string() == "unsupported_endpoint", "embeddings: %d", r.status);
    r = rig.post("/v1/chat/completions/?x=1", chat_body("hi fake:tokens=3", "\"reasoning_effort\": \"off\""));
    expect(r.status == 200 && J(r.body)["choices"][0]["finish_reason"].as_string() == "stop",
           "chat with trailing slash and query: %d %s", r.status, r.body.substr(0, 200).c_str());
    r = request(rig.port, "HEAD", "/health");
    expect(r.status == 200 || r.status == 0, "HEAD /health");
    // An Authorization header is ignored without a key (LiteLLM sends "Bearer none").
    r = rig.post("/v1/chat/completions", chat_body("hi fake:tokens=2", "\"reasoning_effort\": \"off\""),
                 "Authorization: Bearer none\r\n");
    expect(r.status == 200, "chat with Authorization and no key: %d", r.status);

    // apply-template against the Python reference's Mistral prompts (tools/nano/chat_examples.json, made by
    // tools/nano/chat_ref.py), tokenize and detokenize.
    J g;
    if (expect(g.load(repo + "/tools/nano/chat_examples.json"), "read tools/nano/chat_examples.json")) {
        size_t same = 0;
        for (const json::Value& ex : g["prompts"].items()) {
            std::string body;
            json::dump(ex["request"], body);
            r = rig.post("/apply-template", body);
            J t(r.body);
            const bool ok = r.status == 200 && t["prompt"].as_string() == ex["text"].as_string() &&
                            t["token_count"].as_int64() == static_cast<int64_t>(ex["ids"].size());
            same += ok;
            expect(ok, "apply-template '%s': %d, %lld tokens (reference %zu) %s", std::string(ex["title"].as_string()).c_str(),
                   r.status, static_cast<long long>(t["token_count"].as_int64()), ex["ids"].size(), r.body.substr(0, 200).c_str());
        }
        expect(same >= 6, "apply-template: %zu reference prompts", same);
    }
    std::vector<int32_t> say;
    tok.encode("Say hi.", say);
    r = rig.post("/tokenize", "{\"content\": \"Say hi.</s>\"}");
    J tk(r.body);
    expect(r.status == 200 && tk["tokens"].size() == say.size() + 1 && tk["tokens"][say.size()].as_int64() == text::tekken::kEos,
           "tokenize: %s", r.body.c_str());
    r = rig.post("/tokenize", "{\"content\": \"Say hi.</s>\", \"parse_special\": false}");
    expect(r.status == 200 && J(r.body)["tokens"].size() > say.size() + 1, "tokenize plain: %s", r.body.c_str());
    std::string ids_json;
    for (int32_t id : say) ids_json += (ids_json.empty() ? "" : ", ") + std::to_string(id);
    r = rig.post("/detokenize", "{\"tokens\": [" + ids_json + "]}");
    expect(r.status == 200 && J(r.body)["content"].as_string() == "Say hi.", "detokenize: %s", r.body.c_str());

    // /metrics after four requests: totals and the finished lines llmtop reads.
    r.body = metrics_with(rig, 4);
    J m(r.body);
    expect(m["totals"]["requests"].as_int64() == 4 && m["totals"]["since"].is_int64() &&
               m["totals"]["written"].as_int64() == 3 + 3 + 4 + 3 &&
               m["requests"].size() == 4 && m["requests"][0]["slot"].is_int64() && m["requests"][0]["time"].is_number() &&
               m["requests"][0]["duration_s"].is_number() && m["requests"][0]["output_tokens"].as_int64() == 3 &&
               m["requests"][0].find("decode_tok_s"),
           "metrics: %s", r.body.substr(0, 400).c_str());
    // No rate for a one-token answer, which has no interval to measure one over (it showed 500,000 tok/s and more):
    // /metrics decode_tok_s null (as Basalt), the answer's timings predicted_per_second and _per_token_ms 0
    r = rig.post("/v1/chat/completions", chat_body("one fake:tokens=1", "\"reasoning_effort\": \"off\", \"max_tokens\": 1"));
    {
        J one(r.body);
        J m1(metrics_with(rig, 5));
        const json::Value& last = m1["requests"][0];
        const json::Value& t = one["timings"];
        expect(r.status == 200 && t["predicted_n"].as_int64() == 1 && t.find("predicted_per_second") &&
                   t["predicted_per_second"].as_double() == 0 && t["predicted_per_token_ms"].as_double() == 0 &&
                   m1["totals"]["requests"].as_int64() == 5 && last["output_tokens"].as_int64() == 1 &&
                   last.find("decode_tok_s") && last["decode_tok_s"].is_null() && m1["requests"][1]["decode_tok_s"].as_double() > 0,
               "one token: no rate: timings %s, metrics %s", dump(t).c_str(), dump(last).c_str());
    }

    // GET /v1/status (Basalt's, for tools that wait until the server is idle): its shape, idle counts equal to
    // /metrics' finished requests, a request refused before the engine not counted; /status is not it (Basalt's is
    // another object)
    {
        const int64_t finished = J(metrics_with(rig, 5))["totals"]["requests"].as_int64();
        r = rig.get("/v1/status");
        J st(r.body);
        const json::Value& c = st["concurrency"];
        const json::Value& a = st["activity"];
        const json::Value& d = st["dialects"];
        expect(r.status == 200 && join(keys(st.root())) == "engine,model,checkpoint,concurrency,activity,context,dialects" &&
                   join(keys(c)) == "running,queued,serving" && join(keys(a)) == "requests,in_flight" &&
                   join(keys(st["context"])) == "native,max_positions" &&
                   st["engine"].as_string() == std::string("nibbler ") + kVersion && st["model"].as_string() == cfg.model_id &&
                   st["checkpoint"].as_string() == "x" &&
                   c["running"].as_int64() == 0 && c["queued"].as_int64() == 0 && c["serving"].as_int64() == 8 &&
                   finished == 5 && a["requests"].as_int64() == finished && a["in_flight"].as_int64() == 0 &&
                   st["context"]["native"].as_int64() == 524288 && st["context"]["max_positions"].as_int64() == 524288 &&
                   d.size() == 3 && d[0].as_string() == "/v1/chat/completions" && d[1].as_string() == "/v1/messages" &&
                   d[2].as_string() == "/v1/responses",
               "status idle (%lld finished): %s", static_cast<long long>(finished), st.text.c_str());
        expect(rig.post("/v1/chat/completions", "{\"messages\": []}").status == 400 &&
                   status_counts(rig).requests == finished,
               "status: a request refused before the engine is not counted");
        expect(rig.get("/status").status == 404, "GET /status: not served (Basalt's /status is another object)");
    }
    // One slot. Two slow requests: one running, one queued, both counted, as /slots and /metrics' engine queue say;
    // the count never goes down. Once a client has its answer its request is no longer running or queued (the
    // server's count, not the engine's snapshot, which follows a round later).
    {
        FakeOptions one = fo;
        one.slots = 1;
        one.decode_tok_s = 200;   // 100 tokens: about half a second each
        Rig q(tok, one);
        auto slow = [&] { q.post("/v1/completions", R"({"prompt": "slow fake:tokens=100", "max_tokens": 100})"); };
        std::thread a(slow), b(slow);
        StatusCounts busy;
        int64_t busy_rows = -1, engine_queued = -1;
        bool grows = true;
        for (const double t0 = now_ms(); now_ms() - t0 < 5000;) {
            const StatusCounts c = status_counts(q);
            grows = grows && c.requests >= busy.requests;
            busy = c;
            if (c.running == 1 && c.queued == 1 && c.requests == 2) {   // both taken, not one still prepared
                J sl(q.get("/slots").body);
                busy_rows = 0;
                for (const json::Value& row : sl.root().items()) busy_rows += row["is_processing"].as_bool();
                engine_queued = J(q.get("/metrics").body)["engine"]["queued"].as_int64();
                break;
            }
        }
        a.join();
        b.join();
        const StatusCounts after = status_counts(q);
        expect(busy.running == 1 && busy.queued == 1 && busy.in_flight == 2 && busy.requests == 2 && grows &&
                   busy_rows == 1 && engine_queued == 1,
               "status busy: running %lld, queued %lld, in_flight %lld, requests %lld (never less: %d); /slots busy %lld, "
               "/metrics queued %lld",
               static_cast<long long>(busy.running), static_cast<long long>(busy.queued),
               static_cast<long long>(busy.in_flight), static_cast<long long>(busy.requests), grows,
               static_cast<long long>(busy_rows), static_cast<long long>(engine_queued));
        expect(after.running == 0 && after.queued == 0 && after.in_flight == 0 && after.requests == 2,
               "status right after both answers: running %lld, queued %lld, in_flight %lld, requests %lld",
               static_cast<long long>(after.running), static_cast<long long>(after.queued),
               static_cast<long long>(after.in_flight), static_cast<long long>(after.requests));
        const int64_t recorded = J(metrics_with(q, 2))["totals"]["requests"].as_int64();
        expect(recorded == 2, "status: activity.requests 2 = /metrics totals.requests %lld", static_cast<long long>(recorded));
        {   // The end is counted before the answer goes out: with the request's thread held for 300 ms right after it
            // sent the answer (ServerConfig::answer_sent), the client holding the answer finds nothing in flight.
            ServerConfig late;
            late.answer_sent = [] { std::this_thread::sleep_for(std::chrono::milliseconds(300)); };
            Rig lr(tok, fo, late);
            const HttpResult ans = lr.post("/v1/chat/completions", chat_body("hi fake:tokens=3", "\"reasoning_effort\": \"off\""));
            const StatusCounts held = status_counts(lr);
            expect(ans.status == 200 && ans.ms < 250 && held.in_flight == 0 && held.running == 0 && held.queued == 0 &&
                       held.requests == 1,
                   "status while the answered request's thread lingers (answer in %.0f ms): running %lld, queued %lld, "
                   "in_flight %lld, requests %lld",
                   ans.ms, static_cast<long long>(held.running), static_cast<long long>(held.queued),
                   static_cast<long long>(held.in_flight), static_cast<long long>(held.requests));
        }

        // A request still being prepared (2 MB of prompt tokenized, then refused: beyond the context) is queued, so
        // the server is not idle, and it never counts in requests.
        std::string words;
        while (words.size() < (2u << 20)) words += " w" + std::to_string(words.size() % 10);
        const std::string big = "{\"prompt\": \"" + words + "\", \"max_tokens\": 5}";
        std::atomic<int> big_status{0};
        std::atomic<bool> back{false};
        std::thread prep([&] {
            big_status = q.post("/v1/completions", big).status;
            back = true;
        });
        StatusCounts seen;
        while (!back) {
            const StatusCounts c = status_counts(q);
            if (c.queued == 1 && c.running == 0) seen = c;
        }
        prep.join();
        const StatusCounts refused = status_counts(q);
        expect(seen.queued == 1 && seen.in_flight == 1 && seen.requests == 2 && big_status == 400 && refused.queued == 0 &&
                   refused.in_flight == 0 && refused.requests == 2,
               "status while a request is prepared: queued %lld, in_flight %lld, requests %lld; after its refusal (%d): "
               "queued %lld, requests %lld",
               static_cast<long long>(seen.queued), static_cast<long long>(seen.in_flight),
               static_cast<long long>(seen.requests), big_status.load(), static_cast<long long>(refused.queued),
               static_cast<long long>(refused.requests));

        // A streamed request whose client goes away: back to idle once the engine cancelled it.
        Stream stream;
        expect(stream.open(q.port, "POST", "/v1/chat/completions",
                           chat_body("long fake:tokens=100000", "\"reasoning_effort\": \"off\", \"stream\": true")),
               "status: open a stream");
        while (stream.body().find("\"delta\": {\"content\": \"") == std::string::npos && stream.pump(2000)) {
        }
        const StatusCounts streaming = status_counts(q);
        stream.close();
        StatusCounts left = status_counts(q);
        for (const double t0 = now_ms(); now_ms() - t0 < 2000 && (left.running != 0 || left.queued != 0);)
            left = status_counts(q);
        expect(streaming.running == 1 && streaming.requests == 3 && left.running == 0 && left.queued == 0 &&
                   left.in_flight == 0 && left.requests == 3,
               "status around a client that left: running %lld, requests %lld while streaming; then running %lld, "
               "queued %lld, requests %lld",
               static_cast<long long>(streaming.running), static_cast<long long>(streaming.requests),
               static_cast<long long>(left.running), static_cast<long long>(left.queued),
               static_cast<long long>(left.requests));
    }

    // With a key: every route but /health needs it.
    {
        ServerConfig kc;
        kc.api_key = "secret-key";
        Rig keyed(tok, fo, kc);
        expect(keyed.get("/health").status == 200, "key: /health without key");
        expect(keyed.get("/slots").status == 401, "key: /slots without key");
        expect(keyed.get("/v1/status").status == 401, "key: /v1/status without key");
        expect(request(keyed.port, "GET", "/v1/status", {}, "Authorization: Bearer secret-key\r\n").status == 200,
               "key: /v1/status with it");
        expect(request(keyed.port, "GET", "/slots", {}, "Authorization: Bearer secret-key\r\n").status == 200, "key: bearer");
        expect(request(keyed.port, "GET", "/slots", {}, "x-api-key: secret-key\r\n").status == 200, "key: x-api-key");
        expect(request(keyed.port, "GET", "/slots", {}, "Authorization: Bearer wrong\r\n").status == 401, "key: wrong key");
    }
    clock.report("health, props, slots, models, metrics, status, 404/405/501, apply-template, tokenize, keys");
}

void test_errors(const text::Tokenizer& tok) {
    SectionClock clock("errors");
    FakeOptions fo;
    fo.n_ctx = 4096;   // small, so that a prompt beyond it is cheap to send
    Rig rig(tok, fo);
    struct Case {
        const char* what;
        std::string body;
        int status;
        const char* text;   // must be in error.message
        const char* path = "/v1/chat/completions";
    };
    std::string big;
    for (int i = 0; i < 5000; ++i) big += " w" + std::to_string(i % 10);
    const std::vector<Case> cases = {
        {"not JSON", "{\"messages\": [}", 400, "line 1"},
        {"not an object", "[1, 2]", 400, "send a JSON object"},
        {"empty body", "", 400, "messages"},
        {"no messages", "{\"model\": \"x\"}", 400, "messages"},
        {"empty messages", "{\"messages\": []}", 400, "messages"},
        {"unknown effort", chat_body("hi", "\"reasoning_effort\": \"banana\""), 400, "unknown reasoning effort"},
        {"unknown effort, streamed", chat_body("hi", "\"reasoning_effort\": \"banana\", \"stream\": true"), 400, "unknown reasoning effort"},
        {"n = 2", chat_body("hi", "\"n\": 2"), 400, "n: only 1 choice"},
        {"max_tokens 1536.0", chat_body("hi", "\"max_tokens\": 1536.0"), 400, "max_tokens"},
        {"max_tokens -2", chat_body("hi", "\"max_tokens\": -2"), 400, "max_tokens"},
        {"max_tokens too large", chat_body("hi", "\"max_tokens\": 4090"), 400, "context window"},
        {"temperature -1", chat_body("hi", "\"temperature\": -1"), 400, "temperature"},
        {"top_p 0", chat_body("hi", "\"top_p\": 0"), 400, "top_p"},
        {"top_k 1.5", chat_body("hi", "\"top_k\": 1.5"), 400, "top_k"},
        {"seed text", chat_body("hi", "\"seed\": \"x\""), 400, "seed"},
        {"stream_options not an object", chat_body("hi", "\"stream\": true, \"stream_options\": true"), 400, "stream_options"},
        {"return_progress not a boolean", chat_body("hi", "\"return_progress\": 1"), 400, "return_progress"},
        {"stop not text", chat_body("hi", "\"stop\": 5"), 400, "stop"},
        {"five stops", chat_body("hi", "\"stop\": [\"a\", \"b\", \"c\", \"d\", \"e\"]"), 400, "stop"},
        {"logprobs not a boolean", chat_body("hi", "\"logprobs\": 1"), 400, "logprobs"},
        {"top_logprobs 21", chat_body("hi", "\"logprobs\": true, \"top_logprobs\": 21"), 400, "top_logprobs"},
        {"logit_bias", chat_body("hi", "\"logit_bias\": {\"5\": 10}"), 400, "logit_bias"},
        {"response_format json_schema", chat_body("hi", "\"response_format\": {\"type\": \"json_schema\"}"), 400, "response_format"},
        {"blank model", chat_body("hi", "\"model\": \" \""), 404, "model"},
        {"model not a string", chat_body("hi", "\"model\": 5"), 404, "model"},
        {"unknown role", "{\"messages\": [{\"role\": \"wizard\", \"content\": \"hi\"}]}", 400, "role"},
        {"image part", "{\"messages\": [{\"role\": \"user\", \"content\": [{\"type\": \"image_url\", \"image_url\": {\"url\": \"data:,\"}}]}]}", 400, "images"},
        {"tool_choice required without tools", chat_body("hi", "\"tool_choice\": \"required\""), 400, ""},
        {"tool without a name", chat_body("hi", "\"tools\": [{\"type\": \"function\", \"function\": {\"description\": \"x\"}}]"), 400, ""},
        {"raw prompt list of two", "{\"prompt\": [\"a\", \"b\"]}", 400, "prompt", "/v1/completions"},
        {"raw prompt missing", "{}", 400, "prompt", "/v1/completions"},
        {"prompt beyond the context", chat_body(big), 400, "context window"},
    };
    std::vector<double> times;
    for (const Case& c : cases) {
        const HttpResult r = rig.post(c.path, c.body);
        J b(r.body);
        const std::string msg(b["error"]["message"].as_string());
        expect(r.status == c.status && b.ok && !msg.empty() && msg.find(c.text) != std::string::npos,
               "%s: HTTP %d (want %d) %s", c.what, r.status, c.status, r.body.substr(0, 200).c_str());
        if (c.body.size() < 10000) times.push_back(r.ms);
    }
    const FakeEngine::Counters ec = rig.engine->counters();
    expect(ec.submitted == 0, "refused requests reached the engine: %llu", static_cast<unsigned long long>(ec.submitted));
    // The monitor keeps refused requests too: state error with their status.
    J l(rig.get("/api/monitor").body);
    expect(l["requests"].size() == cases.size() && l["requests"][0]["state"].as_string() == "error" &&
               l["requests"][0]["http_status"].as_int64() == 400 && !l["requests"][0]["error"]["message"].as_string().empty(),
           "monitor of refused requests: %zu records", l["requests"].size());
    char what[160];
    std::snprintf(what, sizeof what, "%zu refusals, none reached the engine, median %.2f ms, slowest %.2f ms (small bodies)",
                  cases.size(), median(times), times.empty() ? 0.0 : *std::max_element(times.begin(), times.end()));
    clock.report(what);
}

void test_stream(const text::Tokenizer& tok, const std::string& repo) {
    SectionClock clock("stream");
    FakeOptions fo;
    fo.decode_tok_s = 20000;
    fo.prompt_tok_s = 2000;   // a 1,000-token prompt takes half a second
    fo.tokens_per_round = 4;
    ServerConfig cfg;
    cfg.keepalive_ms = 100;
    Rig rig(tok, fo, cfg);
    std::string words;
    for (int i = 0; i < 1000; ++i) words += " w" + std::to_string(i % 10);

    // Progress chunks while the prompt is read: processed grows to total; time_ms grows.
    HttpResult r = rig.post("/v1/chat/completions",
                            chat_body(words + " fake:tokens=4", "\"stream\": true, \"return_progress\": true, \"reasoning_effort\": \"off\""));
    StreamReply s = read_chat_stream(r.body);
    int progress = 0;
    int64_t last = -1, total = -1, last_ms = -1;
    bool monotonic = true;
    for (size_t i = 0; i < s.chunks.size(); ++i) {
        if (s.kinds[i] != "progress") continue;
        J c(s.chunks[i]);
        ++progress;
        const int64_t p = c["prompt_progress"]["processed"].as_int64();
        const int64_t ms = c["prompt_progress"]["time_ms"].as_int64();
        monotonic = monotonic && p >= last && ms >= last_ms && c["choices"][0]["delta"]["content"].is_null();
        last = p;
        last_ms = ms;
        total = c["prompt_progress"]["total"].as_int64();
    }
    expect(r.status == 200 && progress >= 3 && monotonic && last == total && total > 1000,
           "progress: %d chunks, last %lld of %lld", progress, static_cast<long long>(last), static_cast<long long>(total));
    expect(s.finish == "stop" && !s.usage.empty() && !s.finish_usage_null,
           "without include_usage the finish chunk carries the usage: %s", s.usage.c_str());
    expect(std::count(s.kinds.begin(), s.kinds.end(), "usage") == 0, "no usage chunk without include_usage");

    // Silence while the prompt is read: keep-alive comments (every 100 ms here).
    r = rig.post("/v1/chat/completions", chat_body("other" + words + " fake:tokens=4", "\"stream\": true, \"reasoning_effort\": \"off\""));
    s = read_chat_stream(r.body);
    expect(s.comments >= 3 && s.done, "keep-alive comments: %d", s.comments);

    // Stop strings: the answer is cut before the first stop string, also across tokens; finish "stop".
    const std::string expect_text = "Fake reply to a prompt of ";
    for (bool stream : {false, true}) {
        const std::string extra = std::string("\"reasoning_effort\": \"off\", \"stop\": [\"zzz\", \"a determ\"]") +
                                  (stream ? ", \"stream\": true" : "");
        r = rig.post("/v1/chat/completions", chat_body("stop test fake:tokens=500", extra));
        std::string content, finish;
        int64_t completion = 0;
        if (stream) {
            s = read_chat_stream(r.body);
            content = s.content;
            finish = s.finish;
            completion = J(s.usage)["completion_tokens"].as_int64();
        } else {
            J b(r.body);
            content = b["choices"][0]["message"]["content"].as_string();
            finish = b["choices"][0]["finish_reason"].as_string();
            completion = b["usage"]["completion_tokens"].as_int64();
        }
        expect(r.status == 200 && content.starts_with(expect_text) && content.ends_with(" tokens. This is ") &&
                   finish == "stop" && completion < 1000,
               "stop string (%s): '%s' finish %s, %lld tokens", stream ? "stream" : "plain", content.c_str(),
               finish.c_str(), static_cast<long long>(completion));
    }

    // max_tokens: the cap gives "length" and exactly that many tokens.
    r = rig.post("/v1/chat/completions", chat_body("cap fake:tokens=500", "\"reasoning_effort\": \"off\", \"max_tokens\": 7"));
    J b(r.body);
    expect(b["choices"][0]["finish_reason"].as_string() == "length" && b["usage"]["completion_tokens"].as_int64() == 7,
           "max_tokens: %s", r.body.substr(0, 300).c_str());
    // max_completion_tokens is read first.
    r = rig.post("/v1/chat/completions",
                 chat_body("cap fake:tokens=500", "\"reasoning_effort\": \"off\", \"max_tokens\": 9, \"max_completion_tokens\": 5"));
    expect(J(r.body)["usage"]["completion_tokens"].as_int64() == 5, "max_completion_tokens first");

    // Thinking and a tool call (the fake calls the first tool when the last turn is the user's).
    const std::string tools =
        "\"tools\": [{\"type\": \"function\", \"function\": {\"name\": \"read_file\", \"description\": \"Read a file.\", "
        "\"parameters\": {\"type\": \"object\", \"properties\": {\"path\": {\"type\": \"string\"}}, \"required\": [\"path\"]}}}]";
    r = rig.post("/v1/chat/completions", chat_body("read it", tools + ", \"reasoning_effort\": \"high\""));
    b.parse(r.body);
    const json::Value& msg = b["choices"][0]["message"];
    expect(b["choices"][0]["finish_reason"].as_string() == "tool_calls" && msg["content"].is_null() &&
               msg["reasoning_content"].as_string().starts_with("The fake engine thinks") &&
               msg["tool_calls"][0]["function"]["name"].as_string() == "read_file" &&
               msg["tool_calls"][0]["function"]["arguments"].as_string() == "{\"path\": \"fake\"}",
           "thinking + call: %s", r.body.substr(0, 500).c_str());
    r = rig.post("/v1/chat/completions", chat_body("read it", tools + ", \"reasoning_effort\": \"high\", \"stream\": true, "
                                                                      "\"stream_options\": {\"include_usage\": true}"));
    s = read_chat_stream(r.body);
    expect(s.finish == "tool_calls" && s.calls.size() == 1 && s.calls[0].args == "{\"path\": \"fake\"}" &&
               s.reasoning.starts_with("The fake engine thinks") && s.content.empty() && s.finish_usage_null &&
               s.kinds.back() == "usage",
           "thinking + call, streamed: %s %s", s.finish.c_str(), s.calls.empty() ? "-" : s.calls[0].args.c_str());

    // tool_choice named, thinking off: the server writes the opening, the model (scripted here) the rest.
    {
        std::string body = chat_body("read it", tools + ", \"reasoning_effort\": \"off\", \"tool_choice\": "
                                                       "{\"type\": \"function\", \"function\": {\"name\": \"read_file\"}}");
        J req(body);
        chat::Encoder enc(tok);
        chat::Prompt pr;
        std::string err;
        enc.encode(req.root(), pr, &err);
        std::vector<int32_t> prompt = pr.ids, reply;
        tok.encode_with_special(chat::Encoder::forced_opening("read_file"), prompt);
        tok.encode("{\"path\": \"src/main.cpp\"}", reply);   // after [TOOL_CALLS]read_file[ARGS]: the arguments, </s>
        reply.push_back(text::tekken::kEos);
        rig.engine->script(prompt, reply);
        r = rig.post("/v1/chat/completions", body);
        J fb(r.body);
        const json::Value& fm = fb["choices"][0]["message"];
        expect(fb["choices"][0]["finish_reason"].as_string() == "tool_calls" &&
                   fm["tool_calls"][0]["function"]["name"].as_string() == "read_file" &&
                   fm["tool_calls"][0]["function"]["arguments"].as_string() == "{\"path\": \"src/main.cpp\"}" &&
                   fb["usage"]["prompt_tokens"].as_int64() == static_cast<int64_t>(prompt.size()),
               "forced call: %s", r.body.substr(0, 400).c_str());
    }

    // A named call's start goes out with the engine's first ids, after the prompt's progress: the opening ends the
    // prompt, and the parser reads it only then, so the call does not start before the prompt is read. The stream's
    // head (the role) comes first.
    {
        r = rig.post("/v1/chat/completions",
                     chat_body(words + " read it", tools + ", \"reasoning_effort\": \"off\", \"stream\": true, \"return_progress\": true, "
                                                           "\"tool_choice\": {\"type\": \"function\", \"function\": {\"name\": \"read_file\"}}"));
        s = read_chat_stream(r.body);
        const auto call_at = std::find(s.kinds.begin(), s.kinds.end(), "call_start") - s.kinds.begin();
        const auto progress_n = std::count(s.kinds.begin(), s.kinds.end(), "progress");
        const auto last_progress = s.kinds.rend() - std::find(s.kinds.rbegin(), s.kinds.rend(), "progress") - 1;
        expect(r.status == 200 && s.role_first && s.calls.size() == 1 && s.calls[0].name == "read_file" && s.finish == "tool_calls" &&
                   progress_n >= 2 && call_at > last_progress,
               "named call, streamed with progress: call_start at chunk %lld, %lld progress chunks, the last at %lld, finish %s",
               static_cast<long long>(call_at), static_cast<long long>(progress_n), static_cast<long long>(last_progress),
               s.finish.c_str());
    }

    // A call whose name no client could have offered goes out as the text the model wrote (here its thinking written
    // after a [TOOL_CALLS], the form tool_choice required once produced); a real call after it stays a call. Names that
    // could be tools are calls even when the request does not offer them (tool_rules_tests.cpp).
    for (int mixed = 0; mixed < 2; ++mixed) {
        for (int stream = 0; stream < 2; ++stream) {
            const std::string text = mixed ? "foreign mixed" : "foreign alone";
            std::string body = chat_body(text, tools + ", \"reasoning_effort\": \"off\"" + (stream ? ", \"stream\": true" : ""));
            J req(body);
            chat::Encoder enc(tok);
            chat::Prompt pr;
            std::string err;
            enc.encode(req.root(), pr, &err);
            std::vector<int32_t> reply;
            tok.encode_with_special("[TOOL_CALLS]I should read it.[/THINK][TOOL_CALLS]read_file[ARGS]{\"path\": \"a\"}", reply);
            if (mixed) tok.encode_with_special("[TOOL_CALLS]read_file[ARGS]{\"path\": \"b\"}", reply);
            reply.push_back(text::tekken::kEos);
            rig.engine->script(pr.ids, reply);
            r = rig.post("/v1/chat/completions", body);
            std::string finish, content, names, args;
            if (stream) {
                s = read_chat_stream(r.body);
                finish = s.finish;
                content = s.content;
                for (const auto& c : s.calls) names += c.name + ";", args += c.args + ";";
            } else {
                J fb(r.body);
                const json::Value& fm = fb["choices"][0]["message"];
                finish = fb["choices"][0]["finish_reason"].as_string();
                content = fm["content"].as_string();
                for (const json::Value& c : fm["tool_calls"].items())
                    names += std::string(c["function"]["name"].as_string()) + ";", args += std::string(c["function"]["arguments"].as_string()) + ";";
            }
            const bool text_ok = content.find("[TOOL_CALLS]I should read it.[/THINK][TOOL_CALLS]read_file[ARGS]{\"path\": \"a\"}") != std::string::npos;
            expect(r.status == 200 && text_ok &&
                       (mixed ? finish == "tool_calls" && names == "read_file;" && args == "{\"path\": \"b\"};"
                              : finish == "stop" && names.empty()),
                   "call whose name is no tool name (%s%s): finish %s, calls '%s' (%s), content '%s'", text.c_str(),
                   stream ? ", streamed" : "", finish.c_str(), names.c_str(), args.c_str(), content.substr(0, 120).c_str());
        }
    }

    // Logprobs with made-up numbers: n alternatives per token, the written token first.
    r = rig.post("/v1/chat/completions", chat_body("lp fake:tokens=5", "\"reasoning_effort\": \"off\", \"logprobs\": true, \"top_logprobs\": 3"));
    b.parse(r.body);
    const json::Value& lpc = b["choices"][0]["logprobs"]["content"];
    bool lp_ok = lpc.size() == 5;
    for (const json::Value& e : lpc.items())
        lp_ok = lp_ok && e["top_logprobs"].size() == 3 && e["top_logprobs"][0]["token"].as_string() == e["token"].as_string();
    expect(lp_ok, "logprobs: %s", r.body.substr(0, 300).c_str());
    // The same on a raw completion (lever 46: tools/toolgate.py reads a call's second token this way); without
    // logprobs the answer keeps its keys (the raw goldens below).
    r = rig.post("/v1/completions", R"({"prompt": "lp fake:tokens=4", "max_tokens": 4, "logprobs": true, "top_logprobs": 2})");
    b.parse(r.body);
    const json::Value& lpr = b["choices"][0]["logprobs"]["content"];
    bool lpr_ok = r.status == 200 && lpr.size() == 4;
    for (const json::Value& e : lpr.items())
        lpr_ok = lpr_ok && e["top_logprobs"].size() == 2 && e["top_logprobs"][0]["token"].as_string() == e["token"].as_string();
    expect(lpr_ok, "raw logprobs: %s", r.body.substr(0, 300).c_str());
    r = rig.post("/v1/completions", R"({"prompt": "lp fake:tokens=4", "max_tokens": 4, "logprobs": true, "top_logprobs": 2, "stream": true})");
    expect(r.status == 200 && r.body.find("\"text_completion.chunk\"") != std::string::npos &&
               r.body.find("\"logprobs\": {\"content\": [{\"token\"") != std::string::npos,
           "raw logprobs, streamed: %s", r.body.substr(0, 300).c_str());

    // The engine fails in the middle: an error chunk and [DONE] in a stream, a 500 without.
    r = rig.post("/v1/chat/completions", chat_body("fail fake:fail=3 fake:tokens=50", "\"reasoning_effort\": \"off\", \"stream\": true"));
    s = read_chat_stream(r.body);
    expect(r.status == 200 && s.done && !s.kinds.empty() && s.kinds.back() == "error" &&
               J(s.error)["message"].as_string().find("fake") != std::string_view::npos && s.content.size() > 0,
           "error mid-stream: %s", s.error.c_str());
    r = rig.post("/v1/chat/completions", chat_body("fail fake:fail=3 fake:tokens=50", "\"reasoning_effort\": \"off\""));
    expect(r.status == 500 && J(r.body)["error"]["type"].as_string() == "server_error", "error without stream: %d", r.status);

    // Raw completions: Basalt's raw/10 request in Mistral's form (the prompt text with control-token names, the server
    // puts <s> in front unless the text starts with it), plain and streamed; the answer's shape is Basalt's.
    J g;
    if (expect(g.load(repo + "/tests/golden/basalt/raw/10_chat_format.json"), "read raw/10")) {
        const std::string text_prompt =
            "[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Name the four seasons of the year, one per line.[/INST]";
        const std::string answer = "Spring\nSummer\nAutumn\nWinter";
        std::vector<int32_t> prompt{text::tekken::kBos}, reply;
        tok.encode_with_special(text_prompt, prompt);
        tok.encode(answer, reply);
        const auto out_n = static_cast<int64_t>(reply.size());
        reply.push_back(text::tekken::kEos);   // it ends with "stop": the end token the raw endpoint does not count
        rig.engine->script(prompt, reply);
        const auto prompt_n = static_cast<int64_t>(prompt.size());
        auto usage_ok = [&](const json::Value& u) {
            return u["prompt_tokens"].as_int64() == prompt_n && u["completion_tokens"].as_int64() == out_n &&
                   u["total_tokens"].as_int64() == prompt_n + out_n;
        };
        const json::Value& gb = g["response"]["body"];
        for (const char* bos : {"", "<s>"}) {
            std::string q;
            json::dump(json::Value::string(bos + text_prompt), q);
            r = rig.post("/v1/completions", "{\"model\": \"m\", \"prompt\": " + q + ", \"max_tokens\": 96, \"temperature\": 0}");
            J rb(r.body);
            expect(r.status == 200 && keys(rb.root()) == keys(gb) && keys(rb["choices"][0]) == keys(gb["choices"][0]) &&
                       rb["choices"][0]["text"].as_string() == answer && rb["choices"][0]["finish_reason"].as_string() == "stop" &&
                       usage_ok(rb["usage"]) && is_hex_id(rb["id"].as_string(), "cmpl-", 24) &&
                       rb["object"].as_string() == "text_completion",
                   "raw completion%s: %s", *bos ? " starting with <s>" : "", r.body.c_str());
        }
        std::string q;
        json::dump(json::Value::string(text_prompt), q);
        r = rig.post("/v1/completions", "{\"model\": \"m\", \"prompt\": " + q + ", \"max_tokens\": 96, \"temperature\": 0, \"stream\": true}");
        const Sse sse = parse_sse(r.body);
        std::string text;
        for (const std::string& d : sse.data) text += J(d)["choices"][0]["text"].as_string();
        std::string glines;
        for (const json::Value& l : g["stream"]["response"]["lines"].items()) glines += l.as_string();
        const Sse gsse = parse_sse(glines);
        J ol(sse.data.empty() ? "{}" : sse.data.back()), gl(gsse.data.empty() ? "{}" : gsse.data.back());
        expect(sse.done && text == answer && sse.data.size() >= 2 && keys(ol.root()) == keys(gl.root()) &&
                   keys(ol["choices"][0]) == keys(gl["choices"][0]) && usage_ok(ol["usage"]) &&
                   ol["object"].as_string() == "text_completion.chunk",
               "raw stream: %zu chunks, '%s'", sse.data.size(), text.c_str());
    }
    clock.report("progress, keep-alive, stop strings, caps, thinking, calls, forced call, logprobs, errors, raw");
}

void test_cancel(const text::Tokenizer& tok) {
    SectionClock clock("cancel");
    FakeOptions fo;
    fo.slots = 2;
    fo.decode_tok_s = 200;   // 4 tokens a round: 20 ms rounds, like the real engine's
    fo.tokens_per_round = 4;
    Rig rig(tok, fo);
    const std::string body = chat_body("long fake:tokens=100000", "\"reasoning_effort\": \"off\", \"stream\": true");

    auto idle_slots = [&]() {
        J s(rig.get("/slots").body);
        int idle = 0;
        for (const json::Value& row : s.root().items()) idle += row["is_processing"].as_bool() ? 0 : 1;
        return idle;
    };

    // A client that goes away in the middle of a stream (close, then reset): the slot is free within a round or two.
    std::vector<double> freed;
    for (int trial = 0; trial < 6; ++trial) {
        Stream st;
        expect(st.open(rig.port, "POST", "/v1/chat/completions", body), "open stream");
        // A content delta, not the role chunk's empty content: the reply is being written.
        while (st.body().find("\"delta\": {\"content\": \"") == std::string::npos && st.pump(2000)) {
        }
        expect(idle_slots() == 1, "one slot busy while streaming");
        const double t = now_ms();
        if (trial % 2) st.reset(); else st.close();
        double gone = -1;
        while (now_ms() - t < 2000) {
            if (idle_slots() == 2) {
                gone = now_ms() - t;
                break;
            }
        }
        freed.push_back(gone);
        // A round or two (20 ms each) on a quiet machine; the limit leaves room for a loaded one, a slot never freed
        // shows -1.
        expect(gone >= 0 && gone < 250, "trial %d: the slot was free after %.1f ms (limit 250)", trial, gone);
    }
    const FakeEngine::Counters c = rig.engine->counters();
    expect(c.cancelled == 6, "engine cancelled %llu of 6", static_cast<unsigned long long>(c.cancelled));

    // The same conversation again: the kept conversation is found (the fake keeps cancelled ones too).
    HttpResult r = rig.post("/v1/chat/completions", chat_body("long fake:tokens=100000", "\"reasoning_effort\": \"off\", \"max_tokens\": 5"));
    J b(r.body);
    expect(b["usage"]["prompt_tokens_details"]["cached_tokens"].as_int64() == b["usage"]["prompt_tokens"].as_int64() - 1,
           "after a cancel the conversation is cached: %s", dump(b["usage"]).c_str());

    // A request without streaming whose client leaves; and one that waits for a slot and leaves while queued.
    {
        Stream a, q1, q2;
        a.open(rig.port, "POST", "/v1/chat/completions", chat_body("plain fake:tokens=100000", "\"reasoning_effort\": \"off\""));
        q1.open(rig.port, "POST", "/v1/chat/completions", body);
        double t = now_ms();
        while (idle_slots() != 0 && now_ms() - t < 2000) {
        }
        q2.open(rig.port, "POST", "/v1/chat/completions", body);   // no slot left: queued
        t = now_ms();
        int queued = 0;
        while (now_ms() - t < 2000 && queued == 0) queued = static_cast<int>(J(rig.get("/metrics").body)["engine"]["queued"].as_int64());
        expect(queued == 1, "a third request waits for a slot (queued %d)", queued);
        const uint64_t before = rig.engine->counters().cancelled;
        q2.close();
        t = now_ms();
        while (rig.engine->counters().cancelled == before && now_ms() - t < 2000) {
        }
        expect(rig.engine->counters().cancelled == before + 1, "the queued request was dropped");
        a.close();
        q1.reset();
        t = now_ms();
        while (idle_slots() != 2 && now_ms() - t < 2000) {
        }
        expect(idle_slots() == 2, "both slots free after the clients left");
    }

    // An exception on the request's thread while the engine still writes its reply (the ids_taken hook throws after
    // the first batch): net/http answers 500, and on the way out the request is cancelled and its end waited for
    // before the Job the engine writes into is freed; the server is idle and answers the next request.
    {
        ServerConfig thrower;
        std::atomic<int> throws{1};
        thrower.ids_taken = [&throws] {
            if (throws.fetch_sub(1) == 1) throw std::runtime_error("a test's exception after the first ids");
        };
        Rig tr(tok, fo, thrower);
        const uint64_t before = tr.engine->counters().cancelled;
        const HttpResult bad = tr.post("/v1/chat/completions", chat_body("long fake:tokens=100000", "\"reasoning_effort\": \"off\""));
        const uint64_t cancelled = tr.engine->counters().cancelled - before;   // done() came before the destructor returned
        const StatusCounts after = status_counts(tr);
        J slots(tr.get("/slots").body);
        int busy = 0;
        for (const json::Value& row : slots.root().items()) busy += row["is_processing"].as_bool() ? 1 : 0;
        J mon(tr.get("/api/monitor").body);
        const json::Value& rec = mon["requests"][0];
        const bool closed = mon["in_flight"].as_int64() == 0 && rec["state"].as_string() == "error" &&
                            rec["finished_at"].is_number() && rec["http_status"].as_int64() == 500;
        const int64_t metered = J(tr.get("/metrics").body)["totals"]["requests"].as_int64();
        expect(closed && metered == after.requests,
               "an exception while the engine runs the request: the monitor record ends as an error with HTTP 500 (%s), "
               "/metrics counts it as /v1/status does (%lld, %lld)",
               closed ? "yes" : "no", static_cast<long long>(metered), static_cast<long long>(after.requests));
        const HttpResult next = tr.post("/v1/chat/completions", chat_body("hi fake:tokens=3", "\"reasoning_effort\": \"off\""));
        expect(bad.status == 500 && cancelled == 1 && after.in_flight == 0 && after.running == 0 && after.requests == 1 &&
                   busy == 0 && next.status == 200,
               "an exception while the engine runs the request: HTTP %d, engine cancelled %llu, then in_flight %lld, running "
               "%lld, requests %lld, busy slots %d; the next request HTTP %d",
               bad.status, static_cast<unsigned long long>(cancelled), static_cast<long long>(after.in_flight),
               static_cast<long long>(after.running), static_cast<long long>(after.requests), busy, next.status);
    }

    // Stopping the server with streams running: they end, stop() returns.
    {
        auto rig2 = std::make_unique<Rig>(tok, fo);
        Stream x, y;
        x.open(rig2->port, "POST", "/v1/chat/completions", body);
        y.open(rig2->port, "POST", "/v1/chat/completions", body);
        x.pump(500);
        y.pump(500);
        const double t = now_ms();
        rig2->server->stop(100);
        const double took = now_ms() - t;
        x.finish(1000);
        expect(took < 1000, "stop() with two streams running took %.0f ms", took);
    }
    char what[160];
    std::snprintf(what, sizeof what, "6 client disconnects, slot free after median %.1f ms, slowest %.1f ms; queued and plain requests; shutdown",
                  median(freed), freed.empty() ? 0.0 : *std::max_element(freed.begin(), freed.end()));
    clock.report(what);
}

void test_parallel(const text::Tokenizer& tok) {
    SectionClock clock("parallel");
    FakeOptions fo;
    fo.slots = 4;
    fo.decode_tok_s = 1000;
    fo.tokens_per_round = 4;
    fo.prompt_tok_s = 50000;
    Rig rig(tok, fo);

    // 12 streams at once on 4 slots: all answer completely and alike; /slots shows at most 4 busy.
    constexpr int kN = 12;
    std::vector<std::string> contents(kN);
    std::vector<int64_t> tokens(kN, 0);
    std::vector<std::thread> threads;
    std::atomic<int> running{kN};
    for (int i = 0; i < kN; ++i) {
        threads.emplace_back([&, i] {
            const HttpResult r = request(rig.port, "POST", "/v1/chat/completions",
                                         chat_body("request " + std::to_string(i) + " fake:tokens=60",
                                                   "\"reasoning_effort\": \"off\", \"stream\": true, \"stream_options\": {\"include_usage\": true}"),
                                         {}, 30'000);
            const StreamReply s = read_chat_stream(r.body);
            contents[static_cast<size_t>(i)] = s.content;
            tokens[static_cast<size_t>(i)] = J(s.usage)["completion_tokens"].as_int64();
            --running;
        });
    }
    int max_busy = 0;
    bool started_ok = true;
    while (running.load() > 0) {
        J s(rig.get("/slots").body);
        int busy = 0;
        for (const json::Value& row : s.root().items()) {
            if (!row["is_processing"].as_bool()) continue;
            ++busy;
            started_ok = started_ok && row["started"].is_number();
        }
        max_busy = std::max(max_busy, busy);
#ifdef _WIN32
        Sleep(5);
#else
        sys::sleep_ms(5);
#endif
    }
    for (auto& t : threads) t.join();
    int64_t sum = 0;
    bool all_ok = true;
    for (int i = 0; i < kN; ++i) {
        sum += tokens[static_cast<size_t>(i)];
        all_ok = all_ok && tokens[static_cast<size_t>(i)] == 61 && contents[static_cast<size_t>(i)].starts_with("Fake reply to a prompt");
    }
    expect(all_ok, "12 parallel streams complete");
    expect(max_busy == 4 && started_ok, "at most 4 slots busy (%d), each with its start time", max_busy);
    J m(rig.get("/metrics").body);
    expect(m["totals"]["written"].as_int64() == sum && m["totals"]["requests"].as_int64() == kN && m["requests"].size() == 12,
           "metrics totals: written %lld of %lld", static_cast<long long>(m["totals"]["written"].as_int64()),
           static_cast<long long>(sum));

    // Status answers while a 32K-token prompt is read and a stream runs: all from snapshots.
    rig.engine->set_speed(1000, 16000);
    std::string words;
    for (int i = 0; i < 32000; ++i) words += " w";
    Stream big;
    big.open(rig.port, "POST", "/v1/chat/completions",
             chat_body(words + " fake:tokens=20", "\"reasoning_effort\": \"off\", \"stream\": true, \"return_progress\": true"));
    while (big.body().find("prompt_progress") == std::string::npos && big.pump(2000)) {
    }
    // Polls until the answer starts (progress chunks carry "content": null) or 400 were made; only those made while
    // the prompt was still read count. A server whose status routes waited for the read would answer in a second on
    // average (the read takes 2 s), and few polls would fit in it. The limits leave a loaded machine room (every core
    // busy: 64-88 polls, median 24-33 ms, p99 57-64 ms) and still catch that.
    std::vector<double> times;
    std::string rec_id;
    const auto answering = [&] { return big.body().find("\"delta\": {\"content\": \"") != std::string::npos; };
    while (times.size() < 400 && !answering()) {
        for (const char* path : {"/slots", "/metrics", "/api/monitor"}) {
            const HttpResult r = rig.get(path);
            times.push_back(r.ms);
            if (std::string_view(path) == "/api/monitor" && rec_id.empty())
                rec_id = std::string(J(r.body)["requests"][0]["id"].as_string());
        }
        const HttpResult r = rig.get("/api/monitor?id=" + rec_id);
        times.push_back(r.ms);
        big.pump(0);
    }
    big.finish(10'000);
    std::sort(times.begin(), times.end());
    const size_t n = times.size();
    const double med = n ? times[n / 2] : 0.0, p99 = n ? times[n * 99 / 100] : 0.0, worst = n ? times.back() : 0.0;
    expect(n >= 20, "status reads while the prompt was read: %zu (at least 20)", n);
    expect(med < 100.0 && p99 < 500.0, "status answers during a 32K read: median %.2f ms (limit 100), p99 %.2f ms (limit 500)", med,
           p99);
    char what[200];
    std::snprintf(what, sizeof what,
                  "12 streams on 4 slots; %zu status reads during a 32K-token read: median %.2f ms, p99 %.2f ms, slowest %.2f ms "
                  "(new connection each)",
                  n, med, p99, worst);
    clock.report(what);
}

void test_curl(const text::Tokenizer& tok) {
    SectionClock clock("curl");
    FakeOptions fo;
    fo.decode_tok_s = 5000;
    fo.prompt_tok_s = 5e6;   // the 2 MB prompt is read in a tenth of a second
    Rig rig(tok, fo);
#ifdef _WIN32
    char tmp[MAX_PATH];
    GetTempPathA(MAX_PATH, tmp);
    const std::string dir = std::string(tmp) + "fp4_server_tests_" + std::to_string(GetCurrentProcessId());
#else
    const std::string dir = (std::filesystem::temp_directory_path() / ("fp4_server_tests_" + std::to_string(getpid()))).string();
#endif
    std::filesystem::create_directories(dir);
    auto write = [&](const std::string& name, const std::string& text) {
#ifdef _WIN32
        const std::string p = dir + "\\" + name;
#else
        const std::string p = dir + "/" + name;
#endif
        std::FILE* f = std::fopen(p.c_str(), "wb");
        if (f) {
            std::fwrite(text.data(), 1, text.size(), f);
            std::fclose(f);
        }
        return p;
    };
    auto run = [&](const std::string& args) {
#ifdef _WIN32
        const std::string cmd = "curl.exe -s -m 20 " + args + " 2>&1";
        std::string out;
        std::FILE* p = _popen(cmd.c_str(), "rb");
#else
        const std::string cmd = "curl -s -m 20 " + args + " 2>&1";
        std::string out;
        std::FILE* p = popen(cmd.c_str(), "r");
#endif
        if (!p) return out;
        char buf[4096];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, p)) > 0) out.append(buf, n);
#ifdef _WIN32
        _pclose(p);
#else
        pclose(p);
#endif
        return out;
    };
    const std::string url = "http://127.0.0.1:" + std::to_string(rig.port);
    const std::string stream_file = write("stream.json", chat_body("curl fake:tokens=30",
        "\"reasoning_effort\": \"high\", \"stream\": true, \"stream_options\": {\"include_usage\": true}"));
    const std::string plain_file = write("plain.json", chat_body("curl fake:tokens=30", "\"reasoning_effort\": \"off\""));

    std::string out = run("-N -H \"Content-Type: application/json\" --data-binary @\"" + stream_file + "\" " + url + "/v1/chat/completions");
    StreamReply s = read_chat_stream(out);
    expect(s.done && s.well_formed && s.role_first && s.finish == "stop" && !s.reasoning.empty() &&
               s.content.starts_with("Fake reply") && s.kinds.back() == "usage",
           "curl stream: %s", out.substr(0, 200).c_str());
    out = run("-0 -N -H \"Content-Type: application/json\" --data-binary @\"" + stream_file + "\" " + url + "/v1/chat/completions");
    s = read_chat_stream(out);
    expect(s.done && s.well_formed && s.content.starts_with("Fake reply"), "curl HTTP/1.0 stream: %s", out.substr(0, 200).c_str());
    out = run("-H \"Content-Type: application/json\" --data-binary @\"" + plain_file + "\" " + url + "/v1/chat/completions");
    J b(out);
    expect(b.ok && b["choices"][0]["message"]["content"].as_string().starts_with("Fake reply") &&
               b["usage"]["completion_tokens"].as_int64() == 31,
           "curl plain: %s", out.substr(0, 200).c_str());
    out = run(url + "/health");
    expect(J(out)["status"].as_string() == "ok", "curl health: %s", out.c_str());
    // A 2 MB body (about 370K tokens, inside the 512K context): curl sends Expect: 100-continue, which must be
    // answered at once.
    std::string big = "x";
    while (big.size() < 2'000'000) big += " lorem ipsum dolor sit amet";
    const std::string big_file = write("big.json", chat_body(big + " fake:tokens=3", "\"reasoning_effort\": \"off\", \"max_tokens\": 4"));
    const double t = now_ms();
    out = run("-H \"Content-Type: application/json\" --data-binary @\"" + big_file + "\" " + url + "/v1/chat/completions");
    const double took = now_ms() - t;
    J bb(out);
    expect(bb.ok && bb["usage"]["completion_tokens"].as_int64() == 4 && bb["usage"]["prompt_tokens"].as_int64() > 100000,
           "curl 2 MB body: %s", out.substr(0, 200).c_str());
    // An aborted stream: curl's time limit closes it; the slot is freed.
    out = run("-m 1 -N -H \"Content-Type: application/json\" --data-binary @\"" +
              write("long.json", chat_body("curl long fake:tokens=100000", "\"reasoning_effort\": \"off\", \"stream\": true")) +
              "\" " + url + "/v1/chat/completions");
    double w = now_ms();
    bool freed = false;
    while (now_ms() - w < 2000 && !freed) {
        J sl(rig.get("/slots").body);
        freed = true;
        for (const json::Value& row : sl.root().items()) freed = freed && !row["is_processing"].as_bool();
    }
    expect(freed && out.find("\"content\"") != std::string::npos, "curl aborted stream: slot freed");
    std::filesystem::remove_all(dir);
    char what[160];
    std::snprintf(what, sizeof what, "stream (HTTP/1.1 and 1.0), plain, health, 2 MB body with 100-continue (%.0f ms), aborted stream", took);
    clock.report(what);
}

}  // namespace fp4::server::test
