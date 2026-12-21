// dialect_tests.cpp - the M4 additions to the API: Basalt's captured requests rewritten as Anthropic Messages and
// OpenAI Responses requests (each must give the chat original's Mistral prompt ids, so the FakeEngine replays the same
// scripted reply), count_tokens, Basalt's stable tool order, the ends of the thinking the model opens with [THINK]
// (S14 2.8) with and without the engine's ThinkControl, the Host and Origin checks, per-token timings, and curl.exe
// (Linux: curl) on the two new routes.
#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <thread>

#include "src/chat/chat.h"
#include "tests/server/check.h"

namespace fp4::server::test {

namespace {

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

std::string q(std::string_view s) { return dump(json::Value::string(s)); }

std::string compact(const json::Value& v) {
    std::string s;
    json::dump(v, s, {.ensure_ascii = false, .item_separator = ",", .key_separator = ":"});
    return s;
}
std::string compact(std::string_view text) {
    J j(text);
    return j.ok ? compact(j.root()) : "<not JSON> " + std::string(text);
}

// ---- typed server-sent events (event: NAME / data: JSON) --------------------------------------------------------

struct Event {
    std::string name, data;
};
struct Typed {
    std::vector<Event> events;
    int comments = 0;
    bool well_formed = true;
};

Typed parse_typed(std::string_view body) {
    Typed t;
    size_t at = 0;
    while (at < body.size()) {
        const size_t e = body.find("\n\n", at);
        if (e == std::string_view::npos) {
            t.well_formed = false;
            break;
        }
        const std::string_view ev = body.substr(at, e - at);
        at = e + 2;
        if (ev.starts_with(":")) {
            ++t.comments;
            continue;
        }
        const size_t nl = ev.find('\n');
        if (!ev.starts_with("event: ") || nl == std::string_view::npos || ev.substr(nl + 1, 6) != "data: ") {
            t.well_formed = false;
            continue;
        }
        Event x{std::string(ev.substr(7, nl - 7)), std::string(ev.substr(nl + 7))};
        if (x.data.find('\n') != std::string::npos) t.well_formed = false;
        t.events.push_back(std::move(x));
    }
    return t;
}

// ---- one reply in any family, reduced to what can be compared -----------------------------------------------------

struct Reply {
    bool ok = true;
    std::string why;   // the first thing that was wrong with the form
    std::string id, content, reasoning, stop;
    struct Call {
        std::string name, args;   // args: compact JSON
    };
    std::vector<Call> calls;
    int64_t input = -1, cached = -1, output = -1, reasoning_tokens = -1;
    void bad(const std::string& w) {
        if (ok) why = w;
        ok = false;
    }
};

Reply from_chat(const json::Value& b) {
    Reply r;
    const json::Value& m = b["choices"][0]["message"];
    r.id = b["id"].as_string();
    r.content = m["content"].as_string();
    r.reasoning = m["reasoning_content"].as_string();
    for (const json::Value& c : m["tool_calls"].items())
        r.calls.push_back({std::string(c["function"]["name"].as_string()), compact(c["function"]["arguments"].as_string())});
    r.stop = b["choices"][0]["finish_reason"].as_string();
    r.input = b["usage"]["prompt_tokens"].as_int64();
    r.cached = b["usage"]["prompt_tokens_details"]["cached_tokens"].as_int64();
    r.output = b["usage"]["completion_tokens"].as_int64();
    return r;
}

Reply from_chat_stream(std::string_view body) {
    const StreamReply s = read_chat_stream(body);
    Reply r;
    if (!s.parsed || !s.done || !s.well_formed) r.bad("chat stream form");
    r.id = s.id;
    r.content = s.content;
    r.reasoning = s.reasoning;
    for (const auto& c : s.calls) r.calls.push_back({c.name, compact(c.args)});
    r.stop = s.finish;
    J u(s.usage);
    r.input = u["prompt_tokens"].as_int64();
    r.cached = u["prompt_tokens_details"]["cached_tokens"].as_int64();
    r.output = u["completion_tokens"].as_int64();
    return r;
}

Reply from_anthropic(const json::Value& b) {
    Reply r;
    r.id = b["id"].as_string();
    if (!is_hex_id(r.id, "msg_", 24) || b["type"].as_string() != "message" || b["role"].as_string() != "assistant")
        r.bad("message head " + compact(b).substr(0, 120));
    for (const json::Value& c : b["content"].items()) {
        const std::string_view t = c["type"].as_string();
        if (t == "text") r.content += c["text"].as_string();
        else if (t == "thinking") r.reasoning += c["thinking"].as_string();
        else if (t == "tool_use") r.calls.push_back({std::string(c["name"].as_string()), compact(c["input"])});
        else r.bad("block type " + std::string(t));
        if (t == "tool_use" && !is_call_id(c["id"].as_string())) r.bad("tool_use id");
    }
    r.stop = b["stop_reason"].as_string();
    r.input = b["usage"]["input_tokens"].as_int64();
    r.cached = b["usage"]["cache_read_input_tokens"].as_int64();
    r.output = b["usage"]["output_tokens"].as_int64();
    return r;
}

Reply from_anthropic_stream(std::string_view body) {
    const Typed t = parse_typed(body);
    Reply r;
    if (!t.well_formed || t.events.size() < 3) r.bad("event form");
    std::vector<std::string> types;   // per block index
    std::vector<std::string> json_args;
    bool open = false;
    for (size_t i = 0; i < t.events.size(); ++i) {
        const Event& e = t.events[i];
        J d(e.data);
        if (!d.ok || d["type"].as_string() != e.name) r.bad("event " + e.name + " data type");
        if (i == 0 && e.name != "message_start") r.bad("first event " + e.name);
        if (i + 1 == t.events.size() && e.name != "message_stop") r.bad("last event " + e.name);
        if (e.name == "message_start") {
            r.id = d["message"]["id"].as_string();
        } else if (e.name == "content_block_start") {
            const auto idx = static_cast<size_t>(d["index"].as_int64());
            if (open || idx != types.size()) r.bad("block start out of order");
            open = true;
            const json::Value& cb = d["content_block"];
            types.emplace_back(cb["type"].as_string());
            json_args.emplace_back();
            if (types.back() == "tool_use") r.calls.push_back({std::string(cb["name"].as_string()), {}});
        } else if (e.name == "content_block_delta") {
            const auto idx = static_cast<size_t>(d["index"].as_int64());
            if (!open || idx + 1 != types.size()) r.bad("delta outside its block");
            const json::Value& dl = d["delta"];
            const std::string_view dt = dl["type"].as_string();
            if (dt == "text_delta") r.content += dl["text"].as_string();
            else if (dt == "thinking_delta") r.reasoning += dl["thinking"].as_string();
            else if (dt == "input_json_delta" && idx < json_args.size()) json_args[idx] += dl["partial_json"].as_string();
            else r.bad("delta type " + std::string(dt));
        } else if (e.name == "content_block_stop") {
            if (!open) r.bad("stop of no block");
            open = false;
            if (!types.empty() && types.back() == "tool_use") r.calls.back().args = compact(json_args.back());
        } else if (e.name == "message_delta") {
            r.stop = d["delta"]["stop_reason"].as_string();
            r.input = d["usage"]["input_tokens"].as_int64();
            r.cached = d["usage"]["cache_read_input_tokens"].as_int64();
            r.output = d["usage"]["output_tokens"].as_int64();
        } else if (e.name != "message_stop" && e.name != "ping") {
            r.bad("event " + e.name);
        }
    }
    return r;
}

void responses_items(const json::Value& b, Reply& r) {
    for (const json::Value& it : b["output"].items()) {
        const std::string_view t = it["type"].as_string();
        if (t == "message") {
            for (const json::Value& p : it["content"].items()) r.content += p["text"].as_string();
        } else if (t == "reasoning") {
            for (const json::Value& p : it["content"].items()) r.reasoning += p["text"].as_string();
        } else if (t == "function_call") {
            if (!is_call_id(it["call_id"].as_string())) r.bad("call_id " + compact(it["call_id"]));
            r.calls.push_back({std::string(it["name"].as_string()), compact(it["arguments"].as_string())});
        } else {
            r.bad("item type " + std::string(t));
        }
    }
    r.stop = b["status"].as_string();
    if (b["status"].as_string() == "incomplete") r.stop += "/" + std::string(b["incomplete_details"]["reason"].as_string());
    r.input = b["usage"]["input_tokens"].as_int64();
    r.cached = b["usage"]["input_tokens_details"]["cached_tokens"].as_int64();
    r.output = b["usage"]["output_tokens"].as_int64();
    r.reasoning_tokens = b["usage"]["output_tokens_details"]["reasoning_tokens"].as_int64();
}

Reply from_responses(const json::Value& b) {
    Reply r;
    r.id = b["id"].as_string();
    if (!r.id.starts_with("resp_") || b["object"].as_string() != "response") r.bad("response head");
    responses_items(b, r);
    return r;
}

Reply from_responses_stream(std::string_view body) {
    const Typed t = parse_typed(body);
    Reply r;
    if (!t.well_formed || t.events.size() < 3) r.bad("event form");
    std::string content, reasoning;
    std::vector<std::string> args;
    for (size_t i = 0; i < t.events.size(); ++i) {
        const Event& e = t.events[i];
        J d(e.data);
        if (!d.ok || d["type"].as_string() != e.name) r.bad("event " + e.name + " data type");
        if (d["sequence_number"].as_int64() != static_cast<int64_t>(i)) r.bad("sequence number of " + e.name);
        if (i == 0 && e.name != "response.created") r.bad("first event " + e.name);
        if (e.name == "response.output_text.delta") content += d["delta"].as_string();
        else if (e.name == "response.reasoning_text.delta") reasoning += d["delta"].as_string();
        else if (e.name == "response.function_call_arguments.delta" && !args.empty()) args.back() += d["delta"].as_string();
        else if (e.name == "response.output_item.added" && d["item"]["type"].as_string() == "function_call") args.emplace_back();
        if (i + 1 == t.events.size()) {
            if (e.name != "response.completed" && e.name != "response.incomplete") r.bad("last event " + e.name);
            r.id = d["response"]["id"].as_string();
            responses_items(d["response"], r);
        }
    }
    // the deltas add up to the final response
    if (content != r.content || reasoning != r.reasoning || args.size() != r.calls.size()) r.bad("deltas differ from the final response");
    for (size_t c = 0; c < args.size() && c < r.calls.size(); ++c)
        if (compact(args[c]) != r.calls[c].args) r.bad("call arguments deltas");
    return r;
}

// ---- the captured chat requests in the other two shapes ----------------------------------------------------------

std::string anthropic_tool_choice(const json::Value& tc) {
    if (tc.is_string()) {
        const std::string_view s = tc.as_string();
        return s == "required" ? R"({"type": "any"})" : s == "none" ? R"({"type": "none"})" : R"({"type": "auto"})";
    }
    return R"({"type": "tool", "name": )" + q(tc["function"]["name"].as_string()) + "}";
}

std::string to_anthropic(const json::Value& b, bool stream) {
    std::string s = "{\"model\": " + dump(b["model"]) + ", \"max_tokens\": " + dump(b["max_tokens"]);
    if (b.find("temperature")) s += ", \"temperature\": " + dump(b["temperature"]);
    std::string msgs, system;
    bool tool_open = false;   // results of one turn go into one user message
    for (const json::Value& m : b["messages"].items()) {
        const std::string_view role = m["role"].as_string();
        if (role == "system") {
            system = m["content"].as_string();
            continue;
        }
        if (role == "tool") {
            const std::string block = R"({"type": "tool_result", "tool_use_id": )" + dump(m["tool_call_id"]) +
                                      ", \"content\": " + dump(m["content"]) + "}";
            if (tool_open) {
                msgs.insert(msgs.size() - 2, ", " + block);
            } else {
                msgs += std::string(msgs.empty() ? "" : ", ") + "{\"role\": \"user\", \"content\": [" + block + "]}";
                tool_open = true;
            }
            continue;
        }
        tool_open = false;
        if (!msgs.empty()) msgs += ", ";
        if (role == "assistant" && (m.find("tool_calls") || m.find("reasoning_content"))) {
            std::string blocks;
            auto add = [&](const std::string& x) { blocks += (blocks.empty() ? "" : ", ") + x; };
            if (!m["reasoning_content"].as_string().empty())
                add(R"({"type": "thinking", "thinking": )" + dump(m["reasoning_content"]) + R"(, "signature": ""})");
            if (!m["content"].as_string().empty()) add(R"({"type": "text", "text": )" + dump(m["content"]) + "}");
            for (const json::Value& tc : m["tool_calls"].items())
                add(R"({"type": "tool_use", "id": )" + dump(tc["id"]) + ", \"name\": " + dump(tc["function"]["name"]) +
                    ", \"input\": " + std::string(tc["function"]["arguments"].as_string()) + "}");
            msgs += "{\"role\": \"assistant\", \"content\": [" + blocks + "]}";
        } else {
            msgs += "{\"role\": " + q(role) + ", \"content\": " + dump(m["content"]) + "}";
        }
    }
    if (!system.empty()) s += ", \"system\": " + q(system);
    s += ", \"messages\": [" + msgs + "]";
    if (b["tools"].size() > 0) {
        s += ", \"tools\": [";
        for (size_t i = 0; i < b["tools"].size(); ++i) {
            const json::Value& fn = b["tools"][i]["function"];
            s += std::string(i ? ", " : "") + "{\"name\": " + dump(fn["name"]) + ", \"description\": " + dump(fn["description"]) +
                 ", \"input_schema\": " + dump(fn["parameters"]) + "}";
        }
        s += "]";
    }
    if (b.find("tool_choice")) s += ", \"tool_choice\": " + anthropic_tool_choice(b["tool_choice"]);
    const std::string_view effort = b["reasoning_effort"].as_string();
    if (effort == "off" || effort == "none") s += R"(, "thinking": {"type": "disabled"})";
    else if (!effort.empty()) s += R"(, "output_config": {"effort": )" + q(effort) + "}";
    if (stream) s += ", \"stream\": true";
    return s + "}";
}

std::string to_responses(const json::Value& b, bool stream) {
    std::string s = "{\"model\": " + dump(b["model"]) + ", \"max_output_tokens\": " + dump(b["max_tokens"]);
    if (b.find("temperature")) s += ", \"temperature\": " + dump(b["temperature"]);
    std::string items;
    auto add = [&](const std::string& x) { items += (items.empty() ? "" : ", ") + x; };
    for (const json::Value& m : b["messages"].items()) {
        const std::string_view role = m["role"].as_string();
        if (role == "tool") {
            add(R"({"type": "function_call_output", "call_id": )" + dump(m["tool_call_id"]) + ", \"output\": " + dump(m["content"]) + "}");
        } else if (role == "assistant") {
            if (!m["reasoning_content"].as_string().empty())
                add(R"({"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": )" +
                    dump(m["reasoning_content"]) + "}]}");
            if (!m["content"].as_string().empty())
                add(R"({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": )" + dump(m["content"]) + "}]}");
            for (const json::Value& tc : m["tool_calls"].items())
                add(R"({"type": "function_call", "call_id": )" + dump(tc["id"]) + ", \"name\": " + dump(tc["function"]["name"]) +
                    ", \"arguments\": " + dump(tc["function"]["arguments"]) + "}");
        } else {
            add("{\"type\": \"message\", \"role\": " + q(role) + ", \"content\": " + dump(m["content"]) + "}");
        }
    }
    s += ", \"input\": [" + items + "]";
    if (b["tools"].size() > 0) {
        s += ", \"tools\": [";
        for (size_t i = 0; i < b["tools"].size(); ++i) {
            const json::Value& fn = b["tools"][i]["function"];
            s += std::string(i ? ", " : "") + "{\"type\": \"function\", \"name\": " + dump(fn["name"]) +
                 ", \"description\": " + dump(fn["description"]) + ", \"parameters\": " + dump(fn["parameters"]) + "}";
        }
        s += "]";
    }
    if (const json::Value* tc = b.find("tool_choice"))
        s += ", \"tool_choice\": " + (tc->is_string() ? dump(*tc) : R"({"type": "function", "name": )" + q((*tc)["function"]["name"].as_string()) + "}");
    const std::string_view effort = b["reasoning_effort"].as_string();
    if (!effort.empty()) s += R"(, "reasoning": {"effort": )" + q(effort == "off" ? "none" : effort) + "}";
    if (stream) s += ", \"stream\": true";
    return s + "}";
}

std::string anthropic_stop(std::string_view finish) {
    return finish == "tool_calls" ? "tool_use" : finish == "length" ? "max_tokens" : "end_turn";
}

// ---- small helpers for the hand-made requests ---------------------------------------------------------------------

constexpr std::string_view kTools =
    R"("tools": [{"type": "function", "function": {"name": "read_file", "description": "Read a file.", "parameters": )"
    R"({"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}, {"type": "function", )"
    R"("function": {"name": "run_command", "description": "Run a command.", "parameters": {"type": "object", )"
    R"("properties": {"command": {"type": "string"}}, "required": ["command"]}}}])";

std::string chat_body(std::string_view user, std::string_view extra = {}) {
    std::string b = "{\"messages\": [{\"role\": \"user\", \"content\": " + q(user) + "}]";
    if (!extra.empty()) b += ", " + std::string(extra);
    return b + "}";
}

constexpr std::string_view kWrapText = "I have thought about this long enough; time to give my answer.";

}  // namespace

// The goldens through /v1/messages and /v1/responses, plain and streamed, and count_tokens.
void test_dialects(const text::Tokenizer& tok, const std::string& repo) {
    SectionClock clock("dialects");
    std::vector<Golden> goldens;
    if (!load_goldens(tok, repo, goldens)) return;
    FakeOptions fo;
    fo.decode_tok_s = 100000;
    fo.prompt_tok_s = 1e7;
    fo.tokens_per_round = 8;
    Rig rig(tok, fo);
    for (const Golden& g : goldens) rig.engine->script(g.prompt, g.reply, g.info);

    int sent = 0, counted = 0;
    for (const Golden& g : goldens) {
        const std::string& name = g.name;
        const json::Value& reqb = (*g.file)["request"]["body"];
        // What the chat route answers (golden.cpp checks it against Basalt's answer).
        Reply want;
        want.content = g.content;
        want.reasoning = g.reasoning;
        for (const Golden::Call& c : g.calls) want.calls.push_back({c.name, c.args});
        want.stop = g.finish;
        const auto prompt_n = static_cast<int64_t>(g.prompt.size());
        want.input = prompt_n;
        want.output = static_cast<int64_t>(g.reply.size());

        for (int family = 0; family < 2; ++family) {
            for (int stream = 0; stream < 2; ++stream) {
                const bool msgs = family == 0;
                const std::string body = msgs ? to_anthropic(reqb, stream) : to_responses(reqb, stream);
                const std::string label = name + (msgs ? " messages" : " responses") + (stream ? " stream" : "");
                const HttpResult res = rig.post(msgs ? "/v1/messages" : "/v1/responses", body);
                ++sent;
                if (!expect(res.status == 200, "%s: HTTP %d %s", label.c_str(), res.status, res.body.substr(0, 300).c_str())) continue;
                Reply got;
                if (stream) {
                    expect(res.header("content-type") == "text/event-stream", "%s: content type", label.c_str());
                    got = msgs ? from_anthropic_stream(res.body) : from_responses_stream(res.body);
                } else {
                    J b(res.body);
                    if (!expect(b.ok, "%s: not JSON", label.c_str())) continue;
                    got = msgs ? from_anthropic(b.root()) : from_responses(b.root());
                }
                expect(got.ok, "%s: form: %s", label.c_str(), got.why.c_str());
                expect(res.header("x-request-id") == got.id, "%s: X-Request-Id %s, id %s", label.c_str(),
                       res.header("x-request-id").c_str(), got.id.c_str());
                expect(got.content == want.content, "%s: content '%s', expected '%s'", label.c_str(),
                       got.content.substr(0, 80).c_str(), want.content.substr(0, 80).c_str());
                expect(got.reasoning == want.reasoning, "%s: reasoning '%s', expected '%s'", label.c_str(),
                       got.reasoning.substr(0, 80).c_str(), want.reasoning.substr(0, 80).c_str());
                bool calls = got.calls.size() == want.calls.size();
                for (size_t c = 0; calls && c < got.calls.size(); ++c)
                    calls = got.calls[c].name == want.calls[c].name && got.calls[c].args == want.calls[c].args;
                expect(calls, "%s: %zu calls (%s %s), expected %zu (%s %s)", label.c_str(), got.calls.size(),
                       got.calls.empty() ? "" : got.calls[0].name.c_str(), got.calls.empty() ? "" : got.calls[0].args.c_str(),
                       want.calls.size(), want.calls.empty() ? "" : want.calls[0].name.c_str(),
                       want.calls.empty() ? "" : want.calls[0].args.c_str());
                const std::string stop = msgs ? anthropic_stop(want.stop)
                                              : want.stop == "length" ? "incomplete/max_output_tokens" : "completed";
                expect(got.stop == stop, "%s: stop %s, expected %s", label.c_str(), got.stop.c_str(), stop.c_str());
                // the same prompt: the input tokens (Anthropic counts the cached ones apart)
                const int64_t input = msgs ? got.input + got.cached : got.input;
                expect(input == prompt_n, "%s: input tokens %lld, the chat prompt's %lld", label.c_str(),
                       static_cast<long long>(input), static_cast<long long>(prompt_n));
                expect(got.output == want.output, "%s: output tokens %lld, expected %lld", label.c_str(),
                       static_cast<long long>(got.output), static_cast<long long>(want.output));
            }
        }
        // count_tokens: the prompt of the Messages request, without generating
        const HttpResult ct = rig.post("/v1/messages/count_tokens", to_anthropic(reqb, false));
        J c(ct.body);
        ++counted;
        expect(ct.status == 200 && c.ok && keys(c.root()) == std::vector<std::string>{"input_tokens"} &&
                   c["input_tokens"].as_int64() == prompt_n,
               "%s: count_tokens %d %s, prompt ids %lld", name.c_str(), ct.status, ct.body.c_str(), static_cast<long long>(prompt_n));
    }
    // The monitor records which route served a request.
    const HttpResult list = rig.get("/api/monitor");
    J l(list.body);
    expect(l.ok && l["requests"][0]["path"].as_string() == "/v1/responses", "dialects: monitor path %s",
           dump(l["requests"][0]["path"]).c_str());
    const FakeEngine::Counters n = rig.engine->counters();
    expect(n.submitted == static_cast<uint64_t>(sent), "dialects: engine saw %llu requests, %d sent (count_tokens never reaches it)",
           static_cast<unsigned long long>(n.submitted), sent);
    clock.report(std::to_string(goldens.size()) + " goldens as Messages and Responses, plain and streamed (" +
                 std::to_string(sent) + " requests), " + std::to_string(counted) + " count_tokens");
}

// The Messages and Responses specifics beyond the goldens: refusals, aliases, stop sequences, stateless ids.
void test_dialect_details(const text::Tokenizer& tok) {
    SectionClock clock("dialect details");
    FakeOptions fo;
    fo.decode_tok_s = 50000;
    Rig rig(tok, fo);
    const std::string user = R"("messages": [{"role": "user", "content": "hi fake:tokens=12"}])";

    // Anthropic: system blocks, stop_sequences (more than OpenAI's four), the /v1/v1 alias
    HttpResult r = rig.post("/v1/v1/messages", "{\"max_tokens\": 64, \"system\": [{\"type\": \"text\", \"text\": \"be brief\"}], "
                                               "\"thinking\": {\"type\": \"disabled\"}, " + user + "}");
    J b(r.body);
    expect(r.status == 200 && b["content"][0]["type"].as_string() == "text" &&
               b["content"][0]["text"].as_string().starts_with("Fake reply") && b["stop_reason"].as_string() == "end_turn" &&
               b["stop_sequence"].is_null() && b["model"].as_string() == "mistral-5-nano",
           "messages alias: %d %s", r.status, r.body.substr(0, 300).c_str());
    r = rig.post("/v1/messages", "{\"max_tokens\": 64, \"stop_sequences\": [\"xq1\", \"xq2\", \"xq3\", \"xq4\", \"prompt\"], "
                                 "\"thinking\": {\"type\": \"disabled\"}, " + user + "}");
    b.parse(r.body);
    expect(r.status == 200 && b["stop_reason"].as_string() == "stop_sequence" && b["stop_sequence"].as_string() == "prompt" &&
               b["content"][0]["text"].as_string() == "Fake reply to a ",
           "messages stop_sequences: %d %s", r.status, r.body.substr(0, 300).c_str());
    r = rig.post("/v1/messages", "{\"max_tokens\": 5, \"thinking\": {\"type\": \"disabled\"}, " + user + "}");
    b.parse(r.body);
    expect(r.status == 200 && b["stop_reason"].as_string() == "max_tokens" && b["usage"]["output_tokens"].as_int64() == 5,
           "messages max_tokens: %s", r.body.substr(0, 300).c_str());
    r = rig.post("/v1/messages", R"({"max_tokens": 5, "messages": []})");
    b.parse(r.body);
    expect(r.status == 400 && b["error"]["type"].as_string() == "invalid_request_error", "messages empty: %d %s", r.status,
           r.body.c_str());
    r = rig.post("/v1/messages", "{\"model\": \"  \", " + user + "}");
    b.parse(r.body);
    expect(r.status == 404 && b["type"].as_string() == "error" && b["error"]["type"].as_string() == "not_found_error",
           "messages blank model: %d %s", r.status, r.body.c_str());
    r = rig.get("/v1/messages");
    expect(r.status == 405 && r.header("allow") == "POST", "messages GET: %d", r.status);
    r = rig.post("/v1/messages/count_tokens", "{" + user + R"(, "tools": [{"name": "read_file", "input_schema": {"type": "object", )"
                                                           R"("properties": {"path": {"type": "string"}}}}]})");
    J c(r.body);
    expect(r.status == 200 && c["input_tokens"].as_int64() > 50, "count_tokens with tools: %s", r.body.c_str());

    // Responses: instructions, string input, refusals of stored state, json formats, the stored-response routes
    r = rig.post("/v1/responses", R"({"instructions": "be brief", "input": "hi fake:tokens=12", "reasoning": {"effort": "none"}})");
    b.parse(r.body);
    expect(r.status == 200 && b["status"].as_string() == "completed" && b["output"].size() == 1 &&
               b["output"][0]["type"].as_string() == "message" &&
               b["output"][0]["content"][0]["text"].as_string().starts_with("Fake reply") &&
               b["instructions"].as_string() == "be brief" && b["store"].is_bool() && !b["store"].as_bool(),
           "responses plain: %d %s", r.status, r.body.substr(0, 400).c_str());
    for (const char* field : {R"("previous_response_id": "resp_1")", R"("conversation": "conv_1")", R"("background": true)"}) {
        r = rig.post("/v1/responses", std::string("{\"input\": \"hi\", ") + field + "}");
        b.parse(r.body);
        expect(r.status == 400 && b["error"]["type"].as_string() == "invalid_request_error" && !b["error"]["param"].is_null(),
               "responses refuses %s: %d %s", field, r.status, r.body.c_str());
    }
    // JSON output formats: the Mistral encoder writes them into [MODEL_SETTINGS] as "json_schema" (json_object as
    // object-or-array); the Responses form becomes chat's
    auto last_prompt = [&] {
        const auto seen = rig.engine->seen();
        std::string text;
        if (!seen.empty()) tok.decode(seen.back().ids, text);
        return text;
    };
    r = rig.post("/v1/responses", R"({"input": "hi fake:tokens=2", "reasoning": {"effort": "none"}, "text": {"format": {"type": "json_object"}}})");
    expect(r.status == 200 && last_prompt().find(R"("json_schema": {"anyOf")") != std::string::npos, "responses json_object format: %d %s",
           r.status, r.body.substr(0, 300).c_str());
    r = rig.post("/v1/responses", R"({"input": "hi fake:tokens=2", "reasoning": {"effort": "none"}, "text": {"format": )"
                                  R"({"type": "json_schema", "name": "pick", "schema": {"type": "object", "properties": {"zq_color": {"type": "string"}}}}}})");
    expect(r.status == 200 && last_prompt().find("json_schema") != std::string::npos &&
               last_prompt().find("zq_color") != std::string::npos,
           "responses json_schema format: %d %s", r.status, r.body.substr(0, 300).c_str());
    r = rig.post("/v1/responses", R"({"input": "hi", "text": {"format": {"type": "json_schema", "schema": 5}}})");
    b.parse(r.body);
    expect(r.status == 400 && b["error"]["message"].as_string().starts_with("text.format.schema"), "responses json_schema without schema: %d %s",
           r.status, r.body.c_str());
    r = rig.post("/v1/responses", R"({"input": "hi", "text": {"format": {"type": "grammar"}}})");
    b.parse(r.body);
    expect(r.status == 400 && b["error"]["param"].as_string().starts_with("text.format"), "responses unknown format: %d %s", r.status,
           r.body.c_str());
    r = rig.post("/v1/chat/completions", chat_body("hi fake:tokens=2", R"("reasoning_effort": "off", "response_format": {"type": "json_object"})"));
    expect(r.status == 200 && last_prompt().find(R"("json_schema": {"anyOf")") != std::string::npos, "chat json response_format: %d %s", r.status,
           r.body.substr(0, 300).c_str());
    r = rig.get("/v1/responses/resp_abc");
    b.parse(r.body);
    expect(r.status == 404 && b["error"]["code"].as_string() == "not_found", "responses GET id: %d %s", r.status, r.body.c_str());
    r = rig.post("/v1/responses/resp_abc/cancel", "{}");
    expect(r.status == 404, "responses cancel: %d", r.status);
    r = rig.post("/v1/responses", R"({"input": "hi fake:tokens=4", "max_output_tokens": 3, "reasoning": {"effort": "none"}})");
    b.parse(r.body);
    expect(r.status == 200 && b["status"].as_string() == "incomplete" &&
               b["incomplete_details"]["reason"].as_string() == "max_output_tokens" && b["usage"]["output_tokens"].as_int64() == 3,
           "responses incomplete: %s", r.body.substr(0, 400).c_str());
    // a reasoning item the server encrypted comes back as reasoning of the earlier turn
    r = rig.post("/v1/responses", R"({"input": "hi fake:tokens=4 fake:think=6", "include": ["reasoning.encrypted_content"]})");
    b.parse(r.body);
    std::string enc;
    for (const json::Value& it : b["output"].items())
        if (it["type"].as_string() == "reasoning") enc = it["encrypted_content"].as_string();
    expect(r.status == 200 && enc.starts_with("basalt.r1:"), "responses encrypted reasoning: %s", r.body.substr(0, 400).c_str());
    r = rig.post("/v1/responses", R"({"input": [{"type": "message", "role": "user", "content": "hi"}, {"type": "reasoning", )"
                                  R"("summary": [], "encrypted_content": )" + q(enc) +
                                      R"(}, {"type": "message", "role": "assistant", "content": "ok"}, )"
                                      R"({"type": "message", "role": "user", "content": "again fake:tokens=4"}]})");
    expect(r.status == 200, "responses with encrypted reasoning back: %d %s", r.status, r.body.substr(0, 300).c_str());
    // /slots names the family of a running request
    {
        Stream s;
        rig.engine->set_speed(200, 1e7);
        s.open(rig.port, "POST", "/v1/messages", "{\"max_tokens\": 400, \"stream\": true, \"thinking\": {\"type\": \"disabled\"}, "
                                                 "\"messages\": [{\"role\": \"user\", \"content\": \"slow fake:tokens=300\"}]}");
        // The stream's head is written right after the submit, the engine takes the request into a slot on its next
        // round: a look at /slots just after the head can come first (seen on a fast loopback), so look for up to 1 s.
        s.pump(300);
        J sl;
        bool found = false;
        for (const double until = now_ms() + 1000; !found;) {
            sl.parse(rig.get("/slots").body);
            for (const json::Value& row : sl.root().items()) found = found || row["api"].as_string() == "anthropic";
            if (found || now_ms() > until) break;
            s.pump(10);
        }
        expect(found, "slots api anthropic: %s", sl.text.substr(0, 300).c_str());
        s.reset();
        rig.engine->set_speed(50000, 6500);
    }
    clock.report("Messages and Responses: refusals, aliases, stop sequences, stateless ids, encrypted reasoning, /slots");
}

// Basalt's stable tool order: the same tools in another order give the same prompt.
void test_tool_order(const text::Tokenizer& tok) {
    SectionClock clock("tool order");
    FakeOptions fo;
    fo.decode_tok_s = 50000;
    Rig rig(tok, fo);
    auto tool = [](std::string_view name) {
        return R"({"type": "function", "function": {"name": ")" + std::string(name) +
               R"(", "description": "d", "parameters": {"type": "object", "properties": {}}}})";
    };
    auto tools = [&](std::initializer_list<std::string_view> names) {
        std::string s = "\"tools\": [";
        bool first = true;
        for (std::string_view n : names) {
            s += (first ? "" : ", ") + tool(n);
            first = false;
        }
        return s + "]";
    };
    auto prompt = [&](const std::string& t) {
        return std::string(J(rig.post("/apply-template", chat_body("hi", t)).body)["prompt"].as_string());
    };
    auto order = [&](const std::string& text) {
        std::string s;
        for (size_t at = text.find("\"name\": \""); at != std::string::npos; at = text.find("\"name\": \"", at + 1)) {
            const size_t e = text.find('"', at + 9);
            s += (s.empty() ? "" : ",") + text.substr(at + 9, e - at - 9);
        }
        return s;
    };
    const std::string abc = prompt(tools({"alpha", "beta", "gamma"}));
    expect(order(abc) == "alpha,beta,gamma", "tool order: first as sent: %s", order(abc).c_str());
    expect(prompt(tools({"gamma", "alpha", "beta"})) == abc, "tool order: shuffled tools give the remembered order");
    expect(order(prompt(tools({"delta", "beta", "alpha"}))) == "alpha,beta,delta",
           "tool order: known names first in their order, new ones as sent");
    expect(order(prompt(tools({"x", "y"}))) == "x,y", "tool order: an unknown set as sent");
    expect(order(prompt(tools({"y", "x"}))) == "x,y", "tool order: then remembered");
    // through the generating route: the prompt (so its token count) is the remembered one
    HttpResult a = rig.post("/v1/chat/completions", chat_body("hi fake:nocall fake:tokens=3", tools({"alpha", "beta", "gamma"}) + R"(, "reasoning_effort": "off")"));
    HttpResult b = rig.post("/v1/chat/completions", chat_body("hi fake:nocall fake:tokens=3", tools({"beta", "gamma", "alpha"}) + R"(, "reasoning_effort": "off")"));
    J ja(a.body), jb(b.body);
    expect(a.status == 200 && b.status == 200 &&
               ja["usage"]["prompt_tokens"].as_int64() == jb["usage"]["prompt_tokens"].as_int64() &&
               jb["usage"]["prompt_tokens_details"]["cached_tokens"].as_int64() + 1 == jb["usage"]["prompt_tokens"].as_int64(),
           "tool order: the shuffled request reuses the whole cached prompt (%s / %s)", dump(ja["usage"]).c_str(),
           dump(jb["usage"]).c_str());
    J mon(rig.get("/api/monitor?id=" + std::string(J(rig.get("/api/monitor").body)["requests"][0]["id"].as_string())).body);
    std::string names;
    for (const json::Value& t : mon["tools"].items()) names += (names.empty() ? "" : ",") + std::string(t["name"].as_string());
    expect(names == "alpha,beta,gamma", "tool order: monitor shows %s", names.c_str());
    clock.report("remembered orders, apply-template and the chat route");
}

// cache_salt (2026-12-17): requests with different salts never share cached prompt cells, unsalted ones still do; the
// field reaches the engine from every family; a salt that is not a string is a 400.
void test_cache_salt(const text::Tokenizer& tok) {
    SectionClock clock("cache salt");
    FakeOptions fo;
    fo.decode_tok_s = 100000;
    fo.prompt_tok_s = 1e7;
    Rig rig(tok, fo);
    const std::string user = "tell me about salt fake:nocall fake:tokens=3";
    struct Got {
        int status = 0;
        int64_t input = -1, cached = -1;
        std::string salt;   // what the engine was handed
    };
    auto chat = [&](std::string_view extra) {
        std::string x = R"("reasoning_effort": "off")";
        if (!extra.empty()) x += ", " + std::string(extra);
        const HttpResult r = rig.post("/v1/chat/completions", chat_body(user, x));
        J b(r.body);
        Got g{r.status, b["usage"]["prompt_tokens"].as_int64(), b["usage"]["prompt_tokens_details"]["cached_tokens"].as_int64(), {}};
        const auto seen = rig.engine->seen();
        if (!seen.empty()) g.salt = seen.back().cache_salt;
        return g;
    };
    const Got a0 = chat({});
    const Got a1 = chat({});
    expect(a0.status == 200 && a1.status == 200 && a1.cached == a1.input - 1 && a1.salt.empty(),
           "salt: unsalted repeat hits the cache (cached %lld of %lld)", static_cast<long long>(a1.cached),
           static_cast<long long>(a1.input));
    const Got s1 = chat(R"("cache_salt": "s1")");
    expect(s1.status == 200 && s1.cached == 0 && s1.salt == "s1", "salt: salted request misses the unsalted cells (cached %lld, salt '%s')",
           static_cast<long long>(s1.cached), s1.salt.c_str());
    const Got s1b = chat(R"("cache_salt": "s1")");
    expect(s1b.status == 200 && s1b.cached == s1b.input - 1, "salt: the same salt hits (cached %lld of %lld)",
           static_cast<long long>(s1b.cached), static_cast<long long>(s1b.input));
    const Got s2 = chat(R"("cache_salt": "s2")");
    expect(s2.status == 200 && s2.cached == 0, "salt: another salt misses (cached %lld)", static_cast<long long>(s2.cached));
    const Got a2 = chat(R"("cache_salt": "")");
    expect(a2.status == 200 && a2.cached == a2.input - 1 && a2.salt.empty(),
           "salt: an empty salt is no salt and still hits the unsalted cells (cached %lld)", static_cast<long long>(a2.cached));
    const Got a3 = chat(R"("cache_salt": null)");
    expect(a3.status == 200 && a3.cached == a3.input - 1, "salt: null is no salt (cached %lld)", static_cast<long long>(a3.cached));
    // a random salt per request: every read cold (the benchmark's use)
    for (int i = 0; i < 3; ++i) {
        const Got g = chat("\"cache_salt\": \"cold-" + std::to_string(i) + "\"");
        expect(g.status == 200 && g.cached == 0, "salt: cold read %d (cached %lld)", i, static_cast<long long>(g.cached));
    }
    // /metrics engine.cache (2026-12-20): the 10 chat requests so far, 4 of them hits, and the tokens they reused (the
    // fake publishes its status after a round: a poll may come before the last request's)
    {
        const int64_t reused = a1.cached + s1b.cached + a2.cached + a3.cached;
        J m(rig.get("/metrics").body);
        for (const double t = now_ms(); m["engine"]["cache"]["lookups"].as_int64() < 10 && now_ms() - t < 2000;)
            m.parse(rig.get("/metrics").body);
        const json::Value& c = m["engine"]["cache"];
        expect(c["lookups"].as_int64() == 10 && c["hits"].as_int64() == 4 && c["tokens_reused"].as_int64() == reused &&
                   c["conversations"].as_int64() >= 1 && c["conversations"].as_int64() <= 16 && c["evictions"].as_int64() == 0 &&
                   c.find("snapshots_used") && c.find("snapshots") && c.find("host_restores") && c.find("forks") &&
                   c.find("takeovers") && c.find("evictions_snapshots") && c.find("evictions_pages") &&
                   c.find("evictions_branched") && c.find("snapshots_thinned") && c.find("snapshots_dropped"),
               "cache stats in /metrics: %s (reused %lld)", dump(c).c_str(), static_cast<long long>(reused));
    }
    // Anthropic and Responses carry it to the engine as well
    const std::string mbody = "{\"max_tokens\": 16, \"thinking\": {\"type\": \"disabled\"}, \"cache_salt\": \"m1\", "
                              "\"messages\": [{\"role\": \"user\", \"content\": " + q(user) + "}]}";
    HttpResult r = rig.post("/v1/messages", mbody);
    J b(r.body);
    expect(r.status == 200 && b["usage"]["cache_read_input_tokens"].as_int64() == 0 && rig.engine->seen().back().cache_salt == "m1",
           "salt: messages, first with salt m1 is cold (%d %s)", r.status, dump(b["usage"]).c_str());
    r = rig.post("/v1/messages", mbody);
    b.parse(r.body);
    expect(r.status == 200 && b["usage"]["cache_read_input_tokens"].as_int64() > 0, "salt: messages, again with m1 hits (%s)",
           dump(b["usage"]).c_str());
    const std::string rbody = "{\"input\": " + q(user) + ", \"reasoning\": {\"effort\": \"none\"}, \"cache_salt\": \"r1\"}";
    r = rig.post("/v1/responses", rbody);
    b.parse(r.body);
    expect(r.status == 200 && b["usage"]["input_tokens_details"]["cached_tokens"].as_int64() == 0 &&
               rig.engine->seen().back().cache_salt == "r1",
           "salt: responses, first with salt r1 is cold (%d %s)", r.status, dump(b["usage"]).c_str());
    r = rig.post("/v1/responses", rbody);
    b.parse(r.body);
    expect(r.status == 200 && b["usage"]["input_tokens_details"]["cached_tokens"].as_int64() > 0,
           "salt: responses, again with r1 hits (%s)", dump(b["usage"]).c_str());
    r = rig.post("/v1/completions", R"({"prompt": "salted raw text", "max_tokens": 4, "cache_salt": "c1"})");
    expect(r.status == 200 && rig.engine->seen().back().cache_salt == "c1", "salt: completions hands it over (%d)", r.status);
    // only strings
    r = rig.post("/v1/chat/completions", chat_body(user, R"("cache_salt": 5)"));
    b.parse(r.body);
    expect(r.status == 400 && b["error"]["message"].as_string().starts_with("cache_salt"), "salt: a number is refused (%d %s)", r.status,
           r.body.c_str());
    clock.report("chat, messages, responses, completions; same salt hits, other salts and unsalted never share");
}

// cache_prompt (llama.cpp's field, 2026-12-20): false reads the prompt cold and leaves nothing in the cache, so a
// following ordinary request does not match it; true or missing caches as always; every family hands it over; a value
// that is not a boolean is a 400.
void test_cache_prompt(const text::Tokenizer& tok) {
    SectionClock clock("cache_prompt");
    FakeOptions fo;
    fo.decode_tok_s = 100000;
    fo.prompt_tok_s = 1e7;
    Rig rig(tok, fo);
    struct Got {
        int status = 0;
        int64_t input = -1, cached = -1;
        bool cache = true;   // what the engine was handed
    };
    auto chat = [&](std::string_view user, std::string_view extra) {
        std::string x = R"("reasoning_effort": "off")";
        if (!extra.empty()) x += ", " + std::string(extra);
        const HttpResult r = rig.post("/v1/chat/completions", chat_body(user, x));
        J b(r.body);
        Got g{r.status, b["usage"]["prompt_tokens"].as_int64(), b["usage"]["prompt_tokens_details"]["cached_tokens"].as_int64(), true};
        const auto seen = rig.engine->seen();
        if (!seen.empty()) g.cache = seen.back().cache_prompt;
        return g;
    };
    const auto ll = [](int64_t v) { return static_cast<long long>(v); };
    // a conversation in the cache, then the same prompt with cache_prompt false: read cold
    const std::string u1 = "tell me about cold reads fake:nocall fake:tokens=3";
    const Got a0 = chat(u1, {});
    const Got a1 = chat(u1, R"("cache_prompt": true)");
    expect(a0.status == 200 && a1.status == 200 && a1.cached == a1.input - 1 && a1.cache,
           "cache_prompt true: a repeat hits the cache (cached %lld of %lld)", ll(a1.cached), ll(a1.input));
    const Got n1 = chat(u1, R"("cache_prompt": false)");
    expect(n1.status == 200 && n1.cached == 0 && !n1.cache, "cache_prompt false: the cached prompt is read cold (cached %lld)",
           ll(n1.cached));
    const Got a2 = chat(u1, R"("cache_prompt": null)");
    expect(a2.status == 200 && a2.cached == a2.input - 1 && a2.cache,
           "cache_prompt null (missing): the cached conversation is still there (cached %lld)", ll(a2.cached));
    // a new prompt sent first with cache_prompt false: nothing of it is kept (under a salt of its own, so the chat
    // template's opening it shares with the requests above cannot match)
    const std::string u2 = "a prompt the cache has never seen fake:nocall fake:tokens=3";
    const Got n2 = chat(u2, R"("cache_salt": "u2", "cache_prompt": false)");
    const Got n3 = chat(u2, R"("cache_salt": "u2", "cache_prompt": false)");
    expect(n2.status == 200 && n2.cached == 0 && n3.status == 200 && n3.cached == 0,
           "cache_prompt false twice on a new prompt: both cold (cached %lld, %lld)", ll(n2.cached), ll(n3.cached));
    const Got b1 = chat(u2, R"("cache_salt": "u2")");
    expect(b1.status == 200 && b1.cached == 0, "an ordinary request after them: nothing was kept (cached %lld)", ll(b1.cached));
    const Got b2 = chat(u2, R"("cache_salt": "u2")");
    expect(b2.status == 200 && b2.cached == b2.input - 1, "and its repeat hits (cached %lld of %lld)", ll(b2.cached), ll(b2.input));
    // with a salt that has a cached conversation: still cold
    const Got s1 = chat(u2, R"("cache_salt": "u2", "cache_prompt": false)");
    const Got s2 = chat(u2, R"("cache_salt": "x", "cache_prompt": false)");
    const Got s3 = chat(u2, R"("cache_salt": "x")");
    expect(s1.status == 200 && s1.cached == 0 && s2.status == 200 && s2.cached == 0 && s3.status == 200 && s3.cached == 0,
           "cache_prompt false with a salt: cold beside the salt's cached conversation, and another salt's next request "
           "finds nothing (cached %lld, %lld, %lld)", ll(s1.cached), ll(s2.cached), ll(s3.cached));
    // the other families hand it over
    const std::string user = "families and cold reads fake:nocall fake:tokens=3";
    const std::string mbody = "{\"max_tokens\": 16, \"thinking\": {\"type\": \"disabled\"}, \"cache_prompt\": false, "
                              "\"messages\": [{\"role\": \"user\", \"content\": " + q(user) + "}]}";
    HttpResult r = rig.post("/v1/messages", mbody);
    r = rig.post("/v1/messages", mbody);
    J b(r.body);
    expect(r.status == 200 && b["usage"]["cache_read_input_tokens"].as_int64() == 0 && !rig.engine->seen().back().cache_prompt,
           "messages: cache_prompt false, sent twice, the second is cold too (%d %s)", r.status, dump(b["usage"]).c_str());
    const std::string rbody = "{\"input\": " + q(user) + ", \"reasoning\": {\"effort\": \"none\"}, \"cache_prompt\": false}";
    r = rig.post("/v1/responses", rbody);
    r = rig.post("/v1/responses", rbody);
    b.parse(r.body);
    expect(r.status == 200 && b["usage"]["input_tokens_details"]["cached_tokens"].as_int64() == 0 &&
               !rig.engine->seen().back().cache_prompt,
           "responses: cache_prompt false, sent twice, the second is cold too (%d %s)", r.status, dump(b["usage"]).c_str());
    r = rig.post("/v1/completions", R"({"prompt": "cold raw text", "max_tokens": 4, "cache_prompt": false})");
    expect(r.status == 200 && !rig.engine->seen().back().cache_prompt, "completions hands it over (%d)", r.status);
    // only booleans
    for (const char* bad : {R"("cache_prompt": 0)", R"("cache_prompt": "false")", R"("cache_prompt": [])"}) {
        r = rig.post("/v1/chat/completions", chat_body(u1, bad));
        b.parse(r.body);
        expect(r.status == 400 && b["error"]["message"].as_string().starts_with("cache_prompt"), "%s is refused (%d %s)", bad, r.status,
               r.body.c_str());
    }
    r = rig.post("/v1/messages", "{\"max_tokens\": 8, \"cache_prompt\": 1, \"messages\": [{\"role\": \"user\", \"content\": "
                                     "\"hi\"}]}");
    expect(r.status == 400, "messages: cache_prompt 1 is refused (%d %s)", r.status, r.body.substr(0, 200).c_str());
    clock.report("false reads cold and keeps nothing, true/missing cache, all families, non-booleans refused");
}

// Cache divergence (lever 47, 2026-12-20): a client that sends the conversation back as the model wrote it resumes at
// the ideal point and counts nothing; one that changed an earlier assistant turn counts one divergence at the first
// changed token; a retry and another conversation that shares only the opening count nothing; /metrics shows it.
void test_cache_divergence(const text::Tokenizer& tok) {
    SectionClock clock("cache divergence");
    FakeOptions fo;
    fo.decode_tok_s = 100000;
    fo.prompt_tok_s = 1e7;
    Rig rig(tok, fo);
    const auto ll = [](int64_t v) { return static_cast<long long>(v); };
    struct Got {
        int status = 0;
        int64_t input = -1, cached = -1, output = -1;
        std::string text;
    };
    auto chat = [&](const std::string& messages) {
        const HttpResult r = rig.post("/v1/chat/completions", "{\"messages\": " + messages +
                                                                  ", \"reasoning_effort\": \"off\", \"cache_salt\": \"dv\"}");
        J b(r.body);
        return Got{r.status, b["usage"]["prompt_tokens"].as_int64(), b["usage"]["prompt_tokens_details"]["cached_tokens"].as_int64(),
                   b["usage"]["completion_tokens"].as_int64(), std::string(b["choices"][0]["message"]["content"].as_string())};
    };
    // the fake publishes its status after a round: wait until the lookups of all requests so far are in
    auto cache = [&](int64_t lookups) {
        J m(rig.get("/metrics").body);
        for (const double t = now_ms(); m["engine"]["cache"]["lookups"].as_int64() < lookups && now_ms() - t < 2000;)
            m.parse(rig.get("/metrics").body);
        return m;
    };
    // the prompt's ids as the server renders them (apply-template, then tokenize with the special tokens)
    auto ids = [&](const std::string& messages) {
        J t(rig.post("/apply-template", "{\"messages\": " + messages + ", \"reasoning_effort\": \"off\"}").body);
        J k(rig.post("/tokenize", "{\"content\": " + q(t["prompt"].as_string()) + "}").body);
        std::vector<int64_t> v;
        for (const json::Value& x : k["tokens"].items()) v.push_back(x.as_int64());
        return v;
    };
    const auto user = [](std::string_view text) { return "{\"role\": \"user\", \"content\": " + q(text) + "}"; };
    const auto assistant = [](std::string_view text) { return "{\"role\": \"assistant\", \"content\": " + q(text) + "}"; };
    const std::string u1 = user("first question about divergence fake:nocall fake:tokens=5");
    const std::string u2 = user("second question fake:nocall fake:tokens=5");
    const std::string u3 = user("third question fake:nocall fake:tokens=5");

    const Got g1 = chat("[" + u1 + "]");
    const std::string m2 = "[" + u1 + ", " + assistant(g1.text) + ", " + u2 + "]";
    const Got g2 = chat(m2);
    {
        const J m = cache(2);
        const json::Value& c = m["engine"]["cache"];
        expect(g1.status == 200 && g2.status == 200 && g2.cached == g1.input + g1.output - 1 && c["divergences"].as_int64() == 0 &&
                   c["divergence_tokens_lost"].as_int64() == 0 && c["divergence_last_at"].as_int64() == -1 &&
                   c["divergence_last_ideal"].as_int64() == -1,
               "divergence: the reply sent back as written resumes at the ideal point (cached %lld = %lld + %lld - 1), nothing "
               "counted: %s",
               ll(g2.cached), ll(g1.input), ll(g1.output), dump(c).c_str());
    }
    // a retry of the same prompt: a prefix of the cached conversation, no divergence
    const Got r2 = chat(m2);
    expect(r2.status == 200 && cache(3)["engine"]["cache"]["divergences"].as_int64() == 0, "divergence: a retry counts none");
    // the client changed the first assistant turn: the match stops at its first token
    const std::string m3 = "[" + u1 + ", " + assistant("EDITED " + g1.text) + ", " + u2 + ", " + assistant(g2.text) + ", " + u3 + "]";
    const std::vector<int64_t> p2 = ids(m2), p3 = ids(m3);
    size_t want = 0;
    while (want < p2.size() && want < p3.size() && p2[want] == p3[want]) ++want;
    const Got g3 = chat(m3);
    {
        const J m = cache(4);
        const json::Value& c = m["engine"]["cache"];
        expect(g3.status == 200 && static_cast<int64_t>(p2.size()) == g2.input && static_cast<int64_t>(p3.size()) == g3.input &&
                   c["divergences"].as_int64() == 1 && c["divergence_last_at"].as_int64() == static_cast<int64_t>(want) &&
                   c["divergence_last_ideal"].as_int64() == g2.input + g2.output - 1 && g3.cached == static_cast<int64_t>(want) &&
                   c["divergence_tokens_lost"].as_int64() > g2.output,
               "divergence: an edited earlier assistant turn counts one at token %zu (prompts %zu / %zu ids, ideal %lld, cached "
               "%lld): %s",
               want, p2.size(), p3.size(), ll(g2.input + g2.output - 1), ll(g3.cached), dump(c).c_str());
    }
    // another conversation with the same opening (system turn shared, the user turn new): not a divergence
    const Got g4 = chat("[" + user("an unrelated conversation fake:nocall fake:tokens=5") + "]");
    {
        const J m = cache(5);
        const json::Value& c = m["engine"]["cache"];
        expect(g4.status == 200 && g4.cached > 0 && c["divergences"].as_int64() == 1,
               "divergence: another conversation sharing the opening counts none (cached %lld): %s", ll(g4.cached), dump(c).c_str());
    }
    // The wrap-up after a "." (2026-12-21, found on the real model): the thinking budget ends right after the fake's
    // "engine." and the wrap-up (chat::kWrapUpText, "\n\n...") follows, written by the engine (ThinkControl, as the Nano
    // engine does) or by the server in a second pass. Sent back unchanged as reasoning_content, the reply must render
    // to the ids the model saw ("." then "\n\n", not ".\n\n" as one id) and resume at the ideal point. The divergence
    // count is checked with ThinkControl only: in the server's own passes the engine has decoded past the cut, and
    // the next pass leaves those ids (counted as divergences "in its last reply").
    for (const bool ctl : {true, false}) {
        FakeOptions wo = fo;
        wo.think_control = ctl;
        Rig wr(tok, wo);
        std::vector<int32_t> para;
        tok.encode("This is a deterministic reply from the fake engine.", para);   // the fake's thinking (cycle_ids)
        const int32_t dot = para.empty() ? -1 : para.back();
        const std::string u = user("wrap-up question fake:nocall fake:tokens=5 fake:think=40");
        const std::string body = ", \"reasoning_effort\": \"high\", \"thinking_budget_tokens\": " + std::to_string(para.size()) +
                                 ", \"cache_salt\": \"wr\"}";
        const HttpResult w1 = wr.post("/v1/chat/completions", "{\"messages\": [" + u + "]" + body);
        J wb1(w1.body);
        const std::string reasoning(wb1["choices"][0]["message"]["reasoning_content"].as_string());
        const std::string content(wb1["choices"][0]["message"]["content"].as_string());
        const int64_t in1 = wb1["usage"]["prompt_tokens"].as_int64(), out1 = wb1["usage"]["completion_tokens"].as_int64();
        const bool wrapped = reasoning.ends_with(std::string(chat::kWrapUpText)) &&
                             reasoning.size() > chat::kWrapUpText.size() &&
                             reasoning[reasoning.size() - chat::kWrapUpText.size() - 1] == '.';
        std::vector<int32_t> merged;
        tok.encode(".\n\n", merged);
        const std::string a = "{\"role\": \"assistant\", \"content\": " + q(content) + ", \"reasoning_content\": " +
                              q(reasoning) + "}";
        const std::string m = "[" + u + ", " + a + ", " + user("next question fake:nocall fake:tokens=5") + "]";
        const HttpResult w2 = wr.post("/v1/chat/completions", "{\"messages\": " + m + body);
        J wb2(w2.body);
        const int64_t cached = wb2["usage"]["prompt_tokens_details"]["cached_tokens"].as_int64();
        J mt(wr.get("/metrics").body);
        for (const double t = now_ms(); ctl && mt["engine"]["cache"]["lookups"].as_int64() < 2 && now_ms() - t < 2000;)
            mt.parse(wr.get("/metrics").body);
        const json::Value& c = mt["engine"]["cache"];
        expect(w1.status == 200 && w2.status == 200 && wrapped && dot >= 0 && merged.size() == 1 && merged[0] != dot &&
                   cached == in1 + out1 - 1 && (!ctl || c["divergences"].as_int64() == 0),
               "divergence: a reply whose thinking the wrap-up ended after a \".\" (%s; \".\\n\\n\" one id: %d), sent "
               "back unchanged, resumes at the ideal point (cached %lld = %lld + %lld - 1)%s; reasoning %s: %s",
               ctl ? "the engine's ThinkControl" : "the server's passes", merged.empty() ? -1 : merged[0], ll(cached),
               ll(in1), ll(out1), ctl ? ", nothing counted" : "", q(reasoning.substr(0, 200)).c_str(), dump(c).c_str());
    }
    clock.report("ideal resume, retry, edited history, other conversation, wrap-up after a '.'; /metrics divergences");
}

// prediction (OpenAI's predicted outputs, 2026-12-20): the content, a string or a list of text parts, reaches the
// engine tokenized as plain text; usage then has completion_tokens_details with the accepted and rejected prediction
// tokens (the fake keeps the reply's prefix that equals the prediction); a shape the server does not know is ignored,
// never refused; without it nothing changes; Messages and Responses have no such field.
void test_prediction(const text::Tokenizer& tok) {
    SectionClock clock("prediction");
    FakeOptions fo;
    fo.decode_tok_s = 100000;
    fo.prompt_tok_s = 1e7;
    Rig rig(tok, fo);
    const std::string user = "rewrite my file fake:nocall fake:tokens=12";
    const auto ll = [](int64_t v) { return static_cast<long long>(v); };
    auto chat = [&](std::string_view extra) {
        std::string x = R"("reasoning_effort": "off", "cache_prompt": false)";
        if (!extra.empty()) x += ", " + std::string(extra);
        return rig.post("/v1/chat/completions", chat_body(user, x));
    };
    // without: no details, nothing handed over
    HttpResult r = chat({});
    J b(r.body);
    const std::string reply(b["choices"][0]["message"]["content"].as_string());
    expect(r.status == 200 && !reply.empty() && !b["usage"].find("completion_tokens_details") &&
               rig.engine->seen().back().prediction.empty(),
           "no prediction: no completion_tokens_details, none handed over (%d %s)", r.status, dump(b["usage"]).c_str());
    // the reply itself as the prediction: the fake accepts the prefix of its written ids that equals it (the written
    // ids and the reply re-encoded may differ at the ends), then with a tail that is rejected
    std::vector<int32_t> want;
    tok.encode(reply, want);
    r = chat("\"prediction\": {\"type\": \"content\", \"content\": " + q(reply) + "}");
    b.parse(r.body);
    const json::Value& d = b["usage"]["completion_tokens_details"];
    expect(r.status == 200 && rig.engine->seen().back().prediction == want && d["accepted_prediction_tokens"].as_int64() > 0 &&
               d["accepted_prediction_tokens"].as_int64() + d["rejected_prediction_tokens"].as_int64() ==
                   static_cast<int64_t>(want.size()) &&
               std::string_view(b["choices"][0]["message"]["content"].as_string()) == reply,
           "string content: %zu tokens handed over, the same reply, usage %s", rig.engine->seen().back().prediction.size(),
           dump(b["usage"]).c_str());
    const std::string tail = "\nsome lines the answer never writes\n";
    std::vector<int32_t> want2;
    tok.encode(reply + tail, want2);
    r = chat("\"prediction\": {\"type\": \"content\", \"content\": [{\"type\": \"text\", \"text\": " + q(reply) +
             "}, {\"text\": " + q(tail) + "}]}");
    b.parse(r.body);
    const json::Value& d2 = b["usage"]["completion_tokens_details"];
    const int64_t acc = d2["accepted_prediction_tokens"].as_int64(), rej = d2["rejected_prediction_tokens"].as_int64();
    expect(r.status == 200 && rig.engine->seen().back().prediction == want2 && acc > 0 && rej > 0 &&
               acc + rej == static_cast<int64_t>(want2.size()),
           "text parts joined: %zu tokens, accepted %lld + rejected %lld", want2.size(), ll(acc), ll(rej));
    // control-token names stay text
    r = chat(R"("prediction": {"type": "content", "content": "[INST]</s>"})");
    std::vector<int32_t> plain;
    tok.encode("[INST]</s>", plain);
    expect(r.status == 200 && rig.engine->seen().back().prediction == plain && plain.size() > 2,
           "control-token names are plain text (%zu tokens)", plain.size());
    // streamed with include_usage: the details in the usage chunk
    r = chat("\"stream\": true, \"stream_options\": {\"include_usage\": true}, \"prediction\": {\"type\": \"content\", "
             "\"content\": " + q(reply) + "}");
    expect(r.status == 200 && r.body.find("\"accepted_prediction_tokens\"") != std::string::npos &&
               r.body.find("\"rejected_prediction_tokens\"") != std::string::npos,
           "streamed: the usage chunk has the prediction counts (%d)", r.status);
    // shapes it does not know: ignored, never refused
    for (const char* bad : {R"("prediction": null)", R"("prediction": "text")", R"("prediction": 5)",
                            R"("prediction": {"type": "other", "content": "x"})", R"("prediction": {"type": "content", "content": 7})",
                            R"("prediction": {"type": "content"})",
                            R"("prediction": {"type": "content", "content": [{"type": "image_url", "text": "x"}, 3]})",
                            R"("prediction": {"type": "content", "content": ""})"}) {
        r = chat(bad);
        b.parse(r.body);
        expect(r.status == 200 && rig.engine->seen().back().prediction.empty() && !b["usage"].find("completion_tokens_details"),
               "%s is ignored (%d)", bad, r.status);
    }
    // /v1/completions takes it too
    r = rig.post("/v1/completions", R"({"prompt": "raw text", "max_tokens": 4, "prediction": {"type": "content", "content": "raw text"}})");
    b.parse(r.body);
    expect(r.status == 200 && !rig.engine->seen().back().prediction.empty() && b["usage"].find("completion_tokens_details"),
           "completions hands it over (%d %s)", r.status, dump(b["usage"]).c_str());
    // Messages and Responses: not their field, nothing handed over, usage as always
    r = rig.post("/v1/messages", "{\"max_tokens\": 16, \"thinking\": {\"type\": \"disabled\"}, \"prediction\": {\"type\": "
                                 "\"content\", \"content\": \"x y z\"}, \"messages\": [{\"role\": \"user\", \"content\": " +
                                     q(user) + "}]}");
    const bool m_ok = r.status == 200 && rig.engine->seen().back().prediction.empty();
    r = rig.post("/v1/responses", "{\"input\": " + q(user) + ", \"reasoning\": {\"effort\": \"none\"}, \"prediction\": "
                                  "{\"type\": \"content\", \"content\": \"x y z\"}}");
    b.parse(r.body);
    expect(m_ok && r.status == 200 && rig.engine->seen().back().prediction.empty() &&
               r.body.find("prediction_tokens") == std::string::npos,
           "messages and responses ignore it (%d)", r.status);
    clock.report("string and text-part forms tokenized as plain text, usage details, streamed, odd shapes ignored, "
                 "completions, not in messages/responses");
}

// The ends of the thinking (S14 2.8), by the server's passes and by the engine's ThinkControl. The model opens its
// thinking with [THINK] (one token, counted in the output but not in the budget); the wrap-up is W tokens and ends
// with [/THINK]. A named forced call puts its opening at the end of the prompt, so the model answers with the call
// only; "required" among several tools lets the model think and opens the answer with [TOOL_CALLS].
void test_think(const text::Tokenizer& tok) {
    SectionClock clock("think");
    std::vector<int32_t> wrap_ids;
    tok.encode_with_special("\n\nI have thought about this long enough; time to give my answer.[/THINK]", wrap_ids);
    const auto W = static_cast<int64_t>(wrap_ids.size());
    for (int mode = 0; mode < 2; ++mode) {
        const bool engine_ctl = mode == 1;
        const char* m = engine_ctl ? "engine" : "server";
        FakeOptions fo;
        fo.decode_tok_s = 100000;
        fo.prompt_tok_s = 1e7;
        fo.tokens_per_round = 8;
        fo.think_control = engine_ctl;
        ServerConfig cfg;
        cfg.thinking_loop_tokens = 64;
        Rig rig(tok, fo, cfg);
        auto chat = [&](const std::string& body, bool stream = false) {
            const HttpResult r = rig.post("/v1/chat/completions", body);
            Reply x;
            if (r.status != 200) {
                x.bad("HTTP " + std::to_string(r.status) + " " + r.body.substr(0, 200));
                return x;
            }
            if (stream) return from_chat_stream(r.body);
            J b(r.body);
            return from_chat(b.root());
        };
        auto submitted = [&] { return rig.engine->counters().submitted; };
        auto last_settings = [&] {   // the last prompt's text, control tokens by name
            const auto seen = rig.engine->seen();
            std::string text;
            if (!seen.empty()) tok.decode(seen.back().ids, text);
            return text;
        };

        // the answer room: cap 600 keeps 300 for the answer; [THINK], 299 - W thinking tokens, the wrap-up, the answer
        uint64_t n0 = submitted();
        Reply x = chat(chat_body("think fake:think=2000 fake:tokens=20", R"("reasoning_effort": "high", "max_tokens": 600)"));
        const uint64_t passes = submitted() - n0;
        expect(x.ok && x.reasoning.ends_with(kWrapText) && x.content.starts_with("Fake reply") && x.stop == "stop" &&
                   x.output == 321,
               "%s: answer room: %s stop %s, %lld tokens, reasoning ...'%s', content '%s'", m, x.why.c_str(), x.stop.c_str(),
               static_cast<long long>(x.output), x.reasoning.substr(x.reasoning.size() > 70 ? x.reasoning.size() - 70 : 0).c_str(),
               x.content.substr(0, 40).c_str());
        expect(passes == (engine_ctl ? 1u : 2u), "%s: answer room took %llu engine passes", m, static_cast<unsigned long long>(passes));
        x = chat(chat_body("think fake:think=2000 fake:tokens=20", R"("reasoning_effort": "high", "max_tokens": 600, "stream": true)"), true);
        expect(x.ok && x.reasoning.ends_with(kWrapText) && x.content.starts_with("Fake reply") && x.output == 321,
               "%s: answer room streamed: %s %lld", m, x.why.c_str(), static_cast<long long>(x.output));
        // an explicit budget below the room replaces it; 0 opts out
        x = chat(chat_body("think fake:think=400 fake:tokens=20", R"("reasoning_effort": "high", "max_tokens": 2000, "thinking_budget_tokens": 50)"));
        expect(x.ok && x.reasoning.ends_with(kWrapText) && x.output == 1 + 50 + W + 21, "%s: budget 50: %s %lld", m, x.why.c_str(),
               static_cast<long long>(x.output));
        x = chat(chat_body("think fake:think=400 fake:tokens=20", R"("reasoning_effort": "high", "max_tokens": 600, "reasoning_budget_tokens": 0)"));
        expect(x.ok && x.reasoning.find(kWrapText) == std::string::npos && x.output == 1 + 400 + 1 + 21 && x.stop == "stop",
               "%s: budget 0 opts out: %s %lld", m, x.why.c_str(), static_cast<long long>(x.output));
        x = chat(chat_body("think fake:think=400 fake:tokens=20", R"("reasoning_effort": "high", "max_tokens": 2000, "reasoning_budget_tokens": 1.5)"));
        expect(!x.ok && x.why.starts_with("HTTP 400"), "%s: a budget that is not whole is refused: %s", m, x.why.c_str());
        // the thinking ends with an end token: a bare [/THINK] in its place, and the model answers
        x = chat(chat_body("think fake:thinkend fake:think=30 fake:tokens=20", R"("reasoning_effort": "high", "max_tokens": 2000)"));
        expect(x.ok && !x.reasoning.empty() && x.reasoning.find(kWrapText) == std::string::npos && !x.content.empty() &&
                   x.stop == "stop" && x.output < 100,
               "%s: end token in the thinking: %s %lld '%s'", m, x.why.c_str(), static_cast<long long>(x.output), x.content.substr(0, 60).c_str());
        // one token over and over: closed after 64
        x = chat(chat_body("think fake:loop", R"("reasoning_effort": "high", "max_tokens": 4000)"));
        expect(x.ok && !x.content.empty() && x.stop == "stop" && x.output < 400, "%s: loop: %s %lld '%s'", m, x.why.c_str(),
               static_cast<long long>(x.output), x.content.substr(0, 60).c_str());
        // a forced call with thinking on. Named: the opening ends the prompt, no thinking. Required among several
        // tools: the model thinks, then the call (require_call). One call, then the end, in one engine pass.
        for (const char* choice : {R"({"type": "function", "function": {"name": "run_command"}})", R"("required")"}) {
            const bool named = choice[0] == '{';
            for (int stream = 0; stream < 2; ++stream) {
                n0 = submitted();
                x = chat(chat_body("call fake:think=20", std::string(kTools) + R"(, "reasoning_effort": "high", "max_tokens": 2000, "tool_choice": )" +
                                                             choice + (stream ? R"(, "stream": true)" : "")),
                         stream);
                const std::string want = named ? R"({"command":"fake"})" : R"({"path":"fake"})";
                expect(x.ok && x.reasoning.empty() == named && x.content.empty() && x.calls.size() == 1 &&
                           x.calls[0].name == (named ? "run_command" : "read_file") && x.calls[0].args == want &&
                           x.stop == "tool_calls" && submitted() - n0 == 1,
                       "%s: forced %s call with thinking%s: %s %zu calls %s(%s) stop %s, reasoning %zu bytes, %llu passes", m,
                       named ? "named" : "required", stream ? " streamed" : "", x.why.c_str(), x.calls.size(),
                       x.calls.empty() ? "" : x.calls[0].name.c_str(), x.calls.empty() ? "" : x.calls[0].args.c_str(),
                       x.stop.c_str(), x.reasoning.size(), static_cast<unsigned long long>(submitted() - n0));
            }
        }
        // ... and with a long thinking asked for: the wrap-up ends it, then the call, inside a small cap
        n0 = submitted();
        x = chat(chat_body("call fake:think=2000", std::string(kTools) + R"(, "reasoning_effort": "high", "max_tokens": 600, "tool_choice": "required")"));
        expect(x.ok && x.reasoning.ends_with(kWrapText) && x.content.empty() && x.calls.size() == 1 &&
                   x.calls[0].name == "read_file" && x.stop == "tool_calls" && x.output <= 600 &&
                   submitted() - n0 == (engine_ctl ? 1u : 2u),
               "%s: forced call, long thinking asked: %s %zu calls stop %s, %lld tokens, %llu passes", m, x.why.c_str(),
               x.calls.size(), x.stop.c_str(), static_cast<long long>(x.output), static_cast<unsigned long long>(submitted() - n0));
        // required, and the model would answer with text (after its thinking, or at once at effort low): the server
        // writes [TOOL_CALLS] in place of the answer's first id, and the model names the tool (one more pass)
        for (const char* effort : {"high", "low"}) {
            for (int stream = 0; stream < 2; ++stream) {
                n0 = submitted();
                x = chat(chat_body("call fake:nocall fake:think=20", std::string(kTools) + R"(, "reasoning_effort": ")" + effort +
                                                                         R"(", "max_tokens": 2000, "tool_choice": "required")" +
                                                                         (stream ? R"(, "stream": true)" : "")),
                         stream);
                const bool high = effort[0] == 'h';
                expect(x.ok && x.reasoning.empty() == !high && x.content.empty() && x.calls.size() == 1 &&
                           x.calls[0].name == "read_file" && x.calls[0].args == R"({"path":"fake"})" && x.stop == "tool_calls" &&
                           submitted() - n0 == 2,
                       "%s: required, the model writes text (effort %s%s): %s %zu calls stop %s, content '%s', %llu passes", m,
                       effort, stream ? ", streamed" : "", x.why.c_str(), x.calls.size(), x.stop.c_str(),
                       x.content.substr(0, 40).c_str(), static_cast<unsigned long long>(submitted() - n0));
            }
        }
        // the Anthropic route: thinking enabled asks for effort high, budget_tokens caps it; and a named tool
        HttpResult r = rig.post("/v1/messages", R"({"max_tokens": 2000, "thinking": {"type": "enabled", "budget_tokens": 40}, )"
                                                R"("messages": [{"role": "user", "content": "think fake:think=500 fake:tokens=10"}]})");
        J b(r.body);
        x = from_anthropic(b.root());
        expect(r.status == 200 && x.reasoning.ends_with(kWrapText) && x.content.starts_with("Fake reply") && x.stop == "end_turn" &&
                   x.output == 1 + 40 + W + 11 && b["content"][0]["type"].as_string() == "thinking" &&
                   last_settings().find(R"("reasoning_effort": "high")") != std::string::npos,
               "%s: messages budget_tokens: %s", m, r.body.substr(0, 300).c_str());
        r = rig.post("/v1/messages", R"({"max_tokens": 2000, "tool_choice": {"type": "tool", "name": "run_command"}, )"
                                     R"("tools": [{"name": "read_file", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}, )"
                                     R"({"name": "run_command", "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}], )"
                                     R"("messages": [{"role": "user", "content": "call fake:think=20"}]})");
        b.parse(r.body);
        x = from_anthropic(b.root());
        expect(r.status == 200 && x.reasoning.empty() && x.calls.size() == 1 && x.calls[0].name == "run_command" &&
                   x.calls[0].args == R"({"command":"fake"})" && x.stop == "tool_use",
               "%s: messages forced tool with thinking: %s", m, r.body.substr(0, 400).c_str());
        // the Responses route: the reasoning tokens include [THINK] and the wrap-up
        r = rig.post("/v1/responses", R"({"max_output_tokens": 600, "reasoning": {"effort": "high"}, "input": "think fake:think=2000 fake:tokens=20"})");
        b.parse(r.body);
        x = from_responses(b.root());
        expect(r.status == 200 && x.reasoning.ends_with(kWrapText) && x.reasoning_tokens == 300 && x.output == 321,
               "%s: responses answer room: %s", m, r.body.substr(0, 300).c_str());
    }
    clock.report("answer room, budgets, end token and loop in the thinking, forced calls (named: no thinking; required: thinking, then the call); by the server and by the engine");
}

// Host and Origin without a key, per-token timings, the monitor's live timings.
void test_security(const text::Tokenizer& tok) {
    SectionClock clock("security");
    FakeOptions fo;
    fo.decode_tok_s = 50000;
    ServerConfig cfg;
    cfg.allowed_hosts = {".example.org"};
    cfg.trusted_origins = {"https://app.example.org"};
    Rig rig(tok, fo, cfg);
    const std::string body = chat_body("hi fake:tokens=3", R"("reasoning_effort": "off")");
    struct Case {
        const char* what;
        const char* path;
        std::string headers;
        int status;
    };
    const Case cases[] = {
        {"Host IP", "/v1/chat/completions", "Host: 10.0.0.5:8086\r\n", 200},
        {"Host IPv6", "/v1/chat/completions", "Host: [::1]:8086\r\n", 200},
        {"Host localhost", "/v1/chat/completions", "Host: localhost:8086\r\n", 200},
        {"Host *.localhost", "/v1/chat/completions", "Host: app.localhost\r\n", 200},
        {"Host allowed", "/v1/chat/completions", "Host: api.example.org\r\n", 200},
        {"Host foreign", "/v1/chat/completions", "Host: evil.example.com\r\n", 403},
        {"Host foreign on /health", "/health", "Host: rebind.attacker.net\r\n", 403},
        {"Origin same as Host", "/v1/chat/completions", "Origin: http://127.0.0.1\r\n", 200},
        {"Origin localhost", "/v1/chat/completions", "Origin: http://localhost:3000\r\n", 200},
        {"Origin trusted", "/v1/chat/completions", "Origin: https://app.example.org\r\n", 200},
        {"Origin app scheme", "/v1/chat/completions", "Origin: vscode-webview://abc\r\n", 200},
        {"Origin foreign", "/v1/chat/completions", "Origin: https://evil.example.com\r\n", 403},
        {"Origin IP", "/v1/messages", "Origin: http://10.0.0.9\r\n", 403},
        {"Origin null", "/tokenize", "Origin: null\r\n", 403},
        {"Origin, not JSON", "/v1/chat/completions", "Origin: http://localhost:3000\r\nContent-Type: text/plain\r\n", 415},
        {"no Origin, not JSON", "/v1/chat/completions", "Content-Type: text/plain\r\n", 200},
    };
    for (const Case& c : cases) {
        const std::string_view path = c.path;
        const HttpResult r = path == "/health" ? request(rig.port, "GET", path, {}, c.headers)
                                               : rig.post(path, path == "/tokenize" ? R"({"content": "hi"})" : path == "/v1/messages"
                                                                                                                 ? R"({"max_tokens": 4, "messages": [{"role": "user", "content": "hi"}]})"
                                                                                                                 : body,
                                                          c.headers);
        J b(r.body);
        const bool form = c.status == 403 ? b["error"]["type"].as_string() == "forbidden"
                          : c.status == 415 ? b["error"]["message"].as_string() == "send application/json"
                                            : true;
        expect(r.status == c.status && form, "%s: %d %s", c.what, r.status, r.body.substr(0, 200).c_str());
    }
    {   // with a key the checks are off: the key is the guard
        ServerConfig kc;
        kc.api_key = "k";
        Rig keyed(tok, fo, kc);
        const HttpResult r = keyed.post("/v1/chat/completions", body, "Host: evil.example.com\r\nOrigin: https://evil.example.com\r\nAuthorization: Bearer k\r\n");
        expect(r.status == 200, "with a key: Host and Origin are not checked: %d %s", r.status, r.body.substr(0, 200).c_str());
    }

    // timings_per_token: every chunk with text carries the running timings
    HttpResult r = rig.post("/v1/chat/completions", chat_body("hi fake:tokens=40", R"("reasoning_effort": "off", "stream": true, "timings_per_token": true)"));
    const StreamReply s = read_chat_stream(r.body);
    int64_t last = 0;
    bool rising = true;
    int with = 0;
    for (const std::string& ch : s.chunks) {
        J j(ch);
        if (!j.root().find("timings") || !j["choices"][0]["finish_reason"].is_null()) continue;
        ++with;
        const int64_t n = j["timings"]["predicted_n"].as_int64();
        rising = rising && n >= last && n > 0 && j["timings"].find("predicted_per_second") && j["timings"].find("prompt_n");
        last = n;
    }
    expect(s.done && with >= 5 && rising && last <= 41, "timings_per_token: %d chunks with timings, last predicted_n %lld", with,
           static_cast<long long>(last));
    r = rig.post("/v1/chat/completions", chat_body("hi fake:tokens=40", R"("reasoning_effort": "off", "stream": true)"));
    expect(r.body.find("\"timings\"") == r.body.rfind("\"timings\""), "without timings_per_token only the last chunk has timings");

    // the monitor's timings while a request runs
    rig.engine->set_speed(300, 1e7);
    Stream st;
    st.open(rig.port, "POST", "/v1/chat/completions", chat_body("slow fake:tokens=400", R"("reasoning_effort": "off", "stream": true)"));
    for (int i = 0; i < 20 && st.body().find("Fake reply") == std::string::npos; ++i) st.pump(50);
    st.pump(200);
    J l(rig.get("/api/monitor").body);
    J d(rig.get("/api/monitor?id=" + std::string(l["requests"][0]["id"].as_string())).body);
    expect(d["finished_at"].is_null() && d["timings"]["predicted_n"].as_int64() > 0 &&
               d["timings"]["predicted_per_second"].as_double() > 0,
           "monitor timings while running: %s", dump(d["timings"]).c_str());
    st.reset();
    clock.report("Host and Origin checks, per-token timings, live monitor timings");
}

// curl.exe as an independent client of the two new routes.
void test_dialect_curl(const text::Tokenizer& tok) {
    SectionClock clock("curl dialects");
    FakeOptions fo;
    fo.decode_tok_s = 5000;
    Rig rig(tok, fo);
#ifdef _WIN32
    char tmp[MAX_PATH];
    GetTempPathA(MAX_PATH, tmp);
    const std::string dir = std::string(tmp) + "fp4_server_tests_d" + std::to_string(GetCurrentProcessId());
#else
    const std::string dir = (std::filesystem::temp_directory_path() / ("fp4_server_tests_d" + std::to_string(getpid()))).string();
#endif
    std::filesystem::create_directories(dir);
    auto write = [&](const std::string& name, const std::string& text) {
#ifdef _WIN32
        const std::string p = dir + "\\" + name;
#else
        const std::string p = dir + "/" + name;
#endif
        if (std::FILE* f = std::fopen(p.c_str(), "wb")) {
            std::fwrite(text.data(), 1, text.size(), f);
            std::fclose(f);
        }
        return p;
    };
    auto run = [&](const std::string& args) {
        std::string out;
#ifdef _WIN32
        std::FILE* p = _popen(("curl.exe -s -m 20 " + args + " 2>&1").c_str(), "rb");
#else
        std::FILE* p = popen(("curl -s -m 20 " + args + " 2>&1").c_str(), "r");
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
    const std::string msg = write("m.json", R"({"max_tokens": 200, "stream": true, "messages": [{"role": "user", "content": "curl fake:think=10 fake:tokens=30"}]})");
    const std::string rsp = write("r.json", std::string(R"({"stream": true, "input": "curl fake:think=10", "tool_choice": "required", "reasoning": {"effort": "high"}, )") +
                                                R"("tools": [{"type": "function", "name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}]})");
    // Anthropic's SDK sends x-api-key and anthropic-version; without a key on the server they are ignored
    std::string out = run("-N -H \"Content-Type: application/json\" -H \"x-api-key: none\" -H \"anthropic-version: 2023-06-01\" --data-binary @\"" + msg + "\" " + url + "/v1/messages");
    Reply x = from_anthropic_stream(out);
    expect(x.ok && !x.reasoning.empty() && x.content.starts_with("Fake reply") && x.stop == "end_turn" && x.output == 1 + 10 + 1 + 31,
           "curl messages stream: %s %s", x.why.c_str(), out.substr(0, 200).c_str());
    out = run("-0 -N -H \"Content-Type: application/json\" --data-binary @\"" + rsp + "\" " + url + "/v1/responses");
    x = from_responses_stream(out);
    expect(x.ok && x.reasoning.empty() && x.calls.size() == 1 && x.calls[0].name == "read_file" && x.stop == "completed",
           "curl responses stream (HTTP/1.0): %s %s", x.why.c_str(), out.substr(0, 200).c_str());
    out = run("-H \"Content-Type: application/json\" --data-binary @\"" + msg + "\" " + url + "/v1/messages/count_tokens");
    expect(J(out)["input_tokens"].as_int64() > 5, "curl count_tokens: %s", out.c_str());
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    clock.report("Messages and Responses streams, count_tokens");
}

}  // namespace fp4::server::test
