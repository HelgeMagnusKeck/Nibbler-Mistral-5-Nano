// tool_rules_tests.cpp - how many calls a reply may have and what a call to an unknown tool becomes (issue #8,
// findings 2-4), with the FakeEngine writing several calls (fake:calls=N) or a call to a name it is told
// (fake:callto=NAME): auto and tool_choice required let all the calls through (required with one tool too, after the
// server's opening), parallel_tool_calls false (chat, Responses) and Anthropic's disable_parallel_tool_use keep the
// first, a named choice keeps one; a call to a tool the request does not offer is a call by default and the model's
// text with --unknown-calls-as-text, without tools, or when the name is no tool name.
#include "src/chat/chat.h"
#include "tests/server/check.h"

namespace fp4::server::test {

namespace {

struct Clock {
    double t0 = now_ms();
    long long f0 = g_tally.fails, c0 = g_tally.checks;
    void report(const char* name, const std::string& what) const {
        std::printf("%s: %s: %lld checks, %lld failed (%.1f s)\n", name, what.c_str(), g_tally.checks - c0,
                    g_tally.fails - f0, (now_ms() - t0) / 1000);
        std::fflush(stdout);
    }
};

std::string tool(std::string_view name) {
    return R"({"type": "function", "function": {"name": ")" + std::string(name) +
           R"(", "description": "x", "parameters": {"type": "object", "properties": {"product": {"type": "string"}}, "required": ["product"]}}})";
}

const std::string kThree = "\"tools\": [" + tool("get_stock") + ", " + tool("get_price") + ", " + tool("get_delivery") + "]";
const std::string kOne = "\"tools\": [" + tool("get_stock") + "]";

std::string chat_body(std::string_view user, std::string_view extra) {
    return R"({"max_tokens": 400, "messages": [{"role": "user", "content": ")" + std::string(user) + "\"}], " +
           std::string(extra) + "}";
}

// What a chat answer came to, plain or streamed: the calls' names joined with ',', the finish reason, the text.
struct Reply {
    int status = 0;
    std::string names, finish, content, body;
};

Reply chat(Rig& rig, const std::string& body, bool stream) {
    Reply x;
    const HttpResult r = rig.post("/v1/chat/completions", body);
    x.status = r.status;
    x.body = r.body.substr(0, 400);
    if (stream) {
        const StreamReply s = read_chat_stream(r.body);
        x.finish = s.finish;
        x.content = s.content;
        for (const auto& c : s.calls) x.names += (x.names.empty() ? "" : ",") + c.name;
    } else {
        J b(r.body);
        const json::Value& m = b["choices"][0]["message"];
        x.finish = b["choices"][0]["finish_reason"].as_string();
        x.content = m["content"].as_string();
        for (const json::Value& c : m["tool_calls"].items())
            x.names += (x.names.empty() ? "" : ",") + std::string(c["function"]["name"].as_string());
    }
    return x;
}

}  // namespace

void test_tool_rules(const text::Tokenizer& tok) {
    Clock clock;
    FakeOptions fo;
    fo.decode_tok_s = 20000;
    fo.prompt_tok_s = 1e7;
    int requests = 0;
    const std::string three = "get_stock,get_price,get_delivery";
    for (int engine_think = 0; engine_think < 2; ++engine_think) {   // the server ends the thinking, or the engine
        fo.think_control = engine_think != 0;
        Rig rig(tok, fo);
        struct Case {
            const char* what;
            std::string extra;
            std::string want;   // the calls' names
        };
        const Case cases[] = {
            {"auto", kThree, three},
            {"auto, parallel_tool_calls true", kThree + R"(, "parallel_tool_calls": true)", three},
            {"auto, parallel_tool_calls false", kThree + R"(, "parallel_tool_calls": false)", "get_stock"},
            {"required", kThree + R"(, "tool_choice": "required")", three},
            {"required, parallel_tool_calls true", kThree + R"(, "tool_choice": "required", "parallel_tool_calls": true)", three},
            {"required, parallel_tool_calls false", kThree + R"(, "tool_choice": "required", "parallel_tool_calls": false)", "get_stock"},
            {"required with one tool (the server's opening)", kOne + R"(, "tool_choice": "required")", "get_stock,get_stock,get_stock"},
            {"required with one tool, parallel_tool_calls false", kOne + R"(, "tool_choice": "required", "parallel_tool_calls": false)", "get_stock"},
            {"named", kThree + R"(, "tool_choice": {"type": "function", "function": {"name": "get_price"}})", "get_price"},
        };
        for (const Case& c : cases) {
            for (const char* effort : {"low", "high"}) {
                for (int stream = 0; stream < 2; ++stream) {
                    const std::string body = chat_body("Stock, price and delivery of the blue kettle. fake:calls=3",
                                                       c.extra + R"(, "reasoning_effort": ")" + effort + "\"" +
                                                           (stream ? R"(, "stream": true)" : ""));
                    const Reply x = chat(rig, body, stream != 0);
                    ++requests;
                    expect(x.status == 200 && x.names == c.want && x.finish == "tool_calls",
                           "tool rules: %s (effort %s%s%s): calls '%s', want '%s', finish %s: %s", c.what, effort,
                           stream ? ", streamed" : "", engine_think ? ", ThinkControl" : "", x.names.c_str(),
                           c.want.c_str(), x.finish.c_str(), x.body.c_str());
                }
            }
        }
        // Anthropic Messages: tool_choice.disable_parallel_tool_use
        const std::string mtools = R"("tools": [{"name": "get_stock", "input_schema": {"type": "object", "properties": {"product": {"type": "string"}}}}, {"name": "get_price", "input_schema": {"type": "object", "properties": {"product": {"type": "string"}}}}, {"name": "get_delivery", "input_schema": {"type": "object", "properties": {"product": {"type": "string"}}}}])";
        for (const char* choice : {R"({"type": "auto"})", R"({"type": "auto", "disable_parallel_tool_use": true})",
                                   R"({"type": "any"})", R"({"type": "any", "disable_parallel_tool_use": true})"}) {
            const bool one = std::string_view(choice).find("disable") != std::string_view::npos;
            const HttpResult r = rig.post("/v1/messages", R"({"model": "x", "max_tokens": 400, "messages": [{"role": "user", "content": "Stock, price and delivery. fake:calls=3"}], )" +
                                                              mtools + R"(, "tool_choice": )" + choice + "}");
            J b(r.body);
            std::string names;
            for (const json::Value& block : b["content"].items())
                if (block["type"].as_string() == "tool_use") names += (names.empty() ? "" : ",") + std::string(block["name"].as_string());
            ++requests;
            expect(r.status == 200 && names == (one ? "get_stock" : three) && b["stop_reason"].as_string() == "tool_use",
                   "tool rules: messages tool_choice %s: tool_use '%s': %s", choice, names.c_str(), r.body.substr(0, 300).c_str());
        }
        // Responses: parallel_tool_calls, echoed in the response
        const std::string rtools = R"("tools": [{"type": "function", "name": "get_stock", "parameters": {"type": "object", "properties": {"product": {"type": "string"}}}}, {"type": "function", "name": "get_price", "parameters": {"type": "object", "properties": {"product": {"type": "string"}}}}, {"type": "function", "name": "get_delivery", "parameters": {"type": "object", "properties": {"product": {"type": "string"}}}}])";
        for (const char* parallel : {"true", "false"}) {
            const HttpResult r = rig.post("/v1/responses", R"({"model": "x", "max_output_tokens": 400, "input": "Stock, price and delivery. fake:calls=3", )" +
                                                               rtools + R"(, "parallel_tool_calls": )" + parallel + "}");
            J b(r.body);
            std::string names;
            for (const json::Value& item : b["output"].items())
                if (item["type"].as_string() == "function_call") names += (names.empty() ? "" : ",") + std::string(item["name"].as_string());
            const bool one = std::string_view(parallel) == "false";
            ++requests;
            expect(r.status == 200 && names == (one ? "get_stock" : three) && b["parallel_tool_calls"].as_bool() == !one,
                   "tool rules: responses parallel_tool_calls %s: function_call '%s': %s", parallel, names.c_str(),
                   r.body.substr(0, 300).c_str());
        }
        // A value that is no boolean is refused, as OpenAI does.
        const HttpResult bad = rig.post("/v1/chat/completions", chat_body("hi", kThree + R"(, "parallel_tool_calls": "no")"));
        const HttpResult bad2 = rig.post("/v1/messages", R"({"model": "x", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}], )" +
                                                             mtools + R"(, "tool_choice": {"type": "auto", "disable_parallel_tool_use": 1}})");
        requests += 2;
        expect(bad.status == 400 && bad2.status == 400, "tool rules: parallel_tool_calls \"no\": HTTP %d; disable_parallel_tool_use 1: HTTP %d",
               bad.status, bad2.status);
    }

    fo.think_control = false;
    // A call to a tool the request does not offer (the finding: "terminal" with read_file and search_files offered).
    const std::string offered = R"("tools": [)" + tool("read_file") + ", " + tool("search_files") + "]";
    for (int as_text = 0; as_text < 2; ++as_text) {
        ServerConfig cfg;
        cfg.unknown_calls_as_text = as_text != 0;
        Rig rig(tok, fo, cfg);
        for (int stream = 0; stream < 2; ++stream) {
            const std::string body = chat_body("List the folder. fake:callto=terminal",
                                               offered + R"(, "reasoning_effort": "low")" + (stream ? R"(, "stream": true)" : ""));
            const Reply x = chat(rig, body, stream != 0);
            ++requests;
            if (as_text)
                expect(x.status == 200 && x.names.empty() && x.finish == "stop" && x.content == "[TOOL_CALLS]terminal[ARGS]{}",
                       "tool rules: unknown tool with --unknown-calls-as-text%s: text '%s', calls '%s', finish %s",
                       stream ? ", streamed" : "", x.content.c_str(), x.names.c_str(), x.finish.c_str());
            else
                expect(x.status == 200 && x.names == "terminal" && x.finish == "tool_calls" && x.content.empty(),
                       "tool rules: unknown tool by default%s: a call: calls '%s', finish %s, text '%s'",
                       stream ? ", streamed" : "", x.names.c_str(), x.finish.c_str(), x.content.c_str());
        }
        // Without tools in the request the client asked for no calls: the text, whatever the option.
        const std::string body = chat_body("no tools here", R"("reasoning_effort": "low")");
        J req(body);
        chat::Encoder enc(tok);
        chat::Prompt pr;
        std::string err;
        enc.encode(req.root(), pr, &err);
        std::vector<int32_t> reply;
        tok.encode_with_special("[TOOL_CALLS]terminal[ARGS]{}", reply);
        reply.push_back(text::tekken::kEos);
        rig.engine->script(pr.ids, reply);
        const Reply x = chat(rig, body, false);
        ++requests;
        expect(x.status == 200 && x.names.empty() && x.finish == "stop" && x.content == "[TOOL_CALLS]terminal[ARGS]{}",
               "tool rules: a call without tools in the request%s: text '%s', calls '%s'", as_text ? " (--unknown-calls-as-text)" : "",
               x.content.c_str(), x.names.c_str());
    }
    clock.report("tool rules", std::to_string(requests) +
                                   " requests: auto and required let 3 calls through (required with one tool too), "
                                   "parallel_tool_calls false and disable_parallel_tool_use keep 1, named keeps 1; an "
                                   "unknown tool a call by default, text with --unknown-calls-as-text or without tools");
}

}  // namespace fp4::server::test
