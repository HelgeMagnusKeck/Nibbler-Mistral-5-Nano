// tool_rules_tests.cpp - how many calls a reply may have, and what a call to a tool the request does not offer becomes
// (GitHub issue #8, findings 2-4), through Chat Completions, Messages and Responses, plain and streamed, with the
// FakeEngine writing several calls (fake:calls=N) or a call to a name it is told (fake:callto=NAME). auto and
// tool_choice required let every call through (required with one tool too, after the server's opening); a named
// choice, parallel_tool_calls false and Messages' disable_parallel_tool_use keep the first, and the engine stops at the
// second (RequestSpec::one_call), so the next turn continues the cached conversation; a call to an unknown tool is a
// call, its text only with --unknown-calls-as-text, without tools, with tool_choice none, or when no client could
// have offered the name. Where the engine's stop meets calls that went out as text, arguments that are no JSON, a
// stray [ARGS], a call written name{...} without [ARGS], a pass of the server's, the cap or an engine that ignores the
// stop, no call is lost and no stray [TOOL_CALLS] text appears. A [TOOL_CALLS] in the thinking of a forced reply or of
// one without tools is thinking text, and a call that went out as text keeps the text around it. After such a call
// the engine stands where the parser stands (lever 70, RequestSpec::text_call): the stop waits for the second call
// the client would get, in one pass, and a thinking the text call came from keeps its budget. Arguments whose quotes
// lack their backslashes (fake:args=quotes) come out mended on all three, unless the cap cut them.
#include <functional>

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

std::string q(std::string_view s) { return dump(json::Value::string(s)); }

const std::string kMended = R"({"product": "a \"fake\" one"})";   // what fake:args=quotes comes to

constexpr std::string_view kSchema = R"({"type": "object", "properties": {"product": {"type": "string"}}, "required": ["product"]})";

// One tool in each family's form, and a list of them as the request's "tools" field.
std::string tool(std::string_view name) {   // Chat Completions
    return R"({"type": "function", "function": {"name": )" + q(name) + R"(, "description": "x", "parameters": )" +
           std::string(kSchema) + "}}";
}
std::string anthropic_tool(std::string_view name) { return R"({"name": )" + q(name) + R"(, "input_schema": )" + std::string(kSchema) + "}"; }
std::string responses_tool(std::string_view name) {
    return R"({"type": "function", "name": )" + q(name) + R"(, "parameters": )" + std::string(kSchema) + "}";
}
enum class Family { chat, messages, responses };
std::string tools(Family f, std::initializer_list<std::string_view> names) {
    std::string s = "\"tools\": [";
    for (std::string_view n : names) {
        if (s.back() != '[') s += ", ";
        s += f == Family::chat ? tool(n) : f == Family::messages ? anthropic_tool(n) : responses_tool(n);
    }
    return s + "]";
}

const std::string kThreeNames = "get_stock,get_price,get_delivery";
const std::string kThree = tools(Family::chat, {"get_stock", "get_price", "get_delivery"});
const std::string kOne = tools(Family::chat, {"get_stock"});

// What an answer came to, whichever family and form: the calls' names joined with ',', how it ended (finish_reason,
// stop_reason, or the response's status), the answer's text.
struct Reply {
    int status = 0;
    std::string names, finish, content, body;
    std::string args;              // the first call's arguments (Messages without streaming: the input object's JSON)
    std::string reasoning;         // the thinking (Chat Completions)
    int64_t completion = -1;       // usage's completion_tokens (Chat Completions)
    int64_t reasoning_tokens = -1; // usage's output_tokens_details.reasoning_tokens (Responses)
    bool parallel = true;          // Responses: the response object's parallel_tool_calls
};

void add_name(std::string& names, std::string_view n) { names += (names.empty() ? "" : ",") + std::string(n); }

// Each "data: {...}" line of an event stream, parsed ([DONE] and comments left out).
void each_event(std::string_view body, const std::function<void(const J&)>& f) {
    for (size_t at = 0; at < body.size();) {
        size_t e = body.find('\n', at);
        if (e == std::string_view::npos) e = body.size();
        const std::string_view line = body.substr(at, e - at);
        at = e + 1;
        if (!line.starts_with("data: {")) continue;
        const J j(line.substr(6));
        if (j.ok) f(j);
    }
}

// A request of `family` with the body's fields (no braces), plain or streamed.
Reply ask(Rig& rig, Family family, const std::string& fields, bool stream) {
    Reply x;
    const std::string path = family == Family::chat ? "/v1/chat/completions" : family == Family::messages ? "/v1/messages" : "/v1/responses";
    const HttpResult r = rig.post(path, "{" + fields + (stream ? R"(, "stream": true)" : "") + "}");
    x.status = r.status;
    x.body = r.body.substr(0, 600);
    if (family == Family::chat) {
        if (stream) {
            const StreamReply s = read_chat_stream(r.body);
            x.finish = s.finish;
            x.content = s.content;
            x.reasoning = s.reasoning;
            for (const auto& c : s.calls) add_name(x.names, c.name);
            if (!s.calls.empty()) x.args = s.calls[0].args;
            if (!s.usage.empty()) x.completion = J(s.usage)["completion_tokens"].as_int64();
        } else {
            const J b(r.body);
            const json::Value& m = b["choices"][0]["message"];
            x.finish = b["choices"][0]["finish_reason"].as_string();
            x.content = m["content"].as_string();
            x.reasoning = m["reasoning_content"].as_string();
            for (const json::Value& c : m["tool_calls"].items()) add_name(x.names, c["function"]["name"].as_string());
            x.args = m["tool_calls"][0]["function"]["arguments"].as_string();
            x.completion = b["usage"]["completion_tokens"].as_int64();
        }
    } else if (family == Family::messages) {
        if (stream) {
            each_event(r.body, [&](const J& e) {
                const std::string_view type = e["type"].as_string();
                if (type == "content_block_start" && e["content_block"]["type"].as_string() == "tool_use")
                    add_name(x.names, e["content_block"]["name"].as_string());
                else if (type == "content_block_delta" && e["delta"]["type"].as_string() == "input_json_delta" &&
                         x.names.find(',') == std::string::npos)
                    x.args += e["delta"]["partial_json"].as_string();
                else if (type == "content_block_delta" && e["delta"]["type"].as_string() == "text_delta")
                    x.content += e["delta"]["text"].as_string();
                else if (type == "message_delta")
                    x.finish = e["delta"]["stop_reason"].as_string();
            });
        } else {
            const J b(r.body);
            for (const json::Value& block : b["content"].items()) {
                if (block["type"].as_string() == "tool_use") {
                    if (x.names.empty()) x.args = dump(block["input"]);
                    add_name(x.names, block["name"].as_string());
                }
                if (block["type"].as_string() == "text") x.content += block["text"].as_string();
            }
            x.finish = b["stop_reason"].as_string();
        }
    } else {
        const auto read_output = [&](const json::Value& output) {
            for (const json::Value& item : output.items()) {
                if (item["type"].as_string() == "function_call") {
                    if (x.names.empty()) x.args = item["arguments"].as_string();
                    add_name(x.names, item["name"].as_string());
                }
                if (item["type"].as_string() == "message")
                    for (const json::Value& part : item["content"].items()) x.content += part["text"].as_string();
            }
        };
        if (stream) {   // the calls as they open, the rest from the final response object
            std::string opened, pieces;
            each_event(r.body, [&](const J& e) {
                const std::string_view type = e["type"].as_string();
                if (type == "response.output_item.added" && e["item"]["type"].as_string() == "function_call")
                    add_name(opened, e["item"]["name"].as_string());
                else if (type == "response.function_call_arguments.delta" && opened.find(',') == std::string::npos)
                    pieces += e["delta"].as_string();
                else if (type == "response.completed" || type == "response.incomplete") {
                    read_output(e["response"]["output"]);
                    x.finish = e["response"]["status"].as_string();
                    x.parallel = e["response"]["parallel_tool_calls"].as_bool();
                    x.reasoning_tokens = e["response"]["usage"]["output_tokens_details"]["reasoning_tokens"].as_int64();
                }
            });
            if (opened != x.names) x.names = "streamed '" + opened + "', final '" + x.names + "'";
            if (pieces != x.args) x.args = "streamed '" + pieces + "', final '" + x.args + "'";
        } else {
            const J b(r.body);
            read_output(b["output"]);
            x.finish = b["status"].as_string();
            x.parallel = b["parallel_tool_calls"].as_bool();
            x.reasoning_tokens = b["usage"]["output_tokens_details"]["reasoning_tokens"].as_int64();
        }
    }
    return x;
}

// How a reply with calls ends in each family.
std::string_view called(Family f) { return f == Family::chat ? "tool_calls" : f == Family::messages ? "tool_use" : "completed"; }
std::string_view answered(Family f) { return f == Family::chat ? "stop" : f == Family::messages ? "end_turn" : "completed"; }
const char* family_name(Family f) { return f == Family::chat ? "chat" : f == Family::messages ? "messages" : "responses"; }

// A short reply without thinking, in each family's own fields.
std::string brief(Family f) {
    return f == Family::chat       ? R"("max_tokens": 400, "reasoning_effort": "low")"
           : f == Family::messages ? R"("model": "x", "max_tokens": 400, "thinking": {"type": "disabled"})"
                                   : R"("model": "x", "max_output_tokens": 400, "reasoning": {"effort": "low"})";
}

// The user's words in each family's own field.
std::string user(Family f, std::string_view text) {
    return f == Family::responses ? R"("input": )" + q(text) : R"("messages": [{"role": "user", "content": )" + q(text) + "}]";
}

}  // namespace

void test_tool_rules(const text::Tokenizer& tok) {
    Clock clock;
    FakeOptions fo;
    fo.decode_tok_s = 20000;
    fo.prompt_tok_s = 1e7;
    int requests = 0;
    const Family families[] = {Family::chat, Family::messages, Family::responses};

    // 1. How many calls, Chat Completions: every tool_choice with and without parallel_tool_calls, thinking or not,
    // plain and streamed, the thinking ended by the server or by the engine. The server tells the engine when one call
    // is all the reply may have (RequestSpec::one_call).
    for (int engine_think = 0; engine_think < 2; ++engine_think) {
        fo.think_control = engine_think != 0;
        Rig rig(tok, fo);
        struct Case {
            const char* what;
            std::string extra;
            std::string want;   // the calls' names
        };
        const Case cases[] = {
            {"auto", kThree, kThreeNames},
            {"auto, parallel_tool_calls true", kThree + R"(, "parallel_tool_calls": true)", kThreeNames},
            {"auto, parallel_tool_calls null", kThree + R"(, "parallel_tool_calls": null)", kThreeNames},
            {"auto, parallel_tool_calls false", kThree + R"(, "parallel_tool_calls": false)", "get_stock"},
            {"required", kThree + R"(, "tool_choice": "required")", kThreeNames},
            {"required, parallel_tool_calls true", kThree + R"(, "tool_choice": "required", "parallel_tool_calls": true)", kThreeNames},
            {"required, parallel_tool_calls false", kThree + R"(, "tool_choice": "required", "parallel_tool_calls": false)", "get_stock"},
            {"required with one tool (the server's opening)", kOne + R"(, "tool_choice": "required")", "get_stock,get_stock,get_stock"},
            {"required with one tool, parallel_tool_calls false", kOne + R"(, "tool_choice": "required", "parallel_tool_calls": false)", "get_stock"},
            {"named", kThree + R"(, "tool_choice": {"type": "function", "function": {"name": "get_price"}})", "get_price"},
            {"named, parallel_tool_calls true", kThree + R"(, "tool_choice": {"type": "function", "function": {"name": "get_price"}}, "parallel_tool_calls": true)", "get_price"},
        };
        for (const Case& c : cases) {
            const bool one = c.want.find(',') == std::string::npos;
            for (const char* effort : {"low", "high"}) {
                for (int stream = 0; stream < 2; ++stream) {
                    const Reply x = ask(rig, Family::chat,
                                        user(Family::chat, "Stock, price and delivery of the blue kettle. fake:calls=3") +
                                            R"(, "max_tokens": 400, )" + c.extra + R"(, "reasoning_effort": ")" + effort + "\"",
                                        stream != 0);
                    const std::vector<FakeEngine::Seen> seen = rig.engine->seen();
                    const bool told = !seen.empty() && seen.back().one_call == one;
                    ++requests;
                    expect(x.status == 200 && x.names == c.want && x.finish == "tool_calls" && x.content.empty() && told,
                           "tool rules: %s (effort %s%s%s): calls '%s', want '%s', finish %s, one_call to the engine %s: %s",
                           c.what, effort, stream ? ", streamed" : "", engine_think ? ", ThinkControl" : "", x.names.c_str(),
                           c.want.c_str(), x.finish.c_str(), told ? "as wanted" : "wrong", x.body.c_str());
                }
            }
        }

        // 2. Messages (tool_choice.disable_parallel_tool_use) and Responses (parallel_tool_calls), plain and streamed.
        const std::string mtools = tools(Family::messages, {"get_stock", "get_price", "get_delivery"});
        for (const char* choice : {R"({"type": "auto"})", R"({"type": "auto", "disable_parallel_tool_use": false})",
                                   R"({"type": "auto", "disable_parallel_tool_use": true})", R"({"type": "any"})",
                                   R"({"type": "any", "disable_parallel_tool_use": true})",
                                   R"({"type": "tool", "name": "get_delivery"})"}) {
            const std::string_view ch(choice);
            const std::string want = ch.find("\"tool\"") != std::string_view::npos ? "get_delivery"
                                     : ch.find("true") != std::string_view::npos   ? "get_stock"
                                                                                   : kThreeNames;
            for (int stream = 0; stream < 2; ++stream) {
                const Reply x = ask(rig, Family::messages,
                                    R"("model": "x", "max_tokens": 400, )" + user(Family::messages, "Stock, price and delivery. fake:calls=3") +
                                        ", " + mtools + R"(, "tool_choice": )" + choice,
                                    stream != 0);
                ++requests;
                expect(x.status == 200 && x.names == want && x.finish == "tool_use",
                       "tool rules: messages tool_choice %s%s%s: tool_use '%s', want '%s', stop_reason %s: %s", choice,
                       stream ? ", streamed" : "", engine_think ? ", ThinkControl" : "", x.names.c_str(), want.c_str(),
                       x.finish.c_str(), x.body.c_str());
            }
        }
        const std::string rtools = tools(Family::responses, {"get_stock", "get_price", "get_delivery"});
        for (const char* parallel : {"true", "false"}) {
            const bool one = std::string_view(parallel) == "false";
            for (int stream = 0; stream < 2; ++stream) {
                const std::string fields = R"("model": "x", "max_output_tokens": 400, )" +
                                           user(Family::responses, "Stock, price and delivery. fake:calls=3") + ", " + rtools +
                                           R"(, "parallel_tool_calls": )" + parallel;
                const Reply x = ask(rig, Family::responses, fields, stream != 0);
                ++requests;
                expect(x.status == 200 && x.names == (one ? "get_stock" : kThreeNames) && x.finish == "completed" && x.parallel == !one,
                       "tool rules: responses parallel_tool_calls %s%s%s: function_call '%s', status %s, echoed %d: %s", parallel,
                       stream ? ", streamed" : "", engine_think ? ", ThinkControl" : "", x.names.c_str(), x.finish.c_str(),
                       x.parallel, x.body.c_str());
            }
        }
    }

    // 3. Values that are no boolean are refused, as OpenAI and Anthropic do; Messages' field is read by its dialect.
    {
        fo.think_control = false;
        Rig rig(tok, fo);
        const HttpResult c = rig.post("/v1/chat/completions", "{" + user(Family::chat, "hi") + ", " + kThree + R"(, "parallel_tool_calls": "no"})");
        const HttpResult m = rig.post("/v1/messages", R"({"model": "x", "max_tokens": 10, )" + user(Family::messages, "hi") + ", " +
                                                          tools(Family::messages, {"get_stock"}) +
                                                          R"(, "tool_choice": {"type": "auto", "disable_parallel_tool_use": 1}})");
        const HttpResult r = rig.post("/v1/responses", R"({"model": "x", )" + user(Family::responses, "hi") + ", " +
                                                           tools(Family::responses, {"get_stock"}) + R"(, "parallel_tool_calls": 0})");
        requests += 3;
        expect(c.status == 400 && c.body.find("parallel_tool_calls") != std::string::npos && m.status == 400 &&
                   m.body.find("disable_parallel_tool_use") != std::string::npos && r.status == 400 &&
                   r.body.find("parallel_tool_calls") != std::string::npos,
               "tool rules: parallel_tool_calls \"no\" (chat): HTTP %d; disable_parallel_tool_use 1 (messages): HTTP %d; "
               "parallel_tool_calls 0 (responses): HTTP %d: %s | %s | %s",
               c.status, m.status, r.status, c.body.substr(0, 160).c_str(), m.body.substr(0, 160).c_str(), r.body.substr(0, 160).c_str());
    }

    // 4. The next turn after a reply cut to one call: the engine stopped at the second call's [TOOL_CALLS] and kept it
    // out of the cached conversation, so the client's next turn (the call, its result) continues all of it. A reply
    // that ran on (all three calls) of which the client sends back only the first shows what the stop avoids.
    {
        Rig rig(tok, fo);
        const auto ll = [](int64_t v) { return static_cast<long long>(v); };
        int64_t lookups = 0;
        auto cache = [&]() {   // the fake publishes its status after a round: wait until every lookup so far is in
            ++lookups;
            J m(rig.get("/metrics").body);
            for (const double t = now_ms(); m["engine"]["cache"]["lookups"].as_int64() < lookups && now_ms() - t < 2000;)
                m.parse(rig.get("/metrics").body);
            return m["engine"]["cache"]["divergences"].as_int64();
        };
        for (int parallel = 0; parallel < 2; ++parallel) {
            const std::string salt = parallel ? "tr-parallel" : "tr-one";
            const std::string u = R"({"role": "user", "content": "Stock, price and delivery of the blue kettle. fake:calls=3"})";
            const std::string common = R"(, "reasoning_effort": "low", "cache_salt": ")" + salt + "\", " + kThree +
                                       (parallel ? "" : R"(, "parallel_tool_calls": false)");
            const J a(rig.post("/v1/chat/completions", R"({"messages": [)" + u + "]" + common + "}").body);
            const int64_t before = cache();
            const json::Value& call = a["choices"][0]["message"]["tool_calls"][0];
            const std::string back = "{\"role\": \"assistant\", \"content\": null, \"tool_calls\": [" + dump(call) + "]}";
            const std::string result = R"({"role": "tool", "tool_call_id": )" + q(call["id"].as_string()) + R"(, "content": "12 in stock"})";
            const J b(rig.post("/v1/chat/completions", R"({"messages": [)" + u + ", " + back + ", " + result + "]" + common + "}").body);
            const int64_t diverged = cache() - before;
            const int64_t a_in = a["usage"]["prompt_tokens"].as_int64(), a_out = a["usage"]["completion_tokens"].as_int64();
            const int64_t b_cached = b["usage"]["prompt_tokens_details"]["cached_tokens"].as_int64();
            const size_t calls = a["choices"][0]["message"]["tool_calls"].size();
            requests += 2;
            if (!parallel)
                expect(calls == 1 && b_cached == a_in + a_out && diverged == 0,
                       "tool rules: the turn after a call cut by parallel_tool_calls false continues the cached conversation: "
                       "%zu call, cached %lld = %lld + %lld, divergences %lld",
                       calls, ll(b_cached), ll(a_in), ll(a_out), ll(diverged));
            else
                expect(calls == 3 && b_cached < a_in + a_out && diverged == 1,
                       "tool rules: control: three calls of which the next turn sends back one leave the cached "
                       "conversation (cached %lld < %lld + %lld, divergences %lld)",
                       ll(b_cached), ll(a_in), ll(a_out), ll(diverged));
        }
    }

    // 5. A call to a tool the request does not offer (the finding: "terminal" with read_file and search_files offered),
    // in every family, plain and streamed: a call by default, the model's text with --unknown-calls-as-text.
    const std::string asked = "List the folder. fake:callto=terminal";
    for (int as_text = 0; as_text < 2; ++as_text) {
        ServerConfig cfg;
        cfg.unknown_calls_as_text = as_text != 0;
        Rig rig(tok, fo, cfg);
        for (const Family f : families) {
            for (int stream = 0; stream < 2; ++stream) {
                const Reply x = ask(rig, f, user(f, asked) + ", " + brief(f) + ", " + tools(f, {"read_file", "search_files"}),
                                    stream != 0);
                ++requests;
                if (as_text)
                    expect(x.status == 200 && x.names.empty() && x.finish == answered(f) && x.content == "[TOOL_CALLS]terminal[ARGS]{}",
                           "tool rules: unknown tool with --unknown-calls-as-text (%s%s): text '%s', calls '%s', end %s: %s",
                           family_name(f), stream ? ", streamed" : "", x.content.c_str(), x.names.c_str(), x.finish.c_str(), x.body.c_str());
                else
                    expect(x.status == 200 && x.names == "terminal" && x.finish == called(f) && x.content.empty(),
                           "tool rules: unknown tool (%s%s): a call: calls '%s', end %s, text '%s': %s", family_name(f),
                           stream ? ", streamed" : "", x.names.c_str(), x.finish.c_str(), x.content.c_str(), x.body.c_str());
            }
        }
    }

    // 6. More unknown names, Chat Completions: one written over several tokens (the name is read whole at [ARGS], so a
    // stream sends nothing of it before), a namespaced one, one after the thinking under tool_choice required, one
    // followed by more calls under parallel_tool_calls false.
    {
        Rig rig(tok, fo);
        const std::string offered = tools(Family::chat, {"read_file", "search_files"});
        std::vector<int32_t> pieces;
        tok.encode("mcp__filesystem__list_directory_tree", pieces);
        struct Case {
            const char* what;
            std::string text, extra, want;
        };
        const Case cases[] = {
            {"a name of several tokens", "List it. fake:callto=mcp__filesystem__list_directory_tree",
             R"("reasoning_effort": "low")", "mcp__filesystem__list_directory_tree"},
            {"a namespaced name", "Run it. fake:callto=shell.exec", R"("reasoning_effort": "low")", "shell.exec"},
            {"tool_choice required, after the thinking", "List it. fake:callto=terminal",
             R"("reasoning_effort": "high", "tool_choice": "required")", "terminal"},
            {"parallel_tool_calls false, three calls written", "List it. fake:callto=terminal fake:calls=3",
             R"("reasoning_effort": "low", "parallel_tool_calls": false)", "terminal"},
        };
        for (const Case& c : cases) {
            for (int stream = 0; stream < 2; ++stream) {
                const Reply x = ask(rig, Family::chat, user(Family::chat, c.text) + R"(, "max_tokens": 400, )" + offered + ", " + c.extra,
                                    stream != 0);
                ++requests;
                expect(x.status == 200 && x.names == c.want && x.finish == "tool_calls" && x.content.empty(),
                       "tool rules: unknown tool, %s%s: calls '%s', want '%s', finish %s, text '%s': %s", c.what,
                       stream ? ", streamed" : "", x.names.c_str(), c.want.c_str(), x.finish.c_str(), x.content.c_str(), x.body.c_str());
            }
        }
        expect(pieces.size() >= 3, "tool rules: the long unknown name is %zu tokens (the case needs several)", pieces.size());

        // Without tools in the prompt the client asked for no calls: the text, whether none were sent or tool_choice
        // none took them out (scripted: the fake writes no call without [AVAILABLE_TOOLS]).
        for (int none = 0; none < 2; ++none) {
            const std::string fields = user(Family::chat, "no calls here") + R"(, "reasoning_effort": "low")" +
                                       (none ? ", " + offered + R"(, "tool_choice": "none")" : "");
            const J req("{" + fields + "}");
            chat::Encoder enc(tok);
            chat::Prompt pr;
            std::string err;
            expect(enc.encode(req.root(), pr, &err), "tool rules: the scripted prompt encodes: %s", err.c_str());
            std::vector<int32_t> reply;
            tok.encode_with_special("[TOOL_CALLS]terminal[ARGS]{}", reply);
            reply.push_back(text::tekken::kEos);
            rig.engine->script(pr.ids, reply);
            for (int stream = 0; stream < 2; ++stream) {
                const Reply x = ask(rig, Family::chat, fields, stream != 0);
                ++requests;
                expect(x.status == 200 && x.names.empty() && x.finish == "stop" && x.content == "[TOOL_CALLS]terminal[ARGS]{}",
                       "tool rules: a call %s%s: text '%s', calls '%s', finish %s", none ? "under tool_choice none" : "without tools",
                       stream ? ", streamed" : "", x.content.c_str(), x.names.c_str(), x.finish.c_str());
            }
        }
    }
    // 7. Where the engine's one-call stop meets the rest, in every family, plain and streamed. The request's passes
    // are the submissions with its salt.
    int salt_n = 0;
    const auto passes = [](Rig& rig, const std::string& salt) {
        std::vector<FakeEngine::Seen> mine;
        for (const FakeEngine::Seen& v : rig.engine->seen())
            if (v.cache_salt == salt) mine.push_back(v);
        return mine;
    };
    // One call at most in each family's own words, with a salt of its own.
    const auto one_call = [&](Family f, std::string& salt) {
        salt = "one-call-" + std::to_string(++salt_n);
        const std::string s = R"(, "cache_salt": ")" + salt + "\"";
        return (f == Family::messages ? std::string(R"("tool_choice": {"type": "auto", "disable_parallel_tool_use": true})")
                                      : std::string(R"("parallel_tool_calls": false)")) + s;
    };
    const std::string long_name(130, 'n');
    {
        // a. The first call goes out as text (--unknown-calls-as-text, or a name over 128 characters by default): the
        // next [TOOL_CALLS] opens the first call the client gets, and the engine writes on through it in the same pass
        // (RequestSpec::text_call, lever 70) and stops at the one after it.
        for (int as_text = 0; as_text < 2; ++as_text) {
            ServerConfig cfg;
            cfg.unknown_calls_as_text = as_text != 0;
            Rig rig(tok, fo, cfg);
            const std::string name = as_text ? "terminal" : long_name;
            for (const Family f : families) {
                for (int stream = 0; stream < 2; ++stream) {
                    std::string salt;
                    const Reply x = ask(rig, f, user(f, "List it. fake:callto=" + name + " fake:calls=3") + ", " + brief(f) + ", " +
                                                    tools(f, {"read_file", "search_files"}) + ", " + one_call(f, salt),
                                        stream != 0);
                    const std::vector<FakeEngine::Seen> ps = passes(rig, salt);
                    const bool one_pass = ps.size() == 1 && ps[0].one_call && ps[0].stopped_at_call;
                    ++requests;
                    expect(x.status == 200 && x.content == "[TOOL_CALLS]" + name + "[ARGS]{}" && x.names == "search_files" &&
                               x.finish == called(f) && one_pass,
                           "tool rules: one call after one that went out as text (%s, %s%s): text '%s', calls '%s', end %s, "
                           "%zu passes, one with one_call, ended by its stop at the second call the client would get: %s: %s",
                           as_text ? "--unknown-calls-as-text" : "a 130-character name", family_name(f), stream ? ", streamed" : "",
                           x.content.c_str(), x.names.c_str(), x.finish.c_str(), ps.size(), one_pass ? "yes" : "no", x.body.c_str());
                }
            }
            // At the cap right after that [TOOL_CALLS] there is no room for the call: the reply ends before it.
            if (as_text) {
                std::vector<int32_t> upto;
                tok.encode_with_special("[TOOL_CALLS]terminal[ARGS]{}[TOOL_CALLS]", upto);
                for (int stream = 0; stream < 2; ++stream) {
                    std::string salt;
                    const Reply x = ask(rig, Family::chat,
                                        user(Family::chat, "List it. fake:callto=terminal fake:calls=3") + R"(, "reasoning_effort": "low", )" +
                                            tools(Family::chat, {"read_file", "search_files"}) + ", " + one_call(Family::chat, salt) +
                                            R"(, "max_tokens": )" + std::to_string(upto.size()),
                                        stream != 0);
                    ++requests;
                    expect(x.status == 200 && x.content == "[TOOL_CALLS]terminal[ARGS]{}" && x.names.empty() && x.finish == "length" &&
                               x.completion == static_cast<int64_t>(upto.size()),
                           "tool rules: the cap at the [TOOL_CALLS] after a call that went out as text (max_tokens %zu%s): text "
                           "'%s', calls '%s', finish %s, completion_tokens %lld (the dropped [TOOL_CALLS] counted)",
                           upto.size(), stream ? ", streamed" : "", x.content.c_str(), x.names.c_str(), x.finish.c_str(),
                           static_cast<long long>(x.completion));
                }
            }
        }
    }
    {
        // b. Arguments that are no complete JSON value end only at the next [TOOL_CALLS], where the engine stops: the
        // call ends there, as written, and nothing opens after it. Also under a named choice (the forced opening).
        Rig rig(tok, fo);
        struct Case {
            const char* what;
            const char* directive;
            std::string want_args;
        };
        const Case cases[] = {{"a bare value", "fake:args=scalar", "42"},
                              {"broken JSON", "fake:args=broken", R"({"product": "fake",})"},
                              {"JSON with quotes that lack their backslashes (mended)", "fake:args=quotes", kMended}};
        for (const Case& c : cases) {
            for (int named = 0; named < 2; ++named) {
                for (const Family f : families) {
                    for (int stream = 0; stream < 2; ++stream) {
                        std::string salt;
                        std::string choice = one_call(f, salt);
                        if (named)   // a named choice alone: one call, the server's opening in the prompt
                            choice = std::string(f == Family::chat ? R"("tool_choice": {"type": "function", "function": {"name": "get_stock"}})"
                                                 : f == Family::messages ? R"("tool_choice": {"type": "tool", "name": "get_stock"})"
                                                                         : R"("tool_choice": {"type": "function", "name": "get_stock"})") +
                                     R"(, "cache_salt": ")" + salt + "\"";
                        const Reply x = ask(rig, f,
                                            user(f, std::string("Stock, price and delivery. fake:calls=3 ") + c.directive) + ", " + brief(f) +
                                                ", " + tools(f, {"get_stock", "get_price", "get_delivery"}) + ", " + choice,
                                            stream != 0);
                        // Messages' answer without streaming has no tool_use whose input is no JSON object: the call is
                        // the model's text there, and the answer ends as one without calls (writers.cpp); its stream
                        // shows the call as it was written.
                        const bool text = f == Family::messages && !stream && c.want_args != kMended;
                        ++requests;
                        expect(x.status == 200 && x.names == (text ? "" : "get_stock") &&
                                   x.finish == (text ? answered(f) : called(f)) &&
                                   x.content == (text ? "[TOOL_CALLS]get_stock[ARGS]" + c.want_args : std::string()) &&
                                   (text || x.args == c.want_args),
                               "tool rules: one call whose arguments are %s (%s, %s%s): calls '%s', arguments '%s', end %s, "
                               "text '%s': %s",
                               c.what, named ? "named" : "one call", family_name(f), stream ? ", streamed" : "", x.names.c_str(),
                               x.args.c_str(), x.finish.c_str(), x.content.c_str(), x.body.c_str());
                    }
                }
            }
        }
    }
    {
        // c. An [ARGS] before the first call is text (no call is open), so the engine does not stop at the call's own
        // [TOOL_CALLS]: the text, then the first call.
        Rig rig(tok, fo);
        for (const Family f : families) {
            for (int stream = 0; stream < 2; ++stream) {
                std::string salt;
                const Reply x = ask(rig, f, user(f, "Stock, price and delivery. fake:calls=3 fake:strayargs") + ", " + brief(f) + ", " +
                                                tools(f, {"get_stock", "get_price", "get_delivery"}) + ", " + one_call(f, salt),
                                    stream != 0);
                const std::vector<FakeEngine::Seen> ps = passes(rig, salt);
                ++requests;
                expect(x.status == 200 && x.content == "Plan:[ARGS]" && x.names == "get_stock" && x.finish == called(f) &&
                           ps.size() == 1 && ps[0].stopped_at_call,
                       "tool rules: an [ARGS] in the text before the call (%s%s): text '%s', calls '%s', end %s, %zu passes (the "
                       "engine stopped at the second call: %s): %s",
                       family_name(f), stream ? ", streamed" : "", x.content.c_str(), x.names.c_str(), x.finish.c_str(), ps.size(),
                       ps.size() == 1 && ps[0].stopped_at_call ? "yes" : "no", x.body.c_str());
            }
        }
    }
    {
        // d. A pass of the server's (the thinking cut at its budget, without the engine's ThinkControl) keeps one_call.
        fo.think_control = false;
        Rig rig(tok, fo);
        for (const Family f : families) {
            const std::string effort = f == Family::chat       ? R"("max_tokens": 400, "reasoning_effort": "high")"
                                       : f == Family::messages ? R"("model": "x", "max_tokens": 400, "thinking": {"type": "enabled", "budget_tokens": 16})"
                                                               : R"("model": "x", "max_output_tokens": 400, "reasoning": {"effort": "high"})";
            for (int stream = 0; stream < 2; ++stream) {
                std::string salt;
                const Reply x = ask(rig, f, user(f, "Stock, price and delivery. fake:calls=3 fake:think=300") + ", " + effort + ", " +
                                                tools(f, {"get_stock", "get_price", "get_delivery"}) + ", " + one_call(f, salt),
                                    stream != 0);
                const std::vector<FakeEngine::Seen> ps = passes(rig, salt);
                const bool told = ps.size() >= 2 && std::all_of(ps.begin(), ps.end(), [](const FakeEngine::Seen& v) { return v.one_call; });
                ++requests;
                expect(x.status == 200 && x.names == "get_stock" && x.finish == called(f) && told,
                       "tool rules: one call after the server's thinking pass (%s%s): calls '%s', end %s, %zu passes, one_call on "
                       "every pass: %s: %s",
                       family_name(f), stream ? ", streamed" : "", x.names.c_str(), x.finish.c_str(), ps.size(), told ? "yes" : "no",
                       x.body.c_str());
            }
        }
        // e. Without tools (none sent, or tool_choice none) no call can count: the engine is not asked to stop.
        for (int none = 0; none < 2; ++none) {
            std::string salt;
            const std::string fields = user(Family::chat, "Nothing to call.") + R"(, "reasoning_effort": "low", )" +
                                       (none ? tools(Family::chat, {"get_stock"}) + R"(, "tool_choice": "none", )" : std::string()) +
                                       one_call(Family::chat, salt);
            const Reply x = ask(rig, Family::chat, fields, false);
            const std::vector<FakeEngine::Seen> ps = passes(rig, salt);
            ++requests;
            expect(x.status == 200 && ps.size() == 1 && !ps[0].one_call,
                   "tool rules: parallel_tool_calls false %s: one_call to the engine %s", none ? "under tool_choice none" : "without tools",
                   ps.size() == 1 && !ps[0].one_call ? "off" : "on (or not one pass)");
        }
    }
    {
        // f. A call written name{...} without [ARGS] (the parser's fallback), then a second call: the engine's stop
        // needs the [ARGS], so it writes on to the end; the server ends the first call at the second's [TOOL_CALLS] all
        // the same, with arguments that are no JSON as with JSON (cut as soon as they are complete).
        fo.think_control = false;
        Rig rig(tok, fo);
        struct Case {
            const char* what;
            const char* directive;
            std::string want_args;
            bool json;
        };
        const Case cases[] = {{"broken JSON", " fake:args=broken", R"({"product": "fake",})", false},
                              {"JSON with quotes that lack their backslashes (mended)", " fake:args=quotes", kMended, true},
                              {"JSON", "", R"({"product": "fake"})", true}};
        for (const Case& c : cases) {
            for (const Family f : families) {
                for (int stream = 0; stream < 2; ++stream) {
                    std::string salt;
                    const Reply x = ask(rig, f, user(f, std::string("Stock and price. fake:calls=2 fake:noargs") + c.directive) +
                                                    ", " + brief(f) + ", " + tools(f, {"get_stock", "get_price", "get_delivery"}) +
                                                    ", " + one_call(f, salt),
                                        stream != 0);
                    const std::vector<FakeEngine::Seen> ps = passes(rig, salt);
                    const bool text = f == Family::messages && !stream && !c.json;
                    ++requests;
                    expect(x.status == 200 && x.names == (text ? "" : "get_stock") && x.finish == (text ? answered(f) : called(f)) &&
                               x.content == (text ? "[TOOL_CALLS]get_stock[ARGS]" + c.want_args : std::string()) &&
                               (text || x.args == c.want_args) && ps.size() == 1 && !ps[0].stopped_at_call,
                           "tool rules: one call written name{...} without [ARGS], %s (%s%s): calls '%s', arguments '%s', end %s, "
                           "text '%s', %zu passes, the engine's stop %s: %s",
                           c.what, family_name(f), stream ? ", streamed" : "", x.names.c_str(), x.args.c_str(), x.finish.c_str(),
                           x.content.c_str(), ps.size(), !ps.empty() && ps[0].stopped_at_call ? "used (it needs [ARGS])" : "not used",
                           x.body.c_str());
                }
            }
        }

        // g. A pass that starts at the server's own [TOOL_CALLS] (tool_choice required, the model answered with text
        // first): the engine starts in the call's name, so it stops at the second call's [TOOL_CALLS] (two calls: a
        // start outside a call would let it pass that one, and there is no third to stop at).
        for (int stream = 0; stream < 2; ++stream) {
            std::string salt;
            const Reply x = ask(rig, Family::chat,
                                user(Family::chat, "Stock and price. fake:calls=2 fake:nocall") + ", " + brief(Family::chat) +
                                    ", " + kThree + R"(, "tool_choice": "required", )" + one_call(Family::chat, salt),
                                stream != 0);
            const std::vector<FakeEngine::Seen> ps = passes(rig, salt);
            const bool from_call = ps.size() == 2 && !ps[1].ids.empty() && ps[1].ids.back() == text::tekken::kToolCalls &&
                                   ps[1].one_call && ps[1].stopped_at_call;
            ++requests;
            expect(x.status == 200 && x.names == "get_stock" && x.finish == "tool_calls" && x.content.empty() && from_call,
                   "tool rules: one call in a pass from the server's [TOOL_CALLS] (required%s): calls '%s', end %s, text '%s', "
                   "%zu passes, the second ended by the stop at the next call: %s",
                   stream ? ", streamed" : "", x.names.c_str(), x.finish.c_str(), x.content.c_str(), ps.size(), from_call ? "yes" : "no");
        }
    }
    {
        // h. An engine that ignores one_call (it may): the server's side alone keeps the rule. The [TOOL_CALLS] after
        // calls that went out as text is held and given to the parser with the next id, in the same pass; a call whose
        // arguments are no JSON ends at the next [TOOL_CALLS].
        FakeOptions ignoring = fo;
        ignoring.ignore_one_call = true;
        ServerConfig cfg;
        cfg.unknown_calls_as_text = true;
        Rig rig(tok, ignoring, cfg);
        for (const Family f : families) {
            for (int stream = 0; stream < 2; ++stream) {
                std::string salt;
                const Reply x = ask(rig, f, user(f, "List it. fake:callto=terminal fake:calls=3") + ", " + brief(f) + ", " +
                                                tools(f, {"read_file", "search_files"}) + ", " + one_call(f, salt),
                                    stream != 0);
                const std::vector<FakeEngine::Seen> ps = passes(rig, salt);
                ++requests;
                expect(x.status == 200 && x.content == "[TOOL_CALLS]terminal[ARGS]{}" && x.names == "search_files" &&
                           x.finish == called(f) && ps.size() == 1 && ps[0].one_call && !ps[0].stopped_at_call,
                       "tool rules: one call after one that went out as text, the engine ignoring one_call (%s%s): text '%s', "
                       "calls '%s', end %s, %zu passes: %s",
                       family_name(f), stream ? ", streamed" : "", x.content.c_str(), x.names.c_str(), x.finish.c_str(), ps.size(),
                       x.body.c_str());
            }
        }
        for (int stream = 0; stream < 4; ++stream) {
            const bool quotes = stream >= 2;
            std::string salt;
            const Reply x = ask(rig, Family::chat,
                                user(Family::chat, std::string("Stock, price and delivery. fake:calls=3 fake:args=") + (quotes ? "quotes" : "broken")) +
                                    ", " + brief(Family::chat) + ", " + kThree + ", " + one_call(Family::chat, salt),
                                stream % 2 != 0);
            ++requests;
            expect(x.status == 200 && x.names == "get_stock" && x.args == (quotes ? kMended : R"({"product": "fake",})") &&
                       x.finish == "tool_calls" && x.content.empty(),
                   "tool rules: one call whose arguments are broken JSON%s, the engine ignoring one_call (%s): calls '%s', "
                   "arguments '%s', end %s, text '%s'",
                   quotes ? " (mended)" : "", stream % 2 ? "streamed" : "plain", x.names.c_str(), x.args.c_str(), x.finish.c_str(),
                   x.content.c_str());
        }
    }
    {
        // i. Arguments whose quotes lack their backslashes, where the reply goes on: the next call of the reply (auto,
        // required), and the end of the reply (the only call). Cut by the cap they stay as the model wrote them.
        Rig rig(tok, fo);
        for (const Family f : families) {
            for (int required = 0; required < 2; ++required) {
                for (int calls = 1; calls <= 2; ++calls) {
                    for (int stream = 0; stream < 2; ++stream) {
                        const std::string choice = !required                ? ""
                                                   : f == Family::messages ? R"(, "tool_choice": {"type": "any"})"
                                                                            : R"(, "tool_choice": "required")";
                        const Reply x = ask(rig, f,
                                            user(f, "Stock and price. fake:args=quotes fake:calls=" + std::to_string(calls)) + ", " + brief(f) +
                                                ", " + tools(f, {"get_stock", "get_price", "get_delivery"}) + choice,
                                            stream != 0);
                        ++requests;
                        expect(x.status == 200 && x.names == (calls == 1 ? "get_stock" : "get_stock,get_price") && x.finish == called(f) &&
                                   x.args == kMended && x.content.empty(),
                               "tool rules: %d call(s), the first with quotes that lack their backslashes (%s, %s%s): calls '%s', "
                               "arguments '%s', end %s, text '%s': %s",
                               calls, required ? "required" : "auto", family_name(f), stream ? ", streamed" : "", x.names.c_str(),
                               x.args.c_str(), x.finish.c_str(), x.content.c_str(), x.body.c_str());
                    }
                }
            }
        }
        std::vector<int32_t> cut;
        tok.encode_with_special(R"([TOOL_CALLS]get_stock[ARGS]{"product": "a "fake" o)", cut);
        for (int stream = 0; stream < 2; ++stream) {
            const Reply x = ask(rig, Family::chat,
                                user(Family::chat, "Stock. fake:args=quotes") + R"(, "reasoning_effort": "low", "max_tokens": )" +
                                    std::to_string(cut.size()) + ", " + kThree,
                                stream != 0);
            ++requests;
            const std::string_view wrote = R"({"product": "a "fake" one"})";
            // without streaming a call the cap cut is left out, whatever its arguments (generate.cpp)
            const bool shown = stream ? x.names == "get_stock" && x.args.size() > 18 && wrote.starts_with(x.args) : x.names.empty();
            expect(x.status == 200 && x.finish == "length" && shown,
                   "tool rules: quotes that lack their backslashes, cut by the cap (%s): calls '%s', arguments '%s', end %s: %s",
                   stream ? "streamed" : "plain", x.names.c_str(), x.args.c_str(), x.finish.c_str(), x.body.c_str());
        }
    }

    // 8. A [TOOL_CALLS] in the thinking (fake:thinkcall=NAME opens the thinking with a call): thinking text where the
    // request forces its call after the thinking (tool_choice required) or offers no tools, so the thinking goes on:
    // its budget counts on, reasoning_tokens counts all of it, and the forced call comes after it. Both ways of ending
    // the thinking (the server's passes, the engine's ThinkControl).
    for (int engine_think = 0; engine_think < 2; ++engine_think) {
        FakeOptions tf = fo;
        tf.think_control = engine_think != 0;
        Rig rig(tok, tf);
        const char* how = engine_think ? ", ThinkControl" : "";
        for (int parallel = 0; parallel < 2; ++parallel) {
            for (int stream = 0; stream < 2; ++stream) {
                std::string salt = "thinkcall-" + std::to_string(++salt_n);
                const Reply x = ask(rig, Family::chat,
                                    user(Family::chat, "Stock. fake:thinkcall=get_price fake:think=8") + R"(, "max_tokens": 400, )" +
                                        kThree + R"(, "tool_choice": "required", "reasoning_effort": "high", "cache_salt": ")" + salt +
                                        "\"" + (parallel ? "" : R"(, "parallel_tool_calls": false)"),
                                    stream != 0);
                const std::vector<FakeEngine::Seen> ps = passes(rig, salt);
                const bool kept = ps.size() == 1 && !ps[0].think_calls;
                ++requests;
                expect(x.status == 200 && x.names == "get_stock" && x.finish == "tool_calls" &&
                           x.reasoning.starts_with("[TOOL_CALLS]get_price[ARGS]{}") && kept,
                       "tool rules: a call in the thinking under tool_choice required (%s%s%s): calls '%s', end %s, reasoning "
                       "'%.60s', %zu passes, think_calls %s: %s",
                       parallel ? "parallel" : "parallel_tool_calls false", stream ? ", streamed" : "", how, x.names.c_str(),
                       x.finish.c_str(), x.reasoning.c_str(), ps.size(), ps.empty() ? "-" : ps[0].think_calls ? "true" : "false",
                       x.body.c_str());
            }
        }
        // The model answers with text after such thinking (fake:nocall): the call is still due, so the server writes
        // the [TOOL_CALLS] in place of the text, and the call is the turn's first.
        for (int stream = 0; stream < 2; ++stream) {
            const Reply x = ask(rig, Family::chat,
                                user(Family::chat, "Stock. fake:thinkcall=get_price fake:think=8 fake:nocall") +
                                    R"(, "max_tokens": 400, )" + kThree + R"(, "tool_choice": "required", "reasoning_effort": "high")",
                                stream != 0);
            ++requests;
            expect(x.status == 200 && x.names == "get_stock" && x.finish == "tool_calls" && x.content.empty() &&
                       x.reasoning.starts_with("[TOOL_CALLS]get_price[ARGS]{}"),
                   "tool rules: a call in the thinking, then text, under tool_choice required (%s%s): calls '%s', end %s, "
                   "text '%.40s', reasoning '%.40s'",
                   stream ? "streamed" : "plain", how, x.names.c_str(), x.finish.c_str(), x.content.c_str(), x.reasoning.c_str());
        }
        // Without tools: the budget (8 tokens) counts the call's tokens and ends the thinking with the wrap-up; the
        // answer is the answer; Responses counts every token of the thinking.
        std::vector<int32_t> call_ids;
        tok.encode_with_special("[TOOL_CALLS]terminal[ARGS]{}", call_ids);
        std::string_view wrap = chat::kWrapUpText;   // its leading newlines are thinking text too
        wrap.remove_prefix(wrap.find_first_not_of('\n'));
        for (int stream = 0; stream < 2; ++stream) {
            const Reply x = ask(rig, Family::chat,
                                user(Family::chat, "Hi. fake:thinkcall=terminal fake:think=30") +
                                    R"(, "max_tokens": 400, "reasoning_effort": "high", "reasoning_budget_tokens": 8)",
                                stream != 0);
            ++requests;
            expect(x.status == 200 && x.names.empty() && x.finish == "stop" && x.reasoning.starts_with("[TOOL_CALLS]terminal[ARGS]{}") &&
                       x.reasoning.ends_with(wrap) && x.content.starts_with("Fake reply"),
                   "tool rules: a call in the thinking without tools, budget 8 (%s%s): reasoning '%s', text '%.40s', end %s",
                   stream ? "streamed" : "plain", how, x.reasoning.c_str(), x.content.c_str(), x.finish.c_str());
            const Reply r = ask(rig, Family::responses,
                                user(Family::responses, "Hi. fake:thinkcall=terminal fake:think=30") +
                                    R"(, "model": "x", "max_output_tokens": 400, "reasoning": {"effort": "high"})",
                                stream != 0);
            const auto want = static_cast<int64_t>(call_ids.size()) + 30 + 2;   // [THINK] .. [/THINK], both counted
            ++requests;
            expect(r.status == 200 && r.reasoning_tokens == want && r.names.empty() && r.content.starts_with("Fake reply"),
                   "tool rules: reasoning_tokens with a call in the thinking, no tools (responses%s%s): %lld, want %lld, text "
                   "'%.40s'",
                   stream ? ", streamed" : "", how, static_cast<long long>(r.reasoning_tokens), static_cast<long long>(want),
                   r.content.c_str());
        }
    }

    // 9. A call that goes out as text keeps the text around it, white space included (scripted: the fake writes no call
    // without [AVAILABLE_TOOLS]).
    {
        Rig rig(tok, fo);
        const std::string written = "Let me look.\n\n[TOOL_CALLS]terminal[ARGS]{\"cmd\": \"ls\"}\n\nDone.";
        const std::string fields = user(Family::chat, "around the text") + ", " + brief(Family::chat);
        const J req("{" + fields + "}");
        chat::Encoder enc(tok);
        chat::Prompt pr;
        std::string err;
        expect(enc.encode(req.root(), pr, &err), "tool rules: the scripted prompt encodes: %s", err.c_str());
        std::vector<int32_t> reply;
        tok.encode_with_special(written, reply);
        reply.push_back(text::tekken::kEos);
        rig.engine->script(pr.ids, reply);
        for (int stream = 0; stream < 2; ++stream) {
            const Reply x = ask(rig, Family::chat, fields, stream != 0);
            ++requests;
            expect(x.status == 200 && x.names.empty() && x.finish == "stop" && x.content == written,
                   "tool rules: the text around a call that went out as text (%s): '%s', calls '%s', end %s",
                   stream ? "streamed" : "plain", x.content.c_str(), x.names.c_str(), x.finish.c_str());
        }
    }

    // 10. Lever 70: after a call that went out as text the engine stands where the parser stands
    // (RequestSpec::text_call), scripted with names that are no tool names (spaces), text by default.
    {
        // The engine's ThinkControl (think_control on) and the server's passes (off): the thinking a text call came
        // from goes on, so its budget counts on (8 tokens: the wrap-up long before "twenty") and the answer follows.
        const std::string wrote = "[THINK]Let me see[TOOL_CALLS]not a tool[ARGS]{} one two three four five six seven eight nine ten "
                                  "eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty[/THINK]The answer.";
        std::string_view wrap = chat::kWrapUpText;
        wrap.remove_prefix(wrap.find_first_not_of('\n'));
        for (int engine_think = 0; engine_think < 2; ++engine_think) {
            FakeOptions tf = fo;
            tf.think_control = engine_think != 0;
            Rig rig(tok, tf);
            const std::string fields = user(Family::chat, "text call in the thinking") + R"(, "max_tokens": 400, )" + kThree +
                                       R"(, "reasoning_effort": "high", "reasoning_budget_tokens": 8)";
            const J req("{" + fields + "}");
            chat::Encoder enc(tok);
            chat::Prompt pr;
            std::string err;
            expect(enc.encode(req.root(), pr, &err), "tool rules: the scripted prompt encodes: %s", err.c_str());
            std::vector<int32_t> reply;
            tok.encode_with_special(wrote, reply);
            reply.push_back(text::tekken::kEos);
            rig.engine->script(pr.ids, reply);
            for (int stream = 0; stream < 2; ++stream) {
                const Reply x = ask(rig, Family::chat, fields, stream != 0);
                ++requests;
                // the server's own pass after the wrap-up has no script: the fake's default answer there (a call)
                const bool answer = !engine_think || (x.content == "The answer." && x.names.empty() && x.finish == "stop");
                expect(x.status == 200 && x.reasoning.starts_with("Let me see[TOOL_CALLS]not a tool[ARGS]{} one") && x.reasoning.ends_with(wrap) &&
                           x.reasoning.find("twenty") == std::string::npos && answer,
                       "tool rules: the budget after a call in the thinking that went out as text (%s%s): reasoning '%s', text "
                       "'%.40s', calls '%s', end %s",
                       engine_think ? "ThinkControl" : "the server's passes", stream ? ", streamed" : "", x.reasoning.c_str(),
                       x.content.c_str(), x.names.c_str(), x.finish.c_str());
            }
        }

        // parallel_tool_calls false: the text call, a thinking, then two calls. The engine's stop takes the second
        // call's [TOOL_CALLS], not the first's: one pass, which the stop ends. Under tool_choice required (the row's
        // case) a [TOOL_CALLS] in that thinking is thinking text (RequestSpec::think_calls false), and no stop either.
        Rig rig(tok, fo);
        for (int required = 0; required < 2; ++required) {
            const std::string salt = "text-call-" + std::to_string(++salt_n);
            const std::string fields = user(Family::chat, required ? "text call, then the required call" : "text call, then calls") +
                                       R"(, "max_tokens": 400, )" + kThree +
                                       R"(, "reasoning_effort": "high", "parallel_tool_calls": false, "cache_salt": ")" + salt + "\"" +
                                       (required ? R"(, "tool_choice": "required")" : "");
            const std::string thought = required ? "Now the call itself.[TOOL_CALLS]get_stock" : "Now the call itself.";
            const J req("{" + fields + "}");
            chat::Encoder enc(tok);
            chat::Prompt pr;
            std::string err;
            expect(enc.encode(req.root(), pr, &err), "tool rules: the scripted prompt encodes: %s", err.c_str());
            std::vector<int32_t> reply;
            tok.encode_with_special("[TOOL_CALLS]I will check the stock first[ARGS]{}[THINK]" + thought +
                                        "[/THINK][TOOL_CALLS]get_stock[ARGS]{\"product\": \"x\"}[TOOL_CALLS]get_price[ARGS]{\"product\": \"x\"}",
                                    reply);
            reply.push_back(text::tekken::kEos);
            rig.engine->script(pr.ids, reply);
            for (int stream = 0; stream < 2; ++stream) {
                const size_t before = passes(rig, salt).size();
                const Reply x = ask(rig, Family::chat, fields, stream != 0);
                const std::vector<FakeEngine::Seen> ps = passes(rig, salt);
                const bool one = ps.size() == before + 1 && ps.back().one_call && ps.back().stopped_at_call;
                ++requests;
                expect(x.status == 200 && x.names == "get_stock" && x.args == R"({"product": "x"})" && x.finish == "tool_calls" &&
                           x.content == "[TOOL_CALLS]I will check the stock first[ARGS]{}" && x.reasoning == thought && one,
                       "tool rules: one call after a text call and a thinking (%s%s): calls '%s', arguments '%s', end %s, text "
                       "'%s', reasoning '%s', %zu passes, ended by the stop at the second call: %s: %s",
                       required ? "required" : "auto", stream ? ", streamed" : "", x.names.c_str(), x.args.c_str(), x.finish.c_str(),
                       x.content.c_str(), x.reasoning.c_str(), ps.size() - before, one ? "yes" : "no", x.body.c_str());
            }
        }
    }
    clock.report("tool rules", std::to_string(requests) +
                                   " requests: auto and required let 3 calls through (required with one tool too), "
                                   "parallel_tool_calls false and disable_parallel_tool_use keep 1 and the next turn continues "
                                   "the cache, named keeps 1; an unknown tool a call in every family, text with "
                                   "--unknown-calls-as-text, without tools or under tool_choice none; the one-call stop after "
                                   "text, at the cap, after arguments that are no JSON, after a stray [ARGS], after name{...}, on "
                                   "the server's passes, ignored by the engine; calls in the thinking; text around a text call; "
                                   "after a text call the budget and the stop as the parser reads it (lever 70)");
}

}  // namespace fp4::server::test
