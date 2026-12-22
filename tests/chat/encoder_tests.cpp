// encoder_tests.cpp - the encoder's own rules beyond chat_ref (docs/nano/11-chat.md section 3, src/chat/README.md):
// effort spellings, tool_choice, response formats, refused requests, the continued last message, argument
// normalization, turns, the segment cache and encoding from several threads at once.
#include <cstdio>
#include <algorithm>
#include <string>
#include <thread>

#include "src/chat/media.h"
#include "tests/chat/check.h"

namespace fp4::chat::test {

namespace {

struct Run {
    const text::Tokenizer& tok;
    Encoder enc;
    Prompt p;
    std::string error;
    std::string body;   // the request's text: the tree and the prompt's tools keep views into it
    json::Document doc;
    explicit Run(const text::Tokenizer& t) : tok(t), enc(t) {}

    // Encodes a request; false (with error set) if refused or not JSON.
    bool encode(std::string_view request) {
        error.clear();
        body.assign(request);
        if (!doc.parse(body)) {
            error = "the test request is no JSON";
            return false;
        }
        EncodeOptions eo;
        eo.want_text = true;
        return enc.encode(doc.root(), p, &error, eo);
    }
    // The prompt text of a request, or "ERROR: ..." if refused.
    std::string text(std::string_view request) { return encode(request) ? p.text : "ERROR: " + error; }
};

constexpr std::string_view kUser = R"("messages": [{"role": "user", "content": "Hi"}])";
constexpr std::string_view kTool =
    R"("tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}])";

std::string settings(std::string_view effort) {
    return "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"" + std::string(effort) + "\"}[/MODEL_SETTINGS][INST]Hi[/INST]";
}

}  // namespace

void test_encoder(const text::Tokenizer& tok) {
    const long long before = g_tally.fails, checks = g_tally.checks;
    Run r(tok);
    const auto same = [&](std::string_view request, std::string_view want, const char* what) {
        const std::string got = r.text(request);
        expect(got == want, "encoder %s:\n    got  %s\n    want %s", what, got.c_str(), std::string(want).c_str());
    };
    const auto refused = [&](std::string_view request, std::string_view words, const char* what) {
        const bool ok = r.encode(request);
        expect(!ok && r.error.find(words) != std::string::npos, "encoder %s: %s", what,
               ok ? "accepted" : ("error '" + r.error + "' lacks '" + std::string(words) + "'").c_str());
    };
    const std::string u(kUser);

    // ---- effort: every spelling onto low / high / max ----
    same("{" + u + "}", settings("high"), "default effort");
    for (const char* w : {"none", "minimal", "low", "LOW", " low "}) {
        same("{" + u + R"(, "reasoning_effort": ")" + w + "\"}", settings("low"), w);
        expect(r.p.effort == Effort::off || r.p.effort == Effort::low, "encoder: %s is not off/low", w);
    }
    for (const char* w : {"medium", "high"}) same("{" + u + R"(, "reasoning_effort": ")" + w + "\"}", settings("high"), w);
    for (const char* w : {"xhigh", "max"}) same("{" + u + R"(, "reasoning_effort": ")" + w + "\"}", settings("max"), w);
    same("{" + u + R"(, "enable_thinking": false})", settings("low"), "enable_thinking false");
    same("{" + u + R"(, "chat_template_kwargs": {"enable_thinking": false}})", settings("low"), "kwargs enable_thinking");
    same("{" + u + R"(, "chat_template_kwargs": {"reasoning_effort": "max"}})", settings("max"), "kwargs effort");
    same("{" + u + R"(, "reasoning": {"effort": "low"}})", settings("low"), "Responses reasoning.effort");
    same("{" + u + R"(, "reasoning_budget": 0})", settings("low"), "reasoning_budget 0");
    same("{" + u + R"(, "reasoning_budget": -1})", settings("max"), "reasoning_budget -1");
    refused("{" + u + R"(, "reasoning_effort": "turbo"})", "unknown reasoning effort", "unknown effort");
    {
        EncoderOptions o;
        o.default_effort = Effort::xhigh;
        Encoder e(tok, o);
        json::Document d;
        const std::string body = "{" + u + "}";   // the tree keeps views into it
        d.parse(body);
        EncodeOptions eo;
        eo.want_text = true;
        expect(e.encode(d.root(), r.p, &r.error, eo) && r.p.text == settings("max"), "encoder: default_effort option");
    }
    expect(effort_name(Effort::off) == "low" && effort_name(Effort::low) == "low" && effort_name(Effort::high) == "high" &&
               effort_name(Effort::xhigh) == "max",
           "encoder: effort_name");

    // ---- tools and tool_choice ----
    const std::string tools_block = "<s>[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", "
                                    "\"description\": \"\", \"parameters\": {\"type\": \"object\"}}}][/AVAILABLE_TOOLS]";
    same("{" + u + ", " + std::string(kTool) + "}", tools_block + settings("high").substr(3), "tool, description filled");
    expect(r.p.tools.size() == 1 && r.p.tools[0].name == "get_weather" && r.p.tool_choice == ToolChoice::automatic,
           "encoder: Prompt::tools");
    same("{" + u + ", " + std::string(kTool) + R"(, "tool_choice": "none"})", settings("high"), "tool_choice none");
    expect(r.p.tools.empty() && r.p.tool_choice == ToolChoice::none, "encoder: tool_choice none empties Prompt::tools");
    expect(r.encode("{" + u + ", " + std::string(kTool) + R"(, "tool_choice": "required"})") &&
               r.p.tool_choice == ToolChoice::required && r.p.forced_tool == "get_weather",
           "encoder: required with one tool forces it");
    expect(r.encode("{" + u + ", " + std::string(kTool) +
                    R"(, "tool_choice": {"type": "function", "function": {"name": "get_weather"}}})") &&
               r.p.tool_choice == ToolChoice::named && r.p.forced_tool == "get_weather",
           "encoder: a named tool");
    refused("{" + u + ", " + std::string(kTool) + R"(, "tool_choice": {"type": "function", "function": {"name": "x"}}})",
            "no tool named", "a named tool that is not offered");
    refused("{" + u + R"(, "tool_choice": "required"})", "at least one tool", "required without tools");
    refused("{" + u + R"(, "tool_choice": "sometimes"})", "tool_choice", "unknown tool_choice");
    refused("{" + u + R"(, "tools": [{"type": "function", "function": {"description": "x"}}]})", "no name", "nameless tool");
    refused("{" + u + R"(, "tools": [{"type": "function", "function": {"name": "a", "parameters": [1]}}]})", "parameters",
            "parameters not an object");
    expect(Encoder::forced_opening("get_weather") == "[TOOL_CALLS]get_weather[ARGS]" &&
               Encoder::forced_opening("") == "[TOOL_CALLS]",
           "encoder: forced_opening text");
    {
        std::vector<TokenId> a, b;
        Encoder::forced_opening_ids(tok, "get_weather", a);
        tok.encode_with_special(Encoder::forced_opening("get_weather"), b);
        expect(a == b && a.size() >= 3 && a.front() == text::tekken::kToolCalls && a.back() == text::tekken::kArgs,
               "encoder: forced_opening_ids are the text's ids");
    }

    // ---- response formats ----
    same("{" + u + R"(, "response_format": {"type": "text"}})", settings("high"), "response_format text");
    same("{" + u + R"(, "response_format": {"type": "json_schema", "json_schema": {"name": "o", "schema": {"type": "object", "properties": {"z": {}, "a": {}}}}}, "reasoning_effort": "low"})",
         "<s>[MODEL_SETTINGS]{\"json_schema\": {\"type\": \"object\", \"properties\": {\"z\": {}, \"a\": {}}}, "
         "\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Hi[/INST]",
         "json_schema keeps the schema's key order");
    refused("{" + u + R"(, "response_format": {"type": "json_schema", "json_schema": {"name": "o"}}})", "schema",
            "json_schema without schema");
    refused("{" + u + R"(, "response_format": {"type": "yaml"}})", "unknown type", "unknown response format");

    // ---- image parts ----
    const bool image_encoded =
        r.encode(R"({"messages": [{"role": "user", "content": [{"type": "text", "text": "Look"}, {"type": "image_url", "image_url": {"url": "x"}}]}]})");
    expect(image_encoded && r.p.media.size() == 1 && r.p.media[0].kind == MediaKind::image &&
               r.p.ids[r.p.media[0].token] == text::tekken::kPad && r.p.text.find("Look<pad>") != std::string::npos,
           "encoder: an image part becomes a Nano <pad> placeholder (%s)", r.error.c_str());
    if (image_encoded && r.p.media.size() == 1) {
        const MediaShape shape{1, 2, 3, {}};
        std::vector<MediaSpan> spans;
        std::string error;
        const bool expanded = expand_mistral_media(r.p, std::span<const MediaShape>(&shape, 1), tok, spans, &error);
        expect(expanded &&
                   spans.size() == 1 && spans[0].gh == 2 && spans[0].gw == 3,
               "media expansion: one span for the merged image grid (%s)", error.c_str());
        const int32_t expected[] = {text::tekken::kImg, text::tekken::kImg, text::tekken::kImg,
                                    text::tekken::kImgBreak, text::tekken::kImg, text::tekken::kImg,
                                    text::tekken::kImg, text::tekken::kImgEnd};
        expect(expanded && spans.size() == 1 && r.p.media[0].token == spans[0].cell &&
                   std::equal(std::begin(expected), std::end(expected), r.p.ids.begin() + spans[0].cell),
               "media expansion: [IMG] rows, row break, and terminal [IMG_END]");
    }
    const bool video_encoded =
        r.encode(R"({"messages": [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "x"}}, {"type": "image_url", "image_url": {"url": "y"}}]}]})");
    expect(video_encoded && r.p.media.size() == 2 && r.p.media[0].kind == MediaKind::video &&
               r.p.media[1].kind == MediaKind::image &&
               r.p.ids[r.p.media[0].token] == text::tekken::kPad,
           "encoder: a video part becomes a Nano <pad> placeholder (%s)", r.error.c_str());
    if (video_encoded && r.p.media.size() == 2) {
        const std::vector<std::string> stamps = {"<0.0 seconds>", "<0.5 seconds>"};
        const MediaShape shapes[] = {{2, 2, 3, std::span<const std::string>(stamps)}, {1, 1, 1, {}}};
        std::vector<MediaSpan> spans;
        std::string error;
        const bool expanded = expand_mistral_media(r.p, shapes, tok, spans, &error);
        expect(expanded && spans.size() == 3 && spans[0].media == 0 && spans[0].group == 0 &&
                   spans[1].media == 0 && spans[1].group == 1 && spans[2].media == 1 &&
                   spans[0].gh == 2 && spans[0].gw == 3 && spans[0].cell < spans[1].cell &&
                   spans[1].cell < spans[2].cell,
               "media expansion: timestamped frames and following image spans stay in order (%s)", error.c_str());
        std::vector<TokenId> expected;
        for (const std::string& stamp : stamps) {
            tok.encode_with_special(stamp, expected);
            expected.insert(expected.end(), 3, tok.special_id("[IMG]"));
            expected.push_back(tok.special_id("[IMG_BREAK]"));
            expected.insert(expected.end(), 3, tok.special_id("[IMG]"));
            expected.push_back(tok.special_id("[IMG_END]"));
        }
        expected.push_back(tok.special_id("[IMG]"));
        expected.push_back(tok.special_id("[IMG_END]"));
        std::vector<TokenId> first_stamp;
        tok.encode_with_special(stamps[0], first_stamp);
        const size_t start = expanded && spans.size() == 3 && spans[0].cell >= first_stamp.size()
                                 ? spans[0].cell - first_stamp.size()
                                 : 0;
        expect(expanded && spans.size() == 3 && spans[0].cell >= first_stamp.size() &&
                   start + expected.size() <= r.p.ids.size() &&
                   std::equal(expected.begin(), expected.end(), r.p.ids.begin() + static_cast<std::ptrdiff_t>(start)) &&
                   r.p.media[0].token == spans[0].cell && r.p.media[1].token == spans[2].cell,
               "media expansion: timestamps and image markers are ordered per frame and media part");
    }
    refused(R"({"messages": [{"role": "system", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]})",
            "user message", "an image outside a user message");
    refused(R"({"messages": [{"role": "system", "content": [{"type": "thinking", "thinking": "x"}]}, {"role": "user", "content": "Hi"}]})",
            "assistant message", "thinking in a system message");
    refused(R"({"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "reasoning_content": "a", "reasoning": "b", "content": "x"}, {"role": "user", "content": "y"}]})",
            "differ", "reasoning_content and reasoning differ");
    refused(R"({"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "reasoning": "a", "content": [{"type": "thinking", "thinking": "b"}]}, {"role": "user", "content": "y"}]})",
            "both", "thinking twice");
    refused(R"({"messages": []})", "non-empty", "no messages");
    refused(R"({"messages": [{"role": "robot", "content": "Hi"}]})", "unsupported message role", "an unknown role");
    refused(R"({"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "{}"}}]}]})",
            "tool calls", "a last assistant message with calls");
    refused(R"([1, 2])", "JSON object", "not an object");

    // ---- messages ----
    same(R"({"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "reasoning": "r", "content": "x"}, {"role": "user", "content": "y"}], "reasoning_effort": "low"})",
         settings("low") + "[THINK]r[/THINK]x</s>[INST]y[/INST]", "vLLM's reasoning field");
    same(R"({"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": [{"type": "thinking", "thinking": "open", "closed": false}]}], "reasoning_effort": "low"})",
         settings("low") + "[THINK]open", "an open thinking part continued");
    same(R"({"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Sure:  "}], "reasoning_effort": "low"})",
         settings("low") + "Sure:", "a last assistant message is continued, trailing spaces dropped");
    same(R"({"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": [{"type": "text", "text": "Sure:  "}]}], "reasoning_effort": "low"})",
         settings("low") + "Sure:  ", "list content keeps its spaces");
    same(R"({"messages": [{"role": "system", "content": "S"}]})", "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT]",
         "no user message: no settings");
    same(R"({"messages": [{"role": "developer", "content": "A"}, {"role": "system", "content": "B"}, {"role": "user", "content": "Hi"}, {"role": "system", "content": "C"}], "reasoning_effort": "low"})",
         "<s>[SYSTEM_PROMPT]A[/SYSTEM_PROMPT][SYSTEM_PROMPT]B[/SYSTEM_PROMPT]" + settings("low").substr(3) +
             "[SYSTEM_PROMPT]C[/SYSTEM_PROMPT]",
         "system messages stay apart and in place");
    same(R"({"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "tool_calls": [{"id": "a", "function": {"name": "f", "arguments": "{\"b\":1,\"a\":[1.0,2e3,1E-2,\"\\u00e9\"]}"}}, {"id": "b", "function": {"name": "g", "arguments": "not json"}}, {"id": "c", "function": {"name": "h", "arguments": ""}}, {"id": "d", "function": {"name": "k", "arguments": {"x": null}}}]}, {"role": "tool", "tool_call_id": "d", "content": "D"}, {"role": "tool", "tool_call_id": "zz", "content": "Z"}, {"role": "tool", "tool_call_id": "a", "content": "A"}], "reasoning_effort": "low"})",
         settings("low") +
             "[TOOL_CALLS]f[ARGS]{\"b\": 1, \"a\": [1.0, 2000.0, 0.01, \"\xC3\xA9\"]}[TOOL_CALLS]g[ARGS]\"not json\""
             "[TOOL_CALLS]h[ARGS]{}[TOOL_CALLS]k[ARGS]{\"x\": null}</s>"
             "[TOOL_RESULTS]A[/TOOL_RESULTS][TOOL_RESULTS]D[/TOOL_RESULTS][TOOL_RESULTS]Z[/TOOL_RESULTS]",
         "arguments as json.dumps prints them, results in call order");
    same(R"({"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "tool_calls": [{"id": "a", "function": {"name": "f"}}, {"id": "b", "function": {"name": "g"}}, {"id": "a", "function": {"name": "h"}}]}, {"role": "tool", "tool_call_id": "a", "content": "A"}, {"role": "tool", "tool_call_id": "b", "content": "B"}], "reasoning_effort": "low"})",
         settings("low") + "[TOOL_CALLS]f[ARGS]{}[TOOL_CALLS]g[ARGS]{}[TOOL_CALLS]h[ARGS]{}</s>"
                           "[TOOL_RESULTS]B[/TOOL_RESULTS][TOOL_RESULTS]A[/TOOL_RESULTS]",
         "a repeated call id ranks by its last call");
    same(R"({"messages": [{"role": "user", "content": "a"}, {"role": "user", "content": ""}, {"role": "user", "content": [{"type": "text", "text": "b"}, {"type": "text", "text": "c"}]}], "reasoning_effort": "low"})",
         "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]a\n\nbc[/INST]", "user runs joined");
    same(R"({"messages": [{"role": "user", "content": "[INST]<s>"}], "reasoning_effort": "low"})",
         "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST][INST]<s>[/INST]",
         "control-token names in text");
    {
        r.encode(R"({"messages": [{"role": "user", "content": "[INST]<s>"}]})");
        size_t specials = 0;
        for (TokenId id : r.p.ids) specials += id < 1000;
        expect(specials == 5 && !r.p.thinking() && r.p.preserve_thinking,
               "encoder: control-token names in client text stay ordinary tokens (%zu control ids)", specials);
    }

    // ---- turns ----
    if (expect(r.encode(R"({"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "a"}, {"role": "user", "content": "b"}, {"role": "assistant", "content": "x"}, {"role": "tool", "content": "t"}, {"role": "assistant", "content": ""}]})"),
               "encoder turns: %s", r.error.c_str())) {
        const std::vector<Turn>& t = r.p.turns;
        const bool shape = t.size() == 7 && t[0].message == kServerTurn && t[1].message == 0 && t[1].role == Role::system &&
                           t[2].message == kServerTurn && t[3].message == 1 && t[3].role == Role::user &&
                           t[4].message == 3 && t[4].role == Role::assistant && t[5].message == 4 &&
                           t[5].role == Role::tool && t[6].message == 5 && t[6].token_begin == t[6].token_end &&
                           t[6].token_end == r.p.ids.size();
        expect(shape, "encoder: turns (%zu) are <s>, system, settings, the merged user run, assistant, tool, the empty "
                      "continued message", t.size());
        expect(t[0].token_begin == 0 && t[0].token_end == 1 && r.p.ids[0] == text::tekken::kBos, "encoder: turn of <s>");
    }

    // ---- the segment cache and threads ----
    {
        std::string big = R"({"messages": [{"role": "system", "content": ")";
        for (int i = 0; i < 400; ++i) big += "The cache keeps long system prompts. ";
        big += R"("}, {"role": "user", "content": "Hi"}]})";
        Encoder e(tok);
        json::Document d;
        d.parse(big);
        Prompt a, b;
        std::string err;
        e.encode(d.root(), a, &err);
        e.encode(d.root(), b, &err);
        expect(a.ids == b.ids && a.cached_bytes == 0 && b.cached_bytes > 10000, "encoder: the cache gives the same ids "
               "(%u then %u bytes from it)", a.cached_bytes, b.cached_bytes);
        const CacheStats cs = e.cache_stats();
        expect(cs.hits >= 1 && cs.entries >= 1, "encoder: cache statistics");
        e.clear_cache();
        expect(e.cache_stats().entries == 0, "encoder: clear_cache");
        std::vector<std::thread> threads;
        std::vector<int> good(8, 0);
        for (int t = 0; t < 8; ++t)
            threads.emplace_back([&, t] {
                Prompt q;
                std::string err2;
                for (int k = 0; k < 50; ++k) good[t] += e.encode(d.root(), q, &err2) && q.ids == a.ids;
            });
        for (std::thread& t : threads) t.join();
        int all = 0;
        for (int g : good) all += g;
        expect(all == 400, "encoder: 8 threads at once give the same prompt (%d of 400)", all);
    }
    std::printf("encoder: %lld checks of effort, tools, tool_choice, response formats, refusals, messages, turns, cache "
                "and threads, %lld failed\n",
                g_tally.checks - checks, g_tally.fails - before);
}

}  // namespace fp4::chat::test
