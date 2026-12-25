// speed.cpp - encoding a 2 MB conversation (cold, from the cache, resent with a new message) against tokenizing its
// text alone, 20,000 tool results sorted into call order, and the parser's tokens per second on long replies,
// including hostile ones that must stay linear, also where the call's end looks for a mend (src/chat/mend.h).
#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

#include "src/json/writer.h"
#include "tests/chat/check.h"

namespace fp4::chat::test {

namespace {

std::string jstr(std::string_view s) {
    std::string o = "\"";
    o.resize(1 + json::escape_bound(s.size()));
    o.resize(static_cast<size_t>(json::escape(o.data() + 1, s) - o.data()));
    return o + "\"";
}

// A coding agent's conversation of about `bytes`: a system prompt, tools, user turns, replies with thinking and
// calls, tool results with source code. The text comes from the repository's own sources and documents.
std::string conversation(const std::string& repo, size_t bytes, int extra_messages = 0) {
    std::string src, all;
    for (const char* f : {"/src/chat/encoder.cpp", "/src/chat/parser.cpp", "/docs/nano/11-chat.md", "/src/json/README.md",
                          "/src/text/README.md"})
        if (read_all(repo + f, src)) all += src;
    std::string req = "{\"model\": \"m\", \"tools\": [";
    for (int t = 0; t < 12; ++t)
        req += std::string(t ? "," : "") + "{\"type\": \"function\", \"function\": {\"name\": \"tool" + std::to_string(t) +
               "\", \"description\": \"Runs tool number " + std::to_string(t) + "\", \"parameters\": {\"type\": \"object\", "
               "\"properties\": {\"path\": {\"type\": \"string\"}, \"n\": {\"type\": \"integer\"}}}}}";
    req += "], \"messages\": [{\"role\": \"system\", \"content\": " + jstr(all.substr(0, 8000)) + "}";
    size_t at = 0, n = 0;
    const auto take = [&](size_t len) {
        if (at + len > all.size()) at = 0;
        std::string s = "[" + std::to_string(n) + "] ";   // every message unique, as in a real conversation
        s += all.substr(at, len);
        at += len;
        return s;
    };
    size_t size = req.size();
    while (size < bytes || extra_messages > 0) {
        if (size >= bytes) --extra_messages;
        std::string m;
        switch (n++ % 4) {
            case 0: m = "{\"role\": \"user\", \"content\": " + jstr(take(600)) + "}"; break;
            case 1:
                m = "{\"role\": \"assistant\", \"reasoning_content\": " + jstr(take(900)) + ", \"content\": " + jstr(take(200)) +
                    ", \"tool_calls\": [{\"id\": \"c" + std::to_string(n) + "\", \"type\": \"function\", \"function\": "
                    "{\"name\": \"tool1\", \"arguments\": " + jstr("{\"path\": \"src/a.cpp\", \"n\": 5}") + "}}]}";
                break;
            case 2:
                m = "{\"role\": \"tool\", \"tool_call_id\": \"c" + std::to_string(n - 1) + "\", \"content\": " +
                    jstr(take(12000)) + "}";
                break;
            default: m = "{\"role\": \"assistant\", \"content\": " + jstr(take(1500)) + "}"; break;
        }
        req += ", " + m;
        size += m.size() + 2;
    }
    // a conversation ends with the user's turn (a last assistant message would be continued, a tool call answered)
    req += ", {\"role\": \"user\", \"content\": \"Go on.\"}";
    return req + "]}";
}

template <class F>
double best_of(int runs, F&& f) {
    double best = 1e9;
    for (int i = 0; i < runs; ++i) {
        const double a = now_s();
        f();
        best = std::min(best, now_s() - a);
    }
    return best;
}

}  // namespace

void test_speed(const text::Tokenizer& tok, const std::string& repo) {
    const double t0 = now_s();
    Pin pin;
    // ---- the encoder ----
    const std::string body = conversation(repo, size_t{2} << 20);
    const std::string body2 = conversation(repo, size_t{2} << 20, 1);   // the same with one more message
    json::Document d, d2;
    if (!expect(d.parse(body) && d2.parse(body2), "speed: the conversation does not parse")) return;
    Prompt p;
    std::string error;
    EncoderOptions no_cache;
    no_cache.cache_bytes = 0;
    Encoder plain(tok, no_cache);
    if (!expect(plain.encode(d.root(), p, &error), "speed: %s", error.c_str())) return;
    const size_t tokens = p.ids.size();
    // tokenizing the prompt's segments alone, the floor of any encoder
    EncodeOptions with_text;
    with_text.want_text = true;
    plain.encode(d.root(), p, &error, with_text);
    std::vector<TokenId> ids;
    ids.reserve(tokens);
    const double t_tok = best_of(5, [&] {
        ids.clear();
        for (const Segment& s : p.segments) {
            const std::string_view t = std::string_view(p.text).substr(s.text_begin, s.text_end - s.text_begin);
            if (s.special) tok.encode_with_special(t, ids);
            else tok.encode(t, ids);
        }
    });
    expect(ids == p.ids, "speed: segments tokenized alone give the prompt");
    const double t_parse = best_of(5, [&] { json::Document x; x.parse(body); });
    const double t_cold = best_of(5, [&] { plain.encode(d.root(), p, &error); });
    Encoder cached(tok);
    cached.encode(d.root(), p, &error);
    const double t_warm = best_of(5, [&] { cached.encode(d.root(), p, &error); });
    const std::vector<TokenId> first = p.ids;
    const uint32_t stable = p.turns.back().token_begin;   // the last user turn moves on in the longer conversation
    double t_resend = 1e9;
    for (int i = 0; i < 5; ++i) {
        Encoder e(tok);
        e.encode(d.root(), p, &error);
        t_resend = std::min(t_resend, best_of(1, [&] { e.encode(d2.root(), p, &error); }));
    }
    expect(p.ids.size() > first.size() && std::equal(first.begin(), first.begin() + stable, p.ids.begin()),
           "speed: the resent conversation starts with the first one's prompt");
    const CacheStats cs = cached.cache_stats();
    std::printf("speed: %.2f MB request, %zu tokens, %zu segments: JSON parse %.2f ms; tokenizing the segments alone "
                "%.2f ms; encode without cache %.2f ms (+%.2f ms), with every segment cached %.2f ms, resent with one "
                "more message %.2f ms; cache %llu entries, %.1f MB\n",
                body.size() / 1048576.0, tokens, p.segments.size(), t_parse * 1e3, t_tok * 1e3, t_cold * 1e3,
                (t_cold - t_tok) * 1e3, t_warm * 1e3, t_resend * 1e3, static_cast<unsigned long long>(cs.entries),
                cs.bytes / 1048576.0);
    expect(t_cold - t_tok < 0.010, "speed: encoding costs %.2f ms beyond tokenizing (limit 10)", (t_cold - t_tok) * 1e3);

    // 20,000 calls in one reply, their results sent in reverse order: sorted back by a map, not by their product
    {
        std::string req = "{\"messages\": [{\"role\": \"user\", \"content\": \"Run them all.\"}, {\"role\": \"assistant\", "
                          "\"tool_calls\": [";
        constexpr int kCalls = 20000;
        for (int c = 0; c < kCalls; ++c)
            req += std::string(c ? ", " : "") + "{\"id\": \"call" + std::to_string(c) +
                   "\", \"function\": {\"name\": \"f\", \"arguments\": \"{}\"}}";
        req += "]}";
        for (int c = kCalls - 1; c >= 0; --c)
            req += ", {\"role\": \"tool\", \"tool_call_id\": \"call" + std::to_string(c) + "\", \"content\": \"r" +
                   std::to_string(c) + "\"}";
        req += "]}";
        json::Document rd;
        json::ParseOptions po;
        po.max_nodes = 1u << 24;
        if (expect(rd.parse(req, po), "speed: the 20,000-call request does not parse")) {
            Encoder e(tok);
            bool ok = true;
            const double t = best_of(3, [&] { ok &= e.encode(rd.root(), p, &error, with_text); });
            const size_t r0 = p.text.find("[TOOL_RESULTS]r0[/TOOL_RESULTS]"), r1 = p.text.find("[TOOL_RESULTS]r1[");
            expect(ok && r0 != std::string::npos && r1 == r0 + 31, "speed: 20,000 results in call order");
            std::printf("speed: 20,000 calls and their results in reverse order (%.1f MB): %.1f ms\n",
                        req.size() / 1048576.0, t * 1e3);
            expect(t < 0.5, "speed: 20,000 results take %.0f ms", t * 1e3);
        }
    }

    // ---- the parser ----
    Parser parser(tok);
    std::vector<Event> ev;
    const auto rate = [&](const std::vector<TokenId>& reply, std::span<const ToolSpec> tools = {}, EndReason end = EndReason::length) {
        const double t = best_of(3, [&] {
            parser.reset(false, tools);
            for (TokenId id : reply) parser.push(id, ev);
            parser.finish(end, ev);
        });
        return static_cast<double>(reply.size()) / t;
    };
    std::string src;
    read_all(repo + "/src/chat/parser.cpp", src);
    std::string text;
    while (text.size() < (size_t{1} << 20)) text += src;
    std::vector<TokenId> answer, thinking = {text::tekken::kThink}, call;
    tok.encode(text, answer);
    thinking.insert(thinking.end(), answer.begin(), answer.end());
    tok.encode_with_special("[TOOL_CALLS]write_file[ARGS]", call);
    tok.encode("{\"path\": \"a.cpp\", \"content\": " + jstr(text) + "}", call);
    json::Document td;
    td.parse(R"({"parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"},
                 "o": {"type": "object"}}, "required": ["content"]}})");
    const std::vector<ToolSpec> tools = {{"write_file", td.root()}};   // names its parameters: its calls may be mended
    const double r_answer = rate(answer), r_think = rate(thinking), r_call = rate(call), r_tool = rate(call, tools);
    std::printf("speed: parser %.1f M tokens/s on answer text, %.1f M on thinking, %.1f M inside a call's JSON, %.1f M if "
                "the call could be mended (%zu, %zu tokens)\n",
                r_answer / 1e6, r_think / 1e6, r_call / 1e6, r_tool / 1e6, answer.size(), call.size());
    expect(r_answer > 2e6 && r_call > 2e6 && r_tool > 2e6, "speed: the parser is slower than 2 M tokens/s");

    // hostile replies stay linear: the time per token at 4x the size must not grow. Measured again when it seems to:
    // other programs' load on the core can look like it once, real growth shows every time.
    const auto linear = [&](const char* what, const char* name, const std::vector<TokenId>& small, const std::vector<TokenId>& big,
                            std::span<const ToolSpec> offered, EndReason end) {
        double a = 0, b = 0;
        for (int tries = 0; tries < 4; ++tries) {
            a = 1 / rate(small, offered, end);
            b = 1 / rate(big, offered, end);
            if (b < a * 2.5 + 1e-8) break;
        }
        std::printf("speed: %s, %s: %zu tokens %.1f ms, %zu tokens %.1f ms\n", what, name, small.size(),
                    a * static_cast<double>(small.size()) * 1e3, big.size(), b * static_cast<double>(big.size()) * 1e3);
        expect(b < a * 2.5 + 1e-8, "speed: %s grows faster than linear (%.1f vs %.1f ns per token)", name, b * 1e9, a * 1e9);
    };
    const auto hostile = [&](std::string_view head, std::string_view unit, size_t count) {
        std::vector<TokenId> r, u;
        tok.encode_with_special(head, r);
        tok.encode_with_special(unit, u);
        for (size_t i = 0; i < count; ++i) r.insert(r.end(), u.begin(), u.end());
        return r;
    };
    const struct {
        const char* name;
        std::string_view head, unit;
    } kinds[] = {{"an object left open, then white space", "[TOOL_CALLS]f[ARGS]{\"a\": ", "  \n"},
                 {"nesting never closed", "[TOOL_CALLS]f[ARGS]", "[{"},
                 {"escapes in a string never closed", "[TOOL_CALLS]f[ARGS]{\"a\": \"", "\\\"\\\\"},
                 {"no JSON, then text", "[TOOL_CALLS]f[ARGS]{\"a\" 1}", " y \n"},
                 {"a name without [ARGS]", "[TOOL_CALLS]", "abc "},
                 {"empty calls", "", "[TOOL_CALLS]f[ARGS]{}"},
                 {"thinking in white space runs", "[THINK]", "x \n \n\t "},
                 {"content white space before a call", "", " \n\t "}};
    for (const auto& k : kinds) {
        const std::vector<TokenId> small = hostile(k.head, k.unit, 20000), big = hostile(k.head, k.unit, 80000);
        linear("hostile", k.name, small, big, {}, EndReason::length);
    }
    // the same for calls that end broken, the time of the look for a mend with the reply's (#: a number)
    const auto broken = [&](std::string_view head, std::string_view unit, std::string_view tail, int count) {
        std::string s(head);
        for (int i = 0; i < count; ++i)
            for (const char c : unit) c == '#' ? s += std::to_string(i) : s += c;
        std::vector<TokenId> r;
        tok.encode_with_special("[TOOL_CALLS]write_file[ARGS]", r);
        tok.encode(s += tail, r);
        return r;
    };
    const struct {
        const char* name;
        std::string_view head, unit, tail;
    } ends[] = {{"quotes without a backslash", R"({"content": ")", R"(x "y" )", R"("})"},
                {"a quote, then white space", R"({"content": "x")", "  \n", "x"},
                {"parameters that could follow", R"({"content": ")", R"(", "path": )", R"("})"},
                {"parameters that could follow, with strings", R"({"content": "a "b" ")", R"(", "path": "x)", R"("})"},
                {"keys that could follow", R"({"content": "a "b" ")", R"(", "k#": "x)", R"("})"},
                {"a } behind every quote", R"({"o": {"a": ")", R"(x"}, )", R"("}})"},
                {"escaped quotes and keys", R"({"content": ")", R"(x\", "path": 1, )", R"("})"},
                {"objects in a string", R"({"o": {"a": ")", R"(x", "k#": {"b": [1, )", R"("}})"},
                {"a parameter's name again and again", R"({"content": "a "b" ", "path": )", R"("path )", R"("})"},
                {"thousands of keys", R"({"path": "a "b" c", )", R"("k#": 1, )", R"("content": "x"})"},
                {"thousands of objects", R"({"path": "a "b" c", "o": {"l": [)", R"({"k": "x"}, )", R"(1]}, "content": "x"})"},
                {"places where a text could end", R"({"content": ")", R"({"k": f("x", "o": 1} )", R"("})"},
                {"braces in a line", R"({"content": "a "b" )", R"({ {k )", R"("})"},
                {"a text that seems over again and again", R"({"content": ")", R"(f("}") )", R"("})"},
                {"the arguments again and again", R"({"content": "x"})", R"({"content": "x"} )", ""},
                {"arguments and then half ones", R"({"content": "x"})", R"({"content": "x)", R"("})"}};
    // both with the tool's schema and without one: there any name can be a member's
    for (const bool schema : {true, false})
        for (const auto& k : ends) {
            const std::vector<TokenId> small = broken(k.head, k.unit, k.tail, 10000), big = broken(k.head, k.unit, k.tail, 40000);
            linear(schema ? "broken arguments" : "broken arguments, no schema", k.name, small, big,
                   schema ? std::span<const ToolSpec>(tools) : std::span<const ToolSpec>(), EndReason::stop);
        }
    std::printf("speed: %.1f s\n", now_s() - t0);
}

}  // namespace fp4::chat::test
