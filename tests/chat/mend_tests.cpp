// mend_tests.cpp - tool-call arguments with misplaced backslashes (src/chat/mend.h) through the reply parser, token by
// token: a table of texts and what must come of them, valid JSON that must not change by a byte or come later than
// parser.h says, the ends of a call (next call, cap, cancel, name{...}), and our own source files as arguments with
// backslashes lost at random (the environment variable SEED: other ones), to tools that name their parameters and to the
// same tools without a schema. There every call must come out right or as written; one that is valid JSON with another
// content is a failure, and so is one that ends at a quote inside its text.
#include <algorithm>
#include <array>
#include <cstdio>
#include <filesystem>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "tests/chat/check.h"

namespace fp4::chat::test {

namespace {

using json::Value;

std::string jstr(std::string_view s) {
    std::string out;
    json::dump(Value::string(s), out, {.ensure_ascii = false});
    return out;
}

// Tools as a request offers them.
constexpr std::string_view kTools = R"([
{"name": "write", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}},
{"name": "note", "parameters": {"type": "object", "properties": {"text": {"type": "string"}, "path": {"type": "string"}, "title": {"type": "string"}, "description": {"type": "string"}, "n": {"type": "integer"}, "tags": {"type": "array", "items": {"type": "string"}}}, "required": ["text"]}},
{"name": "edit", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}, "all": {"type": "boolean"}}, "required": ["path", "old", "new"]}},
{"name": "edits", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "edits": {"type": "array", "items": {"type": "object", "properties": {"old": {"type": "string"}, "new": {"type": "string"}}, "required": ["old", "new"]}}}, "required": ["path", "edits"]}},
{"name": "free", "parameters": {"type": "object"}},
{"name": "loose", "parameters": {"type": "object", "properties": {"o": {"type": "object"}, "path": {"type": "string"}}}}
])";

struct Tools {
    json::Document doc;
    std::vector<ToolSpec> specs;
    Tools() {
        doc.parse(kTools);
        for (const Value& t : doc.root().items()) specs.push_back({t["name"].as_string(), t});
    }
};

// One reply through the parser: the calls joined, and per token how many bytes of the first call's arguments were out.
struct Run {
    Reply reply;
    std::vector<size_t> sent;
    size_t end_at = 0;   // the token the first call's tool_end came with
};

Run run(Parser& parser, std::span<const ToolSpec> tools, const std::vector<TokenId>& ids, EndReason end = EndReason::stop) {
    Run r;
    std::vector<Event> ev;
    size_t out = 0;
    const auto take = [&](size_t at) {
        for (const Event& e : ev) {
            if (e.kind == EventKind::tool_start) {
                r.reply.calls.emplace_back();
                r.reply.calls.back().name = e.text;
            } else if (e.kind == EventKind::tool_args) {
                r.reply.calls[e.call].streamed += e.text;
                if (e.call == 0) out += e.text.size();
            } else if (e.kind == EventKind::tool_end) {
                Reply::Call& c = r.reply.calls[e.call];
                c.args = e.text;
                c.raw = e.raw;
                c.complete = e.complete;
                c.ended = true;
                if (e.call == 0) r.end_at = at;
            }
        }
        r.sent.push_back(out);
    };
    parser.reset(false, tools);
    for (size_t i = 0; i < ids.size(); ++i) {
        const bool done = parser.push(ids[i], ev);
        take(i);
        if (done) break;
    }
    if (!parser.ended()) {
        parser.finish(end, ev);
        take(ids.size());
    }
    r.reply.finish = parser.finish_reason();
    return r;
}

struct Ctx {
    const text::Tokenizer& tok;
    Parser parser;
    Tools tools;
    explicit Ctx(const text::Tokenizer& t) : tok(t), parser(t) {}

    std::vector<TokenId> call(std::string_view name, std::string_view args, bool eos = true, std::string_view opener = "[ARGS]") {
        std::vector<TokenId> ids;
        tok.encode_with_special("[TOOL_CALLS]" + std::string(name) + std::string(opener), ids);
        tok.encode(args, ids);   // as the model writes it: text, whatever it spells
        if (eos) ids.push_back(text::tekken::kEos);
        return ids;
    }
};

// ---- the table ----

void table(Ctx& c) {
    const struct {
        const char* tool;
        const char* args;
        const char* want;   // null: as written
    } cases[] = {
        // both mistakes of the pull request that brought this (#17)
        {"note", R"x({"path": "a.md", "text": "tag `"refund"` at 5\n"})x", R"x({"path": "a.md", "text": "tag `\"refund\"` at 5\n"})x"},
        {"write", R"x({"path": "x\\sky.glsl\", "content": "// a\n"})x", R"x({"path": "x\\sky.glsl", "content": "// a\n"})x"},
        // a quote before a } that is not the call's end
        {"write", R"x({"path": "a.js", "content": "const a = {name: "x"};\n"})x", R"x({"path": "a.js", "content": "const a = {name: \"x\"};\n"})x"},
        {"write", R"x({"path": "a.go", "content": "x := []string{"a"}\n"})x", R"x({"path": "a.go", "content": "x := []string{\"a\"}\n"})x"},
        {"write", R"x({"path": "a.jsx", "content": "<p style={{color: "red"}}>hi</p>\n"})x", R"x({"path": "a.jsx", "content": "<p style={{color: \"red\"}}>hi</p>\n"})x"},
        {"write", R"x({"path": "a.js", "content": "f({k: "v", "w": 1});\n"})x", R"x({"path": "a.js", "content": "f({k: \"v\", \"w\": 1});\n"})x"},
        {"write", R"x({"content": "a = {b: "c"}\n", "path": "a.js"})x", R"x({"content": "a = {b: \"c\"}\n", "path": "a.js"})x"},
        // before a comma, a bracket, a colon
        {"write", R"x({"path": "a.c", "content": "foo("a", b);\n"})x", R"x({"path": "a.c", "content": "foo(\"a\", b);\n"})x"},
        {"write", R"x({"path": "a.c", "content": "foo("a", "b");\n"})x", R"x({"path": "a.c", "content": "foo(\"a\", \"b\");\n"})x"},
        {"write", R"x({"content": "a["k"] = ["x"]\n", "path": "a.py"})x", R"x({"content": "a[\"k\"] = [\"x\"]\n", "path": "a.py"})x"},
        {"write", R"x({"content": "He said "yes", then: "no": fine\n", "path": "a.md"})x", R"x({"content": "He said \"yes\", then: \"no\": fine\n", "path": "a.md"})x"},
        // JSON as content, without any backslash and with one forgotten
        {"write", R"x({"path": "a.json", "content": "{"name": "x", "version": "1"}"})x", R"x({"path": "a.json", "content": "{\"name\": \"x\", \"version\": \"1\"}"})x"},
        {"write", R"x({"path": "a.json", "content": "{"path": "x", "content": "y"}\n"})x", R"x({"path": "a.json", "content": "{\"path\": \"x\", \"content\": \"y\"}\n"})x"},
        {"write", R"x({"path": "a.json", "content": "{\"a\": \"x\", "b": 1}"})x", R"x({"path": "a.json", "content": "{\"a\": \"x\", \"b\": 1}"})x"},
        {"write", R"x({"path": "a.json", "content": "{\"a\": \"x\", "b\": \"y\"}"})x", R"x({"path": "a.json", "content": "{\"a\": \"x\", \"b\": \"y\"}"})x"},
        // at the ends of a string, and next to right ones
        {"note", R"x({"text": ""quoted" start", "path": "a"})x", R"x({"text": "\"quoted\" start", "path": "a"})x"},
        {"note", R"x({"text": "end "quoted"", "path": "a"})x", R"x({"text": "end \"quoted\"", "path": "a"})x"},
        {"note", R"x({"text": "end "quoted""})x", R"x({"text": "end \"quoted\""})x"},
        {"note", R"x({"path": "", "text": "a "b" \\", "n": 1, "tags": ["x", "y"]})x", R"x({"path": "", "text": "a \"b\" \\", "n": 1, "tags": ["x", "y"]})x"},
        {"note", "{\n  \"text\" : \"a \"b\" c\" ,\n  \"path\" : \"p\"\n}", "{\n  \"text\" : \"a \\\"b\\\" c\" ,\n  \"path\" : \"p\"\n}"},
        {"edit", R"x({"path": "a", "old": "x = "a"", "new": "x = "b"", "all": true})x", R"x({"path": "a", "old": "x = \"a\"", "new": "x = \"b\"", "all": true})x"},
        // a backslash before the last quote of the call, in a key, and both in one call
        {"write", R"x({"content": "x\n", "path": "a.txt\"})x", R"x({"content": "x\n", "path": "a.txt"})x"},
        {"write", R"x({"path\": "a.txt", "content": "x"})x", R"x({"path": "a.txt", "content": "x"})x"},
        {"note", R"x({"n\": 5, "text": "x"})x", R"x({"n": 5, "text": "x"})x"},
        {"note", R"x({"text": "x", "n\": 5})x", R"x({"text": "x", "n": 5})x"},
        {"write", R"x({"path": "a.txt\", "content\": "say "hi"\n"})x", R"x({"path": "a.txt", "content": "say \"hi\"\n"})x"},
        {"write", R"x({"path": "a.txt\", "content": ""})x", R"x({"path": "a.txt", "content": ""})x"},
        {"edit", R"x({"path": "a.txt\", "old": "f("a")", "new": ""})x", R"x({"path": "a.txt", "old": "f(\"a\")", "new": ""})x"},
        // objects in a list
        {"edits", R"x({"path": "p", "edits": [{"old": "a "b" c", "new": "d"}]})x", R"x({"path": "p", "edits": [{"old": "a \"b\" c", "new": "d"}]})x"},
        {"edits", R"x({"edits": [{"old": "f({k: "v"})", "new": "d"}, {"old": "x", "new": "y"}], "path": "p"})x", R"x({"edits": [{"old": "f({k: \"v\"})", "new": "d"}, {"old": "x", "new": "y"}], "path": "p"})x"},
        {"edits", R"x({"edits": [{"old": "x", "new": "y"}, {"old": "a", "new": "b "c""}], "path": "p"})x", R"x({"edits": [{"old": "x", "new": "y"}, {"old": "a", "new": "b \"c\""}], "path": "p"})x"},
        {"loose", R"x({"o": {"a": "b "c" d", "e": 1}, "path": "p"})x", R"x({"o": {"a": "b \"c\" d", "e": 1}, "path": "p"})x"},
        // a quote before the } that would end the call: text goes on behind it
        {"note", R"x({"text": "print("}")\n"})x", R"x({"text": "print(\"}\")\n"})x"},
        {"write", R"x({"path": "a.h", "content": "if (c == "}") --depth;\n"})x", R"x({"path": "a.h", "content": "if (c == \"}\") --depth;\n"})x"},
        {"write", R"x({"path": "a.py", "content": "s += "}"\n\nx = [\"a\"]\n"})x", R"x({"path": "a.py", "content": "s += \"}\"\n\nx = [\"a\"]\n"})x"},
        {"write", R"x({"path": "a.js", "content": "a = {k: "v"} // b\n"})x", R"x({"path": "a.js", "content": "a = {k: \"v\"} // b\n"})x"},
        {"write", R"x({"content": "f("}", 1)\n", "path": "a.c"})x", R"x({"content": "f(\"}\", 1)\n", "path": "a.c"})x"},
        {"edits", R"x({"path": "p", "edits": [{"old": "f("}")", "new": "g("}]")"}]})x", R"x({"path": "p", "edits": [{"old": "f(\"}\")", "new": "g(\"}]\")"}]})x"},
        // the quote that could be the string's end waits for all of the key behind it
        {"write", R"x({"content": "f(\"a", b)\n", "path": "a"})x", R"x({"content": "f(\"a\", b)\n", "path": "a"})x"},
        {"write", R"x({"content": "f(\"a", "b", c)\n", "path": "a"})x", R"x({"content": "f(\"a\", \"b\", c)\n", "path": "a"})x"},
        // a parameter the tool does not have, everything behind it as it should be
        {"write", R"x({"path": "a", "content": "say "hi"", "mode": "w"})x", R"x({"path": "a", "content": "say \"hi\"", "mode": "w"})x"},
        // tools that name no parameters, one the request does not offer, a free object: any name may be a member's
        {"free", R"x({"text": "a "b" c"})x", R"x({"text": "a \"b\" c"})x"},
        {"free", R"x({"file": "a.py", "code": "print("x", "y")\n", "run": true})x", R"x({"file": "a.py", "code": "print(\"x\", \"y\")\n", "run": true})x"},
        {"free", R"x({"code": "print("}")\n"})x", R"x({"code": "print(\"}\")\n"})x"},
        {"free", R"x({"file": "a.txt\", "code": "x"})x", R"x({"file": "a.txt", "code": "x"})x"},
        {"free", R"x({"file\": "a.txt", "code": "x"})x", R"x({"file": "a.txt", "code": "x"})x"},
        {"unknown", R"x({"text": "a "b" c"})x", R"x({"text": "a \"b\" c"})x"},
        {"unknown", R"x({"a": {"text": "a "b" c", "n": 1}, "l": [{"t": "f({k: "v"})"}]})x", R"x({"a": {"text": "a \"b\" c", "n": 1}, "l": [{"t": "f({k: \"v\"})"}]})x"},
        // a complete call and a stray last quote in prose behind it, or the arguments once more
        {"note", R"x({"text": "a"} {"text": "a"})x", R"x({"text": "a"})x"},
        {"note", R"x({"text": "a"} Done, see "a".)x", R"x({"text": "a"})x"},
        {"note", R"x({"path": "p", "text": "a\n"}"})x", R"x({"path": "p", "text": "a\n"})x"},
        {"edits", R"x({"path": "p", "edits": [{"old": "a", "new": "b\n"}]}"}]})x", R"x({"path": "p", "edits": [{"old": "a", "new": "b\n"}]})x"},
        // in doubt: as written
        {"note", R"x({"text": "a"}"})x", nullptr},                                    // the end once more, or the text's
        {"note", R"x({"text": "a\\n"}"})x", nullptr},                                 // (no new line: a backslash and an n)
        {"note", R"x({"text": "print("}{"b": 1}")\n"})x", nullptr},                   // a second object, or the text's
        {"note", R"x({"text": "a "b" c"} {"text": "d"})x", nullptr},
        {"note", R"x({"text": "print("}")\n)x", nullptr},                             // no end at all
        {"write", R"x({"path": "p", "content": "say "word"})x", nullptr},             // a string that lost its own quote
        {"write", R"x({"content": "a "b" and "word", "path": "p"})x", nullptr},
        {"write", R"x({"content": "x = \"word\", "path": "p"})x", nullptr},
        {"note", R"x({"text": "plain text, "path": "p"})x", nullptr},
        {"note", R"x({"text": "{"k": "v", "path": "a"}"})x", nullptr},                // path: the tool's, or the text's
        {"note", R"x({"text": "{"k": "v", "path": "a"}", "path": "b"})x", nullptr},
        {"edits", R"x({"path": "p", "edits": [{"old": "a word, "new": "b"}]})x", nullptr},
        {"edits", R"x({"path": "p", "edits": [{"old": "x", "new": "a word}, {"old": "y", "new": "b"}]})x", nullptr},
        {"free", R"x({"text": "He said "yes", "path": "p"})x", nullptr},
        {"free", R"x({"text": "plain text, "path": "p"})x", nullptr},
        {"free", R"x({"old": "t", "path": "p" and "q" on", "new": "x"})x", nullptr},  // members, or the text of one
        {"free", R"x({"old": "edit", "description": "edit a file\", \"k\": {"t\": \"s\"}"})x", nullptr},
        {"free", R"x({"old": "l", "id\": "c1\", \"content\": \"ok\"}"})x", nullptr},
        {"edit", R"x({"path": "a", "old": "request.\"", "new": "\"\"\nx = "a"\n"})x", nullptr},   // cut in a line of quotes
        {"edit", R"x({"path": "a", "old": "README.md\", "new": ". then \"no\""})x", nullptr},       // one text cut in two at its quote
        {"note", R"x({"text": "6' 2\" tall, then \"no\"fine"}"})x", nullptr},
        {"note", R"x({"path": "say \"hi\", "text": "x"})x", nullptr},                 // the backslash too much, or a quote missing
        {"note", R"x({"text": "He said "yes", "path": "p"})x", nullptr},              // one quote for two
        {"note", R"x({"text": "tag "refund"})x", nullptr},
        {"note", R"x({"title": "a monitor, 27\", "text": "x"})x", nullptr},           // inches
        {"note", R"x({"text": "a 5\" pipe, \"new\", "path": "p"})x", nullptr},        // a quote that pairs with none, and one missing
        {"note", R"x({"text": "a 5\" pipe, "new", "path": "p"})x", nullptr},
        {"note", R"x({"text": "a 5" pipe, \"new\", "path": "p"})x", nullptr},
        {"write", R"x({"path": "p", "content": "a 5\" pipe, \"new\"})x", nullptr},
        {"write", R"x({"path": "p.txt\", "content": "a 5\" pipe, \"new\" and on"})x", nullptr},
        {"write", R"x({"path": "C:\\tmp\", "content": "x"})x", nullptr},              // a folder: one backslash too few?
        {"note", R"x({"path": "\", "text": "x"})x", nullptr},
        {"write", R"x({"path": "a.txt\", "mode": "w", "content": "x"})x", nullptr},
        {"write", R"x({"content": "say "hi" now"})x", nullptr},                       // no path: is it in the content?
        {"write", R"x({"path": "a", "content": "say "hi" now"} Done.)x", nullptr},
        {"write", R"x({"path": "a", "content": "say "hi" now")x", nullptr},
        {"write", R"x({"path": "a", "path": "b", "content": "say "hi" now"})x", nullptr},
        {"note", R"x({"text": "a "b" c", "n": 1,})x", nullptr},                       // broken besides
        {"note", R"x({"text": "a "b" c", "n": 01})x", nullptr},
        {"note", R"x({"text": "x", "tags": ["a "b" c", "d"]})x", nullptr},            // strings in a list
        {"write", R"x({"pa"th": "x", "content": "y"})x", nullptr},
        // valid JSON that looks like the mistakes
        {"note", R"x({"text": "{\"a\": 1, \"b\", \"c\"}", "title": "end\\"})x", nullptr},
        {"note", R"x({"text": "x \", ", "tags": ["a", "b \""], "path": "\""})x", nullptr},
        {"loose", R"x({"path": "x \", " , "o": {"k": "\\\", \"y"} })x", nullptr},
        {"note", R"x({"text": "\", \""})x", nullptr},
        {"note", R"x({"text": "\"}", "a\"b": 1, "c\": ": 2})x", nullptr},
        {"note", R"x({"text": "\", ", ": x": "\"", "y": "\"}]"})x", nullptr}};
    for (const auto& t : cases) {
        const std::string args = t.args, want = t.want ? t.want : t.args;
        for (const bool with_args : {true, false}) {   // name[ARGS]{...} and name{...}
            const Run r = run(c.parser, c.tools.specs, c.call(t.tool, args, true, with_args ? "[ARGS]" : ""));
            const bool one = r.reply.calls.size() == 1;
            expect(one && r.reply.calls[0].ended && r.reply.calls[0].complete && r.reply.calls[0].args == want &&
                       r.reply.calls[0].streamed == want && r.reply.finish == "tool_calls",
                   "mend: %s%s gives '%s' (streamed '%s')", t.tool, args.c_str(), one ? r.reply.calls[0].args.c_str() : "-",
                   one ? r.reply.calls[0].streamed.c_str() : "-");
        }
    }
}

// ---- how a call ends, and what is sent when ----

void ends(Ctx& c) {
    const std::string bad = R"({"path": "a.md", "text": "say "hi" now, and on"})", good = R"({"path": "a.md", "text": "say \"hi\" now, and on"})";
    // nothing goes out between the quote that cannot be right and the call's end, then all of it in one piece
    {
        const std::vector<TokenId> ids = c.call("note", bad);
        const Run r = run(c.parser, c.tools.specs, ids);
        const size_t before = bad.find(R"("hi")");
        size_t most = 0;
        for (size_t i = 0; i + 1 < r.sent.size(); ++i) most = std::max(most, r.sent[i]);
        expect(most == before && r.sent.back() == good.size() && r.end_at + 1 == ids.size(),
               "mend: %zu of %zu bytes went out before the call's end, want %zu", most, r.sent.back(), before);
    }
    // a quote and a } that end valid JSON: the call goes on until the reply does, and ends as any other
    {
        const std::string early = R"({"path": "a.md", "text": "code in ("}") and on"})", whole = R"({"path": "a.md", "text": "code in (\"}\") and on"})";
        const std::vector<TokenId> ids = c.call("note", early);
        const Run r = run(c.parser, c.tools.specs, ids);
        size_t most = 0;
        for (size_t i = 0; i + 1 < r.sent.size(); ++i) most = std::max(most, r.sent[i]);
        expect(most == early.find(R"("}")") && r.reply.calls.at(0).args == whole && r.reply.calls[0].streamed == whole && r.end_at + 1 == ids.size(),
               "mend: %zu bytes went out before a call's end whose text has a \"} in it, then '%s'", most, r.reply.calls.at(0).args.c_str());
        // cut by the cap behind the }: the value is complete as far as anyone can tell; a few tokens on it is not
        for (const auto& [cut, complete] : {std::pair<std::string, bool>{early.substr(0, early.find(") and")), false}, {early.substr(0, early.find(R"(") and)")), true}}) {
            const Run at = run(c.parser, c.tools.specs, c.call("note", cut, false), EndReason::length);
            const Reply::Call& call = at.reply.calls.at(0);
            expect(call.args == cut && call.streamed == cut && call.complete == complete && call.raw.empty() == complete,
                   "mend: a call cut by the cap to '%s' is %s", call.args.c_str(), call.complete ? "complete" : "cut");
        }
        // the server ends it at the [TOOL_CALLS] of a second call
        const Run stop = run(c.parser, c.tools.specs, c.call("note", early, false), EndReason::stop);
        expect(stop.reply.calls.at(0).args == whole && stop.reply.calls[0].streamed == whole && stop.reply.calls[0].complete,
               "mend: ended by the server: '%s'", stop.reply.calls.at(0).args.c_str());
    }
    // the next call in the reply ends it, and is a call of its own
    {
        std::vector<TokenId> ids = c.call("note", bad, false);
        for (const TokenId id : c.call("write", R"({"path": "x.txt\", "content": "y"})")) ids.push_back(id);
        const Run r = run(c.parser, c.tools.specs, ids);
        expect(r.reply.calls.size() == 2 && r.reply.calls[0].args == good && r.reply.calls[0].streamed == good &&
                   r.reply.calls[1].args == R"({"path": "x.txt", "content": "y"})" && r.reply.calls[1].streamed == r.reply.calls[1].args,
               "mend: two broken calls in a reply");
    }
    // finish(stop): the server's cut at a second call of a one-call reply; the cap and a cancel leave it as written
    for (const EndReason end : {EndReason::stop, EndReason::length, EndReason::cancelled}) {
        const Run r = run(c.parser, c.tools.specs, c.call("note", bad, false), end);
        const bool stop = end == EndReason::stop;
        const std::string& want = stop ? good : bad;
        expect(r.reply.calls.size() == 1 && r.reply.calls[0].args == want && r.reply.calls[0].streamed == want &&
                   r.reply.calls[0].complete == stop && r.reply.calls[0].raw == (stop ? "" : "[TOOL_CALLS]note[ARGS]" + bad),
               "mend: a call ended by %s", stop ? "the server" : end == EndReason::length ? "the cap" : "a cancel");
    }
    // cut at every token: what went out is the start of the text as written, and all of it at the end
    for (const std::string& text : {bad, std::string(R"({"path": "a\", "text": "{\"a\": \"b\"}"})"), std::string(R"({"text\": "x"})"),
                                    std::string(R"({"text": "print("}")\n", "path": "p"})")}) {
        const std::vector<TokenId> ids = c.call("note", text, false);
        for (size_t n = 3; n <= ids.size(); ++n) {
            const std::vector<TokenId> part(ids.begin(), ids.begin() + static_cast<ptrdiff_t>(n));
            const Run r = run(c.parser, c.tools.specs, part, EndReason::length);
            const Reply::Call& call = r.reply.calls.at(0);
            expect(call.streamed == call.args && (call.args == "{}" || text.starts_with(call.args)), "mend: cut after %zu tokens: '%s'",
                   n, call.args.c_str());
        }
    }
    // white space for as long as it likes between a quote and what decides about it
    for (const std::string& gap : {std::string(5000, ' '), std::string(300, '\n')}) {
        const std::string fine = R"({"text": "a")" + gap + R"(, "path": "b"})", broken = R"({"text": "a "b")" + gap + R"(c"})";
        const Run a = run(c.parser, c.tools.specs, c.call("note", fine)), b = run(c.parser, c.tools.specs, c.call("note", broken));
        expect(a.reply.calls.at(0).args == fine && a.reply.calls[0].streamed == fine, "mend: %zu spaces behind a string", gap.size());
        expect(b.reply.calls.at(0).streamed == b.reply.calls[0].args &&
                   b.reply.calls[0].args == (gap[0] == ' ' ? R"({"text": "a \"b\")" + gap + R"(c"})" : broken),
               "mend: %zu white-space characters behind a stray quote", gap.size());   // a raw newline is no JSON either way
    }
}

// ---- valid JSON ----

struct Rng {
    std::mt19937 gen{17};
    size_t below(size_t n) { return gen() % n; }
    bool one_in(size_t n) { return below(n) == 0; }
};

std::string odd_text(Rng& r) {
    static constexpr std::string_view kBits[] = {"\"", "\"", "\\", ",", ":", "}", "]", "{", "[", " ", "\n", "a", "b", "path", "\", \"text\": ",
                                                 "\"}", "\\\"", "\xC3\xA9", "\", ", "x, y"};
    std::string s;
    for (size_t k = r.below(9); k > 0; --k) s += kBits[r.below(std::size(kBits))];
    return s;
}

std::string value_text(Rng& r, int depth) {
    const std::string gap = r.one_in(4) ? "\n  " : r.one_in(4) ? "" : " ";
    const size_t kind = depth > 3 ? r.below(5) : r.below(9);
    if (kind < 4) return jstr(odd_text(r));
    if (kind == 4) return r.one_in(2) ? "-12.5e3" : r.one_in(2) ? "true" : "null";
    std::string s = kind < 6 ? "[" : "{";
    for (size_t n = r.below(4), k = 0; k < n; ++k) {
        if (k > 0) s += "," + gap;
        if (kind >= 6) s += jstr(odd_text(r) + std::to_string(k)) + ":" + gap;
        s += value_text(r, depth + 1);
    }
    return s + (kind < 6 ? "]" : "}");
}

// Whether a value has a member with a string in it: such a call is over when the next token shows that no more text
// follows, all others when their value is complete (parser.h).
bool has_text(const Value& v) {
    if (v.is_array()) return std::any_of(v.items().begin(), v.items().end(), has_text);
    if (!v.is_object()) return false;
    for (const auto& m : v.members())
        if (m.value.is_string() || has_text(m.value)) return true;
    return false;
}

// Valid calls: the same bytes, the call complete when it has to be, and how far the pieces lag behind what the model
// has written before the last token (white space at its end does not count, nor a character or an escape that is not
// whole yet: these always wait).
struct Lag {
    size_t calls = 0, tokens = 0, late = 0, bytes = 0, longest = 0;   // late: tokens whose piece was held back
    json::Document doc;
    void add(Ctx& c, std::string_view tool, const std::string& args, std::span<const ToolSpec> tools) {
        const std::vector<TokenId> ids = c.call(tool, args);
        const Run r = run(c.parser, tools, ids);
        const Reply::Call& a = r.reply.calls.at(0);
        const bool text = doc.parse(args) && has_text(doc.root());
        // The arguments start behind [ARGS] and end with the token before </s>.
        expect(a.args == args && a.streamed == args && a.complete && r.end_at + (text ? 1 : 2) == ids.size(),
               "mend: valid JSON came out as '%.300s', not '%.300s', over at token %zu of %zu", a.args.c_str(), args.c_str(), r.end_at,
               ids.size());
        size_t from = 0, row = 0, there = 0, solid = 0, half = 0;   // half: a backslash whose escape is not whole
        while (ids[from] != text::tekken::kArgs) ++from;
        for (size_t i = from + 1; i + 2 < ids.size(); ++i) {
            for (size_t k = c.tok.token_bytes(ids[i]).size(); k > 0; --k, ++there) {
                if (args[there] != ' ' && args[there] != '\n' && args[there] != '\r' && args[there] != '\t') solid = there + 1;
                half = args[there] == '\\' && half == 0 ? 1 : 0;
            }
            size_t whole = there - half;
            while (whole > 0 && (static_cast<unsigned char>(args[whole]) & 0xC0) == 0x80) --whole;
            whole = std::min(whole, solid);
            const size_t back = whole > r.sent[i] ? whole - r.sent[i] : 0;
            if (back != 0) ++late, bytes = std::max(bytes, back);
            row = back != 0 ? row + 1 : 0;
            longest = std::max(longest, row);
        }
        ++calls;
        tokens += ids.size() - from - 3;
    }
    void print(const char* what) const {
        std::printf("mend: valid JSON, %s: %zu calls, byte for byte; pieces held back at %zu of %zu tokens (at most %zu bytes, for %zu "
                    "tokens)\n", what, calls, late, tokens, bytes, longest);
    }
};

void valid(Ctx& c) {
    Rng r;
    Lag random;
    for (int k = 0; k < 20000; ++k) {
        std::string s = "{";
        static constexpr const char* kNames[] = {"text", "path", "n", "edits", "zz"};
        for (size_t n = 1 + r.below(4), i = 0; i < n; ++i)
            s += (i > 0 ? ", " : "") + jstr(r.one_in(3) ? odd_text(r) + std::to_string(i) : kNames[i]) + ": " + value_text(r, 0);
        const std::string_view tool = r.one_in(2) ? "note" : "loose";
        random.add(c, tool, s + "}", r.one_in(4) ? std::span<const ToolSpec>{} : c.tools.specs);
    }
    random.print("random");
}

// ---- arguments of random pieces, nearly all broken ----

// Whatever they are: the pieces join to the arguments, and these are what the model wrote, its first complete value, or
// JSON that differs from it in backslashes only.
void garbage(Ctx& c) {
    static constexpr std::string_view kBits[] = {"\"", "\"", "\"", "\\\"", "\\\"", "\\\\", "\\n", "\", ", "\"}", "\"]", "{", "}", "[", "]", ",", ":", " ", "x", "1",
                                                 "\"text\": \"", "\", \"path\": \"", "\", \"n\": 1", "\\\", \"text\": \"", "\"old\": \"", "\"}, {\"old\": \"", "{\"a\": "};
    static constexpr std::pair<std::string_view, std::string_view> kFrames[] = {
        {R"({"text": ")", R"("})"}, {R"({"path": "p", "text": ")", R"("})"}, {R"({"path": "p", "edits": [{"old": ")", R"(", "new": "y"}]})"},
        {R"({"o": {"k": ")", R"("}, "path": "p"})"}, {"{", "}"}};
    static constexpr const char* kNames[] = {"note", "write", "edits", "loose", "note"};
    const auto bare = [](std::string_view t) {
        std::string o;
        for (const char ch : t)
            if (ch != '\\') o += ch;
        return o;
    };
    Rng r;
    json::Document doc;
    size_t mended = 0, firsts = 0;
    constexpr int kCalls = 40000;
    for (int k = 0; k < kCalls; ++k) {
        const size_t f = r.below(std::size(kFrames));
        std::string s(kFrames[f].first);
        for (size_t n = r.below(12); n > 0; --n) s += kBits[r.below(std::size(kBits))];
        s += kFrames[f].second;
        const Run got = run(c.parser, k % 4 == 0 ? std::span<const ToolSpec>{} : c.tools.specs, c.call(kNames[f], s));
        const Reply::Call& a = got.reply.calls.at(0);
        const bool json = doc.parse(a.args), written = a.args == s, first = !written && json && s.starts_with(a.args);
        mended += !written && !first;
        firsts += first;
        expect(a.streamed == a.args && (written || first || (json && bare(a.args) == bare(s))), "mend: '%s' became '%s'", s.c_str(),
               a.args.c_str());
        // Behind a first value with a text in it stands nothing that could be the rest of that.
        expect(!first || !has_text(doc.root()) || s.find('\\', a.args.size()) == std::string::npos, "mend: '%s' was cut to '%s'", s.c_str(),
               a.args.c_str());
    }
    std::printf("mend: random pieces: %d calls, %zu mended, each in its backslashes only, %zu ended at a complete value\n", kCalls, mended,
                firsts);
}

// ---- our own sources with mistakes in them ----

struct Texts {
    std::vector<std::string> windows;   // about 40 lines each, with quotes in them
};

Texts own_texts(const std::string& repo) {
    Texts t;
    std::vector<std::filesystem::path> files;
    for (const char* dir : {"src/chat", "src/server", "src/json", "tests/chat", "tests/server", "tools", "installer"}) {
        std::error_code ec;
        for (auto it = std::filesystem::recursive_directory_iterator(repo + "/" + dir, ec); !ec && it != std::filesystem::end(it); it.increment(ec)) {
            const std::string ext = it->path().extension().string();
            for (const char* e : {".cpp", ".h", ".py", ".html", ".md", ".ps1", ".sh", ".json", ".txt"})
                if (ext == e && it->file_size(ec) < 400000) files.push_back(it->path());
        }
    }
    std::sort(files.begin(), files.end());
    for (const auto& f : files) {
        std::string s;
        if (!read_all(f.string(), s)) continue;
        for (size_t at = 0; at < s.size();) {
            size_t end = at;
            for (int line = 0; line < 40 && end != std::string::npos; ++line) end = s.find('\n', end) == std::string::npos ? std::string::npos : s.find('\n', end) + 1;
            const std::string w = s.substr(at, end == std::string::npos ? std::string::npos : end - at);
            if (w.size() < 8000 && w.find('"') != std::string::npos) t.windows.push_back(w);
            if (end == std::string::npos) break;
            at = end;
        }
    }
    return t;
}

enum Mistake { one_quote, a_pair, one_line, every_quote, before_brace, both_strings, extra_backslash, extra_and_lost, key_backslash, lost_quote, two_mistakes,
               text_behind, kMistakes };
constexpr const char* kMistakeNames[] = {"one backslash lost",     "a pair lost",           "a line's lost",          "all lost",
                                         "one lost before a }",    "one lost in both texts", "one too many at an end", "one too many, one lost",
                                         "one too many in a key", "an end quote lost",      "end quote and one lost", "more behind the end"};

// A string of the call with a mistake in it: `body` is its JSON text without the outer quotes.
std::string with_mistake(std::string body, Mistake m, Rng& r) {
    std::vector<size_t> quotes;   // the backslash of every \" in it
    for (size_t i = 0; i < body.size(); ++i)
        if (body[i] == '\\') {
            if (body[i + 1] == '"' && (m != before_brace || body[i + 2] == '}' || body[i + 2] == ']')) quotes.push_back(i);
            ++i;
        }
    if (quotes.empty()) return body;
    size_t a = r.below(quotes.size()), b = a + 1;
    if (m == a_pair) b = std::min(a + 2, quotes.size());
    if (m == every_quote) a = 0, b = quotes.size();
    if (m == one_line) {
        const size_t from = body.rfind("\\n", quotes[a]), to = body.find("\\n", quotes[a]);
        while (a > 0 && (from == std::string::npos || quotes[a - 1] > from)) --a;
        while (b < quotes.size() && quotes[b] < to) ++b;
    }
    for (size_t k = b; k > a; --k) body.erase(quotes[k - 1], 1);
    return body;
}

struct Count {
    size_t right = 0, left = 0, wrong = 0;
    size_t write = 0, write_right = 0;   // of them to the tool with a path and a text, both required
};

void mistakes(Ctx& c, const std::string& repo) {
    const Texts texts = own_texts(repo);
    Rng r;
    if (const char* seed = std::getenv("SEED")) r.gen.seed(static_cast<unsigned>(std::atoi(seed)));
    Lag lag;
    Count per[2][kMistakes];   // with the tools' schemas, without
    json::Document got;
    const auto args = [&](std::string_view tool, size_t order, const std::vector<std::string>& s) {
        // s: path, then the texts, JSON strings with their quotes
        std::string t = tool == "note"  ? (order % 2 ? R"({"path": )" + s[0] + R"(, "text": )" + s[1] + "}" : R"({"text": )" + s[1] + R"(, "path": )" + s[0] + "}")
                        : tool == "write" ? (order % 2 ? R"({"path": )" + s[0] + R"(, "content": )" + s[1] + "}" : R"({"content": )" + s[1] + R"(, "path": )" + s[0] + "}")
                        : tool == "edit"  ? R"({"path": )" + s[0] + R"(, "old": )" + s[1] + R"(, "new": )" + s[2] + (order % 2 ? R"(, "all": true})" : "}")
                                          : R"({"path": )" + s[0] + R"(, "edits": [{"old": )" + s[1] + R"(, "new": )" + s[2] + R"(}, {"old": "a\"b\"", "new": "c"}]})";
        return t;
    };
    const auto lose = [&](const std::string& text, Mistake m) { return '"' + with_mistake(text.substr(1, text.size() - 2), m, r) + '"'; };
    for (size_t w = 0; w < texts.windows.size(); ++w) {
        const std::string& window = texts.windows[w];
        // an edit's two texts: a few lines of the window, not whole ones
        const size_t third = window.size() / 3;
        const auto valid_cut = [&](size_t i) {
            while (i < window.size() && (static_cast<unsigned char>(window[i]) & 0xC0) == 0x80) ++i;
            return i;
        };
        const size_t x = valid_cut(third), y = valid_cut(2 * third);
        for (int k = 0; k < kMistakes; ++k) {
            const auto m = static_cast<Mistake>(k);
            for (const std::string_view tool : {"write", "note", "edit", "edits"}) {
                const bool two = tool == "edit" || tool == "edits";
                if (m == both_strings && !two) continue;
                std::vector<std::string> good = {jstr("src/file.cpp"), jstr(window)};
                if (two) good = {jstr("src/file.cpp"), jstr(window.substr(x, y - x)), jstr(window.substr(y))};
                std::vector<std::string> bad = good;
                const size_t order = r.below(2), at = 1 + r.below(good.size() - 1);
                if (m == extra_backslash || m == extra_and_lost) {
                    std::string& s = bad[r.one_in(2) ? 0 : at];
                    if (m == extra_and_lost) bad[at] = lose(bad[at], one_quote);
                    s.insert(s.size() - 1, 1, '\\');
                } else if (m == lost_quote || m == two_mistakes) {   // a text that ends in a quoted word: "word\" and no end, or "word" with its end for both
                    good[at] = jstr(window.substr(0, valid_cut(r.below(window.size()))) + " \"word\"");
                    bad = good;
                    if (r.one_in(2)) bad[at].pop_back();
                    else bad[at].replace(bad[at].size() - 9, 9, "\"word\"");
                    if (m == two_mistakes) bad[at] = '"' + with_mistake(bad[at].substr(1), one_quote, r);
                } else if (m == both_strings) {
                    bad[1] = lose(bad[1], one_quote);
                    bad[2] = lose(bad[2], one_quote);
                } else if (m != key_backslash && m != text_behind) {
                    bad[at] = lose(bad[at], m);
                }
                const std::string right = args(tool, order, good);
                std::string broken = args(tool, order, bad);
                if (m == key_backslash)   // in the first key or the last
                    broken.insert(r.one_in(2) ? broken.find(R"(": )") : broken.rfind(R"(": ")"), 1, '\\');
                if (m == text_behind) broken += r.one_in(2) ? right.substr(right.rfind('"')) : "\n" + right;
                if (broken == right || (m != text_behind && got.parse(broken))) continue;
                for (const bool schema : {true, false}) {
                    const std::span<const ToolSpec> tools = schema ? c.tools.specs : std::span<const ToolSpec>{};
                    if (m == one_quote) lag.add(c, tool, right, tools);
                    const Run out = run(c.parser, tools, c.call(tool, broken));
                    const Reply::Call& call = out.reply.calls.at(0);
                    expect(call.streamed == call.args, "mend: the pieces do not join to the arguments");
                    Count& n = per[schema ? 0 : 1][m];
                    n.write += tool == "write";
                    n.write_right += tool == "write" && call.args == right;
                    if (call.args == right) {
                        ++n.right;
                    } else if (!got.parse(call.args)) {
                        ++n.left;
                        expect(call.args == broken, "mend: a call that stays broken is not as written: '%.200s'", call.args.c_str());
                    } else {
                        ++n.wrong;
                        expect(false, "mend: %s, %s, %s schema, %s: '%s'", kMistakeNames[m], std::string(tool).c_str(), schema ? "with a" : "without",
                               broken.starts_with(call.args) ? "cut" : "wrong", call.args.c_str());
                    }
                }
            }
        }
    }
    const auto percent = [](size_t n, size_t of) { return 100 * static_cast<double>(n) / static_cast<double>(std::max<size_t>(of, 1)); };
    for (const bool schema : {true, false}) {
        Count all;
        for (int m = 0; m < kMistakes; ++m) {
            const Count& n = per[schema ? 0 : 1][m];
            const size_t sum = n.right + n.left + n.wrong;
            std::printf("mend: %s, %-22s %5zu calls: right %5.1f %%, as written %5.1f %%, wrong or cut %zu",
                        schema ? "with a schema" : "without one  ", kMistakeNames[m], sum, percent(n.right, sum), percent(n.left, sum), n.wrong);
            if (n.write != 0) std::printf(" (write: right %5.1f %%)", percent(n.write_right, n.write));
            std::printf("\n");
            all.right += n.right;
            all.left += n.left;
            all.wrong += n.wrong;
        }
        expect(all.wrong == 0 && all.right > all.left, "mend: %zu right, %zu as written, %zu wrong", all.right, all.left, all.wrong);
    }
    lag.print("our sources");
}

}  // namespace

void test_mend(const text::Tokenizer& tok, const std::string& repo) {
    const long long before = g_tally.fails, checks = g_tally.checks;
    const double t0 = now_s();
    Ctx c(tok);
    table(c);
    ends(c);
    valid(c);
    garbage(c);
    mistakes(c, repo);
    std::printf("mend: %lld checks, %lld failed, %.1f s\n", g_tally.checks - checks, g_tally.fails - before, now_s() - t0);
}

}  // namespace fp4::chat::test
