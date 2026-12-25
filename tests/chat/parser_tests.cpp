// parser_tests.cpp - the reply parser's streaming behaviour that the non-streaming reference cannot show
// (docs/nano/11-chat.md 6.4): when tool_start and tool_end come, held white space, cut calls and their raw text,
// characters cut by markers or dropped control tokens, the forced opening, reuse after reset; and the server's rules
// beyond the reference: calls that are text (Unknown, call_is_text) and a [TOOL_CALLS] in the thinking (think_calls).
#include <cstdio>
#include <string>

#include "tests/chat/check.h"

namespace fp4::chat::test {

namespace {

namespace tk = text::tekken;

Reply run(Parser& parser, const std::vector<TokenId>& ids, bool cap = false) {
    parser.reset(false, {});
    Reply r;
    feed(parser, ids, r, cap);
    return r;
}

// With the server's rules: the request's tools, what an unknown name becomes, whether the thinking may open calls.
// `thinking_ok`: in_thinking() was true at every token from the first [THINK] to the first [/THINK] (both left out).
Reply run_rules(Parser& parser, const std::vector<TokenId>& ids, std::span<const ToolSpec> tools, Unknown unknown,
                bool think_calls, bool* thinking_ok = nullptr) {
    parser.reset(false, tools, unknown, think_calls);
    Reply r;
    if (thinking_ok) {   // token by token, to watch in_thinking(); then the rest through feed()
        *thinking_ok = true;
        std::vector<Event> ev;
        size_t i = 0;
        bool in = false;
        for (; i < ids.size(); ++i) {
            if (in && ids[i] == text::tekken::kThinkEnd) break;
            if (in && !parser.in_thinking()) *thinking_ok = false;
            parser.push(ids[i], ev);
            for (const Event& e : ev) {
                if (e.kind == EventKind::reasoning) r.reasoning += e.text;
                if (e.kind == EventKind::content) r.content += e.text;
                if (e.kind == EventKind::tool_start) *thinking_ok = false;   // no call may open in this thinking
            }
            in = in || ids[i] == text::tekken::kThink;
        }
        const std::vector<TokenId> rest(ids.begin() + static_cast<ptrdiff_t>(i), ids.end());
        feed(parser, rest, r);
        return r;
    }
    feed(parser, ids, r);
    return r;
}

}  // namespace

void test_parser(const text::Tokenizer& tok) {
    const long long before = g_tally.fails, checks = g_tally.checks;
    Parser parser(tok);
    std::vector<Event> ev;
    const auto ids = [&](std::string_view s) { return reply_ids(tok, s); };

    // tool_start comes with [ARGS] and the stripped name; tool_end as soon as the JSON value is complete, or, when it has a
    // text in it (whose last "} may be its own), with the next token: </s>, a second call's [TOOL_CALLS]
    for (const std::string args : {"{\"days\": 3, \"at\": [\"x\"]}", "{\"city\": \"Paris\"}", "{\"a\": [{\"b\": \"\"}]}"}) {
        const bool text = args[2] != 'd';
        for (const TokenId next : {tk::kEos, tk::kToolCalls}) {
            parser.reset(false, {});
            bool start_at_args = false, end_at_brace = false, end_next = false;
            std::string name, sent;
            for (TokenId id : ids("[TOOL_CALLS] get_weather \n[ARGS]  " + args)) {
                parser.push(id, ev);
                for (const Event& e : ev) {
                    if (e.kind == EventKind::tool_start) {
                        start_at_args = id == tk::kArgs;
                        name = e.text;
                    }
                    if (e.kind == EventKind::tool_args) sent += e.text;
                    if (e.kind == EventKind::tool_end) end_at_brace = e.complete && e.text == args;
                }
            }
            expect(start_at_args && name == "get_weather", "parser: tool_start at [ARGS] with the stripped name ('%s')", name.c_str());
            expect(sent == (text ? args.substr(0, args.rfind('"')) : args) && end_at_brace != text && parser.call_open() == text,
                   "parser: %s when its value closes: '%s' was sent, tool_end %s", args.c_str(), sent.c_str(), end_at_brace ? "came" : "did not come");
            parser.push(next, ev);
            for (const Event& e : ev) {
                if (e.kind == EventKind::tool_args) sent += e.text;
                if (e.kind == EventKind::tool_end) end_next = e.complete && e.text == args;
            }
            expect(end_next == text && sent == args && parser.calls_complete() == 1, "parser: %s, the token behind it: '%s' was sent, tool_end %s",
                   args.c_str(), sent.c_str(), end_next ? "came" : "did not come");
            if (next != tk::kEos) continue;
            expect(parser.ended() && parser.finish_reason() == "tool_calls", "parser: finish_reason tool_calls");
            expect(!parser.push(1200, ev) && ev.empty(), "parser: nothing after the end");
        }
    }
    // in_thinking follows the markers
    {
        parser.reset(true, {});
        expect(!parser.in_thinking(), "parser: a reply starts as answer text");
        parser.push(tk::kThink, ev);
        expect(parser.in_thinking(), "parser: [THINK] opens the thinking");
        parser.push(tk::kThinkEnd, ev);
        expect(!parser.in_thinking(), "parser: [/THINK] closes it");
        parser.push(tk::kThink, ev);
        parser.push(tk::kToolCalls, ev);
        expect(!parser.in_thinking(), "parser: [TOOL_CALLS] ends the thinking");
    }
    // a call cut by the token cap: tool_end incomplete, raw text, finish length
    {
        const Reply r = run(parser, ids("[TOOL_CALLS]write[ARGS]{\"path\": \"a\", \"text\": \"unfinished  "), true);
        expect(r.calls.size() == 1 && !r.calls[0].complete && r.calls[0].args == "{\"path\": \"a\", \"text\": \"unfinished" &&
                   r.calls[0].raw == "[TOOL_CALLS]write[ARGS]{\"path\": \"a\", \"text\": \"unfinished  " &&
                   r.calls[0].streamed == r.calls[0].args && r.finish == "length" && parser.call_cut(),
               "parser: a cut call (args '%s', raw '%s')", r.calls.empty() ? "" : r.calls[0].args.c_str(),
               r.calls.empty() ? "" : r.calls[0].raw.c_str());
        for (const char* whole : {"{\"a\": 1}", "{\"a\": \"b\"}"})
            for (const char* more : {"", " and more"}) {
                const Reply done = run(parser, ids(std::string("[TOOL_CALLS]write[ARGS]") + whole + more), true);
                expect(done.calls.size() == 1 && done.calls[0].complete && done.calls[0].args == whole && done.calls[0].streamed == whole &&
                           done.finish == "length" && !parser.call_cut(),
                       "parser: a call whose value was complete is not cut by the cap (%s%s)", whole, more);
            }
        const std::string open = "{\"a\": \"print(\"}\") and";   // the cap came inside the text, not behind the value
        const Reply inside = run(parser, ids("[TOOL_CALLS]write[ARGS]" + open), true);
        expect(inside.calls.size() == 1 && !inside.calls[0].complete && inside.calls[0].args == open && inside.calls[0].streamed == open &&
                   parser.call_cut(),
               "parser: a call cut behind a quote and a } in its text ('%s')", inside.calls.empty() ? "" : inside.calls[0].args.c_str());
        const Reply stop = run(parser, ids("[TOOL_CALLS]write[ARGS]{\"a\": [1, 2</s>"));
        expect(stop.calls.size() == 1 && stop.calls[0].complete && stop.calls[0].args == "{\"a\": [1, 2" &&
                   stop.finish == "tool_calls",
               "parser: an unfinished value at </s> is the stripped text");
    }
    // the arguments: scalars as raw_decode reads them, empty as {}, no JSON as text
    {
        const struct {
            const char* reply;
            const char* args;
        } cases[] = {{"[TOOL_CALLS]f[ARGS]123abc</s>", "123"},
                     {"[TOOL_CALLS]f[ARGS] -1.5e3x</s>", "-1.5e3"},
                     {"[TOOL_CALLS]f[ARGS]0012</s>", "0"},
                     {"[TOOL_CALLS]f[ARGS]tru</s>", "tru"},
                     {"[TOOL_CALLS]f[ARGS]  \n </s>", "{}"},
                     {"[TOOL_CALLS]f</s>", "{}"},
                     {"[TOOL_CALLS]f[ARGS]\"s\\\"}\" tail</s>", "\"s\\\"}\""},
                     {"[TOOL_CALLS]f[ARGS]{\"a\" 1} {\"b\": 2}</s>", "{\"a\" 1} {\"b\": 2}"},
                     {"[TOOL_CALLS]f[ARGS][[1], {\"x\": \"]\"}]]]</s>", "[[1], {\"x\": \"]\"}]"},
                     {"[TOOL_CALLS]f[ARGS]{\"a\": \"b\"} and more</s>", "{\"a\": \"b\"}"},
                     {"[TOOL_CALLS]f[ARGS]{\"a\": \"b\"} {\"a\": \"b\"}\n{\"c\": \"d\"}</s>", "{\"a\": \"b\"}"},
                     {"[TOOL_CALLS]f[ARGS]{\"a\": \"b\"}\"}</s>", "{\"a\": \"b\"}\"}"},
                     {"[TOOL_CALLS]f[ARGS]{\"a\": 1}[TOOL_CALLS]g[ARGS]{}</s>", "{\"a\": 1}"}};
        for (const auto& c : cases) {
            const Reply r = run(parser, ids(c.reply));
            expect(!r.calls.empty() && r.calls[0].args == c.args && r.calls[0].streamed == c.args,
                   "parser: %s gives arguments '%s', not '%s'", c.reply, c.args, r.calls.empty() ? "-" : r.calls[0].args.c_str());
        }
        const Reply two = run(parser, ids("[TOOL_CALLS]f[ARGS]{\"a\": 1}[TOOL_CALLS]g[ARGS]{}</s>"));
        expect(two.calls.size() == 2 && two.calls[1].name == "g" && two.calls[1].args == "{}", "parser: two calls");
    }
    // a quote without its backslash, a backslash before the quote that ends a string, and one that could be either: what
    // comes before it goes out piece by piece, the rest when the call is over (mend_tests.cpp has many more)
    const struct {
        const char *args, *want;
    } quotes[] = {{R"({"path": "docs/a.md", "text": "tag `"refund"` at 5\n", "n": 1})", R"({"path": "docs/a.md", "text": "tag `\"refund\"` at 5\n", "n": 1})"},
                  {R"({"text": "// a first line\n", "path": "x\\sky.glsl\"})", R"({"text": "// a first line\n", "path": "x\\sky.glsl"})"},
                  {R"({"text": "// a first line\n", "path": "27\"})", R"({"text": "// a first line\n", "path": "27\"})"}};
    for (const auto& c : quotes) {
        const Reply r = run(parser, ids(std::string("[TOOL_CALLS]f[ARGS]") + c.args + "</s>"));
        expect(r.calls.size() == 1 && r.calls[0].complete && r.calls[0].args == c.want && r.calls[0].streamed == c.want && r.pieces.size() > 8,
               "parser: %s gives arguments '%s' in %zu pieces", c.args, r.calls.empty() ? "-" : r.calls[0].args.c_str(), r.pieces.size());
    }
    // white space: content held before a call and dropped; reasoning's trailing white space dropped; content's sent
    {
        Reply r = run(parser, ids("  \n[TOOL_CALLS]f[ARGS]{}</s>"));
        expect(r.content.empty() && r.calls.size() == 1, "parser: white space before a call is no content");
        r = run(parser, ids("Done.  \n</s>"));
        expect(r.content == "Done.  \n", "parser: content keeps trailing white space without calls ('%s')", r.content.c_str());
        r = run(parser, ids("[THINK] a \n[/THINK]\n\nB</s>"));
        expect(r.reasoning == " a" && r.content == "\n\nB", "parser: reasoning '%s', content '%s'", r.reasoning.c_str(),
               r.content.c_str());
        r = run(parser, ids("x [ARGS] y</s>"));
        expect(r.content == "x [ARGS] y", "parser: [ARGS] outside a call is text");
        r = run(parser, ids("[TOOL_CALLS]f[ARGS]{\"a\": \"[THINK]\"[THINK]}</s>"));
        expect(r.calls.size() == 1 && r.calls[0].args == "{\"a\": \"[THINK]\"[THINK]}",
               "parser: markers inside arguments are text ('%s')", r.calls.empty() ? "" : r.calls[0].args.c_str());
        r = run(parser, ids("[TOOL_CALLS]get_weather{\"city\": \"Nice\"} x</s>"));
        expect(r.calls.size() == 1 && r.calls[0].name == "get_weather" && r.calls[0].args == "{\"city\": \"Nice\"}",
               "parser: name{...} without [ARGS]");
        // white space at the end of a piece is held until text follows: no streamed piece ends with it here
        r = run(parser, ids("A  B   [THINK]t  [/THINK]C</s>"));
        bool held = true;
        for (const auto& [kind, piece] : r.pieces)
            if ((kind == EventKind::content || kind == EventKind::reasoning) && piece.ends_with(' ')) held = false;
        expect(held && r.content == "A  B   C" && r.reasoning == "t", "parser: held white space goes out before the next text");
    }
    // characters: a marker cuts one (U+FFFD); a dropped control token does not; ids out of range are dropped
    {
        const std::string euro = "\xE2\x82\xAC";
        std::vector<TokenId> v = {1000 + 0xE2, 1000 + 0x82, tk::kThink, 1000 + 0xAC, tk::kEos};
        Reply r = run(parser, v);
        expect(r.content == "\xEF\xBF\xBD" && r.reasoning == "\xEF\xBF\xBD", "parser: a marker cuts a character");
        v = {1000 + 0xE2, tk::kInst, 1000 + 0x82, 17, 999, 1000 + 0xAC, tk::kEos};
        r = run(parser, v);
        expect(r.content == euro, "parser: dropped control tokens do not cut a character ('%s')", r.content.c_str());
        v = {1000 + 'a', 300000, -5, 1000 + 'b', tk::kEos};
        r = run(parser, v);
        expect(r.content == "ab", "parser: ids outside the vocabulary are dropped");
        v = {tk::kToolCalls, 1000 + 'f', tk::kArgs, 1000 + '"', 1000 + 0xE2, 1000 + 0x82, tk::kToolCalls, 1000 + 'g',
             tk::kEos};
        r = run(parser, v);
        expect(r.calls.size() == 2 && r.calls[0].args == "\"\xEF\xBF\xBD", "parser: a call ended inside a character");
    }
    // the forced opening: the server feeds [TOOL_CALLS]name[ARGS], the model goes on with the arguments
    {
        std::vector<TokenId> v;
        Encoder::forced_opening_ids(tok, "get_weather", v);
        const std::vector<TokenId> rest = ids("{\"city\": \"Rome\"}</s>");
        v.insert(v.end(), rest.begin(), rest.end());
        const Reply r = run(parser, v);
        expect(r.calls.size() == 1 && r.calls[0].name == "get_weather" && r.calls[0].args == "{\"city\": \"Rome\"}",
               "parser: a forced call");
    }
    // Calls that are text (reset's `unknown`): the text the model wrote, white space around it included, the reply
    // where it was; a later call is a call (index 0), finish_reason counts only calls
    {
        ToolSpec read_file, f;
        read_file.name = "read_file";
        f.name = "f";
        const std::vector<ToolSpec> offered = {read_file}, offered_f = {f};
        const std::string around = "Hi.\n\n[TOOL_CALLS]terminal[ARGS]{\"cmd\": \"ls\"}\n\nDone.";
        Reply r = run_rules(parser, ids(around + "</s>"), {}, Unknown::text, true);
        expect(r.content == around && r.calls.empty() && r.finish == "stop" && parser.calls_complete() == 0,
               "parser: a call without tools is text, the white space around it too ('%s', %zu calls, finish %s)",
               r.content.c_str(), r.calls.size(), r.finish.c_str());
        const std::string foreign = "[TOOL_CALLS]I should read it.[/THINK][TOOL_CALLS]read_file[ARGS]{\"path\": \"a\"}";
        r = run_rules(parser, ids(foreign + "[TOOL_CALLS]read_file[ARGS]{}</s>"), offered, Unknown::name_like, true);
        expect(r.content == foreign && r.calls.size() == 1 && r.calls[0].name == "read_file" && r.calls[0].args == "{}" &&
                   r.order_ok && r.finish == "tool_calls",
               "parser: a name no client could offer is text, the call after it call 0 ('%s', %zu calls)", r.content.c_str(),
               r.calls.size());
        r = run_rules(parser, ids("[TOOL_CALLS]terminal[ARGS]{}</s>"), offered, Unknown::name_like, true);
        expect(r.calls.size() == 1 && r.calls[0].name == "terminal" && r.content.empty(),
               "parser: under name_like an unknown name a client could offer is a call");
        r = run_rules(parser, ids("[TOOL_CALLS]read_file[ARGS]{}</s>"), offered, Unknown::text, true);
        expect(r.calls.size() == 1 && r.content.empty(), "parser: under text an offered name is a call");
        r = run_rules(parser, ids("[TOOL_CALLS]terminal{\"a\": 1} tail</s>"), {}, Unknown::text, true);
        expect(r.content == "[TOOL_CALLS]terminal{\"a\": 1} tail" && r.calls.empty(),
               "parser: a text call written name{...} ('%s')", r.content.c_str());
        r = run_rules(parser, ids("Ok [TOOL_CALLS]terminal</s>"), {}, Unknown::text, true);
        expect(r.content == "Ok [TOOL_CALLS]terminal" && r.calls.empty() && r.finish == "stop",
               "parser: a text call without [ARGS] at the end ('%s')", r.content.c_str());
        r = run_rules(parser, ids("  \n[TOOL_CALLS]f[ARGS]{}</s>"), offered_f, Unknown::name_like, true);
        expect(r.content.empty() && r.calls.size() == 1, "parser: white space before a real call is still no content");
        // in the thinking: a text call is thinking text and the thinking goes on
        bool thinking_ok = false;
        r = run_rules(parser, ids("[THINK]plan [TOOL_CALLS]bad name[ARGS]{} more[/THINK]Answer.</s>"), offered, Unknown::name_like,
                      true);
        expect(r.reasoning == "plan [TOOL_CALLS]bad name[ARGS]{} more" && r.content == "Answer." && r.calls.empty(),
               "parser: a text call in the thinking is thinking (reasoning '%s', content '%s')", r.reasoning.c_str(),
               r.content.c_str());
        // think_calls false (a forced call): a [TOOL_CALLS] in the thinking is thinking text, in_thinking() all along
        r = run_rules(parser, ids("[THINK]x[TOOL_CALLS]f[ARGS]{}y[/THINK][TOOL_CALLS]f[ARGS]{\"a\": 1}</s>"), offered_f,
                      Unknown::name_like, false, &thinking_ok);
        expect(thinking_ok && r.reasoning == "x[TOOL_CALLS]f[ARGS]{}y" && r.calls.size() == 1 && r.calls[0].args == "{\"a\": 1}",
               "parser: think_calls false: a call in the thinking is thinking (reasoning '%s', %zu calls, in_thinking %s)",
               r.reasoning.c_str(), r.calls.size(), thinking_ok ? "throughout" : "lost");
        r = run_rules(parser, ids("[THINK]x[TOOL_CALLS]f[ARGS]{}y[/THINK]</s>"), offered_f, Unknown::name_like, true);
        expect(r.reasoning == "x" && r.calls.size() == 1, "parser: think_calls true: the call in the thinking is a call");
        // no tools and every unknown name text: the thinking never opens a call, whatever think_calls says
        r = run_rules(parser, ids("[THINK]x[TOOL_CALLS]terminal[ARGS]{}y[/THINK]z</s>"), {}, Unknown::text, true, &thinking_ok);
        expect(thinking_ok && r.reasoning == "x[TOOL_CALLS]terminal[ARGS]{}y" && r.content == "z" && r.calls.empty(),
               "parser: no tools: a [TOOL_CALLS] in the thinking is thinking (reasoning '%s', content '%s', in_thinking %s)",
               r.reasoning.c_str(), r.content.c_str(), thinking_ok ? "throughout" : "lost");
        // call_is_text (lever 70: the engine's call tracking asks it with a name's ids at its [ARGS]): the parser's verdict
        struct Verdict {
            const char* name;
            std::span<const ToolSpec> tools;
            Unknown unknown;
            bool text;
        };
        const Verdict verdicts[] = {
            {"read_file", offered, Unknown::name_like, false}, {"I should read it.", offered, Unknown::name_like, true},
            {"terminal", offered, Unknown::name_like, false},  {"terminal", offered, Unknown::text, true},
            {"read_file", offered, Unknown::text, false},      {"bad name", offered, Unknown::call, false},
            {" read_file ", offered, Unknown::text, false},    {"terminal", {}, Unknown::text, true}};
        for (const Verdict& v : verdicts) {
            const bool text = call_is_text(tok, v.tools, v.unknown, ids(v.name));
            expect(text == v.text, "parser: call_is_text('%s', %zu tools, unknown %d): %s, want %s", v.name, v.tools.size(),
                   static_cast<int>(v.unknown), text ? "text" : "a call", v.text ? "text" : "a call");
        }
    }
    // finish(): length, cancelled; reset() makes a used parser new
    {
        parser.reset(false, {});
        for (TokenId id : ids("Hello")) parser.push(id, ev);
        parser.finish(EndReason::cancelled, ev);
        bool end = false;
        for (const Event& e : ev) end |= e.kind == EventKind::end && e.reason == EndReason::cancelled;
        expect(end && parser.ended() && parser.finish_reason() == "stop", "parser: a cancelled reply");
        parser.finish(EndReason::length, ev);
        expect(ev.empty() && parser.finish_reason() == "stop", "parser: finish after the end changes nothing");
        const std::vector<TokenId> v = ids("[THINK]r[/THINK]a[TOOL_CALLS]f[ARGS]{\"x\": 1}</s>");
        const Reply a = run(parser, v), b = run(parser, v);
        expect(a.reasoning == b.reasoning && a.content == b.content && a.calls.size() == 1 && b.calls.size() == 1 &&
                   a.calls[0].args == b.calls[0].args && a.pieces == b.pieces,
               "parser: the same reply twice after reset");
    }
    std::printf("parser: %lld checks of event timing, held white space, cut calls, arguments, characters, the forced "
                "opening, calls that are text, calls in the thinking and reset, %lld failed\n",
                g_tally.checks - checks, g_tally.fails - before);
}

}  // namespace fp4::chat::test
