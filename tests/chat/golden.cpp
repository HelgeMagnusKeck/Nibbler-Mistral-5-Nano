// golden.cpp - the worked examples of docs/nano/11-chat.md section 7 (tools/nano/chat_examples.json, written by
// tools/nano/chat_ref.py): six requests to their exact prompt (text, ids, every segment) and the replies to their
// parsed values; also compare_parsed(), the comparison of a streamed reply with chat_ref's non-streaming result.
#include <cstdio>
#include <string>

#include "src/chat/pytext.h"
#include "tests/chat/check.h"

namespace fp4::chat::test {

namespace {

std::string show(std::string_view s) {   // a value for a failure line, cut short, control bytes visible
    std::string o;
    for (unsigned char c : s.substr(0, 160)) {
        if (c == '\n') o += "\\n";
        else if (c < 0x20) o += '?';
        else o += static_cast<char>(c);
    }
    if (s.size() > 160) o += "...";
    return o;
}

}  // namespace

// The streamed reply `got` against chat_ref's parsed values `want` ({reasoning, content, tool_calls, finish_reason}).
// One deliberate difference (README): with calls, content's leading white space is streamed once real content
// follows, while the non-streaming value strips both ends; `lead` counts the replies where that mattered.
bool compare_parsed(const Reply& got, const json::Value& want, const std::string& what, long long* lead) {
    bool ok = true;
    const auto check = [&](bool c, const char* field, std::string_view g, std::string_view w) {
        if (!c) {
            expect(false, "%s: %s is '%s', expected '%s'", what.c_str(), field, show(g).c_str(), show(w).c_str());
            ok = false;
        }
    };
    const json::Value& calls = want["tool_calls"];
    check(got.reasoning == want["reasoning"].as_string(), "reasoning", got.reasoning, want["reasoning"].as_string());
    std::string_view content = got.content;
    if (calls.size() > 0) {
        content = py::lstrip(content);
        if (lead != nullptr && content.size() != got.content.size()) ++*lead;
    }
    check(content == want["content"].as_string(), "content", content, want["content"].as_string());
    check(got.calls.size() == calls.size(), "the number of calls", std::to_string(got.calls.size()),
          std::to_string(calls.size()));
    for (size_t i = 0; i < got.calls.size() && i < calls.size(); ++i) {
        const Reply::Call& c = got.calls[i];
        check(c.name == calls[i]["name"].as_string(), "a call's name", c.name, calls[i]["name"].as_string());
        check(c.args == calls[i]["arguments"].as_string(), "a call's arguments", c.args, calls[i]["arguments"].as_string());
        check(c.streamed == c.args, "a call's streamed arguments", c.streamed, c.args);
        check(c.ended, "the call's tool_end", "missing", "sent");
    }
    check(got.finish == want["finish_reason"].as_string(), "finish_reason", got.finish, want["finish_reason"].as_string());
    check(got.ends == 1, "the number of end events", std::to_string(got.ends), "1");
    check(got.order_ok, "the order of tool events", "wrong", "start, args, end");
    if (ok) expect(true, "");
    return ok;
}

void test_goldens(const text::Tokenizer& tok, const std::string& repo) {
    JsonFile f;
    const std::string path = repo + "/tools/nano/chat_examples.json";
    if (!expect(f.load(path), "goldens: cannot read %s", path.c_str())) return;
    Encoder enc(tok);
    Parser parser(tok);
    Prompt p;
    std::string error;
    EncodeOptions eo;
    eo.want_text = true;
    int prompts_ok = 0, prompts = 0, segs = 0, replies_ok = 0, replies = 0;
    for (const json::Value& ex : f.root()["prompts"].items()) {
        ++prompts;
        const std::string title(ex["title"].as_string());
        if (!expect(enc.encode(ex["request"], p, &error, eo), "goldens %s: %s", title.c_str(), error.c_str())) continue;
        bool ok = expect(p.text == ex["text"].as_string(), "goldens %s: text\n    got  %s\n    want %s", title.c_str(),
                         show(p.text).c_str(), show(ex["text"].as_string()).c_str());
        const json::Value& want_ids = ex["ids"];
        bool same = p.ids.size() == want_ids.size();
        for (size_t i = 0; same && i < p.ids.size(); ++i) same = p.ids[i] == want_ids[i].as_int64();
        ok &= expect(same, "goldens %s: ids differ (%zu tokens, expected %zu)", title.c_str(), p.ids.size(), want_ids.size());
        const json::Value& ws = ex["segments"];
        ok &= expect(p.segments.size() == ws.size(), "goldens %s: %zu segments, expected %zu", title.c_str(),
                     p.segments.size(), ws.size());
        for (size_t k = 0; k < p.segments.size() && k < ws.size(); ++k) {
            const Segment& s = p.segments[k];
            const std::string_view t = std::string_view(p.text).substr(s.text_begin, s.text_end - s.text_begin);
            bool seg_ok = s.special == (ws[k]["kind"].as_string() == "S") && t == ws[k]["text"].as_string() &&
                          s.token_end - s.token_begin == ws[k]["ids"].size();
            for (size_t i = 0; seg_ok && i < ws[k]["ids"].size(); ++i)
                seg_ok = p.ids[s.token_begin + i] == ws[k]["ids"][i].as_int64();
            ok &= expect(seg_ok, "goldens %s: segment %zu ('%s')", title.c_str(), k, show(t).c_str());
            segs += seg_ok;
        }
        prompts_ok += ok;
        if (const json::Value* r = ex.find("reply")) {
            ++replies;
            std::vector<TokenId> ids;
            for (const json::Value& v : (*r)["ids"].items()) ids.push_back(static_cast<TokenId>(v.as_int64()));
            expect(ids == reply_ids(tok, (*r)["text"].as_string()), "goldens %s: the reply's ids", title.c_str());
            parser.reset(p.thinking(), p.tools);
            Reply got;
            feed(parser, ids, got, ids.empty() || ids.back() != text::tekken::kEos);
            replies_ok += compare_parsed(got, (*r)["parsed"], "goldens " + title + " reply", nullptr);
        }
    }
    for (const json::Value& ex : f.root()["replies"].items()) {
        ++replies;
        const std::string title(ex["title"].as_string());
        std::vector<TokenId> ids;
        for (const json::Value& v : ex["ids"].items()) ids.push_back(static_cast<TokenId>(v.as_int64()));
        parser.reset(false, {});
        Reply got;
        feed(parser, ids, got, ids.empty() || ids.back() != text::tekken::kEos);
        replies_ok += compare_parsed(got, ex["parsed"], "goldens reply " + title, nullptr);
    }
    std::printf("goldens: %d/%d prompts exact (text, ids; %d segments), %d/%d replies parsed as chat_ref parses them\n",
                prompts_ok, prompts, segs, replies_ok, replies);
    expect(prompts == 6 && replies == 11, "goldens: %d prompts and %d replies, expected 6 and 11", prompts, replies);
}

}  // namespace fp4::chat::test
