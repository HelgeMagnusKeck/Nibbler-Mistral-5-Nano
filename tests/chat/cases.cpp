// cases.cpp - the generated cases (cases.json, written by gen_cases.py from tools/nano/chat_ref.py): random requests
// with merged runs, past thinking, calls with every kind of arguments, results out of order and a continued last
// message must give chat_ref's prompt exactly; random replies with stray markers, cut characters and broken JSON must
// stream to chat_ref's parsed values, but for calls that go on behind a complete value with what may be the rest of a
// text in it (README, "Choices"): these come as written.
#include <cstdio>
#include <string>

#include "tests/chat/check.h"

namespace fp4::chat::test {

void test_cases(const text::Tokenizer& tok, const std::string& repo) {
    const double t0 = now_s();
    JsonFile f;
    const std::string path = repo + "/tests/chat/cases.json";
    if (!expect(f.load(path), "cases: cannot read %s (run tests/chat/gen_cases.py)", path.c_str())) return;
    Encoder enc(tok);
    Prompt p;
    std::string error;
    EncodeOptions eo;
    eo.want_text = true;
    long long prompts = 0, prompts_ok = 0, tokens = 0;
    int index = 0;
    for (const json::Value& c : f.root()["prompts"].items()) {
        ++prompts;
        ++index;
        if (!expect(enc.encode(c["request"], p, &error, eo), "cases: prompt %d refused: %s", index, error.c_str())) continue;
        const json::Value& ids = c["ids"];
        bool same = p.ids.size() == ids.size();
        size_t at = 0;
        for (; same && at < p.ids.size(); ++at) same = p.ids[at] == ids[at].as_int64();
        bool ok = expect(same, "cases: prompt %d ids differ at %zu (%zu tokens, expected %zu)", index, at ? at - 1 : 0,
                         p.ids.size(), ids.size());
        ok &= expect(p.text == c["text"].as_string(), "cases: prompt %d text differs", index);
        const json::Value& segs = c["segs"];
        bool segs_ok = p.segments.size() == segs.size();
        for (size_t k = 0; segs_ok && k < segs.size(); ++k) {
            const Segment& s = p.segments[k];
            segs_ok = s.special == (segs[k][0].as_int64() == 1) &&
                      s.text_end - s.text_begin == static_cast<uint32_t>(segs[k][1].as_int64());
        }
        ok &= expect(segs_ok, "cases: prompt %d segments differ", index);
        // turns cover the prompt without gaps, in order
        uint32_t next = 0;
        bool turns_ok = true;
        for (const Turn& t : p.turns) {
            if (t.token_begin != next || t.token_end < t.token_begin) turns_ok = false;
            next = t.token_end;
        }
        ok &= expect(turns_ok && next == p.ids.size(), "cases: prompt %d turns do not cover the prompt", index);
        prompts_ok += ok;
        tokens += static_cast<long long>(p.ids.size());
    }

    Parser parser(tok);
    long long replies = 0, replies_ok = 0, with_calls = 0, lead = 0, whole = 0;
    index = 0;
    for (const json::Value& c : f.root()["replies"].items()) {
        ++replies;
        ++index;
        std::vector<TokenId> ids;
        for (const json::Value& v : c["ids"].items()) ids.push_back(static_cast<TokenId>(v.as_int64()));
        parser.reset(false, {});
        Reply got;
        feed(parser, ids, got, c["cap"].as_bool());
        // chat_ref takes the first JSON value of a call and drops what follows. We do not where a quote or a backslash in
        // that says the value may have ended inside a text: checked here, and then the reference's text compared.
        const json::Value& calls = c["parsed"]["tool_calls"];
        for (size_t k = 0; k < std::min(got.calls.size(), calls.size()); ++k) {
            Reply::Call& call = got.calls[k];
            const std::string_view first = calls[k]["arguments"].as_string();
            if (call.args.size() <= first.size() || !call.args.starts_with(first) || !first.ends_with('}')) continue;
            if (call.args.find_first_of("\"\\", first.size()) == std::string::npos || first.find('"') == std::string_view::npos) continue;
            ++whole;
            expect(call.args == call.streamed, "cases: reply %d: the pieces do not join to the arguments", index);
            call.args = call.streamed = first;
        }
        with_calls += c["parsed"]["tool_calls"].size() > 0;
        replies_ok += compare_parsed(got, c["parsed"], "cases: reply " + std::to_string(index), &lead);
    }
    std::printf("cases: %lld/%lld generated prompts exact (%lld tokens; text, ids, segments, turns), %lld/%lld replies "
                "parsed as chat_ref parses them (%lld with calls; %lld streamed leading white space before calls; %lld "
                "calls not cut to their first value), %.1f s\n",
                prompts_ok, prompts, tokens, replies_ok, replies, with_calls, lead, whole, now_s() - t0);
    expect(prompts >= 100 && replies >= 1000, "cases: too few cases in %s", path.c_str());
    expect(whole * 100 < with_calls * 3, "cases: %lld calls were not cut to their first value", whole);
}

}  // namespace fp4::chat::test
