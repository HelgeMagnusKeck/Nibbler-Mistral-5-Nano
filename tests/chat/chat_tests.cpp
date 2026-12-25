// chat_tests: the Mistral v15 chat encoder and the reply parser against the worked examples of docs/nano/11-chat.md
// (tools/nano/chat_examples.json), the encoder's own rules, generated requests and replies checked by
// tools/nano/chat_ref.py (cases.json), hand-written parser cases, tool-call arguments with misplaced backslashes, hostile
// output and speed. Exit 0 if all passed.
//   chat_tests [model dir] [goldens] [encoder] [cases] [parser] [mend] [speed]      (no section named: all of them)
#include <cstdio>
#include <cstring>

#include "tests/chat/check.h"

#ifndef FP4_REPO_DIR
#error FP4_REPO_DIR must be set by CMake
#endif

namespace fp4::chat::test {

void feed(Parser& parser, const std::vector<TokenId>& ids, Reply& out, bool cap) {
    std::vector<Event> events;
    const auto take = [&] {
        for (const Event& e : events) {
            Reply::Call* call = out.calls.empty() ? nullptr : &out.calls.back();
            switch (e.kind) {
                case EventKind::reasoning: out.reasoning += e.text; break;
                case EventKind::content: out.content += e.text; break;
                case EventKind::tool_start:
                    if (call != nullptr && !call->ended) out.order_ok = false;
                    out.calls.push_back({std::string(e.text), {}, {}, true, false, {}});
                    if (e.call + 1 != out.calls.size()) out.order_ok = false;
                    break;
                case EventKind::tool_args:
                    if (call == nullptr || call->ended || e.call + 1 != out.calls.size()) out.order_ok = false;
                    else call->streamed += e.text;
                    break;
                case EventKind::tool_end:
                    if (call == nullptr || call->ended || e.call + 1 != out.calls.size() || e.name != call->name) {
                        out.order_ok = false;
                        break;
                    }
                    call->args = e.text;
                    call->complete = e.complete;
                    call->raw = e.raw;
                    call->ended = true;
                    break;
                case EventKind::end: ++out.ends; break;
            }
            if (e.kind != EventKind::end && e.kind != EventKind::tool_end) out.pieces.emplace_back(e.kind, std::string(e.text));
        }
    };
    for (TokenId id : ids) {
        const bool done = parser.push(id, events);
        take();
        if (done) break;
    }
    if (!parser.ended()) {
        parser.finish(cap ? EndReason::length : EndReason::stop, events);
        take();
    }
    out.finish = parser.finish_reason();
}

}  // namespace fp4::chat::test

int main(int argc, char** argv) {
    using namespace fp4;
    using namespace fp4::chat::test;
    std::string model = default_model_dir();
    constexpr int kSections = 6;
    bool sections[kSections] = {};
    bool any = false;
    const char* names[kSections] = {"goldens", "encoder", "cases", "parser", "mend", "speed"};
    for (int a = 1; a < argc; ++a) {
        bool known = false;
        for (int s = 0; s < kSections; ++s)
            if (std::strcmp(argv[a], names[s]) == 0) sections[s] = known = any = true;
        if (!known) model = argv[a];
    }
    if (!any)
        for (bool& s : sections) s = true;
    const std::string repo = FP4_REPO_DIR;
    const double t0 = now_s();
    text::Tokenizer tok;
    std::string error;
    if (!tok.load(model, &error)) {
        std::printf("FAIL load %s: %s\n", model.c_str(), error.c_str());
        return 1;
    }
    std::printf("tokenizer: %s, %.0f ms\n", model.c_str(), (now_s() - t0) * 1e3);
    if (sections[0]) test_goldens(tok, repo);
    if (sections[1]) test_encoder(tok);
    if (sections[2]) test_cases(tok, repo);
    if (sections[3]) test_parser(tok);
    if (sections[4]) test_mend(tok, repo);
    if (sections[5]) test_speed(tok, repo);
    std::printf("%lld checks, %lld failed, %.1f s\n", g_tally.checks, g_tally.fails, now_s() - t0);
    std::printf("%s\n", g_tally.fails == 0 ? "PASS" : "FAIL");
    return g_tally.fails == 0 ? 0 : 1;
}
