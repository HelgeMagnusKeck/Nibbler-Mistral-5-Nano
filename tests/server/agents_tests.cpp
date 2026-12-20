// agents_tests.cpp - the agents view (src/server/agents.h): grouping of hand-made monitor records (a multi-turn
// conversation, a subagent, a title request joining, a summary continuing, a cut input), the states, the details and
// their wrapping; then GET /api/agents and /api/agents/detail with the FakeEngine (slot of a running request, a tool
// call, a follow-up, refusals).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>

#include "src/server/agents.h"
#include "src/text/utf8.h"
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

// A record as the server opens it: the request printed with indent 2 (what the monitor keeps).
std::shared_ptr<MonitorRecord> add(Monitor& m, double at, std::string_view request) {
    auto r = m.open("/v1/chat/completions", at);
    J j(request);
    if (!expect(j.ok, "agents: test request parses: %.80s", std::string(request).c_str())) return r;
    std::string text;
    json::dump(j.root(), text, {.ensure_ascii = false, .indent = std::string_view("  ")});
    std::lock_guard lock(r->mu);
    r->input.add(text, kMonitorChars);
    if (j.root().find("tools")) r->tools = "[{\"name\": \"x\"}]";
    return r;
}

std::string chat(std::string_view sys, std::initializer_list<std::string_view> turns, bool tools) {
    std::string s = "{\"model\": \"m\", \"messages\": [{\"role\": \"system\", \"content\": " + q(sys) + "}";
    bool user = true;
    for (std::string_view t : turns) {
        s += ", {\"role\": \"" + std::string(user ? "user" : "assistant") + "\", \"content\": " + q(t) + "}";
        user = !user;
    }
    s += "]";
    if (tools) s += ", \"tools\": [{\"type\": \"function\", \"function\": {\"name\": \"read\", \"parameters\": {}}}]";
    return s + "}";
}

void rec_run(MonitorRecord& r) {
    std::lock_guard lock(r.mu);
    r.state = "generating";
    r.prompt_tokens = 1000;
}
void rec_think(MonitorRecord& r, std::string_view t) {
    std::lock_guard lock(r.mu);
    r.reasoning.add(t, kMonitorChars);
}
void rec_write(MonitorRecord& r, std::string_view t) {
    std::lock_guard lock(r.mu);
    r.output.add(t, kMonitorChars);
    r.output_tokens += 10;
}
void rec_call(MonitorRecord& r, std::string_view name, std::string_view args) {
    std::lock_guard lock(r.mu);
    r.calls.push_back({"call_" + std::to_string(r.calls.size()), std::string(name), {}});
    r.calls.back().arguments.add(args, kMonitorChars);
}
void rec_end(MonitorRecord& r, double at, bool error = false) {
    std::lock_guard lock(r.mu);
    r.state = error ? "error" : "completed";
    r.finished_at = at;
    if (error) r.error = "the engine failed";
    if (!r.prompt_tokens) r.prompt_tokens = 1000;
}

const AgentRow* find(const std::vector<AgentRow>& rows, std::string_view title) {
    for (const AgentRow& a : rows)
        if (a.title == title) return &a;
    return nullptr;
}

std::string kinds(const std::vector<DetailLine>& lines) {
    static const char* k = "TkacI";   // text, thinking, answer, call, info
    std::string s;
    for (const DetailLine& l : lines) s += k[l.kind];
    return s;
}

size_t columns(std::string_view s) {   // narrow characters and CJK only, as in the tests below
    size_t n = 0;
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        const size_t len = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
        n += len == 3 && c >= 0xE4 && c <= 0xE9 ? 2 : 1;
        i += len;
    }
    return n;
}

const char* kSys = "You are a coding agent.\nWorking directory: C:\\proj\nUse the tools.";

void test_grouping() {
    Monitor m;
    // A conversation of three requests, a title request beside it, then its running third request.
    auto r1 = add(m, 100, chat(kSys, {"Fix the bug in foo.cpp"}, true));
    rec_run(*r1);
    rec_call(*r1, "read", R"({"filePath": "C:/proj/foo.cpp"})");
    rec_end(*r1, 105);
    auto r2 = add(m, 106, chat(kSys, {"Fix the bug in foo.cpp", "I read it.", "<system-reminder>x</system-reminder>go on"}, true));
    rec_run(*r2);
    rec_call(*r2, "edit", R"({"filePath": "C:/proj/foo.cpp", "oldString": "a", "newString": "b"})");
    rec_end(*r2, 108);
    auto tr = add(m, 108.5, chat("Generate a short title for the conversation.", {"Fix the bug in foo.cpp"}, false));
    rec_end(*tr, 109);
    double now = 120;
    std::vector<AgentRow> rows = list_agents(m, now);
    expect(rows.size() == 1, "agents: the title request joins the conversation (%zu rows)", rows.size());
    if (rows.empty()) return;
    const std::string key = rows[0].key;
    expect(rows[0].title == "Fix the bug in foo.cpp" && rows[0].kind == "main" && rows[0].requests == 3 &&
               rows[0].tools == 2 && rows[0].state == "tool" && !rows[0].active && rows[0].slot == -1,
           "agents: multi-turn row: %s %s %d requests %d tools %s", rows[0].title.c_str(), rows[0].kind.c_str(),
           rows[0].requests, rows[0].tools, rows[0].state.c_str());
    expect(rows[0].started_at == 100 && rows[0].last_at == 109, "agents: started %f last %f", rows[0].started_at,
           rows[0].last_at);
    expect(list_agents(m, 108 + 901)[0].state == "done", "agents: a tool call without a next request for 15 min: done");

    // The states of the third request as it goes.
    auto r3 = add(m, 110, chat(kSys, {"Fix the bug in foo.cpp", "Edited.", "Now run the tests"}, true));
    auto state = [&] {
        rows = list_agents(m, now);
        return rows.size() == 1 ? rows[0].state : "rows " + std::to_string(rows.size());
    };
    expect(state() == "waiting" && rows[0].active && rows[0].requests == 4, "agents: queued: %s", state().c_str());
    rec_run(*r3);
    {
        std::lock_guard lock(r3->mu);
        r3->slot = 3;
    }
    expect(state() == "reading" && rows[0].slot == 3 && rows[0].ctx_tokens == 1000, "agents: reading: %s slot %d ctx %d",
           state().c_str(), rows[0].slot, rows[0].ctx_tokens);
    rec_think(*r3, "The tests are in tests/. ");
    expect(state() == "thinking", "agents: thinking: %s", state().c_str());
    rec_write(*r3, "I will run them.");
    expect(state() == "writing" && rows[0].ctx_tokens == 1010, "agents: writing: %s ctx %d", state().c_str(),
           rows[0].ctx_tokens);
    rec_call(*r3, "bash", R"({"command": "ctest --output-on-fail)");
    expect(state() == "calling", "agents: calling: %s", state().c_str());
    expect(rows[0].key == key, "agents: the key stays");

    // A title request while the conversation's request runs: the row shows the conversation's request.
    auto t2 = add(m, 111, chat("Generate a short title for the conversation.", {"Fix the bug in foo.cpp"}, false));
    rec_run(*t2);
    rec_write(*t2, "Fix foo");
    expect(state() == "calling" && rows[0].requests == 5, "agents: a running title request does not hide the call: %s",
           state().c_str());
    rec_end(*t2, 111.5);

    // Details while the call streams: task, latest instruction, thinking, answer, the call's main argument.
    std::vector<DetailLine> d = agent_details(m, key, 0);
    std::string all;
    for (const DetailLine& l : d) all += std::to_string(l.kind) + ":" + l.s + "\n";
    expect(kinds(d) == "ITIITIkIaIc", "agents: details kinds %s\n%s", kinds(d).c_str(), all.c_str());
    expect(all.find("0:Fix the bug in foo.cpp\n") != std::string::npos &&
               all.find("4:project: C:\\proj\n") != std::string::npos &&
               all.find("0:Now run the tests\n") != std::string::npos &&
               all.find("3:bash  ctest --output-on-fail\n") != std::string::npos,
           "agents: details text\n%s", all.c_str());
    expect(agent_details(m, "nope", 40).empty(), "agents: unknown key: no details");

    rec_end(*r3, 130);
    now = 131;
    expect(state() == "tool" && rows[0].ctx_tokens == 1010, "agents: finished with a call: %s", state().c_str());
    // A compacted conversation: starts with a summary, same system prompt: continues the row.
    auto r4 = add(m, 200, chat(kSys, {"Context summary:\n## Goal\nFix the bug in foo.cpp and run the tests\n## Done\n..."}, true));
    rec_run(*r4);
    rec_write(*r4, "All tests pass.");
    rec_end(*r4, 205);
    now = 210;
    expect(state() == "done" && rows[0].requests == 6 && rows[0].key == key && rows[0].title == "Fix the bug in foo.cpp",
           "agents: the summary continues the conversation: %s %d requests %s", state().c_str(), rows[0].requests,
           rows[0].title.c_str());
    // With another system prompt it is a conversation of its own, titled by the summary's goal.
    auto r5 = add(m, 220, chat("Another agent.", {"Context summary:\n## Goal\nWrite the docs\n## Done\n..."}, true));
    rec_end(*r5, 221);
    rows = list_agents(m, 230);
    expect(rows.size() == 2 && rows[0].title == "Write the docs" && rows[1].key == key,
           "agents: another system prompt: own row, newest first (%zu rows, %s)", rows.size(),
           rows.empty() ? "" : rows[0].title.c_str());
    // The window: only conversations active in the last N seconds.
    expect(list_agents(m, 230, 15).size() == 1 && list_agents(m, 230, 15, 0).empty(), "agents: window and max_rows");
}

void test_kinds() {
    Monitor m;
    auto a = add(m, 10, chat(kSys, {"Port the server"}, true));
    rec_run(*a);
    auto e = add(m, 11, chat("You are a file search specialist. Find files.", {"Find all callers of bar()"}, true));
    rec_run(*e);
    rec_write(*e, "Found 3.");
    rec_end(*e, 12);
    auto s = add(m, 13, chat(kSys, {"You are a subagent spawned by another session.\n\nReview the diff in src/"}, true));
    rec_end(*s, 14);
    auto c = add(m, 15, chat("You help.", {"<user_input mode=\"act\">Rename **foo** to bar</user_input>"}, true));
    rec_end(*c, 16, true);
    std::vector<AgentRow> rows = list_agents(m, 20);
    const AgentRow* main = find(rows, "Port the server");
    const AgentRow* ex = find(rows, "Find all callers of bar()");
    const AgentRow* sub = find(rows, "Review the diff in src/");
    const AgentRow* err = find(rows, "Rename foo to bar");
    expect(rows.size() == 4 && main && ex && sub && err, "agents: four conversations (%zu)", rows.size());
    if (!(main && ex && sub && err)) {
        for (const AgentRow& r : rows) std::printf("    row %s | %s | %s\n", r.title.c_str(), r.kind.c_str(), r.state.c_str());
        return;
    }
    expect(main->kind == "main" && ex->kind == "subagent" && sub->kind == "subagent", "agents: kinds %s %s %s",
           main->kind.c_str(), ex->kind.c_str(), sub->kind.c_str());
    expect(rows[0].title == "Port the server" && rows[0].active && rows[0].state == "reading",
           "agents: the working agent first");
    expect(err->state == "error" && !err->active, "agents: a request that ended in an error: %s", err->state.c_str());
    std::vector<DetailLine> d = agent_details(m, err->key, 40);
    bool has_error = false;
    for (size_t i = 0; i + 1 < d.size(); ++i)
        has_error |= d[i].s == "error" && d[i + 1].s == "the engine failed" && d[i + 1].kind == DetailLine::info;
    expect(has_error, "agents: details show the error");
    // An error after a tool call: error, not tool; the next request of the conversation shows its own state.
    auto f1 = add(m, 30, chat(kSys, {"Build the docs"}, true));
    rec_run(*f1);
    rec_call(*f1, "bash", R"({"command": "make docs"})");
    rec_end(*f1, 31, true);
    rows = list_agents(m, 40);
    const AgentRow* docs = find(rows, "Build the docs");
    expect(docs && docs->state == "error", "agents: an error after a call is error: %s", docs ? docs->state.c_str() : "-");
    auto f2 = add(m, 41, chat(kSys, {"Build the docs", "It failed.", "Try again"}, true));
    rec_end(*f2, 42);
    rows = list_agents(m, 50);
    docs = find(rows, "Build the docs");
    expect(docs && docs->state == "done" && docs->requests == 2, "agents: a later request ends the error: %s",
           docs ? docs->state.c_str() : "-");

    // A title request alone, a summary request alone.
    Monitor t;
    auto x = add(t, 10, chat("Write a title for this chat.", {"hello"}, false));
    rec_end(*x, 11);
    auto y = add(t, 500, chat("Summarize the conversation.", {"the conversation"}, false));
    rec_end(*y, 501);
    rows = list_agents(t, 600);
    expect(rows.size() == 2 && rows[0].kind == "summary" && rows[1].kind == "title", "agents: helper kinds alone");
}

void test_cut_input() {
    // A long conversation: the monitor keeps 128K characters, so the input is not JSON; the messages are scanned.
    Monitor m;
    std::string big(140000, 'x');
    auto a = add(m, 10, "{\"model\": \"m\", \"system\": " + q("You are Claude Code.") +
                            ", \"messages\": [{\"role\": \"user\", \"content\": [{\"type\": \"text\", \"text\": \"Plan the release\"}]}, "
                            "{\"role\": \"assistant\", \"content\": " + q(big) + "}], \"tools\": [{\"name\": \"x\"}]}");
    {
        std::lock_guard lock(a->mu);
        expect(a->input.cut, "agents: the input is cut");
    }
    auto b = add(m, 20, "{\"model\": \"m\", \"system\": " + q("You are Claude Code.") +
                            ", \"messages\": [{\"role\": \"user\", \"content\": \"Plan the release\"}], \"tools\": []}");
    std::vector<AgentRow> rows = list_agents(m, 30);
    expect(rows.size() == 1 && rows[0].title == "Plan the release" && rows[0].requests == 2,
           "agents: a cut input groups by its kept messages (%zu rows, %s)", rows.size(),
           rows.empty() ? "" : rows[0].title.c_str());

    // The first user message itself is cut (a 40K-token prompt): its start is kept, so the request keeps its own
    // title and its turns stay one conversation; the title request beside it joins without lending its text.
    Monitor c;
    const std::string log = "Review the attached log and find the crash\n" + big;
    auto c1 = add(c, 100, chat(kSys, {log}, true));
    rec_end(*c1, 104);
    auto c2 = add(c, 105, chat(kSys, {log, "The crash is in parse().", "Fix it"}, true));
    rec_end(*c2, 109);
    auto ct = add(c, 109.5, chat("Write a title for the conversation.", {"Write a title for this conversation:\nReview the log"}, false));
    rec_end(*ct, 110);
    // The same in content parts (Anthropic), cut inside a text part, with its own title request.
    auto p1 = add(c, 300, "{\"model\": \"m\", \"system\": " + q("You are Claude Code.") +
                              ", \"messages\": [{\"role\": \"user\", \"content\": [{\"type\": \"text\", \"text\": " +
                              q("Port the parser to C++\n" + big) + "}]}], \"tools\": [{\"name\": \"x\"}]}");
    rec_end(*p1, 302);
    auto pt = add(c, 302.5, chat("Write a title for the conversation.", {"Write a title for this conversation:\nPort"}, false));
    rec_end(*pt, 303);
    // A system prompt cut before any user message: no task; the title request still does not name it.
    auto s1 = add(c, 500, chat("You are a coding agent.\n" + big, {"Hello"}, true));
    rec_end(*s1, 502);
    auto st = add(c, 502.5, chat("Write a title for the conversation.", {"Write a title for this conversation:\nHello"}, false));
    rec_end(*st, 503);
    for (const auto& r : {c1, c2, p1, s1}) {
        std::lock_guard lock(r->mu);
        expect(r->input.cut, "agents: the long inputs are cut");
    }
    rows = list_agents(c, 600);
    const AgentRow* crash = find(rows, "Review the attached log and find the crash");
    const AgentRow* port = find(rows, "Port the parser to C++");
    const AgentRow* bare = find(rows, "request " + s1->id);
    std::string all;
    for (const AgentRow& r : rows) all += r.title + " (" + std::to_string(r.requests) + ") | ";
    expect(rows.size() == 3 && crash && port && bare, "agents: cut first messages keep their own titles: %s", all.c_str());
    expect(crash && crash->requests == 3 && crash->kind == "main" && port && port->requests == 2 && bare &&
               bare->requests == 2,
           "agents: the cut turns are one conversation, each title request joins it: %s", all.c_str());
    for (const AgentRow& r : rows)
        expect(r.title.find("Write a title") == std::string::npos, "agents: no row titled by a title request: %s",
               r.title.c_str());
    if (crash) {
        std::vector<DetailLine> d = agent_details(c, crash->key, 0);
        expect(d.size() > 1 && d[1].s == "Review the attached log and find the crash",
               "agents: the cut request's details show its own task: %s", d.size() > 1 ? d[1].s.c_str() : "");
    }
    if (bare) {
        std::vector<DetailLine> d = agent_details(c, bare->key, 0);
        expect(d.size() > 1 && d[1].s == "(no user message)", "agents: no task, not the title request's: %s",
               d.size() > 1 ? d[1].s.c_str() : "");
    }

    // The cut inside an escape: backslashes (2 characters each) and controls (6 each); six prefix lengths put the cut
    // at every offset of an escape, and each request still keeps its task.
    for (const std::string& fill : {std::string(70000, '\\'), std::string(30000, '\x01')}) {
        Monitor e;
        int cut = 0, found = 0;
        for (int k = 0; k < 6; ++k) {
            auto r = add(e, 10.0 * (k + 1), chat(kSys, {"Escape case " + std::string(static_cast<size_t>(k + 1), 'k') + "\n" + fill}, true));
            rec_end(*r, 10.0 * (k + 1) + 1);
            std::lock_guard lock(r->mu);
            cut += r->input.cut;
        }
        rows = list_agents(e, 100);
        std::string titles;
        for (const AgentRow& r : rows) titles += r.title + " | ";
        for (int k = 0; k < 6; ++k) found += find(rows, "Escape case " + std::string(static_cast<size_t>(k + 1), 'k')) != nullptr;
        expect(cut == 6 && found == 6, "agents: cut inside escapes (%zu-byte fill): %d cut, %d titles: %s", fill.size(),
               cut, found, titles.c_str());
    }
}

void test_wrapping() {
    Monitor m;
    std::string task = "Line one is short.\n\n\n\nThe second paragraph is long enough to need more than one line at a "
                       "width of thirty columns, with words.\n\tIndented\x1b[31m red";
    auto a = add(m, 10, chat("s", {task}, true));
    rec_run(*a);
    // CJK (3 bytes, 2 columns each) and a long word without spaces.
    rec_think(*a, "\xE4\xBD\xA0\xE5\xA5\xBD\xE4\xBD\xA0\xE5\xA5\xBD\xE4\xBD\xA0\xE5\xA5\xBD\xE4\xBD\xA0\xE5\xA5\xBD "
              "abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyz");
    rec_write(*a, "Answer.");
    rec_call(*a, "write", R"({"content": "new text\nline 2", "filePath": "C:/proj/a.txt"})");
    const std::string key = list_agents(m, 20)[0].key;
    for (int w : {30, 10, 9}) {
        std::vector<DetailLine> d = agent_details(m, key, w);
        bool fits = true, valid = true, clean = true;
        for (const DetailLine& l : d) {
            if (l.kind == DetailLine::info) continue;
            fits &= columns(l.s) <= static_cast<size_t>(w);
            valid &= text::utf8_valid(l.s);
            clean &= l.s.find('\x1b') == std::string::npos && l.s.find('\t') == std::string::npos;
        }
        expect(fits && valid && clean, "agents: width %d: fits %d, valid UTF-8 %d, no controls %d", w, fits, valid, clean);
    }
    std::vector<DetailLine> d = agent_details(m, key, 30);
    std::vector<std::string> text;
    for (const DetailLine& l : d)
        if (l.kind == DetailLine::text) text.push_back(l.s);
    const std::vector<std::string> want = {"Line one is short.", "", "The second paragraph is long", "enough to need more than one",
                                           "line at a width of thirty", "columns, with words.", "    Indented?[31m red"};
    expect(text == want, "agents: wrapped task: %s", join(text).c_str());
    std::vector<DetailLine> flat = agent_details(m, key, 0);
    text.clear();
    for (const DetailLine& l : flat)
        if (l.kind == DetailLine::text) text.push_back(l.s);
    expect(text.size() == 4 && text[2].size() > 100, "agents: width 0: one line per line (%zu)", text.size());
    std::string calls;
    for (const DetailLine& l : flat)
        if (l.kind == DetailLine::call) calls += l.s + "|";
    expect(calls == "write  C:/proj/a.txt|", "agents: the call's main argument is the path: %s", calls.c_str());
    d = agent_details(m, key, 10);
    std::string cjk;
    for (const DetailLine& l : d)
        if (l.kind == DetailLine::thinking) cjk += l.s + "|";
    expect(cjk == "\xE4\xBD\xA0\xE5\xA5\xBD\xE4\xBD\xA0\xE5\xA5\xBD\xE4\xBD\xA0|\xE5\xA5\xBD\xE4\xBD\xA0\xE5\xA5\xBD|abcdefghij|"
                  "klmnopqrst|uvwxyzabcd|efghijklmn|opqrstuvwx|yz|",
           "agents: CJK by columns, long words cut: %s", cjk.c_str());
}

// A full monitor: 100 requests of 10 conversations, 20 KB of input each. The first call reads every input; later
// calls only copy a few numbers per record. Returns the median of the later calls in ms.
double speed(double& first_ms) {
    Monitor m;
    const std::string pad(20000, 'p');
    for (int i = 0; i < 100; ++i) {
        auto r = add(m, 1000 + i, chat(kSys, {"Task " + std::to_string(i % 10), pad, "go on"}, true));
        rec_run(*r);
        rec_write(*r, pad);
        if (i < 96) rec_end(*r, 1000.5 + i);
    }
    double t0 = now_ms();
    expect(list_agents(m, 1100).size() == 10, "agents: ten conversations");
    first_ms = now_ms() - t0;
    std::vector<double> ms;
    for (int i = 0; i < 50; ++i) {
        t0 = now_ms();
        list_agents(m, 1100);
        ms.push_back(now_ms() - t0);
    }
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2];
}

void route_checks(const text::Tokenizer& tok) {
    FakeOptions fo;
    fo.decode_tok_s = 200;
    Rig rig(tok, fo);
    const std::string sys = "You plan trips.";
    const std::string tools = R"("tools": [{"type": "function", "function": {"name": "edit", "description": "d", )"
                              R"("parameters": {"type": "object", "properties": {"filePath": {"type": "string"}}}}}])";
    auto body = [&](std::string_view messages, bool with_tools, std::string_view extra = {}) {
        std::string b = "{\"messages\": [" + std::string(messages) + "], \"reasoning_effort\": \"off\"";
        if (with_tools) b += ", " + tools;
        if (!extra.empty()) b += ", " + std::string(extra);
        return b + "}";
    };
    const std::string sys_msg = "{\"role\": \"system\", \"content\": " + q(sys) + "}";
    HttpResult a = rig.post("/v1/chat/completions", body(sys_msg + ", {\"role\": \"user\", \"content\": \"Plan a trip to Oslo fake:tokens=5\"}", false));
    const std::string edit_user = "{\"role\": \"user\", \"content\": \"Edit the packing list\"}";
    HttpResult b = rig.post("/v1/chat/completions", body(sys_msg + ", " + edit_user, true));
    J jb(b.body);
    const json::Value& tc = jb["choices"][0]["message"]["tool_calls"][0];
    expect(a.status == 200 && b.status == 200 && !tc.is_null(), "agents routes: two requests, one with a tool call: %d %d",
           a.status, b.status);
    HttpResult l = rig.get("/api/agents");
    J jl(l.body);
    expect(l.status == 200 && jl["agents"].size() == 2 && jl["now"].as_double() > 1.7e9, "agents routes: two agents: %s",
           l.body.c_str());
    std::string edit_key, plan_key;
    for (const json::Value& x : jl["agents"].items()) {
        if (x["title"].as_string() == "Edit the packing list") edit_key = x["key"].as_string();
        if (x["title"].as_string() == "Plan a trip to Oslo fake:tokens=5") plan_key = x["key"].as_string();
    }
    expect(!edit_key.empty() && !plan_key.empty(), "agents routes: titles: %s", l.body.c_str());
    if (jl["agents"].size() == 2) {
        const json::Value& x = jl["agents"][0];
        expect(keys(x) == std::vector<std::string>{"key", "title", "state", "kind", "requests", "tools", "ctx_tokens",
                                                   "slot", "started_at", "last_at", "active"},
               "agents routes: fields %s", join(keys(x)).c_str());
        expect(x["key"].as_string() == edit_key && x["state"].as_string() == "tool" && x["tools"].as_int64() == 1 &&
                   x["slot"].is_null() && !x["active"].as_bool() && x["ctx_tokens"].as_int64() > 10 &&
                   x["kind"].as_string() == "main",
               "agents routes: the newest is the one waiting on its tool: %s", dump(x).c_str());
        expect(jl["agents"][1]["state"].as_string() == "done", "agents routes: the plain answer is done");
    }
    // The follow-up with the tool's result: the same agent, two requests, done.
    const std::string call_id(tc["id"].as_string());
    const std::string follow = sys_msg + ", " + edit_user +
                               ", {\"role\": \"assistant\", \"content\": null, \"tool_calls\": [{\"id\": " + q(call_id) +
                               ", \"type\": \"function\", \"function\": {\"name\": \"edit\", \"arguments\": " +
                               q(std::string(tc["function"]["arguments"].as_string())) +
                               "}}]}, {\"role\": \"tool\", \"tool_call_id\": " + q(call_id) + ", \"content\": \"saved\"}";
    HttpResult c = rig.post("/v1/chat/completions", body(follow + "", true, "\"max_tokens\": 8"));
    jl = J(rig.get("/api/agents").body);
    expect(c.status == 200 && jl["agents"].size() == 2 && jl["agents"][0]["key"].as_string() == edit_key &&
               jl["agents"][0]["requests"].as_int64() == 2 && jl["agents"][0]["state"].as_string() == "done",
           "agents routes: the follow-up joins: %s", dump(jl["agents"][0]).c_str());
    HttpResult d = rig.get("/api/agents/detail?key=" + edit_key);
    J jd(d.body);
    std::string lines;
    for (const json::Value& x : jd["lines"].items()) lines += std::string(x["kind"].as_string()) + ":" + std::string(x["s"].as_string()) + "\n";
    expect(d.status == 200 && jd["key"].as_string() == edit_key && lines.starts_with("info:task\ntext:Edit the packing list\n") &&
               lines.find("info:answer\nanswer:") != std::string::npos,
           "agents routes: detail\n%s", d.body.c_str());
    expect(rig.get("/api/agents/detail?key=0123").status == 404 && rig.get("/api/agents/detail").status == 400 &&
               rig.get("/api/agents?window=abc").status == 400 && rig.get("/api/agents?window=-1").status == 400,
           "agents routes: unknown key 404, missing key 400, bad window 400");
    expect(J(rig.get("/api/agents?window=86400").body)["agents"].size() == 2, "agents routes: a window");

    // A running request shows its slot and its state as it goes (2 s of writing at 200 tok/s).
    std::atomic<bool> done{false};
    std::thread t([&] {
        rig.post("/v1/chat/completions", body("{\"role\": \"user\", \"content\": \"Write a long story fake:tokens=400\"}", false, "\"stream\": true"));
        done = true;
    });
    bool seen = false;
    std::string last;
    for (int i = 0; i < 100 && !done && !seen; ++i) {
        J j(rig.get("/api/agents").body);
        const json::Value& x = j["agents"][0];
        last = dump(x);
        seen = x["active"].as_bool() && x["state"].as_string() == "writing" && x["slot"].is_int64() &&
               x["slot"].as_int64() >= 0 && x["slot"].as_int64() < fo.slots && x["ctx_tokens"].as_int64() > 0;
        if (!seen) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    t.join();
    expect(seen, "agents routes: a running request: writing, active, its slot: %s", last.c_str());
    J after(rig.get("/api/agents").body);
    expect(after["agents"][0]["slot"].is_null() && after["agents"][0]["state"].as_string() == "done",
           "agents routes: after the end: no slot, done");

    // A request the engine fails: state error, and the detail names the error.
    HttpResult f = rig.post("/v1/chat/completions", body("{\"role\": \"user\", \"content\": \"Break it fake:fail=3 fake:tokens=50\"}", false));
    J jf(rig.get("/api/agents").body);
    const json::Value& fx = jf["agents"][0];
    expect(fx["title"].as_string() == "Break it fake:fail=3 fake:tokens=50" && fx["state"].as_string() == "error" &&
               !fx["active"].as_bool(),
           "agents routes: an engine error: %d %s", f.status, dump(fx).c_str());
    HttpResult fd = rig.get("/api/agents/detail?key=" + std::string(fx["key"].as_string()));
    bool error_head = false;
    J jfd(fd.body);
    for (const json::Value& x : jfd["lines"].items()) error_head |= x["kind"].as_string() == "info" && x["s"].as_string() == "error";
    expect(fd.status == 200 && error_head && fd.body.find("fake:fail") != std::string::npos,
           "agents routes: the detail shows the error: %s", fd.body.c_str());
}

}  // namespace

void test_agents(const text::Tokenizer& tok) {
    SectionClock clock("agents");
    test_grouping();
    test_kinds();
    test_cut_input();
    test_wrapping();
    double first = 0;
    const double later = speed(first);
    expect(later < 5, "agents: list_agents of 100 records: %.2f ms", later);
    char what[200];
    std::snprintf(what, sizeof what, "grouping, kinds, states, cut input, details and wrapping; list_agents of 100 "
                  "records %.2f ms first, then median %.3f ms", first, later);
    clock.report(what);
    SectionClock routes("agents routes");
    route_checks(tok);
    routes.report("GET /api/agents and /api/agents/detail with the FakeEngine");
}

}  // namespace fp4::server::test
