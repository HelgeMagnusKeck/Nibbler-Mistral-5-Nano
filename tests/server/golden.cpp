// golden.cpp - the captured Basalt requests (tests/golden/basalt/agent and chat) sent to our server, whose FakeEngine
// replays Basalt's answer written as Mistral 5 Nano writes it ([THINK] ... [/THINK], text, [TOOL_CALLS]name[ARGS]{json},
// </s>) for the prompt src/chat makes of the request. So the reply's reading (content, reasoning, calls, finish), the
// shape of the answer and of the stream, the usage, the cache and the log-probabilities are compared with Basalt's
// answers and with the scripted ids.
#include <algorithm>
#include <cmath>
#include <deque>
#include <filesystem>

#include "src/chat/chat.h"
#include "src/chat/parser.h"
#include "tests/server/check.h"

namespace fp4::server::test {

StreamReply read_chat_stream(std::string_view body) {
    StreamReply r;
    const Sse sse = parse_sse(body);
    r.done = sse.done;
    r.well_formed = sse.well_formed;
    r.comments = sse.comments;
    bool first = true;
    for (const std::string& d : sse.data) {
        r.chunks.push_back(d);
        J j(d);
        if (!j.ok) {
            r.parsed = false;
            continue;
        }
        if (j.root().find("error")) {
            r.kinds.push_back("error");
            r.error = dump(j["error"]);
            continue;
        }
        if (first) {
            r.id = j["id"].as_string();
            r.object = j["object"].as_string();
            r.model = j["model"].as_string();
            r.created = j["created"].as_int64();
        } else if (r.id != j["id"].as_string() || r.object != j["object"].as_string() ||
                   r.model != j["model"].as_string() || r.created != j["created"].as_int64()) {
            r.same_head = false;
        }
        const json::Value& choices = j["choices"];
        if (choices.is_array() && choices.size() == 0) {
            r.kinds.push_back("usage");
            r.usage = dump(j["usage"]);
            first = false;
            continue;
        }
        const json::Value& c = choices[0];
        const json::Value& delta = c["delta"];
        std::string kind;
        if (j.root().find("prompt_progress")) {
            kind = "progress";
        } else if (!c["finish_reason"].is_null()) {
            kind = "finish";
            r.finish = c["finish_reason"].as_string();
            if (j["usage"].is_null())
                r.finish_usage_null = true;
            else
                r.usage = dump(j["usage"]);
            if (j.root().find("timings")) r.timings = dump(j["timings"]);
        } else if (delta.find("role")) {
            kind = "role";
            if (first && delta["role"].as_string() == "assistant" && delta["content"].as_string().empty() &&
                delta["content"].is_string())
                r.role_first = true;
        } else if (delta.find("reasoning_content")) {
            kind = "reasoning";
            r.reasoning += delta["reasoning_content"].as_string();
        } else if (delta.find("content")) {
            kind = "content";
            r.content += delta["content"].as_string();
        } else if (delta.find("tool_calls")) {
            for (const json::Value& tc : delta["tool_calls"].items()) {
                const auto idx = static_cast<size_t>(tc["index"].as_int64());
                if (r.calls.size() <= idx) r.calls.resize(idx + 1);
                if (tc.find("id")) {
                    kind = "call_start";
                    r.calls[idx].id = tc["id"].as_string();
                    r.calls[idx].name = tc["function"]["name"].as_string();
                } else {
                    kind = "call_args";
                }
                r.calls[idx].args += tc["function"]["arguments"].as_string();
            }
        } else {
            kind = "other";
        }
        r.kinds.push_back(kind);
        const json::Value& lp = c["logprobs"];
        for (const json::Value& e : lp["content"].items()) r.lp_content.push_back(dump(e));
        for (const json::Value& e : lp["reasoning_content"].items()) r.lp_reasoning.push_back(dump(e));
        for (const json::Value& tc : lp["tool_calls"].items())
            for (const json::Value& e : tc["content"].items()) r.lp_calls.push_back(dump(e));
        first = false;
    }
    return r;
}

TokenInfo golden_info(int32_t id, size_t k) {
    TokenInfo ti;
    ti.logprob = -static_cast<float>((static_cast<uint32_t>(id) * 2654435761u + static_cast<uint32_t>(k)) % 1000u) / 4000.0f;
    ti.n_top = kMaxTopLogprobs;
    for (int t = 0; t < ti.n_top; ++t) {
        ti.top_ids[static_cast<size_t>(t)] =
            t == 0 ? id : text::tekken::kSpecialCount + static_cast<int32_t>((static_cast<uint32_t>(id) + 7919u * static_cast<uint32_t>(t)) % 261144u);
        ti.top_logprobs[static_cast<size_t>(t)] = ti.logprob - 0.5f * static_cast<float>(t);
    }
    return ti;
}

bool load_goldens(const text::Tokenizer& tok, const std::string& repo, std::vector<Golden>& out) {
    using namespace text::tekken;
    std::vector<std::string> files;
    for (const char* dir : {"agent", "chat"}) {
        std::vector<std::string> v;
        for (const auto& e : std::filesystem::directory_iterator(std::filesystem::path(repo) / "tests/golden/basalt" / dir))
            if (e.path().extension() == ".json") v.push_back(e.path().string());
        std::sort(v.begin(), v.end());
        files.insert(files.end(), v.begin(), v.end());
    }
    if (!expect(files.size() == 27, "golden: %zu request files, 27 expected", files.size())) return false;
    chat::Encoder enc(tok);
    chat::Parser parser(tok);
    for (const std::string& f : files) {
        Golden g;
        g.name = std::filesystem::path(f).parent_path().filename().string() + "/" + std::filesystem::path(f).stem().string();
        g.file = std::make_unique<J>();
        if (!expect(g.file->load(f), "golden: cannot read %s", f.c_str())) return false;
        const J& file = *g.file;
        const json::Value& body = file["request"]["body"];
        chat::Prompt pr;
        std::string err;
        if (!expect(enc.encode(body, pr, &err), "%s: the encoder refuses it: %s", g.name.c_str(), err.c_str())) return false;
        g.prompt = pr.ids;
        // Basalt's answer in its non-streamed form (agent captures keep it as "reply", also for streams).
        const bool has_reply = file.root().find("reply") != nullptr;
        const json::Value& msg = has_reply ? file["reply"]["message"] : file["response"]["body"]["choices"][0]["message"];
        const std::string finish(has_reply ? file["reply"]["finish_reason"].as_string()
                                           : file["response"]["body"]["choices"][0]["finish_reason"].as_string());
        const std::string reasoning(msg["reasoning_content"].as_string()), content(msg["content"].as_string());
        std::vector<int32_t> reply;
        if (!reasoning.empty()) {
            reply.push_back(kThink);
            tok.encode(reasoning, reply);
            reply.push_back(kThinkEnd);
        }
        tok.encode(content, reply);
        std::vector<Golden::Call> calls;
        for (const json::Value& tc : msg["tool_calls"].items()) {
            reply.push_back(kToolCalls);
            tok.encode(tc["function"]["name"].as_string(), reply);
            reply.push_back(kArgs);
            J a(tc["function"]["arguments"].as_string());
            std::string spaced;
            json::dump(a.root(), spaced, {.ensure_ascii = false});
            tok.encode(spaced, reply);
            calls.push_back({std::string(tc["function"]["name"].as_string()), compact_json(spaced)});
        }
        if (finish != "length") reply.push_back(kEos);
        const int64_t cap = body["max_tokens"].as_int64();
        g.cut = cap > 0 && static_cast<int64_t>(reply.size()) > cap;
        if (g.cut) {   // what the server reads in the cut reply
            reply.resize(static_cast<size_t>(cap));
            parser.reset(false, {});
            std::vector<chat::Event> ev;
            auto take = [&] {
                for (const chat::Event& e : ev) {
                    if (e.kind == chat::EventKind::reasoning) g.reasoning += e.text;
                    else if (e.kind == chat::EventKind::content) g.content += e.text;
                    else if (e.kind == chat::EventKind::tool_end && e.complete)
                        g.calls.push_back({std::string(e.name), compact_json(e.text)});
                }
            };
            for (int32_t id : reply) {
                parser.push(id, ev);
                take();
            }
            parser.finish(chat::EndReason::length, ev);
            take();
            g.finish = "length";
        } else {
            g.content = content;
            g.reasoning = reasoning;
            g.calls = std::move(calls);
            g.finish = finish;
        }
        g.reply = std::move(reply);
        for (size_t k = 0; k < g.reply.size(); ++k) g.info.push_back(golden_info(g.reply[k], k));
        out.push_back(std::move(g));
    }
    return true;
}

namespace {

std::vector<std::string> merged(const std::vector<std::string>& kinds) {
    std::vector<std::string> out;
    for (const std::string& k : kinds) {
        if (k == "progress") continue;
        if (out.empty() || out.back() != k) out.push_back(k);
    }
    return out;
}

bool close_lp(double a, double b) { return std::fabs(a - b) <= 2e-6 * std::max(1.0, std::fabs(b)); }

// One logprob entry against the scripted id and its made-up numbers: bytes exact, numbers to the 6 decimals sent.
bool same_entry(const text::Tokenizer& tok, const json::Value& e, int32_t id, float lp) {
    std::string bytes;
    for (unsigned char c : tok.token_bytes(id)) bytes += std::to_string(c) + ",";
    std::string got;
    for (const json::Value& b : e["bytes"].items()) got += std::to_string(b.as_int64()) + ",";
    return got == bytes && close_lp(e["logprob"].as_double(), lp);
}

// The entries of a reply (reasoning, content, calls, in that order: the order of the reply) against the scripted
// ids: one per id but the markers [THINK], [/THINK] and </s>, each with n_top alternatives, the written one first.
void check_lp(const text::Tokenizer& tok, const std::string& name, const std::vector<std::string>& got, const Golden& g,
              int64_t n_top) {
    std::vector<size_t> want;
    for (size_t k = 0; k < g.reply.size(); ++k) {
        const int32_t id = g.reply[k];
        if (id != text::tekken::kThink && id != text::tekken::kThinkEnd && id != text::tekken::kEos) want.push_back(k);
    }
    if (!expect(got.size() == want.size(), "%s: %zu logprob entries, %zu scripted ids", name.c_str(), got.size(), want.size()))
        return;
    for (size_t i = 0; i < got.size(); ++i) {
        J e(got[i]);
        const size_t k = want[i];
        const TokenInfo& info = g.info[k];
        bool ok = e.ok && same_entry(tok, e.root(), g.reply[k], info.logprob) &&
                  static_cast<int64_t>(e["top_logprobs"].size()) == n_top;
        for (size_t t = 0; ok && t < e["top_logprobs"].size(); ++t)
            ok = same_entry(tok, e["top_logprobs"][t], info.top_ids[t], info.top_logprobs[t]);
        if (!expect(ok, "%s: logprob entry %zu: %s", name.c_str(), i, got[i].substr(0, 160).c_str())) return;
    }
}

std::vector<std::string> entries_of(const json::Value& list) {
    std::vector<std::string> v;
    for (const json::Value& e : list.items()) v.push_back(dump(e));
    return v;
}

// llmtop's reading of a monitor record's input (TOP L544-551): the messages between "\n  \"messages\": [" and
// "\n  ]", each from a line "    {" to a line "    }".
std::vector<std::string> llmtop_messages(std::string_view input) {
    std::vector<std::string> out;
    const size_t i = input.find("\n  \"messages\": [");
    if (i == std::string_view::npos) return out;
    const size_t j = input.find("\n  ]", i);
    const std::string_view span = input.substr(i, j == std::string_view::npos ? std::string_view::npos : j - i + 1);
    size_t at = 0;
    for (;;) {
        const size_t a = span.find("\n    {\n", at);
        if (a == std::string_view::npos) break;
        size_t b = span.find("\n    }", a + 6);
        while (b != std::string_view::npos) {
            const size_t after = b + 6;
            if (after >= span.size() || span[after] == '\n' || (span[after] == ',' && after + 1 < span.size() && span[after + 1] == '\n'))
                break;
            b = span.find("\n    }", b + 1);
        }
        if (b == std::string_view::npos) break;
        out.push_back("{" + std::string(span.substr(a + 7, b - (a + 7))) + "}");
        at = b + 6;
    }
    return out;
}

// The newest monitor record against what the client got.
void check_monitor(Rig& rig, const std::string& name, const json::Value& request, std::string_view content,
                   std::string_view reasoning, const std::vector<StreamReply::Call>& calls, int64_t prompt_tokens,
                   int64_t completion_tokens) {
    const HttpResult list = rig.get("/api/monitor");
    J l(list.body);
    if (!expect(list.status == 200 && l.ok && l["requests"].size() > 0, "%s: monitor list", name.c_str())) return;
    const std::string id(l["requests"][0]["id"].as_string());
    expect(is_hex_id(id, "", 12), "%s: monitor id '%s'", name.c_str(), id.c_str());
    expect(!l["requests"][0].find("input") && !l["requests"][0].find("output"), "%s: monitor list rows carry no texts",
           name.c_str());
    const HttpResult det = rig.get("/api/monitor?id=" + id);
    J d(det.body);
    if (!expect(det.status == 200 && d.ok, "%s: monitor record", name.c_str())) return;
    expect(d["state"].as_string() == "completed" && !d["finished_at"].is_null() && !d["first_token_s"].is_null() &&
               d["error"].is_null() && d["http_status"].as_int64() == 200,
           "%s: monitor state %s", name.c_str(), dump(d["state"]).c_str());
    expect(d["usage"]["prompt_tokens"].as_int64() == prompt_tokens &&
               d["usage"]["completion_tokens"].as_int64() == completion_tokens,
           "%s: monitor usage %s", name.c_str(), dump(d["usage"]).c_str());
    expect(d["output"].as_string() == content, "%s: monitor output '%s'", name.c_str(),
           std::string(d["output"].as_string().substr(0, 80)).c_str());
    expect(d["reasoning"].as_string() == reasoning, "%s: monitor reasoning", name.c_str());
    expect(d["tool_calls"].size() == calls.size(), "%s: monitor calls %zu", name.c_str(), d["tool_calls"].size());
    for (size_t c = 0; c < calls.size() && c < d["tool_calls"].size(); ++c)
        expect(d["tool_calls"][c]["name"].as_string() == calls[c].name &&
                   d["tool_calls"][c]["arguments"].as_string() == calls[c].args,
               "%s: monitor call %zu: %s", name.c_str(), c, dump(d["tool_calls"][c]).c_str());
    expect(d["tools"].size() == request["tools"].size(), "%s: monitor tools %zu", name.c_str(), d["tools"].size());
    const std::vector<std::string> msgs = llmtop_messages(d["input"].as_string());
    bool ok = msgs.size() == request["messages"].size();
    for (size_t m = 0; ok && m < msgs.size(); ++m) {
        J one(msgs[m]);
        ok = one.ok && one["role"].as_string() == request["messages"][m]["role"].as_string();
    }
    expect(ok, "%s: llmtop finds %zu of %zu messages in the monitor's input", name.c_str(), msgs.size(),
           request["messages"].size());
}

}  // namespace

void test_golden(const text::Tokenizer& tok, const std::string& repo) {
    const double t0 = now_ms();
    const long long fails0 = g_tally.fails, checks0 = g_tally.checks;
    std::vector<Golden> goldens;
    if (!load_goldens(tok, repo, goldens)) return;

    FakeOptions fo;
    fo.decode_tok_s = 100000;
    fo.prompt_tok_s = 1e7;
    fo.tokens_per_round = 8;
    ServerConfig cfg;
    Rig rig(tok, fo, cfg);
    for (const Golden& g : goldens) rig.engine->script(g.prompt, g.reply, g.info);

    // The conversations the fake keeps (prompt and reply without </s>, newest first, 16 of them): what the cache gives.
    std::deque<std::vector<int32_t>> convs;
    auto cached_of = [&](const std::vector<int32_t>& prompt) {
        size_t best = 0;
        for (const std::vector<int32_t>& c : convs) {
            size_t i = 0;
            while (i < c.size() && i < prompt.size() && c[i] == prompt[i]) ++i;
            best = std::max(best, i);
        }
        return static_cast<int64_t>(std::min(best, prompt.size() - 1));
    };
    auto null_or = [](const std::string& s) { return s.empty() ? std::string("null") : dump(json::Value::string(s)); };

    int plain = 0, streams = 0, lp_files = 0, cut = 0;
    for (const Golden& g : goldens) {
        const std::string& name = g.name;
        const J& file = *g.file;
        const json::Value& reqb = file["request"]["body"];
        std::string body;
        json::dump(reqb, body);   // Python's json.dumps(body), as the capture sent it
        const HttpResult res = rig.post(file["request"]["path"].as_string(), body);
        const bool stream = reqb["stream"].as_bool();
        cut += g.cut;
        const int64_t want_cached = cached_of(g.prompt);
        std::vector<int32_t> conv = g.prompt;
        for (int32_t id : g.reply)
            if (id != text::tekken::kEos) conv.push_back(id);
        convs.push_front(std::move(conv));
        if (convs.size() > 16) convs.pop_back();
        const auto prompt_n = static_cast<int64_t>(g.prompt.size()), completion_n = static_cast<int64_t>(g.reply.size());
        const int64_t n_top = reqb["top_logprobs"].as_int64();
        if (!expect(res.status == 200, "%s: HTTP %d %s", name.c_str(), res.status, res.body.substr(0, 200).c_str())) continue;

        if (!stream) {
            ++plain;
            expect(res.header("content-type") == "application/json", "%s: content type %s", name.c_str(),
                   res.header("content-type").c_str());
            J b(res.body);
            if (!expect(b.ok, "%s: answer is not JSON", name.c_str())) continue;
            const json::Value& gb = file["response"]["body"];
            expect(res.header("x-request-id") == b["id"].as_string() && is_hex_id(b["id"].as_string(), "chatcmpl-", 24),
                   "%s: id %s, X-Request-Id %s", name.c_str(), dump(b["id"]).c_str(), res.header("x-request-id").c_str());
            expect(keys(b.root()) == keys(gb), "%s: keys %s, Basalt %s", name.c_str(), join(keys(b.root())).c_str(),
                   join(keys(gb)).c_str());
            const json::Value& c = b["choices"][0];
            const json::Value& gc = gb["choices"][0];
            expect(keys(c) == keys(gc), "%s: choice keys %s, Basalt %s", name.c_str(), join(keys(c)).c_str(), join(keys(gc)).c_str());
            if (!g.cut)
                expect(keys(c["message"]) == keys(gc["message"]), "%s: message keys %s, Basalt %s", name.c_str(),
                       join(keys(c["message"])).c_str(), join(keys(gc["message"])).c_str());
            expect(keys(b["usage"]) == keys(gb["usage"]) && keys(b["timings"]) == keys(gb["timings"]),
                   "%s: usage/timings keys", name.c_str());
            expect(b["object"].as_string() == "chat.completion" && b["model"].as_string() == cfg.model_id,
                   "%s: object/model %s", name.c_str(), dump(b["model"]).c_str());
            expect(dump(c["message"]["content"]) == null_or(g.content), "%s: content %s, expected %s", name.c_str(),
                   dump(c["message"]["content"]).substr(0, 100).c_str(), null_or(g.content).substr(0, 100).c_str());
            expect(dump(c["message"]["reasoning_content"]) == null_or(g.reasoning), "%s: reasoning %s, expected %s",
                   name.c_str(), dump(c["message"]["reasoning_content"]).substr(0, 100).c_str(),
                   null_or(g.reasoning).substr(0, 100).c_str());
            const json::Value& tc = c["message"]["tool_calls"];
            expect(tc.size() == g.calls.size(), "%s: %zu calls, expected %zu", name.c_str(), tc.size(), g.calls.size());
            std::vector<StreamReply::Call> calls;
            for (size_t i = 0; i < tc.size() && i < g.calls.size(); ++i) {
                expect(is_call_id(tc[i]["id"].as_string()) && tc[i]["type"].as_string() == "function" &&
                           tc[i]["function"]["name"].as_string() == g.calls[i].name &&
                           compact_json(tc[i]["function"]["arguments"].as_string()) == g.calls[i].args,
                       "%s: call %zu %s, expected %s(%s)", name.c_str(), i, dump(tc[i]).c_str(), g.calls[i].name.c_str(),
                       g.calls[i].args.c_str());
                calls.push_back({std::string(tc[i]["id"].as_string()), std::string(tc[i]["function"]["name"].as_string()),
                                 std::string(tc[i]["function"]["arguments"].as_string())});
            }
            expect(c["finish_reason"].as_string() == g.finish, "%s: finish %s, expected %s (Basalt %s)", name.c_str(),
                   dump(c["finish_reason"]).c_str(), g.finish.c_str(), dump(gc["finish_reason"]).c_str());
            expect(b["usage"]["prompt_tokens"].as_int64() == prompt_n && b["usage"]["completion_tokens"].as_int64() == completion_n &&
                       b["usage"]["total_tokens"].as_int64() == prompt_n + completion_n,
                   "%s: usage %s, prompt %lld, reply %lld", name.c_str(), dump(b["usage"]).c_str(),
                   static_cast<long long>(prompt_n), static_cast<long long>(completion_n));
            expect(b["usage"]["prompt_tokens_details"]["cached_tokens"].as_int64() == want_cached, "%s: cached %lld, expected %lld",
                   name.c_str(), static_cast<long long>(b["usage"]["prompt_tokens_details"]["cached_tokens"].as_int64()),
                   static_cast<long long>(want_cached));
            if (reqb["logprobs"].as_bool()) {
                ++lp_files;
                if (!g.cut)
                    expect(keys(c["logprobs"]) == keys(gc["logprobs"]), "%s: logprobs keys %s, Basalt %s", name.c_str(),
                           join(keys(c["logprobs"])).c_str(), join(keys(gc["logprobs"])).c_str());
                std::vector<std::string> all = entries_of(c["logprobs"]["reasoning_content"]);
                for (const std::string& e : entries_of(c["logprobs"]["content"])) all.push_back(e);
                for (const json::Value& x : c["logprobs"]["tool_calls"].items())
                    for (const std::string& e : entries_of(x["content"])) all.push_back(e);
                check_lp(tok, name, all, g, n_top);
            }
            check_monitor(rig, name, reqb, c["message"]["content"].as_string(),
                          c["message"]["reasoning_content"].as_string(), calls, prompt_n, completion_n);
        } else {
            ++streams;
            expect(res.header("content-type") == "text/event-stream" && res.header("cache-control") == "no-cache" &&
                       res.header("x-accel-buffering") == "no",
                   "%s: stream headers", name.c_str());
            std::string glines;
            for (const json::Value& l : file["response"]["lines"].items()) glines += l.as_string();
            const StreamReply ours = read_chat_stream(res.body);
            const StreamReply theirs = read_chat_stream(glines);
            expect(theirs.parsed && theirs.done && theirs.role_first, "%s: Basalt's stream reads back", name.c_str());
            expect(ours.parsed && ours.done && ours.well_formed && ours.same_head && ours.role_first,
                   "%s: stream form (parsed %d done %d well formed %d same head %d role first %d)", name.c_str(),
                   ours.parsed, ours.done, ours.well_formed, ours.same_head, ours.role_first);
            expect(res.header("x-request-id") == ours.id && is_hex_id(ours.id, "chatcmpl-", 24) &&
                       ours.object == "chat.completion.chunk" && ours.model == cfg.model_id,
                   "%s: stream id/object/model", name.c_str());
            expect(ours.reasoning == g.reasoning, "%s: reasoning '%s', expected '%s'", name.c_str(),
                   ours.reasoning.substr(0, 80).c_str(), g.reasoning.substr(0, 80).c_str());
            expect(ours.content == g.content, "%s: content '%s', expected '%s'", name.c_str(), ours.content.substr(0, 80).c_str(),
                   g.content.substr(0, 80).c_str());
            expect(ours.calls.size() == g.calls.size(), "%s: %zu calls, expected %zu", name.c_str(), ours.calls.size(),
                   g.calls.size());
            for (size_t i = 0; i < ours.calls.size() && i < g.calls.size(); ++i)
                expect(is_call_id(ours.calls[i].id) && ours.calls[i].name == g.calls[i].name &&
                           compact_json(ours.calls[i].args) == g.calls[i].args &&
                           (i >= theirs.calls.size() || compact_json(ours.calls[i].args) == compact_json(theirs.calls[i].args)),
                       "%s: call %zu %s %s(%s), expected %s(%s)", name.c_str(), i, ours.calls[i].id.c_str(),
                       ours.calls[i].name.c_str(), ours.calls[i].args.c_str(), g.calls[i].name.c_str(), g.calls[i].args.c_str());
            expect(ours.finish == g.finish && (g.cut || ours.finish == theirs.finish), "%s: finish %s, expected %s, Basalt %s",
                   name.c_str(), ours.finish.c_str(), g.finish.c_str(), theirs.finish.c_str());
            expect(ours.finish_usage_null == theirs.finish_usage_null && !ours.timings.empty(),
                   "%s: finish chunk usage null %d (Basalt %d), timings %s", name.c_str(), ours.finish_usage_null,
                   theirs.finish_usage_null, ours.timings.c_str());
            J ou(ours.usage), tu(theirs.usage), ot(ours.timings), tt(theirs.timings);
            expect(ou["prompt_tokens"].as_int64() == prompt_n && ou["completion_tokens"].as_int64() == completion_n &&
                       ou["total_tokens"].as_int64() == prompt_n + completion_n,
                   "%s: usage %s, prompt %lld, reply %lld", name.c_str(), ours.usage.c_str(), static_cast<long long>(prompt_n),
                   static_cast<long long>(completion_n));
            expect(keys(ou.root()) == keys(tu.root()) && keys(ot.root()) == keys(tt.root()), "%s: usage/timings keys",
                   name.c_str());
            expect(ou["prompt_tokens_details"]["cached_tokens"].as_int64() == want_cached, "%s: cached %lld, expected %lld",
                   name.c_str(), static_cast<long long>(ou["prompt_tokens_details"]["cached_tokens"].as_int64()),
                   static_cast<long long>(want_cached));
            // Every one of Basalt's chunks is one or more whole chunks of ours, of the same kind, in the same order.
            expect(merged(ours.kinds) == merged(theirs.kinds), "%s: chunk kinds %s, Basalt %s", name.c_str(),
                   join(merged(ours.kinds)).c_str(), join(merged(theirs.kinds)).c_str());
            if (reqb["logprobs"].as_bool()) {
                ++lp_files;
                std::vector<std::string> all = ours.lp_reasoning;
                all.insert(all.end(), ours.lp_content.begin(), ours.lp_content.end());
                all.insert(all.end(), ours.lp_calls.begin(), ours.lp_calls.end());
                check_lp(tok, name, all, g, n_top);
            }
            check_monitor(rig, name, reqb, ours.content, ours.reasoning, ours.calls, prompt_n, completion_n);
        }
    }
    const FakeEngine::Counters c = rig.engine->counters();
    expect(c.submitted == goldens.size() && c.finished == goldens.size(), "golden: engine saw %llu requests, finished %llu",
           static_cast<unsigned long long>(c.submitted), static_cast<unsigned long long>(c.finished));
    std::printf("golden: %zu Basalt requests replayed in Mistral form (%d plain, %d streamed, %d with logprobs, %d cut by "
                "their cap): %lld checks, %lld failed (%.1f s)\n",
                goldens.size(), plain, streams, lp_files, cut, g_tally.checks - checks0, g_tally.fails - fails0,
                (now_ms() - t0) / 1000);
}

}  // namespace fp4::server::test
