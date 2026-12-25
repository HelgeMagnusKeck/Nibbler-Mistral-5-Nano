// generate.cpp - the generating routes (S14 2.4-2.10): POST /v1/chat/completions, /v1/completions, /v1/messages and
// /v1/responses, and /v1/messages/count_tokens. Every check before the engine is asked (so every refusal is a plain
// HTTP error), the Mistral 5 Nano prompt from fp4_chat (the other two families are first rewritten as chat requests,
// dialects.h), the request handed to the engine, the ends of the thinking the model opens with [THINK] (answer room,
// budget, loop, S14 2.8, docs/nano/11-chat.md 6.5) either by the engine (ThinkControl) or by further passes, and the
// reply turned into each family's answer: one JSON body, or an event stream. Pictures go through vision.h first (bytes, widened prompt, the encoder's rows);
// video is refused. The connection thread does all of this; the launch thread only fills the Job.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/chat/parser.h"
#include "src/json/json.h"
#include "src/server/api.h"
#include "src/server/job.h"
#include "src/server/util.h"
#include "src/server/writers.h"
#include "src/text/tokenizer.h"
#include "src/text/utf8.h"

namespace fp4::server {

namespace {

constexpr int32_t kEos = text::tekken::kEos;            // </s>: the only end token
constexpr int32_t kThink = text::tekken::kThink;        // [THINK]: the model opens its thinking
constexpr int32_t kThinkEnd = text::tekken::kThinkEnd;  // [/THINK]
constexpr int32_t kToolCalls = text::tekken::kToolCalls;  // [TOOL_CALLS]: a call starts
constexpr int kMaxStops = 4;
constexpr int64_t kAnswerRoomMinCap = 32;
constexpr int64_t kAnswerReserveMin = 512;

struct Fail {
    int status = 400;
    std::string type = "invalid_request_error";
    std::string message;
    std::string code;
    std::string param;
};

// Lever 47 (src/server/README.md "Cache divergence"): NIBBLER_CACHE_TRACE=1 logs a line for every engine pass whose
// prompt left the cached conversation it continues before the point the model's own text reached. Off by default:
// the snippets are conversation text, for the local log only.
bool cache_trace_on() {
    static const bool on = [] {
        const char* e = std::getenv("NIBBLER_CACHE_TRACE");
        return e && *e && e[0] != '0';
    }();
    return on;
}

// ids as text for one line of the log: newlines, tabs, quotes and other controls escaped, media cells as <media>;
// `tail`: keep the end (at most `max` bytes, cut at a character's start) instead of the start
std::string log_snippet(const text::Tokenizer& tok, std::span<const int32_t> ids, size_t max, bool tail) {
    std::string raw;
    for (size_t i = 0; i < ids.size();) {   // runs of text ids decoded at once: a character split over ids stays whole
        size_t j = i;
        while (j < ids.size() && ids[j] >= 0 && ids[j] < tok.vocab_size()) ++j;
        if (j > i) tok.decode(ids.subspan(i, j - i), raw);
        if (j < ids.size()) raw += "<media>", ++j;
        i = j;
    }
    if (raw.size() > max) {
        size_t cut = tail ? raw.size() - max : max;
        while (cut > 0 && cut < raw.size() && (static_cast<unsigned char>(raw[cut]) & 0xC0) == 0x80) tail ? ++cut : --cut;
        raw = tail ? raw.substr(cut) : raw.substr(0, cut);
    }
    std::string out;
    for (char ch : raw) {
        switch (ch) {
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        default:
            if (static_cast<unsigned char>(ch) < 0x20) {
                char b[8];
                std::snprintf(b, sizeof b, "\\x%02x", static_cast<unsigned char>(ch));
                out += b;
            } else {
                out += ch;
            }
        }
    }
    return out;
}

void log_divergence(const text::Tokenizer& tok, std::string_view request, SlotId sid, int pass, const Finish& f) {
    const CacheDivergence& d = f.divergence;
    if (d.ideal < 0 || !cache_trace_on()) return;
    const std::span<const int32_t> cached(d.cached.data(), static_cast<size_t>(d.cached_n));
    const std::span<const int32_t> fresh(d.fresh.data(), static_cast<size_t>(d.fresh_n));
    const auto b = static_cast<size_t>(d.before_n);
    const std::string before = log_snippet(tok, cached.first(std::min(b, cached.size())), 24, true);
    const std::string was = log_snippet(tok, cached.subspan(std::min(b, cached.size())), 40, false);
    const std::string now = log_snippet(tok, fresh.subspan(std::min(b, fresh.size())), 40, false);
    std::fprintf(stderr,
                 "nibbler: cache divergence: request %.*s pass %d (engine id %llu, slot %d): ideal %d, differs at %d "
                 "(%s, conversation prompt %d), resumes at %d, cached text ends at %d in the new prompt: %d tokens read "
                 "again; at \"%s|\": cached \"%s\" new \"%s\" (ids %d / %d)\n",
                 static_cast<int>(request.size()), request.data(), pass, static_cast<unsigned long long>(sid), f.slot,
                 d.ideal, d.at, d.at >= d.prompt ? "in its last reply" : "in the history", d.prompt, d.resume, d.end,
                 d.lost, before.c_str(), was.c_str(), now.c_str(), b < cached.size() ? cached[b] : -1,
                 b < fresh.size() ? fresh[b] : -1);
}

std::string show(const json::Value& v) {
    std::string s;
    json::dump(v, s, {.ensure_ascii = false});
    if (s.size() > 80) s = s.substr(0, 77) + "...";
    return s;
}

struct Params {
    bool stream = false, include_usage = false, return_progress = false, timings_per_token = false;
    int64_t max_tokens = -1;   // -1: all the room the context leaves
    Sampling sampling = default_sampling();   // a field the request does not set keeps Mistral's recommendation
    bool seeded = false;
    bool logprobs = false;
    int32_t top_logprobs = 0;
    std::vector<std::string> stops;
    int64_t budget = 0;            // the request's own thinking budget (> 0), 0 none
    bool budget_explicit = false;  // a budget field was sent (a value <= 0 opts out of the answer room)
    std::string cache_salt;        // the conversation cache shares cells only between requests with the same salt
    bool cache_prompt = true;      // llama.cpp's cache_prompt: false reads the whole prompt cold and keeps nothing
    std::string prediction;        // OpenAI's prediction content (empty: none or unreadable)
    // OpenAI's parallel_tool_calls (Chat Completions, Responses; Messages' tool_choice.disable_parallel_tool_use
    // arrives as false, dialects.cpp): false allows one call, and the reply ends with its arguments' last character.
    bool parallel_tool_calls = true;
};

// OpenAI's predicted outputs: {"type": "content", "content": "<text>" | [{"type": "text", "text": "..."}, ...]}. Only
// a speed hint (copy drafts: the engine's prompt lookup), so a shape this does not know is ignored rather than refused; text parts are joined.
std::string read_prediction(const json::Value& r) {
    const json::Value* pr = r.find("prediction");
    if (!pr || !pr->is_object()) return {};
    if (const json::Value* t = pr->find("type"); t && !t->is_null() && !(t->is_string() && t->as_string() == "content")) return {};
    const json::Value& c = (*pr)["content"];
    if (c.is_string()) return std::string(c.as_string());
    std::string s;
    if (c.is_array())
        for (const json::Value& part : c.items())
            if (part.is_object() && part["text"].is_string() &&
                (!part.find("type") || (part["type"].is_string() && part["type"].as_string() == "text")))
                s += part["text"].as_string();
    return s;
}

bool fail(Fail& f, std::string message, std::string param = {}) {
    f.message = std::move(message);
    f.param = std::move(param);
    return false;
}

// The fields every generating route shares, checked in Basalt's spirit: a bad value is a 400 before anything runs.
bool read_params(const json::Value& r, Params& p, Fail& f, Api api) {
    if (const json::Value* n = r.find("n"); n && !n->is_null()) {
        if (!n->is_int64() || n->as_int64() != 1) return fail(f, "n: only 1 choice per request, not " + show(*n));
    }
    p.stream = truthy_json(r["stream"]);
    if (const json::Value* so = r.find("stream_options"); so && !so->is_null()) {
        if (!so->is_object()) return fail(f, "stream_options: expected an object, not " + show(*so));
        const json::Value& iu = (*so)["include_usage"];
        if (!iu.is_null() && !iu.is_bool()) return fail(f, "stream_options.include_usage: expected a boolean");
        p.include_usage = iu.as_bool();
    }
    if (const json::Value* rp = r.find("return_progress"); rp && !rp->is_null()) {
        if (!rp->is_bool()) return fail(f, "return_progress: expected a boolean, not " + show(*rp));
        p.return_progress = rp->as_bool();
    }
    p.timings_per_token = truthy_json(r["timings_per_token"]);
    if (const json::Value* pc = r.find("parallel_tool_calls"); pc && !pc->is_null()) {
        if (!pc->is_bool()) return fail(f, "parallel_tool_calls: expected a boolean, not " + show(*pc), "parallel_tool_calls");
        p.parallel_tool_calls = pc->as_bool();
    }
    for (std::string_view key : {std::string_view("max_completion_tokens"), std::string_view("max_tokens")}) {
        const json::Value* v = r.find(key);
        if (!v || v->is_null()) continue;
        const std::string_view shown = api == Api::responses ? std::string_view("max_output_tokens") : key;
        if (!v->is_integer()) return fail(f, std::string(shown) + ": expected a whole number, not " + show(*v), std::string(shown));
        const int64_t n = v->is_int64() ? v->as_int64() : (v->integer_text().starts_with('-') ? INT64_MIN : INT64_MAX);
        if (n < -1) return fail(f, std::string(shown) + ": expected a whole number >= -1, not " + show(*v), std::string(shown));
        if (n != 0) {
            p.max_tokens = n;
            break;
        }
    }
    struct Rule {
        std::string_view key, expected;
        int kind;   // 0 number >= 0, 1 (0,1], 2 [0,1], 3 whole >= -1, 4 any number, 5 number > 0
    };
    static constexpr Rule kRules[] = {
        {"temperature", "a number >= 0 (0 = greedy)", 0},
        {"top_p", "0 < top_p <= 1", 1},
        {"min_p", "0 <= min_p <= 1", 2},
        {"top_k", "an integer >= 0 (0 or -1 = off: every token)", 3},
        {"presence_penalty", "a number", 4},
        {"frequency_penalty", "a number", 4},
        {"repetition_penalty", "a number > 0 (1 = off)", 5},
    };
    for (const Rule& rule : kRules) {
        const json::Value* v = r.find(rule.key);
        if (!v || v->is_null()) continue;
        const double x = v->as_double();
        bool ok = v->is_number();
        if (ok) {
            switch (rule.kind) {
                case 0: ok = x >= 0; break;
                case 1: ok = x > 0 && x <= 1; break;
                case 2: ok = x >= 0 && x <= 1; break;
                case 3: ok = v->is_int64() && v->as_int64() >= -1; break;
                case 5: ok = x > 0; break;
                default: break;
            }
        }
        if (!ok)
            return fail(f, std::string(rule.key) + ": expected " + std::string(rule.expected) + ", not " + show(*v),
                        std::string(rule.key));
        if (rule.key == "temperature") p.sampling.temperature = static_cast<float>(x);
        if (rule.key == "top_p") p.sampling.top_p = static_cast<float>(x);
        if (rule.key == "min_p") p.sampling.min_p = static_cast<float>(x);
        if (rule.key == "top_k") p.sampling.top_k = static_cast<int32_t>(std::max<int64_t>(0, v->as_int64()));
        if (rule.key == "presence_penalty") p.sampling.pen.presence = static_cast<float>(x);
        if (rule.key == "frequency_penalty") p.sampling.pen.frequency = static_cast<float>(x);
        if (rule.key == "repetition_penalty") p.sampling.pen.repetition = static_cast<float>(x);
    }
    if (const json::Value* s = r.find("seed"); s && !s->is_null()) {
        if (s->is_int64()) {
            p.sampling.seed = static_cast<uint64_t>(s->as_int64());
        } else if (s->is_integer() && !s->integer_text().starts_with('-') && s->integer_text().size() <= 20) {
            const std::string digits(s->integer_text());
            p.sampling.seed = std::strtoull(digits.c_str(), nullptr, 10);
            if (digits.size() == 20 && digits > "18446744073709551615") return fail(f, "seed: expected an integer, not " + show(*s), "seed");
        } else {
            return fail(f, "seed: expected an integer, not " + show(*s), "seed");
        }
        p.seeded = true;
    }
    if (const json::Value* lp = r.find("logprobs"); lp && !lp->is_null()) {
        if (!lp->is_bool()) return fail(f, "logprobs: expected a boolean, not " + show(*lp));
        p.logprobs = lp->as_bool();
    }
    if (const json::Value* t = r.find("top_logprobs"); t && !t->is_null()) {
        if (!t->is_int64() || t->as_int64() < 0 || t->as_int64() > kMaxTopLogprobs)
            return fail(f, "top_logprobs: expected an integer 0..20, not " + show(*t));
        p.top_logprobs = static_cast<int32_t>(t->as_int64());
    }
    if (const json::Value* st = r.find("stop"); st && !st->is_null()) {
        if (st->is_string()) {
            if (!st->as_string().empty()) p.stops.emplace_back(st->as_string());
        } else if (st->is_array()) {
            if (st->size() > kMaxStops) return fail(f, "stop takes at most 4 strings", "stop");
            for (const json::Value& x : st->items()) {
                if (!x.is_string()) return fail(f, "stop must be a string or a list of strings", "stop");
                if (!x.as_string().empty()) p.stops.emplace_back(x.as_string());
            }
        } else {
            return fail(f, "stop must be a string or a list of strings", "stop");
        }
    } else if (const json::Value* ss = r.find("stop_sequences"); ss && !ss->is_null()) {   // Anthropic, no limit
        for (const json::Value& x : ss->items())
            if (!x.as_string().empty()) p.stops.emplace_back(x.as_string());
    }
    if (const json::Value* lb = r.find("logit_bias"); lb && !lb->is_null() && truthy_json(*lb))
        return fail(f, "logit_bias: not supported by this server");
    // response_format: src/chat writes json_object and json_schema into the prompt's settings (a request to the model;
    // no grammar enforces it) and refuses what it cannot read.
    // The thinking budget (S14 2.8): the first of these fields that is set; a whole number, <= 0 means none.
    const json::Value* b = nullptr;
    for (std::string_view key : {"reasoning_budget_tokens", "thinking_budget_tokens", "reasoning_budget"})
        if (const json::Value* v = r.find(key); v && !v->is_null()) {
            b = v;
            break;
        }
    if (!b)
        if (const json::Value* v = r["thinking"].find("budget_tokens"); v && !v->is_null()) b = v;
    if (b) {
        p.budget_explicit = true;
        const double x = b->as_double();
        if (!b->is_number() || (b->is_real() && x != std::floor(x)) || (!b->is_int64() && !b->is_real()))
            return fail(f, "reasoning_budget_tokens: expected a whole number (0 = none), not " + show(*b),
                        "reasoning_budget_tokens");
        p.budget = x > 0 ? static_cast<int64_t>(x) : 0;
    }
    // vLLM's cache_salt: requests with different salts never share cached prompt cells (cold reads for benchmarks,
    // users kept apart). An empty string is no salt.
    if (const json::Value* cs = r.find("cache_salt"); cs && !cs->is_null()) {
        if (!cs->is_string()) return fail(f, "cache_salt: expected a string, not " + show(*cs), "cache_salt");
        p.cache_salt = cs->as_string();
    }
    // llama.cpp's cache_prompt: false reads the prompt cold (no match in the conversation cache) and leaves nothing in
    // the caches, so a benchmark's reads cannot push real conversations out. Missing or null: true.
    if (const json::Value* cp = r.find("cache_prompt"); cp && !cp->is_null()) {
        if (!cp->is_bool()) return fail(f, "cache_prompt: expected a boolean, not " + show(*cp), "cache_prompt");
        p.cache_prompt = cp->as_bool();
    }
    // OpenAI defines it for chat completions only (not for Messages or Responses, whose bodies reach here rewritten);
    // /v1/completions takes it as well
    if (api == Api::chat || api == Api::completions) p.prediction = read_prediction(r);
    return true;
}

// Cuts the answer text at the first stop string, holding back only a tail that could still start one.
class StopMatcher {
public:
    explicit StopMatcher(const std::vector<std::string>& stops) : stops_(stops) {}
    bool active() const { return !stops_.empty(); }
    bool hit() const { return hit_ != nullptr; }
    std::string_view which() const { return hit_ ? std::string_view(*hit_) : std::string_view(); }

    std::string push(std::string_view text) {
        if (stops_.empty()) return std::string(text);
        if (hit_) return {};
        held_ += text;
        size_t first = std::string::npos;
        for (const std::string& s : stops_) {
            const size_t at = held_.find(s);
            if (at < first) {
                first = at;
                hit_ = &s;
            }
        }
        if (first != std::string::npos) {
            std::string out = held_.substr(0, first);
            held_.clear();
            return out;
        }
        size_t keep = 0;
        for (const std::string& s : stops_) {
            for (size_t k = std::min(s.size() - 1, held_.size()); k > keep; --k) {
                if (held_.compare(held_.size() - k, k, s, 0, k) == 0) {
                    keep = k;
                    break;
                }
            }
        }
        std::string out = held_.substr(0, held_.size() - keep);
        held_.erase(0, held_.size() - keep);
        return out;
    }

    std::string flush() {
        std::string out;
        out.swap(held_);
        return out;
    }

private:
    const std::vector<std::string>& stops_;
    std::string held_;
    const std::string* hit_ = nullptr;
};

// The tools as the monitor shows them: name, description and parameters, shortened (Basalt's form).
std::string monitor_tools(std::span<const chat::ToolSpec> tools) {
    std::string s;
    JsonOut j(s);
    j.arr();
    size_t n = 0;
    for (const chat::ToolSpec& t : tools) {
        if (++n > kMonitorTools) break;
        std::string desc(t.function["description"].as_string());
        cut_chars(desc, 500);
        j.obj().kv("name", t.name).kv("description", desc).key("params").arr();
        const json::Value& params = t.function["parameters"];
        const json::Value& req = params["required"];
        for (const json::Member& m : params["properties"].members()) {
            bool required = false;
            for (const json::Value& x : req.items()) required = required || x.as_string() == m.key;
            std::string pd(m.value["description"].as_string());
            cut_chars(pd, 200);
            j.obj().kv("name", m.key);
            if (m.value["type"].is_string())
                j.kv("type", m.value["type"].as_string());
            else
                j.kv_null("type");
            j.kv_bool("required", required).kv("description", pd).end_obj();
        }
        j.end_arr().end_obj();
    }
    j.end_arr();
    return s;
}

enum class Cat : uint8_t { content, reasoning, call };

// How the thinking of a request ends besides the model's own [/THINK] (S14 2.8), worked out before the first pass.
// The model opens the thinking itself with [THINK] (or not), so all of this counts from there (11-chat.md 6.5).
struct ThinkPlan {
    bool active = false;             // a chat request the model may think in (every one but a named forced call)
    int64_t budget = 0;              // > 0: thinking tokens before the wrap-up
    std::vector<int32_t> wrap;       // the wrap-up, or a bare [/THINK] when the cap has no room for it
    std::vector<int32_t> close;      // a bare [/THINK]
    int32_t loop_tokens = 0;
    std::vector<int32_t> after;      // tool_choice required: [TOOL_CALLS] right after the thinking (ThinkControl::after)
};

// What the first submit needs and the later passes reuse.
struct PassBase {
    std::vector<int32_t> ids;                  // the prompt (a forced call's opening included)
    std::vector<chat::Segment> segments;
    Sampling sampling;
    int32_t top_logprobs = -1;
    std::string cache_salt;                    // Params::cache_salt, for every pass
    bool cache_prompt = true;                  // Params::cache_prompt, for every pass
    std::vector<int32_t> prediction;           // Params::prediction tokenized, for every pass (empty: none)
    std::vector<MediaRows> media;              // the encoder's rows of the pictures; their owners keep them alive
};

// Impl::preparing (/v1/status) while a request is checked and encoded, its pictures fetched and run through the image
// encoder, before the engine has it: raised on arrival, lowered once, by done() at the hand-off to the engine or before
// a refusal goes out, or by the destructor on any other way out (an exception). So a request being prepared never
// shows the server idle, and a client holding its refusal never finds it still counted.
// The monitor record of a request that left the handler by an exception (net/http.h answers 500): closed as an error,
// so /api/monitor and the agents view do not show it running for ever. Every normal way out closes it itself.
class RecordGuard {
public:
    explicit RecordGuard(MonitorRecord& rec) : rec_(rec) {}
    ~RecordGuard() {
        try {
            std::lock_guard lock(rec_.mu);
            if (rec_.finished_at >= 0) return;
            rec_.finished_at = unix_now();
            rec_.state = "error";
            rec_.http_status = 500;
            rec_.error = "internal error (the server log has it)";
        } catch (...) {
        }
    }
    RecordGuard(const RecordGuard&) = delete;
    RecordGuard& operator=(const RecordGuard&) = delete;

private:
    MonitorRecord& rec_;
};

class PrepareCount {
public:
    explicit PrepareCount(std::atomic<int64_t>& n) : n_(&n) { ++*n_; }
    ~PrepareCount() { done(); }
    PrepareCount(const PrepareCount&) = delete;
    PrepareCount& operator=(const PrepareCount&) = delete;
    void done() {
        if (n_) --*n_;
        n_ = nullptr;
    }

private:
    std::atomic<int64_t>* n_;
};

// One request from its submission to its last byte.
class Generation {
public:
    Generation(ApiServer::Impl& s, net::Response& res, MonitorRecord& rec, const Params& p, Api api, std::string id,
               std::string_view model, std::string_view asked, std::string_view path, PassBase base, int64_t cap,
               ThinkPlan think, bool one_call, std::unique_ptr<Writer> writer)
        : s_(s), res_(res), rec_(rec), p_(p), api_(api), chat_(api != Api::completions), id_(std::move(id)),
          asked_(asked), path_(path), base_(std::move(base)), prompt_tokens_(base_.ids.size()), cap_(cap),
          think_(std::move(think)), one_call_(one_call), engine_ctl_(s.engine.think_control()), writer_(std::move(writer)),
          stops_(p.stops), parser_(s.tok), utf_(s.tok) {
        created_ = static_cast<int64_t>(unix_now());
        place_ = call_place_start(base_.ids);
        JsonOut j(head_);
        head_ = "data: ";
        j.obj().kv("id", id_).kv("object", api == Api::chat ? "chat.completion.chunk" : "text_completion.chunk");
        j.kv_int("created", created_).kv("model", model).key("choices");
        head_ += '[';
        model_ = model;
    }

    // /v1/status (Impl::taken, ended): the engine took the request. Each taken request ends exactly once: finish()
    // counts it before the end goes out, the destructor one that finish() never reached (an exception, which
    // net/http.h answers with a 500 while the server goes on), so none stays counted as running for ever; the
    // destructor also writes its /metrics line (finish "error"), and RecordGuard closes its monitor record.
    void count_taken() {
        ++s_.taken;
        taken_ = true;
    }
    // An exception that left run() while the engine still had the pass: the engine is told to stop, and the Job (the
    // engine's Sink) lives until it says done; only then the request leaves the agents view and counts as ended.
    ~Generation() {
        if (job_live_) {
            s_.engine.cancel(sid_);
            Job::Batch b;
            do job_->wait_take(b, 10);
            while (!b.done);
        }
        if (listed_) delist(sid_);
        count_end();
        if (taken_ && !metrics_added_) {
            try {
                FinishedRequest fr;
                fr.id = rec_.id;
                fr.path = rec_.path;
                fr.finish = "error";
                fr.time = rec_.started_at;
                fr.duration_s = unix_now() - rec_.started_at;
                fr.prompt_tokens = static_cast<int32_t>(prompt_tokens_);
                fr.output_tokens = static_cast<int32_t>(generated_);
                fr.ttft_s = first_token_s_;
                s_.metrics.add(fr);
            } catch (...) {
            }
        }
    }
    Generation(const Generation&) = delete;
    Generation& operator=(const Generation&) = delete;

    // `opening`: a forced call's opening at the end of the prompt. The parser must read it as if the model wrote it:
    // with the first batch of the engine's ids (feed_opening), since [ARGS] starts the call (its first chunk goes to
    // the client after the prompt's progress, at the first token's time). A call to a name outside `tools` is a call
    // like the others (an agent answers "unknown tool" and the model corrects itself, GitHub issue #8); the text the
    // model wrote when the request offers no tools (none sent, or tool_choice none: the client asked for no calls),
    // when the name is no tool name at all (chat::tool_name_like), or with --unknown-calls-as-text (0.4.12's
    // behaviour). `forced` (tool_choice required or named): the call comes after the thinking, so a [TOOL_CALLS]
    // written inside it is thinking text, as it is without tools (RequestSpec::think_calls).
    void start_parser(std::span<const chat::ToolSpec> tools, std::span<const int32_t> opening, bool forced) {
        const chat::Unknown unknown = tools.empty() || s_.cfg.unknown_calls_as_text ? chat::Unknown::text
                                                                                    : chat::Unknown::name_like;
        think_calls_ = !forced && !tools.empty();
        parser_.reset(false, tools, unknown, think_calls_);
        opening_.assign(opening.begin(), opening.end());
        // Lever 70: the parser's verdict on a call, for the engine (RequestSpec::text_call): after a call that went out
        // as text its one_call stop and ThinkControl stand where the parser stands. Copies of the names: the engine
        // keeps the function until it is done with the request.
        auto names = std::make_shared<std::vector<std::string>>();
        for (const chat::ToolSpec& t : tools) names->emplace_back(t.name);
        text_call_ = [tok = &s_.tok, names, unknown](std::span<const int32_t> name) {
            std::vector<chat::ToolSpec> specs(names->size());
            for (size_t k = 0; k < specs.size(); ++k) specs[k].name = (*names)[k];
            return chat::call_is_text(*tok, specs, unknown, name);
        };
    }

    // tool_choice "required" among several tools: the model may think first (it opens nearly every reply with [THINK],
    // even at effort low), and the answer must start with [TOOL_CALLS]. An [TOOL_CALLS] opening at the end of the
    // prompt made it write its thinking as the tool's name (tools/nano/toolgate_nano.py: 4 of 117 greedy calls, 8 of
    // 234 sampled, names like "I should respond ... [/THINK][TOOL_CALLS]get_weather"). The engine writes [TOOL_CALLS]
    // after the model's [/THINK] (ThinkControl::after); where it does not, or the model answers without thinking, the
    // server writes it in place of the answer's first id (one more pass), as vLLM's grammar allows think? calls.
    void require_call() { call_due_ = true; }

    // The first pass: what the engine is asked first (the caller refuses the request if the engine does not take it).
    RequestSpec first_spec() {
        RequestSpec spec;
        spec.ids = base_.ids;
        spec.segments = base_.segments;
        spec.sampling = base_.sampling;
        spec.max_tokens = static_cast<int32_t>(cap_);
        spec.top_logprobs = base_.top_logprobs;
        spec.cache_salt = base_.cache_salt;
        spec.cache_prompt = base_.cache_prompt;
        spec.prediction = base_.prediction;
        spec.media = base_.media;
        spec.one_call = one_call_;
        spec.think_calls = think_calls_;
        spec.text_call = text_call_;
        if (engine_ctl_ && think_.active) {
            spec.think.thinking = true;
            spec.think.budget = static_cast<int32_t>(think_.budget);
            spec.think.wrap = think_.wrap;
            spec.think.close = think_.close;
            spec.think.loop_tokens = think_.loop_tokens;
            spec.think.after = think_.after;
        }
        return spec;
    }

    // The first pass's submission. The Generation owns the Job from here until the engine says done: a way out of
    // run() before that (an exception) cancels the request and waits in the destructor, so the engine never writes
    // into a freed Job.
    Result<SlotId> submit_first() {
        job_ = std::make_unique<Job>();
        Result<SlotId> sid = s_.engine.submit(first_spec(), job_.get());
        if (sid) sid_ = *sid, job_live_ = true;
        return sid;
    }

    // Runs until the engine is done with the request (all passes). Returns after the answer has been sent.
    void run() {
        started_ = unix_now();
        enlist(sid_);
        {
            std::lock_guard lock(rec_.mu);
            rec_.prompt_tokens = static_cast<int32_t>(prompt_tokens_);
        }
        if (p_.stream) {
            res_.header("Cache-Control", "no-cache");
            res_.header("X-Accel-Buffering", "no");
            res_.header("X-Request-Id", writer_ ? writer_->id() : std::string_view(id_));
            if (!res_.begin(200, "text/event-stream")) gone_ = true;
            out_.clear();
            if (writer_) {
                writer_->begin(out_);
            } else if (chat_) {
                chunk_begin();
                out_ += "{\"index\": 0, \"delta\": {\"role\": \"assistant\", \"content\": \"\"}, \"finish_reason\": null}";
                out_ += "]}\n\n";
            }
            flush_out();
        }
        last_write_ = mono_ms();
        for (;;) {
            const bool more = run_pass(*job_, sid_);
            delist(sid_);
            if (!more) return;
            // The next pass: the prompt, everything kept so far, and what the server wrote itself.
            std::vector<int32_t> ids = base_.ids;
            ids.insert(ids.end(), kept_.begin(), kept_.end());
            std::vector<chat::Segment> segments = base_.segments;
            if (!segments.empty()) {   // the kept ids as one segment, so the segments still cover the prompt
                chat::Segment tail;
                tail.token_begin = static_cast<uint32_t>(base_.ids.size());
                tail.token_end = static_cast<uint32_t>(ids.size());
                tail.text_begin = tail.text_end = segments.back().text_end;
                segments.push_back(tail);
            }
            RequestSpec spec;
            spec.ids = ids;
            spec.segments = segments;
            spec.sampling = base_.sampling;
            spec.max_tokens = static_cast<int32_t>(cap_ - generated_);
            spec.top_logprobs = base_.top_logprobs;
            spec.cache_salt = base_.cache_salt;
            spec.cache_prompt = base_.cache_prompt;
            spec.prediction = base_.prediction;
            spec.media = base_.media;   // the spans lie in the old prompt: their cells stay
            spec.one_call = one_call_;
            spec.think_calls = think_calls_;
            spec.text_call = text_call_;
            ++passes_;
            job_ = std::make_unique<Job>();   // the last pass's Job is done (run_pass returned after b.done)
            Result<SlotId> next = s_.engine.submit(spec, job_.get());
            if (!next) {
                Finish f = total_;
                f.reason = FinishReason::error;
                f.error = "the engine did not take the request's next pass";
                out_.clear();
                finish(f);
                return;
            }
            sid_ = *next;
            job_live_ = true;
            enlist(sid_);
        }
    }

private:
    struct Pending {
        int32_t id;
        TokenInfo info;
    };
    struct Call {
        std::string id, name, args;
        bool complete = false, ended = false;
    };

    void count_end() {
        if (taken_ && !end_counted_) ++s_.ended;
        end_counted_ = true;
    }

    // The forced opening (start_parser) through the parser, once: with the pass's first ids, or at its end if none came.
    void feed_opening() {
        if (opening_.empty()) return;
        std::vector<chat::Event> events;
        for (int32_t id : opening_) {
            parser_.push(id, events);
            for (const chat::Event& e : events) on_event(e);
        }
        opening_.clear();
    }

    void enlist(SlotId sid) {
        listed_ = true;
        std::lock_guard lock(s_.active_mu);
        s_.active[sid] = ActiveRequest{started_, std::string(path_), std::string(asked_), static_cast<int32_t>(cap_),
                                       api_ == Api::messages ? "anthropic" : api_ == Api::responses ? "responses" : "openai"};
    }
    void delist(SlotId sid) {
        listed_ = false;
        std::lock_guard lock(s_.active_mu);
        s_.active.erase(sid);
    }

    // One engine pass. True when another pass follows (the server ended the thinking and wrote ids itself).
    bool run_pass(Job& job, SlotId sid) {
        Job::Batch b;
        bool cancel_sent = false;
        std::vector<chat::Event> events;
        for (;;) {
            job.wait_take(b, 10);
            if (slot_of_ != sid && (b.has_progress || !b.ids.empty())) note_slot(sid);
            if (!gone_ && res_.cancelled()) gone_ = true;
            if ((gone_ || stops_.hit() || cut_) && !cancel_sent) {
                s_.engine.cancel(sid);
                cancel_sent = true;
            }
            out_.clear();
            if (b.has_progress) on_progress(b.progress);
            if (!b.ids.empty()) {
                if (first_token_s_ < 0) {
                    first_token_s_ = unix_now() - rec_.started_at;
                    first_token_ms_ = mono_ms();
                    std::lock_guard lock(rec_.mu);
                    rec_.first_token_s = first_token_s_;
                    rec_.state = "generating";
                }
                if (p_.return_progress && progress_sent_ && last_progress_.processed < last_progress_.total) {
                    last_progress_.processed = last_progress_.total;   // the read is over: the last one says so
                    progress_chunk(last_progress_);
                }
                feed_opening();
                for (size_t i = 0; i < b.ids.size(); ++i) {
                    if (ended_ || cut_) break;
                    const int32_t id = b.ids[i];
                    if (!chat_) {
                        ++generated_;
                        // /v1/completions with logprobs (the chat form: tools/toolgate.py reads a call's second token)
                        if (p_.logprobs && !stops_.hit() && i < b.info.size() && id != kEos)
                            pending_.push_back({id, b.info[i]});
                        if (!stops_.hit()) raw_token(id);
                        continue;
                    }
                    const TokenInfo* info = i < b.info.size() ? &b.info[i] : nullptr;
                    if (held_) {   // the model went on after it: the model's, as written
                        held_ = false;
                        take(kToolCalls, held_info_ ? &*held_info_ : nullptr, events);
                        if (ended_ || cut_) break;
                    }
                    if (one_call_ && !stops_.hit() && id == kToolCalls) {
                        // A call the client gets is open (its arguments no complete JSON value yet): this
                        // [TOOL_CALLS] would open a second, so the reply ends before it. The engine stops here when
                        // the call was written with [ARGS]; one written name{...} without it (the parser's fallback)
                        // is cut here all the same, while the engine writes on until the cancel.
                        if (parser_.call_open()) {
                            end_first_call(events);
                            break;
                        }
                        // After calls that went out as text it opens the first call the client gets, and the engine
                        // writes on (lever 70: RequestSpec::text_call). Held until the next id, so a pass that ends
                        // right after it (the cap) does not give the parser a call without a name.
                        if (second_call(place_, id)) {
                            held_ = true;
                            held_info_ = info ? std::optional<TokenInfo>(*info) : std::nullopt;
                            continue;
                        }
                    }
                    take(id, info, events);
                }
                if (first_n_ < 0) first_n_ = generated_;
                if (s_.cfg.ids_taken) s_.cfg.ids_taken();
            }
            // A cut or a stop string of this batch is cancelled at once rather than after the next wait (up to 10 ms):
            // the engine's rounds until it sees the flag write what is dropped here
            if ((stops_.hit() || cut_) && !cancel_sent && !b.done) {
                s_.engine.cancel(sid);
                cancel_sent = true;
            }
            if (b.done) {
                job_live_ = false;   // the engine is done with the Job
                feed_opening();      // no ids came (an error, a cancel during the read)
                log_divergence(s_.tok, writer_ ? writer_->id() : std::string_view(id_), sid, passes_, b.finish);
                accumulate(b.finish);
                if (held_) {
                    // The pass ended right after the held [TOOL_CALLS] (the cap): the reply ends before it, a
                    // [TOOL_CALLS] alone would read as a call without a name, but it counts as written.
                    held_ = false;
                    ++generated_;
                }
                if (!inject_.empty() && !gone_ && !stops_.hit() && b.finish.reason != FinishReason::error) {
                    write_own();
                    if (generated_ < cap_ && !ended_) {
                        flush_out();
                        return true;
                    }
                    Finish f = total_;
                    f.reason = FinishReason::length;
                    finish(f);
                    return false;
                }
                finish(total_);
                return false;
            }
            if (!b.ids.empty()) live_timings();
            if (p_.stream && !gone_ && out_.empty() && mono_ms() - last_write_ >= s_.cfg.keepalive_ms) {
                if (writer_) writer_->keepalive(out_);
                else out_ = ": keep-alive\n\n";
            }
            flush_out();
        }
    }

    // The slot this pass runs in, for the agents view: looked up in the engine's snapshot once per pass, at its first
    // progress or tokens (a snapshot that does not show the row yet is asked again at the next batch).
    void note_slot(SlotId sid) {
        const StatusSnapshot st = s_.engine.status();
        for (int32_t r = 0; r < st.total_slots && r < kMaxSlots; ++r) {
            if (st.slots[r].request != sid) continue;
            slot_of_ = sid;
            std::lock_guard lock(rec_.mu);
            rec_.slot = r;
            return;
        }
    }

    // A token of the model's (or the engine's ThinkControl ids) for the reply: the thinking's ends, require_call, the
    // parser, the one-call cut.
    void take(int32_t id, const TokenInfo* info, std::vector<chat::Event>& events) {
        const bool in_think = parser_.in_thinking();
        if (!engine_ctl_ && think_.active && in_think && id == kEos) {
            // The turn ended inside the thinking: close it and let the model answer (not counted).
            decide(think_.close);
            return;
        }
        if (call_due_ && !stops_.hit()) {   // require_call: the answer opens with [TOOL_CALLS]
            if (id == kToolCalls && !in_think) {   // in the thinking it is thinking text (think_calls_ false)
                call_due_ = false;
            } else if (!in_think && id != kThink) {
                decide({kToolCalls});
                return;
            }
        }
        ++generated_;
        kept_.push_back(id);
        place_ = call_place(place_, id, think_calls_);
        if (stops_.hit()) return;
        if (p_.logprobs && info && id != kThink && id != kThinkEnd && id != kEos) pending_.push_back({id, *info});
        ended_ = parser_.push(id, events);
        if (in_think || parser_.in_thinking()) ++reasoning_tokens_;   // [THINK] .. [/THINK], both counted
        for (const chat::Event& e : events) on_event(e);
        if (calls_done_) {
            cut_ = true;   // no second call: a named forced call (Basalt's rule) or parallel_tool_calls false
            return;
        }
        if (!engine_ctl_ && think_.active) watch_thinking(id, in_think);
    }

    // one_call, at the [TOOL_CALLS] that would open a second call after one the client gets: the first ends where the
    // model ended it. The parser closes it as it would at that [TOOL_CALLS] (arguments that were no complete JSON
    // value until then, a bare 42 or broken JSON, end here) and opens nothing after it.
    void end_first_call(std::vector<chat::Event>& events) {
        parser_.finish(chat::EndReason::stop, events);
        for (const chat::Event& e : events) on_event(e);
        cut_ = true;
    }

    // The server ends the thinking with `ids`: the rest of this pass is dropped.
    void decide(const std::vector<int32_t>& ids) {
        inject_ = ids;
        if (call_due_ && !ids.empty() && ids.back() == kThinkEnd) inject_.push_back(kToolCalls);   // require_call
        cut_ = true;
    }

    // After a token, without the engine's ThinkControl (engine_api.h): the budget and a loop of one token count the
    // tokens inside the thinking, from the model's [THINK] to its [/THINK] (or [TOOL_CALLS]), the markers not counted.
    // Thinking opened again after the wrap-up is closed at once.
    void watch_thinking(int32_t id, bool was_in) {
        if (!parser_.in_thinking()) return;   // outside, or the thinking just ended
        if (budget_spent_) {
            decide(think_.close);
            return;
        }
        if (!was_in) return;   // the [THINK] itself
        ++thought_;
        run_n_ = id == run_id_ ? run_n_ + 1 : 1;
        run_id_ = id;
        if (think_.budget > 0 && thought_ >= think_.budget) {
            budget_spent_ = true;
            decide(think_.wrap);
        } else if (think_.loop_tokens > 0 && run_n_ >= think_.loop_tokens) {
            decide(think_.close);
        }
    }

    // The ids the server decided on go to the client and into the next pass's prompt as if the model wrote them.
    void write_own() {
        std::vector<chat::Event> events;
        for (int32_t id : inject_) {
            if (generated_ >= cap_ || ended_) break;
            ++generated_;
            kept_.push_back(id);
            place_ = call_place(place_, id, think_calls_);
            if (id == kToolCalls) call_due_ = false;
            const bool was_in = parser_.in_thinking();
            ended_ = parser_.push(id, events);
            if (was_in || parser_.in_thinking()) ++reasoning_tokens_;
            for (const chat::Event& e : events) on_event(e);
        }
        inject_.clear();
        cut_ = false;
    }

    // The clocks of all passes: the first pass's prompt read; decoding and the later passes' reads as decode time.
    void accumulate(const Finish& f) {
        if (passes_ == 1) {
            total_ = f;
            return;
        }
        total_.reason = f.reason;
        total_.slot = f.slot;
        total_.error = f.error;
        total_.predicted_ms += f.prompt_ms + f.predicted_ms;
        total_.decoded_n += f.decoded_n;
        total_.predicted_n += f.predicted_n;
        total_.draft_n += f.draft_n;
        total_.draft_accepted += f.draft_accepted;
        total_.prediction_accepted += f.prediction_accepted;
        total_.clocks = total_.clocks && f.clocks;
    }

    void chunk_begin() { out_ += head_; }
    void chunk_end() {
        out_ += ']';
        if (p_.timings_per_token && generated_ > 0) out_ += ", \"timings\": " + running_timings();
        out_ += "}\n\n";
    }

    void flush_out() {
        if (out_.empty() || !p_.stream || gone_) {
            out_.clear();
            return;
        }
        if (!res_.write(out_)) gone_ = true;
        last_write_ = mono_ms();
        out_.clear();
    }

    void on_progress(const Progress& pr) {
        {
            std::lock_guard lock(rec_.mu);
            if (rec_.state == "queued") rec_.state = "generating";
        }
        if (passes_ > 1) return;   // a later pass re-reads the kept conversation: not the client's prompt
        read_ = pr;
        if (!p_.return_progress || !p_.stream || writer_) return;
        last_progress_ = pr;
        progress_chunk(pr);
    }

    void progress_chunk(const Progress& pr) {
        progress_sent_ = true;
        chunk_begin();
        out_ += "{\"index\": 0, \"delta\": {\"role\": \"assistant\", \"content\": null}, \"finish_reason\": null}], ";
        JsonOut j(out_);
        out_ += "\"prompt_progress\": ";
        j.obj().kv_int("total", pr.total).kv_int("cache", pr.cached).kv_int("processed", pr.processed);
        j.kv_int("time_ms", static_cast<int64_t>(pr.ms)).end_obj();
        out_ += "}\n\n";
    }

    // timings while the request runs (timings_per_token, and the monitor record): the engine's read of the prompt,
    // and the writing on the server's clock from the first token on.
    std::string running_timings() const {
        std::string s;
        JsonOut j(s);
        const int64_t prompt_n = std::max<int64_t>(0, static_cast<int64_t>(prompt_tokens_) - read_.cached);
        const double pms = read_.ms;
        const double dms = first_token_ms_ > 0 ? mono_ms() - first_token_ms_ : 0.0;
        auto per_token = [](double ms, int64_t n) { return n > 0 ? round_to(ms / static_cast<double>(n), 3) : 0.0; };
        auto per_second = [](double ms, int64_t n) { return ms > 0 ? round_to(static_cast<double>(n) * 1000.0 / ms, 1) : 0.0; };
        j.obj().kv_int("cache_n", read_.cached).kv_int("prompt_n", prompt_n).kv_num("prompt_ms", round_to(pms, 1));
        j.kv_num("prompt_per_token_ms", per_token(pms, prompt_n)).kv_num("prompt_per_second", per_second(pms, prompt_n));
        j.kv_int("predicted_n", generated_).kv_num("predicted_ms", round_to(dms, 1));
        // The tokens after the first batch over the time since it: that batch came with the first token (after a
        // prompt read it can hold several ids at once), so counting it over a dms near 0 gave 500,000 tok/s and
        // more. No rate (0) until a later batch.
        const int64_t later = first_n_ >= 0 ? generated_ - first_n_ : 0;
        j.kv_num("predicted_per_token_ms", later > 0 ? round_to(dms / static_cast<double>(later), 3) : 0.0);
        j.kv_num("predicted_per_second", per_second(dms, later));
        j.end_obj();
        return s;
    }

    void live_timings() {
        const std::string t = running_timings();
        std::lock_guard lock(rec_.mu);
        if (rec_.finished_at < 0) rec_.timings = t;
        rec_.output_tokens = static_cast<int32_t>(generated_);
    }

    // ---- logprobs ----------------------------------------------------------------------------------------------

    void lp_entry(std::string& s, int32_t id, float lp) const {
        const std::string_view bytes = s_.tok.token_bytes(id);
        std::string text;
        text::utf8_sanitize(bytes, text);
        JsonOut j(s);
        j.obj().kv("token", text).kv_num("logprob", round_to(lp, 6)).key("bytes").arr();
        for (unsigned char c : bytes) j.integer(c);
        j.end_arr();
    }

    std::string entries(const std::vector<Pending>& list) const {
        std::string s = "[";
        for (size_t k = 0; k < list.size(); ++k) {
            if (k) s += ", ";
            const Pending& e = list[k];
            lp_entry(s, e.id, e.info.logprob);
            s += ", \"top_logprobs\": [";
            for (int t = 0; t < e.info.n_top; ++t) {
                if (t) s += ", ";
                lp_entry(s, e.info.top_ids[static_cast<size_t>(t)], e.info.top_logprobs[static_cast<size_t>(t)]);
                s += '}';
            }
            s += "]}";
        }
        s += ']';
        return s;
    }

    // Gives the entries that wait to the piece of text that now goes out (Basalt attaches them the same way).
    std::string take_logprobs(Cat cat, uint32_t call) {
        if (!p_.logprobs) return {};
        last_cat_ = cat;
        last_call_ = call;
        if (pending_.empty()) return {};
        const std::string list = entries(pending_);
        pending_.clear();
        if (!p_.stream) {
            std::string& into = cat == Cat::content ? lp_content_ : cat == Cat::reasoning ? lp_reasoning_ : lp_call(call);
            if (into.empty())
                into = list;
            else
                into.insert(into.size() - 1, ", " + list.substr(1, list.size() - 2));
            return {};
        }
        std::string s = ", \"logprobs\": {\"content\": ";
        if (cat == Cat::content) {
            s += list;
        } else if (cat == Cat::reasoning) {
            s += "[], \"reasoning_content\": " + list;
        } else {
            s += "[], \"tool_calls\": [{\"index\": " + std::to_string(call) + ", \"content\": " + list + "}]";
        }
        s += '}';
        return s;
    }

    std::string& lp_call(uint32_t call) {
        if (lp_calls_.size() <= call) lp_calls_.resize(call + 1);
        return lp_calls_[call];
    }

    // ---- events ----------------------------------------------------------------------------------------------

    void emit_text(Cat cat, std::string_view text) {
        if (text.empty()) return;
        {
            std::lock_guard lock(rec_.mu);
            (cat == Cat::reasoning ? rec_.reasoning : rec_.output).add(text, kMonitorChars);
        }
        if (writer_) {
            writer_->text(out_, cat == Cat::reasoning, text);
            return;
        }
        const std::string lp = take_logprobs(cat, 0);
        if (!p_.stream) {
            (cat == Cat::reasoning ? reasoning_ : content_) += text;
            return;
        }
        chunk_begin();
        if (chat_) {
            out_ += cat == Cat::reasoning ? "{\"index\": 0, \"delta\": {\"reasoning_content\": \""
                                          : "{\"index\": 0, \"delta\": {\"content\": \"";
            append_escaped(out_, text);
            out_ += "\"}, \"finish_reason\": null";
            out_ += lp;
            out_ += '}';
        } else {
            out_ += "{\"index\": 0, \"text\": \"";
            append_escaped(out_, text);
            out_ += "\", \"finish_reason\": null";
            out_ += lp;
            out_ += '}';
        }
        chunk_end();
    }

    void flush_stops() {
        if (stops_.active()) emit_text(Cat::content, stops_.flush());
    }

    void on_event(const chat::Event& e) {
        if (stops_.hit()) return;
        switch (e.kind) {
            case chat::EventKind::reasoning:
                flush_stops();
                emit_text(Cat::reasoning, e.text);
                break;
            case chat::EventKind::content: {
                const std::string text = stops_.push(e.text);
                emit_text(Cat::content, text);
                break;
            }
            case chat::EventKind::tool_start: {   // (calls that are text came as text: start_parser)
                flush_stops();
                if (calls_.size() <= e.call) calls_.resize(e.call + 1);
                Call& c = calls_[e.call];
                c.id = random_alnum(9);
                c.name = e.text;
                {
                    std::lock_guard lock(rec_.mu);
                    if (rec_.calls.size() < kMonitorCalls)
                        rec_.calls.push_back({c.id, c.name, {}});
                    else
                        rec_.calls_cut = true;
                }
                if (writer_) {
                    writer_->call_start(out_, e.call, c.id, c.name);
                    break;
                }
                const std::string lp = take_logprobs(Cat::call, e.call);
                if (!p_.stream) break;
                chunk_begin();
                JsonOut j(out_);
                out_ += "{\"index\": 0, \"delta\": {\"tool_calls\": [";
                j.obj().kv_int("index", e.call).kv("id", c.id).kv("type", "function").key("function").obj();
                j.kv("name", c.name).kv("arguments", "").end_obj().end_obj();
                out_ += "]}, \"finish_reason\": null" + lp + "}";
                chunk_end();
                break;
            }
            case chat::EventKind::tool_args: {
                if (calls_.size() <= e.call) break;
                calls_[e.call].args += e.text;
                {
                    std::lock_guard lock(rec_.mu);
                    if (e.call < rec_.calls.size()) rec_.calls[e.call].arguments.add(e.text, kMonitorChars);
                }
                if (writer_) {
                    writer_->call_args(out_, e.call, e.text);
                    break;
                }
                const std::string lp = take_logprobs(Cat::call, e.call);
                if (!p_.stream) break;
                chunk_begin();
                out_ += "{\"index\": 0, \"delta\": {\"tool_calls\": [{\"index\": " + std::to_string(e.call) +
                        ", \"function\": {\"arguments\": \"";
                append_escaped(out_, e.text);
                out_ += "\"}}]}, \"finish_reason\": null" + lp + "}";
                chunk_end();
                break;
            }
            case chat::EventKind::tool_end:
                if (calls_.size() <= e.call) break;
                calls_[e.call].ended = true;
                calls_[e.call].complete = e.complete;
                calls_[e.call].args = e.text;   // the spaced json.dumps form, for the answer without streaming
                if (writer_) writer_->call_end(out_, e.call, e.complete);
                if (one_call_ && e.complete) calls_done_ = true;
                break;
            case chat::EventKind::end:
                flush_stops();
                break;
        }
    }

    void raw_token(int32_t id) {
        if (id == kEos) {
            raw_end_token_ = true;
            ended_ = true;
            return;
        }
        piece_.clear();
        utf_.push(id, piece_);
        const std::string text = stops_.push(piece_);
        emit_text(Cat::content, text);
    }

    // ---- the end ---------------------------------------------------------------------------------------------

    std::string usage_json(const Finish& f, int64_t completion) const {
        std::string s;
        JsonOut j(s);
        const auto pt = static_cast<int64_t>(prompt_tokens_);
        j.obj().kv_int("prompt_tokens", pt).kv_int("completion_tokens", completion).kv_int("total_tokens", pt + completion);
        if (chat_) j.key("prompt_tokens_details").obj().kv_int("cached_tokens", f.cached_tokens).end_obj();
        if (!base_.prediction.empty()) {   // OpenAI's counts for predicted outputs: drafts copied from it and kept
            const auto n = static_cast<int64_t>(base_.prediction.size());
            const int64_t kept = std::clamp<int64_t>(f.prediction_accepted, 0, n);
            j.key("completion_tokens_details").obj().kv_int("accepted_prediction_tokens", kept);
            j.kv_int("rejected_prediction_tokens", n - kept).end_obj();
        }
        j.end_obj();
        return s;
    }

    std::string timings_json(const Finish& f) const {
        std::string s;
        JsonOut j(s);
        const int64_t prompt_n = std::max<int64_t>(0, static_cast<int64_t>(prompt_tokens_) - f.cached_tokens);
        auto per_token = [](double ms, int64_t n) { return n > 0 ? round_to(ms / static_cast<double>(n), 3) : 0.0; };
        auto per_second = [](double ms, int64_t n) { return ms > 0 ? round_to(static_cast<double>(n) * 1000.0 / ms, 1) : 0.0; };
        j.obj().kv_int("cache_n", f.cached_tokens).kv_int("prompt_n", prompt_n);
        j.kv_num("prompt_ms", round_to(f.prompt_ms, 1)).kv_num("prompt_per_token_ms", per_token(f.prompt_ms, prompt_n));
        j.kv_num("prompt_per_second", per_second(f.prompt_ms, prompt_n));
        j.kv_int("predicted_n", generated_).kv_num("predicted_ms", round_to(f.predicted_ms, 1));
        // llama.cpp's n / ms and ms / n, which the speed tests read, but 0 for one token: predicted_ms starts at the
        // first token, so a one-token answer has no interval to measure over
        const int64_t rated = f.decoded_n > 1 ? f.decoded_n : 0;
        j.kv_num("predicted_per_token_ms", per_token(f.predicted_ms, rated));
        j.kv_num("predicted_per_second", per_second(f.predicted_ms, rated));
        j.kv_int("draft_n", f.draft_n).kv_int("draft_n_accepted", f.draft_accepted).end_obj();
        return s;
    }

    void send_error_body(int status, std::string_view message) {
        if (api_ == Api::responses)
            send_json(res_, status, responses_error_body(message, "server_error", {}, "server_error"));
        else
            send_json(res_, status, error_body("server_error", message));
    }

    void finish(const Finish& f) {   // out_ may hold the chunks of the last batch: they go out with the end
        count_end();   // before the end goes out: a client holding its answer never finds it running
        std::vector<chat::Event> events;
        std::string reason;
        if (f.reason == FinishReason::error) {
            reason = "error";
        } else if (chat_) {
            if (!parser_.ended()) {
                const chat::EndReason er = f.reason == FinishReason::length ? chat::EndReason::length
                                           : f.reason == FinishReason::cancelled ? chat::EndReason::cancelled
                                                                                  : chat::EndReason::stop;
                parser_.finish(er, events);
                for (const chat::Event& e : events) on_event(e);
            }
            reason = stops_.hit() ? "stop" : calls_done_ ? "tool_calls" : std::string(parser_.finish_reason());
        } else {
            piece_.clear();
            utf_.finish(piece_);
            emit_text(Cat::content, stops_.push(piece_));
            flush_stops();
            reason = f.reason == FinishReason::length && !stops_.hit() ? "length" : "stop";
        }
        // Entries that never met text of their own (a held "\n" before [/THINK] or a call) go with the last kind of text.
        std::string tail_lp;
        if (p_.logprobs && (api_ == Api::chat || api_ == Api::completions)) {
            if (!pending_.empty()) {
                tail_lp = take_logprobs(last_cat_, last_call_);
            }
            if (p_.stream && tail_lp.empty()) tail_lp = ", \"logprobs\": {\"content\": []}";
        }
        const int64_t completion = generated_ - (!chat_ && raw_end_token_ ? 1 : 0);
        const std::string usage = usage_json(f, completion);
        const std::string timings = f.clocks ? timings_json(f) : std::string();
        int http_status = 200;
        std::string error;
        std::string body;
        EndInfo end;
        end.reason = reason;
        end.stop_sequence = stops_.hit();
        end.stop_text = stops_.which();
        end.prompt_tokens = static_cast<int64_t>(prompt_tokens_);
        end.cached_tokens = f.cached_tokens;
        end.completion_tokens = completion;
        end.reasoning_tokens = reasoning_tokens_;
        end.timings = timings;

        if (f.reason == FinishReason::error) {
            error = f.error ? f.error : "the engine failed";
            if (p_.stream) {
                if (writer_) {
                    writer_->failed(out_, error);
                } else {
                    body = error_body("server_error", error);
                    out_ += "data: " + body + "\n\ndata: [DONE]\n\n";
                }
                flush_out();
            } else if (!gone_) {
                http_status = 500;
                send_error_body(500, error);
            }
        } else if (writer_) {
            if (p_.stream) {
                writer_->finish(out_, end);
                flush_out();
            } else {
                out_.clear();
                body = writer_->body(end);
                if (!gone_) send_json(res_, 200, body, writer_->id());
            }
        } else if (p_.stream) {
            chunk_begin();
            if (chat_)
                out_ += "{\"index\": 0, \"delta\": {}, \"finish_reason\": \"" + reason + "\"" + tail_lp + "}], ";
            else
                out_ += "{\"index\": 0, \"text\": \"\", \"finish_reason\": \"" + reason + "\", \"stop_reason\": null}], ";
            out_ += "\"usage\": ";
            out_ += chat_ && p_.include_usage ? "null" : usage;
            if (chat_ && !timings.empty()) out_ += ", \"timings\": " + timings;
            out_ += "}\n\n";
            if (chat_ && p_.include_usage) {
                chunk_begin();
                out_ += "], \"usage\": " + usage + "}\n\n";
            }
            out_ += "data: [DONE]\n\n";
            flush_out();
        } else {
            JsonOut j(body);
            j.obj().kv("id", id_).kv("object", chat_ ? "chat.completion" : "text_completion").kv_int("created", created_);
            j.kv("model", model_).key("choices").arr().obj().kv_int("index", 0);
            if (chat_) {
                j.key("message").obj().kv("role", "assistant");
                if (content_.empty())
                    j.kv_null("content");
                else
                    j.kv("content", content_);
                if (!reasoning_.empty()) j.kv("reasoning_content", reasoning_);
                bool any = false;
                for (const Call& c : calls_) any = any || (c.ended && c.complete);
                if (any) {
                    j.key("tool_calls").arr();
                    for (const Call& c : calls_) {
                        if (!c.ended || !c.complete) continue;   // a call the cap cut off is left out
                        j.obj().kv("id", c.id).kv("type", "function").key("function").obj().kv("name", c.name);
                        j.kv("arguments", c.args).end_obj().end_obj();
                    }
                    j.end_arr();
                }
                j.end_obj().kv("finish_reason", reason);
                if (p_.logprobs) {
                    j.key("logprobs").obj().key("content").raw(lp_content_.empty() ? "[]" : lp_content_);
                    if (!lp_reasoning_.empty()) j.key("reasoning_content").raw(lp_reasoning_);
                    if (!lp_calls_.empty()) {
                        j.key("tool_calls").arr();
                        for (size_t c = 0; c < lp_calls_.size(); ++c) {
                            j.obj().kv_int("index", static_cast<int64_t>(c));
                            j.key("content").raw(lp_calls_[c].empty() ? "[]" : lp_calls_[c]).end_obj();
                        }
                        j.end_arr();
                    }
                    j.end_obj();
                }
            } else {
                j.kv("text", content_).kv("finish_reason", reason).kv_null("stop_reason");
                if (p_.logprobs) j.key("logprobs").obj().key("content").raw(lp_content_.empty() ? "[]" : lp_content_).end_obj();
            }
            j.end_obj().end_arr().key("usage").raw(usage);
            if (chat_ && !timings.empty()) j.key("timings").raw(timings);
            j.end_obj();
            if (!gone_) send_json(res_, 200, body, id_);
        }
        if (s_.cfg.answer_sent) s_.cfg.answer_sent();

        // The monitor record, the /metrics line and the totals.
        const double now = unix_now();
        {
            std::lock_guard lock(rec_.mu);
            rec_.finished_at = now;
            rec_.state = f.reason == FinishReason::error ? "error" : "completed";
            rec_.http_status = http_status;
            rec_.error = error;
            rec_.usage = usage;
            rec_.timings = timings.empty() ? "null" : timings;
            rec_.output_tokens = static_cast<int32_t>(generated_);
            if (f.slot >= 0) rec_.slot = f.slot;
            if (!p_.stream) rec_.response.add(body, kMonitorChars);
        }
        FinishedRequest fr;
        fr.id = rec_.id;
        fr.path = rec_.path;
        fr.finish = f.reason == FinishReason::cancelled && !stops_.hit() && !calls_done_ && gone_ ? "cancelled" : reason;
        fr.slot = f.slot;
        fr.time = rec_.started_at;
        fr.duration_s = now - rec_.started_at;
        fr.prompt_tokens = static_cast<int32_t>(prompt_tokens_);
        fr.reused = f.cached_tokens;
        fr.output_tokens = static_cast<int32_t>(generated_);
        fr.prompt_ms = f.prompt_ms;
        fr.decode_ms = f.predicted_ms;
        // The tokens after the first over the time since it, as the slots' live tok_s: the engine's predicted_ms starts
        // at the first token (the end of the prompt's read). A one-token answer has no such interval and gets no rate
        // (null); n / ms made it 500,000 tok/s and more, and every short answer too fast.
        fr.decode_tok_s = f.decoded_n > 1 && f.predicted_ms > 0 ? (f.decoded_n - 1) * 1000.0 / f.predicted_ms : -1.0;
        fr.ttft_s = first_token_s_;
        fr.drafts_offered = f.draft_n;
        fr.drafts_accepted = f.draft_accepted;
        // drafts kept per round: every round after the first token yields its kept drafts + 1, so the rounds are the
        // tokens after the first less the kept drafts (Qwen's 7 drafts a round and Nano's --mtp N alike)
        fr.draft_len = f.draft_n > 0 ? static_cast<double>(f.draft_accepted) /
                                           std::max(1.0, static_cast<double>(f.decoded_n - 1 - f.draft_accepted)) : 0.0;
        s_.metrics.add(fr);
        metrics_added_ = true;
    }

    ApiServer::Impl& s_;
    net::Response& res_;
    MonitorRecord& rec_;
    const Params& p_;
    Api api_;
    bool chat_;
    std::string id_, model_, head_, out_, piece_;
    std::string_view asked_, path_;
    PassBase base_;
    size_t prompt_tokens_;
    int64_t cap_;
    ThinkPlan think_;
    bool one_call_;   // the reply ends after its first call: tool_choice named, or parallel_tool_calls false
    bool engine_ctl_;
    std::unique_ptr<Writer> writer_;
    int64_t created_ = 0;
    StopMatcher stops_;
    chat::Parser parser_;
    text::Utf8Stream utf_;
    bool gone_ = false, ended_ = false, raw_end_token_ = false, progress_sent_ = false;
    Progress last_progress_, read_;
    int64_t generated_ = 0, reasoning_tokens_ = 0;
    SlotId slot_of_ = 0;   // the pass whose slot the monitor record shows
    double first_token_s_ = -1, first_token_ms_ = -1, last_write_ = 0, started_ = 0;
    int64_t first_n_ = -1;                        // generated_ after the first batch of ids (the live rate's start)
    bool taken_ = false, end_counted_ = false;    // /v1/status: count_taken(), count_end()
    bool metrics_added_ = false;                // finish() wrote the /metrics line (else the destructor)
    std::string content_, reasoning_;
    std::vector<Call> calls_;
    std::vector<Pending> pending_;
    Cat last_cat_ = Cat::content;
    uint32_t last_call_ = 0;
    std::string lp_content_, lp_reasoning_;
    std::vector<std::string> lp_calls_;
    // passes and the thinking's end (without the engine's ThinkControl)
    int passes_ = 1;
    Finish total_;
    std::vector<int32_t> kept_, inject_, opening_;
    bool cut_ = false, calls_done_ = false, budget_spent_ = false;
    // one_call: where the reply stands in a call as the ids alone say (engine_api.h call_place: after a call that went
    // out as text it stays in the arguments), and the [TOOL_CALLS] after such calls, held until the next id
    CallPlace place_ = CallPlace::outside;
    bool held_ = false;
    std::optional<TokenInfo> held_info_;
    bool think_calls_ = true;           // RequestSpec::think_calls (start_parser)
    TextCall text_call_;                // RequestSpec::text_call (start_parser; lever 70)
    std::unique_ptr<Job> job_;          // the pass's Sink; the engine writes into it until done
    SlotId sid_ = 0;
    bool job_live_ = false, listed_ = false;   // the engine may still write into job_; sid_ is in s_.active
    bool call_due_ = false;   // require_call: no [TOOL_CALLS] yet
    int64_t thought_ = 0, run_n_ = 0;
    int32_t run_id_ = -1;
};

std::string_view api_path(Api api) {
    switch (api) {
        case Api::completions: return "/v1/completions";
        case Api::messages: return "/v1/messages";
        case Api::responses: return "/v1/responses";
        default: return "/v1/chat/completions";
    }
}

}  // namespace

json::Value ApiServer::Impl::arrange_tools(const json::Value& root, std::vector<json::Member>& members,
                                           std::vector<json::Value>& items) {
    const json::Value& tools = root["tools"];
    if (tools.size() < 2) return root;
    std::vector<std::string_view> names;
    names.reserve(tools.size());
    for (const json::Value& t : tools.items()) {
        const json::Value& fn = t["type"].as_string() == "function" && t["function"].is_object() ? t["function"] : t;
        if (!fn["name"].is_string() || fn["name"].as_string().empty()) return root;   // the encoder refuses it
        names.push_back(fn["name"].as_string());
    }
    const std::vector<size_t> order = tool_order.arrange(names);
    bool same = true;
    for (size_t i = 0; i < order.size(); ++i) same = same && order[i] == i;
    if (same) return root;
    items.clear();
    for (size_t i : order) items.push_back(tools[i]);
    members.assign(root.members().begin(), root.members().end());
    for (json::Member& m : members)
        if (m.key == "tools") m.value = json::Value::array(items);
    return json::Value::object(members);
}

void ApiServer::Impl::generate(net::Request& req, net::Response& res, Api api) {
    const double arrived = unix_now();
    const bool chat = api != Api::completions;
    const std::string_view path = api_path(api);
    std::shared_ptr<MonitorRecord> rec = monitor.open(path, arrived);
    const RecordGuard record_guard(*rec);   // after Generation's destructor: an exception's end is closed in both
    PrepareCount preparing_count(preparing);
    thread_local json::Document doc, translated;
    thread_local chat::Prompt prompt;
    thread_local std::string translated_text;

    auto refuse = [&](int status, std::string_view type, std::string_view message, std::string_view code = {},
                      std::string_view param = {}) {
        const std::string body = api == Api::responses ? responses_error_body(message, type, param, code)
                                                       : error_body(type, message, code, {}, !code.empty());
        preparing_count.done();   // before the answer: a client holding it never finds it still counted
        send_json(res, status, body);
        std::lock_guard lock(rec->mu);
        rec->finished_at = unix_now();
        rec->state = "error";
        rec->http_status = status;
        rec->error = message;
        rec->response.add(body, kMonitorChars);
        if (rec->model.empty()) rec->model = cfg.model_id;
    };

    std::string_view body(req.body.data(), req.body.size());
    const bool empty = body.find_first_not_of(" \t\r\n") == std::string_view::npos;
    static const json::Value kEmptyObject = json::Value::object({});
    if (!empty && !doc.parse(body)) {
        {
            std::lock_guard lock(rec->mu);
            std::string text;
            text::utf8_sanitize(body.substr(0, std::min<size_t>(body.size(), kMonitorChars * 4)), text);
            rec->input.add(text, kMonitorChars);
        }
        const json::Position at = json::locate(body, doc.error().offset);
        refuse(400, "invalid_request_error",
               std::string(json::message(doc.error().code)) + ": line " + std::to_string(at.line) + " column " +
                   std::to_string(at.column) + " (char " + std::to_string(doc.error().offset) + ")");
        return;
    }
    const json::Value& sent = empty ? kEmptyObject : doc.root();
    {
        std::string input;
        JsonStore elided;   // pictures as a short note: the monitor keeps the conversation, not base64
        json::dump(elide_media(sent, elided), input, {.ensure_ascii = false, .indent = std::string_view("  ")});
        std::lock_guard lock(rec->mu);
        rec->input.add(input, kMonitorChars);
        rec->stream = truthy_json(sent["stream"]);
        if (const json::Value* rf = sent.find("response_format")) {
            rec->response_format.clear();
            json::dump(*rf, rec->response_format, {.ensure_ascii = false});
        }
    }
    if (!sent.is_object()) {
        refuse(400, "invalid_request_error", "send a JSON object");
        return;
    }

    // The model: any non-blank name is served; the answer names the served model, the monitor the asked one.
    std::string_view asked = cfg.model_id;
    if (const json::Value* m = sent.find("model"); m && !m->is_null()) {
        const std::string_view name = m->as_string();
        if (!m->is_string() || name.find_first_not_of(" \t\r\n") == std::string_view::npos) {
            if (api == Api::messages) {
                const std::string b = R"({"type": "error", "error": {"type": "not_found_error", "message": "model: )" +
                                      std::string(m->is_string() ? "blank" : "not a string") + "\"}}";
                preparing_count.done();
                send_json(res, 404, b);
                std::lock_guard lock(rec->mu);
                rec->finished_at = unix_now();
                rec->state = "error";
                rec->http_status = 404;
                rec->error = "model";
                return;
            }
            refuse(404, "invalid_request_error", "model: send the name of a served model (" + cfg.model_id + ")",
                   "model_not_found", "model");
            return;
        }
        asked = name;
    }
    {
        std::lock_guard lock(rec->mu);
        rec->model = asked;
    }

    // Messages and Responses become chat requests.
    const json::Value* root = &sent;
    ResponsesInfo rinfo;
    if (api == Api::messages || api == Api::responses) {
        DialectError de;
        translated_text.clear();
        const bool ok = api == Api::messages ? anthropic_to_chat(sent, translated_text, de)
                                             : responses_to_chat(sent, translated_text, rinfo, de);
        if (!ok) {
            refuse(400, "invalid_request_error", de.message, de.code, de.param);
            return;
        }
        json::ParseOptions po;
        po.max_nodes = 1u << 24;
        if (!translated.parse(translated_text, po)) {
            refuse(500, "server_error", "the request could not be rewritten for the chat path");
            return;
        }
        root = &translated.root();
    }

    Params p;
    Fail f;
    if (!read_params(*root, p, f, api)) {
        refuse(f.status, f.type, f.message, f.code, f.param);
        return;
    }

    std::vector<int32_t> ids;
    std::span<const chat::Segment> segments;
    std::vector<int32_t> opening;
    bool forced = false;
    std::vector<json::Member> members;
    std::vector<json::Value> items;
    JsonStore pictures;   // the request with tool results' pictures attached; the prompt's views point into it
    MediaBatch media;
    if (chat) {
        if (api == Api::chat || api == Api::messages) {
            const json::Value& msgs = (*root)["messages"];
            if (!msgs.is_array() || msgs.size() == 0) {
                refuse(400, "invalid_request_error", "messages: send a non-empty list of messages");
                return;
            }
        } else if ((*root)["messages"].size() == 0) {
            refuse(400, "invalid_request_error", "input: send at least one input item", {}, "input");
            return;
        }
        const json::Value arranged = vision.attach_tool_images(arrange_tools(*root, members, items), pictures);
        std::string err;
        if (!encoder.encode(arranged, prompt, &err)) {
            refuse(400, "invalid_request_error", err, {}, api == Api::responses && err.starts_with("tool_choice") ? "tool_choice" : "");
            return;
        }
        if (!prompt.media.empty()) {   // fetch, plan and widen each [IMG] to its rows
            VisionError ve;
            if (!vision.prepare(prompt, tok, media, ve)) {
                refuse(ve.status, ve.status >= 500 ? "server_error" : "invalid_request_error", ve.message, ve.code);
                return;
            }
        }
        ids = prompt.ids;
        segments = prompt.segments;
        // tool_choice named (or required with one tool): the server ends the prompt with the call's opening,
        // [TOOL_CALLS]name[ARGS], so the model writes the arguments at once, without thinking (a Mistral prompt never
        // ends inside the thinking). "required" among several tools: no opening; the model may think and the answer
        // must open with [TOOL_CALLS] (Generation::require_call; 11-chat.md 6.6: vLLM's grammar allows think? calls).
        forced = prompt.tool_choice == chat::ToolChoice::required || prompt.tool_choice == chat::ToolChoice::named;
        if (forced && !prompt.forced_tool.empty()) {
            chat::Encoder::forced_opening_ids(tok, prompt.forced_tool, opening);
            ids.insert(ids.end(), opening.begin(), opening.end());
        }
        std::lock_guard lock(rec->mu);
        rec->tools = monitor_tools(prompt.tools);
    } else {
        const json::Value& pr = (*root)["prompt"];
        std::string_view text;
        if (pr.is_string()) {
            text = pr.as_string();
        } else if (pr.is_array() && pr.size() == 1 && pr[0].is_string()) {
            text = pr[0].as_string();
        } else {
            refuse(400, "invalid_request_error", "prompt: a string or a list of strings (one completion; a list of one is taken)");
            return;
        }
        if (text.empty()) {
            refuse(400, "invalid_request_error", "prompt: send a text that is not empty");
            return;
        }
        // Control-token names in the text ([INST], </s>, ...) become those tokens. Every Mistral prompt starts with
        // <s>: it is added unless the text starts with it (as llama.cpp and mistral-common add it).
        if (!text.starts_with("<s>")) ids.push_back(text::tekken::kBos);
        tok.encode_with_special(text, ids);
    }

    // The context fit: prompt + cap + 8 must fit, and a request is never truncated (S14 2.10).
    const auto P = static_cast<int64_t>(ids.size());
    int64_t cap = p.max_tokens;
    if (P + 8 >= n_ctx) {
        refuse(400, "invalid_request_error",
               "request exceeds the context window: prompt (" + std::to_string(P) +
                   " tokens) leaves no room to answer in the context (" + std::to_string(n_ctx) +
                   "); requests are never truncated. Send a shorter conversation.",
               "context_length_exceeded");
        return;
    }
    if (cap < 0) {
        cap = n_ctx - P - 8;
    } else if (cap > n_ctx || P + cap + 8 > n_ctx) {
        refuse(400, "invalid_request_error",
               "request exceeds the context window: prompt (" + std::to_string(P) + " tokens) + max tokens (" +
                   std::to_string(cap) + ") exceeds the context (" + std::to_string(n_ctx) +
                   "); requests are never truncated. Send a smaller max_tokens (at most " +
                   std::to_string(n_ctx - P - 8) + " here), or a shorter conversation.",
               "context_length_exceeded");
        return;
    }

    // The ends of the thinking (S14 2.8): the answer room keeps a part of the cap for the answer; at the limit the
    // wrap-up closes the thinking. A budget field <= 0 opts out; a positive one below the limit replaces it. The
    // budget counts the tokens between the model's [THINK] and its [/THINK]; the room leaves one token for the
    // [THINK] itself, so with the wrap-up the thinking ends `reserve` tokens before the cap.
    ThinkPlan think;
    const bool call_due = forced && opening.empty();   // tool_choice required among several tools
    if (chat && (!forced || call_due)) {
        think.active = true;
        if (call_due) think.after = {kToolCalls};
        think.close = {kThinkEnd};
        think.loop_tokens = std::max(0, cfg.thinking_loop_tokens);
        // The wrap-up (S14 2.8), Basalt's sentence closed with [/THINK], a text of its own (chat::kWrapUpText).
        std::vector<int32_t> wrap;
        tok.encode(chat::kWrapUpText, wrap);
        wrap.push_back(kThinkEnd);
        const auto wrap_n = static_cast<int64_t>(wrap.size());
        int64_t reserve = 0;
        if (cfg.answer_room < 0)
            reserve = cap < kAnswerRoomMinCap ? 0 : std::min(std::max(kAnswerReserveMin, cap / 4), cap / 2);
        else if (cfg.answer_room > 0)
            reserve = std::min<int64_t>(cfg.answer_room, cap - 1);
        const bool fits = cap - reserve - 1 - wrap_n >= 1;
        think.wrap = fits ? wrap : think.close;
        int64_t budget = p.budget;
        if (reserve > 0 && !(p.budget_explicit && p.budget <= 0)) {
            const int64_t room = cap - reserve - 1 - (fits ? wrap_n : 0);
            if (budget <= 0 || budget > room) budget = room;
        }
        think.budget = std::max<int64_t>(0, budget);
    }

    if (!p.seeded) p.sampling.seed = random_u64();
    {
        std::lock_guard lock(rec->mu);
        rec->seed = p.sampling.seed;
        rec->has_seed = true;
    }

    // The encoder's rows: the embedding cache, the encoder for what it misses. After the context check, so a request
    // that cannot fit never runs the encoder.
    std::vector<MediaRows> media_rows;
    if (!media.spans.empty()) {
        const chat::MediaSpan& last = media.spans.back();
        if (static_cast<int64_t>(last.cell) + int64_t{last.gh} * (last.gw + 1) + 1 > static_cast<int64_t>(ids.size())) {
            refuse(400, "invalid_request_error", "the prompt ends right after an image");
            return;
        }
        VisionError ve;
        if (!vision.rows(media, media_rows, ve, p.cache_prompt)) {
            refuse(ve.status, ve.status >= 500 ? "server_error" : "invalid_request_error", ve.message, ve.code);
            return;
        }
    }

    PassBase base;
    base.ids = std::move(ids);
    base.segments.assign(segments.begin(), segments.end());
    base.sampling = p.sampling;
    base.top_logprobs = (api == Api::chat || api == Api::completions) && p.logprobs ? p.top_logprobs : -1;
    base.cache_salt = std::move(p.cache_salt);
    base.cache_prompt = p.cache_prompt;
    base.media = std::move(media_rows);
    if (!p.prediction.empty()) tok.encode(p.prediction, base.prediction);   // plain text: control-token names stay text
    const int64_t prompt_n = static_cast<int64_t>(base.ids.size());
    std::unique_ptr<Writer> writer;
    if (api == Api::messages) writer = make_anthropic_writer(cfg.model_id, prompt_n);
    else if (api == Api::responses) writer = make_responses_writer(sent, rinfo, cfg.model_id, prompt_n);

    // One call at most: a named choice (Basalt's rule; vLLM's guided arguments make it one), or parallel_tool_calls
    // false. tool_choice required means at least one: the model may write more, as vLLM's grammar for it allows.
    // Without tools (none sent, or tool_choice none) every call goes out as text: nothing to cut.
    const bool one_call = chat && !prompt.tools.empty() &&
                          (prompt.tool_choice == chat::ToolChoice::named || !p.parallel_tool_calls);
    Generation gen(*this, res, *rec, p, api, (chat ? "chatcmpl-" : "cmpl-") + random_hex(24), cfg.model_id, asked,
                   path, std::move(base), cap, std::move(think), one_call, std::move(writer));
    if (chat) gen.start_parser(prompt.tools, opening, forced);
    if (call_due) gen.require_call();
    Result<SlotId> sid = gen.submit_first();
    if (!sid) {
        refuse(503, "server_error", "the engine did not take the request: " + sid.error().message);
        return;
    }
    gen.count_taken();        // before it leaves preparing: never out of both counts
    preparing_count.done();
    gen.run();
}

void ApiServer::Impl::count_tokens(net::Request& req, net::Response& res) {
    json::Document doc, translated;
    const std::string_view body(req.body.data(), req.body.size());
    static const json::Value kEmpty = json::Value::object({});
    const bool empty = body.find_first_not_of(" \t\r\n") == std::string_view::npos;
    if (!empty && !doc.parse(body)) return send_error(res, 400, "invalid_request_error", json::message(doc.error().code));
    const json::Value& sent = empty ? kEmpty : doc.root();
    if (!sent.is_object()) return send_error(res, 400, "invalid_request_error", "send a JSON object");
    std::string text;
    DialectError de;
    if (!anthropic_to_chat(sent, text, de)) return send_error(res, 400, "invalid_request_error", de.message);
    json::ParseOptions po;
    po.max_nodes = 1u << 24;
    if (!translated.parse(text, po)) return send_error(res, 500, "server_error", "the request could not be rewritten");
    std::vector<json::Member> members;
    std::vector<json::Value> items;
    JsonStore pictures;   // the count is of the prompt the generating route renders, tool results' pictures too
    const json::Value arranged = vision.attach_tool_images(arrange_tools(translated.root(), members, items), pictures);
    chat::Prompt prompt;
    std::string err;
    if (!encoder.encode(arranged, prompt, &err)) return send_error(res, 400, "invalid_request_error", err);
    if (!prompt.media.empty()) {   // the image tokens as the model reads them (no encoder run)
        MediaBatch media;
        VisionError ve;
        if (!vision.prepare(prompt, tok, media, ve))
            return send_error(res, ve.status, ve.status >= 500 ? "server_error" : "invalid_request_error", ve.message);
    }
    std::string s;
    JsonOut(s).obj().kv_int("input_tokens", static_cast<int64_t>(prompt.ids.size())).end_obj();
    send_json(res, 200, s);
}

}  // namespace fp4::server
