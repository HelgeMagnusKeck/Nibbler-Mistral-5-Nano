// encoder.cpp - an OpenAI-style chat request to Mistral 5 Nano prompt token ids (tekken v15). Reads the request,
// normalizes the messages as mistral-common's InstructRequestNormalizerV15 does, renders the v15 segments and tokenizes
// each text on its own: control tokens by id, the client's text through a cache keyed by its bytes.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <list>
#include <mutex>
#include <unordered_map>

#include "src/chat/chat.h"
#include "src/chat/hash.h"
#include "src/chat/pytext.h"

namespace fp4::chat {

using json::Value;
namespace tk = text::tekken;

std::string_view effort_name(Effort e) noexcept {
    switch (e) {
        case Effort::off:
        case Effort::low: return "low";
        case Effort::high: return "high";
        case Effort::xhigh: return "max";
    }
    return "high";
}

namespace {

// The segment cache: client text -> its token ids, least recently used out first. Keyed by a 64-bit hash and
// checked against the stored bytes, so a collision costs a tokenization, never a wrong id.
class SegmentCache {
public:
    explicit SegmentCache(size_t budget) : budget_(budget) {}

    bool lookup(uint64_t hash, std::string_view text, std::vector<TokenId>& out) {
        std::lock_guard lock(mu_);
        const auto it = map_.find(hash);
        if (it == map_.end() || it->second->text != text) {
            ++stats_.misses;
            return false;
        }
        lru_.splice(lru_.begin(), lru_, it->second);
        out.insert(out.end(), it->second->ids.begin(), it->second->ids.end());
        ++stats_.hits;
        return true;
    }

    void insert(uint64_t hash, std::string_view text, std::span<const TokenId> ids) {
        const size_t cost = text.size() + ids.size() * sizeof(TokenId) + 96;
        if (cost > budget_ / 4) return;  // one segment may not take over the cache
        std::lock_guard lock(mu_);
        if (const auto it = map_.find(hash); it != map_.end()) {
            stats_.bytes -= it->second->cost;
            lru_.erase(it->second);
            map_.erase(it);
        }
        lru_.push_front(Entry{hash, std::string(text), std::vector<TokenId>(ids.begin(), ids.end()), cost});
        map_.emplace(hash, lru_.begin());
        stats_.bytes += cost;
        while (stats_.bytes > budget_ && !lru_.empty()) {
            const Entry& old = lru_.back();
            stats_.bytes -= old.cost;
            map_.erase(old.hash);
            lru_.pop_back();
            ++stats_.evictions;
        }
        stats_.entries = map_.size();
    }

    CacheStats stats() {
        std::lock_guard lock(mu_);
        stats_.entries = map_.size();
        return stats_;
    }

    void clear() {
        std::lock_guard lock(mu_);
        map_.clear();
        lru_.clear();
        stats_.bytes = 0;
        stats_.entries = 0;
    }

private:
    struct Entry {
        uint64_t hash;
        std::string text;
        std::vector<TokenId> ids;
        size_t cost;
    };
    std::mutex mu_;
    std::list<Entry> lru_;
    std::unordered_map<uint64_t, std::list<Entry>::iterator> map_;
    size_t budget_;
    CacheStats stats_;
};

// Owned text that must not move while the segments point at it: blocks that are never reallocated.
class Arena {
public:
    std::string_view copy(std::string_view s) {
        if (s.empty()) return {};
        if (block_ == blocks_.size() || used_ + s.size() > sizes_[block_]) next(s.size());
        char* p = blocks_[block_].get() + used_;
        std::memcpy(p, s.data(), s.size());
        used_ += s.size();
        return {p, s.size()};
    }
    void reset() {
        block_ = 0;
        used_ = 0;
        if (blocks_.size() > 8) {  // keep a few blocks for the next request
            blocks_.resize(8);
            sizes_.resize(8);
        }
    }

private:
    void next(size_t need) {
        if (block_ < blocks_.size()) ++block_;
        while (block_ < blocks_.size() && sizes_[block_] < need) ++block_;
        if (block_ == blocks_.size()) {
            const size_t size = std::max<size_t>(need, size_t{1} << 16);
            blocks_.push_back(std::make_unique<char[]>(size));
            sizes_.push_back(size);
        }
        used_ = 0;
    }
    std::vector<std::unique_ptr<char[]>> blocks_;
    std::vector<size_t> sizes_;
    size_t block_ = 0, used_ = 0;
};

enum class PartKind : uint8_t { text, think, image };

struct Part {
    PartKind kind;
    bool closed;            // think: false leaves out [/THINK]
    std::string_view text;  // never empty for a text part
    int32_t media = -1;     // image: index into Scratch::media
};

struct Call {
    std::string_view name;
    std::string_view args;   // the arguments as json.dumps(ensure_ascii=False) prints them
    std::string_view id;
};

struct Msg {
    Role role;
    int32_t source;
    uint32_t parts_begin, parts_end;
    uint32_t calls_begin, calls_end;
    std::string_view call_id;   // tool: tool_call_id
    bool prefix;                // assistant: continued by the model, no </s>
    bool plain;                 // assistant: the content was one JSON string
};

struct Seg {
    const char* p;
    uint32_t n;
    TokenId control;   // a control token, or -1 for text
    int32_t turn;      // index into Prompt::turns
    int32_t media = -1;   // an [IMG] placeholder: index into Prompt::media
};

bool truthy(const Value& v) {
    switch (v.type()) {
        case json::Type::null: return false;
        case json::Type::boolean: return v.as_bool();
        case json::Type::number: return v.is_integer() ? (v.as_int64() != 0 || !v.integer_text().empty())
                                                       : v.as_double() != 0.0;
        case json::Type::string: return !v.as_string().empty();
        case json::Type::array:
        case json::Type::object: return v.size() != 0;
    }
    return false;
}

std::string brief(const Value& v) {  // a value for an error sentence, cut short
    std::string s;
    if (v.is_string()) {
        s = "'";
        s += v.as_string().substr(0, 80);
        s += "'";
    } else if (json::dump(v, s, {.ensure_ascii = false}) != json::Errc::ok) {
        s = "?";
    }
    if (s.size() > 120) s.resize(120);
    return s;
}

std::string_view lower_ascii(std::string_view s, char (&buf)[16]) {
    if (s.size() > sizeof buf) return {};
    for (size_t i = 0; i < s.size(); ++i) buf[i] = (s[i] >= 'A' && s[i] <= 'Z') ? static_cast<char>(s[i] + 32) : s[i];
    return {buf, s.size()};
}

// What a client's word for the thinking means before the model's own level is chosen.
enum Level : uint8_t { kUnset, kOff, kMinimal, kLow, kMedium, kHigh, kMax };

struct Thinking {
    bool off = false;
    Level level = kUnset;
};

// One client value for the effort (reasoning_effort and its other spellings).
bool read_effort(const Value& v, Thinking& t, std::string* error) {
    if (v.is_null() || (v.is_string() && v.as_string().empty())) return true;
    if (v.is_bool() && !v.as_bool()) {
        t.off = true;
        return true;
    }
    char buf[16];
    const std::string_view key = v.is_string() ? lower_ascii(py::strip(v.as_string()), buf) : std::string_view();
    static constexpr struct {
        std::string_view word;
        Level level;
    } kWords[] = {{"none", kOff},   {"off", kOff},     {"minimal", kMinimal}, {"disabled", kOff}, {"false", kOff},
                  {"no_think", kOff}, {"low", kLow},   {"medium", kMedium},   {"high", kHigh},    {"xhigh", kMax},
                  {"max", kMax},    {"maximum", kMax}};
    for (const auto& w : kWords) {
        if (w.word != key) continue;
        if (w.level == kOff) t.off = true;
        else t.level = w.level;
        return true;
    }
    *error = "unknown reasoning effort " + brief(v) + ": use low, high or max (none, minimal, medium and xhigh are "
             "mapped onto these)";
    return false;
}

// The client's thinking level from every field that may carry it (OpenAI, Responses, llama.cpp, vLLM spellings).
bool resolve_thinking(const Value& req, Effort default_effort, Effort& effort, std::string* error) {
    Thinking t;
    if (const Value& b = req["reasoning_budget"]; !b.is_null()) {   // llama.cpp's reasoning_budget
        const bool whole = b.is_integer() || (b.is_real() && std::floor(b.as_double()) == b.as_double());
        if (!whole) {
            *error = "reasoning_budget: expected a whole number (0 = least thinking, -1 = most), not " + brief(b);
            return false;
        }
        const double n = b.as_double();
        if (n == 0) t.off = true;
        else t.level = n < 0 ? kMax : n <= 2048 ? kLow : n <= 8192 ? kMedium : kHigh;
    }
    const Value& reasoning = req["reasoning"];   // the Responses-style {"effort", "enabled"}, an object or nothing
    const Value& word = truthy(req["reasoning_effort"]) ? req["reasoning_effort"] : reasoning["effort"];
    if (!read_effort(word, t, error)) return false;
    const Value& enabled = reasoning["enabled"];
    if (enabled.is_bool() && !enabled.as_bool()) t.off = true;
    const Value& top = req["enable_thinking"];
    if (top.is_bool() && !top.as_bool()) t.off = true;
    const Value& kw = req["chat_template_kwargs"];
    if (!kw.is_null() && !kw.is_object()) {
        *error = "chat_template_kwargs must be an object";
        return false;
    }
    if (const Value* e = kw.find("reasoning_effort")) {
        if (!read_effort(*e, t, error)) return false;
    }
    if (const Value* e = kw.find("enable_thinking"); e && !kw.find("thinking") && !truthy(*e)) t.off = true;
    else if (const Value* th = kw.find("thinking"); th && !truthy(*th)) t.off = true;
    if (t.off || t.level == kMinimal) effort = Effort::off;   // the model's least is "low"
    else if (t.level == kLow) effort = Effort::low;
    else if (t.level == kMedium || t.level == kHigh) effort = Effort::high;
    else if (t.level == kMax) effort = Effort::xhigh;
    else effort = default_effort;
    return true;
}

const char* role_name(Role r) {
    switch (r) {
        case Role::system: return "system";
        case Role::user: return "user";
        case Role::assistant: return "assistant";
        case Role::tool: return "tool";
    }
    return "?";
}

}  // namespace

struct Prompt::Scratch {
    Arena arena;
    std::string tmp;
    json::Document args_doc;
    std::vector<Msg> raw_msgs, msgs;     // as sent, and normalized
    std::vector<Part> raw_parts, parts;
    std::vector<Media> media;            // image parts as read (Prompt::media takes them in prompt order)
    int32_t message = 0;                 // the message read_content reads
    std::vector<Call> calls;
    std::vector<Seg> segs;
    std::vector<std::string_view> pieces;       // text being joined
    std::vector<std::string_view> latest_ids;   // call ids since the last tool run
    std::unordered_map<std::string_view, size_t> rank;   // call id -> its last position in latest_ids
    std::string_view tools_json, settings_json;
    std::vector<std::array<json::Member, 3>> fn_members;
    std::vector<std::array<json::Member, 2>> tool_members;
    std::vector<Value> tool_items;
};

Prompt::Prompt() = default;
Prompt::~Prompt() = default;
Prompt::Prompt(Prompt&&) noexcept = default;
Prompt& Prompt::operator=(Prompt&&) noexcept = default;

struct Encoder::Impl {
    const text::Tokenizer& tok;
    EncoderOptions opt;
    mutable SegmentCache cache;

    Impl(const text::Tokenizer& t, const EncoderOptions& o) : tok(t), opt(o), cache(o.cache_bytes) {}

    bool read_request(const Value& req, Prompt& out, std::string* error) const;
    bool read_message(const Value& m, int32_t index, Prompt::Scratch& s, std::string* error) const;
    bool read_content(const Value& content, Role role, Prompt::Scratch& s, std::string* error) const;
    bool read_calls(const Value& calls, Prompt::Scratch& s, std::string* error) const;
    bool read_tools(const Value& req, Prompt& out, std::string* error) const;
    bool read_settings(const Value& req, Prompt& out, std::string* error) const;
    void normalize(Prompt::Scratch& s) const;
    void join(Prompt::Scratch& s, size_t first, size_t last) const;
    void render(Prompt& out) const;
    void tokenize(Prompt& out, const EncodeOptions& eo) const;
};

Encoder::Encoder(const text::Tokenizer& tok, const EncoderOptions& options)
    : impl_(std::make_unique<Impl>(tok, options)) {}
Encoder::~Encoder() = default;

CacheStats Encoder::cache_stats() const { return impl_->cache.stats(); }
void Encoder::clear_cache() { impl_->cache.clear(); }

std::string Encoder::forced_opening(std::string_view name) {
    std::string s = "[TOOL_CALLS]";
    if (!name.empty()) {
        s += name;
        s += "[ARGS]";
    }
    return s;
}

void Encoder::forced_opening_ids(const text::Tokenizer& tok, std::string_view name, std::vector<TokenId>& out) {
    out.push_back(tk::kToolCalls);
    if (name.empty()) return;
    tok.encode(name, out);
    out.push_back(tk::kArgs);
}

// Content: a string; a list of parts (text parts; thinking parts in an assistant message; images refused; other kinds
// dropped); one part object; null. A number or boolean is written as JSON. Empty text adds no part.
bool Encoder::Impl::read_content(const Value& content, Role role, Prompt::Scratch& s, std::string* error) const {
    const auto text = [&](std::string_view t) {
        if (!t.empty()) s.raw_parts.push_back({PartKind::text, true, t});
    };
    if (content.is_null()) return true;
    if (content.is_string()) {
        text(content.as_string());
        return true;
    }
    if (content.is_bool() || content.is_number()) {
        s.tmp.clear();
        json::dump(content, s.tmp, {.ensure_ascii = false});
        text(s.arena.copy(s.tmp));
        return true;
    }
    std::span<const Value> items = content.items();
    if (content.is_object()) items = {&content, 1};
    uint32_t part_index = 0;
    for (const Value& part : items) {
        const uint32_t pi = part_index++;
        if (part.is_string()) {   // a bare string part is text
            text(part.as_string());
            continue;
        }
        if (!part.is_object()) continue;
        const Value& type = part["type"];
        const std::string_view t = type.as_string();
        if (type.is_null() || t == "text" || t == "input_text" || t == "output_text") {
            const Value& v = part["text"];
            if (!v.is_null() && !v.is_string()) {
                *error = "content text must be a string";
                return false;
            }
            text(v.as_string());
        } else if (t == "thinking") {
            if (role != Role::assistant) {
                *error = std::string("a thinking part may only stand in an assistant message, not in a ") +
                         role_name(role) + " message";
                return false;
            }
            const Value& v = part["thinking"];
            const Value& closed = part["closed"];
            if (!v.is_string() || (!closed.is_null() && !closed.is_bool())) {
                *error = "a thinking part needs \"thinking\": a string (and \"closed\": true or false)";
                return false;
            }
            s.raw_parts.push_back({PartKind::think, closed.is_null() || closed.as_bool(), v.as_string()});
        } else if (t == "image_url" || t == "input_image" || t == "image") {
            if (role == Role::assistant || role == Role::system) {
                *error = std::string("an image may stand in a user message or a tool result, not in ") +
                         (role == Role::assistant ? "an assistant" : "a system") + " message";
                return false;
            }
            Media m;
            m.kind = MediaKind::image;
            m.message = static_cast<uint32_t>(s.message);
            m.part = pi;
            m.value = part;
            s.raw_parts.push_back({PartKind::image, true, {}, static_cast<int32_t>(s.media.size())});
            s.media.push_back(m);
        } else if (t == "video_url" || t == "input_video" || t == "video") {
            *error = "this model reads images, not videos";
            return false;
        }
    }
    return true;
}

// An earlier reply's calls. Arguments as mistral-common normalizes them: null or "" -> {}; a string that is JSON ->
// that value; any other string -> the string itself (written as a JSON string); a value -> itself. Printed later as
// json.dumps(ensure_ascii=False) prints them.
bool Encoder::Impl::read_calls(const Value& calls, Prompt::Scratch& s, std::string* error) const {
    if (!truthy(calls)) return true;
    if (!calls.is_array()) {
        *error = "tool_calls must be a list of objects";
        return false;
    }
    for (const Value& c : calls.items()) {
        if (!c.is_object()) {
            *error = "tool_calls must be a list of objects";
            return false;
        }
        const Value* fn = c.find("function");
        if (fn == nullptr) fn = &c;
        if (!fn->is_object()) {
            *error = "tool_calls must be a list of objects (each with a \"function\" object)";
            return false;
        }
        const Value& name = (*fn)["name"];
        if (!name.is_string() || name.as_string().empty()) {
            *error = "each tool call must have a string name";
            return false;
        }
        const Value* args = fn->find("arguments");
        s.tmp.clear();
        if (args == nullptr || args->is_null() || (args->is_string() && args->as_string().empty())) {
            s.tmp = "{}";
        } else if (args->is_string()) {
            const std::string_view text = args->as_string();
            const bool parsed = s.args_doc.parse(text) &&
                                json::dump(s.args_doc.root(), s.tmp, {.ensure_ascii = false}) == json::Errc::ok;
            if (!parsed) {
                s.tmp.clear();
                json::dump(Value::string(text), s.tmp, {.ensure_ascii = false});
            }
        } else if (json::dump(*args, s.tmp, {.ensure_ascii = false}) != json::Errc::ok) {
            *error = "tool call arguments cannot be written as JSON";
            return false;
        }
        s.calls.push_back({name.as_string(), s.arena.copy(s.tmp), c["id"].as_string()});
    }
    return true;
}

bool Encoder::Impl::read_message(const Value& m, int32_t index, Prompt::Scratch& s, std::string* error) const {
    if (!m.is_object()) {
        *error = "messages must be a list of objects";
        return false;
    }
    const std::string_view role = m["role"].as_string();
    Msg msg{};
    msg.source = index;
    if (role == "system" || role == "developer") msg.role = Role::system;
    else if (role == "user") msg.role = Role::user;
    else if (role == "assistant") msg.role = Role::assistant;
    else if (role == "tool") msg.role = Role::tool;
    else {
        *error = role.empty() ? std::string("each message must have a string role")
                              : "unsupported message role: '" + std::string(role.substr(0, 40)) +
                                    "', expected ('system', 'user', 'assistant', 'tool')";
        return false;
    }
    msg.parts_begin = static_cast<uint32_t>(s.raw_parts.size());
    s.message = index;
    msg.calls_begin = msg.calls_end = static_cast<uint32_t>(s.calls.size());
    if (msg.role == Role::assistant) {
        // Past thinking as reasoning_content (SGLang) or reasoning (vLLM): a closed thinking part before the content.
        // A string, a list of text parts, or any other value as JSON; both fields must agree.
        const Value* fields[2] = {m.find("reasoning_content"), m.find("reasoning")};
        std::string_view thought;
        bool have = false;
        for (const Value* r : fields) {
            if (r == nullptr || r->is_null()) continue;
            std::string_view v;
            if (r->is_string()) {
                v = r->as_string();
            } else {
                s.tmp.clear();
                if (r->is_array()) {
                    for (const Value& p : r->items()) {
                        if (p.is_string()) s.tmp += p.as_string();
                        else if (p.is_object() && (p["type"].is_null() || p["type"].as_string() == "text")) s.tmp += p["text"].as_string();
                        else json::dump(p, s.tmp, {.ensure_ascii = false});
                    }
                } else {
                    json::dump(*r, s.tmp, {.ensure_ascii = false});
                }
                v = s.arena.copy(s.tmp);
            }
            if (have && v != thought) {
                *error = "an assistant message has both reasoning_content and reasoning, and they differ";
                return false;
            }
            thought = v;
            have = true;
        }
        if (!thought.empty()) s.raw_parts.push_back({PartKind::think, true, thought});
        const size_t first_content = s.raw_parts.size();
        const Value& content = m["content"];
        if (!read_content(content, msg.role, s, error)) return false;
        if (!thought.empty())
            for (size_t k = first_content; k < s.raw_parts.size(); ++k)
                if (s.raw_parts[k].kind == PartKind::think) {
                    *error = "an assistant message has its thinking both in reasoning_content (or reasoning) and as "
                             "a thinking part of its content";
                    return false;
                }
        msg.plain = content.is_string();
        msg.prefix = m["prefix"].is_bool() && m["prefix"].as_bool();
        if (!read_calls(m["tool_calls"], s, error)) return false;
        msg.calls_end = static_cast<uint32_t>(s.calls.size());
    } else {
        if (!read_content(m["content"], msg.role, s, error)) return false;
    }
    msg.parts_end = static_cast<uint32_t>(s.raw_parts.size());
    if (msg.role == Role::tool) msg.call_id = m["tool_call_id"].as_string();
    s.raw_msgs.push_back(msg);
    return true;
}

// Tools: each shown as {"type": "function", "function": {"name", "description", "parameters"}} in this key order,
// description "" and parameters {} when missing; a bare function object is taken as well.
bool Encoder::Impl::read_tools(const Value& req, Prompt& out, std::string* error) const {
    const Value& tools = req["tools"];
    if (!truthy(tools)) return true;
    static constexpr std::string_view kShape =
        "{\"type\": \"function\", \"function\": {\"name\": ..., \"description\": ..., \"parameters\": {...}}}";
    if (!tools.is_array()) {
        *error = "tools must be a list of tool objects, each " + std::string(kShape);
        return false;
    }
    for (size_t i = 0; i < tools.size(); ++i) {
        const Value& t = tools[i];
        if (!t.is_object()) {
            *error = "tools must be a list of tool objects, each " + std::string(kShape);
            return false;
        }
        const bool wrapped = t["type"].as_string() == "function";
        const Value* fn = wrapped ? t.find("function") : nullptr;
        if (fn == nullptr) fn = &t;
        const Value& name = (*fn)["name"];
        if (!fn->is_object() || !name.is_string() || name.as_string().empty()) {
            *error = "tools[" + std::to_string(i) + "] has no name: each tool must be " + std::string(kShape);
            return false;
        }
        const Value& params = (*fn)["parameters"];
        const Value& desc = (*fn)["description"];
        if (!params.is_null() && !params.is_object()) {
            *error = "tools[" + std::to_string(i) + "] (" + std::string(name.as_string().substr(0, 60)) +
                     "): \"parameters\" must be an object (the JSON schema of its parameters)";
            return false;
        }
        if (!desc.is_null() && !desc.is_string()) {
            *error = "tools[" + std::to_string(i) + "] (" + std::string(name.as_string().substr(0, 60)) +
                     "): \"description\" must be a string";
            return false;
        }
        out.tools.push_back({name.as_string(), *fn});
    }
    return true;
}

// The settings JSON: {"json_schema": S, "reasoning_effort": E} with sorted keys, json_schema only for a JSON
// response format.
bool Encoder::Impl::read_settings(const Value& req, Prompt& out, std::string* error) const {
    Prompt::Scratch& s = *out.scratch;
    static constexpr json::Member kObject[1] = {{"type", Value::string("object")}};
    static constexpr json::Member kArray[1] = {{"type", Value::string("array")}};
    const Value any_of[2] = {Value::object(kObject), Value::object(kArray)};
    const json::Member json_object[1] = {{"anyOf", Value::array(any_of)}};
    Value schema;   // null: none
    const Value& rf = req["response_format"];
    if (!rf.is_null()) {
        const std::string_view type = rf["type"].as_string();
        if (!rf.is_object() || type.empty()) {
            *error = "response_format: expected {\"type\": \"text\" | \"json_object\" | \"json_schema\"}";
            return false;
        }
        if (type == "json_object") {
            schema = Value::object(json_object);
        } else if (type == "json_schema") {
            const Value& js = rf["json_schema"];
            const Value* sc = js.find("schema");
            if (sc == nullptr || !(sc->is_object() || sc->is_bool())) {
                *error = "response_format: json_schema needs \"schema\": a JSON schema object";
                return false;
            }
            schema = *sc;
        } else if (type != "text") {
            *error = "response_format: unknown type " + brief(rf["type"]) + "; use text, json_object or json_schema";
            return false;
        }
    }
    json::Member members[2];
    size_t n = 0;
    if (!schema.is_null()) members[n++] = {"json_schema", schema};
    members[n++] = {"reasoning_effort", Value::string(effort_name(out.effort))};
    s.tmp.clear();
    if (json::dump(Value::object(std::span<const json::Member>(members, n)), s.tmp, {.ensure_ascii = false}) !=
        json::Errc::ok) {
        *error = "response_format: the schema cannot be written as JSON";
        return false;
    }
    s.settings_json = s.arena.copy(s.tmp);
    return true;
}

bool Encoder::Impl::read_request(const Value& req, Prompt& out, std::string* error) const {
    Prompt::Scratch& s = *out.scratch;
    if (!req.is_object()) {
        *error = "send a JSON object";
        return false;
    }
    if (!resolve_thinking(req, opt.default_effort, out.effort, error)) return false;
    if (!read_tools(req, out, error)) return false;
    if (!read_settings(req, out, error)) return false;

    // tool_choice: "none" takes the tools out of the prompt (nothing else keeps the model from calling them); "required"
    // and a named tool are checked here, the server writes the opening of the forced call (forced_opening).
    const Value& choice = req["tool_choice"];
    std::string_view name;
    bool ok = true;
    if (choice.is_null() || choice.as_string() == "auto") out.tool_choice = ToolChoice::automatic;
    else if (choice.as_string() == "none") out.tool_choice = ToolChoice::none;
    else if (choice.as_string() == "required" || choice.as_string() == "any") out.tool_choice = ToolChoice::required;
    else if (choice.is_object()) {
        const std::string_view kind = choice["type"].as_string();
        if (kind == "auto") out.tool_choice = ToolChoice::automatic;
        else if (kind == "none") out.tool_choice = ToolChoice::none;
        else if (kind == "any" || kind == "required") out.tool_choice = ToolChoice::required;
        else if (kind == "function" || kind == "tool" || kind == "custom") {
            name = choice["function"]["name"].as_string();
            if (name.empty()) name = choice["name"].as_string();
            if (name.empty()) {
                *error = "tool_choice: a named choice needs the tool's name";
                return false;
            }
            if (const std::string_view space = choice["namespace"].as_string(); !space.empty()) {
                s.tmp.assign(space).append(".").append(name);
                name = s.arena.copy(s.tmp);
            }
            out.tool_choice = ToolChoice::named;
        } else ok = false;
    } else ok = false;
    if (!ok) {
        *error = "tool_choice: unsupported value " + brief(choice) +
                 "; use auto, none, required (Anthropic: any) or a named tool";
        return false;
    }
    if (out.tool_choice == ToolChoice::none) out.tools.clear();
    if (out.tool_choice == ToolChoice::required) {
        if (out.tools.empty()) {
            *error = "tool_choice: required needs at least one tool in the request";
            return false;
        }
        if (out.tools.size() == 1) out.forced_tool = out.tools[0].name;
    } else if (out.tool_choice == ToolChoice::named) {
        if (std::none_of(out.tools.begin(), out.tools.end(), [&](const ToolSpec& t) { return t.name == name; })) {
            *error = "tool_choice: the request has no tool named '" + std::string(name.substr(0, 80)) + "'";
            return false;
        }
        out.forced_tool = name;
    }

    // the tools JSON, once
    if (!out.tools.empty()) {
        s.fn_members.resize(out.tools.size());
        s.tool_members.resize(out.tools.size());
        s.tool_items.resize(out.tools.size());
        for (size_t i = 0; i < out.tools.size(); ++i) {
            const Value& fn = out.tools[i].function;
            const Value& params = fn["parameters"];
            static constexpr std::span<const json::Member> kNoMembers;
            s.fn_members[i] = {json::Member{"name", Value::string(out.tools[i].name)},
                               json::Member{"description", Value::string(fn["description"].as_string())},
                               json::Member{"parameters", params.is_object() ? params : Value::object(kNoMembers)}};
            s.tool_members[i] = {json::Member{"type", Value::string("function")},
                                 json::Member{"function", Value::object(s.fn_members[i])}};
            s.tool_items[i] = Value::object(s.tool_members[i]);
        }
        s.tmp.clear();
        if (json::dump(Value::array(s.tool_items), s.tmp, {.ensure_ascii = false}) != json::Errc::ok) {
            *error = "tools: a parameter schema cannot be written as JSON";
            return false;
        }
        s.tools_json = s.arena.copy(s.tmp);
    }

    const Value& messages = req["messages"];
    if (!messages.is_array() || messages.size() == 0) {
        *error = "messages: send a non-empty list of messages";
        return false;
    }
    for (size_t i = 0; i < messages.size(); ++i)
        if (!read_message(messages[i], static_cast<int32_t>(i), s, error)) return false;
    // A last assistant message is continued (Anthropic's prefill; mistral-common asks for prefix: true and refuses it
    // otherwise). With calls it would leave them unanswered.
    Msg& last = s.raw_msgs.back();
    if (last.role == Role::assistant) {
        if (last.calls_end != last.calls_begin) {
            *error = "the last message is an assistant message with tool calls: send their results as tool messages "
                     "after it";
            return false;
        }
        last.prefix = true;
    }
    normalize(s);
    return true;
}

// The text parts of raw messages [first, last) joined as InstructRequestNormalizerV15 joins them: parts of one message
// with "", messages with "\n\n" between two texts; a thinking part ends the text before it and stands on its own.
void Encoder::Impl::join(Prompt::Scratch& s, size_t first, size_t last) const {
    std::vector<std::string_view>& cur = s.pieces;
    cur.clear();
    const auto flush = [&] {
        if (cur.empty()) return;
        std::string_view t = cur[0];
        if (cur.size() > 1) {
            s.tmp.clear();
            for (std::string_view p : cur) s.tmp += p;
            t = s.arena.copy(s.tmp);
        }
        s.parts.push_back({PartKind::text, true, t});
        cur.clear();
    };
    for (size_t i = first; i < last; ++i) {
        const Msg& m = s.raw_msgs[i];
        bool new_msg = !cur.empty();
        for (uint32_t p = m.parts_begin; p < m.parts_end; ++p) {
            const Part& part = s.raw_parts[p];
            if (part.kind == PartKind::text) {
                if (new_msg && !cur.empty()) cur.push_back("\n\n");
                cur.push_back(part.text);
                new_msg = false;
            } else {
                flush();
                s.parts.push_back(part);
            }
        }
    }
    flush();
}

// mistral_common's _maybe_put_image_first, which v15 runs on a user turn's and a tool result's parts: texts and then
// one picture put the picture first. Parts [begin, end) of s.parts.
static void image_first(std::vector<Part>& parts, uint32_t begin, uint32_t end) {
    if (end - begin < 2 || parts[end - 1].kind != PartKind::image) return;
    for (uint32_t p = begin; p + 1 < end; ++p)
        if (parts[p].kind != PartKind::text) return;
    std::rotate(parts.begin() + begin, parts.begin() + end - 1, parts.begin() + end);
}

// InstructRequestNormalizerV15: runs of one role become one message (system and tool messages stay one each); a run
// of tool results is sorted into the order of the calls since the previous run (ids not found last, stable).
void Encoder::Impl::normalize(Prompt::Scratch& s) const {
    const std::vector<Msg>& raw = s.raw_msgs;
    s.latest_ids.clear();
    for (size_t i = 0; i < raw.size();) {
        const Role role = raw[i].role;
        size_t j = i + 1;
        while (j < raw.size() && raw[j].role == role) ++j;
        if (role == Role::system || role == Role::tool) {
            const size_t begin = s.msgs.size();
            for (size_t k = i; k < j; ++k) {
                Msg m = raw[k];
                m.parts_begin = static_cast<uint32_t>(s.parts.size());
                join(s, k, k + 1);
                m.parts_end = static_cast<uint32_t>(s.parts.size());
                if (role == Role::tool) image_first(s.parts, m.parts_begin, m.parts_end);
                s.msgs.push_back(m);
            }
            if (role == Role::tool) {
                // a repeated id ranks by its last call, as Python's {id: position} keeps the last one; a map keeps
                // thousands of results after thousands of calls from costing their product
                s.rank.clear();
                for (size_t k = 0; k < s.latest_ids.size(); ++k) s.rank[s.latest_ids[k]] = k;
                const auto rank = [&](std::string_view id) {
                    const auto it = s.rank.find(id);
                    return it == s.rank.end() ? std::numeric_limits<size_t>::max() : it->second;
                };
                std::stable_sort(s.msgs.begin() + static_cast<ptrdiff_t>(begin), s.msgs.end(),
                                 [&](const Msg& a, const Msg& b) { return rank(a.call_id) < rank(b.call_id); });
                s.latest_ids.clear();
            }
        } else {
            Msg m = raw[i];
            m.parts_begin = static_cast<uint32_t>(s.parts.size());
            join(s, i, j);
            m.parts_end = static_cast<uint32_t>(s.parts.size());
            if (role == Role::user) image_first(s.parts, m.parts_begin, m.parts_end);
            if (role == Role::assistant) {
                m.calls_begin = raw[i].calls_begin;   // the run's calls are consecutive in s.calls
                m.calls_end = raw[j - 1].calls_end;
                m.plain = j - i == 1 && raw[i].plain;
                for (size_t k = i; k < j; ++k) m.prefix = m.prefix || raw[k].prefix;
                for (uint32_t c = m.calls_begin; c < m.calls_end; ++c) s.latest_ids.push_back(s.calls[c].id);
            }
            s.msgs.push_back(m);
        }
        i = j;
    }
}

// The v15 grammar (11-chat.md section 5): <s>, then per message its segments; tools and settings before the first
// user message; no generation prompt.
void Encoder::Impl::render(Prompt& out) const {
    Prompt::Scratch& s = *out.scratch;
    std::vector<Seg>& segs = s.segs;
    int32_t turn = -1;
    const auto control = [&](TokenId id) {
        const std::string_view name = tok.token_bytes(id);
        segs.push_back({name.data(), static_cast<uint32_t>(name.size()), id, turn});
    };
    const auto data = [&](std::string_view t) {
        if (!t.empty()) segs.push_back({t.data(), static_cast<uint32_t>(t.size()), -1, turn});
    };
    const auto begin_turn = [&](int32_t message, Role role) {
        out.turns.push_back({message, role, 0, 0});
        turn = static_cast<int32_t>(out.turns.size()) - 1;
    };
    const auto texts = [&](const Msg& m) {
        for (uint32_t p = m.parts_begin; p < m.parts_end; ++p) {
            const Part& part = s.parts[p];
            if (part.kind == PartKind::image) {   // one [IMG] for now; the server widens it (media.h)
                const std::string_view name = tok.token_bytes(tk::kImg);
                segs.push_back({name.data(), static_cast<uint32_t>(name.size()), tk::kImg, turn,
                                static_cast<int32_t>(out.media.size())});
                out.media.push_back(s.media[static_cast<size_t>(part.media)]);
            } else {
                data(part.text);
            }
        }
    };

    begin_turn(kServerTurn, Role::system);
    control(tk::kBos);
    bool first_user = true;
    for (const Msg& m : s.msgs) {
        if (m.role == Role::user && first_user) {
            first_user = false;
            begin_turn(kServerTurn, Role::system);
            if (!s.tools_json.empty()) {
                control(tk::kTools);
                data(s.tools_json);
                control(tk::kToolsEnd);
            }
            control(tk::kSettings);
            data(s.settings_json);
            control(tk::kSettingsEnd);
        }
        begin_turn(m.source, m.role);
        switch (m.role) {
            case Role::system:
                control(tk::kSystem);
                texts(m);
                control(tk::kSystemEnd);
                break;
            case Role::user:
                control(tk::kInst);
                texts(m);
                control(tk::kInstEnd);
                break;
            case Role::tool:
                control(tk::kToolResults);
                texts(m);
                control(tk::kToolResultsEnd);
                break;
            case Role::assistant:
                for (uint32_t p = m.parts_begin; p < m.parts_end; ++p) {
                    const Part& part = s.parts[p];
                    if (part.kind == PartKind::think) {
                        control(tk::kThink);
                        if (part.text.ends_with(kWrapUpText)) {   // as the model saw it (chat.h)
                            data(part.text.substr(0, part.text.size() - kWrapUpText.size()));
                            data(kWrapUpText);
                        } else {
                            data(part.text);
                        }
                        if (part.closed) control(tk::kThinkEnd);
                        continue;
                    }
                    std::string_view t = part.text;
                    if (m.prefix && m.plain)   // the model goes on from here: trailing spaces (only U+0020) go
                        while (!t.empty() && t.back() == ' ') t.remove_suffix(1);
                    data(t);
                }
                for (uint32_t c = m.calls_begin; c < m.calls_end; ++c) {
                    control(tk::kToolCalls);
                    data(s.calls[c].name);
                    control(tk::kArgs);
                    data(s.calls[c].args);
                }
                if (!m.prefix) control(tk::kEos);
                break;
        }
    }
}

void Encoder::Impl::tokenize(Prompt& out, const EncodeOptions& eo) const {
    const Prompt::Scratch& s = *out.scratch;
    size_t text_bytes = 0;
    for (const Seg& g : s.segs) text_bytes += g.n;
    if (eo.want_text) out.text.reserve(text_bytes);
    uint32_t at = 0;
    for (const Seg& g : s.segs) {
        const std::string_view t(g.p, g.n);
        const uint32_t begin = static_cast<uint32_t>(out.ids.size());
        if (g.control >= 0) {
            if (g.media >= 0) out.media[static_cast<size_t>(g.media)].token = begin;
            out.ids.push_back(g.control);
        } else if (t.size() < opt.cache_min_bytes) {
            tok.encode(t, out.ids);
        } else {
            const uint64_t h = hash64(t.data(), t.size());
            if (cache.lookup(h, t, out.ids)) {
                out.cached_bytes += g.n;
            } else {
                tok.encode(t, out.ids);
                cache.insert(h, t, std::span<const TokenId>(out.ids).subspan(begin));
            }
        }
        const uint32_t end = static_cast<uint32_t>(out.ids.size());
        out.segments.push_back({begin, end, at, at + g.n, g.control >= 0});
        at += g.n;
        if (eo.want_text) out.text.append(t);
        Turn& turn = out.turns[static_cast<size_t>(g.turn)];
        if (turn.token_end == 0) turn.token_begin = begin;
        turn.token_end = end;
    }
    // a turn without tokens (an empty continued assistant message) sits where the one before it ended
    uint32_t prev = 0;
    for (Turn& t : out.turns) {
        if (t.token_end == 0) t.token_begin = t.token_end = prev;
        prev = t.token_end;
    }
}

bool Encoder::encode(const json::Value& request, Prompt& out, std::string* error, const EncodeOptions& eo) const {
    if (!out.scratch) out.scratch = std::make_unique<Prompt::Scratch>();
    Prompt::Scratch& s = *out.scratch;
    s.arena.reset();
    s.raw_msgs.clear();
    s.msgs.clear();
    s.raw_parts.clear();
    s.parts.clear();
    s.media.clear();
    s.calls.clear();
    s.segs.clear();
    s.tools_json = s.settings_json = {};
    out.ids.clear();
    out.turns.clear();
    out.segments.clear();
    out.media.clear();
    out.tools.clear();
    out.text.clear();
    out.effort = impl_->opt.default_effort;
    out.preserve_thinking = true;
    out.tool_choice = ToolChoice::automatic;
    out.forced_tool = {};
    out.cached_bytes = 0;
    std::string dummy;
    if (!impl_->read_request(request, out, error ? error : &dummy)) return false;
    impl_->render(out);
    impl_->tokenize(out, eo);
    return true;
}

}  // namespace fp4::chat
