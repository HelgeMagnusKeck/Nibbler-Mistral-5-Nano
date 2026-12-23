// dialects.cpp - Anthropic Messages and OpenAI Responses requests rewritten as chat requests (dialects.h). The rules
// follow what Basalt 0.7.1's front end does with these families (serve/frontend.py anthropic_to_messages,
// serve/api/responses.py input_messages and request_tools), so a request renders the prompt Basalt renders.
#include "src/server/dialects.h"

#include <algorithm>
#include <string>

#include "src/server/util.h"

namespace fp4::server {

namespace {

constexpr std::string_view kSamplingKeys[] = {"temperature",       "top_p",           "top_k",
                                              "min_p",             "seed",            "presence_penalty",
                                              "frequency_penalty", "repetition_penalty"};
// Fields of the chat path that also mean something here and keep their names (thinking budgets, extensions).
constexpr std::string_view kPassKeys[] = {"model",
                                          "stream",
                                          "return_progress",
                                          "timings_per_token",
                                          "reasoning_budget_tokens",
                                          "thinking_budget_tokens",
                                          "chat_template_kwargs",
                                          "enable_thinking",
                                          "reasoning_budget",
                                          "cache_salt",
                                          "cache_prompt"};

bool fail(DialectError& e, std::string message, std::string param = {}, std::string code = {}) {
    e.message = std::move(message);
    e.param = std::move(param);
    e.code = std::move(code);
    return false;
}

std::string brief(const json::Value& v) {
    std::string s;
    json::dump(v, s, {.ensure_ascii = false});
    if (s.size() > 120) s = s.substr(0, 117) + "...";
    return s;
}

std::string_view type_name(const json::Value& v) {
    switch (v.type()) {
        case json::Type::null: return "NoneType";
        case json::Type::boolean: return "bool";
        case json::Type::number: return v.is_integer() ? "int" : "float";
        case json::Type::string: return "str";
        case json::Type::array: return "list";
        default: return "dict";
    }
}

void pass_keys(JsonOut& j, const json::Value& req) {
    for (std::string_view k : kPassKeys)
        if (const json::Value* v = req.find(k)) j.key(k).value(*v);
    for (std::string_view k : kSamplingKeys)
        if (const json::Value* v = req.find(k)) j.key(k).value(*v);
}

bool is_media_type(std::string_view t) {
    return t == "image_url" || t == "input_image" || t == "image" || t == "video_url" || t == "input_video" ||
           t == "video";
}

// An image_url part, the shape the encoder and the vision path read (vision.cpp also reads the others).
void image_url_part(JsonOut& j, std::string_view url) {
    j.obj().kv("type", "image_url").key("image_url").obj().kv("url", url).end_obj().end_obj();
}

constexpr std::string_view kBase64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
constexpr std::string_view kEncryptedPrefix = "basalt.r1:";   // Basalt's form, so a history moves between both

}  // namespace

std::string pin_billing_stamp(std::string_view system) {
    constexpr std::string_view kHeader = "x-anthropic-billing-header:";
    if (!system.starts_with(kHeader)) return std::string(system);
    std::string s(system);
    if (const size_t cch = system.find("cch=", kHeader.size()); cch != std::string_view::npos && cch <= 160) {
        const size_t v = cch + 4, end = system.find(';', v);
        if (end != std::string_view::npos && end > v && end - v <= 16) std::fill(s.begin() + v, s.begin() + end, 'f');
    }
    if (const size_t cv = system.find("cc_version="); cv != std::string_view::npos && cv <= 160) {
        const size_t v = cv + 11, end = system.find(';', cv);
        if (end != std::string_view::npos && v < end && end - v <= 64) {
            // keep the first three dot-separated parts, pin the rest
            size_t dots = 0, tail = std::string_view::npos;
            for (size_t i = v; i < end; ++i)
                if (system[i] == '.' && ++dots == 3) {
                    tail = i + 1;
                    break;
                }
            if (tail != std::string_view::npos) std::fill(s.begin() + tail, s.begin() + end, 'f');
        }
    }
    return s;
}

std::string responses_error_body(std::string_view message, std::string_view type, std::string_view param,
                                 std::string_view code) {
    std::string s;
    JsonOut j(s);
    j.obj().key("error").obj().kv("message", message).kv("type", type);
    if (param.empty()) j.kv_null("param");
    else j.kv("param", param);
    if (code.empty()) j.kv_null("code");
    else j.kv("code", code);
    j.end_obj().end_obj();
    return s;
}

std::string encrypt_reasoning(std::string_view text) {
    std::string payload;
    JsonOut(payload).obj().kv("text", text).end_obj();
    std::string out(kEncryptedPrefix);
    size_t i = 0;
    for (; i + 2 < payload.size(); i += 3) {
        const uint32_t n = static_cast<uint8_t>(payload[i]) << 16 | static_cast<uint8_t>(payload[i + 1]) << 8 |
                           static_cast<uint8_t>(payload[i + 2]);
        for (int k = 18; k >= 0; k -= 6) out += kBase64[(n >> k) & 63];
    }
    if (const size_t rest = payload.size() - i; rest > 0) {
        uint32_t n = static_cast<uint8_t>(payload[i]) << 16;
        if (rest == 2) n |= static_cast<uint8_t>(payload[i + 1]) << 8;
        out += kBase64[(n >> 18) & 63];
        out += kBase64[(n >> 12) & 63];
        out += rest == 2 ? kBase64[(n >> 6) & 63] : '=';
        out += '=';
    }
    return out;
}

bool decrypt_reasoning(std::string_view value, std::string& text) {
    if (!value.starts_with(kEncryptedPrefix)) return false;
    value.remove_prefix(kEncryptedPrefix.size());
    if (value.size() % 4 != 0) return false;
    std::string bytes;
    uint32_t n = 0;
    int bits = 0;
    for (size_t i = 0; i < value.size(); ++i) {
        const char c = value[i];
        if (c == '=') {
            if (i + 2 < value.size()) return false;
            continue;
        }
        const size_t d = kBase64.find(c);
        if (d == std::string_view::npos) return false;
        n = n << 6 | static_cast<uint32_t>(d);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            bytes += static_cast<char>((n >> bits) & 0xFF);
        }
    }
    json::Document doc;
    if (!doc.parse(bytes) || !doc.root()["text"].is_string()) return false;
    text = doc.root()["text"].as_string();
    return true;
}

// ---- Anthropic Messages ---------------------------------------------------------------------------------------

namespace {

// An Anthropic image block as an OpenAI image_url part: a base64 source becomes a data: URL, a url source its URL
// (the vision path accepts only data: URLs and says so). Other media blocks pass as they are.
bool anthropic_media(JsonOut& j, const json::Value& b, DialectError& e) {
    const json::Value& src = b["source"];
    if (b["type"].as_string() != "image" || !src.is_object()) {
        j.value(b);
        return true;
    }
    const std::string_view kind = src["type"].as_string();
    if (kind == "base64") {
        if (!src["data"].is_string()) return fail(e, "image source: data must be a base64 string");
        if (!src["media_type"].is_null() && !src["media_type"].is_string()) return fail(e, "image source: media_type must be a string");
        std::string url = "data:";
        url += src["media_type"].as_string();
        url += ";base64,";
        url += src["data"].as_string();
        image_url_part(j, url);
        return true;
    }
    if (kind == "url") {
        if (!src["url"].is_string()) return fail(e, "image source: url must be a string");
        image_url_part(j, src["url"].as_string());
        return true;
    }
    if (kind == "file")
        return fail(e, "image source type 'file' needs the Files API, and this server keeps no files: send the image as a "
                       "base64 source");
    return fail(e, "image source type must be base64 or url, not " + brief(src["type"]));
}

// A content value (string, list of blocks, one block) as chat content: a string stays a string; text blocks become
// text parts (each tokenized on its own, as Basalt's parts); image blocks become image_url parts.
bool anthropic_parts(JsonOut& j, const json::Value& content, DialectError& e) {
    if (content.is_string() || content.is_null()) {
        j.str(content.as_string());
        return true;
    }
    std::span<const json::Value> blocks = content.items();
    if (content.is_object()) blocks = std::span<const json::Value>(&content, 1);
    else if (!content.is_array()) return fail(e, "content must be a string, list, or object");
    j.arr();
    for (const json::Value& b : blocks) {
        if (!b.is_object()) continue;
        const std::string_view t = b["type"].as_string();
        if (b["type"].is_null() || t == "text" || t == "input_text") {
            if (!b["text"].is_null() && !b["text"].is_string()) return fail(e, "content text must be a string");
            j.obj().kv("type", "text").kv("text", b["text"].as_string()).end_obj();
        } else if (is_media_type(t)) {
            if (!anthropic_media(j, b, e)) return false;
        } else if (t == "document") {
            return fail(e, "documents are not served: this server reads text only");
        }
    }
    j.end_arr();
    return true;
}

}  // namespace

bool anthropic_to_chat(const json::Value& req, std::string& out, DialectError& e) {
    JsonOut j(out);
    j.obj();
    pass_keys(j, req);
    j.key("messages").arr();
    if (const json::Value& sys = req["system"]; !sys.is_null() && !(sys.is_string() && sys.as_string().empty()) &&
                                                !(sys.is_array() && sys.size() == 0)) {
        // The billing stamp is pinned in a system text of one part (Basalt pins only a plain string).
        std::string joined;
        size_t parts = 0;
        if (sys.is_string()) {
            joined = sys.as_string();
            parts = 1;
        } else {
            for (const json::Value& b : sys.is_object() ? std::span<const json::Value>(&sys, 1) : sys.items()) {
                const std::string_view t = b["type"].as_string();
                if (b.is_object() && (b["type"].is_null() || t == "text" || t == "input_text")) {
                    joined += b["text"].as_string();
                    ++parts;
                }
            }
        }
        j.obj().kv("role", "system").key("content");
        if (parts == 1 && joined.starts_with("x-anthropic-billing-header:")) {
            j.str(pin_billing_stamp(joined));
        } else if (!anthropic_parts(j, sys, e)) {
            return false;
        }
        j.end_obj();
    }
    const json::Value& msgs = req["messages"];
    if (!msgs.is_null() && !msgs.is_array()) return fail(e, "messages must be a list of objects");
    for (const json::Value& m : msgs.items()) {
        if (!m.is_object()) return fail(e, "messages must be a list of objects");
        const json::Value& role = m["role"];
        if (!role.is_string() || role.as_string().empty()) return fail(e, "each message must have a string role");
        const json::Value& content = m["content"];
        if (content.is_string()) {
            j.obj().kv("role", role.as_string()).kv("content", content.as_string()).end_obj();
            continue;
        }
        std::span<const json::Value> blocks;
        if (content.is_object()) blocks = std::span<const json::Value>(&content, 1);
        else if (content.is_array()) blocks = content.items();
        else if (!content.is_null()) return fail(e, "message content must be a string, list, or object");
        std::string reasoning;
        bool any_reasoning = false;
        std::vector<const json::Value*> parts, calls;
        for (const json::Value& b : blocks) {
            if (!b.is_object()) return fail(e, "message content blocks must be objects");
            const std::string_view t = b["type"].as_string();
            if (b["type"].is_null() || t == "text" || t == "input_text" || is_media_type(t) || t == "document") {
                if (t == "document") return fail(e, "documents are not served: this server reads text only");
                parts.push_back(&b);
            } else if (t == "thinking") {
                const json::Value& th = b["thinking"];
                if (!th.is_null() && !th.is_string()) return fail(e, "thinking block must have a string thinking field");
                reasoning += th.as_string();
                any_reasoning = true;
            } else if (t == "tool_use") {
                calls.push_back(&b);
            } else if (t == "tool_result") {
                j.obj().kv("role", "tool");
                if (b["tool_use_id"].is_string()) j.kv("tool_call_id", b["tool_use_id"].as_string());
                j.key("content");
                if (!anthropic_parts(j, b["content"], e)) return false;
                j.end_obj();
            }
            // redacted_thinking, server tool blocks and the like carry nothing the model can read again
        }
        if (parts.empty() && calls.empty() && !any_reasoning) continue;
        j.obj().kv("role", role.as_string()).key("content");
        if (parts.empty()) {
            j.str("");
        } else {
            j.arr();
            for (const json::Value* p : parts) {
                const std::string_view t = (*p)["type"].as_string();
                if (is_media_type(t)) {
                    if (!anthropic_media(j, *p, e)) return false;
                    continue;
                }
                if (!(*p)["text"].is_null() && !(*p)["text"].is_string()) return fail(e, "content text must be a string");
                j.obj().kv("type", "text").kv("text", (*p)["text"].as_string()).end_obj();
            }
            j.end_arr();
        }
        if (any_reasoning) j.kv("reasoning_content", reasoning);
        if (!calls.empty()) {
            j.key("tool_calls").arr();
            for (const json::Value* c : calls) {
                j.obj();
                if ((*c)["id"].is_string()) j.kv("id", (*c)["id"].as_string());
                j.kv("type", "function").key("function").obj().key("name").value((*c)["name"]).key("arguments");
                const json::Value& input = (*c)["input"];
                if (input.is_null() || (input.is_object() && input.size() == 0)) j.raw("{}");
                else j.value(input);
                j.end_obj().end_obj();
            }
            j.end_arr();
        }
        j.end_obj();
    }
    j.end_arr();

    if (const json::Value& tools = req["tools"]; !tools.is_null() && !(tools.is_array() && tools.size() == 0)) {
        if (!tools.is_array()) return fail(e, R"(tools must be a list of tool objects, each {"name": ..., "input_schema": {...}})");
        j.key("tools").arr();
        for (size_t i = 0; i < tools.size(); ++i) {
            const json::Value& t = tools[i];
            if (!t.is_object()) return fail(e, R"(tools must be a list of tool objects, each {"name": ..., "input_schema": {...}})");
            const json::Value& name = t["name"];
            if (!name.is_string() || name.as_string().empty())
                return fail(e, "tools[" + std::to_string(i) + R"(] has no name: each tool must be {"name": ..., "input_schema": {...}})");
            const json::Value& schema = t["input_schema"];
            if (!schema.is_null() && !schema.is_object())
                return fail(e, "tools[" + std::to_string(i) + "] (" + std::string(name.as_string()) +
                                   R"(): "input_schema" must be an object (the JSON schema of its parameters), not )" +
                                   std::string(type_name(schema)));
            j.obj().kv("type", "function").key("function").obj().kv("name", name.as_string());
            if (t["description"].is_string() && !t["description"].as_string().empty()) j.key("description").value(t["description"]);
            else j.kv("description", "");
            j.key("parameters");
            if (schema.is_object() && schema.size() > 0) j.value(schema);
            else j.raw("{}");
            j.end_obj().end_obj();
        }
        j.end_arr();
    }
    if (const json::Value* tc = req.find("tool_choice")) {
        j.key("tool_choice").value(*tc);
        // Anthropic's way of saying parallel_tool_calls false; the chat path reads that field
        const json::Value& off = (*tc)["disable_parallel_tool_use"];
        if (!off.is_null() && !off.is_bool())
            return fail(e, "tool_choice.disable_parallel_tool_use must be a boolean, not " + std::string(type_name(off)),
                        "tool_choice.disable_parallel_tool_use");
        if (off.as_bool()) j.kv_bool("parallel_tool_calls", false);
    }

    // Thinking: "thinking": {"type": "disabled" | "enabled", "budget_tokens"} and "output_config": {"effort"}; a
    // request that says nothing thinks at the template's default. "enabled" asks for effort high whatever its budget
    // (Mistral's levels are low / high / max, high the model card's default; Basalt's low / medium / high by budget
    // does not fit them): the budget itself caps the thinking (the answer room reads thinking.budget_tokens below).
    const json::Value& thinking = req["thinking"];
    const json::Value& effort = req["output_config"]["effort"];
    if (thinking.is_object() && thinking["type"].as_string() == "disabled") {
        j.kv("reasoning_effort", "none");
    } else if (!effort.is_null() && !(effort.is_string() && effort.as_string().empty()) && !(effort.is_bool() && !effort.as_bool())) {
        j.key("reasoning_effort").value(effort);
    } else if (thinking.is_object() && (thinking["type"].as_string() == "enabled" ||
                                        (thinking["budget_tokens"].is_number() && thinking["budget_tokens"].as_double() != 0))) {
        j.kv("reasoning_effort", "high");
    }
    if (const json::Value* mt = req.find("max_tokens")) j.key("max_tokens").value(*mt);
    if (const json::Value* ss = req.find("stop_sequences"); ss && !ss->is_null()) {
        bool ok = ss->is_array();
        for (const json::Value& x : ss->items()) ok = ok && x.is_string();
        if (!ok) return fail(e, "stop_sequences must be a list of strings");
        j.key("stop_sequences").value(*ss);
    }
    // the thinking budget of the answer room (S14 2.8) reads thinking.budget_tokens
    if (thinking.is_object() && thinking.find("budget_tokens")) j.key("thinking").value(thinking);
    j.end_obj();
    return true;
}

// ---- OpenAI Responses -----------------------------------------------------------------------------------------

namespace {

// A Responses content (string or parts) as chat content.
bool responses_content(JsonOut& j, const json::Value& content, const std::string& param, DialectError& e) {
    if (content.is_null()) {
        j.str("");
        return true;
    }
    if (content.is_string()) {
        j.str(content.as_string());
        return true;
    }
    if (!content.is_array()) return fail(e, "expected a string or an array of content parts", param);
    j.arr();
    for (size_t k = 0; k < content.size(); ++k) {
        const json::Value& p = content[k];
        const std::string at = param + "[" + std::to_string(k) + "]";
        if (p.is_string()) {
            j.obj().kv("type", "text").kv("text", p.as_string()).end_obj();
            continue;
        }
        if (!p.is_object()) return fail(e, "expected a content part object", at);
        const std::string_view t = p["type"].as_string();
        if (t == "input_text" || t == "output_text" || t == "text" || t == "summary_text" || t == "reasoning_text") {
            if (!p["text"].is_null() && !p["text"].is_string()) return fail(e, "text must be a string", at + ".text");
            j.obj().kv("type", "text").kv("text", p["text"].as_string()).end_obj();
        } else if (t == "refusal") {
            if (!p["refusal"].is_null() && !p["refusal"].is_string()) return fail(e, "refusal must be a string", at + ".refusal");
            j.obj().kv("type", "text").kv("text", p["refusal"].as_string()).end_obj();
        } else if (t == "input_image") {
            // {"type": "input_image", "image_url": "data:...", "detail": ...} or a file_id of the Files API
            const json::Value& url = p["image_url"];
            if (url.is_string() && !url.as_string().empty()) {
                image_url_part(j, url.as_string());
            } else if (url.is_object()) {
                j.value(p);
            } else if (truthy_json(p["file_id"])) {
                return fail(e, "input_image with a file_id needs stored files, and this server keeps none: send image_url "
                               "with a data: URL", at + ".file_id", "unsupported_parameter");
            } else {
                return fail(e, "input_image needs image_url, a data: URL (data:image/png;base64,...)", at + ".image_url");
            }
        } else if (is_media_type(t)) {
            j.value(p);   // the vision path reads the other media shapes as they are
        } else if (t == "input_file") {
            return fail(e, "files are not served: this server reads text only", at, "unsupported_parameter");
        } else {
            return fail(e, "content parts of type '" + std::string(t) + "' are not supported (text is)", at + ".type",
                        "unsupported_parameter");
        }
    }
    j.end_arr();
    return true;
}

// One chat message under construction: the Responses items of one model turn are joined into it.
struct Msg {
    std::string role;
    std::string content;          // JSON text of the content
    bool system_text = false;     // a system message whose content is a plain string (for merging)
    std::string system_plain;
    std::string reasoning;
    bool has_reasoning = false;
    std::vector<std::string> calls;      // JSON text of each tool call
    std::vector<std::string> call_ids;
    std::string tool_call_id;     // a tool message
    bool has_tool_call_id = false;
};

}  // namespace

bool responses_to_chat(const json::Value& req, std::string& out, ResponsesInfo& info, DialectError& e) {
    // What a stateless server cannot do.
    if (truthy_json(req["previous_response_id"]))
        return fail(e, "this server keeps no responses (stateless): send the whole conversation in input instead of "
                       "previous_response_id", "previous_response_id", "unsupported_parameter");
    if (truthy_json(req["conversation"]))
        return fail(e, "this server keeps no conversations (stateless): send the whole conversation in input",
                    "conversation", "unsupported_parameter");
    if (truthy_json(req["background"]))
        return fail(e, "background responses are not supported: use stream or wait for the answer", "background",
                    "unsupported_parameter");
    if (truthy_json(req["prompt"]))
        return fail(e, "stored prompt templates are not supported: send instructions and input", "prompt",
                    "unsupported_parameter");
    if (const json::Value* n = req.find("max_output_tokens"); n && !n->is_null() && (!n->is_int64() || n->as_int64() < 1))
        return fail(e, "max_output_tokens must be a positive whole number", "max_output_tokens");
    if (const json::Value* r = req.find("reasoning"); r && !r->is_null() && !r->is_object())
        return fail(e, "reasoning must be an object", "reasoning");
    if (const json::Value* t = req.find("top_logprobs");
        t && !t->is_null() && (!t->is_int64() || t->as_int64() < 0 || t->as_int64() > 20))
        return fail(e, "top_logprobs must be a whole number from 0 to 20", "top_logprobs");
    for (const json::Value& x : req["include"].items())
        if (x.as_string() == "reasoning.encrypted_content") info.encrypted = true;

    std::vector<Msg> msgs;
    if (const json::Value& ins = req["instructions"]; !ins.is_null() && !(ins.is_string() && ins.as_string().empty())) {
        Msg m;
        m.role = "system";
        JsonOut c(m.content);
        if (!responses_content(c, ins, "instructions", e)) return false;
        m.system_text = ins.is_string();
        m.system_plain = ins.as_string();
        msgs.push_back(std::move(m));
    }
    const json::Value& items = req["input"];
    if (items.is_null())
        return fail(e, "input is required: a string or an array of input items", "input", "missing_required_parameter");
    if (!items.is_string() && !items.is_array()) return fail(e, "input must be a string or an array of input items", "input");
    if (items.is_string()) {
        Msg m;
        m.role = "user";
        JsonOut(m.content).str(items.as_string());
        msgs.push_back(std::move(m));
    }
    std::string thinking;       // reasoning waiting for the model turn it belongs to
    bool has_thinking = false;
    long open_turn = -1;        // the assistant message a function_call joins
    auto turn = [&](std::string content) {
        Msg m;
        m.role = "assistant";
        m.content = content.empty() ? "\"\"" : std::move(content);
        if (has_thinking) {
            m.reasoning = thinking;
            m.has_reasoning = true;
            thinking.clear();
            has_thinking = false;
        }
        msgs.push_back(std::move(m));
        open_turn = static_cast<long>(msgs.size()) - 1;
    };
    for (size_t i = 0; items.is_array() && i < items.size(); ++i) {
        const json::Value& item = items[i];
        const std::string param = "input[" + std::to_string(i) + "]";
        if (!item.is_object()) return fail(e, "expected an input item object", param);
        std::string_view kind = item["type"].as_string();
        if (item["type"].is_null() && item.find("role")) kind = "message";
        if (kind == "message") {
            const std::string_view role = item["role"].as_string();
            if (role != "user" && role != "assistant" && role != "system" && role != "developer")
                return fail(e, "unknown message role " + brief(item["role"]), param + ".role");
            std::string content;
            JsonOut c(content);
            if (!responses_content(c, item["content"], param + ".content", e)) return false;
            if (role == "assistant") {
                turn(std::move(content));
            } else {
                open_turn = -1;
                thinking.clear();
                has_thinking = false;
                Msg m;
                m.role = role == "developer" ? "system" : std::string(role);
                m.content = std::move(content);
                m.system_text = m.role == "system" && (item["content"].is_string() || item["content"].is_null());
                m.system_plain = item["content"].as_string();
                msgs.push_back(std::move(m));
            }
        } else if (kind == "reasoning") {
            const json::Value& content = item["content"];
            if (!content.is_null() && !content.is_array()) return fail(e, "reasoning content must be an array", param + ".content");
            std::string text;
            bool any = false;
            for (size_t k = 0; k < content.size(); ++k) {
                const json::Value& p = content[k];
                const std::string_view t = p["type"].as_string();
                if (p.is_object() && (t == "reasoning_text" || t == "text")) {
                    if (!p["text"].is_null() && !p["text"].is_string())
                        return fail(e, "reasoning text must be a string", param + ".content[" + std::to_string(k) + "].text");
                    text += p["text"].as_string();
                    any = true;
                }
            }
            if (!any) {
                const std::string_view enc = item["encrypted_content"].as_string();
                if (enc.starts_with(kEncryptedPrefix) && !decrypt_reasoning(enc, text))
                    return fail(e, "this reasoning item's encrypted_content is damaged", param + ".encrypted_content",
                                "invalid_encrypted_content");
            }
            if (!text.empty()) {
                if (open_turn >= 0) {
                    const Msg& t = msgs[static_cast<size_t>(open_turn)];
                    if (!t.calls.empty() || t.content != "\"\"") open_turn = -1;   // thinking starts a new turn
                }
                thinking += text;
                has_thinking = true;
            }
        } else if (kind == "function_call" || kind == "custom_tool_call") {
            const json::Value& name = item["name"];
            if (!name.is_string() || name.as_string().empty()) return fail(e, "a function_call needs a name", param + ".name");
            const json::Value& ns = item["namespace"];
            if (!ns.is_null() && !ns.is_string()) return fail(e, "namespace must be a string", param + ".namespace");
            std::string flat(name.as_string());
            if (!ns.as_string().empty()) flat = std::string(ns.as_string()) + "." + flat;
            const json::Value& call_id = item["call_id"];
            if (!call_id.is_null() && !call_id.is_string()) return fail(e, "call_id must be a string", param + ".call_id");
            std::string call;
            JsonOut c(call);
            c.obj();
            if (call_id.is_string()) c.kv("id", call_id.as_string());
            c.kv("type", "function").key("function").obj().kv("name", flat).key("arguments");
            if (kind == "function_call") {
                const json::Value& raw = item["arguments"];
                if (raw.is_object()) {
                    c.value(raw);
                } else if (raw.is_null() || (raw.is_string() && raw.as_string().find_first_not_of(" \t\r\n") == std::string_view::npos)) {
                    c.raw("{}");
                } else if (!raw.is_string()) {
                    return fail(e, "function_call arguments must be a JSON string", param + ".arguments");
                } else {
                    json::Document doc;
                    if (!doc.parse(raw.as_string())) {
                        c.obj().kv("arguments", raw.as_string()).end_obj();
                    } else if (doc.root().is_object()) {
                        c.value(doc.root());
                    } else {
                        c.obj().key("arguments").value(doc.root()).end_obj();
                    }
                }
            } else {
                c.obj().kv("input", item["input"].as_string()).end_obj();
            }
            c.end_obj().end_obj();
            if (open_turn < 0 || has_thinking) turn({});
            Msg& t = msgs[static_cast<size_t>(open_turn)];
            t.calls.push_back(std::move(call));
            t.call_ids.emplace_back(call_id.as_string());
        } else if (kind == "function_call_output" || kind == "custom_tool_call_output") {
            const json::Value& call_id = item["call_id"];
            if (!call_id.is_null() && !call_id.is_string()) return fail(e, "call_id must be a string", param + ".call_id");
            Msg m;
            m.role = "tool";
            m.tool_call_id = call_id.as_string();
            m.has_tool_call_id = call_id.is_string();
            JsonOut c(m.content);
            const json::Value& o = item["output"];
            if (o.is_object()) {
                const std::string_view t = o["type"].as_string();
                if (is_media_type(t) || t == "input_file") {
                    const json::Value one[1] = {o};
                    if (!responses_content(c, json::Value::array(one), param + ".output", e)) return false;
                } else {
                    std::string dumped;
                    json::dump(o, dumped, {.ensure_ascii = false});
                    c.str(dumped);
                }
            } else if (!responses_content(c, o, param + ".output", e)) {
                return false;
            }
            msgs.push_back(std::move(m));
            open_turn = -1;
            thinking.clear();
            has_thinking = false;
        } else if (kind == "item_reference") {
            return fail(e, "item references need stored responses, and this server keeps none: send the items themselves",
                        param, "unsupported_parameter");
        } else {
            return fail(e, "input items of type " + brief(item["type"]) + " are not supported", param + ".type",
                        "unsupported_parameter");
        }
    }
    // Each run of tool results in the order of the calls before it (results of unknown calls last).
    for (size_t i = 0; i < msgs.size();) {
        if (msgs[i].role != "tool") {
            ++i;
            continue;
        }
        size_t k = i;
        while (k < msgs.size() && msgs[k].role == "tool") ++k;
        if (i > 0) {
            const std::vector<std::string>& order = msgs[i - 1].call_ids;
            auto rank = [&](const Msg& m) {
                if (!m.has_tool_call_id) return order.size();
                for (size_t r = 0; r < order.size(); ++r)
                    if (!order[r].empty() && order[r] == m.tool_call_id) return r;
                return order.size();
            };
            std::stable_sort(msgs.begin() + static_cast<long>(i), msgs.begin() + static_cast<long>(k),
                             [&](const Msg& a, const Msg& b) { return rank(a) < rank(b); });
        }
        i = k;
    }
    // Leading system messages with plain text merge into one, so the cached prefix stays the same.
    size_t lead = 0;
    while (lead < msgs.size() && msgs[lead].role == "system" && msgs[lead].system_text) ++lead;
    if (lead > 1) {
        std::string joined;
        for (size_t k = 0; k < lead; ++k) joined += (k ? "\n\n" : "") + msgs[k].system_plain;
        Msg m;
        m.role = "system";
        JsonOut(m.content).str(joined);
        msgs.erase(msgs.begin(), msgs.begin() + static_cast<long>(lead));
        msgs.insert(msgs.begin(), std::move(m));
    }

    JsonOut j(out);
    j.obj();
    pass_keys(j, req);
    j.key("messages").arr();
    for (const Msg& m : msgs) {
        j.obj().kv("role", m.role).key("content").raw(m.content);
        if (m.has_tool_call_id) j.kv("tool_call_id", m.tool_call_id);
        if (m.has_reasoning) j.kv("reasoning_content", m.reasoning);
        if (!m.calls.empty()) {
            j.key("tool_calls").arr();
            for (const std::string& c : m.calls) j.raw(c);
            j.end_arr();
        }
        j.end_obj();
    }
    j.end_arr();

    // Tools: function, custom and namespace; OpenAI's hosted tools cannot run here and are left out.
    const json::Value& given = req["tools"];
    if (!given.is_null() && !given.is_array()) return fail(e, "tools must be an array", "tools");
    std::string tools;
    JsonOut t(tools);
    t.arr();
    auto add = [&](const json::Value& tool, const std::string& param, std::string_view ns, std::string_view ns_desc,
                   bool custom) {
        const json::Value& name = tool["name"];
        if (!name.is_string() || name.as_string().empty()) return fail(e, "a tool needs a name", param + ".name");
        const std::string flat = ns.empty() ? std::string(name.as_string()) : std::string(ns) + "." + std::string(name.as_string());
        const json::Value& d = tool["description"];
        if (!d.is_null() && !d.is_string()) return fail(e, "tool description must be a string", param + ".description");
        std::string desc(d.as_string());
        if (!ns_desc.empty()) desc = std::string(ns_desc) + (desc.empty() ? "" : "\n\n" + desc);
        const json::Value& p = tool["parameters"];
        if (!custom && !p.is_null() && !p.is_object())
            return fail(e, "tool \"" + std::string(name.as_string()) + "\": \"parameters\" must be an object (its JSON schema)",
                        param + ".parameters");
        const json::Value& fmt = tool["format"];
        if (custom && fmt["type"].as_string() == "grammar" && truthy_json(fmt["definition"])) {
            if (!fmt["definition"].is_string() || (!fmt["syntax"].is_null() && !fmt["syntax"].is_string()))
                return fail(e, "custom tool grammar definition and syntax must be strings", param + ".format");
            desc += "\n\nThe input must follow this " + std::string(fmt["syntax"].as_string()) + " grammar:\n" +
                    std::string(fmt["definition"].as_string());
        }
        t.obj().kv("type", "function").key("function").obj().kv("name", flat).kv("description", desc).key("parameters");
        if (custom)
            t.raw(R"({"type": "object", "properties": {"input": {"type": "string", "description": "the raw input"}}, "required": ["input"]})");
        else if (p.is_object() && p.size() > 0)
            t.value(p);
        else
            t.raw(R"({"type": "object", "properties": {}})");
        t.end_obj().end_obj();
        info.tools.push_back({flat, std::string(ns), std::string(name.as_string()), custom});
        return true;
    };
    for (size_t i = 0; i < given.size(); ++i) {
        const json::Value& tool = given[i];
        const std::string param = "tools[" + std::to_string(i) + "]";
        if (!tool.is_object()) return fail(e, "expected a tool object", param);
        const std::string_view kind = tool["type"].as_string();
        if (kind == "function" || kind == "custom") {
            if (!add(tool, param, {}, {}, kind == "custom")) return false;
        } else if (kind == "namespace") {
            const json::Value& ns = tool["name"];
            if (!ns.is_string() || ns.as_string().empty()) return fail(e, "a namespace needs a name", param + ".name");
            if (!tool["description"].is_null() && !tool["description"].is_string())
                return fail(e, "namespace description must be a string", param + ".description");
            const json::Value& members = tool["tools"];
            if (!members.is_null() && !members.is_array()) return fail(e, "namespace tools must be an array", param + ".tools");
            for (size_t k = 0; k < members.size(); ++k) {
                const json::Value& m = members[k];
                const std::string_view mk = m["type"].is_null() ? "function" : m["type"].as_string();
                const std::string mp = param + ".tools[" + std::to_string(k) + "]";
                if (!m.is_object() || (mk != "function" && mk != "custom")) return fail(e, "a namespace holds function tools", mp);
                if (!add(m, mp, ns.as_string(), tool["description"].as_string(), mk == "custom")) return false;
            }
        } else if (!tool["type"].is_string()) {
            return fail(e, "a tool needs a type", param + ".type");
        }
        // hosted tools (web_search, file_search, ...) are left out
    }
    t.end_arr();
    if (!info.tools.empty()) j.key("tools").raw(tools);
    if (const json::Value* tc = req.find("tool_choice")) j.key("tool_choice").value(*tc);
    if (const json::Value* pc = req.find("parallel_tool_calls")) j.key("parallel_tool_calls").value(*pc);

    if (const json::Value& eff = req["reasoning"]["effort"]; !eff.is_null()) j.key("reasoning_effort").value(eff);
    if (const json::Value* n = req.find("max_output_tokens"); n && !n->is_null()) j.key("max_tokens").value(*n);
    if (const json::Value* s = req.find("stop")) j.key("stop").value(*s);
    if (const json::Value& fmt = req["text"]["format"]; !fmt.is_null()) {
        if (!req["text"].is_object()) return fail(e, "text must be an object", "text");
        if (!fmt.is_object()) return fail(e, "text.format must be an object", "text.format");
        const std::string_view kind = fmt["type"].as_string();
        // JSON formats become chat's response_format, which src/chat writes into the prompt's settings (the model is
        // asked for JSON; no grammar enforces it). Responses' json_schema is flat: name, schema, strict.
        if (kind == "json_object") {
            j.key("response_format").obj().kv("type", "json_object").end_obj();
        } else if (kind == "json_schema") {
            if (!fmt["schema"].is_object()) return fail(e, "text.format.schema: send a JSON schema object", "text.format.schema");
            j.key("response_format").obj().kv("type", "json_schema").key("json_schema").obj();
            if (fmt["name"].is_string()) j.kv("name", fmt["name"].as_string());
            j.key("schema").value(fmt["schema"]);
            if (fmt["strict"].is_bool()) j.kv_bool("strict", fmt["strict"].as_bool());
            j.end_obj().end_obj();
        } else if (!fmt["type"].is_null() && kind != "text") {
            return fail(e, "text.format.type must be text, json_object or json_schema", "text.format.type");
        }
    } else if (const json::Value* tx = req.find("text"); tx && !tx->is_null() && !tx->is_object()) {
        return fail(e, "text must be an object", "text");
    }
    j.end_obj();
    return true;
}

}  // namespace fp4::server
