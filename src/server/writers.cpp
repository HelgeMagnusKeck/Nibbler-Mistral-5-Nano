// writers.cpp - the Anthropic and Responses writers of writers.h. Both keep the blocks or items of the answer as
// they grow and print them with the server's Python-style JSON builder, in the key order of Basalt's dicts.
#include "src/server/writers.h"

#include <vector>

#include "src/server/util.h"

namespace fp4::server {

namespace {

void sse(std::string& out, std::string_view name, std::string_view data) {
    out += "event: ";
    out += name;
    out += "\ndata: ";
    out += data;
    out += "\n\n";
}

// The joined compact pieces of a call as Python's json.dumps of the parsed value; false if they are no JSON object
// (a tool_use's input must be one).
bool spaced_json(std::string_view compact, std::string& out) {
    json::Document doc;
    if (!doc.parse(compact.empty() ? std::string_view("{}") : compact) || !doc.root().is_object()) return false;
    JsonOut(out).value(doc.root());
    return true;
}

// ---- Anthropic Messages ----------------------------------------------------------------------------------------

class AnthropicWriter final : public Writer {
public:
    AnthropicWriter(std::string_view model, int64_t prompt_tokens)
        : id_("msg_" + random_hex(24)), model_(model), prompt_(prompt_tokens) {}

    std::string_view id() const override { return id_; }

    void begin(std::string& out) override {
        std::string s;
        JsonOut j(s);
        j.obj().kv("type", "message_start").key("message").obj();
        head(j);
        j.key("content").arr().end_arr().kv_null("stop_reason").kv_null("stop_sequence");
        j.key("usage").obj().kv_int("input_tokens", prompt_).kv_int("output_tokens", 0).end_obj();
        j.end_obj().end_obj();
        sse(out, "message_start", s);
    }

    void text(std::string& out, bool reasoning, std::string_view t) override {
        const Kind want = reasoning ? Kind::thinking : Kind::text;
        if (open_ != want) open(out, want, {}, {});
        blocks_.back().text += t;
        std::string s;
        JsonOut j(s);
        j.obj().kv("type", "content_block_delta").kv_int("index", index()).key("delta").obj();
        if (reasoning) j.kv("type", "thinking_delta").kv("thinking", t);
        else j.kv("type", "text_delta").kv("text", t);
        j.end_obj().end_obj();
        sse(out, "content_block_delta", s);
    }

    void call_start(std::string& out, uint32_t, std::string_view id, std::string_view name) override {
        open(out, Kind::tool, id, name);
    }

    void call_args(std::string& out, uint32_t, std::string_view piece) override {
        if (open_ != Kind::tool) return;
        blocks_.back().text += piece;
        std::string s;
        JsonOut j(s);
        j.obj().kv("type", "content_block_delta").kv_int("index", index()).key("delta").obj();
        j.kv("type", "input_json_delta").kv("partial_json", piece).end_obj().end_obj();
        sse(out, "content_block_delta", s);
    }

    void call_end(std::string&, uint32_t, bool complete) override {
        if (open_ == Kind::tool) blocks_.back().complete = complete;
    }

    void keepalive(std::string& out) override { out += ": keep-alive\n\n"; }

    void finish(std::string& out, const EndInfo& e) override {
        close(out);
        std::string s;
        JsonOut j(s);
        j.obj().kv("type", "message_delta").key("delta").obj().kv("stop_reason", stop_reason(e));
        stop_sequence(j, e);
        j.end_obj().key("usage").obj().kv_int("input_tokens", e.prompt_tokens - e.cached_tokens);
        j.kv_int("cache_read_input_tokens", e.cached_tokens).kv_int("output_tokens", e.completion_tokens).end_obj();
        if (!e.timings.empty()) j.key("timings").raw(e.timings);
        j.end_obj();
        sse(out, "message_delta", s);
        sse(out, "message_stop", R"({"type": "message_stop"})");
    }

    void failed(std::string& out, std::string_view message) override {
        std::string s;
        JsonOut(s).obj().kv("type", "error").key("error").obj().kv("type", "api_error").kv("message", message).end_obj().end_obj();
        sse(out, "error", s);
    }

    // Without streaming the blocks are known whole: a call whose arguments are no JSON object (42, broken JSON) is no
    // tool_use (its input must be an object) but the text the model wrote, joined to the text beside it; stop_reason
    // is tool_use only when a tool_use remains. A call the cap cut off is left out, as in Chat Completions.
    std::string body(const EndInfo& e) override {
        std::vector<Block> out;
        bool tool = false;
        for (const Block& b : blocks_) {
            if (b.kind == Kind::tool) {
                if (!b.complete) continue;
                std::string input;
                if (spaced_json(b.text, input)) {
                    out.push_back({Kind::tool, std::move(input), b.id, b.name});
                    tool = true;
                    continue;
                }
                const std::string written = "[TOOL_CALLS]" + b.name + "[ARGS]" + b.text;
                if (!out.empty() && out.back().kind == Kind::text) out.back().text += written;
                else out.push_back({Kind::text, written, {}, {}});
                continue;
            }
            if (b.kind == Kind::text && !out.empty() && out.back().kind == Kind::text) out.back().text += b.text;
            else out.push_back(b);
        }
        std::string s;
        JsonOut j(s);
        j.obj();
        head(j);
        j.key("content").arr();
        for (const Block& b : out) {
            if (b.kind == Kind::thinking)
                j.obj().kv("type", "thinking").kv("thinking", b.text).kv("signature", "").end_obj();
            else if (b.kind == Kind::text)
                j.obj().kv("type", "text").kv("text", b.text).end_obj();
            else
                j.obj().kv("type", "tool_use").kv("id", b.id).kv("name", b.name).key("input").raw(b.text).end_obj();
        }
        const std::string_view stop = e.reason == "tool_calls" && !tool && !e.stop_sequence ? "end_turn" : stop_reason(e);
        j.end_arr().kv("stop_reason", stop);
        stop_sequence(j, e);
        j.key("usage").obj().kv_int("input_tokens", e.prompt_tokens - e.cached_tokens).kv_int("output_tokens", e.completion_tokens);
        j.kv_int("cache_read_input_tokens", e.cached_tokens).end_obj();
        if (!e.timings.empty()) j.key("timings").raw(e.timings);
        j.end_obj();
        return s;
    }

private:
    enum class Kind : uint8_t { none, thinking, text, tool };
    struct Block {
        Kind kind;
        std::string text, id, name;   // text: the thinking, the text, or a call's compact JSON pieces
        bool complete = false;
    };

    int64_t index() const { return static_cast<int64_t>(blocks_.size()) - 1; }

    void head(JsonOut& j) const {
        j.kv("id", id_).kv("type", "message").kv("role", "assistant").kv("model", model_);
    }

    static std::string_view stop_reason(const EndInfo& e) {
        if (e.stop_sequence) return "stop_sequence";
        if (e.reason == "tool_calls") return "tool_use";
        if (e.reason == "length") return "max_tokens";
        return "end_turn";
    }
    static void stop_sequence(JsonOut& j, const EndInfo& e) {
        if (e.stop_sequence) j.kv("stop_sequence", e.stop_text);
        else j.kv_null("stop_sequence");
    }

    void close(std::string& out) {
        if (open_ == Kind::none) return;
        std::string s;
        JsonOut(s).obj().kv("type", "content_block_stop").kv_int("index", index()).end_obj();
        sse(out, "content_block_stop", s);
        open_ = Kind::none;
    }

    void open(std::string& out, Kind kind, std::string_view id, std::string_view name) {
        close(out);
        blocks_.push_back({kind, {}, std::string(id), std::string(name)});
        open_ = kind;
        std::string s;
        JsonOut j(s);
        j.obj().kv("type", "content_block_start").kv_int("index", index()).key("content_block").obj();
        if (kind == Kind::thinking) j.kv("type", "thinking").kv("thinking", "").kv("signature", "");
        else if (kind == Kind::text) j.kv("type", "text").kv("text", "");
        else j.kv("type", "tool_use").kv("id", id).kv("name", name).key("input").obj().end_obj();
        j.end_obj().end_obj();
        sse(out, "content_block_start", s);
    }

    std::string id_, model_;
    int64_t prompt_;
    std::vector<Block> blocks_;
    Kind open_ = Kind::none;
};

// ---- OpenAI Responses --------------------------------------------------------------------------------------------

class ResponsesWriter final : public Writer {
public:
    ResponsesWriter(const json::Value& req, const ResponsesInfo& info, std::string_view model, int64_t prompt_tokens)
        : info_(info), id_("resp_" + random_hex(32)), model_(model), prompt_(prompt_tokens) {
        created_ = static_cast<int64_t>(unix_now());
        // The request's fields the response object echoes, printed once.
        auto echo = [&](std::string_view key, std::string_view fallback) {
            const json::Value* v = req.find(key);
            std::string s;
            if (v) JsonOut(s).value(*v);
            else s = fallback;
            return s;
        };
        instructions_ = echo("instructions", "null");
        max_output_ = echo("max_output_tokens", "null");
        parallel_ = echo("parallel_tool_calls", "true");
        temperature_ = echo("temperature", "null");
        tool_choice_ = echo("tool_choice", "\"auto\"");
        top_p_ = echo("top_p", "null");
        top_logprobs_ = echo("top_logprobs", "null");
        const json::Value& tools = req["tools"];
        tools_ = truthy_json(tools) ? echo("tools", "[]") : "[]";
        metadata_ = truthy_json(req["metadata"]) ? echo("metadata", "{}") : "{}";
        text_ = req["text"].is_object() ? echo("text", "") : R"({"format": {"type": "text"}})";
        const json::Value& r = req["reasoning"];
        JsonOut(reasoning_).obj().key("effort").value(r["effort"]).key("summary").value(r["summary"]).end_obj();
        last_event_ = mono_ms();
    }

    std::string_view id() const override { return id_; }

    void begin(std::string& out) override {
        event(out, "response.created", [&](JsonOut& j) { j.key("response").raw(snapshot()); });
        event(out, "response.in_progress", [&](JsonOut& j) { j.key("response").raw(snapshot()); });
    }

    void text(std::string& out, bool reasoning, std::string_view t) override {
        const Type want = reasoning ? Type::reasoning : Type::message;
        if (!open_ || items_.back().type != want) {
            close(out, "completed");
            open(out, want, {}, {}, {});
        }
        Item& it = items_.back();
        it.text += t;
        const int64_t at = index();
        if (reasoning) {
            event(out, "response.reasoning_text.delta", [&](JsonOut& j) {
                j.kv("item_id", it.id).kv_int("output_index", at).kv_int("content_index", 0).kv("delta", t);
            });
        } else {
            event(out, "response.output_text.delta", [&](JsonOut& j) {
                j.kv("item_id", it.id).kv_int("output_index", at).kv_int("content_index", 0).kv("delta", t);
                j.key("logprobs").arr().end_arr();
            });
        }
    }

    void call_start(std::string& out, uint32_t, std::string_view id, std::string_view name) override {
        close(out, "completed");
        const ResponsesTool* tool = nullptr;
        for (const ResponsesTool& t : info_.tools)
            if (t.flat == name) tool = &t;
        open(out, tool && tool->custom ? Type::custom : Type::call, id, tool ? tool->name : std::string(name),
             tool ? tool->ns : std::string());
    }

    void call_args(std::string& out, uint32_t, std::string_view piece) override {
        if (!open_) return;
        Item& it = items_.back();
        if (it.type == Type::call) {
            it.text += piece;
            const int64_t at = index();
            event(out, "response.function_call_arguments.delta", [&](JsonOut& j) {
                j.kv("item_id", it.id).kv_int("output_index", at).kv("delta", piece);
            });
        } else if (it.type == Type::custom) {
            it.pieces += piece;   // a custom tool's input goes out whole, at its end
        }
    }

    void call_end(std::string& out, uint32_t, bool complete) override {
        if (!open_ || !complete) return;
        Item& it = items_.back();
        if (it.type == Type::custom) {
            json::Document doc;
            if (doc.parse(it.pieces.empty() ? std::string_view("{}") : std::string_view(it.pieces)) &&
                doc.root()["input"].is_string()) {
                it.text = doc.root()["input"].as_string();
            } else if (doc.root().is_object()) {
                it.text.clear();
                JsonOut(it.text).value(doc.root());
            } else {
                it.text = it.pieces;
            }
            const int64_t at = index();
            event(out, "response.custom_tool_call_input.delta", [&](JsonOut& j) {
                j.kv("item_id", it.id).kv_int("output_index", at).kv("delta", it.text);
            });
        }
        if (it.type == Type::call || it.type == Type::custom) close(out, "completed");
    }

    void keepalive(std::string& out) override {
        // Clients' idle timers count events, not SSE comments: an in_progress event every 15 s.
        if (mono_ms() - last_event_ >= 15'000.0)
            event(out, "response.in_progress", [&](JsonOut& j) { j.key("response").raw(snapshot()); });
        else
            out += ": keep-alive\n\n";
    }

    void finish(std::string& out, const EndInfo& e) override {
        const bool length = e.reason == "length";
        const bool unfinished = open_ && (items_.back().type == Type::call || items_.back().type == Type::custom);
        close(out, length || unfinished ? "incomplete" : "completed");
        usage_.clear();
        JsonOut u(usage_);
        u.obj().kv_int("input_tokens", e.prompt_tokens).key("input_tokens_details").obj().kv_int("cached_tokens", e.cached_tokens);
        u.end_obj().kv_int("output_tokens", e.completion_tokens).key("output_tokens_details").obj();
        u.kv_int("reasoning_tokens", e.reasoning_tokens).end_obj().kv_int("total_tokens", e.prompt_tokens + e.completion_tokens);
        u.end_obj();
        if (length) {
            status_ = "incomplete";
            incomplete_ = true;
            event(out, "response.incomplete", [&](JsonOut& j) { j.key("response").raw(snapshot()); });
        } else {
            status_ = "completed";
            completed_at_ = static_cast<int64_t>(unix_now());
            event(out, "response.completed", [&](JsonOut& j) { j.key("response").raw(snapshot()); });
        }
    }

    void failed(std::string& out, std::string_view message) override {
        if (open_) items_.back().status = "incomplete";
        open_ = false;
        status_ = "failed";
        error_.clear();
        JsonOut(error_).obj().kv("code", "server_error").kv("message", message).end_obj();
        event(out, "response.failed", [&](JsonOut& j) { j.key("response").raw(snapshot()); });
    }

    std::string body(const EndInfo& e) override {
        std::string scratch;
        finish(scratch, e);
        return snapshot();
    }

private:
    enum class Type : uint8_t { reasoning, message, call, custom };
    struct Item {
        Type type;
        std::string id, status = "in_progress", text, call_id, name, ns, pieces, encrypted;
        bool part = false;   // a message has its output_text part (after content_part.added)
    };

    int64_t index() const { return static_cast<int64_t>(items_.size()) - 1; }

    template <class F>
    void event(std::string& out, std::string_view type, F&& fields) {
        std::string s;
        JsonOut j(s);
        j.obj().kv("type", type).kv_int("sequence_number", seq_++);
        fields(j);
        j.end_obj();
        sse(out, type, s);
        last_event_ = mono_ms();
    }

    std::string part_json(const Item& it) const {
        std::string s;
        JsonOut(s).obj().kv("type", "output_text").kv("text", it.text).key("annotations").arr().end_arr()
            .key("logprobs").arr().end_arr().end_obj();
        return s;
    }

    std::string item_json(const Item& it) const {
        std::string s;
        JsonOut j(s);
        j.obj().kv("id", it.id);
        switch (it.type) {
            case Type::reasoning:
                j.kv("type", "reasoning").kv("status", it.status).key("summary").arr().end_arr();
                j.key("content").arr().obj().kv("type", "reasoning_text").kv("text", it.text).end_obj().end_arr();
                if (!it.encrypted.empty()) j.kv("encrypted_content", it.encrypted);
                break;
            case Type::message:
                j.kv("type", "message").kv("status", it.status).kv("role", "assistant").key("content").arr();
                if (it.part) j.raw(part_json(it));
                j.end_arr();
                break;
            case Type::call:
                j.kv("type", "function_call").kv("status", it.status).kv("call_id", it.call_id).kv("name", it.name);
                j.kv("arguments", it.text);
                if (!it.ns.empty()) j.kv("namespace", it.ns);
                break;
            case Type::custom:
                j.kv("type", "custom_tool_call").kv("status", it.status).kv("call_id", it.call_id).kv("name", it.name);
                j.kv("input", it.text);
                if (!it.ns.empty()) j.kv("namespace", it.ns);
                break;
        }
        j.end_obj();
        return s;
    }

    std::string snapshot() const {
        std::string s;
        JsonOut j(s);
        j.obj().kv("id", id_).kv("object", "response").kv_int("created_at", created_).kv("status", status_);
        j.kv_bool("background", false).key("error").raw(error_.empty() ? "null" : error_);
        j.key("incomplete_details").raw(incomplete_ ? R"({"reason": "max_output_tokens"})" : "null");
        j.key("instructions").raw(instructions_).key("max_output_tokens").raw(max_output_).kv("model", model_);
        j.key("output").arr();
        for (const Item& it : items_) j.raw(item_json(it));
        j.end_arr().key("parallel_tool_calls").raw(parallel_).kv_null("previous_response_id");
        j.key("reasoning").raw(reasoning_).kv_bool("store", false).key("temperature").raw(temperature_);
        j.key("text").raw(text_).key("tool_choice").raw(tool_choice_).key("tools").raw(tools_);
        j.key("top_p").raw(top_p_).key("top_logprobs").raw(top_logprobs_).kv("truncation", "disabled");
        j.key("usage").raw(usage_.empty() ? "null" : usage_).kv_null("user").key("metadata").raw(metadata_);
        if (completed_at_ > 0) j.kv_int("completed_at", completed_at_);
        j.end_obj();
        return s;
    }

    void open(std::string& out, Type type, std::string_view call_id, std::string name, std::string ns) {
        Item it;
        it.type = type;
        it.id = (type == Type::reasoning ? "rs_" : type == Type::message ? "msg_" : type == Type::call ? "fc_" : "ctc_") +
                random_hex(32);
        it.call_id = call_id;
        it.name = std::move(name);
        it.ns = std::move(ns);
        items_.push_back(std::move(it));
        open_ = true;
        const int64_t at = index();
        event(out, "response.output_item.added", [&](JsonOut& j) {
            j.kv_int("output_index", at).key("item").raw(item_json(items_.back()));
        });
        if (type == Type::message) {
            items_.back().part = true;
            event(out, "response.content_part.added", [&](JsonOut& j) {
                j.kv("item_id", items_.back().id).kv_int("output_index", at).kv_int("content_index", 0);
                j.key("part").raw(part_json(items_.back()));
            });
        }
    }

    void close(std::string& out, std::string_view status) {
        if (!open_) return;
        open_ = false;
        Item& it = items_.back();
        it.status = status;
        const int64_t at = index();
        switch (it.type) {
            case Type::message:
                event(out, "response.output_text.done", [&](JsonOut& j) {
                    j.kv("item_id", it.id).kv_int("output_index", at).kv_int("content_index", 0).kv("text", it.text);
                    j.key("logprobs").arr().end_arr();
                });
                event(out, "response.content_part.done", [&](JsonOut& j) {
                    j.kv("item_id", it.id).kv_int("output_index", at).kv_int("content_index", 0).key("part").raw(part_json(it));
                });
                break;
            case Type::reasoning:
                event(out, "response.reasoning_text.done", [&](JsonOut& j) {
                    j.kv("item_id", it.id).kv_int("output_index", at).kv_int("content_index", 0).kv("text", it.text);
                });
                if (info_.encrypted) it.encrypted = encrypt_reasoning(it.text);
                break;
            case Type::call:
                event(out, "response.function_call_arguments.done", [&](JsonOut& j) {
                    j.kv("item_id", it.id).kv_int("output_index", at).kv("name", it.name).kv("arguments", it.text);
                });
                break;
            case Type::custom:
                event(out, "response.custom_tool_call_input.done", [&](JsonOut& j) {
                    j.kv("item_id", it.id).kv_int("output_index", at).kv("input", it.text);
                });
                break;
        }
        event(out, "response.output_item.done", [&](JsonOut& j) {
            j.kv_int("output_index", at).key("item").raw(item_json(it));
        });
    }

    ResponsesInfo info_;
    std::string id_, model_;
    int64_t prompt_, created_ = 0, completed_at_ = 0, seq_ = 0;
    std::string instructions_, max_output_, parallel_, temperature_, tool_choice_, top_p_, top_logprobs_, tools_,
        metadata_, text_, reasoning_, usage_, error_;
    std::string status_ = "in_progress";
    bool incomplete_ = false, open_ = false;
    std::vector<Item> items_;
    double last_event_ = 0;
};

}  // namespace

std::unique_ptr<Writer> make_anthropic_writer(std::string_view model, int64_t prompt_tokens) {
    return std::make_unique<AnthropicWriter>(model, prompt_tokens);
}

std::unique_ptr<Writer> make_responses_writer(const json::Value& req, const ResponsesInfo& info, std::string_view model,
                                              int64_t prompt_tokens) {
    return std::make_unique<ResponsesWriter>(req, info, model, prompt_tokens);
}

}  // namespace fp4::server
