// writers.h - the answers of the Anthropic Messages and OpenAI Responses families, in Basalt 0.7.1's shapes
// (serve/api/anthropic.py, serve/api/responses.py): typed SSE events while streaming, one JSON body without. The
// generation (generate.cpp) feeds a Writer the parser's events; the chat family keeps its own code there.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

#include "src/json/json.h"
#include "src/server/dialects.h"

namespace fp4::server {

struct EndInfo {
    std::string_view reason;          // stop, length, tool_calls (OpenAI's finish_reason of the reply)
    bool stop_sequence = false;       // a stop string ended the answer
    std::string_view stop_text;       // which one
    int64_t prompt_tokens = 0, cached_tokens = 0, completion_tokens = 0, reasoning_tokens = 0;
    std::string_view timings;         // JSON text, empty without engine clocks
};

// Every method appends the stream's bytes for the event to `out` (the caller drops them for a plain answer) and
// keeps what the plain answer needs.
class Writer {
public:
    virtual ~Writer() = default;
    virtual std::string_view id() const = 0;   // msg_... or resp_..., also the X-Request-Id
    virtual void begin(std::string& out) = 0;
    virtual void text(std::string& out, bool reasoning, std::string_view text) = 0;
    virtual void call_start(std::string& out, uint32_t call, std::string_view id, std::string_view name) = 0;
    virtual void call_args(std::string& out, uint32_t call, std::string_view piece) = 0;
    virtual void call_end(std::string& out, uint32_t call, bool complete) = 0;
    virtual void keepalive(std::string& out) = 0;
    virtual void finish(std::string& out, const EndInfo& end) = 0;
    virtual void failed(std::string& out, std::string_view message) = 0;   // an engine error after the stream began
    virtual std::string body(const EndInfo& end) = 0;                     // the answer without streaming
};

std::unique_ptr<Writer> make_anthropic_writer(std::string_view model, int64_t prompt_tokens);
// `req`: the Responses request as sent (echoed in the response object); read only during this call.
std::unique_ptr<Writer> make_responses_writer(const json::Value& req, const ResponsesInfo& info, std::string_view model,
                                              int64_t prompt_tokens);

}  // namespace fp4::server
