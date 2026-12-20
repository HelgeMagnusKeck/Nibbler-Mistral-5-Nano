// dialects.h - the two other request families Basalt serves, turned into the chat request the rest of the server
// knows: Anthropic Messages (POST /v1/messages, /v1/messages/count_tokens) and OpenAI Responses (POST /v1/responses,
// stateless). Each becomes the JSON text of an OpenAI chat request with the same prompt Basalt renders for it, so the
// encoder, the checks and the engine path are the chat path's. The answers' own shapes are in writers.h.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "src/json/json.h"

namespace fp4::server {

enum class Api : uint8_t { chat, completions, messages, responses };

// A refusal of the translation: always HTTP 400 with an invalid_request_error; Responses also names param and code.
struct DialectError {
    std::string message, param, code;
};

// A tool of a Responses request, by the flat name the prompt uses ("ns.name" inside a namespace).
struct ResponsesTool {
    std::string flat, ns, name;
    bool custom = false;   // a custom (free-form text) tool: its one parameter "input" is the call's input
};

struct ResponsesInfo {
    std::vector<ResponsesTool> tools;
    bool encrypted = false;   // include has "reasoning.encrypted_content"
};

// Anthropic Messages -> chat request JSON (appended to `out`). False with `err` filled for a 400.
bool anthropic_to_chat(const json::Value& req, std::string& out, DialectError& err);

// OpenAI Responses -> chat request JSON. False with `err` filled for a 400.
bool responses_to_chat(const json::Value& req, std::string& out, ResponsesInfo& info, DialectError& err);

// The thinking text a Responses reasoning item carries back as encrypted_content, and the reverse (empty: not ours).
std::string encrypt_reasoning(std::string_view text);
bool decrypt_reasoning(std::string_view value, std::string& text);

// Claude Code's billing header at the start of a system prompt changes on every request; its varying parts are
// pinned so the prompt keeps its cached prefix (Basalt does the same).
std::string pin_billing_stamp(std::string_view system);

// {"error": {"message", "type", "param", "code"}}: the Responses family's error body.
std::string responses_error_body(std::string_view message, std::string_view type = "invalid_request_error",
                                 std::string_view param = {}, std::string_view code = {});

}  // namespace fp4::server
