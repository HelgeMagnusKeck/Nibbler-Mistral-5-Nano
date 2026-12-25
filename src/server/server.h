// server.h - the HTTP API of the engine (docs/spec/14-api-compat.md): OpenAI chat and text completions, Anthropic
// Messages and OpenAI Responses, streamed or not, with tools, reasoning effort, the answer room, logprobs, stop
// strings and cancellation, and the status routes llmtop, the speed test and the controller read (/health, /props,
// /slots, /metrics, /api/monitor), for Mistral 5 Nano (images through vision.h; video is refused). Built on fp4_net,
// fp4_chat and an Engine (engine_api.h): the Nano engine (src/nano) or the FakeEngine.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "src/gpu/held.h"
#include "src/server/engine_api.h"
#include "src/server/vision.h"
#include "src/text/tokenizer.h"

namespace fp4::server {

// The product version, as released: /props (build_info and nibbler.version) and the first line of nibbler --help.
// tools/release/package.ps1 -Version writes the same number into package.json; keep the two equal.
inline constexpr const char* kVersion = "0.4.16";

struct ServerConfig {
    std::string address = "127.0.0.1";              // "0.0.0.0" for the LAN
    uint16_t port = 8086;                            // 0: any free port (tests)
    std::string model_id = "mistral-5-nano";
    std::string api_key;                             // set: every route but /health needs it
    // llmtop reads /metrics only when build_info starts with "basalt" (S14 question 3).
    std::string build_info = std::string("basalt-compatible nibbler ") + kVersion;
    std::string model_path;                          // shown in /props
    std::string checkpoint;                          // the checkpoint folder's own name, never its path: /v1/status
                                                     // "checkpoint" (null when empty), what --alias would hide
    uint32_t keepalive_ms = 10'000;                  // ": keep-alive" after this much silence in a stream
    uint32_t max_connections = 128;
    // The answer room of a thinking request (S14 2.8): -1 Basalt's auto rule (max(512, cap/4), at most cap/2, for a
    // cap of 32 or more), 0 off, N that many tokens kept for the answer.
    int32_t answer_room = -1;
    int32_t thinking_loop_tokens = 256;              // one token this often in a row inside the thinking ends it; 0 off
    // A call to a tool the request does not offer: false (the default) a tool call like the others, so an agent can
    // answer that the tool does not exist; true the text the model wrote ("[TOOL_CALLS]name[ARGS]{...}", 0.4.12's
    // behaviour; --unknown-calls-as-text). A request without tools (or with tool_choice none), and a name no client
    // could have offered, get the text either way (generate.cpp start_parser, src/chat Parser).
    bool unknown_calls_as_text = false;
    // Without an API key (S14 2.2): Host names allowed besides IPs, localhost, *.localhost and the server's own names
    // ("*" any; ".example.com" it and below), and web origins allowed to POST ("*" any page).
    std::vector<std::string> allowed_hosts;
    std::vector<std::string> trusted_origins;
    // Images (vision.h): on when the server is given an encoder and this is enabled.
    VisionConfig vision;
    // GET /health's "memory" (nibbler with the Nano engine: gpu::held, the engine's arena and pinned memory): a
    // --plan of the Qwen server beside this one on Linux counts it as free (gpu.h server_on_port). Empty: no
    // "memory" (the FakeEngine).
    std::function<gpu::Held()> held_memory;
    // Tests only (tests/server), called on a request's connection thread: answer_sent right after its answer, or its
    // stream's end, went out (/v1/status counts the end before); ids_taken after each batch of the engine's ids was
    // handled (a hook that throws stands for any exception while the engine still runs the request). Empty: nothing.
    std::function<void()> answer_sent;
    std::function<void()> ids_taken;
};

class ApiServer {
public:
    // `engine`, `tok` and `tower` must outlive the server. `tower` null: images are refused (vision off).
    ApiServer(const ServerConfig& config, Engine& engine, const text::Tokenizer& tok, TowerBackend* tower = nullptr);
    ~ApiServer();
    ApiServer(const ApiServer&) = delete;
    ApiServer& operator=(const ApiServer&) = delete;

    bool start();                       // false: error() says why
    const char* error() const;
    uint16_t port() const;
    // Running requests are cancelled after grace_ms; returns when every connection has ended.
    void stop(uint32_t grace_ms = 5'000);

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace fp4::server
