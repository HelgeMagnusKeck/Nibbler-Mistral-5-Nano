// monitor.h - what the status routes tell about requests (S14 2.12): the monitor's last 100 requests with their
// input, growing output, thinking and calls (/api/monitor, read by llmtop's agents view), and the finished-request
// lines and running totals of /metrics. Written by the connection threads, never by the launch thread.
#pragma once

#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "src/json/json.h"

namespace fp4::server {

struct JsonStore;   // util.h

// A request as the monitor keeps it: long data: URLs and base64 image data are replaced by a short note (their
// bytes are counted), so the monitor's 131,072 characters hold the conversation, not the pictures (a refused
// picture request is recorded too). Returns `v` itself (no copy) when there is nothing to shorten; the copy's parts
// live in `store`.
json::Value elide_media(const json::Value& v, JsonStore& store);

// A text the monitor keeps up to a number of characters (code points); `cut` once something was dropped.
struct LimitedText {
    std::string text;
    size_t chars = 0;
    bool cut = false;
    void add(std::string_view piece, size_t limit);
};

inline constexpr size_t kMonitorChars = 131072;   // per input, output, reasoning, response and call arguments
inline constexpr size_t kMonitorRecords = 100;
inline constexpr size_t kMonitorTools = 128;
inline constexpr size_t kMonitorCalls = 64;

struct AgentFacts;   // agents.cpp: what the agents view reads from a request's input, once

struct MonitorRecord {
    std::mutex mu;   // guards everything below once the record is listed
    std::string id;  // 12 hex digits
    std::string path;
    std::string model;           // the name the request asked for (the served one when it named none)
    double started_at = 0;       // arrival, seconds since 1970
    double finished_at = -1;     // < 0: running
    std::string state = "queued";  // queued, generating, completed, error
    bool stream = false;
    std::string response_format = "null";   // JSON text
    LimitedText input, output, reasoning, response;
    std::string tools = "[]";    // JSON text: the offered tools, shortened
    struct Call {
        std::string id, name;
        LimitedText arguments;
    };
    std::vector<Call> calls;
    bool calls_cut = false;
    std::string error;           // empty: null
    int http_status = 0;
    std::string usage = "null", timings = "null";   // JSON text
    double first_token_s = -1;   // < 0: null
    uint64_t seed = 0;
    bool has_seed = false;
    // For the agents view (agents.h), not in the JSON: the slot of the running pass (-1 while queued, after the
    // end the last one), the prompt's tokens (set at submit) and the tokens written so far.
    int32_t slot = -1;
    int32_t prompt_tokens = 0, output_tokens = 0;
    std::shared_ptr<const AgentFacts> agent_facts;   // filled by agents.cpp once the input is there
};

class Monitor {
public:
    // A new record, listed at once (newest first; the oldest finished ones go beyond kMonitorRecords).
    std::shared_ptr<MonitorRecord> open(std::string_view path, double started_at);
    // GET /api/monitor
    std::string list_json() const;
    // GET /api/monitor?id=: false if unknown
    bool detail_json(std::string_view id, std::string& out) const;
    // POST /api/monitor/clear: drops finished records, returns how many still run.
    size_t clear();
    // The listed records, newest first: a copy of the list (each record still under its own mutex).
    std::vector<std::shared_ptr<MonitorRecord>> snapshot() const;

private:
    mutable std::mutex mu_;
    std::deque<std::shared_ptr<MonitorRecord>> records_;   // newest first
};

// One line of /metrics `requests`.
struct FinishedRequest {
    std::string id, path, finish;
    int32_t slot = -1;
    double time = 0, duration_s = 0;
    int32_t prompt_tokens = 0, reused = 0, output_tokens = 0;
    double prompt_ms = 0, ttft_s = -1, draft_len = 0;
    double decode_tok_s = -1;   // < 0: no rate, shown as null (fewer than two tokens: no interval to measure over)
    int32_t drafts_offered = 0, drafts_accepted = 0;
    double decode_ms = 0;
};

class Metrics {
public:
    explicit Metrics(double since);
    void add(const FinishedRequest& r);
    // The JSON of /metrics; `engine` is JSON text for the "engine" member (or empty).
    std::string json(std::string_view engine) const;

private:
    mutable std::mutex mu_;
    std::deque<FinishedRequest> last_;   // newest first, at most 12
    int64_t since_;
    int64_t requests_ = 0, prompt_ = 0, reused_ = 0, written_ = 0;
    double prompt_ms_ = 0, decode_ms_ = 0;
};

}  // namespace fp4::server
