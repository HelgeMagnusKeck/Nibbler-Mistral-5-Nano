// agents.h - the agents view of the request monitor (monitor.h): its records grouped into conversations, one row per
// agent, and the details of one (task, thinking, answer, tool calls), as tools/llmtop.ps1 shows them. Read by the
// dashboard's routes GET /api/agents and /api/agents/detail.
//
// Grouping (llmtop's rules): the requests with the same system prompt and first user message are one conversation;
// one whose first user message starts with a summary ("Context summary:", ...) continues the latest conversation with
// the same system prompt; a request without tools that asks for a summary or a title (sys or task mention "summar" or
// "title") joins the conversation nearest in time (kind title/summary only when it stands alone) and never gives
// that conversation its title or task.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "src/server/monitor.h"

namespace fp4::server {

struct AgentRow {
    std::string key;          // stable id of the conversation
    std::string title;        // first user message, shortened (one line)
    std::string state;        // waiting, reading, thinking, writing, calling, tool, done, error
    std::string kind;         // main, subagent, title, summary
    int32_t requests = 0;     // requests in this conversation
    int32_t tools = 0;        // tool calls so far
    int32_t ctx_tokens = 0;   // prompt + output tokens of its latest request
    int32_t slot = -1;        // slot of its running request, -1 none
    double started_at = 0;    // seconds since 1970, first request
    double last_at = 0;       // latest activity
    bool active = false;      // a request runs
};

struct DetailLine {
    enum Kind : uint8_t { text, thinking, answer, call, info } kind = text;
    std::string s;
};

// Any thread; takes the monitor's locks briefly. Newest activity first, at most `max_rows`, within the last `window_s`.
// (Working agents first, by when their conversation began, so rows do not swap while several stream; then the rest
// by when they last finished. A request that ended in an error shows as error; its details show the error text.)
std::vector<AgentRow> list_agents(const Monitor&, double now_s, double window_s = 3 * 3600, size_t max_rows = 64);

// The details of one conversation: task, thinking, answer, tool calls of its latest request, wrapped to `width`.
// (Columns, by code points: wide characters take 2. `width` <= 0: no wrapping, one line per line of the text.
// Empty for an unknown key.)
std::vector<DetailLine> agent_details(const Monitor&, std::string_view key, int width);

}  // namespace fp4::server
