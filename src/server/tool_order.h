// tool_order.h - Basalt's stable tool order (S14 2.9 rule 2): the tools block is rendered before the conversation,
// so a client that sends the same tools in another order would make the whole prompt read again. The server
// remembers the last 64 orders of tool names (all clients together, in memory only) and puts a request's tools into
// the remembered order that shares the most names with it, if that is at least half of them; tools that order lacks
// follow in the order sent. One tool, or a name sent twice, stays as sent.
#pragma once

#include <cstddef>
#include <deque>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace fp4::server {

class ToolOrder {
public:
    // The order to render the tools in: indices into `names` (the request's names, in the order sent). Remembers the
    // result as the most recent order. Thread-safe.
    std::vector<size_t> arrange(const std::vector<std::string_view>& names);

    static constexpr size_t kRemembered = 64;

private:
    std::mutex mu_;
    std::deque<std::vector<std::string>> orders_;   // most recent last
};

}  // namespace fp4::server
