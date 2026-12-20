// tool_order.cpp - ToolOrder (tool_order.h). A request's names go into a small hash set once; each remembered order
// is then scanned once, so a request with n tools costs about 64 * n lookups (microseconds for agent tool lists).
#include "src/server/tool_order.h"

#include <algorithm>
#include <unordered_map>
#include <unordered_set>

namespace fp4::server {

std::vector<size_t> ToolOrder::arrange(const std::vector<std::string_view>& names) {
    std::vector<size_t> sent(names.size());
    for (size_t i = 0; i < names.size(); ++i) sent[i] = i;
    if (names.size() < 2) return sent;
    std::unordered_map<std::string_view, size_t> index;
    for (size_t i = 0; i < names.size(); ++i)
        if (!index.emplace(names[i], i).second) return sent;   // a name twice: as sent, and not remembered

    std::lock_guard lock(mu_);
    const std::vector<std::string>* best = nullptr;
    size_t shared = 0;
    for (auto it = orders_.rbegin(); it != orders_.rend(); ++it) {   // most recent first: ties go to the newest
        size_t n = 0;
        for (const std::string& name : *it) n += index.count(name);
        if (n > shared) {
            best = &*it;
            shared = n;
        }
    }
    std::vector<size_t> order;
    if (best && shared * 2 >= names.size()) {
        std::unordered_set<std::string_view> known;
        for (const std::string& name : *best) {
            known.insert(name);
            if (const auto f = index.find(name); f != index.end()) order.push_back(f->second);
        }
        for (size_t i = 0; i < names.size(); ++i)
            if (!known.count(names[i])) order.push_back(i);
    } else {
        order = sent;
    }
    std::vector<std::string> result;
    result.reserve(order.size());
    for (size_t i : order) result.emplace_back(names[i]);
    // Move the result to the most recent place (drop an equal one first), at most 64 kept.
    for (auto it = orders_.begin(); it != orders_.end(); ++it)
        if (*it == result) {
            orders_.erase(it);
            break;
        }
    orders_.push_back(std::move(result));
    while (orders_.size() > kRemembered) orders_.pop_front();
    return order;
}

}  // namespace fp4::server
