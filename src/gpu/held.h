// held.h - what a nibbler process holds of the GPU's memory by its own count (gpu::held in gpu.h), and that count read
// back from its GET /health answer ("memory"), for a --plan beside a running server on Linux (gpu.h server_on_port).
// Header only, no CUDA: the server component (which does not link src/gpu) writes it, its tests read it.
#pragma once

#include <charconv>
#include <cstdint>
#include <optional>
#include <string_view>
#include <system_error>

namespace fp4::gpu {

struct Held {
    uint64_t device = 0;   // cudaMalloc: the engine's block, the vision tower and its cache
    uint64_t pinned = 0;   // cudaHostAlloc: pinned mapped host memory
};

// Held from an HTTP answer or its body: the first "memory" object with "device" and "pinned" numbers. Empty when
// there is none (an older server, 0.4.6 and before, or no answer).
inline std::optional<Held> held_from_health(std::string_view answer) {
    const size_t at = answer.find("\"memory\"");
    if (at == std::string_view::npos) return std::nullopt;
    const size_t open = answer.find('{', at), close = answer.find('}', at);
    if (open == std::string_view::npos || close == std::string_view::npos || close < open) return std::nullopt;
    const std::string_view obj = answer.substr(open, close - open);
    const auto space = [&](size_t i) {
        while (i < obj.size() && (obj[i] == ' ' || obj[i] == '\t' || obj[i] == '\n' || obj[i] == '\r')) ++i;
        return i;
    };
    const auto number = [&](std::string_view key, uint64_t& v) {
        size_t i = obj.find(key);
        if (i == std::string_view::npos) return false;
        i = space(i + key.size());
        if (i >= obj.size() || obj[i] != ':') return false;
        i = space(i + 1);
        return std::from_chars(obj.data() + i, obj.data() + obj.size(), v).ec == std::errc();
    };
    Held h;
    if (!number("\"device\"", h.device) || !number("\"pinned\"", h.pinned)) return std::nullopt;
    return h;
}

}  // namespace fp4::gpu
