// routes.h - the route log of the model view (engine_api.h RouteRecord, GET /api/routes): a ring of the newest 4,096
// route records, written by one thread (the engine's launch thread) and read by any number of HTTP threads. Each cell
// is a seqlock of its own, so the writer never waits for a reader and a reader never sees a torn record (it skips a
// cell the writer lapped and says so). Header only: the real engine (src/engine) and the FakeEngine share it.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>

#include "src/server/engine_api.h"

namespace fp4::server {

class RouteLog {
public:
    static constexpr uint64_t kDepth = 4096;   // records kept (power of two): ~16 s at 256 tok/s, 2.4 MB
    static constexpr int64_t kWatchMs = 2000;  // watched(): read within this long

    RouteLog() : cells_(std::make_unique<Cell[]>(kDepth)) {}
    RouteLog(const RouteLog&) = delete;
    RouteLog& operator=(const RouteLog&) = delete;

    // Writer (one thread): someone read the log in the last 2 s. The engine records only then, so with no viewer a
    // round does exactly what it did before the model view existed. One steady_clock read.
    bool watched() const { return now_ms() - last_read_ms_.load(std::memory_order_relaxed) < kWatchMs; }

    // Writer: appends one record (seq is the log's own). experts: [kRouteLayers][kRouteTopK] expert numbers.
    void push(SlotId request, int32_t slot, int32_t token, const uint16_t* experts) {
        const uint64_t seq = head_.load(std::memory_order_relaxed);
        RouteRecord r;
        r.seq = seq, r.request = request, r.slot = slot, r.token = token;
        std::memcpy(r.experts, experts, sizeof r.experts);
        uint64_t w[kWords];
        std::memcpy(w, &r, sizeof w);
        Cell& c = cells_[seq & (kDepth - 1)];
        c.ver.store(2 * seq + 1, std::memory_order_relaxed);   // odd: being written
        std::atomic_thread_fence(std::memory_order_release);
        for (size_t i = 0; i < kWords; ++i) c.w[i].store(w[i], std::memory_order_relaxed);
        c.ver.store(2 * seq + 2, std::memory_order_release);
        head_.store(seq + 1, std::memory_order_release);
    }
    // The Qwen engine's form (src/engine: 40 layers x 8 experts as bytes). Its geometry is not this view's, so it
    // records nothing; it only keeps src/engine compiling in this fork.
    void push(SlotId, int32_t, int32_t, const uint8_t*) {}

    // Any thread: the records after `since` (engine_api.h Engine::routes). Marks the log watched.
    size_t read(uint64_t since, std::span<RouteRecord> out, RouteRead* rr) const {
        last_read_ms_.store(now_ms(), std::memory_order_relaxed);
        const uint64_t head = head_.load(std::memory_order_acquire);   // the next seq to be written
        RouteRead res;
        uint64_t start;
        if (since == 0 || since > head) {   // a new viewer (or one from before a restart): the newest few
            start = head - std::min<uint64_t>({kRouteFresh, out.size(), head - 1});
            res.dropped = since > head;
        } else {
            const uint64_t oldest = head > kDepth ? head - kDepth : 1;
            start = since;
            if (start < oldest) start = oldest, res.dropped = true;
        }
        const uint64_t end = start + std::min<uint64_t>(head - start, out.size());
        size_t n = 0;
        for (uint64_t s = start; s < end; ++s) {
            const Cell& c = cells_[s & (kDepth - 1)];
            const uint64_t v1 = c.ver.load(std::memory_order_acquire);
            uint64_t w[kWords];
            for (size_t i = 0; i < kWords; ++i) w[i] = c.w[i].load(std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint64_t v2 = c.ver.load(std::memory_order_relaxed);
            if (v1 != 2 * s + 2 || v2 != v1) {   // lapped by the writer while we read: gone
                res.dropped = true;
                continue;
            }
            std::memcpy(&out[n++], w, sizeof w);
        }
        res.next = end;
        if (rr) *rr = res;
        return n;
    }

    uint64_t head() const { return head_.load(std::memory_order_acquire); }

private:
    static constexpr size_t kWords = sizeof(RouteRecord) / 8;
    static_assert(sizeof(RouteRecord) % 8 == 0 && sizeof(RouteRecord) == 584);
    struct Cell {
        std::atomic<uint64_t> ver{0};
        std::atomic<uint64_t> w[kWords];   // the record as words: plain atomic loads, no torn-read UB
    };
    static int64_t now_ms() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }

    std::unique_ptr<Cell[]> cells_;
    std::atomic<uint64_t> head_{1};
    mutable std::atomic<int64_t> last_read_ms_{-1'000'000'000};
};

}  // namespace fp4::server
