// stream.h - host-side helpers for the launch scheme of design F3 / lab/graph: a stream, a captured and uploaded
// graph (one per window shape), the mapped done word the launch thread spins on, an event timer and the
// read-speed probe. Kernels themselves use src/gpu/kernels.cuh.
#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <utility>

#include "src/gpu/arena.h"
#include "src/gpu/gpu.h"

namespace fp4::gpu {

// An owned non-blocking stream. priority: 0 = normal; DeviceInfo::priority_greatest = highest.
class Stream {
public:
    static Result<Stream> create(int priority = 0);
    Stream() = default;
    Stream(Stream&& o) noexcept : s_(std::exchange(o.s_, nullptr)) {}
    Stream& operator=(Stream&& o) noexcept {
        std::swap(s_, o.s_);
        return *this;
    }
    ~Stream();
    cudaStream_t get() const noexcept { return s_; }
    Result<void> sync() const;

private:
    cudaStream_t s_ = nullptr;
};

// One executable graph, built once at start (S15 checklist 13). Node parameters are never updated: per-step
// values live in device or mapped memory (lab/graph 2).
class Graph {
public:
    // Captures everything `record()` enqueues on `stream` (kernels launched with launch_pdl get programmatic
    // edges), instantiates the graph and uploads it on `stream`. `record` returns Result<void>.
    template <class F>
    static Result<Graph> capture(cudaStream_t stream, F&& record) {
        FP4_TRY(begin(stream));
        Result<void> r = record();
        cudaGraph_t g = nullptr;
        cudaError_t e = cudaStreamEndCapture(stream, &g);
        if (!r) {
            if (g) cudaGraphDestroy(g);
            return std::unexpected(r.error());
        }
        FP4_TRY(check(e, "cudaStreamEndCapture"));
        return finish(g, stream);
    }
    Graph() = default;
    Graph(Graph&& o) noexcept : exec_(std::exchange(o.exec_, nullptr)), nodes_(o.nodes_) {}
    Graph& operator=(Graph&& o) noexcept {
        std::swap(exec_, o.exec_);
        nodes_ = o.nodes_;
        return *this;
    }
    ~Graph();

    Result<void> launch(cudaStream_t stream) const { return check(cudaGraphLaunch(exec_, stream), "cudaGraphLaunch"); }
    size_t nodes() const noexcept { return nodes_; }

private:
    static Result<void> begin(cudaStream_t stream);
    static Result<Graph> finish(cudaGraph_t graph, cudaStream_t stream);
    cudaGraphExec_t exec_ = nullptr;
    size_t nodes_ = 0;
};

// A 32-bit word in mapped host memory that the last kernel of a round sets to the round's sequence number
// (signal_done or enqueue_done); the launch thread spins on it: the host knows 0.1 us after the GPU wrote it
// (lab/graph 3). One cache line of its own.
class DoneWord {
public:
    static Result<DoneWord> create(Arena& arena);
    DoneWord() = default;

    uint32_t* device_ptr() const noexcept { return static_cast<uint32_t*>(span_.dev); }
    uint32_t load() const noexcept {
        return std::atomic_ref<uint32_t>(*static_cast<uint32_t*>(span_.host)).load(std::memory_order_acquire);
    }
    void reset(uint32_t value) noexcept {
        std::atomic_ref<uint32_t>(*static_cast<uint32_t*>(span_.host)).store(value, std::memory_order_release);
    }

    // Spins until the word equals `seq`. Every 2^16 spins it asks the stream for an error (a failed kernel never
    // writes the word); gives up after `timeout_ms`. Never sleeps (S15 checklist 7).
    Result<void> wait(uint32_t seq, cudaStream_t stream, double timeout_ms = 2000.0) const;

private:
    HostSpan span_;
};

// Time between two points of a stream, from CUDA events.
class EventTimer {
public:
    static Result<EventTimer> create();
    EventTimer() = default;
    EventTimer(EventTimer&& o) noexcept : a_(std::exchange(o.a_, nullptr)), b_(std::exchange(o.b_, nullptr)) {}
    EventTimer& operator=(EventTimer&& o) noexcept {
        std::swap(a_, o.a_);
        std::swap(b_, o.b_);
        return *this;
    }
    ~EventTimer();
    Result<void> start(cudaStream_t s) const { return check(cudaEventRecord(a_, s), "cudaEventRecord"); }
    Result<void> stop(cudaStream_t s) const { return check(cudaEventRecord(b_, s), "cudaEventRecord"); }
    Result<double> ms() const;   // waits for the stop event

private:
    cudaEvent_t a_ = nullptr, b_ = nullptr;
};

// Read speed of `bytes` at `p` (device or mapped memory) in GB/s (1e9), best of `reps` after one warm-up: the
// fingerprint of where memory lives (share ~280, mapped or spilled 240-260; lab/memory).
Result<double> read_gbps(const void* p, size_t bytes, cudaStream_t stream, int reps = 3);

}  // namespace fp4::gpu
