// stream.cpp - stream, graph, done word, event timer, read probe.
#include "src/gpu/stream.h"

#ifdef _WIN32
#include <windows.h>
#else
#include "src/sys/linux.h"
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>

#include "src/gpu/kernels.h"

namespace fp4::gpu {

Result<Stream> Stream::create(int priority) {
    Stream s;
    FP4_CUDA(cudaStreamCreateWithPriority(&s.s_, cudaStreamNonBlocking, priority));
    return s;
}

Stream::~Stream() {
    if (s_) cudaStreamDestroy(s_);
}

Result<void> Stream::sync() const { return check(cudaStreamSynchronize(s_), "cudaStreamSynchronize"); }

namespace {

// NIBBLER_GRAPH_MEM=1 (development, issue #4): one stderr line per graph with the device memory its capture and its
// instantiation took, from cudaMemGetInfo and from Windows' dedicated counter of this process, and the driver's
// per-thread local memory (cudaLimitStackSize: the driver grows it for the largest stack a launched kernel needs,
// for all 48 x 1,536 threads at once: 72 KiB per byte)
struct GraphProbe {
    bool on = std::getenv("NIBBLER_GRAPH_MEM") != nullptr;
    int n = 0;
    size_t free0 = 0, free_begin = 0;   // cudaMemGetInfo's free bytes before the first capture and before this one
    uint64_t ded0 = 0, ded_begin = 0;
};
thread_local GraphProbe g_probe;

size_t cuda_free() {
    size_t f = 0, t = 0;
    return cudaMemGetInfo(&f, &t) == cudaSuccess ? f : 0;
}

uint64_t dedicated_now() {
#ifdef _WIN32
    auto m = process_memory();
    return m ? m->dedicated : 0;
#else
    return 0;
#endif
}

}  // namespace

Result<void> Graph::begin(cudaStream_t stream) {
    if (g_probe.on) {
        g_probe.free_begin = cuda_free();
        g_probe.ded_begin = dedicated_now();
        if (g_probe.n == 0) g_probe.free0 = g_probe.free_begin, g_probe.ded0 = g_probe.ded_begin;
    }
    return check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
}

Result<Graph> Graph::finish(cudaGraph_t graph, cudaStream_t stream) {
    Graph out;
    size_t n = 0;
    cudaError_t e = cudaGraphGetNodes(graph, nullptr, &n);
    cudaGraphInstantiateParams params{};
    params.flags = cudaGraphInstantiateFlagUpload;
    params.uploadStream = stream;
    const size_t free_captured = g_probe.on ? cuda_free() : 0;
    if (e == cudaSuccess) e = cudaGraphInstantiateWithParams(&out.exec_, graph, &params);
    cudaGraphDestroy(graph);
    if (g_probe.on) {
        if (e == cudaSuccess) (void)cudaStreamSynchronize(stream);   // the upload done
        const size_t free_after = cuda_free();
        const uint64_t ded = dedicated_now();
        constexpr double mib = 1024.0 * 1024.0;
        size_t stack = 0;
        (void)cudaDeviceGetLimit(&stack, cudaLimitStackSize);
        std::fprintf(stderr,
                     "graph mem #%d: stack limit %zu B, %zu nodes, capture %+.2f MiB, instantiate+upload %+.2f MiB%s; "
                     "dedicated %+.2f MiB; since the first graph %.2f MiB (dedicated %.2f MiB)\n",
                     g_probe.n, stack, n, (static_cast<double>(g_probe.free_begin) - static_cast<double>(free_captured)) / mib,
                     (static_cast<double>(free_captured) - static_cast<double>(free_after)) / mib,
                     e == cudaSuccess ? "" : " FAILED",
                     (static_cast<double>(ded) - static_cast<double>(g_probe.ded_begin)) / mib,
                     (static_cast<double>(g_probe.free0) - static_cast<double>(free_after)) / mib,
                     (static_cast<double>(ded) - static_cast<double>(g_probe.ded0)) / mib);
        ++g_probe.n;
    }
    FP4_TRY(check(e, "cudaGraphInstantiateWithParams"));
    if (params.result_out != cudaGraphInstantiateSuccess)
        return fail("graph instantiation failed (result {})", static_cast<int>(params.result_out));
    out.nodes_ = n;
    return out;
}

Graph::~Graph() {
    if (exec_) cudaGraphExecDestroy(exec_);
}

Result<DoneWord> DoneWord::create(Arena& arena) {
    DoneWord w;
    auto span = arena.mapped(64, "control: done word");
    if (!span) return std::unexpected(span.error());
    w.span_ = *span;
    w.reset(0);
    return w;
}

Result<void> DoneWord::wait(uint32_t seq, cudaStream_t stream, double timeout_ms) const {
    const auto start = std::chrono::steady_clock::now();
    for (uint32_t spins = 1;; ++spins) {
        if (load() == seq) return {};
#ifdef _WIN32
        YieldProcessor();
#else
        sys::cpu_pause();
#endif
        if ((spins & 0xFFFF) == 0) {
            cudaError_t e = cudaStreamQuery(stream);
            if (e != cudaSuccess && e != cudaErrorNotReady) return check(e, "waiting for the done word");
            if (e == cudaSuccess && load() != seq)
                return fail("the stream is idle but the done word is {} instead of {}", load(), seq);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            if (ms > timeout_ms) return fail("done word {} not seen after {:.0f} ms (it holds {})", seq, ms, load());
        }
    }
}

Result<EventTimer> EventTimer::create() {
    EventTimer t;
    FP4_CUDA(cudaEventCreate(&t.a_));
    FP4_CUDA(cudaEventCreate(&t.b_));
    return t;
}

EventTimer::~EventTimer() {
    if (a_) cudaEventDestroy(a_);
    if (b_) cudaEventDestroy(b_);
}

Result<double> EventTimer::ms() const {
    FP4_CUDA(cudaEventSynchronize(b_));
    float ms = 0;
    FP4_CUDA(cudaEventElapsedTime(&ms, a_, b_));
    return static_cast<double>(ms);
}

Result<double> read_gbps(const void* p, size_t bytes, cudaStream_t stream, int reps) {
    auto timer = EventTimer::create();
    if (!timer) return std::unexpected(timer.error());
    double best = 1e30;
    for (int r = 0; r <= reps; ++r) {
        FP4_TRY(timer->start(stream));
        FP4_CUDA(enqueue_read(p, bytes, device().sms, stream));
        FP4_TRY(timer->stop(stream));
        auto ms = timer->ms();
        if (!ms) return std::unexpected(ms.error());
        if (r > 0) best = std::min(best, *ms);   // run 0 warms up
    }
    FP4_CUDA(cudaStreamSynchronize(stream));
    return static_cast<double>(bytes) / (best * 1e6);
}

}  // namespace fp4::gpu
