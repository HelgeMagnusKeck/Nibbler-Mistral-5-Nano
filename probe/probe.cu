// probe.cu - measures what the engine's design depends on, in a few seconds:
//   1. the GPU's properties as CUDA reports them;
//   2. how fast the GPU reads memory from its own share (cudaMalloc) and from Windows RAM (pinned, mapped;
//      managed; plain pageable when the GPU can address it) - this decides where the weights live;
//   3. what a kernel launch costs: plain, with a synchronize after each, and as nodes of a CUDA graph.
// On Linux the two memories are the device memory (cudaMalloc) and pinned host RAM; with unified memory (the DGX
// Spark) both are the same RAM, reached two ways.
// usage: probe [MiB per buffer, default 1024]
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));        \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)

#ifndef _WIN32
// The labels in main() name the Windows memories; Linux prints what the same allocations are there.
static const char* linux_label(const char* what) {
    if (!std::strcmp(what, "GPU share (cudaMalloc)")) return "device memory (cudaMalloc)";
    if (!std::strcmp(what, "Windows RAM, pinned + mapped")) return "host RAM, pinned + mapped";
    return what;
}
#endif

static bool soft(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
#ifndef _WIN32
    what = linux_label(what);
#endif
    std::printf("  %-34s not available: %s\n", what, cudaGetErrorString(e));
    cudaGetLastError();
    return false;
}

// Streams the whole buffer once; four 16-byte loads in flight per thread per step.
__global__ void read_kernel(const uint4* __restrict__ p, size_t n, unsigned* out) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    unsigned acc = 0;
    for (; i + 3 * stride < n; i += 4 * stride) {
        const uint4 a = __ldcs(p + i), b = __ldcs(p + i + stride), c = __ldcs(p + i + 2 * stride),
                    d = __ldcs(p + i + 3 * stride);
        acc ^= a.x ^ a.w ^ b.y ^ b.z ^ c.x ^ c.z ^ d.y ^ d.w;
    }
    for (; i < n; i += stride) {
        const uint4 a = __ldcs(p + i);
        acc ^= a.x ^ a.w;
    }
    if (acc == 0x9E3779B9u) out[0] = acc;   // keeps the loads alive
}

__global__ void empty_kernel() {}

struct Bw { double best, median; int blocks, threads; };

// Best launch shape of a few, 10 timed passes each; GB/s = 1e9 bytes per second.
static Bw read_bandwidth(const void* dev_ptr, size_t bytes, int sms, unsigned* out) {
    const size_t n = bytes / sizeof(uint4);
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    Bw best{0, 0, 0, 0};
    for (int per_sm : {4, 8, 16}) {
        for (int threads : {256, 512}) {
            const int blocks = sms * per_sm;
            read_kernel<<<blocks, threads>>>((const uint4*)dev_ptr, n, out);   // warm-up
            CK(cudaGetLastError());
            CK(cudaDeviceSynchronize());
            std::vector<double> gbs;
            for (int r = 0; r < 10; ++r) {
                CK(cudaEventRecord(a));
                read_kernel<<<blocks, threads>>>((const uint4*)dev_ptr, n, out);
                CK(cudaEventRecord(b));
                CK(cudaEventSynchronize(b));
                float ms = 0;
                CK(cudaEventElapsedTime(&ms, a, b));
                gbs.push_back(bytes / (ms * 1e-3) / 1e9);
            }
            std::sort(gbs.begin(), gbs.end());
            if (gbs.back() > best.best) best = {gbs.back(), gbs[gbs.size() / 2], blocks, threads};
        }
    }
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    return best;
}

static void report(const char* what, const Bw& r) {
#ifndef _WIN32
    what = linux_label(what);
#endif
    std::printf("  %-34s best %7.1f GB/s   median %7.1f GB/s   (%d blocks x %d threads)\n", what, r.best, r.median,
                r.blocks, r.threads);
}

static double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
    const size_t mib = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1024;
    const size_t bytes = mib << 20;

    // ---- 1. properties
    int dev = 0;
    CK(cudaSetDevice(dev));
    cudaDeviceProp p{};
    CK(cudaGetDeviceProperties(&p, dev));
    auto attr = [&](cudaDeviceAttr a) { int v = -1; cudaDeviceGetAttribute(&v, a, dev); return v; };
    const int sms = attr(cudaDevAttrMultiProcessorCount);
    size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    int rt = 0, drv = 0;
    cudaRuntimeGetVersion(&rt);
    cudaDriverGetVersion(&drv);
    std::printf("GPU %s, compute capability %d.%d, %d SMs\n", p.name, p.major, p.minor, sms);
    std::printf("  L2 %d KiB, shared memory per SM %d KiB, per block (opt-in) %d KiB\n",
                attr(cudaDevAttrL2CacheSize) / 1024, attr(cudaDevAttrMaxSharedMemoryPerMultiprocessor) / 1024,
                attr(cudaDevAttrMaxSharedMemoryPerBlockOptin) / 1024);
    std::printf("  integrated %d, can map host memory %d, pageable memory access %d, concurrent managed access %d\n",
                attr(cudaDevAttrIntegrated), attr(cudaDevAttrCanMapHostMemory),
                attr(cudaDevAttrPageableMemoryAccess), attr(cudaDevAttrConcurrentManagedAccess));
    std::printf("  GPU memory: %.1f GiB free of %.1f GiB; CUDA runtime %d, driver %d\n", free_b / 1073741824.0,
                total_b / 1073741824.0, rt, drv);

    unsigned* out = nullptr;
    CK(cudaMalloc(&out, 4));

    // ---- 2. read bandwidth
    std::printf("\nGPU reads a %zu MiB buffer:\n", mib);
    {
        void* d = nullptr;
        if (soft(cudaMalloc(&d, bytes), "GPU share (cudaMalloc)")) {
            CK(cudaMemset(d, 1, bytes));
            report("GPU share (cudaMalloc)", read_bandwidth(d, bytes, sms, out));
            CK(cudaFree(d));
        }
    }
    {
        void* h = nullptr;
        if (soft(cudaHostAlloc(&h, bytes, cudaHostAllocMapped | cudaHostAllocPortable), "Windows RAM, pinned + mapped")) {
            std::memset(h, 1, bytes);
            void* d = nullptr;
            CK(cudaHostGetDevicePointer(&d, h, 0));
            report("Windows RAM, pinned + mapped", read_bandwidth(d, bytes, sms, out));
            CK(cudaFreeHost(h));
        }
    }
    {
        void* m = nullptr;
        if (soft(cudaMallocManaged(&m, bytes), "managed (cudaMallocManaged)")) {
            std::memset(m, 1, bytes);   // first touch on the CPU
            report("managed, first CPU-touched", read_bandwidth(m, bytes, sms, out));
            CK(cudaFree(m));
        }
    }
    if (attr(cudaDevAttrPageableMemoryAccess) == 1) {
        void* h = std::malloc(bytes);
        std::memset(h, 1, bytes);
        report("plain malloc (pageable)", read_bandwidth(h, bytes, sms, out));
        std::free(h);
    } else {
        std::printf("  %-34s skipped: the GPU cannot address pageable memory\n", "plain malloc (pageable)");
    }

    // ---- 3. launch cost
    std::printf("\nKernel launch cost:\n");
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    for (int i = 0; i < 1000; ++i) empty_kernel<<<1, 32, 0, s>>>();
    CK(cudaStreamSynchronize(s));
    {
        const int n = 20000;
        const double t0 = now_us();
        for (int i = 0; i < n; ++i) empty_kernel<<<1, 32, 0, s>>>();
        CK(cudaStreamSynchronize(s));
        std::printf("  back-to-back launches             %6.2f us each\n", (now_us() - t0) / n);
    }
    {
        const int n = 2000;
        const double t0 = now_us();
        for (int i = 0; i < n; ++i) {
            empty_kernel<<<1, 32, 0, s>>>();
            CK(cudaStreamSynchronize(s));
        }
        std::printf("  launch + wait for it              %6.2f us each\n", (now_us() - t0) / n);
    }
    for (int nodes : {100, 400, 1000}) {
        cudaGraph_t g;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        for (int i = 0; i < nodes; ++i) empty_kernel<<<1, 32, 0, s>>>();
        CK(cudaStreamEndCapture(s, &g));
        CK(cudaGraphInstantiate(&ge, g, 0));
        CK(cudaGraphLaunch(ge, s));
        CK(cudaStreamSynchronize(s));
        const int reps = 50;
        const double t0 = now_us();
        for (int r = 0; r < reps; ++r) {
            CK(cudaGraphLaunch(ge, s));
            CK(cudaStreamSynchronize(s));
        }
        const double per = (now_us() - t0) / reps;
        std::printf("  graph of %4d kernels, run + wait  %8.1f us (%5.2f us a kernel)\n", nodes, per, per / nodes);
        CK(cudaGraphExecDestroy(ge));
        CK(cudaGraphDestroy(g));
    }
    CK(cudaStreamDestroy(s));
    CK(cudaFree(out));
    return 0;
}
