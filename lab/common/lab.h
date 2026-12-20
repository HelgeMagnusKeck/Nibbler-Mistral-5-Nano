// lab.h - the few things every lab program needs: error checks, timing GPU work with CUDA events, a raw
// read-speed baseline, and one line of output per measurement in a fixed format so that results from
// different programs and different days can be compared.
#pragma once
#include <cuda_runtime.h>

#include <algorithm>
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

namespace lab {

struct Timing {
    double best_ms = 0, median_ms = 0;
};

// Runs fn() twice to warm up, then `reps` times, each timed on the GPU between two events of stream s.
template <class F>
Timing time_gpu(F&& fn, int reps = 10, cudaStream_t s = nullptr) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    fn();
    fn();
    CK(cudaStreamSynchronize(s));
    std::vector<double> ms;
    for (int r = 0; r < reps; ++r) {
        CK(cudaEventRecord(a, s));
        fn();
        CK(cudaEventRecord(b, s));
        CK(cudaEventSynchronize(b));
        float t = 0;
        CK(cudaEventElapsedTime(&t, a, b));
        ms.push_back(t);
    }
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    std::sort(ms.begin(), ms.end());
    return {ms.front(), ms[ms.size() / 2]};
}

// One measurement, one line. `bytes` is what the kernel had to read from memory per run (0 if not a
// streaming test); GB/s uses 1e9 bytes. Lines start with RESULT so they can be collected with a search.
inline void report(const char* name, double bytes, Timing t) {
    if (bytes > 0)
        std::printf("RESULT %-44s | %8.1f MB | best %8.3f ms | median %8.3f ms | %6.1f GB/s best | %6.1f GB/s median\n",
                    name, bytes / 1e6, t.best_ms, t.median_ms, bytes / t.best_ms / 1e6, bytes / t.median_ms / 1e6);
    else
        std::printf("RESULT %-44s | best %8.3f ms | median %8.3f ms\n", name, t.best_ms, t.median_ms);
    std::fflush(stdout);
}

#ifdef __CUDACC__
// The raw read speed of this GPU right now: streams `bytes` at p with 16-byte loads and does nothing else.
// Every streaming benchmark prints this next to its own numbers, as the ceiling it is measured against.
__global__ void raw_read_kernel(const uint4* __restrict__ p, size_t n, unsigned* out) {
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

inline Timing raw_read(const void* dev_ptr, size_t bytes, unsigned* dev_scratch, int reps = 10) {
    int sms = 0;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    Timing t = time_gpu([&] { raw_read_kernel<<<sms * 16, 512>>>((const uint4*)dev_ptr, bytes / sizeof(uint4), dev_scratch); },
                        reps);
    report("raw read (ceiling)", (double)bytes, t);
    return t;
}
#endif

}   // namespace lab
