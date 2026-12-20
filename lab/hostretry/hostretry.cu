// hostretry.cu - one question: after a pinned mapped cudaHostAlloc fails for want of RAM, does the next one work?
// The server's start retry (src/engine/engine.cpp) saw "resource already mapped (208)" from the same 19 GiB call.
// Usage: lab_hostretry <GiB to try> <GiB that fits> [hold <GiB>] [reset]: with hold, that much stays pinned while
// the first try runs (so it fails partway, as the server's did), and is freed before the retries.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
constexpr size_t kGiB = 1ull << 30;

cudaError_t alloc(size_t bytes, const char* what) {
    void* p = nullptr;
    const cudaError_t e = cudaHostAlloc(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable);
    std::printf("%-40s %6.1f GiB: %s (%d)\n", what, bytes / double(kGiB), cudaGetErrorString(e), int(e));
    std::printf("    at %p\n", p);
    if (e == cudaSuccess) cudaFreeHost(p);
    return e;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) { std::printf("usage: lab_hostretry <GiB to try> <GiB that fits> [hold <GiB>] [reset]\n"); return 1; }
    const size_t big = size_t(std::atof(argv[1]) * kGiB), fits = size_t(std::atof(argv[2]) * kGiB);
    bool reset = false;
    size_t hold = 0;
    for (int i = 3; i < argc; ++i) {
        if (std::strcmp(argv[i], "reset") == 0) reset = true;
        if (std::strcmp(argv[i], "hold") == 0 && i + 1 < argc) hold = size_t(std::atof(argv[++i]) * kGiB);
    }
    cudaSetDeviceFlags(cudaDeviceMapHost | cudaDeviceScheduleAuto);
    cudaFree(nullptr);
    alloc(fits, "fits, before any failure");
    void* held = nullptr;
    if (hold) {
        const cudaError_t e = cudaHostAlloc(&held, hold, cudaHostAllocMapped | cudaHostAllocPortable);
        std::printf("held %.1f GiB: %d\n", hold / double(kGiB), int(e));
    }
    void* p_try = nullptr;
    {
        const cudaError_t e = cudaHostAlloc(&p_try, big, cudaHostAllocMapped | cudaHostAllocPortable);
        std::printf("%-40s %6.1f GiB: %s (%d)\n", "the try", big / double(kGiB), cudaGetErrorString(e), int(e));
        if (e == cudaSuccess) cudaFreeHost(p_try);
    }
    if (held) {
        cudaFreeHost(held);
    }
    std::printf("cudaGetLastError after it: %d\n", int(cudaGetLastError()));
    alloc(big, "the try again, same size");
    alloc(fits, "fits, after the failure");
    alloc(fits, "fits, once more");
    if (reset) {
        std::printf("cudaDeviceReset: %d\n", int(cudaDeviceReset()));
        cudaSetDeviceFlags(cudaDeviceMapHost | cudaDeviceScheduleAuto);
        cudaFree(nullptr);
        alloc(fits, "fits, after cudaDeviceReset");
    }
    return 0;
}
