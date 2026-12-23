// ktrace.cpp - a kernel trace without nsys: a CUDA injection library (CUDA_INJECTION64_PATH) that records every kernel
// (graph nodes included) with CUPTI's activity API and writes them as CSV while the process runs. Made because nsys
// 2026.5.2 crashes every program that loads a model on this machine (Nibbler master's lab/ktrace, 2026-12-21; carried
// over to the Nano fork for lever 45 with the registers and shared memory per kernel added).
//
//   set CUDA_INJECTION64_PATH=<build>\bin\ktrace.dll, KTRACE_OUT=<file.csv>, PATH += <cuda>\lib\arm64 (cupti64_13.dll)
//   then run the program through tools\gpu.ps1 as usual.
//   CSV: start,end,corr,graph,node,gx,gy,gz,bx,regs,smem,stream,name (smem = static + dynamic bytes per CTA)
#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>

#include <thread>
#endif

#include <cstdio>
#include <cstdlib>
#include <mutex>

#include <cupti.h>

namespace {

std::mutex g_mu;
FILE* g_out = nullptr;

void CUPTIAPI buffer_requested(uint8_t** buf, size_t* size, size_t* max_records) {
    constexpr size_t kSize = 1u << 20;
#ifdef _WIN32
    *buf = static_cast<uint8_t*>(_aligned_malloc(kSize, 8));
#else
    *buf = static_cast<uint8_t*>(std::aligned_alloc(8, kSize));
#endif
    *size = kSize;
    *max_records = 0;
}

// Records go to the file as their buffers complete: a flush at process exit hangs (CUPTI after CUDA's teardown).
void CUPTIAPI buffer_completed(CUcontext, uint32_t, uint8_t* buf, size_t, size_t valid) {
    CUpti_Activity* rec = nullptr;
    std::lock_guard<std::mutex> lock(g_mu);
    while (cuptiActivityGetNextRecord(buf, valid, &rec) == CUPTI_SUCCESS) {
        if (rec->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL && rec->kind != CUPTI_ACTIVITY_KIND_KERNEL) continue;
        const auto* k = reinterpret_cast<const CUpti_ActivityKernel13*>(rec);
        std::fprintf(g_out, "%llu,%llu,%u,%u,%llu,%d,%d,%d,%d,%u,%d,%u,%s\n", (unsigned long long)k->start,
                     (unsigned long long)k->end, k->correlationId, k->graphId, (unsigned long long)k->graphNodeId, k->gridX,
                     k->gridY, k->gridZ, k->blockX, (unsigned)k->registersPerThread,
                     k->staticSharedMemory + k->dynamicSharedMemory, k->streamId, k->name ? k->name : "?");
    }
    std::fflush(g_out);
#ifdef _WIN32
    _aligned_free(buf);
#else
    std::free(buf);
#endif
}

// Every 100 ms: hand the finished buffers to buffer_completed (the last fraction of a second may be lost). Not a
// forced flush: that hands over records of kernels still running in a long graph, with zero times.
#ifdef _WIN32
DWORD WINAPI flusher(void*) {
    for (;;) {
        Sleep(100);
        cuptiActivityFlushAll(0);
    }
}
#else
void flusher() {
    for (;;) {
        usleep(100000);
        cuptiActivityFlushAll(0);
    }
}
#endif

}   // namespace

#ifdef _WIN32
extern "C" __declspec(dllexport) int InitializeInjection() {
#else
extern "C" __attribute__((visibility("default"))) int InitializeInjection() {
#endif
    const char* path = std::getenv("KTRACE_OUT");
    g_out = path ? std::fopen(path, "w") : nullptr;
    if (!g_out) return 0;
    std::fprintf(g_out, "start,end,corr,graph,node,gx,gy,gz,bx,regs,smem,stream,name\n");
    if (cuptiActivityRegisterCallbacks(buffer_requested, buffer_completed) != CUPTI_SUCCESS) return 0;
    if (cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) != CUPTI_SUCCESS) return 0;
#ifdef _WIN32
    CloseHandle(CreateThread(nullptr, 0, flusher, nullptr, 0, nullptr));
#else
    std::thread(flusher).detach();
#endif
    return 1;
}
