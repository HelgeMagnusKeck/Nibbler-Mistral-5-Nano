// hostmix.cu - what a read of pinned mapped host memory costs beyond its bytes, against the GPU share (lever 58: cold
// experts read in place). Four questions: the latency of one dependent load with its page known to the TLB or not; how
// many pages a second the walks deliver; whether L2 keeps host lines (the same few MB read again and again inside one
// kernel); and whether a bulk L2 prefetch or one touch per page makes the later loads of an expert's 1.5 MB short.
// Run: pwsh -File tools\gpu.ps1 -TimeoutSec 60 build\<name>\bin\hostmix.exe
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

#define CK(x)                                                                                        \
    do {                                                                                             \
        const cudaError_t e_ = (x);                                                                  \
        if (e_ != cudaSuccess) return std::printf("FAIL %s: %s\n", #x, cudaGetErrorString(e_)), 1;   \
    } while (0)

namespace {

__device__ __forceinline__ unsigned long long now() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__device__ __forceinline__ uint32_t ld32(const uint8_t* p) {
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint4 ld128(const uint8_t* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ void prefetch_l2(const uint8_t* p, uint32_t bytes) {
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
}

// The buffers hold zeros: the next address is a hash of the step plus the value just read, so each load waits for the
// one before. slots: how many places of `stride` bytes the chase visits; off: the line inside each.
__device__ __forceinline__ size_t slot_of(uint32_t i, uint32_t slots) { return (i * 2654435761u >> 7) % slots; }

__global__ void chase_kernel(const uint8_t* p, uint32_t slots, uint32_t stride, uint32_t off, int hops, int warm, int mode, uint32_t bytes,
                             int wait_us, float* out) {
    const int tid = threadIdx.x;
    if (mode == 1) {   // bulk prefetch of the whole region, pieces of 4 KB
        for (uint32_t o = tid * 4096u; o < bytes; o += blockDim.x * 4096u) prefetch_l2(p + o, 4096);
    } else if (mode == 2) {   // one 128-byte prefetch per 4 KB page
        for (uint32_t o = tid * 4096u; o < bytes; o += blockDim.x * 4096u) prefetch_l2(p + o + 3968, 128);
    } else if (mode == 3) {   // one prefetch per 64 KB
        for (uint32_t o = tid * 65536u; o < bytes; o += blockDim.x * 65536u) prefetch_l2(p + o + 3968, 128);
    }
    if (mode) {
        const unsigned long long t = now();
        while (now() - t < wait_us * 1000ull) {}
    }
    __syncthreads();
    if (tid != 0) return;
    uint32_t v = 0;
    if (warm)   // touch every slot's page (another line)
        for (uint32_t s = 0; s < slots; ++s) v += ld32(p + static_cast<size_t>(s) * stride + ((off + 2048) & 4095) + v);
    const unsigned long long t0 = now();
    for (int i = 0; i < hops; ++i) v = ld32(p + slot_of(static_cast<uint32_t>(i) + 1u, slots) * stride + off + v);
    const unsigned long long t1 = now();
    unsigned long long t2 = t1;
    for (int i = 0; i < hops; ++i) v = ld32(p + slot_of(static_cast<uint32_t>(i) + 1u, slots) * stride + off + v);
    t2 = now();
    out[0] = static_cast<float>(t1 - t0) / hops + v, out[1] = static_cast<float>(t2 - t1) / hops + v;
}

// Every thread reads 16 bytes at a time; a CTA of 256 threads takes 4 KB pieces b, b + grid, ... of the region, `reps`
// times over, each time shifted by some CTAs (another SM reads the piece).
__global__ void sweep_kernel(const uint8_t* p, size_t bytes, int reps, uint32_t* sink) {
    const size_t n = bytes / 4096;
    uint32_t x = 0;
    for (int r = 0; r < reps; ++r)
        for (size_t i = (blockIdx.x + 61u * r) % gridDim.x; i < n; i += gridDim.x) {
            const uint4 v = ld128(p + i * 4096 + 16 * threadIdx.x);
            x ^= v.x ^ v.y ^ v.z ^ v.w;
        }
    if (x == 0x12345678u) *sink = x;
}

// One 128-byte line per `stride` bytes over the region, in a scattered order (8 lanes a line).
__global__ void pages_kernel(const uint8_t* p, uint32_t slots, uint32_t stride, uint32_t* sink) {
    const uint32_t lines = blockDim.x / 8;
    uint32_t x = 0;
    for (uint32_t i = blockIdx.x * lines + threadIdx.x / 8; i < slots; i += gridDim.x * lines) {
        const uint32_t s = static_cast<uint32_t>((static_cast<unsigned long long>(i) * 40503u) % slots);   // slots a power of two: a permutation
        const uint4 v = ld128(p + static_cast<size_t>(s) * stride + 16 * (threadIdx.x & 7));
        x ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (x == 0x12345678u) *sink = x;
}

double med(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int run() {
    constexpr size_t G = size_t(1) << 30, N = 2 * G;
    uint8_t *dev = nullptr, *h0 = nullptr, *h1 = nullptr;
    void *d0 = nullptr, *d1 = nullptr;
    CK(cudaMalloc(&dev, N));
    CK(cudaHostAlloc(reinterpret_cast<void**>(&h0), N, cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostAlloc(reinterpret_cast<void**>(&h1), N, cudaHostAllocMapped | cudaHostAllocPortable | cudaHostAllocWriteCombined));
    CK(cudaHostGetDevicePointer(&d0, h0, 0));
    CK(cudaHostGetDevicePointer(&d1, h1, 0));
    const uint8_t* p[3] = {dev, static_cast<uint8_t*>(d0), static_cast<uint8_t*>(d1)};
    const char* nm[3] = {"share", "host", "host wc"};
    for (int k = 0; k < 3; ++k) CK(cudaMemset(const_cast<uint8_t*>(p[k]), 0, N));
    uint32_t* sink = nullptr;
    float* out = nullptr;
    CK(cudaMalloc(&sink, 64));
    CK(cudaMalloc(&out, 64));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    auto flush = [&]() { sweep_kernel<<<192, 256>>>(dev + G, size_t(512) << 20, 1, sink); };   // 512 MB of the share: L2 empty of the rest
    auto flush_tlb = [&](int k) { pages_kernel<<<192, 256>>>(p[k] + G, 262144u, 4096u, sink); };   // 1 GiB of the same kind, every page

    std::printf("one dependent load, ns (first pass / the same lines again)\n");
    for (int k = 0; k < 3; ++k) {
        float o[2];
        struct Case {
            const char* name;
            uint32_t slots, stride;
            int hops, warm, mode;
        };
        const Case cs[] = {{"1 GiB, new page each", 262144, 4096, 2048, 0, 0},
                           {"1 GiB, 64 KB apart", 16384, 65536, 2048, 0, 0},
                           {"1.5 MB, pages touched", 384, 4096, 256, 1, 0},
                           {"1.5 MB, cold", 384, 4096, 256, 0, 0},
                           {"1.5 MB, bulk prefetch 40 us before", 384, 4096, 256, 0, 1},
                           {"1.5 MB, a prefetch per 4 KB page", 384, 4096, 256, 0, 2},
                           {"1.5 MB, a prefetch per 64 KB", 384, 4096, 256, 0, 3}};
        for (const Case& c : cs) {
            std::vector<double> a, b;
            for (int r = 0; r < 7; ++r) {
                flush_tlb(k);
                flush();
                // another 16 MB piece each time
                chase_kernel<<<1, 128>>>(p[k] + (c.slots <= 384 ? static_cast<size_t>(r) * (16u << 20) : 0), c.slots, c.stride, 128u * (r + 1), c.hops, c.warm,
                                         c.mode, 384u * 4096u, 40, out);
                CK(cudaMemcpy(o, out, sizeof o, cudaMemcpyDeviceToHost));
                a.push_back(o[0]), b.push_back(o[1]);
            }
            std::printf("  %-8s %-36s %7.0f / %7.0f\n", nm[k], c.name, med(a), med(b));
        }
    }
    std::printf("the same region again and again inside one kernel, GB/s (192 CTAs of 256)\n");
    for (int k = 0; k < 3; ++k) {
        std::printf("  %-8s", nm[k]);
        for (const size_t mb : {1, 2, 4, 8, 16, 32, 1024}) {
            const int reps = mb >= 1024 ? 1 : static_cast<int>(512 / mb);
            std::vector<double> t;
            for (int r = 0; r < 5; ++r) {
                CK(cudaEventRecord(e0));
                sweep_kernel<<<192, 256>>>(p[k], mb << 20, reps, sink);
                CK(cudaEventRecord(e1));
                CK(cudaEventSynchronize(e1));
                float ms = 0;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                t.push_back(static_cast<double>(mb << 20) * reps / (ms * 1e6));
            }
            std::printf("  %zu MB: %5.0f", mb, med(t));
        }
        std::printf("\n");
    }
    std::printf("one 128-byte line per page, scattered, million pages a second (192 CTAs of 256)\n");
    for (int k = 0; k < 3; ++k) {
        std::printf("  %-8s", nm[k]);
        for (const uint32_t mb : {64, 128, 256, 512, 1024, 2048})
            for (const uint32_t stride : {4096u, 65536u}) {
                const uint32_t slots = static_cast<uint32_t>((static_cast<size_t>(mb) << 20) / stride);
                std::vector<double> t;
                for (int r = 0; r < 5; ++r) {
                    CK(cudaEventRecord(e0));
                    pages_kernel<<<192, 256>>>(p[k], slots, stride, sink);
                    CK(cudaEventRecord(e1));
                    CK(cudaEventSynchronize(e1));
                    float ms = 0;
                    CK(cudaEventElapsedTime(&ms, e0, e1));
                    t.push_back(slots / (ms * 1e3));
                }
                std::printf("  %u MB/%uK: %4.0f", mb, stride / 1024, med(t));
            }
        std::printf("\n");
    }
    CK(cudaFreeHost(h0));
    CK(cudaFreeHost(h1));
    return 0;
}

}  // namespace

int main() { return run(); }
