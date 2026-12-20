// memory.cu - where do ~24 GiB of weights and a ~20 GiB lookup table live, and how fast does the GPU read them?
// Every CUDA memory kind this machine offers, allocated in pieces up to a cap, read by the GPU piece by piece and
// all at once; the decode access pattern (one small kernel per weight matrix); random 128-byte row gathers from a
// big table; and two kinds read at the same time. One mode per process run, each well under a minute.
//
// usage: lab_memory info
//        lab_memory limit   <kind> <cap GiB> <piece GiB>   allocate until cap or failure, read each piece and all
//        lab_memory streams <kind>                         one kernel per 0.5..16 MB buffer, graph and stream
//        lab_memory gather  <kind> <table GiB> [filler] 16 random 128-byte rows per token; filler: GiB of
//                                                       cudaMalloc taken first, to push the table out of the carve-out
//        lab_memory both    <GiB each>                     device and pinned host memory read at the same time
// kinds: dev (cudaMalloc), vmmdev (cuMemCreate on the device), host (cudaHostAlloc Mapped|Portable),
//        hostwc (+WriteCombined), reg (VirtualAlloc + cudaHostRegister Mapped|Portable), regro (+ReadOnly),
//        reglarge (VirtualAlloc MEM_LARGE_PAGES + register), vmmhost (cuMemCreate at the host NUMA node),
//        managed (cudaMallocManaged)
#include "lab/common/lab.h"

#include <cuda.h>
#include <windows.h>
#include <pdh.h>

#include <chrono>
#include <cstdint>
#include <string>
#include <thread>

namespace {

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int g_sms = 0;
unsigned* g_scratch = nullptr;

// ---------------------------------------------------------------- driver API through the runtime's entry points
// (no link against the driver library: the lab program stays a runtime-only binary)
template <class F>
F drv(const char* name) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
    if (cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q) != cudaSuccess || !p) return nullptr;
    return reinterpret_cast<F>(p);
}
struct Vmm {
    decltype(&::cuMemCreate) create = drv<decltype(&::cuMemCreate)>("cuMemCreate");
    decltype(&::cuMemAddressReserve) reserve = drv<decltype(&::cuMemAddressReserve)>("cuMemAddressReserve");
    decltype(&::cuMemMap) map = drv<decltype(&::cuMemMap)>("cuMemMap");
    decltype(&::cuMemSetAccess) access = drv<decltype(&::cuMemSetAccess)>("cuMemSetAccess");
    decltype(&::cuMemGetAllocationGranularity) gran =
        drv<decltype(&::cuMemGetAllocationGranularity)>("cuMemGetAllocationGranularity");
    decltype(&::cuMemUnmap) unmap = drv<decltype(&::cuMemUnmap)>("cuMemUnmap");
    decltype(&::cuMemRelease) release = drv<decltype(&::cuMemRelease)>("cuMemRelease");
    decltype(&::cuMemAddressFree) addr_free = drv<decltype(&::cuMemAddressFree)>("cuMemAddressFree");
};

// ---------------------------------------------------------------- Windows' view of this process's GPU memory
// \GPU Process Memory(pid_N_*)\Dedicated Usage is the carve-out, Shared Usage is borrowed Windows RAM.
bool gpu_process_memory(double& ded_gib, double& shr_gib) {
    PDH_HQUERY q;
    if (PdhOpenQueryW(nullptr, 0, &q) != ERROR_SUCCESS) return false;
    wchar_t pd[160], ps[160];
    swprintf(pd, 160, L"\\GPU Process Memory(pid_%lu_*)\\Dedicated Usage", GetCurrentProcessId());
    swprintf(ps, 160, L"\\GPU Process Memory(pid_%lu_*)\\Shared Usage", GetCurrentProcessId());
    PDH_HCOUNTER cd, cs;
    bool ok = PdhAddEnglishCounterW(q, pd, 0, &cd) == ERROR_SUCCESS && PdhAddEnglishCounterW(q, ps, 0, &cs) == ERROR_SUCCESS &&
              PdhCollectQueryData(q) == ERROR_SUCCESS;
    auto sum = [&](PDH_HCOUNTER c) {
        DWORD size = 0, count = 0;
        PdhGetFormattedCounterArrayW(c, PDH_FMT_DOUBLE | PDH_FMT_NOCAP100, &size, &count, nullptr);
        std::vector<BYTE> buf(size + 16);
        double s = 0;
        if (PdhGetFormattedCounterArrayW(c, PDH_FMT_DOUBLE | PDH_FMT_NOCAP100, &size, &count,
                                         (PDH_FMT_COUNTERVALUE_ITEM_W*)buf.data()) == ERROR_SUCCESS) {
            auto* it = (PDH_FMT_COUNTERVALUE_ITEM_W*)buf.data();
            for (DWORD i = 0; i < count; ++i) s += it[i].FmtValue.doubleValue;
        }
        return s / 1073741824.0;
    };
    if (ok) {
        ded_gib = sum(cd);
        shr_gib = sum(cs);
    }
    PdhCloseQuery(q);
    return ok;
}

void print_segments(const char* when) {
    size_t f = 0, t = 0;
    cudaMemGetInfo(&f, &t);
    double d = -1, s = -1;
    gpu_process_memory(d, s);
    std::printf("  [%s] cudaMemGetInfo free %.1f of %.1f GiB; this process: dedicated %.2f GiB, shared %.2f GiB\n", when,
                f / 1073741824.0, t / 1073741824.0, d, s);
}

// ---------------------------------------------------------------- allocation of every kind
struct Piece {
    void* host = nullptr;   // CPU address (null for device-only kinds)
    void* dev = nullptr;    // address kernels use
    size_t bytes = 0;
    CUdeviceptr vmm = 0;
};

bool enable_lock_privilege() {
    HANDLE tok;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &tok)) return false;
    TOKEN_PRIVILEGES tp{};
    tp.PrivilegeCount = 1;
    tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
    bool ok = LookupPrivilegeValueW(nullptr, L"SeLockMemoryPrivilege", &tp.Privileges[0].Luid) &&
              AdjustTokenPrivileges(tok, FALSE, &tp, 0, nullptr, nullptr) && GetLastError() == ERROR_SUCCESS;
    CloseHandle(tok);
    return ok;
}

// Returns an error text, or empty on success.
std::string alloc_piece(const std::string& kind, size_t bytes, Piece& p) {
    p = Piece{};
    p.bytes = bytes;
    cudaError_t e = cudaSuccess;
    if (kind == "dev") {
        e = cudaMalloc(&p.dev, bytes);
    } else if (kind == "managed") {
        e = cudaMallocManaged(&p.dev, bytes, cudaMemAttachGlobal);
        p.host = p.dev;
    } else if (kind == "host" || kind == "hostwc") {
        e = cudaHostAlloc(&p.host, bytes,
                          cudaHostAllocMapped | cudaHostAllocPortable | (kind == "hostwc" ? cudaHostAllocWriteCombined : 0));
        if (e == cudaSuccess) e = cudaHostGetDevicePointer(&p.dev, p.host, 0);
    } else if (kind == "reg" || kind == "regro" || kind == "reglarge") {
        DWORD flags = MEM_RESERVE | MEM_COMMIT | (kind == "reglarge" ? MEM_LARGE_PAGES : 0);
        p.host = VirtualAlloc(nullptr, bytes, flags, PAGE_READWRITE);
        if (!p.host) return "VirtualAlloc failed, Windows error " + std::to_string(GetLastError());
        e = cudaHostRegister(p.host, bytes,
                             cudaHostRegisterMapped | cudaHostRegisterPortable | (kind == "regro" ? cudaHostRegisterReadOnly : 0));
        if (e == cudaSuccess) e = cudaHostGetDevicePointer(&p.dev, p.host, 0);
        if (e != cudaSuccess) {
            VirtualFree(p.host, 0, MEM_RELEASE);
            p.host = nullptr;
        }
    } else if (kind == "vmmhost" || kind == "vmmdev") {
        static Vmm v;
        if (!v.create || !v.map) return "driver entry points missing";
        int numa = 0;
        cudaDeviceGetAttribute(&numa, cudaDevAttrHostNumaId, 0);
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location = kind == "vmmhost" ? CUmemLocation{CU_MEM_LOCATION_TYPE_HOST_NUMA, numa < 0 ? 0 : numa}
                                          : CUmemLocation{CU_MEM_LOCATION_TYPE_DEVICE, 0};
        size_t g = 0;
        CUresult r = v.gran(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
        if (r != CUDA_SUCCESS) return "granularity: driver code " + std::to_string((int)r);
        bytes = (bytes + g - 1) / g * g;
        p.bytes = bytes;
        if ((r = v.reserve(&p.vmm, bytes, 0, 0, 0)) != CUDA_SUCCESS) return "reserve: driver code " + std::to_string((int)r);
        CUmemGenericAllocationHandle h;
        if ((r = v.create(&h, bytes, &prop, 0)) != CUDA_SUCCESS) {
            v.addr_free(p.vmm, bytes);
            return "create: driver code " + std::to_string((int)r);
        }
        r = v.map(p.vmm, bytes, 0, h, 0);
        v.release(h);
        if (r != CUDA_SUCCESS) {
            v.addr_free(p.vmm, bytes);
            return "map: driver code " + std::to_string((int)r);
        }
        CUmemAccessDesc a[2] = {{{CU_MEM_LOCATION_TYPE_DEVICE, 0}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE},
                                {prop.location, CU_MEM_ACCESS_FLAGS_PROT_READWRITE}};
        if ((r = v.access(p.vmm, bytes, a, kind == "vmmhost" ? 2 : 1)) != CUDA_SUCCESS) {
            v.unmap(p.vmm, bytes);
            v.addr_free(p.vmm, bytes);
            return "set access: driver code " + std::to_string((int)r);
        }
        p.dev = (void*)p.vmm;
        if (kind == "vmmhost") p.host = p.dev;
        return {};
    } else {
        return "unknown kind " + kind;
    }
    if (e != cudaSuccess) {
        cudaGetLastError();
        return cudaGetErrorString(e);
    }
    return {};
}

void free_piece(const std::string& kind, Piece& p) {
    if (kind == "dev" || kind == "managed") CK(cudaFree(p.dev));
    else if (kind == "host" || kind == "hostwc") CK(cudaFreeHost(p.host));
    else if (kind == "reg" || kind == "regro" || kind == "reglarge") {
        CK(cudaHostUnregister(p.host));
        VirtualFree(p.host, 0, MEM_RELEASE);
    } else {
        static Vmm v;
        v.unmap(p.vmm, p.bytes);
        v.addr_free(p.vmm, p.bytes);
    }
    p = Piece{};
}

// CPU fill with many threads: word i of the buffer gets pattern(base + i). Pages get touched (made resident) too.
__host__ __device__ inline unsigned pattern(uint64_t i) {
    uint64_t x = i * 0x9E3779B97F4A7C15ull;
    return (unsigned)(x >> 32) ^ (unsigned)x;
}
void cpu_fill(void* host, size_t bytes, uint64_t base_word) {
    const int nt = 16;
    const size_t words = bytes / 4, per = (words + nt - 1) / nt;
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t)
        th.emplace_back([=] {
            unsigned* w = (unsigned*)host;
            const size_t a = t * per, b = std::min(words, a + per);
            for (size_t i = a; i < b; ++i) w[i] = pattern(base_word + i);
        });
    for (auto& t : th) t.join();
}
__global__ void gpu_fill_kernel(unsigned* w, size_t words, uint64_t base) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < words; i += (size_t)gridDim.x * blockDim.x)
        w[i] = pattern(base + i);
}
void fill(const std::string& kind, Piece& p, uint64_t base_word) {
    if (p.host) cpu_fill(p.host, p.bytes, base_word);
    else {
        gpu_fill_kernel<<<g_sms * 16, 512>>>((unsigned*)p.dev, p.bytes / 4, base_word);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
    }
    (void)kind;
}

lab::Timing read_once_each(const std::vector<Piece>& ps, int reps) {
    return lab::time_gpu(
        [&] {
            for (auto& p : ps)
                lab::raw_read_kernel<<<g_sms * 16, 512>>>((const uint4*)p.dev, p.bytes / 16, g_scratch);
        },
        reps);
}

void ceiling() {
    void* d = nullptr;
    CK(cudaMalloc(&d, 1ull << 30));
    CK(cudaMemset(d, 1, 1ull << 30));
    lab::raw_read(d, 1ull << 30, g_scratch);
    CK(cudaFree(d));
}

// ---------------------------------------------------------------- info
int mode_info() {
    cudaDeviceProp p{};
    CK(cudaGetDeviceProperties(&p, 0));
    int n = 0;
    CK(cudaGetDeviceCount(&n));
    auto a = [](int at) { int v = -1; cudaDeviceGetAttribute(&v, (cudaDeviceAttr)at, 0); return v; };
    std::printf("devices %d; %s cc %d.%d, %d SMs, max threads per SM %d, regs per SM %d, L2 %d KiB, persisting L2 max %d KiB\n",
                n, p.name, p.major, p.minor, g_sms, a(cudaDevAttrMaxThreadsPerMultiProcessor),
                a(cudaDevAttrMaxRegistersPerMultiprocessor), a(cudaDevAttrL2CacheSize) / 1024, a(cudaDevAttrMaxPersistingL2CacheSize) / 1024);
    std::printf("memory clock %d kHz, bus width %d bits -> %.1f GB/s if DDR-style double counting is NOT applied\n",
                a(cudaDevAttrMemoryClockRate), a(cudaDevAttrGlobalMemoryBusWidth),
                a(cudaDevAttrMemoryClockRate) * 1e3 * a(cudaDevAttrGlobalMemoryBusWidth) / 8 / 1e9);
    std::printf("integrated %d, canMapHost %d, hostRegister %d, hostRegisterReadOnly %d, pageableAccess %d, "
                "pageableUsesHostPT %d, concurrentManaged %d, hostNumaId %d, VMM %d, hostNumaVMM %d, hostVMM %d, "
                "GPUDirectRDMA %d, memoryPools %d\n",
                a(cudaDevAttrIntegrated), a(cudaDevAttrCanMapHostMemory), a(cudaDevAttrHostRegisterSupported),
                a(cudaDevAttrHostRegisterReadOnlySupported), a(cudaDevAttrPageableMemoryAccess),
                a(cudaDevAttrPageableMemoryAccessUsesHostPageTables), a(cudaDevAttrConcurrentManagedAccess),
                a(cudaDevAttrHostNumaId), a(102), a(141), a(145), a(cudaDevAttrGPUDirectRDMASupported),
                a(cudaDevAttrMemoryPoolsSupported));
    std::printf("SeLockMemoryPrivilege (large pages) can be enabled: %s; large page minimum %zu bytes\n",
                enable_lock_privilege() ? "yes" : "no", GetLargePageMinimum());
    MEMORYSTATUSEX ms{sizeof(ms)};
    GlobalMemoryStatusEx(&ms);
    std::printf("Windows RAM: %.1f GiB available of %.1f GiB\n", ms.ullAvailPhys / 1073741824.0, ms.ullTotalPhys / 1073741824.0);
    print_segments("start");
    return 0;
}

// ---------------------------------------------------------------- limit
int mode_limit(const std::string& kind, double cap_gib, double piece_gib) {
    ceiling();
    if (kind == "reglarge" && !enable_lock_privilege()) {
        std::printf("RESULT %-44s | skipped: SeLockMemoryPrivilege not held by this process\n", "reglarge");
        return 0;
    }
    MEMORYSTATUSEX ms{sizeof(ms)};
    GlobalMemoryStatusEx(&ms);
    std::printf("kind %s, cap %.1f GiB, pieces of %.2f GiB; Windows RAM available %.1f GiB\n", kind.c_str(), cap_gib, piece_gib,
                ms.ullAvailPhys / 1073741824.0);
    print_segments("before");
    const size_t piece = (size_t)(piece_gib * 1073741824.0);
    std::vector<Piece> ps;
    size_t total = 0;
    while (total + piece <= (size_t)(cap_gib * 1073741824.0) + 1) {
        Piece p;
        const double t0 = now_ms();
        std::string err = alloc_piece(kind, piece, p);
        const double t1 = now_ms();
        if (!err.empty()) {
            std::printf("  piece %zu FAILED after %.1f GiB: %s (%.1f ms)\n", ps.size(), total / 1073741824.0, err.c_str(), t1 - t0);
            break;
        }
        fill(kind, p, total / 4);
        const double t2 = now_ms();
        total += p.bytes;
        ps.push_back(p);
        double d = -1, s = -1;
        gpu_process_memory(d, s);
        std::printf("  piece %2zu at %5.1f GiB: alloc %7.1f ms, fill %7.1f ms; process dedicated %.2f GiB, shared %.2f GiB\n",
                    ps.size() - 1, total / 1073741824.0, t1 - t0, t2 - t1, d, s);
    }
    print_segments("allocated");
    std::vector<double> gbs;
    for (size_t i = 0; i < ps.size(); ++i) {
        std::vector<Piece> one{ps[i]};
        lab::Timing t = read_once_each(one, 5);
        gbs.push_back(ps[i].bytes / t.best_ms / 1e6);
        char name[64];
        std::snprintf(name, sizeof name, "%s piece %zu", kind.c_str(), i);
        lab::report(name, (double)ps[i].bytes, t);
    }
    if (!gbs.empty()) {
        std::vector<double> s = gbs;
        std::sort(s.begin(), s.end());
        std::printf("RESULT %-44s | pieces %zu | min %.1f | median %.1f | max %.1f GB/s (best of 5 each)\n",
                    (kind + " per-piece spread").c_str(), s.size(), s.front(), s[s.size() / 2], s.back());
        lab::Timing t = read_once_each(ps, 3);
        char name[64];
        std::snprintf(name, sizeof name, "%s all %.1f GiB back to back", kind.c_str(), total / 1073741824.0);
        lab::report(name, (double)total, t);
    }
    const double t0 = now_ms();
    for (auto& p : ps) free_piece(kind, p);
    std::printf("  freed %.1f GiB in %.1f ms\n", total / 1073741824.0, now_ms() - t0);
    print_segments("freed");
    return 0;
}

// ---------------------------------------------------------------- streams: the decode pattern
int mode_streams(const std::string& kind) {
    ceiling();
    const size_t pool = 2ull << 30;
    Piece p;
    std::string err = alloc_piece(kind, pool, p);
    if (!err.empty()) {
        std::printf("alloc failed: %s\n", err.c_str());
        return 1;
    }
    fill(kind, p, 0);
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    {
        lab::Timing t = lab::time_gpu([&] { lab::raw_read_kernel<<<g_sms * 16, 512, 0, s>>>((const uint4*)p.dev, pool / 16, g_scratch); }, 10, s);
        lab::report((kind + " pool 2 GiB, one kernel").c_str(), (double)pool, t);
    }
    for (double mb : {0.5, 1.0, 2.0, 4.0, 8.0, 16.0}) {
        const size_t sz = (size_t)(mb * 1048576);
        const int k = (int)(pool / sz);
        double best_gbs = 0;
        int best_blocks = 0;
        lab::Timing best_t{};
        for (int blocks : {24, 48, 96, 192, 384, 768}) {
            for (int threads : {256, 512}) {
                if ((size_t)blocks * threads * 16 * 4 > sz * 2) continue;   // more threads than work: skip
                cudaGraph_t g;
                cudaGraphExec_t ge;
                CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                for (int i = 0; i < k; ++i)
                    lab::raw_read_kernel<<<blocks, threads, 0, s>>>((const uint4*)((char*)p.dev + i * sz), sz / 16, g_scratch);
                CK(cudaStreamEndCapture(s, &g));
                CK(cudaGraphInstantiate(&ge, g, 0));
                lab::Timing t = lab::time_gpu([&] { CK(cudaGraphLaunch(ge, s)); }, 5, s);
                CK(cudaGraphExecDestroy(ge));
                CK(cudaGraphDestroy(g));
                const double gbs = pool / t.best_ms / 1e6;
                if (gbs > best_gbs) best_gbs = gbs, best_blocks = blocks * 10000 + threads, best_t = t;
            }
        }
        char name[80];
        std::snprintf(name, sizeof name, "%s %5.1f MB x %d graph, %dx%d", kind.c_str(), mb, k, best_blocks / 10000, best_blocks % 10000);
        lab::report(name, (double)pool, best_t);
        // the same kernels as plain launches, same shape
        const int bl = best_blocks / 10000, th = best_blocks % 10000;
        lab::Timing t = lab::time_gpu(
            [&] {
                for (int i = 0; i < k; ++i)
                    lab::raw_read_kernel<<<bl, th, 0, s>>>((const uint4*)((char*)p.dev + i * sz), sz / 16, g_scratch);
            },
            5, s);
        std::snprintf(name, sizeof name, "%s %5.1f MB x %d stream launches", kind.c_str(), mb, k);
        lab::report(name, (double)pool, t);
    }
    CK(cudaStreamDestroy(s));
    free_piece(kind, p);
    return 0;
}

// ---------------------------------------------------------------- gather: 16 random rows of 128 bytes per token
// The index window moves on every graph run (a last kernel advances *off), so no repetition finds its rows in L2.
__global__ void gather_kernel(const uint4* __restrict__ table, const unsigned* __restrict__ idx, const unsigned* off,
                              unsigned launch_off, unsigned nidx, int rows, uint4* __restrict__ out) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = t >> 3, lane = t & 7;
    if (row < rows) out[(size_t)row * 8 + lane] = table[(size_t)idx[(*off + launch_off + row) % nidx] * 8 + lane];
}
__global__ void nogather_kernel(const unsigned* __restrict__ idx, const unsigned* off, unsigned launch_off, unsigned nidx,
                                int rows, uint4* __restrict__ out) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = t >> 3, lane = t & 7;
    if (row < rows) out[(size_t)row * 8 + lane] = make_uint4(idx[(*off + launch_off + row) % nidx], 0, 0, 0);
}
__global__ void advance_kernel(unsigned* off, unsigned by, unsigned nidx) { *off = (*off + by) % nidx; }

int mode_gather(const std::string& kind, double gib, double filler_gib) {
    ceiling();
    // optional: fill the carve-out first with cudaMalloc memory, so that the table lands where it would next to weights
    Piece filler;
    if (filler_gib > 0) {
        std::string e = alloc_piece("dev", (size_t)(filler_gib * 1073741824.0), filler);
        if (!e.empty()) {
            std::printf("filler alloc failed: %s\n", e.c_str());
            return 1;
        }
        fill("dev", filler, 0);
        print_segments("filler");
    }
    const size_t bytes = (size_t)(gib * 1073741824.0);
    const unsigned nrows = (unsigned)(bytes / 128);
    Piece p;
    double t0 = now_ms();
    std::string err = alloc_piece(kind, bytes, p);
    if (!err.empty()) {
        std::printf("RESULT %-44s | alloc of %.1f GiB failed: %s\n", (kind + " gather table").c_str(), gib, err.c_str());
        return 1;
    }
    const double ta = now_ms() - t0;
    t0 = now_ms();
    fill(kind, p, 0);
    std::printf("table %.1f GiB (%u rows of 128 B) in %s: alloc %.0f ms, fill %.0f ms\n", gib, nrows, kind.c_str(), ta, now_ms() - t0);
    print_segments("table");
    const unsigned nidx = 13u << 20;   // 13.6 M random rows = 1.7 GB of distinct rows before the window wraps
    std::vector<unsigned> idx(nidx);
    uint64_t st = 0x1234567ull;
    for (auto& v : idx) {
        st += 0x9E3779B97F4A7C15ull;
        uint64_t z = st;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        v = (unsigned)((z ^ (z >> 31)) % nrows);
    }
    unsigned *didx = nullptr, *doff = nullptr;
    uint4* dout = nullptr;
    CK(cudaMalloc(&didx, (size_t)nidx * 4));
    CK(cudaMalloc(&doff, 4));
    CK(cudaMalloc(&dout, (size_t)8192 * 16 * 128));
    CK(cudaMemcpy(didx, idx.data(), (size_t)nidx * 4, cudaMemcpyHostToDevice));
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    bool all_ok = true;
    for (int tokens : {1, 2, 4, 16, 64, 256, 1024, 8192}) {
        const int rows = tokens * 16, threads = 256, blocks = (rows * 8 + threads - 1) / threads;
        const int launches = std::max(1, std::min(500, (int)(nidx / 2 / rows)));
        auto build = [&](bool real) {
            cudaGraph_t g;
            cudaGraphExec_t ge;
            CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            for (int l = 0; l < launches; ++l) {
                if (real) gather_kernel<<<blocks, threads, 0, s>>>((const uint4*)p.dev, didx, doff, l * rows, nidx, rows, dout);
                else nogather_kernel<<<blocks, threads, 0, s>>>(didx, doff, l * rows, nidx, rows, dout);
            }
            advance_kernel<<<1, 1, 0, s>>>(doff, launches * rows, nidx);
            CK(cudaStreamEndCapture(s, &g));
            CK(cudaGraphInstantiate(&ge, g, 0));
            CK(cudaGraphDestroy(g));
            return ge;
        };
        cudaGraphExec_t gr = build(true), gn = build(false);
        // correctness first: one run from offset 0, check the last launch's rows against the CPU's pattern
        CK(cudaMemset(doff, 0, 4));
        CK(cudaGraphLaunch(gr, s));
        CK(cudaStreamSynchronize(s));
        std::vector<unsigned> got((size_t)rows * 32);
        CK(cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost));
        size_t bad = 0;
        const size_t o = (size_t)(launches - 1) * rows;
        for (int r = 0; r < rows; ++r)
            for (int w = 0; w < 32; ++w) bad += got[(size_t)r * 32 + w] != pattern((uint64_t)idx[(o + r) % nidx] * 32 + w);
        all_ok &= bad == 0;
        lab::Timing tr = lab::time_gpu([&] { CK(cudaGraphLaunch(gr, s)); }, 10, s);
        lab::Timing tn = lab::time_gpu([&] { CK(cudaGraphLaunch(gn, s)); }, 10, s);
        const double per_r = tr.median_ms * 1000 / launches, per_n = tn.median_ms * 1000 / launches;
        std::printf("RESULT %-44s | %8.2f us per batch | no-gather node %6.2f us | gather adds %8.2f us | %6.1f GB/s of rows | %s\n",
                    (kind + " gather " + std::to_string(tokens) + " tok x16 rows").c_str(), per_r, per_n, per_r - per_n,
                    rows * 128.0 / (per_r * 1e3), bad ? "WRONG" : "ok");
        CK(cudaGraphExecDestroy(gr));
        CK(cudaGraphExecDestroy(gn));
    }
    // one batch of 1 token, launched and waited for alone: what a step would see without a graph around it
    {
        std::vector<double> us;
        for (int r = 0; r < 200; ++r) {
            const double a = now_ms();
            gather_kernel<<<1, 128, 0, s>>>((const uint4*)p.dev, didx, doff, r * 16, nidx, 16, dout);
            CK(cudaStreamSynchronize(s));
            us.push_back((now_ms() - a) * 1000);
        }
        std::sort(us.begin(), us.end());
        std::printf("RESULT %-44s | launch+wait median %.1f us | p99 %.1f us\n", (kind + " gather 1 tok alone").c_str(), us[100], us[197]);
    }
    CK(cudaStreamDestroy(s));
    CK(cudaFree(didx));
    CK(cudaFree(doff));
    CK(cudaFree(dout));
    t0 = now_ms();
    free_piece(kind, p);
    if (filler_gib > 0) free_piece("dev", filler);
    std::printf("freed in %.0f ms\n", now_ms() - t0);
    std::printf("gather check: %s\n", all_ok ? "all rows correct" : "WRONG ROWS");
    return all_ok ? 0 : 1;
}

// ---------------------------------------------------------------- both: device and pinned host at the same time
// One kernel whose first `split` blocks read a and the rest read b.
__global__ void read_two_kernel(const uint4* __restrict__ a, size_t na, const uint4* __restrict__ b, size_t nb, int split,
                                unsigned* out) {
    const bool first = blockIdx.x < (unsigned)split;
    const uint4* p = first ? a : b;
    const size_t n = first ? na : nb;
    const int nblk = first ? split : gridDim.x - split, bid = first ? blockIdx.x : blockIdx.x - split;
    const size_t stride = (size_t)nblk * blockDim.x;
    unsigned acc = 0;
    size_t i = bid * (size_t)blockDim.x + threadIdx.x;
    for (; i + 3 * stride < n; i += 4 * stride) {
        const uint4 x = __ldcs(p + i), y = __ldcs(p + i + stride), z = __ldcs(p + i + 2 * stride), w = __ldcs(p + i + 3 * stride);
        acc ^= x.x ^ x.w ^ y.y ^ y.z ^ z.x ^ z.z ^ w.y ^ w.w;
    }
    for (; i < n; i += stride) acc ^= __ldcs(p + i).x;
    if (acc == 0x9E3779B9u) out[0] = acc;
}

int mode_both(double gib, const std::string& hostkind) {
    ceiling();
    const size_t bytes = (size_t)(gib * 1073741824.0);
    Piece d, h;
    std::string e1 = alloc_piece("dev", bytes, d), e2 = alloc_piece(hostkind, bytes, h);
    if (!e1.empty() || !e2.empty()) {
        std::printf("alloc failed: %s %s\n", e1.c_str(), e2.c_str());
        return 1;
    }
    fill("dev", d, 0);
    fill(hostkind, h, 0);
    const int G = g_sms * 16;
    auto one = [&](const char* name, const Piece& p) {
        lab::Timing t = lab::time_gpu([&] { lab::raw_read_kernel<<<G, 512>>>((const uint4*)p.dev, p.bytes / 16, g_scratch); }, 8);
        lab::report(name, (double)p.bytes, t);
    };
    one("alone: dev", d);
    one(("alone: " + hostkind).c_str(), h);
    // two streams, each with the full grid, started together
    cudaStream_t s1, s2;
    CK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
    cudaEvent_t fork, join;
    CK(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&join, cudaEventDisableTiming));
    for (int g2 : {G, G / 2}) {
        lab::Timing t = lab::time_gpu(
            [&] {
                CK(cudaEventRecord(fork, 0));
                CK(cudaStreamWaitEvent(s1, fork));
                CK(cudaStreamWaitEvent(s2, fork));
                lab::raw_read_kernel<<<g2, 512, 0, s1>>>((const uint4*)d.dev, d.bytes / 16, g_scratch);
                lab::raw_read_kernel<<<g2, 512, 0, s2>>>((const uint4*)h.dev, h.bytes / 16, g_scratch);
                CK(cudaEventRecord(join, s1));
                CK(cudaStreamWaitEvent(0, join));
                CK(cudaEventRecord(join, s2));
                CK(cudaStreamWaitEvent(0, join));
            },
            8);
        lab::report(g2 == G ? "together: two streams, full grid each" : "together: two streams, half grid each",
                    (double)(d.bytes + h.bytes), t);
    }
    // one kernel, SMs split between the two (finishes when the slower side is done; the split decides the balance)
    for (int pct : {50, 53, 56}) {
        const int split = G * pct / 100;
        lab::Timing t = lab::time_gpu(
            [&] { read_two_kernel<<<G, 512>>>((const uint4*)d.dev, d.bytes / 16, (const uint4*)h.dev, h.bytes / 16, split, g_scratch); }, 8);
        char name[64];
        std::snprintf(name, sizeof name, "together: one kernel, %d%% blocks on dev", pct);
        lab::report(name, (double)(d.bytes + h.bytes), t);
    }
    CK(cudaStreamDestroy(s1));
    CK(cudaStreamDestroy(s2));
    free_piece("dev", d);
    free_piece(hostkind, h);
    return 0;
}

}   // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: see the head of memory.cu\n");
        return 2;
    }
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // lines appear even when gpu.ps1 stops the program
    CK(cudaSetDevice(0));
    CK(cudaDeviceGetAttribute(&g_sms, cudaDevAttrMultiProcessorCount, 0));
    CK(cudaMalloc(&g_scratch, 64));
    const std::string mode = argv[1];
    int rc = 2;
    if (mode == "info") rc = mode_info();
    else if (mode == "limit" && argc >= 5) rc = mode_limit(argv[2], std::atof(argv[3]), std::atof(argv[4]));
    else if (mode == "streams" && argc >= 3) rc = mode_streams(argv[2]);
    else if (mode == "gather" && argc >= 4) rc = mode_gather(argv[2], std::atof(argv[3]), argc >= 5 ? std::atof(argv[4]) : 0);
    else if (mode == "both" && argc >= 3) rc = mode_both(std::atof(argv[2]), argc >= 4 ? argv[3] : "host");
    else std::fprintf(stderr, "bad arguments\n");
    CK(cudaFree(g_scratch));
    return rc;
}
