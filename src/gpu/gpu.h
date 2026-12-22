// gpu.h - start-up of the one GPU and of the process around it: CUDA flags before the context exists, the
// machine checks, keep-awake, power-throttling opt-out, the launch thread's core, display-off/suspend gating, and
// Windows' per-process GPU memory counters (the only way to see where an allocation landed, docs/spec/15 2.2).
// On Linux (device_linux.cpp) the comments marked "Linux:" say what each of these is there.
#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include "src/gpu/held.h"
#include "src/gpu/result.h"
#include "src/gpu/system_memory.h"

namespace fp4::gpu {

// A CUDA status as a Result: "cudaMalloc(22.1 GiB): out of memory".
Result<void> check(cudaError_t status, std::string_view what);

#define FP4_CUDA(expr) FP4_TRY(::fp4::gpu::check((expr), #expr))

struct StartOptions {
    bool spin_wait = true;      // cudaDeviceScheduleSpin: 0.1 us notice instead of a 155 us median (lab/graph 3)
    bool keep_awake = true;     // power request: system and display stay on while the process runs (S15 2.12)
    bool high_qos = true;       // opt the process out of power throttling (S15 2.10)
                                // Linux: neither does anything (device_linux.cpp says why)
};

struct DeviceInfo {
    std::string name;
    int sms = 0, cc_major = 0, cc_minor = 0;
    int driver_version = 0, runtime_version = 0;
    int l2_bytes = 0;
    int priority_least = 0, priority_greatest = 0;   // stream priority range (lower number = higher priority)
    size_t cuda_free = 0, cuda_total = 0;             // cudaMemGetInfo: carve-out plus lent Windows RAM, not the share
    uint64_t share_bytes = 0;                         // DXGI DedicatedVideoMemory: the GPU share (carve-out)
    uint64_t share_used = 0;                          // all processes' Dedicated Usage of this adapter at start
    uint32_t luid_low = 0;
    int32_t luid_high = 0;
    // Linux: there is no share. share_bytes is the memory cudaMalloc takes from and share_used what is in use of it
    // at start: with unified memory (the DGX Spark: the GPU allocates from the kernel's RAM) MemTotal and
    // MemTotal - MemAvailable of /proc/meminfo; where the GPU is reached through /dev/dxg (WSL: its memory belongs
    // to the Windows host) what cudaMemGetInfo says, which there counts neither the Windows share nor what other
    // programs hold of it. The LUID is zero.
    bool unified_memory = false;                      // Linux: the first of the two cases; always false on Windows
};

// The driver's and the runtime's CUDA versions (cudaDriverGetVersion, cudaRuntimeGetVersion: 13050 = 13.5), and the
// first of start()'s checks on them: a driver is there and supports this build's runtime. Creates no context, so
// --plan can ask it (Engine::plan); the error is start()'s sentence for people.
struct DriverVersions {
    int driver = 0, runtime = 0;
};
Result<DriverVersions> check_driver();

// Call before other CUDA work of the process (check_driver() may come before it). Repeated calls return the device
// already started. Fails unless the device is the N1X this engine is built for (compute capability 12.1, integrated,
// can map host memory).
Result<DeviceInfo> start(const StartOptions& options = {});

// The device found by start(); zeros before it.
const DeviceInfo& device();

// Development only (issue #4: a 64 GB machine with a 48 GB share): NIBBLER_DEV_SHARE_FREE_GIB=<GiB> makes this
// machine's GPU share look like one with only that much free, so a smaller machine's start can be tried here without
// changing the NVIDIA app's setting. start() then allocates and touches a ballast block of the free share less <GiB>
// right after the context (and says so on stderr), and every share figure (DeviceInfo, adapter_dedicated_used,
// system_memory) leaves the ballast out: the share looks that much smaller, its use unchanged. Without a context
// (--plan) system_memory() reports the share as its use now plus <GiB>, the same figures. Windows only; unset: off.
// dev_share_free(): the asked free bytes, 0 when unset; ballast_bytes(): the ballast this process holds.
uint64_t dev_share_free();
uint64_t ballast_bytes();

// One line per fact of start(), for logs.
std::string describe(const DeviceInfo& info);

// Windows' view of this process's GPU memory on the CUDA adapter (\GPU Process Memory(pid_N_luid_*)\...):
// dedicated = in the share (carve-out), shared = Windows RAM, which includes all pinned/mapped host memory.
// Linux: not available, always an error. Linux counts GPU memory per process only through NVML, which is not linked.
struct MemoryCounters {
    uint64_t dedicated = 0;
    uint64_t shared = 0;
};
Result<MemoryCounters> process_memory();

// The nibbler server that listens on TCP `port`, another process than this one: a start on that port would replace
// it, so --plan counts its memory as free (Engine::plan). `counted`: its memory is known, from Windows' counters for
// that process on the NVIDIA adapter (\GPU Process Memory(pid_N_*), as process_memory: dedicated in the share, shared
// the Windows RAM it maps for the GPU, its pinned memory included). Empty: nothing listens on the port, or a program
// that is not nibbler (or one this user cannot look into). No CUDA call.
// `ram`: the rest of its RAM, its working set less the shared usage (that is in the working set: pinned pages are
// resident), which Windows has free again when it ends too (2026-12-20: 1.2 GB of the defaults' server).
// Linux: the process is found (/proc/net/tcp and tcp6, /proc/<pid>/fd, its comm); its GPU memory is counted only by
// NVML, which is not linked, so the server is asked: GET /health on the address it listens on (1 s at most) gives
// its own count (held() below, "memory": device and pinned bytes). `ram` is its RssAnon (/proc/<pid>/status) less
// the pinned bytes when that holds them. A server that does not answer, or an older one (0.4.6 and before: no
// "memory"), leaves counted false: its memory then stays counted as used.
struct ServerProcess {
    uint32_t pid = 0;
    bool counted = false;
    MemoryCounters memory;
    uint64_t ram = 0;
};
std::optional<ServerProcess> server_on_port(int port);

// What this process holds of the memory the GPU uses, as its own allocations count it (held.h): the arena's device
// block and mapped allocations (arena.cpp), and what other components note for theirs (the vision tower). Not
// counted: what CUDA keeps for itself (the context, the modules, graphs), which a process-wide counter (Windows)
// sees. GET /health reports it, for a --plan beside the server on Linux (server_on_port). Thread-safe.
void note_held(int64_t device_bytes, int64_t pinned_bytes);   // negative when freed
Held held();

// All processes' dedicated usage of the CUDA adapter (\GPU Adapter Memory(luid_*)\Dedicated Usage).
// Linux: what is in use of the memory cudaMalloc takes from (DeviceInfo::share_bytes), read now. After start() only.
Result<uint64_t> adapter_dedicated_used();

// The machine's memory for the start's plan (src/engine/memplan.h): the share and the shared segment (DXGI), what
// all processes use of each (the adapter counters), the RAM Windows has and has free, the modules. Opens no CUDA
// context: after start() it reads CUDA's adapter, before it (Core::plan) the NVIDIA adapter with the largest share.
// Linux: /proc/meminfo, and for a GPU whose memory is not the kernel's RAM cudaMemGetInfo after start() and the
// device's size alone before it (system_memory.h).
Result<SystemMemory> system_memory();

// Puts the calling thread on one fast core (Cortex-X925; by CPU set, the soft form of affinity) and raises it to
// THREAD_PRIORITY_HIGHEST (base priority 10, below the 11 that hurts the system; S15 2.10, checklist 5-6).
// `preferred_logical` is tried first; any X925 core otherwise. Returns the logical processor chosen.
// Linux: affinity to one of the cores with the highest cpu_capacity (hard: Linux has no soft form), and a nice value
// of -5 where the process is allowed one (it is not by default; the thread then keeps its priority).
Result<int> pin_launch_thread(int preferred_logical = 19);

// Display-off and suspend gating (S15 checklist 2): Windows calls back on display off/on/dim and on
// suspend/resume; gpu_allowed() is false from display-off or suspend until display-on or resume. The engine
// starts no new GPU work while it is false and lets running work end.
// Linux: the gate is always open (device_linux.cpp says why).
class PowerGate {
public:
    static Result<std::unique_ptr<PowerGate>> open();
    ~PowerGate();
    PowerGate(const PowerGate&) = delete;
    PowerGate& operator=(const PowerGate&) = delete;

    bool gpu_allowed() const noexcept { return display_on_.load(std::memory_order_acquire) && !suspended_.load(std::memory_order_acquire); }
    uint32_t changes() const noexcept { return changes_.load(std::memory_order_relaxed); }

private:
    PowerGate() = default;
#ifdef _WIN32
    static unsigned long __stdcall on_display(void* context, unsigned long type, void* setting);
    static unsigned long __stdcall on_suspend(void* context, unsigned long type, void* setting);
#endif
    std::atomic<bool> display_on_{true};
    std::atomic<bool> suspended_{false};
    std::atomic<uint32_t> changes_{0};
    void* display_handle_ = nullptr;
    void* suspend_handle_ = nullptr;
    void* params_ = nullptr;   // DEVICE_NOTIFY_SUBSCRIBE_PARAMETERS[2]
};

}  // namespace fp4::gpu
