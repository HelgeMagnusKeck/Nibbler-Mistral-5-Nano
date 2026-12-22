// device.cpp - start-up of the GPU and the process: CUDA flags and checks, keep-awake, QoS, CPU sets, the
// display/suspend gate. Everything here runs once at start; nothing is on a hot path.
// The Linux side of the Windows parts (memory, power, the launch thread's core) is device_linux.cpp.
#ifdef _WIN32
#include <windows.h>
#include <powrprof.h>
#include <dxgi.h>
#else
#include "src/gpu/device_linux.h"
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <mutex>
#include <vector>

#include "src/gpu/gpu.h"

namespace fp4::gpu {

namespace {

DeviceInfo g_device;
std::mutex g_start_mu;
bool g_started = false;
uint64_t g_ballast = 0;   // dev_share_free's ballast (gpu.h), held until the process ends
#ifdef _WIN32
HANDLE g_power_request = nullptr;   // lives until the process ends

Result<uint64_t> share_size(uint32_t luid_low, int32_t luid_high) {
    IDXGIFactory1* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))))
        return fail("CreateDXGIFactory1 failed");
    uint64_t bytes = 0;
    bool found = false;
    IDXGIAdapter1* adapter = nullptr;
    for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(adapter->GetDesc1(&desc)) && desc.AdapterLuid.LowPart == luid_low &&
            desc.AdapterLuid.HighPart == luid_high) {
            bytes = desc.DedicatedVideoMemory;
            found = true;
        }
        adapter->Release();
    }
    factory->Release();
    if (!found) return fail("no DXGI adapter has the CUDA device's LUID");
    return bytes;
}
#endif

}  // namespace

Result<void> check(cudaError_t status, std::string_view what) {
    if (status == cudaSuccess) return {};
    return fail("{}: {} ({})", what, cudaGetErrorString(status), static_cast<int>(status));
}

const DeviceInfo& device() { return g_device; }

uint64_t ballast_bytes() { return g_ballast; }

uint64_t dev_share_free() {
#ifdef _WIN32
    const char* e = std::getenv("NIBBLER_DEV_SHARE_FREE_GIB");
    if (!e || !*e) return 0;
    const double g = std::strtod(e, nullptr);
    return g > 0 ? static_cast<uint64_t>(g * 1024.0 * 1024.0 * 1024.0) : 0;
#else
    return 0;
#endif
}

namespace {
std::atomic<int64_t> g_held_device{0}, g_held_pinned{0};
}  // namespace

void note_held(int64_t device_bytes, int64_t pinned_bytes) {
    g_held_device.fetch_add(device_bytes, std::memory_order_relaxed);
    g_held_pinned.fetch_add(pinned_bytes, std::memory_order_relaxed);
}

Held held() {
    const int64_t d = g_held_device.load(std::memory_order_relaxed), p = g_held_pinned.load(std::memory_order_relaxed);
    return Held{static_cast<uint64_t>(d > 0 ? d : 0), static_cast<uint64_t>(p > 0 ? p : 0)};
}

namespace {

#ifdef _WIN32
constexpr const char* kNotN1X = "this build runs only on the NVIDIA N1X (compute capability 12.1)";

std::unexpected<Error> no_gpu() { return fail("no NVIDIA GPU was found: {}", kNotN1X); }
#else
constexpr const char* kNotN1X =
    "this build runs only on the DGX Spark's NVIDIA GB10 or the NVIDIA N1X (compute capability 12.1)";

// After a GPU fault (Xid 62, then 154 "recovery action PF FLR", issue #7) the driver hides the GB10 from CUDA until it
// is reset: CUDA then sees no device, which is not the same as a machine without one.
std::unexpected<Error> no_gpu() {
    return fail("no NVIDIA GPU was found: {}. If this machine has one, the GPU may need a reset after a fault: "
                "nvidia-smi then says \"GPU requires reset\" (the kernel log, sudo dmesg, shows an Xid); a reboot "
                "clears it",
                kNotN1X);
}
#endif

// Plain words for the two ways a start fails on another laptop before anything is checked (docs/spec/15 2.1:
// the device needs driver 616.41 or later; the driver must support the CUDA runtime this build talks to).
#ifdef _WIN32
std::unexpected<Error> too_old(int driver, int runtime) {
    return fail("the NVIDIA driver is too old: it supports CUDA {}.{}, this build needs CUDA {}.{}. Update the NVIDIA "
                "driver to 616.41 or later (one for CUDA {}.{}: NVIDIA app > Drivers), then start again",
                driver / 1000, driver % 1000 / 10, runtime / 1000, runtime % 1000 / 10, runtime / 1000,
                runtime % 1000 / 10);
}
#else
// On Linux the release is built with CUDA 13.0, which DGX OS 7's stock driver 580 runs (issue #5: 0.4.5, built with
// 13.5, landed here on a stock DGX Spark). Name the CUDA version the driver must support.
std::unexpected<Error> too_old(int driver, int runtime) {
    return fail("the NVIDIA driver is too old: it supports CUDA {}.{}, this build needs CUDA {}.{}. Install an NVIDIA "
                "driver for CUDA {}.{} or newer (DGX OS 7's driver 580 runs CUDA 13.0 builds; nvidia-smi shows the "
                "driver's CUDA version), then start again",
                driver / 1000, driver % 1000 / 10, runtime / 1000, runtime % 1000 / 10, runtime / 1000,
                runtime % 1000 / 10);
}
#endif

}  // namespace

Result<DriverVersions> check_driver() {
    DriverVersions v;
    FP4_CUDA(cudaDriverGetVersion(&v.driver));    // neither call creates a context
    FP4_CUDA(cudaRuntimeGetVersion(&v.runtime));
#ifdef _WIN32
    if (v.driver == 0)
        return fail("no NVIDIA driver was found: install the NVIDIA driver 616.41 or later; {}", kNotN1X);
#else
    if (v.driver == 0)
        return fail("no NVIDIA driver was found: install an NVIDIA driver for CUDA {}.{} or newer (DGX OS 7's "
                    "driver 580 runs CUDA 13.0 builds); {}",
                    v.runtime / 1000, v.runtime % 1000 / 10, kNotN1X);
#endif
    if (v.driver < v.runtime) return too_old(v.driver, v.runtime);
    return v;
}

Result<DeviceInfo> start(const StartOptions& options) {
    std::lock_guard lock(g_start_mu);
    if (g_started) return g_device;
    const auto versions = check_driver();
    if (!versions) return std::unexpected(versions.error());
    const int driver = versions->driver, runtime = versions->runtime;
    auto early = [&](cudaError_t status, std::string_view what) -> Result<void> {
        if (status == cudaErrorInsufficientDriver || status == cudaErrorCallRequiresNewerDriver)
            return too_old(driver, std::max(runtime, CUDART_VERSION));
        if (status == cudaErrorNoDevice) return no_gpu();
        return check(status, what);
    };
    // The waiting policy is fixed when the context is created, so it must be set before any other call.
    unsigned flags = cudaDeviceMapHost | (options.spin_wait ? cudaDeviceScheduleSpin : cudaDeviceScheduleAuto);
    FP4_TRY(early(cudaSetDeviceFlags(flags), "cudaSetDeviceFlags"));
    int count = 0;
    FP4_TRY(early(cudaGetDeviceCount(&count), "cudaGetDeviceCount"));
    if (count < 1) return no_gpu();
    FP4_TRY(early(cudaSetDevice(0), "cudaSetDevice"));
    FP4_TRY(early(cudaFree(nullptr), "cudaFree(nullptr)"));   // creates the context now, not inside the first timed call

    DeviceInfo d;
    cudaDeviceProp prop{};
    FP4_CUDA(cudaGetDeviceProperties(&prop, 0));
    d.name = prop.name;
    int integrated = 0, can_map = 0;
    FP4_CUDA(cudaDeviceGetAttribute(&d.sms, cudaDevAttrMultiProcessorCount, 0));
    FP4_CUDA(cudaDeviceGetAttribute(&d.cc_major, cudaDevAttrComputeCapabilityMajor, 0));
    FP4_CUDA(cudaDeviceGetAttribute(&d.cc_minor, cudaDevAttrComputeCapabilityMinor, 0));
    FP4_CUDA(cudaDeviceGetAttribute(&d.l2_bytes, cudaDevAttrL2CacheSize, 0));
    FP4_CUDA(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, 0));
    FP4_CUDA(cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, 0));
    if (d.cc_major != 12 || d.cc_minor != 1 || !integrated || !can_map)
        return fail("{}; this computer's GPU is '{}' (compute capability {}.{}, integrated {}, can map host memory {})",
                    kNotN1X, d.name, d.cc_major, d.cc_minor, integrated, can_map);
    d.driver_version = driver;
    d.runtime_version = runtime;
    FP4_CUDA(cudaMemGetInfo(&d.cuda_free, &d.cuda_total));
    FP4_CUDA(cudaDeviceGetStreamPriorityRange(&d.priority_least, &d.priority_greatest));
    std::memcpy(&d.luid_low, prop.luid, 4);
    std::memcpy(&d.luid_high, prop.luid + 4, 4);
    g_device = d;   // the counters below filter by this LUID

#ifdef _WIN32
    auto share = share_size(d.luid_low, d.luid_high);
    if (!share) return std::unexpected(share.error());
    d.share_bytes = *share;
    auto used = adapter_dedicated_used();
    if (!used) return std::unexpected(used.error());
    d.share_used = *used;
    // NIBBLER_DEV_SHARE_FREE_GIB (gpu.h): the ballast, before anything else takes device memory; a second start in
    // the process (the server's retry) keeps the one it has
    if (g_ballast > 0) d.share_bytes -= g_ballast;
    if (const uint64_t want = dev_share_free(); want > 0 && g_ballast == 0) {
        const uint64_t free_now = d.share_bytes > d.share_used ? d.share_bytes - d.share_used : 0;
        if (free_now > want) {
            const uint64_t ballast = free_now - want;
            void* p = nullptr;
            FP4_CUDA(cudaMalloc(&p, ballast));
            FP4_CUDA(cudaMemset(p, 0, ballast));   // commit every page, so the counters see it
            FP4_CUDA(cudaDeviceSynchronize());
            g_ballast = ballast;
            d.share_bytes -= ballast;
            constexpr double gib = 1024.0 * 1024.0 * 1024.0;
            std::fprintf(stderr,
                         "DEVELOPMENT: NIBBLER_DEV_SHARE_FREE_GIB=%s: a %.2f GiB ballast holds the share, which now looks "
                         "like %.2f GiB with %.2f GiB free (%.2f GiB used by all processes)\n",
                         std::getenv("NIBBLER_DEV_SHARE_FREE_GIB"), ballast / gib, d.share_bytes / gib, want / gib,
                         d.share_used / gib);
        }
    }
    g_device = d;

    if (options.keep_awake && !g_power_request) {
        REASON_CONTEXT reason{};
        reason.Version = POWER_REQUEST_CONTEXT_VERSION;
        reason.Flags = POWER_REQUEST_CONTEXT_SIMPLE_STRING;
        reason.Reason.SimpleReasonString = const_cast<wchar_t*>(L"FP4 engine: the GPU is working");
        g_power_request = PowerCreateRequest(&reason);
        if (g_power_request == INVALID_HANDLE_VALUE) {
            g_power_request = nullptr;
            return fail("PowerCreateRequest failed ({})", GetLastError());
        }
        if (!PowerSetRequest(g_power_request, PowerRequestSystemRequired) ||
            !PowerSetRequest(g_power_request, PowerRequestDisplayRequired))
            return fail("PowerSetRequest failed ({})", GetLastError());
    }
    if (options.high_qos) {
        PROCESS_POWER_THROTTLING_STATE state{};
        state.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
        state.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED | PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION;
        state.StateMask = 0;
        if (!SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &state, sizeof state))
            return fail("SetProcessInformation(ProcessPowerThrottling) failed ({})", GetLastError());
    }
#else
    // The memory the GPU allocates from; keep_awake and high_qos have no Linux counterpart (device_linux.cpp).
    FP4_TRY(detail::start_memory(d));
    g_device = d;
#endif
    g_started = true;
    return d;
}

std::string describe(const DeviceInfo& d) {
    constexpr double gib = 1024.0 * 1024.0 * 1024.0;
#ifdef _WIN32
    return std::format(
        "device: {}, cc {}.{}, {} SMs, L2 {} MiB, driver {}, runtime {}, stream priorities {}..{}\n"
        "memory: share {:.2f} GiB (DXGI dedicated), {:.2f} GiB of it used by all processes at start; "
        "cudaMemGetInfo {:.1f} GiB free of {:.1f} GiB (share + lent Windows RAM)\n",
        d.name, d.cc_major, d.cc_minor, d.sms, d.l2_bytes >> 20, d.driver_version, d.runtime_version,
        d.priority_least, d.priority_greatest, d.share_bytes / gib, d.share_used / gib, d.cuda_free / gib,
        d.cuda_total / gib);
#else
    // The same first line; the second says which of the two Linux cases was found and where its numbers come from
    return std::format(
        "device: {}, cc {}.{}, {} SMs, L2 {} MiB, driver {}, runtime {}, stream priorities {}..{}\n"
        "memory: {:.2f} GiB the GPU allocates from ({}), {:.2f} GiB of it in use at start; "
        "cudaMemGetInfo {:.1f} GiB free of {:.1f} GiB\n",
        d.name, d.cc_major, d.cc_minor, d.sms, d.l2_bytes >> 20, d.driver_version, d.runtime_version,
        d.priority_least, d.priority_greatest, d.share_bytes / gib, detail::memory_source(d.unified_memory),
        d.share_used / gib, d.cuda_free / gib, d.cuda_total / gib);
#endif
}

#ifdef _WIN32
Result<int> pin_launch_thread(int preferred_logical) {
    ULONG length = 0;
    GetSystemCpuSetInformation(nullptr, 0, &length, GetCurrentProcess(), 0);
    std::vector<unsigned char> buffer(length);
    auto* info = reinterpret_cast<SYSTEM_CPU_SET_INFORMATION*>(buffer.data());
    if (!GetSystemCpuSetInformation(info, length, &length, GetCurrentProcess(), 0))
        return fail("GetSystemCpuSetInformation failed ({})", GetLastError());
    struct Cpu {
        ULONG id;
        int logical;
        int efficiency;
    };
    std::vector<Cpu> cpus;
    int fastest = -1;
    for (ULONG offset = 0; offset < length;) {
        auto* e = reinterpret_cast<SYSTEM_CPU_SET_INFORMATION*>(buffer.data() + offset);
        if (e->Type == CpuSetInformation) {
            cpus.push_back({e->CpuSet.Id, e->CpuSet.LogicalProcessorIndex, e->CpuSet.EfficiencyClass});
            fastest = std::max(fastest, static_cast<int>(e->CpuSet.EfficiencyClass));
        }
        offset += e->Size;
    }
    const Cpu* pick = nullptr;
    for (const Cpu& c : cpus)
        if (c.efficiency == fastest && (pick == nullptr || c.logical == preferred_logical)) pick = &c;
    if (!pick) return fail("no CPU set found");
    if (!SetThreadSelectedCpuSets(GetCurrentThread(), &pick->id, 1))
        return fail("SetThreadSelectedCpuSets failed ({})", GetLastError());
    if (!SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST))
        return fail("SetThreadPriority failed ({})", GetLastError());
    return pick->logical;
}

// ---------------------------------------------------------------------------------------------- PowerGate

unsigned long __stdcall PowerGate::on_display(void* context, unsigned long type, void* setting) {
    auto* gate = static_cast<PowerGate*>(context);
    if (type == PBT_POWERSETTINGCHANGE && setting) {
        auto* s = static_cast<POWERBROADCAST_SETTING*>(setting);
        if (s->PowerSetting == GUID_CONSOLE_DISPLAY_STATE && s->DataLength >= sizeof(DWORD)) {
            DWORD state = 0;
            std::memcpy(&state, s->Data, sizeof state);   // 0 off, 1 on, 2 dimmed (still on)
            gate->display_on_.store(state != 0, std::memory_order_release);
            gate->changes_.fetch_add(1, std::memory_order_relaxed);
        }
    }
    return 0;
}

unsigned long __stdcall PowerGate::on_suspend(void* context, unsigned long type, void*) {
    auto* gate = static_cast<PowerGate*>(context);
    if (type == PBT_APMSUSPEND) gate->suspended_.store(true, std::memory_order_release);
    if (type == PBT_APMRESUMEAUTOMATIC || type == PBT_APMRESUMESUSPEND)
        gate->suspended_.store(false, std::memory_order_release);
    gate->changes_.fetch_add(1, std::memory_order_relaxed);
    return 0;
}

Result<std::unique_ptr<PowerGate>> PowerGate::open() {
    std::unique_ptr<PowerGate> gate(new PowerGate());
    // The subscribe parameters must outlive the registrations: they live in the gate.
    auto* params = new DEVICE_NOTIFY_SUBSCRIBE_PARAMETERS[2];
    gate->params_ = params;
    params[0] = {&PowerGate::on_display, gate.get()};
    params[1] = {&PowerGate::on_suspend, gate.get()};
    HPOWERNOTIFY display = nullptr, suspend = nullptr;
    DWORD r = PowerSettingRegisterNotification(&GUID_CONSOLE_DISPLAY_STATE, DEVICE_NOTIFY_CALLBACK, &params[0], &display);
    if (r != ERROR_SUCCESS) return fail("PowerSettingRegisterNotification(display state) failed ({})", r);
    gate->display_handle_ = display;
    r = PowerRegisterSuspendResumeNotification(DEVICE_NOTIFY_CALLBACK, &params[1], &suspend);
    if (r != ERROR_SUCCESS) return fail("PowerRegisterSuspendResumeNotification failed ({})", r);
    gate->suspend_handle_ = suspend;
    return gate;
}

PowerGate::~PowerGate() {
    if (display_handle_) PowerSettingUnregisterNotification(static_cast<HPOWERNOTIFY>(display_handle_));
    if (suspend_handle_) PowerUnregisterSuspendResumeNotification(static_cast<HPOWERNOTIFY>(suspend_handle_));
    delete[] static_cast<DEVICE_NOTIFY_SUBSCRIBE_PARAMETERS*>(params_);
}
#endif   // _WIN32: Linux has its pin_launch_thread and PowerGate in device_linux.cpp

}  // namespace fp4::gpu
