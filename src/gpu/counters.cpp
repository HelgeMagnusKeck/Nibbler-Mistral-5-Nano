// counters.cpp - Windows' GPU memory counters for this process, for another server and for the adapter. CUDA cannot
// say whether a cudaMalloc block lies in the share or in borrowed Windows RAM; these counters can (lab/memory 1, S15
// 2.2). Also the machine's memory as the start's plan needs it (system_memory: DXGI, the counters, the RAM), and the
// server a start would replace (server_on_port: the TCP table, the counters), without CUDA.
#include <winsock2.h>   // before windows.h: AF_INET and AF_INET6 for the TCP tables
#include <windows.h>
#include <dxgi.h>
#include <ws2ipdef.h>
#include <iphlpapi.h>
#include <pdh.h>
#include <pdhmsg.h>
#include <psapi.h>

#include <cwchar>
#include <format>
#include <string_view>
#include <vector>

#include "src/gpu/gpu.h"

namespace fp4::gpu {

namespace {

// Sums the values of all instances of `path` (a wildcard counter path) whose name starts with `prefix` and
// contains the adapter's LUID.
Result<uint64_t> sum_counter(const wchar_t* path, const std::wstring& prefix, uint32_t luid_low, int32_t luid_high) {
    PDH_HQUERY query = nullptr;
    if (PdhOpenQueryW(nullptr, 0, &query) != ERROR_SUCCESS) return fail("PdhOpenQuery failed");
    PDH_HCOUNTER counter = nullptr;
    PDH_STATUS s = PdhAddEnglishCounterW(query, path, 0, &counter);
    if (s == ERROR_SUCCESS) s = PdhCollectQueryData(query);
    // No instance at all (a process that has not touched the GPU yet: another one's, for server_on_port) reads as
    // zero; the collection already says so for a wildcard path that matches nothing (PDH_NO_DATA, 2026-12-20).
    if (s == static_cast<PDH_STATUS>(PDH_NO_DATA) || s == static_cast<PDH_STATUS>(PDH_CSTATUS_NO_INSTANCE)) {
        PdhCloseQuery(query);
        return 0;
    }
    if (s != ERROR_SUCCESS) {
        PdhCloseQuery(query);
        return fail("PDH counter query failed (0x{:08x})", static_cast<uint32_t>(s));
    }
    DWORD size = 0, count = 0;
    PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE | PDH_FMT_NOCAP100, &size, &count, nullptr);
    std::vector<unsigned char> buffer(size + 64);
    auto* items = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W*>(buffer.data());
    s = PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE | PDH_FMT_NOCAP100, &size, &count, items);
    PdhCloseQuery(query);
    // No instance at all (a process that has not touched the GPU yet) reads as zero.
    if (s == static_cast<PDH_STATUS>(PDH_CSTATUS_NO_INSTANCE) || s == static_cast<PDH_STATUS>(PDH_NO_DATA)) return 0;
    if (s != ERROR_SUCCESS) return fail("PdhGetFormattedCounterArray failed (0x{:08x})", static_cast<uint32_t>(s));
    wchar_t luid[64];
    std::swprintf(luid, 64, L"luid_0x%08X_0x%08X", static_cast<unsigned>(luid_high), luid_low);
    uint64_t sum = 0;
    for (DWORD i = 0; i < count; ++i) {
        std::wstring_view name(items[i].szName);
        if (!name.starts_with(prefix) || name.find(luid) == std::wstring_view::npos) continue;
        sum += static_cast<uint64_t>(items[i].FmtValue.largeValue);
    }
    return sum;
}

// A process's dedicated and shared usage of the adapter with this LUID.
Result<MemoryCounters> memory_of(unsigned long pid, uint32_t luid_low, int32_t luid_high) {
    wchar_t dedicated[128], shared[128];
    std::swprintf(dedicated, 128, L"\\GPU Process Memory(pid_%lu_*)\\Dedicated Usage", pid);
    std::swprintf(shared, 128, L"\\GPU Process Memory(pid_%lu_*)\\Shared Usage", pid);
    const std::wstring prefix = std::format(L"pid_{}_", pid);
    auto d = sum_counter(dedicated, prefix, luid_low, luid_high);
    if (!d) return std::unexpected(d.error());
    auto s = sum_counter(shared, prefix, luid_low, luid_high);
    if (!s) return std::unexpected(s.error());
    return MemoryCounters{*d, *s};
}

// The adapter the memory figures are about: CUDA's after start(), else (no context: Core::plan) the NVIDIA adapter
// with the largest share. False when DXGI lists none.
bool find_adapter(DXGI_ADAPTER_DESC1& found) {
    const DeviceInfo& dev = device();
    const bool by_luid = dev.share_bytes != 0;
    IDXGIFactory1* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory)))) return false;
    bool ok = false;
    IDXGIAdapter1* adapter = nullptr;
    for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(adapter->GetDesc1(&desc))) {
            const bool match = by_luid ? desc.AdapterLuid.LowPart == dev.luid_low && desc.AdapterLuid.HighPart == dev.luid_high
                                       : desc.VendorId == 0x10de &&
                                             desc.DedicatedVideoMemory > (ok ? found.DedicatedVideoMemory : 0);
            if (match) found = desc, ok = true;
        }
        adapter->Release();
    }
    factory->Release();
    return ok;
}

// The process that listens on TCP `port` (IPv4 or IPv6), 0 when none does. The tables keep the port in network order.
unsigned long listener_pid(int port) {
    const auto net_port = [](DWORD p) { return static_cast<int>(((p & 0xff) << 8) | ((p >> 8) & 0xff)); };
    for (const ULONG family : {static_cast<ULONG>(AF_INET), static_cast<ULONG>(AF_INET6)}) {
        std::vector<unsigned char> buf;
        DWORD size = 0;
        DWORD r = ERROR_INSUFFICIENT_BUFFER;
        for (int tries = 0; tries < 4 && r == ERROR_INSUFFICIENT_BUFFER; ++tries) {   // the table can grow in between
            buf.resize(size + 1024);
            size = static_cast<DWORD>(buf.size());
            r = GetExtendedTcpTable(buf.data(), &size, FALSE, family, TCP_TABLE_OWNER_PID_LISTENER, 0);
        }
        if (r != NO_ERROR) continue;
        if (family == AF_INET) {
            const auto* t = reinterpret_cast<const MIB_TCPTABLE_OWNER_PID*>(buf.data());
            for (DWORD i = 0; i < t->dwNumEntries; ++i)
                if (net_port(t->table[i].dwLocalPort) == port) return t->table[i].dwOwningPid;
        } else {
            const auto* t = reinterpret_cast<const MIB_TCP6TABLE_OWNER_PID*>(buf.data());
            for (DWORD i = 0; i < t->dwNumEntries; ++i)
                if (net_port(t->table[i].dwLocalPort) == port) return t->table[i].dwOwningPid;
        }
    }
    return 0;
}

// Whether the process's program is nibbler.exe (any folder: an installed server, a development build), and if so its
// working set in bytes (0 when it cannot be read).
bool is_nibbler(unsigned long pid, uint64_t& working_set) {
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!h) return false;
    wchar_t path[MAX_PATH * 2];
    DWORD n = MAX_PATH * 2;
    bool ok = QueryFullProcessImageNameW(h, 0, path, &n) != 0;
    if (ok) {
        std::wstring_view name(path, n);
        if (const size_t slash = name.find_last_of(L"\\/"); slash != std::wstring_view::npos)
            name.remove_prefix(slash + 1);
        ok = CompareStringOrdinal(name.data(), static_cast<int>(name.size()), L"nibbler.exe", -1, TRUE) == CSTR_EQUAL;
    }
    PROCESS_MEMORY_COUNTERS pmc{};
    working_set = ok && GetProcessMemoryInfo(h, &pmc, sizeof pmc) ? pmc.WorkingSetSize : 0;
    CloseHandle(h);
    return ok;
}

}  // namespace

Result<MemoryCounters> process_memory() {
    const DeviceInfo& dev = device();
    return memory_of(GetCurrentProcessId(), dev.luid_low, dev.luid_high);
}

std::optional<ServerProcess> server_on_port(int port) {
    if (port <= 0 || port > 65535) return std::nullopt;
    const unsigned long pid = listener_pid(port);
    uint64_t working_set = 0;
    if (pid == 0 || pid == GetCurrentProcessId() || !is_nibbler(pid, working_set)) return std::nullopt;
    ServerProcess sp;
    sp.pid = static_cast<uint32_t>(pid);
    DXGI_ADAPTER_DESC1 desc{};
    if (find_adapter(desc)) {
        if (auto m = memory_of(pid, desc.AdapterLuid.LowPart, desc.AdapterLuid.HighPart)) {
            sp.memory = *m, sp.counted = true;
            sp.ram = working_set > m->shared ? working_set - m->shared : 0;
        }
    }
    return sp;
}

Result<uint64_t> adapter_dedicated_used() {
    const DeviceInfo& dev = device();
    auto used = sum_counter(L"\\GPU Adapter Memory(*)\\Dedicated Usage", L"luid_", dev.luid_low, dev.luid_high);
    if (!used) return used;
    return *used > ballast_bytes() ? *used - ballast_bytes() : 0;   // NIBBLER_DEV_SHARE_FREE_GIB: not counted
}

Result<SystemMemory> system_memory() {
    SystemMemory m;
    DXGI_ADAPTER_DESC1 desc{};
    if (!find_adapter(desc)) return fail("no NVIDIA GPU was found (DXGI lists none): this build runs only on the NVIDIA N1X");
    m.share = desc.DedicatedVideoMemory;
    m.shared_segment = desc.SharedSystemMemory;
    const uint32_t luid_low = desc.AdapterLuid.LowPart;
    const int32_t luid_high = desc.AdapterLuid.HighPart;
    auto ded = sum_counter(L"\\GPU Adapter Memory(*)\\Dedicated Usage", L"luid_", luid_low, luid_high);
    if (!ded) return std::unexpected(ded.error());
    auto sh = sum_counter(L"\\GPU Adapter Memory(*)\\Shared Usage", L"luid_", luid_low, luid_high);
    if (!sh) return std::unexpected(sh.error());
    m.share_used = *ded, m.shared_used = *sh;
    // NIBBLER_DEV_SHARE_FREE_GIB (gpu.h): the share less the ballast this process holds; without one (--plan) the share
    // as start() would make it, its use now plus the asked free bytes
    if (const uint64_t b = ballast_bytes(); b > 0) {
        m.share = m.share > b ? m.share - b : 0;
        m.share_used = m.share_used > b ? m.share_used - b : 0;
    } else if (const uint64_t want = dev_share_free(); want > 0 && m.share > m.share_used + want) {
        m.share = m.share_used + want;
    }
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (GlobalMemoryStatusEx(&ms)) m.ram_total = ms.ullTotalPhys, m.ram_free = ms.ullAvailPhys;
    ULONGLONG kib = 0;
    if (GetPhysicallyInstalledSystemMemory(&kib)) m.ram_installed = static_cast<uint64_t>(kib) * 1024;
    return m;
}

}  // namespace fp4::gpu
