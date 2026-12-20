// system_memory.h - what Windows says about the GPU's memory share and the RAM, as plain numbers: gpu::system_memory()
// reads them (DXGI, the GPU memory counters, GlobalMemoryStatusEx), the start's memory plan (src/engine/memplan.h)
// works on them, and its tests make them up. No CUDA and no Windows headers here.
// On Linux there is no share and no shared segment; the comments marked "Linux:" say what each number is there.
#pragma once

#include <cstdint>

namespace fp4 {

struct SystemMemory {
    uint64_t share = 0;            // DXGI DedicatedVideoMemory of the NVIDIA adapter: the GPU share (carve-out)
    uint64_t share_used = 0;       // all processes' Dedicated Usage of the adapter
    uint64_t shared_segment = 0;   // DXGI SharedSystemMemory: the Windows RAM the GPU can map. Pinned host memory
                                   // lives there (src/gpu README: the shared counter grows by the mapped bytes), so
                                   // it bounds what the start can pin. 0: unknown
    uint64_t shared_used = 0;      // all processes' Shared Usage of the adapter
    uint64_t ram_total = 0;        // the RAM Windows has (ullTotalPhys): the modules less the GPU share
    uint64_t ram_free = 0;         // what Windows can hand over now (ullAvailPhys)
    uint64_t ram_installed = 0;    // the memory modules (GetPhysicallyInstalledSystemMemory); 0: unknown
    bool unified = false;          // the GPU's memory and the RAM are ONE pool (DGX Spark under Linux): cudaMalloc and
                                   // pinned host memory both come out of ram_free. Windows never sets it
    // Linux (gpu::system_memory in device_linux.cpp): ram_total and ram_free are MemTotal and MemAvailable of
    // /proc/meminfo; shared_segment and shared_used are 0 (pinned memory has no limit of its own). The rest:
    //   unified (there is no /dev/dxg: native Linux, the DGX Spark): share = ram_installed = ram_total and
    //     share_used = MemTotal - MemAvailable. What a plan gives to the device block, the pinned memory no longer
    //     has, and the other way round. MemAvailable counts the page cache as free (the kernel gives it back);
    //     cudaMemGetInfo's free figure is said not to (DeviceInfo::cuda_free keeps it for the log).
    //   not unified (/dev/dxg is there, WSL's paravirtual GPU: cudaMalloc comes out of the Windows host's GPU
    //     memory, only pinned memory out of this RAM): share and share_used are cudaMemGetInfo's total and
    //     total - free after gpu::start(); before it (no context) share is the device's size and share_used 0,
    //     which then means "not known". Either way the figures leave out the Windows share and what other
    //     programs hold of it: Linux cannot see them. ram_installed is 0.
};

}  // namespace fp4
