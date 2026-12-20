// device_linux.h - what the Linux files of this component share: the memory the GPU allocates from, which on Linux
// stands where the Windows share and its counters stand. Not part of the component's interface: included only by
// device.cpp, device_linux.cpp and arena.cpp, and only on Linux.
#pragma once
#ifndef __linux__
#error "src/gpu/device_linux.h is for the Linux build only"
#endif

#include <cstdint>

#include "src/gpu/gpu.h"

namespace fp4::gpu::detail {

// MemTotal and MemAvailable of /proc/meminfo, in bytes. MemAvailable is what the kernel can hand out without
// swapping: free pages plus the page cache and other memory it would give back.
struct KernelMemory {
    uint64_t total = 0, available = 0;
};
Result<KernelMemory> kernel_memory();

// Whether cudaMalloc, pinned memory, the page cache and every process draw on one pool, the kernel's RAM. That is
// so where the NVIDIA driver runs in this kernel (the DGX Spark). It is not so where the GPU is reached through
// /dev/dxg, the paravirtual device of a WSL virtual machine: there cudaMalloc comes out of the Windows host's GPU
// memory and only pinned memory out of this kernel's RAM. The device node is the marker; no numbers are compared
// (a virtual machine can be given as much RAM as the GPU has memory).
bool unified_memory();

// The memory cudaMalloc takes from and what is free of it now. Unified: MemTotal and MemAvailable. Otherwise
// cudaMemGetInfo, which needs the context (an error before gpu::start) and under WSL counts what Windows would give
// this process, share and lent RAM together, less this process's own use: not the share, not other programs' use.
struct Pool {
    uint64_t total = 0, free = 0;
    bool unified = false;
};
Result<Pool> memory_pool();

// start()'s last step on Linux: the pool into DeviceInfo (share_bytes, share_used, unified_memory).
Result<void> start_memory(DeviceInfo& d);

// Where the pool's numbers come from, for describe().
const char* memory_source(bool unified);

}  // namespace fp4::gpu::detail
