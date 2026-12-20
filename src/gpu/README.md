# src/gpu - device start-up, the arena, the launch helpers

Library target `fp4_gpu` (CUDA runtime and Win32 only: pdh, dxgi, powrprof). Everything the engine needs from the GPU
and the process around it before and between kernels: start-up in the order docs/spec/15 section 5 asks for, the one
arena of design F2/A9 with its placement check, and the launch scheme of design F3 (graphs, PDL, a mapped done word).
Tests: `tests/load/gpu_basics` (helpers), `tests/load/placement` (arena with the full model).
Build: `build.cmd <name> src/gpu` (with `src/json+src/model+src/load+tests/load` for the tests).

## Interface

`src/gpu/result.h` (header-only, standard library only; also used by `fp4_model`): `fp4::Error{message}`,
`fp4::Result<T> = std::expected<T, Error>`, `fail(fmt, args...)`, `fail_with(context, error)`, `FP4_TRY(expr)`.

`src/gpu/gpu.h`, namespace `fp4::gpu`:

| What | Meaning |
|---|---|
| `start(StartOptions)` | Call first. Driver and runtime versions first (no context yet): no driver, or a driver older than the runtime (also `cudaErrorInsufficientDriver` from the first calls), fails with "update the NVIDIA driver to 616.41 or later". `cudaSetDeviceFlags(ScheduleSpin \| MapHost)` before the context exists, creates the context, refuses any device but the N1X (cc 12.1, integrated, can map host memory; "this build runs only on the NVIDIA N1X"), stream priority range, the share size (DXGI `DedicatedVideoMemory` of the adapter with CUDA's LUID) and what all processes use of it. Then a power request (system + display required, until the process ends) and the power-throttling opt-out (`EXECUTION_SPEED \| IGNORE_TIMER_RESOLUTION`). Returns `DeviceInfo`. |
| `device()`, `describe(info)` | The `DeviceInfo` of `start()`; two log lines. |
| `check(cudaError_t, what)`, `FP4_CUDA(expr)` | A CUDA status as a `Result`. |
| `process_memory()` | This process's `\GPU Process Memory(pid_N_luid_..)\Dedicated Usage` (in the share) and `Shared Usage` (Windows RAM, includes all pinned/mapped memory), filtered to CUDA's adapter. |
| `server_on_port(port)` | The nibbler.exe listening on a TCP port (the TCP table, another process than this one) and the same two counters for it on the NVIDIA adapter, without CUDA: `--plan` counts the memory of the server a start would replace as free. |
| `adapter_dedicated_used()` | All processes' dedicated usage of the adapter. |
| `system_memory()` | The machine's memory for the start's plan (src/engine memplan.h), without a CUDA context: DXGI's dedicated video memory (the share) and shared system memory (the GPU's shared segment, a fixed fraction of Windows' RAM that mapped memory has to fit) of the NVIDIA adapter (CUDA's after `start()`, else the one with the largest share), the adapter's Dedicated and Shared Usage, Windows' RAM and its free part (`GlobalMemoryStatusEx`), the modules (`GetPhysicallyInstalledSystemMemory`). |
| `dev_share_free()`, `ballast_bytes()` | Development only (issue #4, 2026-12-20): `NIBBLER_DEV_SHARE_FREE_GIB=<GiB>` makes the share look like one with that much free. `start()` cudaMallocs and touches a ballast of the free share less `<GiB>` right after the context and says so on stderr (`DEVELOPMENT: ... ballast ...`); `DeviceInfo::share_bytes`, `adapter_dedicated_used()` and `system_memory()` then leave it out (a smaller share, the same use). Without a context (`--plan`) `system_memory()` reports the share as its use plus `<GiB>`. Windows only. It reproduces the share's free bytes, not a smaller machine's RAM: Windows here still has ~60 GiB and spills what does not fit the share into it, where a 64 GB machine may have no room. |
| `pin_launch_thread(preferred = 19)` | Calling thread onto one X925 core by CPU set (`SetThreadSelectedCpuSets`, highest `EfficiencyClass`), `THREAD_PRIORITY_HIGHEST` (base 10). Returns the logical processor. |
| `PowerGate::open()` | Display-state and suspend/resume callbacks (`PowerSettingRegisterNotification(GUID_CONSOLE_DISPLAY_STATE)`, `PowerRegisterSuspendResumeNotification`). `gpu_allowed()` is false from display-off or suspend until display-on or resume: start no new GPU work then (S15 checklist 2; the 0x19C crashes). |

`src/gpu/arena.h`:

| What | Meaning |
|---|---|
| `Arena::create(device_capacity)` | Checks that the share has room (adapter counter; if not, a message for people: GiB needed and free, and "NVIDIA app > System > Advanced > GPU memory (set at least N GB), then restart", N = block + 2.5 GiB in steps of 8, at least 32), then ONE `cudaMalloc` of the whole capacity, written once with `cudaMemset` so Windows commits every page now (21.69 GiB: 0.57 s). Call it before any other device allocation. |
| `device(bytes, align, tag)` | A bump-allocated piece of that block. Start-up only. |
| `mapped(bytes, tag)` | A new `cudaHostAlloc(Mapped \| Portable)` allocation: `HostSpan{host, dev, bytes}`. Thread-safe. On Windows never `cudaHostRegister`, never managed memory (lab/memory 2); Linux registers (below). |
| `verify(tolerance = 64 MiB)` | `Placement`: dedicated growth since `create` must equal the block (+- tolerance) and shared growth must not exceed the mapped allocations (+ tolerance). `ok`, the numbers and a report. |
| `budget()` | One line per allocation tag, device and mapped totals. |
| `device_base()`, `device_used()`, `device_capacity()`, `mapped_total()`, `allocations()` | |

`src/gpu/stream.h`: `Stream::create(priority)` (non-blocking), `Graph::capture(stream, record)` (captures what
`record()` enqueues, instantiates with `cudaGraphInstantiateFlagUpload`, uploads; `launch(stream)`, `nodes()`),
`DoneWord::create(arena)` (64 mapped bytes; `device_ptr()`, `load()`, `reset()`, `wait(seq, stream, timeout_ms)`:
spins with `YieldProcessor`, asks `cudaStreamQuery` every 2^16 spins for a failed kernel or an idle stream that never
wrote the word, never sleeps), `EventTimer`, `read_gbps(ptr, bytes, stream, reps)` (streaming read probe, best of reps).
`NIBBLER_GRAPH_MEM=1` (development): one stderr line per captured graph with its nodes, the device memory its capture
and its instantiation took (cudaMemGetInfo, and this process's dedicated counter) and the driver's per-thread local
memory (`cudaLimitStackSize`). An instantiated graph takes ~2.6 KiB per node and ~0.4 MiB of its own; the driver
grows the local memory of all 48 x 1,536 threads to the largest stack a launched kernel needs (72 KiB per byte; 72 MiB
for the 1,024 bytes every context starts with). Until 2026-12-20 the hc window kernel's bulk copies called a driver
routine whose stack grew it to 13,408 bytes, 870 MiB, at the first 16-row round (src/kern/hc/device.cuh `tma_load`).

`src/gpu/kernels.cuh` (device side, `.cu` files only): `pdl_trigger()` (`griddepcontrol.launch_dependents`),
`pdl_wait()` (`griddepcontrol.wait`), `globaltimer_ns()`, `signal_done(word, seq)` (`__threadfence_system` + volatile
store), and the host template `launch_pdl(kernel, grid, block, smem, stream, args...)` (`cudaLaunchKernelEx` with
`ProgrammaticStreamSerialization`). `src/gpu/kernels.h`: `enqueue_done(stream, word, seq, pdl)`, `enqueue_read(...)`.

Header rule: `.cu` files are C++20 (nvcc), host code is C++23; headers that `.cu` files include (`kernels.cuh`,
`kernels.h`, `src/load/convert.h`, `src/load/fragment.h`) never include `result.h` (`<expected>`).

## Measured (2026-12-08, Basalt stopped)

- **Placement of a full load** (main model + drafter, `tests/load/placement`, 12 runs): device block 21.690 GiB
  (23,289,275,392 B); this process's dedicated counter grew by +21.731 GiB (+42 MiB: context and driver),
  shared grew by +20.330 GiB for 20.327 GiB of mapped allocations. Nothing spilled. All processes then use
  23.15-23.28 GiB of the 31.99 GiB share (the display holds ~1.4 GiB).
- **Counters are the proof, read speed is not.** Right after a load the whole block read at 240-277 GB/s in single
  measurements, and at 279-284 GB/s (1 GiB pieces) and 279 GB/s (whole block) one to seven seconds later. The low
  values come after the previous test process freed ~42 GiB, which Windows zeroes in the background; spilled memory
  reads 242-263 (lab/memory), so the speed cannot tell the two apart.
- **A 19 GiB `cudaHostAlloc` blocks other CUDA calls** of the process while it pins (0.59-0.69 s here, 1.95 s once):
  a helper thread allocating it while another thread launches kernels gains nothing. Allocate mapped memory first.
- `gpu_basics`: a graph of 32 PDL kernels (mapped per-step input, no node updates) plus a done kernel, launched 300
  times: every chain value equals the CPU's; launch to "host sees the done word" median 26 us, p99 72-104 us (two
  launches per round here: graph + done kernel). The timeout path reports an idle stream whose word never came.

## Not done here

- Large pages (`SeLockMemoryPrivilege`, S15 checklist 15) and stream-ordered allocation are not used.
- `PowerGate` is tested only for opening and the initial state; display-off and suspend were not triggered.
- The host notice latency of a round whose last kernel calls `signal_done` itself was not measured here (lab/graph:
  0.1 us after the write).

## Linux (DGX Spark; WSL for development)

`device_linux.cpp` stands for `counters.cpp` and for the Windows parts of `device.cpp`; `device_linux.h` is internal.

- **Memory.** There is no share. `DeviceInfo::share_bytes` / `share_used` and `SystemMemory::share` / `share_used` are
  the memory `cudaMalloc` takes from and what is in use of it. Two cases, told apart by `/dev/dxg` (WSL's paravirtual
  GPU device), never by comparing numbers, and named in `describe()`:
  - **unified** (no `/dev/dxg`: the DGX Spark): `MemTotal` and `MemTotal - MemAvailable` of `/proc/meminfo`;
    `SystemMemory::unified` and `DeviceInfo::unified_memory` are true, `ram_total` / `ram_free` are the same pool, and
    device memory and pinned memory come out of it together. `cudaMemGetInfo` is kept in `cuda_free` / `cuda_total`.
  - **not unified** (`/dev/dxg`: WSL): `cudaMemGetInfo` after `start()` (109.7 GiB total with a 64 GiB share: share
    plus lent Windows RAM; it showed 103 GiB free while another Windows program held 47 GiB of the share). Before
    `start()` `system_memory()` gives the device's size and `share_used` 0 = not known; it creates no context
    (`gpu_basics` checks that the spin wait is still set afterwards). `ram_total` / `ram_free` are the VM's.
  `shared_segment`, `shared_used` are 0; `ram_installed` is `MemTotal` when unified, else 0.
- **`process_memory()`** is always an error: only NVML counts a process's GPU memory, and it is not linked.
  **`server_on_port()`** finds the server (`/proc/net/tcp` and `tcp6`, the socket among `/proc/<pid>/fd`, `comm`
  `nibbler`) and asks it for its memory: `GET /health` on the address it listens on (1 s at most) has its `held()`
  count (`held.h`, `held_from_health`); `ram` is its `RssAnon` less what of the pinned and device bytes it holds. A
  server without that field (0.4.6 and before) or without an answer leaves `counted` false: its memory then stays
  counted as used by `--plan` (docs/memory.md "--plan while a server runs").
- **`note_held()` / `held()`** (both platforms): the process's own count of its device and pinned allocations (the
  arena notes its block and mapped allocations, the server's GPU tower its weights, workspace and cache); not what
  CUDA keeps for itself. The server reports it in `GET /health` "memory".
  `adapter_dedicated_used()` is what is in use of the memory above.
- **`Arena`**: the same block. `create()` checks the block against the free part of that memory; `verify()` returns
  `checked = false`, `ok = true` and says why in the report. **Mapped allocations are registered**, not
  `cudaHostAlloc`'ed (issues #6/#7, lab/pin): `mmap` (private, anonymous, `MADV_DONTFORK`), the pages faulted in by up
  to `NIBBLER_PIN_THREADS` threads (default 16; one thread below 512 MiB), then `cudaHostRegister(Mapped | Portable)`
  and `cudaHostGetDevicePointer`; freed with `cudaHostUnregister` and `munmap`. 20 GiB under WSL in 1.7-1.9 s against
  7.0-10.0 s for one `cudaHostAlloc` (A B B A), the GPU's reads of it as fast. Under WSL the device pointer of
  registered memory is not its host pointer (`CanUseHostPointerForRegisteredMem` 0), so `HostSpan::dev` and `host`
  differ there. `NIBBLER_PIN_MODE=alloc` brings back `cudaHostAlloc`; `NIBBLER_PIN_HUGE=1` adds `MADV_HUGEPAGE`
  (WSL: 1.0-1.2 s for 20 GiB; off by default, see docs/linux.md). The mode is read in `create()`, so a wrong value
  stops the start before the load; `pin_how()` names it for the load report.
- **`keep_awake`, `high_qos`, `PowerGate`** do nothing (the reasons are in `device_linux.cpp`); the gate is always open.
- **`pin_launch_thread()`**: hard affinity to a core with the highest `cpu_capacity`, nice -5 if the process may.
- Measured under WSL (2026-12-19): `gpu_basics` launch to done word median 58 us, p99 137 us (Windows the same day:
  28 us, p99 611 us). Nothing here ran on a DGX Spark.
