# Windows, WDDM and CUDA runtime facts for this machine

Research notes for the engine's designers (key `15-platform`, written 2026-12-07). Topic: everything outside the
kernels that decides speed on the Surface "ULTRA": Windows 11 on Arm, the integrated NVIDIA GPU under WDDM with
unified memory, CUDA 13.5. A second engineer checked it the same day: see "Verification (fact check)" at the end.

What was done: headers and public documents read, the machine inspected read-only, three small CPU and disk programs
run (per-core speed, an SVE compile test, file read speed). What was not done: nothing ran on the GPU, no CUDA context
was created, no setting was changed, no server was started or stopped. So every statement about how CUDA behaves on
this machine comes from a header, a document, Basalt's source and log, or the project's own probe, and says which.

## How to read the citations

- `E/...:N` is a file and line of this project (`<dev>/Nibbler/`).
- `CU/...:N` is a CUDA 13.5 header on this machine (`%ProgramFiles%/NVIDIA GPU Computing Toolkit/CUDA/v13.5/include/`).
- `SDK/...:N` is a Windows SDK header (`C:/Program Files (x86)/Windows Kits/10/Include/10.0.26100.0/um/`).
- `B/...:N` is Basalt 0.7.1 source (`<basalt>-0.7.1/`). `LOG:N` is a line of Basalt's engine log on this
  machine, `%USERPROFILE%/.cache/basalt/468b30e6d35948a0/engine.log` (the latest start is LOG:16779).
- `S/...` is my scratch folder `<ref>/scratch/15-platform/` with the scripts and their saved output.
- `NOTE/...` is a note file of earlier sessions on this machine, in
  `%USERPROFILE%/.claude/projects/c--Users-<user>-Documents-Development-Privat-Video/memory/`.
- `V/...` is the scratch folder of the fact check, `<ref>/scratch/15-platform-verify/`; `[V1]`..`[V6]`
  are its checks (table in the last section).
- `[N-..]`, `[MS-..]`, `[VC-..]` are public documents (table below). Text in "double quotes" is copied from the
  cited document or header. Local copies are under `<ref>/web/` in `platform-cuda/`,
  `platform-msdocs/`, `platform-msdocs2/`, `platform-msvc/`, `platform-arm/` and `platform-verify/`.
- `[M1]`..`[M17]` mean "measured here" with the command below. `PY` is `<basalt>/.venv/Scripts/python.exe -I`.

How sure: **high** = measured here, or read in a header or document that describes exactly this case; **medium** = read
in one place, or measured by someone else on this machine (the project's probe, Basalt's log); **low** = my inference,
and the text says what it rests on. UNVERIFIED marks what I only remember.

| Tag | Command (all read-only) | What it gives |
| --- | --- | --- |
| M1 | `pwsh -NoProfile -File S/cpu-topology.ps1` (output `S/cpu-topology.out.txt`) | cores, caches, CPU sets, processor feature flags, large-page size, timer resolution |
| M2 | `Get-CimInstance` on `Win32_Processor`, `Win32_ComputerSystem`, `Win32_OperatingSystem`, `Win32_PhysicalMemory`, `Win32_PageFileUsage` | names, core counts, RAM, page file |
| M3 | `Get-ItemProperty 'HKLM:\HARDWARE\DESCRIPTION\System\CentralProcessor\<0..19>'` (values `CP 4000`, `~MHz`, ...) | the CPU ID registers of every core |
| M4 | `PY S/core_speed.py` (output `S/core_speed.out.txt`) | speed of every core, one pinned thread: a scalar loop and a 256 MiB copy |
| M5 | `cmd /c S/sve/build_sve.cmd`, then the three programs it builds | what MSVC and clang-cl do with SVE and SVE2 intrinsics, and that they run |
| M6 | `cl /?` after `vcvarsarm64.bat` (saved as `S/cl-help-arm64.txt`); `clang-cl.exe --version` | compiler versions and Arm64 switches |
| M7 | `nvidia-smi` and `nvidia-smi --query-gpu=... --format=csv` (saved as `S/nvidia-smi.txt`, `S/nvidia-smi-query.txt`; NVML only) | driver, GPU share, clocks, power |
| M8 | `pwsh -NoProfile -File S/dxgi-adapters.ps1` (output `S/dxgi-adapters.out.txt`; lists adapters, creates no device) | what Windows calls dedicated and shared GPU memory, budgets |
| M9 | `Get-Counter '\GPU Adapter Memory(*)\*'`, `'\GPU Process Memory(pid_22796*)\*'`, `'\GPU Engine(*)\*'`; `Get-Process basalt` | GPU memory in use by segment and by process, GPU engine types |
| M10 | `dxdiag /dontskip /t S/dxdiag.txt` (UTF-8 copy `S/dxdiag.utf8.txt`) | driver model, hardware scheduling, display mode |
| M11 | `Get-ItemProperty` on `HKLM:\SYSTEM\CurrentControlSet\Control\GraphicsDrivers` and on the display class key `...\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\0000` | TDR and scheduling overrides (none), driver version, share size |
| M12 | `powercfg /getactivescheme`, `/list`, `/a`, `/qh SCHEME_CURRENT` (saved as `S/powercfg-qh.txt`, table `S/powercfg-table.txt`); registry `...\Control\Power\User\PowerSchemes` | power plan on AC and on battery, sleep states |
| M13 | `whoami /priv`, `whoami /groups`; `pwsh -File S/lsa-lockmemory.ps1` | privileges of a normal process of this account |
| M14 | `S/readbench/readbench.exe <shard> iocp\|threads\|touch <MiB> <block KiB> <depth> <start MiB> <touch 0\|1>` (source `S/readbench/readbench.cpp`, output `S/readbench/readbench*.out.txt`) | unbuffered read speed of the model shards, first-touch speed of new pages |
| M15 | `Get-PhysicalDisk`, `Get-Volume -DriveLetter C`, shell property `System.Volume.BitLockerProtection` of `C:` | the SSD, sector sizes, file system, encryption |
| M16 | `Get-WinEvent -FilterHashtable @{LogName='System'; Id=1001; ProviderName='Microsoft-Windows-WER-SystemErrorReporting'}`; the same with `Id=506` for 7 days | bug checks and standby entries |
| M17 | `Get-Counter '\Prozessorinformationen(*)\Prozessorfrequenz'` and the parking counter (German counter names) | clock and parking state of every core at one moment |

| Tag | Public document |
| --- | --- |
| N-mem | https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/understanding-memory.html |
| N-um | https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/unified-memory.html |
| N-graphs | https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html |
| N-async | https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html |
| N-env | https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html |
| N-lazy | https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/lazy-loading.html |
| N-pdl | https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html |
| N-tegra | https://docs.nvidia.com/cuda/cuda-for-tegra-appnote/index.html |
| N-rel | https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html (13.x); older: https://docs.nvidia.com/cuda/archive/12.3.0/cuda-toolkit-release-notes/index.html, the same with `12.4.0` and `12.8.0` |
| N-vmm | https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/virtual-memory-management.html |
| N-blog | https://developer.nvidia.com/blog/dynamic-control-flow-in-cuda-graphs-with-conditional-nodes/ (published 2024-05-10, updated for CUDA 12.8) |
| MS-lp | https://raw.githubusercontent.com/MicrosoftDocs/win32/docs/desktop-src/Memory/large-page-support.md |
| MS-valloc | https://raw.githubusercontent.com/MicrosoftDocs/sdk-api/docs/sdk-api-src/content/memoryapi/nf-memoryapi-virtualalloc.md |
| MS-uac | https://learn.microsoft.com/en-us/windows/security/application-security/application-control/user-account-control/how-it-works |
| MS-lockpol | https://learn.microsoft.com/en-us/previous-versions/windows/it-pro/windows-10/security/threat-protection/security-policy-settings/lock-pages-in-memory |
| MS-fbuf | https://raw.githubusercontent.com/MicrosoftDocs/win32/docs/desktop-src/FileIO/file-buffering.md |
| MS-readfile | https://raw.githubusercontent.com/MicrosoftDocs/sdk-api/docs/sdk-api-src/content/fileapi/nf-fileapi-readfile.md |
| MS-gpummu | https://raw.githubusercontent.com/MicrosoftDocs/windows-driver-docs/staging/windows-driver-docs-pr/display/gpummu-model.md |
| MS-gpucaps | https://raw.githubusercontent.com/MicrosoftDocs/windows-driver-docs-ddi/staging/wdk-ddi-src/content/d3dkmddi/ns-d3dkmddi-_dxgk_gpummucaps.md |
| MS-resid | https://raw.githubusercontent.com/MicrosoftDocs/windows-driver-docs/staging/windows-driver-docs-pr/display/driver-residency-in-wddm-2-0.md |
| MS-hags | https://devblogs.microsoft.com/directx/hardware-accelerated-gpu-scheduling/ |
| MS-tdr | https://raw.githubusercontent.com/MicrosoftDocs/windows-driver-docs/staging/windows-driver-docs-pr/display/timeout-detection-and-recovery.md |
| MS-tdrkeys | https://raw.githubusercontent.com/MicrosoftDocs/windows-driver-docs/staging/windows-driver-docs-pr/display/tdr-registry-keys.md |
| MS-preempt | https://raw.githubusercontent.com/MicrosoftDocs/windows-driver-docs-ddi/staging/wdk-ddi-src/content/d3dkmdt/ne-d3dkmdt-_d3dkmdt_compute_preemption_granularity.md |
| MS-19c | https://raw.githubusercontent.com/MicrosoftDocs/windows-driver-docs/staging/windows-driver-docs-pr/debugger/bug-check-0x19c--win32k-power-watchdog-timeout.md |
| MS-1c8 | https://raw.githubusercontent.com/MicrosoftDocs/windows-driver-docs/staging/windows-driver-docs-pr/debugger/bug-check-0x1c8--manually-initiated-power-button-hold.md |
| MS-ste | https://raw.githubusercontent.com/MicrosoftDocs/sdk-api/docs/sdk-api-src/content/winbase/nf-winbase-setthreadexecutionstate.md |
| MS-preq | https://raw.githubusercontent.com/MicrosoftDocs/sdk-api/docs/sdk-api-src/content/winbase/nf-winbase-powersetrequest.md |
| MS-sleep | https://raw.githubusercontent.com/MicrosoftDocs/win32/docs/desktop-src/Power/system-sleep-criteria.md |
| MS-psguid | https://raw.githubusercontent.com/MicrosoftDocs/win32/docs/desktop-src/Power/power-setting-guids.md |
| MS-standby | https://learn.microsoft.com/en-us/windows-hardware/design/device-experiences/prepare-software-for-modern-standby |
| MS-s3 | https://learn.microsoft.com/en-us/windows-hardware/design/device-experiences/modern-standby-vs-s3 |
| MS-qos | https://raw.githubusercontent.com/MicrosoftDocs/win32/docs/desktop-src/ProcThread/quality-of-service.md |
| MS-spi | https://raw.githubusercontent.com/MicrosoftDocs/sdk-api/docs/sdk-api-src/content/processthreadsapi/nf-processthreadsapi-setprocessinformation.md |
| MS-prio | https://raw.githubusercontent.com/MicrosoftDocs/sdk-api/docs/sdk-api-src/content/processthreadsapi/nf-processthreadsapi-setthreadpriority.md |
| MS-sched | https://raw.githubusercontent.com/MicrosoftDocs/win32/docs/desktop-src/ProcThread/scheduling-priorities.md |
| MS-timer | https://raw.githubusercontent.com/MicrosoftDocs/sdk-api/docs/sdk-api-src/content/timeapi/nf-timeapi-timebeginperiod.md |
| MS-sleepfn | https://raw.githubusercontent.com/MicrosoftDocs/sdk-api/docs/sdk-api-src/content/synchapi/nf-synchapi-sleep.md |
| MS-wtimer | https://raw.githubusercontent.com/MicrosoftDocs/sdk-api/docs/sdk-api-src/content/synchapi/nf-synchapi-createwaitabletimerexw.md |
| MS-cpusets | https://raw.githubusercontent.com/MicrosoftDocs/win32/docs/desktop-src/ProcThread/cpu-sets.md |
| MS-cpusetinfo | https://raw.githubusercontent.com/MicrosoftDocs/sdk-api/docs/sdk-api-src/content/winnt/ns-winnt-system_cpu_set_information.md |
| MS-procrel | https://raw.githubusercontent.com/MicrosoftDocs/sdk-api/docs/sdk-api-src/content/winnt/ns-winnt-processor_relationship.md |
| MS-aff | https://raw.githubusercontent.com/MicrosoftDocs/sdk-api/docs/sdk-api-src/content/winbase/nf-winbase-setthreadaffinitymask.md |
| MS-ideal | https://raw.githubusercontent.com/MicrosoftDocs/sdk-api/docs/sdk-api-src/content/processthreadsapi/nf-processthreadsapi-setthreadidealprocessorex.md |
| MS-pf | https://raw.githubusercontent.com/MicrosoftDocs/sdk-api/docs/sdk-api-src/content/processthreadsapi/nf-processthreadsapi-isprocessorfeaturepresent.md |
| VC-arch | https://learn.microsoft.com/en-us/cpp/build/reference/arch-arm64?view=msvc-170 |
| VC-favor | https://learn.microsoft.com/en-us/cpp/build/reference/favor-optimize-for-architecture-specifics?view=msvc-170 |
| VC-gl | https://learn.microsoft.com/en-us/cpp/build/reference/gl-whole-program-optimization?view=msvc-170 |
| VC-pgo | https://learn.microsoft.com/en-us/cpp/build/profile-guided-optimizations?view=msvc-170 |
| VC-new | https://learn.microsoft.com/en-us/cpp/overview/what-s-new-for-msvc?view=msvc-170 |
| LX-cpu | https://raw.githubusercontent.com/torvalds/linux/master/arch/arm64/include/asm/cputype.h |

## 1. Summary: the ten facts that matter most

1. Where a weight lives sets the read speed: the GPU reads `cudaMalloc` memory in its own share at 272 GB/s, pinned mapped Windows RAM at 242 GB/s (11% less), managed memory at 95 GB/s, pageable memory not at all (E/AGENTS.md:64-65). Not measured yet: registered memory, and host memory from CUDA's virtual memory API, which is what Basalt keeps its RAM-side weights in on this machine (LOG:17150).
2. The GPU's own share is a 32 GiB carve-out; CUDA's 106.8 GiB total is that plus up to 74.8 GiB lent by Windows, and no CUDA call says which of the two backs an allocation [M8]; with Basalt loaded the free part of the carve-out is small and it moves: 7.6 GiB in one sample, 2.1 GiB an hour later [M7, M9, V3].
3. A kernel launch costs 18 us alone and 0.44 to 0.75 us as a graph node (E/AGENTS.md:66; both figures include running an empty kernel, E/probe/probe.cu:167-198), but a graph freezes its kernel arguments: per-step values must be data in memory or node updates (CU/cuda_runtime_api.h:13482-13529).
4. Conditional IF and WHILE graph nodes exist since CUDA 12.4, in a first form since 12.3 (ELSE and SWITCH since 12.8) [N-rel, N-blog], are declared in the 13.5 Windows Arm64 headers (CU/driver_types.h:3708-3752), and no document restricts them on Windows; nobody has measured them here yet. A graph that holds one can be instantiated only once and cannot be launched from the GPU [N-graphs].
5. Basalt reports that the driver holds queued work until the host makes another driver call, so a wait that only reads memory never sees the kernel start (B/include/basalt/core/graph.hpp:8-12; the lines name no operating system, and no CUDA document says it); the launch loop must be built and measured around this.
6. The ten Cortex-X925 cores (logical processors 5-9 and 15-19) are 1.9 times as fast as the ten Cortex-A725 (0-4, 10-14) [M4]; the thread that launches and waits belongs on an X925 core, by CPU set, not by hard affinity.
7. Standby kills: five bug checks 0x19C in three days [M16]; four came right after a logged standby entry, one has none before it [V2], and the two that an earlier session analysed happened while an LLM ran on the GPU (NOTE/surface-standby-crash.md). No API can stop a lid close, the power button (sleep on AC, hibernate on battery [V1]) or, on battery, the idle timer 5 minutes after it expired [MS-preq]; the server needs a power request and a gate that stops GPU work when the display goes off.
8. The SSD delivers mostly 10 to 14 GB/s (worst run 6.9) to unbuffered reads with 4 or more requests in flight and blocks of 1 MiB or more, but 3 to 8 GB/s with one request at a time and 2.6 GB/s with 64 KiB blocks [M14]; 25.8 GB took 2.5 s. The 4.4 GB/s of the task brief is most likely Basalt's loader (19.14 GiB onto the GPU in 4.4 to 4.5 s: LOG:12486, LOG:17147), not the drive.
9. Large pages (2 MiB) need a privilege that a normal process of this account does not hold [M13]; whether large pages would lift pinned RAM from 242 to 272 GB/s is open, and WDDM documents that system memory is mapped for the GPU in 4 KiB pages while the GPU's own segment may use 64 KiB [MS-gpummu].
10. Windows may slow a process that owns no visible window; the documented cases are on battery [MS-qos], where this machine also loses the "Max Performance Overlay" that is active on AC [V1]. And the timer ticks every 15.6 ms [M1]: the server must opt out of power throttling and never sleep in its launch loop.

## 2. Findings

### 2.1 The machine and its software

- **Identity.** Microsoft Surface Laptop Ultra, processor "NVIDIA RTX Spark N1X (6144-core GPU, 20-core CPU)", 20 cores
  that are 20 logical processors (no SMT), Windows 11 Pro 10.0.28000 [M2]. How sure: high.
- **RAM.** One 128 GiB LPDDR5X module (SK Hynix, SMBIOS type 35, speed 9400) [M2]; `nvidia-smi` reports the same 9400
  MHz as memory clock, but in the row of the NPU; the N1X row says `[N/A]` (S/nvidia-smi-query.txt) [M7]. Windows sees
  94.48 GiB of it (101,448,159,232 bytes); the rest is the GPU's share and firmware. Page file 69,632 MB, commit limit
  162.48 GiB [M2]. How sure: high.
- **Bandwidth ceiling.** If the memory bus is 256 bits wide (UNVERIFIED, remembered from DGX Spark data sheets), 9400
  Mbit/s per line gives 300.8 GB/s; the measured 272 GB/s would be 90% of it. CUDA can report both inputs,
  `cudaDevAttrMemoryClockRate` and `cudaDevAttrGlobalMemoryBusWidth` (CU/driver_types.h:2099-2100); the probe does not
  print them yet (H0). How sure: low.
- **Driver and CUDA.** NVIDIA driver 621.47 (Windows version 32.0.16.2147, dated 2026-11-28), driver model WDDM 3.2,
  "CUDA UMD Version: 13.5" [M7, M10, M11]. The toolkit is 13.5 (`CUDART_VERSION 13050`, CU/cuda_runtime_api.h:139). NVIDIA
  pairs CUDA 13.5 with driver branch R620 and says "The Windows driver for the RTX Spark device is 616.41 or later." [N-rel].
  How sure: high.
- **The runtime belongs to the driver, not to our build.** "As of CUDA 13.0, on Windows, the runtimeVersion may not be the
  same as the CUDA Toolkit version the app was built with. Windows will use the CUDA Runtime packaged with the display
  driver" (CU/cuda_runtime_api.h:9585-9588). The project links the static runtime (E/CMakeLists.txt:5) and the toolkit's
  `bin/arm64/cudart64_13.dll` is only 607,344 bytes. Consequence: a driver update can change launch costs and scheduling
  under an unchanged engine binary. How sure: medium (the header says it; I did not look at which DLLs a CUDA program loads).
- **Two NVIDIA devices.** `nvidia-smi` lists GPU 0, the N1X (driver model WDDM, display active), and GPU 1 "NVIDIA NPU"
  (driver model MCDM) [M7]. Whether CUDA counts the NPU as a device is not known: the probe prints no device count
  (E/probe/probe.cu:106-114), and Basalt cannot tell, because it narrows `CUDA_VISIBLE_DEVICES` to the cards it was told
  to use (B/src/program/gpu_select.cpp:338-347; here card 0, LOG:16780). How sure: high for the list, open for CUDA.

### 2.2 GPU memory under WDDM: one carve-out plus borrowed RAM

- **What Windows reports.** For the N1X adapter DXGI gives DedicatedVideoMemory 34,345,058,304 bytes (31.99 GiB),
  DedicatedSystemMemory 0 and SharedSystemMemory 81,158,527,385 bytes (75.58 GiB, which is exactly 80% of the RAM Windows
  sees). The budget of a new process is 106.82 GiB in the "local" segment group and 0 in the "non-local" one [M8].
  The registry holds the carve-out size, `HardwareInformation.qwMemorySize` = 34359738368 [M11]. How sure: high.
- **CUDA's total is that local budget.** Basalt logged "cudaMemGetInfo 109184 MiB free of 109384 MiB" at its last start
  (LOG:16781); 109,384 MiB is 106.82 GiB. The project's figure is the same (E/AGENTS.md:67). So `cudaMemGetInfo` adds the
  32 GiB carve-out and 74.8 GiB of Windows RAM into one number. The header warns: "CUDA is not guaranteed to be able to
  allocate all of the memory that the OS reports as free" (CU/cuda_runtime_api.h:5817-5851). How sure: high.
- **`cudaMemGetInfo` does not count everything.** Basalt's notes for this kind of machine say that the call adds the
  Windows segment to the carve-out and leaves out memory that is mapped through CUDA's virtual memory API (2.3), and
  that this GPU has no non-local DXGI budget (B/docs/arm64.md:63-67); the second agrees with [M8], the first was not
  checked here. A lab program that maps memory through that API must not trust the free figure. How sure: medium.
- **Nothing tells an allocation's segment.** Both parts are "local" to DXGI [M8], and I found no CUDA call that reports
  whether a `cudaMalloc` block lies in the carve-out or in borrowed RAM (searched CU/cuda_runtime_api.h). The driver API
  has a pointer attribute for a "locality domain" (CU/cuda.h:1027), a way to place memory in "a portion of device
  memory" (CU/cuda.h:4425); whether this GPU reports more than one such domain is not known (H0). Windows' performance
  counters do split it per process: `\GPU Process Memory(pid_N*)\Dedicated Usage` and `\Shared Usage` [M9]. How sure:
  medium.
- **Use with Basalt loaded: the free part of the carve-out is small and it moves.** First sample, Basalt idle after its
  start: adapter dedicated 25.32 GiB, shared 23.43 GiB; `basalt.exe` dedicated 23.51 GiB, shared 23.33 GiB, non-local 0
  [M9]; `nvidia-smi` 25,012 of 32,768 MiB used [M7]; Basalt logs "7800 MiB of VRAM free with everything loaded"
  (LOG:17267). An hour and some requests later: adapter dedicated 29.94 GiB, `basalt.exe` dedicated 28.43 GiB, shared
  unchanged at 23.34 GiB, `nvidia-smi` 30,596 MiB used and 2,159 MiB free [V3]. So between 2.1 and 7.6 GiB of the
  carve-out were free, and Basalt's part of it grows while it serves (its notes name a cache that grows through the
  virtual memory API, B/docs/arm64.md:65). How sure: high for the samples.
- **Pinned CUDA host memory counts as shared GPU memory.** Basalt holds 17.55 GiB of experts in pinned host memory that
  CUDA allocated for it ("CUDA-pinned through host VMM", LOG:17150; this is the virtual memory API of 2.3, not
  `cudaHostRegister`), a 4,040 MiB page-locked checkpoint pool (LOG:17268) and 864 MiB of pinned image weights
  (LOG:16791); that is 22.3 GiB, close to its 23.33 GiB of shared GPU memory [M9]. How sure: medium (the sum is mine).
- **`nvidia-smi` cannot see more than the carve-out.** It reports 32,768 MiB total [M7], and NVML says of per-process
  memory: "Under WDDM, NVML_VALUE_NOT_AVAILABLE is always reported because Windows KMD manages all the memory and not the
  NVIDIA driver" (CU/nvml.h:348-349). Use the Windows counters to watch our memory. How sure: high.
- **The carve-out size is a user setting.** It is changed in the NVIDIA app and applied by a restart; it was 64, 80, 48
  and is now 32 GiB (NOTE/surface-gpu-memory-split.md; E/AGENTS.md:67). Basalt describes the same split
  (B/docs/arm64.md:63-67). How sure: high. A 25 GB weight set plus caches fits into 32 GiB only if nothing else is in it.
- **Windows owns residency.** Under WDDM 2 and later "processes are assigned budgets for how much memory they can keep
  resident. This budget can change over time, but generally will only be imposed when the system is under memory
  pressure." [MS-resid]. Basalt's notes say that with the display off (Modern Standby) the driver moves the GPU's memory
  out to RAM and the page file and a running engine stalls (B/docs/arm64.md:85-86). How sure: medium for the document,
  low for the Basalt remark (not checked here).
- **Page size for the GPU.** In the WDDM model where the GPU has its own page tables, "System memory is managed at 4-KB
  physical granularity while memory segments are managed at either 4 KB or 64 KB at the driver's choice." [MS-gpummu].
  Later driver capabilities exist for bigger system-memory pages: `SysMem64KBPageSupported` and `SysMemLargePageSupported`
  ("The driver provides large-page support. Available starting in Windows Server 2022 (WDDM 2.9).") [MS-gpucaps]. Whether
  NVIDIA's driver sets them on this machine is not known. How sure: high for the documents, open for this driver.

### 2.3 What each CUDA memory kind means here

- **Measured by the project's probe** (E/probe/probe.cu:127, 135, 145; numbers in E/AGENTS.md:64-65): `cudaMalloc`
  272 GB/s (best of 10, median 263), `cudaHostAlloc` with Mapped and Portable 242 GB/s, `cudaMallocManaged` 95 GB/s,
  pageable memory not readable. The one logged probe run was at 20:45:12 for 9.7 s (E/build/gpu-jobs.log:1, there with the
  argument 512, while E/AGENTS.md:65 names 2048), and Basalt's log starts at 20:45:30 with nearly all GPU memory free
  (LOG:16779, LOG:16781). So the carve-out was most likely empty during the probe. How sure: medium.
- **`cudaMalloc`: device memory the CPU cannot touch.** "Hardware coherency does not enable access to GPU-only allocations
  such as those made with cudaMalloc from the host." [N-mem]. Weights in `cudaMalloc` memory therefore arrive by a copy
  from memory the CPU can write. How sure: high.
- **`cudaHostAlloc`: page-locked RAM.** Flags: Portable, Mapped (the GPU can address it; `cudaHostGetDevicePointer`,
  CU/cuda_runtime_api.h:5195-5238) and WriteCombined (CU/driver_types.h:87-96, CU/cuda_runtime_api.h:5004-5067). The header
  says of write-combined memory: "WC memory can be transferred across the PCI Express bus more quickly on some system
  configurations, but cannot be read efficiently by most CPUs". Nothing crosses PCI Express on this machine, so the flag
  can only hurt whatever the CPU reads back. How sure: high for the text, low for "no gain" (not measured).
- **`cudaHostRegister`: page-lock memory we allocated.** It is "supported only on I/O coherent devices that have a
  non-zero value for the device attribute ::cudaDevAttrHostRegisterSupported" (CU/cuda_runtime_api.h:5092-5093). Flags:
  Portable, Mapped, IoMemory ("On Windows the flag is a no-op.", CU/cuda.h:3510-3513) and ReadOnly. Kernels must reach
  such memory through the pointer that `cudaHostGetDevicePointer` returns: "Unlike memory created with CUDA APIs,
  however, the memory cannot be accessed from the kernel using the host pointer." [N-mem]. The probe does not print the
  attribute, and nothing on this machine shows that registration works. Basalt's log line "CUDA-pinned through host VMM"
  (LOG:17150) is a different mechanism (next item), and the line before it says "registration 0.0 s" (LOG:17149).
  Basalt's change log says it went to that mechanism "where CUDA host registration fails under WDDM"
  (B/docs/changelog/0.4.0.md:39); its source says that on Windows portable registrations use up an adapter's non-local
  budget (B/include/basalt/platform/memory.hpp:149-153), which is 0 here [M8]; its notes for this kind of machine say
  that registrations get what the driver grants (B/docs/arm64.md:66-67). How sure: open whether it works here (H0, H2).
- **Host memory from the virtual memory API: the kind Basalt uses here, and the probe has not measured it.** CUDA's
  driver API can create a pinned allocation at a host location and map it for the CPU and the GPU: `cuMemCreate` with
  the location type `CU_MEM_LOCATION_TYPE_HOST` or `CU_MEM_LOCATION_TYPE_HOST_NUMA` (CU/cuda.h:4421-4422, 13378-13386),
  then `cuMemAddressReserve`, `cuMemMap` and `cuMemSetAccess`. Whether a device offers it is told by the attributes
  `CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED` and
  `CU_DEVICE_ATTRIBUTE_HOST_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED` (CU/cuda.h:961, 965). "VMM, being a very low-level API,
  requires use of the CUDA Driver API directly." [N-vmm]. Basalt prefers this on Windows over registration
  (B/include/basalt/platform/memory.hpp:149-153, B/src/core/ram_load.cpp:317-331): it asks for the host-NUMA attribute,
  allocates pinned memory at the host NUMA node in pieces of 2 GiB and gives the CPU and the device read and write
  access (B/src/core/vmm.cpp:91-155). On this machine that path ran: 17.55 GiB "CUDA-pinned through host VMM"
  (LOG:17150), 3.9 s for the allocation (LOG:17149). The same API with a device location (`CU_MEM_LOCATION_TYPE_DEVICE`,
  attribute `CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED`, CU/cuda.h:922, 4420) is a second way to get
  device memory: the address range is reserved first and backed piece by piece later [N-vmm]. How fast the GPU reads
  either kind is not known (H2). How sure: high that host VMM works here (Basalt's log); nothing measured by this
  project.
- **Rules for a word that both sides use.** "Atomic functions (see Atomic Functions) operating on mapped host memory are
  not atomic from the point of view of the host or other GPUs." and "CUDA runtime requires that 1-byte, 2-byte, 4-byte,
  8-byte, and 16-byte naturally aligned loads and stores to host memory initiated from the device are preserved as
  single accesses from the point of view of the host and other devices." [N-mem]. So a doorbell or progress word in
  mapped memory is one naturally aligned word that the GPU writes with a plain store; the host must not rely on a
  device-side atomic. How sure: high.
- **A warning from NVIDIA's other integrated GPUs.** For Tegra, NVIDIA's table of memory kinds says device memory is
  "Cached" on the integrated GPU, pinned host memory is "Uncached" there, and registered host memory is cached only "if
  device does support sysmem full coherency and located on host NUMA node closest to device"; the text speaks of "pinned
  memory absence of GPU caching" [N-tegra]. Only registered memory can be cached there, not `cudaHostAlloc` memory: "GPU
  L2 caching is enabled for cudaHostRegister()/cuMemHostRegister() only on platforms which support sysmem full
  coherency.", and not with the IoMemory flag [N-tegra]. NVIDIA's general guide repeats the core: "Page-locked host
  memory is not cached on non I/O coherent Tegra devices. Also, cudaHostRegister() is not supported on non I/O coherent
  Tegra devices." [N-mem]. These documents are about Tegra under Linux, not about this driver. But they give a second
  possible reason for the 242 against 272 GB/s, they warn that the gap could be far larger for a small buffer that is
  read again and again (the probe only streams 512 MB and more, well past the 24 MiB L2 cache, E/lab/README.md:8), and
  they say that allocated and registered pinned memory can differ. How sure: low that it applies; worth one experiment
  (H2).
- **Managed memory is the wrong tool on Windows.** NVIDIA lists the limits: "Managed memory is first allocated in the
  CPU's physical memory", "Managed memory is migrated to the GPU when the GPU begins executing", "The CPU must not
  access managed memory while the GPU is active", "Oversubscription of GPU memory is not allowed" [N-mem], and "Whenever
  a GPU kernel is launched all managed memory generally has to be transferred to GPU memory" [N-um]. The ban on CPU
  access is total: "In effect, the GPU has exclusive access to all managed data and the CPU is not permitted to access
  it, while any kernel operation is executing, regardless of whether the specific kernel is actively using the data."
  [N-um]. With several GPUs that cannot map each other's memory, "On Windows, if peer mappings are not available (for
  example, between GPUs of different architectures), then the system will automatically fall back to using mapped
  memory, regardless of whether both GPUs are actually used by a program." [N-um]; the header says the same: "On
  Windows, the physical storage is always created in 'zero-copy' or host memory." (CU/cuda_runtime_api.h:4690). If CUDA
  counts the NPU as a second device, this rule would apply. It would not by itself explain the 95 GB/s, though: mapped
  host memory reads at 242 GB/s in the same probe. The probe times each pass between two events and synchronises after
  it (E/probe/probe.cu:67-74), so work the driver does for managed memory around every launch may be inside the measured
  time (H3). How sure: high that managed memory should not hold weights; open why it reads at 95 GB/s.
- **Copies between the kinds are fast.** Basalt's start-up probe logged "PCIe probe: 126.0 GB/s host->device (best of
  126.0 122.9 124.5 125.4)" (LOG:16783). I did not read which memory kinds that probe uses. Basalt also notes that on an
  integrated GPU a `cudaMemcpy` from pageable memory can return before the bytes are on the device, and synchronises the
  default stream after it (B/docs/arm64.md:44-45). How sure: medium.

### 2.4 Large pages

- **Size and rules.** The large-page size is 2,097,152 bytes [M1]. To use them a process must "Obtain the
  SeLockMemoryPrivilege privilege by calling the AdjustTokenPrivileges function" and pass `MEM_LARGE_PAGES` to
  `VirtualAlloc`; "The size and alignment must be a multiple of the large-page minimum."; "The memory is always read/write
  and nonpageable (always resident in physical memory)."; "Large-page memory must be reserved and committed as a single
  operation."; and because the physical memory must be contiguous, "applications should avoid making repeated large-page
  allocations and instead allocate all large pages one time, at startup." [MS-lp, MS-valloc]. How sure: high.
- **This account's normal process cannot do it today.** `whoami /priv` in a normal shell lists five privileges and
  SeLockMemoryPrivilege is not one of them; the account is a member of Administrators [M13]. For such accounts Windows
  builds a second, reduced token in which "the administrative Windows privileges and SIDs are removed" [MS-uac]. Whether
  the right "Lock pages in memory" was ever granted to this account could not be read without elevation
  (`LsaEnumerateAccountsWithUserRight` failed with error 5) [M13]. So large pages need the policy "Lock pages in memory"
  for this account ("This policy setting determines which accounts can use a process to keep data in physical memory";
  it is found under "Computer Configuration\Windows Settings\Security Settings\Local Policies\User Rights Assignment"
  [MS-lockpol]) and perhaps an elevated start. The grant needs a new sign-in and no restart: "Any change to the user
  rights assignment for an account becomes effective the next time the owner of the account logs on." and "A restart of
  the computer isn't required for this policy setting to be effective." [MS-lockpol]. Whether the reduced token keeps
  the privilege is UNVERIFIED. How sure: high for today's state.
- **What Basalt does.** It tries to enable the privilege, raises the working-set minimum and locks pages
  (B/src/platform/memory.cpp:60-99), tries `MEM_LARGE_PAGES` and falls back to normal pages (B/src/platform/memory.cpp:1239-1257),
  and says large pages need "Lock pages in memory" (B/docs/platforms.md:84). Its log of this machine shows no line about
  large pages (searched LOG:16779 to the end). How sure: medium.
- **CUDA and large pages.** The 13.5 headers and the 13.x release notes say nothing about registering large-page memory
  under Windows (searched for "large page" and "huge"). Whether the GPU's page tables would map such a region with large
  entries depends on the driver capabilities named in 2.2. Memory that CUDA allocates itself (`cudaHostAlloc`, host
  memory from the virtual memory API of 2.3) needs no Windows privilege; which page size the driver uses for it is not
  documented either. How sure: this is an open question, see H2.

### 2.5 Loading the weight file

- **The disk.** Internal SSD "HFS001TFM9X189N-SKhynix", NVMe, 1 TB, logical sector 512 bytes, physical sector 4,096
  bytes; `C:` is NTFS with 4 KiB clusters and reports `System.Volume.BitLockerProtection` = 1 [M15] (1 means "on" as far
  as I remember: UNVERIFIED). The NVMe controller's PCIe link runs at generation 5 with 4 lanes, which is also its
  maximum [V3]; that is about 15.7 GB/s at most (32 Gbit/s per lane, from memory, less the line coding), so the best
  runs below are within 10% of the link. How sure: high for the values.
- **Measured read speed, unbuffered, into normal (pageable) memory** [M14]. One program, model shards as the file, 3 or
  4 GiB per case, GB = 1e9 bytes. Checksums of one region read three ways were identical.

  | Case | GB/s |
  | --- | --- |
  | overlapped reads on one handle with a completion port, 4 MiB blocks, 4 to 32 in flight, memory touched before | 6.9 to 14.6 (13 runs: ten at 10.5 or more, three between 6.9 and 8.1) |
  | the same with 1 MiB blocks, 4 / 8 / 16 / 32 in flight | 10.4 / 13.6 / 10.1 / 14.1 |
  | 2 in flight, 1 MiB and 4 MiB blocks | 7.7 and 11.8 |
  | the same, 1 in flight | 2.9 to 7.8 (1 MiB blocks 2.9 and 5.8; 4 MiB 5.6 and 6.0; 16 MiB 7.8) |
  | 8 in flight, block size 64 KiB / 256 KiB / 1 MiB / 4 MiB / 16 MiB / 64 MiB | 2.6 / 7.6 / 13.6 / 14.2 / 14.1 / 12.6 |
  | 4 MiB blocks into memory never touched before, 8 in flight / 32 in flight | 4.0 and 10.9 / 12.7 and 10.9 |
  | plain blocking reads, one handle per thread, 4 MiB blocks: 1 / 4 / 8 / 16 threads | 3.2 / 12.2 / 12.1 to 12.5 / 11.6 |
  | six different 4 GiB regions one after the other, 16 in flight, 4 MiB blocks | 6.9 to 14.3 each; 25.8 GB in 2.54 s = 10.2 on average |

  The task brief for this note says the SSD reads about 4.4 GB/s. That figure is most likely Basalt's loader and not the
  drive: its log has "the cards' share is read (19.14 GiB in 4.4 s)" and twice the same with 4.5 s (LOG:12486,
  LOG:14118, LOG:17147), which is 4.3 GiB/s or 4.6 GB/s from the file into GPU memory. The drive gives two to three
  times that. The first read after a pause was the slowest of every batch (2.9, 10.5, 7.5 GB/s).
  How sure: high for the numbers as measured, medium for the generalisation (short runs, spread of up to 2x).
- **CPU cost of reading.** While a case ran at 10 GB/s or more, the whole system used 1.3 to 2.8 core-seconds of CPU time
  per 3 to 4 GiB, which is 5 to 9 busy cores, and the reading process itself 0.03 to 0.25 s [M14]; idle, the machine uses
  about one core (2.1 core-seconds in 2 s, measured with `GetSystemTimes`). The work is done elsewhere in the system,
  which fits disk decryption in software, but I did not prove that. How sure: medium.
- **New pages cost time.** Touching memory for the first time runs at 7.4 GB/s with one thread, 25.7 with four and 33.0
  with eight [M14]. Reading into untouched memory was slower than into touched memory in every pair of runs:
  by 10 to 25% in three pairs, by 44% with eight blocking threads (6.8 against 12.1 GB/s) and 3.5 times in one pair
  (4.0 against 14.2 GB/s at 8 in flight) [M14]. How sure: high that it costs, low for how much.
- **Rules for unbuffered reads.** With `FILE_FLAG_NO_BUFFERING`, "File access sizes, including the optional file offset
  in the OVERLAPPED structure, if specified, must be for a number of bytes that is an integer multiple of the volume
  sector size" and "File access buffer addresses for read and write operations should be physical sector-aligned"
  [MS-fbuf]: here 4,096 bytes for both to be safe. A read on an overlapped handle can still block: such calls "generally
  return immediately, but can also behave synchronously with respect to blocked execution" [MS-readfile]. In [M14] no
  read completed inside the call. How sure: high.
- **One core copies 21 to 26 GB/s** (256 MiB copy, one pinned thread; 18 of the 20 cores, the cores 10-19 fastest, see
  2.8) [M4]. A copy stage on one thread would not cap a 10 to 14 GB/s read, but it costs a core and a second pass over
  the bytes. How sure: high.
- **What Basalt does and how long it takes.** It opens its file unbuffered and overlapped with a completion port
  (B/src/platform/direct_file.cpp:209-230). At its last start the log shows: 19.14 GiB read into the GPU's share in 4.5
  s (LOG:17147); for the 17.55 GiB it keeps in RAM, 3.9 s to allocate the pinned memory and no time for registration
  (LOG:17149), ready "in 13 s" after the allocation began (LOG:16938, LOG:17150; the two reads overlap); and 24 s from
  the first log line to "everything loaded", 5.7 s of that for two warm-up prompts (LOG:16779, LOG:17266, LOG:17267). It
  also keeps the SSD awake while it reads rows at run time: "one page of the table after 40 ms without a read"
  (LOG:16790). The power plan lets the NVMe drive idle out after 200 ms on AC and 100 ms on battery [M12]. How sure:
  medium.

### 2.6 CUDA graphs

- **What a graph saves here.** One kernel launch costs 18 us; as a node of a captured graph of 100, 400 or 1000 empty
  kernels it costs 0.44 to 0.75 us (E/AGENTS.md:66; capture with `cudaStreamCaptureModeGlobal`, instantiate with flags
  0, launch and synchronise: E/probe/probe.cu:185-195). What the figures are: 18 us is the time of 20,000 launches of an
  empty kernel and one synchronise, divided by 20,000 (E/probe/probe.cu:167-171); the node figure is the time of one
  graph launch and one synchronise, divided by the number of nodes (E/probe/probe.cu:191-198). Both include running the
  empty kernels, and the graph figure does not say how long the launch call itself keeps the host. How sure: medium (the
  project's probe, one run).
- **Two ways to build one.** "Graphs can be created via two mechanisms: using the explicit Graph API and via stream
  capture." [N-graphs]. Explicit: `cudaGraphCreate`, then `cudaGraphAddNode` per node with its dependencies
  (CU/cuda_runtime_api.h:13414); the per-type functions such as `cudaGraphAddKernelNode` carry the warning "This function
  will be deprecated in a future CUDA release. Please migrate to ::cudaGraphAddNode." (CU/cuda_runtime_api.h:9777).
  Capture: between `cudaStreamBeginCapture` and `cudaStreamEndCapture`, "work launched into the stream is not enqueued
  for execution. It is instead appended to an internal graph" [N-graphs]. Work can also be captured into an existing
  graph (`cudaStreamBeginCaptureToGraph`, CU/cuda_runtime_api.h:2601), which is how the body of a conditional node is
  filled, and 13.5 has a re-capture into an existing graph of the same shape (`cudaStreamBeginRecaptureToGraph`,
  CU/cuda_runtime_api.h:2557). How sure: high.
- **What the choice means for us** (my reading). Explicit construction hands back every node handle, which per-node
  updates need, and states dependencies directly, so parallel branches need no events. Capture reuses launch code, but
  the handles must be fetched afterwards and branches across streams need events recorded in the same capture
  [N-graphs]. Basalt captures: 76 window graphs "captured at the start in 0.4 s" (LOG:17257), with the relaxed capture
  mode in one place (B/src/dense/forward.cpp:874). How sure: low for the judgement, medium for the Basalt facts.
- **Instantiate, upload, launch.** "Instantiation takes a snapshot of the graph template, validates it, and performs
  much of the setup and initialization of work with the aim of minimizing what needs to be done at launch." [N-graphs].
  Flags: AutoFreeOnLaunch, Upload, DeviceLaunch, UseNodePriority (CU/driver_types.h:4092-4101). `cudaGraphUpload` does
  the device-side preparation ahead of the first launch (CU/cuda_runtime_api.h:13135). "Only one instance of graphExec
  may be executing at a time" (CU/cuda_runtime_api.h:13141), so two requests that run at once need two executable
  graphs. On this machine Basalt's log shows capture, upload and replay of graphs that contain programmatic dependent
  launches: "captured the 1-token window (upload no error, sync no error), 367 programmatic dependent launches"
  (LOG:17163). How sure: high.
- **Kernel arguments are frozen into the node.** Basalt states it as a measurement: a replayed graph re-reads its buffers
  but not its kernel arguments ("Verified: eight replays with a different pinned input each time all tracked
  correctly"), and buffers a captured body touches must keep their addresses (B/include/basalt/core/graph.hpp:14-23). Changing an argument is a host call per node: `cudaGraphExecNodeSetParams`
  (CU/cuda_runtime_api.h:13482-13529); the older `cudaGraphExecKernelNodeSetParams` is marked "This function will be
  deprecated in a future CUDA release. Please migrate to ::cudaGraphExecNodeSetParams." (CU/cuda_runtime_api.h:12298).
  "The modifications only affect future launches" (CU/cuda_runtime_api.h:12318). A whole graph can be updated from a
  second graph of the same shape (`cudaGraphExecUpdate`, CU/cuda_runtime_api.h:13018-13110), and single nodes can be
  switched off and on: "This allows the creation of a graph which contains a superset of the desired functionality which
  can be customized for each launch." [N-graphs] (`cudaGraphNodeSetEnabled`, CU/cuda_runtime_api.h:12982). What one
  update costs on this machine is not known (H7). How sure: high for the API, medium for Basalt's remark.
- **Conditional nodes.** Types IF (with an optional ELSE body), WHILE and SWITCH (CU/driver_types.h:3708-3752).
  "Evaluation of the condition value is performed on the device when the dependencies of the conditional node have been
  met." [N-graphs]. A kernel sets the value with `cudaGraphSetConditional`; "It is undefined behavior to have racing /
  possibly concurrent calls" to it (CU/cuda_device_runtime_api.h:476). The value lives in a handle made by
  `cudaGraphConditionalHandleCreate` (CU/cuda_runtime_api.h:13556): "If cudaGraphCondAssignDefault is specified when the
  handle is created, the condition value will be initialized to the specified default at the beginning of each graph
  execution. If this flag is not provided, the condition value is undefined at the start of each graph execution"
  [N-graphs]. A body "can only contain kernel nodes, empty nodes, memcpy nodes, memset nodes, child graph nodes, and
  conditional nodes", its copies are limited to "device memory and/or pinned device-mapped host memory", and "Use of
  CUDA Dynamic Parallelism or Device Graph Launch by kernels in the graph is not permitted." [N-graphs]. A graph with a
  conditional node "cannot be used in a child node", "Only one instantiation of the graph may exist at any point in
  time" and it "cannot be cloned" (CU/driver_types.h:3804-3806): requests that run at once each need a graph of their
  own, built again from scratch, not a second instantiation of one graph. On update, "Changing node parameters is not
  supported" for the conditional node itself [N-graphs]. How sure: high.
- **Since which version.** The CUDA 12.4 release notes list "Graph conditional nodes (enhanced from 12.3)" and
  "Device-side node parameter update for device graphs"; the 12.3 notes name only "Graph edge data" for graphs; the 12.8
  notes add "ELSE graph support for IF nodes" and "SWITCH node support" [N-rel]. NVIDIA's own article on the feature
  says "In CUDA 12.4 conditional nodes came in two flavors" (IF and WHILE) and "Starting in CUDA 12.8, two more
  conditional node types are supported" [N-blog]. So IF and WHILE are documented from 12.4 on, with a first form in 12.3
  that no document describes; ELSE and SWITCH came with 12.8. How sure: high.
- **On Windows.** The 13.5 headers of this Windows Arm64 toolkit declare the whole feature (above), and the graph chapter
  names no platform limit (searched [N-graphs] for "Windows": no hit). Basalt has a variant of its drafter graph built on
  a conditional node (B/src/models/qwen4exp/decode/mtp/draft.cpp:95-140); I did not check whether this machine's server
  runs that variant. Nobody on this project has run a conditional node on this machine yet (H8). How sure: medium that
  they work here.
- **Updating and launching from the GPU.** A kernel node can be made updatable from device code: grid size, argument
  bytes at an offset, enabled or not (CU/driver_types.h:4017-4045; the functions at
  CU/cuda_device_runtime_api.h:346-430); such a graph "must be uploaded with ::cuGraphUpload before it" is launched
  (CU/driver_types.h:4291), can be instantiated only once and cannot be passed to `cudaGraphExecUpdate`
  (CU/driver_types.h:4286-4288). A graph instantiated with DeviceLaunch can be launched by a kernel, as "fire and
  forget", as a sibling, or as a "tail launch" that runs when the launching graph is done; "A graph can have up to 255
  pending tail launches." and may tail-launch itself, but "a given graph can only have one self-launch enqueued at a
  time" [N-graphs]. Its structure "is fixed at time of instantiation and cannot be updated without re-instantiation"
  [N-graphs]. Four limits decide the design [N-graphs]. A device graph "can only contain kernel nodes, memcpy nodes,
  memset nodes, and child graph nodes", so no conditional node. Kernels in a conditional body may not launch device
  graphs (previous item). "Device graphs must be launched from another graph when launched from the device." And "Device
  graphs can only be updated from the host, and must be re-uploaded to the device upon executable graph update in order
  for the changes to take effect." So a loop on the GPU is either a WHILE node in a graph that the host launches, or a
  device graph that tail-launches itself, never both in one graph. How sure: high for the documents; nothing of it
  measured here.
- **Starting the next kernel early.** Programmatic dependent launch "allows for a dependent secondary kernel to launch
  before the primary kernel it depends on in the same CUDA stream has finished executing. Available starting with devices
  of compute capability 9.0" [N-pdl]; this GPU is 12.1 (E/AGENTS.md:6). In graphs it is expressed as edge data since 12.3:
  "Programmatic Dependent Launch may now be described natively in CUDA Graphs." [N-rel]. Basalt uses it
  (B/src/kernels/cuda/gu2.cuh:495). How sure: high that it is available, not measured.
- **The first launch of a kernel is slow by default.** "As of CUDA 12.3, lazy loading is enabled by default on all
  platforms." [N-lazy]; "The driver loads the required code on the first call to a kernel; subsequent calls incur no
  extra overhead." With `CUDA_MODULE_LOADING=EAGER` instead: "Higher startup time and GPU memory footprint. Kernel
  launch overhead is predictable." [N-env]. A kernel can also be loaded without running it: "The cudaFuncGetAttributes()
  function will cause a kernel to be loaded into device memory" [N-lazy]. Two more defaults move work into a first
  launch [N-env]: lazy function finalization ("Eager module loading also disables Lazy Function Finalization (LFF)
  unless CUDA_ENABLE_FUNCTION_LAZY_FINALIZATION is set to 1."; `CUDA_DISABLE_FUNCTION_LAZY_FINALIZATION=1` turns it off
  alone) and the kernel stack: "By default, the CUDA driver allocates per-thread stack memory on demand: when a kernel
  launch requires more stack than is currently available, the driver expands the allocation before execution."
  (`CUDA_DEVICE_DEFAULT_STACK_SIZE_MAX=1` allocates it at load time). And a warning for a program that fills the GPU's
  memory at start: "If an application allocates the entire VRAM on startup, CUDA can fail to allocate memory for modules
  at runtime." [N-lazy]. Basalt keeps lazy loading by default, to save a few hundred MiB of device memory for kernels
  that never run, and loads everything up front when it serves batches, because a lazy load on a second thread
  synchronises the context and can wait on a running kernel that itself waits for that thread
  (B/src/program/cli/startup.cpp:127-131, 166-170); it warms up with two internal prompts (LOG:17266). How sure: high.

### 2.7 Scheduling flags, stream priorities, and waiting for the GPU

- **How a blocking CUDA call waits** is set once per device with `cudaSetDeviceFlags` (CU/cuda_runtime_api.h:1740-1757,
  1793). Auto "uses a heuristic based on the number of active CUDA contexts in the process C and the number of logical
  processors in the system P. If C > P, then CUDA will yield to other OS threads when waiting for the device, otherwise
  CUDA will not yield while waiting for results and actively spin on the processor. Additionally, on Tegra devices,
  ::cudaDeviceScheduleAuto uses a heuristic based on the power profile of the platform and may choose
  ::cudaDeviceScheduleBlockingSync for low-powered devices." Spin: "This can decrease latency when waiting for the device,
  but may lower the performance of CPU threads if they are performing work in parallel with the CUDA thread." Yield:
  "This can increase latency when waiting for the device". BlockingSync: "block the CPU thread on a synchronization
  primitive". How sure: high.
- **What this machine does by default is not known.** With one context and 20 processors the first rule means spin. The
  N1X is a system-on-chip, but whether the driver treats it like a Tegra device is not documented. The probe set no flag
  (no `cudaSetDeviceFlags` in E/probe/probe.cu), so its "launch plus wait: 17 us" (E/AGENTS.md:66) is the Auto policy,
  whatever that resolves to. Basalt is no guide for one GPU: it asks for Spin only when it initialises a further card
  (B/src/models/qwen4exp/load/sessions.cpp:20-24) and sets no flag for the first. `cudaGetDeviceFlags` returns the flags
  that were set (CU/cuda_runtime_api.h:1800-1838), not what Auto chose; what tells spinning from blocking is the CPU
  time of the waiting thread. How sure: low; see H5.
- **The policy can also be set per stream.** `cudaSynchronizationPolicy` has Auto, Spin, Yield and BlockingSync
  (CU/driver_types.h:1508-1512) and is a stream attribute (CU/driver_types.h:4328-4330, `cudaStreamSetAttribute`,
  CU/cuda_runtime_api.h:2173). How sure: high that the API exists.
- **Stream priorities are a hint.** "Priorities provide a hint to preferentially run work with higher priority when
  possible, but do not preempt already-running work or provide any other functional guarantee on execution order."
  (CU/cuda_runtime_api.h:1931-1934); "only compute kernels launched in priority streams are affected"
  (CU/cuda_runtime_api.h:1959-1960);
  lower numbers mean higher priority and the range comes from `cudaDeviceGetStreamPriorityRange`
  (CU/cuda_runtime_api.h:544-577). Basalt uses them on this machine: "side branches at stream priority -5" (LOG:17157).
  Graph nodes can carry priorities with the instantiate flag UseNodePriority or `CUDA_GRAPHS_USE_NODE_PRIORITY` [N-env].
  How sure: high for the API; the priority range of this GPU is not printed by the probe.
- **Queued work may sit in the driver.** Basalt's authors write, as something they measured, that the driver batches
  command submission, so a host wait that only reads memory never lets the kernel start, and the wait must make a driver
  call (B/include/basalt/core/graph.hpp:8-12; a second place makes a stream query so that queued copies are submitted at
  once and not at the next query, B/src/core/expert_tier.cpp:1240). The cited lines name no operating system. The only
  link to Windows I found is Basalt's 0.7.0 change log, which lists stream flushes among its Windows items
  (B/docs/changelog/0.7.0.md:42); that WDDM drivers batch CUDA launches is also what I remember from NVIDIA forum
  answers: UNVERIFIED. Their decode loop launches one graph per token, makes one `cudaStreamQuery` right after it so
  that the driver submits the graph (B/src/models/qwen4exp/decode/session.cpp:1129), then spins on a word in mapped host
  memory that the GPU advances per layer, and while a layer is outstanding queries again every 2 ms
  (B/src/models/qwen4exp/decode/session.cpp:1119-1160); the drafter loop queries every 1024 spins
  (B/src/models/qwen4exp/decode/mtp/draft.cpp:95-140). CUDA's documents do not mention batched submission of launches
  (the only hits for "batch" in [N-async] are the batched memory copy functions; "flush" has no hit about launches there
  or in the 13.5 headers). The project's probe cannot tell either: its 18 us per launch back to back and 17 us with a
  wait after every launch (E/AGENTS.md:66) are equal within noise, which fits a driver that submits every launch at once
  as well as one whose flush is cheap. How sure: medium; it is the single most important thing to measure first (H6).
- **Two ways to learn that a pass is done.** A driver call (`cudaStreamSynchronize`, `cudaStreamQuery`, `cudaEventQuery`
  [N-async]) or a value the GPU writes into mapped pinned memory that the host reads. Basalt uses the second
  (B/src/models/qwen4exp/decode/session.cpp:1131-1140), and it bounds its device-side waits and reports one that timed
  out through such a word (B/include/basalt/kernels/wait_abort.hpp:1-16). How sure: medium.
- **What the host may do while a pass runs.** "Updates take effect the next time the graph is launched, so they do not
  impact previous graph launches, even if they are running at the time of the update. A graph may be updated and
  relaunched repeatedly, so multiple updates/launches can be queued on a stream." [N-graphs]. So the host can prepare
  the next launch during a pass, and can even queue it behind the running one, as long as the next pass needs nothing
  the host has yet to see. How sure: high for the document; the gain here is not measured (H18).
- **Environment settings of the runtime** [N-env]: `CUDA_PREFER_SPINLOCKS_ON_HOST=1` asks the runtime to "prefer a
  spin-based locking mode for certain internal host-side synchronization paths"; `CUDA_SCALE_LAUNCH_QUEUES` (0.25x,
  0.5x, 2x or 4x) sizes "the queues available for launching work"; `CUDA_DEVICE_MAX_CONNECTIONS` (1 to 32, default 8)
  sets the number of work queues, streams that share one get "a false dependency", and "it is recommended that the work
  queue count, controlled via this environment variable, be greater than or equal to the number of active CUDA streams
  per context". None is measured here. How sure: high that they exist.

### 2.8 The CPU: two kinds of cores in two clusters

- **Core map** [M1, M3]. The part numbers are those of Linux's list: 0xD85 is Cortex-X925, 0xD87 is Cortex-A725 [LX-cpu,
  lines 98-99]. The registry value `CP 4000` is the core's ID register MIDR_EL1: Windows names these values by its
  numbering of system registers (`ARM64_SYSREG`, SDK/winnt.h:6183-6188), which gives 0x4000 for the register 3, 0, 0, 0,
  0, and that is MIDR_EL1 in Arm's numbering (from memory). The values are 0x410FD851 on processors 5-9 and 15-19 and
  0x410FD871 on the others, and the registry's `Identifier` strings say "Model D85" and "Model D87" [V4]. This agrees
  with Basalt's "10x Cortex-A725 + 10x Cortex-X925" (B/docs/arm64.md:72).

  | Logical processors | Core | Windows EfficiencyClass | L2 per core | L3 shared by | SchedulingClass | CPU set IDs |
  | --- | --- | --- | --- | --- | --- | --- |
  | 0-4 | Cortex-A725 | 0 | 512 KiB | 8 MiB, processors 0-9 | 0 | 256-260 |
  | 5-9 | Cortex-X925 | 1 | 2 MiB | 8 MiB, processors 0-9 | 2 (5), 3 (6-9) | 261-265 |
  | 10-14 | Cortex-A725 | 0 | 512 KiB | 16 MiB, processors 10-19 | 1 | 266-270 |
  | 15-19 | Cortex-X925 | 1 | 2 MiB | 16 MiB, processors 10-19 | 5 (15, 18), 4 (16, 17), 6 (19) | 271-275 |

  Every core has 64 KiB + 64 KiB of L1 with 64-byte lines; one NUMA node, one processor group [M1]. How sure: high.
- **What the classes mean.** "A core with a higher value for the efficiency class has intrinsically greater performance
  and less efficiency than a core with a lower value for the efficiency class." [MS-procrel]. Microsoft's page for the
  CPU set structure gives no meaning for SchedulingClass [MS-cpusetinfo]. How sure: high.
- **Measured speed of every core** [M4], one thread pinned with `SetThreadAffinityMask`, Basalt loaded but idle: a
  scalar loop in Python takes 25.9 to 27.6 ms on nine of the ten X925 cores (32.0 ms on processor 7) and 49.7 to 57.8 ms
  on the A725 cores. The X925 cores are 1.9 times as fast (medians 26.7 against 50.1 ms); among themselves they differ
  by a few percent, so the SchedulingClass order did not show as speed. One thread copies 256 MiB at 21.2 to 26.5 GB/s
  on 18 of the cores (10.4 on processor 0 and 17.6 on processor 2); the cores of the second cluster (10-19) are about
  13% ahead of their kind in the first (A725: 23.8 to 25.5 against 21.3 to 22.2 GB/s; X925: 25.0 to 26.5 against 21.2 to
  23.9), so for copying an A725 core of the second cluster is as fast as an X925 core of the first. How sure: high for
  this test; it is an interpreter loop and one run per core, not our code.
- **Clocks and parking move.** At one sample the A725 cores ran at 2,808 MHz and the X925 cores at 2,470 or 4,004 MHz
  [M17]; `Win32_Processor` gives 4,004 MHz as maximum [M2]. At one moment processors 0-14 were flagged parked and 15-19
  not; a later sample differed [M1, M17]. The base power plan keeps at least 15% of the A725 class and 0% of the X925
  class unparked; the overlay that is active on AC raises both to 25% (2.12) [V1]. The plan prefers the fast cores for
  short and long threads (heterogeneous policy value 2) [M12]. How sure: high.
- **Pinning.** Windows offers three strengths. An ideal processor is "a hint to the scheduler about the preferred
  processor for a thread" [MS-ideal]. CPU sets "declare application affinity in a 'soft' manner that is compatible with OS power
  management" [MS-cpusets]. A hard affinity mask restricts the thread, and Microsoft warns: "Setting an affinity mask for
  a process or thread can result in threads receiving less processor time, as the system is restricted from running the
  threads on certain processors." [MS-aff]. Basalt reads core classes from EfficiencyClass (B/src/platform/cpu.cpp:79-135).
  How sure: high.

### 2.9 Instruction sets and compilers

- **Present on all 20 cores** [M1], names from SDK/winnt.h:14988-15076 (flags up to 88, where the header of this SDK
  ends) and [MS-pf] (the rest): NEON (19), Armv8 base (29), the Armv8 crypto set (30), CRC32 (31), atomics LSE (34) and
  LSE2 (62), dot product (43), JSCVT (44), LRCPC (45), SVE (46), SVE2 (47), SVE AES (49), SVE bit permute (51), SVE BF16
  (52), SVE SHA3 (55), SVE SM4 (56), SVE I8MM (57), SHA3 (64), SHA512 (65), I8MM (66), half-precision FP16 (67), BF16
  (68), and the counter features 91 and 92. Not present: SVE2.1 (48), SVE 128-bit polynomial multiply (50), extended
  BF16 (53, 69), SVE B16B16 (54), SVE matrix multiply F32MM and F64MM (58, 59) and every SME feature (70-88). For flag
  30 Microsoft names only "AES, SHA1 and SHA2" [MS-pf]; that polynomial multiply (PMULL) is present too follows from the
  ID register: `CP 4030` (ID_AA64ISAR0_EL1) is 0x0221111110212120 on every core, and its AES field is 2, which stands
  for AES with PMULL (field layout from memory). `CP 4024` (ID_AA64ZFR0_EL1) is 0x110100110011, which matches the SVE
  entries of this list field by field [V4]. All ID registers in the registry are the same on all 20 cores, except the
  core's own ID `CP 4000` [M3, V4], so code needs no per-core feature check. How sure: high.
- **SVE works under this Windows, at 128 bits.** A test program using SVE and SVE2 intrinsics runs correctly; the vector
  length is 16 bytes (`svcntb` returns 16) [M5]. So SVE vectors are no wider than NEON's here; what SVE adds is
  predication and gather. How sure: high.
- **MSVC.** `cl` 19.52.37029 (toolset 14.52.37025) for ARM64, from VS 18 Build Tools [M6]. Switches: `/arch:armv8.0` to
  `armv8.9` and `armv9.0` to `armv9.5` with optional `+feature`, and `/feature:` (cssc, faminmax, lse, rcpc, rcpc2, sme)
  (S/cl-help-arm64.txt:47-60). "By default, the compiler uses the /arch:armv8.0 behavior if no architecture is specified."
  and "Depending on your version of Visual Studio, the compiler may not yet generate instructions from all feature sets
  required by the extension level you specify." [VC-arch]. The project sets no `/arch` (E/CMakeLists.txt:16-23), so host
  code is compiled for Armv8.0. `/favor` does not exist for Arm64: its form is "/favor:{blend | ATOM | AMD64 | INTEL64}"
  [VC-favor] and `cl /?` for Arm64 does not list it [M6]. For atomics: with the default `/arch:armv8.0` the compiler
  does not assume the LSE instructions this CPU has (the help lists `lse` as on from Armv8.1), and `cl /?` offers
  `/forceInterlockedFunctions[-]`, which links out-of-line atomics that pick the Armv8.0 or the LSE form at run time
  (S/cl-help-arm64.txt:56, 60); whether that switch is on by default I did not find out. How sure: high.
- **Whole-program and profile-guided optimisation.** The project already uses `/GL` and `/LTCG` (E/CMakeLists.txt:19, 23):
  "Whole program optimization allows the compiler to perform optimizations with information on all modules in the
  program." [VC-gl]. "Profile-guided optimizations are only available for x86, x64, or ARM64 native targets." [VC-pgo];
  the instrumented way is link with `/LTCG /GENPROFILE`, run, link with `/LTCG /USEPROFILE` [VC-pgo]. A sample-based
  variant is in preview since MSVC 14.51: "Sample-based PGO: Preview support for sample-based profile guided
  optimizations." [VC-new]. Not tried here. How sure: high that they exist for Arm64.
- **MSVC's SVE support is new and incomplete.** It arrived in 14.51: "Arm SVE support: First Arm Scalable Vector
  Extension (SVE) support in MSVC, including frontend type support, intrinsic lowering, callee-saved register unwinding,
  and DIA SDK support." [VC-new]. In my test MSVC compiled SVE intrinsics without any `/arch` switch, and `svadd`, `svmul`,
  `svld1`, `svst1`, `svwhilelt`, `svaddv` and the SVE2 `sveor3` worked, but `svmla_f32_m` and `svmla_f32_x` failed at
  link time with LNK2019: declared in `arm_sve.h`, not implemented [M5]; `svmla_f32_x` fails the same way with
  `/arch:armv9.2` [V5]. How sure: high for this compiler version.
- **clang-cl is installed.** `C:/Program Files (x86)/Microsoft Visual
  Studio/18/BuildTools/VC/Tools/Llvm/ARM64/bin/clang-cl.exe`, "clang version 22.1.3", target `aarch64-pc-windows-msvc`,
  with `lld-link` and `llvm-profdata` beside it. A plain shell does not find it; after `vcvarsarm64.bat`, which the
  project's build script calls (E/build.cmd:14), all three are on PATH [M6, V5]. It compiled the whole SVE test
  including `svmla_f32_m` with `/clang:-march=armv9.2-a`. With clang-cl the header to include is `<arm_neon.h>`: a
  program that includes MSVC's `<arm64_neon.h>` compiles but does not link (undefined `neon_dupqrf32` and
  `neon_fmulq32`) [M5, V5]. The project's build uses MSVC only (E/build.cmd). Objects of clang-cl would not take part in
  MSVC's `/GL` link-time optimisation as far as I know: UNVERIFIED. How sure: high that it is there and works.

### 2.10 Thread priority, quality of service, timers

- **Timer.** The system timer ticks every 15.625 ms now and can be set as fine as 0.5 ms [M1]; the performance counter
  runs at 10 MHz [M1]. `Sleep` rounds to ticks: "If dwMilliseconds is less than the resolution of the system clock, the
  thread may sleep for less than the specified length of time" [MS-sleepfn]. `timeBeginPeriod` now acts per process: "Starting with Windows 10, version 2004, this
  function no longer affects global timer resolution." and "Starting with Windows 11, if a window-owning process becomes
  fully occluded, minimized, or otherwise invisible or inaudible to the end user, Windows does not guarantee a higher
  resolution than the default system resolution." [MS-timer]. A timer made with `CREATE_WAITABLE_TIMER_HIGH_RESOLUTION`
  is meant "for time-critical situations when short expiration delays on the order of a few milliseconds are
  unacceptable" [MS-wtimer] (SDK/synchapi.h:641). How sure: high.
- **Quality of service decides core and clock.** "On platforms with heterogeneous processors, the QoS of a thread may
  restrict scheduling to a subset of processors, or indicate a preference for a particular class of processor." A window
  in focus gets High; "Windowed applications that are not visible or audible to the end user" get Low: "On battery,
  selects most efficient CPU frequency and schedules to efficient core."; background services get Utility with the same
  rule; Eco "Always selects most efficient CPU frequency and schedules to efficient cores." Threads no rule covers are
  classified by heuristics that "include (but are not limited to) thread priority" [MS-qos]. How sure: high.
- **Opting out.** A process sets `ProcessPowerThrottling` with ControlMask = `PROCESS_POWER_THROTTLING_EXECUTION_SPEED`
  and StateMask = 0; Microsoft's example labels this "HighQoS", and without it "the system will use its own heuristics
  to automatically infer a Quality of Service level" [MS-spi] (constants: SDK/processthreadsapi.h:1219-1220). The same
  structure with `PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION` cleared keeps timer requests honoured [MS-spi]. Basalt
  does the first (B/src/platform/system.cpp:166-172). A single thread can be tagged the same way with
  `SetThreadInformation` [MS-qos]. How sure: high.
- **Priority.** Base priorities: in a Normal-class process a thread at `THREAD_PRIORITY_HIGHEST` has 10, in an
  Above-Normal process 12, and `THREAD_PRIORITY_TIME_CRITICAL` gives 15 in every class but Realtime
  ([MS-sched], table "Base Priority"). "A thread with a base priority level above 11 interferes with the normal operation of the operating
  system." [MS-prio]. Basalt's server runs in the Normal class [M9]. How sure: high.

### 2.11 GPU scheduling, the display, and timeouts

- **Hardware-accelerated GPU scheduling is on.** dxdiag: "Hardware Scheduling: DriverSupportState:Stable Enabled:True"
  (S/dxdiag.utf8.txt:88); the registry holds no `HwSchMode` override [M11]. With it, "Windows can now offload most of GPU
  scheduling to a dedicated GPU-based scheduling processor", while "Windows continues to control prioritization and
  decide which applications have priority among contexts." Before it there was "a high-priority thread running on the
  CPU that coordinates, prioritizes, and schedules the work submitted by various applications", with "limitations in
  terms of submission overhead, as well as latency for the work to reach the GPU" [MS-hags]. How sure: high that it is
  on; what it does to CUDA launch latency on this machine is not known.
- **The same GPU draws the desktop**: 3270 x 2180 at 120 Hz, HDR supported, display active [M10, M7]. The adapter exposes
  engines named 3D, video decode, copy, security, video encode and "ofa" (optical flow, as I read the name); none is called compute [M9]. Which
  engine CUDA kernels are accounted to was not observed (Basalt was idle). How sure: high for the list.
- **Timeout detection.** The Windows GPU scheduler "detects when the GPU takes more than the permitted amount of time to
  execute a particular task. The GPU scheduler then tries to preempt this particular task. The preempt operation has a
  'wait' timeout, which is the actual TDR timeout. The default timeout period in Windows is two seconds." [MS-tdr]. The
  registry of this machine sets no `TdrDelay`, `TdrLevel` or `TdrDdiDelay` [M11], so the defaults apply. Microsoft says
  of these values: "End users shouldn't manipulate these registry keys." [MS-tdrkeys]; Basalt's notes suggest raising
  `TdrDelay` for a GPU that drives a display (B/docs/platforms.md:87). Whether CUDA work can be preempted inside a
  kernel on this GPU is not printed by the probe (`cudaDevAttrComputePreemptionSupported`, CU/driver_types.h:2152; also
  `cudaDevAttrKernelExecTimeout`, "Specifies whether there is a run time limit on kernels", CU/driver_types.h:2080).
  dxdiag shows what the driver declares to Windows: "Graphics Preemption: Pixel" and "Compute Preemption: Dispatch"
  (S/dxdiag.utf8.txt:90-91). For the second Microsoft says: "The driver cannot stop currently executing compute shader
  commands that were dispatched from a thread group but can prevent all pending commands from being dispatched."
  [MS-preempt]. That is written for Direct3D compute shaders; if it holds for CUDA too, a running kernel is not
  interrupted, and one that runs longer than the timeout risks a reset. How sure: high for the defaults and the dxdiag
  lines, low for what they mean for a long CUDA kernel.
- **GPU clock, idle, on AC:** graphics clock 2,346 MHz of 3,003 MHz maximum, state P0, 7.5 W [M7]. dxdiag says "Power
  P-states: Not Supported" [M10]. Under load and on battery: not measured. How sure: high for the idle values.

### 2.12 Power plan, battery, and the standby crash

- **Power plan** [M12, V1]: only "Balanced" exists. On AC an overlay is active on top of it,
  `ded574b5-45a0-4f42-8737-46345c09c238`, which the registry names "Max Performance Overlay"; on battery there is none.
  `powercfg /qh SCHEME_CURRENT` lists the base plan without the overlay; the overlay's values come from `powercfg /qh`
  with its GUID. The table shows what is in force: on AC the overlay's value where it has one, the base plan's
  otherwise.

  | Setting | On AC | On battery |
  | --- | --- | --- |
  | display off after / standby after | never / never | 180 s / 180 s |
  | hibernate after | never | 7 days |
  | lid close, sleep button | sleep, sleep | sleep, sleep |
  | power button | sleep | hibernate |
  | minimum processor state, A725 class / X925 class | 50% / 50% (overlay; base plan 46% / 42%) | 46% / 42% |
  | maximum processor state, both classes | 100% | 100% |
  | energy performance preference, A725 class / X925 class (lower favours speed, from memory) | 2 / 2 (overlay; base plan 30 / 45) | 30 / 45 |
  | cores kept unparked at least, A725 class / X925 class | 25% / 25% (overlay; base plan 15% / 0%) | 15% / 0% |
  | busy share above which the clock is raised / below which it is lowered | 60% / 20% | 90% / 30% |
  | processor boost policy | 60 | 40 |
  | thread scheduling on mixed cores, long and short threads | prefer fast cores | prefer fast cores |
  | system cooling policy | active | passive |
  | NVMe idle timeout | 200 ms | 100 ms |
  | time limit of "execution required" power requests | none | 300 s |
  | energy saver starts at | never | 20% battery |

  How sure: high for the rows as read (S/powercfg-table.txt, V/power-overlay.out.txt, V/power-acdc.out.txt); whether
  Windows applies the overlay exactly as `powercfg` lists it was not measured. So battery changes three things for the
  CPU, not only the timeouts: the overlay is gone, the base plan itself waits for more load before it raises the clock
  and boosts less, and the quality-of-service rules of 2.10 apply.
- **Sleep states.** Only "Standby (S0 Low Power Idle) Network Connected", hibernate and fast start-up exist; S1 to S3
  do not [M12]. This is Modern Standby. How sure: high.
- **The crash.** The System log holds five bug checks 0x0000019C with first parameter 0x50, on 2026-12-03 17:40, 12-04
  01:00, 12-04 23:17, 12-05 13:22 and 12-05 13:38 [M16]. Microsoft: "This indicates that Win32k did not turn the monitor
  on in a timely manner."; parameter 0x50 is "Calling monitor driver to power on" [MS-19c]. So the watchdog fires on the
  way back to a lit display, not at the standby entry as such. Four of the five restarts follow a standby entry (System
  event 506) by 97 to 110 s, with almost nothing logged in between; that time includes the watchdog's wait, the dump and
  the restart. The third (12-04 23:17) does not fit: the last standby entry before it is 11 hours older and the last
  event of any kind 30 minutes [V2]. The note of the session that analysed the two crashes of 12-05 says both came
  seconds after a standby entry while an LLM ran on the GPU, with the display then set to switch off after 300 s on AC,
  and that the user wanted to turn that timeout off; it is off now [M12]. No bug check 0x19C is logged after 12-05
  13:38, with 7 standby entries since [V2]; whether the GPU was busy during those is not known, so this does not prove
  the cause. The note warns: "A closed lid, the power button or battery power can still trigger it."
  (NOTE/surface-standby-crash.md). The log also holds a bug check 0x1C8 on 2026-12-05 18:31, which is a long hold of the
  power button by the user, "a diagnostic bugcheck used to capture a dump when the system is about to be hard reset"
  [MS-1c8]; the restart after it came 86 s after another standby entry [V2], so it may be the same hang, ended by hand.
  A bug check 0x10D on 2026-11-29 I did not analyse. There were 95 standby entries in the last seven days [M16]. How
  sure: high for the events, medium for the cause (two of five analysed, one of five does not fit).
- **What starts standby.** "A system enters modern standby when the display turns off. This will occur in response to:
  the user pressing the power button / the user closing the lid / the user selecting Sleep from the power button in
  Settings / the system idling out" [MS-standby]. Later in that sequence "The system suspends desktop applications"
  [MS-standby]; "Desktop apps are stopped by the Desktop Activity Moderator (DAM)" [MS-s3]. How sure: high.
- **What a program can hold back.** `SetThreadExecutionState` with `ES_CONTINUOUS` plus `ES_SYSTEM_REQUIRED` and
  `ES_DISPLAY_REQUIRED` stops the idle timers: `ES_SYSTEM_REQUIRED` "Forces the system to be in the working state by
  resetting the system idle timer.", `ES_DISPLAY_REQUIRED` "Forces the display to be on by resetting the display idle
  timer.", and `ES_CONTINUOUS` "Informs the system that the state being set should remain in effect until the next call
  that uses ES_CONTINUOUS and one of the other state flags is cleared." [MS-ste]. The newer form is a power request
  object (`PowerCreateRequest`, `PowerSetRequest`) [MS-preq]. How sure: high.
- **What it cannot hold back.** "The SetThreadExecutionState function cannot be used to prevent the user from putting
  the computer to sleep." [MS-ste]. "Except for PowerRequestAwayModeRequired on Traditional Sleep (S3) systems, power
  requests are terminated upon user-initiated system sleep entry (power button, lid close or selecting Sleep from the
  Start menu)." and "On Modern Standby systems on DC power, system and execution required power requests are terminated
  5 minutes after the system sleep timeout has expired." [MS-preq]. "Power requests will block the NoCS phase
  indefinitely on AC power, and for up to 5 minutes on DC power." [MS-standby]. On this machine the lid and the sleep
  button mean sleep on AC and on battery; the power button means sleep on AC and hibernate on battery [V1].
  How sure: high. So a request is necessary and not enough.
- **Warnings a program can get.** `GUID_CONSOLE_DISPLAY_STATE`: "The current monitor's display state has changed." with
  the values off, on and dimmed; `GUID_LIDSWITCH_STATE_CHANGE`: "The state of the lid has changed (open vs. closed).";
  also `GUID_ACDC_POWER_SOURCE` [MS-psguid]. On suspend, "each application has two seconds to perform any necessary
  actions before the system starts the transition to sleep" [MS-sleep]. Whether the display-off notice arrives early
  enough to stop GPU work before the crash is not known (H13). How sure: high for the documents.
- **Who holds requests** can be listed with `powercfg /requests`, which needs an elevated prompt (it refused here) [M16].

## 3. Ideas and hypotheses for our engine

None of these experiments was run for this note. Each is a lab program in the sense of E/lab/README.md: its own folder
`lab/<topic>/`, started only through `pwsh -File tools\gpu.ps1 <exe>`, done in under a minute, printing `RESULT` lines.
One caveat for all of them: while Basalt is loaded only 2 to 7.6 GiB of the GPU's own share are free, and the figure
moves (2.2), so a lab program that allocates more gets borrowed Windows RAM without being told. Every lab program should
print the two counters of H1 next to its numbers. The fact check tightened most of the experiments; the last section
says how.

**H0. Print what the probe leaves open.** Extend `probe/probe.cu` (or add `lab/attrs`) to print: `cudaGetDeviceCount`
(CU/cuda_runtime_api.h:1287) and every device's name; the device attributes HostRegisterSupported,
HostRegisterReadOnlySupported, CanUseHostPointerForRegisteredMem, StreamPrioritiesSupported, ComputePreemptionSupported,
KernelExecTimeout, HostNativeAtomicSupported, PageableMemoryAccessUsesHostPageTables, DirectManagedMemAccessFromHost,
GlobalMemoryBusWidth, MemoryClockRate, MaxPersistingL2CacheSize, MaxAccessPolicyWindowSize, HostNumaId, TccDriver and
LocalityDomainCount (CU/driver_types.h:2080-2202); through the driver API the three virtual-memory attributes of 2.3
(CU/cuda.h:922, 961, 965); and the stream priority range (CU/cuda_runtime_api.h:577). The probe already prints the
runtime and driver versions (E/probe/probe.cu:107-109, 117-118). Number to look at: the printed values. It settles
whether the NPU is a CUDA device (2.1), the bus width behind the bandwidth ceiling (2.1), whether registration and host
memory from the virtual memory API are offered (2.3), whether kernels have a run time limit or can be preempted (2.11),
and the priority range (2.7). It does not show what the Auto wait policy resolves to: `cudaGetDeviceFlags` returns the
flags that were set (2.7); H5 answers that.

**H1. Placement decides speed, and only Windows' counters show placement.**
Experiment `lab/mem-placement`, with Basalt loaded and idle. It can push Basalt's memory out of the carve-out, so it
needs the user's consent. First print the free part of the carve-out (`nvidia-smi` memory.free). Then allocate 1 GiB
blocks with `cudaMalloc` one after the other, from below that free part to 8 GiB above it (at most 16 blocks). Fill each
block on the GPU with `cudaMemset`, wait until the process's `\GPU Process Memory(pid_N*)\Dedicated Usage` and `\Shared
Usage` have settled, print both, then read the block ten times and print best and median GB/s (the median of the probe
is 3% below its best, the effect looked for is 11%). Print Basalt's two counters before the first block and after the
last. Confirmed if the blocks that the counters put into Shared Usage read slower (expected: near 242 instead of 272
GB/s) and the blocks counted as dedicated do not. Killed if blocks in both segments read alike: then the carve-out is
not a speed limit and the 11% of pinned memory has another cause. No result if our Shared Usage never grows: then
Windows made room in the carve-out, and Basalt's counters show whether it did so by moving Basalt's memory out, which
answers half of open question 1. Consequence if confirmed: the weights must be the first allocation of the process, and
the start-up check of section 5 becomes mandatory.

**H2. Why pinned RAM is 11% slower: page size, GPU cache, or neither.**
Experiment `lab/mem-kinds`, 1 GiB each (2 GiB may no longer fit the free part of the carve-out, 2.2), each case in a
fresh process and with the counters of H1 printed after the allocation, so that every case is tied to a segment: (a)
`cudaMalloc`; (b) `cudaHostAlloc` Mapped; (c) the same with WriteCombined; (d) `VirtualAlloc` plus `cudaHostRegister`
Mapped, read through the pointer from `cudaHostGetDevicePointer`; (e) `VirtualAlloc` with `MEM_LARGE_PAGES` plus
`cudaHostRegister` (prints "skipped" without the privilege of 2.4); (f) like (d) with the ReadOnly flag; (g) host memory
from the virtual memory API, made as Basalt makes it (2.3); (h) device memory from the virtual memory API. Every case
prints the return code of its allocation and registration: that (d) to (h) work at all on this driver is a result of its
own. The CPU writes every host-side case first. Four read patterns each: the probe's streaming read; 64-byte reads at
random places of the whole region; one 8 MiB piece read 200 times; one 256 KiB piece read 5,000 times (the last two fit
the 24 MiB L2 cache, so this is on purpose not the rule of E/lab/README.md:8). Numbers: GB/s per kind and pattern, best
and median of ten.
Reading the result. The random pattern cannot gain from the cache in any case; if its gap between (a) and (b) is far
larger than 11% and (e) closes it, or if (e) streams near 272, the cause is page size, and large pages are worth the
privilege. The 256 KiB piece spans only 64 small pages, so page size hardly matters for it; if it is several times
slower in (b) than in (a), pinned memory is not cached by the GPU as on Tegra [N-tegra], and no small hot data (states,
tables, caches) may live in pinned memory. Compare (d) and (g) with (b) there: on Tegra only registered memory can be
cached. The 8 MiB piece mixes both effects and is closer to the size of our tables. If neither effect shows, borrowed
RAM is simply 11% slower and only the carve-out size matters.

**H3. Why managed memory reads at 95 GB/s.** Two candidates. (1) CUDA sees two devices and falls back to mapped host
memory (2.3); but mapped host memory reads at 242 GB/s in the same probe, so this alone does not give 95. (2) The driver
does work for managed memory around every launch, and the probe's pair of events measures it together with the read
(E/probe/probe.cu:67-74).
Experiment: print `cudaGetDeviceCount`; then the probe's managed read (a) as it is; (b) with `CUDA_VISIBLE_DEVICES=0`;
(c) with `CUDA_MANAGED_FORCE_DEVICE_ALLOC=1` [N-um]; (d) as two read kernels queued back to back with no synchronise
between them, the second one timed; (e) at 256 MiB and at 2 GiB; (f) launch plus wait of an empty kernel while 2 GiB of
managed memory exist. Numbers: GB/s (95 today), and microseconds for (f) (17 without managed memory). Candidate (1)
holds if the count is 2 and (b) or (c) lifts the rate; candidate (2) holds if the second kernel of (d) reads near 272
GB/s or (f) costs milliseconds. Low priority: even at 272 GB/s the rule "The CPU must not access managed memory while
the GPU is active" [N-mem] keeps it away from weights. It would matter only as memory the loader can write and the GPU
reads at full speed, which would save the copy of H4.

**H4. The fastest load: many unbuffered reads in flight into small pinned blocks, each copied to its final place.**
Why: the CPU cannot write `cudaMalloc` memory (2.3), the SSD gives 10 to 14 GB/s only with 4 or more requests in flight
and blocks of 1 MiB or more, untouched pages slow reads down (2.5), and host-to-device copies run near 126 GB/s
(LOG:16783). Experiment `lab/load`: a ring of 16 pinned buffers of 4 MiB (`cudaHostAlloc`, touched once), one unbuffered
overlapped handle with a completion port, 16 reads in flight; every finished block goes with `cudaMemcpyAsync` to its
place in a 6 GiB `cudaMalloc` region; read 6 GiB of a model shard. Numbers: GB/s end to end, next to the rate of
`S/readbench/readbench.exe <shard> iocp 6144 4096 16 0 1` in the same minute; seconds for `cudaMalloc` of the region and
for the pinned buffers; CPU seconds of the process; and a checksum of the device region, computed by a kernel, against
the checksum of the same file range (a loader that is fast and wrong is no result). With Basalt loaded most of the 6 GiB
land in borrowed RAM (2.2): print the counters of H1 and say so next to the number. Variant B, for the design that keeps
weights in pinned RAM: read straight into one 6 GiB `cudaHostAlloc` region and also time that allocation (Basalt needed
3.9 s to get 17.55 GiB of pinned memory, LOG:17149). Variant C: one 4 KiB read 50 ms before the timed part, to see
whether it removes the slow first read (2.5). Confirmed if end to end reaches 90% of the plain read rate: 25 GB then
load in about 3 s. The number to beat is Basalt's 19.14 GiB onto the GPU in 4.5 s, which is 4.6 GB/s (LOG:17147). Killed
if the copies stall the reads; then try 16 MiB blocks or a separate copy thread.

**H5. Spin, yield or block while waiting.**
Experiment `lab/wait`, one process start per flag (`cudaDeviceScheduleAuto`, `Spin`, `Yield`, `BlockingSync`, set before
the context exists): 1,000 times each, launch and wait for an empty kernel, a 1 ms kernel and a 25 ms graph, waiting
with `cudaStreamSynchronize`. The last kernel of the work advances a word in mapped pinned memory; a second host thread
on another X925 core spins on that word and takes the time when it changes. Numbers: median and 99th percentile of the
wake-up latency (return of `cudaStreamSynchronize` minus the change of the word), and the CPU time of the waiting thread
(`GetThreadTimes`) as a share of the wall time. That share during the 25 ms graph is what tells how Auto resolves on
this machine: near 100% is spinning, near 0% is blocking. Baseline: 17 us for launch plus wait of the empty kernel
(E/AGENTS.md:66). Decision: the flag with the lowest 99th percentile; if the wait of H6 (a mapped word) beats all four,
the flag only matters for start-up and error paths.

**H6. Does queued work start without another driver call?** This decides the shape of the launch loop.
Experiment `lab/submit`: the first kernel of the work writes a counter into mapped pinned memory when it starts. Every
round begins on an idle, synchronised stream. The host (a) launches and then only reads that word, with no CUDA call on
any thread until the word changes or 100 ms have passed; (b) launches, calls `cudaStreamQuery` once, then reads the
word; (c) and (d) the same with a graph launch; (e) like (a), but with 64 launches queued before the wait, to see
whether the driver submits when a batch is full; (f) like (a), followed after 1 ms by a second launch, to see whether
the next launch submits the one before. 1,000 rounds each. Numbers: median, 99th percentile and maximum of the time from
the return of the launch call to the change of the word, the count of time-outs, and for (a) the histogram of the times:
a fixed delay points to a timer in the driver, time-outs to submission only on a driver call. Basalt's claim
(B/include/basalt/core/graph.hpp:8-12) is confirmed if (a) and (c) time out or are far slower than (b) and (d). If so,
also measure which call is the cheapest flush (`cudaStreamQuery`, `cudaEventQuery`, the next launch).

**H7. What a node update costs, against passing per-step values as data.**
Experiment `lab/graph-update`: a graph of 400 small kernels; before each of 1,000 launches update k of them (k = 0, 1,
10, 100, 400) with `cudaGraphExecNodeSetParams`, and for k = 400 also with one `cudaGraphExecUpdate` from a second
graph. Second variant without updates, where the kernels read their per-step values from a small device buffer that the
graph's first node copies from mapped host memory; third variant where they read them straight from mapped host memory.
Numbers: host microseconds per launch for each k and each variant, split into the update calls and the launch call, and
the time of the pass on the GPU. Expected: updates cost microseconds each and the data variants cost nothing extra on
the host; the experiment gives the price list for the design.

**H8. Conditional nodes work here and keep a loop on the GPU.**
Experiment `lab/graph-cond`, three separate graphs, because the features exclude each other (2.6). (1) A graph launched
by the host with a WHILE node whose body is one empty kernel and one kernel that counts down a device counter and clears
the condition at zero; the handle is created with `cudaGraphCondAssignDefault`; one launch each for 1, 10, 100 and 1,000
rounds; a second counter that the body increments must equal the number of rounds afterwards. Add an IF node with an
ELSE body chosen by a kernel, and check which body ran. (2) A device graph (DeviceLaunch flag) with the same two kernels
that tail-launches itself until the counter is zero, started from a parent graph. (3) A graph with a device-updatable
kernel node whose grid size is changed by an earlier kernel (CU/driver_types.h:4017-4045), uploaded before its launch;
the node writes how many blocks ran. Numbers: the return code of every build step and the correctness checks (does it
work on this driver, not merely return), microseconds per round for (1) and (2) and per launch for (3), against a host
loop that launches a one-kernel graph and waits by the best method of H5 and H6. Useful if a round costs a few
microseconds, far below a host round trip: then "draft, check, decide whether to go on" can stay on the GPU, and the
host only fetches results. The cheaper of (1) and (2) is the loop to build on. A graph of kind (1) or (3) can be
instantiated only once, so every request slot needs its own.

**H9. The launch thread on one fast core, by CPU set.**
Experiment: the 25 ms loop of H5 with the thread assigned by `SetThreadSelectedCpuSets` to the CPU set of processor 19
(ID 275 today; X925, 16 MiB L3 cluster, highest SchedulingClass), of processor 9 (ID 265; X925, other cluster), of
processor 0 (ID 256; A725), and unassigned; the program reads the IDs with `GetSystemCpuSetInformation`, it does not
carry them in its code. Each at normal priority and at `THREAD_PRIORITY_HIGHEST`; each on an idle machine and beside a
second process with 20 busy threads. Numbers: median and 99th percentile of the round trip, and how often the thread
changed processor (`GetCurrentProcessorNumber`). Expected: the A725 placement costs about twice the host time [M4]; the
unassigned thread is fine when idle and bad under load.

**H10. Windows slows a server that has no visible window.**
Experiment: the loop of H9 started in a focused console, minimised, and with no window at all; each with and without the
power-throttling opt-out of 2.10; on AC, and on battery if the user agrees. Every round also runs a fixed scalar loop
that was timed once on processor 19 and once on processor 0 at full clock: its time tells a slow core and a lowered
clock apart from scheduling delays. Numbers: the same percentiles, the time of the scalar loop, and the histogram of
processors the thread ran on. Confirmed if a run without window and without opt-out lands on A725 cores or shows the
round trip of a slower clock. The documents describe the slowing for battery [MS-qos]; no effect on AC alone therefore
decides nothing.

**H11. The desktop competes for the GPU.**
Experiment: a fixed 25 ms graph 2,000 times with (a) a still desktop, (b) a video or animation in front at 120 Hz,
(c) the display at 60 Hz. Numbers: median, 99th percentile and maximum of the pass time, and
`\GPU Engine(pid_N*)\Utilization Percentage` by engine type, which also answers which engine CUDA uses. If the 99th
percentile moves by more than a few percent, benchmarks need a fixed display state, and stream priority deserves a test.

**H12. Battery lowers the GPU clock.**
Experiment: the raw read ceiling (`lab::raw_read`) and one fixed compute kernel, on AC and on battery (the user has to
unplug), while `nvidia-smi --query-gpu=clocks.current.graphics,power.draw --format=csv -lms 200` logs. Add the wait loop
of H5 with the scalar loop of H10: on battery the CPU side changes too (no overlay, a later clock raise, 2.12), and the
two effects must be told apart. Numbers: GB/s, kernel time, GPU clock, host round trip; idle reference on AC is 2,346 of
3,003 MHz [M7]. If battery costs speed, the server says so at start.

**H13. A gate on display-off prevents the standby crash.** A failed run is a bluescreen, so this needs the user's
consent and runs in steps. What is known: the bug check is raised on the way back to a lit display, four of the five
followed a logged standby entry and one did not (2.12). Step 1, no GPU work: log the arrival times of
`GUID_CONSOLE_DISPLAY_STATE` (off and on), `GUID_LIDSWITCH_STATE_CHANGE` and the suspend and resume notices against the
System log's events 506 and 507, for a lid close and open, for the power button on AC (sleep) and on battery
(hibernate), and for the display idle timer on battery: how many milliseconds of warning are there before event 506, and
does a display-off ever come without one? Step 2, server idle with a live context: close and open the lid ten times;
count bug checks, time the first pass afterwards and print Dedicated Usage before and after (was the memory moved out,
as B/docs/arm64.md:85-86 says?). Step 3, only if 1 and 2 are clean: generation running with the gate (no new launch
after the display-off notice, wait for the running pass, no launch before the display-on notice), lid close ten times.
Numbers: bug checks (must be 0), milliseconds from the notice to an idle GPU, and milliseconds from display-on to the
first token. If step 2 already crashes, a gate cannot help: the server would have to give up its context when the
display goes off, which is a different design.

**H14. Warm every kernel at start.**
Experiment: time the first and the second launch of each kernel after start, four ways: default lazy loading;
`CUDA_MODULE_LOADING=EAGER`; EAGER plus `CUDA_DEVICE_DEFAULT_STACK_SIZE_MAX=1`; lazy loading with one
`cudaFuncGetAttributes` call per kernel at start [N-env, N-lazy]. Numbers: milliseconds of the first request and of
start-up, and GPU memory after start, each way (Basalt gives a few hundred MiB as the price of eager loading,
B/src/program/cli/startup.cpp:127-129). Decision: the cheapest way that makes the first request as fast as the second; a
warm-up pass per graph stays necessary if none does.

**H15. Compiler switches for host code.** Only if profiling shows that host time is more than about 1% of a pass.
Experiment, CPU only: the host hot paths (sampling, detokenising, request parsing) built four ways: MSVC as now, MSVC
with `/arch:armv9.2`, clang-cl with `-march=armv9.2-a`, MSVC with profile-guided optimisation. Number: nanoseconds per
call. Note for vector code: SVE is 128 bits wide here and MSVC cannot link every SVE intrinsic (2.9); write NEON.

**H16. Runtime knobs for launches that are not graphs.** `CUDA_PREFER_SPINLOCKS_ON_HOST=1` and
`CUDA_SCALE_LAUNCH_QUEUES` [N-env]: repeat the probe's 18 us single launch with each. Once the engine uses more than 8
streams at a time, also `CUDA_DEVICE_MAX_CONNECTIONS` set to their number, tested with graphs that run side by side on
different streams. Number: microseconds per launch. Low priority, since the plan is to launch graphs.

**H17. Keep the per-token state in the L2 cache.** A runtime setting, not kernel code: reserve part of the 24 MiB L2
with `cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, ...)` (CU/cuda_runtime_api.h:447, CU/driver_types.h:1994) and
mark the small buffers every layer re-reads with an access policy window on the stream or the graph nodes. Experiment:
tokens per second of one full pass with and without. Low priority until a full pass exists.

**H18. Queue the next pass before the current one ends.**
Why: launches can be queued behind running work (2.7), and every decision the host makes between two passes leaves the
GPU idle for a host round trip. Experiment, inside `lab/submit`: two 5 ms graphs, the second (a) launched after the host
saw the first end by the best wait of H5 and H6, (b) queued right after the first launch. The last kernel of the first
graph and the first kernel of the second each advance a word in mapped memory, and a host thread that spins on both
words takes the two times. Number: microseconds of idle GPU between the two graphs, (a) against (b). If (a) costs tens
of microseconds per pass, the design should let the GPU decide what runs next (H8) and keep the host out of the token
loop.

## 4. Open questions

1. Which segment backs a `cudaMalloc` block when the 32 GiB share is nearly full, and can Windows move our memory out
   of it while we run (display off, memory pressure)? (H1, H13)
2. Is the 242 against 272 GB/s gap caused by 4 KiB GPU page-table entries for system memory, by missing GPU caching of
   pinned memory, or by neither? Does the driver map registered large pages with large entries? How fast does the GPU
   read host memory from the virtual memory API, the kind Basalt keeps its weights in here (2.3)? (H2)
3. Does this driver hold queued work until the next driver call, as Basalt's authors write (without naming the operating
   system)? No CUDA document says so. (H6)
4. What does `cudaDeviceScheduleAuto` resolve to on this system-on-chip: spin, or the blocking wait the header names for
   Tegra devices? No call reports it; only the CPU time of a waiting thread shows it. (H5)
5. Does CUDA count the "NVIDIA NPU" as a second device (H0)? What makes managed memory read at 95 GB/s, when the mapped
   host memory it would fall back to reads at 242 GB/s? (H3)
6. Do conditional graph nodes, device-updatable nodes and tail launches run on this driver, and what does a round cost?
   They cannot share one graph (2.6), so which of them carries the token loop? (H8)
7. Under hardware-accelerated GPU scheduling, which engine and priority does CUDA work get, and how long can the
   desktop compositor hold up a pass? (H11)
8. What exactly triggers bug check 0x19C: any GPU work during the standby entry, or only when the display is asked to
   come back? Is an idle server with a live context safe? Why has one of the five no standby entry in the log before it,
   and why did seven later standby entries pass without one (2.12)? (H13)
9. How fast are the GPU and the memory on battery? (H12)
10. Is `SeLockMemoryPrivilege`, once granted to this account, present in a normal (not elevated) process?
11. What limits the SSD rate at 10 to 14 GB/s: the drive, its PCIe link (generation 5, 4 lanes [V3]), or decryption on
    the CPU? Why were two of six back-to-back 4 GiB reads at 7 to 8 GB/s?
12. What is the state of the driver's "CUDA sysmem fallback" setting, if this driver has it? I only remember that
    setting from NVIDIA's desktop drivers (UNVERIFIED); NVIDIA's support page for it refused the download (HTTP 403).
13. What do Windows' SchedulingClass values 0 to 6 mean [M1]? Microsoft's page does not say; the speed test showed no
    difference among the X925 cores.
14. Does `cudaHostRegister` work on this driver at all? Basalt registers nothing here (2.3), so there is no evidence
    either way. (H0, H2)
15. Does Windows apply the AC overlay as `powercfg` lists it, and what do battery and energy saver cost the launch
    thread? (H10, H12)

## 5. Start-up checklist for the server

What the server should do when it starts, in this order, and the experiment that would prove each item matters. An item
whose experiment shows no effect is dropped (E/AGENTS.md:103: "A trick without a measurement is not kept").

| # | At start-up | How | Why (section 2) | Experiment that proves it matters |
| --- | --- | --- | --- | --- |
| 1 | Keep the system and the display awake before the first kernel runs, until exit | `SetThreadExecutionState(ES_CONTINUOUS \| ES_SYSTEM_REQUIRED \| ES_DISPLAY_REQUIRED)` on a thread that lives as long as the server, or a power request with a reason text | five bug checks 0x19C, four of them 97 to 110 s after a logged standby entry (2.12) | H13 step 3; and the plain check that the idle timers no longer fire on battery (display stays on past 180 s) |
| 2 | Register for display-off, display-on, lid, suspend and resume notices; after a display-off or suspend notice start no GPU work and let the running pass end; start again only after the display-on notice | `RegisterPowerSettingNotification` or `PowerSettingRegisterNotification` for `GUID_CONSOLE_DISPLAY_STATE` and `GUID_LIDSWITCH_STATE_CHANGE`; `PowerRegisterSuspendResumeNotification` | item 1 cannot stop the lid, the power button (sleep on AC, hibernate on battery) or battery after 5 minutes; the bug check is about turning the display back on (2.12) | H13 steps 1 to 3: milliseconds of warning, bug checks in ten lid closes |
| 3 | Say so when on battery or in energy saver | `GetSystemPowerStatus`, notice `GUID_ACDC_POWER_SOURCE` | requests end after 5 minutes on battery; QoS rules for battery (2.10, 2.12) | H12: GB/s and kernel time on battery against AC |
| 4 | Opt the process out of power throttling and keep timer requests honoured | `SetProcessInformation(ProcessPowerThrottling)`, ControlMask = `EXECUTION_SPEED \| IGNORE_TIMER_RESOLUTION`, StateMask = 0 | a process without a visible window is classed by heuristics, down to efficient cores on battery (2.10) | H10: round-trip percentiles and processors used, with and without, window hidden |
| 5 | Put the launch-and-wait thread on one X925 core by CPU set, other threads elsewhere | `GetSystemCpuSetInformation` at start for the IDs and EfficiencyClass; `SetThreadSelectedCpuSets` with the set of processor 19 (ID 275 today) as first candidate; loader and network threads on the other sets | X925 is 1.9 times an A725 [M4]; CPU sets are the soft form of affinity (2.8) | H9: percentiles on the sets of processors 19, 9 and 0 and unassigned, idle and under CPU load |
| 6 | Raise only that thread, and not past base priority 11 | `SetThreadPriority(THREAD_PRIORITY_HIGHEST)` in a Normal-class process, which gives base priority 10 [MS-sched] | above 11 a spinning thread "interferes with the normal operation of the operating system" (2.10) | H9: the same runs at normal and raised priority beside 20 busy threads |
| 7 | Never sleep in the launch loop; no timer-resolution request | spin on the mapped word with a bounded count, then fall back to a driver query; a high-resolution waitable timer only outside the loop | the timer ticks every 15.6 ms [M1] | H5 and H6: wake-up latency of each way of waiting |
| 8 | Log what the runtime is, and stop if it is not what was measured | `cudaDriverGetVersion`, `cudaRuntimeGetVersion`, `cudaGetDeviceCount`, the attributes of H0, `cudaMemGetInfo` | the runtime comes with the display driver and can change under the binary (2.1) | H0; rerun the probe after every driver update and compare the three headline numbers of E/AGENTS.md:64-66 |
| 9 | Set the waiting policy before the context exists | `cudaSetDeviceFlags` with the flag H5 picks (first candidate: `cudaDeviceScheduleSpin`) | Auto is a heuristic with a special case for system-on-chip devices (2.7) | H5: 99th percentile and CPU time per flag |
| 10 | Allocate all device memory once, weights first, and check where it landed; load every kernel before the memory is filled, or keep headroom for it | `cudaMalloc` for the weights before any other allocation; then read the process's `Dedicated Usage` and `Shared Usage` counters and refuse to serve (or warn loudly) if weights spilled into shared memory | 272 against 242 GB/s; CUDA does not report the segment; while Basalt runs only 2.1 to 7.6 GiB of the carve-out are free; a kernel that loads late needs memory then (2.2, 2.3, 2.6) | H1: GB/s per block against the counters |
| 11 | Use pinned mapped memory only for small host-GPU mailboxes; no managed memory, no write-combined flag; a mailbox word is one naturally aligned 4- or 8-byte word written by a plain store, never by a device-side atomic | `cudaHostAlloc(Mapped \| Portable)` for the doorbell word, token ids, results | managed 95 GB/s and launch-time migration; pinned memory may be uncached by the GPU; rules for a word both sides use (2.3) | H2: the 256 KiB and 8 MiB repeated-read patterns in pinned against device memory; H3 |
| 12 | Load with 16 unbuffered reads in flight, 4 MiB blocks, offsets and sizes multiples of 4,096, into touched pinned blocks, copied on to device memory; wake the disk first | `CreateFileW(FILE_FLAG_NO_BUFFERING \| FILE_FLAG_OVERLAPPED)`, a completion port, `cudaMemcpyAsync` | 10 to 14 GB/s that way, 3 to 8 GB/s one request at a time, slower into untouched pages [M14] | H4: GB/s end to end against `readbench` in the same minute; seconds until the weights are ready |
| 13 | Build every graph at start, one executable graph per request that may run at once, upload each, run each once; a graph with conditional or device-updatable nodes is built from scratch once per slot, because it can be instantiated only once | `cudaGraphInstantiateWithParams` with the Upload flag or `cudaGraphUpload`; a warm-up launch, or one of the ways of H14 | 18 us per launch against under 1 us per node; lazy loading makes first launches slow; one launch of a graph at a time (2.6) | H14: first-request milliseconds each way; H7 for the update price list |
| 14 | After each launch make the driver submit, then wait on the word | one `cudaStreamQuery` after `cudaGraphLaunch`, if H6 confirms the need | Basalt's finding about batched submission (2.7) | H6: time to first kernel with and without the query, count of time-outs |
| 15 | Try for large pages, use them only where measured | enable `SeLockMemoryPrivilege` with `AdjustTokenPrivileges`; if it fails, log it and go on | privilege missing today [M13]; gain unknown (2.4) | H2 case (e): streaming and random-read GB/s of registered large-page memory |
| 16 | Keep every kernel and every graph pass far below two seconds; set no registry value | design rule, not a call | TDR default is 2 s and the keys are not for applications; the driver declares compute preemption only between dispatches (2.11) | none while Basalt runs: a timeout resets the GPU for every process; ask before testing |
| 17 | Write the conditions into the log: AC or battery, GPU clock, carve-out size, free share, display mode | `GetSystemPowerStatus`; the counters of item 10; `nvidia-smi --query-gpu=clocks.current.graphics` from a tool, not from the server | numbers are only comparable under equal conditions (2.2, 2.11, 2.12) | H11 and H12 give the size of each effect |

What is deliberately not on the list: changing the power plan, the GPU share, TDR values or driver settings. The server
changes nothing outside its own process; those belong to the user.

## Verification (fact check)

Done on 2026-12-07 by a second engineer who did not write this note. Everything was read-only: no GPU program was run,
no server was stopped or started, nothing was installed. The only programs built were two CPU-only compile tests in the
scratch folder. Four public pages were downloaded (N-blog, MS-preempt and its graphics twin, MS-1c8). Evidence that is
new in this pass is marked [V1] to [V6]; `V/` is `<ref>/scratch/15-platform-verify/`.

| Mark | What was done | Output |
| --- | --- | --- |
| V1 | `powercfg` queries of the active plan and of the overlay that is active on AC, AC and DC values of all 182 settings, button and lid actions | `V/power-overlay.out.txt`, `V/power-acdc.out.txt` |
| V2 | System log: events 1001 (bug checks), Kernel-General 12 (boots), Kernel-Power 506 and 507 (standby entry and exit), set side by side | `V/standby-crash.out.txt` |
| V3 | GPU memory counters of Windows per adapter and per process, `nvidia-smi` memory, the NVMe drive's PCIe link (all read-only queries) | `V/gpu-memory-and-link.out.txt` |
| V4 | The Arm ID registers of all 20 processors from the registry | `V/idregs.out.txt` |
| V5 | Compile tests: SVE and NEON headers with `cl` and `clang-cl`, the `cl /?` feature list (CPU only) | `V/sve/build_sve.out.txt`, `V/sve/build_neon2.out.txt`, `V/sve/run.out.txt` |
| V6 | Every double-quoted passage of this file searched in the local copies of the cited sources (`V/quotes4.py`) | `V/quotes4.out.txt` |

### What was checked

- **Quotations.** Before the edits the file held 157 quoted passages; 129 were found word for word in the cited sources
  by the script, the other 28 were checked by hand (quotes of this machine's own output, of the task brief, of Basalt's
  log and files, and names in quotes). After the edits: 202 passages, 163 found by the script
  (`V/quotes4.after.out.txt`), 39 checked by hand; among those are quotes from CUDA header comments, which the script's
  tag filter drops, and quotes of the earlier wording of this note.
- **Citations by file and line.** Every `CU/`, `B/`, `E/`, `SDK/`, `LX-cpu` and `LOG:` citation was opened and the line
  read. Where the line did not say what the note claimed, the note was changed (below).
- **Measurements.** Repeated or re-read from their raw output: M1, M2, M3 (again as V4), M4, M5 (again as V5), M6, the
  file of M7, M8, M9 (again as V3), the cited lines of M10, M12 (again as V1), M13, the output files of M14, M15 and M16
  (again as V2). Not repeated: M11, M17, and the disk benchmark runs of M14 themselves.
- **Experiments.** Each of H0 to H18 was asked one question: can its result come out in a way that decides nothing?
  Where yes, it was tightened (below).

### What was changed, with the evidence

1. The power button on battery hibernates, it does not sleep, and the plan differs between AC and battery in 39 of 182
   settings; on AC an overlay ("Max Performance Overlay") changes the processor settings again. The note had one set of
   values for both. Table and text in 2.12, checklist row 2, H12, H13 [V1].
2. "CUDA-pinned through host VMM" in Basalt's log was read as `cudaHostRegister`. It is a different kind of memory: host
   memory made with the virtual memory API (B/src/core/vmm.cpp:91-155, B/include/basalt/core/memory.hpp:149-153). Basalt
   registers nothing on this machine (LOG:17149 "registration 0.0 s"), so there is no evidence that registration works
   here, and the kind of memory Basalt really uses was missing from the note and from the probe. New bullets in 2.3, new
   cases (g) and (h) in H2, open questions 2 and 14.
3. Graphs: a graph with conditional nodes or device-updatable nodes cannot be a device-launched graph, and can be
   instantiated only once; the note proposed all three together in one experiment and one executable graph per request
   from the same graph. 2.6 rewritten, H8 split into three graphs, checklist row 13 (the header lines and [N-graphs]
   passages are cited in 2.6).
4. H0 claimed that `cudaGetDeviceFlags` shows what the Auto wait policy resolves to. The header says it returns the
   flags that were set (CU/cuda_runtime_api.h:1800-1838). H5 now measures it by the CPU time of the waiting thread. H0
   also listed the runtime and driver versions as open; the probe prints them (E/probe/probe.cu:107-109, 117-118).
5. The note had Basalt say that the driver holds queued work under Windows: the cited lines
   (B/include/basalt/core/graph.hpp:8-12) name
   no operating system, and the probe's 18 against 17 us cannot tell. 2.7 says so; H6 got cases and a histogram that can
   tell a timer from a batch limit.
6. The standby crash: the note said each bug check followed a standby entry under GPU load. Four of five follow a logged
   entry by 97 to 110 s, one has none for 11 hours before it; the earlier analysis covers two of them; the bug check is
   raised on the way back to a lit display; the 0x1C8 record is a held power button [MS-1c8]; seven standby entries
   since the last crash passed without one [V2]. Also: `SetThreadExecutionState` does not hold back the lid, the sleep
   button or the power button. 2.12, H13, open question 8, checklist rows 1 and 2.
7. "This SSD reads about 4.4 GB/s" is not a property of the SSD: it is the rate of Basalt's loader (19.14 GiB onto the
   GPU in 4.5 s, LOG:17147). H4's baseline was "13 s for 17.55 GiB" (LOG:17150); those 13 s are counted from the start
   of the load and include the 19.14 GiB that went to the GPU first, so they are no rate for the 17.55 GiB. The drive's
   link is PCIe generation 5 with 4 lanes [V3]. 2.5, H4, open question 11.
8. The free part of the GPU's own share while Basalt runs was given as a fixed "about 7 GiB". Two samples gave 7.6 and
   2.1 GiB [V3]. 2.2, the intro of section 3, H1 and H2 (1 GiB blocks, counters printed, a "no result" outcome),
   checklist row 10. Also new in 2.2: `cudaMemGetInfo` does not count everything.
9. Managed memory at 95 GB/s was explained by the two-device fall-back to mapped host memory. That memory reads at 242
   GB/s in the same probe, so the explanation is not enough; H3 now tests a second candidate. Whether CUDA sees two
   devices is still open, and Basalt's log cannot tell because it narrows `CUDA_VISIBLE_DEVICES` (2.1).
10. Smaller corrections. Core speeds: 18 cores copy at 21.2 to 26.5 GB/s, not 19, and the second cluster is about 13%
    ahead (2.8). The 9400 MHz memory clock is in the NPU's row of the `nvidia-smi` output, not the GPU's (2.1).
    `clang-cl` is on PATH only after `vcvarsarm64.bat`, and a program that includes MSVC's `<arm64_neon.h>` compiles
    with it but does not link; SVE code fails with `cl` at every `/arch` tried [V5] (2.9). Two UNVERIFIED marks were
    resolved: the lock pages policy text [MS-lockpol] and the meaning of registry value CP 4000 (SDK/winnt.h:6183-6188,
    [V4]). The version that brought conditional nodes now has a source [N-blog]. The compute preemption granularity of
    this driver comes from `dxdiag` and [MS-preempt] (2.11). The first launch of a kernel and lazy loading got their own
    bullet with Basalt's rule (2.6). The search statement about [N-async] was corrected.

### What was tightened in the experiments

- **H0** prints the device count, 16 attributes and the three virtual-memory attributes, and no longer promises the wait
  policy.
- **H1** starts from the measured free part, waits for the counters, compares only blocks that the counters put in
  different segments, and has a "no result" outcome.
- **H2** has one process per case, return codes, the two memory kinds that were missing, and a 256 KiB pattern that
  separates caching from page size (the 8 MiB pattern alone mixes both).
- **H3** tests two candidates instead of assuming one. **H4** checks the loaded bytes and has the right baseline.
- **H5** measures the wake-up with a second thread and the CPU share of the waiting thread. **H6** forbids every CUDA
  call on every thread during the wait and adds the batch and next-launch cases. **H7** adds `cudaGraphExecUpdate` and
  splits the host time.
- **H9** reads CPU set IDs at run time. **H10** and **H12** carry a fixed scalar loop that separates clock and core
  class from scheduling. **H13** logs display-on and resume too, covers the power button on AC and on battery, and says
  when the gate cannot help. **H14** compares four ways and counts GPU memory. **H16** and **H18** got one addition
  each.

### What stays unverified

- **Everything CUDA does on this machine beyond the probe's four headline numbers.** H0 to H18 were not run. The
  checklist of section 5 is a plan, not a result.
- **From memory or one source only:** the 256-bit memory bus behind the bandwidth ceiling; what the BitLocker status
  value means and whether decryption runs on the CPU; whether a granted `SeLockMemoryPrivilege` is present in a process
  that is not elevated; whether `clang-cl` objects can be mixed with `/GL` objects; that WDDM drivers batch submissions
  (forum memory); the "CUDA sysmem fallback" setting; the field layout of the Arm ID registers, the scale of the energy
  preference value and the PCIe rate per lane.
- **Not decided by the logs:** that the standby timeout on AC caused the crashes; whether Windows applies the overlay as
  `powercfg` lists it; whether CUDA counts the NPU.
- **About Basalt:** whether the server running here uses conditional graph nodes. It runs a DFlash2 draft model; the
  conditional variant that was read is in another drafter.
