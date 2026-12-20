# lab/memory

**Question.** Where do ~24 GiB of weights and a ~20 GiB lookup table live, and how fast can the GPU read them?

**Answer.**
1. Weights go into `cudaMalloc` inside the 32 GiB carve-out (~29.7 GiB usable with the display running): 280 GB/s streaming.
   What does not fit: `cudaHostAlloc(Mapped)` (240-250 GB/s) or `cudaMalloc` past the carve-out, which spills into Windows RAM at 243-260 GB/s.
2. Random 128-byte gathers need large GPU pages. Only carve-out memory has them: 16 rows in 0.5 us, up to 200 GB/s of rows.
   All host-side memory, and spilled `cudaMalloc` too, slows to 0.5-2 GB/s of rows above ~256 MiB of table (16 rows take 2.3-3.3 us).
3. Device and host memory share one ~257 GB/s limit. Reading both at once does not add up. Managed memory and `cudaHostRegister`/host-VMM memory are out.

Build and run (each mode is one process, well under a minute, through `tools\gpu.ps1`):

```
build.cmd lab-memgraph lab/memory
pwsh -File tools\gpu.ps1 build\lab-memgraph\bin\lab_memory.exe info
pwsh -File tools\gpu.ps1 build\lab-memgraph\bin\lab_memory.exe limit <kind> <cap GiB> <piece GiB>
pwsh -File tools\gpu.ps1 build\lab-memgraph\bin\lab_memory.exe streams <kind>
pwsh -File tools\gpu.ps1 build\lab-memgraph\bin\lab_memory.exe gather <kind> <table GiB> [filler GiB]
pwsh -File tools\gpu.ps1 build\lab-memgraph\bin\lab_memory.exe both <GiB> host
```

Kinds:

- `dev`: `cudaMalloc`
- `vmmdev`: `cuMemCreate` with a device location
- `host`: `cudaHostAlloc(Mapped|Portable)`
- `hostwc`: `host` plus `WriteCombined`
- `reg`: `VirtualAlloc` plus `cudaHostRegister(Mapped|Portable)`
- `regro`: `reg` plus `ReadOnly`
- `reglarge`: `reg` with `MEM_LARGE_PAGES`
- `vmmhost`: `cuMemCreate` at the host NUMA node, the way Basalt keeps its experts
- `managed`: `cudaMallocManaged`

Measured on 2026-12-07, GPU otherwise idle, Basalt not running, Windows RAM about 75 GiB free.
From about 23:24 on, other jobs loaded the CPU at up to 100% (the gather runs and `both`). The GPU-side numbers did not move (the raw ceiling stayed at 278-284 GB/s). The host-timed "launched + waited alone" column of section 4 is inflated by that load.
Every run printed the raw read ceiling of a 1 GiB `cudaMalloc` buffer: 278-284 GB/s best.
GB/s is 1e9 bytes per second.

## Machine facts (`info`)

- CUDA sees 1 device. The NPU is not a CUDA device.
- 48 SMs, 1,536 threads per SM, L2 24 MiB (persisting window up to 18 MiB).
- integrated = 1, canMapHost = 1, hostRegister = 1, hostRegisterReadOnly = 1, pageableMemoryAccess = 0, concurrentManagedAccess = 0.
- Host NUMA id 0. VMM, host-NUMA VMM and host VMM are all supported.
- `cudaDevAttrGlobalMemoryBusWidth` reports 0, so CUDA gives no bandwidth ceiling. `cudaDevAttrMemoryClockRate` reports 1,048,576 kHz.
- `SeLockMemoryPrivilege` cannot be enabled, so `reglarge` is skipped.
- `cudaMemGetInfo` reports 106.6 GiB free of 106.8 GiB.

## 1. How much `cudaMalloc` gives, and where it lands (`limit dev 56 2`)

The run allocated 2 GiB pieces and wrote each with `cudaMemset`. After every piece it printed Windows' per-process counters, `\GPU Process Memory(pid_*)\Dedicated Usage` (the carve-out) and `Shared Usage` (borrowed RAM).

| pieces | where (counters) | alloc per piece | first write per 2 GiB | read GB/s per piece (best of 5) |
|---|---|---|---|---|
| 0-13 (0-28 GiB) | dedicated, up to 28.1 GiB | 2.5-5 ms | 50-70 ms | 279-283 |
| 14 (28-30 GiB) | dedicated stops at 29.70 GiB, 0.5 GiB shared | 3 ms | 153 ms | 263.5 |
| 15-21 (30-44 GiB) | shared, +2 GiB each | 2.5-5 ms | 320-450 ms | 250-260 |
| 22-27 (44-56 GiB) | shared, +2 GiB each | 3-6 ms | 2,280-3,790 ms | 242-248 |
| all 56 GiB back to back | 29.75 dedicated + 26.5 shared | | | 265.2 best, 253.3 median |

- `cudaMalloc` did not fail up to the 56 GiB cap. Past the carve-out it silently takes Windows RAM. Neither the return code nor `cudaMemGetInfo` says so; only the Windows counters do.
- I stopped at 56 GiB to leave Windows about 45 GiB. The real limit is not measured. `cudaMemGetInfo` promises 106.8 GiB.
- Freeing the 56 GiB took 10.4 s. A 20 GiB table in the carve-out once took 2.8 s to free and once 21.9 s. 28 GiB in the carve-out plus 6 GiB spilled took 43 s.
- `vmmdev` (`cuMemCreate` on the device): 281.4 GB/s per piece, 281.2 GB/s over 4 GiB. It is the same as `cudaMalloc`.

## 2. Every kind at 2 GiB and at 22 GiB (`limit <kind> 22 2`)

| kind | per 2 GiB piece (min / median / max of best-of-5) | whole set back to back | alloc per 2 GiB | segment |
|---|---|---|---|---|
| dev, in the carve-out | 279 / 282 / 283 | 22 GiB inside the 56 GiB run, all pieces 279-283 | 3-5 ms | dedicated |
| dev, spilled | 242 / 253 / 263 | (see 1.) | 3-6 ms | shared |
| vmmdev | 281 / 281 / 281 | 4 GiB: 281.2 | | dedicated |
| host (`cudaHostAlloc` Mapped) | 215 / 245 / 250 | 22 GiB: **239.5** best, 239.4 median | 250-800 ms | shared |
| hostwc | 252 / 252 / 252 | 4 GiB: 246.0 | | shared |
| reg (`cudaHostRegister`) | 156 / 160 / 162 | 22 GiB: 157.6 best, 152.2 median | 150-650 ms | shared |
| regro (+ReadOnly) | 159 / 159 / 159 | 4 GiB: 159.1 | | shared |
| vmmhost (`cuMemCreate` host NUMA) | 151 / 161 / 163 | 22 GiB: 160.9 best, 159.3 median | slow: 4 GiB took 5.7 s | shared |
| managed, 2 GiB in total | 84.5 best, 74.9 median | | | shared |
| managed, 22 GiB in total | 5.1 / 5.6 / 8.5 | 46.1 best, 41.1 median | | shared |
| reglarge | skipped: no `SeLockMemoryPrivilege` | | | |

- Registered memory (`reg`, `regro`) and Basalt's host-VMM memory (`vmmhost`) stream at about 160 GB/s, 35% below `cudaHostAlloc` memory. All three sit in the same shared segment, so they differ in how they are mapped, not in where they are.
- Managed memory costs more the more of it exists. A kernel over one 2 GiB piece read at 5.6 GB/s while 22 GiB of managed memory existed. The driver evidently handles all managed memory around every launch.
- Freeing the 22 GiB of managed memory did not finish within the 75 s limit of `gpu.ps1`, which stopped the program. Never use managed memory.
- `WriteCombined` neither helps nor hurts the GPU's reads (252 against 245 GB/s, inside the spread).

## 3. The decode pattern: one kernel per weight matrix (`streams dev`, `streams host`)

The pool is 2 GiB, cut into K buffers of S MB, one kernel per buffer, each buffer read once. Every launch shape from 24x256 to 768x512 was tried, and the table shows the best one per size. All kernels run either in one captured graph or as plain stream launches.

| S | K | dev, graph | dev, stream launches | host, graph | host, stream launches | cost per kernel vs one big read (dev graph) |
|---|---|---|---|---|---|---|
| one 2 GiB kernel | 1 | 281.8 | | 235.4 | | |
| 0.5 MB | 4096 | 165.2 (24x512) | 18.5 | 112.0 (24x256) | 17.5 | +1.31 us |
| 1 MB | 2048 | 202.5 (48x512) | 66.1 | 157.9 (96x256) | 72.2 | +1.46 us |
| 2 MB | 1024 | 242.4 (192x256) | 117.2 | 210.6 (192x256) | 105.5 | +1.20 us |
| 4 MB | 512 | 272.6 (192x512) | 187.0 | 236.2 (192x256) | 197.0 | +0.49 us |
| 8 MB | 256 | 283.3 (384x512) | 264.9 | 250.5 (768x256) | 236.4 | ~0 |
| 16 MB | 128 | 285.5 (384x512) | 275.9 | 256.5 (768x512) | 248.6 | ~0 |

- Inside a graph a small kernel loses about 1.2-1.5 us to its ramp-up and tail. Below 4 MB that is a large share: 0.5 MB reads at 59% of the peak.
  The engine should fuse small matrices or overlap neighbours (see `lab/graph`, programmatic dependent launch).
- Plain stream launches are much worse below 8 MB. The host cannot launch faster than about 18-28 us per kernel, and the medians are far worse than the best runs.
- Host memory wants more blocks in flight than device memory (768 against 384 blocks at 8-16 MB). That fits a longer latency.

## 4. Random gathers: 16 rows of 128 B per token (`gather <kind> <GiB> [filler]`)

Each batch is one kernel that copies `tokens x 16` random rows (8 threads per row) into a device buffer. One graph holds 500 such kernels, or fewer for big batches. The index window moves on every graph run, so no repetition finds its rows in L2.
"Gather adds" is the time per kernel minus that of the same kernel without the table read. The rows of the last launch are checked against the CPU's pattern, and every run was correct.

| table | 1 token (16 rows) | 16 tokens | 256 tokens | 1024 tokens | 8192 tokens | rows GB/s at best | 1 token launched + waited alone (median / p99) |
|---|---|---|---|---|---|---|---|
| dev 20 GiB, carve-out | **+0.48 us** | +0.61 us | +2.3 us | +6.8 us | +94 us | 203 (1024 tok) | 12.5 / 110 us |
| host 0.25 GiB | +0.49 us | +0.61 us | +2.6 us | +9.5 us | +91 us | 160 | 12.5 / 165 us |
| host 2 GiB | +2.33 us | +19 us | +288 us | +1,191 us | +9,138 us | 1.8 | 15.2 / 94 us |
| host 20 GiB | +3.28 us | +28 us | +429 us | +1,719 us | +16,526 us | 1.2 | 93 / 291 us |
| vmmhost 4 GiB | +2.79 us | +30 us | +388 us | +1,677 us | +12,446 us | 1.3 | 15.4 / 94 us |
| dev 6 GiB pushed out of the carve-out (28 GiB filler first; 1.7 GiB dedicated, 4.4 GiB shared) | +2.28 us | +18 us | +264 us | +1,054 us | +8,378 us | 2.0 | 12.2 / 84 us |

- The cliff lies between a 256 MiB and a 2 GiB table, whatever the memory kind, and only shared-segment memory falls off it. A 20 GiB table in the carve-out stays fast.
  This looks like the GPU's TLB reach. The shared segment is evidently mapped with small (4 KiB) pages, so a random row costs a page walk, and the walks are nearly serial: about 100 ns per row, 9-10 M rows/s whatever the batch size.
  Whether large pages would fix it could not be tested (no privilege).
- Even in the shared segment, 16 rows per token cost about 3 us per batch, and the throughput is about 590,000 tokens per second. That is small next to a ~18 ms decode pass and next to prefill at ~6,500 tokens per second. A table in host memory is acceptable if the 16 rows per token are the whole gather.

## 5. Device and host memory read at the same time (`both 4 host`)

| case | GB/s |
|---|---|
| dev 4 GiB alone | 281.7 |
| host 4 GiB alone | 241.3 |
| both, two streams, full grid each | 257.2 |
| both, two streams, half grid each | 255.5 |
| both, one kernel, 50 / 53 / 56% of blocks on dev | 256.9 / 256.2 / 256.5 |

Both kinds share one limit. 8.6 GB took 33.4 ms, the sum of the two alone (15.2 + 17.8 ms), so the bandwidths do not add. There is one memory bus, and placing weights on both sides gains nothing.

## Recommended placement

- **Weights (~24 GiB) in `cudaMalloc`, allocated first** so that they land in the carve-out: 280 GB/s.
  After them about 5.7 GiB of carve-out is left for the KV cache and activations. Check the Dedicated/Shared counters at start-up, because `cudaMalloc` never reports a spill.
  If the weights do not fit, the remainder reads at 240-260 GB/s either way. In the shared segment, `cudaHostAlloc(Mapped)` (CPU-writable, no upload copy) and spilled `cudaMalloc` are equivalent.
- **The 20 GiB table in `cudaHostAlloc(Mapped)`**, written directly by the loader.
  It costs about 3 us per 16-row batch instead of 0.5 us. Moving it into the carve-out would push 20 GiB of weights out, and those are read every token: about -10% bandwidth on 4.8 GiB per token is about 2 ms per token, against 3 us.
  If the table is hit far more often than 16 rows per token, revisit this: the cliff is 100 ns per row.
- **Never:** managed memory; `cudaHostRegister` or host-VMM memory for streamed data (160 GB/s); plain stream launches for kernels below 8 MB.

## Rejected attempts and mistakes

- The first gather version reused the same indices on every repetition. The small batches were then served from L2 (an apparent 0.15 us per batch).
  It also checked the output after a second graph had overwritten it, which made the check fail. The final version moves the index window per run and checks first.
- `gather dev 20 28` (a 20 GiB table pushed out of the carve-out) was stopped by `gpu.ps1` after 75 s. Spilled memory is slow to write and to free.
  It was replaced by a 6 GiB table behind a 28 GiB filler.
- `limit managed 22 2` was stopped after 75 s while freeing. Its numbers above come from before the stop.

## What could not be measured

- Large pages (`reglarge`): the process cannot enable `SeLockMemoryPrivilege`. Whether a large-page host table would avoid the gather cliff is open.
- The real `cudaMalloc` limit past 56 GiB. I did not push Windows below about 45 GiB of free RAM.
- Whether Windows moves carve-out memory out while we run (display off, memory pressure). I saw no movement in these short runs.
- Where exactly the TLB cliff lies between 256 MiB and 2 GiB. Only those two host table sizes were run.
- The memory bus width: CUDA reports 0.
