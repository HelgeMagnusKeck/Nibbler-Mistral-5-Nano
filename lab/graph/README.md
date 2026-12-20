# lab/graph

**Question.** What does one decode pass of ~400 small kernels cost in launch overhead, and how can that cost be brought near zero?

**Answer.**
1. Capture the pass in one CUDA graph and launch every kernel with programmatic dependent launch (PDL). Each kernel streams its weights first and waits (`griddepcontrol.wait`) only before it reads the previous kernel's result.
   The 400-kernel pass then runs at 285-287 GB/s, slightly faster than one big read kernel: the overhead is about 0 us per pass.
   A plain graph loses 0.8-0.9 us per kernel (about 350 us per pass, 5%). Plain stream launches lose 4.5-7.5 us per kernel, and the host needs 6-10 ms just to enqueue them.
2. Pass per-step values as data in device or mapped memory, not as node updates. Data costs 0 us. Updates cost 0.26-0.46 us per node plus a slower launch call (400 updates: 104-183 us + 23-64 us).
3. Wait with `cudaDeviceScheduleSpin` on a high-priority thread that spins on a word the last kernel writes to mapped memory. The host sees the end of the pass 0.1 us after the GPU wrote it.
   `BlockingSync` costs a median 155 us per pass (p99 670 us). At normal priority, other CPU load makes the tail ten times the pass time.
   Launches need no extra driver call to start. WHILE nodes work, but they save nothing over queued launches.

Build and run (each mode is one process, well under a minute, through `tools\gpu.ps1`):

```
build.cmd lab-memgraph lab/graph
pwsh -File tools\gpu.ps1 build\lab-memgraph\bin\lab_graph.exe sweep
pwsh -File tools\gpu.ps1 build\lab-memgraph\bin\lab_graph.exe params
pwsh -File tools\gpu.ps1 build\lab-memgraph\bin\lab_graph.exe wait <auto|spin|yield|block> [pdl] [hi]
pwsh -File tools\gpu.ps1 build\lab-memgraph\bin\lab_graph.exe cond
```

**The pass.** 400 kernels. Kernel k streams its own buffer of `(1 + k % 8)` MB (1,887 MB in all, in `cudaMalloc`, far past the 24 MiB L2) and XORs every word.
Then it folds the previous kernel's result (or a per-step value) into its own slot. The CPU computes the same 400 checksums, and every variant in every run matched, PDL included. So the dependency handling is proven, not assumed.
The ceiling is one raw-read kernel over the same 1,887 MB: best 6.706 ms, 281.4 GB/s.

Measured 2026-12-07/08. GPU otherwise idle, Basalt not running, `cudaMalloc` weights in the carve-out. For part of the time other jobs loaded the CPU heavily; this is noted where it matters.

## 1. Launch schemes (`sweep`, two runs; the second run is shown, the first agreed within 1%)

For each scheme the best of six launch shapes from 48x512 to 288x256 is shown. "Over ideal" is (pass - 6.706 ms) / 400.

| scheme | best shape | pass median | GB/s | over ideal per kernel | host time to enqueue or launch |
|---|---|---|---|---|---|
| stream launches | 48x512 | 9.068 ms | 208 | +5.9 us | 8,603 us (21.5 us per launch) |
| stream launches, PDL wait-first | 192x512 | 9.712 ms | 194 | +7.5 us | 9,541 us |
| stream launches, PDL overlap | 192x512 | 8.528 ms | 221 | +4.6 us | 6,169 us |
| graph | 144x512 | 7.081 ms | 266.6 | +0.94 us | 8.9 us |
| graph, PDL wait-first | 192x256 | 7.028 ms | 268.6 | +0.80 us | 9.2 us |
| **graph, PDL overlap** | 96x512 | **6.573 ms** | **287.2** | **-0.33 us** | 8.3 us |
| graph, 4 parallel chains of 100 | 144x512 | 6.577 ms | 287.0 | -0.32 us | 23.2 us |
| graph, 4 chains, PDL overlap | 144x512 | 6.570 ms | 287.3 | -0.34 us | 45.5 us |
| graph of 400 empty kernels | 48x256 | 0.173 ms | | 0.43 us per node | |
| graph of 400 empty kernels, PDL | 48x256 | 0.128 ms | | 0.32 us per node | |

Where the time goes, from `%globaltimer`: the first block's start and the last block's end of every kernel, graph at 192x256.

| scheme | span | kernel median | gap from the end of kernel k to the start of k+1 |
|---|---|---|---|
| graph | 7.128 ms | 18.8 us | median 0.54 us (p10 0.51, p90 0.58), 217 us per pass |
| graph, PDL wait-first | 7.122 ms | 18.9 us | median 0.29 us, 109 us per pass |
| graph, PDL overlap | 6.636 ms | 39.2 us (spans the wait) | -20.6 us: kernel k+1 starts reading 6-34 us before k ends |

- The loss in a plain graph is not the launch. It is the empty GPU between kernels (0.54 us) plus each kernel's ramp-up and tail, when only part of the SMs still have work.
  PDL wait-first only halves the gap. PDL overlap lets the next kernel's reads fill the tail, which is why it even beats one big kernel.
- Parallel branches give the same gain without PDL, but a decode pass is mostly a chain. PDL overlap needs no independent work.
- Plain stream launches are host-bound: 15-24 us per launch on this CPU. The GPU starves.
- Rule for the engine's kernels: issue `griddepcontrol.launch_dependents` at the start. Load weights, scales and everything that does not depend on the previous kernel before `griddepcontrol.wait`. Touch the previous kernel's output only after it.
  Leave room for the next kernel's blocks: 96x512 to 192x512 on 48 SMs with 1,536 threads per SM.

## 2. Per-step values (`params`, graph 192x256, 60 launches per row, launch then `cudaStreamSynchronize`)

| how the values change | host time for the changes | launch call | launch until synced |
|---|---|---|---|
| no change | 0 | 24.1 us | 7,463 us |
| `cudaGraphExecKernelNodeSetParams`, 1 node | 1.3 us | 13.7 us | 7,528 us |
| same, 10 nodes | 9.6 us (0.96 each) | 28.5 us | 7,376 us |
| same, 100 nodes | 51.7 us (0.52 each) | 49.8 us | 7,403 us |
| same, 400 nodes | 182.7 us (0.46 each) | 64.4 us | 7,342 us |
| `cudaGraphExecNodeSetParams`, 1 node | 2.6 us | 13.0 us | 7,509 us |
| same, 400 nodes | 104.0 us (0.26 each) | 22.9 us | 7,465 us |
| re-capture all 400 + `cudaGraphExecUpdate` | capture 160.7 us + update 60.1 us | | |
| 400 values in pinned memory, a copy node moves them to a device buffer | 0 (CPU writes 400 words) | 16.3 us | 7,201 us; GPU pass 7.123 ms |
| 400 values in pinned memory, kernels read them through the mapped pointer | 0 | 10.3 us | 7,269 us; GPU pass 7.164 ms |
| reference: no per-step values | | | GPU pass 7.235 ms |

Node updates make the next launch call slower too: 400 updates turn a 10-24 us launch into 23-64 us. Values as data cost nothing measurable on the GPU (within the 1% run-to-run noise) and nothing on the host. All checksums matched the values sent.

## 3. Waiting for the pass (`wait <flag> [pdl] [hi]`)

Each graph ends with a one-thread kernel that writes a sequence number into mapped pinned memory. A watcher thread on another X925 core spins on that word and notes when it changes. "GPU end -> host knows" is the time from that note to the return of the wait.
The main thread runs on core 19 and the watcher on core 18. `hi` means `HIGH_PRIORITY_CLASS` and `THREAD_PRIORITY_HIGHEST`.
Runs: 1,000 for `cudaStreamSynchronize`, 250 for each other method on the pass, 1,000 each on the empty graph.

### The 400-kernel pass

The first table is with `hi` and the CPU nearly idle (4-9% load).

| flag, method | launch call | launch -> host knows: median / mean / p99 / max | GPU end -> host knows: median / p99 | CPU of the waiting thread |
|---|---|---|---|---|
| spin hi, `cudaStreamSynchronize` | 7.8 us | 7,105 / 7,174 / 7,932 / 8,115 us | 3.1 / 4.7 us | 100% |
| spin hi, `cudaEventSynchronize` | 9.3 us | 7,369 / 7,426 / 8,135 / 8,245 | 1.9 / 4.0 | 100% |
| spin hi, `cudaStreamQuery` poll | 8.3 us | 7,110 / 7,153 / 7,921 / 8,045 | 2.0 / 2.9 | 100% |
| spin hi, spin on word (+1 `cudaStreamQuery` after launch) | 8.1 us | 7,097 / 7,129 / 7,888 / 7,939 | **0.0 / 0.1** | 100% |
| spin hi, spin on word, no CUDA call at all | 8.2 us | 7,165 / 7,205 / 8,033 / 8,365 | 0.0 / 0.1 | 100% |
| spin hi PDL, `cudaStreamQuery` poll | 10.7 us | **6,500 / 6,501 / 6,524 / 6,536** | 2.0 / 2.9 | 100% |
| spin hi PDL, spin on word (+1 query) | 11.7 us | 6,499 / 6,500 / 6,540 / 6,555 | 0.0 / 0.1 | 100% |
| block hi, `cudaStreamSynchronize` | 14.6 us | 7,315 / 7,376 / 8,405 / 11,344 | **155 / 669** | 1% |
| block hi, any polling method | 8 us | 7,126-7,162 median | 0.0-1.9 / 0.1-2.9 | 100% |
| yield hi, `cudaStreamSynchronize` | 9.7 us | 7,150 / 7,296 / 9,569 / 14,263 | 3.6 / 2,328 | 81% |
| yield hi, `cudaEventSynchronize` | 14.9 us | 7,221 / 7,530 / 11,590 / 12,820 | 2.6 / 4,407 | 73% |

The second table is at normal priority while other jobs loaded the CPU (75-100% load).

| flag, method | launch -> host knows: median / mean / p99 / max | GPU end -> host knows: median / p99 |
|---|---|---|
| auto, `cudaStreamSynchronize` | 7,398 / **22,435** / 89,215 / 113,298 us | 2.9 / 71,092 us |
| auto, spin on word, no CUDA call | 7,158 / 7,207 / 7,962 / 8,255 | 0.0 / 9.3 |
| spin (no hi), `cudaStreamSynchronize` (load from the first test session) | 7,316 / - / 43,205 / 70,642 | 3.0 / 32,791 |
| block (no hi), `cudaStreamSynchronize` | 22,622 median / - / 73,659 / 99,313 | 10,271 / 62,452 |

- GPU jitter of the pass itself (events around the graph, 1,000 runs): median 7.10-7.23 ms, p99 7.92-8.38 ms, so p99 - median = 0.8-1.15 ms. In the 250-run PDL rows after it the spread is only about 40 us. Most of the spread therefore sits in the first runs.
  This is consistent with clocks still rising, but it is not proven.
- The host round trip between passes, measured as 100 passes launched and waited one by one against 100 queued back to back: spin hi -58 us and +16 us (PDL), i.e. nothing. block hi +205 us. yield hi +245 us.
  Auto at normal priority under load: +5.7 ms the first time and -44 us the second. The tail is load, not CUDA.
- **Submission (H6 of `docs/spec/15-platform.md`).** "Spin on word, no CUDA call" never timed out: 0 of 6,000+ runs, in every flag. The driver starts a graph launch without a later driver call. Basalt's claim that queued work waits for the next call does not hold for `cudaGraphLaunch` here.
- `Auto` behaves like `Spin` here: the waiting thread is at 96-100% CPU when the CPU is free.
- The CPU percentages for the empty graph (0-300%) are meaningless. `GetThreadTimes` counts in 15.6 ms ticks, so only the 7 ms pass rows carry information.

### The empty graph (one empty kernel + the done kernel): launch floor

| flag, method | launch call | launch -> host knows: median / mean / p99 |
|---|---|---|
| spin hi, `cudaStreamSynchronize` | 4.2 us | 8.8 / 16.3 / 97 us |
| spin hi, spin on word | 5.1 us | **7.7 / 12.2 / 74 us** |
| block hi, `cudaStreamSynchronize` | 5.7 us | 14.9 / 31.9 / 143 us |
| block hi, spin on word | 5.3 us | 7.9 / 10.5 / 89 us |
| auto (CPU loaded), spin on word | 6.1 us | 8.6 / - / 100 us |

A full host round trip (launch, run two tiny kernels, notice the end) costs 7.7-9 us at the median and 75-100 us at p99. That bounds a loop that goes back to the host for every token.

## 4. Conditional WHILE node (`cond`)

The handle uses `cudaGraphCondAssignDefault` with the value 1. The body is captured with `cudaStreamBeginCaptureToGraph`, and a counter kernel clears the condition when the count reaches zero.
"Rounds counted" is a second counter the body increments. It was right in every case, and the pass checksums matched.

| loop | per iteration (GPU events) | the same body as an ordinary graph, launched N times back to back |
|---|---|---|
| WHILE x1, body = empty kernel + counter | 46.7 us | |
| WHILE x10 | 7.2 us | |
| WHILE x50 | 4.4 us | |
| WHILE x1000 | **3.8 us** | (graph node: 0.43 us) |
| WHILE x1, body = the pass | 7,176 us | 7,129 us |
| WHILE x10, the pass | 7,266 us | 7,251 us |
| WHILE x50, the pass | 7,118 us | 7,303 us |
| WHILE x1, the pass with PDL overlap | 7,077 us | 6,734 us |
| WHILE x10, PDL | 6,709 us | 6,578 us |
| WHILE x50, PDL | 6,521 us | 6,565 us |

- WHILE nodes work on this driver, PDL edges inside the body included.
- A graph with a WHILE node pays about 40 us once per launch, and each iteration costs about 1.7 us more than two plain nodes (3.8 against about 0.9 us).
- For a 7 ms pass the loop neither gains nor loses against queuing launches. It is worth using only where the GPU must decide whether to run another round (for example, accepting draft tokens without a host round trip). It does not make passes faster.

## Recommended launch scheme

- One graph per pass, captured at start and uploaded (`cudaGraphUpload`). Every kernel after the first is launched with `cudaLaunchAttributeProgrammaticStreamSerialization`.
  Kernels follow the overlap rule: trigger dependents first, stream independent data, `griddepcontrol.wait` before reading the previous result.
  Measured: 6.57 ms for 1,887 MB (287 GB/s), against 6.71 ms for one raw kernel. **The launch overhead is about 0 us per pass** (plain graph: +376 us; stream launches: +1.8-3.0 ms plus 6-10 ms of host time).
- Per-step inputs (token ids, positions, lengths) go into a small mapped-pinned or device buffer that kernels read. Never node updates.
- `cudaSetDeviceFlags(cudaDeviceScheduleSpin)` before the context exists. The token-loop thread runs at high priority on an X925 core.
  It launches (8-12 us host call) and then spins on a done word in mapped memory (end -> host 0.1 us). No extra flush is needed. The next pass is queued whenever its inputs are already known on the GPU.
- Cost per pass on the host side: about 10 us launch plus 0.1 us notice. Per token with a host round trip: about 8 us median, about 80 us p99.

## Rejected attempts and mistakes

- The first `wait` runs at normal priority coincided with other jobs loading every core. Mean latency was 22 ms for a 7 ms pass, and up to 90 ms at p99. The `hi` option was added; with it, and with the CPU free, the tails disappeared.
  A server must not run its loop thread at normal priority.
- `cudaLaunchKernelEx` (the C++ template) does not compile for kernels without arguments (CUDA 13.5 header error). `cudaLaunchKernelExC` is used for the empty kernels.
- The first sweep compared against the median of the raw kernel, which swung between 6.7 and 7.1 ms. The ideal is now the best raw time.
- In one `auto` row the "GPU end -> host knows" maximum printed 1e11 us. The watcher had not noted that run within its 100 ms grace, so the value is an artifact of the measurement, not a latency.

## What could not be measured or stays open

- Device-side graph launch (tail launch) and device-updatable kernel nodes were not tried.
- The thread priority at which `Auto`/`Spin` stop hurting other work was not looked at. A spinning thread costs one X925 core.
- Cause of the ~1 ms p99 GPU jitter of the pass (clock ramp, display composition, Windows GPU scheduling): not separated.
- Whether the gain of PDL overlap holds for real kernels with tensor-core math and shared-memory pressure. These kernels only stream and XOR.
