# Memory

What the Nibbler server keeps in memory, what every option costs, and which settings suit which machine.

Every number here was measured on one machine, the Surface Laptop Ultra (RTX Spark N1X, 128 GB, a 64 GiB GPU share),
with `nibbler.exe --plan` (server 0.4.4 with `--tables-gpu` and `--snapshots`, 2026-12-19, NVIDIA's checkpoint and the
DFlash 2 drafter). `--plan` reads only the model files' headers and does no GPU work: the numbers are what the start
would take. Where a running server was checked, the text says so. Numbers for 64 GB machines are **computed** from
these and from one user's report; since 2026-12-20 the 64 GB settings also ran on this laptop with the share made to
look like that machine's 48 GB share (below). For the DGX Spark there is one user's report (below).

GiB = 2^30 bytes, as `--plan` and the server's log count. The NVIDIA app and Task Manager say "GB" for the same unit.

## How the memory is split

### Windows (RTX Spark laptops)

The GPU has no memory of its own. At boot a part of the main memory becomes the **GPU share** (NVIDIA app:
*System > Advanced > GPU memory*; Task Manager: "Dedicated GPU memory"). Windows keeps the rest. The server uses both:

- **The device block, in the GPU share.** One allocation made at start: the weights (21.7 GiB), the engine's buffers
  (row buffers, prompt chunk buffers, per-slot state, the drafter's buffers, 2.3-2.7 GiB) and the **KV pool**, the
  conversation cache's memory. The vision tower and its picture cache (1.6 GiB) are allocated before it, also in the
  share. The display and the driver keep about 1.2-2.3 GiB of the share. After the block the start builds its **CUDA
  graphs** in the share (0.12-0.38 GiB, by the options), and the driver needs some room beyond what Windows' counters
  show: the plan keeps both free above the block (`deviceGraphs`, `deviceHeadroom`, below).
- **Pinned Windows memory, mapped for the GPU.** Memory the GPU reads over the bus: the **gather tables** (the token
  embedding, the n-gram table of the PLE layer, the drafter's two codebooks: 20.26 GiB; each token reads only a few
  rows of them), the **snapshot pool** (74.4 MiB per entry, below), the conversation cache's **host tier**
  (`--host-cache-gib`, off by default) and small **buffers** (the loader's read ring, the token history: ~0.17 GiB).

Pinned memory has two limits, and the start is refused when either is short:

1. **Free RAM.** Pinned pages cannot be paged out: only what Windows can hand over at once counts.
2. **Shared GPU memory** (Task Manager: "Shared GPU memory"). Windows lets the GPU map only a fixed part of its own
   RAM, and all pinned memory has to fit in it. On this laptop that is three quarters (46.5 of 62.5 GiB); on a 64 GB
   laptop a user saw half: **15.4 of 30.7 GiB**; on a 128 GB machine with a 96 GiB share, about 15 of 30.5 GiB.

This laptop with the server's defaults (64 GiB share; since 2026-12-20, with wide copy rounds, Key16 and the snapshot
stride on by default): 42.4 GiB in the share (block 40.8, vision 1.6) and 27.7 GiB pinned (tables 20.3, 96 snapshots
7.2, buffers 0.2), of the 62.5 GiB Windows has. Before (the same start with `--copy-wide 0 --no-qsa-key16
--snap-stride 0`): 41.8 GiB (block 40.3) and 25.1 GiB pinned (64 snapshots 4.7).

### Linux (DGX Spark)

The DGX Spark has the same chip with **unified memory**: Linux and the GPU take their memory from one pool of 128 GB,
and there is no share to set. The server plans the block and the pinned memory against the one free figure
(MemAvailable): the pinned memory first at its usual size, the block with the KV pool from the rest; when memory is
short the KV pool gives way first. `--tables-gpu` changes nothing there: both places are the same memory.

The first DGX Spark report ([issue #6](https://github.com/HelgeMagnusKeck/Nibbler/issues/6), one run; a Dell GB10,
DGX OS 7.5.0, server 0.4.5 with the installer's defaults, 8 slots and 196,608 tokens of context): MemTotal 121.6 GiB,
116 GiB free at the start; the plan put 40.24 GiB in the device block and 25.07 GiB in pinned memory, 65.3 GiB in
all. CmaTotal was 0, so the kernel's CMA area did not limit the pinned memory, and the start said `unified memory`
(docs/linux.md, "The first run on a DGX Spark").

## What every option costs

The base start: the server's defaults with a fixed conversation cache, so that each option shows its own cost instead
of moving the automatic pool: `nibbler.exe --kv-gib 8` (context 524,288, 8 slots, 16-bit cache, pictures on, 32
snapshots). It needs **33.95 GiB in the GPU share** (weights 21.69; engine 10.66, of it the KV pool 8.00; vision
1.60) and **22.76 GiB pinned** (tables 20.26, snapshots 2.33, buffers 0.17). Each row changes one thing against it.
Since 2026-12-20 the same start takes 64 snapshots (the auto rule, below) and, with wide copy rounds, Key16 and the
snapshot stride on by default, **34.53 GiB in the share** (the KV pool 8.00 of it, 0.24 of that Key16's copy) and
**27.67 GiB pinned** (96 snapshots of 77.2 MiB); with the three turned off 33.95 and 25.08 GiB (`--plan`, 2026-12-20).

| Option (settings.json key; Nibbler App) | What it does | GPU share | Pinned RAM |
| --- | --- | --- | --- |
| `--ctx N` (`ctx`; Context length) | the longest conversation per slot (default 524,288) | 131,072: -0.13 GiB; 1,048,576: +0.17 GiB (prompt buffers) | ±0.02 GiB (token history: 4 B per token and slot) |
| `--slots N` (`slots`; Requests at once) | requests served at once (default 8) | 1: -0.60 GiB; 4: -0.35 GiB (per-slot state) | -0.01 GiB |
| `--kv-gib G` (`kvGib`; Conversation cache) | the KV pool's size; 0 = auto (below) | exactly G (4: -4.00; 16: +8.00) | 0 |
| `--kv8` (`kv8`; 8-bit conversation cache); on by default since 2026-12-20, `--no-kv8` off | the cache as 8-bit codes | 0: the pool holds 1.86x the tokens (8 GiB: 735,232 instead of 394,752) | 0 |
| `--qsa-key16` (`qsaKey16`; Faster writing in long conversations); on by default since 2026-12-20, `--no-qsa-key16` off | a 16-bit copy of the attention's index keys | 0: taken from the pool, 3 % fewer tokens (382,976; kv8: 5.3 %, 696,064 instead of 735,232) | 0 |
| `--snapshots N` (`snapshots`) | the snapshot pool's entries; auto by default (below) | 0: -0.06 GiB (staging) | 74.4 MiB each: 0: -2.33; 8: -1.75; 64: +2.33 GiB |
| `--no-vision` (`images: false`; Pictures and videos) | no vision tower, no picture or video-frame cache | -1.60 GiB | 0 |
| `--image-max-pixels N` (`imageMaxPixels`; Largest picture/frame) | the largest picture or video frame (default 524,288) | 1,048,576: +0.20 GiB (tower workspace) | 0 |
| `--image-cache-mib N` (`imageCacheMib`; Picture/frame cache) | the cache of encoded pictures and video frames (default 32) | 2,048: +1.97 GiB | 0 |
| `--prompt-chunk 16384` (`promptChunk`; Larger prompt chunks) | prompts read in 16K-token chunks | +1.02 GiB | 0 |
| `--copy-wide 128` (`copyWide`; Wide copy rounds); the default since 2026-12-20, `--copy-wide 0` off | up to 128 rows per round after a copy from the prompt | +0.59 GiB (row buffers, PLE rings; 0.56 measured 2026-12-20 at 8 slots, 0.49 at 1 slot) | +0.09 GiB (larger snapshots: 77.2 instead of 74.4 MiB each) |
| `--host-cache-gib G` (`hostCacheGib`; Keep evicted conversations in RAM) | conversations the GPU pool evicts kept in RAM | 0 | exactly G (8: +8.00) |
| `--tables-gpu` (`tablesGpu`), **experimental** | the gather tables in the GPU share instead of pinned RAM | +20.26 GiB | -20.26 GiB |
| `--ngram-ssd` (`ngramSsd`; `--ngram-cache-mib N`, `ngramCacheMib`) | the 19.07 GiB n-gram table stays in the checkpoint files, read through a page cache; writing about 9 %, long reads about 15 % slower | -19.07 GiB with `--tables-gpu`, else 0 | -19.07 GiB pinned without `--tables-gpu`; +N MiB of plain RAM (1,024 by default) |
| `--snap-stride N` (`snapStride`; Fast follow-up questions on long documents); 8192 by default since 2026-12-20, 0 off | more snapshots along long reads | 0 | 0 with a set `--snapshots`; the auto pool takes half as many entries again, 96 instead of 64, when the room allows: +2.4 GiB |
| `--prompt-slice-ms N` (`promptSliceMs`) | how long a prompt read goes on between two rounds of the writers | 0 | 0 |
| `--prompt-r16`, `--prompt-hc2`, `--prompt-gdnc`, `--prompt-a16` (on by default since 2026-12-20; `--no-` each turns it off), `--no-prompt-k4x2`, `--prompt-k8-min N`, `NIBBLER_PROMPT_K8` | how prompts are read | 0 | 0 |
| `--no-w4` (`w4: false`; the setup's dense W4 side file switch, `install.ps1 -NoW4`) | dense_w4 off: the side file is not read, the dense matrices stay K8 / BF16 (slower writing) | -0.5 MiB (a row buffer); `deviceGraphs` -0.07 GiB (fewer chunk graphs; 192K, 8 slots: 0.27 instead of 0.34 GiB); the weights the same (the K8 copy lives inside the BF16 tensors either way) | 0 |

The environment variables with an option of the same meaning cost what the option costs: `NIBBLER_SNAPSHOTS`
(`--snapshots` wins when both are given), `NIBBLER_QSA_KEY16`, `NIBBLER_COPY_WIDE`, `NIBBLER_HOST_CACHE_GIB`,
`NIBBLER_TABLES_GPU`, `NIBBLER_KV8`. No memory cost: `--host`, `--port`, `--alias`, `--api-key`, `--build-info`,
`--late-system-as-user`, `--answer-room`, `--thinking-loop`, `--allowed-host`, `--trusted-origin`,
`--no-image-fetch`, `--models`, `--model-dir`, `--drafter-dir`, `--w4-file`. A missing side file costs what `--no-w4`
costs (dense_w4 is off then too).

### Snapshots: what they are for

The conversation cache keeps finished conversations in the KV pool, so that the next turn of a conversation reads only
its new tokens. The KV pages alone are not enough to go on: the model's 30 linear-attention layers carry a state that
is not in the pages. A **snapshot** saves that state (with the attention's TAIL, the PLE ring and the drafter's ring)
at a restart point, 74.4 MiB in pinned RAM. A conversation resumes only from a snapshot: in ~60 ms instead of reading
its whole prompt again (a 47K-token conversation: 6.3 s). Each conversation keeps up to 4 (its root and its newest);
when the pool is full, the least recently used idle conversation gives its entries up, and with them the whole
conversation: its next turn reads everything again. So the pool needs room for 4 per conversation that should stay.

| `--snapshots` | Pinned RAM | What it means |
| --- | --- | --- |
| 0 | 0 | no conversation cache: every turn reads its whole conversation again |
| 8 | 0.58 GiB | a few conversations stay resumable (2 to 8, by their number of snapshots) |
| 32 (auto, usual) | 2.33 GiB | the default when the KV pool is 4 GiB or less |
| 64 (auto, with room) | 4.65 GiB | auto takes it when the KV pool is larger than 4 GiB (auto or `--kv-gib`) and the pinned room has 4 GiB to spare (this laptop's defaults until 2026-12-20) |
| 8 per slot, 1.5x with `--snap-stride` (auto, with room) | 96: 6.98 GiB, 128: 9.30 GiB (7.24 / 9.65 GiB with wide copy rounds' 77.2 MiB entries) | since 2026-12-20 the same rule takes 8 per slot (at least 64, at most 128) and half as many again with `--snap-stride`, in steps of 16 down to what the pinned room allows: 8 slots with `--snap-stride` get 96 (this laptop's defaults since the stride is on by default), 16 slots 128 |

### Which `--plan` field belongs to which option

`--plan` prints one line of JSON; its `need` object holds every part on its own (bytes), so a settings page can show
what each setting costs:

| Field | What | Changed by |
| --- | --- | --- |
| `device` | all of it in the GPU share: the block and the vision tower | everything below |
| `deviceWeights` | the weights in the block (with `deviceTables`) | `--tables-gpu` (+20.26 GiB) |
| `deviceTables` | of `deviceWeights`: the gather tables (0 unless `--tables-gpu`) | `--tables-gpu` |
| `deviceEngine` | the block less the weights: the `engine*` fields + 16 MiB | the options below |
| `engineRows` | row buffers and scratch of the decode rounds | `--copy-wide` |
| `enginePrompt` | prompt chunk buffers | `--prompt-chunk`, `--ctx` (a little), `--snapshots 0` (-0.06 GiB staging) |
| `engineSlots` | per-slot state (linear attention states, PLE rings, TAIL, drafter rings) | `--slots`, `--copy-wide` |
| `engineDrafter` | the drafter's buffers | `--slots` (a little) |
| `engineKvPool` | the KV pool's pages | `--kv-gib`, or the auto pool (anything else in the share moves it) |
| `engineKey16` | Key16's copy, taken from inside `--kv-gib` | `--qsa-key16` |
| `engineOther` | the rest (0 today) | - |
| `deviceVision` | the vision tower and its picture cache | `--no-vision`, `--image-max-pixels`, `--image-cache-mib` |
| `pinned` | all pinned memory | everything below |
| `pinnedTables` | the gather tables (0 with `--tables-gpu`) | `--tables-gpu` |
| `pinnedSnapshots` | the snapshot pool | `--snapshots`, the auto rule, `--copy-wide` (entry size) |
| `pinnedHostTier` | the host tier | `--host-cache-gib` |
| `pinnedBuffers` | read ring, token history, small buffers | `--ctx` x `--slots` |
| `hostNgramCache` | the n-gram page cache, plain Windows RAM (not pinned; taken from the free RAM before the pinned memory) | `--ngram-ssd`, `--ngram-cache-mib` |
| `deviceGraphs` | not in `device`: the CUDA graphs the start builds after the block, an upper bound (0.17 GiB for the 64 GB start, 0.31 GiB for the defaults, 0.46 GiB for 16 slots with `--copy-wide 128` and `--prompt-chunk 16384`; measured 0.12, 0.23 and 0.38 GiB) | `--slots`, `--prompt-chunk`, `--copy-wide`, `--prompt-k8-min` |
| `deviceHeadroom` | not in `device`: what the driver keeps of the share beyond Windows' counters, 1 GiB (measured 0.5-0.76 GiB on this laptop) | - |

`plan.kvGib` / `plan.kvTokens`: the pool's size and its tokens (`--kv8`, `--qsa-key16`); `plan.snapshots` /
`plan.snapshotsAuto`: the snapshot pool. `plan.w4` (new 2026-12-20): whether dense_w4 would be on, `true` when the
side file is there (its hash is checked only at a start), `false` with `--no-w4` (settings.json `"w4": false`) or
without the file (that case also prints a WARNING line on stderr; `--no-w4` prints nothing). `deviceTables` and the `engine*` fields are new (2026-12-19), `deviceGraphs`
and `deviceHeadroom` (2026-12-20); every other field keeps its meaning. `ok` and the advice count `device`,
`deviceGraphs` and `deviceHeadroom` together against the free share (since 2026-12-20; before, a set `--kv-gib` was
tested with `device` alone).

**`--plan` while a server runs.** The plan works from what Windows says is free now. Up to 0.4.5 a running Nibbler
server's memory therefore counted as another program's: with the defaults' server running on this laptop, `--plan` for
the same defaults said `ok: false` ("only 17.5 GiB of the 64.0 GiB share are free (other programs hold 46.5 GiB)"),
chose a 1 GiB pool and 8 snapshots, and gave share advice that was wrong in that case ("at most 62 GB": the running
server's pinned memory looked like RAM Windows' programs hold). Since 2026-12-20 `--plan` looks for a nibbler server
on the port the start would take (the TCP table's listener on `--port`, its program `nibbler.exe`): the start would
replace it, so its memory counts as free. Windows' counters for that process on the NVIDIA adapter (`\GPU Process
Memory(pid_N_*)`, Dedicated and Shared Usage) are taken off the used share and the used shared GPU memory; the shared
part (its pinned memory) and the rest of its resident RAM (working set less shared usage) are added to the free RAM.
The plan, `ok` and the advice are then those of the machine with the server stopped, the `system` figures are the
adjusted ones, and `system.runningServer` says so: `pid`, `port`, `counted` (true), `device`, `pinned` and `ram` (the
bytes given back). A server on another port is another program (both would run). Measured 2026-12-20 with the
defaults' server (192K, 8 slots) on port 8095: `--plan` on 8095 gave back 46.3 GB of share, 27.0 GB of shared memory
and 1.2 GB of other RAM, and said used share 1.268 GB, used shared memory 29 MB, free RAM 51.51 GB; the same `--plan`
3 s after the server was stopped read 1.268 GB, 29 MB and 51.90 GB, and both chose the same plan (`ok`, 16 GiB pool, 64
snapshots). `--plan` on 8096 beside the server was refused (1 GiB pool, 8 snapshots, "at most 62 GB" advice).

Linux finds the server too (`/proc/net/tcp` and `tcp6`, the socket's process, its `comm`), but no file of `/proc` or
`/sys` holds a process's GPU memory (only NVML counts it, and NVML is not linked). So `--plan` asks the server: since
0.4.7 `GET /health` has `"memory": {"device": N, "pinned": N}`, the server's own count of its allocations
(`gpu::held`: the engine's device block and its pinned mapped memory, the vision tower's weights, workspace and
embedding cache). `--plan` sends it to the address the server listens on (the loopback for `0.0.0.0` and `::`), 1 s at
most; `/health` needs no API key. `ram` is the server's `RssAnon` (`/proc/<pid>/status`: its anonymous pages, which
end with it; the model files it read stay in the page cache, which `MemAvailable` counts as free already), less the
pinned bytes and less the device bytes where `RssAnon` holds them (the driver's business; nothing is counted twice:
the server's own heap is about 1 GB, the pinned memory GBs, the device block tens of GB). On the DGX Spark the three
come out of the one pool, `MemAvailable`, and all three are given back (`without_server`, unified); under WSL the
device bytes are the Windows host's (the share's use is not known to `--plan` there, 0) and the pinned memory and
`ram` come back as free RAM. Not counted: what CUDA keeps for itself (the context, modules, graphs; Windows' counters
include it), so the Linux figures give back a little less than the server held. An older server (0.4.6 and before:
no `memory`) or one that does not answer within the second keeps `counted` false, and its memory stays counted as
used: there `ok`, the auto choices and the advice need the server stopped. Windows is unchanged (its counters, not
`/health`). The installer's check says when a Nibbler runs.

## Defaults and automatic choices

- **The KV pool (`--kv-gib 0`, the default): auto.** It starts at 4 GiB and takes what is free in the share above the
  block and a 6 GiB reserve, up to 16 GiB: a 32 GiB share keeps about 4 GiB, a 64 GiB share 16 GiB (789,504 tokens
  with the 16-bit cache). When even 4 GiB do not fit it gives way down to 1 GiB. A set `--kv-gib` is kept or refused.
  Either way the share must also hold the CUDA graphs and 1 GiB of headroom above the block (`deviceGraphs`,
  `deviceHeadroom`).
- **The snapshot pool (`--snapshots auto`, the default): auto.** 32 entries; 64 when the auto pool grew above 4 GiB
  and the pinned total still leaves 4 GiB of both the free RAM and the free shared GPU memory; fewer, down to 8, when
  the pinned room is short. A set number is kept or refused.
- **The retry.** A start with automatic pools that runs out of memory in a CUDA allocation is tried again, at most
  twice, with smaller pools. A refusal by the plan itself is final. A CUDA graph that finds no memory (which the plan
  should prevent) stops the start with which graph, what the share had free and what to do; with automatic pools the
  retry tries again smaller.
- **The refusal** is one sentence with the numbers and what to do: close programs, change the GPU share in the NVIDIA
  app (with the range that fits), lower `kvGib` or `hostCacheGib`, or, when the pinned memory is what is short and the
  tables would fit in the share, start with `--tables-gpu` (experimental).

## 64 GB machines (experimental)

**It runs on a 64 GB machine**: one user's Surface Laptop Ultra with 64 GB runs server 0.4.5 with the settings below
([issue #4](https://github.com/HelgeMagnusKeck/Nibbler/issues/4), report of 2026-12-20). The rest of this section
comes from that user's reports (0.4.4 and 0.4.5), this laptop's `--plan` numbers and, since 2026-12-20, starts on this
laptop with the GPU share made to look like that machine's 48 GB share (below). The fixes of 2026-12-20 (the CUDA
graphs, below) ran on the user's machine with server 0.4.8 (2026-12-20, below). `--tables-gpu` is off by default.

**What fails today.** With a 32 GiB share Windows has 30.7 GiB and lets the GPU map 15.4 GiB of it. The smallest
start (`--ctx 32768 --slots 1 --kv8 --kv-gib 0.45 --no-vision --snapshots 0`) needs 23.97 GiB in the share, which
fits, but 20.41 GiB pinned, 20.26 GiB of it the tables: more than the GPU can map. A larger share leaves Windows less
RAM and the GPU even less to map; a smaller one does not hold the block. No split of 64 GB holds both.

**With `--tables-gpu`** the tables go into the share. That needs a **48 GB share**, which is also the most the NVIDIA
app sets on a 64 GB machine: it caps the share at 3/4 of the installed memory (the user entered 50 GB, and it went back
to 48). The plan's advice keeps to that cap since 2026-12-20:

| 64 GB machine | Windows RAM (mappable) | Tables pinned | `--tables-gpu` |
| --- | --- | --- | --- |
| 32 GiB share (as reported) | 30.7 GiB (15.4) | refused: 20.4 GiB pinned > 15.4 | refused: 44.2 GiB > 30.8 free in the share |
| 48 GiB share | ~14.7 GiB (~7.4) | refused: 20.4 GiB pinned > 7.4 | **fits** (smallest start: 44.2 of ~46.8 GiB free, 0.2 GiB pinned) |

**What went wrong with 0.4.5 and 0.4.6 (issue #4).** With a 48 GB share and the start below, `--plan` said `ok`
(44.85 GiB of 47.41 GiB free), and the start then failed while it built its CUDA graphs ("capturing the 64-row
prompt chunk" or, with `NIBBLER_PROMPT_K8=0`, "the 16-row round": `cudaGraphInstantiateWithParams: out of memory`).
Two causes, both fixed (2026-12-20):

- **The graphs needed 0.99 GiB, 0.87 of it for nothing.** Measured per graph (`NIBBLER_GRAPH_MEM=1`): the 36 graphs of
  this start take 0.12 GiB, but the first 16-row round also made the driver reserve 0.87 GiB of local memory. One
  kernel's bulk copies (the hyper-connection read of rounds of 9 to 32 rows) carried a branch to a driver routine for
  copies into another thread block's memory; that routine's stack made the driver size every thread's local memory at
  13,408 bytes instead of 1,024, for all 73,728 threads the GPU can hold at once. The copies now name this block's own
  memory (src/kern/hc/device.cuh): the branch and the routine are gone, the local memory stays at 1,024 bytes, and the
  graphs of this start take 0.12 GiB (the server's defaults: see `deviceGraphs`). Same bits (hc kernel tests), same
  speed (below).
- **The plan did not count the graphs for a set `--kv-gib`.** It does now, as an upper bound from the graphs the
  options build (0.17 GiB here), together with 1 GiB of headroom for the driver; `--plan` reports both
  (`deviceGraphs`, `deviceHeadroom`) and says `ok: false` when the block, the graphs and the headroom do not fit.

What remains unknown: 0.99 GiB of graphs should have fit the 2.56 GiB the counters showed free above the block, and
the user's later working start (below, 0.4.5, so with the same 0.87 GiB) holds more of the share: the tower, a block
0.5 GiB smaller and graphs, 47.6 of 48 GB in Task Manager. So the share alone does not explain the failure. A
candidate is Windows' commit limit, which the user saw nearly full (59 of 60.7 GB) before raising the pagefile: what
the driver allocates for a graph may need commit. Not checked; a large pagefile (below) is cheap either way. With
0.12 GiB of graphs the 64K start has about 2.4 GiB of room by the counters.

**Tested with a simulated 48 GB share** (2026-12-20, this laptop, `NIBBLER_DEV_SHARE_FREE_GIB=47.41`: a ballast
allocated at start leaves exactly the 47.41 GiB free that the user's `--plan` reported; what this cannot copy is the
smaller machine's RAM: Windows here has ~60 GiB): the start below runs, the share's use grew by the block and 0.11
GiB of graphs and nothing spilled; a greedy coding request wrote 1,536 tokens at 260 tok/s, a 16K-token prompt read at
5,505 tok/s. With the old kernel the same start ran here too, but 0.5 GiB of its graphs landed outside the share in
Windows RAM (dedicated usage grew 0.46 GiB for 0.97 GiB of graphs at 0.62 GiB free): this laptop has the RAM to take
that, a 64 GB machine with ~5 GiB free may not.

**The start for 64 GB, measured on one** (the user's, server 0.4.5, 2026-12-20): set the NVIDIA app's GPU memory to
48 GB, restart, then

```
nibbler.exe --tables-gpu --ctx 81920 --slots 1 --kv8 --kv-gib 1 --prompt-chunk 4096 --snapshots 8 --image-cache-mib 32 --image-max-pixels 4194304
```

or in settings.json (`%LOCALAPPDATA%\Nibbler\settings.json`; on Linux the installation's settings.json):

```json
{ "tablesGpu": true, "ctx": 81920, "slots": 1, "kv8": true, "kvGib": 1, "promptChunk": 4096, "snapshots": 8, "imageCacheMib": 32 }
```

With pictures (the vision tower, 0.83 GiB, and its workspace in the share). The picture cache of 512 MiB did not fit
there with 0.4.5; 32 MiB did, at the full picture size (4,194,304 pixels, the default). What the user measured:
writing 140-200 tok/s (over 500 on edits), reading over 5,800 tok/s, conversations past 76,000 tokens, Task Manager's
dedicated GPU memory at 47.6 of 48 GB, 20-minute agent sessions without trouble. `--prompt-chunk 4096` (half the
default chunk) makes the engine's prompt buffers 0.5 GiB smaller.

The leaner choice, **without pictures**: the same with `--no-vision` (settings.json `"images": false`) in place of the
two picture options. That leaves 1.1 GiB more of the share free.

`--plan` for both (this laptop with 47.41 GiB of the share free, as on the user's machine at start): **44.35 GiB in
the share** for the block (weights with tables 41.95, engine 2.40 with the 1 GiB pool = 91,904 tokens), **0.14 GiB for
the CUDA graphs and 1 GiB of headroom** above it, **0.74 GiB pinned** (8 snapshots 0.58, buffers 0.16). With pictures
the tower takes 1.13 GiB first: 45.49 of 46.28 GiB, `ok`, 0.8 GiB to spare; without, 45.49 of 47.41, 1.9 GiB to spare.
With the 512 MiB picture cache the plan now says `ok` with 0.3 GiB to spare (45.81 GiB free after the tower): it did
not fit with 0.4.5, whose graphs took 0.87 GiB more (below); untried since. Tested with the simulated 48 GB share
(2026-12-20, server with the fixes, pictures on): it started, nothing spilled (the block grew dedicated memory by
44.35 GiB, the graphs by 0.08 GiB), a greedy coding request wrote 1,536 tokens at 273 tok/s, 17K and 70K-token prompts
read at 5,859 and 5,705 tok/s. Windows keeps ~14.7 GiB for itself and its programs.

**On the 64 GB machine with 0.4.8** (the user's report, 2026-12-20, this command with pictures): `--plan` `ok`,
minimum and largest share both 48 GB; at start the share was 47.99 GiB with 1.83 GiB used (the desktop and the
vision tower), the block 44.35 GiB of the 46.16 GiB free, 0.14 GiB of graphs and the 1 GiB of headroom above it:
0.67 GiB to spare (computed here: 0.8 with 47.41 GiB free before the tower). Pinned 0.74 GiB, Windows RAM 14.73 GiB
with 5.26 GiB free. The start took 7.66 s (load 4.00 s, graphs 0.42 s).

**The pagefile.** The user's machine crashed once early on, with Windows' committed memory at 59 of its 60.7 GB
commit limit; after the pagefile was set to 64 GB initial, 96 GB at most (Settings > System > About > Advanced system
settings > Performance > Advanced > Virtual memory), there was no crash again, and the committed memory reached
63.2 GB. On a 64 GB machine with a 48 GB share Windows has only ~15 GB of RAM: give it a large pagefile.

**The earlier 64K start** (`--tables-gpu --ctx 65536 --slots 1 --kv8 --kv-gib 1 --no-vision --snapshots 8`, the
Nibbler App's choice for 64 GB) works too: 44.85 GiB in the share (its 8,192-row chunks), 0.17 GiB of graphs, 46.02 of
47.41 GiB with the headroom, `ok`, `minShareGb` 48; tested with the simulated share: 1,536 tokens at 260 tok/s, a 16K
read at 5,505 tok/s.

**More context** (simulated share only): `--ctx 131072 --kv-gib 1.5` (the 1.5 GiB pool holds 137,728 tokens) without
pictures. With 8,192-row chunks it needs 45.37 GiB in the share, 46.54 GiB with the graphs and the headroom; tested
the same way: it ran, wrote the same 1,536 tokens at 260 tok/s, read 16K tokens at 5,614 tok/s and a 108K-token
prompt at 5,441 tok/s. With `--prompt-chunk 4096` the block is 44.86 GiB, 1.4 GiB to spare; with pictures and the
32 MiB cache that would leave about 0.3 GiB.

```
nibbler.exe --tables-gpu --ctx 131072 --slots 1 --kv8 --kv-gib 1.5 --prompt-chunk 4096 --no-vision --snapshots 8
```

**With the n-gram table on the SSD** (`--ngram-ssd`, off by default; src/engine/README "N-gram table on the SSD";
simulated share only so far): the table's 19.07 GiB leave the block, and a page cache of 1 GiB of plain Windows RAM
reads its rows from the checkpoint files. The 81,920-token start above needs a 25.27 GiB block instead of 44.35
(`--plan`: `minShareGb` 32 instead of 48), so it fits a 32 GB share, which leaves Windows about 16 GB more RAM; or a
48 GB share holds 512K tokens of context. Tested with the simulated 48 GB share: `--tables-gpu --ngram-ssd --ctx
524288 --slots 1 --kv8 --kv-gib 6 --snapshots 32 --image-cache-mib 512` started with pictures (30.93 GiB block,
nothing spilled), read a 143,079-token prompt at 3,388 tok/s and wrote 201.3 tok/s. The price: in an A B B A on a 128 GB
laptop, writing about 13 % and reads 34-48 % slower than with the table in memory (2026-12-20, the older defaults);
with the defaults of 2026-12-20, writing about 9 % and a 97K-token read about 15 % slower (2026-12-21, two runs each).
settings.json: `"ngramSsd": true`, the page cache `"ngramCacheMib"` (MiB, default 1024).

What one gives up against a 128 GB machine: 80K (or 128K) tokens of context instead of 512K, one request at a time
instead of 8, a small picture cache or none, a conversation cache of 92K (138K) tokens and 8 resume points instead of
790K and 64.
Speed is the same: the tables are read from the share as fast as from pinned RAM (measured below).

`nibbler.exe --plan` with the same options says before a start whether it fits and, if not, what to change; the start
refuses with the same sentence.

**Measured on this laptop (128 GB, 64 GiB share), `--tables-gpu` against tables pinned**, the server's defaults, one
greedy coding request (1,536 tokens) and one 32K-token read per run, A B B A in one session: writing 227.8 / 236.4
tok/s pinned, 246.1 / 238.6 with `--tables-gpu`; reading 6,407 / 6,284 tok/s pinned, 6,616 / 6,389 with it. The same
tokens in all four runs, and in the smallest start with and without the option.

**The defaults of 2026-12-20 on a 64 GB machine.** With `--tables-gpu` (the 64 GB start) wide copy rounds and Key16
stay off unless asked for (`--copy-wide 128`, `--qsa-key16`): they would take +0.49 GiB of the block and 5.3 % of the
pool's tokens, and the 80K start then keeps 0.3 GiB to spare with pictures instead of 0.8 (`--plan` on this laptop with
47.41 GiB of the share free), less than the real machine's margin allows; the 128K start's 1.5 GiB pool would hold
130,304 tokens, fewer than its context. The prompt options and the snapshot stride are on there too (no device memory;
the 8 set snapshots stay 8). So the numbers above hold unchanged.

**A 32 GB share** (`--plan` with 30.8 GiB free, 192K, 8 slots): the auto KV pool gives way for the wider rounds, 3.08 GiB
instead of 3.65, and Key16 takes its share of that: 147,456 tokens instead of 179,968 (-18 %); pinned 22.83 GiB (32
snapshots of 77.2 MiB) instead of 22.75. The longest conversation the server takes is the smaller of `--ctx` and the
pool's tokens (engine.cpp: `n_ctx_` is the smaller of the two), so on such a share it drops from 179,968 to 147,456 tokens. `--copy-wide 0
--no-qsa-key16` give the tokens back.

## Which settings for which machine

| Machine | GPU share | Settings | In the share / pinned |
| --- | --- | --- | --- |
| 64 GB RTX Spark laptop (experimental; one user runs it) | 48 GB (the NVIDIA app's most there) | `--tables-gpu --ctx 81920 --slots 1 --kv8 --kv-gib 1 --prompt-chunk 4096 --snapshots 8 --image-cache-mib 32` (or `--no-vision` in place of the picture cache); a large pagefile | 44.4 + 1.1 pictures + 1.1 graphs and headroom / 0.7 GiB |
| 128 GB RTX Spark laptop | 64 GB (32-80 GB fit) | the defaults (auto: 16 GiB cache, 96 snapshots) | 42.4 / 27.7 GiB |
| 128 GB with a 96 GB share | lower it to at most 80 GB; or keep it and add `--tables-gpu` (experimental) | the defaults | at 96 GB with `--tables-gpu`: 61 / 5 GiB |
| DGX Spark (Linux; one user's report) | none: one pool | the defaults (`--tables-gpu` changes nothing) | 40.24 / 25.07 GiB of the pool (8 slots, 196,608 context; 116 GiB free; server 0.4.5, before the defaults of 2026-12-20, which add about 0.6 GiB to the block and 2.6 GiB of snapshots, from the same pool; not measured there) |
