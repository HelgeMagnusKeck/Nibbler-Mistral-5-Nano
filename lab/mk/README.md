# lab/mk

**Question (Nano lever 7).** Can one persistent kernel per decode step beat a CUDA graph of separate kernels with PDL? If so, which design?

**Answer: a little, and only on a step of big products. Not worth building as lever 7.**
- On a Nano-shaped chain (3,114 MB of weights, 601 dependent stages), the best persistent kernel came within **+0.21 to +0.33 ms** of the bytes floor.
  It used an atomic split barrier, 96 or 144 CTAs, and fetched the next product's slice of weights into registers and L2 before the barrier.
- The best tuned PDL graph came within **+0.40 to +0.51 ms**. Of that gap, 0.15-0.25 ms (1.5-2 % of the step) is what a persistent kernel can win.
- On a chain of small products (0.5-8 MB), the PDL graph wins: +0.37-0.40 ms against +0.52-0.58 ms.
- Two cheaper findings matter more for the Nano kernels as they are:
  - Where PDL kernels overlap, the CTAs of a product pile up 3 per SM on some SMs while about 7 SMs stay empty. That alone cost 0.5 ms per step here.
  - A product that fetches its own first weights into L2 before `griddepcontrol.wait` gains a further 0.05-0.1 ms.

Build and run (each mode is one process under a minute, through `tools\gpu.ps1`):

```
build.cmd mklab lab/mk
pwsh -File tools\gpu.ps1 build\mklab\bin\lab_mk.exe check            # 41-stage chain, every variant against the CPU (1 s)
pwsh -File tools\gpu.ps1 -TimeoutSec 100 build\mklab\bin\lab_mk.exe nano    # the Nano-shaped chain (~45 s)
pwsh -File tools\gpu.ps1 -TimeoutSec 100 build\mklab\bin\lab_mk.exe small   # products of 0.5-8 MB (~30 s)
pwsh -File tools\gpu.ps1 build\mklab\bin\lab_mk.exe barrier          # empty stages: what a boundary alone costs
pwsh -File tools\gpu.ps1 build\mklab\bin\lab_mk.exe resid            # where each product's CTAs ran, PDL against plain
```

`lab/mk` is not in `components.cmake`. It builds by naming it, like every lab folder. Its CMakeLists adds `-Xcompiler=/Zc:preprocessor` to the target, because `cooperative_groups.h` (for `grid.sync`) pulls in CCCL, which refuses MSVC's traditional preprocessor.

## The chain

One sublayer is five dependent stages. Each reads the previous stage's output:

1. **norm**: RMSNorm of the f32 stream h (D values) plus int8 quantization. One CTA.
2. **GEMV in**: N1 x D int8 weights times the int8 row, with `dp4a`, f32 out.
3. **act**: relu(a)² · b over the two halves, then int8 quantization. One CTA.
4. **GEMV out**: D x N1/2.
5. **resid**: h += y2, over 12 CTAs.

- `nano`: D = 3072 and N1 cycling through 1K, 2K, 4K, 6K, 8K and 12K. That gives 120 sublayers, 601 stages, 240 products of 3.1-37.7 MB and 3,114 MB in all (a Nano step reads 3,136 MB in ~600 kernels).
- `small`: D = 1024 and N1 from 1K to 8K, so the products are 0.5-8 MB (708 MB in all).
- Three stage lists:
  - **split**: as above.
  - **fused**: norm and act are computed redundantly by every CTA in the product's prologue, and resid goes into GEMV out's epilogue. That makes 2 stages per sublayer.
  - **gemvs**: the 240 products alone, with no small stages. This shows what the product kernel itself loses at its boundaries.
- Every CTA has 256 threads. A product gives each CTA a contiguous slice of rows (one warp per row, 16 B per lane per piece).
  "regs" means the first 4 KB piece of each warp's first row is loaded into registers before the wait (PDL wait or barrier). The Nano products do the same before their `pdl_wait`.
- **Checked:** integer dot products, and reductions in a fixed order with `--fmad=false`. Every variant's final stream equals the CPU twin bit for bit, in every run (`check` exits 1 otherwise).
- **Timing.** In one run the GPU drifted by up to 8 % (heat; raw read 11.0 against 11.9 ms). So every chain run is paired with a raw read of the same weights just before it.
  - A variant's figure is the median of (chain − raw read) over 19 pairs (25 for `small`). Pairs whose raw read ran more than 2 % slow are left out.
  - The variant list runs forward, then backward, and the two medians are averaged.
  - Floor: the raw read of the chain's weights, best 11.02-11.36 ms (274-283 GB/s). At 270 GB/s it would be 11.53 ms.

## Results: Nano-shaped chain (3,114 MB, 601 stages split / 241 fused / 240 products alone)

"Over raw" is in ms per chain, from three runs on 2026-12-20, each the mean of its forward and backward pass. Per boundary = over raw / (stages − 1).

| # | variant | over raw, 3 runs (ms) | per boundary |
|---|---|---|---|
| 1 | graph, plain kernels, G96 | +1.19 +1.34 +1.24 | 2.1 us |
| 2 | graph PDL, no prefetch | +1.53 +1.35 +1.32 | 2.3 us |
| 2 | graph PDL, regs (6 KB shared memory per CTA) | +1.12 +1.08 +1.05 | 1.8 us |
| 2 | graph PDL, regs, padded to 31 KB per CTA ("pad 25K") | +0.53 +0.53 +0.56 | 0.9 us |
| 2 | graph PDL, regs, padded to 47 KB per CTA ("pad 40K", 2 per SM) | +0.48 +0.50 +0.49 (3 runs incl. earlier) | 0.8 us |
| 2 | graph PDL, regs + own slice's first 32 KB to L2 before the wait, pad 25K | +0.45 +0.51 +0.47 | 0.8 us |
| 2 | same, pad 40K | +0.40 (1 run) | 0.7 us |
| 2 | graph PDL, regs, pad 25K, small kernels fetch the next product's first 64 KB per slice to L2 | +0.46 +0.55 +0.46 | 0.8 us |
| 2 | graph PDL, regs, G192 | +0.72 +0.72 +0.71 | 1.2 us |
| 3 | persistent, `grid.sync`, G96, no prefetch | +1.29 +1.31 +1.33 | 2.2 us |
| 3 | persistent, atomic barrier, G96, no prefetch | +1.25 +1.24 +1.27 | 2.1 us |
| 4 | persistent, atomic, G96, regs | +1.04 +0.92 +0.83 | 1.5 us |
| 4 | persistent, atomic, G96, regs + next slice's first 16 KB to L2 | +0.64 +0.50 +0.45 | 0.9 us |
| 4 | persistent, atomic, G96, regs + 64 KB | +0.45 +0.34 +0.31 | 0.6 us |
| 4 | **persistent, atomic, G96, regs + 256 KB** | **+0.25 +0.30 +0.21** | **0.4 us** |
| 4 | persistent, atomic, G48, regs + 64 KB | +0.77 +0.76 +0.76 | 1.3 us |
| 4 | **persistent, atomic, G144, regs + 64 KB** | **+0.32 +0.30 +0.29** | **0.5 us** |
| 4 | persistent, atomic, G144, regs + 256 KB | +0.35 +0.33 +0.33 | 0.6 us |
| 4 | persistent, `grid.sync`, G96, regs + 64 KB | +0.87 +0.85 +0.81 | 1.4 us |
| 5 | persistent, counter + flag (norm/act on CTA 0, the others spin on its flag), G144, regs + 64 KB | +0.66 +0.65 +0.61 | 1.1 us |
| F | fused, graph PDL, G96, regs | +0.63 +0.65 +0.60 | 2.6 us |
| F | fused, persistent, atomic, G96, regs + 64 KB | +0.47 +0.47 (earlier runs) | 2.0 us |
| F | fused, persistent, atomic, G144, regs + 64 KB | +1.33 +1.32 +1.30 | 5.5 us |
| G | products alone, graph PDL, pad 25K | +0.27 +0.27 +0.21 | 1.0 us |
| G | products alone, persistent, atomic, G96 + 64 KB | +0.19 to +0.37 (4 earlier runs) | 1.1 us |
| G | products alone, persistent, atomic, G144 + 64 KB | +0.46 +0.45 +0.46 | 1.9 us |

- **How close 4 and 5 get to the floor.** The best persistent forms (G96 + 256 KB, G144 + 64 KB) sit at +0.21 to +0.33 ms. The products alone, with no small stages at all, sit at +0.21 to +0.27.
  So the persistent kernel with prefetch hides the 361 small stages almost completely. What is left is the products' own ramp and tail.
- **The tuned PDL graph** (padded, L2 prefetch of its own slice) leaves about 0.2 ms over the products-alone line: about 0.5-0.7 us per small stage.
- Prefetch is the whole gain. Without it the persistent kernel is as slow as plain graph launches.
  - Prefetch distance: registers alone are not enough (4 KB per warp). 64-256 KB of L2 per CTA, 6-24 MB in all, covers the gaps. 16 KB is not enough.
  - Bulk prefetch (`cp.async.bulk.prefetch.L2`, 8 KB pieces) and per-line `prefetch.global.L2` are equal within noise.
- `grid.sync` loses to the hand-written split barrier: +0.5 ms with prefetch. The split barrier lets each CTA arrive, issue its prefetch and only then wait.
  With `grid.sync` the prefetch must come before the arrive, and the sync itself is slower (see below).
- The counter + flag pattern ("reduce, then broadcast") is worse than a plain barrier: one more L2 round trip per small stage (barrier table: 1.15 against 0.7 us).
- Redundant small stages (the fused list) do not pay. Every CTA reading y (up to 48 KB) twice and reducing it costs more than a one-CTA stage plus a barrier, and the cost grows with the CTA count (G144: +1.3 ms).
- G48 (one CTA per SM) is too few warps in flight for these products. G96-G144 is right.

## Results: products of 0.5-8 MB (708 MB, 601 stages)

Two runs, over raw in ms. The floor is 2.49-2.58 ms.

| variant | over raw | per boundary |
|---|---|---|
| graph plain G96 | +1.05 +1.02 | 1.7 us |
| graph PDL, regs | +0.49 +0.40 | 0.7 us |
| graph PDL, regs, pad 25K | +0.45 +0.37 | 0.7 us |
| graph PDL, regs + L2 32K, pad 25K | +0.35 +0.41 | 0.6 us |
| graph PDL, regs, pad 40K | +0.38 (1 run) | 0.6 us |
| persistent, atomic, G96 regs + 64 KB / 256 KB | +0.68 +0.60 / +0.60 +0.58 | 1.0 us |
| persistent, atomic, G144 regs + 64 KB | +0.59 +0.52 | 0.9 us |
| persistent, `grid.sync` G96 + 64 KB | +0.95 +0.92 | 1.6 us |
| persistent, counter + flag G144 + 64 KB | +0.67 +0.62 | 1.1 us |
| products alone: graph PDL / persistent G144 | +0.12 +0.12 / +0.26 +0.25 | 0.5 / 1.1 us |

With short products, a barrier between two products costs the persistent kernel more than a PDL boundary does (products alone: 1.1 against 0.5 us), and there is less gap to fill with prefetch. PDL wins by about 0.2 ms.

## What a boundary alone costs (`barrier`: 2,000 empty stages)

| boundary | G 48 | G 96 | G 192 |
|---|---|---|---|
| graph, empty kernels, plain | 0.42 us | 0.43 us | 0.47 us |
| graph, empty kernels, PDL (`griddepcontrol.wait` in each) | **0.30 us** | **0.33 us** | **0.41 us** |
| persistent, `cooperative_groups` `grid.sync` | 0.59 us | 0.60 us | 0.63 us |
| persistent, atomic barrier (`red.release` + spin on `ld.acquire`) | 0.69 us | 0.70 us | 0.82 us |
| persistent, all -> CTA 0 -> flag -> all | 1.12 us | 1.15 us | 1.21 us |

A software grid barrier is about twice as slow as the hardware's PDL dependency. A persistent kernel wins nothing on synchronization itself. Its only lever is to keep DRAM busy across the gaps with prefetch.
In the chains the split barrier beats `grid.sync` despite this table, because only its arrive sits on the critical path: the prefetch runs before the wait.

## Why padding matters with PDL (`resid`)

Where each product's 96 CTAs ran: one graph launch of the 240 products in the split chain. Kernels have 70 registers, so 3 CTAs fit per SM.

| shared memory per CTA | plain graph | PDL graph |
|---|---|---|
| 6 KB (as built) | 2 per SM everywhere | busiest SM 3 CTAs in 239 of 240 products, 7.1 SMs empty on average |
| 31 KB (pad 25K) | 2 per SM | 3 CTAs on the busiest SM in 240 of 240, 6.4 SMs empty |
| 47 KB (pad 40K) | 2 per SM | **2 per SM everywhere** |

- With PDL the next kernel's CTAs are placed while the previous kernel still holds SMs. They land 3 to an SM where there is room, and those SMs finish last.
  Capping residency at the product's own share (2 per SM for G96) makes the spread even.
- The step from 6 KB to 31 KB (−0.5 ms) is larger than the imbalance explains, since 31 KB is still uneven.
  The likely second cause is how many CTAs of later kernels sit resident and waiting in `griddepcontrol.wait`. That was not separated.

## Verdict for lever 7

**No-go** for a persistent kernel of the whole Nano step.
- On this synthetic chain the best design wins 0.15-0.25 ms (1.5-2 %) over a tuned PDL graph when the products are big, and loses about 0.2 ms when they are small. The Nano step mixes both: products of 3 MB (router) up to 32 MB (GDP input).
- Building it means one kernel that holds every stage's code: 124-157 registers at 1-2 CTAs per SM here, with spills at 4 per SM. In the real step that would include the tensor-core prompt tiles, DSA, GDP, routing and the sparse w2.
- The cheaper levers capture most of the same gain inside the graph:
  1. Give every PDL product exactly its own share of each SM: grid = 48 x CTAs per SM, with shared memory or `__launch_bounds__` set so no more fit. Here that was −0.5 ms of a 12 ms step. Check the Nano kernels' placement with a `%smid` histogram like `resid`.
  2. Before `griddepcontrol.wait`, every product fetches the first 32-64 KB of its own slice into L2 (`cp.async.bulk.prefetch.L2`), besides the register loads it already does: −0.05 to −0.1 ms here.
  3. Small kernels stay as they are. Folding them redundantly into the products (the fused list) cost more than it saved here.

**If a persistent form is tried anyway** (for example only for a run of big products with small stages between them), the design rules from this lab are:
- **Barrier:** a hand-written split barrier: arrive with `red.release.gpu`, issue the next prefetch, then wait with thread 0 spinning on `ld.acquire.gpu`. Not `grid.sync`, not a flag broadcast.
- **CTAs per SM:** 2-3 CTAs of 256 threads per SM (G96-G144). One per SM is too few.
- **Prefetch:** the next product's slice of weights, issued between arrive and wait: the first 4 KB of each warp's row in registers, plus 64-256 KB per CTA into L2 with `cp.async.bulk.prefetch.L2` (8 KB pieces) or `prefetch.global.L2`. Spread the prefetch over all CTAs. When one small kernel issued the whole next product's prefetch after its wait, every small stage cost about 7 us more.
- **Register and shared-memory budget:** at most 64 registers for 4 CTAs per SM (this kernel spilled 96 B there); about 128 for 2; 157 at 1.
  This GPU has **100 KB of shared memory per SM** (the attribute says so), not 228. Keep per-CTA buffers under about 30 KB for 3 per SM.

## Surprises

- PDL's hardware dependency (0.30 us per boundary) is cheaper than any software grid barrier (0.59-0.82 us).
- PDL overlap changes where CTAs land. In a PDL graph built as is, almost every product ran 3 CTAs on some SMs with about 7 SMs empty, and the step lost 0.5 ms to it. The persistent kernel's gain in naive form came mostly from this, not from boundaries.
- A single CTA issuing `cp.async.bulk.prefetch.L2` for 96 slices x 64 KB after its wait made each small stage about 7 us slower (the chain +4 ms). Issued before the wait, overlapped with the previous kernel, it was harmless and roughly as good as the product prefetching its own slice.
- The products alone run at +0.2-0.3 ms over the raw read in both forms. That is the floor every form here approaches, and it is the products' own ramp and tail, not boundaries.

## Not measured, or still open

- Real NVFP4 products with tensor-core math and their own shared-memory pipelines (here int8 `dp4a` GEMVs, which are bandwidth-bound and light on registers).
- A persistent kernel with a producer warp streaming the weights continuously into a shared-memory ring (`cp.async.bulk` + mbarriers). It was not built: with 100 KB of shared memory per SM, the ring would hold less than the 6-24 MB of L2 prefetch that already closed the gap.
- Parallel branches (the Nano step runs the shared expert beside the routed branch), multi-CTA small stages, and stages whose reads depend on data (routed experts).
- How the 6 KB -> 31 KB step splits between CTA imbalance and resident waiting CTAs.
