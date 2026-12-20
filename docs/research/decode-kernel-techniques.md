# Decode kernels: code-level techniques that could make them faster

Research only: nothing was built, run or profiled for this note (the GPU was busy). Scope: the code inside the decode
kernels (1-32 rows per pass). The algorithm level (speculation, acceptance, head screens, megakernels) is in
`docs/research/decode-techniques.md`. This note does not repeat it, but its items 1 and 4 (non-byte time, hc window)
overlap with items 2-5 here, which name concrete code places for them.

Every "expected gain" is a **guess** from the byte model and the numbers in our READMEs, unless a measurement is cited.
"ms/round" is per decode round; a round is ~20 ms at 1 request, ~27.6 ms at 4 and ~41 ms at 8
(`src/engine/README.md:728-733`, `:747-750`).

## 0. Where the time is today (from our READMEs)

Round breakdown (nsys, exclusive time, `src/engine/README.md:728-733`):

| Part | 1 at once (ms) | 4 at once | 8 at once | Byte floor and status |
| --- | ---: | ---: | ---: | --- |
| MoE | 7.2-8.0 | 10.2 | 15.8-17.8 | 87-94 % of its byte bound (`src/kern/moe/README.md:124-129`); routed kernels at 254-265 GB/s |
| 8-bit dense (K8) | 5.45 | 5.46 | 6.19 | about 4.8 ms of bytes (1.30 GB at 272 GB/s, my sum of the K8 matrix sizes) |
| head (head2 pass 1) | 2.28 | 2.20 | 2.37 | 1.9 ms of bytes; 268 GB/s up to 8 rows, 245 GB/s at 32 (`src/kern/head/README.md:91-98`) |
| after the accept (drafter etc.) | 2.07 | 2.96 → 2.40 | 4.24 → 3.43 | partly done (`draft_prod_rows`) |
| hc reads (81 per pass) | 1.73 | 2.58 | 3.82 | floor 81 × 16 us = 1.3 ms (E4M3); window kernel 29-45 us at 16-32 rows (`src/kern/hc/README.md:275-277`) |
| GDN window + prep | 0.73 | 2.43 | 4.91 | moves its state at 220-240 GB/s: near its bound |
| attention, bf16 dense, other | 1.07 | 1.46 | 2.14 | small |

Gaps to the byte floor:
- **At 1 request:** the round is ~2.5-3.5 ms above its floor. It is spread thinly across kernel starts and tails, the hc M1 kernel, and the MoE dense start.
- **At 4-8 requests:** the larger gaps are in these places, and all three re-read the activation rows from L2 once per weight tile:
  - the 16/32-row bucket products (K8 dense, MoE router and shared expert, head),
  - the hc window kernel,
  - the MoE.

**Bytes in flight are not the problem inside the loops.** By Little's law, 272 GB/s × ~1 us of loaded latency ≈ 270 KB in flight for the GPU, about 5.7 KB per SM (my arithmetic). One warp of the routed NVFP4 loop holds a unit of 4 steps: 2 KB of codes plus 0.5 KB of scales (`prod_core.cuh:162-185`, G = 4). With 16 warps per SM that is ~20-40 KB in flight. So the steady state of the decode loops is fine. What is lost is outside the steady state:
- starts and ends: CTA turnover, waves, tails, PDL edges;
- activation traffic from L2;
- serial phases (hc, router → top-k → experts).

## 1. Ranked table

| # | Technique | Where in our code | Expected gain (reasoning) | Effort | Risk to A1 | ~1-minute check |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | **Activation rows staged in shared memory once per CTA, with chain-major CTAs** (port the `draft_prod_rows` pattern to the main model's 16/32-row products). Each CTA takes (group of tiles, one K-chain). It stages only that chain's K range of the x rows by cp.async in 2-3 stages, the weights stay double-buffered in registers, and the chain partial sums meet in the **same** pairwise tree through global memory (last-arriving CTA, counter) | Per tile and warp x is reloaded from L2: `prod_core.cuh:218-224` (`ldx8`) and `k8_core.cuh:198-204`. Affects `prod.cu` and `k8.cu` dense (GDN in_proj, q_proj, out_proj, o_proj), `moe.cu:88-131` (router, shared gate+up), `moe.cu:196` (shared down). Pattern: `src/kern/draft/rows.cu:52-214` | **Measured on the drafter, same pattern, same bits** (`src/kern/draft/README.md:149-156`), 32 rows: gate\|up 12288x2048 87.8 → 44.8 us, fc 71.1 → 35.1, down 43.7 → 25.2. Our K8 at 32 rows reads at 53-66 % alone (`src/kern/prod/README.md:289-293`). In the round, GDN in_proj takes 113-120 us against a 93 us floor and q_proj 84-86 against 62. **Guess:** -0.7 to -1.4 ms/round at 4-8 at once (bucket 32); ~0 at 1 request (bucket 8, already 97-100 %) | medium (the code exists for NVFP4; K8 and BF16 loaders, cross-CTA tree, counters) | low: K-plan chains and tree unchanged; `draft_prod_rows` passes the bit tests against `prod()` | `k8_tests speed` / `kern_prod_tests speed16` at N = 16, 32 old vs new; then nsys `batch_probe same 8`: "8-bit dense" ms/round |
| 2 | **hc window kernel: time its phases, then remove the serial L2 round trips.** Candidates: (a) issue the xg B-operand loads before the wait for all 16 W_down rows; (b) let TMA bring W_down in K-chunk order so the mma can start per chunk; (c) in E4M3 mode (44 KB tile, ~44 KB smem free), share a segment's xg among a cluster of 2-4 CTAs through DSMEM instead of 16× L2 re-reads | `src/kern/hc/window.cu:252-300` (phase 1: `mbar_wait` of all 16 rows at :256, `__ldcg` of xg at :283-284, each xg row re-read by all 16 tile CTAs of its segment); phase 2/3 tagged-word waits at :353-366. Clusters and DSMEM work on sm_121 (`src/kern/hc/README.md:240-243`, a cluster of 3 was built) | The engine README estimates up to -0.5 / -1.1 / -2.0 ms at 2 / 4 / 8 at once if it reached its floor (`src/engine/README.md:774-775`). The M1 kernel at ≤ 8 rows: 21-25 us against 16 us, so ~-0.4 ms at 1 request. **Guess:** half of that is reachable with (a)+(b); (c) is speculative | high | low: no reduction order changes; (c) moves bytes only | `kern_hc_tests` window at 16 / 32 rows (E4M3); plus a `%globaltimer` stamp per phase and CTA into a debug buffer (checklist 3.4) |
| 3 | **Persistent decode grids** (grid = resident CTAs, each group loops over many tiles with the existing cross-tile double buffer), with the last round balanced | Routed experts: `moe.cu:505-507` sizes the grid for the **maximum** item count (cap 768 CTAs of which 96 are resident). At decode sizes each 4-warp group gets **one** tile: 1,510 gate+up tiles for 1,536 groups at 1 request. The routed down warp streams one 2 KB unit and exits. Dense: `prod.cu:61-63`, `k8.cu:58` (one tile per group; e.g. GDN in_proj K8 = 193 CTAs on 48 SMs = 4 waves + 1 CTA). `moe_prompt` already sizes by occupancy (`moe.cu:1150-1157`) | The README already found that short CTAs cost bandwidth ("4 warps ... too short to keep the memory busy", `moe/README.md:108-109`, `moe.cu:494-497`: 8 warps were 3-7 % faster). Routed GB/s 254-265 against 272 → at most -0.15 ms/round at 1 request, -0.7 ms at 8 if they reach 272 (my arithmetic: 89 MB per call at 258 vs 272 GB/s). Dense: little alone (N = 1 already 97-100 %), the tail matters only in the round. **Guess** | low (grid size and loop; the persistent stride loop exists in `run()`) | none: bits do not depend on the grid (`prod/README.md:23`) | `kern_moe_tests real` and `speed` N = 1..32; ncu `launch__waves_per_multiprocessor` and the PM-sampling DRAM timeline (ramp/tail) |
| 4 | **L2 prefetch of upcoming static weights while DRAM idles** (`cp.async.bulk.prefetch.L2`, no registers). (a) Before `griddepcontrol.wait`, prefetch the CTA's whole first tiles instead of only 2 register units. (b) Latency-bound kernels (top-k, the router phase, GDN window at 1 slot, QSA, accept) prefetch the first MB of the next weight-streaming kernel | Pre-wait loads: `prod_core.cuh:302-318`, `k8_core.cuh:261-278`. Helpers exist: `hc/device.cuh:84-87` (`prefetch_l2`), used in `head2.cu:456-457` and the hc chunk path (`hc/README.md:88-91`, which gained) | The MoE "dense start" (router 8-16 us, top-k 5-7 us) moves ~1 MiB in 10-20 us per call (`moe/README.md:140-142`). Filling that idle DRAM with the shared expert's 3 MiB and the next hc read's first MB could save up to ~10 us/call × 40 = 0.4 ms. **Guess:** -0.2 to -0.8 ms/round at every concurrency. 24 MiB L2 bounds how far ahead | medium (a "next weights" pointer per graph position) | none | nsys gaps / per-kernel time at `batch_probe same 1`, `same 8`; ncu `lts__t_sector_hit_rate` of the kernel after the prefetch |
| 5 | **MoE dense start:** (a) give `moe()` the x16 input form that `moe_prompt` has: the hc read before the MoE writes `mixed_bf16`/`mixed_f16`, the router and shared gate+up read bf16 rows, the routed experts read f16, and the `XHalf` write goes. (b) Spread the router over ≥ 48 SMs as 16 tiles × 8 chains with the last-arriver tree, not 17 CTAs | `engine/core.cpp:1456` (only attention reads get `mixed_bf16`), `core.cpp:1512` (moe gets f32 X), `moe.cu:88-108` (`RouterP`: f32 rows, `kOwnSm`, 17 items), `moe.cu:112-131`, f32 path of `prod_core.cuh:72-80` (2 × 16 B loads + 4 `cvt` per 8 values per tile) | At 27 rows the shared gate+up's 64 CTAs each read all f32 rows: 64 × 27 × 8 KB ≈ 14 MB from L2 for 3-6 MB of weights (my arithmetic). The router is 17 CTAs each reading 221 KB of x; at the ~50 GB/s per SM the hc README measured for L2 → SM, that is ~4.4 us. README: dense start 18-27 us/call over its bytes at 4-8 at once. **Guess:** -0.1 to -0.3 ms/round for (a), up to -0.4 for (a)+(b). Their split-router try lost because top-k summed the partials (`moe/README.md:144-147`); the last router CTA must do it | (a) low, (b) medium | none: RN once equals RN at the mma input (proved for `moe_prompt`, `moe/README.md:221-230`) | `kern_moe_tests real` N = 16, 32 with x16 rows; nsys router / top-k / shared gate+up per call |
| 6 | **L2 eviction policy on the weight stream**: `ld.global.nc.L1::no_allocate.L2::cache_hint` with an `evict_first` policy for every streamed weight. Keep `evict_last` (or no hint) for x rows, h, y, logits, GDN state | `ptx.cuh:55-61` (`ldw`, no L2 hint) used by every decode loop; the hint form exists in `hc/device.cuh:65-81` | Weights are read once per round; the 24 MiB L2 should hold x rows (re-read per tile, items 1 and 5), the MoE scratch, prefetched lines (item 4) and dirty GDN state. Tandem ships evict_first for its 17-32-row tiles. **Guess:** 0 to -0.4 ms at 16-32 rows, ~0 at 1 request; can also lose (hc tried evict-first loads in prep: slower, `hc/README.md:109`) | low (one createpolicy per kernel) | none | ncu `lts__t_sector_hit_rate.pct` and `lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum` on a K8 32-row product; `k8_tests speed` |
| 7 | **Fewer instructions in the 1..32-row NVFP4 loop**: (a) decode code bytes as `b8` operands like `tile_core` does (F2FP selects the byte; today `wv >> 8p` and then `cvt.u16`); (b) drop `volatile` from the mma / conversion asm so NVVM may schedule x loads earlier (mma has no side effects); (c) K8 `dec4` (10 instructions per 4 values) only where issue-bound | `prod_core.cuh:216` with `ptx.cuh:23-29` vs `tile_core.cuh:60-67`; `ptx.cuh:11-20` (`asm volatile` mma); `k8_core.cuh:24-32` | Not issue-bound at 1-8 rows: ~40 instructions per 16 B of codes is ~13 B per warp instruction, against the ~2.6 B/clk/SM that 272 GB/s needs. Can matter at 16-32 rows and in the router (latency-bound). The `tile_core` change cut instructions there (`prod/README.md:66-71`). **Guess:** < 0.2 ms/round | low | none: same conversions | `cuobjdump -sass`: count SHF / PRMT / F2FP per inner loop before and after; ncu `smsp__inst_executed.sum` |
| 8 | **256-bit weight loads**: the K8 loop loads two adjacent 16 B per lane and step; make it one `ld.global.nc.L1::no_allocate.v8.u32` (PTX 8.8+, sm_100+ family). For NVFP4 it needs a layout with a lane's two steps adjacent | `k8_core.cuh:105-106`. A 32 B load already compiles and helps on sm_121a: `hc/chunk.cu:46` (`ld.global.cg.v8.f32`, halved the sectors in prep) | Half the LSU instructions for K8 weights; same bytes. Helps only where loads are latency- or issue-limited. **Guess:** 0-1 % of the K8 time | low (K8); medium (NVFP4 layout + `layout.cpp`) | none | SASS must show a 256-bit `LDG` (if ptxas splits it, drop the idea); `k8_tests speed` N = 1, 8, 32 |
| 9 | **Co-residency audit for PDL overlap**: a kernel only overlaps the previous one's tail if its CTAs fit beside it (named barriers: 24 per SM, a register barrier id takes 16; registers; shared memory) | `prod_core.cuh:96-124` (`RB = 8` for one CTA per SM, `kOwnSm` policies `moe.cu:333-338`), `prod.cu:64`, `k8.cu`; hc's 48 × 512 threads | Two 16-barrier kernels back to back cannot share an SM, so the next one starts only on SMs the previous one left. One CTA per SM could instead come from a shared-memory reservation, leaving barriers free (**guess**). Gain unknown; the audit is cheap | low | none | `cuobjdump -elf` (EIATTR_NUM_BARRIERS), `-res-usage`; nsys: does kernel N+1 start before kernel N ends? |

Not recommended (measured here or not applicable):
- **FP4 / FP8 MMA for decode.** W4A8 decode is 0-3 % slower (`moe/README.md:438-440`, `:528-530`), and the decode loops are memory-bound.
- **Swapping the mma operands.** Ours already put the 16 weight rows in A (m16) and the rows in n8 (`prod_core.cuh:226-231`), as Atlas recommends. Tandem's opposite orientation pads at M ≤ 8.
- **Splitting a chain across CTAs (classic split-K / stream-K).** It changes the summation order inside a chain, so it breaks A1. Splits only at chain boundaries (item 1) are free.
- **Packed `fma.f32x2`.** ptxas splits it on sm_121 (`k8_core.cuh:44-45`, `prod/README.md:452`).
- **Producer warps, mbarrier rings, `setmaxnreg`.** Tried in tiles: slower (`moe/README.md:191-210`, `hc/README.md:154-157`). Register double-buffering is the right form for GEMV.
- **L2 persistence windows (`cudaAccessPolicyWindow`).** The weights are 1.3+ GB per pass against a 24 MiB L2. No source confirms they work under WDDM on GB10. Hints (item 6) do the same job for streams.
- **TMA multicast.** Not on GeForce-class Blackwell. CUTLASS fixes the cluster shape to 1x1x1 there; plain clusters with DSMEM do work.

## 2. Notes per item, with sources

### 2.1 Activation staging, chain-major CTAs (item 1)

**Why the current loop loses at 16-32 rows.** Every warp loads its x fragments from L1/L2 for every tile it computes (`prod_core.cuh:221-223`).
- At 32 x16 rows the activations a K8 tile pass reads are 4x the tile's weight bytes. For NVFP4 they are ~7x (`prod/README.md:241-243`).
- The large K8 matrices run one CTA of 8 warps per SM, so few warps hide the x latency.

**How `draft_prod_rows` fixes it** (`src/kern/draft/rows.cu`, README `:122-145`):
- A CTA owns one K-chain of 8 tiles and stages only that chain's slice of the rows. With C = 2 and K = 2,048, 32 rows × 1,024 × 2 B = 64 KB fits in the 99 KB opt-in. K = 4,096 needs C = 4 or 2-3 stages of K steps, as rows.cu already does.
- The chain partial sums go to a scratch area. The CTA that finishes a group's last chain (`atomicAdd`, `rows.cu:175`) adds them in the fixed tree and resets the counter.

**Bits.** Same mma, same chains, same tree, so the bits are unchanged (tested there).

**Sources:**
- Tandem's "slice-serial" skinny kernel does the same: `research/engines/tandem/tools/csrc/nvfp4_skinny/skinny.cu:441-650`. It drops split-K across CTAs that go through DRAM, which costs "36 % traffic surcharge", `tools/nvfp4_linear_v2.py:140-148`. Ours goes through L2 and is small: M × rows × C × 4 B, e.g. 2 MB for q_proj at 32 rows.
- Atlas measured GEMV tiers with dead rows at +6 % (`research/engines/atlas-pr483/.../w4a16_gemv.cu:809-814`). So instantiate the staged kernel per bucket (NT), as now.

### 2.2 hc window kernel (item 2)

**The structure** (`window.cu:1-16`, `:252-376`): 48 CTAs and 16 warps run four phases with one grid barrier and two tagged-word hand-offs. W_down and W_up stream by TMA with 4 pieces in flight (`:42`).

**Phase 1** waits for the whole 16-row W_down tile (`:256`) before it loads any xg (`:283-284`). That puts one L2 round trip behind the weight arrival, per chunk. xg is ready after the grid barrier, so its first chunk's loads can be issued before the `mbar_wait` loop (registers allow one chunk: NG × 2 uint4).

**Every xg row is read by all 16 tile CTAs of its K segment.** At 32 rows that is 48 × ~175 KB ≈ 8 MB from L2 per read. The README measured ~50 GB/s L2 → SM per SM (`hc/README.md:200-203`), so phase 1 alone may take ~3.5 us at 32 rows (**guess**).

**DSMEM.** In E4M3 mode the tile uses ~44 KB of the 88 KB region. A cluster of the 4 tile-CTAs of a segment could each stage a quarter of the xg rows and read the rest through DSMEM. The bits are unchanged (same per-warp chains).

**Profile first.** The phase times are unknown. The README's own list of things tried is long (`:152-171`, `:224-247`).

### 2.3 Persistent decode grids (item 3)

**`stage()` in moe.cu** (`:501-520`) launches `min(items_max / groups, 768)` CTAs, where `items_max` assumes 8 distinct experts per row.
- The policy's `items()` (after the wait) is the true count, so most groups get one tile. Many get none and return at once.
- Each CTA then lives for 2 load units (gate+up) or 1 (down: K = 512, C = 2 → 4 steps per warp = one G = 4 unit).

**With grid = 48 × resident-per-SM**, each group strides over ~8 tiles at 1 request and ~30 at 8 at once. The cross-tile prefetch in `run()` (`prod_core.cuh:307-333`: `load(B, trb, jb)` already crosses tile boundaries) then keeps the pipe full.

**Item order stays expert-major:** concurrent groups work on neighbouring tiles of 2-3 experts. Atlas measured expert-major 1.5-4.5 % faster than many interleaved streams (`research/engines/atlas-pr483/kernels/gb10/glm-5.3-flash/nvfp4/glm_moe_decode_stream.cuh:56-68`, `:406-419`).

**Dense.** For dense products make the last round balanced: with 772 tiles over 192 groups, 4 tiles run alone at the end. A group's L2 prefetch of its last tile at its start (item 4a) also covers that.

### 2.4 L2 prefetch while DRAM idles (item 4)

**What the kernels do today.** `kStaticWeights` kernels issue two register units before `griddepcontrol.wait` (`prod/README.md:148-152`). That is 2-4 KB per warp. Everything else waits for the previous kernel's exit and the next kernel's CTAs.

**What the prefetch adds.** `cp.async.bulk.prefetch.L2.global` costs one instruction per up to 64 KB-ish piece and no registers, and the TMA unit keeps the SM's load queue free (`hc/device.cuh:82-87` comment).

**Candidates:**
- The shared expert's whole K8 matrices (3 MiB) from the router / top-k phase.
- The next hc read's W_down while the MoE combine runs.
- In the 1-slot round, the products after the GDN window replay.

**The other engines:**
- Atlas splits an expert's rows among its CTAs for `prefetch.global.L2` 2 stages ahead (`glm_moe_decode_stream.cuh:34-54`, `:157-176`).
- Tandem has a whole-tensor `prefetch.global.L2::evict_last` probe (`research/engines/tandem/tools/csrc/l2_prefetch_bench/prefetch.cu`; no result recorded).

**Risk.** It only moves DRAM time. It pays only where DRAM idles, which nsys must show first.

### 2.5 MoE dense start (item 5)

- **x16 input for `moe()`.** `moe_prompt` already has it (`moe/README.md:219-230`). The window kernel writes both 16-bit forms (`hc/README.md:101-104`), but only for 16/32-row windows. Below that the engine uses the M1 kernel, which has no 16-bit output, and the M1 kernel is faster at 1 row (16.4 vs 26.3 us E4M3). So apply x16 from the 16-row bucket up, as `kX16Rows` does for the dense products.
- **Router spread.** 16 tiles × 8 chains of K = 256 = 128 warp jobs plus the gate vector. On 48+ CTAs each reads 1/8 of x. The last CTA per tile adds the 8 partials in the tree (`((c0+c1)+(c2+c3))+...`).
- **Top-k fusion.** It could run in the last CTA overall, which saves a launch and the PDL ramp of a 1-CTA kernel. This is a **guess**: the top-k needs 1,024 threads, so the router CTAs would need that size, or the top-k stays separate.
- **Related engines.** Flux runs the shared expert as an extra `blockIdx.y` slot of the routed launch (`research/flux/repo/.../moe_shared_expert_fused.cu:3-11`). Tandem's reduce does the combine with an insertion sort over 8 ids (`qwen4_sm121.cu:2498-2577`).

### 2.6 Cache hints (item 6)

**What exists.** `ldw` has `L1::no_allocate` only. Atlas measured L1-allocating weight loads at ~8 % more DRAM time (`glm_moe_decode_stream.cuh:6-20`); that part we already do.

**The L2 side:**
- Flux: weights `ld.global.cs.L2::cache_hint` evict_first, scales L1-cached on purpose (`research/flux/repo/kernels/gb10/common/w4a4_decode_roofline_sm120.cu:81-107`).
- Tandem: evict_first only for its 17-32-row tile (`research/engines/tandem/ops/skinny-tiles*.json`, `skinny.cu:19-43`).

**PTX.** `.L2::cache_hint` with `createpolicy` and `.L2::256B` have been in PTX since 7.4, sm_80 (CCCL PTX docs, <https://nvidia.github.io/cccl/unstable/libcudacxx/ptx/instructions/ld.html>).

**Expectation.** At 1-8 rows there is nothing to protect, so expect ~0. At 16-32 rows it protects the x rows that every tile re-reads, unless item 1 removes those re-reads first.

### 2.7 Instruction counts (item 7)

**Per step and lane, the 1..32-row NVFP4 loop** (`prod_core.cuh:204-231`) runs:
- 2 `cvt.e4m3x2` and 4 `prmt` for the scales;
- 16 × (shift + `cvt.u16` + `cvt.rn.f16x2.e2m1x2`);
- 16 `mul.rn.f16x2`;
- then per n8 tile: 2-4 x loads and 4 mma.

**What tile_core already does.** It passes the 4 code bytes as `.b8` operands of one `mov.b32 {b0..b3}`, so F2FP picks the byte and no shifts remain (`tile_core.cuh:60-67`, README `prod:66-68`).

**Is decode bound by this?** No: it reads at 97-100 % of raw at 1-8 rows. This is a latency fix for the router, 16-32 rows and the head.

**`asm volatile`.** `asm volatile` on pure instructions (`mma`, `ldw`) keeps NVVM from moving them; ptxas still schedules, so the gain is a **guess**. `tile_core`'s `mma_s8` is already non-volatile (`tile_core.cuh:52-56`).

**Atlas's alternative** decodes E2M1 by bit placement into bf16 with a prescaled scale, about 5 ALU + 1 HMUL2 per byte pair (`research/engines/atlas-pr483/kernels/gb10/common/bf16mma_dequant.cuh:56-65`). That is no better than our hardware `cvt`.

### 2.8 256-bit loads (item 8)

**PTX.** 8.8 added 256-bit `ld.global{.nc}.v8.b32 / .v4.b64` for sm_100 and up (CCCL docs above). LLVM gates them on `SM100 && PTX88`, a "≥ sm_100" check, so they include sm_120 (<https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/NVPTX/NVPTXSubtarget.h>).

**Our hardware.** `hc/chunk.cu:46` shows it works on sm_121a and halves the sector fetches. It is not confirmed whether the SASS is one 256-bit LDG or two 128-bit ones. Check with `cuobjdump -sass`, which shows `LDG.E.ENL2.256` on Blackwell if native (<https://uliegecsm.github.io/reprospect/api/reprospect.test.sass.instruction.load.html>).

### 2.9 PTX features on sm_121a: what is there (for all items)

The source is the PTX 8.8 family table (<https://docs.nvidia.com/cuda/archive/12.9.2/parallel-thread-execution/index.html>) and the web research of this session. Confirmed for sm_120f:
- `cvt` with `.e2m1x2 / .ue8m0x2`;
- the `.block_scale` mma kinds;
- `setmaxnreg` (our hc README: accepted);
- `ldmatrix .b8`;
- the new `.u8x4/.s8x4` SIMD add/min/max.

Not on sm_120: `tcgen05`/TMEM, `redux.sync.f32`, native FFMA2 (ptxas splits it).

**Limits** (Blackwell tuning guide, <https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html>):
- 48 warps per SM;
- 32 CTAs per SM;
- 64 K registers;
- 128 KB L1+smem, 99 KB per block.

**Memory.** GB10 L2 is 24 MB. Community measurements of GB10 copy bandwidth are 205-230 GB/s. Our engine's 254-280 GB/s is better than any public number found, so the practical ceiling for decode is ~272-280 GB/s, not 273 × 0.85.

## 3. Profiling checklist (each step ≤ 1 minute, through `tools\gpu.ps1`)

### 3.1 Round level: nsys

- **Command:** `nsys profile --trace=cuda --cuda-graph-trace=node` on `batch_probe same N tokens=512` (N = 1 and 8).
- **Per kernel:** exclusive time, bytes / time against 272 GB/s, and the gap between a kernel's end and the next one's first useful work.
- **Overlap:** whether kernel N+1 starts before kernel N ends (PDL co-residency, item 9).
- **Cost:** node tracing adds per-launch overhead, so compare only within one trace.

### 3.2 Kernel level: ncu on one instance inside the graph

- **Command:** `ncu --graph-profiling node --kernel-name regex:<name> --launch-skip <k> --launch-count 3`.
- **Sections:**
  - `SpeedOfLight`
  - `MemoryWorkloadAnalysis` (and `_Tables`)
  - `WarpStateStats`, `SchedulerStats`
  - `Occupancy`, `LaunchStats`
  - `SourceCounters` (we build with `-lineinfo`, root `CMakeLists.txt:24`)
  - `PmSampling`, for the DRAM-throughput timeline inside the kernel, which shows ramp and tail
- **Clock control.** Run once with the default `--clock-control base` (stable cycles) and once with `--clock-control none` (real boost). The README saw ncu's clock at 2.02-2.3 GHz.

**Metrics per item:**

| Metric | What it shows | Items |
| --- | --- | --- |
| `dram__bytes_read.sum.per_second` / `dram__throughput.avg.pct_of_peak_sustained_elapsed` | DRAM rate. First run `ncu --query-metrics` and check the names exist on GB10. Fallbacks: `lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum` × 32 B / duration, or the `mcc__*` metrics the release notes name for GB10B | all |
| `lts__t_sectors_srcunit_tex_op_read.sum` × 32 B ÷ the kernel's weight bytes | The **x re-read factor**: ≈ 1 is ideal, today ~5-8 at 32 rows by our arithmetic | 1, 5 |
| `lts__t_sector_hit_rate.pct` | L2 hit rate | 4, 6 |
| `launch__waves_per_multiprocessor`, `sm__cycles_active.avg` ÷ `gpc__cycles_elapsed.max` | Waves and idle SMs (tail) | 3 |
| `launch__occupancy_limit_{registers,shared_mem,warps,blocks}`, `launch__registers_per_thread` | What limits occupancy (barriers do not show here: use `cuobjdump -elf`) | 9 |
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`, `..._barrier_...`, `..._wait_...` | Stall reasons; source view: which line waits (x loads vs weights) | 1, 2, 7 |
| `smsp__issue_active.avg.pct_of_peak_sustained_active`, `smsp__inst_executed.sum` | Issue load; instructions per byte | 7, 8 |

### 3.3 SASS and resources (no GPU needed)

- `cuobjdump -sass -fun <kernel> <lib>`: count `SHF`, `PRMT`, `F2FP`, `LDG` (128 vs 256 bit) and `HMMA` in the inner loop.
- `cuobjdump -res-usage` / `-elf`: registers, stack, `EIATTR_NUM_BARRIERS`.
- Add `-Xptxas -warn-spills,-warn-lmem-usage` to the kernel families. Only hc and ple have `-Xptxas=-v` today (`src/kern/hc/CMakeLists.txt:5`). A spill then shows at build time; the README found one only by its speed (`moe/README.md:249-250`).

### 3.4 Phase timer inside a kernel (for hc window, router → top-k, MoE stages)

- **How:** `asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));` at phase boundaries, by one thread per CTA, into a debug buffer behind a template flag. Read it back after a graph run.
- **Why:** it works under WDDM and in graphs without ncu, and it shows which phase or CTA is late.
- **Caveat (guess):** the globaltimer resolution may be ~1 us on some GPUs. Then use `clock64()` differences inside a CTA and globaltimer only across CTAs.

### 3.5 Before and after every change

- **Bits:** the existing identity tests (`kern_prod_tests rows`, `k8_tests check`, `kern_moe_tests check`, `kern_hc_tests`, `forward_tests window`) must show 0 differing values.
- **Speed:** A/B interleaved with the base build, medians, as the READMEs do. The run-to-run drift is 5-10 %, so 1-2 % items need several interleaved rounds or the ncu cycle counts.
