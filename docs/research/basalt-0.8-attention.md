# Basalt 0.8.0 prompt attention against Nibbler's (2026-12-16)

This note compares how Basalt 0.8.0 and Nibbler handle prompt attention in the ten full-attention layers of
Qwen4-35B-A3B: block scores, selection, the attention kernels, the KV append and the KV format. It ends with a ranked
list of changes for Nibbler. It is a read-only study. Nothing was built or run, and every speed figure for a change is
an estimate made from the numbers already measured, listed in section 5. Basalt's ideas are described in my own words;
none of its code is copied.

Sources: Basalt 0.8.0 at `<basalt>-0.8.0` (`src/models/qwen4exp/prefill/qsa.cpp`, `prefill/layout.cpp`,
`kernels/qsa_prompt_union*.cu*`, `kernels/qsa_select*.cuh`, `kernels/qsa_topk_part.cu`, `kernels/kv_q8.cu`,
`include/basalt/models/qwen4exp/kernels/qsa*.hpp`, `docs/changelog/0.7.2-0.8.0.md`), and `git log v0.7.1..v0.8.0` in
`<basalt>`. Nibbler: `src/kern/qsa/qsa.cu` and its README, `src/engine/README.md`, `tests/gate/README.md`,
`docs/spec/03-attention-qsa.md`, `docs/spec/12-basalt-prefill-cache.md`, `docs/design/00-architecture.md`.

## 0. Main findings

1. **Basalt 0.8.0's prompt attention on int8 KV is almost the same as 0.7.1's.** Three changes since then affect the path
   we run: the union cap went from 1,280 to 2,048 groups (in 0.7.3), tiles whose last query sees more than 32,768 cells
   now go to split-D (0.8.0, #2421), and a fix reads a broken int8 group as zero. #2605 (NVFP4 KV) and #2040/#2047
   (q4_0 gather) do not apply to `--kv int8`. The union kernel, split-D, the BF16 scorer and the partitioned top-k all
   date from 2026-12-04/05 and were already in 0.7.1. So most of Basalt's gain from 0.7.1 to 0.8.0 (32K: 6,421 to 8,176
   tok/s in the app; 7,236 / 7,624 in the skill's own runs) came from outside attention.
2. **The gap is not mainly a long-context effect.** Fitting a fixed cost plus a cost per token to the app's numbers
   (section 1) gives Basalt 0.8.0 about 112 us per token from 4K to 32K and 142 us per token from 32K to 128K. Nibbler
   gives about 160 and 175. Basalt's 4K figure is low because of a fixed cost of about 0.3 s per read (the fit's
   intercept; its spec 12 also notes a fixed 123-225 ms per read). That is what makes the gap look as if it opens at
   32K. Nibbler is about 45 us per token slower **at every context**, and its cost grows with context *less* than
   Basalt's. This is a deduction from two-point fits, not a measurement.
3. **Attention is about a third to a half of that 45 us per token gap (estimate).** `prompt_sel` (each selecting row reads
   its own 2,051 BF16 cells; L2-bound at about 78 % of the L2 peak) costs 24 us per token at 32K. The same bytes model
   gives Basalt about 8 us per token at 32K or less (union tiles of 8 queries, int8 cells, single FP16 MMAs) and about
   12-13 us per token above 32K (split-D: each query's own int8 cells). Selection costs are similar on both sides.
4. **The biggest attention lever is to make Nibbler's int8 KV (`kv8`) pay in `prompt_sel`.** kv8 already passes the
   quality gate, is exact (decode and prompt give the same bits), and halves the bytes. It was not adopted because the
   kv8 `prompt_sel` became issue-bound: 107 instead of 65 warp instructions per (cell, kv head), at 255 registers and
   8 warps per SM. Basalt's split-D shows what an issue-light structure looks like: 16 warps per SM, the head dimension
   split between paired warps, pair barriers instead of CTA barriers, a cheap int8 decode, and single FP16 MMAs. If
   Nibbler's kv8 kernel reaches the byte bound, `prompt_sel` falls from about 24 to about 12 us per token. That is
   about +7-8 % on 32K reads (6,232 to about 6,700 tok/s) and +8-9 % on 128K (5,826 to about 6,350). It also doubles
   KV capacity and speeds up multi-request decode at long context.
5. **Do not copy Basalt's numerics shortcuts as they are.** Basalt rounds index scores to BF16 (the selection can move
   at near-ties), still uses the cell-count selection (`min(T, 2051)` cells, a misreading of the reference: spec 03
   8.2), and its union tiles make a query's bits depend on its neighbours. Its one shortcut worth weighing is
   **single-pass q and P at the reference's own precision** (q and P rounded once to 16 bits, one MMA instead of the
   hi/lo pair). To keep F4 it must be applied to the decode and prompt kernels together, and it has to pass the gate.

## 1. What the end-to-end numbers say

Read times from the app's tok/s (4,096 / 32,768 / 131,072 tokens), fitted as time = X + c x tokens:

| engine | 4K | 32K | 128K | X (fixed) | c from 4K to 32K | c from 32K to 128K |
|---|---|---|---|---|---|---|
| Basalt 0.7.1 | 5,845 | 6,421 | 6,243 | 0.07 s | 154 us | 155 us |
| Basalt 0.8.0 (app) | 5,169 | 8,176 | 7,294 | 0.33 s | 112 us | 142 us |
| Basalt 0.8.0 (skill's runs, 31K / 133K) | - | 7,236 / 7,624 | 7,156 / 6,819 | - | about 131-138 us average | about 140-147 us average |
| Nibbler (2026-12-10) | 6,070 | 6,232 | 5,826 | 0.02 s | 160 us | 175 us |

- Above 32K Basalt's cost per token rises by about 30 us. Part of that is its own switch from union tiles to split-D
  (section 2.4). Nibbler's rises by about 15 us. So deep context is not where Nibbler falls behind.
- Nibbler is about 45-50 us per token slower from 4K up. Attention is only part of that. Not my area, but visible in the
  sources: Basalt reads in equal chunks of up to 16,384 tokens, so the routed experts' roughly 20 GB of weights are read
  once per 16K tokens instead of once per 8K (spec 12 2.2; about 4.5 us per token at 272 GB/s). Basalt also solves the
  GDN recurrence in closed form per 16 tokens, about 2 % of a read by its own table, while Nibbler's GDN is 46.6 us per
  token in the 2026-12-09 profile.

## 2. How Basalt 0.8.0 reads prompt attention for Qwen4 on this machine

The path taken with `--kv int8` on sm_121 follows from the source: `qsa_bf16_layout()` is true for int8 KV without
rotation, `tc_device_ok()` is true for compute capability 8 and up, and `qsa_block_scores_bf16_ready()` needs about 35 KB
of shared memory. This was not confirmed from a log.

### 2.1 Projections, KV append, indexer append (per chunk of up to 16,384 tokens)

- One int8 product gives q_full (queries and gates), K and V as **BF16 rows**. The indexer's two products give f32 rows.
  Separate kernels then apply norm and rotation to K, append K and V to the cache, apply norm and rotation to q
  (written as BF16) and to the index queries, and append the index keys in three launches per chunk.
- int8 KV format: one int8 code per value, plus an **fp16 scale per 64 values** (about amax / 127, clamped to stay
  finite). Pages hold 4 cells, which is one index group. Per cell and kv head: 256 + 256 bytes of codes plus 4 + 4 fp16
  scales = 528 B.

### 2.2 Block scores: BF16 tensor cores, one pass

- A CTA of 256 threads holds 32 queries x 4 index heads as BF16 A fragments and walks stripes of 64-group stages. The
  f32 group keys are converted to BF16 into double-buffered shared memory. MMA is m16n8k16 BF16 with f32 accumulation.
  ReLU is applied per head and the heads are summed by shuffles. The scale 1/sqrt(128) is dropped (order-neutral). The
  grid holds about 4 CTAs per SM, with each CTA covering at least 8 stages.
- The tail group (the open group) gets a fixed +1e9 from a small separate kernel. This belongs to the cell-count rule
  (section 3).
- Up to 4,096 queries go into one scoring call, with a row stride equal to the last query's group count, so that a
  call's scores stay at or below 24 MB and in L2 between the scorer and the top-k. On this 24 MB L2 that is the whole
  cache.
- Two other scorers exist, a 3xTF32 one and a two-pass TF32 one with a proven bound. On this GPU they run only if the
  BF16 scorer declines, which it does not.
- Cost: 512 multiply-adds per (query, group) on tensor cores, plus 4 B of score written and read per (query, group).
  Linear in context.

### 2.3 Top-k: partitioned radix select

- The group scores are cut into partitions of 4,096 groups. Each partition keeps its best 513 groups (512 plus the
  group that supplies the extra cells). Then merges read 16 candidate lists per CTA, in as many levels as the context
  needs. Ties go to the lower index. It returns `min(T, 2051)` cells in ascending order.

### 2.4 Attention: union tiles up to 32K cells, split-D beyond

**Union tile** (a tile of 8 adjacent queries, if the tile's union holds at most 2,048 groups and its last query sees at
most 32,768 cells):

- A setup kernel builds the union of the 8 selections in ascending group order, using a bitmap in shared memory and
  32,768-group windows. Each union group carries one membership byte per cell, with a bit per query. If the tile is too
  wide or too deep, it is marked for split-D.
- Attention kernel: one CTA per (tile, kv head), 8 warps, **one warp per query**, 1 CTA per SM. A stage holds 64 union
  cells. Int8 codes go into shared memory with 16-byte async copies, then a decode step turns them into fp16 in shared
  memory: a magic-number byte permute, a packed subtract, and a packed multiply by the fp16 scale. QK uses one FP16 MMA
  per k-step, with the 8 heads of the warp's query as the MMA's N. Cells the query does not own are masked to -inf, and
  a warp skips a stage that holds none of its query's cells. The softmax runs online in the log2 domain with
  `ex2.approx`. P is rounded to fp16, and PV is one FP16 MMA. Cell lookups for the next stage are fetched one stage
  ahead.
- The epilogue applies the sigmoid gate and writes the gated rows as fp16. The last CTA of a row also writes the row's
  int8 image for the int8 o_proj, so no separate quantize pass is needed.
- Bytes: the union of 8 queries holds about 1,000 groups at 16K by Basalt's own measurement (max 1,919). Nibbler measured
  1,234-1,480 groups at 28K-125K. Per query that is about 1/3 of its own selection, so roughly 6-8x fewer bytes than
  Nibbler's BF16 per-row read. Tensor work per query is about 2.5-3x its own cells (masked cells are computed too), at
  single precision.

**Split-D** (each query alone, for tiles past the cap or past 32,768 cells; since 0.8.0 that is every tile of a read
deeper than 32K):

- One CTA per (query, kv head), 256 threads, **2 CTAs per SM** (shared memory kept under 49 KB, registers capped at 128
  by the launch bounds), so 16 warps per SM.
- The 8 warps form 4 "sequence" pairs. Each pair owns 16 cells of a 64-cell stage end to end: it loads their codes,
  decodes them, and runs QK and PV on them. Within a pair, each warp handles one half of the head dimension (128 dims):
  it decodes its half of K, computes partial QK logits over its half, and swaps partials with its partner through the
  shared memory of the K slice it has just used. Then each warp accumulates its half of the output dims in PV. Pairs
  sync with 64-thread named barriers, never the whole CTA. Cell and page lookups are issued two stages ahead.
- Each pair keeps its own running softmax over its 16-cell slices. The four pairs' states are merged once at the end.
  q is held as fp16 fragments for half of D only (16 registers).
- Bytes: the query's own 2,051 cells as int8, about 2.2 MB per (query, layer) over both kv heads.

**How the cost scales:** scores and top-k are linear in context and run on tensor cores plus L2. Attention is constant
per query once T > 2,051, but it costs more past 32K, where split-D (own cells) replaces the cheaper union walk.

## 3. Basalt's math against the reference (`modeling_qwen4_moe.py`)

| step | reference | Basalt 0.8.0 prompt path | verdict |
|---|---|---|---|
| Which cells | 512 whole groups + (T mod 4) tail cells (2,048-2,051) | `min(T, 2051)` cells: tail forced in with +1e9, then whole groups, then 1-3 cells of a 513th group (`qsa.hpp` selection width, top-k `KMAX = 513`) | **differs** (the misreading of spec 03 8.2, still present; moves a layer's output by 0.1-0.2 % median, up to 9 %) |
| Index scores | f32 from BF16 iq and BF16 group keys | BF16 operands (f32 keys rounded), f32 accumulate, no 1/sqrt(128) | close to the reference's dtypes, but a different summation; near-ties at the cut can select differently |
| Ties | undefined | lowest index | a choice |
| q, K, V | BF16 | q as BF16 rows (passed to the MMA as fp16); K, V int8 x fp16 scale, rounded to fp16 on decode | int8 KV is lossy (Basalt's docs give KLD +0.0016) |
| QK, softmax, PV | eager: BF16 products, f32 softmax rounded to BF16, BF16 sum; sdpa: backend | FP16 MMA with f32 accumulation, `ex2.approx`, P in fp16 | approximates; at least as fine as the eager path |
| Bits per query | - | depend on the tile (union) and on depth (union vs split-D); prompt differs from decode | not reproducible across paths |

## 4. Nibbler's matching code, stage by stage

| stage | Nibbler (`src/kern/qsa`) | Basalt 0.8.0 | difference that matters |
|---|---|---|---|
| Chunk | 8,192 rows when reading alone (4,096 beside decoding) | up to 16,384 rows | outside attention; weight amortisation (section 1) |
| q, K, V in | f32 rows from the products; `prep` (one kernel): norm, rotation, K/V cells, index queries, raw index keys, group keys; 0.72 ms per 4,096 rows per layer (about 1.8 us per token) | BF16 rows; separate norm/rope, append and indexer kernels | Nibbler is fused but reads f32 (twice the bytes) |
| KV format | BF16 by default; kv8 (int8 x a power-of-two scale per 64, exact to bf16) passes the gate, not served | int8 x fp16 scale per 64 (in our run) | Nibbler's benchmark ran BF16 KV, so twice Basalt's bytes |
| Scores | `bound`: f16 MMA lower bound per (row, group) with a proven error, 256-row tiles | one BF16 MMA pass | similar tensor work; Nibbler's is exact |
| Selection | `pick`: radix on the bounds, exact f32 scores for about 58-110 uncertain candidates per row; exactly the reference rule | partitioned radix over BF16 scores, cell-count rule | Nibbler's is exact; at 128K its per-row gather (17.8 us per row, one 1,024-thread CTA per SM) is its slowest part |
| Attention, selecting rows | `prompt_sel`: one CTA per (row, kv head), 4 warps, 255 registers, 2 CTAs (8 warps) per SM; 64-cell chunks in the row's own order (33 chunks: 32 x 64 + 3); q and P split hi/lo (2 BF16 MMAs each); accurate `expf`; 5-6 CTA barriers per chunk; one 16 KB piece in flight | union of 8 (≤32K) or split-D (>32K): 16 warps per SM, single FP16 MMA, `ex2.approx`, pair barriers | 2x bytes (BF16 vs int8), 2x MMAs, half the warps per SM |
| Gate, o_proj input | in the epilogue (bf16 or f16 rows) | in the epilogue (fp16 rows plus the int8 image) | same idea |
| Bits | prompt = decode = any window (F4) | none of that | Nibbler's constraint on every change below |

## 5. A cost model for the selecting-row attention

Measured (Nibbler, `src/kern/qsa/README.md`, `tprompt 32768`, one 4,096-row launch of one layer): BF16 11.0 ms, kv8
10.9 ms; L2 sectors 544M vs 284M (17.4 vs 9.1 GB); instructions 1.10G vs 1.80G.

| quantity | Nibbler BF16 (now) | Nibbler kv8 (now) | Nibbler kv8 at the byte bound (target) | Basalt split-D, int8 (estimate) | Basalt union, int8 (estimate) |
|---|---|---|---|---|---|
| bytes per (row, layer) | 4.2 MB | 2.13 MB | 2.13 MB | 2.17 MB | about 0.7 MB |
| per token (10 layers) | 42 MB | 21 MB | 21 MB | 22 MB | about 7 MB |
| warp instructions per (cell, kv head) | 65 | 107 | about 60 or fewer (needed) | unknown, lower (single MMA, cheap decode) | unknown |
| tensor work per token | about 0.67 GFLOP (hi/lo) | same | same, or about 0.34 with single-pass | about 0.34 GFLOP | about 0.8-1.0 GFLOP |
| us per token | 24-26 (measured) | about the same (measured) | **about 12-13** (at the achieved BF16 rate, 1.6-1.7 TB/s) | about 12-13 | about 8 (tensor-bound, guess) |

- The achieved L2 rate (about 1.6-1.7 TB/s) is derived: 17.4 GB per 11 ms in ncu, and 78 % of L2 peak in the engine.
- The kv8 kernel moves 9.1 GB in 10.9 ms: 0.84 TB/s, half of what L2 gives the BF16 kernel. It is held back by issue
  and latency, not by bytes. 1.8G instructions in 10.9 ms is about 165 G warp instructions per second. That is far below
  48 SMs x 4 schedulers x the clock, so with 8 warps per SM most cycles have nothing ready to issue.
- Tensor-pipe estimate: per (row, kv head), 33 chunks x 256 m16n8k16 MMAs (hi/lo for QK and for PV) x 4,096 FLOP; at
  about 100 TFLOPS (design doc: 98-124) that is 5.5-6.8 us per token. The measured tensor pipe was 25 % busy, which
  fits.

## 6. Ranked changes for Nibbler

### R1. A kv8 `prompt_sel` that reaches the byte bound, then serve kv8 (exact; recommended first)

**What.** Keep the arithmetic: the same 64-cell chunks in the row's own order, the same MMA chains, the same merge. Rebuild
the kv8 kernel so it does about half the instructions per cell and keeps twice the warps busy:

- (a) **More warps per SM.** Today q's hi/lo fragments (64 registers) and the full-D accumulators hold 255 registers,
  which allows 8 warps per SM. Options: keep q in shared memory and load it per k-step with ldmatrix; or split the head
  dimension between two warps and pass the QK accumulator from the first half's warp to the second through shared
  memory. The MMA takes any starting accumulator, so continuing the chain in another warp gives the same bits. Target:
  at most 128 registers, 16 warps per SM, as in Basalt's split-D.
- (b) **Fewer barriers.** Give each group of warps work that only it syncs on, using named barriers for 64 or 128
  threads. Per-chunk results (m_z, l_z, o_z) depend only on the chunk, so two warp groups can compute chunks z and z+1
  at the same time, as long as the merge still runs in ascending order. The decode merge kernel relies on the same
  property today, so this changes no bit.
- (c) **A cheaper exact decode.** Now 16 PRMT + 16 FFMA + 8 F2F per 16 values (2.5 per value). For example, store
  sign-magnitude codes so that a bf16 magic number (128 + |c|) and one packed bf16 FMA by 2^e give |c| x 2^e exactly
  (bf16 has f32's exponent range, so a power-of-two scale is always exact), with one logic op for the sign: about 1.5-2
  per value. This changes the kv8 format, but kv8 is not served yet, so nothing stored has to be converted. Check that
  `fma.rn.bf16x2` is what ptxas emits on sm_121a.
- (d) **Fewer load instructions.** The 16-byte `cp.async`/`ld.global` with per-piece swizzle arithmetic is a large part
  of the remaining instructions (my count: about 20 of the 65 per cell in BF16). Rows are contiguous (256 B of codes
  per cell and head). Bulk copies (`cp.async.bulk` into padded rows, which removes the need for the swizzle) or 4-cell
  group copies would issue a few instructions per cell instead of 16-32 per warp. Look the cells up two chunks ahead
  (Basalt does two stages; Nibbler one).

**Why it is faster on 48 SMs.** BF16 `prompt_sel` is already at about 78 % of L2 peak, so the only large saving is fewer
bytes. kv8 halves them, and the kernel is not limited by its own launch shape (16,384 CTAs per 8,192-row chunk).

**Gain (estimate).** 32K: `prompt_sel` 24 to about 12-13 us per token, which saves 11-12 of about 160 us: +7-8 %
(6,232 to about 6,700 tok/s). 128K: more rows select, and a lower L2 hit rate favours fewer bytes, so it saves about
12-16 us of about 172: +8-9 % (5,826 to about 6,350). 4K: about +1-2 %. With R2 on top, add 1-3 us.

**Numerics.** Exact. kv8 already passed the gate as a single change (KLD 0.00037, ΔNLL −0.0007), and both cumulative
rows pass against F (S + kv8; S + D2 + E2 + H4 + kv8). Steps (a), (b) and (d) keep every bit. Step (c) keeps the
values: the same decoded numbers, so the same MMA inputs.

**Decode and memory.** kv8 halves KV memory (21,760 to 11,680 B per token, capacity 1.86x). Decode attend at long context
is faster (100K, N 8: 140 to 87 us per layer). At position 490 a round is 0.1 ms slower (0.5 %), so re-measure the
user's speed test before turning it on. No second copy of anything.

**Effort.** Medium. One kernel, with the existing tests: `prompt` identity against `forward`, `tprompt`, and the
twin/cmpdump harness. Decode `attend<true>` would gain from (c) as well.

### R2. Single-pass q and P at 16 bits, `ex2`-based exp, in decode and prompt together (numerics change)

**What.** Round q once to bf16 (the reference's own dtype for q) and P once to 16 bits, instead of the hi/lo pairs. That
is one MMA per k-step for QK and for PV instead of two. Use `ex2.approx` with log2(e) folded into the scale instead of
the accurate `expf`. To keep F4, apply it in `attend`, `prompt_dense` and `prompt_sel` together, and in any other kernel
whose bits must match these. Optionally take q from the product epilogue as bf16 rows, which halves `prep`'s input bytes
(about 0.5 us per token, a guess).

**Why.** It halves tensor work and q's registers (64 to 32, or 16 with R1a's split), and removes split2/mov_t work per
tile. That is what makes R1 easier to bring to the byte bound.

**Gain (estimate).** On its own with BF16 KV: 1-3 us per token at 32K (the kernel is L2-bound). Together with R1 it
probably accounts for 3-6 of R1's 11-12 us (a guess: the share of the issue budget the second MMA, the splits and expf
take).

**Numerics.** It changes bits against today's build, but every path still agrees with every other. q in bf16 and P in
16 bits is the eager reference's own precision, and Basalt runs coarser numerics with KLD in the 0.07 range. The risk
for the gate is low, but it has to be measured. The cumulative budget is mostly used already (the serving set measured
0.0170, upper bound 0.0207, against F's ids: `tests/gate/README.md`), so this is the item that needs a careful gate run.

**Decode.** A small gain (fewer MMAs in `attend`). Memory: none.

**Effort.** Low-medium: kernel edits plus a gate run.

### R3. Partitioned selection at long context (exact; small)

**What.** At 128K, `pick`'s per-row gather (loading the row's 64 KB of f16 bounds and running the radix rounds,
17.8 us of about 26 us per row) runs in one 1,024-thread CTA per row. Cut the bound array into partitions handled by
several CTAs (or a small cluster) per row, each keeping its top candidates by the same proven rule, then merge. Basalt's
4,096-group partitions keep 513 each and merge 16 lists per CTA. The idea of partitioning carries over; the rule Nibbler
keeps (lb and U bounds, exact rescoring) must stay its own.

**Gain (estimate).** 128K: 1-3 us per token. 32K: about 0.

**Numerics.** Exact (the same selection). **Effort.** Medium.

### R4. A tidier chunk plan (needs a matching decode change; small)

A selecting row has 2,048 + m cells, so the 33rd chunk holds only 0-3 cells but pays a whole chunk's barriers and merge.
Folding them into chunk 32 (up to 67 cells, a fifth partial tile) saves about 3 % of `prompt_sel` (about 0.7 us per token).
It changes the merge order, so decode `attend`/`merge` must change with it. Do it only together with R1 or R2.

### R5. Not recommended: a union walk over neighbouring rows

- **Exact form** (K and V of a group loaded once for R rows, each row gathering its own cells from shared memory with
  per-lane ldmatrix addresses): a row's 64-cell chunk spans about 30 union groups for R = 4 (p99 64-70) and more for
  R = 8. Its K and V must stay resident until the chunk's maximum is known, which takes 60-170 KB per CTA against 99 KB
  per SM. Nibbler's own simulation found 0.62-0.70 of today's bytes with 35-45 % of chunks falling back. I agree with
  its verdict.
- **Basalt's inexact form**: worth it only with single-pass MMAs (it computes masked cells too, 2.5-3x the tensor work),
  and only at or below 32K. Basalt itself drops it past 32K. After R1 + R2 it would save at most about 3-4 us per token
  at 32K and nothing at 128K, and it would give up F4 for attention (the precedent is `prompt_k8`). Not worth that.

### Not to copy

- The BF16 index scorer: Nibbler's two-pass is exact at similar cost.
- The cell-count selection (`min(T, 2051)` cells).
- int8 KV with an fp16 scale (the decode rounds). Nibbler's power-of-two scale is exact.
- Union bits that depend on the tile.

## 7. What was not verified

- Which Basalt kernels actually ran on this machine is derived from the source conditions, not from a log or a profile.
- Every us-per-token figure for Basalt's kernels is a bytes-and-FLOP estimate. None was measured here.
- The section 1 fits use two or three points per engine and assume a constant fixed cost. Basalt's 4K figure may include
  its short-read folding or its warm-up; the skill's own 31K/133K runs are lower than the app's 32K/128K.
- The estimate that `prompt_sel` kv8 reaches the byte bound assumes the BF16 kernel's achieved L2 rate (1.6-1.7 TB/s)
  carries over. Whether 16 warps per SM pushes L2 above 78 % is untested.
- `fma.rn.bf16x2` for R1c and bulk copies on sm_121a under WDDM: not checked on this machine.
- R2's quality cost is unknown until a gate run.
