# Basalt 0.8.0 prompt experts against Nibbler's (research, 2026-12-16)

What Basalt 0.8.0 does with the routed and shared experts when it reads a prompt, how that compares with Nibbler's
`moe_prompt` stage by stage, and what Nibbler could change. Read only: nothing was built or run for this note. All
Nibbler numbers are from `src/kern/moe/README.md` and `tests/gate/README.md`; Basalt facts are from the source in
`<basalt>-0.8.0` (`src/prefill/moe_fp4*.cu[h]`, `include/basalt/prefill/moe_fp4.hpp`,
`src/models/qwen4exp/prefill/expert_fp4.cpp`, `combine.cpp`, `routing.cpp`, `shared_expert.cpp`, `layout.cpp`,
`load/prefill.cpp`, `serve/loans.cpp`, `cli/options.cpp`) and its docs. Guesses are marked as guesses.

## 1. The answer to the main question: Basalt's prompt experts are single-term W4A4

The path the start log names ("fused flat NVFP4 kernels (GPU-grouped)", `expert_fp4.cpp`) runs both expert products
on `mma.sync ... kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64 ... e2m1.e2m1 ... ue4m3`: FP4 weights times FP4
activations.

- **x (the layer's input)**: rounded once per token (not per (token, expert) pair) into "token planes": one warp per
  row; a per-row FP32 unit g = amax(row) / (6 * 448); per 16 values a UE4M3 scale = E4M3(blockmax / (6 g)); codes =
  E2M1 round-to-nearest-even (satfinite) of v / (scale * g). Dynamic, no calibration, no rotation, no Hadamard,
  one term (the `two` option exists in the same quantizer but this path does not pass it).
- **h (SwiGLU output)**: the gate/up kernel stores h as BF16 (1 KB per (token, expert) slot), then a separate kernel
  reads it back and rounds it with the same rule (per slot row unit amax / 2688, E4M3 per 16, one E2M1 term) into
  per-expert 64-token tiles for the down product.
- **Scales in the epilogue**: the accumulator times the token's g, then the expert's three FP32 tail scales (gate,
  up, down weight_scale_2-style factors) in the SwiGLU; the down output times the h row's g.

This is exactly Nibbler's measured form **a4d** (tests/gate/README.md "M-A": "s = amax of the row / 2688, dynamic"):
KLD 0.056 (95 % bound 0.062), p99 0.81, top-1 decided 0.990: fails every bound of the gate by ~11x. There is no
hidden trick in Basalt's quantizer that Nibbler did not test. Basalt pays for it knowingly: its own precision page
(`docs/precision/qwen4-35b-a3b.md`, "Activations") says prompt reads of 1,024 tokens or more run the experts as FP4
products, "on the long conversations' prompt reads it is KLD 0.0611 against 0.0537 with 16-bit activations, at about
twice the prompt-read speed", and decode never uses 4-bit activations (so Basalt has no prompt/decode identity, A1).
Basalt's measure is milder than Nibbler's gate because its scored rows are decoded with A16; only the prompt's
K/V and recurrent state carry the W4A4 error. Nibbler's gate scores rows computed by the candidate itself and also
checks free generation (a4c: output dNLL +0.013, 1.26 % safe steps lost).

Could another single-term scheme pass? Not by scale tweaks: the gap is ~11x in KLD (a4c by input: x alone 0.040,
h alone 0.031, each 8x over the bound). A Hadamard rotation would need the weights rotated too, and Nibbler has the
experts only as NVFP4 (no BF16 source), so rotating means re-quantizing the weights: a second error. Out.

**What does pass: two FP4 terms.** Nibbler measured it (M-A): a4x2c (two NVFP4 terms, the second rounding the
first's error, the checkpoint's calibrated unit) KLD 0.00076, and k4x2 (the same on a real mxf4nvf4 prototype
kernel, branch pr-moe8 12aaa64) KLD 0.00068, p99 0.0088, top-1 0.99979, free output dNLL +0.0023: **pass**. For
comparison the H4 form Nibbler serves now (W4A8 gate+up, int8 h and int8-transcoded down weights) measured KLD 0.0085,
p99 0.091 as a single candidate (it is in the serving set as a budgeted loss). So k4x2 is **about 12x closer to A16
than what Nibbler serves today**. Basalt itself uses two FP4 terms ("about 8 bits") for the prompt experts of other
models (Inkling 2, Hy4-flash; the `two` planes and a 256-row two-term kernel in `moe_fp4_gemm.cuh`), but not for Qwen4.

## 2. Stage by stage

| Stage | Basalt 0.8.0 (Qwen4, NVFP4 pack, chunk >= 1,024) | Nibbler (`moe_prompt`, serving set, moe_a8 H4) |
| --- | --- | --- |
| Router | BF16 GEMM, router and shared-expert gate in one launch | BF16 tile, gate vector as a 17th 1-row tile; same |
| Top-k, grouping | route kernel, then count / scan / place kernels and a one-block plan (tiles and blocks per expert); no host sync | route (one warp per row) + counts, plan, scatter; graph-captured, no host sync; same |
| x for the experts | FP4 token planes, 1,152 B / token, rounded once per token | MXFP8 rows in lane order, 2,112 B / token, rounded once per token |
| Gate+up product | persistent TMA kernel, own launch | one persistent kernel with down (job list, lag, `qdone` waits) |
| h | BF16 store, separate quantize kernel (re-read), FP4 tiles | int8 h (2^k per 32) written straight from the epilogue: better |
| Down product | persistent TMA kernel, own launch; BF16 output per slot | same persistent kernel; f16 y per slot |
| Combine | folded into the next layer's hyper-connection write (reads the 8 BF16 y rows) | folded into the shared-down tile epilogue (reads the 8 f16 y rows); equivalent |
| Shared expert | int8 rows (W8A8 int8 GEMMs), SwiGLU straight into int8 activations | K8 W8A8 tiles (dense_a8), hs quantised by its own kernel; equivalent |
| Launches per layer | router 1, routing ~5, shared ~3, experts 3 per batch of 128 experts (2 batches: 6), combine 0 | ~8 |

So outside the routed products the two engines do the same things, and Nibbler's h path and fused gate+up/down
kernel are already ahead. The differences are in the routed products (section 3) and in the chunk size (section 4).

## 3. The routed products: Basalt's kernel schedule

Both products on this model's widths take the "TMA expert batch" (`moe_fp4_tma.cuh`; Basalt credits the schedule to
NInfer, Apache-2.0). In my words:

- **One CTA per SM, persistent.** Grid = min(tasks, SM count) = 48. A task = (an expert's token block, a weight row
  tile); a CTA walks tasks with a fixed stride. The row tiles of one token block are consecutive tasks, so the 48
  CTAs of a wave share the block's activations in L2, and an expert's blocks follow each other (its weights stay in
  L2). Experts in batches of 128 per launch (the per-expert tensor maps travel in the kernel parameters).
- **Producer warp + consumer warps, two stages of K = 256, mbarrier full/empty.** Warp 0 produces: lane 0 issues the
  weight tile as one 2-D TMA copy per branch (`cp.async.bulk.tensor`, complete_tx on the stage's `full` barrier;
  a tensor map per expert built on the host per launch), and the 32 lanes gather the activations with 16-byte
  `cp.async` (gate/up: each row's token codes from the token planes by the row's token id; down: contiguous
  64-token tiles of h), arriving on `full` with `cp.async.mbarrier.arrive.noinc`. Consumers wait on `full`, compute
  the whole K = 256 stage, then one lane per warp arrives on `empty` (after `fence.proxy.async`). The consumers issue
  no copies and no address arithmetic for loads.
- **Tiles.** Gate/up: 192 tokens (3 tiles of 64) x (64 gate rows + the 64 up rows of the same outputs), 12 consumer
  warps of 32 tokens x 32 rows per branch (mt = 2, nt = 4 per branch: 16 mma per 64 K per warp), 2 x 49 KB stages.
  Down: 128 tokens x 128 output rows, 8 consumer warps of 64 tokens x 32 rows (16 mma per 64 K), 2 x 36 KB stages
  plus a per-warp staging tile so the BF16 y leave in 16-byte runs. 1 CTA per SM, so up to ~200 registers a thread.
- **Operand roles.** Tokens are operand A (16 tokens x 64 values, `ldmatrix.x4` from a 64-byte-row tile whose four
  16-byte chunks rotate with the row: no bank conflicts), weights are operand B (8 rows): per n8 tile three 32-bit
  shared loads (the block's 4 scale bytes, masked so 0x7F reads as 0, and two code words). The weights stay in the
  pack's in-place NVFP4 blocks: per 64 values 4 scale bytes then 32 code bytes (36 B), so one copy brings codes and
  scales together.
- **Per 64 K a gate/up consumer warp issues about 45 instructions for 16 mma** (2 ldmatrix, 2 scale loads, 24 loads
  and masks for 8 weight fragments): ~3 instructions per mma, and an mma here is k64 (4x the f16 FLOPs). Nibbler's H4
  kernel issues ~11-15 instructions per mma (README: 497 M instructions per 4,096-row stage, issue slots 30-38 %
  busy, tensor pipe 31 %, latency-bound with 2 warps per scheduler, CTA-barrier and data waits).

Basalt's routed time on this machine is not known (no profile; nothing was run). From the structure, a guess: the
single-term kernel is closer to the L2 / memory side than to the tensor side (60 B of shared data per k64 mma at
192 x 128 tiles; this machine's L2-to-SM bandwidth has not been measured in lab/).

Basalt 0.7.1 already had this kernel (diffed: 0.8.0 only splits `moe_fp4.cu` into parts and lets the gate/up
producer copy whole 32-byte sectors). **So Basalt's 32K gain from 0.7.1 (6,421) to 0.8.0 (8,176) did not come from
the prompt experts**; the 0.8.0 changelog's prompt items are attention (split-D tiles past 32,768 cells, the q4_0
gather, nvfp4 K/V prefill). The decode items named in the brief (#2324: on integrated GPUs with <= 64 SMs the decode
expert tiles copy a full-K weight slice per stage with one 1-D `cp.async.bulk` and an evict-first L2 policy; the
window combine as a PDL dependent) are decode-only.

## 4. Chunk size: Basalt reads a 32K prompt in one chunk

`cli/options.cpp`: with no `--prefill-chunk` the chunk is "auto", up to 65,536 tokens, the largest whose buffers fit
in the expert-cache slots it may lend, and `serve/loans.cpp` cuts it to the prompt rounded up to 256 (`request_chunk`);
prompts over the cap start with a 16,384-token head chunk. So Basalt reads 4K in one 4K chunk, 32K in one 32K chunk
(guess: if the lend fits on this machine; the comment says every chunk re-streams every expert of every layer), 128K
in a 16K head plus 64K chunks. Nibbler reads in chunks of 8,192 (`kChunkBuckets`). This fits the shape of the user's
numbers: Basalt is slower than Nibbler at 4K (5,169 vs 6,070) and much faster at 32K (8,176 vs 6,232), Nibbler is
flat. Each chunk reads all experts (18.1 GB, 66.6 ms at 272 GB/s: 8.1 us per token at 8,192, 2.0 at 32,768).

Nibbler's own routed-stage numbers (H4, README "H4 as the default") fit t(N) = 0.72 ms + 0.66 us x N per layer
(4,096 rows 3.43 ms, 8,192 rows 6.14 ms). Extrapolated (a guess beyond 8,192): 30.0 us per token at 8,192 rows,
28.2 at 16,384, 27.3 at 32,768. For the MoE block alone a 32K chunk saves about 2-3 us per token today, more once the
kernel is faster (the fixed per-chunk weight read becomes a larger share). Lending expert memory as Basalt does is
against the memory rule; Nibbler would need its own scratch: `moe_prompt_scratch_bytes` is about 116 KiB per row
(y f16), so a 32,768-row chunk needs about 3.7 GiB for the MoE block (+2.8 GiB over 8,192 rows), plus the other
stages' scratch. Cross-cutting: the other stages' owners should say what a bigger chunk does to them.

## 5. Where Nibbler's MoE time goes (from the README, 8,192 rows, H4)

At 32K Nibbler reads at 6,232 tok/s = 160 us per token. The MoE block (moe_prompt) is 9.18 ms per layer at 8,192
rows = 44.8 us per token (28 %): routed stage 30.0 us (2.01 GFLOP per token over 40 layers, about 67 TFLOPS, 28 %
of the 8-bit tensor peak of 242 TFLOPS), the rest 14.9 us (shared down + combine bound by the y reads about 8 us,
shared gate+up about 3 us, router + routing + plan + scatter about 2.5 us, x quantisation). The y round trip (32 KB
per token per layer, written and read: about 10 us per token at memory speed) is the same in Basalt (BF16 slot rows);
the rank-order combine (A4) needs all 8 exact y, and bf16 y doubled the KLD (README "y as f16"), so it stays.

The floors: tensor time for two FP4 terms or W4A8 = 8.2 us per token at peak (single-term FP4 4.1); expert weight
read 8.1 us per token at 8,192-row chunks, 2.0 at 32,768.

## 6. Ranked changes for Nibbler

Gains are per token at a 32K read (160 us per token today); "stage" = the routed stage.

### 1. Two FP4 terms for the routed experts (k4x2 numerics) instead of H4: prompt and decode

What: x and h each as two NVFP4 terms (the second rounding the first's error, calibrated unit: block-local, so h is
still quantised in the gate+up epilogue as today), both products on `mxf4nvf4` m16n8k64, two mma per 64 K (term 0,
term 1) into one accumulator. The weights go into the mma exactly as stored (lab/mma: codes and E4M3 scales as in the
checkpoint): no transcode LUT, no `prmt`, no per-block FFMA scaling in down. Keep the current persistent kernel
(job list, lag, `qdone`, 4 x 32 warp tiles); one 16-byte B load per n8 tile already holds the two terms' k64 codes,
as it now holds the two k32 halves of MXFP8.

Why faster: same mma count as H4 (equal tensor time), minus the transcode and the down's block-scale FFMAs, which
are what the H4 kernel loses against the "stored" simulation. Measured proxy (README "H4 as the default", the
simulation with weights pre-converted and no transcode): routed stage 3,429 -> 2,998 us at 4,096 rows (-12.6 %),
6,136 -> 4,979 at 8,192 (-18.9 %); E1 (no transcode in h) the same. k4x2 should be at least that fast (fewer weight
bytes than the simulation).

Estimate: stage 30 -> about 24-25 us per token: **-5 to -6 us per token, about +3.5 % at 32K**.
Numerics: changes the bits (both paths together, A1 kept), but **towards A16**: k4x2 KLD 0.00068 against H4's 0.0085
(passes the gate alone; frees most of the experts' share of the cumulative budget, which could pay for something else).
Decode: needs a k4x2 `moe()` kernel (A1). Decode is weight-bound and loses the transcode, so equal to or a little better
than H4 (H4 costs +1.5 to +4.5 % over A16 at 4-32 rows; guess: k4x2 lands near A16). Memory: x 2,304 B per token (now
2,112), h 576 B per slot (now 528); no weight change. Effort: medium. The quantisers and the mxf4nvf4 tile code exist
on pr-moe8 (12aaa64: `p_a4x_kernel`, `a4_term`/`a4_put`, `ExpA4Cfg`); port them into `a8::expert_kernel`'s structure,
write the decode kernel, rerun prompta8q-style emulation tests and the gate.

### 2. The routed kernel on Basalt's schedule (with change 1's numerics)

What: one CTA per SM, persistent; a producer warp that brings each weight stage with ONE bulk copy and gathers the
activation rows with `cp.async`; consumer warps that only compute; two stages of K = 256 behind mbarrier full/empty;
larger tiles (128-256 weight rows x 128-192 tokens) with big register tiles (1 CTA per SM leaves ~200 registers a
thread). Nibbler can do better than per-expert tensor maps: it lays the weights out itself at load, so it can store
each (expert, 128-row tile, 256-value K stage) with codes and scales in fragment order as one contiguous run and copy
it with a 1-D `cp.async.bulk` (no maps, no host encoding; decode kernels must then read the same layout: one copy of
every weight).

Why faster on 48 SMs: the tensor pipe is 31 % busy because the warps wait (CTA barrier every 2 steps of 64, data,
transcode chains) with only 2 warps per scheduler. K = 256 stages cut the waits per K by 4x; a single-instruction
weight copy takes the copy work off the consumers; 192-token tiles feed each weight byte to 3x the tokens of today's
64-column tiles (less shared and L2 traffic per FLOP). Nibbler's earlier producer-warp try (README, branch pr-moe-pipe)
was slower, but it differed in each of these points: one warp issued every 16-byte `cp.async` (8 KB per 64-K stage),
stages of K = 64, 9 warps at 2 CTAs per SM (96 registers a thread), 64-column tiles.

Estimate (a guess): tensor pipe 31 % -> 50-60 %: stage about 14-17 us per token after change 1: **another -8 to
-10 us per token (+5 to +6 %)**. Exact (same per-output K chain as change 1). Decode: unaffected except the weight
layout. Memory: none. Effort: high. Measure first (one lab program, one number): the L2-to-SM bandwidth with 48 SMs
reading an L2-resident buffer. It decides the tile size: at 60 % tensor use two-term tiles of 128 x 128 need about
0.9 TB/s of shared data.

### 3. 128-column token tiles in the current kernel (cheap step towards 2)

What: a job of 128 weight rows x 128 tokens where an expert has the rows (avg 256 rows per expert at 8,192-row
chunks), as the README lists under "not tried yet". Why: halves the weight shared-memory traffic and (for H4) the
transcode per mma. Estimate (guess): 5-10 % of the stage, 1.5-3 us per token; smaller with change 1 (no transcode
left to halve). Exact. Effort: low-medium (register budget: today 208-255 registers at 2 CTAs per SM, so probably
1 CTA per SM, which is change 2's direction anyway).

### 4. Bigger prompt chunks (16K / 32K buckets)

What: read a long prompt in chunks of 16,384 or 32,768 rows, as Basalt does (auto up to 65,536). Why: every chunk
reads all 18.1 GB of experts; fewer partial column tiles and fewer per-chunk tails. Estimate: MoE block -2 to -3 us per
token at 32K with today's kernel (extrapolated from 4,096 and 8,192 rows), more after changes 1-2 (the weight read
becomes the floor: 8.1 -> 2.0 us per token). Exact (chunk reads are already identical across sizes). Memory: about
+2.8 GiB for the MoE scratch alone at 32,768 rows (116 KiB per row), plus the other stages'. Effort: medium, and not
mine alone (graphs per bucket, every stage's scratch, interleaving with decode rounds).

### 5. Not worth taking from Basalt

- Single-term W4A4 (fails the gate by ~11x; section 1).
- h through BF16 and a separate quantize kernel; separate gate+up and down launches; per-launch host-built tensor
  maps; experts in batches of 128 per launch: Nibbler's epilogue quantisation and single persistent kernel are better.
- Combine in the next layer's hc read: Nibbler already folds it into the shared-down epilogue; same bytes.
- Router, routing and shared expert: the same forms in both (BF16 router, GPU grouping, W8A8 shared). Together about
  6 us per token; the router tile runs at about 25 TFLOPS and could be faster, but the gain is under 1 us per token.

### Summary of the estimate

Changes 1 + 2 + 4 together (guesses compounded): routed stage 30 -> about 13-16 us per token, MoE block 45 -> about
28-31, a 32K read 160 -> about 143-146 us per token, **about 6,850-7,000 tok/s**. That is roughly 15-17 of the ~38 us
per token between Nibbler (6,232) and Basalt 0.8.0 (8,176) at 32K. Basalt's remaining expert advantage after that
would be its single-term FP4 (about 4-5 us per token more, at a quality cost Nibbler's gate rejects); the rest of the
gap is outside the experts (Basalt's 0.7.1 -> 0.8.0 gain at 32K came from attention, not experts).
