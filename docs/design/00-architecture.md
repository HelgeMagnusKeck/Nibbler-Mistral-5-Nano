# 00 - Architecture of the FP4 engine

The design engineers build from, milestone by milestone. It is a decision document: every decision says WHAT is
built, WHY (with the measured number or the spec section it rests on) and HOW it is tested. Facts about the model
are in `docs/spec/` and are not repeated; measurements are in `lab/*/README.md`. Where this document and a spec
disagree about the model, the spec wins; where they disagree about the engine, this document wins until it is
changed.

Status: written 2026-12-08, before any engine code. Numbers marked "est." are estimates from the byte model of
section 1, not measurements; each one names the milestone that measures it.

Sources cited as: `S01 4.2` = `docs/spec/01-forward.md` section 4.2; `L:mma`, `L:stream`, `L:graph`, `L:memory`
= `lab/<name>/README.md`; `I3` = idea I3 of S11 9; `D8` = design idea D8 of S12; `AGENTS` = the project's AGENTS.md.

Contents

1. Targets and the byte model
2. The five fixed decisions (F1-F5)
3. Exact arithmetic: one result per row, whatever the window (A1-A5)
4. Precision plan and the quality gate (A6-A8)
5. Placement and memory budget (A9, A19)
6. The decode round (A10-A12)
7. DFlash 2 integration and the window policy (A13)
8. Acceptance, sampler and random numbers (A14)
9. Output head (A15)
10. Prompt path (A16)
11. Conversation cache (A17)
12. Parallel requests (A18)
13. Speed model per stage
14. Module layout and interfaces (A20)
15. Milestones M1-M7
16. Left out on purpose
17. Open risks
18. Decision index

---

## 1. Targets and the byte model

Decode on this GPU is a memory-read problem. Every design choice below is judged by bytes read per emitted token,
then by the time that is not weight bytes (launches, host trips, serial chains).

| Measured fact | Value | Source |
| --- | --- | --- |
| Read rate, cudaMalloc in the share | 279-283 GB/s (272 in AGENTS) | L:memory |
| Read rate, kernels in one graph with PDL, N = 1..8 rows | 286-297 GB/s (K0, K1, K3, K3F) | L:stream |
| Head 248320 x 2048 with K3 | 1014 us at N = 1, 1120 us at N = 16 (277-284 GB/s) | L:stream |
| Read rate, cudaHostAlloc(Mapped) | ~240 GB/s; device + host share one ~257 GB/s limit | L:memory |
| Usable dedicated memory in the 32 GiB share | ~29.7 GiB | L:memory |
| Bytes per token as shipped, one row | 4.84 GiB (linear attn 1.88, head 0.95, HC + router + other 0.72, full attn 0.53, routed experts 0.53, shared expert 0.24) | AGENTS |
| Drafter round, as shipped | 0.509 GiB own + 0.947 GiB target head = 1.456 GiB | S08 7.1 |
| Basalt 0.7.1 to beat | 140-154 tok/s writing, 240-268 rewrites, ~6,500 tok/s reading, 335 tok/s with 4 requests | AGENTS, S11, S12 |
| Model card acceptance length (AL) | 4.664 greedy, 4.354 sampled, 3.91 coding | S08 |

Byte model of one decode round (one slot, W window rows, k kept):

```
T_round(W) = (B_dense + B_experts(W) + B_draft + B_state) / 280 GB/s  +  t_fixed
B_dense      = all non-expert weights incl. the head, read once for all W rows     (4.63 GB as shipped)
B_experts(W) = 40 layers x E_union(W) x 1.769 MB                                  (E_union(1) = 8)
E_union(W)  <= 256 x (1 - (1 - 8/256)^W)    (independent routing; real routing overlaps more)
B_draft      = drafter own weights + head pass for 7 rows                         (1.56 GB as shipped)
B_state      = GDN state read twice, written once: 3 x 65.9 MB                    (0.20 GB)
t_fixed      = host round trip + tail effects, target < 0.1 ms                    (L:graph: 7.7-9 us median)
tok/s        = AL_eff / T_round
```

Every decision in this document either removes bytes from one of these terms or keeps `t_fixed` near zero.

---

## 2. The five fixed decisions (F1-F5)

These are decided by measurement. They are recorded here so nobody re-opens them without a new measurement.

### F1. Decode matmuls on 4-bit weights use K3

- **What.** K3: each warp loads FP4 weights in fragment order, decodes them to f16 in registers with
  `cvt.rn.f16x2.e2m1x2`, multiplies by the E4M3 block scale in f16 (exact: at most 6 significant bits, S05 4.2),
  and runs `mma.m16n8k16` f16 x f16 -> f32 on f16 activations. `weight_scale_2` is applied once to the f32 output.
  K1 (`mxf4nvf4`, FP4 x FP4) is the prompt-reading kernel and only under the condition of A5.
- **Fragment order.** At load, each matrix is permuted so that one 16-row x 64-value tile is 512 contiguous bytes
  and lane l's 16 bytes are its `{a0, a1, a2, a3}` registers:
  `addr(tile, s, l) = Wf + ((tile * (K / 64) + s) * 32 + l) * 16`. Scales get the matching order.
- **Why.** K3 reaches 102-104% of the read ceiling at N = 1..16; `cvt` has 8.5x the needed rate, a decode table is
  slower; K1 brings no decode speed (all kinds issue one mma per 16 clocks per scheduler and decode is read-bound)
  (L:mma, L:stream). Checkpoint bytes go into the mma as stored; subnormal E4M3 scales are exact (L:mma).
- **Test.** `tests/kern/k3_exact`: K3 product of random fragment-ordered matrices against a host f64 product of the
  decoded weights and f16-rounded activations; error within the mma's truncation bound; plus a bandwidth line
  (GB/s per N = 1, 2, 4, 8, 16) that must stay >= 95% of the L:stream numbers.

### F2. Placement: one arena in the share, weights first, verified

- **What.** All weights, KV and states are `cudaMalloc` memory inside the GPU share. The weights are allocated first,
  in one pass, and the placement is checked before anything else is allocated (Dedicated vs Shared GPU memory
  counters, S15). The 19.07 GiB n-gram table lives in `cudaHostAlloc(..., cudaHostAllocMapped)` Windows RAM.
  `cudaHostRegister` and managed memory are never used.
- **Why.** Past the share, `cudaMalloc` silently spills to shared memory (242-263 GB/s instead of 279-283).
  Mapped host memory reads at ~240 GB/s; `cudaHostRegister` and host VMM at ~160; managed memory is unusable. The
  n-gram table's gathers cost +3.28 us per 16-row batch at 20 GiB (TLB cliff, ~100 ns per row) (L:memory).
- **Test.** `tests/load/placement`: after load, the process's Dedicated counter grew by the arena size (+-64 MiB)
  and the Shared counter by the mapped allocations only; the test prints both and fails otherwise.

### F3. One CUDA graph per window shape, PDL in every kernel, spin wait

- **What.** All GPU work of a round is one pre-built graph per window-shape bucket (section 6). Every kernel starts
  streaming its weights, then executes `griddepcontrol.wait` before it reads its producer's output, and triggers
  `griddepcontrol.launch_dependents` as early as its own reads allow. Per-step values (row table, positions, lengths,
  sampling settings) live in device or mapped memory; graph nodes are never updated. The launch thread waits by
  spinning on a mapped done word, at high priority on an X925 core, with `cudaDeviceScheduleSpin`.
- **Why.** A 400-kernel pass in a PDL graph runs at 287 GB/s, -0.33 us per kernel against one big read; a plain graph
  adds 0.8-0.9 us per kernel; a stream launch costs 18-21 us of host time. A node update costs 0.26-0.46 us per node,
  mapped data costs 0. Spin + mapped word: the host knows 0.1 us after the GPU writes it; a round trip is 7.7-9 us
  median, 75-100 us p99; BlockingSync costs a 155 us median. WHILE nodes give no gain (+40 us once, +3.8 us per
  iteration) (L:graph).
- **Test.** `tests/engine/launch_overhead`: a round graph of the real kernel count with zero-byte weights; the time
  per round minus the byte time must be < 0.5 us per kernel; host notice latency p50 < 1 us.

### F4. Exact arithmetic (proposal made binding here)

- **What.** Activations and the residual streams are f32 throughout. A row computed alone (W = 1) and the same row
  computed inside any window (W = 2..32) or prompt chunk give identical bits: logits, states, cache cells.
- **Why.** Token-match acceptance (A14) is exact only if the window's row j equals what single-row decoding would
  have computed; conversation-cache reuse (A17) is exact only if a prompt read equals a decode of the same tokens.
  With identity, drafting changes speed, never output, and every speed trick is testable bit for bit.
- **How.** Section 3, block by block. **Test.** M2 and M3 closing tests (section 15).

### F5. Load from the original safetensors

- **What.** The loader reads the checkpoint's safetensors files directly (main model and drafter), with unbuffered
  overlapped reads, and permutes/converts on the GPU while loading. No converter tool, no derived file. An own
  cache file is an optional later speed-up of start-up, not a format.
- **Why.** The checkpoint's NVFP4 bytes go into the mma as stored (L:mma); the permutation is a gather that runs at
  load time. Unbuffered overlapped reads with 16 requests of 4 MiB in flight give 10-14 GB/s (S15).
- **Test.** `tests/load/tensors`: every tensor of `docs/spec/tensors-main.tsv` and `tensors-drafter.tsv` that the
  engine uses is found with the listed dtype, shape and byte count; spot checks of 64 values per tensor against
  `tools/list_tensors.py` output read with Python -I.

---

## 3. Exact arithmetic: one result per row, whatever the window

The rule: **a row's arithmetic is a function of that row's inputs and position only.** Nothing that varies with
the window size, the other rows, the number of slots or the chunk size may change the order or the rounding of a
single operation. Section 3 says, for each block, how.

### A1. The canonical product

Every matrix product `y = W x` (one output row of W against one activation row) is computed in its canonical
form, which is a property of the matrix, never of N:

| Element | Rule |
| --- | --- |
| Activation rounding | Once, at the mma input. BF16-weight products (K0): x rounded to BF16 (RN). FP4 and later 8-bit-weight products (K3, K8): x rounded to f16 (RN) |
| Weight decode | Exact: FP4 x E4M3 in f16 (6 bits), stage-2 formats only if they decode exactly to f16 (A6) |
| Instruction | `mma.m16n8k16` (bf16 or f16 in, f32 out) for every N, decode and prompt alike. Window independence: no output bit of a column changes when other columns change (L:mma) |
| K-plan | The K axis is cut into chains; each chain accumulates its k16 steps in ascending k inside the mma accumulator. The chain boundaries and the combine tree are fixed per matrix and stored in its descriptor |
| Global split | At most 2 K-segments across CTAs. Two segments are combined by `atomicAdd` onto a zeroed output: `(0 + a) + b == (0 + b) + a` bit for bit. More segments only with a fixed-order reduction kernel |
| Output scale | `weight_scale_2` (FP4) or the per-row f32 scale (8-bit) multiplies the f32 sum once, after the K-plan |
| Compiler | All device code built with `--fmad=false`; wanted fusions are written as `__fmaf_rn`. A shared device function cannot then contract differently in two kernels |

Kernel configurations (`kCfgPdl`, L:stream) may differ with N only in what does not touch the K-plan: CTAs per
output tile range, columns per CTA, stage depth, steps per load, CTAs per SM (the barrier form of the chain sums,
src/kern/prod README `group_bar`; MoE decode since 2026-12-08). **Cost:** the tuned configurations differ by N, and neighbouring
configurations are within 1-3% (L:stream), so fixing the K-plan per matrix costs est. 0-3%; measured in M2.

**Exception (2026-12-09, the user's decision): `prompt_k8`.** With dense_w4 the engine keeps two forms of 57 dense
matrices: prompt chunks run K8 (int8 rows), windows and score mode NVFP4 (f16 rows), for +5-8 % prompt reading. Each
form keeps A1 within itself (every chunk size agrees, every window size agrees, score mode = windows), but a prompt
read through chunks and the same tokens through windows give different bits. `NIBBLER_PROMPT_K8=0` restores full A1.
src/engine README "prompt_k8".

**Test (M2, M3).** `tests/kern/rows_identical`: for every distinct matrix shape of the model and N in
{1, 2, 3, 4, 5, 8, 11, 16, 32, 64, 4096}, row r of the N-row product equals the 1-row product bit for bit, for random
other rows. Runs in < 60 s with a sampled subset of 64 output rows per matrix plus the full head once.

### A2. Gated DeltaNet: one step function, serial scan, commit by replay

| Element | Rule |
| --- | --- |
| Step | One device function `gdn_step(S_col, k, v, q, g, beta)` per state column, f32, explicit FMAs, S02 order: decay, read, delta, write, output from the UPDATED S (S02 traps: `softplus = w > 20 ? w : log1p(exp(w))`, never divide by the decay, head pairing `kh = h // 2` in checkpoint order, eps placements, `norm.weight` a plain multiplier) |
| Layout | One thread holds one column of S (128 f32 in registers); 32 heads x 128 columns = 4,096 threads per layer |
| Window | The kernel loads S once, applies `gdn_step` for rows 0..W-1 in order, writes outputs o_0..o_{W-1}, and **does not write S** (exception: a slot with 1 row writes S in place, since its row is always kept unless the round latched its cancel flag, A12; then it skips the write) |
| Staging | Each window row stores its step inputs (kn, v, g, beta, m: 57,472 B per token per layer; 1.64 MiB per row over 30 layers) and its conv inputs |
| Commit | Replay of the kept rows 0..k-1 from staging with the same `gdn_step`: bit-identical to having run them alone. k = 0 is a no-op. Lazy since 2026-12-08: the slot's next window replays them before its own rows (S read once, written once per round; a double-buffered staging; a flush before anything reads the state directly), src/kern/gdn README "Lazy commit" |
| Prompt | The same scan, token by token, over the chunk (est. ~2 us per token for 30 layers, 1.5-5% of a 154 us/token prompt budget) |
| Rejected | The chunked (WY / low-rank) window form: faster for long chunks but not bit-identical to the token step (S02, Basalt [X4]) |

Why: the token-by-token form with the state column in registers is bit-identical to single-token decoding
(Basalt, S02 [X4]); the state cannot be rewound (65.9 MB per slot), so it is written only for kept rows.
**Test (M2).** `tests/engine/gdn_window`: for W = 1..16 and every k = 0..W, state after window + commit equals the
state after k single-row steps, bit for bit; outputs of all W rows equal the single-row outputs.

### A3. Attention (QSA): per-row plan from the row's own length

| Element | Rule |
| --- | --- |
| Cells | K, V written for every window row at its position before any row reads (window rows read rows <= their own position) |
| Index keys | Raw index key per token; a group (4 tokens) is pooled when its 4th token is written: mean of 4 raw keys in index order, norm, rotary at the group's first position (S03). The pooled key is a function of those 4 tokens only |
| Selection | From T >= 2052: score per group = sum over heads of ReLU(q_h . k_g) in head order; top-512 groups, ties to the lower group index; plus the TAIL (raw keys of up to 3 tokens of the incomplete group) |
| Softmax | Over the selected cells, split into fixed chunks of 512 cells in position order; online-softmax merge of chunks in ascending order. The chunking depends only on the row's own context length, never on W or on other rows |
| Prompt | Same function per query row; query tiles only change which rows share a load, not any row's order |

**Test (M2, M3).** Covered by the full-model identity tests; unit test `tests/kern/qsa_rows` at T = 1,000, 2,051,
2,052, 9,000 with ties planted in the group scores.

### A4. MoE: grouping never touches a row's order

| Element | Rule |
| --- | --- |
| Router | Canonical BF16 product (A1); softmax f32; top-8 with ties to the lower expert index; renormalise in rank order |
| Experts | Rows routed to one expert are batched as columns of that expert's K3 product: window independence keeps each column's bits. How the pairs are cut into jobs (decode: up to 32 pairs per job) changes no bit |
| Combine | `y = sum_{r=0..7} w_r * e_r` in rank order (r = 0 is the highest probability), f32, explicit FMA; then `+ sigmoid(wsg . x) * shared(x)` |
| Shared expert | Canonical BF16 products |

**Test.** `tests/kern/moe_rows`: one layer, 32 random rows, the same row in 1-row and 32-row runs with crafted
expert overlaps: identical bits.

### A5. Hyper-connections, PLE, norms, and the role of K1

- Hyper-connection reads (81) and writes (80) are per-row: per-stream RMS norm with a fixed reduction tree
  (256 threads, warp shuffle order fixed), canonical BF16 products for `input_mix_weight_down/up` and
  `block_inject`. Writes are folded into the next read only by the rules of S01 5, identically for every W.
- PLE / n-gram (layer 1): gathers of ids-only rows, conv over 9 history rows read from the position ring, f32.
- **K1 refinement of F1, forced by F4.** K1 (FP4 x FP4) rounds activations to FP4 with E4M3 block scales: a
  different arithmetic from K3. So K1 may read prompts only for a tensor whose decode path also uses K1. Under A16
  expert activations (stage 1) K1 is not used at all; prompts use K3 tiles. If A8 selects calibrated A4, K1 becomes
  the expert kernel everywhere (decode speed is equal, L:stream). Compute check for K3 in prompts: experts need
  2 x 1.0 G MAC x 6,500 tok/s = 13 TFLOPS against 98-124 TFLOPS of f16/bf16 mma (L:mma).

---

## 4. Precision plan and the quality gate

### A6. Staged precision per tensor group

Stage 1 is faithful: every tensor is used as shipped. Stage 2 changes groups one at a time, each behind the gate A7.
A stage-2 format is admitted only if it decodes **exactly** to f16 in registers, so A1's single arithmetic holds
(int8 x per-row f32 scale applied after the sum; int8 or E4M3 x power-of-two group scale; E4M3 x E4M3 block scale;
not int8 x E4M3 scale, which needs 12 bits).

| Group | Bytes as shipped | Stage 1 | Stage 2 candidates (in test order) | Bytes saved per round |
| --- | ---: | --- | --- | ---: |
| GDN projections (in_proj_qkvz, ba, out_proj) | 2,023 MB | BF16 (K0) | int8 rows + f32 row scale (K8); later NVFP4 (I5) | 1.01 GB |
| Hyper-connection down/up/inject | 686 MB | BF16 | E4M3 + per-32 power-of-two scale (S01 4.10: E4M3 fine; int8 per row lost 0.56 nats at one position, excluded) | 0.34 GB |
| Output head | 1,017 MB | BF16 | int16 fixed point in two byte planes + proven screen (A15) | 0.50 GB |
| Attention q/k/v/o | 571 MB (incl. indexer) | BF16 | int8 rows (q, k, v, o); indexer stays BF16 | 0.25 GB |
| Shared expert + gate | 252 MB | BF16 | int8 rows | 0.12 GB |
| Router, indexer, norms, gates, PLE dense | ~90 MB | BF16 | keep: top-k and selection are tie-sensitive, bytes are small | 0 |
| Routed experts | 18,120 MB | NVFP4 (A16 activations) | activation form only (A8) | 0 |
| Embedding | 1,017 MB | BF16, host mapped | keep (one row per token) | 0 |
| n-gram table | 20,480 MB | FP8 as shipped, host mapped | keep | 0 |
| Drafter layers | 493 MB | BF16 | int8 rows (gate: AL) | 0.23 GB |
| KV cache | 20,480 B/token | BF16 | int8 (S12: 11,840 B/token, KLD +0.0016), for capacity not speed | memory |

Why stage 1 first: it is the reference every later change is measured against (A7), and there is no BF16/PyTorch
reference on this machine (no torch); the faithful engine plus the numpy reference of M1 is the ground truth.

### A7. The quality gate

| Item | Definition |
| --- | --- |
| Text set G | All prompt and output tokens of `tests/golden/basalt/` chat/01-14, score/01-04, copy/01-04, agent/01-13: 34,860 positions (chat 23,963, score 2,163, copy 3,446, agent 5,288). The 1,475-11,761-token documents exercise QSA selection beyond 2,052 tokens |
| Reference F | The stage-1 faithful engine, score mode (prompt path, logits at every position). Stored per position: top-256 ids with log-probabilities and the remaining mass (~60 MB, `tests/gate/ref/`, regenerated when stage 1 changes) |
| Candidate C | The engine with one change applied, same score mode |
| KLD | Per position, over the partition {F's top-256 ids, rest}: `sum_i p_F(i) (log p_F(i) - log p_C(i))` |
| Top-1 | argmax C == argmax F |
| NLL | Mean negative log-likelihood of the actual next token, C minus F |
| Statistics | Paired bootstrap over documents (1,000 resamples); the 95% upper bound must meet each threshold |

| Threshold per single change | Value | Why |
| --- | --- | --- |
| mean KLD | <= 0.005 nats | BF16 rounding alone moves the output 0.004-0.009 nats at decided positions (S01 4.10) |
| p99 KLD | <= 0.05 nats | undecided positions move 0.14 under BF16 noise (S01 4.10); p99 catches a broken layer, not noise |
| top-1 agreement, all positions | >= 98.5% | near-ties flip under any rounding |
| top-1 agreement where F's margin >= 1.0 | >= 99.9% | decided positions must not flip |
| delta NLL | <= +0.003 nats/token | quality, not just closeness |
| Cumulative, all stage-2 changes together | mean KLD <= 0.02; every golden `safe` step and every `copy` greedy prefix still matches | Basalt's whole pack is 0.072 (S04 4.4) |
| Drafter changes | judged by AL only: AL on G's chat prompts may drop by at most 2% | drafts never change the output (A14) |

The gate is `tests/gate/run` (engine, score mode, < 60 s: 34,860 positions at prompt speed) plus
`tools/gate/compare.py` (Python -I, reads the two score files, prints each metric with its bound, exits 0/1).

### A8. Routed-expert activations: A16 now, decided by measurement M-A

- **Stage 1: W4A16.** Activations are rounded to f16 (11-bit mantissa) into K3. Range: the checkpoint's calibrated
  amax is 4.41-21.75 for the expert input x and 11.8-208 for h (S05 4.4): f16 (max 65504) has >= 300x headroom.
- **Why not the calibrated A4 form at once.** The checkpoint was calibrated as W4A4 (static per-layer scale s,
  dynamic E4M3 block scales, S04 4.4); switching quantisers moves the block output by 11-15%. Basalt measured
  dynamic, uncalibrated A4 as worse on these same expert codes: KLD 0.0718 -> 0.1074 against BF16 (S04 Q1). The
  calibrated form was never measured on this machine.
- **Measurement M-A (in M7).** Three forms on G, teacher-forced: A16; A4 calibrated (S04 4.4, static s from
  `input_scale`, dynamic E4M3 block scales); A4 dynamic per-token. Report mean NLL of the true tokens, KLD of each
  against A16 and top-1 agreement. Also measure prompt tok/s of the expert stage with K1 vs K3 tiles.
- **Rule.** Choose calibrated A4 only if (a) its NLL is not worse than A16 (bootstrap 95% CI of the difference
  includes or lies below 0) and (b) it speeds up the prompt expert stage by >= 1.3x (D7). Otherwise A16 stays. A tie
  goes to A16 (decode speed is equal either way, L:stream).
- **Result (M-A, 2026-12-09; tests/gate/README.md "M-A", src/kern/moe README "A4 prototype"; the measurement code
  and the prototype are on branch pr-moe8, commit 12aaa64, not on master). A16 stays.** On G
  against the serving set, forced routing: calibrated A4 KLD 0.059 (positions < 2,048), top-1 of decided positions
  0.990, delta NLL -0.045 (prompt text only; with its own routing -0.0007 overall, +0.013 on output positions, 1.26 %
  of the safe steps lost): (a) holds literally, but it fails every bound of the gate A7, which every stage-2 group
  must pass; dynamic A4 is no better (0.056). E4M3 activations (MXFP8) 0.0079, and no fast tensor-core form exists for
  them with these weight scales (one mma per 16-value block). Two NVFP4 terms (the second on the first's error, the
  checkpoint's unit and grid) pass the gate (KLD 0.0008, delta NLL -0.0018), but a prototype on mxf4nvf4 tiles
  makes the routed stage only 1.17-1.22x faster at 4,096 rows (one term: about 1.3x): the tile loop's overhead, not
  the mma or the FP4 decode, now sets its pace. Read speed with the prototype: +1.8 % at 4K, +0.4-0.7 % at 32K. (b) fails.

---

## 5. Placement and memory budget

### A9. Where every buffer lives

| Buffer | Where | Why |
| --- | --- | --- |
| All weights read per round | device arena (share), allocated first | 279-283 GB/s; read every round |
| Embedding [248320][2048] BF16, 0.95 GiB | mapped host | one 4 KB row per token: ~2-3 us per window (TLB-bound gathers, L:memory), frees 0.95 GiB of share |
| Drafter codebooks 2 x 121 MiB | mapped host | 119 rows (60 KB) per round (S08 7.1); each table < 256 MiB, below the TLB cliff |
| n-gram table 19.07 GiB | mapped host (F2) | +3.28 us per 16-row batch |
| KV + group keys | device, paged pool (A17), the remainder of the arena | read by attention every round |
| GDN states, staging, rings | device, per running slot | read every round |
| Snapshots | pinned mapped host pool | restored at ~240 GB/s, 73.2 MiB in ~0.3 ms |
| Row table, results, done word, cancel flags | mapped host | written by host or GPU between rounds without node updates (F3) |

Nothing is allocated, mapped or freed after start-up (D2). Every buffer is sized at start from the settings.

### Device budget (the share, 29.7 GiB usable)

Settings: 8 running slots, window capacity 32 rows (16 per slot), prompt chunk 4,096 tokens.

| Buffer | Formula | GiB |
| --- | --- | ---: |
| Text weights without the embedding (head included) | 22,753,225,244 B | 21.191 |
| Drafter without the codebooks (5 layers, fc, norms, hidden_projection) | 536,037,888 B | 0.499 |
| Prompt scratch | 4,096 rows x ~200 KiB (streams, GDN/attn/MoE intermediates) + index-score tiles; est., sized in M3 | 1.000 |
| Window buffers + logits | 32 rows x (streams, intermediates, taps) + 64 x 248,320 f32 logits (target + drafter rows) | 0.100 |
| Graphs, PDL bookkeeping, small tables | est. | 0.150 |
| GDN state, 8 slots | 8 x 65,863,680 B | 0.491 |
| GDN staging | 32 rows x 30 layers x 57,472 B | 0.051 |
| Drafter rings, 8 slots | 8 x 2,064 cells x 5,120 B | 0.079 |
| n-gram history rings, 8 slots | 8 x 32 x 8,192 x 4 B | 0.008 |
| Reserve (driver, fragmentation, measurement slack) | | 0.300 |
| **Subtotal fixed** | | **23.868** |
| KV pool (remainder) | 29.7 - 23.868 | **5.832** |
| **Total** | | **29.700** |

| KV pool content | Bytes per token | Tokens in 5.832 GiB |
| --- | ---: | ---: |
| Stage 1: BF16 K,V (10 layers x 2,048 B) + f32 group keys (10 x 128 B) | 21,760 | 287,700 |
| Stage 2: int8 KV (S12) | 11,840 | 528,800 |

The pool is shared by all conversations (A17). A single 512K-token context needs the int8 KV of stage 2 (A19).

### Host budget (pinned, mapped Windows RAM)

| Buffer | GiB |
| --- | ---: |
| n-gram table | 19.074 |
| Embedding | 0.947 |
| Drafter codebooks | 0.237 |
| Snapshot pool (56 x 73.2 MiB, LRU, A17) | 4.003 |
| Loader buffers (16 x 4 MiB) and mapped control blocks | 0.070 |
| **Total** | **24.33** |

### A19. KV format

Stage 1 stores K and V in BF16 as the model computes them (S03), capacity 287,700 tokens over all conversations.
Stage 2 switches to int8 KV behind the gate (S12 measured KLD +0.0016), capacity 528,800 tokens; it is the only
way to serve one 512K context inside the share. The bytes read per round change little at short contexts.

**Test (M1/M6).** The budget is printed at start-up as this table with measured sizes; `tests/load/placement`
fails if any device allocation lands outside dedicated memory or the total exceeds the share.

---

## 6. The decode round

### A10. One graph per round; the device decides everything inside it

A round is one graph launch. Inside it no host involvement (I3); between rounds exactly one host wait.

```
round graph, bucket R_cap in {1, 2, 4, 8, 16, 32} rows (6 graphs, built and uploaded at start, S15):
  1  embed        gather the R rows' embedding rows from mapped host memory (row table: slot, position, token)
  2  40 layers    HC read -> GDN window (A2) | QSA window (A3) -> HC write -> HC read -> MoE (A4) -> HC write;
                  PLE/n-gram in layer 1; taps saved for layers 20, 24, 28, 32, 36 (S08 4.2 C0; f16 with the NVFP4
                  drafter, whose fc rounds them so anyway)
  3  head         final mixer + head for all R rows -> f32 logits
  4  accept       per slot: sample t_j for every row (A14), m, cuts, k, emitted tokens -> result block (mapped)
  5  commit       GDN replay of k rows (lazy: by the slot's next window); QSA TAIL; n-gram n += k, p1, p2; drafter ring commit of k rows (fc,
                  hidden_norm, k/v proj); per-slot positions
  6  draft block  8 rows x 5 layers for every active slot, all slots in one pass (I9); its NVFP4 products at 8-64
                  rows stage the rows in shared memory once per CTA (draft_prod_rows, prod()'s bits)
  7  candidates   target head on rows 1..7 of every slot's block -> top-16 per row
  8  walk         selector scores + greedy walk -> d1..d7 and the walk's shares q1..q7 -> result block
  9  done         __threadfence_system(); done word = round sequence number (mapped)
```

| Choice | Why |
| --- | --- |
| Buckets of 1, 2, 4, 8, 16, 32 rows; the actual R and rows come from the mapped row table | One graph per shape (F3); kernel configurations tuned per N (L:stream, within the K-plan rule of A1); padded rows are skipped by every kernel and cost no weight bytes |
| Accept, commit and drafting on the device | Basalt pays two host waits and ~85 separately launched drafter kernels per round (S11); one host trip is 7.7-9 us median, 75-100 us p99 (L:graph) |
| One host wait per round, no pipelining of rounds | The host must see emitted tokens before the next round to apply stop strings and admit/cancel; the trip is ~20-30 us per ~20-30 ms round (0.1%). Pipelining would commit state past a stop string |
| Window planning on the host at the boundary (A13) | The host waits anyway and needs the bucket number; it reads 7 drafts + 7 shares per slot from the result block, plans in a few us, writes the next row table to mapped memory |
| Drafter block at the end of the round, not the start of the next | Its inputs (commits, anchor) are ready there; the next window needs its drafts first |

Host loop (launch thread, X925 core, THREAD_PRIORITY_HIGHEST, spin, S15):

```
loop:
  spin on done word == seq                       # 0.1 us notice (L:graph)
  read result block: per slot k, emitted tokens (<= 17), finish flags, d1..d7, q1..q7, round time (globaltimer)
  per slot: Utf8Stream + chat Parser -> events to the connection; stop-string check; usage counters
  retire finished/cancelled slots; admit queued requests; snapshot points (A17)
  choose: next decode round (plan A13 -> row table, bucket) and/or one prompt sub-graph (A16)
  write mapped control; cudaGraphLaunch                       # a few us of host time, graph already uploaded
```

**Test (M5).** `tests/engine/round_trip`: 1,000 rounds of a W = 1 bucket with zero work after the window; host gap
between done word and next graph start p50 < 30 us, p99 < 150 us (printed as a histogram).

### A11. Commit order and the no-undo invariant

Invariant: **every state a window writes is either position-addressed and never read above the reader's own
position, or it is not written until commit.** Then dropped rows need no undo, and k = 0..W are all the same code.

| State | Written during the window | Written at commit (k kept rows) | Why dropped rows are harmless |
| --- | --- | --- | --- |
| KV cells (10 QSA layers) | in place at positions p .. p+W-1 | nothing | rows read cells <= their own position; a later window rewrites p+k.. before any row above reads them |
| Pooled group keys | for groups completed inside the window | nothing | a group is read only by rows whose position is past its 4th token; those rows exist only after that token was committed (and rewritten) |
| Raw index keys of the incomplete group (TAIL, <= 3 tokens) | window scratch | TAIL <- raw keys of positions 4 floor(n'/4) .. n'-1, from the old TAIL or the kept rows | TAIL is written only at commit |
| GDN state S, conv history | not written (W = 1: in place) | replay of rows 0..k-1 from staging (A2), lazy: in the slot's next window or a flush | not written before k is known |
| n-gram history (S06 6) | ring[pos mod 32] for all W rows | n += k; p1, p2 <- last two kept ids | ring by position, R = 32 >= 9 + Wmax 16 (S06: "nothing to undo and nothing to copy") |
| Drafter ring (5,120 B per cell) | nothing (block keys stay in block scratch) | cells of positions p .. p+k-1 from the kept rows' taps | RC = 2064 >= 2047 + 16 (S08 6.4); each cell tagged with its position; a block at p reads tags < p only (S08 6.4 conditions 1, 3, 5) |
| Positions, counters, RNG | nothing | p <- p + k; generated count | |

Order inside the round (same stream, so each step sees the previous one complete; S08 6.4 condition 4):

```
window writes (KV, group keys, n-gram ring rows, staging, taps)
 -> accept (k per slot)
 -> commit: TAIL | n-gram counters | drafter ring   (independent; one kernel per family; GDN replay: next window)
 -> drafter block for the new anchor (reads the ring after the commit)
```

**k = 0** is legal for every state above (a commit of nothing). It occurs when a slot's cancel flag was latched at the start of its
round (A12): its state stays exactly at the end of the previous round.

**Test (M2, M5).** `tests/engine/window_identity` (M2) checks every row of this table bit for bit for k = 0..W;
`tests/engine/drafted_identical` (M5) checks the drafter ring through output identity and AL.

### A12. Cancellation and end of reply

| Event | Where it is handled | Effect |
| --- | --- | --- |
| Client disconnect, `/slots` cancel | host sets `cancel[slot]` in mapped memory at any time | the first kernel of each round latches all cancel flags into device memory and every kernel of the round uses that copy (no race between kernels); a latched slot gets k = 0, nothing emitted, no in-place write; a flag set after the latch applies to the next round; the host frees the slot at the boundary. The state is consistent at the previous round's end and stays usable for the cache |
| End-of-generation tokens (248046, 248044), request stop token ids | accept kernel | cut at the first emitted stop token (S08 4.7): emitted t_0..t_j, k = j + 1 |
| max_tokens | accept kernel | cut at the token that reaches the limit |
| Stop strings (text) | host, at the boundary | output truncated; the device state has committed past the cut, so the slot's state is marked "beyond the conversation" and A17 falls back to the last snapshot |
| Request deadline / server shutdown | host | as cancel |

No round is ever interrupted: there are no partial rounds, so cancellation never leaves half-written state.
**Test (M4).** `tests/server/cancel`: disconnect during a long generation; the slot is free within one round
(< 50 ms) and a following request on the same conversation reuses the cache with identical output.

---

## 7. DFlash 2 integration and the window policy

### Integration

| Part | Decision | Source |
| --- | --- | --- |
| Taps | The `mixed` output of the HC read before the token mixer (`attn_hyper_connection`) of layers 20, 24, 28, 32, 36, saved for every window row | S08 4.2 C0: 5.26 vs 4.08 drafts kept on code |
| Arithmetic | Drafts never change the output (A14), so the drafter's precision is judged by AL only. Stage 1: weights as shipped, the same kernels and A1 rules (repeatable runs, easy debugging) | |
| Block | Always 8 rows (anchor + 7 mask rows, mask id 248077) x 5 layers; reads ring cells with tag < p | one weight read serves 1 or 8 rows alike (S08 7.1) |
| Ring | RC = 2,064 cells per slot, commits of kept rows only; prompt reads commit the last 2,047 positions | S08 6.4, 4.7 |
| Candidates | Target head on rows 1..7 -> top-16 per row (stage 1: full BF16 head pass for all slots' rows together) | S08 4.4 |
| Selector + walk | S08 4.5-4.6, f32, greedy walk, ties to the first candidate in sorted (score desc, id asc) order; also returns each draft's share q_j of its row's softmax | S08 8 (Basalt, llama.cpp) |
| Codebooks | read from mapped host, 119 rows per block (A9) | S08 7.1 |
| Resume | snapshot includes the ring (A17); otherwise cells below the resume point are excluded by tag | S08 5.4 |

### A13. Window policy: maximise expected tokens per unit of time

Per slot s, the walk gives drafts d1..d7 with shares q1..q7. Calibrated survival chance of draft j:

```
c_s(j) = prod_{i <= j} f_class(q_i)            class = greedy | sampled; f = 16 bins of q, counters on the host,
                                               updated from every round's outcome (offered, accepted)
E_s(w) = 1 + sum_{j = 1}^{w - 1} c_s(j)        expected tokens from w rows (anchor + w - 1 drafts)
T(R)   = measured round time for R total rows (EWMA per R from the GPU timer in the result block;
         start values from the byte model of section 1, including the expert union)
```

Allocation across all running slots (greedy, exact for a concave E):

```
rows = 1 per active slot; R = number of active slots
repeat:
    pick the slot whose next row has the largest c_s(next)
    add it while  c_s(next) * T(R) >= E(R) * (T(R + 1) - T(R))      (S11 I11: adding a row raises E/T)
    stop at 8 rows per slot from DFlash (7 drafts), 16 with a lookup draft, 32 rows in total
bucket = smallest R_cap >= R
```

| Choice | Why |
| --- | --- |
| Cost rule instead of a fixed survival threshold | S11 I11; T(R) is flat at small R (the dense read dominates) and steeper with many slots (expert union) |
| Calibrate q online | the walk's share is not a probability of acceptance; Basalt's fixed threshold is the weak point S11 names |
| No 8-row cap per round; 16 rows per slot with lookup drafts (I1) | DFlash gives 7 drafts per block; longer windows pay off on rewrites, where a suffix match of the conversation predicts long runs (Basalt 240-268 tok/s on rewrites) |
| Lookup drafts on the host (M7) | the host has the token history; a suffix matcher proposes up to 15 tokens with its own calibration f_L; the source with the higher E/T wins per slot |

**Test (M5).** `tests/engine/policy`: on recorded (q, accepted) traces of chat/01-14, the planner's E/T is within
2% of the best fixed W per text; printed AL and tok/s per class.

---

## 8. Acceptance, sampler and random numbers

### A14. Sample-and-match with a counter-based generator

| Element | Decision |
| --- | --- |
| Rule | For every window row j the target samples its own token t_j from logits row j. Drafts are kept while d_{j+1} == t_j: m = largest such count; emitted t_0..t_m; rows 0..m kept (k = m + 1). Greedy is the same rule with argmax |
| Why | Exact for greedy and sampled requests: with A1-A5 the logits of row j equal single-row logits, and with the generator below the draw equals the single-row draw. So the output never depends on drafting (S08 8: Basalt's choice for this model; I8 notes the possible gain of the speculative-sampling rule, kept as a measured option) |
| Generator | Philox4x32-10, written from the published algorithm. Key = the request's 64-bit seed; counter = (absolute position of the token being drawn, 0, 0, 0). u = (x0 >> 8) * 2^-24 |
| Why counter-based | The draw for position P is the same in a window row, alone, after a cache restore or after a cancelled round: no generator state to advance or rewind |
| Unseeded requests | seed from `BCryptGenRandom`, shown in `/api/monitor` so a run can be repeated |
| Sampler order | as S07 4.2 (penalties over the row's own history including the earlier rows of the window, temperature, top-k, top-p, min-p as requested; defaults top-k 20, top-p 0.95, T 1.0) |
| Ties | argmax and sorting: higher value first, then lower token id; the top-p cut keeps the smallest prefix whose sum reaches p, summed in sorted order in f32 |
| Draw | inverse CDF over the kept candidates in sorted order, f32 running sum: first i with u * total < cum_i |
| Logprobs | from the same f32 row; top-n logprobs over the full row (S14) |
| Option rs (I8, built 2026-12-08) | `GenConfig::spec` / `NIBBLER_SPEC=rs`, sampled requests only, default match. The drafter draws each draft from q_j = the request's sampler on its 16 selector scores given the drawn predecessor, at 0.8 x the request's temperature (rs-tune: the largest sum min(p, q) on recorded rows); the accept keeps d_{j+1} with probability min(1, p_j(d)/q_j(d)), else draws from norm(max(0, p_j - q_j)) and ends the round; the last row draws from p_j. Exact in distribution, not token-identical to the undrafted stream. Philox counters (P, stream, anchor position, 0): 1 test, 2 residual, 3 drafter. The number of drafts is a stopping rule on the row's largest share (offering d_j must not depend on d_j); lookup drafts keep the match rule. Tree (rs-tune): leaves = row 0's two best candidates other than d_1; when d_1 is refused, a leaf whose id the residual draw gave is taken (recursive rejection sampling with point-mass proposals, equal to matching the residual draw, so no distribution changes; the leaves may depend on d_1). src/engine/README "Speculative sampling" |

**Test (M5).** `tests/engine/drafted_identical`: chat/01-14 with seeds 1, 2, 3 and greedy: token ids and
logprobs with the drafter on equal the drafter off, bit for bit. `tests/kern/philox`: the published Philox
known-answer vectors. Option rs: `spec_tests stat` (the accept kernel on synthetic rows: tokens per row against p,
chi-square, with a control that must fail), `spec_tests draw` (the drafter's draws against its q), `spec_tests
engine` (Batch + cache).

**Measured (option rs, 2026-12-08, src/engine/README "Speculative sampling").** The speed test's three think
prompts (T 1, top-p 0.95, top-k 20, 1,500 tokens, M9 serving stages). Before rs-tune: rs against sample-and-match
+12 %, +5 %, -3 %; `drafted sampled` (T 0.7) -2 %. rs-tune (leaves, q at 0.8 x T), seed 42, 3 rounds: +8 %, -6 %,
0 % (138.3 / 128.1 / 137.8 against 128.3 / 137.0 / 137.9 tok/s); `drafted sampled` +10 % (123.2 against 111.6).
Seeds 1-4 pooled: +14 %, +6 %, +1 %, +7 % over the three (think phase +9 %, 2.45 -> 2.77 tokens per round). The
default stays sample-and-match: rs is ahead on average but not on every text, and it gives up repeatable seeded
output.

---

## 9. Output head

### A15. Full head in stage 1; one-copy two-plane head with a proven screen in stage 2

| Stage | Target rows | Drafter candidates |
| --- | --- | --- |
| 1 | full BF16 product (K0), canonical K-plan; 1014-1120 us per pass at N = 1..16 (L:stream) | full BF16 pass for all slots' 7 rows together (one more pass per round, 0.95 GiB) |
| 2 | int16 fixed point stored as two byte planes (high, low) in place of BF16 (one copy; 2 bytes per weight). Pass 1 reads the high plane (514 MB instead of 1,017 MB) and gives each id an interval; pass 2 rescores, with both planes, every id whose upper bound reaches the K-th best lower bound (K = request top-k, 1 for greedy): at most 16 ids for K = 1, 428 for K = 20 (S07 7.2). Logits within 0.0012 of BF16 (0.023 proven) | top-16 from the high plane alone, or the short list of I2; judged by AL |

- The screen is proven exact for its purpose: no id that could be in the exact top-K is ever dropped. The rescored
  values are computed per row in a canonical order, so A1 holds.
- A request without top-k (top-k <= 0) needs the full softmax denominator: that row falls back to a full two-plane
  pass. The server logs how often.
- Why not stage 1 already: it changes the logits (gate A7), and the screen is S07's proof, not yet a measurement.

**Test (M7).** `tests/kern/head_screen`: on 10,000 recorded rows, the screened top-K equals the full two-plane
top-K in every row; the gate A7 for the format itself.

---

## 10. Prompt path

### A16. Batched chunks of up to 4,096 tokens, layer by layer, the same arithmetic as decode

| Element | Decision | Why |
| --- | --- | --- |
| Chunk | <= 4,096 tokens; buckets 64, 256, 1,024, 4,096 rows | above ~128 tokens every chunk reads all experts (~20 GB, 74 ms at the memory limit, S12). Weight cost per token = 74 ms / C: 18 us at 4,096 (12% of a 154 us/token budget at 6,500 tok/s), 36 us at 2,048. 8,192 would need ~2 GiB scratch for 9 us. Final value from the 2K/4K/8K measurement in M3 (D6) |
| Order | Layer by layer over the whole chunk | weights read once per chunk |
| Products | K0T (BF16) and K3T (FP4 -> f16) tiles of up to 128 columns per CTA, same mma and K-plan as decode (A1) | F4; compute need ~5.6 GFLOP per token, 36 TFLOPS at 6,500 tok/s, against 98-124 TFLOPS (L:mma) |
| K1 | not used under A16 activations (A5) | F4 |
| GDN | the token-serial scan of A2 | F4; est. ~2 us per token |
| QSA | KV + index keys written for the chunk, groups pooled, index scores in query tiles of 256 rows, top-512 per row, attention per row (A3) | scratch bounded: 256 x 131,072 groups x 4 B = 134 MB at 512K |
| MoE | counting sort of (row, expert) pairs, K3T per expert, combine in rank order (A4) | |
| Head | last token only (score mode: every position) | |
| Commits | GDN state in place at chunk end; KV, group keys, TAIL, n-gram ring; drafter ring for the last 2,047 positions | all prompt rows are kept |
| Last token | becomes row 0 of the first decode window (W = 1, then drafting starts) | the first draft needs a sampled anchor |
| Short reads | tool results and short turns use the 64-row bucket, same path (D3) | Basalt pays 3 ms per token on short reads through windows (S12) |
| Interleaving | each chunk is 10 sub-graphs of 4 layers; between two sub-graphs the host may run one decode round (D8) | writers wait at most one sub-graph (est. ~60 ms at 4,096 tokens), never a whole read |
| TDR | largest kernel est. < 50 ms (index scores of a 4,096-token chunk at 512K context) | S15: everything far below 2 s |

**Test (M3).** `tests/engine/prompt_identity`: a 4,096-token text read by the prompt path vs by 16-row windows
(proven equal to single rows in M2): last-row logits and every state bit-identical; the same across chunk sizes
64/256/1,024/4,096 with chunk boundaries at odd positions (inside a 4-token group). Speed printed at 2K, 4K, 8K,
32K; target >= 6,500 tok/s at 4K.

---

## 11. Conversation cache

### A17. Snapshots in pinned host memory, KV in place in a paged pool

| Element | Decision | Why |
| --- | --- | --- |
| What a snapshot holds | GDN states + conv history (65.9 MB), n-gram last 9 rows + p1, p2 (0.3 MB), QSA TAILs, drafter ring (10.6 MB): 73.2 MiB | everything that is not position-addressed in the KV pool; the ring keeps AL high on resumed turns |
| Where | pinned mapped host pool, 56 snapshots (4.0 GiB), LRU | restore = 73 MiB at ~240 GB/s, ~0.3 ms; no share memory for idle conversations (D11 without moves: the turn-end snapshot is the park) |
| When | (1) end of the system prompt (root); (2) end of the last user/tool turn, before the reply header; (3) end of the reply | S12: templates drop earlier reasoning, so (2) is the last point a next request surely repeats; (3) serves clients that send the reply back verbatim (tool-call turns) |
| Matching | longest common token-id prefix with a cached conversation; restart from the latest snapshot <= that prefix whose KV pages are present; then read the rest with the prompt path | exact by F4 |
| Re-spelling | if ids differ but the decoded bytes are equal, compare bytes; no length limit | S12: Basalt's 131,072-token byte matcher limit caused three full re-reads |
| KV pool | pages of 256 tokens; per-conversation page table in device memory; pages refcounted; a fork from a shared prefix shares full pages and copies the partial page (<= 5.6 MB, ~40 us) | many conversations share system prompts; writes only to owned pages |
| Eviction | LRU over idle conversations: pages and snapshots freed together; no KV spill to host in v1 | parking costs ~11 ms per move in Basalt (S12) |
| Allocation | none on the request path; pages, snapshots, slots are pools sized at start | D2 |

**Test (M6).** `tests/engine/cache_identity`: agent/ conversations of 3 turns; turn 2 and 3 with the cache give the
same token ids and logprobs as fresh full reads; a fork of two conversations from one root; eviction with a pool
filled to 100%. Printed: time to first token for a cached turn vs a full read.

---

## 12. Parallel requests

### A18. Rows of several slots share one weight stream

| Element | Decision | Why |
| --- | --- | --- |
| Slots | up to 8 running by default (`--slots`), at most 32 in one window (16 in M8; 32 since batch-tp: 32 x 1 row gives about the tokens per ms of 16 x 2 rows, and the 17th..32nd request no longer waits); device state 62.8 MiB + rings each; more conversations wait in the cache | budget section 5; 32 slots fit the share with KV 4 GiB, 524,288 context, 32 snapshots (31.5 of 32 GiB) |
| Window | rows of all running slots in one row table, one window per round; per-row slot id selects state, KV pages, sampling settings | dense weights read once for all rows; experts read once per expert in the union |
| Drafter | one block pass and one candidate head pass for all drafted slots, at most 16 per window; above 16 slots only min(16, 32 - slots) slots draft, none with fewer than 3 spare rows | I9: Basalt pays a head pass per request; a block for one extra row costs more than it adds |
| Planner | joint allocation of A13 with the measured T(R): with many slots, the expert union makes rows dearer and the planner trims drafts | byte model: 20 rows touch est. ~120 experts per layer (8.5 GB) |
| Prompt reads | interleaved per sub-graph with decode rounds (A16), one CUDA stream | D8; the GPU is read-bound, two streams would only share the same bytes |
| Identity | a row's bits do not depend on other slots' rows (A1-A4) | output of a request does not depend on load |

**Test (M6).** `tests/engine/parallel`: 4 different chat/ prompts at once (not copies, S11 I9 case b) give the same
tokens as each alone; total tok/s printed, target >= 335 (Basalt, 4 requests).

---

## 13. Speed model per stage

From the byte model of section 1 at 280 GB/s; t_fixed and arithmetic not included (target < 1 ms per round, Basalt
loses 3-8 ms there, S11 I6). Experts at the independent-routing upper bound of E_union. AL_eff = 4.0 (card: 3.91
coding, 4.35 sampled, 4.66 greedy). All "est." until M5-M7 measure them.

| Case | Dense GB | Experts GB | Drafter GB | State GB | Total GB | ms | Tokens per round | tok/s est. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M4: stage 1, no drafter, W = 1 | 4.63 | 0.57 | 0 | 0.13 | 5.33 | 19.0 | 1 | 52 |
| M5: stage 1, 1 slot, R = 5 | 4.63 | 2.65 | 1.56 | 0.20 | 9.04 | 32.3 | 4.0 | 124 |
| M7: stage 2, 1 slot, R = 5 | 2.41 | 2.65 | 0.32 | 0.20 | 5.58 | 19.9 | 4.0 | 200 |
| M6: stage 1, 4 slots, R = 20 | 4.63 | 8.53 | 1.56 | 0.80 | 15.52 | 55.4 | 16 | 289 |
| M7: stage 2, 4 slots, R = 20 | 2.41 | 8.53 | 0.32 | 0.80 | 12.06 | 43.1 | 16 | 371 |
| Later: NVFP4 dense (I5), 1 slot | ~1.5 | 2.65 | 0.32 | 0.20 | ~4.7 | ~16.8 | 4.0 | ~238 |

Stage-2 dense = GDN, HC, attention, shared expert at 8 bits (1.89 GB) + head high plane and rescoring (0.52 GB).
Stage-2 drafter = int8 layers (0.27 GB) + short-list candidates (~0.05 GB).

**Consequence, stated plainly:** the faithful stage 1 reads 9 GB per round and is expected below Basalt's
140-154 tok/s for one request (Basalt already runs int8 dense, FP8 HC and a Q8_0 head). Stage 1 exists to be the
reference and to make every later byte cut testable; the speed target to beat Basalt belongs to M7. With 4
requests the expert union dominates: the target there is the joint planner and int8 dense, not the head.

---

## 14. Module layout and interfaces

### A20. Components

Every component is a CMake target `fp4_<name>` under `src/<name>/` with a README and tests under `tests/<name>/`,
as the existing four. Dependencies point downwards only.

| Component | Contents | Depends on |
| --- | --- | --- |
| `src/json` (done) | `Document::parse`, `Value`, `dump`, allocation-free `Writer` | - |
| `src/net` (done) | HTTP `Server(Config)`, routes, `Request`, `Response` (send, begin/write, SSE events, `cancelled()`) | Win32 |
| `src/text` (done) | `Tokenizer::load/encode/encode_with_special/decode`, `Utf8Stream` | json |
| `src/chat` (done) | `Encoder::encode(request, Prompt, &error)` (ids, turns, segments, tools, effort); `Parser::push` (reasoning, content, tool calls) | json, text |
| `src/gpu` | device start-up (spin schedule, CPU set on an X925 core, priority, power-throttling opt-out, keep-awake and display-off/suspend gating, S15); `Arena` (device and mapped spans, placement check); graph building with PDL attributes; `DoneWord`; GPU timer | CUDA runtime, Win32 |
| `src/model` | `Config` from config.json; `TensorIndex` from safetensors headers; layer plan (GDN/QSA/PLE); `MatrixDesc` (format, shape, K-plan, scales) | json |
| `src/load` | unbuffered overlapped reader (16 x 4 MiB); upload; fragment-order permute kernels; stage-2 format conversion at load; tensor checks | gpu, model |
| `src/kern` | CUDA kernels by family: `prod` (K0, K3, K8, tiles, K1), `hc`, `gdn`, `qsa`, `moe`, `ple`, `head`, `sample`, `draft`, `round` (accept, commit) | gpu (headers) |
| `src/engine` | `Forward` (graph builders: round buckets, prompt sub-graphs); `Slots`; `KvPool` (pages); `Snapshots`; `ConvCache`; `Planner`; `Scheduler` (the launch thread); `Engine` | gpu, model, load, kern, text |
| `src/server` | routes of S14 on `fp4_net`; requests through `fp4_chat`; `Sink` per request turning tokens into SSE events; status from snapshots; `main` | net, chat, json, text, engine |

Tools and references (Python, run with `<basalt>\.venv\Scripts\python.exe -I`):

| Path | Purpose | Milestone |
| --- | --- | --- |
| `tools/ref/forward_ref.py` | numpy forward of S01-S07, one row at a time, f32 with f64 sums, from the specs only. Dumps per-layer streams and logits as raw f32 with a JSON header. **Does not exist yet; written in M1.** The scratch forward of spec 01 (`<ref>\scratch\01-forward\forward_all.py`) is in the reference area: read for orientation, never copied, never run | M1 |
| `tools/ref/drafter_ref.py` | numpy S08 4 (commit, block, candidates, selector, walk), checked against S08 4.11 | M5 |
| `tools/gate/compare.py` | A7 metrics from two score files, exits 0/1 | M7 (used from M3 for sanity) |
| `tools/ref/tokenizer_ref.py` (exists) | tokenizer reference | - |

### Interfaces (sketch; the README of each component is the binding version)

```cpp
namespace fp4 {
template <class T> using Result = std::expected<T, Error>;   // Error = code + message; no exceptions cross a border

// src/gpu
class Arena {
 public:
  Result<DevSpan>  device(size_t bytes, size_t align, std::string_view tag);   // start-up only
  Result<HostSpan> mapped(size_t bytes, std::string_view tag);                 // cudaHostAlloc(Mapped)
  Result<Placement> verify() const;            // Dedicated/Shared counters against what was allocated
};

// src/model
struct KPlan { uint8_t chains; uint8_t segments; uint16_t bound[4]; };          // A1, fixed per matrix
struct MatrixDesc { Format fmt; int rows, cols; KPlan kplan; DevPtr w, scale; float scale2; };

// src/engine
struct Sampling { float temperature, top_p, min_p; int top_k; uint64_t seed; Penalties pen; };
struct RequestSpec {
  std::span<const int32_t> ids;  std::span<const Segment> segments;            // from fp4_chat
  Sampling sampling;  int max_tokens;  std::span<const int32_t> stop_ids;  int top_logprobs;
};
class Sink {                                  // called on the launch thread; must not block
 public:
  virtual void tokens(std::span<const int32_t> ids, std::span<const TokenInfo> info) = 0;
  virtual void done(Finish why) = 0;
};
class Engine {
 public:
  static Result<std::unique_ptr<Engine>> open(const Settings&);   // load, verify placement, build graphs
  Result<SlotId> submit(const RequestSpec&, Sink*);               // any thread; queued for the launch thread
  void cancel(SlotId);                                            // sets the mapped cancel flag (A12)
  StatusSnapshot status() const;                                  // copy, for /slots, /metrics, /api/monitor
};
}
```

Threads: the launch thread owns the GPU after start-up and is the only thread that calls CUDA; `fp4_net` threads
parse requests, encode prompts and queue them; status routes read the snapshot the launch thread publishes after
each round (S14: polling must be served from snapshots).

Server settings: port default 8086 (beside llama-server on 8080 and Basalt on 8085 for comparisons); model id
configurable, default `qwen4-35b-a3b-nibbler`. Which name the controller uses is the orchestrator's decision
(S14 open question).

---

## 15. Milestones M1-M7

Each milestone ends with tests that print what they checked and exit 0 or 1, each about a minute at most, GPU tests
one at a time through `tools/gpu.ps1` (AGENTS). The golden files are Basalt outputs with a quantised pack (int8 KV,
int8 dense, FP8 HC, Q8_0 head and embedding, IQ4_NL n-gram table); only their `safe` steps (margin >= 1.0) are hard
targets for the faithful engine. Golden totals: 58,457 positions, 4,230 safe steps of 4,821 with logprobs.

| M | Scope | Closing tests |
| --- | --- | --- |
| M1 | `fp4_gpu`, `fp4_model`, `fp4_load`; W = 1 kernels of every block (K0, K3, HC, GDN, QSA, MoE, PLE/n-gram, head, argmax); a command-line runner on token ids; `tools/ref/forward_ref.py` | (1) `tests/load/placement` and `tests/load/tensors` (F2, F5), load time printed (est. < 10 s warm). (2) `tests/forward/ref_match`: per-layer streams and logits for 8 positions of 2 prompts against `forward_ref` fixtures: relative L2 per layer <= 1e-2, logits max abs diff <= 0.05, same top-1 where the reference's margin >= 0.1 (bounds re-set once from the reference's own BF16-vs-f32 spread, S01 4.10). (3) `tests/forward/golden_safe`: teacher-forced single-row decode of copy/01, chat/01-10 and score/03 (~2,560 steps at ~19 ms): argmax = `expected_ids` at >= 99.5% of safe steps and 100% on copy/01; the free-running greedy continuation of copy/01 reproduces its 439-token greedy prefix |
| M2 | Window form W = 2..32 (rows from the row table), staging and commit (A2, A11), canonical products (A1), 2 slots per window | (1) `tests/kern/rows_identical`. (2) `tests/engine/gdn_window`. (3) `tests/engine/window_identity`: for W in {2..16, 32} and every k in 0..W: logits rows and all states (GDN, KV cells < n, group keys, TAIL, n-gram ring and ids) bit-identical to single-row decode; two slots in one window identical to each alone. (4) Speed line: window ms per W against the byte model, expert union printed |
| M3 | Prompt path (A16), score mode | (1) `tests/engine/prompt_identity`. (2) `tests/forward/golden_long`: chat/11-14 teacher-forced, safe steps >= 99.5%. (3) Speed: prompt tok/s at 2K/4K/8K/32K printed, chunk size fixed from it; target >= 6,500 tok/s at 4K. (4) First gate reference file F written (A7) |
| M4 | `fp4_server`: S14 routes, streaming, tools, reasoning effort, stop strings, cancellation, status snapshots | (1) `tests/server/api`: every REQUIRED route of S14, streamed and not, tool-call round trip, stop strings, max_tokens. (2) `tests/server/cancel` (A12). (3) Greedy raw/01-14 reproduce the golden greedy prefixes. (4) `/slots` answers in < 5 ms during a 32K read. (5) The Video repo's `LlamaServer/speed-test.ps1 -Quick` runs against it in a visible window; est. ~52 tok/s |
| M5 | DFlash 2: taps, ring, block, candidates, walk; round graph (A10); host planner (A13); Philox sampler (A14) | (1) `tests/draft/ref_vectors`: block, selector scores and walk equal S08 4.11 and `drafter_ref.py`. (2) `tests/engine/drafted_identical`: chat/01-14 greedy and seeds 1-3: token ids and logprobs identical with drafter on and off. (3) `tests/kern/philox`. (4) `tests/engine/round_trip`. (5) `tests/engine/policy`. (6) AL printed per class: coding >= 3.8, greedy prose >= 4.3 (card 3.91 / 4.66); single-request tok/s printed (est. 115-135) |
| M6 | Conversation cache (A17), parallel slots (A18), interleaved prompt reads (D8) | (1) `tests/engine/cache_identity`. (2) `tests/engine/parallel`: 4 different requests identical to each alone; total tok/s printed, target >= 289 est. at stage 1. (3) A writer's round gap during a 32K read <= one sub-graph + one round (printed). (4) Cached-turn time to first token printed |
| M7 | Stage 2: precision groups (A6) one by one, head screen (A15), drafter int8 + short list, int8 KV (A19), M-A (A8), lookup drafts (A13), lazy GDN replay fused into the next window (est. 0.47 ms per round; done 2026-12-08, measured 0.3 ms at 1 slot, 1.8 ms at 8) | (1) `tests/gate/run` + `compare.py` for each change and for all together (A7). (2) Drafter changes: AL within 2%. (3) All identity tests of M2-M6 pass with the new formats. (4) `tests/kern/head_screen`. (5) M-A report and the A8 decision written into this document. (6) Speed: single coding request >= 190 tok/s (est. 200), 4 requests >= 350 (est. 371); one 512K-token conversation fits |

Each milestone's README entry records the measured numbers that replace the "est." values here.

---

## 16. Left out on purpose

| Left out | Why | What the server does |
| --- | --- | --- |
| Vision and video (0.86 GB of visual weights) | text first; images are not part of the speed race | request with media: HTTP 400 with a clear message; weights not loaded |
| MTP head (~1.75 GB) | DFlash 2 is the drafter; MTP drafts are not used | not loaded |
| KV spill or parking in Windows RAM | 11 ms per move in Basalt (S12); the share holds 287K-529K tokens | LRU eviction, re-read on return |
| Chunked/low-rank GDN window form | breaks F4 | - |
| Tree drafting (I10) | I10 probably no gain (S11); M9 built leaves at the first position only | - |
| FP8 or FP4 activations for dense products | not exact against F4's single arithmetic; no measured need | - |
| Second CUDA stream, WHILE nodes, node updates | no gain measured (L:graph) | - |
| Routes S14 does not mark REQUIRED | scope | 404 |
| Any other GPU, OS or build | AGENTS: this machine only | - |

---

## 17. Open risks

| Risk | Consequence | How it is checked or contained | When |
| --- | --- | --- | --- |
| No PyTorch/BF16 reference on this machine | errors common to our engine and our numpy reference go unseen | the numpy reference is written from the specs, not from the engine; golden safe steps from Basalt (independent code) as a second check | M1 |
| Cost of fixed K-plans (A1) | 1-3% slower products (L:stream neighbour configurations) | measured in M2; if larger, choose per-matrix plans that suit the common N and accept slower rare N | M2 |
| Stage 1 below Basalt | ~124 vs 140-154 tok/s for one request (est.) | expected; stage 2 is the answer; measured in M5 | M5, M7 |
| Gate thresholds too strict or too loose | stage-2 formats rejected or quality lost | thresholds rest on S01 4.10 noise; re-check after the first change's numbers, before deciding a second | M7 |
| Expert overlap per window unknown | E_union between 8 W / overlap and the upper bound; multi-request speed swings by 2x | measured in M2 (printed union) and fed into T(R) | M2, M6 |
| KV capacity | 287K tokens at BF16 across all conversations; 512K needs int8 KV | stage 2 A19; until then the server refuses a prompt that cannot fit, with a clear error | M3, M7 |
| GPU share shared with Basalt and llama-server | our arena cannot be allocated, or spills | allocation fails loudly at start (F2); never stop Basalt (AGENTS); run when the share is free | all |
| Pinned host memory: 24.3 GiB | Windows RAM pressure when Basalt also pins its tables | printed at start; snapshot pool size is a setting | M1, M6 |
| n-gram gathers in prompt reads | 4,096 x 16 random rows per chunk through the TLB cliff (~100 ns per row) may cost more than est. | measured in M3; if it dominates, gather ahead of the layer that needs it | M3 |
| PDL with real producers | the 286-297 GB/s were measured with lab kernels | `L:stream` skeleton then real kernels, per family (S11 I6) | M1, M2 |
| GDN serial scan in prompts | est. 2 us per token, could be 5x more with register pressure | measured in M3; the scan stays (F4) and is tuned | M3 |
| Two-step head fallback | requests without top-k need full passes | logged; measured share of real traffic | M7 |
| A4 vs A16 undecided | prompt expert stage speed | M-A, rule of A8 | M7 |
| Exact ties in selection, top-k, walk | implementations disagree with references at exact ties | tie rules fixed (lower index / lower id) and tested with planted ties | M1, M5 |
| int8 KV quality | KLD +0.0016 measured on Basalt's pack only | gate A7 | M7 |
| Standby crash 0x19C, TDR | machine resets during GPU work | S15 checklist: keep-awake, gate work on display-off/suspend; every kernel far below 2 s | M1 |
| f16 activation range in K3 | overflow above 65504 | calibrated amax <= 208 (S05 4.4); debug builds count saturations | M1 |

---

## 18. Decision index

| ID | Decision | Section | Closing test |
| --- | --- | --- | --- |
| F1 | K3 for 4-bit decode products, fragment order at load | 2 | `k3_exact`, M1 |
| F2 | One arena in the share, weights first, verified; n-gram table mapped host | 2 | `placement`, M1 |
| F3 | One graph per window shape, PDL, spin wait on a mapped word | 2 | `launch_overhead`, `round_trip` |
| F4 | f32 activations and residual; one result per row whatever the window | 2, 3 | M2, M3 identity tests |
| F5 | Load from safetensors, no converter | 2 | `tensors`, M1 |
| A1 | Canonical product: one rounding, fixed K-plan per matrix, <= 2 global segments, `--fmad=false` | 3 | `rows_identical` |
| A2 | GDN serial step function; window does not write S; commit by replay | 3 | `gdn_window` |
| A3 | QSA per-row plan from the row's own length; ties to the lower index | 3 | `qsa_rows` |
| A4 | MoE: rank-order combine, ties to the lower expert | 3 | `moe_rows` |
| A5 | K1 only where decode also uses K1 (A4 activations) | 3 | M3 |
| A6 | Stage 1 faithful; stage-2 formats that decode exactly to f16 | 4 | gate |
| A7 | Gate: text set G (34,860 positions), KLD/top-1/NLL thresholds, bootstrap | 4 | `gate/run` |
| A8 | Experts W4A16 now; calibrated A4 only by measurement M-A | 4 | M7 |
| A9 | Embedding and drafter codebooks in mapped host; KV pool is the remainder | 5 | `placement` |
| A10 | One graph per round incl. accept, commit, drafter; one host wait | 6 | `round_trip` |
| A11 | Commit order; position-addressed or commit-only state, no undo | 6 | `window_identity` |
| A12 | Cancellation via a mapped flag read by the accept kernel | 6 | `cancel` |
| A13 | Window policy by E/T with online calibration; joint across slots | 7 | `policy` |
| A14 | Sample-and-match; Philox keyed by (seed, position); option rs: speculative sampling (I8) | 8 | `drafted_identical`, `spec_tests` |
| A15 | Head: full BF16 now; int16 two-plane head with proven screen in stage 2 | 9 | `head_screen`, gate |
| A16 | Prompt chunks <= 4,096, K3/K0 tiles, 4-layer sub-graphs interleaved with decode | 10 | `prompt_identity` |
| A17 | Snapshots (73.2 MiB) in a host pool; paged, refcounted KV | 11 | `cache_identity` |
| A18 | Rows of all slots in one window; one drafter pass | 12 | `parallel` |
| A19 | KV BF16 now (287,700 tokens), int8 in stage 2 (528,800) | 5 | gate, M7 |
| A20 | Components gpu, model, load, kern, engine, server; `std::expected` at borders | 14 | each component's tests |
