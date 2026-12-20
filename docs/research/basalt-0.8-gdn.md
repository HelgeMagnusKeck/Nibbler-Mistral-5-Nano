# Basalt 0.8.0 vs Nibbler: the Gated DeltaNet layers in the prompt path

Research note, 2026-12-16. Read-only: nothing was built or run. Every time below that is not quoted from a Nibbler
README or the caller's profile is an **estimate** and is marked so. Basalt is read, not copied: the ideas below are in
my own words. Sources: Basalt 0.8.0 `<basalt>-0.8.0` (B8), 0.7.1 `<basalt>-0.7.1`, the git repo
`<basalt>` (tags v0.7.1..v0.8.0); Nibbler `src/kern/gdn` (README, `gdn.cu`), `src/engine/core.cpp`,
`src/engine/README.md`, `docs/spec/02-gated-deltanet.md` (S02), `docs/spec/12-basalt-prefill-cache.md` (S12), branch
`pr-gdn` (commit 05e809a); the reference `modeling_qwen4_moe.py` (M).

Budget used for the estimates (caller's 32K profile): GDN in_proj 22.6 + scan 16.5 + out_proj 7.5 = 46.6 us per token
of ~160 us. Per GDN layer and 4,096-row chunk that is in_proj ~3.1 ms (48 SMs), scan 2.25-2.6 ms (32 SMs; 2,352-2,601 us
in the pr-gdnov nsys), out_proj ~1.0 ms (48 SMs) of which ~0.27 ms is left on the critical path after the row gate.

## Summary

1. **Basalt did not change its prompt-path GDN between 0.7.1 and 0.8.0.** `src/kernels/cuda/gdn_prompt.cu` is
   byte-identical in both trees; `prefill/gdn.cpp` differs by one comment. Basalt's read-speed gain at 32K / 128K from
   0.7.1 (6,421 / 6,243) to 0.8.0 (8,176 / 7,294) comes from elsewhere (the 0.8.0 changelog lists prompt-attention
   split-D tiles, the q4_0 gather pipeline, peer prefill...). `gdn_commit_lazy` (#2232) is the **decode verify** commit
   (`decode/verify/record_moe.cpp:228`, `kernels/verify_kernels.cu:317`), not the prompt path. There is no
   `gdn_vsplit` file in 0.8.0 or the repo; the only "split" is the stripe split inside `gdn_prompt.cu` and the multi-GPU
   `gdn_head_split` (decode).
2. **But Basalt's GDN prompt path is a different algorithm from Nibbler's, and it has been since 2026-12-04**: the
   chunked (WY) form of the delta rule in runs of 16 tokens on tensor cores (BF16 and TF32 MMA), the FP32 state kept in
   MMA accumulator registers for the whole prompt chunk, split per value head into column stripes so all 48 SMs work.
   Nibbler runs the exact token-serial FP32 scan (design A2/A16, F4), issue-bound at ~40 % of the FP32 FMA peak on 32 SMs.
3. **The GDN layer is already near its packing bound.** In SM-milliseconds per 4,096-row layer: in_proj ~148, scan
   72-83, out_proj ~49; total / 48 SMs = 5.6-5.9 ms, against ~5.96 ms measured (in_proj + scan + exposed out_proj). The
   16 SMs the scan leaves are not idle: since pr-gdnov the out_proj fills them. So **any exact change that only spreads
   the serial scan over more SMs (the "V split") cannot pay**: it removes the out_proj overlap as fast as it shortens the
   scan, and with 16-column warps it does not even shorten the scan (scheduler quantisation, section 3). pr-gdn measured
   exactly this: kernel -14 %, end to end within noise.
4. **The only big lever is fewer SM-cycles for the recurrence: the chunk form on tensor cores.** Estimated saving
   5-9.5 us per token (3-6 % read speed at 4K, 32K and 128K alike), numerics-changing, F4 broken for prompt reads
   (decode untouched). Do not copy Basalt's structure as it is: on 272 GB/s its DRAM round trips (packets, the
   pre-norm output) cost ~4.6 us per token here (section 4, R1). Use FP16 operands, not BF16: same speed, 8x smaller
   rounding.
5. **Exact gains left in the serial scan are small** (<= ~1 us per token): q/k conv once per key head through DSMEM;
   nothing else found that is not already done or measured (pr-gdn, pr-gdnov, the branch-free sigmoids).
6. **16-bit m and z rows out of in_proj** (as the reference itself rounds m and z to BF16, S02 4.5) halve 49 KB per row
   and layer of in_proj writes and scan reads; estimated 1-3 us per token; keeps F4 if decode rounds the same way.

## 1. Stage by stage

| Stage | Basalt 0.8.0 (prompt path, `gdn_prompt.cu`, `prefill/gdn.cpp`) | Nibbler (`gdn::chunk`, engine `record_chunk`) |
| --- | --- | --- |
| Projections | qkv and z by one int8 product, **stored as BF16 rows**; alpha and beta by one BF16 product; gates by a tiny kernel (`gdn.cpp:22-35`) | fused [a; b; qkv; z] K8 / W8A8 product, **f32 rows** (49.4 KB per row and layer) (`core.cpp:2475-2486`) |
| Gates | separate kernel, `__expf` (fast) in softplus and sigmoid; decays as `ex2.approx` of chunk-local prefix sums of g | in the scan's producer warp 3, accurate `expf`, branch-free exact sigmoid (`rcp_in_range`), `w > 20 ? w : log1p(exp(w))` |
| conv1d + SiLU, q/k | a token-parallel **prepare kernel**, grid (key head x 16-token run), one thread per channel sliding down the run, L2 norm across 4 warps, q/k rounded to BF16; **once per key head** (`gdn_prompt.cu:123-178`) | producer warps 0-1 of each scan CTA, per 8-row tile; q and k are convolved **twice** (once per value head of the key head) |
| conv1d, v | inside the recurrence's consumer warps, each on the rows its MMA fragments use (`:419-432`) | producer warp 2 of the scan CTA |
| Recurrence form | **chunk (WY) form, n = 16**: per run, the prepare kernel builds (I + L)^-1 diag(beta) by forward substitution (FP32, one warp per value head), the decayed Q K^T table, prefix and suffix decays; the recurrence does K S and Q S (one BF16 MMA each per 16 keys, sharing the transposed state), the residual, Delta = solve x R and out += mqk x Delta (TF32 MMA), then S = decay S + K^T diag(suffix) Delta (BF16 MMA accumulating into the FP32 state) (`:408-460`) | **token-serial FP32 scan**: per row decay, read, delta, write, output; 4 FP32 ops per state value, explicit `__fmaf_rn`, fixed summation tree (`gdn.cu:186-245`) |
| State between runs | FP32 in MMA accumulator registers for the whole call, transposed to an operand by `movmatrix` (no block barrier per run); loaded once, stored once | FP32 in registers of 8 consumer warps for the whole prompt chunk; loaded once (before the PDL wait), stored once |
| Split over SMs | block = (value head, stripe of DV columns), DV / 8 consumer warps of 8 columns x 128 keys + 1 producer warp; DV from a 5090 cost table: for 32 heads on 48 SMs it picks DV = 32, i.e. 128 blocks, 2 per SM, so a 96-block first wave and a 32-block second (`:637-652`, my arithmetic) | block = value head (all 128 columns), 8 consumer + 4 producer warps, clusters of 2 (hist sharing): 32 CTAs on 32 SMs; the other 16 SMs run the row-gated out_proj |
| Feeding the consumers | 4-stage mbarrier ring, the producer warp only copies (cp.async) packets and raw v rows | 2-stage tile of 8 rows, named barriers, producers compute conv / L2 / gates and do the norm |
| Scratch round trips | packets through DRAM: q/k BF16 8 KB per key head per run plus 2,304 B control per value head per run = 12.8 KB per token per layer written and read; pre-norm output y BF16 written and read again (8 KB + 8 KB) | none: m, z read once; r written once as bf16 (out16) |
| Output norm | separate token-parallel kernel, a block per token over all heads; writes the out_proj's **int8 codes and row scale directly** (row amax is local there) (`:510-594`) | in the scan's producer warps (the head is local), bf16 r; then a gated quantisation kernel (16 persistent CTAs) and the gated W8A8 out_proj |
| hist / state commit | tiny kernel after both kernels have read hist (`:608-620`) | after a cluster barrier, each CTA shifts its own channels |
| Overlap | plain stream order: prepare, recurrence, hist, norm, out product | PDL, S loaded before the wait, out_proj (and its quantisation) row-gated behind the scan on the 16 free SMs |
| Numerics | changed: q/k BF16, state rounded to BF16 as the operand of K S and Q S, Delta BF16 for the update, TF32 16 x 16 products, approximate 2^x; S02 section 8 Basalt row 8 (emulated): layer output 2.4e-3 rms vs exact, of which m as BF16 rows 1.0e-3; the reference's own BF16 noise 3.9e-3, FP32 3.4e-7 | exact FP32, bit-identical to single-row decoding (F4); 3.3e-7 to 7.9e-7 from FP64 |

Basalt's kernel header credits the structure to two Apache-2.0 engines (Infernix, NInfer). Nibbler would write its own.

## 2. What the reference does

The reference runs the chunk form for prompts (`torch_chunk_gated_delta_rule`, chunk 64, M:243-381, chosen at M:576-635)
and the recurrent form for single tokens (M:385-449). So the reference itself does not give a prompt read the bits of a
decode; F4 is Nibbler's own, stricter rule. S02 4.4: FP32 chunk-64 vs FP64 9.5e-7, FP32 recurrent vs FP64 7.0e-7: in
FP32 both forms are the same quality. The precision loss in Basalt comes from its BF16 operands, not from the chunk form.

## 3. Why spreading the serial scan over 48 SMs does not pay (the "V split")

- **Columns are independent** in the delta rule (p_j, d_j, S_.j, o_j depend only on column j), and Nibbler's summation
  order is defined per column, so splitting a head's 128 columns over CTAs would be **bit-exact**; only the gated RMS
  norm needs the whole head (a DSMEM exchange of the 128 o values in a cluster, summed in today's order, keeps it exact).
- **Scheduler quantisation.** The scan is issue-bound per scheduler (README: register reads limit FFMA issue). Today
  each of the 128 busy schedulers (32 SMs x 4) runs 2 consumer warps of 16 columns = 32 columns. The work is 4,096
  columns per layer; 48 SMs have 192 schedulers. With 16-column warps that is 256 warp units for 192 schedulers: some
  scheduler still runs 2 units, so the makespan stays 32 columns: **no gain at all**. Only 8-column warps (2 columns per
  lane) get to 24 columns per scheduler (-25 % at best), but then one kn / qs register feeds 2 FMAs instead of 4,
  which costs issue slots in exactly the place the README says is the limit. Guess: most of the 25 % is lost.
- **Packing.** Even a perfect 1.5x on the scan moves it onto the 16 SMs the out_proj uses now: scan 2.4 -> 1.6 ms, but
  out_proj exposed 0.27 -> ~1.0 ms. Net about zero. pr-gdn (helper CTAs on the 16 SMs, kernel -14 %) measured "within
  noise", before the out_proj overlap even existed.
- The SM-ms sum (section Summary, item 3) says the same for every other overlap idea: at most ~0.3 ms per layer of
  slack (~2 us per token) is left between in_proj, scan and out_proj with the present kernel efficiencies.

Conclusion: the recurrence must cost fewer SM-cycles. FP32 FMA cannot go much lower (4 ops per state value per token
is the minimum for the exact step; ~40 % of peak is already reached on a register-port-bound loop). Tensor cores can.

## 4. Ranked changes

Gains are per token for a prompt read (constant with context, so the same at 4K, 32K and 128K); 1 us per token is
~0.6 % at 160 us per token. All are estimates unless marked measured.

| # | Change | Estimated gain | Exact? | Decode / memory | Effort |
| --- | --- | --- | --- | --- | --- |
| R1 | Chunk form (n = 16) on tensor cores with FP16 operands, packets made on-chip, norm in the scan | 5-7 us (f32 m, z); 7-9.5 us with R2 | no: F4 broken for prompt reads; drift small with FP16 (below) | decode unchanged (keeps the serial scan); state format unchanged; ~1 MB L2 ring | large |
| R2 | in_proj writes m and z as 16-bit rows (f16 preferred, or bf16 as the reference), in decode and prompt alike | 1-3 us (guess) | no, but F4 kept if both paths round; error ~ the reference's own rounding or 8x less (f16) | decode: same rounding, negligible speed change; prompt scratch -24 KB per row | small-medium (touches src/kern/prod epilogues) |
| R3 | Exact: q/k conv + L2 once per key head, shared by the two CTAs of the cluster over DSMEM | 0.3-1 us | yes (same arithmetic, computed once) | none | small-medium |
| R4 | Exact V split / scan on all 48 SMs | ~0 (section 3) | yes | none | medium |
| R5 | (strategic) chunk form everywhere with chunks aligned to absolute positions (decode included) | R1's gain plus maybe ~1 % decode (guess) | restores F4 under a new arithmetic | decode rework: windows, leaves, lazy commit, snapshots carry up to 15 pending rows | very large |

### R1. Chunk form on tensor cores, designed for 272 GB/s

What: per value head, carry the FP32 state through the prompt chunk in runs of 16 tokens. Per run: the q/k conv and
L2 norm, the chunk-local cumulative decays (sum g over (s, t] directly, accurate `expf`, S02 4.4 caution), the 16 x 16
products K K^T and Q K^T, the forward substitution for (I + L)^-1 diag(beta) in FP32; then per value head: K S and Q S
(one MMA chain each per 16 keys, the state as the shared operand), residual R = V - diag(e) K S, Delta = solve x R,
O = diag(e) Q S + A Delta, S <- e_n S + K^T diag(suffix) Delta accumulated into the FP32 state by the MMA itself
(so the state is never rounded, only the increments' operands). Equations: S02 4.4 (a)-(c).

How it should differ from Basalt, because this GPU reads 272 GB/s, not ~1.8 TB/s:
- **No packets through DRAM.** Basalt writes and re-reads 12.8 KB per token and layer of packets (q/k BF16, control
  matrices) and 16 KB of pre-norm output: ~29 KB per token and layer, 30 layers ~0.87 MB per token, **~3.2 us per
  token at 272 GB/s**, plus its separate norm kernel's z read. Make the packets on-chip: pr-gdn's layout already works
  on this GPU (clusters of 3 per key head = 48 SMs in one wave; a helper CTA computes the step inputs of both value
  heads once per key head and passes them through an L2-resident ring that the scan CTAs TMA-load; measured "through
  L2 with TMA loads it is free", DSMEM was bytes-bound at ~2 B/clock). Here the helper would build the run's q/k (FP16),
  decays, the solve and A matrices.
- **Full-head stripes** (one scan CTA per value head, 128 columns: 8 consumer warps x 16 columns, 64 state floats per
  thread as today, or 16 warps x 8 columns), so the gated RMS norm stays inside the scan CTA and r leaves once as bf16
  for the existing gated quantisation and out_proj (no y round trip).
- **FP16 operands instead of BF16.** m16n8k16 f16 runs at the BF16 rate with 10 instead of 7 mantissa bits (unit
  roundoff 8x smaller). Ranges fit: |S| <= ~1.2 measured (S02 4.7), kn and qs are normalised (|qs| <= 128^-0.5), Delta
  is of the size of v; state values below 6e-5 become f16 subnormals with absolute error <= 3e-8 (relative to the rms
  0.016 of S: ~2e-6). A power-of-two scale per head on the operand copy of S would remove even that, exactly. TF32
  has the same mantissa at half the MMA rate; with the scan near its byte floor that would cost ~0.3-0.5 ms per layer
  (estimate), so FP16.
- **SM count.** 32 scan CTAs + 16 helpers = 48 SMs, one wave (Basalt's DV = 32 choice gives 128 blocks for 96 slots: a
  second wave of 32 blocks; DV = 64 gives 64 blocks for 48 SMs, also two waves).

Why faster: the recurrence's multiply-adds per token stay ~49 K per head (S02 4.4: 52,224 at n = 16) but run on the
tensor cores at ~4-8x the FP32 FMA rate. Basalt's own table (5090 times, not measured here) predicts 1,442 ns per run
and layer for this model on 48 SMs = 2.7 us per token for 30 layers (S12 2.3); that is ~35 % of the BF16 MMA peak.
Byte floor per token and layer for R1: m, z in, r out = 57 KB with f32 m, z (0.86 ms per 4,096-row layer) or 33 KB
with R2 (0.5 ms); compute on 32 scan SMs ~0.35-0.5 ms (estimate). So per layer: scan 2.25-2.6 ms -> ~0.55-0.9 ms,
but the out_proj loses its overlap (+~0.75 ms on the critical path) unless the light helper CTAs can share their SMs
with out_proj tiles (possible upside, not estimated). Net ~0.65-1.3 ms per layer = **5-9.5 us per token** (estimate),
i.e. 32K 6,232 -> ~6,450-6,650 tok/s if nothing else moves.

Exactness and drift: not bit-identical to the serial scan, and a prompt read no longer equals decoding the same tokens.
Size: Basalt's BF16 version emulated gives 2.4e-3 rms on the layer output, of which ~1.0e-3 is m as BF16 rows; the
operand rounding is then ~2.2e-3 (if independent). With FP16 operands **~3e-4 rms (estimate)**, ~10x below the
reference's own BF16 noise (3.9e-3) and ~1,000x above FP32. The error persists in the state into decoding (Basalt
emulation: 1.2e-3 rms in o right after a 200-token read, 7.5e-4 seventy tokens later; scale by ~1/8 for FP16). NLL
impact: unknown; my guess is well inside the +0.005 nats budget for FP16 (and probably for BF16 too), but it must be
measured with the gate. Recommended first steps: (1) a numpy emulation of the FP16 path against the FP64 fixture
(`tests/kern/gdn` `make_fixture.py`, Python -I) for o, S and r errors; (2) a lab program "one 4,096-row layer of the FP16
chunk scan on 48 SMs: how many ms?" before any engine work: if it is not under ~1 ms with f32 inputs, stop.

What changes in Nibbler's rules and tests: design A2 / A16 / F4 ("chunked form rejected, breaks F4", 00-architecture
lines 187, 769, 792) need the user's decision; `prompt identity`, the score-mode identity (`gate_probe identity
--stage`: score chunks equal decode windows) and the chunk sections of `kern_gdn_tests check` become tolerance tests
plus determinism tests (same read, same bits). Conversation-cache reuse (A17) stays correct but no longer bit-exact
between a cache hit and a fresh read. Speculative decoding is unaffected (decode windows keep the serial scan). If the
run grid is aligned to absolute positions (multiples of 16), 4,096- vs 8,192-row parts of one read give the same bits.
Memory: no new weight copy; state format unchanged; ring ~66 KB per key head (pr-gdn), ~1 MB.

### R2. 16-bit m and z rows

What: the in_proj epilogue rounds m (8,192) and z (4,096) once to f16 (or bf16), the GDN kernels read 16-bit rows; a
and b can stay f32 (64 values). Do it in the decode products too, so prompt and decode see the same values and F4
holds. hist keeps f32 storage of the rounded values (no format change).
Why faster: the in_proj writes 49.4 KB per row and layer today (202 MB per 4,096-row layer, ~0.74 ms of the ~3.1 ms
at 272 GB/s if exposed); half of that goes away, and the scan's producers issue half the load instructions for m and z
(producers are ~16.5 % of the scan's issue slots, pr-gdn). For R1 it halves the byte floor. Estimate 1-3 us per token
(guess: depends on how much of the epilogue store is exposed in the K8 / W8A8 tiles).
Numerics: m as BF16 rows is one of the reference's own nine BF16 roundings (S02 4.5) and gives ~1.0e-3 rms on the
layer output (S02 8, Basalt row 8); f16 ~1.3e-4 (estimate, 8x less). Check the range of m and z for f16 (|v| < 65,504
is surely met, but measure the max on the gate set). Gate run required.

### R3. q/k once per key head (exact)

What: in the 2-CTA cluster, CTA 0 convolves and normalises q for both value heads, CTA 1 k, each sends its 512 B per
row to the other over DSMEM (pr-gdn: "only kn over DSMEM: 0.449", as fast as its L2 ring). Same operations on the same
values: same bits. Why faster: removes one of the three conv + L2 producer jobs per CTA; producers are ~16.5 % of the
scan's issue slots and conv + L2 of q / k are maybe a third of that (guess). 0.3-1 us per token. Small-medium effort
(the hist shift ownership already splits q and k by CTA).

### R4. Do not do: the exact V split

See section 3. Keep the 32-CTA scan + out_proj behind it as long as the serial scan stays.

### R5. Chunk form everywhere, aligned to absolute positions (only if F4 must stay)

Idea: a run is always positions [16k, 16k + 16). A token's output in the chunk form depends only on S at its run's
start and on the earlier tokens of its run (the forward substitution is lower triangular; padded rows multiply by
zero), so if decode computes rows with the same MMA arithmetic (L:mma: no output bit depends on the other columns /
rows of the tile; to be verified for rows), prompt and decode give the same bits again. Decode would keep S at the last
run boundary plus up to 15 pending rows (their kn, Delta, decays); per decoded row it reads S once (K S and Q S rows)
and writes S only when a run completes (every 16 tokens) instead of every round, which cuts the GDN state traffic of
the decode round (today: window read + write per round). Guess: ~1 % decode. Effort: a rewrite of windows, leaves,
lazy commit, snapshots (+~11 MB per snapshot for pending rows) and all their tests. Listed for completeness.

## 5. Not worth copying from Basalt

- Packets and the pre-norm output through DRAM (fine at 1.8 TB/s, ~3 us per token here).
- BF16 operands where FP16 costs the same and is 8x finer.
- `__expf` / `ex2.approx` for gates and decays (S02 8 row 14); Nibbler's accurate, branch-free versions are measured free.
- A 5090 cost table for the stripe width; on 48 SMs it picks a two-wave grid.
- The separate norm kernel: it pays in Basalt because it also writes the int8 codes with a local row amax; Nibbler's
  gated quantisation behind the scan already overlaps that step.

## 6. Order of work I would suggest

1. R3 (exact, small) if an exact gain is wanted now.
2. R2 numerics check (range + gate) - cheap, helps both the serial scan and R1.
3. R1 as a lab question first (one layer, synthetic inputs, ms per 4,096 rows on this GPU) plus the numpy error
   emulation; only then the decision on F4 for prompt reads and the engine work.

## 7. Source pointers

- Basalt: `src/kernels/cuda/gdn_prompt.cu` (CK = 16 at :28; prepare kernel :123-250; ring producer :341-368; consumers
  :377-470; out norm :510-594; gates :598-607; hist :609-620; stripe table :633-652; launches :693-737),
  `src/models/qwen4exp/prefill/gdn.cpp:11-56`, `include/basalt/kernels/gdn_prompt.hpp:1-40`; commits 1d0cc4655,
  37e5d720a, 568874a4c, 5956b9391, 275110cdb, 0a68123e6 (all 2026-12-04, before v0.7.1); `git log v0.7.1..v0.8.0` touches
  none of these files except a comment; 5a4f7155e (`gdn_commit_lazy` fork, decode verify), 14e0a6c21 (batch commit).
- Nibbler: `src/kern/gdn/README.md` ("Why the scan is built like this", "Out product behind the scan", "Exactness of the
  prompt path"), `src/kern/gdn/gdn.cu:186-245` (step), `:480-765` (scan kernel), `src/engine/core.cpp:2475-2525` (GDN
  layer of the chunk graph), `src/engine/README.md` "Prompt reading, where the time goes", "GDN out_proj behind the
  scan"; branch `pr-gdn` 05e809a ("Chunk on all SMs"); `docs/spec/02-gated-deltanet.md` 4.4, 4.5, 4.7, 8;
  `docs/spec/12-basalt-prefill-cache.md` 2.3.
- Reference: `modeling_qwen4_moe.py:104-120` (gated norm), `:243-381` (chunk form, chunk 64), `:385-449` (recurrent),
  `:559-635` (which form runs when).
