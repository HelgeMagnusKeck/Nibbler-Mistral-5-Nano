# src/kern/gdp - GDP (Gated DeltaProduct) mixer core (Mistral 5 Nano, spec docs/nano/02-gdp.md)

Everything of a GDP layer (32 of the 40 mixers) between its input projections (`wq`, `wk`, `wv`, `wo_gate`, `w_decay`,
`w_beta`) and its output projection `wo`: causal conv + SiLU, q/k L2 norm, gates, three delta-rule updates per token,
the read, the gated RMSNorm `rmsnorm(o * silu(z)) * o_norm`. Library `fp4_kern_gdp`, header `gdp.h`, tests
`tests/kern/gdp` (`kern_gdp_tests`). The projections themselves belong to the engine (prod family).

## Interface (`gdp.h`, stable)

- `Layer`: weights as stored (`Weights`: BF16 bits of `q_conv1d`, `k_conv1d`, `v_conv1d` [C][4], `A_log`, `dt_bias`,
  `o_norm`); the projection rows `q` [rows][3072], `k` [rows][9216], `v` [rows][4608], `z` [rows][1536], `a` [rows][24],
  `b` [rows][72], each with its own stride (so they may point into stacked products), all of one element type
  `Layer::in` (`Fmt::bf16` or `Fmt::f32`; f32 values are rounded once to bf16 when read: the reference's rounding point
  of the projections, so both give the same bits); `state_base` + `state_stride` (floats); the output `out16` (bf16)
  or `out` (f32) [rows][1536], the input of `wo`; optional `q8` + `xs8` (prompt forms: also the W8A8 group codes and
  scales of bf16(n) that kern/prod's `prod8g_quantize` would write, so src/nano's GDP wo needs no pass; with `out16`
  null only those); optional `o_debug`; `round_o` (default true: o to bf16 before the gate, as the reference); `early`
  (default false: read the table and the state only after `griddepcontrol.wait`).
- Rows of q, k, v, z start 16-byte aligned (pointer and stride x element size; staged by 16-byte cp.async). a, b: any.
- Channel order as the checkpoint's projections produce it (spec 02 section 3): q `h*128 + i`, k `(h*3 + j)*128 + i`,
  v `(h*3 + j)*64 + d`, z `h*64 + d`, a `h`, b `h*3 + j`.
- State per layer and sequence (`kStateBytes` = 887,808 B; 32 layers 28.4 MB): S [24][64][128] f32 (head, value dim,
  key dim), then hist [3][16896] bf16 (raw conv inputs q | k | v, oldest first). Zero before the first token.
- `decode(L, row_state, rows_cap, s, pdl)`: row r is one new token of the sequence with state index `row_state[r]`
  (device or mapped memory, read on the device); `< 0` skips the row. Grid 24 x rows_cap.
- `prompt(L, seqs, max_seqs, s, pdl)`: `Seq {row0, nrows, state}` per sequence (device or mapped); rows in order,
  state written once at the end; `nrows = 0` = idle. Any length. Runs `prompt_split` (grid 48 x max_seqs, clusters of
  2, below); `prompt_cta` is the one-CTA kernel (grid 24 x max_seqs) with the same bits, and `prompt` takes it when
  `NIBBLER_GDP_SPLIT=0` is set at its first call (A B runs of one binary).
- `prompt_chunked(L, seqs, max_seqs, s, pdl)`: `prompt` with other bits (grid 24 x max_seqs; "Chunked form" below).
  `Layer::rows_min` / `rows_max` (prompt forms): a sequence with fewer or more rows is left alone, so `prompt` and
  `prompt_chunked` over one table can each take their sequences.
- `window(L, seqs, max_seqs, row_out, s, pdl)`: `prompt`, but the state after row r (S and hist) goes to state index
  `row_out[r]` (by launch row; `< 0`: not stored) and nothing is written back to the sequence's own state, which may be
  one of its rows' targets (each CTA reads its part first). For speculative decoding: the engine keeps W states per
  sequence ("banks"); a verified window of W rows writes row j's state to bank (b + 1 + j) mod W, and accepting k rows
  moves the sequence to bank (b + k) mod W: rollback without copies. Costs one extra S store per row (32 KB per CTA).
- Graph-capturable, no allocation, 73,856 B dynamic shared memory (`prompt_split`: 91,568 B per CTA; the attributes
  are set inside on the first call).
  PDL: trigger at the start, `griddepcontrol.wait` in every CTA before reading inputs. Two live rows / sequences of one
  launch must not share a state index.
- `early = true` (measured: 10.3 -> 7.1 us per decode layer) is legal when the table is host-written before the launch
  and no kernel that writes this layer's state can still run in the same graph launch (as for gdn's windows).
- Lazy commit (src/nano lever 28, 2026-12-23; `decode` and `window`): `Layer::pend` [max_seqs] `Pend {row0, nrows,
  put, flags}` per sequence (device or mapped), with `stage` / `ld_stage` (bf16 rows of at least `kStageRow` = 16,992:
  q | k | v at their conv channel, then a [24], b [72]; z is not kept). Pending rows `row0 .. + nrows` of the staging
  are replayed first on the sequence's state (no output, no `row_out`), with `early` before the PDL wait (they were
  staged by an earlier launch); `kPendStore` stores the state after them in place. `put >= 0`: the launch's own rows
  are staged at `put ..` (each CTA writes its head's columns of rows it has read, so `put` may equal `row0`: the
  replay has read them by then). A `window` sequence with `nrows = 0` own rows and pending rows is a flush. Without
  `pend` (null) the launch is as before.
- Row arrivals (src/nano lever 47's GDP half, 2026-12-24; prompt forms with `out16`): `Layer::done`, a word per launch
  row, 0 at the launch's start. Once a gated-norm warp has stored a head's 64 values of a row, it adds 1 to the row's
  word (warp barrier, then lane 0: `fence.acq_rel.gpu` and `red.relaxed.gpu.add`), so the row is complete at 24. The
  split kernel counts a tile's rows at the top of its next step (the stores have landed by then), the last tile's after
  the loop; the one-CTA kernel right behind the store. `decode` and `window` refuse it; null: nothing runs.
- `a4_follow(out16, ld_out16, q, ldq, u, done, seqs, max_seqs, s, pdl, ctas, smem)`: launched right after a prompt
  launch with `done` set (same seqs, nothing between), it writes the A4 rows and units of the launch's out16 rows that
  kern/prod's `prod_a4_quantize` writes (prod.h `a4_row_bytes(1536)` = 1,728 bytes at `q + r * ldq`, unit `u[r]`), each
  row once its word reads 24, and sets the word back to 0. 48 CTAs of one warp (CTA c: rows c, c + 48, .. over the
  sequences in table order), 4 KB of unused dynamic shared memory so that exactly one fits beside a split CTA per SM.
  Per row: relaxed polls with a growing `__nanosleep`, an acquire fence, the row by `ld.global.cg`, its exact maximum,
  then a4.cuh's `put()` with prod_a4_quantize's lane layout (lane l: chunks 32 j + l), so the same bytes. PDL: trigger
  at its start, `griddepcontrol.wait` before it exits (it completes after the prompt launch). The overlap needs a CUDA
  graph: on a stream the follower starts only when the prompt launch has ended, PDL or not (nsys, 2026-12-24), so
  src/nano captures the two into a graph per launch (`Forward::core_a4`).

## The kernel

One CTA of 256 threads per (head, sequence); decode is the 1-row case of the same kernel. Rows go in blocks of 8:

1. The block's q, k, v, z rows (this head's 768 values each) arrive in shared memory by cp.async, issued one block
   ahead; the gate warp's a / b inputs are loaded a block ahead into registers and kept as raw bits until used.
2. Conv: each thread owns up to 3 of the head's 704 channels (q 128, k 384, v 192), keeps their 4 taps and the last
   three raw inputs in registers across blocks (hist read at the start, written at the end), and runs the block's 8
   rows unrolled: FP32 products and sums in tap order, SiLU (approximate exp and division, the output is rounded to
   bf16 right after, spec step 2). Warp 7, lane 4t + kind: exp(g) (accurate expf / log1pf, softplus linear above 20)
   and the three betas of row t.
3. Norms: warp t for row t, 8 lanes per vector (q, k0, k1, k2), 16 values per lane, sum, 1 / sqrtf, q times 128^-0.5.
4. Scan, no barrier between rows: warp w, 8-lane group g owns value rows 8w + 2g, +1 of S[h] (lane: key dims
   4(8c + lane) .. +3, c = 0..3; 32 floats in registers). Per row: decay, then for j = 0, 1, 2: p = S k_j (per float4
   x*x + 3 fmaf, (c0 + c1) + (c2 + c3), 3 butterfly levels), S += beta_j (v_j - p) k_j (fmaf); then o = S qs.
5. Gated norm: warp t for row t: o (bf16 unless `round_o = false`), r = o * silu(z), rms over the head's 64, eps 1e-5,
   times o_norm, out (bf16x2 or float2).

Every value of a row is computed by the same operations whatever its place in a block or launch, so a prompt of T
rows, T single-row decodes and any cut of the prompt give the same bits (tested). f32 throughout (`--fmad=false`,
wanted fusions as `__fmaf_rn`).

## Split prompt kernel (`prompt_split`, 2026-12-18)

The one-CTA prompt kernel puts 24 CTAs on 48 SMs. `split_kernel` runs a cluster of 2 CTAs (320 threads) per (head,
sequence); rank r owns value rows 32r .. 32r + 31 of S[h]. Rows of S never meet within a step, so each row still gets
the one-CTA kernel's operations in its order (same lane -> key dim map, sums, two rows per 8-lane group): decode's bits.

- 4 consumer warps scan their 32 rows, a tile of 8 rows per barrier pair (FULL / EMPTY named barriers, 3 stages).
- 6 producer warps fill the stages a tile ahead: warps 0..3 conv + L2-norm q, k0, k1, k2 (both CTAs compute all four),
  warp 4 the conv of this CTA's v rows, warp 5 the gates; conv inputs by cp.async a tile ahead, gate inputs and z in
  registers. Warps 4 and 5 also run the gated norm of a finished tile (rows 2m + rank), which needs o of all 64 rows.
- Only o crosses the cluster: each consumer group stores its o into both CTAs, the remote one by `st.async`, which
  counts its bytes on the receiver's mbarrier (6 o slots: the pipeline note in `gdp.cu` says why that is enough).

Steps (bf16 or f32 input, 1,024 rows, us per token and layer, one-CTA kernel 0.99): the first version (q/k split
between the CTAs and sent across, 2 stages, release/acquire mbarriers) 0.79; `st.async` with expect_tx and 3 stages
0.79 -> 0.73 with cp.async prefetch; 4 consumer warps with two rows per group 0.71. Taken apart (consumers alone 0.43,
producers alone 0.34, no cross-CTA waits 0.47), the waits on the sibling cost most: every tile waited for the
sibling's half of q/k. Computing all four vectors in both CTAs (inputs read twice, from L2) and moving the gated norm
behind the tile's FULL arrival: 0.54 (A B B A in one run: one-CTA 0.990 / split 0.546, 0.542 / one-CTA 0.987).

## Chunked form (`prompt_chunked`, src/nano lever 76, 2026-12-26)

The recurrence of 16 tokens at once on the tensor cores: src/nano's option `prompt_gdpc`. Not decode's bits; `prompt`,
`decode` and `window` are unchanged.

**Why it is allowed.** Within a token the three updates are plain delta-rule steps on the same S (decay once, then S
<- S + beta_j (v_j - S k_j) k_j^T), with nothing nonlinear between tokens: q, k, v and the gates come from the inputs
alone, S enters only as S q and S k. So T tokens are 3T rank-1 steps, a GDN over a three times longer sequence (spec
02 6.2), and 16 tokens are one block update of rank 48. With G_t the product of the decays up to token t, P[t][r] the
one from r + 1 to t, t(s) the token of step s, S0 the state before the run:

- X_Q = S0 Q^T, X_K = S0 K^T (the only products with the state);
- the 48 steps' differences D, column s = beta_s (v_s - S_s k_s), solve D (I + A)^T = (V - G X_K) diag(beta), A
  strictly lower triangular from the keys' products: three blocks of 16 (T_B = (I + A_BB)^-1 diag(beta) by forward
  substitution in f32, the parts between blocks as products);
- o_t = G_t X_Q[t] + the steps up to t; S = G_15 S0 + D diag(P[15]) K.

P is built from products of the decays, never quotients: a head whose exp(g) underflows to 0 is exact.

**The kernel.** One CTA of 12 warps per (head, sequence), 77,632 B of shared memory, two run stages. Four consumer
warps own 16 value rows each; their part of S stays in the f32 accumulators of m16n8k16 products for the whole launch,
so the state is read and written once and a pair of accumulator tiles, rounded to f16, is directly the A operand of
the next run's S0 K^T (no shuffles). 129 products per warp and run. Eight producer warps fill a stage ahead: q and
k_0..2 (conv, SiLU, norm; 4 channels per lane), v_0..2 (2 channels per lane), the gates and P; then the key products
M, N and T_B; and the gated norm of the run finished two runs ago. The values going in are the scan's (the same bf16
rounding points; a tie may fall the other way).

**Error** (`kern_gdp_tests`, random weights; relative to the largest value, max / rms): against FP64 after 300 rows
from zero o 5.3e-4 / 5.3e-4, out 3.3e-3 / 1.3e-3, S 6.4e-4 / 5.2e-4; the scan there o 1.8e-4 / 1.1e-5, out 1.4e-3 /
6.7e-5, S 1.6e-5 / 1.3e-6. Against the scan after 970 rows from a warm state o 6.5e-4 / 5.4e-4, S 4.6e-4 / 5.3e-4: it
does not grow with the length (every run rounds S0 afresh, the state itself stays f32). hist is exact. The values
depend on where a launch starts a run, so on how a prompt is cut; the same launch gives the same bits.

**Speed.** `kern_gdp_tests wy`, one sequence of 8,192 rows, us per token and layer, the two forms in turn in one run:

| rows in | scan, median (best) | chunked, median (best) | read by the chunked form |
| --- | ---: | ---: | ---: |
| f32 (what src/nano's input product writes: 74 KB per row) | 1.337 (1.259) | 0.404 (0.369) | 183 GB/s |
| bf16 (37 KB per row) | 1.130 (1.043) | 0.295 (0.284) | 126 GB/s |

The machine was loaded by other builds and its GPU clock low there. At nearly the full clock (1,024 rows, a later run):
f32 rows 0.554 (0.547) -> 0.334 (0.318), bf16 rows 0.690 (0.539) -> 0.226 (0.207). The f32 rows alone take about
0.28 us per token at 270 GB/s, so the chunked form ends at the bytes of its input rows, not at its arithmetic.

Steps: the first version 0.742 against the scan's 1.349 (f32 rows, the machine loaded as above): the producers waited,
not the products. `row < n ? .. : 0` and the slow paths of expf, 1 / x and sqrtf put every conv value into a branch of
its own, so a lane's 64 values of a run ran one latency chain after the other. Without branches (approximate exp,
reciprocal and root, the rows past the end masked, the last inputs read again at the end) and with v spread over three
warps so that the four schedulers hold equal work: 0.404.

## Tests (`kern_gdp_tests [check] [speed] [prof] [follow] [wy]`, 2026-12-18; 2026-12-26 2,066 checks with section 11, PASS)

Random weights in the checkpoint's ranges (A_log -4.47..7.84 including one head whose exp(g) underflows to 0,
dt_bias -10.2..3.8 and one at 25 for the linear softplus), inputs N(0, 1), against an FP64 CPU reference written from
spec 02 section 4 (direct three-update recurrence, the reference's bf16 rounding points), relative to the largest
value:

| Check | max | rms |
| --- | ---: | ---: |
| prompt 48 rows from zero: o | 2.2e-4 | 1.6e-5 |
| out f32 (o rounded to bf16 as the reference) | 1.6e-3 | 1.4e-4 |
| S after 48 rows | 5.7e-4 | 3.2e-5 |
| batched decode (32 rows, 40 states, 5 skipped): out / S | 1.9e-3 / 4.9e-5 | 1.6e-4 / 2.0e-6 |
| out16 (bf16 output) | 2.2e-3 | 1.6e-3 |
| out f32 with `round_o = false` | 1.0e-4 | 1.3e-5 |

hist bit-exact everywhere. The errors are set by the reference's bf16 rounding of the conv output, not by the f32
recurrence: 70 of 811,008 conv values lie within 2^-22 of a bf16 rounding tie, where f32 and FP64 may pick different
neighbours (one bf16 step in one channel); with o rounded to bf16, the same happens to o. Bit-identical: 48 single-row
decodes == one 48-row prompt (out, o, S, hist); chunks 1, 2, 3, 5, 8, 13, 16 with `early` and PDL == one prompt; 32
1-row sequences of a prompt launch == the batched decode; f32 input rows == their bf16 rounding; out16 == bf16(out);
`window` with two sequences in one launch (4 rows after a 5-row prefix, the last row into its own read state; 3 rows
from zero, the last not stored): every stored state == the state of a prompt up to that row, outputs == the prompt's,
the unstored sequence's state untouched. Skipped rows and unused states untouched. Section 8: `q8` codes and scales ==
kern/prod's `prod8g_quantize` of out16, for `prompt_cta` and `prompt_split`, with and without out16 (out16 and the
states unchanged by it). Sections 1-6 run `prompt` (the
split kernel); section 7: `prompt_split` == `prompt_cta` for 4 sequences in one launch (1000, 13, idle, 11 rows, from
states after a 21-row prefix), f32 in / f32 out + o and bf16 in / bf16 out: out, o, S and hist bit-identical.
Section 9 (the lazy commit, 2026-12-23): 3 slots x 2 banks, window launches as src/nano's step() and accept() make
them in three forms (eager; the last row stored and refused rows pending; nothing stored and kept rows pending, the
one src/nano uses), windows of 1..33 rows with every kept count in random order, the rest of a window junk rows,
1-row decode launches with pending rows, slots left out of a launch, 1-row windows, `early` with PDL, random switches
between the forms, flushes of one slot and of all slots in one launch: every kept row's output and every flushed state
(S + hist) bit for bit equal to a reference fed only the true rows by `prompt_cta`.
Section 10 (`a4_follow`, 2026-12-24, 160 checks, Windows and WSL): one sequence of 1,000 rows, 4 sequences in one launch
(1,000, 13, idle, 11), 2 sequences in 2 launches, one sequence in 4 launches (301, 5, 600, 117), each twice on the same
rows and states (the second pass reuses the row words the first set back to 0); split and one-CTA kernels with PDL and
without on the stream, and split + PDL as a graph per launch with one exec updated while earlier launches are queued:
A4 rows == `prod_a4_quantize` of out16 (all 1,728 bytes of every row) and units bit for bit, the gap behind each row
and rows outside the launches untouched, out16 and the states as without the follower, every row word 0 at the end.
The same with the chunked form, and with a table cut by rows between `prompt_split` and `prompt_chunked`.
Section 11 (the chunked form, 2026-12-26; `wy` runs it alone, then the two forms' times): the errors in "Chunked form",
from zero and for 4 sequences in one launch (970, 37, idle, 1 rows; f32 and bf16 rows) against the scan; hist exact, no
row outside the launch written, the idle sequence's state untouched, the same launch twice the same bits, one table cut
by rows between two launches == each form alone.

## Measured (2026-12-18, battery, eco mode, `kern_gdp_tests speed`, best of 12-15)

| Case | us per layer | state traffic |
| --- | ---: | ---: |
| decode 1 row, 32 layers in a graph, PDL (each layer its own state, 28 MB per pass) | 10.3 | 173 GB/s |
| the same with `early` | 7.1 | 249 GB/s |
| decode 4 rows, 8 layers, `early` | 28.5 | 249 GB/s |
| decode 32 rows, 8 layers, `early` | 234 | 243 GB/s |
| decode 1 row, one launch after an L2 flush, between two events (launch included) | 15.8 | |
| prompt 1,024 rows, one sequence, one-CTA kernel | 0.97 per token | |
| the same, split kernel (plugged in, 2026-12-18) | 0.54 per token | |

Lazy commit (2026-12-23, plugged in, `kern_gdp_tests speed` section b2: the GDP core of 32 layers in a graph with
`early` and PDL, us per layer, best / median):

| Window | 1 slot x 2 rows | 8 slots x 2 rows |
| --- | ---: | ---: |
| eager (each row's state stored) | 11.7 / 11.9 | 93.8 / 95.2 |
| last row stored; keep 2 / keep 1 (replay + 2 stores next) | 8.4 / 8.6, 12.1 / 12.2 | 64.2 / 65.4, 102.5 / 103.1 |
| nothing stored; keep 2 / keep 1 (replay before the wait) | 9.2 / 9.5, 8.8 / 9.0 | 68.9 / 69.5, 65.5 / 67.3 |
| eager again | 11.3 / 11.4 | 94.5 / 95.6 |

`a4_follow` (2026-12-24, `kern_gdp_tests follow` under nsys, one 8,192-row sequence, chains of 8 launches): in a graph
per launch it starts 0.4 us after the split core and ends 2.0-4.4 us after it; the core takes the same time with it as
alone (4,828-4,852 against 4,833-5,002 us in the steady rounds). kern/prod's pass ends 128-145 us after the core. On the
stream the follower runs after the core: 500 us with 48 CTAs, 262 with 96. Re-capture + exec update + launch: 15-18 us
of host time on Windows, 9 in WSL. src/nano README "GDP wo's A4 rows beside the GDP core" has the engine's numbers.

Decode is at the state's bytes (S read + written, 1.78 MB per row and layer; 272 GB/s would be 6.5 us). The prompt is
the serial form: 31 us per token for 32 layers. Profile (Nsight Compute, clock64 phases per block of 8 rows):
scan ~11,900 cycles, conv + gates ~5,400, norms ~600, gated norm ~1,000. The scan issues ~404 instructions per warp
and row (192 FFMA, the rest the decay, combines, shuffles, loads) at ~0.55 per scheduler and clock: shuffle latency and
FFMA register reads (gdn README "Why the scan is built like this"); 16 warps with one row per group were no faster
(A B B A, 1.14 vs 1.11 us), and ordering the FMAs for operand reuse changed nothing measurable. Steps taken so far:
3 barriers per row and IEEE divisions everywhere 4.70 us per token -> blocks of 8 rows staged by cp.async 1.11 ->
gate inputs kept raw until used (the gate warp had waited for its load in every block, 29 % of all stall samples at
the barrier after the conv), conv unrolled over the block 0.97.

The split kernel's consumers alone take 0.43 us per token: below that only with fewer instructions per row, or the
chunked form (built 2026-12-26, above). Next for that one: bf16 rows from the product in front of it.
