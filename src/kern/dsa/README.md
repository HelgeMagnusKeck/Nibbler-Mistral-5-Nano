# src/kern/dsa - DSA attention for contexts beyond 2,048 tokens (Mistral 5 Nano, spec docs/nano/03-attention.md)

Everything of one of the 8 attention layers between its input products and `wo`: the KV and indexer-key caches,
indexer scores, the exact top-2048, sparse multi-query attention of the 16 heads. Library `fp4_kern_dsa`, header
`dsa.h`, tests `tests/kern/dsa` (`kern_dsa_tests`). The products (`wq`, `wk`, `wv`, indexer `wk`, `weights_proj` on
x, indexer `wq_b` on LayerNorm(x)) and `wo` belong to the engine.

## Interface (`dsa.h`)

- `Layer`: input rows `q` [4096], `k` [256], `v` [256], `ik` [128] (indexer wk x, before k_norm), `iq` [512] (wq_b
  output), `iw` [4] (weights_proj), each with its own stride (they may point into stacked products), all of one type
  `Layer::in` (`Fmt::f32`: rounded once to bf16 when read, the reference's rounding point; or `Fmt::bf16`, same bits);
  `k_norm_w/b` (bf16 bits); caches `kv` (`KvFmt::bf16` 1,024 B per slot [K | V], or `KvFmt::fp8` 528 B [K e4m3 | V
  e4m3 | 4 f32 scales per 128 values], spec 4.6), `ikc` [slot][128] e4m3 + `iks` [slot] f32 (spec 4.2); output `out16`
  (bf16) or `out` (f32) [rows][4096] = the input of wo; optional `q8` + `xs8` (prompt only: also the W8A8 group codes
  and scales of bf16(o) that kern/prod's `prod8g_quantize` would write, so src/nano's DSA wo needs no pass; with
  `out16` null only those); optional `a4` + `ld_a4` + `a4u` (prompt only, the one-CTA form, not with `q8`: the A4
  rows, two NVFP4 terms and one unit per row, that kern/prod's `prod_a4_quantize` would write; the CTA holds the whole
  row, so the unit's amax is a CTA reduction; src/nano lever 47; `prompt_split()` says which form a launch takes, and
  a split launch refuses `a4`); optional `att8` (prompt only, `KvFmt::fp8` only, 2026-12-26: the attention on FP8
  tensor cores, kernel 5 below; other bits than the exact form and `decode`, a row still has the bits it has alone);
  `sc` = scratch; optional `marks`.
- `Row {base, pos}` per row (device or mapped memory, read on the device, so one graph serves every round): slot =
  base + position; `pos < 0` skips the row. A row attends to 0..pos of its sequence, itself included.
- `append(L, rows, n)`: K, V, indexer key of every live row into the caches, plus the FP8 indexer query and head weights
  of rows with pos >= 2048 into the scratch. `decode` and `prompt` call it first; alone it fills caches. With `L.iq`
  null it writes no query, so it takes any number of rows and leaves the scratch alone: the Nano engine's rows whose
  attention output nobody reads (src/nano README "Dead ends of prompt reads").
- `decode(L, rows, rows_cap <= 64, ctx_cap)`: any mix of sequences, each row on its own (speculative windows too).
- `prompt(L, rows, rows_cap, ctx_cap <= kMaxCtx = 2^24)`: rows of one sequence (one base), any positions. The same bits
  as `decode`, row for row. Stores no scores (round 3).
- `index_norm(x, w, b, out)`: bf16(LayerNorm(x)) for the wq_b input (spec 4.3), for the engine to run before wq_b.
- `scratch_bytes(rows_cap, ctx_cap)` / `carve()`: one block, `cudaMemset` to zero once after allocation (hist and the
  candidate counters must start at zero; every launch leaves them zero). About 107 KB per row up to 256K keys (candidate
  list 48 KB, block maxima 33 KB, histogram 16 KB, selection 8 KB) plus the decode share of min(rows, 64) x ctx x 4 B
  (scores; shared with the block maxima) and the split-attention part. Measured: 2,048 rows at 4K / 32K / 128K / 1M
  keys 187 / 254 / 255 / 463 MB (round 2: the f32 scores alone 34 MB / 268 MB / 1.07 GB / 8.6 GB); 8,192 rows at
  128K 914 MB (4.4 GB). Smaller than round 2 from about 32K on, larger below (the per-row lists): the engine can now
  size its prompt chunk by this function instead of the T x ctx x 4 B score budget.
- `prompt_scratch_bytes(rows_cap, ctx_cap)` / `carve_prompt()` (lever 26, 2026-12-23): a scratch for prompt launches
  only. No decode share, no split part, no stats; the block maxima and the candidate list share one piece per row (pass
  1 is done with the maxima before pass 2 lists); the threshold kernel zeroes each row's counter and histogram itself
  (`Scratch::zeroed` false), so the block need not start zeroed and other kernels may use it between launches. About
  74-76 KB per row up to 384K keys against carve's 107 KB plus the decode share: 2,048 rows at 64K 152 MB, 4,096 rows
  304 MB. `prompt()` never splits on it (fewer than 24 rows take the per-row form, the same bits). The engine carves it
  from work memory that is dead while an attention layer runs (src/nano/README.md, lever 26).
- Round 3, additive: `Scratch::bmax`, `ld_bmax` (block maxima, the memory of `scores`), `Scratch::ystate` (selection
  state per row), `kMaxCtx`; `hist`, `cand`, `ccount` are now per row of the launch (they were per decode row). Call
  signatures unchanged.
- Round 4: no interface change, same scratch size. `bmax` holds each block's largest order key (all 32 bits, no
  offset); `stats[1]` (tests) sums the further passes over the rows.
- Graph-capturable, no allocation. PDL: every kernel triggers at its start and runs `griddepcontrol.wait` before
  reading anything. Dynamic shared memory up to 83 KB (prompt attention 45 KB: two CTAs per SM); the attributes are
  set inside on the first call. Two live rows of one launch must not share a slot.

## Kernels

1. `append_kernel`, one CTA per row: thread i writes K[i], V[i] (fp8: amax per 128 by warp max, scale
   2^ceil(log2(amax/448)), 1 if amax = 0); warp 4 the indexer key (LayerNorm FP32 eps 1e-6, k_norm, bf16, e4m3 with a
   pow2 scale per token, floor 1e-10); warps 0-3 the query heads (e4m3, pow2 scale per head folded into the head
   weight w' = bf16(iw) * 512^-0.5 * s_q, exact since ReLU commutes with a positive scale).
2. `score_kernel<G, MODE>`: I(t, s) = s_k * sum_h w'_h relu(qc_h . kc(s)) on FP8 tensor cores (mma m16n8k32 e4m3, the
   cached bytes used as stored: lane t reads bytes 32 t .. 32 t + 31 of a key or query, words 2 s, 2 s + 1 are k-step
   s). Prompt (G = 2, 32 rows per CTA): the queries are the stationary A operand in registers, 8 keys are B; a round's
   16 scores per lane are computed first, then the mode's epilogue. Decode (G = 1, one row per CTA): 16 keys are A, the
   row's 4 heads B, the 4,096-bin histogram of the scores' top 12 order-key bits fused. Same products, same k order,
   same epilogue operations, so the same bits: an mma entry does not depend on which operand holds which vector (a
   check runs 1M entries with swapped operands). Keys stream through two 4 KB stages per stream filled by bulk copy
   (TMA) with an mbarrier each. The bulk copy's destination is `.shared::cta` (2026-12-20, as master's kern/hc for
   issue #4): with `.shared::cluster` ptxas branched every copy to a driver routine for a remote CTA
   (`__cuda_syscall_cp_async_bulk_unicast`, a `CALL.ABS` in the three `score_kernel`s, `cuobjdump -elf` lists it),
   and the first launch made the driver raise the stack limit from 1,024 to 13,408 bytes for every thread of the GPU:
   0.87-0.89 GiB of the share, already in the Nano server's first round (a 74-token request). Same bits
   (`kern_dsa_tests` 94 checks, `nano_long` streams digest, `nano_slots` and `nano_golden` digests unchanged).
3. Top-2048, exact, ties to the lower position (order key = float bits flipped, -0 = +0; 64-bit key (order key,
   ~position) is a total order):
   - decode: `filter_kernel` (many CTAs per row) finds the bin of the 2048th key from the histogram, writes every
     definite position as a bit and appends the bin's keys to a candidate list; `cut_kernel` (one CTA per row) cuts
     the candidates by 10-bit radix passes and lists the bitmap ascending. A bin of more than 6,144 keys: refine
     passes over the stored scores.
   - prompt, no stored scores: pass 1 (`score_kernel<2, max>`, rows of more than 6,144 keys) keeps per row the largest
     order key of every block of B = 1..32 keys (4,096 to 8,191 blocks up to 256K keys, B = 32 beyond). `lk_kernel`
     (one CTA per row) finds the threshold (L, Lp): L = the 2048th largest block maximum (12 + 12 + 8 bits), Lp = the
     last position of the need-th lowest block whose maximum is L (12 + 12 bits of block index). 2048 blocks then hold
     a key of their own with order key > L, or = L at a position <= Lp, so the top 2048 are among those keys. Pass 2
     (`score_kernel<2, filter>`) recomputes the same scores and lists them (float compare against L's score, then the
     exact test for the few that pass; staged in shared memory, one global append per row and CTA); rows of at most
     6,144 keys list every key in place. `ycut_kernel` (one CTA per SM, looping over the open rows) cuts each list
     exactly in shared memory and writes the 2048 positions ascending (dense rows: one ordered compaction; others: a
     bitmap of the row's positions up to 393,216 keys, a bitonic sort beyond). A list of more than 6,144 keys: its
     12-bit histogram narrows the 64-bit key, the next pass selects the keys above the bin outright and lists the bin;
     at most 6 passes. Keys tied with L go into that histogram by position (bins below L >> 20, which no listed key
     uses; up to 11 bits), so a cut inside a tie takes one further pass instead of three more over equal score bits.
4. `attend_kernel`: the row's list (selection, or 0..pos) in fixed groups of 64 keys (two 32-key chunks, online
   softmax inside a group); S = QK^T (four independent partial sums over the k-steps, added in a fixed order) and
   O = PV on BF16 tensor cores, P as bf16 hi + lo, K / V by cp.async (fp8: through registers, decoded exactly) with
   ldmatrix; the CTA's part of the selection list is staged in shared memory first. Decode: one CTA per group (two
   stages: both chunks' loads in flight), `merge_kernel` merges the group states in ascending order. Prompt: one CTA
   per row merging in registers with the same `merge_state` (split like decode when fewer than 24 rows); one stage
   of K and V (45 KB, two CTAs per SM): chunk c + 1's K is loaded once S of chunk c is computed, its V once O is
   updated. The arithmetic depends only on the list, so decode and prompt give the same bits, and a row with
   pos < 2048 is exactly dense attention. FP8 KV (lever 48, 2026-12-23): the codes go through registers, chunk c + 1's
   K and V in flight while chunk c is computed; the per-row form reloads each half with chunk c + 2's as soon as it is
   stored (before: both loaded at the top of the chunk, so K had only S = Q K^T to arrive); one slot address and one
   16-byte load of the slot's 4 scales per key for both halves; the decode by bits (`e4m3x16_fast`: per pair a byte
   permute with sign fill, a shift, a mask and one bf16x2 multiply by 2^120 s, exact for scales 2^-117 .. 2^7 and
   codes other than NaN; other pieces take the cvt path, one test for all of a thread's pieces). The split form keeps
   the cvt decode (measured below) and shares only the slot address.
5. `attend8_kernel` (`Layer::att8`, src/nano option `prompt_dsa8`): the same attention with every operand in e4m3 (mma
   m16n8k32): K and V as cached (no decode, 512 B instead of 1 KB per key in shared memory), the queries rounded with a
   power-of-two scale per head, the softmax weights P rounded with the V scale folded in (a P per half of the 256 dims,
   in units of the largest V scale so far, x 256). S and the sum of P stay f32. One CTA of one warp per row, five per
   SM, never split: chunks of 32 keys in list order against one softmax state in the warp's registers (running maximum
   M, sum l, O; O and l are rescaled only when M or a V unit grows). One stage of K and V (17 KB): chunk c + 1's K is
   loaded once S of chunk c is computed, its V once O is updated. No CTA barrier. The keys are dealt to the tensor
   cores' columns so that a lane computes S for the keys whose P it packs: no exchange.

## Tests (`kern_dsa_tests [check] [speed] [pspeed [T=n] [C=ctx] [Q=noise] [Z=1] [X=cap] [P=rows] [K=8|16] [A=1] [R=T,C,X,P[,S[,A]] ...]] [prof]`, 2026-12-26, 133 checks, PASS)

2026-12-26 (lever 25): 133 checks. New, `att8` over set E (dense, dense and sparse, 1,000 rows with a skipped one) and
the last 100 rows of each long set on fp8 caches: the rows against an FP64 model of the rule (queries and P rounded to
e4m3, the units growing with the list), largest error 2.7e-4 of the row's largest |o|, 2e-6 but for one set; their relative l2 distance from
the exact form 0.03 to 0.05 on average, 0.062 at most; rows alone and the last 7 rows == the launch's rows bit for bit; out16 == bf16(out), `q8` and
`a4` == kern/prod's quantizers of out16; a skipped row untouched. pspeed: A=1 (or a sixth value of R=) for `att8`.

2026-12-23 (levers 26, 48): 97 checks. New: the rows of Z and H on a `carve_prompt` scratch filled with 0xFF before
each launch, 100 rows in one launch and 10, == the zeroed `carve` scratch's rows bit for bit (sel, out); the FP8
attend's decode against the cvt path for every e4m3 pair at scales 2^-140 .. 2^20 (0 of 84,410,368 registers differ,
8,064,500 cases on the fast path). pspeed's engine-like options: X the launches' ctx_cap, P rows per launch (the chunk
in pieces, stage times summed over them), K one KV format, R= runs of their own in one process (S=1: on carve_prompt).

Inputs from a hash per (seed, position) in realistic ranges, against an FP64 CPU reference written from the spec. Error
of scores relative to the row's largest, of attention relative to the row's largest |o|:

| Case | scores | selection | attention |
| --- | ---: | --- | ---: |
| A random, 5,000 positions, 41 rows | 1.1e-7 | exact, 22 of 22 rows; 0 swaps vs FP64 | 1.3e-6 (dense 2.4e-6) |
| B keys repeat every 500 (ties at the cut) | 8.9e-8 | exact, 18 rows | 1.1e-6 |
| C1 one key for all 9,000 (all scores equal) | 2.9e-8 | positions 0..2047 | 1.0e-6 |
| C2 one key + 2 % noise, 12,000 | 2.0e-7 | exact | 1.1e-6 |
| E fp8 KV, 3,000 | 8.5e-8 | exact | 9.4e-7 (dense 9.6e-7) |
| F 65,536 by append + mixed decode batch | 9.8e-8 | exact | 1.1e-6 (batch 8.6e-7, dense 1.8e-6) |
| G long prompts up to 400,000 positions, 17 rows | 1.2e-7 | exact | 1.4e-6 |
| Z every score <= 0, half exactly 0 (a tie), 140,000 | 1.0e-7 | exact: the first 2048 zeros | 1.2e-6 |
| H one indexer query + 10 % noise per row, 140,000 | 1.2e-7 | exact (neighbours share 1,692 keys) | 1.6e-6 |

G covers both sides of the dense limit (6,144 keys), the block-size steps (32,768, 65,536, 131,072), 140,000 keys and
400,000 (past the cut's bitmap: the bitonic path). Z (the four indexer heads share a query, head weights negative):
first list 38,581 keys, one further pass per row (checked: 100 passes for 100 rows; round 3 took four). C1 rows no
longer need a further pass (round 3: 15 of 16; its 27-bit threshold listed every key of the tied value). Caches exact,
indexer queries and weights exact, index_norm 0 of 12,288 off. Every attention error equals round 3's to three digits
(same arithmetic). Bit-identical: the decode of every checked prompt row (sets A, B, C1, C2, E, G, Z, H) == the prompt row (sel and
out; the decode scores also serve as the reference for the prompt rows, which store none); decode rows (2047, 2048,
4000, 4999, ties, all-equal, near-equal, fp8) == their prompt rows; a 10-row prompt (split) == the 1,024-row chunk;
bf16 input == f32 input; out16 == bf16(out); `q8` codes and scales == kern/prod's `prod8g_quantize` of out16 (1,024
rows one CTA each, 10 rows split + merge, with and without out16); `a4` rows and units == kern/prod's
`prod_a4_quantize` of out16 (1,024 rows, with and without out16), a 10-row split launch refuses `a4`; skipped rows untouched; mma e4m3 with swapped operands, 0 of 1,048,576
entries differ. Selection is checked exactly against the top-2048 of the GPU's own scores and against the FP64 scores
up to swaps within the score error at the cut.

## Measured: decode (2026-12-18, battery, eco mode, `kern_dsa_tests speed`, 1 row, one layer, captured graph)

Round 4 against round 3 (A B B A, best / median): 32K 47.4 / 47.8, 47.5 / 48.5 us against 47.5 / 48.8, 47.8 / 48.5;
128K 94.6 / 96.0, 93.5 / 95.6 us against 94.9 / 95.9, 95.6 / 95.6: unchanged (the split form keeps its two stages;
this session's GPU state was faster than round 3's below).

Read bandwidth in the same run 280-285 GB/s. Cold L2 by reading 256 MB ("clean": as after a layer's weight reads);
"dirty" = after writing 256 MB. Round 2 against round 3 in one session (A B B A, best / median):

| ctx | round 2 | round 3 | score stage | filter | cut | attend |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 51.4 / 52.5, 51.5 / 52.5 us | 51.4 / 53.5, 51.4 / 51.5 us | 21.5-22.6 us | 8.1-8.2 | 8.2 | 15.4-17.4 |
| 131,072 | 100.4 / 102.0, 101.8 / 102.8 us | 98.6 / 99.6, 98.0 / 99.6 us | 65.5 us (17.3 MB, 264 GB/s) | 8.2-10.2 | 10.2-12.3 | 16.4-17.4 |

Stage medians of the four runs (both builds), without PDL, each including its launch gap in the graph (append
5.4-5.8). An earlier round-3 decode kernel with the prompt layout (the one row's queries as A, most mma rows idle)
was slower than round 2 beyond the GPU-state drift; keys as A brought it back.

## Measured: prompt (2026-12-18, `kern_dsa_tests pspeed [T=n] [C=ctx] [Q=noise] [Z=1]`, one layer, f32 inputs, cold L2)

One chunk of T rows at the end of a context of ctx positions, `prompt()` as a whole (append, scores, selection,
attention), best of 8 (3 for T x ctx > 3e8); x 8 = the 8 DSA layers. "Q 0.1": one indexer query for all rows plus 10 %
noise per row, so neighbouring rows share about 1,700 of their 2,048 keys as in real text (independent queries share
32 at 128K, 1,450 at 4K where a row takes 2,048 of 2,049..4,096 keys).

Round 4 against round 3, T = 2048, A B B A in one session (round 3 from its run in the same GPU state):

| KV | ctx | round 3 | round 4 | per token x 8 layers | round 4 stages: pass 1 + threshold / pass 2 / cuts / attend |
| --- | --- | ---: | ---: | ---: | ---: |
| bf16 | 4K | 3.32 ms | 2.66, 2.65 ms (-20 %) | 10.4 us | 0.01 / 0.13 / 0.26 / 2.23 ms |
| bf16 | 32K | 7.49 | 5.39, 5.42 (-28 %) | 21.1 us | 1.03 / 0.92 / 0.55 / 3.21 |
| bf16 | 128K | 18.27 | 14.59, 15.27 (-18 %) | 57.0 us | 2.62 / 2.81 / 0.78 / 8.83 |
| bf16 | 128K, Q 0.1 | 8.27, 8.45 | 7.98, 8.49 | 31.2 us | 2.71 / 2.60 / 0.54 / 2.78 (round 3 attend 3.27-3.33) |
| fp8 | 4K | 5.09 | 3.41, 3.42 (-33 %) | 13.3 us | 0.01 / 0.13 / 0.26 / 2.98 |
| fp8 | 32K | 7.20 | 5.52, 5.56 (-23 %) | 21.6 us | 1.01 / 0.92 / 0.55 / 3.50 |
| fp8 | 128K | 13.00 | 10.79, 11.38 (-15 %) | 42.1 us | 2.85 / 2.75 / 0.98 / 5.36 |
| fp8 | 128K, Q 0.1 | 10.69 | 8.94, 9.23 (-15 %) | 34.9 us | 3.00 / 2.52 / 0.59 / 3.58 |

Single runs at 128K, bf16 (round 3's from its own session, below): T = 512 4.40 ms (4.94), T = 8192 63.15 ms (69.41).

Every row a tie at score 0 (`Z=1`, 128K, bf16): round 3 52.0, 52.1 ms (cuts + further passes 40-45 ms: four passes
per row), round 4 21.6, 19.7 ms (9.4 ms: one pass per row; pass 2 itself 5.4-5.9 instead of 2.6, it lists about
20,900 keys per row).

Round 3 against round 2, T = 2048 as A B B A in one session (both runs):

| KV | ctx | round 2 | round 3 | per token x 8 layers | round 3 stages: pass 1 + threshold / pass 2 / cuts / attend |
| --- | ---: | ---: | ---: | ---: | ---: |
| bf16 | 4K | 3.34 ms | 3.37, 3.34 ms | 13.0 us | 0.01 / 0.13 / 0.27 / 2.86 ms |
| bf16 | 32K | 7.60 | 7.60, 7.49 | 29.5 us | 1.10 / 0.95 / 0.56 / 5.25 |
| bf16 | 128K | 22.67 | 17.33, 17.36 (-23 %) | 67.8 us (88.6) | 2.57 / 2.65 / 0.76 / 11.57 |
| fp8 | 4K | 5.05 | 5.05, 5.04 | 19.7 us | |
| fp8 | 32K | 7.17 | 7.69, 7.28 | 28.9 us | |
| fp8 | 128K | 17.91 | 13.16, 12.63 (-28 %) | 50.3 us (70.0) | 2.90 / 2.68 / 0.72 / 6.84 |

Single runs, bf16: T = 512: 4K 1.05 -> 1.04 ms, 32K 2.08 -> 2.15, 128K 5.97 -> 4.94 (scratch 312 -> 106 MB); T =
8192: 32K 27.71 -> 27.03, 128K 90.46 -> 69.41 ms (scratch 4.4 GB -> 914 MB).

This laptop's GPU runs in one of two states about 20 % apart (the 4K attend 2.9 or 3.5 ms) that change between
processes; pspeed warms up for half a second first, and comparisons are only taken within one A B B A session in the
same state.

What round 4 measured on the way (128K, Q 0.1 unless noted). Round 3's attention: 3.1-3.3 ms, without its compute
(loads only) 2.59, without its loads 2.26: 4 GB from L2 at 1.55 TB/s against the 1.7-1.8 measured, and the mma at 46
TFLOPS of an estimated 95 (half the FP8 rate measured; four warps per SM, three barriers per chunk). One stage per CTA with one CTA per SM: 4K 2.91 ->
3.49 ms (the loads' latency shows); with two CTAs per SM (45 KB, 214 registers): 4K 2.92 -> 2.23, 128K 3.05-3.63 ->
2.49-2.52, 128K independent queries 11.7-12.0 -> 8.8-9.0 ms: kept. L1-allocating copies (cp.async.ca): 4K 2.22 ->
2.30, dropped. Staging the union of several rows' keys once (each row keeps its own k-steps, so decode == prompt
holds, reading the stage through per-lane ldmatrix addresses), counted on these selections: two rows stepping through
their 32-key chunks together need 44 keys a step instead of 64 (0.69; 4K 0.60-0.75; Q 0.3 0.85), the pair's union
streamed in position order 0.59, four rows 0.45; but a stage of up to 64 keys x 1 KB, double-buffered, does not fit
99 KB per CTA, and one CTA per SM gives up the latency hiding the two CTAs provide. Not built: attention now runs at
the L2 floor (4 GB at 1.8 TB/s = 2.3 ms; 4K measures 2.23), only such sharing could go lower, for a far more complex
kernel. fp8 KV is slower than bf16 when the KV sits in L2 (128K Q 0.1 attend 3.5-3.6 against 2.6-2.8 ms; codes
through registers, decoded on the way): bf16 is the faster format unless memory decides. Ties: per-block counts of
the keys equal to the block maximum in pass 1 would let a tie fit the first list (no further pass), at an estimated
10-30 % more pass-1 work on every row; not done while the share of tie rows in the real model is unknown.

What round 3 measured on the way (pass 2 at 128K unless noted): the score passes were bound by their epilogue, not by
the mma nor the key stream: full pass 3.4 ms, without the epilogue 1.75, without the mma 2.66, neither 1.09 (FP8 mma
peak measured 16 cycles per m16n8k32 per SM sub-partition = 190 TFLOPS; L2 reads 1.7-1.8 TB/s). The 16 scores of a
round first, then one epilogue per round (no branch between the tiles, so the mma of one tile overlap the head sums of
the previous): pass 1 5.34 -> 3.74 ms. Filter by a float compare against the threshold and one loop over the hits with
the scores picked by selects (the old per-element test with 16 divergent branches): 4.15 -> 3.56 -> 2.5 ms. Pass 1:
the lane's float maximum before packing: 3.53 -> 2.59 ms (pass 1 + threshold). Cuts: ordered compaction for dense
rows 0.50 -> 0.26 ms at 4K; the bitmap instead of the bitonic sort 0.70-0.77 -> 0.55 ms at 32K. Tried and dropped
(no measurable change): four key stages per stream instead of two, warp-aggregated histogram counts (match) in the
threshold kernel, skipping the bits all candidates share before the cut's radix passes. Block maxima with 16 score
bits gave the same lists on the test data as 27 (round 4: all 32 bits and no offset, which a tie needs; pass 1 as
fast as before).

## Measured: prompt launches of many rows (lever 26, 2026-12-23, `kern_dsa_tests pspeed Q=0.1 K=8 R=...`)

One DSA layer, an 8,192-row chunk at the end of the context, fp8 KV, Q 0.1, best of the reps, runs alternated in one
process (cross-process numbers drift 20-60 % on this laptop). The engine ran a chunk in pieces sized by the round-2
score budget (256 MiB / (4 x context): 576 rows at the server's 114,688, 512 at 131,072), each launch with its six
selection rounds, tails and grids:

| ctx | engine before (576-row pieces, whole context as ctx_cap) | 2,048-row launches | 4,096 | one launch of 8,192 |
| ---: | ---: | ---: | ---: | ---: |
| 32K | 22.96, 23.87 ms | 21.24, 21.29 (-9 %) | | 20.26, 20.31 (-13 %) |
| 64K | 38.22 ms | 34.04 (-11 %) | | 29.48 (-23 %) |
| 64K, carve_prompt (another session) | 50.21, 47.89 | 48.93, 44.87 | 44.63, 43.99 (-10 %) | |

The ctx_cap alone (the launch's largest position + 1 instead of the whole context) changed nothing measurable at 32K
(23.72, 23.22 against 22.96, 23.87 ms) nor 64K (38.00 against 38.22); for a short prompt it does: 3,000 rows at a
131,072 context (bf16 KV, one launch) 2.63, 2.61, 2.58 -> 2.50, 2.50, 2.48 ms (-4.5 %: one selection round instead of
six, pass-1 and filter grids for 3K keys instead of 128K). At 576-row pieces an empty further round cost
about 16 us per filter + cut pair (rounds 1 instead of 6: -3.3 %); larger launches remove those with the launch count.
Tried and not kept: a histogram counted only after a row's list overflows (pass 2 -4 %, about 1 % of the DSA time, one
more pass for every tie row), at least 4 key groups per score CTA (no gain), a 8-wave pass-1 grid (no gain).

## Measured: the FP8 attend (lever 48, 2026-12-23, Nsight Compute 2026.4 on `pspeed T=2048 C=... Q=0.1 K=8`)

`attend_kernel<false, true>` alone, one launch of 2,048 rows, clocks locked by ncu (2.33 GHz), so separate processes
compare:

| build | 32K | 128K | instructions | stalls per issued instruction (main) |
| --- | ---: | ---: | ---: | --- |
| before | 3.20 ms (3.19) | 3.23 (3.46) | 553 M | wait 1.32, short scoreboard 1.15, mio throttle 0.37, long scoreboard 0.16 |
| decode by bits only (a test per piece) | 3.26 (3.25) | | 463 M | long scoreboard 1.75, wait 1.51, no instruction 0.30 |
| reload a chunk ahead, cvt decode | 3.04 | 3.04 | 544 M | |
| both, one test per thread (kept) | 2.78 (2.79) | 2.79 (3.16) | 488 M | wait 1.57, short scoreboard 1.02, long scoreboard 0.20 |

The kernel is latency-bound (2 warps per scheduler, 0.33-0.39 issued per cycle): fewer decode instructions alone only
moved the stall to the K loads, which had only S = Q K^T to arrive; the reload a chunk ahead alone hid them while the
cvt decode still filled the issue slots. Together -13 % at 32K and -14 % at 128K in this run (a later run: 3.25 ->
2.80 ms). 255 registers, no spills (before 254).

The split form (`attend_kernel<true, true>`: decode steps with fp8 KV, prompt launches of fewer than 24 rows) stores
right after its loads. With the decode by bits and its one test over all pieces it was slower (ncu, 128K: 1 row
16.7-17.2 -> 17.5-18.2 us, 8 rows 51.3 -> 53.7-54.5 us: the test waits for every load before the first decode), so it
keeps the cvt decode per piece and a load per scale and only shares the slot address: 1 row 16.9 -> 16.3 us, 8 rows
51.2 -> 50.1 us (medians of 6 launches, old and new alternated).

## Measured: the 8-bit attend (`att8`, lever 25, 2026-12-26)

`kern_dsa_tests check pspeed K=8 Q=0.1 R=8192,32768,0,4096,1,0 R=8192,32768,0,4096,1,1 ...`: one layer, an 8,192-row chunk
in two launches, exact and att8 in turns in one process, ms. The laptop was shared with other work, so two sessions in
different clock states:

| ctx | append | pass 1 + threshold | pass 2 | cuts | attend, exact | attend, att8 | whole layer |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32K, slow | 0.22 | 6.5 | 5.1 | 2.1 | 24.03, 24.72 | 15.77, 15.81 (-35 %) | 38.67, 38.19 -> 29.55, 29.86 |
| 128K, slow | 0.23 | 18.6 | 16.8 | 2.2 | 24.97 | 15.40 (-38 %) | 62.92 -> 53.70 |
| 32K, fast | 0.22 | 4.0 | 3.2 | 1.9 | 12.82, 12.22 | 7.84, 7.67 (-38 %) | 19.71, 20.04 -> 16.20, 16.44 |
| 64K, fast | 0.3 | 6.8 | 5.3 | 2.5 | 12.26 | 7.72 (-37 %) | 25.03 -> 21.55 |

The score passes were on FP8 tensor cores before and are not touched; they grow with the context (512K not measured,
pspeed's context ends at 131,072), so the attend's share of a layer falls.

Nsight Compute (2,048 rows, 32K; the clocks were not the same, so cycles beside ms): exact 6.18 ms at 1.08 GHz, 6.51 M
active cycles, 496 M instructions, L2 at 46 % of its peak; att8 4.43 ms at 1.46 GHz, 5.82 M, 134 M, L2 at 84 %. The
exact form is latency-bound (0.50 of its 2 warps per scheduler eligible), att8 by L2's bytes: 1.08 MB per row, whatever
the arithmetic. (In SM cycles of these two runs they are only 11 % apart; probably the L2 clock did not follow the SM clock.)

Tried on the way (32K, exact in the same process 21.1-22.3 ms):

- Two warps per row, each with two stages of its own (67.5 KB): 15.8-15.9 ms, and only 12.0 against 12.5 in the fast state:
  one CTA per SM, since a launch bound of 3 does not help when an SM has about 100 KB of shared memory.
- Tiles of 4 neighbouring rows over the union of their lists (2,850-4,000 keys for 2-4 rows of real text): 8.4-8.7 ms, 9.1
  at 128K, less than half the exact form, since neighbours read mostly the same keys. Not kept: a row's rounding then
  depends on its tile mates (the units of P, the chunks the keys fall into), and cached, packed and snapshot reads
  would no longer have a cold read's bits.

## Open

- `att8` sharing the loads of neighbouring rows (as the 4-row tile above) while each row keeps its own list order, chunks
  and units: the same bits as now with up to half the L2 bytes. Needs a ring of keys that rows leave at different times.
- With overlapping selections the score passes are now two thirds of a 128K chunk (pass 1 + threshold 2.7, pass 2 2.6,
  cuts 0.5, attend 2.8 ms): a pass 2 that skips the key rounds whose blocks are below the threshold for all 32 rows of
  its tile (estimated a third of the rounds on the Q 0.1 data, none with independent queries).
- A row whose top 2048 is a wide tie (at score 0: fewer than 2048 keys score above 0, e.g. all four head weights
  negative) still costs one further pass and a long first list (see above).
- The exact form's fp8 KV through shared memory (cp.async, decode in place) instead of registers: a raw stage does not
  fit beside two CTAs per SM (45 KB each of about 100 KB); lever 48 kept registers and hid the loads instead. (`att8`
  has no decode and does go through shared memory.)
- Decode: attend (2 MB of BF16 KV in 14 us, 32 CTAs, latency bound) and cut (one CTA per row) are the next items.
- Spec choices made here: the FP8 indexer query scale uses the key's rule (pow2, floor 1e-10); ties go to the lower
  position; the current token is not forced into the selection; amax = 0 gives KV scale 1 (from the reference; the
  spec leaves it open); BF16 KV is the default, fp8 on request (spec 9.1 open).
