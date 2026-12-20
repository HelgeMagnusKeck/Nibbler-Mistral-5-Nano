# head - the stage-1 output head (spec 07 4.1 A9-A10 and 4.2, design A15 stage 1, A14 tie rule)

For 1..32 rows: the full BF16 lm_head product (248320 x 2048, 1,017 MB) to f32 logits, then per row the argmax,
the log-sum-exp and the k <= 32 largest logits with their log-probabilities. The final mixer that produces h
(spec 07 A1-A8) is not part of this family (it is a hyper-connection read: `src/kern/hc`).

Interface: `head.h` - `head(lm_head, xf, h, ldh, ncap, n_live, k, out, scratch, stream, pdl)`,
`head_select(...)` (selection only, on logits already in `out.logits`, e.g. after penalties),
`head_scratch_bytes()` (1.1 MB), `head_matrix()`.

## Kernels (three PDL launches, graph-capturable, no allocation)

1. `prod()` with `head_matrix()`: BF16 K0, K-plan `prod_chains` = 1 chain (15,520 tiles already fill the GPU), so
   each logit is one ascending-k mma chain over 2,048 values. h is f32 (rounded to bf16 at the mma input) or bf16
   (`XFmt::x16`). Logits go to `out.logits [ncap][ldl]` and stay there for the sampler.
2. Chunk kernel, one CTA of 128 threads per (row, chunk of 1,940 ids; 128 chunks): chunk max and argmax and the sum
   of `expf(z - max)` (per thread in id order, 32-lane butterfly, then `(w0 + w1) + (w2 + w3)`).
3. Select kernel, one CTA of 512 threads per row, thread c < 128 = chunk c: argmax and max over the chunk maxima,
   `lse = M + logf(sum_c csum_c expf(m_c - M))` in the same fixed tree; then the top-k by a threshold screen: L =
   the k-th largest chunk maximum bounds the k-th largest logit from below, so the top-k are among the values >= L,
   all in chunks whose maximum is >= L. Those values are gathered (any order, up to 2,048) and each is placed by
   its rank in the total order (value desc, id asc), so the result does not depend on the gathering order. More
   than 2,048 values >= L (near-constant rows) take k rounds of a block argmax instead. `top_logprob = top_logit -
   lse` (f32).

Every order depends only on the id layout, so a row's results are the same bits whatever n and the other rows.
Ties: larger value first, then the lower token id (design A14; argmax = torch's first index, S07 B3). The top-k
returns exactly k ids; logits equal to the k-th that lie beyond it (spec 07's "every logit equal to the 20th")
are not listed - the sampler, which has the full row, must count them if it wants the reference's T20 set.

## Tests (`tests/kern/head`, `kern_head_tests [all|check|speed]`)

Real lm_head; h = 32 bf16 rows of norm about 105 (spec 07 3.3), row 9 = row 4.

- Logits of rows 0, 7, 31 (744,960 values) against a CPU double sum: max error 5.1e-7 of sum|p| (bound 1.6e-5).
- Selection of 32 rows, k = 20, against a CPU sort of the GPU's logits: argmax, top-k ids, logits and logprobs
  exact; |lse - CPU double| <= 6.4e-7.
- Tie rule on logits in steps of 1/4 (as bf16 logits have), a constant row, the maximum at the last id and 128
  equal maxima at chunk starts; k = 32, 7, 0: exact.
- Rows identical to the row alone: n = 1..32, permuted, f32 input rows, n_live 13 of 32 (logits, argmax, lse,
  top-k of 122 rows): 0 differences. A PDL graph of two calls sharing the scratch equals plain launches.

## Speed (graph of 6 calls, k = 20; raw read of the lm_head 285 GB/s)

| N | us / call | GB/s | % of raw | selection alone |
| --- | --- | --- | --- | --- |
| 1 | 3,682 | 276 | 97 % | 9 us (was 22) |
| 2 | 3,644 | 279 | 100 % | 11 us (was 32) |
| 4 | 3,654 | 278 | 100 % | 15 us (was 46) |
| 8 | 3,696 | 275 | 99 % | 20 us (was 72) |
| 16 | 3,866 | 263 | 94 % | 26 us (was 123) |
| 32 | 4,024 | 253 | 91 % | 111 us (was 230) |

Byte model: 1,017 MB at 280 GB/s = 3,633 us. "Selection alone" re-runs the selection on the same logits: up to 16
rows (16 MB) they stay in L2; at 32 rows the chunk kernel's read of 32 MB of logits from memory is most of the
111 us. Fusing the chunk statistics into the product's epilogue would remove that read; stage 2's two-plane head
(A15) replaces this path.

## Stage 2: two byte planes (`head2.h`, `head2.cu`; design A15 sec. 9, spec 07 7.2)

**Format.** `head2_convert(lm_head, table, stream)` turns the BF16 lm_head in place (same 1,017 MB buffer, one copy)
into int16 fixed point per vocab row: code c = 256 h + l, |c| <= 32639, scale s_v = amax_v / 32639 (f32). Tile T
(16 rows) at T * 65,536: high plane [16][2048] then low plane [16][2048], bytes offset binary. The table
(`head2_table_bytes()` = 1,986,560 B, separate allocation) holds {s_v, e2_v}, e2_v = sqrt(sum l^2) rounded up. Both
planes decode exactly to f16 in registers (byte_perm into 0x64xx, subtract 1152); f16 x f16 mma, f32 accumulation in
the canonical K order (one chain, k ascending; high and low plane in separate accumulators). Weight error per row
||q - w||_2: median 2.8e-5, max 1.5e-4.

**Screen.** Pass 1 reads the high plane only (508.6 MB): a_v = s_v * 256 (h . x). Bound |z_v - a_v| <= eps_v =
s_v (min(e2_v ||x||_2, 128 ||x||_1) + 2.14 ||x||_1) (low plane by Cauchy-Schwarz or Hoelder, plus every f32 rounding
of both chains; all rounded up). The epilogue of pass 1 folds lo = a - eps and up = a + eps into per-chunk maxima (485
chunks of 512 ids). tau = the K-th largest lo (bitonic sort of the chunk maxima, then the ids of the chunks above);
every id with up >= tau is rescored with both planes (z_v, the full pass's exact bits) and ranked (value desc, id asc).
Any id of the exact top-K has z >= z_(K) >= tau, hence up >= tau: none is dropped. More than 2,048 candidates, or a
row flagged in `full_rows`, runs the full two-plane pass plus `head_select_rows` (exact lse and log-probabilities).
Per-row K via `k_row` (greedy 1). A row's bits never depend on the other rows (A1).

**tau kernel at 1-8 rows (2026-12-09, branch pr-fuse2).** One CTA per row and fully serial in the decode round (nsys,
1 request, approximate head C = 128: 50.6 us exclusive, no overlap with anything). Its gather of the qualifying chunks'
ids did one dependent L2 round trip per chunk (128+ chunks per row at K = 128); now thread c takes id c of 8 chunks at
once (loads first, then the compares and the atomics), and the rank pass reads the candidate list once for all of a
thread's (up to 4) candidates instead of once per candidate. 50.6 -> 34-37 us per call. Same tau: the candidates'
order in the list came from atomics before too, and the rank is a total order (value, then id), so the K-th is the same
element (`kern_head2_tests approx`: screened == masked full, kept logits == the exact pass, rows == the row alone).

**Calls.** `head2` (top-k, argmax; lse/top_logprob NaN on screened rows), `head2_scores` (pass 1 only; with
`head_select` k = 16: the drafter's candidates from the high plane), `head2_rescore_ids` (exact z of given ids, same
bits as the full pass), `head2_full`. Scratch `head2_scratch_bytes()` (1.88 MB).

**Tests** (`kern_head2_tests [all|check|speed|sweep|prof] [rows]`, rows = head_screen rows, default 10016): conversion
vs host reference (all 248,320 rows); logits vs BF16 head (64 rows: max |dz| 0.035, argmax 64/64, KL max 2.3e-5) and
vs float64 (34 real rows of spec 07: two-plane 0.0041, BF16 0.029); head_screen 10,016 rows K = 1, 20, 32: 0 differ,
0 fallbacks (rescored per row K = 1 median 3 / max 185, K = 20 median 187 / max 729); per-row K; fallback rows; row
identity (n = 5, 32 permuted, n_live, bf16); PDL graph; rescore_ids; drafter overlap (98% of top-16 ids, first id
32/32).

**Speed** (graph of 6 calls, best of 5, 2026-12-08, same session as the stage-1 head):

| N | stage-1 head | head2 k=20 | head2 k=1 | pass 1 alone | full two-plane |
|---|---|---|---|---|---|
| 1 | 3664 us | 1927 | 1922 | 1896 (268 GB/s) | 4578 |
| 2 | 3661 | 1929 | 1911 | 1881 | 4575 |
| 4 | 3687 | 1932 | 1908 | 1882 | 4536 |
| 8 | 3707 | 1994 | 1938 | 1897 | 4500 |
| 16 | 3843 | 2143 | 2076 | 2033 | 3988 |
| 32 | 4002 | 2274 | 2158 | 2072 (245 GB/s) | 4125 |

Pass 1 is persistent (tiles claimed by an atomic counter, double-buffered loads of 8 x 64 values); one CTA of 4
warps per SM up to 8 rows, two above (`sweep` mode measures the shapes).

## Lighter screen: measured, does not pay (2026-12-09, `head2_study`, host only)

Idea (docs/research/decode-techniques.md item 2): screen on the drafter's 286 MB NVFP4 head copy or a 2-bit copy
(~127 MB, RAD's Q2U) instead of the 508.6 MB high plane, with a provable bound b_v >= |(q_v - s_v) . x| so the
rescored top-K stays exact. `tests/kern/head/head2_study.cu` counts the ids such a screen leaves on the 34 real h of
spec 07 (x rounded to f16). ||q - s||_2 per id: NVFP4 median 0.068 (max 0.17), 2-bit 0.27 (0.66). Bounds: cs =
||e|| ||x|| (TensorFold's form), blk = Cauchy-Schwarz per 8 blocks of 256, out = the 32 largest dims of x exact plus
Cauchy-Schwarz on the rest. Threshold: head2's (K-th best lower bound) or TensorFold's (K-th best exact value of the
2K best screened ids). Survivors per row, median / p90 / max:

| screen, bound | K = 1, head2 threshold | K = 1, exact seeds | K = 20, exact seeds |
|---|---|---|---|
| high plane (today) | 3 / 10 / 15 | - | (head2 threshold) 135 / 366 / 421 |
| NVFP4, cs | 167,696 / 248,265 / 248,292 | 344 / 5,290 / 20,311 | 28,885 / 130,718 / 140,886 |
| NVFP4, blk | 148,440 / ... | 274 / 3,684 / 13,637 | 28,243 / 129,419 / 137,694 |
| NVFP4, out | 19,349 / ... | 81 / 783 / 5,063 | 12,708 / 86,591 / 104,440 |
| 2-bit, any | all 248,320 | 247,201+ | all |

The NVFP4 error is ~7x the high plane's, and the logits near the top are dense, so the worst-case (Cauchy-Schwarz)
bound keeps thousands of ids on many rows and tens of thousands for sampled rows (K = 20); 2-bit keeps everything. x
is not low-rank either (a held-out row keeps 93-96 % of its norm off the span of the other 17 rows), so splitting x
into an exact subspace and a bounded rest gains little. Even the best variant (greedy only, NVFP4 + 32 exact dims,
exact seeds, a high-plane fallback above ~8K) would save at most ~0.65 ms of a ~20 ms greedy round with a heavy tail
risk and nothing for sampled rows; not built. Tightening today's threshold with exact seeds gains nothing either:
pass 1's read is the cost, the rescore of 3-421 ids is < 2 MB.

## Approximate head (`Head2::approx`, engine `NIBBLER_HEAD_APPROX=C`, 2026-12-09, branch pr-headapprox)

**Engine default (2026-12-09): C = 128**, with `Head2::exact_full`: the rows flagged full (`head2`'s `full_rows`,
`head2_full`'s optional `full_rows`) skip the screen and tau and keep every exact logit, and score mode passes a copy
without `approx`. So only rows that sample from the top 20 use the approximation; logprob requests and the gate's
score mode see the exact head. The text below describes the kernels without `exact_full` (all full rows truncated).

The lighter screen above does not pay as long as it must prove the top-K. Without the proof it does: score every id
with an NVFP4 copy of the BF16 head (286.1 MB, `draft_screen_build(.., hot = 0)`: E2M1 codes, an E4M3 scale per 16,
one f32 scale; built at load from the BF16 head before `head2_convert`, a separate buffer because the drafter's own
screen holds only the hot vocabulary), keep per row the C ids with the largest screen value y_v, and take every result
from their exact two-plane values. Lossy only when an id of the exact top-K is not among the C.

**Kernels.** `head2` / `head2_full` with `approx = C` (1..480): prep (f16 rows), `prod` of the NVFP4 copy on those
rows (y into `out.logits`), `chunkmax_kernel` (the 485 chunk maxima of y), then head2's own `tau_kernel` and
`collect_kernel` with eps = 0 and K = C (tau = the C-th largest y; every id with y >= tau: C ids, more on a tie),
rescore and rank as before. Full rows (logprob requests, `head_exact`, score mode) run the full two-plane pass and
set every id with y < tau to -inf, so their argmax, top-k, lse and log-probabilities are those of the distribution
renormalised over the candidates (the -inf ids add 0 to the sums: `head.cu` chunk sums and `score_select` skip
them). A screened row's top-k equals the masked full row's bit for bit, and the candidate set is a function of the
row alone (prod is row-independent), so prompt chunks (score mode), windows and decode give the same bits (A1).
Draft tokens are deliberately NOT added to a row's candidates: the row's result would then depend on the drafter
(drafted and undrafted output would differ when a draft outside the C is the exact argmax), which A1/A14 forbid.
The drafter's own rescoring stays exact (`dmodel.head2` without approx).

**Sampling.** The sampler reads top_id/top_logit (k = 20) of screened rows and the masked full logits of full rows:
its distribution is the request's top-k/top-p/temperature over the C candidates. With top-k <= 20 it equals today's
whenever the exact top-20 lie among the C (then their order and values are the same bits); the tail beyond the C is
dropped. Logprob requests report log-probabilities over the C (higher by -log(mass inside C)).

**Recall** (`head2_study approx [rows.f32 [stride]]`, CPU: NVFP4 as the drafter's quantiser, exact two-plane values in
double, rows rounded to f16; 11,654 rows = the 34 real h of spec 07 + every 3rd of the 34,860 gate positions, written
by `gate_run` with `NIBBLER_DUMP_H=<file>` (score mode appends each chunk's f32 rows h)):

| C | exact argmax in C | exact top-20 all in C | top-20 ids missed | softmax mass outside C (T 1), mean / p99 | default sampler (T 1, k 20, p .95), TV mean / max |
|---|---|---|---|---|---|
| 32 | 100 % | 98.65 % | 167 | 0.117 / 0.86 | 3.8e-5 / 0.032 |
| 64 | 100 % | 99.991 % (1 row) | 1 | 0.104 / 0.83 | 1.2e-6 / 0.014 |
| 128 | 100 % | 100 % | 0 | 0.093 / 0.80 | 0 / 0 |
| 256 | 100 % | 100 % | 0 | 0.083 / 0.77 | 0 / 0 |

Rank of the exact argmax in the NVFP4 order: median 0, p99.9 3, max 5; largest rank of the exact top-20: median 21,
p99.9 42, max 77 (a spec-07 row). On the GPU (gate score files, all 34,860 positions, approx run against the exact run
of the same build: score mode feeds nothing back, so h is the same): top-1 identical in 100 % for C = 32, 64, 128;
top-20 ids in order identical 100 % (C = 128, 64), 98.68 % (C = 32). `kern_head2_tests approx 3008 <h.f32>` (every
11th gate row): screened == masked full bit for bit, kept logits == the exact full pass, rows alone == rows together,
for C = 32, 64, 128; against the exact head top-20 differs in 9 of 992 rows at C = 32, 0 at 64 and 128.

**Gate** (serving set, cumulative against F, base = the same build with the switch off). Score mode runs the
approximate head (full rows, masked). compare.py and ids outside C: their log-probability is -inf; the KLD clamps it
to -1e30, so KLD(F || C) is ~1e28 whenever F has mass outside the C (it is infinite for any truncation: not a usable
number here); delta NLL drops positions whose next token has -inf (`valid`), and on the others the renormalisation
lowers the NLL by -log(mass inside C). So the NLL lines read low, and the honest check is the comparison with the
exact run (`vsbase2.py`-style: top-1 / top-20 identity, positions whose next token falls outside C):

| run | forced: dNLL output (90 %) | free: dNLL output (95 % bound) | free: safe steps lost | free | top-1 / top-20 = exact | output positions with next token outside C (its exact p, max) | -log(mass in C), output mean |
|---|---|---|---|---|---|---|---|
| base | +0.00038 | +0.00825 | 0.571 % | PASS | - | - | - |
| C = 128 | -0.00443 | +0.00377 | 0.571 % | PASS | 100 % / 100 % | 121 of 4,834 (3.7e-4) | 0.0069 |
| C = 64 | -0.00572 | +0.00251 | 0.571 % | PASS | 100 % / 100 % | 148 (4.8e-4) | 0.0089 |
| C = 32 | -0.00542 | +0.00158 | 0.571 % | PASS | 100 % / 98.68 % | 182 (2.9e-3) | 0.0119 |

The forced run's KLD bounds fail for base already (serving set, cumulative: 0.033 > 0.02) and are meaningless for
the truncated head. Prompt positions with the next token outside C: 16.8 % (C = 128), mostly ids of exact p ~1e-5.

**Speed.** Kernel (`kern_head2_tests approx`, graph of 6 calls, best of 5): head2 exact k = 20 / approx C = 128,
us per call: N = 1 1,922 / 1,058 (the screen reads 286 MB at ~271 GB/s), 4 1,919 / 1,075, 8 1,942 / 1,102,
16 2,101 / 1,295, 32 2,188 / 1,508: 0.86 ms saved per round at 1-8 rows, 0.68 ms at 32. Engine (`batch_probe`,
serving set via NIBBLER_STAGE2, A = off, B = C 128, order A B B A, 15 s pauses, GPU 52-61 C, 2,340 MHz):

| probe | A ms / round | B ms / round | A tokens / round | B tokens / round | A tok/s | B tok/s |
|---|---|---|---|---|---|---|
| same 1 (T 1, k 20, p .95) | 17.6, 17.7 | 16.8, 16.8 | 3.28, 3.28 | 3.24, 3.28 | 186.3, 185.3 | 192.4, 195.6 |
| same 4 | 30.0, 29.1 | 28.4, 28.3 | 3.09, 3.09 | 3.09, 3.09 | 383.6, 394.8 | 405.6, 406.8 |
| long 32K (greedy), decode | 18.02, 18.23 | 17.20, 17.22 | 3.59, 3.59 | 3.59, 3.59 | 199.2, 196.9 | 208.7, 208.5 |
| long 32K, fixed 1 row | 12.87, 12.86 | 11.98, 12.04 | | | | |
| long 32K, fixed 6 rows | 20.12, 19.99 | 19.45, 19.16 | | | | |

About -0.85 ms per round (-5 %), +4-6 % tok/s; tokens per round unchanged. Identity with the switch on (C = 128,
serving set): `forward_tests window` (17,968 checks), `prompt identity short`, `cache`, `parallel`, `batch_probe
identity`: all pass. Default stays off: the gate cannot bound a truncated distribution (above), and logprob requests
would report log-probabilities over the C. Recommended C = 128 when switched on (64 had one top-20 miss in 11,654
rows; 128 none, at the same speed: the rescore of 128 ids is ~0.5 MB).

## One screen for many rows (`head2_screen_rows`, `head2(..., screened)`, 2026-12-17)

What: the approximate head's screen product for any number of rows in one call, and a `screened` flag on `head2` that
skips the slice's own screen product because `out.logits` already holds y. Why: `head2` takes at most 32 rows, so the
engine's wide copy rounds (src/engine README "Wide copy rounds", up to 128 rows) ran it as four 32-row slices, and each
slice read the 286 MB NVFP4 screen again. Now the engine calls `head2_screen_rows` once on all rows (f32 rows rounded
to f16 by `prod_round_rows`, then `prod_rows`: tensor-core tiles above 32 rows) and each slice runs `head2` with
`screened = true` (chunk maxima, tau, collect, rescore, rank, full pass as before).

Bits: unchanged. prep's f16 rows are `cvt.rn` of the f32 values, the same rounding `prod_round_rows(WFmt::nvfp4)` does,
and `prod_rows` gives every row the bits of `prod` for that row (src/kern/prod README, A1), so y is the same per row and
everything after it is the old code. Checked end to end: `engine_wide_tests approx` (a core with the approximate head:
wide rounds against rounds of at most 32 rows, greedy and sampled, tokens and slot state equal, 44 checks; also with
64-row rounds, `w64 approx`).

Speed (`engine_wide_tests profile approx`, serving stage set, head family alone, same session): 128 rows 5.79 ->
3.10-3.26 ms, 64 rows 2.93 -> 2.48 ms; the whole 128-row round 64.3 -> 61.5-61.7 ms. Rows that ask for logprobs (full
rows, `exact_full`) do not read y; the screen is computed for them anyway (one product for all rows).
