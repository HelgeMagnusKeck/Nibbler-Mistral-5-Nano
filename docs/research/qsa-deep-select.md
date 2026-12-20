# QSA selection at deep positions: fused exact bound+select (A) or rough preselection (B) (2026-12-17)

This is an offline study. No GPU program was run. It asks how to make the prompt selection of the 10 attention layers
(`bound_kernel` + `pick_kernel`, src/kern/qsa) cheaper near position 1M. nsys of `tprompt 1048576` gave, per 256-row
tile, bound 1.33 ms and pick 0.667 ms. The 128 MB f16 lb array of a tile is the cost: bound writes it and pick reads
it back, about 250K groups per row. Two designs were checked on real data:

- **A, exact.** bound keeps only the groups that can still be candidates, so there is no lb array. The selection stays
  bit-identical.
- **B, rough.** A cheap score from compressed group keys keeps the rough top M, and the exact selection runs only among
  those M. This changes the selection whenever the top M misses a group.

Tool: `tools/qsa_deep_select.py` (numpy, offline). Raw output of the run in this note:
`%USERPROFILE%\AppData\Local\Temp\claude\s\079571918258\scratchpad\qds\full_kept.txt` (scratch, not kept).

## 0. Findings

1. **A only pays with a seed threshold.** A slice cannot keep fewer than 512 groups per row, because it does not know
   L. So the per-slice rule (keep U(lb) >= the slice's own 512th lb) leaves 512 x (groups / slice) survivors per row:
   at 1M, 34K (4K slices), 17K (8K), 8.9K (16K), 4.6K (32K) and 2.3K (64K). That needs two passes over each slice, which
   doubles the mma. In one pass with a running threshold it leaves 20K-150K. The fix is a seed: the 512th largest lb
   of the row over a hot set, the union of the selections of 16 earlier rows (4.0K-5.5K groups). This is a valid lower
   bound of L. The seed is 0.89-0.96 L (median) and at least 0.72 L. With it, **1.0K-2.5K groups per row survive
   (mean), at most 12.2K** in 144 sampled rows, against 62K / 125K / 250K lb values per row today (250K / 500K / 1M).
   With the seed no second level is needed.
2. **Per-group upper bounds work in the fused form, and are tighter.** Each pair already computes E_h with the group's
   own B1, B2, so the kernel can test hi = sum_h relu(D_h + E_h) >= seed. The tile maxima M1, M2 and the width W go
   away, and with them the weak point in the README (one huge key widens W for the whole tile). Candidates fall from
   557-578 to 537-554 per row, the exact-scored (uncertain) ones from 88-125 to 59-86.
3. **Estimate for A at 1M: 0.7-0.9 ms per tile, today 2.0 ms.** The tile still reads KG once (128 MB f32, 0.49 ms at
   263 GB/s), and its mma floor is about 0.47 ms. The survivor lists are about 5 MB per tile and pick reads 20 KB per
   row instead of 512 KB. That is ~45-50 us less per token at depth 1M, **~12 % less time for a whole 1M read** (about
   5,300 -> 6,000 tok/s). Below ~128K the lb array fits in L2 and the gain is small. All of this is estimated, not
   measured.
4. **B: int8 and e4m3 rank almost perfectly; 4-bit needs M = 2048-4096; PCA fails.** int8 keys with one scale per group
   (query in int8 too, so the int8 tensor cores apply) put the exact top 512 inside the rough top 578 in every sampled
   row; e4m3 inside the top 747; so M = 1024 covered 144 of 144 rows. int4/32 and NVFP4/16 need M = 2048 (50-100 % of
   rows covered) or 4096 (94-100 %). PCA-16/32/64 miss dozens to hundreds of groups even at M = 8192.
5. **B is worth little on top of A, and nothing without it.** B still needs a top-M over all groups (A's threshold
   machinery) plus a second stage that gathers the M keys per row in f16 (M = 1024: 69 MB per tile). Over A it would
   save roughly 0.1-0.3 ms per tile, 1-3 % of a 1M read. It needs a second key copy and the quality gate, and the
   compressed formats cannot give an exact bound (section 3.3). B alone, still writing rough scores for every group,
   keeps the 256 MB of writes and reads and loses exactness.

**Recommendation: build A (seed + per-group bound + survivor lists + pick on the lists). Do not build B now.** After A,
measure it (ncu: DRAM bytes, tensor-pipe use). Then the next exact step is an f16 copy of KG with its norms (A',
section 2.5), not B. B would only be worth a look if A turns out tensor-bound and a 1-3 % gain at 1M is wanted, and
then only int8/g or e4m3/g with M = 1024, through the gate.

## 1. Data and method

- Dump `dump_1m`: a 1,000,000-token read of the repo's own sources (NIBBLER_DUMP_QSA, `prompt_long_tests ... dump`),
  attention layers a0, a4, a8 (model layers 3, 19, 35). It holds the index queries of every 64th position (iq, f32,
  4 x 128) and all 250,000 group keys (f32, 128). The format is described in the comment above `Core::qsa_dump`.
- Rows: 16 per (layer, depth), spread over the last 32K positions before 250K / 500K / 1M: 144 rows. Each row's groups
  are its complete groups (pos / 4).
- Exact score s = sum over the 4 heads of ReLU(iq_h . KG[g]), as float32 numpy dots. These are not the exact path's
  bits; only ranks and ratios are used. Ties at the 512th place were not modelled.
- lb, U: bound_kernel's arithmetic as far as numpy can follow it. q and k are rounded to f16 RN (subnormals to 0).
  D = qh.kh is a float32 product (the mma's accumulation order differs). E_h = a_h B2 + a'_h B1 from the same norms.
  lb = f16 rounded down of sum_h relu(D_h - E_h), U(lb) = next f16 x (1 + 2^-19) + W, W from A1, A2 and M1, M2. M1,
  M2 are taken over the row's own groups (the kernel takes the tile's). Rounding up or down is approximated in
  float64, so the sanity check lb <= s <= U allows 1e-5 of slack. Per-group form: hi = sum_h relu(D_h + E_h) x
  (1 + 2^-19).
- **Check of the emulation:** candidates per row 557-578 with the tile's W, of them 88-125 uncertain, over all points. The README
  measured 575-577 and 118-123 on the GPU (tprompt, other text). gather_wave's set S: 1.0K-2.7K mean here, 1,546 in
  the README.
- Limits: one text, 3 of 10 layers, 16 rows per point. Seeds use rows 64 positions apart (the dump's spacing), while
  the kernel would take rows of the previous tile (section 2.3).

## 2. A: exact fused bound+select

### 2.1 Exactness of a threshold

Let t <= L be any valid lower bound of L, the row's 512th largest lb. bound keeps every group with hi >= t (or
U(lb) >= t). Then:

- every candidate survives (hi >= L >= t);
- every group with lb >= L survives (hi >= lb), so L is the 512th largest lb among the survivors;
- H = the largest hi of the groups with lb <= L is the same among survivors, because every non-survivor has hi < t <= L.

So pick's L, candidates, sure and uncertain classes and selection, run over the survivors, are exactly today's.
Valid values of t are the 512th largest lb over any subset of the row's groups: a slice, a seed's hot set, or
everything counted so far. That lb must be the kernel's own lb, bit for bit, so the seed must use bound's arithmetic.

### 2.2 Survivors per row (measured on the dump)

Today a row writes and reads G lb values: G = 62.5K / 125K / 250K at 250K / 500K / 1M. In the table, "exact" means
the slice's own 512th lb (two passes); "bin" means its top-byte bin edge, which is all a histogram knows; "1-pass"
means a running bin-edge threshold in group order, refreshed every 1,024 groups.

| layer, depth | cand. (W / per group) | slice 4K | 8K | 16K | 32K | 64K | bin 16K / 64K | 1-pass 16K / 64K |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| a0 250K | 566 / 537 | 8,236 | 4,290 | 2,275 | 1,139 | 566 | 4,159 / 1,043 | 14,136 / 5,628 |
| a0 500K | 573 / 545 | 16,722 | 8,614 | 4,560 | 2,288 | 1,142 | 8,570 / 3,242 | 29,170 / 11,618 |
| a0 1M | 578 / 548 | 33,746 | 17,259 | 8,880 | 4,590 | 2,313 | 15,964 / 5,073 | 57,568 / 20,062 |
| a4 250K | 559 / 545 | 8,099 | 4,225 | 2,232 | 1,118 | 559 | 4,412 / 1,283 | 15,517 / 6,697 |
| a4 500K | 563 / 545 | 16,656 | 8,584 | 4,558 | 2,289 | 1,144 | 10,448 / 3,346 | 32,419 / 15,966 |
| a4 1M | 563 / 545 | 33,625 | 17,177 | 8,850 | 4,574 | 2,299 | 20,027 / 6,834 | 63,152 / 25,992 |
| a8 250K | 560 / 548 | 8,253 | 4,300 | 2,257 | 1,125 | 560 | 5,898 / 1,406 | 17,512 / 7,434 |
| a8 500K | 568 / 554 | 16,794 | 8,602 | 4,541 | 2,276 | 1,142 | 12,638 / 3,506 | 36,240 / 18,072 |
| a8 1M | 557 / 545 | 34,216 | 17,423 | 8,913 | 4,600 | 2,307 | 26,472 / 9,626 | 72,560 / 32,761 |

(means per row; the slice columns are the exact two-pass form)

Per-slice selection is bounded below by 512 x slices. bound's grid at 1M has 24 slice CTAs of about 10.4K groups, so
the best per-slice form left ~13K survivors per row, and only with two passes. A second level, merging slices
pairwise, is the same as doubling the slice size, and only its last level (the whole row) reaches the ~550 candidates.

Seeds and a shared running threshold (means, max in brackets):

| layer, depth | seed/L median (min) | seed U16 survivors, W | per group | global running + seed | no seed, global running |
| --- | --- | --- | --- | --- | --- |
| a0 250K | 0.898 (0.731) | 1,588 (2,951) | 1,509 (2,854) | 1,509 (2,679) | 26,442 |
| a0 500K | 0.918 (0.819) | 1,442 (2,777) | 1,376 (2,610) | 1,374 (2,379) | 28,098 |
| a0 1M | 0.890 (0.784) | 2,608 (5,830) | 2,472 (5,524) | 2,232 (4,469) | 29,607 |
| a4 250K | 0.920 (0.722) | 1,937 (12,458) | 1,897 (12,235) | 1,645 (8,481) | 26,220 |
| a4 500K | 0.964 (0.852) | 1,053 (1,995) | 1,018 (1,900) | 1,047 (1,995) | 28,488 |
| a4 1M | 0.944 (0.867) | 1,442 (3,301) | 1,391 (3,168) | 1,374 (3,190) | 30,169 |
| a8 250K | 0.933 (0.783) | 1,578 (7,254) | 1,541 (7,102) | 1,346 (4,037) | 26,939 |
| a8 500K | 0.959 (0.850) | 1,295 (4,505) | 1,262 (4,394) | 1,208 (3,274) | 28,614 |
| a8 1M | 0.943 (0.838) | 1,568 (5,411) | 1,530 (5,263) | 1,397 (3,667) | 30,916 |

- Seed U16 = the 512th largest lb over the union of the exact selections of the 16 rows 256, 320, ... 1,216 positions
  back. That hot set has 4.0K-5.5K groups. With 4 rows (1.4K-1.7K groups) the seed is 0.74-0.90 L
  and leaves 3.2K-9.3K survivors on average, up to 39K. The selection of the single row 256 back is useless as a seed
  (0.08-0.44 L): the 512th of only 512 groups is their minimum.
- "Global running": the 24 slice CTAs of a row publish their per-row histograms after every 1,024 groups and read the
  threshold over all counted so far. Without a seed the first chunk passes everything (24K groups), hence ~26-31K
  survivors. With the seed it mostly trims the tails (max 12.5K -> 8.5K).
- A per-CTA running threshold (the slice's own histogram) adds nothing beside the seed: "run+seed" at 8K-16K slices is
  the same as the seed alone.
- The most survivors any one of the 24 slices held for a row: 686-1,404.

### 2.3 Kernel sketch

**Hot set and seed** (per tile, before bound; two small launches):

- H = the union of the selections (L.sel) of 16-32 rows of the previous tile, deduplicated with a bitmap over the
  row's groups (31 KB at 1M) or a sort of 8-16K entries in one CTA. The first tile of a chunk has no previous tile in
  the same layer, because `sel` is shared by the layers. So either each layer keeps its own hot set (10 x ~6K x 4 B)
  or that tile runs without a seed (~30K survivors, 1 tile in 64 at 16K chunks).
- seed lbs: bound's CTA layout over H only, with the same device code, so the lbs are the same bits (section 2.1).
  That is 256 x ~5K pairs, 2 % of the tile's pairs, written to a 256 x |H| f16 scratch (2.8 MB). The per-row 512th
  comes from pick's register radix (`gather_body<8>`, |H| <= 8K): `seed[row]`. Estimate: 20-40 us per tile.
- In the simulation the 16 rows were 64 positions apart (~1,000 positions). The kernel's 16 rows of one tile would be
  16 apart and overlap more, so the hot set would be smaller and the seed weaker. Taking 32 rows, or every row through
  the bitmap, would make up for it. **To check first** (on the GPU dump, or by dumping every row of a few tiles).

**bound_emit** (bound_kernel changed; same grid (4, 24) at 1M, same key ring, mma loop and lb arithmetic):

- Prologue: the threshold of each of the CTA's 64 rows goes to shared memory, `thr[64]` (f32, the f16 value of
  seed[row]; 0 without a seed). A1, A2, M1, M2, W and the histogram go away.
- Epilogue per (row, group): lo and lb as today, bit for bit. Then hi = RU sum_h relu(D_h + E_h), with E_h already
  computed (4 FADD.RU + 4 FMNMX + 3 FADD.RU more per pair). The pair survives if hi >= thr[row]. Gone per pair: the
  2-byte store and the shared-memory histogram atomic.
- Emission (~1 % of pairs): `i = atomicAdd(&cnt[row], 1)` in shared memory, the entry (group u32, lb f16, ub = f16 RU
  of hi) into `stage[row][i]` if i < 32. Past 32, a global `atomicAdd(&gcnt[row], 1)` and a direct store (rare: one
  slice held up to 1,404 for a row, ~60-120 on average). At the CTA's end: per row one global atomicAdd for the base,
  then a coalesced copy of the staged entries.
- Global list: [256 rows][16,384] x 8 B = 32 MB per tile scratch (today's lb scratch at 1M: 128 MB). Capacity 16K
  covers the largest row seen (12.2K). Over capacity, gcnt keeps counting and pick takes the fallback below.
- Budget: registers as today (qf 64 + acc 16 + kv 16 + ~20; the hi chain needs only temporaries), under the 128 of
  `__launch_bounds__(256, 2)`. Shared memory: drop hist (16 KB), add stage (64 x 32 x 8 = 16 KB), thr and cnt (0.5 KB):
  ~35 KB per CTA as today, 2 CTAs per SM.
- The global running threshold is optional (v2). It needs histogram flushes between CTAs and a reread every 1,024
  groups (~8K atomics per CTA per flush), and it only trims the tails.

**pick_list** (pick_kernel changed): the row's n <= 16K entries are read with 16-byte loads (~20 KB per row on
average, instead of 512 KB). If n <= 8,192 they go into shared memory as gather_wave's S (8 B per entry, 64 KB), else
pick reads them twice from global memory. L = the 512th largest lb (two byte rounds), candidates hi >= L, H = the
largest hi with lb <= L, sure lb > H. The uncertain ones' exact scores, rank and emit stay as today. If n is over
capacity, the row scores every group exactly (today's `all` path). That is correct but slow, the same class as
today's more than 4,096 candidates.

Tests: `kern_qsa_tests` would check lb as before, hi >= s, and that every group with hi >= L is in the list. The
candidate counts in the CAND lines change (per-group bound), the selections must not.

### 2.4 Time estimate per 256-row tile at 1M (estimated from the measured numbers)

| part | today (nsys) | A (estimate) | basis |
| --- | --- | --- | --- |
| hot set + seed | - | 0.02-0.04 ms | 2 % of the pairs, 3 MB of keys, 2-3 small launches |
| bound | 1.33 ms | 0.6-0.8 ms | KG 128 MB once per tile (assumes the 4 row-block CTAs of a slice share it in L2): 0.49 ms at 263 GB/s; mma floor 0.47 ms (today's pipe is 35 % busy at 1.33 ms); epilogue about as long as today's |
| pick | 0.667 ms | 0.05-0.08 ms | today's work after the gather is ~7-8 us per row, 5.3 rows per SM, plus 20 KB of list per row |
| total | 2.0 ms | 0.7-0.9 ms | |

Per token at depth 1M (10 layers / 256 rows): 78 us -> 27-35 us. The scoring cost grows with depth, so a whole 1M read
saves about half of that per token on average: ~22-25 us of today's ~188 us (1M tokens in 187-189 s). That is **~12 %
less time, about 5,300 -> 6,000 tok/s**. At 128K the lb array (16 MB per tile) stays in L2, so expect at most 1-2 %
there.

### 2.5 A': f16 copy of KG (also exact, after A)

prep/commit would store each group key once more as f16, with its B1, B2 (264 B per group), next to the f32 key that
the exact scores need. bound then reads 66 MB instead of 128 MB per tile at 1M (0.25 ms at 263 GB/s) and skips the
f32->f16 conversion and norms that each of the 4 row-block CTAs of a slice repeats today. The lb bits stay the same.
It costs 660 B per token over the 10 layers (+5.7 % of a kv8 page, 660 MB at 1M). Expected: bound turns mma-bound,
~0.5-0.6 ms per tile. Only worth it if ncu shows the fused bound waiting on DRAM.

## 3. B: rough preselection (measured on the dump)

### 3.1 Formats

Bytes are per group key (128 dims). The query is either f32 ("q full") or in the same format ("q match", which is
what a tensor-core rough pass would run).

| format | bytes/group | KG per tile at 1M | DRAM time at 263 GB/s | mma vs f16 |
| --- | --- | --- | --- | --- |
| f32 (today, converted to f16 in bound) | 512 | 128 MB | 0.49 ms | 1x |
| f16 (+ B1, B2) | 264 | 66 MB | 0.25 ms | 1x |
| int8, one scale per group | 132 | 33 MB | 0.13 ms | 2x (s8 mma) |
| e4m3, one scale per group | 132 | 33 MB | 0.13 ms | 2x (f8 mma) |
| int4, f16 scale per 32 | 72 | 18 MB | 0.07 ms | 4x |
| NVFP4 (e2m1, e4m3 scale per 16) | 72 | 18 MB | 0.07 ms | 4x (block-scaled mma) |
| PCA-k coefficients in f16 (k = 16 / 32 / 64) | 32 / 64 / 128 | 8-32 MB | 0.03-0.12 ms | k / 128 |

PCA basis: per layer from 65,536 random group keys of the whole dump, centered, so it is optimistic.

### 3.2 Is the exact top 512 inside the rough top M?

"M full" is the rough rank that covers the whole exact top 512, as median / max over the 16 rows. Then, for each M:
the rows where none of the exact top 512 is missed (min over the 9 layer-depth points), and the most groups any row
missed. Groups missed by int4 and NVFP4 lie at 1.00-1.10 L (max s/L), by PCA at up to 2.3 L; the missed score mass
is about (count) x L.

| format | q | M full median / max | M=1024 rows ok, max missed | M=2048 | M=4096 | M=8192 |
| --- | --- | --- | --- | --- | --- | --- |
| f16 | match | 512 / 516 | 100 %, 0 | 100 %, 0 | 100 %, 0 | 100 %, 0 |
| int8/g | full | 522-530 / 559 | 100 %, 0 | 100 %, 0 | 100 %, 0 | 100 %, 0 |
| int8/g | match | 530-538 / 578 | 100 %, 0 | 100 %, 0 | 100 %, 0 | 100 %, 0 |
| e4m3/g | full | 580-612 / 687 | 100 %, 0 | 100 %, 0 | 100 %, 0 | 100 %, 0 |
| e4m3/g | match | 590-643 / 747 | 100 %, 0 | 100 %, 0 | 100 %, 0 | 100 %, 0 |
| int4/32 | full | 922-1,240 / 2,962 | 6-81 %, 26 | 94-100 %, 2 | 100 %, 0 | 100 %, 0 |
| int4/32 | match | 1,149-1,970 / 4,220 | 0-25 %, 38 | 50-100 %, 7 | 94-100 %, 1 | 100 %, 0 |
| NVFP4/16 | full | 874-1,142 / 2,374 | 31-88 %, 10 | 94-100 %, 1 | 100 %, 0 | 100 %, 0 |
| NVFP4/16 | match | 971-1,680 / 3,558 | 0-69 %, 24 | 94-100 %, 3 | 100 %, 0 | 100 %, 0 |
| PCA-16 | full | 12K-130K / 235K | 0 %, 497 | 0 %, 460 | 0 %, 424 | 0-38 %, 372 |
| PCA-32 | full | 7K-80K / 227K | 0 %, 435 | 0 %, 395 | 0-25 %, 345 | 0-56 %, 256 |
| PCA-64 | full | 1.8K-19K / 124K | 0 %, 238 | 0-56 %, 171 | 0-75 %, 95 | 6-100 %, 41 |

By layer and depth (full table in the raw output): a0 is the hardest layer for the 4-bit formats and for PCA. 1M is
harder than 250K for int4 (int4 q match at M=2048: 88 % / 94 % / 50 % of rows at a0 250K / 500K / 1M). int8 and e4m3
show no trend: int8's worst rank (q match) is 541-578 at every point.

### 3.3 Exact forms with compressed keys

A compressed key could also give a rigorous per-group bound (Cauchy-Schwarz with |q - q^| and |k - k^|), which would
keep the selection exact. The table gives candidates and uncertain (exact-scored) groups per row, means over the rows,
ranges over the 9 points:

| keys / q | candidates | uncertain |
| --- | --- | --- |
| f16 / f16 (today's bound, per group) | 531-547 | 47-70 |
| int8/g / f32 | 1,065-1,745 | 923-1,658 |
| int8/g / int8 | 2,119-4,678 | 2,068-4,653 |
| e4m3/g / f32 | 4.9K-14.9K | about all of them |
| int4/32, NVFP4/16 | nearly every group | nearly every group |

Every uncertain group costs an exact score (512 B gathered per group), so only f16 keys make an exact bound cheap.

### 3.4 Time estimate for B (estimated)

B still has to keep the rough top M out of ~250K groups per row, the same problem A solves (the seed then becomes the
M-th largest rough score over the hot set). Its dense pass, with int8 or e4m3 keys, takes 33 MB of keys and runs the mma
at twice the f16 rate: ~0.25-0.4 ms per tile. Its second stage gathers M f16 keys per row (264 B each; M = 1024:
69 MB per tile, partly from L2), computes lb, H and the uncertain exact scores: ~0.1-0.25 ms. B on top of A: ~0.4-0.6
ms per tile against A's 0.7-0.9, about 4-12 us per token at depth 1M, **1-3 % of a 1M read**. The 4-bit formats need
M = 2048-4096: their second stage then reads 138-276 MB per tile, more than the whole lb array today, so they lose.
B without A (rough scores written for every group, as lb is today): the 128 MB of writes and reads stay, and only the
KG read and some mma shrink. That is ~1.5 ms against 2.0 today, and the selection is no longer exact.

## 4. Risks and open points

- **Seed quality is the whole of A's gain.** The worst row here kept 12.2K (a4 at 250K, seed 0.72 L). A topic jump,
  such as a file boundary in a concatenated read, can weaken the seed. Survivors then grow towards the seedless
  ~30K; the result stays exact, only slower. The list capacity (16K) and the fallback keep it correct. The global
  running threshold (v2) caps the tails (12.5K -> 8.5K here).
- **The hot set in the kernel differs from the simulation's** (section 2.3): rows 16 positions apart within one tile,
  against 64 apart over ~1,000 positions here. Check before building.
- **The time estimates are estimates.** They assume the 4 row-block CTAs of a slice share each KG block through L2, as
  today, and that the mma pipe rises from 35 % to 60-75 % once the lb stores are gone. ncu on the first build decides
  between A and A'.
- **The sample is small.** One text (the repo's sources), 3 of 10 layers, 16 rows per point, every 64th position.
  Near-ties at the cut were not modelled. They do not matter for A, which is exact by construction, but would for
  B's "rows ok".
- The emulated lb differs from the mma's in its accumulation order and in emulated directed rounding. The candidate
  counts match the GPU's within a few percent (section 1).
- A changes the CAND lines of `kern_qsa_tests` (per-group bound), adds launches per tile (hot set, seed), and adds a
  per-layer hot-set buffer if the first tile of a chunk is to be seeded.
- B changes the selection whenever a needed group falls outside the rough top M. That happened in 0 of 144 rows for
  int8 and e4m3 at M = 1024, but this sample cannot show rare failures. B needs a second copy of the keys
  (+132 B per group) and a gate run.

## 5. Result: A built, exact, no gain (2026-12-17), dropped

A was built as specified: a seed pass (each row's lb over the union of the selections of 16 rows of the previous
tile, counted in bins of `lb >> 7`), a fused bound that keeps only pairs whose upper bound reaches the seed's bin edge
(cheap prefilter, then a per-warp queue, then a per-row survivor list), and a pick over that list. It was exact: 0 of
40,960 selecting rows differed at 128K-1M (synthetic keys), and the prompt identity output matched the old build line
for line. It did not pay, so the code was not merged:

- **Seed quality held.** On a real 1M read (code_docs.txt), with the kernel's hot set (every 16th row of the previous
  tile, 4.1-4.8K groups), 1.8-2.7K groups per row survived the bin edge on average, at most 6.3K. The worry of
  section 4 (rows 16 apart) did not come true.
- **Whole reads did not get faster.** B A A B, serving set: 512K 86.1 / 87.5 s off against 85.3 / 87.7 s on; 900K equal
  (1M no longer fits the 48 GiB GPU share the test ran with).
- **Why.** The bound kernel is limited by its instructions per (row, group) pair, not by the 2-byte lb stores. ncu at
  256K: fused bound 83.1M instructions against 66.0M, issue slots 48.7 % against 45.8 %. The pick did get cheaper
  (550 candidates instead of 576, 85 exact scores instead of 120), but the seed pass costs 130-150 us per deep tile
  and eats that. The assumption of section 4 that the mma pipe would rise once the stores are gone was wrong.
- **What could still pay:** fewer bound instructions per pair, or skipping pairs without the mma (a coarse per-block
  bound was already measured dead: every block survives). B's rough int8 pass is the remaining idea; it does the
  dense pass at twice the f16 rate, but changes the selection and needs a gate run.

The diff was kept out of the repository; the description above is what was learned.
