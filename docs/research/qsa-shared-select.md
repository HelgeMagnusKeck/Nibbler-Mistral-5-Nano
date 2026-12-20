# QSA prompt selection shared by a block of rows: how much it changes, what it would gain (2026-12-17)

This is an offline study. No GPU program was run. Another engine (ALDRISE V8.2, read-only notes, idea 1) selects one
set of groups per block of 16 consecutive prompt rows: per group the largest score over the block's rows, then one
top-512. Every row of the block attends that set plus all cells from the block's first group up to itself. That
does ~16x less selection work and loads K/V once per block, so it could make a 1M read much faster for us. But it is
not the reference: a row no longer attends its own top 512. This note measures how far each row's attended set
moves, on our real-text dump, before anyone builds it.

Tool: `tools/qsa_shared_select.py` (numpy, ~4 minutes for the full run below). Raw output (scratch, not kept):
`%USERPROFILE%\AppData\Local\Temp\claude\s\079571918258\scratchpad\qss\full2.txt` and `full2.csv`.

## 0. Findings

1. **Rows do not agree on their groups, even neighbours.** Two rows 4 positions apart share only 60-70 % of their
   top 512. The groups of n rows' own selections, divided by 512, come to:

   | rows | 32K | 1M |
   | --- | --- | --- |
   | 2 | 1.39-1.47 | 1.51-1.70 |
   | 16 | 3.0-4.2 | 5.3-8.5 |

   One shared set of 512 can therefore hold only about half of what each row wants, and it holds less the deeper the
   position, which is exactly where the gain would be.
2. **Shared top-512, max pooling (the other engine's form).** The table gives the mean over layers a0, a4 and a8.
   Recall is the share of the row's own 512 groups that the shared set keeps. Miss is the share of the row's
   attention weight that falls outside the shared set, with the scaled index score as a stand-in for attention (proxy
   explained in section 1).

   | B rows (dump rows) | 32K: recall / miss | 128K: recall / miss | 512K: recall / miss | 1M: recall / miss |
   | --- | --- | --- | --- | --- |
   | 2 | 0.77 / 5.8 % | 0.74 / 8.3 % | 0.69 / 12.8 % | 0.70 / 12.4 % |
   | 4 | 0.68 / 8.9 % | 0.61 / 13.4 % | 0.54 / 21.4 % | 0.53 / 21.2 % |
   | 8 | 0.61 / 11.8 % | 0.53 / 17.6 % | 0.42 / 28.3 % | 0.44 / 26.9 % |
   | 16 | 0.57 / 14.5 % | 0.49 / 20.6 % | 0.38 / 32.1 % | 0.38 / 31.7 % |

   - At B = 16 and 1M, a row loses 62 % of its groups and about a third of its attention weight.
   - The row's 64 best groups are kept only 82-84 % of the time.
   - Per row the p95 of the miss is 40-74 %.
3. **A larger shared set helps too little.**
   - At m = 2 (1,024 shared groups, twice the attention work), B = 16 still misses 5.3 / 11.4 / 20.9 / 21.6 % at
     32K / 128K / 512K / 1M.
   - At m = 2, B = 2 misses 1.2 / 2.2 / 5.5 / 5.4 %, but a block of 2 saves little (section 3).
   - The other pooling rules do not rescue it.
     - Sum is worse than max: it loses top groups of single rows.
     - Union keeps every row's top-64 for B <= 8, at 10-20 % less miss than max. But it needs every row's own
       ranking, so it saves no selection work.
4. **Measuring stick: the row's own selection with a smaller budget.** Keeping only its own top k misses:

   | k | miss |
   | --- | --- |
   | 480 | 1.0-1.7 % |
   | 448 | 2.0-3.5 % |
   | 384 | 4.4-7.4 % |
   | 256 | 10.8-17.1 % |

   - **Max-pooled B = 16 at m = 1 is worse than halving our budget to 256.** At m = 2 it is about as bad as budget
     256-384.
   - B = 2 at m = 1 is about as bad as budget 384.
5. **Speed if it were built (estimate, section 3).**
   - B = 16, m = 1: 1M read +45-70 %, 128K +8-12 %, 32K +3-5 %.
   - B = 4 gets ~80 % of that gain, because the bound's epilogue and pick shrink with any B >= 4, while the
     attention bytes shrink as 1/B.
   - The quality numbers above apply to all of these.

**Recommendation: do not build the shared selection, in any of the measured forms.** Every form that saves real
time (B >= 4, max or sum pooling) moves 6-32 % of a row's attention weight (proxy) on average, and 20-74 % at the
p95. That is the size of the change from halving the QSA budget. It is not the near-cut flips that numeric changes
cause (budget 500: 0.4-0.6 %). Accepted numeric changes such as kv8 and A16 move far less than that. I see no form
that would plausibly pass a quality gate while still saving the selection work.

If someone still wants a real quality number before closing this, the cheap experiment is not the shared kernels.
It is a debug knob that lowers `qsa::Layer::budget` for prompt rows to 384 or 256, plus a long-context quality test.
Today's gate cannot see this change: its 35 documents average ~1,000 positions, and selection only starts at
T >= 2,052. If budget 256 passed a long-context NLL/KLD test, B = 16 at m = 2 would be worth a second look.
Otherwise it is dead.

## 1. Data and method

- **Dump** `qfuse\dump4`: a 1,000,000-token read of the repo's own sources (`prompt_long_tests ... dump`, 16K chunks,
  5,628 tok/s; log `qfuse\dump4.log`). It holds the index queries of every 4th position (header word 0 = 4, 250,000
  rows, row r = position 4r) and all 250,000 group keys, for attention layers a0, a4, a8 (model layers 3, 19, 35).
  The format is the one above `Core::qsa_dump`.
- **Model (spec 03 4.8, 4.9).**
  - s_g = sum over the 4 heads of ReLU(iq_h . KG[g]), float32 numpy dots.
  - A row at position p sees cg = (p + 1) // 4 complete groups. Its reference set R = its own top 512 of those.
  - The open group's cells are attended in both forms, so they are left out.
- **Shared form (the other engine's).**
  - Block of rows starting at p0. Candidates are only the groups complete before the block (g < p0 // 4).
  - One set S of 512 m groups by the pooled score: max over the block's rows, sum, or union (each row's own top
    512 m / n, then filled or cut by the max-pooled score).
  - Each row attends A = S plus the dense local groups p0 // 4 .. cg - 1.
  - Blocks start at multiples of 64. There are 24 blocks per (layer, depth), spread over the last quarter of the
    depth (at most the last 32K positions); n = 16 gives 384 rows per point.
- **Proxy for attention weight.** The dump has no attention q and k, so the real attention is not available.
  - soft (headline): w_g = exp(s_g / sqrt(128)), the reference's scaled index score used as a logit, normalised over
    R. This assumes the indexer scores rank and weight groups the way attention does.
  - lin: w_g = s_g. It weighs near-cut groups more: for max, B = 16, m = 1 it gives 36-70 % miss instead of
    15-32 %. It is in the CSV.
  - TV: total variation between the soft distribution restricted to R and to A. If soft were the attention, it would
    bound the output change: |o_R - o_A| <= 2 TV max|v|.
    - At m = 1, TV is about the miss.
    - At m >= 1.5, TV does not fall with m. The extra groups add weight the reference does not attend: TV
      0.07-0.22 at m = 2.
- **Consecutive rows (the main limit).** The dump has every 4th row. A table row "B rows" pools n = B dump rows,
  which lie 4 positions apart. Two checks:
  - **Spacing sweep** (n fixed, rows 4 / 8 / 16 / 32 apart): the miss grows only slowly with the distance. For
    n = 2 at 32K it is 5.8 / 6.5 / 6.5 / 6.5 %. For n = 4 at 1M it is 21.2 / 23.4 / 24.3 % at 4 / 8 / 16.
  - **Overlap of truly consecutive rows**, from the README (src/kern/qsa, "Missing": raw selections of a 128K read,
    layer 0, 28K-125K). Distinct groups over 512:

    | rows | README, consecutive | here, 4 apart (a0, 32K-128K) |
    | --- | --- | --- |
    | 2 | 1.33-1.39 | 1.47-1.62 |
    | 4 | 1.78-1.99 | 2.10-2.50 |
    | 8 | 2.41-2.89 | 2.95-4.00 |
    | 16 | 3.25-4.30 | 4.16-6.16 |

  - So truly consecutive rows agree somewhat more. **A real block of B rows behaves like n = B/2 to B dump rows:**
    real B = 16 lies between the n = 8 and n = 16 rows above, and real B = 4 between n = 2 and n = 4. This
    approximation is stated, not measured; a step-1 dump would settle it.
  - It does not change the conclusion. Real B = 16 at m = 1 misses 12-32 % (n = 8..16). Real B = 4 misses 6-21 %
    (n = 2..4).
  - For that reason no step-1 dump was made. It would need a core.cpp change, which is outside this task.
- **Limits.**
  - One text (the repo's sources), 3 of 10 layers, 24 blocks per point.
  - Ties at the cut were not modelled. Scores are float32 dots, not the exact path's bits (that does not matter at
    this size of effect).

## 2. Results

Mean over layers a0, a4, a8; rows 4 positions apart. Each cell is recall / soft miss / top-64 recall / TV.

| rule | m | B (dump rows) | 32K | 128K | 512K | 1M |
|---|---|---|---|---|---|---|
| max | 1 | 2 | 0.77 / 5.8 % / 0.99 / 0.058 | 0.74 / 8.3 % / 0.99 / 0.083 | 0.69 / 12.8 % / 0.97 / 0.128 | 0.70 / 12.4 % / 0.97 / 0.124 |
| max | 1 | 4 | 0.68 / 8.9 % / 0.98 / 0.089 | 0.61 / 13.4 % / 0.97 / 0.134 | 0.54 / 21.4 % / 0.92 / 0.214 | 0.53 / 21.2 % / 0.94 / 0.212 |
| max | 1 | 8 | 0.61 / 11.8 % / 0.96 / 0.118 | 0.53 / 17.6 % / 0.94 / 0.176 | 0.42 / 28.3 % / 0.86 / 0.283 | 0.44 / 26.9 % / 0.90 / 0.269 |
| max | 1 | 16 | 0.57 / 14.5 % / 0.94 / 0.145 | 0.49 / 20.6 % / 0.91 / 0.206 | 0.38 / 32.1 % / 0.82 / 0.321 | 0.38 / 31.7 % / 0.84 / 0.317 |
| max | 1.25 | 16 | 0.66 / 11.0 % / 0.96 / 0.110 | 0.55 / 17.4 % / 0.93 / 0.174 | 0.44 / 28.4 % / 0.85 / 0.284 | 0.43 / 28.3 % / 0.87 / 0.284 |
| max | 1.5 | 4 | 0.84 / 4.3 % / 0.99 / 0.061 | 0.76 / 8.0 % / 0.99 / 0.098 | 0.68 / 14.7 % / 0.95 / 0.167 | 0.66 / 14.8 % / 0.97 / 0.162 |
| max | 1.5 | 16 | 0.72 / 8.6 % / 0.97 / 0.090 | 0.61 / 14.9 % / 0.95 / 0.151 | 0.48 / 25.4 % / 0.88 / 0.256 | 0.48 / 25.6 % / 0.90 / 0.258 |
| max | 2 | 2 | 0.95 / 1.2 % / 1.00 / 0.075 | 0.93 / 2.2 % / 1.00 / 0.105 | 0.87 / 5.5 % / 0.99 / 0.154 | 0.88 / 5.4 % / 0.99 / 0.139 |
| max | 2 | 4 | 0.91 / 2.4 % / 1.00 / 0.071 | 0.84 / 5.3 % / 0.99 / 0.106 | 0.76 / 11.1 % / 0.96 / 0.168 | 0.74 / 11.3 % / 0.98 / 0.156 |
| max | 2 | 8 | 0.85 / 3.8 % / 0.99 / 0.071 | 0.75 / 8.5 % / 0.98 / 0.115 | 0.63 / 17.3 % / 0.93 / 0.197 | 0.64 / 16.5 % / 0.96 / 0.184 |
| max | 2 | 16 | 0.81 / 5.3 % / 0.99 / 0.078 | 0.69 / 11.4 % / 0.97 / 0.130 | 0.56 / 20.9 % / 0.91 / 0.221 | 0.55 / 21.6 % / 0.92 / 0.224 |
| sum | 1 | 16 | 0.66 / 12.7 % / 0.93 / 0.127 | 0.57 / 18.9 % / 0.88 / 0.189 | 0.47 / 29.5 % / 0.80 / 0.295 | 0.46 / 30.2 % / 0.79 / 0.302 |
| sum | 2 | 16 | 0.85 / 5.1 % / 0.97 / 0.085 | 0.74 / 10.9 % / 0.94 / 0.137 | 0.63 / 20.3 % / 0.87 / 0.223 | 0.60 / 22.2 % / 0.86 / 0.237 |
| union | 1 | 4 | 0.68 / 7.8 % / 1.00 / 0.078 | 0.62 / 11.8 % / 1.00 / 0.118 | 0.54 / 18.1 % / 1.00 / 0.181 | 0.53 / 18.4 % / 1.00 / 0.184 |
| union | 1 | 16 | 0.58 / 13.5 % / 0.96 / 0.135 | 0.49 / 19.5 % / 0.94 / 0.195 | 0.39 / 29.4 % / 0.89 / 0.294 | 0.39 / 29.6 % / 0.89 / 0.296 |
| union | 1.5 | 2 | 0.95 / 1.0 % / 1.00 / 0.041 | 0.93 / 1.7 % / 1.00 / 0.054 | 0.90 / 2.9 % / 1.00 / 0.069 | 0.90 / 2.9 % / 1.00 / 0.061 |
| union | 1.5 | 4 | 0.85 / 3.4 % / 1.00 / 0.051 | 0.78 / 6.2 % / 1.00 / 0.077 | 0.71 / 10.7 % / 1.00 / 0.120 | 0.69 / 11.5 % / 1.00 / 0.123 |
| union | 2 | 4 | 0.92 / 1.6 % / 1.00 / 0.064 | 0.87 / 3.5 % / 1.00 / 0.091 | 0.82 / 6.4 % / 1.00 / 0.120 | 0.79 / 7.2 % / 1.00 / 0.112 |
| union | 2 | 16 | 0.82 / 5.0 % / 1.00 / 0.075 | 0.70 / 10.4 % / 1.00 / 0.120 | 0.58 / 18.3 % / 1.00 / 0.193 | 0.56 / 19.3 % / 1.00 / 0.200 |

Union with m = 2 and B = 2 keeps both rows' full selections, so its miss is 0. That is the exact masked-union idea;
it needs each row's own selection.

**By layer** (max, m = 1). Each cell is recall / soft miss (p95 over rows) / top-64 recall.

| B | layer | 32K | 128K | 512K | 1M |
|---|---|---|---|---|---|
| 2 | a0 | 0.75 / 5.0 % (17 %) / 0.99 | 0.68 / 9.7 % (21 %) / 0.99 | 0.67 / 13.2 % (38 %) / 0.98 | 0.64 / 13.8 % (33 %) / 0.99 |
| 2 | a4 | 0.80 / 5.0 % (19 %) / 0.99 | 0.77 / 6.1 % (26 %) / 0.99 | 0.71 / 10.5 % (31 %) / 0.97 | 0.74 / 9.4 % (27 %) / 0.98 |
| 2 | a8 | 0.76 / 7.5 % (25 %) / 0.99 | 0.75 / 9.0 % (24 %) / 0.99 | 0.70 / 14.7 % (42 %) / 0.95 | 0.71 / 14.1 % (47 %) / 0.96 |
| 16 | a0 | 0.53 / 13.4 % (31 %) / 0.95 | 0.39 / 25.2 % (47 %) / 0.88 | 0.35 / 29.3 % (47 %) / 0.85 | 0.28 / 37.6 % (61 %) / 0.80 |
| 16 | a4 | 0.62 / 12.6 % (39 %) / 0.94 | 0.57 / 13.2 % (38 %) / 0.95 | 0.42 / 28.6 % (67 %) / 0.85 | 0.45 / 24.9 % (57 %) / 0.89 |
| 16 | a8 | 0.57 / 17.4 % (40 %) / 0.93 | 0.51 / 23.5 % (51 %) / 0.90 | 0.36 / 38.5 % (74 %) / 0.75 | 0.41 / 32.7 % (71 %) / 0.82 |

**Measuring stick** (each row's own top k instead of 512, no sharing). Mean soft miss, with the worst layer's p95 in
brackets.

| k | 32K | 128K | 512K | 1M |
|---|---|---|---|---|
| 500 | 0.4 % (1 %) | 0.5 % (1 %) | 0.6 % (1 %) | 0.6 % (1 %) |
| 480 | 1.0 % (2 %) | 1.3 % (2 %) | 1.7 % (3 %) | 1.7 % (3 %) |
| 448 | 2.0 % (4 %) | 2.7 % (5 %) | 3.5 % (6 %) | 3.5 % (6 %) |
| 384 | 4.4 % (9 %) | 5.7 % (11 %) | 7.4 % (12 %) | 7.4 % (12 %) |
| 256 | 10.8 % (22 %) | 13.4 % (24 %) | 17.1 % (28 %) | 17.0 % (28 %) |

**What would plausibly pass.** This is a judgement; the gate itself needs the full model and a long-context text.

- Numeric changes we accepted flip groups only near the cut: about budget 500 on this scale. Their whole-output
  effect is KLD +0.0016 (kv8) or -0.0008 (A16).
- A change that keeps every row's top-64 and misses <= ~1-2 % (budget 480-448 equivalent) might pass.
- Several percent (budget <= 384) is a different model at long context.

Only two measured forms stay below ~2 % at every depth:

- union with m = 1.5 or more and B = 2 (dump rows);
- max with m = 2 and B = 2, but only at 32K-128K.

Neither saves selection work.

## 3. What it would gain

Today's prompt QSA per row and layer (us), from `tprompt` (4,096-row chunk, whole QSA chunk; src/kern/qsa README
"Deep rows"):

| | 128K | 256K | 512K | 1M |
| --- | --- | --- | --- | --- |
| whole QSA chunk | 4.7 | 7.05 | 11.5 | 17.1 |

- At 1M, nsys gives bound 5.2 and pick 2.6.
- The remaining ~9.3 us is prompt_sel8 plus prep. This is inferred: prompt_sel8 alone was measured only at 32K
  (2.24 us) and 128K (2.96 us). The row's 2,051 cells mostly come from DRAM at that depth.

Shared form, B = 16, m = 1, estimated at 1M:

| part | today (us) | shared (us) | why |
| --- | --- | --- | --- |
| bound | 5.2 | 2-2.5 | the epilogue shrinks from ~30 instructions per (row, group) to ~4 and the stores to 1/16; what remains is the f16 mma and the tile's KG read, ~0.5 ms per 256-row tile |
| pick | 2.6 | ~0.2 | one top-512 per block |
| attention | ~9 | 1-2 | K/V loaded once per block, so it becomes tensor-bound |

That is about 3.5-5 instead of 17 us per row and layer: -120 to -135 us per token at depth 1M. At 128K it is about
-27 to -32 us, and at 32K -15 to -18.

Turning per-depth savings into whole-read time:

- Calibration: the gather_wave pick change saved, by the same tprompt arithmetic, ~70 s on a 1M read; it measured
  -63 s.
- With that calibration, the 1M read loses ~60-75 s of 178-189 s: **+45-70 % tok/s**.
- A 128K read: +8-12 %. A 32K read: +3-5 %.

Other block sizes and budgets:

- m = 2 doubles the attention's tensor work: still about -110 to -125 us per token at 1M.
- B = 4: bound as for 16, pick 0.65, attention ~2.5-3 us. That is ~80 % of the B = 16 gain.
- B = 2: about half the gain.

**This gain is not reachable within the quality numbers above.** For reference, the exact alternatives already
studied:

- the fused bound+select (A): built, no gain;
- the combined error-term epilogue (ALDRISE notes idea 2.2): exact, est. +7-9 % at 1M, not built;
- an exact masked union of neighbouring rows' selections for shared K/V loads: README "Missing" — 0.62-0.70 of the
  bytes for 1.8-1.9x the tensor work at R = 4, not worth it.

The exact masked union at B = 16 would load the union, 3.25-4.3 x 512 groups per block (0.2-0.27 of today's bytes
per row). But it would compute 3.25-4.3x the QK/PV tensor work per row, so it gains nothing either.
