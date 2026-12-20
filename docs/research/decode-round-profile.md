# Decode round profile, kernel by kernel

## Re-profile 2026-12-09 evening (master 3f28257 = build int32, 4-bit dense + approximate head), branch pr-fuse2

Question: can fusing kernels / cutting launches and gaps make single-request decoding faster? Same method as below
(`nsys --trace=cuda --cuda-graph-trace=node`, `batch_probe same 1 tokens=256`, rounds of the modal kernel count,
exclusive time per kernel), serving set `NIBBLER_STAGE2=gdn,hc,head,attn_q,attn_k,attn_o,shared,moe_y,dense_a8,moe_a8,dense_w4`.
Scripts (`kseq.py`, `prof.ps1`, `ab.ps1`) in the session scratchpad `fuse2\`.

**Round:** 76 rounds of **610 kernels** (8-row bucket), span median **16.96 ms** (GPU 67 C, 2,333 MHz).

**Idle gaps: 0.** The exclusive times add up to the span (idle < 1 us per round): PDL still hides every launch, the GPU
never waits for the host or for a launch. What a kernel boundary still costs is the dependent hand-over itself: the
smallest kernels in the round (QSA `select` 0.7-0.9 us, `leaf_ring` 0.5, head `chunk` 1.3) show it is ~1 us when
nothing hides it. Kernels that move no bytes (prep, quantize, norms, top-k, selections, accept, merges) take
**~0.88 ms per round (5.2 %)** in all, and a fusion only removes their boundary (~1 us each), not their serial work:
the ceiling for launch/gap work at 1 request is ~0.15-0.3 ms (1-2 %).

Top items at 1 request (exclusive us per round, n = calls per round):

| kernel | n | excl us | note |
| --- | ---: | ---: | --- |
| MoE routed gate+up (a8 dec, 1024 CTAs) | 40 | 4,316 | ~108 us per layer, at DRAM speed |
| MoE routed down (a8 dec, 1536 CTAs) | 40 | 2,421 | ~60 us per layer |
| hc reads | 81 | 1,984 | 19-35 us per read vs 17.5 floor |
| GDN in_proj (NVFP4 dense, 772 CTAs) | 30 | 1,657 | 55 us per layer |
| GDN out_proj (K8 a8g, `dense8g`) | 30 | 1,138 | 36 us per layer (8.4 MB: ~233 GB/s) |
| head screen (NVFP4 copy, 286 MB) | 1 | 1,052 | 272 GB/s |
| MoE start (router + top-k + shared gate+up) | 40 | 687 | 13-20 us per layer |
| drafter screen (hot vocabulary) | 1 | 546 | |
| attention q_proj (NVFP4) | 11 | 500 | (incl. one drafter product) |
| drafter block products (`dense` 128 / `rows` 384, 128) | 27 | 802 | 5 drafter layers |
| GDN window (scan) | 30 | 320 | 9-11 us per layer after prep |
| **GDN prep** | 30 | **254** | 8-9 us per layer, 0 bytes |
| drafter `hot_select`, `attn_tc` (5) | 6 | 276 | |
| QSA attend / merge / prep / score / select | 50 | 253 | |
| quantize (a8g, before out_proj) | 30 | 61 | 2 us per call since pr-dfuse |
| **head `tau`** | 1 | **51** | one CTA per row, fully serial |
| **`round_bh` (u -> f16(bf16(u)) before the NVFP4 o_proj)** | 7 | **47** | 0 bytes |
| head prep / rescore / accept | 4 | 82 | 25.5, 23 + 14, 19 us |

### Tried: GDN prep folded into the window (not kept)

`prep_window()`: the window kernel's 4 producer warps do prep's per-row math themselves (q, k, v conv + SiLU + L2
norm, gates, the same functions so the same bits; staging rows written as prep did; clusters of 2 so the two value
heads of a key head have both read their hist taps before either shifts them). `kern_gdn_tests check` passed in full
for it (8,124 checks, decoding bit-identical to prep + window, every window / lazy-commit / multi-slot case). But:

| per round, 1 request (nsys, GDN prep + scan exclusive) | us |
| --- | ---: |
| prep + window (base) | 573 |
| prep_window, clusters of 2, 4 rows per producer step | 559 |
| prep_window without clusters (racy on hist, timing only) | 534 |
| prep_window, 8 rows per producer step | 651 |

`kern_gdn_tests speed` (30 layers, us per layer): 1 slot of 4 rows 13.5 -> 11.0, 8 rows 17.1 -> 16.9, 16 rows 22.2 ->
22.5, 4 slots of 1 row 72.6 -> 77.5, 4 slots of 4 rows 39.1 -> 44.0. The prep work does not go away: it moves from 8 x
rows CTAs (all in parallel) into 4 producer warps per head in front of the first tile, and with more than one slot
the longer window CTAs (1 per SM) run in more waves. -14 us per round at 1 request, slower at 4: dropped.

### Done (branch pr-fuse2, bits unchanged)

| change | per round at 1 request (nsys exclusive, same 8-row bucket) |
| --- | --- |
| QSA window merge writes the NVFP4 o_proj input f16(bf16(u)) itself (`qsa::Layer::out16` now also in `forward()`): no `prod_round_rows_bh` pass in the 7 attention layers with an NVFP4 o_proj (src/kern/qsa README) | round_bh 46.7 -> 0, merge 71.2 -> 81.0: **-37 us**, 610 -> 603 kernels |
| head `tau_kernel`: the gather keeps 8 chunks' loads in flight (was one dependent L2 round trip per qualifying chunk), the rank reads the candidate list once per thread (src/kern/head README) | tau 50.6 -> 34.8: **-16 us** |

Together ~-0.05 ms per round (0.3 %), below the run-to-run noise of `batch_probe` on this machine during the test
(another agent's GPU jobs between runs, 52-72 C): A/B tables in the branch commit / report show no significant
difference either way at 1, 4 and long 32K.

### What dominates instead

Bytes: routed experts 6.7 ms, hc reads 2.0, the 4-bit / 8-bit dense products ~3.8, head + drafter screens 1.6 of the
17 ms round, all at or near DRAM speed. The rest is ~0.9 ms of serial zero-byte kernels (GDN prep 0.25, drafter block
norms / convs ~0.2, QSA small kernels ~0.15, head selection + accept ~0.15) whose cost is their own latency chain, not
their launches. Faster single-request decoding has to come from fewer bytes (or fewer rounds per token), or from
making those serial chains shorter inside the kernels, not from fusing launches.

---

# Earlier profile (2026-12-09, master 076688c: before 4-bit dense weights and the approximate head)


Where the time of one decode round goes, per kernel, against the bytes it must move. Answers Q2 of
`decode-techniques.md` ("where are the 2.3-3.4 ms of non-byte time").

## Method

- Build `int28` (= master 076688c), serving set `NIBBLER_STAGE2=gdn,hc,head,attn_q,attn_k,attn_o,shared,moe_y,dense_a8,moe_a8`.
- `nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none` on `batch_probe same 1 tokens=256`
  and `batch_probe same 4 tokens=192`, exported to sqlite.
- A round = one graph launch with the accept kernel; only rounds of the most common kernel count (1 at once: 78 rounds
  of 730 kernels; 4 at once: 67 of 770). Per kernel position: median duration, **exclusive** time (how far the kernel
  pushes the end of the round: `end - max(end of every earlier kernel)`, so PDL overlap is not counted twice), and the
  gap before it (`start - max end so far`; negative = it started under its predecessor through PDL).
- Bytes: weights each kernel must read (8-bit dense: M x K + scales; hc E4M3 4.38 MB per read; routed experts 1.77 MB
  per distinct expert, 2/3 gate+up and 1/3 down, 23.6 experts per layer at 1 request = 5.5 rows; router BF16 1 MiB;
  shared K8 2.1 + 1.05 MB, BF16 4.2 + 2.1 MB). GB/s = bytes / exclusive time; the GPU reads its share at 272 GB/s
  best, ~250 sustained.
- Scripts: `kseq.py` (per kernel name and grid), `fam.py` (families), in the session scratchpad `dfuse\`.

## Result: there are no idle gaps

At 1 and at 4 at once the sum of the exclusive times equals the round span (idle gaps < 1 us per round). The GPU is
never idle between kernels: PDL hides every launch. **All non-byte time is kernels running below DRAM speed**,
mostly small serial kernels whose CTAs wait on latency (one CTA, one warp per row, a few CTAs reading x from L2).

## 1 request (round 20.9 ms, 730 kernels)

Families, per round (exclusive time is the round's critical path; the sum is the round):

| family | kernels | exclusive ms | bytes MB | floor at 250 GB/s ms | above floor ms | note |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| MoE routed experts (a8 dec gate+up, down) | 80 | 7.02 | ~1,670 | 6.68 | 0.34 | gate+up 109 us/call (~255 GB/s), down 60 us (~232 GB/s) |
| dense 8-bit products (GDN in/out, q, k, o) | 87 | 4.93 | ~1,200 | 4.80 | ~0.1 | in_proj 93 us = 25.3 MB at 272 GB/s: at the floor |
| head pass 1 + screen + accept | 10 | 2.15 | 509 | 2.03 | 0.1 | pass1p 2.05 ms (not this item) |
| after the accept (drafter block, ring/QSA commits) | 91 | 2.01 | ~450 | ~1.8 | ~0.2 | drafter screen 1.08 ms (not this item) |
| hc reads | 81 | 1.81 | 355 | 1.42 | 0.39 | 17-32 us per read vs 17.5 floor (not this item) |
| **quantize (dense_a8 x -> int8)** | **77** | **0.70** | ~0 | ~0 | **0.70** | **1 CTA, 9-15 us per call** |
| MoE shared expert (gu, down) | 80 | 0.60 | 252 | 1.0 | (below: prefetched before the wait) | |
| dense BF16 products (v, ik, 3 o_proj, PLE) | 25 | 0.45 | ~160 | 0.64 | - | |
| **GDN window (scan)** | 30 | **0.45** | 63 (state) | 0.25 | **0.20** | 14-24 us per layer |
| **MoE router** | 40 | **0.37** | 42 | 0.17 | **0.20** | 17 CTAs, 7.4-11 us for 1 MiB |
| **GDN prep** | 30 | **0.25** | ~0 | ~0 | **0.25** | 8 CTAs, 8-9 us |
| attention (qsa prep/score/select/attend/merge) | 50 | 0.24 | KV pages | - | ~0.2 | 27 us per layer |
| **MoE top-k** | 40 | **0.20** | 0 | 0 | **0.20** | 1 CTA, 5 us |
| taps, PLE, copy | 9 | 0.06 | | | | |

Sum of the bold latency-bound serial kernels: **~1.8 ms of 20.9 (8.6 %)**, the quantize alone 0.70 ms.

One GDN layer at 1 request (us, exclusive; GB/s from the exclusive time):

| kernel | grid | dur | excl | bytes | GB/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| hc read (attn) | 48 | 30-37 | 17-32 | 4.38 MB | 140-250 |
| quantize x (f32 -> int8, 8 rows) | 1 | 9-18 | 6-13 | 0 | - |
| in_proj (K8, 12352 x 2048) | 193 | 101-110 | 92-94 | 25.3 MB | 272 |
| GDN prep | 8 | 25-28 | 8-9 | 0 | - |
| GDN window | 32 | 24-34 | 14-24 | 2.1 MB state | 90-150 |
| quantize r (4096) | 1 | 31-46 | 11-15 | 0 | - |
| out_proj (K8, 2048 x 4096) | 32 | 62-77 | 34 | 8.4 MB | 247 |
| hc read (mlp) | 48 | 67-70 | 19-21 | 4.38 MB | 210-230 |
| router (BF16 256 x 2048 + gate vector) | 17 | 9.5-13 | 7.4-11 | 1.05 MB | 95-140 |
| top-k | 1 | 13.6-16 | 5.2 | 0 | - |
| shared gate+up (K8, layers 0-19) / BF16 | 64 | 22 / 25 | 9-12 / 10.5 | 2.1 / 4.2 MB | 190-230 / 400 (prefetched) |
| routed gate+up (a8 dec) | 1024 | 115-152 | 110-147 | ~27.8 MB | ~250 |
| routed down (a8 dec) | 1536 | 93-126 | 60-83 | ~13.9 MB | ~230 |
| shared down (K8) / BF16 | 64 | 10-15 | 4.3-5 / 3.8 | 1.05 / 2.1 MB | 240 / 550 (prefetched) |

An attention layer replaces in_proj .. out_proj by: quantize, q (K8 8192 x 2048, 16.8 MB, 77 us = 218 GB/s), k (K8,
5.6 us), v and ik (BF16, 3.2-3.7 us each), qsa prep 3.2, score 2.4, select 0.9, attend 11-14, merge 6.5, quantize
(9.6-9.9 us), o_proj (K8, 35 us).

After the accept (1 request): accept 19 us (1 CTA of 32 threads), leaf ring 0.5, QSA commit 1.1, drafter ring commit
(rows 44, commit_norm 2, 5 small dense 9, commit_store 8.4 us), then the drafter block (5 layers x ~130 us) and its
screen (1.08 ms).

## 4 at once (round 35.9 ms, 770 kernels, ~17 rows)

| family | exclusive ms | note |
| --- | ---: | --- |
| MoE routed experts | 13.87 | gate+up 323 us, down 197 us per layer |
| dense 8-bit products | 5.95 | in_proj 107 us (772 CTAs of 64 threads) |
| hc window reads | 3.22 | 40-44 us per read |
| after the accept | 2.75 | |
| GDN window (scan) | 2.30 | 71-85 us per layer (state passes) |
| head + accept | 2.28 | |
| MoE shared expert | 1.06 | shared gate+up 21 us (K8) |
| **quantize** | **0.95** | **4 CTAs, 12-13 us per call** |
| attention | 0.60 | |
| **MoE router** | **0.59** | **12-15 us per call for 1 MiB** |
| dense BF16 | 0.56 | |
| GDN prep | 0.29 | |
| MoE top-k | 0.22 | |
| round_z | 0.14 | |

## Reading

1. **The quantize kernel of dense_a8 is the largest pure latency item**: 77 calls, 0.70 ms (1 request) / 0.95 ms (4 at
   once) per round, 0 bytes. One warp per row walks the row's 8-16 steps of 256 values serially (loads, two shuffles,
   an IEEE division, a reciprocal, 8 roundings per step); with 1-4 CTAs nothing hides it.
2. MoE start (router + top-k + shared gate+up behind them): ~0.4 ms above its bytes at 1 request, ~0.6 at 4.
3. GDN prep + scan above the state bytes: ~0.45 ms at 1 request.
4. hc reads ~0.4 ms above floor (owned by the hc item).
5. Products that stream weights (8-bit dense, routed experts) are at 230-272 GB/s: nothing left there for fusions.

## What was done with it (branch pr-dfuse)

| change | 1 at once, per round | 4 at once, per round | bits |
| --- | --- | --- | --- |
| quantization: a warp per (row, 256-value step) instead of per row (`src/kern/prod` README) | quantize 0.70 -> 0.19 ms | 0.95 -> 0.38 ms | same |
| MoE start in one launch: router + top-k + shared gate+up (`src/kern/moe` README) | 1.17 -> 0.84 ms (incl. shared down), 730 -> 650 kernels | router + top-k + shared gate+up 38-41 -> 26-31 us per layer | same |
| no `round_z` in front of an int8-row product: the quantization reads r / u as f32 (rounds them itself) | - (only from 16 rows) | round_z 0.14 -> 0.03 ms | same |

Round span in the nsys runs (different heat, so only roughly): 1 at once 20.9 -> 18.8 ms, 4 at once 35.9 -> 31.0 ms.

Tried and not kept:
- L2 prefetch of out_proj's 8.4 MB by GDN prep after its wait (so DRAM works while prep and the window are latency
  bound). out_proj gained 0.33 ms per round, but prep lost more: bulk prefetches (`cp.async.bulk.prefetch.L2`, 32 KB
  or 2 KB pieces) keep a CTA alive until they land (prep 0.23 -> 0.82-0.87 ms), and per-line `prefetch.global.L2`
  queues ahead of prep's own loads (0.62 ms). Net zero or worse.
- The start kernel with constant barrier ids (several CTAs per SM, one wave): slower (start + quantize 0.81 -> 0.92 ms).

Left (latency-bound, by size at 1 request): GDN window above its state bytes (~0.15 ms) and prep (0.21 ms), attention
(0.20 ms for 10 layers), the start kernel now near its bytes at 1 request but 26-31 us at 4 (x as f32 rows from L2 in
every CTA: the x16 form of research item 5a would need the hc read to write bf16 rows for the MLP read too).
