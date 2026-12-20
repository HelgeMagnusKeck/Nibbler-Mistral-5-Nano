# Nano levers: the todo list

The list of every known lever for the Mistral 5 Nano server, made on 2026-12-20 after the user's app run of 8d43e1c
(-Best: code 134.0, prose 116.6, reading 4.5-5.7K tok/s and 128K 4,755, 1 / 2 / 4 / 8 / 16 at once
100 / 165 / 238 / 333 / 325). It replaces the list "What could still make it faster" in README.md. Lever 34 came later the same day from the spark.cu study
(<ref>\research\2026-12-20-spark-cu\README.md). Gains come from
the measurements in README.md where they exist; "est." marks an estimate. When a lever is done or dropped, set its
status and name the commit and the README section with the numbers.

Status: open, running (branch), done (commit), dropped (why).

## Writing, one request (12.9 ms per step against an 11.6 ms bytes floor)

| # | Lever | Expected gain | Effort | Quality | Status |
|---|---|---|---|---|---|
| 1 | Router, route, grouping and gather in one kernel: the router's epilogue picks the experts and builds the expert list | 0.15-0.25 ms per step (measured costs of the parts) | medium | unchanged | open |
| 2 | Stream reads folded into the kernels that use them: each consumer normalizes as it loads; the writer computes the sum of squares | up to 0.28 ms (measured) | medium | unchanged | open |
| 3 | w2 parts merged into the combine, and the combine into the next stream write | 0.05-0.1 ms (measured) | small | unchanged | open |
| 4 | Sparse w2 at full memory speed (0.63 ms for 0.30 ms of bytes at 1 row) | up to 0.3 ms | medium | unchanged | open |
| 5 | Small hot tensors kept in L2 (norm weights, router, stream state): evict-first / no-L1 loads for big weights, L2-cached loads for small tensors, maybe persisting L2 for the w2 partial sums (spark.cu does both; WDDM support unknown) | 0.05-0.15 ms, est. | small | unchanged | open (hint passed to the lever 7 stage A agent) |
| 6 | Fewer half-empty waves at the end of a product (split work, persistent schedule) | 0.1-0.2 ms, est. | medium | unchanged | open |
| 7 | One persistent kernel per decode step: no kernel boundaries at all | up to ~1.2 ms, est. | large | unchanged | dropped (lab/mk: persistent +0.15-0.25 ms only; boundary PDL 0.30 us < barrier 0.6-0.7 us) |
| 8 | Smaller head screen (454 MB = 1.68 ms): a 2-bit screen, fewer ids rescored, or a reduced vocabulary with the full head as fallback | 0.4-0.8 ms, est. | medium | exact rescoring should keep the tokens; must be checked | open |
| 34 | Head rows skipped by an exact score bound: a row is read only if a cheap upper bound on its logit can still win (greedy) or stay above best - 5.3 (min_p 0.005 sampling); spark.cu uses it for greedy. First a Python check of the skip rate on real hidden states | 0.5-1.2 ms if most of the screen is skipped, est. | medium | unchanged (exact bound) | dropped (pr-nano-q1, offline on 1,802 real hidden rows: Cauchy-Schwarz and spark.cu's 16 segment norms skip 0 % of the rows, since ||w|| ||x|| is about 110 against a largest logit of 23; the best bound tried, x's top 1,024 principal directions, skips 47 % greedy / 28 % min_p but reads 537 MB, more than the screen; README "Head rows skipped by a score bound") |
| 9 | Router in FP8 instead of BF16 (88 -> 44 MB) | 0.16 ms | small | KL check (routing flips) | open |
| 10 | Part of the GDP input in 3 bits (1,024 MB, a third of all bytes) | up to ~1 ms, est. | medium | probably too costly, like latent | open |
| 11 | Latent in 4 bits | 0.3 ms | done | KL 0.0139 against 0.006 | dropped (KL, README "Which groups in 4 bits") |

## Drafts (more tokens per round; output unchanged)

| # | Lever | Expected gain | Effort | Quality | Status |
|---|---|---|---|---|---|
| 12 | MTP block in 4 bits: no logit of the model changes; the draft takes 0.94 ms per round, 0.80 of it bytes | measured: draft 0.94 -> 0.81 ms per round (bytes 78.7 -> 45.6 MB), drafts taken -0.1 to +0.8 points, about +0.8 % (server A B B A: new code +1.0 / +3.9 %, prose +1.2 / +1.4 %, within the spread) | small | unchanged (the same tokens, checked) | done (pr-nano-q2, uncommitted: `mtp` in -Best's trunk4 groups; README "MTP drafts: the MTP block in 4 bits, hot ids from the model's output") |
| 13 | Hot draft ids ranked by the model's own output on code and prose; the current 32K set loses 4.5-5 points of acceptance | measured: held-out tokens inside the 32K set 88.1 -> 94.2 %, drafts taken +1.9-2.0 points (code 70.2 -> 72.1 %, held-out 59.6 -> 61.6 %), +1.1-1.3 % tokens per round at the same draft time; server tok/s within its spread; 24K / 40K no better | small | unchanged (the same tokens, checked) | done (pr-nano-q2, uncommitted: new `hot_vocab.inc` from tests/nano/hot_out.py; same README section). Left: more generated text (+1.2 coverage points per doubling), prompt ids in the hot set (+0.8 points) |
| 14 | Copy drafts from the OpenAI `prediction` field, for edits when the client sends the file | large, edits only | small | unchanged | done (pr-nano-l14, uncommitted: the prediction's tokens go into the slot's copy index after the prompt; -Best, head_screen.cu with one rename, prompt showing the file with line numbers: greedy 188.4 -> 349.7 tok/s (+86 %), sampled 184.0 -> 345.5 (+88 %); file in the prompt as is: greedy 353.0 -> 349.2 (spread), sampled 268.0 -> 285.8 (+7 %); the same text with and without in every case; usage reports accepted/rejected_prediction_tokens; README "Prediction field as a copy source") |
| 15 | Copy rounds through the prompt path when they're long (wide copy windows on rewrites) | rewrites, est. +10-20 % | medium | unchanged | open |
| 16 | Two drafts per round, or a tree: tried before and not kept; a drafted row is cheaper now | open | small to measure | unchanged | open |
| 17 | Drafts by slot count (mtp 0/1/2 per load, then `--mtp-auto`); last measured before the grouped experts | several at once, est. 0-10 % | small | unchanged | open |
| 18 | Speculative sampling: sampled drafts checked against the model's probabilities (prose at T 1 takes only 40-76 % of drafts) | sampled writing, est. +15-30 % | medium | the user's call: drafts no longer guaranteed to leave every token unchanged | open (user decides) |

## Several requests at once (per request: 101 alone, 42 with 8 at once)

| # | Lever | Expected gain | Effort | Quality | Status |
|---|---|---|---|---|---|
| 19 | Sparse w2 at 8 rows (100 GB/s now) | the biggest single cost at 8 at once; est. +10-15 % total | medium | unchanged | open |
| 20 | One cache pool shared by all slots: a long request takes what short ones leave, so more slots fit (16 at once now only queues) | 16 at once above 8's 333 tok/s | large | unchanged | open |
| 21 | Short prompt chunks in decode form (a joining request's ~50-row chunk makes a 105-115 ms round instead of 25-47) | smoother rounds when requests join | medium | unchanged | open |
| 22 | Prompt budget per round while slots write (built; set in -Best at 1,024) | measure the writers against the joiner's first token | small | unchanged | open |

## Reading (4.5-5.7K tok/s; 4K slower than 8K; 128K 4,755)

| # | Lever | Expected gain | Effort | Quality | Status |
|---|---|---|---|---|---|
| 23 | w1's tail end: the activation and quantizer take about 3 of its 8.4 ms (5.33 without them) | est. +3-5 % reading | medium | unchanged | open |
| 24 | Remaining 8-bit products (latent, router) on the 4-bit prompt path or CUTLASS MXFP8 (1.44-1.83x in the lab) | est. +2-4 % | medium | small, KL check | open |
| 25 | FP8 attention for DSA prompts | est. +2-5 % at long context | medium | KL check | open |
| 26 | Indexer at long context: 64K loses 7 % to it, and it grows with the context | 64K+ est. +5 %, 128K more | medium | unchanged | open |
| 27 | Fixed per-chunk costs of short reads (4K 4,479 against 8K 5,659) | 4K est. +15-20 % | medium | unchanged | open |
| 28 | GDP lazy commit: fewer state writes per round, as the Qwen engine does | est. +1-3 % | medium | unchanged | open |
| 29 | Quantizer codes written by the kernel that produces the rows (prompt_a8) | est. +1-2 % | small | unchanged | done (pr-nano-l29, uncommitted: the stream reads write the A4 rows of GDP in, DSA in, dense and shared w1 (bf16 rows skipped where nothing else reads them), the latent combine latent up's int8 group rows; 72 of 112 A4 passes and all 28 int8 passes per 8K chunk gone, ceiling of the passes 1.5 % of the chunk; reads in one process A B B A: 8K 5,489 -> 5,621 (+2.4 %), 32K 5,290 -> 5,480 (+3.6 %, heat drift: call it +2-3 %); same bits; README "Quantizer codes written by the rows' producers") |

## Context and cache

| # | Lever | Expected gain | Effort | Quality | Status |
|---|---|---|---|---|---|
| 30 | Use the freed 0.9 GiB (the context fit still keeps 1 GiB free) | about +150K tokens of cache in all | small | unchanged | done (pr-nano-q1, uncommitted: reserve 1 GiB -> 0.5 GiB after measuring 211 MiB beyond the arena at most; -Best asks for 262,144 and the 8,192-row chunks are kept up to 131,072: -Best's context 131,072 -> 147,456, +131,072 tokens in all; README "Context") |
| 31 | Qwen-style conversation cache (a shared pool with forks and old versions evicted first) instead of one conversation per slot | agents resume more often across slots: much less re-reading | large | unchanged | open |
| 32 | More snapshots per slot, plus snapshots along long reads (`snap_stride`, the Qwen server's) | new questions on a long document resume instead of re-reading | small | unchanged | done (pr-nano-l32, uncommitted: stride points from each read's start, a fork point where a prompt leaves the cached one, spread thinning; -Best 3 snapshots + stride 8,192. 29K document: a further question reads 9 tokens instead of 4,600 (45 ms instead of 1,043), an edit at 80 % 12,802 instead of 29,186 (2.9 s instead of 5.8); the second question still reads from the last stride point (4,600). Cost: 28.4 MB per snapshot, 0.21 GiB per extra one per slot at 8 slots: context 147,456 -> 143,360 at lever 30's free memory (147,456 when 0.08 GiB more is free); resumed replies equal cold reads; README "Snapshots along long reads") |
| 33 | Longer contexts for one request (with 20: one slot up to the model's own limit) | 256K+ for one agent | with 20 | unchanged | open |

## Kernel placement (lever 7 follow-up)

| # | Lever | Expected gain | Effort | Quality | Status |
|---|---|---|---|---|---|
| 35 | CTA placement under PDL: products capped at k CTAs per SM, L2 prefetch of a product's first weights before its PDL wait, weights evict-first in L2 (lab/mk: -0.5 ms from the cap, -0.05-0.1 from the prefetch) | 1 x 1 -0.17 ms (-1.2 %), 1 x 2 -0.19 ms (-1.5 %), 1 x 4 -0.12 ms (-0.5 %), 8 x 1 within the noise: kept the L2 prefetch and the spread of sparse w2; the caps on the products (+1.2-1.3 %), the persistent 48 x 4 grids (+0.9 %) and evict-first (+2.7 %) were slower | small | unchanged (same bits) | done (pr-nano-mk, uncommitted; README "CTA placement under PDL") |

## Order (2026-12-20)

1. Levers 12 and 13 first: small effort, output unchanged.
2. Then 19 with 4, since they touch the same kernel and help most at 8 at once.
3. Then 1, 2 and 3 together.
4. Then 23 for reading.
5. Lever 31 is the big one for agent use, but it's the most work.
6. Lever 18 is the user's to decide.
