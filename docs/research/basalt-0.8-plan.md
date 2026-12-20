# Closing the long-prompt gap to Basalt 0.8.0: the plan

The ranked plan built from the six read-only reports of 2026-12-16 (`basalt-0.8-{survey,experts,attention,hc-dense,
gdn,pipeline}.md`). Every gain here is an estimate from those reports. Nothing below has been measured yet.

## What the reports agree on

- **Basalt 0.8.0 has no single new trick.** Its GDN prompt code is byte-identical to 0.7.1, and its hyper-connection,
  dense and expert code is the same design with small kernel tweaks. Its pipeline is plainer than Nibbler's: no CUDA
  graph and no PDL on the prompt path, plus 0.2-0.3 s of fixed cost per read.
- **The gap is per-token kernel work, the same at every length.** From Basalt's engine log of today's runs and
  Nibbler's 2026-12-10 numbers:
  - Basalt: ~117 us/token from 4K to 32K, ~143 from 32K to 128K, plus its fixed cost.
  - Nibbler: ~160 and ~175, with almost no fixed cost.
  - At 4K Nibbler is already level or ahead (692 ms against Basalt's 669-863 ms).
- **Where Nibbler's 160 us/token at 32K go** (2026-12-09 profile plus estimates; to be re-measured):
  hyper-connections ~40, GDN ~47, routed experts ~36, dense ~30, prompt attention ~24.

## Reference: Nibbler 0.3.0 reading, 2026-12-16

Every change below is measured against this. The setup:

- **Server:** installed nibbler.exe 0.3.0 (ea1bacb), RadixArk checkpoint, own W4 file, ctx 196608, 8 slots,
  PROMPT_K8 on, GPU share 48 GiB.
- **Requests:** the app's three code prompts, with the app's own request body (cache_prompt false).
- **Timing:** from the server's own timings.
- **Raw data:** `nibbler-read-0.3.0-20261216.json`.

| Read | Cool (runs 1 and 4) | Warm (run 3, back to back) | us/token cool / warm |
|---|---|---|---|
| 4,202 tokens | 6,007 / 6,117 tok/s | 5,583 | 163-167 / 179 |
| 33,378 tokens | 6,259 / 6,283 tok/s | 5,633 | 159-160 / 178 |
| 133,135 tokens | 5,858 / 5,864 tok/s | 5,437 | 171 / 184 |

**Heat costs 7-10 %.** After about 15 s near 78 °C the GPU drops from ~2,280 to ~2,070 MHz and from ~76 to ~59 W, so
back-to-back reads get slower. Basalt's own log shows the same pattern: 669 / 735 / 863 ms at 4K. Compare engines and
builds only cool, or only in the same order (A B B A).

The cool numbers match 2026-12-10's (6,070 / 6,232 / 5,826).

### Step-1 builds, the user's app runs (one run each, 2026-12-16)

| Build | Contents | 4K | 32K | 128K |
|---|---|---|---|---|
| readgap4 | 16K chunks (`--prompt-chunk 16384`), PLE gather beside layer 0, dead end of layer 39, snapshot inside the chunk (no 3-token tail piece) | 6,557 (+7.2 %) | 6,602 (+5.1 %) | 6,085 (+3.8 %) |

`forward_tests cache k8` on readgap4 passed: 59 checks.

- **readgap5** adds the rebuilt kv8 `prompt_sel` (`prompt_sel8_kernel`, bit-identical to the old kv8 kernel:
  `kern_qsa_tests prompt` PASS, 0 bits off).
  - Kernel time per layer at 32K context, cold, one run each: BF16 14.10 ms, old kv8 13.76 ms, new kv8 11.84 ms.
  - The user's verdict with kv8 on: reading much better, writing partly slower, a good build.
  - So kv8 became an option, off by default: `--kv8`, settings.json `"kv8": true`, and the app's Tuning switch
    "8-bit conversation cache".
- **Item 4 measured and dropped (2026-12-16).** The producer-warp kernel for routed experts (moe_a8 H4; 1-D bulk
  copies or cp.async rows on an mbarrier ring; 8 variants, worktree agent-a373dca6511ba9c00, `lab/moe_tma`) is
  bit-identical in every variant but slower than today's at N = 4,096:
  - today 3,074 us;
  - best variant (8 compute warps, K 128 x 4, cp.async rows) 4,160 us (0.74x);
  - the bulk-row variants 0.39-0.61x.

  This is the third producer-warp design for this kernel to measure slower; not merged.
- **Item 7 measured and dropped (2026-12-16).** The TMA-fed int8 group tiles (worktree agent-ad225aadf53f54623,
  `lab/k8tma`) are bit-identical on every shape but slower: the chunk's D2 product mix runs 0.78x today's at
  4,096 rows (111 -> 143 ms) and 0.77x at 16,384, between 0.52x (q+k+v in one launch) and 0.90x (shared down). The
  per-mma rescale has no exact cheaper form, so the TMA feed alone does not pay. Not merged.
- **readgap7** adds the GDN q/k conv once per key head and the PLE prompt ring (`kern_gdn_tests check` PASS 4,062,
  `forward_tests prompt identity short long` PASS 57).
- **readgap8** adds bigger chunks in thinner parts while others decode: 16,384 rows x 1 layer, 8,192 x 2 beyond 64K
  positions (`forward_tests parallel identity` PASS 22). Interleave test with 8,192 rows: 1,453 ms (new layout)
  against 1,471 ms (old); the writers' gaps stay the same.
- **readgap6** has both options as flags (`--prompt-chunk 16384`, `--kv8`), both off by default.

### Profile of readgap8, 2026-12-16 (nsys, three 32K reads)

Setup: `forward_tests prompt speed 32768`, serving set, 8K chunks, BF16 KV.

- **Exclusive time per stage:** each moment of the GPU timeline is counted once, for the earliest-started running
  kernel. A PDL successor launched early only waits; overlapped streams count for the earlier kernel.
- **Script:** `excl.py` in the session scratchpad.
- **The per-kernel sums overcount:** they add up to 151 % of the wall time, because of PDL waits and overlap.

| Stage | us/token | share |
|---|---|---|
| hyper-connections (prep 15.1, up 15.0, down 9.5, lo 1.7) | 41.2 | 25.7 % |
| dense K8 products (tile kernel 37.3, quantisers) | 38.9 | 24.3 % |
| routed + shared experts (expert_kernel 29.0) | 30.2 | 18.8 % |
| attention (prompt_sel 22.3) | 26.0 | 16.2 % |
| GDN scan (its out_proj overlapped and counted here) | 20.8 | 13.0 % |
| PLE (gather 2.0, mix 1.0) | 3.0 | 1.9 % |
| total (wall) | 160.3 | |

**GPU idle across the three reads: 15 ms of 15,758 (0.1 %).** The host gap between chunks is not worth work,
so pipeline item 7's "host gap" is dropped. The hyper-connections and the dense products are half the time, which
makes step 2's H1/H2 the largest lever left.

## Step 0: measure (needs the GPU, so Basalt stopped)

0. Done: the reference above.
1. Take an nsys profile of today's master on the app's 33,378-token prompt, per stage. The 2026-12-09 profile predates
   dense_a8, moe_a8 and K8.
2. Run Nibbler against Basalt 0.8.0 at 4K, 32K and 128K, A B B A in one session.
3. Optionally, take an nsys trace of one Basalt 32K read, to see where its ~117 us/token go.

Rank the steps below again from what these show.

## Step 1: exact or already gate-passed (no decision needed)

| # | Change | Est. gain | Source |
|---|---|---|---|
| 1 | Prompt attention: rebuild the kv8 `prompt_sel` kernel (same math, about 107 → 65 instructions per cell), then serve kv8. Later, let 8 rows share K/V loads | 32K +7-8 %, 128K +8-9 %; decode faster at long context; twice the context fits | attention R1, survey 1 and 8 |
| 2 | Drop the 3-token tail piece after the snapshot point: capture GDN state, conv history and QSA TAIL inside the chunk | 4K +4.5-6 %, 32K +0.7 % | pipeline 2 |
| 3 | 16,384-row chunk bucket for reads that run alone, with scratch aliasing so it costs ~0.4 GiB instead of 1.5 | 32K/128K +1.5-1.9 % | pipeline 1 and 5 |
| 4 | Routed experts on a producer-warp/TMA schedule (lab kernel first; two cp.async rings were slower), with the gate-passed two-term FP4 form (k4x2) | +3-6 % | experts, survey 5 |
| 5 | PLE n-gram gather on a graph branch beside layer 0 | ~+1 % | pipeline 3 |
| 6 | MoE combine folded into the next hc read | +1-2 % | hc-dense H4, survey 6 |
| 7 | Dense int8 tile kernel rebuilt (TMA producer, ldmatrix, 64x64 warp tiles; lab first) | +2-5 % (guess) | hc-dense D2 |

Together that is perhaps +15-25 % at 32K, roughly 7,000-7,500 tok/s. The estimates overlap.

Kept as they are: decode, multi-request rounds, memory (no second weight copy), quality. Item 1 needs a check of the
0.5 % short-context decode loss seen with kv8 before.

## Step 2: changes to prompt numerics (the user's decision, then the gate)

These make a prompt read no longer bit-identical to decoding the same tokens. That breaks design rules F4/A16 for
prompt chunks, and some identity tests become tolerance tests. The reference itself splits the same way: chunked form
for prompts, recurrent form for single tokens. Room in the gate: the K8 prompt form scores forced dNLL -0.0045 and
KLD 0.024 today, against the serving form's +0.0004 and 0.047.

| # | Change | Est. gain | Source |
|---|---|---|---|
| A | BF16 residual streams and block outputs inside a prompt chunk, f32 at chunk borders (the reference's own dtype) | +5-8 % | hc-dense H1, survey 3 |
| B | hc down/up on block-scaled 8-bit mma using the stored E4M3 weights as they are | +4-6 % on top of A | hc-dense H2 |
| C | GDN in chunked form, 16 tokens at a time on tensor cores, with FP16 operands and the packets kept on-chip | +3-7 % | gdn R1, survey 2 |
| D | in_proj writes m and z as 16-bit rows (decode too) | +1-2 % | gdn R2, pipeline 6 |
| E | Dense activation groups of 64/128 (emulate with NIBBLER_GATE_DFAKE first) | +2-4 % | hc-dense D1 |

With step 1, the reports estimate this reaches about Basalt's 8,000 tok/s at 32K.

### Step 2 results (2026-12-16)

Gate runs with `NIBBLER_SCORE_FORM=prompt`, serving stage set. Against S (today's serving form) every change in the
K8 prompt form shows mean KLD about 0.012: any perturbation upstream re-rolls the int8 rounding of every later
activation, so "per change against S" measures the K8 form's own noise, not the change (S against a second S run: 0
exactly, the gate is deterministic). The meaningful numbers are against F, next to S's own:

| | forced KLD < 2048 (95 % bound, cum. <= 0.02) | forced dNLL | free dNLL output (95 %) | reads, A B B A |
|---|---|---|---|---|
| S (step 1, readgap10 options off) | 0.0185 (0.0221) | -0.0230 | | |
| A, H1 BF16 streams (`--prompt-r16`) | 0.0172 (0.0200) | -0.0196 | -0.0046 (+0.0051) | +4.9-5.2 % (gdnc on both: 32K 6,982 -> 7,327) |
| C, R1 GDN chunked form (`--prompt-gdnc`) | 0.0157 (0.0181) | -0.0173 | -0.0079 (+0.0005) | +3.6-5.1 % (R16 on both: 32K 7,068 -> 7,340) |
| A + C together | 0.0170 (0.0200) | -0.0217 | -0.0078 (+0.0010) | 32K about 7,330 (0.3.0: 6,283) |
| C with the state as hi + lo (`NIBBLER_GDNC_SPLIT=1`) | 0.0159 (0.0187) | -0.0164 | | not measured: no quality need |
| B, H2 hc down/up on 8-bit mma (`--prompt-hc8`) | | | | dropped unmerged: kernel no faster (4,096 rows: 1,965 -> 1,945 us with f32 R, 1,549 -> 1,595 with BF16 R; two terms slower), hc output moved 8-11 % RMS |
| D, R2 m/z as f16 (`--prompt-mz16`) | 0.0166 (0.0195) | -0.0177 | -0.0015 (+0.0048) | no gain: 32K 6,886 vs 6,955 (R16 on both), 128K equal; removed (378de7b) |
| E, D1 dense groups of 64 | | | | closed: failed the gate on 2026-12-09 |

- The noise floor of "against S": C with hi + lo against C with one f16 half (a pure precision gain) shows KLD 0.0120
  and dNLL +0.0009 (95 % bound +0.0039), the same size as every candidate. So A, C and D were judged against F (the
  cumulative bounds) and by speed; all three pass against F, closer to it than S itself.
- Kept as options, off by default: A (`--prompt-r16`) and C (`--prompt-gdnc`), in the app's "Model and memory" rows.
- C runs only in the K8 chunks since 8f82fa4 (reads of `prompt_k8_min` = 4,096 tokens and more), as A does: short
  reads keep the windows' bits, so the speed test's short prompts (64-row chunks) write exactly as before (the K8
  lesson: other prompt numerics cost the drafter 4.5 % of its tokens per round). `cache k8` with A + C: 59/59.
- Short reads on K8 (`NIBBLER_PROMPT_K8_MIN=1024`, with A + C, A B B A): 1K 208.6 -> 190.7 ms, 2K 321.8 -> 288.9,
  3K 489.2 -> 439.9 (-9 to -10 %). Not changed: the threshold exists for the writing speed after such reads; it would
  need the user's speed test (writing after short reads) A B B A first.
- Profile of the 32K read with 8K chunks, kv8, A and C (forward_tests prompt speed 32768, exclusive time): 141 us per
  token (step 1: 160): dense K8 products 38.2, routed experts 28.4, prompt_sel8 18.8, hc 34.8 (up 14.0, prep 9.8,
  down 9.3, lo 1.7), GDN chunked scan 11.4. Next: prompt_sel8 to its byte bound (attention report R1 a-d, exact).
- prompt_sel8 v2 (2026-12-16, attention report R1 a, b, d; exact): 8 warps per CTA, 2 CTAs per SM (16 warps), QK
  chains split by k-steps between warp pairs (accumulators handed over in shared memory), the first half one chunk
  ahead, 4 pieces in flight per warp, cells looked up per 4 three chunks ahead, exponents shared per CTA; 128
  registers. Bit-identical to old and v1 (kern_qsa_tests prompt, every case, 0 rows differ) but slower: kernel alone
  per layer at 32K 9,189 (v1) -> 11,052 us, at 128K 12,140 -> 16,368 (old: 11,354 / 15,750). Not merged (worktree
  agent-a5be4bf6a963a14f5). More warps did not hide v1's latency; the hand-off and the idle first-half warps during
  the softmax cost more. The format-changing decode (R1 c) was not tried.
- kv8 and writing: `forward_tests speed` (position 490) run first shows kv8 = BF16 (32-row round 28.43 vs 28.30-28.92
  ms); the profile gives kv8's attend +6.6 us per layer at 32 rows (~0.2 % of a round). Earlier "+16 %" runs were the
  4th-6th decode run in a row: heat.

### Step 3 (2026-12-16, branch pr-readgap2, four parallel agents)

| Change | Kernel alone | Gate (prompt form) | Kept |
|---|---|---|---|
| k4x2 routed experts in K8 chunks (`--prompt-k4x2`; experts report change 1) | routed stage -23 % at 8K rows, -24.5 % at 16K; profile at 32K 29.7 -> 20.2 us/token | passes; moves towards F: forced KLD < 2048 0.0185 (0.0221) -> 0.0115 (0.0144), with R16 + GDNC 0.0108 (0.0131) | option, off by default |
| A16 prompt attention (`--prompt-a16`; attention R2, kv8 only) | `prompt_sel8` 0.85x at 32K, 0.94x at 128K | passes (all-position KLD 0.0244 -> 0.0236) | option, off by default |
| H3 hc in 512-row sub-chunks / simpler down for R16 | every variant slower or equal (512 rows overflow L2: 4,029-4,529 vs 3,338 us per 8K read) | | no (tests kept) |
| D3 MXFP8 dense prompt products | not built | fails: KLD 0.0249 (0.0289), p99 0.254 > 0.2; E4M3 activations alone fail | no |

Both kept options together (readgap16; serving set + kv8 + R16 + GDNC, 16K chunks, `forward_tests prompt speed`,
means of A B B A and B A A B): 4K 7,153 -> 7,653 tok/s (+7 %), 32K 6,896 -> 7,491 (+8.6 %), 128K (one run each, A B
B A) 6,795 -> 7,056 (+3.8 %). Identity and cache tests fail the same checks with and without them: K8 reads with
R16/GDNC are not the windows' bits (by design), and with `prompt_k8_min` 0 GDNC makes a cache hit differ from a
fresh read (16-token GDN chunks are counted from the read's start).

## Still closed

- W4A4 routed experts (KLD 0.059) and NVFP4 hyper-connections (+0.0176): both failed the gate.
- A second copy of any weight: the memory rule.
