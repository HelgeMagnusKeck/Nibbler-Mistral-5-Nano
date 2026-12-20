# Basalt 0.7.1 -> 0.8.0: what changed for prompt reading, and what it means for Nibbler

Survey of 2026-12-16 (read only: no build, no GPU program). Sources: Basalt 0.8.0 tree `<basalt>-0.8.0`
(tag v0.8.0, bb70ebecd), 0.7.1 tree `<basalt>-0.7.1` (tag v0.7.1, 7f065b409), the git history between
them (`git -C <basalt> log v0.7.1..v0.8.0`: 1,251 commits, 358 in `src/models/qwen4exp` and
`src/kernels`), the changelogs 0.7.2 / 0.7.3 / 0.8.0, Basalt's model and precision pages for Qwen4-35B-A3B, Basalt's
engine log of today's runs on this machine (`%USERPROFILE%\.cache\basalt\468b30e6d35948a0\engine.log`), and the
community runs in `docs/community/runs/qwen4-35b-a3b/`. Ideas are described in our own words; no Basalt code is
reproduced. Basalt's design as of 0.7.x is already written up in `docs/spec/12-basalt-prefill-cache.md`; this file
does not repeat it and only points to it where needed.

Basalt credits two other Apache-2.0 engines for its fastest prefill kernels: NInfer (the union prompt attention, the
split-D fallback, the TMA expert batch, the fused hc read) and Infernix (the chunked GDN). Worth knowing if we ever
want a second reference, but the same rule applies: read, never copy.

## 0. Bottom line

1. **No single 0.8.0 change explains Basalt's +15-27 % at long prompts.** For our configuration (NVFP4 experts,
   int8 dense, FP8 hyper-connections, int8 KV) the 0.7.1 -> 0.8.0 diff that touches the prompt path is a set of
   small kernel changes (+1 to +5 % each where Basalt measured at all, mostly on an RTX 5090) plus two attention
   tuning rules. The routed-expert and GDN prompt code did not change apart from one producer-copy change.
   The 0.7.1 baseline (2026-12-08) was also taken under other settings (64 slots, an earlier GPU share), so part
   of the gap may not be code. **Attribution is open**: the cheap way to settle it is to build v0.7.2 and v0.7.3
   (both tags are in `<basalt>`) and run the same reading test A B B A (orchestrator's decision: it
   means running another engine on the GPU).
2. **What makes Basalt faster than Nibbler at 32K is mostly older design, not 0.8.0.** 0.7.1 already had it, and
   0.7.1 was only about 3 % ahead of Nibbler at 32K (6,421 vs 6,232). The parts where Nibbler differs, largest
   first (rough guesses, marked in section 4): W4A4 routed experts (closed to us by the quality gate); the
   residual streams stored as BF16 inside a prompt chunk (Nibbler keeps f32); the GDN recurrence in closed form
   per 16 tokens on tensor cores (Nibbler runs a serial f32 scan); the prompt attention sharing K/V loads between
   8 neighbouring queries (Nibbler loads per row); 16,384-row chunks (Nibbler: 8,192).
3. Our gap at 32K is about 38 us per token (Nibbler 6,232 tok/s = 160 us/token; Basalt 8,176 = 122 us/token).
   The four precision-neutral or gate-passable items in section 5 (1, 2, 4, 5) together plausibly cover 15-30 us
   of it (guess). The BF16 residual (item 3) is the largest single remaining lever, but it lowers precision.
4. Decode and multi-request: nothing in 0.8.0 is big for us. Nibbler is already well ahead in writing speed on
   this machine (232-257 vs Basalt 0.8.0's 166.7 tok/s on one new-code request). Two cheap checks are worth doing
   (lookup statistics while the drafter is skipped; the compact-GPU bulk copies), see section 3.

## 1. How Basalt ran here, and the numbers

What the engine log of 2026-12-16 says about the run that produced the user's numbers:

- Pack: the 2026-12-06 pack built with 0.7.0's converter: NVFP4 experts from RadixArk's checkpoint, `dense_i8 only`
  (1,355 MiB of int8 projections), `hc_fp8`, DFlash 2, Q8_0 head (no `head_i8`). So the prompt path runs the dense
  projections W8A8 int8, the hyper-connection products W8A8 FP8 (E4M3 activations per token), the routed experts
  W4A4 (`prompt experts on the fused flat NVFP4 kernels`, which for the 2048 x 512 shape take the TMA batch), and
  int8 KV.
- `prompt chunk auto: 16384 tokens`. Basalt cuts a read into the fewest equal chunks of at most 16,384 (spec 12,
  2.2), so a 33K read is three chunks of about 11K.
- Every expert is resident (10,240 slots, 16.9 GiB) and a second, page-locked copy (15 GiB) backs the 1,710 slots
  the prompt path borrows for its 2.82 GiB of buffers (not allowed for us: one copy of every weight).
- Warm-up: two internal prompts (16,385 and 8,449 tokens) at start.

Reads on this machine, tok/s (engine log, "prompt N tokens ... read in"):

| Prompt | Basalt 0.8.0 (3 sessions) | Basalt 0.7.1 (2026-12-08) | Nibbler (2026-12-10) |
| --- | --- | --- | --- |
| 4,200 | 6,277 / 5,716 / 4,868 | 5,845 | 6,070 |
| 33,380 | 7,982 / 8,171 / 7,667 | 6,421 | 6,232 |
| 133,135 | 7,173 / 7,273 / 6,799 | 6,243 | 5,826 |

Basalt's 4K read swings by 25 % between sessions, and its 4K is not faster than 0.7.1's. Nibbler still leads at 4K.

Community runs on GB10 (DGX Spark: same GPU class as ours, 48 SMs, sm_121), three different boxes and submitters,
`--kv int8`, prefill 16K / 64K tok/s: commit 57edf19 (2026-12-05, inside 0.7.1) 4,355 / 4,444; 0.7.2
(c696074, 2026-12-09, submitted by HyacinthLo, who also wrote 0.7.3's unified-memory placement fix) 6,966 / 6,961;
0.7.3 (fc721de) 6,399 / 6,103. No 0.8.0 run yet. The boxes differ, so this says little about which version changed
what. It does show that 7K on this GPU class was already reachable with 0.7.2.

## 2. Ranked: 0.7.1 -> 0.8.0 changes that can touch Qwen4 prompt reading

Order: expected effect on OUR configuration and machine, largest first. "Exact" = same formats and same bits,
or at least the same formats with only the summation order changed (said so where that is the case). "Ours" =
does it apply to Basalt's run on this machine.

| # | Change (in our words) | Commit / PR, version | Basalt's measured gain | Ours? | Precision | Nibbler |
| --- | --- | --- | --- | --- | --- | --- |
| P1 | Prompt attention: the cap on a tile's union (8 neighbouring queries walk the union of their selected 4-cell blocks once) raised from 1,280 to 2,048 blocks. About 15 % of tiles at 16K passed the old cap and fell back to one CTA per query (split-D). | 8180429ad (Giveen), 0.7.2 | split-D cost 24 ms of a 435 ms 16K read (5090), so up to ~5 % at 16K | yes (int8 KV takes the union path) | same formats; a fallback tile sums in another order | No union kernel (per-row `prompt_sel`); see 4.4 |
| P2 | Prompt attention: tiles whose last query reads more than 32,768 cells go straight to split-D, before their union is built. Deep unions are wide, and a call with few union tiles leaves the GPU idle. | 0288421e1 (#2421, xyehya), 0.8.0 | not stated; reads up to 32K unchanged | yes, 128K reads | summation order changes for deep tiles | n/a without P1 |
| P3 | NVFP4 expert TMA batch: the producer copies each token's activation codes as whole 32-byte sectors (a lane pair per sector, 16 tokens per instruction) instead of four half-used sectors per lane. Half the L2 sector requests for the activation tiles. | 624a31491 (yehya), 0.7.2 | not stated | yes (Qwen4 widths take the TMA batch) | exact (same bytes, same places) | pattern check for our MoE loader (5.10) |
| P4 | Hyper-connection down product (FP8 GEMM, 256 output rows, K 8,192) on 64 x 128 tiles with two CTAs per SM; plus a proxy fence between a stage's shared reads and its TMA refill (a race fix). | e33b9c73e (#1721, xyehya), 0.7.2 | not stated | yes (hc_fp8 pack) | exact (fence: bits of race-free runs unchanged) | our hc is W8A16 BF16 mma, sub-chunks of 256 rows (4.2) |
| P5 | Int8 GEMM epilogue takes its scales from shared memory and stores 16-byte runs. | 8f6f00c6f (#1722, xyehya), 0.7.2 | not stated | yes (all dense projections) | exact | check our K8 epilogue (5.10) |
| P6 | hc up product + mix (`gr_up_mix_q`, both 8-bit forms): tile staged so a lane owns 4 adjacent columns, every residual/norm/scale/mixed access 8 or 16 bytes instead of 4; it was fetching each 32-byte sector twice. | 84264884a (Jesus Gulfo), 0.8.0 | 246.7 -> 213.6 us per call at 8,192 rows (2 calls per layer: ~0.2 us/token, ~0.2 %) | yes | exact | check our hc up epilogue (5.10) |
| P7 | Prefill "thin" BF16 GEMM (router, alpha/beta class shapes): 64 x 64 block tile, 32 x 32 per warp. | 81c623d40, 0.7.2 | +1.3 % at pp32768 (5090) | yes | exact | small BF16 shapes: check |
| P8 | Q8 GEMM 128 x 128 kernel: weight fragments in adjacent registers (no MOV per MMA). | 2ba7a3e6b, 0.7.2 | not stated | no (our pack has no Q8_0 dense) | exact | idea only |
| P9 | Partitioned top-k at every depth: candidate lists merged 16 per CTA in as many levels as needed, so reads past 262K cells no longer fall to a one-CTA select. | 589c40658, 0.7.2 | 5060 Ti, 520K read: 6,768 -> 7,262 tok/s; unchanged below 250K | no (our reads <= 133K) | exact (same ids) | our exact two-pass bound/pick is different; only for > 256K |
| P10 | Route snapshot off on drivers that batch submissions (Windows, WSL2): a per-layer device-to-host readback of routing counts cost ~32 ms each on WDDM; and the route-skip decision probes an event instead of synchronising. | a1887298b, 70ae16d5b (chuSS), 0.7.2 | 5060 Ti / Windows: 6,816 -> 5,131 ms for one single-chunk read | only single-chunk reads with experts streamed; not our 32K/128K | exact | n/a (Nibbler has no such readback) - but a reminder: no host readbacks inside a read on WDDM |
| P11 | INT8 KV writers keep each group's scale in the finite half range; the union kernel reads a poisoned group as zero. | 85eb1f151, 399e680a2, 72e85d9c8 (#1999), 0.8.0 | correctness | yes | exact for normal data | our kv8 uses power-of-two exponents: same idea, check the clamp |
| P12 | `--kv nvfp4` prefill: direct-decode split-D and a fused BF16 K/V append; the v3 q4_0 gather through a one-chunk pipeline; the v2 scores slab transposed in shared memory past bank conflicts. | 693b8c0dc (#2605), af804272d, 63b10c087 (#2040, #2047), 0.8.0 | +3.8 % at 16K, +2.1 % at 64K (5090); 12.47 -> 12.09 ms per chunk | no (int8 KV here) | NVFP4 KV lowers precision (+0.004..0.008 KLD) | n/a; the bank-conflict lesson is generic |
| P13 | Q8_0 dense projections on the int8 tensor cores; MXFP8 experts on block-scaled FP8 tensor cores (the 8-bit pack). | 27e02db1b, 29c0cf68e, 0.7.2 | 15.6K -> 17.9K tok/s at pp32768 for the Q8_0 pack (5090) | no (our pack is dense_i8 + NVFP4) | Q8_0: KLD +0.0002 vs FP16 route | we already run int8 dense (K8 + dense_a8) |
| P14 | Prompt reads beside decoding slots go in 8,192-row chunks with the other slots' windows between them; short prompts fold into batched decode windows. | 8cb307526 (#1397), 67bf76a6f, 0.7.2 / 0.7.3 | latency for others, not read speed | only with several requests | exact | done differently (4,096-row parts as sub-graphs; pieces <= 32 tokens through windows, `whole_prompt_max` 256) |
| P15 | Control-vector kernel takes tokens on grid x, so a 65,536-row chunk launches. | 7caf2a0ed, 0.7.3 | enabling | no effect at 16K chunks | exact | n/a |

Things in the changelogs that look like prefill but do not apply to this model on this machine: peer cards and
layer splits (#2746, #2215, #2405, #2404 are DeepSeek), STQ / EXL3 packs, MXFP8 pack, `--kv-pool`, `--gpu-plan`,
cuBLAS static linking.

Reading of the evidence (guess): P1 + P3 + P4 + P5 + P7 are all on paths our 32K read uses, each a few percent on
Basalt's own measurements. Five such changes of 2-5 % compound to 10-25 %, which is the size of Basalt's gain. P2
explains part of the 128K gain. That is consistent, but not proven. Section 0, point 1 says how to prove it.

## 3. Ranked: changes that affect decode and several requests

| # | Change | Commit / PR | Basalt's gain | Applies to our GPU | Precision | Nibbler |
| --- | --- | --- | --- | --- | --- | --- |
| D1 | Prompt lookup keeps its acceptance statistics learning in windows where it skipped the drafter launch. Before, at a 87-93 % skip rate the rate froze. Also the skip test asked for 8 drafts from a window that holds 7, so it never fired. | 79021f4cd, 034b14e48 (#2403), 0.8.0 | copy-heavy traffic 1,099.5 -> 1,376.4 tok/s (5090, +25 %); other tasks unchanged | yes | exact (drafts only) | Nibbler skips the drafter block when lookup offers >= 7 drafts at >= 0.8. **Check** that skipped rounds still update lookup's and DFlash's statistics (rewrite / edit tests) |
| D2 | Narrow NVFP4 expert decode tiles on compact integrated GPUs (integrated and <= 64 SMs, i.e. DGX Spark / N1X): one thread issues a bulk copy of a whole full-K weight slice per stage (mbarrier transaction count, evict-first L2 hint) instead of every lane issuing 16-byte copies. | 04090743e (#2324, aleka07, dajiaohuang), 0.8.0 | not stated | **yes, written for this GPU class** | exact | our decode MoE already streams at 102-104 % of the read ceiling (K3 / TMA). Low value; worth a look only if a profile shows loader issue stalls |
| D3 | Block drafter keeps drafts down to 0.7 of the cumulative-confidence threshold (swept 0.5-1.4). | 1692f0b80, 0.8.0 | conversation 565 -> 577, prose 451 -> 468 tok/s (5090) | yes | exact | our planner is cost-based (E/T per round); probably already better. Low |
| D4 | The MoE combine is a programmatic (PDL) dependent of the experts' last kernel; for 2-token windows the combine moves into the next layer's hc read. | 0d61bea73, 9724cb601, 0.8.0 | -0.7 to -0.8 % per verify round | yes | exact | our rounds are PDL graphs already; check whether combine and next hc read can fuse in windows |
| D5 | Int8 head held as bit planes (high nibble, bits 6-7, bits 0-1 per 128 values); a verify window of <= 8 columns screens every row on its top 6 bits with an exact integer bound and scores exactly only rows that can reach the request's top-k. | 640358202, 0.8.0 | head 314 -> 248 us at T1; -0.9 % per round | yes | exact | same family as our design idea A15/I2 (int16 as two byte planes with an exact second pass). Check head2's state; low-mid |
| D6 | Sliced Q8 MMA decode kernel: two shared-memory stages, the next K group loads during the current MMAs. | 774515b8f, 0.8.0 | kernel time -15..25 % on L2-resident weights; -0.5 % per round | n/a (Q8_0 dense) | exact | generic double-buffering; our window kernels already read at the ceiling |
| D7 | Lazy GDN commit forked after the routed experts so it does not fight the expert tiles for SMs; batch commit's GDN part beside the drafts from 128 persistent blocks. | 5a4f7155e (#2232), 14e0a6c21, 0.7.3 / 0.8.0 | not stated | yes (several requests) | exact | our lazy commit replays kept rows at the start of the next window (a different design). Low |
| D8 | Wide-window hc reads for hc8 / hc_fp8 packs at 16-32 requests; an x2048 BF16 GEMV pair kernel. | f3bd3a866, 56bd3f2cf, 104bfbdee (#2141, #2385, #2387), 0.8.0 | +2.1 % at 16 / 32 requests (MXFP8 pack) | yes | exact | our 9-32-row window kernel is L2-bound; low-mid at 16+ at once |
| D9 | Decode top-k on the cluster kernel at every `--max-context` (it fell to one CTA past ~770K cells). | 416337056, 0.7.2 | +16 % at 200K, +31 % at 500K (5090) | Basalt-internal fix | exact | n/a |
| D10 | Decode always with 16-bit expert activations on the GPU; never 4-bit in decode. | 0.7.3 policy | - | - | - | Nibbler: moe_a8 (H4) in decode too, bit-equal to the prompt path |

## 4. Basalt's prefill design where Nibbler differs (not new in 0.8.0, but it is where the gap is)

Basalt's own pages (`docs/models/qwen4-35b-a3b.md` "Speed", `docs/precision/qwen4-35b-a3b.md`) describe the prompt
path only briefly. The architecture pages (`docs/architecture/*.md`) cover batching and serving, not the prefill
kernels. What follows is from the code (0.8.0) and those pages.

### 4.1 Routed experts W4A4 (closed to us)

Prompt chunks of 1,024+ rows quantise expert inputs (x and h) to NVFP4 and run `mxf4nvf4` products. Basalt's own
cost: KLD 0.0611 vs 0.0537 with 16-bit activations on long conversations, "at about twice the prompt-read speed".
Our gate rejected one-term A4 (KLD ~0.06 against S). This part of Basalt's lead stays.

Basalt's shared FP4 kernel also has a **two-term** activation mode (each row = its FP4 rounding plus the FP4
rounding of the rest, under one token scale). Basalt uses it for Hy4-flash, Gemma 4 and Inkling, not for Qwen4.
On Inkling: one term 0.00407 KLD, two terms 0.00264, q8_1 activations 0.00252, and two terms read about 1.5x as
fast as their MMQ path. Nibbler measured this already (tests/gate README "M-A": `k4x2` passes the gate, KLD
0.0007). The prototype made the routed stage only 1.17-1.22x faster, because our tile loop was instruction-bound,
not mma-bound (src/kern/moe README "A4 prototype"). So the lever is the kernel schedule, not the format (5.5).

### 4.2 Hyper-connections: BF16 residual inside a chunk, FP8 W8A8 products, fused read

- The four residual streams R are held as **BF16 inside a prompt chunk**. They are widened to f32 only at a chunk
  or stage hand-off and around a control vector (`r_narrow` / `r_widen` in `prefill/inputs.cpp`, `layer.cpp`,
  `handoff.cpp`). So every one of the 80 writes inside the chunk rounds R to BF16. The 0.4.0 changelog says it
  for the whole engine: "the residual stream and activations are BF16". **Lowers precision** compared with
  Nibbler's f32 R. Note that the transformers reference keeps hidden states in BF16 too.
- The hc read is one kernel per token with all 4 streams. It does the previous half's write, the row scales,
  the inject logits (a dot product inside the read, no GEMM) and the 8-bit (E4M3, amax/448 per token) image for
  the down product. With the COMB form it also sums the MoE output: 8 picks' BF16 rows times their weights, plus
  the gated shared expert, in shared memory, so the combined block output is never stored.
- Down: FP8 x FP8 GEMM over the whole chunk (P4's tiling). Up: lo is quantised to 8 bits and the up product is
  fused with the mix (`gr_up_mix_f8`), writing the BF16/f16 images of `mixed` the next products need.
- Nibbler (src/kern/hc README "Chunk path"): R f32 (8 MB read + 8 MB written per 256-row sub-chunk), E4M3 weights
  decoded to BF16 against BF16 activations (W8A16). prep / down / up / lo per 256-row sub-chunk, prep DRAM-bound,
  about 20 MB per sub-chunk, a DRAM floor of ~0.3 us per row and read. hc was 41-44.5 us per token at 32K, the
  largest stage. With BF16 R, R's traffic halves (16 of the 20 MB -> 8). Guess: the floor drops ~40 %, 8-12
  us/token.

### 4.3 GDN in closed form per 16 tokens on tensor cores

`src/kernels/cuda/gdn_prompt.cu` (unchanged 0.7.1 -> 0.8.0; adapted from Infernix). Per 16-token chunk and key head
it builds normalised q/k packets, the within-chunk solve (I + L)^-1 diag(beta), the decayed q.k products and the
cumulative decays. A second kernel carries the f32 state across chunks with TF32/BF16 MMAs (prediction K S,
history Q S, residual through the solve, output, decayed state update). Spec 12 fact 7: about 2 % of a read on
Basalt's cost table. Nibbler (src/kern/gdn README): token-serial f32 scan, bit-identical to decode, 16.5 us per
token at 32K (int22 profile), 32 of 48 SMs. Rejected by design (A16/F4: "breaks F4"; "would not save arithmetic,
only moves it onto tensor cores"). The arithmetic is the same, but the serial dependency chain is 16x shorter and
it runs on tensor cores: that is where the time goes. **Lowers precision slightly** (spec 02 4.4: chunk-64 f32
9.5e-7 vs 7.0e-7 recurrent, against f64). It also breaks prompt == decode bits for GDN state. Nibbler already
gave that up for prompt_k8 (src/engine README "prompt_k8"), keyed per request.

### 4.4 Prompt attention: union tiles

Eight adjacent queries share one CTA per KV head. The CTA builds the ascending union of their selected blocks with
a membership byte per cell (a bit per query), stages each block's K and V once (int8 KV decoded to FP16 once per
tile), and runs a warp per query with every MMA column a query head. Tiles past the cap (2,048 blocks, P1) or deeper
than 32,768 cells (P2) take split-D: one CTA per (query, KV head), with the head dimension split across warps
(close to Nibbler's per-row `prompt_sel`).

Nibbler (src/kern/qsa README "Missing"): every selecting row loads its own 2,051 cells, 17.4 GB per layer at 32K,
L2-bound at ~78 % of peak. `prompt_sel` was 24.2 us/token at 32K (int22). Nibbler measured the overlap: distinct
groups of 8 neighbouring rows = 2.41-2.89 of one row's 512 at 28K-125K, so a union tile loads ~2.8-3.3x fewer
bytes. Nibbler's earlier conclusion ("not worth its complexity on this GPU") was for a chunk-synchronous V-ring
design meant to keep each row's bits. Basalt's design simply walks the union in position order with masks: simpler,
and its bits depend on the tile. If tiles are aligned to absolute positions (pos / 8), a row's bits stay
independent of how the prompt is cut into chunks. With union staging, kv8's decode cost is paid once per tile
instead of once per row. That is the reason kv8 did not help `prompt_sel` (it turned issue-bound), and the reason
it may help here.

### 4.5 Smaller items

- Chunk 16,384 rows (Nibbler 8,192). Nibbler's own data: 4,096 -> 8,192 gave +3.3 % at 32K and +2.4 % at 128K.
  The README says a 16,384 bucket was "too tight for the 32 GiB share"; the share is 64 GiB now.
- Block scoring on BF16 tensor cores, or a two-pass scorer with a proven bound, then a partitioned radix select.
  Nibbler already has its own exact two-pass (f16 tensor-core bound + pick). No gap to speak of.
- Basalt keeps a second copy of the experts to lend memory to the prompt path. We do not and will not.

## 5. Top 10 for Nibbler, with expected value

Gains are guesses unless stated: per-token costs from Nibbler's int22 32K profile (before dense_a8 / moe_a8 /
K8, so they overstate today's dense and MoE shares) against today's ~160 us/token at 32K. Every item must still be
measured A B B A on this machine.

| # | Item | Basalt source | Expected gain (guess) | Precision | Nibbler status |
| --- | --- | --- | --- | --- | --- |
| 1 | **Union prompt attention**: 8 position-aligned rows per CTA, union of their selected groups in position order, K/V staged once, a warp per row; per-row fallback above a cap. Measure the depth rule on our 48 SMs (Basalt's 32K cut-off is a 5090 measurement; our overlap data suggest unions still pay deeper). | 4.4, P1, P2 | `prompt_sel` 24 -> ~10 us/token at 32K: **+6-9 % at 32K**, +3-8 % at 128K depending on the depth rule | same formats (BF16 or int8 KV, f32 sums); summation order per tile, so not decode-identical | not done (overlap measured; a harder design judged not worth it) |
| 2 | **Chunked GDN on tensor cores** (16-token closed form, state f32 between chunks) | 4.3 | scan 16.5 -> 3-5 us/token: **+7-9 % at every length** | slightly lower (TF32/BF16 MMA); breaks scan == decode bits; needs the gate and a design decision on A16/F4 | rejected by design so far |
| 3 | **BF16 residual streams inside a chunk** (f32 at chunk borders) | 4.2 | hc DRAM floor -40 %: **+5-8 %** | lower: 80 BF16 roundings of R per chunk (the BF16 reference model does the same); needs the gate. Emulate first (round R to BF16 at each write in score mode) | not done (R f32) |
| 4 | **16,384-row chunk bucket** (no part graphs for it, as for 8,192) | 4.5 | **+1-3 %** at 32K and 128K; costs ~1.5 GiB scratch | exact (chunks are size-independent) | not tried (share was 32 GiB then) |
| 5 | **Routed experts: warp-specialised persistent TMA schedule** (a producer warp feeding consumer warps over an mbarrier ring, the producer running into the next tile; activation copies as whole 32-byte sectors). Apply to H4 or to two-term A4 (`k4x2`, gate passed, no weight transcode). | P3, 4.1 | stage 1.40x -> ~1.6x of A16 (the "stored" simulation's bound): **+3-4 %** | H4: exact as today. k4x2: a new form that passed the gate | partly (an mbarrier ring was tried and was slower; warp specialisation not tried) |
| 6 | **Fuse the MoE combine into the next hc read's prep** (8 picks + gated shared summed per element, in today's order) | 4.2 COMB, D4 | saves the y write + read and a kernel: ~2 us/token, **+1-2 %** | exact if the per-element order is kept | not done (SharedDnT writes y; prep reads it) |
| 7 | **FP8 activations for the hc products** (E4M3 per token, W8A8) with 64 x 128 tiles at 2 CTAs/SM | P4, 4.2 | small until item 3 removes the DRAM bound; then **+1-3 %** | lower (Basalt: E4M3 hc ~ +0.002 KLD vs int8 blocks); gate | not done (W8A16) |
| 8 | **kv8 in serving**, combined with item 1 | 4.4 | prompt: ~0 alone, **+1-2 %** with union tiles; decode at 10K-100K: attention -30-40 % (our own kernel numbers) | passed the gate (KLD 0.0004) | built, gated, not in `kStageServe` |
| 9 | **Memory-access hygiene pass** on our hottest prompt kernels, using Basalt's findings as a checklist: half-used 32-byte sectors in loaders (P3), 4-byte vs 16-byte epilogue stores (P5, P6), extra MOVs from fragment register placement (P8), shared-memory bank conflicts in score slabs (P12) | P3, P5, P6, P8, P12 | each **0.5-1.5 %**; ncu tells which apply | exact | some done (hc L2 prefetch and evict hints, prompt_sel halves) |
| 10 | **Lookup statistics while the drafter is skipped** (writing speed on rewrite/edit, not reading) | D1 | Basalt +25 % on copy-heavy traffic (its bug); ours may already be right: **0 or large**, a 10-minute check | exact | check `lookup.cpp` and the round planner |

What stays closed: W4A4 experts (gate), NVFP4 hyper-connections (gate), a second copy of the experts (memory rule).

Rough ledger at 32K (guesses): items 1, 2, 4, 5, 6 (exact or gate-passed) about 25-35 us/token of the 38 us gap.
Item 3 another 8-12 us, if the gate allows it. Ahead of all of this, the first step should be a fresh nsys
per-stage profile of today's master (the int22 profile predates dense_a8, moe_a8 and K8 prompt tiles), so these
numbers can be re-ranked.

## 6. Open questions

- Which 0.7.2-0.8.0 commits gave Basalt its gain on this machine? Build v0.7.2 and v0.7.3 and run the same three
  reads in one session (the orchestrator's call: it runs another engine on the GPU; `competing-engines` skill).
- Does Basalt's 32K depth cut-off for union tiles (P2) hold on 48 SMs? Our own overlap measurements suggest
  unions pay deeper here. Settle it in a lab program before choosing the rule for item 1.
- Quality of items 2, 3 and 7 on our gate: emulate each in score mode first (round R to BF16 at every write; a
  chunked-GDN reference in f32 with TF32 rounding), as was done for M-A and the 8-bit emulations.
