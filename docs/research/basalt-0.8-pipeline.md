# Basalt 0.8.0 against Nibbler: the prompt pipeline as a whole (2026-12-16)

Research note. Read only: nothing was built or run. It covers how a prompt read is cut and scheduled: chunk size and
how it is chosen, scratch buffers, kernels and graphs per chunk, streams, PDL, side branches, the PLE / n-gram lookups,
the KV write, how a long read is split, and why Basalt's time per token falls as the prompt grows. Basalt is read, not
copied: every idea below is in my own words. A number marked **(est.)** is an estimate, not a measurement.

Sources: Basalt 0.8.0 `<basalt>-0.8.0` (`src/models/qwen4exp/prefill/{run,layer,layout,pipeline,inputs,ple,
qsa,gdn}.cpp`, `state.hpp`, `run.hpp`, `serve/{prompt_read,prompt,loans,slots,serve}.cpp`,
`include/basalt/prefill/chunk_plan.hpp`, `load/resident_plan.cpp`, `cli/options.cpp`), Basalt's engine log of today's runs
on this machine (`%USERPROFILE%\.cache\basalt\468b30e6d35948a0\engine.log`), git `v0.7.1..v0.8.0`. Nibbler:
`src/engine/{core.cpp,core.h,batch.cpp,README.md}`, `src/kern/{ple,hc,qsa}/README.md`, `src/kern/ple/ple.cu`,
`lab/memory/README.md`, `docs/design/00-architecture.md`, the Nibbler-App benchmark (`src/server/Benchmark.cpp`).
Kernel-level comparisons are in the sibling notes `basalt-0.8-{survey,attention,experts,gdn,hc-dense}.md`; this note
does not repeat them and only points to them.

## 0. Main findings

1. **The gap is per-token kernel work, not pipeline structure.** From Basalt's own log (section 1): 4,202 tokens in
   669-863 ms, 33,378 in 4,085-4,354 ms, 133,135 in 18,305-19,581 ms. That is a fixed cost of roughly 0.2-0.3 s per
   read plus ~117 us per token (4K to 32K) and ~143 us per token (32K to 128K). Nibbler: ~692 / 5,356 / 22,852 ms,
   i.e. a small fixed cost plus ~160 and ~175 us per token. Basalt's time per token "falls" with length only because
   its fixed cost per read is large and gets spread out; its per-token cost is ~30-45 us lower at every length.
2. **Nibbler's pipeline is already leaner than Basalt's.** Basalt's prompt path launches eagerly (no CUDA graph), uses
   no PDL in prefill, allocates and frees its 1.2-2.8 GiB prompt buffers per read, gathers the PLE rows on host
   threads, and makes all decoding slots wait while a prompt is read (0.8.0 sets the read to exclusive). Nibbler has one
   pre-built graph per chunk bucket, PDL in every kernel, preallocated scratch and interleaving. None of these Basalt
   habits is worth copying.
3. **The pipeline-level changes that are exact give about +3-4 % at 32K / 128K and +6-7 % at 4K (est.)**, ranked in
   section 4: a 16,384-row bucket (5 -> 3 chunks for the app's 33,378-token prompt, 17 -> 9 for 133,135), no separate
   3-token tail piece after the snapshot point (it costs a whole 64-row K8 chunk, ~30-40 ms per read), and the PLE
   n-gram gather (about 13 ms of serial GPU page walks per 8,192-row chunk) moved onto a graph branch beside layer 0.
   For reads beside decoding slots, big chunks cut into 1- or 2-layer parts would add ~+5 % reading speed (est.)
   with a shorter writer gap than today.
4. **The rest of the gap (~20 %) sits in kernel arithmetic**: GDN in closed form on tensor cores, BF16 residual inside
   a chunk, union prompt attention, W4A4 experts (sibling notes). Each changes bits against decode or costs quality;
   that decision is the orchestrator's, not a pipeline fix.

## 1. What both engines do on this machine (measured, from logs and READMEs)

The app's reading tests send one user message with a fresh mark (`cache_prompt: false`), so no cache hit:
"4K" = 4,202 tokens, "32K" = 33,378, "128K" = 133,135 (Basalt's log prints these counts).

| Read | Basalt 0.8.0 (server log, three runs) | Basalt chunks (from its log's buffer sizes) | Nibbler (2026-12-10, app) | Nibbler chunks today |
| --- | --- | --- | --- | --- |
| 4,202 | 669 / 735 / 863 ms (6,277 / 5,716 / 4,868 tok/s) | 1 x 4,352, own buffer 1.22 GiB malloc'd for the read | 692 ms (6,070) | 1 x 4,198 (8,192 bucket) + a 3-token tail piece (64-row bucket) |
| 33,378 | 4,182 / 4,085 / 4,354 ms (7,982 / 8,171 / 7,667) | 3 x 11,264, 2.02 GiB | 5,356 ms (6,232) | 4 x 8,192 + 606, + tail piece = 6 graphs |
| 133,135 | 18,560 / 18,305 / 19,581 ms (7,173 / 7,273 / 6,799) | 9 x 14,848, 2.43 GiB | 22,852 ms (5,826) | 16 x 8,192 + 2,059, + tail piece = 18 graphs |

Two-point fits (estimates from these numbers): Basalt ~117 us/token from 4K to 32K and ~143 from 32K to 128K, with an
intercept of ~0.2-0.3 s; Nibbler ~160 and ~175 us/token with an intercept near 0.03-0.05 s. The attention note reaches
the same picture (112 / 142 against 160 / 175).

Why Basalt has a large fixed cost per read (from its code; each item's size is not measured): a `cudaMalloc` of the
read's own buffers sized for its chunk and a `cudaFree` after the read (`serve/prompt_read.cpp`, "a read's own memory
goes back" so the elastic KV can price its ceiling); the first chunk's PLE rows gathered by host threads from the
table (`prefill/ple.cpp`, `inputs.cpp`: only later chunks are gathered ahead); a cuBLAS warm-up for the PLE products at
any row count it has not seen (`prefill/run.cpp`); a host synchronisation and drafter K/V write after every chunk
(`serve/prompt_read.cpp`, `on_chunk`); eager launches of every kernel. Nibbler has none of these: its 4K read is ~20 %
faster than Basalt's median.

## 2. How Basalt's prompt path is built (own words)

- **Chunk choice.** A part is cut into the fewest equal chunks of at most the cap, each rounded up to 256 tokens
  (`include/basalt/prefill/chunk_plan.hpp`). The cap on one GPU that holds all experts is 16,384
  (`load/resident_plan.cpp`: beyond that the loan and refill cost more than they save). Basalt's start log here:
  "prompt chunk auto: 16384 tokens". So 33,378 tokens run as 3 equal chunks of 11,264, not as 16,384 + 16,384 + 610.
- **Buffers.** One region holds the GDN set, the attention set, the MoE set and the hyper-connection temporaries,
  sized by the largest, because they are never live at once (`prefill/layout.cpp`, "the attention half and the MoE
  half share their buffers"). Beside it: the four streams (allocated FP32-sized, used as BF16 inside a chunk), the
  mixed rows in FP32 + BF16 + FP16, the int8 activation plane, the PLE rows, the expert ring. About 150 KB per row
  plus ~0.5 GiB fixed: 2.82 GiB at 16,384 rows. Allocated per read when the card has room ("keeps its buffers in
  2.82 GiB of memory of its own and lends no cache slot"); otherwise borrowed from expert-cache slots and refilled
  after the read (which our one-copy rule forbids and which we do not need).
- **Per layer.** Two halves, each: the hc read (norm, row scales, inject logits, the quantized image of the normed
  rows), the down product, the up product fused with the mix, then the half's block (GDN, QSA or MoE), then the hc
  write fused with the next half's read when nothing else touches the streams; the MoE combine is left to that next
  read. Everything over the whole chunk at once (no sub-chunks), one stream, plain launches.
- **PLE / n-gram.** Host threads (up to 8, 2,048 tokens each) hash the n-grams and read the 16 rows per token from the
  table into a pinned double buffer, one chunk ahead; the first chunk's rows are read beside layer 0. The upload goes on
  a copy stream after layer 0 started; layer 1 waits for an event. The PLE block then runs over the whole chunk with the
  key and value products as GEMMs in sub-batches carved from the idle scratch region.
- **KV write.** Per QSA layer the K/V rows leave the projection as BF16, are normed and rotated in place, appended to the
  pages (int8 here) by one kernel; the index keys are appended for the whole chunk in three launches.
- **Streams and PDL.** One compute stream; side streams only for copies (expert ring, PLE upload, KV staging) and the
  CPU expert share. No CUDA graph and no PDL in the prompt path (PDL exists in Basalt's decode windows and in two GEMM
  libraries). The 0.8.0 changelog's PDL items ("the combine as a programmatic dependent of the experts' last kernel",
  "layer 1's PLE projections on a side branch") are decode-window changes.
- **Interleaving.** None. In 0.8.0 a read always owns the card ("the slots wait for it"); short parts (an assistant
  header, a new turn) go through decode windows instead.
- **Warm-up.** Two internal prompts (cap + 1 and cap / 2 + 257 tokens) at start, because its eager path loads modules
  and picks cuBLAS algorithms lazily. Nibbler captures its graphs at start and does not need this.

## 3. Nibbler's prompt path, where it differs

- Chunks of up to 8,192 rows, greedy (cap, then the rest), buckets 64 / 256 / 1,024 / 4,096 / 8,192; one captured graph
  per bucket (K8 form for reads >= 4,096 tokens, NVFP4 below), `nrows` dynamic, padded rows skipped. Between chunks the
  host fills the mapped control block, launches the next graph and spins on a done word.
- ~32,000 graph nodes per 8,192-row chunk (README "pr-chunk"), most of them from the hc chunk read (4 kernels per
  256-row sub-chunk, 128 per read, 81 reads), the QSA tiles (2 kernels per 256-row tile) and the PLE mix (2 kernels per
  32-row sub-chunk: 512 for an 8,192-row chunk).
- Scratch ~1.55 GiB at 8,192 rows, every buffer separate except `cple_K` aliasing `cproj`.
- PLE at the end of layer 0, inline: `gather_rows` (one CTA per row, waits on the previous kernel through PDL), the key
  and value products, then `mix_rows`. The table is host-mapped; lab/memory measured random rows at ~100 ns each, nearly
  serial (9-10 M rows/s whatever the batch), so 8,192 x 16 rows = ~13 ms per chunk on the critical path.
- Snapshot points (A17) cut the read into pieces. For the app's single-message prompt the first `<|im_end|>` gives a
  point ~3 tokens before the end, so the read is [0, P-4) and then a 3-token piece. With `prompt_k8` every piece of a
  read >= 4,096 tokens must take the chunk path (K8 bits), so the 3 tokens run a full 64-row K8 chunk graph:
  38.9 ms for 16 tokens in the 2026-12-08 table, ~30-40 ms today (est.).
- Interleaving: beside decoding slots a read takes 4,096-row chunks in 10 sub-graphs of 4 layers (~90-110 ms each).

## 4. Ranked changes for Nibbler (pipeline)

Base for the percentages: 692 / 5,356 / 22,852 ms for the app's three reads. F = the fixed cost of one chunk graph.
Nibbler's own 4,096 -> 8,192 step gives F ~50 ms (32K: 8 -> 4 chunks saved ~200 ms) and ~38 ms (128K: 32 -> 16 chunks
saved ~600 ms); I use 40-50 ms.

### 4.1 A 16,384-row chunk bucket for reads that run alone

- **What.** Add 16,384 to `kChunkBuckets`, `CoreOptions::prompt_chunk` 16,384 for whole-chunk reads; part graphs stay
  at <= 4,096 rows (or see 4.4). Optionally cut a piece into equal chunks as Basalt does (same count, better tile fill
  in the last chunk; a minor point).
- **Why faster.** One weight pass and one set of per-layer serial tails per 16K rows instead of per 8K. 33,374-token
  piece: 5 -> 3 chunks; 133,131: 17 -> 9; pieces of 8,193-16,384 tokens (common first agent turns): 2 -> 1.
- **Gain (est.).** 4K: 0. 32K: 2F = 80-100 ms, **+1.5-1.9 %**. 128K: 8F = 320-400 ms, **+1.4-1.8 %**. A 12K read: F of
  ~1.9 s, +2-2.5 %. Basalt found nothing to gain above 16,384 with experts resident, which matches the shrinking F/C.
- **Exact.** Yes: chunk size changes no bit (A1; the `prompt identity long` pattern covers it).
- **Decode / multi-request / memory.** Decode untouched; interleaved reads unchanged (parts stay <= 4,096 rows).
  Scratch +1.5 GiB (or ~+0.4 GiB with 4.5); graph nodes of that bucket ~60K, capture time ~+0.4 s (est.); the mapped
  control block grows with `kMaxChunk` (ids, PLE rows). Score mode can stay at 8,192. TDR: no kernel comes near 2 s
  (the largest prompt kernels at 16K rows are ~20-30 ms, est.).
- **Effort.** Low. Already in the survey's top 10 (#4); listed here for the chunk arithmetic of the app's counts.

### 4.2 No separate tail piece after a snapshot point: take the snapshot inside the chunk

- **What.** When a snapshot point p lies inside the piece being read, read through it in one job and capture the
  state at p from inside the chunk graph instead of ending a piece there. What a cache entry holds (README): the 30 GDN
  states, TAIL, the PLE ring, the DFlash ring, pos and prev ids. The PLE ring, the DFlash ring and the KV pages are
  positional and stay valid for p after the read goes on (rows past p are overwritten before they are read, the same
  rule the rings already use for rejected drafts; the DFlash ring needs `ring_end` = p). Only three things must be
  taken at p during the chunk: each GDN layer's state S after row p (`gdn::chunk` stores a copy when its scan passes
  the row; 30 x 3 MB), each GDN layer's conv history at p (the three pre-conv qkv rows before p, from `cproj` before the
  next layer overwrites it), and QSA's TAIL at p. A `snap_row` in `ChunkControl` (-1: none) and a staging area; after
  the chunk the cache copies the staging into its entry.
- **Why faster.** The app's every reading test (and every fresh request with one long message) today pays a whole
  64-row K8 chunk for ~3 tokens; first agent turns with a system prompt pay a piece boundary at the system prompt's end
  too (README: agent/01 turn 1 took 229 ms instead of 152 "because the read runs in three pieces").
- **Gain (est.).** Saves ~30-40 ms per read: 4K **+4.5-6 %**, 32K +0.6-0.75 %, 128K +0.15 %. More on short and
  medium first turns.
- **Exact.** Yes: by A1/F4 the state at p does not depend on where chunks end, so the captured state equals the state
  of a read cut at p. The existing cache identity tests (`forward_tests cache`, `cache k8`) prove it once the new path
  is used.
- **Decode / multi-request / memory.** None on decode. ~100 MB of staging (est.). Snapshot semantics unchanged.
- **Effort.** Medium (a store in the GDN chunk kernel, the conv rows, TAIL, the cache plumbing, a test that the
  mid-chunk snapshot is bit-identical to the piece-cut one).
- **Cheaper alternatives, not recommended.** Moving the point to the read's end changes which later requests hit the
  cache (a thinking template's generation header differs from the history's). Basalt reads such short parts through
  decode windows; with `prompt_k8` that would mix forms inside one read.

### 4.3 The PLE gather (and maybe its products) on a graph branch beside layer 0

- **What.** In `record_chunk`, after the control copy, fork a branch (capture: event record, side stream waits, event
  join before `mix_rows`) that runs the n-gram gather for the whole chunk; layer 0 runs on the main stream meanwhile. The
  gather depends only on the ids. Use a small persistent grid (a few dozen CTAs, several rows in flight per warp)
  instead of one CTA per row: the page walks are serial anyway (lab/memory: 9-10 M rows/s whatever the batch), and 8,192
  waiting CTAs would take CTA slots from layer 0's kernels. Give the branch's kernel low priority if needed (kernel node
  priority attribute). The key and value products could also go on the branch: layer 0 is a GDN layer whose scan leaves
  16 SMs idle. Measure before keeping them there.
- **Variant.** Basalt's way: host threads hash and copy the 16 x 128 B rows of the next chunk into a pinned staging
  buffer during the current chunk (the first chunk's beside layer 0); the GPU then converts E4M3 to BF16 from contiguous
  memory. That takes the page walks off the GPU entirely. More code (a worker thread, double buffers), same gain.
- **Why faster.** ~13 ms per 8,192-row chunk (131,072 random rows x ~100 ns) leave the critical path; layer 0 takes
  ~33 ms per 8,192 rows, enough to hide it.
- **Gain (est.).** Gather alone ~1.6 us/token: **+1.0 %** at 4K, 32K and 128K (7 / 53 / 213 ms); up to ~+1.5 % if the
  products hide too.
- **Exact.** Yes (same inputs, same kernel arithmetic, different place in the graph).
- **Decode / multi-request / memory.** Windows could use the same branch (a 32-row gather is 55 us of a round, est.
  +0.1-0.3 %), but the join drops one PDL edge per round; measure first. No memory.
- **Effort.** Low to medium (graph fork/join in capture; a persistent-grid variant of `gather_rows`).

### 4.4 Reads beside decoding slots: big chunks cut into 1- or 2-layer parts

- **What.** Today a read beside decoders takes 4,096-row chunks in 10 parts of 4 layers. Instead read 8,192- or
  16,384-row chunks in parts of 2 or 1 layers: `record_chunk(rows, l0, l1)` already takes layer ranges; capture part
  graphs for the big buckets (20 or 40 parts) and let the scheduler pick the part granularity by bucket.
- **Why faster.** The reader pays F once per 16K rows instead of per 4K: F/4,096 - F/16,384 = ~7-9 us/token. One layer
  of a 16,384-row chunk takes ~50-90 ms (est., ~66 ms on average at ~160 us/token), less than today's 90-110 ms parts.
- **Gain (est.).** Reading speed while others decode **+4.5-5.5 %**; the writers' longest gap shorter. No effect on the
  app's single-request reading tests.
- **Exact.** Yes (parts are cuts of the same node sequence; the bits do not depend on chunk size).
- **Memory.** Part graphs double the 16K bucket's graph memory (unmeasured; graph nodes, not scratch). Scratch is the
  same as 4.1.
- **Effort.** Medium.

### 4.5 Scratch aliasing (makes 4.1 cheap in memory)

- **What.** Basalt's idea in our terms: buffers whose lifetimes do not overlap share one region. Candidates, per row:
  `cproj` (49.4 KB f32, live from the attention half's products to its block) with the MoE prompt scratch (~48 KB, live
  in the MLP half), except `moe_ps.xh`, which the NVFP4 q / k products read in the attention half; `cple_e` / `cple_V`
  (12 KB, layer 0's PLE only) in the idle MoE region; `cX` (8 KB f32) only for the tap rows the DFlash ring needs
  (the last 2,048 positions), not for every row; `emb_x` (4 KB, image rows) only when a request has images.
- **Gain.** No speed by itself; ~40-70 KB per row (est.; lifetimes must be checked kernel by kernel): a 16,384-row
  bucket for ~+0.4 GiB instead of +1.5 GiB, which the auto-sized KV pool keeps.
- **Exact.** Yes. **Effort.** Low to medium (a lifetime table and a layout test that no two live buffers overlap, as
  Basalt checks its aliasing at layout time).

### 4.6 BF16 product outputs into `cproj` (GDN qkv / z, QSA q / k / v / index key)

- Covered in detail by `basalt-0.8-gdn.md` (GDN part). From the pipeline view: ~1.8 MB per token less DRAM traffic
  (GDN 1.47 MB, QSA ~0.37 MB, est.), **+1.5-2.5 %** at every length (est.), and `cproj` halves (helps 4.1 / 4.5).
  Not bit-identical to today; prompt = decode is kept only if windows round the same way, so it needs the gate.

### 4.7 Smaller items (measure in nsys before doing them)

- **PLE mix sub-chunks.** 512 small serial kernels per 8,192-row chunk because the slot ring has 41 rows. A prompt-only
  ring of ~1,033 rows (33 MB) makes it 16 kernels, then the last 41 positions go to the slot's ring. The README says a
  ring size changes only the number of sub-chunks, not bits. ~2-5 ms per chunk, **+0.2-0.4 %** (est.).
- **The host gap between chunks.** Fill, launch and spin are serial; double-buffered control blocks would let chunk k+1
  launch before chunk k ends. Probably < 0.3 % at 1.3 s per chunk; check the gap in nsys first.
- **Node count of the hc chunk read** (~10,000 nodes per 8,192-row chunk). The README tried 512-row sub-chunks with no
  gain, so the gaps are probably hidden by PDL; nsys tells whether the inter-node idle time is worth a look. Basalt runs
  whole-chunk hc kernels, but with BF16 streams (`basalt-0.8-hc-dense.md`).
- **A wavefront over (row block, layer)** to overlap the latency-bound GDN scan with other blocks' tensor work. Legal
  (a block at layer l needs only its own rows at l - 1 and the earlier blocks' state and KV at l), exact, but complex,
  and the scan barely gained from more SMs (pr-gdn +0.5 %). Speculative, **+0-3 %** (est.); not before 4.1-4.4.

### 4.8 Sum

Exact pipeline items 4.1 + 4.2 + 4.3 + 4.7 (mix ring), est.: 4K ~+6-7 % (~6,450 tok/s), 32K ~+3.5-4.5 % (~6,470),
128K ~+3 % (~6,000). With 4.6 (gate): another +1.5-2.5 %. Basalt's medians: ~5,700 / ~8,000 / ~7,170. So the pipeline
closes perhaps a fifth of the 32K gap; the rest needs the kernel items below.

## 5. Where the rest of the gap is (other notes; listed for the ledger)

| Lever | Basalt | Nibbler today | Est. gain | Bits / quality | Note |
| --- | --- | --- | --- | --- | --- |
| GDN closed form per 16 tokens on tensor cores | yes | exact serial scan, ~16-19 us/token | +7-9 % | breaks scan = decode unless decode adopts a chunk-aligned form; gate | basalt-0.8-gdn.md |
| Union prompt attention | yes | per-row `prompt_sel` | +6-9 % at 32K | summation order per tile; not decode-identical | basalt-0.8-attention.md |
| BF16 streams inside a chunk | yes | f32 R | +5-8 % | 80 BF16 roundings of R; gate | basalt-0.8-hc-dense.md |
| W4A4 routed experts | yes | W4A8 / A16 | large | fails the gate (M-A) | basalt-0.8-experts.md |
| Combine folded into the next hc read | yes | SharedDnT writes y, hc prep reads it | +1-2 % | exact if the order is kept | survey #6 |

## 6. What not to copy

- Per-read `cudaMalloc` / `cudaFree` of the prompt buffers (part of Basalt's 0.2-0.3 s fixed cost; Nibbler's
  preallocated scratch is right).
- Lending expert-cache slots to the prompt path and refilling them after (memory rule; refill cost).
- Exclusive reads that stop every decoding slot for the whole read (a 128K read: ~18 s of stall in Basalt).
- Eager launches, host synchronisations between chunks, lazy cuBLAS warm-ups, warm-up prompts at start.

## 7. Measurements to do first

1. nsys of today's master on the app's 33,378-token prompt: per-stage time, the tail piece, the PLE gather, the
   gaps between chunk graphs and between hc nodes (the newest per-stage profile predates dense_a8, moe_a8 and K8).
2. `forward_tests prompt speed 12288 33374 133131` with an 8,192 and a 16,384 bucket, A B B A in one session.
3. The tail piece alone: the time of a 3-token 64-row K8 chunk (`prompt small` with prompt_k8 on).
4. The gather on a branch: chunk time with and without, at 8,192 rows.
