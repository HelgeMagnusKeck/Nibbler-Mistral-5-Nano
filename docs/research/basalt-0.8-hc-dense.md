# Basalt 0.8.0 against Nibbler: hyper-connections and dense projections in the prompt path

Research note (2026-12-16, read-only; nothing built or run). Question: how does Basalt 0.8.0 compute the
hyper-connection (hc) read and the dense projections while it reads a prompt, how does that differ from Nibbler's K8
chunk graphs, and which changes would close the 32K reading gap (Basalt 8,176 tok/s, Nibbler 6,232: 122 against 160 us
per token) without costing decode speed, multi-request speed, quality or the one-copy rule.

Sources read: Basalt 0.8.0 `src/models/qwen4exp/prefill/layer.cpp`, `kernels_body_hc.inc`, `kernels_body_entry.inc`,
`gdn.cpp`, `qsa.cpp`, `shared_expert.cpp`, `gemm.cu`; `src/kernels/cuda/fp8_gemm.cu`;
`include/basalt/kernels/fp8_tma/{common,fp8_gemm}.cuh`; `src/prefill/i8_gemm.cu`, `include/basalt/prefill/i8_gemm.hpp`;
`load/resident_plan.cpp`; git log v0.7.1..v0.8.0 of these files; the 0.8.0 changelog. Nibbler: `src/kern/hc` (README,
chunk.cu, hc.h), `src/kern/prod` (README, k8.cu, k8_core.cuh, tile_core.cuh), `src/engine/README.md`, spec 01 (4.8,
4.10), spec 10, spec 12, `lab/mma/README.md`, the competing-engines notes on the Basalt pack.
All Basalt descriptions below are in my own words; no code is copied. Estimates are marked **(estimate)**.

## 1. Short answer

1. Basalt's prompt-path hc is **not** where 0.8.0 got faster: the hc and dense prefill code is the same design as
   0.7.1 (the only hc prefill changes between the tags: wider 8-byte accesses in the up-and-mix kernel, smaller down
   tiles at two CTAs per SM, a proxy fence). Basalt 0.7.1 read 32K at 6,421 tok/s with this same hc path, so most of
   0.8.0's +27 % comes from elsewhere (experts, attention: other agents' areas).
2. Still, Nibbler's hc costs about **40 us per token** of its 160 (nsys 32K read, 2026-12-09: 41.0; the chunk kernels
   are unchanged since). Two things Basalt does would cut it hard on this machine, and neither needs a second weight
   copy:
   - **BF16 streams inside a prompt chunk** (Basalt; also the PyTorch reference's own dtype). Nibbler keeps R in f32,
     so R alone is 64 of the ~80 KB of DRAM traffic per row and read. BF16 R (and BF16 block outputs y) brings the
     floor from ~80 to ~44 KB per row and read, and Nibbler's chunk path is DRAM-bound today (127 us per 256 rows
     against a ~75 us floor).
   - **8-bit tensor cores for down and up, no weight decode.** Nibbler's E4M3 hc weights (E4M3 codes + one
     power-of-two exponent byte per 32 consecutive values along K) are exactly the MXFP8 operand format of
     `mma.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32...ue8m0` (ue8m0 byte = exponent byte + 112). With E4M3
     activations (one power-of-two scale per 32 values) the products run at the 8-bit rate (2x f16, lab/mma) with no
     decode instructions at all; today down is issue-bound on the f16 decode (README: 64 of ~200 instructions per 32
     mma are decode).
3. Dense projections: Basalt uses int8 x int8 with **one activation scale per token** (the D1 form that narrowly failed
   Nibbler's gate) in a TMA-fed 128 x 256 tile kernel with whole-K int32 accumulation. Nibbler's D2 form (scale per
   32 values) pays 4 conversions + 4 FMAs per mma for its per-group rescale and runs at ~0.8x its own D1 tiles. The
   gains here are smaller and less certain than in hc.

Ranked changes (details in section 4):

| # | Change | Est. gain at 32K, us/token (of 160) | Numerics | Decode / memory | Effort |
|---|---|---|---|---|---|
| H1 | BF16 streams R and BF16 block outputs y in the K8 chunk graphs | -8 to -13 **(estimate)** | changes the prompt form; R in BF16 is the reference's dtype | decode untouched; scratch -160 MB | medium |
| H2 | down and up on block-scaled MXFP8 mma, E4M3 activations per 32, weights as stored | -6 to -10 on top of H1 **(estimate)**; 2-term variant -3 to -5 | changes the prompt form (2-term: about BF16 activation precision) | decode untouched; no new weights | medium-high |
| D1 | int8 dense tiles: activation groups of 64 or 128 instead of 32 | -3 to -6 **(estimate)** | between D2 and D1: gate decides | none | low |
| D2 | int8 dense tile kernel rebuilt (TMA producer, 128B swizzle, 64 x 64 warp tiles, ldmatrix, segmented launches) | -3 to -8 **(guess)** | exact, same values as today | none | high |
| D3 | MXFP8 dense prompt copy in place of the K8 copy | -5 to -8 **(estimate)** | activation precision drops (E4M3): emulate first | replaces K8 in the same bytes | medium |
| H3 | larger sub-chunks and a simpler down/lo once the prompt form need not equal the windows | -1 to -3 **(estimate)** | none beyond H2 | none | medium |
| H4 | MoE combine folded into the next hc read (Basalt does this) | -2 to -4 **(estimate)** | exact if the sum order is kept | none | medium (MoE area) |

H1 + H2 together: hc from ~40 to ~20 us per token **(estimate)**, i.e. 160 -> ~140 us/token, ~7,100 tok/s at 32K.
With D1 or D3 another ~5 us: ~7,400. The rest of the gap to 8,176 is outside this area.

## 2. How Basalt 0.8.0 reads the hyper-connections in a prompt chunk

The pack on this machine (`Qwen4-35B-A3B-NVFP4-DFlash2.basalt`, built with `--dense-i8` and `--hc-fp8`) holds the hc
down and up matrices as E4M3 codes with one BF16 scale per row (`hc_fp8`), so `layer.cpp` takes the FP8 branch. A
chunk is up to 16,384 tokens on one GPU (`resident_plan.cpp`); every kernel below runs once over the whole chunk.

Per half-layer (attention/GDN half, MoE half) four kernels:

1. **The read kernel** (one CTA of 1,024 threads per token, 256 threads per stream, 8 adjacent values per thread). It
   first applies the pending write of the previous half: the block output (BF16) times 2 sigmoid(inject logit / 4) is
   added to each stream and the result is rounded to BF16 and stored back (R lives in BF16 inside the chunk). For the
   MoE half's write it does not read a stored block output at all: it sums the eight routed experts' BF16 rows with
   their router weights plus the gated shared-expert row itself (per element, in the order the separate combine kernel
   would, rounded to BF16), so the combined row never goes to memory. Then, from the values still in registers: the
   sum of squares per stream, the norm scale, the normed values (scale applied *before* rounding), the four injection
   logits as dot products with the BF16 inject rows (no product kernel for inject), and the normed row as E4M3 codes
   with **one f32 scale per token** (largest magnitude / 448). Output: R' (BF16, in place), 8 KB of codes per token,
   the four row scales, the four logits.
2. **Down product** (a TMA-fed GEMM taken from NInfer): one producer warp streams 128-byte-swizzled tiles of the
   activation codes and the weight codes into a 2-stage ring guarded by mbarriers; 4 consumer warps; tile 64 tokens x
   128 weight rows x 128 K per stage; two CTAs per SM; neighbouring CTAs take the two 128-row halves of the same token
   tile so the second finds the activations in L2. The instruction is the block-scaled 8-bit form with both scales set
   to 1 (a 5090 tuning; on this GPU every 8-bit spelling issues at the same rate, lab/mma). Whole-K f32 accumulation,
   then token scale x row scale; output f32 [T][256].
3. **silu + quantize** (a warp per token): silu(z / 4), rounded to E4M3 with one scale per token.
4. **Up product with the mix fused** (128 tokens x 32 hidden columns x all 4 streams per CTA = 128 weight rows; K =
   256 in four 64-value stages, 3-stage cp.async ring; 8 warps of 32 tokens x 16 columns x 4 streams; plain E4M3 mma
   k32; two CTAs per SM). The epilogue turns each accumulator into a gate (sum x token scale x row scale), reads the
   four BF16 stream values and norm weights of its columns (0.8.0: weight rows staged in an order that gives a lane 4
   adjacent columns, so every access is one 8-byte run: 246.7 -> 213.6 us per call at 8,192 rows on their 5090),
   recomputes the normed value, forms the mean of sigmoid(gate) x normed value, and writes only the 16-bit images the
   next block needs (BF16 and/or F16; f32 only at DFlash tap layers). R' is not written here.

The write of a half and the read of the next half are one kernel (step 1), except before layer 1's PLE block and the
stage's last half.

**DRAM bytes per token and read (my byte model):** read kernel ~44 KB (R 16 in + 16 out, block output 4, codes 8),
down ~9 KB (codes 8 in, f32 lo 1 out), silu ~1.3 KB, up ~24 KB (codes, R 16 again from DRAM, mixed 8): **~78 KB**,
81 reads: 6.4 MB per token, a floor of ~23 us per token at 272 GB/s plus ~3.5 us of 8-bit tensor work at peak.
**Basalt's hc on this machine is therefore likely 25-35 us per token (estimate; not measured here).**

## 3. Nibbler's K8 chunk graphs, stage by stage against Basalt

| Step | Basalt 0.8.0 (hc_fp8 pack) | Nibbler `read_chunk` (E4M3 weights) |
|---|---|---|
| Streams R in a chunk | BF16, 16 KB per token | f32, 32 KB per row |
| Block output y | BF16 from the projection epilogues; the MoE half's y is never stored (summed in the read kernel) | f32 [rows][2048] from the product epilogues and from `SharedDnT` |
| Fold, norm, inject, operand rounding | 1 kernel per chunk, 1 CTA per token; R' stored by it; normed values rounded to E4M3, one scale per token | `prep` per 256-row sub-chunk, 1 CTA (256 threads) per row; fold in registers (R' stored later by `up`); xg = f16(R'(1 + gain)) with the norm scale applied after the product ("linearity form") |
| Down | TMA GEMM, 8-bit mma at the 8-bit rate, whole K per output, no partials | 48 CTAs per 256 rows (128 W_down rows x 64 rows x 3 K segments x 2 chain parities), cp.async 4 stages, E4M3 decoded to f16 (cvt + multiply), f16 mma k16, z partials (3 MB per sub-chunk) for the exact chain tree of the window kernel |
| silu + rounding | own kernel, E4M3 per token | `lo` kernel: adds the two parities, the z chain with scales, f16(silu(z / 4)) |
| Up + mix | 8-bit mma, mix in the epilogue, R read from DRAM, R' not written | 47 CTAs x 11 warps, W_up fragments decoded into registers once, lo rows staged per 32-row tile; epilogue folds again and stores R' (f32), writes mixed f32/bf16/f16 |
| Kernels per read | 4 per chunk (up to 16K tokens) | 4 per 256 rows: 128 per read at 8,192-row chunks |
| DRAM per row and read | ~78 KB (xg goes through DRAM, R read twice) | ~80 KB (xg, lo, z stay in L2; R read once, written once, but in f32) |
| Measured | not here | 127 us per 256 rows (prep 43, down 31, lo 4.5, up 48) = 0.5 us per row and read, ~40 us per token |

What this says:

- Nibbler's sub-chunk design is the better byte plan (xg, lo and z never touch DRAM; Basalt pays 16 KB per token for
  the codes and 16 KB for reading R twice). Nibbler loses it all again by keeping R in f32: 64 KB of its 80.
- Nibbler's two products run at 47 TFLOPS (down alone) on the f16 rate with a decode in the loop; Basalt's run on the
  8-bit rate with nothing to decode.
- Nibbler's chunk path carries the bit-identity with the decode window kernel (chain trees, parity halves, z
  partials, a fourth kernel). With `prompt_k8` the K8 chunk graphs are no longer bit-identical to windows by the
  user's decision (engine README "prompt_k8"), so that machinery is only needed in the NVFP4 chunk graphs
  (`g_chunk4`, reads under `prompt_k8_min`), not in the K8 ones the reading tests use.

## 4. Changes, ranked

Baseline for all estimates: the 32K read at 160 us per token; hc 40 us per token; dense products on the critical path
~28-32 us per token (my estimate: 2.85 GFLOP of dense products per token at the k8_tests TOPS of each matrix; GDN
out_proj mostly hidden behind the scan). All changes below apply to the K8 chunk graphs only (reads of at least
`prompt_k8_min` = 4,096 tokens): decode, windows, batch rounds, the NVFP4 chunk graphs and the drafter are untouched.

### H1. BF16 streams and BF16 block outputs inside K8 prompt chunks

- **What.** In the K8 chunk graphs keep R as BF16 [rows][8192] and the block outputs y as BF16 [rows][2048]. The fold
  stays an f32 fma per value (R' = R + w y with R and y widened), rounded once to BF16 when stored; xg, the sums of
  squares, inject and the mix use the rounded R' (as Basalt and the reference do). Producers of y write BF16: the K8/A8
  tile epilogues of GDN out_proj and o_proj, and the MoE combine (`SharedDnT`). The PLE mix (layer 0's MoE write) and
  the embed source write BF16 R; the DFlash taps keep reading the f32 `mixed` rows, which the up epilogue still
  computes in f32.
- **Why faster.** DRAM per row and read drops from ~80 KB (R 32 + 32, y 8, mixed 8) to ~44 KB (R 16 + 16, y 4,
  mixed 8). `prep` and `up` are DRAM-bound today (README: prep 31 us without the dirty write-backs of up's R' lines,
  ~43 with them; up 48 us of which ~36 is tensor work), so they shrink nearly with the bytes; `down` carries less
  prefetch traffic. Per 256 rows: ~127 -> ~90 us **(estimate)**: hc ~40 -> ~28 us per token, **-8 to -13 us per
  token**, +5-9 % at 32K. On 48 SMs the gain is from DRAM, not SM count: the chunk path is at ~58 % of its byte floor
  now and the floor itself halves.
- **Numerics.** Changes values of the prompt form only. R in BF16 is the PyTorch model's own dtype (spec 01 4.8; the
  reference adds `hyper_input + injection` in BF16). Spec 01 4.10's "reference dtypes" variant, which rounds R *and*
  every product to BF16, moved the decided positions by 0.004-0.009 nats KL, about what E4M3 hc weights did; R alone
  should be at most that **(guess)**. Single R values reach ~200 after 40 layers, where BF16 steps by 1 (spec 01 4.8):
  the same as the reference. Measure with `NIBBLER_SCORE_FORM=prompt`. Note for the budget: the K8 prompt form now
  scores forced dNLL -0.0045 and mean KLD 0.0238 against serving's +0.0004 / 0.0466 (prod README "Prompt chunks on
  K8"), so the prompt form sits below the serving form today; whether that room may be used is the user's call.
- **Effect on decode / memory.** None on decode (window and M1 kernels keep f32 R). Prompt scratch -128 MB (R at
  8,192 rows) and -32 MB (y). No weight changes.
- **Effort.** Medium: a BF16 variant of `prep` and `up` (template on the stream type), BF16 stores in the product
  epilogues and in `SharedDnT`, the PLE prompt mix, the final mixer's chunk read, engine buffers; a host reference for
  the prompt form; `prompt identity` (K8 chunks against 64-token K8 chunks) keeps working, the NVFP4 chunk graphs keep
  today's kernels. With BF16 R a 512-row sub-chunk takes the L2 room of today's 256 rows (see H3).

### H2. Down and up on block-scaled 8-bit tensor cores, weights as stored

- **What.** In the K8 chunk graphs: `prep` rounds the operand of down to E4M3 with one power-of-two scale per 32
  values (4 lanes of 8 values: two shuffles for the group maximum; `cvt.rn.satfinite.e4m3x2.f32` for the codes) and
  stores 8 KB of codes + 256 scale bytes per row instead of 16 KB of f16. Down runs
  `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0` with the
  W_down codes as operand A exactly as stored (row-major along K) and A's scale = the stored exponent byte + 112 (one
  32-bit word gives four k32 steps of a row; one integer add of 0x70707070 converts four bytes; x <= 22 so no carry),
  B = the activation codes with their per-32 scales. The `lo` step rounds silu(z / 4) the same way (K = 256: 8
  groups), and up runs the same instruction on the stored W_up codes. Per-stream partials keep the linearity form, or
  `prep` applies the norm scale before rounding (Basalt's order; prep has the whole row in registers, one more CTA
  barrier) and down needs one accumulator per output.
- **Why faster.** Every 8-bit spelling issues one mma per 16 clocks per scheduler like f16 k16, at twice the K
  (lab/mma, "8-bit spellings": 215-242 TFLOPS). The weight decode (cvt + multiply per pair, ~64 of ~200 instructions
  per 32 mma in down) disappears, and the shared-memory bytes per product halve on both operands. Down: 31 -> ~12-15 us
  per 256 rows; up's tensor part halves; xg's L2 footprint halves (4 -> 2 MB per 256 rows), which leaves room for the
  prefetch the README says is L2-limited. **-6 to -10 us per token on top of H1 (estimate).** Without H1 the products
  are not what bounds the chunk path (prep and up are DRAM-bound), so H2 alone gains less (-3 to -5, estimate).
- **Numerics.** The weights are bit-for-bit today's E4M3 weights (no new rounding; FP8 hc weights already passed the
  gate for decode). New: the activations of down and up in E4M3 (3 mantissa bits) instead of f16. Basalt does this
  with a coarser scale (one per token); spec 01 4.10 computed Basalt's prompt chain end to end: 0.0048 / 0.0080 nats
  KL at the two decided positions against 0.0024 / 0.0078 for E4M3 weights with unrounded activations, i.e. the
  activation rounding added little at those positions (three positions, not a statistic). Per-32 scales are finer
  than Basalt's.
  - **Safer variant (2-term):** split each operand value into a high E4M3 code and an E4M3 code of the remainder with
    a scale 2^-4 below (both per 32), and run two block-scaled mma per k32 step. That carries ~8 significant bits,
    about BF16 (stage 1's precision for xg), at the tensor cycles of today's f16 products but still without any weight
    decode: -3 to -5 us per token after H1 **(estimate)**, gate risk small.
- **Effect on decode / memory.** None on decode. No second copy: the block-scaled form reads the existing codes and
  exponent bytes. Workspace for xg halves (1-term).
- **Effort.** Medium-high: new down/up (or templated) kernels for the K8 form, quantization in `prep` and `lo`, a host
  reference. The mxf8f6f4 scale-operand lane layout is already established in `lab/mma` (`mma_mxf8_e2m1_e4m3`,
  thread-id/byte-id table). The exact chain trees and parity halves are not needed in this form (see H3).

### D1. int8 dense tiles with activation groups of 64 or 128

- **What.** Today's D2 form gives each 32 activation values a power-of-two scale, so every `mma.m16n8k32.s8` starts
  from zero and is followed by 4 `I2F` + 4 `FFMA` per lane (`k8core::mma_s8g`). With groups of 64 or 128 the int32
  accumulator runs over 2 or 4 mma before one conversion and fma.
- **Why faster.** At one mma per 16 clocks per scheduler the 8 FP32-pipe instructions per mma eat half the issue
  slots; D2 tiles run at 0.80-0.83x the D1 tiles (85-94 vs 106-118 TOPS, prod README "W8A8 groups"). Groups of 128
  should land near D1's rate: dense products ~15-20 % faster, **-3 to -6 us per token (estimate)**.
- **Numerics.** Between D2 (gate KLD 0.0016, passes) and D1 (one scale per row, KLD 0.0054, narrowly failed). Emulate
  first with `NIBBLER_GATE_DFAKE` (the D1/D2 decision was made that way), then `NIBBLER_SCORE_FORM=prompt`. If decode
  windows keep D2 (they are weight-read bound anyway), only the prompt form changes.
- **Effect on decode / memory.** None if only the prompt tiles change; codes and scales are the same size or smaller.
- **Effort.** Low: the quantizer's group constant, the scale layout and the tile's group loop.
- Also small and exact: matrices whose K8 copy now serves only W8A8 products (GDN in_proj, q, k, o_proj under
  prompt_k8; not the shared expert, whose K8 still feeds bf16 mma) could be stored in two's complement, dropping the
  XOR per A-fragment word in the kI8G/kI8A8 loops (-0.5 to -1.5 us per token, guess).

### D2. A Basalt-like int8 GEMM structure for the prompt products

- **What Basalt's int8 prompt GEMM does** (`src/prefill/i8_gemm.cu`, from NInfer): one producer thread issues 2-D TMA
  copies of 128-byte-swizzled tiles (128 K values per stage) for the activations and the weights into a full/empty
  mbarrier ring; consumer warps read fragments with `ldmatrix.x4` from the swizzled tiles, double-buffering the
  fragments of the next k32 step while the current mma run (ping-pong); the big tile is 128 tokens x 256 rows with 8
  consumer warps of 64 x 64 (32 mma per k32 step, 8 ldmatrix per 32 mma, nothing else in the loop); int32 accumulators
  over the whole K, both scales applied once in the epilogue, 16-byte stores through a quad transpose. Up to five
  matrices that share an input run in one launch (segments: attention q, k, v, index q, index k; GDN qkv and z; shared
  gate and up). Partial last waves are filled by split-K or stream-K with exact int32 partials; a raster groups token
  tiles so weights are read once per group from L2.
- **Why it might help Nibbler.** Nibbler's shape 4 is 128 x 128 with 64 x 32 warp tiles (16 mma per k32), A fragments
  by two 8-byte shared loads plus XORs, cp.async issued by every thread. The issue budget is the limit in D2 (above);
  a single-thread TMA producer frees the consumers' load issue, `ldmatrix` cuts fragment loads, 64 x 64 warp tiles
  halve fragment traffic per mma. **-3 to -8 us per token (guess)**, more if combined with D1 (the rescale then stops
  being the bottleneck).
- **Caution from Nibbler's own history:** an mbarrier ring with a producer warp was tried in `tile_core` (routed
  experts) and in the hc down kernel and was slower both times (register limits with a 9th warp, refills in bursts;
  hc README, moe README). Those used cp.async producers, not TMA, and 2 CTAs per SM. Basalt's big tile runs 1 CTA per
  SM with 2 stages of 48 KB. Build a lab kernel first (one question, one number: TOPS of in_proj 12352 x 2048 at
  8,192 rows against today's 86.8 TOPS incl. quantization).
- **Numerics.** Exact (int32 sums or the same group order).
- **Effort.** High.

### D3. MXFP8 dense prompt copy instead of the K8 copy

- **What.** Store the prompt-form copy of the D2 matrices as E4M3 codes with a power-of-two scale per 32 values along K
  (same format as the hc weights) in the bytes the K8 copy now takes behind the NVFP4 codes (needs 1.03 of the 1.44
  free bytes per value); round the activations to E4M3 with a scale per 32 values; run the block-scaled 8-bit mma.
- **Why faster.** Per-32 scales on both sides with zero per-mma overhead (the scales are inside the instruction),
  so D2-like granularity at D1-like (or better) tile rates: **-5 to -8 us per token (estimate)**.
- **Numerics.** Weight error about as today's int8 rows (E4M3 per 32: ~2.5 % relative RMS per matrix for hc, int8
  rows 1.9-2.6 %); activation error larger than D2's int8 groups for typical values (3 mantissa bits) but free of the
  outlier problem that sank D1. Gate risk real: emulate first.
- **Effect on decode / memory.** Replaces the K8 copy in place: no extra memory, the one-copy situation stays what the
  user approved for prompt_k8. Decode untouched.
- **Effort.** Medium (converter at load, quantizer, a tile variant).

### H3. Simpler, fewer kernels once the prompt form is free of the window bits

- With H2 the K8 chunk graphs need neither the 16-chain tree in parity halves nor the z partial machinery; a fixed K
  split (e.g. by stream: 4 segments, which the linearity form needs anyway) keeps every row's bits independent of the
  row count. With H1, 512-row sub-chunks fit L2 as 256 f32 rows do today, halving launches (128 -> 64 per read at
  8,192 rows). **-1 to -3 us per token (estimate).** Not to repeat: 512-row sub-chunks with f32 R (no gain), `lo`
  fused into down by cluster or arrival counter (slower), prep on a second stream (slower) - hc README.

### H4. The MoE combine inside the next hc read (cross-area: MoE)

- Basalt's read kernel sums the routed BF16 rows and the gated shared row per element and folds the result straight
  into R; the combined block output never goes to memory. Nibbler's `SharedDnT` writes y (f32, 8 KB per row) that
  `prep` reads back: 16 KB per row and MoE read, 40 reads: ~640 KB per token, **-2 to -4 us per token (estimate)**,
  less after H1 (y in BF16). The shared expert's down product would then have to store its own row (BF16) instead of
  doing the combine. Exact if the sum order of today's combine is kept.

### Smaller items

- Only one 16-bit image of `mixed` where possible (Basalt writes the BF16 image only where a consumer reads it):
  -4 KB of the ~44 per row and read after H1, ~1 us per token (estimate). The D2 quantizer would read f16 rows
  instead of bf16 rows (more precise, different codes).
- Quantization fused into producers (Basalt writes the int8 planes of out_proj and o_proj from the GDN norm and the
  attention kernel; the SwiGLU of the shared expert writes the down product's plane): measured by Nibbler as 0.3-1 %
  of a read and left out (prod README); still true.

## 5. What does not carry over

- Basalt's block-scaled-with-unit-scales trick: on this GPU every 8-bit spelling has the same rate (lab/mma, 8-bit
  spellings); the reason to use the block-scaled form here is the per-32 scale, not the rate.
- Basalt's whole-chunk hc kernels: they send the E4M3 codes and a second R read through DRAM (~34 KB per token and read
  more than Nibbler's sub-chunk plan with BF16 R). Keep Nibbler's L2 sub-chunks.
- Basalt's per-token activation scales for the dense products (D1): narrowly failed Nibbler's gate; D1/D3 above are
  the measured-then-decide alternatives.
- `hc8` (int8 codes, f16 scale per 32) and the wide-window verify kernels (#2141, #2385, #2387) and the sliced Q8
  kernel are decode/verify paths, not the prompt path.

## 6. Open points

- No Basalt kernel time on this machine was measured; its hc cost here (25-35 us per token) is a byte-model estimate.
  An nsys trace of one Basalt 32K read would settle where its 122 us per token go (Basalt is a separate program; the
  orchestrator decides whether that is worth a GPU session).
- No fresh Nibbler profile since 2026-12-09; the dense estimate is from kernel benchmarks, not from a trace of the
  current serving set.
- Whether the prompt form may use its current margin against the serving form is a policy question, not a
  measurement.
