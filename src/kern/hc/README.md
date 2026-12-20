# hc - hyper-connection reads (spec 01 4.4-4.5, design A5)

One kernel per read of the 81 modules (80 block reads + the final mixer). Each read folds the pending write of
the block before it (`R[c] = fma(w_c, y, R[c])`), or builds the four streams from embedding rows, then norms
the streams, runs both rank-256 BF16 products itself (W_down 256x8192, W_up 8192x256, 99% of the bytes) and
returns the block input `mixed` and the four injection weights of the next fold. Writes cost no kernel.

Interface: `hc.h`. Three paths, the same bits per row in all of them (tested):

| call | rows | kernels | file |
|---|---|---|---|
| `read(r)` (M1, unchanged) and `read_m1` | 1..8 | 1 (48 CTAs) | hc.cu |
| `read_window(r, ncap)` | 1..32 (A10 buckets) | ncap <= 8: the M1 kernel; above: the window kernel (`window_kernel_launch`, 1 kernel, 48 CTAs) | window.cu |
| `read_chunk(r, ncap)` | any (A16 chunks up to 4,096) | 4 per 256-row sub-chunk | chunk.cu |

## Chain of reads (engine integration)

- Layer 0 attention read: `Source::kEmbed` (ids from a row table, `ids_stride`), embedding in mapped host memory
  or device memory: it writes the four streams into R.
- Virtual ids (2026-12-11, branch pr-vision, design vision W2): an id `kVocab + k` reads row k of `Read::emb_x`
  (BF16 [k][2048], device memory: the engine's staging of image embeddings; nullptr where no virtual id can occur,
  as in window graphs). The choice is per row in `embed_row` (common.cuh), shared by `source4` / `source1`, so all
  three paths take it; ids < kVocab load exactly what they loaded before.
- Layer 0's MoE write is folded by the PLE mix kernel (src/kern/ple), which writes H' into R; layer 1's attention
  read therefore uses `Source::kStreams`.
- Every other read: `Source::kFold` with `y` = the block output, `w_in` = the previous read's `w_out`. `y` may
  alias `mixed` and `w_in` may alias `w_out`: one buffer of each serves the whole chain.
- Final mixer: `Module.inject = nullptr`, folds layer 39's MoE write, no `w_out`.
- `nrows` is a device/mapped pointer read after the PDL wait, clamped to the call's cap (8 for `read`, `ncap`
  otherwise; 0 writes nothing), so a captured graph per bucket serves every live count up to it.
- `work` for `read` / `read_window`: `workspace_bytes()` (now about 1.0 MB: the window kernel's exchange area
  follows M1's 37 KB), zeroed once; it holds the grid barrier and the window kernel's launch counter. One per
  chain of reads that may run at the same time.
- `work` for `read_chunk`: its own `chunk_workspace_bytes(ncap)` (7.5 MB, fixed by the 256-row sub-chunk; no
  zeroing needed), never the window workspace.
- `setup()` once before capture: dynamic shared memory of all kernels, checks that 48 CTAs of 512 threads of the
  M1 and window kernels are co-resident (their grid barrier needs it; deadlock-free under PDL because the next
  kernel launches only after all CTAs triggered).
- PDL: trigger at the start; the W_down register loads and the L2 prefetch of norm/inject run before
  `griddepcontrol.wait`.

## Arithmetic (exact per row, independent of the window: design A1, F4)

Built with `--fmad=false`; every fusion is an explicit `__fmaf_rn`.

1. Streams x: fold `fmaf(w, y, R)` in f32, or the embedding value.
2. Down/inject operand: `xg = bf16_rn(x * (1 + gain))` (gain = hc_norm, `1.0f + bf16` in f32). The norm scale is
   NOT applied before rounding: the products are linear, so each stream's sum is scaled afterwards (the
   "linearity form"; the numpy reference does the same).
3. Sum of squares per stream: per lane `fmaf(x, x, ss)` over 8 values, xor shuffle tree, then the 12 CTA
   partials of the stream in CTA order; `scale = __frsqrt_rn(ss * (1/2048) + 1e-6f)`.
4. Down product: mma.m16n8k16 bf16 with f32 accumulation in the lab/stream K0 slot order; CTA b = tile b/3
   (16 rows) x K segment b%3 (chunks [0,43), [43,86), [86,128) of 64); warp w takes chunks c0+w+16m, one
   accumulator per stream piece; warps summed in a fixed tree (8,4,2,1 in shared memory).
   `z = sum over (segment, piece) in order of fmaf(scale[stream], partial, z)`;
   `lo = bf16_rn(silu(z * 0.25))`, silu = x/(1+expf(-x)).
5. Inject: per lane fma chain over 8 values of `W_inj * xg`, xor tree, partials per stream in CTA order,
   `u = sum over streams of fmaf(scale_c, part_c, u)`; `w = 2 * sigmoid(u * 0.25)`, sigmoid = 1/(1+expf(-x)).
6. Up product: tile row r = 4c+e is W_up row c*2048 + 4q + e; same mma and slot order over K = 256.
   `xn = (R * scale) * gain` in f32; `mixed = 0.25 * (fma(s2, xn2, s0*xn0) + fma(s3, xn3, s1*xn1))`, the two
   halves from lanes l and l^16.

## Window kernel (window.cu, 9..32 rows)

Same CTA plan and reduction orders as M1 (tile T x segment s, warp tree, CTA-ordered partials), with n = 8 NG
column groups. Exchanges between CTAs avoid a second and third grid barrier: one grid barrier after phase 0
(R', Xg, sums of squares, inject partials), then the down partials z and the lo values go through tagged 64-bit
words (`{value, tag}` stored with one `st.relaxed.gpu`; tag = launch count + 1, read from the workspace after the
PDL wait, CTA 0 advances it at the end). A reader spins on the tag of each word it needs, so it waits only for
its producers. Why not a fence-based barrier: a gpu-scope release fence waits for every TMA copy in flight on the
SM (1.4-2.7 us per barrier with the weights streaming), the tagged words need none. W_down and W_up stream by TMA
in 4 stages from the start of the kernel.

### Phases and where the time goes (2026-12-09, branch pr-hcwin)

Phase timer: build with `-DHC_WIN_TIMER` (window.cu), then `HC_WTIME=1 kern_hc_tests quick nochunk e4m3 nocheck`
prints per stamp the median / max over the 48 CTAs (thread 0 of each, `%globaltimer`), in us from the first CTA past
its PDL wait, for the graph's last read. Stamps: 1 past the PDL wait, 2 phase 0 done, 12 the barrier's release fence
done, 3 barrier passed, 13 / 14 (pump thread) all W_down rows / all W_up prefetches landed, 4 W_down waited for, 5
down mma done, 6 tree done, 7 phase 2 done, 8 lo rows 0..15 gathered, 10 W_up decoded and all lo rows in, 15 up mma
done, 11 end. E4M3, 32 rows, PDL, master (076688c) -> this branch (the dedicated pump and phase 0; the other changes below
did not move the stamps):

| stamp | 1 | 2 | 12 | 3 | 13 | 4 | 5 | 6 | 7 | 8 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| master | 0.6 | 4.4 | 11.9 | 15.1 | 11.7 | 17.6 | 24.9 | 27.0 | 30.1 | 32.0 | 34.5 | 39.0 |
| new | 0.6 | 5.0 | 6.6 | 10.6 | 7.5 | 13.3 | 20.5 | 22.6 | 26.1 | 27.9 | 30.7 | 35.6 |

What was wrong: the barrier's release fence waits until the W_down copies in flight on the SM have landed (fence end
= stamp 13), and the pump thread (thread 32, warp 1) had phase-0 rows of its own at 32 rows, so it pumped only between
them: the W_down stream stalled and landed ~12 us after the PDL wait instead of ~7. Changed (same bits):

- Phase 0 runs on warps 0..14 (rows j, j + 15, j + 30); the pump thread is thread 480 (warp 15), which has no phase-0
  rows and pumps through the barrier. Each phase-0 warp loads all its rows' streams before it computes, and the
  octet's norm gains and injection codes are loaded once before the PDL wait (`octet_pre`, octet()'s operations in its
  order) instead of once per row.
- Warp tree: one buffer per level at the region's end, so one CTA barrier per level (5 instead of 9; E4: level 1 lies
  above the W_up tiles and lo rows that take the region next, BF16 keeps a last barrier).
- Scales on warps 12..15 (2 down chunks; warps 0..10 have 3), phase 3's R' loads kept early (`ldcg_early`), the up
  mma chains of the column groups side by side. None of these three moved the kernel time measurably.

Kernel, `kern_hc_tests quick nochunk e4m3`, best of the graph's reads, master / new run alternately, quiet GPU:

| rows | 1 | 8 | 16 | 32 |
|---|---|---|---|---|
| master | 24.9 us | 25.8 | 28.3 | 41.3-41.5 |
| new | 24.8-25.0 | 25.2-25.3 | 26.2-26.4 | 36.1-36.3 |

BF16 (new): 34.3 / 35.2 / 36.9 / 44.4 us. Engine, `batch_probe same 1 4 8 tokens=384`, the serving stage set, master
int28 (A) and this branch (B) in the order A B B A, 15 s apart (GPU temperature, clock before each run):

| run | 1 at once | 4 at once | 8 at once |
|---|---|---|---|
| A (65 C, 2496 MHz) | 20.0 ms, 151.4 tok/s | 30.8 ms, 358.6 | 42.3 ms, 460.1 |
| B (66 C, 2340 MHz) | 20.0 ms, 151.4 | 30.5 ms, 361.7 | 42.0 ms, 463.3 |
| B (64 C, 2346 MHz) | 20.0 ms, 150.9 | 30.7 ms, 360.1 | 41.8 ms, 464.6 |
| A (67 C, 2340 MHz) | 20.1 ms, 150.1 | 30.9 ms, 357.4 | 42.8 ms, 454.4 |

1 at once runs the M1 kernel (8 rows, no 16-bit rows): unchanged. 4 and 8 at once (32-row windows): B faster in both
orders, means -0.25 / -0.65 ms per round (the kernel's -5 us x 81 reads predicts -0.4). Same rounds and tokens.

What is left (32 rows, new): phase 0 4.4 us, the down product 7-9 us, phase 2 and the lo gather 5 us, phase 3 5 us.
The down product is bound by L2: each CTA reads its K segment of every xg row (176 KB at 32 rows), and the 16 tile
CTAs of a segment read the same rows, 8.4 MB per read at ~1.2 TB/s (its time grows linearly with the rows: 0.9 / 1.7 /
3.4 / 7.2 us at 1 / 8 / 16 / 32). The M1 kernel at 8 rows has the same wall: its CTAs build the B operand from R and y
(176 KB each at 8 rows), 24 us against 16.6 at 1 row. Cutting the bytes needs fewer CTAs per segment row: e.g. CTA = 4
tiles x 4 of the 16 chains (chains h, h + 4, h + 8, h + 12; the tree's first two levels in the CTA, its last two,
(P0 + P2) + (P1 + P3), in phase 2), W_down in registers and the CTA's 12 chunks of xg staged in shared memory: 2.1
instead of 8.4 MB from L2, but 4x the tagged z partials (1.6 MB). Estimated 3-4 us at 32 rows; not built.

Tried and not kept (same bits in each):

- A cluster of 4 tile CTAs per segment sharing the xg rows through distributed shared memory (each CTA stages a
  quarter by TMA, phase 1 reads B with `ld.shared::cluster`; E4M3 has room): 12 clusters fit, bits equal, but the down
  product took 57 instead of 7 us at 32 rows (DSMEM loads at ~3 GB/s per SM here). Kernel 90 us.
- W_down only prefetched into L2 before the barrier (no TMA in flight, so the fence took 0.5 us), copied into shared
  memory after it: W_down then arrived later (13 us), no gain (42.2 vs 42.5 us).
- `fence.acq_rel.gpu` instead of `__threadfence()`, and no pumping while thread 0 is in the fence: the fence took as
  long (7 us at 32 rows).
- 6 or 8 weight pieces in flight instead of 4 (dedicated pump): 32 rows 37.8 / 38.7 vs 36.2 us.
- M1: the B-operand build with 4 groups per thread in flight (one L2 round trip per 4 instead of per group): 24.1 vs
  24.1 us at 8 rows (it is bound by L2 bandwidth, not latency).

## Chunk path (chunk.cu, compute-bound tiles)

Per 256-row sub-chunk: `prep` (one CTA per row: the fold in registers, xg, scales, w_out in the M1 slice order;
it stores R' only for `kEmbed`), `down` (tensor-core tiles of 128 W_down rows x 64 sub-chunk rows per K segment
and chain parity, warp tiles 32 x 32; chunk order (piece, bitrev3 leaf, m) so that a stack merge reproduces each half
of the warp tree exactly; see "New down" below), `lo` (the two halves, z chain and silu), `up` (one wave of 47 CTAs x
11 warps; each warp
holds its quad's W_up A fragments in registers, loaded before the PDL wait; lo rows, the CTA's R' values and the
scales are staged per 32-row tile by cp.async in 2 stages, so the epilogue reads shared memory only). The mma for one
output column does not depend on the tiling, so the bits equal the window kernel's.

Fold in up (2026-12-09): for `kFold`, prep leaves R as it was and up folds again: it stages the CTA's R, y (its 44
d) and w_in (copied by prep into the workspace, since w_out may alias w_in) per tile, computes R' = fma(w, y, R) in
shared memory (the bits of `source4`) and stores R' (evict-first). Both kernels read R; the second read hits L2.
Before, prep wrote R' and up read it back: R' went to DRAM and came back (32 KB per row more), and prep's writes
were what kept it DRAM-bound. `y` may alias `mixed`: each up CTA reads y only for its own d range, and a tile's y is
staged before any of its mixed values are written.

L2 prefetch of the next sub-chunk: down prefetches (`cp.async.bulk.prefetch.L2`) the first 128 rows of R and y of
the next sub-chunk, up the other 128, 16 rows per tile (so the L2 holds about as much as before: tile t's R' lines go,
the next rows come). The tensor-bound kernels thus carry prep's DRAM reads, and the evictions of the dirty R' and
mixed lines happen while they run; prep then mostly hits L2. Only the first sub-chunk of a read is not prefetched.

16-bit outputs (M8): `Read::mixed_bf16` / `mixed_f16` (nullptr: not written; read_chunk, and the window kernel since batch-tp) receive `mixed`
rounded once (RN) to bf16 / f16, the inputs of the K0/K8 and K3 tile products (`prod.h` XFmt::x16), so the engine
needs no `prod_round_rows` pass after a read and `moe_prompt` takes its x16 form. With them `mixed` may be nullptr
(no f32 rows; the engine writes them only where a DFlash tap reads them). In the up epilogue lanes g < 4 store the
f32 value and lanes g >= 4, which hold the same value (fadd is commutative), store bf16 (even g) and f16 (odd g)
pairs with their neighbour lane. Tested: both forms equal the host's RN rounding of the f32 rows (320 rows, 77
shuffled rows, and without f32 rows), R and w unchanged.

The window kernel writes them too (batch-tp; the engine sets them in rounds of 16 and 32 rows): phase 3 shuffles the
neighbour lane's value as the chunk path does; the f32 rows are always written. `read_window` with 16-bit rows
always takes the window kernel (the M1 kernel has no 16-bit output). Tested: 32 rows, 17 shuffled rows in a 24-row
window, read_window at 6 and 13 rows: f32 rows equal the M1 kernel, bf16 / f16 their RN rounding.

L2 hints: W_down (down) and W_up (up) are loaded evict-last (every sub-chunk reuses them), R and y in up evict-first,
R' stores evict-first; `lo` discards (`discard.global.L2`) the xg lines of the sub-chunk once down has read them and
the z partials of its row once it has added them, so neither is written back to DRAM and their room takes the
prefetched rows. Evict-first loads in `prep` were tried and made it slower (112 vs 95 us per sub-chunk).

## New down (2026-12-09)

Why: a 32K prompt read (stage 2, nsys) spent 44.5 us per token in the hc reads (24 % of the read), and down ran at
23-30 TFLOPS of the ~110 the f16 mma reaches (lab/mma: one m16n8k16 per 16 clocks per scheduler, 2.3 GHz here):
8 mma per warp between two CTA barriers, 64 x 64 tiles.

What it is now (chunk.cu `down_kernel`, same bits, tested):

- CTA = 128 W_down rows x 64 sub-chunk rows x K segment s x chain parity h; grid 2 x 6 x 4 = 48 CTAs per 256 rows,
  8 warps of 32 x 32 (2 m16 x 4 n8 tiles: 32 mma per chunk), one CTA per SM (218 registers).
- Exactness: the window kernel's warp tree over the 16 chains of a (segment, piece) is
  T(even chains) + T(odd chains), the two halves built exactly as before (walk step i takes chain h + 2 bitrev3(i),
  a stack merge, three pending subtrees instead of four). Each CTA stores its half; `lo` adds the halves (the last add
  of the tree) before the z chain. The z partials double: 12 x 256 x 256 f32 (workspace 5.6 -> 7.5 MB).
- E4 exponent bytes of the segment: by cp.async (8-byte pieces, row stride 104 = conflict-free) as the first group
  of the ring, before the PDL wait. The old byte loop (one dependent L2 load per byte, 43 per thread) took about
  6 us of the kernel's 30 (plain graph, no prefetch: 30.0 -> 24.3 us).
- A barrier per pair of chunks (E4: 4 stages of one chunk, two in flight while two are computed): 24.3 -> 23.0 us.
  BF16 (no exponents, 144-byte rows) keeps one chunk per barrier in 3 stages (4 do not fit with padding).
- prep reads R and y with 32-byte loads (`ld.global.cg.v8.f32`; R and y must be 32-byte aligned): two 16-byte loads
  32 bytes apart per lane fetched every 32-byte sector twice (ncu: 2x the ideal sectors). prep 44.0 -> 42.9 us only:
  prep is not bound by its loads but by the write-backs of up's dirty R' lines that its xg allocations evict.

Per 256-row sub-chunk, nsys medians, plain graph, `kern_hc_tests chunkspeed` (4,096 rows), us, master (8124e80) ->
this branch:

| format | prep | down | lo | up | sum |
|---|---|---|---|---|---|
| E4M3 | 44.2 -> 42.9 | 46.8 -> 31.4 | 3.8 -> 4.5 | 48.1 -> 48.4 | 143 -> 127 |
| BF16 | 48.2 -> 45.3 | 43.4 -> 40.8 | 3.7 -> 4.6 | 61.7 -> 63.4 | 157 -> 154 |

Down alone (no prefetch rows): 23 us = 47 TFLOPS. With its 128 prefetched rows (5 MB from DRAM) it takes 31 us: it
now carries DRAM time, not tensor time. chunkspeed A/B, 2 rounds alternating, medians (PDL / plain graph): E4M3
2,266-2,275 -> 2,032-2,035 us (-10 %) / 2,321-2,326 -> 2,068; BF16 2,519-2,526 -> 2,454-2,463 (-2.5 %) / 2,543-2,553
-> 2,510-2,518.

Engine (`forward_tests prompt speed 4096 32768`, NIBBLER_STAGE2=gdn,hc,head,attn_q,attn_k,attn_o,shared,moe_y, master
int22 alternating with this build, 2 rounds): 4K 5,684 / 5,678 -> 5,834 / 5,828 tok/s (+2.6 %), 32K 5,222 / 5,222 ->
5,323 / 5,334 tok/s (+2.0 %). nsys of the 32K read (second repetition, exclusive time): hc 45.3 -> 41.0 us per token
(down 14.3 -> 10.0, prep 14.2 -> 13.5, up 15.5 -> 15.6, lo 1.3 -> 1.9).

Tried and not kept (same bits in each; plain graph, no prefetch rows unless noted):

- A load warp (9 warps, full/empty mbarrier ring, cp.async completing on the stage's mbarrier): with 9 warps one
  scheduler holds 3 of them, so the register file allows 168 per thread; at 224 the compute warps spilled, and
  `setmaxnreg` (accepted by sm_121a) cannot move the load warp's registers to the others enough (the pool holds only
  what the load warp releases; asking for 240 deadlocked, `__maxnreg__(224)` does not launch).
- No CTA barrier: per stage an mbarrier and a counter, the last of the 8 warps done with a stage refills it: 34.1 vs
  30.0 us (the refilling warp's 32 cp.async per lane come in bursts and delay it).
- k16 step outermost (consecutive mma independent): 30.05 vs 29.86 us. 5 stages (E4, 100 KB): 24.9 vs 24.3 us.
- Warp tile 16 x 64 (each W_down row decoded once per CTA instead of twice): 30.3 vs 30.5 us with prefetch.
- BF16 with unpadded 128-byte rows (XOR swizzle) and 4 stages, so that pairs fit: 42.4 vs 39.8 us.
- Prefetch rows in down 64 / 192 instead of 128 (chunkspeed E4 PDL): 2,104 / 2,130 vs 2,034 us.
- Without any loads (operands left in shared memory) down took 25.7 us of the then 30: the kernel is bound by its
  own issue (per chunk and warp about 200 instructions for 32 mma: 64 for the E4 decode, 20 shared loads, merges)
  and by the warps meeting at the barriers, not by L2.
- Not attempted: prep's sum of squares and xg rounding in down's loader. down's B tiles would come from R and y (f32,
  40 KB per row instead of 16 KB of xg) through registers (cp.async cannot convert), read by both W_down halves:
  32 instead of 8 MB from L2 per sub-chunk, plus the fold and rounding in a kernel at 218 registers; prep would still
  read R and y for the squares, the injection weights and w_out, so it would save only its xg stores (~13-17 us,
  README above), against a slower down.
- up (48 us) is bound by DRAM: it stores R' (8 MB) and mixed and prefetches 128 rows (5 MB). Overlapping it with the
  next sub-chunk's prep needs prep's PDL wait to cover the kernels before the read (y), and both prep inside down/up
  and lo inside down were measured slower before (above). The sub-chunk's DRAM floor is about 20 MB (~75 us); the
  four kernels now take ~127 us.

## Correctness (tests/kern/hc, `kern_hc_tests`)

Real weights of layers 0, 5 and the final mixer, embedding rows from the checkpoint; fixture `gen_hc.py`
(5.9 MB, f64 reference with the same rounding points; for lo values on a BF16 boundary it stores alternatives).
24 checks: R exact (0 of 65,536 differ), mixed within 1.3e-5 of the row RMS (bound 5e-5), injection weights
within 6.8e-6 relative; per source (embed, fold, plain, final): every row alone and in a shuffled 5-row window
bit-identical to the 8-row window, the window kernel at 32 rows and shuffled 13 / 5-of-6 rows (also through
`read_window`) equal to M1, and the chunk path at 320 rows (two sub-chunks) and 77 shuffled rows of a 128-row
chunk equal to the window kernel (0 differ each); nrows = 0 writes nothing on all three paths.

The checkpoint path: `--model-dir <dir>` overrides the fixture's default (2026-12-11: `D:/Nibbler/RadixArk-Qwen4-35B-A3B-NVFP4`).
Virtual ids (2026-12-11, BF16 and E4M3; M1 8 rows, window kernel 32 rows with x16, chunk 320 rows): 148 rows
take `kVocab + k` from staged rows; against the same read with those rows placed at free ids of the table: R,
mixed, w and x16 0 differ; text rows equal to a text-only read, a text-only read with `emb_x` set equal to one
without, and no virtual row equal to the text read. `dump <file>` / `cmpdump <file>`: every output of 4 sources x
(M1 8, window 32 with x16, chunk 320) against a file from the build before the change, with `emb_x` null and set:
0 of 79,976,960 bytes differ (BF16 and E4M3). `embspeed`: embed reads (graphs of 32; chunk 4) with and without
`emb_x`, A B B A against the build before: best us per read BF16 M1 1 row 33.2-34.2 before / 32.9-33.8 now,
8 rows 43.4-44.6 / 43.8-45.7, window 32 56.1-64.6 / 54.9-61.1, chunk 4,096 2,419-2,825 / 2,291-2,645; E4M3 M1 1 row
19.09 / 19.37 (mean of 5 pairs, spread +-1.5), the rest equal. No measurable change.

## Speed (N1X, fold mode, 16 module copies round-robin, graph of 96 reads)

Byte model: 8,470,528 B per read = 30.25 us at 280 GB/s.

Best of the graph's reads, `kern_hc_tests`:

| rows | M1 (`read`) | window kernel, PDL | `read_window` | before (M1 per 8 rows) |
|---|---|---|---|---|
| 1 | 29.3-29.7 us (290 GB/s) | 35.0 us | 29.7 us | 29.3 us |
| 8 | 35.4-35.7 us (239 GB/s) | 34.3-34.6 us | 34.5 us | 35.4 us |
| 16 | - | 40.1 us | 40.1 us | 2 calls, ~71 us |
| 32 | - | 46.1-47.7 us | 46.1-47.7 us | 4 calls, ~142 us |

Without PDL the window kernel takes about 40 us at 1 row and 49 at 32. At 8 rows the M1 kernel is bound by the
B-operand build from L2 (W x 2,752 values per CTA; L2 -> SM is about 50 GB/s per SM): batching it and L2 prefetch
were tried and did not gain. Above 8 rows the window kernel is bound by the same L2 traffic per row (Xg),
not by the weights.

Chunk path, 4,096 rows (`kern_hc_tests chunkspeed` runs only this measurement): 2,670-2,710 us per read with PDL
(0.65 us per row), 2,700-2,740 us plain; it was 3,660-3,690 us with the earlier up kernel (W_up in shared memory, R'
read from L2 in the epilogue). nsys per sub-chunk (no PDL): prep ~95 us, up ~40, down ~35, lo ~4. The DRAM floor is
about 0.3 us per row (R in and out, y, mixed); prep is DRAM-bound (without its R' stores it takes 58 us).

Prep's traffic (2026-12-09, E4M3, per 256-row sub-chunk): R 8 MB read and 8 MB written, y 2 MB, xg 4 MB written into
L2; up read R' back (8 MB) and wrote mixed (2 MB): about 30 MB of DRAM traffic, 92 us of prep at ~200 GB/s. The
write-back L2 is what makes stores expensive: a dirty line is written to DRAM when a later allocation evicts it,
so prep paid for up's R' and mixed of the sub-chunk before (without prep's xg stores prep took 31 instead of 48 us;
without up's R' stores prep 31, up 41 instead of 56). Now (fold in up, prefetch, z discard; nsys medians, no PDL,
base -> new, us): prep 92 -> 46, down 36.5 -> 46, lo 4.1 -> 3.7, up 36 -> 48; sum 168 -> 144. DRAM traffic is about
20 MB per sub-chunk (R in and out, y, mixed), most of it now under down and up. `kern_hc_tests chunkspeed`, 4,096
rows, A/B with the base build, 3 interleaved rounds, medians (PDL / plain graph): E4M3 2,741 -> 2,300 us (-16 %) /
2,750 -> 2,357; BF16 2,803 -> 2,545 (-9 %) / 2,828 -> 2,567 (BF16's 8 MB of weights leave less L2 for the
prefetch).

## Limits

- `read`: at most 8 rows; `read_window`: at most 32; `read_chunk`: any count, in 256-row sub-chunks.
- Tried and not kept (M8): the next sub-chunk's prep inside the down and up kernels (4 extra warps per CTA, named
  barriers, xg and scales double-buffered; prep alone is DRAM-bound at ~200 GB/s while down and up leave DRAM
  idle). Bits stayed equal, but 4 warps per SM are latency-bound (prep alone needs ~40 warps per SM): a 4,096-row
  read went 2,781 -> 3,148 us, 3,313 with L2 bulk prefetch of the next row. Staging rows in shared memory by TMA
  does not fit: 99 KB of shared memory per block (opt-in) against 74 KB (down) and 81 KB (up) already used.
  Also not kept: 2 chunks per barrier in down (5 stages; 2,894 us) and an L2 evict-last hint on prep's R' stores
  (so up re-reads R' from L2): prep 52.9 -> 46.5 ms over 448 sub-chunks, but down and up slower, sum 105 -> 117 ms.
- Tried and not kept (2026-12-09, E4M3 chunkspeed A/B, PDL medians): the whole next sub-chunk prefetched at the
  start of up (2,640 -> 2,725 us: it evicts R before up reads it; per tile is right); 0 / 64 / 192 of the 256
  prefetched rows in down instead of 128 (2-5 % slower); prep with one warp per group of the four slices that share
  a d range, y read once instead of four times (4 / 6 / 12 warps: 1-6 % slower, fewer warps hide L2 latency worse);
  xg kept resident in L2 (evict-last stores, discarded only at the end of a read: prep 48 -> 33 us but up 56 -> 82,
  the prefetched rows no longer fit); xg discarded at the end of up instead of in lo (so that prep's xg stores find
  free lines: 2,272 -> 2,376 us); evict-last on up's R' stores (2,272 -> 2,743); streaming (`.cs`) stores of mixed
  (no gain); R loads in up without the evict-first hint (equal).
- Tried and not kept (2026-12-09, same bits in both; nsys per sub-chunk, no PDL, against down 46 + lo 3.7 us):
  lo fused into down through a cluster of the three segment CTAs (`__cluster_dims__(1, 3, 1)`, z partials staged in
  shared memory and read through distributed shared memory, no z in global memory, no lo kernel; 16 clusters fit at
  once): down 54 us, and up 57 instead of 48 because the xg discard had to move there; chunkspeed 2,600 us plain,
  3,240 with PDL (also with down's trigger moved behind its main loop: 2,980), against 2,350 / 2,300. lo fused
  into down without a cluster (the last of the three segment CTAs, by an arrival counter, adds the partials and
  drops z, the last of a column tile drops xg): down 55 us, chunkspeed 2,450 plain / 2,570 PDL. The tail that one
  CTA per tile runs on 16 of 48 SMs costs more than the 256-CTA lo kernel that PDL overlaps, so the L2 footprint
  did not shrink usefully and the prefetch depth stayed at 128 rows.
- One workspace per concurrent chain; `read_chunk` needs its own (7.5 MB per chunk in flight).
- 16-32-row windows do not reach the weights' bandwidth (L2-bound, see above). The chunk path's DRAM traffic (about
  20 MB per sub-chunk, ~75 us) is now mostly carried by down and up; what is left: prep's own time with its rows in
  L2 (~31 us without the dirty evictions its xg allocation causes), down and up (~36 us each of tensor work, slowed
  to ~46-48 by the DRAM they now carry), and the L2 (24 MiB) that holds R, y, xg, z, both weights and the prefetched
  rows at once: smaller footprints (z through a cluster of the three segment CTAs instead of the workspace, lo fused
  into down) would leave room to prefetch earlier.

## Stage 2: E4M3 weights (design A6; `hc.h` WFmt, `e4m3.cu`)

- **Format.** `convert_e4m3(m, scratch, stream)` rewrites down, up and inject of a module in their own buffers:
  E4M3 codes in the shipped element order, then one exponent byte x per 32 consecutive elements (scale 2^(x - 15),
  the smallest with max |w| <= 448 scale, x in [0, 22]); codes round to nearest even. Sets `m.fmt = WFmt::kE4m3`.
  Scratch: `e4m3_scratch_bytes()` (4 MB, each matrix is copied there first). Host reference `e4m3_quantize_host`.
  Bytes per read: 4,375,552 instead of 8,470,528 (`read_bytes`); 81 reads save 332 MB per pass.
- **Arithmetic.** Code pairs decode with `cvt.rn.f16x2.e4m3x2` and one `mul.rn.f16x2` by the scale: exact (at most
  4 significant bits, 2^-24 .. 57,344). The products run as f16 x f16 mma on these weights in the K order of stage 1;
  xg = R' gain and lo = silu(z / 4) are rounded to f16 instead of BF16 (the inject chain uses the f16 xg and the
  decoded weights as f32). Everything else (fold, norms, scales, trees, epilogue) is unchanged. Every path (`read`,
  `read_window`, `read_chunk`) takes either format from `r.m.fmt`; template flag E4 in every kernel.
- **Tests** (`kern_hc_tests [quick] [nochunk] e4m3`): conversion = host reference (17.4 M bytes, 0 differ); device
  decode = code x scale (0 differ); weight error per matrix <= 2.7% relative RMS; kernels against a float64 forward
  with the same E4M3 weights and f16 activations: 9.1e-6 of the row RMS; all identity checks of stage 1 (rows alone,
  windows, read_window, chunks of 320 and 77 shuffled rows, nrows = 0): 0 differ. The format's own error (mixed vs
  stage 1): RMS of the difference 0.8-4.7% of the row RMS, single values up to 1.8 row RMS (a sigmoid gate near 0
  with a large stream value); injection weights (0..2) at most 0.010 apart. Whether that is acceptable is the gate's
  call (A7); spec 01 4.10 measured E4M3 down and up end to end as about BF16 rounding.
- **Speed** (same session 2026-12-08, graph of 96 reads, best of 10; BF16 -> E4M3): M1 1 row 29.4 -> 16.4 us, 8 rows
  37.1 -> 25.5; window 1 row 35.1 -> 26.3, 8 rows 35.1 -> 26.9, 16 rows 41.6 -> 29.1, 32 rows 48.8 -> 44.8; chunk of
  4,096 rows 2,713 -> 2,638 us (compute-bound, no gain beyond noise).
- **Chunk path, M9 check (2026-12-08).** `kern_hc_tests` 4,096 rows: PDL 2,769 (BF16) / 2,845 (E4M3) us, plain graph
  2,797 / 2,754: equal within noise. nsys of the engine's prompt read (3 x 4,096 tokens, 80 reads each; PDL makes the
  per-kernel times overlap, so only the comparison counts): prep 520 / 505 ms, down 509 / 502, up 189 / 160, lo 176 /
  174. The E4M3 decode is not what bounds the chunk path: prep is DRAM-bound and identical in both formats, down runs
  at about 31 TFLOPS in both (8 mma per warp between two CTA barriers; the BF16 form, which decodes nothing, is no
  faster), up's W_up decode happens once per kernel in registers. A faster chunk path needs a new down (more mma
  per barrier) for both formats, not a cheaper decode (done 2026-12-09: "New down" below).

## Memory-access audit of the chunk path (2026-12-16, built in 09588c7; tested exact, no speed number of its own)

Checked every global load and store of prep, down, lo and up for width, sector use and alignment (survey item 9,
Basalt 0.8.0's P3 / P5 / P6 as the checklist). Found and changed:

- up's epilogue (`up_kernel`): a warp holds 4 adjacent d of a row, so lanes g < 4 stored 16 of the 32 bytes of an f32
  sector and the bf16 / f16 pairs 8 of 32: each mixed sector was asked for 2 (f32) or 4 (16-bit) times, about 1,500
  L2 store requests per row and read instead of about 560. Now the lanes put their output words (the same f32 bits
  and the same `pack_x` pairs) into the R' slots of their own 4 d in shared memory (no other warp reads those; no
  extra shared memory), one `__syncthreads`, then thread (row, quad) = (tid / 11, tid % 11) stores 16 bytes f32 and
  8 bytes each of bf16 and f16 (whole sectors except at the 44-d CTA edges). Needs `mixed` 16-byte and the 16-bit
  rows 8-byte aligned (row stride 2,048: every engine and test buffer is). Covered by `kern_hc_tests` (chunk path
  with and without f32 rows, 16-bit rows against the host's rounding) and `forward_tests prompt` identity. Revert:
  restore the per-lane stores in the `(n, h)` loop.

Checked, nothing to change: prep reads R and y as 32-byte loads already and stores xg as 16 bytes per lane
(contiguous); the kEmbed R store (two 16-byte stores 16 bytes apart) runs in 1 of 80 reads. down's z partials are
4-byte stores but 8 lanes cover a whole 32-byte sector per column; its cp.async rows are 16-byte, the B rows padded
(144 B). lo is coalesced (2-byte lo stores fill 64 contiguous bytes per warp). up's staging loads are 16-byte
cp.async, its epilogue reads of R' and the scales are free of bank conflicts (stride 180 words: rows 2 apart land
8 banks apart).

## BF16 streams in prompt chunks (prompt_r16, 2026-12-16, built in c0b03a0, engine option off by default; measured: reads +4.9-5.2 %)

Item H1 of docs/research/basalt-0.8-hc-dense.md. `Read::R16` (read_chunk only; read() and read_window() ignore it):
the streams are BF16 bits [rows][8192] instead of f32 in `R`, which is then not touched. The engine sets it only in
its K8 prompt chunks with `CoreOptions::prompt_r16` (src/engine README "BF16 streams in K8 prompt chunks"). With
`R16` null every kernel compiles and runs as before (template flag `R16 = false`): the same bits.

- Arithmetic (a deliberate change; the PyTorch model keeps R in BF16): `fold16` = bf16(fma(w_in, bf16(y), R)) in
  both prep (`source8<true>`) and up, so they agree on R' bit for bit; y stays f32 in memory and is rounded where
  it is read (the bits a BF16 store would give). kEmbed stores the embedding values (exact in BF16). xg, the sums of
  squares, inject and the mix use the rounded R'. Everything after (down, lo, the trees, the epilogue) is unchanged
  f32 arithmetic.
- prep: one 16-byte load per lane (8 values) instead of a 32-byte one; kEmbed stores 16 bytes per lane.
- up: R' staged as BF16 in the f32 R' region (row stride 92 words instead of 180; 8-byte cp.async pieces, `.ca`,
  evict-first), folded in place, stored as 8 bytes per 4 d (evict-first). The epilogue widens its two R' values; the
  mixed words go through the warp's own 8-byte piece of each stream (f32 of d + 0, 1 in stream 0's, + 2, 3 in
  stream 1's, bf16 pairs in stream 2's, f16 pairs in stream 3's) and leave as before (16 bytes f32 from two 8-byte
  shared loads, 8 bytes bf16, 8 bytes f16).
- down / up prefetch half the bytes of R per row (`prefetch_rows`).
- Bytes per row and read (estimate): R 32 + 32 -> 16 + 16 KB of the ~80; y stays 8 (until its producers store
  BF16). The sub-chunk stays at 256 rows (H3 below: 512 rows measured slower).
- Engine check: the gate (`NIBBLER_SCORE_FORM=prompt`) passes against F, and the reads gain +4.9-5.2 % A B B A
  (docs/research/basalt-0.8-plan.md "Step 2 results").
- Tests (2026-12-16, `kern_hc_tests`, every case): 640 rows in one chunk (two sub-chunks and a partial one) equal the
  same rows shuffled, 80 per call in 128-row chunks, bit for bit (R', mixed, bf16 / f16 rows, w); R' equals the
  host's fold16 (fold, final), the embedding bits (embed) or the input (plain); the 16-bit rows are the RN rounding of
  the f32 rows; embed and plain equal the f32 chunk path bit for bit (same stream values), fold and final differ from
  it by the BF16 roundings of y and R' (mixed: RMS of the difference 4.5e-3 / 8.2e-3 of the row RMS with E4M3
  weights, 8.6e-3 / 1.6e-2 with BF16; bound 5e-2). `dump` / `cmpdump` carry the R16 outputs too. `chunkspeed r16 [rows=N] [plain]`: the R16 read with the
  engine's outputs (bf16 + f16 rows, no f32 rows).

### H3: bigger sub-chunks and a simpler down for R16 (2026-12-16, measured, not kept)

Item H3 of docs/research/basalt-0.8-hc-dense.md. Setup: `kern_hc_tests chunkspeed e4m3 r16 rows=8192` (8,192-row
reads, the engine's 8K chunk; 4 reads per graph, best of 5), env knobs in a throw-away build, alternating runs.
Today's R16 read: 3,316-3,407 us PDL (0.41 us per row). Per 256-row sub-chunk (nsys medians, plain graph): up 46.9,
down 28.9, prep 23.1, lo 4.5 us (sum 103; the DRAM floor of R in and out, y and the 16-bit rows is ~41 us).

- 512-row sub-chunks for R16 (same bits: `cmpdump` 0 of 163,904,000 bytes differ): 4,029-4,529 us. nsys per 512 rows:
  prep 82 (2 x 23.1 = 46 at 256), up 105 (94), down 62 (58), lo 8.2 (9.0). The L2 does not hold it: xg 8 MB + z 6 MB
  + the next sub-chunk's R and y (12 MB) + both weights (4.2 MB) against 24 MiB, so the prefetched rows are evicted and
  prep reads from DRAM. Moving the prefetch (rows down / up of 512: 128/128 3,752, 0/256 3,634, 256/0 3,916, 64/64
  3,845, 0/0 3,969, 0/512 3,826-3,840, 128/384 3,742) never reached the 256-row read.
- Down without parity halves (CTA = 128 W_down rows x 64 rows x segment, 48 CTAs per 512 rows; z 6 partials instead
  of 12, lo adds none), one chain per piece in K order (other bits): at 512 rows 3,510 us at best (prefetch 0/256;
  per 512 rows down 41, lo 6.2, but prep 77); at 256 rows (24 CTAs) 3,709-3,911.
- The same with the window kernel's exact tree in one CTA (both parity halves in turn, the even half stored and read
  back by the same thread as the left operand of the last add: `cmpdump` 0 bytes differ): 4,075-4,712 us at 512 rows.
- One chain per parity half at 256 rows (48 CTAs, today's grid and prefetch, no merges; other bits): 3,277-3,298 vs
  3,327-3,348 us PDL, but nsys (plain) shows the kernels unchanged (down 28.5 vs 28.9 us): not worth a change of the
  numbers.
- The prefetch split at 256 R16 rows (rows down / up; tuned at 256 f32 rows to 128/128): 128/128 is still the best
  (3,341-3,428 us); 192/64 3,460, 256/0 4,066, 64/192 4,108, 0/256 4,198, 128/64 4,459, 192/0 4,664.

## Where the R16 chunk path's time goes, and hc2 (2026-12-18, `Read::hc2`, engine option `prompt_hc2`, off by default; measured: hc -18 %, reads +4-5 %)

Research notes with every number: `fp4-ref\research\2026-12-18-hyper-connections\prompt-kernels\notes.md`.

Tools (kept):

- A phase timer in chunk.cu, compiled out unless the build defines `HC_CHUNK_TIMER` (configure a build folder with
  the environment variable `CUDAFLAGS=-DHC_CHUNK_TIMER`): thread 0 of every CTA adds its `%globaltimer` time per
  phase to a table in the chunk workspace; `HC_CTIME=1 kern_hc_tests chunkspeed e4m3 r16 rows=8192 plain` prints it
  (`CTIME` lines).
- `kern_hc_tests chunkspeed e4m3 r16 rows=N [plain] hc2=A ab=B`: the reads with `Read::hc2 = A` and `= B` timed in
  turn in one process (A B B A, four rounds, median and best ratio). The GPU's clock moves by 30 % with heat while
  other jobs run, so separate runs do not compare.
- `lab/l2req`: what a request for L2-resident data costs one SM (README there).

The budget of the R16 path (E4M3 weights, per 256-row sub-chunk, us of thread 0 per CTA, cool GPU, plain graph;
the read costs 112 us per sub-chunk in all, 0.41-0.44 us per row with and without DRAM traffic: 256 rows that stay
in L2 cost the same per row as 8,192, so the path is not bound by DRAM any more):

| kernel | phases | sum |
|---|---|---|
| prep | loads of R, y, w_in 9.9; arithmetic + xg store 4.4; warp sums 2.1; tail 1.7; wait 0.6 | 18.6 |
| down | operands + decode + mma 11.2; load issue 5.1; first loads 2.7; stage waits 2.0; z stores 1.2; merges 1.0 | 23.8 |
| lo | | 3.2 |
| up | epilogue 19.2; mma 9.3; load issue 7.1; fold + R' stores 6.0; stage waits 1.9; W_up into registers 1.7; output stores 0.9 | 46.7 |

- Tensor cores: both mma phases run at the instruction's rate (one m16n8k16 per 4 clocks per SM). 20.5 us of the
  sum are tensor time: the products are not what is slow, and 8-bit or FP4 products cannot help (H2 had measured
  that already).
- Memory traffic of the SMs is bound by bytes, not by requests: 39 GB/s of loads per SM (1.85 TB/s for all), stores
  half of that (lab/l2req). A cp.async or a store holds its warp for the transfer, so the traffic is serial to the
  tensor work.
- The largest phase of the read was element-wise: up's epilogue, 16 exact sigmoids per thread and tile (expf with
  range reduction and an IEEE division with a slow-path branch each).

`Read::hc2` (read_chunk with R16 only; 0: the R16 path, the same bits as before):

- Level 1: prep folds and stores R' (the bits of fold16, as before); up (`up_kernel<E4, true, 1>`) stages R', does
  not fold and stores no streams, and its gates are `sigmoid_fast` (common.cuh: the hardware's `ex2.approx` and
  `rcp.approx`, two instructions instead of about 22 and a branch). up: 46 -> 25.5 us per CTA (epilogue 18.9 -> 4.5,
  fold 5.9 -> 0.1, load issue 7.0 -> 5.3, output stores 0.9 -> 2.4). The read: x 0.81-0.85 (PDL 0.84, plain 0.81).
- Level 2 (`kHc2Level`, what the engine's option runs): also `prep2_kernel`, 48 CTAs of 256 threads, one thread per
  8 d of all four streams. A thread keeps its gains and injection weights in registers (220 registers, loaded before
  the PDL wait), y is read once per row and not once per stream, CTA b takes rows b, b + 48, .. and loads the next
  row while it computes this one. Sum of squares and injection: per thread, the warp's tree, the 8 warps in order
  (other orders than prep's slices). The read against level 1: PDL x 0.86, plain x 0.90-0.95; against the R16 path:
  3,600 -> 2,929 us per 8,192 rows plain (x 0.814), PDL 2,741 us (0.335 us per row).
- Bits: R' is unchanged (bit-identical to the R16 path, so the streams and everything the PLE mix reads stay). mixed
  differs by the gates' last bits (level 1: RMS of the difference at most 2.5e-7 of the row RMS) and at level 2 also
  by the scale's last bit, which moves a few lo values across an f16 rounding step (at most 1.7e-4 of the row RMS;
  the injection weights at most 2.4e-7 apart). Rows still do not depend on the chunk they are read in.
- Tests (`kern_hc_tests quick`, both weight formats: 41 / 45 checks, 0 failed): per case and level, 640 rows in one
  chunk equal the same rows shuffled in 128-row chunks bit for bit; R' equals the R16 read's; the 16-bit rows are the
  RN rounding of the f32 rows; mixed within 1e-3 of the row RMS and w within 1e-5 of the R16 read.
- Engine (`CoreOptions::prompt_hc2`, src/engine README): hc 36.9 -> 30.3 us per token (exclusive kernel time under
  nsys, both forms in one process), reads +3.9-4.6 % A B B A; the gate in the prompt form passes.

Measured and not kept:

- One reciprocal for the four gated terms of a value (common denominator): x 1.006-1.008 against level 2. With the
  hardware reciprocal the division is no longer what the epilogue costs.
- prep2 without the injection sums: x 0.98-0.99 (they cost 1-2 % of the read). Injection as four more rows of the
  down product would save no more than that.
- prep2 without the xg stores (as a ceiling for "the stream stored once as the down operand, no xg buffer"): prep2
  19.7 -> 15.5 us per CTA without xg stores and injection; the whole-read number of that experiment is void (lo
  discards the xg lines, down then reads them from DRAM). Not built: it needs the gains in W_down (new weight
  bits) or in down's operand decode, and changes down, the PLE mix and the engine's buffers; down would read as
  many bytes as today (R' instead of xg), so the ceiling is the 4 us of prep.

What is left (per sub-chunk at level 2: prep2 19.8, down 26.3, lo 3.0, up 25.5 us per CTA, plus 4-11 us per kernel
of launch and tail under nsys): prep2's row loads (48 KB per row in 1.6 us, 30 GB/s per SM) run at the rate lab/l2req
measured for loads next to stores; a bulk copy (TMA, pieces of 4 KB) would not move the bytes faster but would let
the warps compute meanwhile. down's load issue and waits (about 9-12 us) are the same case. Neither was built.
