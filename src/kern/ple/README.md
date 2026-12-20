# ple - layer 1's PLE block with the n-gram embedding (spec 06)

Interface: `ple.h`. A pass is four launches, all PDL-ready, graph-capturable, no allocation. `gather` and `mix`
(up to 16 rows, the M1 calls) are unchanged; `gather_rows(a, ncap)` and `mix_rows(a, ncap)` take any row count
(windows up to 32 rows, prompt chunks of thousands) with the same bits per row:

| launch | what | grid |
|---|---|---|
| `gather` / `gather_rows` | hash (spec 06 4.1) -> 16 table rows per row -> `e` [rows][2048] BF16 | one CTA x 128 threads per row (16 B per thread) |
| `fp4::kern::prod` x 2 (src/kern/prod) | `K = key_proj e` [rows][8192], `V = value_proj e` [rows][2048], f32; `XFmt::x16`, `n_live = nrows`; more rows: `prod_rows` (the tests use it up to 40 rows), `prod_rows_tiles` for chunks | prod's |
| `mix` / `mix_rows` | fold layer 0's MoE write, gate, norms, conv over the ring, `H'` into R | up to 32 rows: 4 ncap CTAs (row, stream) x 256, one grid barrier; chunks: see below |

## Engine integration

- Rows: `Row {id, prev1, prev2, pos, slot}`. `prev1`, `prev2` are the real ids at `pos - 1`, `pos - 2` (from the
  window, or the slot's committed `p1`, `p2`; `kEos` before the start); the kernel applies the EOS cut
  (`c2 = EOS` when `prev1` is EOS). Commit of k rows: `p2, p1 <- the last two kept ids` (host or round kernel).
- `nrows` (device or mapped) is read after the PDL wait: one captured graph serves every window size.
- Table: the 128 shards joined in numeric order, 160,003,584 rows x 128 B (19.07 GiB), `cudaHostAlloc(Mapped)`;
  row `g` is at `128 g`. Consts (`m`, `P`, `O`, `scale`) are read from the checkpoint's three I64 tensors and
  `weight_scale` (the tests check them against spec 06 4.0).
- `gather` depends only on the ids (spec 06 7.1): it may run on a graph branch beside layer 0. The prompt chunks
  do that since 2026-12-16 (src/engine README "PLE gather beside layer 0") with `gather_grid(a, ncap, ctas)`: a
  persistent grid of up to `ctas` CTAs x 128 threads, each CTA taking groups of 4 rows, every thread with its 4
  table loads in flight before it converts them. Hash, load and conversion are the same device functions as
  `gather_rows` (`table_row`, `store_part`), so `e` (and `g`) get the same bits; only the row-to-CTA mapping
  differs. Not yet in `kern_ple_tests` (a check against `gather_rows` on the fixture rows would be cheap) and not
  yet measured on its own.
- `mix` reads R = the streams after layer 0's MoE block without its write, plus `y`, `w_in` = that block's output
  and the `w_out` of layer 0's MoE read (or `y = nullptr` if R already holds H); it writes `H'` into R, so layer
  1's attention read is `hc::Source::kStreams`.
- Ring: `[slots][ring_rows][8192]` f32 by position, `ring_rows >= 9 + the largest window` (25 for windows up to
  16 rows, 41 for 32 rows = 10.25 MiB for 8 slots). Never zeroed: a tap at position < 0 reads 0, and every position >= 0 is written by
  the pass that covers it before any later row reads it. Rejected rows leave garbage at their positions, which the
  next pass covering them overwrites first (spec 06 6). Commit therefore needs nothing besides `p1`, `p2` and the
  slot's position. A new sequence in a reused slot needs no clearing either.
- `setup()` once: checks that the 128 CTAs of a 32-row mix are co-resident (grid barrier). `work` =
  `workspace_bytes()` zeroed once, one per concurrent chain.
- Windows up to 32 rows: one `mix_rows(a, ncap)` (one graph per bucket; `nrows` clamped to ncap).
- Prompt chunks (`ncap > 32`): `mix_rows` runs sub-chunks of `ring_rows - 9` rows, two kernels each: `kRing`
  writes this sub-chunk's N into the ring, `kConv` recomputes the row's values (cheaper than storing them) and
  applies the conv; no grid barrier. Rows of one slot must come in position order, so that each sub-chunk finds
  the taps the earlier ones wrote. A small ring only means more sub-chunks (tested with `ring_rows` 14 and 19).

## Prompt ring (2026-12-16, built in 09588c7 / readgap7; tested exact, no A/B of its own)

With the slot's 48-row ring a prompt chunk goes in sub-chunks of 39 rows, two kernels each: 422 small kernels for an
8,192-row chunk (docs/research/basalt-0.8-pipeline.md 4.7). `Mix::pring`, `pring_rows` (optional, read only by
`mix_rows` above 32 rows) give the chunk a ring of its own: the engine's is 1,033 rows (33.8 MB, one per engine, only
with the prompt path), so the chunk goes in sub-chunks of 1,024 rows, 2 kernels each, plus one copy kernel: 17 kernels
per 8,192 rows, 3 for a chunk up to 1,024.
- `kRing` writes N to `pring[pos % pring_rows]`; `kConv` reads a tap at a position >= `rows[0].pos` from the prompt
  ring and an earlier one (the last 9 positions before the chunk) from the slot's ring, which the chunk does not
  write until its end. The same N values meet the same arithmetic: same bits.
- `ring_out_kernel` (grid `ring_rows`, after the last sub-chunk) copies the chunk's last `ring_rows` positions (those
  >= `rows[0].pos`) into the slot's ring, which then holds exactly what the sub-chunks through it would have left
  (decode, snapshots and the test hashes read it as before).
- Needs one sequence per call with consecutive positions and `pring_rows >= ring_rows` (else
  `cudaErrorInvalidValue`); the engine's chunks are one slot's consecutive rows.
- Engine: `NIBBLER_PLE_RING=0` (read once at start-up) allocates no prompt ring and keeps the old sub-chunks.
- Expected gain (research note estimate): ~2-5 ms per 8,192-row chunk, +0.2-0.4 % on reads; a 4,096-row chunk
  goes from 212 to 9 kernels, so 4K, 32K and 128K reads should gain about alike per token. Not measured A B B A
  against `NIBBLER_PLE_RING=0`; readgap7 passed `forward_tests prompt identity short long` (57), and the readgap8
  profile gives the PLE mix 1.0 us per token of exclusive time (docs/research/basalt-0.8-plan.md).

## Arithmetic (f32, design A5; rows independent of the window)

Built with `--fmad=false`; fusions are explicit `__fmaf_rn`.

1. Hash: u64, `mixed2 = (x0 m0) ^ (c1 m1)`, `mixed3 = mixed2 ^ (c2 m2)`, `g = mixed % P[h] + O[h]`.
2. `e = bf16_rn(scale * E4M3(b))` (the f32 product is exact; one rounding to BF16, the canonical product's input
   rounding, design A1; this is also what SGLang and vLLM feed, spec 06 4.2, open question 3).
3. K, V: prod's canonical BF16 product (f32 accumulation, its K-plan).
4. Per (row, stream), each thread 8 channels: `H = fmaf(w, y, R)`; one pass of three sums `K^2`, `H^2`,
   `(K gk)(H gq)` (per-thread fma chain, xor tree, 8 warp sums in warp order);
   `rk = __frsqrt_rn(sKK / 2048 + 1e-6f)`, `rq` likewise; `z = ((sP rk) rq) / 45.254833995939045f`;
   `u = sign(z) sqrt(max(|z|, 1e-6))` (0 for z = 0); `sg = 1/(1+expf(-u))`; `G = sg V`; sum `G^2` the same way;
   `N = (G rg) gc`. Gains are `1.0f + bf16` in f32.
5. Ring: N to `ring[slot][pos % ring_rows]`; grid barrier; `A = w0 N(t-9)`, then `fmaf` with w1 N(t-6), w2 N(t-3),
   w3 N(t) (oldest first); `H' = H + (G + A/(1+expf(-A)))`.

## Correctness (tests/kern/ple, `kern_ple_tests`)

Real weights and real n-gram rows (fixture `gen_ple.py`, 10 MB: 36 rows, the spec 4.6 example in slot 0 and a
24-token sequence in slot 1 with EOS cuts, id 0, a repeated pair, an image-placeholder run and 3 rejected drafts),
written into a full-size mapped table; f64 reference of spec 06 4.3 (it reproduces the spec's 4.6 self-check
table digit for digit). 12 checks:

- Constants equal spec 4.0 (recomputed from splitmix64 and the primes). Hash rows: 0 of 144 of the spec example
  differ, 0 of 528 overall.
- e: 0 of 67,584 values differ.
- K, V: at most 2.9e-7 of sum|p|.
- H': within 2.4e-5 of RMS(D), with the conv history from the ring.
- Windows of 8 + 8 (3 drafts rejected) + 11 rows, of 9, 16 and 8 rows, and two slots interleaved in one window:
  all equal token-by-token decode bit for bit. The ring is filled with NaN before each run.
- New: a 32-row and a 20-row window in one `mix_rows` call; chunks of 33 rows with `ring_rows` 41 and 19, and 33
  live rows of a 40-row chunk with `ring_rows` 14: all equal token-by-token decode bit for bit.
- nrows = 0 writes nothing (16, 32 and 40-row calls).

## Speed (N1X, PDL graph of 48 passes, fresh random rows over the whole table before every launch)

| rows | whole block | gather | K + V (prod) | mix |
|---|---|---|---|---|
| 1 | 161-165 us | 4.1-4.5 us | 150.2 us (279 GB/s) | 6.6 us |
| 8 | 175-176 us | 15.3-15.6 us | 152.0 us (276 GB/s) | 10.3-10.7 us |
| 32 | 242 us | 55 us | 162 us (259 GB/s) | 16.2 us |

Before this change a 32-row window took two 16-row passes (about 350 us).

Byte model: the products are 41,943,040 B = 149.8 us at 280 GB/s. The gather is latency-bound: lab/memory gives
about 3.3 us per 16 rows at this table size, and 128 rows take 15 us. The mix reads 0.36 MB at 1 row (1.3 us of
bandwidth); it is latency-bound (two reductions, a grid barrier, the ring reads).

## Not done

- The gather at 32 rows (55 us) is latency on the mapped host table, one CTA per row; more rows in flight per
  CTA would help.
- Chunk K/V (`prod_rows_tiles`, src/kern/prod) is not measured here.
- The mix kernel could load the taps of committed positions before its barrier (about 1 us).

## Memory access (2026-12-16, built in 09588c7; tested exact, no speed number of its own)

`mix_kernel` read R, y, K, V and the conv taps with two 16-byte loads 16 bytes apart per lane (32 bytes between
lanes: every 32-byte sector asked for twice, the case hc's prep fixed on 2026-12-09) and stored N and H' the same
way. Now `load8` is one `ld.global.cg.v8.f32` (32 bytes, L2 only as before) and `store8` one `st.global.v8.f32`
(plain 32-byte stores assemble here, docs/spec/10-gpu-instructions.md). Same values. Every address is 32-byte
aligned (8 channels per thread from row starts of 8,192 / 2,048 floats; engine arena and cudaMalloc give 256 bytes).
Covered by `kern_ple_tests` (window, 32-row and prompt-chunk calls bit for bit against decode). Not changed: the
gather's two 16-byte stores per thread (latency-bound on the host table, 4 KB per row).

## BF16 streams in K8 prompt chunks (prompt_r16, 2026-12-16, built in c0b03a0, engine option off by default; measured: reads +4.9-5.2 %)

`Mix::R16` (set by the engine only in the K8 prompt chunks with `CoreOptions::prompt_r16`; hc README "BF16 streams"):
the streams are BF16 [rows][8192] instead of f32. H = bf16(fma(w_in, bf16(y), R)), the fold of hc's chunk read
(`fold16`, so layer 1's read sees what it would have folded itself), the rest in f32 as before, H' rounded once (RN)
when stored. A deliberate change of the numbers; nullptr keeps every bit as before (windows, the NVFP4 chunks).
