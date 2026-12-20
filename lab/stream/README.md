# lab/stream - how close real 4-bit "matrix x few vectors" kernels get to the memory ceiling

**Question.** y[N x M] = x[N x K] W^T, N = 1..16 tokens (a speculative window), W in NVFP4 (E2M1 codes, one E4M3
scale per 16, one FP32 global scale). Decode is memory-bound, so: which kernel design reads the weights closest to the
GPU's read ceiling, and does the exact form (FP4 decoded to f16) get there, or are FP4 tensor cores needed?

**Answer in three lines.**
1. Every kernel reaches the ceiling when the calls are chained with PDL: K1 (mxf4nvf4), K3 (exact: cvt to f16 + f16 mma),
   K3F (exact, FMA) and K0 (BF16) all stream at 286-297 GB/s at N = 1..8 (102-105% of `lab::raw_read`, which is not the
   hardware limit, see below); the output head at 277-284 GB/s (97-100%).
2. K3 (exact W4 x A16) is as fast as K1 at N = 1..16 (within 1-2%), so K1 is not needed for speed; K1 adds a quantisation
   step and 0.6% mean (up to 4%) error of sum|products|. The design question is the launch, not the math: without PDL a call
   loses 1.4-1.9 us (512x2048: 50-58% of the ceiling, 4.7 MB calls: 90-96%).
3. 8192x2048 takes 31.8 us (K1) / 32.1-32.4 us (K3, N = 1..8); 248320x2048 takes 1007 us (K1) / 1014 us (K3) at N = 1, 1053 /
   1120 us (K3) at N = 8 / 16, where the 8-16 MB of FP32 logits written per call cost the difference.

Build and run (each run is one process of 1-10 s through `tools\gpu.ps1`):

```
build.cmd stream lab/stream
pwsh -File tools\gpu.ps1 build\stream\bin\lab_stream.exe run <k1|k3|k0|k3f> <shape|all> 1,2,4,8,16 [cps wpc G ld]
pwsh -File tools\gpu.ps1 build\stream\bin\lab_stream.exe sweep <k1|k3|k0|k3f> <shape> 1,8,16 [graph|pdl|flat|readpdl]
```

Shapes: `8192x2048 2048x4096 4096x2048 512x2048 248320x2048 moe8x512x2048`. `run` without a configuration uses the
tuned tables in `stream.cu` (`kCfgGraph`, `kCfgPdl`). K3F runs N = 1, 2 only.

## The kernels

All four share one skeleton (`gemv<KIND, NT, G, LD>` in `stream.cu`):

- **Tiles and units.** Weights go in tiles of 16 rows (the A operand of an m16n8 mma). A *unit* is one tile x G steps of
  64 values. Tokens are the B operand: N <= 8 uses one n8 tile, N = 16 two (the weight fragment is reused).
- **Stream-K.** The units of all matrices of a call are numbered tile-major and every warp takes one contiguous range,
  `[U w / W, U (w+1) / W)`. Balance is perfect for every shape and every warp streams contiguous memory. A tile owned
  by one warp is stored; a tile split between warps is added with `atomicAdd` (outputs must start at zero, see below).
- **Two units in registers.** The next unit's loads are in flight while the current one is computed. Weights load with
  `ld.global.nc.L1::no_allocate.v4` (16 bytes per lane); activations come through L1 (`__ldg`).
- **PDL.** `griddepcontrol.launch_dependents` at the start; the first two units of weights are issued before
  `griddepcontrol.wait`; activations are read only after it (the rule from `lab/graph`). Without the launch attribute
  both are no-ops, so the same binary runs the plain-graph rows.

Weight layouts, made once at load time (one copy):

- **FP4 (K1, K3, K3F):** per (tile, group of G steps) one contiguous block of 576 G bytes: G code chunks of 512 bytes in
  the "fragment order" of `lab/mma` (lane l's 16 bytes = {a0, a1, a2, a3}), then a 64 G-byte scale chunk laid out for the
  kernel. K1: entry (row g + 8 (t & 1), steps 4 (t >> 1) .. +3) as stored (16 bytes per lane, thread-id-a = step / 4).
  K3/K3F: per step one word {row g block t/2, row g block 2 + t/2, row g+8 block t/2, row g+8 block 2 + t/2}, so the
  scale needs no `prmt`; lanes t = 0, 1 load the same address (no extra bytes). Bytes per matrix are exactly
  M K / 2 + M K / 16.
- **K0 (BF16):** row-major as shipped, no permutation. Lane (g, t) loads 32 bytes of row g and of row g+8 at K
  `64 c + 16 t`. The 4 mma of a 64-value chunk take K slots in an order chosen so that one lane's activations are 16
  contiguous values (2 x 16-byte loads); A and B agree on it, so the sum is the same.

Per kernel:

- **K1** `mma.m16n8k64.kind::mxf4nvf4` (`mma_nvf4<TIDA, 0>` of `lab/mma`), weight scales as stored, then `* gw * gx[token]`.
  Activations are quantised by `quant_x`: per token g = amax / (6 x 448), per 16 values the scale RN_E4M3(blockmax /
  (6 g)), codes RN_E2M1(x / (scale g)) with `cvt.rn.satfinite`, written straight into B-fragment order
  ({b0, b1, scale word}, 16 bytes per lane per step). One CTA per token, one thread per 16-value block, one pass.
- **K3** the `k3_step` of `lab/mma`: `cvt.rn.f16x2.e2m1x2`, times the E4M3 scale in f16 (`mul.f16x2`, exact: a code times
  a scale has at most 6 significant bits and stays in f16 range), 4 x `mma.m16n8k16.f16` per step. The scale is applied
  to the decoded weights rather than to partial sums: exact and cheaper than one accumulator per 16-value block.
- **K3F** (N = 1, 2) the same decode, then f16 -> f32 and plain `fmaf`; each lane sums rows g and g + 8 over 16 values per
  step, a 4-lane shuffle reduces.
- **K0** `mma.m16n8k16.bf16` on the shipped BF16 weights and BF16 activations.

## How it is measured

- **Data.** Random code bytes, scale bytes 0x01..0x7E (every valid UE4M3, subnormals included), gw = 1.7e-3; BF16 weights
  with random sign, exponent 2^-8..2^-1 and mantissa; activations N(0, 1) rounded to f16 (K0: to bf16).
- **Pool.** Enough copies of the matrix that one timed repetition reads >= 512 MB of distinct weights (55 copies of
  8192x2048, 869 of 512x2048, 2 of the head; 1 for the 1.02 GB BF16 head). The experts: 4 layers x 256 experts of
  512x2048 (604 MB), 128 calls of 8 experts; call i takes layer i % 4 and 8 experts of a random permutation, so every
  expert is read once per repetition and is found by its index inside the kernel (`idx[c] * stride`).
  Copies alternate in sign (code bytes XOR 0x88, BF16 XOR 0x8000), and the experts come from 8 different random
  matrices, so a wrong matrix index shows as a wrong result.
- **Modes.** `pdl`: one kernel per call in a CUDA graph with programmatic dependent launch. `graph`: the same without
  PDL. `flat`: all matrices of a repetition in one launch. `readpdl`: a kernel that only reads the same bytes with the
  same split and PDL pattern (a second ceiling). K1 also: `pdl+q`/`graph+q` (the quantisation kernel before every
  call) and `quant` (quantisation alone). `lab::raw_read` is measured on the same pool in the same run.
- **Numbers.** GB/s = weight bytes (1e9) / best time of 10; "%" = of `lab::raw_read` best in the same run; "us" = best
  time per call. Each row is the median of three full passes (2026-12-08; GPU otherwise idle, Basalt not running).
  `lab::raw_read` read 284.4 GB/s (median of 40; 256.7-285.9).
- **Proof first.** Before any timing, for every configuration: one call (matrix 0 and 1), the flat launch (first and
  last matrix) and a whole PDL graph with every call writing its own output (calls 0, 1, middle, last; for experts all
  8 of each) are compared with a CPU sum in double (all rows up to 128 tiles, else 128 sampled tiles: first 4, last 4,
  120 random). Tolerance: 2 x 2^-24 of sum|products| per chained truncating mma (the `lab/mma` bound), plus 8. The program
  exits 1 on any mismatch. `quant_x` is compared byte for byte with a CPU twin (same float operations). All 72 final
  runs and every sweep: 0 mismatches. Largest errors: K1 4.2e-7, K3 1.3e-6, K0 6.9e-7, K3F 7.5e-8 of sum|p|.

## Tables

"PDL" is the form the engine should use. "cfg" is cCwWGg: C CTAs per SM (48 SMs), W warps per CTA, G steps (FP4) or
64-value chunks (K0) per unit; grids larger than fit at once run in waves. "flat %" is all matrices in one launch.

### K1

| shape | N | PDL GB/s | PDL % | PDL us | cfg | graph GB/s | graph % | graph us | cfg | flat % | read-PDL GB/s | PDL+q us | graph+q us | quant us |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8192x2048 | 1 | 296 | 104 | 31.84 | c8w8G4 | 281 | 99 | 33.60 | c12w4G8 | 97 | 287 | 32.60 | 34.76 | 1.32 |
| 8192x2048 | 2 | 294 | 104 | 32.04 | c8w8G4 | 280 | 98 | 33.74 | c12w4G8 | 98 | 286 | 32.82 | 35.16 | 1.39 |
| 8192x2048 | 4 | 290 | 103 | 32.50 | c8w8G4 | 280 | 98 | 33.74 | c12w4G8 | 98 | 284 | 32.90 | 35.39 | 1.39 |
| 8192x2048 | 8 | 296 | 104 | 31.93 | c8w8G4 | 279 | 98 | 33.77 | c12w4G8 | 93 | 288 | 33.01 | 35.28 | 1.37 |
| 8192x2048 | 16 | 288 | 101 | 32.80 | c24w2G4 | 277 | 97 | 34.08 | c12w8G4 | 89 | 284 | 34.36 | 35.37 | 1.43 |
| 2048x4096 | 1 | 297 | 104 | 15.88 | c16w2G4 | 270 | 95 | 17.51 | c6w8G4 | 98 | 287 | 16.49 | 19.00 | 1.49 |
| 2048x4096 | 2 | 293 | 103 | 16.10 | c16w2G4 | 268 | 94 | 17.59 | c6w8G4 | 98 | 288 | 16.83 | 19.46 | 1.83 |
| 2048x4096 | 4 | 295 | 104 | 15.98 | c16w2G4 | 267 | 93 | 17.70 | c6w8G4 | 99 | 287 | 16.86 | 19.55 | 1.81 |
| 2048x4096 | 8 | 294 | 104 | 16.03 | c16w2G4 | 268 | 94 | 17.58 | c6w8G4 | 99 | 288 | 17.16 | 19.47 | 1.83 |
| 2048x4096 | 16 | 287 | 101 | 16.43 | c6w2G4 | 254 | 89 | 18.57 | c6w8G4 | 93 | 286 | 17.98 | 20.54 | 1.82 |
| 4096x2048 | 1 | 296 | 105 | 15.95 | c6w4G8 | 270 | 96 | 17.49 | c6w8G4 | 100 | 285 | 16.59 | 18.71 | 1.25 |
| 4096x2048 | 2 | 296 | 105 | 15.92 | c6w4G8 | 269 | 96 | 17.56 | c6w8G4 | 100 | 285 | 16.64 | 18.84 | 1.32 |
| 4096x2048 | 4 | 296 | 104 | 15.93 | c6w4G8 | 269 | 96 | 17.55 | c6w8G4 | 100 | 284 | 16.64 | 18.90 | 1.34 |
| 4096x2048 | 8 | 295 | 104 | 15.97 | c6w4G8 | 269 | 94 | 17.56 | c6w8G4 | 95 | 285 | 16.80 | 18.86 | 1.33 |
| 4096x2048 | 16 | 288 | 102 | 16.40 | c12w2G4 | 260 | 92 | 18.11 | c24w4G4 | 90 | 283 | 17.71 | 19.55 | 1.36 |
| 512x2048 | 1 | 297 | 104 | 1.99 | c1w4G4 | 165 | 58 | 3.58 | c4w4G4 | 99 | 294 | 2.20 | 4.96 | 1.20 |
| 512x2048 | 2 | 297 | 104 | 1.99 | c1w4G4 | 162 | 57 | 3.63 | c4w4G4 | 99 | 294 | 2.32 | 5.06 | 1.28 |
| 512x2048 | 4 | 297 | 104 | 1.99 | c1w4G4 | 162 | 57 | 3.63 | c4w4G4 | 98 | 294 | 2.32 | 5.10 | 1.28 |
| 512x2048 | 8 | 297 | 104 | 1.99 | c1w4G4 | 163 | 57 | 3.62 | c4w4G4 | 94 | 294 | 2.31 | 5.04 | 1.29 |
| 512x2048 | 16 | 266 | 94 | 2.22 | c8w2G4 | 134 | 47 | 4.42 | c8w2G4 | 89 | 293 | 3.67 | 5.82 | 1.31 |
| 248320x2048 | 1 | 284 | 100 | 1007.10 | c6w8G8 | 281 | 99 | 1017.71 | c1w8G4 | 100 | 281 | 1009.17 | 1016.05 | 4.18 |
| 248320x2048 | 2 | 283 | 100 | 1011.14 | c6w8G8 | 281 | 99 | 1016.77 | c1w8G4 | 98 | 279 | 1019.02 | 1017.86 | 4.61 |
| 248320x2048 | 4 | 284 | 100 | 1008.59 | c6w8G8 | 275 | 96 | 1041.34 | c1w8G4 | 99 | 280 | 1009.86 | 1045.97 | 4.51 |
| 248320x2048 | 8 | 280 | 99 | 1021.39 | c6w8G8 | 271 | 96 | 1053.86 | c1w8G4 | 94 | 280 | 1035.41 | 1053.95 | 4.14 |
| 248320x2048 | 16 | 257 | 90 | 1111.82 | c1w8G8 | 258 | 90 | 1111.14 | c24w4G8 | 90 | 280 | 1120.88 | 1112.34 | 4.38 |
| moe8x512x2048 | 1 | 296 | 104 | 15.96 | c16w2G4 | 268 | 94 | 17.61 | c6w8G4 | 98 | 288 | 16.19 | 18.81 | 1.24 |
| moe8x512x2048 | 2 | 296 | 104 | 15.97 | c16w2G4 | 267 | 94 | 17.67 | c6w8G4 | 98 | 288 | 16.30 | 18.98 | 1.32 |
| moe8x512x2048 | 4 | 296 | 104 | 15.97 | c16w2G4 | 267 | 94 | 17.67 | c6w8G4 | 96 | 287 | 16.35 | 18.98 | 1.32 |
| moe8x512x2048 | 8 | 295 | 104 | 15.98 | c16w2G4 | 267 | 94 | 17.67 | c6w8G4 | 93 | 286 | 16.51 | 18.98 | 1.33 |
| moe8x512x2048 | 16 | 290 | 101 | 16.30 | c6w2G4 | 260 | 91 | 18.18 | c8w8G4 | 89 | 284 | 16.85 | 19.57 | 1.35 |

### K3

| shape | N | PDL GB/s | PDL % | PDL us | cfg | graph GB/s | graph % | graph us | cfg | flat % | read-PDL GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 8192x2048 | 1 | 291 | 103 | 32.41 | c12w4G8 | 279 | 98 | 33.80 | c12w8G4 | 99 | 279 |
| 8192x2048 | 2 | 290 | 102 | 32.53 | c12w4G8 | 273 | 98 | 34.61 | c12w8G4 | 97 | 284 |
| 8192x2048 | 4 | 293 | 103 | 32.22 | c12w4G8 | 279 | 98 | 33.86 | c12w8G4 | 99 | 286 |
| 8192x2048 | 8 | 294 | 103 | 32.13 | c12w4G8 | 280 | 98 | 33.77 | c12w8G4 | 94 | 287 |
| 8192x2048 | 16 | 285 | 100 | 33.10 | c12w4G8 | 276 | 97 | 34.13 | c24w4G4 | 91 | 286 |
| 2048x4096 | 1 | 294 | 103 | 16.05 | c2w8G4 | 264 | 93 | 17.84 | c16w4G4 | 98 | 290 |
| 2048x4096 | 2 | 294 | 103 | 16.07 | c2w8G4 | 263 | 92 | 17.93 | c16w4G4 | 98 | 290 |
| 2048x4096 | 4 | 292 | 102 | 16.15 | c2w8G4 | 260 | 91 | 18.15 | c16w4G4 | 97 | 286 |
| 2048x4096 | 8 | 294 | 103 | 16.08 | c2w8G4 | 263 | 92 | 17.92 | c16w4G4 | 98 | 290 |
| 2048x4096 | 16 | 290 | 102 | 16.25 | c24w4G4 | 258 | 90 | 18.32 | c24w4G4 | 93 | 294 |
| 4096x2048 | 1 | 294 | 103 | 16.05 | c8w2G8 | 265 | 93 | 17.79 | c16w4G4 | 99 | 290 |
| 4096x2048 | 2 | 295 | 104 | 16.01 | c8w2G8 | 264 | 93 | 17.88 | c16w4G4 | 99 | 290 |
| 4096x2048 | 4 | 295 | 104 | 16.01 | c8w2G8 | 264 | 93 | 17.90 | c16w4G4 | 98 | 289 |
| 4096x2048 | 8 | 293 | 103 | 16.09 | c8w2G8 | 264 | 93 | 17.88 | c16w4G4 | 94 | 290 |
| 4096x2048 | 16 | 293 | 103 | 16.09 | c4w4G4 | 256 | 90 | 18.46 | c24w4G4 | 90 | 290 |
| 512x2048 | 1 | 296 | 104 | 1.99 | c2w2G4 | 156 | 55 | 3.77 | c4w4G4 | 98 | 291 |
| 512x2048 | 2 | 296 | 104 | 1.99 | c2w2G4 | 154 | 54 | 3.84 | c4w4G4 | 98 | 294 |
| 512x2048 | 4 | 296 | 104 | 1.99 | c2w2G4 | 154 | 54 | 3.84 | c4w4G4 | 99 | 294 |
| 512x2048 | 8 | 296 | 104 | 2.00 | c2w2G4 | 155 | 54 | 3.81 | c4w4G4 | 94 | 294 |
| 512x2048 | 16 | 287 | 101 | 2.06 | c4w2G4 | 144 | 50 | 4.11 | c2w4G4 | 90 | 295 |
| 248320x2048 | 1 | 282 | 99 | 1014.11 | c4w4G8 | 282 | 99 | 1014.29 | c12w8G8 | 99 | 280 |
| 248320x2048 | 2 | 282 | 99 | 1014.51 | c4w4G8 | 282 | 99 | 1014.58 | c12w8G8 | 99 | 280 |
| 248320x2048 | 4 | 282 | 99 | 1015.49 | c4w4G8 | 282 | 99 | 1015.57 | c12w8G8 | 96 | 279 |
| 248320x2048 | 8 | 272 | 95 | 1053.49 | c4w4G8 | 271 | 95 | 1054.16 | c12w8G8 | 93 | 279 |
| 248320x2048 | 16 | 256 | 90 | 1119.60 | c4w8G8 | 255 | 90 | 1121.04 | c2w2G4 | 90 | 276 |
| moe8x512x2048 | 1 | 292 | 103 | 16.13 | c6w4G8 | 264 | 93 | 17.91 | c16w4G4 | 99 | 286 |
| moe8x512x2048 | 2 | 290 | 103 | 16.24 | c6w4G8 | 262 | 93 | 17.98 | c16w4G4 | 100 | 285 |
| moe8x512x2048 | 4 | 291 | 102 | 16.21 | c6w4G8 | 262 | 92 | 18.02 | c16w4G4 | 97 | 284 |
| moe8x512x2048 | 8 | 291 | 102 | 16.20 | c6w4G8 | 262 | 92 | 18.00 | c16w4G4 | 94 | 286 |
| moe8x512x2048 | 16 | 292 | 102 | 16.13 | c8w2G4 | 255 | 90 | 18.51 | c24w4G4 | 89 | 290 |

### K0

| shape | N | PDL GB/s | PDL % | PDL us | cfg | graph GB/s | graph % | graph us | cfg | flat % | read-PDL GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 8192x2048 | 1 | 287 | 102 | 117.10 | c24w4G2 | 279 | 99 | 120.11 | c12w8G2 | 94 | 284 |
| 8192x2048 | 2 | 287 | 102 | 116.98 | c24w4G2 | 280 | 100 | 119.89 | c12w8G2 | 94 | 284 |
| 8192x2048 | 4 | 286 | 102 | 117.13 | c24w4G2 | 280 | 100 | 119.66 | c12w8G2 | 93 | 282 |
| 8192x2048 | 8 | 286 | 102 | 117.44 | c24w4G2 | 280 | 99 | 120.00 | c12w8G2 | 94 | 282 |
| 8192x2048 | 16 | 289 | 103 | 116.02 | c24w4G2 | 286 | 102 | 117.15 | c24w4G2 | 92 | 284 |
| 2048x4096 | 1 | 294 | 103 | 57.16 | c24w4G2 | 282 | 100 | 59.57 | c12w8G2 | 91 | 288 |
| 2048x4096 | 2 | 294 | 104 | 57.12 | c24w4G2 | 282 | 100 | 59.44 | c12w8G2 | 92 | 288 |
| 2048x4096 | 4 | 294 | 104 | 57.13 | c24w4G2 | 285 | 101 | 58.96 | c12w8G2 | 92 | 288 |
| 2048x4096 | 8 | 293 | 104 | 57.24 | c24w4G2 | 286 | 101 | 58.76 | c12w8G2 | 91 | 288 |
| 2048x4096 | 16 | 286 | 101 | 58.66 | c12w8G1 | 283 | 100 | 59.22 | c24w4G2 | 88 | 288 |
| 4096x2048 | 1 | 292 | 103 | 57.51 | c24w4G2 | 285 | 100 | 58.96 | c24w4G2 | 92 | 288 |
| 4096x2048 | 2 | 294 | 103 | 57.16 | c24w4G2 | 285 | 100 | 58.91 | c24w4G2 | 93 | 288 |
| 4096x2048 | 4 | 294 | 103 | 57.01 | c24w4G2 | 284 | 100 | 58.98 | c24w4G2 | 92 | 288 |
| 4096x2048 | 8 | 294 | 103 | 57.04 | c24w4G2 | 285 | 100 | 58.80 | c24w4G2 | 92 | 288 |
| 4096x2048 | 16 | 290 | 102 | 57.84 | c24w4G1 | 283 | 100 | 59.29 | c24w4G1 | 88 | 288 |
| 512x2048 | 1 | 295 | 104 | 7.11 | c6w4G2 | 240 | 85 | 8.73 | c24w2G1 | 93 | 294 |
| 512x2048 | 2 | 296 | 104 | 7.08 | c6w4G2 | 240 | 84 | 8.73 | c24w2G1 | 93 | 293 |
| 512x2048 | 4 | 296 | 104 | 7.07 | c6w4G2 | 238 | 84 | 8.79 | c24w2G1 | 93 | 294 |
| 512x2048 | 8 | 296 | 104 | 7.08 | c6w4G2 | 240 | 84 | 8.75 | c24w2G1 | 93 | 294 |
| 512x2048 | 16 | 293 | 103 | 7.17 | c24w4G2 | 235 | 83 | 8.92 | c24w4G1 | 91 | 276 |
| 248320x2048 | 1 | 278 | 98 | 3658.11 | c1w2G2 | 275 | 97 | 3700.90 | c1w4G2 | 98 | 252 |
| 248320x2048 | 2 | 277 | 97 | 3674.30 | c1w2G2 | 275 | 97 | 3698.24 | c1w4G2 | 98 | 252 |
| 248320x2048 | 4 | 278 | 98 | 3664.96 | c1w2G2 | 275 | 97 | 3693.76 | c1w4G2 | 98 | 253 |
| 248320x2048 | 8 | 277 | 98 | 3668.00 | c1w2G2 | 272 | 95 | 3746.91 | c1w4G2 | 96 | 252 |
| 248320x2048 | 16 | 267 | 94 | 3813.47 | c1w2G2 | 267 | 94 | 3810.88 | c1w2G2 | 94 | 252 |
| moe8x512x2048 | 1 | 294 | 104 | 57.07 | c24w4G2 | 286 | 101 | 58.77 | c24w4G2 | 93 | 289 |
| moe8x512x2048 | 2 | 292 | 104 | 57.53 | c24w4G2 | 285 | 101 | 58.78 | c24w4G2 | 93 | 288 |
| moe8x512x2048 | 4 | 291 | 103 | 57.57 | c24w4G2 | 285 | 101 | 58.80 | c24w4G2 | 92 | 289 |
| moe8x512x2048 | 8 | 294 | 104 | 57.05 | c24w4G2 | 284 | 100 | 59.17 | c24w4G2 | 90 | 289 |
| moe8x512x2048 | 16 | 288 | 102 | 58.25 | c12w8G2 | 281 | 100 | 59.63 | c12w8G2 | 91 | 288 |

### K3F

| shape | N | PDL GB/s | PDL % | PDL us | cfg | graph GB/s | graph % | graph us | cfg | flat % | read-PDL GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 8192x2048 | 1 | 296 | 104 | 31.86 | c8w8G8 | 279 | 98 | 33.78 | c24w4G4 | 98 | 285 |
| 8192x2048 | 2 | 295 | 104 | 32.00 | c16w2G8 | 276 | 97 | 34.19 | c24w4G4 | 98 | 283 |
| 2048x4096 | 1 | 296 | 104 | 15.92 | c12w4G8 | 262 | 92 | 18.02 | c24w2G4 | 99 | 292 |
| 2048x4096 | 2 | 294 | 103 | 16.07 | c4w8G8 | 258 | 90 | 18.32 | c24w4G4 | 99 | 287 |
| 4096x2048 | 1 | 296 | 104 | 15.92 | c4w8G8 | 262 | 92 | 18.03 | c24w2G4 | 99 | 287 |
| 4096x2048 | 2 | 296 | 104 | 15.97 | c8w2G8 | 257 | 90 | 18.37 | c24w4G4 | 99 | 289 |
| 512x2048 | 1 | 295 | 104 | 2.00 | c2w2G4 | 150 | 53 | 3.93 | c4w4G4 | 98 | 293 |
| 512x2048 | 2 | 294 | 103 | 2.01 | c1w2G8 | 142 | 50 | 4.16 | c4w4G4 | 96 | 213 |
| 248320x2048 | 1 | 282 | 99 | 1013.71 | c12w8G8 | 280 | 98 | 1020.53 | c12w4G8 | 98 | 280 |
| 248320x2048 | 2 | 282 | 99 | 1014.03 | c12w8G8 | 281 | 99 | 1017.82 | c16w4G8 | 99 | 279 |
| moe8x512x2048 | 1 | 295 | 104 | 15.99 | c4w8G8 | 262 | 92 | 18.03 | c24w2G4 | 99 | 287 |
| moe8x512x2048 | 2 | 290 | 104 | 16.28 | c8w2G8 | 255 | 90 | 18.50 | c24w4G4 | 98 | 287 |

### What the tables say

- **With PDL every kernel reads at 286-297 GB/s at N = 1..8 on every shape but the head** (K1 290-297, K3 290-296, K3F
  290-296, K0 286-296; 102-105% of `lab::raw_read`). The pure read with the same split and launch configuration
  (`read-PDL`) is never faster (276-295 GB/s; lower, 213-253, where a configuration of 1 CTA of 2 warps per SM starves its
  8 loads in flight, which the kernels' 18-20 loads per lane do not suffer from): the math costs nothing measurable.
  512x2048 (0.59 MB) takes 1.99 us per call, at the same rate per byte as 8 experts of it in one call (15.96 us).
- **Without PDL a call loses 1.4-1.9 us** (ramp-up, tail, gap; the same for every kernel): 512x2048 runs at 50-58%,
  calls of 4.7 MB at 90-96%, 9.4 MB at 97-99%, 17-33 MB (K0) at 99-102%. That is `lab/memory` section 3 again, now for
  real kernels.
- **One launch for everything (`flat`) is not better than PDL**: 93-100% at N = 1..8 for FP4, 90-94% for K0, and it writes
  every output to DRAM (the per-call rows rewrite one small output that stays in L2).
- **N = 16 costs 0-3% on most shapes, more where outputs are large.** The head writes N x 248320 FP32 logits per call:
  8 MB at N = 8 and 16 MB at N = 16. Counting those bytes, the head at N = 16 moves 271 GB/s (K1) in total. K1 at
  N = 16 on 512x2048 drops to 94% (2.22 us) and K3 stays at 101% (2.06 us).
- **The head** reaches 99-100% at N = 1..4 (FP4) and 97-98% (K0, 1 GB per call); here PDL changes nothing, a 1 ms call has
  no tail worth hiding.
- **K1 error against the exact A16 sum** (Gaussian activations, random weights, sampled outputs): mean 0.44-0.66%, max
  2.4-4.0% of sum|products|, the same for every N. K3 and K3F are exact up to FP32 summation (<= 1.3e-6).
- **K1's quantisation** as a separate kernel costs 1.2-1.8 us alone (4.2-4.6 us for the head, where only 2 calls share a
  graph). Chained with PDL before each call it adds 0.2-1.6 us per call (`PDL+q` - `PDL`; most at N = 16; the head's
  differences are within its noise).
  In the engine it belongs into the kernel that produces the activations (RMSNorm), where it is nearly free; K3 needs
  none of it.

## Best launch configurations

The full tables are `kCfgGraph` and `kCfgPdl` in `stream.cu` (from `sweep`, 42-48 configurations per shape and N:
G in {4, 8} or {1, 2}, 2/4/8 warps per CTA, 1-24 CTAs per SM). Neighbouring configurations are within 1-3%, so the rule
matters more than the exact numbers:

- **With PDL:** FP4 kernels 1-16 CTAs per SM of 2-8 warps (96-1,536 warps in all), G = 4 for small calls and N = 16,
  G = 8 for large ones (8192x2048: c12w4G8 K3, c8w8G4 K1). 512x2048: c1w4G4 (K1), c2w2G4 (K3, K3F). K0: c24w4G2.
  Head: few, wide CTAs (K1 c6w8G8, K3 c4w4G8, K0 c1w2G2).
- **Without PDL:** more, smaller CTAs than fit at once (c12-c24 of 4 warps), so the hardware hands out the last pieces
  dynamically: 2-5% better than a grid that fits exactly.
- **Registers:** K3 G = 4 116-126, G = 8 158-174; K1 95-100 (G = 4); K0 G = 2 124-162; K3F 100-128. No spills with
  `__launch_bounds__(256)`.
- **Loads:** `ld.global.nc.L1::no_allocate.v4` and `ld.global.cs.v4` are equal; plain `ld.global.nc.v4` (allocating in L1)
  is equal for large calls but 10% slower on 512x2048 with PDL (268 against 296 GB/s), presumably by pushing the
  activations out of L1.

## Rejected or corrected along the way

- **G = 8 under `__launch_bounds__(512)`** capped K3 at 128 registers and spilled 56-64 bytes: 3-12% slower than G = 4.
  The bound is now 256 threads per CTA (no spills); 512-thread CTAs were never the best anyway.
- **Grids that exactly fit the SMs** (stream-K's natural choice): 2-5% slower than oversubscribed grids without PDL.
- **The first quantiser** (two passes, 128 threads per token) took 3.5 us at K = 2048 and 6 us at K = 4096. One pass with
  one thread per 16-value block: 1.2-1.8 us.
- **Plain `ld.global.nc`** for the weights (see above).
- **Not tried:** `cp.async` and TMA bulk copies, deeper register prefetch than two units, and a K3 with scales applied to
  partial sums (the weight-side f16 multiply is exact and already free). With plain loads at 98% of the presumed
  theoretical rate there was nothing left for them to win.

## What is uncertain

- **The ceiling.** `lab::raw_read` (grid-stride, 16 CTAs x 512 threads per SM) is not the limit: per-call chunked reads
  chained with PDL are 2-4% faster, for kernels and for the pure read alike. `nvidia-smi` reports a memory clock of
  9,400 MHz; if that is LPDDR5X-9400 on a 256-bit bus (CUDA reports the width as 0), the peak is 300.8 GB/s and the best
  rows are at 98-99% of it. Neither the width nor the meaning of the clock is confirmed.
- **Noise.** Single runs vary: the same row measured 82-98% (K0 head) or 97-110% (K1 8192x2048, when the run's
  `raw_read` was low). The tables are medians of three passes; GB/s is steadier than %.
- **PDL in a real chain.** Here the activations never change, so the wait never delays anything but the previous
  kernel's end. In the engine the producer is a norm or attention kernel, not another weight stream; how much of its
  tail a following matrix kernel can fill is measured in `lab/graph` for weight streams only.
- **Split tiles need zeroed outputs.** Stream-K adds split tiles with `atomicAdd`; the output must be zero first. The
  timed rows do not include that zeroing (one `cudaMemset` before each graph); the engine has to fold it into an earlier
  kernel or give each warp whole tiles.
- **Outputs are FP32.** BF16 outputs would halve the write traffic that costs the head 5-10% at N = 8-16; not measured.
- **The experts.** All N tokens go through the same 8 experts. Real routing gives every token its own 8 (up to 8 N
  different experts per window): more bytes, but the per-byte rate should be the same; not measured.
- **Data.** Random codes and scales, Gaussian activations. K1's error on real weights and real activations is not
  measured here (see `docs/spec/05-nvfp4.md` for published KLD figures).
- **K3F** was run at N = 1, 2 only; it matches K3 there (99-104%), so FMA is a choice, not a speed-up.
