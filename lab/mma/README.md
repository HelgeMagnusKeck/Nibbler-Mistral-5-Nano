# lab/mma - how the tensor-core instructions behave on this GPU

**Question.** What do the warp-level tensor-core instructions our kernels are built from compute on the N1X
(sm_121a, CUDA 13.5)? That means the fragment layouts, the nibble order, which scale byte each lane and selector
supplies, the special values and the rounding. And: how many of them does an SM execute per second, and what does it
cost to decode FP4 to f16 in registers (K3: W4 x A16)?

**Answer in one line.** The checkpoint's NVFP4 expert bytes go into `mxf4nvf4` exactly as stored: codes and scales,
subnormal scales included, with only `weight_scale_2` applied outside. Every layout is as the PTX manual says. Scale
words load as stored with 16-byte loads; code words need a load-time permutation ("fragment order") to load with
16-byte loads. Every kind issues one mma per 4 clocks per SM, so FP4 gets 4x the FLOPs of f16. That is about 55x what
the 283 GB/s weight stream needs, while K3 (decode to f16) reaches 5-8.5x.

Files (build with `build.cmd <name> lab/mma`, run through `tools\gpu.ps1`):

- `mma.cuh` holds the wrappers, one instruction each, inline PTX:
  - 16-bit mma: `mma_f16`, `mma_bf16` (m16n8k16, FP32 accumulate).
  - FP4 with NVFP4 scales: `mma_nvf4<TIDA,TIDB>` and `mma_nvf4_sel` (selectors in registers), kind::mxf4nvf4
    m16n8k64 with one UE4M3 scale per 16 values.
  - E2M1 x E4M3: `mma_mxf8_e2m1_e4m3<BIDA,TIDA,BIDB,TIDB>` and `_sel` (kind::mxf8f6f4 m16n8k32, UE8M0 scales), plus
    `mma_f8f6f4_e2m1_e4m3` without scales.
  - Helpers: `ldmatrix_x4/x2`, `e2m1x2_to_f16x2`, `e4m3x2_to_f16x2`, `hmul2`.
- `mma_probe.exe` (14 s) checks the semantics. Every expectation comes from a CPU emulation in the same program, and
  the program exits 1 on any mismatch. 46 CHECK lines, all ok, on 2026-12-07. OBS lines report what the manual leaves
  open.
- `mma_rate.exe [quick|fp8]` (23 s; fp8: 7 s) measures throughput and K3 (fp8: only the 8-bit spellings, below). It proves the K3 kernel against the CPU first, and every
  rate kernel's accumulators must end at exactly 0.

## Answers to the three design questions

1. **Can NVFP4 weights go into `mxf4nvf4` with no conversion? Yes.**
   - Codes: the two codes of a byte, with the lower index in the low nibble, as the checkpoint stores them.
   - Scales: the checkpoint's E4M3 scale bytes as stored. All are 0x01..0x7E, and UE4M3 reads them as the same
     value.
   - Subnormal scales 0x01..0x07 are applied exactly, as m x 2^-9. No repair is needed for the 498 blocks.
   - Outside the instruction: one FP32 multiply by `weight_scale_2` per output.
   - Proof on real data: the checkpoint's layer 9 expert 215 `gate_proj` (512 x 2048, 188 subnormal scale bytes)
     against 8 random NVFP4 activation columns matches the CPU's exact sum within 1.8e-8 of sum |p|.
   - The price: the activations must be NVFP4 too (E2M1 codes with UE4M3 per 16).
2. **Which byte layout gives 16-byte loads?**
   - Scales: as stored. `weight_scale` [rows][K/16] loads with one 16-byte load per lane per 8 steps of K (a step is
     64 values).
   - Codes: a permutation is needed. A 16-value block (8 bytes) must be split over lanes t and t+1 of one mma, so a
     lane can never use 16 contiguous stored bytes.
   - As stored, the codes take four 4-byte loads per lane per mma. These are fully coalesced: a quad reads 2 x 16
     contiguous bytes of each of its rows.
   - In "fragment order" (table below) they take one 16-byte load per lane per mma. Both forms were run and give
     bit-identical results.
3. **Can `mxf8f6f4` use per-16 E4M3 scales? No.**
   - Only `.ue8m0` with `scale_vec::1X` assembles: one power of two per row of A and per column of B, for all 32
     values of K.
   - ptxas rejects `.ue4m3` ("Incorrect instruction type") and `scale_vec::2X/4X` ("Illegal modifier").
   - NVFP4 weights through it would need one mma per 16-value block, with the other half zero, and an FP32 rescale.
   - Also, its ".e2m1" operand byte is really read as **E2M3 from bits 5..0** (table below). Codes must be shifted
     left by 2 with bits 1..0 clear.

## Fragment layouts (all proven by one-hot probes, binary K codes and random products)

Lane = 4g + t (g = lane >> 2, t = lane & 3). Elements are packed low bits first. The same for all forms:

| Operand | Register | Holds (16-bit: K = 16, 2 per reg) | 8-bit containers (K = 32, 4 per reg) | FP4 mxf4nvf4 (K = 64, 8 per reg) |
| --- | --- | --- | --- | --- |
| A | a0 | row g, K 2t..2t+1 | row g, K 4t..4t+3 | row g, K 8t..8t+7 |
| A | a1 | row g+8, same K | row g+8, same K | row g+8, same K |
| A | a2 | row g, K 8+2t..9+2t | row g, K 16+4t..19+4t | row g, K 32+8t..39+8t |
| A | a3 | row g+8, same K as a2 | row g+8, same K | row g+8, same K |
| B | b0 | column g, K 2t..2t+1 | column g, K 4t..4t+3 | column g, K 8t..8t+7 |
| B | b1 | column g, K 8+2t..9+2t | column g, K 16+4t..19+4t | column g, K 32+8t..39+8t |
| C/D | c0..c3 | (g, 2t), (g, 2t+1), (g+8, 2t), (g+8, 2t+1) | same | same |

- **Byte view.** In every form, a0 = bytes 4t..4t+3 and a2 = bytes 16+4t..19+4t of the 32-byte piece of row g (a1,
  a3: row g+8). B is the same for column g. So one loader serves bf16, 8-bit and FP4 rows alike.
- **Nibble order (FP4).** Nibble i of a register is element 8t+i. A little-endian word read at byte 4t of a row
  stored with "value 2j in the low nibble of byte j" is therefore exactly a0. This is the checkpoint's order.
- **ldmatrix.** `ldmatrix.x4` with lane l pointing at row (l & 7) + 8 ((l >> 3) & 1), byte 16 (l >> 4) of a
  16 x 32-byte tile yields a0..a3. `.x2` with row l & 7, byte 16 ((l >> 3) & 1) yields b0, b1. Checked with a
  padded row stride of 48.

**Scales.** All of the following were checked with one-hot doubled bytes and NaN (0x7F / 0xFF) in every lane that
must not be read. None of those lanes was read.

| Form | Scale register byte | Lanes that supply A scales | Lanes that supply B scales |
| --- | --- | --- | --- |
| mxf4nvf4 4X, UE4M3 | byte i scales K 16i..16i+15 | thread-id-a = 0: lane 4g -> row g, lane 4g+1 -> row g+8; = 1: lanes 4g+2 (row g), 4g+3 (row g+8) | lane 4g + thread-id-b -> column g |
| mxf8f6f4 1X, UE8M0 | byte byte-id scales all 32 K | as above | as above |

Selectors work as immediates and as 16-bit registers that change at run time, with bit-identical results.

**Weights as A, as stored**, for tile rows r0..r0+15 and step s (64 values). Code bytes are [rows][K/2]; scale bytes
are [rows][K/16], so a step's four scale bytes are one word.

| Lane (g, t) loads | Address | Size |
| --- | --- | --- |
| a0 / a1 | `W[r0+g][32s+4t]` / `W[r0+g+8][32s+4t]` | 4 B each |
| a2 / a3 | `W[r0+g][32s+16+4t]` / `W[r0+g+8][32s+16+4t]` | 4 B each |
| A scales, 8 steps s0..s0+7 | `SW[r0+g+8(t&1)][4 s0 + 16 (t>>1)]` -> words for steps s0+4(t>>1)+0..3 | 16 B |
| use at step s | thread-id-a = (s-s0)/4, scale word = (s-s0)%4 | |
| B (activations, token g) | b0 = `X[g][32s+4t]`, b1 = `X[g][32s+16+4t]` | 4 B each |
| B scales, 16 steps | `SX[g][4 s0 + 16 t]` -> steps s0+4t..s0+4t+3; thread-id-b = (s-s0)/4 | 16 B |

**Fragment order** (load-time permutation of the code bytes only, one copy): tile (16 rows, step s) is 512 bytes, and
lane l's 16 bytes at offset 16 l are {a0, a1, a2, a3} as above. The address is
`Wf + ((tile * (K/64) + s) * 32 + l) * 16`.

## Numbers: formats and rounding (mma_probe OBS)

- **Special scale bytes, mxf4nvf4.** UE4M3 0x00..0x7E equal E4M3, subnormals exact (on codes 6 and 0.5, A and B
  side). 0x7F gives NaN. 0x80..0xFE act as `byte & 0x7F`: the top bit is ignored, as the manual's "padded" wording
  suggests. 0xFF gives NaN.
- **UE8M0** 0x00..0xFE equals 2^(b-127) (0x00 is 2^-127, not 0), and 0xFF gives NaN.
- **E4M3** activations: all 254 non-NaN bytes are exact, subnormals included. 0x7F and 0xFF give NaN.
- **E2M1** (mxf4nvf4): all 256 code pairs are exact, and -0 acts as 0.
- **mxf8f6f4 ".e2m1" byte.** The value is E2M3 of bits 5..0: bit 5 sign, bits 4..3 exponent, bits 2..0 mantissa,
  0.125 steps up to 7.5. Bits 7..6 are ignored. E2M1 << 2 gives the right value only with bits 1..0 = 0. The manual's
  "central 4 bits with padding" holds for bits 7..6 only.
- **f16 / bf16 inputs.** Subnormal inputs are kept (f16 2^-20, bf16 2^-130). FP32 subnormal results and C are kept
  (2^-140). inf x 1 gives inf; inf x 0 gives NaN.
- **Rounding of the result: toward zero (truncation), for every kind.**
  - C = 2^23 plus one product gives exactly the truncation column for p = 0.75, 0.5, 0.25, -0.25, -0.5, -0.75, 1.5.
  - 2^g + 1 loses the 1 from g = 24 on.
  - Random sums equal round-to-nearest of the exact sum only 50-82% of the time. The maximum error is 3.9 x 2^-24 of
    sum |p| (mxf4nvf4: 1.9).
- **Products are summed before C is added.** C = 2^23 plus K products of 0.25 gives exactly +K/4.
- **Internal width.**
  - f16 / bf16: in +2^g - 2^g + 1 the 1 survives up to g = 25 and is lost from g = 26. The products are aligned to
    the largest one with about 25 fraction bits.
  - mxf4nvf4: the 1 survives every gap tested, up to 34 (which includes the scales).
  - mxf8f6f4: survives every gap tested, up to 20 (the format's reach).
  - Products of two f16 or two bf16 values are exact (500 of 500).
- **Window independence.** No output bit of a column changed when the other 7 columns (or 15 rows) changed: 0 of
  24,000 each. Two runs are bit-identical. A token's result does not depend on the rest of its window.

## Numbers: throughput (mma_rate, 2026-12-07)

The raw read ceiling of the same run is 283.7 GB/s. The FP4 weight stream, as operand A with 576 bytes per 16 x 64
step, therefore needs 1.03e7 steps/s/SM. "x need" below compares the instruction's K-work to that.

| Kind | 1 warp/SM | 2 | 4 | 8 | 32 | mma/clk/SM (>= 4 warps) | best TFLOPS | x need |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mxf4nvf4 m16n8k64 | 1.58e8 | 3.14e8 | 6.14e8 | 5.89e8 | 5.55e8 | 0.248-0.250 | 483 | 55-60 |
| f16 m16n8k16 | 1.58e8 | 3.15e8 | 6.27e8 | 6.31e8 | 6.14e8 | 0.248-0.250 | 124 | 15 |
| bf16 m16n8k16 | 1.58e8 | 2.92e8 | 5.00e8 | 4.77e8 | 5.12e8 | 0.248-0.250 | 98 | 12 |
| mxf8f6f4 e2m1 x e4m3 k32 | 1.54e8 | 2.69e8 | 4.30e8 | 4.46e8 | 4.29e8 | 0.248-0.250 | 176 | 21 |
| f8f6f4 (no scales) k32 | 1.56e8 | 2.80e8 | 4.45e8 | 4.44e8 | 4.24e8 | 0.240-0.250 | 175 | 21 |

The cells are mma per second per SM, with 4 independent accumulator chains per warp. Multiply by 48 for the whole
GPU (mxf4nvf4 peak 2.95e10 mma/s).

- **One rule covers every kind: one mma per 16 clocks per warp scheduler** (0.0625/clk with 1 warp, 0.25/clk with 4
  or more warps per SM).
  - The kinds differ in mma/s only through the clock. clock64 against event time read 2.5 GHz in the f16/FP4 runs
    and 1.7-2.0 GHz in the later bf16/mxf8 runs, apparently throttling under sustained load. Compare kinds by mma/clk.
  - The scaled FP4 mma is not slower than the unscaled kinds, and mxf8f6f4 is not slower than f8f6f4.
- **Latency.** 1 warp with 1 chain reaches 0.034 mma/clk, so a dependent mma takes about 29 clocks. 2 chains with 4
  warps already reach 0.233.

**K3: W4 x A16.** One step = 16 rows x 64 values x 8 tokens, in registers. It is 16 byte decodes, 16 `mul.f16x2` by
the scale, 2 scale conversions plus 5 `prmt`, and 4 f16 mma. It also contains 6 extra cheap ops per step, so that the
compiler cannot hoist the decode.

| Decode | best steps/s/SM | steps/clk/SM | vs mxf4nvf4 | x need |
| --- | --- | --- | --- | --- |
| `cvt.rn.f16x2.e2m1x2` (16 warps/SM, 1 tile per warp) | 8.76e7 | 0.053 | 0.14 | 8.5 |
| byte -> f16x2 table, 1 KB in shared memory (16 warps, 1 tile) | 5.18e7 | 0.031 | 0.08 | 5.0 |
| table replicated per lane, 32 KB, conflict-free (32 warps, 2 tiles) | 4.79e7 | 0.031 | 0.08 | 4.7 |
| 1 KB table, 2 tiles per warp (4-32 warps) | 3.6-4.0e7 | 0.020 | 0.06 | 3.5-3.9 |

At the memory limit, K3 with `cvt` keeps the SM about 12% busy and the 1 KB table about 20%. mxf4nvf4 as stored
needs about 2%. K3 matches the CPU within 1.0e-6 of sum |p|. Its bound is 7.6e-6, because 64 chained f16 mma each
truncate.

## 8-bit spellings (mma_rate fp8, 2026-12-09)

The question: does `kind::mxf8f6f4.block_scale` with a unit scale run at 2x plain e4m3 mma (a claim of the Flux
engine)? No. Every spelling of E4M3 x E4M3 m16n8k32 issues 0.24-0.25 mma/clk/SM, like f16 m16n8k16, so 8-bit is 2x
the f16 FLOPs whichever spelling (4 chains, 4 / 8 / 16 warps per SM, two rounds; the TFLOPS differ by the clock):

| Kind | TFLOPS | mma/clk/SM |
| --- | --- | --- |
| f16 m16n8k16 | 121-125 | 0.242-0.250 |
| e4m3 x e4m3 k32, no kind | 221-242 | 0.242-0.250 |
| kind::f8f6f4 e4m3 k32 | 221-229 | 0.248-0.250 |
| kind::mxf8f6f4.block_scale e4m3 k32, UE8M0 0x7F | 215-228 | 0.241-0.250 |
| kind::mxf8f6f4 e2m1 x e4m3 k32 | 226-233 | 0.237-0.250 |
| mxf4nvf4 m16n8k64 | 471-482 | 0.248-0.250 |

## Rejected or corrected along the way

- **The table decode is not faster than the conversion instruction.** It is 1.7x slower. Replicating the table per
  lane, which removes bank conflicts, did not help.
- **"Padding" bits of the mxf8f6f4 E2M1 container are not ignored** (the manual and doc 10 say they are). Bits 1..0
  are mantissa bits of E2M3. My first emulation (bits 5..2 only) disagreed on 91% of outputs with random padding.
- A tolerance of 1e-6 x sum |p| was too tight for 64 chained f16 mma, because they truncate. The K3 bound scales with
  the chain.
- `-arch=sm_121a` was not used. The project's `--generate-code ... sm_121a` builds the one image that holds these
  forms (doc 10, 2.1).

## Still uncertain

- **Rates are for operands in registers.** Loads, `ldmatrix` and the decode's register pressure inside a real
  streaming kernel are not measured here (H5, H6, H9 of `docs/spec/10-gpu-instructions.md`).
- **The clock varied 1.5-2.6 GHz between runs.** mma/clk is stable; absolute mma/s are good to about +-20%.
- **"Rounds toward zero" comes from the cases tested.** The exact internal algorithm (alignment width, sticky bits)
  is only bracketed: about 25 bits for f16/bf16, at least 34 for mxf4nvf4.
- **Behaviour on real data.** Only one real checkpoint matrix was run (gate of L9 E215). The other 498-block
  tensors are not run, but they rely on the same subnormal path that passed.
- **Not covered.** mxf4nvf4 with UE8M0 scales, kind::mxf4, the sparse `mma.sp` forms and the FP16 accumulator.
- **mxf8f6f4 swapped orientation.** E4M3 as A with E2M1 weights as B was not run.
