# GPU instructions and kernel techniques for sm_121a

Research notes for the engine's designers (key `10-gpu-instructions`, written 2026-12-07). Topic: what the N1X GPU
(Blackwell, compute capability 12.1, target `sm_121a`, CUDA 13.5) offers for multiplying 4-bit and 8-bit weights with
small batches of activations, and for streaming weights at the memory limit.

What was done: the PTX manual, CUTLASS, the CUDA 13.5 headers, Basalt and Strata were read; 129 small files (124 with
one instruction form each, 5 that test a compiler macro) were compiled with this machine's nvcc 13.5 for three targets
(the assembler accepts a form or rejects it), and 14 more for the project's target only; all 2.0 billion block-scale
bytes of the checkpoint were scanned on the CPU. What was not done: nothing ran on the GPU and no CUDA context was
created. So this file says which instructions exist, what the manual says they compute and where every operand byte
has to sit. It does not say how fast any of them is on this machine, nor what the hardware does where the manual is
silent. Those are the experiments of section 3. No server was started or stopped.

## How to read the citations

- `PTX:n` is line n of `<ref>/web/ptx-isa/ptx-index.txt`, my text conversion of NVIDIA's PTX ISA 9.5
  manual, https://docs.nvidia.com/cuda/parallel-thread-execution/index.html (the page as downloaded is
  `ptx-index.html` in the same folder, its figures are in `_images/`).
- `CUT/<file>:n` is NVIDIA CUTLASS, branch main, fetched 2026-12-07 from
  `https://raw.githubusercontent.com/NVIDIA/cutlass/main/<path>` into `<ref>/web/cutlass/`; the
  local file name is the path with `/` replaced by `_`.
- `TK/<file>:n` is the CUDA 13.5 toolkit, `%ProgramFiles%/NVIDIA GPU Computing Toolkit/CUDA/v13.5/`.
- `B/<path>:n` is Basalt 0.7.1, `<basalt>-0.7.1/`. `S/<path>:n` is Strata,
  `<dev>/Strata/`.
- `MO:n` is `nvfp4_tensor.py` of NVIDIA Model Optimizer, the tool that wrote the checkpoint's 4-bit tensors:
  `<ref>/web/modelopt/src-56e8d564/modelopt/torch/quantization/qtensor/nvfp4_tensor.py`.
- `E/<path>:n` is this project, `<dev>/Nibbler/`. A bare name such as
  `05-nvfp4.md` is a sibling file in `docs/spec/`; those are cited by section because their lines may still move.
- Text in "double quotes" is copied from the cited place.
- `[C]`, `[C2]`..`[C5]`, `[N0]`..`[N4]` mean "measured here" with the command in the table below. `X` is my scratch
  folder `<ref>/scratch/10-gpu-instructions/`, `PY` is
  `<basalt>/.venv/Scripts/python.exe -I`, `TSV` is `E/docs/spec/tensors-main.tsv` and `CKPT` is
  `<models>/RadixArk-Qwen4-35B-A3B-NVFP4`.

How sure: **high** = the manual says it and the assembler here agrees, or it was measured here; **medium** = one
source only, or my reading of a layout formula that only a run on the GPU can prove; **low** = my inference, and the
text says from what. "Derived" marks my arithmetic on cited numbers. UNVERIFIED marks what I only remember.

| Tag | Command | What it gives |
| --- | --- | --- |
| C | `cmd.exe /c X\ptxcheck\run.cmd 121a`, then `... run.cmd 121 121f` (outputs `X/ptxcheck/result_121a.txt`, `result_121_121f.txt`; 158 s and 272 s) | `gen_check.py` writes one `.cu` file per instruction form (my own inline-PTX wrappers, kept in `X/ptxcheck/out/`) and compiles each with `nvcc --generate-code=arch=compute_121a,code=[sm_121a] -std=c++20 -O3 -c`. IDs such as A01 name lines of the result files. "Accepted" means that ptxas of CUDA 13.5 assembles the form for that target. It does not prove that the form runs correctly. |
| C2 | `cmd.exe /c X\ptxcheck\run.cmd arch=sm_121a --only=A01 --only=M0` (output `result_arch_shorthand.txt`); `X\ptxcheck\dry.cmd --dryrun -arch=sm_121a -std=c++20 -O3 -c out\A01.cu`, and the same with the project's flags (outputs `result_dryrun_arch.txt`, `result_dryrun_project_flags.txt`) | what the `-arch=sm_121a` shorthand builds |
| C3 | `X\ptxcheck\dry.cmd --generate-code=arch=compute_121a,code=[sm_121a] -std=c++20 -O3 -ptx out\<id>.cu -o out\<id>.ptx` for A01, A02, E07, X01 | the PTX that nvcc emits: its header, how selectors are passed, what the load intrinsics become |
| C4 | `X\ptxcheck\dry.cmd --generate-code=arch=compute_121a,code=[sm_121a] -std=c++20 -O3 -c out/X02.cu` and the same for `out/X03.cu` and `out/DOC1.cu` (output `result_extra.txt`) | `__builtin_prefetch` does not exist under nvcc with the MSVC host; `griddepcontrol` assembles; the examples of 2.9 compile |
| C5 | the same command for `out/S01.cu` to `out/S09.cu` and `out/X05.cu`, and once with `-ptx` for `X05.cu` (output `result_stores.txt`) | which store forms assemble; what the store intrinsics become |
| N0 | `PY X/scan_scales.py TSV CKPT` (output `X/result_scan_sample.txt`) | file offsets of all 4-bit tensors; code histogram of a sample of 96 tensors |
| N1 | `PY X/scan_scales_all.py TSV CKPT` (output `X/result_scan_scales_all.txt`; 3.4 s) | every block-scale byte of the checkpoint |
| N2 | `PY X/scan_subnormal_blocks.py TSV CKPT` (output `X/result_scan_subnormal_blocks.txt`) | the blocks whose scale byte is below 0x08 |
| N3 | `PY X/exact_products.py` (output `X/result_exact_products.txt`; pure arithmetic) | exactness of code x scale in 16-bit floats; the largest integer sums |
| N4 | `PY X/rewrite_subnormal.py` (output `X/result_rewrite_subnormal.txt`; pure arithmetic) | an exact normal-scale form for the blocks of N2 |

Notation used throughout: a warp has 32 lanes; `g = lane >> 2` (0..7) is the lane's quad and `t = lane % 4` its place
in the quad (the manual's `groupID` and `threadID_in_group`). M, N, K are the mma's rows, columns and inner
dimension. "Weights as A" means the weight matrix supplies the 16 rows and the activations the 8 columns.

## 1. Summary: the ten facts that matter most

1. FP4 times FP4 with block scales in hardware exists here: `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3` multiplies 16 rows x 64 values by 64 values x 8 columns, applies one UE4M3 scale per 16 values on both sides and adds into FP32 (PTX:35451-35455, PTX:32222; assembles for sm_121a, [C] A01-A03).
2. The checkpoint's expert tensors have that instruction's operand format as stored (by the manual; no reference engine feeds them that way, Basalt and Strata both repack them first, 2.4): codes two per byte with the lower index in the low nibble, one E4M3 scale byte per 16 values, no scale byte with the sign bit or the value 0x7F among 2.0 billion; only `weight_scale_2`, one FP32 number per matrix, stays outside (2.4, [N1]). The catch: 498 blocks have subnormal scale bytes, and the manual leaves the handling of subnormal inputs open.
3. That path needs both operands in FP4: a 4-bit operand meets an 8-bit one only at K = 32, with every code moved into its own byte and at most one power-of-two scale per 32 values, and no tensor-core form multiplies 4-bit or 8-bit data with 16-bit data (2.5; [C] A13, B06, B13, B14, C13, C15 rejected).
4. FP4 activations are one of the two forms the reference runtime uses for this checkpoint and the one its `input_scale` tensors exist for, but Basalt measured a quality loss with them in decode and decodes the weights to 16-bit floats instead: one conversion instruction per code byte and one multiply by the scale, exact because code x scale needs at most 6 significant bits (`05-nvfp4.md` 4.4; `B/docs/precision/qwen4-35b-a3b.md:65-67`; 2.6; [N3]).
5. Every full-size mma (4-bit at K = 64, 8-bit at K = 32, 16-bit at K = 16) produces 16 x 8 outputs and takes 512 bytes of operand A (256 of operand B) in the same places whatever the element width (the manual also has half-size forms with 256 bytes of A, 8-bit at K = 16 and 16-bit at K = 8, and older 8 x 8 shapes, PTX:35415-35489): lane (g, t) holds bytes 4t..4t+3 and 16+4t..19+4t of the 32-byte pieces of rows g and g + 8 (2.3; derived from PTX:34576-35117).
6. So the memory stream, not the tensor cores, should set the pace: 272 GB/s feed 11 million mma per SM per second when weights are operand A (22 million when they are operand B), and a decode window of fewer than 8 tokens leaves output columns idle (derived from `E/AGENTS.md:64`; the mma rate of this GPU is not measured: H1).
7. 4.3 of the 4.84 GiB read per decoded token are BF16; BF16, int8 and E4M3 rows each have a tensor-core form that takes them as stored (bf16 at K = 16 into FP32, s8 at K = 32 into exact int32, e4m3 at K = 16 or 32), and only the activations have to be laid out to match (`E/AGENTS.md:61-63`; 2.2, 2.6).
8. For streaming, the assembler accepts 32-byte loads per thread with L1 bypass and L2 eviction hints, `cp.async` (4, 8, 16 bytes), `cp.async.bulk` with an mbarrier (kilobytes per instruction), bulk L2 prefetch, `ldmatrix`, and 100 KB of shared memory per block; which of them keeps 272 GB/s when the bytes must end up in mma fragments is not measured (2.7; H5).
9. Not on this GPU: tensor memory and `tcgen05`, `wgmma`, packed FP8/FP4 arithmetic outside mma, the packed mixed-precision fma; ptxas rejects each of them for sm_121a (2.8; [C] H01, H02, D17, D18).
10. Build facts: these instructions are reachable with control over lanes and loads only through inline PTX (the toolkit's tile header declares a block-scaled product, not tried: 2.9); they need the `a` or `f` target; the project's flags build only the `a` image, while the `-arch=sm_121a` shorthand also builds a plain sm_121 image that fails on them; and an accepted form is not a tested form (Basalt notes one that assembles and traps on sm_120) (2.1, 2.9; [C], [C2]).

## 2. Findings

### 2.1 Target and toolchain

- **Device and build.** Compute capability 12.1, 48 SMs (`E/AGENTS.md:5-6`). The project compiles device code with
  `--generate-code=arch=compute_121a,code=[sm_121a]` (CMake's `121a-real`, `E/CMakeLists.txt:3-4`; the generated
  command line is `E/build/main/build.ninja:85`). `nvcc --version` prints "Cuda compilation tools, release 13.5,
  V13.5.37". The PTX it emits starts with `.version 9.5` and `.target sm_121a` [C3]. Sure: high.
- **Three flavours of the target.** "Target architectures with suffix "a", such as sm_90a, include
  architecture-specific features that are supported on the specified architecture only", and "Family-specific
  features can be used with f-targets as well as a-targets of later generation devices in the same family"; the
  sm_12x family is "sm_120f, sm_121f, future targets" (PTX:50266-50300). Measured [C]: of the 129 checks `sm_121a`
  passes 98 (two of the 31 failures are macro tests that have to fail, M02 and M05), `sm_121f` the same ones except
  the test of the macro `__CUDA_ARCH_SPECIFIC__` (M03), plain `sm_121` 65. Sure: high.
- **What the plain target lacks** [C]: every block-scaled mma ("Instruction 'mma with block scale' not supported on
  .target 'sm_121'"), every mma with a 4-bit or 6-bit float type, all conversions from or to E2M1 (D01, D02,
  D06-D08), `cvt.rn.bf16x2.e4m3x2` (D04), `cvt.rn.bf16x2.ue8m0x2` (D05), `cvt.rn.satfinite.e4m3x2.bf16x2` (D10),
  `sub.s8x4` (D21), `ldmatrix` in the shapes m16n16 and m8n16 with its 4-bit and 6-bit unpacking (G03, G04, G06-G09)
  and `stmatrix` m16n8 (G12). The plain target keeps the unscaled FP8 mma (B09-B11), the f16, bf16 and integer mma,
  `cvt.rn.f16x2.e4m3x2` (D03) and every load, copy and prefetch of 2.7. Sure: high.
- **Macros.** With the project's flags the compiler sees `__CUDA_ARCH__ == 1210`, `__CUDA_ARCH_SPECIFIC__ == 1210`,
  `__CUDA_ARCH_FAMILY_SPECIFIC__ == 1210` (not 1200) and `__CUDA_ARCH_FEAT_SM121_ALL` ([C] M01-M05, [C2]). Sure: high.
- **The `-arch=sm_121a` shorthand builds two images.** `nvcc --dryrun -arch=sm_121a` shows a second pass
  `ptxas -arch=compute_121` without the specific macros, and the object then holds `kind=ptx,sm=121`,
  `kind=ptx,sm=121a` and `kind=elf,sm=121a`. In that pass the block-scaled mma fails ("not supported on .target
  'sm_121'") unless the code is guarded with `__CUDA_ARCH_SPECIFIC__`. With the project's flags there is one pass and
  one image, `kind=elf,sm=121a` [C2]. Sure: high. Consequence: keep the `--generate-code` form; no guards are needed.
- **No disassembler here.** `TK/bin` holds `nvcc`, `ptxas`, `cudafe++`, `fatbinary`, `nvlink`, `bin2c` and the device
  query tool; there is no `cuobjdump` and no `nvdisasm` (directory listing). The machine code behind a PTX form could
  not be inspected, so what an instruction costs has to be measured. Sure: high.
- **Compiler versions matter for these targets.** Basalt: `cvt.rn.bf16x2.e4m3x2` and `cvt.rn.bf16x2.e2m1x2` "need PTX
  ISA 9.2, CUDA 13.2: the ptxas of CUDA 13.0 and 13.1 rejects them" (`B/include/basalt/kernels/narrow_bf16.cuh:4-5`);
  here both assemble (D02, D04). Strata's build script warns "CUDA 13.2.0 / 13.2.1 miscompiled the engine for sm_120
  (13.2.2 is fixed" and says of every other 13.x that it "has not been tried for this build; 13.0 is the release
  toolkit" (`S/engine/spark/build_engine.sh:41-43`). Sure: medium (their statements, not checked here). Whether 13.5
  generates correct code for our kernels is shown only by our own correctness tests.

### 2.2 Tensor-core forms for FP4 and FP8 data

All are `mma.sync.aligned`: the 32 threads of a warp execute the instruction together and compute one product
"D = A*B+C, where the A matrix is MxK, the B matrix is KxN, and the C and D matrices are MxN" (PTX:35493-35494).
M = 16 and N = 8 in every form below. Syntax: PTX:35426-35462. Valid kinds, scale types and scale counts:
PTX:32239-32320 (Tables 44 and 45). Shapes per element type: PTX:31604-31990. Accumulator types: PTX:32116-32210.
The last column is [C].

| # | Form, after `mma.sync.aligned.` | K | A and B elements | Accumulator | Scale applied by the instruction | Packing of 4-bit elements | Accepted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3` | 64 | E2M1 both | FP32 | one UE4M3 per 16 values: 4 per row of A, 4 per column of B | 8 codes in a 32-bit register, no padding | A01-A03, A17 |
| 2 | the same with `scale_vec::2X` and `.ue8m0` | 64 | E2M1 both | FP32 | one UE8M0 (a power of two) per 32 values | as 1 | A04, A05 |
| 3 | the same with `scale_vec::4X` and `.ue8m0` | 64 | E2M1 both | FP32 | one UE8M0 per 16 values | as 1 | A06 |
| 4 | `kind::mxf4.block_scale.scale_vec::2X.m16n8k64 ... .ue8m0` (`scale_vec::2X` may be left out) | 64 | E2M1 both | FP32 | one UE8M0 per 32 values | as 1 | A10, A11 |
| 5 | `kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.X.Y.f32.ue8m0` (`scale_vec::1X` may be left out) | 32 | X and Y any of E4M3, E5M2, E3M2, E2M3, E2M1 | FP32 | one UE8M0 per row of A and one per column of B, for all 32 values | one element per byte, E2M1 in bits 5..2 | B01-B04 |
| 6 | `kind::f8f6f4.m16n8k32.row.col.D.X.Y.D` | 32 | as 5 | FP32 or FP16 | none | as 5 | B07, B08 |
| 7 | `m16n8k32.row.col.D.X.Y.D`, no kind | 32 | E4M3 or E5M2 | FP32 (tested), FP16 (manual) | none | - | B09 |
| 8 | `m16n8k16.row.col.D.X.Y.D`, no kind | 16 | E4M3 or E5M2 | FP32 (tested), FP16 (manual) | none | - | B10, B11 |

- **What the scaled forms compute.** "D = (A * scale_A) * (B * scale_B) + C", where "each row of matrix A is divided
  into SFA_N number of chunks and each chunk of a row is multiplied with the corresponding element" of scale_A, and
  each column of B likewise with scale_B (PTX:32222-32228). Sure: high.
- **Precision.** "Element-wise multiplication of matrix A and B is performed with specified precision. Accumulation
  of the intermediate values is performed with at least single precision." and "The accumulation order, rounding,
  and handling of subnormal inputs are unspecified." (PTX:35571-35574). So a result need not equal a CPU sum taken
  in some chosen order bit for bit, and what happens to a subnormal scale is not promised. Sure: high (that it is
  unspecified).
- **The formats.** E2M1: "4-bit floating point format with 2 bits for exponent and 1 bit for mantissa. The e2m1
  encoding does not support infinity and NaN" (PTX:3525-3526). UE4M3: "7-bit unsigned floating-point format with 4
  bits for exponent and 3 bits for mantissa", "NaN value is limited to 0x7f", held in a byte "having MSB bit padded
  with zero" (PTX:3555-3558). UE8M0: "8 bits for exponent and 0 bits for mantissa", "NaN value is limited to 0xff"
  (PTX:3548-3549); its byte 0x7F is the value 1 ("0x7f7f, that is, assumed as value 1 for both input scale
  factors", PTX:20448). E4M3: "does not support infinity and NaN values are limited to 0x7f and 0xff"
  (PTX:3505-3507). The value tables are in `05-nvfp4.md` 4.1. Sure: high.
- **Requirements.** ".e4m3 and .e5m2 alternate floating point type mma operation requires sm_89 or higher."; the
  4-bit and 6-bit types need "sm_120a and is supported on sm_120f from PTX ISA version 8.8"; ".kind, .block_scale,
  .scale_vec_size qualifier requires sm_120a and are supported on sm_120f or higher in the same family"
  (PTX:35722-35728). `scale_vec::4X` with UE8M0 "is introduced in PTX ISA version 9.1" (PTX:35675). For
  `kind::mxf4nvf4` "it is mandatory to provide valid .scale_vec_size" (PTX:35507; A09 rejected). Sure: high.
- **Qualifier order.** The kind may stand before the shape (CUTLASS's spelling,
  `CUT/include_cute_arch_mma_sm120.hpp:3216`) or after `row.col` (the manual's); both assemble (A01, A02; B01, B02).
- **CUTLASS agrees.** Its sm_120 header wraps forms 1, 2, 3, 5 and 6 and nothing else for narrow floats
  (`CUT/include_cute_arch_mma_sm120.hpp:3137`, `:3159`, `:3216`, `:1809`, `:70`), and its configuration enables them
  for SM120, SM120A, SM121 and SM121A alike (`CUT/include_cute_arch_config.hpp:158-176`). Sure: high.
- **Rejected for sm_121a** [C], each with ptxas' own message in `result_121a.txt`: `mxf4nvf4` with 2X UE4M3 (A07),
  with 1X (A08), at K = 32 (A16), with an FP16 accumulator (A14), with an 8-bit B operand (A13); `mxf4` with UE4M3
  (A12); E2M1 at K = 64 without a kind (A15); `mxf8f6f4` with 2X (B05) or with UE4M3 scales (B06); `f8f6f4` at K = 64
  (B15); E2M1 x E4M3 at K = 32 without a kind (B12); any pair of an 8-bit or 4-bit type with bf16 (B13, B14, C15);
  f16 x bf16 (C05); s4 x s8 (C13); s8 at K = 64 (C14); s8 into FP32 (C16).
- **The classic forms, for comparison** (accepted: C01-C04, C06-C12): bf16 x bf16 at K = 16 or 8 into FP32; f16 x f16
  at K = 16 into FP32 or FP16; s8 or u8 at K = 16 or 32 into int32, wrapping or saturating; s4 or u4 at K = 64 into
  int32 (K = 32 is in the manual's list too, PTX:31816-31825; not compiled). The 4-bit integer forms take
  two's-complement nibbles, which E2M1 codes are not. ptxas accepts u4 x s4 (C12) although the manual's type table
  says "both .u4 or both .s4" (PTX:32198); the syntax lists the two types separately (PTX:35479-35482).
- **Sparse variants exist**: `mma.sp` takes `kind::mxf4nvf4` and `kind::mxf4` on "sm_120a" and "sm_121a"
  (PTX:37647-37651). They need a weight matrix
  with two zeros in every four values; ours is not. Not followed further.

### 2.3 Where every byte sits: fragment layouts

Each lane hands the instruction its share (the "fragment") of A, B and C in 32-bit registers. The manual gives the
position of every element by formula; in the tables below these are written out for lane (g, t). Element i of a
register sits at the low end first (table header "Elements (low to high)", for example PTX:35085-35100).

Operand A (M x K):

| Form | Registers | reg 0 | reg 1 | reg 2 | reg 3 | Source |
| --- | --- | --- | --- | --- | --- | --- |
| K = 64, 4-bit (forms 1-4, s4, u4) | 4 with 8 elements | row g, K 8t..8t+7 | row g+8, K 8t..8t+7 | row g, K 32+8t..39+8t | row g+8, K 32+8t..39+8t | PTX:35079-35118 |
| K = 32, one element per byte (forms 5-7, s8, u8) | 4 with 4 elements | row g, K 4t..4t+3 | row g+8, K 4t..4t+3 | row g, K 16+4t..19+4t | row g+8, K 16+4t..19+4t | PTX:34899-34943 |
| K = 16, 16-bit (f16, bf16) | 4 with 2 elements | row g, K 2t, 2t+1 | row g+8, K 2t, 2t+1 | row g, K 8+2t, 9+2t | row g+8, K 8+2t, 9+2t | PTX:34547-34580 |
| K = 16, 8-bit (form 8, s8, u8) | 2 with 4 elements | row g, K 4t..4t+3 | row g+8, K 4t..4t+3 | - | - | PTX:34729-34769 |

Operand B (K x N); a lane always holds column g:

| Form | Registers | reg 0 | reg 1 | Source |
| --- | --- | --- | --- | --- |
| K = 64, 4-bit | 2 with 8 elements | K 8t..8t+7 | K 32+8t..39+8t | PTX:35120-35161 |
| K = 32, one element per byte | 2 with 4 elements | K 4t..4t+3 | K 16+4t..19+4t | PTX:34945-35022 |
| K = 16, 16-bit | 2 with 2 elements | K 2t, 2t+1 | K 8+2t, 9+2t | PTX:34614-34646 |
| K = 16, 8-bit | 1 with 4 elements | K 4t..4t+3 | - | PTX:34771-34808 |

Accumulators C and D, the same in all these shapes: four values per lane, c0 = (row g, column 2t), c1 = (row g,
column 2t+1), c2 = (row g+8, column 2t), c3 = (row g+8, column 2t+1) (PTX:34716-34719, PTX:34852-34855,
PTX:35066-35069, PTX:35197-35200). With an FP16 accumulator the four values sit in two registers. With weights as A
a lane therefore ends with the sums of two weight rows for two tokens. Sure: high.

**The byte view (derived).** In the three full shapes the A operand of one mma is the same 16 rows x 32 bytes, and
lane (g, t) holds the same four little-endian 32-bit words whatever the element width:

```
reg 0 = bytes  4t ..  4t+3 of row g      reg 1 = the same bytes of row g + 8
reg 2 = bytes 16+4t .. 19+4t of row g    reg 3 = the same bytes of row g + 8
```

Operand B is 8 columns x 32 bytes: lane (g, t) holds bytes 4t..4t+3 (reg 0) and 16+4t..19+4t (reg 1) of column g.
Consequences: one way of loading serves 4-bit, 8-bit and 16-bit weights, only the instruction differs; a quad
holds two whole 32-byte row pieces; in this order of K a single lane never holds more than 4 contiguous bytes of a
row. Where no block scale ties 16 neighbours together (bf16, s8, E4M3 without scales) the order of K is ours to
choose, as long as both operands use the same one (H8). With block scales it is not: the two lanes that share a
chunk of 16 values must hold the two halves of one stored block. Sure: medium (my reading of the formulas; the
first test of H2 proves or kills it).

**Scale fragments (forms 1-5).** Each lane passes one 32-bit register per side and two selectors:
`..., scale-a-data, {byte-id-a, thread-id-a}, scale-b-data, {byte-id-b, thread-id-b}` (PTX:35451). "The operands
scale-a-data, scale-b-data are of type .b32. The operands byte-id-a, thread-id-a, byte-id-b, thread-id-b are
unsigned 16-bit integer values." (PTX:35524-35525).

- Shapes: scale_A is M x 1, M x 2 or M x 4 and scale_B is 1 x N, 2 x N or 4 x N for 1X, 2X and 4X (PTX:32239-32268).
- Which bytes: with 4X "All four bytes within scale-a-data and scale-b-data contribute the values. Hence, byte-id-a,
  byte-id-b must be zero."; with 2X one byte pair, "The value of 0 selects lower two bytes whereas value of 2
  selects upper two bytes"; with 1X the one byte named by the byte id (PTX:32356-32370). Figure 48 names the bytes SF0
  (bits 7..0) to SF3 (bits 31..24) (`_images/mma-scaling-byte-id-selection.png`). I read SF0 as the scale of the
  first chunk of K (values 0..15 at 4X), which is also how Basalt and Strata fill the register: four consecutive
  scale bytes as one 32-bit word (`B/src/prefill/moe_fp4.cu:627`, `S/engine/src/prefill/moe_fp4_tc.cu:372`).
- Which lanes, scale_A: "when thread-id-a set to 0, thread-pair satisfying: %laneid % 4 == 0 or 1 provides the SF_A.
  In contrast when thread-id-a set to 1, thread-pair satisfying: %laneid % 4 == 2 or 3" (PTX:32335-32340). Which lane
  of the pair carries which rows the text does not say, and Figure 46
  (`_images/mma-scaling-thread-id-a-selection.png`) shows two stacked blocks of 8 rows without naming the lane of
  each, so the manual alone does not settle it. The assignment used here (in quad g the first lane of the pair
  carries row g, the second row g + 8) rests on three code bases that agree: CUTLASS
  (`CUT/include_cute_atom_mma_traits_sm120.hpp:158-159`, "Effectively 16 threads"), Basalt
  (`B/src/prefill/moe_fp4.cu:582`, row = `((lane & 1) << 3) | (lane >> 2)`) and Strata
  (`S/engine/src/prefill/moe_fp4_tc.cu:222`).
- Which lanes, scale_B: "each thread satisfying: %laneid % 4 == thread-id-b provides the SF_B" (PTX:32344-32346);
  that lane of quad g carries column g (Figure 47; `CUT/include_cute_atom_mma_traits_sm120.hpp:161-162`,
  "Effectively 8 threads").
- How the operands are written: each scale operand is one 32-bit register without braces, each selector pair is
  `{byte-id, thread-id}`, and the manual's own examples declare the selectors as registers (`.reg .u16`) and not as
  constants (PTX:35979-36031). So a selector may be a run-time value; H7 relies on that.
- Valid selector values (PTX:32376-32420, Table 46): byte id 0..3 at 1X, 0 or 2 at 2X, 0 at 4X; thread-id-a 0 or 1;
  thread-id-b 0..3; "Any other value results in undefined behavior." ptxas checks the byte id at 4X (A18: "unexpected
  value '1', expected to be 0") and accepts thread ids 1 and 3 (A17).
- Selectors can be written as literals (`{0,0}`, A02) or passed in 16-bit registers (A01; nvcc then emits
  `mov.b16 %rs1, 0` and `{%rs1,%rs1}` [C3]). Whether they may change at run time was not tested.

So for form 1 and one mma: the scale-a register of lane 4g is the four scale bytes of row g for this step of 64
values, byte i for values 16i..16i+15; lane 4g+1 has the same for row g + 8; the scale-b register of the selected
lane of quad g is the four scale bytes of column g. The registers of the lanes that are not selected are ignored
(low: this follows from the selection rule and from CUTLASS marking those lanes as copies; H7 tests it). Sure for
the whole scale layout: medium until H2 has run.

### 2.4 The checkpoint's NVFP4 against the FP4 instruction

- **The stored form.** Per expert matrix: `weight` U8 [rows][K/2] (gate and up 512 x 1024 bytes, K = 2048; down
  2048 x 256 bytes, K = 512), `weight_scale` F8_E4M3 [rows][K/16], `weight_scale_2` F32 scalar, `input_scale` F32
  scalar (`E/docs/spec/tensors-main.patterns.txt:22-33`). Byte j of a row holds value 2j in bits 3..0 and value 2j+1
  in bits 7..4 (MO:387). One scale byte belongs to 16 consecutive values of a row and was clamped to
  "[2**-9, 448]" before the cast to E4M3 (MO:38-47). A weight is code x block scale x `weight_scale_2`
  (MO:440-447; all steps in `05-nvfp4.md` 4.2). Sure: high.
- **The codes are operand bytes as stored.** A little-endian 32-bit word read at byte 4t of a row's 32-byte piece
  holds values 8t..8t+7 with the lowest index in the lowest nibble. That is what form 1 wants in a register: "eight
  .e2m1 elements", low to high (PTX:35085, PTX:35099-35100), and "no explicit padding is necessary" (PTX:35555-35556).
  Sure: high for the format, medium for the order until H2 has run.
- **The scale bytes are valid UE4M3 as stored** [N1]: of 2,013,265,920 scale bytes in 30,720 tensors none has the top
  bit set, none is 0x7F, none is 0x00; the smallest is 0x01, the largest 0x7E, 125 values occur, the median is 0x6B
  (88). Scales are stored in plain order [row][block]. Two things say so: the stored shape [rows][K/16], and the
  data: each of the 498 blocks with a subnormal scale byte [N2] has 16 codes of +-6 when scale byte b of a row is
  paired with code bytes 8b..8b+7, and at most 3 of the 498 do when the pairing is shifted by one block (re-scan,
  section 5). The "128x4 tiles" order that cuBLAS and CUTLASS kernels use for scale factors is not in the file:
  MO:50-65 is the function that undoes it, and the export applies it when a scale comes back from the quantizer in
  that order (`modelopt/torch/export/unified_export_hf.py:636-647` of the same source tree; whether that happened
  for this checkpoint the file does not tell, and it does not matter). It is a convention of those kernels' memory layout
  (`CUT/include_cutlass_detail_sm100_blockscaled_layout.hpp:51-58`), not of the instruction. So a little-endian
  32-bit word at byte 4s of a row of `weight_scale` is that row's scale register for the step s of 64 values.
  Sure: high for the bytes and for the stored order (data check); medium for which byte of the register the
  instruction applies to which chunk of K (2.3).
- **No reference engine feeds these bytes as stored.** Basalt and Strata both keep expert rows in ggml's block of
  36 bytes per 64 values: 4 scale bytes, then 32 code bytes in which, per 16 values, byte j holds value j in the low
  nibble and value j + 8 in the high one (`B/src/kernels/cpu/ggml/ggml_quants.c:1525-1538`,
  `S/engine/src/kernels/cuda/nvfp4_decode_sm120.cu:7-8`). Basalt's converter rewrites the checkpoint's nibbles into
  that order (`B/tools/convert/checkpoint.py:115-131`). Their form 1 kernels load those 32 code bytes as they are
  (`B/src/prefill/moe_fp4.cu:612-613`), so a nibble position of a register means another value of the 16 than in
  the checkpoint, and their activations are packed to match. Three consequences. (1) The engines confirm the
  lane, register and scale layout of 2.3, not the checkpoint's nibble order on this instruction. (2) Form 1 does
  not care how the 16 values of one scale block are ordered inside the block, as long as both operands use the same
  order and the 8 code bytes of a block stay together in the positions of that block; so the checkpoint's order
  needs no repacking, and the manual's order of elements in a register (PTX:35085-35100) only decides which
  activation code has to sit where. (3) Basalt's f16 decode tile depends on the ggml pairing: its lane owns the
  pairs (j, j + 8) of a block (`B/src/kernels/cuda/expert_tile.cuh:18-20`); with checkpoint bytes a code byte holds
  the pair (2j, 2j + 1) and the activation layout has to be chosen for that. Sure: high.
- **Weights as A** (16 weight rows r0..r0+15, values 64s..64s+63, 8 tokens as B), per lane (g, t):

```
reg 0   = u32 at weight[r0+g][32s + 4t]          reg 1 = u32 at weight[r0+g+8][32s + 4t]
reg 2   = u32 at weight[r0+g][32s + 16 + 4t]     reg 3 = u32 at weight[r0+g+8][32s + 16 + 4t]
scale-a = u32 at weight_scale[r0+g][4s] in lane 4g, at weight_scale[r0+g+8][4s] in lane 4g+1   (thread-id-a = 0)
b reg 0 = codes of token g, values 64s+8t..64s+8t+7      b reg 1 = values 64s+32+8t..64s+39+8t
scale-b = the four scale bytes of token g for step s, in lane 4g                               (thread-id-b = 0)
```

- **Weights as B** (8 weight rows as columns, 16 tokens as A): reg 0 = u32 at `weight[r0+g][32s + 4t]`, reg 1 = u32
  at `weight[r0+g][32s + 16 + 4t]`, scale-b = u32 at `weight_scale[r0+g][4s]` in the lane with t = thread-id-b.
- **What stays outside the instruction.** `weight_scale_2`: one FP32 multiply per finished output element
  (`05-nvfp4.md` 4.2, point 2). With FP4 activations also their global scale; the reference folds both into one
  factor per matrix (`05-nvfp4.md` 4.5).
- **Counts (derived).** Gate or up, 512 rows x 2048 values: 32 x 32 = 1,024 mma with weights as A. Down, 2048 x 512:
  128 x 8 = 1,024. One expert 3,072; one token (8 experts in 40 layers) 983,040. An expert is 1,572,864 code bytes
  and 196,608 scale bytes (`05-nvfp4.md` 7).
- **The catch: subnormal scale bytes** [N2]. 498 blocks in 4 tensors (layer 9 expert 215: gate 188, up 151, down 158;
  layer 12 expert 97 gate: 1) have scale bytes 0x01..0x07 (415 times 0x01). All of their 7,968 codes are code 7 or
  15, that is +-6. Read as E4M3 these scales are m x 2^-9. The manual does not promise how the instruction treats
  "subnormal inputs" (PTX:35574). If the hardware reads them differently, an exact repair exists: since all 16 codes
  of such a block have the same magnitude, the block can be rewritten with a normal scale byte and a smaller code,
  for example scale 0x01 with code 6.0 = scale 0x0C with code 0.5, and likewise for 0x02..0x07 [N4]. The weights
  concerned are about 2,300 to 16,000 times smaller than a typical one (code x scale 0.012..0.082 against about
  190, `05-nvfp4.md` 4.2, point 3). Sure: high for the bytes; what the hardware does: unknown (H2).
- **What the references say about unusual scale bytes.** The manual: UE4M3 has no infinity and "NaN value is
  limited to 0x7f"; a register with one value has the "MSB bit padded with zero" (PTX:3555-3558). Basalt's form 1
  kernel clears bit 7 of every scale byte and turns 0x7F into 0 before the mma, "bit 7 ignored, 0x7F (NaN in
  hardware) as 0" (`B/src/prefill/moe_fp4.cu:614-616`); the checkpoint needs neither [N1]. On subnormals there is
  indirect evidence only: Basalt's test of that kernel builds experts whose UE4M3 scales include subnormal bytes
  and accepts a relative RMS error of 1e-5 against a CPU sum that reads them as m x 2^-9
  (`B/tests/models/qwen4exp/prefill/prefill_fp4_test.cpp`); if the hardware dropped them, the error would be
  orders of magnitude above that limit (my estimate, not computed from the test's data). The test was not run here,
  and it is a test for sm_120, so this is a hint that subnormal scales work, not a measurement. E2M1 has a
  subnormal of its own, code 1 and 9 (+-0.5), and the exact rewrite [N4] of scale 0x01 needs it; H2 checks both.
- **Negative zero.** Code 8 is 4.2 % of all codes in the sample [N0]. E2M1 has no NaN and no infinity, so every code
  is a number and -0 adds nothing.
- **Alignment.** In the files every code and scale tensor starts at an offset divisible by 4, 26,430 of 30,720 at
  one divisible by 8, none at one divisible by 16 [N0]. Loads need "naturally aligned" addresses, "a multiple of the
  access size" (PTX:5803-5809), and the bulk copy needs 16 (2.7). The loader therefore has to place every matrix on
  a 16-byte or 32-byte boundary of GPU memory; the rows (1024, 256, 128 and 32 bytes) then stay aligned.
- **The other operand has to be FP4 too.** The activations must be rounded at run time to E2M1 codes with one UE4M3
  scale per 16 values. The reference quantiser is in `05-nvfp4.md` 4.4. Its building blocks assemble here:
  `cvt.rn.satfinite.e2m1x2.f32` turns two floats into one code byte ("the value converted from input a is stored in
  the upper 4 bits of d and the value converted from input b is stored in the lower 4 bits", PTX:20451-20454; D07),
  `cvt.rn.satfinite.e4m3x2.f32` makes scale bytes (D09). What that costs in quality is 2.5.

### 2.5 Mixed widths: 4-bit weights with 8-bit or 16-bit activations

- **4-bit x 8-bit in one instruction: only forms 5 and 6.** E2M1 on one side and E4M3 or E5M2 on the other at K = 32
  assemble (B01, B02, B07, B08). The conditions make them a poor fit for this checkpoint:
  - Every 4-bit code needs its own byte: "The matrix element of type .e2m1 resides in central 4 bits of the 8-bit
    container with padding in the upper 2 bits and lower 2 bits of the container" (PTX:35550-35553). Stored code
    bytes must be spread to twice their size and shifted. CUTLASS does it with `ldmatrix ... b8x16.b4x16_p64` and a
    left shift by two bits, because that load "places FP4 data at the first four bits in each eight-bit container,
    whereas MMA F8F6F4 expects the four-bit data to be in the middle"
    (`CUT/include_cute_atom_mma_traits_sm120.hpp:212-216`).
  - The 8-bit side is a float format, not int8.
  - The scale is none (form 6) or one power of two per row for all 32 values (form 5). The checkpoint has one E4M3
    scale per 16 values, so one instruction would span two blocks with different scales and cannot apply them. To
    stay exact, every 16-value block would need its own instruction (the other half of K filled with zeros) and its
    partial sums a multiply by the block scale in FP32: 4 mma and 16 FP32 multiply-adds per lane for 64 values, plus
    the spreading of the codes (derived). Sure: high for what assembles, low for the cost estimate.
- At K = 64 the second operand cannot be 8-bit (A13 rejected), and integer 4-bit with integer 8-bit does not exist
  (C13 rejected). Sure: high.
- **4-bit or 8-bit x 16-bit: no tensor-core form** (B13, B14, C15 rejected; the syntax lists no such pair,
  PTX:35426-35482). Sure: high.
- **Outside the tensor cores** a thread has `dp4a`, four byte products added into an int32 (PTX:11183; D19); `dp2a`,
  "Two-way 16-bit to 8-bit dot product" (PTX:11232-11236; D20); and `fma.rn.f32.bf16`, which "computes the product
  of a and b to infinite precision and then adds c" for two bf16 inputs and an FP32 sum (PTX:15489-15491, "requires
  sm_100 or higher" PTX:15527; D16). Sure: high.
- **What FP4 activations cost in quality.** Other people's numbers; none was measured here.
  - Basalt, this model, its own expert pack, decode: "Quantizing them to FP4 as well (W4A4, calibrated per-layer
    scales) raised KLD over the whole suite from 0.0718 to 0.1074 and lowered top-1 from 93.62% to 92.08%", "so
    decode keeps A16". Long prompts run on FP4 products: "KLD 0.0611 against 0.0537 with 16-bit activations, at about
    twice the prompt-read speed" (`B/docs/precision/qwen4-35b-a3b.md:65-69`).
  - Strata, another model: error of one expert product against FP64 0.53 % with int8 activations and 8.6 % with FP4
    activations (`S/docs/NVFP4.md:91-92`); on real rows 0.46 % and 0.90 % against 7.2 % and 8.4 % (`:121-122`);
    first-token KL 0.0018 against 0.0080 (`:109-110`). With two FP4 terms per value (`w4a4x2`) on an RTX 5070:
    1.13 ms and KL 0.0056, against 1.52 ms and KL 0.0068 for int8 activations (`:284-285`).
  - The reference: the checkpoint is declared W4A4 and its `input_scale` tensors exist for that, yet the reference
    runtime runs it with 4-bit or with 16-bit activations depending on the back end (`05-nvfp4.md` 4.4 and its open
    questions 2 and 3). Which activation width is "the model" is open there, not here.

### 2.6 Decoding on the fly, and the forms for the other weight types

- **E2M1 to 16-bit floats: one instruction per code byte.** `cvt.rn.f16x2.e2m1x2 d, a` and `cvt.rn.bf16x2.e2m1x2 d,
  a`: "source operand a has .b8 type. Each 4-bit input value in operand a is converted", and "the value converted from
  the upper 4 bits of a is stored in the upper 16 bits of d and the value converted from the lower 4 bits of a is
  stored in the lower 16 bits of d" (PTX:20460-20464). A code byte so becomes its two neighbouring values in index
  order. Both assemble (D01, D02); the f16 form is PTX 8.6, the bf16 form PTX 9.2 (PTX:20899, PTX:20918). Sure: high.
- **The scale.** `cvt.rn.f16x2.e4m3x2` and `cvt.rn.bf16x2.e4m3x2` turn two scale bytes into two 16-bit floats (D03,
  D04); `mul.rn.f16x2` and `mul.rn.bf16x2` multiply two pairs (D12, D11; bf16 "requires sm_90 or higher",
  PTX:14469). The bf16 conversion can multiply by a scale in the same instruction, but only by a power of two
  (`cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 d, a, scale`, PTX:20465-20470; D06); that does not fit E4M3 scales.
- **It is exact** [N3]. All 882 products of a non-zero E2M1 magnitude with a scale byte 0x01..0x7E need at most 6
  significant bits (bf16 holds 8, f16 holds 11) and lie in 2^-10 .. 2688; none is inexact in f16, and bf16 has the
  exponent range of FP32. So code x block scale is exact in both 16-bit types and `weight_scale_2` can wait for the
  FP32 sum. (Basalt's comments say "at most 5 significant bits", `B/src/kernels/cuda/expert_tile.cuh:11-12`; the
  count here is 6, for example 1.5 x 1.875. Exact either way.) Sure: high.
- **Then a classic mma.** `m16n8k16.row.col.f32.f16.f16.f32` or `...f32.bf16.bf16.f32` (C02, C01) takes 16 values of
  K, so 4 instructions cover the 64 values that form 1 takes in one. Per lane, for the 64 values of its two rows
  (derived): 16 conversions, 16 multiplies by the scale and 2 scale conversions, then 4 mma, against 1 mma and
  nothing else for form 1. Basalt's decode kernel for the experts works this way in f16 (2.10).
- **f16 or bf16 for the activations.** f16 ends at 65,504 and keeps 11 bits, bf16 has FP32's range and keeps 8
  [N3]. The calibrated maxima of the expert inputs are 21.75 for x and 208 for h (`05-nvfp4.md` 4.4), far inside
  f16. The sums need FP32 either way (`05-nvfp4.md` 4.2, point 3).
- **BF16 weights as stored.** `m16n8k16.row.col.f32.bf16.bf16.f32` takes BF16 rows as they are in the checkpoint (2.3,
  byte view); the activations must be rounded to bf16 (`cvt.rn.bf16x2.f32`, PTX:20358). The instruction multiplies
  "with specified precision" and accumulates "with at least single precision" in an unspecified order
  (PTX:35576-35582). What "specified precision" means for the product of two bf16 values the manual does not say; the
  exact product has at most 16 significant bits and fits FP32. For f16 operands the manual says "at least single
  precision" (PTX:35562-35563), and an f16 x f16 product has at most 22 significant bits, so it is exact there
  (derived). H8's first check shows which it is for bf16. This is the form for 4.3 of the 4.84 GiB per token: all but
  the routed experts (`E/AGENTS.md:61-63`); apart from the experts and the n-gram lookup table every weight of the
  language model is BF16 in the checkpoint (`E/docs/spec/tensors-main.patterns.txt:4-62`). The two-dimensional ones
  have a K that is a multiple of 256 and a row count that is a multiple of 16, except two small kinds (4 x 8192 and 1
  x 2048; same lines), so tiles of 16 rows and steps of 64 values leave no remainders. Sure: high.
- **int8 weights as stored.** `m16n8k32.row.col.s32.s8.s8.s32` (C06, also u8 x s8 C08, saturating C09) gives exact
  int32 sums of 32 products; the float scales follow in FP32. E2M1 codes become int8 by doubling them: 0, 1, 2, 3, 4,
  6, 8, 12 (`S/engine/src/kernels/cuda/nvfp4_decode_sm120.cu:9`). With int8 activations a block of 16 such products
  sums to at most 24,384 in magnitude, 2,048 of them to 3,121,152 [N3]: no overflow anywhere near. There is no packed
  conversion from int8 to bf16 in the manual's `cvt` list (PTX:20348-20408); int8 weights go to the integer tensor
  cores or to `dp4a`.
- **E4M3 weights.** As stored into forms 7 and 8 if the activations are E4M3 or E5M2 too, or two per instruction to
  bf16 with `cvt.rn.bf16x2.e4m3x2` (D04) for the bf16 mma. The checkpoint itself has no E4M3 matrix products (its FP8
  n-gram table is a lookup, `05-nvfp4.md` 4.6); Basalt makes E4M3 copies of the hyper-connection matrices (2.10).
- **Packed and mixed helpers that assemble** [C]: `fma.rn.f32x2` (two FP32 fused multiply-adds in 64-bit registers,
  "requires sm_100 or higher", PTX:12514; D15), `fma.rn.f32.bf16` (D16), `fma.rn.bf16x2`, `fma.rn.f16x2` (D13, D14),
  `dp4a`, `dp2a` (D19, D20), `sub.s8x4` (D21).

Work per 64 values of K for one warp with weights as A (derived from the points above; "lane work" counts
instructions each lane runs besides loads):

| Path | Lane work | mma | Weight bytes one mma consumes |
| --- | --- | --- | --- |
| FP4 as stored, form 1 | none | 1 | 512 codes and 64 scale bytes |
| FP4 decoded to f16 or bf16 | 16 conversions, 16 multiplies, 2 scale conversions | 4 | 128 codes and 16 scale bytes |
| FP4 as int8 via lookup, s8 mma at K = 16 | a lookup per code word, 4 FP32 multiply-adds per mma | 4 | 128 codes and 16 scale bytes |
| BF16 as stored | none | 4 | 512 |
| int8 as stored, s8 mma at K = 32 | 4 FP32 multiply-adds per mma for the block scales | 2 | 512 |

### 2.7 Getting bytes from memory into fragments

The ceiling: "The GPU reads its own share at 272 GB/s (`cudaMalloc`, best of 10; median 263)" (`E/AGENTS.md:64`). It
was measured with 16-byte streaming loads (`__ldcs` on `uint4`, which compiles to `ld.global.cs.v4.u32` [C3]) in 768
blocks of 512 threads (`E/lab/common/lab.h:67-86`), on data far larger than "the 24 MiB L2 cache"
(`E/lab/README.md:8`). That kernel only folds what it loads. None of the paths below has been timed here; this
section says what exists and what the rules are.

**(a) Loads into registers.**

- Width: up to 32 bytes per thread and instruction. "The .v8 (.vec) qualifier is supported if: .type is .b32 or .s32
  or .u32 or .f32 AND State space is .global", likewise `.v4` with 64-bit types (PTX:18595-18601); it needs "sm_100
  or higher" (PTX:18740). E01-E03 accepted. A warp instruction then moves 1,024 bytes; the 16-byte form
  (`.v4.u32`) 512.
- Alignment: "The address must be naturally aligned to a multiple of the access size. If an address is not properly
  aligned, the resulting behavior is undefined." (PTX:5809-5810; the access size of `ld.v4.b32` is 16 bytes,
  PTX:5803-5805.) A 32-byte load needs a 32-byte boundary.
- Parts of a vector can be skipped: "sink symbol '_' can be used in vector expression d", "which indicates that data
  from corresponding memory location is not read" (PTX:18618-18624).
- Cache control comes in two spellings that cannot be mixed (PTX:18494-18496). Either a cache operator: `.ca`
  (default, L1 and L2), `.cg` ("cache in L2 and below, not L1"), `.cs` ("Cache streaming, likely to be accessed
  once", "allocates global lines with evict-first policy in L1 and L2"), `.lu`, `.cv` (PTX:17486-17524). Or one
  priority per cache level: `.L1::evict_normal`, `evict_unchanged`, `evict_first`, `evict_last`, `no_allocate` ("Do
  not allocate data to cache. This priority is suitable for streaming data.") and `.L2::evict_normal`,
  `evict_first`, `evict_last` (PTX:18511-18513, PTX:17602-17650). The L2 priority is allowed only on the 32-byte
  forms (PTX:18608-18616). Accepted: E04-E09. All of these are "performance hints only" (PTX:17473).
- A 64-bit policy register made by `createpolicy.fractional` or `createpolicy.range` can be attached with
  `.L2::cache_hint` (PTX:20063-20185; E15, E16, E22, E23; "Requires sm_80 or higher").
- A load can ask for more: `.L2::64B`, `.L2::128B`, `.L2::256B` are "a hint to fetch additional data of the specified
  size into the respective cache level" (PTX:18626-18629; E13, E14).
- `ld.global.nc` reads through the read-only (texture) cache: "On some architectures, the texture cache is larger,
  has higher bandwidth, and longer latency than the global memory cache. For applications with sufficient
  parallelism to cover the longer latency, ld.global.nc should offer better performance" (PTX:18826-18829). E10-E12
  accepted, also 32 bytes wide. Whether sm_121 is such an architecture is unknown.
- What CUDA's intrinsics become [C3]: `__ldcs` -> `ld.global.cs`, `__ldca` -> `ld.global.ca`, `__ldlu` ->
  `ld.global.lu`, `__ldg` -> `ld.global.nc`, a plain read -> `ld.global`. No intrinsic gives 32-byte loads, L1 bypass,
  L2 priorities, policies or prefetch (`__builtin_prefetch` "is undefined" under the MSVC host [C4]): those need
  inline PTX.
- Stores have the same two spellings (PTX:19018-19037). Cache operators: `.wb` (default), `.cg`, `.cs` ("allocates
  cache lines with evict-first policy to limit cache pollution by streaming output data") and `.wt`
  (PTX:17545-17597). Or the L1 and L2 priorities and `.L2::cache_hint`, with 32 bytes per thread as `.v8.u32`, and
  the L2 priority again on the 32-byte forms only (PTX:19096-19117; "require sm_100 or higher", PTX:19216). Assembled
  here [C5]: `.cs`, `.cg` and `.wt` with 16 bytes, plain and `.cs` with 32 bytes,
  `st.global.L1::no_allocate.L2::evict_first.v8.u32`, `L1::no_allocate` with 16 bytes, `.L2::cache_hint` with a
  policy; `L2::evict_first` on a 16-byte store is rejected ("requires '.v8.b32/.v4.b64' type"). The intrinsics
  `__stcs`, `__stwb`, `__stcg`, `__stwt` become `st.global.cs`, `.wb`, `.cg`, `.wt` [C5]. A weight-streaming kernel
  stores little next to what it loads; whether a hint on those stores (to keep results out of the cache lines the
  stream needs) changes anything is not measured.

Sure for (a): high that the forms exist and assemble; nothing is known about their speed on this GPU.

**(b) Prefetch.**

- `prefetch.global.L1 [a]`, `prefetch.global.L2 [a]`, `prefetch.global.L2::evict_last [a]`, `prefetchu.L1 [a]`:
  "brings the cache line containing the specified address ... into the specified cache level" (PTX:19786-19803;
  E17-E21). One line per thread and instruction; the manual does not give the line size.
- `cp.async.bulk.prefetch.L2.global [src], size`: "a non-blocking instruction which may initiate an asynchronous
  prefetch of data ... to the L2 cache", "size must be a multiple of 16", address aligned to 16 bytes, sm_90 or
  higher (PTX:22411-22417, PTX:22440; F13, F14). The variant with `.L2::evict_last` is for "sm_107f or higher in the
  same family" (PTX:22442-22445) and is rejected here (F15). One thread can so ask for kilobytes; Basalt's helper
  kernel asks for a whole matrix in pieces of 65,536 bytes (2.10).

**(c) Asynchronous copies into shared memory.**

- `cp.async.ca.shared.global [dst], [src], size` and `cp.async.cg...`: "a non-blocking instruction which initiates an
  asynchronous copy operation"; "cp-size can only be 4, 8 and 16", and the `.cg` form takes 16 only (PTX:21588-21613;
  F01-F03 accepted, `.cg` with 8 or 32 bytes rejected: F04, F05). Options: `.L2::cache_hint` with a policy, or
  `.L2::64B/128B/256B` (F06-F09). "There is no ordering guarantee between two cp.async operations if they are not
  explicitly synchronized" (PTX:21637-21638): wait with `cp.async.commit_group` and `cp.async.wait_group N`, or with
  an mbarrier. "Requires sm_80 or higher" (PTX:21682). A warning from Basalt: "the 8-byte copy takes no L2 cache hint:
  the hinted form traps on sm_120" (`B/src/kernels/cuda/expert_tile.cuh:66`). The hinted 8-byte form assembles here
  (F09). Not tested on sm_121.
- `cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [dst], [src], size, [mbar]`: one thread starts a
  copy of any size; "size must be a multiple of 16", "The addresses dstMem and srcMem must be aligned to 16 bytes"
  (PTX:21954-21958); with `.ignore_oob` "up to 15 bytes at the beginning or ending" of the source may lie outside
  the allocation (PTX:21960-21962; F12); `.L2::cache_hint` is allowed (F11); "Requires sm_90 or higher" (PTX:22096).
  Completion is counted in bytes on an mbarrier: `mbarrier.init`, `mbarrier.arrive.expect_tx`,
  `mbarrier.try_wait.parity` (F10). The manual's warning of "substantially reduced performance on other targets"
  concerns the copy into another block's shared memory (`shared::cluster`), not this form (PTX:22071-22074). A note
  from Basalt on small pieces: "One bulk copy a 144-byte row piece streams at a third of the rate: the copy engine's
  per-request cost." (`B/src/kernels/cuda/expert_tma.cuh:12-13`; their measurement, GPU not stated.)
- `cp.async.bulk.tensor.Nd...` copies a box out of a tensor described by a descriptor that the host builds with
  `cuTensorMapEncodeTiled` (`TK/include/cuda.h:25879`). It assembles (F16, F17; "Requires sm_90 or higher",
  PTX:23307). CUTLASS's block-scaled GEMM for sm_120 brings A, B and both scale tensors into shared memory this
  way (`CUT/include_cutlass_gemm_collective_sm120_blockscaled_mma_tma.hpp:627-661`). For rows that are contiguous
  in memory the plain bulk copy does the same without a descriptor.

**(d) From shared memory into fragments.**

- `ldmatrix.sync.aligned.m8n8.x4.shared.b16 {r0,r1,r2,r3}, [p]` loads four 8 x 8 matrices of 16-bit elements (G01;
  "Requires sm_75 or higher", PTX:36305). "The eight addresses required for each matrix are provided by eight
  threads": lanes 0-7 give the row addresses of the first matrix, lanes 8-15 of the second, and so on; "Consecutive
  instances of row need not be stored contiguously"; "a group of four consecutive threads loads 16 bytes"
  (PTX:36194-36251). So in register j, lane 4r + c receives bytes 4c..4c+3 of row r of matrix j. That is the byte view
  of 2.3: with matrix 0 = bytes 0..15 of rows g, matrix 1 = bytes 0..15 of rows g + 8, matrix 2 = bytes 16..31 of rows
  g, matrix 3 = bytes 16..31 of rows g + 8, one instruction fills a whole A fragment (512 bytes) for FP4, 8-bit and
  16-bit operands alike (derived). CUTLASS, Basalt's and Strata's FP4 prompt kernels load their fragments this way
  (`B/src/prefill/moe_fp4.cu:48-51`, `S/engine/src/prefill/moe_fp4_tc.cu:117`). The m8n8 shape exists with `.b16` only
  (with `.b8` ptxas answers "Incorrect instruction type specified for ldmatrix with shape '.m8n8'", G10); that is no
  limit, since the instruction moves bytes whatever they mean.
- Alignment: "When reading 8x8 matrices, a group of four consecutive threads loads 16 bytes. The matrix addresses
  must be naturally aligned accordingly." (PTX:36249-36250). Every row address given to `ldmatrix` has to be a
  multiple of 16, so the stages in shared memory need a row stride divisible by 16.
- The larger shapes `m16n16` and `m8n16` with 8-bit elements, and the unpacking loads `.b8x16.b4x16_p64` ("source
  data is 16 unsigned 4-bit elements with 64 bits padding", PTX:36141), `.b8x16.b6x16_p32` and `.s8.s4` ("signed
  4-bit elements that are expanded to signed 8-bit values", PTX:36164-36165) need the a or f target (G03, G04,
  G06-G09). "for 16x16 matrices, .trans is mandatory" (PTX:36284-36285; G05 rejected). The `.s8.s4` form
  sign-extends two's-complement nibbles; E2M1 codes are sign and magnitude with uneven steps, so it does not decode
  them.
- Row padding: Strata stages 32 code bytes in rows of 48 and Basalt 72 bytes in rows of 80 so that `ldmatrix` is
  "conflict-free" (`S/engine/src/prefill/moe_fp4_tc.cu:49`, `B/src/prefill/moe_fp4.cu:31`). Their claim; the manual
  says nothing about shared-memory banks. Low.
- `stmatrix` is the way back (G11, G12; PTX:36409-36541).

**(e) Shared memory size.** "Maximum capacity for statically allocated shared memory is 48 KB per CTA", extended on
the a-targets: "sm_120a, sm_121a | 100 KB" (PTX:3344-3370). Basalt asserts `SMEM <= 100 * 1024` for its staged
kernels (`B/src/kernels/cuda/expert_tile.cuh:54`). More than 48 KB has to be requested per kernel with
`cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)` (`TK/include/driver_types.h:1929`), up
to the device's `cudaDevAttrMaxSharedMemoryPerBlockOptin` ("This value may vary by chip", `:2159`). Sure: medium; the
value this GPU reports was not read (it needs a CUDA context).

**(f) Starting the reads early.** `griddepcontrol.launch_dependents` lets the next kernel of the stream start "before
the completion of the current grid"; `griddepcontrol.wait` then waits "until all prerequisite grids in flight have
completed and all the memory operations from the prerequisite grids are performed and made visible"
(PTX:29690-29702; sm_90 or higher; assembles [C4]). Before the wait a kernel may touch only what the earlier kernel
does not write, which is exactly the weights. Basalt's kernels "stage their first weights before pdl_wait, so each
stage's weight reads begin during the previous stage's tail" (`B/include/basalt/kernels/pdl.hpp:17-19`). The host
side (launch attribute, CUDA graphs) is in `15-platform.md` 2.6.

### 2.8 What sm_12x does not have

- **No tensor memory, no `tcgen05`.** The newer tensor-core interface of the sm_100 and sm_110 chips (operands read
  straight from shared memory, results in a tensor memory) is "Supported on following architectures:"
  "sm_100a" and "sm_101a (Renamed to sm_110a from PTX ISA version 9.0)", and on the sm_100f and sm_110f families
  (PTX:43510-43524). ptxas: "Instruction
  'tcgen05.alloc' not supported on .target 'sm_121a'" (H01). CUTLASS enables it for SM100/101/103/107/110 and gives
  SM120 and SM121 only the copy features (`CUT/include_cute_arch_config.hpp:65-72`, `:96-101`). On this GPU every
  operand goes through registers, 32 lanes at a time. Sure: high.
- **No `wgmma`** (the warp-group mma of sm_90a: "Requires sm_90a.", PTX:39239; H02 rejected).
- **No packed arithmetic on narrow floats** (`mul.rn.e4m3x4...` and its relatives are "supported on the following
  architectures: sm_100a sm_103a", PTX:15974-15979; D18 rejected). Narrow floats can only be converted (2.6) or fed
  to mma.
- **No packed mixed-precision fma** (`fma.rn.f32x2.bf16x2.f32x2.f32x2` is for "sm_107f or higher in the same family",
  PTX:15529-15532; D17 rejected). The scalar `fma.rn.f32.bf16` and the packed `fma.rn.f32x2` exist (D16, D15).
- **Less shared memory:** 100 KB against 228 KB on sm_90a, sm_100a and sm_110a (PTX:3344-3370).
- **No FP16 accumulator, no 8-bit operand and no K = 32 in the FP4 block-scaled forms** (A14, A13, A16).

### 2.9 Writing it in CUDA C++ under nvcc 13.5

No header of the toolkit gives these instructions with control over lanes, registers and loads. `TK/include/crt/mma.h` (the `nvcuda::wmma` interface) has no FP8,
FP4 or block scales. `TK/include/cuda_fp4.hpp` and `cuda_fp8.hpp` give scalar types built on the `cvt` instructions
("fp4 floating-point numbers of e2m1 kind: with 1 sign, 2 exponent, 1 implicit and 1 explicit mantissa bits",
`TK/include/cuda_fp4.hpp:584-585`, Doxygen marks left out). `TK/include/crt/cuda_tile.h` offers a tile model with a
compiler builtin `mma(Lhs, Rhs, Acc)` (`:3244-3247`) for 8-bit integers, E4M3, E5M2, f16, bf16, tf32, f32 and f64
(`:3190-3213`) and a second builtin `scaled_mma(Lhs, LhsScale, Rhs, RhsScale, Acc)` (`:3374-3380`). Its element
rules (`:3336-3345`) allow E2M1 data with E4M3 scales per 16 values (the NVFP4 case), E2M1 with E8M0 scales per 16
or 32 values, E2M1 with UE5M3 scales, and E4M3 or E5M2 data with E8M0 scales per 32 values. So the header does know
block-scaled FP4 products. It gives no control over fragments, lanes and loads, and whether nvcc 13.5 compiles it
for sm_121a under MSVC, and into which PTX, was not tried (read, not compiled: medium; open question 11). For the
engine's kernels: inline PTX, as CUTLASS, Basalt and Strata do.

Some instructions of 2.7 are reachable without inline PTX: `cp.async` of 4, 8 or 16 bytes, its commit and wait
through `__pipeline_memcpy_async`, `__pipeline_commit` and `__pipeline_wait_prior`
(`TK/include/cuda_pipeline_primitives.h:56`, `:117`, `:123`), the barrier through `__mbarrier_init`,
`__mbarrier_arrive` and `__mbarrier_try_wait` (`TK/include/cuda_awbarrier_primitives.h:65`, `:75`, `:100`), and the
packed FP32 multiply-add through `__ffma2_rn` (`TK/include/crt/sm_100_rt.h:100`). None of them offers a cache
hint, a bulk copy or a copy that completes on a barrier (read, not compiled).

What the compile check [C] showed about inline PTX with the MSVC host compiler:

- Form: `asm volatile("<ptx>;" : outputs : inputs : clobbers)`. nvcc copies the string into its PTX unchanged [C3].
  Constraints used with success: `"r"` 32-bit register, `"l"` 64-bit, `"f"` float, `"h"` 16-bit, `"=r"`, `"=l"`,
  `"=h"` for outputs, `"+f"` for a register that is read and written (the accumulators). Basalt passes immediates
  with `"n"` (`B/src/prefill/moe_fp4.cu:71`).
- The accumulator list appears twice in an mma string, as destination and as C operand.
- There are no 8-bit C++ operands. An E2M1 pair lives in a `.b8` register declared inside the PTX block:
  `{ .reg .b8 lo, hi; mov.b16 {lo, hi}, %1; cvt.rn.f16x2.e2m1x2 %0, lo; }` (D01), and
  `{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %1, %2; mov.b16 %0, {q, 0}; }` for the way back (D07). The toolkit's
  own header uses the same idiom (`TK/include/cuda_fp4.hpp:233-236`, `:503-505`).
- Shared-memory addresses are passed as `(uint32_t) __cvta_generic_to_shared(p)` in an `"r"` operand (`cp.async`,
  `cp.async.bulk`, `mbarrier`, `ldmatrix`).
- A predicate result needs a `.reg .pred` inside the block and `selp` to bring it out (F10).
- Scale registers may be written with or without braces, selectors as literals or 16-bit registers (A01-A03).
- `mma` and `ldmatrix` are warp-wide: all 32 lanes must execute the same instruction, and "In conditionally executed
  code, an ldmatrix instruction should only be used if it is known that all threads in the warp evaluate the condition
  identically, otherwise the behavior is undefined" (PTX:36173-36176; the same rule for mma, PTX:35609-35612).
- Flags: the project's `--generate-code=arch=compute_121a,code=[sm_121a]` (2.1). With `-arch=sm_121a` the same source
  fails in the second, plain pass [C2].

Examples of mine that compile here as they stand (`X/ptxcheck/out/DOC1.cu`, [C4]); nothing in them has run:

```cpp
// Form 1: d += A (16 rows x 64 FP4 values) * B (64 x 8), one UE4M3 scale per 16 values on both sides.
__device__ __forceinline__ void mma_fp4(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,
                                        uint32_t scale_a, uint32_t scale_b) {
    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0,0}, {%11}, {0,0};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(scale_a), "r"(scale_b));
}

// One code byte (the low byte of `codes`) to two f16 values, low nibble -> low half.
__device__ __forceinline__ uint32_t e2m1x2_to_f16x2(uint16_t codes) {
    uint32_t d;
    asm volatile("{ .reg .b8 lo, hi; mov.b16 {lo, hi}, %1; cvt.rn.f16x2.e2m1x2 %0, lo; }" : "=r"(d) : "h"(codes));
    return d;
}

// 32 bytes per thread, not kept in L1, first to leave L2. `p` must be 32-byte aligned.
__device__ __forceinline__ void load32_stream(uint32_t (&v)[8], const void* p) {
    asm volatile("ld.global.L1::no_allocate.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7])
                 : "l"(p));
}

// A whole A fragment from shared memory: lanes 0-7, 8-15, 16-23, 24-31 pass the row addresses of the four matrices.
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&a)[4], const void* smem_row) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"((uint32_t) __cvta_generic_to_shared(smem_row)));
}

// One thread asks for `bytes` (a multiple of 16) of weights to be brought into L2.
__device__ __forceinline__ void prefetch_l2(const void* p, uint32_t bytes) {
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(bytes) : "memory");
}
```

The other forms of the check (bulk copy with an mbarrier, `cp.async` with a policy, the scaled conversions) are in
`X/ptxcheck/out/F10.cu`, `F08.cu`, `D06.cu` and their neighbours.

### 2.10 What the reference kernels do per weight byte

Described from their sources; none of it was run or timed here. The scheduling around these kernels is in
`11-basalt-decode.md` 2.4 and `13-other-engines.md`.

**CUTLASS, block-scaled GEMM for sm_120** (`CUT/include_cutlass_gemm_collective_sm120_blockscaled_mma_tma.hpp`). Tiles
of A, B and both scale tensors are copied by tensor bulk copies into a ring of stages in shared memory, each stage
with its barrier (`:627-661`). The consumer loads register fragments from shared memory with `ldmatrix`, shifts FP4
codes by two bits when the 8-bit-container kinds are used (`:834-835`), fetches the fragments of the next K block
before it multiplies the current one, and runs the mma with data and scale fragments side by side. Per weight byte:
one bulk copy, one `ldmatrix`, the mma; no arithmetic on the element for form 1.

**Basalt, decode.**

- Routed experts (`B/src/kernels/cuda/expert_tile.cuh`, `expert_tma.cuh`): 16-bit activations, weights as the A
  operand ("the weights as the MMA's M side", `expert_tile.cuh:2-3`). Bytes go to shared-memory stages with
  `cp.async`, 128 values of K per stage, "weights read once: evict-first" (`:8-9`, `:60-73`; the comment is not
  what the code of this version does: the policy register is created but not used, NVFP4 rows are staged with 8-byte
  `cp.async.ca` copies without a hint, `:66-70`, `:256`, and the 16-byte copy is a plain `.cg`, `:71-73`); in the pipelined
  variant one producer warp issues 16-byte copies that complete on a barrier and runs ahead while consumer warps
  compute (`expert_tma.cuh:7-12`). Each lane then converts its code words with four `cvt.rn.f16x2.e2m1x2` per 32-bit
  word (`expert_tile.cuh:90-95`), turns the block's scale byte into an f16 pair (`:105-110`) and multiplies. The K
  order is chosen so that a lane owns one whole 16-value block of every 64 and its code bytes are contiguous
  (`:18-20`). Four f16 mma per 64 values feed four FP32 chains that are added in a fixed order, then the expert's FP32
  scale (`:11-16`). "each weight is decoded once a tile" (`:7`), for up to the tile's count of tokens.
- Int8 rows, windows of 1 to 8 tokens (`B/src/models/qwen4exp/kernels/dense_sk.cu`): no tensor cores. "a warp owns a
  weight row and every lane holds a contiguous run of it in registers before the activations arrive (the loads are
  in flight beside the previous kernel's tail)" (`:3-4`); the exact int32 dot of each 32-value block comes from eight
  `__dp4a` per token (`:100-107`), then the float scales. Past 8 tokens "the same arithmetic on tensor cores"
  (`:2`, `:157`).
- Int8 rows on tensor cores (`B/src/models/qwen4exp/kernels/dense_tc.cu`): the codes "are the A operand as stored"
  (`:6`, said of Q8_0 codes; the int8 rows of this model take the same path, `:242-251`): four 4-byte words from two rows per instruction (`:247-248`), one s8 mma at K = 32 per 32-value block,
  then one `fmaf` with the activation block's scale per accumulator (`:250`). Weights arrive by 16-byte `cp.async`
  into a ring, "issued S - 1 chunks ahead across tile boundaries, the first ones before the grid dependency wait"
  (`:11-13`), or by one bulk copy per tile of 16 rows with two tiles in flight (`:889-906`). A separate small kernel
  asks for a later matrix to be brought into L2 in pieces of 65,536 bytes (`:1015-1030`).
- Hyper-connection matrices: E4M3 rows with one BF16 scale each, activations encoded to E4M3
  (`B/src/models/qwen4exp/kernels/hc_fp8_mix.cu:8-13`), multiplied with form 5 and all scale bytes 0x7F (the value
  1), because "On RTX 5090, block-scaled FP8 avoids the plain form's half-rate FP32 accumulation"
  (`B/include/basalt/kernels/fp8_tma/common.cuh:117-126`). A statement about another GPU; H1 tests it here.

**Basalt, prompt experts on form 1** (`B/src/prefill/moe_fp4.cu`): activations are operand A (16 tokens x 64 values)
and weights operand B (8 weight rows) (`:53`); fragments come through `ldmatrix` from padded rows, scale registers
are read once per step of 64 (`:625-627`); tiles of 64 tokens x 128 weight rows (`:2-3`). Optionally every
activation is sent as two FP4 terms, "its FP4 rounding and the FP4 rounding of what that leaves" (`:164`).

**Strata.**

- Decode, default: no tensor cores. A sub-warp of 8 lanes per row (`row_dot_20_sub8`, the case of 20 blocks of 32 values, K = 640 of
  Strata's own model, `S/engine/src/kernels/cuda/iq_kernels.cu:1766`; down product `native_down_lds_kernel`, `:6357`): codes are looked
  up to int8, multiplied with int8 activations by `dp4a`, one FP32 multiply per 16-value block. Its measurement on
  an RTX 5070 (64 distinct experts per call): 0.294 ms at one token per expert, "89%" of the card's memory bandwidth,
  0.335 ms and "79%" at four (`S/docs/NVFP4.md:267-274`).
- Decode on tensor cores, opt-in (`S/engine/src/kernels/cuda/nvfp4_decode_sm120.cu`): codes to int8 through
  `__byte_perm` (`:77`), one s8 mma at K = 16 per 16-value block (`:89`), `fmaf` with the two scales (`:162-163`). It
  is off by default because the plain kernel "is 3-6x faster at DFlash2 E/G=1..4" (`:395`).
- Prompt experts on form 1 (`S/engine/src/prefill/moe_fp4_tc.cu`): weights are operand A. "100% coalesced 32B/row
  weight loads: 8 consecutive lanes load 8 contiguous uint32 words of each 36B NVFP4 block" (`:10-11`), stored to
  shared memory in rows padded to 48 bytes (`:49`), then `ldmatrix` (`:117`); activations by `cp.async` (`:108`); one
  `__syncthreads()` per step of 64 (`:14-15`). Activations are rounded to FP4 with one UE4M3 scale per 16 and one FP32
  scale per 64 values (`:149`).
- Its dense FP4 kernel claims "4x Blackwell FP4 Tensor Core throughput (~800+ TFLOPS)"
  (`S/engine/src/prefill/dense_fp4_tc.cu:12`): a comment, on another GPU, not measured here.

What the three have in common: weights are read once per window or tile and multiplied with all its tokens; the
byte stream is laid out so that loads are contiguous and the activation side absorbs any reordering of K; for one
to eight tokens two of the three engines' fastest decode paths do not use tensor cores at all.

## 3. Ideas and hypotheses for our engine

None of these was run. Each lab program would follow `E/lab/README.md`: one question, started through
`pwsh -File tools\gpu.ps1`, under a minute, proven against a CPU computation first, reading tests on at least 512 MB
of distinct data with `lab::raw_read` from the same run next to the result. The folder names are proposals.

**H1. The tensor cores have slack; the byte stream sets the pace.**
- Why: with weights as A every mma consumes 512 bytes (2.3). 272 GB/s then need 5.3e8 mma per second, 1.1e7 per SM
  (derived from `E/AGENTS.md:64`, 48 SMs). With weights as B an mma consumes 256 bytes (8 rows x 32) and the need
  doubles to 2.2e7 per SM. If an SM can do several times that for every kind, the kind should be
  chosen by what it saves around the instruction (conversions, loads), not by its arithmetic rate.
- Experiment: `lab/mma-rate`. One kernel per kind (form 1; form 5 with unit scales; form 7; bf16 and f16 at K = 16;
  s8 at K = 32) that loops over mma on operands held in registers, with several independent accumulator sets per
  warp, at 1, 2, 4 and 8 warps per SM. A second set adds the 16 conversions and 16 multiplies per 4 mma of the
  decode path (2.6). Numbers: mma per second per SM for each kind, against 1.1e7; the ratio of form 7 to form 5
  (Basalt's "half-rate" note, 2.10). Conditions that make the number mean something: operands are random non-zero
  values that change between iterations (a register rotation is enough), the accumulators are written out and
  compared with a CPU sum, every run lasts at least 0.1 s, and the rate is reported per warp count so that the
  step from 1 to 8 warps shows whether the SM or the warp is the limit.
- Confirms: every kind runs at more than about five times 1.1e7 already with few warps. Kills: a kind below about
  2e7 per SM would itself limit the stream; then that kind is out for that matrix type.

**H2. The expert bytes can go into form 1 exactly as stored.**
- Why: 2.3 and 2.4. This is the path with no arithmetic per weight at all, and the layout rests on my reading of
  formulas and two figures. No engine has run the checkpoint's own nibble order through this instruction (2.4),
  so check 3 is the first evidence for it.
- Experiment: `lab/fp4-layout`, a correctness program, five checks. (1) Unit scales (0x38). For every pair (ka, kb) of
  K positions, 64 x 64: A has one non-zero code at (row ka mod 16, ka), B one at (kb, column kb mod 8); the output
  must be the product at that (row, column) when ka = kb and all zero otherwise. B all ones would show the row but
  not the K position, so both operands are one-hot. Run it with code 6 and with code 0.5 (E2M1's subnormal), and
  once more with every row and every column in turn at a fixed K, which also checks the accumulator positions.
  (2) All codes 1.0. E4M3 has only 15 normal powers of two (2^-6..2^8), so not every scale byte can be a different
  one: give each of the 16 rows its own set of four different powers for its four chunks (and unit scales on B),
  then each of the 8 columns its own set (unit scales on A); an output is 16 x the sum over the chunks, exact in
  FP32, and names the bytes that fed it. A second pass sets one chunk's scale to 0 on both sides in turn, which
  tells which byte of A's register meets which byte of B's. All of it for thread-id-a 0 and 1 and thread-id-b 0..3.
  (3) One real gate matrix (512 x 2048, bytes from the checkpoint, loaded as in 2.4) times 8 activation vectors
  rounded to FP4 on the CPU and packed in the checkpoint's order (value 2j in the low nibble of byte j, one scale
  byte per 16 values in ascending order), against a CPU sum in double precision; report the largest difference
  relative to the sum of the absolute products of that output, and whether the bits equal an FP32 sum in
  ascending K. (4) Scale bytes 0x00..0x08, 0x7E, 0x7F and 0x80..0xFF on a block of codes +-6, and again on a block of
  codes +-0.5: the factor the hardware applied, against the E4M3 value. (5) The same column computed alone and beside seven other columns:
  are the bits equal?
- Numbers: mismatches in (1) and (2) must be 0; (3) at most 1e-5 of the sum of absolute products (a wrong layout
  gives errors of the order of 1, rounding a few 1e-7); (4) decides whether the 498 blocks of 2.4
  need the exact rewrite [N4]; (5) decides whether a token's bits can be independent of its window on this path.
- Kills: a mismatch in (1) or (2) means 2.3 is wrong and has to be corrected from the probe's output before any
  kernel is written.

**H3. With fewer than 8 tokens the idle columns can carry more FP4 terms of the same activation.**
- Why: an mma always computes 8 columns (2.3). A second column can hold the FP4 rounding of what the first rounding
  left over, with its own block scales (scale_B is per column); the weights' fragment and the weight traffic are the
  same. A window of 1, 2 or 4 tokens has room for 8, 4 or 2 terms per token. Basalt and Strata both built a
  two-term mode, and on Strata's model two terms were closer to FP16 than int8 activations (2.5). If a few terms
  reach 16-bit quality, the experts need no decoding at all (2.6 table: 1 mma against 4 mma, 16 conversions and 16
  multiplies).
- Experiment A (CPU, numpy): real x and h rows from the reference model's dump; for 1, 2, 3, 4 and 8 terms compute
  the gate, up and down products with the checkpoint's codes and compare with the product on unrounded
  activations. Numbers: relative error per layer and per term count, next to bf16 and int8 activations and next to
  the reference W4A4 form with the stored `input_scale` (`05-nvfp4.md` 4.4).
- Experiment B (end to end, once the engine can be compared with the reference): KLD and top-1 per term count.
- Kills: two terms worse than int8 activations, or the term count needed for 16-bit quality larger than the columns
  a typical window leaves free.

**H4. The read ceiling itself may move with the form of the load.**
- Why: 272 GB/s was measured with 16-byte `.cs` loads only (2.7). 32-byte loads halve the instructions per byte;
  `L1::no_allocate`, `L2::evict_first`, `.nc` and the prefetch-size hints change what the caches do.
- Experiment: `lab/raw-read-forms`, `lab::raw_read`'s kernel with the load swapped: `.cs.v4`, `.cs.v8`,
  `L1::no_allocate.v8`, `L1::no_allocate.L2::evict_first.v8`, `.nc.v4`, `.nc.v8`, `.L2::256B.v4`, and each with a bulk
  L2 prefetch issued 1, 4 and 16 MiB ahead. Number: GB/s, best of 10 and median, against 272 and 263.
- Condition: the base form runs in the same program, interleaved with the others, because best and median of the
  base already differ by 3 % (272 against 263); a form counts as faster only if its median beats the base's best.
- Confirms or kills: any form more than 3 % above the 16-byte `.cs` load becomes the new ceiling and the default
  load of every kernel; if none is, the choice of form is free and the kernels can use what suits their layout.

**H5. Find the path into fragments that keeps the ceiling for FP4 in stored order.**
- Why: for form 1 a lane needs four 4-byte words from four places (2.3), so the widest loads do not fit directly.
- Experiment: `lab/fp4-stream`, the full expert product (form 1, 8 FP4 activation columns, correct against the CPU)
  with the weight path swapped: (a) four 4-byte loads per lane straight into fragment registers; (b) 16-byte
  `cp.async` into a ring of stages, then `ldmatrix`; (c) one `cp.async.bulk` per tile of 16 rows, then `ldmatrix`;
  (d) 32-byte register loads by a quarter of the lanes, stored to shared memory, then `ldmatrix` (Strata's way,
  2.10); each with and without a bulk L2 prefetch ahead. Two data sets: one long matrix, and experts of 1.77 MB
  picked at random from at least 512 MB. Numbers: GB/s of code and scale bytes, percent of the ceiling of the same
  run.
- Decision: the best path becomes the engine's expert loader; the same skeleton with the instruction swapped
  serves int8 and E4M3 rows, since their bytes sit in the same places (2.3). If no path reaches about 85 % of the
  ceiling, H6 is next.

**H6. Store the experts in fragment order, so that one 16-byte load per lane is a whole fragment.**
- Why: the 512 bytes of a tile of 16 rows x 64 values can be stored lane by lane (lane l's four words at byte
  16 l), and its 64 scale bytes word by word for the lanes that pass them. Then a warp reads 512 contiguous bytes
  with one instruction and no shared memory is involved. It is a permutation of the same bytes, so still one copy
  of every weight (`E/AGENTS.md:21`); the price is a pass over 15.0 GiB of codes and 1.9 GiB of scales at load time
  (`E/docs/spec/tensors-main.patterns.txt:23-32`) and a layout that a decoding path (2.6) would have to follow too.
- Experiment: `lab/fp4-fragorder`, H5's product on the re-laid-out bytes with one `ld.global.v4.u32` per lane and mma.
  Numbers: GB/s against the best of H5; seconds to permute 17 GiB.
- Kills: less than about 10 % faster than the best of H5.

**H7. One scale load can serve several steps of K through the thread selectors.**
- Why: scale_A is taken from lanes 0 and 1 of a quad when thread-id-a is 0 and from lanes 2 and 3 when it is 1;
  scale_B from the lane named by thread-id-b (2.3). So lanes 0, 1 can hold the scale words of step s and lanes 2, 3
  those of step s + 1, and on the B side the four lanes of a quad the words of four steps. Every lane then loads
  one useful word, and scale loads per mma halve (A) or quarter (B).
- Experiment: inside `lab/fp4-layout`: the lanes that are not selected carry 0x7F7F7F7F (NaN); consecutive mma use
  thread-id-a 0, 1 and thread-id-b 0..3, once written as constants and once taken from registers that change at run
  time (2.3). Number: mismatches against the CPU, must be 0; then the GB/s difference in
  H5's kernel.
- Kills: any mismatch.

**H8. BF16 matrices can stream as stored with whole 32-byte loads per lane.**
- Why: without block scales nothing ties a K position to a neighbour, and a dot product does not depend on the
  order of K. If lane (g, t) loads 32 contiguous bytes of row g and 32 of row g + 8, it holds reg 0 and reg 2 (and
  reg 1 and reg 3) for four mma: values 16t..16t+15 of a step of 64 instead of the manual's scattered ones. The
  activation lanes do the same with their token's row, so nothing is reordered in memory; only the assignment of
  bytes to registers is fixed once. A warp then reads 2,048 bytes with two instructions for four mma. Basalt's f16
  expert tile chooses its K order by the same argument (2.10). This covers 4.3 GiB of the 4.84 GiB per token.
- Experiment: `lab/stream-bf16`. First a correctness check: one bf16 mma with a single non-zero pair of operands
  whose exact product needs 16 significant bits, for a few hundred pairs; is the FP32 result the exact product or a
  rounded one (2.6)? Then a product of 512 MB of random BF16 rows with 1, 2, 4 and 8 bf16 activation columns:
  (a) 32-byte loads per lane as described; (b) the same with 16-byte loads; (c) `cp.async` ring and `ldmatrix`;
  (d) no tensor cores, one `fma.rn.f32.bf16` per weight and token. Numbers: GB/s and percent of the ceiling per
  column count.
  The 32-byte loads need every row on a 32-byte boundary (2.7 a); the loader has to place the matrices so.
- Kills: (a) not above (c), or far below the ceiling.

**H9. For 1 to 4 tokens plain cores may be as fast as tensor cores.**
- Why: two of the three engines' fastest decode kernels use `dp4a` (2.10), and Strata reports 89 % of its card's
  memory bandwidth at one token per expert, 79 % at four. On tensor cores extra tokens are free up to 8; on plain
  cores each token costs.
- Experiment: `lab/expert-small`, one expert stage for 1, 2, 4 and 8 tokens: (a) form 1 as stored with FP4
  activations; (b) decode to f16 and f16 mma; (c) codes to int8 and `dp4a` with int8 activations; (d) decode to bf16
  and `fma.rn.f32.bf16`. Numbers: GB/s of expert bytes and microseconds per expert for each token count; the error
  of each from H3's experiment A.
- Decision: per token count, the fastest path whose error the project accepts.

**H10. For the experts, start-up costs weigh as much as GB/s.**
- Why: one expert is 1.77 MB, 6.5 us of reading at the ceiling; the 8 experts of a layer are 14.2 MB, 52 us
  (derived). A launch costs "18 us; inside a CUDA graph 0.44 to 0.75 us" (`E/AGENTS.md:66`), and a staged pipeline
  needs time before it flows. The weights are constant, so their reads may start before the previous kernel has
  finished (2.7 f), and the router knows the 8 experts before the expert kernel starts.
- Experiment: `lab/expert-start`, one layer's expert stage on experts picked at random from at least 512 MB, after
  a dummy kernel of known length: blocks per SM 1, 2, 4; stages 2, 3, 4; with and without `griddepcontrol` and
  reads before the wait; with and without a bulk L2 prefetch of the 8 experts issued by the kernel before.
  Numbers: microseconds for the stage against 52, and the same as GB/s.
- Kills: a variant that does not shorten the stage is dropped; if the stage stays far above 52 us in every
  variant, the limit is not the stream and the kernel structure has to change.

## 4. Open questions

1. **Scale bytes the manual does not cover.** What does form 1 do with a subnormal UE4M3 byte (0x01..0x07, 498 blocks
   of the checkpoint), with 0x00, with 0x7F and with a set top bit? The manual: "handling of subnormal inputs" is
   "unspecified" (PTX:35574). Basalt masks bit 7 and 0x7F before the instruction, and its test with subnormal
   scales hints that they work (2.4). Settles it: H2, check 4. If the answer is bad, the exact rewrite [N4] fixes the 498
   blocks at load time.
2. **The fragment layouts of 2.3 are read from formulas and figures, not observed.** Above all the order of the four
   scale bytes, which lane of a pair carries which rows, and whether the lanes that are not selected are ignored.
   Settles it: H2, checks 1 and 2, and H7.
3. **How many mma per second an SM of this GPU executes for each kind**, and whether the plain FP8 form is slower
   than the block-scaled one with unit scales, as Basalt says of the RTX 5090. Settles it: H1.
4. **Is 272 GB/s the ceiling for every form of load, and which path into mma fragments keeps it?** Settles it: H4,
   H5, H6, H8.
5. **Do the forms that assemble also run?** Basalt reports a trap on sm_120 for the 8-byte `cp.async` with an L2 hint,
   a form ptxas accepts here (F09). Settles it: a lab program that executes every form the engine will use once on
   the GPU; the `.cu` files of the compile check (`X/ptxcheck/out/`) are a start.
6. **Does nvcc 13.5 generate correct code for sm_121a at `-O3`?** Strata met miscompilation with 13.2.0 and 13.2.1
   for sm_120 (2.1), and there is no disassembler in this toolkit to look at the result. Settles it: the lab rule
   that every kernel is proven against the CPU, kept for every kernel of the server as well.
7. **Are a token's bits independent of its window on tensor cores?** Order and rounding of the accumulation are
   unspecified (PTX:35567-35582). Whether an output element depends only on its own row and column, and whether
   the same operands always give the same bits, has to be observed. Settles it: H2, check 5, repeated for the bf16
   and s8 forms. It decides whether a verified draft token can be kept without recomputing it alone. The
   same runs show whether the bf16 form multiplies exactly (2.6; H8, first check).
8. **How many FP4 terms give the quality of 16-bit activations on this model, and which activation width is the
   reference at all?** The second half is open in `05-nvfp4.md` (questions 2 and 3). Settles it: H3.
9. **Facts about this GPU that no document here gives:** the shared memory per block the runtime grants on request
   (`cudaDevAttrMaxSharedMemoryPerBlockOptin`), the size of a cache line or L2 sector, the layout of shared-memory
   banks behind Strata's and Basalt's row padding, and whether `ld.global.nc` uses a faster path. Settles it: one
   `cudaDeviceGetAttribute` call in the probe; H4; an `ldmatrix` timing with and without padded rows.
10. **What each PTX form costs in machine instructions.** Not visible without `cuobjdump` or `nvdisasm`, which are
    not in `TK/bin`. Whether to add them is the orchestrator's decision (nothing may be installed by a task); until
    then every cost is a measurement.
11. **Is the tile header's `scaled_mma` usable?** `TK/include/crt/cuda_tile.h` declares a block-scaled product for
    E2M1 with E4M3 scales (2.9). Whether nvcc 13.5 compiles it for sm_121a, which PTX it emits and whether it can
    be combined with our own loads is not known. Settles it: one compile-only test with `--keep`, reading the PTX.
    It would not replace inline PTX for the hot kernels, but it could give a second, independent statement of the
    fragment layout.
12. **Does the checkpoint's nibble order really need no repacking?** By the manual yes (2.4), but both engines
    repack into ggml's order first, so no code base has shown it. Settles it: H2, check 3.

## 5. Verification (fact check)

Done by a second engineer on 2026-12-07, who assumed the file contained errors. Nothing ran on the GPU and no
server was touched. `V` is the checker's scratch folder `<ref>/scratch/10-gpu-instructions-verify/`.

### 5.1 What was checked, and how

- **Quotes.** All 144 quoted passages were searched in their sources (`PY V/quotes.py`, output `V/quotes_out.txt`).
  The PTX quotes are at or next to the cited lines. The quotes from Basalt, Strata, CUTLASS, the toolkit, Model
  Optimizer and this project were read in place.
- **mma forms (2.2).** Shapes, element types, kinds, scale types and scale counts against PTX:31600-32420 and the
  syntax and notes at PTX:35405-35760. The table of forms 1-8 is right.
- **Fragment layouts (2.3).** Recomputed from the manual's formulas (PTX:34440-35210) for A, B and the
  accumulator, compared with Figure 96 and decoded from CUTLASS's layouts
  (`CUT/include_cute_atom_mma_traits_sm120.hpp:152-164`): they agree with the tables and with the byte view. The
  scale lanes agree with CUTLASS, Basalt (`B/src/prefill/moe_fp4.cu:582`, `:627`) and Strata
  (`S/engine/src/prefill/moe_fp4_tc.cu:222`, `:372`). The `ldmatrix` byte mapping of 2.7 (d) against
  PTX:36033-36330.
- **Compile results ([C], [C2]..[C5]).** Not run again. The writer's generator and result files in `X` were read:
  the test kernels are `__global__`, so every form reaches ptxas; 129 files; accepted 98 for sm_121a, 97 for
  sm_121f, 65 for plain sm_121; the lists of what each target rejects are as the file says.
- **[N1], [N2].** Re-scanned independently, all 2,013,265,920 scale bytes of the 30,720 tensors (`PY V/rescan.py`,
  output `V/rescan_out.txt`): no byte with the top bit, no 0x7F, no 0x00; 498 bytes below 0x08 (415, 32, 25, 8, 12,
  3, 3 for 0x01..0x07); 125 distinct values, smallest 0x01, largest 0x7E, median 0x6B; the four tensors and their
  counts as in 2.4; file offsets all divisible by 4, 26,430 by 8, none by 16. Identical to the file.
- **[N3], [N4].** Recomputed (`PY V/exact.py`): 882 distinct non-zero products code x scale, at most 6 significant
  bits, none inexact in f16 or bf16, range 2^-10 to 2688; a normal-scale rewrite exists for 0x01..0x07, and for 0x01
  only with code 0.5 (scale 0x0C). Basalt's comment says "at most 5 significant bits"
  (`B/src/kernels/cuda/expert_tile.cuh:11-12`); 1.5 x 1.875 = 45/16 needs 6, so the file's 6 stands.
- **Counts.** 1,024 mma per matrix, 983,040 per token, 1,572,864 code and 196,608 scale bytes per expert, 15.0 and
  1.9 GiB, 5.3e8 mma per second and 1.1e7 per SM, 6.5 and 52 microseconds: all recomputed, all right.
- **Toolkit and build.** The files in `TK/bin`, the nvcc version, the cited header lines, `E/CMakeLists.txt:3-4`
  and the flags in `build/main/build.ninja`.
- **Reference kernels (2.5, 2.10).** Every cited line of Basalt and Strata was read.

### 5.2 What was changed, with the evidence

1. **2.9 said the tile header has no E2M1 products and no block scales. It has.** `TK/include/crt/cuda_tile.h`
   declares `scaled_mma` (`:3374-3380`) with element rules that include E2M1 data with E4M3 scales per 16 values
   (`:3336-3345`). Rewritten; summary fact 10 qualified; open question 11 added. The conclusion (inline PTX for
   the kernels) stays, for a different reason: the header gives no control over lanes and loads.
2. **Missing fact: neither engine feeds the checkpoint's bytes as stored.** Both repack into ggml's 36-byte block
   with the nibble pairing (j, j + 8) (`B/tools/convert/checkpoint.py:115-131`,
   `B/src/kernels/cpu/ggml/ggml_quants.c:1525-1538`, `S/engine/src/kernels/cuda/nvfp4_decode_sm120.cu:7-8`). The file
   read as if the engines were evidence for H2; they are evidence for the lane and scale layout only. New bullet
   in 2.4 with the three consequences, summary fact 2 qualified, H2 and open question 12 say that check 3 is the
   first evidence.
3. **H2, check 1 could not find a wrong K position** (one-hot A against B all ones shows only the row), **and
   check 2 asked for more different powers of two than E4M3 has** (15 normal ones against 64 scale bytes). Both
   rewritten so that they can fail; check 3 now names the packing of the activations and has a pass limit; checks
   1 and 4 also use code 0.5.
4. **Summary fact 5 claimed 16 x 8 outputs and 512 bytes for every mma.** True for the full-size forms of this
   file; the manual also has forms with 256 bytes of A (8-bit at K = 16, bf16 and f16 at K = 8) and 8 x 8 shapes
   (PTX:35415-35489). Reworded. Added what was missing for the other orientation: with weights as B an mma takes
   256 bytes, so the rate the stream needs doubles to 2.2e7 per SM (fact 6, H1).
5. **2.4 said the tiled scale order "was undone at export".** The source shows only that the export can undo it
   when a scale arrives in that order (`unified_export_hf.py:636-647`). Replaced by what is known: the shape, and a
   data check made here: all 498 subnormal-scale blocks pair with 16 codes of +-6 in plain [row][block] order and
   at most 3 do with the pairing shifted by one block.
6. **2.3 said Figure 46 gives the lane of rows g and g + 8.** The figure shows two stacked blocks of 8 rows and
   does not name the lane; the assignment rests on CUTLASS and the two engines. Said so. Added that the manual's
   examples pass scales as plain registers and selectors as `.u16` registers (PTX:35979-36031).
7. **Subnormal and invalid scale bytes: evidence the file did not have.** The manual's NaN rule for UE4M3
   (PTX:3555-3558), Basalt's masking of bit 7 and of 0x7F (`B/src/prefill/moe_fp4.cu:614-616`), and Basalt's test
   with subnormal scales and a 1e-5 limit. New bullet in 2.4, open question 1 extended. "About 2,300 times
   smaller" was the figure for the largest of these weights only; now "2,300 to 16,000".
8. **2.7 (d) lacked the `ldmatrix` alignment rule** (row addresses multiples of 16, PTX:36249-36250). Added.
9. **2.10, Basalt's expert tile:** the quoted "evict-first" is a comment the code of 0.7.1 does not carry out (the
   policy is created and ignored; 8-byte copies `.ca` without a hint, 16-byte copies plain `.cg`:
   `B/src/kernels/cuda/expert_tile.cuh:61-73`, `:256`). The quote "are the A operand as stored" is about Q8_0
   codes (`dense_tc.cu:6`); the int8 rows are `:242-251`. Strata's `row_dot_20_sub8` is the K = 640 case of
   Strata's model. All three marked.
10. **2.9 said no header reaches these instructions.** `cp.async`, the barrier and the packed FP32 multiply-add
    have header functions (`TK/include/cuda_pipeline_primitives.h`, `cuda_awbarrier_primitives.h`,
    `crt/sm_100_rt.h`), without cache hints or bulk copies. Added.
11. Smaller: Tables 44 and 45 end at PTX:32320, not 32290. H1 got conditions (changing non-zero operands, results
    checked, rate per warp count), H4 a rule against run-to-run noise, H7 selectors from registers, H8 the 32-byte
    alignment it needs.

### 5.3 What stays unverified

- **Nothing here was executed on the GPU.** Every fragment layout is the manual's formulas plus three code bases
  that agree. That is strong for lanes, registers and scale lanes; it is not an observation on sm_121a. H2 has to
  run before a kernel relies on it.
- **The checkpoint's nibble order on form 1** (new open question 12): right by the manual, used by no engine.
- **What the hardware does with subnormal scale bytes, 0x00, 0x7F and bit 7.** Basalt's test is a hint only; it
  was not run, and the estimate of the error a flush to zero would cause is the checker's, not computed from the
  test's data.
- **`scaled_mma`** was read in the header, not compiled; the header functions for `cp.async` and barriers likewise.
- **Not read again in context, only found by the quote search:** the PTX passages of 2.7 (b), (c), (e), (f) and
  2.8 (prefetch, `createpolicy`, `cp.async`, `cp.async.bulk`, `griddepcontrol`, `tcgen05`, `wgmma`, packed
  arithmetic). **Not checked at all:** the CUTLASS collective (`...sm120_blockscaled_mma_tma.hpp:627-661`,
  `:834-835`) and `CUT/include_cutlass_detail_sm100_blockscaled_layout.hpp:51-58`, `E/lab/README.md` and
  `E/lab/common/lab.h`, the sections of the sibling files `05-nvfp4.md`, `15-platform.md` and the Basalt decode
  spec that this file points to, the instructions Basalt uses for copies that complete on a barrier
  (`cp.async.mbarrier.arrive.noinc`, `fence.proxy.async.shared::cta`: they are in the manual, PTX:27658 and
  PTX:25412, but were not put through ptxas for sm_121a), and Strata's and Basalt's own speed figures, which are
  for other GPUs.
- **Every statement about speed** (which load keeps 272 GB/s, the mma rate per SM, whether the plain FP8 form is
  slower) is a hypothesis of section 3, as the file already says.

