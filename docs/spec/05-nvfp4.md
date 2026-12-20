# 05 - Quantised storage: NVFP4 experts and the FP8 n-gram table

Written 2026-12-07. Every formula below was checked against the real checkpoint with numpy on the CPU
(scripts in `<ref>/scratch/05-nvfp4/`; results in section 4.8). Nothing here was run on the GPU.

Sources and the short names used in citations (`name:line`):

| Short name | What | Where |
| --- | --- | --- |
| `HF` | PyTorch model code (decides the structure) | `<ref>/transformers/qwen4_moe/modeling_qwen4_moe.py` |
| `HFMAP` | transformers checkpoint-name mapping | `<ref>/web/transformers-moe/conversion_mapping.py` |
| `MO/` | NVIDIA Model Optimizer, commit 56e8d564db99 (the commit the checkpoint's README names) | `<ref>/web/modelopt/src-56e8d564/modelopt/torch/` |
| `SG/` | SGLang, upstream `sgl-project/sglang` main, commit 5966359b2deb (2026-12-07) | `<ref>/web/sglang-main/src/python/sglang/srt/` |
| `FI` | flashinfer main (2026-12-07), the FP4 quantiser SGLang calls | `<ref>/web/flashinfer/csrc/nv_internal/tensorrt_llm/kernels/quantization_utils.cuh` |
| `FIM/` | flashinfer main, commit dcd476e13c79 (2026-12-07; the same files as `FI`): the fused MoE kernels and the Python quantiser front ends. File names are the repository paths with `/` written as `_`; cited below by their last part | `<ref>/web/flashinfer-moe/src/` |
| `CUDA/` | CUDA 13.5 SDK headers of this machine | `%ProgramFiles%/NVIDIA GPU Computing Toolkit/CUDA/v13.5/include/` |
| `PTX` | PTX ISA text | `<ref>/web/ptx-isa/ptx-index.txt` |
| `LC`, `LCG` | llama.cpp model file and graph helpers | `<ref>/llama.cpp/src-models/qwen4exp.cpp`, `<ref>/web/llama.cpp-extra/src_llama-graph.cpp` |
| `LCC/` | llama.cpp CUDA back end, master commit 8b8662c3707c (2026-12-07): `ggml-cuda.cu`, `quantize.cu`, `quantize.cuh`, `mmq.cu`, `mmq.cuh`, `mmid.cu`, `mmid.cuh`, `mmvq.cu`, `mmvf.cu`, `mmf.cu` | `<ref>/web/llama.cpp-nvfp4/ggml-cuda_<file>` |
| `LCX/` | the same commit of that back end, the files `LCC/` lacks: `mmq-few.cu`, `mmvq.cuh`, `vecdotq.cuh`, `common.cuh`, `getrows.cu` | `<ref>/web/llama.cpp-nvfp4-cross/ggml-cuda_<file>` |
| `BA/` | Basalt 0.7.1 | `<basalt>-0.7.1/` |
| `ST/` | Strata (also holds llama.cpp's converter and ggml, unchanged, from llama.cpp commit 3cf03257f219) | `<dev>/Strata/` |
| `CKPT/` | the checkpoint | `<models>/RadixArk-Qwen4-35B-A3B-NVFP4/` |

The SGLang fork the checkpoint was made for (`radixark/sglang-day0-qwen4`) is not public (HTTP 404), so `SG/` is
upstream SGLang. See open question 1.

## 1. What this part does

The checkpoint stores two things in fewer than 16 bits per value: the 30,720 routed-expert matrices (40 layers x 256
experts x gate, up, down) as NVFP4, and the PLE n-gram table (160,003,584 rows x 128 values) as FP8.
This part turns those bytes back into numbers: `weight = E2M1[4-bit code] * E4M3[block scale byte] * weight_scale_2`
and `table value = E4M3[byte] * weight_scale`.
It also defines the 4-bit form of the experts' inputs (W4A4) that the checkpoint was calibrated for; the `input_scale`
tensors exist only for that.

Where it sits: it is the storage layer under two other parts. The routed experts are used in every one of the 40
layers, after the router has picked 8 of 256 (`HF:698-702`: `down(silu(gate x) * (up x))`, times the routing weight).
The n-gram table is read by the one PLE layer, 16 rows per token (`HF:908`). Everything else in the checkpoint
(1,255 tensors: attention, hyper-connections, shared experts, routers, norms, embeddings, head, vision, the whole MTP
layer with its own experts) is BF16 and is read as `float32 bits = uint16 << 16`. Three I64 tensors hold PLE hash
constants.

## 2. Config values it uses

`CKPT/config.json`:

| Key | Value | Use here |
| --- | --- | --- |
| `text_config.hidden_size` | 2048 | H: columns of gate/up, rows of down |
| `text_config.moe_intermediate_size` | 512 | I: rows of gate/up, columns of down |
| `text_config.num_experts` | 256 | experts per layer |
| `text_config.num_experts_per_tok` | 8 | experts read per token and layer |
| `text_config.num_hidden_layers` | 40 | layers |
| `text_config.hidden_act` | "silu" | between gate/up and down |
| `text_config.dtype` | "bfloat16" | dtype of everything not quantised |
| `text_config.ple_embed_dim` | 2048 | 16 rows x 128 |
| `text_config.ngram_size` | 3 | heads = (3 - 1) x 8 = 16 (`HF:803`) |
| `text_config.heads_per_ngram` | 8 | |
| `text_config.ngram_vocab_size_base` | 10000000 | head sizes: the 16 primes after 9,999,999 (`HF:816`) |
| `text_config.make_ngram_vocab_size_divisible_by` | 512 | rows = ceil(160,003,086 / 512) x 512 = 160,003,584 (`HF:826-828`) |
| `text_config.split_ngram_parts` | 128 | shards; 160,003,584 / 128 = 1,250,028 rows each |
| `text_config.ple_layer_ids` | [2] | which layer has the PLE (its tensors are named `layers.1.ple...`; see the PLE spec) |
| `quantization_config.quant_algo` | "MIXED_PRECISION" | |
| `quantization_config.quant_method` | "modelopt" | |
| `quantization_config.producer` | {"name": "modelopt", "version": "0.48.0"} | |
| `quantization_config.config_groups.group_0.weights` | {"dynamic": false, "num_bits": 4, "type": "float", "group_size": 16} | NVFP4 weights, block of 16 |
| `quantization_config.config_groups.group_0.input_activations` | {"dynamic": false, "num_bits": 4, "type": "float", "group_size": 16} | W4A4: inputs meant to be 4-bit too |
| `quantization_config.config_groups.group_0.targets` | the 40 names `model.language_model.layers.N.mlp.experts` | |
| `quantization_config.config_groups.group_1.weights` | {"dynamic": false, "num_bits": 8, "type": "float"} | FP8 table |
| `quantization_config.config_groups.group_1.input_activations` | {"dynamic": false, "num_bits": 8, "type": "float"} | no meaning for a table (its input is row numbers; there is no `input_scale` tensor) |
| `quantization_config.config_groups.group_1.targets` | ["model.language_model.layers.1.ple.ple_embedding.ngram_embedding"] | |
| `quantization_config.ignore` | 248 patterns | everything else stays BF16 |

`CKPT/hf_quant_config.json` says the same in Model Optimizer's own form: `producer` = {"name": "modelopt", "version":
"0.48.0"}, `quantization.quant_algo` = "MIXED_PRECISION", `quantization.kv_cache_quant_algo` = null,
`quantization.quantized_layers` = 40 entries `{"quant_algo": "NVFP4", "group_size": 16}` plus one `{"quant_algo": "FP8"}`,
`quantization.exclude_modules` = 248 patterns (among them `mtp*`).

The two `group_0` dictionaries are constants that Model Optimizer writes for the name "NVFP4"
(`MO/export/convert_hf_config.py:67-76`). `"dynamic": false` on the inputs means only that the global activation scale is a
stored constant (`input_scale`); the per-16 scales of activations cannot be stored and are computed at run time (4.4).
The name "NVFP4" (not "W4A16_NVFP4") is chosen when the calibrated model had an enabled input quantiser
(`MO/export/quant_utils.py:574-606`).

Constants: block size 16 values; 2 codes per byte; E2M1 largest value 6; E4M3 largest value 448
(`MO/quantization/utils/numeric_utils.py:39-40`); 6 x 448 = 2688.

## 3. Tensors

### 3.1 Routed experts

Prefix `model.language_model.layers.{L}.mlp.experts.{e}.` with L = 0..39, e = 0..255. All shapes are [rows, columns] in
row-major order.

| Name | dtype | Shape | Bytes | Meaning |
| --- | --- | --- | ---: | --- |
| `gate_proj.weight` | U8 | [512, 1024] | 524,288 | codes of G [512, 2048], two per byte |
| `gate_proj.weight_scale` | F8_E4M3 | [512, 128] | 65,536 | block scales of G |
| `gate_proj.weight_scale_2` | F32 | [] | 4 | scale of all of G |
| `gate_proj.input_scale` | F32 | [] | 4 | activation scale of x, the input of G and U |
| `up_proj.weight` | U8 | [512, 1024] | 524,288 | codes of U [512, 2048] |
| `up_proj.weight_scale` | F8_E4M3 | [512, 128] | 65,536 | block scales of U |
| `up_proj.weight_scale_2` | F32 | [] | 4 | scale of all of U (always equal to gate's, 3.3) |
| `up_proj.input_scale` | F32 | [] | 4 | equal to `gate_proj.input_scale` |
| `down_proj.weight` | U8 | [2048, 256] | 524,288 | codes of D [2048, 512] |
| `down_proj.weight_scale` | F8_E4M3 | [2048, 32] | 65,536 | block scales of D |
| `down_proj.weight_scale_2` | F32 | [] | 4 | scale of all of D |
| `down_proj.input_scale` | F32 | [] | 4 | activation scale of h, the input of D |

Index convention (PyTorch `Linear`): row = output, column = input, `y[r] = sum over c of W[r][c] * x[c]`.

- G and U: 512 rows (the expert's hidden units), 2048 columns (the model's hidden dimensions).
- D: 2048 rows (hidden dimensions), 512 columns (the expert's hidden units; column j is the unit of row j of G and U).
- Value `W[r][c]` is one nibble of byte `weight[r][c >> 1]`: the LOW nibble when c is even, the HIGH nibble when c is odd.
- Block scale byte `weight_scale[r][c >> 4]`: one scale for 16 consecutive columns of one row, so blocks run along the
  INPUT axis. 16 values = 8 code bytes.

The PyTorch model holds the same matrices fused: `gate_up_proj[e]` [1024, 2048] = G on top of U (rows 0-511 gate, rows
512-1023 up; `HFMAP:1540-1548`, `HF:676`, `HF:698`), and `down_proj[e]` [2048, 512] (`HFMAP:1549-1553`, `HF:677`, `HF:700`).
The BF16 experts of the MTP layer in this checkpoint are stored in that fused form
(`mtp.layers.0.mlp.experts.gate_up_proj` BF16 [256, 1024, 2048], `...down_proj` BF16 [256, 2048, 512]).

### 3.2 N-gram table

Prefix `model.language_model.layers.1.ple.ple_embedding.`.

| Name | dtype | Shape | Bytes | Meaning |
| --- | --- | --- | ---: | --- |
| `ngram_embedding.shard_{k}.weight`, k = 0..127 | F8_E4M3 | [1250028, 128] | 160,003,584 each | rows k x 1,250,028 ... of the table |
| `ngram_embedding.weight_scale` | F32 | [1] | 4 | scale of the whole table |

One row = one hash head's 128 values for one hashed n-gram; row = table index, column = feature. A token reads 16 rows,
one per head, and lays them side by side: features `128 * head + column` of the 2048-wide PLE embedding (`HF:908`).
The three I64 tensors next to it (`ngram_heads_vocab_sizes` [16], `ngram_heads_offsets` [16], `layer_multipliers` [3])
produce the row numbers and belong to the PLE spec. Their values, for the storage arithmetic: head sizes 10000019,
10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261,
10000271, 10000303, 10000339 (sum 160,003,086); offsets = running sum starting at 0. Rows 160,003,086..160,003,583 (498
rows) are padding: never addressed, and not zero (small values, rms about 0.013).

Trap: `weight_scale` means a per-block E4M3 tensor for the experts and a single F32 number for the table. The table has
no `weight_scale_2` and no `input_scale`.

### 3.3 Sizes

| Unit | Codes | Block scales | F32 scalars | Total bytes |
| --- | ---: | ---: | ---: | ---: |
| one matrix (G, U or D) | 524,288 | 65,536 | 8 | 589,832 |
| one expert | 1,572,864 | 196,608 | 24 | 1,769,496 |
| one layer (256 experts) | 402,653,184 | 50,331,648 | 6,144 | 452,990,976 |
| 40 layers | 16,106,127,360 | 2,013,265,920 | 245,760 | 18,119,639,040 |
| n-gram shard | | | | 160,003,584 |
| n-gram table | | | 4 | 20,480,458,756 |

4.5 bits per weight (4 + 8/16). The quantised part is 38.6 GB of the checkpoint's 46.86 GB. Each matrix has
1,048,576 weights and 65,536 blocks.

Facts measured over ALL tensors of the checkpoint (scripts `t3_scan.py`, `t4_small_scales.py`, `t6_degenerate.py`,
`t9_table_scan.py`, `t11_scalars.py`):

- Block scale bytes (2,013,265,920): every byte is in 0x01..0x7E. No sign bit, no 0x00, no 0x7F. So they are valid
  unsigned E4M3 (UE4M3) as they stand.
- 498 blocks have a subnormal scale byte (0x01: 415, 0x02: 32, 0x03: 25, 0x04: 8, 0x05: 12, 0x06: 3, 0x07: 3). 497 of
  them are in layer 9 expert 215 (gate 188, up 151, down 158), one is in the gate matrix of layer 12 expert 97. In each of them all 16
  codes are +6 or -6; they decode to at most 4.73e-6 in magnitude. Decode them like any other block.
- The largest scale byte of a matrix is not always 0x7E (448): it is 0x7E in 9,792 of 10,240 down matrices (else
  0x70..0x7D), in 7,219 gate matrices (else 0x72..0x7D) and in 6,395 up matrices (else 0x6C..0x7D).
  125 of the 126 byte values 0x01..0x7E occur; 0x10 never does.
- `weight_scale_2`: finite and > 0 in all 30,720; range 4.52e-5 .. 1.00e-3. Gate and up of one expert hold the SAME
  value in all 10,240 experts; down has its own (equal to gate's in 58 experts only).
  `2688 * weight_scale_2` (the largest magnitude a matrix can hold) is 0.1245..2.6875 for gate/up and 0.1216..1.8203 for
  down. It is a BF16 number to within 1 ulp of f32 in all 30,720: the f32 product is exactly a BF16 number in 25,223
  (gate 8,451, up 8,451, down 8,321) and at most 7.3e-8 (relative) away from one in the rest.
- `input_scale`: finite and > 0; gate = up in every expert; ALL 256 experts of a layer hold the same gate/up value and
  the same down value. So the model has 80 activation scales: one for x and one for h per layer. `2688 * input_scale`
  is 4.41..21.75 for x and 11.8..208 for h (table in 4.4), a BF16 number to within 1 ulp of f32 in all 80 (the f32
  product is exactly one in 63: x 33, h 30).
- 4-bit codes (layers 0, 13, 26, 39; 3.2e9 codes): code 0 (+0) 4.251 %, code 8 (-0) 4.251 %. Magnitudes 0: 8.50 %,
  0.5: 16.82 %, 1: 15.16 %, 1.5: 13.53 %, 2: 14.78 %, 3: 13.87 %, 4: 11.31 %, 6: 6.02 %. Signs are balanced (50.008 %
  negative). The largest magnitude in a block is 6 in 56.3 % of the gate blocks, 56.1 % of the up blocks and 61.0 % of
  the down blocks; 4 in 38.7 %, 38.9 % and 36.9 %; 3 or less in the rest (2.1-5.0 %). Per layer, all three kinds
  together: 6 in 56.7-58.7 %, 4 in 37.6-39.1 %.
- N-gram table (all 20,480,458,752 bytes): 254 distinct byte values; 0x7F and 0xFF (NaN) never occur; 0x00 166,989
  times, 0x80 (-0) 166,703 times; the largest magnitude 448 occurs 3 times (byte 0x7E twice, 0xFE once); 0.0228 % of the bytes are subnormal codes.
  `weight_scale` = 0.005126953125 (bits 0x3BA80000), exactly a BF16 number; `448 * weight_scale` = 2.296875.

## 4. The math

### 4.1 The two number formats

**E2M1** (4 bits): bit 3 = sign, bits 2-1 = exponent e, bit 0 = mantissa m.
`magnitude = m * 0.5 if e == 0 else (2 + m) * 2^(e - 2)`.

| code | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| value | 0 | 0.5 | 1 | 1.5 | 2 | 3 | 4 | 6 | -0 | -0.5 | -1 | -1.5 | -2 | -3 | -4 | -6 |

No infinity, no NaN. Code 8 is negative zero: its value is 0. The GPU's conversions give -0 for it
(`cvt` from `e2m1x2`); Model Optimizer's own 16-entry table holds a plain 0 at index 8, so its table decode gives +0.
The two differ only in the sign bit of a zero weight, which no sum can see.
(`MO/quantization/qtensor/nvfp4_tensor.py:27`; `CUDA/cuda_fp4.hpp:124-131`; `PTX:3524-3528`.)

**E4M3** (8 bits, PyTorch `float8_e4m3fn`): bit 7 = sign, bits 6-3 = exponent e, bits 2-0 = mantissa m.
`magnitude = m * 2^-9 if e == 0 else (8 + m) * 2^(e - 10)`.

- 0x00 = 0, 0x80 = -0, 0x01 = 2^-9 (smallest), 0x07 = 7 * 2^-9, 0x08 = 2^-6 (smallest normal), 0x38 = 1, 0x40 = 2,
  0x68 = 64, 0x7E = 448 (largest).
- 0x7F and 0xFF are NaN. There is no infinity.
- All 254 finite values are exact in FP16, BF16 and f32 (4 significant bits).
- UE4M3, the scale type of Blackwell's block-scaled FP4 tensor-core instruction, is the same 7 bits with the top bit
  zero (`PTX:3554-3559`).

(`CUDA/cuda_fp8.hpp:181-189`, `:221-223`; `MO/quantization/utils/numeric_utils.py:39-43`.)

### 4.2 Weight decode

Inputs for one matrix: `codes` u8 [R, C/2], `scales` u8 [R, C/16], `g` = `weight_scale_2` (f32).
(R, C) = (512, 2048) for G and U, (2048, 512) for D.

| Step | Formula | Shape | dtype in the reference | Source |
| --- | --- | --- | --- | --- |
| W1 | `n(r,c) = (codes[r][c >> 1] >> (4 * (c & 1))) & 15` | [R, C] | 4-bit | packing `MO/quantization/qtensor/nvfp4_tensor.py:387`, unpacking `:405-406` |
| W2 | `q(r,c) = E2M1[n(r,c)]` | [R, C] | f32 table | `:409` |
| W3 | `s(r,b) = E4M3[scales[r][b]]` | [R, C/16] | f32, exact | `:431-435` |
| W4 | `d(r,b) = fl32(s(r,b) * g)` | [R, C/16] | f32, one rounding | `:440` |
| W5 | `W[r][c] = fl32(q(r,c) * d(r, c >> 4))` | [R, C] | f32, one rounding; then cast to the model dtype (BF16) | `:443-448` |

The exact value is `W = q * s * g`. There is no epsilon, no clamp, no zero point and no bias. The only constants are
the two tables.

Model Optimizer's fast path uses the other order, `fl32(fl32(q * s) * g)`, and decodes a byte with the PTX instruction
`cvt.rn.f16x2.e2m1x2` (low nibble to the low half of the result;
`MO/kernels/quantization/gemm/fp4_kernel.py:96-104`, `:139-140`; `PTX:20460-20464`). The two orders differ by 1 ulp of f32
in 4.4 to 11.8 % of the elements (six matrices, `t17_orders.py`); the fast path's order gives the correctly rounded
exact product in every element, because `q * s` is exact. Neither is "the" bit pattern: no reference back end forms
f32 weights at run time (4.5).

What an implementation may rely on:

1. `q * s` is exact in FP16, BF16 and f32: at most 6 significant bits, magnitude 2^-10 .. 2688, 237 distinct positive
   values.
2. Therefore `g` can be applied once per output element instead of once per weight:
   `y[r] = g * sum over c of (q*s)[r][c] * x[c]`. All back ends do this.
3. The inner sum needs f32: `q * s` is typically around 190 (weights of std 0.027 divided by g of 1.4e-4) and a row of G
   has 2048 terms.
4. Code 8 must decode to zero (4.25 % of all codes). Scale bytes 0x01..0x07 must decode as subnormals (498 blocks).
5. The reference code rounds this number in three places, depending on the path: Model Optimizer's dequantiser
   rounds every decoded weight to the model dtype, BF16 (W5); Marlin rounds `g` to BF16 and keeps `q * s` exact
   (section 8); the FP4 back ends keep `g` in f32 inside their alphas (4.5). The results differ by up to 0.4 % per
   weight or per matrix. `g` in f32 is the stored value and costs nothing to keep.

### 4.3 How the bytes were made (for understanding; nothing to implement)

- `weight_scale_2 = amax / (6 * 448)`, amax = largest |w| of the BF16 source matrix; G and U were one matrix, so they
  share it (`MO/quantization/qtensor/nvfp4_tensor.py:108-128`; `MO/export/unified_export_hf.py:798-810`). Measured:
  `2688 * weight_scale_2` is a BF16 number in all 30,720, to within 1 ulp of f32. Read the tensor; do not recompute it.
  Model Optimizer also has a "4 over 6" mode that divides by 6 * 256 instead
  (`MO/quantization/utils/numeric_utils.py:41`, `:181-184`). It was not used here: block scales reach 448 (3.3).
- Block scale byte = E4M3 code of `block_amax / (6 * weight_scale_2)`, clamped to [2^-9, 448] before the cast
  (`nvfp4_tensor.py:33-47`, `:159-182`; `unified_export_hf.py:840-866`). `block_amax` was not the plain maximum of the
  block: the calibration searched it per block (README: "local_hessian"; the preset that matches is
  `modelopt_recipes/configs/ptq/presets/model/nvfp4_w4a4_weight_local_hessian.yaml` with `fp8_scale_sweep: true`). That
  is why the largest code of a block is 4 in 37-39 % of the blocks (3.3), and probably why 498 blocks ended at the lower clamp.
- Code = nearest E2M1 value of `w * rcp(fl32(s) * g)`, ties to the even code, everything above 5 becomes 6. The sign bit
  is set whenever `w < 0`, also when the magnitude rounds to 0 (`nvfp4_tensor.py:252-289`, `:360-387`). Hence code 8.

### 4.4 Activations: what `input_scale` is and when inputs become 4-bit

`input_scale = amax_cal / (6 * 448)`, where `amax_cal` is the largest |activation| seen at that input during calibration
(`MO/quantization/qtensor/nvfp4_tensor.py:232-249`; written by `MO/export/unified_export_hf.py:786-796`). It is the
activations' counterpart of `weight_scale_2`: `2688 * input_scale` is the largest magnitude the 4-bit form can hold.

- `s_x(L)` = `gate_proj.input_scale` of any expert of layer L: the scale for x, the [2048] input of G and U (the MoE
  block's input, the same vector the router reads).
- `s_h(L)` = `down_proj.input_scale` of any expert of layer L: the scale for h = silu(G x) * (U x), the [512] input of D.

Calibrated maxima per layer, written `layer: A/B` with A = `2688 * s_x` and B = `2688 * s_h` (information; read the F32
tensors, they equal these BF16 numbers divided by 2688 only to within 1 ulp):

```
 0: 4.40625/20.125    1: 4.78125/18.625   2: 7.78125/12.8125  3: 5.25/12          4: 5.65625/17.625
 5: 4.75/19.625       6: 7.0625/33.5      7: 9.1875/31.625    8: 5.375/14.375     9: 5.09375/11.8125
10: 7.65625/13.1875  11: 5.5/45.25       12: 4.78125/27.375  13: 4.9375/23.125   14: 7.96875/34.5
15: 6.25/30.5        16: 7.1875/13.75    17: 9.75/24         18: 5.5625/24.125   19: 7.875/25.5
20: 9.375/29.375     21: 10.125/18.625   22: 14.9375/72      23: 12.5/54.25      24: 10/48
25: 14.5625/46.75    26: 18.875/90.5     27: 18.5/46.75      28: 14.6875/49.25   29: 14.25/56
30: 17.625/80.5      31: 19.5/80.5       32: 18.75/205       33: 15.5/86         34: 14.4375/95.5
35: 11.875/94.5      36: 15.5/103.5      37: 13.75/103       38: 12.75/136       39: 21.75/208
```

**Does the reference runtime quantise the expert inputs to 4 bits? It depends on the back end; both forms are in use.**

| GPU | SGLang back end under `--moe-runner-backend auto` | Activations |
| --- | --- | --- |
| SM80..SM99 | Marlin | BF16 (W4A16). `input_scale` unused. |
| SM100 family (GB300: the checkpoint "was produced and validated" there, `CKPT/README.md:68`) | FlashInfer TRT-LLM | FP4 (W4A4), static `input_scale` |
| SM11x, SM12x (this machine is sm_121) | by the source: FlashInfer CUTLASS, W4A4. By SGLang's own cookbook for this model: Marlin, W4A16, with `--moe-runner-backend flashinfer_cutlass` as the W4A4 option | disagreement, open question 2 |

Sources: `SG/layers/quantization/modelopt_quant.py:2548-2583` (resolution of `auto`), `:3348-3351` and
`SG/layers/quantization/marlin_utils_fp4.py:572-574` (Marlin runs the same weights with 16-bit activations); cookbook `<ref>/web/sglang-main/src/docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx:164`.
The checkpoint itself is declared W4A4 (`CKPT/README.md:21`, `:93`; `group_0.input_activations`).

**The W4A4 quantiser** (static global scale, block scales made at run time). Input: one token's row `v` of C values (BF16
in the runtime), global scale `s` (f32). C = 2048 and `s = s_x` for x; C = 512 and `s = s_h` for h.

| Step | Formula | Shape | Notes |
| --- | --- | --- | --- |
| A1 | block b = values 16b .. 16b+15 of the row | C/16 blocks | along the feature axis, one token at a time |
| A2 | `a_b = max over the block of abs(v_i)` | [C/16] | |
| A3 | `t_b = a_b / (6 * s)` | [C/16] | f32 |
| A4 | `f_b = E4M3 code of t_b`: round to nearest, ties to even, saturate at 0x7E; `t_b <= 2^-10` gives 0x00 | [C/16] u8 | the scale byte |
| A5 | `step_b = fl32(E4M3[f_b] * s)` | [C/16] | f32; value of one code unit |
| A6 | `k_i = E2M1 code of v_i / step_b`: round to nearest, ties to the even code, saturate at +-6, sign bit = sign of v_i; if `f_b == 0` the block is zero whatever its codes (write zero codes) | [C] 4-bit | |
| A7 | pack: byte j of the row = `k_{2j} or (k_{2j+1} << 4)` | [C/2] u8 | same layout as the weights |

Represented value: `v^_i = E2M1[k_i] * E4M3[f_b] * s`.

Rounding of A6, exactly: with `m = abs(v_i) / step_b`, the magnitude is 0 if m <= 0.25, 0.5 if m < 0.75, 1 if m <= 1.25,
1.5 if m < 1.75, 2 if m <= 2.5, 3 if m < 3.5, 4 if m <= 5, else 6
(`MO/kernels/quantization/common/nvfp4_quant.py:46-76`; the same as round-to-nearest-even on the code,
`CUDA/cuda_fp4.hpp:152-205`). NaN input becomes +6 (`CUDA/cuda_fp4.h:160`).

Clamping:

- Top: the scale byte is 0x7E (448) for every `t_b >= 432` (the midpoint of 416 and 448; the tie goes to the even
  mantissa, 448). Up to `t_b = 448` (`a_b = 2688 * s`) nothing is lost; above it the block is clipped: every value
  above `5 * 448 * s` becomes `+-2688 * s`. So values are clipped at the calibrated maximum `2688 * s`. (The
  `t >= 464` test in the pseudo-code of 4.7 only guards the rounding carry out of the top binade.)
- Bottom: a block with `a_b <= 6 * 2^-10 * s` (the calibrated maximum divided by 458,752) becomes all zeros.
- There is no epsilon.

Two versions of the arithmetic exist in the reference code. They differ by a few ulp in `t_b` and in the multiplier,
so they can pick a different scale byte when `t_b` lies at a rounding boundary of E4M3 (then up to all 16 codes of the
block change) and a different code when `m` lies at a boundary of A7. Modelled with numpy on 25,600 blocks of BF16
rows with the stored scales (`v14_quant_error.py`): the runtime's exact variant against the calibration form differs
in 0.066 % of the blocks (0.014 % of the codes); the runtime's default form, with each approximate reciprocal off by
one ulp either way, in 0.15-0.25 % of the blocks (0.07-0.10 % of the codes). The real error of `rcp.approx.ftz` was
not measured (it needs the GPU). An engine that must reproduce the reference's codes bit for bit has to copy one of
the two forms operation by operation, not the formulas A1-A7 alone.

- Calibration (how the model was tuned): correctly rounded division in A3 (`div_rn(a_b, 6 * s)`, then `min(., 448)`),
  correctly rounded reciprocal in A6 (`abs(v) * min(rcp_rn(step), FLT_MAX)`), all in f32
  (`MO/kernels/quantization/common/nvfp4_quant.py:33-42`, `:80-115`, `:119-141`;
  `MO/kernels/quantization/gemm/fp4_kernel_hopper.py:60-81`, `:127`).
- Runtime (flashinfer): approximate reciprocals (`rcp.approx.ftz.f32`) throughout, by default. Who runs it depends on
  the back end:
  - TRT-LLM runner (what `auto` picks on SM100): SGLang quantises x itself, once per token
    (`SG/layers/moe/moe_runner/flashinfer_trtllm.py:1956-1985` through `SG/layers/quantization/fp4_utils.py:19-46`,
    block size 16, E4M3 scales). `fp4_utils.py:23` asks flashinfer for its `cute-dsl` quantiser on SM100 and for the
    CUDA one (`FI`) on every other GPU. The two use the same operations in the same order
    (`FIM/quantization_cute_dsl_utils.py:1752-1781`, `FIM/cute_dsl_fp4_common.py:813-833`, `:975-1023`).
  - CUTLASS runner (what `auto` picks on SM11x/SM12x, this machine's class): SGLang passes x as BF16
    (`SG/layers/moe/moe_runner/flashinfer_cutlass.py:251-275`, `:357-393`) and the fused kernel quantises it with
    the `FI` routine while it copies each token's row once per chosen expert
    (`FIM/cutlass_fused_moe_kernels.cuh:1577-1740`, `:1086-1136`). All 8 copies of a token get the same scale
    `1 / s_x` (`FIM/flashinfer_cutlass_fused_moe_binding.cu:1479-1565`) and therefore the same codes.

  The block maximum is taken in the input's type (BF16), then converted to f32. With `S = 1 / s` (computed once in f32, `SG/layers/quantization/modelopt_quant.py:3017-3037`):
  `t_b = S * (a_b * rcp(6))`, `f_b = __nv_fp8_e4m3(t_b)`, multiplier `= rcp(f32(f_b) * rcp(S))` or 0 if `f_b == 0`,
  codes by `cvt.rn.satfinite.e2m1x2.f32` (`FI:114-136`, `:259-263`, `:501-518`). An exact variant
  (`t_b = a_b * (S * (1/6))` with correctly rounded products, multiplier `min(1 / (f32(f_b) * (1 / S)), FLT_MAX)` with
  correctly rounded divisions, 0 for an all-zero block) is a template parameter of the same routine (`FI:487-500`),
  chosen at run time by the environment variable `FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH`; a "4 over 6" variant
  that may scale a block for a largest code of 4 exists too and is off unless `FLASHINFER_NVFP4_4OVER6` asks for it
  (`FIM/cutlass_fused_moe_kernels.cuh:176-199`, `FIM/quantization_fp4_quantization.py:76-80`). `__nv_fp8_e4m3(float)` rounds to nearest even and saturates
  (`CUDA/cuda_fp8.hpp:157-266`, `:2557-2559`).

SGLang takes one scale per layer, `max` over the experts (`SG/layers/quantization/modelopt_quant.py:2963-2964`); in this
checkpoint all experts of a layer agree anyway. A per-token scale instead of the stored one exists behind an
environment variable that is off by default (`SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION`, `SG/environ.py:1516-1518`;
`modelopt_quant.py:3006-3013` then sets the stored scales to 1).

### 4.5 The expert product with these pieces

For one token, one layer, one selected expert (structure from `HF:698-700`):

**W4A16** (weights 4-bit, activations 16-bit: SGLang's Marlin back end with BF16 activations; Basalt's decode windows with
FP16 activations and f32 sums, `BA/include/basalt/kernels/moe_ffn.hpp:42-46`):

```
g_[j] = gG * sum_c (qG*sG)[j][c] * x[c]          j = 0..511,  c = 0..2047
u_[j] = gU * sum_c (qU*sU)[j][c] * x[c]          gU == gG in this checkpoint
h[j]  = silu(g_[j]) * u_[j]
y[r]  = gD * sum_j (qD*sD)[r][j] * h[j]          r = 0..2047
```

`gG`, `gU`, `gD` are the three `weight_scale_2`. `input_scale` is not used.

Where Basalt's decode rounds in this form (`BA/src/kernels/cuda/expert_tile.cuh:11-16`, `:106-142`;
`BA/include/basalt/kernels/moe_ffn.hpp:42-46`): x from f32 to FP16; each weight as the exact FP16 product `q * s` (code
and scale byte converted by `cvt.rn.f16x2.e2m1x2` and `cvt.rn.f16x2.e4m3x2`, multiplied in FP16); the sum in f32, as four
chains added `(c0 + c1) + (c2 + c3)`; then times the f32 scale; `silu(g_) * u_` in f32; h to FP16; the down sum in f32
times `gD`. Checked with numpy on 15 real matrices, the three with subnormal scale bytes among them: the FP16 product
equals `q * s` in every weight. The two FP16 roundings move a product by 0.02 % (table in section 8).

**W4A8** (weights 4-bit, activations int8 in blocks of 32: llama.cpp's decode steps and windows of up to 8 rows, Strata,
Basalt's prompt chunks below 1,024 tokens; section 8). Not a reference form, but the one most tokens of the other
engines are computed with:

```
for each block B of 32 consecutive values of a row v:      # 64 blocks for x, 16 for h; the row's 16-blocks pair up
    d_B  = fp16(max(abs(v[B])) / 127)                      # f32 division, the scale then kept as FP16
    i8_c = round_half_away(v[c] / (max(abs(v[B])) / 127))  # 0 for an all-zero block; in -127..127
out[j] = g * sum_b 0.5 * E4M3[S[j][b]] * d_B(b) * sum_{c in block b} (2 * E2M1[n[j][c]]) * i8_c      # b: 16-value blocks
```

`2 * E2M1` is the integer table 0, 1, 2, 3, 4, 6, 8, 12; the inner sum is an exact int32 (magnitude at most
16 x 12 x 127 = 24,384); the outer sum is f32 (`LCC/quantize.cu:106-152`, `LCX/vecdotq.cuh:334-362`). Cost: 0.6 % per
gate/up product and 0.9 % per down product on synthetic rows (section 8), against 9 % for 4-bit activations.

**W4A4** (TRT-LLM and CUTLASS back ends):

```
(kx, fx) = quantise(x, s_x)                       once per token and layer, shared by the 8 experts and by G and U
g_[j] = (gG * s_x) * sum_b E4M3[SG[j][b]] * E4M3[fx[b]] * sum_{c in block b} E2M1[nG[j][c]] * E2M1[kx[c]]     b = 0..127
u_[j] = (gU * s_x) * (the same with U)
h[j]  = silu(g_[j]) * u_[j]
(kh, fh) = quantise(h, s_h)                       per token and expert, 32 blocks
y[r]  = (gD * s_h) * sum_b E4M3[SD[r][b]] * E4M3[fh[b]] * sum_{j in block b} E2M1[nD[r][j]] * E2M1[kh[j]]     b = 0..31
```

- The factors in front are SGLang's "alphas": `g1_alphas = input_scale * weight_scale_2` for gate and for up, and
  `g2_alphas` for down, all f32 (`SG/layers/quantization/modelopt_quant.py:2416-2439`, `:3017-3037`). Ranges in this
  checkpoint: 8.4e-8 .. 7.2e-6 for gate/up, 2.3e-7 .. 3.5e-5 for down.
- The inner sum over 16 products of two E2M1 values is a multiple of 1/4 with magnitude <= 576: exact in FP32 and in
  a 16-bit integer of quarters, NOT in FP16 or BF16. (Corrected, added by the critic: this line said "exact in any
  float". The sum has up to 2,304 quarters and so needs up to 12 significant bits, for example 540.25 = 15 x 36 +
  0.25 = 2,161 quarters; FP16 holds 11 bits, BF16 8. `04-moe.md`, section 4.4, has the right statement. An
  accumulator narrower than FP32 therefore rounds inside a block.)
  This is exactly what Blackwell's `mma.sync ... kind::mxf4nvf4.block_scale.scale_vec::4X ... f32.e2m1.e2m1.f32.ue4m3`
  computes: `D = (A * scale_A) * (B * scale_B) + C` with one UE4M3 scale per 16 of K = 64, accumulated in f32
  (`PTX:32209-32222`, `:32262-32268`, `:32305-32319`, `:35445-35454`).
- The checkpoint's code bytes are already in that instruction's operand order: a 32-bit operand register holds 8
  consecutive K elements, the lowest nibble first (`PTX:35072-35170`), which is 4 consecutive `weight` bytes read as a
  little-endian word (K = the input axis; one register = columns 8t .. 8t+7 of one row). The 4 scale bytes of the same
  64 columns, read the same way, form the 32-bit scale operand: that is how Basalt and llama.cpp load the scale bytes
  of their own 64-value blocks (`BA/src/prefill/moe_fp4.cu:606-616`; `LCC/quantize.cu:397`,
  `ST/engine/third_party/strata-llama/ggml/src/ggml-cuda/mmq.cuh:50`, `mma.cuh:1126-1150`). Not run here: open question 6.
- Reordering the 16 values inside a block changes nothing if both operands use the same order: same products, same
  block, same scale. llama.cpp and Basalt rely on this (section 8).
- x is quantised once per token (`SG/layers/moe/moe_runner/flashinfer_trtllm.py:2081-2083`), not per expert; the
  CUTLASS runner quantises each of the token's 8 copies, with the same result (4.4). The TRT-LLM path folds `1 / s_h`
  into the output scale of the UP half only: `g_` keeps `g_G * s_x` (it goes through silu, which is not linear),
  `u_` gets `g_U * s_x / s_h`, so `silu(g_) * u_` is already `h / s_h` (`:863-886`). Same arithmetic up to f32 rounding.
- Types inside the CUTLASS fused kernel (read; the TRT-LLM kernel was not, open question 4): the gate/up product
  leaves its GEMM as BF16 (`FIM/moe_kernels.h:572-583`, `:649`; `FIM/flashinfer_cutlass_fused_moe_binding.cu:254-266`),
  `silu(g_) * u_` is computed in f32 from those BF16 values and rounded to BF16, and that BF16 h is what A1-A7
  quantise, with `1 / s_h` (`FIM/cutlass_fused_moe_kernels.cuh:2696-2905`, `:1086-1136`). y leaves as BF16.
  So in that runtime g_, u_ and h each pass through one BF16 rounding that the formulas above do not show.

The routing weight and the sum over the 8 experts belong to the MoE spec.

### 4.6 FP8 n-gram table

| Step | Formula | Shape | dtype in the reference | Source |
| --- | --- | --- | --- | --- |
| T1 | row `i` in [0, 160,003,584) lives in shard `k = i div 1250028`, local row `i mod 1250028`; its bytes are `shard_k[128 * (i mod 1250028) .. +127]` | 128 bytes | u8 | shards joined on dim 0 in numeric order: `HFMAP:2614-2623`, `<ref>/web/transformers-moe/core_model_loading.py:1500-1516`; `SG/models/qwen4_exp.py:2771-2777` |
| T2 | `e_j = E4M3[byte_j]` | [128] | BF16, exact | `SG/models/qwen4_exp.py:946-975` |
| T3 | `v_j = e_j * weight_scale` | [128] | BF16 * BF16 -> BF16 (one rounding to 8 bits) | `SG/models/qwen4_exp.py:716-726`, `:785-786`, `:2592-2622` (the F32 scale is cast to BF16 on load) |
| T4 | the token's 16 rows side by side | [2048] | BF16 | `HF:908` |

- `weight_scale` (0x3BA80000 = 0.005126953125 = 21 * 2^-12) is exactly a BF16 number, so casting it loses nothing.
- The exact product `E4M3 * weight_scale` needs up to 9 significant bits. f32 holds it exactly for every byte. BF16
  rounds it for the 58 byte values with mantissa field 5 or 7 and exponent field >= 1: by a factor 272/273 or 316/315
  (0.32-0.37 %). 19.71 % of the table's bytes are such values.
- So there are two readings: the exact one (f32 product: llama.cpp and Strata at run time; Basalt's converter, which
  then rounds the values again to 4-bit blocks and serves those, section 8) and the reference runtime's (BF16
  product). On 2,000 real rows the BF16 product changes 19.8 % of the entries and the row by 0.15 % (relative L2,
  `x3_ngram_forms.py`). Model Optimizer's own FP8 dequantiser also multiplies in the target dtype
  (`MO/quantization/qtensor/fp8_tensor.py:151`). The difference is one BF16 rounding, the size of the roundings the
  reference's following BF16 steps make anyway; the engine should pick one form and test against that one. For a
  bit-exact comparison with SGLang use the BF16 form.
- The scale came from `amax / 448` (`MO/quantization/qtensor/fp8_tensor.py:74`, `:107`): `448 * weight_scale` = 2.296875, and
  the magnitude 448 occurs (bytes 0x7E twice and 0xFE once).
- No NaN byte exists in the table, so a 256-entry table needs no special case. A table with the scale folded in
  (256 f32 or 256 BF16) turns T2-T3 into one look-up per byte.
- The table's hash and row numbers are the PLE spec's subject.

### 4.7 Decoders (tested: `<ref>/scratch/05-nvfp4/ref_decoders.py`, exit 0)

```
E2M1[16] = { 0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6 }

e4m3(b):                                  # b = 0..255 -> real number
    e = (b >> 3) & 15;  m = b & 7
    if e == 15 and m == 7: return NaN     # 0x7F, 0xFF: absent from this checkpoint
    v = (e == 0) ? m * 2^-9 : (8 + m) * 2^(e - 10)
    return (b & 0x80) ? -v : v

decode_expert_matrix(codes u8[R][C/2], scales u8[R][C/16], g f32) -> W f32[R][C]:
    for r in 0..R-1:
        for b in 0..C/16-1:
            d = f32(e4m3(scales[r][b])) * g                  # f32 multiply
            for j in 0..7:
                byte = codes[r][8*b + j]
                W[r][16*b + 2*j]     = E2M1[byte & 15] * d   # even column: low nibble
                W[r][16*b + 2*j + 1] = E2M1[byte >> 4] * d   # odd column: high nibble

ngram_row(i) -> v[128]:                    # i < 160,003,584
    k = i div 1250028;  j = i mod 1250028
    bytes = shard_k[128*j .. 128*j + 127]
    for c in 0..127: v[c] = f32(e4m3(bytes[c])) * weight_scale     # exact in f32
    # reference runtime: v[c] = round_to_bf16(v[c])

encode_e4m3(t >= 0) -> byte:               # round to nearest, ties to even, saturating
    if t <= 2^-10: return 0x00
    if t >= 464:   return 0x7E
    if t < 2^-6:   return round_half_even(t * 512)             # 1..8; 8 is the first normal code
    e = floor(log2(t));  n = round_half_even(t / 2^e * 8)      # 8..16
    if n == 16: n = 8, e = e + 1
    return min(((e + 7) << 3) | (n - 8), 0x7E)

encode_e2m1(t) -> code:                    # round to nearest, ties to the even code, saturating
    a = abs(t)
    c = (a > 0.25) + (a >= 0.75) + (a > 1.25) + (a >= 1.75) + (a > 2.5) + (a >= 3.5) + (a > 5)
    return c | (signbit(t) << 3)           # a negative t that rounds to 0 gives code 8, which is 0 too

quantise_row(v f32[C], s f32) -> codes u8[C/2], f u8[C/16]:     # the calibration-time definition
    for b in 0..C/16-1:
        a = max(abs(v[16*b .. 16*b + 15]))
        f[b] = encode_e4m3(a / (6 * s))                        # 6 * s first, then one f32 division
        if f[b] == 0: codes[8*b .. 8*b + 7] = 0; continue
        step = f32(e4m3(f[b])) * s
        inv  = 1 / step                                        # correctly rounded f32 reciprocal
        for j in 0..7:
            codes[8*b + j] = encode_e2m1(v[16*b + 2*j] * inv) | (encode_e2m1(v[16*b + 2*j + 1] * inv) << 4)
```

Test vectors (layer 0, expert 0, computed in the order W4-W5; `t12_vectors.py`):

| Matrix | `weight` bytes [0][0..3] | `weight_scale[0][0]` | `weight_scale_2` bits | W[0][0..3] (f32 bits) | sum of all W (float64) | sum of all W^2 |
| --- | --- | --- | --- | --- | --- | --- |
| gate | e3 09 24 15 | 0x68 (64) | 0x39649249 | 3CAB6DB7 BD649249 BBE49249 00000000 | -7.304371252307e+01 | 7.770805851374e+02 |
| up | 5b e8 ba 5c | 0x68 (64) | 0x39649249 | BCAB6DB7 3D2B6DB7 80000000 BD649249 | -7.896619629418e+01 | 7.523262998831e+02 |
| down | 74 92 1b aa | 0x5C (24) | 0x39A61862 | 3C792493 3D3ADB6E 3BF92493 BB792493 | -3.061665027530e+01 | 7.025282990741e+02 |

By hand for gate: byte e3 -> columns 0, 1 = codes 3, 14 = 1.5, -4; times 64 * 0.000217982699 = +0.0209263, -0.0558036.
Byte 09 -> codes 9, 0 = -0.5, 0. The third element of up is code 8: -0 (`80000000`); a decoder built on Model
Optimizer's table gives `00000000` there (4.1). Both are right.

N-gram row 0 (shard 0, bytes 66 62 51 6c da 5a 62 e6 ...): values 0.287109375, 0.205078125, 0.046142578, 0.4921875,
-0.1025390625, 0.1025390625, 0.205078125, -0.287109375; row sum -1.823272705078 with f32 products, -1.814056396484 with
BF16 products (17 of the 128 entries differ).

### 4.8 Numeric verification (CPU, numpy, real checkpoint)

**One whole expert decoded** (`t1_expert.py`). Layer 0 expert 0, all three matrices, 3,145,728 weights, all finite:

| Matrix | Shape | std | max abs | kurtosis | zeros | row norms | column norms | Frobenius |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| NVFP4 gate, layer 0 expert 0 | 512x2048 | 0.02722 | 0.5859 | 4.43 | 8.72 % | 1.064..1.565 | 0.358..1.297 | 27.88 |
| NVFP4 up | 512x2048 | 0.02679 | 0.4185 | 3.88 | 8.63 % | 1.015..1.427 | 0.331..1.178 | 27.43 |
| NVFP4 down | 2048x512 | 0.02588 | 0.8516 | 6.27 | 8.05 % | 0.396..2.138 | 1.081..1.297 | 26.51 |
| NVFP4 gate, layer 39 expert 0 | 512x2048 | 0.02851 | 0.4766 | 3.88 | 8.34 % | 1.059..1.890 | 0.469..1.186 | 29.20 |
| NVFP4 up | 512x2048 | 0.02877 | 0.4085 | 3.30 | 8.34 % | 1.098..1.656 | 0.467..1.167 | 29.46 |
| NVFP4 down | 2048x512 | 0.02873 | 0.2109 | 3.34 | 7.84 % | 0.214..0.898 | 1.119..1.524 | 29.42 |
| BF16 MTP expert 0 gate | 512x2048 | 0.03003 | 0.6094 | 4.83 | 0 | 1.118..1.763 | 0.387..1.916 | 30.75 |
| BF16 MTP expert 0 up | 512x2048 | 0.03112 | 0.4746 | 4.26 | 0 | 1.127..1.895 | 0.410..1.138 | 31.87 |
| BF16 MTP expert 0 down | 2048x512 | 0.03145 | 0.4297 | 3.29 | 0 | 0.601..1.069 | 1.058..1.841 | 32.21 |
| BF16 shared expert, layer 0, gate | 512x2048 | 0.01804 | 1.0078 | 105.8 | 0 | 0.623..1.588 | 0.265..1.640 | 18.48 |
| BF16 shared expert, layer 0, up | 512x2048 | 0.01832 | 1.0703 | 146.8 | 0 | 0.642..1.544 | 0.246..2.017 | 18.76 |
| BF16 shared expert, layer 0, down | 2048x512 | 0.01696 | 1.0156 | 151.6 | 0 | 0.238..2.199 | 0.613..1.265 | 17.37 |
| BF16 shared expert, layer 39, gate | 512x2048 | 0.02089 | 0.9688 | 32.3 | 0 | 0.253..1.722 | 0.144..1.920 | 21.40 |

The decoded routed experts (four decoded: layer 0 expert 0, layer 20 expert 7, layer 39 experts 0 and 255) have the size
and shape of the unquantised experts of the MTP layer (three read: 0, 7, 255): std 0.026-0.029 against 0.029-0.034,
kurtosis 3.2-6.3 against 3.3-15.4, gate/up row norms 0.96-2.0 against 0.89-2.9. The shared experts are a different
population (smaller, heavy-tailed) and are a weaker comparison. The 8 % zeros are codes 0 and 8. A wrong scale rule would
show as a factor in std: a factor 2 from the E2M1 table, 2^k from the E4M3 bias; none is there.
This is a plausibility check, not a proof: the BF16 originals of these experts are not on this machine.

**Which nibble is the lower index** (`t2_nibble.py`; 32 experts per layer: 0, 8, ..., 248; the table gives the median
over those experts for test A and the mean for test B). Two tests that need no original weights:

- A. G and U read the same 2048 hidden dimensions as row e of the layer's router (`mlp.gate.weight`, BF16).
  `R = |W g_e|^2 / (|W|_F^2 |g_e|^2 / 2048)` is 1 when columns and router entries are paired at random.
- B. Column j of D and row j of G belong to the same hidden unit: mean `|cos(D[:, j], G[j, :])|` for the same unit against
  the neighbour unit `j xor 1`. Random pairing gives 0.018.

| | A: R(gate) low-first / high-first | A: R(up) | B: same unit / neighbour, D decoded low-first | B: D decoded high-first |
| --- | --- | --- | --- | --- |
| MTP layer, BF16 (true pairing / columns swapped in pairs) | 10.25 / 0.95 | 2.95 / 0.97 | 0.069 / 0.019 | |
| layer 0 | 3.52 / 1.00 | 2.30 / 0.98 | 0.042 / 0.018 | 0.018 / 0.042 |
| layer 20 | 3.30 / 1.01 | 2.02 / 0.98 | 0.142 / 0.022 | 0.022 / 0.142 |
| layer 39 | 16.36 / 1.03 | 3.72 / 0.99 | 0.139 / 0.020 | 0.020 / 0.139 |

Low-nibble-first wins in 31-32 of 32 experts per layer for gate, 29-32 for up, 32 of 32 for down. High-nibble-first
looks exactly like a random pairing (A) or like the neighbour unit (B). Test B also confirms that rows of G and U and
columns of D index the same units, and test A that expert e belongs to router row e.

**Block layout** (`t4_small_scales.py`, same statistic A on gate): moving the scales by one block lowers R in 30-31 of 32
experts (3.52 -> 2.99 in layer 0, 16.4 -> 12.6 in layer 39); reading the scale tensor column-major lowers it in 31 of 32.
The layout [row][16 consecutive columns] is the best of those tried; the shapes (128 scales for 2048 columns) and the
source leave no other.

**All experts scanned**: the facts in 3.3.

**N-gram rows** (`t5_ngram.py`): rows 0, 1, 1250027 (last of shard 0), 1250028 (first of shard 1), 80001792,
160003070, 160003071: rms 0.226-0.270, largest magnitude 0.53-0.82, no zeros. 4,000 random rows: value rms 0.2455, row
norm 2.01 / 2.76 / 4.13 (min / median / max), no NaN. Head sizes sum to 160,003,086; offsets are their running sum;
128 x 1,250,028 = 160,003,584 = that sum rounded up to a multiple of 512.

**Quantiser** (`ref_decoders.py`): E4M3 and E2M1 encoders invert the decoders for every code, ties and saturation as
stated. On a synthetic Gaussian row of 2048 values the 4-bit form has a relative error of 9.7 % (with `s` set to the
row's maximum / 2688, and the same with `s` four times larger); with `s` four times too small, clipping raises it to
47 %. Real activations were not available without running the model (open question 3).

## 5. Decode form

This part keeps no state. Nothing it computes for token t depends on tokens < t, and nothing is written for later
tokens. The weights, the scales and the table are constants.

What token t needs from it:

- per layer, the bytes of the 8 experts the router picked (which ones: MoE spec);
- 16 rows of the n-gram table (which rows: PLE spec; the row numbers are hashes of tokens t-2, t-1 and t, `HF:882-902`,
  and the two earlier token ids are that spec's state, not this one's);
- in W4A4 mode, temporaries that live for one layer of one token: codes and scales of x (1,024 + 128 bytes) and of each
  selected expert's h (256 + 32 bytes).

Constants an implementation may hold besides the checkpoint bytes (all optional, all derived):

| Constant | Contents | Size |
| --- | --- | ---: |
| E2M1 table | 16 values | 64 B as f32 |
| E4M3 table | 256 values | 1,024 B as f32 |
| n-gram value table | `E4M3[b] * weight_scale` for b = 0..255 | 1,024 B as f32, 512 B as BF16 |
| activation scales (W4A4) | `s_x(L)`, `s_h(L)`, L = 0..39 | 320 B |
| alphas (W4A4) | `weight_scale_2 * input_scale` per matrix | 122,880 B (30,720 f32) |

Update formulas: none.

What the other engines keep between tokens and between requests in this part is never a number that enters the
math, only a place where constant bytes lie:

- Basalt reads n-gram rows from the SSD and keeps a bounded cache of rows already fetched, with clock eviction
  (`BA/include/basalt/ngram/ple_reader.hpp:16-17`). A row is a constant, so a hit and a read give the same bytes, and
  rows fetched for tokens that are later rejected may stay.
- llama.cpp can keep experts that live in host memory in a GPU cache addressed by slots, with their weight and input
  scales (`LCG:1992-1994`, `:2597-2599`); its size is 0 unless asked for
  (`<ref>/web/llama.cpp-server/common_common.h:620-621`). Basalt's decode has residency tables and a
  staging area for experts on a second card or in host memory (`BA/include/basalt/models/qwen4exp/kernels/dec_moe.hpp:1-10`).
  With every expert in GPU memory, as here, neither exists.
- Nothing else was found: no running maximum, no smoothed activation scale, no per-request calibration. Every scale
  the engines make at run time is made from the row it is applied to (section 8).

## 6. Window form

W consecutive tokens in one pass (W up to 16):

- **Independent per token:** every step of 4.2, 4.4, 4.5 and 4.6. A block of a block scale is 16 features of ONE token's
  row; no step reduces over tokens. Token t's result is the same alone or in a window, bit for bit, if the kernel adds
  up each output element in the same order in both cases.
- **Chains:** nothing.
- **Shared, not chained:** the weight bytes. A window reads each distinct expert once, however many of its tokens chose
  it: per layer between 8 and min(8 W, 256) experts, 1,769,472 bytes each (W = 16: at most 128 experts, 226 MB a layer).
- **To undo when only the first k of W tokens are kept:** nothing. The temporaries of the rejected tokens are dropped.

One way to break this: an activation scale taken over more than one token (a maximum over the window or the batch).
Kept tokens would then depend on rejected ones. The stored `input_scale` (reference W4A4) and a scale made from the
token's own row (llama.cpp, Basalt's prompt path, SGLang's optional per-token mode) both keep tokens independent.

A second way, which both engines that run this model here accept: choosing the activation form by the number of rows.
llama.cpp gives the experts int8 activations up to 8 rows and FP4 activations above (section 8, llama.cpp 5); Basalt
FP16 in decode windows, int8 in prompt chunks below 1,024 tokens and FP4 from 1,024 on (Basalt 2-4). No token depends
on another token, so nothing has to be undone, but the same token gets other bits (0.02 %, 0.6-0.9 % or 9 % away from
the exact product) depending on the size of the pass it was in. Consequences: a window pass and a one-token pass agree
bit for bit only if both use one form and one summation order; and state written while reading a prompt (the other
parts' caches) is not what decoding the same tokens one by one would have written. If the engine wants either
property, the form must not depend on the row count.

## 7. Cost per decoded token

Weights read (8 experts in each of 40 layers = 320 experts):

| What | Bytes |
| --- | ---: |
| 4-bit codes, 320 x 1,572,864 | 503,316,480 |
| block scales, 320 x 196,608 | 62,914,560 |
| `weight_scale_2`, 320 x 3 x 4 | 3,840 |
| routed experts in total | 566,234,880 (0.527 GiB) |
| n-gram rows, 16 x 128 | 2,048 |

State read and written: 0 bytes.

Temporaries: W4A4 writes 40 x (1,152 + 8 x 288) = 138,240 bytes per token (codes plus block scales). The 1,152 bytes
of x are read by the 16 products that share them (8 experts, gate and up), each expert's 288 bytes of h by its down
product. W4A16 carries the same vectors in 16 bits: 40 x (4,096 + 8 x 1,024) = 491,520 bytes.

Arithmetic:

| What | Count per token |
| --- | ---: |
| multiply-adds of the three products, 320 x 3 x 1,048,576 | 1,006,632,960 |
| block-scale applications if done per block sum (one per scale byte) | 62,914,560 |
| output scalings by `weight_scale_2` or alpha, 320 x (512 + 512 + 2048) | 983,040 |
| W4A4 only: values rounded to 4 bits, 40 x (2048 + 8 x 512) | 245,760 (in 15,360 blocks) |
| n-gram: table look-ups (as many multiplies if the scale is not folded into the table) | 2,048 |

In a window, weight bytes are per distinct expert (section 6); multiply-adds are per (token, expert) pair.

## 8. Differences seen in llama.cpp, Basalt and Strata

Who feeds the experts what (read from sources and documents; none of it was run here):

| Engine | Expert inputs | Global activation scale |
| --- | --- | --- |
| SGLang, TRT-LLM and CUTLASS back ends (4.4) | FP4 (W4A4) | the stored `input_scale`; per token only behind an environment variable |
| SGLang, Marlin back end (4.4) | BF16 (W4A16) | none |
| llama.cpp, CUDA back end | up to 8 rows (every decode step): int8 blocks of 32 (W4A8); more rows: FP4 on Blackwell by default, int8 blocks if the graph, the model file or `GGML_CUDA_MMQ_PREC` asks | FP4: per row at run time, `max / 2688`; int8: none (one scale per block) |
| Basalt 0.7.1 | decode: FP16 (W4A16); prompt chunks below 1,024 tokens: int8 blocks; from 1,024 tokens: FP4 | FP4: per token row at run time, `max / 2688`; the others: none |
| Strata | decode and default prompt mode: int8 blocks (W4A8); options FP4 and FP16 | its expert file does not carry `input_scale` |

Of these, only SGLang's W4A4 back ends use the checkpoint's `input_scale`.

What each form does to one expert's products (numpy, `x2_activation_forms.py`: real weights of layer 0 expert 0, layer
20 expert 7 and layer 39 expert 255; 64 synthetic rows each, Gaussian and Student-t with 4 degrees of freedom, rms 1;
h from the exact gate/up products; relative L2 error against the exact weights times the unrounded row; mean of the
six cases):

| Activation form | Used by | gate/up product | down product |
| --- | --- | ---: | ---: |
| FP16 | Basalt decode | 0.021 % | 0.020 % |
| int8, blocks of 32, FP16 block scale | llama.cpp up to 8 rows, Strata, Basalt short prompt chunks | 0.63 % | 0.89 % |
| FP4, scale from the row's maximum (A1-A7 with `s = max / 2688`) | Basalt long prompts | 9.35 % | 8.71 % |
| the same, each block's scale byte the best of 5 | llama.cpp above 8 rows | 8.57 % | 8.28 % |
| FP4 in two terms (the rounding, then the rounding of the rest) | Basalt option | 0.86 % | 0.81 % |
| FP4, stored scale (A1-A7), row maximum 0.01, 0.3 or 1 times the calibrated maximum | SGLang W4A4 | 9.35-9.37 % | 8.71-8.85 % |
| FP4, stored scale, row maximum 1.3 times the calibrated maximum | SGLang W4A4 when it clips | 10.2 % | 12.7 % |
| FP4, stored scale, row maximum 2 times the calibrated maximum | | 16.6 % | 26.0 % |

So the stored scale and a scale from the row's own maximum give the same error as long as nothing clips: the block
scales absorb the difference (E4M3 spans 2^-9 .. 448). The stored scale can only lose (clipping); what it saves is
one maximum over the row. Strata measured the same sizes on real rows of another model (Strata 3). These are errors of
one product on synthetic rows, not of the model's output (open question 3).

### llama.cpp

1. **36-byte blocks.** Its converter moves the checkpoint's bits into ggml's `NVFP4` type: 64 values = 4 scale bytes
   followed by 32 code bytes; inside each 16-value sub-block, byte j holds value j in the low nibble and value j + 8 in
   the high nibble; scale bytes are kept with the sign bit cleared
   (`ST/engine/third_party/strata-gguf-py/converter/conversion/base.py:780-802`;
   `ST/engine/third_party/strata-llama/ggml/src/ggml-common.h:221-227`, `ggml-quants.c:589-612`).
   Lossless for this checkpoint (no scale byte has the sign bit or is 0x7F).
   Verdict: optimisation (scales travel with their codes; the two halves of a sub-block separate with one mask). It is
   also the likeliest misreading: two nibble orders exist, and one layout read with the other's rule gives plausible
   wrong numbers.
2. **That order goes to the FP4 instruction as it is.** llama.cpp writes the activations in the same split-half order
   and passes each 32-bit word as 8 consecutive K elements (`LCC/quantize.cuh:38-39`, `LCC/quantize.cu:179-180`,
   `:262-275`); Basalt does the same (`BA/src/prefill/moe_fp4.cu:128-131`). This works because a reordering inside a
   block of 16, applied to both operands, changes neither the sum nor the block's scale.
   Verdict: optimisation. The checkpoint's own order is just as valid if the activations are packed like the weights
   (A7 in 4.4).
3. **Doubled integer table.** ggml stores E2M1 as int8 `0, 1, 2, 3, 4, 6, 8, 12` and halves the decoded scale
   (`ggml-common.h:1126-1129`, `ggml-impl.h:512-527`). Code 8 becomes +0 instead of -0. Scale bytes 0x00 and 0x7F decode
   to 0 there; neither occurs here; subnormal scale bytes are decoded.
   Verdict: optimisation (integer dot products); same values.
4. **Scales as side tensors.** `weight_scale_2` becomes a per-expert F32 `.scale` tensor that multiplies the product's
   output; `input_scale` becomes a per-expert `.input_scale` tensor (`base.py:804-812`, `:890-907`) that the graph hands
   to the product, defined as "divide the input by it before quantising, multiply the result by it"
   (`<ref>/web/llama.cpp-extra/ggml/ggml_include_ggml.h:1326-1359`; `LCG:1899-1913`, `:1985-1994`).
   Verdict: faithful to the format. But see 5: the CUDA back end does not read the input scale.
5. **Activations in the CUDA back end.** In its many-row product, with NVFP4 weights on a Blackwell GPU, the inputs
   are rounded to FP4 by default, otherwise (or when the graph or `GGML_CUDA_MMQ_PREC` asks for 8 bits) to int8 blocks
   of 32 (`q8_1`) (`LCC/mmq.cu:93-137`, `:246-248`). A model file can also name tensors that must not get 4-bit
   activations (`general.tensor_extra.prec_a4`; `<ref>/web/llama.cpp-extra/ggml/src_llama-model.cpp:1533-1566`).
   The routed experts of up to 8 token rows, so every decode step and every small verify window, do not reach that
   product at all: on a Blackwell GPU they go to the vector kernels, NVFP4 weights times int8 blocks of 32 with an FP16
   block scale (`LCC/ggml-cuda.cu:2365-2376`, `LCX/mmvq.cuh:3`, `LCC/mmvq.cu:299-305`, `:46`; the dot at
   `LCX/vecdotq.cuh:334-362`; the rounding, half away from zero with `d = block max / 127`, at `LCC/quantize.cu:106-152`).
   The few-row tensor-core kernels (9 to 24 rows on this GPU class) do not take NVFP4 experts, and their FP4 variant
   exists only for products without expert ids (`LCX/mmq-few.cu:96-98`, `:1608-1610`, `:1668`; `LCC/quantize.cuh:38-48`).
   So llama.cpp writes text with W4A8 experts and reads prompts with W4A4 experts. The FP4 quantiser makes its own global scale per token row at run time,
   `g = max over the row / (6 * 448)` (`LCC/quantize.cu:293-356`, the scale at `:344`), and picks each block's scale
   byte as the best of 5 candidates by squared error: the code of `block max / (6 g)` and its neighbours -1, +1, -2,
   +2 (`:179-221`). The row scales are handed to the product kernel (`LCC/mmq.cu:308-310`). The stored input scale is
   read in none of the ten `LCC/` files; only the weight scale is (`LCC/ggml-cuda.cu:2230-2234`, `:2354-2359`).
   Verdict: a deviation on purpose, worth knowing: it cannot clip and needs no calibration, at the price of one
   maximum per row and five trial roundings per block. It is not the form the checkpoint was calibrated with (4.4).
6. **Accumulator hint.** Products with NVFP4 weights are marked "may accumulate in BF16 or F32"
   (`LCG:1915-1917`, `:1996-1998`; meaning at `ggml_include_ggml.h:1272-1277`).
   Verdict: a permission of that library, not a property of the format. f32 sums are what 4.2 point 3 asks for.
7. **FP8 table in f32.** The table stays as checkpoint bytes and the gathered rows are multiplied by the F32 scale
   (`LC:217-223`, `:1436-1439`).
   Verdict: the exact product, more precise than the reference runtime's BF16 product (4.6); a bit-for-bit comparison
   with SGLang would show the difference.
8. **A power-of-two rescale of h that this model does not get.** For four other architectures the graph divides each
   (token, expert) row of h by `2^ceil(log2(max / 1024))` before the down product and multiplies the result by it, to
   keep FP16 block sums of int8 activations in range (`LCG:1942-1977`, `:2742-2756`). The list of architectures
   (`<ref>/web/llama.cpp-arch/src_llama-arch.cpp:1642-1650`) does not hold this model.
   Verdict: not part of this model's path. It is the same hazard as Strata 2: an activation scale kept in FP16 has a
   range.
9. **Expert cache.** Section 5: bytes only, off by default.
   Verdict: no hidden state in the math.

### Basalt

1. **Reads this checkpoint's experts as they are** and repacks them into the same 36-byte blocks
   (`BA/tools/convert/checkpoint.py:115-130`); refuses a sign-bit or 0x7F scale byte (`:242`). Each expert becomes one
   blob `[gate | up | down]` plus a 16-byte tail `{s_gate, s_up, s_down, 0}` from the three `weight_scale_2`
   (`:211-250`; `BA/docs/model-file/qwen4-35b-a3b.md:40`). Each projection's f32 sum is multiplied by its own scale
   (`BA/src/models/qwen4exp/kernels/dec_moe.cuh:574-595`, `:809-820`). Its own decoder uses the order `q * (s * g)`
   (`BA/tools/convert/checkpoint.py:1113-1115`).
   Verdict: optimisation (one contiguous read per expert, scales next to the data).
2. **Decode with 16-bit activations.** A decode window's experts run as W4A16: x and h rounded to FP16, sums in f32
   (`BA/include/basalt/kernels/moe_ffn.hpp:42-46`). `input_scale` is not read
   (`BA/tools/convert/checkpoint.py:304-305`). Its document gives the reason: FP4 inputs in decode (W4A4, "calibrated
   per-layer scales") raised KLD over its test suite from 0.0718 to 0.1074 and lowered top-1 from 93.62 % to 92.08 %
   (`BA/docs/precision/qwen4-35b-a3b.md:65-67`).
   Verdict: a measured choice, worth knowing. It is not a measurement of this checkpoint's W4A4: the document does
   not say which pack or whose scales; the baseline 0.0718 is the published pack's figure (0.0721 +- 0.0037, `:61`),
   whose experts are re-rounded from BF16 (point 5); and the converter does not read `input_scale`.
   The FP16 form itself costs 0.02 % per product (table above), so it is the exact reading of 4.2 for practical
   purposes. One wrong detail in its source: the comment gives the decoded weight "at most 5 significant bits"
   (`BA/src/kernels/cuda/expert_tile.cuh:11-12`); it is 6 (3 x 15 = 45; `x1_layouts.py`), which FP16 holds as well.
3. **FP4 inputs for long prompt reads, with a per-token scale.** Prompts of 1,024 tokens or more run the experts on
   the FP4 tensor cores: per token row `g = max / (6 * 448)`, per 16 values the scale byte `E4M3(block max / (6 g))`
   (saturating), codes by `cvt.rn.satfinite.e2m1x2.f32`, the row's `g` kept as one f32 per token for the product
   (`BA/src/prefill/moe_fp4.cu:53-60`, `:128-131`, `:140-150`, `:207-236`; `BA/include/basalt/prefill/moe_fp4.hpp:1-5`).
   Cost in its document: KLD 0.0611 against 0.0537 with 16-bit activations on long prompt reads, at about twice the
   prompt-read speed (`BA/docs/precision/qwen4-35b-a3b.md:67-69`). An option sends two FP4 terms per value, the rounding
   and the rounding of what is left, about 8 bits (`moe_fp4.hpp:29-33`). Before the instruction it clears bit 7 of the
   weights' scale bytes and turns 0x7F into 0, "NaN in hardware" (`moe_fp4.cu:614-616`); neither occurs here.
   Verdict: a deviation on purpose (same idea as llama.cpp's, without the scale search); the two-term form is an
   optimisation worth knowing if 4-bit inputs prove too coarse.
4. **8-bit inputs measured as free.** On Qwen3.8-Flash-Next, int8 activations into the routed experts (W4A8) changed
   KLD by +0.0002 [-0.0008, +0.0012], its verdict "lossless" (`BA/docs/precision/qwen38-flash-next.md:121`). Basalt has
   decode kernels that take the experts' input as int8 blocks of 32 with one scale
   (`BA/src/models/qwen4exp/kernels/dec_moe.cuh:565-569`), built for NVFP4 experts too (type 40 in the lists at
   `:1064-1071`). They belong to the decode tail that spreads experts over a second card and the CPU
   (`BA/include/basalt/models/qwen4exp/kernels/dec_moe.hpp:1-10`); the decode of a pack made from this checkpoint on
   one card is the FP16 tile path of point 2 (see `11-basalt-decode.md`). Prompt chunks below 1,024 tokens also run
   the experts with int8 blocks, through a port of llama.cpp's many-row integer product
   (`BA/src/models/qwen4exp/prefill/layout.hpp:60-62`, `layout.cpp:262-263`).
   Verdict: optimisation worth knowing; measured on another model. 0.6-0.9 % per product on synthetic rows here.
5. **Its published pack does not hold this checkpoint's numbers.** The experts are rounded again from Qwen's BF16
   weights with error feedback against input statistics, and the n-gram table is re-quantised to IQ4_NL (or Q8_0)
   (`BA/docs/model-file/qwen4-35b-a3b.md:3-16`, `:40-41`, `:45`; `BA/docs/precision/qwen4-35b-a3b.md:16-20`). On its
   28 written conversations, a pack made from this checkpoint's codes scores KLD 0.0196 +- 0.0022, one rounded from
   BF16 with Model Optimizer's plain rule (block scale = block maximum / 6) 0.0230 +- 0.0028 (`:79-86`).
   Verdict: not a misreading, a different quantisation. Numbers from the published pack say nothing about the bytes
   described here.
   The pack that runs on this machine is in between (`<basalt>-tools/basalt-convert.ps1:1-2`, `:13`): it
   was built from this checkpoint without a statistics file, so its experts ARE this checkpoint's codes, scale bytes
   and `weight_scale_2`, moved into 36-byte blocks (point 1); its n-gram table is NOT the FP8 bytes but the
   `--ple-q iq4_nl` re-rounding (point 6).
6. **The n-gram table is not served as FP8.** The converter forms `table[code] * float32(scale)`
   (`BA/tools/convert/model_sections.py:619-626`, `:691-705`), the exact product like llama.cpp's, and rounds it
   again: to IQ4_NL (blocks of 32 values, 16-entry non-linear codebook, one FP16 scale; 18 bytes per block, so 72
   bytes per 128-value row instead of 128) or to Q8_0. The engine reads those rows, in the published pack and in the
   pack on this machine (`BA/include/basalt/models/qwen4exp/kernels/ngram.hpp:7-10`;
   `BA/docs/model-file/qwen4-35b-a3b.md:45`). A plain 4-bit rounding of that kind moves a row by at most 7.3 %
   (relative L2 on 2,000 real rows, `x3_ngram_forms.py`; Basalt's search is more careful, so its error is smaller),
   up to about 50 times the 0.15 % of the reference's BF16 product (4.6).
   Verdict: a deviation on purpose (it saves 44 % of the table's bytes), and evidence that the model writes good text
   with a table this coarse. So the choice between the f32 and the BF16 product of 4.6 cannot matter for quality; it
   matters only for bit-exact tests.
   **Trap:** `PLE_DIM = 160` at `:616` is another model's row width; Qwen4's rows are 128 wide.
7. **Row cache for the table.** Section 5: constant rows, bounded, no effect on values.
   Verdict: no hidden state in the math.
8. **Expert blob size.** Three matrices in 36-byte blocks are 1,769,472 bytes (the checkpoint's codes plus scale
   bytes exactly); with the 16-byte tail, rounded up to a multiple of 144: 1,769,616 bytes per expert
   (`BA/src/kernels/cuda/moe_ffn.cu:176-180`), against 1,769,496 in the checkpoint.
   Verdict: layout only.

### Strata

1. **Same lossless repack** (through llama.cpp's converter), then its own `experts.bin`: `[gate | up | down]` plus the
   tail `{s_gate, s_up, s_down, 0}` (`ST/docs/NVFP4.md:36-38`, `:47-49`). Its check tool decodes the checkpoint as
   `E2M1 * E4M3 * weight_scale_2` in f32 with "element 2j low, 2j+1 high", compares bit for bit with the repacked
   blocks, and notes the -0 of code 8 (`ST/terminal/tools/nvfp4_verify.py:37-45`, `:92-104`).
   Verdict: an independent confirmation of 4.2.
2. **Where the scale is applied matters.** `h = silu(s_gate * (G x)) * (s_up * (U x))`, `y = s_down * (D h)`: each
   scale on its own product's f32 output. Folding `s_down` into the up product left h near 1e-5; h was then stored in
   int8 blocks with an FP16 scale, which fell into FP16's subnormals, and one expert's output was off by 2 to 12 %
   instead of 1.1 % (`ST/docs/NVFP4.md:76-83`).
   Verdict: a possible mis-implementation, not a misreading. The scales are about 1e-4, so scale first, then store in
   16 bits; the mirror image is point 3 of 4.2 (unscaled sums are too large for FP16).
3. **8-bit inputs in decode and as the default prompt mode.** W4A8 (int8 blocks with float scales): one product is
   0.53 % off, first-token KL 0.0018. W4A4 on the FP4 tensor cores: 8.6 % and KL 0.0080. On real rows of layer 20:
   0.46 % / 0.90 % (gate and up / down) against 7.2 % / 8.4 % (`ST/docs/NVFP4.md:87-123`). Measured on
   Qwen3.8-Flash-Next, so indicative here. The 7 to 9 % of a 4-bit input are of the size of the 9.7 % rounding error of
   the synthetic row in 4.8. Strata's own FP4 unit was not read; it builds on llama.cpp's quantiser (llama.cpp point 5).
   Verdict: optimisation worth knowing: int8 inputs leave a tenth to a sixteenth of the error of FP4 inputs.
4. **FP8 table kept as bytes**, `table[b] * scale` in f32, a NaN byte read as 0
   (`ST/engine/src/kernels/ngram.cpp:172-191`). For Qwen3.8-Flash-Next the rows are 160 wide and the scale is BF16
   (`ST/terminal/tools/ple_fp8_pack.py:5-11`); here 128 and F32.
   Verdict: the same reading as llama.cpp; the 160 is a possible misreading.

### Inside the reference runtime

SGLang's back ends do not agree with each other either:

- **Global weight scale in BF16 (Marlin).** Marlin casts `weight_scale_2` to the activation dtype and multiplies the
  16-bit output (or the routing weight) by it (`SG/layers/quantization/marlin_utils_fp4.py:47-59`, `:599-600`;
  `<ref>/web/sglang-main/src/python/sglang/kernels/jit/csrc/gemm/marlin_moe/marlin_template.h:586-587`,
  `:1632-1635`). Only 1,378 of the 30,720 values are BF16 numbers; rounding moves the others by up to 0.37 % (mean
  0.14 %). TRT-LLM and CUTLASS keep f32 alphas. The checkpoint's value is the F32 one.
- **Block scales re-encoded (Marlin).** Each scale byte becomes the high byte of the FP16 form of `128 * scale`, shifted
  left by one bit: 5 exponent bits and 3 mantissa bits (`marlin_utils_fp4.py:38-44`). That form holds every scale
  value 0x01..0x7E exactly, the subnormal ones too (checked with numpy, `t15_marlin_scale.py`).
- **4-bit or 16-bit activations** (4.4).
- **FP8 table product rounded to BF16** (4.6).

## 9. Open questions

1. **The fork was not read.** `github.com/radixark/sglang-day0-qwen4` answers 404. Upstream SGLang (commit 5966359b)
   was read instead; its model file serves the sibling class name `Qwen4ExpForConditionalGeneration`, and its
   cookbook describes behaviour its source does not have (question 2). Whether the fork's expert and table paths
   differ from 4.4-4.6 is unknown. Settles it: the fork's source, or the Python package RadixArk ships.
2. **Which form runs on SM12x.** Source: `auto` picks FlashInfer CUTLASS, W4A4
   (`SG/layers/quantization/modelopt_quant.py:2548-2583`). Cookbook: `auto` picks Marlin, W4A16, on SM12x. Settles it:
   the log line "ModelOpt NVFP4 MoE: auto uses ..." of an SGLang server on an SM12x GPU.
3. **What 4-bit inputs cost on this checkpoint.** Three forms exist: W4A4 with the stored `input_scale` (calibrated,
   clips above `2688 * input_scale`), W4A4 with a per-token scale (llama.cpp, Basalt), W4A16. The numbers in section 8
   are for other packs, other scale rules or another model; the table at the head of section 8 is per product on
   synthetic rows and says only that the two W4A4 forms are equal until the stored scale clips. Whether real rows
   exceed `2688 * input_scale`, and how often, is unknown. Settles it: the reference implementation run all three
   ways over the project's test prompts (KLD and top-1 against each other), counting clipped blocks.
4. **dtypes inside the TRT-LLM fused FP4 MoE kernel.** For the CUTLASS kernel this is answered in 4.5 (BF16 after
   each GEMM, activation in f32, h rounded to BF16 before the 4-bit rounding). The TRT-LLM kernel (what `auto` picks on SM100; not
   this machine's path) was not read: in which type it holds g_, u_ and h, and in which type y leaves it. Whether the
   engine should copy the BF16 roundings of g_, u_ and h is a design decision that needs a measurement (KLD with and
   without them). Settles the first part: flashinfer's TRT-LLM MoE kernel sources.
5. **The 498 blocks with a subnormal scale and all codes +-6** (497 in layer 9 expert 215): a calibration artefact or
   intended? It does not change how to decode. Settles it: the BF16 original of that expert (`Qwen/Qwen4-35B-A3B`, not
   on this machine) decoded next to it; the same comparison would turn 4.8 from a plausibility check into a proof.
6. **The FP4 instruction's scale operand on this GPU.** The PTX text says: with `scale_vec::4X` all four bytes of the
   32-bit scale operand are used (the byte selectors must be 0); thread selector a = 0 or 1 names the lower or upper
   thread pair of each quad as the supplier of A's scales, thread selector b = 0..3 the one thread of each quad that
   supplies B's (`PTX:32330-32372`). Which byte scales which 16 of K, and which thread of the
   pair holds which row, is only in figures that the text copy lacks. Basalt's kernel answers by example, with both
   selectors 0: byte s scales the s-th 16 of K; for A, thread 0 of a quad holds the scales of row groupID and thread 1
   those of row groupID + 8; for B, the scales of column groupID (`BA/src/prefill/moe_fp4.cu:53-61`, `:582`,
   `:606-627`). The text also does not say whether scale bytes 0x01..0x07 act as subnormals; if not, exactly the 498
   blocks of 3.3 (values up to 4.73e-6) would differ from 4.2. Settles it: a lab program that runs the instruction on
   known blocks, one of them with scale byte 0x01, and compares with 4.2 (GPU; not done in this task).

## Verification (source check)

Done 2026-12-07 by a second engineer who did not write this file. CPU only, numpy, nothing run from the references,
no server touched. Scripts and intermediate results: `<ref>/scratch/05-nvfp4-verify/`
(`v00` .. `v16`, every one exits 0). Each step was first derived from the sources, then compared with the text above.

### What was checked and how

- **Two independent implementations.** `spec_impl.py` was written from the text of 4.1-4.7 alone; `ref_modelopt.py` is a
  step-by-step numpy transcription of Model Optimizer's export and calibration code (commit 56e8d564) and of the
  flashinfer quantiser. `v03_spec_vs_ref.py` compares them: both E4M3 tables for all 256 bytes, the E4M3 encoder on
  200,000 values plus every tie and the saturation edge, the E2M1 encoder on all boundaries, W1-W5 on random bytes and
  on the real experts layer 0 expert 0, layer 9 expert 215, layer 12 expert 97, layer 20 expert 7 and layer 39 expert
  255, A1-A7 on random rows, T1-T4 on all bytes. All equal, bit for bit. No wrong formula, shape, axis, constant or
  off-by-one was found.
- **Test vectors** of 4.7 (`v04_vectors.py`): the three byte rows, scale bytes, scale bits, the four f32 words per
  matrix, both sums, and n-gram row 0 with both sums and the count 17: all reproduced.
- **Config and tensors** (`v00_offsets.py`, `v06_scalars.py`): section 2 against `config.json` and
  `hf_quant_config.json`; names, dtypes and shapes of all 30,720 x 4 expert tensors and the 128 table shards against
  `tensors-main.tsv` and the shard headers.
- **Every fact of 3.3 over the whole checkpoint** (`v05_scan_scales.py`, `v06_scalars.py`, `v07_codes.py`,
  `v07b_blockmax_kind.py`, `v08_subnormal.py`, `v09_table_scan.py`, `v09b_table_facts.py`): scale byte range, the 498
  subnormal blocks with their histogram, places and codes, both scalar ranges and equalities, the 80 activation scales
  and the per-layer table of 4.4, the code histogram, the table's byte histogram (all 20,480,458,752 bytes).
- **4.2 remarks** (`v11_misc.py`, `v16_product_forms.py`): 237 distinct `q * s`; the two decode orders differ by 1 ulp
  in 4.4-9.7 % of the weights of 8 matrices; the block formula of 4.5 equals `decode(W) @ represented(x)` to 6e-8.
- **4.6** (`v12_table48.py`, `v10_ngram_rows.py`): the 58 byte values that a BF16 product rounds, 19.71 % of the
  bytes, the padding rows, the row statistics, the shard and offset arithmetic.
- **4.8** (`v02_decode_expert.py`, `v13_nibble_tests.py`, `v13b_aggregate.py`, `v14_quant_error.py`,
  `v15_marlin_scale.py`): the statistics table; nibble test B exactly; nibble test A exactly when the median over the
  32 experts is taken; the block-layout test in direction and size; the Marlin numbers of section 8.
- **Decode form against window form** (`v16_product_forms.py`): quantising and multiplying one token at a time gives
  the same bits as the whole window at once, for the quantiser (state: none), the n-gram rows and the W4A4 expert
  product. Sections 5 and 6 hold.
- **Citations**: every `name:line` of the file was opened and compared with the claim (HF, HFMAP, MO, SG, FI, CUDA,
  PTX, LC, LCG, LCC, BA, ST). The flashinfer fused MoE sources and Python front ends were downloaded for this
  (`FIM/`, public GitHub, no data about this machine in the requests).
- **Sizes and costs** of 3.3 and 7: recomputed from the tensor list.

### Changes made, with evidence

1. **4.4, who quantises the activations.** The text named one path (SGLang calling the `FI` kernel). Read: on SM100
   SGLang asks for flashinfer's `cute-dsl` quantiser (`SG fp4_utils.py:23`); on SM11x/SM12x under `auto` the CUTLASS
   runner gets BF16 x and the fused kernel quantises inside, per (token, expert) copy with one scale. Same operations
   in all three places (`FIM` lines in 4.4). Rewritten.
2. **4.4, "compile-time switch".** The exact variant is a template parameter picked at run time from an environment
   variable; a "4 over 6" variant exists and is off by default. Its formulas are now stated.
3. **4.5 and open question 4, types inside the fused kernel.** Was "not read". Read for CUTLASS: BF16 GEMM outputs,
   f32 activation, BF16 h before the 4-bit rounding, BF16 y. Open question 4 now covers only the TRT-LLM kernel and the
   decision whether to copy those roundings.
4. **4.5, where `1 / s_h` is folded.** It goes into the up half's output scale only, not "the gate/up output scale"
   (`SG flashinfer_trtllm.py:863-886`).
5. **4.4, what the two arithmetics can change.** Not only a code: the scale byte too, and then a whole block.
   Measured with a numpy model (numbers in 4.4).
6. **4.1 / 4.7, code 8.** Model Optimizer's table has +0 at index 8 (`nvfp4_tensor.py:27`; the citation said `:28`), so
   its table decode gives `00000000` where the test vector shows `80000000`. Note added in both places.
7. **3.3, "is a BF16 number in all 30,720" / "in all 80".** True only to within 1 ulp of f32 (as 4.3 already said):
   exact in 25,223 of 30,720 and 63 of 80 (`v06_scalars.py`).
8. **3.3, block maxima "56-61 %" and "37-39 %".** These are ranges over the three matrix kinds, not over layers; the
   values per kind and the per-layer ranges are now given (`v07b_blockmax_kind.py`).
9. **3.3 / 4.6, "0x7E occurs 3 times".** The magnitude 448 occurs 3 times: byte 0x7E twice, 0xFE once
   (`v09b_table_facts.py`).
10. **Smaller:** 4.7e-6 -> 4.73e-6 (measured 4.726e-6); largest scale byte per matrix now also for gate and up, and
    byte 0x10 never occurs (`v05_scan_scales.py`); 4.4 "Top" now says where the scale byte reaches 448 (432) and where
    clipping starts (448), instead of 464; 4.8 says which experts and which average the nibble table uses.

### What could not be verified

- **GPU behaviour.** `rcp.approx.ftz.f32` cannot be reproduced on the CPU (its error was modelled as +-1 ulp), and the
  FP4 MMA instruction's scale operand and subnormal scale bytes need a GPU run (open question 6).
- **Triton's cast to `float8e4nv`** in the calibration kernel was taken to be round-to-nearest-even with saturation,
  like PyTorch's and CUDA's; no source for Triton's rounding was read.
- **The fork** `radixark/sglang-day0-qwen4` (404) and **the TRT-LLM fused kernel** were not read.
- **The decoded weights against the BF16 originals**: the originals are not on this machine, so 4.8 stays a
  plausibility check (open question 5).
- **Seeds.** The 4,000 random n-gram rows and the synthetic Gaussian row of 4.8 were redone with other random draws:
  same sizes (quantiser error 9.6 % mean over the rows tried, range 9.1-10.0, against the stated 9.7 %; 42.8 % mean, range
  35.6-49.5, against the stated 47 %), not the same digits.
- One scan chunk of the table (shards 80-127) ran 81 s, over the one-minute rule, because the files were not cached.

## Verification (cross-implementation)

Done 2026-12-07 by a third engineer, through the engines instead of the PyTorch and Model Optimizer code: llama.cpp
(`LC`, `LCG`, `LCC/`, and five more files of the same commit fetched as `LCX/`), Basalt 0.7.1 (converter, decode and
prompt kernels, n-gram reader, documents) and Strata (converter copy, n-gram reader, `docs/NVFP4.md`). CPU only,
numpy, nothing run from the references, no server touched. Scripts: `<ref>/scratch/05-nvfp4-cross/`
(`x1_layouts.py`, `x2_activation_forms.py`, `x3_ngram_forms.py`; each exits 0).

### What was compared

| Spec step | llama.cpp | Basalt | Result |
| --- | --- | --- | --- |
| W1 nibble order | converter: low nibble = even element, then split halves per 16 | converter docstring and code: the same | agree with the spec |
| W2 E2M1 table | int8 table of doubled values, +0 for code 8 | `cvt.rn.f16x2.e2m1x2` (decode), table (converter) | same values; only the sign of zero differs |
| W3 E4M3 scale byte | bit 7 cleared, 0x00 and 0x7F read as 0, subnormals decoded, value halved | bit 7 cleared, 0x7F read as 0, `cvt.rn.f16x2.e4m3x2` | same values for every byte that occurs (0x01..0x7E) |
| W4-W5 global scale | per-expert F32 tensor, multiplied into the product's f32 output | f32 tail of the blob, multiplied into each projection's f32 sum | as 4.2 point 2; neither forms `fl32(s * g)` per block |
| A1-A7 | own rule: scale from the row, best of 5 scale bytes; stored `input_scale` not read by the CUDA back end | A1-A7 exactly, with `s = row max / 2688` | the spec's steps are the reference's; Basalt's quantiser confirms their arithmetic with another `s` |
| T1-T3 | FP8 bytes gathered, times F32 scale, in f32 | not served as FP8 (IQ4_NL rows) | spec corrected (below) |

- **Storage and decode forms, bit for bit** (`x1_layouts.py`; 15 real matrices: layer 0 expert 0, layer 9 expert 215,
  layer 12 expert 97, layer 20 expert 7, layer 39 expert 255). A repack into 36-byte blocks written from the
  description in section 8 and decoded with the doubled integer table and the halved scale equals the spec's `q * s`
  in every weight. The FP16 product of code and scale (Basalt's decode) equals it too, also for the subnormal scale
  bytes. Over all 16 x 126 pairs of code and scale byte: 237 distinct positive values, at most 6 significant bits,
  2^-10 .. 2688, the FP16 product exact. The only difference is code 8: -0 in the spec's table, +0 in the integer
  table (42,176 to 59,342 such weights per matrix).
- **Activation forms** (`x2_activation_forms.py`): the table at the head of section 8.
- **N-gram readings** (`x3_ngram_forms.py`): numbers in 4.6 and Basalt 6.
- **Hidden state.** Searched both engines' expert and table paths for anything carried from token to token or from
  request to request. Found only places for constant bytes: Basalt's row cache, llama.cpp's optional expert cache,
  Basalt's residency tables for a second card (section 5). No carried number.
- **Rollback.** Section 6's "nothing" holds in both engines: the experts' temporaries are per row, the table rows are
  constants. Rows fetched and experts read for rejected tokens need no undo. The token history that produces the row
  numbers is the PLE spec's.
- **Sizes**: 3.3 and 7 recomputed; a 36-byte-block expert is 1,769,472 bytes, the same as codes plus scale bytes.

### Changes made, with evidence

1. **4.6, who uses the exact f32 product.** The text listed Basalt with llama.cpp and Strata. Basalt's converter forms
   the f32 product but the engine serves a 4-bit (IQ4_NL) or Q8_0 re-rounding, also in the pack on this machine
   (`BA/include/basalt/models/qwen4exp/kernels/ngram.hpp:7-10`, `<basalt>-tools/basalt-convert.ps1:13`).
   Corrected in 4.6; Basalt 6 rewritten with the measured sizes (0.15 % for the BF16 product, at most 7.3 % for a
   4-bit rounding).
2. **Section 8, llama.cpp's decode activations ("not traced which").** Traced: NVFP4 experts with up to 8 token rows
   go to the vector kernels with int8 blocks; the few-row tensor-core kernels exclude NVFP4 experts; FP4 activations
   start above 8 rows (`LCC/ggml-cuda.cu:2365-2376`, `LCX/mmq-few.cu:96-98`, `:1608-1610`, `:1668`, `LCX/mmvq.cuh:3`).
   Table row and point 5 rewritten; the per-tensor switch `general.tensor_extra.prec_a4` added.
3. **Section 8, Basalt's int8 decode kernels ("not traced").** They are built for NVFP4 and belong to the multi-tier
   decode tail; short prompt chunks use int8 blocks too. Point 4 and the table row rewritten.
4. **Section 8, which Basalt pack runs here.** Experts: this checkpoint's bits. Table: IQ4_NL. Added to point 5.
5. **4.5, a third form.** W4A8 added with its formula, because it is what llama.cpp decodes with; the rounding points
   of Basalt's W4A16 added.
6. **Section 6.** Added: the engines pick the activation form by row count, so a token's bits depend on the size of
   its pass. Not a rollback problem; a reproducibility one.
7. **Section 5.** Added the engines' caches and the result of the search for carried numbers.
8. **Section 8.** Added the error table of the activation forms, llama.cpp 8-9, Basalt 7-8, and the quirk in a
   Basalt comment (5 significant bits; it is 6, as 4.2 says).

No formula, shape, axis or constant of 4.1-4.7 had to be changed.

### What remains uncertain

- **Real activations.** The error table uses synthetic rows. Whether real rows clip against `2688 * input_scale`,
  and what each form costs in output quality on this checkpoint, is open question 3.
- **GPU instructions.** `cvt.rn.f16x2.e2m1x2`, `cvt.rn.f16x2.e4m3x2` on subnormal scale bytes, and the FP4 MMA's
  handling of them were taken from the sources' comments and the PTX text, not run (open question 6).
- **Basalt's IQ4_NL error** was bounded with a simpler search of my own (7.3 %), not measured with its converter.
- **Which Basalt decode path this machine takes** rests on `11-basalt-decode.md`; here only the kernels were read.
- **llama.cpp's NVFP4 path was read, not observed**: on this machine llama.cpp runs a Q6 file, so the dispatch for
  NVFP4 experts on compute capability 12.1 is from the source (it assumes a build for this architecture).
