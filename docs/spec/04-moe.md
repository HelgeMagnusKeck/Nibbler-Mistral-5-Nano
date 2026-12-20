# 04 - Mixture-of-experts block

Key `04-moe`, written 2026-12-07. Classes covered: `Qwen4MoeTextMLP`, `Qwen4MoeTextExperts`, `Qwen4MoeTextTopKRouter`,
`Qwen4MoeTextSparseMoeBlock`. Everything here was read in the sources below; what is marked `[N1]`..`[N8]` was also
checked on the real checkpoint with numpy on the CPU. Nothing ran on the GPU, no server was touched, no PyTorch was
available. Formulas and pseudo-code are in my own words; no reference code is reproduced.
A second engineer checked the file on 2026-12-07 against the sources and with independent numpy scripts. What was
checked, what was changed and what stays unverified is in the last section, "Verification (source check)".

## Sources and checks

| Key | Source |
| --- | --- |
| `M:n` | `<ref>/transformers/qwen4_moe/modeling_qwen4_moe.py`, line n. The ground truth. |
| `CFG:n` | `<ref>/transformers/qwen4_moe/configuration_qwen4_moe.py` |
| `PT/..:n` | PyTorch's documentation strings at tag `v2.8.0`: `torch/nn/functional.py`, `torch/_torch_docs.py`, `torch/_tensor_docs.py`. Copies in `<ref>/web/pytorch-docs/` (file names with `_` for `/`). Read as documentation; PyTorch itself is not on this machine |
| `TI:n`, `TC:n`, `TL:n`, `TU:n` | transformers at commit `4d3c8dcf` (the commit `M` is from): `integrations/moe.py`, `conversion_mapping.py`, `core_model_loading.py`, `modeling_utils.py`. Copies in `<ref>/web/transformers-moe/` (`integrations_moe.py`, the others under their own names). |
| `TM:n`, `TG:n` | transformers at the same commit: `modeling_layers.py` (the MTP model classes) and `configuration_utils.py` (`get_mtp_config`). Copies in `<ref>/web/transformers-mtp/` |
| `MO/..:n` | Model Optimizer at commit `56e8d564`, the tool that produced the checkpoint: `<ref>/web/modelopt/src-56e8d564/modelopt/torch/..`. All `MO` line numbers are for this tree. The checkpoint's README calls this commit "v0.48.0" (`README:75`), but the release tag `0.48.0` is another commit (`e2f328a1`, tree `.../modelopt/src-0.48.0/`) and behaves differently in two places that matter here (sections 4.4 and 4.5). |
| `README:n` | the checkpoint's own `<models>/RadixArk-Qwen4-35B-A3B-NVFP4/README.md` |
| `SG/..:n` | SGLang, the runtime the checkpoint's README names: `<ref>/web/sglang-main/src/python/sglang/srt/..`. It is upstream `sgl-project/sglang`, branch `main`, as downloaded on 2026-12-07; its cookbook is `.../sglang-main/src/docs/cookbook/` of the same download |
| `LG:n` | llama.cpp `src/llama-graph.cpp` at master `8b8662c`: `<ref>/web/llama.cpp-extra/src_llama-graph.cpp` |
| `LA:n`, `LH:n` | llama.cpp at the same commit: `src/llama-arch.cpp` (`<ref>/web/llama.cpp-arch/src_llama-arch.cpp`) and `ggml/include/ggml.h` (`<ref>/web/llama.cpp-extra/ggml/ggml_include_ggml.h`) |
| `LCC/..:n` | llama.cpp's CUDA back end and `ggml-impl.h`: `<ref>/web/llama.cpp-nvfp4/ggml-cuda_<file>`, `ggml_ggml-impl.h`. Another task's download; `05-nvfp4.md` records it as the same commit `8b8662c` |
| `LQ:n` | `<ref>/llama.cpp/src-models/qwen4exp.cpp` |
| `B/..:n` | Basalt 0.7.1: `<basalt>-0.7.1/..` |
| `S/..:n` | Strata: `<dev>/Strata/..` |

Numeric checks: `<basalt>/.venv/Scripts/python.exe -I <ref>/scratch/04-moe/<script>`.

| Tag | Script | What it checked |
| --- | --- | --- |
| N1 | `t01_offsets.py` | the offsets in `docs/spec/tensors-main.tsv` are absolute file offsets |
| N2 | `t02_scales.py` | the scalars of all 30,720 expert matrices: which are equal to which |
| N3 | `t03_router.py` | routers and shared-gate vectors of the 40 layers: dtype, shape, finite, duplicate rows |
| N4 | `t04_dequant.py` | four experts decoded: where the two weight scales enter, magnitudes against BF16 tensors |
| N5 | `t05_block.py 20` | the block of this file on synthetic Gaussian inputs with layer 20's real weights |
| N6 | `t06_table.py` | the table of section 3.4 |
| N7 | `t07_anchor.py 0 20` | the check values of section 4.7 |
| N8 | `t08_factored.py` | the factored formulas of sections 4.3 and 4.4 against the decoded-matrix products, one expert |

Symbols: `H` = 2048 (hidden), `E` = 256 (experts), `K` = 8 (experts per token), `F` = 512 (inner width of a routed
expert), `S` = 512 (inner width of the shared expert), `L` = layer 0..39, `e` = expert 0..255, `r` = rank 0..7,
`N` = rows (tokens) in one call: 1 in decode, `W` in a window.

## 1. What this part does and where it sits

For every token the block maps one vector `x` (2048 values) to one vector `out` (2048 values): a linear router scores
256 experts, the 8 with the largest probability are evaluated and summed with their renormalised probabilities as
weights, and one shared expert, scaled by a scalar sigmoid gate, is added. Every expert, routed or shared, is the same
bias-free gated MLP 2048 -> 512 -> 2048: `down(silu(gate(x)) * up(x))`. The block keeps no state, has no norm and no
residual of its own and never looks at another token; its routed experts are the only 4-bit (NVFP4) weights of the model.

Where it sits:

- One block per decoder layer: `model.language_model.layers.L.mlp`, L = 0..39, in both kinds of layer (30 with linear
  attention, 10 with full attention) (`M:1533`).
- It is the second half of a layer. The layer's second hyper-connection reads the 4 residual streams and returns
  `mixed_input` (2048 values), the streams themselves and 4 injection weights (`M:1570`, `M:1505-1522`). Then
  `out = mlp(mixed_input)` (`M:1571`), and `out` times each injection weight is added to each stream (`M:1573-1574`).
  The hyper-connection is not part of this file (expected in `01-forward.md`).
- `x` therefore arrives normalised and mixed. The block itself applies no norm.
- Batch and sequence are flattened into rows (`M:737-738`) and restored at the end (`M:746`). Each row is processed alone.
- The four classes are used nowhere else: the block is built once per layer (`M:1533`), and `Qwen4MoeTextMLP` only
  as the shared expert (`M:733`).
- The MTP layer (`mtp.layers.0.mlp.*`) has a block with the same tensor set in unquantised, stacked form (section 3.5).
  How the MTP layer is used is not part of this file.

## 2. Config values

All from `<models>/RadixArk-Qwen4-35B-A3B-NVFP4/config.json`.

| Key | Value | Use |
| --- | --- | --- |
| `text_config.hidden_size` | 2048 | H: width of x, of out, and of every expert's input and output |
| `text_config.num_experts` | 256 | E: routed experts per layer, rows of the router |
| `text_config.num_experts_per_tok` | 8 | K: experts evaluated per token |
| `text_config.moe_intermediate_size` | 512 | F: inner width of a routed expert |
| `text_config.shared_expert_intermediate_size` | 512 | S: inner width of the shared expert |
| `text_config.hidden_act` | `"silu"` | activation of every expert: `silu(z) = z * sigmoid(z) = z / (1 + exp(-z))` |
| `text_config.norm_topk_prob` | absent; the class default `True` applies (`CFG:164`) | the 8 probabilities are divided by their sum |
| `text_config.num_hidden_layers` | 40 | number of blocks |
| `text_config.dtype` | `"bfloat16"` | dtype of the model as stored; the reference arithmetic of every step that names no other |
| `text_config.output_router_logits` | `false` | diagnostics only (`M:1583`); no effect on the output |
| `text_config.router_aux_loss_coef` | 0.001 | training only |
| `quantization_config.config_groups.group_0.targets` | the 40 names `model.language_model.layers.L.mlp.experts` | the routed experts are the only NVFP4 modules of the model |
| `quantization_config.config_groups.group_0.weights` | `{"dynamic": false, "num_bits": 4, "type": "float", "group_size": 16}` | NVFP4 weights, one block scale per 16 values |
| `quantization_config.config_groups.group_0.input_activations` | the same four values | NVFP4 activations with a static, calibrated scale: the `input_scale` tensors |
| `quantization_config.quantized_layers["model.language_model.layers.L.mlp.experts"]` | `{"quant_algo": "NVFP4", "group_size": 16}` | the same statement, per layer |
| `quantization_config.config_groups.group_1` | one target outside this block, `model.language_model.layers.1.ple.ple_embedding.ngram_embedding`: 8-bit float weights and input activations. In `quantized_layers` (41 entries in all) it is the one entry that is not NVFP4: `{"quant_algo": "FP8"}` | not part of this block: the n-gram table of the PLE layer is FP8. No other module is quantised |
| `quantization_config.ignore` | 248 entries, among them `..layers.L.mlp.gate`, `..layers.L.mlp.shared_expert*`, `..layers.L.mlp.shared_expert_gate`, `mtp*` | router, shared expert, its gate and the MTP layer stay BF16 |
| `quantization_config.quant_algo`, `.producer` | `"MIXED_PRECISION"`, `{"name": "modelopt", "version": "0.48.0"}` | |

- The class defaults differ from this model for two keys (`CFG:129-132`: `num_experts_per_tok` 10, `num_experts` 512).
  config.json overrides them; never take sizes from the defaults.
- The config class only checks `0 < K <= E`, `F > 0`, `S > 0` (`CFG:215-223`).
- `text_config.intermediate_size` is absent and not needed: the shared expert gets its width passed in (`M:733`, `M:656`).
- `hf_quant_config.json` repeats `producer`, `quant_algo`, the 41 `quantized_layers` and the ignore list (as
  `exclude_modules`: the same 248 entries in the same order). It has no `config_groups`: that the activations are
  4-bit with a static scale is said only in `config.json` and in the README ("NVFP4 W4A4 ... static per-tensor
  activation scales", `README:93`).

## 3. Tensors

Every matrix is stored row-major as `[out, in]` (the PyTorch linear layout): `y[i] = sum_j W[i][j] * x[j]`.
The first axis is the output, the second the input. No tensor of the block has a bias (`M:657-659`, `M:714`, `M:734`).
Names below are relative to `P = model.language_model.layers.L.mlp.`

### 3.1 Not quantised, per layer

| Name | dtype | shape | bytes | Meaning |
| --- | --- | --- | --- | --- |
| `gate.weight` | BF16 | 256 x 2048 | 1,048,576 | router `Wr`: row e scores expert e |
| `shared_expert.gate_proj.weight` | BF16 | 512 x 2048 | 2,097,152 | shared expert `Wsg`: the branch that gets the SiLU |
| `shared_expert.up_proj.weight` | BF16 | 512 x 2048 | 2,097,152 | shared expert `Wsu`: the linear branch |
| `shared_expert.down_proj.weight` | BF16 | 2048 x 512 | 2,097,152 | shared expert `Wsd`: output projection |
| `shared_expert_gate.weight` | BF16 | 1 x 2048 | 4,096 | `wsg`: the vector whose dot product with x gates the shared expert |

Checked on all 40 layers [N3]: dtype and shape as listed, all values finite, no router row is all zero, no two router
rows of a layer are bitwise equal, router row norms 0.405..4.40, `wsg` norms 0.218..0.708.

### 3.2 Routed experts, per layer and expert (prefix `P experts.e.`, e = 0..255)

| Name | dtype | shape | bytes | Meaning |
| --- | --- | --- | --- | --- |
| `gate_proj.weight` | U8 | 512 x 1024 | 524,288 | 4-bit codes of `Wg[e]`: 512 x 2048 values, two per byte |
| `gate_proj.weight_scale` | F8_E4M3 | 512 x 128 | 65,536 | block scales of `Wg[e]`: one per row and per 16 consecutive inputs |
| `gate_proj.weight_scale_2` | F32 | scalar | 4 | one scale for the whole matrix |
| `gate_proj.input_scale` | F32 | scalar | 4 | activation scale of this product's INPUT, the row x (section 4.4) |
| `up_proj.weight`, `.weight_scale`, `.weight_scale_2`, `.input_scale` | as gate_proj | as gate_proj | as gate_proj | `Wu[e]`; its input is the same x |
| `down_proj.weight` | U8 | 2048 x 256 | 524,288 | 4-bit codes of `Wd[e]`: 2048 x 512 values |
| `down_proj.weight_scale` | F8_E4M3 | 2048 x 32 | 65,536 | block scales of `Wd[e]`: one per row and per 16 consecutive inputs |
| `down_proj.weight_scale_2` | F32 | scalar | 4 | one scale for the whole matrix |
| `down_proj.input_scale` | F32 | scalar | 4 | activation scale of this product's INPUT, the vector h (section 4.4) |

Sizes: one expert = 3 x 524,288 code bytes + 3 x 65,536 scale bytes = 1,769,472 B, plus 6 scalars (24 B).
One layer = 452,984,832 B (432 MiB). All 40 layers = 18,119,393,280 B (16.875 GiB) plus 245,760 B of scalars.
The whole block, all layers, with router, shared expert and gate: 18,413,404,160 B (17.15 GiB of the checkpoint's 43.64).

The number formats (code table, nibble order, E4M3) are specified in `05-nvfp4.md`. For this file only the decoded
matrix matters. With `b = j div 16` the block of input j:

```
W[i][j] = weight_scale_2 * E4M3(weight_scale[i][b]) * E2M1(code[i][j])
```

The blocks run along the INPUT axis: 128 blocks of 16 inputs for gate and up, 32 blocks for down.

Checked on all 10,240 experts [N2]:

- `gate_proj.weight_scale_2 == up_proj.weight_scale_2`, bitwise, for every expert. The value differs from expert to
  expert (148 distinct values among the 256 experts of layer 0). The producer quantises gate and up as one matrix so
  that a runtime can fuse them (`MO/export/moe_utils.py:449-473`). Called `c_gu[L][e]` below; range 4.63e-5..1.00e-3.
- `down_proj.weight_scale_2` is per expert: `c_d[L][e]`; range 4.52e-5..6.77e-4.
- `gate_proj.input_scale == up_proj.input_scale`, bitwise, and the value is the same for all 256 experts of a layer:
  one number per layer, `s_x[L]`.
- `down_proj.input_scale` is the same for all 256 experts of a layer: one number per layer, `s_h[L]`.
- All scalars are finite and positive.

Checked on four experts [N4]: no block scale is zero or the NaN byte 0x7F; the largest |W| of gate and up together is
`2688 * c_gu` in three of the four (0.857 of it in the fourth) and the largest |W| of down is `2688 * c_d` in all four
(`2688 = 6 * 448`); the decoded matrices have an rms of 0.026..0.029, like the BF16 shared expert of the same layers
(0.017..0.025) and the BF16 experts of the MTP layer (0.030..0.031). So both scales multiply, as the formula says.

Checked on all 30,720 matrices in the verification pass:

- No block-scale byte is 0x00 or the NaN byte 0x7F, and none has the sign bit set. The bytes span 0x01..0x7E
  (2^-9 .. 448); 498 of the 2,013,265,920 are E4M3 subnormals (0x01..0x07), so a decoder has to handle subnormal scales.
- The largest block scale of a matrix is 448 in 23,406 matrices and 96..416 in the others, and in the six matrices
  looked at only 56% to 62% of the blocks contain a code of magnitude 6. The producer searches the block scales
  instead of taking each block's maximum (`MO/quantization/model_calib.py:1334-1343`, `:1367-1368`), so "every block
  has a 6" is not a property a test may rely on.
- Every `weight_scale_2` equals `fl32(a * fl32(1 / 2688))` for a number `a` that BF16 represents (`fl32` = rounded to
  float32). That fits `a` = the largest magnitude of the original BF16 matrix, gate and up taken together.

### 3.3 Mapping to the PyTorch parameters

The PyTorch class holds two stacked parameters (`M:676-677`):

```
experts.gate_up_proj   [E, 2F, H] = [256, 1024, 2048]
experts.down_proj      [E, H, F]  = [256, 2048, 512]
```

Its forward computes the 2F outputs of `gate_up_proj[e]`, cuts them into two halves along the output axis and applies
the activation to the FIRST half (`M:698-699`; the shared helper does the same, `TI:714-725`; `chunk` returns equal
consecutive parts, the first one first, `PT/_torch_docs.py:1947-1987`). So rows 0..511 are the gate projection and
rows 512..1023 the up projection:

```
gate_up_proj[e][i][j]        = Wg[e][i][j]    from experts.e.gate_proj    i = 0..511,  j = 0..2047
gate_up_proj[e][512 + i][j]  = Wu[e][i][j]    from experts.e.up_proj      i = 0..511,  j = 0..2047
down_proj[e][i][j]           = Wd[e][i][j]    from experts.e.down_proj    i = 0..2047, j = 0..511
```

Three independent confirmations:

- transformers' loading rule for checkpoints with one tensor per expert stacks the experts along axis 0 in numeric
  order and joins gate, then up, along axis 1 (`TC:1540-1554`, reached through `TC:119` and `TC:2599-2624`;
  `TL:187-219`, `TL:259-292`, `TL:1498`).
- The producer's exporter cuts the first F rows of each expert's fused matrix as `gate_proj` and the rest as
  `up_proj` (`MO/export/moe_utils.py:502-505`).
- Basalt's converter reads a stacked tensor as gate rows, then up rows (`B/tools/convert/checkpoint.py:360`).

The mapping holds for decoded values. Stock transformers cannot put this checkpoint's U8 codes into the BF16
parameters; a loader has to decode them or, like the engine, compute with the codes.

### 3.4 The two activation scales of each layer

`s_x[L]` = `P experts.0.gate_proj.input_scale` (any expert, gate or up). `s_h[L]` = `P experts.0.down_proj.input_scale`
(any expert). `2688 * s` is the largest magnitude a 4-bit activation with scale s can represent; it is the calibrated
maximum `amax` of that activation (`input_scale = amax / (6 * 448)`, `MO/quantization/qtensor/nvfp4_tensor.py:232-249`).

The `amax` columns are exact. Each is a number that BF16 represents, and the stored scale is
`fl32(amax * fl32(1 / 2688))` in all 80 cases (the plain float32 division `fl32(amax / 2688)` gives the stored value
in only 62 of them). `2688 * s` is therefore `amax` only up to float32 rounding: within 6.5e-8 of it (relative), and
exactly equal in 6 of the 80 cases. The `s` columns have 9 significant digits, which identify the float32. [N6]

| L | s_x | amax of x | s_h | amax of h |
| --- | --- | --- | --- | --- |
| 0 | 0.00163922994 | 4.40625 | 0.00748697948 | 20.125 |
| 1 | 0.00177873892 | 4.78125 | 0.00692894356 | 18.625 |
| 2 | 0.0028948104 | 7.78125 | 0.00476655504 | 12.8125 |
| 3 | 0.001953125 | 5.25 | 0.00446428591 | 12 |
| 4 | 0.00210425979 | 5.65625 | 0.00655691978 | 17.625 |
| 5 | 0.00176711311 | 4.75 | 0.00730096735 | 19.625 |
| 6 | 0.00262741814 | 7.0625 | 0.0124627976 | 33.5 |
| 7 | 0.00341796875 | 9.1875 | 0.0117652528 | 31.625 |
| 8 | 0.00199962803 | 5.375 | 0.00534784235 | 14.375 |
| 9 | 0.00189499627 | 5.09375 | 0.00439453125 | 11.8125 |
| 10 | 0.00284830737 | 7.65625 | 0.0049060639 | 13.1875 |
| 11 | 0.00204613106 | 5.5 | 0.0168340784 | 45.25 |
| 12 | 0.00177873892 | 4.78125 | 0.0101841521 | 27.375 |
| 13 | 0.00183686754 | 4.9375 | 0.00860305037 | 23.125 |
| 14 | 0.00296456483 | 7.96875 | 0.0128348218 | 34.5 |
| 15 | 0.00232514879 | 6.25 | 0.0113467267 | 30.5 |
| 16 | 0.00267392118 | 7.1875 | 0.00511532743 | 13.75 |
| 17 | 0.00362723228 | 9.75 | 0.00892857183 | 24 |
| 18 | 0.00206938246 | 5.5625 | 0.00897507463 | 24.125 |
| 19 | 0.0029296875 | 7.875 | 0.00948660728 | 25.5 |
| 20 | 0.00348772318 | 9.375 | 0.0109281996 | 29.375 |
| 21 | 0.00376674114 | 10.125 | 0.00692894356 | 18.625 |
| 22 | 0.00555710588 | 14.9375 | 0.0267857146 | 72 |
| 23 | 0.00465029757 | 12.5 | 0.0201822929 | 54.25 |
| 24 | 0.00372023811 | 10 | 0.0178571437 | 48 |
| 25 | 0.00541759701 | 14.5625 | 0.0173921138 | 46.75 |
| 26 | 0.00702194963 | 18.875 | 0.0336681567 | 90.5 |
| 27 | 0.00688244076 | 18.5 | 0.0173921138 | 46.75 |
| 28 | 0.00546409981 | 14.6875 | 0.0183221735 | 49.25 |
| 29 | 0.00530133955 | 14.25 | 0.020833334 | 56 |
| 30 | 0.00655691978 | 17.625 | 0.0299479179 | 80.5 |
| 31 | 0.00725446455 | 19.5 | 0.0299479179 | 80.5 |
| 32 | 0.00697544636 | 18.75 | 0.0762648806 | 205 |
| 33 | 0.00576636894 | 15.5 | 0.0319940485 | 86 |
| 34 | 0.00537109375 | 14.4375 | 0.0355282761 | 95.5 |
| 35 | 0.00441778265 | 11.875 | 0.03515625 | 94.5 |
| 36 | 0.00576636894 | 15.5 | 0.0385044664 | 103.5 |
| 37 | 0.00511532743 | 13.75 | 0.0383184515 | 103 |
| 38 | 0.00474330364 | 12.75 | 0.0505952388 | 136 |
| 39 | 0.00809151772 | 21.75 | 0.0773809552 | 208 |

### 3.5 The MTP layer's tensors, for comparison

| Name | dtype | shape | bytes |
| --- | --- | --- | --- |
| `mtp.layers.0.mlp.experts.gate_up_proj` | BF16 | 256 x 1024 x 2048 | 1,073,741,824 |
| `mtp.layers.0.mlp.experts.down_proj` | BF16 | 256 x 2048 x 512 | 536,870,912 |
| `mtp.layers.0.mlp.gate.weight` | BF16 | 256 x 2048 | 1,048,576 |
| `mtp.layers.0.mlp.shared_expert.gate_proj.weight`, `.up_proj.weight` | BF16 | 512 x 2048 | 2,097,152 each |
| `mtp.layers.0.mlp.shared_expert.down_proj.weight` | BF16 | 2048 x 512 | 2,097,152 |
| `mtp.layers.0.mlp.shared_expert_gate.weight` | BF16 | 1 x 2048 | 4,096 |

These are exactly the stacked shapes `[E, 2F, H]` and `[E, H, F]` of section 3.3: the MTP layer stores its experts the
way the PyTorch class holds them, unquantised (`mtp*` is in the ignore list). The main model class skips these tensors
when it loads (`M:1002`, `M:2491`). The MTP model builds each of its layers around one decoder layer of the SAME class
as the main model's last layer, under the name `mtp_block` (`TM:448`, `TM:349`, `TM:470-474`), and its loading rules
move `mtp.layers.0.mlp.*` to `layers.0.mtp_block.mlp.*` (`TC:2626-2628`, `TC:2655-2658`). That layer's config is a
copy of the text config in which only index-specific fields are replaced (layer types, number of layers, PLE layer
ids; `TG:1602-1650`): no MoE key changes. So `mtp.layers.0.mlp` is this file's block with the same E, K, F and S, and
rows 0..511 of `gate_up_proj[e]` are the gate projection there too.

## 4. The math

One row `x` (2048 values) is described; rows are independent of each other. "Reference dtype" is what the PyTorch
code computes in when the model is loaded as stored (BF16); section 4.5 lists what that rounds.

### 4.1 Steps

| Step | Formula | Result | Reference dtype | Source |
| --- | --- | --- | --- | --- |
| 1 | `l[e] = sum_j Wr[e][j] * x[j]`, e = 0..255 | [256] | BF16 | `M:717-718` |
| 2 | `p[e] = exp(l[e]) / sum_e' exp(l[e'])`, the sum over ALL 256 experts | [256] | float32; the logits are converted to float32 first | `M:719` |
| 3 | `idx[0..7]` = the 8 experts with the largest `p`, in descending order of `p`; `v[r] = p[idx[r]]` | [8] integers, [8] | float32 | `M:720` |
| 4 | `w[r] = v[r] / (v[0] + v[1] + ... + v[7])` | [8] | float32 | `M:721-722` |
| 5 | `w[r]` is converted to the model dtype | [8] | BF16 | `M:723` |
| 6a | for r = 0..7 with `e = idx[r]`: `g_r[i] = sum_j Wg[e][i][j] * xq[j]` and `u_r[i] = sum_j Wu[e][i][j] * xq[j]`, i = 0..511 | [8, 512] each | BF16 | `M:697-698` |
| 6b | `h_r[i] = silu(g_r[i]) * u_r[i]` | [8, 512] | BF16 | `M:699` |
| 6c | `y_r[c] = sum_i Wd[e][c][i] * hq_r[i]`, c = 0..2047 | [8, 2048] | BF16 | `M:700` |
| 6d | `y_r[c] = w[r] * y_r[c]` | [8, 2048] | BF16 | `M:701` |
| 7 | `R[c] = y_0[c] + y_1[c] + ... + y_7[c]` | [2048] | BF16; order of the additions in 4.5 | `M:686`, `M:702` |
| 8a | `gs[i] = sum_j Wsg[i][j] * x[j]` and `us[i] = sum_j Wsu[i][j] * x[j]`, i = 0..511 | [512] each | BF16 | `M:739`, `M:663` |
| 8b | `hs[i] = silu(gs[i]) * us[i]` | [512] | BF16 | `M:663` |
| 8c | `s[c] = sum_i Wsd[c][i] * hs[i]`, c = 0..2047 | [2048] | BF16 | `M:663` |
| 9 | `z = sum_j wsg[j] * x[j]`; `a = 1 / (1 + exp(-z))` | scalar | BF16 | `M:734`, `M:743` |
| 10 | `out[c] = R[c] + a * s[c]` | [2048] | BF16 | `M:743`, `M:745` |

- `xq` and `hq_r`: in the PyTorch class they are `x` and `h_r` themselves. In the checkpoint as it was produced they
  are the 4-bit rounded activations `Qx(x)` and `Qh(h_r)` of section 4.4.
- `silu(z) = z * sigmoid(z) = z / (1 + exp(-z))` (`M:660`, `M:678`, `CFG:114`; transformers maps `"silu"` to the plain
  SiLU, `activations.py:103`, `:343` of the same commit).
- Constants and epsilons: none. The block has no bias, no norm, no clamp, no dropout, no residual, and step 4 divides
  without an epsilon.
- Router, routed experts, shared expert and shared gate all read the same `x`. The order of evaluation is free; the
  code runs the shared expert, the router, the routed experts, then the gate (`M:739-743`).
- The router returns `(l, w, idx)` (`M:725`); `l` is kept only for diagnostics (`M:1583`).

### 4.2 Easy to get wrong

- The SiLU is on the GATE branch: `silu(gate) * up`, never `gate * silu(up)`. In the stacked tensor the gate rows are
  the first half (section 3.3).
- The softmax runs over all 256 logits. The 8 selected probabilities are then divided by their own sum.
- `w[r]` multiplies the expert's OUTPUT (after the down projection), not its input.
- The shared expert is outside the renormalisation: the 8 weights sum to 1 and `a * s` comes on top.
- The shared gate `a` is ONE scalar per token: a dot product of `x` with a 2048-vector, then a sigmoid. It is not per
  dimension and not per expert. It multiplies the shared expert's output.
- The value 256 that the reference loop treats as "skip" (`M:688`, `M:694`) is a marker of expert-parallel execution:
  there an index of `num_experts` or more is a placeholder slot whose routing weight is zero (`TI:172-177`,
  `TI:507-509`).
  The router never produces it.
- `num_experts_per_tok` and `num_experts` come from config.json (8, 256), not from the class defaults (10, 512).

### 4.3 Where the quantised weights enter

`Wg[e]`, `Wu[e]`, `Wd[e]` in steps 6a and 6c are the decoded NVFP4 matrices of section 3.2. The per-matrix scale is a
scalar, so it can be applied to the finished sums. With `CW` the decoded 4-bit codes, `SW` the decoded block scales
and `b` the block of 16 consecutive inputs:

```
g_r[i] = c_gu[e] * G[i]      G[i] = sum_b SWg[e][i][b] * sum_{j in b} CWg[e][i][j] * xq[j]      b = 0..127
u_r[i] = c_gu[e] * U[i]      U[i] = sum_b SWu[e][i][b] * sum_{j in b} CWu[e][i][j] * xq[j]      b = 0..127
y_r[c] = c_d[e]  * Y[c]      Y[c] = sum_b SWd[e][c][b] * sum_{i in b} CWd[e][c][i] * hq_r[i]    b = 0..31
```

- Gate and up have the same scale `c_gu[e]` [N2], so one product over the fused 1024 x 2048 matrix needs one scalar.
- The block sums are over the same 16 inputs for every row of a matrix: block b is inputs 16 b .. 16 b + 15.
- The SiLU is not homogeneous: `c_gu` must be applied to `G` before the SiLU. `h = silu(c_gu * G) * (c_gu * U)`.
- Moving `c_d` (or `w[r]`) into an earlier factor is exact in real numbers but changes the magnitude of the
  intermediate. Strata folded the down scale into the up branch, which put h near 1e-5 and raised one expert's error
  from 1.1% to 2-12% with its 8-bit and FP16 intermediates (`S/docs/NVFP4.md:74-83`). Any fold has to be checked
  against the range of the format that holds the intermediate.
- Router, shared expert and shared gate are BF16 matrices; nothing is decoded for them.

### 4.4 Where the quantised activations enter (`input_scale`)

The checkpoint was produced as W4A4: 4-bit weights and 4-bit activations. The producer wraps the two products of every
routed expert and puts one activation quantiser in front of each; the quantiser is shared by all experts of the layer
(`MO/quantization/plugins/huggingface.py:785-787`, `:1016-1037`; `MO/export/moe_utils.py:448-451`):

```
xq   = Qx(x)   = Q(x;   s_x[L])    in front of the gate/up product     x: the block's input row, 2048 values, 128 blocks
hq_r = Qh(h_r) = Q(h_r; s_h[L])    in front of the down product        h_r: step 6b of that (token, expert), 512 values, 32 blocks
```

Which `input_scale` belongs to which tensor:

- `experts.e.gate_proj.input_scale` = `experts.e.up_proj.input_scale` = `s_x[L]`: the scale of `x`.
- `experts.e.down_proj.input_scale` = `s_h[L]`: the scale of `h`.
- Both are the same for every expert of a layer [N2]. Two numbers per layer (section 3.4).

`Q(a; s)`, for each block B of 16 consecutive elements of the vector `a` (elements 16b..16b+15, the same grid as the
weight blocks along the input axis):

```
m       = max of |a[j]| over the block
k       = E4M3round( min( m / (6 * s), 448 ) )                    one of the E4M3 values 0..448
Q(a)[j] = sign(a[j]) * E2M1round( |a[j]| / (k * s) ) * k * s      all zero when k = 0
```

computed in float32, with the result converted back to the input's dtype
(`MO/kernels/quantization/common/nvfp4_quant.py:32-171`, `MO/kernels/quantization/gemm/fp4_kernel_hopper.py:96-142`,
`MO/quantization/tensor_quant.py:172-206`). `E4M3round` goes to the nearest E4M3 value, ties to the even code.
`E2M1round` goes to the nearest of 0, 0.5, 1, 1.5, 2, 3, 4, 6, ties to the even code: 0.25 -> 0, 0.75 -> 1,
1.25 -> 1, 1.75 -> 2, 2.5 -> 2, 3.5 -> 4, 5 -> 4, anything above 5 -> 6. The formats themselves are specified in
`05-nvfp4.md`. So the static, calibrated number `s` is only the UNIT of the block scales; the block scale `k` itself
is computed from the data of each block at run time.

The producer's kernel evaluates the three lines in this order, every operation rounded to float32 (`fl`):

```
d    = fl(6 * s)        t = min(fl(m / d), 448)        k = E4M3round(t)        q = fl(k * s)
code = E2M1round( fl(|a[j]| * fl(1 / q)) )          Q(a)[j] = sign(a[j]) * fl(code * q)       all zero when q = 0
```

The release tag 0.48.0 divides, `|a[j]| / q`, where commit `56e8d564` multiplies by the rounded reciprocal; the
commit's own comment says that the kernel compiler's float32 division is approximate and can pick another code at a
rounding boundary (`MO/kernels/quantization/common/nvfp4_quant.py:36-39`). On the 73,728 values tried in the
verification pass (`x` and `h` of the check row and of five Gaussian rows, layers 0 and 20) the reciprocal order, a
correctly rounded division and the three formula lines evaluated in float64 gave the same code for every value. A
value that lies on a rounding boundary can still fall differently. SGLang's FP4 back ends use a third arithmetic,
with approximate reciprocals; `05-nvfp4.md`, section 4.4, describes it and decides every rounding detail.

What follows:

- A block whose largest magnitude exceeds `2688 * s` (the `amax` of section 3.4) gets `k = 448`, and every value of
  it above `5 * 448 * s` becomes `2688 * s`: the block saturates. A block with `m / (6 s) <= 2^-10` gets `k = 0` and
  becomes zero (2^-10 is half of the smallest positive E4M3 value 2^-9; the tie goes to the even code 0x00).
- `Qx(x)` does not depend on the expert: it is computed once per token and layer and serves all 8 experts.
  `Qh(h_r)` is per (token, expert).
- With both sides in the 4-bit format the products of section 4.3 become sums of code times code, with `CX`, `CH` the
  activation codes and `KX`, `KH` their block scales:

  ```
  g_r[i] = c_gu[e] * s_x[L] * sum_b SWg[e][i][b] * KX[b]   * sum_{j in b} CWg[e][i][j] * CX[j]
  y_r[c] = c_d[e]  * s_h[L] * sum_b SWd[e][c][b] * KH_r[b] * sum_{i in b} CWd[e][c][i] * CH_r[i]
  ```

  All codes are from +-{0, 0.5, 1, 1.5, 2, 3, 4, 6}; weight blocks and activation blocks coincide. Each inner sum is a
  multiple of 0.25 with a magnitude of at most 16 * 6 * 6 = 576: at most 2,304 quarters, exact in a 16-bit integer
  and in FP32, not guaranteed in FP16 or BF16. A block's term (two E4M3 scales times the inner sum) has at most 4 + 4 + 12 = 20
  significant bits, so it is exact in FP32; only the sum over the blocks rounds. Both factored forms agree with the
  decoded-matrix products to 1e-15 on the check input [N8]. SGLang's FlashInfer back ends fold exactly
  these scalars: one factor `input_scale * weight_scale_2` per product, and `1 / input_scale` as the factor applied
  to the activation before it is rounded (`SG/layers/quantization/modelopt_quant.py:2428-2439`, `:3024-3038`).
- Router, shared expert and shared gate always read the unrounded `x`.
- An engine may leave `Qx` and `Qh` out (16-bit or FP32 activations); then `input_scale` is not used at all. That is
  not the arithmetic the checkpoint was calibrated with. Which of the two is closer to the original model is an open
  question (section 9, question 1); Basalt and Strata both decided against 4-bit activations in decode, and SGLang
  itself runs this checkpoint with 16-bit activations when its back end is Marlin (section 8).
- Size of the effect, synthetic Gaussian rows with real weights of layer 20 [N5]: one gate product with `Qx` differs
  from the same product without it by 9.5% (relative, 2-norm), one down product with `Qh` by 9.2%. Strata measured
  7.2% and 8.4% on real rows of another model in the same format (`S/docs/NVFP4.md:119-123`).
  The block's output `out` with `Qx` and `Qh` differs from `out` without them by 11% to 15% (2-norm; the check row
  and five Gaussian rows, layers 0 and 20, verification pass). The routing is the same in both: the router reads the
  unrounded `x`.

### 4.5 Reference dtypes, rounding and ties

Loaded as stored, every tensor is BF16 (8 significant bits) and every operation returns a BF16 tensor. In order:

1. Step 1: the logits are BF16 numbers. How the product accumulates inside is the backend's business. Logits rounded
   to 8 bits collide: on synthetic Gaussian rows [N5] the 256 logits of a token had only 125..244 distinct values,
   8.1% of the tokens had exactly equal probabilities at ranks 8 and 9, and for 4.1% of the tokens the set of 8 experts
   differed from the set chosen from unrounded logits. The rates are for synthetic input; the mechanism is real.
2. Steps 2 to 4 are float32 because the softmax call asks for it: the input is cast to the requested dtype before
   the operation (`PT/nn/functional.py:2120-2122`). The sum in step 4 is at least 8/256 = 0.03125 (the 8 largest of
   256 numbers that sum to 1), so the division needs no guard.
3. Step 3 is `torch.topk`, which returns the 8 values sorted, largest first (`PT/_torch_docs.py:11272-11286`). For
   exactly equal probabilities the model code defines no order, and neither does PyTorch: its documentation says
   that the indices of tied elements are not guaranteed to be stable and may vary between calls
   (`PT/_torch_docs.py:11288-11290`). The expert taken at rank 8 is whatever the backend's topk returns.
4. Step 5 rounds each weight to BF16: up to 2^-8 = 0.39% relative change per weight. The rounded weights no longer sum
   to 1: 0.9976..1.0022 over 4,000 synthetic rows [N5].
5. Steps 6, 8, 9, 10 return BF16 after every operation.
6. Step 7 depends on which implementation of the experts' loop runs. The class is wrapped by a dispatcher (`M:667`,
   `TI:728-793`). The setting is `config._experts_implementation`. Unset, it becomes "auto" when the model is built
   (`TU:1264-1268`, `TU:1893-1894`), and "auto" picks the batched or the grouped form anew for every call, from an
   estimate of their run times (`TI:573-582`, `TI:659-711`). The class's own loop runs only when "eager" is asked
   for, when the model's source file does not use the dispatcher at all (`TU:1906-1914`, `TU:1674-1683`,
   `TU:1948-1969`; this model's file uses it, `M:667`), or when the experts module is used outside a model
   (`TI:596-608`). So a stock transformers run of this model does NOT execute the loop of `M:686-704` unless it is
   told to.
   - The class's own loop (`M:686-704`): the experts that any row selected are visited in ASCENDING EXPERT INDEX,
     not in rank order. Each visit adds its weighted rows into a BF16 accumulator that starts at zero, rounding after
     every addition.
   - Batched and grouped forms (`TI:156-224`, `TI:465-570`): each `y_r` is multiplied by `w[r]` (a BF16 result), the 8
     products of a token are summed in one reduction, and the sum is rounded to BF16 once. The code's own note says
     that this reduction accumulates in float32 (`TI:127-153`).
   - All three evaluate the same real-valued function and differ in the last bits of BF16.
7. The producer hooks its quantisers into the class's own loop and into the grouped form
   (`MO/quantization/plugins/huggingface.py:792-808`, `:1016-1078`) and, before it calibrates, moves every other
   setting ("auto" and the batched form included) to the grouped form (`:1741-1821`). So at commit `56e8d564` the
   calibration ran on the grouped form unless "eager" was asked for; which of the two it was for this checkpoint is
   not recorded. The release tag 0.48.0 hooks the class's own loop only and forces it
   (`.../src-0.48.0/modelopt/torch/quantization/plugins/huggingface.py:799-801`, `:1407-1431`). Both forms put `Qx`
   and `Qh` at the same two places and round every row by itself, so the choice changes only the rounding of step 7.

Consequences for the engine:

- FP32 arithmetic evaluates the same function more exactly than any BF16 run. There is no bit-exact target.
- For the routed experts of this checkpoint not even the weights have a BF16 form: a decoded weight
  `c * SW * CW` is in general no BF16 number (only 4.5% of the per-matrix scales `c` are BF16 numbers), so a BF16
  PyTorch run would have to round every decoded weight first. The engine computes with the exact decoded values.
- A comparison with a PyTorch run has to allow BF16 rounding noise (2^-8 relative per operation), and it has to expect
  a different 8th expert wherever the 8th and 9th probabilities are closer than that noise.
- The engine must fix what the reference leaves open. The tie rule: Basalt and Strata take the lower expert index
  (section 8). The order of step 7: they sum in rank order, then add the shared term.

### 4.6 Equivalent forms

Exact in real numbers; in floating point they differ from section 4.1 only by rounding.

- Weights from 8 logits. `exp` is increasing, so the 8 largest `p` are the 8 largest `l`, and the common denominator of
  step 2 cancels in step 4: `w[r] = exp(l[idx[r]] - l[idx[0]]) / sum_r' exp(l[idx[r']] - l[idx[0]])`. Eight
  exponentials instead of 256 and no sum over 256. The reference has no clamp between steps 2 and 4, so nothing else
  depends on the full softmax. (Strata keeps the long form only so that llama.cpp's clamp lands in the same place,
  `S/engine/src/kernels/cuda/router_top10.cu:15-17`.)
- The shared gate as a 257th router row: steps 1 and 9 are 257 dot products with the same `x`
  (Basalt, `B/include/basalt/kernels/moe_ffn.hpp:27-29`).
- Per-matrix scales after the sums (section 4.3).
- The shared expert has the shape of a routed expert (S = F = 512). It can be evaluated as a ninth expert with weight
  `a`, outside the renormalisation. Only its weight format differs (BF16), and it never gets `Qx` or `Qh`. SGLang has
  such a fusion as an option (`SG/models/qwen2_moe.py:155-226`, `:354-386`), but refuses it for a checkpoint like
  this one, whose shared expert stayed BF16 beside FP4 experts (`SG/layers/quantization/modelopt_quant.py:1626-1633`).
- Steps 6d, 7 and 10 as one pass: `out[c] = sum_r w[r] * y_r[c] + a * s[c]`.
- Not equivalent when `Qh` is used: scaling `h_r` by `w[r]` before the down product. `Q` is not homogeneous
  (static unit `s`, saturation, rounded block scales).

One row, FP32, in the form the engine would compute it:

```
l      = Wr x                               [256]
z      = wsg . x                            scalar
idx    = the 8 largest of l, descending; equal values: lower index first
t[r]   = exp(l[idx[r]] - l[idx[0]])         r = 0..7
w[r]   = t[r] / (t[0] + ... + t[7])
xq     = x                 or  Q(x; s_x[L])
for r = 0..7, e = idx[r]:
    G, U = block sums of Wg[e], Wu[e] against xq          [512], [512]
    h    = silu(c_gu[e] * G) * (c_gu[e] * U)              [512]
    hq   = h               or  Q(h; s_h[L])
    y[r] = c_d[e] * (block sums of Wd[e] against hq)      [2048]
hs     = silu(Wsg x) * (Wsu x)              [512]
s      = Wsd hs                             [2048]
a      = 1 / (1 + exp(-z))
out    = w[0] y[0] + ... + w[7] y[7] + a s  [2048]
```

### 4.7 Check values

Computed in float64 by this file's own numpy implementation of sections 4.1 to 4.4 with the real weights [N7]. They
are NOT from PyTorch (none on this machine). They catch a transposed matrix, swapped gate and up, a misplaced scale, a
wrong routing order and a wrong nibble order. The weights were decoded as the producer decodes them: even input in the
low nibble, code bit 3 the sign, code values 0, 0.5, 1, 1.5, 2, 3, 4, 6
(`MO/quantization/qtensor/nvfp4_tensor.py:27-28`, `:262-277`, `:385-387`, `:399-447`). Basalt's converter, which reads
the same per-expert tensors, uses the same code table, nibble order and product of the two scales
(`B/tools/convert/checkpoint.py:52`, `:116-118`, `:1108-1115`).

Input row for layer L, exact in every float format (multiples of 1/64 in [-2, 2]):

```
v(j) = (j * 2654435761 + L * 40503 + 12345) mod 2^32
x[j] = (((v(j) div 65536) mod 257) - 128) / 64            j = 0..2047
```

| Quantity | Layer 0 | Layer 20 |
| --- | --- | --- |
| `x[0..3]` | -2, 0.40625, -1.203125, 1.203125 | -1.8125, 0.609375, -1.015625, 1.390625 |
| sum of `x`; sum of `x^2` | 9.5; 2751.2905 | 7.46875; 2754.6787 |
| `l[0]`, `l[1]`, `l[2]` | -0.615571, 0.428509, -1.31715 | -1.59836, -1.55819, -1.035 |
| largest logit | 4.026534 at expert 26 | 1.324066 at expert 246 |
| `idx`, rank order | 26, 199, 126, 40, 208, 110, 139, 108 | 246, 239, 224, 3, 21, 83, 184, 48 |
| `v` (step 3) | 0.0558753, 0.040286, 0.0395599, 0.0323583, 0.0269172, 0.0238288, 0.0215411, 0.0200083 | 0.0350754, 0.0287381, 0.0272159, 0.0168766, 0.0155968, 0.0136835, 0.0123399, 0.0109807 |
| sum of `v`; the 9th probability | 0.260375; 0.016938 | 0.160507; 0.0104205 |
| `w` (step 4) | 0.214596, 0.154723, 0.151934, 0.124276, 0.103379, 0.0915172, 0.0827312, 0.0768443 | 0.218529, 0.179046, 0.169562, 0.105146, 0.0971724, 0.0852521, 0.0768806, 0.0684126 |
| rank 0, no activation rounding: `g[0]`, `u[0]`, `h[0]`, `y[0]` before step 6d, 2-norm of that `y` | 1.00461, -0.345036, -0.253717, 1.86393, 53.7268 | -0.845665, 0.715219, -0.181658, -0.313374, 36.224 |
| shared expert: 2-norm of `s`, `s[0]`, `z`, `a` | 11.7885, -0.0149966, -0.159776, 0.460141 | 17.9488, -0.408111, -0.483963, 0.381317 |
| no activation rounding: 2-norm of `R`, `R[0]` | 19.1954, -0.0191754 | 13.6654, -0.0172944 |
| no activation rounding: 2-norm of `out`, `out[0]`, `out[1]`, `out[2047]`, sum of `out` | 20.0925, -0.0260759, -0.444388, 0.241799, 14.0029 | 15.0429, -0.172914, -0.0371918, 0.529649, -11.8959 |
| with `Qx` and `Qh`: 2-norm of `R`, `R[0]` | 19.8674, -0.0674933 | 14.0876, -0.0136348 |
| with `Qx` and `Qh`: 2-norm of `out`, `out[0]`, `out[1]`, `out[2047]`, sum of `out` | 20.7458, -0.0743939, -0.543563, 0.236008, 12.9037 | 15.4304, -0.169255, -0.0659592, 0.49622, -12.5088 |
| no activation rounding: largest abs of `h` over the 8 experts; limit `2688 s_h`; blocks of `h` above the limit | 23.4747; 20.125; 1 (rank 5, block 19) | 13.854; 29.375; 0 |
| with `Qx` (`h` computed from `Qx(x)`): largest abs of `h` over the 8 experts; blocks of `h` above the limit, which `Qh` saturates | 24.7471; 2 (rank 3, block 23, largest value 20.132; rank 5, block 19) | 13.5776; 0 |

- Without activation rounding a float32 implementation should agree to about 1e-6 of the typical element size
  `|out| / sqrt(2048)` (0.44 for layer 0, 0.33 for layer 20). Measured in the verification pass with the FP32 form of
  section 4.6 in float32 arithmetic: the same 8 experts in the same order, and a largest difference of one element of
  3.5e-7 (layer 0) and 2.4e-7 (layer 20). A small element such as `out[1]` of layer 20 then agrees to 5 or 6 digits.
- With `Qx` and `Qh` a single code can fall the other way at a rounding boundary when the arithmetic is float32
  instead of float64, and that moves the elements it feeds by far more than 1e-6. In the same float32 run no code
  fell differently on these two rows (largest difference 3.6e-7 and 2.3e-7). If `05-nvfp4.md` defines a rounding
  detail differently from section 4.4, that file decides and the `Qx`/`Qh` rows have to be recomputed.
- Layer 0 was chosen because with `Qx` two blocks of `h` exceed the limit and saturate: it tests the clamp at 448.
  One of the two exceeds the limit by 0.03% only (20.132 against 20.125).
- Every value of the table was reproduced in the verification pass by a second implementation, transcribed from the
  PyTorch source and from the producer's decode and kernel. One printed digit depends on the decode: `R[0]` of
  layer 20 is -0.0172944 with the weights decoded in float64 and -0.0172945 when the two weight scales are
  multiplied in float32 first, as the producer does.

## 5. Decode form

State kept between tokens: none. 0 bytes, no update formula. The block is a pure function of the current token's row
at this layer. Nothing computed for a token before t is read at token t, and nothing is written for later tokens.

What token t needs at layer L:

- its row `x` (2048 values) from the layer's second hyper-connection;
- the layer's router, shared expert and gate vector: 7,344,128 B, the same for every token;
- 8 of the layer's 256 experts: 8 x 1,769,472 B. Which 8 is known only after step 3 ran on this row, that is after the
  layer's mixer and hyper-connection are finished. So all 256 experts of every layer have to be reachable at any
  time: 432 MiB a layer, 16.875 GiB in all.

One-token shape of the steps: steps 1 and 9 are 257 dot products of length 2048 with the same `x`. Step 6a is, per
expert, a 1024 x 2048 matrix times the same vector (8 matrices, one vector). Step 6c is, per expert, a 2048 x 512 matrix
times that expert's own `h`. Step 8 has the shape of one more expert, with BF16 weights.

Scratch per token and layer; none of it outlives the layer (FP32 unless said):

| What | Values | Bytes |
| --- | --- | --- |
| `x` | 2048 | 8,192 |
| `l` and `z` | 257 | 1,028 |
| `idx`, `w` | 8 + 8 | 64 |
| `G`, `U` of the 8 experts | 8 x 1024 | 32,768 |
| `h` of the 8 experts | 8 x 512 | 16,384 |
| `y` of the 8 experts | 8 x 2048 | 65,536 |
| shared expert: `gs`, `us`, `hs`, `s` | 512 + 512 + 512 + 2048 | 14,336 |
| `out` | 2048 | 8,192 |
| only with `Qx`: codes and block scales of `x` | 2048 codes, 128 scales | 1,024 + 128 |
| only with `Qh`: codes and block scales of the 8 `h` | 8 x (512 codes, 32 scales) | 8 x (256 + 32) |

Caches an engine adds (decoded experts, where an expert lives) are not model state: dropping them changes no result.

## 6. Window form

W consecutive rows of one sequence go through the layer in one pass. The numbers below are given for W up to 16, the
planning figure that all files of this spec use. It is not a constant of this block: nothing here depends on it.

Independent per token: every step. Step 1 to 10 of row t read only row t's `x`. Nothing in this block chains from
token to token; the chain between the rows of a window is in the mixers that produce `x`.

To undo when only the first k of the W rows are kept: nothing. The block wrote no state. The results of rows
k..W-1 are dropped.

Shape of the work for W rows:

| Steps | Work | Weights read |
| --- | --- | --- |
| 1, 9 | W rows against the same 257 x 2048 matrix | once per window: 1,052,672 B |
| 2 to 5 | per row | none |
| 8 | W rows against the shared expert's three matrices | once per window: 6,291,456 B |
| 6 | 8 W (token, rank) pairs, grouped by expert | once per DISTINCT expert: 1,769,472 B each |
| 7, 10 | per row | none |

Distinct experts D that W rows touch in one layer:

- The window has 8 W (token, rank) pairs: 128 at W = 16.
- `8 <= D <= min(256, 8 W)`. At most 8, 16, 32, 64, 128 for W = 1, 2, 4, 8, 16. Never all 256 within W <= 16.
- A row never selects an expert twice, so an expert's group holds at most W pairs, at most one per row.
- If routing were uniform and independent between rows, the mean would be `256 * (1 - (1 - 8/256)^W)`: 15.8, 30.5, 57.4
  and 102.0 for W = 2, 4, 8, 16. transformers and Basalt use the same estimate (`TI:700`,
  `B/docs/architecture/batching.md:256-259`). Basalt's text adds that draft rows of one conversation overlap more than
  rows of different conversations. The real number for this model was not measured here (section 9, question 3).
  16 synthetic Gaussian rows touched 88 experts of layer 20 [N5]; that says nothing about real rows.

What rows that pick the same expert e can share:

- The expert's bytes: codes and block scales of `Wg[e]`, `Wu[e]`, `Wd[e]` are read and decoded once per window and
  layer, however many rows chose e. The three products become `[n, 2048]` against 1024 x 2048 and `[n, 512]` against
  2048 x 512, with n the size of the group.
- Its two scalars `c_gu[e]`, `c_d[e]`.

What they cannot share: their `x` rows, their `h` rows, `Qh(h)`, their weights `w[t][r]`, their outputs.

What one row shares across its own 8 experts: `x`, and `Qx(x)` if used (section 4.4).

What all rows share: router, shared expert, gate vector, and the two numbers `s_x[L]`, `s_h[L]`.

Requirement for speculative verification: a row's result must not depend on W, on its place in the window or on which
other rows are in its expert's group. Otherwise the hidden state of an accepted token would depend on how many drafts
were verified beside it. The math allows it, since everything is per row; the kernel has to keep each row's
order of summation fixed. Basalt states this property for its expert kernels
(`B/include/basalt/kernels/moe_ffn.hpp:45-46`, `B/src/kernels/cuda/expert_tile.cuh:15-16`). With `Qx` and `Qh` the block
scales are per row and per block already; an activation scale must never be shared between rows.

## 7. Cost per decoded token

One token alone (W = 1), weights as stored in the checkpoint:

| Part | Weight bytes per layer | Multiply-adds per layer |
| --- | --- | --- |
| Router, step 1 | 1,048,576 | 524,288 |
| Shared gate, step 9 | 4,096 | 2,048 |
| Shared expert, step 8 (gate, up, down) | 6,291,456 | 3,145,728 |
| One routed expert, step 6 (gate, up, down) | 1,769,472 + 24 | 3,145,728 |
| 8 routed experts | 14,155,776 + 192 | 25,165,824 |
| Layer | 21,499,904 + 192 | 28,837,888 |
| 40 layers | 859,996,160 + 7,680 (0.801 GiB) | 1,153,515,520 |

- Split of the 40-layer bytes: routed experts 566,231,040 B (0.527 GiB), shared expert 251,658,240 B (0.234 GiB),
  router 41,943,040 B (0.039 GiB), gate vectors 163,840 B. The first two are the "routed experts 0.53" and "shared
  expert 0.24" of `AGENTS.md`.
- State: 0 bytes read, 0 bytes written.
- Other operations per token and layer: 256 exponentials (8 with the short form of section 4.6), 9 x 512 SiLU and
  as many multiplications, 1 sigmoid, 9 x 2048 multiply-adds for steps 6d, 7 and 10.
  With `Qx` and `Qh`: 2048 + 8 x 512 values to round, 128 + 8 x 32 block maxima.
- At the measured 272 GB/s the bytes alone take 2.08 ms (routed experts) + 0.93 ms (shared expert) + 0.15 ms (router
  and gate) = 3.16 ms per token when each token reads everything once.

A window of W rows: the multiply-adds are W times the table. The bytes are not:

```
bytes per layer = 7,344,128 + D * 1,769,472          D = distinct experts of the layer, 8 <= D <= min(256, 8 W)
```

Router, shared expert and gate vector cost 293,765,120 B (0.274 GiB) per window over the 40 layers, whatever W is.
In the worst case (D = 8 W) each further row adds 566,231,040 B.

## 8. Differences seen in llama.cpp, Basalt, Strata and the checkpoint's own tools

Each item says what it is: an optimisation worth knowing, a precision choice, a harmless difference, an approximation,
or a possible misreading. Where sources disagree with the PyTorch code, the PyTorch code decides.

### llama.cpp

Its Qwen4 layer (`LQ:1231-1285`) calls the generic MoE builder (`LG:2409-2829`) with softmax gating, weight
normalisation on and SiLU.

1. Same order as PyTorch: logits (`LG:2441`), softmax over all experts (`LG:2456`), top-k of the probabilities
   (`LG:2522`), gather (`LG:2533`), division by their sum (`LG:2553-2567`). Agreement.
2. Before the division the sum is clamped to at least 6.103515625e-5 (2^-14), or an epsilon is added if the model
   file sets `expert_weights_norm_eps` (`LG:2556-2564`). PyTorch has neither. Harmless here: the sum is at least
   0.03125, so the clamp never acts. An epsilon from a model file would change the weights; PyTorch decides: none.
3. A factor `expert_weights_scale` multiplies the weights if it is neither 0 nor 1 (`LG:2572-2575`). The PyTorch code
   has no such factor. Not part of this model.
4. The weights stay FP32; there is no rounding to BF16. Precision choice, more exact than the reference.
5. Gate and up as one merged tensor: one product gives 2F outputs per expert, first half gate, second half up
   (`LG:2615-2629`; created at `LQ:310`). Optimisation: `x` is streamed once for both. Same layout as section 3.3.
6. SwiGLU as one fused operation (`LG:2679-2681`). A per-layer clamp of the SwiGLU exists for other models
   (`LG:2657-2676`); the PyTorch code of this model has none.
7. Down product: for a list of architectures the input `h` is divided by `2^ceil(log2(amax / 1024))` (never less
   than 1; `amax` is the largest magnitude of that `h`), and the result is multiplied back, so that 16-bit activations
   and sums of 32 of them cannot overflow (`LG:1942-1977`, `LG:2742-2756`). A guard for 16-bit intermediates, not
   semantics, and not applied to this model: the list holds four other architectures, and Qwen4 (`qwen4exp`) is not
   among them (`LA:1642-1652`, `LA:50`). The calibration maxima of `h` here are 11.8..208 (section 3.4).
8. For NVFP4 weights the builder asks for BF16 accumulation by default and passes both a weight scale and an input
   scale to the product (`LG:1985-1998`, `LG:1899-1906`). The library defines that input scale as the quantisation
   scale of the input: divide the input by it before quantising, multiply the result by it (`LH:1326-1359`). Its
   CUDA back end never reads it (question 4).
9. Step 7 in FP32 and in rank order: weights applied (`LG:2791`), slots added 0..7 (`LG:2806-2819`). PyTorch's own
   loop adds in ascending expert index in BF16. Rounding-level difference.
10. Shared expert as a plain gated FFN, gate = sigmoid of one dot product per token, multiplied, added
    (`LQ:1259-1278`). Agreement.

### Basalt 0.7.1

1. Router logits from the FP32 `x` against the BF16 router rows with FP32 sums
   (`B/src/models/qwen4exp/decode/layer.cpp:296-315`). Its comment records that routing from an `x` rounded to 16
   bits flipped a selection. Precision choice worth copying: route from the unrounded row.
2. The gate vector is computed as one more row of the router product (`B/include/basalt/kernels/moe_ffn.hpp:27-29`).
   Optimisation.
3. Softmax over all experts in FP32, a NaN probability replaced by the most negative float, top-8 by 8 rounds of
   arg-max where equal values go to the LOWER expert index, ids in descending order of probability, the sum clamped
   to 6.103515625e-5, then the division (`B/src/models/qwen4exp/kernels/native_router.cu:48-98`; `moe_ffn.hpp:31-35`).
   The tie rule is a definite choice where PyTorch has none. The clamp is llama.cpp's and never acts here.
4. Weights stay FP32. Precision choice.
5. Routed experts in decode as W4A16: `x` and `h` rounded to FP16, each weight decoded exactly to FP16 (code times
   block scale has at most 6 significant bits and 237 distinct magnitudes, 2^-10 to 2688; Basalt's comment says 5
   bits), FP32 sums, then the per-matrix scale (`B/src/kernels/cuda/expert_tile.cuh:11-16`, `moe_ffn.hpp:42-46`).
   `input_scale` is not read at all (`B/tools/convert/checkpoint.py:305`). A deliberate deviation from the W4A4
   recipe: with 4-bit activations and "calibrated per-layer scales" its KLD rose from 0.0718 to 0.1074 and top-1
   fell from 93.62% to 92.08% (`B/docs/precision/qwen4-35b-a3b.md:65-67`). The document names neither the pack nor
   the origin of those scales. The baseline is within the error bar of its published pack's figure over the whole
   suite (0.0721 +- 0.0037, 93.71%; same file, `:48-61`), and that pack's experts are rounded from BF16 by the
   converter's own rule (`:29-46`; `B/docs/precision/calibrated-nvfp4.md`). So it is most likely not a measurement
   of this checkpoint's codes and `input_scale` values.
6. Prompt reads of 1,024 tokens or more use FP4 times FP4 products. The activation scale there is one FP32 number per
   TOKEN plus a block scale per 16 values (`B/include/basalt/prefill/moe_fp4.hpp:3`): a dynamic scale, not the
   checkpoint's static one per layer. Cost: KLD 0.0611 against 0.0537, for about twice the prompt speed
   (`B/docs/precision/qwen4-35b-a3b.md:67-69`). An approximation with a measured price.
7. An expert is one blob: gate rows, up rows, down rows, then the three per-matrix scales as FP32. Each scale
   multiplies its own product's result (`moe_ffn.hpp:5-7`). Same math as section 4.3.
8. Window: the (token, rank) pairs are grouped by expert on the device, and a work item is rows of ONE expert against
   the pairs that chose it; a pair's result is the same in any grouping (`moe_ffn.hpp:37-46`,
   `expert_tile.cuh:6-16`). Optimisation; section 6.
9. Step 7 and 10 in one FP32 pass: ranks 0..7, then the gated shared term, rounded once
   (`B/src/models/qwen4exp/kernels/native_moe.cu:36-48`, `moe_ffn.hpp:58-59`).
10. The shared expert is started early so that it runs beside the routed experts (`layer.cpp:1601`, `:1640`).
    Scheduling optimisation.
11. In its published pack the shared expert is stored as int8 rows with one FP32 scale per row
    (`B/docs/precision/qwen4-35b-a3b.md:17`). Halves those bytes and changes the values; not what the checkpoint holds.
12. Its shared-expert source records two past misreadings: the SiLU on the up branch, and the gate read as
    per-dimension or per-expert (`B/src/models/qwen4exp/kernels/shared_expert.cu:1-20`). Both are wrong; steps 8 and 9
    are what the PyTorch code does.

### Strata

Its documented NVFP4 path serves another model (Qwen3.8-Flash-Next). For this model's sizes it only has a test
geometry (`S/engine/include/strata/core/geometries/q4_lite.hpp:1-2`). Its layer code has the same structure as Basalt's.

1. Router rule: softmax over all experts, stable descending order with ties to the lower index, sum clamped at 2^-14
   (`S/engine/src/kernels/cuda/router_top10.cu:9-17`, `:139-141`, `:183`). Its comment notes that a softmax over only
   the selected logits is mathematically identical and differs only in where the clamp lands. For this engine:
   with no clamp in the reference, the short form of section 4.6 is free. Optimisation worth knowing.
2. Per-matrix scales multiply each projection's own output; a fold of the down scale into the up branch broke its
   8-bit and FP16 intermediates (`S/docs/NVFP4.md:74-83`). A warning, section 4.3.
3. Activation precision: decode multiplies the 4-bit weights with 8-bit activations (a float scale per block);
   the prompt path does the same by default and has FP4 times FP4 as an option. One product against FP64:
   0.53% error with 8-bit activations, 8.6% with 4-bit ones; first-token KL against FP16 0.0018 and 0.0080
   (`S/docs/NVFP4.md:85-126`). Another model, the same weight format: evidence on the size of 4-bit activation
   rounding. `input_scale` is not used there either (its expert blob ends in the three weight scales only,
   `S/docs/NVFP4.md:47-49`).
4. Route tail skip: an expert that is not in GPU memory and that every row of the window ranks 7th or lower is not
   computed. An approximation, not model semantics, and off by default: with NVFP4 experts top-1 fell from 91.79% to
   88.59% and KL rose from 0.069 to 0.118 (`S/docs/NVFP4.md:71-72`, `:256-258`; `S/docs/DETAILS.md:1230-1240`).
   Not for this engine.
5. It records the same two misreadings of the shared expert as Basalt
   (`S/engine/src/kernels/cuda/shared_expert.cu:3-16`).

### Model Optimizer and SGLang (the checkpoint's producer and its named runtime)

1. Model Optimizer defines the W4A4 arithmetic of section 4.4. Its export also defines the per-expert tensor names
   and the gate/up split of section 3.3.
2. SGLang fuses gate and up into one matrix. What it does with the activations depends on its MoE back end. Left on
   "auto", that is Marlin on GPUs of compute capability 8.0 to 9.x, FlashInfer TRT-LLM on the 10.x family (the
   checkpoint "was produced and validated on GB300", `README:68`) and FlashInfer CUTLASS on 11.x and 12.x
   (`SG/layers/quantization/modelopt_quant.py:2548-2583`).
   - The FlashInfer back ends run FP4 products with the checkpoint's static `input_scale`
     (`modelopt_quant.py:1589-1595`, `:2962-2964`, `:3024-3038`; `SG/environ.py:1518`): the W4A4 arithmetic of
     section 4.4. Two options replace the static scale: a dynamic scale per token, and 16-bit activations ("W4A16");
     in both the static scale is set to 1 and only the weight scales remain (`modelopt_quant.py:3006-3013`).
   - Marlin keeps the activations 16-bit and never reads `input_scale`: the experts are repacked and the set-up
     returns before the input scales are looked at, and the runner is handed codes, block scales and the per-matrix
     weight scales only (`modelopt_quant.py:2932-2959`, `:2452-2455`, `:3348-3375`;
     `SG/layers/quantization/marlin_utils_fp4.py:572-574`). It also converts each per-matrix weight scale to the
     activation dtype, FP16 or BF16, which rounds it (`marlin_utils_fp4.py:47-59`, `:599-600`, `:648-653`).
   - SGLang's cookbook for this model says something else for 12.x GPUs (this machine is 12.1): there "auto" selects
     Marlin, NVFP4 weights with BF16 activations, and `--moe-runner-backend flashinfer_cutlass` is the W4A4 option
     (`<ref>/web/sglang-main/src/docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx:164`). Source
     and cookbook of the same download disagree; which of them a current SGLang follows on this GPU is not known
     here (`05-nvfp4.md` keeps it as an open question).

   So the checkpoint's own runtime treats the activation precision as a choice, and W4A4 is not its default on
   every GPU.
3. Its router has both forms: softmax over all, top-k, divide by the sum plus 1e-20 (`SG/layers/moe/topk.py:152`,
   `:1107-1153`), and top-k of the raw logits followed by a softmax over the selected ones (`:1156-1172`). The 1e-20
   cannot change a float32 sum of at least 0.03125. The second form is the short form of section 4.6.
4. It can run the shared expert as an extra expert of the same fused kernel (`SG/models/qwen2_moe.py:155-226`,
   `:354-386`), but not for this checkpoint: its ModelOpt FP4 config vetoes the fusion when the shared expert is in
   the exclude list, that is, kept BF16 (`SG/layers/quantization/modelopt_quant.py:1626-1633`). Optimisation,
   section 4.6.

## 9. Open questions

1. 4-bit or wider activations for the routed experts? The checkpoint is calibrated W4A4. SGLang runs it so with
   its FlashInfer back ends and as W4A16, without `input_scale`, with Marlin; which one "auto" means depends on the
   GPU, and for this machine's GPU class SGLang's source says W4A4 and its cookbook says W4A16 (section 8). Basalt
   and Strata measured 4-bit activations clearly worse than 16-bit or 8-bit ones, on other packs.
   Which is closer to the original model with THIS checkpoint's codes is not known.
   What is known: the README reports results of this checkpoint in SGLang at task level only (GSM8K 197 of 200
   against 198 of 200 for the BF16 model, AIME 2025 53 of 60 for both; `README:124-130`), no KLD. They were made on
   GB300 GPUs, where "auto" means a FlashInfer back end; the README's launch line names no back end
   (`README:102-117`). Each layer was calibrated on the outputs of the already quantised layers before it
   (question 6). And on synthetic rows the block's output moves by 11% to 15% when `Qx` and `Qh` are switched on or
   off (section 4.4), so the choice is not a detail.
   Settles it: teacher-forced KLD and top-1 of the reference implementation in three forms (`Qx`/`Qh` as in
   section 4.4; no activation rounding; a per-token dynamic scale) against BF16 reference log-probabilities on the
   same rows.
2. Ties and BF16 logits. PyTorch leaves equal probabilities to `torch.topk`, and BF16-rounded logits make ties
   frequent in a BF16 run. How often real rows have ranks 8 and 9 inside BF16 rounding, and which index a PyTorch run
   takes, is unknown (no torch on this machine).
   Settles it: a PyTorch run on CPU and on CUDA that records `l` and `idx` on real prompts. Until then compare engines
   on logits and outputs with a tolerance, not on expert ids.
3. Overlap of routing inside real windows: the distinct experts per layer for W = 2..16 rows of one conversation
   (the accepted token and its drafts). Only the bound 8 W and the uniform estimate are known.
   Settles it: log `idx` per layer in the reference implementation, or read Basalt's group counts, on real coding
   requests. This number sets the expert bytes per window.
4. llama.cpp: what its expert product does with the input scale for NVFP4 weights, and whether Qwen4 is on the
   list that rescales the down input. Settled in the verification pass for the CUDA back end; the number is kept so
   that references to it stay valid.
   - The CUDA back end never reads the input scale that the graph hands to the product. Its scale accessor is called
     for source 0, the weights, only (`LCC/ggml-cuda.cu:2230-2234`, `:2293`, `:2354-2359`, `:2572`, `:2799-2805`;
     the accessor itself: `LCC/ggml-impl.h:107-115`). Where it rounds the inputs to FP4 it takes a scale of its own
     for every token row, that row's largest magnitude divided by 2688 (`LCC/quantize.cu:339-343`). More on that
     back end is in `05-nvfp4.md`, section 8; it was not re-checked for this file.
   - Qwen4 is not on the list that rescales the down input (`LA:1642-1652`).
   - Still open: what the CPU back end does with the input scale; its product code is not among the downloads.
     Settles it: `ggml/src/ggml-cpu/ggml-cpu.c` of the same commit. Nothing in this engine depends on it.
5. Ranges on real data. Calibration maxima are known from the scales (`x` up to 4.4..21.8, `h` up to 11.8..208),
   and formula-made inputs exceeded the `h` limit (section 4.7, layer 0). The maxima of `G`, `U` (before the SiLU)
   and `y` on real rows, and how often real blocks saturate at `2688 s`, were not measured.
   Settles it: per-layer maxima and a count of saturated blocks in the reference implementation on real requests.
   It decides whether FP16 intermediates are safe and how much `Qh` clips.
6. How the activation maxima behind `input_scale` were calibrated. Partly settled in the verification pass. The
   README names the data and the method: 512 packed samples of 2,048 tokens from
   `nvidia/Nemotron-Post-Training-Dataset-v3`, "calibrated with `local_hessian` and layerwise QDQ activation
   propagation" (`README:81`). In the producer's code that method first max-calibrates every quantiser and then
   searches only the WEIGHT block scales; the input quantisers keep the value of the max calibration
   (`MO/quantization/model_calib.py:1334-1343`, `:1388-1397`). A quantiser's default calibrator is the plain
   maximum (`MO/quantization/config.py:599-600`), and the producer's stock preset for this method names no other
   for the input quantisers (`nvfp4_w4a4_weight_local_hessian.yaml:25-35` in
   `<ref>/web/modelopt/src-56e8d564/modelopt_recipes/configs/ptq/presets/model/`).
   "QDQ activation propagation" means that a layer is calibrated on the outputs of the already calibrated,
   quantised layers before it (`MO/quantization/config.py:725-735`, `MO/quantization/model_calib.py:2591-2596`).
   So `amax` is the largest magnitude that the layer's input quantiser saw on that data, if the recipe kept the
   default calibrator; that every `amax` is a BF16 number (section 3.4) fits. Not recorded: the recipe itself, and
   whether the experts ran in the grouped form or in the class's own loop (section 4.5, item 7).
   It matters only if question 1 is answered with W4A4.
   Settles it: the producer's recipe for this checkpoint (not in the checkpoint folder).
7. Settled in the verification pass; the number is kept so that references to it stay valid. The MTP layer's block
   is this block: the MTP model wraps a decoder layer of the main model's class (`TM:448`, `TM:349`), built with a
   copy of the text config in which only index-specific fields are replaced (`TM:442`, `TG:1602-1650`). Same E, K, F
   and S, with the experts stored stacked in BF16 (section 3.5). How the MTP head is used is not part of this file.

## Verification (source check)

Done on 2026-12-07 by a second engineer, under the same limits as the file: CPU and numpy only, no PyTorch on the
machine, no reference file was run, nothing was copied from a reference. The scripts are in
`<ref>/scratch/04-moe-verify/` and run with `<basalt>/.venv/Scripts/python.exe -I`.
The file as the writer left it is kept there as `04-moe.before-verify.md`; `edit_spec.py` holds every change.
Public sources downloaded in this pass, with nothing about this machine or its user in the requests: transformers'
`modeling_layers.py` and `configuration_utils.py` (`TM`, `TG`), llama.cpp's `llama-arch.cpp` (`LA`) and PyTorch's
documentation strings (`PT`).

### What was checked and how

- **Re-derivation.** The four classes (`M:651-747`) and the layer around them (`M:1525-1575`) were read line by line
  and the steps written down before the table of section 4.1 was read. Both agree in every step: logits, softmax over
  all 256 in float32, top-8, division by the sum of the 8, conversion to the logits' dtype; the first half of the
  fused product gets the SiLU; the weight multiplies the expert's output; the class's own loop visits the experts
  in ascending index; one scalar gate for the shared expert; the sum. No bias, constant or epsilon exists that the
  file does not name.
- **Citations.** Every cited line range was opened: all `M:`, `CFG:`, `TI:`, `TC:`, `TL:`, `TU:`, `MO/..` (tree of
  commit `56e8d564`), `SG/..`, `LG:`, `LQ:`, `B/..` and `S/..`. Each holds what its sentence says, except where a
  change below says otherwise.
- **Tensors and constants.** Names, dtypes, shapes and byte counts of sections 3.1, 3.2 and 3.5 against
  `docs/spec/tensors-main.tsv` and against the safetensors headers; the values of section 2 against `config.json`
  and `hf_quant_config.json`; every sum of bytes and multiply-adds in sections 3, 5, 6 and 7 recomputed.
- **Two implementations.** `spec_impl.py` was written from the TEXT of this file only (sections 3.2, 4.1, 4.3, 4.4,
  4.6). `torch_tr.py` is a statement-by-statement transcription into numpy of the PyTorch classes, of the batched
  and grouped forms of `integrations/moe.py`, of transformers' stacking rule, of the producer's decode and of its
  activation kernel (the commit's and the tag's variant). The writer's scripts in `scratch/04-moe/` were read for
  their inputs only (which experts, which random rows) and not run.

| Script | What it does | Result |
| --- | --- | --- |
| `v00_offsets.py` | parses the headers of the 6 shards that hold `.mlp.` tensors; compares offset, dtype, shape with the tsv | 123,195 tensors, no mismatch [N1] |
| `v01_scalars.py`, `v01b_amax.py`, `v10_table.py` | the 61,440 scalars of the routed experts | [N2] and the `s` columns of section 3.4 confirmed; the statement on `amax` was wrong (change 3) |
| `v02_dense.py` | router, shared expert and gate vector of the 40 layers; census of the block's tensors and of the MTP layer's; byte sums | [N3] confirmed; exactly the 12 kinds of expert tensor of section 3.2 (122,880 tensors) and the 7 MTP tensors of section 3.5 exist |
| `v03_random.py` | random weights at small sizes (H 64, E 24, K 5, F 32, S 48; 51 rows): text implementation against transcription; stacking; the short router form; batched and grouped forms; rows one at a time against all rows in one call; four deliberately wrong variants | all agree to 1e-14; one row at a time equals the whole sequence bit for bit (float64 and emulated BF16); each wrong variant (SiLU on the up branch, weight on the input, no renormalisation, shared expert without its gate) is detected |
| `v04_real.py 0`, `20` | real weights of layers 0 and 20, the row of section 4.7 and five Gaussian rows: text implementation, one row at a time, against the transcription with all rows in one call, the producer's decode and transformers' stacking | the same 8 experts in the same order for all 12 rows; outputs agree to 8e-8 (absolute); the factored forms of section 4.3 agree with the decoded products to 6e-16; every "no activation rounding" value of section 4.7 reproduced |
| `v05_actquant.py 0`, `20` | `Q` of section 4.4 in float64 against the transcribed kernel in float32, on `x` and on `h`; the block with `Qx` and `Qh` in both implementations; the code-times-code forms; the bound of the inner sums | no different code in 73,728 values, for the reciprocal form and for a correctly rounded division; block outputs agree to 5e-8 (relative); every "with `Qx` and `Qh`" value of section 4.7 reproduced; code-times-code forms agree to 6e-16; inner sums are multiples of 0.25, largest seen 221.5 |
| `v06_config.py`, `v06b_group1.py` | `config.json` and `hf_quant_config.json` read literally; dtype census of the whole checkpoint | section 2 confirmed except change 2 |
| `v07_n4.py` | the four experts of [N4]; the bytes of all 30,720 block-scale tensors | [N4] confirmed; census added to section 3.2 |
| `v08_bf16.py` | the synthetic-row numbers of sections 4.5 and 6 ([N5]) with the same rows (Gaussian, sigma = `amax / 6`, numpy generator seed 4) | 125..244 distinct logits, 8.10% ties at ranks 8 and 9, 4.08% changed sets, weight sums 0.9976..1.0022, 88 experts for 16 rows: all reproduced. A second seed gives 8.6%, 4.0% and 82 |
| `v09_f32.py 0`, `20` | the FP32 form of section 4.6 in float32 arithmetic against the float64 values | notes of section 4.7 |
| `v11_bits.py` | exact fractions: significant bits of code times block scale, of two block scales, of the inner sum of 16 code products | 6, 8 and 12 bits; 237 distinct magnitudes of code times block scale (change 13); the 20-bit bound of section 4.4 holds |

- **Decode form against sequence form.** The transcription was run on a whole sequence in one call and on the same
  rows one at a time: the results are equal bit for bit, with random weights (float64 and emulated BF16) and with
  the real weights of layers 0 and 20; a call with only part of the rows returns the same bits for those rows
  (`v03_random.py`, `v04_real.py`). The text implementation, which takes one row at a time, agrees with the
  transcription's whole-sequence call within the tolerances of the table, also with `Qx` and `Qh`; the quantiser's
  result for a row does not depend on the rows beside it, bit for bit (`v05_actquant.py`). The block has no state to
  carry; the tests confirm that nothing in the formulas couples rows. (A first version of the test failed
  bit-equality because numpy's matrix-matrix product and its matrix-vector product order their additions
  differently: the requirement of section 6, that the kernel keep each row's order of summation fixed, is real.)
- **Mapping of section 3.3.** Stacking per-expert matrices as transformers' loading rule does and running the
  class's forward on the stacked tensors gives the same numbers as the per-expert formulas, with random and with
  real experts; swapping gate and up is detected.
- **Weight decode.** Not derivable from the PyTorch code. The producer's decode was transcribed and agrees with
  section 3.2 to float32 rounding (6e-8 relative); Basalt's converter reads the same tensors the same way
  (`B/tools/convert/checkpoint.py:52`, `:116-118`, `:1108-1115`).
- **Cross-reading.** Sections 4.4, 8 and 9 were compared with `05-nvfp4.md`, which describes the same tensors
  from the storage side and had read SGLang's and llama.cpp's back ends. That is where changes 10 and 12 started;
  every statement taken over was checked in the cited source first. One contradiction stays (last item of this
  section).

### Changes made, with their evidence

1. **Section 4.5, item 6: when the class's own loop runs.** The file said "auto" falls back to that loop "where
   grouped products cannot run". The check behind that sentence only asks whether the model's source file uses the
   dispatcher (`TU:1674-1683`, `TU:1948-1969`), and this model's file does (`M:667`). "auto" therefore always takes
   the batched or the grouped form (`TI:573-582`); the loop of `M:686-704` runs only on request. Rewritten.
2. **Section 2: what is quantised.** "Only the routed experts are quantised" was wrong: `config_groups` has a second
   group, `group_1`, that makes the PLE n-gram table FP8, and `quantized_layers` has 41 entries, not 40. The routed
   experts are the only NVFP4 (and the only U8) tensors: 30,720 U8 tensors, all in `mlp.experts`; the other
   F8_E4M3 tensors are the 128 PLE shards. Also, `hf_quant_config.json` does not "repeat the quantisation entries":
   it has no `config_groups`, so it does not say that the activations are 4-bit. Row added, sentence rewritten.
3. **Section 3.4: "`2688 * s` is a number that BF16 represents exactly".** Not so: in exact arithmetic that holds
   for 6 of the 80 scales, with the product rounded to float32 for 63. What holds for all 80 is
   `s = fl32(amax * fl32(1 / 2688))` with a BF16 number `amax` (`v01b_amax.py`, `v10_table.py`). The two columns
   were also printed with 3 decimals and inconsistent rounding (12.812 for 12.8125 but 13.188 for 13.1875); they now
   hold the exact `amax`.
4. **Section 4.7, the row on `h`.** It combined two different runs: 23.4747 is the largest `h` without activation
   rounding, where one block exceeds the limit, while the "2 blocks that saturate" belong to the run with `Qx`,
   where the largest `h` is 24.7471 (`v09_f32.py`). Now two rows that name ranks and blocks.
5. **Section 9, question 6.** The file said the checkpoint does not say how it was calibrated. Its README does
   (`README:81`), and the producer's code shows what the named method does to the activation quantisers
   (`MO/quantization/model_calib.py:1334-1343`, `:1388-1397`). Rewritten; what stays open is named.
6. **"Model Optimizer at commit `56e8d564` (v0.48.0)".** The README's wording, but the tag `0.48.0` is commit
   `e2f328a1` (`<ref>/web/modelopt/tags.json`) and differs where this file cites it: the tag hooks
   only the class's own loop and forces it, the commit also hooks the grouped form and moves everything else to it;
   the tag's kernel divides by the block scale, the commit's multiplies by the correctly rounded reciprocal
   (`MO/kernels/quantization/common/nvfp4_quant.py:36-42` against the same file in the tag's tree). Stated in the
   sources table and in sections 4.4 and 4.5 (item 7).
7. **Section 4.4: rounding details.** The condition for a zero block was "below half of 2^-9"; at exactly 2^-10 the
   tie also goes to zero (`05-nvfp4.md`, step A4, says the same). The tie rule of the two rounders and the kernel's
   order of float32 operations were missing; added, the latter from the transcription that `v05_actquant.py` tests.
   The saturation sentence now says what happens to the values of a saturated block.
8. **Section 3.5 and question 7: the MTP layer.** The writer could not read the MTP class. It was downloaded
   (`TM`, `TG`): the MTP model wraps a decoder layer of the main model's class and copies the text config without
   touching a MoE key. The statement is now definite and the question closed.
9. **Sections 4.6 and 8: SGLang's fusion of the shared expert.** Presented as available; SGLang's own ModelOpt FP4
   config refuses it when the shared expert is BF16, as here (`SG/layers/quantization/modelopt_quant.py:1626-1633`).
   Added.
10. **Section 8 and question 1: "SGLang runs it W4A4 by default".** True only for its FlashInfer back ends. "auto"
    means Marlin on GPUs of compute capability 8.0 to 9.x (`SG/layers/quantization/modelopt_quant.py:2548-2583`),
    and Marlin keeps 16-bit activations and never reads `input_scale` (`:2932-2959`, `:3348-3375`). SGLang's
    cookbook for this model says the same of 12.x GPUs, the class of this machine, against the source. Item 2 of
    the SGLang list, question 1 and two sentences of section 4.4 rewritten.
11. **Section 4.7, expected agreement.** "About 5 digits" and "about 3 digits" replaced by what a float32 run of the
    form of section 4.6 gives (`v09_f32.py`).
12. **Question 4 and section 8, llama.cpp items 7 and 8.** The file left open what llama.cpp does with the input
    scale and whether Qwen4 is on its list of architectures whose down input is rescaled. `llama-arch.cpp` of the
    same commit was downloaded: the list is four other architectures (`LA:1642-1652`). The CUDA back end that
    another task had downloaded reads only the weight scale (`LCC/ggml-cuda.cu:2354-2359`,
    `LCC/ggml-impl.h:107-115`). Both written in; the CPU back end stays open.
13. **Section 8, Basalt item 5.** "Code times block scale has at most 5 significant bits" is Basalt's comment; the
    products need up to 6 (`v11_bits.py`: 50 of the 237 distinct magnitudes). The conclusion, exact in FP16, stands.
    The same item said the W4A4 comparison "was measured on Basalt's published pack"; the document does not say on
    which pack or with whose scales. Reworded.
14. **Additions that are not corrections.** Section 3.2: census of all block-scale bytes and the origin of
    `weight_scale_2`. Section 4.4: effect of `Qx` and `Qh` on the block's output (11% to 15%). Section 4.5: decoded
    weights are no BF16 numbers. Section 4.7: Basalt's converter as a second witness of the decode. Section 6: W up to
    16 marked as a planning figure. Question 1: the README's evaluation. Section 4.2: the source of the statement on
    the skip index 256. Sections 3.3 and 4.5: PyTorch's own documentation for `chunk`, the softmax dtype and the
    order and ties of `topk` (`PT`).

No error was found in the formulas of section 4.1, in a shape, in an axis, in the order of operations, in a constant
or in the mapping of section 3.3.

### What could not be verified

- **No PyTorch run.** Nothing in this file has been compared with an execution of the reference. The two numpy
  implementations are independent of each other, not of a shared misreading of PyTorch semantics. What the code
  relies on was checked against PyTorch's documentation strings, downloaded in this pass (`PT`): the cast before a
  softmax with a dtype, the order of `topk` and its ties, `chunk`, `index_add_` (`PT/_tensor_docs.py:2376-2391`).
  Dtype promotion in mixed products was taken as known. The check values of section 4.7 are therefore agreed
  numbers, not reference numbers.
- **Rounding of the 4-bit activations at the runtime.** The producer's kernel was transcribed; SGLang's FP4 kernels
  (FlashInfer) were not read for this file. `05-nvfp4.md`, section 4.4, describes them: approximate reciprocals by
  default, so near a rounding boundary they can pick another code, or another block-scale byte and with it a whole
  block, than the producer's kernel. That description was not checked in this pass.
- **Which back end SGLang picks on this machine's GPU** (compute capability 12.1): its source says FlashInfer
  CUTLASS (W4A4), its cookbook for this model says Marlin (W4A16); section 8. No SGLang was run.
- **The E4M3 conversion at exact ties** inside the producer's Triton kernel: taken as round to nearest, ties to
  even, as `05-nvfp4.md` states; not derived from a compiler's documentation here.
- **Everything about real activations**: how often ranks 8 and 9 tie (question 2), distinct experts per window
  (question 3), ranges and saturation (question 5). All statistics in this file are from synthetic or formula rows.
- **The recipe of the calibration** (question 6) and **what llama.cpp's CPU back end does with the input scale**
  (question 4).
- **Numbers quoted from Basalt's and Strata's documents** (KLD, top-1, error percentages): checked to be quoted
  correctly, not reproduced.
- **A conflict with `05-nvfp4.md`** that this pass could not resolve because that file is not this task's: its
  section 4.5 calls the inner sum of 16 code products "exact in any float". The sum needs up to 12 significant bits
  (540.25 = 2,161 quarters, for example), so it is exact in FP32 and in a 16-bit integer but not in FP16 or BF16.
  Section 4.4 of this file has it right.
