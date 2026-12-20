# 08 - Weights: files, families, formats

Spec `08-weights`, written 2026-12-18, from the safetensors headers only (no weights loaded except a few norms,
logits and scales, [C1]-[C4]). Every tensor with dtype, shape, file and offset: `tensors-nano.tsv` (60,861 rows; its offset column counts from the start of the data block, so a file offset is 8 + header length + offset, for shard 1 2,132,128 + offset);
one line per kind: `tensors-nano.patterns.txt` (113 lines). Citation keys: `00-index.md` section 0.

## 1. Files

Mistral "consolidated" format (not Hugging Face transformers): `params.json` (config), `tekken.json` (tokenizer),
`consolidated.safetensors.index.json`, four shards. Tensor names are Mistral's own (`layers.N.attention.wq.weight`,
`tok_embeddings.weight`, `output.weight`), not `model.layers...`.

| Shard | Tensors | GiB | What |
| --- | --- | --- | --- |
| 1 | 19,284 | 18.62 | layers 0-3 and 11-30 whole; parts of 5, 7, 9, 32-54, 57-66, 69, 71; `mtp_linear`; part of the MTP block |
| 2 | 22,578 | 18.60 | layers 4, 38, 47 whole; parts of 5 and 32-54 |
| 3 | 16,962 | 18.62 | layers 56, 63, 68, 70 whole; parts of 7, 9, 54, 57-66, 69, 71; `tok_embeddings`; vision; part of the MTP block |
| 4 | 2,036 | 3.09 | `output`, `norm`, `wide_residual_readout`, `mtp_norm`, `mtp_norm_e`, `mtp_norm_h`, part of the MTP block |

The split is by size, not by layer: one sublayer's experts can straddle two or three shards (layer 54 is in all of
1, 2, 3). A loader must go by the index or the headers, never by layer number. Total 58.94 GiB (63.3 GB).

## 2. Families (bytes as stored)

| Family | dtype | MiB | Per decoded token |
| --- | --- | --- | --- |
| GDP, 32 layers: wq 576, wk 1,728, wv 864, wo 288, wo_gate 288, w_beta 13.5, w_decay 4.5, convs 4.1, o_norm, A_log, dt_bias | BF16 | 3,766.2 | all |
| DSA, 8 layers: wq 192, wk 12, wv 12, wo 192 | BF16 (+ qscale) | 408.0 | all |
| DSA indexer, 8 layers: wk 6, wq_b 24, weights_proj, two LayerNorms | BF16 (+ qscale on wq_b) | 30.3 | all |
| dense FFN, 4 layers | BF16 (+ qscale) | 576.0 | all |
| shared expert, 28 layers | BF16 (+ qscale) | 1,344.0 | all |
| router gate (BF16 512 x 3072), `router_biases` (F32), latent down/up (BF16), latent norm | BF16, F32 | 336.1 | all |
| routed experts, 28 x 512: codes | U8 (MXFP4) | 43,008.0 | 10 of 512 per layer: 840 |
| routed experts: scales | U8 (E8M0) | 2,688.0 | 52.5 |
| `qscale_weight`, every family above that has it | F32 | 147.0 | only if served as MXFP8 |
| norms and stream logits | BF16 | 0.6 | all |
| `tok_embeddings` | BF16 | 1,536.0 | one 6 KiB row |
| `output` | BF16 | 1,536.0 | all |
| MTP (`mtp_*`, 07) | as above | 1,791.4 | per draft step about 183 + head |
| vision encoder + adapter + patch merger | BF16 | 3,184.5 | never for text |

**Per decoded token, as shipped: 8,890 MiB = 8.68 GiB** (GDP 3,766, head 1,536, shared 1,344, routed 892.5,
dense 576, DSA 438, router and latent 336). Active parameters about 5.96 G plus the 0.805 G embedding = 6.76 G,
the model card's 6.7B.

## 3. Routed experts: MXFP4

### 3.1 Layout (P `converted.PackMxfp4RoutedExperts: true`; L/conv `repack_mxfp4_blocks`; sojufx README)

| Tensor | dtype, shape | Content |
| --- | --- | --- |
| `layers.m.experts.e.w1.weight` | U8 4096 x 384 | up 768 -> 4096: row r holds inputs 0..767 of output r, two E2M1 codes per byte |
| `layers.m.experts.e.w1.weight_scale` | U8 4096 x 24 | one E8M0 scale per 32 consecutive inputs of a row |
| `layers.m.experts.e.w2.weight` | U8 768 x 2048 | down 4096 -> 768 |
| `layers.m.experts.e.w2.weight_scale` | U8 768 x 128 | E8M0 per 32 inputs |

Byte i of a row: **low nibble = element 2i, high nibble = element 2i+1**. Code bit 3 is the sign, bits 0-2 index
{0, 0.5, 1, 1.5, 2, 3, 4, 6} (standard OCP E2M1). Scale byte s means 2^(s-127) (E8M0, biased exponent; 255 would
be NaN, not seen). Value = E2M1(code) x 2^(s-127). Rows are plain row-major: no swizzle, no padding (768 and 4096
are multiples of 32).

Indices e are 0..511 per sublayer m (the mixer's index, 04 section 3). One expert = 1.5 + 0.094 + 1.5 + 0.094 MiB
= 3.19 MiB.

### 3.2 Scale statistics seen (expert 0 of one layer [C6])

w1 scale bytes 77..122, median 120 (2^-7); w2 119..122. So most blocks sit at 2^-9..2^-5, with rare blocks far
smaller (2^-50).

### 3.3 Re-quantising (NVFP4)

NVFP4 has an E4M3 block scale (about 17-18 binades under one FP32 per-matrix scale) on blocks of 16. The repack
`D:\Models\Mistral-5-Nano-95B-A7B-Preview-NVFP4-sojufx` (download incomplete on 2026-12-18: shards 2 and 3 still
growing) stores per expert matrix `.weight` U8 [out, in/2] (same nibble order), `.weight_scale` F8_E4M3 [out, in/16]
(row-major, unswizzled, each MXFP4 block -> two NVFP4 blocks with the same scale), `.weight_scale_2` F32 [1] =
largest source block scale / 256. Its own check (verification.json, README): 99.325 % of blocks bit-exact,
22,668 of 29,696 matrices exact, worst relative L2 error per matrix 9.4e-7; the 0.67 % inexact blocks lie more than
2^17 below their matrix's largest block (spreads up to 61 binades) and round to zero or the smallest step. Tensor
count 90,557 = 60,861 + 2 x 14,848 (only the experts changed; `params.json` adds `routed_experts_qformat: nvfp4` and
`converted.PackNvfp4RoutedExperts: true`). Size 66.2 GB: NVFP4 stores twice the scale bytes (experts 3.38 MiB each
instead of 3.19).

For Nibbler (whose Qwen4 kernels are NVFP4): the repack is a lossless-in-practice route to NVFP4 experts, and a
converter of our own can reproduce it from the original in minutes. A native MXFP4 kernel (E8M0 scale per 32) would
read 6 % fewer expert bytes and need no conversion; Blackwell's block-scaled MMA supports both.

The repack README says only the 8 attention layers carry `qscale_weight`; the headers show qscales also on the
dense FFN, the shared experts, the indexer `wq_b` and `mtp_linear` (section 4).

## 4. `qscale_weight`: MXFP8 block scales on BF16 weights

### 4.1 Which tensors

F32 [out, in/32] beside: DSA wq, wk, wv, wo; indexer wq_b; dense w1, w2; shared w1, w2; `mtp_linear`; the MTP
block's attention, indexer wq_b and shared expert. **Not** on: any GDP tensor, router gate, latent down/up, output,
embedding, vision. P `quantization`: `qscheme BLOCK, fp8_e4m3, activation dynamic, scale ue8m0, block 1x32,
quantize_attn_projections true, quantize_indexer_q_projection true`.

### 4.2 What the checks show [C5]

- Every scale is an exact power of two (FP32 mantissa bits zero), typically 2^-14..2^-11 (`mtp_linear` up to 2^-7).
- Per 32-block, amax(w) / scale lies in (224, 448]: min 225, max 448 over the blocks checked. So
  scale = 2^ceil(log2(amax / 448)), the "round the scale up" convention: the block's largest value maps into the top
  binade of E4M3 and never clips.
- The BF16 weights are **not** on the E4M3 grid: only 5-6 % of `w / scale` are representable E4M3 values (random
  BF16 would give about that). The checkpoint is a BF16 master with scales for the trained FP8 recipe, not an FP8
  checkpoint stored widened.

### 4.3 What the reference does with them

vLLM (ModelOpt MXFP8 path) quantises at load: `q = e4m3(clamp(w / scale, -448, 448))` (division in FP32, cast with
round to nearest even), scale kept as E8M0 (V/model:152-181), and runs those linears as MXFP8 x MXFP8 with the
activation quantised per 1 x 32 block at run time (UE8M0 scale) (P `quantization`; V/fp8s:3-10 explains which
unscaled modules it keeps BF16). Modules without scales (GDP, latent projections) are excluded and run BF16
(V/fp8s:165-175). llama.cpp ignores the qscales and keeps BF16 (L/conv:105-106).

So "as the model was meant to run" is MXFP8 for those linears; BF16 is the higher-precision variant. The model card
says it was "trained ... at MXFP8 precision" (README:407), so MXFP8 is the training-time numerics and the qscales are
the training recipe's own block scales; BF16 is a slightly different (not necessarily worse) model. Both are
reasonable references; the model card's own reference numbers come from the MXFP8 path.

## 5. Small tensors (stored, read once per token)

| Tensor | dtype, shape | Count | Note |
| --- | --- | --- | --- |
| `*_connection.reader.read_logit`, `.writer.write_logit`, `.writer.discount.retention_logit` | BF16 3 | 72 x 3 | 01 |
| `shortcut_moe_reader.read_logit` | BF16 3 | 28 | 01, 04 |
| `wide_residual_readout.read_logit` | BF16 3 | 1 | 06 |
| `attention_norm` 40, `ffn_norm` 32, `shortcut_moe_pre_norm` 28, `routed_expert_norm` 28, `o_norm` 32, `norm` 1 | BF16 | | RMSNorm weights, used as `x * w` (no 1+w; means 0.4-1.9 [C1]) |
| indexer `k_norm` (w, b 128), `q_input_norm` (w, b 3072) | BF16 | 8 | LayerNorm with bias |
| `decay.A_log`, `decay.dt_bias` | BF16 24 | 32 | 02 |
| `router_biases` | F32 512 | 28 | 04 |

## 6. Vision (ignored)

30-layer, 2048-wide encoder (`vision_encoder.transformer.layers.N.*`, gated FFN 6144), `patch_conv` 2048 x 3 x 14 x
14, `ln_pre`, `pre_mm_projector_norm`, `patch_merger.merging_layer` 2048 x 8192, `vision_language_adapter.w_in`
3072 x 2048 and `w_out` 3072 x 3072. 3.11 GiB. Image tokens 10, 12, 13 (06). Not specified here.

## 7. Memory plan sketch for one 64 GiB GPU share

| Item | GiB |
| --- | --- |
| weights as shipped without vision and qscales | 55.7 |
| GDP state, 32 layers, per sequence | 0.027 |
| KV + indexer cache, 8 layers, per 1,024 tokens: BF16 KV 8 KiB/token + FP8 index 1 KiB/token | 0.0088 |
| same with FP8 KV (528 B/token/layer) | 0.0050 |

Weights alone leave about 8 GiB of a 64 GiB share: about 900K tokens of BF16 KV, or the full 1M context with FP8 KV,
for one sequence, before activations and work buffers. Storing the big BF16 linears (GDP, attention, dense, shared,
head: 7.5 GiB) at 8 bits with E8M0 scales would free about 3.6 GiB more, the embedding at 8 bits another 0.7 GiB.
