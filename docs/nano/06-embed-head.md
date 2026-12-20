# 06 - Embedding, final read, output head

Spec `06-embed-head`, written 2026-12-18. Scope: token ids to the first streams, the last streams to logits.
Tokenizer and chat format are a separate task (the `tools/` folder beside this file belongs to it). Citation keys:
`00-index.md` section 0.

## 1. What it does

Embedding lookup without scaling, three copies into the streams (01 section 4.1). At the end, one more read of the
streams with its own logits and RMSNorm, then an untied output matrix whose products are accumulated **and returned in
FP32**. No soft cap, no logit scale, no bias.

## 2. Config

| Name | Value | Source |
| --- | --- | --- |
| vocabulary | 262,144 (tekken v15, 1000 special tokens at ids 0..999) | P `vocab_size`; tekken.json `config` |
| tied embeddings | false (`output.weight` is its own tensor) | P `tied_embeddings`; H |
| `unemb_logits_in_fp32` | true -> `head_dtype = float32` | P; V/cfg:636-637; V/logits:146-182 |
| soft cap | none (`softmax_tanh_gating: null`) | P; V/model:1067-1069 passes it to `LogitsProcessor` |
| final norm eps | 1e-5 | P `norm_eps`; V/model:752 |
| max context | 1,048,576 (`max_position_embeddings`) | P; no positional encoding limits it (03) |

## 3. Tensors

| Tensor | dtype, shape | File | Meaning |
| --- | --- | --- | --- |
| `tok_embeddings.weight` | BF16 262144 x 3072 | shard 3 | embedding rows |
| `wide_residual_readout.read_logit` | BF16 3 | shard 4 | final read weights (sigmoid): 0.781, 0.055, 0.520 [C2] |
| `norm.weight` | BF16 3072 | shard 4 | final RMSNorm weight, mean 1.92, range -0.79..6.53 [C1] |
| `output.weight` | BF16 262144 x 3072 | shard 4 | output head; no `qscale_weight` (excluded from MXFP8: V/cfg:325-333, 379) |

## 4. Math

```
e        = tok_embeddings[id]                          BF16 [3072], no sqrt(d) or other scale  (V/model:795; L/nc:213)
R[0..2]  = e                                           (01 section 4.1)
... 40 blocks ...
h        = Read(R; wide_residual_readout.read_logit, norm.weight)       BF16 [3072]  (01 section 4.5)
logit[v] = sum_i h[i] * output[v][i]                   BF16 operands, FP32 accumulate, FP32 result [262144]
```

The FP32 head: vLLM computes `torch.mm(hidden_bf16, weight_bf16.T, out_dtype=float32)` on CUDA, "accumulate the
projection directly into fp32" without an FP32 copy of the weight (V/logits:163-174). The logits are never rounded
to BF16. With a BF16 output (the default of most GEMMs), logits around 30 would be rounded to steps of 0.125-0.25:
that is the trap this flag avoids.

llama.cpp: `t_logits = output x` on the normed `h` (L/nc:208, 255), no scaling.

## 5. Special tokens seen (tekken.json, first 40 of 1000)

`<unk>` 0, `<s>` 1, `</s>` 2, `[INST]` 3, `[/INST]` 4, `[AVAILABLE_TOOLS]` 5, `[/AVAILABLE_TOOLS]` 6,
`[TOOL_RESULTS]` 7, `[/TOOL_RESULTS]` 8, `[TOOL_CALLS]` 9, `[IMG]` 10, `<pad>` 11, `[IMG_BREAK]` 12, `[IMG_END]` 13,
`[PREFIX]` 14, `[MIDDLE]` 15, `[SUFFIX]` 16, `[SYSTEM_PROMPT]` 17, `[/SYSTEM_PROMPT]` 18, `[TOOL_CONTENT]` 19,
`[AUDIO]` 24, `[BEGIN_AUDIO]` 25, `[ARGS]` 32, `[CALL_ID]` 33, `[THINK]` 34 and `[/THINK]` 35 (both
`is_control: false`), `[MODEL_SETTINGS]` 36, `[/MODEL_SETTINGS]` 37. Image tokens match P `vision_encoder`
(`image_token_id` 10, `image_break_token_id` 12, `image_end_token_id` 13). Stop rules, reasoning-effort encoding and
tool-call grammar are not covered here.

Recommended sampling (model card): temperature 1.0, top_p 1.0, min_p 0.005.

## 6. Cost

Head: 1.5 GiB BF16 per token (17 % of a token's bytes as shipped) - 262,144 rows. An 8-bit head halves that; the
reference keeps the head BF16 (excluded from MXFP8) with FP32 output, the NVFP4 repack's serving recipe runs it in FP8
with FP32 logits (sojufx README). The embedding is one 6 KiB row per token.

## 7. Open questions

1. KLD cost of an FP8 or 4-bit head with FP32 accumulation: unmeasured.
2. The MTP head (07) shares `tok_embeddings` and `output` with the trunk (V/mtp:303-304, 437: "embed_tokens and lm_head are shared
   from the target").
