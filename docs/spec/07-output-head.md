# 07 - Output head, sampling defaults and the MTP module

Read from the sources below. Numbers marked "measured" were computed on the CPU from the checkpoint with the scripts in
`<ref>/scratch/07-output-head/` (`cmp_head_embed.py`, `stats_small.py`, `screen_err.py`,
`bound_check.py`, `totals.py`, `real_h.py`, `ties.py`, `int16_head.py`, `mtp_check.py`). Nothing was run on the GPU.

Real hidden states: only the 34 residuals that the CPU forward of task 01 left in
`<ref>/scratch/01-forward/` (`fwd_chat_R40.npy`: 29 positions of a chat prompt; `fwd_fr_R40.npy`:
5 positions of a text prompt; float64, not rounded to bf16 between layers, not checked against PyTorch). Statements
"on the 34 real positions" rest on them. 32 are prompt positions, 2 are positions whose logits would be sampled.
That is a small sample, not a workload.

This file was checked against the sources by a second engineer; the changes and their evidence are in the last
section, "Verification (source check)". The check added 18 real positions (rows 16 to 33 of `fwd_c3_R40.npy` in the
same folder, a second chat prompt; "set B" below) and its own scripts in
`<ref>/scratch/07-output-head-verify/`.

## Sources

Citations are `NAME:lines`.

| Name | File |
| --- | --- |
| PT | `<ref>/transformers/qwen4_moe/modeling_qwen4_moe.py` (byte-identical to transformers main at commit 4d3c8dcf, version 5.28.0.dev0) |
| PTC | `<ref>/transformers/qwen4_moe/configuration_qwen4_moe.py` |
| GU, GL, GS, GC | `<ref>/web/transformers-generation/main-4d3c8dcf/` `utils.py`, `logits_process.py`, `stopping_criteria.py`, `configuration_utils.py` (transformers `src/transformers/generation/` at the same commit; `v5.8.0/` beside it has the same processor order) |
| VM, VD, VH, VO | `<ref>/web/vllm-qwen4/` `vllm_models_qwen4_exp_nvidia_mtp.py`, `..._nvidia_model.py`, `..._nvidia_hyperconnection.py`, `..._nvidia_ops_hc.py` (vLLM at commit 2dcc6d11; a file name is the repository path with `/` written as `_`) |
| VN | same folder, `vllm_kernels_triton_fused_pre_fc_norms.py` |
| VS, VB | same folder, `vllm_v1_worker_gpu_spec_decode_target_dependent_ar_speculator.py`, `vllm_v1_worker_gpu_spec_decode_speculator.py` |
| VC, VK | same folder, `vllm_v1_worker_gpu_spec_decode_mtp_config.py`, `vllm_v1_worker_gpu_spec_decode_mtp_speculator.py` |
| VP, VQ, VL | same folder, `vllm_v1_worker_gpu_sample_sampler.py`, `vllm_v1_worker_gpu_sample_penalties.py`, `vllm_model_executor_layers_logits_processor.py` |
| SG | `<ref>/web/sglang-main/src/python/sglang/srt/` (SGLang main, downloaded by another task): `models/qwen4_exp_mtp.py` and `models/qwen4_exp.py`, cited by file name; `sampling/penalties.py`, `sampling/sampling_pipeline.py`, `layers/sampler.py`, `speculative/eagle_worker_v2.py`, cited with their folder |
| TM, TG, TV, TC | `<ref>/web/transformers-mtp-07verify/` `modeling_layers.py`, `generation_candidate_generator.py`, `conversion_mapping.py`, `cache_utils.py` (transformers `src/transformers/modeling_layers.py`, `generation/candidate_generator.py`, `conversion_mapping.py`, `cache_utils.py` at the same commit 4d3c8dcf: the library's PyTorch MTP module and its use in `generate`) |
| TF | `<ref>/web/transformers-mtp/configuration_utils.py` (transformers `src/transformers/configuration_utils.py`, same commit, downloaded by another task) |
| TD | `<ref>/web/pytorch-docs/torch__torch_docs.py` (the documentation strings of torch v2.8.0, `torch/_torch_docs.py`) |
| LC, LS, LH | `<ref>/llama.cpp/src-models/qwen4exp.cpp`, `<ref>/llama.cpp/common/speculative.cpp`, `<ref>/web/llama.cpp-server/common_common.h` |
| LP | `<ref>/web/llama.cpp-sampler-07verify/src_llama-sampler.cpp` (llama.cpp `src/llama-sampler.cpp` at commit 8b8662c3) |
| BA | `<basalt>-0.7.1/` + the path given |
| ST | `<dev>/Strata/` + the path given |
| CK | `<models>/RadixArk-Qwen4-35B-A3B-NVFP4/` + the file given |

Symbols: H = 2048 (hidden), S = 4 (streams), D = S*H = 8192 (width of the residual), R = 256 (low rank),
V = 248320 (vocabulary), eps = 1e-6. An index into a D-wide vector is `k = s*H + i` (stream s outer, hidden i inner;
PT:1515, PT:1665). `bf16(v)` = v rounded to bfloat16, `norm2(v) = sqrt(sum v^2)`, `norm1(v) = sum abs(v)`,
`sigmoid(v) = 1/(1+exp(-v))`, `silu(v) = v*sigmoid(v)`.

## 1. What this part does and where it sits

The output head turns the residual left by layer 40 (4 streams of 2048 values per token) into one 2048-vector with
the final hyper-connection mixer, which contains the model's only final normalisation, and multiplies it with
`lm_head` (248,320 x 2048, no bias) to get one logit per vocabulary entry. The sampler turns the logits into the next
token: by default top-k 20, then top-p 0.95, at temperature 1.0, stopping on `<|im_end|>` or `<|endoftext|>`. The MTP
module is a separate one-layer drafter in the same checkpoint: from the same 8192-wide residual at position p and the
token at p+1 it predicts the token at p+2 through the same `lm_head`, so that several tokens can be checked in one
pass of the main model.

```
x_t -> embed -> layers 0..39 -> X_t [8192] --+-> final mixer -> h_t [2048] -> lm_head -> z_t [248320] -> sampler -> x_{t+1}
                                             |
                                             +-> MTP cell t (X_t, x_{t+1}) -> MTP mixer -> lm_head -> draft of x_{t+2}
```

There is no tensor named `norm` after the last layer: the checkpoint has only `hyper_connection_mixer.*` between
`layers.39` and `lm_head` (`docs/spec/tensors-main.tsv`). SGLang calls the mixer step its final norm (SG `qwen4_exp.py`:2436-2441).

## 2. Config values

`CK config.json`, key path and value:

| Key | Value | Used here for |
| --- | --- | --- |
| `text_config.vocab_size` | 248320 | V |
| `text_config.hidden_size` | 2048 | H |
| `text_config.hc_count` | 4 | S, and the divisor inside the mixer |
| `text_config.hc_lowrank` | 256 | R |
| `text_config.rms_norm_eps` | 1e-06 | eps of every RMS norm in this part |
| `tie_word_embeddings`, `text_config.tie_word_embeddings` | false, false | head and embedding are separate tensors (section 3.4) |
| `text_config.dtype` | "bfloat16" | dtype the reference computes in |
| `text_config.bos_token_id`, `eos_token_id`, `pad_token_id` | 248044, 248044, null | replaced for generation by `generation_config.json` |
| `text_config.mtp_num_hidden_layers` | 1 | number of MTP layers (PTC:171-173, VM:198); in transformers also the number of drafts per round (TG:1530-1532) |
| `text_config.mtp` | `{"hybrid": true, "layer_types": ["full_attention"], "mtp_use_hidden_state_from_layer": null, "num_hidden_layers": 1, "rope_theta": 10000000}` | `layer_types`: "full_attention" is read as indexed (QSA) attention (PTC:175-183, VM:253-261). The other keys are read by no source listed above |
| `text_config.mtp_use_dedicated_embeddings` | false | read by no source listed above; agrees with the checkpoint (no `mtp.embed_tokens`) |
| reused by the MTP layer | `num_attention_heads` 16, `num_key_value_heads` 2, `head_dim` 256, `indexer_n_heads` 4, `indexer_kv_heads` 1, `indexer_head_dim` 128, `indexer_budget` 2048, `indexer_compress_ratio` 4, `num_experts` 256, `num_experts_per_tok` 8, `moe_intermediate_size` 512, `shared_expert_intermediate_size` 512, `hidden_act` "silu", `rope_parameters.rope_theta` 10000000, `partial_rotary_factor` 0.25 | same meaning as in the main layers |
| `text_config.norm_topk_prob` | absent (class default true, PTC:164) | MTP router |
| `text_config.ple_layer_ids` | [2] | the MTP layer has no PLE (transformers empties the list in the MTP's config, TF:1643-1645; it is layer index 40 in vLLM, VM:253-261, VD:289-304; SGLang empties the list, SG `qwen4_exp_mtp.py`:46-49) |
| `quantization_config.ignore` | contains `lm_head`, `model.language_model.embed_tokens`, `model.language_model.hyper_connection_mixer*`, `mtp*` | these are BF16 in the file |
| `transformers_version` | "5.8.0.dev0" | |

`CK generation_config.json`, the whole file:

```
{"bos_token_id": 248044, "do_sample": true, "eos_token_id": [248046, 248044], "pad_token_id": 248044,
 "temperature": 1.0, "top_k": 20, "top_p": 0.95}
```

Keys not in the file take the library defaults (GC:607-650): `repetition_penalty` 1.0 (off), `min_p` none (off),
`typical_p` 1.0 (off), `no_repeat_ngram_size` 0, `max_length` 20. Priority: call arguments, then this file, then the
library defaults (GU:2095-2135).

Token ids (`CK tokenizer_config.json`): 248044 `<|endoftext|>` (pad), 248045 `<|im_start|>`, 248046 `<|im_end|>` (eos);
`bos_token` null.

Recommended request settings outside the checkpoint files (`CK README.md`:120 and the SGLang cookbook,
`<ref>/web/sglang-main/src/docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx`:484-523): thinking
`temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0`; thinking off
`temperature 0.7, top_p 0.80, top_k 20, min_p 0.0, presence_penalty 1.5, repetition_penalty 1.0`. So temperature other
than 1 and a presence penalty are regular cases, not corner cases.

## 3. Tensors

All tensors of this part are BF16 (2 bytes per value, read as uint16 `b`, value = float32 with bit pattern `b << 16`).
`[a, b]` shapes of matrices are `[output, input]` (torch `nn.Linear`): `y[o] = sum_i W[o, i] * x[i]`.
"@" is the absolute byte offset in the file (`docs/spec/tensors-main.tsv`).

### 3.1 Output head

| Checkpoint name | Shape | Bytes | File @ offset | Meaning and index |
| --- | --- | ---: | --- | --- |
| `model.language_model.hyper_connection_mixer.hc_norm.weight` (w_n) | [8192] | 16,384 | model-00010 @1020025544 | RMS-norm gain minus one, index `s*H+i`. Gain = 1 + w_n |
| `model.language_model.hyper_connection_mixer.input_mix_weight_down.weight` (Wd) | [256, 8192] | 4,194,304 | model-00010 @1020041928 | axis 0 = low-rank output r, axis 1 = input `s*H+i` |
| `model.language_model.hyper_connection_mixer.input_mix_weight_up.weight` (Wu) | [8192, 256] | 4,194,304 | model-00010 @1024236232 | axis 0 = output `s*H+i`, axis 1 = input r |
| `lm_head.weight` (L) | [248320, 2048] | 1,017,118,720 | model-00010 @2906824 | axis 0 = token id (output), axis 1 = hidden i (input). No bias (PT:2600) |
| `model.language_model.embed_tokens.weight` (E) | [248320, 2048] | 1,017,118,720 | model-00006 @2386764 | axis 0 = token id, axis 1 = hidden. Used by the MTP for one row per cell; not the same values as L |

The final mixer has no `block_inject_weight` (it does not write back; PT:1503 with `use_combine=False`, PT:1595).

### 3.2 MTP module

31 tensors, 1,717,249,536 B (1.599 GiB), all BF16 (`CK README.md`:95 states they are the source values unchanged).
File is model-00010 unless marked (11) = model-00011.

| Checkpoint name | Shape | Bytes | @ offset | Meaning |
| --- | --- | ---: | --- | --- |
| `mtp.pre_fc_norm_embedding.weight` (w_e) | [2048] | 4,096 | 1678602952 | gain minus one of the norm on the token embedding |
| `mtp.pre_fc_norm_hidden.weight` (w_h) | [8192] | 16,384 | 1678607048 | gain minus one of the norm on the residual, index `s*H+i` |
| `mtp.fc_embedding.weight` (Fe) | [2048, 2048] | 8,388,608 | 1581423816 | projects the normed embedding |
| `mtp.fc_hidden.weight` (Fh) | [2048, 2048] | 8,388,608 | 1589812424 | projects each normed stream, the same matrix for all 4 |
| `mtp.layers.0.attn_hyper_connection.hc_norm.weight` | [8192] | 16,384 | 1606671560 | as w_n |
| `mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight` | [256, 8192] | 4,194,304 | 1606687944 | as Wd |
| `mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight` | [8192, 256] | 4,194,304 | 1610882248 | as Wu |
| `mtp.layers.0.attn_hyper_connection.block_inject_weight.weight` | [4, 8192] | 65,536 | 1606606024 | axis 0 = stream s, axis 1 = input `s*H+i` |
| `mtp.layers.0.self_attn.q_proj.weight` | [8192, 2048] | 33,554,432 | 1642951368 | query and output gate of 16 heads x 256: for head h, rows `h*512 .. h*512+255` are the query, rows `h*512+256 .. h*512+511` the gate (PT:1441-1444) |
| `mtp.layers.0.self_attn.k_proj.weight` | [512, 2048] | 2,097,152 | 1624076488 | keys, 2 heads x 256 |
| `mtp.layers.0.self_attn.v_proj.weight` | [512, 2048] | 2,097,152 | 1676505800 | values, 2 heads x 256 |
| `mtp.layers.0.self_attn.o_proj.weight` | [2048, 4096] | 16,777,216 | 1626173640 | output projection |
| `mtp.layers.0.self_attn.q_norm.weight`, `k_norm.weight` | [256] each | 512 each | 1642950856, 1624075976 | per-head norms (gain 1 + w) |
| `mtp.layers.0.self_attn.indexer.index_qk_proj.weight` | [640, 2048] | 2,621,440 | 1621454024 | indexer: 4 x 128 query values, then 1 x 128 key values |
| `mtp.layers.0.self_attn.indexer.q_layernorm.weight`, `k_layernorm.weight` | [128] each | 256 each | 1624075720, 1624075464 | indexer norms |
| `mtp.layers.0.mlp_hyper_connection.hc_norm.weight` | [8192] | 16,384 | 1621437640 | as w_n |
| `mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight` | [256, 8192] | 4,194,304 | (11) 1611661968 | as Wd |
| `mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight` | [8192, 256] | 4,194,304 | (11) 1615856272 | as Wu |
| `mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight` | [4, 8192] | 65,536 | 1621372104 | as above |
| `mtp.layers.0.mlp.gate.weight` | [256, 2048] | 1,048,576 | (11) 1610613392 | router, axis 0 = expert |
| `mtp.layers.0.mlp.experts.gate_up_proj` | [256, 1024, 2048] | 1,073,741,824 | (11) 536871568 | axis 0 = expert; rows 0..511 gate, 512..1023 up (PT:676, PT:698); axis 2 = input |
| `mtp.layers.0.mlp.experts.down_proj` | [256, 2048, 512] | 536,870,912 | (11) 656 | axis 0 = expert, axis 1 = output, axis 2 = input (PT:677) |
| `mtp.layers.0.mlp.shared_expert.gate_proj.weight`, `up_proj.weight` | [512, 2048] each | 2,097,152 each | 1617173704, 1619270856 | shared expert |
| `mtp.layers.0.mlp.shared_expert.down_proj.weight` | [2048, 512] | 2,097,152 | 1615076552 | shared expert |
| `mtp.layers.0.mlp.shared_expert_gate.weight` | [1, 2048] | 4,096 | 1621368008 | gate of the shared expert |
| `mtp.hyper_connection_mixer.hc_norm.weight` | [8192] | 16,384 | 1598201032 | the MTP's own final mixer, as w_n |
| `mtp.hyper_connection_mixer.input_mix_weight_down.weight` | [256, 8192] | 4,194,304 | 1598217416 | as Wd |
| `mtp.hyper_connection_mixer.input_mix_weight_up.weight` | [8192, 256] | 4,194,304 | 1602411720 | as Wu |

The MTP has no embedding and no head of its own: it uses E and L (TM:491-504; VM:95-121, VM:461-469; LC:614-619,
LC:680-682).
Unlike the main model, its routed experts are plain BF16 in two 3-D tensors (the main experts are NVFP4, one set of
tensors per expert).

### 3.3 Measured values

| Tensor | Measured |
| --- | --- |
| L (`lm_head.weight`) | row L2 norm: min 0.3533, 1% 0.5668, median 0.7959, 99.9% 1.0883, max 1.8884. Row L1 norm: median 28.41, max 71.85. Largest abs value 0.3828; per-row largest abs value: median 0.0693. No NaN, no Inf, no all-zero row |
| E (`embed_tokens.weight`) | row L2 norm: min 8.1e-5, median 0.559, max 0.899. Largest abs value 0.2656 |
| w_n (final mixer) | mean 2.367, min -0.535, max 10.125. Gain 1 + w_n per stream: mean [4.289, 1.894, 3.278, 4.008], largest abs [6.6875, 11.125, 8.0625, 10.375] |
| Wd, Wu (final mixer) | Wd: std 0.0459, largest abs 3.328. Wu: mean -0.0173, std 0.1315, largest abs 2.4375 |
| w_e (`mtp.pre_fc_norm_embedding`) | mean -0.856, min -0.910, max -0.471: gains 1 + w_e between 0.09 and 0.53 |
| w_h (`mtp.pre_fc_norm_hidden`) | mean -0.337, min -1.070, max 1.211: some gains 1 + w_h are negative (down to -0.07). Per-stream mean of w_h [-0.175, -0.202, -0.013, -0.958] |
| Fe, Fh | Fe: std 0.0094, largest abs 0.314. Fh: std 0.0191, largest abs 1.219 |
| `mtp.hyper_connection_mixer.hc_norm.weight` | mean 3.181, max 11.0; largest abs gain per stream [12.0, 7.25, 7.97, 8.69] |

Every 1-D weight above is stored as gain minus one: a loader that reads it as the gain is wrong by exactly 1.

### 3.4 lm_head against embed_tokens (measured, all rows)

The class lists `lm_head.weight` as tied to the embedding (PT:2589, PT:2486), which only takes effect when
`tie_word_embeddings` is true; here it is false, and the file holds two tensors. Compared numerically over all
248,320 rows: 0 rows are bitwise equal; 420,007 of 508,559,360 elements are equal (0.083%); cosine between row v of L
and row v of E: min -0.092, median 0.0078, max 0.119. They are independent matrices. The head cannot be read from
the embedding and no byte is shared.

## 4. The math

### 4.1 Final mixer and lm_head (reference: PT)

Input: X, the residual after layer index 39, shape [D], bf16. All steps are per token.

| Step | Formula | Shape | Dtype in PT | Source |
| --- | --- | --- | --- | --- |
| A1 | `x = float32(X)` | [S, H] | fp32 | PT:92 |
| A2 | per stream s: `m_s = (1/H) * sum_i x[s,i]^2`; `n[s,i] = x[s,i] * rsqrt(m_s + eps)` | [S, H] | fp32 | PT:85-89, grouping PT:1500 |
| A3 | `xn[s,i] = bf16( n[s,i] * (1 + float32(w_n[s,i])) )` | [D] | fp32, then rounded to bf16 | PT:95-96, PT:1512 |
| A4 | `d[r] = sum_k Wd[r,k] * xn[k]` | [R] | bf16 linear layer | PT:1513 |
| A5 | `a[r] = silu(d[r] / S)` | [R] | bf16 | PT:1513 |
| A6 | `u[k] = sum_r Wu[k,r] * a[r]` | [D] | bf16 linear layer | PT:1514 |
| A7 | `g[s,i] = sigmoid(u[s*H+i])` | [S, H] | bf16 | PT:1514-1515 |
| A8 | `h[i] = (1/S) * sum_s g[s,i] * xn[s,i]` | [H] | bf16 (product, then mean over the stream axis) | PT:1516-1520; called at PT:1678 |
| A9 | `z[v] = sum_i L[v,i] * h[i]` | [V] | bf16 linear layer, no bias | PT:2600, PT:2684-2687 (text-only class PT:2497, PT:2545-2547) |
| A10 | `z32 = float32(z)` | [V] | fp32 | GU:3261 |

Constants: eps = 1e-6 inside the rsqrt, added to the mean square; S = 4 as the divisor in A5 and A8; the gain is
`1 + w`, never `w`.

"bf16 linear layer": inputs and weights are bf16 and the result is rounded to bf16. The precision of the sum inside is
chosen by the backend, not by PT; the order of the additions is not defined either (in the source check, summing the
2,048 products of one row in fp32 in two different orders moved one bf16 logit by one step). So the reference logits
carry at most 8 significant bits: the step between two
neighbouring values is 0.0625 for 8 <= abs(z) < 16, 0.125 for 16 <= abs(z) < 32, 0.25 for 32 <= abs(z) < 64. Equal
logits (ties) are therefore common in the reference, and its logits are off from the exact dot product by up to half
a step.

Measured on the 34 real positions (`real_h.py`, `ties.py`):
- A1-A9 in float64 without rounding give the logits of task 01's program to 1e-14 (two programs written separately
  from PT) and, for the chat prompt, the same three most likely tokens as Basalt on this machine ("The", "Paris",
  "**": logprob -0.010, -5.07, -5.61 here; -0.023, -4.36, -4.63 from Basalt's 8-bit pack).
- `norm2(h)`: 67.0 to 155.3, median 104.9. `norm1(h)`: 2,192 to 5,101, median 2,964.
- Largest logit of a position: 6.2 to 44.3, median 14.4. Gap between the two largest: 0.058 to 32.1, median 1.1.
  Gap between the 20th and the 21st: median 0.027, smallest 0.0024.
- Rounding to bf16 wherever PT holds a bf16 tensor (A3-A9; sums inside one operation exact) against no rounding:
  logits differ by at most 0.068 (0.044 from the rounded mixer alone); KL between the two distributions at most
  5.7e-4 nats (median 5.4e-5). At 1 of the 34 positions the two largest logits (12.465 and 12.408) round to the
  same value 12.4375: the rounded path has no single argmax there. At 9 of 34 positions values tie on the 20th
  place, and top-k 20 keeps 21 to 23 tokens. The 20 largest rounded logits hold 12 to 20 distinct values (median 17).

vLLM computes the same mixer with fewer rounding points: A5 from the bf16 `d` in fp32, and A7-A8 as one fp32 sum over
the streams with one final rounding to bf16 (VO:96-120, VO:140-175, VH:253-266). Its head is bf16 by default and can
be switched to an fp32 result (VL:92-96, VL:140-182).

### 4.2 From logits to the next token (reference: transformers `generate`)

| Step | What | Source |
| --- | --- | --- |
| B1 | scores `s = z32`, fp32 [V], last position only | GU:3261 |
| B2 | the processors below, each on the output of the one before, in list order | GU:3264, GL:70-98 |
| B3 | sampling: `q = softmax(s)` in fp32, next token = one draw from q. Greedy (`do_sample` false): `argmax(s)`; among equal largest values `torch.argmax` returns the first, which is the lowest token id (TD:6681-6688) | GU:3288-3292 |
| B4 | stop when the new token is in the eos set {248046, 248044}; a finished row gets the pad token 248044 | GS:592, GU:1714, GU:3296-3301 |

Order of the processors, as built by `_get_logits_processor` (GU:1439-1686). Each is present only under its condition.

| Order | Processor | Present if | Formula | Source |
| --- | --- | --- | --- | --- |
| 1 | repetition penalty rho | set and != 1.0 | for every token id c that occurs in the input ids (prompt and generated text; once per id): `s[c] = s[c]*rho` if `s[c] < 0`, else `s[c]/rho` | GU:1495-1504, GL:430-433 |
| 2 | temperature T | `do_sample` and T != 1.0 | `s = s / T` | GU:1641-1642, GL:301-303 |
| 3 | top-k k | `do_sample` and k != 0 | `t` = k-th largest s; `s[v] = -inf` where `s[v] < t`. Values equal to t stay | GU:1645-1648, GL:619-624 |
| 4 | top-p p | `do_sample` and p < 1.0 | sort ascending; `q = softmax(s)` in fp32; `c` = running fp32 sum of q from the smallest, the token's own q included; remove where `c <= 1 - p`; the largest is never removed. The sort is not a stable one: the order of equal values is not defined (TD:9861-9883), see "Ties" below | GU:1649-1652, GL:556-568 |
| 5 | min-p m | `do_sample` and m set | `q = softmax(s)`; remove where `q < m * max(q)`; the largest is never removed | GU:1653-1657, GL:790-806 |

Removed means set to -inf. The repetition penalty leaves out the left-padding tokens of a batch row (GU:1496-1503);
with one unpadded request that changes nothing. Other processors exist and are off by default (GU:1470-1623), in
this order: before 1 the guidance, sequence-bias and encoder-repetition processors; between 1 and 2 the
no-repeat-n-gram, encoder-n-gram, bad-words, minimum-length, minimum-new-tokens, prefix-constraint, forced-bos,
forced-eos, inf/nan-removal, exponential-decay, suppress-tokens and begin-suppress-tokens processors and the caller's
own processors; top-h between 2 and 3 (GU:1643-1644); typical-p, epsilon, eta, watermark and renormalisation after 5
(GU:1658-1686).

With this checkpoint's defaults the list is [top-k 20, top-p 0.95]: no penalty, no temperature step, no min-p.
The same thing in the form an engine needs:

```
T20  = the 20 largest logits and every logit equal to the 20th
q    = softmax over T20 (fp32)
keep = tokens of T20, by q descending, for which (sum of q of the tokens ranked above it) < 0.95
next = one draw from softmax over keep
```

The reference tests `c <= 1 - p` on the fp32 running sum from the smallest side. "Mass ranked above < p" is the same
test in exact arithmetic only; an engine that wants the reference's set where the sum lands on the threshold must
add from the smallest side in fp32 too. On random logits with the reference's order of equal values the two forms
kept the same set in 1,500 of 1,500 cases (source check, `t07_sampler.py`); that torch's fp32 sums come out the
same as numpy's was not run.

Ties. When equal probabilities lie on both sides of the 0.95 boundary, the reference keeps some of the equal tokens
and removes the others, and which ones depends on the order `torch.sort` gives equal values, which torch does not
define (TD:9861-9883). So the reference's `keep` is then not a function of the logits. With bf16-rounded logits that
happens often: at 6 of the 34 real positions (source check, `t07_sampler.py`); with logits not rounded to bf16 at
none of the 34.
Engine rule, so that `keep` is a function of the logits: among equal values the lower token id ranks higher (is kept
first). That is one of the results the reference can produce; it is this spec's choice, not the reference's
(open question 8).

The draw: `torch.multinomial` on the fp32 probabilities with torch's random generator (GU:3290). The sources read
do not define its algorithm (TD:7637-7672 gives only the contract), so an engine reproduces the set `keep` and its
probabilities, not the reference's sequence of random tokens.

Presence and frequency penalties are not transformers processors. The two servers that run this checkpoint define
them, both on the logits before the temperature. `n[c]` = how often token c occurs in the tokens generated so far
in this request (the prompt does not count; inside a verification window the window's tokens before the row count
too).

| | vLLM | SGLang |
| --- | --- | --- |
| frequency penalty f | `s[c] -= f * n[c]` | the same |
| presence penalty q | `s[c] -= q` where `n[c] > 0` | the same |
| repetition penalty rho (formula of processor 1) applies to | tokens of the prompt, and tokens with `n[c] > 0` | tokens with `n[c] > 0` only |
| order | logit bias, repetition, frequency, presence | frequency and presence, repetition, then logit bias |
| source | VQ:143-181; stages VP:71-78, VP:253-275 | SG `sampling/penalties.py`:51-57, :90, :177-180, :417-422, :562-597; stages SG `sampling/sampling_pipeline.py`:1-5, :17-22 |

With the recommended settings (repetition penalty 1.0, no logit bias) the two agree: subtract the presence penalty
from the logit of every token that occurs in the generated text, then continue with processor 2.

### 4.3 The MTP forward (reference: transformers `MtpLayerHC`; the engines differ in M3)

PT itself defines no MTP module and lists `mtp.` keys as ignored on load (PT:1002, PT:2491). The PyTorch MTP is in
the library, at the same commit: `MtpModel` builds one `MtpLayerHC` per MTP layer around the model's own decoder-layer
and norm classes (TM:331-377, TM:448-474), shares the embedding, the head and the rotary table with the main model
(TM:491-504), and the checkpoint's names are mapped onto it (TV:2628-2665: `pre_fc_norm_embedding` -> `enorm`,
`pre_fc_norm_hidden` -> `hnorm`, `fc_embedding` -> `e_proj`, `fc_hidden` -> `h_proj`, `layers.0.*` -> `mtp_block.*`,
`hyper_connection_mixer` as it is). `generate` uses it when `use_mtp` is set (GU:1355; TG:1391-1532). The steps below
are that forward. vLLM (VM:332-416) and SGLang, the server the checkpoint's README uses (SG `qwen4_exp_mtp.py`:110-120,
SG `qwen4_exp.py`:2436-2452), compute the same steps with two differences: step M3 (row M3e) and the position.

One MTP cell c. Inputs:
- `Rin` [D] bf16 = the main model's residual X_c after layer index 39, the vector the final mixer reads, not its
  output (TG:1415, TG:1425-1427; VD:729-735, VD:754-759). In a chained draft step of vLLM and SGLang it is the MTP's
  own R2 of the step before (VM:361-364); transformers has no such step (notes).
- `tok` = the token at position c+1 (TG:1505).
- The position for RoPE: c+1, the position of `tok`, in transformers (TG:1506) and llama.cpp; c, the position of
  X_c, in vLLM, SGLang, Basalt and Strata (VS:352-355, VS:494-499). See the notes.

| Step | Formula | Shape | Dtype | Source |
| --- | --- | --- | --- | --- |
| M1 | `e0 = E[tok, :]` | [H] | bf16 | TM:494, TM:656-657; VM:345-347 |
| M2 | `en[i] = bf16( e0[i] * rsqrt((1/H) sum_j e0[j]^2 + eps) * (1 + w_e[i]) )` | [H] | fp32, rounded to bf16 | TM:343, TM:363, PT:85-96; VN:10-15, VN:105-114, VM:351-357, VM:270-272 |
| M3 | `hn[s,i] = bf16( Rin[s,i] * rsqrt((1/H) sum_j Rin[s,j]^2 + eps) * (1 + w_h[s*H+i]) )`: one mean PER STREAM, as A1-A3 with w_h | [D] | fp32, rounded to bf16 | TM:344-346, TM:364, PT:85-89 |
| M3e | what vLLM, SGLang, llama.cpp and Basalt compute instead of M3: `hn[k] = bf16( Rin[k] * rsqrt((1/D) sum_j Rin[j]^2 + eps) * (1 + w_h[k]) )`: ONE mean over all 8192 values | [D] | fp32, rounded to bf16 | VN:10-15, VN:107-111, VM:273-275, VM:353; LC:329-330; BA `src/models/qwen4exp/decode/mtp/forward.cpp`:38-41 |
| M4 | `e = Fe en` | [H] | bf16 linear | TM:347, TM:363; VM:359 |
| M5 | `f[s,:] = Fh hn[s,:]` for s = 0..3 (same matrix) | [S, H] | bf16 linear | TM:348, TM:365-366; VM:365-367 |
| M6 | `R0[s,i] = bf16( f[s,i] + e[i] )` (weight 1, no injection gate) | [D] | bf16 sum | TM:366; VM:368, VM:385-394, VH:268-293, VO:573-577 |
| M7 | attention hyper-connection on R0: `xa` = A1-A3 with `attn_hyper_connection.hc_norm`; `lo = silu(Wd_a xa / S)`; `ain[i] = (1/S) sum_s sigmoid((Wu_a lo)[s,i]) * xa[s,i]`; `ja[s] = (Wi_a xa)[s]` | xa [D], ain [H], ja [S] | as 4.1 | PT:1506-1521, PT:1555; VD:401-404, VH:183-213, VH:215-251 |
| M8 | `aout = QSA attention(ain)` at the cell's position with the MTP's own cache and `mtp.layers.0.self_attn.*` | [H] | attention spec | PT:1400-1491, PT:1559-1565; VD:413-417 |
| M9 | `R1[s,i] = bf16( R0[s,i] + aout[i] * 2*sigmoid(ja[s]/S) )` | [D] | bf16 | PT:1521, PT:1567-1568; VD:424-426, VO:573-577 |
| M10 | MLP hyper-connection on R1: `xm`, `min`, `jm` as M7 with `mlp_hyper_connection.*` | [D], [H], [S] | as 4.1 | PT:1570; VD:424-426 |
| M11 | `mout = sum over the 8 routed experts e of p_e * expert_e(min) + sigmoid(g . min) * shared(min)`, defined below | [H] | MoE spec | PT:662-747, PT:1571; VD:427-441 |
| M12 | `R2[s,i] = bf16( R1[s,i] + mout[i] * 2*sigmoid(jm[s]/S) )`: the layer's output residual | [D] | bf16 | PT:1521, PT:1573-1574; VM:396-404, VM:416, VO:573-577 |
| M13 | `hm` = A1-A8 on R2 with `mtp.hyper_connection_mixer.*` | [H] | as 4.1 | TM:350, TM:377; VM:277-289, VM:400-404 |
| M14 | `zm[v] = sum_i L[v,i] * hm[i]`: logits for the token at position c+2 | [V] | bf16 linear | TM:500, TM:506-515, TM:601; VM:499-502, VM:461-469 |

M11 in full (the MoE spec has the details; `x = min`):
- `r = G x` with G = `mlp.gate.weight` [256, 2048]; `p = softmax(r)` over the 256 experts; the 8 largest p are the
  routed experts; `p_e = p[e] / (sum of those 8)` (`norm_topk_prob` true).
- `expert_e(x) = Dn_e ( silu(Gu_e[0:512, :] x) * (Gu_e[512:1024, :] x) )` with `Gu_e` = `experts.gate_up_proj[e]`
  [1024, 2048] and `Dn_e` = `experts.down_proj[e]` [2048, 512].
- `shared(x) = Sd ( silu(Sg x) * (Su x) )` with the shared expert's `gate_proj`, `up_proj`, `down_proj`;
  `g` = `shared_expert_gate.weight` [1, 2048].

Notes.
- M7-M12 are the model's own decoder layer (PT:1523-1574) built with the MTP's config and the MTP's weights: layer
  type indexed attention (PTC:175-183), no PLE (TF:1643-1645), 16 query heads and 2 key/value heads of 256, indexer
  4 query heads and 1 key head of 128, 256 experts, 8 per token, intermediate 512, one shared expert.
- The injection gate `2*sigmoid(j/S)` and the mix come from the same normalised vector of the same hyper-connection
  module, as in a main layer (PT:1555-1574, PT:1512-1521).
- M6 is the only place where a block output is added to all streams with weight 1 (TM:366; VH:276-280).
- **M3 against M3e.** transformers builds the norm on the residual as the model's RMS norm with a group size of H
  (TM:344-346), which is one mean per stream, exactly like every other norm on the 8192-wide residual (A2). vLLM builds
  it as a plain RMS norm of width `hc * hidden` (VM:273-275, VN:107-111), SGLang the same; llama.cpp says in a
  comment that it takes one RMS over the whole residual, "not per hc stream (as in the reference MTP)", without
  naming that reference (LC:329); Basalt does the same (BA `src/models/qwen4exp/decode/mtp/forward.cpp`:41); Strata
  has both and one RMS as its default (ST `engine/include/strata/core/mtp.hpp`:68-69). The two are different
  functions: on the 29 real cells the MTP's h differs by 16% (median of the relative difference, largest 50%). No
  source read says which one the weights were trained with, and the measurements below do not separate them (open
  question 9). M3 is the PyTorch library's form and is what this spec specifies; an engine keeps M3e selectable
  until acceptance is measured. Both cost the same.
- **Position.** transformers gives cell c the position of its token, c+1 (TG:1505-1506), as llama.cpp does
  (LS:1947, LS:2157); vLLM, SGLang, Basalt and Strata give it c. Positions enter the layer only through RoPE on
  queries, keys and the indexer's group keys (PT:1335, PT:1349-1351, PT:1452), where scores depend on position
  differences, so for text (consecutive positions) both give the same function in exact arithmetic. With the
  reference's rotary table (angles in fp32, cos and sin rounded to bf16, PT:1085-1091) the logits of the two differ
  by up to 0.004. This spec specifies c+1. A context with images is open question 4.
- **No chaining in transformers.** `MtpLayerHC` returns only the mixer's output hm (TM:377), and `MtpModel` runs
  each of its layers once per round (TM:594-597): with this checkpoint's one layer that is one draft per round
  (TG:1530-1532). Feeding R2 to the same layer again for a second and third draft is what vLLM does (the layer for
  step n is `n mod 1 = 0`, VM:370, VM:385) and what SGLang, llama.cpp, Basalt and Strata do; the PyTorch library does
  not define it. vLLM itself warns that chaining one layer may lower acceptance (VC:94-103).

Checked numerically (first by the spec's author, `mtp_check.py`, with M3e and position c; repeated in the source
check with both forms, `t08` to `t13`): M1-M14 in numpy, float64, on the 29 real residuals of the chat prompt.
Numbers are for M3e and position c unless a form is named. The
attention sees every earlier cell, which is what the indexer selects while a cell sees at most 2,051 cells, itself
included (cell index up to 2050; from 2,052 on it selects 512 groups of 4 plus a tail of up to 3).
- At the three cells that end the prompt the forward gives the right token two positions ahead. Cell 26 (X at the
  line feed, token `<think>`) gives `</think>` with probability 1.00 (both forms). Cell 27 (X at `<think>`, token
  `</think>`) gives "The", the main model's own first token, with 0.98 (M3, position c+1) or 0.96 (M3e, position c).
  Cell 28 (X at `</think>`, token "The") gives " capital", the token Basalt generated second, with 0.99 (both).
- Over all 29 cells the target is in first place in 5 and among the first 20 in 8, with either form. Most cells lie
  in prompt text, which the main model does not predict either (one position ahead it has 6 and 11 on the same text).
- Pairing X_c with x_c instead of x_{c+1} loses these predictions (log-probability of the target -9.9 and -12.4
  instead of -0.04 and -0.01 at cells 27 and 28): the pairing of 4.4 is the right one.
- Position c+1 against c, everything in float64: no logit changes by more than 2.7e-14. With the rotary table
  rounded as in the reference: up to 3.9e-3.
- M3 against M3e on the 29 cells: mean log-probability of the target -10.35 (M3) against -10.15 (M3e), the same 5
  cells in first place. On 50 real cells of three prompts, compared with what the main model predicts for the same
  token (source check, `t11_mtp_m3.py`): KL from the main model's distribution, mean 4.95 (M3) against 5.06 (M3e),
  median 3.76 against 3.93; same most likely token as the main model in 15 against 14 of 50 cells; M3 has the lower
  KL in 23 of 50 cells. That is no difference. Most of these cells lie in prompt text.
- `norm2` of the MTP's h on the 29 cells (M3e): 106 to 173, median 150 (the main model's h on the same positions:
  median 98.5). A bound for a screened draft head has to use the MTP's own norm.

### 4.4 What it predicts and how engines draft with it

Cell c pairs the residual at position c with the token at position c+1 and predicts the token at position c+2
(TG:1462-1467, TG:1505; VS:352-355; BA `include/basalt/models/qwen4exp/decode/mtp.hpp`:3-6; LS:1947).

One round as transformers runs it, after the main model has produced X_p and the token x_{p+1} was chosen:

```
draft:  cell p   in: (X_p, x_{p+1})        out: d_1 = draft of x_{p+2}
verify: the main model reads [x_{p+1}, d_1] at positions p+1, p+2 in one pass; row 0 gives y_0 for position p+2,
        row 1 gives y_1 for position p+3; the pass yields y_0, and also y_1 if d_1 was accepted
```

One round with a chain of n drafts, as vLLM, SGLang, llama.cpp, Basalt and Strata run it (not defined by the PyTorch
library, 4.3 notes):

```
step 0: cell p   in: (X_p, x_{p+1})        out: d_1 = draft of x_{p+2}, residual R2_p
step j: cell p+j in: (R2_{p+j-1}, d_j)     out: d_{j+1} = draft of x_{p+2+j}, residual R2_{p+j}      j = 1 .. n-1
verify: the main model reads [x_{p+1}, d_1, .., d_n] at positions p+1 .. p+1+n in one pass; row j gives the
        token y_j for position p+2+j; drafts are accepted while y_j == d_{j+1}; the pass yields 1 + accepted tokens
```

The MTP attends over its own cells, so every context position needs a cell made from the real X: cells written by
chained steps (made from R2, not X) are temporary.

One chain run on the CPU (`mtp_check.py`, repeated in `t09_mtp_numbers.py`; M3e, position c), started at the real
cell 28 = (X_28, "The"): step 0 drafts " capital" (probability 0.99), step 1 " of" (0.97), step 2 " capital" again
(0.55), step 3 " of" (0.89). The first two drafts continue the sentence; from the third on the chain repeats itself.
One example gives no rate. It fits vLLM's warning about chaining a single layer (VC:94-103) and the reported 2.4 to
2.9 tokens per pass with 3 drafts.

| Engine | How it uses the MTP | Source |
| --- | --- | --- |
| transformers (`generate` with `use_mtp`) | After each main pass the MTP runs M1-M14 over the rows the main model just validated (all prompt rows after the prompt pass), with the token ids and the position ids shifted right by one against those rows, and computes logits for the last row only. One draft per round (one MTP layer). The draft logits go through the main model's logits processors with the whole text as history; the draft is `argmax`, or one draw from the softmax when sampling. Verification: every row's logits go through the processors with that row's own prefix; token match when greedy, speculative sampling when sampling (section 6); tokens after an eos or past the length limit are dropped. Batch size 1 only | TG:1462-1467, TG:1505-1522, TG:1530-1532, TM:594-621, GU:4124-4126, GU:4133, GU:4161, GU:4165-4180, TM:524 |
| vLLM | Each round first runs the MTP over all rows of the main model's batch (token ids shifted by one, positions copied), which rewrites the cells of the accepted positions from real residuals and gives d_1 at the last valid row; then n-1 chained steps, position +1 each. Drafts are sampled with the temperature only, or by argmax; sampled requests are checked by rejection sampling. Recipe for this model: 3 drafts, QSA indices selected at step 0 and reused by the later steps. It warns that chaining one layer may lower acceptance. Optional FP8 or NVFP4 copy of the head for drafts only | VS:155-270, VS:483-499, VS:598-616, VS:641-689, VB:610-657, VB:729-735, VK:31-63, VM:304-314, VC:94-103, `recipes_models_Qwen_Qwen4-35B-A3B.yaml`:66-79, `docs_features_speculative_decoding_mtp.md`:77-85 |
| SGLang | `--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4` (3 steps, top-k 1, 4 draft tokens in SGLang's own counting). Reported accept length (tokens per verification pass, target token included) on this checkpoint: 2.88 on GSM8K, 2.42 on Terminal-Bench 2.1; 3.30 to 3.49 on synthetic repetitive prompts | `CK README.md`:110-113, `CK README.md`:132; cookbook (path in section 2):177-231 |
| llama.cpp | Runs a catch-up MTP decode on every main batch so its cache covers all positions; keeps one pending residual row per sequence; its draft sampler is top-k 10 alone: the draft is the token that sampler draws when the caller asked for the draft distribution, its most likely token otherwise; the chain stops when the most likely token's probability is below `p_min` or at `n_max`; after verification the pending row is row `min(accepted, rows-1)` of the batch. Uses position p+1 for cell p | LS:1947-1950, LS:1994-2000, LS:2150-2170, LS:2324-2342, LS:2337-2383, LS:2411-2431 |
| Basalt | Catch-up cells run only up to the K/V append; the full layer runs for the one row that starts the chain; chains up to 16. Draft logits come from the main int8 head: the rows of a draft vocabulary when the pack carries one (read from the main head through a map), all rows otherwise; its documentation says the published int8 pack drafts over the whole head. The 2-bit copy with a fixed margin (section 8) exists only for Q5_K and Q6_K heads and for Q8_0 heads of width 2560, not for this model's head. Optional for this model (`--drafter mtp`); the default drafter on one card is DFlash 2 | BA `src/models/qwen4exp/decode/mtp/forward.cpp`:49-58, BA `src/models/qwen4exp/decode/mtp/graphs.cpp`:35-47, BA `include/basalt/models/qwen4exp/decode/mtp.hpp`:43-45, BA `src/models/qwen4exp/decode/mtp/head.cpp`:12-27, :171-189, BA `docs/models/qwen4-35b-a3b.md`:62, :90-95 |
| Strata (sister model) | The forward of 4.3 with M3e and position c, up to 3 drafts, 2.4 to 3.2 tokens per pass; its probe accepted 0.89 / 0.86 / 0.85 of greedy drafts at steps 1 to 3 | ST `engine/include/strata/core/mtp.hpp`:3-11, ST `docs/HOW_IT_WORKS.md`:43-44 |

## 5. Decode form

State needed to process token t after all tokens before t.

### 5.1 Final mixer and head

No state. A1-A9 are a pure function of X_t. Per token: read X_t [D] (16,384 B as bf16), write h_t [H] (4,096 B as
bf16) and, if the whole logit vector is materialised, z_t [V] (993,280 B as fp32).

### 5.2 Sampler

| State | Contents | Bytes | Update per token |
| --- | --- | --- | --- |
| token history | ids of the prompt and of the generated tokens; needed only while a penalty is active. As counts: a prompt mask of V bits and a count per generated id | 4 per token, or 31,040 for the mask plus the counts | add x_{t+1} |
| random numbers | seed and the index of the token being drawn | 16 | index + 1 |
| finished | set when x_{t+1} is 248046 or 248044 | 1 | |

At the checkpoint defaults (no penalty) the history is not read.

### 5.3 MTP

| State | Contents | Shape and bytes | Update |
| --- | --- | --- | --- |
| pending residual | X_p of the last accepted position p (the vector A1 reads; no extra compute, VD:754-759) | [D], 16,384 B as bf16 | after each main pass: X of the last accepted row |
| pending token | x_{p+1} | 4 B | after each main pass |
| MTP attention cache | per cell c: keys [2, 256] and values [2, 256] of `mtp.layers.0.self_attn`, the keys rotated for the cell's position (c+1 in this spec, 4.3) | 1,024 values per position: 2,048 B as bf16, 1.0 GiB at 524,288 positions | cell c is written at slot c; a cell made from a real X replaces a cell a chained step wrote there |
| MTP indexer state | one compressed key [128] per group of 4 cells, plus the unfinished group (up to 3 cells with their RoPE terms) | 128 values per 4 positions | PT:1295-1362, attention spec |
| chain scratch | R2 of the previous chained step | [D] | overwritten per step |

Update, after the main pass at position p and the choice of x_{p+1}:

```
cell p, always:        M1-M7 on (X_p, x_{p+1}); then the cell's key, value and indexer key from ain_p (attention spec)
cell p, when drafting: M8-M14 -> d_1, R2_p
chained cells p+j:     M1-M14 on (R2_{p+j-1}, d_j) -> d_{j+1}, R2_{p+j}        (temporary cells; engines only, 4.3 notes)
```

A cell's key and value depend only on that cell's own input (M1-M7), not on other cells. A cell that only has to exist
for later attention can therefore stop after the append; only the cell that produces a draft needs M8-M14. This
follows from the layer having one attention block; Basalt does it (BA
`src/models/qwen4exp/decode/mtp/forward.cpp`:49-58). transformers runs M1-M13 for every catch-up row and only skips
the head for all but the last (TM:599-601); the result is the same (source check, `t08_mtp_forms.py`: 28 cells
appended only, then the full cell 28, against all 29 cells run in full: identical).

In the indexer's group arithmetic the two PyTorch implementations do not count alike: vLLM counts MTP cell j as
context slot j; transformers shifts the MTP's cache by one (TC:2715-2724), so cell j is counted as token rank j+1 and
the first group of 4 holds an empty slot and cells 0 to 2. That changes which cells share a group and matters only
once a cell sees more than 2,051 cells (open question 6). This was read from the code, not run.

Prompt processing: the MTP needs a cell for every prompt position, so the prompt pass must hand over X for every row
(16,384 B per token as bf16) and run M1-M7 plus the append for each.

## 6. Window form

W rows in one pass of the main model: inputs `[x_{p+1}, d_1, .., d_{W-1}]` at positions p+1 .. p+W. Neither the
model nor the reference limits W; 16 is the limit of Basalt's kernels (BA `include/basalt/kernels/gdn_window.hpp`:20,
BA `include/basalt/models/qwen4exp/decode/mtp.hpp`:45), and nothing below depends on it.

Independent per row (no row reads another row's result):
- A1-A9. As matrix products: Wd on [D, W], Wu on [R, W], L on [H, W]. The weights are read once for all W rows; the
  multiply-adds grow with W (head: 508,559,360 * W).
- The processors of 4.2 and the draw, given the row's own history (below) and its own random number.
- In the MTP: M1-M7 and the K/V append of the W catch-up cells.

Chained (row j depends on rows before j):
- Acceptance by token match. `n` = the largest value with `y_j == d_{j+1}` for all j < n. The pass yields
  `y_0 .. y_n`; rows after n are void. The reference uses this rule for greedy decoding (GU:4161). With the random
  numbers keyed as below it gives, for a given seed, the same tokens as decoding without drafts; this is the rule
  this spec specifies.
- Acceptance by speculative sampling: what the reference does instead when it samples and has the draft's logits
  (GU:4133, GU:4469-4534). With p = softmax of the main model's processed logits of row j and q = softmax of the
  draft's processed logits for the same token position: draft d is accepted when a uniform random number in [0, 1)
  is below `p[d] / q[d]`; at the first rejection the token is drawn from `max(p - q, 0)` normalised to sum 1; if
  every draft is accepted, one more token is drawn from p of the last row. Each token then has the main model's
  distribution, but the tokens are not those of a run without drafts with the same seed. vLLM also checks sampled
  requests by rejection sampling (4.4).
- History for penalties: row j's history is the committed text plus the window's tokens `x_{p+1}, d_1, .., d_j`
  (GU:4124-4126; VQ:149-158; BA `include/basalt/kernels/sampler.hpp`:135-151). This is exact for every row that
  ends up being used, because then those drafts were accepted.
- Random numbers: the draw for row j must use the number plain decoding would use for that token. Key the generator
  on (seed, absolute token index), as Basalt does (BA `include/basalt/kernels/sampler.hpp`:56); then y_j does not
  depend on how the text was cut into windows.
- Stop: tokens after an accepted eos are dropped, and tokens past the length limit (GU:4165-4180).
- MTP attention inside the window is causal over the cells, as in any window (attention spec). The draft chain is
  sequential by construction: step j needs d_j and R2 of step j-1.

What must be undone when only the first k rows are kept (k = n + 1):

| Part | Undo |
| --- | --- |
| final mixer, lm_head | nothing: no state |
| sampler | drop y_j for j >= k; the history takes only kept tokens; a generator keyed on the token index needs nothing, a stateful one must be set back to its state after row k-1 |
| MTP pending residual | take X of row k-1 (the last valid row), not of row W-1 (LS:2411-2431) |
| MTP cells | the cell of row j (position p+1+j) pairs that row's X with the token after it: d_{j+1} for j < k-1, the new token y_{k-1} for row k-1. Cells at positions >= p+1+k are void: lower the valid length, they are overwritten when those positions are processed again. A cell of row k-1 written before acceptance (with d_k) is wrong and must be rewritten with y_{k-1}. Cells written by chained steps are always void once the main model has passed their positions |
| MTP indexer state | a compressed group that took in a void cell must be restored (attention spec). Basalt avoids the case by attending over all cells without the indexer (BA `include/basalt/models/qwen4exp/decode/mtp.hpp`:15-17) |

## 7. Cost

### 7.1 Output head as shipped, per pass

| | Bytes | Multiply-adds |
| --- | ---: | ---: |
| final mixer weights (w_n, Wd, Wu) | 8,404,992 | 4,194,304 (Wd and Wu, 2,097,152 each) + 3 * 8,192 element-wise |
| `lm_head` (BF16) | 1,017,118,720 | 508,559,360 |
| weights read, total | 1,025,523,712 (0.9551 GiB) | 512,778,240 |
| state read | 16,384 (X as bf16) | |
| state written | 4,096 (h as bf16) + 993,280 (logits as fp32) per row | |

- This is the answer to "bytes read by the output head per token" without drafting: 1,025,523,712 B, 19.7% of the
  4.84 GiB a token reads as shipped. At 272 GB/s: 3.77 ms (head 3.74, mixer 0.03).
- In a window the weights are read once per pass: per produced token `1,025,523,712 / (tokens per pass)`, for
  example 424 MB at 2.42 tokens per pass.
- Selecting the top 20 of a materialised logit row reads another 993,280 B per row.

### 7.2 Is a two-step head exact?

Yes, with a data-dependent number of rescored rows and a check; no with a fixed number of rows.

Short answer: recomputing, from the full-precision rows, the M rows with the largest upper bounds `up_r` (not the M
largest cheap scores `a_r`) is proven to give the same argmax (K = 1) or the same K largest logits when the
(M+1)-th largest upper bound lies below the K-th largest lower bound, which is `count(C) <= M` below. That is tested
per token, and the full head runs when it fails. With an 8-bit copy, M = 1,024 was enough for K up to 64 at all 34
measured positions (at most 16 rows for K = 1, 428 for K = 20) and at the 18 positions of set B. No M is safe
without the test.

Definitions. `z_r` = the logit of row r from the BF16 row by the engine's exact row kernel (one fixed order of
operations). `a_r` = the score of row r from a low-precision copy `Lq`. `eps_r` = a bound with
`abs(a_r - z_r) <= eps_r` for every row. `lo_r = a_r - eps_r`, `up_r = a_r + eps_r`.

```
1  a_r = Lq[r,:] . h for all 248,320 rows                        (the cheap pass)
2  eps_r from the bound below
3  tau = K-th largest lo_r
4  C   = { r : up_r >= tau }
5  z_r = L[r,:] . h for r in C                                   (BF16 rows, exact kernel)
6  result = the K largest z_r of C, and every row of C whose z_r equals the K-th
```

Claim: the result has the same rows, the same order and the same values as the K largest entries (with ties) of the
full BF16 head run with the same exact kernel. Proof: at least K rows have `z_r >= lo_r >= tau`, so the K-th largest
z is >= tau. A row outside C has `z_r <= up_r < tau`, so it is strictly below the K-th largest z and cannot be in the
list or tie with its last entry. Rows in C carry the exact kernel's values. K = 1 gives the argmax.

Conditions, all needed:
1. The bound holds for every row. For a copy with rounding error `dL = Lq - L`:
   `abs(a_r - z_r) <= e_r * norm2(h)` with `e_r = norm2(dL[r,:])` (Cauchy-Schwarz), and also
   `<= m_r * norm1(h)` with `m_r = max_i abs(dL[r,i])`. Use `eps_r = min(e_r*norm2(h), m_r*norm1(h)) + slack`.
   `e_r`, `m_r` are per-row constants computed once (4 B each per row: 993,280 B per table); `norm2(h)`, `norm1(h)`
   cost 2,048 operations per token. If the cheap pass also rounds h to `hq`, add `norm2(Lq[r,:]) * norm2(h - hq)`.
   `slack` covers the float rounding of both kernels: at most `1.23e-4 * (norm2(L[r,:]) + norm2(Lq[r,:])) * norm2(h)`
   for 2,048 terms summed in fp32 in any order (`n*u / (1 - n*u)` with n = 2048, u = 2^-24, is 1.2209e-4); an
   integer cheap pass has none on its side. For a median row and `norm2(h) = 100` the slack is 0.02 logits.
   `eps_r` itself must be rounded up: `e_r` and `m_r` rounded up when the tables are built, the norms of h computed
   in fp64 (or in fp32 and rounded up); `lo_r` is rounded down and `up_r` up when they are formed.
2. Every row of C is rescored. With a fixed budget of M rows the result is proven for this token only if
   `count(C) <= M`; otherwise run the full head for it.
3. What is applied per row before top-k (logit bias, the penalties of 4.2, temperature) is applied to `lo_r` and
   `up_r` as well. Each of these is non-decreasing in z, so bounds stay bounds.
4. The consumer reads only the list. Top-k 20 followed by top-p, min-p and the draw read only the 20 (4.2). A request
   that needs values outside the list is not covered: `top_k` 0 (top-p over the whole vocabulary), log-probabilities
   normalised over the whole vocabulary, typical-p without top-k. Run the full head for those.

What K is safe:
- The list length K is set by the request: 1 for greedy, `top_k` for sampling (20 by default). Basalt uses 1,
  `top_k` up to 64, and all rows otherwise (BA `docs/precision/qwen38-flash-next.md`:241-245).
- The number of rescored rows `count(C)` has no safe fixed value: it grows when logits are close together (all rows
  if they are all equal). It must be computed per token as above. A fixed margin or a fixed count without the check
  is not exact: Basalt's 2-bit screen with a margin of 4 logits finds the true top 64 in 99.97% to 99.98% of cases
  (BA `docs/precision/qwen38-flash-next.md`:246-248).
- Measured here on the 34 real positions (table "Rows to rescore" below): with an 8-bit copy the proven screen
  rescores at most 16 rows for K = 1, 428 for K = 20 and 956 for K = 64. A budget of 1,024 rows was never exceeded
  for K <= 64. On the 18 positions of set B (source check, `t10_twostep.py`), median / max: int8 with one scale per
  row 2 / 14 for K = 1, 84 / 226 for K = 20, 303 / 688 for K = 64; one scale per 32 columns 1 / 6, 43 / 79,
  154 / 266. The sample is small (open question 2).
- Basalt, sister model with the same vocabulary size, the top 6 bits of its 8-bit head as the screen, real inputs:
  2 rows rescored on average for K = 1, 301 for K = 20, 1,214 for K = 64 (same file, 244-245).

Measured on the real `lm_head` (`screen_err.py`). Bytes = codes plus a 4-byte scale per row, a 2-byte scale per 32
columns or a 1-byte scale per 16 columns. The errors of the integer formats were computed with unrounded fp32 scales,
so the two integer rows with block scales are slightly better here than a stored 2-byte or 1-byte scale would give.
FP8 and NVFP4 follow their formats (NVFP4: block scale rounded to E4M3 against one scale for the tensor).

| Copy | Bytes | Read at 272 GB/s | e_r median | e_r 99.9% | e_r max | e_r / row norm, median | eps at norm2(h) = 100, median row |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 (the head itself) | 1,017,118,720 | 3.74 ms | 0 | 0 | 0 | 0 | 0 |
| int8, one scale per row (amax/127) | 509,552,640 | 1.87 ms | 0.00712 | 0.01519 | 0.03983 | 0.89% | 0.71 |
| int8, one scale per 32 columns | 540,344,320 | 1.99 ms | 0.00441 | 0.00648 | 0.01021 | 0.55% | 0.44 |
| FP8 E4M3, one scale per row | 509,552,640 | 1.87 ms | 0.02101 | 0.02904 | 0.05015 | 2.6% | 2.1 |
| int6, one scale per row | 382,412,800 | 1.41 ms | 0.02915 | 0.06230 | 0.16328 | 3.7% | 2.9 |
| int4, one scale per 16 columns | 286,064,640 | 1.05 ms | 0.06956 | 0.09906 | 0.14679 | 8.7% | 7.0 |
| NVFP4 (16 columns, E2M1 codes, E4M3 block scale) | 286,064,640 | 1.05 ms | 0.07520 | 0.10347 | 0.18721 | 9.5% | 7.5 |
| int4, one scale per row | 255,272,960 | 0.94 ms | 0.12910 | 0.27498 | 0.70972 | 16.2% | 12.9 |

Rows to rescore, `count(C)`, on the 34 real positions (`real_h.py`; cheap pass and rescoring in exact arithmetic,
`eps_r` as in condition 1 with the slack). In all 34 x 7 x 3 cases every row of the true top K was inside C.

| Copy | largest abs(a_r - z_r) | eps_r, median row | K = 1: median / max | K = 20: median / max | K = 64: median / max |
| --- | ---: | ---: | ---: | ---: | ---: |
| int8, one scale per row | 0.34 | 0.76 | 3 / 16 | 124 / 428 | 384 / 956 |
| int8, one scale per 32 columns | 0.089 | 0.48 | 2 / 7 | 58 / 205 | 199 / 404 |
| FP8 E4M3, one scale per row | 0.64 | 2.2 | 22 / 2,117 | 3,378 / 23,580 | 8,464 / 38,510 |
| int6, one scale per row | 1.48 | 3.0 | 210 / 21,678 | 17,214 / 100,627 | 45,270 / 131,829 |
| int4, one scale per 16 columns | 1.47 | 7.3 | 158,585 / 248,320 | 248,307 / 248,320 | 248,317 / 248,320 |
| NVFP4 | 1.74 | 7.9 | 225,781 / 248,320 | 248,312 / 248,320 | 248,320 / 248,320 |
| int4, one scale per row | 5.63 | 13.4 | 248,320 / 248,320 | 248,320 / 248,320 | 248,320 / 248,320 |

At the two positions whose logits would be sampled, K = 20: 70 and 111 rows (int8, scale per row), 40 and 52 (scale
per 32 columns). How many logits lie close to the 20th decides the count: within 1.0 of it are 44 rows (median over
the positions) and at most 261; within 2.0: 113 and 2,408; within 4.0: 889 and 62,349; within 8.0: 32,541 and
247,561. So a proven screen needs intervals of about half a logit, which is 8 bits. With these bounds a 6-bit copy
rescores thousands of rows and a 4-bit copy nearly all of them: below 8 bits a screen works only with a margin,
which is not exact.

- `norm2(h) = 100` is close to the measured median (104.9; 67.0 to 155.3 on the 34 positions). Limits that always
  hold: `norm2(h) < (sqrt(2048)/4) * sum_s max_i abs(1 + w_n[s,i]) = 410.1` (from A2-A8 with the measured gains,
  bf16 rounding aside: each normalised stream has norm below sqrt(2048), each gate is below 1), and
  `norm2(h) >= z_r / norm2(L[r,:])` for any row, for example >= 25.1 when a row of median norm has logit 20.
  The engine computes `norm2(h)` per token, so no assumption is needed at run time.
- The proven interval is wider than the real error. With synthetic h of norm 100 (`bound_check.py`, int8 with one
  scale per row): largest `abs(a_r - z_r)` over all rows 0.14 to 0.22, never above the bound (largest ratio to
  `e_r*norm2(h)`: 0.10). With the real h: largest error over all rows and positions 0.34, against an interval of
  0.76 for a median row. For a dense h the 2-norm bound is the tighter one; for an h with 32 non-zero entries the
  1-norm bound is (ratio 0.53).
- Scales per block tighten the interval (205 against 428 rows for K = 20 above). Basalt's proven screen bounds the
  two unknown low bits of each 8-bit code per block: 1.5 times the block's scale times the sum of abs(h) over the
  block (BA `include/basalt/models/qwen4exp/kernels/q80_vhead.hpp`:8-13).

Cost of the two-step head per pass with the int8 per-row copy: 509,552,640 (codes and scales) + 3 * 993,280 (the
tables e_r, m_r and the slack factor) + 4,096 per rescored row. With 428 rows (the most seen for K = 20): 514.3 MB,
1.89 ms at 272 GB/s, against 1,017.1 MB and 3.74 ms: 503 MB (0.47 GiB, 9.7% of a token's bytes) and 1.85 ms less
per pass. The rescored rows cost little (1,024 rows = 4.2 MB). What matters is the launches of the select and
gather steps, the fall-back rate and, in a window, one cheap pass per row (508,559,360 8-bit multiply-adds each;
the bytes are read once).

What this does not settle:
- "Exact" above means equal to the engine's own BF16 kernel. The reference rounds each logit to bf16 (4.1). If the
  engine's logits are to be bf16-rounded too, round `lo_r` and `up_r` to bf16 before step 3 and the rescored `z_r`
  after step 5: rounding is non-decreasing, so the proof holds for the rounded values, ties included. `count(C)`
  then grows by the rows inside one bf16 step (open question 1). Measured in the source check on the 34 positions
  (int8, one scale per row): 125 / 439 rows for K = 20 and 390 / 978 for K = 64 (median / max) instead of 124 / 428
  and 384 / 956, and the result equalled the bf16-rounded full head's top K with its ties at every position.
- Next to BF16 rows the copy is a second form of the head in memory (0.25 to 0.5 GiB; open question 3). A head
  held as integer codes can be split into bit planes and stay one copy: Basalt screens with the block scales and
  the top 6 bits of its 8-bit codes (BA `include/basalt/models/qwen4exp/kernels/q80_vhead.hpp`:4-13). BF16 values
  do not split that way: as 16-bit fixed point no row keeps its exact values (next point).
- Measured alternative with one copy (`int16_head.py`): the head as 16-bit fixed point, `code = round(L / s_r)`,
  `s_r = amax_r / 32767`, one fp32 scale per row, in a high and a low byte plane (1,018,112,000 B). The high plane
  is the screen (`(256*hi + 128) * s_r`: e_r median 0.00707, max 0.0386; rows to rescore on the 34 positions,
  median / max: 3 / 15 for K = 1, 123 / 432 for K = 20, 375 / 964 for K = 64); both planes give the row's logit.
  That head is not the BF16 head: no row is stored exactly. Its e_r against BF16 is 2.8e-5 (median) and 1.5e-4
  (max), so a logit moves by at most 0.023 (worst row at `norm2(h)` 155.3; 0.003 for a median row at 105); measured
  on the 34 positions at most 0.0012, with the same argmax and the same 20 largest in the same order at all 34.
  For scale: bf16 rounding as in the reference moves logits by up to 0.068 (4.1).

### 7.3 MTP, per use

One step = one cell with M1-M14 (`totals.py`):

| Part | Bytes read | Multiply-adds |
| --- | ---: | ---: |
| one row of E | 4,096 | |
| w_e, w_h, Fe, Fh | 16,797,696 | 20,971,520 (Fe once, Fh four times) |
| attention hyper-connection | 8,470,528 | 4,227,072 |
| q, k, v, o projections and their norms | 54,526,976 | 27,262,976 |
| indexer projection and norms | 2,621,952 | 1,310,720 |
| MLP hyper-connection | 8,470,528 | 4,227,072 |
| router | 1,048,576 | 524,288 |
| shared expert and its gate | 6,295,552 | 3,147,776 |
| 8 routed experts (6,291,456 B each, BF16) | 50,331,648 | 25,165,824 |
| MTP final mixer | 8,404,992 | 4,194,304 |
| one step without the head | 156,972,544 (149.7 MiB) | 91,031,552 |
| `lm_head`, BF16, all rows | 1,017,118,720 | 508,559,360 |
| one step with the BF16 head | 1,174,091,264 (1.093 GiB) | 599,590,912 |

Not in the table: the attention's reads of the MTP cache and its dot products. The indexer lets a cell read at most
2,051 cells: every cell while the cell sees at most 2,051 cells itself included, and 512 groups of 4 plus a tail of
up to 3 beyond that (PT:1184-1247); 2,051 * 2,048 B = 4,200,448 B per step as bf16. Beyond 2,051 cells the indexer
also reads its own compressed keys (128 values per group of 4 cells).

- Whole module resident: 1,717,249,536 B (1.599 GiB), of which the 256 experts 1,610,612,736 B. Dense part
  (everything but the experts): 106,636,800 B.
- A cell that stops after the K/V append (5.3): 32,023,552 B (30.5 MiB) and 28,573,696 multiply-adds when it reads
  the row of E, w_e, w_h, Fe, Fh, the attention hyper-connection without its inject matrix, the k and v projections
  with the key norm, and the whole indexer projection with both indexer norms. Of the indexer projection only the
  last 128 rows (rows 512 to 639, the key part, PT:1330-1331) and of its norms only the key norm are needed: then
  29,926,144 B (28.5 MiB) and 27,525,120 multiply-adds.
- Time to read at 272 GB/s: 0.58 ms per step without the head, 4.32 ms with the BF16 head.
- Three chained steps with the BF16 head: 3,522,273,792 B (3.28 GiB), 68% of what a main-model token reads. The head
  is 87% of a step, so the draft head decides the MTP's cost. With an int8 copy of all rows: 1.86 GiB for three
  steps; with an int8 copy of 40,000 rows (the size of Strata's English draft vocabulary,
  ST `engine/include/strata/core/mtp.hpp`:77-78): 0.67 GiB. Drafts need no exactness:
  the verification decides every token.
- Several rows in one MTP pass (the catch-up over a window) read the dense weights once and up to 8 experts per row.
- What it buys, as reported for this checkpoint with 3 drafts: 2.42 to 2.88 tokens per verification pass
  (`CK README.md`:132).

## 8. Differences seen in llama.cpp, Basalt and Strata

"Optimisation" = worth knowing, same result or a deliberate trade. "Misreading" = would give a different model if
copied for this checkpoint. Where sources disagree, PT decides; for the MTP, which PT lacks, the PyTorch library's
`MtpLayerHC` and `MTPCandidateGenerator` (TM, TG) decide.

### llama.cpp

| What it does | Which | Source |
| --- | --- | --- |
| Treats the final mixer as the result norm; the converter stores each gain as 1 + w | Optimisation. A loader of the raw checkpoint must add the 1 itself | LC:188, LC:373-375, LC:576-583 |
| Down and inject as one matrix product in the layers | Optimisation (the final mixer has no inject) | LC:360-428 |
| `output` is optional; without it the token embedding is used as the head | Misreading for this checkpoint if a converter drops `lm_head`: the two matrices differ (3.4) | LC:194-197 |
| MTP input as one matrix [2H -> H] on `[en ; hn_s]` per stream instead of Fe and Fh | Same sum as M4-M6 up to rounding; fewer launches, but Fe is applied four times | LC:322-327, LC:646-653 |
| MTP norm on the residual as one RMS over all 8192 values (M3e); its comment says "not per hc stream (as in the reference MTP)" and does not name that reference | Differs from the PyTorch library's M3 (one RMS per stream); the same as vLLM and SGLang. Which one the weights expect is open question 9 | LC:329-330; TM:344-346 |
| MTP cell p at position p+1 | The PyTorch library's convention (TG:1505-1506) and this spec's; vLLM, SGLang, Basalt and Strata use p. The same function for text in exact arithmetic: RoPE inside the MTP's own cache depends on position differences only (checked on 29 cells: logits equal to 2.7e-14 in float64, up to 0.004 apart with the reference's bf16 rotary table, section 4.3). Not the same when the context holds images (open question 4) | LS:1947, LS:2157; VS:352-355, VS:494-499 |
| MTP draft: the token of a top-k 10 sampler (drawn, or its most likely token, 4.4), chain stops when the most likely token is below a probability floor; several drafts per round from the one layer | Draft policy. The chain is not defined by the PyTorch library (4.3 notes) | LS:1994-2000, LS:2324-2342 |
| Sampler order penalties, dry, top-n-sigma, top-k, typical-p, top-p, min-p, xtc, temperature; own defaults top_k 40, top_p 0.95, min_p 0.05, temp 0.8; penalties over the last 64 tokens | Misreading of the reference order when T != 1 or a penalty is on: top-p and min-p then see the untempered distribution, and the penalty window differs. At T = 1 with equal parameters and no penalty the kept set is the reference's, except on a tie at the k-th place: its top-k cuts to exactly k tokens (LP:322-339) where transformers keeps every token equal to the k-th. Its top-p keeps tokens by descending probability until the sum reaches p, the crossing token included, which is the reference's rule (LP:1563-1590) | LH:237-247, LH:268-277 |

### Basalt

| What it does | Which | Source |
| --- | --- | --- |
| Stores the head only as int8 rows with one fp32 scale per row (amax/127) and rounds h too (W8A8) | Optimisation that changes every logit: half the bytes, one copy, not the BF16 head. Whole pack against BF16: KLD 0.0721, top-1 93.71% (all rounded parts together) | BA `docs/model-file/qwen4-35b-a3b.md`:48-49, BA `src/models/qwen4exp/decode/native_head.cpp`:187-195, BA `docs/precision/qwen4-35b-a3b.md`:61 |
| Two-stage verify head with a proof (sister model's 8-bit head, held once as bit planes: block scales and the top 6 bits are the screen, intervals, exact rescoring) | Optimisation, exact against its own 8-bit head, no second copy. The method of 7.2. For this model's pack the int8 head with one scale per row is read whole. Added by the critic: that holds for Basalt's PUBLISHED pack. The pack this machine's server loads was converted from our checkpoint and has no int8 head section: its head is a Q8_0 tensor (32 codes and one fp16 scale per block) held as bit planes, and single-request windows use exactly this two-stage screen (413 MB read instead of 540 MB), while the drafter reads the whole head (`11-basalt-decode.md`, 2.1 and 2.6, from the pack's sections and the engine log) | BA `include/basalt/models/qwen4exp/kernels/q80_vhead.hpp`:4-13, BA `docs/precision/qwen38-flash-next.md`:241-245, BA `src/models/qwen4exp/decode/native_head.cpp`:168-174, :193-195 |
| Screens with a fixed margin: 2-bit copy, 4 candidates per 32 rows, at most 64 rows rescored, margin 5 logits (draft heads in Q5_K or Q6_K and Q8_0 draft heads of width 2560; this model's int8 head of width 2048 has no such copy); margin 4 around the 64th best (sister model's 6-bit head) | Optimisation, not exact. Harmless for drafts; not usable where the output must equal the full head | BA `include/basalt/kernels/head_proxy.cuh`:19-21, BA `src/models/qwen4exp/decode/mtp/head.cpp`:12-27, BA `docs/precision/qwen38-flash-next.md`:246-248 |
| MTP: large projections 8-bit, experts 2-bit, attention over every cell without the indexer (equal to the indexer's choice while a cell sees at most 2,051 cells, itself included), cache as a ring (default window 32,768 cells), draft vocabulary | Optimisations that change drafts only | BA `include/basalt/models/qwen4exp/decode/mtp.hpp`:12-18, :69-70, BA `docs/model-file/qwen4-35b-a3b.md`:51, BA `docs/models/qwen4-35b-a3b.md`:92-95 |
| MTP norm on the residual as one RMS over all 8192 values (M3e); cell p at position p; chains of drafts from the one layer | As vLLM; differs from the PyTorch library in all three (4.3 notes, open questions 4 and 9) | BA `src/models/qwen4exp/decode/mtp/forward.cpp`:38-41, BA `include/basalt/models/qwen4exp/decode/mtp.hpp`:3-6, :43-45 |
| Catch-up cells stop after the K/V append | Optimisation, exact (5.3) | BA `src/models/qwen4exp/decode/mtp/forward.cpp`:49-58 |
| The comment on its MTP forward says "rms_10240", "512 experts, top-10" | Misreading if copied: those are the sister model's sizes. Here 8192, 256, 8 (sections 2, 3.2) | BA `include/basalt/models/qwen4exp/decode/mtp.hpp`:8-10 |
| Sampler chain penalties, top-k, top-a, tfs, typical, top-p, min-p, temperature, xtc, pick; penalty window default 64 | Same remark as llama.cpp's order | BA `include/basalt/kernels/sampler.hpp`:3, BA `docs/configuration/sampling.md`:15 |
| Random numbers keyed on (seed, token index); penalty history per window row | Optimisation worth copying: the output does not depend on drafting ("greedy output is bitwise the same with drafting on or off") | BA `include/basalt/kernels/sampler.hpp`:56, :135-151, BA `docs/models/qwen4-35b-a3b.md`:91-92 |
| MTP is optional; DFlash 2 is the default drafter on one card. RTX 5090 decode tok/s, conversation / structured / prose: no drafter 313 / 313 / 313, MTP 392 / 529 / 346, DFlash 2 445 / 1,080 / 369 | Measurement worth knowing: there the MTP is the weaker drafter | BA `docs/models/qwen4-35b-a3b.md`:62, :119-123 |

### Strata (built for the sister model Qwen3.8-Flash-Next)

| What it does | Which | Source |
| --- | --- | --- |
| The MTP forward of 4.3 with M3e and position c, taken from vLLM and checked by a probe (0.89 / 0.86 / 0.85 of greedy drafts accepted at steps 1 to 3) | Confirms that the engines' form drafts usefully on the sister model; it does not decide between M3 and M3e | ST `engine/include/strata/core/mtp.hpp`:3-11 |
| Option `--mtp-hnorm stream`: the norm on the residual per stream, "as llama.cpp's qwen4exp MTP graph"; the default is one RMS over all four | The option is M3, the PyTorch library's form (TM:344-346); the default is M3e. The llama.cpp copy read here uses M3e (LC:329-330), so the remark does not match that copy. On the real cells of 4.3 the two forms predict almost equally (open question 9) | ST `engine/include/strata/core/mtp.hpp`:68-69 |
| 4-bit draft head and projections (`--mtp-q4`), draft vocabulary (40K tokens for English) | Optimisations for drafts only | ST `engine/include/strata/core/mtp.hpp`:72, :77-78 |
| Output head as 8-bit blocks (Q8_0) | Optimisation that changes logits | ST `docs/NVFP4.md`:44 |
| Lends the head's memory to the prompt pass and reloads the head (median 255 ms) | Optimisation this project's rules exclude (no lending between weights and caches) | ST `docs/PREFILL_HEAD_ALIAS.md`:1-5, :42 |

### vLLM and SGLang against PT

| What | Which | Source |
| --- | --- | --- |
| Mixer with fewer rounding points (silu and the gated mean in fp32) | Numerics only; bit patterns differ from PT | VO:96-120, VO:140-175 |
| Combine of a block output is delayed and fused with the next norm; the combined residual is rounded to bf16 before the norm | Optimisation, same values as the unfused form | VH:268-293, VO:575-577 |
| Head in bf16 by default, fp32 result on request | The fp32 form is closer to the exact dot product than PT's bf16 | VL:92-96, VL:162-177 |
| vLLM sampler: penalties, temperature, min-p, top-k, top-p | Differs from transformers only when min_p > 0 (min-p before top-k and top-p instead of after). Top-k and top-p are computed as in transformers | VP:253-275, `vllm_v1_sample_ops_topk_topp_sampler.py`:255-272 |
| SGLang sampler: penalties, temperature, softmax over the whole vocabulary; then on the sorted probabilities: keep rank < top_k, drop a token when the probability mass ranked above it is > top_p, then min-p | Differs from transformers when top-k and top-p are both on (the checkpoint default): the mass is that of the whole vocabulary, not of the k kept tokens. With M = mass of the k largest and `above` = whole-vocabulary mass ranked above a token: SGLang keeps it if `above <= p`, transformers if `above / M < p`. Without a tie on the k-th value SGLang's set contains the transformers set; they are equal when M is close to 1. A tie on the k-th value is cut by rank instead of kept. On the 34 real positions (T = 1, top-k 20, top-p 0.95; `real_h.py`): M is below 0.99 at 28 (median 0.81, smallest 0.017) and the kept sets differ at 27; at the two sampled positions transformers keeps 1 and 14 tokens, the SGLang rule 1 and 20 | SG `layers/sampler.py`:265, :280-283, :808-827, :829-890 (torch path; the other path asks the FlashInfer library for its "joint" order, :423-428, library not read) |
| SGLang's repetition penalty covers generated tokens only; the additive penalties come before it, logit bias after | Differs from transformers and vLLM when a repetition penalty is set (4.2) | SG `sampling/penalties.py`:417-422, :562-597 |
| vLLM samples drafts with the temperature only | Draft policy. transformers passes the draft logits through all of the main model's processors (TM:613-614) | VB:729-735 |
| MTP norm on the residual as one RMS over all 8192 values (M3e), in both servers | Differs from the PyTorch library's M3 (one RMS per stream, TM:344-346). The MTP's h differs by 16% (median) on the 29 real cells; the predictions measured so far do not separate the two (4.3). Open question 9 | VM:273-275, VN:107-111; SG `qwen4_exp_mtp.py`:87-90, :115 |
| MTP cell p at position p; the one MTP layer run again on its own output residual for the 2nd and 3rd draft | Position: the PyTorch library uses p+1; same function for text in exact arithmetic (4.3). Chain: not defined by the PyTorch library, which drafts one token per round with this checkpoint (TG:1530-1532) | VS:352-355, VS:494-499, VM:361-370, VM:385 |

## 9. Open questions

1. **What "exact" means for the logits.** PT returns bf16-rounded logits from bf16 linear layers whose inner
   precision the backend decides, and rounds inside the mixer at A3-A8 (4.1). An engine cannot match that bit for bit
   from the sources. Choices: (a) fp32 dot products of the BF16 weights, no bf16 rounding of logits; (b) the same
   with the logits rounded to bf16 as PT returns them. They differ whenever two top logits fall into one bf16 step
   (0.125 wide between 16 and 32). Measured on the 34 real positions (4.1): at most 0.068 logits apart; with
   rounding, 1 position has no single argmax and 9 have a tie on the 20th place. (a) has no rounding ties; vLLM
   offers an fp32 head result as an option (VL:92-96). Settles it: a decision by the team, and one PyTorch run of
   this checkpoint that dumps X, h and the logits for a few hundred positions, to see how far (a) and (b) are from
   PT (needs torch and a GPU; not available to this task).
2. **The fall-back rate of the proven two-step head on real requests.** Measured so far: 34 positions of two short
   prompts (7.2), 32 of them prompt positions; with an 8-bit copy at most 428 rows for K = 20 and 956 for K = 64.
   Not known: the counts on generated coding-agent text, on long contexts, with thinking on, and at temperature 0.7
   with a presence penalty. Settles it: h vectors from the engine's first working forward pass over real requests,
   then `real_h.py` on them (100 s on the CPU for 34 positions and 7 formats). That gives the row budget and how
   often the full head has to run.
3. **Which form of the head.** The project rule is one copy of every weight. The choices with their numbers (7.2):
   BF16 only (1,017 MB read per pass, the checkpoint's values); BF16 plus an 8-bit screen copy (514 MB per pass,
   the BF16 result by proof, but 0.51 GB more memory and two forms of one weight); 16-bit fixed point in two byte
   planes (514 MB per pass, one copy, logits within 0.0012 of BF16 on the 34 positions and within 0.023 by proof,
   not the checkpoint's bits); 8-bit rows only, as Basalt (510 MB per pass; the weight rounding alone moves logits
   by up to 0.34 on the same positions). Settles it: the orchestrator's decision; question 2 gives the row budget.
4. **Position of an MTP cell when the context holds images.** The PyTorch library and llama.cpp give the cell
   (X_p, x_{p+1}) the position ids of the token x_{p+1} (TG:1505-1506; all three position rows when they are 3-D,
   TM:659-669); vLLM, SGLang, Basalt and Strata use those of row p (SGLang, prompt path: the draft batch is the main
   batch with the token ids shifted left by one, SG `speculative/eagle_worker_v2.py`:1152-1176, :1278-1299). For
   text the two are the same function in exact arithmetic: positions enter the layer only through RoPE on queries,
   keys and the indexer's group keys (PT:1335, PT:1349-1351, PT:1452), where scores depend on position
   differences, and the check of 4.3 found the logits equal to 2.7e-14. With images the positions are not
   consecutive (PT:2188-2192), so the two are not a constant shift apart there. This spec follows the PyTorch
   library: the positions of the token. Not checked: a context with an image, and whether the engines' convention
   costs acceptance there. Settles it: the check of 4.3 on a prompt with an image, with both conventions.
5. **Is the MTP worth it on this machine, and with which draft head?** Known: 2.42 to 2.88 tokens per verification
   pass with 3 drafts on this checkpoint (README); a step costs 150 MiB plus the head, and the BF16 head makes three
   steps cost 68% of a main-model token (7.3); on an RTX 5090 Basalt's DFlash 2 beats its MTP; the one chain run on
   the CPU was right for two drafts and wrong from the third (4.4). Not known: acceptance per chained step here,
   the best number of drafts, the cheapest draft head that keeps acceptance (8-bit, 4-bit, vocabulary subset).
   Settles it: measuring tokens per second with each on real requests.
6. **MTP attention on long contexts.** Once a cell sees more than 2,051 cells the indexer selects, and the sources
   differ in two ways. (a) Draft steps: vLLM can reuse the QSA indices of step 0 in the chained steps; Basalt
   attends over all cells of a ring window; neither is the plain per-step indexer of PT's layer. (b) Group
   boundaries: transformers shifts the MTP's cache by one, so that MTP cell j is counted as token rank j+1 in the
   indexer's groups of 4 (TC:2715-2724; read from the mask code, not run); vLLM counts it as slot j. Which of these
   keeps acceptance beyond 2,051 cells is not known, and (b) was not checked by running either. Settles it:
   acceptance measured at long context with each; for (b) one PyTorch run of the library's MTP on a context longer
   than 2,051 tokens that dumps the selected indices.
7. **Config keys nobody reads:** `mtp.hybrid`, `mtp.mtp_use_hidden_state_from_layer` (null),
   `mtp_use_dedicated_embeddings` (false), `mtp.rope_theta`. 4.3 does what the PyTorch library and the two servers
   do: last layer's residual (TG:1415, TG:1425-1427), the main embedding (TM:494), the main model's rotary table
   (TM:504) with base 1e7, which is also the value of `mtp.rope_theta`. The check of 4.3 gives the right tokens
   with these. What `hybrid` stands for is not known. Settles it: the model authors' definition, or the original
   training code.
8. **Which sampler rule where the servers differ from transformers.** Settled from the sources: presence and
   frequency penalty (4.2; vLLM and SGLang agree at the recommended settings). Not settled, because the sources
   disagree (section 8): top-p over the k kept tokens (transformers, vLLM) or over the whole vocabulary (SGLang,
   the server the model card's numbers come from); repetition penalty over prompt and generated tokens
   (transformers, vLLM) or over generated tokens only (SGLang). This spec follows transformers. On the 34 real
   positions the two top-p rules keep different sets at 27 (section 8); on generated text it is not measured.
   Also open: the order of equal values inside top-p. transformers leaves it to `torch.sort`, which does not define
   it (4.2, "Ties"); this spec ranks the lower token id first. It matters only for bf16-rounded logits (question 1):
   6 of 34 positions there, none with unrounded logits. Settles it: a decision by the team, with the data of question 2;
   for the tie order, one torch run that shows what `torch.sort` does with equal values on the device in use.
9. **Which norm on the residual the MTP's weights expect (M3 or M3e).** The PyTorch library normalises each stream
   on its own (TM:344-346); vLLM, SGLang, llama.cpp and Basalt take one RMS over all 8192 values, and the acceptance
   numbers reported for this checkpoint (README, SGLang) were measured with that form. Both run with the same
   weights and cost the same. On real cells the MTP's h differs by 16% (median) between them, and the predictions
   do not separate them: on 50 cells the KL from the main model's distribution is 4.95 (M3) against 5.06 (M3e) in
   the mean, the most likely token agrees with the main model's in 15 against 14 cells (4.3). The sample is mostly
   prompt text. Settles it: draft acceptance measured with each form on a few thousand generated tokens of real
   requests (the engine keeps a switch until then), or the model authors' training code.
10. **Whether to chain the one MTP layer.** The PyTorch library drafts one token per round with this checkpoint;
   the 2.4 to 2.9 tokens per pass reported for it come from servers that feed the layer's output residual back in
   for a 2nd and 3rd draft (4.3 notes, 4.4). The chain is an engine convention, defined by vLLM's and SGLang's code
   only. Settles it: acceptance per chained step measured here (part of question 5).

## Verification (source check)

Done on 2026-12-07 by a second engineer who did not write this file. CPU only (numpy, float64 unless said
otherwise); no torch, no GPU, no server was touched, no reference file was run. The scripts are in
`<ref>/scratch/07-output-head-verify/`; the files downloaded for it are in
`<ref>/web/transformers-mtp-07verify/` and `<ref>/web/llama.cpp-sampler-07verify/`
(each with a `SOURCE.txt`). The file as it was before the changes is kept beside the scripts as
`07-output-head.before.md`.

### What was checked and how

1. **Sources first.** Sections 4.1, 4.2, 4.3 and 5 were derived again from PT, GU, GL, TM and TG line by line before
   the spec's version was read, then compared. Every citation in the file was opened. All of them point at what the
   text says; the errors found are in what the first author did not read (the library's own MTP) or in sentences
   without a citation.
2. **Tensors and config.** The 36 tensors of 3.1 and 3.2 against `docs/spec/tensors-main.tsv` and against the
   safetensors headers read directly: names, shapes, dtype, file and offset, 0 mismatches (`t01_offsets.py`). Every
   value of section 2 against `config.json`, `generation_config.json` and `tokenizer_config.json`.
3. **Two programs per step.** One written from this file's text only, one transcribed by hand from the PyTorch
   source into numpy, compared on random inputs and on the real weights read by offset.

| Script | What it compares | Result | Run time |
| --- | --- | --- | --- |
| `t02_head_embed.py`, `t03_small_stats.py` | the measured values of 3.3 and 3.4 | all reproduced | under 1 min each |
| `t04_head_random.py` | A1-A10 from the spec text (`head_spec.py`) against the transcription of PT (`head_pt.py`), random weights, several sizes, with and without bf16 rounding; one token at a time against a whole [batch, tokens] block; seven deliberately wrong variants (gain w, one norm over all 8192 values, the other index order, the divisor S misplaced or missing, sum instead of mean, mean of gates times mean of values) | equal bit for bit with rounding, to 1e-15 without; every wrong variant differs | seconds |
| `t05_head_real.py` | the same with the real mixer and `lm_head` on the 34 real residuals and on random ones; the numbers of 4.1 | equal bit for bit with rounding; the logits of task 01 to 1e-14; all numbers of 4.1 reproduced except `norm1(h)` max (5,101, not 5,102) | 88 s |
| `t06_logits.py` | writes the logits of the 34 positions, unrounded and bf16-rounded, for the tests below | | 70 s |
| `t07_sampler.py` | the processor table of 4.2 and the engine form (`samp_spec.py`) against the transcription of the transformers processors and of the order in which `generate` builds them (`samp_tr.py`): repetition penalty, temperature, top-k, top-p, min-p, random logits with and without ties, and the 34 real positions | table: 900 cases, the kept sets never differ, probabilities to 7e-7; engine form: 1,500 cases, 0 differences when equal values are ordered alike. The reference's kept set depends on the order of equal values in 171 of 900 and 472 of 1,500 random cases with ties, and at 6 of 34 real positions with bf16 logits | 2 s |
| `t08_mtp_forms.py` | the decode form of 5.3 from the spec text (`mtp_spec.py`: one cell at a time with a key/value cache, group keys and a tail) against the full-sequence transcription of PT's layer with vLLM's input fusion (`mtp_pt.py`); the same with the indexer budget lowered to 8 so that the selection is exercised; cells appended only against cells run in full; the 2,051 limit; three deliberate misreadings | 1.8e-13 on hm, 5e-14 on R2, also with selection active; append-only identical; a query that sees 2,051 cells selects all, one that sees 2,052 selects 2,048; Fe and Fh swapped, gain w instead of 1 + w, and M3 against M3e all change hm (1.13, 1.16, 0.04 relative at cell 5) | 14 s |
| `t09_mtp_numbers.py` | every number of 4.3 and 4.4 (M3e, position c), the chain of 4.4 run as 32 cells at once against the decode form, position c against c+1 | all reproduced; chain 3.4e-14; positions 2.3e-14 in float64, up to 3.9e-3 logits with the rotary table rounded as in PT | 15 s |
| `t10_twostep.py` | the two-step head of 7.2 on the real head for the int8 formats and the 16-bit format: the result against the full head's top K with ties, the row counts, on the 34 positions and on 18 more (set B), with and without bf16 rounding | the result equals the full head's top K (rows, order, values) in every case; every table value of 7.2 for these formats reproduced; set B and the bf16 counts are new (7.2) | 38 s per format |
| `t11_mtp_m3.py` | M3 against M3e on 50 real cells of three prompts, against the main model's own prediction of the same token | no separation (4.3, open question 9) | 10 s |
| `t12_mtp_hf.py` | the library's MTP (transcription of `MtpLayerHC` and `MtpModel.forward_layer`, 29 cells at once, position c+1) against the decode form of 5.3 with M3 and position c+1 | 3.2e-13; against M3e and position c the h differs by 16% (median) | 3 s |
| `t13_mtp_hf_numbers.py` | the numbers of 4.3 with the library's form | cells 26 to 28: 1.000, 0.981, 0.992; first place in 5 of 29, top 20 in 8 | 216 s (over the one-minute limit: the whole head 58 times in fp32) |

Not repeated: the rows of the tables in 7.2 for FP8, int6, int4 and NVFP4 copies (only the int8 and 16-bit rows
were run again), `bound_check.py`'s synthetic-h figures, and the byte totals of 7.1 and 7.3 beyond adding them up
again from the tensor list (they add up).

### Changes made, with the evidence

1. **4.3, 8, 9: "PT has no MTP ... the forward below is vLLM's" was wrong as a statement about the reference.**
   The PyTorch library has its own MTP at the commit of PT: `MtpLayerHC` and `MtpModel` (TM:331-377, TM:430-692),
   used by `generate` through `MTPCandidateGenerator` (GU:1355, TG:1391-1532), with this checkpoint's `mtp.*` names
   mapped onto it (TV:2628-2665). 4.3 now gives that forward as the reference and the engines' as the variant.
2. **M3 was given only as one RMS over all 8192 values.** The library normalises each stream on its own: the norm
   is built with a group size of H (TM:344-346, the same class and grouping as A2, PT:85-89). One RMS over all values
   is what vLLM, SGLang, llama.cpp and Basalt do (now row M3e). The note "M3 differs from every other norm on the
   residual: it is not per stream", the Strata row of section 8 ("possible misreading" for the per-stream option)
   and the Strata row of 4.4 were rewritten; open question 9 is new. Evidence that the two differ: `t12` (16%
   median on h); that the data here cannot choose: `t11`, `t13`.
3. **Position of a cell.** The spec used the position of X (c) and recommended it in open question 4. The library
   uses the position of the token, c+1 (TG:1505-1506), as llama.cpp does. 4.3, 5.3, section 8 and open question 4
   now say so; "the two conventions are the same function" is kept for exact arithmetic (`t09`: 2.3e-14) and
   qualified for the reference's bf16 rotary table (3.9e-3 logits).
4. **Chaining.** The note "a chained step n uses the same layer again" and the round scheme of 4.4 read as if the
   chain were part of the model. The library drafts one token per round with one MTP layer and returns only the
   mixer output (TM:377, TM:594-597, TG:1530-1532). 4.3, 4.4 and 5.3 now mark the chain as the engines' convention;
   4.4 has a transformers row; open question 10 is new.
5. **Section 6 had only one acceptance rule and no source for it.** Added: token match is the reference's greedy
   rule (GU:4161); when sampling with draft logits the reference uses speculative sampling (GU:4133, GU:4469-4534);
   per-row penalty history (GU:4124-4126); dropping tokens after eos and past the length limit (GU:4165-4180).
6. **4.4 and 8, Basalt's draft head** ("a draft head over a vocabulary subset, or a 2-bit screen of the whole head
   with at most 64 rows rescored") does not describe this model. The 2-bit copy with the fixed margin exists for
   Q5_K and Q6_K heads and Q8_0 heads of width 2560 only (BA `src/models/qwen4exp/decode/mtp/head.cpp`:12-27); this
   model's int8 head has none, and Basalt's documentation says the published pack drafts over the whole head
   (BA `docs/models/qwen4-35b-a3b.md`:92-95).
7. **4.2, top-p.** Added that the reference's kept set is not a function of the logits when equal values lie on
   both sides of the boundary, because `torch.sort` does not define their order (TD:9861-9883; `t07`: 6 of 34 real
   positions with bf16 logits), with an engine rule and an entry in open question 8; that the threshold test is on
   the fp32 running sum from the smallest side; that `torch.argmax` returns the lowest id among equal maxima
   (TD:6681-6688). "Cannot be reproduced bit for bit" (no source) became "the sources read do not define
   `torch.multinomial`'s algorithm". The list of the other processors was wrong in its grouping ("before 1 and
   between 1 and 2" without saying which) and is now explicit (GU:1470-1623).
8. **"Below 2,051 cells"** (4.3, 7.3, 8) was off by one or vague ("at most about 2,051 cells"). Exact: every cell is
   selected while a cell sees at most 2,051 cells, itself included; from 2,052 on 512 groups of 4 plus a tail of up
   to 3 (PT:1184-1247; `t08`).
9. **7.2 short answer** said "the M best rows", which reads as the M largest cheap scores. The proof needs the rows
   with the largest upper bounds (set C). Added the rounding direction of `lo_r` and `up_r`, the counts on set B and
   the counts with bf16 rounding (`t10`).
10. **llama.cpp rows (4.4, 8).** The draft is not always the top candidate: it is the token the top-k 10 sampler
    draws when the caller asked for the draft distribution (LS:2324-2337). "Same result at T = 1" now carries the
    exception for a tie on the k-th place (LP:322-339). A row for its M3e comment was added (LC:329-330).
11. **Smaller.** `norm1(h)` max 5,101 (was 5,102). Section 6: "W <= 16" is Basalt's kernel limit, not the model's.
    7.3: the cost of an append-only cell included the whole indexer projection while the sentence after it said only
    the key rows are needed; both figures are given now. M11 is written out. Config table: `mtp*` is in the
    quantisation ignore list; the ple row cites the library (TF:1643-1645). 3.2: which rows of `q_proj` are query
    and gate (PT:1441-1444). 4.1: the order of additions inside a bf16 linear layer is not defined either. 5.3 and
    open question 6: the library counts MTP cell j as token rank j+1 in the indexer's groups (TC:2715-2724). New
    source names TM, TG, TV, TC, TF, TD, LP.

### What could not be verified

- Nothing was compared with a PyTorch run: no torch here and no GPU in this task. The 34 (and 18) real residuals
  come from task 01's CPU forward, which is itself not checked against PyTorch. Both programs of each pair were
  written by the same person from the same sources, one from this file and one from the code.
- Which of M3 and M3e the MTP's weights were trained with (open question 9). The library's code says M3; four
  engines and the reported acceptance numbers use M3e; the 50 cells measured do not decide.
- The library's shift of the MTP cache by one in the indexer's group counts was read from `MtpCache` and the mask
  code, not run; it only matters beyond 2,051 cells (open question 6).
- That torch's fp32 softmax and running sum in top-p give the same kept set as the numpy transcription where the
  sum lands within rounding of `1 - p`; what `torch.sort` does with equal values; `torch.multinomial`'s algorithm.
- The MTP with images in the context (open question 4).
- SGLang's FlashInfer sampling path (library not read), as the first author noted.
- The fall-back rate of the two-step head on real requests (open question 2): 52 positions are not a workload.
