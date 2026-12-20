# 07 - MTP draft head (built-in, trained for 3 steps)

Spec `07-mtp`, written 2026-12-18. Scope: the `mtp_*` tensors: one extra decoder block that drafts tokens from the
trunk's last hidden state. Nibbler's counterpart for Qwen4 is the separate DFlash 2 drafter. Citation keys:
`00-index.md` section 0.

## 1. What it does

A sequential multi-token-prediction head (DeepSeek-V3 style, "megatron" norm strategy): it takes the trunk's final
normed hidden state `h` at position t and the embedding of token t+1, mixes them through one linear map, runs one
**single-stream** block (sparse attention + latent MoE with shortcut), normalises, and uses the trunk's own output
matrix to predict token t+2. For more draft tokens the **same module** runs again on its own output and the drafted
token. Trained depth 3 (P `mtp.depth`), so up to 3 drafts per round; the model card serves it with
`"method": "mtp", "num_speculative_tokens": 3` (README:216-223).

## 2. Config (P `mtp`; V/cfg:850-939)

| Name | Value | Meaning |
| --- | --- | --- |
| `n_layers` | 1 | one block |
| `depth` | 3 | one module applied up to 3 times in sequence; vLLM: `n_predict = 1`, `mtp_depth = 3` (V/cfg:887-894) |
| `target_activation_layers` | "-1" | the trunk's final normed output, the vector that feeds the head |
| `norm_strategy` | megatron | separate RMSNorms on the embedding and on `h` before the concat (V/mtp:226-233) |
| `is_moe`, `shortcut_moe` | true, true | the block's FFN is a latent MoE whose routed branch reads the block input (V/cfg:896, 898) |
| `num_residual_streams` | 1 | no wide residual inside the head (V/cfg:897); no `*_connection` tensors (H) |
| `dsa` | topk 2048, 4 x 128 indexer, eps 1e-6, `sharing: null`, `fp8_indexer: true`, **`fp8_kv_cache: false`** | own KV and indexer cache; the KV stays BF16 (V/cfg:902-929) |
| attention, MoE dims | inherited from the trunk | 16 x 256 q heads, 1 KV head, scale 1/16, no RoPE; 512 experts top-10, latent 768, scale 3.16 (V/cfg:866: the draft config is a copy of the trunk's) |

## 3. Tensors (all `mtp_layers.0.*` plus four top-level ones)

| Tensor | dtype, shape | Meaning |
| --- | --- | --- |
| `mtp_norm_e.weight` | BF16 3072 | RMSNorm on the token embedding (mean 0.45 [C1]) |
| `mtp_norm_h.weight` | BF16 3072 | RMSNorm on the trunk hidden `h` (mean 1.68 [C1]) |
| `mtp_linear.weight` (+ `qscale_weight` F32 3072 x 192) | BF16 3072 x 6144 | input map; columns 0..3071 take the embedding, 3072..6143 take `h` |
| `mtp_layers.0.attention_norm.weight` | BF16 3072 | pre-attention RMSNorm |
| `mtp_layers.0.attention.{wq,wk,wv,wo}` (+ qscales) | as trunk DSA (03) | 4096 x 3072, 256 x 3072, 256 x 3072, 3072 x 4096 |
| `mtp_layers.0.attention.indexer.*` | as trunk (03) | own indexer: wk 128 x 3072, k_norm w/b 128, q_input_norm w/b 3072, wq_b 512 x 3072 (+ qscale), weights_proj 4 x 3072 |
| `mtp_layers.0.ffn_norm.weight` | BF16 3072 | RMSNorm before the shared expert |
| `mtp_layers.0.shortcut_moe_pre_norm.weight` | BF16 3072 | RMSNorm on the block input for the routed branch |
| `mtp_layers.0.gate.weight`, `router_biases` | BF16 512 x 3072, F32 512 | router (04) |
| `mtp_layers.0.routed_expert_down_proj` / `_up_proj` / `_norm` | BF16 768 x 3072 / 3072 x 768 / 768 | latent projections (no qscale) |
| `mtp_layers.0.experts.{0..511}.w{1,2}.weight`, `.weight_scale` | U8, MXFP4 as trunk (08) | 512 own experts |
| `mtp_layers.0.shared_experts.w{1,2}` (+ qscales) | BF16 4096 x 3072, 3072 x 4096 | shared expert |
| `mtp_norm.weight` | BF16 3072 | final RMSNorm (mean 2.34 [C1]) |

The head has no embedding or output matrix of its own: `tok_embeddings` and `output` come from the trunk
(V/mtp:303-304, 437-438). Total 1,791 MiB, of which 1,632 MiB are the 512 experts.

## 4. Math, one draft step (V/mtp:167-192, 273-297; L/nc:258-283)

Inputs: `h` [3072] BF16, the trunk's final read after `norm.weight` at position t (the vector the head multiplies;
V/model:826-831, L/nc:202-207 `t_h_nextn = x`) and `tok` = the token at t+1.

```
e     = RMSNorm(tok_embeddings[tok]; mtp_norm_e)                  eps 1e-5
hn    = RMSNorm(h; mtp_norm_h)                                     eps 1e-5 (h is already normed once: normed again)
x     = mtp_linear [e ; hn]                                        [3072]   concat order: embedding first (V/mtp:115, L/nc:276)

a_in  = RMSNorm(x; attention_norm)
r_in  = RMSNorm(x; shortcut_moe_pre_norm)                          routed branch reads the block INPUT x (V/mtp:178, 185)
att   = SparseMQA(a_in)                                            03, with this head's own KV + indexer cache
res   = att + x                                                    (fused add in vLLM: BF16 sum)
f     = RMSNorm(res; ffn_norm)
u     = LatentMoE(shared input f, router input r_in, routed input r_in)    04: routed(r_in) + shared(f)
out   = RMSNorm(u + res; mtp_norm)                                 [3072]
logits = output · out                                              FP32, as the trunk (06)
```

Next draft step (depth 2 and 3): the same module with `h := out` (the normed output of the previous step, the same
vector that gave the logits) and `tok :=` the token drafted from those logits. llama.cpp hands `t_h_nextn` (the
normed output) back the same way (L/nc:202). vLLM's `MistralLarge5MTP.forward` returns the normed `out` and
`compute_logits` applies the head to that same tensor (V/mtp:297, 399-400).

## 5. Alignment and caches

The block attends over earlier positions, so its KV and indexer cache must hold an entry for every earlier
position, computed from that position's `x`. For position p the inputs are (embedding of token p+1, trunk `h` at p):
the standard EAGLE/MTP shift by one. Therefore:

- **Prompt:** after the trunk's prefill, the head runs once over all prompt positions 0..n-2 (shifted tokens, trunk
  hiddens) to fill its caches, and position n-1 needs the first sampled token. vLLM's generic EAGLE proposer does
  this; that file (`vllm/v1/spec_decode/eagle.py`) was **not downloaded or read** for this fork, so the exact
  bookkeeping (which positions are recomputed after a rejection) is an assumption.
- **Each round:** after verification, the head re-runs on the accepted positions with the trunk's hiddens (their
  draft-time cache entries came from draft hiddens and must be overwritten), then drafts.
- No positional encoding (`del positions`, V/mtp:280), so positions only matter through the causal mask and the
  top-2048 indexer.

Cache per token: BF16 KV 1 KiB (K 256 + V 256 BF16) + FP8 indexer key 132 B (03 section 4.6).

## 6. Cost per draft step (bytes read, BF16 as shipped)

| Part | MiB |
| --- | --- |
| `mtp_linear` | 36.0 |
| attention wq/wk/wv/wo | 51.0 |
| indexer | 3.8 |
| shared expert | 48.0 |
| router + latent down/up | 12.0 |
| 10 experts (MXFP4 + scales) | 31.9 |
| **head block total** | **≈ 183** |
| output matrix (shared with trunk) | 1,536 |

The output matrix dominates: every draft step needs the next token's argmax (or a sample), and a full 262,144-row
head costs 8x the block itself. Three drafts read about 5.1 GiB (4.5 of it head) - more than half of one trunk
token (8.68 GiB, 00 section 6). A smaller draft head (top-N vocabulary, FP8 or 4-bit head) would change the
economics; the NVFP4 repack's serving recipe runs MTP at depth 1 only (sojufx README).

## 7. Other engines

- vLLM fork: `MistralLarge5MTP`, loaded as a speculative draft model with the target's embeddings and head
  (V/mtp:300-438). Weight names map `mtp_linear -> eagle_linear`, `mtp_norm -> norm`, `mtp_norm_e/h -> norm_e/h`,
  layer at index `layer_offset + 0` (V/mtp:52-79).
- llama.cpp: `build_mtp` (L/nc:258-283) is the same graph, as a separate `--mtp` draft GGUF (L/nc:193-195); its
  names are `nextn.eh_proj`, `enorm`, `hnorm`, `shared_head_norm`, `ffn_pre_exp_norm` (L/nc:105-108).

## 8. Open questions

1. Prompt-time cache fill and the exact recompute after rejections (section 5): not read in this fork.
2. Acceptance rates at depth 1/2/3 on code: unknown; the model card names "3-token MTP" and multi-token prediction
   "trained from scratch" (README:216, 406) and gives no rates.
3. Whether MXFP8 (vLLM default) or BF16 matters for draft quality: unmeasured; drafts only change speed, not output.
