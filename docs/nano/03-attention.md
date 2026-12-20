# 03 - DSA: sparse multi-query attention with a lightning indexer (8 mixers)

Spec `03-attention`, written 2026-12-18. Scope: the `*` mixer of the hybrid pattern (8 of the 40 mixers):
`MistralSparseMQAAttention` and `MistralLarge5Indexer` in Mistral's vLLM fork, `build_mqa` and `build_indexer_mask`
in llama.cpp's port. Citation keys: `00-index.md` section 0. Nothing was run.

## 1. What it does

Multi-query attention: 16 query heads of 256 share one key head and one value head of 256. No positional encoding at
all (no RoPE: `nope: "nope"`), no q/k norms, no output gate, no sinks, no soft cap. A DeepSeek-style lightning indexer
scores every earlier token with 4 cheap heads of 128; each query attends only to the 2048 best-scored tokens of its
causal context. **When the context (including the current token) has at most 2048 tokens, every token is selected
and the layer is plain causal MQA**; the indexer keys must still be computed and cached for every token, because
later queries need them.

Each of the 8 attention layers has its own indexer: `dsa.sharing` marks all 8 `*` positions `full` and everything
else `off` (P; V/cfg:618-631 maps full/shared/off to F/S/D per mixer; V/pat:95-113). There is no "shared" layer that
reuses another layer's selection, and no KV sharing (`kv_sharing: null`). Every attention layer has its own wq, wk,
wv, wo and indexer tensors (H).

## 2. Config

| Symbol | Value | Source |
| --- | --- | --- |
| `NQ` query heads | 16 | P `n_heads` |
| `NKV` key/value heads | 1 | P `n_kv_heads`; V/mqa:456-457 requires exactly 1 |
| `D` head width (q, k, v) | 256 | P `head_dim`; `v_head_dim` null, so 256 |
| attention scale | 256^-0.5 = 0.0625 | V/mqa:757; L/nc:291 |
| positional encoding | none (`nope`); `rope_theta` 10000 is used by the vision tower only | P; V/cfg:519-529 requires `nope == "nope"` |
| `TOPK` | 2048 | P `dsa.topk` |
| `NI` indexer heads, `DI` indexer head width | 4, 128 | P `dsa.n_heads`, `dsa.head_dim` |
| indexer rope dims | 0 (`rope_head_dim: 0`, `match_nope: true`) | P |
| indexer norms | LayerNorm with bias, eps 1e-6 (`dsa.norm_eps`) | P; V/idx:606-624 |
| indexer weight scale | 128^-0.5 * 4^-0.5 = 1/sqrt(512) = 0.044194173824159216 | V/idx:625; L/nc:340 |
| `fp8_indexer` | true: q and k of the indexer were FP8 (E4M3, power-of-two scale per 128) in training | P; V/idx:459-464 |
| `fp8_kv_cache` | true: trained with FP8 K and V (power-of-two scale per 128) | P; V/mqa:13-19 |
| `ssmax_scaling` | false | P |

## 3. Tensors (per attention layer; m in 5, 12, 21, 30, 39, 48, 57, 64)

| Tensor | dtype, shape | Meaning |
| --- | --- | --- |
| `layers.m.attention.wq.weight` | BF16 4096 x 3072 | q, rows `h*256 + i` |
| `layers.m.attention.wk.weight` | BF16 256 x 3072 | k |
| `layers.m.attention.wv.weight` | BF16 256 x 3072 | v |
| `layers.m.attention.wo.weight` | BF16 3072 x 4096 | output projection, input index `h*256 + i` |
| `layers.m.attention.{wq,wk,wv,wo}.qscale_weight` | FP32 [out, in/32] | MXFP8 block scales (08 section 4) |
| `layers.m.attention.indexer.q_input_norm.{weight,bias}` | BF16 3072 each | LayerNorm before the indexer query projection |
| `layers.m.attention.indexer.wq_b.weight` | BF16 512 x 3072 | indexer queries, rows `h*128 + i` (h < 4) |
| `layers.m.attention.indexer.wq_b.qscale_weight` | FP32 512 x 96 | MXFP8 block scales (`quantize_indexer_q_projection: true`) |
| `layers.m.attention.indexer.wk.weight` | BF16 128 x 3072 | indexer key (one head) |
| `layers.m.attention.indexer.k_norm.{weight,bias}` | BF16 128 each | LayerNorm of the indexer key |
| `layers.m.attention.indexer.weights_proj.weight` | BF16 4 x 3072 | per-token weights of the 4 indexer heads |

`attention_norm.weight` and the connection logits of the same sublayer belong to the read (01). Reference precision:
wq, wk, wv, wo and indexer wq_b are served as MXFP8 (they have scales); indexer wk and weights_proj are BF16
(V/idx:609-622: `quant_config=None` for `wk_weights_proj`).

## 4. Math

Input `x` [3072] BF16: output of the mixer read of this sublayer (01 section 4.2: `attention_norm` RMSNorm). Token t
at 0-based position p; the sequence so far has positions 0..p.

### 4.1 Projections (V/mqa:796-812; L/nc:285-292)

```
q[h] = (wq x)[h*256 .. h*256+255]      h = 0..15        [16][256]
k    =  wk x                                            [256]
v    =  wv x                                            [256]
```

No norm, no rotation. Append `k`, `v` for position p to this layer's KV cache **before** attending (the current
token attends to itself; V/mqa:531-558 writes the cache, then 560-644 attends).

### 4.2 Indexer key (every token, always) (V/idx:300-361, 657-683; L/nc:326-329)

```
kr      = wk_idx x                                       [128]  (from x, NOT from the LayerNormed q input)
mu      = mean(kr);  var = mean((kr - mu)^2)             FP32
kI      = bf16( (kr - mu) * rsqrt(var + 1e-6) * k_norm.weight + k_norm.bias )
```

Stored in the indexer cache of this layer for position p. FP8 form (reference, `fp8_indexer`): one power-of-two
scale per token key, `s = 2^ceil(log2(max(amax(kI), 1e-10) / 448))`, codes `e4m3(clamp(kI / s, +-448))`, 128 code
bytes + 4 scale bytes = 132 bytes per token (V/idx:93-106, 261-297, 459-464).

### 4.3 Indexer query and head weights (V/idx:657-704; L/nc:338-341)

```
xq      = LayerNorm(x; q_input_norm.weight, q_input_norm.bias, eps 1e-6)      [3072] BF16
qI[h]   = (wq_b xq)[h*128 .. h*128+127]                                         [4][128]
wI[h]   = (weights_proj x)[h] * 1/sqrt(512)                                     [4], raw linear output, no softmax
```

Note the two different inputs: `qI` from the LayerNorm of x (a second norm on top of the RMSNorm of the read), `kI`
and `wI` from x itself.

### 4.4 Index score and selection

For every cached position s <= p:

```
I(t, s) = sum_{h=0..3} wI[h] * relu( qI[h] . kI(s) )
```

This is DeepGEMM's `fp8_mqa_logits` contract (logits = sum over heads of weight times ReLU of the dot product); the
fork passes the per-(token, head) FP8 query scale and the 1/sqrt(512) factor through `wI`, "which is exact since
relu commutes with a positive scale" (V/dg:714-740; V/idx:109-166, 693-704). The per-token key scale multiplies the
dot product likewise. Weights may be negative; ReLU applies to the dot product, not to the weight.

Selection: the indices of the TOPK = 2048 largest `I(t, s)` over s in [0, p] (causal, current token included). With
p + 1 <= 2048 all positions are selected. llama.cpp skips scoring and the mask entirely when the cache holds at most
2048 tokens (L/nc:331-333) and otherwise builds an additive mask from `ggml_top_k` (L/nc:343-349). Order of the
selected set and tie breaking do not matter for the attention result (softmax over a set), except that ties at the
2048th place change which token gets in; unspecified in the reference (kernel-dependent).

### 4.5 Attention over the selected set S(t) (V/mqa:560-644; V/mqa-tri:1-16, 40-60; L/nc:291)

```
for h = 0..15:
    l(s)  = (q[h] . k(s)) * 0.0625                 s in S(t)
    a(s)  = exp(l(s) - max l) / sum exp(...)        FP32 online softmax
    o[h]  = sum_s a(s) * v(s)                       [256]
out = wo [o[0]; ...; o[15]]                        [3072] BF16, the mixer output
```

Standard softmax, no sink, no soft cap (V/mqa:448-449 rejects a soft cap). Invalid (-1) indices are masked.

### 4.6 KV cache formats

| Form | Bytes per token per layer | Layout | Source |
| --- | --- | --- | --- |
| BF16 | K 512 + V 512 = 1024 | `[K (256) | V (256)]` row | V/mqa:1-12, 544-558 |
| FP8 (`fp8_ds_mla`) | 528 | `[K e4m3 (256) | V e4m3 (256) | 4 FP32 scales]`, one power-of-two scale per 128 values: `s = 2^ceil(log2(amax/448))` with amax floored at `448 * scale_floor` (floor 0 here) | V/mqa-fp8:1-77 |
| indexer key FP8 | 132 | 128 e4m3 + one FP32 scale (or 4 equal UE8M0 bytes on SM100) | V/idx:261-297, 459-464 |
| indexer key BF16 | 256 | 128 BF16 | V/idx:459-464 |

Power-of-two scales make the dequantisation exact in BF16 products (V/mqa:16-19). All 8 layers together: BF16 KV +
FP8 indexer = 9,248 B = 9.0 KiB per token, FP8 KV + FP8 indexer = 5,280 B = 5.2 KiB per token (2^20 tokens: 9.0 GiB vs
5.2 GiB).

## 5. Decode form (one new token)

1. Projections 4.1 and indexer key 4.2; append K, V, kI at position p.
2. If p + 1 <= 2048: attend over all p + 1 positions (no indexer query needed; llama.cpp does exactly this).
   Else: indexer query 4.3, scores 4.4 over p + 1 keys (4 dot products of 128 per key), top-2048, attention 4.5.
3. Output projection.

Cost per token and layer beyond 2048 tokens of context: indexer 132 B/token read, attention 2048 x 528 B (FP8) = 1.06
MiB read; below 2048 tokens: the whole cache.

## 6. Window form (W rows, speculative verification or a prompt chunk)

Row r (position p + r) appends its own K, V, kI first; then each row has its own causal range [0, p + r] and its own
top-2048 set. The indexer scores form a W x (p + W) matrix per head; selection is per row. Rejected rows: drop their
cache entries (positions beyond the kept rows are simply overwritten next round; nothing else in the layer has
state).

## 7. Cost (one decoded token, all 8 layers)

| Item | Bytes |
| --- | --- |
| wq + wk + wv + wo | 408 MiB BF16 (about 204 MiB + scales as MXFP8) |
| indexer wq_b, wk, weights_proj, norms | 30 MiB BF16 |
| KV read, context n <= 2048 | 8 x n x 528 B (FP8) or 1024 B (BF16) |
| KV read, context n > 2048 | 8 x (n x 132 B indexer + 2048 x 528 B) |

At 128K context: indexer keys 8 x 128K x 132 B = 132 MiB per token, attention rows 8.3 MiB. The indexer scan, not the
attention, dominates long-context decode.

## 8. Other engines

| Engine | Difference | Effect |
| --- | --- | --- |
| llama.cpp (L/nc:319-350) | indexer skipped while the cache holds <= 2048 tokens; scores through `ggml_lightning_indexer` with the causal mask, `ggml_top_k`, then an additive mask on full attention | Same result; full-attention cost above 2048 tokens (the mask prunes, it does not skip work) |
| llama.cpp | no FP8 indexer or FP8 KV rounding (keys in the cache type) | Slightly different selection near ties vs. an FP8-trained indexer |
| vLLM SM100 | FlashMLA sparse kernels, FP8 KV decode, prefill dequantises FP8 rows into a BF16 workspace | Same math |

## 9. Open questions

1. Whether vLLM selects the FP8 KV cache automatically from `dsa.fp8_kv_cache` or only with `--kv-cache-dtype
   fp8_ds_mla` was not found in the files read (the model card's serve command passes no KV dtype). The model was
   trained with FP8 KV per params.json; BF16 KV is at least as precise. Decide by KLD measurement.
2. The FP8 indexer rounding (q per head, k per token, power-of-two scales) changes scores slightly; a BF16 indexer is
   more precise than training. Only matters beyond 2048 tokens.
3. Tie breaking at the 2048th score is kernel-dependent in the reference; any deterministic rule is acceptable.
4. Whether the current token is always in its own selected set: it is a candidate (range includes p) but can lose to
   2048 better-scored tokens; the reference does not force it in (no special case found in V/idx or V/mqa).
