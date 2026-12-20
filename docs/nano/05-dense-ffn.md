# 05 - Dense FFN (4 sublayers)

Spec `05-dense-ffn`, written 2026-12-18. Scope: the `-` sublayer of the pattern, `ClampedReLU2FeedForward` in
Mistral's vLLM fork. Citation keys: `00-index.md` section 0.

## 1. What it does

A non-gated MLP 3072 -> 12288 -> 3072 with the tanh-clamped squared ReLU. It appears only in the first two and the
last two blocks (sublayers 1, 3, 69, 71; blocks 0, 1, 38, 39), each after a GDP mixer.

## 2. Config

| Name | Value | Source |
| --- | --- | --- |
| hidden width | 12288 | P `hidden_dim` (`intermediate_size` after remap, V/cfg:232) |
| activation | `relu(16 * tanh(x / 16))^2` | P `ffn_type: squared_relu`, `squared_relu_tanh_clamp_scale: 16`; V/mlp:18-39 |
| gate (w3) | none | H: only w1 and w2 exist |
| bias | none | H |

## 3. Tensors (f in 1, 3, 69, 71; stored under the FFN's own sublayer index)

| Tensor | dtype, shape | Meaning |
| --- | --- | --- |
| `layers.f.ffn.ffn.w1.weight` | BF16 12288 x 3072 | up |
| `layers.f.ffn.ffn.w1.qscale_weight` | FP32 12288 x 96 | MXFP8 block scales of w1 (08 section 4) |
| `layers.f.ffn.ffn.w2.weight` | BF16 3072 x 12288 | down |
| `layers.f.ffn.ffn.w2.qscale_weight` | FP32 3072 x 384 | MXFP8 block scales of w2 |
| `layers.f.ffn_norm.weight` | BF16 3072 | RMSNorm of the FFN read |
| `layers.f.ffn_connection.*` | BF16 3 each | read and write logits (01) |

The doubled `ffn.ffn.` in the names is real (H); vLLM maps it to `mlp.` (V/model:259-260).

## 4. Math (V/mlp:72-110; L/nc:239-251)

Input `f` [3072] BF16: the FFN read after the mixer write (01 section 4.4 step 5).

```
h   = w1 f                                  [12288]  BF16 result (MXFP8 x MXFP8 in the reference)
a   = relu( 16 * tanh(h / 16) )^2           FP32, one rounding to BF16 at the end (V/mlp:32-35)
out = w2 a                                  [3072]   BF16 (a is re-quantised to MXFP8 for w2 in the reference)
```

`out` is written to the streams with the `ffn_connection.writer` constants (01 section 4.3).

The clamp bounds the pre-activation softly at +-16, so `a` is in [0, 256) and the squared ReLU cannot explode. For
|h| << 16 it is the plain squared ReLU (`16 tanh(h/16) = h - h^3/768 + ...`).

## 5. Decode and window forms

Rows independent, no state. Per token: 144 MiB BF16 per layer, 576 MiB for all four (6.5 % of a token's bytes as
shipped); about half as MXFP8.

## 6. Other engines

llama.cpp: `build_ffn(..., LLM_FFN_RELU_SQR)` with `relu_clamp = 16` (L/nc:26, 244-249; graph patch llama-graph.cpp:2214-2216, 2334,
`build_relu_clamp`: `relu(limit * tanh(x / limit))` then square); uses the BF16 weights and ignores `qscale_weight`
for BF16 weights (L/conv:105-106).

## 7. Open questions

None beyond the activation rounding point (04 section 9.1, 09).
