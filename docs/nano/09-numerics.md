# 09 - Numerics: rounding points, traps, precision plan

Spec `09-numerics`, written 2026-12-18. Collects every place where a port can be "almost right": the rounding points
of the reference (Mistral's vLLM fork on SM100), conventions that differ from Qwen4 (Nibbler's current model), and
what to measure. Each item points to the section that derives it. Citation keys: `00-index.md` section 0.

## 1. Conventions that differ from Qwen4

| # | Mistral 5 Nano | Qwen4 habit to unlearn | Where |
| --- | --- | --- | --- |
| 1 | RMSNorm weights multiply plainly: `x_hat * w` (means 0.4-2.3 [C1]) | zero-centred `x_hat * (1 + w)` | 01 4.2, 08 5 |
| 2 | Norm eps 1e-5 (all RMSNorms, `norm_eps`); GDP L2 norm eps 1e-6 inside the sqrt; indexer LayerNorms eps 1e-6 | eps 1e-6 everywhere | 01, 02 4, 03 4.2 |
| 3 | GDP output: `rmsnorm(o * silu(z)) * w`, gate **before** the norm, SiLU, per head of 64 | norm(o) then gate | 02 step 7 |
| 4 | GDP keys: 3 per head and token, applied sequentially; DV = 64, DK = 128 | 1 key, DK = DV = 128 | 02 4 |
| 5 | No positional encoding anywhere (`nope`) | RoPE on full attention | 03 |
| 6 | One KV head of 256, 16 query heads, scale exactly 1/16, no q/k norm, no output gate | GQA with norms and gate | 03 4.1, 4.5 |
| 7 | Router: sigmoid, bias for the choice only, weights from unbiased scores, x 3.16 | softmax top-k | 04 4.1 |
| 8 | Activation `relu(16 tanh(x/16))^2`, no gate (two matrices per FFN) | SwiGLU (three matrices) | 04, 05 |
| 9 | Routed experts read the residual **before** the mixer (shortcut); shared expert reads after | both read after | 01 4.4, 04 4 |
| 10 | Three residual streams with learned read/write/retention constants | one residual | 01 |
| 11 | Logits in FP32, no soft cap | | 06 |
| 12 | Embedding not scaled, head untied | | 06 |

## 2. Rounding points of the reference, in token order

| Step | Reference | Note |
| --- | --- | --- |
| streams | BF16, `residual_in_fp32` false (V/model:700, 798) | llama.cpp: F32. Open question 01 9.1 |
| read factor | `bf16(sigmoid(rl))` | rounded before use (V/wr:192-196) |
| read mix | FP32 fma over 3 streams, then **rounded to BF16** before the norm | (V/wr:77) |
| read norm | variance FP32, `bf16(x * rsqrt(var + 1e-5) * w)`, weight in FP32, one rounding | fused kernel (V/wr:76-81). The generic vLLM RMSNorm (`routed_expert_norm`, MTP norms, final norm in the unfused path) follows vLLM's usual `bf16(x_hat) * w` convention: normalised value rounded to BF16, then times the BF16 weight. Inferred from V/ln:147 (the Gemma comment names it as the default); the IR implementation was not downloaded |
| read output -> MXFP8 linear | quantised to MXFP8 per 32 inside the same kernel (V/wr:85-101) | for DSA, dense, shared; GDP and router inputs stay BF16 |
| write factors | `2 sig(wl)`, `1 - 0.1 sig(-rt)` in FP32; one FP32 fma; stored BF16 | torch fallback rounds factors to BF16 (V/wr:476-484) |
| MoE output | `routed + shared` in FP32, not rounded before the write | (V/wr:165-173) |
| linears | BF16 x BF16 (GDP, latent, gate), or MXFP8 x MXFP8 (scaled ones), FP32 accumulate, BF16 out | gate: FP32 out (V/moe:307-313) |
| GDP conv | FP32 products in tap order, SiLU, BF16 out | (V/prep:96-110) |
| GDP q, k, g, beta, S | FP32 | beta must be FP32: "in bf16, any beta above ~0.998 rounds to 1" (V/gdp:292, 935) |
| GDP o | BF16 before the gated norm | (V/fla-rec:149-150); open question 02 9.3 |
| GDP gated norm | FP32 inside, BF16 out | (V/ln:346-393) |
| DSA softmax | FP32 online softmax | |
| indexer k | LayerNorm FP32 -> BF16 -> FP8 per token (pow2 scale) | (V/idx:300-361) |
| indexer q | LayerNorm FP32 -> BF16 -> wq_b (MXFP8) -> FP8 per (token, head) | (V/idx:109-166) |
| KV cache | FP8 per 128 with pow2 scale if FP8 cache is on; else BF16 | 03 4.6, open question 03 9.1 |
| expert activation | `relu(bf16(16 tanh(h/16)))^2` -> BF16 (Triton fallback) or FP32 then one rounding (dense/shared kernel) | 04 9.1 |
| expert input | MXFP8 (W4A8 on SM100) | 4-bit activations would add error the reference does not have |
| head | BF16 x BF16, FP32 accumulate, **FP32 out** | (V/logits:163-174) |

## 3. Traps

### 3.1 Residual (01)

1. **Tiny write gains are real.** Gains of 7.7e-9 (layer 0, stream 1) and 3.6e-16 (layer 5 FFN, stream 0) occur
   [C2]. A kernel that skips a stream "because its gain is zero" still has to apply the retention to it.
2. **Read weights are not normalised.** Three independent sigmoids; only their ratios matter because a norm
   follows. Do not softmax them.
3. **Retention multiplies the old stream before the add**, `R = u g + R k`, and k is in (0.9, 1.0): streams decay by
   up to 10 % per sublayer. 72 sublayers of k = 0.9 would leave 5e-4 of the embedding; the model relies on it.
4. **The routed branch reads the pre-mixer streams.** Computing the shortcut read after the mixer write is a silent
   error (output still fluent, KLD worse). Both reads at block start use the same R.
5. **Mixer-only blocks** (8 GDP sublayers before each attention) have no FFN read and no FFN write.
6. Folding the sigmoids at load time (as llama.cpp does) is fine only if the BF16 rounding of the read factor is
   reproduced, or accepted as a (tiny) difference.

### 3.2 GDP (02)

1. **Weight layout is head-major with the update index inside:** wk row `(h*3 + j)*128 + i`, wv row
   `(h*3 + j)*64 + d`, w_beta row `h*3 + j`. Treating the 9216 key rows as `j`-major scrambles heads.
2. **Three separate conv weights** (q 3072, k 9216, v 4608 channels), tap 3 = current token; the state keeps raw
   inputs, not SiLU outputs.
3. **Decay once per token, before the first update; q read once, after the third.** In the expanded 3T-step form:
   decay only at step 3t, q only at step 3t+2.
4. `exp(A_log)` reaches 2550, so `g` can be about -2550 x softplus: `exp(g)` underflows to 0. Correct. Do not clamp
   `g` (llama.cpp clamps only if a GGUF carries `ssm_decay_min`; Nano does not).
5. q scale 128^-0.5 = DK^-0.5 even though DV = 64.
6. Rollback after speculative rejection is per token = per 3 expanded steps; a chunked kernel must end chunks on token
   boundaries to have token states.
7. Gated norm: group = one head (64 values), eps 1e-5, SiLU (not sigmoid) on z.

### 3.3 Sparse attention (03)

1. **The indexer key comes from x, its query from LayerNorm(x)**; both LayerNorms have a bias. Using the same
   input for both is wrong.
2. Index head weights are raw linear outputs times 1/sqrt(512), may be negative; ReLU goes on the dot product.
3. Up to 2048 tokens of context every position is attended (no scoring needed). Above, each row of a window has its
   own top-2048; the current token is a candidate, not forced in.
4. The FP8 indexer and FP8 KV are what training used (params `fp8_indexer`, `fp8_kv_cache`). BF16 is more precise,
   not "more correct"; only beyond 2048 tokens does the indexer precision change anything.
5. With power-of-two KV scales the dequantisation is exact; any other scale rule changes rounding.

### 3.4 MoE (04)

1. Router in FP32 from BF16 weights; `router_biases` stay F32 (values within -0.18..0.05, differences of 1e-3 decide
   choices).
2. Ties: lower expert index wins; NaN scores sort as +inf (reference kernel). Any deterministic rule is acceptable,
   but use this one for bit comparisons.
3. Weights `sc / sum(sc) * 3.16` from the unbiased sigmoid of the chosen experts.
4. The latent RMSNorm on the weighted expert sum (`routed_expert_norm`, eps 1e-5) comes **after** the sum and before
   `up_proj`; the 3.16 factor matters only against eps.
5. **Never dequantise MXFP4 experts to FP16.** Scale bytes down to 77 mean values down to 0.5 x 2^-50; BF16 and FP32
   hold them exactly, FP16 flushes them to zero (its smallest subnormal is 2^-24). NVFP4 with an FP32 per-matrix
   scale loses the 0.67 % of blocks more than 2^17 below the matrix maximum (08 3.3).
6. Expert activations in the reference are 8-bit (MXFP8). A W4A4 path (NVFP4 activations) would be a new error
   source; measure before adopting.

### 3.5 Dense, head, MTP (05, 06, 07)

1. The tanh clamp: libdevice `tanh` in the reference kernel (V/mlp:33). `tanh.approx.f32` (about 2^-11 relative) is
   below the BF16 rounding that follows; acceptable but a measurable difference in bit tests.
2. **Logits FP32.** A BF16 head output rounds logits of about 30 to steps of 0.125-0.25 and changes sampling at
   temperature 1.0 and `min_p` 0.005 (the recommended setting).
3. MTP: `h` is the final normed hidden (after `norm.weight`) and is normed again by `mtp_norm_h`; the concat order is
   [embedding ; hidden]; the next draft step feeds the normed output back as `h`. The MTP block has one stream and
   vLLM's fused add-norm (BF16 residual sums).

## 4. Precision plan for a Nibbler port

| Part | Reference | First port (closest to reference) | Cheaper, to measure |
| --- | --- | --- | --- |
| streams | BF16 | BF16 | FP32 (llama.cpp) for accuracy |
| GDP linears (3.68 GiB per token) | BF16 | BF16 | 8-bit (MXFP8 with own scales) or NVFP4: biggest byte saving, unmeasured quality |
| GDP state | FP32 | FP32 | |
| DSA, indexer wq_b, dense, shared | MXFP8 (checkpoint scales) | MXFP8 with the checkpoint's qscales, activations MXFP8 per 32 | NVFP4 |
| router gate | BF16 weights, FP32 compute | same | |
| latent down/up | BF16 | BF16 (only 9 MiB per layer) | |
| routed experts | MXFP4 x MXFP8 | MXFP4 weights (native or NVFP4 repack) x 8-bit activations | 4-bit activations |
| KV | FP8 (trained) | FP8 528 B rows | BF16 for accuracy |
| indexer keys | FP8 (trained) | FP8 132 B | |
| head | BF16, FP32 out | BF16, FP32 out | FP8 or NVFP4 with FP32 out (1.5 GiB per token and per draft step) |
| MTP | as trunk | as trunk | depth 1-3 by measurement |

## 5. How to check a port without PyTorch

- **KLD against a high-precision reference:** llama.cpp with the `nemochonk` architecture (PR 35028) on a BF16 GGUF
  converted by its `convert_hf_to_gguf.py` path (L/conv). It keeps BF16 weights (ignores qscales), F32 streams, no
  FP8 KV or indexer, FP32 activation; so it is a "more precise than the reference" target, as the BF16 Qwen model is
  for Qwen4 today (Nibbler `tools/kld`).
- **GDP kernel identity:** a NumPy reference of section 4 of 02 (direct three-update recurrence) against Nibbler's
  GDN kernels fed the expanded 3T sequence; they must agree to FP32 rounding.
- **Residual identity:** a NumPy model of 01 with the checkpoint's 3-element logits; one block at a time against the
  CUDA kernel.
- **Router identity:** top-10 sets must match exactly on a fixed input set (ties by lower index).
