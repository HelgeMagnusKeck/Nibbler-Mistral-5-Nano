# 04 - Shortcut latent MoE (28 FFN sublayers)

Spec `04-moe`, written 2026-12-18. Scope: the `E` sublayer: router, latent down/up projections, 512 routed experts in
a 768-wide latent space, the shared expert, and how the "shortcut" feeds the routed path from the residual **before**
the block's mixer. `MistralLatentMoE` in Mistral's vLLM fork, `build_moe` in llama.cpp's port. Citation keys:
`00-index.md` section 0. Nothing was run.

## 1. What it does

Two branches whose outputs are added and written to the streams as one update:

- **Routed branch, fed by the shortcut.** At the start of the block, before the mixer runs, a separate read of the
  streams (`shortcut_moe_reader` + `shortcut_moe_pre_norm`) gives `s` [3072]. The router scores `s` (sigmoid, with a
  load-balancing bias for the choice only) and picks 10 of 512 experts. `s` is projected down to a 768 latent, each
  chosen expert runs a non-gated MLP 768 -> 4096 -> 768 with a tanh-clamped squared ReLU, the weighted sum is
  RMS-normed in the latent and projected back up to 3072.
- **Shared branch, fed normally.** After the mixer has written its output, the FFN read (`ffn_connection.reader` +
  `ffn_norm`) gives `f` [3072]; one shared expert 3072 -> 4096 -> 3072 with the same activation.

Because the routed branch depends only on the residual before the mixer, the routed experts of block b can run
concurrently with mixer b. The reference can do exactly that (opt-in, `test_ml5_routed_moe_overlap_is_opt_in`) on a side CUDA stream (`RoutedMoEOverlap`, V/model:350-363,
495-528) — useful for Nibbler: the router and expert choice of block b are known before mixer b starts.

## 2. Config

| Symbol | Value | Source |
| --- | --- | --- |
| `E` routed experts | 512 | P `moe.num_experts` |
| `K` experts per token | 10 | P `moe.num_experts_per_tok` |
| expert groups | 1 (no group-limited routing) | P `num_expert_groups`, `num_expert_groups_per_tok` |
| `L` latent width | 768 | P `moe.expert_latent_dim` |
| `F` expert hidden width | 4096 (routed and shared) | P `moe.expert_hidden_dim`; shared = 4096 x `num_shared_experts` 1 (V/moe:374-381) |
| router | `NORMALIZED_SIGMOID`: sigmoid scores, top-K weights renormalised to sum 1 | P `moe.renorm_strategy`; V/cfg:589-596 |
| load-balancing bias | yes, added in **score** space (after the sigmoid), used for the choice only | P `use_load_balancing_bias`, `router_bias_space: "score"`; V/moe:74, 94-96 |
| `routed_scale` | 3.16, multiplies the normalised weights (so they sum to 3.16) | P; V/moe:96 |
| latent RMSNorm | yes, on the routed sum, eps 1e-5 | P `expert_latent_rms_norm`; V/moe:326, 450 |
| activation | `relu(16 * tanh(x / 16))^2`, no gate (no w3) | P `ffn_type`, `squared_relu_tanh_clamp_scale`; V/moe:195-199; V/mlp:18-39 |
| `shortcut_moe_pos1` | true (required by the fork) | P; V/cfg:519-529 |
| `first_k_dense_replace` 0, `route_every_n` 1 | which sublayers are MoE is decided by the pattern, not by these (the fork recomputes `first_k_dense_replace` from the pattern) | V/cfg:546-549 |
| `experts_fake_quant` | `mxfp4`: experts were trained with MXFP4 fake quantisation | P |

## 3. Tensors (per MoE sublayer; stored under the index m of the mixer before the `E`, 28 layers)

| Tensor | dtype, shape | Meaning |
| --- | --- | --- |
| `layers.m.shortcut_moe_reader.read_logit` | BF16 3 | shortcut read (01) |
| `layers.m.shortcut_moe_pre_norm.weight` | BF16 3072 | RMSNorm of the shortcut read |
| `layers.m.ffn_connection.{reader.read_logit, writer.write_logit, writer.discount.retention_logit}` | BF16 3 each | FFN read and write (01) |
| `layers.m.ffn_norm.weight` | BF16 3072 | RMSNorm of the FFN read (shared expert input) |
| `layers.m.gate.weight` | BF16 512 x 3072 | router |
| `layers.m.router_biases` | FP32 512 | load-balancing bias (layer 5: -0.18..0.049, mean 0 [C4]) |
| `layers.m.routed_expert_down_proj.weight` | BF16 768 x 3072 | 3072 -> 768, shared by all routed experts of the layer |
| `layers.m.routed_expert_norm.weight` | BF16 768 | RMSNorm on the routed sum (mean 1.88 [C4]) |
| `layers.m.routed_expert_up_proj.weight` | BF16 3072 x 768 | 768 -> 3072 |
| `layers.m.experts.{e}.w1.weight` | U8 4096 x 384 | expert e up: MXFP4 codes, 768 inputs, two per byte |
| `layers.m.experts.{e}.w1.weight_scale` | U8 4096 x 24 | E8M0 scale per 32 inputs |
| `layers.m.experts.{e}.w2.weight` | U8 768 x 2048 | expert e down: 4096 inputs |
| `layers.m.experts.{e}.w2.weight_scale` | U8 768 x 128 | E8M0 scale per 32 inputs |
| `layers.m.shared_experts.w1.weight` (+ `qscale_weight` FP32 4096 x 96) | BF16 4096 x 3072 | shared up |
| `layers.m.shared_experts.w2.weight` (+ `qscale_weight` FP32 3072 x 128) | BF16 3072 x 4096 | shared down |

The routed experts' MXFP4 layout and the NVFP4 repack are in 08 section 3. Reference precision: gate in FP32
(V/moe:307-313: `out_dtype=float32, force_fp32_compute=True`), down/up projections in BF16 (no scales; V/fp8s:27,
165-175), shared expert in MXFP8 (has scales), routed experts MXFP4 weights x MXFP8 activations on SM100
(V/mx4:1-3, 343 `mxfp4_mxfp8_moe_quant_config`).

## 4. Math, one token

Inputs: `s` = shortcut read of the streams **as they entered the block** (01 section 4.4 step 2), `f` = FFN read after
the mixer write (step 5). Both BF16 [3072].

### 4.1 Router (V/moe:51-102 kernel, 154-192 reference form; L/nc:296, graph patch `build_moe_ffn`)

```
z[e]    = gate[e] . s                         FP32 (BF16 weights and input, FP32 compute and output)    [512]
sc[e]   = sigmoid(z[e])                       FP32
key[e]  = sc[e] + router_biases[e]            FP32; used ONLY to choose
T       = indices of the 10 largest key[e]    ties: the lower expert index wins (V/moe:76-92: keys packed with
                                              (BLOCK_E - 1 - e) in the low bits); NaN keys count as +inf (V/moe:75)
w[k]    = sc[T[k]] / sum_{k'} sc[T[k']] * 3.16       for k = 0..9: weights from the UNBIASED sigmoid scores
```

### 4.2 Routed experts in the latent (V/moe:431-451; L/nc:297-309)

```
lat      = routed_expert_down_proj s                        [768] BF16
for each chosen expert e = T[k]:
    hE   = W1_e lat                                          [4096]   (W1_e = dequantised experts.e.w1, 4096 x 768)
    aE   = relu( bf16(16 * tanh(hE / 16)) )^2                clamp in FP32, rounded to BF16, then ReLU and square
    yE   = W2_e aE                                           [768]    (W2_e = dequantised experts.e.w2, 768 x 4096)
racc     = sum_k w[k] * yE_k                                 [768]    routed_scale is already inside w
rn       = RMSNorm(racc; routed_expert_norm.weight, eps 1e-5)
routed   = routed_expert_up_proj rn                          [3072] BF16
```

`routed_scale` is applied by the router (`RoutedScaleMode.ROUTER`, V/moe:367), so the weighted sum already carries
the factor 3.16; the latent RMSNorm afterwards removes any common scale anyway (up to eps), which is why the factor
hardly matters for the routed branch's output (it still sets the balance against eps).

The BF16 rounding point inside the activation is the reference's "ML5 tanh-clamped squared ReLU with its BF16 rounding
point" (V/moe:195-199, used by the Triton expert fallback). The dense/shared-expert kernel computes
`relu(16*tanh(x/16))^2` in FP32 and rounds once at the end (V/mlp:18-39). See 09 for which to follow.

### 4.3 Shared expert (V/mlp:72-110; V/moe:452; L/nc:310-315)

```
hS      = shared_experts.w1 f                  [4096]
shared  = shared_experts.w2 ( relu(16 * tanh(hS / 16))^2 )      [3072] BF16
```

### 4.4 Combination

```
u = routed + shared            added in FP32 inside the fused write kernel, not rounded to BF16 first (V/wr:165-173)
```

then `u` is written to the streams with the `ffn_connection.writer` constants (01 section 4.3). There is no extra
scale, no gate on the shared expert, no residual inside the MoE.

## 5. Decode form

Order that the dependency graph allows:

```
block start:  a = Read_mixer(R), s = Read_shortcut(R)        (one fused kernel reads R once)
              router(s) -> T, w;   lat = down(s)              independent of the mixer
              experts(lat) -> racc -> rn -> routed            can run while the mixer runs
mixer:        y = Mixer(a);  R = Write(R, y);  f = Read_ffn(R)
              shared = SharedExpert(f)
end:          R = Write(R, routed + shared)
```

Bytes per token and layer: gate 3 MiB (BF16), down + up 9 MiB, shared 48 MiB BF16 (about 24 MiB + scales as
MXFP8), 10 experts x 3.19 MiB = 31.9 MiB (MXFP4 + E8M0). All 28 layers: experts 892 MiB, shared 1,344 MiB, router
and latent projections 336 MiB (00 section 6). **The shared expert, in BF16, reads more bytes than the 10 routed
experts.**

## 6. Window form

Rows are independent (no state). For W rows, each row has its own expert set; the union of chosen experts over the
window decides the expert bytes (same as Qwen4, Nibbler 04 section 6).

## 7. Cost

FLOPs per token and layer: router 3.1 M, down/up 9.4 M, experts 10 x 2 x 2 x 768 x 4096 = 126 M, shared 50 M.
Bandwidth-bound for one token.

## 8. Other engines

| Engine | Difference | Effect |
| --- | --- | --- |
| llama.cpp (L/nc:294-317; graph patch `build_relu_clamp`) | same structure; activation `relu(16*tanh(x/16))^2` without an intermediate BF16 rounding; router bias added to probabilities (`router_bias_on_logits` false for "score") | Same math |
| vLLM MTP head (V/mtp:120-192) | single stream: the shortcut is the MTP layer's input `x` before attention, normed by its own `shortcut_moe_pre_norm` | see 07 |

## 9. Open questions

1. Which activation rounding matches training: with the intermediate BF16 rounding of the clamp (V/moe:195-199) or
   without (V/mlp:18-39). The difference is one BF16 rounding before squaring (relative 2^-8 on the square). Low
   priority; pick the fused FP32 form unless KLD says otherwise.
2. Whether the router input `s` is quantised anywhere in the reference: no (the gate is a BF16/FP32 `GateLinear`).
3. MXFP4 expert scales spread over up to 61 powers of two inside one matrix (08 section 3.3); any re-quantisation to
   NVFP4 loses the tiny blocks (0.67 % of blocks, below 2^-17 of the matrix maximum).
