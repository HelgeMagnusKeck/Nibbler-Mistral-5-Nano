# 02 - Gated DeltaNet (linear attention) layer

Spec `02-gated-deltanet`, written 2026-12-07. Scope: `Qwen4MoeTextGatedDeltaNet` and everything it calls.
The PyTorch model code decides. llama.cpp, Basalt and Strata were read to catch misreadings and for the decode and
window forms. All text is in my own words; no reference code is copied. Checks ran in numpy on the CPU from the real
checkpoint. The GPU was not used and no reference code was run.
A second engineer checked the file against the sources on 2026-12-07 and corrected it: section 10.
A third pass compared every step with the code of llama.cpp (CPU and CUDA operators), Basalt and Strata on
2026-12-07, corrected section 8 and added the hidden-state and rollback notes of sections 5.2, 6.2 and 6.3: section 11.

## How to read this file

Citations:

- `M:n` is line n of `<ref>/transformers/qwen4_moe/modeling_qwen4_moe.py`. The file is byte-identical
  to `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py` of public transformers at commit
  `4d3c8dcf9064055d92f5ff36b6b5e25706cb79c0` [V10].
  `qwen4_exp/modeling_qwen4_exp.py:152-724` is the same text as M:76-648 with the class prefix renamed (diff).
- `CU:n` is `<ref>/web/transformers-cache/cache_utils.py`, `MU:n` is `masking_utils.py` beside it:
  public transformers, byte-identical to `src/transformers/cache_utils.py` and `masking_utils.py` of the same
  commit `4d3c8dcf` [V10]. Model file and cache code therefore belong together.
- `L/..:n` is under `<ref>/llama.cpp/`. `GG:n` is `<ref>/web/llama-cpp-ggml/ops.cpp`
  (public ggml CPU operators), `CV:n` is `conversion_qwen.py` beside it (public llama.cpp `conversion/qwen.py`).
- `B/..:n` is under `<basalt>-0.7.1/`.
- `ST/..:n` is under `<dev>/Strata/`.
- `[N1]`..`[N13]` are the numpy checks of section 4.8 (the writer's).
- `[V1]`..`[V10]` are the checks of the second engineer, section 10.1.
- `LC/<file>:n` is `<ref>/web/llama.cpp-gdn-cuda/ggml_src_ggml-cuda_<file>`: the CUDA back end
  (`ggml/src/ggml-cuda/<file>`) of public llama.cpp at master commit `8b8662c3707ca0b23bfb8ff69096d34e089e8b3d`,
  downloaded by hash. The reference copies of `delta-net-base.cpp` and `qwen4exp.cpp` and the `GG` file are
  byte-identical to that commit's files [X8]. `LM:n` is
  `<ref>/web/llama.cpp-server/src_llama-memory-recurrent.h` (public llama.cpp
  `src/llama-memory-recurrent.h`; this copy carries no version).
- `[X1]`..`[X8]` are the checks of the cross-implementation pass, section 11.1.

Sizes: HK = 16 key heads, HV = 32 value heads, D = 128 (width of a key head and of a value head), r = HV / HK = 2,
C = 2*HK*D + HV*D = 8192 channels, hidden width 2048, 4 convolution taps.

Indices are 0-based: L layer, t token, h value head, kh key head, i key dimension, j value dimension, c channel.

| Name | Shape | Meaning |
| --- | --- | --- |
| x_t | [2048] | input of this part for token t |
| m_t | [8192] | raw output of `in_proj_qkv` (before the convolution) |
| u_t, y_t | [8192] | convolution output; the same after SiLU |
| qr, kr | [16][128] | query and key parts of y_t |
| qn, kn | [16][128] | qr, kr after the L2 norm |
| qs | [16][128] | qn / sqrt(128) |
| v | [32][128] | value part of y_t |
| z | [32][128] | logits of the output gate (from x_t) |
| b, a | [32] | logits of beta and of the decay (from x_t) |
| beta, g, dec | [32] | beta = sigmoid(b); g <= 0; dec = exp(g) |
| S | [32][128][128] | recurrent state, S[h][i][j]: i key dimension, j value dimension |
| p, d, o | [32][128] | prediction, correction and output of the recurrence |
| r_t | [4096] | normalised and gated output, index h*128 + j |
| out_t | [2048] | result of this part |

## 1. What this part does

It is the sequence mixer of 30 of the 40 decoder layers: each of 32 heads keeps one 128 x 128 matrix S that maps a key
direction to a value vector, instead of a growing list of keys and values. For every token it decays S, corrects S so
that the token's key now returns the token's value (the delta rule), and reads S with the token's query; a causal
4-tap depthwise convolution in front of q, k and v lets each token see the three tokens before it. Work and memory per
token are constant whatever the context length, there is no position encoding, and all earlier tokens act only through
S and the last three convolution inputs.

Where it sits:

- Layers with `layer_types[L] == "linear_attention"`: L % 4 != 3, that is 0,1,2, 4,5,6, ..., 36,37,38 (30 layers).
  Layers 3,7,...,39 are `"full_attention"` and have `self_attn` instead (M:1528-1532).
- Inside a layer (M:1555-1568): the attention hyper-connection mixes the layer's streams into one 2048-wide vector x_t;
  this part maps x_t to out_t (2048); out_t times the hyper-connection's injection weights is added to the streams.
  Then the MoE half of the layer follows. Hyper-connection and MoE are other specs.
- Input per token: x_t and nothing else (no positions, no token ids). State: section 5.

## 2. Config values

`<models>/RadixArk-Qwen4-35B-A3B-NVFP4/config.json`, object `text_config`:

| Key | Value | Use |
| --- | --- | --- |
| `hidden_size` | 2048 | width of x_t and out_t (M:464) |
| `linear_num_key_heads` | 16 | HK (M:466) |
| `linear_num_value_heads` | 32 | HV (M:465) |
| `linear_key_head_dim` | 128 | D for q and k (M:467) |
| `linear_value_head_dim` | 128 | D for v, z, o (M:468) |
| `linear_conv_kernel_dim` | 4 | convolution taps (M:472) |
| `hidden_act` | `"silu"` | activation after the convolution (M:474, 540) |
| `output_gate_type` | `"sigmoid"` | activation on z in the closing norm (M:496) |
| `rms_norm_eps` | 1e-06 | eps of the closing norm (M:475, 496) |
| `layer_types` | 40 entries: 3 x `"linear_attention"`, 1 x `"full_attention"`, ten times | which layers have this part (M:500, 1528) |
| `mamba_ssm_dtype` | `"float32"` | dtype of the recurrent state; not read by the transformers code (section 5) |
| `dtype` | `"bfloat16"` | dtype of weights and hidden states in the reference |
| `num_hidden_layers` | 40 | |

Derived (M:469-470, 478): key_dim = 16*128 = 2048, value_dim = 32*128 = 4096, conv_dim C = 2*2048 + 4096 = 8192.

Constants that are in the code, not in the config:

| Constant | Value | Where |
| --- | --- | --- |
| eps of the q/k L2 norm | 1e-6, a literal | M:291-292, 416-417 (default of `l2norm`, M:236) |
| q and k are L2-normalised | always (`use_qk_l2norm_in_kernel=True`) | M:572, 600, 620 |
| query scale | 128^-0.5 = 0.08838834764831845 | M:294-295, 420 |
| softplus | log1p(exp(w)); PyTorch returns w when w > 20 | `F.softplus` defaults, M:561 |
| chunk size of the chunk form | 64 | M:249 (no caller overrides it) |
| convolution | depthwise (groups = C), no bias, causal | M:479-486 |

Quantization: `quantization_config.ignore` in config.json and `quantization.exclude_modules` in hf_quant_config.json
list `model.language_model.layers.{L}.linear_attn*` for all 30 layers. Every tensor of this part is BF16 as stored.

## 3. Tensors

Names: `model.language_model.layers.{L}.linear_attn.<leaf>`, L in {0,1,2, 4,5,6, ..., 36,37,38}. 9 tensors per layer,
270 in all, all BF16, little-endian, row-major (last index fastest) [N1]. A BF16 value is the upper 16 bits of the
float32 with the same value: float32 bits = uint16 << 16. There is no bias tensor. File and offset of every tensor:
`docs/spec/tensors-main.tsv`. No other part of the model has tensors of this kind: the `mtp.*` tensors of the
checkpoint and the DFlash 2 drafter contain no `linear_attn` tensor (`tensors-main.tsv`,
`tensors-drafter.patterns.txt`) [V1].

| Leaf | Shape | Bytes per layer | Meaning and index convention |
| --- | --- | --- | --- |
| `in_proj_qkv.weight` | [8192][2048] | 33,554,432 | [out c][in]. m = W x. Rows 0..2047: q, row kh*128 + i. Rows 2048..4095: k, row 2048 + kh*128 + i. Rows 4096..8191: v, row 4096 + h*128 + j |
| `in_proj_z.weight` | [4096][2048] | 16,777,216 | [out][in]. Row h*128 + j gives z[h][j] |
| `in_proj_b.weight` | [32][2048] | 131,072 | [out h][in]. Row h gives b[h] (beta logit) |
| `in_proj_a.weight` | [32][2048] | 131,072 | [out h][in]. Row h gives a[h] (decay logit) |
| `conv1d.weight` | [8192][1][4] | 65,536 | [channel c][0][tap]. Tap 3 multiplies the current token, tap 0 the token three back. Channels as the rows of `in_proj_qkv` |
| `A_log` | [32] | 64 | per value head h: log of the decay rate |
| `dt_bias` | [32] | 64 | per value head h: bias added to a[h] |
| `norm.weight` | [128] | 256 | per value dimension j, shared by all 32 heads; a plain multiplier |
| `out_proj.weight` | [2048][4096] | 16,777,216 | [out][in]. Column h*128 + j takes r[h][j] |

Per layer 67,436,928 B (64.31 MiB). 30 layers: 2,023,107,840 B (1.884 GiB). Three matrices are 99.5 % of it.

All linear weights follow PyTorch's `nn.Linear`: y[o] = sum_n W[o][n] * x[n], element (o, n) at byte 2*(o*n_in + n).

## 4. The math

### 4.1 Steps for one token

"Reference dtype" is what the PyTorch code computes in when the model runs in BF16 (config `dtype`).

**Step 0 - input.** x_t [2048], BF16 (M:1555-1557).
A padding mask multiplies padded positions by 0 (M:123-132, 516). The mask is None for one unpadded sequence and for
single-token steps (MU:1538-1568): for this engine the step is the identity.

**Step 1 - four projections of x_t, no bias** (M:526-533). Reference dtype: BF16 in, BF16 weights, BF16 out.

```
m_t  = Wqkv x_t      [8192]
zr_t = Wz   x_t      [4096]      z[h][j] = zr_t[h*128 + j]          (M:530)
b_t  = Wb   x_t      [32]
a_t  = Wa   x_t      [32]
```

All four read x_t. None reads the convolution output.

**Step 2 - causal depthwise convolution over tokens, per channel c, no bias** (M:535-542; single token M:143-149;
several tokens M:164-174: 3 zeros on each side, then only the first T outputs are kept). Reference dtype: BF16.

```
u_t[c] = cw[c][0]*m_{t-3}[c] + cw[c][1]*m_{t-2}[c] + cw[c][2]*m_{t-1}[c] + cw[c][3]*m_t[c]       [8192]
m_s = 0 for s < 0 (before the first token of the sequence)
```

**Step 3 - SiLU** (M:150-152, 175-177; activation = `hidden_act`). Reference dtype: BF16.

```
y_t[c] = u_t[c] * sigmoid(u_t[c]) = u_t[c] / (1 + exp(-u_t[c]))                                  [8192]
```

**Step 4 - split** (M:544-557).

```
qr[kh][i] = y_t[       kh*128 + i]      kh = 0..15, i = 0..127
kr[kh][i] = y_t[2048 + kh*128 + i]
v[h][j]   = y_t[4096 + h*128  + j]      h = 0..31,  j = 0..127
```

**Step 5 - gates, per value head h** (M:559-561).

```
beta[h] = sigmoid(b_t[h])                                        reference dtype BF16
g[h]    = -exp(A_log[h]) * softplus(a_t[h] + dt_bias[h])         reference dtype FP32 (a_t and A_log are cast first)
dec[h]  = exp(g[h])                                              FP32, inside the kernel (M:435)
softplus(w) = log1p(exp(w)), and w itself when w > 20
```

In exact math 0 < dec <= 1 and 0 < beta < 1. The computed values reach the ends. Float32 exp(g) is a subnormal
number below g = -87.3 and exactly 0 below g = -103.97, and the checkpoint gets into that range: at a = 0 the most
negative g is -102.7 (layer 1, head 5: a subnormal dec, and exactly 0 once a exceeds 0.02) [V6]. The reference's
BF16 sigmoid returns exactly 1 for b above about 6.24 (where sigmoid(b) is nearer to 1 than to 0.99609375, the BF16
number below 1). Both are harmless in step 8 (dec = 0 wipes the head's state, beta = 1 writes the whole correction),
but nothing may divide by dec (trap 11).

The engines differ at both ends, harmlessly. They compute beta in FP32, where the sigmoid reaches exactly 1 only
above b = 16.6 (never in layer 0: largest b 7.97) [X3]. Their CUDA code is built with fast math, which turns
subnormal results into 0: dec is then 0 already below g = -87.34 instead of -103.97. One head of the 960 is in that
range at a = 0 (layer 1, head 5); the change is at most 1.2e-38 times a state element [X3].

Near dec = 1, FP32 is coarse: the numbers just below 1 are 6.0e-8 apart, so the dec of a long-memory head is a
rounded value. Layer 0, head 8 at a = 0: g = -1.91e-7, float32 dec = 1 - 1.79e-7, a decay rate 6.6 % off (layer 37,
head 9: 2.8 %; layer 38, head 0: 1.6 %; no head has dec = 1) [X7]. The reference's decode path has this rounding in
every token (M:435). A form that takes exp of a SUM of g (sections 4.4 and 6.2) rounds once per chunk instead. With g
held at its a = 0 value, the product of the rounded per-token dec and exp of the summed g differ by up to 1.9e-6
after 64 tokens, 1.2e-4 after 4,096 and 3.0e-3 after 100,000, in the oldest content of the slowest head [X7].
Small, but it grows with the number of tokens: one more reason why a chunked prompt path and a token-by-token
decode path do not agree in bits (trap 13), in the reference and in any engine.

**Step 6 - L2 norm of q and k per key head.** The kernel first casts q, k, v, beta, g to FP32 (M:285-288, 410-413).
FP32 (M:290-292, 415-417, 236-239).

```
qn[kh][i] = qr[kh][i] * rsqrt( sum_i qr[kh][i]^2 + 1e-6 )
kn[kh][i] = kr[kh][i] * rsqrt( sum_i kr[kh][i]^2 + 1e-6 )
```

eps is added to the SUM of squares.

**Step 7 - query scale and head pairing.** FP32.

```
qs[kh][i] = qn[kh][i] * 128^-0.5            (M:294-295 multiplies by 128^-0.5; M:420 divides by 128^0.5)
value head h uses key head kh = h // 2      (M:279-282, 404-407: each key head is repeated r = 2 times in place)
```

**Step 8 - delta rule, per value head h with kh = h // 2.** FP32 (M:432-443). S is the state after the previous token.

```
S'[i][j] = dec[h] * S[h][i][j]                          128 x 128
p[j]     = sum_i S'[i][j] * kn[kh][i]                   [128]    what the decayed state returns for this key
d[j]     = (v[h][j] - p[j]) * beta[h]                   [128]    the correction
S[h][i][j] = S'[i][j] + kn[kh][i] * d[j]                128 x 128, the new state
o[h][j]  = sum_i S[h][i][j] * qs[kh][i]                 [128]    read from the NEW state
```

The reference casts o to BF16 on return (M:448; chunk form M:380). The state stays FP32 (M:354-356, 424-428).

**Step 9 - gated RMS norm, per value head over j** (M:641-645, 111-120).

```
ms    = (1/128) * sum_j o[h][j]^2                       FP32 (o cast back from BF16, M:113-114)
n[j]  = o[h][j] * rsqrt(ms + 1e-6)                      FP32, then cast to BF16 (M:116-117); eps = rms_norm_eps
n2[j] = w[j] * n[j]                                     BF16 * BF16 (M:117); w = norm.weight
r_t[h*128 + j] = n2[j] * sigmoid(z[h][j])               z cast to FP32, product FP32, result cast to BF16 (M:118-120)
```

eps is added to the MEAN of squares. w multiplies directly (not 1 + w).

**Step 10 - output projection, no bias** (M:645-647). Reference dtype: BF16.

```
out_t = Wout r_t        [2048]
```

### 4.2 The recurrence in matrix form

Per value head h (kh = h // 2), with S_t the 128 x 128 state after token t (rows: key dimension, columns: value
dimension), column vectors kn_t, qs_t, v_t, o_t:

```
S_t = dec_t * (I - beta_t * kn_t kn_t^T) * S_{t-1}  +  beta_t * kn_t v_t^T
o_t = S_t^T qs_t

dec_t  = exp( -exp(A_log[h]) * softplus(a_t[h] + dt_bias[h]) )
beta_t = sigmoid(b_t[h])
kn_t   = kr_t[kh] / sqrt(|kr_t[kh]|^2 + 1e-6)
qs_t   = qr_t[kh] / ( sqrt(|qr_t[kh]|^2 + 1e-6) * sqrt(128) )
r_t[h] = o_t * rsqrt( mean_j(o_t[j]^2) + 1e-6 ) (.) w (.) sigmoid(z_t[h])        (.) = element by element
```

It follows from step 8 by inserting d = beta*(v - S'^T kn) into S = S' + kn d^T.
Equivalent, used below: `S_t = dec_t * S_{t-1} + kn_t d_t^T` with `d_t = beta_t * (v_t - dec_t * S_{t-1}^T kn_t)`.

Structure that kernels can use:

- Column j of S[h] (128 values, i = 0..127) is touched only by p[j], d[j], the update of that column and o[j]. The
  4,096 (h, j) columns of a layer are independent chains over the tokens; they share kn, qs per key head and beta, dec
  per value head. Step 9 then couples the 128 columns of one head (one sum of squares).
- |kn|^2 = |kr|^2 / (|kr|^2 + 1e-6) <= 1 and 0 <= beta <= 1, so I - beta kn kn^T has the eigenvalue 1 (127 times) and
  the eigenvalue 1 - beta*|kn|^2 in [0, 1]: the first term of S_t never enlarges what the state holds (its factor
  has norm <= dec_t <= 1). The second term adds a rank-1 matrix of norm beta_t*|kn_t|*|v_t| <= |v_t|, so the math
  gives no fixed bound for |S|. Along the key the update replaces, it does not add:
  S_t^T kn_t = (1 - beta_t*|kn_t|^2) * dec_t * S_{t-1}^T kn_t + beta_t*|kn_t|^2 * v_t.
  Measured, layer 0: the largest |S| element at any token is 1.18, reached within the first 278 tokens; in the state
  after the last token it is 0.98 (278 tokens) and 1.12 (1,112 tokens) [V8].
- The two value heads 2*kh and 2*kh + 1 share kn and qs but have their own v, z, beta, dec and state.

### 4.3 Which form the reference runs

- One token and a state exists (M:563): the recurrent kernel (M:385-449), the loop of step 8.
- Otherwise (M:576-635), a prompt or a first call: the chunk kernel (M:243-381) over chunks of 64 tokens (section 4.4).
  When the cache records the past, the last N tokens of the call run one by one through the recurrent kernel, and
  the state before the first of them and after each of them is kept; N = min(states to keep, T) (M:577-625,
  CU:2176-2182). The generation code switches the recording on for assisted decoding, with the number of draft tokens
  as "states to keep" (`<ref>/web/transformers-generation/main-4d3c8dcf/utils.py:2355-2359,
  4011-4012, 4201`: public transformers `generation/utils.py`, byte-identical to the file of commit `4d3c8dcf` [V10]).
- A first call starts from S = 0 (M:353-354, 424-426) and a zero convolution history (zero padding, M:165-174).
- The decorators at M:103, 135, 155, 180, 242, 384 and 452-460 let transformers swap these functions for hub kernels
  (FLA, causal_conv1d) when the model is "kernelized". This spec describes the PyTorch fallbacks, the only code in the
  reference folder. Code notes say what the hub versions do differently: no cast back to the input dtype in the
  norm (M:102), x / sqrt(sum + eps) in the L2 norm (M:234-235). Same values up to rounding (open question 2).

### 4.4 The chunk form, and why it gives the same result

Take n consecutive tokens 1..n of one head, starting from state S_0. Define

```
G_t = g_1 + ... + g_t,  G_0 = 0
E(t,s) = exp(G_t - G_s) = dec_{s+1} * ... * dec_t        for 0 <= s <= t;  E(t,t) = 1;  0 < E <= 1
```

Unrolling `S_t = dec_t S_{t-1} + kn_t d_t^T` (induction on t) gives

```
(a)  S_t = E(t,0) * S_0 + sum_{s=1..t} E(t,s) * kn_s d_s^T
(b)  d_t = beta_t * ( v_t - E(t,0) * S_0^T kn_t - sum_{s<t} E(t,s) * (kn_s . kn_t) * d_s )
(c)  o_t = E(t,0) * S_0^T qs_t + sum_{s<=t} E(t,s) * (kn_s . qs_t) * d_s
```

(b) is d_t = beta_t (v_t - dec_t S_{t-1}^T kn_t) with (a) for S_{t-1}; (c) is o_t = S_t^T qs_t with (a).

With matrices of n rows (K rows kn_t, Q rows qs_t, V rows v_t, D rows d_t, all [n][128]) and e_t = E(t,0). In this
section only, the letters L, A and D name the matrices below (elsewhere L is the layer index and D = 128; A is not
`A_log`):

```
L[t][s] = beta_t * E(t,s) * (kn_t . kn_s)   for s <  t, else 0        strictly lower triangular, n x n
A[t][s] =          E(t,s) * (qs_t . kn_s)   for s <= t, else 0        lower triangular with diagonal
(I + L) D = diag(beta) * (V - diag(e) K S_0)                          one forward substitution with 128-wide rows
O   = diag(e) Q S_0 + A D
S_n = e_n * S_0 + K^T diag(E(n,1), ..., E(n,n)) D
```

The reference computes exactly these terms (M:307-372): the pairwise decay table is E on and below the diagonal and 0
above it (M:326-328); the product (beta K) K^T times that table is L below the diagonal (M:331; the solver is told
the diagonal is 1 and reads only the lower triangle, M:342); (Q K^T) times the table is A (M:332); it solves once for
diag(beta) V and once for diag(beta) diag(e) K (M:342-343), so that D = first - second * S_0 (M:368); output and
new state follow (M:369-372). Chunks are processed in order, S_0 of a chunk is S_n of the one before.
The last chunk is padded with tokens that have q = k = v = 0, beta = 0, g = 0 (M:298-300): d = 0 and dec = 1, so
padding changes neither the state nor any real output.

Same equations as the recurrence, another order of summation: equal in exact arithmetic, FP32-rounding apart otherwise.
Measured [N4]: FP64 chunk 64 against FP64 recurrent 1.6e-15 (largest difference over largest value); FP32 chunk 64
against FP64 recurrent 9.5e-7, FP32 recurrent against FP64 recurrent 7.0e-7. Both are the same quality.

What the engine needs:

- **Decoding** (1 token, or a window of W tokens): the recurrent form (section 5) or the window form (section 6),
  which is (a)-(c) with n = W and the state write postponed.
- **Reading a long prompt**: either works. The recurrent form is 4,096 independent column chains of length T per layer.
  The chunk form replaces T rank-1 steps by T/n steps made of dense products ([n][128] x [128][128]) plus n x n work;
  it shortens the chain and suits tensor cores. Multiply-adds per token and value head: recurrent 3 * 16,384 = 49,152;
  chunk form 49,152 + 192*n (61,440 at n = 64, 52,224 at n = 16; one solve as written above, triangular parts only).
  Which is faster here is not known (open question 5).

Caution for both forms: build E(t,s) as exp of a sum of g, never as a quotient of two exponentials (dec reaches
1.9e-34 per token, products underflow to 0, 0/0 follows). With G as an FP32 running sum, G_t - G_s loses bits when |G|
is large: measured relative error of E up to 1.2e-5 over 16 tokens and 4.2e-5 over 64 tokens [N11]; measured again
6.6e-6 and 4.9e-5, over the pairs with E > 1e-6 [V7]. The reference has the same property (M:321-328). Summing g
over (s, t] directly avoids it.

### 4.5 Where the reference rounds to BF16

In BF16 mode the reference rounds to BF16 at nine places inside this part:

1. m, zr, b, a (outputs of the BF16 projections)
2. u (BF16 convolution)
3. y (BF16 SiLU)
4. beta (BF16 sigmoid)
5. o (cast when the kernel returns)
6. n (cast after the normalisation)
7. n2 (BF16 product with the weight)
8. r (cast after the gate product)
9. out (BF16 projection)

Never rounded: g, dec, qn, kn, qs, p, d, S (FP32 throughout).

Effect [N8], emulated in numpy with round-to-nearest-even at these nine places, layer output against exact (FP64)
math: 3.9e-3 rms relative on layer 0 (6.7e-3 and 5.7e-3 with the weights of layers 20 and 38 on a stand-in input). An
all-FP32 path differs from exact math by 3.4e-7. How PyTorch accumulates inside a BF16 projection or convolution is not
visible in the model code (open question 2), so bit-equality with PyTorch is not a reachable target for this part;
a comparison needs a tolerance of that size, or the same rounding places (open question 1).

### 4.6 Traps

1. o reads the state AFTER the update (last line of step 8). Reading before the update changes the output of the test
   vector by 48 % [N12].
2. The state is decayed before the prediction: p uses dec * S.
3. Pairing is kh = h // 2 in checkpoint order. llama.cpp, Basalt and Strata write h % 16; that is right only for
   their permuted head order (section 8). h % 16 on checkpoint order: 138 % error [N12].
4. Tap 3 of the convolution multiplies the current token. The history holds raw m (before convolution and SiLU).
   Reversed taps: 145 % error [N12].
5. z, b and a come from x_t, not from the convolution output.
6. eps sits on the sum of squares for q and k, on the mean of squares for o. Neither can be dropped. For o: in
   layer 0, 31.6 % of all (token, head) pairs have mean(o^2) below 1e-6 (99.4 % and 96.1 % with the weights of layers
   20 and 38 on the stand-in input [V4]); without eps the gated output changes by 40 % rms [N9]. For q and k the
   effect is smaller: the smallest sum of squares of a key is 6.3e-4 in layer 0 and 5.3e-5 with the weights of
   layer 20, where dropping eps changes that kn by 0.08 % and 0.9 % [V4].
7. The 1/sqrt(128) scale may move from q to o (step 8 is linear in q) but cannot be dropped, because the closing norm
   is not scale-free with eps: 37 % rms [N9].
8. `norm.weight` multiplies directly. The model's other RMS norm uses 1 + weight (M:95); this one does not (M:117).
   Stored values 0.79..1.87. With 1 + w: 106 % error [N12].
9. The convolution's activation is SiLU (`hidden_act`), the output gate is sigmoid (`output_gate_type`). The norm
   class defaults to SiLU (M:105); the config overrides it (M:496). SiLU gate: 92 % error [N12].
10. softplus must be log1p(exp(w)). In FP32, log(1 + exp(w)) is wrong by 3e-5 at w = -10.5, by 17 % at w = -15 and is
    exactly 0 for w < -16.64 (there exp(w) < 2^-24 and 1 + exp(w) rounds to 1) [N13] [V6]; dt_bias goes down to
    -10.5, and heads with tiny |g| are the long-memory heads.
    Keep the rule "w itself when w > 20" too: exp(w) overflows FP32 above w = 88.7, and a head with a small
    exp(A_log) (down to 0.0048) would then get dec = 0 instead of its true value.
11. Never divide by dec and never undo a step: dec is as small as 1.9e-34 in layer 0 and can be exactly 0 in FP32
    (step 5), the decayed state is rounded away by the update, S_{t-1} cannot be recovered from S_t.
12. A_log and dt_bias are per VALUE head (32); `norm.weight` is per value dimension (128), the same for all heads.
13. The two reference kernels scale q differently (multiply by 128^-0.5 or divide by 128^0.5) and sum in another
    order (section 4.4): the reference's own prompt path and decode path do not give the same bits. In a numpy
    emulation of both with the rounding places of section 4.5, 0.8 % of the BF16 values of the layer output differ
    in layer 0 and about 4 % with the weights of layers 20 and 38; that is 2e-4 to 6e-4 rms of the output [V4].

Allowed rewrites (exact in real arithmetic): -exp(A_log) precomputed per head; the four input projections as one
matrix product with 12,352 rows; `norm.weight[j]` folded into column h*128 + j of `out_proj`; the query scale folded
into the L2 factor, qs = qr * rsqrt(128 * (sum + 1e-6)); d = beta*(v - dec*(S^T kn)) with the undecayed S and
S = dec*S + kn*d in one pass.

### 4.7 Value ranges

From the checkpoint, all 30 layers [N2] [V6]: A_log -5.344..5.469 (exp: 0.0048..237.2); dt_bias -10.5..5.78;
`norm.weight` 0.785..1.867 (mean 1.10); |`conv1d.weight`| <= 1.13. Rms of the conv taps 0..3, layer 0: 0.014, 0.025,
0.035, 0.047; layer 20: 0.009, 0.009, 0.101, 0.092; layer 38: 0.009, 0.021, 0.064, 0.072. Tap 3 (the current token)
has the largest rms in 18 of the 30 layers, tap 2 in the other 12; taps 2 and 3 together hold 74 % to 99.5 % of the
squared weight (median 93 %). g at a = 0, which needs only A_log and dt_bias, over all 960 heads: -102.7 (layer 1,
head 5) to -1.9e-7; 23 heads have |g| < 1e-4 there.

Layer 0 on its real inputs for 278 tokens of code and prose [N2] (FP64):

| Quantity | Values |
| --- | --- |
| dec = exp(g) | min 1.9e-34, median 0.64, max 1.0; g min -77.64; float32 exp(g) is never 0 here |
| median dec per head | from 2.0e-34 to 1.0: some heads forget everything each token, some nearly nothing |
| beta | 0.0003..0.9997, median 0.92 (exact math; rounded to BF16 as in the reference the largest are exactly 1, step 5) |
| sum of squares before the L2 norm | q min 0.096, k min 6.3e-4 (eps 1e-6) |
| state | after the last token: rms 0.016, largest element 0.98 (1.12 after 1,112 tokens). Largest element at any token of the run: 1.18, in both runs [V8] |
| o | rms 0.0038, max 0.13; mean(o^2) per (token, head): median 2.1e-6, 1 % below 9e-9, 90 % below 3.2e-5 |
| out_t | rms 0.40, max 4.3 |

Layer 0 has four heads (1, 9, 10, 17) whose `in_proj_a` row is almost zero (largest |weight| of the row 2.0e-5,
1.7e-6, 2.5e-6, 1.5e-4; in the other 28 rows 0.06 or more), so their g hardly moves: over the 278 tokens
-77.64..-77.59, -75.05..-75.04, -61.22 and -24.68..-24.59 [V6]. Their state is wiped at every token (dec <= 2.1e-11)
and o = beta * (kn . qs) * v to about 1e-11 or better. Heads 2, 8 and 13 have |g| < 1e-4 at a = 0 (their smallest
dec over the 278 tokens: 0.9945, 0.999998, 0.99995): they keep the oldest content and are the first to suffer from a
low-precision state [N7].
With the weights of layers 20 and 38 (stand-in input): dec min 4.1e-2 and 7.6e-16.

### 4.8 Checks made with the real checkpoint

Scripts (scratch, outside the repo): `<ref>/scratch/02-gated-deltanet/`, run as
`<basalt>/.venv/Scripts/python.exe -I <script> [layer]`. They read tensors by the offsets in
`docs/spec/tensors-main.tsv`. "Real layer-0 input": embedding rows of 278 token ids passed through layer 0's attention
hyper-connection in numpy. The ids come from a greedy longest match over `tiktoken.model`, not the real tokenizer, and
the hyper-connection is my own reading of that part; the input is realistic, not guaranteed identical to the model's.
For other layers the same input is only a stand-in. Errors are "largest difference / largest reference value" unless
"rms" is written (rms of the difference / rms of the reference).

| Tag | Script | What | Result |
| --- | --- | --- | --- |
| N1 | `stats2.py` | names, dtypes, shapes, bias tensors | 270 tensors = 30 x 9, all BF16, no bias; 67,436,928 B per layer; 2,023,107,840 B |
| N2 | `stats2.py`, `gdn_check.py`, `gdn_extra.py` | value ranges | section 4.7 |
| N3 | `gdn_check.py`, `gdn_extra.py` | FP32 recurrent against FP64 recurrent, layer 0 | 278 tokens: o 7.0e-7 (3.2e-7 rms), S 6.2e-7 rms; 1,112 tokens: o 5.4e-7 rms, S 1.7e-6 rms |
| N4 | `gdn_check.py` | chunk form (my transcription of section 4.4) against recurrent | FP64: 1.6e-15 (chunk 64), 1.4e-15 (16). FP32 against FP64 recurrent: 9.5e-7 (64), 4.5e-7 (16) |
| N5 | `gdn_check.py` | 137 tokens in one pass, then 141 tokens one at a time carrying (S, 3-row history), against one pass | o 5e-16, S 2e-16 |
| N6 | `gdn_check.py` | window form, W = 16, from the state after 200 tokens | FP64 8.6e-16. FP32: 4.9e-7 (1.9e-7 rms); sequential FP32: 3.2e-7 (2.0e-7 rms). Commit of the first 1, 5, 16: FP64 <= 6e-16, FP32 <= 2.5e-7. First 8 outputs of a W = 16 window equal a W = 8 window bit for bit |
| N7 | `gdn_extra.py` | state stored in fewer bits after each token, layer 0 | FP16: o 4.9e-4 rms at 278 tokens, 9.9e-4 at 1,112 (S 3.9e-3). BF16: 5.4e-3, 1.1e-2 (S 3.7e-2). Layer output: FP16 2.0e-4, 3.2e-4; BF16 1.6e-3, 3.2e-3. Worst heads: dec about 1 |
| N8 | `gdn_check.py` | layer output against FP64 | all FP32: 3.4e-7 rms. Nine BF16 rounding places: 3.9e-3 rms (layer 0); 6.7e-3 and 5.7e-3 with the weights of layers 20 and 38 (stand-in input) |
| N9 | `gdn_mixed.py` | sensitivity, layer 0 | no eps in step 9: 40 % rms; no 1/sqrt(128): 37 % rms; q and k rounded to BF16 after steps 6-7: o 1.1e-3 rms, out 5.1e-4 rms; v too: out 1.5e-3 rms; o rounded to BF16 before step 9: out 1.3e-3 rms |
| N10 | `gdn_check.py` | GGUF head order with h % 16 against checkpoint order with h // 2 | identical bits, output and state |
| N11 | `gdn_gsum.py` | E(t,s) from FP32 running sums of g, layer 0 | relative error up to 1.2e-5 (16 tokens), 4.2e-5 (64 tokens) |
| N12 | `testvec.py` | wrong conventions on the test vector | section 4.6: 48 %, 138 %, 145 %, 106 %, 92 % rms |
| N13 | `softplus_chk.py` | float32 log(1 + e^w) against log1p(e^w), at 7 values of w | section 4.6 item 10; float32 log1p(e^w) is right to about 5e-8 at these values. A scan of 200,001 values of w in [-30, 20] gives at most 1.7e-7 (numpy float32) [V6] |

Not checked: agreement with a run of the PyTorch code (torch may not be run here). The conventions rest on reading
the code, on a second transcription of the PyTorch source into numpy, typed by another person from the source lines,
that agrees with the steps of this spec to 1e-14 (section 10.1), on three independent implementations that agree
with it (section 8 and N10), and on the checkpoint's values (`norm.weight` near 1; taps 2 and 3, the newest tokens,
carry most of the convolution's weight in all 30 layers, section 4.7).

### 4.9 Test vector

Self-contained: needs only the nine tensors of layer 0. It checks an implementation against THIS SPEC (numpy, FP64),
not against PyTorch.

Input, T = 24 tokens: `x[t][n] = sin(0.01*(n+1)*(t+1)) + 0.5*cos(0.37*n + 1.1*t)`, t = 0..23, n = 0..2047, computed in
float64, converted to float32, then rounded to BF16 (nearest, ties to even). Check: x[0][0..3] = 0.51171875,
0.486328125, 0.3984375, 0.26171875; x[23][2047] = 0.53515625. Start: S = 0, history = 0. Weights: the BF16 values as
stored. All steps in exact math (FP64, no rounding inside).

| Quantity | Expected |
| --- | --- |
| m[0][0], m[0][2048], m[0][4096], m[23][8191] | -0.75149253, 0.51226518, 1.70790380, 0.77313797 |
| g[t=0][h=0..3] | -0.224538665, -77.6464830, -6.65643556e-05, -2.12859662e-03 |
| g[t=23][h=0..3] | -0.976738504, -77.6424304, -2.13468869e-04, -6.39897248e-03 |
| beta[t=0][h=0..3] | 0.437724733, 0.795499236, 0.445930852, 0.492869487 |
| kn[t=5][kh=3][0..2] (used by h = 6 and 7) | -0.158326392, 0.031759906, -0.036678565 |
| qs[t=5][kh=3][0..2] | 0.00024433, -0.003841525, 0.000131096 |
| v[t=5][h=7][0..2] | -0.011471536, 0.018019859, 0.025191304 |
| o[t=0][h=0][0..3] | -1.506174271e-05, 6.082391954e-05, 7.359137635e-05, -3.607730525e-05 |
| o[t=23][h=0][0..3] | 3.213229940e-04, 7.337862692e-05, -3.442785483e-04, 3.667923919e-04 |
| o[t=23][h=31][124..127] | 4.083529796e-05, 2.165883036e-04, 2.583745159e-05, 5.805766269e-06 |
| S after token 23: S[0][0][0], S[0][1][0], S[0][0][1], S[31][127][126] | 1.830810802e-03, -5.733980087e-06, 3.580093468e-04, 4.821069468e-04 |
| sum of abs(S), sum of S^2 over the layer | 942.130110, 8.722391 |
| out[t=0][0..3] | 0.179074887, 0.001488541, -0.278891348, -0.185732488 |
| out[t=23][0..3] | -0.204336125, -0.085121925, 0.108920860, -0.134920279 |
| out[t=23][2044..2047] | -0.002521217, -0.345344546, 0.480891687, 0.045403615 |
| rms of out, sum of out (24 x 2048 values) | 0.16063154, 1.681922 |

An FP32 implementation of the same steps agreed with these to 4.7e-7 rms (out), 3.0e-7 (o), 2.6e-7 (S); a second
one to 4.3e-7, 2.6e-7 and 2.3e-7 [V3]. The table itself was recomputed from the PyTorch transcription: every value
agrees to the printed digits [V3].
S[0][1][0] against S[0][0][1] tells a transposed state apart.

## 5. Decode form

### 5.1 State of one layer for one sequence

| Item | Content | Shape | dtype | Bytes |
| --- | --- | --- | --- | --- |
| S | recurrent state after the last token | [32][128][128] = [h][i][j] | FP32 | 2,097,152 (65,536 per head) |
| hist | m_{t-3}, m_{t-2}, m_{t-1}: the last three RAW `in_proj_qkv` outputs | [3][8192] | FP32 | 98,304 |
| | | | or the BF16 values | 49,152 |

Per layer 2,195,456 B with an FP32 history. All 30 layers: S 62,914,560 B (60.0 MiB) + hist 2,949,120 B (BF16:
1,474,560 B) = 65,863,680 B. Both start as zeros at the first token of a sequence.

dtype of S. The config says `mamba_ssm_dtype: "float32"`. The transformers code never reads that key (it is in neither
the model file, the configuration file nor the cache), but its kernels compute and return the state in FP32 whatever
the model dtype (M:285-288, 354-356, 410-413, 424-428) and the cache stores what it gets (CU:1465-1473, 1549-1551).
vLLM does read it: the key sets the dtype of its recurrent-state cache, through the Qwen3.5 rule that it also applies
to this checkpoint's class (`<ref>/web/vllm-mamba-dtype/models_config.py:1598-1601, 1629-1640,
2069`; public vLLM source). So the reference state is FP32.
A state stored in 16 bits costs accuracy that grows with the context [N7]: error of o (rms) with FP16 4.9e-4 after
278 tokens and 9.9e-4 after 1,112; with BF16 5.4e-3 and 1.1e-2; with FP32 3.2e-7 and 5.4e-7. In the layer output: FP16 2.0e-4
and 3.2e-4, BF16 1.6e-3 and 3.2e-3. For scale: the reference's own BF16 rounding moves the layer output by 3.9e-3
(section 4.5). Whether FP16 stays below that at 100K tokens is not known (open question 3).

dtype of hist. In the reference it holds BF16 values (m is the BF16 output of the projection). An engine that keeps m
in FP32 without rounding differs from the reference by rounding place 1 of section 4.5 only.

What the reference stores (CU:1434-1551): the convolution state as [1][8192][4] BF16 = 65,536 B, the last FOUR raw m;
the single-token path builds 5 columns, applies 4 taps without padding and keeps the last of 2 outputs (M:146-149), so
the oldest column is never read. Three are enough [N5]. The recurrent state as [1][32][128][128] FP32.

### 5.2 Update for token t

```
in:  x[2048];  state S[32][128][128], hist[3][8192] (hist[2] = newest)
1  m = Wqkv x;  zr = Wz x;  b = Wb x;  a = Wa x
2  u[c] = cw[c][0]*hist[0][c] + cw[c][1]*hist[1][c] + cw[c][2]*hist[2][c] + cw[c][3]*m[c]
   hist <- (hist[1], hist[2], m)
3  y = u * sigmoid(u)
4  for kh in 0..15:   qs[kh] = y[kh*128 ..]        * rsqrt(sum of its squares + 1e-6) * 128^-0.5
                      kn[kh] = y[2048 + kh*128 ..] * rsqrt(sum of its squares + 1e-6)
5  for h in 0..31:    kh = h // 2;  v = y[4096 + h*128 ..]
                      beta = sigmoid(b[h]);  dec = exp(-exp(A_log[h]) * softplus(a[h] + dt_bias[h]))     (step 5)
       for j in 0..127:                                   (independent per j)
           p    = sum_i (dec * S[h][i][j]) * kn[kh][i]
           d    = (v[j] - p) * beta
           S[h][i][j] = dec * S[h][i][j] + kn[kh][i] * d      for all i
           o[j] = sum_i S[h][i][j] * qs[kh][i]
       ms = (1/128) * sum_j o[j]^2
       r[h*128 + j] = o[j] * rsqrt(ms + 1e-6) * w[j] * sigmoid(zr[h*128 + j])
6  out = Wout r
```

One pass over a column, output without the write: with p0[j] = sum_i S[i][j]*kn[i] and q0[j] = sum_i S[i][j]*qs[i] on
the OLD state and c = kn . qs:

```
d[j] = beta * (v[j] - dec*p0[j])
o[j] = dec*q0[j] + c*d[j]
S[i][j] <- dec*S[i][j] + kn[i]*d[j]          (rank-1; can be written later)
```

This is (a)-(c) of section 4.4 with n = 1.

Rules:

- S and hist carry across every boundary: prompt piece to prompt piece, prompt to decode, window to window [N5].
- The state after token t stands for all tokens <= t. To continue from a shorter prefix (prompt cache, edit, retry)
  the engine needs a saved copy of (S, hist) of all 30 layers at that token: 65.9 MB per saved point. A state cannot be
  cut back like a key/value cache and cannot be rewound (trap 11).
- Nothing else of this part is carried from token to token or from request to request: no running sums, no
  statistics of a norm, no position, no random numbers. Checked in the three engines (section 11.3): beside
  (S, hist) and the weights they hold only the rows of a window or short batch that is not committed yet, with the
  count of rows to keep (section 6.2). Those rows ARE state for as long as the commit is pending.
  Not state of this part, although stored beside it: llama.cpp's recurrent memory has one more history tensor per
  layer for another part of the model (LM:127-128, read at `L/src-models/qwen4exp.cpp:1499`), and Basalt's per-sequence block also holds the attention's and other parts'
  data (`B/include/basalt/models/qwen4exp/decode/session.hpp`).
- hist holds the m rows as the path that made them computed them. An engine whose prompt path produces BF16 rows of
  m and whose decode path FP32 rows hands BF16 values across the boundary (Basalt, section 8). That is allowed: they
  are the reference's values (section 5.1).

## 6. Window form

W consecutive tokens 1..W are run in one pass over the layers; afterwards the first n are kept (0 <= n <= W).
S_0 and hist_0 are the state before the window. The formulas hold for every W >= 1; neither the model nor the
reference sets a limit. Sizes seen in practice: the DFlash 2 drafter of this model works on blocks of 8 positions
(`block_size` 8 in its config.json: an anchor plus 7 mask rows, `docs/spec/08-dflash2.md`); Basalt's window kernels
take up to 16 tokens and its default window for this model is 8 (section 8, Basalt 5). The examples and
measurements below use W = 16.

### 6.1 What is independent and what chains

| Step | Depends on | Kind |
| --- | --- | --- |
| 1 projections, 5 gates, sigmoid(z) | x_t only | independent per token |
| 2 convolution | m_{t-3..t}: hist_0 and the m of earlier window tokens. The m are inputs of the window, not results of a chain | independent per token once all m are known: a sliding 4-tap sum over (hist_0, m_1..m_W) |
| 3 SiLU, 4 split, 6 L2 norm, 7 scale | y_t only | independent per token |
| 8 delta rule | S_{t-1}, the only chain | chains over t, separately for each of the 4,096 (h, j) columns |
| 9 norm and gate, 10 projection | o_t, z_t | independent per token |

Between layers, token t of layer L+1 needs only token t of layer L. The W tokens go through the layers side by side.

### 6.2 State after token t as the old state plus low-rank terms

Equations (a)-(c) of section 4.4 with n = W, per value head (kh = h // 2):

```
S_t = E(t,0) * S_0 + sum_{s=1..t} E(t,s) * kn_s d_s^T            a scaled S_0 plus a matrix of rank <= t
```

Outputs of all W tokens from ONE read of S_0, without writing it:

```
read S_0 once:    pk_t = S_0^T kn_t      pq_t = S_0^T qs_t         t = 1..W     2*W products 128x128 by vector per head
per key head:     kk[t][s] = kn_t . kn_s (s < t)      qk[t][s] = qs_t . kn_s (s <= t)
per value head:   E(t,s) = exp(g_{s+1} + ... + g_t)
for t = 1..W:
    d_t = beta_t * ( v_t - E(t,0)*pk_t - sum_{s<t} E(t,s) * kk[t][s] * d_s )
    o_t =            E(t,0)*pq_t + sum_{s<=t} E(t,s) * qk[t][s] * d_s
```

The chain is now over d_1..d_W: 128-wide vectors, t - 1 terms for d_t and t terms for o_t, instead of W state
updates. The two products with S_0 per token do not chain and can all run at once.

Kept until acceptance is known, per token and layer: kn (16 x 128 FP32 = 8,192 B), d (32 x 128 FP32 = 16,384 B),
g (32 FP32 = 128 B), m (8192 FP32 = 32,768 B): 57,472 B. For 30 layers: 27,586,560 B at W = 16, 13,793,280 B at
W = 8.

Commit of the first n tokens (n >= 1; n = 0 changes nothing):

```
S    <- E(n,0) * S_0 + sum_{s=1..n} E(n,s) * kn_s d_s^T          rank-n update, one read and one write of S
hist <- the last three of (hist_0, m_1 .. m_n)
```

Properties:

- d_t and o_t depend only on tokens <= t of the window. The d of a window are valid for every n. [N6]: the first 8
  outputs of a W = 16 window are bit-identical to a W = 8 window.
- **Exact?** In exact arithmetic yes: (a)-(c) are identities. In FP32 it is another order of summation: outputs
  differ from the token-by-token form by rounding only. [N6], W = 16: window form 4.9e-7 against FP64, token-by-token
  FP32 3.2e-7 against FP64; committed state within 2.5e-7. It is NOT bit-identical to the token-by-token form, and
  the bits of a token depend on its place in the window (number of terms). See open question 4.
- A tree of candidates instead of a row: the same formulas with the sums running along a node's path to the root.
  The convolution of a node then reads the m of its three nearest ancestors (rows of hist_0 where the path is
  shorter than three), not the m of its neighbours in the batch. (Follows from step 2.)
- The commit can be merged with the next window's read: read S, apply the pending rank-n update in registers, use the
  result as the new S_0 and write it back. One read and one write of the state per round. (My inference; not measured.)
  The price: between the window and that later write, memory holds S_0 and hist_0, not the state of the sequence.
  The pending rows (kn, d, g, m of the kept tokens) and the count n are then part of the sequence's state. Everything
  that reads S or hist outside the next window must apply the pending commit first: saving or copying a state
  (prompt cache, a copy for another slot), the prompt path, a single-token step, the end of the request, and the
  reuse of the row buffers by another sequence. Both engines that postpone commits have this rule (section 8,
  llama.cpp 12 and Basalt 12).
- Row numbering. In llama.cpp and Basalt the first row of a window is the token that was accepted in the round
  before (its output is still needed), so their n is never 0. With the rows counted as here, n = 0 is legal and must
  leave S and hist untouched.
- Many rounds. The low-rank commit does not collect more error than token-by-token decoding. Layer 0, real input,
  a random n per window, rejected rows filled with other tokens, FP32 against exact math [X4]: o 2.4e-7 rms and S
  4.0e-7 rms after 278 tokens (W = 8; the same at W = 16), o 2.6e-7 and S 5.9e-7 after 1,112 tokens. Token by token:
  3.4e-7 and 6.2e-7; 5.6e-7 and 1.7e-6. In FP64 the two agree to 1.6e-15. 87 % of the FP32 values of o differ from
  the token-by-token ones in the last bits. E(t,s) was taken as exp of the sum of g over (s, t].
- The tree form was checked with numbers: 12 nodes, depths 1 to 4, against running every path from the root token
  by token: 7.5e-16 (FP64) [X5].

### 6.3 What must be undone when only the first n of W are kept

- If the window did not write S and hist (section 6.2): nothing. Commit n as above. Discard the rows of tokens > n.
- If the window wrote the state token by token, memory holds S_W and the history of token W. S_n must come back:
  from a copy of S_0 (2,097,152 B per layer, 62.9 MB for 30 layers) plus a replay of n tokens, or from per-token copies
  (W x 2,097,152 B per layer). A step cannot be inverted (trap 11). hist must become the last three of
  (hist_0, m_1..m_n).
- The reference does the second: when the cache records the past it keeps full copies of the state per token and the
  whole convolution input, and a crop restores them (M:577-635; CU:1359-1405, 1536-1551).
- Rows this part computed for rejected tokens (in every layer) are simply dropped; they never entered its state.
- Is this enough? For this part, yes. Test [X4]: 278 and 1,112 tokens of layer 0 run as windows of 8 and of 16 rows
  with a random number of kept rows (1 to W; the cases n = 1, 2 and 3, where rows of hist_0 stay in the history,
  occur 46, 35 and 30 times in the three runs) and rejected rows made from other tokens. A window that never writes,
  followed by a commit that replays the kept rows with the step's own operations, gives S, hist and all outputs
  bit-identical to plain decoding in FP32. The low-rank commit gives them to rounding (section 6.2). The test sees
  mistakes: history taken from all W rows, 29 % rms error in o; one row too many committed, 12 %.
  The two conditions the test relies on: the commit uses the rows of THIS window (a commit that is still pending
  when the next window starts must be applied before that window reads S, section 6.2), and n counts rows of this
  window. What else a rejected token may have changed lies outside this part: attention cache rows, positions, the
  histories of other parts, the sampler (their specs).

## 7. Cost per decoded token

Weights, bytes read per token (BF16 as shipped): 67,436,928 B per layer; 2,023,107,840 B for the 30 layers (1.884 GiB).
A window of W tokens reads them once for all W tokens.

State, bytes per token (FP32, 30 layers): read S 62,914,560 + hist 2,949,120; written S 62,914,560 + one new history
row per layer 983,040. At the machine's 272 GB/s (AGENTS.md) the weights take 7.4 ms and the state 0.48 ms; derived,
not measured.

Multiply-adds per token and layer:

| Step | Multiply-adds |
| --- | --- |
| `in_proj_qkv` 8192 x 2048 | 16,777,216 |
| `in_proj_z` 4096 x 2048 | 8,388,608 |
| `in_proj_b` + `in_proj_a` 64 x 2048 | 131,072 |
| convolution 8192 x 4 | 32,768 |
| delta rule: S^T kn, rank-1 update, S^T qs: 3 x 32 x 128 x 128 (plus 524,288 multiplies by dec) | 1,572,864 |
| `out_proj` 2048 x 4096 | 8,388,608 |
| SiLU 8,192; L2 norms 8,192; closing norm 16,384; 64 gates; 4,096 sigmoids | about 37,000 operations, not counted |
| **Layer** | **35,291,136** (95.5 % in the projections) |
| **30 layers** | **1,058,734,080** |

Window of W tokens, per layer, low-rank form of section 6.2:

| Item | Cost |
| --- | --- |
| weights read | 67,436,928 B, once |
| projections, convolution | 33,718,272 * W multiply-adds |
| S_0 read | 2,097,152 B, once; 1,048,576 * W multiply-adds (pk, pq) |
| kk, qk | 2,048 * W^2 (per key head 128 * W^2) |
| d and o chains | 4,096 * W^2 (per value head 128 * W^2) |
| commit of n | 524,288 * n multiply-adds; S read and written once (2 x 2,097,152 B) |
| rows kept | 57,472 * W B |

W = 16, all kept: 26.7 M multiply-adds for the recurrence part against 25.2 M token by token (16 x 1,572,864): 6 % more.
W = 8, all kept: 13.0 M against 12.6 M, 3 % more.
The recurrence is under 5 % of the layer's arithmetic in either form; the choice between the forms is about state traffic,
kernel structure and bit-identity, not about multiply-adds.

## 8. Differences seen in llama.cpp, Basalt and Strata

"Optimisation" = worth knowing, gives the same result unless the note says it changes the numbers.
"Possible misreading" = right in that code base, wrong if copied without its context.

### llama.cpp

Graph code: `L/src-models/qwen4exp.cpp:1099-1229`, `L/src-models/delta-net-base.cpp`. CPU operator: public ggml,
GG:11293-11495. CUDA operator: `LC/gated_delta_net.cu`, `LC/gated-delta-net-mma.cu`. Rows 8 (corrected) and 11 to 15
come from the cross-implementation pass (section 11).

| # | What it does | Kind |
| --- | --- | --- |
| 1 | Pairs value head h with key head h % 16 (GG:11378-11379). Its converter permutes the value heads first: GGUF head j = checkpoint head (j % 16)*2 + j // 16, applied to the v rows of `in_proj_qkv`, the rows of `in_proj_z`, `in_proj_a`, `in_proj_b`, `A_log`, `dt_bias`, the v channels of `conv1d` and the columns of `out_proj` (CV:505-516 states the rule and that the checkpoint order is grouped by key head; CV:557-582 is the permutation; CV:683-734 lists the tensors. That file has the Qwen3.5 classes and none for this model; for this model Basalt's converter writes the same order, see Basalt 1). With the permutation both pairings give identical bits [N10] | Possible misreading. Reading the checkpoint order, pair h // 2 |
| 2 | Stores -exp(A_log) (qwen4exp.cpp:285, 1150) | Optimisation |
| 3 | One matrix product for (qkv, z) and one for (beta, alpha) when the file has merged weights (qwen4exp.cpp:685-716, 1122-1139) | Optimisation: x is read once; valid because all four projections read x |
| 4 | L2 norm as rms_norm(x, eps/128) / sqrt(128) = x / sqrt(sum + eps) (`L/src-models/models.h:14-18`), with eps taken from the RMS-norm eps of the model (qwen4exp.cpp:1205) | Same value here, but a possible misreading: the reference's L2 eps is the literal 1e-6, equal to `rms_norm_eps` only by coincidence |
| 5 | Scales the output by 1/sqrt(128) instead of the query (GG:11372, 11480) | Equivalent rewrite (trap 7) |
| 6 | Keeps 3 history columns (delta-net-base.cpp:63, 69) and the state per head transposed, [j][i] (GG:11448) | Optimisation |
| 7 | Rollback by replay (`rs_replay`): one committed state per sequence plus k, v, gate, beta and conv inputs of the last short batch (2 <= tokens <= n_rs_seq + 1); the next batch first replays the tokens that were kept, commits, then runs its own (delta-net-base.cpp:127-135, 137-198, 200-285; GG:11340) | Optimisation worth knowing: no state copies per token. The commit of section 6.2 goes one step further (no second S^T kn) |
| 8 | The CPU operator runs prompts token by token (GG:11440-11493). The CUDA back end has a second kernel that works in chunks of 16 tokens on tensor cores (`LC/gated-delta-net-mma.cu`). It is used when the batch has at least 64 tokens, no per-token state copies are asked for, the sizes are D = 128 with 16 key heads and 16, 32, 48 or 64 value heads, and the GPU is one of four classes, among them compute capability 12.1, this machine's (LC/gated-delta-net-mma.cu:437-441, 468-482; `<ref>/web/llama.cpp-13-verify/ggml_src_ggml-cuda_common.cuh:61-62`). With 32 value heads and 48 SMs it takes the variant with one block per head. State and sums are FP32. Every operand of a tensor-core product is split into a BF16 value and the remainder rounded to BF16, and a product is hi*hi + lo*hi + hi*lo; the lo*lo term is dropped (LC/gated-delta-net-mma.cu:33-45). Decays are exp of differences of an FP32 running sum of g; the 16 x 16 system is solved by forward substitution in FP32. Rows pending from a replay (row 7) are first replayed token by token, then the chunks run in place (LC/gated_delta_net.cu:489-508). The comment at LC/gated_delta_net.cu:287, that a chunk kernel is still to be added, is out of date | Optimisation that changes the numbers a little. Emulated in numpy [X6], layer 0 against exact math: o 3.6e-6 rms (largest 8.3e-6), S 4.1e-6 rms, layer output 3.2e-6 rms at 278 tokens, the same at 1,112. The same chunks in plain FP32: 2.3e-7. So about 10 times FP32 rounding and 1,000 times below the reference's BF16 noise. Shifting the 16-token grid by 5 tokens moves o by 3.2e-6 rms: a prompt's bits depend on how it is cut into batches |
| 9 | Activations stay FP32 between the steps | Closer to exact math than the reference; its outputs differ from PyTorch's by the BF16 rounding noise of section 4.5 |
| 10 | Comment: the sigmoid output gate is the one numerical difference from the Qwen3.5 layer, which uses SiLU (qwen4exp.cpp:723) | Confirms trap 9 |
| 11 | CUDA kernel for single tokens and short batches (LC/gated_delta_net.cu:184-197): the columns of the state are worked on independently; d = (v - dec*(S^T k))*beta from the undecayed state, then S = dec*S + k*d and the output in one pass; pairing h % 16; 1/sqrt(128) on the output. The CPU operator decays the whole state first, then predicts (GG:11440-11493) | Equivalent rewrite (section 4.6, allowed rewrites). Both orders emulated in FP32 against exact math, 278 tokens: o 3.4e-7 rms (CPU order), 2.8e-7 (fused order); the order of step 8 itself: 3.4e-7 [X2] |
| 12 | Hidden state of `rs_replay` (LM:103-105, 129-132; `src_llama-memory-recurrent.cpp` beside it): per layer the rows kn, v, g and beta in FP32 and the raw convolution inputs of up to n_rs_seq + 1 pending tokens; per sequence two counters, how many pending rows are valid and how many the next batch must replay. Removing tokens from the end of a sequence only lowers the first counter. Until the next batch has run, the stored state is the one BEFORE the pending rows. A batch of one token commits at once. In the mode with per-token copies instead, a layer holds 1 + n_rs_seq state planes | Optimisation with a consequence: state, pending rows and counters together are the state of the sequence. Whatever saves, copies or continues a sequence must handle all three (section 6.2) |
| 13 | beta is the FP32 sigmoid and is never rounded to BF16. Gate = softplus(a + dt_bias) times the stored -exp(A_log), softplus as x when x > 20, else log1p(exp(x)), on CPU and GPU (LC/unary.cu:94). SiLU as x / (1 + exp(-x)). Norms as x * rsqrt(mean + eps) (LC/norm.cu:203, 245) | Confirms steps 3, 5, 6 and 9 and trap 10. It lacks the reference's rounding place 4: with beta rounded to BF16, o moves by 5.6e-4 rms and the layer output by 4.5e-4, and 130 of the 8,896 (token, head) pairs have beta = 1 exactly; in FP32 none [X3] |
| 14 | The CUDA back end is compiled with fast math (LC/CMakeLists.txt:195): subnormal results become 0; exp, division and square root are the faster, less exact versions; multiplies and adds are fused | Engine quirk at rounding level: dec = 0 below g = -87.34 (step 5); a build's bits differ from an IEEE implementation of the same formulas |
| 15 | The convolution kernel adds the taps from the oldest to the newest and can run fused with the SiLU; the copy of the state can run fused with the delta rule (`LC/ssm-conv.cu`, `LC/fusion.cu`) | Optimisation; confirms the tap order of step 2 |

### Basalt

Kernels: `B/src/models/qwen4exp/kernels/` (`fused_gdn.cu`, `native_gdn.cu`, `native_gdn_preprocess.cu`, `gdn.cu`),
`B/include/basalt/kernels/gdn_window.hpp`, `gdn_commit.cuh`, `B/src/kernels/cuda/gdn_window.cu`, `gdn_prompt.cu`.

| # | What it does | Kind |
| --- | --- | --- |
| 1 | Same permuted head order and h % h_k pairing (fused_gdn.cu:31, native_gdn.cu:51, gdn_window.hpp:13); converter: `B/tools/convert/model_sections.py:893-902`, `checkpoint.py:508-528`, head counts from the config (checkpoint.py:611) | Possible misreading, as llama.cpp 1 |
| 2 | State as [i][h][j], j fastest, one thread per (head, column); no column waits for another (`B/include/basalt/models/qwen4exp/kernels/gdn.hpp:28-29`) | Optimisation worth knowing (section 4.2) |
| 3 | Single-token kernels fused: convolution + SiLU + L2 norm with the history shift (fused_gdn.cu:74-94), a/b products with the gates (96-124), step + closing norm with the state column in registers (17-72). d = (v - dec*(S^T kn))*beta and S = dec*S + kn*d in one pass | Optimisation; rounding order differs from the reference by single operations |
| 4 | softplus as w > 20 ? w : log1p(exp(w)), with the remark that 1 + e^w loses e^w (native_gdn_preprocess.cu:95, fused_gdn.cu:121) | Confirms trap 10 |
| 5 | Window: never writes the state; a commit kernel replays the first n_keep tokens from stored rows (conv outputs with normalised q and k, gate, beta) without outputs; history = last three of (hist, m_0..m_{n-1}); a 1-token window may write in place (gdn_window.hpp:1-13, 116-134; gdn_commit.cuh:19-32, 86-103; gdn_window.cu:402-462). The W tokens run one after another with the state column in registers, so the bits equal the single-token kernel's whatever W is (gdn_window.hpp:7-9). Kernels take 16 tokens (gdn_window.hpp:20); this model's default window is 8 (`--spec`, `B/docs/models/qwen4-35b-a3b.md:62`) | Optimisation worth knowing. Same idea as section 6.3 first case; it pays 2 x 524,288 multiply-adds per kept token for the replay, the low-rank commit 524,288 |
| 6 | Tree of candidates: the low-rank form of section 6.2 along each node's path to the root: products with the untouched state, key dot products, cumulative gates (gdn_window.cu:347-400) | Optimisation worth knowing; the low-rank form is in production use there |
| 7 | Lazy commit: only the first linear layer of a stage commits at once; the others are applied by the next window just before their kernels, or by a catch-up call (`B/src/models/qwen4exp/decode/verify/commit.cpp:43-80`, `execution.cpp:182`) | Optimisation |
| 8 | Prompt path in 16-token chunks on tensor cores: qn and kn rounded to BF16, Gram matrices from those, the FP32 state rounded to BF16 as operand of K S and Q S, D rounded to BF16 for the state update, TF32 for the 16 x 16 products, approximate 2^x (gdn_prompt.cu:1-8, 28, 33-45, 57-64, 159, 180-182, 408-417, 450-459) | Optimisation that changes the numbers. [N9]: q and k rounded to BF16 alone move o by 1.1e-3 rms, the layer output by 5.1e-4: the size of the reference's own rounding noise. The whole path emulated with its rounding places [X6], layer 0 against exact math: o 2.7e-3 rms, S 3.7e-3 rms (4.6e-3 at 1,112 tokens), layer output 2.4e-3 rms. Of that, m as BF16 rows, which the reference has too, gives 1.1e-3, 2.3e-3 and 1.0e-3. Also rounded to BF16 in this path: the convolution output after SiLU and o before the closing norm (both as in the reference). Shifting the 16-token grid by 5 tokens changes 19 % of the BF16 values of o (1.8e-3 rms). The error stays in the state: tokens decoded exactly after a 200-token prompt read this way are off by 1.2e-3 rms in o at first and by 7.5e-4 seventy tokens later (after llama.cpp's chunk kernel: 1.0e-6). Below the reference's own BF16 noise (3.9e-3), about 1,000 times FP32 rounding (open question 5) |
| 9 | Weights: the three big projections as int8 rows with one FP32 scale per row, alpha and beta BF16 as stored, -exp(A_log) computed in FP64; the window's r is quantised to 8 bits for `out_proj` (`B/docs/precision/qwen4-35b-a3b.md:17-18`, checkpoint.py:520-528, 568, gdn_window.cu:165-183) | Optimisation that changes the numbers; halves this part's weight bytes; outside the math of this spec |
| 10 | Header comments give another model's sizes: 48 value heads, 10,240 channels, 48 such layers (kernels/gdn.hpp:7-11, 37); converter defaults `GDN_V_HEADS = 48` (model_sections.py:895) | Possible misreading: sizes are those of section 2 |
| 11 | One eps constant, 1e-6, for the L2 norm of q and k and for the closing norm (`B/src/models/qwen4exp/decode/layer.cpp:51, 209, 258`) | Same value; possible misreading, as llama.cpp 4 |
| 12 | Hidden state. Between a window and its commit a sequence owns, beside (S, hist), the window's rows: the convolution outputs with normalised q and k, the raw m, gate and beta, and the number of rows to keep, which the commit kernel reads from device memory (`B/src/kernels/cuda/gdn_commit.cu:20-26`, gdn_window.hpp:116-127). Commits run on their own stream. With the lazy commit of row 7, S and hist of all but the first linear layer are those BEFORE the last window until the next window or a catch-up call applies the commit. Every reader outside the window waits for the commit and applies what is pending first: saving and restoring a state, copies between slots, a change of session, the prompt path, images (`B/src/models/qwen4exp/decode/verify/execution.cpp:446`, `batch_sessions.cpp:155`, `B/src/models/qwen4exp/serve/kv.cpp:117`, `memory.cpp:106`, `qfn_slots.cpp:204, 281`, `qfn_solo.cpp:20, 84`) | Optimisation with a consequence, as llama.cpp 12: a reader that skips the rule sees a state that is n tokens old |
| 13 | The first row of a window is the token accepted in the round before; the number of kept rows goes from 1 to the window length (`decode/verify/commit.cpp:183-187`) | Convention (section 6.2, row numbering) |
| 14 | Fast exponentials: the decode kernels call CUDA's fast exp for dec, for the sigmoids and inside softplus (fused_gdn.cu:39, 70, 84, 118, 121; gdn_window.cu:66, 140, 142); the prompt kernel uses the approximate 2^x instruction (gdn_prompt.cu:57-61) | Engine quirk at rounding level; the error of the fast exp grows with the size of its argument (not measured here: no GPU in this task) |
| 15 | Stated guarantee: greedy output with a drafter is bitwise the output of plain decoding, and each slot's tokens are bitwise its tokens alone (`B/docs/precision/qwen4-35b-a3b.md:7, 10`). For this part it follows from row 5: window, commit and single-token kernel run the same operations per state column. Emulated [X4]: state, history and outputs bit-identical over 278 and 1,112 tokens with random numbers of kept rows. The prompt path is outside the guarantee: a short prompt rounds differently alone and in a slot, about 1e-3 relative in this part's state, in the engine's own words (`B/docs/precision/qwen38-flash-next.md:63`) | Answers open question 4 for that engine |

### Strata

`ST/docs/GDN_CONTRACT.md`, `ST/engine/include/strata/prefill/gdn_chunk.hpp`,
`ST/engine/include/strata/kernels/verify_kernels.hpp`. The contract is written for a model with 48 value heads
(GDN_CONTRACT.md:9); conventions are those of Basalt.

| # | What it does | Kind |
| --- | --- | --- |
| 1 | qh = vh % HK, "FLA groups the other way" (GDN_CONTRACT.md:10) | Possible misreading, as llama.cpp 1; the sentence itself confirms that the checkpoint order is grouped |
| 2 | Three prompt variants: per-token column scans (the default); a chunk form in FP32 with 32-token chunks; a tensor-core scan with FP16 operands and FP32 sums. The last two run only for T >= 128 and only when an environment variable switches them on (GDN_CONTRACT.md:62-70). A separate chunk path with 64-token chunks is used on Volta GPUs (compute capability 7.0) only (gdn_chunk.hpp:1, 8-12, 60-65) | Optimisation; the tensor-core scan changes the numbers |
| 3 | States that the chunk form is "FP32-level, not bit-exact" against the recurrence and that every decay factor runs from a later token to an earlier one, so no exponential of a positive number is formed (gdn_chunk.hpp:12, 38, 73) | Confirms section 4.4 |
| 4 | Three tiers of agreement, each tested against an FP64 oracle that starts from the raw inputs: bit-equal; reordered FP32; mixed precision. Limits: 2e-3 of the largest output value, 1e-4 for the state (GDN_CONTRACT.md:4-5, 74-82) | Worth copying as a test method |
| 5 | Verify reads the state and does not write it; commit replays the first n_keep tokens; no copy of the state (verify_kernels.hpp:10-12, 38-39, 49-50). Its "113 MB" state is that other model's; ours is 62.9 MB | Optimisation, as Basalt 5 |
| 6 | The contract's formulas, read against steps 6 to 9: the prediction is S^T k on the undecayed state, d = (v - dec*prediction)*beta, o = S^T q / sqrt(128) from the updated state, closing norm o * rsqrt(mean + 1e-6) * weight * sigmoid(z), result stored as FP16; the convolution history is a state object beside S (GDN_CONTRACT.md) | Confirms steps 6 to 9 and section 5.1. FP16 for r is that engine's own rounding place |

## 9. Open questions

1. **Which numbers are the target: the reference's BF16 rounding places (section 4.5) or exact math in FP32?** They
   differ by 4e-3 to 7e-3 rms of this part's output per layer [N8]. The reference is not one target either: its
   prompt path and its decode path differ by 2e-4 to 6e-4 rms in a numpy emulation (trap 13). Settled by: a quality
   run (token agreement and KL divergence against the BF16 reference over the project's test conversations) for both
   variants, and a decision on how layer tests compare (tolerance, or a numpy reference with the same rounding
   places).
2. **What does PyTorch do inside a BF16 projection, convolution and SiLU (precision of the sums), and was the model
   evaluated with the hub kernels (FLA, causal_conv1d) instead of the fallbacks described here?** Not visible in the
   model code. Settled by: running the reference in torch where that is allowed and dumping the tensors of steps 1-10
   for one layer, with and without `kernelize`; compare with the numpy steps of this spec.
3. **Value ranges in layers 1..38 on real prompts**: g, beta, |S|, mean(o^2), and how the error of a 16-bit state grows
   with context length (it decides whether an FP16 state, half the state traffic, is usable). Only layer 0 has true
   inputs here; [N7] reaches 1,112 tokens. The math gives no bound for |S| (section 4.2); the largest element seen
   is 1.18. Settled by: the project's full-model reference dumping these per layer over long conversations (100K
   tokens and more).
4. **Must a token's result be bit-identical whatever the window size and its place in the window?** The low-rank form
   is not (5e-7 relative); running the window token by token in registers is (Basalt). Settled by: a decision on
   reproducibility (can a different draft length change a near-tie pick), and a lab measurement of both forms.
   Basalt promises bit-identity and gets it from the token-by-token window (section 8, Basalt 15); over many
   rounds the low-rank form is as accurate as that one, only not the same bits [X4].
5. **Prompt path: which form and chunk size is fastest on this GPU at FP32 accuracy, and is mixed precision
   acceptable?** Reference 64, Strata 32 or 64, Basalt 16 with BF16 operands (o off by 2.7e-3 rms), llama.cpp 16
   with every operand split into two BF16 numbers (3.6e-6; three tensor-core products for one) [X6]. Settled by: one lab program per
   variant (tokens per second for one layer at T = 4,096 and 65,536) plus the error against FP64 as in [N4].

The earlier question 6 (which transformers commit the reference is) is settled: commit `4d3c8dcf`, see the citation
list at the top and [V10].

## 10. Verification (source check)

Second engineer, 2026-12-07. I did not write sections 1 to 9. I read the PyTorch source (M:76-648 and the layer code
M:1494-1700) and worked out the steps before opening this file, then compared this file with them line by line,
looked up every citation and tested with numbers. numpy on the CPU only: no torch, no reference code run, no GPU, no
server touched. The corrections are made in place in sections 1 to 9; section 10.2 lists them. The file as it was
before: `<ref>/scratch/02-gated-deltanet-verify/02-gated-deltanet.before-verify.md`.

### 10.1 What was checked and how

Scripts: `<ref>/scratch/02-gated-deltanet-verify/`, run as
`<basalt>/.venv/Scripts/python.exe -I <script>`. Errors are "largest difference / largest reference
value" unless "rms" is written, as in section 4.8.

Two numpy implementations that share no code:

- `ref_np.py`: typed function by function from the PyTorch source, torch calls replaced by numpy by hand: the gated
  norm, the two convolution functions and their dispatcher, the L2 norm, the chunk kernel (with its triangular solve
  and its export branch), the recurrent kernel, the layer's forward, and the cache object that holds the
  convolution state and the recurrent state as CU defines it. Two modes: exact (FP64 everywhere), and "as the
  reference" (FP32 where the code computes in FP32, one rounding to BF16 wherever the code produces a BF16 tensor).
  It was typed after I had read this file, but from the source lines and not from the formulas here.
- `spec_np.py`: written from the text of sections 3 to 6 only: steps 0 to 10, the decode update of 5.2, the chunk
  form of 4.4, the window form and the commit of 6.2. Modes: FP64, FP32, and the nine rounding places of 4.5.

| Tag | Script | What | Result |
| --- | --- | --- | --- |
| V1 | `ckv.py` | the 270 tensors read by the offsets of `tensors-main.tsv`; names, dtypes, shapes and offsets compared with the safetensors headers of the shards | 30 x 9 tensors, all BF16, no bias, offsets agree; 67,436,928 B per layer, 2,023,107,840 B. No `linear_attn` tensor under `mtp.*` or in the drafter's tensor list |
| V2 | `t_random.py` | random weights of the real sizes, T = 150, FP64, spec against transcription | Steps of 4.1 token by token against the reference's full-sequence path (its chunk kernel): 3.8e-15. Reference with its cache, fed in pieces (70 tokens, single tokens, 37 tokens, ...), against one pass: 3.9e-15, final S 1.4e-16; the reference's convolution state [1][8192][4] holds the spec's hist as its last three columns. Single tokens from the first token on: 2.1e-15. Export branch of the chunk kernel: 3.1e-16; its chunk sizes 1, 7, 16, 150, 256: <= 1e-14. Chunk form of 4.4: 3.2e-15. Window form of 6.2, W = 16: 1.2e-15; commit: 5.8e-16 |
| V3 | `t_testvec.py`, `t_tv32.py` | the test vector of 4.9 recomputed with the transcription (FP64, weights of layer 0) | every value of the table reproduced (largest relative deviation 1.8e-6: the printed digits). FP32 against FP64: out 4.3e-7, o 2.6e-7, S 2.3e-7 rms. The one-pass variant of 5.2 and the matrix form of 4.2 agree with step 8 to 1e-15 |
| V4 | `realin.py`, `t_real.py` | real weights of layers 0, 20, 38; the layer-0 input built again (same text, greedy token ids, my own reading of the embedding and the hyper-connection), 278 tokens | Spec against transcription, FP64: 1e-15. Every value range of 4.7 reproduced. Nine rounding places against FP64: 3.9e-3, 6.7e-3, 5.7e-3 rms; all FP32: 3.1e-7. Spec with its nine rounding places against the transcription in reference mode, layer 0: 99.0 % of the BF16 output values identical with its prompt path, 99.7 % with its decode path. Its prompt path against its own decode path: 99.2 % identical, 2.0e-4 rms (layer 0); about 96 %, 5e-4 to 6e-4 rms (weights of layers 20, 38). Share of (token, head) pairs with mean(o^2) < 1e-6: 31.6 %, 99.4 %, 96.1 %. Smallest sum of squares of a key: 6.3e-4 (layer 0), 5.3e-5 (layer 20) |
| V5 | `t_traps.py` | the wrong conventions of 4.6 | read before update 48 %; h % 16 on checkpoint order 138 %; reversed taps 145 %; 1 + w 106 %; SiLU gate 92 %; no eps in step 9: 40 % rms; no 1/sqrt(128): 37 % rms. GGUF head order with h % 16 against checkpoint order with h // 2: identical bits, output and state |
| V6 | `t_ranges.py`, `t_g0.py`, `t_l1h5.py`, `t_heads.py`, `t_taps.py` | small tensors of all 30 layers; float32 softplus and exp, BF16 sigmoid; the special heads of layer 0 | Ranges of 4.7 reproduced. float32 log(1 + e^w): 3.3e-5 at w = -10.5, 17 % at -15, 0 at -17. float32 log1p(e^w): at most 1.7e-7 over [-30, 20]. float32 exp(g): subnormal below -87.34, 0 below -103.97. g at a = 0 over 960 heads: -102.70 (layer 1, head 5) to -1.9e-7; that head's dec is 2.8e-45 at a = 0 and 0 at a = 0.02. Sigmoid rounded to BF16: 0.99609375 at b = 6.0, 1 at b = 6.3. Largest tap: tap 3 in 18 layers, tap 2 in 12. Heads of layer 0: the numbers of section 4.7 |
| V7 | `t_fp32.py` | FP32 forms against FP64, layer 0 (N3 to N7 and N11 again) | Recurrent FP32: o 7.0e-7 (3.3e-7 rms), S 6.2e-7 rms. Chunk form: FP64 1.3e-15; FP32 8.8e-7 (chunk 64), 4.9e-7 (chunk 16). Pieces with carried state: o 1.8e-15, S 6.8e-16. Window, W = 16: FP64 8.6e-16; FP32 5.9e-7 (2.0e-7 rms); token by token FP32 2.8e-7 (1.9e-7 rms); commit FP64 <= 6.3e-16, FP32 <= 3.5e-7; the first 8 outputs of W = 16 equal W = 8 bit for bit; 13.4 % of the FP32 window outputs have the bits of the token-by-token form. 16-bit state after 278 tokens: FP16 o 4.9e-4, out 2.0e-4; BF16 o 5.3e-3, out 1.6e-3. E from running sums: 6.6e-6 (16 tokens), 4.9e-5 (64 tokens) |
| V8 | `t_long.py` | 1,112 tokens (the 278-token input four times), layer 0; the largest state element after every token | Largest |S| element at any token: 1.182, reached within the first 278 tokens. In the state after the last token: 0.978 (278 tokens), 1.118 (1,112 tokens). FP32: o 5.6e-7 rms, S 1.7e-6 rms. FP16 state: o 9.8e-4, S 3.9e-3, out 3.1e-4. BF16 state: o 1.1e-2, S 3.6e-2, out 3.2e-3. q and k rounded to BF16: o 1.1e-3, out 5.1e-4; v too: out 1.5e-3; o rounded: out 1.3e-3 |
| V9 | `cites.py` | every M:, CU: and MU: citation printed with the cited lines and read | all point at the code they are cited for |
| V10 | `curl.exe` by commit hash, then `cmp` | `modeling_qwen4_moe.py`, `configuration_qwen4_moe.py`, `cache_utils.py`, `masking_utils.py` of public transformers at commit `4d3c8dcf9064055d92f5ff36b6b5e25706cb79c0`, saved in `<ref>/web/transformers-by-sha-4d3c8dcf/` | byte-identical to the reference model file, the reference configuration file and the CU and MU files cited here. `generation/utils.py` of the same commit is byte-identical to the copy cited in section 4.3. `qwen4_exp/modeling_qwen4_exp.py:152-724` equals M:76-648 after renaming the class prefix (diff). `mamba_ssm_dtype` occurs in none of the model, configuration and cache files |

Checked by reading, without a script:

- config.json, object `text_config`: every key and value of section 2, `layer_types`, both quantization exclusion
  lists (config.json and hf_quant_config.json); the drafter's config.json (`block_size` 8).
- Section 8: every cited line of llama.cpp (qwen4exp.cpp, delta-net-base.cpp, models.h, the ggml operator, the
  converter), of Basalt (single-token kernels, window, commit and prompt kernels, converter, the two documents) and
  of Strata (contract, chunk header, verify kernels); the vLLM lines of section 5.1.
- All byte counts and multiply-add counts of sections 3, 4.4, 5.1, 6.2, 6.3 and 7, recomputed by hand.

### 10.2 Changes and their evidence

"Was" quotes the text before the correction.

1. **Sections 4.2, 4.7 (state row), open question 3: the size of the state.** Was: "the update cannot blow the state
   up. Measured |S| <= 1.12" and "max 0.98 (1.12 after 1,112 tokens)". Both numbers are maxima of the state after the
   LAST token. The largest element at any token is 1.18, and it is reached within the first 278 tokens [V8]. The
   argument was incomplete too: only the first term of S_t is a contraction, the second adds up to
   beta*|kn|*|v|. Rewritten with the inequality that holds and the measured values.
2. **Step 5, trap 11, beta row of 4.7: the ends of dec and beta.** Was: "0 < dec <= 1" beside the FP32 formula. That
   holds in exact math only: float32 exp(g) is subnormal below g = -87.34 and 0 below -103.97. The checkpoint
   reaches g = -102.7 at a = 0 (layer 1, head 5), where dec is subnormal, and dec is 0 there from a = 0.02 on. The
   BF16 sigmoid returns 1 above b = 6.24 [V6]. A paragraph after step 5 says so.
3. **Sections 4.4 and 6: "a window of up to 16", "W <= 16".** Neither the model nor the reference has such a limit:
   (a)-(c) hold for every n, and the reference's chunk kernel, the same formulas, gives the same result with chunks
   of 1, 7, 16, 150 and 256 tokens [V2]. 16 is the size limit of Basalt's window kernels
   (B/include/basalt/kernels/gdn_window.hpp:20); the drafter's block is 8 (its config.json). Rewritten; figures for
   W = 8 added in sections 6.2 and 7.
4. **Trap 10 and N13: softplus.** Was: "log1p is right to 5e-8 everywhere" (it was tested at 7 values) and "is 0 from
   w = -17 on". A scan of 200,001 values over [-30, 20] gives at most 1.7e-7, and the naive form is exactly 0 for
   w < -16.64 = ln(2^-24) [V6]. Corrected in both places.
5. **Section 4.7: heads 1, 9, 10, 17 of layer 0.** Was: "`in_proj_a` row is zero to 5e-4, so g is a constant".
   Measured: the largest |weight| of these rows is 2.0e-5, 1.7e-6, 2.5e-6 and 1.5e-4, a reaches -6.5e-3 in head 17,
   and g moves (head 17: -24.68..-24.59) [V6]. Rewritten with these numbers.
6. **Trap 6: "Neither can be dropped".** The evidence was for the eps of o only and named no layer. Added: the
   layer (0), the shares for the weights of layers 20 and 38, and the size of the effect of the eps of q and k
   (0.08 % and 0.9 % of the worst kn) [V4].
7. **Citation list and open question 6: the transformers commit.** Was: cache code from "public transformers `main`
   ... (open question 6)" and `qwen4_exp/modeling_qwen4_exp.py:152-725`. Settled: the files of commit `4d3c8dcf`,
   downloaded by hash, are byte-identical to the reference model file and to the CU and MU files [V10]; the sibling's
   range is 152-724 = M:76-648. Open question 6 removed.
8. **Section 8, Strata 2.** Was: "An older chunk path with 64-token chunks". Its header calls it the chunk path for
   Volta GPUs and the code offers it on compute capability 7.0 only (gdn_chunk.hpp:1, 60-61); nothing calls it
   older. Added from GDN_CONTRACT.md:64-69: the 32-token chunk form and the tensor-core scan are switched on by
   environment variables, the per-token scan is the default.
9. **Section 8, llama.cpp 1: the citation.** CV:505-516 is only the comment that states the rule. Added CV:557-582
   (the permutation) and CV:683-734 (the tensors it is applied to). The formula "GGUF head j = checkpoint head
   (j % 16)*2 + j // 16" follows from those lines and passes the test of [V5].
10. **Trap 13 and open question 1.** "last-bit differences ... are normal" given a size: in the emulation 0.8 % to
    about 4 % of the BF16 output values differ between the reference's own two paths, 2e-4 to 6e-4 rms [V4].
11. **Additions where no earlier statement was wrong:** the note on the letters L, A, D and the second measurement
    of N11 in 4.4; the taps of layers 20 and 38, the count over all 30 layers and g at a = 0 in 4.7; the sentence on
    the second transcription in 4.8; the second FP32 figures in 4.9; the convolution of a tree node in 6.2; the
    sentence in section 3 that no other part of the model has such tensors; in 4.3 the source for "assisted
    generation" (it had none) and the state kept at the boundary between the chunked and the single tokens
    (M:606-609).

### 10.3 Confirmed without change

- Every step of 4.1: the order of operations, shapes and index conventions, the two eps and where they sit, the query
  scale, the pairing h // 2, read after update, decay before prediction, the tap order, the plain `norm.weight`, the
  sigmoid gate, SiLU after the convolution. Also the matrix form (4.2), which form the reference runs (4.3), the
  chunk form (4.4) and the nine rounding places (4.5). By reading and by [V2] to [V5].
- The decode form: the state [32][128][128] in FP32 plus three raw m rows, both zero at the start, gives the numbers
  of a full-sequence pass in every split tried [V2], [V7]. Three history rows are enough although the reference
  keeps four.
- The window form and its commit: exact in FP64; in FP32 they differ from the token-by-token form by rounding only
  and are not bit-identical to it [V2], [V7].
- Section 2 against config.json; section 3 against the tensor list and the file headers [V1]; all byte counts and
  multiply-add counts; the test vector [V3]; the statements of section 8 other than the two corrected ones, at
  their cited lines; the vLLM lines of 5.1.
- The writer's measurements N1 to N12 were repeated with other code and agree in size (the table above against
  section 4.8). Differences in the first or second digit (window in FP32: 5.9e-7 against 4.9e-7; E from running
  sums over 16 tokens: 6.6e-6 against 1.2e-5) come from the order of the sums and from which token ranges were
  taken.

### 10.4 Not verified

- **No run of the PyTorch code.** torch is not available here and the reference may not be run. Both numpy
  implementations rest on reading the same source: a misreading of PyTorch's semantics shared by both readers would
  not show. Against that stand the reference's two kernels, which agree with each other in the transcription to
  1e-15 (they share every convention of steps 6 to 8), and the engines of section 8, which use the same conventions
  for the steps outside the kernels. Example: Basalt's convolution kernel (B/src/models/qwen4exp/kernels/
  fused_gdn.cu:79-93) puts taps 0 to 2 on the three history values and tap 3 on the new value, shifts the history,
  applies SiLU, then multiplies q and k by rsqrt(sum of squares + eps).
- **How PyTorch rounds and sums inside a BF16 projection, convolution, SiLU and sigmoid.** The reference mode of
  `ref_np.py` computes each such operation in float32 and rounds its result to BF16 once. Every statement about
  BF16 differences (4.5, trap 13, open question 1) is such an emulation (open question 2).
- **The hub kernels** (FLA, causal_conv1d). Only the PyTorch fallbacks were read. What the hub versions do
  differently is known from two code comments (M:102, M:234-235).
- **Real inputs.** The layer-0 input comes from a greedy tokenizer and from my reading of the embedding and the
  hyper-connection, as the writer's did; the other layers got the same input as a stand-in. Value ranges, the size
  of the state and the error of a 16-bit state are known for layer 0 and at most 1,112 tokens (open question 3).
- **The engines of section 8** were read at the cited lines; none was built or run. The downloaded vLLM file and
  llama.cpp converter carry no version: the statements hold for those copies.
- **Speeds.** Section 7 is arithmetic; nothing was timed.

## 11. Verification (cross-implementation)

Third pass, 2026-12-07. I wrote none of sections 1 to 10. Task: take every numbered step of this file, find the code
that does it in llama.cpp, Basalt and Strata, and compare the arithmetic: shapes, scale factors, eps, order of
operations, dtypes, what is kept between tokens. Then look for state the decode and window forms do not name, and
test the rollback story with numbers. numpy on the CPU only; no torch, no engine built or run, no GPU, no server
touched. Corrections are in place in sections 4.1, 5.2, 6.2, 6.3, 8 and 9; section 11.2 lists them. The file as it
was before: `<ref>/scratch/02-gated-deltanet-cross/02-gated-deltanet.before-cross.md`.

Each difference found is one of three kinds: an error of this file (11.2, items 1 and 2), a legitimate optimisation
(section 8, with the reason it is equivalent or the measured size of the deviation), or a quirk of an engine
(section 8: fast math, fast exp, stale comment).

### 11.1 What was compared and how

Scripts: `<ref>/scratch/02-gated-deltanet-cross/`, run as
`<basalt>/.venv/Scripts/python.exe -I <script>`. They share `cx.py` (own loader by the offsets of
`tensors-main.tsv`, own steps) and no code with the scripts of sections 4.8 and 10. Input: the 278 layer-0 rows of
section 10 (`x_layer0_278.npy`), repeated four times for 1,112 tokens. Errors against exact math (FP64, token by
token, steps of 4.1): "rms" = rms of the difference / rms of the reference, "largest" = largest difference / largest
reference value.

| Tag | Script | What | Result |
| --- | --- | --- | --- |
| X1 | `a_engine_conv.py` | The engines' conventions, all at once, on the test vector of 4.9 in FP64: value heads permuted as the converters do, pairing h % 16, -exp(A_log) stored, L2 norm written as an RMS norm with eps/128 followed by 1/sqrt(128), the scale on the output, d from the undecayed state, state transposed, history as 3 columns per channel | Layer output equal to the spec's steps to 1.4e-15, state (permuted and transposed back) to 4.0e-16. The values of the table in 4.9 reproduced with my own loader and steps |
| X2 | `b_orders.py` | FP32 emulation of the step orders: step 8 as written; ggml CPU (decay the state, predict, update, read, scale the output); fused (CUDA kernels of llama.cpp and Basalt: undecayed prediction, fused multiply-adds) | 278 tokens: o 3.4e-7, 3.4e-7, 2.8e-7 rms; S 6.2e-7, 6.2e-7, 4.3e-7 rms; layer output 3.4e-7 rms. 1,112 tokens: o 5.6e-7, S 1.7e-6 for the first two |
| X3 | `b_orders.py` | beta rounded to BF16 (reference) against unrounded (engines), FP64 otherwise; float32 exp at very negative g | o 5.6e-4 rms, layer output 4.5e-4 rms; beta = 1 in 130 of 8,896 (token, head) pairs when rounded, in none with the FP32 sigmoid (largest b 7.97). exp(g): 1.2e-38 at g = -87.3, subnormal below -87.34, 2.8e-45 at -102.7, 0 at -104. Heads with g below -87.34 at a = 0: 1 of 960 |
| X4 | `c_rollback.py` | Rollback. The sequence as windows of W rows, a random number n of them kept (1..W), the others made from other tokens. (A) window without a write, commit by replay of the kept rows (Basalt, Strata, llama.cpp `rs_replay`). (B) low-rank window and rank-n commit of section 6.2. (C) two deliberate mistakes | (A) FP32, 278 tokens W = 8 (64 windows) and W = 16 (30), 1,112 tokens W = 8 (244): o, S and hist bit-identical to plain decoding. (B) FP64: o 1.3e-15, S 1.6e-15, hist equal. FP32: o 2.4e-7 rms and S 4.0e-7 (278, W = 8), 2.5e-7 and 4.1e-7 (W = 16), 2.6e-7 and 5.9e-7 (1,112); plain FP32 3.4e-7 and 6.2e-7, 5.6e-7 and 1.7e-6; 87 % of the o values differ in bits from plain FP32. (C) history from all W rows: o 29 %, S 60 %; commit of n + 1: o 12 %, S 64 % |
| X5 | `d_tree.py` | Tree form of section 6.2 (and of Basalt's tree kernel): 12 nodes, depths 1 to 4, from the state after 200 tokens, against every root-to-node path run token by token, FP64 | 7.5e-16 |
| X6 | `e_prompt.py` | The two chunked prompt kernels emulated with their rounding places as I read them (section 8, llama.cpp 8 and Basalt 8), and the same chunk algebra in plain FP32; chunk 16 | plain FP32: o 2.3e-7 rms, S 3.2e-7, out 3.1e-7. llama.cpp: o 3.6e-6 (largest 8.3e-6), S 4.1e-6, out 3.2e-6; at 1,112 tokens 3.2e-6, 4.2e-6, 3.1e-6; grid shifted by 5: o 3.2e-6. Basalt: o 2.7e-3 (largest 4.8e-3), S 3.7e-3, out 2.4e-3; at 1,112 tokens 2.7e-3, 4.6e-3, 2.4e-3; only m rounded to BF16: 1.1e-3, 2.3e-3, 1.0e-3; grid shifted by 5: o 1.8e-3, 19 % of the BF16 o values differ. Decoding 78 tokens exactly after a 200-token prompt: o of tokens 1-8 off by 1.2e-3 (Basalt path), 1.0e-6 (llama.cpp path); tokens 71-78: 7.5e-4, 8.2e-7 |
| X7 | `g_decq.py` | float32 dec of the 23 heads with a small rate (below 1e-4 at a = 0), all layers | rate error up to 6.6 % (layer 0 head 8), no dec equal to 1; product of rounded dec against exp of the summed g: 1.9e-6 (64 tokens), 1.2e-4 (4,096), 3.0e-3 (100,000) |
| X8 | `curl.exe` by commit hash, then `cmp` | llama.cpp master `8b8662c3`: `src/models/delta-net-base.cpp`, `src/models/qwen4exp.cpp`, `ggml/src/ggml-cpu/ops.cpp` against the reference copies; the CUDA files saved in `<ref>/web/llama.cpp-gdn-cuda/` | the three are byte-identical to the reference copies, so the CUDA files read here belong to the same source tree |

Code read, step by step (my own words for what each does):

| Step | llama.cpp | Basalt | Strata | Verdict |
| --- | --- | --- | --- | --- |
| 1 projections | one product for (qkv, z) and one for (b, a); FP32 activations (qwen4exp.cpp:685-716, 1122-1139) | qkv, z as 8-bit rows with FP32 row scales and 8-bit x; b, a BF16 weights with FP32 x and FP32 fused sums (fused_gdn.cu:96-124) | as Basalt | same math; Basalt's 8 bits are outside this file (section 8, Basalt 9) |
| 2 convolution | 3 history columns of raw m per channel, taps added oldest first (delta-net-base.cpp:63, 69; LC/ssm-conv.cu) | history [channel][3], taps 0..2 on the history, tap 3 on the new value, then shift (fused_gdn.cu:74-94) | history as a state object (GDN_CONTRACT.md) | agrees: tap order, raw m, three rows |
| 3 SiLU | x / (1 + exp(-x)) (LC/unary.cu) | the same with the fast exp (fused_gdn.cu:84) | - | agrees |
| 4 split | views at channels 0, 2048, 4096 (qwen4exp.cpp:1182-1198) | first 32 blocks of 128 are q and k, the rest v (fused_gdn.cu:74-94) | - | agrees |
| 5 gates | FP32 sigmoid; softplus with log1p and the x > 20 rule, times stored -exp(A_log) (qwen4exp.cpp:1143-1150; LC/unary.cu:94) | the same (fused_gdn.cu:118-121); -exp(A_log) made in FP64 by its converter | - | agrees; beta is not rounded to BF16 (llama.cpp 13) |
| 6 L2 norm | RMS norm with eps/128, then 1/sqrt(128): x * rsqrt(sum + eps) (models.h:14-18, qwen4exp.cpp:1205-1208) | y * rsqrt(sum + eps) (fused_gdn.cu:74-94) | - | agrees; eps on the sum; one constant for both eps (llama.cpp 4, Basalt 11) |
| 7 scale, pairing | scale on the output; h % 16 on permuted heads (GG:11372-11379; LC/gated_delta_net.cu) | scale on the output; h % h_k (fused_gdn.cu:31) | q / sqrt(128) in the read; vh % HK | equivalent [X1] |
| 8 delta rule | CPU: decay, predict, update, read. CUDA: undecayed prediction times dec, fused update and read (GG:11440-11493; LC/gated_delta_net.cu:184-197) | undecayed prediction times dec, fused update and read, state [i][h][j] (fused_gdn.cu:17-72) | the same formulas | equivalent [X1] [X2]; read after update and decay before prediction confirmed in all three |
| 9 closing norm | o * rsqrt(mean + eps) * weight * sigmoid(z), FP32 (qwen4exp.cpp:718-728) | the same, FP32, in the step kernel (fused_gdn.cu:57-71) | the same, result FP16 | agrees: eps on the mean, plain weight, sigmoid gate |
| 10 output projection | FP32 activations | r quantised to 8 bits for the product | - | same math |
| state dtype | FP32 state and history (`<ref>/web/llama.cpp-extra/ggml/src_llama-model.cpp:3229-3230`) | FP32 (`B/docs/precision/qwen38-flash-next.md:38`) | FP32 | agrees with 5.1 |

### 11.2 Changes and their evidence

1. **Section 8, llama.cpp 8: a spec error.** Was: "Runs prompts token by token in the CPU operator" with the kind
   "Neither; no chunk form in the code read here". True for the CPU operator only. The CUDA back end of the same
   commit has a chunked tensor-core kernel (16 tokens per chunk, operands split into two BF16 numbers) and selects
   it for batches of 64 tokens and more on four GPU classes, one of which is compute capability 12.1: on this
   machine llama.cpp reads prompts through that kernel. Evidence: LC/gated-delta-net-mma.cu:437-441, 468-482,
   LC/gated_delta_net.cu:489-508, [X8]. The row is rewritten with the kernel's rounding places and their measured
   size [X6]. The misreading probably came from the comment at LC/gated_delta_net.cu:287, which still announces a
   chunk kernel as future work.
2. **Sections 5.2, 6.2, 6.3: state that the forms did not name.** The window form said what is "kept until
   acceptance is known" but not that these rows, with the count n, are state of the sequence for as long as a
   commit is postponed, and that every other reader of S and hist must apply the commit first. The merged commit
   that 6.2 proposes has exactly this property. Both engines that postpone commits enforce the rule (section 8,
   llama.cpp 12, Basalt 12). Added: a rule in 5.2, the price in 6.2, the two conditions in 6.3.
3. **Section 6.3: "is it enough" answered with a test.** Added the rollback test [X4]: bit-identical for the replay
   commit, rounding-level for the low-rank commit, over many windows with random n including n = 1, 2, 3; the two
   deliberate mistakes are seen.
4. **Step 5: the ends of dec in the engines.** Added: fast math makes dec = 0 below g = -87.34 (this file said
   subnormal down to -103.97, which is IEEE float32 and the reference); FP32 beta reaches 1 only above b = 16.6;
   and the coarse float32 dec of long-memory heads with its growth over the context [X3] [X7].
5. **Section 8, new rows.** llama.cpp 11 to 15 (CUDA step order, hidden state of the replay, FP32 beta and the
   softplus, fast math, fused kernels); Basalt 11 to 15 (one eps constant, hidden state and the lazy commit's rule,
   row numbering, fast exp, the bit-identity guarantee); Basalt 8 with measured sizes; Strata 6. Evidence at the
   cited lines and [X1] to [X6].
6. **Section 6.2:** row numbering of the engines (n is never 0 there), accuracy of the low-rank commit over many
   rounds [X4], the tree form tested [X5]. **Section 9:** questions 4 and 5 carry the new numbers.

Confirmed without change: every convention of steps 0 to 10 (table above); the state [32][128][128] FP32 and three
raw m rows; the commit rule "hist = the last three of (hist_0, m_1..m_n)" (Basalt's commit kernel does exactly
this, `B/include/basalt/kernels/gdn_commit.cuh`, and [X4]); the rows of section 8 other than llama.cpp 8; the test
vector of 4.9 [X1].

### 11.3 Hidden state: what was looked for and found

Searched in each engine: everything a GDN layer reads that it or an earlier call wrote.

- llama.cpp: the conv history (3 columns per channel), the state (one plane; 1 + n_rs_seq planes in the mode with
  per-token copies), and in replay mode the pending rows kn, v, g, beta and raw conv inputs with two counters per
  sequence (section 8, llama.cpp 7 and 12). One more history tensor per layer belongs to another part of the model.
- Basalt: S and hist per sequence and layer in one block (524,288 + 24,576 floats = 2,195,456 B, the size of
  section 5.1); the window's rows; the count of kept rows in device memory; the flag that a lazy commit is pending
  (section 8, Basalt 7 and 12). The single-token kernel shifts hist in place.
- Strata: S and the history as state objects; verify writes neither.
- Reference: the cache's recurrent state and 4-column conv state, and, when recording is on, per-token state
  copies (section 6.3).

Nothing else: no running statistics, no position inside this part, no per-request data. The rollback of section 6.3
is sufficient for this part under the two conditions stated there.

### 11.4 What remains uncertain

- **The emulations of [X6] are my reading of two kernels**, in numpy, with products summed by numpy and not in the
  kernels' order. The size of the errors (llama.cpp about 3e-6, Basalt about 3e-3) should hold; single digits may
  not. TF32 operands were emulated by cutting the mantissa to 10 bits; which products of the llama.cpp kernel are
  split was taken as "all of them". Neither kernel was run.
- **Fast exp and fast math** change bits in both engines' GPU code. Their error was not measured (no GPU in this
  task); the statements of section 8 (llama.cpp 14, Basalt 14) are about what the build does, not about its size.
- **Which path a given request takes in llama.cpp** on this machine (batch sizes of the server, when the chunk
  kernel's conditions hold) was read from the selection code, not observed.
- **`llama-memory-recurrent`** was read in a downloaded copy without a version; counters and row layout hold for
  that copy.
- **Only layer 0 has realistic inputs**, and at most 1,112 tokens, as in section 10.4. The growth of the
  prompt-path errors and of the dec rounding [X7] at 100K tokens is computed or extrapolated, not observed.
- **PyTorch itself was not run** (section 10.4 stands). Three engines agreeing with the spec's conventions [X1] is
  evidence that the reading is right, not proof: the engines' authors read the same source.
- **Another file repeats the corrected statement**: `docs/spec/13-other-engines.md:466` says llama.cpp has no chunk
  kernel for prompts yet. Not changed here (not my file). (Added by the critic: that file's own fact check has
  since corrected the statement, its item V11 and finding K6, which now describe the chunked kernel as this file
  does. The two files agree.)
