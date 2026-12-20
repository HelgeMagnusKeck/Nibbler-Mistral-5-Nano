# 02 - GDP: Gated DeltaProduct linear attention (32 mixers)

Spec `02-gdp`, written 2026-12-18. Scope: the `M` mixer of the hybrid pattern (32 of the 40 mixers), called GDP
(Gated DeltaProduct) in `params.json` and `MistralGDPAttention` in Mistral's vLLM fork. Citation keys: `00-index.md`
section 0. Nothing was run; formulas are from the reference code, cross-read against llama.cpp's port and the
tensor shapes.

## 1. What it does

A Gated DeltaNet in which every token applies **three** delta-rule updates ("Householder steps") to the state
instead of one. Per token and head: decay the state once, then for j = 0, 1, 2 move the state's answer for key `k_j`
toward value `v_j` with strength `beta_j`, then read the state with the query. Three rank-1 updates per token make
the state transition a product of three generalised Householder matrices, hence "DeltaProduct". Output: a gated
per-head RMSNorm (the Mamba2 form: gate first, then norm) and an output projection. No positions are used.

Compared with Qwen4's GDN (Nibbler `docs/spec/02-gated-deltanet.md`): same decay, beta, L2 norm and query scale, but
3 keys/values/betas per token, value heads of 64 (not 128), as many key heads as value heads (24 = 24, no pairing),
q, k and v have separate convolution filters stored apart, and the output gate is `norm(o * silu(z))` instead of
`norm(o) * sigmoid(z)`.

## 2. Config

| Symbol | Value | Source |
| --- | --- | --- |
| `NH` heads (key heads = value heads) | 24 | P `gdp.n_qk_heads`, `n_v_heads`; V/cfg:557-565 requires them equal |
| `DK` key/query head width | 128 | P `gdp.qk_head_dim` |
| `DV` value head width | 64 | P `gdp.v_head_dim` |
| `NU` updates per token (Householder count) | 3 | P `gdp.num_householder` |
| conv taps | 4, depthwise, causal, no bias, SiLU after | P `gdp.conv_kernel_size`; V/gdp:1417-1427; V/prep:69-110 |
| decay activation | softplus, no lower bound (`lower_bound: null`) | P `gdp.decay`; V/gdp:672-681 |
| output gate | `mamba2`: `RMSNormGated(group 64, norm_before_gate=False, silu)` | P `gdp.output_gate`; V/gdp:792-797 |
| L2-norm eps (q, k) | 1e-6, a literal inside the kernels | V/fla-rec:128-130; V/test-gdp:60-62; L/nc:373-374 |
| query scale | 128^-0.5 = 0.08838834764831845 (FLA default `K^-0.5`, cuDNN passes `q.shape[-1]**-0.5`) | V/fla-rec:645-646; V/gdp:344; V/test-gdp:81 |
| o_norm eps | 1e-5 (`norm_eps`) | V/gdp:792-797 |
| state dtype | FP32 ("as the trainer keeps it") | V/gdp:891-902 |
| channel counts | q 3072, k 9216, v 4608, conv channels 16896, gate 1536 | V/gdp:723-726; H |

## 3. Tensors (per GDP layer; m = mixer sublayer index, 32 layers; all BF16, no `qscale_weight`)

| Tensor | Shape [out, in] | Meaning |
| --- | --- | --- |
| `layers.m.attention.wq.weight` | 3072 x 3072 | q: rows `h*128 + i` |
| `layers.m.attention.wk.weight` | 9216 x 3072 | k: rows `(h*3 + j)*128 + i` (head-major, then update j) |
| `layers.m.attention.wv.weight` | 4608 x 3072 | v: rows `(h*3 + j)*64 + d` |
| `layers.m.attention.wo_gate.weight` | 1536 x 3072 | gate logits z: rows `h*64 + d` |
| `layers.m.attention.w_decay.weight` | 24 x 3072 | decay logits a: row h |
| `layers.m.attention.w_beta.weight` | 72 x 3072 | beta logits b: rows `h*3 + j` |
| `layers.m.attention.q_conv1d.weight` | 3072 x 4 | conv filter of the q channels; column 3 multiplies the current token |
| `layers.m.attention.k_conv1d.weight` | 9216 x 4 | conv filter of the k channels (same channel order as wk) |
| `layers.m.attention.v_conv1d.weight` | 4608 x 4 | conv filter of the v channels |
| `layers.m.attention.decay.A_log` | 24 | log of the decay rate; range -4.47..7.84 in layer 0 [C3] |
| `layers.m.attention.decay.dt_bias` | 24 | decay bias; range -10.2..3.8 in layer 0 [C3] |
| `layers.m.attention.o_norm.weight` | 1536 | per-element weight of the gated norm, index `h*64 + d` |
| `layers.m.attention.wo.weight` | 3072 x 1536 | output projection |

Head-major order of k, v, beta: vLLM views k as `[tokens, heads, 3, 128]` straight from the projection (V/gdp:938-959,
961-964), its fused decode kernel documents the channels as "head-major [heads, updates, dim]" (V/prep:147-170), and
llama.cpp's converter reorders wk, wv, w_beta and the k/v conv filters from that order into update-major for its own
kernel (L/conv:91-94, 119-125, 157-160). Three sources agree.

vLLM stacks `[wq; wk; wv; wo_gate]` into one projection (`wqkv_gate`) and `[w_decay; w_beta]` into another, and the
three conv filters into one [16896 x 4] filter in the order q, k, v (V/model:1165-1181, V/gdp:732-790). GDP weights
are served in BF16 by the reference: the checkpoint has no `qscale_weight` for them, and vLLM adds them to the MXFP8
exclude list for that reason: when `wo_gate`, `w_beta`, `w_decay` carry no scales, every `self_attn.*` of the linear-attention layers is excluded (V/fp8s:3-10, 26, 165-175).

## 4. Math, one token t

Input `x` [3072] BF16: the output of the mixer read (01 section 4.2). Indices: h head 0..23, j update 0..2, i key
dim 0..127, d value dim 0..63.

**Step 1 - projections** (BF16 operands, FP32 accumulate, BF16 results).

```
m  = [wq; wk; wv] x            [16896]   raw conv input, channels: q 0..3071 | k 3072..12287 | v 12288..16895
z  = wo_gate x                 [1536]    gate logits
a  = w_decay x                 [24]      decay logits     (BF16 output: V/gdp:1625-1636, V/gdp:1112-1129)
b  = w_beta  x                 [72]      beta logits, index h*3 + j
```

**Step 2 - causal depthwise convolution with SiLU**, per channel c, over this token's raw input and the raw inputs of
the three previous tokens of the sequence (zeros before the first token):

```
u[c] = W[c][0]*m_{t-3}[c] + W[c][1]*m_{t-2}[c] + W[c][2]*m_{t-1}[c] + W[c][3]*m_t[c]     FP32, in this order
y[c] = bf16( u[c] / (1 + exp(-u[c])) )
```

W is `q_conv1d` / `k_conv1d` / `v_conv1d` by channel range. Products and sum in FP32, result rounded to BF16
(V/prep:96-110: "FP32 products and accumulation order match `_causal_conv1d_update_kernel` bitwise").
The conv state keeps the last 3 **raw** inputs `m` (BF16), not the SiLU outputs (V/prep:85-108).

**Step 3 - split.** `qr[h][i] = y[h*128 + i]`, `kr[h][j][i] = y[3072 + (h*3 + j)*128 + i]`,
`v[h][j][d] = y[12288 + (h*3 + j)*64 + d]`.

**Step 4 - L2 norm of q and of each of the three keys** (FP32; V/fla-rec:128-131; L/nc:373-374):

```
qs[h]    = qr[h]    / sqrt( sum_i qr[h][i]^2    + 1e-6 ) * 128^-0.5
kn[h][j] = kr[h][j] / sqrt( sum_i kr[h][j][i]^2 + 1e-6 )
```

**Step 5 - gates** (FP32; V/gdp:672-681, 930-936; V/decay:31-34):

```
g[h]       = -exp(A_log[h]) * softplus(a[h] + dt_bias[h])        log decay, <= 0
             softplus(x) = log(1 + exp(x)), linear (= x) above 20 as in FLA/PyTorch
beta[h][j] = sigmoid(b[h*3 + j])                                  in FP32: "in bf16, any beta above ~0.998 rounds to 1"
```

`A_log` reaches 7.84, so `exp(A_log)` up to 2550: `g` can be very negative and `exp(g)` underflows to 0. That is
correct behaviour (the head forgets everything), not an error.

**Step 6 - state update.** State `S[h]` is a [64][128] FP32 matrix (value dim x key dim; V/gdp:868-889 "recurrent
shape (heads, value_dim, key_dim)"). In this order (V/fla-rec:123-149 after the expansion of V/gdp:122-148;
V/test-gdp:65-81):

```
S[h] = exp(g[h]) * S[h]                                    decay, once per token, before the first update
for j = 0, 1, 2:
    p      = S[h] kn[h][j]                                 [64]  what the state now answers for key j
    S[h]  += beta[h][j] * (v[h][j] - p) kn[h][j]^T         rank-1 correction
o[h] = S[h] qs[h]                                          [64]  read once, after the third update
```

Written as matrices: `S <- S (I - beta_j kn_j kn_j^T) + beta_j v_j kn_j^T`, applied for j = 0, 1, 2. Each
`(I - beta k k^T)` with |k| <= 1 and 0 < beta < 1 is a generalised Householder reflection; its eigenvalues are in
[0, 1], so the state cannot grow from the updates (same argument as Nibbler 02, section 4.6).

`p` for j = 1 uses the state after update 0, and so on: the three updates are sequential, not three independent
corrections of the decayed state. The value `v` is BF16 from step 2, converted to FP32.

**Step 7 - gated per-head RMSNorm** (`RMSNormGated`, norm_before_gate=False, silu; V/ln:346-393; V/gdp:792-797,
1572; L/nc:399-401):

```
r[h][d] = o[h][d] * silu(z[h*64 + d])                      gate FIRST (FP32)
n[h][d] = r[h][d] * rsqrt( mean_d r[h][d]^2 + 1e-5 ) * o_norm.weight[h*64 + d]
out_in  = bf16(n)                                          [1536]
```

`o` arrives as BF16 (the kernels store the output in the activation dtype, V/fla-rec:149-150), `z` is BF16.

**Step 8 - output projection.** `out = wo out_in`, [3072], BF16. This is the mixer output `y` that 01 section 4.3
writes into the streams.

## 5. Decode form (one new token)

Steps 1-8 as written. State per layer and sequence: S 24 x 64 x 128 FP32 = 768 KiB, conv history 3 x 16896 BF16 =
99 KiB. For 32 layers: 24 MiB + 3.1 MiB per sequence.

The reference decode on SM100 is FlashInfer's Cake kernel, which takes raw decay and beta logits, applies the three
updates without expanding them into steps, and computes `g` and `beta` inside in FP32 (V/gdp:560-649). The fallback is
FLA's recurrent kernel on the expanded steps (V/gdp:454-511). Both implement section 4.

A fused decode kernel of the reference does steps 1 (decay and beta part) and 2 together (V/prep:1-28).

## 6. Window form, spec decoding, prefill

### 6.1 The expansion: GDP = GDN over 3T steps

Every reference prefill and fallback path turns a token into three consecutive GDN steps (V/gdp:122-148; L/nc:383-396):

| step | q | k | v | beta | log decay |
| --- | --- | --- | --- | --- | --- |
| 3t + 0 | 0 | kn[j=0] | v[0] | beta[0] | g |
| 3t + 1 | 0 | kn[1] | v[1] | beta[1] | 0 |
| 3t + 2 | qs | kn[2] | v[2] | beta[2] | 0 |

and keeps only the output of step 3t + 2. With q = 0 at the first two steps their outputs are 0 and unused. (The
L2 norm of a zero q is 0 / sqrt(1e-6) = 0, harmless.) So **any correct Gated DeltaNet kernel** with DK = 128, DV = 64,
24 heads, per-step scalar decay and beta, L2 norm in the kernel and scale 128^-0.5 runs GDP if fed the expanded
sequence: Nibbler's existing GDN prefill and window code (Qwen4: DK = DV = 128) needs DV = 64 and 3x the steps, not a
new algorithm. llama.cpp even pads v to 128 to reuse its square-state kernel (L/nc:387-388).

### 6.2 Chunked prefill

The reference's portable prefill is FLA's `chunk_gated_delta_rule` over the 3T expanded steps (chunk size 64 steps,
V/gdp:160-204; V/fla-chunk). On SM100 it uses cuDNN's native GDP kernel ("Frost"), which applies the three updates
per token without expanding and computes decay and beta in-kernel (V/gdp:229-395, scale `q.shape[-1]**-0.5`, beta
sigmoid in-kernel, L2 norm in-kernel). The chunk algebra is the standard one (WY / UT transform per chunk, see Nibbler
02 section 4.4); nothing GDP-specific beyond the expansion. A chunk boundary of the expanded sequence should fall on a
token boundary (multiple of 3 steps) so the last state of a chunk is a token state: the reference's checkpoint stride
is "a whole number of its 64-update chunks for any Householder count" (V/gdp:437-450) and cuDNN counts expanded
updates (V/gdp:356).

### 6.3 Speculative windows and rollback

A window of W tokens is W x 3 steps. To roll back to "k tokens kept", the state after token k (step 3k - 1 of the
window) is needed. vLLM keeps one state slot per window token and starts the next round from slot
`num_accepted - 1` (V/gdp:454-511: "In steps: the last Householder step of the last accepted token", state index
repeated over the three steps). llama.cpp's replay keeps the inputs of pending tokens and counts updates, not tokens
(PR 35025: `n_pend = (n_rs_seq + 1) * n_upd`). The conv history rolls back by keeping the raw inputs of the window
(V/prep:85-92 reads the history starting at `num_accepted - 1`).

## 7. Cost (one decoded token, all 32 layers)

| Item | Bytes | Note |
| --- | --- | --- |
| wq, wk, wv, wo_gate, wo | 3,456 + 288 MiB BF16 = 3.66 GiB | the largest single weight group of the model (00 section 6) |
| w_decay, w_beta, conv, A_log, dt_bias, o_norm | 22 MiB | |
| state read + write | 2 x 24 MiB FP32 | per sequence; stays per sequence in a batch |

GDP weights are 42 % of all bytes read per token in the shipped BF16 form. They are the first place where an 8-bit or
4-bit trunk format pays (the reference itself runs them in BF16; quality impact unmeasured).

FLOPs per token: projections 2 x 3072 x 20064 = 123 MFLOP per layer; recurrence about 3 x (2 x 2 x 64 x 128) +
2 x 64 x 128 per head = 1.2 MFLOP per layer. Bandwidth-bound by far.

## 8. Other engines

| Engine | Difference | Effect |
| --- | --- | --- |
| llama.cpp (L/nc:352-403) | update-major layout after conversion; v zero-padded to 128 (square state 128 x 128); decay applied as `g` padded with zeros for steps 2, 3; q padded with zeros for steps 1, 2; output taken from the last step | Equivalent rewrite; 2x the state memory (128 x 128 instead of 64 x 128) |
| llama.cpp | `ssm_decay_min` clamp only if the GGUF has one; Nano has none | Same |
| vLLM Cake / cuDNN | in-kernel decay and beta from raw logits, FP32 | Same math; summation order differs |

## 9. Open questions

1. FLA's softplus is linear above 20 (V/decay:31-33). `a + dt_bias` above 20 does not change the result measurably
   (log(1 + e^20) - 20 = 2e-9), noted only for bit-exactness.
2. Rounding points inside cuDNN/Cake kernels (whether qs is rounded before the dot products) are not visible in the
   fork; Nibbler should keep q, k, beta, g and S in FP32 as FLA does (V/fla-rec:124-149).
3. The output `o` is rounded to BF16 before the gated norm in the FLA path; Qwen4's spec found the closing norm
   sensitive to rounding of very small `o` (Nibbler 02 trap list). Measure KLD with `o` in FP32 vs BF16.
