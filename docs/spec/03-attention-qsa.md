# 03 - Full attention with the QSA indexer

Written 2026-12-07 from the sources below. The PyTorch code decides the semantics; what llama.cpp, Basalt and Strata do
differently is in section 8. No reference code was run. Section 4.14 lists what the author checked with numpy on the
real checkpoint and what was not. A second engineer checked the file against the sources the same day: the section
"Verification (source check)" at the end says what was checked, what was changed and what is still unverified.
A third pass then compared every step with the code of llama.cpp and Basalt (Strata where it has the part), looking
for arithmetic that differs and for state the engines keep that sections 5 and 6 do not: section 8.5 and the section
"Verification (cross-implementation)".

Short names used in citations (`name:line`):

| short | file |
|---|---|
| `M` | `<ref>/transformers/qwen4_moe/modeling_qwen4_moe.py` (byte-identical to public transformers main, commit `4d3c8dcf`) |
| `Cfg` | `<ref>/transformers/qwen4_moe/configuration_qwen4_moe.py` |
| `Mask` | transformers `src/transformers/masking_utils.py`, same commit; copy in `<ref>/web/transformers-utils/` |
| `Cache` | transformers `src/transformers/cache_utils.py`, same commit; same folder |
| `L` | `<ref>/llama.cpp/src-models/qwen4exp.cpp` (byte-identical to public llama.cpp master, commit `8b8662c3`) |
| `Lmem` | llama.cpp `src/llama-memory-hybrid-idx.cpp`, same commit; copy in `<ref>/web/llama.cpp-extra/` |
| `Gops`, `Gtopk` | ggml `src/ggml-cpu/ops.cpp` and `src/ggml-cuda/top-k.cu`, same commit; copies in `<ref>/web/llama.cpp-extra/ggml/` |
| `Grope`, `Gli`, `Gcmake` | ggml `src/ggml-cuda/rope.cu`, `src/ggml-cuda/lightning-indexer.cu` and `src/ggml-cuda/CMakeLists.txt`, same commit as `L`; copies in `<ref>/web/llama.cpp-extra/ggml/` |
| `Lmemh` | llama.cpp `src/llama-memory-hybrid-idx.h`, same commit as `L`; copy in `<ref>/web/llama.cpp-extra/` |
| `Lold`, `Lmemold` | llama.cpp at the EARLIER commit `3cf03257` (2026-09-20; an ancestor of `8b8662c3`; the commit Basalt names as the source of its ggml parts, `B/CMakeLists.txt:2303`): `src/models/qwen4exp.cpp` and `src/llama-memory-hybrid-idx.cpp`; copies in `<ref>/web/llama.cpp-3cf03257/` |
| `B/` | `<basalt>-0.7.1/` |
| `S/` | `<dev>/Strata/` |
| `U`, `Sdpa` | transformers `src/transformers/modeling_utils.py` and `src/transformers/integrations/sdpa_attention.py`, same commit as `M`; copies in `<ref>/web/transformers-attn/` |
| `Vt`, `Vp`, `Vi` | vLLM (public, commit `2dcc6d11`): `tests/models/qwen4_exp/test_qsa_reference.py`, `vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py`, `vllm/models/qwen4_exp/common/qsa_indexer.py`; copies in `<ref>/web/vllm-qsa/` |

Scratch scripts behind the numbers: `<ref>/scratch/03-attention-qsa/` (`ckpt.py`, `t01`..`t08`).
Those of the source check: `<ref>/scratch/03-attention-qsa-verify/` (`ref_np.py`, `spec_np.py`,
`v01`..`v10`). Those of the cross-implementation check: `<ref>/scratch/03-attention-qsa-cross/`
(`x01_rope_engines.py`, `x02_rule_and_precision.py` and their logs).

## 1. What this part does

Ten of the 40 decoder layers (indices 3, 7, 11, ..., 39) hold a causal softmax attention with 16 query heads and 2
key/value heads of width 256; each head's output is multiplied by a sigmoid gate that comes out of the same matrix as
the queries, and the result is projected back to 2048. Beside it runs a small indexer (QSA): every token gets 4 index
queries and 1 index key of width 128, the index keys of every 4 consecutive tokens are averaged into one group key, and
each query token scores all complete groups. A token that sees more than 2,051 tokens attends only to the tokens of its
512 best-scoring groups plus the 0 to 3 tokens of the unfinished group at the end; a token that sees 2,051 or fewer
attends to all of them.

Where it sits, for a decoder layer `l` with `layer_types[l] == "full_attention"` (M:1525-1575):

```
4 streams (4 x 2048)
  -> PLE add                       only in layers that have one
  -> attention hyper-connection    mixes the 4 streams into one vector x (2048)
  -> THIS PART                     x (2048) -> y (2048)
  -> injection                     stream_j = stream_j + y * weight_j
  -> MLP hyper-connection -> MoE -> injection
```

- x is the only input besides the token's position. Four of the five matrices read the same x: `q_proj`, `k_proj`,
  `v_proj` (M:1443, 1448, 1449) and `index_qk_proj` (the indexer gets the same tensor, M:1458 and M:1329). The fifth,
  `o_proj`, reads the gated attention output u of 4.11 (M:1490).
- The part has no residual and no norm of its own in front; the hyper-connection does both.
- The cos/sin table is computed once per forward pass and shared by all ten layers (M:1664).
- The other 30 layers are linear attention (gated delta net) and use nothing of this file.
- The checkpoint has one more copy of this module, `mtp.layers.0.self_attn.*`, with the same shapes. The PyTorch model
  class drops those keys when loading (M:1002, M:2491). See open question 5.

## 2. Config values

All in `config.json` under `text_config` (`<models>/RadixArk-Qwen4-35B-A3B-NVFP4/config.json`).

| key | value | use |
|---|---|---|
| `hidden_size` | 2048 | width of x and y |
| `num_attention_heads` | 16 | query heads |
| `num_key_value_heads` | 2 | key/value heads; 16 / 2 = 8 query heads share one (M:1410) |
| `head_dim` | 256 | head width; attention scale 256^-0.5 = 0.0625 (M:1411) |
| `attention_bias` | false | no bias on q, k, v, o (M:1414-1425) |
| `attention_dropout` | 0.0 | not used at inference (M:1482) |
| `rms_norm_eps` | 1e-06 | epsilon of the four norms (M:1426-1427, M:1311-1312) |
| `rope_parameters.rope_theta` | 10000000 | base of the rotary frequencies (M:1070) |
| `rope_parameters.partial_rotary_factor` | 0.25 | rotated components = int(256 * 0.25) = 64 (M:1071-1073) |
| `rope_parameters.mrope_section` | [11, 11, 10] | frequencies per axis T, H, W (M:1057, M:1099) |
| `rope_parameters.rope_type` | "default" | plain frequencies, no scaling of cos/sin (M:1049-1053, 1075) |
| `rope_parameters.mrope_interleaved` | true | not read by the model code; it always interleaves (Cfg:140, M:1093-1102) |
| `partial_rotary_factor` (directly in `text_config`) | 0.25 | not read; M:1071 reads the one inside `rope_parameters` |
| `max_position_embeddings` | 1048576 | only stored (M:1044-1045); largest position the model is declared for |
| `indexer_n_heads` | 4 | index query heads (M:1301) |
| `indexer_kv_heads` | 1 | index key heads; must be 1 (M:1302, Cfg:238) |
| `indexer_head_dim` | 128 | index head width (M:1303). The class default is 256 (Cfg:161); config.json sets 128 |
| `indexer_budget` | 2048 | token budget; group budget = 2048 / 4 = 512 (M:1304, M:1227) |
| `indexer_compress_ratio` | 4 | tokens per group (M:1305, M:1325) |
| `layer_types` | 40 entries, `"full_attention"` at 3, 7, 11, 15, 19, 23, 27, 31, 35, 39 | which layers hold this part (M:1528-1532). The config class renames the entry to `"indexed_attention"` (Cfg:197-201) |
| `full_attention_interval` | 4 | not used: only read when `layer_types` is missing (Cfg:191-196) |
| `output_gate_type` | "sigmoid" | not used here: it is the gated delta net's gate (M:496). The sigmoid of this part is fixed in the code (M:1489) |
| `dtype` | "bfloat16" | dtype the reference runs in |

Checked by the config class: `indexer_kv_heads == 1`, `indexer_budget % indexer_compress_ratio == 0`, rotated
components (64) <= `indexer_head_dim` (Cfg:238-247).

## 3. Tensors

Prefix `model.language_model.layers.{l}.self_attn.` with l in {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}. All BF16. There
are no bias tensors. File and offset of each: `docs/spec/tensors-main.tsv`. Nothing of this part is quantised: the
`quantization_config` in config.json and `hf_quant_config.json` list only the 40 `layers.*.mlp.experts` (NVFP4) and
the PLE n-gram embedding (FP8), and `kv_cache_quant_algo` in `hf_quant_config.json` is null.

Matrices follow the `nn.Linear` convention: axis 0 = output, axis 1 = input, `out[r] = sum_c W[r][c] * in[c]`, row r
contiguous in the file (value (r, c) at byte `offset + 2 * (r * cols + c)`).

| name | shape | bytes | meaning and index layout |
|---|---|---|---|
| `q_proj.weight` | 8192 x 2048 | 33,554,432 | queries and gates. Row `512h + d`, d < 256: query of head h, component d. Row `512h + 256 + d`: gate of head h, component d. h = 0..15 |
| `k_proj.weight` | 512 x 2048 | 2,097,152 | keys. Row `256j + d`: key/value head j (0 or 1), component d |
| `v_proj.weight` | 512 x 2048 | 2,097,152 | values, same layout as `k_proj` |
| `o_proj.weight` | 2048 x 4096 | 16,777,216 | output. Column `256h + d`: head h, component d of the gated attention output |
| `q_norm.weight` | 256 | 512 | RMSNorm weight, one vector used for every query head. Gain = 1 + weight |
| `k_norm.weight` | 256 | 512 | RMSNorm weight, one vector used for both key heads. Gain = 1 + weight |
| `indexer.index_qk_proj.weight` | 640 x 2048 | 2,621,440 | Row `128h + d`, h = 0..3: index query head h. Row `512 + d`: the one index key. d = 0..127 |
| `indexer.q_layernorm.weight` | 128 | 256 | RMSNorm weight, one vector used for every index query head. Gain = 1 + weight |
| `indexer.k_layernorm.weight` | 128 | 256 | RMSNorm weight for the group key. Gain = 1 + weight |

Per layer 57,148,928 B; ten layers 571,489,280 B = 0.532 GiB (the "full attention 0.53" of AGENTS.md).

The norm weights are stored as offsets from 1 (M:80, M:95). Over the ten layers the stored values lie between -1.0547
and +2.0156, with means of 0.08 to 0.63 per tensor; 34 of the 40 tensors have their minimum between -1.06 and -0.93.
So gains lie between -0.0547 and 3.0156. Of the 7,680 gains, 64 are within 0.05 of zero (0 to 5 per tensor; such a
component is almost switched off) and 7 are negative, between -0.0547 and -0.0078: one each in layer 11 `k_norm`,
15 `q_norm`, 23 `indexer.k_layernorm`, 31 `indexer.q_layernorm`, 35 `k_norm`, 35 `indexer.k_layernorm` and 39 `q_norm`.
Keep the sign: do not clamp a gain at 0 and do not take its magnitude.

Loader anchors, layer 3, exact BF16 values:

```
q_proj.weight[0][0:3]   = -0.033203125, 0.0068664551, 0.0003147125      [1][0] = -0.0307617188
q_proj.weight[256][0:3] =  0.0327148438, 0.0003986359, 0.0289306641     [8191][2047] = -0.003326416
k_proj.weight[0][0:3]   = -0.0139160156, 0.008605957, -0.0100708008     [256][0] = -0.0013961792
v_proj.weight[0][0:3]   =  0.0125732422, 0.0006484985, 0.0295410156
o_proj.weight[0][0:3]   =  0.002822876, -0.0505371094, 0.0184326172     [1][0] = 0.0092163086   [0][4095] = -0.0039978027
indexer.index_qk_proj.weight[0][0:3]   = -0.007598877, 0.0191650391, -0.0017929077
indexer.index_qk_proj.weight[512][0:3] = -0.0366210938, -0.1098632812, 0.0261230469
q_norm.weight[0:3] = 0.2578125, 0.0986328125, 0.55859375                k_norm.weight[0:3] = 0.341796875, 0.025390625, 2.015625
indexer.q_layernorm.weight[0:3] = -0.0100097656, 0.1162109375, 0.44921875
indexer.k_layernorm.weight[0:3] = -0.9609375, 0.47265625, 0.498046875
```

## 4. The math

One sequence, no padding, no batch. (The reference also handles padded and packed batches through cumulative token
counts, M:1117-1247 and Mask:1623-1712; with one unpadded sequence those counts are 0, 1, 2, ..., and the rank of a token
equals its cache index.)

### 4.0 Notation

```
t          index of a token in its sequence, 0-based; also the index of its cell in the K/V cache
T = t + 1  number of tokens that token t can see, itself included
p          rotary position of token t. Text only: p = t
x          the part's input for token t: 2048 values, BF16
H = 16 query heads      HK = 2 key/value heads      D = 256 head width      REP = H / HK = 8
HI = 4 index query heads                            DI = 128 index width
R = 4 tokens per group  BUDGET = 2048 tokens        GB = BUDGET / R = 512 groups
ROT = 64 rotated components per vector              HALF = 32 frequencies
```

Steps 4.4 to 4.11 are in the order the reference executes them (M:1431-1491).

### 4.1 RMSNorm, used four times (M:76-96)

```
N(v; w)[d] = v[d] * rsqrt( (1/n) * sum_e v[e]^2 + 1e-6 ) * (1 + w[d])          n = len(v) = len(w)
```

- Order: first `v * rsqrt(mean + eps)`, then times `(1 + w)` (M:88, M:95). The epsilon is inside the root.
- The mean runs over one head's components (256, or 128 in the indexer), never across heads. The weight vector is the
  same for every head.
- Reference dtype: v is converted from BF16 to float32, everything is float32, the result is rounded to BF16 (M:92-96).

### 4.2 Rotary table (M:1041-1102; positions M:1632-1642; called once per pass M:1664)

```
inv_freq[i] = 1 / ( 1e7 ^ (2i / 64) ) = 1e7 ^ (-i / 32)        i = 0..31       float32  (M:1077)
              inv_freq[0] = 1    [1] = 0.60429639    [2] = 0.36517414    [31] = 1.6548171e-07
```

Every token has three position numbers pT, pH, pW (time, height, width). For text all three equal p (M:1632-1642:
no positions given -> `arange + cached length` on every axis). Each frequency index uses one axis (M:1093-1101):

```
axis(i) = T   if i mod 3 == 0        i = 0, 3, ..., 30        11 frequencies
          H   if i mod 3 == 1        i = 1, 4, ..., 31        11 frequencies
          W   if i mod 3 == 2        i = 2, 5, ..., 29        10 frequencies
angle[i] = float32(p_axis(i)) * inv_freq[i]                   one float32 multiplication (M:1085)
c[i] = cos(angle[i])      s[i] = sin(angle[i])                float32, then rounded to BF16 (M:1086-1091)
```

`mrope_section` = [11, 11, 10] only sets where the H and W patterns stop (below index 3*11 and 3*10). The reference
stores c and s twice in a row (64 values each, M:1102); `c[i]` here is entry i and entry i + 32 of that.

**Text:** pT = pH = pW = p, so `c[i] = cos(p * inv_freq[i])`, `s[i] = sin(p * inv_freq[i])`: ordinary one-dimensional
rotary embedding with 32 frequencies. The sections and the interleaving change nothing for text.

With images or video the three numbers differ for vision tokens, and text after an image continues at
`largest vision position + 1` (M:2109-2200, M:2272-2319), so p is no longer t. Not covered here.

Precision of the reference table, measured with numpy over every position (`t04b_rope_all.py`):

| positions up to | largest difference between the float32 angle and the exact `p * 1e7^(-i/32)` | where |
|---|---|---|
| 4,095 | 0.0001 rad | i = 1 |
| 65,535 | 0.0022 rad | i = 1 |
| 131,071 | 0.0044 rad | i = 1 |
| 500,000 | 0.0176 rad | i = 1 (0.0164 at i = 2, 0.0088 at i = 3, 0.0051 at i = 4) |
| 1,048,575 | 0.0354 rad | i = 1 |

- i = 0 is exact at every position (inv_freq = 1, p < 2^24).
- Rounding cos and sin to BF16 adds up to 0.002 to each value at every position; `c^2 + s^2` then differs from 1 by up
  to 0.0055.
- The float32 value of `inv_freq[i]` depends on the platform's power function; 1 ulp of it (6e-8 relative) moves the
  angle as much as the product's rounding does. So the reference's angles are not defined to the last bit. llama.cpp
  and Basalt each compute them another way (section 8).

### 4.3 Rotation (M:1250-1254, M:1257-1292)

```
Rot(v; c, s):    for i in 0..31:
                     out[i]      = v[i]      * c[i]  -  v[i + 32] * s[i]
                     out[i + 32] = v[i + 32] * c[i]  +  v[i]      * s[i]
                 out[d] = v[d]                                  for d >= 64
```

The same for vectors of 256 (attention) and of 128 (indexer): always components 0..63, pairs (i, i + 32). Reference
dtype: BF16 operands and BF16 results.

### 4.4 Projections (M:1442-1449, M:1329-1336)

```
qg = q_proj * x                                   8192
     qraw[h][d] = qg[512h + d]                    h = 0..15, d = 0..255          the query
     gate[h][d] = qg[512h + 256 + d]                                             the gate, used only in 4.11
kraw[j][d] = (k_proj * x)[256j + d]               j = 0..1
v[j][d]    = (v_proj * x)[256j + d]
ik = indexer.index_qk_proj * x                    640
     iqraw[h][d] = ik[128h + d]                   h = 0..3, d = 0..127           index queries
     r[d]        = ik[512 + d]                    d = 0..127                     raw index key
```

Reference dtype: BF16 weights, BF16 x, BF16 result; the precision of the sums inside is the backend's.

### 4.5 Query and key (M:1447-1452)

```
q[h] = Rot( N(qraw[h]; q_norm), c, s )            h = 0..15          (16, 256)
k[j] = Rot( N(kraw[j]; k_norm), c, s )            j = 0..1           (2, 256)
```

c, s are those of the token's own position. `v` gets no norm and no rotation. `gate` gets neither.
Then k and v become cell t of the cache, before anything is selected (M:1454-1455): `K[t] = k`, `V[t] = v`.

### 4.6 Index queries (M:1334-1335)

```
iq[h] = Rot( N(iqraw[h]; indexer.q_layernorm), c, s )         h = 0..3        (4, 128)
```

Same c, s as in 4.5 (the token's own position); components 0..63 of the 128 are rotated.

### 4.7 Group keys (M:1336-1351, M:1117-1181)

Group g = tokens 4g, 4g+1, 4g+2, 4g+3, counted from the first token of the sequence. It is complete once token 4g+3
exists. The borders never move.

```
m[g]  = ( r[4g] + r[4g+1] + r[4g+2] + r[4g+3] ) / 4                               (128)
kg[g] = Rot( N(m[g]; indexer.k_layernorm), c(4g), s(4g) )                         (128)
```

- r is the raw index key of 4.4: no norm and no rotation before the mean (M:1336).
- `c(4g), s(4g)`: the table of the group's FIRST token (M:1349-1351 take member 0), not of its last and not a mean.
- Order: mean, then norm, then rotation (M:1348-1351).
- Reference dtype: the mean is taken in float32 from the BF16 values and rounded to BF16 (M:1348); norm and rotation as
  in 4.1 and 4.3.

The reference evaluates the same expression for the unfinished last group too, with zeros for the missing members and
still dividing by 4 (M:1160-1176, M:1348). That key can never be selected (4.9) and is overwritten when the group
completes (Cache:393-405). An engine does not need it.

### 4.8 Scores (M:1359-1360)

For query token t and every complete group g that t can see (4.9):

```
score[t][g] = (1 / sqrt(128)) * sum_{h=0..3} max( 0, sum_{d=0..127} iq_t[h][d] * kg[g][d] )
```

- ReLU per head first, then the sum over the 4 heads. `relu(sum of the heads)` would be a different number.
- 1/sqrt(128) = 0.0883883476. In exact arithmetic it scales all scores alike and cannot change their order. Scores
  are >= 0.
- Reference dtype: float32, computed from the BF16 values of iq and kg. The reference applies the factor last, as a
  float32 division of the summed head scores by sqrt(128) (M:1360). That rounding can map two sums that differ in
  their last bit to the same score, i.e. make a tie that the unscaled sums do not have (2 of the 7 positive ties at
  the cut found by check V10 are of this kind).

### 4.9 Selection (M:1184-1247, M:1105-1114)

```
cg   = floor(T / 4)                    complete groups that token t sees; the group that t itself completes counts
cand = { g : 0 <= g < cg }
top  = the min(512, cg) groups of cand with the highest score[t][g]
S_t  = { 4g + j : g in top, j = 0..3 }   union   { 4cg, ..., t }
```

The second set is the unfinished group: T mod 4 tokens (0 to 3), the query token included. It is added outside the
budget (M:1238-1240). (The reference runs a top-k with k = min(512, stored rows) over all stored rows, with -inf for
g >= cg, and drops picks that are -inf (M:1221-1228, M:1114); the result is the set above. The tail sits behind a
keyword argument `include_tail` whose default is on (M:1189, M:1238); nothing in the model file or in the other
transformers files read for this spec (`Mask`, `Cache`, `U`, the generation utilities of the same commit) passes it.)

What follows:

| T (tokens seen) | cg | S_t | size |
|---|---|---|---|
| <= 2,051 | <= 512 | all tokens 0..t | T |
| 2,052 | 513 | 512 of the 513 groups | 2,048 |
| 2,053 | 513 | 512 of 513 groups + cell 2052 | 2,049 |
| 2,055 | 513 | 512 of 513 groups + cells 2052..2054 | 2,051 |
| 2,056 | 514 | 512 of 514 groups | 2,048 |
| any T >= 2,052 | >= 513 | 512 groups + (T mod 4) tail cells | 2,048 + (T mod 4) |

- **When selection applies:** not at "more than 2,048 tokens" but at more than 512 complete groups: T >= 2,052
  (t >= 2,051). Up to T = 2,051 this part is plain causal attention and the scores have no effect on the result.
- **Per query token:** every token has its own candidate count and its own top-512.
- **Shared by all heads:** one set S_t for the 16 query heads and both key/value heads.
- **Per layer:** each of the ten layers has its own indexer weights, its own group keys and its own S_t.
- **Causal by construction:** S_t holds no cell above t. There is no other mask (Mask:1593-1620: the selection alone
  becomes the attention mask).
- **Whole groups:** S_t is at most 512 runs of 4 consecutive cells plus one run of 0 to 3 cells.
- **No guaranteed self-attention above the budget:** when T mod 4 == 0 and cg > 512 the token's own group (which it
  has just completed) competes like every other group. If it loses, the token attends neither to itself nor to its
  three predecessors. With the real weights and synthetic inputs the own group lost for 0.6 to 10 % of such tokens
  in the 7 runs with Gaussian or sinusoid inputs and for none in the 4 runs with slowly drifting inputs (check V10);
  real hidden states were not tested. An engine must not force the token's own cell into S_t.
- **Deterministic except for ties:** no randomness is involved (dropout is off, M:1482). The reference picks with
  `torch.topk`, whose result for equal scores is not defined; its stable-sort branch (M:1108-1110) is never reached,
  because the only caller does not pass the flag (M:1228). Two kinds of tie can sit at the cut (512th against 513th
  score). Numbers from check V10: real weights of layers 3, 7, 19, 23 and 39, synthetic inputs, reference dtypes,
  11 runs; real hidden states were not tested.
  - **Score exactly 0** (all four head sums <= 0). It changes S_t only when fewer than 512 candidates score above
    0, i.e. in a zone just above the budget: with a share z of zero-score groups, up to about cg = 512 / (1 - z).
    Inside that zone it is frequent: 20 to 76 tokens had such a tie in nine runs (the last one at cg = 521 to 557; z
    was 0.02 to 0.03 on average), 310 in the run with the most zeros (z up to 0.35, last tie at cg = 771) and none
    in one run (z = 0.0005); that is 21 to 77 % of the tokens between t = 2051 and a run's last tie. The reference's
    own choice among the zero-score groups is then arbitrary, and it changes the output: the attention weights do
    not depend on the index scores.
  - **Equal positive float32 scores:** 7 cases in 73,439 restricted tokens, about one per 10,000 tokens and layer;
    2 of them are equal only after the division by sqrt(128) (4.8).

  See open question 1.
- **Sensitive at the cut:** which group is 512th and which 513th depends on float32 scores computed from 16-bit values.
  An engine with other rounding can pick a different group there. See open question 3.

### 4.10 Attention (M:1365-1399, M:1411, M:1465-1486; mask Mask:1571-1620)

```
for h in 0..15:      j = h div 8                                      query heads 0..7 use key/value head 0, 8..15 head 1
    a[h][c] = 0.0625 * sum_{d=0..255} q[h][d] * K[c][j][d]            c in S_t
    w[h][c] = exp(a[h][c]) / sum_{c' in S_t} exp(a[h][c'])
    o[h][d] = sum_{c in S_t} w[h][c] * V[c][j][d]                     (16, 256)
```

- Cells outside S_t have weight exactly 0: the reference masks them with -inf (boolean mask) or adds the most negative
  BF16 number (Mask:1608-1620).
- 0.0625 = 256^-0.5 (M:1411, passed on at M:1483).
- The order of the cells in S_t does not matter.
- Which function the reference runs: it is picked by `config._attn_implementation` (M:1472-1474). When the caller
  asks for none, transformers sets "sdpa" (U:1856) and falls back to eager only for a model class that does not allow
  sdpa (U:1654-1672, U:1882-1889); this class allows it (M:1001). So a default PyTorch run of this model does not
  execute the eager function (M:1377-1399) but PyTorch's built-in scaled-dot-product attention, with the boolean
  selection mask (Mask:1612-1614), the scale 0.0625 and query head h on key/value head h div 8 (Sdpa:119-128,
  Sdpa:183-192). The eager function runs only with `attn_implementation="eager"`. Both compute the formula above.
- Reference dtype, eager path (M:1387-1397): products and the scaling in BF16, softmax in float32 and rounded to BF16
  (M:1394), weighted sum in BF16. On the default sdpa path the products, the softmax and the weighted sum happen
  inside one PyTorch function on BF16 tensors; its internal precision is the backend's and was not checked (no
  PyTorch source or build on this machine). The float32 softmax is a property of the eager path only.

### 4.11 Gate and output (M:1488-1490)

```
u[256h + d] = o[h][d] * sigmoid(gate[h][d])              sigmoid(z) = 1 / (1 + exp(-z))        (4096)
y = o_proj * u                                           (2048)
```

The gate is the second half of each head's `q_proj` output, exactly as projected: no norm, no rotation, no bias.
Reference dtype: BF16 throughout.

### 4.12 Reference dtypes in one table

| step | computed in | result stored as |
|---|---|---|
| the five projections (4.4, 4.11) | BF16 weights and inputs; sums: backend | BF16 |
| RMSNorm (4.1) | float32 | BF16 |
| inv_freq, angle, cos, sin (4.2) | float32 | BF16 |
| rotation (4.3) | BF16 | BF16 |
| mean of 4 raw index keys (4.7) | float32 | BF16 |
| scores (4.8) | float32 | float32 |
| attention products and scale (4.10) | eager: BF16. sdpa (the default): inside PyTorch, backend | BF16 |
| softmax (4.10) | eager: float32. sdpa (the default): inside PyTorch, backend | BF16 |
| weighted sum of values (4.10) | eager: BF16. sdpa (the default): inside PyTorch, backend | BF16 |
| sigmoid and gating (4.11) | BF16 | BF16 |
| cache: K, V, group keys, raw keys of the unfinished group | | BF16 |

Because the sums inside the BF16 matrix products are the backend's business, and because the default attention path
(sdpa) keeps its intermediate precision inside PyTorch, a bit-exact PyTorch result is not defined by the source.
Tolerances have to come from a PyTorch run, which must state the attention implementation it used (open question 6).

### 4.13 All constants

```
RMSNorm epsilon 1e-6        gain = 1 + stored weight
theta 1e7                   32 frequencies 1e7^(-i/32)         rotated components 0..63, pairs (i, i + 32)
attention scale 0.0625      key/value head of query head h: h div 8
index score scale 1/sqrt(128) = 0.0883883476 (order-neutral in exact arithmetic, see 4.8)
group size 4                group budget 512                   first token with a restricted set: t = 2051
```

### 4.14 What was checked, and how

All with numpy on the CPU, real checkpoint, Python `-I`. No PyTorch on this machine, so nothing was compared with a
run of the reference code.

1. Names, dtypes, shapes of section 3: from the file headers (`tensors-main.tsv`), all ten layers.
2. Norm weights of all ten layers and of `mtp.layers.0` (`t01_norms.py`): range and minima near -1 as in section 3.
   This fits "gain = 1 + weight" and not "gain = weight"; Basalt's converter adds 1 as well
   (`B/tools/convert/checkpoint.py:507`).
3. Equivalence of three forms on the real weights of layer 3 with synthetic inputs, float64, ties to the lower group
   index (`t03_forms.py`): (A) one pass over the whole sequence as in 4.4 to 4.11; (B) the reference's cached path as
   read from M:1117-1247 and Cache:354-407 (window buffer, retained group, stored group keys, cumulative counts), fed
   one token at a time, as one window, in windows of 16 and in windows of 1 to 9; (C) the decode form of section 5.
   240 tokens with a budget of 32, and 2,300 and 4,200 tokens with the real budget of 2,048. Result: every token selects the same
   cells in all forms (so the outputs are the same), and the group keys of (C) equal those of (A); set size is T up to
   512 complete groups and 2,048 + T mod 4 after; the first restricted token is t = 2051. Rollback: 48 cases (4 context
   lengths, windows of 1, 5 and 16, 0 to 4 or W - 1 rows kept), reference crop rule (Cache:409-445) against the rule
   of section 6: same selections as if the rejected tokens had never been seen. The rollback cases have restricted
   sets in the run with the budget of 32 and in the 4,200-token run (there they lie near 2,100 tokens). This checks
   sections 5 and 6 against the one-pass definition as read from the source, not the reading itself.
4. Rotary numbers of 4.2 (`t04_rope.py`, `t04b_rope_all.py`), with numpy's float32 power function standing in for
   PyTorch's.

Not checked here: anything on real hidden states (needs the whole model). BF16 arithmetic (by emulation) and the
frequency of ties (on synthetic inputs) were added by the source check at the end of this file (V6, V10).

Test vectors for an implementation of this file, layer 3, exact formulas in float64 on the BF16 weight values
(`t06_anchor.py`, `t07_anchor_idx.py`). Input `x_t[c] = sqrt(2) * sin(0.37 * c + 0.11 + 0.5 * t)`, c = 0..2047,
position p = t. A float32 implementation should agree to about 5 digits. A second program written from the formulas
and index layouts of this file alone, token by token as in 5.2, reproduces them (`t08_spec_recheck.py`).

```
attention, tokens 0..2, result for token 2:
  q[0][0:3]  =  0.62044091,  0.34597108,  0.95048286              (after norm and rotation)
  k[1][0:3]  =  0.39617693, -0.25140593, -0.02640690              (after norm and rotation)
  gate[0][0:3] = -0.16862577, 0.31138392, -1.28009904
  w[0][cells 0..2]  = 0.016633, 0.280901, 0.702466      w[8]  = 0.009617, 0.124404, 0.865979
  w[15][cells 0..2] = 0.010977, 0.143862, 0.845161
  y[0:4]     =  0.75167706, -0.35197894,  0.25689307, -0.62230373         rms(y) = 0.96059393

indexer, tokens 0..7:
  r of token 0 [0:3] = 0.69144288, 4.95125848, -0.54050952
  kg[0][0:3] = -0.01285481, 2.01144093, 0.10698684      kg[1][0:3] = -1.07402720, 2.65775544, 0.65870064
  token 3:  iq[0][0:3] = 0.21807581, 0.84070026, 1.11173046
            head sums with kg[0] = 74.889353, 19.722126, -17.625403, -60.453142          score = 8.36255230
  token 7:  iq[0][0:3] = 0.02055628, 0.13037689, 0.21783030
            head sums with kg[0] = -97.646291, -49.704774, 8.682035, 58.125781           score = 5.90503241
            head sums with kg[1] = 64.550790, 38.035558, -5.254509, -45.162495           score = 9.06743777
```

## 5. Decode form

### 5.1 State of one full-attention layer for one sequence, after n tokens

| item | shape | content | reference dtype and bytes |
|---|---|---|---|
| `K` | (n, 2, 256) | k of 4.5 for every token: after norm and rotation | BF16, 1,024 B per token |
| `V` | (n, 2, 256) | v of 4.4 for every token: the raw projection | BF16, 1,024 B per token |
| `KG` | (floor(n/4), 128) | kg[g] of 4.7 for every complete group: after mean, norm and rotation | BF16, 256 B per group = 64 B per token |
| `TAIL` | (n mod 4, 128), at most 3 rows | raw index keys r of the tokens of the unfinished group, 4*floor(n/4) .. n-1 | BF16, at most 768 B |
| `n` | integer | tokens in the cache | |
| `p0` | integer | rotary position of token 4*floor(n/4). Text: equal to 4*floor(n/4), so it need not be stored | |

Nothing else. The index queries, the gate, q and all scores are used once and dropped.

How the reference holds the same state (`DynamicCompressedLayer`, Cache:324-407; K and V at Cache:127-146):

- keys (1, 2, n, 256) and values (1, 2, n, 256), BF16, grown by concatenation.
- `compressed_states["indexer"]`: (1, ceil(n/4), 128) BF16. One row more than `KG` when n mod 4 != 0: the
  never-selectable key of the unfinished group (4.7).
- `compression_tails["indexer"]`: (1, 4, 256) BF16 = 2,048 B. Slot s holds, for the s-th token of the unfinished
  group, its raw key (128), its cos (64) and its sin (64); unused slots are zero (M:1340, M:1160-1179). The cos/sin of
  slot 0 are what `p0` stands for.
- A history of raw groups, only while recording for speculative decoding is switched on (section 6).

Size, ten layers, 16-bit K and V:

| n | K + V | KG at 16 bit | KG at float32 |
|---|---|---|---|
| per token | 20,480 B | 640 B | 1,280 B |
| 32,768 | 0.67 GB | 21 MB | 42 MB |
| 131,072 | 2.68 GB | 84 MB | 168 MB |
| 500,000 | 10.24 GB | 320 MB | 640 MB |
| 1,048,576 | 21.47 GB | 671 MB | 1,342 MB |

### 5.2 One new token

Token t = n arrives with input x and position p (text: p = n).

```
1. qg, kraw, v, ik                   as in 4.4
2. q, k                              as in 4.5
   K[t] = k      V[t] = v
3. slot = t mod 4
   slot < 3:    TAIL[slot] = r                                       (slot 0: p0 = p)
   slot == 3:   m = ( TAIL[0] + TAIL[1] + TAIL[2] + r ) / 4
                KG[t div 4] = Rot( N(m; indexer.k_layernorm), c(p0), s(p0) )        text: p0 = p - 3
                TAIL becomes empty
4. cg = (t + 1) div 4
   a. cg <= 512  (t <= 2050):    S = { 0, ..., t }
   b. cg >= 513  (t >= 2051):    iq                                  as in 4.6
                                 score[g] = sum_{h=0..3} max(0, iq[h] . KG[g])        g = 0 .. cg-1
                                 top = the 512 groups with the highest score
                                 S = { 4g + j : g in top, j = 0..3 }  union  { 4cg, ..., t }
5. o, u, y                           as in 4.10 and 4.11, over S
6. n = t + 1
```

- Steps 2 and 3 come before 4 and 5: the token attends to its own cell, and with slot == 3 its own, just completed
  group is a candidate. Above the budget that group is then its only way to attend to itself.
- Step 4b leaves out the factor 1/sqrt(128). In exact arithmetic the order of the scores is the same. In float32 the
  reference's division can turn two sums that differ in their last bit into a tie (4.8) that the engine does not
  have; the engine's pick is then one of the two the reference may make.
- **Below the budget (n <= 2050, the new token sees T <= 2051):** dense causal attention over T cells; cost grows
  with T. The indexer only keeps its state up to date (step 3). The index queries are not needed: rows 0..511 of
  `index_qk_proj` can be skipped, only rows 512..639 are used.
- **Above the budget (n >= 2051):** attention over 2,048 + (T mod 4) cells, constant cost; scoring and top-512 over
  floor(T/4) group keys, cost growing with T (section 7.4).
- Check 3 of 4.14 and checks V4 and V5 of the source check confirm that these steps give the same sets and outputs
  as the one-pass definition.

### 5.3 Cutting the cache

To go back to a length L < n the state must become: K, V rows < L; KG rows < floor(L/4); TAIL = raw index keys of
tokens 4*floor(L/4) .. L-1. The state of 5.1 holds raw keys only for the current unfinished group. So without extra
data the possible cuts are those to a multiple of 4 (TAIL empty) and those inside the current unfinished group; for any
other L either the up to 3 tokens after the last multiple of 4 are processed again, or the raw keys are kept (128
values per token per layer; llama.cpp does this, section 8), or they come from a window's scratch (section 6).

**A saved point.** To come back later to a length L that the cache has passed (the next request of a conversation
that shares a prefix), this part needs, per layer: n = L, the TAIL as it was at L (0 to 3 raw keys) and p0. K, V and
KG need no copy as long as their rows below L are not overwritten in between: KG rows below floor(L/4) depend on
tokens below 4*floor(L/4) only. Basalt's conversation checkpoints hold exactly that for each full-attention layer:
its 3-key tail, plus two items that only its own selection rule needs (8.5)
(`B/src/models/qwen4exp/conversation/conversation_state.cpp:156-172`, `:233-256`). A saved point is only useful
where the rest of the model can go back too; the linear-attention layers have a running state without cells, which
can only be restored from a copy (their spec file).

**No edits in the middle.** Group borders are counted from the first token of the sequence (4.7). Removing or
inserting tokens before the end moves every later border, and every group key from that point on must be built again
from raw keys. The state of 5.1 cannot do that. llama.cpp can, because every cell keeps its raw key (8.5). Nibbler
does not need it as long as a sequence is only extended and cut at its end.

## 6. Window form

W consecutive tokens (W <= 16) in one pass, as in speculative verification. (Added by the critic: 16 is the
planning figure of this file's checks and costs, not a limit of the model. Nothing in the math below depends on
it; DFlash 2 windows have W = 8, `08-dflash2.md` 4.7, and lookup drafts may be longer, `11-basalt-decode.md` I1.
Only buffer sizes depend on the largest W an engine allows.) Rows i = 0..W-1 are tokens t_i = n + i with
inputs x_i and positions p_i (text: p_i = t_i). The committed state is that of 5.1 at length n.

### 6.1 The pass

```
A. per row:      qg_i, kraw_i, v_i, ik_i;  then q_i, k_i, iq_i, r_i, gate_i               (4.4 to 4.6)
B. all rows:     K[t_i] = k_i     V[t_i] = v_i
C. per group that completes inside the window (rows with t_i mod 4 == 3; at most ceil(W/4), i.e. 4 for W = 16):
                 its four raw keys are the committed TAIL rows (tokens < n) and r_0 .. r_i (tokens >= n)
                 KG[t_i div 4] as in step 3 of 5.2
D. per row:      cg_i = (t_i + 1) div 4
                 S_i from KG[0 .. cg_i - 1] and the tail cells 4*cg_i .. t_i               (step 4 of 5.2)
                 o_i, u_i, y_i                                                             (step 5 of 5.2)
```

### 6.2 What depends on what

- Row i reads K/V cells up to t_i only and group keys below cg_i only. Cells and group keys that belong to later rows
  are never in S_i. So all rows can be written first (B, C) and no row sees the future.
- Row i may read what rows <= i of the same window wrote: its own cell, the cells of earlier rows, and the group key
  of any group completed at a row <= i (its own row included). Those values come from the projections of A alone, not
  from any attention result.
- **Nothing chains from row to row inside this part.** After A, B and C every row of D is independent: its own cg_i,
  its own scores and top-512, its own softmax. (Row i of the next layer needs row i's y of this layer, as in every
  layer.) The reference computes a window in the same order: cache update for all rows (M:1454-1455), indexer for all
  rows (M:1457-1463), then attention with one mask row per query (M:1465-1486).
- The rows differ in cg_i and in their tail cells, so they cannot share one selection. With cg_i > 512 the group
  keys can be read once and scored against the 4 * W index queries.
- Per-row counts must come from the row's own t_i. Taking the window's last row for all rows lets earlier rows see
  later tokens.

### 6.3 Keeping only the first k rows (0 <= k <= W)

The new length is n' = n + k.

| state | what to do |
|---|---|
| `K`, `V` | Cells >= n' are dead. Nothing to restore: the next tokens overwrite them |
| `KG` | Rows >= floor(n'/4) are dead (their group was completed by a rejected row) and are written again when the group completes. Rows of groups completed by kept rows stay: they depend on tokens < n' only. The number of valid rows is floor(n'/4), derived from n' |
| `TAIL` | Must become the raw index keys of tokens 4*floor(n'/4) .. n'-1. Sources: the TAIL as it was before the window for tokens < n, and r_0 .. r_{k-1} for tokens >= n |
| `p0` | Position of token 4*floor(n'/4) |

So the only data that must survive the pass are the pre-window TAIL (3 x 128 values per layer) and the window's raw
index keys (W x 128 values per layer). If the pass never writes the committed TAIL (C reads it, D does not need it),
there is nothing to undo at all: committing is copying at most 3 raw keys and setting n.

How the references do it:

- transformers: with recording switched on, every forward pass stores its cumulative counts and its raw groups
  (Cache:378-381). `crop(-r)` finds the pass that contains the new end, takes that end's raw group, zeroes the rejected
  members and makes it the new retained group; it cuts the group keys to ceil(n'/4) rows and K and V to n' cells
  (Cache:409-445). The row of the unfinished group may then hold a stale key computed with rejected tokens; it cannot be
  selected and is overwritten on the next pass.
- Basalt: copies the 3-key TAIL before the window, appends the rows' keys in order during the pass, and on commit
  restores the copy and appends the kept rows again, which recomputes the group keys they complete
  (`B/src/models/qwen4exp/decode/verify/record_qsa.cpp:223-247`,
  `B/src/models/qwen4exp/kernels/native_qsa_indexer_body.inc:89-104`). Its commit refuses k = 0: a window always
  keeps at least its first row (`B/src/models/qwen4exp/decode/verify/commit.cpp:225`). The table above holds for
  k = 0 too (check V9 includes it), so Nibbler is free to verify windows whose first row can be rejected.
- llama.cpp: no window scratch. Rejected tokens are removed from the cache; that records, per sequence, the position
  from which group keys are no longer valid (Lmem:158-192). The next batch builds the list of the sequence's cells
  and groups again and pools every group from that position on out of the raw keys that every cell keeps
  (Lmem:417-430, Lmem:649-734, L:851-873). Group-key slots in removed cells are not cleared; they cannot be reached,
  because groups are found through the cells that exist.

The cross-implementation check looked for anything else that either engine restores or keeps for a rollback of this
part and found nothing (8.5): pre-window TAIL, the window's raw keys, n' and p0 are the whole story.

Check 3 of 4.14 ran both rules against "never saw the rejected tokens": same selections in all 48 cases. Check V9 of
the source check repeated it with two other programs: same selections and outputs in 104 window passes.

## 7. Cost per decoded token

### 7.1 Weights read (as shipped, BF16)

| tensor | bytes per layer | multiply-adds per layer | note |
|---|---|---|---|
| `q_proj` | 33,554,432 | 16,777,216 | half of it (16,777,216 B) is the gate |
| `o_proj` | 16,777,216 | 8,388,608 | |
| `index_qk_proj` | 2,621,440 | 1,310,720 | key rows 512..639: 524,288 B, 262,144 multiply-adds. Query rows 0..511 (2,097,152 B, 1,048,576) only when T >= 2,052 |
| `k_proj` | 2,097,152 | 1,048,576 | |
| `v_proj` | 2,097,152 | 1,048,576 | |
| 4 norm vectors | 1,536 | | |
| sum, one layer | 57,148,928 | 28,573,696 | |
| ten layers | 571,489,280 (0.532 GiB) | 285,736,960 | 2.10 ms at 272 GB/s |

### 7.2 State read and written, per layer (K and V at 16 bit)

| item | read | written |
|---|---|---|
| `K` | 1,024 B x size(S) | 1,024 B |
| `V` | 1,024 B x size(S) | 1,024 B |
| `KG` | only when T >= 2,052: 128 values x floor(T/4) | 128 values on every 4th token |
| `TAIL` | 3 x 128 values on every 4th token | 128 values on 3 of 4 tokens |

size(S) = T up to 2,051, then 2,048 + (T mod 4). At the maximum: 2,100,224 B of K and 2,100,224 B of V per layer,
42.0 MB over ten layers (0.15 ms at 272 GB/s). This assumes each selected cell's key and value rows are read once per
key/value head; the 8 query heads that share the head use the same rows.

### 7.3 Multiply-adds, per layer

| what | count |
|---|---|
| projections | 28,573,696 |
| attention products q . K | 4,096 x size(S) (16 heads x 256); at most 8,400,896 |
| weighted sum of V | 4,096 x size(S); at most 8,400,896 |
| scores, only when T >= 2,052 | 512 x floor(T/4) = 128 x T |
| norms, rotations, gate | above the budget about 22,400 multiplications (norms 15,456 = 3 per component of q, k, the index queries and a quarter of a group key; rotations 2,848; gate 4,096), 4,096 sigmoids and 22 reciprocal square roots; 2,048 multiplications fewer below the budget, where the index queries are skipped. The softmax needs 16 x size(S) exponentials |

### 7.4 Selection as the context grows

Per decoded token, the scores need every group key of the layer once: 128 values and 512 multiply-adds per group,
i.e. 32 values and 128 multiply-adds per token of context. It is the only cost of this part that grows without bound.

| T | groups | multiply-adds, one layer | key bytes read, one layer: float32 / 16 bit / 8 bit | ten layers: multiply-adds | ten layers: MB float32 / 16 bit / 8 bit | ten layers: ms at 272 GB/s |
|---|---|---|---|---|---|---|
| <= 2,051 | <= 512 | 0 | 0 | 0 | 0 | 0 |
| 2,052 | 513 | 262,656 | 262,656 / 131,328 / 65,664 | 2,626,560 | 2.6 / 1.3 / 0.7 | 0.010 / 0.005 / 0.002 |
| 8,192 | 2,048 | 1,048,576 | 1,048,576 / 524,288 / 262,144 | 10,485,760 | 10.5 / 5.2 / 2.6 | 0.039 / 0.019 / 0.010 |
| 32,768 | 8,192 | 4,194,304 | 4,194,304 / 2,097,152 / 1,048,576 | 41,943,040 | 41.9 / 21.0 / 10.5 | 0.154 / 0.077 / 0.039 |
| 131,072 | 32,768 | 16,777,216 | 16,777,216 / 8,388,608 / 4,194,304 | 167,772,160 | 167.8 / 83.9 / 41.9 | 0.617 / 0.308 / 0.154 |
| 262,144 | 65,536 | 33,554,432 | 33,554,432 / 16,777,216 / 8,388,608 | 335,544,320 | 335.5 / 167.8 / 83.9 | 1.234 / 0.617 / 0.308 |
| 500,000 | 125,000 | 64,000,000 | 64,000,000 / 32,000,000 / 16,000,000 | 640,000,000 | 640.0 / 320.0 / 160.0 | 2.353 / 1.176 / 0.588 |
| 1,048,576 | 262,144 | 134,217,728 | 134,217,728 / 67,108,864 / 33,554,432 | 1,342,177,280 | 1,342.2 / 671.1 / 335.5 | 4.934 / 2.467 / 1.234 |

- At 500,000 tokens the group keys in float32 are 640 MB per decoded token: 2.35 ms at 272 GB/s, more than all weights
  of this part (2.10 ms) and about a third of a token at 150 tokens per second (6.7 ms). 16-bit keys halve it, 8-bit
  keys quarter it; whether those keep the selection is open question 3.
- The top-512 choice works on floor(T/4) float32 scores per layer: 125,000 scores (0.5 MB) at 500,000 tokens.
- The attention itself does not grow: 2,048 to 2,051 cells whatever the context, but they are up to 512 scattered runs
  of 4 cells anywhere in the cache.

### 7.5 Window and prompt

- Window of W rows: the weights of 7.1 are read once if each projection is one product with W columns; the
  multiply-adds of 7.3 are times W; the group keys can be read once for all rows (512 x W multiply-adds per group);
  the state written is W cells plus the group keys of 6.1 C. Each row has its own S (7.2 times W) unless rows share
  cells: how much the selections of neighbouring tokens overlap is not known from the sources (open question 9).
  Basalt's prompt kernel for 8 adjacent queries falls back to per-query attention when their union exceeds 1,280
  groups, 2.5 times one query's 512 (8.2); its source gives no figure for how often that happens.
- A prompt of N tokens read in one go needs, per layer, the sum over its tokens of 7.4: about 64 x N^2 multiply-adds
  for the scores. N = 32,768: 6.8e10; N = 131,072: 1.1e12; N = 500,000: 1.6e13 per layer (1.6e14 for ten layers).
  The attention products and sums stay linear: at most 16,801,792 x N per layer (8.4e12 at N = 500,000), and the
  projections 28,573,696 x N (1.4e13). The scores cost more multiply-adds than the attention above about 262,000
  tokens and more than the projections above about 446,000.

## 8. Differences in llama.cpp, Basalt and Strata

Verdicts: **same** = same math as the PyTorch code; **optimisation** = same result, cheaper, worth knowing;
**choice** = a decision where the reference leaves room or precision is traded; **misreading** = differs from the
PyTorch code, do not copy.

### 8.1 llama.cpp (commit `8b8662c3`)

| what it does | where | verdict |
|---|---|---|
| q/gate layout (first 256 of each head's 512 = query, second 256 = gate), norm on q and k only, rotation of q and k only, scale 1/sqrt(256), `sigmoid(gate)` times the attention output, output projection | L:1038-1097; rotary type "interleaved M-RoPE" in `src/llama-model.cpp:4025-4027`, axis rule Gops:6387-6392 | same |
| The index projection is two tensors: queries (512 rows) and key (128 rows) | L:276-277, used at L:842 and L:877 | optimisation: the key rows can be applied without the query rows (5.2, below the budget) |
| Group keys only for complete groups; none for the unfinished group | L:852-868, Lmem:640-734 | optimisation, same result |
| Mean as the sum of the 4 members times 1/4 in float32, then norm, then rotation at the first member's position | L:857-866 | same |
| Every cache cell stores the token's raw index key (128) and a slot of 128 for a group key; the group key sits in the cell of the group's last member. Group keys can so be rebuilt after an edit in the middle of a sequence | L:81, L:841-847, L:870-873, Lmem:56 | choice, not needed here: 256 values per token per layer against 32 per token plus a 3-row tail in section 5 |
| Scores through a general indexer operation with all four head weights set to 1/sqrt(128) and a 0 / -inf mask for groups a token may not see | L:883-886, Gops:12721-12801 | same |
| A token of rank r sees (r + 1) div 4 groups and (r + 1) mod 4 tail cells | Lmem:952, Lmem:977-978 | same as 4.9 |
| Top-k of min(group slots, 512) over a group list padded to a multiple of 64; picks that are -inf go to dump rows | L:889-890, L:935-951, Lmem:365-366 | same result |
| Ties: no rule that holds on every path. CPU: a partial sort, the order of equal scores is not defined. CUDA: the path depends on the build and on the shape of the score matrix. Only the radix selection states a rule (ties fill the last slots in column order, so the lowest index wins). With CCCL 3.4.3 or newer, one or two query rows (single-token decode) go through CUB's top-k, which is called with determinism "not guaranteed"; short rows go through a bitonic or CUB sort whose tie order was not read | Gops:8904-8950; Gtopk:27-47, Gtopk:57-58, Gtopk:215, Gtopk:338-375 | no rule, like the reference: equal scores at the cut can come out either way |
| Attention as one masked operation over all cells of the cache: a 0 / -inf mask of n cells per query built from the selection, plus the largest possible number of live cells as a hint | L:896-959, L:1005-1011, `src/llama-graph.cpp:3264-3265` | choice. The mask is n cells per query and layer; not something to copy at 500,000 tokens |
| float32 arithmetic. Caches in the context's cache type, F16 unless the user picks another; the index cache uses the key cache's type. So K, V, the raw index keys AND the finished group keys (after norm and rotation) are rounded to F16 when stored. A group is always pooled from raw keys read back from the cache, also for members that arrived in the same batch | Lmem:68-71, L:841-873 | choice. A group key does not depend on how the tokens were split into batches, nor on whether it was pooled at once or again after an edit. Effect on the selection: 8.5 |
| Rotary angle, two forms. CPU: repeated float32 multiplication `theta = theta * theta_scale`. CUDA, the build that runs on NVIDIA GPUs: `float(position) * powf(theta_scale, i)` for every element, with `theta_scale = powf(1e7, -2/64)`; ggml's CUDA code is compiled with fast math | Gops:6335-6347, Gops:6503; Grope:294, Grope:497; Gcmake:195 | choice, and the two builds of the same engine do not agree with each other. Against the reference's own float32 angle (4.2), with an IEEE power function: CPU form up to 0.0078 rad at 131,071 positions and 0.031 rad at 500,000; CUDA form up to 0.0039 and 0.016 (both at i = 2). Against the exact angle all three are alike: 0.0176 (reference, CUDA form) and 0.0195 rad (CPU form) at 500,000 (`x01_rope_engines.py`). What fast math adds was not measured |
| The factor 1/sqrt(128) is multiplied onto each head's rectified product before the sum over the heads; the reference divides the finished sum | L:881-885, Gops:12721-12801, Gli:460-468 | same in exact arithmetic. In float32 the sums can differ in the last bit, which can make or remove a tie at the cut (4.8) |
| State that outlives a batch, beside the cache cells: per sequence the list of its cells and its groups (groups counted from the sequence's first cell), and per sequence a "stale from" position set by every removal, shift, copy or state load | Lmemh:91-132, Lmem:158-309, Lmem:417-430 | needed because llama.cpp allows edits anywhere in a sequence (5.3, 8.5) |
| **History.** At commit `3cf03257` llama.cpp selected by cell count: it gave every cell its group's score, added +1e9 to the tail cells and took the top min(cells, 2,051) cells, with the comment that the reference returns "top-k + ratio - 1: whole blocks plus the tail". It had no factor 1/sqrt(128) and pooled every group key again at every step | Lold:660-687, Lmemold:546-581 | **misreading, since corrected upstream.** Today's code is the row "A token of rank r sees ..." above. Basalt and Strata still carry the old rule (8.2, 8.3) |
| Optional Hadamard rotation of q, k and v before a quantised K/V cache, undone on the output | L:972-981, L:1014-1017 | optimisation for cache quantisation; exact apart from rounding |
| Runs the MTP block through the same attention code with a cache of its own | L:322-334, L:590-660 | not in the PyTorch class (open question 5) |

### 8.2 Basalt 0.7.1

Basalt's header comments quote 24 query heads and 12 QSA layers: that is another model size. For this model its
shape table has 16 heads and index width 128 (`B/include/basalt/models/qwen4exp/shape.hpp:26-28`). Do not take
numbers from the comments. Paths below are under `B/`; `K/` stands for `src/models/qwen4exp/kernels/` and `I/` for
`include/basalt/models/qwen4exp/kernels/`.

| what it does | where | verdict |
|---|---|---|
| Converter adds 1 to the four norm weights and splits the index projection: first 512 rows queries, rest key | `tools/convert/checkpoint.py:507`, `:543-553`, `:566` | same; confirms section 3 |
| **Selects by cell count.** It returns exactly min(T, 2051) cells: the tail cells (forced in with +1e9), then whole groups by score, then as many cells of the next group as still fit. For T > 2,051 with T mod 4 = m that is the 512 best groups, the m tail cells and the first 3 - m cells of the 513th-best group | `I/qsa.hpp:124-133`, `K/qsa_select.cu:57`, `K/qsa_select.cu:82-157` | **misreading.** PyTorch selects 512 whole groups plus the tail: 2,048 + m cells (4.9). Basalt's kernel always fills 2,051, so for 3 of every 4 tokens above the budget it attends to 1 to 3 cells of a 513th group that the reference masks out. Its header describes the budget as whole groups plus the unfinished one (`I/qsa.hpp:124-129`) and says the path was transcribed from llama.cpp's graph (`I/qsa.hpp:3`). That explains it: llama.cpp itself selected min(cells, 2,051) cells with +1e9 on the tail at commit `3cf03257`, the commit Basalt takes its ggml parts from (`CMakeLists.txt:2303`; Lold:660-687, Lmemold:546-581; history row of 8.1). llama.cpp has since changed to 512 whole groups plus the tail and keeps 3 tail slots but marks the missing ones as dead (L:909-945); Basalt 0.7.1 kept the old rule. Size of the deviation on real weights with synthetic inputs: the 1 to 3 extra cells get a softmax weight of 0.0002 to 0.0005 (median over tokens, mean over heads) and move the output of the part by about 0.1 to 0.2 % (median), 2 to 3 % (99th percentile) and up to 9 % (8.5). vLLM's index list is likewise 2,048 + 3 slots wide with the unused tail slots invalid (8.4): the width 2,051 is a buffer size, not a cell count |
| Scores without the factor 1/sqrt(128) | `I/qsa.hpp:255-262` | same order of scores; the factor can be dropped |
| Ties go to the lowest index | `I/qsa.hpp:266-270`, `K/qsa_select.cu:111` | choice: a rule where the reference has none (open question 1) |
| Raw index keys are rounded to F16 before pooling; group keys and the 3-key tail are float32. Sum in the order tail 0, 1, 2, new key; times 0.25; norm; rotation at the group's first position | `K/native_qsa_indexer_body.inc:25-75`, `I/qsa.hpp:76-84` | choice. It mirrors llama.cpp's F16 cache of raw keys, not PyTorch's BF16. The header argues that a 16-bit group key moves every score by about 2^-11 relative, which matters at the cut (open question 3) |
| Keeps a constant spare key per layer and sequence: the normalised, unrotated raw key of the sequence's first token. It stands for "the unfinished group" as one more scored row, which gets +1e9; it is copied behind the last finished group key whenever a group completes and after a checkpoint is restored, and it is saved in conversation checkpoints | `K/native_qsa_indexer_body.inc:72-74`, `K/qsa_select.cu:44`, `src/models/qwen4exp/conversation/conversation_state.cpp:239-250` | artefact of the cell-count selection; not needed with 512 groups + tail. Its score never matters (the +1e9 decides) |
| Rotary cos/sin: float32 `float(position) * powf(theta_scale, i)`, then float32 cos and sin, in every kernel of the path read here (keys, queries, index queries, group keys). A float64 table is built per session, but 0.7.1 does not read it: the function that hands it to the kernels returns an empty table. The decode kernels are compiled with fast math, the prompt path is not | `K/native_qsa_indexer_body.inc:65-68`, `K/native_rope.cu:45-67`, `K/native_rope.cu:97-98`; `CMakeLists.txt:906-924`; `I/mrope.hpp:31-35` | **quirk; an earlier version of this row said the float64 table was used.** With an IEEE power function the form is as close to the exact angle as the reference is, and up to 0.016 rad from the reference's own angle at 500,000 positions (`x01_rope_engines.py`). With fast math Basalt's own header gives 0.0014 rad at 32K positions and about 0.02 rad at 262K, and says that prompt path and decode then disagree: a key written while reading the prompt and a query built while decoding do not use the same angle function. Nibbler: one angle function for every path (open question 4) |
| K/V cache in pages laid out [page][key/value head][cell][256], one page = 4 cells = one index group; formats fp16 (default), int8 with a scale per 64 values, 4-bit, and mixed | `I/qsa.hpp:61-74`, `I/qsa.hpp:110-112`, `I/qsa_decode_attn.hpp:22-36` | optimisation: a selected group is one contiguous run per key/value head. The lossy formats are a choice (measured: int8 against fp16 KLD +0.0016 on chat, `docs/precision/qwen4-35b-a3b.md:71-75`) |
| Decode attention in blocks of 64 selected cells per key/value head: one read of a block serves the 8 query heads that share the head; each block returns its maximum, its sum and its partial result, and a second step merges the blocks with the log-sum-exp rescaling | `I/qsa_decode_attn.hpp:1-13`, `K/qsa_decode_attn_body.inc` | optimisation: K and V are read once per key/value head, not once per query head; no gather copy |
| Prompt path, scores: one matrix product on tensor cores with every float32 operand split into two TF32 parts; selection per query | `K/qsa_select.cu:161-175` | optimisation. The summation order differs, so a score can move in its last bits and a near-tie can select differently (said so in the source) |
| Prompt path, attention: tensor-core products per query with a running softmax; or a tile of 8 adjacent queries walks the union of their selected groups once, with a membership bit per query and cell, so K and V are loaded once for the eight | `I/qsa_prompt_attn.hpp:1-21`, `K/qsa_prompt_union.cu:1-10` | optimisation that pays when adjacent queries select mostly the same groups; a tile whose union exceeds 1,280 groups falls back to per-query attention. Not bitwise equal to the decode kernel (said so in the source) |
| Two-pass scores: a cheap pass with one TF32 part, a proven bound on its error per group, and the full-precision score only for groups whose bound reaches the cut-off | `I/qsa_two_pass.hpp:1-40` | optimisation that keeps the selection exactly; the pattern for 7.4 with low-precision keys |
| Verify window: projects all rows, appends K/V of all rows, copies the tail, appends the rows' index keys in order, then scores, selects and attends per row with the row's own counts; commit as in 6.3 | `src/models/qwen4exp/decode/verify/record_qsa.cpp:51-101`, `:154-163`, `:223-247` | same as section 6 |
| Can project the query rows of `q_proj` first and the gate rows later, beside the selection, because only the last step needs the gate. **Not active for this model on this machine:** the switch requires a hidden width of 2,560 (Basalt's `kFlash` shape, `include/basalt/models/qwen4exp/shape.hpp:26`) and a GPU with at least 128 SMs; with a width of 2,048 and 48 SMs Basalt projects `q_proj` whole | `src/models/qwen4exp/decode/verify/record_qsa.cpp:94-97`, `:186-192`; `K/qsa_mid.cu:182-190`; `I/qsa_mid.hpp:1-7` | an idea, not a measured optimisation for this model: the gate half (half of `q_proj`'s bytes) could be taken off the critical path to the attention |
| q, k, v and o: int8 weight rows with one float32 scale per row (or Q6_K / Q8_0), and the INPUT of these products is rounded to 8 bit as well, in blocks with a scale each: x for q, k and v, the gated attention output for o | `docs/precision/qwen4-35b-a3b.md:17`; `src/models/qwen4exp/decode/layer.cpp:114`, `:402`; `src/models/qwen4exp/decode/verify/record_qsa.cpp:105`, `:201`, `:362` | choice: half the weight bytes of 7.1 and an integer product, lossy on both operands. The quality numbers in that document are for the whole pack, not for these matrices alone |
| The index projections are different: decode and the verify window read the BF16 rows with the float32 input (the single-token path refuses any other form); the pack also holds int8 copies of them, which the prompt path uses. **An earlier version of this file listed them with the int8 matrices** | `src/models/qwen4exp/decode/layer.cpp:1225`, `src/models/qwen4exp/decode/verify/record_qsa.cpp:126`, `:144`; `src/models/qwen4exp/prefill/qsa.cpp:42`; `tools/convert/checkpoint.py:845-866` | choice, and a quirk: the raw index key of a token depends on whether the token was read as prompt or decoded. Nibbler: one precision for the index projection on every path, because a group mixes members of both kinds |
| Projects the index queries at every decoded token, also below the budget where nothing is selected | `src/models/qwen4exp/decode/layer.cpp:1225-1310` | not needed: 5.2 skips rows 0..511 of `index_qk_proj` below the budget |
| Norm as `x * rsqrt(mean(x^2) + eps) * gain` in float32 with the gain stored as 1 + weight; gate as `attention output / (1 + exp(-gate))` in float32; scale 1/sqrt(256); query head h reads key/value head h div 8 | `K/native_qsa.cu:63`, `:73`; `K/qsa_decode_attn_body.inc:250`, `:287` | same as 4.1, 4.10, 4.11. Together with ggml's flash attention, which maps query head to key/value head by the same division (Gops:9021-9085), this confirms the head mapping from a second and third source |

### 8.3 Strata

Same kernel lineage as Basalt for this part.

| what it does | where | verdict |
|---|---|---|
| Same cell-count selection: width min(T, 2051), tail forced with +1e9, the last group cut, ties to the lowest index | `S/engine/include/strata/kernels/qsa.hpp:137`, `S/engine/src/kernels/cuda/qsa_select.cu:61`, `:115` | **misreading**, as in 8.2 |
| Same indexer arithmetic as Basalt: raw keys rounded to F16, sum of the four times 0.25, norm, angle `position * powf(theta_scale, i)` in float32, the spare key; fast math on the CUDA kernels | `S/engine/src/kernels/cuda/native_qsa_indexer.cu:53-112`, `:286`; `S/engine/cmake/strata_gpu_engine.cmake:272` | as in 8.2 |
| Verify window: one kernel scores the groups for all rows, reading the group keys once. Each extra row cost about 20 us per call at 131,000 tokens on older cards; an opt-in variant keeps the rows' index queries in registers to cut that, with the same bits | `S/docs/QSAROWS.md:1-30` | optimisation (7.5) |
| "KVA": for long prompts the late layers only build their state (K/V cells, index keys) and skip the attention output; off by default; measured to lose answers when applied to many layers. It runs only for the model shape it was measured on (48 layers, 512 experts); any other model is read exactly even when it is switched on | `S/docs/KVA.md:1-50` | approximation, not the model; does not apply to this model |
| K/V cache partly in system memory with uploads overlapped with computation | `S/docs/KV_PREFETCH.md` | not relevant on this machine (one shared memory) |

### 8.4 vLLM (commit `2dcc6d11`)

Read during the source check, only for the points on which the engines above disagree. Not run.

| what it does | where | verdict |
|---|---|---|
| A query at position t sees min((t + 1) div 4, sequence length div 4) complete groups | Vi:543-550, Vt:388-392 | same as 4.9 |
| Scores: ReLU per head, sum over the heads, division by sqrt(128), float32, -inf beyond the visible groups; then `torch.topk` of min(visible groups, 512) | Vt:304-336 | same as 4.8 and 4.9, the undefined tie order included |
| The index list of a query has 2,048 + 3 slots: 4 cells per selected group, then the tail cells 4cg .. t. Tail slots beyond T mod 4 are invalid (-1); they are not filled with other cells | Vt:339-375 | same as 4.9. Basalt and Strata fill all 2,051 slots (8.2, 8.3) |
| Group key: sum of the four raw keys in float32, divided by 4, rounded to BF16, then norm, then rotation at the position of the group's first token; rotation of components 0..63 of the 128 in pairs (i, i + 32) | Vp:393-401, Vp:403-467, Vp:58-85 | same as 4.7 and 4.3, the BF16 rounding of the mean included |
| For FP8 index keys its test notes that scores tie at the cut more often than with BF16, so it compares the selected scores as multisets instead of the indices | Vt:1863-1884 | a way to test a selection against a reference (open questions 1 and 6) |

### 8.5 State the engines keep, and measured sizes of the differences

Added by the cross-implementation check. The question: does either engine carry anything from token to token or
from request to request that the state of 5.1 and the commit of 6.3 do not have?

| item | llama.cpp | Basalt 0.7.1 | in section 5 / 6 |
|---|---|---|---|
| K, V cells | context cache, F16 by default (Lmem:68-71) | pages of 4 cells; F16 by default, int8 or 4 bit as options (8.2) | `K`, `V` |
| raw index keys | one per cell, for every cell, F16 (L:841-847) | only those of the unfinished group: 3 x 128 float32 holding F16-rounded values (`K/native_qsa_indexer_body.inc:25-75`) | `TAIL` |
| group keys | in the cache cell of the group's last member, F16 (L:870-873) | own array of floor(max cells / 4) + 2 rows of float32 (`B/src/models/qwen4exp/decode/layer.hpp`, `QsaState`) | `KG` |
| position of the unfinished group's first token | from the cell list | one integer per layer (`idx_block_pos`), saved in checkpoints | `p0` |
| lengths | cell and group list per sequence, built again for every batch (Lmem:417-502) | a step counter per layer | `n` |
| "stale from" position per sequence | yes (8.1) | no | not needed without edits in the middle (5.3) |
| spare key | no | yes, per layer and sequence, saved in checkpoints (8.2) | not needed with the reference rule |
| copy of the 3-key tail taken before a window | no (it keeps all raw keys) | yes: taken before the window's index keys are appended, restored on commit (`B/src/models/qwen4exp/decode/verify/commit.cpp:119-140`) | "pre-window TAIL" of 6.3 |
| rows left behind by rejected tokens | group-key slots in removed cells, never read | group keys above floor(n'/4), never read; the row behind the last valid group may hold a stale key instead of the spare, which the +1e9 makes harmless | "dead" rows of 6.3 |

Findings:

- **Nothing else is carried.** Neither engine keeps scores, selections, index queries, softmax statistics or a list
  of "recently selected" groups from one token to the next: every token scores all its groups and selects from
  nothing. So the decode form of 5.2 has no hidden input, and two engines that agree on K, V, KG, TAIL, n and p0
  agree on the next token of this part.
- **Request to request** both engines keep the cache and cut it at the first token that differs. llama.cpp marks
  the group keys stale from there and pools again; Basalt restores a checkpoint (tail, spare key, position) and
  re-reads the tokens after it. Both are 5.3: the raw keys of the unfinished group at the cut must exist.
- **Rollback of a window:** 6.3 is sufficient. What Basalt restores on commit is the tail copy; what llama.cpp
  restores is nothing (it pools again from raw keys). Neither restores K, V or group keys.
- **Two things that are state in an engine without looking like it:** (1) the precision a value had when it entered
  the cache. llama.cpp rounds a group key to F16 after norm and rotation; Basalt rounds raw keys to F16 and keeps
  group keys in float32; Basalt's index key comes from BF16 weights when decoded and from int8 weights when read
  as prompt (8.2). A cache is therefore only reproducible by the path that wrote it. (2) the angle function (8.1,
  8.2): K and KG hold rotations by the angle the writing path computed. Nibbler should have one projection
  precision and one angle function for prompt, window and single-token paths; then a cache does not remember how
  it was filled.

Measured sizes (`x02_rule_and_precision.py`; real weights, SYNTHETIC inputs, 8,000 tokens, every 6th token above
the budget = 992 tokens per run, all with T mod 4 = 0 or 2, i.e. 3 or 1 extra cells; float64 arithmetic for A):

| A. cell-count rule (Basalt, Strata, old llama.cpp) against the reference rule | layer 3, Gaussian input | layer 23, slowly drifting input |
|---|---|---|
| softmax weight on the 1 to 3 extra cells, mean over the 16 heads: median / maximum | 0.00054 / 0.0074 | 0.00015 / 0.021 |
| the same for the head with the most weight on them: median / maximum | 0.0025 / 0.054 | 0.0011 / 0.25 |
| change of the output, norm(y_cells - y) / norm(y): median / 99th percentile / maximum | 0.0018 / 0.019 / 0.035 | 0.0007 / 0.032 / 0.095 |

So the old rule is not a small rounding matter: for 3 of 4 tokens above the budget it moves the output of each of
the ten layers by a part in a thousand typically and by several percent now and then. How much that moves the
logits is open question 2.

| B. selected groups that differ from a selection with float64 keys and scores | layer 3, Gaussian | layer 23, drifting |
|---|---|---|
| reference dtypes (BF16 raw keys, mean, norm, rotation, table and queries; float32 scores): tokens with any change / groups changed per token, of 512 | 73.5 % / 1.08 | 74.8 % / 1.10 |
| llama.cpp's form (F16 raw keys, float32 pooling, F16 group keys, float32 queries and scores, CPU angles) | 9.4 % / 0.095 | 7.8 % / 0.078 |
| Basalt's form (F16 raw keys, float32 group keys, queries and scores, `powf` angles) | 7.4 % / 0.074 | 3.3 % / 0.033 |

Two readings. First: on such inputs the reference's BF16 rounding moves about one group of 512 at the cut for three
of four tokens, ten times more than the engines' 16-bit raw keys do; an engine with float32 or F16 keys will not
select the same cells as a BF16 PyTorch run, and that is no error of the engine (open questions 3 and 6). Second:
F16 or float32 group keys make little difference to each other. The projections were computed in float64 and then
rounded, and the BF16 rotation was rounded once instead of after every product, so row "reference dtypes" is a model
of 4.12, not PyTorch.

## 9. Open questions

1. **Ties in the top-512.** The reference's order for equal scores is not defined (4.9). Proposal: higher score
   first, then lower group index, in the engine and in its reference implementation alike. Basalt and Strata do this
   (8.2, 8.3); llama.cpp does it only in the radix path of its CUDA top-k and has no rule on its other paths (8.1).
   On synthetic inputs it matters: in a zone just above the budget a fifth to three quarters of the tokens have a
   tie at score 0 at the cut, and equal positive scores at the cut come up about once per 10,000 tokens and layer
   (4.9). Until real data exist: (a) the engine and its reference implementation must share one rule, or their
   outputs differ at such tokens; (b) a comparison with PyTorch must skip the tokens whose 512th and 513th reference
   scores are equal, or compare the selected scores as multisets as vLLM's test does (8.4). To settle: count, on
   real hidden states, the tokens with T >= 2,052 that have a tie at the cut, split into ties at 0 and ties above
   0. Needs the whole model running.
2. **512 groups + tail against Basalt's and Strata's 2,051 cells.** This file follows the PyTorch code (M:1227-1240).
   llama.cpp (8.1) and vLLM (8.4) select the same cells as PyTorch: three public implementations against one kernel
   lineage. That lineage is llama.cpp's own first version of the rule (commit `3cf03257`), which llama.cpp has since
   replaced by the PyTorch rule (8.1, history row), so no current upstream source supports the 2,051 cells. Measured
   on synthetic inputs: the extra cells move the output of one layer by 0.1 to 0.2 % typically and by up to 9 %
   (8.5). Not known: how much the logits differ, and which rule the weights were trained with if the public code
   and the training code differ. To settle: run both rules in the reference implementation on prompts longer than
   2,051 tokens and compare the logits and the answers on a task set.
3. **Precision of index keys and scores.** Reference: BF16 keys and queries, float32 scores. llama.cpp: keys in its
   16-bit cache. Basalt: float32 keys, with the argument that 16-bit keys move scores by 2^-11 at the cut. For 7.4,
   16-bit or 8-bit keys would cut the bytes by 2 or 4. Corrections from the cross-implementation check: llama.cpp
   holds the raw keys and the finished group keys in F16; Basalt rounds the raw keys to F16 and holds the group keys
   in float32. On synthetic inputs both forms change the selection far less than the reference's own BF16 rounding
   does (0.03 to 0.1 against 1.1 groups of 512 per token, 8.5). To settle: on real long prompts measure the share of selected
   groups that change against float32 keys, and the change of the logits; a two-pass scheme (8.2) can keep the exact
   selection at low-precision cost.
4. **Rotary angles at long context.** The reference's float32 product is up to 0.018 rad from the exact angle at
   position 500,000 and depends on the platform in the last bit (4.2). No engine uses exact angles: llama.cpp's CPU
   and CUDA builds and Basalt each use a float32 form of their own, 0.016 to 0.031 rad from the reference's angle at
   500,000 with an IEEE power function, and Basalt's and ggml's CUDA code add fast math (8.1, 8.2). The models run
   in these engines, so errors of this size are tolerated in practice, at least at the context lengths people use.
   What matters more than the form: the same function for the key that is stored and for the query that later meets
   it (8.5). Not known: whether exact angles or float32
   angles are closer to what the weights expect, and whether it matters. To settle: compare both against a PyTorch run
   at 200,000 tokens or more (needs a machine with PyTorch), or show on long prompts that both give the same answers.
5. **The MTP block's attention.** `mtp.layers.0.self_attn.*` exists with the shapes of section 3; the PyTorch class
   ignores it; llama.cpp runs it as one more layer of this kind with its own cache (L:322-334, L:590-660). Whether
   Nibbler runs it at all (its drafter is DFlash 2) and what its cache then holds belongs to the drafting design.
6. **Tolerances against PyTorch.** The sums inside BF16 matrix products are the backend's business, and the default
   attention path (sdpa) keeps its precision inside PyTorch (4.10, 4.12), so a bit-exact target does not exist. To
   settle: record x, y, the scores and S_t of the ten layers from a PyTorch run on a machine that has it, note the
   attention implementation the run used (sdpa unless eager was requested), and derive tolerances; tokens with a
   tie at the cut need the treatment of open question 1. Until then tests compare with a float32 or float64 model
   of this file (test vectors in 4.14).
7. **Range of v in a 16-bit cache.** k is bounded: |k| <= 16 x largest gain = 48.3 (norm, then a rotation). v is a raw
   projection with no bound from the formulas; BF16 holds any float32 magnitude, F16 ends at 65,504. Basalt's default
   cache stores v as F16 and runs this model. To settle: record the largest |v| on real prompts before choosing F16.
8. **Images and video.** Positions then differ per axis and p != t (4.2); the group's rotation still uses the position
   of its first token. Not worked out here; to settle, read M:2057-2200 and M:2272-2319 when vision is specified.
9. **Overlap of the selections of neighbouring tokens.** Whether the rows of a window, or the tokens of a prompt,
   can share K/V reads (7.5) depends on how many groups their top-512 sets have in common. No source gives a number;
   Basalt's cap of 1,280 groups for 8 queries (8.2) only shows where its author stopped sharing. To settle: record
   S_t on real prompts longer than 2,051 tokens and count the union over 2, 4, 8 and 16 neighbouring tokens per layer.

## Verification (source check)

Done 2026-12-07 by a second engineer who did not write sections 1 to 9. CPU and numpy only, Python `-I`; no reference
code was run and no GPU was used. Scripts and logs: `<ref>/scratch/03-attention-qsa-verify/`
(`st.py`, `ref_np.py`, `spec_np.py`, `v01`..`v10`, `v03_layer3.log`, `v03_more.log`, `v08_ties.log`). Files downloaded
for it:
`<ref>/web/transformers-attn/`, `<ref>/web/vllm-qsa/` and
`<ref>/web/ref-identity/`.

### What was checked, and how

- **V1. Derivation before reading.** The whole part was first worked out from the PyTorch source alone (M:76-96,
  M:1041-1102, M:1105-1292, M:1296-1491, M:1525-1575, M:1628-1664, M:2272-2319, Mask:1571-1712, Cache:127-146,
  Cache:324-445) and written as a numpy program, `ref_np.py`: every torch call replaced by hand, including the cache
  class with its group-key rows, retained tail, recorded history and crop, the cumulative-count mask, the group
  preparation, the top-k with -inf, the selection mask and the eager attention function. Only then was the spec
  read, and a second program, `spec_np.py`, written from its text alone (index layouts of section 3, formulas of
  section 4, steps of 5.2, pass of 6.1, commit of 6.3).
- **V2. Citations.** Every `M:`, `Cfg:`, `Mask:`, `Cache:`, `L:`, `Lmem:`, `Gops:` and `Gtopk:` citation, and every
  `B/` and `S/` citation of sections 6.3 and 8, was opened and compared with the sentence it supports. Exceptions:
  of `S/docs/KVA.md` and `S/docs/KV_PREFETCH.md` only the first 60 and 30 lines were read, and of Basalt's
  `qsa_decode_attn_body.inc` only the constants. The files behind `M`, `Cfg`, `Mask`, `Cache`, `L`, `Lmem`, `Gops`,
  `Gtopk` and the two `src/llama-*.cpp` files were downloaded again at the commits named in the header and are
  byte-identical to the copies cited.
- **V3. Config and tensors** (`v01_tensors.py`). Section 2 against config.json, value by value. The shard headers
  were parsed without `tensors-main.tsv`: names, dtype, shapes and byte counts of the nine tensors for all ten
  layers and for `mtp.layers.0`; the offsets in the tsv equal those of the headers; all anchors of section 3
  reproduce; the norm statistics were recomputed.
- **V4. Spec against source, random weights** (`v02_compare_random.py`), float64, hidden width 24 to 48 with the real
  head sizes, budgets of 8, 16, 32, 64 and 2,048 tokens. Source program: one forward pass, and the cached path in
  chunks of 1, of 16 and of 1 to 9 tokens and as prompt plus single tokens. Spec program: one pass (section 4),
  token by token (5.2), windows (6.1). The same cells are selected everywhere; outputs agree to 4.4e-15,
  intermediate values to 1.9e-13.
- **V5. Spec against source, real weights** (`v03_compare_real.py`, logs `v03_*.log`), float64, real budget: layer 3
  (2,120 tokens, Gaussian input), layer 19 (2,101, the sinusoid of 4.14), layer 23 (2,075, Gaussian) and layer 39
  (2,118, slowly drifting input). In all four: the set sizes equal the table of 4.9 at every token; the first
  restricted token is t = 2051; the source program (one pass; prompt of 2,040 tokens plus single tokens) and the
  spec program (one pass; token by token; windows of 1 to 16) select the same cells at every token and agree in y
  to 5.3e-14; the state of 5.1 after the last token equals the source program's cache (K, V, group keys, raw keys
  of the unfinished group; the cache holds ceil(n/4) group-key rows and zeros in its unused tail slots). 24 to 41
  of the restricted tokens of each run had a tie at the cut; both programs give ties to the lower index, so the
  sets could be compared exactly.
- **V6. Reference dtypes** (`v04_dtypes.py`). Both programs with BF16 emulated in numpy (round to nearest even after
  every step that 4.12 marks BF16, float32 where it says float32) and with the sums whose order the source leaves
  to the backend replaced by an order-independent sum. Random weights (160 tokens, budget 32) and real layer 3 (120
  tokens, budget 32): no differing value in q, k, gate, index queries, group keys, cos/sin, selections and y. This
  checks the table of 4.12 against the eager path of the source, not against PyTorch itself.
- **V7. Rotary numbers** (`v05_rope.py`). The axis rule with three different positions per token (a variant with H
  and W swapped is detected), the text table, the rotation for widths 256 and 128, the four inv_freq values and
  every number of the precision table of 4.2 reproduce (the table over every position up to its limit, the two BF16
  figures over every 7th position).
- **V8. Test vectors of 4.14** (`v06_vectors.py`, `v09_float32_vectors.py`). All reproduce from both programs in
  float64 (differences <= 5e-9; <= 5e-7 for the values printed with 6 digits). A float32 version of the formulas
  differs from them by at most 8e-6 relative on the values printed with 8 digits (absolute: up to 8e-7 on the
  values of order 1, 2e-6 on the scores, 2e-5 on the head sums of order 50 to 100), so "about 5 digits" holds.
- **V9. Rollback and cuts** (`v07_rollback.py`, `v10_cut.py`). 104 window passes with 0 to W rows kept, 4
  configurations: the commit of 6.3 and the reference's crop (with recording on) both give the selections and
  outputs of a run that never saw the rejected tokens; the final state equals that of a clean token-by-token run.
  The cuts that 5.3 calls possible without extra data (to a multiple of 4, or inside the current unfinished group):
  72 cuts, each followed by 13 other tokens, equal a clean run; 67 of them have restricted sets after the cut.
- **V10. Ties and self-attention** (`v08_ties.py`, `v08_ties.log`). Indexer only, real weights of layers 3, 7, 19,
  23 and 39, reference dtypes, 8,000 or 12,000 synthetic tokens (Gaussian, slowly drifting, sinusoid), 11 runs,
  73,439 restricted tokens. Results in 4.9.
- **V11. Arithmetic** of the tables of 5.1 and 7.1 to 7.5: recomputed; no difference.
- **V12. A third implementation.** vLLM's QSA code and its test reference were downloaded and read for the points on
  which llama.cpp, Basalt and Strata differ (8.4).

Result: the math of sections 3 to 6 (index layouts, formulas, constants, the selection rule and its thresholds, the
decode state, the window pass, the commit) agrees with the source in every test. The errors found are in statements
around it.

### Changes made, with the evidence

1. Section 1 said that all five matrices read x. `o_proj` reads the gated attention output (M:1488-1490). Corrected.
2. 8.2 presented "query rows of `q_proj` first, gate rows later" as something Basalt does. In Basalt 0.7.1 the switch
   needs a hidden width of 2,560 (`record_qsa.cpp:96`; N is `n_embd`, `record.hpp:45`) and at least 128 SMs
   (`qsa_mid.cu:188-189`); this model has 2,048 and this GPU 48. Row rewritten: an idea, not a measured optimisation.
3. 8.1 and open question 1 said that llama.cpp's CUDA top-k gives ties to the lowest index. Only its radix path does
   (Gtopk:215). One or two rows go through CUB's top-k with determinism "not guaranteed" when CCCL is 3.4.3 or newer
   (Gtopk:27-47, Gtopk:57-58, Gtopk:338-375). Row, verdict and open question 1 rewritten.
4. 4.10 and 4.12 gave the dtypes of the eager path without saying that eager is not the default. transformers picks
   sdpa when nothing is requested (U:1856, M:1001, M:1472-1474) and hands it a boolean mask (Mask:1612-1614). Added;
   open question 6 now asks for the implementation a reference run used.
5. 4.9 called ties at 0 "the likely kind" and equal positive scores merely possible, without numbers, and 4.14 listed
   the tie frequency as unchecked. Measured (V10) and rewritten: where ties at 0 occur, how often, and the rate of
   equal positive scores. Open question 1 rewritten with the consequences for tests.
6. 4.9, "no guaranteed self-attention": the measured rate was added (V10), and the instruction not to force the
   token's own cell in.
7. 4.8, 4.13 and 5.2 said that the factor 1/sqrt(128) cannot change the order. That holds in exact arithmetic; the
   reference divides in float32 (M:1360), which can create a tie (2 cases in V10). Reworded in all three places.
8. Section 3 said of the norm gains that "many are close to 0" and "a few are slightly negative". Counted
   (`v01_tensors.py`): 64 of 7,680 within 0.05 of zero, 7 negative, now listed; item 2 of 4.14 reworded to match.
   Also added, with its source, that nothing of this part is quantised.
9. 4.9 did not mention the `include_tail` switch of the reference (M:1189, M:1238). Added, with the finding that
   nothing passes it.
10. 7.5 inferred from Basalt's cap of 1,280 groups that a large overlap between neighbouring selections "is common".
    No source says so. Removed; the question is now open question 9.
11. 7.3: "tens of thousands" replaced by the count.
12. 8.3: KVA runs only for another model shape (`S/docs/KVA.md:1-50`). Added.
13. New 8.4 (vLLM), and one sentence each in 8.2 and in open question 2: a third public implementation selects 512
    whole groups plus the tail, as PyTorch does, and its index list has the 2,051 slots that Basalt fills completely.
14. Header: the scratch list said `t01`..`t07` while 4.14 cites `t08`; new short names `U`, `Sdpa`, `Vt`, `Vp`, `Vi`;
    pointers from 4.14, 5.2 and 6.3 to this section.

### What could not be verified

- **No PyTorch run.** Everything above compares readings of the source: the author's, and this check's hand
  transcription. Points that another implementation confirms: the q/gate row layout (llama.cpp, Basalt), the gain
  1 + weight and the row split of the index projection (Basalt's converter), the group key and its rotation at the
  first token (llama.cpp, vLLM), scores and selection (llama.cpp, vLLM). The remaining points (the mapping of query
  heads to key/value heads, the column layout of `o_proj`, the dtypes) rest on the transformers source alone.
- **PyTorch internals:** the tie order of `torch.topk`, the float32 power function behind inv_freq, the precision
  inside scaled-dot-product attention, the summation order of BF16 matrix products.
- **Real hidden states:** every number of V10 (share of zero scores, ties, lost own groups) is from synthetic
  inputs.
- **Basalt and Strata** were read, not run: "min(T, 2051) cells" in 8.2 and 8.3 follows from their kernel source.
- **Which selection rule the weights were trained with** (open question 2), **images and video** (open question 8)
  and **padded or packed batches** (first paragraph of section 4) were not tested.
- The author's scripts `t01`..`t08` were not re-run; V3 to V9 repeat their checks with other programs.

## Verification (cross-implementation)

Done 2026-12-07 by a third engineer who wrote neither sections 1 to 9 nor the source check. Method: for every
numbered step of sections 4 to 6 the matching code was located in llama.cpp (commit `8b8662c3`) and in Basalt 0.7.1,
and in Strata where it has the part, and the arithmetic compared: shapes, scale factors, epsilons, order of
operations, dtype, what is cached. Every difference was classified with the PyTorch code as the judge, and with
numpy where a number could decide. No reference code was run, no GPU was used, no server was touched. Scripts and
logs: `<ref>/scratch/03-attention-qsa-cross/` (`x01_rope_engines.py` + `.log`,
`x02_rule_and_precision.py` + `x02_l3_gauss.log`, `x02_l23_drift.log`; `edit_a.py`, `edit_b.py` made the changes;
`spec_before_cross.md` is the file as found). Downloaded for it: `<ref>/web/llama.cpp-3cf03257/`
(three files of llama.cpp at the older commit, and the commit comparison that shows it is an ancestor of
`8b8662c3`), and ggml's CUDA build file in `<ref>/web/llama.cpp-extra/ggml/`.

### What was compared, step by step

| step | llama.cpp | Basalt 0.7.1 | result |
|---|---|---|---|
| 4.1 norm: gain 1 + weight, eps 1e-6 inside the root, mean over the vector | `build_norm` with the RMS type on q, k, index queries and the pooled key (L:857-866, L:877-880, L:1038-1097) | `K/native_qsa.cu:63` (reciprocal root of mean + eps, times gain); converter adds the 1 (`tools/convert/checkpoint.py:507`) | same in both. float32 instead of BF16 results |
| 4.2 angles | Gops:6335-6347 (CPU), Grope:294 (CUDA) | `K/native_rope.cu`, `K/native_qsa_indexer_body.inc:65-68` | **three different float32 forms; none is the reference's.** 8.1 row rewritten, 8.2 row corrected, numbers from `x01` |
| 4.2 axis rule (i mod 3) | Gops:6387-6392 | position table with the same rule (`I/mrope.hpp`) | same; for text all forms reduce to one position |
| 4.3 rotation, pairs (i, i + 32), components 0..63 only | ggml's pair rotation, n_dims 64 | same pairs in the kernels above | same |
| 4.4 projections and row layout (query rows then gate rows per head; 512 + 128 index rows) | L:276-277, L:842, L:877, L:1038-1060 | converter split (`tools/convert/checkpoint.py:543-553`), `decode/layer.cpp:1225-1310` | layout same. **Basalt: int8 weights AND 8-bit inputs for q, k, v, o; BF16 weights with float32 input for the index rows in decode.** 8.2 row corrected and split |
| 4.5 order norm then rotation, on q and k only; v raw | L:1038-1075 | `decode/layer.cpp` (K and V block, "norm and rotate K only") | same |
| 4.6 index queries | L:877-880 | `decode/layer.cpp:1225-1310`, `decode/verify/record_qsa.cpp:126` | same math; Basalt computes them below the budget too (8.2) |
| 4.7 group key: mean of raw keys, norm, rotation at the first member | L:851-868 | `K/native_qsa_indexer_body.inc:25-75` | same order and position in both. **Storage differs: F16 raw and F16 group keys (llama.cpp); F16 raw, float32 group keys (Basalt).** 8.1 row rewritten, 8.5 |
| 4.8 scores | L:881-885, Gli:460-468 | `K/qsa_select.cu:33-80` | same; llama.cpp scales per head before the sum (new row in 8.1), Basalt does not scale (already in 8.2) |
| 4.9 selection | L:889-959, Lmem:952-978 | `K/qsa_select.cu:82-157` | llama.cpp same as PyTorch. Basalt: the cell-count rule. **Its origin was found:** llama.cpp at `3cf03257` (8.1 history row, 8.2). Deviation measured (`x02`, 8.5) |
| 4.10 attention: scale 1/16, head h reads key/value head h div 8, softmax over the selected cells | flash attention with a mask, Gops:9021-9085 for the head mapping | `K/qsa_decode_attn_body.inc:137-260`, `:287` | same; the head mapping is now confirmed by both engines (the source check had it from transformers alone) |
| 4.11 gate and output | L:1085-1097 | `K/native_qsa.cu:73`, then the output product | same; Basalt rounds the gated output to 8 bit before `o_proj` (8.2) |
| 5.1 state | Lmem, Lmemh | `decode/layer.hpp` (`QsaState`), `conversation/conversation_state.cpp` | table in 8.5: nothing hidden beyond a spare key and a stale marker, both explained |
| 5.2 order within a token (write own cell and group key first, then select) | cache write is forced before the pooling and the gather (L:847, L:872) | append, then scores (`decode/layer.cpp`) | same |
| 5.3 cuts | stale position and re-pooling (Lmem:158-309, Lmem:417-430) | checkpoints (`conversation_state.cpp:156-172`, `:233-256`) | consistent with 5.3; two paragraphs added (saved point, no edits in the middle) |
| 6.1, 6.2 window | one batch of W tokens with per-token visible counts (Lmem:952-978) | `decode/verify/record_qsa.cpp` | same as section 6 |
| 6.3 commit | removal + stale + re-pool | tail copy restored, kept rows appended again (`decode/verify/commit.cpp:119-140`, `:225`) | sufficient; Basalt needs k >= 1, noted |

### Changes made, with the evidence

1. **8.2, rotary row was wrong.** It said Basalt takes cos/sin "from a table built in float64" and judged that
   "closer to the exact angle than PyTorch". In 0.7.1 the function that gives the table to the kernels returns an
   empty one (`B/src/models/qwen4exp/kernels/native_rope.cu:97-98`, with a comment saying the stored table is not
   read), so every kernel computes `position * powf(theta_scale, i)` in float32; the decode kernels are built with
   fast math (`B/CMakeLists.txt:906-924`) and Basalt's header states the resulting error and the disagreement
   between prompt path and decode (`B/include/basalt/models/qwen4exp/kernels/mrope.hpp:31-35`). Row rewritten.
2. **8.2, projection row was wrong for the index projections and incomplete for the others.** Decode and verify
   read `index_qk_proj` as BF16 with float32 input (`decode/layer.cpp:1225` rejects any other form;
   `record_qsa.cpp:126`, `:144`); int8 copies exist for the prompt path. The inputs of the q, k, v and o products
   are rounded to 8 bit (`decode/layer.cpp:114`, `:402`; `record_qsa.cpp:105`, `:201`, `:362`). Row corrected and
   split; the consequence (an index key depends on the path that produced it) is in 8.5.
3. **8.1, rotary row was half the story.** It cited the CPU code only. The CUDA backend computes the angle per
   element with `powf` (Grope:294, Grope:497) and is compiled with fast math (Gcmake:195). Row rewritten with the
   measured distances of both forms from the reference (`x01_rope_engines.log`).
4. **8.1 and 8.2: where the 2,051-cell rule comes from.** llama.cpp at `3cf03257` took the top min(cells, 2,051)
   cells of per-cell scores with +1e9 on the tail (Lold:660-687, Lmemold:546-581); that is the commit Basalt takes
   its ggml parts from (`B/CMakeLists.txt:2303`). Current llama.cpp selects whole groups plus the tail. History row
   added to 8.1, the verdict of the 8.2 row extended, open question 2 extended.
5. **8.1: what llama.cpp stores at 16 bit.** The old row said only "caches in the context's cache type". Now
   explicit: raw index keys and finished group keys are both F16, and groups are always pooled from cache contents
   (L:841-873), so batching cannot change a group key. Open question 3 corrected accordingly (it said Basalt has
   "float32 keys" without the F16 rounding of the raw keys).
6. **8.1: new rows** for the per-head scale factor (Gli:460-468) and for the state that outlives a batch
   (Lmemh:91-132, Lmem:158-309).
7. **8.2: new rows** for the index queries below the budget, for norm / gate / scale / head mapping (confirmation,
   not a difference), and a precise description of the spare key (what it is, where it is copied, that it is saved
   in checkpoints).
8. **8.3:** Strata's indexer arithmetic and fast-math flag added
   (`S/engine/src/kernels/cuda/native_qsa_indexer.cu:53-112`, `S/engine/cmake/strata_gpu_engine.cmake:272`).
9. **New 8.5:** the state table of both engines against 5.1 and 6.3, the findings on hidden state, and the two
   measurements (cell-count rule against reference rule; key precision against selection).
10. **5.3:** two paragraphs added: what a saved point of this part consists of, and that group borders forbid edits
    in the middle without per-cell raw keys.
11. **6.3:** llama.cpp's way of undoing rejected tokens added; Basalt's k >= 1 noted; a closing sentence that no
    further state was found.
12. **Open question 4** extended: no engine uses exact angles; the same function on every path matters more.
13. Header: third paragraph, short names `Grope`, `Gli`, `Gcmake`, `Lmemh`, `Lold`, `Lmemold`, scratch folder.

No error was found in the math of sections 3 to 6: every formula, constant, order and threshold agrees with at
least one of the two engines, and where an engine differs the PyTorch code supports the spec.

### What remains uncertain

- **Nothing was run.** Basalt, Strata and llama.cpp were read. The statement that Basalt's float64 rotary table is
  unused rests on one function and its comment; the build that runs on this machine was not inspected.
- **Fast math.** The rotary numbers of `x01` assume an IEEE power function. What the compiler's fast-math switch
  does to `powf`, `cosf` and `sinf` on this GPU was not measured; the only figures are Basalt's own (0.0014 rad at
  32K, about 0.02 rad at 262K).
- **Synthetic inputs.** Both tables of 8.5 come from Gaussian and slowly drifting inputs on two layers. On real
  hidden states the weight on the extra cells and the number of groups that change with the key precision can be
  larger or smaller. The "reference dtypes" row is a numpy model of 4.12, not a PyTorch run.
- **Basalt's prompt path** (`prefill/qsa.cpp`, the tensor-core scorers, the union attention) was read for what it
  stores and which weights it reads, not line by line for its arithmetic. That it uses the int8 copies of the index
  projection rests on one line (`prefill/qsa.cpp:42`) and the converter.
- **Basalt's fused single-token kernel** (`K/qsa_dec_fused_body.inc`) was read for the indexer append and the
  rotary call only. Whether it also projects the index queries below the budget was not checked; the statement in
  8.2 is about `decode/layer.cpp`.
- **Images and video.** The engines' handling of positions that differ per axis (Basalt's position table and
  offsets, llama.cpp's four position values per group) was seen but not compared with M:2057-2319 (open question 8).
- **Strata** was checked only for the selection kernel, the indexer kernel and the build flag.
- **The effect of the differences on the logits** (cell-count rule, 8-bit inputs, angle forms) cannot be had without
  the whole model running.

