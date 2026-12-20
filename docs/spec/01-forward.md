# 01 - Text model top level and hyper-connections

Scope: token ids to logits for pure text, without the insides of the linear-attention, attention, MoE and PLE
blocks. Their specs: 02 gated delta net, 03 attention (QSA), 04 MoE, 05 NVFP4, 06 PLE, 07 output head, 08 DFlash 2.

How sources are cited:

| Tag | File |
| --- | --- |
| `M:n` | `<ref>\transformers\qwen4_moe\modeling_qwen4_moe.py`, line n. The ground truth. |
| `C:n` | `<ref>\transformers\qwen4_moe\configuration_qwen4_moe.py` |
| `U:n` | transformers `cache_utils.py` (public, main at 4d3c8dcf): `<ref>\web\transformers-utils\` |
| `K:n` | transformers `masking_utils.py`, same folder |
| `X:n` | transformers `modeling_utils.py`: `<ref>\web\transformers-moe\` |
| `L:n` | `<ref>\llama.cpp\src-models\qwen4exp.cpp` |
| `B:path:n` | under `<basalt>-0.7.1` |
| `S:path:n` | under `<dev>\Strata` |

What was checked on the real checkpoint (numpy on CPU, scripts in `<ref>\scratch\01-forward\`):
tensor names, dtypes, shapes and bytes; which layers hold which block; that head and embedding are two different
tensors; value ranges; the read and write formulas on real embedding rows (test vectors in 4.9); and the whole
dataflow end to end (4.10): a numpy forward built from this spec and the block specs gives the next-token
distributions of the running Basalt server within 0.07 nats at five of six positions; the sixth is an undecided
position that the reference's own BF16 rounding already moves by 0.14 nats. Five deliberate misreadings of this part
cost 1.2 to 9.5 nats each.
Not checked: equality with the PyTorch model's own output (there is no PyTorch on this machine); inputs longer than
34 tokens; padding. A second engineer checked this file against the sources afterwards: section 10. A third
check compared every step with the arithmetic of llama.cpp and Basalt: sections 8.1 and 11. The formulas below are
the PyTorch code's, read line by line; llama.cpp and Basalt implement the same formulas in other number formats
(8.1).

## 1. What this part does

The text model looks up one 2048-wide embedding row per token, copies it into four parallel 2048-wide residual
streams (the hyper-connections: 8192 values per token), passes the streams through 40 decoder layers, collapses them
to one 2048-wide vector with a last gated mixer and multiplies that vector by the output head (248320 x 2048).
Before each sub-block (attention or MoE) a hyper-connection module READS the streams: per-stream RMS norm, a
rank-256 gate network, mean over the streams; that gives the sub-block's 2048-wide input and four injection weights.
After the sub-block the layer WRITES the block's 2048-wide output into every stream, scaled by that stream's injection
weight; these 81 reads are the only pre-norms and the only final norm of the model. The 80 writes and the one PLE add
of layer 1 (4.3, L1) are the only additions into the streams.

Where it sits:

```
Qwen4MoeForConditionalGeneration            checkpoint class (M:2588)
  model: Qwen4MoeModel                      (M:2040)  visual (not used for text) + language_model
    language_model: Qwen4MoeTextModel       (M:1579)
      embed_tokens                          token id -> e[2048]
      rotary_emb                            position -> (cos, sin), used by the 10 attention layers only
      layers[0..39]: Qwen4MoeTextDecoderLayer (M:1525)
        ple                    layer 1 only     -> spec 06
        attn_hyper_connection  read + write around linear_attn (30 layers, spec 02) or self_attn (10 layers, spec 03)
        mlp_hyper_connection   read + write around mlp (spec 04)
      hyper_connection_mixer   last read, no write: streams -> h[2048]
  lm_head                                   h -> logits[248320]  (spec 07)
```

`Qwen4MoeForCausalLM` (M:2485) is the same text path without the vision wrapper: `model` = `Qwen4MoeTextModel`,
then `lm_head`.

## 2. Config values it uses

`<models>\RadixArk-Qwen4-35B-A3B-NVFP4\config.json`. All keys are under `text_config` unless noted.

| Key | Value | Use |
| --- | --- | --- |
| `hidden_size` | 2048 | N: width of one stream, of every sub-block input and output, of the head input |
| `hc_count` | 4 | C: number of streams. The code refuses `hc_count <= 1` (C:213) |
| `hc_lowrank` | 256 | r: rank of the gate network. The class default is 320 (C:148); the checkpoint value is 256 |
| (no `hc_dim` key) | 8192 | H = hc_count * hidden_size, derived (M:1499). "hc_dim" is only llama.cpp's local name (L:370) |
| `rms_norm_eps` | 1e-06 | eps of every `hc_norm` (M:1500) |
| `num_hidden_layers` | 40 | layers 0..39 |
| `layer_types` | 40 strings: 3 x `"linear_attention"`, then `"full_attention"`, repeated 10 times | block kind per layer (M:1528). At load `"full_attention"` is renamed `"indexed_attention"` (C:197-201); both mean the `self_attn` block |
| `full_attention_interval` | 4 | only builds `layer_types` when that list is absent (C:191-196); not read otherwise |
| `ple_layer_ids` | `[2]` | ONE-indexed (C:46-47, C:257-264): the PLE module is in 0-based layer 1 (M:1534). Must be a linear-attention layer (C:265-272) |
| `vocab_size` | 248320 | V: rows of `embed_tokens` and of `lm_head` |
| `dtype` | `"bfloat16"` | dtype the reference model is loaded in: there every weight and every activation of this part is BF16 (the float32 exceptions are in 4.8). All tensors of this part are stored as BF16 (section 3); the routed experts and the n-gram table of this checkpoint are not (specs 05, 06) |
| `eos_token_id` | 248044 | replaces PLE ids at padded positions only (M:1657-1661); never happens without padding |
| `pad_token_id` | null | `embed_tokens` has no padding row (M:1590) |
| `tie_word_embeddings` | false (also at top level) | `lm_head.weight` is its own tensor |
| `max_position_embeddings` | 1048576 | declared longest sequence: 2^20 tokens, positions 0..1048575. The rotary module only stores the number (M:1044-1045); with `rope_type` `"default"` no code clamps or checks a position |
| `rope_parameters` | `{"mrope_interleaved": true, "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"}` | position embeddings made at the top level (4.2 step 3), consumed in spec 03 |
| `head_dim` | 256 | rotary width = int(256 * 0.25) = 64 (M:1072-1073) |
| `use_cache` | true | a cache object is created when none is passed (M:1629-1630). That the config value becomes the default of the `use_cache` argument is the job of the `merge_with_config_defaults` decorator (M:1599), which was not read |
| top level `architectures` | `["Qwen4MoeForConditionalGeneration"]` | class of the checkpoint |
| top level `image_token_id`, `video_token_id` | 248056, 248057 | placeholders for vision features; absent in pure text |

`generation_config.json` (not used by the forward): `eos_token_id` [248046, 248044], `pad_token_id` 248044,
`do_sample` true, `temperature` 1.0, `top_k` 20, `top_p` 0.95.

Symbols used below: N = 2048, C = 4, H = 8192, r = 256, V = 248320, eps = 1e-6.

## 3. Tensors

All from `docs\spec\tensors-main.tsv` (file and offset of each tensor are there). `{L}` = 0..39.
Every matrix is a PyTorch `Linear` weight: shape [out, in], stored row-major, so element (o, i) is at byte
`2 * (o * in + i)` and each output's weights are one contiguous row.
Stream index convention everywhere: flat index `i = c * 2048 + d`, stream c = 0..3, element d = 0..2047
(follows from M:1665, M:1515-1516, M:1567-1568 and M:87).

| Checkpoint name | dtype | shape | bytes | Meaning and index convention |
| --- | --- | --- | --- | --- |
| `model.language_model.embed_tokens.weight` | BF16 | 248320 x 2048 | 1,017,118,720 | Row = token id, column = d. One row is read per token (4,096 bytes) |
| `model.language_model.layers.{L}.attn_hyper_connection.hc_norm.weight` | BF16 | 8192 | 16,384 | Norm gain MINUS 1 for flat index i. Gain = 1 + value |
| `model.language_model.layers.{L}.attn_hyper_connection.input_mix_weight_down.weight` | BF16 | 256 x 8192 | 4,194,304 | `W_down[k, i]`: row = rank index k (output), column = flat stream index i (input) |
| `model.language_model.layers.{L}.attn_hyper_connection.input_mix_weight_up.weight` | BF16 | 8192 x 256 | 4,194,304 | `W_up[i, k]`: row = flat stream index i (output: gate logit of stream c, element d), column = rank index k (input) |
| `model.language_model.layers.{L}.attn_hyper_connection.block_inject_weight.weight` | BF16 | 4 x 8192 | 65,536 | `W_inj[c, i]`: row = stream c that receives the write (output), column = flat stream index i (input) |
| `model.language_model.layers.{L}.mlp_hyper_connection.hc_norm.weight` | BF16 | 8192 | 16,384 | as above, for the MoE half |
| `model.language_model.layers.{L}.mlp_hyper_connection.input_mix_weight_down.weight` | BF16 | 256 x 8192 | 4,194,304 | as above |
| `model.language_model.layers.{L}.mlp_hyper_connection.input_mix_weight_up.weight` | BF16 | 8192 x 256 | 4,194,304 | as above |
| `model.language_model.layers.{L}.mlp_hyper_connection.block_inject_weight.weight` | BF16 | 4 x 8192 | 65,536 | as above |
| `model.language_model.hyper_connection_mixer.hc_norm.weight` | BF16 | 8192 | 16,384 | final mixer: gain minus 1 |
| `model.language_model.hyper_connection_mixer.input_mix_weight_down.weight` | BF16 | 256 x 8192 | 4,194,304 | final mixer `W_down` |
| `model.language_model.hyper_connection_mixer.input_mix_weight_up.weight` | BF16 | 8192 x 256 | 4,194,304 | final mixer `W_up` |
| `lm_head.weight` | BF16 | 248320 x 2048 | 1,017,118,720 | Row = token id (output), column = d (input). No bias |

Counts (checkpoint): 323 hyper-connection tensors in the text model, 686,047,232 bytes (0.639 GiB):
80 modules x 8,470,528 bytes + the final mixer 8,404,992 bytes. All BF16; the quantisation config lists them, the
head and the embedding under "ignore".

Not in the checkpoint: the final mixer has no `block_inject_weight`; there is no final norm tensor, no
`input_layernorm`, no `post_attention_layernorm`. Under `model.language_model` the only names are `embed_tokens`,
`hyper_connection_mixer` and `layers`. The `mtp.*` tensors hold a separate one-layer draft model with its own
hyper-connection modules; the main forward does not read them.

Which layer holds what (tensor names, checkpoint): `linear_attn.*` in layers 0-2, 4-6, 8-10, ..., 36-38 (30 layers);
`self_attn.*` in layers 3, 7, 11, 15, 19, 23, 27, 31, 35, 39 (10 layers); `ple.*` in layer 1 only; `mlp.*` and both
hyper-connection modules in all 40.

Measured values (checkpoint):

- `hc_norm.weight` really is an offset from 1: layer 0 attention module min -6.5, max 13.0, mean -0.060,
  std 0.553; final mixer mean 2.37, std 1.47, min -0.535, max 10.1 (average final gain about 3.4). Some gains are
  negative (value below -1): 3,023 of the 663,552 gains of the 81 modules. A kernel must not assume positive gains.
- Over all 81 modules: `W_down` std 0.043 to 0.100 per matrix, largest magnitude 5.47; `W_up` std 0.068 to 0.156,
  largest 7.91; `W_inj` (80 matrices) std 0.017 to 0.072, largest 1.83.
- `lm_head.weight` and `embed_tokens.weight` are not tied: 0 of 4000 sampled rows are equal, cosine about 0.
- Embedding rows are small. Over all 248,320 rows: RMS median 0.0124, 1% of the rows below 0.0050, largest 0.0199,
  smallest 1.8e-6 (id 248222); no row is all zero. The mean square of a typical row is 1.5e-4; 108 rows have a mean
  square below eps (1e-6). So eps changes the first norms by 0.3% for typical tokens (1.5% for token 1000) and decides
  them for those 108 rows (their `xn` has an RMS down to 0.004 instead of about 1.1). It must be applied exactly as
  written.

## 4. The math

Shapes are per sequence (batch 1): T tokens in one call, t = 0..T-1. The reference tensors have a leading batch
axis; nothing in this part mixes batch rows. "Reference dtype" is the dtype the PyTorch code computes a step in when
the model is loaded as the config says (BF16). A BF16 result means: the value is rounded to BF16 after that operation.

### 4.1 The answers in short

| Question | Answer | Where |
| --- | --- | --- |
| How are the streams created? | Four identical copies of the embedding row: `R[c, d] = e[d]`. No scaling, no position term | step 4 |
| `hc_norm` | RMS norm of each stream by itself (group of 2048), gain `1 + weight`, eps 1e-6 inside the rsqrt | R1, R2 |
| `input_mix_weight_down`, `input_mix_weight_up` | A rank-256 gate network on the normalised streams: `g = sigmoid(W_up silu((W_down xn) / 4))`, one gate per stream element (8192 values in (0, 1)) | R3-R5 |
| What a sub-block gets | `mixed[d] = (1/4) sum_c g[c, d] * xn[c, d]`: the mean over the streams of gate times NORMALISED stream | R6 |
| `block_inject_weight` | Four injection weights from the same normalised streams: `w[c] = 2 * sigmoid((W_inj xn)[c] / 4)`, in (0, 2) | R7 |
| How a sub-block's output goes back | `R[c, d] += w[c] * y[d]`: added to every RAW stream, scaled per stream. The gate g is not used here | W1, W2 |
| Attention half and MLP half | Same module class, own weights; identical formulas | 4.3 |
| Model-level `hyper_connection_mixer` | The same read without `block_inject_weight`; returns only `mixed` | step 6 |
| Streams to one vector for the head | `h = mixed` of the final mixer; `logits = lm_head.weight @ h`. No other norm | steps 6, 7 |
| Where the norms sit | 81 `hc_norm`: before each of the 40 attention blocks, before each of the 40 MoE blocks, before the head | 4.6 |
| Where PLE enters | 0-based layer 1 only: its 8192-wide output is added to the raw streams before that layer's attention read | L1 |
| Linear vs full attention | Full attention (`self_attn`, QSA) in layers l with l % 4 == 3: 3, 7, ..., 39 (10). Linear attention (`linear_attn`) in the other 30 | L3 |
| dtype of the residual stream | BF16 in the reference. Only the inside of the RMS norm is float32 | 4.8 |

### 4.2 Model: token ids to logits

Inputs: `ids[t]`, T token ids; `n_past`, the number of tokens this sequence already processed.

1. **Embedding.** `e[t, d] = embed_tokens.weight[ids[t], d]`, shape [T, 2048], BF16. A plain row lookup: no
   multiplier, no position embedding (M:1622-1623, M:1590).
2. **PLE ids.** `ple_ids[t] = ids[t]` (M:1625-1627, M:2350-2355). Only where a padding mask marks a position as padding
   is the id replaced by `eos_token_id` 248044 (M:1657-1661). Without padding the mask is None (K:1560-1566) and nothing
   is replaced. `reverse_embedding` (M:1685-1704) is only for callers that pass embeddings without ids: it finds each
   id by exact equality of the embedding row with a row of `embed_tokens.weight`. An engine always has the ids.
3. **Positions.** `pos[t] = n_past + t`, 0-based, int64 (M:1632-1635; through `generate`: M:2720-2759 and the base class,
   which gives the same 0-based index). The code carries three position rows (time, height, width) for images; for
   pure text all three are `pos[t]` (M:1639-1642, M:2750). From them, in float32 (M:1077, M:1084-1087):
   `inv_freq[j] = 1 / 10000000^(2j / 64)`, j = 0..31; `theta[t, j] = float32(pos[t]) * inv_freq[j]`;
   `cos[t] = [cos(theta[t, 0..31]), cos(theta[t, 0..31])]`, `sin[t]` likewise: shape [T, 64] each (M:1097-1102; for
   equal rows the T/H/W interleave changes nothing). Both are then rounded to BF16 (M:1091). `(cos, sin)` goes
   unchanged to the 10 attention layers (spec 03); nothing else uses positions. Queries and keys are rotated by
   their own angles, so with exact cos and sin only differences of positions reach the attention scores: the check of
   4.10 (float64 angles) cannot tell a 0-based from a 1-based count. The code is 0-based. In the reference's own
   arithmetic the absolute position matters a little: its BF16 cos and sin are each off by up to 0.00195, and its
   float32 angle by up to 0.00014 rad below position 4,096 and 0.018 rad near position 600,000. Each engine computes
   the angles differently (8.1, row "step 3").
4. **Streams.** `R[t, c, d] = e[t, d]` for c = 0..3: shape [T, 4, 2048], stored flat as [T, 8192], BF16 (M:1665).
5. **Layers.** For l = 0..39 in order: `R = layer_l(R)` (4.3) (M:1667-1676).
6. **Final mixer.** `h[t] = read(R[t]; hyper_connection_mixer).mixed`, shape [T, 2048], BF16 (M:1678; the module has
   no `block_inject_weight`, so it returns `mixed` alone, M:1519-1520). The reference does this for all T positions.
7. **Head.** For the kept positions only (`logits_to_keep`: the last n positions, 0 = all; X:5164-5185, M:2684-2687,
   M:2545-2547): `logits[t, v] = sum_d lm_head.weight[v, d] * h[t, d]`, shape [kept, 248320], BF16 in the reference,
   no bias (M:2600). Steps 6 and 7 are per position, so dropping positions before step 6 gives the same logits.

Outputs: `logits`; the updated sub-block states; `n_past + T`.

### 4.3 One layer l

Input and output: `R` [T, 4, 2048]. The two modules are `A = layers.l.attn_hyper_connection` and
`F = layers.l.mlp_hyper_connection`.

- L1. Only l = 1: `P = ple(R, ple_ids, state)`, shape [T, 4, 2048] (flat [T, 8192]); `R = R + P`, element by element,
  BF16 (M:1550-1553). PLE gets the raw, un-normalised streams (it has its own norms) and returns an 8192-wide term.
- L2. `(x_attn, w_attn) = read(R; A)`: `x_attn` [T, 2048], `w_attn` [T, 4] (M:1555).
- L3. l % 4 != 3: `y_attn = linear_attn(x_attn; state)` (M:1556-1557; signature M:509). The padding mask it also
  gets (`conv_mask`) is None without padding (4.2 step 2).
  l % 4 == 3: `y_attn = self_attn(x_attn, (cos, sin), counts; state)`, first return value (M:1558-1565; signature
  M:1431). `counts` is what the reference calls the `"indexed_attention"` mask (M:1671): without padding it is not a
  mask but a row of consecutive integers that ends at `n_past + T` (K:1706-1712, with `q_offset` = the tokens already
  in the cache, U:2125-2130). It carries nothing beyond the two counts; how the block uses it is in spec 03.
  `y_attn` is [T, 2048] in both cases.
- L4. `R = write(R, y_attn, w_attn)` (M:1567-1568).
- L5. `(x_mlp, w_mlp) = read(R; F)` (M:1570). This read sees the streams AFTER the attention write.
- L6. `y_mlp = mlp(x_mlp)`, [T, 2048] (M:1571; signature M:736). Per position, no state.
- L7. `R = write(R, y_mlp, w_mlp)` (M:1573-1574). Return R.

Names of what crosses the border to the other specs:

| Block | Input from this part | Output to this part | State it owns |
| --- | --- | --- | --- |
| `layers.1.ple` (06) | R [T, 8192] raw streams before layer 1's attention read; `ple_ids` [T] | P [T, 8192], added to R | previous token ids, short conv history |
| `linear_attn` (02), 30 layers | `x_attn` [T, 2048] | `y_attn` [T, 2048] | recurrent state, conv history |
| `self_attn` (03), 10 layers | `x_attn` [T, 2048]; `cos`, `sin` [T, 64]; the counts `n_past` and T (L3) | `y_attn` [T, 2048] | keys, values, indexer entries of all earlier tokens |
| `mlp` (04, 05), 40 layers | `x_mlp` [T, 2048] | `y_mlp` [T, 2048] | none |
| head (07) | `h` [T, 2048] | `logits` [T, 248320] | none |

### 4.4 The read: `read(R; M)` for one token

M is one of the 81 modules. Short names: `w_norm = M.hc_norm.weight` [8192], `W_down = M.input_mix_weight_down.weight`
[256, 8192], `W_up = M.input_mix_weight_up.weight` [8192, 256], `W_inj = M.block_inject_weight.weight` [4, 8192]
(absent in the final mixer). Input `R[c, d]`, flat `R[i]` with i = c * 2048 + d. Code: M:1505-1522, norm M:85-96.

| Step | Formula | Shape | Reference dtype |
| --- | --- | --- | --- |
| R1 | `ms[c] = (1/2048) * sum_d R[c, d]^2` | [4] | float32 (R widened first, M:92, M:87-88) |
| R2 | `xn[c, d] = (R[c, d] * rsqrt(ms[c] + 1e-6)) * (1 + w_norm[c*2048 + d])` | [4, 2048] | float32, in this order; then rounded to BF16 (M:88, M:95-96). `1 + w_norm` is a float32 sum |
| R3 | `z[k] = (sum_i W_down[k, i] * xn[i]) / 4` | [256] | BF16 product result, then divided by 4 (exact) (M:1513) |
| R4 | `lo[k] = silu(z[k]) = z[k] * sigmoid(z[k])` | [256] | BF16 (M:1513) |
| R5 | `a[i] = sum_k W_up[i, k] * lo[k]`; `g[i] = sigmoid(a[i])` | [8192] = [4, 2048] | BF16, BF16 (M:1514-1515) |
| R6 | `mixed[d] = (1/4) * sum_c g[c, d] * xn[c, d]` | [2048] | products BF16 [4, 2048], mean BF16 (M:1516-1518) |
| R7 | `u[c] = (sum_i W_inj[c, i] * xn[i]) / 4`; `w[c] = 2 * sigmoid(u[c])` | [4] | BF16 at each operation (M:1521). Skipped when M has no `W_inj` (M:1519-1520) |

Returns `mixed`, `w`, and R itself, unchanged (M:1522: the third value handed back is the raw input, not `xn`).

Points that are easy to get wrong:

- The norm is per stream: the mean of squares is over the 2048 values of one stream, not over all 8192 (M:86-87).
- eps is added to the mean of squares, inside the rsqrt (M:88).
- The gain is `1 + w_norm` (M:95; the weights are initialised to zero for that reason, M:1020-1022).
- The division by 4 (`hc_count`) is inside the silu (R3, R4) and inside the sigmoid (R7). It is `2 * sigmoid(u)`
  with `u` already divided, not `2 * sigmoid(.) / 4`.
- `mixed` is built from the normalised streams `xn`, not from R. The write goes to the raw R, not to `xn`.
- It is a mean over the streams (factor 1/4), not a sum.
- The gate g has one value per stream element (8192); the injection weight has one value per stream (4).
- `W_down` and `W_inj` have the same input `xn`; `W_up` has the input `lo`. Nothing can be multiplied together in
  advance: silu sits between `W_down` and `W_up`, a sigmoid after `W_up`, and `xn` enters again as a factor.

### 4.5 The write: `write(R, y, w)` for one token

`y` [2048] is the sub-block output, `w` [4] the injection weights of the read that fed that sub-block.

| Step | Formula | Shape | Reference dtype |
| --- | --- | --- | --- |
| W1 | `p[c, d] = y[d] * w[c]` | [4, 2048] | BF16 (M:1567, M:1573) |
| W2 | `R[c, d] = R[c, d] + p[c, d]` | [4, 2048] | BF16 (M:1568, M:1574) |

A rank-1 update without weights. R on the right-hand side is the stream as it was before the read (for l = 1's
attention half: after the PLE term was added).

### 4.6 Where every norm sits

| Norm | Count | Position | Form |
| --- | --- | --- | --- |
| `layers.{L}.attn_hyper_connection.hc_norm` | 40 | first step of the read before the attention / linear-attention block | per stream (4 groups of 2048), gain 1 + w, eps 1e-6 |
| `layers.{L}.mlp_hyper_connection.hc_norm` | 40 | first step of the read before the MoE block | same |
| `hyper_connection_mixer.hc_norm` | 1 | first step of the last read, before the head | same |

There is no norm on the embedding, none after a sub-block, none after the last layer other than the final mixer's
`hc_norm`, and none after the final mixer. Norms inside the blocks belong to their specs: PLE `norm_key`,
`norm_query`, `norm_conv` (the same grouped form over 8192); attention `q_norm`, `k_norm` (over 256, gain 1 + w) and the
indexer's two norms (over 128); the linear-attention output norm (over 128; it multiplies by its weight directly, not by
1 + weight, M:104-120).

### 4.7 Whole dataflow as pseudo-code

One token (T = 1); for T > 1 every line below runs per token, and only the calls marked [seq] look at earlier tokens.
`P = model.language_model.`; all weight names are checkpoint names.

```
function read(R[4][2048], mod, has_inject):
    w_norm = P+mod+".hc_norm.weight"                    # [8192]
    W_down = P+mod+".input_mix_weight_down.weight"      # [256][8192]
    W_up   = P+mod+".input_mix_weight_up.weight"        # [8192][256]
    for c in 0..3:
        ms[c] = (1/2048) * sum_d R[c][d]^2
        s[c]  = rsqrt(ms[c] + 1e-6)
        for d in 0..2047:  xn[c][d] = (R[c][d] * s[c]) * (1 + w_norm[c*2048+d])
    for k in 0..255:
        z[k]  = (sum_{c,d} W_down[k][c*2048+d] * xn[c][d]) / 4
        lo[k] = z[k] * sigmoid(z[k])
    for c in 0..3, d in 0..2047:
        g[c][d] = sigmoid(sum_k W_up[c*2048+d][k] * lo[k])
    for d in 0..2047:  mixed[d] = (g[0][d]*xn[0][d] + g[1][d]*xn[1][d] + g[2][d]*xn[2][d] + g[3][d]*xn[3][d]) / 4
    if has_inject:
        W_inj = P+mod+".block_inject_weight.weight"     # [4][8192]
        for c in 0..3:  w[c] = 2 * sigmoid((sum_{c2,d} W_inj[c][c2*2048+d] * xn[c2][d]) / 4)
    return mixed, w

function write(R, y[2048], w[4]):
    for c in 0..3, d in 0..2047:  R[c][d] = R[c][d] + w[c] * y[d]

function token(id, pos, state):                         # pos = number of tokens before this one
    e = P+"embed_tokens.weight"[id]                     # [2048]
    (cos, sin) = rotary(pos)                            # [64] each, step 3
    for c in 0..3:  R[c] = e                            # [4][2048]
    for l in 0..39:
        if l == 1:
            R = R + ple(R, id, state.ple)               # [seq]  P+"layers.1.ple.*", spec 06
        (x_attn, w_attn) = read(R, "layers.l.attn_hyper_connection", true)
        if l % 4 == 3:
            y_attn = self_attn_l(x_attn, cos, sin, pos, state.attn[l])     # [seq]  spec 03
        else:
            y_attn = linear_attn_l(x_attn, state.lin[l])                   # [seq]  spec 02
        write(R, y_attn, w_attn)
        (x_mlp, w_mlp) = read(R, "layers.l.mlp_hyper_connection", true)
        y_mlp = mlp_l(x_mlp)                                               # spec 04
        write(R, y_mlp, w_mlp)
    (h, _) = read(R, "hyper_connection_mixer", false)   # [2048]
    for v in 0..248319:  logits[v] = sum_d "lm_head.weight"[v][d] * h[d]
    return logits
```

Names in the PyTorch code for the same tensors: `hyper_input` = R at the read; `hyper_input_normed` = xn;
`input_mix_weight` = first lo, then g (the variable is reused); `mixed_input` = mixed; `injection_weights` = w;
`injection` = p; `hidden_states` = R, then x, then y, then R again within one layer.

### 4.8 Dtypes

- Reference: weights BF16, the stream R BF16, every sub-block input and output BF16, logits BF16 (generation code
  widens them to float32 afterwards). Float32 appears only inside the RMS norm (R1, R2), whose result is rounded back
  to BF16, and in the angles of step 3. Each write rounds twice: the product p, then the sum. The division by 4 and
  the factor 2 are exact in BF16.
- How PyTorch sums the BF16 matrix products (R3, R5, R7, step 7) and the BF16 mean (R6) depends on the device and
  library; it could not be read from the model code (section 9, question 2).
- Size of the reference's own rounding noise (measured, layer 0 attention read, tokens 1000, 50000, 123456): the same
  read with every result rounded to BF16 as listed above differs from the unrounded read by 2.0e-3 to 2.3e-3 relative
  RMS in `mixed` (largest single difference 0.017 to 0.034, on values of size 4 to 8, where the BF16 step is 0.031
  to 0.0625). An engine that keeps float32 activations therefore cannot match the PyTorch model more closely than
  that per read, and does not need to.
  Over the whole model: rounding every result of this part as the reference does moved the next-token distribution
  by 0.009 nats at a decided position and by 0.14 nats at an undecided one, where it also changed the first choice
  (4.10).
- `1 + w_norm` may be stored as float32 `float32(1) + float32(w_norm)`: that is the sum the reference computes (M:95).
  It must not be stored in 16 bits: the sum needs up to 24 significant bits. (As float32 it equals the real sum for
  all but 8 of the 663,552 gains; those are off by at most 6e-8 relative, in the reference as well.)
- The injection weights are where the reference's rounding is largest in relative terms. `W_inj xn` reached 219 in
  size (layer 0 attention module, 4000 token ids), and between 128 and 256 the BF16 step is 1. Against the unrounded
  value the reference's `w` (BF16 `xn`, BF16 dot, BF16 sigmoid) is off by 0.24% (median), 0.9% (99th percentile) and
  at most 1.7% for weights above 0.01, and by up to 15% for smaller weights. With a float32 dot on a BF16 `xn`:
  0.03%, 0.13%, 0.5%, and 3.5% for smaller weights. An engine with float32 sums is closer to the real-number
  formula than the reference is; it cannot be closer to the reference than these numbers (`inj_noise.py`,
  `gain_exact.py` in
  `<ref>\scratch\01-forward-cross\`).
- Not a model property but needed by kernels: the arguments of the exponentials are large. In layer 0's attention
  read over all 248,320 token ids (4.9): `z` from -107 to +79, the gate logit `a` from -297 to +133, `u` from -70 to
  +47. In later layers `u` reached -60 on 29 tokens (injection weights down to 2e-26, 4.10); their full ranges are not
  known. A float32 `exp` overflows above 88.7. So `sigmoid` and `silu` must stay finite for large arguments of either
  sign: `1 / (1 + exp(-x))` gives 0 or 1 when exp overflows, never NaN, and `silu(x) = x / (1 + exp(-x))` is safe the
  same way; a form with `exp(x)` in both numerator and denominator gives inf / inf = NaN.
- Sizes: single values of R reached 200 after 40 layers (4.10). Far inside the range of a 16-bit float, but not of
  its precision: BF16 has 8 significant bits, so between 128 and 256 its step is 1, and the reference's BF16 stream
  drops any write smaller than 0.5 to such an element. A float32 stream does not. A fixed-point or 8-bit form of R
  would need a scale per token and stream.

### 4.9 Test vectors and value ranges (checkpoint, float64 arithmetic on the exact BF16 weights)

Layer 0 attention module (`layers.0.attn_hyper_connection`), streams = four copies of the embedding row. All arrays:
`<ref>\scratch\01-forward\hc_vectors.npz` (written by `check4.py` there).

| Quantity | Token id 1000 | Token id 50000 |
| --- | --- | --- |
| `e[0:4]` | -0.0006943, 0.0053406, 0.004364, -0.0093994 | -6.4373016e-05, 2.0446777e-03, -6.2988281e-02, 1.7852783e-03 |
| `ms[c]` (all c) | 3.3146302e-05 | 1.725e-04 |
| `rsqrt(ms + eps)` | 171.1307917 | 75.9086452 |
| `xn[0, 0:4]` | -0.0740253, 0.7559616, 0.5338575, -1.8410119 | -3.0444989e-03, 1.2838065e-01, -3.4179218, 1.5510465e-01 |
| `xn[3, 0:4]` | -0.0751856, 0.7639942, 0.5571956, -1.5527647 | -3.0922183e-03, 1.2974479e-01, -3.5673392, 1.3081992e-01 |
| `z[0:4]` | -3.8868796, -9.5109783, -4.8428237, -3.5833964 | -3.3051451, 0.5870879, -4.3708973, -5.257143 |
| `lo[0:4]` | -0.0781149, -0.0007041, -0.0378858, -0.0968601 | -0.116986, 0.3773195, -0.0545581, -0.0272486 |
| `g[0, 0:4]` | 0.8456807, 0.9973084, 0.9994625, 0.9993811 | 0.8910489, 0.9999464, 0.9943997, 0.9999735 |
| `g[3, 0:4]` | 0.9511764, 0.4426431, 0.8156242, 0.8647353 | 0.9996246, 0.9995772, 0.9996357, 0.9996734 |
| `mixed[0:4]` | -0.0842108, 0.4692189, 0.5241615, -1.3501024 | -0.0036196, 0.1285871, -3.522716, 0.1195605 |
| `u[0:4]` | -33.6419797, -30.8060382, -35.2486941, -2.8156805 | -31.4506241, -28.3194673, -30.892915, -2.0855191 |
| `w[0:4]` | 4.9034737e-15, 8.3586781e-14, 9.8336930e-16, 1.1296538e-01 | 4.3873018e-14, 1.0047120e-12, 7.6631525e-14, 2.2102456e-01 |
| `R[3, 0:4]` after `write(R, y = mixed, w)` | -0.0102072, 0.0583461, 0.0635761, -0.1619142 | -0.0008644, 0.0304656, -0.841595, 0.0282111 |
| final mixer on the same four copies: `h[0:4]` | -0.3032056, 0.2164807, 3.4685457, -4.8233985 | -1.5061912e-02, 4.0469789e-01, -22.352712, 4.5557706e-01 |

Ranges in that module over ALL 248,320 token ids (float32 on the exact BF16 weights; `vocab_ranges.py` in
`<ref>\scratch\01-forward-verify\`, 22 s on the CPU; the first version of this list came from 300
and 2000 random ids and had narrower extremes):

- `xn` RMS per stream: median 1.14, 1% to 99% of the values 1.04 to 1.47 (not 1: the gains differ from 1), extremes
  0.004 (the rows below eps, section 3) and 2.25. `z` from -107 to +79, `lo` from -0.28 to 79, the gate logit `a` from
  -297 to +133. `g` covers the whole range from 0 to 1 (mean 0.885). `mixed` RMS: median 0.92, 1% to 99% 0.76 to 1.10,
  extremes 0.002 and 1.39; largest single value 56.
- Injection weights are far from 1. Streams 0, 1, 2: `u` has median -29.4 (5% to 95%: -38.3 to -20.0, extremes -69.9
  and +47.3), so `w` is below 1e-3 on all three streams for 96.8% of the token ids (median 3.4e-13, smallest 8e-31)
  and above 1 for 3.2% of the values. Stream 3: `u` median -2.02 (5% to 95%: -2.55 to -1.32, extremes -4.2 and +1.8),
  `w` median 0.235, above 1 for 2.6% of the ids. For most tokens the first attention block therefore writes into
  stream 3 only, and streams 0 to 2 still hold the plain embedding at layer 0's MoE read.
- With four equal streams the layer 0 attention read depends on the token id alone.
- All of this is layer 0. From layer 10 on the injection weights reach 2 and every stream is written (4.10).

### 4.10 End-to-end check (numpy on CPU, this machine)

`forward_all.py` in the scratch folder runs 4.2 to 4.5 in float64 on the exact checkpoint weights, layer by layer
over all tokens of a prompt, from empty state. The blocks are short numpy forms of the PyTorch code, compared with it
line by line: linear attention as the token-by-token recurrence, attention over all earlier tokens (below 2,052
tokens nothing is dropped, spec 03), MoE with the NVFP4 expert weights decoded and unrounded activations, PLE from
task 06's numpy model. Its read and write reproduce the test vectors of 4.9 exactly. Token ids, the rendered chat
template and the comparison values come from the running Basalt server (`/apply-template`, `/tokenize`, chat
completions with the 20 most likely tokens of each position; it reports the same log probabilities for greedy and
for sampled requests).

Basalt is not the reference. On this machine it computes with rounded copies of nearly everything outside the routed
experts: E4M3 down and up matrices in the hyper-connections fed E4M3 activations (8.1), int8 dense projections fed
int8 activations, Q8_0 head and embedding, a 4-bit n-gram table (spec 11). Its own documentation gives 0.02 to 0.10
nats mean KL per position and 91 to 96% equal first choices against the BF16 model
(B:docs/precision/qwen4-35b-a3b.md:55, 61, 86).

Positions compared. Prompt B: chat template with reasoning off and the user text "Name the capital of France.",
29 tokens. Prompt C: the same with "Say one random English word.", 29 tokens, then Basalt's own answer
`**Luminous**` token by token (ids 332, 43, 9810, 757, 332). KL = sum over Basalt's 20 reported tokens of
`q_basalt * ln(q_basalt / q_numpy)` in nats, both renormalised to these tokens.

| Position | Basalt: token, p | numpy: token, p | KL | KL when numpy uses E4M3 down and up matrices |
| --- | --- | --- | --- | --- |
| B, first answer token | `The` 0.977 | `The` 0.990 | 0.006 | 0.032 |
| C, first answer token | `**` 0.550 | `C` 0.176 (`**` 0.161) | 0.476 | 0.118, first choice `**` |
| C, after `**` | `L` 0.502 | `L` 0.525 | 0.014 | 0.036 |
| C, after `**L` | `umin` 0.564 | `umin` 0.442 | 0.068 | 0.061 |
| C, after `**Lumin` | `ous` 0.9998 | `ous` 0.9997 | 0.000 | 0.000 |
| C, after `**Luminous` | `**` 0.983 | `**` 0.952 | 0.014 | 0.000 |
| C, after `**Luminous**` | stops | `<\|im_end\|>` (id 248046) 0.992 | - | - |

Raw prompt A, "The capital of France is" (ids 760, 6511, 314, 9338, 369): numpy gives " Paris" with p 0.41 (then
" known" 0.08, " ______" 0.07); Basalt at temperature 0 writes " Paris" (it reports no probabilities for raw prompts).
The 29-token and the 34-token run of prompt C give the same streams for their common tokens (1e-15 relative).

The outlier is not a formula error: at C's first answer token the model is undecided between an answer in bold
(`**`) and a bare word, and that position is unstable against small changes in this part alone. Same numpy forward,
only this part changed; KL from the unchanged run over the whole vocabulary, in nats:

| Change in this part | A, last token | B, first answer | C, first answer | p(`**`) at C | KL to Basalt at C |
| --- | --- | --- | --- | --- | --- |
| none (float64 throughout) | 0 | 0 | 0 | 0.161 | 0.476 |
| every result rounded to BF16 where the reference rounds (4.8) | 0.0088 | 0.0040 | 0.143 | 0.229 | 0.322 |
| down and up matrices as int8 rows, scale = largest magnitude / 127 | 0.0054 | 0.560 | 0.216 | 0.355 | 0.117 |
| down and up matrices as E4M3 rows, scale = largest magnitude / 448 (Basalt's format) | 0.0024 | 0.0078 | 0.257 | 0.413 | 0.118 |

What follows from it:

- The reference's own BF16 rounding moves an undecided position by more than 0.1 nats and changes its first choice
  (`C` to `**`). The PyTorch model's output is not defined more sharply than that at such positions. A test
  against any reference needs many positions and a KL budget; equal first choices cannot be demanded.
- The mechanism is visible in the expert choice: under these variants the last token gets a different set of
  8 experts in 3 to 8 of the 40 layers at A, 5 to 30 at B and 12 to 16 at C (3 to 39 of its 320 experts).
- E4M3 copies of the down and up matrices change the output about as much as the reference's own BF16 rounding:
  0.3, 2 and 1.8 times as much at A, B and C.
- int8 rows with one scale per row did the same at A and C but moved the decided position B by 0.56 nats (`The` from
  0.99 to 0.54, 39 experts changed). Their typical weight error is smaller than E4M3's (relative RMS per matrix,
  median over the 81 modules: `W_down` 1.9%, `W_up` 1.1%, against 2.6% and 2.5%), but it is an absolute error: a row
  of `W_down` can hold one weight 62 times its RMS, and the worst row is off by 14% (E4M3: 3%). Three positions, not
  a statistic; enough to rule out int8 rows of this kind untested.
- With E4M3 copies of the two big matrices the outlier comes down to 0.118 nats; the other positions stay
  within 0.07 nats either way. That is not evidence that this format explains the outlier: Basalt codes the
  activations too, and with this part computed the way Basalt's code computes it 0.27 or 0.46 nats are left (next
  table).

This part computed in each arithmetic of 8.1, the blocks unchanged, whole-sequence passes from empty state (added by
the cross-check of section 11; `forward_cross.py` and `cmp.py` in `<ref>\scratch\01-forward-cross\`).
KL from the exact run over the whole vocabulary; KL to Basalt over its 20 reported tokens, as in the first table:

| This part computed as | KL at A | KL at B | KL at C | First choice at C | p(`**`) at C | KL to Basalt at B | KL to Basalt at C |
| --- | --- | --- | --- | --- | --- | --- | --- |
| exact (float64) | 0 | 0 | 0 | `C` 0.176 | 0.161 | 0.006 | 0.476 |
| the reference's dtypes (4.8) | 0.0088 | 0.0040 | 0.143 | `**` 0.229 | 0.229 | 0.001 | 0.322 |
| E4M3 `W_down` and `W_up`, activations unrounded | 0.0024 | 0.0078 | 0.257 | `**` 0.413 | 0.413 | 0.032 | 0.118 |
| Basalt's window chain | 0.0056 | 0.0086 | 0.094 | `L` 0.184 | 0.153 | 0.031 | 0.464 |
| Basalt's prompt chain | 0.0048 | 0.0080 | 0.265 | `**` 0.318 | 0.318 | 0.004 | 0.269 |

- At the decided positions A and B Basalt's two chains cost 0.005 to 0.009 nats: the size of the reference's own
  rounding (0.004 to 0.009), although a single read is up to 4.5 times as far from the exact read (8.1).
- At C the exact run has three candidates within 0.015 of each other (`C` 0.176, `L` 0.162, `**` 0.161). The five
  arithmetics give three different first choices and p(`**`) from 0.15 to 0.41.
- Basalt's two chains differ from EACH OTHER by 0.24 nats at C (0.002 at A, 0.02 at B). One engine has two answers
  for one text there, depending on whether its tokens ran as prompt or as window rows (section 6).
- Position C cannot tell arithmetics apart, and no row reproduces Basalt there. Which chain Basalt itself used for
  these 29-token prompts was not determined (a prompt normally runs in its prompt chain, whose row is the closer of
  the two at both B and C). The rows for Basalt are numpy forms written from its code, not its kernels (11.4).

What the check can detect. The same forward with one deliberate misreading each, prompt A, KL from the correct run
(the BF16 rounding effect at this position is 0.0088):

| Misreading | KL in nats | p(" Paris") (correct: 0.407) |
| --- | --- | --- |
| PLE term left out | 7.86 | 3e-7, another token first |
| PLE in 0-based layer 2 instead of layer 1 | 1.15 | 0.031, another token first |
| division by 4 outside the silu: `silu(W_down xn) / 4` | 1.75 | 0.060 |
| injection without the division: `2 * sigmoid(W_inj xn)` | 9.55 | 2e-5, another token first |
| `mixed` from the raw streams: `mean_c g * R` | 9.28 | 4e-6, another token first |

Sizes along the layers (prompts A / B, last token unless noted):

- Sub-block inputs: `x_attn` RMS 0.18 to 0.97, `x_mlp` 0.22 to 0.91. Outputs: `y_attn` RMS 0.04 to 1.04, `y_mlp`
  0.02 to 0.64.
- R per stream: RMS 0.004 to 0.11 after layer 0 (stream 3 is 7 to 30 times larger than the other three), 0.02 to
  0.13 after layer 9, 0.08 to 0.33 after layer 19, 0.2 to 1.7 after layer 29, 0.7 to 2.7 after layer 39. Largest
  single value over all tokens: 1.3 / 1.4 after layer 0, 31 / 80 after layer 29, 52 / 200 after layer 39.
- Injection weights, 80 values per line (10 layers x 2 modules x 4 streams):

  | Layers | median | share below 0.01 | share above 1 | largest |
  | --- | --- | --- | --- | --- |
  | 0-9 | 0.05 / 0.02 | 30% / 40% | 1% / 0% | 1.12 / 0.74 |
  | 10-19 | 0.03 / 0.06 | 40% / 34% | 12% / 20% | 1.998 / 1.999 |
  | 20-29 | 0.07 / 0.37 | 34% / 28% | 20% / 31% | 1.999 / 2.000 |
  | 30-39 | 0.44 / 0.76 | 16% / 15% | 28% / 45% | 2.000 / 2.000 |

  Smallest value over all tokens and layers: 1.4e-19 / 2.0e-26. An attention write reaches 2.2 of the 4 streams with
  a weight above 0.01 on average, a MoE write 3.4 to 3.5: no stream stays untouched for long.
- The PLE term (RMS 0.010 / 0.008 over the token's 8192 values) is as large as the streams it is added to (RMS 0.004
  to 0.008 for streams 0 to 2 after layer 0).

Not covered: equality with the PyTorch model itself (no PyTorch on this machine); inputs of 2,052 tokens and more,
where the attention drops tokens; the decode and window forms (only whole-sequence passes from empty state were run);
padding; expert inputs rounded to 4 bits.

## 5. Decode form

State this part keeps to process token t after the tokens before it:

| Item | Shape | Bytes | Update after a token |
| --- | --- | --- | --- |
| `n_past`: number of tokens processed = position of the next token | 1 x int64 | 8 | `n_past = n_past + 1` |

Nothing else. In the reference `n_past` is the token counter of layer 0's cache entry (read at M:1633 through
U:2043-2047 and U:1411-1412; advanced by the number of tokens of a call at U:1491-1493, and by 1 on the single-token
path, M:219-220 and U:1414-1420).

The stream R is NOT state. It is rebuilt from the embedding row for every token, and no value of token t's R is read
by token t+1. Per-token scratch of this part:

| Buffer | Values | Bytes as float32 | Bytes as BF16 (reference) |
| --- | --- | --- | --- |
| R | 4 x 2048 | 32,768 | 16,384 |
| xn (per read) | 4 x 2048 | 32,768 | 16,384 |
| z / lo (per read) | 256 | 1,024 | 512 |
| mixed = x_attn, x_mlp, h | 2048 | 8,192 | 4,096 |
| w (per read) | 4 | 16 | 8 |
| logits | 248320 | 993,280 | 496,640 |

State that this part only passes through (contents, shapes and bytes are in the block specs): per linear-attention
layer its recurrent state and conv history (30 layers); per attention layer the keys, values and indexer entries of
all earlier tokens (10 layers); for layer 1 the PLE's previous token ids and conv history. The reference keeps them
in one cache entry per layer; with PLE the linear-attention entries have three conv-state slots (C:187-189).

Per token: run section 4 with T = 1, `pos = n_past`, then add 1 to `n_past`. One token at a time gives the same
values as one call over T tokens, because every step of this part is per token (bit for bit only if both forms use
the same order of operations).

What the two running engines carry for this part from token to token (read for this purpose, section 11): nothing
more than the reference. Three things an implementation has to get right to keep it so:

- **Scratch that outlives its token.** In llama.cpp the streams are a temporary of each batch's graph, built from
  the embedding rows (L:500-502). In Basalt R, the last block output and the last injection values are fixed device
  buffers that still hold the PREVIOUS token's values when a token starts. They are dead only because the embedding
  broadcast overwrites R and layer 0's attention read folds no write (B:src/models/qwen4exp/decode/layer.cpp:1510,
  B:src/models/qwen4exp/decode/verify/record_layer.cpp:67: a write is pending only for l > 0). An engine that folds
  each write into the next read (section 8) must keep that rule: the pending pair (`y`, `w`) dies with its token.
  The first read of a token applies none; the last write of a token (layer 39's MoE) is applied inside or before
  the final mixer's read (B:src/models/qwen4exp/decode/verify/record_head.cpp:51), never left for the next token;
  and the write before layer 1's PLE step is applied first, because that step reads R
  (B:src/models/qwen4exp/decode/layer.cpp:1511-1516).
- **Values added from outside the model.** Both engines can add a user's control vector to R after a layer (L:561;
  B:src/models/qwen4exp/decode/layer.cpp:1643-1653), and Basalt adds a per-slot offset to the rotary position of
  slots that hold an image (B:src/models/qwen4exp/decode/verify/execution.cpp:43; 0 for text). Server options, not
  model state; with neither, `pos` is the plain 0-based token count in both engines.
- **Where the PLE's earlier token ids live** is the engine's choice, and it decides what a rollback must touch
  (section 6): the reference keeps the last ids in a third conv-state slot of layer 1's cache entry (M:861-879);
  llama.cpp reads them from the attention cache's cells (L:1346), so removing a position removes its id.

Between requests this part has nothing to reset besides `n_past` (0 for a new sequence, the number of reused tokens
after a prefix-cache hit, with the block states of exactly that token count).

Outputs per token: `logits` (the distribution of the next token). Optional taps for other parts: the 8192-wide R
after layer 39 (input of the checkpoint's MTP draft head, L:565-568) and the hidden states the DFlash 2 drafter
reads at five layers (section 9, question 1).

## 6. Window form

W consecutive tokens with known ids, `n_past` tokens before them: `pos[j] = n_past + j`, j = 0..W-1. Nothing in this
part limits W. What sets it: the drafter's `block_size` is 8 (its `config.json`; how many rows a verify window then
has is spec 08's matter), and Basalt's read for this model takes up to 512 rows per call
(B:include/basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp:20; its reads for 8 rows, or 64 on int8 copies, do not run
for this model: 8.3).
In speculative verification row 0 is the last accepted token and rows 1..W-1 are draft tokens; the logits of row j
check draft token j+1.

Dependencies: the values of (layer l, row j) need (layer l-1, row j) through R, and (layer l, rows before j) only
inside the blocks marked [seq] in 4.7. So the window may run layer by layer over all W rows, reading each weight
once for the whole window. The check of 4.10 computes in exactly this order (all rows of a layer, then the next
layer).

Independent per row (any order, or one matrix-matrix product per weight):

- the embedding lookup, the positions and `(cos, sin)`, the four copies;
- every read (R1-R7) and every write (W1, W2) of all 81 modules;
- the MoE block (spec 04);
- the final mixer and the head.

Chained from row to row, inside the blocks only (their specs give the formulas):

- `linear_attn` (30 layers): the recurrent state after row j-1 is the input state of row j, and the block's short
  convolution reads the previous rows' inputs.
- `self_attn` (10 layers): row j attends to the keys and values of all earlier tokens, including rows 0..j-1 of the
  same window, and the indexer's entries grow with them. Each row's own key and value come from its own `x_attn`.
- `ple` (layer 1): the n-gram of row j uses the ids of rows j-2..j (known up front), and its short convolution reads
  earlier rows' PLE values.

When only the first k of the W rows are kept (1 <= k <= W):

- This part: `n_past` grows by k, not by W. Rows k..W-1 of R, x, y, h and logits are thrown away; nothing of them
  was stored. The logits of row k-1 stay valid: they give the next token. If the taps of section 5 are exported,
  the tap rows k..W-1, and whatever a drafter built from them, must be dropped or be overwritten before anything
  reads them: Basalt hands its drafter the taps of ALL W rows before k is known and relies on the next draft
  overwriting those positions first (B:include/basalt/models/qwen4exp/decode/dflash2.hpp:99-103; spec 11).
- The blocks must be left as if only rows 0..k-1 had run: the recurrent state and conv history of each of the 30
  linear-attention layers as they were after row k-1; keys, values and indexer entries of rows k..W-1 removed in
  the 10 attention layers, including what the indexer derived from GROUPS of tokens (the pooled entry of a group
  that a rejected row completed, and the raw rows of the group left open at row k-1; spec 03); the PLE's id
  context and conv history back to row k-1.
- For comparison, the reference does it by recording: with recording switched on, a multi-token call hands the cache
  the recurrent states of its last tokens and the conv history is kept untrimmed; `crop(-n)` then takes the state from
  before the last n tokens, cuts the conv history and subtracts n from the token counter (U:1359-1405, U:1519-1551).
  For the indexer it records the raw rows of every group a call touched and on `crop(-n)` cuts the pooled entries
  back to the kept length and rebuilds the open group's raw tail from that record (U:378-381, U:409-445).
- This list is complete for the model state. The reference's forward writes to its cache in exactly these places:
  key and value rows (M:1455), the indexer's pooled entries and tail (M:1354), a conv history (the linear block's
  M:224, the PLE's M:955, the PLE's id context M:877), a recurrent state (M:639) and the token counter (M:220, or
  inside the conv update, U:1491-1493). Each is covered above. Outside the model and not covered: the drafter's own
  context, sampler state (penalty history, random numbers used for rejected rows), anything a server keeps per
  request.
- Neither running engine undoes; both commit late. llama.cpp keeps one committed recurrent state per sequence and
  the block inputs of a short last batch; the next batch first replays the rows that were kept, commits, then runs
  its own tokens (`<ref>\llama.cpp\src-models\delta-net-base.cpp`:127-135). A Basalt window of two
  or more rows never writes the recurrent state; a commit graph replays the k kept rows afterwards and may still
  be running when the next window starts, whose first kernel then finishes it
  (B:src/models/qwen4exp/decode/verify/record_inputs.cpp:60-67; spec 11). A late commit has two conditions of its
  own: the replay must produce the bits the window computed for rows 0..k-1 (the logits of row k-1 are already
  out), and nothing of the next window may read a block's state before its commit is complete. From this
  part a late commit needs the `x_attn` rows of the kept tokens (or what the block derived from them) to outlive
  the window; R itself need not.

For drafting to give the same text as plain decoding, rows 0..k-1 of a window must equal what token-by-token decoding
computes. In this part that only needs the same per-row order of operations in the W = 1 and the W > 1 kernels
(Basalt states this property for its reads: B:src/models/qwen4exp/kernels/hc_fp8_mix.cu:5-16, :813-815 for the read
that runs for this model, B:include/basalt/models/qwen4exp/kernels/fused_gr.hpp:47, 59 for its other one). It covers
everything whose rounding depends on a group of values: a scale shared by several rows, a sum whose order depends on
W, or a kernel choice by W (Basalt's two kernel routes, for up to 4 rows and for more, are built to give the same
bits).
It has to hold bit for bit: differences of the size of one rounding change a few percent of a token's experts and,
at undecided positions, its first choice (4.10).

Prompt processing is the same form with a large W. If it has kernels of its own, the same condition applies to
them, or the engine has two answers for one text: Basalt's prompt chain and window chain round different things
(8.1), so the state a prompt pass leaves is not the state its windows would have left for the same tokens. A
conversation continued from kept state, whose earlier answers ran as window rows, then need not give the bits of the
same conversation sent afresh, where all of it is prompt. That follows from the code read; it was not measured. One
arithmetic for both forms avoids it.

## 7. Cost per decoded token

Weights read by this part for one token (BF16 as shipped):

| Weights | Count | Bytes each | Bytes |
| --- | --- | --- | --- |
| embedding row | 1 | 4,096 | 4,096 |
| `hc_norm.weight`, layers | 80 | 16,384 | 1,310,720 |
| `input_mix_weight_down.weight`, layers | 80 | 4,194,304 | 335,544,320 |
| `input_mix_weight_up.weight`, layers | 80 | 4,194,304 | 335,544,320 |
| `block_inject_weight.weight`, layers | 80 | 65,536 | 5,242,880 |
| final mixer (norm, down, up) | 1 | 8,404,992 | 8,404,992 |
| **hyper-connections in total** | | | **686,047,232 (0.639 GiB)** |
| `lm_head.weight` (spec 07) | 1 | 1,017,118,720 | 1,017,118,720 (0.947 GiB) |
| this part in total | | | 1,703,170,048 (1.586 GiB) |

The hyper-connections are 13.2% of the 4.84 GiB one token reads as shipped; at the measured 272 GB/s they cost
2.5 ms per pass over the weights, the head 3.7 ms. In a window the weights are read once for all W rows.

Which products are cheap:

| Product | Size | Multiply-adds | Bytes | Low rank? | Cheap? |
| --- | --- | --- | --- | --- | --- |
| `W_down @ xn` | 256 x 8192 | 2,097,152 | 4,194,304 | first half of a rank-256 map 8192 -> 8192 | No: a dense product over 4 MiB |
| `W_up @ lo` | 8192 x 256 | 2,097,152 | 4,194,304 | second half of it | No: 4 MiB |
| `W_inj @ xn` | 4 x 8192 | 32,768 | 65,536 | 4 rows | Yes |
| norm gain | 8192 | 8,192 | 16,384 | elementwise | Yes |
| mean over streams | - | 8,192 | 0 | - | Yes |
| write | rank 1 | 8,192 | 0 | `w` (4) times `y` (2048) | Yes: no weights |
| head | 248320 x 2048 | 508,559,360 | 1,017,118,720 | full rank 2048 | No (spec 07) |

The rank-256 pair is 16 times smaller than a dense 8192 x 8192 gate matrix would be (128 MiB), but it still is
99.0% of the hyper-connection bytes (679,477,248 of 686,047,232). "Low rank" here saves multiply-adds against a dense
map; it does not make the read small. The only places to save bytes in this part are the 162 down and up matrices
(8-bit copies halve them, section 8; what that changed at three positions: 4.10) and the head.

Multiply-adds per token: down 81 x 2,097,152 = 169,869,312; up the same; inject 80 x 32,768 = 2,621,440;
hyper-connections in total 342,360,064 (one per weight value). Elementwise work is about 1% of that: per read 8192
squares, 2 x 8192 multiplies for the norm, 8192 gate products, the mean; per write 8192 multiply-adds.
Exponentials per token: 81 x (256 + 8192) + 80 x 4 = 684,608 (silu and sigmoid). Head: 508,559,360 multiply-adds.

State bytes read and written per token: none besides the 8-byte counter. Scratch traffic: R is read 163 times (81
reads, the old value in each of the 80 writes, and twice by the PLE step of layer 1: its query norm and the add) and
written 81 times (80 writes and the PLE add), 32,768 bytes each as float32: about 5.3 MB read and 2.7 MB written per
token, all of it in cache.

Kernel count matters as much as bytes here: 81 reads and 80 writes per token. At 18 us per launch a read split into
several kernels would cost more than its bandwidth time (2.5 ms / 81 = 31 us per read); inside a CUDA graph a launch
is 0.44 to 0.75 us (AGENTS.md). Basalt's read for this model is 2 kernels for windows of up to 4 rows and 4 kernels
above; the writes are folded into the next read and cost no kernel (8.3): 162 kernels per token for this part.

## 8. Differences seen in llama.cpp, Basalt and Strata

All three compute the formulas of section 4. No disagreement with the PyTorch code was found in the read, the write,
the layer order, the PLE position or the final mixer. Basalt was also run: its next-token distributions agree with a
numpy forward of section 4 as far as its rounded weights allow (4.10). llama.cpp and Strata were only read.

The three are ONE reading of the model, not three: Basalt's and Strata's read and write say they are transcribed
from llama.cpp's `build_hc_mix` and `build_hc_combine` (B:include/basalt/models/qwen4exp/kernels/gr.hpp:3,
S:engine/include/strata/kernels/gr.hpp:3-4). Readings of the PyTorch code that do not depend on each other are this
spec, llama.cpp and SGLang (end of this section). They agree in every step.

### 8.1 Every step in the reference and in the two engines that run this model

Where the arithmetic was read. llama.cpp: the graph is L:360-458; what its ops compute is in the public ggml sources
(copies: `<ref>\web\llama.cpp-extra\ggml\ggml_src_ggml-cpu_ops.cpp` = `G:n` below,
`<ref>\web\llama.cpp-gdn-cuda\` for the CUDA norm and activations). Basalt has TWO chains for this
model, with different arithmetic:

- the window chain: decode and every verify window. All entry points (`gr_read`, `fused_gr_read`,
  `fused_gr_read_multi`, `hc_fused_read`) hand a 2048-wide read whose matrices have E4M3 copies to
  `hc_fp8_mix_read` (B:src/models/qwen4exp/kernels/gr.cu:80-93, B:src/models/qwen4exp/kernels/fused_gr.cu:68-79,
  B:src/models/qwen4exp/kernels/hc_fused.cu:2108-2117). `W:n` below = B:src/models/qwen4exp/kernels/hc_fp8_mix.cu;
- the prompt chain (B:src/models/qwen4exp/prefill/layer.cpp:52-170). `Q:n` below =
  B:src/models/qwen4exp/prefill/kernels_body.inc.

| Step | Reference (section 4) | llama.cpp | Basalt window chain | Basalt prompt chain |
| --- | --- | --- | --- | --- |
| layer kinds | linear attention except l % 4 == 3; PLE in layer 1 | the same, from the file's metadata (L:151-158) | the same | the same |
| step 1 embedding | BF16 row of `embed_tokens.weight` | row of the file's embedding tensor, float32 (L:485) | row of its 8-bit copy of the embedding (Q8_0, B:tools/convert/checkpoint.py:555-556), decoded to float32 (B:src/models/qwen4exp/decode/verify/record_inputs.cpp:99-115) | the same row |
| 4 streams | 4 copies, BF16 | 4 copies, float32 (L:500-502) | 4 copies, float32 (B:src/models/qwen4exp/decode/verify/record_inputs.cpp:101, :115) | 4 copies rounded to BF16 (Q:644-648) |
| R1 `ms` | float32 | sum in double on the CPU (G:4263-4270), float32 on the GPU | float32 (W:671-679) | float32 (Q:523-528) |
| R2 `xn` | `(R * rsqrt(ms + eps)) * (1 + w)` in float32, then rounded to BF16 | same order, float32, NOT rounded; the gain is stored as 1 + w (L:373-375, G:4284) | same order, float32 gain 1 + w; rounded to BF16 as in the reference (W:122-130, W:682) | same order, NOT rounded (Q:543) |
| R3 `z` | BF16 `W_down` times BF16 `xn`; result BF16; then / 4 | the model file's weight type times float32 `xn`; / 4 after the product (L:386, L:391) | E4M3 codes of `W_down` (one BF16 scale per row) times E4M3 codes of the BF16 `xn` with one scale (`max / 448`) per 512 consecutive values, 16 per token; float32 sum per segment, times segment scale, row scale and 0.25 (W:707-716, W:740, W:756, W:813-818) | the same with ONE scale for the token's 8192 values (Q:438, Q:575) |
| R4 `lo` | BF16 | float32 | float32; then E4M3 codes with one scale per token for the up product (W:563-573) | the same (Q:415-424) |
| R5 `a`, `g` | BF16, BF16 | float32 | E4M3 `W_up` times E4M3 `lo`; `g = sigmoid(sum * lo scale * row scale)`, float32 (W:606, W:212) | the same (Q:386-387) |
| R6 `mixed` | four products BF16, mean BF16 | float32. Layers: one fused op (L:398-403); final mixer: single products, added from stream 0, then times 1/4 (L:404-418) | `g` times the BF16 `xn`, four adds from stream 0, times 0.25; float32 (W:212, W:233-241) | `g` times the float32 `xn`, / 4; the blocks get BF16 and FP16 images of it (Q:388-397) |
| R7 `u`, `w` | BF16 dot, / 4, BF16 sigmoid, times 2 | float32; / 4 right after the dot (L:386, L:423), `2 * sigmoid` inside the write (L:439-440) | BF16 `W_inj` times the BF16 `xn`, float32 sum, kept RAW (undivided) (W:688-700, W:719-725); `2 * sigmoid(raw * 0.25)` where the write happens (W:67) | BF16 `W_inj` times the float32 `xn`, raw (Q:551) |
| W1, W2 | product BF16, sum BF16: two roundings | float32, one fused op (L:443-446) | `R = fma(y, w, R)` in float32, one rounding, done inside the NEXT read (W:109-111) | `R = bf16(fma(bf16(y), w, R))`: BF16 stream, one rounding, inside the next read or alone (Q:490, Q:516, Q:642) |
| L1 PLE add | BF16 add into R before layer 1's attention read | float32 add; the tap for the drafter is taken before it (L:508-516) | float32 add into the materialised R (B:src/models/qwen4exp/decode/layer.cpp:1511-1525) | add into its BF16 R (call not traced) |
| step 6 final mixer | a read without injection on all T rows | the same on the rows that have an output (L:570-579) | the same read; it also applies layer 39's MoE write (B:src/models/qwen4exp/decode/verify/record_head.cpp:48-57) | the same on the last row |
| step 7 head | BF16 product, no bias | the file's head tensor, no bias (L:585) | its Q8_0 copy of the head (spec 07) | the same |
| step 3 | float32 angle; cos, sin rounded to BF16 | float32 angle `pos * powf(theta_scale, j)`, `theta_scale = powf(1e7, -2/64)`; cos, sin float32 (`ggml_src_ggml-cuda_rope.cu`:36-37, :294, :497 in `llama.cpp-extra\ggml`) | float32 angle `float(pos) * powf(theta_scale, j)` with float32 cos and sin inside the kernels, fast math in decode (B:src/models/qwen4exp/kernels/native_rope.cu:45-67). A table from float64 angles is still built on the host (rope.cu:48-58), but 0.7.1 does not read it: the function that hands it to the kernels returns an empty table (native_rope.cu:97-98), and the kernels that index a table have no caller. Corrected, added by the critic: this cell said the float64 table was used; spec 03, section 8.2, has the evidence | the float64-built table only when an environment switch asks for it, otherwise the float32 angle in the kernel (S:engine/src/kernels/cuda/native_rope.cu:173-177; added by the critic) |
| sigmoid, silu | (4.8) | `1 / (1 + expf(-x))`, `x / (1 + expf(-x))` (`ggml_src_ggml-cuda_unary.cu`:48-50, `ggml_src_ggml-cuda_unary.cuh`:98-100): the safe forms of 4.8 | helpers of its FP8 library, not read | `x / (1 + __expf(-x))` (Q:415) |

What kind of difference each one is:

- **None is an error of this spec's formulas.** Order of the norm's two multiplications, eps inside the rsqrt, the
  division by 4 before the silu and before the sigmoid, the mean, the write onto the raw streams: identical in all
  four columns.
- **float32 instead of the reference's BF16 results (llama.cpp everywhere; Basalt in parts): legitimate.** The
  reference's own rounding moves `mixed` by 0.2% per read (4.8); dropping it is not a loss.
- **Basalt keeps the reference's rounding of `xn` in the window chain and drops it in the prompt chain; it rounds R
  in the prompt chain and not in the window chain.** Neither chain is the reference dtype. Consequence: the SAME
  token gives different bits in the two chains, so block state made by the prompt path differs from state made by
  windows for the same text (section 6). A quirk of the engine, not something to copy: one arithmetic for both
  forms is simpler and makes the two interchangeable.
- **E4M3 codes of the activations `xn` and `lo` (Basalt, both chains): an optimisation that changes values**, on top
  of the E4M3 weights, so that both big products run on the FP8 tensor-core instruction. E4M3 has 3 mantissa bits:
  each coded value is off by up to 6%, about 2.5% RMS. The scale only decides which values fall into the format's
  subnormal range, where fewer than 3 bits are left: values below 1/28,672 of the largest of the group (one
  group = the token's 8192 values in the prompt chain, 512 values in the window chain; the largest `xn` seen
  here was 146). Measured cost below.
- **Injection value kept raw, gate formed at the write (Basalt), merged `[down ; inject]` matrix (llama.cpp),
  write folded into the next read (Basalt): equivalent.** They move a multiplication by 1/4 and a sigmoid; no
  value changes beyond one rounding.
- **Angles (step 3): three different arithmetics.** With exact cos and sin only position differences reach the
  scores. The reference rounds cos and sin to BF16: each is off by up to 0.00195 and `cos^2 + sin^2` differs from 1
  by up to 0.0055 (measured for positions up to 1,048,575), so its rotation is not exactly a rotation. Its float32
  angle is off from the exact product by up to 0.00014 rad below position 4,096 and 0.018 rad near position
  600,000; llama.cpp also has a float32 angle (from another float32 expression, so not bit-equal to the
  reference's), and so does Basalt 0.7.1 (a third float32 expression; added by the critic: this line said Basalt
  used float64 angles, see the corrected row of step 3 above). An engine with float32 or float64 cos and
  sin therefore differs from the reference by up to 0.2% of a rotated value. Legitimate; which form the model was
  trained with is not known (spec 03).

Measured: one read in each arithmetic against the exact read (float64, exact weights), relative RMS error of
`mixed`, median / largest over the tokens (`one_read.py` in `<ref>\scratch\01-forward-cross\`;
numpy forms of the columns above, written from the code read, not Basalt's kernels themselves):

| Arithmetic | Layer 0 attention read, 10 token ids | Final mixer, prompt A (5 tokens) | Final mixer, prompt B (29) | Final mixer, prompt C (29) |
| --- | --- | --- | --- | --- |
| reference dtypes (4.8) | 0.23% / 0.27% | 0.22% / 0.28% | 0.24% / 0.28% | 0.24% / 0.29% |
| E4M3 `W_down`, `W_up`; activations unrounded (the variant of 4.10) | 0.76% / 1.03% | 0.18% / 0.20% | 0.75% / 1.49% | 0.81% / 1.49% |
| Basalt window chain | 0.86% / 1.22% | 0.28% / 0.32% | 0.91% / 2.01% | 1.02% / 2.01% |
| Basalt prompt chain | 0.93% / 1.50% | 0.32% / 0.34% | 0.93% / 2.42% | 1.09% / 2.42% |

The final-mixer columns use the streams after layer 39 of the exact runs of 4.10. So Basalt's real chains are 1.1 to
1.8 times as far from the exact read as E4M3 weights alone and 1.3 to 4.5 times as far as the reference's own
rounding (about 4 times everywhere but in prompt A's final mixer).
Over the whole model: 4.10, the table "This part computed as".

### 8.2 llama.cpp (`L:`)

| What | Kind |
| --- | --- |
| Gains are stored as 1 + w by the converter and loaded as [n_embd, hc] (L:188-190, L:373-375). In which type the file holds them was not read (the converter is not in the reference folder) | Optimisation (no add at run time). Only exact as float32: 1 + w needs up to 24 significant bits, BF16 has 8 (4.8) |
| Optional merged `[down ; inject]` matrix of 260 rows: one product, one scale by 1/4, then split (L:381-389). Valid because both use `xn` and both are divided by 4 | Optimisation worth knowing |
| Gate product and mean over streams as one fused op (L:398-403); the write as one fused op (L:443-446) | Optimisation |
| The final mixer does not use the fused gate op (`il = -1`, L:398, L:577-579): same values up to the order of float32 roundings | Quirk without effect |
| On the last layer the rows without output are dropped right after the attention block (L:535-543), or before the final mixer (L:570-574) | Optimisation; valid because everything after is per token |
| A user's control vector may be added to R after each layer (L:561) | Not part of the model |
| If the model file has no head tensor the token embedding is used as head (L:194-197) | Possible misreading for this model: head and embedding differ (section 3) |
| Only one PLE layer is accepted (L:90-97) | Restriction; the checkpoint has one |
| Earlier token ids for the PLE context are read from the attention cache's cells (L:1346), not kept in a buffer of their own | Design choice: removing a position removes its id (section 6) |
| What a matrix product does to the activations depends on the weight type, the backend and the batch size. BF16 matrix: float32 activations in the CUDA vector kernel for few rows; activations rounded to BF16 on the CPU (its BF16 dot product takes BF16 on both sides) and in the cuBLAS path when the GPU has fast BF16. Quantised file (the Q6_K llama.cpp runs on this machine): the CPU codes the activations in 8 bits. Read in the public ggml of 2026-12-07, which need not be the revision of the reference folder (copies in `<ref>\web\llama.cpp-01-cross\`: `ggml-cpu.c`:336-339, :404-407, :1418-1428; `ggml-cuda.cu`:1895-1905, :2134-2160, :2255-2259). Basalt's and Strata's headers say the same of llama.cpp (B:include/basalt/models/qwen4exp/kernels/gr.hpp:14-16, S:engine/include/strata/kernels/gr.hpp:16-19) | Quirk: a token's bits depend on the batch it is in, so drafted text need not equal undrafted text bit for bit. The window form of this spec must not allow that (section 6) |
| Rejected draft rows: one committed recurrent state per sequence plus the block inputs of a short last batch; the next batch replays the kept rows first (`delta-net-base.cpp`:127-135 next to L) | Design worth knowing (section 6) |
| DFlash: exports "the layer's input" as the plain mean of the four raw streams, before the PLE term and before the read (L:344-356, L:508-512), for layer index = `target_layer_ids[k]` (`common\speculative.cpp`:1118-1119). Added by the critic: the ids it reads there are the file's, and llama.cpp's converter stores the configured ids plus one, so for this drafter the layers are 20, 24, 28, 32, 36: the same border as Basalt, another vector (spec 08, section 8, llama.cpp; spec 13, I2) | Disagrees with Basalt in the vector, not in the layer: section 9, question 1 |
| The MTP head takes the 8192-wide R after layer 39, before the final mixer (L:565-568) | Extra output |

### 8.3 Basalt (`B:`, paths under `include/basalt/models/qwen4exp/` and `src/models/qwen4exp/`)

| What | Kind |
| --- | --- |
| For this model the down and up matrices exist only as 8-bit copies: E4M3 codes with one BF16 scale per row (`hc_fp8`, converter: B:tools/convert/checkpoint.py:988-1011), used by every path. The activations of both products are coded in E4M3 as well: window chain one scale per 512 values of `xn`, prompt chain one per token; `lo` one per token (8.1). `W_inj` stays BF16, the gains are float32 1 + w (B:docs/precision/qwen4-35b-a3b.md:19, B:include/.../kernels/hc_fp8_mix.hpp:1-7) | Optimisation that changes values: halves this part's bytes (0.64 -> 0.32 GiB per pass). Basalt's published loss is for its whole pack (KLD 0.0721, top-1 93.71% against BF16, docs/precision:61); for this part alone: 8.1 and 4.10 |
| The read that runs here is 2 kernels for up to 4 rows and 4 kernels for more, up to 512 rows per call, the up product in tiles of 16 rows (tokens); every row's bits are the same in any window (B:src/.../kernels/hc_fp8_mix.cu:9-16, :47, :813-818, :960-963; B:include/.../kernels/hc_fp8_mix.hpp:20) | Optimisation worth knowing (window form) |
| The previous write is folded into the read: the read computes `R + w * y` on the fly and stores it, so the MoE write of layer l happens inside layer l+1's attention read and the last one inside the final mixer's read (B:src/.../decode/verify/record_head.cpp:51). In a 1-row window the weighted sum of the 8 expert outputs is formed there too (hc_fp8_mix.cu:71-97). Layer 0's attention read folds nothing (B:src/.../decode/verify/record_layer.cpp:67, B:src/.../decode/layer.cpp:1510); the write before the PLE step of layer 1 is done on its own (layer.cpp:1511-1516) | Optimisation worth knowing; the rule it needs is in section 5 |
| `gr_read` / `gr_write` on BF16 matrices with float32 activations, six kernels per read and one per write (B:include/.../kernels/gr.hpp:58-83); the same in two kernels (fused_gr.hpp:1-12); a multi-token form for up to 8 rows, 64 on int8 copies (fused_gr.hpp:47-59); a whole window's read as ONE persistent kernel with work items handed on through counters and an L2 prefetch of the next read's weights (hc_fused.hpp:1-29) | These exist in Basalt but do NOT run for this model's pack: they serve the 2560-wide sister model and packs without `hc_fp8`. Ideas, not measurements for this model |
| Prompt path: R as BF16 rows, rounded once per write; `xn` float32; one E4M3 scale per token (B:include/.../prefill/kernels.hpp:46-48, 61-66, 86-88; B:src/models/qwen4exp/prefill/state.hpp:41-43). Window path: float32 R; BF16 `xn`; 16 scales per token | Two arithmetics in one engine (8.1): the same token gives different bits as prompt and as window row |
| Rotary position = cell index + an offset per slot, used for slots that hold an image; 0 for text (B:src/.../decode/verify/execution.cpp:43) | Not part of the text model |
| A control vector may be added to R after a layer's MoE write; that layer's write is then not folded (B:src/.../decode/layer.cpp:1643-1653) | Not part of the model |
| DFlash taps: for target layer t the `mixed` rows of layer t+1's attention read (B:src/.../decode/verify/record_layer.cpp:240-245, B:include/.../decode/dflash2.hpp:4, 50) | Disagrees with llama.cpp: section 9, question 1 |
| Converter names: `attn_hyper_connection.*` -> `hc_attn_{inject,norm,down,up}.weight`, `mlp_hyper_connection.*` -> `hc_ffn_*`, final mixer -> `output_hc_{norm,down,up}.weight`, head -> `output.weight`, embedding -> `token_embd.weight` (B:tools/convert/checkpoint.py:504-575) | Helps reading its code |

### 8.4 Strata (`S:`)

The same family of code, built for another model size: 2560 wide, rank 320. Its constants do not apply.

| What | Kind |
| --- | --- |
| Default "historical BF16-rounded" activations: `xn` is rounded to BF16 before the down and inject products and `lo` before the up product, while the gate product uses the unrounded `xn`; float32 activations are opt-in (S:engine/include/strata/kernels/gr.hpp:16) | Neither form is the reference bit for bit (the reference also rounds g, the products, `mixed` and R). Possible misreading if taken as "the reference contract" |
| One warp per output row, one block per stream for the norm; the earlier single-block read cost 2.67 ms per call (gr.hpp:102-109) | Optimisation worth knowing: a read must be spread over the SMs |
| Per decode window its hyper-connections (0.67 GB) take 4.0 ms against a 1.0 ms bandwidth bound (S:docs/QUANTS.md:109) | Measurement worth knowing: small kernels run far from the bound |
| Up projection and mix in one kernel: decode +5.4% on a GB10 (S:docs/DGX_SPARK_LINUX.md:115) | Optimisation |
| 8-bit hyper-connection weights: 13.29 -> 7.15 MB per read, decode +8.4%, answers not bit-identical (S:docs/STRIX_HALO.md:122) | Optimisation that changes values |

Also seen (SGLang, public, `<ref>\web\sglang\python\sglang\srt\models\qwen4_exp.py`): the same
structure (streams = four concatenated copies :1854-1861; PLE added before the attention read :1863-1875; the last
read ends the stack with no norm after it :1653-1664), and one more optimisation: a write and the norm of the next
read computed together, so the next read starts from a ready `xn` (:1877-1903).

## 9. Open questions

1. Which hidden state does the DFlash 2 drafter read for `target_layer_ids` [19, 23, 27, 31, 35]? llama.cpp exports
   the plain mean of the four raw streams at the input of layer t (L:344-356, L:508-512). Basalt uses the `mixed`
   output of the attention read of layer t+1 and says that is what the drafter was trained on. SGLang's Qwen3.5 text
   wrapper flags layer t+1 and captures the residual its attention read returns (the raw 8192-wide streams here);
   where it narrows them to 2048 was not traced. The reference model's own recorder of hidden states is hooked to
   the decoder layer (M:1582-1586), so what it records per layer is the layer's output: the raw 8192-wide R; how the
   recorder numbers the layers was not read. Settled by: spec 08 from the drafter's training and serving code, or
   by measuring draft acceptance for each variant. This part must be able to export all three candidates.
   **Settled, added by the critic.** Spec 08 decided it (its section 4.2, step C0, and its cross-check): the tap for
   id t is the `mixed` vector [2048] that the attention read of layer t + 1 returns (4.4 of this file), so for this
   drafter the reads of layers 20, 24, 28, 32 and 36. Measured there in numpy on real taps: 5.26 drafts kept per
   block of 7 on code with `mixed` against 4.08 with the plain mean of the four raw streams at the same border
   (prose: 1.24 against 0.85). llama.cpp's layer is also t + 1, because its converter stores the ids plus one; it
   differs from Basalt in the vector only. What stays open is the comparison with the drafter's own training
   code, which is not public (spec 08, section 9). An engine needs to export `mixed` of those five reads; the two
   other candidates are only needed for experiments.
2. No number of this spec was compared with the PyTorch model's own output: the check of 4.10 runs against the code
   and against Basalt. Settled by: the PyTorch model's logits, and `xn`, `lo`, `g`, `mixed`, `w`, R of one token, for
   the token ids of 4.10 on a machine that has PyTorch. Bit-equality cannot be expected: how BF16 products and the
   BF16 mean are summed is decided by the device library, not by the model code, and BF16 rounding alone moves
   undecided positions by 0.1 nats (4.10).
3. Residual and activation dtype of the engine: float32 (llama.cpp's float32 paths) or BF16 after each operation
   (the reference). Basalt is neither: its window chain rounds `xn` and keeps R in float32, its prompt chain rounds R
   and keeps `xn` in float32 (8.1). Float32 and the reference's rounding differ by 0.009 nats at a decided and 0.14
   nats at an undecided position (4.10); whether one of them is better on average is not measured. Settled by: the
   reference implementation run both ways over an evaluation set, once it runs on the GPU.
4. May the 162 down and up matrices be stored in 8 bits (0.32 GiB less per pass, 1.2 ms at 272 GB/s), and in which
   format? At three positions E4M3 rows changed the output by 0.0024, 0.0078 and 0.257 nats, the reference's own
   BF16 rounding by 0.0088, 0.0040 and 0.143, int8 rows by 0.0054, 0.560 and 0.216 (4.10). Settled by: the same
   comparison over an evaluation set. Basalt and Strata use 8-bit copies and report changed answers for their whole
   packs only.
5. How large does R get on long inputs? Single values reached 52 after 5 tokens and 200 after 29 tokens (layer 39);
   nothing longer was run. It decides whether R and the block inputs can be held in 8-bit or 16-bit formats with a
   fixed scale. Settled by: logging the largest value of R per layer in the reference implementation on prompts of
   several thousand tokens.
6. What else in Basalt differs at the outlier position of 4.10? The 0.118 nats left with E4M3 matrices alone say
   little: with this part computed as Basalt's code computes it, 0.27 nats (prompt chain) or 0.46 nats (window chain)
   are left, and the position has three candidates within 0.015 of each other. Not needed for this part; it would
   tell which of its other rounded copies costs most. Settled by: the numpy forward with Basalt's other formats one
   at a time (int8 dense rows, Q8_0 head and embedding, 4-bit n-gram table), judged over many positions, not this one.
7. Which arithmetic for the rotary angles at large positions? The reference's float32 angle is off from the exact
   product by 0.018 rad near position 600,000 and 0.035 rad near 1,048,575, and its cos and sin are BF16. llama.cpp
   has a float32 angle with float32 cos and sin, and so has Basalt 0.7.1, whose float64-built table is not read
   (8.1; corrected, added by the critic). So no engine that runs this model uses exact angles. For short contexts
   all of them agree to 0.2% of a rotated value. Settled by: spec 03, and a long-context comparison against the
   reference model on a machine that has PyTorch.
8. May the activations of the two big products be coded in E4M3, as Basalt does to run both products on 8-bit
   tensor-core instructions, and with how many scales per token (Basalt: 1 in its prompt chain, 16 in its window
   chain)? Per read it costs 1.1 to 1.8 times the error of E4M3 matrices alone (8.1); over the whole model 0.005 to
   0.009 nats at two decided positions and 0.09 to 0.27 at the undecided one (4.10). Settled by: the comparison of
   question 4 over an evaluation set. Whatever is chosen, prompt and window must use the same arithmetic (section 6).

## 10. Verification (source check)

Done by a second engineer who did not write sections 1 to 9, on 2026-12-07. CPU only, no server asked, no reference
file run. Scripts and their output: `<ref>\scratch\01-forward-verify\`.

### 10.1 What was checked and how

- **Re-derivation.** `Qwen4MoeTextRMSNorm`, `Qwen4MoeTextGatedResidual`, `Qwen4MoeTextDecoderLayer`,
  `Qwen4MoeTextRotaryEmbedding`, `Qwen4MoeTextModel` (with `reverse_embedding`), `Qwen4MoeModel.forward` and
  `compute_3d_position_ids`, `Qwen4MoeForCausalLM`, `Qwen4MoeForConditionalGeneration` (with
  `_prepare_position_ids_for_generation`) were read line by line before sections 4 to 6, and the dataflow written
  down from them alone. It agrees with 4.2 to 4.7 in every step: four copies by `repeat` (flat index c * 2048 + d),
  the per-stream norm with eps inside the rsqrt and gain 1 + weight, the division by `hc_count` inside the silu and
  inside the sigmoid, the mean (not sum) of gate times NORMALISED stream, `2 * sigmoid`, the write onto the RAW
  streams, PLE before the attention read of 0-based layer 1, no norm after the final mixer, a head without bias.
- **Citations.** Every `M:`, `C:`, `U:`, `K:`, `X:` and `L:` line range of the file was printed next to the claim
  that cites it (`cites.py`): all 66 `M:` ranges, 8 `C:`, 6 `U:`, 1 `K:`, 1 `X:` and 14 `L:` ranges hold what the text
  says; the ranges added by this check were tested the same way. The `B:` and `S:` citations of section 8 and the
  SGLang lines were opened by hand; one path was wrong (10.2).
  The base class `_prepare_position_ids_for_generation` (generation `utils.py` at 4d3c8dcf, line 930-952) does give
  0-based positions; `create_recurrent_attention_mask` returns None for no mask, for one token and for an all-ones
  mask (K:1560-1566); `slice_logits_to_keep` with an int n keeps the last n rows, 0 keeps all (X:5191-5193).
- **Names, shapes, constants.** Against `tensors-main.tsv` and `config.json` (`test_real.py`): the 323
  hyper-connection tensors with the dtypes and shapes of section 3 and 686,047,232 bytes; no `block_inject_weight` in
  the final mixer; only `embed_tokens`, `hyper_connection_mixer`, `layers` under `model.language_model`; `self_attn`
  in layers 3, 7, ..., 39, `linear_attn` in the other 30, `ple` in layer 1; head and embedding 248320 x 2048 and
  different (0 of 4000 sampled rows equal, mean cosine 0.008). `config.json` has no `hc_dim` key, and neither model
  file nor configuration file contains that name. Every sum and product of section 7 was recomputed by hand.
- **Formulas with numbers.** Two independent numpy programs: `spec_impl.py`, written from the text of 4.2 to 4.7 and
  5 only, and `ref_impl.py`, transcribed statement by statement from the PyTorch source with its [batch, sequence]
  axes (`repeat`, `unflatten`, `mean(dim=-2)`, `unsqueeze`, `flatten`, the three position rows and their
  recomposition). Both exist in two arithmetic modes: float64 without rounding, and "reference dtype" (float32 inside
  the norm, every other result rounded to BF16 once, as the dtype column of 4.4 and 4.5 says).
  - One read, one write and the final mixer at the real widths, random weights, 40 random stream sets from 1e-4 to
    1e2 in size, some with four equal streams (`test_random.py`): identical in float64, and bit for bit identical
    with BF16 rounding (0 of 491,680 values differ).
  - Real weights (`test_real.py`): the spec implementation reproduces every row of the 4.9 table for token ids 1000
    and 50000 (layer 0 attention module and final mixer), and equals the source transcription there. The measured
    values of section 3 and 4.8 were recomputed; three were off (10.2).
  - The whole stack with all 81 real modules, the layer kinds and the PLE layer taken from `config.json`, real
    embedding rows, 4096 real head rows, 7 tokens (`test_real_model.py`, 163 s). The four kinds of block are
    stand-ins (`stubs.py`) that have the real inputs, outputs and kinds of state (a recurrent state and a conv
    history, all earlier keys with the rotary angles and an absolute-position term, previous ids), not the real
    blocks. Result: logits, h and R equal to 3e-15 in float64 and bit for bit with BF16 rounding (0 of 100,352
    values differ).
- **Decode form against full-sequence form.** In the same tests the spec side runs token by token with `n_past` as
  its only state of this part (section 5) and the source side runs ONE call over the whole sequence; a third run
  feeds the source side in chunks (9 + 6 + 1 + 1 + 6 tokens at small widths, 4 + 1 + 2 at the real widths) with the
  token counter of the cache. All three agree: 1e-15 in float64, bit for bit with BF16 rounding, also for R after
  every layer (small widths, 12 layers, 23 tokens). The test notices a wrong counter: starting `n_past` at 1 changes
  the logits by 3%, PLE in layer 2 instead of 1 by 48%. This confirms the wiring of this part and its counter, not
  the decode forms of the blocks (their specs).
- **Section 4.10 from its stored arrays** (`stored410.py`, `c3.py`; the writer's logits and logs in
  `scratch\01-forward\`): " Paris" 0.407, " known" 0.080, " ______" 0.065; the five misreadings 7.86, 1.15, 1.75,
  9.55, 9.28 nats; BF16 rounding 0.0088 / 0.0040 / 0.143, E4M3 rows 0.0024 / 0.0078 / 0.257, int8 rows 0.0054 /
  0.560 / 0.216; p(`**`) 0.161, 0.229, 0.355, 0.4125; largest R 52 and 200, smallest injection weights 1.4e-19 and
  2.0e-26; the 29-token and the 34-token run agree to 2e-15 on their common tokens. All as printed.
- **Other engines.** llama.cpp's `build_hc_mix`, `build_hc_combine` and its layer loop (L:358-600) were read in full:
  the same formulas, the PLE term before the attention read, `layer_inp` taken before the PLE term, the final mixer
  as the only output norm. Basalt's `gr.hpp` and `fused_gr.hpp` state the same read and write.

### 10.2 Changes made, with the evidence

No formula, shape, axis order, constant or step order of sections 4 to 6 had to be changed. Changed:

1. Section 1 said the 80 writes are the model's only residual adds. The PLE term of layer 1 is an 81st addition into
   the streams (M:1550-1553). Reworded.
2. Section 3, `W_down` / `W_up` std ranges (0.04 to 0.09, 0.08 to 0.13) were too narrow. Over all 81 modules:
   0.043 to 0.100 and 0.068 to 0.156; `W_inj` 0.017 to 0.072. Largest magnitudes were right (5.47, 7.91, 1.83).
   Added the count of negative gains (3,023 of 663,552).
3. Section 3, embedding row sizes came from 4000 sampled rows (min 0.00035, max 0.0182). Over all 248,320 rows the
   smallest RMS is 1.8e-6 and the largest 0.0199; 108 rows have a mean square below eps. Replaced, with what eps
   does to those rows.
4. Section 4.9, the "ranges" were extremes of 300 and 2000 random ids and were given as ranges: `u` "extremes -54
   and +34" is -69.9 and +47.3 over the vocabulary, `lo` "up to about 25" is 79, `xn` RMS "1.04 to 1.51" and `mixed`
   RMS "0.77 to 1.19" are far narrower than the extremes (0.004 to 2.25 and 0.002 to 1.39), stream 3's `u`
   "(-3.6 to 0.8)" had no stated meaning (5% to 95% is -2.55 to -1.32, extremes -4.2 and +1.8), 96.2% / 3.7% are
   96.8% / 3.2%. Replaced by the numbers over all 248,320 ids (`vocab_ranges.py`), which is possible because the
   layer 0 attention read depends on the token id alone.
5. Section 4.8, the sigmoid note used the sample extremes of `u` only. Now it gives the vocabulary-wide ranges of all
   three exponential arguments (`z` -107 to +79, `a` -297 to +133, `u` -70 to +47) and names the float32 overflow
   point (88.7), since `z` and `a` pass it or come close and the silu was not mentioned.
6. Section 4.8, "largest single difference ... on values of size 1 to 3": the largest BF16 rounding differences sit
   on values of size 4 to 8 (`bfnoise.py`: 0.0167 at 4.14, 0.0337 at 8.16, 0.0237 at 4.46). The relative RMS numbers
   (2.0e-3 to 2.3e-3) were right.
7. Section 4.8, "R reached 200: far inside the range of a 16-bit float" is true for the range only. Added that BF16
   has a step of 1 between 128 and 256 (8 significant bits), which matters for the dtype question of section 9.
8. Section 4.3, the border table listed `pos` as an input of `self_attn`. The reference does not pass positions
   there: it passes `(cos, sin)` and the `"indexed_attention"` mask, which without padding is a row of consecutive
   integers ending at `n_past + T` (M:1671, K:1658-1712). Stated in L3 and in the table; the pseudo-code's `pos`
   argument is the same information for T = 1. Also said that the linear block's `conv_mask` is None without padding.
9. Section 2: `max_position_embeddings` was called "largest position"; the code only stores it (M:1044-1045) and the
   default rope type checks nothing. `dtype` was called the dtype of "all tensors"; narrowed to this part, since the
   experts and the n-gram table of this checkpoint are not BF16. `use_cache`: the link from the config value to the
   argument goes through a decorator that was not read; said so.
10. Section 6, "W up to 16" had no source. Replaced by what is known: nothing in this part limits W; the drafter's
    `block_size` is 8; Basalt's multi-token read takes 8 rows (64 on 8-bit copies).
11. Section 7, scratch traffic: R is read 163 times per token, not 81 (the writes and the PLE step read it too):
    5.3 MB read, 2.7 MB written. No effect on the weight-byte counts, which were all correct.
12. Section 8, Basalt prompt path: `state.hpp` is under `src\models\qwen4exp\prefill\`, not `include\`; line numbers
    added for both files.
13. Section 9, question 1: added what the reference model itself records as a layer's hidden state (the 8192-wide
    layer output, M:1582-1586).

### 10.3 What could not be verified

- Equality with the PyTorch model's output, and with it how PyTorch sums BF16 matrix products and the BF16 mean: no
  PyTorch here (section 9, question 2). Both numpy programs round each such result once; they agree with each other,
  which says nothing about PyTorch's inner summation.
- The comparison with the running Basalt server in 4.10 (the KL column against Basalt) was not repeated: this check
  used no GPU and asked no server. Only the numbers that follow from the stored numpy arrays were recomputed.
  `forward_all.py` itself was read but not run again; its block models belong to specs 02 to 06.
- The value ranges of `z`, `a` and `u` in any module other than layer 0's attention read: they depend on the context
  and were seen on prompts of 5 to 34 tokens only (4.10).
- `merge_with_config_defaults` and the output recorder (`capture_outputs`) were not available and not read.
- The claims of section 8 about speed (Strata's and Basalt's measurements) are quoted from their documents and were
  only checked to be quoted correctly.
- Padding, images and video are outside this part and were not tested.

## 11. Verification (cross-implementation)

Done by a third engineer on 2026-12-07, who wrote none of sections 1 to 10. The lens: not the PyTorch code again,
but the code of the engines that run this model, step by step against section 4, with the PyTorch code as judge.
CPU only; no reference file was run, no server was asked, no GPU used. Scripts, their output and a copy of this file
as it was before (`01-forward.before-cross.md`): `<ref>\scratch\01-forward-cross\`.

### 11.1 What was compared

- **llama.cpp**: `build_hc_mix`, `build_hc_combine`, the graph constructor with the layer loop, the tensor loading
  and the PLE id context (L:29, L:151-158, L:188-197, L:360-458, L:460-585, L:1318-1387), the rollback of the
  recurrent state (`delta-net-base.cpp`:127-135), and what the ggml operations compute: RMS norm, sigmoid, silu and
  the rotary angles on CPU and CUDA (copies of the public sources in `<ref>\web\llama.cpp-extra\`
  and `...\llama.cpp-gdn-cuda\`), and how a matrix product treats its activations (`...\llama.cpp-01-cross\`).
- **Basalt**: which read runs for this model (the dispatch in `gr.cu`, `fused_gr.cu`, `hc_fused.cu`); all of the
  window chain `hc_fp8_mix.cu`; the prompt chain (`prefill/layer.cpp`, `prefill/kernels_body.inc`); the callers
  (`decode/layer.cpp`:1408-1430 and :1491-1660, `decode/verify/record_inputs.cpp`, `record_layer.cpp`,
  `record_head.cpp`, `execution.cpp`); the rotary table (`rope.cu`); the converter's rounding of the 8-bit copies
  (`tools/convert/checkpoint.py`:988-1011) and its tensor names.
- **Strata**: `engine/include/strata/kernels/gr.hpp` only (it is built for another model size).
- **The reference's cache**, for the rollback: every place where the model's forward writes to it (M:220, M:224,
  M:639, M:877, M:955, M:1354, M:1455) and the `crop` of the linear and of the indexed-attention cache entries
  (U:378-381, U:409-445, U:1359-1405).

Result per step: 8.1. Every step of section 4 has the same formula, shape, scale factor, epsilon and order in
llama.cpp and in both of Basalt's chains. The differences are number formats and where an operation is placed.
Sections 4.2 to 4.7 (the formulas) were not changed.

### 11.2 What was changed, with the evidence

1. **Section 8 described a Basalt arithmetic that does not run for this model.** The row "float32 R and activations
   in decode, BF16 weights" is Basalt's generic read. For a 2048-wide read whose matrices have E4M3 copies, every
   entry point hands over to `hc_fp8_mix_read` (B:src/models/qwen4exp/kernels/gr.cu:80-93,
   B:src/models/qwen4exp/kernels/fused_gr.cu:68-79, B:src/models/qwen4exp/kernels/hc_fused.cu:2108-2117). That chain
   rounds `xn` to BF16 and codes `xn` and `lo` in E4M3. Replaced by the step table of 8.1.
2. **The two-kernel read, the 8-row / 64-row read and the one-kernel window read were listed as what Basalt does.**
   They do not run for this model. What runs: 2 kernels for up to 4 rows, 4 above, up to 512 rows per call
   (hc_fp8_mix.cu:5-16, :47, :960-963). Section 8.3, section 6 (the "8 rows, 64" sentence) and section 7.
3. **"Activations are rounded to E4M3 per token" was half of it.** The prompt chain uses one scale for a token's
   8192 values of `xn`, the window chain one per 512 values (hc_fp8_mix.cu:707-716, :813-815;
   kernels_body.inc:575). Added to 8.1 and 8.3.
4. **"The prompt path follows the reference dtype, decode does not" was wrong.** The prompt chain rounds R once per
   write (the reference: twice) and does not round `xn`; the window chain rounds `xn` and not R
   (kernels_body.inc:516, :543; hc_fp8_mix.cu:109-111, :122-130). Neither is the reference dtype, and the same token
   gets different bits in the two. 8.1, 8.3, section 6 (last paragraph), question 3.
5. **The three engines were presented as three confirmations of the formulas.** Basalt's and Strata's read and write
   are transcribed from llama.cpp (their headers say so): one reading. Said in section 8; the independent readings
   are this spec, llama.cpp and SGLang.
6. **Rollback (section 6) was incomplete in detail.** Added: the indexer's entries derived from groups of tokens (a
   rejected row can complete a group; the open group's raw rows must come back: U:378-381, U:409-445); exported tap
   rows and a drafter context built from rows k..W-1 (B:include/basalt/models/qwen4exp/decode/dflash2.hpp:99-103);
   the argument why the list is complete (every cache write of the reference's forward); and that both running
   engines commit late instead of undoing, with the two conditions that needs.
7. **Hidden state (section 5).** None was found beyond `n_past`, in either engine. Added the rule that makes this
   true in an engine that folds each write into the next read: Basalt's R, last block output and last injection
   values are buffers that still hold the previous token's values; the first read of a token must not apply them
   (B:src/models/qwen4exp/decode/layer.cpp:1510, B:src/models/qwen4exp/decode/verify/record_layer.cpp:67) and the
   last write must be applied before the token ends (record_head.cpp:51). Also added: values the engines add from
   outside the model (control vector, rotary offset of image slots) and where the PLE's earlier ids live.
8. **Step 3 said only position differences reach the scores.** Exact for exact cos and sin. The reference's BF16
   cos and sin and its float32 angle depend on the absolute position (numbers in step 3 and 8.1); llama.cpp and
   Basalt each compute the angles in a third and fourth way. Reworded; a question for spec 03 added (question 7).
9. **4.8** gained the size of the reference's rounding in the injection weights (the largest relative rounding
   effect of this part: up to 1.7% of a weight above 0.01) and the warning that the gain 1 + w does not fit 16 bits.
10. **4.10** gained the forward with this part computed as Basalt computes it (both chains), and question 6 its
    answer so far. **Section 9**: question 3 reworded (item 4), questions 7 and 8 added.

Not changed although looked at: section 10.2, item 10 ("Basalt's multi-token read takes 8 rows") is the earlier
check's statement and is superseded by item 2 here.

### 11.3 Numbers computed (numpy, CPU)

- One read in five arithmetics against the exact read, layer 0 and the final mixer on the streams of the exact
  runs: table in 8.1 (`hcx.py`, `one_read.py`).
- The whole forward of 4.10 with this part in Basalt's window chain and in its prompt chain, prompts A, B and C
  (`forward_cross.py`, `cmp.py`): table in 4.10. The blocks are the float64 forms of 4.10, unchanged. KL from the
  exact run: window chain 0.0056 / 0.0086 / 0.094, prompt chain 0.0048 / 0.0080 / 0.265 nats at A / B / C; the two
  chains against each other 0.0024 / 0.016 to 0.030 / 0.22 to 0.26 (both directions).
- Rounding of the injection weights and of the gains: 4.8 (`inj_noise.py`, `gain_exact.py`).
- Rotary angles: float32 against float64 angle and BF16 against exact cos and sin for positions up to 1,048,575
  (`rope_noise.py`): step 3 and 8.1.

### 11.4 What remains uncertain

- The numpy forms of Basalt's two chains were written from reading its code and were not compared with its kernels'
  output (that needs the GPU). They assume that CUDA's float-to-E4M3 conversion, which the kernels call
  (hc_fp8_mix.cu:716), rounds to nearest with ties to even; they sum in float64, not in the kernels' float32 order;
  the sigmoid and silu of Basalt's FP8 library were not read. With them no row of the 4.10 table reproduces Basalt at
  position C (0.27 nats at best), so either the forms miss something or Basalt's other rounded copies decide that
  position: not settled. The window chain's numbers are whole-sequence passes in that arithmetic; which chain
  Basalt used for the 29-token prompts was not determined.
- That a conversation continued from kept state and the same conversation sent afresh give different bits in
  Basalt follows from its two chains; it was not measured.
- ggml's treatment of activations was read in the public master of 2026-12-07, not in the revision the reference
  folder's llama.cpp belongs to; in which type llama.cpp's converter stores the gains 1 + w was not read.
- Three positions (A, B, C) are not a statistic. Whether E4M3 activations are acceptable needs an evaluation set
  (question 8).
- Everything section 10.3 lists is still open: no PyTorch here, so no number was compared with the reference model.
