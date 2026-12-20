# 08 - DFlash 2 draft model and speculative decoding

Scope: the drafter checkpoint `<models>\RadixArk-Qwen4-35B-A3B-Dflash2` (class
`DFlash2DraftModel`): its forward pass, the state it keeps per token, and the draft / verify loop around the target.
The target's layers, head and sampler are specs 01-07; this file only says what it needs from them.

How sources are cited:

| Tag | File |
| --- | --- |
| `G:dflash:n` | SGLang, the PyTorch serving code. `config.json` names its commit (`specforge_artifact.sglang_commit` = c19e9c7d19a873498c4fee1d789596c1a2b6e6f0); public copy of sgl-project/sglang at that commit in `<ref>\web\sglang\python\sglang\`. `G:dflash` = `srt\models\dflash.py`. **Ground truth for this part.** |
| `G:worker:n` | `srt\speculative\dflash_worker_v2.py` (the draft / verify loop) |
| `G:kern:n` | `kernels\ops\speculative\dflash.py` (greedy accept, selector walk, fused convolution) |
| `G:reject:n` | `kernels\ops\speculative\reject_sampling.py` (verification when sampling) |
| `G:norm:n`, `G:rope:n`, `G:ropeu:n`, `G:act:n`, `G:mutil:n`, `G:dutil:n`, `G:ring:n`, `G:ddraft:n` | `srt\layers\layernorm.py`, `srt\layers\rotary_embedding\base.py`, `...\rotary_embedding\utils.py`, `srt\layers\activation.py`, `srt\models\utils.py`, `srt\speculative\dflash_utils.py`, `srt\speculative\dflash_draft_ring.py`, `srt\speculative\dspark_components\dspark_draft.py` |
| `F:path:n` | SpecForge, the training code (public sgl-project/SpecForge at 9d585d67, the commit the model card names), under `<ref>\web\specforge\specforge\` |
| `M:n` | `<ref>\transformers\qwen4_moe\modeling_qwen4_moe.py` (the target) |
| `L/path:n` | under `<ref>\llama.cpp\` |
| `W/path:n` | under `<ref>\web\` (public llama.cpp master files fetched 2026-12-07) |
| `B/path:n` | under `<basalt>-0.7.1\` |
| `S/path:n` | under `<dev>\Strata\` |

What was checked on the real checkpoint (numpy on CPU, scripts in `<ref>\scratch\08-dflash2\`):
every tensor name, dtype, shape and offset; the index layout of `base_kernel` and `kernel_projection` (3.2); that
the norm weights are plain multipliers; the mask token's embedding row; the zero rows of the successor codebook;
value ranges of every stage; all byte and multiply-add counts of section 7; test vectors (4.11).

What was NOT checked, and limits the trust in this file:

1. **The tap definition (4.2 step C0) is not in any public PyTorch source.** The SGLang build that captures the
   Qwen4 taps is a fork the model card names (`radixark/sglang-day0-qwen4` at e5465283); it is not public. The
   public commit passes a capture list into the flagged Qwen4 layers, but the layer never fills it. C0 follows
   Basalt, which measured its choice against the other one; llama.cpp chose differently (section 8, section 9 question 1).
   Added by the cross-implementation pass: both readings were then run here on real taps (a numpy forward of the
   target over two recorded replies, the drafter of this file in numpy, CPU only). C0's reading keeps more drafts on
   both replies (5.26 against 4.08 of 7 per block on code, 1.24 against 0.85 on prose; note in 4.2). C0 stays; the
   fork's source is still not public.
2. **No number in this file was compared with a PyTorch run.** There is no PyTorch on this machine and no target
   reference yet that could produce real taps. Sections 4.2-4.8 are the SGLang code read line by line and cross-read
   against the training code, llama.cpp and Basalt, which all implement the same block. The strongest support is
   indirect: Basalt's block loop (`B/src/models/qwen4exp/decode/dflash2.cpp:698-763`) has the same step order and
   the same index layout of the kernels as 4.3, and Basalt's drafts are accepted at the rates spec 11 reports on
   this machine (caution from the cross-implementation pass: Basalt's request records count the drafts of all its
   draft sources, section 8, so those rates are not a clean witness for this drafter). A forward pass of my own
   with made-up contexts (4.11) runs and gives finite values (after "Hello"
   the first row's candidates are space, newline and punctuation; the later rows are noise), which proves no
   formula right.
   Added by the verification pass: sections 4.1-4.6, 5 and 6.4 were then compared number by number with a hand
   transcription of the training code, whose parameters this checkpoint holds unchanged (3.1); see "Verification
   (source check)" at the end of this file. That check covers the formulas and index orders. It does not cover the
   taps (item 1), the reference's rounding, or anything a PyTorch run would show.
   Added by the cross-implementation pass: the block was written a third time, from llama.cpp's graph and Basalt's
   kernels instead of the PyTorch code, and gives the vectors of 4.11. With real taps (item 1) the drafts of these
   formulas equal the target's own next token in 94% of the first slots and 67% of the seventh slots of a code
   reply: the first evidence in this file that the formulas compute what the checkpoint was trained for. It is
   still not a comparison with a PyTorch run. See "Verification (cross-implementation)" at the end.

## 1. What this part does

The drafter proposes the next 7 tokens in one pass: 5 small transformer layers run over a block of 8 rows (the last
committed token, called the anchor, then 7 copies of a mask token), and the block sees the conversation only through
keys and values made from hidden states the target computed at five of its layers for every committed token.
The 7 mask rows are scored with the target's own output head; a low-rank selector re-scores each row's 16 best
tokens given the token chosen for the row before and so picks one path of 7 draft tokens.
The target then processes anchor + 7 drafts in one window, keeps the longest prefix of drafts it agrees with plus
one token of its own (the bonus), and the bonus is the next anchor.

Where it sits:

```
target (specs 01-07)                                      drafter (this spec)
 window rows [a, d1..d7] at positions p .. p+7
   layers 0..39 --- taps at 5 layers, per row ----------> commit (4.2): fc, hidden_norm, per layer k_proj + k_norm
   head -> logits of the 8 rows                                        + RoPE and v_proj -> K/V ring, 5,120 B per position
   accept (4.7): keep m drafts, bonus b  ---------------> block (4.3): rows [E[b], E[mask] x 7] at p' = p+m+1 .. p'+7
   embed_tokens rows of b and of the mask --------------> 5 layers (conv, attention over ring + block, conv, MLP), norm
   lm_head (spec 07): h[1..7] -> 16 best per row <------- h[1..7]
                                                          selector (4.5, 4.6): d1..d7 (+ their probabilities q)
```

The drafter has no embedding and no head of its own (`has_embed_tokens` false; `G:dflash:1417-1426`, `1908-1910`,
`G:worker:4005-4012`). It never sees a token id except the anchor's and the candidates' (as indices into the
target's embedding, the target's head and the two codebooks).

## 2. Config values it uses

`<models>\RadixArk-Qwen4-35B-A3B-Dflash2\config.json`. `dflash_config.x` is a key of the nested
object `dflash_config`.

| Key | Value | Used for |
| --- | --- | --- |
| `architectures` | `["DFlash2DraftModel"]` | class: DFlash backbone + candidate selector (`G:dflash:1885`) |
| `hidden_size` | 2048 | N, width of every row |
| `num_hidden_layers` | 5 | drafter layers l = 0..4 |
| `num_attention_heads` | 16 | query heads |
| `num_key_value_heads` | 2 | key/value heads; query head h uses KV head h // 8 |
| `head_dim` | 128 | D; 16 x 128 = 2048, 2 x 128 = 256 |
| `intermediate_size` | 6144 | MLP width |
| `hidden_act` | `"silu"` | MLP gate |
| `rms_norm_eps` | 1e-06 | every RMS norm, also q_norm / k_norm |
| `use_gemma_norm` | false | norm weight is used as stored, not 1 + weight (`G:dflash:1060`) |
| `attention_bias` | false | no bias in any tensor of the checkpoint |
| `is_causal` | true | block rows see only earlier block rows (4.9) |
| `layer_types` | 5 x `"sliding_attention"` | every layer uses the window; the reference decides this from `layer_types` alone (`G:dflash:334-357`) |
| `sliding_window` | 2048 | a query at position P sees keys at P-2047 .. P: 2048 keys, itself included (the reference stores 2047, the keys to the left, `G:dutil:424-441`) |
| `use_sliding_window`, `max_window_layers` | true, 5 | constants written by the exporter (`max_window_layers` = the number of layers, `F:checkpoint/formats/sglang/converters.py:142-144`); the reference does not read them. Do NOT apply Qwen2's meaning of `max_window_layers` (window only from that layer index on): it would switch the window off in all 5 layers |
| `rope_theta` (also in `rope_scaling`, `rope_parameters`) | 10000000 | RoPE base |
| `partial_rotary_factor` | 1.0 | all 128 dims of a head are rotated |
| `rope_is_neox_style`, `is_neox_style` | true | pair (d, d+64), not (2d, 2d+1) |
| `rope_parameters.rope_type`, `.use_fope` | `"default"`, false | plain RoPE, 1-D positions |
| `max_position_embeddings` | 1048576 | size of the reference's cos/sin table; positions are absolute token indices |
| `block_size`, `dflash_config.block_size` | 8 | B: anchor + 7 mask rows |
| `dflash_config.target_layer_ids` | [19, 23, 27, 31, 35] | the 5 taps (4.2) |
| `dflash_config.mask_token_id` | 248077 | embedding row used for rows 1..7 |
| `dflash_config.mask_token` | `"<\|MASK\|>"` | a constant written by the exporter (`F:checkpoint/formats/sglang/converters.py:261`); no tokenizer file of the target has a token of this name (3.3) |
| `has_embed_tokens` | false | embeddings come from the target |
| `dflash_config.attention_mode` | `"gqa"` | grouped-query attention as in 4.3 |
| `dflash_config.conv_kernel_size` | 2 | taps of the grouped convolution: current row, previous row |
| `dflash_config.conv_group_size` | 16 | channels per kernel group; 2048 / 16 = 128 groups |
| `dflash_config.selector_rank` | 256 | R, width of the selector's codebooks |
| `dflash_config.selector_top_k` | 16 | C, candidates per row |
| `dflash_config.output_multiplier` | 1.0 | factor on the candidate logits: none |
| `dflash_config.final_logit_softcapping` | null | no tanh cap on the candidate logits |
| `vocab_size`, `draft_vocab_size` | 248320 | rows of the codebooks = rows of the target's head |
| `torch_dtype`, `dtype` | `"bfloat16"` | dtype of all tensors and of the reference's activations |

Present but without effect here: `num_target_layers` null (the count is the length of `target_layer_ids`),
`dflash_config.projector_type` null, `dflash_config.attention_sink_bias` false, `attention_sink_bias` false,
`dflash_config.attention_value_scale` null (values are not scaled, `G:dflash:597-598`), `attention_dropout` 0.0,
`initializer_range` 0.02, `tie_word_embeddings` false, `pad_token_id` / `bos_token_id` / `eos_token_id` null,
`model_type` `"qwen3"`, `specforge_artifact` {format `"sglang"`, version 1, converter_version 1, sglang_commit as above}.

From the target's config (`text_config` of the NVFP4 checkpoint): `hidden_size` 2048, `hc_count` 4 (the 8192-wide
streams the taps come from), `vocab_size` 248320.

From the model card (`README.md` of the drafter): served with `--speculative-algorithm DFLASH
--speculative-dflash-block-size 8 --speculative-draft-kv-cache-dtype bf16 --speculative-use-block-verification`.
AL (emitted tokens per verification step): 4.354 pooled over six benchmarks at temperature 1.0, top_p 0.95, top_k 20;
4.664 greedy; 3.91 (3.88-3.94) on 80 coding prompts at temperature 1.0, top_p 0.95. "Draft KV cache: 5,120 bytes
per token at BF16". Evaluated with a 40,960-token context only.

## 3. Tensors

### 3.1 The drafter file

`model.safetensors`: 790,326,352 bytes; JSON header 8,776 bytes; data starts at byte 8,784. 81 tensors, all BF16,
395,158,784 values, 790,317,568 bytes. No bias tensor exists. Absolute offsets of every tensor:
`docs\spec\tensors-drafter.tsv`. The folder holds no `mask_embedding.pt` and no tokenizer.

The tensors are the training code's parameters under shorter names, values unchanged: the exporter only renames
`backbone.layers.` to `layers.`, `backbone.final_norm.` to `norm.` and drops the prefix `fusion.` of `fc` and
`hidden_norm` (`F:checkpoint/formats/sglang/converters.py:411-426`). The training forward therefore applies to this
file as it is, which is what the verification at the end of this file uses.

Linear weights are stored `[out, in]`: `y[o] = sum_i W[o, i] * x[i]`.

| Name | Shape | Bytes | Meaning and index convention |
| --- | --- | --- | --- |
| `fc.weight` | [2048, 10240] | 41,943,040 | taps to drafter width. Input index = k * 2048 + d: tap k (0..4, the order of `target_layer_ids`), channel d |
| `hidden_norm.weight` | [2048] | 4,096 | RMS norm after `fc` |
| `layers.l.input_layernorm.weight` | [2048] | 4,096 | RMS norm before the attention half |
| `layers.l.attention_conv.base_kernel` | [2, 2, 2048] | 16,384 | [side, tap, channel]. side 0 = on the sublayer's input, side 1 = on its output. tap 0 = the row itself, tap 1 = the row before |
| `layers.l.attention_conv.kernel_projection.weight` | [512, 2048] | 2,097,152 | input-dependent part of the kernel. Output index = side * 256 + tap * 128 + group; group = channel // 16 |
| `layers.l.self_attn.q_proj.weight` | [2048, 2048] | 8,388,608 | output index = h * 128 + d, query head h = 0..15 |
| `layers.l.self_attn.k_proj.weight` | [256, 2048] | 1,048,576 | output index = g * 128 + d, KV head g = 0..1 |
| `layers.l.self_attn.v_proj.weight` | [256, 2048] | 1,048,576 | same layout as k_proj |
| `layers.l.self_attn.q_norm.weight` | [128] | 256 | RMS norm weight over one head's 128 values, shared by the 16 heads |
| `layers.l.self_attn.k_norm.weight` | [128] | 256 | same for keys, shared by the 2 KV heads |
| `layers.l.self_attn.o_proj.weight` | [2048, 2048] | 8,388,608 | input index = h * 128 + d |
| `layers.l.post_attention_layernorm.weight` | [2048] | 4,096 | RMS norm before the MLP half |
| `layers.l.mlp_conv.base_kernel` | [2, 2, 2048] | 16,384 | as `attention_conv.base_kernel` |
| `layers.l.mlp_conv.kernel_projection.weight` | [512, 2048] | 2,097,152 | as `attention_conv.kernel_projection.weight` |
| `layers.l.mlp.gate_proj.weight` | [6144, 2048] | 25,165,824 | goes through SiLU |
| `layers.l.mlp.up_proj.weight` | [6144, 2048] | 25,165,824 | multiplied with the gated values |
| `layers.l.mlp.down_proj.weight` | [2048, 6144] | 25,165,824 | back to 2048 |
| `norm.weight` | [2048] | 4,096 | final RMS norm |
| `candidate_selector.hidden_projection.weight` | [256, 2048] | 1,048,576 | h to the selector's rank space |
| `candidate_selector.predecessor_codebook` | [248320, 256] | 127,139,840 | A: one row per token id, read at the token BEFORE a slot |
| `candidate_selector.successor_codebook` | [248320, 256] | 127,139,840 | B: one row per token id, read at a slot's candidates |

l = 0..4. One layer is 98,607,616 bytes, the five 493,038,080. File order: selector, `fc`, `hidden_norm`, layers,
`norm` (first tensor at 8,784, `fc` at 255,337,040, layer 0 at 297,284,176, `norm.weight` at 790,322,256).

### 3.2 What the values confirm

- `base_kernel[side, 0, :]` has mean 0.86 to 1.12 and `base_kernel[side, 1, :]` mean about 0 (standard deviation 0.08
  to 0.55) in every layer and both convolutions. Both codes initialise tap 0 to 1 and tap 1 to 0 (`G:dflash:951-954`,
  `F:modeling/draft/layers/conv/grouped_causal.py:19-135`), so axis 1 is the tap and tap 0 is the row itself.
- Row norms of `layers.0.attention_conv.kernel_projection.weight` in runs of 32 rows: 6.0, 6.1, 5.9, 6.0 | 1.3, 1.3,
  1.5, 1.3 | 4.0, 3.9, 4.1, 4.0 | 0.4, 0.4, 0.5, 0.3. The steps at rows 128, 256, 384 confirm side * 256 + tap * 128 +
  group. The input-dependent kernel part is NOT small: in the block passes of 4.10 it has RMS 3 to 20 and peaks
  above 300, against a base of about 1. It cannot be dropped or treated as a correction.
- Norm weights are of order 1 and used as plain multipliers: `hidden_norm` mean 0.95, `norm` mean 2.9 (max 7.1),
  `layers.0.input_layernorm` mean 0.14, the other `input_layernorm` 1.0 to 1.14, `post_attention_layernorm` 0.48 to
  0.85, `q_norm` / `k_norm` 1.5 to 1.9.
- The weights of `fc`, q, k, v, o, gate, up, down and `hidden_projection` all have RMS 0.10 to 0.13 (`fc` 0.116,
  `hidden_projection` 0.102). With 2048 inputs that is a gain of about 5 per projection; activations grow very
  large (4.10).
- `fc` column blocks per tap, Frobenius norm: 131.6, 188.5, 238.1, 292.0, 299.5. All five taps are used; deeper
  taps weigh more.
- `successor_codebook`: 5,060 of the 248,320 rows are exactly zero (2.04%; counted over the whole table): 4,808
  ordinary tokens and 252 of the 276 ids from 248044 up, among them 248077 and 248319. For such a candidate the
  selector's correction is exactly 0. Training starts this table at zero
  (`F:modeling/draft/heads/candidate_selector.py:49-60`), so these are rows that never received a gradient.
  `predecessor_codebook`: no zero row in the whole table.

### 3.3 Target tensors the drafter reads

| Name | File | Dtype, shape | Use |
| --- | --- | --- | --- |
| `model.language_model.embed_tokens.weight` | `model-00006-of-00011.safetensors`, data at byte 2,386,764 | BF16 [248320, 2048] | row of the anchor token, row 248077 for the 7 mask rows; used unscaled |
| `lm_head.weight` | `model-00010-of-00011.safetensors`, data at byte 2,906,824 | BF16 [248320, 2048] | candidate logits of rows 1..7 (all 248,320 rows compete, `G:dflash:150-176`, `284-290`) |

Row 248077 (the mask): RMS 0.00888, mean +0.00027, max |x| 0.0295, first values -0.0005, 0.0031, -0.0047, -0.0082.
Ordinary token rows have RMS about 0.012 (2,000 sampled rows). The reserved rows around it, 248072..248084, have the
mask row's RMS (0.0088 to 0.0089) except 248078 and 248081, which are near zero: the mask row looks like its
untrained neighbours.

Id 248077 is the first reserved id. The vocabulary is ids 0..248043, the 33 named special tokens are 248044..248076,
and 248077..248319 are 243 reserved slots. The checkpoint's own tokenizer gives every reserved slot the name
`<|reserved_token_<id>|>` (`tokenization_qwen4.py:60-66` in the target's folder), so the text
`<|reserved_token_248077|>` encodes to the mask id wherever special tokens are allowed (`:169`);
`tokenizer-compat\tokenizer.json` lists no id above 248076. No tokenizer file has a token named `<|MASK|>`. So the mask is a reserved embedding row that the drafter's training gave
a meaning to, while the target's embedding stayed as it is. SGLang takes `mask_token_id` from the config and only
requires it to be below the target's vocabulary size (`G:worker:2045-2107`). SGLang and llama.cpp's converter both
replace the row by a `mask_embedding.pt` if the drafter folder has one (`G:worker:1972-2032`;
`W/llama-cpp-ggml/conversion_qwen.py:1039-1071`); this folder has none.

## 4. The math

### 4.1 Names and shared operations

Sizes: N = 2048 (row width), B = 8 (rows of a block, row i = 0..7, row 0 is the anchor), 5 layers l = 0..4, 16 query
heads h, 2 KV heads g = h // 8, D = 128, MLP width 6144, 128 kernel groups of 16 channels, selector rank 256 (index r),
C = 16 (candidates), V = 248320, window 2048.

Positions: p = absolute position of the anchor = number of tokens committed before it (the prompt's first token is
position 0). Block row i has position p + i. `lo` = lowest position whose keys and values exist (0 for a
conversation processed from its start).

Every linear map is `y = W x` without bias. In the reference every tensor between two operations is BF16; the
dtype inside an operation is given per step.

**rms(x; w)** over a vector of n values (n = 2048, or 128 for q_norm / k_norm):
`y[d] = x[d] * rsqrt((1/n) * sum_j x[j]^2 + 1e-6) * w[d]`.
Reference, PyTorch path: x widened to float32; mean, rsqrt and both products float32, in this order; result rounded
to BF16 (`G:norm:971-1017`). On CUDA the module calls compiled kernels instead (`G:norm:553-701`); their arithmetic is
not visible in the Python source. The training code rounds the normalised value to BF16 first and multiplies by the
weight in BF16 (`F:modeling/draft/layers/norm/rms.py:46-56`). The paths differ in rounding only. The epsilon is inside
the square root, added to the mean. It is not negligible where the input is small: the mask row has mean square
7.9e-5, so in B1 of layer 0 the epsilon changes `a` by 0.6%.

**addnorm(x, r; w)**, the reference's "norm with residual": `s = float32(x) + float32(r)`; new residual
`r' = BF16(s)`; `y = BF16(rms(s; w))`. The norm is computed from the unrounded float32 sum s, the carried residual
is its BF16 rounding (`G:norm:981-989`, `1009-1015`).

**rope(x, P)** for a 128-vector x and an integer position P: for d = 0..63
`theta[d] = 1 / 10000000^(2d/128)`, `ang = float32(P) * theta[d]`,
`y[d] = x[d] * cos(ang) - x[d+64] * sin(ang)`, `y[d+64] = x[d+64] * cos(ang) + x[d] * sin(ang)`.
Reference: theta, ang, cos and sin are float32 (a table `[cos(64) | sin(64)]` per position, `G:rope:238-271`; on
CUDA the table stays float32, `G:rope:120-125`). Three paths apply it, with the same formula and different rounding:

1. Block rows on CUDA (B5 + B6): one fused kernel does the q/k norm and the rotation (`G:dflash:453-459`, `555-584`;
   `kernels\ops\attention\table_qk_norm_rope.py:62-102`). Norm in float32, rounded to BF16, widened again; both
   products and the sum of the rotation in float32 with the float32 table; one rounding to BF16 at the store.
2. Context keys (C5 + C6): the norm module, then the rotary module's compiled CUDA kernel with the same float32 table
   (`G:dflash:644-653`, `G:rope:458-480`); its arithmetic is not visible in the Python source.
3. PyTorch fallback: cos and sin cast to BF16, every product and sum in BF16 (`G:rope:326-366`, `G:ropeu:65-91`).

The training code rotates in float32 and rounds once (`F:modeling/draft/layers/rope/apply.py:13-48`).
Queries and keys use the same function; values are never rotated. The direction matters: rotating queries and keys the
other way gives different scores (the relative angle changes sign).

**conv(x, base, delta)** for rows x[i][c] (i = row in the block, c = 0..2047), `base` [2 taps][2048] (one side of a
`base_kernel`), `delta` [B][2 taps][128 groups] (one side of the projected kernel):

```
k0[i][c] = base[0][c] + delta[i][0][c // 16]
k1[i][c] = base[1][c] + delta[i][1][c // 16]
y[i][c]  = k0[i][c] * x[i][c] + (i >= 1 ? k1[i][c] * x[i-1][c] : 0)
```

Row i uses its OWN two kernels (both from row i's delta); tap 1 multiplies the value of the row before. Row 0 has
no row before it. When several blocks are stacked in one batch, i is the row's index inside its block (flat index
mod B): no value crosses a block border (`G:dflash:900-914`). Reference on CUDA: k0, k1, both products and the sum
in float32, one rounding to BF16 at the store (`G:kern:455-536`). The training code's eager path rounds each
operation to BF16 instead and says so (`F:modeling/draft/layers/conv/grouped_causal.py:19-135`).

**silu(x)** = `x * sigmoid(x)` = `x / (1 + exp(-x))`.

### 4.2 Commit: one committed token into the drafter's context

Runs once for every committed token (prompt tokens after prefill, kept rows after every verification). Input: the
token's position t and its 5 taps. Everything is per token: no step reads another token.

| Step | Formula | Shape | Reference dtype, source |
| --- | --- | --- | --- |
| C0 | `tau[k]` = tap of target layer `T[k]`, T = [19, 23, 27, 31, 35], at this token: the 2048-wide `mixed` vector that the attention read of layer `T[k] + 1` returns (spec 01 section 4.4, value R6; `mixed_input` in `M:1512-1518`), i.e. the input of the token mixer of layers 20, 24, 28, 32, 36. **Not from a public PyTorch source; see the note below** | [5][2048] | BF16 in the target |
| C1 | `u[k * 2048 + d] = tau[k][d]` | [10240] | BF16 |
| C2 | `e = fc.weight @ u` | [2048] | BF16 GEMM (`G:dflash:1340-1366`) |
| C3 | `c = rms(e; hidden_norm.weight)` | [2048] | float32 inside, BF16 out (`G:dflash:1366`) |
| C4 | for each layer l: `kr = k_proj_l @ c`, `vr = v_proj_l @ c` | [256], [256] | BF16 GEMM over the K and V rows of the merged QKV weight (`G:dflash:616-642`) |
| C5 | for g = 0, 1: `kn[g] = rms(kr[g*128 .. g*128+127]; k_norm_l)` | [2][128] | float32 inside, BF16 out (`G:dflash:644-647`) |
| C6 | `K_l(t)[g] = rope(kn[g], t)`; `V_l(t)[g] = vr[g*128 .. g*128+127]` | [2][128] each | BF16 (`G:dflash:649-653`, `G:worker:2677-2679`) |
| C7 | store `K_l(t)`, `V_l(t)` for l = 0..4 in the ring cell of position t | 10 x 256 values | BF16: 5,120 bytes per token |

Points that are easy to get wrong:

- The same c feeds all 5 layers (`G:dflash:1335-1338`). A context token never passes through a drafter layer: no
  input norm, no convolution, no query, no MLP. Only block rows do (4.3).
- Keys get k_norm then RoPE; values get nothing.
- K and V of position t depend on that token's taps and on t alone ("a position's draft KV depends on its own
  target hidden state alone", `G:ring:1-30`). Rewriting a cell with the same taps gives the same bytes.
- The anchor's own taps do not exist when its block runs: the target has not processed the anchor yet. The context
  of a block at p is positions < p (`F:config/draft/architecture/block.py:9-125`, `F:algorithms/objectives/inputs.py:199-287`).

Note on C0. Three facts are certain: (1) `fc` takes 5 x 2048 values, the target's residual is 4 streams = 8192
values, so each tap must be narrowed to 2048; (2) the training code defines "tap k is decoder layer k's output
before the final norm, read as layer k+1's input" (`F:config/draft/architecture/features.py:28-64`), and llama.cpp
and Basalt both read at the border between layer `T[k]` and layer `T[k] + 1`; (3) layers 20, 24, 28, 32, 36 are
linear-attention layers without PLE, so nothing else happens at that border. Not certain is the narrowing:

- **mixed** (this spec; Basalt 0.7.1, `B/src/models/qwen4exp/decode/verify/record_layer.cpp:240-244`,
  `B/src/models/qwen4exp/prefill/layer.cpp:106-131`): the attention read's output, the mean over the four streams
  of gate times normalised stream.
- **stream mean** (llama.cpp, `L/src-models/qwen4exp.cpp:344-356`, `507-512`): `(1/4) * sum_s X[s][d]` of the raw
  streams at the input of layer `T[k] + 1` (its GGUF stores the ids plus 1,
  `W/llama-cpp-ggml/conversion_qwen.py:986-992`).

Basalt switched from the stream mean to mixed and measured it (git commit 891bfb62 in `B/`, RTX 5090): share of
drafts kept on structured output 53% -> 97% (404 -> 1,028 tok/s), conversation 400 -> 500 tok/s, prose 309 -> 363.

Measured on this machine by the cross-implementation pass, without any engine (numpy on CPU; `tgt_taps.py`,
`dfl.py`, `accept.py` in `<ref>\scratch\08-dflash2-cross\`). A float64 numpy forward of the
target (the model of `<ref>\scratch\01-forward\`) ran over the prompt and the 96 reply tokens of
two recorded Basalt requests at temperature 0 (`tests\golden\basalt\raw\03_code_python.json`,
`01_prose_story.json`) and wrote both kinds of taps for every position. Its own first choice equals the recorded
next token at 95 of 96 reply positions (code) and 89 of 96 (prose), so the taps are the real ones. The drafter of
4.2-4.6 (float64, exact BF16 weights) then drafted 7 tokens from EVERY reply position, with the positions before it
as context; a draft counts as kept while it equals the reply (the target's path). "Loop" = the loop of 4.7 with
7 drafts in every round.

| Reply | Taps | Drafts kept per block, of 7 | Share of blocks whose slot 0 .. 6 equals the reply | Loop: tokens per round |
| --- | --- | --- | --- | --- |
| code, 40 prompt + 96 reply tokens | mixed (C0) | 5.26 | .94 .88 .83 .77 .74 .71 .67 | 5.94 |
| | stream mean | 4.08 | .91 .85 .81 .72 .65 .52 .46 | 5.00 |
| prose, 19 + 96 | mixed (C0) | 1.24 | .62 .45 .23 .15 .10 .07 .03 | 2.32 |
| | stream mean | 0.85 | .55 .32 .17 .13 .10 .08 .08 | 1.79 |

Mixed minus stream mean, drafts kept per block: 1.18 on code (95% bootstrap interval over the 95 blocks 0.68 to
1.68; mixed keeps more in 43 blocks, fewer in 7) and 0.39 on prose (0.15 to 0.64; 31 against 11). Both readings give
a working drafter, which is how an engine can ship the weaker one without noticing; mixed is the better one on both
replies, in the direction Basalt measured. Limits: two replies of 96 tokens, overlapping blocks, a float64 target.
For the engine C0 is decided: mixed. An export of the stream mean is only needed to repeat this comparison.

### 4.3 Block pass: 8 rows through 5 layers

Input: anchor token id a, position p, the ring. `E` = the target's `embed_tokens.weight`.

B0. `x[0] = E[a]`, `x[i] = E[248077]` for i = 1..7. Shape [8][2048], BF16, unscaled (`G:worker:3959-3965`,
`3978-3984`, `4005-4012`; the block's token ids are [a, mask x 7], its positions p .. p+7).

Then for l = 0..4, with `baseA` = `layers.l.attention_conv.base_kernel`, `baseM` = `layers.l.mlp_conv.base_kernel`
(layer forward: `G:dflash:1078-1139`; convolution wrapper: `G:dflash:996-1040`):

| Step | Formula | Shape | Reference dtype, source |
| --- | --- | --- | --- |
| B1 | l = 0: `r = x`, `a = rms(x; input_layernorm_0)`. l >= 1: `(a, r) = addnorm(z, r; input_layernorm_l)` with z, r of layer l-1 | [8][2048] | `G:dflash:1103-1112` |
| B2 | `dA = attention_conv.kernel_projection @ a[i]` per row; `dA[i][side][tap][group]` = output `side*256 + tap*128 + group` | [8][2][2][128] | BF16 GEMM (`G:dflash:1011-1013`) |
| B3 | `a' = conv(a, baseA[0], dA[:, 0])` | [8][2048] | 4.1 (`G:dflash:1014-1016`) |
| B4 | `q[i] = q_proj @ a'[i]`, `k[i] = k_proj @ a'[i]`, `v[i] = v_proj @ a'[i]` | [8][16][128], [8][2][128], [8][2][128] | one BF16 GEMM, output rows 0..2047 q, 2048..2303 k, 2304..2559 v (`G:dflash:552`, `586`) |
| B5 | `qn[i][h] = rms(q[i][h]; q_norm)`, `kn[i][g] = rms(k[i][g]; k_norm)`: per head over its 128 values | as B4 | float32 inside, BF16 out. On CUDA one fused kernel does B5 and B6 (`G:dflash:555-584`, path 1 of 4.1); separate calls are the fallback (`G:dflash:417-420`, `586-595`, `G:mutil:622-693`). Per head and before RoPE is what the exporter demands (`F:checkpoint/formats/sglang/converters.py:158-162`) |
| B6 | `Q[i][h] = rope(qn[i][h], p+i)`, `Kb[i][g] = rope(kn[i][g], p+i)`, `Vb[i][g] = v[i][g]` | as B4 | fused kernel: rotation in float32 on the BF16-rounded norm output, BF16 out (`G:dflash:555-584`); fallback `G:dflash:596` |
| B7 | attention, per row i and head h with g = h // 8. Key set of row i: context positions j with `max(lo, p+i-2047) <= j <= p-1`, pairs `(K_l(j)[g], V_l(j)[g])` from the ring, and block rows i' = 0..i, pairs `(Kb[i'][g], Vb[i'][g])`. `s = (Q[i][h] . key) / sqrt(128)`; `w = softmax(s)` over the set; `att[i][h] = sum w * value` | [8][16][128] | scale `G:dflash:451`; window `G:dflash:336-361`, `G:dutil:372-441`; mask `F:modeling/draft/layers/attention/masks.py:255-290`; head grouping `F:modeling/draft/layers/attention/backends/eager.py:10-17`, `81-100`. The bound per row in the serving code: the cache read hands the kernel the last 2047 positions before the first row through the last row, and the kernel masks each row to its own window (`srt\mem_cache\kv\alloc\id_space.py:303-326`). Arithmetic inside the attention kernel: not traced (question 5); the training backend takes the softmax in float32 |
| B8 | `o[i] = o_proj @ att[i]`, att flattened as `h*128 + d` | [8][2048] | BF16 GEMM (`G:dflash:607-609`) |
| B9 | `y = conv(o, baseA[1], dA[:, 1])` | [8][2048] | `G:dflash:1019-1020`, `1040` |
| B10 | `(m, r) = addnorm(y, r; post_attention_layernorm_l)` | [8][2048] | `G:dflash:1124-1127` |
| B11 | `dM = mlp_conv.kernel_projection @ m[i]`, laid out as B2 | [8][2][2][128] | BF16 GEMM |
| B12 | `m' = conv(m, baseM[0], dM[:, 0])` | [8][2048] | `G:dflash:1131-1133` |
| B13 | `gt = gate_proj @ m'[i]`, `up = up_proj @ m'[i]`, `f[i] = down_proj @ (silu(gt) * up)` | [8][6144] x 2, [8][2048] | BF16 (`G:dflash:839-897`, `G:act:130-150`; gate and up are one merged GEMM, gate first, `G:dflash:1465-1475`) |
| B14 | `z = conv(f, baseM[1], dM[:, 1])` | [8][2048] | `G:dflash:1139` |

After layer 4:

B15. `h = rms(float32(r) + float32(z); norm.weight)`, shape [8][2048], BF16 (the addnorm of `G:dflash:1449-1458`;
its residual output is not used). `h[1..7]` are the 7 prediction rows. `h[0]` is not used.

The forward returns hidden states only, no logits (`G:dflash:1460-1463`).

Points that are easy to get wrong:

- The two sides of one convolution use ONE projection: dA is computed from a (the normed input, before B3) and its
  side 1 is applied to the attention's output three steps later. Likewise dM from m.
- The convolutions are inside the residual branch: the residual r never passes through one.
- Order on the output side: convolution first, then add to the residual, then norm.
- The window bound is per row: row i sees context from p+i-2047, so later rows lose up to 7 old positions. A row
  always sees itself and at most 2047 positions before it, block rows included.
- The block's keys and values are made from a' (B3-B6), a context token's from c (4.2). At the same position they
  are different vectors; after verification the context ones replace the block's (4.7).
- The embeddings enter unscaled, and their rows are small (RMS 0.009 to 0.013): B1 of layer 0 is the one norm where
  the epsilon is felt (0.6% on the mask row, 0.3% on an ordinary row). Scaling the embeddings or dropping the epsilon
  changes `a` of layer 0 by that much.

### 4.4 Candidates: the target's head on rows 1..7

Slots e = 0..6; slot e predicts the token at position p + e + 1 and uses `h[e+1]`.

| Step | Formula | Shape | Reference dtype, source |
| --- | --- | --- | --- |
| S1 | `lg[e][v] = sum_d lm_head.weight[v][d] * h[e+1][d]` for all v | [7][248320] | BF16 result (`G:dflash:150-176`). No bias, no extra norm: h is already normed by B15 |
| S2 | `cand[e][0..15]` = the 16 token ids with the largest `lg[e]`, `un[e][0..15]` = their values, sorted from largest to smallest | [7][16] int, [7][16] | radix select, sorted (`G:dflash:250-320`, `kernels\ops\sampling\topk.py`); values widened to float32 (`G:dflash:1920-1927`, `1947-1950`) |

The 16 values are raw head outputs, not log-probabilities. Order among equal values is not defined by the reference
(BF16 logits tie often); it only matters for bit-equal drafts.

### 4.5 Selector scores

`A` = `predecessor_codebook`, `Bc` = `successor_codebook`, `HP` = `hidden_projection.weight`.

| Step | Formula | Shape | Reference dtype, source |
| --- | --- | --- | --- |
| S3 | `g[e] = HP @ h[e+1]` | [7][256] | BF16 (`G:dflash:1809`) |
| S4 | predecessor of slot e, index pp = 0..15: `pred(0, pp) = a` for every pp; `pred(e, pp) = cand[e-1][pp]` for e >= 1 | [7][16] | `G:dflash:1743-1747` |
| S5 | `score[e][pp][c] = un[e][c] + sum_r (A[pred(e, pp)][r] * g[e][r]) * Bc[cand[e][c]][r]` | [7][16][16] | product `A * g` BF16, sum over r BF16, then added to the float32 `un`: float32 (`G:dflash:1729-1750`, `1795-1821`) |

`score[e][pp][c]` is the score of candidate c of slot e if the token before it is candidate pp of slot e-1. For
slot 0 the 16 rows pp are equal (the predecessor is the anchor). The term is a rank-256 bilinear form: the
predecessor's code, weighted per dimension by the row's projected hidden state, against the candidate's code.
The same formula is in the training code (`F:modeling/draft/heads/candidate_selector.py:62-102`).

### 4.6 The walk: 7 tokens from the scores

```
prev = 0
for e = 0..6:
    row = score[e][prev][0..15]                      # float32
    greedy:    c = first index of the largest value; q[e] = 1 at c, 0 elsewhere
    sampling:  P = softmax(row / T); c = min(15, number of k with u[e] >= P[0] + .. + P[k]); q[e] = P
    d[e+1] = cand[e][c]
    prev = c
```

(`G:kern:302-345`; the CPU path `G:dflash:1823-1882` computes the same.) Greedy means the request's top_k <= 1
(`G:ddraft:124-132`); the reference turns a temperature below 1e-6 into top_k = 1 before that
(`srt\sampling\sampling_params.py:259-262`), so temperature 0 is greedy as well. T = the request's temperature, at
least 1e-5 (`G:worker:420-436`). `u[e]` = one uniform
number in [0, 1) per slot. Only the 7 rows `score[e][prev]` on the path are needed; the full 7 x 16 x 16 lattice is
what the reference computes because it scores before it walks.

Outputs: drafts `d[1..7]`; when sampling also `q[e][0..15]`, the probability the walk gave each candidate of slot e
on the realised path (zero for every other token of the vocabulary).

### 4.7 Verification, acceptance, the loop

```
prefill: the target processes prompt positions 0 .. n-1; commit(t) for the prompt positions (4.2)
a = the token the target samples after the prompt; p = n
repeat:
    d[1..7], q = draft(a, p)                                   # 4.3 - 4.6
    the target runs one window: rows [a, d1, .., d7] at positions p .. p+7
        -> logits row j (j = 0..7): the distribution of the token at position p+j+1 given rows 0..j
        -> taps of rows 0..7
    m, b = accept(d, q, logits)                                # 0 <= m <= 7 drafts kept, b = bonus token
    emit d[1..m], then b
    the target keeps rows 0..m (positions p .. p+m) and drops rows m+1 .. 7
    commit(p + j) from the taps of row j, for j = 0..m         # 4.2
    a = b;  p = p + m + 1
```

Greedy acceptance (`G:kern:59-113`, `376-453`): `top[j] = argmax(logits row j)`; m = the largest n <= 7 with
`d[j+1] == top[j]` for all j < n; `b = top[m]`. Row j is valid exactly when d[1..j] were all kept, so row m is the
target's true next-token distribution after the kept drafts. Every round emits m + 1 >= 1 tokens; the output is the
same as greedy decoding without a drafter. AL = mean of m + 1.

What the drafter gets for the next round (`G:worker:4527-4561`): the bonus token id, the new position p + m + 1,
and the m + 1 commits. Nothing of the old block is reused: not its hidden states, not its keys and values, not the
rejected drafts. Commit(p + j) overwrites, at positions p .. p+m, whatever the block stored there. The cells of
positions > p+m are not valid context afterwards; nothing reads them before they are written again (section 6).

Prefill (`G:worker:3784-3831`): every prompt position is committed; only the last 2047 before the anchor can ever be
read (5.3).

Where the reply ends inside a window (missing above; added by the cross-implementation pass). The acceptance rule
alone keeps counting past the end of the reply: the target's rows after an end-of-generation token still have a
first choice and the drafts can equal it. So: if a kept draft `d[i]`, 1 <= i <= m, is a token that ends the reply
(spec 07), the round ends there: m = i - 1 and b = d[i]. The same cut applies when the request's token limit or a
stop sequence ends the reply at row i: nothing after it is emitted. Rows after the cut are not part of the
conversation: if the conversation goes on later, it goes on at the cut position (p of 5.1 is the cut position, the
cells above it are stale, 5.4). llama.cpp cuts in its acceptance loop: a draft that the target confirms as an
end-of-generation token is kept as the last token and the drafts behind it are not looked at
(`W/llama.cpp-server/common_sampling.cpp:716`).

### 4.8 Sampling (temperature > 0)

The reference draws the drafts from the selector and corrects with the target's distribution, so that the emitted
tokens are distributed as if the target had sampled alone. `P_j` = the distribution the target's sampler draws from
for row j (its logits with temperature, top-k and top-p applied), j = 0..7. `Q_j` = the draft distribution of slot
j: `q[j]` scattered over the vocabulary, zero outside the 16 candidates (`G:worker:2183-2225`). `x_i = d[i]`.
Coins `u_0 .. u_6` and `u_final`: uniform in [0, 1), separate from the walk's.

Token by token (default; `G:reject:137-169`): for i = 1, 2, ..: keep x_i if `0 < Q_{i-1}[x_i] <= 1` and
`u_{i-1} * Q_{i-1}[x_i] < P_{i-1}[x_i]`; stop at the first i that fails. n = number kept.

Block verification (the model card's setting; Algorithm 2 of arXiv 2403.10444; `G:reject:61-136`):

```
h_0 = 1
for i = 1..7:  h_i = (0 < Q_{i-1}[x_i] <= 1) ? min(h_{i-1} * P_{i-1}[x_i] / Q_{i-1}[x_i], 1) : 0
n = 0;  scale = 1
for i = 7 down to 1, while n == 0:
    if u_{i-1} < h_i:
        acc = h_i
        if i < 7 and 0 < h_i < 1:
            Rm  = sum over v of max(h_i * P_i[v] - Q_i[v], 0)
            acc = Rm / (Rm + 1 - h_i)
        if u_{i-1} < acc:  n = i;  scale = h_i
```

The last token, both variants (`G:reject:173-248`): if n == 7, b is drawn from `P_7`. Otherwise b is drawn from
`res[v] = max(scale * P_n[v] - Q_n[v], 0)` (scale = 1 for the token-by-token rule and when n = 0; entries of Q
outside [0, 1] count as 0): b = the first v whose running sum of res exceeds `u_final * sum(res)`; if none does,
V - 1. Then m = n and the loop of 4.7 continues unchanged.

Interaction with temperature, in short:

- The draft temperature equals the target's; a low temperature sharpens q towards the walk's best candidate and
  P towards the target's best token, and the rule above tends to the greedy rule.
- The token-by-token rule keeps x_i with probability `min(1, P[x_i] / Q[x_i])`; the chance that slot i survives is
  `sum_v min(P[v], Q[v])`. Mass the target puts outside the 16 candidates can only arrive through the last token.
- Top-k and top-p act on P only. A draft outside the target's top-k has P = 0 and is never kept.
- An engine that does not want q can use sample-and-match: walk greedily, let the target's sampler draw its own
  token for every row, keep drafts while they equal the drawn tokens; the first drawn token that differs is the
  bonus. This is also exact (every emitted token is a draw from P given what was kept) and reproduces the seeded
  token stream of decoding without a drafter if the draws are tied to positions; it keeps a draft with
  probability `P[x_i]` instead of `min(1, P[x_i] / Q[x_i])`. llama.cpp's default is of this kind, and for this
  model it is the only rule Basalt has (section 8).

### 4.9 What "causal" means inside the block

1. Attention: block row i reads the keys and values of block rows 0..i only (`is_causal` true; mask: query position
   >= key position, `F:modeling/draft/layers/attention/masks.py:255-290`; `G:dflash:327-361`).
2. Convolution: row i reads rows i and i-1 of the same tensor.
3. Context: every row reads all context positions inside its window; the context ends before the anchor.

Consequences:

- Row i does not depend on rows > i. A block cut to B' < 8 rows gives the same rows 0..B'-1; drafting fewer tokens
  is running fewer rows.
- Rows 1..7 have the same input (the mask row). They differ through their position (RoPE), through what attention
  and the previous-row tap carry over from earlier rows, and through the window bound.
- It is NOT autoregressive: no row is given the token chosen for an earlier slot. All of `h[1..7]` exist before
  any draft is chosen. The only place where a draft depends on the draft before it is the selector (S5, 4.6).
- DFlash 1 blocks were not causal. llama.cpp still carries the comment "non-causal" at its attention call
  (`L/src-models/dflash.cpp:491`) but takes causality from the drafter file (`L/common/speculative.cpp:1061-1062`,
  `1140`); this checkpoint is causal.

### 4.10 Dtypes and value ranges

The reference keeps BF16 between operations and float32 inside norms, the convolution, the rotation of the block's
queries and keys (fused kernel, 4.1) and the selector's final sum, as listed per step. No step needs more than
float32.

Largest absolute values seen in my own float64 forward (formulas above, exact BF16 weights; real anchor and mask
embeddings; three made-up contexts: 3 positions of embedding rows used as taps, 64 positions of Gaussian taps, one
all-zero tap; 3 to 6 anchors each). The contexts are not real target features, so read this as orders of magnitude;
the numbers barely moved between the three contexts:

| Value | max abs, layers 0..4 | Note |
| --- | --- | --- |
| c (context, after hidden_norm) | 3.5 | context V up to 42 |
| a, m (normed rows) | 6 to 30 | |
| dA, dM (kernel deltas) | 26 to 325, 25 to 58 | RMS 3 to 20 and 4 to 5; base kernel about 1 |
| a', m' (after input-side conv) | 23 to 282, 27 to 72 | |
| q, k before their norm; v | up to 1,600; 400; 300 | |
| attention score `Q.K / sqrt(128)` | up to 24 | |
| o (after o_proj) | 100 to 1,700 | |
| y (after output-side conv) | 4e3 to 3.5e5 | |
| gate, up | 44 to 340 | |
| silu(gate) * up | 1e3 to 1.6e4 | |
| f (after down_proj) | 1.3e4 to 2.7e5 | |
| z (after output-side conv) | 2.6e5 to 8.6e6 | |
| r (residual) after layer 0 / later | 1.3e6 to 3.3e6 / up to 9.2e6 | RMS 1e4 to 6e4 |
| h (after final norm) | 39 | RMS about 2 |
| candidate logits `un` | 3 to 15 | 3.6 to 15.0 over the 7 slots of the 4.11 case |

Consequences for an implementation:

- **FP16 cannot hold y, f, z or the residual** (largest FP16 value 65,504). Use float32 (or BF16) for the rows of the
  block. FP16 is enough for stored K (normed) and V (below 300).
- The embeddings (RMS 0.01) vanish in the residual after layer 0 (RMS 1e4, and BF16 cannot even represent their
  sum): the rows are carried by the layers' outputs. The anchor's embedding acts through layer 0's attention half
  (B1-B9); its token id acts once more in the selector (S4).
- The network is strongly multiplicative (kernel deltas, SiLU gate times up). Emulating the reference's BF16
  rounding between operations (rounding where the reference holds BF16 tensors) moved the residual by 1.1% RMS after
  layer 0, 6% after layer 1 and 13% after layer 4, and h by 13 to 26%, relative to float64 without rounding; in the
  test case below the 16 candidates stayed the same set in slots 0 and 1 and kept 15, 14, 14, 11, 11 of 16 in slots
  2..6, and the greedy path kept its first 4 tokens. A second emulation of the same case, written independently for
  the verification (`bf16_emul.py`), gave 1.2%, 5.7% and 6.2% for the residual after layers 0, 1 and 4, about 2% for
  rows 1 to 3 of h and 8 to 24% for rows 4 to 7, kept 16, 16, 15, 15, 13, 11, 11 candidates and the same first 4
  tokens: the size of the effect is confirmed, its digits depend on where an emulation rounds. This was measured
  with made-up context only (question 3).
  **With real taps the effect is 10 to 30 times smaller** (cross-implementation pass, `accept.py`; the replies and
  the method of the note in 4.2; h of rows 1..7 against float64, relative RMS difference per row):

  | Where values are rounded | h: median / largest, code reply | prose reply | Drafts kept per block, code / prose |
  | --- | --- | --- | --- |
  | nowhere (float64) | 0 | 0 | 5.26 / 1.24 |
  | llama.cpp: float32 everywhere, K and V cells FP16 | 0.02% / 0.04% | 0.01% / 0.02% | 5.26 / 1.24 |
  | Basalt with BF16 weights: taps and GEMM inputs BF16, cells FP16, queries and attention weights FP16 | 0.32% / 0.61% | 0.18% / 0.47% | 5.26 / 1.24 |
  | the same with `fc`, q, k, v, o, gate, up, down as Q8_0 | 0.91% / 1.8% | 0.55% / 1.1% | 5.23 / 1.24 |
  | the reference as listed per step: BF16 after every operation, BF16 residual and cells | 0.73% / 1.8% | 0.45% / 1.3% | 5.29 / 1.24 |

  A drafter fed with made-up context is far out of its training range and amplifies rounding; fed with real taps it
  does not. None of the four number formats changes the share of kept drafts beyond the noise of 95 blocks. Not
  emulated: Basalt's int8 head and 4-bit planes, llama.cpp's own target quantisation (the taps were the same float64
  taps in every line).
  Bit-equality with PyTorch is not a useful target for this part; compare stage by stage with the stage's input
  taken from the reference, not end to end.

### 4.11 Test vectors

Produced by `<ref>\scratch\08-dflash2\vec.py`: the formulas of 4.1-4.6 in float64 on the exact BF16
weights, no rounding between steps, cos/sin from float32 angles. They pin down the notation of this file (index
order, which row, which side). They are NOT PyTorch outputs.

Input: context of 3 positions t = 0, 1, 2 with made-up taps `tau[k] = E[1000 + 100*k + t]` (embedding rows used as
taps, k = 0..4); anchor a = 9419 ("Hello") at p = 3; block positions 3..10; mask 248077.

| Value | First four entries (or as said) |
| --- | --- |
| `c` of position 0, [0:4] | 0.351231, -0.242657, -0.86387, 0.328291 |
| layer 0 `K(2)[g=1][0:4]` | 0.5687, -0.400882, -0.618036, 2.44301 |
| layer 0 `V(2)[g=1][0:4]` | 2.97785, -2.85191, -9.2875, -6.88488 |
| layer 0 `a[1][0:4]` | -0.0126356, 0.0467095, -0.0558643, -0.120642 |
| layer 0 `dA[1][side 0][tap 1][group 0:4]` | 5.14764, -5.29848, -7.61884, -5.8957 |
| layer 0 `a'[1][0:4]` | 1.18495, -0.158766, 0.74788, 0.199206 |
| layer 0 `Q[1][h=0][0:4]` | -0.227673, -1.2197, -0.844819, -0.442022 |
| layer 0 `Kb[1][g=0][64:68]` | 0.856833, 0.380657, 0.301069, 0.776771 |
| layer 0 `att[1][h=0][0:4]` | -2.77343, 1.73009, 2.82625, -3.35683 |
| layer 0 `o[1][0:4]` | -38.5411, -14.6817, -8.77786, 2.05803 |
| layer 0 `y[1][0:4]` | -39.6078, -14.6125, -8.70729, 1.79633 |
| layer 0 `m[1][0:4]` | -0.504897, -0.193712, -0.106592, 0.0208606 |
| layer 0 `f[1][0:4]` | -406.632, 0.112897, -1830.41, -109.598 |
| layer 0 `z[1][0:4]` | 1989.77, 1988.55, -4165.24, 587.72 |
| layer 0 `z[0][0:4]` | -1204.59, -577.171, 440.237, -358.507 |
| `(r + z)[7][0:4]` after layer 0 | -24.2268, 50.8386, -46.3269, 51.9915 |
| after layer 1 | -2954.98, -4861.2, -1749.65, 14831 |
| after layer 2 | -2199.85, -3704.74, -1813.33, 14293.6 |
| after layer 3 | -5790.46, -4618.51, -1450.69, 7090.76 |
| after layer 4 | -5024.81, -6515.7, 491.781, 6183.86 |
| `h[1][0:4]` | 0.908501, 0.681539, -3.93629, -0.173205 |
| `h[7][0:4]` | -0.810811, -0.917164, 0.145202, 1.22607 |
| `g[0][0:4]` | -5.45861, -0.857984, 5.54493, -3.99622 |
| `cand[0][0:16]` | 220, 198, 12, 318, 11, 264, 13, 369, 351, 286, 357, 271, 28, 1317, 1500, 874 |
| `un[0][0:8]` | 5.84217, 5.13154, 4.55528, 4.31935, 4.30254, 4.18687, 4.07789, 3.82299 |
| `score[0][0][0:8]` | 6.22494, 5.76991, 4.73726, 5.22877, 6.54458, 5.4063, 5.44202, 5.58288 |
| `cand[1][0:4]`, `un[1][0:4]` | 51753, 143165, 53206, 187668; 6.90804, 6.80988, 6.79375, 6.72477 |
| `score[1][0][0:4]`, `score[1][1][0:4]` | 5.63398, 5.427, 6.50338, 6.01167; 4.89754, 3.73792, 8.76165, 5.57484 |
| greedy walk, (index c, token) per slot | (4, 11), (14, 48823), (2, 14), (1, 1076), (3, 95173), (1, 112619), (1, 55083) |

Slot 0's candidates are space, newline, "-", " (", ",", " a", "."; the selector moves "," (index 4) ahead of the
head's first choice. The later slots are noise, as expected without real target features.

Tolerance: the same run with float32 GEMMs (float64 elsewhere) differed from these values by 1e-5 to 2e-5 of h's
RMS, by up to 4e-4 relative on single entries of the table (largest in the deep rows `(r + z)[7]` and `h[7]`) and by
3e-3 to 5e-3 on the near-zero second entry of `f[1]` (two runs whose GEMMs sum in different orders). Compare a
float32 implementation with a relative tolerance of 1e-3 and that one entry with an absolute tolerance of 1e-3. An
implementation that rounds to BF16 between steps will not match end to end (4.10).

## 5. Decode form

### 5.1 State per conversation

| Item | Contents | Shape, dtype | Bytes |
| --- | --- | --- | --- |
| `K_l`, l = 0..4 | keys of committed positions (C6) | [RC cells][2][128], BF16 in the reference | RC x 512 each |
| `V_l`, l = 0..4 | values of committed positions (C6) | [RC cells][2][128], BF16 | RC x 512 each |
| p | position of the next anchor = number of committed tokens | integer | |
| lo | lowest position whose cells are valid | integer | |
| a | the next anchor's token id | integer | |

Per position 10 x 256 values = 5,120 bytes (the model card's number). A full window of 2048 positions is
10,485,760 bytes; a ring of RC = 2064 cells is 10,567,680 bytes. Cell of position t: t mod RC. RC (the ring's cell count): see 6.4.

Nothing else is kept. The drafter has no recurrent state; the convolution's "row before" exists only inside one
block; no hidden state, key or value of a block survives its round. Per model, once: the mask row `E[248077]`
(4,096 bytes). The cell index carries no information: a key holds its position in its rotation, and attention is a
sum over a set of (key, value) pairs, so any storage that returns exactly the pairs of the positions of 5.3 is
correct (a ring, a cache addressed by position, a list). What the three engines keep beyond this table is in 5.5.

### 5.2 Update for token t after tokens < t

When the target has committed token t (it knows t's 5 taps): steps C1-C7 of 4.2 with position t; write
`K_l(t)`, `V_l(t)` into cell t mod RC of the 5 layers. Reads: 5 x 2048 tap values of this token and the commit
weights (section 7). Writes: 5,120 bytes. No other cell is read or changed. Then p = t + 1.

### 5.3 What a block at p reads

Per layer and row i: the cells of positions `max(lo, p+i-2047) .. p-1`, at most 2047 positions = 2,096,128 bytes of
K and V per layer, 10,480,640 bytes for the 5 layers; the 8 rows read the same cells except for the moving lower
bound. Plus the block's own 8 rows of keys and values (8 x 5,120 bytes), which the reference's default attention
path writes into the cells of positions p .. p+7 (`G:dflash:504-505`, `1890-1896`) and an engine may keep anywhere.

A position below p - 2047 is never read again, and a prompt longer than 2047 tokens needs taps and commits only for
its last 2047 positions; both as long as the conversation is not cut back below its present length (5.4).

### 5.4 Start, resume, cut

- New conversation: lo = 0; after the prefill of n prompt tokens p = n, a = the first sampled token.
- Continuing a stored conversation at position n0 without stored cells: K and V are functions of the taps alone, so
  they can be rebuilt from stored taps or stored c rows (C3: 2048 values per position; Strata logs these). Without
  either, set lo = n0: the next blocks draft from a short context until 2047 new positions exist. That costs
  acceptance, not correctness. SGLang floors the window at a prefix-cache hit unless its ring was kept
  (`G:ring:1-30`). Basalt's changelog says a resumed conversation drafts from a shorter context
  (`B/docs/changelog/0.7.0.md`), but its Qwen4 path has no lower bound at all: every read starts at position 0 and
  takes what the slot's ring holds (5.5). llama.cpp's cache is addressed by position and simply lacks the
  positions it was never given.
  What a short context costs, measured on the code reply of the note in 4.2 (numpy, drafts kept per block of 7,
  every block given only the newest positions; `accept.py code f64 mixed resume`; "another conversation" = the
  cells of the prose reply at the same positions, zero where that reply is shorter):

  | Context a block sees | bounded by `lo` | cells below the bound are zero, no `lo` | cells below hold another conversation, no `lo` |
  | --- | --- | --- | --- |
  | everything (40 to 134 positions) | 5.26 | | |
  | the newest 32 positions | 4.97 | 4.97 | 4.63 |
  | the newest 8 positions | 3.65 | 3.63 | 3.29 |

  So a resume without cells costs about a third of the kept drafts at first, and most of the loss is gone once 32
  new positions exist; a zeroed ring is as good as `lo` (a zero key with a zero value changes almost nothing); a
  ring that still holds another conversation's cells is worse than both by 0.3 to 0.4 drafts per block. Keep `lo`,
  or clear the cells, or tag them (Strata). One reply of 96 tokens: sizes, not laws.
- Cutting the conversation back from p_old to n1 < p_old: p = n1. Cells of positions >= n1 are stale and are never
  read (reads stop at p - 1). Positions whose cells were overwritten are lost: lo = max(lo, hw + 1 - RC), where hw is
  the highest position ever written into the ring. If only kept rows are written, hw = p_old - 1 and
  lo = max(lo, p_old - RC). If block rows or the rows of a whole window go through the ring (6.4), hw is the last
  row of the last block or window, up to p_old + 7 for a block of 8.

### 5.5 What the engines carry beyond 5.1

Added by the cross-implementation pass: every variable that llama.cpp, Basalt 0.7.1 and Strata keep for the drafter
from one token to the next or from one request to the next, and whether the math needs it.

| Engine | Carried state | Needed? |
| --- | --- | --- |
| llama.cpp | A cache of cells addressed by position for each sequence, FP16, holding context cells and, while a block runs, the block's own 8 rows (`L/src-models/dflash.cpp:349-385`, `443-557`) | The state of 5.1 in another form. It knows which positions it holds, so it needs no `lo` |
| llama.cpp | The cache is part of saved slots and of the checkpoints the server takes before a window; a saved draft state that does not fit is dropped and the drafter starts empty (`W/llama.cpp-server/tools_server_server-context.cpp:2899-2905`, `2955-2986`) | No: cells are functions of the taps. Dropping them is the `lo` case of 5.4 |
| llama.cpp | The walk's random generator per sequence: seeded again from the request's seed at the first sampled walk of every request, then advanced by one draw per sampled slot (`L/common/speculative.cpp:1657`, `1722-1727`) | Only when the walk samples (4.8). Seeded requests repeat only if their rounds repeat |
| llama.cpp | The current draft and its q across a second pass over the same tokens: a target that cannot drop rows restores its checkpoint, and the kept tokens are decoded once more as a window that is accepted whole (`tools_server_server-context.cpp:4939-4970`) | Target side. For the drafter the kept rows are committed twice with the same values |
| Basalt | One ring set per slot, made on the slot's first use, zeroed once and never cleared; reads have no lower bound (`B/src/models/qwen4exp/decode/dflash2.cpp:523`, `727`, `878`; `B/src/models/qwen4exp/serve/qfn_slots.cpp:45-67` resets a slot without touching the rings) | No, and it is the one place where an engine reads cells the math does not allow. A conversation that starts at position 0 commits every position before a block reads it, so nothing foreign is read. A conversation resumed at n0 > 0 in a slot whose ring does not hold its cells reads zeros (fresh ring) or another conversation's cells for positions below n0. Costs acceptance only (table in 5.4) |
| Basalt | The block's own keys and values, written into the ring at positions p .. p+7, and the rows of the whole window, committed before the kept count is known (`dflash2.cpp:600-608`, `713-727`) | No: overwritten before they are read (6.4) |
| Basalt | With a draft vocabulary: up to 1,024 extra head rows for tokens the list lacks, filled from prompts and anchors of all conversations, the oldest replaced first (`B/include/basalt/models/qwen4exp/decode/dflash2.hpp:17-23`, `dflash2_vocab.hpp:55-92`) | No. It makes the candidates of a request depend on earlier requests of the same server. Drafts only, never output |
| Basalt | Statistics of kept drafts and the timing of rounds, which set how many drafts the next window offers or whether it drafts at all (`B/src/models/qwen4exp/serve/qfn_solo.cpp:158-166`) | Policy, not math |
| Strata | Per ring slot a tag (epoch and position): attention skips a slot whose tag is not the position it expects; a token history of the positions in the ring; a host log of the c rows as int8 with block scales, from which the cells are rebuilt when a conversation returns (`S/engine/include/strata/core/dflash2.hpp:96-107`, `161`, `260`) | Replaces `lo` and makes a resume lossless. The tag is the safe form of condition 1 in 6.4 |
| Strata | Taps of rounds that did not draft, kept on the host for the last 2048 positions and committed when the next block needs them (`dflash2.hpp:80-91`) | Optimisation: commits are only needed before the next block that reads them |

For this engine: 5.1 is complete. Nothing an engine carries beyond it changes a draft that the math defines; the
extra state is either an optimisation or a source of drafts that depend on history. Neither llama.cpp nor Basalt
caches any result of a block for the next one: not the layer-0 work on the mask rows that 6.3 shows to be the same
in every block, not the mask rows' norms. Every block is computed from the embeddings again.

## 6. Window form

### 6.1 What the target's window gives the drafter

For every row j of a window of W rows (W = 8: anchor + 7 drafts; the same for any W up to 16): the row's 5 taps,
[5][2048]. They are values the target computes anyway (the inputs of the token mixers of layers 20, 24, 28, 32, 36),
so the capture is a copy of 5 x 2048 values per row. Row j's taps are valid for the conversation exactly when row j
is kept.

### 6.2 Committing W rows in one pass

Every step C1-C7 is independent per row. W rows are one batched pass ([W][10240] through `fc`, norm, 5 x K/V
projection, k_norm, RoPE with each row's own position, store). Nothing chains, the order is free, and rows may be
committed before it is known how many are kept (6.4).

### 6.3 The block pass: what is independent per row, what couples rows

| Steps | Coupling between the 8 rows |
| --- | --- |
| B1, B2, B4, B5, B6, B8, B10, B11, B13, B15, S1, S2, S3 | none: per row, one batched operation over the rows |
| B3, B9, B12, B14 (convolutions) | row i reads row i-1 of the step's INPUT, not of its output: a stencil, all rows in parallel |
| B7 (attention) | row i reads keys and values of rows <= i made in B4-B6 of the same layer: all rows in parallel after B6 |
| layers | layer l needs layer l-1: 5 stages in sequence |
| S5 (scores) | slot e needs the candidate ids of slot e-1 (from S2): all slots in parallel |
| 4.6 (walk) | a chain of 7 steps, each over 16 numbers; if only the path's rows of S5 are computed, S5 joins the chain |

The depth of a block pass does not depend on the number of rows. The only true chain is the walk.

Work that does not depend on the anchor: rows 1..7 enter as the same vector, so in layer 0 `a[1..7]` are equal,
`dA[1..7]` are equal, and `a'[2..7]` are equal (row 1 differs: the row before it is the anchor); q, k, v of rows 2..7
before B5-B6 are one vector. This saves multiply-adds in layer 0 only, no weight bytes.

Several conversations in one pass: stack their blocks; the convolution's row index is the index inside the block
(4.1); each block attends to its own ring.

### 6.4 When only the first k of W rows are kept (k = m + 1 >= 1)

Nothing in the drafter's state has to be restored, provided:

1. A block at p reads context at positions < p only, never "all cells that hold something".
2. The ring is large enough that a write for a position that is later dropped, or for a block row, does not destroy a
   cell that is still inside a window:

| What is written into ring cells | Smallest RC |
| --- | --- |
| only kept rows, after the block has run (block keys outside the ring; Strata) | 2047 |
| the block's own 8 rows at positions p .. p+7 (SGLang's default path; Basalt as well) | 2047 + 8 = 2055 |
| all W window rows before k is known (Basalt) | 2046 + W: 2054 for W = 8, 2062 for W = 16 |

   Derivation of the last line: the next block starts at p + k >= p + 1 and its row 0 reads from p + k - 2047 >=
   p - 2046; the highest write, position p + W - 1, lands on the cell of position p + W - 1 - RC, which must be below
   p - 2046. RC = 2064 (window + 16) covers every case up to W = 16.

The cells of positions p+k .. p+W-1 then hold values of dropped rows or of the old block. They are not read before
they are rewritten: every later block at p'' reads positions < p'' only, and each of those was committed (and so
rewritten) on the way. The block's own results are dropped as a whole; the next block starts from the bonus token
(4.7). What the target must undo for its dropped rows is in specs 02 and 03.

Is that sufficient? Checked by the cross-implementation pass against what the engines do after a window of W rows
of which k are kept:

| Engine | What it does | Agrees with the two conditions? |
| --- | --- | --- |
| llama.cpp | Explicit. After drafting it removes the block's cells (everything above the last committed position); after the target's window it commits all W rows; after acceptance it removes every cell from position p + k on, in both models (`W/llama.cpp-server/tools_server_server-context.cpp:3933`, `4737`, `5013`) | Yes: its cache never holds a cell of a position >= the next anchor, which is condition 1 enforced by deletion. No ring, so condition 2 does not arise |
| Basalt | Implicit. Block rows and all W window rows go through the ring (window + 64 = 2,112 cells); nothing is removed; the next block's upper bound p + k keeps the stale cells out, and its own rows overwrite them (`B/src/models/qwen4exp/decode/dflash2.cpp:600-608`, `713-727`; `B/src/kernels/cuda/gqa_attn.cu`: a row reads positions below its own + 1 when causal) | Yes for both; 2,112 >= 2,062 |
| Strata | The ring holds committed rows only; the block's keys live outside it; a slot is read only if its tag is the expected position (`S/engine/include/strata/core/dflash2.hpp:40-43`, `161`) | Yes; condition 1 is checked per slot instead of assumed |

No engine restores anything else, and 5.5 lists no further state that a rejected row could have changed. Three
conditions that the two above take for granted and an implementation must still meet:

3. The upper bound of a block's reads is its own position, per row: row i reads context below p and block rows
   0..i. A read of "the newest 2047 cells" instead would take in the rejected rows.
4. The commits of the kept rows are complete before the next block's attention reads them. With commits started
   early on a second stream (Basalt's `commit_after`) this is an ordering rule between two streams, not a state
   problem; a block that overtakes them reads the old block's keys at positions p .. p+k-1, which costs
   acceptance and is not detectable from the output.
5. Positions below the point where a conversation was resumed are bounded by `lo`, cleared or tagged (5.4):
   conditions 1 and 2 only protect a ring that this conversation filled itself.

The kept count is also cut where the reply ends (4.7); the rows above the cut are dropped rows like any other.

## 7. Cost per decoded token

Unit of work: one round = one block pass + the commits of the m + 1 kept rows. It emits m + 1 tokens (AL on
average). Weights as shipped (BF16).

### 7.1 Weight bytes read per round

| Part | Bytes | GiB |
| --- | --- | --- |
| 5 drafter layers, all 8 rows | 493,038,080 | 0.4592 |
| - per layer: gate, up, down 75,497,472; q, o 16,777,216; the two kernel projections 4,194,304; k, v 2,097,152; norms and base kernels 41,472 | 98,607,616 | |
| `norm.weight` | 4,096 | |
| `hidden_projection` | 1,048,576 | |
| codebook rows: 7 predecessor + 112 successor rows on the path (full lattice: 97 + 112), 512 bytes each | 60,928 (107,008) | |
| embedding rows of the anchor and the mask | 8,192 | |
| **block pass, drafter's own weights** | **494,159,872** (full lattice 494,205,952) | 0.460 |
| target head, 7 rows (spec 07) | 1,017,118,720 | 0.9473 |
| commit pass: `fc` 41,943,040 + `hidden_norm` 4,096 + 5 x (k_proj + v_proj) 10,485,760 + 5 x k_norm 1,280; read once for all kept rows | 52,434,176 | 0.0488 |
| **round, drafter's own weights** | **546,594,048** | 0.509 |
| **round with the head** | **1,563,712,768** | 1.456 |

`k_proj`, `v_proj` and `k_norm` are in the table twice on purpose: the block pass reads them for its own rows (B4,
B5) and the commit pass reads them again later in the round (C4, C5).

The head is 65% of the round's bytes. The round is 10.5% of one target token's 4.84 GiB without the head and 30.1%
with it. At the measured 272 GB/s: 2.0 ms for the drafter's own weights, 3.7 ms for the head, 5.75 ms together.
One weight read serves 1 or 8 rows alike: a shorter block saves no weight bytes.

### 7.2 Per emitted token

| AL | own weights, MB (10^6 bytes) | with head, MB | time at 272 GB/s, own / with head |
| --- | --- | --- | --- |
| 3.91 (model card: coding, temperature 1.0) | 139.8 | 399.9 | 0.51 / 1.47 ms |
| 4.354 (model card: pooled, temperature 1.0) | 125.5 | 359.1 | 0.46 / 1.32 ms |
| 4.664 (model card: pooled, greedy) | 117.2 | 335.3 | 0.43 / 1.23 ms |
| 8 (every draft kept) | 68.3 | 195.5 | 0.25 / 0.72 ms |

Per accepted draft (m per round, AL - 1 on average) the same bytes are spread over fewer tokens: 187.8, 163.0, 149.2
and 78.1 MB of own weights for the four lines. Per emitted token is the number that sets the speed, because the
bonus token is emitted too.

### 7.3 State and activations per round

| What | Bytes |
| --- | --- |
| ring read by the block (5.3), full window | 10,480,640 |
| ring written by the commits | (m + 1) x 5,120 |
| ring written by the block, if its rows go through the ring | 40,960 |
| taps read by the commits | (m + 1) x 5 x 2048 values: 20,480 per row at BF16, 40,960 at float32 |
| block rows [8][2048] float32, per tensor | 65,536 |
| MLP rows [8][6144] float32, gate and up | 2 x 196,608 |
| head scores [7][248320], if materialised (BF16) | 3,476,480 |

### 7.4 Multiply-adds per round

| Part | Multiply-adds |
| --- | --- |
| block GEMMs: per row and layer 49,283,072 (q 4,194,304; o 4,194,304; k, v 524,288 each; kernel projections 1,048,576 each; gate, up, down 12,582,912 each) x 8 rows x 5 layers | 1,971,322,880 |
| attention with a full window: 8 rows x 16 heads x 2048 keys x 128 x 2 per layer, x 5 | 335,544,320 |
| convolutions, norms, RoPE | below 1e6 per layer |
| head: 7 x 248,320 x 2,048 | 3,559,915,520 |
| `hidden_projection`: 7 x 256 x 2,048 | 3,670,016 |
| selector scores: path only / full lattice | about 30,000 / about 420,000 |
| commit: per kept row `fc` 20,971,520 + 5 x (k + v) 5,242,880 | 26,214,400 x (m + 1) |

About 5.9e9 with the head and 2.3e9 without when one row is kept; 6.1e9 and 2.5e9 when all eight are. The pass is bound by reading weights and by kernel launches, not by
arithmetic: Basalt's pass is about 85 launches (spec 11), which at this machine's 18 us per launch outside a CUDA
graph is 1.5 ms, against 2.0 ms for reading the drafter's own weights.

## 8. Differences seen in llama.cpp, Basalt and Strata

Every row is one of three things: a legitimate optimisation (equivalent, or with the measured size of its
deviation), an engine's own choice or quirk, or a misreading. Rows marked "(cross)" were added or changed by the
cross-implementation pass; its numbers are those of the notes in 4.2, 4.10 and 5.4.

### llama.cpp

| What it does | Optimisation or possible misreading |
| --- | --- |
| Tap = plain mean of the four raw streams at the input of layer id + 1 (`L/src-models/qwen4exp.cpp:344-356`, `507-512`; ids + 1 from `W/llama-cpp-ggml/conversion_qwen.py:986-992`; switched on in `L/common/speculative.cpp:1117-1120`) | **The weaker reading** for this drafter (cross): measured here on real taps it keeps 4.08 instead of 5.26 drafts per block of 7 on code and 0.85 instead of 1.24 on prose (4.2); Basalt measured the same direction. Costs acceptance, never correctness. Spec 01 says llama.cpp reads "the input of layer t"; with the + 1 it is the input of layer t + 1, the same border as Basalt |
| Commit after every target batch with the formulas of 4.2 (`L/src-models/dflash.cpp:242-254`, `349-385`); block layers as 4.3 (`443-557`); causality from the drafter file (`L/common/speculative.cpp:1061-1062`, `1140`) | Same as the reference. The comment "non-causal" at `L/src-models/dflash.cpp:491` is a leftover from DFlash 1 |
| Block = last token + n_max masks, n_max <= 7 (`L/common/speculative.cpp:1681-1689`) | Optimisation: fewer rows for fewer drafts, allowed by 4.9 |
| Selector scores computed in the graph and handed out packed as floats in an output row of the model's width (16 ids + 256 scores per slot, needs width >= 272; `L/src-models/dflash2.cpp:120-213`); walk on the CPU (`L/common/speculative.cpp:1732-1780`) | Plumbing, same formula as S5 |
| Candidates not sorted by score; for sampling the walk goes through them in token-id order with its own generator | Harmless: the same distribution, other tokens for the same random numbers |
| `--spec-draft-p-min`: stop the walk when the best candidate's share of the path row's softmax falls below it; n_min: drop short drafts (`L/common/speculative.cpp:1732-1787`) | Optimisation (policy): fewer rows verified in vain. Worth measuring here |
| When sampling: by default greedy walk, and a draft is kept if the target's sampler draws the same token; with `--spec-draft-sampling probabilistic` the token-by-token rule of 4.8 (`W/llama.cpp-server/common_sampling.cpp:744-819`). No block verification | Own choice, exact in both forms. The model card's AL at temperature 1.0 used block verification, so llama.cpp's AL will be lower than the card's |
| Window mask: hidden iff query position - key position >= 2048 (`W/llama.cpp-dflash/src_llama-hparams.h:569-581`) | Same bound as B7 |
| Converter: optional `mask_embedding.pt` replaces the mask row (`W/llama-cpp-ggml/conversion_qwen.py:1039-1071`); codebooks cut to the vocabulary (`1110-1116`) | Not relevant for this checkpoint |
| (cross) Arithmetic: the whole graph in float32, no BF16 anywhere; the drafter's cache FP16 for context cells and for the block's rows | Legitimate: against float64, h moves by 0.02% (largest 0.04%) on real taps and the kept drafts do not change (4.10). It is nearer to exact arithmetic than the reference itself |
| (cross) Step order and constants of the block, read again line by line against 4.3: norm, kernel projection, side 0, q/k/v, per-head norm, RoPE, attention with scale 1/sqrt(128), o, side 1, add, norm, MLP half, final norm; RoPE pairs (d, d + 64); epsilon inside the square root; kernel-projection output index side * 256 + tap * 128 + group (`L/src-models/dflash.cpp:443-557`, `L/src-models/dflash2.cpp:53-116`) | Same as 4.1-4.3. The graph can also scale the embeddings and norm the anchor's embedding; both are switched by the drafter file and absent for this checkpoint (`dflash.cpp:122-123`, `449-450`) |
| (cross) Selector: gate = hidden_projection @ h, score = successor . (predecessor * gate) + head value, in float32 (`L/src-models/dflash2.cpp:120-213`); the walk takes the first of equal scores in candidate order (`L/common/speculative.cpp:1732-1780`) | Same as S3-S5 and 4.6. Because its candidates are not sorted, "first" can be another token than in an engine with sorted candidates when two path scores are exactly equal |
| (cross) Computes the head for every block row, the anchor's row included | Not an error: the anchor's row is not used. One row of head work more than needed |
| (cross) Rollback by deletion: block cells removed after drafting, all window rows committed after the target's pass, cells from the first dropped position on removed after acceptance (6.4) | Same result as 6.4 without relying on overwrite order |
| (cross) Acceptance stops at a draft the target confirms as an end-of-generation token (`W/llama.cpp-server/common_sampling.cpp:716`) | Required for correctness of the reply's end; was missing in 4.7 and is added there |
| (cross) Rows of an image whose embeddings all share one position are not committed; the drafter's context has a gap there (`L/common/speculative.cpp:1185-1226`) | Own choice for vision prompts. It shows that llama.cpp's positions for image rows are not the token index (question 7) |
| (cross) A target that cannot drop single rows restores a checkpoint and decodes the kept tokens a second time (5.5) | Target-side cost; equal cells are written twice |

### Basalt 0.7.1

| What it does | Optimisation or possible misreading |
| --- | --- |
| Tap = mixed rows of the attention read of layer id + 1, float32 (`B/src/models/qwen4exp/decode/verify/record_layer.cpp:240-244`, `B/src/models/qwen4exp/prefill/layer.cpp:106-131`, `B/include/basalt/models/qwen4exp/decode/dflash2.hpp:4-5`) | This spec's C0, backed by its measurement. Comments in `B/include/basalt/models/qwen4exp/decode/verify.hpp:408-409`, `B/include/basalt/models/qwen4exp/prefill/prefill.hpp:82-83` and the converter's "completed outputs" still describe the older stream mean: **possible misreading** if followed |
| Stores `fc`, q, k, v, o, gate, up, down as Q8_0 (8-bit, one FP16 scale per 32 values), everything else BF16 (`B/tools/convert/dflash2_attach.py:3-7`, `45-53`); the loader also takes NVFP4 planes for q, k, v, o and the MLP (`dflash2.hpp:16-17`) | Optimisation: a pass reads about 295 MB of matrices instead of 494 MB (spec 11). Changes drafts, never output. Its effect on AL was not measured on an engine; (cross) emulated in numpy on real taps, Q8_0 for these eight kinds of matrix moves h by 0.9% and keeps 5.23 instead of 5.26 drafts per block on code, 1.24 in both cases on prose (4.10) |
| GEMM outputs and the residual float32, GEMM inputs BF16, rings FP16 with window + 64 cells (`B/src/models/qwen4exp/decode/dflash2.cpp:700-760`, `B/src/kernels/cuda/gqa_attn.cu:72-73`, `195-197`) | Optimisation. Consistent with 4.10: rows need the range of float32 / BF16, keys and values fit FP16 |
| (cross) Attention on tensor cores: the query is multiplied by log2(e) / sqrt(128) and rounded to FP16, keys and values are the FP16 cells, scores accumulate in float32, the softmax is 2^x in float32, the weights are rounded to FP16 before they multiply the values, the sum accumulates in float32 (`B/src/kernels/cuda/gqa_attn.cu`) | Legitimate: with BF16 inputs and FP16 cells it moves h by 0.3% (largest 0.6%) on real taps; with the Q8_0 matrices on top 0.9% (largest 1.8%); kept drafts unchanged within noise (4.10). The reference's own BF16 rounding moves h as much |
| (cross) Norms in float32 with the epsilon inside the square root; RoPE angle = float32 position times a float32 table of inverse frequencies, pairs (d, d + 64); the norm kernel returns the float32 row and its BF16 copy for the next GEMM (`B/src/kernels/cuda/window_gemm.cu`, `B/src/kernels/cuda/dense_ops.cu:522-664`) | Same formulas as 4.1 |
| (cross) Selector: product predecessor * gate in float32, then fused multiply-add with the successor row; path score = head value + bilinear term; first of equal scores; candidates sorted best first (`B/src/kernels/cuda/dense_ops.cu:684-800`) | Same as S5 and 4.6 |
| (cross) The block's own keys and values are written into the ring at positions p .. p+7 and read from there (`dflash2.cpp:716-727`) | Optimisation: one attention kernel for context and block; needs the ring slack of 6.4 |
| (cross) No lower bound on reads and rings that are never cleared (5.5) | **Quirk**: after a resume in a slot whose ring holds another conversation, foreign cells are attended. Never wrong output; measured cost against a proper bound 0.3 to 0.4 drafts per block right after the resume (5.4). The dense models' path of the same engine has the bound (`B/src/dense/forward.cpp:1434`) |
| (cross) Prompt chunks commit only their last rows, at most a window's worth per chunk (`B/src/models/qwen4exp/serve/qfn_read.cpp:307-310`) | Optimisation, equivalent: older positions can never be read (5.3) |
| Commits all rows of a window before the kept count is known (`commit_after`, `B/src/models/qwen4exp/serve/qfn_solo.cpp:79-154`) | Optimisation: overlaps the commit with the target's head; needs the ring slack of 6.4 |
| Head for the candidates: 16 best per row straight from the int8 head without materialising logits; with a draft vocabulary only the listed tokens plus 1,024 context rows are scored (`dflash2.hpp:11-23`) | Optimisation against the 0.95 GiB head read; a candidate outside the scored rows is lost (specs 07, 11) |
| Uses raw head scores, notes they stand in for log-probabilities (`dflash2.hpp:12-13`) | Same as the reference (4.4) |
| The walk also returns each draft's share of its row's softmax; a policy shortens or skips drafts with it | Optimisation (policy); calibration in spec 11 |
| (cross, corrected) Sampling: for this model the walk is always greedy and acceptance is sample-and-match: the target's sampler draws its token for every window row, drafts are kept while they equal the draws (`B/src/models/qwen4exp/decode/dflash2.cpp:665-788`: the walk's draw settings are left at temperature 0; `B/src/program/serve/session_engine.cpp:984-1035`). The earlier text of this row (drafts drawn from softmax(scores / T) with the token-by-token rule for unseeded requests) describes Basalt's dense models (`B/docs/precision/qwen38-27b.md:125-139`), not this path; the kernel can draw, nothing asks it to | Own choice, exact, reproducible with a seed. Neither the token-by-token rule nor block verification exists here: a possible gain to measure (question 4) |
| (cross) A window is not always one block of this drafter: a prompt-lookup proposal (tokens copied from the conversation) can take the window when the policy expects more from it, and the engine has a second drafter (MTP, chains of up to 16); the request record counts the drafts of every source per window (`B/src/program/serve/session_engine.cpp:925-942`, `B/src/program/serve/decode_loop.hpp:226-227`, `B/include/basalt/models/qwen4exp/decode/mtp.hpp:45`) | Other draft sources beside this spec. Basalt's "drafts kept" per request is not this drafter's number alone: the record of the code reply of 4.2 (86 kept of 93 offered in 96 tokens, so at most 10 windows) is more than 7 drafts per window. Which source served it was not traced; do not compare such records with the table in 4.2 |
| A resumed conversation drafts from a shorter context (`B/docs/changelog/0.7.0.md`) | Accepted loss instead of stored rings (5.4). (cross) True for a fresh ring; with a reused ring see the row on the missing lower bound |
| The pass is about 85 kernel launches, not a CUDA graph (spec 11) | Not an optimisation on this machine (7.4) |

### Strata

| What it does | Optimisation or possible misreading |
| --- | --- |
| Its DFlash 2 drafter belongs to another target (width 2560, taps after layers 5, 15, 25, 35, 45; `S/engine/include/strata/core/dflash2.hpp:1-16`) | Same architecture, other numbers: nothing of its constants applies here |
| Tap = mean over the four streams of the completed layer's output (`S/engine/src/core/verify.cpp:2969-2981`, `S/engine/include/strata/kernels/dflash2.hpp:106-113`) | The stream-mean reading, as llama.cpp. Whether it is right for its own drafter is unknown; for this drafter see 4.2 |
| The ring holds only committed rows, the block's keys stay outside; 2064 cells (`dflash2.hpp:40-43`) | Optimisation in state handling: nothing to roll back (6.4, first line) |
| One CUDA graph per number of context rows (1..8) holding commit + block | Optimisation: removes the launch cost of 7.4 |
| Logs the c rows (C3) to rebuild keys and values when a conversation is resumed | Optimisation for 5.4 |
| (cross) Tags every ring slot with epoch and position; a slot is attended only if its tag is the position expected there (`S/engine/include/strata/core/dflash2.hpp:161`, `260`) | The robust form of `lo` and of condition 1 of 6.4: a stale or foreign cell cannot be read at all. Costs one compare per cell |
| (cross) Its kernels describe the block's attention as not causal (`S/engine/include/strata/kernels/dflash2.hpp:4`) | Its drafter's setting. Nothing to copy: this checkpoint is causal (4.9), as llama.cpp and Basalt read from its file |
| Pack with Q8_0 projections, optionally 4-bit codebooks | Byte optimisation; the codebook rows of a pass are 60 KB, so 4-bit codebooks save memory, not time |

### Inside the reference itself

SGLang has more than one path for some steps; they differ in rounding, not in formula: the convolution (one float32
accumulation with one rounding on CUDA, per-operation BF16 in eager training code, 4.1); the RMS norm (compiled
kernels on CUDA, a float32 PyTorch path otherwise, 4.1); q/k norm and RoPE (on CUDA a fused table kernel for block
rows and a separate norm plus the rotary module's kernel for context keys, so a block key and a context key of the
same position do not even share their rounding; a BF16 PyTorch fallback; 4.1); where the block's keys and values
live (in the cache at the block's positions, or outside it on one backend, `G:dflash:1890-1896`); the order of equal
logits in S2. Training and serving differ the same way: the training code's norm, rotation and convolution round at
other places than the serving kernels (4.1).

## 9. Open questions

1. **Which 2048 values are a tap?** Mixed rows of the next layer's attention read (C0, Basalt, measured there) or
   the mean of the raw streams (llama.cpp, Strata). Settled by: the source of `radixark/sglang-day0-qwen4` at
   e5465283 (the capture in its Qwen4 model file), or on this machine by running the same greedy requests with both
   taps and comparing AL with the model card (4.66 pooled, 4.8 to 4.9 on its coding sets).
   **Largely settled by the cross-implementation pass**: on real taps mixed keeps more drafts than the stream mean
   on both replies tried (4.2), and with mixed the loop of 4.7 emits 5.94 tokens per round on the code reply,
   above the card's 4.8 to 4.9 for coding sets and far from a broken drafter. Still open: whether a third reading
   exists that is better than both (the fork's source would say), and the same comparison on more than two replies.
   A weak hint from public code: the newer public SGLang describes its capture hook as collecting "the attention's
   compute-input rows" of the flagged layer (`W/sglang-main/src/python/sglang/srt/layers/layer_boundary/stage.py:184-186`);
   its Qwen4 layers still do not pass the collector on (`W/sglang-main/src/python/sglang/srt/models/qwen4_exp.py:1935-1948`,
   `2412-2418`). For a hyper-connection layer the compute input of the attention is the mixed row.
2. **No formula here was compared with a PyTorch run.** Settled by: a dump from SGLang for one round (taps of a few
   positions, anchor, h, candidates, scores, drafts), or indirectly by the engine reaching the model card's AL.
   Until then the float reference built from this file is checked against the vectors of 4.11. Since the
   verification pass those vectors are also produced by a hand transcription of the training code (end of this
   file), which removes most of the risk of a misread formula in 4.1-4.6. It does not touch the risk in the taps,
   in the reference's rounding or in the serving loop.
3. **How much precision do the drafts need?** BF16 rounding between steps moved h by 13 to 26% in my emulation with
   made-up context (4.10); Basalt runs Q8_0 projections and FP16 rings and reports 97% of drafts kept on structured
   output. Not known: the effect of float32 against BF16 rows, of rounded weights (Q8_0, FP4), of FP16 rings and of
   the taps' precision on AL for our requests. Settled by: the comparison of 4.10 on real taps once the target
   reference exists, and AL per variant on the engine.
   **Mostly answered by the cross-implementation pass** (4.10): on real taps FP16 cells, BF16 GEMM inputs, FP16
   attention operands, Q8_0 matrices and the reference's BF16 rounding each move h by less than 2% and none changes
   the kept drafts beyond noise on two replies. Still open: FP4 planes for the drafter's matrices, an int8 head for
   the candidates, the taps' own precision (they were float64 taps rounded to float32), and long contexts.
4. **Which acceptance rule when sampling?** Block verification (the card's 4.35), token by token, or
   sample-and-match (reproducible with a seed). Settled by: AL of the three rules on the same recorded rows
   (drafts, q, target logits) of real requests. Neither engine on this machine runs block verification, and
   Basalt's Qwen4 path runs sample-and-match only (section 8), so there is no local number for the other two rules.
5. **Arithmetic inside the reference's attention backend**: the dtype of scores and softmax in the backend the
   model card's launch uses on NVIDIA. Which backend that is was not traced, and its kernels are in compiled
   libraries. The window bound per row is no longer open: the training mask
   (`F:modeling/draft/layers/attention/masks.py:293-322`), the serving cache's window read
   (`srt\mem_cache\kv\alloc\id_space.py:303-326`: every query is masked to its own window), llama.cpp and Basalt
   agree. A block kernel of the reference for another configuration states the same rule and takes the softmax in
   float32 (`kernels\ops\attention\dflash_block_splitkv.py:66-91`); that kernel is for non-causal blocks over an FP8
   context cache, so it is not this checkpoint's path. The bound matters only beyond 2040 tokens of context and for
   at most 7 of the oldest positions; with 2100 made-up context positions a bound per block instead of per row moved
   h by 0.4 to 8% (`test_real_window.py` of the verification). Settled by: reading the chosen backend, or the dump
   of question 2.
6. **Is the local target checkpoint the revision the drafter was evaluated with** (7d83fac3; its embedding row
   248077 and head are the drafter's input and output)? The folder records no revision. Settled by: comparing the
   shards' hashes with the repository's file list at that revision.
7. **Positions when the prompt holds images.** The drafter rotates by the token index (4.1). Whether the target's
   positions for image tokens equal the token index was not traced; text-only requests are not affected. Settled
   by: the vision part's spec. From the cross-implementation pass: llama.cpp gives all rows of an image one
   position and then leaves those rows out of the drafter's context (section 8), so in that engine the positions
   are not the token index; how the reference and Basalt number them was not traced.
8. **Does the next block ever overtake the commits of the kept rows?** (New, condition 4 of 6.4.) In an engine
   that commits on a second stream this is a race that the output cannot show: only the share of kept drafts
   drops. Settled by: a test that compares the cells a block read with the cells of 5.3, not by reading drafts.

## Verification (source check)

Done on 2026-12-07 by a second engineer who assumed this file was wrong. CPU only, numpy only, nothing of the
references was run. All scripts are in `<ref>\scratch\08-dflash2-verify\`; the file as it was
before this check is `08-dflash2.before-verify.md` there.

### What was checked and how

1. **Independent derivation.** Before reading sections 4 to 6, the forward pass was written down from the
   training code (SpecForge 9d585d67: RMS norm, rotary tables and their application, the dynamic convolution,
   attention with repeated KV heads, the dense mask with context and blocks, the layer, the fusion of the taps,
   the candidate selector) and from the serving code (SGLang c19e9c7d: context K/V, grouped convolution, score
   lattice, walk, acceptance, the rejection-sampling kernel). Then the two were compared with the spec.
2. **Two implementations.** `spec_impl.py` is written from this file's text only, in decode form (commit into a
   ring, block of 8). `ref_impl.py` is a hand transcription of the training code in full-sequence form (context
   and blocks in one sequence, mask from position distances) and of the serving code's selector and walk.
3. **Random model** (`test_random.py`, 1.3 s, passes): N 32, 2 layers, 4 query heads, 2 KV heads, window 6,
   block 4. rms, rope and the convolution equal both sources. A decode loop with partial acceptance (0 to 3 kept,
   6 seeds, 14 rounds, ring wrapping) equals one full-sequence call: worst relative error 6.8e-15. Commit equals
   the serving code's context K/V (7e-16). Scores, greedy walk and sampled walk (temperature 0.3, 1.0, 2.5) are
   equal token for token. The ring sizes of 6.4 are exact and one cell less is wrong, for all three ways of
   writing rows. The `lo` rule of 5.4 was tested with a cut-back.
4. **Mutations** (`test_mutations.py`, 2.8 s): 18 single wrong details in `spec_impl.py` (window per block or off
   by one, KV head `h % 2`, block not causal, convolution tap or kernel from the wrong row, kernel_projection
   layout swapped, rotation direction, interleaved pairs, rotation on values, no k_norm, context through the input
   norm, tap order, silu on the wrong branch, missing residual, block positions shifted) are each detected with a
   relative error of 1 or more. Epsilon outside the square root changes 4e-6 only.
5. **Real weights** (`test_real.py`, 4.5 s, passes): tensors read by header offset from `model.safetensors` and the
   target's embedding and head. Spec text and transcription agree to 1.2e-13 at every stage of all 5 layers.
   Every number printed in 4.11 was reproduced (largest deviation from the printed digits 3.2e-6), including both
   candidate lists, the scores and the greedy walk.
6. **Real weights, window** (`test_real_window.py`, 22 s, passes): 2100 made-up context positions committed one by
   one into a ring of 2064 cells, block at position 2100, against the full-sequence transcription: 1.5e-14 on h.
   The training mask gives each row its own first visible position p + i - 2047 and 2048 keys.
7. **Sampling** (`test_sampling.py`, 2.2 s, passes): the rules of 4.8 written from the spec text make the same
   decision as a transcription of the kernel in every one of about 300,000 rounds, for both rules, and the
   emitted tokens have the target's distribution (chi-square 21 and 17 at 26 degrees of freedom on a toy chain).
   With P of the wrong row in the residual mass the same test fails (chi-square 20,790).
8. **Constants and tensors** (`stats.py`, `tok.py`): every row of section 2 against `config.json`; every name,
   shape, byte count and offset of section 3 against the file header; the statistics of 3.1 to 3.3 recomputed;
   the tokenizer facts read from the vocabulary files.
9. **Rounding** (`bf16_emul.py`, `f32_gemm.py`): the value ranges of 4.10 and a second BF16 emulation; the float32
   tolerance of 4.11.
10. **Citations.** Every `F:`, `G:`, llama.cpp, Basalt and Strata citation was opened at the given lines.
11. **Section 7.** All byte and operation counts recomputed from the shapes.

### Result

The formulas of 4.1 to 4.8, the decode form (5) and the ring sizes (6.4) are right: no wrong shape, axis, order or
constant was found in them. The errors were in what the reference does about number formats, in one buffer rule,
in config and tokenizer statements, in two citations and in tolerances.

### Changes made, with the evidence

1. **4.1, 4.3 (B5, B6), 4.10: q/k norm and rotation.** The file described the PyTorch fallback (BF16 arithmetic) as
   what the reference does. On CUDA the default is one fused kernel for the block rows: norm in float32, round to
   BF16, rotate in float32 with a float32 table, round to BF16 (`G:dflash:453-459`, `555-584`,
   `kernels\ops\attention\table_qk_norm_rope.py:62-102`). Context keys take another path (`G:dflash:644-653`,
   `G:rope:458-480`). The three paths are now listed, and the float32 list of 4.10 includes the rotation.
2. **5.4: `lo` after a cut-back.** Was `lo = max(lo, p_old - RC)`. That is right only if nothing beyond the kept
   rows was written. With block rows or window rows in the ring, positions up to p_old + 7 have overwritten older
   cells. Now `lo = max(lo, hw + 1 - RC)` with hw the highest position ever written. Evidence: the lo test of
   `test_random.py`. 5.3: "never read again" now says "unless the context is cut back".
3. **3.3: the mask token.** The file said no tokenizer knows id 248077. The native tokenizer names every id
   248077..248319 `<|reserved_token_<id>|>` (`tokenization_qwen4.py:60-66`) and encodes that text to the id where
   special tokens are allowed (`:169`). No file has a token named `<|MASK|>`; that string is a constant of the
   exporter (`F:checkpoint/formats/sglang/converters.py:261`). Added: SGLang can also take the mask row from a
   separate `mask_embedding.pt` (`G:worker:1972-2032`); this checkpoint ships none.
4. **Section 2: `use_sliding_window`, `max_window_layers`.** They were listed without a warning. They are exporter
   constants (`converters.py:142-144`) the reference never reads; it takes the window from `layer_types` alone
   (`G:dflash:334-357`). Read with their Qwen2 meaning they would switch the window off. `sliding_window` 2048
   counts the query itself; the reference stores 2047 (`G:dutil:424-441`).
5. **4.6: temperature 0.** Missing. The reference turns a temperature below 1e-6 into top_k = 1
   (`srt\sampling\sampling_params.py:259-262`), so the greedy rule applies.
6. **Section 9, question 5.** It still asked whether the window is per row or per block. Per row is now sourced
   (training mask `F:modeling/draft/layers/attention/masks.py:293-322`, serving cache
   `srt\mem_cache\kv\alloc\id_space.py:303-326`, llama.cpp, Basalt) and measured (a bound per block moves h by 0.4
   to 8%). What stays open is the backend's arithmetic.
7. **4.11 tolerance and 4.10 range.** "1e-4 relative" for a float32 implementation was too tight: measured 1e-5 to
   2e-5 of h's RMS, single entries up to 4e-4, f[1][1] up to 5e-3 (`f32_gemm.py`). The range of `un` was given as
   3 to 7; measured 3.6 to 15.0 (`bf16_emul.py`). A second BF16 emulation's numbers were added.
8. **Citations.** llama.cpp's converter: mask embedding at `1039-1071` (was 1038-1071 for both facts), codebook cut
   at `1110-1116`.
9. **3.2: zero rows.** The count came from a sample. Exact: 5,060 of 248,320 successor rows are zero (4,808
   ordinary ids and 252 of the 276 ids from 248044 up, 248077 among them); no predecessor row is. Ordinary
   embedding rows have RMS 0.012, not 0.0117.
10. **4.1 rms.** Added that the reference has three paths (PyTorch, compiled CUDA kernel `G:norm:553-701`, training
    code with BF16 before the weight multiply `F:modeling/draft/layers/norm/rms.py:46-56`) and that epsilon moves
    the first norm of a mask row by 0.6% (embeddings are small and unscaled).
11. **3.1.** Added that the exported tensors are the training parameters renamed, values unchanged
    (`converters.py:411-426`), which is what makes the training code a valid reference for the formulas.
12. **Section 7.** 7.1 says that k_proj, v_proj and k_norm are counted twice on purpose; 7.2 gives bytes per
    accepted draft; 7.4 gives the totals for one and for eight kept rows. No number was wrong.
13. **Section 8.** "Inside the reference itself" now lists the rounding differences between its own paths.
14. **Header and question 2.** State what this check covered and what it did not.

### What could not be verified

1. **The taps (C0).** Whether tap T is the mixed row that layer T+1's hyper-connection reads (Basalt) or the mean
   of the streams (llama.cpp, Strata). The drafter was trained with a fork of SGLang (`radixark/sglang-day0-qwen4`
   at e5465283, named by the model card) that is not public: the repository answers 404 and the commit is not in
   the public network. The public code at the pinned commit does not capture taps in the Qwen4 layers
   (`srt\models\qwen4_exp.py:1926-1938`, `2021-2043`). For "mixed" speak Basalt's measurement (53% to 97% of
   drafts kept), its source comment and SpecForge's description of a tap as "layer k's output, read as layer
   k+1's input" with the target's hidden width. This is the largest risk in this file.
   (Since then measured on real taps by the cross-implementation pass: mixed is the better reading; note in 4.2.)
2. **No run of the reference.** There is no PyTorch here. "Reference" in the tests means a numpy transcription of
   its source by hand. Both implementations were written by the same person, so a shared misreading is possible;
   the reproduction of 4.11, which the first author computed independently, speaks against it.
3. **Rounding of the reference.** BF16 between steps moves h by up to about a quarter on made-up context (4.10;
   on real taps by less than 2%, table added there by the cross-implementation pass).
   Which path (fused kernel, compiled norm, attention backend, softmax number format) the model card's launch
   uses was not traced; the kernels of flashinfer and sgl-kernel are compiled libraries.
4. **Sampling.** 4.8 was checked against a transcription of the kernel and for its distribution, not against a
   running server. The seeds and the random stream of the reference were not looked at; an engine's sampled
   output will not match the reference's token for token.
5. **The checkpoint's revision** (question 6) and **image positions** (question 7).
6. **Basalt, Strata and llama.cpp** (section 8) were read, not run. Acceptance figures quoted from them and from
   the model card are theirs.

## Verification (cross-implementation)

A second, independent check through another lens: not the PyTorch code again, but the two engines that run this
drafter on this machine and produce good text, llama.cpp (`L/`, with the server files under `W/llama.cpp-server/`)
and Basalt 0.7.1 (`B/`), and Strata (`S/`) where it has the part. Everything was read, nothing of theirs was run;
no GPU and no server was used. Numbers come from numpy on the CPU; scripts and outputs are in
`<ref>\scratch\08-dflash2-cross\` (the file as it was before this pass:
`08-dflash2.before-cross.md` there).

### What was compared

| Spec | llama.cpp | Basalt 0.7.1 | Verdict |
| --- | --- | --- | --- |
| C0, the taps | mean of the four streams at the input of layer id + 1 (`L/src-models/qwen4exp.cpp:344-356`, `507-512`) | mixed rows of the attention read of layer id + 1 (`B/src/models/qwen4exp/decode/verify/record_layer.cpp:240-244`, `B/src/models/qwen4exp/prefill/layer.cpp:106-131`) | They differ. Decided by numbers: the spec's reading (mixed) is the better one |
| C1-C3: `fc`, hidden_norm | `L/src-models/dflash.cpp:242-254`, `349-385`, float32 | `B/src/models/qwen4exp/decode/dflash2.cpp:553-598`: taps to BF16, Q8_0 GEMM to float32, float32 norm | Same formula; number formats in 4.10 |
| C4-C7: keys and values of a position | same lines; cache FP16 | `kv_project`, then `B/src/kernels/cuda/dense_ops.cu:522-664`: per-head norm, RoPE, FP16 cell `position mod cap` | Same formula, same order (k_norm before RoPE, values untouched) |
| B0: block input | the target's embedding rows, unscaled for this file | the target's embedding rows | Same |
| B1-B3, B9-B12, B14: norms and convolutions | `dflash.cpp:443-557`, `L/src-models/dflash2.cpp:53-116` | `dflash2.cpp:665-788`, `dense_ops.cu:666-682` | Same: one projection per sublayer from the normed input, side 0 before, side 1 after, row 0 has no row before it, both taps and both sides indexed as 3.2 |
| B4-B7: attention | per-head norm, RoPE, scale 1/sqrt(128), causal and window mask from the drafter file | `dense_ops.cu:522-664`, `B/src/kernels/cuda/gqa_attn.cu:112-116`: row i reads positions max(0, p+i-2047) .. p+i | Same bound per row and same causal rule. Basalt has 0 where the spec has `lo` (5.5) |
| B8, B13, B15 | same graph | same pass | Same |
| S1-S2: candidates | the target's head on every block row, 16 best, not sorted | 16 best from the int8 head, sorted | Same formula; order and head precision differ (section 8) |
| S3-S5, 4.6: selector and walk | `dflash2.cpp:120-213`, `L/common/speculative.cpp:1630-1790` | `dense_ops.cu:684-800` | Same formula; both take the first of equal scores |
| 4.7: loop and acceptance | `W/llama.cpp-server/tools_server_server-context.cpp:3856-3962`, `4737`, `4925-5013`, `W/llama.cpp-server/common_sampling.cpp:696-830` | `B/src/models/qwen4exp/serve/qfn_solo.cpp:79-245`, `B/src/program/serve/session_engine.cpp:984-1035` | Same loop. The spec lacked the cut at the reply's end |
| 4.8: sampling | sample-and-match by default, token by token on request | sample-and-match only | The spec's row on Basalt was wrong |
| 5, 6: state and rollback | cache by position, rollback by deletion | rings per slot, rollback by overwrite | 6.4 holds; 5.5 lists the state; one quirk in Basalt (no lower bound) |

Strata was read for the parts it has: ring of committed rows, slot tags, the log of c rows, its tap reading
(`S/engine/include/strata/core/dflash2.hpp`, `S/engine/include/strata/kernels/dflash2.hpp`). Its drafter belongs to
another target, so only its state handling carries over.

### What was computed

1. **A third implementation gives the vectors of 4.11** (`dfl.py`, `check_411.py`): the block written from
   llama.cpp's graph and Basalt's kernels, batched over anchors as an engine would, float64. Every row of the
   table in 4.11 is reproduced; the largest relative deviation is 1.5e-5 (in `(r + z)[7]` after layer 4 and
   `h[7]`), candidates, head values, scores and the greedy walk are identical. Run time 6 s.
2. **Real taps** (`tgt_taps.py`): a float64 numpy forward of the 40 target layers (the model of
   `<ref>\scratch\01-forward\forward_all.py`) over two recorded Basalt requests at temperature 0,
   prompt plus 96 reply tokens each; saved at the input of layers 20, 24, 28, 32, 36 the mixed rows of the
   attention read and the plain mean of the four streams. The numpy target's first choice is the recorded next
   token at 95 of 96 reply positions (code) and 89 of 96 (prose). Run time 2 to 9 minutes per reply, so this is an
   experiment, not a test.
3. **Which taps** (`accept.py <reply> f64 mixed,mean`): table in the note of 4.2.
4. **Number formats** (`accept.py <reply> f64,llama,basalt,basalt_q8,ref mixed`): table in 4.10.
5. **Resume without cells** (`accept.py code f64 mixed resume`): table in 5.4. A first version of this experiment
   put the conversation's own cells into wrong ring slots and changed nothing at all, which is the reason for the
   sentence in 5.1 that the cell index carries no information.

### Changes made, with the evidence

1. **Section 8, Basalt, sampling: wrong for this model.** The file said that Basalt draws drafts from
   softmax(scores / T) for unseeded requests and uses the token-by-token rule. That is the dense models' path
   (the cited `B/docs/precision/qwen38-27b.md`). In the Qwen4 path the walk's draw settings are never set, so the
   walk is greedy, and acceptance compares each draft with the token the target's sampler drew
   (`B/src/models/qwen4exp/decode/dflash2.cpp:665-788`, `B/src/program/serve/session_engine.cpp:984-1035`;
   `B/docs/precision/qwen4-35b-a3b.md` says nothing else). Row replaced; 4.8's last bullet and question 4 follow.
2. **4.7: the cut at the end of the reply was missing.** Greedy acceptance alone counts drafts behind an
   end-of-generation token. llama.cpp stops there (`W/llama.cpp-server/common_sampling.cpp:716`). Paragraph added.
3. **C0 (4.2), header item 1, question 1: measured instead of cited.** Mixed against stream mean on real taps:
   5.26 against 4.08 drafts kept per block of 7 on code, 1.24 against 0.85 on prose, both differences outside their
   bootstrap intervals. The formula of C0 is unchanged; its status changed from "follows Basalt" to "measured
   here"; the sentence that the engine must export both readings is gone.
4. **4.10 and question 3: rounding matters far less than the file said.** The 13 to 26% for BF16 rounding came
   from made-up context. On real taps: 0.02% (llama.cpp's formats), 0.3% (Basalt's), 0.9% (Basalt's with Q8_0),
   0.7% (the reference's), no change in kept drafts. Table added; the old numbers stay, marked as what they are.
5. **5.4 and new 5.5: hidden state.** Listed what each engine carries. Found: Basalt's rings are never cleared and
   its reads have no lower bound, so the changelog's "drafts from a shorter context" is only true for a fresh
   ring; Basalt's context rows of the draft vocabulary make drafts depend on earlier requests; llama.cpp's walk
   keeps a random generator per sequence. Measured what a resume costs and that zero cells are harmless while
   foreign cells are not.
6. **6.4: rollback.** The two conditions are sufficient for all three engines; three conditions they take for
   granted are now written down (upper bound per row, commits before the next block reads, positions below a
   resume point). llama.cpp's explicit sequence and Basalt's implicit one are described.
7. **Section 8.** llama.cpp: arithmetic and cache formats, the selector's tie rule, the unused head row, rollback
   by deletion, the end-of-generation cut, image rows left out, the second pass after a checkpoint. Basalt: the
   attention's number formats, norm and RoPE arithmetic, the selector kernel, block rows through the ring, the
   missing lower bound, prompt chunks committing only their last rows, other draft sources in its counters.
   Strata: slot tags; its block is not causal. The tap row of llama.cpp now carries the measured numbers.
8. **Header item 2.** Basalt's acceptance rates are not a clean witness for this drafter (its counters mix draft
   sources: 86 kept drafts in 96 tokens cannot come from windows of 7).
9. **Question 7 and new question 8.** llama.cpp's handling of image rows; the race between early commits and the
   next block.

Checked and found right, no change: the index layout of `base_kernel` and `kernel_projection`; the KV head of a
query head (h // 8); RoPE pairs and direction; the scale 1/sqrt(128); the epsilon inside the square root; the
window bound per row; causality inside the block; unscaled embeddings; one projection for both sides of a
convolution; convolution before the residual add; the selector formula and the walk; the ring sizes of 6.4
(Basalt has 2,112 cells where 2,062 are needed); the context of a block ending before the anchor.

### What remains uncertain

1. **The taps are decided by acceptance, not by source.** Two replies of 96 tokens, overlapping blocks. A third
   reading that beats both cannot be excluded without the fork's source. The stream mean also drafts usefully, so
   acceptance is a soft witness.
2. **The experiment's target is float64 numpy**, checked against Basalt's tokens only (95 of 96, 89 of 96). The
   seven prose positions where it prefers another token were not looked into; they count as rejected drafts in
   every line alike.
3. **Contexts were short** (at most 134 positions). The window bound, the ring wrap and anything else that needs
   more than 2047 positions was read in the engines, not exercised.
4. **Number formats were emulated at the places listed in 4.10**, with the same taps and the exact head in every
   line. Basalt's int8 head and 4-bit planes, llama.cpp's quantised target and the reference's real kernels were
   not emulated.
5. **Basalt's race-freedom** between its early commit and the next block (condition 4 of 6.4) was not traced
   through its streams and events, and which draft source served the recorded code reply was not traced.
6. **Sampling** (4.8) was compared by reading only: llama.cpp's token-by-token rule matches the formula, block
   verification exists in neither engine, and no sampled run was made.
