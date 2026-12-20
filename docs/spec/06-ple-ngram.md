# 06 - PLE block and the n-gram embedding table

Written 2026-12-07 from the PyTorch model code, compared with llama.cpp, Basalt 0.7.1 and Strata, and checked
against the checkpoint's bytes with numpy on the CPU. **verified** marks what was recomputed from the checkpoint.
What could not be settled is in section 9. Nothing here was run against PyTorch itself (there is no torch on this
machine): the numeric examples come from an own numpy model of the formulas below.

Source-checked 2026-12-07 by a second engineer: every step was derived again from the PyTorch code and recomputed
with independent scripts. Section 10 lists what was checked, what was changed and what stays unverified.

Cross-checked 2026-12-07 by a third engineer against the code of llama.cpp, Basalt 0.7.1 and Strata, step by step
(section 11). No formula changed; statements about the engines were corrected and the state and rollback notes of
sections 5 and 6 extended.

| tag | source |
|---|---|
| `M` | `<ref>/transformers/qwen4_moe/modeling_qwen4_moe.py` - ground truth (`qwen4_exp/modeling_qwen4_exp.py` has the same PLE code) |
| `CFG` | `<ref>/transformers/qwen4_moe/configuration_qwen4_moe.py` |
| `TC`, `TM`, `TL`, `TK` | public transformers sources in `<ref>/web/transformers-cache/`: `cache_utils.py`, `masking_utils.py`, `core_model_loading.py`, `conversion_mapping.py` |
| `L`, `LD` | `<ref>/llama.cpp/src-models/qwen4exp.cpp`, `delta-net-base.cpp` |
| `B` | `<basalt>-0.7.1/` |
| `S` | `<dev>/Strata/` |
| `SG` | public SGLang (`sgl-project/sglang`, commit c19e9c7d), the runtime the checkpoint's README names: `<ref>/web/sglang/python/sglang/srt/models/qwen4_exp.py` |
| `V` | public vLLM (`vllm-project/vllm`, commit 2dcc6d11), files in `<ref>/web/vllm-qwen4-ple/` (file name = path with `_` for `/`): `V:ops` = `vllm/models/qwen4_exp/common/ops/ple.py`, `V:emb` = `vllm/models/qwen4_exp/common/ngram_embedding.py`, `V:ng` = `vllm/models/qwen4_exp/nvidia/ngram_embedding.py`, `V:layer` = `vllm/models/qwen4_exp/nvidia/ple_layer.py`, `V:test` = `tests/models/qwen4_exp/test_ple.py` |
| `MO` | NVIDIA ModelOpt at the commit the checkpoint's README names as its producer (56e8d564, "v0.48.0"): `<ref>/web/modelopt/src-56e8d564/modelopt/torch/export/quant_utils.py` |
| checkpoint | `<models>/RadixArk-Qwen4-35B-A3B-NVFP4` |
| scratch | `<ref>/scratch/06-ple-ngram/` (own check scripts `t01` .. `t18`, own model `ple_ref.py`; `t17`, `t18` read the numbers of this file back and recompute them) |
| source check | `<ref>/scratch/06-ple-ngram-verify/` (scripts `v01` .. `v17` of section 10, written by the second engineer) |
| cross check | `<ref>/scratch/06-ple-ngram-cross/` (scripts `x01` .. `x03` of section 11, their outputs `out_x0?.txt`) |

Notation: indices start at 0. `//` is floor division, `%` the remainder of non-negative integers, `^` bitwise XOR.
`EOS` = 248044. `t` = position of a token in its sequence. Stream `s` = 0..3, element `d` = 0..2047, channel
`c = 2048*s + d` (0..8191). A vector written `X[s,d]` is `X[2048*s + d]`. Everything is per sequence; the batch
axis of the PyTorch code is left out.

## 1. What this part does

For every token the block hashes the token id together with its one and its two predecessors into 16 row numbers
of one table of 160,003,584 rows (8 rows from the pair, 8 from the triple), reads those 16 rows of 128 values and
joins them into one vector of 2048. Two linear maps turn that vector into a key for each of the 4 residual streams
and one value shared by them; the key, compared with the normalised stream, gives one gate per stream, and
gate x value is added to that stream. The normalised gated values of this token and of the tokens 3, 6 and 9
positions back go through a depthwise convolution and SiLU, and that is added too.

Where it sits: only in decoder layer index 1 (`ple_layer_ids = [2]` counts from 1; M:1534), as the first operation
of that layer, before the layer's attention hyper-connection (M:1550-1555). Its input `H` is the output of layer 0:
8192 values per token = 4 streams of 2048, stream `s` at elements `2048*s .. 2048*s + 2047` (M:1665). Its output
`H'` replaces `H`. Its second input is the token id of every position (M:1625-1627, 1674). Layer 0 and layers
2 .. 39 have no PLE block.

## 2. Config values

`config.json`, object `text_config`:

| key | value | role here |
|---|---|---|
| `ple_layer_ids` | `[2]` | layers with a PLE block, counted from 1: decoder layer index 1. This block's table index (`ple_layer_index`) is 0 (M:1534) |
| `ple_embed_dim` | 2048 | width of the joined n-gram vector |
| `ple_conv_kernel_size` | 4 | taps of the convolution |
| `ngram_size` | 3 | n-gram orders 2 and 3; 2 context ids; also the dilation of the convolution (M:929) |
| `heads_per_ngram` | 8 | heads per order; (3 - 1) * 8 = 16 heads (M:803) |
| `ngram_vocab_size_base` | 10000000 | the head sizes are the first primes >= this |
| `make_ngram_vocab_size_divisible_by` | 512 | the table's row count is rounded up to a multiple of this |
| `split_ngram_parts` | 128 | number of shards the table is stored in |
| `seed` | not in the file; class default 1234 (CFG:156) | seed of the multipliers |
| `vocab_size` | 248320 | bounds the multipliers |
| `eos_token_id` | 248044 (`<\|endoftext\|>`) | the id that cuts the context and stands for "no token" (M:809) |
| `hidden_size` | 2048 | stream width, group size of the norms, gate scale 1/sqrt(2048) |
| `hc_count` | 4 | residual streams |
| `rms_norm_eps` | 1e-06 | eps of the three norms |
| `dtype` | "bfloat16" | dtype of the reference's activations |
| `layer_types[1]` | "linear_attention" | PLE is allowed only on such layers (CFG:265-272) |
| `num_hidden_layers` | 40 | |

Elsewhere in `config.json`: `image_token_id` 248056, `video_token_id` 248057 (top level). `quantization_config`:
`group_1` (8-bit float weights) has the single target
`model.language_model.layers.1.ple.ple_embedding.ngram_embedding`, `quantized_layers` gives it `quant_algo: FP8`,
producer modelopt 0.48.0. `key_proj`, `value_proj`, `conv1d` and the three norms are not quantised (BF16).

Not to be confused: `generation_config.json` has `eos_token_id: [248046, 248044]` (ids that stop generation). Only
248044 cuts the n-gram context; 248046 (`<|im_end|>`) is hashed like any other id. The tokenizer adds no BOS
(`bos_token` null, `add_bos_token` false), so the first token of a prompt is an ordinary id, for chat prompts
248045 (`<|im_start|>`). `bos_token_id` in `text_config` and in `generation_config.json`, `pad_token_id` in
`generation_config.json` and the tokenizer's pad token are the same id 248044 as the cutting EOS. For the rows
this means: the token after a 248044 is hashed exactly like the first token of a sequence (`c1 = c2 = EOS`), so
a sequence left-padded with it reads the same rows as the unpadded one. The convolution history is a separate
matter: it is empty only before the start and at masked positions ("Padded batches" in 4.1).

Derived values (all **verified** against the stored tensors, section 4.0):

| value | formula | result |
|---|---|---|
| heads | (ngram_size - 1) * heads_per_ngram | 16: heads 0..7 pair (order 2), heads 8..15 triple (order 3) |
| values per row | ple_embed_dim / heads (M:807) | 128 |
| used rows | sum of the 16 head sizes | 160,003,086 |
| table rows | ceil(160,003,086 / 512) * 512 (M:826-828) | 160,003,584 (498 unused rows at the end) |
| rows per shard | 160,003,584 / 128 | 1,250,028 |
| conv dilation | ngram_size (M:929) | 3 |
| conv history | (4 - 1) * 3 (M:930) | 9 positions |

## 3. Tensors

Prefix of every name: `model.language_model.layers.1.ple.` File numbers mean `model-000NN-of-00011.safetensors`;
offsets are absolute byte offsets in the file (from `docs/spec/tensors-main.tsv`). Data is little-endian, row-major
(last axis fastest).

| name | dtype | shape | bytes | file, offset | meaning, index convention |
|---|---|---|---|---|---|
| `ple_embedding.layer_multipliers` | I64 | [3] | 24 | 06, 2352160 | `m[p]`: multiplier of the id `p` positions back (`p` = 0: the token itself) |
| `ple_embedding.ngram_heads_vocab_sizes` | I64 | [16] | 128 | 06, 2352312 | `P[h]`: number of rows of head `h` (a prime) |
| `ple_embedding.ngram_heads_offsets` | I64 | [16] | 128 | 06, 2352184 | `O[h]`: first table row of head `h` |
| `ple_embedding.ngram_embedding.shard_{0..127}.weight` | F8_E4M3 | [1250028, 128] each | 160,003,584 each, 20,480,458,752 in all (19.07 GiB) | 01 .. 05, see below | the table. Axis 0 = row inside the shard, axis 1 = the 128 values of one row. One byte per value |
| `ple_embedding.ngram_embedding.weight_scale` | F32 | [1] | 4 | 06, 2364728 | one scale for the whole table: 0.005126953125 = 21 * 2^-12 (bits 0x3BA80000) |
| `key_proj.weight` | BF16 | [8192, 2048] | 33,554,432 | 06, 1203015244 | axis 0 = output `2048*s + d`, axis 1 = input (element of the joined vector). No bias |
| `value_proj.weight` | BF16 | [2048, 2048] | 8,388,608 | 06, 1236618828 | axis 0 = output `d`, axis 1 = input. No bias |
| `norm_key.weight` | BF16 | [8192] | 16,384 | 06, 1236586060 | element `2048*s + d`; the gain is 1 + this value |
| `norm_query.weight` | BF16 | [8192] | 16,384 | 06, 1236602444 | same |
| `norm_conv.weight` | BF16 | [8192] | 16,384 | 06, 1236569676 | same |
| `conv1d.weight` | BF16 | [8192, 1, 4] | 65,536 | 06, 1202949708 | axis 0 = channel `c` (input and output: depthwise), axis 1 = 1, axis 2 = tap `j`. No bias |

The table as one array: the checkpoint's 128 shards are the model's single `ngram_embedding.weight`
[160003584, 128] cut on axis 0 into equal parts; shard `k` holds rows `k*1250028 .. (k+1)*1250028 - 1`, shards in
**numeric** order of `k` (TK:2614-2624 joins on dim 0, TL:1498-1516 sorts numeric suffixes numerically, CFG:98-100;
the runtimes that load this format copy shard `k`, the number parsed from the name, to the rows from
`k * 1250028` on: SG:2698-2754, V:ng:688-745). **verified** on the data:

- Used rows have a per-row RMS of 0.246 on average. The range depends on the sample: 0.09 .. 0.50 in 1,024,000
  rows (64,000 from each head, `v14_rowrms.py`), 0.14 .. 0.53 in the writer's sample of 1,000,000. The 498 unused
  rows have 0.011 .. 0.015. The step is exactly at row 160,003,086, and among the first and last 2,000 rows of
  every shard only the last 498 of shard 127 are such rows.
- Every head has its own mean row (the 128 column means; L2 norm 0.34 .. 0.42). With the shards joined in numeric
  order the mean row changes at each of the 15 stored head offsets: the change point found in the data lies
  within 5 rows of the offset at every border and exactly on it at 8 of them (`v09_borders.py`).
- The mean rows of the shards `8h .. 8h+7` (the number in the name) correlate with each other (>= 0.995) and not
  with those of the other heads (<= 0.25), as numeric order predicts. Name order (0, 1, 10, 100, 101, ..) would
  put 402 pairs of shards into the same head whose mean rows do not correlate (`v10_shardheads.py`).
- The data cannot show the order of the shards `8h .. 8h+6`, which lie wholly inside head `h`: the rows of one
  head are statistically alike. That part rests on the loaders cited above.

No other part of the two checkpoints has PLE tensors: no name outside this prefix contains `ple` or `ngram`, in
the main checkpoint (which includes the MTP module) or in the DFlash 2 drafter (`v12_headers.py`).

Where the shards are stored (**verified**; address them by name, never by position):

| file | shards | order inside the file | first data byte |
|---|---|---|---|
| 01 | 0 .. 26 | 0, 1, 10 .. 19, 2, 20 .. 26, 3 .. 9 (name order) | 4384 |
| 02 | 27 .. 53 | numeric | 4392 |
| 03 | 54 .. 80 | numeric | 4392 |
| 04 | 81 .. 107 | 100 .. 107, 81 .. 99 (name order) | 4400 |
| 05 | 108 .. 127 | numeric | 3272 |

Files 01 .. 05 hold nothing but these shards. Inside a file the shards follow each other without gaps. Rows do
not start on 128-byte boundaries in the files (the first data bytes are 32, 40, 40, 48, 72 modulo 128), so 1 row
in 32 crosses a 4 KiB boundary.

Contents of the table, from a histogram of all 20,480,458,752 bytes (**verified**, `t15_codes.py`): no NaN code
(0x7F, 0xFF) anywhere; 254 distinct byte values; 166,989 times +0 and 166,703 times -0; largest magnitude code
0x7E / 0xFE = +-448 * scale = +-2.296875; mean -0.00066, RMS 0.2463 (a row of 128: L2 norm about 2.79; the joined
vector of 2048: about 11.2).

Dense weights (**verified** by reading them): `conv1d` RMS 0.0067 (tap 3: 0.0113, taps 0..2: about 0.004), no
zero, smallest magnitude 8.3e-9; `key_proj` RMS 0.0187; `value_proj` RMS 0.0199; gains 1 + weight: `norm_key` and
`norm_query` 0.6445 .. 2.4766 (mean 0.92), `norm_conv` 0.4961 .. 1.2461 (mean 0.85). `norm_key` and `norm_query`
are close but not equal (5932 of 8192 elements bit-identical, largest difference 0.0078): keep both.

## 4. The math

### 4.0 Where the three stored integer tensors come from

The engine reads `layer_multipliers`, `ngram_heads_vocab_sizes` and `ngram_heads_offsets` from the checkpoint. The
rules that produce them are given so that a loader can check them. All three were recomputed and match
(**verified**, `t02_consts.py`).

```
splitmix64(v):                        all arithmetic modulo 2^64                         (M:750-761)
    v = v + 0x9E3779B97F4A7C15
    v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9
    v = (v ^ (v >> 27)) * 0x94D049BB133111EB
    return v ^ (v >> 31)

multipliers:                                                                              (M:764-773)
    bound = (2^63 - 1) // vocab_size           = 37143089710272
    half  = max(1, bound // 2)                 = 18571544855136
    base  = seed + 10007 * table_index         = 1234 + 10007 * 0
    m[p]  = 2 * (splitmix64((base + 0x9E3779B97F4A7C15 * (p + 1)) mod 2^64) % half) + 1      for p = 0, 1, 2

head sizes and offsets:                                                                   (M:787-793, 814-819)
    P[h] = the (16 * table_index + h + 1)-th prime greater than ngram_vocab_size_base - 1
    O[h] = P[0] + ... + P[h-1]
```

`m = [23703573157769, 20109073645365, 8052911324071]` (hex 0x158EEB0ED789, 0x124A0230FF35, 0x752F6EB3BA7; all odd,
all below 2^45). With table index 0 the head sizes are the first 16 primes from 10,000,000 on, none skipped:

| h | order | P[h] | O[h] | rows | shard:local row of first .. last row |
|---|---|---|---|---|---|
| 0 | 2 | 10000019 | 0 | 0 .. 10000018 | 0:0 .. 7:1249822 |
| 1 | 2 | 10000079 | 10000019 | 10000019 .. 20000097 | 7:1249823 .. 15:1249677 |
| 2 | 2 | 10000103 | 20000098 | 20000098 .. 30000200 | 15:1249678 .. 23:1249556 |
| 3 | 2 | 10000121 | 30000201 | 30000201 .. 40000321 | 23:1249557 .. 31:1249453 |
| 4 | 2 | 10000139 | 40000322 | 40000322 .. 50000460 | 31:1249454 .. 39:1249368 |
| 5 | 2 | 10000141 | 50000461 | 50000461 .. 60000601 | 39:1249369 .. 47:1249285 |
| 6 | 2 | 10000169 | 60000602 | 60000602 .. 70000770 | 47:1249286 .. 55:1249230 |
| 7 | 2 | 10000189 | 70000771 | 70000771 .. 80000959 | 55:1249231 .. 63:1249195 |
| 8 | 3 | 10000223 | 80000960 | 80000960 .. 90001182 | 63:1249196 .. 71:1249194 |
| 9 | 3 | 10000229 | 90001183 | 90001183 .. 100001411 | 71:1249195 .. 79:1249199 |
| 10 | 3 | 10000247 | 100001412 | 100001412 .. 110001658 | 79:1249200 .. 87:1249222 |
| 11 | 3 | 10000253 | 110001659 | 110001659 .. 120001911 | 87:1249223 .. 95:1249251 |
| 12 | 3 | 10000261 | 120001912 | 120001912 .. 130002172 | 95:1249252 .. 103:1249288 |
| 13 | 3 | 10000271 | 130002173 | 130002173 .. 140002443 | 103:1249289 .. 111:1249335 |
| 14 | 3 | 10000303 | 140002444 | 140002444 .. 150002746 | 111:1249336 .. 119:1249414 |
| 15 | 3 | 10000339 | 150002747 | 150002747 .. 160003085 | 119:1249415 .. 127:1249529 |

Rows 160003086 .. 160003583 (shard 127, local rows 1249530 .. 1250027) are never addressed.

### 4.1 From token ids to 16 table rows

Input: the id `x[t]` of the token at position `t` and the ids of the two positions before it in the same sequence.

1. **Ids** (M:858-866, 882). `x0 = x[t]`, `p1 = x[t-1]`, `p2 = x[t-2]`, as 64-bit integers. A position before the
   start of the sequence counts as `EOS` (248044): at `t = 0` both are `EOS`, at `t = 1` `p2` is `EOS`.

2. **Context with the EOS cut** (M:830-852, 883-885).

   ```
   c1 = p1
   c2 = EOS if p1 == EOS else p2
   ```

   The reference's rule for any order: the id `k` positions back is used only if none of the positions
   `t-k .. t-1` holds `EOS`; otherwise `EOS` is used in its place. For `k = 1` that changes nothing (when `x[t-1]`
   is `EOS`, `EOS` is used either way), so with `ngram_size` 3 the whole rule is the one line for `c2`: a token
   directly after an `EOS` does not see the token before that `EOS`. The token's own id is never examined: an
   `EOS` at position `t` is hashed as `x0 = EOS` with its real predecessors. An `EOS` in the context enters the
   hash as the id 248044 like any other id; no term is left out.

3. **Mix** (M:888-896), 64-bit:

   ```
   mixed2 = (x0 * m[0]) ^ (c1 * m[1])
   mixed3 = mixed2 ^ (c2 * m[2])
   ```

   Ids are below 248320 and the multipliers below 2^45, so every product is below 2^63 (**verified**: the largest
   has 63 bits). Nothing wraps, signed (the reference: `torch.long`) and unsigned 64-bit arithmetic give the same
   bits, and both mixed values are non-negative. The ids must be widened to 64 bits before the multiplication.

4. **Rows** (M:897-902). The 8 heads of an order share the mixed value and differ in modulus and offset:

   ```
   g[h] = mixed2 % P[h] + O[h]        h = 0 .. 7     (pair:   token and 1 predecessor)
   g[h] = mixed3 % P[h] + O[h]        h = 8 .. 15    (triple: token and 2 predecessors)
   ```

   `0 <= g[h] <= 160003085`: a row number fits 32 bits, signed or unsigned.

5. **Address of a row** (section 3):

   ```
   shard = g // 1250028          local = g % 1250028
   bytes = 128 bytes at (data offset of shard_<shard>.weight) + 128 * local
   ```

   If the engine keeps the shards joined in numeric order in one array, the row is the 128 bytes at `128 * g`.

Special positions:

- **Sequence start**: the two virtual predecessors are `EOS` (M:866). The first token has `c1 = c2 = EOS`, the
  second `c1 = x[0]`, `c2 = EOS`.
- **`<|endoftext|>` (248044) inside a sequence**: see step 2. It is the only id with an effect; `<|im_start|>`,
  `<|im_end|>` and every other special id are hashed like text. Id 0 (`!`) is an ordinary id.
- **Image and video positions**: the reference hashes the id that stands at the position, the placeholder
  248056 (image) or 248057 (video) (M:2243-2252, 2350-2355, 2403). From the third position of a run of equal
  placeholders on, all 16 rows are the same.
- **Padded batches only**: where the attention mask is 0, the id is replaced by `EOS` before hashing (M:1657-1661)
  and `G` and `N` (steps 11, 12) are set to 0 (M:987-989). For input without padding the mask is `None`
  (TM:1538-1568) and none of this happens. Packed sequences (`seq_idx`, M:841-846) also start a new context; a
  server with one sequence per slot does not use this.
- **Input given as embeddings**: the reference finds the ids back by exact comparison with the embedding matrix
  (M:1625-1627, 1685-1697). An engine always has the ids.

**verified**: the rule of steps 1-4 against a literal transcription of the reference's sequence algorithm (shift
with running maximum of EOS positions, cached 2-id context, chunked calls): 300 random sequences, 6016 tokens, many
EOS and id 0, 0 mismatches (`t10_ids.py`). It also reproduces all 19 tokens of the hash oracle in Basalt's tests
(`B/tests/models/qwen4exp/kernels/ple_oracle_vectors.inc`: a model with the same multipliers and 20,000,000-row
heads; cases "EOS one back cuts both", "own EOS does not cut itself", "token id 0 is not missing";
`t12_oracle.py`). The source check repeated both with an independent transcription (400 sequences, 8135 tokens,
whole, chunked and token by token: 0 mismatches, `v02_ids.py`, `v07_oracle.py`) and added a transcription of
vLLM's id kernel (V:ops:64-105; 5964 tokens, chunked with a 2-id context: 0 mismatches, `v16_vllm.py`).

### 4.2 From 16 rows to one vector

6. **Decode and join** (M:908). For head `h` = 0..15 and `i` = 0..127:

   ```
   e[128*h + i] = scale * E4M3(byte i of row g[h])            e: [2048], head 0 first
   ```

   `E4M3(b)` for a byte `b` (the variant without infinities, PyTorch's `float8_e4m3fn`): `S = b >> 7`,
   `E = (b >> 3) & 15`, `M = b & 7`;

   ```
   E == 0 :  magnitude = M * 2^-9                 (0 and the subnormals)
   E >= 1 :  magnitude = (8 + M) * 2^(E - 10)     (1.0 is 0x38; the largest, 0x7E, is 448)
   value = -magnitude if S else magnitude         (0x7F and 0xFF are NaN; this table has none)
   ```

   This rule gives the same value as the bit-level conversion in PyTorch's header for all 254 codes that are not
   NaN (`<ref>/web/pytorch-fp8/v2.5.0_c10_util_Float8_e4m3fn.h:46-142`, transcribed in
   `v17_e4m3.py`).

   `scale` = 0.005126953125 = 21 * 2^-12. Every product is exact in FP32 (an integer below 316 times a power of
   two), so a table of 256 FP32 values `scale * E4M3(b)` decodes a byte with one lookup and no rounding. In BF16
   the product is not exact for the 58 byte values with `E >= 1` and `M` = 5 or 7 (13 * 21 = 273 and
   15 * 21 = 315 need 9 bits; rounding to nearest even gives 272 and 316): 19.7 % of the table's bytes, relative
   error 0.37 % and 0.32 %. The subnormal codes with `M` = 5 and 7 (105 and 147) are exact in BF16.

   Where the rule comes from. The model code itself knows no FP8: it holds an ordinary embedding table and
   returns its rows (M:828, 908). The format is defined by the checkpoint's producer, ModelOpt: the scale is the
   tensor's largest magnitude divided by 448 (MO:152-169; the 448 is `maxbound` in
   `modelopt/torch/quantization/nn/modules/tensor_quantizer.py:372-378` of the same tree), the stored code is
   `weight / scale` converted to E4M3 (MO:926-942), and the way back is `code * scale`, both factors cast to the
   target dtype (MO:1032-1036). The data agrees: the largest codes in the table are 0x7E and 0xFE (448), so its
   largest magnitude is 448 * scale = 2.296875 (section 3). llama.cpp, Basalt's converter and Strata compute the
   product in FP32, which is exact (section 8).

   The runtimes that load this format compute it in BF16: the gathered FP8 rows become BF16 (exact), are
   multiplied by the scale held as BF16 (exact, 21 * 2^-12), and the product is a BF16 tensor
   (SG:708-722, 781-782, 941-971; V:emb:412-423, V:layer:439, V:test:683-702). So the `e` that the checkpoint's
   own runtime feeds into step 7 is the product rounded to BF16: 19.7 % of its elements differ from the exact
   value, by 0.37 % or 0.32 %. A 256-entry table holds either variant at the same cost (58 entries differ).
   Which one this engine uses belongs to open question 3. On the example of 4.6 the choice changes `D` by 0.15 %
   (relative RMS) and `sg` by at most 0.0003 (`v13_numbers.py`).

### 4.3 The block

Inputs per token: `e` [2048] from step 6 and `H` [8192], the output of layer 0. `gk`, `gq`, `gc` [8192] are the
gains `1 + norm_key.weight`, `1 + norm_query.weight`, `1 + norm_conv.weight`. The shapes below are for one token;
for `T` tokens every quantity has a leading axis `T`, and only step 13 looks at other tokens.

7. **Projections** (M:979-980), no bias:

   ```
   K[o] = sum over i of key_proj.weight[o][i]   * e[i]        o = 0 .. 8191      K: [8192] = [4, 2048]
   V[d] = sum over i of value_proj.weight[d][i] * e[i]        d = 0 .. 2047      V: [2048]
   ```

8. **Grouped RMS norm** (M:76-96; group = one stream of 2048). For a vector `X` [8192] and gains `g`:

   ```
   r[s]         = 1 / sqrt( (sum over d of X[s,d]^2) / 2048 + 1e-6 )       eps is added to the mean, inside the root
   norm(X, g)[s,d] = X[s,d] * r[s] * g[s,d]
   ```

   `Kn = norm(K, gk)` and `Qn = norm(H, gq)`, both [4, 2048] (M:979, 981). `H` itself is not changed.

9. **Gate input** (M:982):

   ```
   z[s] = (sum over d of Kn[s,d] * Qn[s,d]) / sqrt(2048)        z: [4];  sqrt(2048) = 45.254833995939045
   ```

10. **Signed square root** (M:983):

    ```
    u[s] = sign(z[s]) * sqrt(max(abs(z[s]), 1e-6))              sign(0) = 0, so u = 0 when z = 0
    ```

11. **Gate and gated value** (M:984):

    ```
    sg[s]  = 1 / (1 + exp(-u[s]))                               sg: [4]
    G[s,d] = sg[s] * V[d]                                       G: [8192]
    ```

12. **Normalised gated value** (M:985): `N = norm(G, gc)`, [8192].

13. **Convolution** (M:936-943, 945-966, 155-177): depthwise (each channel sees only itself), 4 taps, dilation 3,
    causal, no bias. With `w[c][j] = conv1d.weight[c][0][j]` and `N_q` the `N` of position `q`:

    ```
    A[c] = w[c][3] * N_t[c] + w[c][2] * N_(t-3)[c] + w[c][1] * N_(t-6)[c] + w[c][0] * N_(t-9)[c]       A: [8192]
    N_q = 0 for q < 0 (before the start of the sequence)
    ```

    Tap 3 is the current token, tap 0 the oldest. How the reference gets there: it moves time to the last axis,
    puts the 9 cached columns (or nothing) in front, pads 9 zeros on both sides, runs a cross-correlation (no
    kernel flip) with dilation 3 and keeps the first `L` outputs, which discards everything the right padding
    touched; of those it keeps the last `T` (M:949-966, 165-174).

14. **Activation and sum** (M:960, 175-176, 990):

    ```
    C[c] = A[c] / (1 + exp(-A[c]))                              SiLU
    D[c] = G[c] + C[c]                                          the block's return value
    ```

15. **Join the residual streams** (M:1550-1553): `H'[c] = H[c] + D[c]`. `H'` goes on into layer 1's attention
    hyper-connection (M:1555). Stream `s` receives `sg[s] * V[d] + C[s,d]`: the same value vector for all four
    streams, scaled by the stream's own gate, plus the stream's own convolution output.

### 4.4 Dtypes and rounding in the reference

| steps | computed in |
|---|---|
| 1-5 | int64 (M:773, 824-825, 858) |
| 6 | the table's dtype, BF16 in the model code, which has no FP8 path; the runtimes with an FP8 path produce the product rounded to BF16 (step 6) |
| 7 | BF16 linear layers: each element of `K` and `V` is a BF16 value |
| 8, 12 | input cast to FP32; squares, mean, + eps, reciprocal root, both multiplications in FP32; `1 + weight` formed in FP32; result rounded to BF16 (M:91-96) |
| 9 | BF16 tensors: every product `Kn * Qn` is rounded to BF16, the sum over 2048 and the division give BF16 |
| 10, 11 | BF16 |
| 13 | input cast to the weight's dtype BF16 (M:168); `A` and `C` are BF16 |
| 14, 15 | BF16: `G + C` is rounded, then `H + (G + C)` is rounded |

So the reference rounds to BF16 (8 significant bits) after `K`, `V`, `Kn`, `Qn`, each product, their sum, `z`,
`u`, `sg`, `G`, `N`, `A`, `C`, `D` and `H'`. A second source states the same points: vLLM's gate and convolution
kernels are written to round where eager execution materialises a tensor, and its test demands bit equality of
`G` (and closeness of `N`) with eager PyTorch on the GPU (V:ops:212-234, 375-423; V:test:2870-2895). Taken
literally, the table above and a transcription of those kernels give bit-identical `z`, `sg`, `G`, `N`, `D` and
`H'` on the example of 4.6 and on 400 random tokens (`v16_vllm.py`).

How a backend accumulates inside one BF16 operation (the 2048-term sum, the dot products of a linear layer) and
how it represents the scalars `sqrt(2048)` and `1e-6` is not visible in the model code (section 9). vLLM's
kernels give one answer: FP32 accumulation with one rounding at the end, division by `sqrt(2048)` as an FP32
value, `1e-6` as an FP32 value, the four products of step 13 summed in FP32 from tap 0 to tap 3. The scalar
matters a little: with the divisor rounded to BF16 first (45.25), 27 of 1600 random `z` values (1.7 %) land on
the neighbouring BF16 value and `sg` moves by up to 0.002 (`v16_vllm.py`).

In the own model, on the example of 4.6, rounding `e` and all these points to BF16 changes `D` by 0.42 %
(relative RMS) and `sg` by at most 0.0043 against an evaluation without intermediate rounding
(`t14_vectors.py`). That figure is `D`, the block's return value, before the join. With the rounding of `H'`
itself (step 15) included, `H' - H` differs from the unrounded `D` by 0.84 %: `H` is larger than `D`, so one BF16
step of `H'` is coarser than one of `D`. That last rounding belongs to the residual stream, not to this block.
llama.cpp and Basalt's decode and window paths compute steps 6-15 in FP32 without these roundings; SGLang (BF16
tensors between the same operations, SG:608-630, 1544-1643) and vLLM keep them. Basalt's prompt path is in
between: it rounds `e` to BF16 before the two projections and holds the residual streams, so `H` and `H'`, in
BF16 inside a chunk (section 8). The same engine therefore feeds two slightly different `e` into step 7, one
when it reads a token as prompt and one when it decodes it; on the example the difference is 0.15 % of `D`
(`x02_block.py`). Against the unrounded FP64 evaluation of 4.3, the FP32 arithmetic of llama.cpp and of Basalt's
decode path differs by 2e-5 % of `D` and 1e-7 in `sg` on the example (`x02_block.py`): operation order, partial
sums, a multiplication by `1/sqrt(2048)` in place of the division and Basalt's F16 taps all stay at that size.

The clamp in step 10 matters only for `abs(z) < 1e-6`, where it moves `sg` by less than 0.00025.

### 4.5 The same result with fewer passes

Exact in real numbers; in floating point only the order of rounding differs. Checked against the step order of
4.3 in the own model: equal to 4e-16 in FP64; in FP32 within 3e-7 absolute of the FP64 result (`t16_fused.py`).

The per-stream factors `r[s]` are scalars, so they leave the sums:

```
load time:   gkq[c] = gk[c] * gq[c]                     wg[c][j] = w[c][j] * gc[c]
per stream:  a = sum_d K[s,d]^2       b = sum_d H[s,d]^2       p = sum_d K[s,d] * H[s,d] * gkq[s,d]
             z[s] = p / ( sqrt(a/2048 + 1e-6) * sqrt(b/2048 + 1e-6) * sqrt(2048) )
per token:   q = (sum_d V[d]^2) / 2048
             k[s] = sg[s] / sqrt(sg[s]^2 * q + 1e-6)          because mean_d G[s,d]^2 = sg[s]^2 * q
             N[s,d] = k[s] * V[d] * gc[s,d]
             A[c] = wg[c][3]*k_t[s]*V_t[d]         + wg[c][2]*k_(t-3)[s]*V_(t-3)[d]
                  + wg[c][1]*k_(t-6)[s]*V_(t-6)[d] + wg[c][0]*k_(t-9)[s]*V_(t-9)[d]
             H'[s,d] = H[s,d] + sg[s] * V[d] + silu(A[s,d])
```

Consequences: steps 8-9 are one pass over `K`, `H` and `gkq` with three sums per stream; `G` and `N` need one
mean square of `V` instead of four of `G`; and the `N` of a past token is fully described by its `V` [2048] and
`k` [4]. `k[s]` is not simply `1/sqrt(q)`: dropping the eps and the gate changes `N` by up to 0.012 absolute
(3e-4 relative RMS) on the example.

### 4.6 Worked example

Token ids of `<|im_start|>user\nHello world!<|endoftext|>Hello world` (ids from the tokenizer's vocabulary):
248045, 846, 198, 9419, 1814, 0, 248044, 9419, 1814. Rows computed with steps 1-4 from the stored constants
(**verified** as in 4.1):

```
t  x0      c1      c2      mixed2               mixed3
0  248045  248044  248044  1486445836820823305  1087791632351906045
1  846     248045  248044  5007994545863977647  6829584197594292059
2  198     846     248045  12626907238617808    1987390781643842379
3  9419    198     846     222669108237389661   220430590286917311
4  1814    9419    198     159924289382291393   161426319016899819
5  0       1814    9419    36477859592692110    111712483363498211
6  248044  0       1814    5879529100345653836  5884988040919911190
7  9419    248044  248044  5053467459126788479  6744689940830221451
8  1814    9419    248044  159924289382291393   1837570276053541429

t  g[0..7] (pair heads), then g[8..15] (triple heads)
0    9099422  11480803  26399629  33825922  40884038  50040723  60718268  75471548
    89441606  93962207 102222825 119876381 121298804 137535089 144108711 155630898
1    2419336  19611887  21448030  33184542  47371739  56506875  66462407  75933623
    82894921  97588741 101171030 115532674 128996622 138118655 143090465 158357039
2    7539652  16838735  22812952  34889164  47047222  51736549  67492514  74582228
    87700376  97127815 103994581 119145462 128238742 133182201 147709567 150199344
3    6887857  15331316  29197731  33780825  49806920  57232298  63056552  70782889
    84370454  91994328 105817957 114076661 128668564 139805017 142403123 153221892
4    6718905  10386091  29077140  31804322  45567921  51605686  67476765  70348321
    80260612  98847355 105303795 114355219 129938002 132206584 147635681 150194351
5    4890578  19877990  24608347  35931970  47491987  52124405  67283984  74176668
    80672442  96212314 103313612 119175240 123782109 137241971 147813984 158691981
6    1588242  12699658  29673291  34351347  47127480  54232182  63082576  75845081
    83080147  99851440 105585692 119304505 120853188 135881537 145058880 158184875
7    6859134  19245882  28076495  30402469  45473891  50280956  60026288  76926879
    88534154  97479650 103450693 111819513 127198202 136060796 147061722 152032497
8    6718905  10386091  29077140  31804322  45567921  51605686  67476765  70348321
    80171344  97839327 108780095 111739578 121076949 138556198 141183265 152868609
```

To read off: `t = 0` has the two virtual `EOS`. `t = 6` (`EOS` itself) keeps its real context 0, 1814. `t = 7`
(directly after `EOS`) has `c2 = EOS` although `x[5]` = 0. `t = 8` has `c2 = EOS` because `x[6]` is `EOS`.
`t = 4` and `t = 8` are the same pair (9419, 1814): rows 0..7 are equal, rows 8..15 differ.

One row down to the bytes (`t = 3`, head 0): row 6887857 = shard 5, local row 637717; shard 5 is the 23rd shard
stored in file 01, so the row starts at byte 4384 + 22 * 160003584 + 637717 * 128 = 3601711008 of
`model-00001-of-00011.safetensors`. Its first 8 bytes are `e0 de 59 6b 5b 5e 51 5f`, which decode to
-0.1640625, -0.143554688, 0.0922851562, 0.451171875, 0.112792969, 0.143554688, 0.0461425781, 0.153808594
(`e0`: S = 1, E = 12, M = 0, so -(8 * 2^2) * 21 * 2^-12 = -0.1640625).

Sums over the joined vector `e` of each token (FP64 sums of the exact FP32 values; `t14_vectors.py`):

```
t  sum(e)          sum(e^2)        e[0]             e[2047]
0  +4.617201805    127.198923696   +0.41015625      -0.0563964844
1  -2.383272171    124.074484359   -0.000640869141  -0.24609375
2  -8.294058323    128.883143822   -0.328125        -0.533203125
3  +0.672882557    125.913366858   -0.1640625       +0.112792969
4  +4.644438744    123.701884796   +0.08203125      -0.1640625
5  +39.452174664   131.334025813   +0.205078125     -0.00704956055
6  -5.192562103    124.911779207   +0.0615234375    +0.184570312
7  -10.283876896   159.616948316   -0.4921875       +0.24609375
8  +7.214964867    127.189625443   +0.08203125      +0.369140625
```

The block on a stated input. The true `H` (output of layer 0) is not available here, so this is a self-check of
the formulas, **not a reference output**: `H_t[c] = (2 * ((31*c + 17*t) % 64) - 63) / 64` (exact in BF16), weights
widened from BF16 without change, steps 7-15 in FP64 without intermediate rounding, history empty before `t = 0`:

```
t  z[0..3]                                      sg[0..3]                              sum(D)       sum(D^2)
0  -6.241453 -1.840844 -2.564669 +1.009448      0.075978 0.204765 0.167778 0.731984   +20.192799   71.115988
1  +4.364680 -0.009071 +1.419771 +1.297837      0.889847 0.476208 0.767017 0.757538   +43.087638   243.729213
2  -2.507544 +2.582740 -1.566121 -3.128750      0.170297 0.833007 0.222450 0.145688   +4.774121    93.258946
3  -1.396298 -3.559634 +0.158827 +0.221783      0.234756 0.131621 0.598335 0.615606   +23.845372   87.331252
4  -3.755747 -1.595855 -1.424862 +0.563750      0.125870 0.220411 0.232602 0.679360   -10.242137   62.227446
5  +7.916237 +0.772382 +2.806783 +2.248455      0.943405 0.706584 0.842287 0.817498   +40.863335   320.736016
6  -2.153765 +2.782974 -2.061539 -2.622665      0.187312 0.841339 0.192196 0.165279   +17.650121   97.227697
7  -0.145099 -2.390967 +1.749160 -0.918210      0.405905 0.175625 0.789607 0.277232   +16.066266   148.621865
8  +0.491695 -0.994835 -0.699365 +0.053530      0.668456 0.269450 0.302319 0.557585   -18.385892   103.203903
```

RMS of the intermediates on this example: `e` 0.252, `K` 0.509, `V` 0.247, `G` 0.132, `N` 0.855, `C` 0.0089,
`D` 0.129. In the own model the whole sequence at once, chunks with a carried state, token by token (section 5)
and a window with a partial commit (section 6) give identical results (`t11_block.py`).

### 4.7 Easy to get wrong

- The products are combined with XOR, not added; the reduction is a remainder by a prime, not a bit mask.
- The 8 heads of an order use the same mixed value; only modulus and offset differ.
- The head sizes are primes with irregular gaps. Basalt's headers list 20000003, 20000023, ... for another model
  (base 20,000,000); this checkpoint's start at 10000019.
- Shards are joined in numeric order; inside files 01 and 04 they are stored in name order.
- Only 248044 cuts. A token's own `EOS` does not cut its own context. Id 0 is a real token.
- The stored norm weights are gain - 1.
- eps is inside the root, added to the mean of the squares.
- The convolution reads `N`; the term added without convolution is `G`. `H` is used unnormalised in the sum.
- Dilation is 3 (the n-gram size), not 1; tap 3 is the current token.

## 5. Decode form

State per sequence, enough to process token `t` after all tokens before it:

| item | content | shape | bytes |
|---|---|---|---|
| `p1`, `p2` | ids of the last and of the second-to-last processed token | 2 integers | 8 (as two int32) |
| `hist` | `N` (step 12) of the last 9 positions: `hist[r] = N_(t-9+r)`, `r` = 0..8 | [9, 8192] | 294,912 as FP32; 147,456 as BF16 |

Start of a sequence: `p1 = p2 = EOS` (248044), `hist = 0`.

Token `t`, given its id `x` and its `H`:

```
g[0..15] = steps 1-5 with x, p1, p2
e        = step 6                                   reads 16 rows
K, V     = step 7
sg, G, N = steps 8-12 with H
A[c]     = w[c][3]*N[c] + w[c][2]*hist[6][c] + w[c][1]*hist[3][c] + w[c][0]*hist[0][c]
H'[c]    = H[c] + (G[c] + silu(A[c]))
then:      hist[r] = hist[r+1] for r = 0..7;  hist[8] = N;  p2 = p1;  p1 = x
```

- Only `hist[0]`, `hist[3]`, `hist[6]` are read for a token; a row is read 3, 6 and 9 tokens after it was written.
  A ring indexed by position (section 6) avoids the shift.
- `p1` takes the id that was hashed (after any substitution such as padding to `EOS`).
- `H` is not state of this block.
- Smaller exact state (4.5): per past position `V` [2048] and `k` [4] instead of `N` [8192]: 9 * 2052 values
  = 73,872 bytes as FP32.
- To resume at position `n` later (prefix reuse, rollback beyond the window): keep `x[n-2]`, `x[n-1]` and
  `N_(n-9) .. N_(n-1)`. The two ids can always be taken from the token list. The nine rows cannot be rebuilt
  from ids: `N` contains the gate, and the gate depends on `H`, the output of layer 0, whose linear attention
  has its own running state. So a resume point for this block exists only where the rows were saved, together
  with the states of the other layers. Basalt's conversation snapshot stores the history as it is
  ([9][8192] FP32, 294,912 bytes) and sets the two ids from the stored token list
  (`B/src/models/qwen4exp/conversation/conversation_state.cpp:117, 161, 252-253`); llama.cpp keeps the history
  as a row of its recurrent-state cache and looks the ids up by position in its attention cache (L:161-165,
  1346).
- Nothing else is carried from token to token or from request to request by the block itself. The other
  engines hold more, none of which changes a value: llama.cpp and Basalt mark "no predecessor" with -1 instead
  of `EOS` and turn it into `EOS` inside the hash (L:1356-1358, `B/src/models/qwen4exp/kernels/ngram.cpp:77-93`;
  same rows, `x01_hash.py`); Basalt keeps a cache of 1,048,576 table rows across requests, a ring of row reads
  already issued for coming tokens and an SSD keep-alive timer (`B/include/basalt/models/qwen4exp/kernels/ngram.hpp:135-151, 180-189`).
  With the table read from the SSD (option D of 7.3) such a read in flight is state of its own: Basalt's
  one-token path refuses to issue the rows of a token while the rows of the token before were not collected
  (`B/src/models/qwen4exp/decode/layer.cpp:1607-1613`), and a window takes read-ahead rows only when they are
  the rows it asks for, compared by row number (`ngram.hpp:184-188`).
- A sequence must start with `hist = 0` and both ids at `EOS`, also when the slot served another request
  before: a history left over from that request is a real contribution to the first 9 tokens, not a zero
  (Basalt clears both at every sequence start, `B/src/models/qwen4exp/decode/session.cpp:296-304`).

How the reference holds this (for comparison only): the layer's cache entry has three "conv states" when PLE
exists (CFG:189). State 1 is `hist` as [8192, 9] in BF16; each call puts it in front of the new `N` columns and
then keeps the last 9 columns; the first call pads with zeros on the left (M:954-957; TC:1475-1517). State 2 is the
last 2 ids, padded with `EOS` on the left at the first call (M:861-879). State 0 belongs to the layer's linear
attention. For rollback the reference switches the cache to keep all columns and crops later (TC:1359-1398).
The reference's `N` is BF16, so a BF16 history is exactly what it holds; llama.cpp and Basalt hold FP32
(Basalt also in its prompt path, where the residual streams themselves are BF16).

## 6. Window form

`W` consecutive tokens `x[n] .. x[n+W-1]` of one sequence in one pass, `n` tokens committed before. All `W` ids
are known before the pass starts (the last accepted token and the drafted ones); the `H` rows come out of layer 0
in the same pass.

| steps | needs | between the rows of the window |
|---|---|---|
| 1-5 rows | `x` of the row and of the two positions before it (from the window, else `p1`, `p2`) | independent: only ids, all known up front |
| 6 gather | 16 rows per token | independent: 16*W rows |
| 7 `K`, `V` | `e` of the row | independent: two matrix products over all rows, [8192,2048] x [2048,W] and [2048,2048] x [2048,W] |
| 8-12 `sg`, `G`, `N` | `K`, `V`, `H` of the same row | independent per row |
| 13 conv | `N` of the same channel 3, 6, 9 positions back | reads other rows, but only their `N`, an input of the conv: no conv output feeds another row |
| 14, 15 | same element | independent |

Nothing chains inside this block. Two phases are enough: (a) `G`, `N` for all rows, (b) conv and sum for all
(row, channel) pairs at once. Row `j` (0..W-1), the tap `3m` positions back (`m` = 1, 2, 3) reads:

```
source = N_window[j - 3m]        if j - 3m >= 0
         hist[9 + j - 3m]        otherwise                    (hist as in section 5, state before the pass)
```

Keeping only the first `k` of `W` rows (`0 <= k <= W`): the state must be the state after `k` tokens,

```
hist     <- the last 9 rows of [hist[0..8], N_window[0..k-1]]
(p2, p1) <- the last 2 of [p2, p1, x[n], .., x[n+k-1]]
```

What has to be undone depends only on how the pass stored things:

- Pass leaves `hist`, `p1`, `p2` untouched and keeps `N_window`: nothing to undo; commit applies the two lines
  (at most 9 rows copied).
- Pass advances `hist` row by row in place: the last `W - k` advances must be reversed, which needs the
  overwritten rows. Basalt writes the full history after every row for this ([W][9][8192] FP32 = 4.7 MB for
  `W` = 16) and copies one of them back at commit. This form has no entry for `k = 0`: after the pass the
  history from before it exists nowhere (`x03_rollback.py`), and Basalt refuses a commit of fewer than one row
  (`B/src/models/qwen4exp/decode/verify/commit.cpp:225`). That is enough for Basalt because row 0 of its
  windows is a token already accepted; an engine that must be able to drop a whole pass (a cancelled request,
  a failed pass, a window that starts with a drafted token) needs one more copy, or one of the forms below.
  SGLang's verify pass also keeps one history per row: it leaves the state untouched and stores the 9 columns
  behind every row in a side buffer, from which the commit takes one (SG:1342-1411).
- Ring by position: nothing to undo and nothing to copy. `ring[R][8192]` with `R >= 9 + Wmax` (25 for 16; 32 is
  convenient), zeroed at the start of the sequence; `N` of position `q` is written to slot `q % R`; a tap at
  position `q'` (-9 <= `q'`) reads slot `(q' + R) % R`. Phase (a) writes the `W` slots of the window, phase (b)
  reads. Commit of `k` rows is `n += k` plus the two ids. Rows of rejected positions stay in the ring as garbage
  and are overwritten by phase (a) of the pass that next covers their position, before any phase (b) reads them;
  with `R >= 9 + Wmax` a pass never overwrites a slot it still reads (it writes positions `n .. n+W-1` and reads
  back to `n - 9`), and slots of positions before the sequence start still hold their zeros when they are read.
  Decode is the case `W` = 1.
- History with room for the window (what vLLM does: V:layer:396-405, V:ops:348-353, 457-537, V:test:1633-1702):
  the state has 9 + (W - 1) columns. A pass over `W` rows leaves the 8 newest older columns followed by its `W`
  new ones; the next pass takes its 9 history columns from column offset `a - 1`, where `a` is the number of rows
  of the previous pass that were kept (there always at least the first). Nothing is undone or copied when rows
  are rejected. It is the ring without the wrap-around, at the price of rewriting all 8 + W columns in every pass.
  llama.cpp's rollback mode (`rs_replay`) is the same form for this block: the state row holds 9 columns and
  behind them the `N` columns of the last batch; the next batch takes as its history the 9 columns that end
  behind the kept ones and writes those 9 plus its own columns back (LD:137-198; modelled in
  `x03_rollback.py`: equal to token-by-token processing for every number of kept rows, 0 included). Its limit:
  only a batch of 2 to `n_rs_seq + 1` rows stays pending; a batch of one row, or a longer one, is committed at
  once and cannot be undone (LD:133-135, 187).

The table rows read for rejected tokens are simply wasted (2,048 bytes each); the gather has no state, as long
as it is finished inside the pass. Rows asked for ahead of time (option D of 7.3) are requests in flight when a
window is rejected: they must be dropped or matched by row number, never by arrival order (section 5).

Sufficiency of the undo, checked against the two engines: the block's whole state in llama.cpp is the history
row and the token ids of the attention cells, in Basalt the history, the two ids and the read-ahead; neither
carries anything else from a rejected row into a later one (`K`, `V`, the gate and the conv output of a row are
written only to that row's scratch and to its `H'`). So restoring `hist`, `p1`, `p2` as stated above is
enough for this block. `H'` of a rejected row has gone on into layer 1 and beyond; undoing that is the business
of those layers' states, not of this block.

## 7. Cost

### 7.1 One decoded token (a pass with one row), weights as shipped

| read | bytes | multiply-adds |
|---|---|---|
| table: 16 rows of 128 bytes at 16 unrelated addresses, plus the scale | 2,048 (+4) | 2,048 decodes |
| `key_proj` | 33,554,432 | 16,777,216 |
| `value_proj` | 8,388,608 | 4,194,304 |
| the three norm gains | 49,152 | 24,576 |
| `conv1d` | 65,536 | 32,768 |
| **sum** | **42,059,776** (40.1 MiB) | **21,028,864** (without the decodes) |

- That is 0.81 % of the 4.84 GiB a decoded token reads in the whole model, and 0.155 ms of reading at 272 GB/s.
  The two projections are 99.7 % of the bytes and 99.7 % of the multiply-adds.
- Other arithmetic: about 0.1 million elementwise operations on vectors of 8192 (in the form of 4.5: three sums
  per stream, the products for `G` and `N`, the final additions), 8192 exponentials (SiLU), 4 more (sigmoid),
  12 reciprocal roots, 4 roots.
- Integer work: 3 multiplications, 2 XOR, 16 remainders of a 63-bit value by a 24-bit prime.
- State (FP32, ring): read 2 ids, 3 history rows (98,304 bytes), `H` (32,768); written 1 history row (32,768),
  `H'` (32,768), 2 ids. With the `V`, `k` history of 4.5: read 24,624, written 8,208.
- Scratch per token: `e` 2048, `K` 8192, `V` 2048 values.
- `g`, `e`, `K`, `V` depend only on the three ids, not on `H`: they can be computed before or beside layer 0 of
  the same token, and equal n-grams give equal `K`, `V`.

### 7.2 A window of W rows or a prompt chunk

Table: 2,048 * W bytes in 16 * W rows. Dense weights: 42,057,728 bytes once per pass when step 7 is two matrix
products over all rows, not once per row; 21.0 million multiply-adds per row. State per row as in 7.1.

### 7.3 Where the 19 GiB table can live

Facts: 20,480,458,752 bytes, 43.7 % of the checkpoint. A token touches 2,048 bytes of it at 16 unrelated places:
0.3 MB/s at 150 tokens/s; reading a prompt at 6,500 tokens/s is 13.3 MB/s in 104,000 row reads per second.
Bandwidth does not matter here; the latency of one row and the RAM the table occupies do. The rows of a token are
known as soon as its id is known, before layer 0 of that token runs. From AGENTS.md: the GPU reads its own share
at 272 GB/s, pinned and mapped Windows RAM at 242 GB/s, and cannot read pageable memory; CUDA sees 106.8 GiB of
which 32 GiB are the GPU share; one copy of every weight.

| option | who gathers | costs | remarks |
|---|---|---|---|
| A. GPU share (`cudaMalloc`) | a kernel | 19.07 of the 32 GiB share | spends the fastest memory on a tensor that needs 2 KiB per token; the other 24.6 GiB of the checkpoint do not fit beside it in 32 GiB |
| B. Pinned, GPU-mapped host RAM | a kernel, from 16 row numbers in a buffer (or hashed on the device) | 19.07 GiB of RAM that Windows cannot page | no host work on the token path if the hash runs on the device; with the array aligned to 128 bytes a row is 2 cache lines |
| C. Pageable RAM, gather on the CPU | CPU copies 16 * 128 bytes into a small pinned, GPU-mapped staging buffer; a kernel decodes | an own allocation of 19.07 GiB, or the Windows file cache when files 01-05 are mapped | the GPU cannot read it itself. A mapping needs no load and no second copy, but Windows may drop its pages; then a row costs a page fault and an SSD read |
| D. Not in memory | CPU reads the rows from the SSD (unbuffered, 4 KiB units; 1 row in 32 spans two), asked for when the id is known, collected before layer 1 | a row cache only | SSD latency on every token unless it hides behind layer 0 |

Known from the other engines (other machines or other tables, so indications only): Strata measured 2.10-2.61 ms
per token for 16 separate page faults into a mapped table, 311 us per token with unbuffered reads and 1,575 us
when the same file was also mapped (`S/engine/include/strata/kernels/ngram.hpp:158-164, 256-261`); a table
locked in RAM was worth 2-3 % of prompt speed against unbuffered reads
(`S/engine/include/strata/core/ple_residency.hpp:38-43`); locking a table that did not fit beside the rest cost
most of the speed (137 against 1,252 tokens/s on a 4K prompt, 26 against 39 decoding;
`S/docs/DGX_SPARK_LINUX.md:76-81`). Basalt's default is D with a cache of 1,048,576 rows; for a prompt chunk it
gathers beside layer 0 on several threads, because one thread's random reads of the table take several times as
long as that layer (`B/src/models/qwen4exp/prefill/ple.cpp:21-25`). llama.cpp marks the table as read lazily and
prefetches the rows of a batch. The reference itself works like option C when the table is not on the
accelerator: it keeps the table out of device placement, runs the lookup where the table is and moves only the
gathered rows (M:903-908, 1006-1009).

The two public PyTorch runtimes keep the table in host memory. vLLM does so by default according to its model
recipe (20.5 GB of host memory for an FP8 table of this size, "offloaded to host RAM by default":
`<ref>/web/vllm-qwen4/recipes_models_Qwen_Qwen4-35B-A3B.yaml:223-224`): pinned memory that a
kernel reads through the GPU's view of it, or as a further option no table at all, the rows being read on the
host from the checkpoint's shard files (V:emb:663-756; V:ng:73-195, 437-449). SGLang offers it as an option,
pinned or as a file-backed mapping (SG:704-727, 974-1065). Both start the lookup while the layer before the PLE
layer runs (V:layer:163-170, SG:1508-1516). These are options B, C and D in production use; what they cost on
this machine is not known from them.

Independent of the option:

- Keep the bytes as shipped (128 bytes per row, one 256-entry FP32 table to decode). Any re-encoding changes
  values and saves nothing per token.
- The 16 row numbers change with every token. Inside a captured CUDA graph they must be data in a buffer the
  kernel reads, never captured arguments.
- An own allocation filled with buffered file reads leaves the same bytes in the Windows file cache until they
  are evicted: read unbuffered, or map.
- B and C keep 19 GiB of RAM for 2 KiB per token. Whether that RAM is free on this machine next to the dense
  weights and the KV state decides between B/C and D; it has not been measured (section 9).

## 8. Differences in llama.cpp, Basalt and Strata

For text tokens none of the three contradicts the PyTorch code in the ids, the row addresses, the formulas or the
tap order. The differences are in precision, storage and scheduling, and in llama.cpp's ids for image positions.

### llama.cpp

| what it does | where | verdict |
|---|---|---|
| Steps 6-15 in FP32, none of the reference's BF16 roundings | L:1446-1518 | simplification; changes values by BF16-rounding size (4.4), not a misreading |
| Hash on the CPU in unsigned 64-bit; predecessors come from the KV cells; a missing one counts as EOS; an EOS among the predecessors turns everything older into EOS; the token's own EOS does not cut | L:1340-1373 | same function as the reference |
| Row numbers narrowed to int32 | L:1336, 1370-1371 | fine here (largest row 160,003,085) |
| The table is marked as read lazily (not loaded up front) and keeps its checkpoint bytes; rows are prefetched once the ids are known; FP8 rows are gathered first and the 2048 values multiplied by the scale afterwards | L:199-224, 1376-1383, 1436-1439 | optimisation worth knowing: decode only what was gathered |
| The norm multiplies by the stored weight, so its model file must already hold 1 + weight | L:1458-1461 | possible misreading if copied for the checkpoint, whose tensors hold weight only. (llama.cpp's converter is not among the references; Basalt's converter adds the 1: `B/tools/convert/checkpoint.py:540-542`) |
| Gate: multiplication by `1/sqrtf(2048)` instead of a division | L:1468 | harmless: 42 % of FP32 values land on the neighbouring FP32 value, never further (`x02_block.py`) |
| "No predecessor" is -1 (no cell at that position in the attention cache), tested as `< 0` before the EOS test; id 0 is an ordinary token | L:1352-1360 | same rows as starting with two `EOS` (`x01_hash.py`: 12,136 tokens, window and token-by-token form, 0 mismatches) |
| The ids of the predecessors are not state of the PLE: they are read by position from the cells of the attention cache, which already hold the batch's own tokens | L:1307-1310, 1345-1346 | design fact worth knowing: a rollback that removes cells also rolls the id context back, with no extra bookkeeping. This engine has the token list of the slot for the same purpose |
| The FP8 table is used as it is: the graph gathers rows and multiplies by one scale tensor | L:1436-1439 | the exact FP32 product of step 6 (assuming its gather widens E4M3 exactly; ggml itself is not among the references) |
| Positions that arrive as embeddings (images) all hash one stand-in id: the image token id from the file, or EOS when the file has no such key | L:110-120, 1318-1327 | possible misreading: the reference hashes the id at the position, 248056 for image and 248057 for video placeholders. Equal for images when the key is present; a video position hashed as 248056 gets 16 other rows (`x01_hash.py`). What the cells of such positions give as predecessor to the text behind them is not visible in the reference files (the cache code is not among them): if it is "none", the first two text tokens after an image are hashed with an EOS cut and read other rows than the reference (16 of 16 for the first, `x01_hash.py`) |
| Convolution as im2col plus a matrix product over the 9 history columns and the new ones | L:1486-1511 | a workaround for ggml, same taps; nothing to copy |
| Rollback (`rs_replay`): the state row keeps the 9 committed columns plus the `N` columns of the last short batch; the next batch selects its 9 history columns behind the kept ones. Nothing is recomputed for this block (the recomputation of that mode concerns the linear attention's recurrent state, LD:200-290) | LD:127-198 | the "history with room for the window" of section 6, as in vLLM; correct for every number of kept rows (`x03_rollback.py`). A batch of one row or of more than `n_rs_seq + 1` rows is committed at once |
| Without that mode: the last 9 columns of [history, new columns] are stored after every batch | L:1388-1421 | the decode form of section 5 |
| One PLE layer only | L:89-98 | fine for this model |

### Basalt 0.7.1

| what it does | where | verdict |
|---|---|---|
| The converter re-encodes the table: FP8 code * scale, then Q8_0 (34 bytes per 32 values, its default) or IQ4_NL (18 per 32, the published pack) | `B/tools/convert/model_sections.py:691-712, 750-823` | a file-size optimisation that changes values (Strata: IQ4_NL is 8 % off the FP8 rows). It saves nothing per token. Not for this engine |
| The table is not in process memory: unbuffered 4 KiB SSD reads with a cache of 1,048,576 rows; reads are issued when the token is known and collected before layer 1. `--ple-io ram` locks a mapped table instead | `B/include/basalt/models/qwen4exp/kernels/ngram.hpp:126-147`, `B/src/models/qwen4exp/decode/layer.cpp:1607-1628` | optimisation worth knowing (RAM against latency): option D of 7.3 |
| Hash and gather are host work per token, outside any captured CUDA graph | `B/include/basalt/models/qwen4exp/decode/layer.hpp:598-608` | design fact worth knowing: a captured graph would replay the same rows |
| Optional hash and gather on the device from the table in RAM | `B/src/models/qwen4exp/kernels/ple_dev.cu` | optimisation worth knowing: option B of 7.3 |
| FP32 arithmetic written to reproduce ggml's operation order (separate multiply and add, fixed partial sums) | `B/src/models/qwen4exp/kernels/native_ple_postops_body.inc:11-59` | aims at equality with llama.cpp, not with PyTorch; no reason to copy the order |
| Prompt path: `e` is rounded to BF16 before the two matrix products, and the residual streams are BF16 inside a chunk (widened to FP32 for this block, narrowed again after it), so `H` and `H'` are BF16 there. The one-token and the window path feed FP32 `e` and keep FP32 streams | `B/src/models/qwen4exp/prefill/ple.cpp:123-125, 149-156`, `B/src/models/qwen4exp/prefill/state.hpp:43`, `B/src/models/qwen4exp/decode/verify/record_layer.cpp:92-98` | quirk worth knowing: two of the reference's rounding points (4.4) exist in one path and not in the other, so the same token gets a slightly different `D` as prompt and as decoded token: 0.15 % of `D`, 0.0003 in `sg` on the example, the size of the choice in open question 3 (`x02_block.py`). The rounding mode of its conversion was not checked |
| "No predecessor" is -1, at the start of a sequence and after a restore of fewer than 2 tokens; turned into `EOS` in the hash | `B/src/models/qwen4exp/kernels/ngram.cpp:77-93`, `B/src/models/qwen4exp/decode/session.cpp:302-304`, `B/src/models/qwen4exp/conversation/conversation_state.cpp:252-253` | same rows as two `EOS` (`x01_hash.py`) |
| Image and video positions hash the placeholder id that stands in the token list | `B/src/models/qwen4exp/serve/qfn_vision.cpp:144-146`, `B/src/models/qwen4exp/serve/verify.cpp:234-238` | as the reference |
| A commit keeps at least one row; the history before a window pass is not kept | `B/src/models/qwen4exp/decode/verify/commit.cpp:141, 225`, `native_ple_postops_body.inc:284-314` | limit of the snapshot scheme (section 6): a whole pass cannot be undone |
| The rows of drafted tokens are read ahead into the row cache while the drafter still runs, from the drafted ids and a copy of the two state ids | `B/src/models/qwen4exp/decode/mtp/draft.cpp:81-91`, `B/src/models/qwen4exp/decode/verify/execution.cpp:133-141` | optimisation worth knowing for option D of 7.3: the ids of a window are known before its pass, so the table latency can hide behind the drafter. The drafter itself has no PLE |
| The conversation snapshot stores the 9 history rows as FP32 and takes the two ids from the token list | `B/src/models/qwen4exp/conversation/conversation_state.cpp:117, 161, 252-253` | the resume state of section 5, nothing more |
| Norm gains stored as FP32 `1 + weight` | `B/tools/convert/checkpoint.py:540-542` | optimisation worth copying: it is the reference's own FP32 sum, done once |
| Conv taps stored as F16 [8192, 4], tap order unchanged (index 3 = current token) | `B/tools/convert/checkpoint.py:537, 569`, `native_ple_postops_body.inc:49-52` | not exact: 79 of the 32,768 taps change, the smallest (8.3e-9) are below F16's resolution, largest error 3e-8 against a tap RMS of 0.004-0.011; no visible effect on `D` (`x02_block.py`). Harmless, but nothing is gained; keep BF16 or widen to FP32 |
| The reciprocal root of the norms is CUDA's `rsqrtf` in the window and prompt kernels | `native_ple_postops_body.inc:85, 199` | not the correctly rounded `1/sqrt`; a last-bit matter, far below the BF16 rounding question |
| History [8192][9] shifted every token, taps read entries 0, 3, 6. Window: the history after every row goes to a snapshot array and commit copies the snapshot of the last kept row; the two previous ids are advanced on the host for kept tokens only | `native_ple_postops_body.inc:42-59, 283-314`, `B/src/models/qwen4exp/decode/verify/commit.cpp:141, 299-303` | correct; the ring of section 6 avoids both the shift and the snapshots |
| The window kernel does layer 0's last residual write, both norms and the gate in one kernel | `native_ple_postops_body.inc:201-281` | optimisation worth knowing: fusion across the layer border |
| Prompt path: step 7 as two matrix products over all tokens of a chunk; the per-token path reads both matrices for every token | `B/src/models/qwen4exp/prefill/ple.cpp`, `native_ple_postops_body.inc:397-409` | optimisation worth knowing: weights once per pass (7.2) |
| The converter recomputes multipliers and primes from the config instead of reading the stored tensors | `B/tools/convert/qwen4moe_spec.py:35-62, 258-279` | same values (4.0). Its defaults and the constants in its kernel headers (2560, 160, 20000003 ..) belong to another model: do not copy them |

### Strata

| what it does | where | verdict |
|---|---|---|
| Keeps FP8 rows byte for byte and decodes E4M3 * scale per row through a 256-entry table; NaN codes read as 0 | `S/engine/include/strata/kernels/ngram.hpp:147-150`, `S/engine/src/kernels/ngram.cpp:172-191` | faithful, and the form recommended in 7.3. The NaN rule never applies to this table |
| The hash is the same code as Basalt's (-1 for "no predecessor", cut walking back from the newest predecessor) | `S/engine/src/kernels/ngram.cpp:96-130` | same function as steps 1-4 |
| Reads rows from the SSD by default; locks the table in RAM only when RAM holds the table, everything else the engine still allocates and a headroom; never a mapping and unbuffered reads on the same file | `S/engine/include/strata/kernels/ngram.hpp:158-182`, `S/engine/include/strata/core/ple_residency.hpp:13-31` | worth knowing; its measurements are in 7.3 |
| Measured the table formats against a BF16 original (another model's table, 4,000 rows): mean row error Q8_0 0.53 %, FP8 2.64 %, IQ4_NL 7.60 %; mean KL of the next-token distribution 0.0125, 0.0128, 0.0146 | `S/docs/DETAILS.md:1775-1778` | worth knowing: the FP8 table is already 2.6 % off its original, a re-encoding to 4 bits adds to that |

### SGLang and vLLM

Not among the engines this part was asked to compare; read during the source check because they are the public
runtimes with a loader for the checkpoint's FP8 table. Both are PyTorch programs with own kernels. Neither
contradicts the reference; nothing of them was run.

| what it does | where | verdict |
|---|---|---|
| The table keeps its checkpoint bytes; gathered rows are converted to BF16 and multiplied by the scale in BF16 | SG:708-722, 781-782, 941-971; V:emb:367-423 | what the checkpoint's own runtime computes: the product rounded to BF16 (step 6, open question 3) |
| Shard `k` of the checkpoint is copied to the rows from `k * shard_size` on, `k` being the number in the name | SG:2698-2754; V:ng:688-745 | confirms the numeric order of section 3 |
| Hash in a kernel on the device, from the ids of the pass and a context of the last 2 ids per request; walking back from the newest predecessor, everything behind the first EOS becomes EOS | V:ops:64-105; SGLang main (commit 5966359b) `<ref>/web/sglang-main/src/python/sglang/kernels/ops/embeddings/qwen4_ngram.py:40-52` | same function as steps 1-4 (`v16_vllm.py`). vLLM's guard for negative remainders is never needed here (step 3). Shows the device-side hash with the ids as data (option B of 7.3) |
| Multipliers and primes recomputed from the config with the formulas of 4.0, seed default 1234 | V:ng:267-362, 399-415 | same values |
| Gate, norms and convolution as kernels that compute in FP32 and round to BF16 exactly where eager PyTorch materialises a tensor | V:ops:212-234, 375-423; V:test:2870-2895 | second source for the rounding points of 4.4; one production runtime reproduces the reference's roundings on purpose, and its test demands bit equality for `G` (open question 3) |
| Table in host memory; lookup started while the layer before runs | see 7.3 | options B, C, D of 7.3 in production use |
| Speculative windows, vLLM: the convolution state has room for the window, and the next pass picks its 9 history columns by the number of kept rows | V:ops:348-353, 457-537; V:test:1633-1702 | same idea as the ring of section 6: nothing is copied back at rejection |
| Speculative windows, SGLang: the state is not touched by the pass; the 9 columns behind every row go to a side buffer | SG:1342-1411 | the snapshot scheme of Basalt (section 6); the ring needs no such buffer |

## 9. Open questions

1. **No reference output for the block.** Steps 7-15 were checked for consistency only (whole sequence = chunks =
   token by token = window with partial commit, in an own numpy model on a synthetic `H`). Settles it: golden
   vectors from the PyTorch model for a short prompt (`H` into layer 1, `e`, `K`, `V`, `sg`, `N`, `H'`), produced
   on a machine with torch, or the project's reference implementation once layer 0 exists.
2. **What the FP8 table is meant to become: settled by the source check, except for the rounding.** A value is
   `code * weight_scale`: the producer defines it so, the data agrees and both public runtimes compute it
   (step 6). They compute it in BF16, so their `e` is the product rounded to BF16 (19.7 % of the elements, 0.37 %
   or 0.32 % off the exact value); llama.cpp, Basalt and Strata use the exact FP32 product. Which of the two this
   engine takes is decided with question 3. The statement rests on public SGLang and public vLLM; a fork that the
   drafter's model card names (`radixark/sglang-day0-qwen4`) is not public and was not read.
3. **Mirror the BF16 roundings or compute in FP32?** The reference rounds to BF16 after every operation (4.4),
   and the runtimes with an FP8 path also round the table values (step 6). SGLang and vLLM keep these roundings
   (vLLM in own kernels written to reproduce them); llama.cpp and Basalt compute in FP32. The
   difference is 0.4 % of the added term `D` in the own model, of which the table values alone make 0.15 %. How
   PyTorch accumulates inside one BF16 operation and represents `sqrt(2048)` and `1e-6` is backend-defined and
   not in the model code; vLLM's kernels give one answer (4.4). Settles it: the golden vectors of question 1
   compared with both variants, and the change in the logits on real prompts.
4. **Where the table lives on this machine (7.3).** Settles it: a lab program that measures, per token and for a
   16-token window, (a) a kernel gathering 16 rows from 19 GiB of pinned mapped RAM, (b) a CPU gather into a
   pinned staging buffer, (c) 16 unbuffered SSD reads issued at token time; plus the RAM left beside the dense
   weights and the KV state.
5. **Image and video positions.** The reference hashes 248056 or 248057 at those positions; llama.cpp uses one
   stand-in id for all of them. Settles it: the decision whether this engine takes images or video, then the ids
   the reference's processor puts at those positions.
6. **A cache of `K` and `V` per n-gram.** The two projections are 40 MiB of reads per pass and depend only on
   three ids. Settles it: the repeat rate of (x0, c1, c2) on real agent traffic and the time of the two matrix
   products inside a pass.

## 10. Verification (source check)

Done 2026-12-07 by a second engineer who did not write sections 1-9. Scripts and their outputs:
`<ref>/scratch/06-ple-ngram-verify/`. CPU and numpy only; no reference file was run, no GPU
program was started, there is no torch. The file as it was before the check is kept there as
`06-ple-ngram.before-verify.md`.

### 10.1 Method

- `ref_src.py`: an own numpy transcription of the PyTorch code, line by line, written before the formulas of this
  file were read: the constants (M:750-793), the n-gram ids with the EOS shift, the cached 2-id context and
  chunked calls (M:796-908), the grouped RMS norm (M:76-96), the causal convolution and its cache (M:156-177,
  945-966, TC:1475-1517), the PLE forward (M:969-991) and the join (M:1550-1553).
- `spec_impl.py`: an implementation from the text of sections 4.0-4.5, 5 and 6 only.
- `ckpt.py`: tensors read by file and offset from `tensors-main.tsv`, table rows by the address of step 5.
- The two implementations were compared on random inputs and on the real weights. The numbers printed in this
  file were parsed out of the file and recomputed. Every citation was opened and compared with the claim.

### 10.2 What was checked

| what | how | result |
|---|---|---|
| 4.0 constants | formulas of the source transcription and of this file against the three stored tensors; totals, padding, rows per shard (`v01_consts.py`) | equal |
| steps 1-4 | the rule of this file against the transcription of the reference's sequence algorithm: whole sequence, chunked with the cache, token by token, rows of a batch; 400 random sequences, 8135 tokens, many EOS and id 0 (`v02_ids.py`) | 0 mismatches |
| steps 1-4, other sources | Basalt's 19 oracle tokens (`v07_oracle.py`); a transcription of vLLM's id kernel, chunked, 5964 tokens (`v16_vllm.py`); SGLang's kernel, read | 0 mismatches |
| section 3 and step 5 | the tensor table against the safetensors headers (138 PLE tensors); storage order and first data byte of every file; the head table of 4.0 (`v05_layout.py`, `v11_tensortable.py`, `v12_headers.py`) | equal |
| section 3, contents | own histogram of all 20,480,458,752 table bytes (`v06_hist_file.py`, `v06_hist_sum.py`); statistics of the dense weights (`v08_stats.py`) | every number reproduced |
| section 3, shard order | head borders, grouping of the shards by mean row, per-row RMS (`v09_borders.py`, `v10_shardheads.py`, `v14_rowrms.py`) | numeric order confirmed; text corrected (10.3) |
| 4.6 worked example | the three tables parsed from this file: ids, mixed values, 144 rows, the row address, its bytes and decoded values, the sums over `e` (`v03_example.py`); `z`, `sg` and the sums over `D` (`v04_block.py`) | equal to the printed digits |
| steps 6-15 | this file's steps against the source transcription on the real weights (9 and 41 tokens) and on random weights whose convolution term dominates (37 tokens; reversed taps would change the result by 10) (`v04_block.py`, `v15_random.py`) | largest difference 9e-16 and 1e-14 (FP64) |
| section 5 | token by token with `p1`, `p2`, `hist` against the whole sequence; the reference's cache after the run against this file's state (`v04_block.py`, `v15_random.py`) | 9e-16; `hist` equals the conv state [8192, 9] transposed, the two ids are equal |
| section 6 | passes of 1 to 16 rows with partial commits and wrong rows behind the kept ones: `hist` form, ring with `R` = 25 and 32 (`v04_block.py`, `v15_random.py`) | 9e-16 and 1e-14 |
| 4.5 | fused form against the source transcription in FP64 on the real and on random weights, and in FP32 against FP64 (`v04_block.py`, `v15_random.py`, `v13_numbers.py`) | 2e-15 and 9e-15; 2.9e-7 |
| step 6, E4M3 rule | all 256 codes against a transcription of the bit-level conversion in PyTorch's `Float8_e4m3fn` header (`v17_e4m3.py`); exactness in FP32 and BF16 of `code * scale` for every code (`v06_hist_sum.py`, `v16_vllm.py`) | equal for the 254 codes that are not NaN; 58 byte values inexact in BF16 |
| special positions | padded batch, left padding against a fresh sequence, runs of equal placeholders (`v15_random.py`) | as stated |
| 4.4 | the rounding points taken literally against a transcription of vLLM's gate and convolution kernels (`v16_vllm.py`); the 0.42 % and 0.0043 (`v13_numbers.py`) | bit-identical; reproduced |
| other numbers of 4.4-4.6 | RMS of the intermediates, the 0.012 and 3e-4 of 4.5 (`v13_numbers.py`) | reproduced |
| section 7 | every byte and operation count recomputed; checkpoint size from the files | equal |
| citations | all line references with the tags `M`, `CFG`, `TC`, `TM`, `TL`, `TK`, `L`, `LD`, `B`, `S` opened | each shows what is claimed |

### 10.3 Changes made, with their evidence

No formula, shape, constant, tensor name, offset, index convention or citation of sections 1-9 was found wrong.
What was changed:

1. **Step 6, table 4.4 row 6, open question 2.** The rule `code * weight_scale` had no source of its own ("three
   engines compute it"), and what the runtime makes of the table was an open question. Now sourced: ModelOpt
   defines scale, code and way back (MO:152-169, 926-942, 1032-1036), the data agrees (448 * scale is the largest
   magnitude), SGLang and vLLM compute it (SG:781-782, V:emb:412-423). New fact: those runtimes compute it in
   BF16, so their values are rounded (58 byte values, 19.7 % of the table). Question 2 rewritten accordingly.
2. **Section 3, per-row RMS.** "0.14 .. 0.53" was the range of one sample, stated like a property of the table.
   Another sample of the same size gives 0.09 .. 0.50 (`v14_rowrms.py`). Both are given now.
3. **Section 3, shard order.** "within 2 rows, at five of the head borders" replaced by the result for all 15
   borders (within 5 rows, exact at 8), by the grouping of the shards (`v10_shardheads.py`) and by the limit of
   what the data can show (the order of the shards inside one head). The two runtime loaders added as sources.
4. **Step 6, BF16 exactness.** "not exact for `M` = 5 and 7" held only for `E >= 1`; the subnormal codes with
   those `M` are exact. Stated per byte value, with both error sizes (`v06_hist_sum.py`, `v16_vllm.py`).
5. **4.4.** The list of rounding points left out the sum before the division (the table had it). The 0.42 % was
   not marked as `D` before the join; the size after the join (0.84 %) added. A second source for the rounding
   points added (vLLM's kernels), with what they say about accumulation and the scalars and the measured effect
   of a BF16 divisor.
6. **Section 2.** Added that `bos_token_id` and the pad token are the same id as the cutting EOS, and what
   follows for the rows (checked for a masked left padding: the same numbers as a fresh sequence,
   `v15_random.py`).
7. **Sections 6, 7.3, 8 and open question 3.** Added what SGLang and vLLM do: a state with room for the window
   (vLLM) or one history per row (SGLang), the table in host memory, the hash on the device, the roundings kept.
   Section 3 now says that no other part of the checkpoints has PLE tensors.
8. **Source table.** `SG`, `V`, `MO` and the folder of this check added.

### 10.4 Not verified

- **No output of the PyTorch model.** Steps 7-15 are confirmed as a reading of the code: two independent
  transcriptions agree to 1e-14 or better, and vLLM's kernels state the same operations. No reference numbers
  on the real weights exist here (open question 1).
- **What depends on the PyTorch backend:** accumulation order inside a BF16 operation and the representation of
  the scalars (4.4). vLLM's kernels and tests are evidence for the GPU, not proof.
- **The order of the shards that lie wholly inside one head** cannot be seen in the data; it rests on three
  loaders (transformers, SGLang, vLLM) and Basalt's converter.
- **SGLang and vLLM** were read at one commit each (SGLang's hash kernel at a second), not run; the fork
  `radixark/sglang-day0-qwen4` is not public.
- **Section 8.** The cited lines of llama.cpp, Basalt and Strata were read; no engine was run. The measurements
  quoted from Strata and Basalt in 7.3 were not repeated.
- **Cost and placement on this machine** (section 7, open question 4): the byte counts were recomputed, nothing
  was timed.

## 11. Verification (cross-implementation)

Done 2026-12-07 by a third engineer through the other implementations: every numbered step of sections 4 to 6
was looked up in llama.cpp (`L`, `LD`) and in Basalt 0.7.1 (`B`), the hash and the table decode also in Strata.
Scripts and outputs: `<ref>/scratch/06-ple-ngram-cross/` (`ck.py` reads the checkpoint,
`x01_hash.py`, `x02_block.py`, `x03_rollback.py`; the file before this check is `06-ple-ngram.before-cross.md`
there). CPU and numpy only; no engine and no reference file was run, no GPU program was started.

### 11.1 What was compared

| step | llama.cpp | Basalt | result |
|---|---|---|---|
| 4.0 constants | read from the model file (L:128-147) | read from the pack; the converter copies the stored tensors (`B/tools/convert/checkpoint.py:1364-1366`) and can recompute them (`qwen4moe_spec.py:36-62, 258-279`) | stored tensors = formulas, recomputed once more (`x01_hash.py`): multipliers, the 16 primes, the sums, 160,003,086 -> 160,003,584 = 128 * 1,250,028 |
| 1-2 ids and cut | L:1345-1360 | `ngram.cpp:77-93`; on the device `ple_dev.cu:28-46` | same function as the spec's `c1`, `c2`: 12,136 random tokens with many EOS and id 0, token by token and as a window behind two state ids, 0 mismatches. Start marker -1 instead of EOS: same rows |
| 3-4 mix, remainder, offset | unsigned 64-bit, XOR, `%`, then int32 (L:1362-1372) | unsigned 64-bit, then uint32 (`ngram.cpp:68-75, 94-101`) | equal; products stay below 2^63, rows below 2^31. The 144 rows printed in 4.6 are what the engines' rule gives on the stored constants |
| 5-6 row, decode, join | FP8 rows, one scale, head 0 first (L:1435-1441) | re-encoded table (Q8_0 or IQ4_NL), head 0 first (`ngram.hpp:227-230`) | order of the 16 rows as in the spec. llama.cpp's and Strata's values are the exact product; Basalt's are other values (already in section 8) |
| 7 projections | two FP32 matrix products (L:1454-1455) | FP32 `e` (decode, window); BF16 `e` (prompt) | spec correct; Basalt's prompt path rounds (new in 4.4 and section 8) |
| 8, 12 norm | `x * 1/sqrt(mean + eps)`, then the gain; eps from the file (L:1458-1461) | `rsqrtf(mean + 1e-6)`, times `x`, times the gain (`native_ple_postops_body.inc:69-85, 100-104`) | eps inside the root on the mean, group of 2048, gain `1 + weight` prepared at conversion: as the spec |
| 9-11 gate | sum of products, times `1/sqrtf(2048)`, clamp 1e-6, root, sign, sigmoid (L:1467-1472) | the same, `sign(0) = 0` (`native_ple_postops_body.inc:11-37`) | as the spec; multiplication instead of division is a last-bit matter |
| 13 convolution | history columns in front, kernel 4, dilation 3, tap 3 on the current column (L:1486-1511) | taps `k` = 0..2 read history entries 0, 3, 6, `k` = 3 the current row (`native_ple_postops_body.inc:42-59, 143-160`) | tap order, dilation and the zero history as the spec |
| 14-15 SiLU, sum, join | `hidden + (gated + silu(conv))` (L:1513-1517) | the same association (`native_ple_postops_body.inc:53-58`) | as the spec |
| numbers | FP32 in ggml's order on the real weights and the 9 tokens of 4.6 | decode path (F16 taps), prompt path (BF16 `e`, BF16 streams) | against the spec's FP64 steps: 2e-5 % of `D` and 1e-7 in `sg` for llama.cpp and Basalt's decode path; 0.146 % and 0.0003 with BF16 `e`; 0.74 % of `H' - H` when `H` and `H'` are BF16 too (4.4 gives 0.84 % with all rounding points) (`x02_block.py`, which also reproduces every digit of the `z`, `sg`, `D` table of 4.6) |
| section 5 state | history row [9, 8192] FP32 per sequence, ids from the attention cells | `ple_hist` [8192][9] FP32, `ple_prev[2]`, plus row cache and read-ahead | the spec's state is complete; additions in section 5 |
| section 6 rollback | history with room for the last batch (LD:137-198) | snapshot per row, commit copies one, at least one row kept | four schemes modelled against token-by-token processing with random windows and wrong drafts (`x03_rollback.py`): the spec's two forms exact for `k` = 0..W, Basalt's for `k` >= 1, llama.cpp's for every `k` when the batch has at least 2 rows |

### 11.2 What was changed, with the evidence

1. **4.4, last paragraph, and section 8 (Basalt).** "llama.cpp and Basalt compute steps 6-15 in FP32 without these
   roundings" was wrong for Basalt's prompt path, which rounds `e` to BF16 before the projections and holds the
   streams in BF16 (`prefill/ple.cpp:123-125, 149-156`, `prefill/state.hpp:43`). Stated now, with the size of
   the difference between its two paths (0.15 % of `D`).
2. **Section 8 (llama.cpp), rollback.** "recomputes them in the next batch" was wrong for this block: the `N`
   columns of the pending rows are stored and selected, not recomputed (LD:137-198). Rewritten; the scheme is
   also described in section 6, with its limit (batches of one row are final).
3. **Section 6, snapshot scheme.** Added that it cannot return to the state before the pass (`k = 0`), with
   Basalt's check (`commit.cpp:225`), and what an engine needs if it must drop a whole pass.
4. **Section 6, last paragraphs.** "the gather has no state" holds only for a gather finished inside the pass;
   rows read ahead are requests in flight. Added, with a paragraph on why restoring `hist`, `p1`, `p2` is all
   this block needs.
5. **Section 5.** Added: the 9 history rows cannot be rebuilt from token ids (they contain the gate, which needs
   `H`), so a resume point needs saved rows; what the two engines store for it; what else they carry between
   tokens and requests (start marker -1, row cache, read-ahead, keep-alive); the reset at a sequence start.
6. **Section 8, new rows.** llama.cpp: -1 marker, ids from the attention cells, the FP8 table used as it is,
   the non-rollback store, numbers for the multiplication, the open point about predecessors of image positions.
   Basalt: -1 marker, placeholder ids at image and video positions, the one-row minimum of a commit, read-ahead
   of drafted tokens' rows, the conversation snapshot, tap order of the F16 taps with the count of changed taps,
   `rsqrtf`. Strata: same hash code as Basalt.

Nothing in sections 1 to 4.3, 4.5 to 4.7 and 7 needed a change: ids, cut rule, constants, row addresses, order of
the 16 rows, both projections, the three norms with their eps and gains, the gate with its scale and clamp, tap
order and dilation, the association of the final sum and the state of section 5 are the same in the PyTorch
code, in llama.cpp and in Basalt.

### 11.3 What remains uncertain

- **Predecessors of image positions in llama.cpp.** The function that returns the predecessor ids from the
  attention cells is not among the reference files, so what an image cell gives is unknown (section 8). It
  matters only if this engine is compared with llama.cpp on prompts with images.
- **ggml's operators** (the gather from an FP8 tensor, the accumulation order of its matrix product, its RMS
  norm) are not among the reference files either. The arithmetic attributed to llama.cpp is what its graph asks
  for; Basalt's kernels, written to reproduce ggml, were used as the second witness for sums and rounding order.
- **Basalt's conversion to BF16** in the prompt path (nearest or truncating) and whether every pack takes the
  batched prompt path were not followed further; the 0.15 % assumes round to nearest.
- **Both engines run other table values or other dense weights than the checkpoint's** (Basalt a re-encoded
  table, llama.cpp here a Q6 file), so their good output confirms the structure of this block, not the last
  digits of the values in this file. Open questions 1 and 3 stand as they are.
- **Timing.** Nothing was measured; section 7 and open question 4 are untouched.

