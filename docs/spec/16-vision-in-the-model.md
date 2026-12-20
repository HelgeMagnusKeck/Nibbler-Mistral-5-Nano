# 16 - Images and video in the language model

Written 2026-12-11 from the PyTorch model code and the checkpoint's own processor and encoder, compared with
llama.cpp, Basalt 0.7.1 and SGLang. It covers the way from the tower's output to the text model: the prompt tokens,
the positions, the embedding rows and the drafter. The tower itself (pixels to rows of 2048) is not covered here
(`src/vision`).

Nothing here was run against PyTorch (there is no torch on this machine). Two checks were done on the CPU:

- **verified (positions)**: the position rule was written twice, once as a transcription of `get_rope_index` and
  once as the closed form of section 3.3, and both were compared on 2000 random layouts of text, images and video
  groups. They agree everywhere. Without media the positions equal the cell index, and no position is ever larger
  than its cell. The worked examples in 3.4 are that script's output.
- **measured (sensitivity)**: `tools/ref/forward_ref.py` (our numpy model) was run with three-axis positions and
  stand-in image rows, to see how far the logits move when one part is done wrong (section 8).

| tag | source |
|---|---|
| `M` | `<ref>/transformers/qwen4_moe/modeling_qwen4_moe.py` - ground truth |
| `VU` | `<ref>/web/transformers-vision-utils/vision_utils.py` - the transformers helper `M` imports (M:64-68) |
| `PQ` | checkpoint `processing_qwen4.py` (the checkpoint's processor) |
| `EQ` | checkpoint `encoding_qwen4.py` (the checkpoint's prompt encoder) |
| `CT` | checkpoint `tokenizer-compat/chat_template.jinja` |
| `CFG` | checkpoint `config.json`, `preprocessor_config.json`, `video_preprocessor_config.json` |
| `L`, `LS` | `<ref>/llama.cpp/src-models/qwen4exp.cpp`, `.../common/speculative.cpp` |
| `B` | `<basalt>-0.7.1/` |
| `SG` | public SGLang, `<ref>/web/sglang/python/sglang/srt/` |
| checkpoint | `<models>/RadixArk-Qwen4-35B-A3B-NVFP4` |

Notation: a **cell** is a token's index in the sequence (0, 1, 2, ...): the KV cell, the GDN step and the PLE ring
position. A **position** is the rotary angle input. Without media the two are the same. **Pad** means one
`<|image_pad|>` (248056) or `<|video_pad|>` (248057) token. A **span** is one run of pads, which is one image or one
video frame group. It has a merged grid `gh x gw` (rows of the tower output: `gh = grid_h / 2`, `gw = grid_w / 2`).

## 1. Summary

1. **The prompt**: each image part becomes `<|vision_start|>` + N pads + `<|vision_end|>`, with N = `t*h*w/4`. Each
   video part becomes the template's `<|vision_start|>`, then for each frame group a timestamp text
   `<12.3 seconds>`, an inner `<|vision_start|>`, the group's pads and an inner `<|vision_end|>`, and finally the
   template's `<|vision_end|>`. So the vision markers of a video are nested (2.2).
2. **Embeddings**: at the pad cells, the tower's rows (BF16) replace the token embedding. There is no scale and no
   norm (M:2368-2384). Everything after that is the normal text model. The four hyper-connection streams are four
   copies of that row (M:1665).
3. **PLE and the n-gram hash see the pad id**, not anything derived from the image (M:2350-2355, 2403). Text after
   an image hashes pads as its predecessors.
4. **Positions**: the 10 full-attention layers rotate with three position axes (T, H, W) interleaved over the 32
   frequencies, with axis = frequency index mod 3 (3.1). Text cells stay on one shared position. An image's rows
   have (s, s + row, s + column). Text after an image continues at s + max(gh, gw), so every image shifts all later
   positions down by gh*gw - max(gh, gw). This is the closed form of 3.3.
5. **The indexer's group keys** are rotated at the position of the group's first cell (M:1336-1351). A group that
   starts inside an image takes that image row's three-axis position.
6. **Decode**: position = cell + `rope_deltas`, the same on all three axes (M:2305-2315). The delta is the last
   prompt position + 1 - prompt length (M:2198), and it is never positive.
7. **Text only**: every position equals its cell on all axes. The interleaving then picks the same value for every
   frequency, so the angles are exactly the 1D angles of today.
8. **Nothing else uses positions.** GDN, the PLE convolution, the n-gram hash, MoE and the hyper-connections work
   on cells. The drafter has its own 1D rope on cells (section 5).
9. **Video**: each frame group (2 frames) is its own span. Its T axis is the span's start like an image's, and time
   is carried only by the timestamp text (6). The tower attends within one frame group only (VU:42-65).
10. There is no deepstack injection (`deepstack_visual_indexes: []`, CFG `config.json:129`). Image rows are not
    special in the text model's masks: attention stays causal over all cells (M:1644-1656).

## 2. Prompt: how image and video parts become tokens

### 2.1 What the template emits

The checkpoint's encoder writes one fixed marker per media part, in every role that can carry content (system,
user, tool and assistant, EQ:373, 384, 389, 401):

- image: `<|vision_start|><|image_pad|><|vision_end|>` (EQ:697-704)
- video: `<|vision_start|><|video_pad|><|vision_end|>` (EQ:697-704)

The jinja template does the same (CT:24-27). The ids are `<|vision_start|>` 248053, `<|vision_end|>` 248054,
`<|image_pad|>` 248056 and `<|video_pad|>` 248057 (CFG `config.json:5, 127, 144, 145`).

### 2.2 How the processor widens the pad

The processor works on token ids. Every single pad id is replaced by the tokens of a replacement string
(`_expand_pad_ids`, PQ:591-617). The string is tokenized with special tokens allowed. Only the pad is replaced; the
template's `<|vision_start|>` and `<|vision_end|>` around it stay.

- **Image** (`replace_image_token`, PQ:164-169): the pad becomes `prod(grid_thw) / 4` pads. For an image
  `grid_t` = 1, so N = gh * gw. The image then reads `<|vision_start|>` + N x 248056 + `<|vision_end|>`.
- **Video** (`replace_video_token`, PQ:171-201): the pad becomes, for each temporal group f = 0 .. grid_t - 1:

  `<{t_f:.1f} seconds>` `<|vision_start|>` + (grid_h*grid_w/4) x 248057 + `<|vision_end|>`

  Together with the template's own markers, a two-group video reads:

  `<|vision_start|><0.5 seconds><|vision_start|>[pads]<|vision_end|><1.5 seconds><|vision_start|>[pads]<|vision_end|><|vision_end|>`

  So the markers are nested. This is how the checkpoint's own processor builds it, and Basalt's front end
  reproduces it deliberately (B `serve/models/qwen4.py:121-124`: "Qwen4's processor replaces only the marker's
  pad"). Qwen3-VL's processor replaced the whole marker instead (B `serve/models/qwen.py:34-36`); that form is not
  this model's.

- The timestamp text is ordinary text (it is not a special token). It sits between special tokens, so it
  tokenizes the same whether alone or inside the whole replacement string.

### 2.3 Timestamps (PQ:203-217)

- The sampled frame indices are padded to a multiple of `temporal_patch_size` (2) by repeating the last index.
- Each index becomes `idx / fps`, with fps = the video's frame rate, or 24 if unknown (PQ:180-186).
- Each group of 2 frames gets the **midpoint** of its two times (PQ:213). It gets the first time only if the video
  processor has `timestamp_anchor == "start"`. The checkpoint's `video_preprocessor_config.json` names
  transformers' `Qwen3VLVideoProcessor`, and that class has no such attribute, so it is the midpoint.
  The class samples 2 frames per second, at least 4 and at most 768 frames (public copy
  `<ref>/web/transformers-vision/models_qwen3_vl_video_processing_qwen3_vl.py:112-134`).
- The time is printed with one decimal (`f"{t:.1f}"`), correctly rounded from the binary double.

### 2.4 Token types

`mm_token_type_ids` (PQ:406) is 1 for 248056, 2 for 248057 and 0 for every other token. `<|vision_start|>`,
`<|vision_end|>` and the timestamp text count as text for the positions (3.2).

### 2.5 Sizes (CFG)

- Images: `preprocessor_config.json` allows 65,536 to 16,777,216 pixels. With 16 x 16 patches and 2 x 2 merging,
  one row covers 32 x 32 pixels, so an image is 64 to 16,384 rows. Basalt uses 16,384 as well
  (B `vision_geometry.hpp`).
- Video: `video_preprocessor_config.json` gives a total budget of 4,096 to 25,165,824 pixels over all frames. One row
  covers 32 x 32 pixels x 2 frames, so a video is at most 12,288 rows (Basalt: `video_max_tokens` 12288).
- The frame sampling (fps, frame count) belongs to the media side and is not covered here.

### 2.6 Nibbler today

- `src/chat` already emits the checkpoint's markers. The parts `image_url`, `input_image` and `image` become images,
  and `video_url`, `input_video` and `video` become videos (`src/chat/encoder.cpp:413-416`).
- The pad is written by `fixed(kImage / kVideo)` (`encoder.cpp:704-707`). `Prompt::media` records the part, and
  `Media::token` is the index of the pad (`encoder.cpp:820`; `chat.h:53-61`).
- The server refuses any request with media with a 400 (`src/server/generate.cpp:1243`). `/health` and `/props`
  report no vision (`src/server/server.cpp:297, 311`).

What must change: after the media side knows each grid, every pad is replaced as in 2.2, and the token indices of
`segments`, `turns` and the later `media` entries shift by the added tokens. Video needs the tokenizer for the
timestamp text. The `src/chat/README.md` "Open points" already names this step.

## 3. Positions

### 3.1 The rotary embedding with three axes (M:1041-1102)

- `head_dim` 256, `partial_rotary_factor` 0.25: 64 rotated dims, 32 frequencies.
  `inv_freq[i] = 1e7^(-i/32)`, the same as text-only (spec 03 4.2).
- `position_ids` has 3 rows (T, H, W). For each axis, `freqs[a][i] = pos[a] * inv_freq[i]`, then cos and sin
  (M:1081-1091).
- `recomposition_frequencies` (M:1093-1102) starts from the T row. It overwrites frequencies 1, 4, ..., 31 from H
  (`slice(1, 33, 3)`) and 2, 5, ..., 29 from W (`slice(2, 30, 3)`). So **frequency i uses axis i mod 3**:
  T has 11 frequencies (0, 3, ..., 30), H has 11 and W has 10. `mrope_section` [11, 11, 10] only sets where the H
  and W slices end.
- The result is concatenated twice (64 values). The rotation is the NeoX pair (i, i + 32), the same as text
  (spec 03 4.2).
- The same cos and sin rotate q, k and the indexer queries of the 10 full-attention layers (M:1402-1491,
  1295-1362).
- The reference casts cos and sin to the activation dtype (M:1091). Our engine keeps them in float32 (spec 03 4.2).
  That does not change with media.

Our spec 03 section 4.2 (lines 176-218) already states the axis rule and that text-only reduces to one axis. It
leaves the positions of image rows to this file.

### 3.2 `get_rope_index` (M:2109-2200)

For one sequence:

1. For video only: each video's `grid_thw` row is repeated `grid_t` times with t set to 1 (M:2144-2146). Every
   temporal group becomes an image-like grid of its own.
2. The token types (2.4) are grouped into runs of equal type (`itertools.groupby`, M:2169-2173).
3. `current_pos` starts at 0. Runs in order:
   - text run of length n: positions `current_pos + arange(n)` on all 3 axes; `current_pos += n` (M:2179-2184).
   - pad run (image or one video group): the next grid of that kind. `get_vision_position_ids(current_pos, grid, 1,
     2)` (M:2057-2107) gives, with gh = grid_h/2 and gw = grid_w/2 and t = 1:
     - T = `arange(1) * 1 + current_pos`, which is `current_pos` for every row;
     - H = `current_pos + arange(gh)`, W = `current_pos + arange(gw)`;
     - the rows come from a meshgrid in (t, h, w) order with w fastest. So row j of the span is
       `(s, s + j // gw, s + j % gw)` with s = `current_pos`.
     - Then `current_pos = max + 1 = s + max(gh, gw)` (M:2192).
4. `rope_deltas = max over all positions + 1 - sequence length` (M:2198).

Two images with no text between them would form one run and take only one grid. That cannot happen, because every
span has its own `<|vision_start|>` / `<|vision_end|>`.

### 3.3 Closed form (what the engine computes)

- Let D(c) be the shift at cell c. D = 0 before the first span.
- Span k covers cells a_k .. a_k + gh*gw - 1. It starts at s_k = a_k + D_k, and its row j sits at
  `(s_k, s_k + j // gw, s_k + j % gw)`.
- After the span, D_{k+1} = D_k + max(gh, gw) - gh*gw.
- A text cell c sits at c + D(c) on all three axes, where D(c) is the D after the last span that ends at or before
  c.
- `rope_deltas` is the final D.
- D never grows, and no position is larger than its cell.

Both forms agree on 2000 random layouts (verified, see the header).

### 3.4 Worked examples (verified)

**Example 1**: 3 text tokens, `<|vision_start|>`, an image with gh=2 and gw=3, `<|vision_end|>`, 2 text tokens.
Delta = 3 - 6 = -3.

| cells | tokens | (T, H, W) |
|---|---|---|
| 0, 1, 2 | text | (0,0,0), (1,1,1), (2,2,2) |
| 3 | vision_start | (3,3,3) |
| 4 .. 9 | 6 pads | (4,4,4), (4,4,5), (4,4,6), (4,5,4), (4,5,5), (4,5,6) |
| 10 | vision_end | (7,7,7) |
| 11, 12 | text | (8,8,8), (9,9,9) |
| 13, 14, 15 | decode | 10, 11, 12 on all axes (cell - 3) |

**Example 2**: 2 text tokens, then a video of two 2 x 2 groups (the timestamp text stands in as 2 tokens each),
then 1 text token. Delta = -4.

| cells | tokens | (T, H, W) |
|---|---|---|
| 0, 1 | text | 0, 1 |
| 2 | outer vision_start | 2 |
| 3, 4 | timestamp | 3, 4 |
| 5 | vision_start | 5 |
| 6 .. 9 | group 1 | (6,6,6), (6,6,7), (6,7,6), (6,7,7) |
| 10 | vision_end | 8 |
| 11, 12 | timestamp | 9, 10 |
| 13 | vision_start | 11 |
| 14 .. 17 | group 2 | (12,12,12), (12,12,13), (12,13,12), (12,13,13) |
| 18 | vision_end | 14 |
| 19 | outer vision_end | 15 |
| 20 | text | 16 |

### 3.5 Decode and later reads

- **First call** (`_prepare_position_ids_for_generation`, M:2720-2759): `get_rope_index` runs over the whole
  prompt and the model keeps `rope_deltas`. The result is 4 rows: row 0 is the plain text position, which the text
  model drops (M:1639-1640), and rows 1-3 are T, H and W.
- **Every later call without new media**: position = `arange(cache_len, cache_len + n) + rope_deltas` on all three
  axes (M:2305-2315, M:2732-2734).
- **A call whose uncached tokens hold new media** (M:2731-2734): `get_rope_index` runs again over the **whole**
  `input_ids`. So the ground truth for a cached conversation that gains a new image is the fresh computation over
  the full sequence. That is exactly the closed form of 3.3 applied to all spans, cached ones included.
- Decoded tokens are text. Their group starts (cell & ~3) lie after the prompt's last span as long as the prompt
  ends with at least 4 text tokens after it. The generation prompt `<|vision_end|>...<|im_end|>\n<|im_start|>assistant\n`
  always gives at least 6.

### 3.6 Which layers use positions

- **Only the 10 full-attention layers** (3, 7, ..., 39) use positions. They rotate q, k, the 4 indexer query heads
  and the indexer group keys.
- No position enters the GDN layers (cells only), the PLE block (its convolution runs over cells, M:912-991), the
  n-gram hash (token ids, M:796-908), MoE or the hyper-connections.
- The KV cache, the GDN state and the PLE ring are indexed by cell.

### 3.7 Indexer groups (M:1117-1247, 1295-1362)

- Compression groups are formed by **cell count**: 4 consecutive cells, group g = cells 4g .. 4g+3 (M:1117-1181,
  1184-1247). Positions play no part in forming them.
- The group key is mean -> norm -> rotation with the cos/sin of the group's **first** cell (`cos_groups[:, :, 0]`,
  M:1336-1351; the comment "Retain group-start M-RoPE across decoding steps" is M:1338).
- So with media, the group key of group g uses the three-axis position of cell 4g. That is an image row's
  (s, s + j//gw, s + j%gw) when 4g lies inside a span, and 4g + D(4g) otherwise.
- Our kernel rotates group keys at `row.pos & ~3` (`src/kern/qsa/qsa.cu` prep_kernel, line 208). For text that is
  the position of cell 4g. With media it is wrong: (c + D) & ~3 is not (c & ~3) + D in general, and an image cell
  has no single position.
- The selection threshold (all cells up to 2051, spec 03) counts cells, not positions.

### 3.8 Text only reduces to 1D, exactly

Without pads, every cell is in a text run, `current_pos` = cell, and `rope_deltas` = 0. All three rows are equal, so
each frequency's angle is `float(p) * inv_freq[i]` for the same p. That is bit for bit today's `rope_lane(p, i)`
(`qsa.cu:30-36`). A three-axis kernel that picks the axis by `i % 3` therefore gives identical bits for text-only
requests.

## 4. Embeddings

### 4.1 The replacement (M:2324-2409)

- `inputs_embeds = embed_tokens(input_ids)` for all tokens, pads included (M:2348).
- The tower's merged rows (`pooler_output`, split per image by `prod(grid_thw) / 4`, M:2217-2228) are concatenated,
  cast to the embedding dtype BF16, and written over the pad rows in order: `masked_scatter(image_mask, ...)`
  (M:2368-2376). Video rows follow the same way (M:2377-2384).
- `get_placeholder_mask` (M:2230-2269) checks that the number of pads equals the number of rows.
- Nothing of the pad's own embedding remains. There is **no scale, norm or projection** between the tower's output
  and the text model.
- The order is reading order. Within one span, row j is merged grid cell (j // gw, j % gw), row-major, the same
  order as the positions of 3.2. The tower must deliver its rows in that order.

### 4.2 Hyper-connection streams

`hidden_states.repeat(1, 1, hc_count)` (M:1665): the 4 streams start as 4 copies of the row (spec 01 4.2 step 4),
image rows like any other. Nothing in the hyper-connections looks at token types.

### 4.3 PLE and the n-gram embedding

- `ple_input_ids = input_ids` (M:2350-2355), passed as `ple_input_ids` to the text model (M:2403). These are the
  original ids, so **pad cells hash the pad id**.
- `conv_mask` replaces ids by EOS only at padding (attention mask 0, M:1657-1661). There is no padding in a single
  sequence.
- So inside an image every n-gram row is (pad, pad, pad), except the first two rows of the span, which mix in
  `<|image_pad|>` with `<|vision_start|>` and the token before it. Text after an image hashes
  (`<|vision_end|>`, pad) and so on. The n-gram context is cut only at EOS 248044 (spec 06 4.1).
- The PLE query is the streams, so it does see the image rows. The PLE key comes from the n-gram rows.
- Spec 06 section 4.1 (lines 273-275) already says that image positions hash the pad id.

What the engines do:

- **Basalt** reads image rows through the normal prompt path with the pad token as id, so PLE sees the pad id.
- **llama.cpp** has no token id for an embedding row. It stands in `ple_image_token_id` from the GGUF, or EOS if the
  file has none (L:111-119, 1316-1325), for every embedding row. Video rows would therefore hash the image pad, or
  EOS, not 248057. That is a small deviation from the reference.

### 4.4 Scale of the tower output

The reference adds nothing. The tower's merger ends in a linear layer to 2048 (the tower's side). Its typical
magnitude relative to text embedding rows is not known here; no tower output was computed for this file.

## 5. The DFlash 2 drafter with images

### 5.1 What the drafter sees (spec 08)

- The drafter reads the target's tapped hidden states of context cells and has its own 1D rope over all 128 dims,
  theta 1e7 (spec 08 header).
- Its commit takes the taps and the position only, never context token embeddings (spec 08 4.2). So image rows
  enter the drafter as taps like any other row.
- The anchor and the drafted block are always text (decode).

### 5.2 Which position the drafter uses

| engine | drafter position of a context or draft row | image rows |
|---|---|---|
| SGLang (the checkpoint's runtime) | absolute cell: `prefix_lens + offsets`, `compute_position(draft_seq_lens, ctx_lens)` (SG `speculative/dflash_worker_v2.py` about 3798, 3925-3990; `models/dflash.py:340-420`) | committed like text |
| Basalt | `pos + t` for all three axes, with pos the cell (B `decode/dflash2.cpp:568`, `:676`) | committed like text |
| llama.cpp | `pos[0]`, the M-RoPE text position (LS:316, 1237, 1269) | skipped: "an M-RoPE image pins all its rows to one position" (LS:1222-1227) |

Two of the three, including the runtime the checkpoint names, use the cell index and keep image rows. Our engine
uses the cell index already (spec 08). With media, it needs no change to stay with SGLang. Which form the drafter
was trained with is not documented. Acceptance after images is the measurement that decides it (open question 2).

## 6. Video

- **Groups**: `video_grid_thw` = (T, H, W) with T = number of frames / 2. Each temporal group is its own span of
  H*W/4 rows, with its own timestamp text and inner markers (2.2), and gets its own grid in `get_rope_index`
  (M:2144-2146).
- **Positions**: a group's T axis is its start s, like an image. Its H and W axes are s + row and s + column, and
  the next text continues at s + max(gh, gw). There is no temporal position axis across groups: the time between
  frames reaches the model only through the timestamp text, plus the cells the text and markers take.
  `get_vision_position_ids` has a `time_interval` argument, but `get_rope_index` passes the default 1 and t is 1
  (M:2188-2190).
- **Attention groups in the tower**: `get_vision_cu_seqlens` with `merge_temporal=False` (the default, M:2000 ->
  VU:68-78) makes each temporal group (h*w patches) its own attention segment (VU:42-65). So the tower's output for
  a group depends only on that group's two frames, apart from the learned position table, which is the same for
  every group. **A video is a sequence of independent two-frame images** for the tower, and each group can be
  computed and cached on its own. In the text model, attention stays causal over all cells (M:1644-1656: the masks
  take no token types).
- **Timestamps**: 2.3. They are text in the prompt and nothing more.

## 7. Nibbler today: where each fact lands

| fact | engine place today |
|---|---|
| embedding row per cell | `hc::Read` with `Source::kEmbed`: `emb + id * 2048` in `src/kern/hc/common.cuh` `source4` / `source1` (lines 156-176) and `chunk.cu` `source8` (line 52) |
| rope per row | `src/kern/qsa/qsa.cu` `prep_kernel`: warp 0 rotates at `row.pos`, warp 22 at `row.pos & ~3` (line 208); `row.pos = pos0 + r - row0` from `qsa::Slot` |
| PLE ids | `ple::Row{id, prev1, prev2, pos, slot}` filled in `Core::Impl::job_fill_chunk` / `fill` from the token ids |
| drafter positions | `kern::DraftCommitRow{ring, pos}`, with pos the cell |
| prompt tokens with media | `src/chat` writes one pad per part; the server refuses media (2.6) |

## 8. How much each part matters (measured on the numpy reference)

Setup, run with `tools/ref/forward_ref.py` on the CPU, 89 s:

- Prompt: `<|im_start|>user\n<|vision_start|>` + 64 pads (gh=4, gw=16) + `<|vision_end|>What is shown in the picture?
  Answer in one word.<|im_end|>\n<|im_start|>assistant\n`. That is 86 cells, image at cells 4..67, delta -48.
- Image rows: stand-ins, the BF16 embedding rows of a 64-token English sentence. These are not real tower output.
- Logits compared at the 17 text rows after `<|vision_end|>`, each variant against variant A (the reference form).

| variant | KL max / mean | max abs logit change (last row) | top-1 agrees |
|---|---|---|---|
| B: 1D positions (cell index everywhere) | 0.759 / 0.136 | 6.42 (5.23) | 17 of 17 |
| C: three axes on the image, but delta forgotten after it | 0.853 / 0.125 | 6.83 (5.16) | 16 of 17 |
| D: PLE/n-gram hash the stand-in text ids instead of the pad | 7.86 / 0.827 | 10.69 (6.27) | 12 of 17 |

Every mistake lies far outside the engine-vs-reference bounds of the existing `ref` test (`tests/forward`: logits
0.2 absolute, KL max 0.15 / mean 0.03). So a reference fixture with an image catches each of them.

The top-1 hardly moves in B and C. A test that only checks greedy text would miss a position bug.

The last row predicts `<think>` with probability about 1 in all variants, so the last row alone is a weak check.

Scratch scripts, kept only in the session scratchpad of the agent that wrote this file (they may be gone):
`%USERPROFILE%/AppData/Local/Temp/claude/s/811360080357/scratchpad/mrope_positions.py` (the two position forms)
and `.../scratchpad/vision_sensitivity.py` (this table: a subclass of `forward_ref.Model` that overrides `rope`,
`embed` and the positions given to `attn`).

## 9. Open questions

1. **Video form.** The nested markers of 2.2 come from the checkpoint's own processor. Whether the model was
   trained with that nesting or with the Qwen3-VL form (no outer markers) is not documented. We follow the
   checkpoint's processor, as Basalt does.
2. **Drafter positions after media.** SGLang and Basalt use the cell. llama.cpp uses the M-RoPE text position and
   skips image rows. Training is not documented. Measure acceptance after an image both ways if it disappoints.
3. **Scale of real tower rows.** Section 8 used text embedding rows as stand-ins. Real tower rows may differ in
   norm, which changes how strongly positions and PLE matter. The numbers in 8 show the order of size, not the
   real values.
4. **Video sampling** (fps, number of frames) is the media side's choice. The defaults of 2.3 (2 frames per
   second, 4 to 768 frames, midpoint anchor) come from the transformers class the checkpoint names, not from the
   checkpoint itself. Basalt's and SGLang's video defaults were not compared.
5. No PyTorch run was possible. Every statement here comes from reading the code. The position rule was
   cross-checked by two independent transcriptions, not against PyTorch output.
