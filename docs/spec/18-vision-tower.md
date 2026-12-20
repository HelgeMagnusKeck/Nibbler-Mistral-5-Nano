# 18 - The vision tower: patch rows to LM embeddings

Written 2026-12-11 from the PyTorch model code and the checkpoint, for `src/vision` (the GPU tower),
`tools/vision/vision_ref.py` (a float64 numpy reference) and `tests/vision` (the tests and the benchmark). Spec 17
makes the patch rows from pictures and videos; spec 16 puts the tower's output into the language model. This file
covers what lies between: 1536 float32 values per patch in, one 2048-wide BF16 row per 2 x 2 patches out.

Sources (read, never run):

- `M` = `<ref>\transformers\qwen4_moe\modeling_qwen4_moe.py`: the rotary table (`M:1707-1761`), MLP
  (`M:1764-1774`), patch embedding (`M:1777-1794`), merger (`M:1797-1810`), rotation (`M:1813-1824`), attention
  (`M:1827-1907`), block (`M:1910-1938`), the model (`M:1941-2025`).
- `VU` = transformers' `vision_utils.py` (downloaded to `<ref>\web\transformers-vision-utils\`):
  attention segments (`VU:42-78`), position ids (`VU:81-127`), interpolation taps and weights (`VU:191-290`).
- The checkpoint's `config.json` (`vision_config`) and its 333 `model.visual.*` tensors (`docs/spec/tensors-main.tsv`).

## 1. Contracts

### 1.1 Input

`encode(patches, on_device, grids, stream)` takes the rows of one or more pictures and videos, one after the other
in the order of `grids`:

- **Rows**: float32 `[N][1536]`, `N = sum of t * h * w` over the grids, in host memory or (`on_device`) in device
  memory. Host rows are copied before `encode` returns; device rows must stay until the stream has run.
- **Grid** (`grid_thw`): `t` temporal patches (frame pairs), `h` and `w` patches along height and width, both even
  and at least 2 (spec 17 sizes pictures in multiples of 32 pixels, so they always are).
- **Row order** in one grid: temporal patch `s`, then the 2 x 2 merge windows in reading order, then the four
  patches of a window in reading order. Patch `(py, px)` of temporal patch `s` is row
  `s * h * w + ((py / 2) * (w / 2) + px / 2) * 4 + (py % 2) * 2 + px % 2`.
- **Values in a row**: index `c * 512 + f * 256 + y * 16 + x` is channel `c` (R, G, B) of pixel `(y, x)` of the
  patch in frame `f` of the pair (`f` = 0, 1). A picture fills both frames with itself; a video's temporal patch `s`
  holds frames `2s` and `2s + 1`. This is the view `(3, 2, 16, 16)` the patch embedding takes (`M:1788-1794`).
- **Value**: `(float(u8) - 127.5f) / 127.5f` in float32 (mean and std 0.5, spec 17 section 4.3).

`src/media` (spec 17 section 7) writes exactly this layout (`preprocess_image`, `preprocess_video`).

### 1.2 Output

- **`output()`**: device BF16 `[N / 4][2048]`, valid until the next `encode`, ordered on `stream`.
  `copy_output(host, tokens, stream)` copies it to float32 on the host and waits.
- **Order**: the grids one after the other; inside a grid, temporal patch after temporal patch; inside a temporal
  patch, row-major over the merged grid: token `j` of temporal patch `s` is merged cell `(j / (w/2), j % (w/2))` and
  sits at `s * (h/2) * (w/2) + j`. This is the order spec 16 (section 4.3) assumes for the image pad cells: confirmed.
- **Video frame groups are independent**: every temporal patch is its own attention segment (`VU:42-65`,
  `merge_temporal=False` is what `M:2000` uses), and position embedding and rotary angles depend only on `(row,
  col)`, the same for every temporal patch. A video of `T` groups gives the same rows as `T` pictures of `t = 1`
  holding the same frame pairs (up to the order of float sums). This is what spec 16 section 7 assumes: confirmed.
- No scale or norm follows; the rows go into the embedding as they are (spec 16 section 4.4).

### 1.3 API (`src/vision/tower.h`, namespace `fp4::vision`, errors as `fp4::Result<T>`)

```
struct Grid { int t = 1, h = 0, w = 0; };                        // rows_of(g) = t*h*w, tokens_of(g) = rows / 4
struct TowerOptions { path model_dir; int max_rows = 16384; };
static Result<unique_ptr<Tower>> Tower::load(const TowerOptions&, cudaStream_t);
Result<int>  encode(const float* patches, bool on_device, span<const Grid> grids, cudaStream_t, int blocks = 27);
const bf16_t* output() const;                                  // device [tokens][2048]
const float*  hidden() const;                                  // device float32 [rows][1152], the residual stream
Result<void> copy_output(float* host, int tokens, cudaStream_t) const;
Result<void> set_profile(bool); std::string profile_report() const;
MemoryUse memory() const;  int max_rows() const;  double load_seconds() const;
```

`max_rows` bounds the rows of one `encode` (all its grids together) and sizes the workspace. `encode` is not
thread-safe; one call at a time. `blocks < 27` stops after that many blocks without the merger (tests read
`hidden()` then). `encode` allocates nothing; it copies two small tables (images, attention tiles) and enqueues
about 10 launches per block.

## 2. Config (`config.json`, `vision_config`)

| Value | Checkpoint | Note |
| --- | --- | --- |
| depth | 27 | blocks |
| hidden_size | 1152 | 16 heads x 72 |
| num_heads | 16 | head dim 72 = 1152 / 16 |
| intermediate_size | 4304 | block MLP |
| patch_size, temporal_patch_size | 16, 2 | 3 x 2 x 16 x 16 = 1536 values per row |
| spatial_merge_size | 2 | 4 rows per LM token, merged width 4608 |
| out_hidden_size | 2048 | the LM's width |
| num_position_embeddings | 2304 | a learned 48 x 48 grid |
| hidden_act | gelu_pytorch_tanh | block MLP only; the merger uses `nn.GELU()` (erf form, `M:1804`) |
| deepstack_visual_indexes | [] | no deepstack outputs |
| rope_parameters | absent | defaults: `rope_type` axial, theta 10000 |
| LayerNorm eps | 1e-6 | hard-coded (`M:1802, 1913-1914`) |

`load()` checks every one of these (`check_config` in `tower.cpp`) and refuses a checkpoint with other values: the
kernels are compiled for this geometry.

## 3. Tensors (all BF16 in the checkpoint; prefix `model.visual.`)

| Name | Shape | On the GPU |
| --- | --- | --- |
| `patch_embed.proj.weight` | [1152, 3, 2, 16, 16] | BF16, used as [1152][1536] (the Conv3d with stride = kernel is a product) |
| `patch_embed.proj.bias` | [1152] | float32 (bias of a float32-out product) |
| `pos_embed.weight` | [2304, 1152] | BF16 |
| `blocks.{0..26}.norm1.weight/.bias`, `norm2.*` | [1152] | float32 |
| `blocks.N.attn.qkv.weight` / `.bias` | [3456, 1152] / [3456] | BF16 / BF16 |
| `blocks.N.attn.proj.weight` / `.bias` | [1152, 1152] / [1152] | BF16 / float32 |
| `blocks.N.mlp.linear_fc1.weight` / `.bias` | [4304, 1152] / [4304] | BF16 / BF16 |
| `blocks.N.mlp.linear_fc2.weight` / `.bias` | [1152, 4304] / [1152] | BF16 / float32 |
| `merger.norm.weight` / `.bias` | [1152] | float32 |
| `merger.linear_fc1.weight` / `.bias` | [4608, 4608] / [4608] | BF16 / BF16 |
| `merger.linear_fc2.weight` / `.bias` | [2048, 4608] / [2048] | BF16 / BF16 |

333 tensors, 0.83 GiB. One copy on the GPU: the matrices as stored, the 1-D tensors either as stored (biases of
BF16-out products, as the product's store reads them) or widened to float32 once at load (LayerNorm
parameters and biases of float32-out products). Nothing is kept on the host.

## 4. Math

`P` = patch rows of the call, `x` the input rows. All products are `y = x W^T + b` with `W` as stored.

### 4.1 Patch embedding (`M:1777-1794`)

`h0 = x W_patch^T + b_patch`, `W_patch` viewed as [1152][1536]: the Conv3d's kernel equals its stride, so it is one
product per row, with the row's values in the order (c, f, y, x) of 1.1.

### 4.2 Position embedding (`M:1980-1996`, `VU:191-290`)

The 48 x 48 table is resampled to the grid's `h x w` by bilinear interpolation with `align_corners = True`, border
clamp, per patch (row, col) of 1.1 (the same for every temporal patch, `VU:81-127`). Per axis, in float32 as PyTorch:

    src  = float(index * 47) / float(max(size - 1, 1))
    f    = floor(src), frac = src - f
    taps = min(f, 47), min(f + 1, 47)
    w0   = max(1 - |frac|, 0), w1 = max(1 - |frac - 1|, 0)

`h0 += sum over the 2 x 2 taps of w_row * w_col * table[tap_row * 48 + tap_col]` (the weight product in float32).

### 4.3 Rotary angles (`M:1707-1761`, `M:1813-1824`)

`inv_freq[j] = 1 / 10000^(2j / 36)`, `j < 18`, float32. For the patch at (row, col): `angle[i] = row * inv_freq[i]`
for `i < 18` and `col * inv_freq[i - 18]` for `18 <= i < 36` (float32 products), and the 72-wide cos and sin are
those 36 values twice. Rotation of q and k of every head: `out = v * cos + rotate_half(v) * sin`, so element `i < 36`
pairs with `i + 36`: `(a, b) -> (a cos - b sin, b cos + a sin)` with the angle of pair `i`.

### 4.4 Block (`M:1910-1938`), 27 times

    x1  = LayerNorm(h) * norm1.w + norm1.b                (eps 1e-6)
    q, k, v = x1 W_qkv^T + b_qkv                          q = [0, 1152), k = [1152, 2304), v = [2304, 3456);
                                                          head n at n * 72 inside each (M:1850-1852)
    q, k = rotate(q), rotate(k)                           4.3
    o   = softmax(q k^T / sqrt(72)) v                     per head, per attention segment (4.5), non-causal
    h   = h + o W_proj^T + b_proj
    x2  = LayerNorm(h) * norm2.w + norm2.b
    h   = h + gelu_tanh(x2 W_fc1^T + b_fc1) W_fc2^T + b_fc2
    gelu_tanh(z) = 0.5 z (1 + tanh(0.7978845608 (z + 0.044715 z^3)))

### 4.5 Attention segments (`VU:42-78`, `M:1863-1907`)

`cu_seqlens` cuts the rows into segments of `h * w` rows: one per temporal patch of every grid. A row attends to all
rows of its segment and to nothing else: no mask inside a segment, nothing across pictures, nothing across a
video's frame pairs.

### 4.6 Merger (`M:1797-1810`)

    m  = LayerNorm(h) * merger.norm.w + merger.norm.b     per row of 1152
    m  = m viewed as [P / 4][4608]                         the 4 rows of a merge window are consecutive (1.1)
    out = gelu_erf(m W_m1^T + b_m1) W_m2^T + b_m2          gelu_erf(z) = 0.5 z (1 + erf(z / sqrt 2))

## 5. The GPU tower (`src/vision`)

Per call, in stream order (`tower.cpp` `encode`):

| Step | Work | Kind |
| --- | --- | --- |
| input | host rows copied to the device (if not there), float32 -> BF16 | `to_bf16` |
| patch | `h = x W_patch^T + b` into the float32 residual `h` | `gemm`, float32 out |
| pos | `h += ` resampled position row; the (cos, sin) table of 36 pairs per row | `pos_and_rope` |
| per block | LayerNorm `h` -> BF16 `x` | `layer_norm` |
| | `qkv = x W_qkv^T + b` (BF16) | `gemm`, BF16 out |
| | rotate q and k in place | `rope_inplace` |
| | attention per segment -> BF16 `x` | `attention` (own flash kernel) |
| | `h += x W_proj^T + b` | `gemm`, added to float32 `h` |
| | LayerNorm `h` -> BF16 `x` | `layer_norm` |
| | `mid = gelu_tanh(x W_fc1^T + b)` (BF16) | `gemm`, tanh GELU in its store |
| | `h += mid W_fc2^T + b` | `gemm`, added to float32 `h` |
| merger | LayerNorm `h` -> BF16; `[P][1152]` is `[P/4][4608]` as it stands | `layer_norm` |
| | `mid = x W_m1^T + b` (BF16); `gelu_erf` in place | `gemm`, `gelu_erf` |
| | `out = mid W_m2^T + b` (BF16) | `gemm`, BF16 out |

- **Products**: our own `gemm` (src/vision/gemm.cu, 7.2), BF16 inputs on tensor cores, float32 sums, row-major
  `y[n][m] = x[n][k] w[m][k]^T + b[m]`. The bias and the step after the product (BF16, BF16 through the tanh GELU,
  float32, or added to float32 `y`) are done in its store. The GELU is the tanh form (`gelu_pytorch_tanh`):
  `vision_kernels` checks it on every BF16 input in [-12, 12] (6.4).
- **Residual**: float32 throughout. proj and fc2 add into it in the product's store. Writing their output as BF16
  and adding it in the next LayerNorm was 10-15 % faster on those products but doubled the error after one block
  (residual after block 1: 0.29 % against 0.15 % relative RMS) and failed the golden test (min cosine 0.9969).
- **LayerNorm** (`kernels.cu`): one warp per row, the 1152 values in registers; shifted by the row's first value
  before the sums, two passes (mean, then variance of the centred values). A plain float32 sum lost thousands of
  BF16 steps on rows whose mean is 10^5 times their spread; the shifted form is within 0.74 steps (6.4).
- **Rotary**: `pos_and_rope` writes 36 (cos, sin) float32 pairs per row once per call (sincosf of the float32 angle);
  `rope_inplace` turns q and k in the qkv rows (8-byte words, pairs `i` and `i + 36`).
- **Attention** (`attention.cu`): one CTA per (128 queries of a segment, head); 8 warps of 16 queries; keys and values
  in tiles of 64 through a cp.async double buffer; S = Q K^T with mma.sync m16n8k16 + m16n8k8 (72 = 4 x 16 + 8), an
  online softmax (exp2 of pre-scaled logits), P rounded to BF16 and P V with mma.sync (V via ldmatrix.trans). Q, K,
  V are read straight from the qkv rows (144-byte pieces at a row stride of 6912 bytes: ldmatrix on 8 rows 144 bytes
  apart touches 8 different 16-byte bank groups, no conflict). 128 registers, 37.9 KB static shared memory, 2 CTAs
  per SM. Keys past the end of a segment are zero-filled and masked; the work list is a table of tiles (segment
  start, length, first query), so one launch covers every segment of every grid.
- **Buffers** (one `cudaMalloc`, per row of `max_rows`): residual float32 4608 B, `x` BF16 2304 B, one shared buffer
  of 9216 B (the float32 input and its BF16 copy, then qkv, then the MLP middle), the rotary table 288 B, the output
  1024 B; plus the image and tile tables. 17.04 KiB per row.
- **Load** (`Tower::load`): config check, tensor index, one `cudaMalloc` for the weights, reads in file order with
  Win32 `ReadFile` at offsets through two pinned 32 MiB buffers (one read while the other is copied): 0.2 s (1.0 s
  while the products were cuBLASLt's, whose algorithms were timed at load).

## 6. Numerics and tolerances

### 6.1 Where the GPU rounds

To BF16: the input rows (once), every LayerNorm output (the products' inputs), qkv and q, k after rotation, P inside
attention and the attention output, the fc1 output after GELU, the merger's middle and the final output. Float32:
the residual stream, every product's sums, the softmax, LayerNorm statistics, position resampling, rotary angles.
PyTorch running the checkpoint in BF16 rounds more: it keeps the residual stream itself in BF16 (`M:1931-1937` adds
BF16 tensors), so the GPU tower is closer to the exact result than the reference implementation.

### 6.2 The reference (`tools/vision/vision_ref.py`)

Float64 throughout, the weights exactly; the interpolation weights and rotary angles in float32 exactly as PyTorch
forms them. With `--emulate` it rounds to BF16 where the GPU does (6.1): a model of the GPU's error. Its golden file
(`tests/vision/data/golden.safetensors`, 3.9 MB) holds three synthetic cases as U8 pixels and the float32 output:
`a` 1 x 16 x 16 (64 tokens), `b` 1 x 20 x 32 (not square, 160 tokens), `c` 2 x 8 x 12 (a 4-frame video, 2 groups,
48 tokens). `--debug` adds the residual stream after 0, 1 and 27 blocks (19 MB, kept out of the repo).

    python -I tools/vision/vision_ref.py golden [--model-dir D:/Nibbler/RadixArk-Qwen4-35B-A3B-NVFP4] [--debug] [--out F]
    python -I tools/vision/vision_ref.py spread [--model-dir ...]       BF16 emulation against exact

### 6.3 Measured spread, sensitivity, and the limits of `vision_tower`

| Output against exact | rel RMS | max abs / max abs ref | min row cosine |
| --- | --- | --- | --- |
| BF16 emulation (a, b, c) | 0.92 / 1.11 / 0.84 % | 1.04 / 1.21 / 1.23 % | 0.99969 / 0.99938 / 0.99988 |
| GPU tower (a, b, c) | 0.88 / 1.02 / 0.58 % | 1.05 / 1.25 / 0.48 % | 0.99980 / 0.99893 / 0.99991 |
| GPU tower, LayerNorm without the shift (5) | 0.92 / 1.02 / 1.13 % | 0.98 / 1.33 / 1.57 % | 0.99969 / 0.99964 / 0.99835 |
| block GELU erf instead of tanh | 0.84 / 0.98 / 0.88 % | 1.09 / 1.21 / 0.99 % | 0.99976 / 0.99957 / 0.99947 |
| rotary rows and columns swapped | 87.5 / 91.9 / 81.1 % | 73 / 87 / 75 % | 0.30 / - / 0.40 |
| position resample with align_corners = False | 84.5 / 59.3 / - % | 90 / 88 / - % | - / 0.25 / - |
| video: one segment over both frame pairs (c) | 48.2 % | 94 % | 0.51 |

(A dash: not recorded.) The GPU's residual stream after 0 / 1 / 27 blocks lies 0.10 / 0.15 / 0.69-1.02 % (relative
RMS) from exact; with the unshifted LayerNorm case c's lay 1.01 % after 27 blocks: the residual stream has rows whose
mean is large against their spread, and the shift halves case c's output error. Every structural mistake tried moves the output by 48 % or more; the GELU form moves it by less
than BF16 rounding does, so the whole-tower test cannot see it, and the kernel test (6.4) checks it instead.

Limits (`tests/vision/tower_test.cpp`), per case alone and in one batched call: relative RMS <= 2.5 %, every row's
cosine >= 0.995, max abs error <= 5 % of max |ref|. About twice the measured spread, and at least 19 times below the
smallest structural error. The minimum cosine is set by a few rows of small norm (case c row 5: 0.99835 with the
unshifted LayerNorm, 0.99991 with it), so its limit has more room than the others. The test also
checks that the batched call gives each case the same rows as a call of its own, and that device input gives the
same bits as host input.

### 6.4 Kernel test (`tests/vision/kernels_test.cpp`, `vision_kernels`, random data, no checkpoint)

| Kernel | Check against float64 | Result |
| --- | --- | --- |
| `to_bf16` | 65,536 values, 1 in 8 exactly halfway: round to nearest even | 0 differ |
| `layer_norm` | 777 rows, means up to 300, spreads 1e-3 to 1e3 | worst 0.74 BF16 steps |
| `gelu_erf` (merger) | every BF16 value in [-12, 12]; which form, from the 111 inputs in [-3.5, -1.5] where the two forms round apart | <= 1 step; 111 erf / 0 tanh |
| `gemm` tanh GELU (fc1) | the same inputs through `x I + 0` | <= 1 step from tanh; 111 tanh / 0 erf |
| `gemm` | the 7 call sites' (k, m) x n = 1, 17, 1000, 4096 x the 4 forms; rows past n untouched | 0 of 112 failed; float32 within 0.09 of a 2^-17 sum-of-abs-terms bound, BF16 within half a step more |
| `pos_and_rope` | 10,156 rows of 6 grids (2 x 2 to 100 x 62, t up to 3) | h within 6.1e-7, cos and sin within 6.8e-8 |
| `rope_inplace` | 1000 rows, q and k of 16 heads; v untouched | within 0.5 BF16 steps |
| `attention` | 7 segments of 4 to 1500 rows at odd starts, q and k sd 1.5 and 3; rows between segments untouched | rel RMS 0.16-0.18 %, max abs 1.1e-2 at max |ref| 4.3 |

Limits: one BF16 step for element-wise results (the float32 sum `1 + tanh` near -1 of PyTorch's own form is allowed
its few 1e-7 absolute); for attention 0.8 % relative RMS and 2 % of max |ref| (BF16 P and BF16 output are about
2^-9 relative each).

## 7. Cost (this machine, 2026-12-11)

### 7.1 Time per picture

Synthetic pictures of `n x n` patches (one grid per call), rows already on the device; best of 3 to 5 runs.
"Cool" is the first GPU work of the session; "warm" is the same build after about 30 minutes of GPU tests, with
the SoC hot (nvidia-smi counts software thermal slowdown; the attention kernel alone was 3-20 % slower). Host input
(pageable float32 rows copied in `encode`) adds 0.5 to 15 ms.

| Patches | Pixels a side | Rows -> tokens | Cool | Warm | Attention share (warm profile) |
| --- | --- | --- | --- | --- | --- |
| 28 x 28 | 448 | 784 -> 196 | 13.3-14.1 ms | 17.7-21.1 ms | 12 % |
| 40 x 40 | 640 | 1,600 -> 400 | 30.8-31.7 ms | 35.6-43.9 ms | 20 % |
| 64 x 64 | 1,024 | 4,096 -> 1,024 | 95.4-95.6 ms | 111-140 ms | 41 % |
| 96 x 96 | 1,536 | 9,216 -> 2,304 | 288-301 ms | 317-367 ms | 53 % |
| 128 x 128 | 2,048 | 16,384 -> 4,096 | 706-712 ms | 792-835 ms | 67 % |

The cool ranges span the nearest-count and the exact-count tuning of 7.2. Attention alone (27 launches, one
segment): 1.9 / 26.8-29.2 / 466-494 ms at 28, 64 and 128 (cool; 69-78 TFLOPS at 64 and 128).

Where the time goes at 128 x 128 (warm profile, events after every step, summed over the blocks): attention 562 ms
(67 %), fc2 74 ms, fc1 with GELU 68 ms, qkv 52 ms, proj 33 ms, LayerNorm 25 ms, rotation 18 ms, the rest 6 ms. At
28 x 28 the products are 80 % (qkv 26 %, fc1 25 %, fc2 21 %, proj 9 %), attention 12 %.

Two choices measured on the way (cool, 16,384 rows): the GELU epilogue on fc1 costs 2.23 ms against 2.04 ms for fc1
plus 1.21 ms for the separate GELU pass (about 27 ms per picture); a 128 x 128 picture went from 760 ms (separate
GELU) to 706-712 ms. BF16 output of proj and fc2 with the add in the next LayerNorm would save about 0.2 ms per
block on the products but needs the add pass, and it doubled the error (section 5): not used.

### 7.2 The products (own kernel since 2026-12-11)

`gemm` (src/vision/gemm.cu): 128 x 128 tiles of `y`, 8 warps of 64 x 32, K in steps of 32 through a 3-stage
`cp.async` pipeline into swizzled shared memory, `ldmatrix` and `mma.sync m16n8k16` BF16 with float32 sums; the bias
and the output form in the store. Any n >= 1, k and m multiples of 8 (fc2's k = 4304 ends in a partial step). 124
registers, no spills, 2 CTAs per SM. Warp tiles of 64 x 64 were no faster.

Until 2026-12-11 the products were NVIDIA's cuBLASLt. Its DLL (`cublasLt64_13.dll`, 344 MB) made the release zip
245 MB instead of 8, and its heuristic picked slow algorithms for the float32 products with beta = 1 (at 16,384 rows
proj took 1.95 ms with its first choice against 0.91 ms with its eighth), so `load()` timed 12 candidates per shape at
five row counts, 1.0 s of the load. Tower time per picture against it, best of 3 with 45 s cool-down, A B B A
(A cuBLASLt, B own):

| Picture | A | B | B | A | own against cuBLASLt |
| --- | --- | --- | --- | --- | --- |
| 1024 x 1024 | 90.2 ms | 97.7 ms | 97.6 ms | 87.9 ms | +8.6 ms (+10 %) |
| 2048 x 2048 | 731.7 ms | 738.9 ms | 737.1 ms | 723.6 ms | +10.4 ms (+1.4 %) |

At 2048 the products take 220 ms against cuBLASLt's 209 (ours faster on proj, slower on qkv, fc2 and the merger);
attention, the same code in both, about 440 ms. A 448 x 448 picture takes 16.5 ms against 13.4-14.6 (not tuned for).
On a hot, power-limited GPU (back to back, no cool-down) 1024 was the same and 2048 about 50 ms behind (799 against
688-749 ms).
### 7.3 Memory

Weights 852.1 MiB (BF16 matrices and biases; the float32 vectors are under 1 MiB). Workspace 17.04 KiB per row of
`max_rows`: 272.6 MiB at 16,384 rows, 34.1 MiB at 2048 (32 MiB less than with cuBLASLt's workspace). The process's
dedicated GPU memory grew by 1162 MiB at load with 16,384 rows while that workspace was there (weights + workspace +
5 MiB). The checkpoint allows pictures of
up to 16.7 M pixels = 65,536 rows (spec 17 section 2): such a call would need 1.1 GiB of workspace and, attention
growing with the square of the segment, several seconds; the server should cap pictures well below that.

## 8. Differences

- PyTorch in BF16 rounds the residual stream to BF16 after every add (6.1); the GPU keeps it in float32.
- The position-embedding sum is float32 on the GPU (PyTorch: BF16 table times float32 weights, then cast to BF16,
  `M:1995-1996`); the patch embedding's output also stays float32.
- One launch of attention covers all segments of the call; PyTorch loops over segments (`M:1884-1904`).

## 9. Open points and ideas

- Attention is the largest part from about 64 x 64 patches up (67 % at 128 x 128) and runs at 62-78 TFLOPS of the
  98-124 the mma.sync path reaches in `lab/mma`. Ideas: rotate q and k while loading them into the attention kernel
  (saves `rope_inplace`, 2-3 %), larger key tiles, fewer shuffles in the online softmax.
- Small pictures (28 x 28 patches, 13-14 ms) are bound by products of 784 rows that fill the 48 SMs poorly and by
  ~280 launches; a CUDA graph per size and joining several pictures into one call (one `encode` with several grids,
  already supported) would help.
- The weights live in their own `cudaMalloc`, not in an engine arena; the server decides where the tower's 1.1 GiB
  go and whether the tower stays loaded.
- `max_rows` is fixed at load; pictures above it are refused (`encode` returns an error), not split.
