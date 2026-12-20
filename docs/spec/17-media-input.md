# 17 - Media input: from picture and video bytes to the vision tower's patch rows

Written 2026-12-11 on branch pr-vision. Everything here runs on the CPU (`src/media`, no CUDA). The rules were read
from the sources below, rebuilt in numpy (`tools/media/media_ref.py`) and in C++ (`src/media`), and the two were
compared by `tests/media/media_tests.exe` (numbers in section 7). torch and torchvision are not installed on this
machine, so nothing was compared against torchvision itself; see section 6 for what that means.

Sources and the short names used in citations (`name:line`):

| Short name | What | Where |
| --- | --- | --- |
| `CKPT/` | the checkpoint: `preprocessor_config.json`, `video_preprocessor_config.json`, `processing_qwen4.py` | `<models>/RadixArk-Qwen4-35B-A3B-NVFP4/` |
| `HF` | the vision part of the model code (`Qwen4MoeVisionPatchEmbed`) | `<ref>/transformers/qwen4_moe/modeling_qwen4_moe.py` |
| `IP` | transformers main, `models/qwen2_vl/image_processing_qwen2_vl.py` (torchvision backend; the checkpoint names `Qwen2VLImageProcessorFast`, which is this class in transformers 5) | `<ref>/web/transformers-vision/models_qwen2_vl_image_processing_qwen2_vl.py` |
| `IPP` | the same, PIL backend | `.../models_qwen2_vl_image_processing_pil_qwen2_vl.py` |
| `VP` | transformers main, `models/qwen3_vl/video_processing_qwen3_vl.py` | `.../models_qwen3_vl_video_processing_qwen3_vl.py` |
| `BK` | transformers main, `image_processing_backends.py` (resize, normalise) | `.../image_processing_backends.py` |
| `IU`, `VU` | transformers main, `image_utils.py`, `video_utils.py` (loading, torchcodec metadata) | `.../image_utils.py`, `.../video_utils.py` |
| `TV` | torchvision main, `transforms/v2/functional/_geometry.py` | `<ref>/web/torch-resize/_geometry.py` |
| `UK` | PyTorch main, `aten/src/ATen/native/cpu/UpSampleKernel.cpp` | `<ref>/web/torch-resize/UpSampleKernel.cpp` |
| `TC` | torchcodec main, `_core/_metadata.py`, `_core/CpuDeviceInterface.cpp` | `<ref>/web/torch-resize/` |

## 1. What this part does

A request carries a picture as bytes (an OpenAI `image_url` with a `data:` URL, base64) or a video (a path or
bytes). This part turns them into what `Qwen4MoeVisionModel.forward` takes: `pixel_values`, float32 rows of 1536
values, and `grid_thw`, the patch counts along time, height and width; and it says how many `<|image_pad|>` /
`<|video_pad|>` tokens the prompt needs, plus each video step's timestamp text. How the prompt and the positions use
these is spec 16; the tower itself is `src/vision`.

The path: decode to 8-bit RGB (upright, opaque) -> choose the size (smart_resize) -> resize (bicubic with
antialias, as torchvision does it on uint8) -> normalise -> cut into 16 x 16 patches, two frames deep -> order the
rows by 2 x 2 merge windows.

## 2. Configuration (from the checkpoint)

| Value | Picture | Video | Source |
| --- | --- | --- | --- |
| patch size | 16 | 16 | `preprocessor_config.json`, `vision_config.patch_size` |
| temporal patch | 2 | 2 | `temporal_patch_size` |
| merge size | 2 | 2 | `merge_size`, `vision_config.spatial_merge_size` |
| size factor | 32 = 16 x 2 | 32 | `IP:228` (`factor=patch_size * merge_size`) |
| min pixels | 65,536 (`size.shortest_edge`) | 4,096, all frames together | the two configs |
| max pixels | 16,777,216 (`size.longest_edge`) | 25,165,824, all frames together | the two configs |
| mean, std | 0.5, 0.5 per channel | the same | the two configs |
| rescale | 1/255 (class default) | the same | `IP`, `BK` |
| resample | BICUBIC (class default) | BICUBIC | `IP:91`, `VP:117` |
| sampling | - | 2 frames per second, 4 to 768 frames | `VP:124-134` |
| per-frame cap | - | 768 tokens per frame when on (see 5.3) | `VP:136` |

`src/media` takes min and max pixels as parameters (`ImageOptions`, `VideoOptions`); the defaults are the
checkpoint's. The server is expected to set a smaller picture maximum: at the checkpoint's 16.7 M pixels a
4000 x 3000 photo costs 11,750 tokens.

## 3. Decoding

**Formats.** JPEG, PNG (8 and 16 bit, palette, grey, alpha), BMP and GIF (first frame) are read by stb_image
(`third_party/stb`, v2.34), compiled with only those four decoders. Anything stb does not recognise (WebP, TIFF,
AVIF, HEIC, JPEG 2000, ...) and anything it recognises but fails on (an arithmetic-coded JPEG, say) goes to
`ffmpeg.exe` when it is on PATH: the bytes are written to a temporary file, ffmpeg writes the first frame as an
RGBA PAM to a pipe (`-f image2pipe -c:v pam -pix_fmt rgba`), and the reader composites it like any other picture.
ffmpeg is always started with `-hwaccel none` (never the GPU), `-protocol_whitelist file` and the input as
`file:<path>`, so no input can make it open a URL; it runs in a job object that ends it if the server dies, and
under a time limit (`DecodeLimits::timeout_ms`, 20 s).

**Limits before decoding.** `stbi_info_from_memory` reads the size from the header; a picture with more than
`max_pixels` (100 M) or a side above `max_side` (32,768) is refused without decoding a pixel. On the ffmpeg path the
same limit goes to ffmpeg as `-max_pixels`, and the PAM header is checked again before its pixels are read.

**Orientation.** transformers applies the EXIF orientation (`IU:514` `ImageOps.exif_transpose`;
`IU:547` `apply_exif_orientation=True`). `src/media` reads tag 0x0112 from IFD0 of the first APP1 `Exif` segment of
a JPEG, or of a PNG `eXIf` chunk, and applies the eight cases as PIL does (2 mirror, 3 rotate 180, 4 flip, 5
transpose, 6 rotate 90 clockwise, 7 transverse, 8 rotate 90 counter-clockwise). Pictures decoded by ffmpeg get
whatever orientation ffmpeg applies (its autorotation of the display matrix); their EXIF tag is not read.

**Transparency.** Pixels with alpha are composited onto white: `round((c * a + 255 * (255 - a)) / 255)`, computed
as `t = c*a + 255*(255-a) + 128; ((t >> 8) + t) >> 8`. This is exactly what qwen-vl-utils' `to_rgb` (a paste onto
white with the alpha as mask) and transformers' `convert_to_rgb` for PIL inputs (`alpha_composite` onto opaque
white, `image_transforms.py:759`) produce: all 65,536 (value, alpha) pairs were compared in `media_ref.py`.
transformers' own URL/base64 loader instead drops the alpha (`IU:559` `ImageReadMode.RGB`); white was chosen because
the model's own processor composites and dropped alpha shows whatever colour transparent pixels happen to store.

**Other cases.** 16-bit PNG: the high byte (as PIL does for 16-bit RGB; for 16-bit grey PIL clips instead). Grey:
replicated to three channels. CMYK JPEG: stb's conversion.

**base64 and data: URLs.** `decode_base64` takes the standard and the URL-safe alphabet, with or without `=`
padding, and skips ASCII whitespace; anything else is an error (Python's `base64.decodebytes` would skip it).
`parse_data_url` splits `data:<mime>[;param]*[;base64],<data>`, lower-cases the media type and drops parameters;
data without `;base64` is percent-decoded.

## 4. Pictures

### 4.1 Size: smart_resize (`IP:63-87`)

For a picture of height `h` and width `w`, factor `f = 32`:

1. Refuse if `max(h, w) / min(h, w) > 200`.
2. `hb = round(h / f) * f`, `wb = round(w / f) * f`, where round is Python's: halves go to the even neighbour
   (48 / 32 = 1.5 -> 2 -> 64; 80 / 32 = 2.5 -> 2 -> 64; 112 / 32 = 3.5 -> 4 -> 128).
3. If `hb * wb > max_pixels`: `beta = sqrt(h * w / max_pixels)`, `hb = max(f, floor(h / beta / f) * f)`,
   `wb = max(f, floor(w / beta / f) * f)`.
4. Else if `hb * wb < min_pixels`: `beta = sqrt(min_pixels / (h * w))`, `hb = ceil(h * beta / f) * f`,
   `wb = ceil(w * beta / f) * f`.

All of it in doubles in the same order as Python (`h / beta / f` is `(h / beta) / f`); `round` is `nearbyint`
(the default rounding mode is to nearest, ties to even). `src/media` also refuses a result below 32 (only possible
with min_pixels below 1,024), which Python would pass on as a zero size.

Then `grid_thw = (1, hb / 16, wb / 16)`, `rows = hb * wb / 256`, `tokens = rows / 4` (`IP:269-297`).

| Picture | Resized (checkpoint limits) | grid | tokens |
| --- | --- | --- | --- |
| 1920 x 1080 | 1920 x 1088 | 1 x 68 x 120 | 2,040 |
| 4000 x 3000 | 4000 x 3008 | 1 x 188 x 250 | 11,750 |
| 40 x 23 | 352 x 224 (min pixels: scaled up) | 1 x 14 x 22 | 77 |
| 4000 x 3000, max 1,048,576 | 1152 x 864 | 1 x 54 x 72 | 972 |

### 4.2 Resize: torchvision's antialiased bicubic on uint8 (`BK:234-287`, `TV:270-345`, `UK`)

The processor resizes the uint8 tensor with `tvF.resize(..., BICUBIC, antialias=True)` (`BK:239`). On the CPU
torchvision does not convert to float for bicubic: it calls ATen's uint8 kernel directly (`TV:270-280`,
`_do_native_uint8_resize_on_cpu`). That kernel works like Pillow-SIMD:

- Separable: first along the width (every input row), then along the height; the intermediate is uint8, rounded
  and clamped. An axis whose size does not change is not touched (`UK:741`, `needs_pass`).
- Per output index `i` of an axis of `in` -> `out`: `scale = in / out`; `support = 2 * scale` when shrinking, 2
  when growing; `center = scale * (i + 0.5)`; inputs from `xmin = max(int(center - support + 0.5), 0)` to
  `min(int(center + support + 0.5), in)` (truncating casts); weight of input `j` =
  `cubic(((j + xmin) - center + 0.5) * invscale)` with `invscale = 1 / scale` when shrinking, else 1; the weights
  divided by their sum (`UK:765-805`).
- `cubic` is Keys' kernel with `a = -0.5` (not torch's usual -0.75; that one is for antialias off):
  `((a + 2) x - (a + 3)) x x + 1` for `|x| < 1`, `((a x - 5a) x + 8a) x - 4a` for `|x| < 2`, else 0
  (`UK:1359-1373`, `UpSample.h:427-434`).
- Fixed point: over all outputs of the pass, take the largest weight `m`; the precision `p` is the first value in
  0..21 with `int(0.5 + m * 2^(p+1)) >= 2^15` (else 22). Each weight becomes `int16(round_away(w * 2^p))`
  (`UK:1018-1056`).
- A pixel: `acc = 2^(p-1) + sum(src[k] * w16[k])` in int32, result `clamp(acc >> p, 0, 255)` (`UK:331-432`).

`src/media/resize.cpp` follows these steps in the same order and types (`#pragma fp_contract(off)` so that MSVC
fuses no multiply-add in the double weights). It works on interleaved RGB; the arithmetic is per channel, so the
layout does not change a value.

PIL's own BICUBIC (the processor's PIL backend, `IPP`) is the same filter with 22-bit int32 weights, so it can differ
by one level where a sum lands near a rounding edge: measured 0.12 to 0.36 % of values, never more than 1 (7).

### 4.3 Normalise (`BK:329-371`)

torchvision fuses rescale and normalise: mean and std become `0.5 * 255 = 127.5` each, and the uint8 value `x`
becomes `(float(x) - 127.5f) / 127.5f` in float32. `src/media` precomputes this for the 256 bytes
(`normalize_table`); the table equals numpy's float32 result bit for bit.

### 4.4 Patch rows (`IP:177-210`; consumed by `HF:1788-1794`)

The picture fills the temporal patch of 2 by repeating itself. With the resized picture `hb x wb`, `gh = hb / 16`,
`gw = wb / 16`, patch `(py, px)` (row and column in patches) goes to row

    r = ((py / 2) * (gw / 2) + px / 2) * 4 + (py % 2) * 2 + (px % 2)

that is: the 2 x 2 merge windows in reading order, the four patches of a window in reading order. Inside the row,
value `c * 512 + t * 256 + y * 16 + x` (channel, time, y, x) is channel `c` of pixel `(py * 16 + y, px * 16 + x)` of
frame `t`; for a picture frames 0 and 1 are the same. `HF:1790` views each row as `(3, 2, 16, 16)` for the Conv3d,
and four consecutive rows are what the merger joins into one token.

The PIL backend writes the same rows in another way (`IPP` patchify); `media_ref.py` checks both forms agree.

## 5. Videos

### 5.1 Frame count and rate (`VU:609-660`, `TC`)

transformers decodes with torchcodec in exact seek mode; its metadata comes from a scan of the stream's packets:
`num_frames` = the packets, `average_fps = num_frames / (end - begin)` with `begin = min(pts)`,
`end = max(pts + duration)`, both in seconds. `probe_video` gets the same from ffprobe's packet list
(`-show_entries packet=pts,duration,flags`), with one change: packets flagged `D` (discarded by an edit list, as a
cut copied without re-encoding has) are not counted, because ffmpeg's decoder never delivers them and the sampled
indices must name delivered frames. Without packet times, the header's `avg_frame_rate` is used, and 24 if there is
none (as `VP:172`). A display-matrix rotation of 90 or 270 degrees swaps width and height.

### 5.2 Sampling (`VP:139-185`) and timestamps (`CKPT/processing_qwen4.py:171-217`)

    n = int(total / video_fps * 2)          # 2 = the processor's fps
    n = min(max(n, 4), 768, total)
    indices = round(linspace(0, total - 1, n))     # numpy: i * ((total-1)/(n-1)), the last exactly total-1,
                                                   # halves to even

The prompt shows one timestamp per temporal patch: the indices padded to an even count with the last, each pair
`(i0, i1)` gives `(i0 / video_fps + i1 / video_fps) / 2` (the processor's anchor is the midpoint; the checkpoint's
video config sets no `timestamp_anchor`), printed `"<%.1f seconds>"` (Python's correctly rounded `%.1f`: 1.45 ->
"1.4", 0.05 -> "0.1"; `std::format` gives the same). Example: 30 frames at 10 fps -> 6 frames
`[0, 6, 12, 17, 23, 29]` -> timestamps 0.3, 1.45, 2.6 -> `<0.3 seconds>`, `<1.4 seconds>`, `<2.6 seconds>`.

### 5.3 Size (`VP:75-111`, `VP:187-224`)

The video smart_resize takes the sampled frame count `n`:

1. If `h < 32` or `w < 32`: scale both by `max(32 / h, 32 / w)` (truncated to integers).
2. Refuse an aspect ratio above 200; refuse `n < 2` (a one-frame video is an error, as in transformers).
3. `hb`, `wb` rounded as for pictures; `tb = ceil(n / 2) * 2`.
4. If `tb * hb * wb > max_pixels`: `beta = sqrt(tb * h * w / max_pixels)` and floor as for pictures; else if below
   `min_pixels`: ceil with `beta = sqrt(min_pixels / (tb * h * w))`.

`max_pixels` here is the budget for all frames. With `cap_pixels_per_frame` it is first replaced by
`n * max(min(768 * 32 * 32, max_pixels // n), int(min_pixels * 1.05))`: at most 768 tokens per frame and the budget's
even share. transformers main applies the cap only when asked and warns that it becomes the default in v5.22;
qwen-vl-utils (Qwen's own reference) always applies it. `VideoOptions::cap_pixels_per_frame` defaults to on. Example,
a 10-second 1920 x 1080 clip (20 sampled frames): without the cap 1472 x 832 per frame, 10 steps of 1,196 tokens =
11,960 tokens; with it 1152 x 640, 10 x 720 = 7,200 tokens.

### 5.4 Frames, resize and rows (`VP:227-265`)

ffmpeg decodes the whole video once and passes only the sampled frames: `-vf select='eq(n\,i0)+eq(n\,i1)+...'`
(`n` counts the decoder's frames from 0 in presentation order, the index torchcodec uses), `-fps_mode passthrough`,
written as rgb24 PPM to a pipe. Each frame is resized as it arrives (one size for all frames, 4.2) into a buffer of
`n` resized frames, so a long video never sits decoded in memory. An odd `n` repeats the last frame; the rows are
the picture's order (4.4) for each pair of frames, pair after pair: row `r` of temporal step `s` is row
`s * gh * gw + r`, and inside a row `t` is the first or second frame of the pair. `grid_thw = (ceil(n / 2), gh,
gw)`; tokens per step `gh * gw / 4`, each step with its timestamp text (spec 16, 2.2). If the decoder delivers fewer
frames than sampled (a broken tail), the last delivered frame stands in and `missing_frames` says how many.

The YUV to RGB conversion is ffmpeg's `format=rgb24` with the stream's colour matrix, the same filter torchcodec uses
when a frame's width is not a multiple of 32 (`TC` `CpuDeviceInterface.cpp:175-201`; for other widths torchcodec uses
swscale directly with possibly other flags). Video from bytes goes through a temporary file (ffmpeg needs to seek in
MP4).

## 6. What matches exactly, and where we differ

| Step | Status |
| --- | --- |
| smart_resize (picture, video), the per-frame cap | exact: 904 picture and 384 video cases against Python's arithmetic |
| frame sampling, timestamps, timestamp text | exact: 30 cases, bit-equal doubles |
| resize | bit-exact with `media_ref.py`'s rebuild of ATen's uint8 kernel (3 pictures, 2 video sizes). **Not compared with torchvision itself** (no torch here). The rebuild agrees with PIL to within 1 level on 0.12-0.36 % of values, which is what 15- versus 22-bit weights predict; an error in the rebuild would show far larger differences. |
| normalisation, row order, time axis | exact: every value of a 64 x 32 picture and of a 2-frame video, and hashes of all rows of 5 cases |
| PNG, BMP, GIF (palette), alpha compositing, WebP and TIFF through ffmpeg | exact against PIL |
| JPEG | stb_image's IDCT and chroma upsampling differ from libjpeg-turbo (PIL, torchvision): max 3 levels, 5.4 % of values, mean 0.07 on a 4:2:0 q90 photo; after resize max 2 |
| EXIF orientation | all 8 orientations as PIL (pixels within 2 levels: JPEG decoding) |
| video frames | bit-exact with the reference given the same ffmpeg decode; the decode itself is ffmpeg's rgb24 filter, not checked against torchcodec |
| frame count | packets less edit-list discards (torchcodec counts all packets; with an edit list it would sample indices that point past the delivered frames) |
| rotation | ffmpeg's autorotate applies the display matrix; torchcodec's behaviour was not checked |
| transparency | composited onto white (the processor's own convert_to_rgb, qwen-vl-utils, vLLM); transformers' URL loader drops alpha |
| per-frame cap | on by default (transformers' announced default); off reproduces transformers main today |

## 7. API (`src/media/media.h`, namespace `fp4::media`, errors as `fp4::Result<T>` of `src/gpu/result.h`)

```
Result<Image>      decode_image(span<const uint8_t> bytes, const DecodeLimits& = {});   // RGB8, upright, opaque
Result<ImageSize>  probe_image(span<const uint8_t> bytes, const DecodeLimits& = {});    // header only (upright)
Result<vector<uint8_t>> decode_base64(string_view);
Result<DataUrl>    parse_data_url(string_view);                                         // {mime, bytes}

Result<ImageSize>  smart_resize(int height, int width, int64_t min_pixels, int64_t max_pixels);
Result<ImagePlan>  plan_image(int width, int height, const ImageOptions& = {});         // grid, size, tokens
Result<Patches>    preprocess_image(const Image&, const ImageOptions& = {});            // rows x 1536 float32
Result<void>       write_image_patches(const Image&, const ImagePlan&, span<float> out); // into the caller's buffer

Result<VideoInfo>  probe_video(string_view path, uint32_t timeout_ms = 30000);          // frames, fps, size
Result<VideoPlan>  plan_video(const VideoInfo&, const VideoOptions& = {});              // indices, timestamps, grid
Result<VideoPatches> preprocess_video(string_view path, const VideoOptions& = {});
Result<VideoPatches> preprocess_video_bytes(span<const uint8_t>, const VideoOptions& = {});
Result<ImageSize>  smart_resize_video(int frames, int height, int width, int64_t min_pixels, int64_t max_pixels);
int64_t            video_pixel_budget(int frames, const VideoOptions&);
vector<int64_t>    sample_frame_indices(int64_t total_frames, double video_fps, const VideoOptions&);
vector<double>     frame_timestamps(span<const int64_t> indices, double video_fps);
string             timestamp_text(double seconds);                                      // "<1.4 seconds>"
bool               ffmpeg_available();
```

`Patches` holds `values` (rows x 1536 float32, `unique_ptr<float[]>`), `rows`, `grid`, the resized size and
`tokens()`. Token counts for the prompt need no pixels: `plan_image(probe_image(bytes))` for a picture,
`plan_video(probe_video(path))` for a video (`tokens()`, `tokens_per_step()`, `timestamps`). Paths are UTF-8.
Everything is thread-safe; nothing touches the GPU.

## 8. Cost (measured with `media_tests speed`, this machine, 2026-12-11; other agents shared the CPU, runs vary by
up to 1.5x)

| Work | 8 threads | 1 thread |
| --- | --- | --- |
| preprocess 1920 x 1080 at the checkpoint's limits (-> 1920 x 1088, 2,040 tokens, 50 MB of rows) | 7.7-9.8 ms | 19-24 ms |
| preprocess 1920 x 1080, max 1,048,576 pixels (-> 1344 x 768, 1,008 tokens) | 7.0-9.6 ms | 20-24 ms |
| preprocess 4000 x 3000 at the checkpoint's limits (-> 4000 x 3008, 11,750 tokens, 289 MB of rows) | 29-36 ms | 113-123 ms |
| preprocess 4000 x 3000, max 1,048,576 pixels (-> 1152 x 864, 972 tokens) | 14-19 ms | 58-63 ms |
| decode 1920 x 1080 JPEG (stb_image, one thread) | 5-8 ms | |
| decode 4000 x 3000 JPEG | 30-61 ms | |
| probe_image (header) | 2 us | |
| probe_video of a 3-second clip (ffprobe) / preprocess_video of it | 37-44 ms / 73-115 ms | |

Threads for 4000 x 3000 at the checkpoint's limits: 1: 118 ms, 2: 66, 4: 44, 6: 37, 8: 34, 12: 32, 16: 30 (one run;
another run under load: 138, 93, 77, 65, 53, 54, 54). The resize and the row writer are bound by memory past 6 to 8
threads, so `max_threads()` is 8; a pass gets one thread per ~2 M multiply-adds and the row writer one per 512 rows,
so small pictures stay on one thread (these two thresholds were not tuned separately). ffmpeg start-up costs about
30 ms per call, and it decodes every frame of a video to reach the sampled ones.

## 9. Tests and data

- `tools/media/media_ref.py` (`python -I media_ref.py`; `--check` for the self-checks only) writes
  `tests/media/data/`: 20 files, 490 KB (generated pictures, a 3-second mpeg4 clip from ffmpeg's testsrc,
  `golden.bin` with the reference values). The output is the same on every run.
- `tests/media/media_tests.exe [base64] [decode] [rules] [patches] [video] [speed]`: 1,865 checks in about 3.5 s. The
  video checks and the WebP/TIFF checks are skipped with a message when ffmpeg or ffprobe is not on PATH.

## 10. Open questions

1. Is the rebuild of ATen's kernel bit-exact with torchvision on this checkpoint's preprocessing? Needs one run of
   transformers with torch somewhere; the data in `tests/media/data` is ready for it.
2. AVIF and AV1 video: this ffmpeg build has no software AV1 decoder (its `av1` decoder needs hardware
   acceleration, which `src/media` never enables), so they fail with ffmpeg's message. HEIC was not tested (no
   sample; the build has the HEVC decoder).
3. Speed of long videos: ffmpeg decodes every frame; seeking to each sampled frame (as torchcodec does) would be
   faster for sparse sampling of long videos. Not measured.
4. Whether torchcodec applies a display-matrix rotation (ffmpeg's CLI does) and which swscale flags it uses for
   widths that are multiples of 32.
