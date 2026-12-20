# media_ref.py - the image and video preprocessing of Qwen4's processor (transformers' Qwen2VLImageProcessor and
# Qwen3VLVideoProcessor, torchvision backend), rebuilt in numpy from reading their source, and the golden data of
# tests/media: test pictures, a test clip and the values src/media must produce for them (docs/spec/17-media-input.md).
#
# usage:  python -I media_ref.py            (writes tests/media/data/; needs ffmpeg on PATH for the clip)
#         python -I media_ref.py --check    (only the self-checks, writes nothing)
#
# Resize reference: torchvision resizes uint8 images on the CPU with ATen's separable antialiased bicubic kernel,
# int16 fixed-point weights (Pillow-SIMD style); rebuilt below in torch_resize(). PIL's own BICUBIC (22-bit weights,
# used by the PIL backend of the processor) is compared against it and the difference printed.
import io
import math
import os
import shutil
import struct
import subprocess
import sys

import numpy as np
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
OUT_DIR = os.path.join(REPO, "tests", "media", "data")

PATCH, TEMPORAL, MERGE = 16, 2, 2
FACTOR = PATCH * MERGE
IMAGE_MIN, IMAGE_MAX = 65536, 16777216          # preprocessor_config.json size.shortest_edge / longest_edge
VIDEO_MIN, VIDEO_MAX = 4096, 25165824           # video_preprocessor_config.json
VIDEO_FPS, MIN_FRAMES, MAX_FRAMES, MAX_VIDEO_TOKENS = 2.0, 4, 768, 768


# ---------------------------------------------------------------------------------------------- size rules

class RuleError(Exception):
    pass


def round_half_even_div(a, b):
    # round(a / b) as Python computes it for the factor 32 (a / 32 is exact in a double)
    return round(a / b)


def smart_resize_image(h, w, min_pixels=IMAGE_MIN, max_pixels=IMAGE_MAX, factor=FACTOR):
    if max(h, w) / min(h, w) > 200:
        raise RuleError("aspect")
    hb = round(h / factor) * factor
    wb = round(w / factor) * factor
    if hb * wb > max_pixels:
        beta = math.sqrt((h * w) / max_pixels)
        hb = max(factor, math.floor(h / beta / factor) * factor)
        wb = max(factor, math.floor(w / beta / factor) * factor)
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb = math.ceil(h * beta / factor) * factor
        wb = math.ceil(w * beta / factor) * factor
    return hb, wb


def smart_resize_video(nframes, h, w, min_pixels=VIDEO_MIN, max_pixels=VIDEO_MAX, factor=FACTOR, tf=TEMPORAL):
    if nframes < tf:
        raise RuleError("frames")
    if h < factor or w < factor:
        s = max(factor / h, factor / w)
        h = int(h * s)
        w = int(w * s)
    if max(h, w) / min(h, w) > 200:
        raise RuleError("aspect")
    hb = round(h / factor) * factor
    wb = round(w / factor) * factor
    tb = math.ceil(nframes / tf) * tf
    if tb * hb * wb > max_pixels:
        beta = math.sqrt((tb * h * w) / max_pixels)
        hb = max(factor, math.floor(h / beta / factor) * factor)
        wb = max(factor, math.floor(w / beta / factor) * factor)
    elif tb * hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (tb * h * w))
        hb = math.ceil(h * beta / factor) * factor
        wb = math.ceil(w * beta / factor) * factor
    return hb, wb


def video_max_pixels(nframes, min_pixels, max_pixels, cap, max_tokens=MAX_VIDEO_TOKENS, factor=FACTOR):
    # Qwen3VLVideoProcessor.resize with cap_pixels_per_frame: a per-frame budget, floored at 1.05 x min_pixels
    if not cap:
        return max_pixels
    per_frame = max(min(max_tokens * factor * factor, max_pixels // nframes), int(min_pixels * 1.05))
    return per_frame * nframes


def sample_frames(total, video_fps, fps=VIDEO_FPS, min_frames=MIN_FRAMES, max_frames=MAX_FRAMES):
    n = int(total / video_fps * fps)
    n = min(max(n, min_frames), max_frames, total)
    return np.linspace(0, total - 1, n).round().astype(np.int64)


def timestamps(indices, video_fps, tf=TEMPORAL):
    idx = [int(i) for i in indices]
    if len(idx) % tf:
        idx.extend(idx[-1] for _ in range(tf - len(idx) % tf))
    t = [i / video_fps for i in idx]
    return [(t[i] + t[i + tf - 1]) / 2 for i in range(0, len(t), tf)]


# ---------------------------------------------------------------------------------------------- resize

def _cubic(x):
    a = -0.5
    x = abs(x)
    if x < 1.0:
        return ((a + 2) * x - (a + 3)) * x * x + 1
    if x < 2.0:
        return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a
    return 0.0


def torch_weights(in_size, out_size):
    """Per output index: first input index, int16 weights (zero padded) and the fixed-point precision."""
    scale = in_size / out_size
    support = (4 * 0.5) * scale if scale >= 1.0 else 4 * 0.5
    taps = int(math.ceil(support)) * 2 + 1
    invscale = 1.0 / scale if scale >= 1.0 else 1.0
    xmin = np.zeros(out_size, np.int64)
    wd = np.zeros((out_size, taps), np.float64)
    wt_max = 0.0
    for i in range(out_size):
        center = scale * (i + 0.5)
        lo = max(int(center - support + 0.5), 0)
        size = min(int(center + support + 0.5), in_size) - lo
        size = min(max(size, 0), taps)
        ws = [_cubic(((j + lo) - center + 0.5) * invscale) for j in range(size)]
        total = 0.0
        for w in ws:
            total += w
        if total != 0.0:
            ws = [w / total for w in ws]
            for w in ws:
                wt_max = max(wt_max, w)
        xmin[i] = lo
        wd[i, :size] = ws
    prec = 0
    while prec < 22:
        if int(0.5 + wt_max * (1 << (prec + 1))) >= (1 << 15):
            break
        prec += 1
    v = wd * (1 << prec)
    wi = np.where(v < 0, np.trunc(-0.5 + v), np.trunc(0.5 + v)).astype(np.int64)
    return xmin, wi, prec


def _pass(src, axis, out_size):
    """One 1-D pass of torch's uint8 antialiased bicubic along `axis` of an int64 array."""
    in_size = src.shape[axis]
    if in_size == out_size:
        return src
    xmin, wi, prec = torch_weights(in_size, out_size)
    taps = wi.shape[1]
    idx = np.minimum(xmin[:, None] + np.arange(taps)[None, :], in_size - 1)   # padded taps have weight 0
    s = np.moveaxis(src, axis, -1)
    acc = np.full(s.shape[:-1] + (out_size,), 1 << (prec - 1), np.int64)
    for k in range(taps):
        acc += s[..., idx[:, k]] * wi[:, k]
    out = np.clip(acc >> prec, 0, 255)
    return np.moveaxis(out, -1, axis)


def torch_resize(hwc, out_h, out_w):
    """torchvision.transforms.v2.functional.resize(uint8 CHW, BICUBIC, antialias=True) on the CPU: width, then height."""
    x = hwc.astype(np.int64)
    x = _pass(x, 1, out_w)
    x = _pass(x, 0, out_h)
    return x.astype(np.uint8)


def pil_resize(hwc, out_h, out_w):
    return np.asarray(Image.fromarray(hwc).resize((out_w, out_h), Image.BICUBIC))


# ---------------------------------------------------------------------------------------------- patches

def normalize(chw_u8):
    # rescale 1/255 and normalize (0.5, 0.5) fused as torchvision does: (x - 127.5) / 127.5 in float32
    m = np.float32(127.5)
    return (chw_u8.astype(np.float32) - m) / m


def patchify_image_tv(chw):
    """Qwen2VLImageProcessor.patchify (torchvision backend): reshape, permute, repeat the picture in time."""
    c, h, w = chw.shape
    gh, gw = h // PATCH, w // PATCH
    x = chw.reshape(1, c, gh // MERGE, MERGE, PATCH, gw // MERGE, MERGE, PATCH)
    x = x.transpose(0, 2, 5, 3, 6, 1, 4, 7)
    x = x[:, :, :, :, :, :, None, :, :]
    x = np.broadcast_to(x, x.shape[:6] + (TEMPORAL,) + x.shape[7:])
    return np.ascontiguousarray(x.reshape(gh * gw, c * TEMPORAL * PATCH * PATCH)), (1, gh, gw)


def patchify_image_pil(chw):
    """The PIL backend's patchify, written differently; must give the same rows."""
    c, h, w = chw.shape
    gh, gw = h // PATCH, w // PATCH
    x = chw.reshape(c, gh // MERGE, MERGE, PATCH, gw // MERGE, MERGE, PATCH)
    x = np.transpose(x, (1, 4, 2, 5, 0, 3, 6))
    x = np.broadcast_to(x[:, :, :, :, :, None, :, :], x.shape[:5] + (TEMPORAL,) + x.shape[5:])
    return np.ascontiguousarray(x.reshape(gh * gw, c * TEMPORAL * PATCH * PATCH))


def patchify_video(fchw):
    """Qwen3VLVideoProcessor.patchify: frames padded to an even count with the last one, then pairs in time."""
    f, c, h, w = fchw.shape
    if f % TEMPORAL:
        fchw = np.concatenate([fchw] + [fchw[-1:]] * (TEMPORAL - f % TEMPORAL), axis=0)
        f = fchw.shape[0]
    gt, gh, gw = f // TEMPORAL, h // PATCH, w // PATCH
    x = fchw.reshape(1, gt, TEMPORAL, c, gh // MERGE, MERGE, PATCH, gw // MERGE, MERGE, PATCH)
    x = x.transpose(0, 1, 4, 7, 5, 8, 3, 2, 6, 9)
    return np.ascontiguousarray(x.reshape(gt * gh * gw, c * TEMPORAL * PATCH * PATCH)), (gt, gh, gw)


def preprocess_image(hwc, min_pixels=IMAGE_MIN, max_pixels=IMAGE_MAX):
    h, w = hwc.shape[:2]
    rh, rw = smart_resize_image(h, w, min_pixels, max_pixels)
    resized = torch_resize(hwc, rh, rw)
    patches, grid = patchify_image_tv(normalize(resized.transpose(2, 0, 1)))
    return resized, patches, grid


def white_composite(rgba):
    # qwen-vl-utils' to_rgb: paste onto white with the alpha as mask = round((c*a + 255*(255-a)) / 255)
    c = rgba[..., :3].astype(np.int64)
    a = rgba[..., 3:4].astype(np.int64)
    t = c * a + 255 * (255 - a) + 128
    return (((t >> 8) + t) >> 8).astype(np.uint8)


# ---------------------------------------------------------------------------------------------- test data

def synth(h, w, seed, noise=6, stripes=True):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    r = xx * 255 // max(w - 1, 1)
    g = yy * 255 // max(h - 1, 1)
    b = ((xx * 3 + yy * 5) % 97) * 255 // 96
    img = np.stack([r, g, b], -1).astype(np.int64)
    cy, cx, rad = h * 0.45, w * 0.6, min(h, w) * 0.3
    inside = (yy - cy) ** 2 + (xx - cx) ** 2 < rad * rad
    img[inside] = (250, 30, 60)
    if stripes:
        band = (yy > h * 0.7) & (yy < h * 0.85)
        img[band & (xx % 3 == 0)] = (0, 0, 0)
        img[band & (xx % 3 == 1)] = (255, 255, 255)
    if noise:
        img += rng.integers(-noise, noise + 1, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


class Golden:
    """Tagged arrays: [u32 name length][name][u32 dtype][u32 ndim][i64 dims][data], little endian."""
    DT = {np.dtype(np.uint8): 0, np.dtype(np.int32): 1, np.dtype(np.float32): 2, np.dtype(np.int64): 3,
          np.dtype(np.float64): 4}

    def __init__(self):
        self.parts = []

    def add(self, name, arr):
        arr = np.ascontiguousarray(arr)
        nb = name.encode()
        hdr = struct.pack("<I", len(nb)) + nb + struct.pack("<II", self.DT[arr.dtype], arr.ndim)
        hdr += struct.pack("<%dq" % arr.ndim, *arr.shape)
        self.parts.append(hdr + arr.tobytes())

    def write(self, path):
        with open(path, "wb") as f:
            f.write(b"NBMG")
            f.write(struct.pack("<I", len(self.parts)))
            for p in self.parts:
                f.write(p)


def diff_stats(a, b):
    d = np.abs(a.astype(np.int64) - b.astype(np.int64))
    return int(d.max()), float(d.mean()), float((d > 0).mean())


def ffmpeg_frames(path, indices):
    """The sampled frames as src/media/video.cpp decodes them: same ffmpeg arguments, rgb24 PPM through a pipe."""
    sel = "+".join("eq(n\\,%d)" % i for i in indices)
    cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-v", "error", "-hwaccel", "none", "-i", path, "-map", "0:v:0",
           "-vf", "select='%s'" % sel, "-fps_mode", "passthrough", "-f", "image2pipe", "-c:v", "ppm",
           "-pix_fmt", "rgb24", "pipe:1"]
    data = subprocess.run(cmd, check=True, capture_output=True, timeout=60).stdout
    frames, pos = [], 0
    while pos < len(data):
        fields = []
        while len(fields) < 4:
            while data[pos:pos + 1].isspace():
                pos += 1
            end = pos
            while not data[end:end + 1].isspace():
                end += 1
            fields.append(data[pos:end])
            pos = end
        pos += 1
        w, h = int(fields[1]), int(fields[2])
        frames.append(np.frombuffer(data[pos:pos + w * h * 3], np.uint8).reshape(h, w, 3))
        pos += w * h * 3
    return frames


def ffprobe_meta(path):
    """total frames and fps as torchcodec's exact scan: packets, frames / (max(pts+duration) - min(pts))."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=time_base:packet=pts,duration,flags", "-of", "compact", path],
                         check=True, capture_output=True, text=True, timeout=30).stdout
    tb, pts, ends = None, [], []
    for line in out.splitlines():
        f = dict(kv.split("=", 1) for kv in line.split("|")[1:] if "=" in kv)
        if line.startswith("packet") and "D" not in f.get("flags", ""):   # edit-list discards: never decoded
            p, d = int(f["pts"]), int(f["duration"])
            pts.append(p)
            ends.append(p + d)
        elif line.startswith("stream"):
            n, d = f["time_base"].split("/")
            tb = int(n) / int(d)
    begin, end = min(pts) * tb, max(ends) * tb
    return len(pts), len(pts) / (end - begin)


def fnv1a64(b):
    h = 0xcbf29ce484222325
    for byte in b:
        h ^= byte
        h = (h * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h


def main():
    check_only = "--check" in sys.argv
    fails = 0

    def check(ok, what):
        nonlocal fails
        print(("  ok   " if ok else "  FAIL ") + what)
        if not ok:
            fails += 1

    print("self-checks")
    # the two patchify forms of transformers agree
    rng = np.random.default_rng(1)
    chw = rng.integers(0, 256, (3, 64, 96)).astype(np.uint8)
    a, grid = patchify_image_tv(normalize(chw))
    check(np.array_equal(a, patchify_image_pil(normalize(chw))), "torchvision and PIL patchify orders agree")
    v, vgrid = patchify_video(np.stack([normalize(chw)] * 2))
    check(np.array_equal(a, v) and vgrid == grid, "a picture equals a 2-frame video of itself")
    # a row is channel, time, y, x of one 16x16 patch; rows walk 2x2 merge windows
    r = 5  # merge window 1 (of 3 per row), patch (0, 1) inside it -> patch row 0, column 3
    want = normalize(chw)[:, 0:16, 48:64]
    check(np.array_equal(a[r].reshape(3, 2, 16, 16)[:, 1], want), "row 5 = patch (0, 3), channel-time-y-x")
    # composite formula is round((c*a + 255*(255-a)) / 255) for every c, a, and equals PIL's paste with a mask
    c, al = np.meshgrid(np.arange(256), np.arange(256), indexing="ij")
    rgba = np.stack([c, c, c, al], -1).astype(np.uint8)
    exact = np.floor((c * al + 255 * (255 - al)) / 255 + 0.5).astype(np.int64)
    check(np.array_equal(white_composite(rgba)[..., 0], exact), "white composite = exact rounding, all 65536 pairs")
    pim = Image.fromarray(rgba, "RGBA")
    bg = Image.new("RGB", pim.size, (255, 255, 255))
    bg.paste(pim, mask=pim.split()[3])
    check(np.array_equal(np.asarray(bg)[..., 0], white_composite(rgba)[..., 0]), "equals PIL paste onto white")
    # resize: identity when the size does not change; PIL compared on random sizes
    img = synth(171, 257, 7)
    check(np.array_equal(torch_resize(img, 171, 257), img), "resize to the same size is the identity")
    worst = 0
    for (ih, iw, oh, ow) in [(171, 257, 64, 128), (23, 40, 96, 128), (700, 1000, 128, 160), (100, 100, 32, 288),
                             (481, 37, 480, 32)]:
        src = synth(ih, iw, ih + iw)
        mx, mean, frac = diff_stats(torch_resize(src, oh, ow), pil_resize(src, oh, ow))
        worst = max(worst, mx)
        print("       torch vs PIL bicubic %dx%d -> %dx%d: max %d, mean %.4f, %.2f%% of values differ"
              % (iw, ih, ow, oh, mx, mean, 100 * frac))
    check(worst <= 1, "torchvision-style resize within 1 level of PIL's")
    # rules
    check(smart_resize_image(1080, 1920) == (1088, 1920), "1920x1080 -> 1920x1088 with the checkpoint's limits")
    check(smart_resize_image(3000, 4000) == (3008, 4000), "4000x3000 -> 4000x3008")
    check(list(sample_frames(30, 10.0)) == [0, 6, 12, 17, 23, 29], "30 frames at 10 fps -> 6 frames")
    check("%.1f" % timestamps([0, 6, 12, 17, 23, 29], 10.0)[1] == "1.4", "timestamp (1.2+1.7)/2 prints 1.4")

    if check_only:
        print("%d failed" % fails)
        return 1 if fails else 0

    os.makedirs(OUT_DIR, exist_ok=True)
    g = Golden()

    def save_png(name, arr, mode=None):
        Image.fromarray(arr, mode).save(os.path.join(OUT_DIR, name), optimize=True)

    print("image cases")
    # 1. exact: 64x32 needs no resize; the full patch rows are the golden values (flatten order, normalisation)
    img = synth(32, 64, 11)
    save_png("exact_64x32.png", img)
    # The rows are stored as the bytes each value comes from; the normalisation is checked on its own (norm/table):
    # every float of a row is table[byte].
    resized, patches, grid = preprocess_image(img, 1024, IMAGE_MAX)
    bytes_rows, _ = patchify_image_tv(img.transpose(2, 0, 1))
    assert np.array_equal(normalize(bytes_rows), patches)
    g.add("norm/table", normalize(np.arange(256, dtype=np.uint8)))
    g.add("exact/patch_bytes", bytes_rows)
    g.add("exact/grid", np.array(grid, np.int64))
    # 1b. two different frames as a video: the time order inside a row
    img2 = synth(32, 64, 12)
    vb, vgrid = patchify_video(np.stack([img.transpose(2, 0, 1), img2.transpose(2, 0, 1)]))
    g.add("exact/frame2", img2)
    g.add("exact/video_patch_bytes", vb)
    # 2-4. resized cases: the torchvision-algorithm result (must match exactly) and PIL's (for the difference)
    cases = [("down", synth(171, 257, 21, noise=2), 1024, 12288, "down_257x171.png"),
             ("up", synth(23, 40, 22), 8192, IMAGE_MAX, "up_40x23.png"),
             ("large", synth(700, 1000, 23, noise=0), 1024, 16384, "large_1000x700.png")]
    for name, src, mn, mx, fname in cases:
        save_png(fname, src)
        rh, rw = smart_resize_image(src.shape[0], src.shape[1], mn, mx)
        tr = torch_resize(src, rh, rw)
        pr = pil_resize(src, rh, rw)
        g.add(name + "/limits", np.array([mn, mx], np.int64))
        g.add(name + "/resized", tr)
        if name != "up":
            g.add(name + "/pil", pr)
        _, pt, gr = preprocess_image(src, mn, mx)
        g.add(name + "/grid", np.array(gr, np.int64))
        g.add(name + "/patch_hash", np.array([fnv1a64(pt.astype(np.float32).tobytes())], np.uint64).view(np.int64))
        mxd, mean, frac = diff_stats(tr, pr)
        print("  %s: %dx%d -> %dx%d, grid %s; PIL differs max %d, mean %.4f, %.2f%%"
              % (name, src.shape[1], src.shape[0], rw, rh, gr, mxd, mean, 100 * frac))
    # 5. JPEG: what PIL (libjpeg-turbo) decodes, to measure stb_image against it
    src = synth(80, 120, 31)
    buf = io.BytesIO()
    Image.fromarray(src).save(buf, "JPEG", quality=90)
    with open(os.path.join(OUT_DIR, "photo_120x80.jpg"), "wb") as f:
        f.write(buf.getvalue())
    pil_dec = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
    g.add("jpeg/pil_decoded", pil_dec)
    rh, rw = smart_resize_image(80, 120, 1024, 4096)
    g.add("jpeg/resized_from_pil", torch_resize(pil_dec, rh, rw))
    # 6. alpha: composited onto white
    rgba = np.concatenate([synth(40, 48, 41), (np.mgrid[0:40, 0:48][1] * 255 // 47).astype(np.uint8)[..., None]], -1)
    save_png("alpha_48x40.png", rgba, "RGBA")
    g.add("alpha/rgb", white_composite(rgba))
    # 7. lossless WebP (decoded through ffmpeg): exact pixels
    src = synth(56, 72, 51)
    Image.fromarray(src).save(os.path.join(OUT_DIR, "lossless_72x56.webp"), lossless=True)
    g.add("webp/rgb", src)
    # 7b. BMP and GIF (palette): what PIL decodes, exactly
    src = synth(16, 24, 52)
    Image.fromarray(src).save(os.path.join(OUT_DIR, "small_24x16.bmp"))
    g.add("bmp/rgb", src)
    Image.fromarray(src).save(os.path.join(OUT_DIR, "small_24x16.tiff"), compression="tiff_lzw")   # via ffmpeg
    gif = Image.fromarray(src).quantize(64)
    gif.save(os.path.join(OUT_DIR, "small_24x16.gif"))
    g.add("gif/rgb", np.asarray(Image.open(os.path.join(OUT_DIR, "small_24x16.gif")).convert("RGB")))
    # 8. EXIF orientation 1..8: PIL's exif_transpose of its own decode
    base = np.zeros((16, 24, 3), np.uint8)
    base[:8, :12] = (255, 0, 0)
    base[:8, 12:] = (0, 255, 0)
    base[8:, :12] = (0, 0, 255)
    base[8:, 12:] = (255, 255, 0)
    base[:4, :4] = (255, 255, 255)
    for o in range(1, 9):
        im = Image.fromarray(base)
        exif = Image.Exif()
        exif[0x0112] = o
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=98, subsampling=0, exif=exif.tobytes())
        with open(os.path.join(OUT_DIR, "exif_%d.jpg" % o), "wb") as f:
            f.write(buf.getvalue())
        up = ImageOps.exif_transpose(Image.open(io.BytesIO(buf.getvalue()))).convert("RGB")
        g.add("exif/%d" % o, np.asarray(up))
    # 9. size rules for many sizes, with the checkpoint's limits and with smaller ones
    rows = []
    rng = np.random.default_rng(5)
    sizes = [(1, 1), (1, 200), (1, 201), (31, 33), (48, 80), (80, 48), (16, 16), (1080, 1920), (3000, 4000),
             (4000, 3000), (12000, 60), (60, 12000), (100000, 600), (32, 32), (8192, 8192), (16384, 16384)]
    sizes += [(int(a), int(b)) for a, b in rng.integers(1, 5000, (150, 2))]
    sizes += [(int(a), int(b)) for a, b in rng.integers(1, 200, (60, 2))]
    limits = [(IMAGE_MIN, IMAGE_MAX), (1024, 1003520), (4096, 262144), (65536, 65536 * 4)]
    for h, w in sizes:
        for mn, mx in limits:
            try:
                rh, rw = smart_resize_image(h, w, mn, mx)
            except RuleError:
                rh, rw = -1, -1
            rows.append((h, w, mn, mx, rh, rw))
    g.add("rules/image", np.array(rows, np.int32))
    vrows = []
    for nf, h, w in [(4, 1080, 1920), (6, 120, 160), (7, 120, 160), (768, 1080, 1920), (2, 10, 3000), (3, 20, 20),
                     (100, 720, 1280), (5, 1, 1)] + [(int(n), int(a), int(b)) for n, a, b in
                                                     zip(rng.integers(2, 800, 120), rng.integers(1, 4000, 120),
                                                         rng.integers(1, 4000, 120))]:
        for mn, mx, cap in [(VIDEO_MIN, VIDEO_MAX, 0), (VIDEO_MIN, VIDEO_MAX, 1), (4096, 1 << 20, 1)]:
            try:
                rh, rw = smart_resize_video(nf, h, w, mn, video_max_pixels(nf, mn, mx, cap))
            except RuleError:
                rh, rw = -1, -1
            vrows.append((nf, h, w, mn, mx, cap, rh, rw))
    g.add("rules/video", np.array(vrows, np.int32))
    # sampling: (total, fps) -> indices and timestamps, stored flat; case i has rows[i][1] indices and
    # ceil(rows[i][1] / 2) timestamps
    srows, sfps, sidx, sts = [], [], [], []
    for total, vfps in [(30, 10.0), (1, 30.0), (3, 30.0), (7, 25.0), (90, 29.97002997002997), (10000, 24.0),
                        (100000, 60.0), (49, 1.0), (13, 0.5), (240, 23.976023976023978)] + \
            [(int(t), float(f)) for t, f in zip(rng.integers(1, 3000, 20), rng.uniform(10, 60, 20))]:
        idx = sample_frames(total, vfps)
        srows.append((total, len(idx)))
        sfps.append(vfps)
        sidx.extend(int(i) for i in idx)
        sts.extend(timestamps(idx, vfps))
    g.add("sample/rows", np.array(srows, np.int64))
    g.add("sample/fps", np.array(sfps, np.float64))
    g.add("sample/indices", np.array(sidx, np.int32))
    g.add("sample/timestamps", np.array(sts, np.float64))

    # 10. the clip: lavfi testsrc, mpeg4 with B-frames
    if shutil.which("ffmpeg") is None:
        print("ffmpeg not on PATH: no clip written")
    else:
        clip = os.path.join(OUT_DIR, "clip_160x120.mp4")
        subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
                        "testsrc=size=160x120:rate=10:duration=3", "-c:v", "mpeg4", "-bf", "2", "-q:v", "4",
                        "-pix_fmt", "yuv420p", clip], check=True, timeout=60)
        total, vfps = ffprobe_meta(clip)
        idx = sample_frames(total, vfps)
        frames = ffmpeg_frames(clip, idx)
        assert len(frames) == len(idx), (len(frames), len(idx))
        nf = len(frames)
        for mn, mx, cap, tag in [(VIDEO_MIN, VIDEO_MAX, 1, "default"), (VIDEO_MIN, 6 * 64 * 96, 1, "small")]:
            rh, rw = smart_resize_video(nf, 120, 160, mn, video_max_pixels(nf, mn, mx, cap))
            res = np.stack([torch_resize(f, rh, rw).transpose(2, 0, 1) for f in frames])
            vp, vgrid = patchify_video(normalize(res))
            g.add("clip/%s/limits" % tag, np.array([mn, mx, cap], np.int64))
            g.add("clip/%s/grid" % tag, np.array(vgrid, np.int64))
            g.add("clip/%s/frame_hash" % tag,
                  np.array([fnv1a64(f.tobytes()) for f in res], np.uint64).view(np.int64))
            g.add("clip/%s/patch_hash" % tag,
                  np.array([fnv1a64(vp.astype(np.float32).tobytes())], np.uint64).view(np.int64))
            if tag == "small":
                g.add("clip/%s/first_frame" % tag, res[0])
            print("  clip %s: %d frames %s at %.4f fps, %dx%d -> %dx%d, grid %s, timestamps %s"
                  % (tag, total, [int(i) for i in idx], vfps, 160, 120, rw, rh, vgrid,
                     ["%.1f" % t for t in timestamps(idx, vfps)]))
        g.add("clip/meta", np.array([total, vfps], np.float64))
        g.add("clip/indices", np.array(idx, np.int64))
        g.add("clip/decoded_hash", np.array([fnv1a64(f.tobytes()) for f in frames], np.uint64).view(np.int64))

    g.write(os.path.join(OUT_DIR, "golden.bin"))
    total = sum(os.path.getsize(os.path.join(OUT_DIR, f)) for f in os.listdir(OUT_DIR))
    print("wrote %s (%d files, %d bytes in all); %d self-check(s) failed" % (OUT_DIR, len(os.listdir(OUT_DIR)), total, fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
