"""Numpy reference of the Qwen4 vision tower (docs/spec/18-vision-tower.md): patch rows -> LM-token embeddings.

Written from the spec; the BF16 weights are read from the checkpoint through tools/ref/forward_ref.py's Checkpoint
(memory maps at the offsets of docs/spec/tensors-main.tsv, checked against the file header). It writes the golden
file of tests/vision and measures how far a BF16 pipeline lies from the exact result.

Arithmetic: weights exactly (BF16 -> float64); every operation in float64; the interpolation weights and the rotary
angles in float32 exactly as the PyTorch model forms them (spec 4.2, 4.3); outputs rounded to float32 once.
With --emulate the activations are rounded to BF16 where the GPU tower rounds them (spec 6.1): a model of the
GPU's error, not of the GPU itself.

    python -I tools/vision/vision_ref.py golden [--model-dir DIR] [--out FILE] [--debug] [--emulate]
                                    writes tests/vision/data/golden.safetensors; --debug adds the residual stream
                                    <case>.h0 / .h1 / .h27 (19 MB, keep it out of the repo)
    python -I tools/vision/vision_ref.py spread [--model-dir DIR]         exact against --emulate, per case
The checkpoint: --model-dir, default D:/Nibbler/RadixArk-Qwen4-35B-A3B-NVFP4.
Input pixels: synthetic, deterministic (integer hash + smooth waves), so the golden file holds them as U8 and the
test turns them into float32 rows the same way: x = (float32(p) - 127.5f) / 127.5f (the processor's mean and std
0.5, fused as torchvision does; spec 17 section 4.3).
"""
from __future__ import annotations

import importlib.util
import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
GOLDEN = REPO / "tests" / "vision" / "data" / "golden.safetensors"
MODEL_DIR = Path("D:/Nibbler/RadixArk-Qwen4-35B-A3B-NVFP4")


def _forward_ref():
    sys.dont_write_bytecode = True   # no __pycache__ in tools/ref
    spec = importlib.util.spec_from_file_location("forward_ref", REPO / "tools" / "ref" / "forward_ref.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FR = _forward_ref()
f32, f64 = np.float32, np.float64
V = "model.visual."
D, HEADS, HD, FF, DEPTH = 1152, 16, 72, 4304, 27
PATCH, TPATCH, MERGE, SIDE, OUT = 16, 2, 2, 48, 2048
ROW = 3 * TPATCH * PATCH * PATCH          # 1536 values per patch row
EPS = 1e-6
ROPE_THETA = 10000.0

# The golden cases: (name, grid t, h, w in patches). b is not square; c is a 4-frame video (2 temporal patches).
CASES = [("a", 1, 16, 16), ("b", 1, 20, 32), ("c", 2, 8, 12)]


# ------------------------------------------------------------------------------------------------ inputs

def synth_frames(seed: int, frames: int, height: int, width: int) -> np.ndarray:
    """Deterministic u8 frames [F, 3, H, W]: two smooth waves per channel, a drift per frame, a hashed grain."""
    y, x = np.mgrid[0:height, 0:width].astype(f64)
    out = np.empty((frames, 3, height, width), np.uint8)
    for f in range(frames):
        for c in range(3):
            wave = (90 * np.sin((x + 7 * f) / (11.0 + 4 * c) + seed) * np.cos((y - 3 * f) / (17.0 + 3 * c))
                    + 40 * np.sin((x + y) / 29.0 + c + 0.5 * seed))
            h = ((x.astype(np.int64) * 73856093) ^ (y.astype(np.int64) * 19349663)
                 ^ (c * 83492791 + f * 2654435761 + seed * 97))
            grain = (h % 41) - 20
            out[f, c] = np.clip(np.rint(127.5 + wave + grain), 0, 255).astype(np.uint8)
    return out


def patch_rows(frames: np.ndarray) -> np.ndarray:
    """[F, 3, H, W] (F even) -> [t*h*w, 1536] in the tower's row order (spec 1.1): rows (t, block row, block col,
    row in block, col in block), values (channel, frame in pair, y, x)."""
    nf, c, height, width = frames.shape
    t, h, w = nf // TPATCH, height // PATCH, width // PATCH
    a = frames.reshape(t, TPATCH, c, h // MERGE, MERGE, PATCH, w // MERGE, MERGE, PATCH)
    a = a.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return np.ascontiguousarray(a).reshape(t * h * w, ROW)


def to_input(p: np.ndarray) -> np.ndarray:
    """u8 pixels -> the float32 the tower takes (the test does the same two float32 operations)."""
    return (p.astype(f32) - f32(127.5)) / f32(127.5)


def case_input(i: int, t: int, h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    nf = t * TPATCH
    if t == 1:   # an image: the processor repeats the one frame to fill the temporal patch
        fr = synth_frames(i + 1, 1, h * PATCH, w * PATCH)
        fr = np.concatenate([fr, fr], axis=0)
    else:
        fr = synth_frames(i + 1, nf, h * PATCH, w * PATCH)
    u8 = patch_rows(fr)
    return u8, to_input(u8)


# ------------------------------------------------------------------------------------------------ geometry

def patch_coords(t: int, h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """(row, col) of every patch of a grid, in the tower's row order; the h*w pattern repeats for every t."""
    k = np.arange(h * w)
    bw = w // MERGE
    in_col, in_row = k % MERGE, (k // MERGE) % MERGE
    block_col, block_row = (k // (MERGE * MERGE)) % bw, k // (MERGE * MERGE * bw)
    row, col = block_row * MERGE + in_row, block_col * MERGE + in_col
    return np.tile(row, t), np.tile(col, t)


def axis_taps(index: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Bilinear taps (2) and weights along one axis, align_corners: float32, operation by operation as PyTorch."""
    src = (index.astype(f32) * f32(SIDE - 1)) / f32(max(size - 1, 1))
    fl = np.floor(src)
    frac = src - fl                                          # exact
    taps = np.stack([fl, fl + 1], axis=1).astype(np.int64).clip(0, SIDE - 1)
    d = np.stack([np.abs(frac - f32(0)), np.abs(frac - f32(1))], axis=1).astype(f32)
    wts = np.maximum(f32(1) - d, f32(0)).astype(f32)
    return taps, wts


def pos_embed(table: np.ndarray, t: int, h: int, w: int) -> np.ndarray:
    """The 48x48 learned grid resampled to the image's grid: [t*h*w, 1152] float64."""
    row, col = patch_coords(t, h, w)
    ht, hw = axis_taps(row, h)
    wt, ww = axis_taps(col, w)
    out = np.zeros((row.size, D), f64)
    for i in range(2):
        for j in range(2):
            wgt = (hw[:, i] * ww[:, j]).astype(f32)          # float32 product, as PyTorch
            out += table[ht[:, i] * SIDE + wt[:, j]] * wgt.astype(f64)[:, None]
    return out


def inv_freq() -> np.ndarray:
    """18 inverse frequencies, float32: 10000^(-2j/36) rounded once."""
    return (ROPE_THETA ** (-np.arange(0, HD // 2, 2, dtype=f64) / (HD // 2))).astype(f32)


def rope_cos_sin(t: int, h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """cos, sin [N, 36]: index j < 18 turns with the patch row, 18 + j with the column; angle = float32 product."""
    row, col = patch_coords(t, h, w)
    f = inv_freq()
    ang = np.concatenate([row.astype(f32)[:, None] * f[None, :], col.astype(f32)[:, None] * f[None, :]], axis=1)
    ang = ang.astype(f32).astype(f64)
    return np.cos(ang), np.sin(ang)


# ------------------------------------------------------------------------------------------------ the tower

def layer_norm(x: np.ndarray, wgt: np.ndarray, bias: np.ndarray) -> np.ndarray:
    mu = x.mean(axis=1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=1, keepdims=True)
    return (x - mu) / np.sqrt(var + EPS) * wgt + bias


def gelu_tanh(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))


_erf = np.frompyfunc(math.erf, 1, 1)


def gelu_erf(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)).astype(f64))


class Tower:
    def __init__(self, ck, emulate: bool = False):
        self.ck = ck
        self.emulate = emulate

    def w(self, name: str) -> np.ndarray:
        return self.ck.w(V + name)

    def rb(self, x: np.ndarray) -> np.ndarray:
        """BF16 rounding where the GPU stores BF16 (only with --emulate)."""
        return FR.round_bf16(x.astype(f32)).astype(f64) if self.emulate else x

    def run(self, cases: list[tuple[np.ndarray, tuple[int, int, int]]], keep: tuple[int, ...] = ()) -> list[dict]:
        """cases: (float32 rows [N, 1536], (t, h, w)). Returns per case {'out': [N/4, 2048], 'h<k>': ...}."""
        pw = self.w("patch_embed.proj.weight").reshape(D, ROW)
        pb = self.w("patch_embed.proj.bias")
        table = self.w("pos_embed.weight")
        hs, res, geo = [], [], []
        for x, (t, h, w) in cases:
            hid = self.rb(x.astype(f64)) @ pw.T + pb + pos_embed(table, t, h, w)
            hs.append(hid)
            geo.append(rope_cos_sin(t, h, w) + ((t, h * w),))
            res.append({})
        for r, hid in zip(res, hs):
            if 0 in keep:
                r["h0"] = hid.astype(f32)
        for blk in range(DEPTH):
            p = f"blocks.{blk}."
            W = {n: self.w(p + n) for n in (
                "norm1.weight", "norm1.bias", "attn.qkv.weight", "attn.qkv.bias", "attn.proj.weight",
                "attn.proj.bias", "norm2.weight", "norm2.bias", "mlp.linear_fc1.weight", "mlp.linear_fc1.bias",
                "mlp.linear_fc2.weight", "mlp.linear_fc2.bias")}
            for i, hid in enumerate(hs):
                hs[i] = self.block(hid, W, geo[i])
                if blk + 1 in keep:
                    res[i][f"h{blk + 1}"] = hs[i].astype(f32)
        nw, nb = self.w("merger.norm.weight"), self.w("merger.norm.bias")
        w1, b1 = self.w("merger.linear_fc1.weight"), self.w("merger.linear_fc1.bias")
        w2, b2 = self.w("merger.linear_fc2.weight"), self.w("merger.linear_fc2.bias")
        for i, hid in enumerate(hs):
            m = self.rb(layer_norm(hid, nw, nb)).reshape(-1, MERGE * MERGE * D)
            m = self.rb(gelu_erf(self.rb(m @ w1.T + b1)))
            res[i]["out"] = (m @ w2.T + b2).astype(f32)
        return res

    def block(self, hid: np.ndarray, W: dict, geo) -> np.ndarray:
        cos, sin, (t, seg) = geo
        n = hid.shape[0]
        xn = self.rb(layer_norm(hid, W["norm1.weight"], W["norm1.bias"]))
        qkv = self.rb(xn @ W["attn.qkv.weight"].T + W["attn.qkv.bias"]).reshape(n, 3, HEADS, HD)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        c, s = cos[:, None, :], sin[:, None, :]
        half = HD // 2

        def rope(a):
            lo, hi = a[..., :half], a[..., half:]
            return self.rb(np.concatenate([lo * c - hi * s, hi * c + lo * s], axis=-1))

        q, k = rope(q), rope(k)
        att = np.empty((n, HEADS, HD), f64)
        scale = HD ** -0.5
        for f in range(t):                       # one attention segment per temporal patch (spec 4.5)
            sl = slice(f * seg, (f + 1) * seg)
            qs, ks, vs = (a[sl].transpose(1, 0, 2) for a in (q, k, v))     # [heads, L, 72]
            sc = (qs @ ks.transpose(0, 2, 1)) * scale
            sc -= sc.max(axis=2, keepdims=True)
            e = np.exp(sc)
            l = e.sum(axis=2, keepdims=True)
            att[sl] = ((self.rb(e) @ vs) / l).transpose(1, 0, 2)
        a = self.rb(att.reshape(n, D))
        hid = hid + a @ W["attn.proj.weight"].T + W["attn.proj.bias"]
        xn = self.rb(layer_norm(hid, W["norm2.weight"], W["norm2.bias"]))
        mid = self.rb(gelu_tanh(self.rb(xn @ W["mlp.linear_fc1.weight"].T + W["mlp.linear_fc1.bias"])))
        return hid + mid @ W["mlp.linear_fc2.weight"].T + W["mlp.linear_fc2.bias"]


# ------------------------------------------------------------------------------------------------ files

ST_NAMES = {np.dtype(np.float32): "F32", np.dtype(np.uint8): "U8", np.dtype(np.int64): "I64"}


def write_safetensors(path: Path, tensors: dict[str, np.ndarray], meta: dict[str, str]) -> None:
    hdr, off, blobs = {"__metadata__": meta}, 0, []
    for k, a in tensors.items():
        a = np.ascontiguousarray(a)
        hdr[k] = {"dtype": ST_NAMES[a.dtype], "shape": list(a.shape), "data_offsets": [off, off + a.nbytes]}
        off += a.nbytes
        blobs.append(a.tobytes())
    h = json.dumps(hdr, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)


def build_cases():
    out = []
    for i, (name, t, h, w) in enumerate(CASES):
        u8, x = case_input(i, t, h, w)
        out.append((name, (t, h, w), u8, x))
    return out


def compare(a: np.ndarray, b: np.ndarray) -> str:
    a, b = a.astype(f64), b.astype(f64)
    d = np.abs(a - b)
    rel = d.max() / np.abs(b).max()
    cos = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    rms = np.sqrt((d ** 2).mean() / (b ** 2).mean())
    return f"max abs {d.max():.4g}  max abs / max |ref| {rel:.3g}  rel rms {rms:.3g}  min row cosine {cos.min():.6f}"


def checkpoint(argv: list[str]):
    d = Path(argv[argv.index("--model-dir") + 1]) if "--model-dir" in argv else MODEL_DIR
    return FR.Checkpoint(d)


def cmd_golden(argv: list[str]) -> int:
    out = GOLDEN
    if "--out" in argv:
        out = Path(argv[argv.index("--out") + 1])
    keep = (0, 1, DEPTH) if "--debug" in argv else ()
    emulate = "--emulate" in argv
    cases = build_cases()
    t0 = time.time()
    res = Tower(checkpoint(argv), emulate=emulate).run([(x, g) for _, g, _, x in cases], keep=keep)
    tensors = {}
    for (name, g, u8, _), r in zip(cases, res):
        tensors[f"{name}.grid"] = np.array(g, np.int64)
        tensors[f"{name}.patches"] = u8
        for k, v in r.items():
            tensors[f"{name}.{k}"] = v
        print(f"case {name}: grid {g}, {u8.shape[0]} patches -> {r['out'].shape[0]} tokens, "
              f"|out| max {np.abs(r['out']).max():.4g} rms {np.sqrt((r['out'].astype(f64) ** 2).mean()):.4g}")
    meta = {"what": "Qwen4 vision tower golden data (tools/vision/vision_ref.py, float64 "
                    + ("with BF16 rounding emulated)" if emulate else "exact reference)"),
            "input": "x = (float32(patches) - 127.5f) / 127.5f; rows and values in the order of docs/spec/18-vision-tower.md",
            "cases": ",".join(c[0] for c in CASES)}
    write_safetensors(out, tensors, meta)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB) in {time.time() - t0:.1f} s")
    return 0


def cmd_spread(argv: list[str]) -> int:
    cases = build_cases()
    ck = checkpoint(argv)
    inp = [(x, g) for _, g, _, x in cases]
    exact = Tower(ck).run(inp)
    emu = Tower(ck, emulate=True).run(inp)
    for (name, g, _, _), e, m in zip(cases, exact, emu):
        print(f"case {name} {g}: emulated BF16 vs exact: {compare(m['out'], e['out'])}")
    return 0


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    if argv[0] == "golden":
        return cmd_golden(argv[1:])
    if argv[0] == "spread":
        return cmd_spread(argv[1:])
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
