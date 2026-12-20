"""Exact numpy reference of the Qwen4-35B-A3B text model (milestone M1), written from docs/spec/01..07 only.

It reads the original safetensors files through memory maps (tensor list: docs/spec/tensors-main.tsv) and computes
token ids -> per-layer residual streams -> logits on the CPU. It is the definition the engine is tested against.

Arithmetic (design 00-architecture.md, tools row; F4):
  * every stored value is float32; every operation of a spec step is evaluated in float64 from float32 inputs and
    rounded to float32 once (sums, dot products, norms, softmax, exp, sigmoid, silu all in float64);
  * weights are used exactly: BF16 -> float64; NVFP4 experts decoded exactly (E2M1 code x E4M3 block scale in
    float64, weight_scale_2 applied to the float64 sum); the FP8 n-gram table as E4M3 x scale (exact in float32);
  * routed experts read unrounded activations (A16 form; no Qx/Qh, input_scale unused);
  * rotary angles exact (float64 p * 1e7^(-i/32)), cos/sin rounded to float32;
  * ties: router top-8 and indexer top-512 to the lower index, argmax to the lower token id.
Row at a time: the recurrent parts (Gated DeltaNet state, attention over earlier cells, the n-gram convolution) run
token by token in order (decode form, never the chunk form); products with weights are batched over rows, which
changes only the order of float64 sums (results equal up to rare 1-ulp float32 double roundings).
Rows are processed layer by layer over whole sequences (every weight converted once per layer and pass).
Media form (docs/spec/16-vision-in-the-model.md): forward(..., media=...) takes per sequence a list of spans (cell, gh,
gw, rows): the BF16 rows replace the token embedding at the span's cells (no scale, S16 4.1), the ids stay the pad ids
(PLE and the n-gram hash see them, S16 4.3), and the 10 attention layers rotate with three-axis positions from
rope_index (get_rope_index, S16 3.2; checked against the closed form of 3.3), axis of frequency i = i % 3 (3.1). gh = 0
is the engine's test form (design T2): gw rows at text positions. Without media every result is today's, bit for bit.

    python -I tools/ref/forward_ref.py selftest              block test vectors of specs 01-06 (a few seconds)
    python -I tools/ref/forward_ref.py run 760,6511,314      greedy top-10 after a list of ids
    python -I tools/ref/forward_ref.py fixtures              writes tests/forward/fixtures/*.safetensors (~30 s)
    python -I tools/ref/forward_ref.py golden [case ...]     teacher-forced check against tests/golden/basalt (minutes)
    python -I tools/ref/forward_ref.py spec410               the prompts of spec 01 section 4.10 (~30 s)
    python -I tools/ref/forward_ref.py spread                fixtures against their --emulate-a1 versions (*_a1)
Option --emulate-a1: round activations at every product input as the engine's canonical product does (BF16 for
BF16 weights, FP16 for the experts); used once to measure how far the engine may lie from this reference. In the media
form it also rounds the rotated K and V of the 10 attention layers to BF16, as the engine's KV cells hold them (image
rows are far more sensitive to that rounding than text: design vision.md 7, T5); without media the emulation is the
one the text fixtures (*_a1forced) were made with, bit for bit.
Option --model-dir DIR: the checkpoint folder; without it NIBBLER_MODEL_DIR (a checkpoint folder), else
NIBBLER_MODELS/qwen4-nvfp4 (a models root in the installed layout, as src/model/devdirs.h), else the old development
folder. Modules that import this one set MODEL_DIR before making a Model.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

MODEL_DIR = Path(os.environ.get("NIBBLER_MODEL_DIR")
                 or (os.environ.get("NIBBLER_MODELS") and str(Path(os.environ["NIBBLER_MODELS"]) / "qwen4-nvfp4"))
                 or r"<models>/RadixArk-Qwen4-35B-A3B-NVFP4")
REPO = Path(__file__).resolve().parents[2]
TSV = REPO / "docs" / "spec" / "tensors-main.tsv"
FIXTURES = REPO / "tests" / "forward" / "fixtures"
GOLDEN = REPO / "tests" / "golden" / "basalt"
SCRATCH_410 = Path(r"<ref>/scratch/01-forward")   # data files of spec 01 4.10 (read only)

f32, f64 = np.float32, np.float64
P = "model.language_model."
EPS = 1e-6
EOS = 248044            # cuts the n-gram context (spec 06 4.1)
V = 248320
NGRAM_SHARD_ROWS = 1250028
VISION_START, VISION_END, IMAGE_PAD, VIDEO_PAD = 248053, 248054, 248056, 248057   # spec 16 2.1

np.seterr(over="ignore", under="ignore")


# --------------------------------------------------------------------------------------------- numbers

def r32(a) -> np.ndarray:
    return np.asarray(a).astype(f32)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, f64)))      # safe for large |x| (spec 01 4.8)


def silu(x):
    x = np.asarray(x, f64)
    return x / (1.0 + np.exp(-x))


def round_bf16(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, f32).view(np.uint32)
    u = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return u.view(f32)


def bf16_to_f64(u16: np.ndarray) -> np.ndarray:
    return (np.asarray(u16).astype(np.uint32) << np.uint32(16)).view(f32).astype(f64)


def _e4m3_table() -> np.ndarray:
    t = np.empty(256, f64)
    for b in range(256):
        e, m = (b >> 3) & 15, b & 7
        if e == 15 and m == 7:
            t[b] = np.nan
            continue
        v = m * 2.0 ** -9 if e == 0 else (8 + m) * 2.0 ** (e - 10)
        t[b] = -v if b & 0x80 else v
    return t


E4M3 = _e4m3_table()                                                    # spec 05 4.1
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0.0, -.5, -1, -1.5, -2, -3, -4, -6], f64)
NIBBLES = np.stack([E2M1[np.arange(256) & 15], E2M1[np.arange(256) >> 4]], axis=1)   # low nibble = even column


_b = np.arange(65536)
QUADS = np.stack([E2M1[(_b >> k) & 15] for k in (0, 4, 8, 12)], axis=1).astype(f32)   # 2 bytes -> 4 codes


def decode_qs(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """E2M1 code x E4M3 block scale; exact in float32 (at most 6 significant bits); [R, C]."""
    r, half = codes.shape
    q = np.take(QUADS, np.ascontiguousarray(codes).view(np.uint16), axis=0).reshape(r, half // 8, 16)
    return (q * E4M3[scales].astype(f32)[:, :, None]).reshape(r, half * 2)


# --------------------------------------------------------------------------------------------- media positions

def span_rows(gh: int, gw: int) -> int:
    return gw if gh == 0 else gh * gw                    # gh = 0: the engine's test form, gw rows at text positions


def rope_index(ids, spans) -> tuple[np.ndarray, int]:
    """(t, h, w) of every cell of ONE sequence and its rope delta, the way get_rope_index walks a prompt (spec 16
    3.2): the token types (1 image pad, 2 video pad, 0 else) are cut into runs; a text run counts on from the current
    position on all three axes; a pad run takes the next grid of its kind (here: the next span of that kind, which
    must start where the run starts and be exactly as long) and puts its row j at (s, s + j // gw, s + j % gw), s =
    the current position, which then becomes the run's largest value + 1. delta = largest position + 1 - length.
    spans: (cell, gh, gw, ...) in ascending cells; gh = 0 spans lie over text ids and take no grid."""
    ids = np.asarray(ids, np.int64)
    T = len(ids)
    kind = np.where(ids == IMAGE_PAD, 1, np.where(ids == VIDEO_PAD, 2, 0))
    grids: dict[int, list] = {1: [], 2: []}
    for sp in spans:
        cell, gh, gw = int(sp[0]), int(sp[1]), int(sp[2])
        if gh == 0:
            if kind[cell:cell + gw].any():
                raise ValueError(f"a test-form span (gh = 0) at {cell} lies over pad ids")
            continue
        grids[int(kind[cell])].append((cell, gh, gw))
    used = {1: 0, 2: 0}
    pos = np.empty((T, 3), np.int64)
    cur, i = 0, 0
    while i < T:
        j = i
        while j < T and kind[j] == kind[i]:
            j += 1
        k = int(kind[i])
        if k == 0:
            pos[i:j] = (cur + np.arange(j - i))[:, None]
            cur += j - i
        else:
            if used[k] >= len(grids[k]):
                raise ValueError(f"a run of pads at {i} has no span")
            cell, gh, gw = grids[k][used[k]]
            used[k] += 1
            if cell != i or gh * gw != j - i:
                raise ValueError(f"the run of {j - i} pads at {i} does not match the span ({cell}, {gh}, {gw})")
            r = np.arange(gh * gw)
            pos[i:j, 0] = cur
            pos[i:j, 1] = cur + r // gw
            pos[i:j, 2] = cur + r % gw
            cur = int(pos[i:j].max()) + 1
        i = j
    if used[1] != len(grids[1]) or used[2] != len(grids[2]):
        raise ValueError("more spans than runs of pads")
    delta = int(pos.max()) + 1 - T if T else 0
    return pos, delta


def rope_closed(T: int, spans) -> tuple[np.ndarray, int]:
    """The same by the closed form of spec 16 3.3 (the engine's form): a text cell c at c + D(c) on all axes, span k
    at s_k = a_k + D_k with row j at (s_k, s_k + j // gw, s_k + j % gw), then D += max(gh, gw) - gh * gw."""
    pos = np.repeat(np.arange(T, dtype=np.int64)[:, None], 3, axis=1)
    D, c = 0, 0
    for sp in sorted(spans, key=lambda s: int(s[0])):
        a, gh, gw = int(sp[0]), int(sp[1]), int(sp[2])
        if gh == 0:
            continue
        pos[c:a] += D
        r = np.arange(gh * gw)
        s = a + D
        pos[a:a + gh * gw] = np.stack([np.full(gh * gw, s), s + r // gw, s + r % gw], axis=1)
        D += max(gh, gw) - gh * gw
        c = a + gh * gw
    pos[c:] += D
    return pos, D


# --------------------------------------------------------------------------------------------- checkpoint

DTYPES = {"BF16": np.uint16, "F32": np.float32, "U8": np.uint8, "F8_E4M3": np.uint8, "I64": np.int64}


class Checkpoint:
    """Tensors by name from tensors-main.tsv, read through one read-only memory map per file."""

    def __init__(self, model_dir: Path | None = None, tsv: Path = TSV):
        self.dir = Path(model_dir) if model_dir else MODEL_DIR       # MODEL_DIR as it is now (--model-dir sets it)
        self.t: dict[str, tuple] = {}
        with open(tsv, encoding="utf-8") as f:
            next(f)
            for line in f:
                name, dt, shape, nbytes, file, off = line.rstrip("\n").split("\t")
                shp = () if shape in ("scalar", "") else tuple(int(s) for s in shape.split("x"))
                self.t[name] = (dt, shp, int(nbytes), file, int(off))
        self.maps: dict[str, np.memmap] = {}
        self.checked: set[str] = set()

    def _check_file(self, file: str) -> None:
        """The tsv offsets must agree with the file's own safetensors header (guards against a stale list)."""
        with open(self.dir / file, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        base = 8 + n
        for name, (dt, shp, nbytes, fl, off) in self.t.items():
            if fl != file:
                continue
            h = hdr[name]
            b, e = h["data_offsets"]
            if h["dtype"] != dt or tuple(h["shape"]) != shp or base + b != off or e - b != nbytes:
                raise ValueError(f"{name}: tsv entry disagrees with the header of {file}")
        self.checked.add(file)

    def raw(self, name: str) -> np.ndarray:
        dt, shp, nbytes, file, off = self.t[name]
        if file not in self.checked:
            self._check_file(file)
        if file not in self.maps:
            self.maps[file] = np.memmap(self.dir / file, dtype=np.uint8, mode="r")
        return self.maps[file][off:off + nbytes].view(DTYPES[dt]).reshape(shp)

    def w(self, name: str) -> np.ndarray:
        """Exact float64 values of a BF16 or F32 tensor."""
        dt = self.t[name][0]
        a = self.raw(name)
        return bf16_to_f64(a) if dt == "BF16" else np.asarray(a, f64)


# --------------------------------------------------------------------------------------------- model

class Model:
    def __init__(self, ck: Checkpoint | None = None, emulate_a1: bool = False, log=None):
        self.ck = ck or Checkpoint()
        self.emu = emulate_a1
        self.kv_bf16 = False        # set by forward: A1 emulation in the media form (module doc)
        self.log = log or (lambda s: print(s, flush=True))
        self.pool = ThreadPoolExecutor(8)
        cfg = json.loads((self.ck.dir / "config.json").read_text(encoding="utf-8"))["text_config"]
        want = dict(hidden_size=2048, hc_count=4, hc_lowrank=256, num_hidden_layers=40, vocab_size=V,
                    rms_norm_eps=1e-6, head_dim=256, num_attention_heads=16, num_key_value_heads=2,
                    indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=128, indexer_budget=2048,
                    indexer_compress_ratio=4, linear_num_key_heads=16, linear_num_value_heads=32,
                    linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4,
                    num_experts=256, num_experts_per_tok=8, moe_intermediate_size=512,
                    shared_expert_intermediate_size=512, ple_layer_ids=[2], ple_embed_dim=2048, ngram_size=3,
                    heads_per_ngram=8, ple_conv_kernel_size=4, eos_token_id=EOS)
        for k, v in want.items():
            if cfg.get(k) != v:
                raise ValueError(f"config.json text_config.{k} = {cfg.get(k)!r}, this reference assumes {v!r}")
        rp = cfg["rope_parameters"]
        if (rp["rope_theta"], rp["partial_rotary_factor"], rp["rope_type"]) != (10000000, 0.25, "default"):
            raise ValueError("rope_parameters differ from what this reference assumes")
        self.full = [t == "full_attention" for t in cfg["layer_types"]]
        assert self.full == [l % 4 == 3 for l in range(40)]
        pe = P + "layers.1.ple.ple_embedding."
        self.mult = np.asarray(self.ck.raw(pe + "layer_multipliers"), np.int64).copy()
        self.hsize = np.asarray(self.ck.raw(pe + "ngram_heads_vocab_sizes"), np.int64).copy()
        self.hoff = np.asarray(self.ck.raw(pe + "ngram_heads_offsets"), np.int64).copy()
        self.ng_scale = float(self.ck.raw(pe + "ngram_embedding.weight_scale")[0])

    # ---- products: y[n, o] = sum_i W[o, i] * x[n, i], float64 sums; caller rounds
    def prod(self, W: np.ndarray, x: np.ndarray, fp4: bool = False) -> np.ndarray:
        x = np.asarray(x, f32)
        if self.emu:
            x = x.astype(np.float16).astype(f32) if fp4 else round_bf16(x)
        return (W @ x.astype(f64).T).T                     # this order is ~10x faster in OpenBLAS here

    # ---- hyper-connections (spec 01 4.4, 4.5)
    def hc_read(self, R: np.ndarray, mod: str, inject: bool = True, tr: dict | None = None):
        n = R.shape[0]
        gain = 1.0 + self.ck.w(mod + ".hc_norm.weight").reshape(4, 2048)
        R64 = R.astype(f64)
        ms = np.mean(R64 * R64, axis=2)
        rs = 1.0 / np.sqrt(ms + EPS)
        xn = r32(R64 * rs[:, :, None] * gain)                                     # R1, R2
        xf = xn.reshape(n, 8192)
        z = r32(self.prod(self.ck.w(mod + ".input_mix_weight_down.weight"), xf) / 4)   # R3
        lo = r32(silu(z))                                                          # R4
        a = r32(self.prod(self.ck.w(mod + ".input_mix_weight_up.weight"), lo))     # R5
        g = r32(sigmoid(a))
        mixed = r32((g.astype(f64) * xf.astype(f64)).reshape(n, 4, 2048).sum(axis=1) / 4)   # R6
        w = u = None
        if inject:
            u = r32(self.prod(self.ck.w(mod + ".block_inject_weight.weight"), xf) / 4)       # R7
            w = r32(2.0 * sigmoid(u))
        if tr is not None:
            tr.update(ms=ms, rs=rs, xn=xn, z=z, lo=lo, g=g, mixed=mixed, u=u, w=w)
        return mixed, w

    @staticmethod
    def hc_write(R: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
        return r32(R.astype(f64) + w.astype(f64)[:, :, None] * y.astype(f64)[:, None, :])   # W1, W2, one rounding

    # ---- Gated DeltaNet (spec 02 4.1, decode form 5.2)
    def gdn(self, x: np.ndarray, seqs: list[tuple[int, int]], L: int, tr: dict | None = None) -> np.ndarray:
        p = f"{P}layers.{L}.linear_attn."
        n = x.shape[0]
        m = r32(self.prod(self.ck.w(p + "in_proj_qkv.weight"), x))                   # step 1
        zr = r32(self.prod(self.ck.w(p + "in_proj_z.weight"), x))
        b = r32(self.prod(self.ck.w(p + "in_proj_b.weight"), x))
        a = r32(self.prod(self.ck.w(p + "in_proj_a.weight"), x))
        cw = self.ck.w(p + "conv1d.weight").reshape(8192, 4)
        u = np.empty((n, 8192), f32)
        for st, T in seqs:                                                          # step 2, causal, zero history
            mm = np.concatenate([np.zeros((3, 8192), f64), m[st:st + T].astype(f64)])
            u[st:st + T] = r32(cw[:, 0] * mm[0:T] + cw[:, 1] * mm[1:T + 1] + cw[:, 2] * mm[2:T + 2]
                               + cw[:, 3] * mm[3:T + 3])
        y = r32(silu(u))                                                            # step 3
        qr = y[:, :2048].reshape(n, 16, 128).astype(f64)                            # step 4
        kr = y[:, 2048:4096].reshape(n, 16, 128).astype(f64)
        v = y[:, 4096:].reshape(n, 32, 128).astype(f64)
        qs = r32(qr / np.sqrt((qr * qr).sum(-1, keepdims=True) + EPS) * 128 ** -0.5)   # steps 6, 7
        kn = r32(kr / np.sqrt((kr * kr).sum(-1, keepdims=True) + EPS))
        beta = r32(sigmoid(b))                                                      # step 5
        A = np.exp(self.ck.w(p + "A_log"))
        wsp = a.astype(f64) + self.ck.w(p + "dt_bias")
        softplus = np.where(wsp > 20, wsp, np.log1p(np.exp(np.minimum(wsp, 20))))
        g = -A * softplus
        dec = r32(np.exp(g))
        o = np.empty((n, 32, 128), f32)
        S = None
        for st, T in seqs:                                                          # step 8, token by token
            S = np.zeros((32, 128, 128), f32)
            for i in range(st, st + T):
                knh = np.repeat(kn[i], 2, axis=0).astype(f64)                       # value head h uses key head h // 2
                qsh = np.repeat(qs[i], 2, axis=0).astype(f64)
                Sd = S.astype(f64) * dec[i].astype(f64)[:, None, None]
                pr = np.einsum("hij,hi->hj", Sd, knh)
                d = (v[i] - pr) * beta[i].astype(f64)[:, None]
                S = r32(Sd + knh[:, :, None] * d[:, None, :])
                o[i] = r32(np.einsum("hij,hi->hj", S.astype(f64), qsh))             # read from the NEW state
        o64 = o.astype(f64)                                                          # step 9
        nw = self.ck.w(p + "norm.weight")
        rr = r32(o64 / np.sqrt(np.mean(o64 * o64, -1, keepdims=True) + EPS) * nw
                 * sigmoid(zr.reshape(n, 32, 128)))
        out = r32(self.prod(self.ck.w(p + "out_proj.weight"), rr.reshape(n, 4096)))  # step 10
        if tr is not None:
            tr.update(m=m, g=g, beta=beta, kn=kn, qs=qs, v=y[:, 4096:].reshape(n, 32, 128), o=o, S=S, out=out)
        return out

    # ---- full attention with the QSA indexer (spec 03 4.1-4.11, decode form 5.2)
    @staticmethod
    def rope(pos: np.ndarray):
        inv = 10000000.0 ** (-np.arange(32, dtype=f64) / 32.0)
        if np.ndim(pos) == 2:   # [n, 3] (t, h, w): frequency i takes axis i % 3 (spec 16 3.1); equal axes = the 1D bits
            th = np.asarray(pos, f64)[:, np.arange(32) % 3] * inv[None, :]
        else:
            th = np.asarray(pos, f64)[:, None] * inv[None, :]
        return r32(np.cos(th)), r32(np.sin(th))

    @staticmethod
    def rot(v: np.ndarray, c: np.ndarray, s: np.ndarray) -> np.ndarray:
        v64 = v.astype(f64)
        c64, s64 = c.astype(f64), s.astype(f64)
        out = v64.copy()
        out[..., :32] = v64[..., :32] * c64 - v64[..., 32:64] * s64
        out[..., 32:64] = v64[..., 32:64] * c64 + v64[..., :32] * s64
        return r32(out)

    @staticmethod
    def rmsn(v: np.ndarray, w64: np.ndarray) -> np.ndarray:
        v64 = v.astype(f64)
        return r32(v64 / np.sqrt(np.mean(v64 * v64, -1, keepdims=True) + EPS) * (1.0 + w64))

    def attn_project(self, x: np.ndarray, pos: np.ndarray, L: int):
        p = f"{P}layers.{L}.self_attn."
        n = x.shape[0]
        qg = r32(self.prod(self.ck.w(p + "q_proj.weight"), x)).reshape(n, 16, 512)   # 4.4
        kraw = r32(self.prod(self.ck.w(p + "k_proj.weight"), x)).reshape(n, 2, 256)
        v = r32(self.prod(self.ck.w(p + "v_proj.weight"), x)).reshape(n, 2, 256)
        ik = r32(self.prod(self.ck.w(p + "indexer.index_qk_proj.weight"), x))
        c, s = self.rope(pos)
        cq, sq = c[:, None, :], s[:, None, :]
        q = self.rot(self.rmsn(qg[:, :, :256], self.ck.w(p + "q_norm.weight")), cq, sq)     # 4.5
        k = self.rot(self.rmsn(kraw, self.ck.w(p + "k_norm.weight")), cq, sq)
        iq = self.rot(self.rmsn(ik[:, :512].reshape(n, 4, 128), self.ck.w(p + "indexer.q_layernorm.weight")),
                      cq, sq)                                                                   # 4.6
        return dict(q=q, k=k, v=v, gate=qg[:, :, 256:], r=ik[:, 512:], iq=iq, c=c, s=s)

    def group_keys(self, r: np.ndarray, c: np.ndarray, s: np.ndarray, L: int) -> np.ndarray:
        """kg[g] for every complete group of one sequence (4.7): mean of 4 raw keys, norm, rotary at 4g."""
        ng = r.shape[0] // 4
        m = r32(r[:4 * ng].astype(f64).reshape(ng, 4, 128).sum(1) / 4)
        kn = self.rmsn(m, self.ck.w(f"{P}layers.{L}.self_attn.indexer.k_layernorm.weight"))
        return self.rot(kn, c[0:4 * ng:4], s[0:4 * ng:4])

    @staticmethod
    def select(t: int, iq: np.ndarray, kg64: np.ndarray):
        """Cells token t attends to (4.9): all up to T = 2051, else the best 512 groups (ties: lower group) + tail."""
        T = t + 1
        if T <= 2051:
            return None
        cg = T // 4
        score = np.maximum(iq.astype(f64) @ kg64[:cg].T, 0.0).sum(0)
        top = np.sort(np.argsort(-score, kind="stable")[:512])
        return np.concatenate([(4 * top[:, None] + np.arange(4)).ravel(), np.arange(4 * cg, T)])

    @staticmethod
    def attend(q: np.ndarray, K64: np.ndarray, V64: np.ndarray):
        """4.10 for one token: q [16, 256]; K64, V64 [n, 2, 256]; query head h reads key/value head h // 8."""
        qh = q.astype(f64).reshape(2, 8, 256)
        a = 0.0625 * np.einsum("jhd,njd->jhn", qh, K64)
        a = np.exp(a - a.max(-1, keepdims=True))
        wt = a / a.sum(-1, keepdims=True)
        o = np.einsum("jhn,njd->jhd", wt, V64).reshape(16, 256)
        return r32(o), wt.reshape(16, -1)

    def attn(self, x: np.ndarray, pos: np.ndarray, seqs: list[tuple[int, int]], L: int,
             tr: dict | None = None) -> np.ndarray:
        n = x.shape[0]
        pr = self.attn_project(x, pos, L)
        if self.kv_bf16:                    # the engine's KV cells: rotated K and V stored as BF16, read from there
            pr["k"], pr["v"] = round_bf16(pr["k"]), round_bf16(pr["v"])
        o = np.empty((n, 16, 256), f32)
        wts = {}
        for st, T in seqs:
            sl = slice(st, st + T)
            K64, V64 = pr["k"][sl].astype(f64), pr["v"][sl].astype(f64)
            kg64 = self.group_keys(pr["r"][sl], pr["c"][sl], pr["s"][sl], L).astype(f64) if T > 2051 else None
            for t in range(T):
                cells = self.select(t, pr["iq"][st + t], kg64) if T > 2051 else None
                if cells is None:
                    o[st + t], wt = self.attend(pr["q"][st + t], K64[:t + 1], V64[:t + 1])
                else:
                    o[st + t], wt = self.attend(pr["q"][st + t], K64[cells], V64[cells])
                if tr is not None:
                    wts[st + t] = wt
        u = r32(o.astype(f64) * sigmoid(pr["gate"])).reshape(n, 4096)                # 4.11
        y = r32(self.prod(self.ck.w(f"{P}layers.{L}.self_attn.o_proj.weight"), u))
        if tr is not None:
            tr.update(pr, o=o, wts=wts, y=y)
        return y

    # ---- mixture of experts (spec 04 4.1, FP32 form 4.6; weights spec 05 4.2)
    def expert(self, L: int, e: int, X: np.ndarray, tr: dict | None = None) -> np.ndarray:
        pe = f"{P}layers.{L}.mlp.experts.{e}."

        def mat(nm):
            return (decode_qs(self.ck.raw(pe + nm + ".weight"), self.ck.raw(pe + nm + ".weight_scale")).astype(f64),
                    float(self.ck.raw(pe + nm + ".weight_scale_2")))
        Wg, cg = mat("gate_proj")
        Wu, cu = mat("up_proj")
        Wd, cd = mat("down_proj")
        G = r32(cg * self.prod(Wg, X, fp4=True))
        U = r32(cu * self.prod(Wu, X, fp4=True))
        h = r32(silu(G) * U.astype(f64))
        Y = r32(cd * self.prod(Wd, h, fp4=True))
        if tr is not None:
            tr.update(G=G, U=U, h=h, Y=Y)
        return Y

    def moe(self, x: np.ndarray, L: int, tr: dict | None = None):
        p = f"{P}layers.{L}.mlp."
        n = x.shape[0]
        lg = r32(self.prod(self.ck.w(p + "gate.weight"), x))                         # step 1
        z = r32(self.prod(self.ck.w(p + "shared_expert_gate.weight"), x))[:, 0]
        idx = np.argsort(-lg.astype(f64), axis=1, kind="stable")[:, :8]              # step 3, ties: lower index
        ls = np.take_along_axis(lg, idx, 1).astype(f64)
        t = np.exp(ls - ls[:, :1])
        wr = r32(t / t.sum(1, keepdims=True))                                        # step 4 (4.6 form)
        Y = np.zeros((n, 8, 2048), f32)

        def run(e):
            rows, ranks = np.nonzero(idx == e)
            return rows, ranks, self.expert(L, int(e), x[rows])
        for rows, ranks, Ye in self.pool.map(run, np.unique(idx)):       # experts are independent
            Y[rows, ranks] = Ye
        gs = r32(self.prod(self.ck.w(p + "shared_expert.gate_proj.weight"), x))     # step 8
        us = r32(self.prod(self.ck.w(p + "shared_expert.up_proj.weight"), x))
        hs = r32(silu(gs) * us.astype(f64))
        s = r32(self.prod(self.ck.w(p + "shared_expert.down_proj.weight"), hs))
        a = r32(sigmoid(z))                                                          # step 9
        out = r32(np.einsum("nr,nrc->nc", wr.astype(f64), Y.astype(f64))
                  + a.astype(f64)[:, None] * s.astype(f64))                          # steps 6d, 7, 10
        if tr is not None:
            tr.update(l=lg, z=z, idx=idx, w=wr, Y=Y, s=s, a=a, out=out)
        return out, idx, wr

    # ---- PLE / n-gram embedding (spec 06 4.1-4.3)
    def ngram_rows(self, ids: np.ndarray) -> np.ndarray:
        """16 table rows per token of ONE sequence (4.1)."""
        x0 = np.asarray(ids, np.int64)
        p1 = np.concatenate([[EOS], x0[:-1]]).astype(np.int64)
        p2 = np.concatenate([[EOS, EOS], x0[:-2]]).astype(np.int64)[:len(x0)]
        c2 = np.where(p1 == EOS, EOS, p2)
        mixed2 = (x0 * self.mult[0]) ^ (p1 * self.mult[1])
        mixed3 = mixed2 ^ (c2 * self.mult[2])
        rows = np.empty((len(x0), 16), np.int64)
        rows[:, :8] = mixed2[:, None] % self.hsize[None, :8] + self.hoff[None, :8]
        rows[:, 8:] = mixed3[:, None] % self.hsize[None, 8:] + self.hoff[None, 8:]
        return rows

    def ngram_e(self, rows: np.ndarray) -> np.ndarray:
        """Joined vector e [n, 2048] (4.2): E4M3 byte x scale, exact in float32."""
        out = np.empty((rows.shape[0], 16, 128), f32)
        pre = P + "layers.1.ple.ple_embedding.ngram_embedding.shard_"
        for i, j in np.ndindex(rows.shape):
            g = int(rows[i, j])
            out[i, j] = r32(E4M3[self.ck.raw(f"{pre}{g // NGRAM_SHARD_ROWS}.weight")[g % NGRAM_SHARD_ROWS]]
                            * self.ng_scale)
        return out.reshape(rows.shape[0], 2048)

    @staticmethod
    def group_norm(X: np.ndarray, gain64: np.ndarray) -> np.ndarray:
        X64 = X.astype(f64).reshape(X.shape[0], 4, 2048)
        r = 1.0 / np.sqrt(np.mean(X64 * X64, -1, keepdims=True) + EPS)
        return r32(X64 * r * gain64.reshape(4, 2048))

    def ple(self, R: np.ndarray, ids: np.ndarray, seqs: list[tuple[int, int]], tr: dict | None = None):
        p = P + "layers.1.ple."
        n = R.shape[0]
        rows = np.concatenate([self.ngram_rows(ids[st:st + T]) for st, T in seqs])
        e = self.ngram_e(rows)                                                        # step 6
        K = r32(self.prod(self.ck.w(p + "key_proj.weight"), e))                       # step 7
        Vv = r32(self.prod(self.ck.w(p + "value_proj.weight"), e))
        Kn = self.group_norm(K, 1.0 + self.ck.w(p + "norm_key.weight"))               # step 8
        Qn = self.group_norm(R.reshape(n, 8192), 1.0 + self.ck.w(p + "norm_query.weight"))
        z = r32((Kn.astype(f64) * Qn.astype(f64)).sum(-1) / math.sqrt(2048))         # step 9
        z64 = z.astype(f64)
        u = r32(np.sign(z64) * np.sqrt(np.maximum(np.abs(z64), 1e-6)))                # step 10
        sg = r32(sigmoid(u))                                                           # step 11
        G = r32(sg.astype(f64)[:, :, None] * Vv.astype(f64)[:, None, :]).reshape(n, 8192)
        N = self.group_norm(G, 1.0 + self.ck.w(p + "norm_conv.weight")).reshape(n, 8192)   # step 12
        cw = self.ck.w(p + "conv1d.weight").reshape(8192, 4)
        A = np.empty((n, 8192), f32)
        for st, T in seqs:                                                            # step 13, dilation 3
            Nh = np.concatenate([np.zeros((9, 8192), f64), N[st:st + T].astype(f64)])
            A[st:st + T] = r32(cw[:, 3] * Nh[9:9 + T] + cw[:, 2] * Nh[6:6 + T] + cw[:, 1] * Nh[3:3 + T]
                               + cw[:, 0] * Nh[0:T])
        C = r32(silu(A))                                                               # step 14
        D = r32(G.astype(f64) + C.astype(f64))
        Rn = r32(R.reshape(n, 8192).astype(f64) + D.astype(f64)).reshape(n, 4, 2048)  # step 15
        if tr is not None:
            tr.update(rows=rows, e=e, z=z, sg=sg, D=D)
        return Rn

    # ---- head (spec 07 4.1)
    def head(self, h: np.ndarray, chunk: int = 16384) -> np.ndarray:
        W = self.ck.raw("lm_head.weight")
        hx = np.asarray(h, f32)
        if self.emu:
            hx = round_bf16(hx)
        hx = hx.astype(f64)
        out = np.empty((h.shape[0], V), f32)
        for v0 in range(0, V, chunk):
            out[:, v0:v0 + chunk] = r32(bf16_to_f64(W[v0:v0 + chunk]) @ hx.T).T
        return out

    def embed(self, ids: np.ndarray) -> np.ndarray:
        e = r32(bf16_to_f64(self.ck.raw(P + "embed_tokens.weight")[np.asarray(ids, np.int64)]))
        return np.repeat(e[:, None, :], 4, axis=1)                                     # four copies (01 4.2 step 4)

    # ---- whole model, layer by layer over all rows of all sequences
    def forward(self, seqs_ids: list[list[int]], dump: list[list[int]] | None = None,
                logits_at: list[list[int]] | None = None, media: list[list] | None = None,
                routes: bool = False) -> dict:
        """dump[s]: positions of sequence s whose streams after every layer, routing and inject weights are kept.
        logits_at[s]: positions of sequence s whose final h and logits are computed. Empty state at the start.
        media[s]: None or the spans of sequence s, (cell, gh, gw, rows) in ascending cells with rows = uint16 BF16 bits
        [span_rows][2048] (module doc "Media form"); routes: also return every row's experts and weights."""
        seqs, st = [], 0
        for ids in seqs_ids:
            seqs.append((st, len(ids)))
            st += len(ids)
        n = st
        ids = np.concatenate([np.asarray(s, np.int64) for s in seqs_ids])
        pos = np.concatenate([np.arange(T) for _, T in seqs])
        over_rows, over_vals = [], []
        self.kv_bf16 = bool(self.emu and media is not None and any(media))
        if media is not None and any(media):
            if len(media) != len(seqs):
                raise ValueError("media: one entry per sequence")
            p3 = []
            for (s0, T), spans, sid in zip(seqs, media, seqs_ids):
                spans = spans or []
                p, d = rope_index(sid, spans)
                pc, dc = rope_closed(T, spans)
                if not np.array_equal(p, pc) or d != dc:
                    raise AssertionError("rope_index and the closed form disagree")
                p3.append(p)
                for cell, gh, gw, rows in spans:
                    k = span_rows(gh, gw)
                    rows = np.asarray(rows)
                    if rows.dtype != np.uint16 or rows.shape != (k, 2048) or cell < 0 or cell + k > T:
                        raise ValueError(f"media span at {cell}: rows must be uint16 BF16 [{k}][2048] inside the sequence")
                    over_rows.append(s0 + cell + np.arange(k))
                    over_vals.append(r32(bf16_to_f64(rows)))
            pos = np.concatenate(p3)                                                     # [n, 3]
        drows = [seqs[s][0] + q for s, ps in enumerate(dump or []) for q in ps]
        lrows = [seqs[s][0] + q for s, ps in enumerate(logits_at or []) for q in ps]
        t0 = time.perf_counter()
        R = self.embed(ids)
        if over_rows:                                    # the rows replace the embedding; four copies (S16 4.1, 4.2)
            R[np.concatenate(over_rows)] = np.concatenate(over_vals)[:, None, :]
        streams = [R[drows].reshape(len(drows), 8192).copy()]
        experts, eweights, inject = [], [], []
        all_idx, all_w = [], []
        for L in range(40):
            if L == 1:
                R = self.ple(R, ids, seqs)
            x, wa = self.hc_read(R, f"{P}layers.{L}.attn_hyper_connection")
            y = self.attn(x, pos, seqs, L) if self.full[L] else self.gdn(x, seqs, L)
            R = self.hc_write(R, y, wa)
            x, wm = self.hc_read(R, f"{P}layers.{L}.mlp_hyper_connection")
            y, idx, wr = self.moe(x, L)
            R = self.hc_write(R, y, wm)
            streams.append(R[drows].reshape(len(drows), 8192).copy())
            experts.append(idx[drows])
            eweights.append(wr[drows])
            inject.append(np.stack([wa[drows], wm[drows]], axis=1))
            if routes:
                all_idx.append(idx)
                all_w.append(wr)
            self.log(f"  layer {L:2d} {'attn' if self.full[L] else 'gdn '} done, {time.perf_counter() - t0:7.1f} s")
        h, _ = self.hc_read(R[lrows], P + "hyper_connection_mixer", inject=False)
        logits = self.head(h) if lrows else np.zeros((0, V), f32)
        self.log(f"  head done, {time.perf_counter() - t0:7.1f} s for {n} rows")
        out = dict(streams=np.stack(streams, axis=1) if drows else None,
                   experts=np.stack(experts, axis=1).astype(np.int32) if drows else None,
                   expert_weights=np.stack(eweights, axis=1) if drows else None,
                   inject=np.stack(inject, axis=1) if drows else None,
                   h=h, logits=logits, seconds=time.perf_counter() - t0, rows=n)
        if routes:
            out.update(routes=np.stack(all_idx, axis=1).astype(np.int32), route_weights=np.stack(all_w, axis=1))
        return out


# --------------------------------------------------------------------------------------------- helpers

def log_softmax(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(f64)
    m = z.max(-1, keepdims=True)
    return z - m - np.log(np.exp(z - m).sum(-1, keepdims=True))


def tokenizer():
    spec = importlib.util.spec_from_file_location("tokenizer_ref", Path(__file__).with_name("tokenizer_ref.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Tokenizer(MODEL_DIR)


def write_safetensors(path: Path, tensors: dict[str, np.ndarray], meta: dict[str, str]) -> None:
    names = {np.dtype(np.float32): "F32", np.dtype(np.int32): "I32", np.dtype(np.uint16): "BF16"}   # BF16: raw bits
    hdr, off, blobs = {"__metadata__": meta}, 0, []
    for k, a in tensors.items():
        a = np.ascontiguousarray(a)
        hdr[k] = {"dtype": names[a.dtype], "shape": list(a.shape), "data_offsets": [off, off + a.nbytes]}
        off += a.nbytes
        blobs.append(a.tobytes())
    h = json.dumps(hdr, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)


def read_safetensors(path: Path) -> tuple[dict[str, np.ndarray], dict]:
    raw = path.read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8:8 + n])
    meta = hdr.pop("__metadata__", {})
    dt = {"F32": np.float32, "I32": np.int32, "BF16": np.uint16}
    out = {k: np.frombuffer(raw[8 + n + v["data_offsets"][0]:8 + n + v["data_offsets"][1]], dt[v["dtype"]])
           .reshape(v["shape"]) for k, v in hdr.items()}
    return out, meta


# --------------------------------------------------------------------------------------------- self test

class Checker:
    def __init__(self):
        self.bad = 0
        self.n = 0

    def near(self, what: str, got, want, rtol: float = 2e-5, atol: float = 0.0) -> None:
        got, want = np.asarray(got, f64).ravel(), np.asarray(want, f64).ravel()
        err = np.abs(got - want)
        ok = got.shape == want.shape and bool(np.all(err <= atol + rtol * np.abs(want)))
        self.n += 1
        if not ok:
            self.bad += 1
        print(f"  {'ok  ' if ok else 'FAIL'} {what}: largest rel. error "
              f"{float(np.max(err / np.maximum(np.abs(want), 1e-300))):.1e}"
              + ("" if ok else f"\n       got  {got[:8]}\n       want {want[:8]}"))

    def same(self, what: str, got, want) -> None:
        ok = np.array_equal(np.asarray(got), np.asarray(want))
        self.n += 1
        self.bad += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {what}" + ("" if ok else f"\n       got  {got}\n       want {want}"))


def selftest(m: Model) -> int:
    c = Checker()
    t0 = time.perf_counter()

    print("spec 05 4.7: NVFP4 decode, layer 0 expert 0; n-gram row 0")
    vec = {"gate": ([0x3CAB6DB7, 0xBD649249, 0xBBE49249, 0x00000000], -7.304371252307e+01, 7.770805851374e+02),
           "up": ([0xBCAB6DB7, 0x3D2B6DB7, 0x80000000, 0xBD649249], -7.896619629418e+01, 7.523262998831e+02),
           "down": ([0x3C792493, 0x3D3ADB6E, 0x3BF92493, 0xBB792493], -3.061665027530e+01, 7.025282990741e+02)}
    for nm, (bits, s1, s2) in vec.items():
        pe = f"{P}layers.0.mlp.experts.0.{nm}_proj."
        codes, sc, g2 = m.ck.raw(pe + "weight"), m.ck.raw(pe + "weight_scale"), float(m.ck.raw(pe + "weight_scale_2"))
        W = decode_qs(codes, sc) * g2                              # exact
        d = r32(E4M3[sc] * g2)                                     # the spec's vector order W4-W5, rounded twice
        Ws = r32(NIBBLES[codes].reshape(W.shape[0], -1, 16) * d[:, :, None].astype(f64)).reshape(W.shape)
        c.same(f"{nm} W[0][0..3] bits (order W4-W5)", Ws[0, :4].view(np.uint32).tolist(), bits)
        c.near(f"{nm} sum W, sum W^2 (order W4-W5)", [Ws.astype(f64).sum(), (Ws.astype(f64) ** 2).sum()], [s1, s2],
               rtol=1e-12)
        c.near(f"{nm} exact W within one float32 ulp (two roundings)", Ws, W, rtol=2.0 ** -23)
    row0 = r32(E4M3[m.ck.raw(P + "layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight")[0]] * m.ng_scale)
    c.near("n-gram row 0 [0..7]", row0[:8], [0.287109375, 0.205078125, 0.046142578, 0.4921875, -0.1025390625,
                                               0.1025390625, 0.205078125, -0.287109375], rtol=1e-8)
    c.near("n-gram row 0 sum", row0.astype(f64).sum(), -1.823272705078, rtol=1e-11)

    print("spec 01 4.9: layer 0 attention read and write, final mixer, token ids 1000 and 50000")
    want = {1000: dict(e=[-0.0006943, 0.0053406, 0.004364, -0.0093994], ms=3.3146302e-05, rs=171.1307917,
                       xn0=[-0.0740253, 0.7559616, 0.5338575, -1.8410119], xn3=[-0.0751856, 0.7639942, 0.5571956, -1.5527647],
                       z=[-3.8868796, -9.5109783, -4.8428237, -3.5833964], lo=[-0.0781149, -0.0007041, -0.0378858, -0.0968601],
                       g0=[0.8456807, 0.9973084, 0.9994625, 0.9993811], g3=[0.9511764, 0.4426431, 0.8156242, 0.8647353],
                       mixed=[-0.0842108, 0.4692189, 0.5241615, -1.3501024], u=[-33.6419797, -30.8060382, -35.2486941, -2.8156805],
                       w=[4.9034737e-15, 8.3586781e-14, 9.8336930e-16, 1.1296538e-01],
                       R3=[-0.0102072, 0.0583461, 0.0635761, -0.1619142], h=[-0.3032056, 0.2164807, 3.4685457, -4.8233985]),
            50000: dict(e=[-6.4373016e-05, 2.0446777e-03, -6.2988281e-02, 1.7852783e-03], ms=1.725e-04, rs=75.9086452,
                        xn0=[-3.0444989e-03, 1.2838065e-01, -3.4179218, 1.5510465e-01],
                        xn3=[-3.0922183e-03, 1.2974479e-01, -3.5673392, 1.3081992e-01],
                        z=[-3.3051451, 0.5870879, -4.3708973, -5.257143], lo=[-0.116986, 0.3773195, -0.0545581, -0.0272486],
                        g0=[0.8910489, 0.9999464, 0.9943997, 0.9999735], g3=[0.9996246, 0.9995772, 0.9996357, 0.9996734],
                        mixed=[-0.0036196, 0.1285871, -3.522716, 0.1195605],
                        u=[-31.4506241, -28.3194673, -30.892915, -2.0855191],
                        w=[4.3873018e-14, 1.0047120e-12, 7.6631525e-14, 2.2102456e-01],
                        R3=[-0.0008644, 0.0304656, -0.841595, 0.0282111],
                        h=[-1.5061912e-02, 4.0469789e-01, -22.352712, 4.5557706e-01])}
    R = m.embed([1000, 50000])
    tr = {}
    mixed, w = m.hc_read(R, P + "layers.0.attn_hyper_connection", tr=tr)
    R2 = m.hc_write(R, mixed, w)
    trf = {}
    hmix, _ = m.hc_read(R, P + "hyper_connection_mixer", inject=False, tr=trf)
    for i, tok in enumerate((1000, 50000)):
        wv = want[tok]
        rt = 2e-6
        c.near(f"{tok} e", R[i, 0, :4], wv["e"], rtol=1e-4)
        c.near(f"{tok} ms, rsqrt", [tr["ms"][i, 0], tr["rs"][i, 0]], [wv["ms"], wv["rs"]], rtol=3e-4)   # 4 digits
        c.near(f"{tok} xn[0], xn[3]", np.r_[tr["xn"][i, 0, :4], tr["xn"][i, 3, :4]], wv["xn0"] + wv["xn3"], rtol=rt)
        c.near(f"{tok} z, lo", np.r_[tr["z"][i, :4], tr["lo"][i, :4]], wv["z"] + wv["lo"], rtol=1e-5, atol=1e-7)
        c.near(f"{tok} g[0], g[3]", np.r_[tr["g"][i, :4], tr["g"][i, 6144:6148]], wv["g0"] + wv["g3"], rtol=rt)
        c.near(f"{tok} mixed", tr["mixed"][i, :4], wv["mixed"], rtol=1e-5)
        c.near(f"{tok} u, w", np.r_[tr["u"][i], tr["w"][i]], wv["u"] + wv["w"], rtol=1e-5)
        c.near(f"{tok} R[3] after the write", R2[i, 3, :4], wv["R3"], rtol=1e-5)
        c.near(f"{tok} final mixer h", hmix[i, :4], wv["h"], rtol=1e-5)

    print("spec 02 4.9: Gated DeltaNet layer 0, 24 tokens from zero state")
    tt, nn = np.arange(24, dtype=f64)[:, None], np.arange(2048, dtype=f64)[None, :]
    x = round_bf16(r32(np.sin(0.01 * (nn + 1) * (tt + 1)) + 0.5 * np.cos(0.37 * nn + 1.1 * tt)))
    c.near("input x[0][0..3], x[23][2047]", np.r_[x[0, :4], x[23, 2047]],
           [0.51171875, 0.486328125, 0.3984375, 0.26171875, 0.53515625], rtol=0)
    tr = {}
    out = m.gdn(x, [(0, 24)], 0, tr=tr)
    c.near("m[0][0], m[0][2048], m[0][4096], m[23][8191]",
           [tr["m"][0, 0], tr["m"][0, 2048], tr["m"][0, 4096], tr["m"][23, 8191]],
           [-0.75149253, 0.51226518, 1.70790380, 0.77313797], rtol=1e-6)
    c.near("g[t=0][0..3], g[t=23][0..3]", np.r_[tr["g"][0, :4], tr["g"][23, :4]],
           [-0.224538665, -77.6464830, -6.65643556e-05, -2.12859662e-03,
            -0.976738504, -77.6424304, -2.13468869e-04, -6.39897248e-03], rtol=2e-6)
    c.near("beta[t=0][0..3]", tr["beta"][0, :4], [0.437724733, 0.795499236, 0.445930852, 0.492869487], rtol=1e-6)
    c.near("kn, qs, v at t=5", np.r_[tr["kn"][5, 3, :3], tr["qs"][5, 3, :3], tr["v"][5, 7, :3]],
           [-0.158326392, 0.031759906, -0.036678565, 0.00024433, -0.003841525, 0.000131096,
            -0.011471536, 0.018019859, 0.025191304], rtol=2e-5)
    c.near("o[t=0][h=0], o[t=23][h=0], o[t=23][h=31][124..]",
           np.r_[tr["o"][0, 0, :4], tr["o"][23, 0, :4], tr["o"][23, 31, 124:]],
           [-1.506174271e-05, 6.082391954e-05, 7.359137635e-05, -3.607730525e-05,
            3.213229940e-04, 7.337862692e-05, -3.442785483e-04, 3.667923919e-04,
            4.083529796e-05, 2.165883036e-04, 2.583745159e-05, 5.805766269e-06], rtol=2e-4)
    S = tr["S"].astype(f64)
    c.near("S after token 23 (4 elements)", [S[0, 0, 0], S[0, 1, 0], S[0, 0, 1], S[31, 127, 126]],
           [1.830810802e-03, -5.733980087e-06, 3.580093468e-04, 4.821069468e-04], rtol=1e-4)
    c.near("sum |S|, sum S^2", [np.abs(S).sum(), (S * S).sum()], [942.130110, 8.722391], rtol=1e-5)
    c.near("out[0][0..3], out[23][0..3], out[23][2044..]", np.r_[out[0, :4], out[23, :4], out[23, 2044:]],
           [0.179074887, 0.001488541, -0.278891348, -0.185732488, -0.204336125, -0.085121925, 0.108920860,
            -0.134920279, -0.002521217, -0.345344546, 0.480891687, 0.045403615], rtol=1e-4)
    o64 = out.astype(f64)
    c.near("rms and sum of out", [np.sqrt(np.mean(o64 ** 2)), o64.sum()], [0.16063154, 1.681922], rtol=2e-5)

    print("spec 03 4.14: attention layer 3 (tokens 0..2) and its indexer (tokens 0..7)")
    tt, cc = np.arange(8, dtype=f64)[:, None], np.arange(2048, dtype=f64)[None, :]
    x = r32(math.sqrt(2) * np.sin(0.37 * cc + 0.11 + 0.5 * tt))
    tr = {}
    y = m.attn(x[:3], np.arange(3), [(0, 3)], 3, tr=tr)
    c.near("q[0][0:3], k[1][0:3], gate[0][0:3] of token 2", np.r_[tr["q"][2, 0, :3], tr["k"][2, 1, :3],
                                                                   tr["gate"][2, 0, :3]],
           [0.62044091, 0.34597108, 0.95048286, 0.39617693, -0.25140593, -0.02640690,
            -0.16862577, 0.31138392, -1.28009904], rtol=2e-5)
    wt = tr["wts"][2]
    c.near("weights of heads 0, 8, 15 over cells 0..2", np.r_[wt[0], wt[8], wt[15]],
           [0.016633, 0.280901, 0.702466, 0.009617, 0.124404, 0.865979, 0.010977, 0.143862, 0.845161],
           rtol=5e-5, atol=1e-6)
    c.near("y[0:4], rms(y)", np.r_[y[2, :4], np.sqrt(np.mean(y[2].astype(f64) ** 2))],
           [0.75167706, -0.35197894, 0.25689307, -0.62230373, 0.96059393], rtol=2e-5)
    pr = m.attn_project(x, np.arange(8), 3)
    kg = m.group_keys(pr["r"], pr["c"], pr["s"], 3)
    c.near("r of token 0, kg[0], kg[1]", np.r_[pr["r"][0, :3], kg[0, :3], kg[1, :3]],
           [0.69144288, 4.95125848, -0.54050952, -0.01285481, 2.01144093, 0.10698684,
            -1.07402720, 2.65775544, 0.65870064], rtol=3e-5)
    hs3 = pr["iq"][3].astype(f64) @ kg[0].astype(f64)
    hs7 = pr["iq"][7].astype(f64) @ kg[:2].astype(f64).T
    c.near("token 3: iq[0][0:3], head sums with kg[0], score",
           np.r_[pr["iq"][3, 0, :3], hs3, np.maximum(hs3, 0).sum() / math.sqrt(128)],
           [0.21807581, 0.84070026, 1.11173046, 74.889353, 19.722126, -17.625403, -60.453142, 8.36255230], rtol=3e-5)
    c.near("token 7: iq[0][0:3], head sums with kg[0], kg[1], scores",
           np.r_[pr["iq"][7, 0, :3], hs7[:, 0], hs7[:, 1], np.maximum(hs7, 0).sum(0) / math.sqrt(128)],
           [0.02055628, 0.13037689, 0.21783030, -97.646291, -49.704774, 8.682035, 58.125781,
            64.550790, 38.035558, -5.254509, -45.162495, 5.90503241, 9.06743777], rtol=3e-5)

    print("spec 04 4.7: MoE layers 0 and 20 on the check row, no activation rounding")
    want = {0: dict(x=[-2, 0.40625, -1.203125, 1.203125], sx=[9.5, 2751.2905], l=[-0.615571, 0.428509, -1.31715],
                    idx=[26, 199, 126, 40, 208, 110, 139, 108],
                    w=[0.214596, 0.154723, 0.151934, 0.124276, 0.103379, 0.0915172, 0.0827312, 0.0768443],
                    r0=[1.00461, -0.345036, -0.253717, 1.86393, 53.7268], sh=[11.7885, -0.0149966, -0.159776, 0.460141],
                    R=[19.1954, -0.0191754], out=[20.0925, -0.0260759, -0.444388, 0.241799, 14.0029]),
            20: dict(x=[-1.8125, 0.609375, -1.015625, 1.390625], sx=[7.46875, 2754.6787], l=[-1.59836, -1.55819, -1.035],
                     idx=[246, 239, 224, 3, 21, 83, 184, 48],
                     w=[0.218529, 0.179046, 0.169562, 0.105146, 0.0971724, 0.0852521, 0.0768806, 0.0684126],
                     r0=[-0.845665, 0.715219, -0.181658, -0.313374, 36.224], sh=[17.9488, -0.408111, -0.483963, 0.381317],
                     R=[13.6654, -0.0172944], out=[15.0429, -0.172914, -0.0371918, 0.529649, -11.8959])}
    for L, wv in want.items():
        j = np.arange(2048, dtype=np.uint64)
        vv = (j * np.uint64(2654435761) + np.uint64(L * 40503 + 12345)) % np.uint64(2 ** 32)
        xr = r32((((vv // np.uint64(65536)) % np.uint64(257)).astype(f64) - 128) / 64)[None, :]
        c.near(f"L{L} x[0..3], sum x, sum x^2", np.r_[xr[0, :4], xr.sum(), (xr.astype(f64) ** 2).sum()],
               wv["x"] + wv["sx"], rtol=1e-7)
        tr = {}
        out, idx, wr = m.moe(xr, L, tr=tr)
        c.near(f"L{L} l[0..2]", tr["l"][0, :3], wv["l"], rtol=2e-5)
        c.same(f"L{L} idx", idx[0].tolist(), wv["idx"])
        c.near(f"L{L} w", wr[0], wv["w"], rtol=2e-5)
        te = {}
        m.expert(L, wv["idx"][0], xr, tr=te)
        y0 = te["Y"][0].astype(f64)
        c.near(f"L{L} rank 0: g[0], u[0], h[0], y[0], |y|",
               [te["G"][0, 0], te["U"][0, 0], te["h"][0, 0], y0[0], np.linalg.norm(y0)], wv["r0"], rtol=2e-5)
        s64 = tr["s"][0].astype(f64)
        c.near(f"L{L} shared: |s|, s[0], z, a", [np.linalg.norm(s64), s64[0], tr["z"][0], tr["a"][0]], wv["sh"],
               rtol=2e-5)
        Rr = np.einsum("r,rc->c", wr[0].astype(f64), tr["Y"][0].astype(f64))
        c.near(f"L{L} |R|, R[0]", [np.linalg.norm(Rr), Rr[0]], wv["R"], rtol=5e-5)
        o64 = out[0].astype(f64)
        c.near(f"L{L} |out|, out[0], out[1], out[2047], sum out",
               [np.linalg.norm(o64), o64[0], o64[1], o64[2047], o64.sum()], wv["out"], rtol=5e-5)

    print("spec 06 4.6: n-gram rows, joined vectors and the block on the stated input")
    ids = [248045, 846, 198, 9419, 1814, 0, 248044, 9419, 1814]
    rows_want = [
        [9099422, 11480803, 26399629, 33825922, 40884038, 50040723, 60718268, 75471548,
         89441606, 93962207, 102222825, 119876381, 121298804, 137535089, 144108711, 155630898],
        [2419336, 19611887, 21448030, 33184542, 47371739, 56506875, 66462407, 75933623,
         82894921, 97588741, 101171030, 115532674, 128996622, 138118655, 143090465, 158357039],
        [7539652, 16838735, 22812952, 34889164, 47047222, 51736549, 67492514, 74582228,
         87700376, 97127815, 103994581, 119145462, 128238742, 133182201, 147709567, 150199344],
        [6887857, 15331316, 29197731, 33780825, 49806920, 57232298, 63056552, 70782889,
         84370454, 91994328, 105817957, 114076661, 128668564, 139805017, 142403123, 153221892],
        [6718905, 10386091, 29077140, 31804322, 45567921, 51605686, 67476765, 70348321,
         80260612, 98847355, 105303795, 114355219, 129938002, 132206584, 147635681, 150194351],
        [4890578, 19877990, 24608347, 35931970, 47491987, 52124405, 67283984, 74176668,
         80672442, 96212314, 103313612, 119175240, 123782109, 137241971, 147813984, 158691981],
        [1588242, 12699658, 29673291, 34351347, 47127480, 54232182, 63082576, 75845081,
         83080147, 99851440, 105585692, 119304505, 120853188, 135881537, 145058880, 158184875],
        [6859134, 19245882, 28076495, 30402469, 45473891, 50280956, 60026288, 76926879,
         88534154, 97479650, 103450693, 111819513, 127198202, 136060796, 147061722, 152032497],
        [6718905, 10386091, 29077140, 31804322, 45567921, 51605686, 67476765, 70348321,
         80171344, 97839327, 108780095, 111739578, 121076949, 138556198, 141183265, 152868609]]
    rows = m.ngram_rows(np.array(ids))
    c.same("16 rows of each of the 9 tokens", rows.tolist(), rows_want)
    e = m.ngram_e(rows).astype(f64)
    c.near("sum(e), sum(e^2), e[0], e[2047] per token",
           np.stack([e.sum(1), (e * e).sum(1), e[:, 0], e[:, 2047]], 1),
           [[4.617201805, 127.198923696, 0.41015625, -0.0563964844],
            [-2.383272171, 124.074484359, -0.000640869141, -0.24609375],
            [-8.294058323, 128.883143822, -0.328125, -0.533203125],
            [0.672882557, 125.913366858, -0.1640625, 0.112792969],
            [4.644438744, 123.701884796, 0.08203125, -0.1640625],
            [39.452174664, 131.334025813, 0.205078125, -0.00704956055],
            [-5.192562103, 124.911779207, 0.0615234375, 0.184570312],
            [-10.283876896, 159.616948316, -0.4921875, 0.24609375],
            [7.214964867, 127.189625443, 0.08203125, 0.369140625]], rtol=1e-9, atol=1e-8)
    tt, cc = np.arange(9)[:, None], np.arange(8192)[None, :]
    H = r32((2 * ((31 * cc + 17 * tt) % 64) - 63) / 64).reshape(9, 4, 2048)
    tr = {}
    Rn = m.ple(H, np.array(ids), [(0, 9)], tr=tr)
    D = tr["D"].astype(f64)
    c.near("z[0..3] per token", tr["z"], [
        [-6.241453, -1.840844, -2.564669, 1.009448], [4.364680, -0.009071, 1.419771, 1.297837],
        [-2.507544, 2.582740, -1.566121, -3.128750], [-1.396298, -3.559634, 0.158827, 0.221783],
        [-3.755747, -1.595855, -1.424862, 0.563750], [7.916237, 0.772382, 2.806783, 2.248455],
        [-2.153765, 2.782974, -2.061539, -2.622665], [-0.145099, -2.390967, 1.749160, -0.918210],
        [0.491695, -0.994835, -0.699365, 0.053530]], rtol=3e-6, atol=2e-6)
    c.near("sg[0..3] per token", tr["sg"], [
        [0.075978, 0.204765, 0.167778, 0.731984], [0.889847, 0.476208, 0.767017, 0.757538],
        [0.170297, 0.833007, 0.222450, 0.145688], [0.234756, 0.131621, 0.598335, 0.615606],
        [0.125870, 0.220411, 0.232602, 0.679360], [0.943405, 0.706584, 0.842287, 0.817498],
        [0.187312, 0.841339, 0.192196, 0.165279], [0.405905, 0.175625, 0.789607, 0.277232],
        [0.668456, 0.269450, 0.302319, 0.557585]], rtol=5e-6, atol=1e-6)
    c.near("sum(D), sum(D^2) per token", np.stack([D.sum(1), (D * D).sum(1)], 1), [
        [20.192799, 71.115988], [43.087638, 243.729213], [4.774121, 93.258946], [23.845372, 87.331252],
        [-10.242137, 62.227446], [40.863335, 320.736016], [17.650121, 97.227697], [16.066266, 148.621865],
        [-18.385892, 103.203903]], rtol=2e-6, atol=2e-5)
    c.near("H' = H + D", Rn.reshape(9, 8192), H.reshape(9, 8192).astype(f64) + D, rtol=1e-7, atol=1e-7)

    print(f"{c.n - c.bad} of {c.n} checks passed, {time.perf_counter() - t0:.1f} s")
    return 1 if c.bad else 0


# --------------------------------------------------------------------------------------------- commands

def fixture_cases(tok) -> list[dict]:
    chat = json.loads((GOLDEN / "chat" / "10_chat_format.json").read_text(encoding="utf-8"))
    pids, oids = chat["prompt"]["token_ids"], chat["output"]["token_ids"]
    return [
        dict(name="ple_example", ids=[248045, 846, 198, 9419, 1814, 0, 248044, 9419, 1814], positions=list(range(1, 9)),
             text="spec 06 4.6: <|im_start|>user\\nHello world!<|endoftext|>Hello world (n-gram cut at 248044)"),
        dict(name="chat10", ids=pids + oids[:7], positions=list(range(len(pids) - 1, len(pids) + 7)),
             text="tests/golden/basalt/chat/10_chat_format.json: prompt and the first 7 written tokens; the logits "
                  "of the 8 positions predict written tokens 0..7 (all safe steps)"),
    ]


def cmd_fixtures(m: Model, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = fixture_cases(None)
    res = m.forward([c["ids"] for c in cases], dump=[c["positions"] for c in cases],
                    logits_at=[c["positions"] for c in cases])
    k = 0
    total = 0
    for c in cases:
        n = len(c["positions"])
        sl = slice(k, k + n)
        k += n
        meta = {"what": "forward_ref.py reference: residual streams after every layer, routing, final h and logits",
                "arithmetic": "float32 values, float64 inside every operation; exact BF16/NVFP4/FP8 weights; "
                              "experts W4A16 without activation rounding" + ("; EMULATED A1 ROUNDING" if m.emu else ""),
                "streams": "[positions][41][8192]: index 0 = the four embedding copies before layer 0, index l+1 = "
                           "after layer l (attention write and MoE write done; layer 1 includes the PLE term); flat "
                           "index c*2048+d",
                "experts": "[positions][40][8]: routed experts in rank order; expert_weights the renormalised weights",
                "inject": "[positions][40][2][4]: injection weights of the attention read and of the MLP read",
                "h": "[positions][2048]: output of the final mixer; logits [positions][248320] = lm_head @ h",
                "prompt": c["text"], "created": time.strftime("%Y-%m-%d"), "seconds_for_both": f"{res['seconds']:.0f}"}
        path = out_dir / f"{c['name']}{'_a1' if m.emu else ''}.safetensors"
        write_safetensors(path, {"token_ids": np.asarray(c["ids"], np.int32),
                                 "positions": np.asarray(c["positions"], np.int32),
                                 "streams": res["streams"][sl], "experts": res["experts"][sl],
                                 "expert_weights": res["expert_weights"][sl], "inject": res["inject"][sl],
                                 "h": res["h"][sl], "logits": res["logits"][sl]}, meta)
        total += path.stat().st_size
        lp = log_softmax(res["logits"][sl])
        top = np.argmax(lp, 1)
        print(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB; top-1 per position {top.tolist()}, "
              f"p {np.exp(lp[np.arange(n), top]).round(3).tolist()}")
    print(f"fixtures: {total / 1e6:.1f} MB, {res['seconds']:.0f} s for {res['rows']} rows")
    return 0


def compare_fixtures(dir_a: Path, suffix: str) -> int:
    """Spread between this reference and its A1-emulated variant (what the M1 bounds can be set from)."""
    for f in sorted(dir_a.glob("*.safetensors")):
        if f.stem.endswith("_a1"):
            continue
        g = f.with_name(f.stem + suffix + ".safetensors")
        if not g.exists():
            continue
        a, _ = read_safetensors(f)
        b, _ = read_safetensors(g)
        sa, sb = a["streams"].astype(f64), b["streams"].astype(f64)
        rel = np.linalg.norm(sa - sb, axis=2) / np.maximum(np.linalg.norm(sa, axis=2), 1e-30)
        la, lb = a["logits"].astype(f64), b["logits"].astype(f64)
        pa, pb = log_softmax(la), log_softmax(lb)
        kl = (np.exp(pa) * (pa - pb)).sum(1)
        srt = np.sort(la, 1)
        print(f"{f.stem}: streams rel. L2 per layer max {rel.max():.2e} (median over layers of the max "
              f"{np.median(rel.max(0)):.2e}); logits max abs diff {np.abs(la - lb).max():.3f}; KL max {kl.max():.2e}; "
              f"top-1 equal {int((la.argmax(1) == lb.argmax(1)).sum())}/{len(la)} "
              f"(margins {np.round(srt[:, -1] - srt[:, -2], 2).tolist()})")
    return 0


def cmd_golden(m: Model, names: list[str]) -> int:
    cases = []
    for nm in names:
        d = json.loads((GOLDEN / f"{nm}.json").read_text(encoding="utf-8"))
        cases.append((nm, d))
    seqs, lpos = [], []
    for nm, d in cases:
        pids, oids = d["prompt"]["token_ids"], d["output"]["token_ids"]
        seqs.append(pids + oids[:-1])
        lpos.append([len(pids) - 1 + s for s in range(len(oids))])
    res = m.forward(seqs, logits_at=lpos)
    k = 0
    tot = dict(safe=0, safe_ok=0, steps=0, top_ok=0)
    worst = []
    for (nm, d), lp_rows in zip(cases, lpos):
        o = d["output"]
        lg = res["logits"][k:k + len(lp_rows)]
        k += len(lp_rows)
        lp = log_softmax(lg)
        top = np.argmax(lg, 1)
        safe = o["safe"]
        ok = [int(top[s]) == e for s, e in zip(safe["positions"], safe["expected_ids"])]
        dl = [float(lp[s, e] - o["top_logprobs"][s][0]) for s, e in zip(safe["positions"], safe["expected_ids"])]
        steps = [s for s in range(len(o["token_ids"])) if o["top_ids"][s]]
        topall = [int(top[s]) == o["top_ids"][s][0] for s in steps]
        kls = []
        for s in steps:
            ids = o["top_ids"][s]
            qb = np.exp(np.asarray(o["top_logprobs"][s], f64))
            qb /= qb.sum()
            qr = np.exp(lp[s, ids])
            qr /= qr.sum()
            kls.append(float((qb * np.log(qb / qr)).sum()))
        gp = safe.get("greedy_prefix")
        gok = None if gp is None else all(int(top[s]) == o["token_ids"][s] for s in range(gp))
        bad = [(s, int(top[s]), e, round(float(lp[s, int(top[s])] - lp[s, e]), 3))
               for s, e, okk in zip(safe["positions"], safe["expected_ids"], ok) if not okk]
        print(f"{nm}: safe top-1 {sum(ok)}/{len(ok)}; all steps top-1 {sum(topall)}/{len(topall)}; "
              f"|d logprob| at safe steps max {max(map(abs, dl)):.3f} median {np.median(np.abs(dl)):.3f}; "
              f"KL over Basalt's top-20 mean {np.mean(kls):.4f} max {max(kls):.3f}; "
              f"greedy prefix {gp}: {'reproduced' if gok else 'NOT reproduced' if gok is False else '-'}"
              + (f"; disagreements (step, ours, Basalt's, our margin) {bad}" if bad else ""))
        tot["safe"] += len(ok)
        tot["safe_ok"] += sum(ok)
        tot["steps"] += len(topall)
        tot["top_ok"] += sum(topall)
        worst.append(max(map(abs, dl)))
    print(f"total: safe steps {tot['safe_ok']}/{tot['safe']}, all steps with logprobs {tot['top_ok']}/{tot['steps']}, "
          f"largest |d logprob| at a safe step {max(worst):.3f} nats; {res['seconds']:.0f} s for {res['rows']} rows")
    return 0 if tot["safe_ok"] == tot["safe"] else 1


def cmd_spec410(m: Model) -> int:
    tok = tokenizer()
    A = [760, 6511, 314, 9338, 369]
    B = [248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846, 198, 657, 279, 6511,
         314, 9338, 13, 248046, 198, 248045, 74455, 198, 248068, 248069]
    C = B[:16] + [44240, 799, 4055, 6163, 3299, 13, 248046, 198, 248045, 74455, 198, 248068, 248069] + [332, 43, 9810,
                                                                                                         757, 332]
    res = m.forward([A, B, C], dump=[list(range(5)), list(range(29)), list(range(34))],
                    logits_at=[[4], [28], list(range(28, 34))])
    lp = log_softmax(res["logits"])
    name = ["A last", "B first answer", "C first answer", "C after **", "C after **L", "C after **Lumin",
            "C after **Luminous", "C after **Luminous**"]
    spec = ["' Paris' 0.407 (' known' 0.080, ' ______' 0.065)", "'The' 0.990 (Basalt 0.977)",
            "'C' 0.176, '**' 0.161 (Basalt '**' 0.550)", "'L' 0.525 (Basalt 0.502)", "'umin' 0.442 (Basalt 0.564)",
            "'ous' 0.9997 (Basalt 0.9998)", "'**' 0.952 (Basalt 0.983)", "'<|im_end|>' 0.992"]
    for i in range(len(name)):
        t3 = np.argsort(-lp[i], kind="stable")[:3]
        got = ", ".join(f"{tok.decode([int(t)])!r} {math.exp(lp[i, t]):.4f}" for t in t3)
        print(f"{name[i]:22s} ours: {got:60s} spec 4.10 numpy: {spec[i]}")
    # Basalt's top-20 of B and C, stored with spec 01 4.10 (tokens by bytes), KL as in 4.10
    rows = {"out_chat.json": [(1, 0)], "out2_chat_n12.json": [(2 + s, s) for s in range(6)]}
    for fn, pairs in rows.items():
        f = SCRATCH_410 / fn
        if not f.exists():
            continue
        content = json.loads(f.read_text(encoding="utf-8"))["choices"][0]["logprobs"]["content"]
        for i, s in pairs:
            if s >= len(content):
                continue
            ids = [tok.special[e["token"]] if e["token"] in tok.special else tok.rank[bytes(e["bytes"])]
                   for e in content[s]["top_logprobs"]]
            qb = np.exp([e["logprob"] for e in content[s]["top_logprobs"]])
            qb /= qb.sum()
            qr = np.exp(lp[i, ids])
            qr /= qr.sum()
            print(f"KL to Basalt (its 20 tokens) at {name[i]}: {float((qb * np.log(qb / qr)).sum()):.3f}")
    # the float64 forward of spec 01 4.10 stored its streams after layer 40 and last-row logits
    for tag, i_dump, i_log in (("fr", (0, 5), 0), ("chat", (5, 34), 1), ("c3", (34, 68), 7)):
        fl, fr = SCRATCH_410 / f"fwd_{tag}_logits.npy", SCRATCH_410 / f"fwd_{tag}_R40.npy"
        if not (fl.exists() and fr.exists()):
            continue
        other_l = np.load(fl, allow_pickle=False)
        other_r = np.load(fr, allow_pickle=False).reshape(-1, 8192)
        ours_r = res["streams"][i_dump[0]:i_dump[1], 40].astype(f64)
        rel = np.linalg.norm(ours_r - other_r, axis=1) / np.linalg.norm(other_r, axis=1)
        po, pt = log_softmax(other_l[None])[0], lp[i_log]
        kl = float((np.exp(po) * (po - pt)).sum())
        print(f"against the spec's float64 forward, prompt {tag}: R after layer 39 rel. L2 max {rel.max():.2e}; "
              f"last logits max abs diff {np.abs(other_l - res['logits'][i_log]).max():.2e}; KL {kl:.2e}")
    print(f"{res['seconds']:.0f} s for {res['rows']} rows")
    return 0


def main(argv: list[str]) -> int:
    global MODEL_DIR
    if "--model-dir" in argv:
        i = argv.index("--model-dir")
        MODEL_DIR = Path(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    emu = "--emulate-a1" in argv
    args = [a for a in argv if a != "--emulate-a1"]
    if not args:
        print(__doc__)
        return 2
    m = Model(emulate_a1=emu)
    cmd = args[0]
    if cmd == "selftest":
        return selftest(m)
    if cmd == "fixtures":
        return cmd_fixtures(m, FIXTURES)
    if cmd == "spread":
        return compare_fixtures(FIXTURES, "_a1")
    if cmd == "golden":
        names = args[1:] or ["chat/01_prose_story", "chat/03_code_python", "chat/08_arithmetic",
                             "chat/10_chat_format", "copy/01_prose_english"]
        return cmd_golden(m, names)
    if cmd == "spec410":
        return cmd_spec410(m)
    if cmd == "run":
        ids = [int(s) for s in args[1].split(",")]
        res = m.forward([ids], logits_at=[[len(ids) - 1]])
        lp = log_softmax(res["logits"])[0]
        tok = tokenizer()
        for t in np.argsort(-lp, kind="stable")[:10]:
            print(f"{int(t):7d} {lp[t]:9.4f} {tok.decode([int(t)])!r}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
