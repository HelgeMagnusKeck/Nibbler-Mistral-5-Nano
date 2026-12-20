"""Writes fixture.bin for kern_qsa_tests: real weights of two full-attention layers and reference values from the
formulas of docs/spec/03-attention-qsa.md, computed in float64 with numpy.

Contents (named arrays, see write()):
  L3.*, L23.*   the four norm weights as stored (BF16 bits) and a projection basis: 32 random inputs x_b (N(0,1),
                rounded to BF16 as the BF16 products round their input) through q_proj | k_proj | v_proj |
                index_qk_proj = 9,856 f32 values each. The test builds every token's projections as a fixed
                combination of these 32 rows, on the GPU and on the CPU with the same float operations.
  A.*           the test vectors of spec 03 4.14 (layer 3, x_t[c] = sqrt(2) sin(0.37 c + 0.11 + 0.5 t), t = 0..7):
                projections (f32) and every intermediate the kernels produce, in float64, for a group budget of 512
                (plain causal attention) and of 1 group (token 7 selects 1 of its 2 groups); u also with K and V
                rounded to BF16 as the stage-1 cache stores them (A.ub, A.u1b).
Before writing, the anchors printed in spec 03 4.14 are checked; any miss stops the script (exit 1).

Rotary angles as the engine computes them (spec 03 4.2, float32 angle): inv_freq[i] = float32(1e7^(-i/32)),
angle = float32(float32(p) * inv_freq[i]), cos and sin of that angle in float64.

usage: python -I make_fixture.py [out path]      (about 10 s; reads 220 MB of the checkpoint)
"""
import struct
import sys
from pathlib import Path

import numpy as np

CKPT = Path("<models>/RadixArk-Qwen4-35B-A3B-NVFP4")
TSV = Path(__file__).resolve().parents[3] / "docs" / "spec" / "tensors-main.tsv"
NB = 32  # basis rows


def tensor_index():
    idx = {}
    with open(TSV, encoding="utf-8") as f:
        next(f)
        for line in f:
            name, dtype, shape, nbytes, file, off = line.rstrip("\n").split("\t")
            shape = () if shape == "scalar" else tuple(int(s) for s in shape.split("x"))
            idx[name] = (dtype, shape, int(nbytes), file, int(off))
    return idx


def read_bf16(idx, name):
    dtype, shape, nbytes, file, off = idx[name]
    assert dtype == "BF16", name
    with open(CKPT / file, "rb") as f:
        f.seek(off)
        raw = np.frombuffer(f.read(nbytes), dtype=np.uint16).reshape(shape)
    return raw


def bf16_to_f64(u):
    return (u.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def round_bf16(x):
    b = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    b = (b + 0x7FFF + ((b >> 16) & 1)) >> 16
    return (b.astype(np.uint32) << 16).view(np.float32)


INV_FREQ = np.array([np.float32(1.0 / (1e7 ** (i / 32.0))) for i in range(32)], dtype=np.float32)


def rope_cs(p):
    ang = (np.float32(p) * INV_FREQ).astype(np.float32)
    return np.cos(ang.astype(np.float64)), np.sin(ang.astype(np.float64))


def norm(v, w):
    v = np.asarray(v, dtype=np.float64)
    return v / np.sqrt(np.mean(v * v, axis=-1, keepdims=True) + 1e-6) * (1.0 + w)


def rot(v, p):
    c, s = rope_cs(p)
    out = v.copy()
    a, b = v[..., :32], v[..., 32:64]
    out[..., :32] = a * c - b * s
    out[..., 32:64] = b * c + a * s
    return out


class Layer:
    def __init__(self, idx, l):
        pre = f"model.language_model.layers.{l}.self_attn."
        self.raw = {k: read_bf16(idx, pre + n) for k, n in [
            ("q_norm", "q_norm.weight"), ("k_norm", "k_norm.weight"),
            ("iq_norm", "indexer.q_layernorm.weight"), ("ik_norm", "indexer.k_layernorm.weight")]}
        self.w = {k: bf16_to_f64(v) for k, v in self.raw.items()}
        mats = [read_bf16(idx, pre + n) for n in
                ("q_proj.weight", "k_proj.weight", "v_proj.weight", "indexer.index_qk_proj.weight")]
        self.W = np.concatenate([bf16_to_f64(m) for m in mats], axis=0)   # [9856][2048]
        self.o_proj = bf16_to_f64(read_bf16(idx, pre + "o_proj.weight"))  # [2048][4096]
        self.anchor = {
            "q_proj[0][0:3]": bf16_to_f64(mats[0][0, :3]), "k_proj[0][0:3]": bf16_to_f64(mats[1][0, :3]),
        }

    def token(self, proj, p):
        """Everything the kernels compute for one token from its projections (spec 03 4.4-4.6)."""
        qg = proj[:8192].reshape(16, 512)
        q = rot(norm(qg[:, :256], self.w["q_norm"]), p)
        gate = qg[:, 256:]
        k = rot(norm(proj[8192:8704].reshape(2, 256), self.w["k_norm"]), p)
        v = proj[8704:9216].reshape(2, 256)
        ik = proj[9216:9856]
        iq = rot(norm(ik[:512].reshape(4, 128), self.w["iq_norm"]), p)
        r = ik[512:]
        return dict(q=q, gate=gate, k=k, v=v, iq=iq, r=r)

    def group_key(self, rs, g):
        m = (rs[0] + rs[1] + rs[2] + rs[3]) / 4.0
        return rot(norm(m, self.w["ik_norm"]), 4 * g)


def attend(toks, t, cells, cache=lambda a: a):
    """u (4096) of token t over the given cells (spec 03 4.10, 4.11); cache() is the storage rounding of K and V."""
    u = np.zeros(4096)
    for h in range(16):
        j = h // 8
        K = cache(np.stack([toks[c]["k"][j] for c in cells]))
        V = cache(np.stack([toks[c]["v"][j] for c in cells]))
        a = 0.0625 * (K @ toks[t]["q"][h])
        w = np.exp(a - a.max())
        w /= w.sum()
        o = w @ V
        u[256 * h:256 * h + 256] = o / (1.0 + np.exp(-toks[t]["gate"][h]))
    return u


def selection(L, toks, kg, t, budget):
    T = t + 1
    cg = T // 4
    if cg <= budget:
        return list(range(T)), None
    hs = np.array([[toks[t]["iq"][h] @ kg[g] for h in range(4)] for g in range(cg)])
    sc = np.maximum(hs, 0).sum(axis=1)
    order = sorted(range(cg), key=lambda g: (-sc[g], g))[:budget]
    cells = [4 * g + j for g in sorted(order) for j in range(4)] + list(range(4 * cg, T))
    return cells, (hs, sc)


def check(name, got, want, tol):
    got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
    err = np.max(np.abs(got - want) / np.maximum(np.abs(want), 1e-12))
    print(f"anchor {name:28s} max rel err {err:.2e}  {'ok' if err <= tol else 'FAIL'}")
    return err <= tol


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("fixture.bin")
    idx = tensor_index()
    L3, L23 = Layer(idx, 3), Layer(idx, 23)
    ok = True
    ok &= check("q_proj[0][0:3]", L3.anchor["q_proj[0][0:3]"], [-0.033203125, 0.0068664551, 0.0003147125], 1e-7)
    ok &= check("k_proj[0][0:3]", L3.anchor["k_proj[0][0:3]"], [-0.0139160156, 0.008605957, -0.0100708008], 1e-7)
    ok &= check("q_norm[0:3]", L3.w["q_norm"][:3], [0.2578125, 0.0986328125, 0.55859375], 1e-7)
    ok &= check("ik_norm[0:3]", L3.w["ik_norm"][:3], [-0.9609375, 0.47265625, 0.498046875], 1e-7)

    arrays = []
    rng = np.random.default_rng(20261208)
    for name, L in (("L3", L3), ("L23", L23)):
        for k, v in L.raw.items():
            arrays.append((f"{name}.{k}", v))
        X = round_bf16(rng.standard_normal((NB, 2048))).astype(np.float64)
        arrays.append((f"{name}.basis", (X @ L.W.T).astype(np.float32)))

    # Spec 03 4.14 test vectors, layer 3.
    c = np.arange(2048)
    X = np.stack([np.sqrt(2.0) * np.sin(0.37 * c + 0.11 + 0.5 * t) for t in range(8)])
    proj = X @ L3.W.T
    toks = [L3.token(proj[t], t) for t in range(8)]
    kg = [L3.group_key([toks[4 * g + j]["r"] for j in range(4)], g) for g in range(2)]
    u = np.stack([attend(toks, t, list(range(t + 1))) for t in range(8)])
    y2 = L3.o_proj @ u[2]
    u1 = u.copy()
    cells7, (hs7, sc7) = selection(L3, toks, kg, 7, 1)
    u1[7] = attend(toks, 7, cells7)
    bf = lambda a: round_bf16(a).astype(np.float64)   # stage 1 KV cache (A19): K, V stored as BF16
    ub = np.stack([attend(toks, t, list(range(t + 1)), bf) for t in range(8)])
    u1b = ub.copy()
    u1b[7] = attend(toks, 7, cells7, bf)
    hs3 = np.array([toks[3]["iq"][h] @ kg[0] for h in range(4)])

    ok &= check("q[0][0:3] token 2", toks[2]["q"][0][:3], [0.62044091, 0.34597108, 0.95048286], 2e-6)
    ok &= check("k[1][0:3] token 2", toks[2]["k"][1][:3], [0.39617693, -0.25140593, -0.02640690], 2e-6)
    ok &= check("gate[0][0:3] token 2", toks[2]["gate"][0][:3], [-0.16862577, 0.31138392, -1.28009904], 2e-6)
    ok &= check("y[0:4] token 2", y2[:4], [0.75167706, -0.35197894, 0.25689307, -0.62230373], 2e-6)
    ok &= check("rms(y) token 2", np.sqrt(np.mean(y2 * y2)), 0.96059393, 2e-6)
    ok &= check("r[0:3] token 0", toks[0]["r"][:3], [0.69144288, 4.95125848, -0.54050952], 2e-6)
    ok &= check("kg[0][0:3]", kg[0][:3], [-0.01285481, 2.01144093, 0.10698684], 2e-6)
    ok &= check("kg[1][0:3]", kg[1][:3], [-1.07402720, 2.65775544, 0.65870064], 2e-6)
    ok &= check("iq[0][0:3] token 3", toks[3]["iq"][0][:3], [0.21807581, 0.84070026, 1.11173046], 2e-6)
    ok &= check("head sums token 3, kg[0]", hs3, [74.889353, 19.722126, -17.625403, -60.453142], 2e-6)
    ok &= check("score token 3, kg[0]", np.maximum(hs3, 0).sum() / np.sqrt(128), 8.36255230, 2e-6)
    ok &= check("iq[0][0:3] token 7", toks[7]["iq"][0][:3], [0.02055628, 0.13037689, 0.21783030], 2e-6)
    ok &= check("head sums token 7, kg[0]", hs7[0], [-97.646291, -49.704774, 8.682035, 58.125781], 2e-6)
    ok &= check("head sums token 7, kg[1]", hs7[1], [64.550790, 38.035558, -5.254509, -45.162495], 2e-6)
    ok &= check("scores token 7", sc7 / np.sqrt(128), [5.90503241, 9.06743777], 2e-6)
    if not ok:
        print("FAIL: the reference does not reproduce spec 03 4.14")
        sys.exit(1)

    arrays += [
        ("A.proj", proj.astype(np.float32)),
        ("A.q", np.stack([t["q"] for t in toks])), ("A.k", np.stack([t["k"] for t in toks])),
        ("A.v", np.stack([t["v"] for t in toks])), ("A.iq", np.stack([t["iq"] for t in toks])),
        ("A.r", np.stack([t["r"] for t in toks])), ("A.kg", np.stack(kg)),
        ("A.score7", sc7), ("A.u", u), ("A.u1", u1), ("A.ub", ub), ("A.u1b", u1b),
    ]
    write(out, arrays)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(arrays)} arrays)")


DT = {np.dtype(np.float32): 0, np.dtype(np.uint16): 1, np.dtype(np.float64): 2}


def write(path, arrays):
    """'QSAF', count; per array: name (48 bytes, NUL padded), dtype (0 f32, 1 u16, 2 f64), ndim, 4 dims, data."""
    with open(path, "wb") as f:
        f.write(b"QSAF" + struct.pack("<I", len(arrays)))
        for name, a in arrays:
            a = np.ascontiguousarray(a)
            dims = list(a.shape) + [1] * (4 - a.ndim)
            f.write(name.encode().ljust(48, b"\0"))
            f.write(struct.pack("<6I", DT[a.dtype], a.ndim, *dims))
            f.write(a.tobytes())


if __name__ == "__main__":
    main()
