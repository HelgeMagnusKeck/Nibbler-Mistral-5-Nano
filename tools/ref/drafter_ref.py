"""Numpy reference of the DFlash 2 drafter (spec 08 section 4), milestone M5: commit, block, candidates, selector,
greedy walk. Written from docs/spec/08-dflash2.md only; the target's taps come from tools/ref/forward_ref.py.

Two arithmetics, chosen per run:
  * exact   (default): float64 everywhere, weights exactly as stored, no rounding between steps. This is the
              definition of spec 08 4.11 and is checked against its test vectors (`selftest`).
  * engine  : the rounding points of the GPU kernels (src/kern/draft, README "Arithmetic"): every value between two
              steps is float32, product inputs are rounded to BF16 once (design A1), ring cells and the block's own
              keys and values are BF16; inside a step float64. The GPU is compared with this mode.
RoPE in both: theta[d] = f32(1e7^(-d/64)) (float64, rounded once), angle = f32(f32(P) * theta[d]), cos and sin of
that float32 angle in float64, rounded to float32 (spec 08 4.1: float32 angles and tables).
Ties: top-16 by (value desc, id asc); the walk takes the first of equal scores (spec 08 4.4, 4.6; design 7).

    python -I tools/ref/drafter_ref.py selftest              spec 08 4.11 vectors, exact mode (~3 s)
    python -I tools/ref/drafter_ref.py taps [case ...]       taps + target argmax of golden cases via forward_ref
                                                             (minutes; cached in <ref>/scratch/m5-drafter)
    python -I tools/ref/drafter_ref.py accept [--engine] [case ...]
                                                             acceptance per block and loop AL on the cached taps
    python -I tools/ref/drafter_ref.py fixture               writes tests/kern/draft/data/draft_cases.bin (engine mode)
A case is a golden file name below tests/golden/basalt without .json, e.g. chat/03_code_python.
"""
from __future__ import annotations

import importlib.util
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fr = _load("forward_ref")

DRAFTER_DIR = Path(r"<models>/RadixArk-Qwen4-35B-A3B-Dflash2")
TSV_D = REPO / "docs" / "spec" / "tensors-drafter.tsv"
CACHE = Path(r"<ref>/scratch/m5-drafter")
GOLDEN = REPO / "tests" / "golden" / "basalt"
FIXTURE = REPO / "tests" / "kern" / "draft" / "data" / "draft_cases.bin"

f32, f64 = np.float32, np.float64
N, BLK, NL, H, KVH, D, FF, RANK, C, V = 2048, 8, 5, 16, 2, 128, 6144, 256, 16, 248320
WIN, MASK, EPS = 2048, 248077, 1e-6
TAP_LAYERS = (20, 24, 28, 32, 36)          # target layers whose attention read gives the taps (spec 08 4.2 C0)
THETA = (1e7 ** (-np.arange(64, dtype=f64) / 64.0)).astype(f32)
DEFAULT_CASES = ["chat/03_code_python", "chat/01_prose_story", "copy/03_code_python"]


def bf16(x) -> np.ndarray:
    """Round to BF16 through float32 (RN-even), as float64."""
    return fr.round_bf16(np.asarray(x, f64).astype(f32)).astype(f64)


def rope_tables(pos) -> tuple[np.ndarray, np.ndarray]:
    ang = np.asarray(pos, f64).astype(f32)[..., None] * THETA          # float32 multiply, one rounding
    return np.cos(ang.astype(f64)).astype(f32).astype(f64), np.sin(ang.astype(f64)).astype(f32).astype(f64)


def rope(x: np.ndarray, c: np.ndarray, s: np.ndarray) -> np.ndarray:
    """x [..., 128]; c, s broadcastable to [..., 64]; pairs (d, d + 64) (spec 08 4.1)."""
    x1, x2 = x[..., :64], x[..., 64:]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)


def rms(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS) * w


def silu(x):
    return x / (1.0 + np.exp(-x))


class Drafter:
    def __init__(self, mode: str = "exact", ckm: fr.Checkpoint | None = None):
        assert mode in ("exact", "engine")
        self.mode = mode
        self.ck = fr.Checkpoint(DRAFTER_DIR, TSV_D)
        self.ckm = ckm or fr.Checkpoint()
        cfg = json.loads((DRAFTER_DIR / "config.json").read_text(encoding="utf-8"))
        dc = cfg["dflash_config"]
        want = dict(hidden_size=N, num_hidden_layers=NL, num_attention_heads=H, num_key_value_heads=KVH, head_dim=D,
                    intermediate_size=FF, rms_norm_eps=EPS, sliding_window=WIN, rope_theta=10000000, block_size=BLK,
                    use_gemma_norm=False, is_causal=True, vocab_size=V)
        for k, v in want.items():
            if cfg.get(k) != v:
                raise ValueError(f"drafter config.json {k} = {cfg.get(k)!r}, this reference assumes {v!r}")
        if (dc["target_layer_ids"], dc["mask_token_id"], dc["conv_kernel_size"], dc["conv_group_size"],
                dc["selector_rank"], dc["selector_top_k"], dc["output_multiplier"]) != \
                ([19, 23, 27, 31, 35], MASK, 2, 16, RANK, C, 1.0):
            raise ValueError("dflash_config differs from what this reference assumes")
        self._w: dict[str, np.ndarray] = {}

    # ---- weights (float64, exact), cached
    def w(self, name: str) -> np.ndarray:
        if name not in self._w:
            self._w[name] = self.ck.w(name)
        return self._w[name]

    def lw(self, l: int, name: str) -> np.ndarray:
        return self.w(f"layers.{l}.{name}")

    # ---- rounding points (identity in exact mode)
    def r(self, x):                       # a value between two steps
        return x if self.mode == "exact" else np.asarray(x, f64).astype(f32).astype(f64)

    def rx(self, x):                      # a product input (design A1)
        return x if self.mode == "exact" else bf16(x)

    def rc(self, x):                      # a stored key or value
        return x if self.mode == "exact" else bf16(x)

    def prod(self, W: np.ndarray, x: np.ndarray) -> np.ndarray:
        x2 = np.asarray(self.rx(x), f64).reshape(-1, W.shape[1])
        return self.r((W @ x2.T).T)

    # ---- commit (spec 08 4.2): taps [T, 5, 2048] at positions pos [T] -> c [T, 2048], K, V [5, T, 2, 128]
    def commit(self, taps: np.ndarray, pos) -> dict:
        T = taps.shape[0]
        u = np.asarray(taps, f64).reshape(T, 5 * N)                                     # C1
        e = self.prod(self.w("fc.weight"), u)                                           # C2
        c = self.r(rms(e, self.w("hidden_norm.weight")))                                # C3
        cs, sn = rope_tables(np.asarray(pos))
        K = np.empty((NL, T, KVH, D))
        Vv = np.empty((NL, T, KVH, D))
        for l in range(NL):
            kr = self.prod(self.lw(l, "self_attn.k_proj.weight"), c).reshape(T, KVH, D)  # C4
            vr = self.prod(self.lw(l, "self_attn.v_proj.weight"), c).reshape(T, KVH, D)
            kn = self.r(rms(kr, self.lw(l, "self_attn.k_norm.weight")))                 # C5
            K[l] = self.rc(self.r(rope(kn, cs[:, None, :], sn[:, None, :])))            # C6
            Vv[l] = self.rc(vr)
        return dict(c=c, e=e, K=K, V=Vv)

    def conv(self, x: np.ndarray, base: np.ndarray, delta: np.ndarray) -> np.ndarray:
        """x [nb, 8, N]; base [2 taps, N]; delta [nb, 8, 2 taps, 128 groups] (spec 08 4.1)."""
        d = np.repeat(delta, 16, axis=-1)
        k0 = base[0] + d[:, :, 0]
        k1 = base[1] + d[:, :, 1]
        prev = np.zeros_like(x)
        prev[:, 1:] = x[:, :-1]
        return self.r(k0 * x + k1 * prev)

    # ---- block (spec 08 4.3) for nb anchors at once: anchors [nb], ps [nb], context K/V [5, Tc, 2, 128] indexed by
    # position (only positions < p of each block are read), lo [nb]. Returns h [nb, 8, N] and, with trace, the
    # intermediates of every layer.
    def block(self, anchors, ps, ctxK, ctxV, lo=None, trace: bool = False) -> dict:
        anchors = np.asarray(anchors, np.int64)
        ps = np.asarray(ps, np.int64)
        nb = len(anchors)
        lo = np.zeros(nb, np.int64) if lo is None else np.asarray(lo, np.int64)
        E = self.ckm.raw(fr.P + "embed_tokens.weight")
        x = np.empty((nb, BLK, N))
        x[:, 0] = fr.bf16_to_f64(E[anchors])
        x[:, 1:] = fr.bf16_to_f64(E[MASK])[None, None, :]                               # B0
        posr = ps[:, None] + np.arange(BLK)[None, :]
        cs, sn = rope_tables(posr)                                                      # [nb, 8, 64]
        tr: dict = {}
        r = z = None
        for l in range(NL):
            L = lambda nm: self.lw(l, nm)  # noqa: E731
            if l == 0:                                                                  # B1
                r = x
                a = self.r(rms(x, L("input_layernorm.weight")))
            else:
                s = r + z
                r = self.r(s)
                a = self.r(rms(s, L("input_layernorm.weight")))
            dA = self.prod(L("attention_conv.kernel_projection.weight"), a).reshape(nb, BLK, 2, 2, 128)   # B2
            baseA = L("attention_conv.base_kernel")
            a1 = self.conv(a, baseA[0], dA[:, :, 0])                                    # B3
            q = self.prod(L("self_attn.q_proj.weight"), a1).reshape(nb, BLK, H, D)      # B4
            k = self.prod(L("self_attn.k_proj.weight"), a1).reshape(nb, BLK, KVH, D)
            v = self.prod(L("self_attn.v_proj.weight"), a1).reshape(nb, BLK, KVH, D)
            Q = self.r(rope(self.r(rms(q, L("self_attn.q_norm.weight"))), cs[:, :, None], sn[:, :, None]))  # B5, B6
            Kb = self.rc(self.r(rope(self.r(rms(k, L("self_attn.k_norm.weight"))), cs[:, :, None], sn[:, :, None])))
            Vb = self.rc(v)
            att = np.empty((nb, BLK, H, D))
            for b in range(nb):                                                         # B7
                att[b] = self.attend(Q[b], Kb[b], Vb[b], ctxK[l], ctxV[l], int(ps[b]), int(lo[b]))
            att = self.r(att)
            o = self.prod(L("self_attn.o_proj.weight"), att.reshape(nb * BLK, N)).reshape(nb, BLK, N)   # B8
            y = self.conv(o, baseA[1], dA[:, :, 1])                                     # B9
            s = r + y                                                                   # B10
            r = self.r(s)
            m = self.r(rms(s, L("post_attention_layernorm.weight")))
            dM = self.prod(L("mlp_conv.kernel_projection.weight"), m).reshape(nb, BLK, 2, 2, 128)   # B11
            baseM = L("mlp_conv.base_kernel")
            m1 = self.conv(m, baseM[0], dM[:, :, 0])                                    # B12
            gt = self.prod(L("mlp.gate_proj.weight"), m1)                               # B13
            up = self.prod(L("mlp.up_proj.weight"), m1)
            sg = self.r(silu(gt) * up)
            f = self.prod(L("mlp.down_proj.weight"), sg).reshape(nb, BLK, N)
            z = self.conv(f, baseM[1], dM[:, :, 1])                                     # B14
            if trace:
                tr[l] = dict(a=a, dA=dA, a1=a1, Q=Q, Kb=Kb, Vb=Vb, att=att, o=o, y=y, m=m, dM=dM, m1=m1, f=f, z=z,
                             rz=r + z)
        h = self.r(rms(r + z, self.w("norm.weight")))                                   # B15
        return dict(h=h, trace=tr)

    def attend(self, Q, Kb, Vb, cK, cV, p: int, lo: int) -> np.ndarray:
        """One block: Q [8, 16, 128], Kb/Vb [8, 2, 128], context cells cK/cV [Tc, 2, 128] by position. Row i reads
        positions max(lo, p + i - 2047) .. p - 1 and block rows 0..i (spec 08 4.3 B7, 4.9)."""
        j0 = max(lo, p - (WIN - 1))
        Kc, Vc = cK[j0:p], cV[j0:p]                                    # [T, 2, 128]
        T = Kc.shape[0]
        keys = np.concatenate([Kc, Kb], axis=0)                       # [T + 8, 2, 128]
        vals = np.concatenate([Vc, Vb], axis=0)
        Qg = Q.reshape(BLK, KVH, H // KVH, D)                         # head h -> KV head h // 8
        s = np.einsum("igqd,tgd->igqt", Qg, keys) / np.sqrt(128.0)
        jpos = np.concatenate([np.arange(j0, p), p + np.arange(BLK)])
        ipos = p + np.arange(BLK)
        ok = (jpos[None, :] <= ipos[:, None]) & (jpos[None, :] >= np.maximum(lo, ipos - (WIN - 1))[:, None])
        s = np.where(ok[:, None, None, :], s, -np.inf)
        s = s - s.max(axis=-1, keepdims=True)
        w = np.exp(s)
        w /= w.sum(axis=-1, keepdims=True)
        out = np.einsum("igqt,tgd->igqd", w, vals)
        del T
        return out.reshape(BLK, H, D)

    # ---- candidates (spec 08 4.4): h rows 1..7 -> top-16 ids and values per row, (value desc, id asc)
    def candidates(self, h: np.ndarray, chunk: int = 16384) -> tuple[np.ndarray, np.ndarray]:
        rows = np.asarray(self.rx(h[:, 1:, :].reshape(-1, N)), f64)
        W = self.ckm.raw("lm_head.weight")
        nr = rows.shape[0]
        best_v = np.full((nr, 0), -np.inf)
        best_i = np.zeros((nr, 0), np.int64)
        hT = rows.T.copy()
        for v0 in range(0, V, chunk):
            Lg = self.r(fr.bf16_to_f64(W[v0:v0 + chunk]) @ hT).T                       # [nr, chunk]
            kk = 24
            part = np.argpartition(-Lg, kk, axis=1)[:, :kk]
            pv = np.take_along_axis(Lg, part, 1)
            # every value outside `part` is <= min(pv); if that equals the 16th largest, an equal value with a
            # lower id may be outside: redo such rows in full
            spv = np.sort(pv, axis=1)
            bad = np.where(spv[:, kk - C] <= spv[:, 0])[0]
            cv = np.concatenate([best_v, pv], 1)
            ci = np.concatenate([best_i, part + v0], 1)
            for rr in bad:
                allv = np.concatenate([best_v[rr], Lg[rr]])
                alli = np.concatenate([best_i[rr], np.arange(v0, v0 + Lg.shape[1])])
                o = np.lexsort((alli, -allv))[:C]
                cv[rr, :C], ci[rr, :C] = allv[o], alli[o]
                cv[rr, C:], ci[rr, C:] = -np.inf, np.iinfo(np.int64).max
            o = np.lexsort((ci, -cv), axis=1)[:, :C]
            best_v = np.take_along_axis(cv, o, 1)
            best_i = np.take_along_axis(ci, o, 1)
        nb = h.shape[0]
        return best_i.reshape(nb, 7, C), best_v.reshape(nb, 7, C)

    # ---- selector (spec 08 4.5) and greedy walk (4.6)
    def select(self, h: np.ndarray, anchors, cand: np.ndarray, un: np.ndarray) -> dict:
        nb = h.shape[0]
        g = self.prod(self.w("candidate_selector.hidden_projection.weight"),
                      h[:, 1:, :].reshape(-1, N)).reshape(nb, 7, RANK)                  # S3
        A = self.ck.raw("candidate_selector.predecessor_codebook")
        Bc = self.ck.raw("candidate_selector.successor_codebook")
        anchors = np.asarray(anchors, np.int64)
        score = np.empty((nb, 7, C, C))
        for e in range(7):                                                              # S4, S5 (full lattice)
            pred = np.repeat(anchors[:, None], C, 1) if e == 0 else cand[:, e - 1]      # [nb, 16]
            Ap = fr.bf16_to_f64(A[pred])                                                # [nb, 16 pp, 256]
            Bs = fr.bf16_to_f64(Bc[cand[:, e]])                                         # [nb, 16 c, 256]
            t = self.r(Ap * g[:, e][:, None, :])
            bil = self.r(np.einsum("bpr,bcr->bpc", t, Bs))
            score[:, e] = self.r(un[:, e][:, None, :] + bil)
        drafts = np.empty((nb, 7), np.int64)
        idx = np.empty((nb, 7), np.int64)
        q = np.empty((nb, 7))
        path = np.empty((nb, 7, C))
        for b in range(nb):
            prev = 0
            for e in range(7):
                row = score[b, e, prev]
                c = int(np.argmax(row))                                                 # first of equal values
                ex = np.exp(row - row.max())
                q[b, e] = ex[c] / ex.sum()
                path[b, e] = row
                drafts[b, e], idx[b, e], prev = cand[b, e, c], c, c
        return dict(g=g, score=score, path=path, drafts=drafts, idx=idx, q=self.r(q))

    def draft(self, anchors, ps, ctxK, ctxV, lo=None, trace=False) -> dict:
        res = self.block(anchors, ps, ctxK, ctxV, lo, trace)
        cand, un = self.candidates(res["h"])
        res.update(cand=cand, un=un, **self.select(res["h"], anchors, cand, un))
        return res


# --------------------------------------------------------------------------------------------- spec 08 4.11

def made_up_taps(ckm: fr.Checkpoint) -> np.ndarray:
    """tau[k] = E[1000 + 100 k + t] for t = 0, 1, 2 (spec 08 4.11)."""
    E = ckm.raw(fr.P + "embed_tokens.weight")
    return np.stack([[fr.bf16_to_f64(E[1000 + 100 * k + t]) for k in range(5)] for t in range(3)])


def selftest() -> int:
    t0 = time.perf_counter()
    dr = Drafter("exact")
    c = fr.Checker()
    cm = dr.commit(made_up_taps(dr.ckm), np.arange(3))
    res = dr.draft([9419], [3], cm["K"], cm["V"], trace=True)
    t0l = res["trace"][0]
    tr = res["trace"]
    c.near("c of position 0", cm["c"][0, :4], [0.351231, -0.242657, -0.86387, 0.328291], 1e-5)
    c.near("layer 0 K(2)[g=1]", cm["K"][0, 2, 1, :4], [0.5687, -0.400882, -0.618036, 2.44301], 1e-5)
    c.near("layer 0 V(2)[g=1]", cm["V"][0, 2, 1, :4], [2.97785, -2.85191, -9.2875, -6.88488], 1e-5)
    c.near("layer 0 a[1]", t0l["a"][0, 1, :4], [-0.0126356, 0.0467095, -0.0558643, -0.120642], 1e-5)
    c.near("layer 0 dA[1][0][1][0:4]", t0l["dA"][0, 1, 0, 1, :4], [5.14764, -5.29848, -7.61884, -5.8957], 1e-5)
    c.near("layer 0 a'[1]", t0l["a1"][0, 1, :4], [1.18495, -0.158766, 0.74788, 0.199206], 1e-5)
    c.near("layer 0 Q[1][h=0]", t0l["Q"][0, 1, 0, :4], [-0.227673, -1.2197, -0.844819, -0.442022], 1e-5)
    c.near("layer 0 Kb[1][g=0][64:68]", t0l["Kb"][0, 1, 0, 64:68], [0.856833, 0.380657, 0.301069, 0.776771], 1e-5)
    c.near("layer 0 att[1][h=0]", t0l["att"][0, 1, 0, :4], [-2.77343, 1.73009, 2.82625, -3.35683], 1e-5)
    c.near("layer 0 o[1]", t0l["o"][0, 1, :4], [-38.5411, -14.6817, -8.77786, 2.05803], 1e-5)
    c.near("layer 0 y[1]", t0l["y"][0, 1, :4], [-39.6078, -14.6125, -8.70729, 1.79633], 1e-5)
    c.near("layer 0 m[1]", t0l["m"][0, 1, :4], [-0.504897, -0.193712, -0.106592, 0.0208606], 1e-5)
    c.near("layer 0 f[1]", t0l["f"][0, 1, :4], [-406.632, 0.112897, -1830.41, -109.598], 1e-5, 1e-3)
    c.near("layer 0 z[1]", t0l["z"][0, 1, :4], [1989.77, 1988.55, -4165.24, 587.72], 1e-5)
    c.near("layer 0 z[0]", t0l["z"][0, 0, :4], [-1204.59, -577.171, 440.237, -358.507], 1e-5)
    want_rz = [[-24.2268, 50.8386, -46.3269, 51.9915], [-2954.98, -4861.2, -1749.65, 14831],
               [-2199.85, -3704.74, -1813.33, 14293.6], [-5790.46, -4618.51, -1450.69, 7090.76],
               [-5024.81, -6515.7, 491.781, 6183.86]]
    # Row 7 after layer 4 and h[7] are the most sensitive values: 4.11 was made with numpy's float32 pow for theta,
    # which differs from the correctly rounded theta used here by 1 ulp in 18 of 64 entries; that alone moves them
    # by 2e-5 (with numpy's table they match to the printed digits). Hence 5e-5 there.
    for l in range(5):
        c.near(f"(r + z)[7] after layer {l}", tr[l]["rz"][0, 7, :4], want_rz[l], 1e-5 if l < 4 else 5e-5)
    c.near("h[1]", res["h"][0, 1, :4], [0.908501, 0.681539, -3.93629, -0.173205], 1e-5)
    c.near("h[7]", res["h"][0, 7, :4], [-0.810811, -0.917164, 0.145202, 1.22607], 5e-5)
    c.near("g[0]", res["g"][0, 0, :4], [-5.45861, -0.857984, 5.54493, -3.99622], 1e-5)
    c.same("cand[0]", res["cand"][0, 0].tolist(),
           [220, 198, 12, 318, 11, 264, 13, 369, 351, 286, 357, 271, 28, 1317, 1500, 874])
    c.near("un[0][0:8]", res["un"][0, 0, :8],
           [5.84217, 5.13154, 4.55528, 4.31935, 4.30254, 4.18687, 4.07789, 3.82299], 1e-5)
    c.near("score[0][0][0:8]", res["score"][0, 0, 0, :8],
           [6.22494, 5.76991, 4.73726, 5.22877, 6.54458, 5.4063, 5.44202, 5.58288], 1e-5)
    c.same("cand[1][0:4]", res["cand"][0, 1, :4].tolist(), [51753, 143165, 53206, 187668])
    c.near("un[1][0:4]", res["un"][0, 1, :4], [6.90804, 6.80988, 6.79375, 6.72477], 1e-5)
    c.near("score[1][0][0:4]", res["score"][0, 1, 0, :4], [5.63398, 5.427, 6.50338, 6.01167], 1e-5)
    c.near("score[1][1][0:4]", res["score"][0, 1, 1, :4], [4.89754, 3.73792, 8.76165, 5.57484], 1e-5)
    walk = list(zip(res["idx"][0].tolist(), res["drafts"][0].tolist()))
    c.same("greedy walk", walk, [(4, 11), (14, 48823), (2, 14), (1, 1076), (3, 95173), (1, 112619), (1, 55083)])
    # the block cut to fewer rows gives the same rows (4.9) and two anchors batched equal each alone
    two = dr.block([9419, 9419], [3, 3], cm["K"], cm["V"])
    c.same("batched blocks equal", np.array_equal(two["h"][0], res["h"][0]) and np.array_equal(two["h"][1], res["h"][0]),
           True)
    # engine mode on the same case: how far its rounding moves h here (made-up context amplifies it, spec 4.10)
    de = Drafter("engine", dr.ckm)
    cme = de.commit(made_up_taps(de.ckm), np.arange(3))
    he = de.block([9419], [3], cme["K"], cme["V"])["h"][0]
    rel = np.sqrt(((he - res["h"][0]) ** 2).mean(1) / (res["h"][0] ** 2).mean(1))
    print(f"  info: engine-mode h against exact, rel. RMS per row: {np.round(rel, 4).tolist()}")
    print(f"selftest: {c.n - c.bad}/{c.n} checks passed, {time.perf_counter() - t0:.1f} s")
    return 0 if c.bad == 0 else 1


# --------------------------------------------------------------------------------------------- taps of golden cases

class TapModel(fr.Model):
    """forward_ref's model, keeping the `mixed` rows of the attention read of layers 20, 24, 28, 32, 36."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.taps: dict[int, np.ndarray] = {}
        self.tapmods = {f"{fr.P}layers.{L}.attn_hyper_connection": i for i, L in enumerate(TAP_LAYERS)}

    def hc_read(self, R, mod, inject=True, tr=None):
        mixed, w = super().hc_read(R, mod, inject, tr)
        if mod in self.tapmods:
            self.taps[self.tapmods[mod]] = np.asarray(mixed, f32).copy()
        return mixed, w


def cache_file(case: str) -> Path:
    return CACHE / (case.replace("/", "_") + ".npz")


def cmd_taps(cases: list[str]) -> int:
    CACHE.mkdir(parents=True, exist_ok=True)
    m = TapModel()
    seqs, lpos, meta = [], [], []
    for nm in cases:
        d = json.loads((GOLDEN / f"{nm}.json").read_text(encoding="utf-8"))
        pids, oids = d["prompt"]["token_ids"], d["output"]["token_ids"]
        seqs.append(pids + oids[:-1])
        lpos.append([len(pids) - 1 + s for s in range(len(oids))])
        meta.append((nm, pids, oids))
    res = m.forward(seqs, logits_at=lpos)
    st = k = 0
    for (nm, pids, oids), sq, lp in zip(meta, seqs, lpos):
        T = len(sq)
        taps = np.stack([m.taps[i][st:st + T] for i in range(5)], axis=1)               # [T, 5, 2048]
        lg = res["logits"][k:k + len(lp)]
        top = np.argmax(lg, 1).astype(np.int32)                                         # target's choice after pos
        np.savez(cache_file(nm), ids=np.asarray(pids + oids, np.int32), n_prompt=len(pids), taps=taps, top=top)
        agree = int(np.sum(top == np.asarray(oids)))
        print(f"{nm}: {T} positions, taps saved to {cache_file(nm)}; target's first choice = recorded token at "
              f"{agree}/{len(oids)} reply steps")
        st += T
        k += len(lp)
    print(f"{res['seconds']:.0f} s for {res['rows']} rows")
    return 0


def load_case(case: str) -> dict:
    z = np.load(cache_file(case))
    return dict(ids=z["ids"].astype(np.int64), n=int(z["n_prompt"]), taps=z["taps"], top=z["top"].astype(np.int64))


# --------------------------------------------------------------------------------------------- acceptance

def cmd_accept(cases: list[str], mode: str) -> int:
    dr = Drafter(mode)
    for nm in cases:
        t0 = time.perf_counter()
        cs = load_case(nm)
        ids, n, taps, top = cs["ids"], cs["n"], cs["taps"], cs["top"]
        L = len(ids) - n                                     # reply tokens; taps exist for positions < n + L - 1
        T = taps.shape[0]
        cm = dr.commit(taps, np.arange(T))
        ps = np.arange(n, n + L - 1)                         # anchor = ids[p], context < p, targets ids[p+1..]
        res = dr.draft(ids[ps], ps, cm["K"], cm["V"])
        dft = res["drafts"]
        full = [i for i, p in enumerate(ps) if p + 7 < len(ids)]
        kept = []
        slot_ok = np.zeros(7)
        for i in full:
            p = ps[i]
            eq = dft[i] == ids[p + 1:p + 8]
            slot_ok += eq
            kept.append(int(np.argmin(eq)) if not eq.all() else 7)
        # the loop of spec 08 4.7 along the recorded reply (greedy path = recorded tokens)
        rounds, p = [], n
        while p - n < len(ps):
            i = p - n
            avail = len(ids) - 1 - p
            eq = dft[i][:min(7, avail)] == ids[p + 1:p + 1 + min(7, avail)]
            m = int(np.argmin(eq)) if not eq.all() else len(eq)
            rounds.append(m + 1)
            p += m + 1
        # against the target's own first choice: top[p - n + 1] is the target's argmax after position p (given the
        # recorded prefix); a kept draft that differs from the recorded token ends the count there (the recorded
        # prefix no longer is the target's path)
        kept_t = []
        for i in full:
            p, k = ps[i], 0
            for e in range(7):
                if dft[i][e] != top[p + e - n + 1]:
                    break
                k += 1
                if top[p + e - n + 1] != ids[p + e + 1]:
                    break
            kept_t.append(k)
        agree = float(np.mean(top == ids[n:]))
        ql = res["q"][full]
        print(f"{nm} ({mode}): prompt {n}, reply {L} tokens; target first choice = recorded at {agree:.3f}; "
              f"blocks with 7 targets {len(full)}: drafts kept per block {np.mean(kept):.2f} of 7; "
              f"slot 0..6 equal: {' '.join(f'{v:.2f}' for v in slot_ok / len(full))}; "
              f"loop: {len(rounds)} rounds, AL (tokens per round) {np.mean(rounds):.2f}; "
              f"kept per block against the target's own choice {np.mean(kept_t):.2f}; "
              f"mean q of slot 0 {ql[:, 0].mean():.2f}; {time.perf_counter() - t0:.0f} s")
    return 0


# --------------------------------------------------------------------------------------------- GPU fixture

def write_fixture(path: Path, arrays: dict) -> None:
    """The named-array format of tests/kern/fixture.py (FP4FIX01)."""
    codes = {np.dtype(f32): 0, np.dtype(f64): 1, np.dtype(np.int32): 2, np.dtype(np.uint8): 3,
             np.dtype(np.uint16): 4, np.dtype(np.uint64): 5}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"FP4FIX01")
        for name, a in arrays.items():
            a = np.ascontiguousarray(a)
            nb = name.encode()
            f.write(struct.pack("<I", len(nb)) + nb + struct.pack("<II", codes[a.dtype], a.ndim))
            f.write(struct.pack(f"<{a.ndim}Q", *a.shape))
            f.write(a.tobytes())
    print(f"wrote {path} ({path.stat().st_size} bytes, {len(arrays)} arrays)")


def bits16(x) -> np.ndarray:
    return np.asarray(x, f64).astype(f32).view(np.uint32).__rshift__(16).astype(np.uint16)


def cmd_fixture() -> int:
    """Engine-mode cases for kern_draft_tests:
      real   : chat/03_code_python, all 158 positions committed; blocks at p = 63 (first reply token), 64, 100, 157
      wrap   : the same taps cycled over positions 0..2299 (ring of 2064 cells wraps); blocks at p = 2300 with lo 0
               and with lo 2200
      s411   : spec 08 4.11's made-up context (3 positions), anchor 9419 at p = 3."""
    t0 = time.perf_counter()
    dr = Drafter("engine")
    cs = load_case("chat/03_code_python")
    ids, taps = cs["ids"], cs["taps"]
    T = taps.shape[0]
    out: dict[str, np.ndarray] = {"taps": taps.reshape(T, 5 * N).astype(f32), "ids": ids.astype(np.int32),
                                  "theta": THETA.copy()}
    cm = dr.commit(taps, np.arange(T))
    out["c"] = cm["c"].astype(f32)
    out["K"] = bits16(cm["K"].transpose(1, 0, 2, 3))                  # [T, 5, 2, 128] bf16 bits
    out["V"] = bits16(cm["V"].transpose(1, 0, 2, 3))

    def put(prefix: str, res: dict, anchors, ps, los, trace_l0: bool):
        out[prefix + "_anchor"] = np.asarray(anchors, np.int32)
        out[prefix + "_pos"] = np.asarray(ps, np.int32)
        out[prefix + "_lo"] = np.asarray(los, np.int32)
        out[prefix + "_h"] = res["h"].astype(f32)
        out[prefix + "_cand"] = res["cand"].astype(np.int32)
        out[prefix + "_un"] = res["un"].astype(f32)
        out[prefix + "_g"] = res["g"].astype(f32)
        out[prefix + "_path"] = res["path"].astype(f32)
        out[prefix + "_drafts"] = res["drafts"].astype(np.int32)
        out[prefix + "_q"] = res["q"].astype(f32)
        if trace_l0:
            t = res["trace"][0]
            for k in ("a1", "Q", "att", "o", "m", "f"):
                out[f"{prefix}_l0_{k}"] = t[k].astype(f32)
            out[prefix + "_l4_rz"] = res["trace"][4]["rz"].astype(f32)

    ps = [63, 64, 100, 157]
    res = dr.draft(ids[ps], ps, cm["K"], cm["V"], trace=True)
    put("real", res, ids[ps], ps, [0] * 4, True)
    print(f"  real: drafts {res['drafts'].tolist()}, targets {[ids[p + 1:p + 8].tolist() for p in ps]}")

    TW = 2300
    tw = taps[np.arange(TW) % T]
    cw = dr.commit(tw, np.arange(TW))
    anchors = [int(ids[(TW) % T])] * 2
    res = dr.draft(anchors, [TW, TW], cw["K"], cw["V"], lo=[0, 2200])
    put("wrap", res, anchors, [TW, TW], [0, 2200], False)
    print(f"  wrap: drafts {res['drafts'].tolist()}")

    mt = made_up_taps(dr.ckm)
    c3 = dr.commit(mt, np.arange(3))
    out["s411_taps"] = mt.reshape(3, 5 * N).astype(f32)
    res = dr.draft([9419], [3], c3["K"], c3["V"])
    put("s411", res, [9419], [3], [0], False)
    print(f"  s411: drafts {res['drafts'].tolist()}")
    write_fixture(FIXTURE, out)
    print(f"{time.perf_counter() - t0:.0f} s")
    return 0


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    cmd, args = argv[0], argv[1:]
    if cmd == "selftest":
        return selftest()
    if cmd == "taps":
        return cmd_taps(args or DEFAULT_CASES)
    if cmd == "accept":
        mode = "engine" if "--engine" in args else "exact"
        return cmd_accept([a for a in args if not a.startswith("--")] or DEFAULT_CASES, mode)
    if cmd == "fixture":
        return cmd_fixture()
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
