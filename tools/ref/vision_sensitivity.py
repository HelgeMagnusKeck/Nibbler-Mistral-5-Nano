"""Scratch: how far do the logits after an image move when positions or PLE ids are done wrong?

Uses tools/ref/forward_ref.py (our own numpy reference) with two overrides: image rows get stand-in features
(embedding rows of a text) and attention gets 3-axis positions (interleaved M-RoPE, axis of frequency i = i % 3).
Variants, all with the same stand-in features:
  A  reference form: pad ids, 3-axis positions (get_rope_index)
  B  pad ids, 1D positions = cell index everywhere (M-RoPE ignored)
  C  pad ids, 3-axis image rows, text after the image at its cell index (rope_delta forgotten)
  D  stand-in text ids at the image cells (PLE and n-gram see text, not the pad), 3-axis positions
"""
from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("forward_ref", REPO / "tools" / "ref" / "forward_ref.py")
fr = importlib.util.module_from_spec(spec)
sys.modules["forward_ref"] = fr
spec.loader.exec_module(fr)
f32, f64 = np.float32, np.float64

IM_START, IM_END, VS, VE, IMG = 248045, 248046, 248053, 248054, 248056
GH, GW = 4, 16


class VModel(fr.Model):
    pos3 = None        # [n, 3] for all rows of all sequences
    feats = None       # {row: [2048] f32}

    @staticmethod
    def rope(pos):
        pos = np.asarray(pos)
        if pos.ndim == 1:
            pos = np.repeat(pos[:, None], 3, axis=1)
        inv = 10000000.0 ** (-np.arange(32, dtype=f64) / 32.0)
        sel = pos[:, np.arange(32) % 3].astype(f64)          # frequency i uses axis i % 3
        th = sel * inv[None, :]
        return fr.r32(np.cos(th)), fr.r32(np.sin(th))

    def embed(self, ids):
        R = super().embed(ids)
        for r, v in self.feats.items():
            R[r] = v[None, :]
        return R

    def attn(self, x, pos, seqs, L, *a, **k):
        return super().attn(x, self.pos3, seqs, L, *a, **k)


def main() -> int:
    tok = fr.tokenizer()
    m = VModel()
    E = m.ck.raw(fr.P + "embed_tokens.weight")
    head = [IM_START] + tok.encode("user\n") + [VS]
    tail = [VE] + tok.encode("What is shown in the picture? Answer in one word.") + [IM_END] \
        + tok.encode("\n") + [IM_START] + tok.encode("assistant\n")
    stand = tok.encode("A red apple lies on a wooden kitchen table next to a glass of water, a knife and a "
                       "folded napkin, in warm morning light from a window on the left side of the room.")
    stand = (stand * 8)[:GH * GW]
    nimg = GH * GW
    a = len(head)                        # first image cell
    n = a + nimg + len(tail)
    cells = np.arange(n)
    delta = max(GH, GW) - nimg
    p3 = np.repeat(cells[:, None], 3, axis=1)
    j = np.arange(nimg)
    p3[a:a + nimg] = np.stack([np.full(nimg, a), a + j // GW, a + j % GW], axis=1)
    p3[a + nimg:] += delta
    pC = p3.copy()
    pC[a + nimg:] = cells[a + nimg:, None]
    p1 = np.repeat(cells[:, None], 3, axis=1)

    ids_pad = head + [IMG] * nimg + tail
    ids_txt = head + stand + tail
    variants = [("A", ids_pad, p3), ("B", ids_pad, p1), ("C", ids_pad, pC), ("D", ids_txt, p3)]
    feat = fr.r32(fr.bf16_to_f64(E[np.asarray(stand, np.int64)]))
    m.feats, pos = {}, []
    for k, (_, ids, p) in enumerate(variants):
        for i in range(nimg):
            m.feats[k * n + a + i] = feat[i]
        pos.append(p)
    m.pos3 = np.concatenate(pos)
    last = list(range(a + nimg + 1, n))          # every text row after vision_end
    t0 = time.perf_counter()
    res = m.forward([v[1] for v in variants], logits_at=[last] * len(variants))
    print(f"{n} rows per sequence, image {GH}x{GW} at cells {a}..{a + nimg - 1}, delta {delta}, "
          f"{time.perf_counter() - t0:.0f} s")
    L = res["logits"].reshape(len(variants), len(last), -1)
    lp = fr.log_softmax(L.reshape(-1, L.shape[-1])).reshape(L.shape)
    pA = np.exp(lp[0])
    top = L.argmax(-1)
    print("top-1 of A at the rows after the image:", [tok.decode([int(t)]) for t in top[0]])
    print("A last row top-5:", [(tok.decode([int(t)]), round(float(lp[0, -1, t]), 3))
                                for t in np.argsort(-L[0, -1])[:5]])
    for k, (name, _, _) in enumerate(variants[1:], 1):
        kl = (pA * (lp[0] - lp[k])).sum(-1)
        dl = np.abs(L[k].astype(f64) - L[0].astype(f64)).max(-1)
        agree = (top[k] == top[0]).mean()
        print(f"{name} vs A: KL max {kl.max():.4f} mean {kl.mean():.4f}; max |dlogit| {dl.max():.3f} "
              f"(last row {dl[-1]:.3f}); top-1 agrees on {agree * 100:.0f} % of {len(last)} rows; "
              f"last-row top-1 {tok.decode([int(top[k, -1])])!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
