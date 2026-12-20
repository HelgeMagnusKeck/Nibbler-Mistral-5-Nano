# qsa_prune.py - would block-level upper bounds let the QSA selection skip most groups at deep positions? Reads the
# dump of NIBBLER_DUMP_QSA (Core::qsa_dump: index queries of every 64th position, group keys of the slot, attention
# layers 0, 4, 8) and reports, per layer, depth, block size and bound, how many blocks and groups survive the cut.
#
#   python -I tools/qsa_prune.py <dump dir> [--rows N] [--depths 250000,500000,750000,1000000] [--blocks 16,64,256,1024]
#
# Score of group g for a row: s_g = sum_h ReLU(iq_h . KG[g]) over the 4 index heads; the row selects the top 512 of
# its complete groups (g < pos / 4). L = the 512th largest s. A block of B consecutive groups must be scored when its
# upper bound UB >= L. Bounds: oracle (the block's largest exact s: the best any bound can do), box (per-dimension
# min / max of the block's keys), ball (center = mean, radius = largest distance), boxball (per head the smaller of
# the two), and two-level (box at B1 = 1024, then box at B2 = 64 inside the survivors). "L est" variants: the row does
# not know L before scoring; it scores the blocks of highest UB until they hold 4 x 512 groups, takes the 512th score
# among those (L' <= L) and keeps every block with UB >= L'.
import argparse
import os
import sys

import numpy as np

BUDGET = 512


def load(path):
    with open(path, "rb") as f:
        hdr = np.frombuffer(f.read(16), dtype=np.int32)
        data = np.frombuffer(f.read(), dtype=np.float32)
    return hdr, data


class Blocks:
    """Summaries of the blocks of B groups over all group keys (blocks start at group 0, as they would be stored)."""

    def __init__(self, kg, B):
        n = kg.shape[0] // B
        k = kg[: n * B].reshape(n, B, 128)
        self.B, self.n = B, n
        self.lo = k.min(axis=1)
        self.hi = k.max(axis=1)
        self.c = k.mean(axis=1, dtype=np.float64).astype(np.float32)
        self.r = np.sqrt(((k - self.c[:, None, :]) ** 2).sum(axis=2, dtype=np.float64).max(axis=1)).astype(np.float32)

    def pca(self, kg, k):
        """Per block: the top-k principal directions U of (keys - c), the coefficient ranges and the residual radius."""
        if getattr(self, "pk", None) == k:
            return
        n, B = self.n, self.B
        X = kg[: n * B].reshape(n, B, 128) - self.c[:, None, :]
        U = np.empty((n, k, 128), np.float32)
        step = max(1, 2_000_000 // (B * 128))
        for i in range(0, n, step):
            _, _, vt = np.linalg.svd(X[i : i + step], full_matrices=False)
            U[i : i + step] = vt[:, :k, :]
        a = np.einsum("nbd,nkd->nbk", X, U)                                  # coefficients [n][B][k]
        res = X - np.einsum("nbk,nkd->nbd", a, U)
        self.pU, self.plo, self.phi = U, a.min(axis=1), a.max(axis=1)
        self.pr = np.sqrt((res.astype(np.float64) ** 2).sum(axis=2).max(axis=1)).astype(np.float32)
        self.pk = k

    def ub_pca(self, iq, nb):
        """q.k = q.c + sum_j (q.u_j) a_j + q_perp.e with |e| <= r: per head the largest value over the block."""
        qu = np.einsum("nkd,hd->nhk", self.pU[:nb], iq)                       # [nb][4][k]
        lin = np.maximum(qu * self.plo[:nb, None, :], qu * self.phi[:nb, None, :]).sum(axis=2)
        qperp2 = np.maximum((iq * iq).sum(axis=1)[None, :] - (qu * qu).sum(axis=2), 0)
        return self.c[:nb] @ iq.T + lin + np.sqrt(qperp2) * self.pr[:nb, None]

    def ub_heads(self, iq, nb, kind):
        """[nb][4] per-head upper bounds of iq_h . k over each of the first nb blocks."""
        if kind.startswith("pca"):
            return self.ub_pca(iq, nb)
        qp, qn = np.maximum(iq, 0).T, np.minimum(iq, 0).T   # [128][4]
        box = self.hi[:nb] @ qp + self.lo[:nb] @ qn
        if kind == "box":
            return box
        ball = self.c[:nb] @ iq.T + self.r[:nb, None] * np.linalg.norm(iq, axis=1)[None, :]
        if kind == "ball":
            return ball
        return np.minimum(box, ball)


def ub(blocks, iq, nb, kind):
    return np.maximum(blocks.ub_heads(iq, nb, kind), 0).sum(axis=1)


def survive_est(u, s_blocks, B, L):
    """L estimated from the blocks of highest UB holding 4 x budget groups; blocks with UB >= L' survive."""
    order = np.argsort(-u, kind="stable")
    need = max(1, (4 * BUDGET + B - 1) // B)
    top = order[:need]
    sc = s_blocks[top].ravel()
    Lp = np.partition(sc, sc.size - BUDGET)[sc.size - BUDGET] if sc.size >= BUDGET else -np.inf
    return u >= min(Lp, L), Lp


def analyse_row(kg, iq, pos, blocks):
    G = pos // 4
    s = np.maximum(kg[:G] @ iq.T, 0).sum(axis=1)   # [G]
    L = np.partition(s, G - BUDGET)[G - BUDGET]
    out = {("dist", "s"): (np.median(s) / L, np.mean(s >= 0.8 * L), np.mean(s == 0), 0.0)}
    for B, bl in blocks.items():
        nb = min(G // B, bl.n)   # complete blocks; the open block's groups (G - nb B) are always scored
        tail = G - nb * B
        sb = s[: nb * B].reshape(nb, B)
        smax = sb.max(axis=1)
        res = {}
        res["oracle"] = (smax >= L, np.median(smax) / L)
        kinds = ["box", "ball", "boxball"] + (["pca"] if getattr(bl, "pk", None) else [])
        for kind in kinds:
            u = ub(bl, iq, nb, kind)
            assert np.all(u >= smax * (1 - 1e-4) - 1e-3), f"bound {kind} below the exact maximum"
            res[kind] = (u >= L, np.median(u) / L)
            if kind == "box" or kind == "pca":
                res[kind + " L est"] = (survive_est(u, sb, B, L)[0], np.median(u) / L)
        for k, (m, ratio) in res.items():
            nsurv = int(m.sum())
            out[(B, k)] = (nsurv / max(nb, 1), (nsurv * B + tail) / G, nb, ratio)
    # two-level: box at 1024, then box at 64 inside the survivors (64 divides 1024: aligned)
    if 1024 in blocks and 64 in blocks:
        b1, b2 = blocks[1024], blocks[64]
        nb1 = min(G // 1024, b1.n)
        m1 = ub(b1, iq, nb1, "box") >= L
        nb2 = min(G // 64, b2.n)
        u2 = ub(b2, iq, nb2, "box")
        inside = np.zeros(nb2, bool)
        inside[: nb1 * 16] = np.repeat(m1, 16)
        inside[nb1 * 16 :] = True   # sub-blocks of the open 1024-block: no level-1 summary
        m2 = inside & (u2 >= L)
        tail = G - nb2 * 64
        evals = nb1 + int(inside.sum())   # summaries evaluated
        out[("2lvl", "box")] = (int(m2.sum()) / max(nb2, 1), (int(m2.sum()) * 64 + tail) / G, evals, 0.0)
    return out, L, G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--rows", type=int, default=12, help="rows per depth")
    ap.add_argument("--depths", default="250000,500000,750000,1000000")
    ap.add_argument("--blocks", default="16,64,256,1024")
    ap.add_argument("--layers", default="0,4,8")
    ap.add_argument("--pca", type=int, default=0, help="also the PCA bound with this many directions per block")
    ap.add_argument("--pca-blocks", default="64,256,1024", help="block sizes the PCA bound is computed for")
    a = ap.parse_args()
    Bs = [int(x) for x in a.blocks.split(",")]
    depths = [int(x) for x in a.depths.split(",")]
    kinds = ["oracle", "box", "ball", "boxball", "box L est"] + (["pca", "pca L est"] if a.pca else [])
    summary = []
    for layer in [int(x) for x in a.layers.split(",")]:
        hk, kg = load(os.path.join(a.dir, f"kg_a{layer}.f32"))
        G_all, pos_end = int(hk[0]), int(hk[2])
        kg = kg.reshape(G_all, 128)
        hq, iq = load(os.path.join(a.dir, f"iq_a{layer}.f32"))
        stride, nrows = int(hq[0]), int(hq[1])
        iq = iq.reshape(nrows, 4, 128)
        blocks = {B: Blocks(kg, B) for B in Bs}
        if a.pca:
            for B in [int(x) for x in a.pca_blocks.split(",")]:
                if B in blocks:
                    blocks[B].pca(kg, a.pca)
        print(f"\nlayer a{layer}: {G_all} groups (position {pos_end}), |KG| mean {np.linalg.norm(kg, axis=1).mean():.2f}")
        for D in depths:
            if D > pos_end:
                continue
            # rows at positions <= D, multiples of 64, nonzero queries, spread over the last 32,768 positions
            cand = [i for i in range(min(nrows - 1, D // stride), max(0, (D - 32768) // stride), -1)
                    if i * stride >= 2052 and i * stride <= pos_end and np.any(iq[i])]
            pick = cand[:: max(1, len(cand) // a.rows)][: a.rows]
            acc = {}
            Ls = []
            for i in pick:
                r, L, G = analyse_row(kg, iq[i], i * stride, blocks)
                Ls.append(L)
                for k, v in r.items():
                    acc.setdefault(k, []).append(v)
            dv = np.array(acc[("dist", "s")])
            print(f"  depth ~{D}: {len(pick)} rows (positions {pick[-1] * stride}..{pick[0] * stride}), "
                  f"groups {pick[0] * stride // 4}, L median {np.median(Ls):.3f}; median s / L {dv[:, 0].mean():.3f}, "
                  f"groups with s >= 0.8 L {100 * dv[:, 1].mean():.2f} %, s = 0 {100 * dv[:, 2].mean():.2f} %")
            print(f"    {'B':>7} {'bound':>10} {'blocks %':>9} {'groups %':>9} {'groups max %':>12} {'groups/row':>10}"
                  f" {'UB/L med':>8}")
            for B in Bs:
                for k in kinds:
                    if (B, k) not in acc:
                        continue
                    v = np.array(acc[(B, k)])
                    G = pick[0] * stride // 4
                    print(f"    {B:>7} {k:>10} {100 * v[:, 0].mean():9.3f} {100 * v[:, 1].mean():9.3f} "
                          f"{100 * v[:, 1].max():12.3f} {v[:, 1].mean() * G:10.0f} {np.median(v[:, 3]):8.2f}")
                    summary.append((layer, D, B, k, v[:, 0].mean(), v[:, 1].mean(), v[:, 1].max(), v[:, 2].mean()))
            if ("2lvl", "box") in acc:
                v = np.array(acc[("2lvl", "box")])
                G = pick[0] * stride // 4
                print(f"    {'1024>64':>7} {'box 2lvl':>10} {100 * v[:, 0].mean():9.3f} {100 * v[:, 1].mean():9.3f} "
                      f"{100 * v[:, 1].max():12.3f} {v[:, 1].mean() * G:10.0f}   summaries evaluated {v[:, 2].mean():.0f}")
                summary.append((layer, D, "1024>64", "box 2lvl", v[:, 0].mean(), v[:, 1].mean(), v[:, 1].max(), v[:, 2].mean()))
            sys.stdout.flush()


if __name__ == "__main__":
    main()
