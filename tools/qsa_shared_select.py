# qsa_shared_select.py - offline study: how much does ONE QSA selection shared by a block of prompt rows (another
# engine's idea: per group the max of the block's scores, then one top-512) change what each row attends, against the
# row's own top-512? Reads the dump of NIBBLER_DUMP_QSA (Core::qsa_dump; tools/qsa_prune.py). Results:
# docs/research/qsa-shared-select.md.
#
#   python -I tools/qsa_shared_select.py <dump dir> [--layers 0,4,8] [--depths 32768,131072,524288,1000000]
#                                         [--blocks 24] [--rules max,sum,union] [--budgets 1,1.25,1.5,2]
#
# Model (spec 03 4.8, 4.9): s_g = sum_h ReLU(iq_h . KG[g]) (unscaled; the reference divides by sqrt(128)), a row at
# position p sees cg = (p + 1) // 4 complete groups and attends its top 512 (R) plus the open group's cells. Shared form
# for a block whose first row is at p0: candidates g < p0 // 4 only (complete before the block), one set S of 512 m
# groups from the block's pooled scores, and every row attends S plus all cells from group p0 // 4 up to itself (dense
# local cells). A = S + groups p0 // 4 .. cg - 1. Pooling rules: max (per group the largest score of the block's
# rows), sum, union (each row's own top 512 m / n among the candidates, then filled or cut by the max-pooled score).
#
# The dump holds every stride-th position (header word 0; 4 for the dump this was written for). A block is taken as
# n dumped rows, k strides apart (n rows over n k stride positions), always starting at a multiple of 64, so all
# configurations reuse the 16 rows p0, p0 + stride, ..., p0 + 15 stride. A real block of B consecutive positions lies
# between "n = B / stride rows over B positions" (too few rows in the max: optimistic) and "n = B rows at spacing
# stride" (rows further apart: pessimistic); the spacing sweep at fixed n shows how much the distance matters.
#
# Per evaluated row: recall (|R & A| / 512), recall of the row's 64 best groups, miss mass (the share of R's weight
# outside A) with two proxies for attention weight: soft = exp(s / sqrt(128)) (the reference's scaled score as a
# logit), lin = s; and TV = total variation between the soft distributions restricted to R and to A (an upper bound
# of the output change relative to the largest value norm, |o_R - o_A| <= 2 TV max|v|, if soft were the attention).
# The dump has no attention queries and keys, so the real attention weights are not available.
import argparse
import os
import sys

import numpy as np

BUDGET = 512
INV_SQRT = 1.0 / np.sqrt(128.0)
OWN_K = (256, 384, 448, 480, 500)


def load(path):
    with open(path, "rb") as f:
        hdr = np.frombuffer(f.read(16), dtype=np.int32)
    data = np.memmap(path, dtype=np.float32, mode="r", offset=16)
    return hdr, data


def top_sorted(x, k):
    """Indices of the k largest of x, largest first."""
    k = min(k, x.size)
    idx = np.argpartition(-x, k - 1)[:k]
    return idx[np.argsort(-x[idx], kind="stable")]


def configs(stride):
    """(label, row offsets in strides): n rows k strides apart, within the 16 dumped rows of a block."""
    out = []
    for k in (1, 2, 4, 8):
        for n in (2, 4, 8, 16):
            if (n - 1) * k <= 15:
                out.append((f"n={n:2d} sp={k * stride:2d} span={n * k * stride:3d}", list(range(0, n * k, k))))
    return out


class Stats:
    def __init__(self):
        self.v = {}

    def add(self, key, **kw):
        d = self.v.setdefault(key, {})
        for k, x in kw.items():
            d.setdefault(k, []).append(x)

    def get(self, key, k):
        return np.array(self.v[key][k], np.float64)


def study_layer(d, a, depths, nblocks, rules, budgets, out):
    hk, kg = load(os.path.join(d, f"kg_a{a}.f32"))
    G_all, pos_end = int(hk[0]), int(hk[2])
    kg = np.array(kg).reshape(G_all, 128)
    hq, iq = load(os.path.join(d, f"iq_a{a}.f32"))
    stride, nrows = int(hq[0]), int(hq[1])
    iq = iq.reshape(nrows, 4, 128)
    if 64 % stride:
        sys.exit(f"row stride {stride} does not divide 64")
    cfgs = configs(stride)
    mmax = max(budgets)
    print(f"\nlayer a{a}: {G_all} groups (position {pos_end}), iq every {stride}th position, {nrows} rows", flush=True)
    for D in depths:
        if D > pos_end:
            print(f"  depth {D}: past the dump ({pos_end})")
            continue
        lo = max(4096, D - min(32768, D // 4))   # the last quarter of the depth, at most 32K positions
        starts = np.arange((D - 64 - 15 * stride) // 64 * 64, lo, -64)
        starts = starts[:: max(1, len(starts) // nblocks)][:nblocks]
        st = Stats()
        for p0 in starts:
            pos = [int(p0) + j * stride for j in range(16)]
            rows = [p // stride for p in pos]
            if any(r >= nrows or not np.any(iq[r]) for r in rows):
                continue
            cg = [(p + 1) // 4 for p in pos]
            cg0 = cg[0]
            Gm = max(cg)
            q = np.asarray(iq[rows]).reshape(-1, 128)                       # [16*4][128]
            S = np.maximum(kg[:Gm] @ q.T, 0).reshape(Gm, 16, 4).sum(2).T   # [16][Gm]
            # per row: reference set R (own top 512 over its cg), soft weights, top-k' over the shared candidates
            ref, w_soft, own_c = [], [], []
            for j in range(16):
                s = S[j, :cg[j]]
                R = np.argpartition(-s, BUDGET - 1)[:BUDGET]
                ws = np.exp((s - s.max()) * INV_SQRT)
                Rs = R[np.argsort(-s[R])]
                ref.append((R, Rs[:64]))
                w_soft.append(ws)
                # yardstick: the row's own selection with a smaller budget k (no sharing) misses ranks k..511
                wr = ws[Rs]
                for kk in OWN_K:
                    st.add(("own", kk), soft=wr[kk:].sum() / wr.sum(), lin=s[Rs][kk:].sum() / s[Rs].sum())
                own_c.append(top_sorted(S[j, :cg0], int(BUDGET * mmax)))
            for label, js in cfgs:
                n = len(js)
                # distinct groups of the block's own selections over one row's 512 (the README's overlap measure)
                st.add((label, "union", "distinct"), d=np.unique(np.concatenate([ref[j][0] for j in js])).size / BUDGET)
                Sj = S[js, :cg0]
                pooled = {"max": Sj.max(0)}
                if "sum" in rules:
                    pooled["sum"] = Sj.sum(0)
                for rule in rules:
                    base = pooled["max" if rule == "union" else rule]
                    order = top_sorted(base, int(BUDGET * mmax))
                    for m in budgets:
                        k = int(round(BUDGET * m))
                        if rule == "union":
                            kp = k // n
                            u = np.unique(np.concatenate([own_c[j][:kp] for j in js]))
                            if u.size < k:
                                mask = np.zeros(cg0, bool)
                                mask[u] = True
                                rest = order[~mask[order]][: k - u.size]
                                sel = np.concatenate([u, rest])
                            else:
                                sel = u[top_sorted(base[u], k)]
                        else:
                            sel = order[:k]
                        inA = np.zeros(Gm, bool)
                        inA[sel] = True
                        inA[cg0:] = True                                    # dense local cells of the block
                        for j in js:
                            R, R64 = ref[j]
                            s = S[j, :cg[j]]
                            ws = w_soft[j]
                            a_mask = inA[:cg[j]]
                            hit = a_mask[R]
                            wR = ws[R]
                            zR = wR.sum()
                            zA = ws[a_mask].sum()
                            inR = np.zeros(cg[j], bool)
                            inR[R] = True
                            # TV between soft restricted to R and to A
                            both = inR & a_mask
                            tv = 0.5 * (np.abs(ws[both] / zR - ws[both] / zA).sum() + ws[inR & ~a_mask].sum() / zR
                                        + ws[a_mask & ~inR].sum() / zA)
                            st.add((label, rule, m), recall=hit.mean(), top64=a_mask[R64].mean(),
                                   soft=wR[~hit].sum() / zR, lin=s[R][~hit].sum() / s[R].sum(), tv=tv,
                                   size=int(a_mask.sum()))
        nb = len(starts)
        print(f"  depth {D} ({nb} blocks of rows {starts[-1]}..{starts[0] + 15 * stride}, {cg0} candidate groups)")
        print(f"    {'block':26s} {'rule':5s} {'m':>4s} | {'recall':>6s} {'top64':>6s} {'top64min':>8s} | "
              f"{'soft miss':>9s} {'p95':>6s} {'max':>6s} | {'lin miss':>8s} | {'TV':>6s} {'TVp95':>6s} | {'|A|':>5s}")
        print("    yardstick, own top-k instead of 512 (soft miss mean / p95, lin miss): " + ", ".join(
            f"k={kk} {st.get(('own', kk), 'soft').mean():.4f} / {np.percentile(st.get(('own', kk), 'soft'), 95):.4f}"
            f" {st.get(('own', kk), 'lin').mean():.4f}" for kk in OWN_K))
        for label, _ in cfgs:
            print(f"    {label:26s} distinct groups of the rows' own selections / 512: "
                  f"{st.get((label, 'union', 'distinct'), 'd').mean():.2f}")
            for rule in rules:
                for m in budgets:
                    key = (label, rule, m)
                    if key not in st.v:
                        continue
                    g = lambda k: st.get(key, k)   # noqa: E731
                    soft, tv = g("soft"), g("tv")
                    print(f"    {label:26s} {rule:5s} {m:4.2f} | {g('recall').mean():6.3f} {g('top64').mean():6.3f} "
                          f"{g('top64').min():8.3f} | {soft.mean():9.4f} {np.percentile(soft, 95):6.4f} "
                          f"{soft.max():6.4f} | {g('lin').mean():8.4f} | {tv.mean():6.4f} {np.percentile(tv, 95):6.4f}"
                          f" | {g('size').mean():5.0f}")
                    out.append((a, D, label, rule, m, g("recall").mean(), g("top64").mean(), soft.mean(),
                                np.percentile(soft, 95), soft.max(), g("lin").mean(), tv.mean(),
                                np.percentile(tv, 95), g("size").mean()))
        sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--layers", default="0,4,8")
    ap.add_argument("--depths", default="32768,131072,524288,1000000")
    ap.add_argument("--blocks", type=int, default=24)
    ap.add_argument("--rules", default="max,sum,union")
    ap.add_argument("--budgets", default="1,1.25,1.5,2")
    ap.add_argument("--csv", default="")
    a = ap.parse_args()
    rules = a.rules.split(",")
    budgets = [float(x) for x in a.budgets.split(",")]
    out = []
    for layer in (int(x) for x in a.layers.split(",")):
        study_layer(a.dump, layer, [int(x) for x in a.depths.split(",")], a.blocks, rules, budgets, out)
    if a.csv:
        with open(a.csv, "w") as f:
            f.write("layer,depth,block,rule,m,recall,top64,soft,soft_p95,soft_max,lin,tv,tv_p95,size\n")
            for r in out:
                f.write(",".join(str(x) for x in r) + "\n")


if __name__ == "__main__":
    main()
