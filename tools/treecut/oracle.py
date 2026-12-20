# oracle.py - the bound of a layer-5 tree cut (src/engine/README "Tree cut after layer 5"): replays the drafter's full
# lattice at every reply position (batch_probe lattice / draft_probe DRAFT_LATTICE files) against the greedy tokens and
# compares today's A13 chain with wider best-first trees whose rows are cut after layer 5 by a perfect predictor.
# Exact by construction (drafting never changes greedy tokens); only the round time is a model. Numpy only, no GPU.
#
#   python -I tools/treecut/oracle.py [--table R:ms,...] [--overhead ms] [--layers 5] files...
import argparse
import heapq
import math
import sys

import numpy as np

REC = 1 + 7 * 16 + 7 * 16 * 16


def load(path):
    raw = np.fromfile(path, dtype=np.int32)
    n = int(raw[0])
    body = raw[1:1 + n * REC].reshape(n, REC)
    tok = body[:, 0].copy()
    cand = body[:, 1:1 + 112].reshape(n, 7, 16).copy()
    lat = body[:, 113:].copy().view(np.float32).reshape(n, 7, 16, 16)
    return tok, cand, lat


class Calib:
    """DraftCalibration of policy.cpp, greedy class: 16 bins of q, prior 0.10 + 0.85 q worth 3 rounds, memory 96."""

    def __init__(self):
        p = np.clip(0.10 + 0.85 * (np.arange(16) + 0.5) / 16, 0.05, 0.95)
        self.ok, self.bad = 3 * p, 3 * (1 - p)

    @staticmethod
    def bin(q):
        return min(max(int(q * 16), 0), 15)

    def surv(self, q):
        b = self.bin(q)
        return self.ok[b] / (self.ok[b] + self.bad[b])

    def update(self, q, offered, accepted, rejected):
        for j in range(offered):
            b = self.bin(q[j])
            if j < accepted:
                self.ok[b] += 1
            elif rejected:
                self.bad[b] += 1
            else:
                break
            t = self.ok[b] + self.bad[b]
            if t > 96:
                self.ok[b] *= 96 / t
                self.bad[b] *= 96 / t
            if j >= accepted:
                break


def softmax_rows(v):
    m = v.max(axis=-1, keepdims=True)
    e = np.exp(v - m)
    return e / e.sum(axis=-1, keepdims=True)


def chain(lat_i):
    """The greedy walk: candidate index per depth and its share q."""
    prev, idx, q = 0, [], []
    for e in range(7):
        v = lat_i[e, prev]
        b = int(np.argmax(v))
        q.append(float(1.0 / np.exp(v - v[b]).sum()))
        idx.append(b)
        prev = b
    return idx, q


def best_first(P, maxd, nodes):
    """Best-first tree of `nodes` nodes (anchor excluded) by cumulative probability; returns a dict
    (depth, parent node id) -> {candidate index: node id} and the node list [(depth, cand, parent)]."""
    out = []
    kids = {}
    heap = [(-math.log(max(P[0, 0, c], 1e-30)), 0, c, -1) for c in range(16)] if maxd > 0 else []
    heapq.heapify(heap)
    while heap and len(out) < nodes:
        nl, e, c, par = heapq.heappop(heap)
        nid = len(out)
        out.append((e, c, par))
        kids.setdefault((e, par), {})[c] = nid
        if e + 1 < maxd:
            row = P[e + 1, c]
            for c2 in range(16):
                heapq.heappush(heap, (nl - math.log(max(row[c2], 1e-30)), e + 1, c2, nid))
    return out, kids


def accepted_in_tree(kids, cand_i, truth):
    """Depth reached by the true continuation inside the tree."""
    par, a = -1, 0
    for e, t in enumerate(truth):
        d = kids.get((e, par))
        if not d:
            break
        hit = None
        for c, nid in d.items():
            if cand_i[e, c] == t:
                hit = nid
                break
        if hit is None:
            break
        par, a = hit, a + 1
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="1:11.39,2:13.10,3:14.18,4:15.15,6:17.07,8:18.97,12:22.90,16:25.21,32:35.01",
                    help="T(R) of one slot with the drafter block, ms (batch_probe rounds 15 slots=1, 2026-12-17)")
    ap.add_argument("--overhead", type=float, default=0.0, help="fixed ms per cut round (predictor, compaction)")
    ap.add_argument("--layers", type=int, default=5, help="layers every row runs before the cut")
    ap.add_argument("--widths", default="8,12,16,20,24")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    pts = sorted((int(x.split(":")[0]), float(x.split(":")[1])) for x in a.table.split(","))
    R_, T_ = np.array([p[0] for p in pts], float), np.array([p[1] for p in pts], float)

    def T(r):
        return float(np.interp(r, R_, T_))

    frac = a.layers / 40.0

    def Tcut(keep, rows):
        return T(keep) + frac * (T(rows) - T(keep)) + (a.overhead if rows > keep else 0.0)

    widths = [int(x) for x in a.widths.split(",")]
    policies = ["base A13 chain", "chain 8, perfect cut"]
    for N in widths:
        policies.append(f"tree {N}, no cut")
        policies.append(f"tree {N}, perfect cut")
        for K in (4, 6, 8):
            if K < N:
                policies.append(f"tree {N}, perfect cut keep {K}")
    for K in (2, 3, 4, 6, 8, 12):
        policies.append(f"tree {K}, no cut (prior)")
    tot = {p: [0, 0, 0.0, 0] for p in policies}   # rounds, tokens, ms, rows
    hist_extra = np.zeros(8)
    for path in a.files:
        tok, cand, lat = load(path)
        n = len(tok)
        P = softmax_rows(lat.astype(np.float64))
        per = {}
        # per position: chain, its q, chain matches, tree depths per width
        ch_m, ch_q, tree_acc = [], [], {}
        for i in range(n):
            idx, q = chain(lat[i])
            truth = tok[i + 1:i + 8]
            maxd = min(7, len(truth))
            m = 0
            while m < maxd and cand[i, m, idx[m]] == truth[m]:
                m += 1
            ch_m.append(m)
            ch_q.append(q)
            for N in sorted(set(widths) | {2, 3, 4, 6, 8, 12}):
                _, kids = best_first(P[i], maxd, N - 1)
                tree_acc[(i, N)] = accepted_in_tree(kids, cand[i], truth[:maxd])
        for p in policies:
            cal = Calib()
            st = [0, 0, 0.0, 0]
            i = 0
            while i < n - 1:
                left = n - 1 - i
                maxd = min(7, left)
                if p == "base A13 chain":
                    c, best, bd = 1.0, 0.0, 0
                    e_sum = 1.0
                    for d in range(0, maxd + 1):
                        if d:
                            c *= cal.surv(ch_q[i][d - 1])
                            e_sum += c
                        v = e_sum / T(1 + d)
                        if v > best:
                            best, bd = v, d
                    m = min(ch_m[i], bd)
                    cal.update(ch_q[i], bd, m, m < bd)
                    e, ms, rows = m + 1, T(1 + bd), 1 + bd
                elif p == "chain 8, perfect cut":
                    acc = ch_m[i]
                    e, ms, rows = acc + 1, Tcut(acc + 1, 1 + maxd), acc + 1
                else:
                    w = p.split(",")
                    N = int(w[0].split()[1])
                    acc = tree_acc[(i, N)]
                    if "no cut" in p:
                        e, ms, rows = acc + 1, T(N), N
                    elif "keep" in p:
                        K = int(p.split()[-1])
                        acc = min(acc, K - 1)
                        e, ms, rows = acc + 1, Tcut(K, N), K
                    else:
                        e, ms, rows = acc + 1, Tcut(acc + 1, N), acc + 1
                    if p == f"tree {widths[-1]}, perfect cut":
                        hist_extra[max(0, min(7, acc - ch_m[i]))] += 1
                st[0] += 1
                st[1] += e
                st[2] += ms
                st[3] += rows
                i += e
            per[p] = st
            for k in range(4):
                tot[p][k] += st[k]
        b = per["base A13 chain"]
        print(f"{path}: {n} tokens; base {b[1] / b[0]:.2f} tok/round {b[1] * 1000 / b[2]:.1f} tok/s")
    b = tot["base A13 chain"]
    vb = b[1] * 1000 / b[2]
    print(f"all files (T table {a.table}, cut after {a.layers} layers, overhead {a.overhead} ms):")
    for p in policies:
        s = tot[p]
        v = s[1] * 1000 / s[2]
        print(f"  {p:32s} {s[1] / s[0]:.3f} tok/round  {s[3] / s[0]:5.2f} full rows  {s[2] / s[0]:6.2f} ms/round  "
              f"{v:7.1f} tok/s ({100 * (v / vb - 1):+.1f} %)")
    print("  tree %d perfect-cut rounds: depth gained over the chain 0..7:" % widths[-1],
          " ".join(f"{x / max(1, hist_extra.sum()):.3f}" for x in hist_extra))


if __name__ == "__main__":
    sys.exit(main())
