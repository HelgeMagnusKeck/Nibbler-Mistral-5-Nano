# train.py - the tree-cut predictor, offline (src/engine/README "Tree cut after layer 5"): from `batch_probe cutdata`
# files, learns P(node accepted | parent accepted) from the drafter's own numbers alone ("prior") and with the target's
# layer-5 rows of the node and its parent ("learned": PCA of the RMS-normed rows + a small MLP), cross-validated by
# task, and replays the round rule with both: tokens per round and tok/s against today's A13 chain (oracle.py's model of
# the round time). Numpy only.
#
#   python -I tools/treecut/train.py [--table ...] [--overhead ms] [--pca 128] [--hidden 64] d_cut*.bin
import argparse
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cutdata  # noqa: E402
import oracle  # noqa: E402


def side_features(t):
    nn = len(t["depth"])
    p = np.clip(t["p"].astype(np.float64), 1e-6, 1 - 1e-6)
    cum = np.zeros(nn)
    for v in range(nn):
        par = t["parent"][v]
        cum[v] = np.log(p[v]) + (cum[par] if par >= 0 else 0.0)
    f = np.zeros((nn, 14))
    for v in range(nn):
        par = t["parent"][v]
        sib = [u for u in range(nn) if t["parent"][u] == par and u != v]
        f[v, 0] = np.log(p[v])
        f[v, 1] = np.log(1 - p[v])
        f[v, 2 + t["depth"][v]] = 1
        f[v, 9] = sum(p[u] > p[v] for u in sib)                       # rank among the tree's siblings
        f[v, 10] = len(sib)
        f[v, 11] = max((p[u] for u in sib), default=0.0)
        f[v, 12] = cum[par] if par >= 0 else 0.0                       # parent's cumulative log prior
        f[v, 13] = sum(1 for u in range(nn) if t["parent"][u] == v)    # children in the tree
    return f


def lm_head_rows(path):
    """The checkpoint's lm_head (BF16 [248320][2048]) memory-mapped; returns a function ids -> f32 rows."""
    import json
    import struct
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))["lm_head.weight"]
    mm = np.memmap(path, np.uint16, "r", 8 + n + h["data_offsets"][0], tuple(h["shape"]))
    return lambda ids: cutdata.bf16_to_f32(np.asarray(mm[np.asarray(ids)]))


def lens_features(trees, files, rows, meta, lattice_prefix, head_path):
    """Per node: the logit lens of the target's layer-5 row of its parent (anchor for depth 0) over the drafter's 16
    candidates of the node's depth: log softmax of the node's token and its rank among them."""
    W = lm_head_rows(head_path)
    out = np.zeros((len(meta), 2))
    k = 0
    cache = {}
    for t in trees:
        ti = meta[k, 0]
        if ti not in cache:
            num = re.search(r"cut(\d+)\.bin$", files[ti]).group(1)
            cache = {ti: oracle.load(f"{lattice_prefix}task{num}.bin")[1]}
        cand = cache[ti]
        for v in range(len(t["depth"])):
            e = t["depth"][v]
            ids = cand[t["pos"], e]
            sc = W(ids) @ rows[meta[k, 3]]
            c = t["cand"][v]
            out[k, 0] = sc[c] - (sc.max() + np.log(np.exp(sc - sc.max()).sum()))
            out[k, 1] = (sc > sc[c]).sum()
            k += 1
    return out


def rmsnorm(x):
    return x / np.sqrt((x * x).mean(axis=1, keepdims=True) + 1e-6)


def collect(files):
    X = []   # per node: task, tree id, node, side, parent row index, own row index
    side, rows, meta, y, cond, known = [], [], [], [], [], []
    trees = []
    ro = 0
    for ti, path in enumerate(files):
        reply, ts = cutdata.load(path)
        for t in ts:
            nn = len(t["depth"])
            side.append(side_features(t))
            rows.append(rmsnorm(t["rows"]).astype(np.float32))
            for v in range(nn):
                par = t["parent"][v]
                meta.append((ti, len(trees), v, ro + (par + 1 if par >= 0 else 0), ro + 1 + v))
            y.append(t["label"])
            cond.append(t["plabel"])
            known.append(t["known"])
            trees.append(t)
            ro += 1 + nn
    return (np.concatenate(side), np.concatenate(rows), np.array(meta), np.concatenate(y), np.concatenate(cond),
            np.concatenate(known), trees)


def auc(score, lab):
    o = np.argsort(score)
    r = np.empty(len(score))
    r[o] = np.arange(1, len(score) + 1)
    npos = lab.sum()
    nneg = len(lab) - npos
    return (r[lab].sum() - npos * (npos + 1) / 2) / max(1, npos * nneg)


class MLP:
    """nin -> nh (ReLU) -> 1; nh = 0: logistic regression."""

    def __init__(self, nin, nh, rng):
        self.nh = nh
        if nh:
            self.params = [rng.normal(0, 1 / np.sqrt(nin), (nin, nh)), np.zeros(nh),
                           rng.normal(0, 1 / np.sqrt(nh), (nh, 1)), np.zeros(1)]
        else:
            self.params = [np.zeros((nin, 1)), np.zeros(1)]

    def forward(self, X):
        self.X = X
        if not self.nh:
            return (X @ self.params[0] + self.params[1])[:, 0]
        W1, b1, W2, b2 = self.params
        self.H = np.maximum(0, X @ W1 + b1)
        return (self.H @ W2 + b2)[:, 0]

    def backward(self, g):
        g = g[:, None]
        if not self.nh:
            return [self.X.T @ g, g.sum(0)]
        W1, b1, W2, b2 = self.params
        dH = g @ W2.T * (self.H > 0)
        return [self.X.T @ dH, dH.sum(0), self.H.T @ g, g.sum(0)]


def fit(X, y, nh, rng, groups=None, epochs=40, lr=2e-3, l2=1e-4, batch=256):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = (X - mu) / sd
    n = len(y)
    if groups is not None:   # early stopping on whole held-out tasks: nodes of one task are correlated
        g = np.unique(groups)
        hold = rng.choice(g, max(1, len(g) // 4), replace=False)
        va, tr = np.where(np.isin(groups, hold))[0], np.where(~np.isin(groups, hold))[0]
    else:
        idx = rng.permutation(n)
        nv = max(1, n // 10)
        va, tr = idx[:nv], idx[nv:].copy()
    m = MLP(X.shape[1], nh, rng)
    mom = [np.zeros_like(p) for p in m.params]
    vel = [np.zeros_like(p) for p in m.params]
    best, best_p, step = 1e9, None, 0
    yf = y.astype(np.float64)
    for ep in range(epochs):
        rng.shuffle(tr)
        for b in range(0, len(tr), batch):
            j = tr[b:b + batch]
            z = m.forward(Xn[j])
            grads = m.backward((1 / (1 + np.exp(-z)) - yf[j]) / len(j))
            step += 1
            for k, (p, gr) in enumerate(zip(m.params, grads)):
                gr = gr + l2 * p
                mom[k] = 0.9 * mom[k] + 0.1 * gr
                vel[k] = 0.999 * vel[k] + 0.001 * gr * gr
                p -= lr * (mom[k] / (1 - 0.9 ** step)) / (np.sqrt(vel[k] / (1 - 0.999 ** step)) + 1e-8)
        pv = np.clip(1 / (1 + np.exp(-m.forward(Xn[va]))), 1e-6, 1 - 1e-6)
        loss = -np.mean(yf[va] * np.log(pv) + (1 - yf[va]) * np.log(1 - pv))
        if loss < best:
            best, best_p = loss, [p.copy() for p in m.params]
    for p, q in zip(m.params, best_p):
        p[...] = q

    def predict(Xq):
        return 1 / (1 + np.exp(-m.forward((Xq - mu) / sd)))
    return predict, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="1:11.39,2:13.10,3:14.18,4:15.15,6:17.07,8:18.97,12:22.90,16:25.21,32:35.01")
    ap.add_argument("--overhead", type=float, default=0.0)
    ap.add_argument("--layers", type=int, default=5)
    ap.add_argument("--pca", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--l2", type=float, default=1e-3)
    ap.add_argument("--widths", default="8,12,16", help="tree rows replayed (first rows of the recorded tree)")
    ap.add_argument("--insample", action="store_true", help="train on every task (an optimistic bound, no test)")
    ap.add_argument("--lens", default="", help="the checkpoint shard holding lm_head.weight: adds the logit-lens features")
    ap.add_argument("--feats", default="pa,ch,prod", help="hidden features: pa (parent row), ch (node row), prod")
    ap.add_argument("--lattice", default="", help="prefix of the lattice files (lat_taskNN.bin) for the A13 chain")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    rng = np.random.default_rng(1)
    side, rows, meta, y, cond, known, trees = collect(a.files)
    task = meta[:, 0]
    if a.lens:
        lens = lens_features(trees, a.files, rows, meta, a.lattice, a.lens)
        print(f"lens: mean log-softmax of accepted nodes {lens[y & cond, 0].mean():.3f}, refused {lens[~y & cond, 0].mean():.3f}")
        side = np.hstack([side, lens])
    use = cond & known
    print(f"{len(trees)} trees, {len(y)} nodes, {use.sum()} with the parent accepted ({y[use].mean():.3f} accepted)")
    nt = len(a.files)
    fold = np.arange(nt) % a.folds
    pred_prior = np.zeros(len(y))
    pred_learn = np.zeros(len(y))
    for k in range(a.folds):
        trn = use & ((fold[task] != k) | a.insample)
        tst = fold[task] == k
        f_prior, lp = fit(side[trn], y[trn], 0, rng, task[trn], l2=a.l2)
        pred_prior[tst] = f_prior(side[tst])
        # PCA of the training fold's rows (anchors and nodes alike)
        rtr = np.unique(np.concatenate([meta[trn, 3], meta[trn, 4]]))
        R = rows[rtr].astype(np.float64)
        mu = R.mean(0)
        C = (R - mu).T @ (R - mu) / len(R)
        w, V = np.linalg.eigh(C)
        P = V[:, ::-1][:, :a.pca] / np.sqrt(w[::-1][:a.pca] + 1e-6)

        def feats(sel):
            pa = (rows[meta[sel, 3]] - mu) @ P
            ch = (rows[meta[sel, 4]] - mu) @ P
            parts = [side[sel]]
            for name in a.feats.split(","):
                parts.append({"pa": pa, "ch": ch, "prod": pa * ch, "diff": ch - pa}[name])
            return np.hstack(parts)
        f_learn, ll = fit(feats(trn), y[trn], a.hidden, rng, task[trn], l2=a.l2)
        pred_learn[tst] = f_learn(feats(tst))
        print(f"fold {k}: val loss prior {lp:.4f} learned {ll:.4f}; test AUC prior {auc(pred_prior[tst & use], y[tst & use]):.4f}"
              f" learned {auc(pred_learn[tst & use], y[tst & use]):.4f}")
    print(f"out of fold AUC (parent accepted): drafter p alone {auc(side[use, 0], y[use]):.4f}, prior model "
          f"{auc(pred_prior[use], y[use]):.4f}, learned {auc(pred_learn[use], y[use]):.4f}")

    # replay: every sampled position as a round start
    pts = sorted((int(x.split(":")[0]), float(x.split(":")[1])) for x in a.table.split(","))
    R_, T_ = np.array([p[0] for p in pts], float), np.array([p[1] for p in pts], float)
    T = lambda r: float(np.interp(r, R_, T_))  # noqa: E731
    frac = a.layers / 40.0
    Tcut = lambda keep, rows_: T(keep) + frac * (T(rows_) - T(keep)) + (a.overhead if rows_ > keep else 0.0)  # noqa: E731
    node0 = np.zeros(len(trees), int)
    c = 0
    for i, t in enumerate(trees):
        node0[i] = c
        c += len(t["depth"])

    def select(t, cond_p, rows_cost, N):
        """Best K under E/T with chances = products of the conditionals; returns (tokens, ms, rows kept)."""
        nn = N - 1   # the first N - 1 nodes in best-first order are the best-first tree of N rows
        cum = np.zeros(nn)
        for v in range(nn):
            par = t["parent"][v]
            cum[v] = cond_p[v] * (cum[par] if par >= 0 else 1.0)
        order = sorted(range(nn), key=lambda v: -cum[v])
        kept, inset = [], np.zeros(nn, bool)
        best, bk, e = 0.0, 0, 1.0
        v_best = 1.0 / rows_cost(1, N)
        best, bk = v_best, 0
        for v in order:
            par = t["parent"][v]
            if par >= 0 and not inset[par]:
                continue
            inset[v] = True
            kept.append(v)
            e += cum[v]
            val = e / rows_cost(1 + len(kept), N)
            if val > best:
                best, bk = val, len(kept)
        ks = set(kept[:bk])
        acc = 0
        for v in range(nn):
            if v in ks and t["label"][v]:
                acc = max(acc, t["depth"][v] + 1)
        return acc + 1, rows_cost(1 + bk, N), 1 + bk

    res = {}
    widths = [int(x) for x in a.widths.split(",")]

    def add(name, tok, ms, rw):
        s = res.setdefault(name, [0, 0.0, 0, 0])
        s[0] += tok
        s[1] += ms
        s[2] += rw
        s[3] += 1

    lat = {}
    for i, t in enumerate(trees):
        ti = task[node0[i]]
        sl = slice(node0[i], node0[i] + len(t["depth"]))
        add("prior, best-first E/T, no cut", *select(t, pred_prior[sl], lambda k, n: T(k), 1 + len(t["depth"])))
        for N in widths:
            N = min(N, 1 + len(t["depth"]))
            acc_all = 0
            for v in range(N - 1):
                if t["label"][v]:
                    acc_all = max(acc_all, t["depth"][v] + 1)
            add(f"oracle: tree {N}, perfect cut", acc_all + 1, Tcut(acc_all + 1, N), acc_all + 1)
            add(f"prior, tree {N}, cut after layer 5", *select(t, pred_prior[sl], Tcut, N))
            add(f"learned, tree {N}, cut after layer 5", *select(t, pred_learn[sl], Tcut, N))
        # A13 chain from the lattice files, survival = the calibration measured over all chain drafts (fitted after the
        # fact: within 1 % of the online one, src/kern/draft README)
        if a.lattice:
            if ti not in lat:
                num = re.search(r"cut(\d+)\.bin$", a.files[ti]).group(1)
                tok, cand, L = oracle.load(f"{a.lattice}task{num}.bin")
                lat[ti] = (tok, cand, L)
            tok, cand, L = lat[ti]
            pos = t["pos"]
            idx, q = oracle.chain(L[pos])
            truth = tok[pos + 1:pos + 8]
            m = 0
            while m < min(7, len(truth)) and cand[pos, m, idx[m]] == truth[m]:
                m += 1
            res.setdefault("_chain", []).append((q, m, len(truth)))
    if a.lattice:
        ok, tot = np.zeros(16), np.zeros(16)
        for q, m, L in res["_chain"]:
            for j in range(min(7, L)):
                b = oracle.Calib.bin(q[j])
                tot[b] += 1
                ok[b] += j < m
                if j >= m:
                    break
        surv = (ok + 1) / (tot + 2)
        for q, m, L in res.pop("_chain"):
            best, bd, e, cc = 1 / T(1), 0, 1.0, 1.0
            for d in range(1, min(7, L) + 1):
                cc *= surv[oracle.Calib.bin(q[d - 1])]
                e += cc
                if e / T(1 + d) > best:
                    best, bd = e / T(1 + d), d
            add("base: A13 chain", min(m, bd) + 1, T(1 + bd), 1 + bd)
    base = res.get("base: A13 chain")
    vb = base[0] * 1000 / base[1] if base else None
    print(f"replay over {len(trees)} round starts (T table {a.table}, cut after {a.layers} layers, overhead {a.overhead} ms):")
    for k, s in res.items():
        v = s[0] * 1000 / s[1]
        print(f"  {k:34s} {s[0] / s[3]:.3f} tok/round  {s[2] / s[3]:5.2f} full rows  {s[1] / s[3]:6.2f} ms  {v:7.1f} tok/s"
              + (f" ({100 * (v / vb - 1):+.1f} %)" if vb else ""))


if __name__ == "__main__":
    sys.exit(main())
