# expert_cache_sim.py - lever 60 (an expert cache in a graphics card's memory over a host master): how many routed
# experts a cache of so many places would have to bring in, replayed over the choices nano_expert_use --trace recorded.
#   python -I tools\nano\expert_cache_sim.py report <trace> [--gib 12,16,18,20,22,24] [--slots 1,1d,4,8]
#       experts brought per step and policy: a fixed set by use, least recently used, use with decay (the engine's), a
#       fixed set beside a pool, and the best any policy could do (it knows the future); beside each number the tokens
#       per second on an RTX 5090 by the time model below. The ranking comes from every other prompt, the runs are the
#       prompts between
#   python -I tools\nano\expert_cache_sim.py prompts <trace> [--gib ..] [--chunk 4096,8192,16384]
#       experts brought per chunk of the long prompts, by where a prompt's experts enter the order
#   python -I tools\nano\expert_cache_sim.py ahead <trace> <inputs> <checkpoint folder>
#       the next MoE layer's router applied to this layer's router input: how many of the next layer's experts, and of
#       the ones a cache misses, it names
# A step's experts are taken together (28 layers x the step's distinct choices). One expert is 3 MiB of codes.
import argparse, json, os, struct, sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
L, E, K = 28, 512, 10
N = L * E
MIB3 = 3.0 / 1024.0


def read_trace(path):
    d = np.fromfile(path, dtype=np.uint8)
    magic, l, k, n = struct.unpack("<4i", d[:16].tobytes())
    if magic != 0x3154454E or l != L or k != K:
        sys.exit("%s: not a nano_expert_use trace" % path)
    rec = np.dtype([("prompt", "<i4"), ("group", "<i4"), ("kind", "<i4"), ("e", "<u2", (L * K,))])
    r = d[16:].view(rec)
    assert len(r) == n
    ids = r["e"].astype(np.int32) + np.repeat(np.arange(L, dtype=np.int32) * E, K)[None, :]
    return r["prompt"].copy(), r["group"].copy(), r["kind"].copy(), ids


def sequences(tr):
    """Per prompt (file order): its prompt rows' and its written rows' indices."""
    prompt, _, kind, _ = tr
    out = []
    for p in range(prompt.max() + 1):
        out.append((np.nonzero((prompt == p) & (kind == 0))[0], np.nonzero((prompt == p) & (kind == 1))[0]))
    return out


def steps_of(tr, slots, chunk=8192, max_read=1 << 30, draft=0.0, seed=1, only=None):
    """The passes of a run: ('read', ids) and ('write', ids, tokens). slots 1: the prompts one after another; more: that
    many different prompts written in step, a finished one replaced by the next. draft: a second row per slot, the next
    token's when it is kept (that share of rounds), else a row of the same reply elsewhere."""
    ids = tr[3]
    seq = [(r, w) for p, (r, w) in enumerate(sequences(tr)) if len(r) <= max_read and len(w) and (only is None or p in only)]
    if slots > 1:   # the file has the kinds of text in groups: mix them
        seq = [seq[i] for i in np.random.default_rng(7).permutation(len(seq))]
    rng = np.random.default_rng(seed)
    todo, act, out = list(seq), [], []
    while todo or act:
        while todo and len(act) < slots:
            r, w = todo.pop(0)
            for a in range(0, len(r), chunk):
                out.append(("read", np.unique(ids[r[a:a + chunk]]), 0))
            act.append([w, 0])
        if not todo and len(act) < slots and slots > 1:
            break   # fewer requests than slots: not this case
        rows, tokens = [], 0
        for a in act:
            w, i = a
            rows.append(w[i])
            step = 1
            if draft > 0:
                if i + 1 < len(w) and rng.random() < draft:
                    rows.append(w[i + 1])
                    step = 2
                else:
                    rows.append(w[rng.integers(len(w))])
            a[1] += step
            tokens += step
        out.append(("write", np.unique(ids[rows]), tokens))
        act = [a for a in act if a[1] < len(a[0])]
    return out


def layer_spans(ids):
    cut = np.searchsorted(ids, np.arange(L + 1) * E)
    return zip(cut[:-1], cut[1:])


class Lru:
    """Least recently used. read: what a prompt chunk does to the order. "apart" (the engine's rule): the experts it
    finds keep their times, those it brings are the next to leave; "used": all of them count as used."""

    def __init__(self, places, warm=None, read="apart"):
        self.P, self.now, self.apart = places, 1, read == "apart"
        self.t = np.zeros(N)
        self.res = np.zeros(N, bool)
        if warm is not None:
            self.res[warm[:places]] = True
            self.t[warm[:places]] = np.linspace(0.9, 0.1, min(places, len(warm)))

    def touch(self, ids, read):
        self.now += 1
        if not (read and self.apart):
            self.t[ids] = self.now

    def step(self, ids, read=False):
        if read and ids[-1] - ids[0] >= E:   # a chunk goes layer by layer: a layer's experts may take the last one's places
            return sum(self.step(ids[a:b], True) for a, b in layer_spans(ids) if b > a)
        miss = ids[~self.res[ids]]
        self.touch(ids, read)
        if len(miss):
            over = int(self.res.sum()) + len(miss) - self.P
            if over > 0:
                r = np.nonzero(self.res)[0]
                keep = np.zeros(N, bool)
                keep[ids] = True
                r = r[~keep[r]]
                over = min(over, len(r))
                if over:
                    self.res[r[np.argpartition(self.t[r], over - 1)[:over]]] = False
            room = self.P - int(self.res.sum())
            self.res[miss[:max(0, room)]] = True   # more than fit are read where they lie
            if read and self.apart:
                self.t[miss] = 0.0
        return len(miss)


HALF = 16


class Decay(Lru):
    """The least score leaves; a use adds 1, scores halve every `half` steps, and an expert keeps its score when it is
    pushed out. half small: near least recently used. The engine's rule with half = HALF (expert_cache.cu)."""

    def __init__(self, places, half, warm=None):
        super().__init__(places, warm)
        self.g = 2.0 ** (1.0 / half)
        self.inc = 1.0
        self.t[:] = 0

    def touch(self, ids, read):
        if read:
            return
        self.inc *= self.g
        self.t[ids] += self.inc
        if self.inc > 1e200:
            self.t /= self.inc
            self.inc = 1.0


class Fixed:
    def __init__(self, places, rank):
        self.res = np.zeros(N, bool)
        self.res[rank[:places]] = True

    def step(self, ids, read=False):
        return int((~self.res[ids]).sum())


class Beside:
    """A fixed set of the most used, a pool for the rest."""

    def __init__(self, fixed, rank, pool):
        self.res = np.zeros(N, bool)
        self.res[rank[:fixed]] = True
        self.pool = pool

    def step(self, ids, read=False):
        ids = ids[~self.res[ids]]
        return self.pool.step(ids, read) if len(ids) else 0


def belady(steps, places):
    """The best possible: what is used again last leaves. Misses per step."""
    nxt = np.full(N, 1 << 30)
    order = [None] * len(steps)
    for i in range(len(steps) - 1, -1, -1):
        ids = steps[i][1]
        order[i] = nxt[ids].copy()
        nxt[ids] = i
    res = np.zeros(N, bool)
    use = np.full(N, 1 << 30)
    out = []
    for i, (kind, ids, _) in enumerate(steps):
        miss = ids[~res[ids]]
        use[ids] = order[i]
        out.append(len(miss))
        res[miss] = True
        over = int(res.sum()) - places
        if over > 0:
            r = np.nonzero(res)[0]
            res[r[np.argpartition(-use[r], over - 1)[:over]]] = False
    return out


def rank_of(tr, prompts=None):
    """The experts by use, hottest first, each group's rows weighted alike (as expert_rank.inc is made)."""
    prompt, group, kind, ids = tr
    s = np.zeros(N)
    ok = np.ones(len(prompt), bool) if prompts is None else np.isin(prompt, prompts)
    for g in np.unique(group):
        for k, wt in ((1, 1.0), (0, 1e-3)):
            m = ok & (group == g) & (kind == k)
            if m.any():
                c = np.bincount(ids[m].ravel(), minlength=N)
                s += wt * c / c.sum()
    return np.argsort(-s, kind="stable")


def score(steps, misses):
    w = np.array([s[0] == "write" for s in steps])
    m = np.array(misses, float)
    tok = sum(s[2] for s in steps if s[0] == "write")
    return m[w].sum() / w.sum(), m[w].sum() / max(tok, 1), np.mean([len(s[1]) for s in steps if s[0] == "write"])


# The time model of a step on an RTX 5090 (estimated: there is none here). One row reads 3.14 GB in 12.89 ms on the N1X
# (272 GB/s; 1.36 ms are no reads): at 1,792 GB/s 3.1 ms. What more rows add on the N1X is counted at 3.55 times its
# speed (170 SMs against 48). An expert over the bus: 3 MiB at 50 GB/s, 63 us; the look and the copy's launch 5 us a
# layer. Up to HIDE us a layer of it pass beside the mixer; the first number has none hidden.
STEP = {"1": 3.1, "1d": 3.1 + (14.93 - 12.89 + 0.81) / 3.55, "4": 3.1 + (18.25 - 12.89) / 3.55, "8": 3.1 + (27.4 - 12.89) / 3.55}
MISS, LOOK, HIDE = 0.063, 0.005, 0.030


def step_ms(name, misses, cached=True):
    base = STEP[name] + (LOOK * L if cached else 0.0)
    stall = misses * MISS
    return base + stall, base + stall * (1.0 - min(1.0, HIDE / MISS / max(1.0, misses / L)))


def cmd_report(a):
    tr = read_trace(a.trace)
    gib = [float(x) for x in a.gib.split(",")]
    n = int(tr[0].max()) + 1
    rank, runs = rank_of(tr, np.arange(0, n, 2)), set(range(1, n, 2))
    print("%s: %d rows, %d written; GiB of places: %s" % (a.trace, len(tr[0]), int((tr[2] == 1).sum()), a.gib))
    for name in a.slots.split(","):
        slots, draft = int(name.split("d")[0]), 0.7 if "d" in name else 0.0
        st = steps_of(tr, slots, max_read=a.max_read, draft=draft, only=runs)
        w = [s for s in st if s[0] == "write"]
        dist, tok = np.mean([len(s[1]) for s in w]), sum(s[2] for s in w) / len(w)
        print("\n%d slot%s%s: %d steps, %.0f distinct experts a step (of %d choices), %.2f tokens a step" %
              (slots, "s" if slots > 1 else "", ", a draft each (kept 70 %)" if draft else "", len(w), dist, L * K * slots * (2 if draft else 1), tok))
        print("  experts brought a step (tokens/s on a 5090: nothing hidden - up to %d us a layer hidden)" % (1000 * HIDE))

        def line(text, make, cached=True):
            cells = []
            for g in gib:
                pol = make(int(g / MIB3))
                m = score(st, [pol.step(s[1], s[0] == "read") for s in st])[0]
                lo, hi = step_ms(name, m, cached)
                cells.append("%6.2f (%3.0f-%3.0f)" % (m, 1000 * tok / lo, 1000 * tok / hi))
            print("  %-44s %s" % (text, "  ".join(cells)))
            sys.stdout.flush()

        print("  %-44s %s" % ("GiB of places", "  ".join("%16.1f" % g for g in gib)))
        line("fixed set by use", lambda P: Fixed(P, rank), False)
        line("least recently used, empty at the start", lambda P: Lru(P))
        line("  started with the fixed set", lambda P: Lru(P, rank))
        line("  a prompt's experts count as used", lambda P: Lru(P, rank, read="used"))
        for h in (4, HALF, 64, 256):
            line("use with decay, half in %d steps" % h, lambda P, h=h: Decay(P, h))
        for f in (0.25, 0.5, 0.75, 0.85):
            line("%d %% fixed, the rest with decay %d" % (100 * f, HALF), lambda P, f=f: Beside(int(P * f), rank, Decay(P - int(P * f), HALF)))
        if not a.no_best:
            cells = []
            for g in gib:
                m = score(st, belady(st, int(g / MIB3)))[0]
                lo, hi = step_ms(name, m)
                cells.append("%6.2f (%3.0f-%3.0f)" % (m, 1000 * tok / lo, 1000 * tok / hi))
            print("  %-44s %s" % ("the best possible (knows the future)", "  ".join(cells)))
        sys.stdout.flush()


def cmd_prompts(a):
    tr = read_trace(a.trace)
    rank = rank_of(tr)
    ids = tr[3]
    seq = sequences(tr)
    longs = [r for r, _ in seq if len(r) >= 8192]
    for chunk in [int(x) for x in a.chunk.split(",")]:
        for g in [float(x) for x in a.gib.split(",")]:
            P = int(g / MIB3)
            res = []
            for name, make in (("counted as used", lambda: Lru(P, rank, read="used")), ("apart", lambda: Lru(P, rank)), ("fixed set", lambda: Fixed(P, rank))):
                m = u = c = 0
                for r in longs:
                    pol = make()
                    for at in range(0, len(r) - chunk + 1, chunk):
                        x = np.unique(ids[r[at:at + chunk]])
                        if at == 0:
                            pol.step(x, True) if len(r) >= 2 * chunk else None
                            if len(r) >= 2 * chunk:
                                continue
                        m += pol.step(x, True)
                        u += len(x)
                        c += 1
                res.append("%s %5.0f" % (name, m / max(c, 1)))
            print("chunk %6d, %4.1f GiB: %5.0f experts used a chunk; brought: %s  (%d chunks)" % (chunk, g, u / max(c, 1), "  ".join(res), c))


def cmd_ahead(a):
    tr = read_trace(a.trace)
    d = np.fromfile(a.inputs, dtype=np.uint8)
    magic, l, width, n = struct.unpack("<4i", d[:16].tobytes())
    assert magic == 0x3149454E and l == L
    rows = d[16:16 + 4 * n].view("<i4")
    x = d[16 + 4 * n:].view("<u2")
    # the passes: runs of rows whose trace rows follow each other in one step
    index = {}
    for f in sorted(os.listdir(a.model)):
        if f.endswith(".safetensors"):
            with open(os.path.join(a.model, f), "rb") as fh:
                hn = struct.unpack("<Q", fh.read(8))[0]
                for k, v in json.loads(fh.read(hn)).items():
                    if k != "__metadata__":
                        index[k] = (os.path.join(a.model, f), 8 + hn + v["data_offsets"][0], v)

    def bf16(v):
        return (v.astype(np.uint32) << 16).view(np.float32)

    def tensor(name):
        p, off, v = index[name]
        cnt = int(np.prod(v["shape"]))
        raw = np.fromfile(p, dtype="<u2" if v["dtype"] == "BF16" else "<f4", count=cnt, offset=off)
        return (bf16(raw) if v["dtype"] == "BF16" else raw).reshape(v["shape"])

    layers = sorted({int(k.split(".")[1]) for k in index if k.startswith("layers.") and k.count(".") == 3 and k.endswith("." + a.gate)})
    assert len(layers) == L, layers
    gate = [tensor("layers.%d.%s" % (y, a.gate)) for y in layers]
    bias = [tensor("layers.%d.%s" % (y, a.bias)) for y in layers]
    X = np.empty((L, n, width), np.float32)
    # rows of a pass: consecutive trace rows whose prompts do not repeat
    at = r0 = 0
    while r0 < n:
        r1 = r0 + 1
        seen = {int(tr[0][rows[r0]])}
        while r1 < n and rows[r1] == rows[r1 - 1] + 1 and int(tr[0][rows[r1]]) not in seen:
            seen.add(int(tr[0][rows[r1]]))
            r1 += 1
        m = r1 - r0
        X[:, r0:r1] = bf16(x[at:at + L * m * width]).reshape(L, m, width)
        at += L * m * width
        r0 = r1
    ids = tr[3][rows].reshape(n, L, K) % E

    def pick(lay, z, k):
        s = 1.0 / (1.0 + np.exp(-z)) + bias[lay]
        return np.argpartition(-s, k - 1, axis=1)[:, :k]

    own = np.mean([len(np.intersect1d(p, q)) for lay in range(L) for p, q in zip(pick(lay, X[lay] @ gate[lay].T, K), ids[:, lay])])
    print("%d rows; a router on its own input names %.2f of its 10 (a check)" % (n, own))
    # resident sets as the cache of --gib GiB leaves them: a run over the whole trace, looked at at these rows
    for g in [float(v) for v in a.gib.split(",")]:
        pol = Decay(int(g / MIB3), HALF)
        want = {int(v): i for i, v in enumerate(rows)}
        miss = np.zeros((n, L, K), bool)
        order = [r for s in sequences(tr) for r in s[1]]
        for r in order:
            if r in want:
                gi = tr[3][r]
                miss[want[r]] = ~pol.res[gi].reshape(L, K)
            pol.step(np.unique(tr[3][r]))
        for k in (10, 16, 24, 32):
            hit = found = lost = brought = total = 0
            for lay in range(1, L):
                p = pick(lay, X[lay - 1] @ gate[lay].T, k)
                for i in range(n):
                    named = np.isin(ids[i, lay], p[i])
                    hit += named.sum()
                    total += K
                    m = miss[i, lay]
                    found += (named & m).sum()
                    lost += m.sum()
            print("%4.1f GiB: the next layer's router on this input, top %2d: names %.1f %% of its experts, %.1f %% of the %.2f missed a token" %
                  (g, k, 100.0 * hit / total, 100.0 * found / max(lost, 1), lost / n))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("report")
    p.add_argument("trace"), p.add_argument("--gib", default="12,16,18,20,22,24"), p.add_argument("--slots", default="1,1d,4,8")
    p.add_argument("--max-read", type=int, default=8192), p.add_argument("--no-best", action="store_true")
    p.set_defaults(fn=cmd_report)
    p = sub.add_parser("prompts")
    p.add_argument("trace"), p.add_argument("--gib", default="16,20,24"), p.add_argument("--chunk", default="4096,8192,16384")
    p.set_defaults(fn=cmd_prompts)
    p = sub.add_parser("ahead")
    p.add_argument("trace"), p.add_argument("inputs"), p.add_argument("model")
    p.add_argument("--gib", default="20"), p.add_argument("--gate", default="gate.weight"), p.add_argument("--bias", default="router_biases")
    p.set_defaults(fn=cmd_ahead)
    a = ap.parse_args()
    a.fn(a)
