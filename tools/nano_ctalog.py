# nano_ctalog.py - reads the CTA records of nano_rows --ctalog (src/kern/prod/ctalog.h: SM, start and end of every CTA
# of the product kernels in one decode step) and prints how each kernel's CTAs spread over the SMs: per kind of launch
# the time from its first PDL wait release to its last CTA's end ("work"), the CTAs per SM (min / max), SMs left empty
# and the most CTAs one SM held at once (min / max over the SMs). "tail": the time at a launch's end in which fewer
# than half of its usual number of CTAs still run (half-empty waves, lever 45/6), from the last moment at least half
# ran to its last CTA's end; "sum tail" adds it over the launches of a kind.
# Run: python -I tools\nano_ctalog.py <records.bin> [--launches 1]
import sys
from collections import defaultdict

import numpy as np

REC = np.dtype([("tu", "<u4"), ("sm", "<u4"), ("block", "<u4"), ("grid", "<u4"), ("threads", "<u4"), ("tag", "<u4"),
                ("t0", "<u8"), ("tw", "<u8"), ("t1", "<u8")])
UNITS = {1: "prod", 2: "k8", 3: "experts", 4: "sparse"}


def kind_name(tu, tag, grid, threads):
    if tu == 4:
        return f"sparse {'w2 units' if tag == 1 else 'parts'} g{grid}x{threads}"
    fmt = {0: "bf16", 1: "nvfp4", 2: "k8"}.get((tag >> 24) & 15, "?")
    return f"{UNITS.get(tu, tu)} {fmt} K{tag & 0xFFFFFF} nt{tag >> 28} g{grid}x{threads}"


def peak(iv):
    ev = sorted([(a, 1) for a, _ in iv] + [(b, -1) for _, b in iv])
    c = m = 0
    for _, d in ev:
        c += d
        m = max(m, c)
    return m


def tail_us(recs, tw):
    """Time from the last moment at least half the launch's median concurrency ran to its last CTA's end (us)."""
    ev = sorted([(max(int(x["tw"]) or int(x["t0"]), tw), 1) for x in recs] + [(int(x["t1"]), -1) for x in recs])
    c, t_prev, segs = 0, ev[0][0], []
    for t, d in ev:
        if t > t_prev:
            segs.append((t_prev, t, c))
        c += d
        t_prev = t
    if not segs:
        return 0.0
    # the median concurrency over time
    tot = sum(b - a for a, b, _ in segs)
    acc, med = 0, 0
    for a, b, k in sorted(segs, key=lambda s: s[2]):
        acc += b - a
        if acc >= tot / 2:
            med = k
            break
    half = max(1, med / 2)
    last = segs[0][0]
    for a, b, k in segs:
        if k >= half:
            last = b
    return (segs[-1][1] - last) / 1e3


def main():
    r = np.fromfile(sys.argv[1], dtype=REC)
    show = "--launches" in sys.argv
    r = r[np.argsort(r["t0"], kind="stable")]
    t00 = int(r["t0"][0])
    sms = sorted(set(int(x) for x in r["sm"]))
    nsm = 48
    # split into launches: per kind, a launch ends when it has its grid of CTAs or a block id repeats
    open_l, launches = {}, []
    for x in r:
        key = (int(x["tu"]), int(x["tag"]), int(x["grid"]), int(x["threads"]))
        L = open_l.get(key)
        if L is None or int(x["block"]) in L["blocks"] or len(L["blocks"]) >= key[2]:
            L = {"key": key, "blocks": set(), "recs": []}
            open_l[key] = L
            launches.append(L)
        L["blocks"].add(int(x["block"]))
        L["recs"].append(x)
    print(f"{len(r)} CTAs, {len(launches)} launches, SM ids seen {len(sms)} ({sms[0]}..{sms[-1]}), "
          f"span {(int(r['t1'].max()) - t00) / 1e3:.0f} us")
    kinds = defaultdict(list)
    for L in launches:
        recs = L["recs"]
        t0 = min(int(x["t0"]) for x in recs)
        t1 = max(int(x["t1"]) for x in recs)
        tws = [int(x["tw"]) for x in recs if int(x["tw"])]
        tw = min(tws) if tws else t0
        per = defaultdict(list)
        for x in recs:
            per[int(x["sm"])].append((int(x["t0"]), max(int(x["t1"]), int(x["t0"]) + 1)))
        cnt = [len(per.get(s, [])) for s in range(nsm)]
        pk = [peak(per[s]) if s in per else 0 for s in range(nsm)]
        busy = [p for p in pk if p > 0]
        st = {"t0": (t0 - t00) / 1e3, "us": (t1 - t0) / 1e3, "work": (t1 - tw) / 1e3, "n": len(recs), "cmin": min(cnt), "cmax": max(cnt),
              "empty": cnt.count(0), "pmin": min(busy) if busy else 0, "pmax": max(pk),
              "first": sum(1 for x in recs if int(x["t0"]) - t0 < 2000), "tail": tail_us(recs, tw)}
        kinds[L["key"]].append(st)
        if show:
            print(f"  {st['t0']:9.1f} us {st['us']:7.1f} us work {st['work']:7.1f}  {kind_name(*L['key']):40s} CTAs {st['n']:5d} per SM "
                  f"{st['cmin']}-{st['cmax']} empty {st['empty']:2d} at once {st['pmin']}-{st['pmax']} in 2 us {st['first']} tail {st['tail']:.1f}")
    print(f"\n{'kind':44s} {'n':>4s} {'span us':>8s} {'work us':>8s} {'all work':>8s} {'CTAs':>6s} {'per SM':>9s} {'empty':>6s} "
          f"{'at once':>8s} {'first 2us':>9s} {'tail us':>8s} {'sum tail':>8s}")
    tot = ttot = 0.0
    for key, v in sorted(kinds.items(), key=lambda kv: -sum(s["work"] for s in kv[1])):
        us = sum(s["us"] for s in v)
        wk = sum(s["work"] for s in v)
        tot += wk
        tl = sum(s["tail"] for s in v)
        ttot += tl
        m = lambda f: sum(s[f] for s in v) / len(v)
        print(f"{kind_name(*key):44s} {len(v):4d} {us / len(v):8.1f} {wk / len(v):8.1f} {wk:8.0f} {m('n'):6.0f} "
              f"{m('cmin'):4.1f}-{m('cmax'):<4.1f} {m('empty'):6.1f} {m('pmin'):3.1f}-{m('pmax'):<4.1f} {m('first'):9.0f} "
              f"{tl / len(v):8.1f} {tl:8.0f}")
    print(f"sum of the instrumented launches' work (first wait release to last end): {tot / 1e3:.2f} ms, of it half-empty tails "
          f"{ttot / 1e3:.2f} ms")


if __name__ == "__main__":
    main()
