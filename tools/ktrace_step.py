# ktrace_step.py - reads a lab/ktrace CSV of a program that runs decode steps as CUDA graphs (nano_rows) and prints,
# per kind of kernel, what it adds to a step's span: count, time, exclusive time (its end minus the latest end of the
# kernels that started before it: what it adds under PDL and graph branches), idle gaps, registers and grid.
# Run: python -I tools\ktrace_step.py trace.csv [--kernels N] [--top 40] [--by node] [--steps first,last]
#   --kernels N: the steps are the graph launches with N kernels (default: the most common count above 100)
#   --by node: one line per graph position instead of per kernel name (for chains: who waits on whom)
import argparse
import collections
import csv
import statistics
import sys


def short(name):
    """The identifier path of an Itanium-mangled name (template arguments left out), else the name as it is."""
    if not name.startswith("_Z"):
        return name
    s, i, parts = name, 2, []
    nested = i < len(s) and s[i] == "N"
    if nested:
        i += 1
        while i < len(s) and s[i] in "rVKL":
            i += 1
    while i < len(s) and s[i].isdigit():
        j = i
        while j < len(s) and s[j].isdigit():
            j += 1
        n = int(s[i:j])
        parts.append(s[j:j + n])
        i = j + n
        if not nested:
            break
        if i < len(s) and s[i] == "I":   # template arguments: skip to the matching E
            depth, i = 1, i + 1
            while i < len(s) and depth:
                if s[i] == "I":
                    depth += 1
                elif s[i] == "E":
                    depth -= 1
                i += 1
        if i >= len(s) or s[i] == "E":
            break
    parts = [p for p in parts if p not in ("fp4", "_GLOBAL__N_1")]
    return "::".join(parts) if parts else name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--kernels", type=int, default=0)
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--by", default="name", choices=["name", "node"])
    ap.add_argument("--steps", default="", help="first,last index of the matching steps to use (python slice)")
    a = ap.parse_args()

    groups = collections.defaultdict(list)
    with open(a.csv, newline="") as f:
        for r in csv.DictReader(f):
            try:
                k = dict(start=int(r["start"]), end=int(r["end"]), node=int(r["node"]), grid=int(r["gx"]) * int(r["gy"]) * int(r["gz"]),
                         bx=int(r["bx"]), regs=int(r.get("regs", 0) or 0), smem=int(r.get("smem", 0) or 0), name=short(r["name"]))
            except (ValueError, KeyError):
                continue
            if k["end"] <= k["start"]:
                continue
            groups[int(r["corr"])].append(k)
    counts = collections.Counter(len(g) for g in groups.values() if len(g) > 100)
    if not counts:
        sys.exit("no graph launch with more than 100 kernels in the trace")
    want = a.kernels or counts.most_common(1)[0][0]
    steps = [sorted(g, key=lambda k: k["start"]) for c, g in sorted(groups.items()) if len(g) == want]
    if a.steps:
        lo, hi = (int(x) for x in a.steps.split(","))
        steps = steps[lo:hi]
    print(f"kernel counts of graph launches (> 100 kernels): {dict(counts.most_common(8))}; using {len(steps)} steps of {want} kernels")
    if not steps:
        sys.exit(1)

    spans, busy, idle = [], [], []
    per = collections.defaultdict(lambda: dict(n=0, dur=[], exc=[], gap=[], regs=set(), grid=set(), bx=set(), smem=set()))
    for st in steps:
        t0, last = st[0]["start"], st[0]["start"]
        spans.append((max(k["end"] for k in st) - t0) / 1e3)
        acc = collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0])
        idle_ns = 0
        for i, k in enumerate(st):
            exc = max(0, k["end"] - max(k["start"], last))
            gap = max(0, k["start"] - last)
            idle_ns += gap
            last = max(last, k["end"])
            key = k["name"] if a.by == "name" else f"{i:4d} {k['name']}"
            e = acc[key]
            e[0] += 1
            e[1] += (k["end"] - k["start"]) / 1e3
            e[2] += exc / 1e3
            e[3] += gap / 1e3
            p = per[key]
            p["regs"].add(k["regs"]), p["grid"].add(k["grid"]), p["bx"].add(k["bx"]), p["smem"].add(k["smem"])
        idle.append(idle_ns / 1e3)
        for key, (n, d, x, g) in acc.items():
            p = per[key]
            p["n"] = n
            p["dur"].append(d), p["exc"].append(x), p["gap"].append(g)
    med = statistics.median
    print(f"step span median {med(spans):.1f} us (min {min(spans):.1f}, max {max(spans):.1f}); idle gaps inside a step median {med(idle):.1f} us")
    rows = sorted(per.items(), key=lambda kv: -med(kv[1]["exc"]))
    if a.by == "node":
        rows = sorted(per.items())
    tot_exc = sum(med(p["exc"]) for _, p in per.items())
    print(f"{'kernel':60s} {'per step':>8s} {'time us':>9s} {'excl us':>9s} {'excl/call':>9s} {'gap us':>8s} {'regs':>9s} {'grid':>13s} {'thr':>5s} {'smem':>11s}")
    for key, p in rows[:a.top] if a.by == "name" else rows:
        def rng(sv):
            lo, hi = min(sv), max(sv)
            return f"{lo}" if lo == hi else f"{lo}-{hi}"
        print(f"{key[:60]:60s} {p['n']:8d} {med(p['dur']):9.1f} {med(p['exc']):9.1f} {med(p['exc']) / max(1, p['n']):9.2f} {med(p['gap']):8.1f} "
              f"{rng(p['regs']):>9s} {rng(p['grid']):>13s} {rng(p['bx']):>5s} {rng(p['smem']):>11s}")
    print(f"sum of the medians of exclusive time {tot_exc:.1f} us (+ idle {med(idle):.1f}) against the span {med(spans):.1f}")


if __name__ == "__main__":
    main()
