# copy_model.py - lever 15's copy-run study (src/nano/README.md "Wide copy windows"): reads NIBBLER_NANO_ROUNDS traces
# (the engine's line per writing slot and round) and prints per request the decode time, the round costs by window
# width and the copy runs; then reprices the same runs with other window widths from step costs by rows (nano_rows).
# Run: python -I tools/nano/copy_model.py [--before FILE] [--after FILE] TRACE [TRACE ...]
#      FILE: lines "rows<TAB>ms" (step wall time by rows); default: the nano_rows tables below.
import collections
import statistics
import sys

# nano_rows, the App's formats (trunk8, head8, head screen, kv8, moe_sparse, mtp 1), one slot, graph medians
# (2026-12-23): before = K8 products of 33..64 rows as 32-row passes, after = on the int8 tiles from 33 rows.
STEPS_BEFORE = {1: 17.05, 2: 19.15, 3: 20.65, 4: 23.60, 5: 24.12, 8: 27.57, 9: 29.00, 16: 37.98, 17: 38.92,
                31: 50.40, 32: 53.07, 33: 66.92, 48: 78.59, 64: 90.82, 65: 80.32, 96: 98.79, 128: 110.60}
STEPS_AFTER = {1: 17.05, 2: 19.15, 3: 20.65, 4: 23.60, 5: 24.12, 8: 27.57, 9: 29.00, 16: 37.98, 17: 38.92,
               31: 50.40, 32: 52.98, 33: 59.06, 48: 68.89, 64: 79.75, 96: 98.79, 127: 112.16, 128: 110.95}


def load(path):
    rows = []
    with open(path) as f:
        head = f.readline().rstrip("\n").split("\t")
        for line in f:
            v = line.rstrip("\n").split("\t")
            if len(v) == len(head):
                d = dict(zip(head, v))
                rows.append({k: float(x) if k in ("round_ms", "step_ms") else int(x) for k, x in d.items()})
    return rows


def by_request(rows):
    out = collections.defaultdict(list)
    for r in rows:
        if r["kept"] >= 0:   # -1: the request ended in that round (its tokens are not in the line)
            out[r["request"]].append(r)
    return out


def runs_of(rs):
    """Copy runs in tokens: consecutive copy rounds that kept the whole window (its drafts and its own token) add up;
    the round that keeps less ends the run with what it wrote; a round without a copy window ends it too."""
    runs, cur = [], 0
    for r in rs:
        if r["copy_d"] > 0:
            cur += r["kept"]
            if r["kept"] - 1 < r["copy_d"]:
                runs.append(cur)
                cur = 0
        else:
            if cur:
                runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    return runs


def interp(table, n):
    ks = sorted(table)
    if n <= ks[0]:
        return table[ks[0]]
    for a, b in zip(ks, ks[1:]):
        if a <= n <= b:
            return table[a] + (table[b] - table[a]) * (n - a) / (b - a)
    return table[ks[-1]] + (table[ks[-1]] - table[ks[-2]]) * (n - ks[-1]) / (ks[-1] - ks[-2])


def price_run(T, widths, cost, extra):
    """ms to write a copy run of T tokens with windows of `widths` drafts (the last one repeats): a window of D drafts
    costs cost(D + 1) + extra and writes up to D + 1 tokens; the one the run ends in writes what is left. A fixed
    schedule that does not know T, as the engine does not."""
    left, t, i = T, 0.0, 0
    while left > 0:
        D = widths[min(i, len(widths) - 1)]
        t += cost(D + 1) + extra
        left -= min(D + 1, left)
        i += 1
    return t


def read_table(path):
    t = {}
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) >= 2 and p[0].isdigit():
                t[int(p[0])] = float(p[1])
    return t


def main(argv):
    before, after, traces = STEPS_BEFORE, STEPS_AFTER, []
    i = 0
    while i < len(argv):
        if argv[i] == "--before" and i + 1 < len(argv):
            before, i = read_table(argv[i + 1]), i + 2
        elif argv[i] == "--after" and i + 1 < len(argv):
            after, i = read_table(argv[i + 1]), i + 2
        else:
            traces.append(argv[i])
            i += 1
    if not traces:
        print("usage: copy_model.py [--before FILE] [--after FILE] TRACE [TRACE ...]")
        return 1
    c_before = lambda n: interp(before, n)
    c_after = lambda n: interp(after, n)
    policies = [("2,4,8,16,32 (before)", [2, 4, 8, 16, 32], c_before),
                ("2,4,8,16,32 + K8 tiles", [2, 4, 8, 16, 32], c_after),
                ("3,7,15,31", [3, 7, 15, 31], c_after),
                ("3,7,15,31,63", [3, 7, 15, 31, 63], c_after),
                ("3,7,15,31,127", [3, 7, 15, 31, 127], c_after),
                ("3,7,15,127", [3, 7, 15, 127], c_after)]
    for path in traces:
        rows = load(path)
        reqs = by_request(rows)
        print(f"== {path}: {len(rows)} slot-rounds, {len(reqs)} requests")
        print("request  tokens  rounds      ms   tok/s  copy rounds  copy tokens  copy ms  copy %")
        all_runs, tot = [], [0, 0.0, 0.0]
        for req, rs in sorted(reqs.items()):
            tok, ms = sum(r["kept"] for r in rs), sum(r["round_ms"] for r in rs)
            cr = [r for r in rs if r["copy_d"] > 0]
            cms = sum(r["round_ms"] for r in cr)
            tot[0] += tok
            tot[1] += ms
            tot[2] += cms
            all_runs += runs_of(rs)
            print(f"{req:7} {tok:7} {len(rs):7} {ms:7.0f} {tok / ms * 1000:7.1f} {len(cr):12} {sum(r['kept'] for r in cr):12} "
                  f"{cms:8.0f} {cms / ms * 100:6.1f}")
        print(f"    all {tot[0]:7} {'':7} {tot[1]:7.0f} {tot[0] / tot[1] * 1000:7.1f} {'':12} {'':12} {tot[2]:8.0f} {tot[2] / tot[1] * 100:6.1f}")
        # round costs by window (one writing slot)
        widths = collections.defaultdict(list)
        for r in rows:
            if r["slots"] == 1:
                widths[r["copy_d"]].append(r)
        print("drafts  rounds  step ms  round ms  outside  tokens  kept whole  tokens/ms   (medians; one writing slot)")
        for d in sorted(widths):
            rs = widths[d]
            kk = [r for r in rs if r["kept"] >= 0]
            whole = sum(1 for r in rs if r["kept"] - 1 == d) / len(rs) * 100 if d else 0.0
            print(f"{d:6} {len(rs):7} {statistics.median(r['step_ms'] for r in rs):8.2f} {statistics.median(r['round_ms'] for r in rs):9.2f} "
                  f"{statistics.median(r['round_ms'] - r['step_ms'] for r in rs):8.2f} {statistics.mean(r['kept'] for r in kk):7.1f} "
                  f"{whole:10.0f}% {sum(r['kept'] for r in kk) / sum(r['round_ms'] for r in kk):10.3f}")
        if not all_runs:
            continue
        runs = sorted(all_runs)
        n, total = len(runs), sum(runs)
        q = lambda f: runs[min(n - 1, int(f * n))]
        print(f"copy runs: {n}, {total} tokens; median {q(0.5)}, p75 {q(0.75)}, p90 {q(0.9)}, longest {runs[-1]}")
        for lim in (16, 32, 64, 128, 256):
            print(f"  runs of {lim:3}+ tokens: {sum(1 for L in runs if L >= lim):4}, {sum(L for L in runs if L >= lim) / total * 100:5.1f} % of the run tokens")
        # the same runs repriced: per request, the measured time outside copy rounds plus its copy rounds scaled by
        # the modelled cost against the first policy's
        print("modelled tok/s per request (copy rounds repriced, the rest as measured):")
        print("request " + "".join(f"{name:>26}" for name, _, _ in policies))
        sums = [0.0] * len(policies)
        for req, rs in sorted(reqs.items()):
            tok, ms = sum(r["kept"] for r in rs), sum(r["round_ms"] for r in rs)
            cr = [r for r in rs if r["copy_d"] > 0]
            cms = sum(r["round_ms"] for r in cr)
            extra = statistics.median(r["round_ms"] - r["step_ms"] for r in cr) if cr else 0.0
            rr = runs_of(rs)
            base = sum(price_run(L, policies[0][1], policies[0][2], extra) for L in rr) or 1.0
            cells = ""
            for k, (_, w, c) in enumerate(policies):
                whole = ms - cms + cms * sum(price_run(L, w, c, extra) for L in rr) / base
                sums[k] += whole
                cells += f"{tok / whole * 1000:15.1f} ({ms / whole * 100 - 100:+5.1f} %)"
            print(f"{req:7} {cells}")
        print("    all " + "".join(f"{tot[0] / s * 1000:15.1f} ({tot[1] / s * 100 - 100:+5.1f} %)" for s in sums))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
