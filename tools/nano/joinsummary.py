# The table of tools/nano/joinbench.py's runs: per writer count and joiner length, per label (server options), the
# mean over passes of the joiner's first token and read speed, the writers' speed before and while it reads, their
# longest pause, and the tokens the writers lose to the join (their speed before it times the time to the joiner's
# first token, less what they wrote in it). Checks that the same run gave the same joiner answer under every label,
# and that each writer's replies agree as far as both go.
# Usage: python -I tools\nano\joinsummary.py <joinbench.json> [label order, joined with commas]
import json, sys
from collections import defaultdict

runs = json.load(open(sys.argv[1], encoding="utf-8"))
labels = sys.argv[2].split(",") if len(sys.argv) > 2 else sorted({r["label"] for r in runs}, key=lambda l: (len(l), l))

def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None

def f(x, d=0):
    return "-" if x is None else ("{:,.%df}" % d).format(x)

groups = defaultdict(list)
for r in runs:
    groups[(r["writers"], r["k"], r["label"])].append(r)

print("| writers | joiner | options | first token ms | joiner read tok/s | writers before | writers while read |"
      " longest pause ms | writer tokens lost | runs |")
print("|---|---|---|---|---|---|---|---|---|---|")
for w in sorted({r["writers"] for r in runs}):
    for k in sorted({r["k"] for r in runs}):
        for l in labels:
            g = groups.get((w, k, l))
            if not g:
                continue
            lost = mean([r["before"] * r["ttft_ms"] / 1000.0 - r["during"] * r["ttft_ms"] / 1000.0 for r in g
                         if r["during"] is not None])
            print("| %d | %dK (%s) | %s | %s | %s | %s | %s | %s | %s | %d |"
                  % (w, k, f(mean([r["prompt"] for r in g])), l, f(mean([r["ttft_ms"] for r in g])),
                     f(mean([r["read"] for r in g])), f(mean([r["before"] for r in g]), 1),
                     f(mean([r["during"] for r in g]), 1), f(mean([r["pause_max_ms"] for r in g])), f(lost),
                     len(g)))

# The same run (writers, length, pass) under every label: the joiner's answer
bad = 0
by_tag = defaultdict(dict)
for r in runs:
    by_tag[r["tag"]][r["label"]] = r["joiner"]
for tag, d in sorted(by_tag.items()):
    if len(set(d.values())) > 1:
        bad += 1
        print("joiner differs in %s: %s" % (tag, d))
print("joiner answers: %d runs, %d differ across labels" % (len(by_tag), bad))

# Each writer (same prompt and seed in every run with as many writers): its replies agree as far as both go
wbad = wn = 0
for w in sorted({r["writers"] for r in runs}):
    for i in range(w):
        texts = [r["writer_texts"][i] for r in runs if r["writers"] == w and len(r["writer_texts"]) > i]
        ref = max(texts, key=len)
        for t in texts:
            wn += 1
            if not ref.startswith(t):
                wbad += 1
                n = next((j for j, (a, b) in enumerate(zip(ref, t)) if a != b), min(len(ref), len(t)))
                print("writer %d of %d differs after %d characters" % (i, w, n))
print("writer replies: %d compared, %d differ" % (wn, wbad))
