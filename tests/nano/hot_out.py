"""Ranks the MTP drafts' hot ids by the model's own output (src/nano README "MTP hot ids from the model's output").

The drafts score only K hot ids (ForwardOptions::mtp_hot, forward.cpp: the ranking, then ascending ids). The first
ranking (tests/nano/hot_vocab.py) counted this repo's public text; this one counts what the model itself writes.

  gen    sends every prompt of a file (tests/nano/hot_prompts_build.txt) to a running server, greedy and sampled (the
         server's default sampling, a seed per request), and stores each answer's thinking and text and their token ids
         (the server's /tokenize) as JSON lines.
  rank   counts the ids of one or more gen files and writes the ranking: ids seen at least --min-count times by count,
         then the earlier ranking (src/nano/hot_vocab_text.inc, tests/nano/hot_vocab.py) for the rest. --bin: int32 ids for NIBBLER_NANO_HOT_ORDER;
         --inc: the C list the engine compiles in (src/nano/hot_vocab.inc).
  cover  how many of the tokens in gen files (answers to held-out prompts) fall into the engine's hot set of K ids
         for each ranking given (the .inc or .bin files), at several K.

Usage (from the repo root, always with -I):
  python -I tests/nano/hot_out.py gen --port 8099 --prompts tests/nano/hot_prompts_build.txt --out out.jsonl
         [--modes greedy,sampled] [--max-tokens 1200] [--conc 8]
  python -I tests/nano/hot_out.py rank greedy.jsonl sampled.jsonl [--min-count 1] [--bin order.bin] [--inc src/nano/hot_vocab.inc]
  python -I tests/nano/hot_out.py cover eval.jsonl --orders src/nano/hot_vocab_text.inc order.bin [--sizes 24576,32768,40960]
"""

import argparse
import collections
import concurrent.futures
import json
import os
import re
import struct
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VOCAB = 262144
BASE = os.path.join(ROOT, "src", "nano", "hot_vocab_text.inc")   # tests/nano/hot_vocab.py's ranking


def read_prompts(path):
    with open(path, encoding="utf-8") as f:
        return [ln.rstrip() for ln in f if ln.strip() and not ln.startswith("#")]


def post(port, path, body, timeout=900):
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def gen(a):
    prompts = read_prompts(a.prompts)
    jobs = [(i, p, m) for m in a.modes.split(",") for i, p in enumerate(prompts)]

    def one(job):
        i, p, m = job
        body = {"messages": [{"role": "user", "content": p}], "max_tokens": a.max_tokens, "seed": 1000 + i,
                "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}
        if m == "greedy":
            body["temperature"] = 0
        r = post(a.port, "/v1/chat/completions", body)
        msg = r["choices"][0]["message"]
        think, text = msg.get("reasoning_content") or "", msg.get("content") or ""
        ids = []
        for t in (think, text):   # the thinking the server splits off is written by the model too
            if t:
                ids += post(a.port, "/tokenize", {"content": t, "parse_special": False})["tokens"]
        return {"prompt": i, "mode": m, "think": think, "text": text, "ids": ids}

    n = 0
    with open(a.out, "w", encoding="utf-8", newline="\n") as out, concurrent.futures.ThreadPoolExecutor(a.conc) as ex:
        for rec in ex.map(one, jobs):
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += len(rec["ids"])
    print("%d answers, %d tokens -> %s" % (len(jobs), n, a.out))


def load_ids(paths):
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for ln in f:
                yield json.loads(ln)["ids"]


def read_order(path):
    if path.endswith(".bin"):
        with open(path, "rb") as f:
            b = f.read()
        return list(struct.unpack("<%di" % (len(b) // 4), b))
    with open(path, encoding="utf-8") as f:
        return [int(x) for ln in f if not ln.startswith("//") for x in re.findall(r"-?\d+", ln)]


def hot_set(order, k):
    """The engine's set (forward.cpp): the ranking, then ascending ids, k distinct."""
    k = (k + 15) // 16 * 16
    seen, out = set(), []
    for i in order:
        if len(out) == k:
            break
        if 0 <= i < VOCAB and i not in seen:
            seen.add(i), out.append(i)
    i = 0
    while len(out) < k:
        if i not in seen:
            seen.add(i), out.append(i)
        i += 1
    return seen


def rank(a):
    counts = collections.Counter()
    total = 0
    for ids in load_ids(a.files):
        counts.update(ids)
        total += len(ids)
    old = read_order(BASE)
    ranked = sorted((i for i, c in counts.items() if c >= a.min_count), key=lambda i: (-counts[i], i))
    seen = set(ranked)
    order = ranked + [i for i in old if i not in seen]
    print("%d tokens, %d distinct ids, %d seen at least %d times; then %d of the earlier ranking -> %d ids"
          % (total, len(counts), len(ranked), a.min_count, len(order) - len(ranked), len(order)))
    if a.bin:
        with open(a.bin, "wb") as f:
            f.write(struct.pack("<%di" % len(order), *order))
        print("-> " + a.bin)
    if a.inc:
        with open(a.inc, "w", encoding="utf-8", newline="\n") as out:
            out.write("// generated by tests/nano/hot_out.py: Nano token ids by count in %d tokens the model wrote for "
                      "tests/nano/hot_prompts_build.txt (greedy and sampled; %d ids seen %d times or more), then the "
                      "ranking of tests/nano/hot_vocab.py (%d ids)\n" % (total, len(ranked), a.min_count, len(order)))
            for k in range(0, len(order), 16):
                out.write(",".join(str(i) for i in order[k:k + 16]) + ",\n")
        print("-> " + a.inc)


def cover(a):
    data = list(load_ids(a.files))
    total = sum(len(x) for x in data)
    sizes = [int(s) for s in a.sizes.split(",")]
    print("%d tokens in %d answers" % (total, len(data)))
    print("%-48s" % "ranking" + "".join("%10d" % k for k in sizes))
    for o in a.orders:
        order = read_order(o)
        row = []
        for k in sizes:
            s = hot_set(order, k)
            row.append(100.0 * sum(1 for ids in data for i in ids if i in s) / total)
        print("%-48s" % os.path.basename(o)[:48] + "".join("%9.2f%%" % c for c in row))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--port", type=int, required=True)
    g.add_argument("--prompts", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--modes", default="greedy,sampled")
    g.add_argument("--max-tokens", type=int, default=1200)
    g.add_argument("--conc", type=int, default=8)
    r = sub.add_parser("rank")
    r.add_argument("files", nargs="+")
    r.add_argument("--min-count", type=int, default=1)
    r.add_argument("--bin")
    r.add_argument("--inc")
    c = sub.add_parser("cover")
    c.add_argument("files", nargs="+")
    c.add_argument("--orders", nargs="+", required=True)
    c.add_argument("--sizes", default="24576,32768,40960")
    a = ap.parse_args()
    {"gen": gen, "rank": rank, "cover": cover}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
