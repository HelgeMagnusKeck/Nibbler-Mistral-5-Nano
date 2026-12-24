# A long prompt joining while other requests write (lever 22, --prompt-budget): W writers stream code, and once all
# write, one more request brings a prompt of N tokens (source files of this repo, read fresh: no cached prefix).
# Measured: the joiner's time to first token and read speed, the writers' tokens per second in the 3 s before it and
# while it reads (sent to first token), and their longest pause between two streamed chunks in that time. Each run
# names its prompts by its own words only (writers, length, pass), so the answers of the same run on servers started
# with other options can be compared: the joiner's answer and the writers' common start should be the same.
# Usage: python -I tools\nano\joinbench.py <port> <label> <out.json> [--writers 1,3,7] [--lengths 2,8,32] [--pass N]
# One server per label (started by the caller, e.g. once per --prompt-budget); tools/nano/joinsummary.py makes the table.
import argparse, hashlib, json, os, threading, time, urllib.request

ap = argparse.ArgumentParser(description="Writers' speed against a joining long prompt's first token (see the head).")
ap.add_argument("port", type=int)
ap.add_argument("label", help="what the server runs with, e.g. budget1024 (the runs are kept under it)")
ap.add_argument("out", help="results as JSON; runs are added to what is there")
ap.add_argument("--writers", default="1,3,7")
ap.add_argument("--lengths", default="2,8,32", help="the joiner's prompt in K tokens")
ap.add_argument("--pass", dest="pass_", type=int, default=1)
ap.add_argument("--warm", type=float, default=3.0, help="seconds all writers write before the joiner is sent")
args = ap.parse_args()

root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
source = ""
for f in ("src/nano/engine.cpp", "src/server/generate.cpp", "src/server/server.cpp", "src/nano/forward.cpp",
          "src/server/writers.cpp", "src/server/main.cpp"):
    p = os.path.join(root, f)
    if os.path.exists(p):
        source += "\n// ---- " + f + "\n" + open(p, encoding="utf-8", errors="replace").read().replace("\r", "")

def joiner_text(k):
    chars = k * 1024 * 36 // 10   # about 3.6 characters a token in this code; the server's count is reported
    t = source
    while len(t) < chars:
        t += source
    return t[:chars]

TASKS = [
    "Write a header-only C++20 class template: a thread-safe LRU cache whose entries also expire after a TTL "
    "(std::chrono). Include doc comments, then a few GoogleTest tests.",
    "Write a C# 12 class: a thread-safe LRU cache whose entries also expire after a TTL (TimeProvider). Include XML doc "
    "comments, then a few xUnit tests.",
    "Write an ES2023 JavaScript module for Node 22: an LRU cache whose entries also expire after a TTL, with "
    "getOrLoad(key, loader) that runs the loader only once for concurrent calls. Include JSDoc comments, then tests.",
    "Write a Python 3.12 module: a token-bucket rate limiter for asyncio with per-key buckets, typed, with docstrings, "
    "then pytest tests.",
    "Write a Rust module: a bounded multi-producer multi-consumer queue on Mutex and Condvar with try_push, push, "
    "pop_timeout, documented, then unit tests.",
    "Write a Go package: an HTTP middleware that limits requests per client IP with a sliding window, documented, "
    "then table-driven tests.",
    "Write a TypeScript 5 module: a typed event emitter with once, off, wildcard listeners and async iteration over "
    "events, with TSDoc comments, then vitest tests.",
]

def body(messages, max_tokens, seed):
    return {"messages": messages, "max_tokens": max_tokens, "seed": seed, "cache_prompt": False, "stream": True,
            "timings_per_token": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}

class Stream:
    """One streamed request: every chunk's arrival with the server's running count of written tokens."""
    def __init__(self, b):
        self.b, self.sent, self.first, self.points, self.text = b, None, None, [], ""
        self.timings, self.err, self.resp, self.stop = None, None, None, False
        self.th = threading.Thread(target=self.run, daemon=True)
    def run(self):
        req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % args.port,
                                     data=json.dumps(self.b).encode(), headers={"Content-Type": "application/json"})
        self.sent = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                self.resp = r
                for line in r:
                    if self.stop: break
                    line = line.strip()
                    if not line.startswith(b"data:") or line == b"data: [DONE]": continue
                    d = json.loads(line[5:])
                    if "error" in d: self.err = str(d["error"]); continue
                    now = time.perf_counter()
                    t = d.get("timings")
                    ch = d.get("choices") or []
                    txt = ((ch[0].get("delta") or {}).get("content") or "") if ch else ""
                    if txt:
                        self.text += txt
                        if self.first is None: self.first = now
                    if t and t.get("predicted_n", 0) > 0:
                        self.timings = t
                        self.points.append((now, t["predicted_n"]))
        except Exception as e:
            if not self.stop: self.err = repr(e)
    def start(self): self.th.start(); return self
    def close(self):
        self.stop = True
        try:
            if self.resp is not None: self.resp.close()   # the server sees the connection go and cancels
        except Exception:
            pass
    def count_at(self, t):
        n = 0
        for at, c in self.points:
            if at > t: break
            n = c
        return n
    def longest_pause(self, a, b):
        ts = [a] + [at for at, _ in self.points if a < at < b] + [b]
        return max(y - x for x, y in zip(ts, ts[1:]))

def run(w, k):
    tag = "w%d-%dk-p%d" % (w, k, args.pass_)
    writers = [Stream(body([{"role": "user", "content": TASKS[i % len(TASKS)]}], 4096, 42 + i)).start() for i in range(w)]
    t0 = time.perf_counter()
    while any(len(s.points) == 0 and s.err is None for s in writers) and time.perf_counter() - t0 < 60:
        time.sleep(0.01)
    time.sleep(args.warm)
    j = Stream(body([{"role": "user", "content": "Run %s.\n\n```cpp\n%s\n```\n\nIn one sentence: what does this code "
                      "do?" % (tag, joiner_text(k))}], 32, 7))
    j.start()
    while j.sent is None: time.sleep(0.001)
    while j.first is None and j.err is None and j.th.is_alive(): time.sleep(0.002)
    t_send, t_first = j.sent, j.first or time.perf_counter()
    j.th.join(120)
    t_done = time.perf_counter()
    time.sleep(1.0)
    for s in writers: s.close()
    for s in writers: s.th.join(30)
    win = t_first - t_send
    before = sum(s.count_at(t_send) - s.count_at(t_send - args.warm) for s in writers) / args.warm
    during = sum(s.count_at(t_first) - s.count_at(t_send) for s in writers) / win if win > 0 else None
    pauses = sorted(s.longest_pause(t_send, t_first) for s in writers)
    alive = sum(1 for s in writers if s.points and s.points[-1][0] >= t_first)
    rec = {"label": args.label, "tag": tag, "writers": w, "k": k, "pass": args.pass_,
           "ttft_ms": win * 1000.0, "prompt": (j.timings or {}).get("prompt_n"),
           "read": (j.timings or {}).get("prompt_per_second"), "before": before, "during": during,
           "pause_max_ms": pauses[-1] * 1000.0, "pause_median_ms": pauses[len(pauses) // 2] * 1000.0,
           "writers_alive": alive, "joiner": hashlib.sha256(j.text.encode()).hexdigest()[:16],
           "done_ms": (t_done - t_send) * 1000.0,
           # every writer's chunks: ms after the joiner was sent, written tokens so far (any window can be counted)
           "points": [[[round((at - t_send) * 1000.0, 1), c] for at, c in s.points] for s in writers],
           "writer_texts": [s.text for s in writers],
           "errors": [x for x in [j.err] + [s.err for s in writers] if x]}
    print("%-12s %-14s first token %7.0f ms  read %6s tok/s (%s)  writers %6.1f -> %6s tok/s  pause max %5.0f ms"
          "  med %5.0f  alive %d/%d  joiner %s%s"
          % (args.label, tag, rec["ttft_ms"], "%.0f" % rec["read"] if rec["read"] else "-", rec["prompt"], before,
             "%.1f" % during if during is not None else "-", rec["pause_max_ms"], rec["pause_median_ms"], alive, w,
             rec["joiner"], ("  ERR " + rec["errors"][0][:100]) if rec["errors"] else ""), flush=True)
    time.sleep(2.0)
    return rec

results = []
if os.path.exists(args.out):
    results = json.load(open(args.out, encoding="utf-8"))
for w in [int(x) for x in args.writers.split(",")]:
    for k in [int(x) for x in args.lengths.split(",")]:
        results.append(run(w, k))
        json.dump(results, open(args.out, "w", encoding="utf-8"), indent=1)
