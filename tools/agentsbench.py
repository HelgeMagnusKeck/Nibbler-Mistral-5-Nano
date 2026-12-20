# Many coding agents against one running server (docs/linux.md "Many agents, long contexts"): N conversations at once,
# each turn appends a tool-result-like block of real text (this repository's source and docs, a different stretch per
# agent) and asks for a short answer, until every conversation has reached the target length. Measures what an agent
# user feels: the whole run, time to first token per turn (mean, p50, p90), turn time, tokens per second over the run,
# and how much of each prompt the server's cache supplied (usage.prompt_tokens_details.cached_tokens), with the
# server's own cache counters (/metrics engine.cache) before and after when it has them.
# Stdlib only. Usage:
#   python -I tools\agentsbench.py --port 8090 [--agents 8] [--target-tokens 98304] [--turn-tokens 6000]
#          [--answer-tokens 200] [--out result.json] [--label A]
import argparse, json, os, statistics, sys, threading, time, urllib.request

ap = argparse.ArgumentParser(description="N synthetic coding agents with growing conversations (see the file's head).")
ap.add_argument("--port", type=int, required=True, help="the server's port")
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--api-key", default="", help="sent as a bearer token when given")
ap.add_argument("--agents", type=int, default=8, help="conversations at once (default 8)")
ap.add_argument("--target-tokens", type=int, default=98304, help="a conversation ends once its prompt reaches this")
ap.add_argument("--turn-tokens", type=int, default=6000, help="tokens of tool result appended per turn (about)")
ap.add_argument("--first-tokens", type=int, default=0, help="tokens of the first turn's file (default: --turn-tokens)")
ap.add_argument("--answer-tokens", type=int, default=200, help="max_tokens of each answer (asked for about 2/3 of it)")
ap.add_argument("--stagger", type=float, default=0.5, help="seconds between the agents' starts")
ap.add_argument("--think", action="store_true", help="let the model think (default: enable_thinking false)")
ap.add_argument("--timeout", type=float, default=1800, help="seconds one request may take")
ap.add_argument("--label", default="", help="a name for this run in the output")
ap.add_argument("--out", default="", help="the results as JSON (every turn)")
ap.add_argument("--quiet", action="store_true", help="no line per turn")
args = ap.parse_args()

BASE = "http://%s:%d" % (args.host, args.port)
HEADERS = {"Content-Type": "application/json"}
if args.api_key:
    HEADERS["Authorization"] = "Bearer " + args.api_key

# ---- the text the tools "return": this repository's own files, in path order, as one long string ------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
files = []
for top in ("src", "docs", "tools", "tests"):
    for d, dirs, names in os.walk(os.path.join(ROOT, top)):
        dirs.sort()
        for n in sorted(names):
            if os.path.splitext(n)[1] in (".cpp", ".h", ".cu", ".cuh", ".md", ".py", ".ps1", ".sh"):
                p = os.path.join(d, n)
                try:
                    if os.path.getsize(p) < 400_000:
                        files.append((os.path.relpath(p, ROOT).replace("\\", "/"), open(p, encoding="utf-8", errors="replace").read()))
                except OSError:
                    pass
if not files:
    sys.exit("agentsbench: no source files found under " + ROOT)
total_chars = sum(len(t) for _, t in files)

class Reader:
    """Walks the files from a start offset (each agent its own stretch), handing out pieces of about n characters."""
    def __init__(self, start_frac):
        self.i, self.pos = 0, 0
        skip = int(total_chars * start_frac)
        while skip >= len(files[self.i][1]):
            skip -= len(files[self.i][1]); self.i = (self.i + 1) % len(files)
        self.pos = skip
    def take(self, n):
        parts = []
        while n > 0:
            path, text = files[self.i]
            piece = text[self.pos:self.pos + n]
            parts.append((path, piece))
            n -= len(piece); self.pos += len(piece)
            if self.pos >= len(text):
                self.i, self.pos = (self.i + 1) % len(files), 0
        return parts

SYSTEM = ("You are a coding agent working in a C++/CUDA repository. You read files with your tools and report what "
          "you found. Keep every answer short and concrete: what the code does, what matters for the task, and which "
          "file to read next. Do not repeat the code back.")
QUESTIONS = ["What does this part do, and what should we read next?",
             "Which functions here matter for the task, and why?",
             "Is there anything risky or surprising in this code?",
             "Summarize the data flow in this part.",
             "What would you change here first, and what would you check before?"]

def tool_block(parts, turn):
    out = []
    for path, piece in parts:
        out.append("<tool_result tool=\"read_file\" path=\"%s\">\n%s\n</tool_result>" % (path, piece))
    words = max(20, args.answer_tokens * 2 // 3 * 3 // 4)
    return "\n".join(out) + "\n\n%s Answer in about %d words." % (QUESTIONS[turn % len(QUESTIONS)], words)

# ---- one request, streamed: time to the first token, the answer, usage ---------------------------------------------
def chat(messages):
    body = {"messages": messages, "max_tokens": args.answer_tokens, "temperature": 0.6, "seed": 7, "stream": True,
            "stream_options": {"include_usage": True}}
    if not args.think:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(), headers=HEADERS)
    sent = time.perf_counter()
    first, text, usage, err = None, [], None, None
    try:
        with urllib.request.urlopen(req, timeout=args.timeout) as r:
            for line in r:
                line = line.strip()
                if not line.startswith(b"data:") or line == b"data: [DONE]":
                    continue
                d = json.loads(line[5:])
                if "error" in d:
                    err = str(d["error"])[:300]; continue
                for ch in d.get("choices") or []:
                    dl = ch.get("delta") or {}
                    c = (dl.get("content") or "")
                    if c or dl.get("reasoning_content"):
                        if first is None: first = time.perf_counter()
                        text.append(c)
                if d.get("usage"): usage = d["usage"]
    except Exception as e:
        err = repr(e)[:300]
    end = time.perf_counter()
    return {"sent": sent, "ttft": (first - sent) if first else None, "seconds": end - sent, "text": "".join(text),
            "usage": usage, "error": err}

def metrics():
    try:
        req = urllib.request.Request(BASE + "/metrics", headers=HEADERS)
        with urllib.request.urlopen(req, timeout=10) as r:
            return (json.loads(r.read()).get("engine") or {}).get("cache")
    except Exception:
        return None

# ---- the agents --------------------------------------------------------------------------------------------------
turns, lock, t_start = [], threading.Lock(), None

def agent(k):
    time.sleep(k * args.stagger)
    rd = Reader(k / max(1, args.agents))
    ratio = 3.6   # characters per token of this text (code and prose), corrected from the server's counts
    first_n = args.first_tokens or args.turn_tokens
    task = ("Task %d: find out how this repository's server reads long prompts while other requests are written, and "
            "where it could be faster. Start with this file.\n\n" % (k + 1))
    msgs = [{"role": "system", "content": SYSTEM}]
    content = task + tool_block(rd.take(int(first_n * ratio)), 0)
    msgs.append({"role": "user", "content": content})
    turn, last_prompt, last_chars, last_answer = 0, 0, 0, 0
    while True:
        r = chat(msgs)
        u = r["usage"] or {}
        prompt = u.get("prompt_tokens") or 0
        cached = ((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
        done_tokens = u.get("completion_tokens") or 0
        rec = {"agent": k, "turn": turn, "start": r["sent"] - t_start, "ttft": r["ttft"], "seconds": r["seconds"],
               "prompt": prompt, "cached": cached, "completion": done_tokens, "prev_prompt": last_prompt,
               "error": r["error"]}
        with lock:
            turns.append(rec)
        if not args.quiet:
            print("agent %d turn %2d  prompt %7d  cached %7d  ttft %6s s  turn %6.1f s  answer %3d%s" %
                  (k, turn, prompt, cached, "%.2f" % r["ttft"] if r["ttft"] is not None else "-", r["seconds"],
                   done_tokens, ("  ERR " + r["error"]) if r["error"] else ""), flush=True)
        if r["error"] or not prompt:
            return
        if last_prompt and last_chars:   # the next block's size from what the last one came to
            grown = prompt - last_prompt - last_answer
            if grown > 0: ratio = min(6.0, max(2.0, 0.5 * ratio + 0.5 * last_chars / grown))
        if prompt + done_tokens >= args.target_tokens:
            return
        turn += 1
        msgs.append({"role": "assistant", "content": r["text"]})
        n = min(args.turn_tokens, args.target_tokens - prompt - done_tokens)
        block = tool_block(rd.take(max(200, int(n * ratio))), turn)
        msgs.append({"role": "user", "content": block})
        last_prompt, last_chars, last_answer = prompt, len(block), done_tokens

def pct(v, q):
    if not v: return None
    v = sorted(v)
    i = (len(v) - 1) * q
    lo = int(i)
    return v[lo] + (v[min(lo + 1, len(v) - 1)] - v[lo]) * (i - lo)

before = metrics()
t_start = time.perf_counter()
threads = [threading.Thread(target=agent, args=(k,)) for k in range(args.agents)]
for t in threads: t.start()
for t in threads: t.join()
wall = time.perf_counter() - t_start
after = metrics()

ok = [t for t in turns if not t["error"]]
ttft = [t["ttft"] for t in ok if t["ttft"] is not None]
later = [t["ttft"] for t in ok if t["ttft"] is not None and t["turn"] > 0]
secs = [t["seconds"] for t in ok]
prompt_sum = sum(t["prompt"] for t in ok)
cached_sum = sum(t["cached"] for t in ok)
gen = sum(t["completion"] for t in ok)
read = prompt_sum - cached_sum
# a cold turn: the cache gave less than half of what the conversation's previous turn had already read
cold = [t for t in ok if t["turn"] > 0 and t["prev_prompt"] > 0 and t["cached"] < 0.5 * t["prev_prompt"]]
summary = {
    "label": args.label, "agents": args.agents, "target_tokens": args.target_tokens, "turn_tokens": args.turn_tokens,
    "answer_tokens": args.answer_tokens, "turns": len(turns), "errors": len(turns) - len(ok),
    "wall_s": wall,
    "ttft_mean": statistics.mean(ttft) if ttft else None, "ttft_p50": pct(ttft, 0.5), "ttft_p90": pct(ttft, 0.9),
    "ttft_max": max(ttft) if ttft else None,
    "ttft_later_mean": statistics.mean(later) if later else None, "ttft_later_p90": pct(later, 0.9),
    "turn_mean": statistics.mean(secs) if secs else None, "turn_p50": pct(secs, 0.5), "turn_p90": pct(secs, 0.9),
    "generated": gen, "gen_tok_s": gen / wall if wall else None,
    "prompt_tokens": prompt_sum, "cached_tokens": cached_sum, "read_tokens": read,
    "cache_hit": cached_sum / prompt_sum if prompt_sum else None,
    "all_tok_s": (gen + read) / wall if wall else None,
    "cold_turns": len(cold),
    "server_cache_before": before, "server_cache_after": after,
}
if before and after:
    summary["server_cache_delta"] = {k: after[k] - before.get(k, 0) for k in ("lookups", "hits", "tokens_reused",
                                     "evictions", "snapshots_taken", "host_saves", "host_restores") if k in after}

def f(v, fmt="%.1f"): return fmt % v if v is not None else "-"
print()
print("agentsbench %s: %d agents to %d tokens, ~%d tokens per turn, answers up to %d" %
      (args.label, args.agents, args.target_tokens, args.turn_tokens, args.answer_tokens))
print("  whole run        %s s (%d turns, %d errors)" % (f(wall), len(turns), len(turns) - len(ok)))
print("  first token      mean %s s  p50 %s  p90 %s  max %s  (turns after the first: mean %s, p90 %s)" %
      (f(summary["ttft_mean"], "%.2f"), f(summary["ttft_p50"], "%.2f"), f(summary["ttft_p90"], "%.2f"),
       f(summary["ttft_max"], "%.2f"), f(summary["ttft_later_mean"], "%.2f"), f(summary["ttft_later_p90"], "%.2f")))
print("  a turn           mean %s s  p50 %s  p90 %s" % (f(summary["turn_mean"]), f(summary["turn_p50"]), f(summary["turn_p90"])))
print("  tokens           written %d (%s tok/s), read %d of %d prompt tokens; written + read %s tok/s" %
      (gen, f(summary["gen_tok_s"]), read, prompt_sum, f(summary["all_tok_s"], "%.0f")))
print("  cache            %s of the prompt tokens cached; %d later turns read more than half of their earlier prompt again" %
      (f(100 * summary["cache_hit"] if summary["cache_hit"] is not None else None, "%.1f %%"), len(cold)))
if "server_cache_delta" in summary:
    d = summary["server_cache_delta"]
    print("  server cache     " + ", ".join("%s %s" % (k, d[k]) for k in d) +
          "; snapshots %s/%s used, %s conversations" % (after.get("snapshots_used"), after.get("snapshots"),
                                                        after.get("conversations")))
if args.out:
    json.dump({"summary": summary, "turns": turns}, open(args.out, "w"), indent=1)
sys.exit(1 if len(turns) - len(ok) else 0)
