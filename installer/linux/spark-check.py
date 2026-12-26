#!/usr/bin/env python3
# spark-check.py - the first-run check for a DGX Spark (docs/linux-spark-tests.md): asks a running Nibbler for text, a
# picture, forced tool calls, a long read and four answers at once, notes a kernel setting of this machine, and prints a report to paste
# back. Python's standard library only.
#   python3 -I spark-check.py [--port 8085] [--api-key KEY] [--out report.json] [--quick]
import argparse, base64, json, random, struct, sys, threading, time, urllib.error, urllib.request, zlib

ap = argparse.ArgumentParser(description="Checks a running Nibbler server and prints a report.")
ap.add_argument("--port", type=int, default=8085)
ap.add_argument("--api-key", default="")
ap.add_argument("--out", default="spark-check.json", help="the full report as JSON (default spark-check.json)")
ap.add_argument("--quick", action="store_true", help="skip the 32K read and the four-at-once test")
args = ap.parse_args()
base = "http://127.0.0.1:%d" % args.port
report = {"checks": []}
failed = 0


def http(method, path, body=None, timeout=600):
    req = urllib.request.Request(base + path, method=method, data=None if body is None else json.dumps(body).encode())
    req.add_header("Content-Type", "application/json")
    if args.api_key:
        req.add_header("Authorization", "Bearer " + args.api_key)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def check(name, ok, detail):
    global failed
    failed += 0 if ok else 1
    report["checks"].append({"check": name, "ok": ok, "detail": detail})
    print("%-6s %-22s %s" % ("ok" if ok else "FAIL", name, detail), flush=True)


def note(name, detail):
    # a fact about this machine for the report; it neither passes nor fails
    print("%-6s %-22s %s" % ("note", name, detail), flush=True)


def chat(content, max_tokens, think=False):
    # Streams like a client, so the server's own timings arrive (the figures the README's speeds are made of). Every
    # read must be a cold one, or a second run of this check would only time cache hits: cache_prompt false does that
    # (and keeps the check's prompts out of the cache); servers up to 0.4.6 ignore it, so a fresh cache_salt per
    # request does it for them.
    body = {"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "seed": 42,
            "temperature": 0, "cache_prompt": False, "cache_salt": "spark-check-%016x" % random.getrandbits(64),
            "stream": True, "timings_per_token": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": think}}
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    if args.api_key:
        req.add_header("Authorization", "Bearer " + args.api_key)
    timings, usage, text = {}, {}, []
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data:") or line == b"data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("timings"):
                timings = d["timings"]
            if d.get("usage"):
                usage = d["usage"]
            for c in d.get("choices") or []:
                text.append((c.get("delta") or {}).get("content") or "")
    return timings, usage, "".join(text)


def png_shapes():
    # 640 x 400, white, a red circle on the left and a blue square on the right (tests/server/vision_real.py's picture)
    w, h = 640, 400
    rows = bytearray()
    for y in range(h):
        rows.append(0)
        for x in range(w):
            if (x - 160) ** 2 + (y - 200) ** 2 <= 100 ** 2:
                rows += b"\xdc\x14\x14"
            elif 380 <= x <= 580 and 100 <= y <= 300:
                rows += b"\x14\x28\xdc"
            else:
                rows += b"\xff\xff\xff"

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)
    # Servers up to 0.4.6 keep the vision tower's rows by a hash of the file's bytes whatever cache_prompt and
    # cache_salt say: a random text chunk (the pixels unchanged) makes the tower run again on every run of this check
    nonce = b"Comment\0spark-check %016x" % random.getrandbits(64)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
            chunk(b"tEXt", nonce) + chunk(b"IDAT", zlib.compress(bytes(rows), 6)) + chunk(b"IEND", b""))


def code_text(tokens):
    # Made-up C-like source, about 3 characters a token (measured), different every line so nothing is trivially repeated
    rnd = random.Random(7)
    names = ["count", "buffer", "index", "offset", "length", "value", "result", "entry", "table", "node", "state"]
    out, chars = [], 0
    n = 0
    while chars < tokens * 3:
        a, b, c = rnd.choice(names), rnd.choice(names), rnd.choice(names)
        line = "static int %s_%d(int %s, int %s) { return %s * %d + %s; }\n" % (a, n, b, c, b, rnd.randint(2, 999), c)
        out.append(line)
        chars += len(line)
        n += 1
    return "".join(out)


# ---- The server ---------------------------------------------------------------------------------------------------
try:
    status, _ = http("GET", "/health", timeout=10)
except OSError as e:
    print("No server on port %d (%s). Start it first: start-nibbler.sh" % (args.port, e))
    sys.exit(1)
check("health", status == 200, "HTTP %d" % status)
status, payload = http("GET", "/props")
props = json.loads(payload) if status == 200 else {}
report["props"] = {k: props.get(k) for k in ("build_info", "modalities", "default_generation_settings") if k in props}
report["props"]["nibbler"] = props.get("nibbler")
# The settings the speeds were measured with: requests at once and context length
report["total_slots"] = props.get("total_slots")
report["n_ctx"] = props.get("default_generation_settings", {}).get("n_ctx")
check("props", status == 200 and bool(props.get("modalities", {}).get("vision")),
      "build %s, modalities %s, %s slots, context %s" % (props.get("build_info"), props.get("modalities"),
                                                       report["total_slots"], report["n_ctx"]))

# ---- This machine ---------------------------------------------------------------------------------------------------
# The kernel's proactive compaction (Linux 5.9 and later, 20 by default) moves pages in the background to keep large
# blocks free. On DGX Sparks serving with vLLM it was seen to stall the server for 4-5 s about every 37 s; 0 turns it
# off. Only reported: the setting is the machine owner's to change.
try:
    with open("/proc/sys/vm/compaction_proactiveness") as f:
        proactive = int(f.read().strip())
except (OSError, ValueError):
    proactive = None
report["compaction_proactiveness"] = proactive
if proactive is None:
    note("compaction", "vm.compaction_proactiveness cannot be read on this machine")
elif proactive == 0:
    note("compaction", "vm.compaction_proactiveness = 0 (off)")
else:
    note("compaction", "vm.compaction_proactiveness = %d; 0 may avoid stalls of seconds: "
         "sudo sysctl -w vm.compaction_proactiveness=0 (until the next boot)" % proactive)

# ---- Writing: the README's first speed test, C++ new code -----------------------------------------------------------
t, u, text = chat("Write a header-only C++20 class template: a thread-safe LRU cache whose entries also expire after "
                  "a TTL. Include brief comments, then a short example of its use.", 1024)
ok = t.get("predicted_n", 0) > 100 and "class" in text
acc = (t.get("draft_n_accepted") or 0) / t["draft_n"] if t.get("draft_n") else None
report["write"] = {"tokens": t.get("predicted_n"), "tok_s": t.get("predicted_per_second"), "draft_accept": acc}
check("write C++ (1024)", ok, "%s tokens, %.1f tok/s, drafts taken %s" % (
    t.get("predicted_n"), t.get("predicted_per_second") or 0, "-" if acc is None else "%.0f %%" % (acc * 100)))

# ---- Thinking, then an answer -----------------------------------------------------------------------------------------
t, u, text = chat("How many prime numbers are there between 1 and 50? Answer with the number only.", 2048, think=True)
report["think"] = {"tokens": t.get("predicted_n"), "tok_s": t.get("predicted_per_second"), "answer": text.strip()[-40:]}
check("think then answer", "15" in text, "%s tokens, %.1f tok/s, answer %r" % (
    t.get("predicted_n"), t.get("predicted_per_second") or 0, text.strip()[-40:]))

# ---- A picture ------------------------------------------------------------------------------------------------------
url = "data:image/png;base64," + base64.b64encode(png_shapes()).decode()
t, u, text = chat([{"type": "image_url", "image_url": {"url": url}},
                   {"type": "text", "text": "Describe the shapes in this picture: their colours and which is on the left."}],
                  120)
low = text.lower()
named = all(w in low for w in ("red", "blue", "circle")) and ("square" in low or "rectangle" in low)
report["picture"] = {"prompt_tokens": u.get("prompt_tokens"), "prompt_ms": t.get("prompt_ms"), "answer": text}
check("picture", named, "%s prompt tokens in %.0f ms: %s" % (u.get("prompt_tokens"), t.get("prompt_ms") or 0,
                                                            text.replace("\n", " ")[:100]))

# ---- Forced tool calls ----------------------------------------------------------------------------------------------
# Short prompts of several lengths, read cold: a wrong first token is easy to miss in plain text, here it breaks the
# arguments (a DGX Spark showed it with server 0.4.16)
want = 'first = 1\nprint("}")\nlast = 3'
tool = {"type": "function", "function": {"name": "save_text", "description": "Stores a text exactly as given.",
        "parameters": {"type": "object", "properties": {"content": {"type": "string"}}, "required": ["content"],
                       "additionalProperties": False}}}
wrong, sizes = [], []
for words in (0, 20, 60, 120, 240, 330):
    filler = " ".join("item%d" % i for i in range(words))
    ask = ("Ignore this list: %s\n\n" % filler if words else "") + \
        "Call save_text once. Its content must be exactly these three lines, without a line break at the end:\n" + want
    body = {"messages": [{"role": "user", "content": ask}], "max_tokens": 256, "temperature": 0, "seed": 42,
            "cache_prompt": False, "tools": [tool], "tool_choice": {"type": "function", "function": {"name": "save_text"}}}
    status, payload = http("POST", "/v1/chat/completions", body)
    got = ""
    try:
        d = json.loads(payload)
        sizes.append(d.get("usage", {}).get("prompt_tokens"))
        calls = d["choices"][0]["message"].get("tool_calls") or []
        got = calls[0]["function"]["arguments"] if calls else "no call"
        good = len(calls) == 1 and calls[0]["function"]["name"] == "save_text" and json.loads(got) == {"content": want}
    except (ValueError, KeyError, IndexError, TypeError):
        good = False
    if not good:
        wrong.append({"prompt_tokens": sizes[-1] if sizes else None, "status": status, "arguments": got[:300]})
report["forced_calls"] = {"prompt_tokens": sizes, "wrong": wrong}
check("forced tool calls", not wrong, "%d of 6 right, prompts of %s tokens%s" % (
    6 - len(wrong), ", ".join(str(s) for s in sizes), "" if not wrong else "; the first wrong one: %r" % wrong[0]["arguments"][:80]))

# ---- Reading: 4K and 32K tokens -------------------------------------------------------------------------------------
for k in ([4] if args.quick else [4, 32]):
    t, u, text = chat(code_text(k * 1024) + "\n\nSay OK.", 4)
    report["read_%dk" % k] = {"prompt_tokens": u.get("prompt_tokens"), "tok_s": t.get("prompt_per_second")}
    # more than 800 tokens per K: Mistral's tokenizer makes about 855 of this text (3,441 for 4K, 27,332 for 32K)
    check("read %dK" % k, (u.get("prompt_tokens") or 0) > k * 800, "%s tokens, %.0f tok/s" % (
        u.get("prompt_tokens"), t.get("prompt_per_second") or 0))

# ---- Four at once ---------------------------------------------------------------------------------------------------
if not args.quick:
    results = [None] * 4

    def one(i):
        try:
            results[i] = chat("Write a C# 12 class: a thread-safe LRU cache whose entries also expire after a TTL. "
                              "Variant %d." % i, 768)
        except Exception as e:   # noqa: BLE001 - reported below
            results[i] = e
    t0 = time.perf_counter()
    threads = [threading.Thread(target=one, args=(i,)) for i in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    wall = time.perf_counter() - t0
    good = [r for r in results if isinstance(r, tuple)]
    tokens = sum(r[0].get("predicted_n", 0) for r in good)
    report["four_at_once"] = {"tokens": tokens, "seconds": wall, "tok_s": tokens / wall if wall else 0}
    check("four at once", len(good) == 4, "%d answers, %d tokens in %.1f s: %.0f tok/s together" % (
        len(good), tokens, wall, tokens / wall if wall else 0))

report["failed"] = failed
with open(args.out, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=1)
print("\n%s: %d check(s) failed. The full report is in %s." % ("PASSED" if failed == 0 else "FAILED", failed, args.out))
sys.exit(1 if failed else 0)
