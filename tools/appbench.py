# The Nibbler app's benchmark without the app: the same tests (Nibbler-App src/server/Benchmark.cpp: the 15 writing
# tests, the 6 prose tests, prefill at the 10 context steps 4K-1M, 1/2/4/8 at once), the same request body, and the same
# figures: the server's own timings where it sends them (llama-server, Basalt, Nibbler), else tokens from usage over the
# time from the first text chunk to the last (TensorFold), less the first chunk's share. Tests run one after another
# with a pause between. The sample texts are read from the app's src/server/BenchmarkSamples.cpp by name (cpp, csharp,
# javascript, proseSource), so a sample the app adds does not break this script; --list checks the test names against
# the app's Benchmark.cpp and sends nothing.
# Usage: python -I tools\appbench.py <Nibbler-App folder> <port> <out.json> [groups: write,prose,read,atonce]
#        [pause s] [read steps in K, default 4,8,16,32,64,128,192,256,512,1024]
#        python -I tools\appbench.py <Nibbler-App folder> --list
import argparse, json, re, sys, time, random, threading, urllib.request

ap = argparse.ArgumentParser(description="The Nibbler app's benchmark tests, sent by a script (see the file's head).")
ap.add_argument("app", help="the Nibbler-App folder (its src/server/BenchmarkSamples.cpp and Benchmark.cpp)")
ap.add_argument("port", nargs="?", type=int, help="the server's port on 127.0.0.1")
ap.add_argument("out", nargs="?", help="the results as JSON (written after every test)")
ap.add_argument("groups", nargs="?", default="write,prose,read,atonce",
                help="the groups to run, joined with commas (default write,prose,read,atonce)")
ap.add_argument("pause", nargs="?", type=float, default=5.0, help="seconds between tests (default 5; reads 30 at least)")
ap.add_argument("steps", nargs="?", default="4,8,16,32,64,128,192,256,512,1024",
                help="the read steps in K, joined with commas")
ap.add_argument("--list", action="store_true",
                help="print the tests and their prompt sizes, check the names against the app's, send nothing")
args = ap.parse_args()
if not args.list and (args.port is None or args.out is None):
    ap.error("a port and an output file are needed (or --list)")
app, port, out, pause = args.app, args.port, args.out, args.pause
groups = [g.strip() for g in args.groups.split(",") if g.strip()]
unknown = [g for g in groups if g not in ("write", "prose", "read", "atonce")]
if unknown:
    ap.error("unknown group(s): %s (write, prose, read, atonce)" % ", ".join(unknown))

# The samples by the name of the function that returns each: const char* <name>() { return R"sample(...)sample"; }
text = open(app + "/src/server/BenchmarkSamples.cpp", encoding="utf-8").read()
samples = {name: body.replace("\r", "") for name, body in
           re.findall(r'const char\*\s+(\w+)\s*\(\s*\)\s*\{\s*return\s+R"sample\((.*?)\)sample"', text, re.S)}
missing = [n for n in ("cpp", "csharp", "javascript", "proseSource") if n not in samples]
if missing:
    sys.exit("appbench: %s/src/server/BenchmarkSamples.cpp has no sample %s (it has: %s)"
             % (app, ", ".join(missing), ", ".join(samples) or "none"))
cpp, cs, js, prose_source = samples["cpp"], samples["csharp"], samples["javascript"], samples["proseSource"]

def fenced(lang, code): return "```" + lang + "\n" + code + "\n```\n\n"

def code_prompt(tokens):
    code = cpp + "\n" + cs + "\n" + js
    chars = tokens * 38 // 10
    t = code
    while len(t) < chars:
        t = t + "\n" + t
    return t[:chars] + "\n\nSay OK."

cs_new = ("Write a C# 12 class: a thread-safe LRU cache whose entries also expire after a TTL "
          "(TimeProvider). Include XML doc comments, then a few xUnit tests.")
W = []  # (name, max_tokens, prompt, think)
W.append(("C++ new code", 1536, "Write a header-only C++20 class template: a thread-safe LRU cache whose entries "
          "also expire after a TTL (std::chrono). Include doc comments, then a few GoogleTest tests.", False))
W.append(("C# new code", 1536, cs_new, False))
W.append(("JS new code", 1536, "Write an ES2023 JavaScript module for Node 22: an LRU cache whose entries also "
          "expire after a TTL, with getOrLoad(key, loader) that runs the loader only once for concurrent calls. "
          "Include JSDoc comments, then a few node:test tests.", False))
W.append(("C++ rewrite file", 4096, fenced("cpp", cpp) + "Return the complete header, unchanged except that the "
          "class TextIndex is renamed to Bm25Index. Output only the code.", False))
W.append(("C# rewrite file", 4096, fenced("csharp", cs) + "Return the complete file, unchanged except that the "
          "namespace is Shop.Ordering and every exception message is in German. Output only the code.", False))
W.append(("JS rewrite file", 4096, fenced("js", js) + "Return the complete file, unchanged except that the class "
          "Inventory is renamed to StockLedger and every error message is in German. Output only the code.", False))
W.append(("C++ code edit", 4096, fenced("cpp", cpp) + "Change this header: add a method remove_document(std::size_t "
          "doc_id) that takes the document out of the postings and the length total (keep the ids of the others: a "
          "removed document keeps its slot with length 0, and document_count() counts only the live ones), and give "
          "search() a parameter double min_score = 0.0 after limit that drops weaker hits. Return the complete "
          "updated header. Output only the code.", False))
W.append(("C# code edit", 4096, fenced("csharp", cs) + "Change this file: add a method RemoveLine(string sku) to "
          "Order that only works on draft orders and throws KeyNotFoundException for an unknown SKU; in AddLine, "
          "reject an empty SKU and a quantity above 1000 with clear messages; give OrderService an "
          "ILogger<OrderService> (Microsoft.Extensions.Logging, a third constructor parameter) and log the submitted "
          "order with its total and discount in SubmitAsync. Return the complete updated file. Output only the "
          "code.", False))
W.append(("JS code edit", 4096, fenced("js", js) + "Change this file: add a method extend(id, extraMs) to Inventory "
          "that moves a reservation's expiry back (extraMs a positive integer, InventoryError UNKNOWN_RESERVATION for "
          "an unknown or expired one, emits 'extended'); let reserve take an optional third argument { ttlMs } that "
          "overrides the default lifetime; and give the constructor an optional logger (default: none) that "
          "#expireReservations uses to log every expired reservation. Return the complete updated file. Output only "
          "the code.", False))
W.append(("C++ write tests", 3072, fenced("cpp", cpp) + "Write GoogleTest tests for TextIndex (adding documents, "
          "ranking, the limit, empty and unknown queries, tokenizing). Output only the test file.", False))
W.append(("C# write tests", 3072, fenced("csharp", cs) + "Write xUnit tests for Order and DiscountPolicy (state "
          "transitions, validation, discounts). Output only the test file.", False))
W.append(("JS write tests", 3072, fenced("js", js) + "Write node:test tests for Inventory (adding stock, "
          "reservations, expiry with a fake clock, validation, events). Output only the test file.", False))
W.append(("C++ think, then code", 6144, "Implement a lock-free single-producer/single-consumer ring buffer in C++20 "
          "with try_push/try_pop and correct memory ordering. Explain the memory ordering briefly, then give the "
          "code.", True))
W.append(("C# think, then code", 6144, "Implement a lock-free single-producer/single-consumer ring buffer in C# 12 "
          "with TryEnqueue/TryDequeue and correct memory ordering (Volatile, Interlocked). Explain the memory "
          "ordering briefly, then give the code.", True))
W.append(("JS think, then code", 6144, "Implement a lock-free single-producer/single-consumer ring buffer in "
          "JavaScript over a SharedArrayBuffer shared by the main thread and a worker, with tryPush/tryPop and "
          "correct memory ordering (Atomics). Explain the memory ordering briefly, then give the code.", True))

# The prose tests (the app's BenchmarkGroup::Prose: tools/prosebench.py's tasks, texts and limits)
P = []  # (name, max_tokens, prompt)
P.append(("Short story", 1200, "Write a short story of about 800 words about a lighthouse keeper who finds a message "
          "in a bottle that is addressed to them. Literary style, no title."))
P.append(("Essay", 1200, "Write an essay of about 800 words on why cities should plant more trees. Use clear "
          "paragraphs and a short conclusion."))
P.append(("Explain", 1000, "Explain to a curious 14-year-old how a refrigerator keeps food cold. About 600 words, "
          "friendly tone, no bullet lists."))
P.append(("Letter", 800, "Write a polite but firm letter to a landlord asking for a broken heating system to be "
          "repaired within a week. About 400 words."))
P.append(("Rewrite prose", 1200, "Rewrite the following text in the present tense, keep everything else the same:\n\n"
          + prose_source))
P.append(("Translate", 1200, "Translate the following text into German:\n\n" + prose_source))

def stream(prompt, max_tokens, think, reading, res):
    if reading:
        prompt = "Run %012x.\n\n" % random.getrandbits(48) + prompt
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "seed": 42,
            "cache_prompt": False, "stream": True, "timings_per_token": True, "return_progress": True,
            "stream_options": {"include_usage": True}}
    if not think:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    sent = time.perf_counter()
    timings = None; first = last = None; chunks = 0; usage = None; tf = None; spec = None; err = None
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            for line in r:
                line = line.strip()
                if not line.startswith(b"data:") or line == b"data: [DONE]":
                    continue
                d = json.loads(line[5:])
                if "error" in d: err = str(d["error"]); continue
                if d.get("timings") and d["timings"].get("predicted_n", 0) > 0: timings = d["timings"]
                ch = d.get("choices") or []
                if ch:
                    dl = ch[0].get("delta") or {}
                    if (dl.get("content") or "") + (dl.get("reasoning_content") or ""):
                        now = time.perf_counter()
                        if first is None: first = now
                        last = now; chunks += 1
                if d.get("usage"): usage = d["usage"]
                if d.get("tensorfold"): tf = d["tensorfold"]
                if d.get("speculative"): spec = d["speculative"]
    except Exception as e:
        err = repr(e)
    end = time.perf_counter()
    o = {"error": err, "seconds": end - sent}
    if timings:
        o.update(tokens=timings["predicted_n"], write=timings.get("predicted_per_second"),
                 prompt=timings.get("prompt_n"), read=timings.get("prompt_per_second"),
                 drafted=timings.get("draft_n"), accepted=timings.get("draft_n_accepted"))
    elif usage:
        toks = usage.get("completion_tokens", 0)
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
        prompt_n = usage.get("prompt_tokens", 0) - cached
        span = (last - first) if first is not None else 0
        o.update(tokens=toks, write=toks * (chunks - 1) / chunks / span if span > 0 and chunks > 1 else None,
                 prompt=prompt_n)
        pf = tf.get("prefill_seconds") if tf else None
        secs = pf if pf and pf > 0 else (first - sent if first is not None else None)
        o["read"] = prompt_n / secs if secs else None
        if tf: o["own"] = tf
        if spec: o.update(drafted=spec.get("drafted"), accepted=spec.get("accepted"))
    res.append(o)

def run(name, max_tokens, prompt, think=False, n=1, reading=False):
    res = []
    t0 = time.perf_counter()
    th = [threading.Thread(target=stream, args=(prompt, max_tokens, think, reading, res)) for _ in range(n)]
    for t in th: t.start()
    for t in th: t.join()
    secs = time.perf_counter() - t0
    ok = [r for r in res if r.get("tokens") is not None]
    rec = {"name": name, "runs": res}
    if ok:
        rec["write"] = sum(r["write"] or 0 for r in ok) / len(ok)
        rec["read"] = ok[0].get("read"); rec["prompt"] = ok[0].get("prompt")
        rec["tokens"] = sum(r["tokens"] for r in ok)
        if n > 1 or name.endswith("at once"): rec["together"] = rec["tokens"] / secs
    errs = [r["error"] for r in res if r["error"]]
    if errs: rec["errors"] = errs
    fig = rec.get("together") if "together" in rec else rec.get("read") if reading else rec.get("write")
    print("%-24s %9s  %s" % (name, "%.1f" % fig if fig else "-",
          ("tokens %s" % rec.get("tokens")) + (("  prompt %s" % rec.get("prompt")) if reading else "")
          + (("  ERR %s" % errs[0][:120]) if errs else "")), flush=True)
    return rec

def read_name(k): return "Read %s tokens of code" % ("1M" if k == 1024 else "%dK" % k)
steps = [int(x) for x in args.steps.split(",") if x.strip()]

if args.list:
    # The names of the app's writing and prose tests, in its order, against this script's
    bench = open(app + "/src/server/Benchmark.cpp", encoding="utf-8").read()
    app_write = re.findall(r'test\(G::Writing,\s*"([^"]+)"', bench)
    app_prose = re.findall(r'\bprose\("([^"]+)"', bench)
    print("samples: " + ", ".join("%s (%d chars)" % (n, len(b)) for n, b in samples.items()))
    for name, mt, p, think in W: print("write   %-24s max %5d  prompt %6d chars%s" % (name, mt, len(p), "  think" if think else ""))
    for name, mt, p in P: print("prose   %-24s max %5d  prompt %6d chars" % (name, mt, len(p)))
    for k in steps: print("read    %-24s max %5d  prompt %6d chars" % (read_name(k), 1, len(code_prompt(k * 970))))
    for n in (1, 2, 4, 8): print("atonce  %-24s max %5d  prompt %6d chars" % ("%d at once" % n, 1536, len(cs_new)))
    ok = True
    for what, mine, theirs in (("writing", [x[0] for x in W], app_write), ("prose", [x[0] for x in P], app_prose)):
        if mine != theirs:
            ok = False
            print("DIFFERENT %s tests: the app has %s, this script %s" % (what, theirs, mine))
    print("the test names match the app's" if ok else "update this script's tests to the app's Benchmark.cpp")
    sys.exit(0 if ok else 1)

results = []
def save():
    json.dump(results, open(out, "w"), indent=1)
if "write" in groups:
    for name, mt, p, think in W:
        results.append(run(name, mt, p, think)); save(); time.sleep(pause)
if "prose" in groups:
    for name, mt, p in P:
        results.append(run(name, mt, p)); save(); time.sleep(pause)
if "read" in groups:
    for k in steps:   # the app's kCtxSteps in K: prompts of 97 % of each step
        results.append(run(read_name(k), 1, code_prompt(k * 970), reading=True)); save()
        time.sleep(max(pause, 30))   # heat: back-to-back long reads lose 7-10 %
if "atonce" in groups:
    for n in (1, 2, 4, 8):
        results.append(run("%d at once" % n, 1536, cs_new, n=n)); save(); time.sleep(pause)
for what, tests in (("writing", W), ("prose", P)):
    v = [r["write"] for r in results if r["name"] in {x[0] for x in tests} and r.get("write")]
    if v: print("mean of %d %s speeds: %.1f" % (len(v), what, sum(v) / len(v)))
