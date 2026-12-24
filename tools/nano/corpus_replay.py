# corpus_replay.py - lever 75 (the copy corpus shared across requests, src/nano/copy_corpus.h): requests that write what
# an earlier request wrote, sent to this fork's nibbler, which this script starts and stops: the Nibbler app's "C++ new
# code" test (greedy, then the same again: a retry; sampled at seed 42, the same again, and at seed 43), the app's agent
# session (its 5 steps, seed 42, the cache on, as the app sends them) twice with the same session mark, then once with a
# new mark (the same task in a new conversation), and the app's "JS new code" test (a control the corpus does not hold).
# Thinking off as the app's tests. Per request: the tokens, rounds and copy rounds (NIBBLER_NANO_COPY_TRACE's lines),
# drafts kept, those from the corpus, tokens per round, the writing time, and the reply (content and calls) to compare.
# GPU: run it through tools\gpu.ps1 (python's -I as -Is: gpu.ps1 takes a bare -I for itself), e.g.
#   pwsh -File tools\gpu.ps1 -TimeoutSec 1200 <python> -Is tools\nano\corpus_replay.py build\<name>\bin\nibbler.exe
#        <Nibbler-App folder> <out.json> [corpus=64] [port=8091] [only=<text>,<text>]
#   python -I tools\nano\corpus_replay.py compare <off.json> <on.json>   side by side, the replies equal?
# corpus=: --copy-corpus MiB for the server (0 or absent: off). REPLAY_ARGS: nibbler's arguments (default the app's
# fastest options with a context of 65,536: trunk4 with the side file from %LOCALAPPDATA%\Nibbler-Mistral\models\trunk4,
# mtp 3 + mtp-auto, copy 32 + copy-wide 128, 7 slots, snapshots 3, snap stride 8192). The checkpoint: nibbler's own
# default (NIBBLER_MODEL_DIR). A port that already answers is refused; only the server started here is stopped.
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import views_replay as vr   # noqa: E402  (its server start, samples and catn)

CPP_NEW = ("Write a header-only C++20 class template: a thread-safe LRU cache whose entries also expire after a TTL "
           "(std::chrono). Include doc comments, then a few GoogleTest tests.")
JS_NEW = ("Write an ES2023 JavaScript module for Node 22: an LRU cache whose entries also expire after a TTL, with "
          "getOrLoad(key, loader) that runs the loader only once for concurrent calls. Include JSDoc comments, then a few "
          "node:test tests.")
AGENT_MAX_TOKENS = [256, 1024, 256, 256, 384]   # the app's kAgentMaxTokens


def agent_steps(app, session):
    """The app's agent session (Benchmark.cpp agentMessages), its 5 requests' bodies."""
    s = vr.samples_of(app)
    cpp, cs, js = s["cpp"], s["csharp"], s["javascript"]
    system = ("Session " + session + ".\n\n" + s["agentInstructions"] + "\n" + s["agentConventions"] + "\n" + s["agentPractice"] + "\n"
              + s["agentDetails"] + "\n" + s["agentProject"] + "\n" + s["agentSearchNote"]
              + "\n# Files open in the editor\n\ntests/text_index_test.cpp\n\n```cpp\n" + s["agentTestFile"]
              + "```\n\nservices/Orders/Orders.cs\n\n```csharp\n" + cs + "\n```\n\nweb/inventory.js\n\n```js\n" + js + "\n```\n")
    path = "include/search/text_index.h"
    build = "cmake --build build -j 8 && ctest --test-dir build --output-on-failure"
    a = cpp.find("    std::vector<Hit> search(")
    b = cpp.find("\n\n    std::size_t document_count()")
    old = cpp[a:b] if a >= 0 and b >= 0 else ""
    new = old.replace("std::size_t limit = 10) const {\n", "std::size_t limit = 10, double min_score = 0.0) const {\n"
                      "        if (limit == 0) return {};\n", 1)
    new = new.replace("        for (const auto& [doc, score] : scores) hits.push_back({doc, score});\n",
                      "        for (const auto& [doc, score] : scores) {\n            if (score >= min_score) hits.push_back({doc, score});\n"
                      "        }\n", 1)

    def call(cid, name, args):   # as the app sends them: keys sorted, no spaces
        return {"role": "assistant", "content": None, "tool_calls": [{"id": cid, "type": "function", "function": {
            "name": name, "arguments": json.dumps(args, sort_keys=True, separators=(",", ":"), ensure_ascii=False)}}]}

    def answer(cid, text):
        return {"role": "tool", "tool_call_id": cid, "content": text}

    bodies = []
    for step in range(5):
        m = [{"role": "system", "content": system}, {"role": "user", "content": s["agentTask"]}]
        if step >= 1:
            m += [call("call_1", "read_file", {"path": path}), answer("call_1", vr.catn(cpp))]
        if step >= 2:
            m += [call("call_2", "edit_file", {"path": path, "old_string": old, "new_string": new}), answer("call_2", s["agentEditDone"])]
        if step >= 3:
            m += [call("call_3", "run_command", {"command": build}), answer("call_3", s["agentBuildFailed"])]
        if step >= 4:
            m += [call("call_4", "edit_file", {"path": path, "old_string": "#include <cctype>\n",
                                               "new_string": "#include <cctype>\n#include <cmath>\n"}),
                  answer("call_4", s["agentEditDone"]),
                  call("call_5", "run_command", {"command": build}), answer("call_5", s["agentTestsPassed"])]
        bodies.append({"messages": m, "tools": json.loads(s["agentTools"]), "max_tokens": AGENT_MAX_TOKENS[step], "seed": 42})
    return bodies


def requests(app):
    """(name, body) in the order sent; every body with cache_prompt true and thinking off, as the app's tests."""
    out = []
    user = [{"role": "user", "content": CPP_NEW}]
    out.append(("C++ new code, greedy", {"messages": user, "max_tokens": 1024, "temperature": 0.0, "seed": 42}))
    out.append(("  the same again (retry)", {"messages": user, "max_tokens": 1024, "temperature": 0.0, "seed": 42}))
    out.append(("C++ new code, sampled seed 42", {"messages": user, "max_tokens": 1024, "seed": 42}))
    out.append(("  the same again (retry)", {"messages": user, "max_tokens": 1024, "seed": 42}))
    out.append(("  seed 43 (another draw)", {"messages": user, "max_tokens": 1024, "seed": 43}))
    mark1, mark2 = "000000000000", "%012x" % random.Random(75).getrandbits(48)
    for run, mark in (("agent", mark1), ("agent again", mark1), ("agent, new session", mark2)):
        for k, b in enumerate(agent_steps(app, mark)):
            out.append((f"{run}: step {k + 1}", b))
    out.append(("JS new code (control)", {"messages": [{"role": "user", "content": JS_NEW}], "max_tokens": 1536, "seed": 42}))
    for _, b in out:
        b.update(cache_prompt=True, chat_template_kwargs={"enable_thinking": False})
    return out


def http(port, body, timeout=900):   # keys sorted, as the app's JSON library sends them
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body, sort_keys=True).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


COPY = re.compile(r"nano copy: request \d+, (\d+) tokens in \d+ ms: (\d+) copy rounds \((\d+) drafts offered, (\d+) kept.*?\), "
                  r"(\d+) other rounds \(([\d.]+) tokens")
CORPUS = re.compile(r"nano copy corpus: request \d+, (\d+) copy rounds from it, (\d+) drafts kept; (?:added (\d+) prompt and (\d+) "
                    r"written tokens in ([\d.]+) ms, it holds (\d+) of (\d+) tokens)?")


def run(argv):
    exe, app, out = argv[0], argv[1], argv[2]
    opts = dict(a.split("=", 1) for a in argv[3:] if "=" in a)
    port = int(opts.get("port", "8091"))
    corpus = int(opts.get("corpus", "0"))
    extra = os.environ["REPLAY_ARGS"].split() if os.environ.get("REPLAY_ARGS") else vr.default_args()
    if corpus > 0:
        extra = extra + ["--copy-corpus", str(corpus)]
    only = [o for o in opts.get("only", "").split(",")]
    rs = [r for r in requests(app) if any(o in r[0] for o in only)]
    logpath = os.path.join(tempfile.gettempdir(), f"corpus_replay_{os.getpid()}.log")
    results = []
    with open(logpath, "w", encoding="utf-8") as log:
        server = vr.start(exe, port, extra, None, log)
        try:
            text = open(logpath, encoding="utf-8", errors="replace").read()
            line = re.search(r"nano engine: copy corpus .*", text)
            print(line.group(0) if line else "copy corpus off", flush=True)
            print(f"{'request':34} {'tokens':>6} {'rounds':>6} {'copy':>5} {'tok/round':>9} {'kept':>6} {'corpus':>6} {'write ms':>8} {'tok/s':>7}")
            for name, body in rs:
                log.flush()
                seen = open(logpath, encoding="utf-8", errors="replace").read().count("nano copy views:")
                r = http(port, body)
                m = r["choices"][0]["message"]
                reply = {"content": m.get("content") or "", "reasoning": m.get("reasoning_content") or "",
                         "calls": [(c["function"]["name"], c["function"]["arguments"]) for c in (m.get("tool_calls") or [])]}
                t = r.get("timings", {})
                cl = kl = None
                for _ in range(50):   # the engine's lines follow the reply
                    text = open(logpath, encoding="utf-8", errors="replace").read()
                    if text.count("nano copy views:") > seen and (corpus == 0 or text.count("nano copy corpus:") > seen):
                        cl = COPY.findall(text)[-1]
                        kl = CORPUS.findall(text)[-1] if corpus > 0 else None
                        break
                    time.sleep(0.1)
                rec = {"request": name, "tokens": t.get("predicted_n", 0), "write_ms": t.get("predicted_ms", 0.0),
                       "tok_s": t.get("predicted_per_second", 0.0), "prompt_ms": t.get("prompt_ms", 0.0),
                       "offered": t.get("draft_n", 0), "kept": t.get("draft_n_accepted", 0), "reply": reply}
                if cl:
                    rec.update(copy_rounds=int(cl[1]), copy_kept=int(cl[3]), other_rounds=int(cl[4]))
                    rec["rounds"] = rec["copy_rounds"] + rec["other_rounds"]
                if kl:
                    rec.update(corpus_rounds=int(kl[0]), corpus_kept=int(kl[1]))
                    if kl[2]:
                        rec.update(corpus_added=int(kl[2]) + int(kl[3]), corpus_add_ms=float(kl[4]), corpus_tokens=int(kl[5]))
                results.append(rec)
                tpr = rec["tokens"] / rec["rounds"] if rec.get("rounds") else 0
                print(f"{name:34} {rec['tokens']:6} {rec.get('rounds', '?'):>6} {rec.get('copy_rounds', '?'):>5} {tpr:9.2f} {rec['kept']:6} "
                      f"{rec.get('corpus_kept', '-'):>6} {rec['write_ms']:8.0f} {rec['tok_s']:7.1f}"
                      + ("" if reply["calls"] or reply["content"] else "  (empty reply)"), flush=True)
                with open(out, "w", encoding="utf-8") as f:
                    json.dump({"corpus": corpus, "args": extra, "results": results}, f, ensure_ascii=False, indent=1)
        finally:
            server.terminate()
            try:
                server.wait(15)
            except subprocess.TimeoutExpired:
                server.kill()
    print(f"server log: {logpath}")


def compare(a_path, b_path):
    a, b = json.load(open(a_path, encoding="utf-8")), json.load(open(b_path, encoding="utf-8"))
    print(f"A {a_path} (corpus {a['corpus']}), B {b_path} (corpus {b['corpus']})")
    print(f"{'request':34} {'tokens':>11} {'rounds A -> B':>14} {'tok/round A -> B':>17} {'kept A -> B':>13} {'corpus':>6} "
          f"{'write ms A -> B':>16}  same reply")
    same_all = True
    for x, y in zip(a["results"], b["results"]):
        if x["request"] != y["request"]:
            continue
        same = x["reply"] == y["reply"]
        same_all = same_all and same
        tx = x["tokens"] / x["rounds"] if x.get("rounds") else 0
        ty = y["tokens"] / y["rounds"] if y.get("rounds") else 0
        print(f"{x['request']:34} {x['tokens']:5}/{y['tokens']:<5} {x.get('rounds', 0):6} -> {y.get('rounds', 0):<5} "
              f"{tx:7.2f} -> {ty:<7.2f} {x['kept']:5} -> {y['kept']:<5} {y.get('corpus_kept', 0):6} {x['write_ms']:7.0f} -> {y['write_ms']:<7.0f} "
              f"{'yes' if same else 'NO'}")
    print("all replies the same" if same_all else "REPLIES DIFFER")
    return 0 if same_all else 1


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "compare":
        sys.exit(compare(sys.argv[2], sys.argv[3]))
    if len(sys.argv) < 4:
        sys.exit("usage: see the file's head")
    run(sys.argv[1:])
