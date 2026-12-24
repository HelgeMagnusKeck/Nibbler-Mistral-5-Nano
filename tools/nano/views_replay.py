# views_replay.py - levers 83-85 (copy views, src/nano/copy_views.h): requests whose answers copy a file the prompt
# shows in another form, sent to this fork's nibbler, which this script starts and stops: the Nibbler app's agent session
# at its edit step (the file read with cat -n numbers, an edit_file call carries part of it as a JSON string; also with
# the file read as is), the same session asked for a write_file of the whole file, the app's line-numbered rewrite and
# edit (cat -n), an apply_patch call (Codex's patch format), a unified diff in a chat answer, and the app's rewrite of
# the file as is (a control). Each greedy and sampled (the server's default sampling, seed 42), cache_prompt false,
# thinking off. Per case: the tokens, the rounds and copy rounds (NIBBLER_NANO_COPY_TRACE's lines), drafts kept, those
# from the views, tokens per round, the speed as a by-product, and the reply (content and calls) to compare.
# GPU: run it through tools\gpu.ps1 (python's -I as -Is: gpu.ps1 takes a bare -I for itself), e.g.
#   pwsh -File tools\gpu.ps1 -TimeoutSec 900 <python> -Is tools\nano\views_replay.py build\<name>\bin\nibbler.exe
#        <Nibbler-App folder> <out.json> [views=0] [only=<text>,<text>] [port=8091]
#   python -I tools\nano\views_replay.py compare <off.json>[+<more.json>] <on.json>   side by side, the replies equal?
# views=: NIBBLER_NANO_COPY_VIEWS for the server (0: none; unset: all). REPLAY_ARGS: nibbler's arguments (default the
# app's fastest options with a context of 65,536: trunk4 with the side file from %LOCALAPPDATA%\Nibbler-Mistral\models\
# trunk4, mtp 3 + mtp-auto, copy 32 + copy-wide 128, 7 slots, snapshots 3, snap stride 8192). The checkpoint: nibbler's
# own default (NIBBLER_MODEL_DIR). A port that already answers is refused; only the server started here is stopped.
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8")


def default_args():
    side = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Nibbler-Mistral", "models", "trunk4", "trunk-nvfp4.safetensors")
    return ["--slots", "7", "--ctx", "65536", "--trunk8", "--head8", "--head-screen", "--trunk4", "gdp,dsa,dense,shared,mtp",
            "--trunk4-file", side, "--mtp", "3", "--mtp-hot", "32768", "--mtp-auto", "--copy", "32", "--copy-wide", "128",
            "--snap-stride", "8192", "--snapshots", "3", "--prompt-a8", "2", "--prompt-moe4", "--prompt-t4x2", "--kv8", "--moe-sparse"]


def http(port, path, body=None, timeout=900):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data,
                                 headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def samples_of(app):
    s = {}
    for source in ("BenchmarkSamples.cpp", "BenchmarkAgent.cpp"):
        text = open(os.path.join(app, "src", "server", source), encoding="utf-8").read()
        s.update({n: b.replace("\r", "") for n, b in
                  re.findall(r'const char\*\s+(\w+)\s*\(\s*\)\s*\{\s*return\s+R"sample\((.*?)\)sample"', text, re.S)})
    return s


def catn(f):
    return "".join("%6d\t%s\n" % (i + 1, line) for i, line in enumerate(f.split("\n")))


def cases(app):
    s = samples_of(app)
    cpp, cs, js = s["cpp"], s["csharp"], s["javascript"]
    tools = json.loads(s["agentTools"])
    system = ("Session 000000000000.\n\n" + s["agentInstructions"] + "\n" + s["agentConventions"] + "\n" + s["agentPractice"] + "\n"
              + s["agentDetails"] + "\n" + s["agentProject"] + "\n" + s["agentSearchNote"]
              + "\n# Files open in the editor\n\ntests/text_index_test.cpp\n\n```cpp\n" + s["agentTestFile"]
              + "```\n\nservices/Orders/Orders.cs\n\n```csharp\n" + cs + "\n```\n\nweb/inventory.js\n\n```js\n" + js + "\n```\n")
    path = "include/search/text_index.h"

    def call(cid, name, args):   # as the app sends them: keys sorted, no spaces
        return {"role": "assistant", "content": None, "tool_calls": [{"id": cid, "type": "function", "function": {
            "name": name, "arguments": json.dumps(args, sort_keys=True, separators=(",", ":"), ensure_ascii=False)}}]}

    def agent(task, shown, tl=None, sysmsg=system):
        return {"messages": [{"role": "system", "content": sysmsg}, {"role": "user", "content": task},
                             call("call_1", "read_file", {"path": path}),
                             {"role": "tool", "tool_call_id": "call_1", "content": shown}],
                "tools": tl or tools}

    def user(text):
        return {"messages": [{"role": "user", "content": text}]}

    def numbered_prompt(numbers, rewrite):   # tools/appbench.py numbered_prompt (the app's Benchmark.cpp), cat -n or as is
        bare = ", without the line numbers" if numbers else ""
        p = ("This is include/search/text_index.h as the read tool shows it" + (", with line numbers" if numbers else "")
             + ":\n\n" + (catn(cpp) if numbers else cpp + "\n") + "\n")
        if rewrite:
            return p + ("Rename `doc_lengths_` to `lengths_` everywhere in this file. Reply with the whole new file in one "
                        "```cpp block" + bare + ", and nothing else.")
        return p + ("Change only the functions `search` and `document_count`: in `search`, rename `avg_length` to "
                    "`mean_length` and return an empty list at once when `limit` is 0; make `document_count` count only "
                    "the documents whose length is above 0. Reply with only those two functions as changed, in one ```cpp "
                    "block" + bare + ", and nothing else.")

    patch_tool = {"type": "function", "function": {
        "name": "apply_patch",
        "description": ("Edits files with a patch. The input starts with '*** Begin Patch' and ends with '*** End Patch'; "
                        "each file starts with '*** Update File: <path>', then hunks: a line '@@' (optionally followed by "
                        "the function the hunk is in), then the hunk's lines, each starting with ' ' (context, unchanged), "
                        "'-' (removed) or '+' (added). Give three lines of context before and after each change."),
        "parameters": {"type": "object", "properties": {"input": {"type": "string", "description": "The whole patch."}},
                       "required": ["input"]}}}
    patch_tools = [t for t in tools if t["function"]["name"] not in ("edit_file", "write_file")] + [patch_tool]
    write_task = ("In include/search/text_index.h, rename `doc_lengths_` to `lengths_` everywhere. Read the file, then write "
                  "the whole new file with write_file.")
    # the app's task, asked to edit right after the read (in the app's session the model reads the tests first)
    edit_task = s["agentTask"].replace("Then build and run the tests.", "Read the file, then make the change with one edit_file "
                                       "call; nothing else is needed.")
    patch_task = s["agentTask"].replace("Then build and run the tests.", "Read the file, then make the change with one apply_patch "
                                        "call; nothing else is needed.")
    return [
        ("agent edit, cat -n read", agent(edit_task, catn(cpp)), 1024),
        ("agent edit, plain read", agent(edit_task, cpp + "\n"), 1024),
        ("agent write, cat -n read", agent(write_task, catn(cpp)), 4096),
        ("rewrite, cat -n", user(numbered_prompt(True, True)), 4096),
        ("edit, cat -n", user(numbered_prompt(True, False)), 4096),
        ("apply_patch, cat -n read", agent(patch_task, catn(cpp), patch_tools), 1024),
        ("unified diff in chat", user("This is include/search/text_index.h:\n\n```cpp\n" + cpp + "\n```\n\n" + s["agentTask"].replace(
            " Then build and run the tests.", "") + " Answer with the change as a unified diff in one ```diff block, and nothing else."), 2048),
        ("rewrite, as is (control)", user(numbered_prompt(False, True)), 4096),
    ]


def start(exe, port, extra, views, log):
    try:
        http(port, "/health", timeout=2)
        raise SystemExit(f"port {port} already answers: refused")
    except OSError:
        pass
    env = dict(os.environ, NIBBLER_NANO_COPY_TRACE="1")
    if views is not None:
        env["NIBBLER_NANO_COPY_VIEWS"] = views
    server = subprocess.Popen([exe, "--host", "127.0.0.1", "--port", str(port)] + extra, env=env, stdout=log,
                              stderr=subprocess.STDOUT)
    t0 = time.perf_counter()
    while True:
        if server.poll() is not None:
            raise SystemExit("nibbler exited (see its log)")
        try:
            if http(port, "/health", timeout=1)[0] == 200:
                break
        except OSError:
            pass
        if time.perf_counter() - t0 > 240:
            server.kill()
            raise SystemExit("nibbler did not answer /health in 240 s")
        time.sleep(0.5)
    print(f"nibbler ready in {time.perf_counter() - t0:.1f} s (views={views if views is not None else 'all'})", flush=True)
    return server


COPY = re.compile(r"nano copy: request \d+, (\d+) tokens in \d+ ms: (\d+) copy rounds \((\d+) drafts offered, (\d+) kept.*?\), "
                  r"(\d+) other rounds \(([\d.]+) tokens")
VIEWS = re.compile(r"nano copy views: request \d+, (\d+) view tokens of (\d+) pieces \((\d+) numbered, (\d+) cached(, diff)?\) "
                   r"made in ([\d.]+) ms; (\d+) copy rounds from them, (\d+) drafts kept")


def run(argv):
    exe, app, out = argv[0], argv[1], argv[2]
    opts = dict(a.split("=", 1) for a in argv[3:] if "=" in a)
    port = int(opts.get("port", "8091"))
    views = opts.get("views")
    extra = os.environ["REPLAY_ARGS"].split() if os.environ.get("REPLAY_ARGS") else default_args()
    only = [o for o in opts.get("only", "").split(",")]
    cs = [c for c in cases(app) if any(o in c[0] for o in only)]
    logpath = os.path.join(tempfile.gettempdir(), f"views_replay_{os.getpid()}.log")
    results = []
    with open(logpath, "w", encoding="utf-8") as log:
        server = start(exe, port, extra, views, log)
        try:
            print(f"{'case':34} {'sampling':8} {'tokens':>6} {'rounds':>6} {'copy':>5} {'tok/round':>9} {'kept':>6} "
                  f"{'views':>6} {'tok/s':>7}  view tokens / ms")
            for name, body, max_tokens in cs:
                for sampling in ("greedy", "sampled"):
                    b = dict(body, max_tokens=max_tokens, seed=42, cache_prompt=False,
                             chat_template_kwargs={"enable_thinking": False})
                    if sampling == "greedy":
                        b["temperature"] = 0.0
                    log.flush()
                    seen = open(logpath, encoding="utf-8", errors="replace").read().count("nano copy views:")
                    st, r = http(port, "/v1/chat/completions", b)
                    m = r["choices"][0]["message"]
                    reply = {"content": m.get("content") or "", "reasoning": m.get("reasoning_content") or "",
                             "calls": [(c["function"]["name"], c["function"]["arguments"]) for c in (m.get("tool_calls") or [])]}
                    t = r.get("timings", {})
                    cl = vl = None
                    for _ in range(50):   # the engine's lines follow the reply
                        text = open(logpath, encoding="utf-8", errors="replace").read()
                        if text.count("nano copy views:") > seen:
                            cl = COPY.findall(text)[-1]
                            vl = VIEWS.findall(text)[-1]
                            break
                        time.sleep(0.1)
                    rec = {"case": name, "sampling": sampling, "tokens": t.get("predicted_n", 0),
                           "tok_s": t.get("predicted_per_second", 0.0), "offered": t.get("draft_n", 0),
                           "kept": t.get("draft_n_accepted", 0), "reply": reply}
                    if cl:
                        rec.update(copy_rounds=int(cl[1]), copy_kept=int(cl[3]), other_rounds=int(cl[4]))
                        rec["rounds"] = rec["copy_rounds"] + rec["other_rounds"]
                    if vl:
                        rec.update(view_tokens=int(vl[0]), view_pieces=int(vl[1]), view_ms=float(vl[5]), view_rounds=int(vl[6]),
                                   view_kept=int(vl[7]), diff=bool(vl[4]))
                    results.append(rec)
                    tpr = rec["tokens"] / rec["rounds"] if rec.get("rounds") else 0
                    print(f"{name:34} {sampling:8} {rec['tokens']:6} {rec.get('rounds', '?'):>6} {rec.get('copy_rounds', '?'):>5} "
                          f"{tpr:9.2f} {rec['kept']:6} {rec.get('view_kept', '?'):>6} {rec['tok_s']:7.1f}  "
                          f"{rec.get('view_tokens', '?')} / {rec.get('view_ms', '?')}"
                          + ("" if reply["calls"] or reply["content"] else "  (empty reply)"), flush=True)
                    with open(out, "w", encoding="utf-8") as f:
                        json.dump({"views": views, "args": extra, "results": results}, f, ensure_ascii=False, indent=1)
        finally:
            server.terminate()
            try:
                server.wait(15)
            except subprocess.TimeoutExpired:
                server.kill()
    print(f"server log: {logpath}")


def load(paths):   # x.json+y.json: the later files' cases replace the earlier's
    out = None
    for p in paths.split("+"):
        d = json.load(open(p, encoding="utf-8"))
        if out is None:
            out = d
            continue
        keys = {(r["case"], r["sampling"]) for r in d["results"]}
        out["results"] = [r for r in out["results"] if (r["case"], r["sampling"]) not in keys] + d["results"]
    return out


def compare(a_path, b_path):
    a, b = load(a_path), load(b_path)
    print(f"A {a_path} (views={a['views']}), B {b_path} (views={b['views']})")
    print(f"{'case':34} {'sampling':8} {'tokens':>11} {'rounds A -> B':>14} {'tok/round A -> B':>17} {'kept A -> B':>13} "
          f"{'views':>6} {'tok/s A -> B':>15}  same reply")
    bmap = {(r["case"], r["sampling"]): r for r in b["results"]}
    same_all = True
    for x in a["results"]:
        y = bmap.get((x["case"], x["sampling"]))
        if not y:
            continue
        same = x["reply"] == y["reply"]
        same_all = same_all and same
        tx = x["tokens"] / x["rounds"] if x.get("rounds") else 0
        ty = y["tokens"] / y["rounds"] if y.get("rounds") else 0
        print(f"{x['case']:34} {x['sampling']:8} {x['tokens']:5}/{y['tokens']:<5} {x.get('rounds', 0):6} -> {y.get('rounds', 0):<5} "
              f"{tx:7.2f} -> {ty:<7.2f} {x['kept']:5} -> {y['kept']:<5} {y.get('view_kept', 0):6} {x['tok_s']:6.1f} -> {y['tok_s']:<6.1f}  "
              f"{'yes' if same else 'NO'}")
    print("all replies the same" if same_all else "REPLIES DIFFER")
    return 0 if same_all else 1


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "compare":
        sys.exit(compare(sys.argv[2], sys.argv[3]))
    if len(sys.argv) < 4:
        sys.exit(__doc__ or "usage: see the file's head")
    run(sys.argv[1:])
