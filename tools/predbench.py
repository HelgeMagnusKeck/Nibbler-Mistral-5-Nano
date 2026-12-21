# predbench.py - the speed of OpenAI's `prediction` field (src/engine/README.md "Prediction field"): an edit that
# returns a whole file with one identifier renamed, with and without the prediction (the renamed file), when the prompt
# shows the file with line numbers (as agents' read tools do) and as is; one sampled case; and a request without any
# prediction (new code) to show the rest is unchanged. Each case runs A B B A (without, with, with, without); speeds
# are the server's predicted_per_second. It starts nibbler on port 8096 (never 8085), runs, and stops it.
# GPU: run it through tools\gpu.ps1 (-Is: gpu.ps1 takes a bare -I for itself), e.g.
#   pwsh -File tools\gpu.ps1 -TimeoutSec 400 <basalt>\.venv\Scripts\python.exe -Is tools\predbench.py
#        build\<name>\bin\nibbler.exe [control]
# control: only the request without a prediction. PREDBENCH_ARGS="--copy-wide 128": more nibbler arguments (an
# environment variable, since gpu.ps1 would take arguments that start with - for its own).
# The file is src/engine/policy.cpp as of master 7ba1965 (read with git show, so later edits do not change the case);
# `max_drafts` becomes `draft_cap`.
import json
import os
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8")
PORT = 8096
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def http(path, body=None, timeout=600):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data,
                                 headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def start(exe, extra):
    server = subprocess.Popen([exe, "--host", "127.0.0.1", "--port", str(PORT), "--ctx", "32768", "--slots", "2"] + extra,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0 = time.perf_counter()
    while True:
        if server.poll() is not None:
            raise SystemExit("nibbler exited")
        try:
            if http("/health", timeout=1)[0] == 200:
                break
        except OSError:
            pass
        if time.perf_counter() - t0 > 60:
            server.kill()
            raise SystemExit("nibbler did not answer /health in 60 s")
        time.sleep(0.2)
    print(f"nibbler ready in {time.perf_counter() - t0:.1f} s ({' '.join(extra) or 'defaults'})", flush=True)
    return server


def numbered(text):
    return "".join(f"{i:6}\t{line}\n" for i, line in enumerate(text.split("\n"), 1))


def edit_body(file_text, shown, predicted, temperature):
    view = numbered(file_text) if shown == "numbered" else file_text
    user = ("This is src/engine/policy.cpp as the read tool shows it:\n\n" + view +
            "\n\nRename `max_drafts` to `draft_cap` everywhere in this file. Reply with the whole new file in one ```cpp "
            "block" + (", without the line numbers" if shown == "numbered" else "") + ", and nothing else.")
    body = {"messages": [{"role": "user", "content": user}], "max_tokens": 6000, "seed": 42,
            "temperature": temperature, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}
    if predicted is not None:
        body["prediction"] = {"type": "content", "content": predicted}
    return body


CONTROL = {"messages": [{"role": "user", "content": "Write a C++20 header with a fixed-capacity ring buffer class template "
                                                     "(push, pop, size, full, empty, iterators). Code only."}],
           "max_tokens": 1500, "seed": 42, "temperature": 0, "cache_prompt": False,
           "chat_template_kwargs": {"enable_thinking": False}}


def once(body):
    st, r = http("/v1/chat/completions", body)
    t = r.get("timings", {})
    d = r.get("usage", {}).get("completion_tokens_details") or {}
    return {"tok_s": t.get("predicted_per_second", 0.0), "n": t.get("predicted_n", 0),
            "drafts": (t.get("draft_n_accepted", 0), t.get("draft_n", 0)),
            "acc": d.get("accepted_prediction_tokens"), "rej": d.get("rejected_prediction_tokens"),
            "text": r["choices"][0]["message"].get("content") or ""}


def main():
    args = sys.argv[1:]
    extra = os.environ.get("PREDBENCH_ARGS", "").split()
    exe = args[0]
    only = "control" if "control" in args[1:] else None
    file_text = subprocess.run(["git", "-C", ROOT, "show", "7ba1965:src/engine/policy.cpp"], capture_output=True,
                               text=True, encoding="utf-8", check=True).stdout.rstrip("\n")
    renamed = file_text.replace("max_drafts", "draft_cap")
    predicted = "```cpp\n" + renamed + "\n```"
    cases = [("file with line numbers, greedy", "numbered", 0.0), ("file as is, greedy", "asis", 0.0),
             ("file with line numbers, sampled (T 0.7, seed 42)", "numbered", 0.7)]
    server = start(exe, extra)
    try:
        if only != "control":
            for name, shown, temp in cases:
                runs = {"without": [], "with": []}
                for which in ("without", "with", "with", "without"):
                    runs[which].append(once(edit_body(file_text, shown, predicted if which == "with" else None, temp)))
                a, b = runs["without"], runs["with"]
                ma = sum(x["tok_s"] for x in a) / 2
                mb = sum(x["tok_s"] for x in b) / 2
                same = a[0]["text"] == b[0]["text"] == b[1]["text"] == a[1]["text"]
                print(f"{name}: without {ma:.1f} ({a[0]['tok_s']:.1f} / {a[1]['tok_s']:.1f}), with {mb:.1f} "
                      f"({b[0]['tok_s']:.1f} / {b[1]['tok_s']:.1f}), {100 * (mb / ma - 1):+.0f} %; tokens {a[0]['n']} / "
                      f"{b[0]['n']}; drafts kept {a[0]['drafts'][0]} of {a[0]['drafts'][1]} / {b[0]['drafts'][0]} of "
                      f"{b[0]['drafts'][1]}; accepted / rejected prediction tokens {b[0]['acc']} / {b[0]['rej']}; same text "
                      f"in all four: {same}; answer = predicted: {b[0]['text'].strip() == predicted}", flush=True)
        c = [once(CONTROL) for _ in range(2)]
        print(f"control (new code, no prediction): {c[0]['tok_s']:.1f} / {c[1]['tok_s']:.1f} tok/s, {c[0]['n']} tokens, "
              f"same text: {c[0]['text'] == c[1]['text']}", flush=True)
    finally:
        server.terminate()
        try:
            server.wait(10)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == "__main__":
    main()
