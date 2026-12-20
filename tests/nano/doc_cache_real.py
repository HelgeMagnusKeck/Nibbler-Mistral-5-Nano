# doc_cache_real.py - a measurement for the Nano server's conversation cache on a long document (lever 32): request 1 =
# system + a long document (this repo's sources) + question A; 2 = a NEW conversation, the same document + question B;
# 3 = the same with question C; 4 = the document with a line added at 80 % + question B; 5 = one added at 50 % + A
# (request 5 shares with request 4's conversation up to the 50 % point: one conversation per slot).
# Per request: prompt tokens, cached, read again, the engine's prompt_ms and the client's time (thinking off, a short
# greedy reply: about the time to the first token). Then requests 2 to 5 again read cold (a cache_salt each) and their
# replies compared with the resumed ones (greedy: a resume must give the tokens of a cold read).
# It starts nibbler on port 8097 with the arguments given (e.g. start-nano.ps1 -Best's), waits for /health, runs and
# stops it. GPU: through tools\gpu.ps1, e.g.
#   pwsh -File tools\gpu.ps1 -TimeoutSec 900 <basalt>\.venv\Scripts\python.exe -I tests\nano\doc_cache_real.py
#        build\<name>\bin\nibbler.exe [tokens=34000] [reply=16] [nibbler args ...]
import glob
import json
import os
import socket
import subprocess
import sys
import time

PORT = 8097
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPLY = 16
SYSTEM = "You are a senior C++ and CUDA reviewer. Answer questions about the code you are given, briefly and exactly."


def http(method, path, body=None, timeout=600):
    data = json.dumps(body).encode() if body is not None else b""
    s = socket.create_connection(("127.0.0.1", PORT), timeout=timeout)
    head = f"{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{PORT}\r\nConnection: close\r\n"
    if body is not None:
        head += f"Content-Type: application/json\r\nContent-Length: {len(data)}\r\n"
    t0 = time.perf_counter()
    s.sendall((head + "\r\n").encode() + data)
    buf = b""
    while True:
        chunk = s.recv(1 << 20)
        if not chunk:
            break
        buf += chunk
    s.close()
    ms = (time.perf_counter() - t0) * 1000
    head, _, payload = buf.partition(b"\r\n\r\n")
    status = int(head.split(b" ")[1])
    if b"chunked" in head.lower():
        out, rest = b"", payload
        while rest:
            n, _, rest = rest.partition(b"\r\n")
            n = int(n, 16)
            if n == 0:
                break
            out += rest[:n]
            rest = rest[n + 2:]
        payload = out
    return status, payload.decode("utf-8", "replace"), ms


def document(chars):
    parts, total = [], 0
    for pat in ("src/engine/*.cpp", "src/engine/*.h", "src/server/*.cpp", "src/server/*.h", "src/kern/*/*.cu",
                "src/kern/*/*.h", "src/chat/*.cpp", "src/text/*.cpp", "src/load/*.cpp"):
        for p in sorted(glob.glob(os.path.join(REPO, pat))):
            t = open(p, encoding="utf-8", errors="replace").read()
            parts.append(f"===== {os.path.relpath(p, REPO)} =====\n{t}\n")
            total += len(parts[-1])
            if total >= chars:
                return "".join(parts)[:chars]
    return "".join(parts)


def edited(doc, frac):
    at = doc.index("\n", int(len(doc) * frac)) + 1
    return doc[:at] + "// NOTE: this line was changed by the reviewer.\n" + doc[at:]


def chat(messages, salt=None):
    body = {"messages": messages, "max_tokens": REPLY, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    if salt is not None:
        body["cache_salt"] = salt
    st, text, ms = http("POST", "/v1/chat/completions", body)
    if st != 200:
        raise SystemExit(f"HTTP {st}: {text[:300]}")
    b = json.loads(text)
    u = b["usage"]
    t = b.get("timings", {})
    msg = b["choices"][0]["message"]
    return {"ms": ms, "prompt": u["prompt_tokens"], "cached": u.get("prompt_tokens_details", {}).get("cached_tokens", 0),
            "prompt_ms": t.get("prompt_ms", -1),
            "reply": (msg.get("reasoning_content") or "") + "|" + (msg.get("content") or "")}


def show(name, r):
    read = r["prompt"] - r["cached"]
    print(f"  {name:<36} prompt {r['prompt']:>7}  cached {r['cached']:>7}  read {read:>7}  prompt_ms "
          f"{r['prompt_ms']:>8.1f}  client {r['ms']:>8.1f} ms  {json.dumps(r['reply'][:48])}", flush=True)


def main():
    global REPLY
    if len(sys.argv) < 2:
        raise SystemExit("usage: doc_cache_real.py nibbler.exe [tokens=34000] [reply=16] [nibbler args ...]")
    exe = os.path.abspath(sys.argv[1])
    tokens, extra = 34000, []
    for a in sys.argv[2:]:
        if a.startswith("tokens="):
            tokens = int(a[7:])
        elif a.startswith("reply="):
            REPLY = int(a[6:])
        else:
            extra.append(a)
    doc = document(int(tokens * 3.0))
    log = open(os.path.join(os.path.dirname(exe), f"doc-cache-{PORT}.log"), "w")
    server = subprocess.Popen([exe, "--host", "127.0.0.1", "--port", str(PORT)] + extra, stdout=log, stderr=subprocess.STDOUT)
    fails = 0
    try:
        t0 = time.perf_counter()
        while True:
            if server.poll() is not None:
                raise SystemExit("nibbler exited")
            try:
                if http("GET", "/health", timeout=1)[0] == 200:
                    break
            except OSError:
                pass
            if time.perf_counter() - t0 > 600:
                raise SystemExit("nibbler did not answer /health in 600 s")
            time.sleep(0.5)
        print(f"nibbler ready in {time.perf_counter() - t0:.1f} s; {' '.join(extra)}", flush=True)
        sysm = {"role": "system", "content": SYSTEM}
        qa = "\n\nQuestion: which file defines the conversation cache, and what does it match on?"
        qb = "\n\nQuestion: how are KV pages shared between conversations?"
        qc = "\n\nQuestion: where is the HTTP request body parsed?"
        cases = [("1  doc + A (cold)", doc + qa), ("2  NEW conversation, doc + B", doc + qb),
                 ("3  NEW conversation, doc + C", doc + qc), ("4  doc edited at 80 % + B", edited(doc, 0.8) + qb),
                 ("5  doc edited at 50 % + A", edited(doc, 0.5) + qa)]
        got = []
        for name, text in cases:
            r = chat([sysm, {"role": "user", "content": text}])
            show(name, r)
            got.append(r)
        for k, (name, text) in enumerate(cases[1:], start=1):
            r = chat([sysm, {"role": "user", "content": text}], salt=f"cold-{k}-{time.time_ns()}")
            same = r["reply"] == got[k]["reply"]
            fails += 0 if same else 1
            show(name[:2] + " again, cold (salted)", r)
            print(f"     {'ok  ' if same else 'FAIL'} the same reply resumed and cold", flush=True)
    finally:
        server.kill()
        server.wait()
        log.close()
    print(f"doc_cache_real: {fails} replies differ")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
