# doc_cache_real.py - the prompt cache on "a new question about the same long document" (2026-12-17), against the REAL
# engine: request 1 = system + a long document (the repo's own sources) + question A; request 2 = a NEW conversation with
# the same system + document + question B; request 2' = the conversation of request 1 continued with question B;
# request 3 = another new conversation with question C (a third question). Prints per request the client time (thinking
# off, max_tokens 4 by default, so about the time to the first token), the engine's prompt_ms and the cached tokens.
# Requests 2 and 3 are then read once more cold (a cache_salt), and their replies compared with the resumed ones.
# Then cache_salt on request 1: a salted repeat must be read cold (cached 0), its salted repeat must hit, another salt
# is cold again. DOC_CACHE_DUMP=<file>: every reply as JSON (to compare runs with an option on and off).
# It starts nibbler (port 8097, never 8085), waits for /health, runs, and stops it (also on failure). GPU: through
# tools\gpu.ps1, e.g.
#   pwsh -File tools\gpu.ps1 -TimeoutSec 300 <basalt>\.venv\Scripts\python.exe -Is tests\server\doc_cache_real.py
#        build\<name>\bin\nibbler.exe [tokens=100000] [reply=4] [cold=N] [args for nibbler ...]
# cold=N: only N cold reads of request 1, each with a fresh cache_salt (the read cost of an option, A B B A).
# The environment passes through (NIBBLER_STAGE2, NIBBLER_PROMPT_*, NIBBLER_SNAP_STRIDE, ...).
import glob
import json
import os
import socket
import subprocess
import sys
import time

PORT = 8097
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPLY = 4   # reply=N: tokens per answer (greedy; longer answers compare the runs' tokens)
SYSTEM = "You are a senior C++ and CUDA reviewer. Answer questions about the code you are given, briefly and exactly."


def http(method, path, body=None, timeout=300):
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


FAILS = []


def expect(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}", flush=True)
    if not ok:
        FAILS.append(what)


def chat(messages, salt=None):
    body = {"messages": messages, "max_tokens": REPLY, "temperature": 0, "reasoning_effort": "off"}
    if salt is not None:
        body["cache_salt"] = salt
    st, text, ms = http("POST", "/v1/chat/completions", body)
    if st != 200:
        raise SystemExit(f"HTTP {st}: {text[:300]}")
    b = json.loads(text)
    u = b["usage"]
    t = b.get("timings", {})
    return {"ms": ms, "prompt": u["prompt_tokens"], "cached": u["prompt_tokens_details"]["cached_tokens"],
            "prompt_ms": t.get("prompt_ms", -1), "reply": b["choices"][0]["message"].get("content") or ""}


DUMP = {}


def show(name, r):
    DUMP[name.strip()] = r["reply"]
    read = r["prompt"] - r["cached"]
    print(f"  {name:<34} prompt {r['prompt']:>7}  cached {r['cached']:>7}  read {read:>7}  engine prompt_ms "
          f"{r['prompt_ms']:>9.1f}  client {r['ms']:>9.1f} ms  {json.dumps(r['reply'][:48])}", flush=True)


def main():
    global REPLY
    if len(sys.argv) < 2:
        raise SystemExit("usage: doc_cache_real.py nibbler.exe [tokens=100000] [reply=4] [nibbler args ...]")
    exe = os.path.abspath(sys.argv[1])
    tokens = 100000
    cold = 0
    extra = []
    for a in sys.argv[2:]:
        if a.startswith("tokens="):
            tokens = int(a[7:])
        elif a.startswith("reply="):
            REPLY = int(a[6:])
        elif a.startswith("cold="):
            cold = int(a[5:])
        else:
            extra.append(a)
    doc = document(int(tokens * 3.3))
    server = subprocess.Popen([exe, "--host", "127.0.0.1", "--port", str(PORT), "--ctx", "262144", "--slots", "2",
                               "--no-vision"] + extra, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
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
            if time.perf_counter() - t0 > 90:
                raise SystemExit("nibbler did not answer /health in 90 s")
            time.sleep(0.2)
        env = " ".join(f"{k}={v}" for k, v in os.environ.items() if k.startswith("NIBBLER_") and k != "NIBBLER_MODELS")
        print(f"nibbler ready in {time.perf_counter() - t0:.1f} s; {env or 'no NIBBLER_ options'} {' '.join(extra)}",
              flush=True)
        sysm = {"role": "system", "content": SYSTEM}
        user_a = {"role": "user", "content": doc + "\n\nQuestion: which file defines the conversation cache, and what does "
                                                   "it match on?"}
        q_b = "\n\nQuestion: how are KV pages shared between conversations?"
        q_c = "\n\nQuestion: where is the HTTP request body parsed?"
        if cold:   # cold=N: only N cold reads of request 1 (a fresh cache_salt each), the read cost alone
            for k in range(cold):
                show(f"1  cold read {k + 1} (salted)", chat([sysm, user_a], salt=f"cold-{time.time_ns()}"))
            return 0
        r1 = chat([sysm, user_a])
        show("1  system + doc + A (cold)", r1)
        r2 = chat([sysm, {"role": "user", "content": doc + q_b}])
        show("2  NEW conversation, doc + B", r2)
        r2c = chat([sysm, user_a, {"role": "assistant", "content": r1["reply"]}, {"role": "user", "content": q_b.strip()}])
        show("2' request 1 continued with B", r2c)
        r3 = chat([sysm, {"role": "user", "content": doc + q_c}])
        show("3  NEW conversation, doc + C", r3)
        r2s = chat([sysm, {"role": "user", "content": doc + q_b}], salt="cold-2")
        show("2  again, read cold (salted)", r2s)
        print(f"  request 2: the same reply resumed and cold: {r2['reply'] == r2s['reply']}", flush=True)
        r3s = chat([sysm, {"role": "user", "content": doc + q_c}], salt="cold-3")
        show("3  again, read cold (salted)", r3s)
        print(f"  request 3: the same reply resumed and cold: {r3['reply'] == r3s['reply']}", flush=True)
        expect(r2c["cached"] >= r1["prompt"] - 8, f"2' resumes at the end of request 1's prompt (cached {r2c['cached']})")
        # cache_salt on the real engine: the same request 1 with a salt is read cold, the same salt then hits
        s1 = chat([sysm, user_a], salt="doc-salt-1")
        show("1  again, cache_salt doc-salt-1", s1)
        s2 = chat([sysm, user_a], salt="doc-salt-1")
        show("1  again, the same salt", s2)
        s3 = chat([sysm, user_a], salt="doc-salt-2")
        show("1  again, another salt", s3)
        expect(s1["cached"] == 0, f"salted repeat of request 1 is read cold (cached {s1['cached']})")
        expect(s2["cached"] >= s1["prompt"] - 8, f"the same salt hits (cached {s2['cached']})")
        expect(s3["cached"] == 0, f"another salt is read cold (cached {s3['cached']})")
        expect(s1["reply"] == r1["reply"], "greedy reply the same cold (salted) and unsalted")
    finally:
        server.kill()
        server.wait()
        if os.environ.get("DOC_CACHE_DUMP"):
            with open(os.environ["DOC_CACHE_DUMP"], "w", encoding="utf-8") as f:
                json.dump(DUMP, f, indent=1, ensure_ascii=False)
    print(f"doc_cache_real: {len(FAILS)} failed")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
