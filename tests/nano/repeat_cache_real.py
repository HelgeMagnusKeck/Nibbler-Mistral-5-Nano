# repeat_cache_real.py - the Nano server's conversation cache on the whole model: the tail snapshot (engine.cpp
# kTailRest, levers 68 and 69: a read keeps a snapshot 2 tokens before its end inside its last chunk, so the same prompt
# sent again reads 2 tokens, and a next turn whose history leaves the written tokens right after the prompt - a client
# that drops the thinking - resumes there) and the system head (lever 69: a snapshot where the system prompt, the tool
# list and the settings end, which a new conversation behind them resumes from, in its slot or copied into another).
# Checks (greedy, thinking off), each reply against the same request read cold (a cache_salt of its own):
#   a ~2.6K-token prompt twice (the second from the cache, the same reply), a short prompt twice, a next turn with the
#   assistant's reply spelled otherwise; two agents behind one ~2K system prompt and tool list (the second resumes at
#   the first [INST]); a ~15K-token prompt (more than one chunk) twice (the second reads 2 tokens).
# Timing: cold reads of the 2.6K prompt with cache_prompt false (no snapshot, the read as before) and with a fresh
# cache_salt (the snapshots inside the chunk), alternating, the engine's prompt_ms.
# It starts nibbler on port 8098 with the arguments given (refuses a port in use; after /health it checks that the
# process it started still runs and its log says it listens there, so a foreign server is never measured), runs, and
# stops only the process it started. The next-turn check needs 3 or more slots (--slots; the cold reads of the sections
# before take slots of their own). GPU: through tools\gpu.ps1, e.g.
#   pwsh -File tools\gpu.ps1 -TimeoutSec 900 <python.exe> -I tests\nano\repeat_cache_real.py
#        build\<name>\bin\nibbler.exe [tokens=2600] [long=15000] [nibbler args ...]
import glob
import json
import os
import socket
import statistics
import subprocess
import sys
import time

PORT = 8098
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPLY = 32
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


def document(chars, files=("src/nano/engine.cpp", "src/nano/forward.cpp")):
    parts, total = [], 0
    for pat in files:
        for p in sorted(glob.glob(os.path.join(REPO, pat))):
            t = open(p, encoding="utf-8", errors="replace").read()
            parts.append(f"===== {os.path.relpath(p, REPO)} =====\n{t}\n")
            total += len(parts[-1])
            if total >= chars:
                return "".join(parts)[:chars]
    return "".join(parts)


def body_of(messages, tools=None):
    body = {"messages": messages, "max_tokens": REPLY, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    if tools:
        body["tools"] = tools
    return body


def chat(messages, salt=None, cache=True, tools=None):
    body = body_of(messages, tools)
    if salt is not None:
        body["cache_salt"] = salt
    if not cache:
        body["cache_prompt"] = False
    st, text, ms = http("POST", "/v1/chat/completions", body)
    if st != 200:
        raise SystemExit(f"HTTP {st}: {text[:300]}")
    b = json.loads(text)
    u = b["usage"]
    t = b.get("timings", {})
    msg = b["choices"][0]["message"]
    return {"ms": ms, "prompt": u["prompt_tokens"], "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
            "prompt_ms": t.get("prompt_ms", -1),
            "reply": (msg.get("reasoning_content") or "") + "|" + (msg.get("content") or "")}


def show(name, r):
    read = r["prompt"] - r["cached"]
    print(f"  {name:<40} prompt {r['prompt']:>6}  cached {r['cached']:>6}  read {read:>6}  prompt_ms "
          f"{r['prompt_ms']:>8.1f}  client {r['ms']:>8.1f} ms  {json.dumps(r['reply'][:40])}", flush=True)


def salt():
    return f"cold-{time.time_ns()}"


def head_tokens(messages, tools):
    """The prompt's tokens before its first [INST] (the system head lever 69 keeps a snapshot at), from the server's own
    rendering (/apply-template) and tokenizer (/tokenize)."""
    st, text, _ = http("POST", "/apply-template", body_of(messages, tools))
    if st != 200:
        raise SystemExit(f"/apply-template: HTTP {st}: {text[:300]}")
    t = json.loads(text)
    prompt, count = t["prompt"], t["token_count"]
    st, text, _ = http("POST", "/tokenize", {"content": prompt, "parse_special": True})
    ids = json.loads(text)["tokens"]
    st, text, _ = http("POST", "/tokenize", {"content": "[INST]", "parse_special": True})
    inst = json.loads(text)["tokens"]
    if len(ids) != count or len(inst) != 1 or inst[0] not in ids:
        raise SystemExit(f"cannot place the first [INST]: {len(ids)} ids (the server's count {count}), [INST] = {inst}")
    return ids.index(inst[0]), count


def agent_tools():
    def fn(name, what, props):
        return {"type": "function", "function": {"name": name, "description": what, "parameters": {
            "type": "object", "properties": {k: {"type": "string", "description": v} for k, v in props.items()},
            "required": list(props)}}}
    return [
        fn("read_file", "Read a text file of the work tree and return its lines with their numbers. Use it before any edit; large "
           "files come back in parts, ask for the next part with the line to start from.",
           {"path": "the file's path relative to the work tree", "start": "the first line to return, counted from 1"}),
        fn("edit_file", "Replace one exact piece of text in a file by another. The old text must occur exactly once; include enough "
           "of the surrounding lines to make it unique. The file must have been read in this conversation.",
           {"path": "the file's path", "old_text": "the text to replace, exactly as it is in the file", "new_text": "its replacement"}),
        fn("run_command", "Run a shell command in the work tree and return what it printed and its exit code. Commands that do not "
           "end within the time limit are stopped. Never start servers or programs that wait for input.",
           {"command": "the command line", "timeout": "seconds to wait at most"}),
        fn("search_code", "Search the work tree's files for a regular expression and return the matching lines with their files "
           "and line numbers, at most two hundred of them.",
           {"pattern": "the regular expression", "glob": "only files whose path matches this pattern, for example src/**/*.cpp"}),
    ]


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: repeat_cache_real.py nibbler.exe [tokens=2600] [nibbler args ...]")
    exe = os.path.abspath(sys.argv[1])
    tokens, long_tokens, extra = 2600, 15000, []
    for a in sys.argv[2:]:
        if a.startswith("tokens="):
            tokens = int(a[7:])
        elif a.startswith("long="):
            long_tokens = int(a[5:])
        else:
            extra.append(a)
    with socket.socket() as probe:   # another server on the port: refuse, never stop what this script did not start
        if probe.connect_ex(("127.0.0.1", PORT)) == 0:
            raise SystemExit(f"port {PORT} is in use: not starting a second server")
    doc = document(int(tokens * 2.9))
    doc_b = document(int(long_tokens * 2.9), ("src/nano/forward.cpp", "src/nano/engine.cpp"))
    agent_system = ("You are a coding agent working in a C++ and CUDA repository. Follow the project notes below exactly.\n\n" +
                    open(os.path.join(REPO, "src", "nano", "README.md"), encoding="utf-8", errors="replace").read()[:5200])
    log_path = os.path.join(os.path.dirname(exe), f"repeat-cache-{PORT}.log")
    log = open(log_path, "w")
    server = subprocess.Popen([exe, "--host", "127.0.0.1", "--port", str(PORT)] + extra, stdout=log, stderr=subprocess.STDOUT)
    fails = 0

    def check(ok, what):
        nonlocal fails
        fails += 0 if ok else 1
        print(f"     {'ok  ' if ok else 'FAIL'} {what}", flush=True)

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
        # the answer must come from the process started here: still running, and its log names this port
        listen = f"on http://127.0.0.1:{PORT},"
        for _ in range(20):
            if server.poll() is not None:
                raise SystemExit("nibbler exited (another server answers on the port?)")
            log.flush()
            if listen in open(log_path, encoding="utf-8", errors="replace").read():
                break
            time.sleep(0.5)
        else:
            raise SystemExit(f"the started nibbler's log does not say it listens {listen!r}: another server answers on the port")
        print(f"nibbler ready in {time.perf_counter() - t0:.1f} s; {' '.join(extra)}", flush=True)
        sysm = {"role": "system", "content": SYSTEM}
        long_msgs = [sysm, {"role": "user", "content": doc + "\n\nQuestion: which function picks the slot for a new request?"}]
        short_msgs = [{"role": "user", "content": "Name three prime numbers below twenty."}]
        show("warm-up (salted)", chat(short_msgs, salt=salt()))

        print("cold reads of the long prompt: cache_prompt false (no snapshot) / a fresh cache_salt (tail snapshot)", flush=True)
        off, on = [], []
        for k, kind in enumerate("ABBAAB"):
            r = chat(long_msgs, cache=False) if kind == "A" else chat(long_msgs, salt=salt())
            (off if kind == "A" else on).append(r["prompt_ms"])
            show(f"cold {k + 1}: " + ("cache_prompt false" if kind == "A" else "salted, tail snapshot"), r)
        print(f"  prompt_ms median: without snapshot {statistics.median(off):.1f}, with the tail snapshot {statistics.median(on):.1f} "
              f"({(statistics.median(on) / statistics.median(off) - 1) * 100:+.1f} %)", flush=True)

        print("the long prompt twice, then cold", flush=True)
        r1 = chat(long_msgs)
        show("1  long prompt", r1)
        r2 = chat(long_msgs)
        show("2  long prompt again", r2)
        check(r1["cached"] == 0 and r2["cached"] == r2["prompt"] - 2,
              f"the second send from the cache: {r2['cached']} of {r2['prompt']} (expected {r2['prompt'] - 2}; the first {r1['cached']})")
        check(r2["reply"] == r1["reply"], "the same reply resumed and read")
        rc = chat(long_msgs, salt=salt())
        show("   long prompt, cold (salted)", rc)
        check(rc["reply"] == r1["reply"], "the same reply as a cold read")

        print("a short prompt twice", flush=True)
        s1 = chat(short_msgs)
        show("1  short prompt", s1)
        s2 = chat(short_msgs)
        show("2  short prompt again", s2)
        check(s2["cached"] == s2["prompt"] - 2, f"the second send from the cache: {s2['cached']} of {s2['prompt']}")
        check(s2["reply"] == s1["reply"], "the same reply")

        print("a next turn with the assistant's reply spelled otherwise (the history leaves the written tokens)", flush=True)
        turn2 = long_msgs + [{"role": "assistant", "content": "The function is choose_slot in engine.cpp."},
                             {"role": "user", "content": "And which rule does it apply when no slot shares a prefix?"}]
        t2 = chat(turn2)
        show("3  next turn", t2)
        check(t2["cached"] == r2["prompt"] - 2, f"resumed from the long prompt's tail: {t2['cached']} (expected {r2['prompt'] - 2})")
        t2c = chat(turn2, salt=salt())
        show("   next turn, cold (salted)", t2c)
        check(t2c["reply"] == t2["reply"], "the same reply as a cold read")

        print("two agents behind one system prompt and tool list (lever 69: the system head end)", flush=True)
        tools = agent_tools()
        asys = {"role": "system", "content": agent_system}
        q1 = [asys, {"role": "user", "content": "Find where the engine picks a slot for a new request and explain the rule."}]
        q2 = [asys, {"role": "user", "content": "Which test checks the conversation cache, and how do I run it?"}]
        head, _ = head_tokens(q2, tools)
        a1 = chat(q1, tools=tools)
        show("1  agent A", a1)
        a2 = chat(q2, tools=tools)
        show("2  agent B, the same system prompt and tools", a2)
        check(a2["cached"] == head, f"agent B resumes at the system head's end: {a2['cached']} (expected {head} of {a2['prompt']})")
        a2c = chat(q2, salt=salt(), tools=tools)
        show("   agent B, cold (salted)", a2c)
        check(a2c["reply"] == a2["reply"], "the same reply as a cold read")
        a1b = chat(q1, tools=tools)
        show("3  agent A again", a1b)
        check(a1b["cached"] == a1b["prompt"] - 2 and a1b["reply"] == a1["reply"],
              f"agent A again from its tail: {a1b['cached']} of {a1b['prompt']}, the same reply")

        print(f"a prompt of about {long_tokens} tokens (more than one chunk) twice", flush=True)
        long_b = [sysm, {"role": "user", "content": "Document B:\n" + doc_b + "\n\nQuestion: what does run_snap do?"}]
        b1 = chat(long_b)
        show("1  long prompt B", b1)
        b2 = chat(long_b)
        show("2  long prompt B again", b2)
        check(b2["cached"] == b2["prompt"] - 2,
              f"the second send reads 2 tokens: {b2['cached']} of {b2['prompt']} from the cache (the first {b1['cached']})")
        check(b2["reply"] == b1["reply"], "the same reply resumed and read")
        bc = chat(long_b, salt=salt())
        show("   long prompt B, cold (salted)", bc)
        check(bc["reply"] == b1["reply"], "the same reply as a cold read")
    finally:
        server.kill()
        server.wait()
        log.close()
    print(f"repeat_cache_real: {fails} checks failed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
