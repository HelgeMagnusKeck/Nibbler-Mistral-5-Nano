# think_real.py - the server's thinking cases (tests/server think, there against the FakeEngine) against the REAL engine,
# whose ThinkControl (M8) ends the thinking in the same pass; and the before/after measurement of a thinking request
# that reaches a small budget. It starts nibbler (port 8098, never 8085), waits for /health, runs, and stops it (also
# on failure). GPU: run it through tools\gpu.ps1 (-Is: gpu.ps1 takes a bare -I for itself), e.g.
#   pwsh -File tools\gpu.ps1 -TimeoutSec 90 <basalt>\.venv\Scripts\python.exe -Is tests\server\think_real.py
#        build\<name>\bin\nibbler.exe check
#   ... think_real.py build\<name>\bin\nibbler.exe measure on|off [N] [budget]
# check: answer room, explicit budget, Messages budget_tokens, Responses reasoning tokens, forced named call after the
#   wrap-up, forced required call after the model's own </think>, a loop of one token (--thinking-loop 32): reply
#   shape as the FakeEngine cases check it, and every request is ONE engine pass (NIBBLER_TRACE request lines).
# measure: N (3) requests "think, then C++" with thinking_budget_tokens (300) and max_tokens 700, each with its own
#   prompt (no cache hits), seed 42; off = NIBBLER_THINK_CONTROL=0 (the server's second pass, as before M8). Prints per
#   request: client time to the last byte, engine passes, tokens the engine wrote after the budget that were dropped,
#   whole rounds after the budget point (wasted), and prompt tokens read again by the second pass. THINK_REAL_DUMP=<path>
#   writes each reply and its trace rows to <path>-<mode>-<k>.json (the two modes give the same replies).
import json
import os
import socket
import subprocess
import sys
import tempfile
import time

PORT = 8098
WRAP = "I have thought about this long enough; time to give my answer."
CPP_THINK = ("Implement a lock-free single-producer/single-consumer ring buffer in C++20 with try_push/try_pop and "
             "correct memory ordering. Explain the memory ordering briefly, then give the code.")
TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Read a file of the repository",
                                           "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                                                          "required": ["path"]}}},
         {"type": "function", "function": {"name": "run_command", "description": "Run a shell command",
                                           "parameters": {"type": "object", "properties": {"command": {"type": "string"}},
                                                          "required": ["command"]}}}]


def http(method, path, body=None, timeout=120):
    data = json.dumps(body).encode() if body is not None else b""
    s = socket.create_connection(("127.0.0.1", PORT), timeout=timeout)
    head = f"{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{PORT}\r\nConnection: close\r\n"
    if body is not None:
        head += f"Content-Type: application/json\r\nContent-Length: {len(data)}\r\n"
    t0 = time.perf_counter()
    s.sendall((head + "\r\n").encode() + data)
    buf = b""
    while True:
        chunk = s.recv(65536)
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


def start(env_extra, args):
    trace = tempfile.NamedTemporaryFile(prefix="nibbler-trace-", suffix=".txt", delete=False)
    trace.close()
    os.remove(trace.name)
    env = dict(os.environ, NIBBLER_TRACE=trace.name, **env_extra)
    server = subprocess.Popen([EXE, "--host", "127.0.0.1", "--port", str(PORT), "--ctx", "16384", "--slots", "2"] + args,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    t0 = time.perf_counter()
    while True:
        if server.poll() is not None:
            raise SystemExit("nibbler exited")
        try:
            if http("GET", "/health", timeout=1)[0] == 200:
                break
        except OSError:
            pass
        if time.perf_counter() - t0 > 40:
            server.kill()
            raise SystemExit("nibbler did not answer /health in 40 s")
        time.sleep(0.2)
    print(f"nibbler ready in {time.perf_counter() - t0:.1f} s ({' '.join(f'{k}={v}' for k, v in env_extra.items()) or 'default'})",
          flush=True)
    return server, trace.name


def trace_requests(path):
    """The trace's request lines and decode rows in order: [('req', dict) | ('row', rows, tokens)]."""
    items = []
    if not os.path.exists(path):
        return items
    for line in open(path, encoding="utf-8"):
        if line.startswith("# request"):
            f = line.split()[2:]
            items.append(("req", {f[i]: float(f[i + 1]) for i in range(0, len(f), 2)}))
        elif not line.startswith("#") and line.strip():
            p = line.split()
            items.append(("row", int(p[1]), int(p[2])))
    return items


FAILS = []


def expect(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}", flush=True)
    if not ok:
        FAILS.append(what)


def chat(body):
    status, text, ms = http("POST", "/v1/chat/completions", body)
    return status, (json.loads(text) if text.startswith("{") else {"raw": text}), ms


def check():
    server, trace = start({}, ["--thinking-loop", "32"])
    try:
        seen = 0

        def passes():
            nonlocal seen
            reqs = [x for x in trace_requests(trace) if x[0] == "req"]
            n = len(reqs) - seen
            seen = len(reqs)
            return n

        def msg(body):
            return body["choices"][0]["message"]

        def ntok(text):   # the chat route reports no reasoning_tokens: count the reasoning text's ids
            st, t, _ = http("POST", "/tokenize", {"content": text})
            return len(json.loads(t)["tokens"]) if st == 200 else -1

        base = {"seed": 42, "temperature": 0}
        # answer room: cap 200 keeps 100 for the answer: 84 thinking tokens, the 16-token wrap-up, the answer
        st, b, ms = chat({**base, "messages": [{"role": "user", "content": CPP_THINK}], "max_tokens": 200,
                          "reasoning_effort": "high"})
        m = msg(b) if st == 200 else {}
        u = b.get("usage", {})
        r = m.get("reasoning_content") or ""
        n = ntok(r)
        expect(st == 200 and r.endswith(WRAP) and m.get("content") and 97 <= n <= 103 and u.get("completion_tokens") == 200,
               f"answer room: reasoning ends with the wrap-up, about 84 + 16 reasoning ids ({n} by /tokenize, the </think> "
               f"not in the text), 200 in all ({u.get('completion_tokens')}, {ms:.0f} ms)")
        expect(passes() == 1, "answer room: one engine pass")
        # an explicit budget below the room
        st, b, ms = chat({**base, "messages": [{"role": "user", "content": "(b) " + CPP_THINK}], "max_tokens": 300,
                          "reasoning_effort": "high", "thinking_budget_tokens": 50})
        m = msg(b) if st == 200 else {}
        u = b.get("usage", {})
        r = m.get("reasoning_content") or ""
        n = ntok(r)
        expect(st == 200 and r.endswith(WRAP) and 63 <= n <= 69,
               f"budget 50: about 50 + 16 reasoning ids ({n} by /tokenize, {u.get('completion_tokens')} in all, {ms:.0f} ms)")
        expect(passes() == 1, "budget 50: one engine pass")
        # Messages: thinking.budget_tokens
        st, text, ms = http("POST", "/v1/messages", {"max_tokens": 200, "temperature": 0, "thinking": {"type": "enabled", "budget_tokens": 40},
                                                     "messages": [{"role": "user", "content": "(c) " + CPP_THINK}]})
        b = json.loads(text) if st == 200 else {}
        blocks = b.get("content", [])
        expect(st == 200 and blocks and blocks[0].get("type") == "thinking" and blocks[0].get("thinking", "").endswith(WRAP) and
               len(blocks) > 1 and blocks[1].get("type") == "text",
               f"messages budget_tokens 40: thinking block ends with the wrap-up, then text ({b.get('stop_reason')}, {ms:.0f} ms)")
        expect(passes() == 1, "messages: one engine pass")
        # Responses: the reasoning tokens include the wrap-up
        st, text, ms = http("POST", "/v1/responses", {"max_output_tokens": 200, "temperature": 0, "reasoning": {"effort": "high"},
                                                      "input": "(d) " + CPP_THINK})
        b = json.loads(text) if st == 200 else {}
        rt = b.get("usage", {}).get("output_tokens_details", {}).get("reasoning_tokens")
        expect(st == 200 and rt == 100, f"responses: 100 reasoning tokens ({rt}, {b.get('status')}, {ms:.0f} ms)")
        expect(passes() == 1, "responses: one engine pass")
        # a forced named call after the wrap-up
        st, b, ms = chat({**base, "messages": [{"role": "user", "content": "Plan carefully how to find the largest file in this repository with one shell command, then run it."}],
                          "tools": TOOLS, "tool_choice": {"type": "function", "function": {"name": "run_command"}},
                          "max_tokens": 400, "reasoning_effort": "high", "thinking_budget_tokens": 30})
        m = msg(b) if st == 200 else {}
        calls = m.get("tool_calls") or []
        expect(st == 200 and (m.get("reasoning_content") or "").endswith(WRAP) and len(calls) == 1 and
               calls[0]["function"]["name"] == "run_command" and b["choices"][0]["finish_reason"] == "tool_calls",
               f"forced named call after the wrap-up: {[c['function']['name'] + c['function']['arguments'][:60] for c in calls]} "
               f"{b.get('choices', [{}])[0].get('finish_reason')} ({ms:.0f} ms)")
        expect(passes() == 1, "forced named call: one engine pass")
        # a forced required call after the model's own </think>
        st, b, ms = chat({**base, "messages": [{"role": "user", "content": "What port is set in config/server.toml? Use a tool."}],
                          "tools": TOOLS, "tool_choice": "required", "max_tokens": 600, "reasoning_effort": "high"})
        m = msg(b) if st == 200 else {}
        calls = m.get("tool_calls") or []
        # (greedy, the model may close the thinking at once: the reasoning may be empty)
        expect(st == 200 and WRAP not in (m.get("reasoning_content") or "") and len(calls) == 1 and
               b["choices"][0]["finish_reason"] == "tool_calls",
               f"forced required call after the model's </think>: {[c['function']['name'] + c['function']['arguments'][:60] for c in calls]} "
               f"{b.get('choices', [{}])[0].get('finish_reason')}, reasoning ...{(m.get('reasoning_content') or '')[-50:]!r} ({ms:.0f} ms)")
        expect(passes() == 1, "forced required call: one engine pass")
        # a loop of one token inside the thinking: closed after 32 (--thinking-loop 32)
        st, b, ms = chat({**base, "messages": [{"role": "user", "content": "In your reasoning, first write the word go 60 times "
                                                "in a row, separated by spaces. Then answer: what is 2+2?"}],
                          "max_tokens": 600, "reasoning_effort": "high"})
        m = msg(b) if st == 200 else {}
        r = m.get("reasoning_content") or ""
        looped = r.rstrip().endswith(" go" * 8)
        print(f"  loop: reasoning ends '...{r[-60:]!r}', content '{(m.get('content') or '')[:40]!r}' ({ms:.0f} ms)")
        if looped:
            expect(m.get("content") and WRAP not in r and r.count("go") >= 32, "loop: closed after 32 equal tokens, then the answer")
        else:
            print("  note: the model did not repeat one token in its reasoning; the loop rule was not reached here "
                  "(forward_tests think batch covers it)")
        expect(passes() == 1, "loop: one engine pass")
    finally:
        server.kill()
        server.wait()
        if os.path.exists(trace):
            os.remove(trace)
    print(f"think_real check: {len(FAILS)} failed")
    return 1 if FAILS else 0


def measure(mode, n, budget):
    env = {"NIBBLER_THINK_CONTROL": "0"} if mode == "off" else {}
    server, trace = start(env, [])
    rows = []
    try:
        for k in range(n):
            before = len(trace_requests(trace))
            body = {"messages": [{"role": "user", "content": f"(run {k + 1}) " + CPP_THINK}], "max_tokens": 700,
                    "seed": 42, "stream": True, "timings_per_token": True, "thinking_budget_tokens": budget}
            st, text, ms = http("POST", "/v1/chat/completions", body)
            final = None
            reply = ""
            for ev in text.split("\n\n"):
                if ev.startswith("data: {"):
                    j = json.loads(ev[6:])
                    if j.get("choices"):
                        d = j["choices"][0].get("delta") or {}
                        reply += (d.get("reasoning_content") or "") + (d.get("content") or "")
                    if j.get("choices") and j["choices"][0].get("finish_reason") and j.get("timings"):
                        final = j["timings"]
            time.sleep(0.3)   # the trace is written when the engine falls idle
            items = trace_requests(trace)[before:]
            reqs = [x[1] for x in items if x[0] == "req"]
            # pass 1's rounds: the rows before its request line; tokens past the budget were dropped (2 passes)
            wasted_tok = wasted_rounds = 0
            if len(reqs) >= 2:
                got = 0
                for x in items:
                    if x[0] == "req":
                        break
                    if x[1] > 0:
                        if got >= budget:
                            wasted_rounds += 1
                        got += x[2]
                wasted_tok = int(reqs[0]["generated"]) - budget
            reread = int(sum(r["read"] for r in reqs[1:]))
            rows.append((ms, len(reqs), wasted_tok, wasted_rounds, reread, final))
            if os.environ.get("THINK_REAL_DUMP"):   # the reply and the trace rows, to compare the two modes
                with open(f"{os.environ['THINK_REAL_DUMP']}-{mode}-{k + 1}.json", "w", encoding="utf-8") as f:
                    json.dump({"reply": reply, "trace": items}, f)
            print(f"  {mode} run {k + 1}: {ms:.0f} ms to the last byte, {len(reqs)} engine pass(es), {wasted_tok} tokens and "
                  f"{wasted_rounds} whole rounds after the budget dropped, {reread} prompt tokens read again; engine "
                  f"{final['predicted_n']} tokens, prompt {final['prompt_ms']} ms, decode {final['predicted_ms']} ms",
                  flush=True)
    finally:
        server.kill()
        server.wait()
        if os.path.exists(trace):
            os.remove(trace)
    ms = sorted(r[0] for r in rows)
    print(f"measure {mode}: median {ms[len(ms) // 2]:.0f} ms to the last byte over {n} requests")
    return 0


def main():
    global EXE
    args = sys.argv[1:]
    if not args:
        print(__doc__ if __doc__ else "usage: think_real.py nibbler.exe check | measure on|off [N] [budget]")
        return 2
    EXE = args[0]
    what = args[1] if len(args) > 1 else "check"
    if what == "measure":
        return measure(args[2] if len(args) > 2 else "on", int(args[3]) if len(args) > 3 else 3,
                       int(args[4]) if len(args) > 4 else 300)
    return check()


if __name__ == "__main__":
    sys.exit(main())
