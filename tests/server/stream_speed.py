# stream_speed.py - a measurement, not a test: the writing speed as a streaming client sees it (a timestamp per SSE
# event) next to the server's own `timings` (the engine's clock, which is what speed-test.ps1 reports), for the
# requests of the user's speed test (Video/LlamaServer/speed-test.ps1, New-Body: stream, timings_per_token,
# return_progress, seed 42, cache_prompt false, thinking off unless a think test). It starts nibbler, waits for
# /health, runs the cases one after the other, and stops it. GPU: run it through tools\gpu.ps1, e.g.
#   pwsh -File tools\gpu.ps1 -TimeoutSec 90 <basalt>\.venv\Scripts\python.exe -I tests\server\stream_speed.py
#        build\<name>\bin\nibbler.exe new par:1 par:4
# Cases: new (C++ new code, 1536 tokens), think (C++ think, then code, 6144), par:N (N at once, C# new code, 1536
# each; "together" = all tokens / wall time, as the speed test's parallel group). Port 8097 (--port P).
# With NIBBLER_TRACE=<file> in the environment the engine writes its per-round host times (src/engine/README.md).
import json
import socket
import subprocess
import sys
import threading
import time

CPP_NEW = ("Write a header-only C++20 class template: a thread-safe LRU cache whose entries also expire after a TTL "
           "(std::chrono). Include doc comments, then a few GoogleTest tests.")
CPP_THINK = ("Implement a lock-free single-producer/single-consumer ring buffer in C++20 with try_push/try_pop and "
             "correct memory ordering. Explain the memory ordering briefly, then give the code.")
CS_NEW = ("Write a C# 12 class: a thread-safe LRU cache whose entries also expire after a TTL (TimeProvider). Include "
          "XML doc comments, then a few xUnit tests.")


def request(port, prompt, max_tokens, think):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "seed": 42,
            "cache_prompt": False, "stream": True, "timings_per_token": True, "return_progress": True}
    if not think:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    data = json.dumps(body).encode()
    t0 = time.perf_counter()
    s = socket.create_connection(("127.0.0.1", port), timeout=300)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    s.sendall((f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\n"
               f"Content-Length: {len(data)}\r\nConnection: close\r\n\r\n").encode() + data)
    buf = b""
    points = []   # (ms since the request was sent, tokens so far by the running timings)
    final = None
    while True:
        chunk = s.recv(65536)
        now = (time.perf_counter() - t0) * 1000
        if not chunk:
            break
        buf += chunk
        while b"\n\n" in buf:
            event, buf = buf.split(b"\n\n", 1)
            line = event.decode("utf-8", "replace")
            if "data: {" not in line:
                continue
            j = json.loads(line[line.index("data: ") + 6:])
            choices = j.get("choices") or []
            if not choices or not j.get("timings"):
                continue
            if choices[0].get("finish_reason"):
                final = j["timings"]
            else:
                points.append((now, j["timings"]["predicted_n"]))
    s.close()
    (t_first, n_first), (t_last, n_last) = points[0], points[-1]
    times = sorted({t for t, _ in points})
    gaps = [b - a for a, b in zip(times, times[1:])]
    return {"client_tps": (n_last - n_first) * 1000 / max(t_last - t_first, 1e-9), "first_ms": t_first,
            "end_ms": now, "max_gap_ms": max(gaps) if gaps else 0.0, "final": final}


def run_case(port, case):
    if case.startswith("par:"):
        n = int(case[4:])
        prompt, max_tokens, think = CS_NEW, 1536, False
    else:
        n = 1
        prompt, max_tokens, think = (CPP_THINK, 6144, True) if case == "think" else (CPP_NEW, 1536, False)
    out = [None] * n
    t0 = time.perf_counter()
    threads = [threading.Thread(target=lambda i=i: out.__setitem__(i, request(port, prompt, max_tokens, think)))
               for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    tokens = sum(r["final"]["predicted_n"] for r in out)
    engine = [r["final"]["predicted_per_second"] for r in out]
    client = [r["client_tps"] for r in out]
    f = out[0]["final"]
    print(f"{case}: engine {min(engine):.1f}..{max(engine):.1f} tok/s, client {min(client):.1f}..{max(client):.1f} "
          f"tok/s; {tokens} tokens in {wall:.2f} s = {tokens / wall:.1f} tok/s together; prompt {f['prompt_n']} in "
          f"{f['prompt_ms']} ms, first token {min(r['first_ms'] for r in out):.0f}..{max(r['first_ms'] for r in out):.0f}"
          f" ms; drafts {sum(r['final']['draft_n_accepted'] for r in out)}/{sum(r['final']['draft_n'] for r in out)}; "
          f"longest gap between events {max(r['max_gap_ms'] for r in out):.0f} ms", flush=True)


def main():
    args = sys.argv[1:]
    if not args:
        print("usage: stream_speed.py nibbler.exe [--port P] [new|think|par:N ...]")
        return 2
    exe, port, cases = args[0], 8097, []
    i = 1
    while i < len(args):
        if args[i] == "--port":
            port = int(args[i + 1])
            i += 2
        else:
            cases.append(args[i])
            i += 1
    cases = cases or ["new", "par:1", "par:4"]
    server = subprocess.Popen([exe, "--host", "127.0.0.1", "--port", str(port)], stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL)
    try:
        t0 = time.perf_counter()
        while True:
            if server.poll() is not None:
                print("nibbler exited")
                return 1
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=1) as s:
                    s.sendall(f"GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n".encode())
                    if s.recv(64).startswith(b"HTTP/1.1 200"):
                        break
            except OSError:
                pass
            if time.perf_counter() - t0 > 40:
                print("nibbler did not answer /health in 40 s")
                return 1
            time.sleep(0.2)
        print(f"nibbler ready in {time.perf_counter() - t0:.1f} s", flush=True)
        for case in cases:
            run_case(port, case)
    finally:
        server.kill()
        server.wait()
    return 0


if __name__ == "__main__":
    sys.exit(main())
