# vision_real.py - images through the REAL nibbler (GPU tower and engine), end to end: starts nibbler.exe, waits for
# /health, checks the capabilities, sends a drawn picture whose content is known (a red circle left of a blue square on
# white) as a data: URL, prints the answer, sends it again (a cache hit: /metrics engine.vision), and stops nibbler.
# GPU: run it through tools\gpu.ps1 (-Is: gpu.ps1 takes a bare -I itself), the model paths after the exe, e.g.
#   pwsh -File tools\gpu.ps1 -TimeoutSec 240 <basalt>\.venv\Scripts\python.exe -Is tests\server\vision_real.py
#        build\<name>\bin\nibbler.exe --model-dir D:\Nibbler\RadixArk-Qwen4-35B-A3B-NVFP4 --drafter-dir ...
# Exit 0 when the answer names both shapes and both colours and the resend hit the cache.
import base64
import io
import json
import socket
import subprocess
import sys
import time

from PIL import Image, ImageDraw

PORT = 8099


def http(method, path, body=None, timeout=120):
    data = json.dumps(body).encode() if body is not None else b""
    s = socket.create_connection(("127.0.0.1", PORT), timeout=timeout)
    head = f"{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{PORT}\r\nConnection: close\r\n"
    if body is not None:
        head += f"Content-Type: application/json\r\nContent-Length: {len(data)}\r\n"
    s.sendall((head + "\r\n").encode() + data)
    buf = b""
    while True:
        chunk = s.recv(65536)
        if not chunk:
            break
        buf += chunk
    s.close()
    head, _, payload = buf.partition(b"\r\n\r\n")
    status = int(head.split(b" ", 2)[1])
    return status, payload


def picture():
    img = Image.new("RGB", (640, 400), "white")
    d = ImageDraw.Draw(img)
    d.ellipse((60, 100, 260, 300), fill=(220, 20, 20))
    d.rectangle((380, 100, 580, 300), fill=(20, 40, 220))
    out = io.BytesIO()
    img.save(out, "PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


def ask(url):
    body = {"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": "Describe the shapes in this picture: their colours and which is on the left."}]}],
        "max_tokens": 120, "seed": 42, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    t0 = time.perf_counter()
    status, payload = http("POST", "/v1/chat/completions", body)
    ms = (time.perf_counter() - t0) * 1000
    j = json.loads(payload)
    return status, j, ms


def vision_stats():
    _, payload = http("GET", "/metrics")
    return json.loads(payload).get("engine", {}).get("vision", {})


def main():
    args = sys.argv[1:]
    if not args:
        print("usage: vision_real.py nibbler.exe [nibbler arguments ...]")
        return 2
    server = subprocess.Popen([args[0], "--host", "127.0.0.1", "--port", str(PORT), "--slots", "2", "--ctx", "16384",
                               *args[1:]])
    ok = True
    try:
        t0 = time.perf_counter()
        while True:
            if server.poll() is not None:
                print(f"vision_real: nibbler exited with {server.returncode}")
                return 1
            try:
                if http("GET", "/health", timeout=1)[0] == 200:
                    break
            except OSError:
                pass
            if time.perf_counter() - t0 > 180:   # the checkpoint from the USB SSD: about 110 s cold
                print("vision_real: nibbler did not answer /health in 180 s")
                return 1
            time.sleep(0.25)
        print(f"vision_real: nibbler ready in {time.perf_counter() - t0:.1f} s", flush=True)
        props = json.loads(http("GET", "/props")[1])
        print(f"vision_real: /props modalities {props.get('modalities')}, capabilities {props.get('nibbler', {}).get('capabilities')}")
        ok &= bool(props.get("modalities", {}).get("vision"))

        url = picture()
        status, j, ms = ask(url)
        if status != 200:
            print(f"vision_real: HTTP {status}: {json.dumps(j)[:400]}")
            return 1
        text = j["choices"][0]["message"].get("content") or ""
        usage, timings = j.get("usage", {}), j.get("timings", {})
        print(f"vision_real: first request {ms:.0f} ms, prompt {usage.get('prompt_tokens')} tokens read in "
              f"{timings.get('prompt_ms')} ms, {usage.get('completion_tokens')} written")
        print("vision_real: answer: " + text.replace("\n", " ")[:600])
        low = text.lower()
        named = all(w in low for w in ("red", "blue", "circle")) and ("square" in low or "rectangle" in low)
        print(f"vision_real: the answer names red, blue, circle and square: {named}")
        ok &= named

        s1 = vision_stats()
        status2, j2, ms2 = ask(url)
        s2 = vision_stats()
        hit = s2.get("cache_hits", 0) == s1.get("cache_hits", 0) + 1 and s2.get("tower_calls") == s1.get("tower_calls")
        same = status2 == 200 and j2["choices"][0]["message"].get("content") == text
        print(f"vision_real: resent {ms2:.0f} ms, cache hit {hit}, same answer {same}; tower {s2.get('tower_calls')} "
              f"calls, {s2.get('tower_rows')} rows, {s2.get('tower_ms')} ms; {s2.get('tower')}")
        ok &= hit
    finally:
        server.kill()
        server.wait()
    print("vision_real: " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
