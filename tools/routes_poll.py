# routes_poll.py - a viewer of the model view (GET /api/routes, src/server/README.md "Model view") without the app:
# polls a running nibbler N times a second and checks what it gets. No GPU of its own (it only talks HTTP), so it
# runs beside a server that was started through tools\gpu.ps1 (or beside tests\server\stream_speed.py's server).
#
#   python -I tools\routes_poll.py --port 8097 [--hz 30] [--seconds 60] [--key K]
#       poll until the time is up or the server goes away; print polls, records, gaps, drops, bad records, poll time.
#   python -I tools\routes_poll.py --port 8097 --check [--key K]
#       the real-run check: (1) a greedy request with nobody watching (no poll for 2.5 s before it) and (2) the same
#       request while polling at --hz: equal text (the model view changes no token); (3) every record of (2): 40 x 8
#       distinct experts < 256, seqs contiguous; (4) the records of request (2) spell its text: the prompt's last token
#       first, then every written token but the last; (5) the routes vary (layer-wise expert union over the run).
#       Prints the text's SHA-256 so two builds can be compared. Exit 0 / 1.
import argparse
import hashlib
import http.client
import json
import socket
import sys
import threading
import time

PROMPT = ("<|im_start|>user\nWrite a short C++ function that reverses a singly linked list, with a one-line comment."
          "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def call(port, method, path, body=None, key=None, timeout=300):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    h = {"Content-Type": "application/json"}
    if key:
        h["Authorization"] = "Bearer " + key
    c.request(method, path, body=json.dumps(body) if body is not None else None, headers=h)
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def get(port, path, key=None, timeout=5):
    # a blocking socket with the OS's own receive limit: a Python socket timeout makes every wait a select() that
    # wakes on Windows' 15.6 ms timer (10-15 ms per poll measured; the server answers in under 1 ms)
    s = socket.create_connection(("127.0.0.1", port))
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVTIMEO, int(timeout * 1000))
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    auth = f"Authorization: Bearer {key}\r\n" if key else ""
    s.sendall(f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{auth}Connection: close\r\n\r\n".encode())
    buf = b""
    while True:
        chunk = s.recv(1 << 16)
        if not chunk:
            break
        buf += chunk
    s.close()
    head, _, body = buf.partition(b"\r\n\r\n")
    return int(head.split(b" ", 2)[1]), body


def record_problems(t):
    ex = t.get("experts")
    if not isinstance(ex, list) or len(ex) != 320:
        return "experts is not 320 ints"
    for l in range(40):
        row = ex[l * 8:(l + 1) * 8]
        if any((not isinstance(e, int)) or e < 0 or e >= 256 for e in row):
            return f"layer {l}: an id outside 0..255: {row}"
        if len(set(row)) != 8:
            return f"layer {l}: not 8 distinct: {row}"
    return None


class Poller:
    def __init__(self, port, hz, key):
        self.port, self.period, self.key = port, 1.0 / hz, key
        self.since = 0
        self.records = []
        self.polls = 0
        self.poll_ms = []
        self.drops = 0
        self.gaps = 0
        self.bad = []
        self.errors = 0
        self.stop = threading.Event()
        self.thread = None

    def poll_once(self):
        t0 = time.perf_counter()
        status, data = get(self.port, f"/api/routes?since={self.since}", key=self.key)
        self.poll_ms.append((time.perf_counter() - t0) * 1000)
        self.polls += 1
        if status != 200:
            self.errors += 1
            return
        j = json.loads(data)
        if j["layers"] != 40 or j["experts"] != 256:
            self.bad.append("layers/experts")
        if j["dropped"] and self.since != 0:
            self.drops += 1
        for t in j["tokens"]:
            if self.records and self.since != 0 and t["seq"] != self.records[-1]["seq"] + 1:
                self.gaps += 1
            p = record_problems(t)
            if p:
                self.bad.append(f"seq {t['seq']}: {p}")
            self.records.append(t)
        self.since = j["next"]

    def run(self):
        nxt = time.perf_counter()
        while not self.stop.is_set():
            try:
                self.poll_once()
            except OSError:
                self.errors += 1
                if self.errors > 20:
                    return
            nxt += self.period
            time.sleep(max(0.0, nxt - time.perf_counter()))

    def start(self):
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def finish(self):
        self.stop.set()
        if self.thread:
            self.thread.join()

    def summary(self):
        ms = sorted(self.poll_ms) or [0.0]
        return (f"{self.polls} polls, {len(self.records)} records, {self.gaps} gaps, {self.drops} drops, "
                f"{len(self.bad)} bad records, {self.errors} errors; poll median {ms[len(ms) // 2]:.2f} ms, "
                f"p99 {ms[min(len(ms) - 1, int(len(ms) * 0.99))]:.2f} ms")


def greedy(port, key, max_tokens):
    status, data = call(port, "POST", "/v1/completions",
                        {"prompt": PROMPT, "max_tokens": max_tokens, "temperature": 0, "cache_prompt": False}, key=key)
    if status != 200:
        raise RuntimeError(f"completion: HTTP {status}: {data[:200]!r}")
    j = json.loads(data)
    return j["choices"][0]["text"], j["choices"][0].get("finish_reason")


def wait_up(port, seconds):
    # a server started beside this script loads the model first (/health answers 200 when it serves)
    t_end = time.perf_counter() + seconds
    while time.perf_counter() < t_end:
        try:
            if get(port, "/health")[0] == 200:
                return True
        except OSError:
            pass
        time.sleep(0.5)
    print(f"no server on port {port} within {seconds:.0f} s")
    return False


def check(args):
    ok = True

    def expect(cond, what):
        nonlocal ok
        print(("  ok   " if cond else "  FAIL ") + what, flush=True)
        ok = ok and cond

    time.sleep(2.5)   # nobody has polled for 2 s: the engine records nothing
    t0 = time.perf_counter()
    text_a, fin_a = greedy(args.port, args.key, args.tokens)
    print(f"unwatched: {len(text_a)} chars, finish {fin_a}, {time.perf_counter() - t0:.1f} s; sha256 "
          f"{hashlib.sha256(text_a.encode()).hexdigest()[:16]}", flush=True)
    p = Poller(args.port, args.hz, args.key)
    p.poll_once()   # since 0: marks the log watched and starts live
    first_seq = p.since
    p.start()
    time.sleep(0.2)
    text_b, fin_b = greedy(args.port, args.key, args.tokens)
    time.sleep(0.5)
    p.finish()
    p.poll_once()
    print(f"watched:   {len(text_b)} chars, finish {fin_b}; sha256 {hashlib.sha256(text_b.encode()).hexdigest()[:16]}")
    print("poller: " + p.summary())
    expect(text_a == text_b, "the same text with and without a viewer")
    expect(not p.bad and p.gaps == 0 and p.drops == 0 and p.errors == 0,
           "every record: 40 x 8 distinct ids < 256; no gap, drop or error" + (f" ({p.bad[:3]})" if p.bad else ""))
    mine = [t for t in p.records if t["seq"] >= first_seq]
    reqs = sorted({t["request"] for t in mine})
    expect(len(reqs) == 1, f"the watched request's records: one request ({reqs})")
    if len(reqs) == 1 and mine:
        joined = "".join(t["text"] for t in mine[1:])
        # finish stop: the end token is the last written one (no record, not in the text); finish length: the last
        # text token is the one without a record
        expect(text_b.startswith(joined) and len(text_b) - len(joined) <= 64 and len(mine) > 10,
               f"records after the first spell the text ({len(mine)} records, {len(joined)} / {len(text_b)} chars)")
        expect(mine[0]["text"].strip() == "", f"the first record is the prompt's last token (newlines): {mine[0]['text']!r}")
        union = [len({t["experts"][l * 8 + k] for t in mine for k in range(8)}) for l in range(40)]
        expect(min(union) > 8, f"routes vary: experts used per layer over the run {min(union)}..{max(union)}")
        print(f"  token 1 ({mine[1]['text']!r}), layers 0 / 39: {mine[1]['experts'][:8]} / {mine[1]['experts'][312:]}")
    print("routes_poll check: " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--hz", type=float, default=30)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--key")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--tokens", type=int, default=300)
    ap.add_argument("--wait", type=float, default=180, help="seconds to wait for the server's /health first")
    args = ap.parse_args()
    if not wait_up(args.port, args.wait):
        return 1
    if args.check:
        return check(args)
    p = Poller(args.port, args.hz, args.key)
    t_end = time.perf_counter() + args.seconds
    p.start()
    try:
        while time.perf_counter() < t_end and p.thread.is_alive():
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    p.finish()
    print("routes_poll: " + p.summary())
    return 0 if not p.bad and p.gaps == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
