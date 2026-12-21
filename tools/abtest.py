# abtest.py - a paired A/B speed test of two Nibbler servers (two builds, or one build with two option sets), with a
# stopping rule that stays valid whenever it stops. Pairs of legs A and B in random order; a leg starts one server,
# waits for a quiet machine, sends bursts of 1 / 4 / 8 greedy requests (distinct coding prompts, a fresh tag in every
# prompt so no cache helps) and optionally a long prompt read, and stops the server. Each pair gives d = log(B/A);
# a test martingale per claim (B faster, B slower, the same within a margin) stops at 20:1 evidence (Ville's inequality).
# The replies of A and B must match bit for bit for exact levers; the tool reports where they first differ. See tools/abtest.md.
import argparse, ctypes, hashlib, http.client, json, math, os, random, shlex, socket, statistics, subprocess, sys
import tempfile, threading, time

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# Distinct coding tasks, one per request of a burst (a burst of 8 uses 8 different ones). Short prompts, long answers.
PROMPTS = [
    "Write a C++20 function that parses an ISO 8601 date-time string into std::chrono::sys_seconds, with error "
    "handling through std::expected, then a few tests.",
    "Write a Python module with a class that rate-limits calls with a token bucket (thread-safe, monotonic clock), "
    "with docstrings and pytest tests.",
    "Write a Rust function that merges overlapping intervals in a Vec<(i64, i64)>, explain its complexity, and add "
    "unit tests.",
    "Write a TypeScript React hook useDebouncedValue<T>(value, delayMs) with cleanup, JSDoc comments and a test "
    "with Vitest and fake timers.",
    "Write a Go HTTP middleware that logs method, path, status code and duration for every request, with a test "
    "using httptest.",
    "Write a C# 12 extension method that splits an IEnumerable<T> into batches of a given size without buffering "
    "more than one batch, with xUnit tests.",
    "Write a SQL schema for a library (books, members, loans) with constraints and indexes, then three queries: "
    "overdue loans, the most borrowed books, members with no loans.",
    "Write a Java 21 record-based immutable binary search tree with insert, contains and in-order iteration, and "
    "JUnit 5 tests.",
    "Write a Bash script that finds the ten largest files under a folder, prints them with human-readable sizes, "
    "and handles names with spaces.",
    "Write a Kotlin coroutine-based function that downloads a list of URLs with at most four at a time and returns "
    "the results in input order.",
]

# --------------------------------------------------------------------------------------------- machine load

def _cpu_times():
    if os.name == "nt":
        ft = [ctypes.c_ulonglong() for _ in range(3)]   # FILETIME as one 64-bit count of 100 ns
        ctypes.windll.kernel32.GetSystemTimes(*(ctypes.byref(x) for x in ft))
        idle, kern, user = (x.value for x in ft)
        return idle, kern + user                        # kernel time includes the idle time
    with open("/proc/stat") as f:
        v = [int(x) for x in f.readline().split()[1:]]
    return v[3] + v[4], sum(v)


def cpu_load(seconds=1.0):
    """Percent of all cores busy over the next `seconds` (every process: other agents' builds count too)."""
    i0, t0 = _cpu_times()
    time.sleep(seconds)
    i1, t1 = _cpu_times()
    return 100.0 * (1 - (i1 - i0) / max(t1 - t0, 1))


def gpu_state():
    """(utilization %, memory used MiB, temperature C) of the GPU by nvidia-smi; the N1X's NPU line reports no memory
    and is skipped."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None, None, None
    for line in out.strip().splitlines():
        a = [x.strip() for x in line.split(",")]
        if len(a) == 3 and a[1].isdigit():
            try:
                temp = float(a[2])
            except ValueError:
                temp = None
            return int(a[0]) if a[0].isdigit() else 0, int(a[1]), temp
    return None, None, None


class LoadWatch:
    """CPU load sampled every second while a leg times its bursts (the server and this client count too, so the
    level of a clean leg is learnt from the runs, not assumed)."""
    def __init__(self):
        self.loads, self._stop = [], threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self):
        i0, t0 = _cpu_times()
        while not self._stop.wait(1.0):
            i1, t1 = _cpu_times()
            self.loads.append(100.0 * (1 - (i1 - i0) / max(t1 - t0, 1)))
            i0, t0 = i1, t1

    def stop(self):
        self._stop.set()
        self._t.join()
        v = self.loads or [0.0]
        return {"mean": round(statistics.fmean(v), 1), "max": round(max(v), 1)}


def quiet_check(cfg, waiting=True):
    """Waits (up to cfg quiet_wait seconds) for two samples in a row under both limits. Returns the record of the
    last sample: cpu %, gpu %, MiB, seconds waited, quiet or not."""
    t0 = time.perf_counter()
    good = 0
    said = -1e9
    while True:
        cpu = cpu_load(1.0)
        util, mem, temp = gpu_state()
        cool = not cfg.get("max_temp") or temp is None or temp <= cfg["max_temp"]
        ok = cpu <= cfg["quiet_cpu"] and (util is None or util <= cfg["quiet_gpu"]) and (cool or not waiting)
        good = good + 1 if ok else 0
        waited = time.perf_counter() - t0
        rec = {"cpu": round(cpu, 1), "gpu": util, "mib": mem, "temp": temp, "waited": round(waited, 1), "quiet": ok}
        if not waiting or good >= 2:
            return rec
        if waited > cfg["quiet_wait"]:
            return rec
        if good == 0 and waited - said >= 30:
            said = waited
            print(f"  waiting for a quiet machine: cpu {cpu:.0f} % (limit {cfg['quiet_cpu']}), gpu {util} % "
                  f"(limit {cfg['quiet_gpu']}), {temp} C" + (f" (limit {cfg['max_temp']})" if cfg.get("max_temp") else ""),
                  flush=True)
        if good == 0:
            time.sleep(2)

# --------------------------------------------------------------------------------------------- server

def split_args(s):
    return [a[1:-1] if len(a) >= 2 and a[0] == a[-1] == '"' else a for a in shlex.split(s or "", posix=False)]


def port_busy(port):
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def health(port):
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
        c.request("GET", "/health")
        ok = c.getresponse().status == 200
        c.close()
        return ok
    except OSError:
        return False


def fingerprint(exe):
    """Size and modification time of a server binary: a test must not mix builds (a build folder that another task
    rebuilds changes under a running test; seen 2026-12-21)."""
    st = os.stat(exe)
    return [st.st_size, int(st.st_mtime)]


def start_server(cfg, arm, trace, log):
    exe = cfg[arm]["exe"]
    if cfg[arm].get("fingerprint") and fingerprint(exe) != cfg[arm]["fingerprint"]:
        print(f"abtest: {exe} changed since the test began (size, time {cfg[arm]['fingerprint']} -> {fingerprint(exe)}): "
              "a test must not mix builds; start a new test (and test builds that nobody rebuilds)")
        sys.exit(4)
    argv = [exe, "--host", "127.0.0.1", "--port", str(cfg["port"]), "--ctx", str(cfg["ctx"]), "--slots",
            str(cfg["slots"])] + split_args(cfg["server_args"]) + split_args(cfg[arm]["args"])
    env = dict(os.environ)
    if trace:
        env["NIBBLER_TRACE"] = trace
    log.write(f"\n=== {time.strftime('%H:%M:%S')} leg {arm}: {' '.join(argv)}\n")
    log.flush()
    p = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, env=env)
    t0 = time.perf_counter()
    while not health(cfg["port"]):
        if p.poll() is not None:
            raise RuntimeError(f"server {arm} exited with {p.returncode} before /health (see the log)")
        if time.perf_counter() - t0 > 180:
            p.kill()
            raise RuntimeError(f"server {arm} gave no /health in 180 s")
        time.sleep(0.2)
    return p, time.perf_counter() - t0


def stop_server(p):
    if p.poll() is not None:
        return
    p.terminate()
    try:
        p.wait(20)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()

# --------------------------------------------------------------------------------------------- requests

def body(prompt, max_tokens):
    return json.dumps({"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
                       "temperature": 0, "seed": 42, "cache_prompt": False, "stream": True,
                       "timings_per_token": True, "chat_template_kwargs": {"enable_thinking": False}}).encode()


def one_request(conn, data, gate, out):
    """Sends on an open connection (Python's connect costs ~17 ms on Windows: kept out of the clock), reads the SSE
    stream; out gets tokens, the server's speeds, the reply text, and the client's send and end times."""
    gate.wait()
    t0 = time.perf_counter()
    try:
        conn.request("POST", "/v1/chat/completions", body=data, headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        text, timings, err = [], None, None
        if r.status != 200:
            err = f"HTTP {r.status}: {r.read()[:200]!r}"
        else:
            for line in r:
                line = line.strip()
                if not line.startswith(b"data:") or line == b"data: [DONE]":
                    continue
                d = json.loads(line[5:])
                if "error" in d:
                    err = str(d["error"])[:200]
                if d.get("timings"):
                    timings = d["timings"]
                for ch in d.get("choices") or []:
                    c = (ch.get("delta") or {}).get("content")
                    if c:
                        text.append(c)
        conn.close()
    except Exception as e:   # recorded, the leg fails below
        err, text, timings = repr(e), [], None
    t1 = time.perf_counter()
    reply = "".join(text)
    out.update(t0=t0, t1=t1, error=err, text=reply, hash=hashlib.sha256(reply.encode()).hexdigest()[:16],
               tokens=(timings or {}).get("predicted_n"), tps=(timings or {}).get("predicted_per_second"),
               prompt_n=(timings or {}).get("prompt_n"), read_tps=(timings or {}).get("prompt_per_second"))


def burst(port, prompts, max_tokens):
    conns = []
    for _ in prompts:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
        c.connect()
        c.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conns.append(c)
    gate = threading.Event()
    outs = [{} for _ in prompts]
    th = [threading.Thread(target=one_request, args=(c, body(p, max_tokens), gate, o))
          for c, p, o in zip(conns, prompts, outs)]
    for t in th:
        t.start()
    gate.set()
    for t in th:
        t.join()
    errs = [o["error"] for o in outs if o["error"]]
    if errs:
        raise RuntimeError("request failed: " + errs[0])
    span = max(o["t1"] for o in outs) - min(o["t0"] for o in outs)
    toks = sum(o["tokens"] or 0 for o in outs)
    return {"together": toks / span, "tokens": toks, "seconds": span,
            "reqs": [{k: o[k] for k in ("tokens", "tps", "prompt_n", "read_tps", "hash", "text")} for o in outs]}


def read_text(tokens):
    """A long prompt of real code (this repo's src/engine sources, sorted, so both legs read the same text)."""
    parts = []
    d = os.path.join(ROOT, "src", "engine")
    for name in sorted(os.listdir(d)):
        if name.endswith((".cpp", ".h")):
            with open(os.path.join(d, name), encoding="utf-8", errors="replace") as f:
                parts.append(f.read())
    text = "\n".join(parts)
    chars = tokens * 36 // 10
    while len(text) < chars:
        text += "\n" + text
    return text[:chars]

# --------------------------------------------------------------------------------------------- trace (round times)

def parse_trace(path, groups):
    """Splits NIBBLER_TRACE's rows into the bursts by its '# request' lines (one per finished request; groups = the
    number of requests of each burst, in order). Returns per burst the step times (us) of the decode rounds."""
    if not path or not os.path.exists(path):
        return None
    out = [[] for _ in groups]
    b, left = 0, groups[0] if groups else 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if b >= len(groups):
                break
            if line.startswith("# request"):
                left -= 1
                if left == 0:
                    b += 1
                    left = groups[b] if b < len(groups) else 0
                continue
            if line.startswith("#"):
                continue
            v = line.split()
            if len(v) >= 10 and int(v[1]) > 0:          # rows > 0: a decode round; step_us is column 6
                out[b].append(float(v[5]))
    return out

# --------------------------------------------------------------------------------------------- a leg and a pair

def run_leg(cfg, arm, plan, log):
    """One server, the plan's bursts in order (each burst: (kind, prompts, max_tokens)); returns the leg record."""
    trace = None
    if cfg["steps"]:
        fd, trace = tempfile.mkstemp(prefix="abtest-trace-", suffix=".txt")
        os.close(fd)
    try:
        p, load_s = start_server(cfg, arm, trace, log)
    except BaseException:   # also the exit of a changed binary: no trace file left behind
        if trace and os.path.exists(trace):
            os.remove(trace)
        raise
    rec = {"arm": arm, "load_s": round(load_s, 1)}
    try:
        warm = [PROMPTS[i % len(PROMPTS)] + f" (warm-up {random.getrandbits(32):08x})"
                for i in range(max(cfg["levels"] or [1]))]
        burst(cfg["port"], warm, 64)
        groups = [len(warm)]
        if cfg["read"]:   # the first long read after a start may differ: one untimed read first
            burst(cfg["port"], [f"Warm-up {random.getrandbits(48):012x}.\n\n" + read_text(cfg["read"]) + "\n\nSay OK."], 1)
            groups.append(1)
        rec["quiet_before"] = quiet_check(cfg)
        if not rec["quiet_before"]["quiet"] and not cfg["loud_ok"]:
            rec["refused"] = True
            return rec
        rec["bursts"] = []
        watch = LoadWatch()
        for kind, prompts, mt in plan:
            r = burst(cfg["port"], prompts, mt)
            r.update(kind=kind, n=len(prompts))
            rec["bursts"].append(r)
            time.sleep(cfg["gap"])
        rec["cpu_during"] = watch.stop()
        rec["quiet_after"] = quiet_check(cfg, waiting=False)
        if trace:
            stop_server(p)   # the engine writes its last rows when idle; stopped first so the file is complete
            steps = parse_trace(trace, groups + [len(pp) for _, pp, _ in plan])
            if steps:
                for b, s in zip(rec["bursts"], steps[len(groups):]):
                    b["steps"] = s
    finally:
        stop_server(p)
        if trace and os.path.exists(trace):
            os.remove(trace)
    return rec


def make_plan(cfg, rng):
    """The bursts of one pair, the same for A and B: fresh tags (no cache can help, within a leg or across pairs)."""
    plan = []
    for rep in range(cfg["repeats"]):
        for n in cfg["levels"]:
            off = rng.randrange(len(PROMPTS))
            prompts = [f"Ticket {rng.getrandbits(48):012x}. " + PROMPTS[(off + i) % len(PROMPTS)] for i in range(n)]
            plan.append((f"write{n}", prompts, cfg["tokens"]))
        if cfg["read"]:
            plan.append(("read", [f"Ticket {rng.getrandbits(48):012x}.\n\n" + read_text(cfg["read"]) + "\n\nSay OK."], 1))
    return plan

# --------------------------------------------------------------------------------------------- statistics

def burst_speed(b):
    """write1: the server's own predicted_per_second; write<n>: all tokens over the burst's wall time; read: the
    server's prompt_per_second."""
    if b["kind"] == "read":
        return b["reqs"][0]["read_tps"]
    if b["kind"] == "write1":
        return b["reqs"][0]["tps"]
    return b["together"]


def leg_metrics(leg):
    """Per metric the leg's speed: the median over its repeats (from 3 repeats on, one disturbed burst no longer moves
    the leg; the evening A/A run had single bursts 25 % slow while the rest of the leg was not)."""
    groups = {}
    for b in leg.get("bursts", []):
        groups.setdefault(b["kind"], []).append(burst_speed(b))
    return {kind: statistics.median(v) for kind, v in groups.items()}


def step_d(la, lb):
    """Round by round, for the 1-request bursts whose replies match (positive: B faster): with the same round count,
    the median over rounds of log(time A / time B), round k against round k; when the drafts made the counts differ
    (a few rounds in some bursts), log(median round time A / median round time B). The median over the bursts.
    None when no burst qualifies."""
    per_burst = []
    for ba, bb in zip(la.get("bursts", []), lb.get("bursts", [])):
        if ba["kind"] != "write1" or "steps" not in ba or "steps" not in bb:
            continue
        sa, sb = [x for x in ba["steps"] if x > 0], [x for x in bb["steps"] if x > 0]
        if ba["reqs"][0]["hash"] != bb["reqs"][0]["hash"] or len(sa) < 8 or len(sb) < 8:
            continue
        if len(sa) == len(sb):
            per_burst.append(statistics.median(math.log(x / y) for x, y in zip(sa, sb)))
        else:
            per_burst.append(math.log(statistics.median(sa) / statistics.median(sb)))
    return statistics.median(per_burst) if per_burst else None


def pair_ds(pair, plant=0.0):
    """Per metric d = log(B / A) of one pair, plus 'all' (mean of the burst and read metrics) and 'steps'."""
    la, lb = pair["legs"]["A"], pair["legs"]["B"]
    ma, mb = leg_metrics(la), leg_metrics(lb)
    shift = math.log1p(plant / 100)
    d = {k: math.log(mb[k] / ma[k]) + shift for k in ma if k in mb and ma[k] > 0 and mb[k] > 0}
    if d:
        d["all"] = statistics.fmean(d.values())
    s = step_d(la, lb)
    if s is not None:
        d["steps"] = s + shift
    return d


def unit_ds(pairs, cfg, plant=None):
    """The sample the statistics use: one d per pair, or with blocks (cfg 'blocks') one per block of two pairs in
    opposite orders, the mean of the two, so a first leg's edge (heat, drift) cancels instead of adding noise. Only
    complete blocks count."""
    plant = cfg["plant"] if plant is None else plant
    ds = [pair_ds(p, plant) for p in pairs]
    if not cfg.get("blocks"):
        return ds
    out = []
    for a, b in zip(ds[0::2], ds[1::2]):
        out.append({k: (a[k] + b[k]) / 2 for k in a if k in b})
    return out


def identity(pair):
    """Replies compared request by request: (same, total, first difference as text offset or None)."""
    same = total = 0
    first = None
    for ba, bb in zip(pair["legs"]["A"].get("bursts", []), pair["legs"]["B"].get("bursts", [])):
        for ra, rb in zip(ba["reqs"], bb["reqs"]):
            total += 1
            if ra["hash"] == rb["hash"]:
                same += 1
            elif first is None:
                ta, tb = ra.get("text", ""), rb.get("text", "")
                i = next((k for k in range(min(len(ta), len(tb))) if ta[k] != tb[k]), min(len(ta), len(tb)))
                first = {"burst": ba["kind"], "offset": i, "a": ta[i:i + 40], "b": tb[i:i + 40]}
    return same, total, first


T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
        2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def t975(df):
    return T975[df - 1] if df <= 30 else 1.96 + 2.4 / df


def interval(ds):
    """Mean of d and its 95 % t interval, as percent speed change of B against A."""
    n = len(ds)
    m = statistics.fmean(ds)
    if n < 2:
        return n, m, None, None, None
    sd = statistics.stdev(ds)
    h = t975(n - 1) * sd / math.sqrt(n)
    return n, m, m - h, m + h, sd


def pct(x):
    return None if x is None else 100 * math.expm1(x)


def sequential(ds, floor=0.0, margin=1.0, evidence=20.0, bet=0.8, scale0=3.0, min_pairs=6):
    """Four test martingales over the pairs' d, each a product of bounded bets 1 + bet * tanh(z / S): z = d - f for
    'B faster by more than floor %' (null: d's centre <= f), -d - f for 'B slower', m - d and d + m for the two
    halves of 'the same within +- margin %'. S is the spread of the pairs before (scale0 % for the first three), so
    every bet is fixed before its pair is seen; under the null (d symmetric about a centre at the bound: random A/B
    order makes an A/A run's d symmetric about 0) each product is a nonnegative supermartingale and by Ville's
    inequality reaches `evidence` with probability <= 1/evidence, whenever one stops. Returns (verdict, pairs used,
    the four products)."""
    f, m = math.log1p(floor / 100), math.log1p(margin / 100)
    w = {"faster": 1.0, "slower": 1.0, "below+m": 1.0, "above-m": 1.0}
    for i, d in enumerate(ds):
        prev = ds[:i]
        s = max(statistics.stdev(prev), 0.002) if len(prev) >= 3 else scale0 / 100
        w["faster"] *= 1 + bet * math.tanh((d - f) / s)
        w["slower"] *= 1 + bet * math.tanh((-d - f) / s)
        w["below+m"] *= 1 + bet * math.tanh((m - d) / s)
        w["above-m"] *= 1 + bet * math.tanh((d + m) / s)
        if i + 1 < min_pairs:
            continue
        if w["faster"] >= evidence:
            return f"B FASTER (by more than {floor:g} %)", i + 1, w
        if w["slower"] >= evidence:
            return f"B SLOWER (by more than {floor:g} %)", i + 1, w
        if min(w["below+m"], w["above-m"]) >= evidence:
            return f"SAME within +-{margin:g} %", i + 1, w
    return "unresolved", len(ds), w

# --------------------------------------------------------------------------------------------- report

def disturbed(pair, cfg):
    """A leg whose CPU load during the bursts (mean, this client and the server included; clean legs show 5-12 %)
    went above cfg 'during_cpu' %: something else ran. Such a pair is kept in the file but left out of the statistics,
    and the run does another. Only other processes' load decides this, never the pair's speeds; a lever that itself
    burns host CPU would need a higher limit (`--during-cpu`)."""
    lim = cfg.get("during_cpu", 20.0)
    return bool(lim) and any(leg.get("cpu_during", {}).get("mean", 0) > lim for leg in pair["legs"].values())


def good_pairs(st):
    return [p for p in st["pairs"] if "A" in p["legs"] and "B" in p["legs"] and not disturbed(p, st["config"])]


def load_state(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_state(path, st):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(st, f)
    os.replace(tmp, path)


def seq_args(cfg, plant=None):
    return dict(floor=cfg["floor"], margin=cfg["margin"], evidence=cfg["evidence"], bet=cfg["bet"],
                scale0=cfg["scale0"], min_pairs=cfg["min_pairs"])


def report(st, plant=None):
    cfg = st["config"]
    plant = cfg["plant"] if plant is None else plant
    pairs = good_pairs(st)
    left_out = len(st["pairs"]) - len(pairs)
    print(f"A: {cfg['A']['exe']} {cfg['A']['args']}\nB: {cfg['B']['exe']} {cfg['B']['args']}")
    print(f"common: --ctx {cfg['ctx']} --slots {cfg['slots']} {cfg['server_args']}; levels {cfg['levels']}, "
          f"{cfg['tokens']} tokens, {cfg['repeats']} repeats per leg, read {cfg['read'] or 'off'}"
          + (f"; PLANTED: B's speeds x {1 + plant / 100:.4f}" if plant else ""))
    if not pairs:
        print("no pairs yet")
        return None
    ds = [pair_ds(p, plant) for p in pairs]
    us = unit_ds(pairs, cfg, plant)
    keys = [k for k in ("write1", "write4", "write8", "read", "steps", "all") if any(k in d for d in ds)]
    print(f"{len(pairs)} pairs (orders: {sum(p['order'] == 'AB' for p in pairs)} AB, "
          f"{sum(p['order'] == 'BA' for p in pairs)} BA)" + (f"; {left_out} left out (a leg's CPU load during the bursts "
          f"above {cfg.get('during_cpu', 20.0):g} %)" if left_out else ""))
    unit = "blocks" if cfg.get("blocks") else "pairs"
    print(f"metric    {unit:>6s}   A mean     B mean   B vs A   95 % interval        sd/{unit[:-1]:5s}  sequential")
    for k in keys:
        v = [d[k] for d in us if k in d]
        if not v:
            print(f"{k:9s}      0   (no complete block yet)")
            continue
        n, m, lo, hi, sd = interval(v)
        sa = sb = "-"
        if k not in ("steps", "all"):
            sa = "%.1f" % statistics.fmean(leg_metrics(p["legs"]["A"]).get(k, 0) for p in pairs)
            sb = "%.1f" % (statistics.fmean(leg_metrics(p["legs"]["B"]).get(k, 0) for p in pairs) * (1 + plant / 100))
        verdict, used, w = sequential(v, **seq_args(cfg))
        ci = "[%+.2f, %+.2f] %%" % (pct(lo), pct(hi)) if lo is not None else "-"
        print(f"{k:9s} {n:6d} {sa:>9s} {sb:>9s}  {pct(m):+6.2f} %  {ci:20s} {100 * sd if sd else 0:6.2f} %   "
              f"{verdict}" + (f" after {used}" if verdict != "unresolved" else
                              f" (faster {w['faster']:.2g}, slower {w['slower']:.2g}, same "
                              f"{min(w['below+m'], w['above-m']):.2g})"))
    # Heat and drift favour one position in a pair: d = effect - h in AB pairs, effect + h in BA pairs (h: how much
    # faster the first leg ran). Random order makes it noise, not bias; this shows how large it is.
    print("order    metric: mean d of AB pairs / BA pairs, first leg faster by, effect balanced by order")
    for k in keys:
        ab = [d[k] for d, p in zip(ds, pairs) if k in d and p["order"] == "AB"]
        ba = [d[k] for d, p in zip(ds, pairs) if k in d and p["order"] == "BA"]
        if ab and ba:
            mab, mba = statistics.fmean(ab), statistics.fmean(ba)
            print(f"         {k:9s} {pct(mab):+6.2f} % / {pct(mba):+6.2f} %, first leg {pct((mba - mab) / 2):+6.2f} %, "
                  f"balanced {pct((mab + mba) / 2):+6.2f} %")
    same = total = 0
    first = None
    for p in pairs:
        s, t, f = identity(p)
        same, total = same + s, total + t
        first = first or f
    print(f"replies identical A vs B: {same} of {total}" + ("" if same == total else
          f"; first difference in {first['burst']} at char {first['offset']}: A {first['a']!r} / B {first['b']!r}"))
    loud = [p for p in pairs for leg in p["legs"].values() if not leg.get("quiet_after", {}).get("quiet", True)]
    cpus = [leg["quiet_before"]["cpu"] for p in pairs for leg in p["legs"].values()]
    dur = [leg["cpu_during"]["mean"] for p in pairs for leg in p["legs"].values() if "cpu_during" in leg]
    print(f"load before timing: cpu {min(cpus):.0f}-{max(cpus):.0f} %; legs loud after their bursts: {len(loud)}"
          + (f"; cpu during the bursts (this client and the server included) {min(dur):.0f}-{max(dur):.0f} %, "
             f"median {statistics.median(dur):.0f}" if dur else ""))
    return keys

# --------------------------------------------------------------------------------------------- drive (under gpu.ps1)

def verdict_now(st):
    cfg = st["config"]
    done = good_pairs(st)
    ds = [d[cfg["stat"]] for d in unit_ds(done, cfg) if cfg["stat"] in d]
    return len(done), sequential(ds, **seq_args(cfg))


def drive(path):
    """One pair, under the GPU lock (tools/gpu.ps1 started by `run`). Exit 3: refused (the machine was busy)."""
    st = load_state(path)
    cfg = st["config"]
    if port_busy(cfg["port"]):
        sys.exit(f"abtest: port {cfg['port']} is in use: stop that server first")
    seed = random.SystemRandom().getrandbits(64)
    rng = random.Random(seed)
    order = rng.choice(["AB", "BA"])
    done = good_pairs(st)
    if cfg.get("blocks") and len(done) % 2 == 1:   # the second pair of a block: the other order
        order = "BA" if done[-1]["order"] == "AB" else "AB"
    plan = make_plan(cfg, rng)
    pair = {"seed": seed, "order": order, "t": time.strftime("%Y-%m-%d %H:%M:%S"), "legs": {}}
    t0 = time.perf_counter()
    with open(path + ".log", "a", encoding="utf-8") as log:
        for arm in order:
            time.sleep(cfg["cool"])
            leg = run_leg(cfg, arm, plan, log)
            if leg.get("refused"):
                q = leg["quiet_before"]
                print(f"  leg {arm} refused: busy for {q['waited']:.0f} s (cpu {q['cpu']} %, gpu {q['gpu']} %)")
                sys.exit(3)
            pair["legs"][arm] = leg
    pair["seconds"] = round(time.perf_counter() - t0, 1)
    st["pairs"].append(pair)
    save_state(path, st)
    d = pair_ds(pair, cfg["plant"])
    s, t, _ = identity(pair)
    qa, qb = pair["legs"]["A"]["quiet_before"], pair["legs"]["B"]["quiet_before"]
    da, db = pair["legs"]["A"]["cpu_during"], pair["legs"]["B"]["cpu_during"]
    print(f"pair {len(st['pairs'])} {order}: " + "  ".join(f"{k} {pct(v):+.2f} %" for k, v in d.items())
          + f"  same {s}/{t}  cpu before {qa['cpu']:.0f}/{qb['cpu']:.0f} %, during {da['mean']:.0f}/{db['mean']:.0f} "
          f"(max {da['max']:.0f}/{db['max']:.0f}) %  {qa.get('temp')}/{qb.get('temp')} C  "
          f"({pair['seconds']:.0f} s)" + ("  LEFT OUT: disturbed" if disturbed(pair, cfg) else ""), flush=True)


def run_pairs(path, no_lock):
    """Pairs until a verdict (unless --no-stop), max pairs or the time budget. The quiet-machine wait happens here,
    outside the GPU lock, so a busy machine does not block other GPU jobs; each pair takes the lock for itself."""
    st = load_state(path)
    cfg = st["config"]
    deadline = time.perf_counter() + cfg["minutes"] * 60
    py, me = sys.executable, os.path.abspath(__file__)
    refusals = 0
    while True:
        st = load_state(path)
        n, (verdict, used, _) = verdict_now(st)
        if len(st["pairs"]) - n > 20:
            print("more than 20 pairs left out as disturbed: stopping (a quieter time, or --during-cpu)")
            break
        if n >= cfg["max_pairs"]:
            print(f"max pairs ({cfg['max_pairs']}) reached")
            break
        if verdict != "unresolved" and cfg["stop"]:
            print(f"stopped: {verdict} after {used} pairs ({cfg['stat']})")
            break
        secs = [p.get("seconds", 0) for p in st["pairs"][-5:]]
        est = max(secs) if secs else 0   # the first pair always runs
        if time.perf_counter() + est * 1.1 > deadline:
            print(f"time budget: {cfg['minutes']} min (a pair takes ~{est:.0f} s)")
            break
        q = quiet_check(dict(cfg, quiet_wait=max(0, min(cfg["pre_wait"], deadline - time.perf_counter() - est))))
        if not q["quiet"]:
            print(f"the machine stayed busy (cpu {q['cpu']} %, gpu {q['gpu']} %) for {q['waited']:.0f} s: stopping; "
                  "state kept, continue later with the same file")
            report(st)
            return 3
        if no_lock:
            rc = subprocess.run([py, "-Is", me, "drive", path]).returncode
        else:
            limit = str(int(max(est, 300) * 3 + 2 * cfg["quiet_wait"]))
            cmd = ["pwsh", "-NoProfile", "-File", os.path.join(HERE, "gpu.ps1"), "-TimeoutSec", limit, py, "-Is", me,
                   "drive", path]
            if os.name != "nt":
                cmd = ["bash", os.path.join(HERE, "gpu.sh"), "-t", limit, py, "-Is", me, "drive", path]
            rc = subprocess.run(cmd).returncode
        if rc == 3:
            refusals += 1
            if refusals > 20:
                print("refused 20 times: stopping")
                break
            continue
        if rc == 4:
            return 4
        if rc != 0:
            print(f"the pair failed (exit {rc}); see {path}.log")
            return rc
    report(load_state(path))
    return 0

# --------------------------------------------------------------------------------------------- simulate

def simulate(a):
    """The sequential test on made-up pairs: normal d with the given spread and gain (or re-drawn from a state file's
    pairs, A/A: signs flipped at random, which is exact under 'no difference', then the planted gain added)."""
    rng = random.Random(a.seed)
    pool = None
    if a.state:
        st = load_state(a.state)
        done = good_pairs(st)
        pool = [d[a.stat] for d in unit_ds(done, dict(st["config"], plant=0.0)) if a.stat in d]
        c = statistics.fmean(pool)
        pool = [x - c for x in pool]
        print(f"{len(pool)} pairs of {a.state} ({a.stat}), centred, sd {100 * statistics.stdev(pool):.2f} %")
    kw = dict(floor=a.floor, margin=a.margin, evidence=a.evidence, bet=a.bet, scale0=a.scale0, min_pairs=a.min_pairs)
    for gain in [float(x) for x in a.gain.split(",")]:
        shift = math.log1p(gain / 100)
        verdicts, stops = {}, []
        for _ in range(a.draws):
            if pool:
                ds = [rng.choice(pool) * rng.choice((-1, 1)) + shift for _ in range(a.max_pairs)]
            else:
                ds = [rng.gauss(shift, a.sd / 100) for _ in range(a.max_pairs)]
            v, used, _ = sequential(ds, **kw)
            key = v.split(" (")[0]
            verdicts[key] = verdicts.get(key, 0) + 1
            if v != "unresolved":
                stops.append(used)
        stops.sort()
        sd = statistics.stdev(pool) if pool else a.sd / 100
        fixed = next((n for n in range(2, 100000) if (t975(n - 1) + 0.84) * sd / math.sqrt(n) <= abs(shift)), None) \
            if shift else None
        print(f"gain {gain:+.2f} %: " + ", ".join(f"{k} {100 * n / a.draws:.1f} %" for k, n in sorted(verdicts.items()))
              + (f"; stops after median {stops[len(stops) // 2]} pairs (90 % by {stops[int(0.9 * len(stops)) - 1]})"
                 if stops else "") + (f"; a fixed-n 95 % interval clear of 0 in 80 % of runs needs ~{fixed:.0f} pairs"
                                      if shift else ""))

# --------------------------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Paired A/B speed test of two Nibbler servers (tools/abtest.md).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="start or continue a test (takes the GPU lock through tools/gpu.ps1)")
    r.add_argument("state", help="the test's JSON file (made on the first run, continued by later runs)")
    r.add_argument("--a", help="arm A's nibbler.exe"), r.add_argument("--a-args", default="", help="arm A's options")
    r.add_argument("--b", help="arm B's nibbler.exe (default: A's)"), r.add_argument("--b-args", default="")
    r.add_argument("--server-args", default="", help="options for both, e.g. '--model-dir D:\\Models\\...'")
    r.add_argument("--ctx", type=int, default=32768), r.add_argument("--slots", type=int, default=8)
    r.add_argument("--port", type=int, default=8093)
    r.add_argument("--levels", default="1,4,8", help="requests per burst (default 1,4,8)")
    r.add_argument("--tokens", type=int, default=256, help="max tokens per request (default 256)")
    r.add_argument("--repeats", type=int, default=3, help="bursts of each level per leg; the leg takes their median (default 3)")
    r.add_argument("--read", type=int, default=0, help="also a prompt read of this many tokens per repeat")
    r.add_argument("--no-steps", action="store_true", help="no NIBBLER_TRACE round times")
    r.add_argument("--blocks", action="store_true", help="blocks of two pairs in opposite orders (the first random), "
                   "each block one unit: cancels a first-leg edge, costs twice the pairs per unit (default: every pair "
                   "in random order, its own unit)")
    r.add_argument("--stat", default="all", help="the metric the stopping rule watches: all, write1, write4, write8, "
                   "read, steps (default all)")
    r.add_argument("--floor", type=float, default=0.0, help="'faster' means faster by more than this %% (default 0)")
    r.add_argument("--margin", type=float, default=1.0, help="'same' means within +- this %% (default 1)")
    r.add_argument("--evidence", type=float, default=20.0, help="stop at this much evidence (default 20, i.e. 20:1)")
    r.add_argument("--bet", type=float, default=0.8, help="bet fraction per pair, 0-1 (default 0.8)")
    r.add_argument("--scale0", type=float, default=3.0, help="bet scale in %% for the first three pairs (default 3)")
    r.add_argument("--min-pairs", type=int, default=6)
    r.add_argument("--max-pairs", type=int, default=80)
    r.add_argument("--no-stop", action="store_true", help="run to max pairs or the time limit even after a verdict")
    r.add_argument("--minutes", type=float, default=30, help="this run's time budget (default 30; the lock is "
                   "taken per pair)")
    r.add_argument("--plant", type=float, default=0.0, help="validation: B's measured speeds x (1 + p/100)")
    r.add_argument("--quiet-cpu", type=float, default=12.0), r.add_argument("--quiet-gpu", type=float, default=5.0)
    r.add_argument("--quiet-wait", type=float, default=60.0,
                   help="seconds a leg waits for a quiet machine under the GPU lock (default 60)")
    r.add_argument("--pre-wait", type=float, default=1800.0,
                   help="seconds to wait for a quiet machine before each pair, outside the lock (default 1800)")
    r.add_argument("--during-cpu", type=float, default=20.0,
                   help="leave out a pair when a leg's mean CPU load during its bursts exceeds this %% (default 20; 0: "
                   "keep all)")
    r.add_argument("--max-temp", type=float, default=0.0,
                   help="also wait until the GPU is at most this many degrees C before timing (default 0: off)")
    r.add_argument("--loud-ok", action="store_true", help="time anyway when the machine stays busy (flagged)")
    r.add_argument("--cool", type=float, default=5.0, help="seconds of pause before each leg (heat)")
    r.add_argument("--gap", type=float, default=1.0, help="seconds between bursts")
    r.add_argument("--no-lock", action="store_true", help="pairs not through tools/gpu.ps1 (already under it)")
    d = sub.add_parser("drive", help=argparse.SUPPRESS)
    d.add_argument("state")
    p = sub.add_parser("report", help="print a test's result")
    p.add_argument("state"), p.add_argument("--plant", type=float, default=None)
    s = sub.add_parser("simulate", help="the stopping rule's power and false claims, on made-up or re-drawn pairs")
    s.add_argument("--state", help="re-draw from this (A/A) test's pairs instead of normal noise")
    s.add_argument("--stat", default="all"), s.add_argument("--sd", type=float, default=3.0, help="sd per pair in %%")
    s.add_argument("--gain", default="0,0.5,1,2,3", help="planted gains in %%, joined with commas")
    s.add_argument("--draws", type=int, default=2000), s.add_argument("--max-pairs", type=int, default=80)
    s.add_argument("--floor", type=float, default=0.0), s.add_argument("--margin", type=float, default=1.0)
    s.add_argument("--evidence", type=float, default=20.0), s.add_argument("--bet", type=float, default=0.8)
    s.add_argument("--scale0", type=float, default=3.0), s.add_argument("--min-pairs", type=int, default=6)
    s.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    if a.cmd == "drive":
        return drive(a.state)
    if a.cmd == "report":
        return report(load_state(a.state), a.plant)
    if a.cmd == "simulate":
        return simulate(a)

    keys = ("ctx", "slots", "port", "levels", "tokens", "repeats", "read", "server_args", "blocks")
    cfg = {"A": {"exe": a.a, "args": a.a_args}, "B": {"exe": a.b or a.a, "args": a.b_args},
           "ctx": a.ctx, "slots": a.slots, "port": a.port, "levels": [int(x) for x in a.levels.split(",") if x.strip()],
           "tokens": a.tokens, "repeats": a.repeats, "read": a.read, "server_args": a.server_args,
           "steps": not a.no_steps, "blocks": a.blocks, "stat": a.stat, "floor": a.floor, "margin": a.margin, "evidence": a.evidence,
           "bet": a.bet, "scale0": a.scale0, "min_pairs": a.min_pairs, "max_pairs": a.max_pairs, "stop": not a.no_stop,
           "minutes": a.minutes, "plant": a.plant, "quiet_cpu": a.quiet_cpu, "quiet_gpu": a.quiet_gpu,
           "quiet_wait": a.quiet_wait, "pre_wait": a.pre_wait, "max_temp": a.max_temp, "during_cpu": a.during_cpu, "loud_ok": a.loud_ok, "cool": a.cool, "gap": a.gap}
    if os.path.exists(a.state):
        st = load_state(a.state)
        old = st["config"]
        same_arm = lambda x, y: x["exe"] == y["exe"] and x["args"] == y["args"]
        if a.a and (not same_arm(old["A"], cfg["A"]) or not same_arm(old["B"], cfg["B"])
                    or any(old.get(k) != cfg[k] for k in keys)):
            sys.exit("abtest: the state file's arms or bursts differ from these options (a new test needs a new file)")
        # what may change between runs of one test: the budget and the rule's knobs (the martingale stays valid
        # under optional continuation; changing floor / margin / bet after looking is not, so keep them unless sure)
        for k in ("minutes", "max_pairs", "stop", "quiet_cpu", "quiet_gpu", "quiet_wait", "pre_wait", "max_temp", "during_cpu", "loud_ok",
                  "cool", "gap"):
            old[k] = cfg[k]
        save_state(a.state, st)
        print(f"continuing {a.state}: {len(st['pairs'])} pairs so far")
    else:
        if not a.a:
            sys.exit("abtest: --a (nibbler.exe) is needed for a new test")
        for arm in ("A", "B"):
            if not os.path.isfile(cfg[arm]["exe"]):
                sys.exit(f"abtest: no such file: {cfg[arm]['exe']}")
            cfg[arm]["fingerprint"] = fingerprint(cfg[arm]["exe"])
        save_state(a.state, {"config": cfg, "pairs": []})
    sys.exit(run_pairs(os.path.abspath(a.state), a.no_lock))


if __name__ == "__main__":
    main()
