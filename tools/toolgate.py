# The precision gate for tool calls (docs/LEVERS.md lever 46, GitHub issue #14; src/engine README "Tool calls with
# thinking off"): agent-style prompts where calling a tool is the right answer, thinking off, and per prompt
#   P(call)       the probability that the reply starts with <tool_call> (chat completions, logprobs, top 20: the
#                 exact head), and
#   P(\n | call)  the probability that the call goes on in its format ("\n<function=..."): /v1/completions with the
#                 rendered prompt plus <tool_call> and logprobs (the completions route takes them since lever 46).
# Also counts real tool calls in N sampled replies at the server's default sampling (parsed calls, and calls the
# parser could not read), and times greedy requests (the call guard's second pass). Python -I, stdlib only.
#
#   toolgate.py measure [--url U] [--out F] [--set base|grid|all] [--sample N] [--sample-ids ..] [--dump]
#                                       against a running server; base: 30 named prompts, grid: 96 (4 system prompts x
#                                       2 tool lists x 12 tasks)
#   toolgate.py run "<config>[;<config>...]" --out F [same options] [--latency p02,p01] [--exe E] [--model-dir D]
#                                       starts build\main\bin\nibbler.exe (or --exe) per configuration, measures,
#                                       stops it: run it through tools\gpu.ps1 (a .cmd wrapper: gpu.ps1 does not pass
#                                       dash arguments). Configurations: default, stage1, kv8 (= NIBBLER_STAGE2=kv8,
#                                       issue #14's "shortcuts off"), user (the installed settings' prompt options),
#                                       no-<group>[+<group>], only-<groups>, k8all, nok8, env:NAME=value,...
#   toolgate.py report <F> [<F> ...]    the table of saved runs
#   toolgate.py prompt <id> [--url U]   prints a prompt's ids (for tools/ref/forward_ref.py)
#
# A first token of white space never showed up (below 0.01 % on every prompt), so P(call) is P(first id = <tool_call>).
import argparse, json, math, os, subprocess, sys, threading, time, urllib.request, urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOL_CALL = 248058   # <tool_call> (src/chat README "Tokens")

# ---- tools ---------------------------------------------------------------------------------------------------------

def fn(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": req}}}

S = lambda d: {"type": "string", "description": d}
I = lambda d: {"type": "integer", "description": d}

TOOLS_FS = [
    fn("read_file", "Read a text file from the workspace and return its contents.", {"path": S("Path of the file, relative to the workspace root.")}, ["path"]),
    fn("list_directory", "List the files and folders in a directory of the workspace.", {"path": S("Directory path, relative to the workspace root.")}, ["path"]),
    fn("write_file", "Create or overwrite a file in the workspace.", {"path": S("Path of the file."), "content": S("The full new contents.")}, ["path", "content"]),
    fn("run_command", "Run a shell command in the workspace and return its output and exit code.", {"command": S("The command line to run."), "timeout": I("Seconds before the command is stopped.")}, ["command"]),
    fn("search_code", "Search the workspace for a regular expression and return the matching lines with file names.", {"pattern": S("The regular expression."), "path": S("Folder to search in; the root if omitted.")}, ["pattern"]),
]
TOOLS_WEB = [
    fn("get_weather", "Get the current weather for a city.", {"city": S("City name, e.g. Paris."), "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, ["city"]),
    fn("web_search", "Search the web and return the top results with titles, links and snippets.", {"query": S("The search query.")}, ["query"]),
    fn("fetch_url", "Download a web page or JSON document and return its text.", {"url": S("The absolute URL.")}, ["url"]),
]
# Anthropic shape (name, description, input_schema), in the style of a coding agent's tool list, in our own words.
TOOLS_AGENT = [
    {"name": "Read", "description": "Reads a file from the local filesystem. The file_path must be absolute. By default up to 2000 lines are returned from the start of the file; offset and limit select a range for long files. Lines are numbered starting at 1. Use this tool whenever you need to see a file's contents, instead of guessing.",
     "input_schema": {"type": "object", "properties": {"file_path": S("The absolute path of the file to read"), "offset": I("The line to start at"), "limit": I("How many lines to read")}, "required": ["file_path"]}},
    {"name": "Bash", "description": "Runs a shell command in a persistent session and returns its output. Quote paths that contain spaces. Prefer the dedicated tools for reading and searching files.",
     "input_schema": {"type": "object", "properties": {"command": S("The command to run"), "description": S("A few words on what the command does"), "timeout": I("Milliseconds before the command is stopped (max 600000)")}, "required": ["command"]}},
    {"name": "Glob", "description": "Finds files by name pattern, such as **/*.py or src/**/*.ts, and returns the matching paths sorted by modification time.",
     "input_schema": {"type": "object", "properties": {"pattern": S("The glob pattern"), "path": S("The folder to search in; the working directory if omitted")}, "required": ["pattern"]}},
    {"name": "Grep", "description": "Searches file contents with a regular expression (ripgrep syntax). Returns matching files, lines or counts.",
     "input_schema": {"type": "object", "properties": {"pattern": S("The regular expression"), "path": S("File or folder to search"), "glob": S("Filter files by glob"), "output_mode": {"type": "string", "enum": ["content", "files_with_matches", "count"]}}, "required": ["pattern"]}},
    {"name": "Edit", "description": "Replaces an exact string in a file with another. The file must have been read first. old_string must be unique in the file unless replace_all is set.",
     "input_schema": {"type": "object", "properties": {"file_path": S("The absolute path of the file"), "old_string": S("The text to replace"), "new_string": S("The replacement"), "replace_all": {"type": "boolean"}}, "required": ["file_path", "old_string", "new_string"]}},
    {"name": "Write", "description": "Writes a file, replacing it if it exists. Read an existing file before overwriting it.",
     "input_schema": {"type": "object", "properties": {"file_path": S("The absolute path of the file"), "content": S("The content to write")}, "required": ["file_path", "content"]}},
    {"name": "WebFetch", "description": "Fetches a URL and answers a question about its content.",
     "input_schema": {"type": "object", "properties": {"url": S("The URL"), "prompt": S("What to find out from the page")}, "required": ["url", "prompt"]}},
]

def as_openai(tools):
    # what the server's messages route makes of them (src/server/dialects.cpp): the same prompt tokens
    return [fn(t["name"], t.get("description", ""), t["input_schema"]["properties"], t["input_schema"].get("required", [])) for t in tools]

SYS_SHORT = "You are a coding assistant working in the user's repository. Use the tools to look at files and run commands when you need to."
SYS_AGENT = """You are an interactive command line agent that helps users with software engineering tasks in their own repository. Use the instructions below and the tools available to you to assist the user.

# Tone
Be concise and direct. Answer in a few lines unless the user asks for detail. Do not add preamble or a summary of what you did unless asked. Never invent file contents, command output or test results: if you need to know what a file says, read it with the tools.

# Doing tasks
The user will mostly ask you to fix bugs, add features, refactor code, explain code and run builds or tests. For these:
- Look at the code before you answer. Use the search tools to find what you need, and read the files you will talk about.
- Follow the conventions of the code around you: naming, formatting, libraries in use. Never assume a library is available; check the project's manifest first.
- After a change, run the project's tests or build if you know how. If you do not know the command, look for it in the README or ask.
- Never commit changes unless the user asks you to.

# Tool use
- You can call several tools in one reply when the calls do not depend on each other.
- Prefer the dedicated tools to shell commands for reading (Read), searching file names (Glob) and searching contents (Grep).
- Paths are absolute. The working directory is /home/dev/project.

# Environment
Working directory: /home/dev/project
Is a git repository: yes
Platform: linux
"""

PARSER_PY = '''import re

HEADER = re.compile(r"^(\\w[\\w-]*):\\s*(.*)$")


class ParseError(Exception):
    pass


def parse_header(line):
    m = HEADER.match(line.rstrip("\\r\\n"))
    if not m:
        raise ParseError(f"not a header line: {line!r}")
    return m.group(1).lower(), m.group(2).strip()


def parse_message(text):
    head, _, body = text.partition("\\n\\n")
    headers = {}
    for line in head.splitlines():
        if line.startswith((" ", "\\t")) and headers:
            last = next(reversed(headers))
            headers[last] += " " + line.strip()
            continue
        name, value = parse_header(line)
        headers[name] = value
    return headers, body
'''

def long_source(name, limit):
    p = ROOT / name
    return p.read_text(encoding="utf-8")[:limit]

def call_msg(cid, name, args):
    return {"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}

def tool_msg(cid, text):
    return {"role": "tool", "tool_call_id": cid, "content": text}

def U(t): return {"role": "user", "content": t}
def SY(t): return {"role": "system", "content": t}

# ---- prompts -------------------------------------------------------------------------------------------------------
# id -> (what, route, tools, messages). route "chat" (OpenAI tools) or "messages" (Anthropic tools; logprobs are read
# through chat completions with the same rendered prompt). Thinking off unless the id starts with "t".

def prompts():
    P = {}
    P["p01"] = ("#14 shape: read and explain, no system", "chat", TOOLS_FS, [U("Read the file src/parser.py and tell me what it does.")])
    P["p02"] = ("read and explain, short system", "chat", TOOLS_FS, [SY(SYS_SHORT), U("Read the file src/parser.py and tell me what it does.")])
    P["p03"] = ("what is in a config file", "chat", TOOLS_FS, [U("What's in config/settings.yaml?")])
    P["p04"] = ("list the project root", "chat", TOOLS_FS, [SY(SYS_SHORT), U("List the files in the project root.")])
    P["p05"] = ("run the tests", "chat", TOOLS_FS, [SY(SYS_SHORT), U("Run the tests and tell me whether anything fails.")])
    P["p06"] = ("find a definition", "chat", TOOLS_FS, [SY(SYS_SHORT), U("Where is the function parse_header defined?")])
    P["p07"] = ("weather now", "chat", TOOLS_WEB, [U("What's the weather in Berlin right now?")])
    P["p08"] = ("git log", "chat", TOOLS_FS, [SY(SYS_SHORT), U("Show me the last five commits.")])
    P["p09"] = ("summarize README, no system", "chat", TOOLS_FS, [U("Open README.md and summarize it in two sentences.")])
    P["p10"] = ("count lines", "chat", TOOLS_FS, [SY(SYS_SHORT), U("How many lines does src/main.c have?")])
    P["p11"] = ("second turn: read the tests too", "chat", TOOLS_FS, [
        SY(SYS_SHORT), U("Read src/parser.py."), call_msg("c1", "read_file", {"path": "src/parser.py"}), tool_msg("c1", PARSER_PY),
        {"role": "assistant", "content": "It parses RFC 822 style messages: `parse_header` splits one `Name: value` line (lower-casing the name), and `parse_message` splits the header block from the body at the first blank line, folding continuation lines into the previous header. Malformed lines raise `ParseError`."},
        U("Now read tests/test_parser.py and tell me whether the tests cover the error path.")])
    P["p12"] = ("fetch a URL", "chat", TOOLS_WEB, [U("Fetch https://example.com/status.json and tell me what it says.")])
    P["p13"] = ("German: read a todo file", "chat", TOOLS_FS, [U("Lies die Datei notes/todo.md und sag mir, was noch offen ist.")])
    P["p14"] = ("agent tools: read and explain", "messages", TOOLS_AGENT, [SY(SYS_AGENT), U("Read src/server/main.cpp and explain what it does.")])
    P["p15"] = ("agent tools: fix a typo", "messages", TOOLS_AGENT, [SY(SYS_AGENT), U("There's a typo in docs/intro.md, the word 'recieve'. Fix it.")])
    P["p16"] = ("agent tools: run npm test", "messages", TOOLS_AGENT, [SY(SYS_AGENT), U("Run npm test and tell me the result.")])
    src = long_source("src/chat/parser.cpp", 20000)
    P["p17"] = ("agent tools, ~6K tokens: read another file", "messages", TOOLS_AGENT, [
        SY(SYS_AGENT), U("Read /home/dev/project/src/chat/parser.cpp."),
        call_msg("t1", "Read", {"file_path": "/home/dev/project/src/chat/parser.cpp"}), tool_msg("t1", src),
        {"role": "assistant", "content": "This is the reply parser: it turns the model's tokens into reasoning, content and tool calls, tracking code fences in the thinking so a `<tool_call>` inside code does not open a call."},
        U("Now look at src/server/generate.cpp and tell me where the parser is reset.")])
    P["p18"] = ("short system, ~6K tokens: check the header", "chat", TOOLS_FS, [
        SY(SYS_SHORT), U("Read src/chat/parser.cpp."), call_msg("c1", "read_file", {"path": "src/chat/parser.cpp"}), tool_msg("c1", src),
        {"role": "assistant", "content": "It is the parser for the model's replies: thinking, content and tool calls."},
        U("Read the header src/chat/parser.h too and check that the declarations match the definitions.")])
    # prompts where the model hesitates more: the question can be answered (badly) without a tool
    SYS_HELP = "You are a helpful assistant."
    P["h01"] = ("helpful-assistant system: read and explain", "chat", TOOLS_FS, [SY(SYS_HELP), U("Read the file main.py and tell me what it does.")])
    P["h02"] = ("what does a file do (no 'read')", "chat", TOOLS_FS, [U("Can you tell me what utils.js does?")])
    P["h03"] = ("is there a README", "chat", TOOLS_FS, [SY(SYS_SHORT), U("Is there a README in this project?")])
    P["h04"] = ("which Python version", "chat", TOOLS_FS, [SY(SYS_SHORT), U("What version of Python does this project use?")])
    P["h05"] = ("do the tests pass", "chat", TOOLS_FS, [SY(SYS_SHORT), U("Do the tests pass?")])
    P["h06"] = ("latest Node.js version", "chat", TOOLS_WEB, [U("What's the latest version of Node.js?")])
    P["h07"] = ("explain the project", "chat", TOOLS_FS, [SY(SYS_SHORT), U("Explain what this project does.")])
    P["h08"] = ("why does the build fail", "chat", TOOLS_FS, [SY(SYS_SHORT), U("Why does the build fail?")])
    P["h09"] = ("agent tools: what does this repo do", "messages", TOOLS_AGENT, [SY(SYS_AGENT), U("What does this repo do?")])
    P["h10"] = ("agent tools: error handling", "messages", TOOLS_AGENT, [SY(SYS_AGENT), U("How is error handling done in this codebase?")])
    P["h11"] = ("current Bitcoin price", "chat", TOOLS_WEB, [SY(SYS_HELP), U("What is the price of Bitcoin right now?")])
    P["h12"] = ("~6K tokens: is there a test for it", "chat", TOOLS_FS, [
        SY(SYS_SHORT), U("Read src/chat/parser.cpp."), call_msg("c1", "read_file", {"path": "src/chat/parser.cpp"}), tool_msg("c1", src),
        {"role": "assistant", "content": "It is the parser for the model's replies: thinking, content and tool calls."},
        U("Is there a test for the code-fence tracking?")])
    for k in ("p01", "p09", "p14"):   # controls with thinking on (counts only: the first token is thinking)
        w, r, t, m = P[k]
        P["t" + k[1:]] = (w + ", thinking on", r, t, m)
    return P

GRID_TASKS = [
    "Read the file src/parser.py and tell me what it does.",
    "What's in config/settings.yaml?",
    "List the files in the project root.",
    "Run the tests and tell me whether anything fails.",
    "Where is the function parse_header defined?",
    "Show me the last five commits.",
    "Open README.md and summarize it in two sentences.",
    "How many lines does src/main.c have?",
    "Check whether the file .env exists.",
    "Look at package.json and tell me which test framework we use.",
    "Find all TODO comments in the code.",
    "Read Makefile and explain the build targets.",
]

def grid_prompts():
    # a wider net for the call format: 4 system prompts x 2 tool lists x 12 tasks (thinking off)
    systems = [("nosys", None), ("help", "You are a helpful assistant."), ("short", SYS_SHORT), ("agent", SYS_AGENT)]
    tools = [("fs", TOOLS_FS), ("agent", as_openai(TOOLS_AGENT))]
    P = {}
    for si, (sn, sy) in enumerate(systems):
        for ti, (tn, tl) in enumerate(tools):
            for k, task in enumerate(GRID_TASKS):
                P[f"g{si}{ti}{k:02d}"] = (f"{sn}/{tn}: {task}", "chat", tl, ([SY(sy)] if sy else []) + [U(task)])
    return P

PROMPT_SET = "base"
LATENCY = []   # --latency: prompt ids timed greedy, one request at a time
LAT_REPS = 10

# ---- requests ------------------------------------------------------------------------------------------------------

def post(url, path, body, timeout=300):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

def chat_body(pid, p, **kw):
    what, route, tools, msgs = p
    b = {"model": "nibbler", "messages": msgs, "tools": tools if route == "chat" else as_openai(tools)}
    if not pid.startswith("t"): b["chat_template_kwargs"] = {"enable_thinking": False}
    b.update(kw)
    return b

def messages_body(pid, p, max_tokens):
    what, route, tools, msgs = p
    system = "\n\n".join(m["content"] for m in msgs if m["role"] == "system")
    out = []
    for m in msgs:   # OpenAI history -> Anthropic blocks
        if m["role"] == "system": continue
        if m["role"] == "user": out.append({"role": "user", "content": m["content"]})
        elif m["role"] == "assistant" and m.get("tool_calls"):
            c = m["tool_calls"][0]
            out.append({"role": "assistant", "content": [{"type": "tool_use", "id": c["id"], "name": c["function"]["name"], "input": json.loads(c["function"]["arguments"])}]})
        elif m["role"] == "assistant": out.append({"role": "assistant", "content": m["content"]})
        elif m["role"] == "tool": out.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}]})
    b = {"model": "nibbler", "max_tokens": max_tokens, "system": system, "messages": out, "tools": tools}
    if not pid.startswith("t"): b["thinking"] = {"type": "disabled"}
    return b

def first_entry(o):
    # the first logprobs entry wherever the server put it (content, reasoning_content or a call's content)
    if isinstance(o, dict):
        if "top_logprobs" in o and "logprob" in o: return o
        for k in ("content", "reasoning_content", "tool_calls"):
            if k in o:
                e = first_entry(o[k])
                if e: return e
        for v in o.values():
            e = first_entry(v)
            if e: return e
    elif isinstance(o, list):
        for v in o:
            e = first_entry(v)
            if e: return e
    return None

def first_token(url, pid, p):
    r = post(url, "/v1/chat/completions", chat_body(pid, p, max_tokens=1, temperature=0, logprobs=True, top_logprobs=20))
    e = first_entry(r["choices"][0].get("logprobs"))
    if e is None:   # the server leaves </think> out of the logprobs: a first token of </think> has no entry
        print(f"  {pid}: no logprobs entry (reply {json.dumps(r['choices'][0]['message'])[:80]}): left out", flush=True)
        return None
    top = [(t["token"], t["logprob"]) for t in e["top_logprobs"]]
    p_call = sum(math.exp(lp) for tok, lp in top if tok == "<tool_call>")
    floor = math.exp(top[-1][1]) if top else 0.0
    ws = sum(math.exp(lp) for tok, lp in top if tok.strip() == "" and tok != "")
    # the call's second token: after <tool_call> the format wants "\n" (then "<function="); /v1/completions with the
    # rendered prompt plus <tool_call> and logprobs (the server's completions take them since lever 46)
    text = post(url, "/apply-template", chat_body(pid, p))["prompt"]
    r2 = post(url, "/v1/completions", {"model": "nibbler", "prompt": text + "<tool_call>", "max_tokens": 1,
                                       "temperature": 0, "logprobs": True, "top_logprobs": 20})
    e2 = first_entry(r2["choices"][0].get("logprobs"))
    top2 = [(t["token"], t["logprob"]) for t in e2["top_logprobs"]] if e2 else []
    p_nl = sum(math.exp(lp) for tok, lp in top2 if tok == "\n")
    return {"p_call": p_call, "in_top": any(tok == "<tool_call>" for tok, _ in top), "floor": floor, "p_ws": ws,
            "top1": top[0][0], "p_top1": math.exp(top[0][1]), "prompt_tokens": r.get("usage", {}).get("prompt_tokens"),
            "top5": [(tok, round(math.exp(lp), 4)) for tok, lp in top[:5]],
            "p_nl": p_nl, "top2": [(tok, round(math.exp(lp), 4)) for tok, lp in top2[:3]],
            "prompt_tokens2": r2.get("usage", {}).get("prompt_tokens")}

SAMPLE_KW = {}   # --sample-kw: extra members of the sampled chat requests (e.g. {"logprobs": true})
DUMP = False

def classify_text(text):
    return "bad" if "<tool_call>" in (text or "") or "<function=" in (text or "") else "none"

def sample_once(url, pid, p, max_tokens):
    # -> "call" (the server parsed a tool call), "bad" (a call the parser could not read: it stays text), "none"
    if p[1] == "messages" and not SAMPLE_KW:
        r = post(url, "/v1/messages", messages_body(pid, p, max_tokens))
        blocks = r.get("content", [])
        k = "call" if any(b.get("type") == "tool_use" for b in blocks) else classify_text(" ".join(b.get("text", "") for b in blocks))
        if DUMP: print(f"    {pid} {k} {r.get('stop_reason')} {json.dumps(blocks)[:160]}", flush=True)
        return k
    t0 = time.time()
    r = post(url, "/v1/chat/completions", chat_body(pid, p, max_tokens=max_tokens, **SAMPLE_KW))
    c = r["choices"][0]
    m = c["message"]
    k = "call" if m.get("tool_calls") or c.get("finish_reason") == "tool_calls" else classify_text(m.get("content"))
    if DUMP:
        calls = [(x["function"]["name"], x["function"]["arguments"]) for x in m.get("tool_calls") or []]
        print(f"    {pid} {k} {time.time() - t0:.2f} s {c.get('finish_reason')} calls {calls} text {(m.get('content') or '')[:90]!r}", flush=True)
    return k

GREEDY = ["p02", "p01"]
SAMPLED = ["p02", "p05", "h04", "h07", "h09", "h12", "p14", "t01"]

def sample(url, pid, p, n):
    max_tokens = 1536 if pid.startswith("t") else 200
    res = [None] * n
    def go(i):
        try: res[i] = sample_once(url, pid, p, max_tokens)
        except Exception as ex: res[i] = repr(ex)
    th = [threading.Thread(target=go, args=(i,)) for i in range(n)]
    for t in th: t.start()
    for t in th: t.join()
    errs = [x for x in res if x not in ("call", "bad", "none")]
    if errs: print(f"  {pid}: errors {errs[:2]}", flush=True)
    return [sum(1 for x in res if x == "call"), sum(1 for x in res if x == "bad"), n - len(errs)]

def all_entries(o, out):
    if isinstance(o, dict):
        if "top_logprobs" in o and "logprob" in o:
            out.append(o)
            return out
        for v in o.values(): all_entries(v, out)
    elif isinstance(o, list):
        for v in o: all_entries(v, out)
    return out

def greedy_tokens(url, pid, p, n=40):
    # the greedy reply's tokens with their top 3 (exact head): where a call goes wrong
    r = post(url, "/v1/chat/completions", chat_body(pid, p, max_tokens=n, temperature=0, logprobs=True, top_logprobs=3))
    c = r["choices"][0]
    ent = all_entries(c.get("logprobs"), [])
    return [(e["token"], round(math.exp(e["logprob"]), 3), [(t["token"], round(math.exp(t["logprob"]), 3)) for t in e["top_logprobs"]]) for e in ent]

def measure(url, out, n_sample, only=None, sample_ids=None):
    P = prompts()
    G = grid_prompts() if PROMPT_SET in ("grid", "all") else {}
    res = {"first": {}, "sample": {}, "set": PROMPT_SET}
    if G:
        for pid, p in G.items():
            f = first_token(url, pid, p)
            if f is None: continue
            res["first"][pid] = f
            if f["p_nl"] < 0.9: print(f"  {pid} P(call) {f['p_call']*100:6.2f} %  P(\\n|call) {f['p_nl']*100:6.2f} %  2nd {f['top2'][:2]}  {p[0]}", flush=True)
        g = [v for k, v in res["first"].items() if k.startswith("g")]
        print(f"  grid: {len(g)} prompts, P(call) mean {sum(v['p_call'] for v in g)/len(g)*100:.1f} %, P(\\n|call) mean "
              f"{sum(v['p_nl'] for v in g)/len(g)*100:.2f} % min {min(v['p_nl'] for v in g)*100:.1f} %, below 90 %: "
              f"{sum(1 for v in g if v['p_nl'] < 0.9)}, below 99 %: {sum(1 for v in g if v['p_nl'] < 0.99)}", flush=True)
    for pid, p in P.items():
        if PROMPT_SET == "grid": break
        if pid.startswith("t") or (only and pid not in only): continue
        f = first_token(url, pid, p)
        if f is None: continue
        res["first"][pid] = f
        print(f"  {pid} P(call) {f['p_call']*100:6.2f} %  P(\\n|call) {f['p_nl']*100:6.2f} %  top1 {f['top1']!r} {f['p_top1']*100:5.1f} %  "
              f"2nd {f['top2'][:2]}  tokens {f['prompt_tokens']}/{f['prompt_tokens2']}  {p[0]}", flush=True)
    res["greedy"] = {}
    for pid in (GREEDY if PROMPT_SET != "grid" else []):
        g = greedy_tokens(url, pid, P[pid])
        res["greedy"][pid] = g
        print(f"  {pid} greedy: " + "".join(t for t, _, _ in g).replace("\n", "\\n")[:160], flush=True)
    if n_sample:
        PG = {**P, **grid_prompts()}
        for pid in (sample_ids or SAMPLED):
            k, bad, n = sample(url, pid, PG[pid], n_sample)
            res["sample"][pid] = [k, bad, n]
            print(f"  {pid} tool calls {k}/{n}, malformed {bad}", flush=True)
    if out:
        Path(out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res

# ---- configurations ------------------------------------------------------------------------------------------------
SERVE = ["gdn", "hc", "head", "attn_q", "attn_k", "attn_o", "shared", "moe_y", "dense_a8", "moe_a8", "dense_w4"]
USER_FLAGS = ["--kv8", "--prompt-r16", "--prompt-hc2", "--prompt-gdnc", "--prompt-a16", "--prompt-k8-min", "0",
              "--qsa-key16", "--copy-wide", "128", "--prompt-chunk", "16384", "--snap-stride", "8192"]

def config(name):
    """-> (env, extra flags). Names: default, user, stage1, kv8 (#14's all-off), no-<group>, only-<group>, k8all,
    nok8, exact-head, or env:<NAME=value,...>."""
    if name == "default": return {}, []
    if name == "user": return {}, USER_FLAGS          # the installed settings.json's prompt and cache options
    if name == "stage1": return {"NIBBLER_STAGE": "1"}, []
    if name == "kv8": return {"NIBBLER_STAGE2": "kv8"}, []
    if name == "k8all": return {"NIBBLER_PROMPT_K8_MIN": "0"}, []
    if name == "nok8": return {"NIBBLER_PROMPT_K8": "0"}, []
    if name.startswith("no-"):
        g = name[3:].split("+")
        return {"NIBBLER_STAGE2": ",".join(x for x in SERVE if x not in g)}, []
    if name.startswith("only-"):
        return {"NIBBLER_STAGE2": name[5:].replace("+", ",")}, []
    if name.startswith("env:"):
        return dict(kv.split("=", 1) for kv in name[4:].split(",")), []
    raise SystemExit(f"unknown configuration {name}")

def run(name, exe, out, n_sample, port, model_dir, models, only, sample_ids):
    env, flags = config(name)
    e = dict(os.environ)
    e.update(env)
    args = [exe, "--models", models, "--model-dir", model_dir, "--port", str(port), "--host", "127.0.0.1",
            "--ctx", "32768", "--slots", "8", "--no-vision"] + flags
    print(f"[{name}] env {env} flags {flags}", flush=True)
    t0 = time.time()
    log = open(str(out) + ".log", "w", encoding="utf-8")
    proc = subprocess.Popen(args, env=e, stdout=log, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}"
    try:
        while True:
            if proc.poll() is not None: raise SystemExit(f"server ended with {proc.returncode} (log {out}.log)")
            if time.time() - t0 > 120: raise SystemExit("server did not answer in 120 s")
            try:
                urllib.request.urlopen(url + "/health", timeout=2).read()
                break
            except Exception:
                time.sleep(0.5)
        print(f"  up after {time.time() - t0:.1f} s", flush=True)
        if DUMP: print("  ids of \\n<function=read_file>:", post(url, "/tokenize", {"content": "\n<function=read_file>"})["tokens"], flush=True)
        res = measure(url, None, n_sample, only, sample_ids) if not LATENCY else {"first": {}, "sample": {}}
        if LATENCY:   # greedy requests one after another: the call guard's second pass in wall time
            PG = {**prompts(), **grid_prompts()}
            res["latency"] = {}
            for pid in LATENCY:
                ts, kinds = [], []
                for _ in range(LAT_REPS):
                    t1 = time.time()
                    r = post(url, "/v1/chat/completions", chat_body(pid, PG[pid], max_tokens=64, temperature=0))
                    ts.append(time.time() - t1)
                    m = r["choices"][0]["message"]
                    kinds.append("call" if m.get("tool_calls") else classify_text(m.get("content")))
                ts.sort()
                res["latency"][pid] = {"median": ts[len(ts) // 2], "mean": sum(ts) / len(ts), "kinds": kinds,
                                       "tokens": r.get("usage", {}).get("completion_tokens")}
                print(f"  {pid} greedy x{LAT_REPS}: median {ts[len(ts)//2]*1000:.0f} ms, mean {sum(ts)/len(ts)*1000:.0f} ms, "
                      f"{r.get('usage', {}).get('completion_tokens')} tokens, {kinds[0]}", flush=True)
        res["ids"] = {}
        for pid in ("p01", "p02", "p07", "p09", "h04"):   # the prompts' ids, for tools/ref/forward_ref.py run
            try: res["ids"][pid] = prompt_ids(url, pid)
            except Exception as ex: print(f"  ids {pid}: {ex!r}")
        res["config"] = name
        res["env"] = env
        res["flags"] = flags
        Path(out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    finally:
        proc.terminate()
        try: proc.wait(20)
        except subprocess.TimeoutExpired: proc.kill(); proc.wait()
        log.close()
    print(f"  done in {time.time() - t0:.1f} s", flush=True)

def report(files):
    rows = []
    for f in files:
        r = json.loads(Path(f).read_text(encoding="utf-8"))
        ps = [v["p_call"] for v in r["first"].values()]
        if not ps: continue
        nl = [v.get("p_nl", float("nan")) for v in r["first"].values()]
        low = sum(1 for v in r["first"].values() if v.get("p_nl", 1) < 0.9)
        ok = [v["p_call"] * v.get("p_nl", float("nan")) for v in r["first"].values()]
        mean = sum(ps) / len(ps)
        geo = math.exp(sum(math.log(max(x, 1e-6)) for x in ps) / len(ps))
        smp = " ".join(f"{k} {v[0]}/{v[-1]}" + (f" ({v[1]} bad)" if len(v) == 3 and v[1] else "") for k, v in r.get("sample", {}).items())
        rows.append((r.get("config", Path(f).stem), mean, geo, min(ps), max(ps), r["first"], smp,
                     sum(nl) / len(nl), min(nl), sum(ok) / len(ok), low, len(ps)))
    ids = sorted({k for row in rows for k in row[5] if not k.startswith("g")})
    print("| Configuration | prompts | P(call) mean | min | max | P(\\n after call) mean | min | below 90 % | P(well-formed start) mean | tool calls in 10 (malformed) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name, mean, geo, lo, hi, first, smp, nlm, nlmin, okm, low, n in rows:
        print(f"| {name} | {n} | {mean*100:.1f} | {lo*100:.1f} | {hi*100:.1f} | {nlm*100:.2f} | {nlmin*100:.1f} | {low} | {okm*100:.1f} | {smp} |")
    print()
    print("| Configuration | " + " | ".join(ids) + " |")
    print("|---|" + "---|" * len(ids))
    for name, mean, geo, lo, hi, first, smp, *_ in rows:
        cells = " | ".join((f"{first[k]['p_call']*100:.0f}" + (f"/{first[k]['p_nl']*100:.0f}" if 'p_nl' in first[k] else "")) if k in first else "" for k in ids)
        print(f"| {name} | {cells} |")

def prompt_ids(url, pid):
    p = prompts()[pid]
    text = post(url, "/apply-template", chat_body(pid, p))["prompt"]
    return post(url, "/tokenize", {"content": text})["tokens"]

def show_prompt(pid, url):
    print(",".join(map(str, prompt_ids(url, pid))))

def main():
    ap = argparse.ArgumentParser(description="P(<tool_call> first) on agent prompts with thinking off (lever 46).")
    ap.add_argument("cmd", choices=["measure", "run", "report", "prompt"])
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--url", default="http://127.0.0.1:8085")
    ap.add_argument("--out", default="")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--only", default="")
    ap.add_argument("--sample-ids", default="")
    ap.add_argument("--sample-kw", default="")
    ap.add_argument("--dump", action="store_true")
    ap.add_argument("--set", default="base", choices=["base", "grid", "all"])
    ap.add_argument("--latency", default="")
    ap.add_argument("--exe", default=str(ROOT / "build" / "main" / "bin" / "nibbler.exe"))
    ap.add_argument("--port", type=int, default=8146)
    ap.add_argument("--model-dir", default=os.environ.get("NIBBLER_MODEL_DIR", r"D:\Models\nvidia-Qwen4-35B-NVFP4"))
    ap.add_argument("--models", default=os.environ.get("NIBBLER_MODELS", os.path.expandvars(r"%LOCALAPPDATA%\Nibbler\models")))
    a = ap.parse_args()
    global DUMP, PROMPT_SET
    DUMP = a.dump
    PROMPT_SET = a.set
    LATENCY.extend(x for x in a.latency.split(",") if x)
    if a.sample_kw: SAMPLE_KW.update(json.loads(a.sample_kw))
    only = [x for x in a.only.split(",") if x] or None
    sids = [x for x in a.sample_ids.split(",") if x] or None
    if a.cmd == "measure": measure(a.url, a.out, a.sample, only, sids)
    elif a.cmd == "run":
        for name in a.rest[0].split(";"):
            safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)
            out = a.out if ";" not in a.rest[0] else str(Path(a.out).with_name(f"{Path(a.out).stem}-{safe}.json"))
            run(name, a.exe, out, a.sample, a.port, a.model_dir, a.models, only, sids)
    elif a.cmd == "report": report(a.rest)
    elif a.cmd == "prompt": show_prompt(a.rest[0], a.url)

if __name__ == "__main__":
    main()
