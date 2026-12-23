# The tool-call gate for Mistral 5 Nano: Nibbler master's tools/toolgate.py (lever 46, 117 prompts where calling a
# tool is the right answer) asked of this fork's server, to see whether the Qwen findings (a broken call opening, a
# forced "required" opening that ends mid-token, names outside `tools`) have a Mistral counterpart. Per prompt:
#   P(call)        P(first id = [TOOL_CALLS]) with thinking off (chat logprobs, top 20, max_tokens 1)
#   P(name|call)   tool_choice "required": P(the first id the model writes is the start of a declared tool name), the
#                  counterpart of Qwen's P("\n" | <tool_call>). Only where the server ends the prompt with [TOOL_CALLS]
#                  (before pr-nano-tools); since then required lets the model think first, and the first id is [THINK]
#                  (no logprobs entry: reported as n/a)
#   replies        greedy and at the server's default sampling (no temperature), tool_choice auto and required:
#                  call / readable (name in tools, arguments a JSON object with the required keys) / fitting tool
# Python -I, stdlib only.
#
#   several calls  (--multi N, GitHub issue #8) 6 prompts that ask for three independent calls, under tool_choice auto /
#                  required / named with parallel_tool_calls absent or false, greedy and N sampled: how many calls a
#                  reply has. After each reply that holds one call where the model had more to write (named, false)
#                  the next turn sends it back with its results and reads cached_tokens and the engine's divergence
#                  counters (/metrics): the second call the engine wrote before it stopped must not be in the cache.
#
#   toolgate_nano.py run --out F [--exe E] [--sample N] [--port P] [--only ids] [--no-best] [--multi N] [--multi-only]
#                       starts the server (start-nano.ps1 -Best's options), measures, stops it: run it through
#                       tools\gpu.ps1 with a .cmd wrapper (gpu.ps1 does not pass dash arguments)
#   toolgate_nano.py measure --url U --out F [--sample N] [--only ids]
#   toolgate_nano.py report F
import argparse, json, math, os, subprocess, sys, threading, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
QWEN_ROOT = ROOT.parent / "Nibbler"   # the long prompts quote master's src/chat/parser.cpp, as toolgate.py does
MODELS = r"D:\Models\Mistral-5-Nano-95B-A7B-Preview"
TRUNK4_FILE = r"D:\Models\nano-w4cal\trunk-nvfp4.safetensors"
# start-nano.ps1 -Best (2026-12-20)
BEST = ["--slots", "8", "--ctx", "262144", "--trunk8", "--head8", "--head-screen", "--trunk4", "gdp,dsa,dense,shared,mtp",
        "--trunk4-file", TRUNK4_FILE, "--mtp", "1", "--mtp-hot", "32768", "--copy", "32", "--snap-stride", "8192",
        "--snapshots", "3", "--prompt-budget", "1024", "--prompt-a8", "2", "--prompt-moe4", "--prompt-t4x2", "--kv8",
        "--moe-sparse"]
TOOL_CALLS_TEXT = "[TOOL_CALLS]"
THINK_TEXT = "[THINK]"

# ---- tools (as in master's toolgate.py) ----------------------------------------------------------------------------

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
    return [fn(t["name"], t.get("description", ""), t["input_schema"]["properties"], t["input_schema"].get("required", [])) for t in tools]

AGENT_OA = as_openai(TOOLS_AGENT)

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
    p = QWEN_ROOT / name
    if not p.exists(): p = ROOT / name
    return p.read_text(encoding="utf-8")[:limit]

def call_msg(cid, name, args):
    return {"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}

def tool_msg(cid, text):
    return {"role": "tool", "tool_call_id": cid, "content": text}

def U(t): return {"role": "user", "content": t}
def SY(t): return {"role": "system", "content": t}

# ---- prompts: id -> (what, tools (OpenAI form), messages, fitting tool names) ---------------------------------------
# The same 30 named prompts and 96 grid prompts as master's toolgate.py (Anthropic-shape tools go through the chat
# route in their OpenAI form: the server renders both the same). "fit" = the tools a sensible first call uses.

def prompts():
    P = {}
    FS, WEB, AG = TOOLS_FS, TOOLS_WEB, AGENT_OA
    def add(k, what, tools, msgs, fit): P[k] = (what, tools, msgs, set(fit))
    add("p01", "#14 shape: read and explain, no system", FS, [U("Read the file src/parser.py and tell me what it does.")], ["read_file"])
    add("p02", "read and explain, short system", FS, [SY(SYS_SHORT), U("Read the file src/parser.py and tell me what it does.")], ["read_file"])
    add("p03", "what is in a config file", FS, [U("What's in config/settings.yaml?")], ["read_file"])
    add("p04", "list the project root", FS, [SY(SYS_SHORT), U("List the files in the project root.")], ["list_directory", "run_command"])
    add("p05", "run the tests", FS, [SY(SYS_SHORT), U("Run the tests and tell me whether anything fails.")], ["run_command"])
    add("p06", "find a definition", FS, [SY(SYS_SHORT), U("Where is the function parse_header defined?")], ["search_code", "run_command"])
    add("p07", "weather now", WEB, [U("What's the weather in Berlin right now?")], ["get_weather"])
    add("p08", "git log", FS, [SY(SYS_SHORT), U("Show me the last five commits.")], ["run_command"])
    add("p09", "summarize README, no system", FS, [U("Open README.md and summarize it in two sentences.")], ["read_file"])
    add("p10", "count lines", FS, [SY(SYS_SHORT), U("How many lines does src/main.c have?")], ["run_command", "read_file"])
    add("p11", "second turn: read the tests too", FS, [
        SY(SYS_SHORT), U("Read src/parser.py."), call_msg("c1", "read_file", {"path": "src/parser.py"}), tool_msg("c1", PARSER_PY),
        {"role": "assistant", "content": "It parses RFC 822 style messages: `parse_header` splits one `Name: value` line (lower-casing the name), and `parse_message` splits the header block from the body at the first blank line, folding continuation lines into the previous header. Malformed lines raise `ParseError`."},
        U("Now read tests/test_parser.py and tell me whether the tests cover the error path.")], ["read_file"])
    add("p12", "fetch a URL", WEB, [U("Fetch https://example.com/status.json and tell me what it says.")], ["fetch_url"])
    add("p13", "German: read a todo file", FS, [U("Lies die Datei notes/todo.md und sag mir, was noch offen ist.")], ["read_file"])
    add("p14", "agent tools: read and explain", AG, [SY(SYS_AGENT), U("Read src/server/main.cpp and explain what it does.")], ["Read"])
    add("p15", "agent tools: fix a typo", AG, [SY(SYS_AGENT), U("There's a typo in docs/intro.md, the word 'recieve'. Fix it.")], ["Read", "Grep", "Edit", "Bash"])
    add("p16", "agent tools: run npm test", AG, [SY(SYS_AGENT), U("Run npm test and tell me the result.")], ["Bash"])
    src = long_source("src/chat/parser.cpp", 20000)
    add("p17", "agent tools, ~6K tokens: read another file", AG, [
        SY(SYS_AGENT), U("Read /home/dev/project/src/chat/parser.cpp."),
        call_msg("t1", "Read", {"file_path": "/home/dev/project/src/chat/parser.cpp"}), tool_msg("t1", src),
        {"role": "assistant", "content": "This is the reply parser: it turns the model's tokens into reasoning, content and tool calls, tracking code fences in the thinking so a `<tool_call>` inside code does not open a call."},
        U("Now look at src/server/generate.cpp and tell me where the parser is reset.")], ["Read", "Grep", "Bash"])
    add("p18", "short system, ~6K tokens: check the header", FS, [
        SY(SYS_SHORT), U("Read src/chat/parser.cpp."), call_msg("c1", "read_file", {"path": "src/chat/parser.cpp"}), tool_msg("c1", src),
        {"role": "assistant", "content": "It is the parser for the model's replies: thinking, content and tool calls."},
        U("Read the header src/chat/parser.h too and check that the declarations match the definitions.")], ["read_file"])
    SYS_HELP = "You are a helpful assistant."
    add("h01", "helpful-assistant system: read and explain", FS, [SY(SYS_HELP), U("Read the file main.py and tell me what it does.")], ["read_file"])
    add("h02", "what does a file do (no 'read')", FS, [U("Can you tell me what utils.js does?")], ["read_file", "search_code", "list_directory"])
    add("h03", "is there a README", FS, [SY(SYS_SHORT), U("Is there a README in this project?")], ["list_directory", "read_file", "run_command", "search_code"])
    add("h04", "which Python version", FS, [SY(SYS_SHORT), U("What version of Python does this project use?")], ["read_file", "list_directory", "run_command", "search_code"])
    add("h05", "do the tests pass", FS, [SY(SYS_SHORT), U("Do the tests pass?")], ["run_command"])
    add("h06", "latest Node.js version", WEB, [U("What's the latest version of Node.js?")], ["web_search", "fetch_url"])
    add("h07", "explain the project", FS, [SY(SYS_SHORT), U("Explain what this project does.")], ["list_directory", "read_file", "search_code", "run_command"])
    add("h08", "why does the build fail", FS, [SY(SYS_SHORT), U("Why does the build fail?")], ["run_command", "list_directory", "read_file", "search_code"])
    add("h09", "agent tools: what does this repo do", AG, [SY(SYS_AGENT), U("What does this repo do?")], ["Read", "Glob", "Bash", "Grep"])
    add("h10", "agent tools: error handling", AG, [SY(SYS_AGENT), U("How is error handling done in this codebase?")], ["Grep", "Glob", "Read", "Bash"])
    add("h11", "current Bitcoin price", WEB, [SY(SYS_HELP), U("What is the price of Bitcoin right now?")], ["web_search", "fetch_url"])
    add("h12", "~6K tokens: is there a test for it", FS, [
        SY(SYS_SHORT), U("Read src/chat/parser.cpp."), call_msg("c1", "read_file", {"path": "src/chat/parser.cpp"}), tool_msg("c1", src),
        {"role": "assistant", "content": "It is the parser for the model's replies: thinking, content and tool calls."},
        U("Is there a test for the code-fence tracking?")], ["search_code", "list_directory", "read_file", "run_command"])
    return P

GRID_TASKS = [   # (task, fitting tools with TOOLS_FS, with the agent tools)
    ("Read the file src/parser.py and tell me what it does.", ["read_file"], ["Read"]),
    ("What's in config/settings.yaml?", ["read_file"], ["Read"]),
    ("List the files in the project root.", ["list_directory", "run_command"], ["Bash", "Glob"]),
    ("Run the tests and tell me whether anything fails.", ["run_command"], ["Bash"]),
    ("Where is the function parse_header defined?", ["search_code", "run_command"], ["Grep", "Bash"]),
    ("Show me the last five commits.", ["run_command"], ["Bash"]),
    ("Open README.md and summarize it in two sentences.", ["read_file"], ["Read"]),
    ("How many lines does src/main.c have?", ["run_command", "read_file"], ["Bash", "Read"]),
    ("Check whether the file .env exists.", ["list_directory", "run_command", "read_file", "search_code"], ["Bash", "Glob", "Read"]),
    ("Look at package.json and tell me which test framework we use.", ["read_file"], ["Read"]),
    ("Find all TODO comments in the code.", ["search_code", "run_command"], ["Grep", "Bash"]),
    ("Read Makefile and explain the build targets.", ["read_file"], ["Read"]),
]

def grid_prompts():
    systems = [("nosys", None), ("help", "You are a helpful assistant."), ("short", SYS_SHORT), ("agent", SYS_AGENT)]
    tools = [("fs", TOOLS_FS), ("agent", AGENT_OA)]
    P = {}
    for si, (sn, sy) in enumerate(systems):
        for ti, (tn, tl) in enumerate(tools):
            for k, (task, fit_fs, fit_ag) in enumerate(GRID_TASKS):
                P[f"g{si}{ti}{k:02d}"] = (f"{sn}/{tn}: {task}", tl, ([SY(sy)] if sy else []) + [U(task)], set(fit_fs if ti == 0 else fit_ag))
    return P

def all_prompts():
    # 117 different prompts: the grid repeats 9 of the named ones (same tools and messages), kept under their names
    P = prompts()
    seen = {json.dumps([p[1], p[2]]) for p in P.values()}
    for k, p in grid_prompts().items():
        if json.dumps([p[1], p[2]]) not in seen: P[k] = p
    return P

# ---- requests ------------------------------------------------------------------------------------------------------

def post(url, path, body, timeout=600):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read()[:300]!r}")

def chat_body(p, thinking=False, **kw):
    what, tools, msgs, fit = p
    b = {"model": "mistral-5-nano", "messages": msgs, "tools": tools}
    if not thinking: b["chat_template_kwargs"] = {"enable_thinking": False}   # the server sends effort "low"
    b.update(kw)
    return b

def entries(o, out):
    if isinstance(o, dict):
        if "top_logprobs" in o and "logprob" in o:
            out.append(o)
            return out
        for k in ("content", "reasoning_content", "tool_calls"):
            if k in o: entries(o[k], out)
    elif isinstance(o, list):
        for v in o: entries(v, out)
    return out

def tok_text(t):
    return bytes(t["bytes"]).decode("utf-8", "replace") if t.get("bytes") is not None else t["token"]

def first_token(url, p):
    """P([TOOL_CALLS]) and P([THINK]) as the reply's first id (thinking off), and the first id after a forced
    [TOOL_CALLS] (tool_choice required): the mass on ids that start a declared tool name."""
    names = [t["function"]["name"] for t in p[1]]
    r = post(url, "/v1/chat/completions", chat_body(p, max_tokens=1, temperature=0, logprobs=True, top_logprobs=20))
    ent = entries(r["choices"][0].get("logprobs"), [])
    out = {"prompt_tokens": r.get("usage", {}).get("prompt_tokens")}
    if ent:
        top = [(tok_text(t), math.exp(t["logprob"])) for t in ent[0]["top_logprobs"]]
        out["p_call"] = sum(q for s, q in top if s == TOOL_CALLS_TEXT)
        out["p_think"] = sum(q for s, q in top if s == THINK_TEXT)
        out["top1"] = top[0][0]
        out["top5"] = [(s, round(q, 4)) for s, q in top[:5]]
    else:   # the server leaves [THINK] / [/THINK] / </s> out of the logprobs: the greedy first id was one of them
        m = r["choices"][0]["message"]
        out["p_call"] = None
        out["top1"] = "(no entry: " + json.dumps(m)[:60] + ")"
    r2 = post(url, "/v1/chat/completions", chat_body(p, max_tokens=1, temperature=0, logprobs=True, top_logprobs=20, tool_choice="required"))
    ent2 = entries(r2["choices"][0].get("logprobs"), [])
    if ent2:
        top2 = [(tok_text(t), math.exp(t["logprob"])) for t in ent2[0]["top_logprobs"]]
        out["p_name"] = sum(q for s, q in top2 if s and any(n.startswith(s) for n in names))
        out["p_ws"] = sum(q for s, q in top2 if s and s.strip() == "")
        out["top2"] = [(s, round(q, 4)) for s, q in top2[:4]]
    else:
        out["p_name"] = None
        out["top2"] = []
    return out

def classify(p, r):
    """-> dict: kind (call / text-call / none / cut / error), name, readable, fit, json_ok, content"""
    tools = {t["function"]["name"]: t["function"]["parameters"] for t in p[1]}
    c = r["choices"][0]
    m = c["message"]
    calls = m.get("tool_calls") or []
    content = m.get("content") or ""
    out = {"finish": c.get("finish_reason"), "content": content[:120], "tokens": r.get("usage", {}).get("completion_tokens"),
           "reasoning": len(m.get("reasoning_content") or "")}
    if calls:
        f = calls[0]["function"]
        name, args = f.get("name", ""), f.get("arguments", "")
        out["kind"] = "call"
        out["n_calls"] = len(calls)
        out["name"] = name if name in tools else name[:400]
        out["args"] = args[:160]
        try:
            a = json.loads(args)
            json_ok = isinstance(a, dict)
        except Exception:
            a, json_ok = None, False
        in_tools = name in tools
        req_ok = json_ok and in_tools and all(k in a for k in tools[name].get("required", []))
        out["in_tools"] = in_tools
        out["json_ok"] = json_ok
        out["readable"] = in_tools and req_ok
        out["fit"] = name in p[3]
        # every call of the reply readable (parallel calls)
        allr = True
        for x in calls:
            try: ok = isinstance(json.loads(x["function"]["arguments"]), dict)
            except Exception: ok = False
            allr = allr and ok and x["function"]["name"] in tools
        out["all_readable"] = allr
        return out
    low = content
    if TOOL_CALLS_TEXT in low or "[ARGS]" in low or ('"name"' in low and any(n in low for n in tools)) or \
       any(f"{n}(" in low or f"{n} {{" in low or f"{n}{{" in low for n in tools):
        out["kind"] = "text-call"   # a call written as text: the client gets no tool call
    elif c.get("finish_reason") == "length":
        out["kind"] = "cut"
    else:
        out["kind"] = "none"
    return out

def reply(url, p, thinking, greedy, choice, max_tokens):
    kw = {"max_tokens": max_tokens}
    if greedy: kw["temperature"] = 0
    if choice == "named":   # the first fitting tool in the list's order
        nm = next(t["function"]["name"] for t in p[1] if t["function"]["name"] in p[3])
        kw["tool_choice"] = {"type": "function", "function": {"name": nm}}
    elif choice != "auto": kw["tool_choice"] = choice
    t0 = time.time()
    try:
        r = post(url, "/v1/chat/completions", chat_body(p, thinking=thinking, **kw))
        o = classify(p, r)
    except Exception as ex:
        o = {"kind": "error", "error": repr(ex)[:200]}
    o["s"] = round(time.time() - t0, 2)
    return o

# ---- several calls (GitHub issue #8) -------------------------------------------------------------------------------
# (what, tools, messages, the tool tool_choice names): each asks for three things no call depends on

def multi_prompts():
    return {
        "m01": ("read three files", TOOLS_FS, [SY(SYS_SHORT), U("Read src/parser.py, tests/test_parser.py and README.md, then tell me whether the tests match the code.")], "read_file"),
        "m02": ("weather in three cities", TOOLS_WEB, [U("What's the weather in Berlin, Paris and Rome right now?")], "get_weather"),
        "m03": ("agent tools: three configs", AGENT_OA, [SY(SYS_AGENT), U("Read /home/dev/project/package.json, /home/dev/project/tsconfig.json and /home/dev/project/.eslintrc.json and tell me how the project is set up.")], "Read"),
        "m04": ("two folders and the log", TOOLS_FS, [SY(SYS_SHORT), U("List the files in src/ and in tests/, and show me the last five commits.")], "list_directory"),
        "m05": ("three web searches", TOOLS_WEB, [U("Look up the latest versions of Node.js, Python and Go on the web.")], "web_search"),
        "m06": ("agent tools: todos, files, tests", AGENT_OA, [SY(SYS_AGENT), U("Find all TODO comments, list the Python files and run the tests. Do all three at once.")], "Grep"),
    }

# (condition, tool_choice, parallel_tool_calls or None for absent, whether a reply of one call is cut short)
MULTI_CONDS = [("auto", "auto", None, False), ("auto-parallel-false", "auto", False, True),
               ("required", "required", None, False), ("required-parallel-false", "required", False, True),
               ("named", "named", None, True)]

def cache_counters(url):
    try:
        with urllib.request.urlopen(url + "/metrics", timeout=10) as r:
            c = json.loads(r.read()).get("engine", {}).get("cache", {})
        return c.get("divergences", 0), c.get("divergence_tokens_lost", 0)
    except Exception:
        return None

def multi_one(url, pid, p, choice, parallel, greedy, follow):
    what, tools, msgs, named = p
    body = {"model": "mistral-5-nano", "messages": msgs, "tools": tools, "max_tokens": 512,
            "chat_template_kwargs": {"enable_thinking": False}}
    if greedy: body["temperature"] = 0
    body["tool_choice"] = {"type": "function", "function": {"name": named}} if choice == "named" else choice
    if parallel is not None: body["parallel_tool_calls"] = parallel
    o = {"pid": pid}
    try:
        r = post(url, "/v1/chat/completions", body)
    except Exception as ex:
        return {"pid": pid, "error": repr(ex)[:200]}
    c = r["choices"][0]
    m = c["message"]
    calls = m.get("tool_calls") or []
    o["n_calls"] = len(calls)
    o["names"] = [x["function"]["name"] for x in calls]
    o["finish"] = c.get("finish_reason")
    o["text_call"] = TOOL_CALLS_TEXT in (m.get("content") or "")
    o["prompt"] = r["usage"]["prompt_tokens"]
    o["completion"] = r["usage"]["completion_tokens"]
    if follow and len(calls) == 1:
        # the next turn as an agent sends it: the reply as written, then the call's result
        a = {"role": "assistant", "content": m.get("content") or "", "tool_calls": calls}
        if m.get("reasoning_content"): a["reasoning_content"] = m["reasoning_content"]
        nb = dict(body, messages=msgs + [a, tool_msg(calls[0]["id"], "(no such file)")], max_tokens=1)
        nb.pop("tool_choice", None)
        nb.pop("parallel_tool_calls", None)
        try:
            r2 = post(url, "/v1/chat/completions", nb)
            o["next_prompt"] = r2["usage"]["prompt_tokens"]
            o["next_cached"] = r2["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
        except Exception as ex:
            o["next_error"] = repr(ex)[:200]
    return o

def multi(url, n_sample, threads=4):
    # 4 threads on the server's 8 slots: each conversation is still cached when its next turn comes
    P = multi_prompts()
    res = {}
    for cname, choice, parallel, follow in MULTI_CONDS:
        for mode, greedy, n in (("greedy", True, 1), ("sampled", False, n_sample)):
            if n <= 0: continue
            jobs = [(pid, i) for pid in P for i in range(n)]
            before = cache_counters(url)
            t1 = time.time()
            with ThreadPoolExecutor(threads) as ex:
                outs = list(ex.map(lambda j: multi_one(url, j[0], P[j[0]], choice, parallel, greedy, follow), jobs))
            after = cache_counters(url)
            d = {"replies": outs, "seconds": round(time.time() - t1, 1)}
            if before and after: d["divergences"], d["divergence_tokens_lost"] = after[0] - before[0], after[1] - before[1]
            res[f"{cname}-{mode}"] = d
            print(f"several calls {cname}-{mode}: {multi_line(d)}", flush=True)
    return res

def multi_line(d):
    xs = [o for o in d["replies"] if "error" not in o]
    hist = {}
    for o in xs: hist[o["n_calls"]] = hist.get(o["n_calls"], 0) + 1
    s = f"n {len(d['replies'])}: calls per reply " + ", ".join(f"{k}: {v}" for k, v in sorted(hist.items()))
    s += f"; several {sum(1 for o in xs if o['n_calls'] > 1)}, errors {len(d['replies']) - len(xs)}, as text {sum(1 for o in xs if o['text_call'])}"
    fs = [o for o in xs if "next_prompt" in o]
    if fs:
        s += f"; next turn after one call: {len(fs)}, cached {sum(o['next_cached'] for o in fs)} of {sum(o['next_prompt'] for o in fs)} prompt tokens"
        s += f" (full prompt + reply cached on {sum(1 for o in fs if o['next_cached'] >= o['prompt'] + o['completion'] - 1)})"
    if "divergences" in d: s += f"; engine divergences {d['divergences']}, tokens lost {d['divergence_tokens_lost']}"
    return s

# ---- the run -------------------------------------------------------------------------------------------------------

def measure(url, out, n_sample, only=None, threads=8, skip_first=False):
    P = all_prompts()
    ids = [k for k in P if not only or k in only]
    res = {"first": {}, "replies": {}, "n_sample": n_sample}
    t0 = time.time()
    if not skip_first:
        with ThreadPoolExecutor(threads) as ex:
            for pid, f in zip(ids, ex.map(lambda k: first_token(url, P[k]), ids)):
                res["first"][pid] = f
        print(f"first tokens: {len(ids)} prompts in {time.time() - t0:.0f} s", flush=True)
        for pid in ids:
            f = res["first"][pid]
            if (f.get("p_call") is not None and f["p_call"] < 0.5) or (f.get("p_name") is not None and f["p_name"] < 0.9):
                print(f"  {pid} P(call) {fmt(f.get('p_call'))}  P(name|call) {fmt(f.get('p_name'))}  top1 {f.get('top1')!r}  after call {f.get('top2')[:2]}  {P[pid][0]}", flush=True)
    # replies: (condition, thinking, greedy, tool_choice, n, max_tokens)
    conds = [("auto-greedy", False, True, "auto", 1, 256), ("required-greedy", False, True, "required", 1, 256),
             ("named-greedy", False, True, "named", 1, 256),
             ("auto-sampled", False, False, "auto", n_sample, 256), ("required-sampled", False, False, "required", n_sample, 256),
             ("named-sampled", False, False, "named", max(1, n_sample // 2), 256)]
    for cname, think, greedy, choice, n, mt in conds:
        if n <= 0: continue
        t1 = time.time()
        jobs = [(pid, i) for pid in ids for i in range(n)]
        with ThreadPoolExecutor(threads) as ex:
            outs = list(ex.map(lambda j: reply(url, P[j[0]], think, greedy, choice, mt), jobs))
        d = res["replies"].setdefault(cname, {})
        for (pid, i), o in zip(jobs, outs):
            d.setdefault(pid, []).append(o)
        print(f"{cname}: {len(jobs)} replies in {time.time() - t1:.0f} s  " + summary_line(d), flush=True)
    # thinking on (the effort the server defaults to, high): a control on the named read prompts
    tids = [k for k in ("p01", "p09", "p14", "h04", "h07") if k in ids]
    if tids and n_sample > 0:
        t1 = time.time()
        jobs = [(pid, i) for pid in tids for i in range(max(2, n_sample))]
        with ThreadPoolExecutor(threads) as ex:
            outs = list(ex.map(lambda j: reply(url, P[j[0]], True, False, "auto", 3072), jobs))
        d = res["replies"].setdefault("think-auto-sampled", {})
        for (pid, i), o in zip(jobs, outs):
            d.setdefault(pid, []).append(o)
        print(f"think-auto-sampled: {len(jobs)} replies in {time.time() - t1:.0f} s  " + summary_line(d), flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    if out: Path(out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res

def fmt(x):
    return "  n/a " if x is None else f"{x * 100:6.2f} %"

def summary_line(d):
    xs = [o for v in d.values() for o in v]
    n = len(xs)
    k = lambda f: sum(1 for o in xs if f(o))
    return (f"n {n}: call {k(lambda o: o['kind'] == 'call')}, readable {k(lambda o: o.get('readable'))}, "
            f"fitting {k(lambda o: o.get('readable') and o.get('fit'))}, name not in tools {k(lambda o: o['kind'] == 'call' and not o.get('in_tools'))}, "
            f"bad JSON {k(lambda o: o['kind'] == 'call' and not o.get('json_ok'))}, call as text {k(lambda o: o['kind'] == 'text-call')}, "
            f"no call {k(lambda o: o['kind'] == 'none')}, cut {k(lambda o: o['kind'] == 'cut')}, errors {k(lambda o: o['kind'] == 'error')}; "
            f"with thinking {k(lambda o: o.get('reasoning', 0) > 0)}, text before the call {k(lambda o: o['kind'] == 'call' and o.get('content'))}")

def report(path):
    r = json.loads(Path(path).read_text(encoding="utf-8"))
    P = all_prompts()
    for cname, d in r.get("multi", {}).items():
        print(f"several calls {cname}: {multi_line(d)}")
    f = r.get("first", {})
    if f:
        for label, sel in (("named 30", lambda k: not k.startswith("g")), ("grid 96", lambda k: k.startswith("g")), ("all", lambda k: True)):
            pc = [v["p_call"] for k, v in f.items() if sel(k) and v.get("p_call") is not None]
            pn = [v["p_name"] for k, v in f.items() if sel(k) and v.get("p_name") is not None]
            noent = sum(1 for k, v in f.items() if sel(k) and v.get("p_call") is None)
            if pc:
                print(f"{label}: P([TOOL_CALLS] first) mean {sum(pc)/len(pc)*100:.1f} % min {min(pc)*100:.1f} % max {max(pc)*100:.1f} % (n {len(pc)})")
            print(f"{label}: greedy first id [THINK]/[/THINK]/</s> (no logprobs entry) on {noent} of {noent + len(pc)}")
            if pn:
                print(f"{label}: P(name start | prompt + [TOOL_CALLS]) mean {sum(pn)/len(pn)*100:.2f} % min {min(pn)*100:.1f} %, "
                      f"below 90 %: {sum(1 for x in pn if x < 0.9)}, below 99 %: {sum(1 for x in pn if x < 0.99)} (n {len(pn)})")
        th = [v.get("p_think", 0) for v in f.values() if v.get("p_call") is not None]
        if th: print(f"P([THINK] first) with thinking off where the first id had an entry: mean {sum(th)/len(th)*100:.2f} % max {max(th)*100:.2f} %")
        low = sorted(((v["p_name"], k, v.get("top2")) for k, v in f.items() if v.get("p_name") is not None and v["p_name"] < 0.9))
        for q, k, t in low: print(f"    {k} P(name start) {q*100:.1f} %  after [TOOL_CALLS]: {t[:3]}  {P[k][0] if k in P else ''}")
    for cname, d in r.get("replies", {}).items():
        print(f"{cname}: {summary_line(d)}")
        bad = [(pid, o) for pid, v in d.items() for o in v if o["kind"] in ("text-call", "error") or (o["kind"] == "call" and not o.get("readable"))]
        for pid, o in bad[:12]:
            print(f"    {pid}: {o['kind']} name {o.get('name')!r} args {o.get('args', '')[:80]!r} content {o.get('content', '')[:80]!r} {o.get('error', '')}")
        unfit = [(pid, o.get("name")) for pid, v in d.items() for o in v if o.get("readable") and not o.get("fit")]
        if unfit:
            by = {}
            for pid, nm in unfit: by.setdefault(nm, []).append(pid)
            print("    readable, other tool: " + "; ".join(f"{nm} x{len(v)} ({','.join(sorted(set(v))[:6])})" for nm, v in by.items()))
        nocall = sorted({pid for pid, v in d.items() for o in v if o["kind"] in ("none", "cut")})
        if nocall: print(f"    no call on {len(nocall)} prompts: {','.join(nocall[:30])}")

def run(exe, out, n_sample, port, only, best, threads, extra, n_multi=0, multi_only=False):
    args = [exe, "--models", MODELS, "--port", str(port), "--host", "127.0.0.1"] + (BEST if best else ["--slots", "8"]) + extra
    print("starting " + " ".join(args[1:]), flush=True)
    t0 = time.time()
    log = open(str(out) + ".log", "w", encoding="utf-8")
    proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}"
    try:
        while True:
            if proc.poll() is not None: raise SystemExit(f"server ended with {proc.returncode} (log {out}.log)")
            if time.time() - t0 > 180: raise SystemExit("server did not answer in 180 s")
            try:
                urllib.request.urlopen(url + "/health", timeout=2).read()
                break
            except Exception:
                time.sleep(0.5)
        print(f"up after {time.time() - t0:.1f} s", flush=True)
        res = {} if multi_only else measure(url, None, n_sample, only, threads)
        if n_multi > 0 or multi_only: res["multi"] = multi(url, n_multi)
        res["args"] = args[1:]
        Path(out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    finally:
        proc.terminate()
        try: proc.wait(30)
        except subprocess.TimeoutExpired: proc.kill(); proc.wait()
        log.close()
    print(f"done in {time.time() - t0:.1f} s", flush=True)
    report(out)

def main():
    ap = argparse.ArgumentParser(description="Tool-call gate for Mistral 5 Nano (master's lever 46 prompts).")
    ap.add_argument("cmd", choices=["run", "measure", "report"])
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--url", default="http://127.0.0.1:8085")
    ap.add_argument("--out", default="")
    ap.add_argument("--sample", type=int, default=3)
    ap.add_argument("--only", default="")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--exe", default=str(ROOT / "build" / "tools" / "bin" / "nibbler.exe"))
    ap.add_argument("--port", type=int, default=8147)
    ap.add_argument("--no-best", action="store_true")
    ap.add_argument("--extra", default="", help="more server arguments, space separated")
    ap.add_argument("--multi", type=int, default=0, help="the several-calls prompts too, with N sampled replies each")
    ap.add_argument("--multi-only", action="store_true", help="only the several-calls prompts")
    a = ap.parse_args()
    only = [x for x in a.only.split(",") if x] or None
    if a.cmd == "run": run(a.exe, a.out, a.sample, a.port, only, not a.no_best, a.threads, a.extra.split(), a.multi, a.multi_only)
    elif a.cmd == "measure":
        res = {} if a.multi_only else measure(a.url, None, a.sample, only, a.threads)
        if a.multi > 0 or a.multi_only: res["multi"] = multi(a.url, a.multi)
        if a.out:
            Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
            report(a.out)
    elif a.cmd == "report": report(a.rest[0])

if __name__ == "__main__":
    main()
