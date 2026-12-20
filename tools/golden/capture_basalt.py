"""Captures reference outputs ("goldens") from a Basalt server that runs Qwen4-35B-A3B: token ids, greedy
continuations with log-probabilities, the scores of fixed texts and coding-agent chat completions, one JSON file per
request under tests/golden/basalt. With --check it sends the stored requests again and compares the answers. With
--verify it checks the stored files against themselves and against the tokenizer's rule, without the server.

usage: python -I tools/golden/capture_basalt.py [--only server,tokenize,greedy,score,copy,agent] [--check | --verify]
       (--help lists the rest: --base, --out, --docs, --vocab, --case, --tolerance, --report, --salt, --derive)

Standard library only; --verify also takes the regex module, where there is one, for its own tokenizer. The server
gets one request at a time. What each file holds and how exact its values are for another implementation of the model:
tests/golden/basalt/README.md.
"""
import argparse
import ast
import base64
import copy
import hashlib
import http.client
import json
import os
import re
import sys
import time
import urllib.parse

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SECTIONS = ("server", "tokenize", "greedy", "score", "copy", "agent")
FOLDERS = (("raw", "greedy"), ("chat", "greedy"), ("score", "score"), ("copy", "copy"), ("agent", "agent"))
LIMIT_S = 60            # no request may take longer; the max_tokens below are chosen to stay far under it
TOP = 20                # the most alternatives the server gives per token
NEW_TOKENS = 96         # per greedy continuation
SAFE_MARGIN = 1.0       # in log-probability: a step whose best token leads the second-best by this much is "safe"
MAX_FILE_BYTES = 5_000_000   # --verify: no golden file may be larger
SALT = ""               # --salt: in front of every prompt, so a trial run leaves the server's caches cold for the real one
CASE = ""               # --case: capture only the greedy, score and copy cases whose name holds this text


# ---------------------------------------------------------------------------------------------------------------------
# The server

class Server:
    """One HTTP request at a time to the server, plus its tokenizer endpoints with a cache (segments repeat a lot)."""

    def __init__(self, base):
        u = urllib.parse.urlsplit(base)
        self.host, self.port = u.hostname, u.port or 80
        self.calls, self.seconds = 0, 0.0
        self._tokens = {}

    def call(self, method, path, body=None, stream=False):
        """Sends one request. Returns status, http_version, headers, seconds, sha256 of the body bytes, and the body
        as `text` or, for a stream, as `lines` exactly as received (line ends included)."""
        data = None if body is None else json.dumps(body).encode("ascii")
        headers = {"Accept": "text/event-stream" if stream else "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        conn = http.client.HTTPConnection(self.host, self.port, timeout=LIMIT_S)
        start = time.monotonic()
        try:
            conn.request(method, path, body=data, headers=headers)
            r = conn.getresponse()
            out = {"status": r.status, "http_version": "HTTP/%d.%d" % divmod(r.version, 10),
                   "headers": [[k, v] for k, v in r.getheaders()]}
            if stream and r.status == 200:
                lines = []
                while True:
                    line = r.readline()
                    if not line:
                        break
                    lines.append(line)
                    if time.monotonic() - start > LIMIT_S:      # the socket timeout only limits one read
                        raise TimeoutError("%s: stream longer than %d s" % (path, LIMIT_S))
                raw = b"".join(lines)
                out["lines"] = [x.decode("utf-8") for x in lines]
            else:
                raw = r.read()
                out["text"] = raw.decode("utf-8")
            out["sha256"] = hashlib.sha256(raw).hexdigest()
        finally:
            conn.close()
        out["seconds"] = round(time.monotonic() - start, 3)
        self.calls += 1
        self.seconds += out["seconds"]
        return out

    def json(self, method, path, body=None):
        """The parsed body of a request that must succeed."""
        r = self.call(method, path, body)
        if r["status"] != 200:
            raise RuntimeError("%s %s: HTTP %d: %s" % (method, path, r["status"], r["text"][:300]))
        return json.loads(r["text"])

    def tokens(self, text, special):
        """Token ids of `text`; `special` False reads control-token text as ordinary text (how the chat format reads
        what a client or the model wrote)."""
        key = (text, special)
        if key not in self._tokens:
            self._tokens[key] = self.json("POST", "/tokenize", {"content": text, "parse_special": special})["tokens"]
        return self._tokens[key]

    def text_of(self, ids):
        return self.json("POST", "/detokenize", {"tokens": ids})["content"]

    def activity(self):
        """(requests running now, requests counted so far): other clients may use the server while we capture."""
        s = self.json("GET", "/v1/status")
        return s["concurrency"]["running"], s["activity"]["requests"]

    def record(self, path, prompt_tokens):
        """The server's own line about the request that just ended (prompt tokens read and reused, drafts), or None.
        The list has the newest first and names no completion id, so path and prompt size pick the line."""
        for rec in self.json("GET", "/metrics").get("requests") or []:
            if rec.get("path") == path and rec.get("prompt_tokens") == prompt_tokens:
                return {k: rec.get(k) for k in ("finish", "prompt_tokens", "reused", "output_tokens", "drafts_offered",
                                                "drafts_accepted")}
        return None


# ---------------------------------------------------------------------------------------------------------------------
# Token ids from what the server reports

class Vocab:
    """Token bytes to token id. The server reports each generated token as text and bytes, never as an id; the bytes
    of a base token name it uniquely in the checkpoint's tiktoken.model (lines of `base64 id`), and a control token
    is reported as its literal text, which the server's own /detokenize gives for every id above the base tokens.
    Without a server (--verify, --derive) the control tokens are the ones a capture stored in server.json."""

    def __init__(self, path, server=None, special=None):
        self.by_bytes = {}
        self.duplicates = 0
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            for line in f:
                digest.update(line)
                if line.strip():
                    b64, rank = line.split()
                    raw = base64.b64decode(b64)
                    if raw in self.by_bytes:
                        self.duplicates += 1
                    else:
                        self.by_bytes[raw] = int(rank)
        self.sha256 = digest.hexdigest()
        self.base = max(self.by_bytes.values()) + 1
        self.special = {}                    # id -> literal
        if special is not None:
            self.special = {int(i): text for i, text in special.items()}
        i = self.base
        while server is not None and i < self.base + 4096:   # ends at the first id the server refuses
            r = server.call("POST", "/detokenize", {"tokens": [i]})
            if r["status"] != 200:
                break
            self.special[i] = json.loads(r["text"])["content"]
            i += 1
        self.size = self.base + len(self.special)
        if sorted(self.special) != list(range(self.base, self.size)):
            raise RuntimeError("the control tokens do not follow the base tokens without a gap")
        self.by_id = None                    # id -> bytes, made when text_of is first asked
        self.special_by_bytes = {}
        for i, text in self.special.items():
            raw = text.encode("utf-8")
            if raw in self.by_bytes or raw in self.special_by_bytes:
                raise RuntimeError("control token %d is not named uniquely by its text %r" % (i, text))
            self.special_by_bytes[raw] = i

    def id_of_bytes(self, raw):
        """The id of the token that is exactly these bytes, or None: a control token by its text, else a base token."""
        i = self.special_by_bytes.get(raw)
        return self.by_bytes.get(raw) if i is None else i

    def id_of(self, entry):
        """The id of a log-probability entry ({token, bytes, ...})."""
        raw = entry_bytes(entry)
        i = self.id_of_bytes(raw)
        if i is None:
            raise RuntimeError("no token id for %r (bytes %r)" % (entry.get("token"), raw))
        return i

    def text_of(self, ids):
        """The text of token ids from the vocabulary alone: what the server's /detokenize answers."""
        if self.by_id is None:
            self.by_id = {i: raw for raw, i in self.by_bytes.items()}
            self.by_id.update({i: text.encode("utf-8") for i, text in self.special.items()})
        return b"".join(self.by_id[i] for i in ids).decode("utf-8", "replace")

    def id_of_literal(self, text):
        return self.special_by_bytes[text.encode("utf-8")]


def entry_bytes(entry):
    return bytes(entry["bytes"]) if entry.get("bytes") is not None else entry["token"].encode("utf-8")


def steps_of(entries, vocab):
    """Log-probability entries as rows of numbers: ids, logprobs, the alternatives' ids and logprobs, and per step the
    margin (best minus second-best log-probability) and the rank of the token taken among the alternatives."""
    out = {"token_ids": [], "logprobs": [], "margins": [], "ranks": [], "top_ids": [], "top_logprobs": []}
    for e in entries:
        alts = e.get("top_logprobs") or []
        ids = [vocab.id_of(a) for a in alts]
        own = vocab.id_of(e)
        out["token_ids"].append(own)
        out["logprobs"].append(e["logprob"])
        out["margins"].append(round(alts[0]["logprob"] - alts[1]["logprob"], 6) if len(alts) > 1 else None)
        out["ranks"].append(ids.index(own) if own in ids else None)
        out["top_ids"].append(ids)
        out["top_logprobs"].append([a["logprob"] for a in alts])
    return out


def first_below(margins, limit):
    """Index of the first step whose margin is under `limit`: from there on a greedy run of another implementation
    may leave this one's path."""
    for i, m in enumerate(margins):
        if m is not None and m < limit:
            return i
    return None


def safe_steps(margins, top_ids, token_ids, free_running):
    """Where another implementation of the model has to agree with this one: `positions` are the steps (indexes into
    the written tokens) whose most likely token leads the second by SAFE_MARGIN or more, and `expected_ids` is that
    token at each of them. It is the written token, except where a grammar held the reply to another one (score/);
    `expected_is_written` says which. `not_safe`: the steps with a smaller margin. `unknown`: the steps the server
    gives no log-probability for (the closing </think>, the end token). `greedy_prefix`, only for a reply the model
    wrote freely: how many of its first tokens a greedy run of another implementation has to write the same, which
    is the number of steps before the first one that is not safe."""
    positions = [i for i, m in enumerate(margins) if m is not None and m >= SAFE_MARGIN]
    out = {"margin": SAFE_MARGIN, "count": len(positions),
           "steps_with_logprob": sum(1 for m in margins if m is not None),
           "positions": positions, "expected_ids": [top_ids[i][0] for i in positions],
           "expected_is_written": all(top_ids[i][0] == token_ids[i] for i in positions),
           "not_safe": [i for i, m in enumerate(margins) if m is not None and m < SAFE_MARGIN],
           "unknown": [i for i, m in enumerate(margins) if m is None]}
    if free_running:
        written = set(i for i in positions if top_ids[i][0] == token_ids[i])
        prefix = 0
        while prefix in written:
            prefix += 1
        out["greedy_prefix"] = prefix
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Qwen4's chat format, written here on its own so that the prompt's token ids can be derived (the server reports only
# their number). The fixed strings are the format the model was trained with (encoding_qwen4.py of the checkpoint).

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
TOOLS_HEAD = ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
              "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
TOOLS_TAIL = "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
TOOL_EXAMPLE = "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n"


def render_chat(messages, tools, effort):
    """The prompt of a chat request as a list of [special, text] segments. Each segment is tokenized on its own, so
    no token spans two of them; in a segment with special False (text from the client or the model) the characters of
    a control token are ordinary text. Covers what this script sends: text content, one system prompt, function tools,
    tool calls with JSON arguments, tool results."""
    segments = []

    def special(text):
        if text:
            segments.append([True, text])

    def data(text):
        if text:
            segments.append([False, text])

    turns = [{"role": "system", "content": "Reasoning effort is set to %s." % effort}] + list(messages)
    for at, m in enumerate(turns):
        role = m["role"]
        if role == "system":
            special(IM_START + "system\n")
            data(m["content"])
            if at == 0 and tools:           # the tools go into the first system turn, after the effort line
                special("\n\n")
                special(TOOLS_HEAD)
                for tool in tools:
                    data(json.dumps(tool, ensure_ascii=False))
                    special("\n")
                special(TOOLS_TAIL)
                special("<tool_call>\n")
                data(TOOL_EXAMPLE)
                special("</tool_call>")
            special(IM_END + "\n")
        elif role == "user":
            special(IM_START + "user\n")
            data(m["content"])
            special(IM_END + "\n")
        elif role == "tool":
            special(IM_START + "tool\n")
            data(m["content"])
            special("\n" + IM_END + "\n")
        elif role == "assistant":           # an earlier reply: always one think block, empty or not
            special(IM_START + "assistant\n")
            special("<think>")
            data((m.get("reasoning_content") or "").strip())
            special("</think>")
            data((m.get("content") or "").strip())
            for call in m.get("tool_calls") or []:
                fn = call["function"]
                body = "<function=%s>\n" % fn["name"]
                for key, value in json.loads(fn.get("arguments") or "{}").items():
                    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
                    body += "<parameter=%s>\n%s\n</parameter>\n" % (key, text)
                special("<tool_call>\n")
                data(body + "</function>\n")
                special("</tool_call>")
            special(IM_END)
            special("\n")
        else:
            raise ValueError("role %r" % role)
    special(IM_START + "assistant\n")
    special("<think>")
    if effort == "off":
        special("</think>")
    return segments


def prompt_of(server, segments):
    """Segments with their token ids, and all ids in a row."""
    rows, ids = [], []
    for is_special, text in segments:
        t = server.tokens(text, is_special)
        rows.append({"special": is_special, "text": text, "token_ids": t})
        ids.extend(t)
    return rows, ids


def chat_prompt(server, body):
    """The derived prompt of a chat request body: text, segments, token ids, and whether the server's own
    /apply-template writes the same text (it would not if the server reordered the tools, see the README)."""
    effort = body.get("reasoning_effort", "high")
    segments = render_chat(body["messages"], body.get("tools"), effort)
    text = "".join(s[1] for s in segments)
    ask = {"messages": body["messages"], "reasoning_effort": effort}
    if body.get("tools"):
        ask["tools"] = body["tools"]
    rows, ids = prompt_of(server, segments)
    return {"text": text, "same_text_from_apply_template": server.json("POST", "/apply-template", ask)["prompt"] == text,
            "token_count": len(ids), "token_ids": ids, "segments": rows}


# ---------------------------------------------------------------------------------------------------------------------
# Files

def dump(value, width=260):
    """JSON text of `value`: ASCII only, big objects and lists over several lines, small ones and rows of numbers
    packed, so that a file can be read and compared line by line and still stays small."""
    def flat(v):
        return json.dumps(v, ensure_ascii=True, allow_nan=False)

    def put(v, indent, out):
        text = flat(v)
        if not isinstance(v, (dict, list)) or not v or len(indent) + len(text) <= width:
            out.append(text)
            return
        pad = indent + " "
        if isinstance(v, dict):
            out.append("{\n")
            for n, (k, x) in enumerate(v.items()):
                out.append(pad + flat(k) + ": ")
                put(x, pad, out)
                out.append(",\n" if n + 1 < len(v) else "\n")
            out.append(indent + "}")
        elif all(not isinstance(x, (dict, list)) for x in v):
            out.append("[\n")
            line = pad
            for n, x in enumerate(v):
                item = flat(x) + ("," if n + 1 < len(v) else "")
                if line != pad and len(line) + len(item) > width:
                    out.append(line.rstrip() + "\n")
                    line = pad
                line += item + " "
            out.append(line.rstrip() + "\n" + indent + "]")
        else:
            out.append("[\n")
            for n, x in enumerate(v):
                out.append(pad)
                put(x, pad, out)
                out.append(",\n" if n + 1 < len(v) else "\n")
            out.append(indent + "]")

    out = []
    put(value, "", out)
    return "".join(out) + "\n"


def private_words():
    """Names that must never reach a golden file: this user's and this computer's. Read from the environment so that
    none is written here."""
    words = {os.path.basename(os.path.expanduser("~")), os.environ.get("USERNAME", ""), os.environ.get("USER", ""),
             os.environ.get("COMPUTERNAME", ""), os.environ.get("USERDOMAIN", "")}
    return sorted(w for w in words if len(w) >= 4)


def write(out_dir, name, value):
    text = dump(value)
    low = text.lower()
    for word in private_words():
        if word.lower() in low:
            raise RuntimeError("%s would hold a private name (%d characters long) at offset %d: not written"
                               % (name, len(word), low.index(word.lower())))
    path = os.path.join(out_dir, *name.split("/"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write(text)
    print("  wrote %-44s %9d bytes" % (name, len(text)))


def body_of(response):
    return json.loads(response["text"])


def stored(response, keep_text=False):
    """A response as the files hold it: the parsed body (key order as sent), for a stream the raw lines."""
    out = {k: response[k] for k in ("status", "http_version", "headers", "seconds", "sha256")}
    if "lines" in response:
        out["lines"] = response["lines"]
    else:
        if keep_text:
            out["text"] = response["text"]
        out["body"] = body_of(response)
    return out


def send(server, path, body, stream=False, keep_text=False):
    """One generation request with what the server did around it."""
    running, before = server.activity()
    response = server.call("POST", path, body, stream=stream)
    if response["status"] != 200:
        raise RuntimeError("POST %s: HTTP %d: %s" % (path, response["status"], response.get("text", "")[:300]))
    after = server.activity()[1]
    kept = stored(response, keep_text)
    if stream:
        usage = stream_message(stream_events(response["lines"]))["usage"] or {}
    else:
        usage = kept["body"].get("usage") or {}
    side = {"other_requests_running_at_start": running, "other_requests_meanwhile": after - before - 1,
            "request_record": server.record(path, usage.get("prompt_tokens"))}
    return {"method": "POST", "path": path, "body": body}, kept, side


# ---------------------------------------------------------------------------------------------------------------------
# Streams

def stream_events(lines):
    """The data of a stream's `data:` lines: parsed JSON, or the text "[DONE]"."""
    events = []
    for line in lines:
        text = line.rstrip("\r\n")
        if text.startswith("data: "):
            events.append(text[6:] if text[6:] == "[DONE]" else json.loads(text[6:]))
    return events


def stream_message(events):
    """What a client puts together from a chat completion stream."""
    message = {"role": None, "reasoning_content": "", "content": "", "tool_calls": []}
    finish, usage = None, None
    for e in events:
        if e == "[DONE]":
            continue
        usage = e.get("usage") or usage
        for choice in e.get("choices") or []:
            delta = choice.get("delta") or {}
            message["role"] = delta.get("role") or message["role"]
            message["reasoning_content"] += delta.get("reasoning_content") or ""
            message["content"] += delta.get("content") or ""
            for part in delta.get("tool_calls") or []:
                while len(message["tool_calls"]) <= part.get("index", 0):
                    message["tool_calls"].append({"id": None, "type": None, "function": {"name": "", "arguments": ""}})
                call = message["tool_calls"][part.get("index", 0)]
                call["id"] = part.get("id") or call["id"]
                call["type"] = part.get("type") or call["type"]
                call["function"]["name"] += (part.get("function") or {}).get("name") or ""
                call["function"]["arguments"] += (part.get("function") or {}).get("arguments") or ""
            finish = choice.get("finish_reason") or finish
    return {"message": message, "finish_reason": finish, "usage": usage}


def stream_logprobs(events):
    """The log-probability entries of a chat completion stream, put together in the shape a plain answer has them."""
    content, reasoning, calls = [], [], {}
    for e in events:
        if e == "[DONE]":
            continue
        for choice in e.get("choices") or []:
            part = choice.get("logprobs") or {}
            content += part.get("content") or []
            reasoning += part.get("reasoning_content") or []
            for call in part.get("tool_calls") or []:
                calls.setdefault(call.get("index", 0), []).extend(call.get("content") or [])
    return {"content": content, "reasoning_content": reasoning,
            "tool_calls": [{"index": i, "content": calls[i]} for i in sorted(calls)]}


def raw_stream(lines):
    """What a streamed raw completion holds: its text pieces in the order sent, the finish reason and the usage."""
    pieces, finish, usage = [], None, None
    for e in stream_events(lines):
        if e == "[DONE]":
            continue
        usage = e.get("usage") or usage
        for choice in e.get("choices") or []:
            if choice.get("text"):
                pieces.append(choice["text"])
            finish = choice.get("finish_reason") or finish
    return {"pieces": pieces, "finish_reason": finish, "usage": usage}


# ---------------------------------------------------------------------------------------------------------------------
# What a completion wrote, as token ids

def raw_output(vocab, answer, lines, text_ids):
    """What a raw completion wrote. The plain answer gives the text only. The streamed answer of the same request
    (`lines`) comes as one chunk per generated token, because the server sends each token's text as soon as it has
    it: so the pieces are the token cuts the model made, and each piece names its token by its bytes. A character
    whose bytes are split over two tokens is held back until it is whole, so those two tokens would show as pieces
    that are no tokens; then token_ids is null. `text_ids`: the reply text tokenized again, to compare with."""
    choice, usage = answer["choices"][0], answer["usage"]
    got = raw_stream(lines)
    ids = [vocab.id_of_bytes(piece.encode("utf-8")) for piece in got["pieces"]]
    if None in ids:
        ids = None
    return {"finish_reason": choice["finish_reason"], "text": choice["text"],
            "note": "token_ids: the tokens as the model wrote them, named by the pieces of the streamed answer "
                    "(stream.response.lines, one chunk per token). The token that ends a reply is not among them: "
                    "this endpoint neither reports nor counts it. token_ids_of_text: the text tokenized again, to "
                    "compare with. There are no log-probabilities on this endpoint.",
            "token_ids": ids,
            "count_matches_usage": ids is not None and len(ids) == usage["completion_tokens"],
            "stream_gives_the_same_reply": "".join(got["pieces"]) == choice["text"]
                                           and got["finish_reason"] == choice["finish_reason"]
                                           and (got["usage"] or {}) == usage,
            "token_ids_of_text": text_ids,
            "same_as_the_text_tokenized": ids == text_ids,
            "length_matches_usage": len(text_ids) == usage["completion_tokens"]}


def raw_safe(prompt_ids, ids, chat):
    """The safe list of a raw completion. Without log-probabilities nothing says which of its tokens are safe, unless
    the same prompt went through the chat endpoint (`chat`: that file) and gave the same tokens: then its list holds
    here too, cut to the tokens this endpoint reports (it leaves out the end token)."""
    if chat and ids is not None and chat["prompt"]["token_ids"] == prompt_ids \
            and chat["output"]["token_ids"][:len(ids)] == ids:
        out = chat["output"]
        safe = safe_steps(out["margins"][:len(ids)], out["top_ids"][:len(ids)], ids, True)
        safe["from"] = ("chat/%s.json: the same prompt ids and the same written tokens through the chat endpoint, "
                        "which gives log-probabilities" % chat["name"])
        return safe
    return {"margin": SAFE_MARGIN, "positions": None,
            "why": "no log-probabilities on /v1/completions: no margin is known, so no token of this reply is marked "
                   "safe"}


def chat_output(server, body, vocab, thinking, problems, name, free_running=True):
    """The generated tokens of a chat completion with logprobs, in the order written. The server gives no entry for
    two tokens: the </think> that closes the thinking and the token that ends the reply; they are put in with a null
    log-probability, the end token as <|im_end|> (the server does not say which of its two end tokens it was).
    `server` None: the text of the ids comes from the vocabulary instead of /detokenize. `free_running` False: a
    grammar chose among the tokens, so the written token need not be the most likely one."""
    choice = body["choices"][0]
    lp = choice.get("logprobs") or {}
    parts = [("reasoning", lp.get("reasoning_content") or []), ("content", lp.get("content") or [])]
    for call in lp.get("tool_calls") or []:
        parts.append(("tool_call", call.get("content") or []))
    out = {"finish_reason": choice["finish_reason"], "layout": [], "token_ids": [], "logprobs": [], "margins": [],
           "ranks": [], "top_ids": [], "top_logprobs": []}
    rows = ("token_ids", "logprobs", "margins", "ranks", "top_ids", "top_logprobs")
    spelled = b""

    def add(part, steps):
        if steps["token_ids"]:
            out["layout"].append([part, len(steps["token_ids"])])
            for key in rows:
                out[key].extend(steps[key])

    def silent(part, literal):
        nonlocal spelled
        spelled += literal.encode("utf-8")
        add(part, {"token_ids": [vocab.id_of_literal(literal)], "logprobs": [None], "margins": [None], "ranks": [None],
                   "top_ids": [[]], "top_logprobs": [[]]})

    done = choice["finish_reason"] in ("stop", "tool_calls")
    answered = done or any(entries for part, entries in parts[1:])
    for part, entries in parts:
        add(part, steps_of(entries, vocab))
        spelled += b"".join(entry_bytes(e) for e in entries)
        if part == "reasoning" and thinking and answered:
            silent("think_close", "</think>")
    if done:
        silent("end", IM_END)
    out["count_matches_usage"] = len(out["token_ids"]) == (body.get("usage") or {}).get("completion_tokens")
    known = [m for m in out["margins"] if m is not None]
    out["smallest_margin"] = min(known) if known else None
    out["first_step_with_margin_below"] = {str(x): first_below(out["margins"], x) for x in (0.1, 0.5, 1.0, 2.0)}
    out["safe"] = safe_steps(out["margins"], out["top_ids"], out["token_ids"], free_running)
    if free_running and not out["safe"]["expected_is_written"]:
        problems.append("%s: a written token is not the most likely one although nothing but the model chose it" % name)
    # the derived ids must spell what the server reported
    out["text"] = (server or vocab).text_of(out["token_ids"]) if out["token_ids"] else ""
    out["ids_spell_the_reply"] = out["text"] == spelled.decode("utf-8", "replace")
    if not out["count_matches_usage"] or not out["ids_spell_the_reply"]:
        problems.append("%s: the derived output ids are not what the server counted or wrote" % name)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Section: server facts

def server_facts(server, vocab):
    """What the server says about itself, cut down to what matters for reproducing the files. Paths, hardware and
    memory figures are left out: nothing about the computer belongs in test data."""
    health = server.json("GET", "/health")
    props = server.json("GET", "/props")
    status = server.json("GET", "/v1/status")
    engine = server.json("GET", "/metrics")["engine"]
    keep_engine = ("engine", "version", "commit", "model", "quant", "kv", "kv_resident", "context", "max_context",
                   "batch_slots", "continuous", "spec", "mtp_max", "lookup", "eos_ids", "text_prompt", "logit_bias",
                   "cvec", "slot_cache", "conversation_cache_slots", "conversation_cache_min_tokens", "expert_slots",
                   "expert_total", "spill")
    path = props.get("model_path") or ""
    return {
        "about": "Facts the Basalt server reports about itself (GET /health, /props, /v1/status, /metrics, "
                 "/api/extra/version), reduced to what matters for reproducing the files in this folder, and the "
                 "control tokens as POST /detokenize spells them.",
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "health": {k: health.get(k) for k in ("status", "service", "model", "max_context", "images", "api_key", "loaded")},
        "props": {"build_info": props.get("build_info"), "basalt": props.get("basalt"),
                  "model_alias": props.get("model_alias"), "model_file": path.replace("\\", "/").split("/")[-1],
                  "chat_template": props.get("chat_template"), "chat_template_caps": props.get("chat_template_caps"),
                  "default_generation_settings": props.get("default_generation_settings"),
                  "total_slots": props.get("total_slots"), "modalities": props.get("modalities")},
        "status": {"engine": status.get("engine"), "structured_output": status.get("structured_output"),
                   "context": {k: (status.get("context") or {}).get(k) for k in ("native", "max_positions")},
                   "dialects": status.get("dialects"),
                   "slots_serving": (status.get("concurrency") or {}).get("serving")},
        "engine": {k: engine.get(k) for k in keep_engine},
        "kobold_version": server.json("GET", "/api/extra/version"),
        "vocabulary": {"base_tokens": vocab.base, "control_tokens": len(vocab.special), "size": vocab.size,
                       "tiktoken_model_sha256": vocab.sha256, "duplicate_byte_strings": vocab.duplicates},
        "control_tokens": {str(i): text for i, text in sorted(vocab.special.items())},
    }


# ---------------------------------------------------------------------------------------------------------------------
# Section: tokenisation

def lcg(seed):
    """A fixed pseudo-random row of numbers: the generated texts must be the same on every run and every Python."""
    x = seed
    while True:
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        yield x >> 8


CODE_CPP = """#include <cstdint>
#include <string_view>
#include <vector>

namespace demo {

// FNV-1a over the bytes of a string; good enough for a hash table, not for security.
constexpr std::uint64_t fnv1a(std::string_view s) noexcept {
    std::uint64_t h = 0xcbf29ce484222325ull;
    for (unsigned char c : s) {
        h ^= c;
        h *= 0x100000001b3ull;
    }
    return h;
}

template <typename T>
[[nodiscard]] T clamp(T v, T lo, T hi) { return v < lo ? lo : (hi < v ? hi : v); }

}  // namespace demo

int main(int argc, char** argv) {
    std::vector<int> v{1, 2, 3};
    for (auto& x : v) x <<= 2;
    return argc > 1 && argv[1][0] == '-' ? static_cast<int>(demo::fnv1a(argv[1]) & 0x7f) : 0;
}
"""

CODE_PYTHON = '''import asyncio
import re
from pathlib import Path

WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


async def count_words(path: Path) -> dict[str, int]:
    """Counts identifiers in a file without blocking the event loop."""
    text = await asyncio.to_thread(path.read_text, encoding="utf-8")
    counts: dict[str, int] = {}
    for word in WORD.findall(text):
        counts[word] = counts.get(word, 0) + 1
    return counts


if __name__ == "__main__":
    result = asyncio.run(count_words(Path(__file__)))
    for word, n in sorted(result.items(), key=lambda kv: (-kv[1], kv[0]))[:10]:
        print(f"{word:>20} {n:5d}  {n / len(result):.2%}")
'''

CODE_JS = """// Debounce: call `fn` once the calls have stopped for `ms` milliseconds.
export function debounce(fn, ms = 250) {
  let timer = null;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn.apply(this, args), ms);
  };
}

const items = [{ id: 1, tags: ['a', 'b'] }, { id: 2, tags: [] }];
const byId = Object.fromEntries(items.map(({ id, ...rest }) => [id, rest]));
console.log(`found ${Object.keys(byId).length} items`, byId[2]?.tags ?? null, 0.1 + 0.2 !== 0.3);
document.querySelector('#app')?.addEventListener('click', async (e) => { await fetch(`/api/items/${e.target.dataset.id}`); });
"""

CODE_RUST = """use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
pub enum Token<'a> {
    Ident(&'a str),
    Number(f64),
    Punct(char),
}

/// Splits `src` into identifiers and punctuation; whitespace is skipped.
pub fn lex(src: &str) -> Result<Vec<Token<'_>>, String> {
    let mut out = Vec::new();
    let bytes = src.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let c = bytes[i] as char;
        match c {
            c if c.is_whitespace() => i += 1,
            'a'..='z' | 'A'..='Z' | '_' => {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') { i += 1; }
                out.push(Token::Ident(&src[start..i]));
            }
            _ => { out.push(Token::Punct(c)); i += 1; }
        }
    }
    let _counts: HashMap<&str, usize> = HashMap::new();
    Ok(out)
}
"""

TEXT_JSON = ('{"id": 1042, "name": "widget", "price": 19.99, "tags": ["tools", "hardware"], "stock": {"warehouse": 120, '
             '"retail": 8}, "active": true, "discount": null, "notes": "line one\\nline two \\"quoted\\" \\u00e9"}')

TEXT_JSON_PRETTY = """{
  "compilerOptions": {
    "target": "ES2022",
    "module": "NodeNext",
    "strict": true,
    "outDir": "./dist",
    "paths": { "@app/*": ["src/*"] }
  },
  "include": ["src/**/*.ts"],
  "exclude": ["node_modules", "dist"]
}
"""

TEXT_MARKDOWN = """# Release notes

## 2.4.0 (unreleased)

- **Added:** `--dry-run` flag for the `sync` command ([#128](https://example.com/issues/128)).
- **Fixed:** a crash when the config file is empty.
- *Deprecated:* the `legacy_mode` option; it will be removed in 3.0.

| Option | Default | Meaning |
| --- | --- | --- |
| `timeout` | `30` | Seconds to wait for a reply |
| `retries` | `3` | Attempts before giving up |

```sh
$ tool sync --dry-run ./data
```

> Note: back up your data before upgrading.

1. Stop the service.
2. Install the new version.
3. Start the service again.
"""

TEXT_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Example &amp; test</title>
  <style>body { font: 16px/1.5 system-ui, sans-serif; margin: 2rem; } .hidden { display: none !important; }</style>
</head>
<body>
  <h1 id="top" class="title big">Hello</h1>
  <p>A <a href="https://example.com/?a=1&amp;b=2">link</a>, a line break<br/> and an entity: &copy; &#8364; &lt;tag&gt;.</p>
  <!-- a comment -->
</body>
</html>
"""

TEXT_SQL = """SELECT c.id, c.name, COUNT(o.id) AS orders, COALESCE(SUM(o.total), 0.00) AS revenue
FROM customers AS c
LEFT JOIN orders AS o ON o.customer_id = c.id AND o.created_at >= '2026-01-01'
WHERE c.country IN ('DE', 'AT', 'CH') AND c.name NOT LIKE '%test%'
GROUP BY c.id, c.name
HAVING COUNT(o.id) > 5
ORDER BY revenue DESC
LIMIT 20 OFFSET 40;
"""

TEXT_SHELL = """#!/usr/bin/env bash
set -euo pipefail

for f in "$@"; do
  if [[ -f "$f" && "${f##*.}" == "log" ]]; then
    n=$(grep -c 'ERROR' "$f" || true)
    printf '%-30s %5d\\n' "$(basename "$f")" "$n" >> summary.txt 2>/dev/null
  fi
done
find . -name '*.tmp' -mtime +7 -print0 | xargs -0 rm -f -- && echo "done: $(date +%F)"
"""

TEXT_YAML = """version: "3.9"
services:
  web:
    image: nginx:1.27-alpine
    ports: ["8080:80"]
    environment:
      - LOG_LEVEL=info
      - FEATURE_FLAGS=a,b,c
    depends_on: [db]
  db:
    image: postgres:17
    volumes:
      - data:/var/lib/postgresql/data
volumes:
  data: {}
"""

TEXT_TOML = """[package]
name = "example"
version = "0.3.1"
edition = "2021"

[dependencies]
serde = { version = "1.0", features = ["derive"] }

[profile.release]
opt-level = 3
lto = true
"""

TEXT_DIFF = """--- a/src/parser.c
+++ b/src/parser.c
@@ -41,7 +41,8 @@ static int parse_number(const char *s, long *out)
     char *end = NULL;
-    long v = strtol(s, &end, 10);
-    if (end == s)
+    errno = 0;
+    long v = strtol(s, &end, 0);
+    if (end == s || errno == ERANGE)
         return -1;
     *out = v;
"""

TEXT_TRACE = """Traceback (most recent call last):
  File "/app/service/main.py", line 88, in handle
    result = worker.process(job)
  File "/app/service/worker.py", line 132, in process
    return self._steps[job.kind](job.payload)
KeyError: 'resize'
2026-03-14 09:26:53,589 ERROR [worker-3] job 7f3a failed after 3 retries (elapsed=12.84s)
"""


def tokenize_cases(vocab):
    """The texts of tokenize.json as [name, text, in the big text]: the last is False for texts that hold control
    tokens or one very long word (the 200 KB text is mixed from the others)."""
    g = lcg(20261207)
    letters = "".join(chr(97 + next(g) % 26) for _ in range(2000))
    digits = "".join(chr(48 + next(g) % 10) for _ in range(600))
    hexrun = "".join("0123456789abcdef"[next(g) % 16] for _ in range(512))
    b64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
    b64run = "".join(b64[next(g) % 64] for _ in range(600))
    return [
        ["empty", "", False],
        ["one_space", " ", True],
        ["one_newline", "\n", True],
        ["hello", "Hello, world!", True],
        ["english_prose", "The quick brown fox jumps over the lazy dog. Meanwhile, forty-two engineers reviewed the pull "
                          "request; none of them noticed the off-by-one error.", True],
        ["english_contractions", "It's the dog's bone; they'd've said so, wouldn't they? I'm sure we'll see y'all at 5 "
                                 "o'clock. DON'T STOP. I'LL GO. WE'VE WON. 'Tis the '90s.", True],
        ["english_names_and_case", "NASA and the FBI met at McDonald's in O'Fallon; iPhone, eBay, YouTube, LaTeX, pH, "
                                   "kWh, USB-C, Wi-Fi, e.g., i.e., etc.", True],
        ["german_prose", "Über den Dächern der Stadt läuten die Glocken; in der Bäckerei duftet es nach frischen "
                         "Brötchen, und draußen fährt die Straßenbahn vorbei. Größe, Maß, Fuß, Äpfel, Öl, Übung.", True],
        ["german_long_words", "Donaudampfschifffahrtsgesellschaftskapitänsmütze "
                              "Rindfleischetikettierungsüberwachungsaufgabenübertragungsgesetz "
                              "Kraftfahrzeughaftpflichtversicherung Arbeitsunfähigkeitsbescheinigung", True],
        ["french_spanish", "Où est la bibliothèque ? Ça va très bien, merci. ¿Dónde está el niño? ¡Mañana será otro "
                           "día! L'été dernier, nous avons visité Besançon.", True],
        ["chinese_simplified", "今天天气很好，我们一起去公园散步吧。人工智能正在改变世界，机器学习是其中的一个重要分支。", True],
        ["chinese_traditional", "機器學習是人工智慧的一個分支，它讓電腦能夠從資料中學習。", True],
        ["japanese", "こんにちは、世界。今日は良い天気ですね。東京タワーに行きましょう。カタカナとひらがなと漢字を混ぜた文章です。", True],
        ["korean", "안녕하세요, 세계! 오늘 날씨가 정말 좋네요. 이것은 한국어 토큰화 시험입니다.", True],
        ["arabic", "مرحبا بالعالم. اللغة العربية تُكتب من اليمين إلى اليسار، وهذه جملة للاختبار.", True],
        ["hebrew", "שלום עולם. זהו משפט בדיקה בעברית.", True],
        ["russian", "Привет, мир! Съешь же ещё этих мягких французских булок, да выпей чаю.", True],
        ["greek", "Γειά σου Κόσμε. Η γρήγορη καφετιά αλεπού πηδάει πάνω από το τεμπέλικο σκυλί.", True],
        ["hindi", "नमस्ते दुनिया। यह हिंदी में एक परीक्षण वाक्य है।", True],
        ["thai", "สวัสดีชาวโลก นี่คือประโยคทดสอบภาษาไทย", True],
        ["vietnamese_turkish_polish", "Tiếng Việt có nhiều dấu. İstanbul'da hava çok güzel. Zażółć gęślą jaźń.", True],
        ["mixed_scripts", "Das Wort 東京 means Tokyo, по-русски Токио, بالعربية طوكيو, 한국어로 도쿄.", True],
        ["emoji", "\U0001F600 \U0001F680 \u2764\uFE0F \U0001F44D \u2705 \u2728 \U0001F525\U0001F525\U0001F525 :-) "
                  "\U0001F1E9\U0001F1EA\U0001F1EF\U0001F1F5", True],
        ["emoji_joined", "\U0001F468\u200D\U0001F469\u200D\U0001F467\u200D\U0001F466 "
                         "\U0001F3F3\uFE0F\u200D\U0001F308 \U0001F44D\U0001F3FD \U0001F9D1\u200D\U0001F4BB 1\uFE0F\u20E3", True],
        ["combining_marks", "e\u0301 a\u0308 o\u0302 n\u0303 | \u00E9 \u00E4 \u00F4 \u00F1 | "
                            "Z\u0351\u032B\u0343a\u0310l\u034Cg\u0303o\u0309 | \u00C5ngstr\u00F6m A\u030Angstro\u0308m", True],
        ["beyond_bmp", "\U0001D518\U0001D52B\U0001D526\U0001D520\U0001D52C\U0001D521\U0001D522 \U00010348 \U00020000 "
                       "\U0001F701 \U0001D7D8\U0001D7D9\U0001D7DA", True],
        ["invisible_characters", "\uFEFFBOM, zero\u200Bwidth, soft\u00ADhyphen, \u202Eoverride\u202C, replacement "
                                 "\uFFFD, no-break\u00A0space, ideographic\u3000space, line\u2028separator", True],
        ["control_characters", "a\x00b\x01c\x7Fd \x1B[31mred\x1B[0m form\x0Cfeed vertical\x0Btab bell\x07", True],
        ["spaces_runs", "a b  c   d    e     f      g       h        i                j", True],
        ["spaces_at_the_ends", "   three before and three after   ", True],
        ["tabs", "a\tb\t\tc\t\t\td\t\t\t\te \t f\t g", True],
        ["newlines", "one\ntwo\n\nthree\n\n\nfour\n\n\n\nfive\n", True],
        ["windows_newlines", "one\r\ntwo\r\n\r\nthree\rfour\n\rfive", True],
        ["whitespace_only", "    \n\n\t\t  \n \r\n  \t", True],
        ["whitespace_before_newline", "trailing spaces   \ntrailing tab\t\n  \n\tindented\n        deep\n", True],
        ["numbers_integers", "0 1 12 123 1234 12345 123456 1234567 12345678 1234567890 00000000 007 "
                             "9999999999999999999999 1000000 65536 4294967296", True],
        ["numbers_other", "3.14159 2.718281828459045 1e-10 6.022e23 -0.5 +42 1,234,567.89 1.234.567,89 0x1F 0b1010 "
                          "0o777 1_000_000 50% 1/3 2^10 1e+308 NaN -inf 12:34:56 v1.2.3-rc.4", True],
        ["dates_and_units", "2026-12-07T21:15:00Z 07.12.2026 12/07/2026 21:15:00.123 5km 100ms 3.5GHz 128GB 24fps "
                            "$1,299.00 20°C 45° 30' 15\"", True],
        ["math_symbols", "∑ ∫ √ ∞ ≠ ≤ ≥ ≈ ± × ÷ ∂ ∇ ∈ ∀ ∃ α β γ δ π λ μ Ω x² H₂O E=mc² a→b ⇒ ½ ¾ ℝ ℕ", True],
        ["punctuation_runs", "!!! ??? ... --- === *** ((())) [[[]]] {{{}}} <<<>>> ;;; ::: ,,, ''' \"\"\" ``` ~~~ ^^^ "
                             "||| \\\\\\ /// ### $$$ %%% &&& @@@ ___ +++ ?!?! -->> <!-- --> /* */ // #! =>", True],
        ["quotes_and_dashes", "“curly” ‘single’ „deutsch“ «guillemets» ‹x› — em – en ‐ hyphen … ellipsis • bullet "
                              "· dot ™ ® © § ¶ † ‡", True],
        ["identifiers", "getElementById parseHTTPResponse XMLHttpRequest snake_case_name SCREAMING_SNAKE_CASE "
                        "kebab-case-name __init__ $variable @decorator #include std::vector<int> a.b.c x->y i++ --j "
                        "thisIsAVeryLongCamelCaseIdentifierThatKeepsGoingAndGoingUntilItReachesTheEndOfTheLine "
                        "this_is_a_very_long_snake_case_identifier_that_keeps_going_until_the_end_of_the_line", True],
        ["urls", "https://example.com/path/to/page?query=value&other=123#fragment http://localhost:8080/v1/chat/"
                 "completions ftp://files.example.org/pub/file-1.2.3.tar.gz https://sub.domain.example.co.uk:8443/a%20b/"
                 "?q=%C3%A4&x[]=1 mailto:info@example.com www.example.net/index.html", True],
        ["paths_and_addresses", "/usr/local/bin/python3 ../relative/path.txt ./a/b/c.d ~/notes.md "
                                "C:\\Program Files\\Example\\bin\\tool.exe \\\\server\\share\\file.txt "
                                "info@example.com 192.0.2.17:443 [2001:db8::1]:80 00:1A:2B:3C:4D:5E", True],
        ["code_cpp", CODE_CPP, True],
        ["code_python", CODE_PYTHON, True],
        ["code_javascript", CODE_JS, True],
        ["code_rust", CODE_RUST, True],
        ["json_one_line", TEXT_JSON, True],
        ["json_indented", TEXT_JSON_PRETTY, True],
        ["markdown", TEXT_MARKDOWN, True],
        ["html", TEXT_HTML, True],
        ["sql", TEXT_SQL, True],
        ["shell", TEXT_SHELL, True],
        ["yaml", TEXT_YAML, True],
        ["toml", TEXT_TOML, True],
        ["diff", TEXT_DIFF, True],
        ["stack_trace_and_log", TEXT_TRACE, True],
        ["regex_and_latex", r"^(?:[a-z0-9!#$%&'*+/=?^_`{|}~-]+)@(?:\d{1,3}\.){3}\d{1,3}$ \frac{a}{b} \sum_{i=1}^{n} "
                            r"x_i^2 \alpha\beta $E = mc^2$ \begin{equation} \end{equation}", True],
        ["csv", "id,name,amount,date\n1,\"Smith, J.\",12.50,2026-01-31\n2,\"O'Neil\",-3.00,2026-02-01\n3,,0,\n", True],
        ["long_word_letters_2000", letters, False],
        ["long_word_digits_600", digits, False],
        ["long_word_hex_512", hexrun, False],
        ["long_word_base64_600", b64run, False],
        ["long_word_repeated_a_300", "a" * 300, False],
        ["long_word_repeated_ab_500", "ab" * 500, False],
        ["long_run_of_spaces_200", " " * 200, False],
        ["long_run_of_newlines_100", "\n" * 100, False],
        ["long_runs_of_punctuation", "=" * 120 + "\n" + "-" * 120 + "\n" + "#" * 80 + "\n" + "*" * 40, False],
        ["control_chat_turns", IM_START + "system\nYou are a helpful assistant." + IM_END + "\n" + IM_START
                               + "user\nHello" + IM_END + "\n" + IM_START + "assistant\n", False],
        ["control_think_and_tool_call", "<think>\nLet me look.\n</think>\n\n<tool_call>\n<function=read_file>\n"
                                        "<parameter=path>\nsrc/main.py\n</parameter>\n</function>\n</tool_call>" + IM_END,
         False],
        ["control_end_of_text", "first document<|endoftext|>second document", False],
        ["control_side_by_side", IM_END + IM_END + IM_START + "<|endoftext|><think></think><tool_call></tool_call>", False],
        ["control_inside_code", "if marker == \"" + IM_END + "\":\n    text = text.replace(\"" + IM_START
                                + "\", \"\")  # strip the chat markers\n", False],
        ["control_almost", "<|im_start <|im_start| |im_start|> <|im_start|\n> < |im_end| > <|IM_END|> <|im_end|>|> "
                           "<<|im_end|>> <think <think/> </ think> <|im_end |> <|endoftext|", False],
        ["control_other_names", "<tool_response>\nresult\n</tool_response> <tools></tools> <|vision_start|><|image_pad|>"
                                "<|vision_end|> <|fim_prefix|>code<|fim_suffix|><|fim_middle|> <|box_start|>(1,2),(3,4)"
                                "<|box_end|> <|audio_start|><|audio_pad|><|audio_end|> <|video_pad|>", False],
        ["control_all", " ".join(text for _, text in sorted(vocab.special.items())), False],
    ]


def big_text(cases, size=200_000):
    """About `size` bytes of mixed text: the small texts in a fixed pseudo-random order, joined in changing ways so
    that the pieces meet at many different borders."""
    pool = [text for _, text, big in cases if big and text]
    joins = ["\n", " ", "\n\n", "", "\t", ". "]
    g = lcg(4242)
    parts, n = [], 0
    while n < size:
        piece = pool[next(g) % len(pool)] + joins[next(g) % len(joins)]
        parts.append(piece)
        n += len(piece.encode("utf-8"))
    return "".join(parts)


def capture_tokenize(server, vocab, out_dir, problems):
    cases = tokenize_cases(vocab)
    rows = []
    for name, text, _ in cases:
        with_control = server.tokens(text, True)
        plain = server.tokens(text, False)
        back = server.text_of(with_control) if with_control else ""
        row = {"name": name, "text": text, "utf8_bytes": len(text.encode("utf-8")), "tokens": with_control,
               "tokens_plain": plain, "detokenize_gives_text": back == text}
        if back != text:
            row["detokenized"] = back
            problems.append("tokenize %s: /detokenize of the ids is not the text" % name)
        rows.append(row)
    write(out_dir, "tokenize.json", {
        "about": "Token ids of fixed texts from POST /tokenize. tokens: the answer to {\"content\": text, "
                 "\"parse_special\": true} (the server's default: the text of a control token becomes that token). "
                 "tokens_plain: the answer with \"parse_special\": false (control-token text is ordinary text; this is "
                 "how the chat format reads everything a client or the model wrote). detokenize_gives_text: POST "
                 "/detokenize {\"tokens\": tokens} gave the text back.",
        "cases": rows})
    text = big_text(cases)
    start = time.monotonic()
    ids = server.tokens(text, True)
    seconds = round(time.monotonic() - start, 3)
    same = server.tokens(text, False) == ids
    back = server.text_of(ids)
    if not same or back != text:
        problems.append("tokenize 200 KB: parse_special changes the ids or /detokenize does not give the text back")
    write(out_dir, "tokenize_200kb.json", {
        "about": "One text of about 200 KB, mixed from the texts of tokenize.json that hold no control tokens (see "
                 "big_text in tools/golden/capture_basalt.py), and its token ids from POST /tokenize.",
        "utf8_bytes": len(text.encode("utf-8")), "characters": len(text),
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "token_count": len(ids),
        "same_ids_with_parse_special_false": same, "detokenize_gives_text": back == text, "seconds": seconds,
        "text": text, "tokens": ids})


# ---------------------------------------------------------------------------------------------------------------------
# Section: greedy continuations

SHORT_PROMPTS = [
    ["01_prose_story", "The old lighthouse keeper climbed the spiral stairs every evening, and when he reached the top he"],
    ["02_prose_facts", "The three primary colours of light are red, green and blue. When all three are mixed in equal "
                       "amounts, the result is"],
    ["03_code_python", "import math\n\n\ndef is_prime(n: int) -> bool:\n    \"\"\"Return True if n is a prime number.\"\"\"\n"
                       "    if n < 2:\n        return False\n    for"],
    ["04_code_cpp", "#include <algorithm>\n#include <vector>\n\n// Returns the median of the values; the vector must not "
                    "be empty.\ndouble median(std::vector<double> values) {\n    std::sort(values.begin(), values.end());\n"
                    "    const std::size_t n = values.size();\n"],
    # a settings file, not a package description: the model fills those with the names of real authors
    ["05_json", "{\n  \"service\": \"inventory-api\",\n  \"listen\": {\"host\": \"0.0.0.0\", \"port\": 8080},\n"
                "  \"features\": {\n    \"caching\": true,\n    \"max_retries\": 3\n  },\n"
                "  \"regions\": [\"eu-west-1\", \"us-east-1\","],
    ["06_numbered_list", "Ten tips for writing readable code:\n\n1. Choose descriptive names for variables and "
                         "functions.\n2. Keep functions short and focused on one task.\n3."],
    ["07_german", "Die Hauptstadt von Deutschland ist Berlin. Die Stadt liegt an der Spree und hat etwa 3,7 Millionen "
                  "Einwohner. Zu den bekanntesten Sehenswürdigkeiten gehören"],
    ["08_arithmetic", "17 + 25 = 42\n9 * 8 = 72\n100 - 37 = 63\n144 / 12 = 12\n23 + 58 = 81\n7 * 13 ="],
    ["09_chinese", "中国古代的四大发明是造纸术、印刷术、火药和指南针。其中，造纸术"],
]
# Raw prompt and chat request of this one are the same prompt: the raw one spells the chat format out.
BRIDGE = ["10_chat_format", "Name the four seasons of the year, one per line."]
# name, tokens to aim for, files under Basalt's docs folder, question about something near the start of the text.
# The second task of LONG_TAIL makes the reply draw on places all over the text, far apart: what the model's sparse
# attention has to find once the text is longer than its budget of 2,048 tokens.
LONG_PROMPTS = [
    ["11_document_1500", 1500, ["platforms.md"],
     "According to the document above, on which platform is the engine tested and benchmarked?"],
    ["12_document_3000", 3000, ["architecture/multi-gpu.md"],
     "According to the document above, which three values can the `gpu-mode` setting take?"],
    ["13_document_6000", 6000, ["architecture/batching.md", "architecture/continuous.md"],
     "According to the document above, how many rows do the windows have that every model already runs for "
     "speculative verify?"],
    ["14_document_12000", 12000, ["configuration/index.md", "configuration/gpus.md", "configuration/diagnostics.md",
                                  "running.md"],
     "According to the document above, in which order of precedence do the command line, the config file and the "
     "defaults apply?"],
]
LONG_TAIL = "\n\n---\n\nQuestion: %s After your answer, list the section headings of the document above in order.\nAnswer:"


def long_prompt(server, vocab, docs, files, target, question):
    """Documentation text, cut after a paragraph so that the whole prompt has at most `target` tokens, then the
    question. Line ends are made \\n whatever the checkout wrote."""
    texts = []
    for name in files:
        with open(os.path.join(docs, *name.split("/")), encoding="utf-8", newline="") as f:
            texts.append(f.read().replace("\r\n", "\n").strip())
    paragraphs = "\n\n".join(texts).split("\n\n")
    tail = LONG_TAIL % question

    def build(n):
        return "\n\n".join(paragraphs[:n]) + tail

    if len(server.tokens(build(len(paragraphs)), False)) < target:
        raise RuntimeError("%s: fewer than %d tokens" % (files, target))
    low, high = 1, len(paragraphs)                   # the most paragraphs that fit
    while low < high:
        mid = (low + high + 1) // 2
        if len(server.tokens(build(mid), False)) <= target:
            low = mid
        else:
            high = mid - 1
    text = build(low)
    for literal in vocab.special.values():           # raw and chat must read the text alike
        if literal in text:
            raise RuntimeError("%s holds the control token text %r: pick another document" % (files, literal))
    return text


def capture_greedy(server, vocab, docs, out_dir, problems):
    cases = [[name, text, None] for name, text in SHORT_PROMPTS if CASE in name]
    if CASE in BRIDGE[0]:
        cases.append([BRIDGE[0], None, BRIDGE[1]])
    for name, target, files, question in LONG_PROMPTS:
        if CASE in name:
            cases.append([name, long_prompt(server, vocab, docs, files, target, question), None])
    model = server.json("GET", "/health")["model"]
    for name, prompt, question in cases:
        if question is None:
            user = SALT + prompt
            raw_prompt = user
        else:                               # the bridge: the raw prompt is the chat prompt written out
            user = SALT + question
            raw_prompt = "".join(s[1] for s in render_chat([{"role": "user", "content": user}], None, "off"))
        print("greedy %s" % name)

        # raw: POST /v1/completions reads the prompt as it is, control tokens included; no log-probabilities there
        body = {"model": model, "prompt": raw_prompt, "max_tokens": NEW_TOKENS, "temperature": 0}
        ids = server.tokens(raw_prompt, True)
        request, response, side = send(server, "/v1/completions", body)
        answer = response["body"]
        raw_text = answer["choices"][0]["text"]
        again = server.tokens(raw_text, False) if raw_text else []
        usage = answer["usage"]
        if usage["prompt_tokens"] != len(ids):
            problems.append("raw %s: /tokenize gives %d prompt tokens, the server read %d"
                            % (name, len(ids), usage["prompt_tokens"]))
        # the same request streamed: one chunk per generated token, which shows the token cuts the model made
        s_request, s_response, s_side = send(server, "/v1/completions", dict(body, stream=True), stream=True)
        raw_out = raw_output(vocab, answer, s_response["lines"], again)
        if not raw_out["count_matches_usage"] or not raw_out["stream_gives_the_same_reply"]:
            problems.append("raw %s: the streamed answer does not give the tokens of the plain one" % name)
        raw_entry = {
            "name": name, "kind": "raw completion, greedy",
            "request": request, "response": response,
            "stream": {"about": "The same request with \"stream\": true. The plain answer above is the reference; "
                                "this one is kept for its pieces, which name the written tokens (output.token_ids).",
                       "request": s_request, "response": s_response, "server_side": s_side},
            "prompt": {"token_count": len(ids), "count_matches_usage": usage["prompt_tokens"] == len(ids),
                       "token_ids": ids},
            "output": raw_out, "server_side": side}

        # chat, thinking off, with the log-probabilities of every token and of the 20 most likely ones
        body = {"model": model, "messages": [{"role": "user", "content": user}], "reasoning_effort": "off",
                "max_tokens": NEW_TOKENS, "temperature": 0, "logprobs": True, "top_logprobs": TOP}
        prompt_info = chat_prompt(server, body)
        request, response, side = send(server, "/v1/chat/completions", body)
        answer = response["body"]
        usage = answer["usage"]
        prompt_info["count_matches_usage"] = usage["prompt_tokens"] == prompt_info["token_count"]
        if not prompt_info["count_matches_usage"] or not prompt_info["same_text_from_apply_template"]:
            problems.append("chat %s: derived prompt (%d tokens) is not the server's (%d tokens)"
                            % (name, prompt_info["token_count"], usage["prompt_tokens"]))
        output = chat_output(server, answer, vocab, False, problems, "chat " + name)
        entry = {"name": name, "kind": "chat completion, greedy, thinking off, log-probabilities",
                 "request": request, "response": response, "prompt": prompt_info, "output": output, "server_side": side}
        if question is not None:            # the same prompt went through both endpoints
            entry["same_reply_as_raw"] = raw_text == (answer["choices"][0]["message"]["content"] or "")
            entry["same_prompt_ids_as_raw"] = ids == prompt_info["token_ids"]
            entry["same_written_ids_as_raw"] = raw_out["token_ids"] is not None \
                and output["token_ids"][:len(raw_out["token_ids"])] == raw_out["token_ids"]
            if not (entry["same_reply_as_raw"] and entry["same_prompt_ids_as_raw"]
                    and entry["same_written_ids_as_raw"]):
                problems.append("%s: the raw and the chat request did not read or write the same" % name)
        raw_out["safe"] = raw_safe(ids, raw_out["token_ids"], entry)
        write(out_dir, "raw/%s.json" % name, raw_entry)
        write(out_dir, "chat/%s.json" % name, entry)


# ---------------------------------------------------------------------------------------------------------------------
# Section: scores of fixed texts

SCORE_PROSE_EN = """A river does not begin at a single point. High in the hills, rain soaks into moss and gravel, gathers in hollows, and seeps out again as dozens of thin threads of water. Each thread follows the steepest way down. Where two of them meet they cut a slightly deeper channel, and the deeper channel captures the next thread more easily than the last. By the time the water reaches the first trees it has a bed of its own, a voice, and a name on the map.

For most of its length the river does two things at once: it carries material away and it puts material down. In the steep upper valley it is mostly a carrier. Floods roll stones along the bed, the stones grind each other into sand, and the banks are bare rock. Further down, the slope eases and the current slows. A slow river cannot hold what a fast river brought, so gravel drops out first, then sand, and finally the fine silt that makes the water brown after a storm. The valley floor grows flat and wide, built from everything the river could no longer carry.

On that flat floor the channel starts to wander. Water on the outside of a bend moves faster and eats into the bank; water on the inside moves slower and leaves a bar of sand. Year after year the bends grow tighter, until one flood cuts straight across the neck of a loop and leaves a curved lake behind. Seen from above, an old floodplain is covered with these scars, like sentences crossed out and rewritten.

People have always settled beside rivers, and they have always tried to hold them still. They build levees to keep the floods out of the fields and straighten the channel to move boats and water quickly. The river usually answers downstream, with a higher flood or a deeper cut. Engineers who work with rivers today often give some of the floodplain back, on the theory that a river with room to spread is less dangerous than a river in a pipe.

At the coast the current finally stops. The last of the silt settles in the still water and builds new land, grain by grain, out into the sea."""

SCORE_PROSE_DE = """Der Wochenmarkt beginnt, lange bevor die ersten Kunden kommen. Gegen fünf Uhr rollen die Lieferwagen auf den Platz vor dem Rathaus, und im Licht der Stirnlampen werden Stangen zusammengesteckt, Planen gespannt und Kisten gestapelt. Jeder Stand hat seinen festen Ort: der Käsehändler neben dem Brunnen, die Gärtnerei an der Ecke zur Schulstraße, der Fischwagen dort, wo der Wind den Geruch vom Platz trägt.

Um sieben Uhr ist alles bereit. Die Äpfel liegen nach Sorten getrennt, die Preise stehen mit Kreide auf kleinen Tafeln, und über dem Platz hängt der Duft von frischem Brot und gebrannten Mandeln. Die ersten Käufer sind die Eiligen, die vor der Arbeit noch schnell Gemüse für das Abendessen holen. Später kommen die Geduldigen, die an jedem Stand ein paar Worte wechseln und genau wissen, wessen Tomaten in dieser Woche die besten sind.

Für die Händler ist der Markt ein Geschäft mit schmalen Gewinnen und langen Tagen. Was am Mittag nicht verkauft ist, muss wieder eingeladen oder billiger abgegeben werden. Trotzdem möchte kaum einer von ihnen tauschen. „Im Laden sieht man die Leute nur an der Kasse“, sagt eine Bäuerin, die seit dreißig Jahren Kartoffeln und Eier verkauft, „hier erfahre ich, wie es ihren Kindern geht.“

Gegen ein Uhr leert sich der Platz. Die Planen werden gefaltet, die Reste zusammengefegt, und die Tauben übernehmen, was zwischen den Pflastersteinen liegen geblieben ist. Eine Stunde später parken dort wieder Autos, und nur ein paar Salatblätter im Rinnstein verraten, dass an diesem Morgen ein halbes Dorf hier eingekauft hat."""

SCORE_CODE_PYTHON = '''"""A small least-recently-used cache with time-based expiry."""

import time
from collections import OrderedDict
from typing import Any, Callable, Hashable, Optional


class LRUCache:
    """Keeps at most `capacity` entries; the entry that was read longest ago is dropped first."""

    def __init__(self, capacity: int, ttl_seconds: Optional[float] = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._capacity = capacity
        self._ttl = ttl_seconds
        self._clock = clock
        self._items: OrderedDict = OrderedDict()
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        return len(self._items)

    def get(self, key: Hashable, default: Any = None) -> Any:
        entry = self._items.get(key)
        if entry is None:
            self.misses += 1
            return default
        stored_at, value = entry
        if self._ttl is not None and self._clock() - stored_at > self._ttl:
            del self._items[key]
            self.misses += 1
            return default
        self._items.move_to_end(key)
        self.hits += 1
        return value

    def put(self, key: Hashable, value: Any) -> None:
        if key in self._items:
            self._items.move_to_end(key)
        self._items[key] = (self._clock(), value)
        while len(self._items) > self._capacity:
            self._items.popitem(last=False)

    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0
'''

SCORE_CODE_CPP = """// A fixed-capacity ring buffer: push at the back, pop at the front, no allocation after construction.
#include <array>
#include <cstddef>
#include <optional>
#include <utility>

template <typename T, std::size_t N>
class RingBuffer {
public:
    static_assert(N > 0, "capacity must be positive");

    bool empty() const noexcept { return size_ == 0; }
    bool full() const noexcept { return size_ == N; }
    std::size_t size() const noexcept { return size_; }

    // Adds a value at the back. Returns false, and changes nothing, when the buffer is full.
    bool push(T value) {
        if (full()) {
            return false;
        }
        items_[(head_ + size_) % N] = std::move(value);
        ++size_;
        return true;
    }

    // Removes and returns the oldest value, or nothing when the buffer is empty.
    std::optional<T> pop() {
        if (empty()) {
            return std::nullopt;
        }
        T value = std::move(items_[head_]);
        head_ = (head_ + 1) % N;
        --size_;
        return value;
    }

    // The i-th oldest value; i must be less than size().
    const T& operator[](std::size_t i) const { return items_[(head_ + i) % N]; }

    void clear() noexcept {
        head_ = 0;
        size_ = 0;
    }

private:
    std::array<T, N> items_{};
    std::size_t head_ = 0;
    std::size_t size_ = 0;
};
"""

# name, what the model is asked for (it never sees the text), the text it is made to write
SCORE_TEXTS = [
    ["01_prose_english", "Write a short essay about how a river forms and changes on its way to the sea. Answer with a "
                         "JSON object that has the single field \"text\".", SCORE_PROSE_EN],
    ["02_prose_german", "Schreibe einen kurzen Text über einen Wochenmarkt in einer Kleinstadt. Antworte mit einem "
                        "JSON-Objekt mit dem einzigen Feld \"text\".", SCORE_PROSE_DE],
    ["03_code_python", "Write a Python module with a least-recently-used cache class that supports expiry. Answer "
                       "with a JSON object that has the single field \"text\" holding the source code.", SCORE_CODE_PYTHON],
    ["04_code_cpp", "Write a C++ header with a fixed-capacity ring buffer class template. Answer with a JSON object "
                    "that has the single field \"text\" holding the source code.", SCORE_CODE_CPP],
]


SCORE_RUNS = 3          # each forced text is sent this often: the server does not always answer it the same way


def score_steps(body):
    """What two runs of one forced text must have alike: per token its text, log-probability and alternatives."""
    entries = (body["choices"][0].get("logprobs") or {}).get("content") or []
    return [[e["token"], e["logprob"], [[a["token"], a["logprob"]] for a in e.get("top_logprobs") or []]]
            for e in entries]


def capture_score(server, vocab, out_dir, problems):
    """The server has no endpoint that scores a given text. A JSON schema whose only value is the text makes the
    model write it, and the log-probabilities the server reports are the model's own, taken before the schema's
    mask: so each token of the text gets its score, and the 20 most likely tokens at each place come with it.
    Held to a schema the server does not always give the same numbers twice (README), so every text is sent several
    times: the file holds the answer most runs gave and says up to which step all runs agree."""
    model = server.json("GET", "/health")["model"]
    for name, ask, text in SCORE_TEXTS:
        if CASE not in name:
            continue
        print("score %s" % name)
        schema = {"type": "object", "properties": {"text": {"const": text}}, "required": ["text"],
                  "additionalProperties": False}
        body = {"model": model, "messages": [{"role": "user", "content": SALT + ask}], "reasoning_effort": "off",
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": "forced_text", "schema": schema, "strict": True}},
                "max_tokens": 1024, "temperature": 0, "logprobs": True, "top_logprobs": TOP}
        prompt_info = chat_prompt(server, body)
        runs = [send(server, "/v1/chat/completions", body) for _ in range(SCORE_RUNS)]
        steps = [score_steps(response["body"]) for _, response, _ in runs]
        votes = [sum(1 for other in steps if other == mine) for mine in steps]
        keep = votes.index(max(votes))                  # the first of the largest group of equal runs
        alike = 0                                       # leading steps that every run reports alike
        while alike < min(len(s) for s in steps) and all(s[alike] == steps[keep][alike] for s in steps):
            alike += 1
        request, response, side = runs[keep]
        answer = response["body"]
        usage = answer["usage"]
        prompt_info["count_matches_usage"] = usage["prompt_tokens"] == prompt_info["token_count"]
        if not prompt_info["count_matches_usage"] or not prompt_info["same_text_from_apply_template"]:
            problems.append("score %s: derived prompt (%d tokens) is not the server's (%d tokens)"
                            % (name, prompt_info["token_count"], usage["prompt_tokens"]))
        forced = []
        for _, other, _ in runs:
            choice = other["body"]["choices"][0]
            try:
                forced.append(choice["finish_reason"] == "stop"
                              and json.loads(choice["message"]["content"] or "") == {"text": text})
            except ValueError:
                forced.append(False)
        if not all(forced):
            problems.append("score %s: a reply is not the forced text" % name)
        output = chat_output(server, answer, vocab, False, problems, "score " + name, free_running=False)
        output["reply_is_the_text"] = forced[keep]
        known = [x for x in output["logprobs"] if x is not None]
        output["tokens_scored"] = len(known)
        output["sum_of_logprobs"] = round(sum(known), 6)
        output["runs"] = {"sent": SCORE_RUNS, "stored": keep, "same_as_stored": [s == steps[keep] for s in steps],
                          "tokens_per_run": [len(s) for s in steps], "steps_alike_in_all_runs": alike,
                          "all_runs_alike": alike == len(steps[keep]) and len(set(len(s) for s in steps)) == 1}
        if not output["runs"]["all_runs_alike"]:
            print("  note: the %d runs agree on the first %d of %d steps only" % (SCORE_RUNS, alike, len(steps[keep])))
        write(out_dir, "score/%s.json" % name, {
            "name": name, "kind": "text forced by a JSON schema, thinking off, log-probabilities",
            "request": request, "response": response, "prompt": prompt_info, "output": output, "server_side": side})


COPY_ASK = ("Repeat the following text exactly, character for character. Output only the text itself: no code fence, "
            "no quotation marks, no comment.\n\n")


def capture_copy(server, vocab, out_dir, problems):
    """The same texts once more, written by the model on its own accord: it is asked to repeat the text and nothing
    holds it to it. That is plain greedy decoding, which the server repeats bit for bit; where the reply is the text,
    its log-probabilities are the scores of the text's tokens after this prompt."""
    model = server.json("GET", "/health")["model"]
    for name, _, text in SCORE_TEXTS:
        if CASE not in name:
            continue
        print("copy %s" % name)
        body = {"model": model, "messages": [{"role": "user", "content": SALT + COPY_ASK + text}],
                "reasoning_effort": "off", "max_tokens": 1024, "temperature": 0, "logprobs": True, "top_logprobs": TOP}
        prompt_info = chat_prompt(server, body)
        request, response, side = send(server, "/v1/chat/completions", body)
        answer = response["body"]
        usage = answer["usage"]
        prompt_info["count_matches_usage"] = usage["prompt_tokens"] == prompt_info["token_count"]
        if not prompt_info["count_matches_usage"] or not prompt_info["same_text_from_apply_template"]:
            problems.append("copy %s: derived prompt (%d tokens) is not the server's (%d tokens)"
                            % (name, prompt_info["token_count"], usage["prompt_tokens"]))
        content = answer["choices"][0]["message"]["content"] or ""
        output = chat_output(server, answer, vocab, False, problems, "copy " + name)
        output["reply_is_the_text"] = content == text
        output["reply_is_the_text_but_for_space_at_the_ends"] = content.strip() == text.strip()
        if not output["reply_is_the_text_but_for_space_at_the_ends"]:
            problems.append("copy %s: the reply is not the text" % name)
        known = [x for x in output["logprobs"] if x is not None]
        output["tokens_scored"] = len(known)
        output["sum_of_logprobs"] = round(sum(known), 6)
        write(out_dir, "copy/%s.json" % name, {
            "name": name, "kind": "text repeated by the model, greedy, thinking off, log-probabilities",
            "request": request, "response": response, "prompt": prompt_info, "output": output, "server_side": side})


# ---------------------------------------------------------------------------------------------------------------------
# Section: chat completions as a coding agent sends them

AGENT_SYSTEM = ("You are a coding agent working in a software repository on behalf of a developer. Use the tools to "
                "read files and run commands when you need information from the repository. When you have the "
                "information, answer in one or two short sentences.")
AGENT_TOOLS = [
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a text file from the repository and return its contents.",
        "parameters": {"type": "object",
                       "properties": {"path": {"type": "string",
                                               "description": "Path of the file, relative to the repository root."}},
                       "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "run_command", "description": "Run a shell command in the repository root and return its output.",
        "parameters": {"type": "object",
                       "properties": {"command": {"type": "string", "description": "The command line to run."},
                                      "timeout_s": {"type": "integer",
                                                    "description": "Seconds to wait before the command is stopped."}},
                       "required": ["command"]}}},
]
AGENT_USER = "What port number is set in config/server.toml?"
AGENT_TOOL_RESULT = ("[server]\nhost = \"0.0.0.0\"\nport = 8443\nworkers = 4\n\n[logging]\nlevel = \"info\"\n"
                     "file = \"logs/server.log\"\n")
AGENT_MAX_TOKENS = 2048


def logprob_answer(entry):
    """The answer of a stored chat request as chat_output reads it: the body, or the same put together from a stream."""
    response = entry["response"]
    if "lines" not in response:
        return response["body"]
    events = stream_events(response["lines"])
    got = stream_message(events)
    return {"choices": [{"finish_reason": got["finish_reason"], "logprobs": stream_logprobs(events)}],
            "usage": got["usage"]}


def agent_body(model, messages, effort, stream=False, logprobs=False):
    body = {"model": model, "messages": messages, "tools": AGENT_TOOLS, "tool_choice": "auto",
            "reasoning_effort": effort, "temperature": 0, "max_tokens": AGENT_MAX_TOKENS}
    if stream:
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}
    if logprobs:
        body["logprobs"] = True
        body["top_logprobs"] = TOP
    return body


def capture_agent(server, vocab, out_dir, problems):
    model = server.json("GET", "/health")["model"]
    first = [{"role": "system", "content": SALT + AGENT_SYSTEM}, {"role": "user", "content": AGENT_USER}]
    number = 0

    def one(label, body, about, earlier=None):
        """Sends one request and writes its file. `earlier`: [prompt ids, written ids] of the request whose reply
        this one sends back, to find out which ids the server read for that reply."""
        nonlocal number
        number += 1
        name = "%02d_%s" % (number, label)
        print("agent %s" % name)
        stream = bool(body.get("stream"))
        prompt_info = chat_prompt(server, body)
        request, response, side = send(server, "/v1/chat/completions", body, stream=stream, keep_text=True)
        if stream:
            got = stream_message(stream_events(response["lines"]))
            message, finish, usage = got["message"], got["finish_reason"], got["usage"]
        else:
            choice = response["body"]["choices"][0]
            message, finish, usage = choice["message"], choice["finish_reason"], response["body"]["usage"]
        served = (usage or {}).get("prompt_tokens")
        prompt_info["count_matches_usage"] = served == prompt_info["token_count"]
        if earlier:
            # The reply of the earlier request is in this prompt. Read from its text it may give other ids than the
            # ones the model wrote; a server that still holds the conversation reads on from the model's own.
            end = max(i for i, s in enumerate(prompt_info["segments"]) if s["text"] == IM_END)
            rest = [t for s in prompt_info["segments"][end + 1:] for t in s["token_ids"]]
            kept = earlier[0] + earlier[1] + rest
            prompt_info["own_reply_count_matches_usage"] = served == len(kept)
            prompt_info["same_ids_with_the_models_own_reply"] = kept == prompt_info["token_ids"]
            if kept != prompt_info["token_ids"]:
                prompt_info["token_ids_with_the_models_own_reply"] = kept
        if not prompt_info["same_text_from_apply_template"] or not (
                prompt_info["count_matches_usage"] or prompt_info.get("own_reply_count_matches_usage")):
            problems.append("agent %s: derived prompt (%d tokens) is not the server's (%s tokens)"
                            % (name, prompt_info["token_count"], served))
        entry = {"name": name, "kind": "agent chat completion" + (", streamed" if stream else ""), "about": about,
                 "request": request, "response": response, "prompt": prompt_info,
                 "reply": {"message": message, "finish_reason": finish, "usage": usage}, "server_side": side}
        if body.get("logprobs"):
            entry["output"] = chat_output(server, logprob_answer(entry), vocab, body["reasoning_effort"] != "off",
                                          problems, "agent " + name)
        write(out_dir, "agent/%s.json" % name, entry)
        return entry

    for effort in ("off", "high"):
        call = one("%s_call" % effort, agent_body(model, first, effort),
                   "Turn 1: system prompt, two tools, user request. The reply is a tool call.")
        with_ids = one("%s_call_logprobs" % effort, agent_body(model, first, effort, logprobs=True),
                       "The same request with log-probabilities, which give the token ids of the reply.")
        one("%s_call_stream" % effort, agent_body(model, first, effort, stream=True),
            "The same request, streamed.")
        message = call["reply"]["message"]
        if not message.get("tool_calls"):
            problems.append("agent %s: turn 1 gave no tool call, so there is no turn 2" % effort)
            continue
        other = with_ids["reply"]["message"]
        if [c["function"] for c in other.get("tool_calls") or []] != [c["function"] for c in message["tool_calls"]] \
                or other.get("reasoning_content") != message.get("reasoning_content"):
            problems.append("agent %s: the reply with log-probabilities is not the reply without" % effort)
        back = {"role": "assistant", "content": message.get("content") or "", "tool_calls": message["tool_calls"]}
        if message.get("reasoning_content"):
            back["reasoning_content"] = message["reasoning_content"]
        second = first + [back, {"role": "tool", "tool_call_id": message["tool_calls"][0]["id"],
                                 "content": AGENT_TOOL_RESULT}]
        earlier = [with_ids["prompt"]["token_ids"], with_ids["output"]["token_ids"]]
        answer = one("%s_answer" % effort, agent_body(model, second, effort),
                     "Turn 2: the reply of turn 1 sent back as the client got it, then the tool's result. The reply "
                     "is the final answer.", earlier)
        if answer["reply"]["finish_reason"] != "stop" or answer["reply"]["message"].get("tool_calls"):
            problems.append("agent %s: turn 2 is not a final answer" % effort)
        one("%s_answer_logprobs" % effort, agent_body(model, second, effort, logprobs=True),
            "The same request with log-probabilities.", earlier)
        one("%s_answer_stream" % effort, agent_body(model, second, effort, stream=True),
            "The same request, streamed.", earlier)
    one("high_call_stream_logprobs", agent_body(model, first, "high", stream=True, logprobs=True),
        "Turn 1 with thinking, streamed, with log-probabilities: the shape of the chunks that carry them.")


# ---------------------------------------------------------------------------------------------------------------------
# --check: the stored requests again

VOLATILE = ("id", "created", "timings", "system_fingerprint", "cached_tokens")


def comparable(value):
    """A response without what differs between two runs of one request (ids, times, tokens reused), and its
    log-probabilities apart."""
    value = copy.deepcopy(value)
    numbers = []

    def walk(v):
        if isinstance(v, dict):
            for k in VOLATILE:
                v.pop(k, None)
            if "logprob" in v:
                numbers.append(v["logprob"])
                v["logprob"] = None
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)

    walk(value)
    return value, numbers


def differs(a, b, path=""):
    """Where two JSON values first differ, or None."""
    if type(a) is not type(b):
        return path or "/"
    if isinstance(a, dict):
        for k in list(a) + [k for k in b if k not in a]:
            if k not in a or k not in b:
                return path + "/" + k
            where = differs(a[k], b[k], path + "/" + k)
            if where:
                return where
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return "%s (lengths %d and %d)" % (path or "/", len(a), len(b))
        for n, (x, y) in enumerate(zip(a, b)):
            where = differs(x, y, "%s/%d" % (path, n))
            if where:
                return where
        return None
    return None if a == b else (path or "/")


def check(server, out_dir, sections, tolerance, report_path):
    """Sends every stored request again and compares. A line per file; returns the number of files that differ."""
    bad, report = 0, []

    def line(name, ok, text, **more):
        nonlocal bad
        bad += 0 if ok else 1
        print("%-46s %s %s" % (name, "same     " if ok else "DIFFERENT", text))
        report.append(dict({"file": name, "same": ok, "detail": text}, **more))

    def load(*parts):
        with open(os.path.join(out_dir, *parts), encoding="ascii") as f:
            return json.load(f)

    if "tokenize" in sections and os.path.exists(os.path.join(out_dir, "tokenize.json")):
        cases = load("tokenize.json")["cases"]
        wrong = [c["name"] for c in cases if server.tokens(c["text"], True) != c["tokens"]
                 or server.tokens(c["text"], False) != c["tokens_plain"]]
        line("tokenize.json", not wrong, "%d texts, %d with other ids %s" % (len(cases), len(wrong), wrong[:5]))
        big = load("tokenize_200kb.json")
        line("tokenize_200kb.json", server.tokens(big["text"], True) == big["tokens"], "%d tokens" % len(big["tokens"]))
    for folder, section in FOLDERS:
        if section not in sections or not os.path.isdir(os.path.join(out_dir, folder)):
            continue
        for file in sorted(os.listdir(os.path.join(out_dir, folder))):
            name = folder + "/" + file
            golden = load(folder, file)
            request = golden["request"]
            stream = bool(request["body"].get("stream"))
            running, before = server.activity()
            response = server.call(request["method"], request["path"], request["body"], stream=stream)
            others = running + server.activity()[1] - before - 1     # a difference may be another client's doing
            note = ", %d other requests meanwhile" % others if others else ""
            if response["status"] != golden["response"]["status"]:
                line(name, False, "HTTP %d, stored %d%s" % (response["status"], golden["response"]["status"], note),
                     other_requests=others)
                continue
            cached = None
            if stream:
                was, now = stream_events(golden["response"]["lines"]), stream_events(response["lines"])
                old, old_numbers = comparable(was)
                new, new_numbers = comparable(now)
                where = differs(old, new)
                if where:                    # the chunks may be cut elsewhere; what a client reads may still agree
                    same = differs(comparable(stream_message(was))[0], comparable(stream_message(now))[0]) is None
                    line(name, same, "chunks differ at %s; the message put together is %s%s"
                         % (where, "the same" if same else "different", note), other_requests=others)
                    continue
            else:
                body = body_of(response)
                old, old_numbers = comparable(golden["response"]["body"])
                new, new_numbers = comparable(body)
                where = differs(old, new)
                if where:
                    line(name, False, "first difference at %s%s" % (where, note), other_requests=others)
                    continue
                cached = ((body.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
            pieces = None
            if "stream" in golden:           # a raw completion: its streamed twin must give the same pieces again
                twin = golden["stream"]["request"]
                running, before = server.activity()
                again = server.call(twin["method"], twin["path"], twin["body"], stream=True)
                others += running + server.activity()[1] - before - 1
                note = ", %d other requests meanwhile" % others if others else ""
                was = raw_stream(golden["stream"]["response"]["lines"])
                if again["status"] != 200 or raw_stream(again["lines"]) != was:
                    line(name, False, "the streamed answer differs%s" % note, other_requests=others)
                    continue
                pieces = len(was["pieces"])
            worst = max([abs(x - y) for x, y in zip(old_numbers, new_numbers)] or [0.0])
            line(name, worst <= tolerance, "%d log-probabilities, largest difference %.6f%s%s%s"
                 % (len(old_numbers), worst, "" if cached is None else ", %d prompt tokens reused" % cached,
                    "" if pieces is None else ", streamed: the same %d pieces" % pieces, note),
                 logprobs=len(old_numbers), largest_difference=round(worst, 6), cached_tokens=cached,
                 other_requests=others, **({} if pieces is None else {"stream_pieces": pieces}))
    if report_path:
        with open(report_path, "w", encoding="ascii", newline="\n") as f:
            f.write(dump({"about": "Result of capture_basalt.py --check: every stored request sent again to the same "
                                   "server and compared with the stored answer (ids, times and reused-token counts "
                                   "apart). other_requests: requests of other clients the server counted while the "
                                   "file's request ran.",
                          "checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "tolerance": tolerance,
                          "sections": list(sections), "files_different": bad, "files": report}))
    return bad


# ---------------------------------------------------------------------------------------------------------------------
# --verify and --derive: the stored files without the server

class Tokenizer:
    """The checkpoint's tokenizer, written here from its rule so that --verify can confirm the stored ids without the
    server. A text is cut into pieces by a pattern; inside a piece the two neighbouring parts whose joined bytes have
    the lowest rank in tiktoken.model are joined, again and again, until no joined pair is in the vocabulary. With
    `special`, the text of a control token stands for that token. The pattern is the string the checkpoint's
    tokenization_qwen4.py assigns to pat_str; that file is parsed here, never run. The pattern's Unicode classes need
    the regex module."""

    def __init__(self, vocab, vocab_path):
        import regex
        with open(os.path.join(os.path.dirname(vocab_path), "tokenization_qwen4.py"), encoding="utf-8") as f:
            tree = ast.parse(f.read())
        pattern = next(ast.literal_eval(node.value) for node in ast.walk(tree) if isinstance(node, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == "pat_str" for t in node.targets))
        self.cut = regex.compile(pattern)
        self.ranks = vocab.by_bytes
        self.special = {text: i for i, text in vocab.special.items()}
        self.control = re.compile("|".join(re.escape(text) for text in sorted(self.special, key=len, reverse=True)))
        self.known = {}

    def piece(self, raw):
        ids = self.known.get(raw)
        if ids is None:
            parts = [raw[i:i + 1] for i in range(len(raw))]
            while len(parts) > 1:
                at = min(range(len(parts) - 1), key=lambda i: self.ranks.get(parts[i] + parts[i + 1], len(self.ranks)))
                if parts[at] + parts[at + 1] not in self.ranks:
                    break
                parts[at:at + 2] = [parts[at] + parts[at + 1]]
            ids = self.known[raw] = [self.ranks[p] for p in parts]
        return ids

    def plain(self, text):
        return [i for m in self.cut.finditer(text) for i in self.piece(m.group(0).encode("utf-8"))]

    def encode(self, text, special):
        if not special:
            return self.plain(text)
        ids, at = [], 0
        for m in self.control.finditer(text):
            ids += self.plain(text[at:m.start()]) + [self.special[m.group(0)]]
            at = m.end()
        return ids + self.plain(text[at:])


def derived_output(folder, entry, vocab, out_dir, problems):
    """The output part of a stored request file, computed again from the answer stored in the file: the rows of ids,
    log-probabilities and margins and the safe list (None: a file without). What a capture adds beyond that, such as
    the sums in score/ and copy/, is carried over from the stored part."""
    body, old = entry["request"]["body"], entry.get("output")
    if folder == "raw":
        if "stream" not in entry:               # a capture from before the streamed twin: nothing to compute it from
            return old
        out = raw_output(vocab, entry["response"]["body"], entry["stream"]["response"]["lines"],
                         old["token_ids_of_text"])
        twin, chat = os.path.join(out_dir, "chat", entry["name"] + ".json"), None
        if os.path.exists(twin):                # the chat request of the same case: one case has the same prompt
            with open(twin, encoding="ascii") as f:
                chat = json.load(f)
        out["safe"] = raw_safe(entry["prompt"]["token_ids"], out["token_ids"], chat)
        return out
    if not body.get("logprobs"):
        return None
    out = chat_output(None, logprob_answer(entry), vocab, body.get("reasoning_effort", "high") != "off", problems,
                      folder + " " + entry["name"], free_running=folder != "score")
    for key, value in (old or {}).items():
        out.setdefault(key, value)
    return out


def derive(out_dir, vocab, sections):
    """--derive: computes the output part of every stored request file again from the answer stored in it, and writes
    the files that change by it. No request is sent. For the files of an older capture, and after SAFE_MARGIN changed.
    Returns the number of problems."""
    problems, changed, seen = [], 0, 0
    for folder, section in FOLDERS:
        if section not in sections or not os.path.isdir(os.path.join(out_dir, folder)):
            continue
        for file in sorted(os.listdir(os.path.join(out_dir, folder))):
            with open(os.path.join(out_dir, folder, file), encoding="ascii", newline="") as f:
                text = f.read()
            entry = json.loads(text)
            out = derived_output(folder, entry, vocab, out_dir, problems)
            seen += 1
            if out is None:
                continue
            entry["output"] = out
            if dump(entry) != text:
                write(out_dir, folder + "/" + file, entry)
                changed += 1
    print("%d files read, %d written anew" % (seen, changed))
    for p in problems:
        print("PROBLEM: " + p)
    return len(problems)


def verify(out_dir, vocab, tok, sections):
    """--verify: the stored files against themselves, without the server. Per file one line with what was found.
    Checked: the file is ASCII JSON as this script writes it, not larger than MAX_FILE_BYTES and free of this user's
    and computer's names; the stored answer has the SHA-256 (and length) of the bytes received; the prompt is the
    chat format of the request, its ids are as many as the server counted, spell the prompt and are the tokenizer's
    ids of every segment (own tokenizer `tok`, None: not checked); the output rows, margins and safe lists are what
    the stored answer gives; an agent file's reply is what its answer or stream gives; the three ways of sending one
    agent request gave one reply. Returns the number of files with a problem."""
    bad = 0
    private = [w.lower() for w in private_words()]

    def line(name, problems, text):
        nonlocal bad
        bad += 1 if problems else 0
        print("%-42s %s %s" % (name, "PROBLEM" if problems else "ok     ", text))
        for p in problems[:8]:
            print("      " + p)

    def read(*parts):
        """A stored file's value, and what is wrong with the file as such."""
        with open(os.path.join(out_dir, *parts), "rb") as f:
            raw = f.read()
        problems = ["%d bytes: more than %d" % (len(raw), MAX_FILE_BYTES)] if len(raw) > MAX_FILE_BYTES else []
        text = raw.decode("ascii", "replace")
        if text.encode("ascii", "replace") != raw:
            problems.append("not ASCII")
        value = json.loads(text)
        if dump(value) != text:
            problems.append("not written as this script writes its files")
        problems += ["holds a private name (%d characters long)" % len(w) for w in private if w in text.lower()]
        return value, problems, len(raw)

    def spelled(text, special, ids, what, problems):
        """`ids` must spell `text` and be the tokenizer's ids of it."""
        if vocab.text_of(ids) != text:
            problems.append("%s: the ids do not spell the text" % what)
        elif tok is not None and tok.encode(text, special) != ids:
            problems.append("%s: not the tokenizer's ids of the text" % what)

    print("own tokenizer: %s" % ("every id is also compared with it" if tok
                                 else "none, the ids are only checked to spell their text"))
    if "server" in sections and os.path.exists(os.path.join(out_dir, "server.json")):
        value, problems, size = read("server.json")
        v = value["vocabulary"]
        if (v["tiktoken_model_sha256"], v["base_tokens"], v["size"]) != (vocab.sha256, vocab.base, vocab.size):
            problems.append("its vocabulary is not the tiktoken.model given")
        line("server.json", problems, "%d bytes, %d base and %d control tokens"
             % (size, vocab.base, len(vocab.special)))
    if "tokenize" in sections and os.path.exists(os.path.join(out_dir, "tokenize.json")):
        value, problems, size = read("tokenize.json")
        for c in value["cases"]:
            spelled(c["text"], True, c["tokens"], c["name"], problems)
            spelled(c["text"], False, c["tokens_plain"], c["name"] + ", plain", problems)
            if c["utf8_bytes"] != len(c["text"].encode("utf-8")) or not c["detokenize_gives_text"]:
                problems.append("%s: byte count or detokenize flag" % c["name"])
        line("tokenize.json", problems, "%d bytes, %d texts, %d tokens, each text both ways"
             % (size, len(value["cases"]), sum(len(c["tokens"]) for c in value["cases"])))
        value, problems, size = read("tokenize_200kb.json")
        raw = value["text"].encode("utf-8")
        spelled(value["text"], True, value["tokens"], "the text", problems)
        if (value["utf8_bytes"], value["characters"], value["token_count"], value["text_sha256"]) != (
                len(raw), len(value["text"]), len(value["tokens"]), hashlib.sha256(raw).hexdigest()):
            problems.append("a count or the SHA-256 of the text")
        line("tokenize_200kb.json", problems, "%d bytes, %d tokens" % (size, len(value["tokens"])))
    replies = {}                                # agent request without its ways of sending -> what came back
    for folder, section in FOLDERS:
        if section not in sections or not os.path.isdir(os.path.join(out_dir, folder)):
            continue
        for file in sorted(os.listdir(os.path.join(out_dir, folder))):
            entry, problems, size = read(folder, file)
            body, response, prompt = entry["request"]["body"], entry["response"], entry["prompt"]
            stream = "lines" in response
            if entry["request"]["method"] != "POST" or body.get("temperature") != 0 or response["status"] != 200:
                problems.append("not an answered greedy request")
            if stream:
                received = "".join(response["lines"]).encode("utf-8")
                got = stream_message(stream_events(response["lines"]))
                reply = {"message": got["message"], "finish_reason": got["finish_reason"], "usage": got["usage"]}
            else:
                received = json.dumps(response["body"], ensure_ascii=False).encode("utf-8")
                if "text" in response and response["text"].encode("utf-8") != received:
                    problems.append("response.text is not response.body")
                if dict(response["headers"]).get("Content-Length") != str(len(received)):
                    problems.append("the stored body has not the length the server sent")
                choice = response["body"]["choices"][0]
                reply = {"message": choice.get("message"), "finish_reason": choice["finish_reason"],
                         "usage": response["body"]["usage"]}
            if hashlib.sha256(received).hexdigest() != response["sha256"]:
                problems.append("the stored answer has not the SHA-256 of the bytes received")
            usage = reply["usage"] or {}
            if not (len(prompt["token_ids"]) == prompt["token_count"] == usage.get("prompt_tokens")) \
                    or not prompt["count_matches_usage"]:
                problems.append("prompt: not as many ids as the server counted")
            if folder == "raw":
                spelled(body["prompt"], True, prompt["token_ids"], "prompt", problems)
            else:
                segments = render_chat(body["messages"], body.get("tools"), body.get("reasoning_effort", "high"))
                if [[s["special"], s["text"]] for s in prompt["segments"]] != segments \
                        or "".join(s[1] for s in segments) != prompt["text"] \
                        or not prompt["same_text_from_apply_template"]:
                    problems.append("prompt: not the chat format of the request")
                if [t for s in prompt["segments"] for t in s["token_ids"]] != prompt["token_ids"]:
                    problems.append("prompt: the segments' ids are not the prompt's")
                for s in prompt["segments"]:
                    spelled(s["text"], s["special"], s["token_ids"], "prompt segment %r" % s["text"][:20], problems)
            if folder == "agent":
                if entry["reply"] != reply:
                    problems.append("reply: not what the stored answer gives")
                calls = [[c["function"]["name"], json.loads(c["function"]["arguments"])]
                         for c in reply["message"].get("tool_calls") or []]
                key = json.dumps([body["messages"], body["reasoning_effort"]], sort_keys=True)
                replies.setdefault(key, []).append([
                    reply["message"].get("reasoning_content") or "", reply["message"].get("content") or "", calls,
                    reply["finish_reason"], usage.get("completion_tokens"), (entry.get("output") or {}).get("token_ids")])
            try:
                out = derived_output(folder, entry, vocab, out_dir, problems)
            except (RuntimeError, KeyError) as e:
                out = None
                problems.append("output: %s" % e)
            old = entry.get("output")
            if out != old:
                problems.append("output: not what the stored answer gives")
            text = "%d bytes, prompt %d ids" % (size, prompt["token_count"])
            if old:
                ids = old.get("token_ids")
                if folder == "raw":
                    spelled(old["text"], False, old["token_ids_of_text"], "the reply", problems)
                    if ids is None or vocab.text_of(ids) != old["text"] or not old.get("count_matches_usage") \
                            or not old.get("stream_gives_the_same_reply") or not old.get("length_matches_usage"):
                        problems.append("output: no written ids from the streamed answer, or not the plain one's")
                elif not old["count_matches_usage"] or not old["ids_spell_the_reply"]:
                    problems.append("output: the ids are not what the server counted or wrote")
                safe = old.get("safe") or {}
                if folder != "score" and safe.get("expected_is_written") is False:
                    problems.append("output: a written token is not the most likely one")
                text += ", %s written" % ("no ids" if ids is None else "%d" % len(ids))
                if safe.get("positions") is None:
                    text += ", no safe list (no log-probabilities)"
                else:
                    text += ", %d of %d steps safe" % (safe["count"], safe["steps_with_logprob"])
                    text += ", greedy prefix %d" % safe["greedy_prefix"] if "greedy_prefix" in safe \
                        else " (forced text)"
            side = [entry["server_side"]] + ([entry["stream"]["server_side"]] if "stream" in entry else [])
            if any(s["other_requests_running_at_start"] or s["other_requests_meanwhile"] for s in side):
                text += "; ANOTHER CLIENT'S REQUEST RAN MEANWHILE"
            line(folder + "/" + file, problems, text)
    if replies:
        problems = []
        for group in replies.values():
            ids = [g[5] for g in group if g[5]]
            if any(g[:5] != group[0][:5] for g in group) or any(i != ids[0] for i in ids):
                problems.append("one request gave different replies, depending on how it was sent: %r"
                                % (group[0][1] or group[0][2],))
        line("agent/", problems, "%d requests are %d different ones, each with one reply however sent"
             % (sum(len(g) for g in replies.values()), len(replies)))
    return bad


# ---------------------------------------------------------------------------------------------------------------------

def main():
    global SALT, CASE
    golden = os.path.join(REPO, "tests", "golden", "basalt")
    ap = argparse.ArgumentParser(description="Capture or check the Basalt goldens of tests/golden/basalt.")
    ap.add_argument("--base", default="http://127.0.0.1:8085", help="the Basalt server")
    ap.add_argument("--out", default=golden, help="folder of the golden files")
    ap.add_argument("--docs", default=os.path.join("~", "basalt-0.7.1", "docs"),
                    help="Basalt's docs folder: the text of the long prompts")
    ap.add_argument("--vocab", default=os.path.join("~", "Documents", "LLM", "RadixArk-Qwen4-35B-A3B-NVFP4", "tiktoken.model"),
                    help="the checkpoint's tiktoken.model: token bytes to ids")
    ap.add_argument("--only", default=",".join(SECTIONS), help="sections, comma separated: " + ", ".join(SECTIONS))
    ap.add_argument("--case", default="", help="greedy, score and copy: only the cases whose name holds this text")
    ap.add_argument("--check", action="store_true", help="send the stored requests again and compare")
    ap.add_argument("--verify", action="store_true",
                    help="check the stored files against themselves and the tokenizer's rule; sends nothing")
    ap.add_argument("--derive", action="store_true",
                    help="compute the output rows and safe lists of the stored files again from their stored "
                         "answers; sends nothing")
    ap.add_argument("--tolerance", type=float, default=0.0, help="--check: accepted difference of a log-probability")
    ap.add_argument("--report", default="", help="--check: also write the result to this JSON file")
    ap.add_argument("--salt", default="", help="trial run: text put in front of every prompt; needs its own --out")
    args = ap.parse_args()
    sections = [s for s in args.only.split(",") if s]
    unknown = [s for s in sections if s not in SECTIONS]
    if unknown:
        ap.error("unknown section %s" % unknown)
    if args.salt and os.path.abspath(args.out) == os.path.abspath(golden):
        ap.error("--salt is for trial runs: give another --out")
    SALT, CASE = args.salt, args.case
    if args.verify or args.derive:              # both work on the stored files alone
        with open(os.path.join(args.out, "server.json"), encoding="ascii") as f:
            vocab = Vocab(os.path.expanduser(args.vocab), special=json.load(f)["control_tokens"])
        bad = derive(args.out, vocab, sections) if args.derive else 0
        if args.verify:
            try:
                tok = Tokenizer(vocab, os.path.expanduser(args.vocab))
            except (ImportError, OSError, StopIteration, SyntaxError, ValueError) as e:
                print("no own tokenizer (%s: %s)" % (type(e).__name__, e))
                tok = None
            bad += verify(args.out, vocab, tok, sections)
            print("%d files with a problem" % bad)
        return 1 if bad else 0
    server = Server(args.base)
    start = time.monotonic()
    if args.check:
        bad = check(server, args.out, sections, args.tolerance, args.report)
        print("%d requests, %.1f s in requests, %.1f s in all; %d files differ"
              % (server.calls, server.seconds, time.monotonic() - start, bad))
        return 1 if bad else 0
    problems = []
    vocab = Vocab(os.path.expanduser(args.vocab), server)
    print("vocabulary: %d base tokens, %d control tokens" % (vocab.base, len(vocab.special)))
    if "server" in sections:
        write(args.out, "server.json", server_facts(server, vocab))
    if "tokenize" in sections:
        capture_tokenize(server, vocab, args.out, problems)
    if "greedy" in sections:
        capture_greedy(server, vocab, os.path.expanduser(args.docs), args.out, problems)
    if "score" in sections:
        capture_score(server, vocab, args.out, problems)
    if "copy" in sections:
        capture_copy(server, vocab, args.out, problems)
    if "agent" in sections:
        capture_agent(server, vocab, args.out, problems)
    print("%d requests, %.1f s in requests, %.1f s in all" % (server.calls, server.seconds, time.monotonic() - start))
    for p in problems:
        print("PROBLEM: " + p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
