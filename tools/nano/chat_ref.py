"""Reference prompt encoder for Mistral 5 Nano (tokenizer v15), written from 11-chat.md.

A slow second implementation of the request -> token ids rules (mistral-common's InstructRequestNormalizerV15 and
InstructTokenizerV15 as read, text only) and a reply parser, used to compute the worked examples of 11-chat.md and to
check a C++ port. Uses tekken_ref.py for the text. Run with -I:

  python -I chat_ref.py [--tekken PATH] [--examples OUT.json]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tekken_ref as T  # noqa: E402

EFFORTS = ("low", "high", "max")
JSON_OBJECT_SCHEMA = {"anyOf": [{"type": "object"}, {"type": "array"}]}


class RequestError(Exception):
    pass


# ---------------------------------------------------------------- request -> messages

def _parts(content):
    """OpenAI content -> list of ('text', str) / ('think', str, closed) parts; None and '' -> []."""
    if content is None:
        return []
    if isinstance(content, str):
        return [("text", content)] if content else []
    out = []
    for p in content:
        t = p.get("type")
        if t == "text":
            if p.get("text"):
                out.append(("text", p["text"]))
        elif t == "thinking":
            out.append(("think", p["thinking"], p.get("closed", True)))
        else:
            raise RequestError(f"part type {t!r} not handled by this reference (images are left out)")
    return out


def _join(groups):
    """Text of one message's parts joined with "", of different messages with "\n\n"; other parts split text."""
    out, cur = [], []
    for parts in groups:
        new_msg = bool(cur)
        for p in parts:
            if p[0] == "text":
                cur.append(("\n\n" if new_msg and cur else "") + p[1])   # nothing to join after a think part
                new_msg = False
            else:
                if cur:
                    out.append(("text", "".join(cur)))
                    cur = []
                out.append(p)
    if cur:
        out.append(("text", "".join(cur)))
    return out


def _norm_args(a):
    if a is None or a == "":
        a = "{}"
    if not isinstance(a, str):
        a = json.dumps(a)
    try:
        v = json.loads(a)
    except ValueError:
        return a                              # not JSON: dumped later as a JSON string
    return v


def normalize(messages):
    """Groups of consecutive same-role messages -> one message each (system and tool messages stay one each)."""
    out = []
    i = 0
    latest_call_ids = []
    while i < len(messages):
        role = messages[i]["role"]
        if role == "developer":
            role = "system"
        j = i
        group = []
        while j < len(messages) and (messages[j]["role"] if messages[j]["role"] != "developer" else "system") == role:
            group.append(messages[j])
            j += 1
        if role == "system":
            for m in group:
                out.append({"role": "system", "parts": _join([_parts(m.get("content"))])})
        elif role == "user":
            out.append({"role": "user", "parts": _join([_parts(m.get("content")) for m in group])})
        elif role == "assistant":
            groups, calls = [], []
            for m in group:
                parts = _parts(m.get("content"))
                think = m.get("reasoning_content")
                if think is None:
                    think = m.get("reasoning")
                if think:
                    parts = [("think", think, True)] + parts
                groups.append(parts)
                for c in m.get("tool_calls") or []:
                    f = c["function"]
                    calls.append({"id": c.get("id"), "name": f["name"], "args": _norm_args(f.get("arguments"))})
            out.append({"role": "assistant", "parts": _join(groups), "calls": calls,
                        "prefix": any(m.get("prefix") for m in group)})
            latest_call_ids.extend(c["id"] for c in calls)
        elif role == "tool":
            res = [{"role": "tool", "id": m.get("tool_call_id"), "parts": _join([_parts(m.get("content"))]),
                    "order": k} for k, m in enumerate(group)]
            pos = {cid: k for k, cid in enumerate(latest_call_ids)}
            res.sort(key=lambda r: (pos.get(r["id"], float("inf")), r["order"]))
            out.extend(res)
            latest_call_ids = []
        else:
            raise RequestError(f"role {role!r}")
        i = j
    return out


def settings_json(reasoning_effort=None, response_format=None):
    effort = reasoning_effort or "high"
    if effort not in EFFORTS:
        raise RequestError(f"reasoning_effort should be one of {list(EFFORTS)}")
    s = {"reasoning_effort": effort}
    rf = (response_format or {}).get("type", "text")
    if rf == "json_object":
        s["json_schema"] = JSON_OBJECT_SCHEMA
    elif rf == "json_schema":
        s["json_schema"] = response_format["json_schema"]["schema"]
    return json.dumps({k: s[k] for k in sorted(s)}, ensure_ascii=False)


def tools_json(tools):
    shown = []
    for t in tools:
        f = t["function"]
        shown.append({"type": t.get("type", "function"),
                      "function": {"name": f["name"],
                                   "description": f.get("description") or "",
                                   "parameters": f.get("parameters") if f.get("parameters") is not None else {}}})
    return json.dumps(shown, ensure_ascii=False)


# ---------------------------------------------------------------- messages -> segments -> ids

def segments(messages, tools=None, reasoning_effort=None, response_format=None):
    """List of (kind, value): ('S', special name) or ('D', text tokenized on its own)."""
    msgs = normalize(messages)
    seg = [("S", "<s>")]
    first_user = True
    for m in msgs:
        r = m["role"]
        if r == "system":
            seg.append(("S", "[SYSTEM_PROMPT]"))
            seg += [("D", p[1]) for p in m["parts"]]
            seg.append(("S", "[/SYSTEM_PROMPT]"))
        elif r == "user":
            if first_user:
                first_user = False
                if tools:
                    seg += [("S", "[AVAILABLE_TOOLS]"), ("D", tools_json(tools)), ("S", "[/AVAILABLE_TOOLS]")]
                seg += [("S", "[MODEL_SETTINGS]"), ("D", settings_json(reasoning_effort, response_format)),
                        ("S", "[/MODEL_SETTINGS]")]
            seg.append(("S", "[INST]"))
            seg += [("D", p[1]) for p in m["parts"]]
            seg.append(("S", "[/INST]"))
        elif r == "assistant":
            for p in m["parts"]:
                if p[0] == "text":
                    seg.append(("D", p[1].rstrip(" ") if m["prefix"] else p[1]))
                else:
                    seg += [("S", "[THINK]"), ("D", p[1])] + ([("S", "[/THINK]")] if p[2] else [])
            for c in m["calls"]:
                seg += [("S", "[TOOL_CALLS]"), ("D", c["name"]), ("S", "[ARGS]"),
                        ("D", json.dumps(c["args"], ensure_ascii=False))]
            if not m["prefix"]:
                seg.append(("S", "</s>"))
        elif r == "tool":
            seg.append(("S", "[TOOL_RESULTS]"))
            seg += [("D", p[1]) for p in m["parts"]]
            seg.append(("S", "[/TOOL_RESULTS]"))
    return [s for s in seg if not (s[0] == "D" and s[1] == "")]


def to_ids(tk, segs):
    ids = []
    for kind, v in segs:
        if kind == "S":
            ids.append(tk.special_ids[v])
        else:
            ids.extend(T.encode(tk, v))
    return ids


def to_text(segs):
    return "".join(v for _, v in segs)


# ---------------------------------------------------------------- reply parser (non-streaming form of 11-chat.md 4)

def parse_reply(tk, ids):
    """Reply ids -> reasoning, content, tool calls, finish reason (the rules of 11-chat.md section 4)."""
    sid = tk.special_ids
    THINK, END_THINK, CALLS, ARGS, EOS = (sid[n] for n in ("[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "</s>"))
    # (state, marker) -> new state; a marker with no entry is ordinary text in the current state
    trans = {("content", THINK): "reasoning", ("reasoning", THINK): "reasoning",
             ("reasoning", END_THINK): "content", ("content", END_THINK): "content",
             ("content", CALLS): "name", ("reasoning", CALLS): "name", ("args", CALLS): "name",
             ("name", ARGS): "args"}
    state = "content"
    content, reasoning, calls = bytearray(), bytearray(), []
    pieces = []                                   # (target bytearray) per text run, decoded per run
    finish = "length"

    def sink():
        if state == "content":
            return content
        if state == "reasoning":
            return reasoning
        return calls[-1][state]

    runs = []                                     # [target, bytes] runs; a marker ends a run
    def add(b):
        t = sink()
        if runs and runs[-1][0] is t:
            runs[-1][1].extend(b)
        else:
            runs.append([t, bytearray(b)])

    for i in ids:
        if i == EOS:
            finish = "stop"
            break
        if i in (THINK, END_THINK, CALLS, ARGS):
            nxt = trans.get((state, i))
            if nxt is None:
                add(tk.special_names[i].encode())
                continue
            if i == CALLS:
                calls.append({"name": bytearray(), "args": bytearray()})
            state = nxt
            runs.append([None, bytearray()])      # a marker always ends the text run before it
            continue
        if i < tk.n_special:                      # any other control token is dropped
            continue
        b = T.token_bytes(tk, i)
        if state == "name" and b"{" in b:         # name{args} without [ARGS]: the brace starts the arguments
            k = b.index(b"{")
            add(b[:k])
            state = "args"
            add(b[k:])
            continue
        add(b)
    # decode each run on its own (a character cut by a marker becomes U+FFFD), then join per target
    text = {}
    for t, b in runs:
        if t is not None:
            text.setdefault(id(t), []).append(bytes(b).decode("utf-8", "replace"))
    get = lambda t: "".join(text.get(id(t), []))
    out_calls = []
    for c in calls:
        raw = get(c["args"]).strip()
        if not raw:
            args = "{}"
        else:
            try:
                _, end = json.JSONDecoder().raw_decode(raw)
                args = raw[:end]
            except ValueError:
                args = raw
        out_calls.append({"name": get(c["name"]).strip(), "arguments": args})
    content_s = get(content)
    if out_calls:
        content_s = content_s.strip()
        if finish == "stop":
            finish = "tool_calls"
    return {"reasoning": get(reasoning).rstrip() or None, "content": content_s or None,
            "tool_calls": out_calls, "finish_reason": finish}


# ---------------------------------------------------------------- worked examples

WEATHER_TOOL = {"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}

EXAMPLES = [
    ("1 single user turn, default effort", dict(
        messages=[{"role": "user", "content": "How many primes are there below 100?"}]),
     ["[THINK]", "Count them: 2, 3, 5, 7, ... there are 25.", "[/THINK]", "There are 25 primes below 100.", "</s>"]),
    ("2 system prompt, low effort, no thinking in the reply", dict(
        messages=[{"role": "system", "content": "You are a terse assistant."},
                  {"role": "user", "content": "Say hi."}],
        reasoning_effort="low"),
     ["Hi.", "</s>"]),
    ("3 multi-turn, past thinking sent back as reasoning_content", dict(
        messages=[{"role": "user", "content": "What is 2+2?"},
                  {"role": "assistant", "reasoning_content": "Simple sum.", "content": "4"},
                  {"role": "user", "content": "And times 3?"}],
        reasoning_effort="max"),
     None),
    ("4 tools: call, result, final answer", dict(
        messages=[{"role": "user", "content": "Weather in Paris?"},
                  {"role": "assistant", "content": None, "reasoning_content": "Use the tool.",
                   "tool_calls": [{"id": "call_abcdef123", "type": "function",
                                   "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]},
                  {"role": "tool", "tool_call_id": "call_abcdef123", "content": "Sunny, 22\u00b0C"}],
        tools=[WEATHER_TOOL]),
     ["The weather in Paris is sunny, 22\u00b0C.", "</s>"]),
    ("5 two calls in one turn, results sent in the other order", dict(
        messages=[{"role": "system", "content": "Answer in English."},
                  {"role": "user", "content": "Paris and Rome?"},
                  {"role": "assistant", "content": "Checking both.",
                   "tool_calls": [{"id": "aaaaaaaaa", "function": {"name": "get_weather",
                                                                  "arguments": {"city": "Paris"}}},
                                  {"id": "bbbbbbbbb", "function": {"name": "get_weather",
                                                                  "arguments": "{\"city\": \"Rome\"}"}}]},
                  {"role": "tool", "tool_call_id": "bbbbbbbbb", "content": "Rain"},
                  {"role": "tool", "tool_call_id": "aaaaaaaaa", "content": "Sun"}],
        tools=[WEATHER_TOOL]),
     None),
    ("6 consecutive user messages merged, JSON response format", dict(
        messages=[{"role": "user", "content": "First part."},
                  {"role": "user", "content": [{"type": "text", "text": "Second "}, {"type": "text", "text": "part."}]}],
        response_format={"type": "json_object"}),
     None),
]


PARSE_CASES = [
    ("think, then a call", ["[THINK]", "Use the tool.", "[/THINK]", "[TOOL_CALLS]", "get_weather", "[ARGS]",
                            '{"city": "Paris"}', "</s>"]),
    ("text, two calls", ["Checking both.", "[TOOL_CALLS]", "get_weather", "[ARGS]", '{"city": "Paris"}',
                         "[TOOL_CALLS]", "get_weather", "[ARGS]", '{"city": "Rome"}', "</s>"]),
    ("call straight from the thinking", ["[THINK]", "need data ", "[TOOL_CALLS]", "get_weather", "[ARGS]",
                                         '{"city": "Oslo"} trailing', "</s>"]),
    ("text around a think block", ["Before\n", "[THINK]", "r", "[/THINK]", "\nAfter", "</s>"]),
    ("stray end of thinking, [ARGS] outside a call", ["[/THINK]", "x ", "[ARGS]", " y", "</s>"]),
    ("name{args} without [ARGS]", ["[TOOL_CALLS]", 'get_weather{"city": "Nice"}', "</s>"]),
    ("cut by the token limit", ["[THINK]", "long thought   "]),
    ("marker text written as ordinary tokens", ['[TOOL_CALLS]get_weather[ARGS]{"city": "X"}', "</s>"]),
]


def run_parse_cases(tk):
    res = []
    for title, parts in PARSE_CASES:
        ids = []
        for r in parts:
            ids += [tk.special_ids[r]] if r in tk.special_ids else T.encode(tk, r)
        out = parse_reply(tk, ids)
        res.append({"title": title, "reply": "".join(parts), "ids": ids, "parsed": out})
        print(f"{title}: {''.join(parts)!r}\n   {out}")
    return res


def show(tk, segs):
    rows = []
    for kind, v in segs:
        if kind == "S":
            rows.append((v, [tk.special_ids[v]]))
        else:
            rows.append((v, T.encode(tk, v)))
    return rows


def run_examples(tk, path):
    res = []
    for title, req, reply in EXAMPLES:
        segs = segments(**req)
        ex = {"title": title, "request": req, "text": to_text(segs),
              "segments": [{"kind": k, "text": t, "ids": i} for (k, t), (_, i) in zip(segs, show(tk, segs))],
              "ids": to_ids(tk, segs)}
        if reply:
            rids = []
            for r in reply:
                rids += [tk.special_ids[r]] if r in tk.special_ids else T.encode(tk, r)
            ex["reply"] = {"text": "".join(reply), "ids": rids, "parsed": parse_reply(tk, rids)}
        res.append(ex)
        print("=" * 100)
        print(title)
        print(ex["text"])
        for s in ex["segments"]:
            print(f"  {s['kind']} {s['text']!r:60.60} {s['ids']}")
        if reply:
            print("  reply:", ex["reply"]["text"])
            print("  reply ids:", ex["reply"]["ids"])
            print("  parsed:", ex["reply"]["parsed"])
    parse = run_parse_cases(tk)
    if path:
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump({"prompts": res, "replies": parse}, f, ensure_ascii=False, indent=1)
        print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tekken", default=T.DEFAULT_TEKKEN)
    ap.add_argument("--examples", help="write the worked examples to this JSON file")
    a = ap.parse_args()
    tk = T.Tekken(a.tekken)
    run_examples(tk, a.examples)
    return 0


if __name__ == "__main__":
    sys.exit(main())
