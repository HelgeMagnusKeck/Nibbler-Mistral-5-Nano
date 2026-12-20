"""Generated cases for chat_tests: random chat requests rendered by tools/nano/chat_ref.py (the Python reading of
mistral-common's v15 rules) and random model replies parsed by it, written to cases.json for the C++ encoder and
parser to match. Only requests both sides accept are generated (see README for the encoder's deliberate differences).

  python -I gen_cases.py [--tekken PATH] [--prompts N] [--replies N] [--out cases.json]
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "tools" / "nano"))
import chat_ref as C  # noqa: E402
import tekken_ref as T  # noqa: E402

# Text pieces: plain words, white space of every kind Python strips, control-token names (ordinary text in a
# prompt), digits, code, scripts with case, marks and emoji.
WORDS = ["hello", " world", "The", " quick", " brown", "fox", " ", "  ", "   ", "\n", "\n\n", "\t", " \n ", "\r\n",
         "[INST]", "<s>", "</s>", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "<SPECIAL_500>", "café", " naïve",
         "日本語", "の", "😀", "👍🏽", "Straße", "123", " 4567", "1234567", "x=1;", "def f():", "    return 2",
         '{"a": 1}', "…", "\u00a0", "\u2028", "\u3000", "\x1c", "ÆØÅ", "ПРИВЕТ", "привет", "ʕ", "'s", "'LL", "a.b",
         "--", "///", "\\", '"', "{", "}", "[", "]", "e\u0301", "ﬁ", "Ⅻ", "٣", "मराठी", "a" * 40, " " * 20, "\n" * 5]

JSON_SNIPPETS = ['{"city": "Paris"}', '{"a": [1, 2, {"b": "}"}]}', '"str"', "[1,2]", "123", "-1.5e3x", "true", "nul",
                 '{"a": "\\"}"}', '{"x": 1', "}", "{", "  ", "\n", '{"k": "\\u00e9\\ud83d\\ude00"}', '{"a": "x\ny"}',
                 '{"a" 1}', "[[[]]]", "0012", "-", "1.5e", "false ok", '{"z": null}  {"y": 2}', '{"n": -0.0}',
                 '{"e": 1E5, "f": 2.50}', '{"u": "é", "v": "\\t"}', '{"deep": {"er": {"est": [true, false, null]}}}']


def text(r, lo=0, hi=10):
    return "".join(r.choice(WORDS) for _ in range(r.randint(lo, hi)))


def content(r, nonempty=False):
    k = r.random()
    if k < 0.08 and not nonempty:
        return None
    if k < 0.12 and not nonempty:
        return ""
    if k < 0.7:
        return text(r, 1, 12)
    parts = []
    for _ in range(r.randint(1, 3)):
        parts.append({"type": "text", "text": text(r, 0, 6) if r.random() < 0.85 else ""})
    return parts


def args_value(r):
    k = r.random()
    if k < 0.15:
        return None
    if k < 0.22:
        return ""
    if k < 0.45:
        return {"city": text(r, 1, 3), "n": r.randint(-5, 10**12), "f": r.choice([1.5, 2.0, 1e-7, 1e16, -0.0]),
                "list": [r.random() < 0.5, None, text(r, 0, 2)], "nested": {"é": "ü", "": []}}
    if k < 0.75:
        return json.dumps({"q": text(r, 0, 4), "k": r.randint(0, 99), "x": [1, 2.5, "3"]},
                          separators=r.choice([(",", ":"), (", ", ": ")]), ensure_ascii=r.random() < 0.5)
    if k < 0.85:
        return r.choice(['{"b":1,"a":[1.0,2e3,1E-2]}', '[1, "two"]', '"just a string"', "42", "true", "null",
                         '{"a": 1, "a": 2}', '{"c":"\\u00e9\\ud83d\\ude00"}'])
    return r.choice(["not json", "{broken", "{'single': 'quotes'}", text(r, 1, 4)])


def make_request(r, with_tools):
    n = r.randint(1, 9)
    msgs = []
    pending = []                                  # call ids of the latest assistant run
    for i in range(n):
        role = r.choices(["user", "assistant", "tool", "system", "developer"], [35, 28, 20, 12, 5])[0]
        if role in ("system", "developer"):
            msgs.append({"role": role, "content": content(r)})
        elif role == "user":
            msgs.append({"role": "user", "content": content(r)})
        elif role == "assistant":
            m = {"role": "assistant"}
            c = content(r)
            think_field = r.random() < 0.4
            if think_field:
                t = text(r, 0, 6)
                f = r.random()
                if f < 0.45:
                    m["reasoning_content"] = t
                elif f < 0.9:
                    m["reasoning"] = t
                else:
                    m["reasoning_content"] = m["reasoning"] = t
            elif isinstance(c, list) and r.random() < 0.5:
                c.insert(r.randint(0, len(c)), {"type": "thinking", "thinking": text(r, 0, 5),
                                                **({"closed": r.random() < 0.7} if r.random() < 0.6 else {})})
            m["content"] = c
            if r.random() < 0.45:
                calls = []
                for _ in range(r.randint(1, 3)):
                    cid = f"c{r.randint(0, 6)}" if r.random() < 0.9 else None
                    call = {"function": {"name": r.choice(["get_weather", "read_file", "x", "run-cmd_2"])}}
                    a = args_value(r)
                    if a is not None or r.random() < 0.5:
                        call["function"]["arguments"] = a
                    if cid is not None:
                        call["id"] = cid
                    if r.random() < 0.5:
                        call["type"] = "function"
                    calls.append(call)
                    pending.append(cid)
                m["tool_calls"] = calls
            msgs.append(m)
        else:
            known = [c for c in pending if c is not None]
            m = {"role": "tool", "content": content(r)}
            if known and r.random() < 0.85:
                m["tool_call_id"] = r.choice(known)
            elif r.random() < 0.7:
                m["tool_call_id"] = f"unknown{r.randint(0, 3)}"
            msgs.append(m)
    # A last assistant message is continued: one message of its own (not merged into a run), a plain string, no calls,
    # marked prefix (the C++ encoder marks it itself; chat_ref needs the flag).
    if msgs[-1]["role"] == "assistant":
        last = msgs.pop()
        if msgs and msgs[-1]["role"] == "assistant":
            msgs.append({"role": "user", "content": text(r, 1, 4)})
        last.pop("tool_calls", None)
        if not isinstance(last.get("content"), str):
            last["content"] = text(r, 0, 5)
        last["content"] += r.choice(["", " ", "   ", " \n ", "\t "])
        last["prefix"] = True
        msgs.append(last)
    req = {"messages": msgs}
    if with_tools:
        tools = []
        for name in r.sample(["get_weather", "read_file", "x", "run-cmd_2"], r.randint(1, 4)):
            f = {"name": name}
            if r.random() < 0.8:
                f["description"] = text(r, 0, 6)
            if r.random() < 0.8:
                f["parameters"] = {"type": "object", "properties": {"p": {"type": "string", "description": text(r, 0, 3)},
                                                                     "z": {"enum": [1, 2.5, "é"]}},
                                   "required": ["p"]}
            if r.random() < 0.2:
                f["strict"] = True
            tools.append({"type": "function", "function": f})
        req["tools"] = tools
    if r.random() < 0.6:
        req["reasoning_effort"] = r.choice(["low", "high", "max"])
    k = r.random()
    if k < 0.1:
        req["response_format"] = {"type": "text"}
    elif k < 0.2:
        req["response_format"] = {"type": "json_object"}
    elif k < 0.3:
        req["response_format"] = {"type": "json_schema", "json_schema": {"name": "out", "strict": True, "schema": {
            "type": "object", "properties": {"zeta": {"type": "string"}, "alpha": {"type": "number"}}}}}
    return req


def render(tk, req):
    segs = C.segments(req["messages"], tools=req.get("tools"), reasoning_effort=req.get("reasoning_effort"),
                      response_format=req.get("response_format"))
    ids = C.to_ids(tk, segs)
    return {"request": req, "text": C.to_text(segs), "ids": ids,
            "segs": [[1 if k == "S" else 0, len(v.encode("utf-8"))] for k, v in segs]}


MARKERS = ["[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]"]


def make_reply(r, tk):
    ids = []
    for _ in range(r.randint(1, 14)):
        k = r.random()
        if k < 0.3:
            ids.append(tk.special_ids[r.choice(MARKERS)])
        elif k < 0.34:
            ids.append(r.choice([0, 1, 3, 4, 5, 17, 33, 36, 999]))      # dropped control tokens
        elif k < 0.42:
            ids += [1000 + b for b in r.choice(["€", "😀", "é", "日"]).encode("utf-8")[: r.randint(1, 3)]]
        elif k < 0.45:
            ids.append(1000 + r.randint(0x80, 0xFF))                    # a stray byte
        elif k < 0.65:
            ids += T.encode(tk, r.choice(JSON_SNIPPETS))
        elif k < 0.72:
            ids += T.encode(tk, r.choice(["get_weather", " read_file ", "x", "name{\"k\": 1}", "f {}"]))
        else:
            ids += T.encode(tk, text(r, 1, 4))
    eos = r.random() < 0.75
    if eos:
        ids.append(tk.special_ids["</s>"])
        if r.random() < 0.1:
            ids += T.encode(tk, "after the end")
    return {"ids": ids, "cap": not eos, "parsed": C.parse_reply(tk, ids)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tekken", default=T.DEFAULT_TEKKEN)
    ap.add_argument("--prompts", type=int, default=400)
    ap.add_argument("--replies", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=15)
    ap.add_argument("--out", default=str(HERE / "cases.json"))
    a = ap.parse_args()
    t0 = time.time()
    tk = T.Tekken(a.tekken)
    r = random.Random(a.seed)
    prompts = [render(tk, make_request(r, r.random() < 0.5)) for _ in range(a.prompts)]
    replies = [make_reply(r, tk) for _ in range(a.replies)]
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"generator": "tests/chat/gen_cases.py", "seed": a.seed, "prompts": prompts, "replies": replies}, f,
                  ensure_ascii=False, separators=(",", ":"))
    n_ids = sum(len(p["ids"]) for p in prompts)
    print(f"{len(prompts)} prompts ({n_ids} tokens), {len(replies)} replies "
          f"({sum(len(x['ids']) for x in replies)} tokens, {sum(bool(x['parsed']['tool_calls']) for x in replies)} "
          f"with calls) -> {a.out}, {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
