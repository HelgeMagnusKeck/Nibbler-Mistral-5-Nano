# Prose writing speed: six non-code tasks sent to an OpenAI-compatible server the way the Nibbler App's benchmark
# sends its coding tasks (same body, thinking off, one at a time); speeds from the server's own timings. Used for the
# 2026-12-17 prose comparison with Basalt and llama.cpp (BENCHMARKS.md). Takes about 25 s on Nibbler.
#   python -I tools\prosebench.py [port, default 8085] [out.json: every answer in full, its speed and drafts taken]
import json, sys, time, urllib.request

sys.stdout.reconfigure(encoding="utf-8")

port = int(sys.argv[1]) if len(sys.argv) > 1 else 8085
out = sys.argv[2] if len(sys.argv) > 2 else None

SOURCE = """The harbour town woke slowly that morning. Fog lay over the water like a sheet left on a bed, and the
fishing boats, which should have been out an hour before, still knocked against the pier. Marta walked down the
hill with her hands in her coat pockets, past the bakery where the windows were already steamed, past the closed
chandlery and the bench where old Pieter sat every day unless it rained. He was not there. She noticed it the way
you notice a clock that has stopped: not at once, but with a growing sense that something in the room is wrong.
At the end of the pier the harbour master stood with a cup of coffee that had gone cold in his hand. He told her the
radio had been silent since midnight, that the lighthouse on the point had not answered, and that nobody wanted
to be the first to take a boat out into fog that thick. Marta looked at the water. She had grown up on it, and she
knew its moods better than she knew most people's. This was not a storm fog. It was the still, patient kind that
could sit for days. She asked who had the keys to the lighthouse launch. The harbour master looked at her for a
long moment, then reached into his pocket. By the time the bakery opened its doors the launch was halfway across
the bay, its small engine loud in the quiet, and the town had begun to gather on the pier to watch it go."""

TASKS = [
    ("Short story", 1200, "Write a short story of about 800 words about a lighthouse keeper who finds a message "
                          "in a bottle that is addressed to them. Literary style, no title."),
    ("Essay", 1200, "Write an essay of about 800 words on why cities should plant more trees. Use clear "
                    "paragraphs and a short conclusion."),
    ("Explain", 1000, "Explain to a curious 14-year-old how a refrigerator keeps food cold. About 600 words, "
                      "friendly tone, no bullet lists."),
    ("Letter", 800, "Write a polite but firm letter to a landlord asking for a broken heating system to be "
                    "repaired within a week. About 400 words."),
    ("Rewrite prose", 1200, "Rewrite the following text in the present tense, keep everything else the same:\n\n"
                            + SOURCE),
    ("Translate", 1200, "Translate the following text into German:\n\n" + SOURCE),
]


def run(prompt, max_tokens):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "seed": 42,
            "cache_prompt": False, "stream": True, "timings_per_token": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); timings = None; text = []
    with urllib.request.urlopen(req, timeout=300) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data:") or line == b"data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("timings") and d["timings"].get("predicted_n", 0) > 0:
                timings = d["timings"]
            for c in d.get("choices") or []:
                text.append((c.get("delta") or {}).get("content") or "")
    return timings, time.perf_counter() - t0, "".join(text)


results = []
for name, mt, prompt in TASKS:
    t, secs, text = run(prompt, mt)
    acc = (t.get("draft_n_accepted") or 0) / t["draft_n"] if t.get("draft_n") else None
    r = {"task": name, "tokens": t["predicted_n"], "tok_s": round(t["predicted_per_second"], 1),
         "seconds": round(secs, 1), "draft_accept": acc and round(acc, 2), "hit_limit": t["predicted_n"] >= mt,
         "text": text}
    results.append(r)
    print("%-14s %5d tokens  %7.1f tok/s  accept %s%s  | %s" % (name, r["tokens"], r["tok_s"],
          "-" if acc is None else "%.0f%%" % (acc * 100), "  HIT LIMIT" if r["hit_limit"] else "",
          text[:60].replace("\n", " ")), flush=True)
mean = sum(r["tok_s"] for r in results) / len(results)
tot = sum(r["tokens"] for r in results) / sum(r["tokens"] / r["tok_s"] for r in results)
print("Mean of the %d speeds: %.1f tok/s; all tokens over writing time: %.1f tok/s" % (len(results), mean, tot))
if out:
    json.dump({"results": results, "mean": mean, "overall": tot}, open(out, "w"), indent=1)
