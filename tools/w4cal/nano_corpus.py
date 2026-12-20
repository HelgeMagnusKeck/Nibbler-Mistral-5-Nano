"""trunk4 calibration corpus for Mistral 5 Nano (2026-12-18): token ids for tests/nano/hess.cpp (nano_hess).

Made from the public dense_w4 corpus of 2026-12-10 (tools/w4cal/corpus.py, w4-pub-20261210/calib: text that may be
published), re-encoded for Nano's tokenizer:
  - its plain documents (Python stdlib sources and pydoc topics, Nibbler code and docs; already scrubbed), in the half
    (A / B) corpus.py put them in, each as <s> + text (tools/nano/tekken_ref.py);
  - its generated conversations (generated.jsonl: code, think-then-code, snippets, prose, German, Chinese, agent tasks
    with tools), rendered in Nano's chat format by tools/nano/chat_ref.py (system, tools, model settings, [THINK],
    tool calls and results), text scrubbed as corpus.py does; each to the half with fewer tokens of its category.
Qwen effort -> Nano reasoning_effort: off / low -> low, high -> high, xhigh -> max.
Per half at most --budget tokens, --plain of them from the plain documents (shuffled, seed --seed), the rest from the
conversations. Documents longer than --doc-tokens are cut (nano_hess reads pieces of at most its --seq anyway).

Writes <out>/corpus_A.ids, corpus_B.ids (int32 little-endian ids, documents separated by -1) and
corpus.manifest.json (sources, counts, tokens per source and half, sha256 of both files; relative names only).

usage: python -I nano_corpus.py --calib <w4-pub calib dir> --out <dir> [--budget 260000] [--plain 0.4] [--seed 20261218]
"""
import argparse, hashlib, json, os, random, struct, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'nano'))
import corpus as C          # noqa: E402  (scrub)
import tekken_ref as T      # noqa: E402
import chat_ref as R        # noqa: E402

SEP = '\n\x1e\n'
EFFORT = {'off': 'low', 'low': 'low', 'high': 'high', 'xhigh': 'max'}


def plain_docs(path):
    """the documents of a corpus half that are not rendered Qwen chat"""
    text = open(path, encoding='utf-8').read()
    return [d for d in text.split(SEP) if d.strip() and not d.startswith('<|im_start|>')]


def scrub_msgs(msgs):
    out = []
    for m in msgs:
        m = dict(m)
        for k in ('content', 'reasoning_content'):
            if isinstance(m.get(k), str):
                m[k] = C.scrub(m[k])
        if m.get('tool_calls'):
            m['tool_calls'] = [{**c, 'function': {**c['function'], 'arguments': C.scrub(c['function'].get('arguments') or '')}}
                               for c in m['tool_calls']]
        out.append(m)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--calib', required=True, help='the w4-pub calib folder (corpus_A.txt, corpus_B.txt, generated.jsonl)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--tekken', default=T.DEFAULT_TEKKEN)
    ap.add_argument('--budget', type=int, default=260000, help='tokens per half at most')
    ap.add_argument('--plain', type=float, default=0.4, help='share of the budget from the plain documents')
    ap.add_argument('--doc-tokens', type=int, default=16384)
    ap.add_argument('--seed', type=int, default=20261218)
    a = ap.parse_args()
    tk = T.Tekken(a.tekken)
    bos = tk.special_ids['<s>']
    rng = random.Random(a.seed)

    halves = {'A': [], 'B': []}   # (source, ids)
    stats = {}

    def add(half, source, ids):
        ids = ids[:a.doc_tokens]
        halves[half].append((source, ids))

    # plain documents: their half as corpus.py chose it
    plain = {}
    for h in 'AB':
        docs = plain_docs(os.path.join(a.calib, f'corpus_{h}.txt'))
        rng.shuffle(docs)
        plain[h] = [[bos] + T.encode(tk, d) for d in docs]
    # conversations: per category to the half with fewer tokens of it
    gen = {'A': [], 'B': []}
    fill = {}
    convs = [json.loads(l) for l in open(os.path.join(a.calib, 'generated.jsonl'), encoding='utf-8')]
    rng.shuffle(convs)
    skipped = 0
    for d in convs:
        try:
            segs = R.segments(scrub_msgs(d['messages']), tools=d.get('tools') or None, reasoning_effort=EFFORT.get(d.get('effort'), 'high'))
        except R.RequestError:
            skipped += 1
            continue
        ids = R.to_ids(tk, segs)
        cat = d['category']
        fa, fb = fill.get((cat, 'A'), 0), fill.get((cat, 'B'), 0)
        h = 'A' if fa <= fb else 'B'
        fill[(cat, h)] = fill.get((cat, h), 0) + len(ids)
        gen[h].append((cat, ids))
    # the budget per half: plain share first, then conversations, then whatever is left of either
    for h in 'AB':
        used = 0
        cap_plain = int(a.budget * a.plain)
        for ids in plain[h]:
            if used + min(len(ids), a.doc_tokens) > cap_plain:
                continue
            add(h, 'plain', ids)
            used += min(len(ids), a.doc_tokens)
        for cat, ids in gen[h]:
            n = min(len(ids), a.doc_tokens)
            if used + n > a.budget:
                continue
            add(h, 'chat:' + cat, ids)
            used += n

    os.makedirs(a.out, exist_ok=True)
    man = {'corpus': 'trunk4 calibration corpus for Mistral 5 Nano (Nibbler tools/w4cal/nano_corpus.py)',
           'from': 'the public dense_w4 corpus of 2026-12-10 (tools/w4cal/corpus.py: Python stdlib and pydoc topics, '
                   'Nibbler code and docs, conversations Qwen4 wrote on a Nibbler server), re-encoded for tekken v15; '
                   'conversations rendered in Nano chat format (tools/nano/chat_ref.py)',
           'source_manifest': 'corpus.manifest.json of w4-pub-20261210',
           'format': 'int32 little-endian token ids, documents separated by -1, each starting with <s>',
           'seed': a.seed, 'budget_per_half': a.budget, 'plain_share': a.plain, 'doc_tokens': a.doc_tokens,
           'conversations_skipped': skipped, 'halves': {}}
    for h in 'AB':
        path = os.path.join(a.out, f'corpus_{h}.ids')
        with open(path, 'wb') as f:
            for _, ids in halves[h]:
                f.write(struct.pack(f'<{len(ids) + 1}i', *ids, -1))
        per = {}
        for src, ids in halves[h]:
            e = per.setdefault(src, {'docs': 0, 'tokens': 0})
            e['docs'] += 1
            e['tokens'] += len(ids)
        man['halves'][h] = {'file': os.path.basename(path), 'docs': len(halves[h]), 'tokens': sum(len(i) for _, i in halves[h]),
                            'sources': dict(sorted(per.items())),
                            'sha256': hashlib.sha256(open(path, 'rb').read()).hexdigest()}
        print(f"half {h}: {man['halves'][h]['docs']} documents, {man['halves'][h]['tokens']} tokens: "
              + ', '.join(f"{k} {v['tokens']}" for k, v in sorted(per.items())))
    json.dump(man, open(os.path.join(a.out, 'corpus.manifest.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
