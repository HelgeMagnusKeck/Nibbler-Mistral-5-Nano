"""Drafts kept on new code, over many prompts (2026-12-20, branch pr-w4pub3): the dense_w4 side file's speed bar.

The app's speed test writes new code from three prompts (C++, C#, JS: tools/appbench.py), one sampled answer each, so
one trajectory decides each number (equal runs differ by up to 0.5 tokens per round). This sends those three plus
--extra more prompts of the same form (other tasks, the same three languages), one after another, with the app's
request body (seed 42, the server's default sampling, no thinking), and reports per prompt and in sum: tokens written,
rounds (= drafted / window), drafts kept (draft_n_accepted / draft_n), tokens per round and tok/s from the server's
own timings. Means over the prompts weigh every prompt equally.

usage: python -I draftprobe.py <port> <out.json> [--extra 24] [--max 1024] [--greedy] [--only speed] [--save x.jsonl]
--save: the conversations as rendered chat text (a held-out target set for tools/w4cal Hessians).
"""
import argparse, json, sys, time, urllib.request

SPEED = [   # tools/appbench.py's new-code tests, word for word
    ('C++ new code', 1536, 'Write a header-only C++20 class template: a thread-safe LRU cache whose entries also expire '
     'after a TTL (std::chrono). Include doc comments, then a few GoogleTest tests.'),
    ('C# new code', 1536, 'Write a C# 12 class: a thread-safe LRU cache whose entries also expire after a TTL '
     '(TimeProvider). Include XML doc comments, then a few xUnit tests.'),
    ('JS new code', 1536, 'Write an ES2023 JavaScript module for Node 22: an LRU cache whose entries also expire after a '
     'TTL, with getOrLoad(key, loader) that runs the loader only once for concurrent calls. Include JSDoc comments, then '
     'a few node:test tests.'),
]
TASKS = [   # not in tools/w4cal/generate.py's GEN_TASKS (held out from every corpus)
    'a token-bucket rate limiter with a burst size and a refill rate per second',
    'an interval tree that answers which stored intervals overlap a query interval',
    'a skip list with insert, remove and an ordered range query',
    'a circuit breaker with closed, open and half-open states and a reset timeout',
    'a markdown table parser that returns the header and the rows as arrays of strings',
    'a min-max heap with O(1) access to both the smallest and the largest element',
    'a reader-writer lock that prefers writers',
    'a run-length encoder and decoder for byte arrays',
    'a sparse bit set backed by 64-bit words with union, intersection and iteration',
    'a time-series downsampler that keeps the min, max, first and last value per bucket',
    'a priority job scheduler with deadlines that drops jobs whose deadline has passed',
    'a fixed-point decimal type with 4 fraction digits and checked arithmetic',
]
FORMS = {
    'C++': 'Write a header-only C++20 class: {t}. Include doc comments, then a few GoogleTest tests.',
    'C#': 'Write a C# 12 class: {t}. Include XML doc comments, then a few xUnit tests.',
    'JS': 'Write an ES2023 JavaScript module for Node 22: {t}. Include JSDoc comments, then a few node:test tests.',
}


def prompts(extra, mx):
    out = list(SPEED)
    i = 0
    while len(out) < 3 + extra:
        t = TASKS[i // 3 % len(TASKS)]
        lang = ('C++', 'C#', 'JS')[i % 3]
        out.append((f'{lang} {i // 3:02d}', mx, FORMS[lang].format(t=t)))
        i += 1
    return out


def one(port, prompt, mx, greedy):
    body = {'messages': [{'role': 'user', 'content': prompt}], 'max_tokens': mx, 'seed': 42, 'cache_prompt': False,
            'stream': True, 'timings_per_token': True, 'stream_options': {'include_usage': True},
            'chat_template_kwargs': {'enable_thinking': False}}
    if greedy:
        body['temperature'] = 0
    req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    timings, text = None, []
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b'data:') or line == b'data: [DONE]':
                continue
            d = json.loads(line[5:])
            if d.get('timings') and d['timings'].get('predicted_n', 0) > 0:
                timings = d['timings']
            for ch in d.get('choices') or []:
                text.append((ch.get('delta') or {}).get('content') or '')
    return timings, ''.join(text)


def render(port, prompt, reply):
    """the text the model read and wrote: the chat prompt as the server renders it, the reply, the end of the turn"""
    body = {'messages': [{'role': 'user', 'content': prompt}], 'chat_template_kwargs': {'enable_thinking': False}}
    req = urllib.request.Request(f'http://127.0.0.1:{port}/apply-template', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=120) as r:
        head = json.loads(r.read())['prompt']
    return head + reply + '<|im_end|>\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('port', type=int)
    ap.add_argument('out')
    ap.add_argument('--extra', type=int, default=24)
    ap.add_argument('--max', type=int, default=1024)
    ap.add_argument('--greedy', action='store_true')
    ap.add_argument('--only', default='', help='speed: only the three speed-test prompts')
    ap.add_argument('--save', default='', help='append every prompt and answer as rendered chat text to this JSONL')
    a = ap.parse_args()
    ps = prompts(0 if a.only == 'speed' else a.extra, a.max)
    res = []
    for name, mx, p in ps:
        t, reply = one(a.port, p, mx, a.greedy)
        if a.save:
            with open(a.save, 'a', encoding='utf-8') as f:
                f.write(json.dumps({'name': name, 'text': render(a.port, p, reply)}, ensure_ascii=False) + '\n')
        n, dn, da = t['predicted_n'], t.get('draft_n', 0), t.get('draft_n_accepted', 0)
        rounds = n - da   # every round keeps its accepted drafts plus one token of its own
        r = {'name': name, 'tokens': n, 'drafted': dn, 'accepted': da, 'rounds': rounds,
             'kept': da / dn if dn else 0, 'tpr': n / rounds if rounds else 0, 'tps': t.get('predicted_per_second')}
        res.append(r)
        print(f"{name:14s} {n:5d} tok  {r['tps']:7.1f} tok/s  {r['tpr']:5.2f} per round  kept {100 * r['kept']:5.1f} %",
              flush=True)
        json.dump(res, open(a.out, 'w'), indent=1)

    def summ(rs, what):
        if not rs:
            return
        tpr = sum(r['tpr'] for r in rs) / len(rs)
        tps = sum(r['tps'] for r in rs) / len(rs)
        kept = sum(r['accepted'] for r in rs) / max(1, sum(r['drafted'] for r in rs))
        print(f'{what:18s} n {len(rs):2d}  mean {tps:7.1f} tok/s  {tpr:5.2f} per round  kept {100 * kept:5.1f} %  '
              f'(all tokens / rounds {sum(r["tokens"] for r in rs) / sum(r["rounds"] for r in rs):5.2f})')
    summ(res[:3], 'speed test (3)')
    summ(res[3:], 'extra')
    summ(res, 'all')


if __name__ == '__main__':
    main()
