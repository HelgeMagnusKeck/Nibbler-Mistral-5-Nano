"""Corpus v3: more text the model writes itself, for the dense_w4 calibration (2026-12-20, branch pr-w4pub3).

generate.py's machinery (tools, simulated workspaces, the Qwen4 chat rendering by the server's /apply-template) with
five new categories and the downloaded public repositories (corpus.py PUB_REPOS, release tarballs under --pub-root,
read as text, never run) as material besides the Python stdlib and Nibbler:
  code3      new code in the speed test's form (a class or module, doc comments, a few tests), mostly without thinking;
             tasks not in generate.py's GEN_TASKS and not in draftprobe.py's held-out TASKS, no LRU / TTL cache
  edit       multi-turn code edits: a file (60-260 lines) to change and return complete (or as a diff), then one or two
             follow-up requests on the result: long copies of code the model has read
  json       answers as JSON objects (escaped prose and code inside strings), as API clients ask for them
  longdoc    a long document (4K-12K tokens: a module, a chapter, a README) and two or three questions on it
  agentlong  agent sessions of up to --steps requests (default 14) on the stdlib, Nibbler or a public repository
Each conversation goes to the same JSONL format as generate.py (corpus.py --gen reads both). Ids start with 'h'.

usage: python -I generate3.py --out gen3.jsonl --pub-root <dir> [--url http://127.0.0.1:8087] [--jobs 8]
                              [--counts code3=110,edit=80,json=50,longdoc=50,agentlong=40] [--minutes 6] [--list]
--minutes: no new conversation starts after this many minutes (the running ones finish); a rerun skips the ids done,
so a long generation runs in short GPU sessions.
"""
import argparse, concurrent.futures, json, os, random, re, sys, threading, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import corpus as C     # noqa: E402
import generate as G   # noqa: E402

SEED = 20261220

LANGS3 = {   # name: (how the speed-test form names it, its test framework, weight)
    'C++': ('a header-only C++20 class', 'GoogleTest', 1.6), 'C#': ('a C# 12 class', 'xUnit', 1.6),
    'JavaScript': ('an ES2023 JavaScript module for Node 22', 'node:test', 1.4),
    'TypeScript': ('a TypeScript 5 module', 'Vitest', 1.2), 'Python': ('a Python 3.12 module', 'pytest', 1.2),
    'Rust': ('a Rust module', 'cargo test', 0.8), 'Go': ('a Go 1.22 package', 'the testing package', 0.8),
    'Java': ('a Java 21 class', 'JUnit 5', 0.8),
}
TASKS3 = [
    'a bounded LIFO stack with an O(1) min() query', 'a deque backed by a growable ring buffer',
    'a cooperative cancellation token with linked tokens and callbacks', 'a semaphore with try_acquire and a timeout',
    'a weighted random picker that supports adding and removing items', 'a sorted set built on a treap',
    'a rope for large text buffers with insert, delete and slicing', 'an order book that matches limit orders by price and time',
    'a two-dimensional prefix-sum table for rectangle sums', 'a dependency graph that computes build order and detects cycles',
    'a reservoir sampler over a stream', 'an exponential moving average with configurable half-life',
    'a histogram with fixed buckets and percentile lookup', 'a glob pattern matcher supporting *, ? and character classes',
    'a simple template engine that replaces {{name}} placeholders and escapes HTML', 'an ID generator like Twitter snowflake',
    'a fixed-capacity object cache keyed by weak references', 'a retrying HTTP client wrapper with a circuit breaker',
    'a parser for key=value configuration lines with comments and includes', 'a cron expression parser for five fields',
    'a matrix type with multiplication, transpose and an identity constructor', 'a bit reader and bit writer for compressed streams',
    'a Huffman encoder and decoder', 'an LZ77-style compressor for short strings',
    'a geohash encoder and decoder', 'a k-d tree for nearest-neighbour search in two dimensions',
    'a heap-based timer wheel that fires callbacks at deadlines', 'a pub/sub message broker with topic wildcards',
    'a CSV writer that quotes fields only when needed', 'an INI file writer that preserves comments when updating values',
    'a password strength checker with clear rules and feedback', 'a credit card number validator (Luhn) and formatter',
    'a version-vector type for detecting concurrent updates', 'a work-stealing deque for a task scheduler',
    'a 2D vector type with operators and normalisation', 'a sparse vector with dot product and cosine similarity',
    'a finite state machine builder with guards and entry/exit actions', 'a pagination helper that returns pages and cursors',
    'a text diff that reports inserted and deleted words', 'a calendar recurrence rule expander (daily, weekly, monthly)',
]
FORMS3 = ['Write {LF}: {t}. Include doc comments, then a few {T} tests.', 'Write {LF}: {t}. Include doc comments.',
          'Write {LF}: {t}. Then add a few {T} tests.', 'Write {LF} that implements {t}. Keep it idiomatic and add {T} tests.']

EDIT_TASKS = [
    'Add doc comments to every public function, class or method in this file that lacks one. Return the complete file.',
    'Refactor this code for readability without changing its behaviour. Return the complete file.',
    'Add input validation with clear error messages to the public functions of this file. Return the complete file.',
    'Find one bug or risky edge case in this code, fix it, and return the complete file with the fix marked by a short comment.',
    'Add logging at the important decision points of this code. Return the complete file.',
    'Rename unclear local variables to descriptive names and keep everything else the same. Return the complete file.',
    'Make the error handling in this file consistent. Return the complete file.',
    'Change this code so that it no longer uses any global or static mutable state. Return the complete file.',
    'Show the change as a unified diff only: add a short comment above each function explaining why it exists.',
    'Split the longest function in this file into smaller helpers. Show the complete updated file.',
]
EDIT_FOLLOW = [
    'Good. Now also add unit tests for the parts you changed, using {T}. Return only the new test file.',
    'Thanks. Please keep your changes but remove comments that only repeat what the code says. Return the complete file again.',
    'One more thing: make the public API names consistent with the usual {L} conventions. Return the complete file.',
    'Can you also handle the case of empty input explicitly? Show the full file again.',
    'Now explain your changes in a short list, then show the final version of the file.',
    'Please revert the renaming but keep the other changes. Return the complete file.',
    'Port the final version to {L2}. Keep the structure and the comments.',
]
JSON_TASKS = [
    ('Write a short essay (about 250 words) about {topic}. Reply only with a JSON object of the form {{"text": "..."}}.', 'topic'),
    ('Write a {L} function that {task}. Reply with a JSON object with the fields "language", "code" (the complete source) '
     'and "notes" (one sentence), nothing else.', 'code'),
    ('Summarize the following text. Respond with JSON only: {{"title": string, "summary": string, "keywords": [string]}}.\n\n{doc}', 'doc'),
    ('List every function or method defined in this code with a one-line description. Answer as a JSON array of objects '
     'with "name" and "purpose".\n\n```\n{code}\n```', 'snip'),
    ('Translate the following text into German. Return a JSON object {{"de": "<translation>"}} and nothing else.\n\n{doc}', 'doc'),
    ('Give three ideas for {topic}. Output a JSON object with a field "ideas", an array of objects with "title" and "description".', 'topic'),
    ('Return the following code with doc comments added, as a JSON object {{"code": "..."}} (the code as one string).\n\n```\n{code}\n```', 'snip'),
]
TOPICS = ['why sleep matters for learning', 'how bridges carry their load', 'the history of the printing press',
          'what makes a good code review', 'how vaccines train the immune system', 'why the sky is blue',
          'the trade-offs of remote work', 'how batteries store energy', 'what a compiler does', 'how tides work',
          'the life cycle of a star', 'why cities have heat islands', 'how to keep a small open-source project healthy',
          'the role of bees in agriculture', 'what makes a password strong', 'how recommendation systems work',
          'the benefits of version control', 'how glaciers shape valleys', 'why prime numbers matter in cryptography',
          'how coffee is grown and processed', 'a team retrospective that actually helps', 'how noise-cancelling headphones work']
LONGDOC_Q_DE = ['Gib mir einen Überblick über dieses Dokument: Worum geht es und wie ist es aufgebaut?',
                'Fasse jeden Abschnitt in ein oder zwei Sätzen zusammen.',
                'Zitiere die Stelle, die {thing} erklärt, und erkläre sie mit eigenen Worten.',
                'Schreibe fünf Fragen mit Antworten, die sich nur aus diesem Text beantworten lassen.']
LONGDOC_Q_ZH = ['请概述这份文档：它讲了什么，结构是怎样的？', '请用一两句话总结每一节。', '请引用解释 {thing} 的段落，并用自己的话解释。',
                '根据这份文档写五个问答。']
LONGDOC_Q = [
    'Give me an overview of this document: what is it for and how is it organised?',
    'List the public functions, classes or sections in this document with one line each.',
    'Quote the passage that explains {thing} and explain it in your own words.',
    'What are the three most important points a newcomer should take from this?',
    'Is there anything in this document that looks wrong, outdated or inconsistent? Point to the exact lines.',
    'Write a short FAQ (five questions with answers) based only on this document.',
    'Explain how {thing} works according to this document. Quote the relevant lines.',
    'Summarize each section in one or two sentences.',
]
PUB_TASKS = [
    'Give me an overview of this repository: what it does, the main folders and how the pieces fit together.',
    'Explain what {file} does and find where it is used.',
    'Review {file} for bugs, unclear code and missing edge cases. Report what you find; do not change anything.',
    'Add tests for the public API in {file} using {T}, in a new test file next to the existing tests.',
    'Find how errors are reported in this project and summarise the conventions, with file references.',
    'Add doc comments to the public members of {file} that do not have one.',
    'Compare {file} and {file2}: what does each do and how do they depend on each other?',
    'Find the longest function in {file} and refactor it into smaller helpers without changing behaviour.',
    'Where is the entry point of this project, and what happens from there? Trace it through the code.',
    'Rename the unclear local variables in {file} to clearer names, then check that nothing else refers to them.',
]
PUB_TEST = {'cs': 'xUnit', 'js': 'node:test', 'ts': 'Vitest', 'cpp': 'GoogleTest', 'rs': 'cargo test', 'go': 'the testing package',
            'java': 'JUnit 5'}
FENCE = {'cs': 'csharp', 'js': 'javascript', 'ts': 'typescript', 'cpp': 'cpp', 'rs': 'rust', 'go': 'go', 'java': 'java',
         'py': 'python', 'md': 'markdown'}


class Pub:
    """the downloaded repositories: code files by language group, Markdown files"""

    def __init__(self, root):
        self.repos = {n: C.PubRepo(n, root) for n in sorted(C.PUB_REPOS) if os.path.isdir(os.path.join(root, n))}
        self.by_group, self.group_of = {}, {}
        for n, r in self.repos.items():
            for g, exts in r.groups:
                for f in r.files(exts):
                    self.by_group.setdefault(g, []).append((n, f))
                    self.group_of[(n, f)] = g
        self._text = {}

    def text(self, repo, rel):
        k = (repo, rel)
        if k not in self._text:
            prose = self.group_of.get(k) in C.PUB_PROSE or rel.lower().endswith('.md')
            self._text[k] = C.pub_text(C.scrub(self.repos[repo].read(rel) or ''), prose) or ''
        return self._text[k]


def code_window(text, rng, lo=60, hi=260, max_chars=9000):
    lines = text.split('\n')
    if len(lines) < lo:
        return None
    n = min(len(lines), rng.randint(lo, hi))
    start = rng.randrange(0, max(1, len(lines) - n + 1))
    if start and rng.random() < 0.5:
        start = 0
    w = '\n'.join(lines[start:start + n])
    while len(w) > max_chars and n > lo:
        n = int(n * 0.8)
        w = '\n'.join(lines[start:start + n])
    return w if len(w) <= max_chars else None


def pick_code(srcs, pub, rng, lo=60, hi=260, max_chars=9000):
    """(group, label, code): a piece of a public repository's file (70 %), the stdlib or Nibbler"""
    for _ in range(80):
        x = rng.random()
        if x < 0.7:
            g = rng.choice(['cs', 'cs', 'js', 'ts', 'cpp', 'rs', 'go', 'java'])
            repo, rel = rng.choice(pub.by_group[g])
            t, label = pub.text(repo, rel), rel.rsplit('/', 1)[-1]
        elif x < 0.85:
            rel = rng.choice(srcs.py)
            g, t, label = 'py', srcs.stdlib(rel), 'Lib/' + rel
        else:
            rel = rng.choice([r for r in srcs.nib_code if r.endswith(('.cpp', '.h', '.cu', '.cuh'))])
            g, t, label = 'cpp', srcs.nibbler(rel), rel
        w = code_window(t, rng, lo, hi, max_chars) if t else None
        if w:
            return g, label, w
    raise RuntimeError('no code found')


def pick_doc(srcs, pub, rng, lo_chars, hi_chars):
    """(label, text) of lo..hi characters: a stdlib module, a Markdown file (public repos, Nibbler) or pydoc topics"""
    for _ in range(200):
        x = rng.random()
        if x < 0.35:
            rel = rng.choice(srcs.py)
            label, t = 'Lib/' + rel, srcs.stdlib(rel)
        elif x < 0.65:
            repo, rel = rng.choice(pub.by_group['md'] + pub.by_group['cs'][:0])
            label, t = rel, pub.text(repo, rel)
        elif x < 0.85:
            g = rng.choice(['cs', 'js', 'ts', 'rs', 'go', 'java', 'cpp'])
            repo, rel = rng.choice(pub.by_group[g])
            label, t = rel, pub.text(repo, rel)
        else:
            rel = rng.choice(srcs.nib_docs)
            label, t = rel, srcs.nibbler(rel)
        if t and lo_chars <= len(t):
            if len(t) > hi_chars:
                cut = t.rfind('\n', 0, hi_chars)
                t = t[:cut if cut > lo_chars else hi_chars]
            return label, t
    raise RuntimeError('no document found')


def thing_of(text, rng):
    """a name or heading from a document, for a question about it"""
    names = re.findall(r'^#{1,3} (.+)$', text, re.M) or re.findall(r'\b(?:def|class|function|func|fn|public \w+) (\w+)', text)
    return rng.choice(names).strip() if names else 'the main idea'


def effort3(rng, p_off=0.7):
    x = rng.random()
    return 'off' if x < p_off else 'low' if x < p_off + 0.12 else 'high'


def build_jobs3(srcs, pub, counts, seed=SEED):
    rng = random.Random(seed)
    jobs = []
    langs = list(LANGS3)
    weights = [LANGS3[n][2] for n in langs]

    def add(cat, messages, follow=(), lang='en', tools_style=None, agent=None, effort=None, max_tokens=2048, extra=None):
        jobs.append({'category': cat, 'messages': messages, 'follow': list(follow), 'lang': lang, 'tools_style': tools_style,
                     'agent': agent, 'effort': effort or effort3(rng), 'max_tokens': max_tokens,
                     'sampling': {} if rng.random() < 0.6 else {'temperature': 0.7}, **(extra or {})})

    for _ in range(counts.get('code3', 0)):
        L = rng.choices(langs, weights)[0]
        LF, T = LANGS3[L][0], LANGS3[L][1]
        p = rng.choice(FORMS3).format(LF=LF, t=rng.choice(TASKS3), T=T)
        add('code3', [{'role': 'user', 'content': p}], effort=effort3(rng, 0.8), max_tokens=rng.choice([1536, 2048]),
            extra={'code_lang': L})
    for _ in range(counts.get('edit', 0)):
        g, label, code = pick_code(srcs, pub, rng)
        L = G.LANGS.get({'cs': 'C#', 'js': 'JavaScript', 'ts': 'TypeScript', 'cpp': 'C++', 'rs': 'Rust', 'go': 'Go',
                         'java': 'Java', 'py': 'Python'}[g], G.LANGS['Python'])
        lname = {'cs': 'C#', 'js': 'JavaScript', 'ts': 'TypeScript', 'cpp': 'C++', 'rs': 'Rust', 'go': 'Go', 'java': 'Java', 'py': 'Python'}[g]
        T = PUB_TEST.get(g, 'pytest')
        L2 = rng.choice([x for x in ('C#', 'TypeScript', 'Rust', 'Go', 'Python', 'C++', 'Java') if x != lname])
        t = rng.choice(EDIT_TASKS)
        p = (f'{t}\n\n{label}:\n```{FENCE[g]}\n{code}\n```' if rng.random() < 0.6 else f'```{FENCE[g]}\n{code}\n```\n\n{t}')
        nf = 1 if rng.random() < 0.6 else 2
        follow = [f.format(T=T, L=lname, L2=L2) for f in rng.sample(EDIT_FOLLOW, nf)]
        add('edit', [{'role': 'user', 'content': p}], follow, effort=effort3(rng, 0.75), max_tokens=4096)
    for _ in range(counts.get('json', 0)):
        tpl, kind = rng.choice(JSON_TASKS)
        if kind == 'topic':
            p = tpl.format(topic=rng.choice(TOPICS))
        elif kind == 'code':
            p = tpl.format(L=G.LANGS[G.pick_lang(rng)][0], task=rng.choice(TASKS3))
        elif kind == 'doc':
            _, d = pick_doc(srcs, pub, rng, 1500, 5000)
            p = tpl.format(doc=d)
        else:
            _, _, code = pick_code(srcs, pub, rng, 20, 90, 4000)
            p = tpl.format(code=code)
        add('json', [{'role': 'user', 'content': p}], effort=effort3(rng, 0.8), max_tokens=2048)
    for _ in range(counts.get('longdoc', 0)):
        y = rng.random()
        if y < 0.2:   # a chapter of the German or Chinese Rust book, asked in its language
            g = 'de' if y < 0.12 else 'zh'
            for _ in range(100):
                repo, rel = rng.choice(pub.by_group[g])
                d = pub.text(repo, rel)
                if len(d) >= (14000 if g == 'de' else 7000):
                    break
            d = d[:44000 if g == 'de' else 22000]
            label = rel
            qs = rng.sample(LONGDOC_Q_DE if g == 'de' else LONGDOC_Q_ZH, 3)
            qs = [q.format(thing=thing_of(d, rng)) for q in qs]
            n = 2 if rng.random() < 0.6 else 3
            add('longdoc', [{'role': 'user', 'content': f'{label}:\n\n{d}\n\n{qs[0]}'}], qs[1:n], lang=g,
                effort=effort3(rng, 0.75), max_tokens=2048)
            continue
        label, d = pick_doc(srcs, pub, rng, 14000, 44000)
        qs = rng.sample(LONGDOC_Q, 3)
        qs = [q.format(thing=thing_of(d, rng)) for q in qs]
        n = 2 if rng.random() < 0.6 else 3
        first = f'{label}:\n\n{d}\n\n{qs[0]}' if rng.random() < 0.5 else f'{qs[0]}\n\n<document name="{label}">\n{d}\n</document>'
        add('longdoc', [{'role': 'user', 'content': first}], qs[1:n], effort=effort3(rng, 0.75), max_tokens=2048)
    for _ in range(counts.get('agentlong', 0)):
        x = rng.random()
        ui = 'en'
        if x < 0.45:
            windows = rng.random() < 0.3
            style = rng.choice(['snake', 'caps', 'lower'])
            repo = rng.choice(sorted(pub.repos))
            r = pub.repos[repo]
            fl = [f for g, exts in r.groups for f in r.files(exts)]
            code = [f for f in fl if not f.lower().endswith('.md')] or fl
            f1, f2 = rng.choice(code), rng.choice(code)
            g = next((gg for gg, ex in r.groups if f1.lower().endswith(ex)), 'md')
            task = rng.choice(PUB_TASKS).format(file=f1, file2=f2, T=PUB_TEST.get(g, 'the usual test framework'))
            root = ('C:\\work\\' if windows else '/work/') + repo.split('_', 1)[1].lower()
            osname, shell = ('Windows 11', 'PowerShell 7') if windows else ('Linux', 'bash')
            system = rng.choice(G.AGENT_SYSTEMS).format(root=root, os=osname, shell=shell)
            if style == 'snake':
                system = system.replace(' Use the todo tool for tasks with several steps if you have one.', '')
            ag = {'style': style, 'root': root, 'windows': windows, 'files_kind': 'pubrepo', 'workspace': 'pub:' + repo,
                  'map': {f: f for f in fl}, 'repo': repo}
            msgs = [{'role': 'system', 'content': system}, {'role': 'user', 'content': task}]
        else:
            kind = 'pylib' if x < 0.7 else 'nibbler' if x < 0.9 else 'empty'
            ag = G.make_agent_job(kind, srcs, rng, ui)
            msgs = ag.pop('messages')
        add('agentlong', msgs, lang=ui, tools_style=ag['style'], agent=ag, effort=effort3(rng, 0.6), max_tokens=3072)
    rng.shuffle(jobs)
    for i, j in enumerate(jobs):
        j['id'] = f'h{i:04d}'
        j['seed'] = 500000 + 16 * i
    return jobs


_PUB = None
_workspace_for = G.workspace_for


def workspace_for(job, srcs):
    ag = job.get('agent')
    if ag and ag.get('files_kind') == 'pubrepo':
        files = {k: (lambda r=r: _PUB.text(ag['repo'], r)) for k, r in ag['map'].items()}
        return G.Workspace(ag['root'], files, ag['windows'])
    return _workspace_for(job, srcs)


G.workspace_for = workspace_for   # run_job's agents in public repositories


def run_multi(job, url):
    """a conversation of the first request and the follow-up user turns, rendered as generate.run_job does"""
    msgs = [dict(m) for m in job['messages']]
    usage = {'prompt_tokens': 0, 'completion_tokens': 0, 'cached_tokens': 0}
    t0, finish, steps = time.time(), None, 0
    for k in range(1 + len(job['follow'])):
        if k:
            msgs.append({'role': 'user', 'content': job['follow'][k - 1]})
        body = {'messages': msgs, 'max_tokens': job['max_tokens'], 'reasoning_effort': job['effort'],
                'seed': job['seed'] + k, 'stream': False, **job['sampling']}
        r = G.post(url + '/v1/chat/completions', body)
        ch = r['choices'][0]
        m, finish = ch['message'], ch.get('finish_reason')
        u = r.get('usage') or {}
        usage['prompt_tokens'] += u.get('prompt_tokens', 0)
        usage['completion_tokens'] += u.get('completion_tokens', 0)
        usage['cached_tokens'] += (u.get('prompt_tokens_details') or {}).get('cached_tokens', 0) or 0
        am = {'role': 'assistant', 'content': m.get('content') or ''}
        if m.get('reasoning_content'):
            am['reasoning_content'] = m['reasoning_content']
        msgs.append(am)
        steps += 1
        if finish == 'length':
            break
    rt = G.post(url + '/apply-template', {'messages': msgs, 'reasoning_effort': job['effort']}, timeout=120)
    text = rt['prompt']
    gp = '<|im_start|>assistant\n<think>' + ('</think>' if job['effort'] == 'off' else '')
    if not text.endswith(gp):
        raise RuntimeError('rendered prompt does not end with the generation prompt')
    text = text[:-len(gp)]
    ntok = len(G.post(url + '/tokenize', {'content': text, 'parse_special': True}, timeout=120)['tokens'])
    return {'messages': msgs, 'tools': None, 'steps': steps, 'nudged': False, 'finish': finish, 'usage': usage, 'text': text,
            'text_tokens': ntok, 'seconds': round(time.time() - t0, 1)}


def main():
    global _PUB
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='')
    ap.add_argument('--pub-root', required=True)
    ap.add_argument('--url', default='http://127.0.0.1:8087')
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--steps', type=int, default=14, help='agentlong: requests before the user asks for the answer')
    ap.add_argument('--counts', default='code3=110,edit=80,json=50,longdoc=50,agentlong=40')
    ap.add_argument('--minutes', type=float, default=0, help='start no new conversation after this many minutes')
    ap.add_argument('--only', default='')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--seed', type=int, default=SEED)
    a = ap.parse_args()
    counts = {k: int(v) for k, v in (x.split('=') for x in a.counts.split(','))}
    srcs = G.Sources()
    _PUB = Pub(a.pub_root)
    jobs = build_jobs3(srcs, _PUB, counts, a.seed)
    if a.list:
        from collections import Counter as Cn
        print(len(jobs), 'jobs', dict(Cn(j['category'] for j in jobs)))
        print(' efforts', dict(Cn(j['effort'] for j in jobs)))
        print(' code3 languages', dict(Cn(j.get('code_lang') for j in jobs if j['category'] == 'code3')))
        print(' agent workspaces', dict(Cn(j['agent']['workspace'].split(':')[0] for j in jobs if j.get('agent'))))
        print(' prompt chars: ' + ', '.join(f"{c} {sum(len(j['messages'][-1]['content']) for j in jobs if j['category'] == c) // max(1, sum(1 for j in jobs if j['category'] == c))}"
                                            for c in counts))
        return
    if a.only:
        jobs = [j for j in jobs if j['category'] in a.only.split(',')]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)['id'] for l in open(a.out, encoding='utf-8') if l.strip()}
    todo = [j for j in jobs if j['id'] not in done]
    print(f'{len(jobs)} jobs, {len(done)} done before, {len(todo)} to run, {a.jobs} at once', flush=True)
    lock = threading.Lock()
    t0 = time.time()
    stats = {'n': 0, 'tok': 0, 'err': 0, 'skipped': 0}
    meta = {'server': 'Nibbler (dense_w4 off)', 'model': 'Qwen4-35B-A3B NVFP4', 'date': '2026-12-20',
            'tool': 'Nibbler tools/w4cal/generate3.py', 'seed': a.seed, 'counts': counts, 'agent_steps': a.steps}

    def work(j):
        if a.minutes and time.time() - t0 > 60 * a.minutes:
            with lock:
                stats['skipped'] += 1
            return
        try:
            res = G.run_job(j, a.url, srcs, a.steps) if j.get('agent') else run_multi(j, a.url)
        except Exception as e:
            with lock:
                stats['err'] += 1
                print(f"ERROR {j['id']} {j['category']}: {e}", flush=True)
            return
        rec = {k: v for k, v in j.items() if k not in ('messages', 'agent', 'follow')}
        if j.get('agent'):
            rec['workspace'] = j['agent']['workspace']
        rec.update(res)
        rec['meta'] = meta
        with lock:
            with open(a.out, 'a', encoding='utf-8') as f:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            stats['n'] += 1
            stats['tok'] += res['usage']['completion_tokens']
            el = time.time() - t0
            print(f"[{stats['n']}/{len(todo)}] {j['id']} {j['category']:9s} {j['effort']:4s} steps {res['steps']:2d} "
                  f"gen {res['usage']['completion_tokens']:5d} text {res['text_tokens']:6d} {res['seconds']:6.1f} s | "
                  f"total {stats['tok']} tok in {el:.0f} s = {stats['tok'] / max(el, 1):.0f} tok/s", flush=True)

    with concurrent.futures.ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(work, todo))
    print(f"done: {stats['n']} jobs, {stats['err']} errors, {stats['skipped']} left for a rerun, {stats['tok']} tokens "
          f"written in {time.time() - t0:.0f} s", flush=True)


if __name__ == '__main__':
    main()
