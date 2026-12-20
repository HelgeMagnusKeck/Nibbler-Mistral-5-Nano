"""dense_w4 calibration corpus from text that may be published (2026-12-10, branch pr-w4pub).

Sources, and nothing else:
  (a) Python's standard library sources and its pydoc topics (PSF-2.0): read as text from the Python installation
      behind the tools' venv, never imported or run. Not Lib/test, site-packages, ensurepip, _pyrepl (PyPy's),
      ctypes/macholib, test folders inside packages.
  (b) Nibbler's own code and docs (MIT): the files git tracks in this repo, without tests/golden and tests/gate/ref
      (the gate's held-out evaluation set), data and binary files, generated tables (*.inc) and LICENSE. Home folder
      paths become <home>, LAN addresses <lan-address>, e-mail addresses <email> (scrub()).
  (c) text the model wrote itself: generate.py's JSONL (conversations rendered by the server's /apply-template, the
      Qwen4 chat format with tool schemas, <think> and tool calls), scrubbed the same way.
  (d) corpus v2 (--repo NAME=PATH): other MIT repositories (REPO_SETS: Basalt, Strata), the files of their HEAD commit
      read with git (not local edits), without third-party / vendored folders, build output, test fixtures and data,
      generated or minified files (very long lines, "generated" markers) and data-like files; scrubbed the same way;
      at most --file-cap characters per file. The manifest names each one's origin, licence, copyright and commit.

Documents are cut into pieces of at most --doc-chars characters (at line ends; generated conversations at turn starts,
each piece starting with the conversation's system turn again), as the corpus of 2026-12-09 was. Each source is split
into two halves A and B with the same mix (per source: shuffled, each document to the half with fewer tokens of that
source so far). Writes corpus_A.txt / corpus_B.txt (documents separated by a line holding only 0x1E, as
tests/gate/w4_calib reads them) and corpus.manifest.json (public: sources, licences, relative file names, counts,
characters and tokens per source and half, sha256 of both halves; no absolute paths). Tokens: counted by a running
Nibbler server's /tokenize (--server, special tokens parsed as w4_calib does), else estimated (marked so).

usage: python -I corpus.py --gen gen.jsonl [gen2.jsonl ..] --out <dir> [--server http://127.0.0.1:8087]
                           [--budget stdlib=650000,pydoc=300000,nibbler_code=450000,nibbler_docs=300000] [--seed 20261210]
  v2 (2026-12-10, 38 % generated; the w4-pub2-20261210 corpus):
       python -I corpus.py --gen gen.jsonl --out <dir> --server <url> --repo basalt=<path> --repo strata=<path>
           --budget stdlib=700000,pydoc=290000,nibbler_code=165000,nibbler_docs=130000,basalt_code=165000,
                    basalt_docs=130000,strata_code=165000,strata_jsts=165000,strata_docs=130000
           --gen-chars agent=440000,code=200000,think=110000,snippet=75000,prose=65000   (de, zh: all)
"""
import argparse, ast, hashlib, http.client, json, os, random, re, subprocess, sys, urllib.parse, urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SEP = '\n\x1e\n'
DOC_CHARS = 24000


def base_lib():
    """the base installation's Lib folder (a venv's pyvenv.cfg names it as home)"""
    cfg = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(sys.executable))), 'pyvenv.cfg')
    if os.path.exists(cfg):
        for line in open(cfg, encoding='utf-8'):
            k, _, v = line.partition('=')
            if k.strip() == 'home':
                return os.path.join(v.strip(), 'Lib')
    return os.path.join(sys.base_prefix, 'Lib')


# ------------------------------------------------------------------------------------------------ scrubbing
_HOME = re.compile(r'(?:\b[A-Za-z]:|/[a-zA-Z](?=/[Uu]sers/))?(?:\\\\|\\|/)[Uu]sers(?:\\\\|\\|/)[^\\/\s"\'`<>|*?:;,()\[\]{}]+')
_HOMEDASH = re.compile(r'(?<![A-Za-z0-9])[A-Za-z]--[Uu]sers-[A-Za-z0-9_.]+')   # a home path flattened into a folder name
_LAN = re.compile(r'\b(?:192\.168|10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b')
_MAIL = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b')


def scrub(t):
    t = _HOME.sub('<home>', t)
    t = _HOMEDASH.sub('<home>', t)
    t = _LAN.sub('<lan-address>', t)
    return _MAIL.sub('<email>', t)


# ------------------------------------------------------------------------------------------------ sources
STDLIB_SKIP = ('test/', 'site-packages/', 'ensurepip/', '_pyrepl/', 'ctypes/macholib/', 'idlelib/idle_test/',
               '__phello__/', 'pydoc_data/')


def stdlib_files(lib=None, max_bytes=400_000):
    """relative names (forward slashes) of the stdlib's .py files we may use"""
    lib = lib or base_lib()
    out = []
    for d, dirs, files in os.walk(lib):
        dirs[:] = sorted(x for x in dirs if x != '__pycache__')
        for f in sorted(files):
            if not f.endswith('.py'):
                continue
            rel = os.path.relpath(os.path.join(d, f), lib).replace('\\', '/')
            if any(rel.startswith(s) or ('/' + s) in rel for s in STDLIB_SKIP) or '/tests/' in rel:
                continue
            if os.path.getsize(os.path.join(lib, rel)) <= max_bytes:
                out.append(rel)
    return out


def read_stdlib(rel, lib=None):
    return open(os.path.join(lib or base_lib(), rel), encoding='utf-8', errors='replace').read()


def pydoc_topics(lib=None):
    """{topic: text} from pydoc_data/topics.py, read as a literal (ast), never imported"""
    src = open(os.path.join(lib or base_lib(), 'pydoc_data', 'topics.py'), encoding='utf-8').read()
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', '') == 'topics' for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError('no topics in pydoc_data/topics.py')


NIB_CODE = ('.cpp', '.h', '.cu', '.cuh', '.py', '.ps1', '.cmd', '.cmake', '.html')
NIB_SKIP = ('tests/golden/', 'tests/gate/ref/', 'build/')


def nibbler_files(repo=REPO):
    """(code, docs): relative names of the tracked files we may use"""
    names = subprocess.run(['git', '-C', repo, 'ls-files'], capture_output=True, text=True, check=True).stdout.split('\n')
    code, docs = [], []
    for n in sorted(x for x in names if x):
        if any(n.startswith(s) for s in NIB_SKIP) or n.startswith('tools/w4cal/'):
            continue
        base = n.rsplit('/', 1)[-1]
        if n.endswith('.md'):
            docs.append(n)
        elif n.endswith(NIB_CODE) or base == 'CMakeLists.txt':
            code.append(n)
    return code, docs


def read_nibbler(rel, repo=REPO):
    return scrub(open(os.path.join(repo, rel), encoding='utf-8', errors='replace').read().replace('\r\n', '\n'))


def nibbler_commit(repo=REPO):
    return subprocess.run(['git', '-C', repo, 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()


# (d, corpus v2) other MIT repositories: the files of their HEAD commit, read from git as text, never imported or run
REPO_SETS = {   # name -> [(group, extensions, what)]
    'basalt': [('code', ('.cpp', '.hpp', '.cu', '.cuh', '.py'), 'source code (C++, CUDA, Python)'),
               ('docs', ('.md',), 'documentation (Markdown)')],
    'strata': [('code', ('.py', '.cpp', '.hpp', '.h', '.cu', '.cuh'), 'source code (Python, C++, CUDA)'),
               ('jsts', ('.mjs', '.ts', '.tsx'), 'source code (JavaScript, TypeScript)'),
               ('docs', ('.md',), 'documentation (Markdown)')],
}
REPO_SKIP_DIRS = {'third_party', 'thirdparty', '3rdparty', 'vendor', 'vendored', 'external', 'extern', 'deps', 'build',
                  'dist', 'out', 'node_modules', '.venv', 'venv', '.git', '.github', '__pycache__', 'fixtures', 'fixture',
                  'testdata', 'test_data', 'data', '__snapshots__', 'snapshots', 'snapshot', 'bench-results', 'public',
                  'assets', 'golden', 'dpct'}
REPO_SKIP = {'basalt': ('docs/community/',), 'strata': ('docs/bench-results/', 'SUPPORTERS.md')}
REPO_PREFER = {'strata_docs': ('docs/lang/README.de.md', 'docs/lang/README.zh-CN.md')}   # its German / Chinese pages
_GENERATED = re.compile(r'(?i)auto-?generated|@generated|do not edit|generated by|code generated')
_FOREIGN = re.compile(r'(?i)copyright|licen[cs]ed under|spdx-license|apache license|general public license|'
                      r'(?:ported|copied|transcribed|adapted|taken|derived) from')   # someone else's code, maybe


class GitRepo:
    """a git repository read at its HEAD commit (git ls-tree / git show): what was published, not local edits"""

    def __init__(self, name, path):
        self.name, self.path = name, path
        self.commit = self.git('rev-parse', 'HEAD').strip()
        lic = self.show('LICENSE') or ''
        if not lic.lstrip().startswith('MIT License'):
            raise SystemExit(f'{name}: no MIT LICENSE at the top of the repository')
        self.copyright = next((l.strip() for l in lic.splitlines() if l.strip().lower().startswith('copyright')), '')
        url = self.git('config', '--get', 'remote.origin.url', check=False).strip()
        self.origin = re.sub(r'//[^/@]*@', '//', url)

    def git(self, *args, check=True):
        r = subprocess.run(['git', '-C', self.path, *args], capture_output=True)
        if check and r.returncode:
            raise SystemExit(f'git {args[0]} failed in {self.name}')
        return r.stdout.decode('utf-8', 'replace')

    def show(self, rel):
        r = subprocess.run(['git', '-C', self.path, 'show', f'{self.commit}:{rel}'], capture_output=True)
        return None if r.returncode else r.stdout.decode('utf-8', 'replace').replace('\r\n', '\n')

    def files(self, exts, skip=()):
        out = []
        for n in self.git('ls-tree', '-r', '--name-only', self.commit).split('\n'):
            low = n.lower()
            if not n or not low.endswith(exts) or any(n.startswith(s) for s in skip):
                continue
            if any(p in REPO_SKIP_DIRS for p in low.split('/')[:-1]):
                continue
            if low.endswith(('.min.js', '.min.mjs', '.d.ts', '_pb2.py', '.bundle.js', '.dp.cpp', '.dp.hpp')):
                continue   # minified, generated, SYCLomatic output
            if 'fixture' in low.rsplit('/', 1)[-1]:
                continue
            if not low.endswith('.md') and low.startswith('docs/'):
                continue
            out.append(n)
        return sorted(out)


def human_text(t, md=False):
    """None for generated, minified or data-like files, and code whose head names a licence, a copyright or an origin
    elsewhere (vendored or ported code that may not be the repository's own)"""
    if not t or len(t) > 400_000:
        return None
    lines = t.split('\n')
    head = '\n'.join(lines[:30])
    if max(len(l) for l in lines) > (2000 if md else 400) or _GENERATED.search(head):
        return None
    if not md and _FOREIGN.search(head):
        return None
    if sum(c.isdigit() for c in t) > 0.3 * len(t):
        return None
    return t


# ------------------------------------------------------------------------------------------------ documents
def pieces(text, n=DOC_CHARS, keep=200):
    """cut at line ends into pieces of at most n characters (as the 2026-12-09 corpus)"""
    text = text.replace('\x1e', ' ')
    out = []
    while text:
        if len(text) <= n:
            out.append(text)
            break
        cut = text.rfind('\n', n // 2, n)
        cut = n if cut < 0 else cut + 1
        out.append(text[:cut])
        text = text[cut:]
    return [t for t in out if len(t.strip()) > keep]


def conversation_pieces(text, n=DOC_CHARS):
    """a rendered conversation: cut at turn starts; every piece after the first starts with the system turn again"""
    text = text.replace('\x1e', ' ')
    if len(text) <= n:
        return [text]
    turns = re.split(r'(?=<\|im_start\|>)', text)
    turns = [t for t in turns if t]
    head = turns[0] if turns[0].startswith('<|im_start|>system') else ''
    body = turns[1:] if head else turns
    out, cur = [], head
    for t in body:
        if len(cur) + len(t) > n and len(cur) > len(head):
            out.append(cur)
            cur = head
        if len(head) + len(t) > n:   # one turn longer than a piece: its own pieces (the first with the head)
            for i, p in enumerate(pieces(t, n - len(head), keep=0)):
                if i == 0 and len(cur) + len(p) <= n:
                    cur += p
                else:
                    out.append(cur)
                    cur = head + p
            continue
        cur += t
    if len(cur) > len(head) + 200:
        out.append(cur)
    return out


class Counter:
    """tokens of a document: the server's /tokenize (special tokens parsed), else about 3.3 characters per token"""

    def __init__(self, url):
        self.url = url.rstrip('/') if url else ''
        self.conn = None

    def __call__(self, text):
        if not self.url:
            return round(len(text) / 3.3)
        body = json.dumps({'content': text, 'parse_special': True}).encode()
        for attempt in range(3):   # one kept-alive connection (a new one per document can run out of local ports)
            try:
                if self.conn is None:
                    u = urllib.parse.urlsplit(self.url)
                    self.conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=60)
                self.conn.request('POST', '/tokenize', body, {'Content-Type': 'application/json'})
                r = self.conn.getresponse()
                data = r.read()
                if r.status != 200:
                    raise OSError(f'/tokenize: HTTP {r.status}')
                return len(json.loads(data)['tokens'])
            except (OSError, http.client.HTTPException):
                self.conn = None
                if attempt == 2:
                    raise


def take_files(names, read, budget, rng, label, docs, files_used, file_cap=0, prefer=()):
    """whole pieces of shuffled files (the preferred ones first) until budget characters; file_cap: at most that
    many characters of one file (its first pieces)"""
    names = list(names)
    rng.shuffle(names)
    names = [n for n in prefer if n in names] + [n for n in names if n not in prefer]
    used = 0
    for rel in names:
        if used >= budget:
            break
        t = read(rel)
        if not t or len(t) < 300:
            continue
        files_used.append(rel)
        mine = 0
        for d in pieces(t):
            if used >= budget or (file_cap and mine and mine + len(d) > file_cap):
                break
            docs.append({'source': label, 'text': d})
            used += len(d)
            mine += len(d)
    return used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gen', nargs='+', default=[], help="generate.py's JSONL files")
    ap.add_argument('--out', required=True)
    ap.add_argument('--server', default='', help='a running Nibbler server for exact token counts')
    ap.add_argument('--budget', default='stdlib=650000,pydoc=300000,nibbler_code=450000,nibbler_docs=300000',
                    help='characters per source (a) / (b)')
    ap.add_argument('--gen-budget', default='', help='tokens per generated category, e.g. agent=330000 (default: all)')
    ap.add_argument('--gen-chars', default='', help='characters per generated category, e.g. agent=440000 (default: all)')
    ap.add_argument('--repo', action='append', default=[], metavar='NAME=PATH',
                    help='v2: another MIT repository from REPO_SETS (basalt, strata); budget keys NAME_GROUP')
    ap.add_argument('--file-cap', type=int, default=30000, help='v2 repositories: characters per file at most')
    ap.add_argument('--doc-chars', type=int, default=DOC_CHARS)
    ap.add_argument('--seed', type=int, default=20261210)
    a = ap.parse_args()
    budget = {k: int(v) for k, v in (x.split('=') for x in a.budget.split(',') if x)}
    gen_budget = {k: int(v) for k, v in (x.split('=') for x in a.gen_budget.split(',') if x)}
    gen_chars = {k: int(v) for k, v in (x.split('=') for x in a.gen_chars.split(',') if x)}
    rng = random.Random(a.seed)
    count = Counter(a.server)
    lib = base_lib()
    docs, sources = [], {}

    # (a) Python stdlib sources and pydoc topics
    used = []
    py = stdlib_files(lib)
    n = take_files(py, lambda r: read_stdlib(r, lib), budget.get('stdlib', 0), rng, 'python_stdlib', docs, used)
    sources['python_stdlib'] = {'what': "Python's standard library sources (Lib/*.py, read as text)", 'license': 'PSF-2.0',
                                'python': sys.version.split()[0], 'files': sorted('Lib/' + r for r in used)}
    topics = pydoc_topics(lib)
    names = sorted(topics)
    rng.shuffle(names)
    tp, n = [], 0
    for k in names:
        if n >= budget.get('pydoc', 0):
            break
        for d in pieces(topics[k]):
            docs.append({'source': 'python_pydoc_topics', 'text': d})
            n += len(d)
        tp.append(k)
    sources['python_pydoc_topics'] = {'what': "Python's pydoc topics (Lib/pydoc_data/topics.py, read as a literal)",
                                      'license': 'PSF-2.0', 'python': sys.version.split()[0], 'topics': sorted(tp)}
    # (b) Nibbler's own code and docs
    code, md = nibbler_files()
    commit = nibbler_commit()
    for label, names_, key, what in (('nibbler_code', code, 'nibbler_code', 'Nibbler source code'),
                                     ('nibbler_docs', md, 'nibbler_docs', 'Nibbler documentation (Markdown)')):
        used = []
        take_files(names_, read_nibbler, budget.get(key, 0), rng, label, docs, used)
        sources[label] = {'what': what + ', files tracked by git, home paths / LAN addresses / e-mail addresses scrubbed',
                          'license': 'MIT', 'commit': commit, 'files': sorted(used)}
    # (d) other MIT repositories (v2)
    for spec in a.repo:
        name, _, path = spec.partition('=')
        rp = GitRepo(name, path)
        for group, exts, what in REPO_SETS[name]:
            label = f'{name}_{group}'
            names_ = rp.files(exts, REPO_SKIP.get(name, ()))
            md = exts == ('.md',)
            used = []
            take_files(names_, lambda r: human_text(scrub(rp.show(r) or ''), md), budget.get(label, 0), rng, label,
                       docs, used, a.file_cap, REPO_PREFER.get(label, ()))
            sources[label] = {'what': f'{name} {what}: files of the commit, without third-party / vendored folders, '
                                      'build output, test fixtures and data, generated or minified files; home paths / '
                                      'LAN addresses / e-mail addresses scrubbed',
                              'repository': rp.origin, 'license': 'MIT', 'copyright': rp.copyright, 'commit': rp.commit,
                              'files': sorted(used)}
    # (c) generated
    gen = []
    for p in a.gen:
        for line in open(p, encoding='utf-8'):
            if line.strip():
                gen.append(json.loads(line))
    gen.sort(key=lambda r: r['id'])
    by_cat = {}
    for r in gen:
        by_cat.setdefault(r['category'], []).append(r)
    gen_meta = None
    for cat, rs in sorted(by_cat.items()):
        rng.shuffle(rs)
        lim, clim = gen_budget.get(cat), gen_chars.get(cat)
        tok, ch, used = 0, 0, []
        for r in rs:
            if (lim is not None and tok >= lim) or (clim is not None and ch >= clim):
                break
            tok += r.get('text_tokens') or 0
            used.append(r)
            for d in conversation_pieces(scrub(r['text']), a.doc_chars):
                docs.append({'source': 'generated_' + cat, 'text': d})
                ch += len(d)
        gen_meta = gen_meta or rs[0].get('meta', {})
        sources['generated_' + cat] = {
            'what': 'conversations the model wrote itself (generate.py, category ' + cat + ')', 'license': 'model output',
            'conversations': len(used), 'requests': sum(r.get('steps', 1) for r in used),
            'model_tokens': sum(r.get('usage', {}).get('completion_tokens', 0) for r in used),
            'thinking': {e: sum(1 for r in used if r['effort'] == e) for e in sorted({r['effort'] for r in used})},
            'languages': {g: sum(1 for r in used if r.get('lang') == g) for g in sorted({r.get('lang', '') for r in used})},
            'tool_requests': sum(1 for r in used if r.get('tools_style'))}
    # tokens per document, split into halves per source
    for d in docs:
        d['tokens'] = count(d['text'])
    halves = {'A': [], 'B': []}
    for src in sorted({d['source'] for d in docs}):
        ds = [d for d in docs if d['source'] == src]
        rng.shuffle(ds)
        t = {'A': 0, 'B': 0}
        for d in ds:
            h = 'A' if t['A'] <= t['B'] else 'B'
            halves[h].append(d)
            t[h] += d['tokens']
    os.makedirs(a.out, exist_ok=True)
    split, total = {}, hashlib.sha256()
    for h, ds in halves.items():
        rng.shuffle(ds)
        data = SEP.join(d['text'] for d in ds).encode('utf-8')
        with open(os.path.join(a.out, f'corpus_{h}.txt'), 'wb') as f:
            f.write(data)
        total.update(data)
        split[h] = {'file': f'corpus_{h}.txt', 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest(),
                    'docs': len(ds), 'chars': sum(len(d['text']) for d in ds), 'tokens': sum(d['tokens'] for d in ds),
                    'by_source': {s: {'docs': sum(1 for d in ds if d['source'] == s),
                                      'chars': sum(len(d['text']) for d in ds if d['source'] == s),
                                      'tokens': sum(d['tokens'] for d in ds if d['source'] == s)}
                                  for s in sorted({d['source'] for d in ds})}}
    for s, m in sources.items():
        m['docs'] = sum(1 for d in docs if d['source'] == s)
        m['chars'] = sum(len(d['text']) for d in docs if d['source'] == s)
        m['tokens'] = sum(d['tokens'] for d in docs if d['source'] == s)
    man = {'corpus': 'dense_w4 calibration corpus, text that may be published (Nibbler tools/w4cal/corpus.py)',
           'date': '2026-12-10', 'format': 'UTF-8 documents separated by a line holding only 0x1E; tests/gate/w4_calib '
           'reads each in pieces of at most 8192 tokens, special tokens parsed',
           'tokens_counted_by': 'Nibbler /tokenize (Qwen4 tokenizer)' if a.server else 'estimate: characters / 3.3',
           'max_doc_chars': a.doc_chars, 'seed': a.seed,
           'excluded': ["Nibbler tests/golden and tests/gate/ref (the quality gate's held-out set)",
                        'any transcript, user document or repository other than those listed under sources'],
           'scrub': 'repository files and generated text: home folder paths -> <home>, private IPv4 addresses -> '
                    '<lan-address>, e-mail addresses -> <email>',
           'generation': gen_meta, 'sources': sources, 'split': split, 'sha256': total.hexdigest(),
           'docs': len(docs), 'chars': sum(len(d['text']) for d in docs), 'tokens': sum(d['tokens'] for d in docs)}
    json.dump(man, open(os.path.join(a.out, 'corpus.manifest.json'), 'w', encoding='utf-8'), indent=1)
    print(f"{len(docs)} documents, {man['chars']:,} characters, {man['tokens']:,} tokens ({man['tokens_counted_by']})")
    for s, m in sources.items():
        print(f"  {s:34s} {m['docs']:5d} docs {m['chars']:10,d} chars {m['tokens']:9,d} tokens")
    for h, m in split.items():
        print(f"  half {h}: {m['docs']} docs, {m['tokens']:,} tokens, sha256 {m['sha256']}")


if __name__ == '__main__':
    main()
