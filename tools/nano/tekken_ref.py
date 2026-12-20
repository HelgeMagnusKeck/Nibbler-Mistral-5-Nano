"""Reference tokenizer for Mistral 5 Nano's tekken.json ("v15"), written from 10-tokenizer.md.

A second, slow implementation in plain Python to check a C++ port against: a hand-written pre-split scanner (no
regular expression), tiktoken-style byte-pair merging by rank, decode. It only reads tekken.json; the `regex` module
(installed in the venv) serves as the Unicode database for the character classes and, in --check, as an independent
oracle for the pre-split (it runs the pattern from tekken.json itself).

Usage (always with -I):
  python -I tekken_ref.py [--tekken PATH] [--check N] [--vocab-stats] [--tests OUT.json] [--encode TEXT]
"""

import argparse
import base64
import json
import random
import sys

import regex

DEFAULT_TEKKEN = r"D:\Models\Mistral-5-Nano-95B-A7B-Preview\tekken.json"


# ---------------------------------------------------------------- loading

class Tekken:
    def __init__(self, path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        cfg = d["config"]
        self.pattern = cfg["pattern"]
        self.version = cfg["version"]
        self.n_special = cfg["default_num_special_tokens"]          # 1000
        self.vocab_size = cfg["default_vocab_size"]                 # 262144
        inner = self.vocab_size - self.n_special                    # 261144 base tokens are used
        vocab = d["vocab"][:inner]
        self.tokens = []                                            # rank -> bytes
        self.ranks = {}                                             # bytes -> rank
        for i, e in enumerate(vocab):
            assert e["rank"] == i
            b = base64.b64decode(e["token_bytes"])
            assert i >= 256 or b == bytes([i])
            assert b not in self.ranks
            self.tokens.append(b)
            self.ranks[b] = i
        specials = list(d["special_tokens"])
        names = [s["token_str"] for s in specials]
        for i in range(len(specials), self.n_special):              # filler, as mistral-common makes it
            names.append(f"<SPECIAL_{i}>")
        for i, s in enumerate(specials):
            assert s["rank"] == i
        self.special_names = names                                  # id -> text, ids 0..999
        self.special_ids = {n: i for i, n in enumerate(names)}
        self.model_settings_builder = d.get("model_settings_builder")

    # id of a base token = rank + 1000
    def id_of_rank(self, r):
        return r + self.n_special


# ---------------------------------------------------------------- character classes

_U = regex.compile(r"[\p{Lu}\p{Lt}]")
_LL = regex.compile(r"\p{Ll}")
_B = regex.compile(r"[\p{Lm}\p{Lo}]")
_M = regex.compile(r"\p{M}")
_N = regex.compile(r"\p{N}")
_WS = regex.compile(r"\p{White_Space}")
_cls_cache = {}


def cls(ch):
    """One of: U (Lu Lt), l (Ll), B (Lm Lo), M (marks), N (numbers), R (CR LF), W (other white space), O (other)."""
    c = _cls_cache.get(ch)
    if c is None:
        if ch in "\r\n":
            c = "R"
        elif _WS.match(ch):
            c = "W"
        elif _U.match(ch):
            c = "U"
        elif _LL.match(ch):
            c = "l"
        elif _B.match(ch):
            c = "B"
        elif _M.match(ch):
            c = "M"
        elif _N.match(ch):
            c = "N"
        else:
            c = "O"
        _cls_cache[ch] = c
    return c


UPPER = set("UBM")      # [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
LOWER = set("lBM")      # [\p{Ll}\p{Lm}\p{Lo}\p{M}]
PREFIX = set("MWO")     # [^\r\n\p{L}\p{N}]
PUNCT = set("MO")       # [^\s\p{L}\p{N}]
SPACE = set("RW")       # \s


# ---------------------------------------------------------------- pre-split (hand-written scanner)

def _word_core(k, q, n):
    """U* Lw+ at q with backtracking: end of the match or -1. k = list of classes."""
    r = q
    while r < n and k[r] in UPPER:
        r += 1
    if r < n and k[r] == "l":                 # the upper run is followed by a lower-only letter: take the lower run
        e = r
        while e < n and k[e] in LOWER:
            e += 1
        return e
    j = r - 1                                 # else give back: the last character of the run that can be "lower"
    while j >= q and k[j] not in LOWER:
        j -= 1
    return j + 1 if j >= q else -1


def piece_end(t, k, p):
    n = len(t)
    c = k[p]
    # A1: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
    if c in PREFIX and p + 1 < n:
        e = _word_core(k, p + 1, n)
        if e > 0:
            return e
    e = _word_core(k, p, n)
    if e > 0:
        return e
    # A2: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*  (here: a run of Lu/Lt only)
    q = p + 1 if c in PREFIX else p
    if q < n and k[q] in UPPER:
        r = q
        while r < n and k[r] in UPPER:
            r += 1
        while r < n and k[r] in LOWER:
            r += 1
        return r
    # A3: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))  -> right-aligned groups of three (A4 \p{N}{1,2} is never reached)
    if c == "N":
        r = p
        while r < n and k[r] == "N":
            r += 1
        m = (r - p) % 3
        return p + (m if m else 3)
    # A5: ' ?[^\s\p{L}\p{N}]+[\r\n/]*'  (the optional space is U+0020 only)
    q = -1
    if c in PUNCT:
        q = p
    elif t[p] == " " and p + 1 < n and k[p + 1] in PUNCT:
        q = p + 1
    if q >= 0:
        r = q
        while r < n and k[r] in PUNCT:
            r += 1
        while r < n and t[r] in "\r\n/":
            r += 1
        return r
    # A6-A8: white space
    assert c in SPACE
    r = p
    last_nl = -1
    while r < n and k[r] in SPACE:
        if k[r] == "R":
            last_nl = r
        r += 1
    if last_nl >= 0:                          # A6 \s*[\r\n]+
        return last_nl + 1
    if r == n or r - p == 1:                  # A7 to the end of the text, or A8 a single character
        return r
    return r - 1                              # A7 \s+(?!\S): leave the last one for the next piece


def split(text):
    k = [cls(ch) for ch in text]
    out = []
    p = 0
    while p < len(text):
        e = piece_end(text, k, p)
        assert e > p
        out.append(text[p:e])
        p = e
    return out


# ---------------------------------------------------------------- byte-pair merge

def bpe(tk, piece, whole_first=True):
    """Ranks of one piece's bytes, as tiktoken computes them."""
    if whole_first:
        r = tk.ranks.get(piece)
        if r is not None:
            return [r]
    parts = [piece[i:i + 1] for i in range(len(piece))]
    while len(parts) > 1:
        best, at = None, -1
        for i in range(len(parts) - 1):
            r = tk.ranks.get(parts[i] + parts[i + 1])
            if r is not None and (best is None or r < best):   # strict <: the leftmost of equal ranks wins
                best, at = r, i
        if best is None:
            break
        parts[at:at + 2] = [parts[at] + parts[at + 1]]
    return [tk.ranks[p] for p in parts]


def encode(tk, text):
    """Token ids (base tokens offset by 1000) of `text`; special-token text is ordinary text. No BOS."""
    ids = []
    for piece in split(text):
        ids.extend(tk.id_of_rank(r) for r in bpe(tk, piece.encode("utf-8")))
    return ids


def token_bytes(tk, i, keep_special=True):
    if 0 <= i < tk.n_special:
        return tk.special_names[i].encode("utf-8") if keep_special else b""
    return tk.tokens[i - tk.n_special]


def decode(tk, ids, keep_special=False):
    """mistral-common's default drops special tokens (IGNORE); keep_special=True writes their names (KEEP)."""
    return b"".join(token_bytes(tk, i, keep_special) for i in ids).decode("utf-8", "replace")


# ---------------------------------------------------------------- tests

TEST_STRINGS = [
    "Hello, world!",
    "Hello world",
    " leading space",
    "HelloWorld HTTPServer getHTTPResponse iPhone",
    "UPPER CASE TEXT",
    "don't you're I'll we've",
    "1",
    "12",
    "123",
    "1234",
    "1234567",
    "Pi is 3.14159, year 2026, $1,234,567.89",
    "x²³ ½ ٣٤٥",
    "int main() {\n    return 0;\n}\n",
    "def f(x):\n\tif x:\n\t\treturn x  # comment\r\n",
    "a  b   c    d",
    "line one\n\n\nline two   \n  end  ",
    "trailing spaces   ",
    "path/to/file.txt // comment\n/* block */",
    "<think>[INST]not special[/INST]</s>",
    "Grüße aus Köln – naïve café résumé",
    "Привет, мир! Как дела?",
    "你好，世界。今天天气很好。",
    "こんにちは、世界！カタカナ",
    "안녕하세요 세계",
    "مرحبا بالعالم",
    "नमस्ते दुनिया",
    "emoji 👍🏽 family 👨‍👩‍👧 flags 🇩🇪",
    "e\u0301 combining a\u0300\u0301 !\u0301x",
    "{\"city\": \"Paris\", \"days\": [1, 2]}",
    "Ünïcödé\u00a0nbsp\u3000ideographic",
    "\t\tindented\n",
]


def check_split(tk, n_random, seed=1):
    """The hand scanner against the regex module running tekken.json's pattern."""
    pat = regex.compile(tk.pattern)
    alphabet = list("aAbZzé Éǅʰあㇰǀ\u0301\u0300\u0903\u20dd" "09٣²½Ⅻ" "\r\n\t \u00a0\u3000\u2028" ".,!?/'\"()[]{}<>-_#$€😀\u200d\x00\x1c")
    rnd = random.Random(seed)
    cases = list(TEST_STRINGS)
    for _ in range(n_random):
        cases.append("".join(rnd.choice(alphabet) for _ in range(rnd.randint(1, 24))))
    for _ in range(n_random // 4):
        s = []
        for _ in range(rnd.randint(1, 16)):
            cp = rnd.randint(0, 0x10FFFF)
            if 0xD800 <= cp < 0xE000:
                cp = 0x20
            s.append(chr(cp))
        cases.append("".join(s))
    bad = 0
    for s in cases:
        a = split(s)
        b = [m.group() for m in pat.finditer(s)]
        if a != b:
            bad += 1
            if bad <= 10:
                print("MISMATCH", repr(s), a, b)
    print(f"pre-split check: {len(cases)} texts, {bad} mismatches against the regex module")
    return bad == 0


def vocab_stats(tk):
    lens = [len(t) for t in tk.tokens]
    print("base tokens:", len(tk.tokens), "longest:", max(lens), "bytes")
    for lim in (16, 32, 64, 128, 255, 256, 512):
        print(f"  tokens longer than {lim} bytes: {sum(1 for x in lens if x > lim)}")
    longest = sorted(range(len(lens)), key=lambda i: -lens[i])[:8]
    for i in longest:
        print(f"  rank {i} id {i + tk.n_special}: {len(tk.tokens[i])} bytes, {tk.tokens[i][:40]!r}...")
    bad_utf8 = 0
    for t in tk.tokens:
        try:
            t.decode("utf-8")
        except UnicodeDecodeError:
            bad_utf8 += 1
    print("  tokens that are not valid UTF-8 on their own:", bad_utf8)
    # tokens that byte-pair merging of their own bytes does not produce (reachable only as a whole piece)
    unreach = []
    for i, t in enumerate(tk.tokens):
        if len(t) > 1 and bpe(tk, t, whole_first=False) != [i]:
            unreach.append(i)
    print("  tokens not produced by merging their own bytes:", len(unreach),
          "e.g.", [(i + tk.n_special, tk.tokens[i]) for i in unreach[:5]])
    # a token whose bytes the pre-split would cut can never be produced
    uncut = 0
    for i, t in enumerate(tk.tokens):
        try:
            s = t.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if len(split(s)) > 1:
            uncut += 1
    print("  valid-UTF-8 tokens that the pre-split cuts (unreachable from text):", uncut)


def write_tests(tk, path):
    out = []
    for s in TEST_STRINGS:
        ids = encode(tk, s)
        assert decode(tk, ids) == s
        out.append({"text": s, "pieces": split(s), "ids": ids})
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"tokenizer": "tekken.json v15 (Mistral 5 Nano)", "bos": tk.special_ids["<s>"],
                   "note": "ids without BOS; base token id = rank + 1000", "cases": out},
                  f, ensure_ascii=False, indent=1)
    print("wrote", path, len(out), "cases")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tekken", default=DEFAULT_TEKKEN)
    ap.add_argument("--check", type=int, default=0, help="random texts for the pre-split check")
    ap.add_argument("--vocab-stats", action="store_true")
    ap.add_argument("--tests", help="write the test strings with ids to this JSON file")
    ap.add_argument("--encode", help="print the pieces and ids of a text")
    a = ap.parse_args()
    tk = Tekken(a.tekken)
    print(f"tekken {tk.version}: {len(tk.tokens)} base + {tk.n_special} special = {tk.vocab_size}")
    ok = True
    if a.check:
        ok = check_split(tk, a.check)
    if a.vocab_stats:
        vocab_stats(tk)
    if a.tests:
        write_tests(tk, a.tests)
    if a.encode is not None:
        print(split(a.encode))
        print(encode(tk, a.encode))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
