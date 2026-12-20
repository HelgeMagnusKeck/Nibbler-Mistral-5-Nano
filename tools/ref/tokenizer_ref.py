"""Independent pure-Python reference of the Qwen4 tokenizer (docs/spec/09-tokenizer-chat.md, part A).

Reads the checkpoint's tiktoken.model (base64 token bytes and rank per line) and tokenizer_config.json (names of the
special tokens), pre-splits text with the pattern of the spec (regex module), and merges each piece by rank, lowest
first. Written from the spec; it imports nothing from the checkpoint.

    python -I tools/ref/tokenizer_ref.py            check against tests/golden/basalt/tokenize*.json, exit 0 or 1
    python -I tools/ref/tokenizer_ref.py --encode "text" [--special]
    python -I tools/ref/tokenizer_ref.py --decode 9419 1879
"""
from __future__ import annotations

import base64
import json
import os
import sys
import time
from pathlib import Path

import regex

# NIBBLER_MODEL_DIR: the checkpoint folder elsewhere (tools/release/export.ps1 rebuilds tests/text/golden.bin with it).
MODEL_DIR = Path(os.environ.get("NIBBLER_MODEL_DIR") or r"<models>/RadixArk-Qwen4-35B-A3B-NVFP4")
REPO = Path(__file__).resolve().parents[2]
GOLDEN = REPO / "tests" / "golden" / "basalt"

N_BASE = 248044          # lines in tiktoken.model = ids 0..248043
N_VOCAB = 248320         # base + 276 special ids (248044..248319)

# The pre-split pattern, alternatives in priority order (spec A.3).
PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


class Tokenizer:
    def __init__(self, model_dir: Path = MODEL_DIR):
        self.rank: dict[bytes, int] = {}
        self.token: list[bytes] = []
        for n, line in enumerate((model_dir / "tiktoken.model").read_bytes().split(b"\n"), 1):
            if not line:
                continue
            b64, r = line.split(b" ")
            raw = base64.b64decode(b64, validate=True)
            if int(r) != len(self.token) or raw in self.rank:
                raise ValueError(f"tiktoken.model line {n}: rank {r!r} out of order or duplicate bytes")
            self.rank[raw] = int(r)
            self.token.append(raw)
        if len(self.token) != N_BASE:
            raise ValueError(f"tiktoken.model: {len(self.token)} entries, expected {N_BASE}")
        if any(bytes([b]) not in self.rank for b in range(256)):
            raise ValueError("tiktoken.model: a single byte is missing")
        cfg = json.loads((model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
        names = {int(i): a["content"] for i, a in cfg["added_tokens_decoder"].items()}
        self.special: dict[str, int] = {}
        for i in range(N_BASE, N_VOCAB):
            self.special[names.get(i, f"<|reserved_token_{i}|>")] = i
        self.special_name = {i: s for s, i in self.special.items()}
        # specials never overlap (spec A.4), so the order of the alternatives does not matter
        self.special_re = regex.compile("|".join(regex.escape(s) for s in sorted(self.special, key=len, reverse=True)))
        self.split_re = regex.compile(PATTERN)

    # --- encoding ------------------------------------------------------------------------------------------------
    def bpe(self, piece: bytes) -> list[int]:
        """Rank-based merge of one pre-split piece (spec A.5)."""
        r = self.rank.get(piece)
        if r is not None:                       # a piece that is a token is that token
            return [r]
        parts = [piece[i:i + 1] for i in range(len(piece))]
        while len(parts) > 1:
            best, at = None, -1
            for i in range(len(parts) - 1):     # leftmost lowest rank; strict < keeps the leftmost of equal ranks
                r = self.rank.get(parts[i] + parts[i + 1])
                if r is not None and (best is None or r < best):
                    best, at = r, i
            if best is None:
                break
            parts[at:at + 2] = [parts[at] + parts[at + 1]]
        return [self.rank[p] for p in parts]

    def encode_ordinary(self, text: str, out: list[int]) -> None:
        for m in self.split_re.finditer(text):
            out.extend(self.bpe(m.group().encode("utf-8")))

    def encode(self, text: str, allow_special: bool = False) -> list[int]:
        """Token ids of `text`. allow_special: the literal text of a special token becomes that token."""
        # lone surrogates (only possible from a JSON \\udXXX escape) become U+FFFD, as tiktoken does
        text = text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
        out: list[int] = []
        if not allow_special:
            self.encode_ordinary(text, out)
            return out
        at = 0
        for m in self.special_re.finditer(text):
            self.encode_ordinary(text[at:m.start()], out)   # the scanner sees the end of this part as end of text
            out.append(self.special[m.group()])
            at = m.end()
        self.encode_ordinary(text[at:], out)
        return out

    def encode_bytes(self, data: bytes, allow_special: bool = False) -> list[int]:
        """Bytes that may be invalid UTF-8: each maximal invalid subpart becomes U+FFFD first (spec A.7)."""
        return self.encode(data.decode("utf-8", "replace"), allow_special)

    # --- decoding ------------------------------------------------------------------------------------------------
    def token_bytes(self, i: int) -> bytes:
        if 0 <= i < N_BASE:
            return self.token[i]
        if N_BASE <= i < N_VOCAB:
            return self.special_name[i].encode("utf-8")
        raise ValueError(f"token id {i} out of range")

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.token_bytes(i) for i in ids).decode("utf-8", "replace")


def check() -> int:
    t0 = time.perf_counter()
    tok = Tokenizer()
    print(f"loaded {len(tok.token)} base tokens and {len(tok.special)} special tokens in {time.perf_counter() - t0:.2f} s")
    failures = 0

    cases = json.loads((GOLDEN / "tokenize.json").read_text(encoding="utf-8"))["cases"]
    n_plain = n_special = n_tokens = 0
    for c in cases:
        plain = tok.encode(c["text"], allow_special=False)
        spec = tok.encode(c["text"], allow_special=True)
        ok_plain, ok_spec = plain == c["tokens_plain"], spec == c["tokens"]
        n_plain += ok_plain
        n_special += ok_spec
        n_tokens += len(c["tokens_plain"])
        for ok, mine, gold, mode in ((ok_plain, plain, c["tokens_plain"], "plain"), (ok_spec, spec, c["tokens"], "special")):
            if not ok:
                failures += 1
                k = next((i for i, (a, b) in enumerate(zip(mine, gold)) if a != b), min(len(mine), len(gold)))
                print(f"  MISMATCH {c['name']} ({mode}): first difference at token {k}: mine {mine[k:k + 5]} golden {gold[k:k + 5]}")
        if tok.decode(c["tokens"]) != c["text"] or tok.decode(c["tokens_plain"]) != c["text"]:
            failures += 1
            print(f"  DECODE MISMATCH {c['name']}")
    print(f"tokenize.json: {len(cases)} texts, {n_tokens} plain tokens; "
          f"exact: {n_plain}/{len(cases)} with special tokens as text, {n_special}/{len(cases)} with special tokens parsed")

    big = json.loads((GOLDEN / "tokenize_200kb.json").read_text(encoding="utf-8"))
    gold = big["tokens"] if isinstance(big["tokens"], list) else json.loads(big["tokens"])
    t0 = time.perf_counter()
    mine = tok.encode(big["text"])
    dt = time.perf_counter() - t0
    same = mine == gold
    if not same:
        failures += 1
        k = next((i for i, (a, b) in enumerate(zip(mine, gold)) if a != b), min(len(mine), len(gold)))
        print(f"  MISMATCH 200kb: first difference at token {k}")
    same_special = tok.encode(big["text"], allow_special=True) == gold
    failures += not same_special
    back = tok.decode(gold) == big["text"]
    failures += not back
    print(f"tokenize_200kb.json: {len(big['text'].encode('utf-8'))} bytes, {len(gold)} golden tokens, {len(mine)} mine: "
          f"{'exact' if same else 'DIFFERENT'} (special parsing on: {'exact' if same_special else 'DIFFERENT'}), "
          f"decode {'exact' if back else 'DIFFERENT'}, {dt:.2f} s")
    print("PASS" if failures == 0 else f"FAIL ({failures})")
    return 0 if failures == 0 else 1


def main(argv: list[str]) -> int:
    if len(argv) >= 2 and argv[0] == "--encode":
        ids = Tokenizer().encode(argv[1], allow_special="--special" in argv)
        print(json.dumps(ids))
        return 0
    if argv and argv[0] == "--decode":
        tok = Tokenizer()
        ids = [int(x) for x in argv[1:]]
        print(json.dumps([tok.token_bytes(i).decode("utf-8", "backslashreplace") for i in ids], ensure_ascii=False))
        return 0
    return check()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
