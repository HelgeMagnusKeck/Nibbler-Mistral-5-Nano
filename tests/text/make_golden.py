"""Writes tests/text/golden.bin: texts and the token ids the independent tekken reference (tools/nano/tekken_ref.py,
written from docs/nano/10-tokenizer.md) gives for them, for text_tests to reproduce. Deterministic (fixed seeds).

    python -I tests/text/make_golden.py [--tekken PATH]

Texts: this repository's own source and documents (C++, CUDA, Python, PowerShell, CMake, Markdown), the chat prompts of
tests/golden/basalt (Qwen control-token text, ordinary text here), prose made of the letters of 24 scripts, emoji
sequences, combining marks, white-space runs, case changes (camelCase, capitals, titlecase, modifier letters), numbers
of every length and script, long runs of one character, many short random strings over an alphabet of the characters
the pre-split pattern tells apart, special-token names and near misses, invalid UTF-8 and random bytes, and a sample of
every 32nd code point. Each text is encoded as text and, when it holds a special token's name, also with special
tokens (the name becomes its id, the text between names is encoded on its own: Tokenizer::encode_with_special); bytes
that are not valid UTF-8 are read as Python's bytes.decode("utf-8", "replace") reads them.

Also written: token-id sequences with the text Python's bytes.decode("utf-8", "replace") makes of their bytes (special
tokens as their names; for the UTF-8 stream), and the class of every code point by the reference as runs (for the
scanner's table).

Format, little-endian: b"FP4TOKG2"; u32 case count; per case: u8 flags (1: ids with special tokens follow), u32 name
length, name, u32 text length, text, u32 id count, ids as LEB128, [u32 id count, ids]; u32 stream count; per stream:
u32 id count, ids, u32 length, text; u32 run count; per run: u32 first code point, u8 class (0 other, 1 upper, 2 lower,
3 both, 4 mark, 5 number, 6 line end, 7 other white space).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import struct
import sys
import time
from pathlib import Path

import regex

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "nano"))
import tekken_ref as T  # noqa: E402

OUT = Path(__file__).resolve().parent / "golden.bin"
SOURCE_SUFFIXES = {".cpp", ".h", ".cu", ".cuh", ".py", ".ps1", ".md", ".cmd", ".txt", ".cmake"}
SOURCE_BUDGET = 1_000_000
CLASS_CODE = {"O": 0, "U": 1, "l": 2, "B": 3, "M": 4, "N": 5, "R": 6, "W": 7}


def leb128(ids: list[int]) -> bytes:
    out = bytearray()
    for v in ids:
        while v >= 0x80:
            out.append(v & 0x7F | 0x80)
            v >>= 7
        out.append(v)
    return bytes(out)


def repo_sources() -> list[tuple[str, bytes]]:
    files = []
    for top in ("src", "tools", "docs", "lab", "probe"):
        for p in sorted((REPO / top).rglob("*")):
            if p.is_file() and (p.suffix in SOURCE_SUFFIXES or p.name == "CMakeLists.txt") and p.stat().st_size <= 150_000:
                if "__pycache__" in p.parts or p.name == "unicode_tables.inc":
                    continue
                files.append(p)
    files.sort(key=lambda p: (p.suffix, str(p)))
    out, total = [], 0
    rng = random.Random(1)
    rng.shuffle(files)
    for p in files:
        data = p.read_bytes()
        if total + len(data) > SOURCE_BUDGET:
            continue
        total += len(data)
        out.append(("file:" + p.relative_to(REPO).as_posix(), data))
    return out


def basalt_prompts() -> list[tuple[str, bytes]]:
    out = []
    for p in sorted((REPO / "tests" / "golden" / "basalt").glob("*/*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        text = (d.get("prompt") or {}).get("text")
        if isinstance(text, str) and text:
            out.append(("prompt:" + p.parent.name + "/" + p.stem, text.encode("utf-8")))
    return out


def letters(lo: int, hi: int, cls: str = "L") -> list[str]:
    rx = regex.compile(r"\p{%s}" % cls)
    return [chr(c) for c in range(lo, hi + 1) if rx.match(chr(c))]


SCRIPTS = {
    "latin": (letters(0x41, 0x5A) + letters(0x61, 0x7A) * 4 + letters(0xC0, 0x17F), [], "0123456789"),
    "latin_ext": (letters(0x180, 0x24F) + letters(0x1E00, 0x1EFF), letters(0x300, 0x36F, "M"), "0123456789"),
    "greek": (letters(0x391, 0x3C9) + letters(0x1F00, 0x1FBC), [], "0123456789"),
    "cyrillic": (letters(0x400, 0x4FF), [], "0123456789"),
    "armenian": (letters(0x531, 0x587), [], "0123456789"),
    "hebrew": (letters(0x5D0, 0x5EA), letters(0x591, 0x5C7, "M"), "0123456789"),
    "arabic": (letters(0x620, 0x64A) + letters(0x671, 0x6D3), letters(0x64B, 0x65F, "M"), "٠١٢٣٤٥٦٧٨٩"),
    "devanagari": (letters(0x904, 0x939), letters(0x93E, 0x94D, "M"), "०१२३४५६७८९"),
    "bengali": (letters(0x985, 0x9B9), letters(0x9BE, 0x9CD, "M"), "০১২৩৪৫৬৭৮৯"),
    "tamil": (letters(0xB85, 0xBB9), letters(0xBBE, 0xBCD, "M"), "௦௧௨௩௪௫௬௭௮௯"),
    "thai": (letters(0xE01, 0xE30), letters(0xE31, 0xE4E, "M"), "๐๑๒๓๔๕๖๗๘๙"),
    "georgian": (letters(0x10D0, 0x10FA) + letters(0x1C90, 0x1CBF), [], "0123456789"),
    "ethiopic": (letters(0x1200, 0x135A), letters(0x135D, 0x135F, "M"), "፩፪፫፬፭፮፯፰፱"),
    "hangul": (letters(0xAC00, 0xD7A3), [], "0123456789"),
    "kana": (letters(0x3041, 0x3096) + letters(0x30A1, 0x30FA), letters(0x3099, 0x309A, "M"), "０１２３４５６７８９"),
    "cjk": (letters(0x4E00, 0x9FFF), [], "0123456789一二三"),
    "cjk_ext": (letters(0x20000, 0x2A6DF) + letters(0x30000, 0x3134A), [], "0123456789"),
    "khmer": (letters(0x1780, 0x17B3), letters(0x17B6, 0x17D3, "M"), "០១២៣៤៥៦៧៨៩"),
    "myanmar": (letters(0x1000, 0x102A), letters(0x102B, 0x103E, "M"), "၀၁၂၃၄၅၆၇၈၉"),
    "tibetan": (letters(0xF40, 0xF6C), letters(0xF71, 0xF84, "M"), "༠༡༢༣༤༥༦༧༨༩"),
    "sinhala": (letters(0xD85, 0xDC6), letters(0xDCA, 0xDDF, "M"), "0123456789"),
    "mongolian": (letters(0x1820, 0x1878), [], "᠐᠑᠒᠓᠔᠕᠖᠗᠘᠙"),
    "cherokee": (letters(0x13A0, 0x13F5) + letters(0xAB70, 0xABBF), [], "0123456789"),
    "math_alnum": (letters(0x1D400, 0x1D7CB), [], "𝟎𝟏𝟐𝟑𝟒𝟓𝟔𝟕𝟖𝟗"),
}
PUNCT = list(".,;:!?-()\"'«»“”‘’—…/") + ["。", "、", "，", "「", "」", "،", "؟", "।", "॥", "፡", "።", "·"]
SPACES = [" "] * 30 + ["\n", "\n\n", "\t", " ", "　", " \n", "\r\n"]


def prose(rng: random.Random, script: str, size: int) -> str:
    alpha, marks, digits = SCRIPTS[script]
    out, n = [], 0
    while n < size:
        k = rng.randint(1, 12)
        w = []
        for _ in range(k):
            w.append(rng.choice(alpha))
            if marks and rng.random() < 0.35:
                w.append(rng.choice(marks))
        if rng.random() < 0.05:
            w = [rng.choice(digits) for _ in range(rng.randint(1, 8))]
        if rng.random() < 0.03:
            w = [rng.choice(letters(0x61, 0x7A)) for _ in range(rng.randint(2, 9))]  # a Latin word inside
        word = "".join(w)
        if rng.random() < 0.15:
            word += rng.choice(PUNCT)
        if rng.random() < 0.05:
            word = rng.choice(PUNCT) + word
        out.append(word)
        out.append(rng.choice(SPACES))
        n += len(word) + 1
    return "".join(out)


EMOJI = ["😀", "👍", "👍🏽", "👨‍👩‍👧‍👦", "🏳️‍🌈", "🇩🇪", "🇯🇵", "🇺🇸", "❤️", "❤", "1️⃣", "#️⃣", "*️⃣", "🧑🏿‍💻", "👩‍❤️‍👨",
         "🫠", "🦀", "🐍", "✅", "⚠️", "©️", "™", "🔥🔥🔥", "🏴󠁧󠁢󠁳󠁣󠁴󠁿", "🤷‍♂️", "☺︎", "🀄", "🃏", "‍", "️", "︎"]


def emoji_text(rng: random.Random, size: int) -> str:
    out, n = [], 0
    words = ["ok", "done", "Fix", "build", "test", "x", "über", "日本", "42", "", ""]
    while n < size:
        piece = rng.choice(EMOJI) if rng.random() < 0.6 else rng.choice(words)
        out.append(piece)
        out.append(rng.choice(["", "", " ", " ", "\n", "!", ", "]))
        n += len(piece) + 1
    return "".join(out)


MARKS = letters(0x300, 0x36F, "M") + ["⃣", "ั", "ि", "॑", "ִ", "᪰", "︠", "\U0001e000"]


def combining_text(rng: random.Random, size: int) -> str:
    bases = list("aeiouAZnN09 .!-_'\n\t") + ["é", "É", "中", "😀", "ß", " ", "٣", "Ⅻ", "½", "ʰ", "ǅ"]
    out, n = [], 0
    while n < size:
        out.append(rng.choice(bases) if rng.random() < 0.7 else "")
        for _ in range(rng.choice([0, 1, 1, 2, 3, 8])):
            out.append(rng.choice(MARKS))
        n += 3
    return "".join(out)


IDENT_PARTS = ["get", "set", "HTTP", "Server", "url", "URL", "Id", "ID", "x", "X", "my", "Value", "JSON", "parse", "i",
               "Phone", "ǅ", "ʰ", "ㇰ", "É", "é", "Ünï", "ABC", "_", "2", "42", "v1", "Ʃ"]


def identifiers(rng: random.Random, size: int) -> str:
    out, n = [], 0
    while n < size:
        w = "".join(rng.choice(IDENT_PARTS) for _ in range(rng.randint(1, 5)))
        out.append(w)
        out.append(rng.choice([" ", " ", ".", "(", ")", "\n", ", ", "->", "::"]))
        n += len(w) + 1
    return "".join(out)


DIGITS = ["0123456789", "٠١٢٣٤٥٦٧٨٩", "०१२३४५६७८९", "²³¹⁴", "½¼¾", "ⅠⅡⅢⅫ", "０１２３４５６７８９", "𝟎𝟏𝟐"]


def numbers(rng: random.Random, size: int) -> str:
    out, n = [], 0
    while n < size:
        d = rng.choice(DIGITS) if rng.random() < 0.3 else DIGITS[0]
        w = "".join(rng.choice(d) for _ in range(rng.randint(1, 14)))
        out.append(w)
        out.append(rng.choice([" ", ",", ".", "", "x", "\n", " $", "e", "-", ":", "%"]))
        n += len(w) + 1
    return "".join(out)


# characters the pattern tells apart: upper, lower, titlecase, modifier and other letters, marks, digits and other
# numbers, each kind of white space, \r and \n, punctuation and symbols (/ especially), ZWJ, emoji, U+FFFD
ALPHABET = (["a", "b", "z", "A", "B", "Z", "é", "É", "ß", "ǅ", "ʰ", "ʕ", "あ", "ㇰ", "ǀ", "中", "한", "ж", "Ж", "Ᲊ",
             "\U0001e5d0", "Ʃ"] +
            ["́", "̀", "ः", "⃝", "ि", "️", "⃣"] +
            ["0", "7", "9", "٣", "५", "Ⅻ", "½", "²", "\U00010d40"] +
            [" ", " ", " ", "  ", "\t", "\n", "\n", "\r", "\r\n", "\x0b", "\x0c", "\x1c", "\x85", " ", " ",
             " ", " ", "\u2028", "　"] +
            ["'", "'", "’", "!", ".", ",", "-", "_", "(", ")", "<", ">", "[", "]", "|", "/", "/", "\\", "{", "}", "\"",
             "#", "@", "$", "€", "©", "‍", "​", "😀", "🇩🇪", "�", "\x00", "\x7f", ""])


def short_random(rng: random.Random, alphabet: list[str], lo: int, hi: int) -> str:
    return "".join(rng.choice(alphabet) for _ in range(rng.randint(lo, hi)))


def whitespace_text(rng: random.Random) -> str:
    ws = [" ", "\t", "\n", "\r", "\r\n", "\x0b", "\x0c", "\x85", " ", " ", "　", " "]
    tail = ["", "x", "Word", "WORD", "1", "123", "!", "/", "é", "́", "中", " x", "  ", "[INST]", "//"]
    return rng.choice(tail) + "".join(rng.choice(ws) for _ in range(rng.randint(1, 12))) + rng.choice(tail)


def specials_text(rng: random.Random, names: list[str]) -> str:
    near = ["[INST", "[/INST]]", "[[INST]]", "<s", "</s >", "<SPECIAL_1000>", "<SPECIAL_-1>", "[THINK ]", "[think]",
            "<|im_end|>", "<think>", "[TOOL_CALLS", "TOOL_CALLS]", "<<s>>", "[]", "<>", "[/]", "<SPECIAL_999>>",
            "[[/THINK]", "<unk>>", "[ARGS][ARGS]", "</s></s>"]
    common = [n for n in names if not n.startswith("<SPECIAL_")]
    parts = []
    for _ in range(rng.randint(1, 12)):
        r = rng.random()
        if r < 0.25:
            parts.append(rng.choice(common))
        elif r < 0.35:
            parts.append(rng.choice(names))
        elif r < 0.55:
            parts.append(rng.choice(near))
        else:
            parts.append(short_random(rng, ALPHABET, 0, 8))
    return "".join(parts)


def corrupt(rng: random.Random, data: bytes) -> bytes:
    bad = [b"\x80", b"\xbf", b"\xc0", b"\xc1\xbf", b"\xc2", b"\xe0\x80", b"\xe0\x9f\xbf", b"\xe2\x82", b"\xed\xa0\x80",
           b"\xed\xbf\xbf", b"\xef\xbf", b"\xf0\x8f\xbf\xbf", b"\xf0\x9f", b"\xf0\x9f\x98", b"\xf4\x90\x80\x80",
           b"\xf5", b"\xf8\x88\x80\x80\x80", b"\xfe", b"\xff", b"\xc3\x28", b"\xe2\x28\xa1", b"\xf0\x28\x8c\xbc"]
    out = bytearray(data)
    for _ in range(rng.randint(1, 6)):
        at = rng.randint(0, len(out))
        out[at:at] = rng.choice(bad)
    if rng.random() < 0.3 and out:
        del out[rng.randint(0, len(out) - 1)]  # may cut a character in two
    return bytes(out)


def build_cases(tk) -> list[tuple[str, bytes]]:
    rng = random.Random(20261218)
    cases: list[tuple[str, bytes]] = [(f"tests:{i}", s.encode("utf-8")) for i, s in enumerate(T.TEST_STRINGS)]
    cases += repo_sources()
    cases += basalt_prompts()
    for script in SCRIPTS:
        cases.append(("prose:" + script, prose(rng, script, 5000 if script != "latin" else 20000).encode("utf-8")))
    cases.append(("emoji", emoji_text(rng, 15000).encode("utf-8")))
    cases.append(("combining", combining_text(rng, 15000).encode("utf-8")))
    cases.append(("identifiers", identifiers(rng, 30000).encode("utf-8")))
    cases.append(("numbers", numbers(rng, 30000).encode("utf-8")))
    for i in range(8000):
        cases.append((f"alphabet:{i}", short_random(rng, ALPHABET, 1, 24).encode("utf-8")))
    for i in range(1500):
        cases.append((f"whitespace:{i}", whitespace_text(rng).encode("utf-8")))
    for i in range(1000):
        cases.append((f"number:{i}", "".join(rng.choice("0123456789٣²½ ,.") for _ in range(rng.randint(1, 30))).encode()))
    names = list(tk.special_names)
    for i in range(800):
        cases.append((f"special:{i}", specials_text(rng, names).encode("utf-8")))
    cases.append(("special:all", "".join(names).encode("utf-8")))
    runs = ["a", "Z", "é", "中", " ", "\n", "\t", "\r\n", "!", "/", "1", "ab", "aB", "́", "xyz ", "😀", " a", "　", "-",
            "0x", "[", "​", "ʰ"]
    for ch in runs:
        for count in (63, 64, 65, 129, 700, 1100):
            cases.append((f"run:{count}x{ch!r}", (ch * count).encode("utf-8")))
    for count in (191, 192, 193, 1023, 1024, 1025, 2049):  # the long space tokens (up to 1024 bytes)
        cases.append((f"spaces:{count}", (" " * count + "x").encode()))
        cases.append((f"spaces_end:{count}", (" " * count).encode()))
    for n in (65, 100, 300, 1000, 2000):  # one long piece each: the heap merge
        cases.append((f"letters:{n}", "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(n)).encode()))
        cases.append((f"Letters:{n}", "".join(rng.choice("aAbBeEiInNoOsStT") for _ in range(n)).encode()))
        cases.append((f"hanzi:{n}", "".join(rng.choice("的一是不了人我在有他这中大来上国个到说们为子和你地出道") for _ in range(n)).encode()))
        cases.append((f"symbols:{n}", "".join(rng.choice("=-+*/<>!&|^~%") for _ in range(n)).encode()))
        cases.append((f"digits:{n}", "".join(rng.choice("0123456789") for _ in range(n)).encode()))
    # every 32nd code point, separated by nothing or a space (surrogates left out: not encodable)
    cps = [c for c in range(0, 0x110000, 32) if not 0xD800 <= c < 0xE000]
    for sep in ("", " "):
        cases.append((f"codepoints:{sep!r}", sep.join(chr(c) for c in cps).encode("utf-8")))
    # invalid UTF-8
    valid = [d for _, d in cases if len(d) < 400]
    for i in range(1500):
        cases.append((f"invalid:{i}", corrupt(rng, rng.choice(valid))))
    for i in range(500):
        n = rng.randint(1, 300)
        if i % 2:
            data = bytes(rng.randrange(256) for _ in range(n))
        else:  # mostly ASCII with some high bytes
            data = bytes(rng.randrange(128) if rng.random() < 0.8 else rng.randrange(128, 256) for _ in range(n))
        cases.append((f"bytes:{i}", data))
    cases.append(("bytes:64k", bytes(rng.randrange(256) for _ in range(65536))))
    return cases


class Encoder:
    """The reference's encode, a word cache in front (the merge is slow pure Python), and the special-token variant."""

    def __init__(self, tk):
        self.tk = tk
        self.cache: dict[bytes, list[int]] = {}
        names = sorted(tk.special_names, key=len, reverse=True)
        self.names = re.compile("|".join(re.escape(n) for n in names))

    def plain(self, text: str) -> list[int]:
        ids = []
        for piece in T.split(text):
            b = piece.encode("utf-8")
            got = self.cache.get(b)
            if got is None:
                got = [self.tk.id_of_rank(r) for r in T.bpe(self.tk, b)]
                if len(b) <= 64:
                    self.cache[b] = got
            ids.extend(got)
        return ids

    def special(self, text: str) -> list[int]:
        ids, at = [], 0
        for m in self.names.finditer(text):   # names cannot overlap: each ends at its only closing character
            ids += self.plain(text[at:m.start()])
            ids.append(self.tk.special_ids[m.group()])
            at = m.end()
        return ids + self.plain(text[at:])


def build_streams(tk) -> list[tuple[list[int], bytes]]:
    rng = random.Random(7)
    high = [tk.id_of_rank(b) for b in range(0x80, 0x100)]
    out = []
    for i in range(3000):
        ids = []
        for _ in range(rng.randint(1, 40)):
            r = rng.random()
            if r < 0.4:
                ids.append(rng.choice(high))
            elif r < 0.9:
                ids.append(rng.randrange(tk.n_special, tk.vocab_size))
            elif r < 0.95:
                ids.append(rng.randrange(tk.n_special))
            else:
                ids.append(tk.id_of_rank(rng.randrange(128)))
        data = b"".join(T.token_bytes(tk, t, keep_special=True) for t in ids)
        out.append((ids, data.decode("utf-8", "replace").encode("utf-8")))
    return out


def class_runs() -> list[tuple[int, int]]:
    runs, last = [], -1
    for c in range(0x110000):
        k = CLASS_CODE[T.cls(chr(c))]
        if k != last:
            runs.append((c, k))
            last = k
    return runs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tekken", default=T.DEFAULT_TEKKEN)
    a = ap.parse_args()
    t0 = time.perf_counter()
    tk = T.Tekken(a.tekken)
    enc = Encoder(tk)
    cases = build_cases(tk)
    blob = bytearray(b"FP4TOKG2")
    blob += struct.pack("<I", len(cases))
    n_text = n_ids = n_special = 0
    for name, data in cases:
        text = data.decode("utf-8", "replace")
        plain = enc.plain(text)
        special = enc.special(text)
        differ = special != plain
        nb = name.encode("utf-8")
        blob += struct.pack("<BI", 1 if differ else 0, len(nb)) + nb + struct.pack("<I", len(data)) + data
        blob += struct.pack("<I", len(plain)) + leb128(plain)
        if differ:
            blob += struct.pack("<I", len(special)) + leb128(special)
            n_special += 1
        n_text += len(data)
        n_ids += len(plain)
    streams = build_streams(tk)
    blob += struct.pack("<I", len(streams))
    for ids, text in streams:
        blob += struct.pack("<I", len(ids)) + leb128(ids) + struct.pack("<I", len(text)) + text
    runs = class_runs()
    blob += struct.pack("<I", len(runs))
    for c, k in runs:
        blob += struct.pack("<IB", c, k)
    OUT.write_bytes(bytes(blob))
    print(f"{len(cases)} texts, {n_text} bytes, {n_ids} tokens ({n_special} texts differ with special tokens), "
          f"{len(streams)} id streams, {len(runs)} class runs -> {OUT.name} {len(blob)} bytes, "
          f"{time.perf_counter() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
