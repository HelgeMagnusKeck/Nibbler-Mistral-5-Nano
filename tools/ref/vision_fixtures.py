"""Reference fixtures of image prompts for the engine (docs/design/vision.md section 7: T2, T5), made with the media form
of tools/ref/forward_ref.py (an image's rows replace the embedding at its pad cells, three-axis positions, PLE and the
n-gram hash on the pad ids: docs/spec/16-vision-in-the-model.md).

The image rows are stand-ins, not tower output: each row is the BF16 mean of two embedding rows of a 64-token sentence
(rows of the right size that are no row of the table). They are stored in the fixture, so the engine reads the same
bits. Every row's routing is stored too: tests/forward/vision forces it (score mode), as the `ref` test does.

    python -I tools/ref/vision_fixtures.py positions     the position rule on spec 16 3.4 and 2,000 random layouts (no model)
    python -I tools/ref/vision_fixtures.py check         text-only results of forward_ref.py are today's, bit for bit (105 s)
    python -I tools/ref/vision_fixtures.py vision        tests/forward/fixtures/vision.safetensors (20 MB, 289 s)
    python -I tools/ref/vision_fixtures.py vision_long   tests/forward/fixtures/vision_long.safetensors (10 MB, 897 s)
    python -I tools/ref/vision_fixtures.py t2            tests/forward/fixtures/vision_t2.safetensors (0.9 MB, 1 s)
    python -I tools/ref/vision_fixtures.py spread [name] [--free] [--at c,..]  A1 rounding emulated on a fixture (430 s)
    python -I tools/ref/vision_fixtures.py a1 [name]     the forced spread run stored in the fixture as a1_* (T5's
                                                         reference for the image rows and the text after them;
                                                         vision 340 s, vision_long 830 s); the other tensors keep their bits
The A1 emulation of the media form holds rotated K and V in BF16, as the engine's KV cells (forward_ref.py's doc).
Every command but `positions` reads the checkpoint: --model-dir DIR, else forward_ref.py's MODEL_DIR (NIBBLER_MODEL_DIR,
else NIBBLER_MODELS/qwen4-nvfp4, e.g. an installation's %LOCALAPPDATA%/Nibbler/models).
"""
from __future__ import annotations

import importlib.util
import json
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
REPO = HERE.parents[2]


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


fr = load("forward_ref", HERE.with_name("forward_ref.py"))
f32, f64 = np.float32, np.float64
TOP = 256                                     # the engine's kScoreTop: its score mode returns this many ids per row
IM_START, IM_END, THINK, THINK_END = 248045, 248046, 248068, 248069
SYSTEM = "system\nReasoning effort is set to off."
STAND_IN = ("A red apple lies on a wooden kitchen table next to a glass of water, a knife and a folded napkin, in warm "
            "morning light that falls in from a window on the left side of the room, while outside a garden with tall "
            "green trees and a small white fence can be seen under a clear blue sky.")


def bits_equal(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype.kind == "f":
        return np.array_equal(a.view(np.uint32 if a.itemsize == 4 else np.uint64),
                              b.view(np.uint32 if b.itemsize == 4 else np.uint64))
    return np.array_equal(a, b)


# --------------------------------------------------------------------------------------------- positions

def positions() -> int:
    """spec 16 3.4's worked examples and random layouts: rope_index (the get_rope_index walk) == the closed form."""
    bad = 0
    T, IMG, VID = 1000, fr.IMAGE_PAD, fr.VIDEO_PAD
    # example 1: 3 text, vision_start, image 2 x 3, vision_end, 2 text; delta -3
    ids = [T] * 3 + [fr.VISION_START] + [IMG] * 6 + [fr.VISION_END] + [T] * 2
    p, d = fr.rope_index(ids, [(4, 2, 3)])
    want = [(0, 0, 0), (1, 1, 1), (2, 2, 2), (3, 3, 3), (4, 4, 4), (4, 4, 5), (4, 4, 6), (4, 5, 4), (4, 5, 5), (4, 5, 6),
            (7, 7, 7), (8, 8, 8), (9, 9, 9)]
    ok = p.tolist() == [list(w) for w in want] and d == -3
    bad += not ok
    print(f"  {'ok  ' if ok else 'FAIL'} spec 16 3.4 example 1 (image 2 x 3), delta {d}")
    # example 2: 2 text, a video of two 2 x 2 groups with 2-token timestamps and nested markers, 1 text; delta -4
    g = [27, 15, fr.VISION_START]
    ids = [T] * 2 + [fr.VISION_START] + g + [VID] * 4 + [fr.VISION_END] + g + [VID] * 4 + [fr.VISION_END, fr.VISION_END, T]
    p, d = fr.rope_index(ids, [(6, 2, 2), (14, 2, 2)])
    want = [0, 1, 2, 3, 4, 5, (6, 6, 6), (6, 6, 7), (6, 7, 6), (6, 7, 7), 8, 9, 10, 11, (12, 12, 12), (12, 12, 13),
            (12, 13, 12), (12, 13, 13), 14, 15, 16]
    want = [list(w) if isinstance(w, tuple) else [w] * 3 for w in want]
    ok = p.tolist() == want and d == -4
    bad += not ok
    print(f"  {'ok  ' if ok else 'FAIL'} spec 16 3.4 example 2 (two video groups), delta {d}")
    rng = random.Random(16)
    for _ in range(2000):
        ids, spans = [], []
        for _ in range(rng.randint(0, 6)):
            r = rng.random()
            if r < 0.35:
                ids += [T] * rng.randint(1, 9)
            elif r < 0.75:
                gh, gw = rng.randint(1, 7), rng.randint(1, 7)
                ids.append(fr.VISION_START)
                spans.append((len(ids), gh, gw))
                ids += [IMG] * (gh * gw)
                ids.append(fr.VISION_END)
            elif r < 0.9:
                ids.append(fr.VISION_START)
                for _ in range(rng.randint(1, 3)):
                    gh, gw = rng.randint(1, 4), rng.randint(1, 4)
                    ids += [27, 15, fr.VISION_START]
                    spans.append((len(ids), gh, gw))
                    ids += [VID] * (gh * gw)
                    ids.append(fr.VISION_END)
                ids.append(fr.VISION_END)
            else:                                  # the engine's test form: rows over text ids at text positions
                n = rng.randint(1, 9)
                spans.append((len(ids), 0, n))
                ids += [T] * n
        ids.append(T)
        pa, da = fr.rope_index(ids, spans)
        pb, db = fr.rope_closed(len(ids), spans)
        if not (np.array_equal(pa, pb) and da == db and (pa.max(1) <= np.arange(len(ids))).all()):
            bad += 1
            print(f"  FAIL random layout {ids} {spans}: {pa.tolist()} vs {pb.tolist()}")
            break
        if not any(s[1] for s in spans) and not (np.array_equal(pa, np.repeat(np.arange(len(ids))[:, None], 3, 1)) and da == 0):
            bad += 1
            print(f"  FAIL text-only layout is not the cell index: {ids}")
            break
    print(f"  {'ok  ' if not bad else 'FAIL'} 2,000 random layouts: the walk == the closed form, no position above its "
          f"cell, text only (and test-form spans) = the cell index")
    th1 = fr.Model.rope(np.arange(5000))
    th3 = fr.Model.rope(np.repeat(np.arange(5000)[:, None], 3, axis=1))
    ok = bits_equal(th1[0], th3[0]) and bits_equal(th1[1], th3[1])
    bad += not ok
    print(f"  {'ok  ' if ok else 'FAIL'} three axes with t = h = w = p give the 1D cos/sin bits (p < 5000, spec 16 3.8)")
    print(f"RESULT {'FAIL' if bad else 'PASS'}")
    return 1 if bad else 0


# --------------------------------------------------------------------------------------------- check

def check() -> int:
    """Text-only results unchanged: (1) the fixture prompts of `forward_ref.py fixtures` through today's committed
    forward_ref.py (git HEAD) and through this one, every output bit for bit; (2) this one against the committed
    fixture files; (3) the same prompts with a test-form span (gh = 0) carrying the prompts' own embedding rows (the
    media path: row override, [n, 3] positions) against (1)."""
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        head = Path(tmp) / "forward_ref_head.py"
        src = subprocess.run(["git", "-C", str(REPO), "show", "HEAD:tools/ref/forward_ref.py"], capture_output=True,
                             check=True).stdout
        head.write_bytes(src)
        old = load("forward_ref_head", head)
    cases = fr.fixture_cases(None)
    seqs = [c["ids"] for c in cases]
    dump = [c["positions"] for c in cases]
    keys = ["streams", "experts", "expert_weights", "inject", "h", "logits"]
    print("today's forward_ref.py (git HEAD):")
    m_old = old.Model(ck=old.Checkpoint(fr.MODEL_DIR, fr.TSV), log=lambda s: None)
    r_old = m_old.forward(seqs, dump=dump, logits_at=dump)
    print(f"  {r_old['seconds']:.0f} s for {r_old['rows']} rows")
    print("this forward_ref.py:")
    m = fr.Model(log=lambda s: None)
    r_new = m.forward(seqs, dump=dump, logits_at=dump)
    print(f"  {r_new['seconds']:.0f} s for {r_new['rows']} rows")
    for k in keys:
        ok = bits_equal(r_old[k], r_new[k])
        bad += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} (1) {k} {list(np.shape(r_new[k]))}: git HEAD == this file, bit for bit")
    at = 0
    for c in cases:
        n = len(c["positions"])
        fx, _ = fr.read_safetensors(fr.FIXTURES / f"{c['name']}.safetensors")
        same = [k for k in keys if bits_equal(fx[k], r_new[k][at:at + n])]
        ok = len(same) == len(keys) and bits_equal(fx["token_ids"], np.asarray(c["ids"], np.int32))
        bad += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} (2) {c['name']}.safetensors (committed) == this file: "
              f"{'all of ' if ok else 'only '}{', '.join(same)}")
        at += n
    E = m.ck.raw(fr.P + "embed_tokens.weight")
    media = []
    for c in cases:                                  # a test-form span over cells 2 .. 2 + n - 1 of every prompt
        n = min(len(c["ids"]) - 3, 20)
        media.append([(2, 0, n, np.ascontiguousarray(E[np.asarray(c["ids"][2:2 + n], np.int64)]))])
    r_med = m.forward(seqs, dump=dump, logits_at=dump, media=media)
    for k in keys:
        ok = bits_equal(r_old[k], r_med[k])
        bad += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} (3) {k}: media path with the prompts' own rows (gh = 0) == git HEAD")
    print(f"RESULT {'FAIL' if bad else 'PASS'}")
    return 1 if bad else 0


# --------------------------------------------------------------------------------------------- fixtures

def stand_in_rows(m, tok, n: int) -> np.ndarray:
    """n rows (uint16 BF16 bits): row j = BF16 of the mean of the embedding rows of tokens j and j + 1 of STAND_IN."""
    s = tok.encode(STAND_IN)
    while len(s) < n + 1:
        s = s + s
    E = m.ck.raw(fr.P + "embed_tokens.weight")
    a = fr.bf16_to_f64(E[np.asarray(s[:n], np.int64)])
    b = fr.bf16_to_f64(E[np.asarray(s[1:n + 1], np.int64)])
    return (fr.round_bf16(fr.r32(0.5 * (a + b))).view(np.uint32) >> np.uint32(16)).astype(np.uint16)


def top_rows(logits: np.ndarray, k: int = TOP):
    """Per row the k largest logits (value desc, id asc: the engine's ScoreRows order), their log-probabilities and the
    probability mass of all other ids, summed directly; float64 inside, float32 out."""
    n = logits.shape[0]
    ids = np.empty((n, k), np.int32)
    lps = np.empty((n, k), f32)
    rest = np.empty(n, f32)
    ties = 0
    for b in range(0, n, 64):
        z = logits[b:b + 64].astype(f64)
        lp = fr.log_softmax(z)
        part = np.argpartition(-z, k, axis=1)[:, :k]
        for r in range(z.shape[0]):
            c = part[r]
            c = c[np.lexsort((c, -z[r, c]))]                 # value desc, then id asc
            ids[b + r] = c
            lps[b + r] = lp[r, c]
            mask = np.ones(z.shape[1], bool)
            mask[c] = False
            rest[b + r] = np.exp(lp[r, mask]).sum()
            ties += bool(z[r, mask].max() >= z[r, c[-1]])     # the k-th place shared with an id outside: ambiguous set
    if ties:
        print(f"  note: {ties} rows have a logit outside their top {k} equal to the {k}-th")
    return ids, lps, rest


def chat_prompt(tok, user_head: list[int], user_tail: list[int], answer: list[int]) -> list[int]:
    return ([IM_START] + tok.encode(SYSTEM) + [IM_END] + tok.encode("\n") + [IM_START] + tok.encode("user\n") + user_head
            + user_tail + [IM_END] + tok.encode("\n") + [IM_START] + tok.encode("assistant\n") + [THINK, THINK_END]
            + answer)


def build_image_prompt(tok, intro: str, gh: int, gw: int, after: list[int], answer: list[int], cell_mod4: int):
    """The chat prompt with one image after `intro`; the intro is cut by up to 3 tokens so the image's first cell is
    = cell_mod4 (mod 4)."""
    head = tok.encode(intro)
    for cut in range(4):
        h = head[:len(head) - cut]
        ids = chat_prompt(tok, h + [fr.VISION_START] + [fr.IMAGE_PAD] * (gh * gw) + [fr.VISION_END], after, answer)
        a = ids.index(fr.IMAGE_PAD)
        if a % 4 == cell_mod4:
            return ids, a
    raise AssertionError("unreachable")


def write_fixture(path: Path, ids, spans, rows_list, res, dump_pos, meta: dict) -> None:
    T = len(ids)
    pos3, delta = fr.rope_index(ids, spans)
    tid, tlp, rest = top_rows(res["logits"][:T])
    t = {"token_ids": np.asarray(ids, np.int32),
         "spans": np.asarray([[s[0], s[1], s[2]] for s in spans], np.int32),
         "rows": np.concatenate(rows_list),
         "pos3": pos3.astype(np.int32), "rope_delta": np.asarray([delta], np.int32),
         "experts": res["routes"], "top_id": tid, "top_lp": tlp, "rest": rest}
    if dump_pos:
        P = len(dump_pos)
        t.update(positions=np.asarray(dump_pos, np.int32), streams=res["streams"], logits=res["logits"][T:T + P],
                 h=res["h"][T:T + P], inject=res["inject"], expert_weights=res["expert_weights"])
    fr.write_safetensors(path, t, meta)
    top = tid[:, 0]
    marg = tlp[:, 0] - tlp[:, 1]
    print(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB, {T} cells, delta {delta}; top-1 at the last 8 cells "
          f"{top[-8:].tolist()} (margins {np.round(marg[-8:], 2).tolist()})")


def meta_common(tok, ids, spans, res, what: str) -> dict:
    return {"what": what,
            "arithmetic": "forward_ref.py: float32 values, float64 inside every operation; exact BF16/NVFP4/FP8 weights; "
                          "experts W4A16 without activation rounding; media form (rows replace the embedding at the pad "
                          "cells, three-axis positions of get_rope_index, PLE and n-gram on the pad ids)",
            "token_ids": "[T] the prompt; pad cells hold <|image_pad|> 248056",
            "spans": "[S][3] (cell, gh, gw) per image: first pad cell, merged grid; rows = gh * gw",
            "rows": "[N][2048] BF16 bits: the image rows of all spans in order (row j of a span = merged grid cell "
                    "(j // gw, j % gw)); STAND-INS: row j = BF16 of the mean of the embedding rows of tokens j, j + 1 "
                    "of a 64-token sentence, not tower output",
            "pos3": "[T][3] (t, h, w) of every cell (get_rope_index); rope_delta [1] = the shift of later text",
            "experts": "[T][40][8] the reference's routed experts of every cell in rank order (forced routing)",
            "top_id": f"[T][{TOP}] the reference's {TOP} most likely next ids per cell (value desc, id asc); top_lp their "
                      "log-probabilities; rest [T] the probability of all other ids (summed directly)",
            "positions": "[P] cells read by decode windows in the test (after the prompt's image): streams [P][41][8192] "
                         "(0 = embedding copies, l + 1 = after layer l), logits [P][248320], h [P][2048], inject "
                         "[P][40][2][4], expert_weights [P][40][8] as in the ref fixtures (absent: none)",
            "prompt": tok.decode([t for t in ids if t != fr.IMAGE_PAD]).replace("<|vision_start|><|vision_end|>",
                                                                                 "<|vision_start|>[image]<|vision_end|>"),
            "created": time.strftime("%Y-%m-%d"), "seconds": f"{res['seconds']:.0f}"}


def cmd_vision(m, tok) -> int:
    """294 cells: one 4 x 16 image at cells 46..109 (46 = 2 mod 4: group 44 starts on text, group 108 starts inside
    the image and holds <|vision_end|> and text), then text; the last 8 cells are also dumped for windows."""
    gh, gw = 4, 16
    after = tok.encode("Please describe the picture in detail: the objects on the table, their colors, the light, and "
                       "anything that tells us the time of day or the season. Then tell me in one sentence what you "
                       "think the photographer wanted to show, and whether the scene looks staged or natural to you.")
    answer = tok.encode("The picture shows a quiet kitchen early in the morning. A red apple lies on a wooden table, "
                        "next to a glass of water, a knife and a folded napkin. Warm sunlight falls in through a window "
                        "on the left and throws long, soft shadows across the table, which points to the early hours of "
                        "a summer day. Through the window a garden with tall green trees and a small white fence can be "
                        "seen under a clear blue sky. The photographer most likely wanted to show the calm of an "
                        "ordinary morning before the day begins, and the scene looks natural to me, although the careful")
    ids, a = build_image_prompt(tok, "Here is a photo I took during my trip last summer. I would like to know more about "
                                     "what it shows and where it might have been taken.", gh, gw, after, answer, 2)
    rows = stand_in_rows(m, tok, gh * gw)
    spans = [(a, gh, gw, rows)]
    T = len(ids)
    dump = list(range(T - 8, T))
    print(f"vision: {T} cells, image {gh} x {gw} at cells {a}..{a + gh * gw - 1}; dumped cells {dump[0]}..{dump[-1]}")
    res = m.forward([ids], dump=[dump], logits_at=[list(range(T)) + dump], media=[spans], routes=True)
    meta = meta_common(tok, ids, spans, res, "forward_ref.py reference of an image prompt (design T5): routing, the "
                                             "next-token distribution of every cell, streams of the last 8 cells")
    write_fixture(fr.FIXTURES / "vision.safetensors", ids, spans, [rows], res, dump, meta)
    return 0


def cmd_vision_long(m, tok) -> int:
    """2,678 cells, beyond 2,051 (the indexer selects 512 groups of 4 from there on): a 12 x 20 image early (cells
    29..268), then a long document, so the selection weighs group keys rotated at image rows' three-axis positions."""
    gh, gw = 12, 20
    g = json.loads((fr.GOLDEN / "chat" / "12_document_3000.json").read_text(encoding="utf-8"))["prompt"]["token_ids"]
    user = g.index(IM_START, 1)                          # the user turn: <|im_start|> user \n ... <|im_end|>
    body = g[user + 3:g.index(IM_END, user)]
    n_body = 2700 - 60 - gh * gw
    ids, a = build_image_prompt(tok, "Look at this picture first, then read the document below.", gh, gw,
                                tok.encode("\n\n") + body[:n_body], [], 1)
    rows = stand_in_rows(m, tok, gh * gw)
    spans = [(a, gh, gw, rows)]
    T = len(ids)
    print(f"vision_long: {T} cells, image {gh} x {gw} at cells {a}..{a + gh * gw - 1}; selection from cell 2051 on")
    res = m.forward([ids], logits_at=[list(range(T))], media=[spans], routes=True)
    meta = meta_common(tok, ids, spans, res, "forward_ref.py reference of a long image prompt (design T5): routing and "
                                             "the next-token distribution of every cell; QSA selection from cell 2051")
    write_fixture(fr.FIXTURES / "vision_long.safetensors", ids, spans, [rows], res, [], meta)
    return 0


def cmd_t2(m, tok) -> int:
    """T2's input: the first 300 ids of tests/golden/basalt/copy/01 and the BF16 embedding rows of cells 40..259, to be
    read through a test-form span (40, gh = 0, gw = 220): the engine must give the bits of the plain read."""
    g = json.loads((fr.GOLDEN / "copy" / "01_prose_english.json").read_text(encoding="utf-8"))["prompt"]["token_ids"]
    ids = g[:300]
    a, n = 40, 220
    E = m.ck.raw(fr.P + "embed_tokens.weight")
    rows = np.ascontiguousarray(E[np.asarray(ids[a:a + n], np.int64)])
    meta = {"what": "design T2 (injection identity): a text read plainly and through a test-form media span",
            "token_ids": "[300] the first 300 prompt ids of tests/golden/basalt/copy/01_prose_english",
            "spans": "[1][3] (40, 0, 220): gh = 0 is the engine's test form, 220 rows at text positions",
            "rows": "[220][2048] BF16 bits: embed_tokens rows of token_ids[40:260], exactly as in the checkpoint",
            "created": time.strftime("%Y-%m-%d")}
    path = fr.FIXTURES / "vision_t2.safetensors"
    fr.write_safetensors(path, {"token_ids": np.asarray(ids, np.int32), "spans": np.asarray([[a, 0, n]], np.int32),
                                "rows": rows}, meta)
    print(f"{path.name}: {path.stat().st_size / 1e6:.2f} MB, 300 ids, rows of cells {a}..{a + n - 1}")
    return 0


A1_KEYS = ("a1_lp", "a1_rest", "a1_logits_d", "a1_streams_rel")
A1_META = {
    "a1_lp": f"[T][{TOP}] the A1-emulated reference with this fixture's routing forced (forward_ref --emulate-a1 in the "
             "media form: product inputs rounded as the engine's canonical product does, rotated K and V held in BF16 "
             "as the engine's KV cells): log-probabilities of the top_id ids; a1_rest [T] the probability of all other "
             "ids. tests/forward/vision T5 bounds the engine's mean KL over the image rows and over the text after the "
             "image by a multiple of this run's (both against the exact top_lp / rest)",
    "a1_logits_d": "[P] that run's logits max |d| from `logits` at the dumped cells; a1_streams_rel [P] its worst rel. "
                   "L2 from `streams` over the 41 streams of each dumped cell",
}


def cmd_spread(name: str, free: bool = False, at: list[int] | None = None, store: bool = False) -> int:
    """How far the engine's own rounding (design A1, forward_ref --emulate-a1) moves a fixture with its routing forced
    (--free: its own routing): the measure the engine's T5 numbers are read against (the way forward_tests' ref bounds
    were set). Prints per region what vision_tests prints: KL over {the fixture's 256 ids, rest}, the largest
    log-probability difference over those ids and the probability of the id it falls on, top-1 where the fixture's
    margin is >= 0.1; the cells with the largest of each; --at c,c,..: those cells; for the dumped cells streams and
    logits. Beyond 2,051 cells the indexer's group choice is not forced either way.
    store (command `a1`, forced only): writes the run's results into the fixture as a1_* (A1_META); every other tensor
    of the file keeps its bits (checked after the write)."""
    path = fr.FIXTURES / f"{name}.safetensors"
    t, meta = fr.read_safetensors(path)
    ids = t["token_ids"].tolist()
    T = len(ids)
    routes = t["experts"].astype(np.int64)
    spans, off = [], 0
    for c, gh, gw in t["spans"].tolist():
        k = fr.span_rows(gh, gw)
        spans.append((c, gh, gw, t["rows"][off:off + k]))
        off += k

    class Forced(fr.Model):
        def moe(self, x, L, tr=None):           # spec 04 with the experts given; weights from this run's router
            p = f"{fr.P}layers.{L}.mlp."
            lg = fr.r32(self.prod(self.ck.w(p + "gate.weight"), x))
            z = fr.r32(self.prod(self.ck.w(p + "shared_expert_gate.weight"), x))[:, 0]
            idx = routes[:, L, :]
            ls = np.take_along_axis(lg, idx, 1).astype(f64)
            e = np.exp(ls - ls.max(1, keepdims=True))
            wr = fr.r32(e / e.sum(1, keepdims=True))
            Y = np.zeros((x.shape[0], 8, 2048), f32)

            def run(ex):
                rows, ranks = np.nonzero(idx == ex)
                return rows, ranks, self.expert(L, int(ex), x[rows])
            for rows, ranks, Ye in self.pool.map(run, np.unique(idx)):
                Y[rows, ranks] = Ye
            gs = fr.r32(self.prod(self.ck.w(p + "shared_expert.gate_proj.weight"), x))
            us = fr.r32(self.prod(self.ck.w(p + "shared_expert.up_proj.weight"), x))
            s = fr.r32(self.prod(self.ck.w(p + "shared_expert.down_proj.weight"), fr.r32(fr.silu(gs) * us.astype(f64))))
            a = fr.r32(fr.sigmoid(z))
            out = fr.r32(np.einsum("nr,nrc->nc", wr.astype(f64), Y.astype(f64)) + a.astype(f64)[:, None] * s.astype(f64))
            return out, idx.astype(np.int32), wr

    m = (fr.Model if free else Forced)(emulate_a1=True, log=print)
    dump = t["positions"].tolist() if "positions" in t else []
    res = m.forward([ids], dump=[dump], logits_at=[list(range(T)) + dump], media=[spans])
    tid, tlp, rest = t["top_id"].astype(np.int64), t["top_lp"].astype(f64), t["rest"].astype(f64)
    kl, dlp, pw, top = np.empty(T), np.empty(T), np.empty(T), np.empty(T, np.int64)
    a1_lp, a1_rest = np.empty((T, TOP), f32), np.empty(T, f32)
    for r0 in range(0, T, 256):                     # blocks: [T][248320] float64 at once is 5 GB per array
        r1 = min(T, r0 + 256)
        lp = fr.log_softmax(res["logits"][r0:r1])
        g = np.take_along_axis(lp, tid[r0:r1], 1)
        mask = np.ones_like(lp, bool)
        np.put_along_axis(mask, tid[r0:r1], False, 1)
        grest = np.where(mask, np.exp(lp), 0.0).sum(1)
        a1_lp[r0:r1], a1_rest[r0:r1] = g, grest
        rr = rest[r0:r1]
        kl[r0:r1] = (np.exp(tlp[r0:r1]) * (tlp[r0:r1] - g)).sum(1) + np.where(
            rr > 0, rr * (np.log(np.maximum(rr, 1e-300)) - np.log(np.maximum(grest, 1e-30))), 0)
        d = np.abs(g - tlp[r0:r1])
        dlp[r0:r1] = d.max(1)
        pw[r0:r1] = np.exp(np.take_along_axis(tlp[r0:r1], d.argmax(1)[:, None], 1)[:, 0])
        top[r0:r1] = lp.argmax(1)
    decided = tlp[:, 0] - tlp[:, 1] >= 0.1
    a = spans[0][0]
    b = spans[-1][0] + fr.span_rows(spans[-1][1], spans[-1][2])
    regions = [("before the image", 0, a), ("image rows", a, b), ("after the image", b, T)]
    if T > 2051:
        regions.append(("cells >= 2051", 2051, T))
    regions.append(("all", 0, T))
    how = "its own routing" if free else "the fixture's routing forced"
    print(f"{name}: forward_ref --emulate-a1 with {how}, against the exact fixture ({res['seconds']:.0f} s)")
    for nm, c0, c1 in regions:
        if c1 > c0:
            dc = decided[c0:c1]
            print(f"  {nm:18s} {c1 - c0:4d} cells: KL max {kl[c0:c1].max():.2e} (cell {c0 + int(kl[c0:c1].argmax())}) "
                  f"mean {kl[c0:c1].mean():.2e}; log p max |d| {dlp[c0:c1].max():.4f} (cell "
                  f"{c0 + int(dlp[c0:c1].argmax())}); top-1 {int((top[c0:c1] == tid[c0:c1, 0])[dc].sum())}/{int(dc.sum())}")
    print("  largest log p differences: " + ", ".join(
        f"cell {int(c)} {dlp[c]:.3f} (p {pw[c]:.1e})" for c in np.argsort(-dlp)[:10]))
    print("  largest KL: " + ", ".join(f"cell {int(c)} {kl[c]:.1e}" for c in np.argsort(-kl)[:10]))
    for c in at or []:
        print(f"  cell {c}: KL {kl[c]:.2e}, log p max |d| {dlp[c]:.4f} (p {pw[c]:.1e}), top-1 {int(top[c])}, fixture "
              f"{int(tid[c, 0])} (margin {tlp[c, 0] - tlp[c, 1]:.3f})")
    a1_ld, a1_sr = np.empty(len(dump), f32), np.empty(len(dump), f32)
    for k, c in enumerate(dump):
        L = res["logits"][T + k].astype(f64)
        sr = np.linalg.norm(res["streams"][k] - t["streams"][k], axis=1) / np.linalg.norm(t["streams"][k], axis=1)
        a1_ld[k], a1_sr[k] = np.abs(L - t["logits"][k]).max(), sr.max()
        print(f"  dumped cell {c}: streams worst rel. L2 {sr.max():.2e}, logits max |d| {a1_ld[k]:.4f}")
    if dump:
        print(f"  dumped cells: logits max |d| mean {a1_ld.astype(f64).mean():.4f}")
    if not store:
        return 0
    if free:
        raise ValueError("a1: the stored run is the forced one")
    old = {k: v for k, v in t.items() if k not in A1_KEYS}
    new = dict(old, a1_lp=a1_lp, a1_rest=a1_rest)
    if dump:
        new.update(a1_logits_d=a1_ld, a1_streams_rel=a1_sr)
    meta = {k: v for k, v in meta.items() if k not in A1_META}
    meta.update(A1_META, a1_created=time.strftime("%Y-%m-%d"))
    fr.write_safetensors(path, new, meta)
    back, _ = fr.read_safetensors(path)
    same = all(bits_equal(back[k], v) for k, v in old.items()) and all(bits_equal(back[k], v) for k, v in new.items())
    print(f"{path.name}: a1_* written ({path.stat().st_size / 1e6:.1f} MB); the fixture's other {len(old)} tensors "
          f"{'keep their bits' if same else 'CHANGED'}")
    return 0 if same else 1


def main(argv: list[str]) -> int:
    if "--model-dir" in argv:
        i = argv.index("--model-dir")
        fr.MODEL_DIR = Path(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    if argv and argv[0] != "positions" and not (fr.MODEL_DIR / "config.json").is_file():
        print(f"ERROR: no checkpoint at {fr.MODEL_DIR}: pass --model-dir DIR or set NIBBLER_MODELS")
        return 2
    if not argv or argv[0] not in ("positions", "check", "vision", "vision_long", "t2", "spread", "a1"):
        print(__doc__)
        return 2
    if argv[0] == "positions":
        return positions()
    if argv[0] == "check":
        return check()
    if argv[0] == "a1":
        return cmd_spread(argv[1] if len(argv) > 1 else "vision", store=True)
    if argv[0] == "spread":
        free = "--free" in argv
        at = []
        if "--at" in argv:
            at = [int(c) for c in argv[argv.index("--at") + 1].split(",")]
            argv = argv[:argv.index("--at")] + argv[argv.index("--at") + 2:]
        names = [x for x in argv[1:] if not x.startswith("--")]
        return cmd_spread(names[0] if names else "vision", free, at)
    t0 = time.perf_counter()
    m = fr.Model()
    tok = fr.tokenizer()
    rc = {"vision": cmd_vision, "vision_long": cmd_vision_long, "t2": cmd_t2}[argv[0]](m, tok)
    print(f"{time.perf_counter() - t0:.0f} s")
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
