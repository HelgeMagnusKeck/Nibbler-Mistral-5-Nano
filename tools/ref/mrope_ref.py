"""Reference of the three-axis rotary positions with images and video (docs/spec/16-vision-in-the-model.md 3.2), and
the fixture tests/engine/mrope_cases.txt that tests/engine/mrope_tests.cpp checks src/engine/mrope.cpp against.

The positions are computed here the way the reference model's get_rope_index walks a prompt (written from spec 16
3.2, not from the engine's closed form): video grids are split into one (1, h, w) grid per temporal group, the token
types (1 image pad, 2 video pad, 0 anything else) are cut into runs of equal type, a text run counts on from the
current position on all three axes, a pad run takes the next grid of its kind and gets (s, s + row, s + column) with
s the current position, after which the current position is the run's largest value + 1. rope_delta = the largest
position + 1 - the number of tokens.

    python -I tools/ref/mrope_ref.py            writes tests/engine/mrope_cases.txt and prints a summary
    python -I tools/ref/mrope_ref.py --check    recomputes the fixture and compares it with the file (exit 0 / 1)
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "tests" / "engine" / "mrope_cases.txt"

IMG, VID = 248056, 248057
VS, VE = 248053, 248054


def rope_index(ids: list[int], image_grids: list[tuple[int, int, int]], video_grids: list[tuple[int, int, int]]):
    """Positions [(t, h, w)] per token and rope_delta; grids in the processor's units (patches: t, 2*gh, 2*gw)."""
    grids = {1: list(image_grids), 2: []}
    for t, h, w in video_grids:                       # one image-like grid per temporal group
        grids[2] += [(1, h, w)] * t
    used = {1: 0, 2: 0}
    kind = [1 if x == IMG else 2 if x == VID else 0 for x in ids]
    pos: list[tuple[int, int, int]] = []
    cur = 0
    i = 0
    while i < len(ids):
        j = i
        while j < len(ids) and kind[j] == kind[i]:
            j += 1
        if kind[i] == 0:
            pos += [(cur + q, cur + q, cur + q) for q in range(j - i)]
            cur += j - i
        else:
            t, h, w = grids[kind[i]][used[kind[i]]]
            used[kind[i]] += 1
            gt, gh, gw = t, h // 2, w // 2
            run = [(cur + a, cur + b, cur + c) for a in range(gt) for b in range(gh) for c in range(gw)]
            if len(run) != j - i:
                raise ValueError(f"a run of {j - i} pads at {i} against a grid of {gt}x{gh}x{gw}")
            pos += run
            cur = max(max(p) for p in run) + 1
        i = j
    for k in (1, 2):
        if used[k] != len(grids[k]):
            raise ValueError("more grids than pad runs")
    delta = max((max(p) for p in pos), default=-1) + 1 - len(ids)
    return pos, delta


class Layout:
    """A prompt as the processor lays it out (spec 16 2.2), with the spans the engine is given."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.ids: list[int] = []
        self.images: list[tuple[int, int, int]] = []
        self.videos: list[tuple[int, int, int]] = []
        self.spans: list[tuple[int, int, int]] = []    # (first pad cell, gh, gw)

    def text(self, n: int):
        self.ids += [self.rng.randint(0, 200000) for _ in range(n)]

    def image(self, gh: int, gw: int, markers: bool = True):
        if markers:
            self.ids.append(VS)
        self.spans.append((len(self.ids), gh, gw))
        self.ids += [IMG] * (gh * gw)
        self.images.append((1, 2 * gh, 2 * gw))
        if markers:
            self.ids.append(VE)

    def video(self, groups: int, gh: int, gw: int):
        self.ids.append(VS)                            # the template's own marker around the whole video
        for _ in range(groups):
            self.text(self.rng.randint(3, 6))          # stands in for the timestamp text "<1.5 seconds>"
            self.ids.append(VS)
            self.spans.append((len(self.ids), gh, gw))
            self.ids += [VID] * (gh * gw)
            self.ids.append(VE)
        self.ids.append(VE)
        self.videos.append((groups, 2 * gh, 2 * gw))


def cases() -> list[tuple[str, Layout]]:
    out = []
    rng = random.Random(16)

    def new():
        return Layout(rng)

    lay = new()                                        # spec 16 3.4, example 1 (the text ids differ: positions do not care)
    lay.text(3), lay.image(2, 3), lay.text(2)
    out.append(("spec16_example1", lay))
    lay = new()                                        # spec 16 3.4, example 2 with 2-token timestamps
    lay.text(2)
    lay.ids.append(VS)
    for _ in range(2):
        lay.text(2)
        lay.ids.append(VS)
        lay.spans.append((len(lay.ids), 2, 2))
        lay.ids += [VID] * 4
        lay.ids.append(VE)
    lay.ids.append(VE)
    lay.videos.append((2, 4, 4))
    lay.text(1)
    out.append(("spec16_example2", lay))
    lay = new()
    lay.text(40)
    out.append(("text_only", lay))
    lay = new()                                        # pads at cell 0 (no markers): the rule needs none
    lay.image(3, 5, markers=False), lay.text(7)
    out.append(("span_at_cell_0", lay))
    lay = new()                                        # a tall and a wide image back to back (markers between)
    lay.text(5), lay.image(9, 2), lay.image(2, 11), lay.text(9)
    out.append(("tall_then_wide", lay))
    lay = new()                                        # an 8x8 image: 64 rows, the smallest real image
    lay.text(6), lay.image(8, 8), lay.text(12)
    out.append(("image_64", lay))
    lay = new()                                        # a long prompt with a large image and a video
    lay.text(300), lay.image(32, 48), lay.text(500), lay.video(4, 12, 20), lay.text(200)
    out.append(("long_mixed", lay))
    for k in range(120):                               # random layouts
        lay = new()
        if rng.random() < 0.3:
            lay.text(rng.randint(1, 5))
        for _ in range(rng.randint(0, 6)):
            r = rng.random()
            if r < 0.35:
                lay.text(rng.randint(1, 40))
            elif r < 0.8:
                lay.image(rng.randint(1, 12), rng.randint(1, 12), markers=rng.random() < 0.9)
            else:
                lay.video(rng.randint(1, 4), rng.randint(1, 6), rng.randint(1, 6))
        lay.text(rng.randint(1, 12))
        out.append((f"random_{k:03d}", lay))
    return out


def render() -> str:
    lines = ["# mrope_cases.txt - written by tools/ref/mrope_ref.py (do not edit): per case its spans (first pad cell,",
             "# gh, gw), rope_delta and the (t, h, w) of every cell as the reference's get_rope_index gives them.",
             "# case <name> <cells> <spans> <delta> / span <cell> <gh> <gw> / pos <t h w> x cells"]
    for name, lay in cases():
        pos, delta = rope_index(lay.ids, lay.images, lay.videos)
        lines.append(f"case {name} {len(lay.ids)} {len(lay.spans)} {delta}")
        for c, gh, gw in lay.spans:
            lines.append(f"span {c} {gh} {gw}")
        lines.append("pos " + " ".join(f"{t} {h} {w}" for t, h, w in pos))
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    text = render()
    n = sum(1 for ln in text.splitlines() if ln.startswith("case "))
    if "--check" in argv:
        same = OUT.exists() and OUT.read_text(encoding="utf-8") == text
        print(f"{OUT.name}: {'matches' if same else 'DIFFERS from'} the recomputed {n} cases")
        return 0 if same else 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8", newline="\n")
    cells = sum(int(ln.split()[2]) for ln in text.splitlines() if ln.startswith("case "))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} KB): {n} cases, {cells} cells")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
