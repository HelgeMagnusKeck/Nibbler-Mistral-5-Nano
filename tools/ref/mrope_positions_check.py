"""Scratch: two independent forms of the 3-axis position rule of Qwen4MoeModel.get_rope_index (modeling_qwen4_moe.py
M:2057-2200), written from my reading, compared on a worked example and on random layouts.

Form A walks the token types group by group as the reference does. Form B is the engine's closed form: text cell c at
c + D(c) on all axes, span k (cells a..a+n-1, merged grid gh x gw) at s = a + D_k: (s, s + j // gw, s + j % gw),
D_{k+1} = D_k + max(gh, gw) - gh * gw."""
import random

IMG, VID = 248056, 248057


def form_a(ids, grids):
    """grids: one (gh, gw) per run of pads (images and video groups in order; video already split per group)."""
    types = [1 if t == IMG else 2 if t == VID else 0 for t in ids]
    out, cur, i, k = [], 0, 0, 0
    while i < len(ids):
        j = i
        while j < len(ids) and types[j] == types[i]:
            j += 1
        if types[i] == 0:
            for q in range(j - i):
                out.append((cur + q,) * 3)
            cur += j - i
        else:
            gh, gw = grids[k]
            k += 1
            assert gh * gw == j - i, "a run of pads must be exactly one grid"
            for y in range(gh):
                for x in range(gw):
                    out.append((cur, cur + y, cur + x))
            cur = max(max(p) for p in out[-(gh * gw):]) + 1
        i = j
    delta = cur - len(ids)
    return out, delta


def form_b(ids, spans):
    """spans: (a, gh, gw) per span, ascending a."""
    out = []
    D = 0
    k = 0
    c = 0
    n = len(ids)
    while c < n:
        if k < len(spans) and c == spans[k][0]:
            a, gh, gw = spans[k]
            s = a + D
            for j in range(gh * gw):
                out.append((s, s + j // gw, s + j % gw))
            D += max(gh, gw) - gh * gw
            c += gh * gw
            k += 1
        else:
            out.append((c + D,) * 3)
            c += 1
    return out, D


def layout(parts):
    """parts: list of ('t', n) text tokens or ('i', gh, gw) image or ('v', [(gh, gw) per group]) video groups with
    a 2-token stand-in for each timestamp text."""
    ids, grids, spans = [], [], []
    for p in parts:
        if p[0] == "t":
            ids += [1000] * p[1]
        elif p[0] == "i":
            ids.append(248053)
            spans.append((len(ids), p[1], p[2]))
            ids += [IMG] * (p[1] * p[2])
            grids.append((p[1], p[2]))
            ids.append(248054)
        else:
            ids.append(248053)                     # the template's own <|vision_start|>
            for gh, gw in p[1]:
                ids += [27, 15]                    # stand-in for the text "<0.5 seconds>"
                ids.append(248053)
                spans.append((len(ids), gh, gw))
                ids += [VID] * (gh * gw)
                grids.append((gh, gw))
                ids.append(248054)
            ids.append(248054)                     # the template's own <|vision_end|>
    return ids, grids, spans


def main():
    ids, grids, spans = layout([("t", 3), ("i", 2, 3), ("t", 2)])
    a, da = form_a(ids, grids)
    b, db = form_b(ids, spans)
    assert a == b and da == db
    print("worked example 1: 3 text, image gh=2 gw=3, 2 text; delta", da)
    for c, (t, p) in enumerate(zip(ids, a)):
        print(f"  cell {c:2d} id {t:6d} -> (t, h, w) = {p}")
    print("  decode: cell c -> c + delta =", [(c, c + da) for c in range(len(ids), len(ids) + 3)])

    ids, grids, spans = layout([("t", 2), ("v", [(2, 2), (2, 2)]), ("t", 1)])
    a, da = form_a(ids, grids)
    b, db = form_b(ids, spans)
    assert a == b and da == db
    print("worked example 2: 2 text, video of 2 groups gh=gw=2 (timestamp text 2 tokens each), 1 text; delta", da)
    for c, (t, p) in enumerate(zip(ids, a)):
        print(f"  cell {c:2d} id {t:6d} -> (t, h, w) = {p}")

    rng = random.Random(7)
    for trial in range(2000):
        parts = []
        for _ in range(rng.randint(0, 6)):
            r = rng.random()
            if r < 0.4:
                parts.append(("t", rng.randint(1, 9)))
            elif r < 0.8:
                parts.append(("i", rng.randint(1, 7), rng.randint(1, 7)))
            else:
                parts.append(("v", [(rng.randint(1, 4), rng.randint(1, 4)) for _ in range(rng.randint(1, 4))]))
        parts.append(("t", 1))
        ids, grids, spans = layout(parts)
        a, da = form_a(ids, grids)
        b, db = form_b(ids, spans)
        assert a == b and da == db, (parts, a, b)
        # text only: positions are the cell index
        if not spans:
            assert all(p == (c, c, c) for c, p in enumerate(a)) and da == 0
        # the delta never makes a position exceed its cell
        assert all(max(p) <= c for c, p in enumerate(a))
    print("2000 random layouts: form A == form B, text-only == cell index, every position <= its cell")


main()
