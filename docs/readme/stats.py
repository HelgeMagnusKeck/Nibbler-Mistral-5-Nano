# Writes this fork's README scoreboard (stats.svg): one picture of flat tiles on the banner's dark band, the layout of
# Nibbler's. On top what it runs (model, the two machines, memory), then the best numbers of the latest speed test, each
# keyed by its series colour as on the dashboard (writing blue, reading orange), and at the bottom the model and its
# quality against the BF16 reference. The numbers: the best of the user's app runs (src/nano/README.md "Speed in the
# Nibbler app") of server 0.4.8 with start-nano.ps1 -Best, of the 0.4.11 release package (8 at once 332), of the
# 0.4.13 one with the App's options (32 at once 531 on a server with 32 slots) and of 0.4.13 with the App's fastest
# options (2026-12-24: the 4-bit trunk with the published side file, mtp 3 with mtp-auto, wide copy rounds 128, 8 slots:
# rewriting 406.5, editing 224.3, new code 117.4-121.6, prefill 6,281 at 8K and 5,038 at 128K, the mean of the 15
# writing tests 167.0, prose 144.9) and of 0.4.14's development build (pr-nano-1 6d79045) with the App's
# fastest options and --kv-pool, 7 slots (2026-12-24: rewriting 452.3, editing 245.4, new code 128.7-134.0, prefill 5,102
# at 128K, the mean of the 15 writing tests 185.6, prose 144.9), nano_kl of -Best's trunk with kv8 ("Which groups in 4 bits"; the same trunk4
# groups and side file), the context that 0.4.13 run's server reported at 8 slots (pictures on). Change them here and run it again
# (python docs/readme/stats.py docs/readme/stats.svg).
import sys
from xml.sax.saxutils import escape

out = sys.argv[1]
INFO = [  # big text, small text after it, what, detail
    ("Nano", "95B-A7B", "Mistral 5 Nano", "6.7B active, MXFP4 experts"),
    ("RTX Spark", "", "N1X laptops, Windows on Arm", "where it is tested"),
    ("DGX Spark", "", "GB10, Linux (DGX OS)", "works in a user's tests"),
    ("64", "GB", "GPU memory share it needs", "61.4 GiB in use with -Best"),
]
TILES = [  # big number, unit, what, detail, series
    ("452", "tok/s", "rewriting a C++ file", "89 % of the drafts taken", "write"),
    ("245", "tok/s", "editing a file like an agent", "copy drafts from the prompt", "write"),
    ("134", "tok/s", "writing new code, one request", "MTP drafts, 128.7-134.0 in 3 tests", "write"),
    ("531", "tok/s", "32 requests at once, in total", "332 with 8, 42 tok/s each", "write"),
    ("6,281", "tok/s", "prefill, reading a prompt", "5,102 tok/s at 128K tokens", "read"),
    ("186", "tok/s", "mean speed of 15 writing tests", "prose: 145, mean of 6", "write"),
]
MODEL = ("THE MODEL IT RUNS", "mistralai/NemoChonk-Nano-95B-A7B",   # its Hugging Face name ends in -Preview
         "Mistral 5 Ecosystem Open-Weight License · best of 0.4.8, 0.4.11, 0.4.13 and a dev build, Surface Laptop Ultra")
SCORES = [("0.0098", "KL vs BF16, nats", "same top token 96.5 %"), ("221K", "context x 8 slots", "221,184 tokens each")]
SERIES = {"write": "#338ced", "read": "#e76624"}   # src/server/dashboard.html --write, --read
ACCENT, NEUTRAL = "#e5b43c", "#9c9c9c"
BAND, SURFACE, INK, INK2 = "#111111", "#191919", "#efefef", "#9c9c9c"
W, PAD, GAP = 1120, 24, 16
INFO_H, TILE_H, CP_H = 101, 126, 101
H = 2 * PAD + INFO_H + 2 * TILE_H + CP_H + 3 * GAP
SANS = "system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"


def card(s, x, y, w, h, accent):
    s.append(f'<rect x="{x + 0.5:.1f}" y="{y + 0.5:.1f}" width="{w - 1:.1f}" height="{h - 1:.1f}" rx="8" fill="{SURFACE}" '
             'stroke="#ffffff" stroke-opacity="0.1"/>')
    s.append(f'<rect x="{x:.1f}" y="{y + 12:.1f}" width="3" height="{h - 24:.1f}" fill="{accent}"/>')


label = ("Nibbler for Mistral 5 Nano: "
         + "; ".join(" ".join(p for p in (a, b, c) if p) for a, b, c, _ in INFO)
         + ". Speeds: " + "; ".join(f"{n} {u} {w}" for n, u, w, _, _ in TILES) + f". {MODEL[1]}: "
         + "; ".join(f"{n} {w} ({d})" for n, w, d in SCORES))
s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" '
     f'aria-label="{escape(label)}">']
s.append(f'<rect width="{W}" height="{H}" rx="14" fill="{BAND}"/>')
s.append(f'<g font-family="{SANS}">')

# What it runs: four cards across.
y = PAD
w = (W - 2 * PAD - 3 * GAP) / 4
for i, (big, small, what, detail) in enumerate(INFO):
    x = PAD + i * (w + GAP)
    card(s, x, y, w, INFO_H, NEUTRAL)
    tail = f'<tspan font-size="18" font-weight="400" fill="{INK2}" dx="7">{escape(small)}</tspan>' if small else ""
    s.append(f'<text x="{x + 20:.1f}" y="{y + 46:.1f}" font-size="30" font-weight="600" fill="{INK}">{escape(big)}{tail}</text>')
    s.append(f'<text x="{x + 20:.1f}" y="{y + 71:.1f}" font-size="14" fill="{INK}">{escape(what)}</text>')
    s.append(f'<text x="{x + 20:.1f}" y="{y + 89:.1f}" font-size="12" fill="{INK2}">{escape(detail)}</text>')

# The speeds: three by two.
y0 = PAD + INFO_H + GAP
w = (W - 2 * PAD - 2 * GAP) / 3
for i, (num, unit, what, detail, series) in enumerate(TILES):
    c, r = i % 3, i // 3
    x, y = PAD + c * (w + GAP), y0 + r * (TILE_H + GAP)
    card(s, x, y, w, TILE_H, SERIES[series])
    s.append(f'<text x="{x + 22:.1f}" y="{y + 60:.1f}" font-size="44" font-weight="600" fill="{INK}">{escape(num)}'
             f'<tspan font-size="18" font-weight="400" fill="{INK2}" dx="8">{unit}</tspan></text>')
    s.append(f'<text x="{x + 22:.1f}" y="{y + 90:.1f}" font-size="15" fill="{INK}">{escape(what)}</text>')
    s.append(f'<text x="{x + 22:.1f}" y="{y + 113:.1f}" font-size="13" fill="{INK2}">{escape(detail)}</text>')

# The model: one wide card and two scores.
y = y0 + 2 * (TILE_H + GAP)
sw = 184
cw = W - 2 * PAD - 2 * (sw + GAP)
card(s, PAD, y, cw, CP_H, ACCENT)
kicker, name, note = MODEL
s.append(f'<text x="{PAD + 22}" y="{y + 38}" font-size="13" font-weight="600" letter-spacing="1.5" fill="{ACCENT}">{escape(kicker)}</text>')
s.append(f'<text x="{PAD + 22}" y="{y + 67}" font-size="24" font-weight="600" fill="{INK}">{escape(name)}</text>')
s.append(f'<text x="{PAD + 22}" y="{y + 90}" font-size="13" fill="{INK2}">{escape(note)}</text>')
for i, (num, what, detail) in enumerate(SCORES):
    x = PAD + cw + GAP + i * (sw + GAP)
    card(s, x, y, sw, CP_H, NEUTRAL)
    s.append(f'<text x="{x + 20}" y="{y + 48}" font-size="34" font-weight="600" fill="{INK}">{escape(num)}</text>')
    s.append(f'<text x="{x + 20}" y="{y + 72}" font-size="14" fill="{INK}">{escape(what)}</text>')
    s.append(f'<text x="{x + 20}" y="{y + 90}" font-size="12" fill="{INK2}">{escape(detail)}</text>')

s.append('</g>')
s.append('</svg>')
open(out, 'w', encoding='utf-8', newline='\n').write("\n".join(s) + "\n")
