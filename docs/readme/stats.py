# Writes Nibbler's README scoreboard (stats.svg): the best numbers of the latest speed test, as flat tiles on the
# banner's dark band, each keyed by its series colour as on the dashboard (writing blue, reading orange).
# The numbers are the user's speed tests: writing 2026-12-17 (server 0.4.2, 37437a8, the speed options; BENCHMARKS.md), new code,
# and 8 at once 2026-12-17 (server 0.4.2), prefill 2026-12-19 (aad6926, what became 0.4.3, with prompt_hc2); change them here
# and run it again (python docs/readme/stats.py docs/readme/stats.svg).
import sys
from xml.sax.saxutils import escape

out = sys.argv[1]
TILES = [  # big number, unit, what, detail, series
    ("1,249", "tok/s", "rewriting a C++ file", "3.5x Basalt, 15x llama.cpp", "write"),
    ("575", "tok/s", "editing a file like an agent", "1.8x Basalt, 7x llama.cpp", "write"),
    ("264", "tok/s", "writing new code, one request", "1.6x Basalt, 4.5x llama.cpp", "write"),
    ("572", "tok/s", "8 requests at once, in total", "1.2x Basalt, 4.3x llama.cpp", "write"),
    ("8,382", "tok/s", "prefill, reading a prompt", "5,582 tok/s at 1M tokens, 1.38x Basalt", "read"),
    ("411", "tok/s", "mean speed of 15 writing tests", "1.9x Basalt, 6.4x llama.cpp", "write"),
]
SERIES = {"write": "#338ced", "read": "#e76624"}   # src/server/dashboard.html --write, --read
BAND, SURFACE, INK, INK2 = "#111111", "#191919", "#efefef", "#9c9c9c"
W, H = 1120, 316
COLS, PAD, GAP = 3, 24, 16
TW = (W - 2 * PAD - (COLS - 1) * GAP) / COLS
TH = (H - 2 * PAD - GAP) / 2
SANS = "system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"

s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" '
     'aria-label="Nibbler speeds: ' + escape("; ".join(f"{n} {u} {w}" for n, u, w, _, _ in TILES)) + '">']
s.append(f'<rect width="{W}" height="{H}" rx="14" fill="{BAND}"/>')
s.append(f'<g font-family="{SANS}">')
for i, (num, unit, what, detail, series) in enumerate(TILES):
    c, r = i % COLS, i // COLS
    x, y = PAD + c * (TW + GAP), PAD + r * (TH + GAP)
    s.append(f'<rect x="{x + 0.5:.1f}" y="{y + 0.5:.1f}" width="{TW - 1:.1f}" height="{TH - 1:.1f}" rx="8" fill="{SURFACE}" '
             'stroke="#ffffff" stroke-opacity="0.1"/>')
    s.append(f'<rect x="{x:.1f}" y="{y + 14:.1f}" width="3" height="{TH - 28:.1f}" fill="{SERIES[series]}"/>')
    s.append(f'<text x="{x + 22:.1f}" y="{y + 60:.1f}" font-size="44" font-weight="600" fill="{INK}">{escape(num)}'
             f'<tspan font-size="18" font-weight="400" fill="{INK2}" dx="8">{unit}</tspan></text>')
    s.append(f'<text x="{x + 22:.1f}" y="{y + 90:.1f}" font-size="15" fill="{INK}">{escape(what)}</text>')
    s.append(f'<text x="{x + 22:.1f}" y="{y + 113:.1f}" font-size="13" fill="{INK2}">{escape(detail)}</text>')
s.append('</g>')
s.append('</svg>')
open(out, 'w', encoding='utf-8', newline='\n').write("\n".join(s) + "\n")
