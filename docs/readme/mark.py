# Writes Nibbler's mark for the README title (mark.svg): the nibble grid, four rounded squares in two rows of two,
# the bottom-right one a ring. The geometry is the app's icon (Nibbler-App tools/make-icons.py) on its 1024 design
# grid: margin 120, gap 120, cells 332 with corners of 90, the ring 60 thick (its hole's corners 30). The view box
# is cropped to the glyph, so that a height in the README is the height of the mark itself, as a capital's is.
# One flat colour, the accent, which reads on GitHub's light and dark themes alike; the dashboard draws the same
# shapes inline in its text colour (src/server/dashboard.html, .brand). Run: python docs/readme/mark.py docs/readme/mark.svg
import sys

MARGIN, GAP, CELL, CORNER, RING = 120, 120, 332, 90, 60
ACCENT = "#338ced"  # src/server/dashboard.html --accent


def mark_svg(fill):
    near, far = MARGIN, MARGIN + CELL + GAP
    side = CELL + GAP + CELL
    cells = [f'<rect x="{x}" y="{y}" width="{CELL}" height="{CELL}" rx="{CORNER}"/>'
             for x, y in ((near, near), (far, near), (near, far))]
    # The ring as a stroke centred on a square half a ring inside the cell: its outer edge is the cell with corners
    # of CORNER, its inner edge the hole with corners of CORNER - RING, as in the app's icon.
    h = RING / 2
    ring = (f'<rect x="{far + h:g}" y="{far + h:g}" width="{CELL - RING}" height="{CELL - RING}" '
            f'rx="{CORNER - h:g}" fill="none" stroke="{fill}" stroke-width="{RING}"/>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{MARGIN} {MARGIN} {side} {side}" '
            f'width="{side}" height="{side}" role="img" aria-label="Nibbler">'
            f'<g fill="{fill}">{"".join(cells)}</g>{ring}</svg>\n')


if __name__ == "__main__":
    with open(sys.argv[1], "w", encoding="utf-8", newline="\n") as f:
        f.write(mark_svg(ACCENT))
