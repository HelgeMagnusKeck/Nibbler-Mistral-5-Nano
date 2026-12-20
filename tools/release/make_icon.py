"""Writes installer/nibbler.ico, the shortcuts' icon: the nibble grid (the user's pick of 2026-12-17), white on
transparent, at 16, 24, 32, 48, 64, 128 and 256 pixels. Four rounded squares in a 2 x 2 grid, the bottom-right one
hollow: a nibble, 4 bits. Every size is drawn at its own size with the grid snapped to whole pixels, so the cells and
gaps stay crisp, and the rounded corners anti-aliased by coverage; each is stored as PNG inside the ICO (Windows
Vista and later). Needs numpy.

usage: python -I tools/release/make_icon.py [out.ico]
"""
import os, struct, sys, zlib

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)
# The design grid, 1024 units: margin 120, gap 120, cells 332, corner radius 90; the hollow cell is a ring 60 thick
# whose inner corners have radius 30.
D, MARGIN, GAP, CELL, RADIUS, RING, INNER_R = 1024, 120, 120, 332, 90, 60, 30
SUB = 16                                               # sub-samples a pixel side for the coverage


def layout(size):
    """Whole-pixel margin, cell and gap with 2 margin + 2 cell + gap = size, closest to the design's proportions."""
    k = size / D
    best = None
    for cell in range(1, size // 2 + 1):
        for gap in range(1, size - 2 * cell + 1):
            rest = size - 2 * cell - gap
            if rest < 2 or rest % 2:
                continue
            margin = rest // 2
            err = (cell - CELL * k) ** 2 + (gap - GAP * k) ** 2 + (margin - MARGIN * k) ** 2
            if best is None or err < best[0]:
                best = (err, margin, cell, gap)
    return best[1:]


def rounded(px, py, x0, y0, side, r):
    """True where the sample points lie in the square [x0, x0 + side)^2 with corners of radius r."""
    cx, cy, h = x0 + side / 2, y0 + side / 2, side / 2
    dx = np.maximum(np.abs(px - cx) - (h - r), 0.0)
    dy = np.maximum(np.abs(py - cy) - (h - r), 0.0)
    return (np.abs(px - cx) <= h) & (np.abs(py - cy) <= h) & (dx * dx + dy * dy <= r * r)


def coverage(size):
    """The share of every pixel the grid covers, size x size, 0 to 1."""
    margin, cell, gap = layout(size)
    k = size / D
    r = min(RADIUS * k, cell / 2)
    ring = max(1, round(RING * k))
    inner_r = min(INNER_R * k, (cell - 2 * ring) / 2)
    t = (np.arange(size * SUB) + 0.5) / SUB
    px, py = np.meshgrid(t, t)
    a, b = margin, margin + cell + gap
    ink = rounded(px, py, a, a, cell, r) | rounded(px, py, b, a, cell, r) | rounded(px, py, a, b, cell, r)
    ink |= rounded(px, py, b, b, cell, r) & ~rounded(px, py, b + ring, b + ring, cell - 2 * ring, inner_r)
    return ink.reshape(size, SUB, size, SUB).mean(axis=(1, 3))


def png(size):
    alpha = np.rint(255 * coverage(size)).astype(np.uint8)
    rgba = np.full((size, size, 4), 255, np.uint8)
    rgba[:, :, 3] = alpha
    rows = b''.join(b'\x00' + rgba[y].tobytes() for y in range(size))      # filter type 0 on every row

    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data) & 0xFFFFFFFF)
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', size, size, 8, 6, 0, 0, 0)) +
            chunk(b'IDAT', zlib.compress(rows, 9)) + chunk(b'IEND', b''))


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, 'installer', 'nibbler.ico')
    images = [png(s) for s in SIZES]
    head = struct.pack('<HHH', 0, 1, len(images))
    offset = len(head) + 16 * len(images)
    entries, data = b'', b''
    for s, im in zip(SIZES, images):
        entries += struct.pack('<BBBBHHII', s % 256, s % 256, 0, 0, 1, 32, len(im), offset + len(data))
        data += im
    with open(out, 'wb') as f:
        f.write(head + entries + data)
    print(f'{out}: {len(SIZES)} sizes ({", ".join(map(str, SIZES))} px), {len(head + entries + data):,} bytes')
    for s in SIZES:
        m, c, g = layout(s)
        print(f'  {s:3} px: margin {m}, cells {c}, gap {g}, ring {max(1, round(RING * s / D))}')


if __name__ == '__main__':
    main()
