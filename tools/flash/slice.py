"""A slice of the Flash weights as sparse files at the same offsets (for a RAM disk): the tensors of sublayers 0..L-1,
everything that is not a sublayer except vision, and the expert parts of those sublayers. The headers stay whole, so the
loader and the reference open the folder like the full one; bytes outside the slice read as zeros.

Usage: python3 -I slice.py --trunk DIR --vq DIR --out DIR --layers L [--mtp]
Existing complete files are kept (a .done file each), so a larger slice continues a smaller one."""
import argparse
import json
import os
import re
import struct
from pathlib import Path

SKIP = ("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")


def copy(src, dst, off, size):
    end = off + size
    while off < end:
        n = os.copy_file_range(src, dst, min(end - off, 1 << 26), off, off) if False else 0
        if not n:
            b = os.pread(src, min(end - off, 1 << 24), off)
            if not b:
                raise SystemExit("short read")
            os.pwrite(dst, b, off)
            n = len(b)
        os.posix_fadvise(src, off, n, os.POSIX_FADV_DONTNEED)
        off += n


def main():
    ap = argparse.ArgumentParser()
    for a in ("--trunk", "--vq", "--out"):
        ap.add_argument(a, type=Path, required=True)
    ap.add_argument("--layers", type=int, required=True)
    ap.add_argument("--mtp", action="store_true")
    a = ap.parse_args()
    t_out, v_out = a.out / "trunk", a.out / "vq"
    t_out.mkdir(parents=True, exist_ok=True), v_out.mkdir(parents=True, exist_ok=True)

    def wanted(name):
        m = re.match(r"layers\.(\d+)\.", name)
        if m:
            return int(m.group(1)) < a.layers
        return a.mtp if name.startswith("mtp_") else not name.startswith(SKIP)

    for p in list(a.trunk.glob("*.json")) + list(a.vq.glob("*.json")):
        (t_out if p.parent == a.trunk else v_out).joinpath(p.name).write_bytes(p.read_bytes())
    for p in sorted(a.trunk.glob("*.safetensors")):
        tag = t_out / (p.name + ".done")
        have = set(json.loads(tag.read_text())) if tag.exists() else set()
        src, dst = os.open(p, os.O_RDONLY), os.open(t_out / p.name, os.O_RDWR | os.O_CREAT, 0o644)
        n = struct.unpack("<Q", os.pread(src, 8, 0))[0]
        os.ftruncate(dst, p.stat().st_size)
        copy(src, dst, 0, 8 + n)
        head = json.loads(os.pread(src, n, 8))
        for k, t in head.items():
            if k != "__metadata__" and wanted(k) and k not in have:
                copy(src, dst, 8 + n + t["data_offsets"][0], t["data_offsets"][1] - t["data_offsets"][0])
                have.add(k)
        tag.write_text(json.dumps(sorted(have)))
        print(p.name, len(have), "tensors", flush=True)
    for p in sorted(a.vq.glob("*-experts.gguf")):
        m = re.match(r"layer-(\d+)", p.name)
        full = int(m.group(1)) < a.layers if m else a.mtp
        tag = v_out / (p.name + ".done")
        if tag.exists():
            continue
        src, dst = os.open(p, os.O_RDONLY), os.open(v_out / p.name, os.O_RDWR | os.O_CREAT, 0o644)
        size = p.stat().st_size
        os.ftruncate(dst, size)
        copy(src, dst, 0, size if full else min(size, 16 << 20))   # the header and the tensor table
        if full:
            tag.write_text("")
        print(p.name, "whole" if full else "header", flush=True)
    print("DONE", flush=True)


main()
