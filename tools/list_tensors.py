"""Lists every tensor of a safetensors checkpoint from the file headers only (no weights are read).

Writes two files next to each other:
  <out>.tsv           name, dtype, shape, bytes, file, absolute offset of the data in that file
  <out>.patterns.txt  the same, with numbers in names folded into ranges: one line per kind of tensor

usage: python -I tools/list_tensors.py <checkpoint dir> <out prefix>
"""
import json
import re
import struct
import sys
from pathlib import Path


def read_header(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return 8 + n, json.loads(f.read(n))


def ranges(values):
    values = sorted(values)
    out, start, prev = [], values[0], values[0]
    for v in values[1:]:
        if v != prev + 1:
            out.append(f"{start}-{prev}" if prev > start else f"{start}")
            start = v
        prev = v
    out.append(f"{start}-{prev}" if prev > start else f"{start}")
    return ",".join(out)


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    rows = []
    meta = {}
    for st in sorted(src.glob("*.safetensors")):
        base, header = read_header(st)
        for name, t in header.items():
            if name == "__metadata__":
                meta[st.name] = t
                continue
            a, b = t["data_offsets"]
            rows.append((name, t["dtype"], t["shape"], b - a, st.name, base + a))
    rows.sort(key=lambda r: [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", r[0])])
    with open(f"{out}.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("name\tdtype\tshape\tbytes\tfile\toffset\n")
        for name, dtype, shape, size, file, off in rows:
            f.write(f"{name}\t{dtype}\t{'x'.join(map(str, shape)) or 'scalar'}\t{size}\t{file}\t{off}\n")

    groups = {}
    for name, dtype, shape, size, file, off in rows:
        nums = [int(x) for x in re.findall(r"(?<![A-Za-z])\d+(?![A-Za-z])", name)]
        pat = re.sub(r"(?<![A-Za-z])\d+(?![A-Za-z])", "{}", name)
        g = groups.setdefault(pat, {"n": 0, "bytes": 0, "kinds": {}, "nums": [set() for _ in nums]})
        g["n"] += 1
        g["bytes"] += size
        kind = f"{dtype} {'x'.join(map(str, shape)) or 'scalar'}"
        g["kinds"][kind] = g["kinds"].get(kind, 0) + 1
        for s, v in zip(g["nums"], nums):
            s.add(v)
    total = sum(r[3] for r in rows)
    with open(f"{out}.patterns.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# {src}\n# {len(rows)} tensors, {total} bytes ({total / 2**30:.2f} GiB), {len(groups)} kinds\n")
        f.write("# count  total bytes  name with {index ranges}  ->  dtype shape (xN when several)\n")
        for pat, g in groups.items():
            name = pat
            for s in g["nums"]:
                name = name.replace("{}", "{" + ranges(s) + "}", 1)
            kinds = "; ".join(k if c == g["n"] else f"{k} (x{c})" for k, c in g["kinds"].items())
            f.write(f"{g['n']:7d}  {g['bytes']:13d}  {name}  ->  {kinds}\n")
        for file, m in meta.items():
            f.write(f"# metadata {file}: {json.dumps(m)[:2000]}\n")
    print(f"{len(rows)} tensors, {total / 2**30:.2f} GiB, {len(groups)} kinds -> {out}.tsv, {out}.patterns.txt")


if __name__ == "__main__":
    main()
