# qscale_rule.py - checks that every MXFP8 block scale of the checkpoint (`*.qscale_weight`, F32 [out, in/32]) is the
# rule the engine's reference stage ref_mx8 uses instead of reading them (src/nano weights.h PlanOptions::ref_mx8):
# scale = the smallest 2^e >= amax / 448 over the 32 BF16 values of its block. Also counts the BF16 values already on
# that E4M3 grid (docs/nano/08-weights.md 4.2: about 5-6 %, the release rounds them at load).
#
#   python -I tools/nano/qscale_rule.py <checkpoint folder> [--limit N]
#
# Prints a line per family and exits 0 when every block agrees, 1 otherwise. numpy only (memory-mapped reads).
import json
import struct
import sys
from pathlib import Path

import numpy as np


def headers(folder: Path):
    """tensor name -> (file, dtype, shape, absolute offset)."""
    index = json.loads((folder / "consolidated.safetensors.index.json").read_text())
    out = {}
    for fname in sorted(set(index["weight_map"].values())):
        path = folder / fname
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
        base = 8 + n
        for name, t in h.items():
            if name == "__metadata__":
                continue
            out[name] = (path, t["dtype"], t["shape"], base + t["data_offsets"][0])
    return out


def load(info, dtype):
    path, _, shape, off = info
    count = int(np.prod(shape))
    return np.memmap(path, dtype=dtype, mode="r", offset=off, shape=(count,)).reshape(shape)


def pow2_up(v):
    """smallest 2^e >= v for v > 0 (float32), 0 where v == 0."""
    m, e = np.frexp(v)            # v = m 2^e, m in [0.5, 1)
    e = np.where(m == 0.5, e - 1, e)
    return np.where(v > 0, np.ldexp(np.float32(1), e).astype(np.float32), np.float32(0))


def on_e4m3(t):
    """t >= 0 (float32) holds an E4M3 value exactly: at most 448, 3 fraction bits (normal), a multiple of 2^-9 below 2^-6."""
    bits = t.view(np.uint32)
    normal = (t >= np.float32(2.0 ** -6)) & ((bits & np.uint32((1 << 20) - 1)) == 0)
    sub = (t < np.float32(2.0 ** -6)) & (np.floor(t * np.float32(512)) == t * np.float32(512))
    return (t <= np.float32(448)) & (normal | sub)


def family(name):
    for key in ("indexer.wq_b", "shared_experts", "ffn.ffn", "attention.wq", "attention.wk", "attention.wv", "attention.wo"):
        if key in name:
            return ("mtp " if name.startswith("mtp") else "") + key
    return name.split(".")[0]


def main():
    args = sys.argv[1:]
    if not args:
        print("usage: qscale_rule.py <checkpoint folder> [--limit N]")
        return 1
    folder = Path(args[0])
    limit = int(args[args.index("--limit") + 1]) if "--limit" in args else 0
    h = headers(folder)
    names = sorted(n for n in h if n.endswith(".qscale_weight"))
    if limit:
        names = names[:limit]
    fams = {}
    bad_total = 0
    for qn in names:
        wn = qn[: -len("qscale_weight")] + "weight"
        if wn not in h:
            print(f"FAIL {qn}: no {wn}")
            return 1
        winfo, qinfo = h[wn], h[qn]
        if winfo[1] != "BF16" or qinfo[1] != "F32":
            print(f"FAIL {qn}: dtypes {winfo[1]} / {qinfo[1]}")
            return 1
        out, inn = winfo[2]
        if qinfo[2] != [out, inn // 32]:
            print(f"FAIL {qn}: shape {qinfo[2]} for weight {winfo[2]}")
            return 1
        w16 = load(winfo, np.uint16)
        qs = np.asarray(load(qinfo, np.float32))
        f = fams.setdefault(family(qn), [0, 0, 0, 0, 0, 0.0, 1e30, -1e30])  # tensors, blocks, bad, values, on grid, max |w/s|, min/max log2 s
        f[0] += 1
        step = max(1, (1 << 24) // inn)  # rows per piece: about 32 MB of f32
        for r0 in range(0, out, step):
            w = (np.asarray(w16[r0 : r0 + step]).astype(np.uint32) << 16).view(np.float32)
            blocks = w.reshape(w.shape[0], inn // 32, 32)
            amax = np.abs(blocks).max(axis=2)
            mine = pow2_up(amax / np.float32(448))
            theirs = qs[r0 : r0 + step]
            bad = int(np.count_nonzero(mine != theirs))
            if bad and bad_total < 5:
                i = np.argwhere(mine != theirs)[0]
                print(f"  {qn} row {r0 + i[0]} block {i[1]}: amax {amax[i[0], i[1]]!r}, rule {mine[i[0], i[1]]!r}, file {theirs[i[0], i[1]]!r}")
            bad_total += bad
            f[1] += amax.size
            f[2] += bad
            s = np.where(theirs > 0, theirs, np.float32(1))[:, :, None]
            t = np.abs(blocks / s)
            f[3] += t.size
            f[4] += int(np.count_nonzero(on_e4m3(t)))
            f[5] = max(f[5], float(t.max()))
            pos = theirs[theirs > 0]
            if pos.size:
                f[6] = min(f[6], float(np.log2(pos.min())))
                f[7] = max(f[7], float(np.log2(pos.max())))
    print(f"{'family':<24} {'tensors':>7} {'blocks':>11} {'not the rule':>12} {'on E4M3 grid':>12} {'max |w/s|':>9}  scales")
    for k in sorted(fams):
        t, b, bad, v, og, mx, lo, hi = fams[k]
        print(f"{k:<24} {t:>7} {b:>11,} {bad:>12,} {100.0 * og / max(v, 1):>11.2f}% {mx:>9.1f}  2^{lo:.0f}..2^{hi:.0f}")
    print(f"{len(names)} qscale tensors, {sum(f[1] for f in fams.values()):,} blocks, {bad_total:,} not 2^ceil(log2(amax / 448))")
    print("PASS" if bad_total == 0 else "FAIL")
    return 0 if bad_total == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
