"""probe.py - compares traces of tests/gate/gate_probe (decode path, debug pass) against a reference trace: per
document the KLD over {reference top-256, rest}, top-1 agreement, routed-expert changes per position and how far the
streams (after layers 1, 5, 10, 20, 30, 40) moved, relative L2. Used for the gate audit (tests/gate/README.md).

    python -I tools/gate/probe.py <reference trace dir> <candidate trace dir> [...] [--positions]

--positions also prints the first 24 positions of every document and then every 16th part of it.
"""
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare import per_doc, read  # noqa: E402

TAPS = [1, 5, 10, 20, 30, 40]


def side(path):
    b = open(path, "rb").read()
    (nd,) = struct.unpack_from("<I", b, 0)
    pos, out = 4, []
    for _ in range(nd):
        (n,) = struct.unpack_from("<I", b, pos)
        pos += 4
        e = np.frombuffer(b, np.int32, n * 320, pos).reshape(n, 40, 8)
        pos += n * 320 * 4
        s = np.frombuffer(b, np.float32, n * 6 * 8192, pos).reshape(n, 6, 8192)
        pos += n * 6 * 8192 * 4
        out.append((e, s))
    return out


def compare(ref, cand, positions):
    _, F = read(os.path.join(ref, "trace.bin"))
    meta, C = read(os.path.join(cand, "trace.bin"))
    SF, SC = side(os.path.join(ref, "trace.side")), side(os.path.join(cand, "trace.side"))
    D = per_doc(F, C)
    print(f"{meta['form']} against {os.path.basename(os.path.normpath(ref))}")
    allk, alla, allf = [], [], []
    for f, d, (ef, sf), (ec, sc) in zip(F, D, SF, SC):
        n = len(f["tokens"])
        rel = np.linalg.norm(sc - sf, axis=2) / np.maximum(np.linalg.norm(sf, axis=2), 1e-30)
        flips = np.array([sum(len(set(ef[p, l]) ^ set(ec[p, l])) // 2 for l in range(40)) for p in range(n)])
        allk.append(d["kld"]), alla.append(d["agree"]), allf.append(flips)
        print(f"  {f['name']:30s} n={n:4d}  KLD mean {d['kld'].mean():.5f} p99 {np.percentile(d['kld'], 99):.4f}  "
              f"top-1 {d['agree'].mean():.4f}  experts changed per position {flips.mean():5.2f} (at {np.mean(flips > 0):.2f} "
              f"of positions)  streams rel. L2, median over positions, after layer "
              + " ".join(f"{l}: {np.median(rel[:, k]):.1e}" for k, l in enumerate(TAPS)))
        if positions:
            for p in list(range(min(24, n))) + list(range(24, n, max(1, n // 16))):
                print(f"     pos {p:4d}  KLD {d['kld'][p]:.2e}  experts changed {flips[p]:3d}  streams "
                      + " ".join(f"{rel[p, k]:.1e}" for k in range(len(TAPS))))
    k, a, fl = np.concatenate(allk), np.concatenate(alla), np.concatenate(allf)
    print(f"  all: {len(k)} positions, KLD mean {k.mean():.5f} p99 {np.percentile(k, 99):.4f}, top-1 {a.mean():.4f}, "
          f"experts changed per position {fl.mean():.2f}")


def main(argv):
    positions = "--positions" in argv
    args = [a for a in argv if not a.startswith("--")]
    if len(args) < 2:
        print(__doc__)
        return 2
    for c in args[1:]:
        compare(args[0], c, positions)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
