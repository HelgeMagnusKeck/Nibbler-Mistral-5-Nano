"""Paired gate comparison of two dense_w4 side files (2026-12-20, branch pr-w4pub3): B - A on the same blocks.

Both candidate folders were written by tests/gate/gate_run with --ref tests/gate/ref (forced: --force tests/gate/ref).
Per bootstrap unit (blocks of 32 first-seen positions forced, whole documents free, as tools/gate/compare.py) the
difference of the sums, resampled together (2,000 resamples, compare.py's seed): forced output delta NLL (the budget's
number), mean KLD below 2,048, delta NLL of all positions, each with its 90 % interval; then the output delta NLL by
document group (prose / chat and document Q&A / code / copy / score), each file against F.

usage: python -I paired.py <A dir> <B dir> [--free] [--ref tests/gate/ref]
"""
import argparse, os, re, sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'gate'))
import compare as G   # noqa: E402

GROUPS = [('prose, languages', r'chat/0[1279]'), ('chat, document Q&A', r'chat/(0[68]|1[0-4])'),
          ('code', r'chat/0[345]|agent/'), ('copy', r'copy/'), ('score', r'score/')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('--free', action='store_true')
    ap.add_argument('--ref', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tests', 'gate', 'ref'))
    o = ap.parse_args()
    files = [s + '.bin' for s in G.SETS]
    _, F = G.load_dir(o.ref, files)
    _, A = G.load_dir(o.a, files)
    _, B = G.load_dir(o.b, files)
    block = G.BLOCK_FREE if o.free else G.BLOCK_FORCED
    UA = G.units(F, A, G.per_doc(F, A), block)
    UB = G.units(F, B, G.per_doc(F, B), block)
    rng = np.random.default_rng(G.SEED)
    m = len(UA['n'])
    idx = [rng.integers(0, m, m) for _ in range(2000)]

    def diff(num, den):
        point = UB[num].sum() / UB[den].sum() - UA[num].sum() / UA[den].sum()
        bs = np.array([UB[num][i].sum() / max(UB[den][i].sum(), 1) - UA[num][i].sum() / max(UA[den][i].sum(), 1) for i in idx])
        return point, np.percentile(bs, 5), np.percentile(bs, 95)

    print(f"{'forced' if not o.free else 'free'} routing, B - A over {m} units; A = {o.a}, B = {o.b}")
    for label, num, den in (('output delta NLL', 'dnll_o', 'nvo'), (f'mean KLD < {G.QSA_FULL}', 'kld_e', 'ne'),
                            ('delta NLL, all positions', 'dnll', 'nv'), ('mean KLD', 'kld', 'n')):
        p, lo, hi = diff(num, den)
        print(f'  {label:28s} A {UA[num].sum() / UA[den].sum():+.5f}  B {UB[num].sum() / UB[den].sum():+.5f}  '
              f'B - A {p:+.5f}  90 % [{lo:+.5f}, {hi:+.5f}]')
    print('  output delta NLL by group (each against F; output positions):')
    for label, rx in GROUPS:
        sel = [i for i, f in enumerate(F) if re.search(rx, f['name'])]
        Fs, As, Bs = [F[i] for i in sel], [A[i] for i in sel], [B[i] for i in sel]
        ua = G.units(Fs, As, G.per_doc(Fs, As), block)
        ub = G.units(Fs, Bs, G.per_doc(Fs, Bs), block)
        n = ua['nvo'].sum()
        print(f'    {label:22s} {int(n):5d} positions  A {ua["dnll_o"].sum() / max(n, 1):+.5f}  '
              f'B {ub["dnll_o"].sum() / max(n, 1):+.5f}  B - A {(ub["dnll_o"].sum() - ua["dnll_o"].sum()) / max(n, 1):+.5f}')


if __name__ == '__main__':
    main()
