"""trunk4 calibration solver for Mistral 5 Nano (2026-12-18): calibrated NVFP4 values for the engine's trunk4 matrices.

The Qwen dense_w4 method (w4cal.py) on Nano's block linears, with the rounding of the engine's load-time quantizer
(src/nano/convert.h) so that an RTN row here is byte for byte what the engine makes:
  scale2 = amax / 2688 (f32) over a matrix as the engine fuses it (GDP wq | wk | wv | wo_gate | w_decay | w_beta one,
  DSA wq | wk | wv one, every other linear its own); E4M3 codes round to nearest even (saturating at 448), E2M1 codes
  to nearest with ties to the even code; values = e2m1 x e4m3 x scale2.
Per matrix:
  1. per 16 values the E4M3 scale by a search over code offsets (--offsets) around e4m3(amax16 / 6 / scale2) that
     minimises the diag(H)-weighted squared error;
  2. GPTQ with error feedback over the columns, those scales fixed (natural 16-blocks), static act order (columns by
     diag(H) for the solve, stored in natural order), lazy blocks of --block columns, dampening --damp x mean diag H.
H = the input Hessians nano_hess wrote (tests/nano/hess.cpp; one or more folders, summed): gdp_in, gdp_wo, dsa_in,
dsa_wo, dense_w1, dense_w2, sh_w1, sh_w2, lat_down, lat_up. Types = those names (the matrices that read each input).

--eval <dirs>: the proxy loss tr(D H D^T) / tr(W H W^T) (D = W - Q) on those (held-out) Hessians for the engine's RTN,
the engine's load-time search (+-1 code, unweighted: what --trunk4 does today), the weighted scale search alone and
the result; per type and, with --blocks-rank, per block (blocks 0..39 of the hybrid pattern).
--out: a safetensors side file (src/nano/weights.h trunk4_file): per tensor <name>.weight U8 [N][K/2] (column 2j in
the low nibble of byte j), <name>.weight_scale F8_E4M3 [N][K/16], <name>.weight_scale_2 F32 [] (a fused group's
tensors carry the group's scale2), and a manifest next to it.

usage: python -I nano_w4cal.py --hess hA [hB ..] [--eval hB] [--out file] [--types ...] [--layers ...] [--damp 0.1]
                               [--block 128] [--offsets -4..1] [--no-gptq] [--jobs 8] [--blocks-rank]
Numpy only.
"""
import argparse, hashlib, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from w4cal import Safetensors, write_safetensors   # noqa: E402  (file helpers only; the numerics are below)

MODEL = r'D:\Models\Mistral-5-Nano-95B-A7B-Preview'
TYPES = ('gdp_in', 'gdp_wo', 'dsa_in', 'dsa_wo', 'dense_w1', 'dense_w2', 'sh_w1', 'sh_w2', 'lat_down', 'lat_up')
GROUP = {'gdp_in': 'gdp', 'gdp_wo': 'gdp', 'dsa_in': 'dsa', 'dsa_wo': 'dsa', 'dense_w1': 'dense', 'dense_w2': 'dense',
         'sh_w1': 'shared', 'sh_w2': 'shared', 'lat_down': 'latent', 'lat_up': 'latent'}


def e4m3_table():
    v = np.zeros(127, np.float32)
    for b in range(127):
        e, m = (b >> 3) & 15, b & 7
        v[b] = np.ldexp(1 + m / 8, e - 7) if e else np.ldexp(m, -9)
    return v


E4M3 = e4m3_table()   # codes 0..126 (0x7E = 448)
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)


# ------------------------------------------------------------------------------------------------ engine rounding
def e4m3_rn(x):
    """convert.h e4m3_rn: E4M3 code of x >= 0, round to nearest even, saturating at 448 (x >= 464 -> 448)"""
    x = np.asarray(x, np.float32)
    _, e = np.frexp(x)
    E = np.maximum(e - 1, -6)
    q = np.rint(x / np.ldexp(np.float32(1), E - 3).astype(np.float32)).astype(np.int32)
    carry = q >= 16
    E = E + carry
    q = np.where(carry, 8, q)
    code = np.where(q < 8, q, ((E + 7) << 3) | (q - 8))
    code = np.where(x >= 464, 126, code)
    return np.where(x > 0, code, 0).astype(np.int32)


def e2m1_rn(v):
    """convert.h e2m1_rn: (4-bit codes, values) of v, nearest of 0 .. 6 with ties to the even code, sign in bit 3"""
    a = np.abs(v)
    m = ((a > .25).astype(np.uint8) + (a >= .75) + (a > 1.25) + (a >= 1.75) + (a > 2.5) + (a >= 3.5) + (a > 5)).astype(np.uint8)
    neg = (v < 0) & (m > 0)
    return m | (neg.astype(np.uint8) << 3), np.where(neg, -E2M1[m], E2M1[m])


def scale2_of(W):
    return np.float32(np.abs(W).max()) / np.float32(2688)


def rtn_scales(W, s2):
    N, K = W.shape
    amax = np.abs(W.reshape(N, K // 16, 16)).max(-1)
    return e4m3_rn(amax / np.float32(6) / s2)


def block_err(Wb, c, s2, d=None):
    """squared error of blocks Wb [N][B][16] under scale codes c [N][B] (diag weights d [B][16] or None)"""
    sv = (E4M3[c] * s2).astype(np.float32)[..., None]
    _, v = e2m1_rn(Wb / np.where(sv > 0, sv, 1))
    q = np.where(sv > 0, v * sv, 0)
    e = (Wb - q) ** 2
    return (e * d).sum(-1) if d is not None else e.sum(-1)


def engine_search(W, s2):
    """convert.h nvfp4_block with search: of RTN's code and its two neighbours the least squared error (RTN's on a tie,
    then the lower)"""
    N, K = W.shape
    Wb = W.reshape(N, K // 16, 16)
    b0 = rtn_scales(W, s2)
    best, err = b0.copy(), block_err(Wb, b0, s2)
    for o in (-1, 1):
        c = b0 + o
        ok = (b0 != 0) & (c >= 1) & (c <= 126)
        e = block_err(Wb, np.clip(c, 0, 126), s2)
        upd = ok & (e < err)
        best, err = np.where(upd, c, best), np.where(upd, e, err)
    return best.astype(np.int32)


def weighted_search(W, s2, d, offsets):
    """E4M3 codes [N][K/16] of least diag(H)-weighted squared error among RTN's code + offsets"""
    N, K = W.shape
    Wb = W.reshape(N, K // 16, 16)
    db = d.reshape(1, K // 16, 16).astype(np.float32)
    base = rtn_scales(W, s2)
    best, best_err = base.copy(), np.full(base.shape, np.inf, np.float32)
    for o in offsets:
        c = np.clip(base + o, 1, 126)
        e = block_err(Wb, c, s2, db)
        upd = e < best_err
        best, best_err = np.where(upd, c, best), np.where(upd, e, best_err)
    return np.where(base > 0, best, 0).astype(np.int32)


def quant_fixed(W, sc, s2):
    """codes [N][K] and values [N][K] of W under scale codes sc [N][K/16]"""
    sv = np.repeat((E4M3[sc] * s2).astype(np.float32), 16, axis=1)
    c, v = e2m1_rn(W / np.where(sv > 0, sv, 1))
    return np.where(sv > 0, c, 0).astype(np.uint8), np.where(sv > 0, v * sv, 0).astype(np.float32)


def gptq(W, sc, s2, hold, damp, block):
    """GPTQ with fixed per-16 scales (natural blocks), static act order; takes H (f64) out of the list `hold`, so its
    memory goes as soon as it is used. (codes, values)"""
    H = hold.pop()
    N, K = W.shape
    W = W.copy()
    d = np.diag(H).copy()
    dead = d <= 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H[np.diag_indices(K)] += damp * np.mean(d)
    perm = np.argsort(-d, kind='stable')
    inv = np.argsort(perm)
    Hp = H[np.ix_(perm, perm)]
    del H
    # U upper with U^T U = Hp^-1: with R the reversal, chol(R Hp R) = Lr gives U = R Lr^-1 R
    Lr = np.linalg.cholesky(Hp[::-1, ::-1])
    del Hp
    U = np.linalg.inv(Lr)
    del Lr
    U = U[::-1, ::-1].astype(np.float32)
    Wp = W[:, perm].astype(np.float32)
    S = np.repeat((E4M3[sc] * s2).astype(np.float32), 16, axis=1)[:, perm]
    Q = np.zeros_like(Wp)
    C = np.zeros(Wp.shape, np.uint8)
    for i1 in range(0, K, block):
        i2 = min(i1 + block, K)
        W1 = Wp[:, i1:i2].copy()
        E1 = np.zeros_like(W1)
        U1 = U[i1:i2, i1:i2]
        for i in range(i2 - i1):
            w = W1[:, i]
            s = S[:, i1 + i]
            c, v = e2m1_rn(w / np.where(s > 0, s, 1))
            q = np.where(s > 0, v * s, 0)
            Q[:, i1 + i] = q
            C[:, i1 + i] = np.where(s > 0, c, 0)
            e = (w - q) / U1[i, i]
            W1[:, i:] -= np.outer(e, U1[i, i:])
            E1[:, i] = e
        Wp[:, i2:] -= E1 @ U[i1:i2, i2:]
    return C[:, inv], Q[:, inv]


# ------------------------------------------------------------------------------------------------ data
def load_hess(dirs, layer, what):
    """H / rows (f64, symmetric) summed over the folders' hess.json entries"""
    H, rows = None, 0
    for d in dirs:
        e = {(x['layer'], x['what']): x for x in json.load(open(os.path.join(d, 'hess.json')))}.get((layer, what))
        if e is None:
            continue
        K = e['K']
        h = np.fromfile(os.path.join(d, e['file']), np.float32).reshape(K, K)
        H = h.astype(np.float64) if H is None else H + h
        rows += e['rows']
    if H is None:
        raise KeyError(f'no Hessian {what} of layer {layer} in {dirs}')
    K = H.shape[0]
    for t in range(128, K, 128):   # the tiles below the diagonal from those above it
        H[t:t + 128, :t] = H[:t, t:t + 128].T
    H /= rows
    return H, rows


def blocks_of(params):
    """tensor layer -> block index (0..39) from hybrid_layer_pattern (src/nano/config.cpp)"""
    pat = params['hybrid_layer_pattern']
    blk, of = -1, {}
    for i, ch in enumerate(pat):
        if ch in 'M*':
            blk += 1
        of[i] = blk
    return of


def parts_of(typ, layer):
    p = f'layers.{layer}.'
    return {'gdp_in': [p + 'attention.' + s for s in ('wq', 'wk', 'wv', 'wo_gate', 'w_decay', 'w_beta')],
            'gdp_wo': [p + 'attention.wo'], 'dsa_in': [p + 'attention.' + s for s in ('wq', 'wk', 'wv')],
            'dsa_wo': [p + 'attention.wo'], 'dense_w1': [p + 'ffn.ffn.w1'], 'dense_w2': [p + 'ffn.ffn.w2'],
            'sh_w1': [p + 'shared_experts.w1'], 'sh_w2': [p + 'shared_experts.w2'],
            'lat_down': [p + 'routed_expert_down_proj'], 'lat_up': [p + 'routed_expert_up_proj']}[typ]


_files = {}


def model_tensor(name, wmap):
    f = wmap[name]
    if f not in _files:
        _files[f] = Safetensors(os.path.join(MODEL, f))
    b, t = _files[f].raw(name)
    assert t['dtype'] == 'BF16', (name, t['dtype'])
    return (b.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(t['shape'])


def proxy(D, H):
    return float(np.einsum('nk,nk->', D @ H, D, dtype=np.float64))


def job(a):
    typ, layer, opt = a
    t0 = time.time()
    wmap = json.load(open(os.path.join(MODEL, 'consolidated.safetensors.index.json')))['weight_map']
    names = parts_of(typ, layer)
    Ws = [model_tensor(n + '.weight', wmap) for n in names]
    rows = [w.shape[0] for w in Ws]
    W = np.concatenate(Ws, 0).astype(np.float32)
    s2 = scale2_of(W)
    res = {'type': typ, 'layer': layer, 'names': names, 'rows': rows, 's2': float(s2), 'shape': list(W.shape)}
    ev = None
    if opt.get('eval'):   # held-out proxies, on a row subset of tall matrices (rows are independent in the proxy)
        He, _ = load_hess(opt['eval'], layer, typ)
        He = He.astype(np.float32)
        step = max(1, W.shape[0] // 4096)
        sel = slice(0, None, step)
        Ws_ = W[sel]
        ev = {'base': proxy(Ws_, He)}
        ev['rtn'] = proxy(Ws_ - quant_fixed(W, rtn_scales(W, s2), s2)[1][sel], He)
        ev['search'] = proxy(Ws_ - quant_fixed(W, engine_search(W, s2), s2)[1][sel], He)
    H, nrows = load_hess(opt['hess'], layer, typ)
    res['hrows'] = nrows
    d = np.diag(H).copy()
    sc = weighted_search(W, s2, d, opt['offsets']) if opt['offsets'] else rtn_scales(W, s2)
    if ev is not None:
        ev['wsearch'] = proxy(Ws_ - quant_fixed(W, sc, s2)[1][sel], He)
    hold = [H]
    del H
    if opt['gptq']:
        C, Q = gptq(W, sc, s2, hold, opt['damp'], opt['block'])
    else:
        hold.clear()
        C, Q = quant_fixed(W, sc, s2)
    if ev is not None:
        ev['gptq' if opt['gptq'] else 'own'] = proxy(Ws_ - Q[sel], He)
        res['eval'] = ev
    if opt.get('out'):
        packed, off = [], 0
        for n, r in zip(names, rows):
            c = C[off:off + r]
            packed.append((n, (c[:, 0::2] | (c[:, 1::2] << 4)).astype(np.uint8), sc[off:off + r].astype(np.uint8)))
            off += r
        res['packed'] = packed
    res['seconds'] = time.time() - t0
    return res


def selftest():
    """the rounding helpers against brute force"""
    rng = np.random.default_rng(1)
    x = np.concatenate([rng.uniform(0, 500, 20000), np.exp(rng.uniform(-14, 6.3, 20000)), E4M3[1:], (E4M3[1:-1] + E4M3[2:]) / 2]).astype(np.float32)
    c = e4m3_rn(x)
    xs = np.minimum(x, 448)
    i = np.searchsorted(E4M3, xs)
    lo, hi = np.clip(i - 1, 0, 126), np.clip(i, 0, 126)
    dl, dh = xs - E4M3[lo], E4M3[hi] - xs
    ref = np.where(dl < dh, lo, np.where(dh < dl, hi, np.where(lo % 2 == 0, lo, hi)))
    ref = np.where(x >= 464, 126, ref)
    assert (c == ref).all(), (x[c != ref][:5], c[c != ref][:5], ref[c != ref][:5])
    v = np.array([0, .25, .26, .75, 1.25, 1.75, 2.5, 3.5, 5, 5.1, -.25, -.75, -7], np.float32)
    assert e2m1_rn(v)[0].tolist() == [0, 0, 1, 2, 2, 4, 4, 6, 6, 7, 0, 10, 15]
    H = rng.standard_normal((64, 64))
    H = H @ H.T + 64 * np.eye(64)
    Hr = H[::-1, ::-1]
    U = np.linalg.inv(np.linalg.cholesky(Hr))[::-1, ::-1]
    assert np.allclose(np.triu(U), U) and np.allclose(U.T @ U, np.linalg.inv(H))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hess', nargs='+', required=True)
    ap.add_argument('--eval', nargs='*')
    ap.add_argument('--out')
    ap.add_argument('--types', default=','.join(TYPES))
    ap.add_argument('--layers', default='')
    ap.add_argument('--damp', type=float, default=0.1)
    ap.add_argument('--block', type=int, default=128)
    ap.add_argument('--offsets', default='-4..1')
    ap.add_argument('--no-gptq', action='store_true')
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--blocks-rank', action='store_true', help='with --eval: per block, the mean relative proxy of its matrices')
    ap.add_argument('--corpus', default='', help="nano_corpus.py's corpus.manifest.json (into the manifest)")
    ap.add_argument('--report', default='', help='every matrix result (scale2, proxies) as JSON')
    a = ap.parse_args()
    selftest()
    lo, hi = (int(x) for x in a.offsets.split('..')) if a.offsets else (0, -1)
    offsets = list(range(lo, hi + 1))
    opt = {'hess': a.hess, 'eval': a.eval, 'out': a.out, 'damp': a.damp, 'block': a.block, 'offsets': offsets, 'gptq': not a.no_gptq}
    types = a.types.split(',')
    want_layers = {int(x) for x in a.layers.split(',')} if a.layers else None
    entries = json.load(open(os.path.join(a.hess[0], 'hess.json')))
    jobs = [(e['what'], e['layer'], opt) for e in entries
            if e['what'] in types and (want_layers is None or e['layer'] in want_layers)]
    size = {'dense_w2': 0, 'gdp_in': 1, 'sh_w2': 2, 'dsa_wo': 2}   # the large ones first
    jobs.sort(key=lambda j: (size.get(j[0], 3), j[1]))
    blk = blocks_of(json.load(open(os.path.join(MODEL, 'params.json'))))
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for r in ex.map(job, jobs):
            r['block'] = blk[r['layer']]
            results.append(r)
            ev = r.get('eval')
            s = ' '.join(f"{k} {v / ev['base']:.5f}" for k, v in ev.items() if k != 'base') if ev else ''
            print(f"{r['type']:8s} L{r['layer']:02d} (block {r['block']:2d}) {r['seconds']:6.1f} s  {s}", flush=True)
    print(f'solve {time.time() - t0:.1f} s')
    if a.eval:
        print('per type: sum of proxy / sum of base (relative output error energy), held out')
        for typ in types:
            rs = [r['eval'] for r in results if r['type'] == typ]
            if rs:
                base = sum(e['base'] for e in rs)
                print(f'  {typ:8s} ' + '  '.join(f"{k} {sum(e[k] for e in rs) / base:.5f}" for k in rs[0] if k != 'base'))
        if a.blocks_rank:
            print('per block: mean over its matrices of proxy / base (rtn, search, gptq), ranked by gptq')
            rows = {}
            for r in results:
                ev = r['eval']
                rows.setdefault(r['block'], []).append((r['type'], {k: v / ev['base'] for k, v in ev.items() if k != 'base'}))
            last = 'gptq' if opt['gptq'] else 'own'
            ranked = sorted(rows.items(), key=lambda kv: -np.mean([e[last] for _, e in kv[1]]))
            for b, ms in ranked:
                mean = {k: np.mean([e[k] for _, e in ms]) for k in ('rtn', 'search', last)}
                worst = max(ms, key=lambda m: m[1][last])
                print(f"  block {b:2d}: rtn {mean['rtn']:.5f} search {mean['search']:.5f} {last} {mean[last]:.5f}  "
                      f"(worst {worst[0]} {worst[1][last]:.5f}; {len(ms)} matrices)")
    if a.out:
        tensors = []
        for r in sorted(results, key=lambda r: (r['layer'], r['type'])):
            for n, cw, sc in r['packed']:
                tensors.append((n + '.weight', 'U8', cw.shape, cw.tobytes()))
                tensors.append((n + '.weight_scale', 'F8_E4M3', sc.shape, sc.tobytes()))
                tensors.append((n + '.weight_scale_2', 'F32', [], np.float32(r['s2']).tobytes()))
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        write_safetensors(a.out, tensors)
        h = hashlib.sha256(open(a.out, 'rb').read()).hexdigest()
        man = {'side_file': os.path.basename(a.out), 'size': os.path.getsize(a.out), 'sha256': h,
               'model': os.path.basename(MODEL), 'tool': 'Nibbler tools/w4cal/nano_w4cal.py',
               'method': 'Hessian-weighted E4M3 scale search, then GPTQ (static act order, fixed natural 16-blocks)'
                         if opt['gptq'] else 'Hessian-weighted E4M3 scale search, RTN codes',
               'rounding': 'src/nano/convert.h (E4M3 nearest even, E2M1 ties to the even code); scale2 = amax / 2688 per '
                           'engine matrix (GDP and DSA fused inputs one each)',
               'params': {'damp': a.damp, 'block': a.block, 'scale_code_offsets': offsets},
               'hessians': {'dirs': [os.path.basename(os.path.normpath(d)) for d in a.hess],
                            'rows': results[0]['hrows'] if results else 0},
               'calibration': json.load(open(a.corpus)) if a.corpus else None,
               'matrices': [{'type': r['type'], 'layer': r['layer'], 'block': r['block'], 'names': r['names'], 'shape': r['shape'],
                             'scale2': r['s2'], **({'proxy': r['eval']} if 'eval' in r else {})} for r in results]}
        json.dump(man, open(os.path.splitext(a.out)[0] + '.manifest.json', 'w'), indent=1)
        print(f'wrote {a.out} ({os.path.getsize(a.out)} bytes) sha256 {h}')
    if a.report:
        json.dump([{k: v for k, v in r.items() if k != 'packed'} for r in results], open(a.report, 'w'), indent=1)


if __name__ == '__main__':
    main()
