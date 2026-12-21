"""dense_w4 calibration solver (2026-12-09, branch pr-w4cal): own NVFP4 values for Nibbler's dense_w4 matrices.

Input: the input Hessians H = X^T X that tests/gate/w4_calib.cpp (engine NIBBLER_W4_HESS) wrote, one or more folders
(summed), and the RadixArk checkpoint's BF16 dense matrices. Per matrix (group):
  1. scale2 = amax / (6 * 448) over the group (GDN in_proj [a; b; qkv; z] shares one: the engine's fused matrix has one);
  2. per 16 values an E4M3 scale by a search around e4m3(amax_16 / 6 / scale2) (code offsets --offsets) that minimises
     the diag(H)-weighted squared error (imatrix style);
  3. GPTQ with error feedback over the columns: static act order (columns by diag(H) descending for the solve, scales
     fixed beforehand in the natural 16-blocks, stored in natural order, so no g_idx), lazy blocks of --block columns,
     dampening --damp * mean(diag H).
Output: a safetensors side file in the engine's format (core.cpp w4_side: <name>.weight U8 [N][K/2] low nibble = even
column, .weight_scale F8_E4M3 [N][K/16], .weight_scale_2 F32 []) and a manifest. With --eval <hess dir>: the proxy
loss tr(D H D^T) / tr(W H W^T) (D = W - Q) on those (held-out) Hessians for RTN, scale search only, the result and,
with --ref <side file>, the reference file's values.

Types (branch pr-w4def: every dense_w4 matrix): gdn_in, gdn_out (GDN layers), attn_q, attn_k, attn_v, attn_ik (the
index q/k projection), attn_o (attention layers), shared (gate_proj + up_proj, one scale2: the engine interleaves them
into one matrix) and shared_down (layers 0..19, the K8 shared expert's layers). Hessians: gdn_in / gdn_out / attn_in
(q, k, v, index) / attn_o / sh_in (shared) / sh_down (shared_down); a --hess folder that lacks a kind is skipped for it.
--merge <side file>: copy every tensor of that file this run does not write (a complete file from a partial solve;
the manifest lists the merged file, its sha256 and its matrices).

usage: python -I w4cal.py --hess hA [hB ..] (a folder as <dir>@<w>: its rows weigh w) [--eval hB] [--ref file] [--out file] [--types ...] [--layers ...]
                          [--damp 0.1] [--block 128] [--offsets -4..1] [--no-gptq] [--jobs 8] [--merge file]
Numpy only (no torch on Windows ARM64).
"""
import argparse, hashlib, json, os, struct, sys, time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

# the BF16 dense matrices: the RadixArk checkpoint (NIBBLER_MODEL_DIR when set; its folder since 2026-12-19)
MODEL = os.environ.get('NIBBLER_MODEL_DIR') or r'D:\Models\RadixArk-Qwen4-35B-A3B-NVFP4'
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)
E2M1_THR = np.array([.25, .75, 1.25, 1.75, 2.5, 3.5, 5], np.float32)   # core.cpp e2m1_host: a >= thr


def e4m3_table():
    v = np.zeros(127, np.float32)
    for b in range(127):
        e, m = (b >> 3) & 15, b & 7
        v[b] = np.ldexp(1 + m / 8, e - 7) if e else np.ldexp(m, -9)
    return v


E4M3 = e4m3_table()   # codes 0..126 (0x7E = 448), increasing


def e4m3_rn(x):
    """nearest E4M3 code (0..126) of x >= 0, saturating at 448"""
    x = np.minimum(x, 448.0)
    i = np.clip(np.searchsorted(E4M3, x), 1, 126)
    lo, hi = E4M3[i - 1], E4M3[i]
    return np.where(x - lo <= hi - x, i - 1, i).astype(np.int32)


def q_e2m1(x):
    """x (already divided by the scale) -> (E2M1 4-bit codes, values)"""
    a = np.abs(x)
    m = np.searchsorted(E2M1_THR, a, side='right').astype(np.uint8)
    neg = (x < 0) & (m > 0)
    return m | (neg.astype(np.uint8) << 3), np.where(neg, -E2M1[m], E2M1[m])


# ------------------------------------------------------------------------------------------------ files
class Safetensors:
    def __init__(self, path):
        self.path = path
        with open(path, 'rb') as f:
            n = struct.unpack('<Q', f.read(8))[0]
            self.h = json.loads(f.read(n))
        self.base = 8 + n

    def raw(self, name):
        t = self.h[name]
        a, b = t['data_offsets']
        with open(self.path, 'rb') as f:
            f.seek(self.base + a)
            return np.frombuffer(f.read(b - a), np.uint8), t


def model_tensor(name, wmap):
    st = Safetensors(os.path.join(MODEL, wmap[name]))
    b, t = st.raw(name)
    assert t['dtype'] == 'BF16', (name, t['dtype'])
    return (b.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(t['shape'])


def load_hess(dirs, layer, what):
    """the mean X^T X over the folders' rows; a folder written <dir>@<w> counts its rows w times (a corpus mix)"""
    H, rows = None, 0
    for d in dirs:
        w = 1.0
        if '@' in os.path.basename(d):
            d, w = d.rsplit('@', 1)
            w = float(w)
        idx = {(e['layer'], e['what']): e for e in json.load(open(os.path.join(d, 'hess.json')))}
        e = idx.get((layer, what))
        if e is None:   # a folder of other kinds (NIBBLER_W4_HESS_SET)
            continue
        K = e['K']
        h = np.fromfile(os.path.join(d, e['file']), np.float32).reshape(K, K).astype(np.float64) * w
        H = h if H is None else H + h
        rows += e['rows'] * w
    if H is None:
        raise KeyError(f'no Hessian {what} of layer {layer} in {dirs}')
    F = np.triu(H) + np.triu(H, 1).T   # upper 128-tiles valid (diagonal tiles complete and symmetric)
    return F / rows, rows


# ------------------------------------------------------------------------------------------------ quantisation
def scale_search(W, s2, d, offsets):
    """W [N][K] f32, d [K] weights (diag H): E4M3 codes [N][K/16] by weighted squared error"""
    N, K = W.shape
    Wb = W.reshape(N, K // 16, 16)
    db = d.reshape(1, K // 16, 16).astype(np.float32)
    amax = np.abs(Wb).max(-1)
    base = e4m3_rn(amax / 6 / s2)
    best = base.copy()
    best_err = np.full(base.shape, np.inf, np.float32)
    for o in offsets:
        c = np.clip(base + o, 1, 126)
        sv = (E4M3[c] * np.float32(s2))[..., None]
        _, v = q_e2m1(Wb / sv)
        err = (((Wb - v * sv) ** 2) * db).sum(-1)
        upd = err < best_err
        best = np.where(upd, c, best)
        best_err = np.where(upd, err, best_err)
    best = np.where(amax > 0, best, 0)
    return best.astype(np.int32)


def rtn_codes(W, s2):
    N, K = W.shape
    amax = np.abs(W.reshape(N, K // 16, 16)).max(-1)
    return e4m3_rn(amax / 6 / s2)


def quant_fixed(W, sc, s2):
    """RTN with given E4M3 scale codes -> (codes [N][K] u8, dequantised [N][K])"""
    N, K = W.shape
    sv = np.repeat(E4M3[sc] * np.float32(s2), 16, axis=1)
    safe = np.where(sv > 0, sv, 1)
    c, v = q_e2m1(W / safe)
    return c, np.where(sv > 0, v * sv, 0).astype(np.float32)


def gptq(W, sc, s2, H, damp, block):
    """GPTQ with fixed per-16 scales (natural blocks), static act order. Returns (codes [N][K], dequantised)."""
    N, K = W.shape
    H = H.copy()
    dead = np.diag(H) <= 0
    H[dead, dead] = 1
    W = W.copy()
    W[:, dead] = 0
    H[np.diag_indices(K)] += damp * np.mean(np.diag(H))
    perm = np.argsort(-np.diag(H), kind='stable')
    inv = np.argsort(perm)
    Wp = W[:, perm].astype(np.float32)
    S = np.repeat(E4M3[sc] * np.float32(s2), 16, axis=1)[:, perm].astype(np.float32)
    Hp = H[np.ix_(perm, perm)]
    L = np.linalg.cholesky(Hp)
    Linv = np.linalg.inv(L)
    Hinv = Linv.T @ Linv
    U = np.linalg.cholesky(Hinv).T.astype(np.float32)   # Hinv = U^T U, upper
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
            safe = np.where(s > 0, s, 1)
            c, v = q_e2m1(w / safe)
            q = np.where(s > 0, v * s, 0)
            Q[:, i1 + i] = q
            C[:, i1 + i] = c
            e = (w - q) / U1[i, i]
            W1[:, i:] -= np.outer(e, U1[i, i:])
            E1[:, i] = e
        Wp[:, i2:] -= E1 @ U[i1:i2, i2:]
    return C[:, inv], Q[:, inv]


def proxy(D, H):
    return float(np.einsum('nk,nk->', D @ H.astype(np.float32), D, dtype=np.float64))


# ------------------------------------------------------------------------------------------------ jobs
def parts_of(typ, l):
    p = f'model.language_model.layers.{l}.'
    if typ == 'gdn_in':
        return [p + 'linear_attn.in_proj_' + s for s in ('a', 'b', 'qkv', 'z')], 'gdn_in'
    if typ == 'gdn_out':
        return [p + 'linear_attn.out_proj'], 'gdn_out'
    if typ == 'attn_q':
        return [p + 'self_attn.q_proj'], 'attn_in'
    if typ == 'attn_k':
        return [p + 'self_attn.k_proj'], 'attn_in'
    if typ == 'attn_v':
        return [p + 'self_attn.v_proj'], 'attn_in'
    if typ == 'attn_ik':
        return [p + 'self_attn.indexer.index_qk_proj'], 'attn_in'
    if typ == 'attn_o':
        return [p + 'self_attn.o_proj'], 'attn_o'
    if typ == 'shared':
        return [p + 'mlp.shared_expert.' + s for s in ('gate_proj', 'up_proj')], 'sh_in'
    if typ == 'shared_down':
        return [p + 'mlp.shared_expert.down_proj'], 'sh_down'
    raise ValueError(typ)


SHARED_LAYERS = range(20)   # engine kSharedLayers: the shared expert is K8 (and dense_w4) in layers 0..19


def type_has_layer(typ, l):
    if typ.startswith('gdn'):
        return l % 4 != 3
    if typ.startswith('attn'):
        return l % 4 == 3
    if typ.startswith('shared'):
        return l in SHARED_LAYERS
    raise ValueError(typ)


def ref_values(ref, name):
    """dequantised values of a side file's matrix (None if absent)"""
    if not ref or name + '.weight' not in ref.h:
        return None
    w, t = ref.raw(name + '.weight')
    N, K2 = t['shape']
    w = w.reshape(N, K2)
    c = np.empty((N, 2 * K2), np.uint8)
    c[:, 0::2], c[:, 1::2] = w & 15, w >> 4
    s, _ = ref.raw(name + '.weight_scale')
    s2 = np.frombuffer(ref.raw(name + '.weight_scale_2')[0].tobytes(), np.float32)[0]
    v = E2M1[c & 7] * np.where(c & 8, -1, 1)
    sv = np.repeat(E4M3[s.reshape(N, -1) & 127] * s2, 16, axis=1)
    return (v * sv).astype(np.float32)


def job(a):
    typ, l, opt = a
    t0 = time.time()
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
    wmap = json.load(open(os.path.join(MODEL, 'model.safetensors.index.json')))['weight_map']
    names, hwhat = parts_of(typ, l)
    Ws = [model_tensor(n + '.weight', wmap) for n in names]
    rows = [w.shape[0] for w in Ws]
    W = np.concatenate(Ws, 0).astype(np.float32)
    H, nrows = load_hess(opt['hess'], l, hwhat)
    s2 = np.float32(np.abs(W).max() / (6 * 448)) * np.float32(opt.get('s2f', 1.0))
    d = np.diag(H)
    sc = scale_search(W, s2, d, opt['offsets']) if opt['offsets'] else rtn_codes(W, s2)
    if opt['gptq']:
        C, Q = gptq(W, sc, s2, H, opt['damp'], opt['block'])
    else:
        C, Q = quant_fixed(W, sc, s2)
    res = {'type': typ, 'layer': l, 'names': names, 'rows': rows, 's2': float(s2), 'hrows': nrows}
    if opt.get('eval'):
        He, _ = load_hess(opt['eval'], l, hwhat)
        Hf = He.astype(np.float32)
        base = proxy(W, Hf)
        ev = {'base': base}
        _, Qr = quant_fixed(W, rtn_codes(W, s2), s2)
        ev['rtn'] = proxy(W - Qr, Hf)
        if opt['offsets'] and opt['gptq']:
            _, Qs = quant_fixed(W, sc, s2)
            ev['search'] = proxy(W - Qs, Hf)
        ev['own'] = proxy(W - Q, Hf)
        if opt.get('ref'):
            ref = Safetensors(opt['ref'])
            rv = [ref_values(ref, n) for n in names]
            if all(r is not None for r in rv[-1:]):   # gdn_in: _a / _b are not in the HDCharles file: RTN for them
                full = [r if r is not None else quant_fixed(w, rtn_codes(w, s2), s2)[1] for r, w in zip(rv, Ws)]
                ev['ref'] = proxy(W - np.concatenate(full, 0), Hf)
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


def write_safetensors(path, tensors):
    """tensors: list of (name, dtype str, shape, bytes)"""
    hdr, off = {}, 0
    for n, dt, sh, b in tensors:
        hdr[n] = {'dtype': dt, 'shape': list(sh), 'data_offsets': [off, off + len(b)]}
        off += len(b)
    hj = json.dumps(hdr, separators=(',', ':')).encode()
    hj += b' ' * (-len(hj) % 8)
    with open(path, 'wb') as f:
        f.write(struct.pack('<Q', len(hj)))
        f.write(hj)
        for _, _, _, b in tensors:
            f.write(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hess', nargs='+', required=True)
    ap.add_argument('--eval', nargs='*')
    ap.add_argument('--ref')
    ap.add_argument('--out')
    ap.add_argument('--types', default='gdn_in,gdn_out,attn_q,attn_k,attn_v,attn_ik,attn_o,shared,shared_down')
    ap.add_argument('--layers', default='')
    ap.add_argument('--damp', type=float, default=0.1)
    ap.add_argument('--block', type=int, default=128)
    ap.add_argument('--offsets', default='-4..1')
    ap.add_argument('--no-gptq', action='store_true')
    ap.add_argument('--s2f', type=float, default=1.0)
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--corpus', default='', help='corpus.json of the calibration set (sha256 for the manifest)')
    ap.add_argument('--merge', default='', help='side file whose other tensors are copied into --out')
    a = ap.parse_args()
    if a.offsets:
        lo, hi = (int(x) for x in a.offsets.split('..'))
        offsets = list(range(lo, hi + 1))
    else:
        offsets = []
    opt = {'hess': a.hess, 'eval': a.eval, 'ref': a.ref, 'out': a.out, 'damp': a.damp, 'block': a.block,
           'offsets': offsets, 'gptq': not a.no_gptq, 's2f': a.s2f}
    layers = [int(x) for x in a.layers.split(',')] if a.layers else list(range(40))
    jobs = []
    for typ in a.types.split(','):
        for l in layers:
            if type_has_layer(typ, l):
                jobs.append((typ, l, opt))
    jobs.sort(key=lambda j: (j[0] != 'gdn_in', j[0] not in ('attn_q', 'shared')))   # the big ones first
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for r in ex.map(job, jobs):
            results.append(r)
            ev = r.get('eval')
            s = ' '.join(f"{k} {v / ev['base']:.5f}" for k, v in ev.items() if k != 'base') if ev else ''
            print(f"{r['type']:8s} L{r['layer']:02d} {r['seconds']:6.1f} s  {s}", flush=True)
    print(f'solve {time.time() - t0:.1f} s')
    if a.eval:
        print('per type: sum of proxy / sum of base (relative output error energy)')
        for typ in a.types.split(','):
            rs = [r['eval'] for r in results if r['type'] == typ]
            if not rs:
                continue
            base = sum(e['base'] for e in rs)
            keys = [k for k in rs[0] if k != 'base']
            print(f'  {typ:8s} ' + '  '.join(f"{k} {sum(e.get(k, np.nan) for e in rs) / base:.5f}" for k in keys))
    if a.out:
        tensors = []
        for r in sorted(results, key=lambda r: (r['layer'], r['type'])):
            for n, cw, sc in r['packed']:
                tensors.append((n + '.weight', 'U8', cw.shape, cw.tobytes()))
                tensors.append((n + '.weight_scale', 'F8_E4M3', sc.shape, sc.tobytes()))
                tensors.append((n + '.weight_scale_2', 'F32', [], np.float32(r['s2']).tobytes()))
        merged = None
        if a.merge:   # the other file's tensors that this run did not make, bytes unchanged
            mf = Safetensors(a.merge)
            mine = {t[0] for t in tensors}
            for n in sorted(k for k in mf.h if k != '__metadata__' and k not in mine):
                b, t = mf.raw(n)
                tensors.append((n, t['dtype'], t['shape'], b.tobytes()))
            mman = os.path.splitext(a.merge)[0] + '.manifest.json'
            merged = {'side_file': os.path.basename(a.merge), 'sha256': hashlib.sha256(open(a.merge, 'rb').read()).hexdigest(),
                      'tensors': len(tensors) - len(mine),
                      'manifest': json.load(open(mman)) if os.path.exists(mman) else None}
            tensors.sort(key=lambda t: t[0])
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        write_safetensors(a.out, tensors)
        h = hashlib.sha256(open(a.out, 'rb').read()).hexdigest()
        man = {'side_file': os.path.basename(a.out), 'size': os.path.getsize(a.out), 'sha256': h,
               'method': 'Hessian-weighted E4M3 scale search, then GPTQ (static act order, fixed natural 16-blocks)'
                         if opt['gptq'] else 'Hessian-weighted E4M3 scale search, RTN',
               'params': {'damp': a.damp, 'block': a.block, 'scale_code_offsets': offsets, 'scale2': 'amax/(6*448) per group'
                          + (f' x {a.s2f}' if a.s2f != 1 else ''), 'scale2_groups': 'GDN in_proj [a;b;qkv;z] one; others own'},
               'hessians': {'dirs': [os.path.basename(os.path.normpath(d)) for d in a.hess], 'rows': results[0]['hrows'] if results else 0},
               'calibration': json.load(open(a.corpus)) if a.corpus else None,
               'source': os.path.basename(MODEL), 'tool': 'Nibbler tools/w4cal/w4cal.py',
               'matrices': [{'type': r['type'], 'layer': r['layer'], 'names': r['names'], 'scale2': r['s2'],
                             **({'proxy': r['eval']} if 'eval' in r else {})} for r in results],
               'merged_from': merged}
        json.dump(man, open(os.path.splitext(a.out)[0] + '.manifest.json', 'w'), indent=1)
        print(f'wrote {a.out} ({os.path.getsize(a.out)} bytes) sha256 {h}')


if __name__ == '__main__':
    main()
