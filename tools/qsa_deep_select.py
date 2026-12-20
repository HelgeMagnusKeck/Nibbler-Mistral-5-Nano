# qsa_deep_select.py - offline study of two ways to make the QSA prompt selection cheaper at deep positions (1M):
# A, an exact fused bound+select (bound keeps only groups that can still be candidates, no lb array), and B, a rough
# preselection from compressed group keys. Reads the dump of NIBBLER_DUMP_QSA (Core::qsa_dump; tools/qsa_prune.py).
#
#   python -I tools/qsa_deep_select.py <dump dir> [--part A|B|AB] [--rows 16] [--depths 250000,500000,1000000]
#
# lb and U follow bound_kernel / pick_kernel (qsa.cu) in float32/float64 numpy: q and k rounded to f16 (subnormals
# to 0), D = qh.kh as a float32 product (the mma's accumulation order differs), E_h = a_h B2 + a'_h B1, lb = f16
# rounded down of sum_h relu(D_h - E_h), U(lb) = next f16 x (1 + 2^-19) + W, W = (2 + 2^-17)(A1 M1 + A2 M2) with M1,
# M2 the maxima over the row's groups (the kernel: over the tile's slice CTAs, i.e. the tile's last row's groups).
# Exact scores s: float32 dot products (not the bits of the exact path; only ranks and ratios are used).
# A prints survivors per row for slices with their own 512th lb (two passes, exact or histogram bin edge, or one pass
# with a running threshold), for a seed (the 512th lb over earlier rows' selections) and a global running threshold.
# B prints, per format and M, how often the exact top 512 lies inside the rough top M, and ("Bx") the candidates an
# exact form with that format's rigorous per-group bound would have. Results: docs/research/qsa-deep-select.md.
import argparse
import os
import sys

import numpy as np

BUDGET = 512
EPS = 2.0 ** -100


def load(path):
    with open(path, "rb") as f:
        hdr = np.frombuffer(f.read(16), dtype=np.int32)
        data = np.frombuffer(f.read(), dtype=np.float32)
    return hdr, data


def f16_rn(x):
    """f16 RN with f16 subnormals set to 0 (f16_bits in qsa.cu), as float32."""
    h = x.astype(np.float16)
    h[np.abs(h) < np.float16(6.103515625e-05)] = 0
    return h.astype(np.float32)


def f16_rd_bits(x):
    """x >= 0 rounded down to f16, as uint16 bits (ordered like the values)."""
    h = x.astype(np.float16)
    b = h.view(np.uint16).copy()
    over = h.astype(np.float32) > x
    b[over & (b > 0)] -= 1
    return b


def f16_val(bits):
    return bits.astype(np.uint16).view(np.float16).astype(np.float32)


def ub_of(lb_bits, w):
    nxt = np.minimum(lb_bits.astype(np.int32) + 1, 0x7c00).astype(np.uint16)
    return f16_val(nxt).astype(np.float64) * (1 + 2.0 ** -19) + w


def minifloat(x, mbits, emin, vmax):
    """Round to nearest of a float format with mbits mantissa bits, smallest normal exponent emin (subnormals below)."""
    ax = np.abs(x)
    e = np.floor(np.log2(np.maximum(ax, 1e-38)))
    e = np.maximum(e, emin)
    step = np.exp2(e - mbits)
    r = np.rint(ax / step) * step
    return (np.sign(x) * np.minimum(r, vmax)).astype(np.float32)


E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)


def e2m1(x):
    ax = np.abs(x)
    idx = np.abs(ax[..., None] - E2M1).argmin(axis=-1)
    return (np.sign(x) * E2M1[idx]).astype(np.float32)


# ---- compressed formats (keys: [n][128]; returns the dequantized keys and bytes per group) ----
def q_int8_group(k):
    s = np.abs(k).max(axis=-1, keepdims=True) / 127
    s[s == 0] = 1
    return (np.clip(np.rint(k / s), -127, 127) * s).astype(np.float32)


def q_int4_32(k):
    sh = k.shape
    b = k.reshape(*sh[:-1], sh[-1] // 32, 32)
    s = f16_rn(np.abs(b).max(axis=-1, keepdims=True) / 7)
    s[s == 0] = 1
    return (np.clip(np.rint(b / s), -7, 7) * s).reshape(sh).astype(np.float32)


def q_nvfp4(k):
    sh = k.shape
    b = k.reshape(*sh[:-1], sh[-1] // 16, 16)
    s = minifloat(np.abs(b).max(axis=-1, keepdims=True) / 6, 3, -6, 448)
    s[s == 0] = 1
    return (e2m1(b / s) * s).reshape(sh).astype(np.float32)


def q_e4m3_group(k):
    s = np.abs(k).max(axis=-1, keepdims=True) / 448
    s[s == 0] = 1
    return (minifloat(k / s, 3, -6, 448) * s).astype(np.float32)


KFORMATS = {   # name: (quantizer, bytes per group)
    "f16": (f16_rn, 256),
    "e4m3/g": (q_e4m3_group, 128 + 4),
    "int8/g": (q_int8_group, 128 + 4),
    "int4/32": (q_int4_32, 64 + 8),
    "nvfp4/16": (q_nvfp4, 64 + 8),
}


class Layer:
    def __init__(self, d, a):
        hk, kg = load(os.path.join(d, f"kg_a{a}.f32"))
        self.G, self.pos_end = int(hk[0]), int(hk[2])
        self.kg = kg.reshape(self.G, 128)
        hq, iq = load(os.path.join(d, f"iq_a{a}.f32"))
        self.stride, n = int(hq[0]), int(hq[1])
        self.iq = iq.reshape(n, 4, 128)
        # bound_kernel's per-group norms of k and of its f16 rounding error
        kh = f16_rn(self.kg)
        dk = self.kg - kh
        self.kh = kh
        self.b1 = np.sqrt((self.kg.astype(np.float64) ** 2).sum(1) + EPS)
        dn = np.sqrt((dk.astype(np.float64) ** 2).sum(1) + EPS)
        self.b2 = dn + 2.0 ** -14 * (self.b1 + dn)

    def rows(self, D, nrows, back=8):
        last = min(self.iq.shape[0] - 1, D // self.stride)
        first = max(back, (D - 32768) // self.stride)
        cand = list(range(last, first, -1))
        return cand[:: max(1, len(cand) // nrows)][:nrows]


def exact_scores(L, rows, G):
    q = L.iq[rows].reshape(-1, 128)   # [R*4][128]
    d = L.kg[:G] @ q.T                 # [G][R*4]
    return np.maximum(d, 0).reshape(G, len(rows), 4).sum(2).T   # [R][G]


def bounds(L, row, G):
    """lb bits [G] and W for one row (bound_kernel's arithmetic, approximated as described above)."""
    q = L.iq[row]
    qh = f16_rn(q)
    dq = q - qh
    ad = np.sqrt((dq.astype(np.float64) ** 2).sum(1) + EPS)                 # a'_h
    an = np.sqrt((q.astype(np.float64) ** 2).sum(1) + EPS) + ad              # a_h
    D = (L.kh[:G] @ qh.T).astype(np.float64)                                  # [G][4]
    E = an[None, :] * L.b2[:G, None] + ad[None, :] * L.b1[:G, None] + EPS
    lo = np.maximum(D - E, 0).sum(1)
    lb = f16_rd_bits(lo.astype(np.float32))
    M1, M2 = L.b1[:G].max(), L.b2[:G].max()
    W = (2 + 2.0 ** -17) * (ad.sum() * M1 + an.sum() * M2) + 2.0 ** -96
    hi = np.maximum(D + E, 0).sum(1) * (1 + 2.0 ** -19)   # per-group upper bound (own B1, B2), rounding margin
    return lb, W, hi


def kth_bits(lb, k=BUDGET):
    if lb.size < k:
        return 0
    return int(np.partition(lb, lb.size - k)[lb.size - k])


# --------------------------------------------------------------------------------------------------------------
# Part A
def part_a(L, rows, G_of, slices, chunk=1024):
    res = {}
    S_all = exact_scores(L, rows, max(G_of))
    prev_sel = {}   # selections of the seed rows (exact top 512 by s)

    def sel_of(r):
        if r not in prev_sel:
            G = (r * L.stride) // 4
            s = exact_scores(L, [r], G)[0]
            prev_sel[r] = np.argpartition(-s, BUDGET)[:BUDGET]
        return prev_sel[r]

    for ri, r in enumerate(rows):
        G = G_of[ri]
        s = S_all[ri, :G]
        lb, W, hi = bounds(L, r, G)
        utab = ub_of(np.arange(0x7c00, dtype=np.uint16), W)
        first_ub = lambda l: int(np.searchsorted(utab, l, side="left"))   # noqa: E731 (per row: W fixed)
        lbv = f16_val(lb)
        u = ub_of(lb, W)
        assert np.all(lbv <= s * (1 + 1e-5) + 1e-4), "lb above s"
        assert np.all(u >= s * (1 - 1e-5) - 1e-4), "U below s"
        Lk = kth_bits(lb)
        Lval = f16_val(np.array([Lk]))[0]
        cand = u >= Lval
        H = ub_of(np.array([Lk], np.uint16), W)[0]
        sure = cand & (lbv > H)
        top = np.argpartition(-s, BUDGET)[:BUDGET]
        assert cand[top].all()
        c0 = first_ub(f16_val(np.array([(Lk >> 8) << 8]))[0])
        out = {"cand": cand.sum(), "unc": (cand & ~sure).sum(), "S_wave": (lb >= c0).sum(), "W/L": W / Lval}
        assert np.all(hi >= s * (1 - 1e-5) - 1e-4), "per-group U below s"
        cpg = hi >= Lval
        Hpg = hi[lbv <= Lval].max()
        out["cand pg"], out["unc pg"] = cpg.sum(), (cpg & (lbv <= Hpg)).sum()
        # seeds: lower bounds of L = the 512th largest lb of this row over groups that earlier rows selected (any set's
        # 512th largest lb is <= L). P: the selection of the row 256 positions back (the previous tile's same row);
        # U4 / U16: the union of the selections of 4 / 16 rows 256, 320, ... positions back (a hot set shared by a tile)
        rp = r - 256 // L.stride
        th = lambda t: first_ub(f16_val(np.array([t]))[0])   # noqa: E731 (lb bits threshold for "U(lb) >= t")
        seeds = {"P": kth_bits(lb[sel_of(rp)])}
        for n in (4, 16):
            union = np.unique(np.concatenate([sel_of(rp - i) for i in range(n)]))
            seeds[f"U{n}"] = kth_bits(lb[union])
            out[f"hot{n}"] = union.size
        for k, v in seeds.items():
            out[f"seed{k}/L"] = f16_val(np.array([v]))[0] / Lval
            out[f"emit seed{k}"] = (lb >= th(v)).sum()
        seed = seeds["U16"]
        sv = f16_val(np.array([seed]))[0]
        out["emit seedU16 pg"] = (hi >= sv).sum()
        # survivors per (row, slice) for 24 slices (bound's grid at 1M), seed U16, per-group U: buffer sizing
        ns24 = (G + 23) // 24
        out["slice24 max"] = max((hi[j * ns24:(j + 1) * ns24] >= sv).sum() for j in range(24))
        for S in slices:
            ns = (G + S - 1) // S
            tot_exact = tot_bin = tot_run = tot_run_seed = 0
            for j in range(ns):
                x = lb[j * S:(j + 1) * S]
                t = kth_bits(x)                     # the slice's own 512th largest lb (0 if it has fewer)
                tot_exact += (x >= th(t)).sum() if x.size >= BUDGET else x.size
                tb = (t >> 8) << 8                  # its top byte's bin edge (what a histogram knows)
                tot_bin += (x >= th(tb)).sum() if x.size >= BUDGET else x.size
                # one pass in group order: the threshold known before each chunk of `chunk` groups is the bin edge
                # of the 512th largest lb of the slice's earlier chunks (a per-row histogram), or the seed
                nc = (x.size + chunk - 1) // chunk
                hist = np.stack([np.bincount(x[c * chunk:(c + 1) * chunk] >> 8, minlength=128)[:128] for c in range(nc)])
                above = np.cumsum(np.cumsum(hist, axis=0)[:, ::-1], axis=1)[:, ::-1]   # bin >= b among chunks 0..c
                for c in range(nc):
                    xc = x[c * chunk:(c + 1) * chunk]
                    ok = np.nonzero(above[c - 1] >= BUDGET)[0] if c else np.zeros(0, np.int64)
                    tbin = int(ok.max()) << 8 if ok.size else 0
                    tot_run += (xc >= th(tbin)).sum()
                    tot_run_seed += (xc >= th(max(tbin, seed))).sum()
            out[("exact", S)] = tot_exact
            out[("bin", S)] = tot_bin
            out[("run", S)] = tot_run
            out[("run+seed", S)] = tot_run_seed
        # global running threshold: bound's 24 slice CTAs of a row advance together chunk by chunk and publish their
        # per-row histograms (L.hist) after each chunk; before chunk c every CTA reads the threshold over everything
        # counted so far (bin edge of the 512th largest, or the exact 512th as a finer histogram would give)
        ns = 24
        S = (G + ns - 1) // ns
        nc = (S + chunk - 1) // chunk
        idx = [np.concatenate([np.arange(j * S + c * chunk, min(j * S + (c + 1) * chunk, (j + 1) * S, G))
                               for j in range(ns)]) for c in range(nc)]
        g_bin = g_ex = g_seed = 0
        seen = np.zeros(0, np.uint16)
        for c in range(nc):
            xc = lb[idx[c]]
            tex = kth_bits(seen)
            tbin = (tex >> 8) << 8
            g_bin += (xc >= th(tbin)).sum()
            g_ex += (xc >= th(tex)).sum()
            g_seed += (xc >= th(max(tbin, seed))).sum()
            seen = np.concatenate([seen, xc])
        out["grun bin"], out["grun exact"], out["grun bin+seed"] = g_bin, g_ex, g_seed
        for k, v in out.items():
            res.setdefault(k, []).append(v)
    return res


# --------------------------------------------------------------------------------------------------------------
# Part B
def quant_q(fmt, q):
    if fmt == "f16":
        return f16_rn(q)
    if fmt == "int8/g":
        return q_int8_group(q)
    if fmt == "int4/32":
        return q_int4_32(q)
    if fmt == "nvfp4/16":
        return q_nvfp4(q)
    if fmt == "e4m3/g":
        return q_e4m3_group(q)
    raise ValueError(fmt)


def part_b(L, rows, G_of, Ms, pca_ks, kq_cache, pca_cache):
    Gm = max(G_of)
    S = exact_scores(L, rows, Gm)
    q = L.iq[rows]   # [R][4][128]
    rough = {}
    for name, (fn, nbytes) in KFORMATS.items():
        if name not in kq_cache:
            kq_cache[name] = fn(L.kg)
        kq = kq_cache[name][:Gm]
        for qmode in ("qfull", "qmatch"):
            qq = q if qmode == "qfull" else quant_q(name, q)
            d = kq @ qq.reshape(-1, 128).T
            rough[(name, qmode, nbytes)] = np.maximum(d, 0).reshape(Gm, len(rows), 4).sum(2).T
            # rigorous per-group bound (Cauchy-Schwarz, exact integer/scaled dot assumed): candidates for an exact form
            ek = np.sqrt(((L.kg[:Gm] - kq).astype(np.float64) ** 2).sum(1))          # |k - k^|
            nk = np.sqrt((L.kg[:Gm].astype(np.float64) ** 2).sum(1))
            eq = np.sqrt(((q - qq).astype(np.float64) ** 2).sum(2))                # [R][4] |q - q^|
            nq = np.sqrt((qq.astype(np.float64) ** 2).sum(2))
            Eh = eq[:, None, :] * nk[None, :, None] + nq[:, None, :] * ek[None, :, None]   # [R][G][4]
            dd = d.reshape(Gm, len(rows), 4).transpose(1, 0, 2).astype(np.float64)
            lbx = np.maximum(dd - Eh, 0).sum(2)
            ubx = np.maximum(dd + Eh, 0).sum(2)
            rough[(name, qmode, nbytes, "bound")] = (lbx, ubx)
    for k in pca_ks:
        if k not in pca_cache:
            rng = np.random.default_rng(1)
            smp = L.kg[rng.choice(L.G, 65536, replace=False)].astype(np.float64)
            mu = smp.mean(0)
            _, _, vt = np.linalg.svd(smp - mu, full_matrices=False)
            U = vt[:k].T.astype(np.float32)                                 # [128][k]
            coef = f16_rn((L.kg - mu.astype(np.float32)) @ U)               # [G][k], f16
            pca_cache[k] = (mu.astype(np.float32), U, coef)
        mu, U, coef = pca_cache[k]
        qf = q.reshape(-1, 128)
        d = coef[:Gm] @ (qf @ U).T + (qf @ mu)[None, :]
        rough[(f"pca{k}", "qfull", 2 * k)] = np.maximum(d, 0).reshape(Gm, len(rows), 4).sum(2).T
    res = {}
    for key, val in rough.items():
        if len(key) == 4:
            lbx, ubx = val
            for ri in range(len(rows)):
                G = G_of[ri]
                lo, hi = lbx[ri, :G], ubx[ri, :G]
                Lb = np.partition(lo, G - BUDGET)[G - BUDGET]
                cand = hi >= Lb
                H = hi[lo <= Lb].max()
                res.setdefault((key[:3], "cand"), []).append(cand.sum())
                res.setdefault((key[:3], "unc"), []).append((cand & (lo <= H)).sum())
            continue
        for ri in range(len(rows)):
            G = G_of[ri]
            s, rs = S[ri, :G], val[ri, :G]
            top = np.argpartition(-s, BUDGET)[:BUDGET]
            Lx = s[top].min()
            order = np.argsort(-rs, kind="stable")
            rank = np.empty(G, np.int64)
            rank[order] = np.arange(G)
            rt = rank[top]
            res.setdefault((key, "rank512"), []).append(np.sort(rt)[-1] + 1)   # M needed for a full cover
            for M in Ms:
                miss = rt >= M
                res.setdefault((key, M, "miss"), []).append(miss.sum())
                res.setdefault((key, M, "mass"), []).append(s[top[miss]].sum() / Lx)
                res.setdefault((key, M, "maxs"), []).append(s[top[miss]].max() / Lx if miss.any() else 0.0)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--part", default="AB")
    ap.add_argument("--rows", type=int, default=16)
    ap.add_argument("--depths", default="250000,500000,1000000")
    ap.add_argument("--layers", default="0,4,8")
    ap.add_argument("--slices", default="4096,8192,16384,32768,65536")
    ap.add_argument("--Ms", default="1024,2048,4096,8192")
    ap.add_argument("--pca", default="16,32,64")
    a = ap.parse_args()
    slices = [int(x) for x in a.slices.split(",")]
    Ms = [int(x) for x in a.Ms.split(",")]
    pca_ks = [int(x) for x in a.pca.split(",") if x]
    for la in [int(x) for x in a.layers.split(",")]:
        L = Layer(a.dir, la)
        kq_cache, pca_cache = {}, {}
        for D in [int(x) for x in a.depths.split(",")]:
            rows = L.rows(D, a.rows)
            G_of = [(r * L.stride) // 4 for r in rows]
            print(f"\n== layer a{la} depth ~{D}: {len(rows)} rows, positions {rows[-1] * L.stride}..{rows[0] * L.stride}, "
                  f"groups {G_of[-1]}..{G_of[0]}")
            if "A" in a.part:
                r = part_a(L, rows, G_of, slices)
                f = lambda k: np.array(r[k], np.float64)
                print(f"A  candidates (U>=L) mean {f('cand').mean():.0f} max {f('cand').max():.0f}; uncertain mean "
                      f"{f('unc').mean():.0f}; gather_wave S mean {f('S_wave').mean():.0f} max {f('S_wave').max():.0f}; "
                      f"W/L median {np.median(f('W/L')):.4f}")
                for k in ("P", "U4", "U16"):
                    hot = f"hot set {f('hot' + k[1:]).mean():.0f} groups, " if k != "P" else ""
                    print(f"A  seed {k:>3}: {hot}seed/L median {np.median(f(f'seed{k}/L')):.3f} min "
                          f"{f(f'seed{k}/L').min():.3f}; groups with U(lb) >= seed mean {f(f'emit seed{k}').mean():.0f} "
                          f"max {f(f'emit seed{k}').max():.0f}")
                print(f"A  per-group U (own B1, B2): candidates mean {f('cand pg').mean():.0f} max {f('cand pg').max():.0f}, "
                      f"uncertain mean {f('unc pg').mean():.0f}; survivors with seed U16 mean {f('emit seedU16 pg').mean():.0f} "
                      f"max {f('emit seedU16 pg').max():.0f}; most in one of 24 slices {f('slice24 max').max():.0f}")
                print(f"A  global running (24 slices, chunks of 1024): bin mean {f('grun bin').mean():.0f} max "
                      f"{f('grun bin').max():.0f}; exact threshold mean {f('grun exact').mean():.0f} max "
                      f"{f('grun exact').max():.0f}; bin + seed U16 mean {f('grun bin+seed').mean():.0f} max "
                      f"{f('grun bin+seed').max():.0f}")
                print(f"A  {'slice':>6} {'exact mean':>10} {'max':>7} {'bin mean':>9} {'max':>7} {'run mean':>9} {'max':>7}"
                      f" {'run+seed':>9} {'max':>7}")
                for S in slices:
                    print(f"A  {S:>6} {f(('exact', S)).mean():10.0f} {f(('exact', S)).max():7.0f} "
                          f"{f(('bin', S)).mean():9.0f} {f(('bin', S)).max():7.0f} {f(('run', S)).mean():9.0f} "
                          f"{f(('run', S)).max():7.0f} {f(('run+seed', S)).mean():9.0f} {f(('run+seed', S)).max():7.0f}")
                sys.stdout.flush()
            if "B" in a.part:
                r = part_b(L, rows, G_of, Ms, pca_ks, kq_cache, pca_cache)
                keys = [k for k in r if len(k) == 2 and k[1] == "rank512"]
                print(f"B  {'format':>9} {'q':>6} {'B/grp':>5} {'M100%':>7} {'Mmax':>7} | per M: rows full % / miss mean / "
                      f"miss max / missed mass/L mean / max missed s/L")
                for key in keys:
                    k0 = key[0]
                    rk = np.array(r[key])
                    line = f"B  {k0[0]:>9} {k0[1]:>6} {k0[2]:>5} {np.median(rk):7.0f} {rk.max():7.0f} |"
                    for M in Ms:
                        mi = np.array(r[(k0, M, "miss")])
                        ma = np.array(r[(k0, M, "mass")])
                        mx = np.array(r[(k0, M, "maxs")])
                        line += f" {M}: {100 * np.mean(mi == 0):3.0f} {mi.mean():5.1f} {mi.max():4d} {ma.mean():6.2f} {mx.max():4.2f} |"
                    print(line)
                for key in [k for k in r if len(k) == 2 and k[1] == "cand"]:
                    c = np.array(r[key])
                    u = np.array(r[(key[0], "unc")])
                    print(f"Bx {key[0][0]:>9} {key[0][1]:>6} exact form with a per-group bound: candidates mean {c.mean():.0f}"
                          f" max {c.max()}, uncertain mean {u.mean():.0f} max {u.max()}")
                sys.stdout.flush()


if __name__ == "__main__":
    main()
