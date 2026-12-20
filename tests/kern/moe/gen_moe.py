# gen_moe.py - numpy reference of the MoE block (docs/spec/04-moe.md 4.1-4.6) on the real weights of one layer, for
# tests/kern/moe. First it reproduces the check values of spec 04 4.7 (float64, no activation rounding) and stops if
# they do not match; then it computes 32 test rows in the engine's form (design A1/A4/A8: x rounded to bf16 for the
# router, gate vector and shared expert, to f16 for the routed experts; h to f16, the shared h to bf16; sums in
# float64) and writes data/moe_L<L>.bin. Run: python -I gen_moe.py [layers...]   (default 0 20)
import os
import struct
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MODEL = "<models>/RadixArk-Qwen4-35B-A3B-NVFP4"
OUT = os.path.join(os.path.dirname(__file__), "data")
H, E, K, F = 2048, 256, 8, 512

E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float64)


def e4m3_table():
    t = np.zeros(256)
    for b in range(256):
        e, m = (b >> 3) & 15, b & 7
        v = m * 2.0**-9 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
        t[b] = -v if b & 0x80 else v
    return t


E4M3 = e4m3_table()

index = {}
with open(os.path.join(REPO, "docs", "spec", "tensors-main.tsv"), encoding="utf-8") as f:
    next(f)
    for line in f:
        c = line.rstrip("\n").split("\t")
        index[c[0]] = (c[1], c[2], int(c[3]), c[4], int(c[5]))


def raw(name):
    dt, shape, n, fn, off = index[name]
    with open(os.path.join(MODEL, fn), "rb") as f:
        f.seek(off)
        b = f.read(n)
    assert len(b) == n
    return b


def bf16_mat(name, rows, cols):
    u = np.frombuffer(raw(name), dtype=np.uint16).astype(np.uint32) << 16
    return u.view(np.float32).astype(np.float64).reshape(rows, cols)


def f32_scalar(name):
    return float(np.frombuffer(raw(name), dtype=np.float32)[0])


def nvfp4_mat(prefix, rows, cols):
    codes = np.frombuffer(raw(prefix + ".weight"), dtype=np.uint8).reshape(rows, cols // 2)
    scales = np.frombuffer(raw(prefix + ".weight_scale"), dtype=np.uint8).reshape(rows, cols // 16)
    nib = np.empty((rows, cols), dtype=np.uint8)
    nib[:, 0::2] = codes & 15
    nib[:, 1::2] = codes >> 4
    q = E2M1[nib]
    s = np.repeat(E4M3[scales], 16, axis=1)
    return q * s * f32_scalar(prefix + ".weight_scale_2")   # exact value q * s * g (S05 4.2)


def bf16_round(a):
    a = np.asarray(a, dtype=np.float32)
    u = a.view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return (u.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def f16_round(a):
    return np.asarray(a, dtype=np.float64).astype(np.float16).astype(np.float64)


def silu(z):
    return z / (1.0 + np.exp(-z))


class Layer:
    def __init__(self, L):
        P = f"model.language_model.layers.{L}.mlp."
        self.P = P
        self.Wr = bf16_mat(P + "gate.weight", E, H)
        self.wsg = bf16_mat(P + "shared_expert_gate.weight", 1, H)[0]
        self.Wsg = bf16_mat(P + "shared_expert.gate_proj.weight", F, H)
        self.Wsu = bf16_mat(P + "shared_expert.up_proj.weight", F, H)
        self.Wsd = bf16_mat(P + "shared_expert.down_proj.weight", H, F)
        self.cache = {}

    def expert(self, e):
        if e not in self.cache:
            p = self.P + f"experts.{e}."
            self.cache[e] = (nvfp4_mat(p + "gate_proj", F, H), nvfp4_mat(p + "up_proj", F, H), nvfp4_mat(p + "down_proj", H, F))
        return self.cache[e]

    def route(self, xr):
        l = self.Wr @ xr
        p = np.exp(l - l.max())
        p /= p.sum()
        order = sorted(range(E), key=lambda e: (-p[e], e))   # ties: lower expert first
        return l, p, order

    def forward(self, x, engine):
        """One row. engine=False: spec 4.6 without activation rounding; True: the engine's roundings."""
        xb = bf16_round(x) if engine else x
        xh = f16_round(x) if engine else x
        l, p, order = self.route(xb)
        idx = order[:K]
        v = np.array([p[e] for e in idx])
        w = v / v.sum()
        ys = []
        for e in idx:
            Wg, Wu, Wd = self.expert(e)
            h = silu(Wg @ xh) * (Wu @ xh)
            ys.append(Wd @ (f16_round(h) if engine else h))
        hs = silu(self.Wsg @ xb) * (self.Wsu @ xb)
        s = self.Wsd @ (bf16_round(hs) if engine else hs)
        z = float(self.wsg @ xb)
        a = 1.0 / (1.0 + np.exp(-z))
        R = sum(w[r] * ys[r] for r in range(K))
        return dict(l=l, p=p, order=order, idx=idx, v=v, w=w, y0=ys[0], s=s, z=z, a=a, R=R, out=R + a * s)


def check_row(L):
    j = np.arange(H, dtype=np.uint64)
    v = (j * 2654435761 + L * 40503 + 12345) % (1 << 32)
    return (((v // 65536) % 257).astype(np.float64) - 128) / 64


SPEC = {   # spec 04 4.7, no activation rounding
    0: dict(idx=[26, 199, 126, 40, 208, 110, 139, 108], l012=[-0.615571, 0.428509, -1.31715], top=4.026534,
            w0=0.214596, y0norm=53.7268, snorm=11.7885, z=-0.159776, a=0.460141, Rnorm=19.1954, R0=-0.0191754,
            outnorm=20.0925, out=[-0.0260759, -0.444388, 0.241799], outsum=14.0029),
    20: dict(idx=[246, 239, 224, 3, 21, 83, 184, 48], l012=[-1.59836, -1.55819, -1.035], top=1.324066,
             w0=0.218529, y0norm=36.224, snorm=17.9488, z=-0.483963, a=0.381317, Rnorm=13.6654, R0=-0.0172944,
             outnorm=15.0429, out=[-0.172914, -0.0371918, 0.529649], outsum=-11.8959),
}


def verify_spec(lay, L):
    r = lay.forward(check_row(L), engine=False)
    s = SPEC[L]
    got = dict(idx=r["idx"], l012=list(r["l"][:3]), top=r["l"].max(), w0=r["w"][0], y0norm=np.linalg.norm(r["y0"]),
               snorm=np.linalg.norm(r["s"]), z=r["z"], a=r["a"], Rnorm=np.linalg.norm(r["R"]), R0=r["R"][0],
               outnorm=np.linalg.norm(r["out"]), out=[r["out"][0], r["out"][1], r["out"][2047]], outsum=r["out"].sum())
    bad = []
    for k, want in s.items():
        g = got[k]
        if k == "idx":
            if list(g) != want:
                bad.append(k)
            continue
        for a, b in zip(np.atleast_1d(g), np.atleast_1d(want)):
            if abs(a - b) > 5e-6 * max(1.0, abs(b)) and abs(a - b) > 1.5e-5 * abs(b):   # table has 6 digits
                bad.append(f"{k}: {a} vs {b}")
    print(f"layer {L}: spec 04 4.7 check values {'ok' if not bad else 'MISMATCH ' + str(bad)}")
    if bad:
        sys.exit(1)


def make_rows(L):
    rng = np.random.default_rng(1000 + L)
    X = rng.normal(0.0, 1.16, size=(32, H))
    X[0] = check_row(L)
    X[10] = X[1]                                    # identical rows: the same 8 experts, groups of 2
    X[11] = X[2] + rng.normal(0, 1e-3, H)           # near copies: mostly the same experts
    X[12] = X[2] + rng.normal(0, 1e-3, H)
    X[31] = X[0]
    return X.astype(np.float32)


def main():
    layers = [int(a) for a in sys.argv[1:]] or [0, 20]
    os.makedirs(OUT, exist_ok=True)
    for L in layers:
        lay = Layer(L)
        if L in SPEC:
            verify_spec(lay, L)
        X = make_rows(L)
        R = X.shape[0]
        recs = [lay.forward(X[i].astype(np.float64), engine=True) for i in range(R)]
        experts = sorted({e for r in recs for e in r["idx"]})
        with open(os.path.join(OUT, f"moe_L{L}.bin"), "wb") as f:
            f.write(b"MOE1" + struct.pack("<ii", L, R))
            f.write(X.astype("<f4").tobytes())
            for r in recs:
                top9 = r["order"][:9]
                f.write(np.array(top9, dtype="<i4").tobytes())
                f.write(np.array([r["p"][e] for e in top9], dtype="<f8").tobytes())
                f.write(np.array(r["w"], dtype="<f8").tobytes())
                f.write(np.array(r["l"], dtype="<f8").tobytes())
                f.write(struct.pack("<d", r["z"]))
                f.write(np.array(r["out"], dtype="<f8").tobytes())
        print(f"layer {L}: wrote moe_L{L}.bin, {R} rows, {len(experts)} distinct experts, out rms "
              f"{np.sqrt(np.mean([np.mean(r['out'] ** 2) for r in recs])):.4g}")


if __name__ == "__main__":
    main()
