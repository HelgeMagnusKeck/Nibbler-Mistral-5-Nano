# Writes the fixtures of kern_gdn_tests: for one real layer, the product outputs (m, z, b, a) of T tokens and the
# FP64 result of spec 02 steps 2-9 (r, o, the final state S and hist), straight from the spec's formulas.
# Before writing, it checks this reference against the spec's test vector (02 section 4.9, layer 0).
# usage: python.exe -I make_fixture.py [out dir] [T]          (layers 0 and 1)
import json
import os
import sys

import numpy as np

MODEL = "<models>/RadixArk-Qwen4-35B-A3B-NVFP4"
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
TSV = os.path.join(REPO, "docs", "spec", "tensors-main.tsv")

HK, HV, D, C = 16, 32, 128, 8192


def load_index():
    idx = {}
    with open(TSV, encoding="utf-8") as f:
        next(f)
        for line in f:
            name, dtype, shape, nbytes, file, off = line.rstrip("\n").split("\t")
            if "linear_attn" in name:
                idx[name] = (dtype, [int(s) for s in shape.split("x")], int(nbytes), file, int(off))
    return idx


def read_bf16(idx, name):
    dtype, shape, nbytes, file, off = idx[name]
    assert dtype == "BF16", name
    with open(os.path.join(MODEL, file), "rb") as f:
        f.seek(off)
        raw = np.frombuffer(f.read(nbytes), dtype="<u2").copy()
    return raw.reshape(shape)


def bf16_to_f64(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def round_bf16(x64):
    # float64 -> float32 -> BF16, nearest, ties to even
    f = np.asarray(x64, dtype=np.float32).view(np.uint32).astype(np.uint64)
    r = ((f + 0x7FFF + ((f >> 16) & 1)) >> 16).astype(np.uint32) << 16
    return r.astype(np.uint32).view(np.float32).astype(np.float64)


def softplus(w):
    return np.where(w > 20, w, np.log1p(np.exp(np.minimum(w, 20))))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def reference(m, z, b, a, cw, a_log, dt_bias, nw):
    """Spec 02 steps 2-9, FP64, from S = 0 and hist = 0. Returns r, o, S [h][i][j], hist [3][C], plus g, beta."""
    T = m.shape[0]
    S = np.zeros((HV, D, D))
    hist = np.zeros((3, C))
    r_all = np.zeros((T, HV * D))
    o_all = np.zeros((T, HV * D))
    g_all = np.zeros((T, HV))
    beta_all = np.zeros((T, HV))
    kh_of = np.arange(HV) // 2
    for t in range(T):
        taps = np.stack([hist[0], hist[1], hist[2], m[t]])          # oldest .. current
        u = (cw * taps.T).sum(axis=1)                               # cw [C][4]
        hist = np.stack([hist[1], hist[2], m[t]])
        y = u * sigmoid(u)
        qr = y[:2048].reshape(HK, D)
        kr = y[2048:4096].reshape(HK, D)
        v = y[4096:].reshape(HV, D)
        qn = qr / np.sqrt((qr * qr).sum(axis=1, keepdims=True) + 1e-6)
        kn = kr / np.sqrt((kr * kr).sum(axis=1, keepdims=True) + 1e-6)
        qs = qn * 128 ** -0.5
        beta = sigmoid(b[t])
        g = -np.exp(a_log) * softplus(a[t] + dt_bias)
        dec = np.exp(g)
        k = kn[kh_of]                                                # [HV][D]
        q = qs[kh_of]
        S = dec[:, None, None] * S
        p = np.einsum("hij,hi->hj", S, k)
        d = (v - p) * beta[:, None]
        S = S + k[:, :, None] * d[:, None, :]
        o = np.einsum("hij,hi->hj", S, q)
        ms = (o * o).mean(axis=1, keepdims=True)
        r = o / np.sqrt(ms + 1e-6) * nw[None, :] * sigmoid(z[t].reshape(HV, D))
        r_all[t] = r.reshape(-1)
        o_all[t] = o.reshape(-1)
        g_all[t] = g
        beta_all[t] = beta
    return r_all, o_all, S, hist, g_all, beta_all


def inputs_x(T):
    t = np.arange(T, dtype=np.float64)[:, None]
    n = np.arange(2048, dtype=np.float64)[None, :]
    x = np.sin(0.01 * (n + 1) * (t + 1)) + 0.5 * np.cos(0.37 * n + 1.1 * t)
    return round_bf16(x)


def layer_tensors(idx, L):
    p = f"model.language_model.layers.{L}.linear_attn."
    raw = {k: read_bf16(idx, p + k) for k in
           ["in_proj_qkv.weight", "in_proj_z.weight", "in_proj_b.weight", "in_proj_a.weight", "conv1d.weight",
            "A_log", "dt_bias", "norm.weight", "out_proj.weight"]}
    return raw


def check_test_vector(idx):
    """Spec 02 4.9: layer 0, T = 24, exact m. Every listed value to 1e-5 relative (printed digits)."""
    raw = layer_tensors(idx, 0)
    x = inputs_x(24)
    assert x[0, 0] == 0.51171875 and x[0, 3] == 0.26171875 and x[23, 2047] == 0.53515625
    Wqkv, Wz = bf16_to_f64(raw["in_proj_qkv.weight"]), bf16_to_f64(raw["in_proj_z.weight"])
    Wb, Wa = bf16_to_f64(raw["in_proj_b.weight"]), bf16_to_f64(raw["in_proj_a.weight"])
    m, z, b, a = x @ Wqkv.T, x @ Wz.T, x @ Wb.T, x @ Wa.T
    cw = bf16_to_f64(raw["conv1d.weight"]).reshape(C, 4)
    r, o, S, hist, g, beta = reference(m, z, b, a, cw, bf16_to_f64(raw["A_log"]), bf16_to_f64(raw["dt_bias"]),
                                       bf16_to_f64(raw["norm.weight"]))
    out = r @ bf16_to_f64(raw["out_proj.weight"]).T
    o3 = o.reshape(24, HV, D)
    checks = [
        ("m[0][0]", m[0, 0], -0.75149253), ("m[0][2048]", m[0, 2048], 0.51226518),
        ("m[0][4096]", m[0, 4096], 1.70790380), ("m[23][8191]", m[23, 8191], 0.77313797),
        ("g[0][0]", g[0, 0], -0.224538665), ("g[0][1]", g[0, 1], -77.6464830), ("g[0][2]", g[0, 2], -6.65643556e-05),
        ("g[23][3]", g[23, 3], -6.39897248e-03), ("beta[0][0]", beta[0, 0], 0.437724733),
        ("beta[0][3]", beta[0, 3], 0.492869487),
        ("o[0][0][0]", o3[0, 0, 0], -1.506174271e-05), ("o[0][0][3]", o3[0, 0, 3], -3.607730525e-05),
        ("o[23][0][0]", o3[23, 0, 0], 3.213229940e-04), ("o[23][31][124]", o3[23, 31, 124], 4.083529796e-05),
        ("o[23][31][127]", o3[23, 31, 127], 5.805766269e-06),
        ("S[0][0][0]", S[0, 0, 0], 1.830810802e-03), ("S[0][1][0]", S[0, 1, 0], -5.733980087e-06),
        ("S[0][0][1]", S[0, 0, 1], 3.580093468e-04), ("S[31][127][126]", S[31, 127, 126], 4.821069468e-04),
        ("sum|S|", np.abs(S).sum(), 942.130110), ("sum S^2", (S * S).sum(), 8.722391),
        ("out[0][0]", out[0, 0], 0.179074887), ("out[0][3]", out[0, 3], -0.185732488),
        ("out[23][0]", out[23, 0], -0.204336125), ("out[23][2046]", out[23, 2046], 0.480891687),
        ("rms out", np.sqrt((out * out).mean()), 0.16063154), ("sum out", out.sum(), 1.681922),
    ]
    worst = 0.0
    for name, got, want in checks:
        rel = abs(got - want) / abs(want)
        worst = max(worst, rel)
        if rel > 2e-5:
            print(f"  FAIL test vector {name}: {got:.9e} want {want:.9e} (rel {rel:.2e})")
            sys.exit(1)
    print(f"spec 02 test vector: {len(checks)} values reproduced, largest relative deviation {worst:.2e}")


def write_fixture(idx, L, T, path):
    raw = layer_tensors(idx, L)
    x = inputs_x(T)
    Wqkv, Wz = bf16_to_f64(raw["in_proj_qkv.weight"]), bf16_to_f64(raw["in_proj_z.weight"])
    Wb, Wa = bf16_to_f64(raw["in_proj_b.weight"]), bf16_to_f64(raw["in_proj_a.weight"])
    # The kernels get f32 products (as the prod family delivers them); the reference uses these same f32 values.
    m = (x @ Wqkv.T).astype(np.float32)
    z = (x @ Wz.T).astype(np.float32)
    b = (x @ Wb.T).astype(np.float32)
    a = (x @ Wa.T).astype(np.float32)
    cw = bf16_to_f64(raw["conv1d.weight"]).reshape(C, 4)
    r, o, S, hist, g, beta = reference(m.astype(np.float64), z.astype(np.float64), b.astype(np.float64),
                                       a.astype(np.float64), cw, bf16_to_f64(raw["A_log"]),
                                       bf16_to_f64(raw["dt_bias"]), bf16_to_f64(raw["norm.weight"]))
    with open(path, "wb") as f:
        f.write(b"GDNF")
        f.write(np.array([1, L, T], dtype="<i4").tobytes())
        for arr in (raw["conv1d.weight"].reshape(-1), raw["A_log"], raw["dt_bias"], raw["norm.weight"]):
            f.write(arr.astype("<u2").tobytes())
        for arr in (m, z, b, a):
            f.write(arr.astype("<f4").tobytes())
        for arr in (r, o, S, hist):
            f.write(arr.astype("<f8").tobytes())
    print(f"layer {L}: T = {T}, dec min {np.exp(g).min():.3e}, beta {beta.min():.4f}..{beta.max():.4f}, "
          f"max|S| {np.abs(S).max():.3f}, rms r {np.sqrt((r * r).mean()):.4f} -> {path} "
          f"({os.path.getsize(path) / 1e6:.1f} MB)")


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "data")
    T = int(sys.argv[2]) if len(sys.argv) > 2 else 96
    os.makedirs(out_dir, exist_ok=True)
    idx = load_index()
    check_test_vector(idx)
    for L in (0, 1):
        write_fixture(idx, L, T, os.path.join(out_dir, f"gdn_L{L}.bin"))
    with open(os.path.join(out_dir, "README.txt"), "w", encoding="utf-8") as f:
        f.write("Generated by make_fixture.py (python.exe -I make_fixture.py). Layout: see kern_gdn_tests.cu.\n")
    print(json.dumps({"ok": True, "T": T}))


if __name__ == "__main__":
    main()
