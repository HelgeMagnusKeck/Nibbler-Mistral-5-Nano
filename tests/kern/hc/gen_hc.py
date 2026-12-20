"""Fixture for kern_hc_tests: hyper-connection reads (spec 01 4.4, 4.5) on REAL checkpoint modules, computed in
float64 from the spec with the engine's rounding points (design A1/A5, src/kern/hc/README.md):
  R      f32 streams; a pending write is folded as fma(w, y, R) (one rounding)
  xn     (R * rsqrt(ms + 1e-6)) * (1 + w_norm); the down and inject products take bf16(R * (1 + w_norm)) per
         stream and multiply each stream's float sum by rsqrt(ms + 1e-6) (the same math, one rounding at the input)
  lo     silu(z / 4), rounded to BF16 as the input of the up product
  mixed  mean over the streams of g * xn with the UNROUNDED xn
  w      2 * sigmoid(u / 4), u = W_inj . bf16(xn)
Cases: embed (layer 0 attention read, 8 token ids), fold (layer 5 MLP read), plain (layer 0 MLP read, no pending
write), final (final mixer, fold, no inject). Weights are not copied: the test reads them from the checkpoint.

usage: <basalt>/.venv/Scripts/python.exe -I tests/kern/hc/gen_hc.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from fixture import bf16_round, bf16_to_f64, read_bytes, read_tensor, sigmoid, write_fixture  # noqa: E402

P = "model.language_model."
EMB = P + "embed_tokens.weight"


def module(prefix, inject=True):
    m = {k: read_tensor(prefix + "." + k + ".weight") for k in ("hc_norm", "input_mix_weight_down", "input_mix_weight_up")}
    if inject:
        m["block_inject"] = read_tensor(prefix + ".block_inject_weight.weight")
    return m


AMBIG = 4 * 2.0**-24   # an input closer than this (relative) to a BF16 midpoint may round either way on the GPU
NALT = 8                # references kept per row


def _choices(v):
    """Indices of values of v that lie on a BF16 rounding boundary within AMBIG, and their two roundings."""
    lo, hi = bf16_round(v * (1 - AMBIG)), bf16_round(v * (1 + AMBIG))
    idx = np.where(lo != hi)[0]
    return idx, lo, hi


def _variants(base, idx, lo, hi):
    """base with the ambiguous entries set every possible way (all combinations up to 3, else one flip at a time)."""
    out = [base]
    if len(idx) <= 3:
        for mask in range(1, 1 << len(idx)):
            v = base.copy()
            for b, k in enumerate(idx):
                if mask >> b & 1:
                    v[k] = lo[k] if base[k] == hi[k] else hi[k]
            out.append(v)
    else:
        for k in idx:
            v = base.copy()
            v[k] = lo[k] if base[k] == hi[k] else hi[k]
            out.append(v)
    return out


def read_ref(R32, m):
    """One read per row. R32: [W][8192] float32 (already folded). Returns mixed [NALT][W][2048] and w [NALT][W][4]
    (or None). The products take bf16(R * gain) per stream and the stream's 1 / sqrt(ms + eps) multiplies their
    float sums (src/kern/hc/README.md); index 0 is the plain reference, the others the same with every lo that lies
    on a BF16 rounding boundary rounded the other way (the GPU's float32 lo may land on either side)."""
    gain = (np.float32(1) + bf16_to_f64(m["hc_norm"]).astype(np.float32)).astype(np.float64).reshape(4, 2048)
    Wd = bf16_to_f64(m["input_mix_weight_down"]).reshape(256, 4, 2048)
    Wu = bf16_to_f64(m["input_mix_weight_up"])
    Wi = bf16_to_f64(m["block_inject"]).reshape(4, 4, 2048) if "block_inject" in m else None
    W = R32.shape[0]
    mixed = np.zeros((NALT, W, 2048))
    wout = np.zeros((NALT, W, 4))
    for j in range(W):
        R = R32[j].astype(np.float64).reshape(4, 2048)
        scale = 1 / np.sqrt((R * R).mean(axis=1) + 1e-6)                       # [4]
        xg = bf16_round((R * gain).astype(np.float32))                          # exact f32 product, then RN
        xn = R * scale[:, None] * gain
        z = np.einsum("kcd,cd->kc", Wd, xg) @ scale / 4
        lo = z * sigmoid(z)
        alts = []
        for lob in _variants(bf16_round(lo), *_choices(lo)):
            g = sigmoid(Wu @ lob).reshape(4, 2048)
            mx = (g * xn).sum(axis=0) / 4
            w = 2 * sigmoid((np.einsum("ecd,cd->ec", Wi, xg) @ scale) / 4) if Wi is not None else np.zeros(4)
            alts.append((mx, w))
        if len(alts) > 1:
            print(f"  row {j}: {len(alts)} equally valid references (lo on a BF16 rounding boundary)")
        alts = (alts + [alts[0]] * NALT)[:NALT]
        for k, (mx, w) in enumerate(alts):
            mixed[k, j], wout[k, j] = mx, w
    return mixed, (wout if Wi is not None else None)


def fold(R32, y32, w32):
    out = R32.astype(np.float64).reshape(-1, 4, 2048) + w32.astype(np.float64)[:, :, None] * y32.astype(np.float64)[:, None, :]
    return out.reshape(-1, 8192).astype(np.float32)


def streams(rng, W):
    """Realistic residual streams: per stream its own scale (0.05 .. 3), heavy tails, a few large values."""
    R = rng.standard_normal((W, 4, 2048)) * np.exp(rng.uniform(np.log(0.05), np.log(3), (W, 4, 1)))
    R *= 1 + 3 * (rng.random((W, 4, 2048)) < 0.01)
    R[:, :, :3] = rng.choice([-60.0, 45.0, 200.0], size=(W, 4, 3))
    return R.reshape(W, 8192).astype(np.float32)


def main():
    rng = np.random.default_rng(20261208)
    W = 8
    out = {}

    # embed: four copies of embedding rows (spec 01 4.2 step 4), layer 0 attention read
    ids = np.array([1000, 50000, 123456, 248222, 0, 248045, 9419, 1814], dtype=np.int32)
    rows = np.stack([np.frombuffer(read_bytes(EMB, int(i) * 4096, 4096), dtype=np.uint16) for i in ids])
    R = np.tile(bf16_to_f64(rows).astype(np.float32), (1, 4))
    m = module(P + "layers.0.attn_hyper_connection")
    mixed, w = read_ref(R, m)
    out.update({"embed.ids": ids, "embed.rows": rows, "embed.R": R, "embed.mixed": mixed, "embed.w": w})
    # spec 01 4.9 test vectors (float64 without the BF16 input rounding): printed for orientation only
    print("id 1000  mixed[0:4]", mixed[0, 0, :4], " spec: -0.0842108, 0.4692189, 0.5241615, -1.3501024")
    print("id 1000  w[0:4]    ", w[0, 0], " spec: 4.90e-15, 8.36e-14, 9.83e-16, 1.1296538e-01")
    print("id 50000 mixed[0:4]", mixed[0, 1, :4], " spec: -0.0036196, 0.1285871, -3.522716, 0.1195605")

    # fold: layer 5 MLP read with a pending write
    R0, y, wi = streams(rng, W), (rng.standard_normal((W, 2048)) * 0.4).astype(np.float32), None
    wi = rng.uniform(0, 2, (W, 4)).astype(np.float32)
    wi[1, 0], wi[2, 3] = 2e-26, 0.0
    m = module(P + "layers.5.mlp_hyper_connection")
    R1 = fold(R0, y, wi)
    mixed, w = read_ref(R1, m)
    out.update({"fold.R0": R0, "fold.y": y, "fold.w": wi, "fold.R1": R1, "fold.mixed": mixed, "fold.wout": w})

    # plain: layer 0 MLP read, nothing pending
    R0 = streams(rng, W)
    m = module(P + "layers.0.mlp_hyper_connection")
    mixed, w = read_ref(R0, m)
    out.update({"plain.R0": R0, "plain.mixed": mixed, "plain.wout": w})

    # final: the final mixer folds layer 39's MLP write; no injection
    R0, y = streams(rng, W), (rng.standard_normal((W, 2048)) * 2).astype(np.float32)
    wi = rng.uniform(0, 2, (W, 4)).astype(np.float32)
    m = module(P + "hyper_connection_mixer", inject=False)
    R1 = fold(R0, y, wi)
    mixed, _ = read_ref(R1, m)
    out.update({"final.R0": R0, "final.y": y, "final.w": wi, "final.R1": R1, "final.mixed": mixed})

    write_fixture(Path(__file__).resolve().parent / "data" / "hc_cases.bin", out)


if __name__ == "__main__":
    main()
