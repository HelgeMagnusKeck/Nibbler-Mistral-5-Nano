"""Fixture of kern_ple_tests: layer 1's PLE block (spec 06) on real checkpoint weights and real n-gram table rows,
float64 reference of steps 1-15 (spec 06 4.1-4.3) without intermediate rounding, except that e is rounded to BF16
before the two projections as the engine's canonical BF16 products do (design A1).

Rows: 0..8 the worked example of spec 06 4.6 (slot 0, positions 0..8), 9..32 a sequence of 24 tokens with EOS cuts,
id 0, a repeated pair and an image placeholder run (slot 1, positions 0..23), 33..35 rejected drafts at positions
13..15 of that sequence (other ids and streams; no reference). Streams H come in as R plus layer 0's MoE write
(R + w * y, folded by the kernel).

Run: <basalt>/.venv/Scripts/python.exe -I -B tests/kern/ple/gen_ple.py
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from fixture import REPO, bf16_round, bf16_to_f64, read_bytes, read_tensor, sigmoid, write_fixture  # noqa: E402

P_ = "model.language_model.layers.1.ple."
EOS = 248044
ROWS_PER_SHARD = 1250028
M64 = (1 << 64) - 1


def splitmix64(v):
    v = (v + 0x9E3779B97F4A7C15) & M64
    v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & M64
    v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & M64
    return v ^ (v >> 31)


def is_prime(n):
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


def e4m3_table():
    t = np.zeros(256)
    for b in range(256):
        s, e, m = b >> 7, (b >> 3) & 15, b & 7
        mag = m * 2.0 ** -9 if e == 0 else (8 + m) * 2.0 ** (e - 10)
        t[b] = -mag if s else mag
        if (b & 0x7F) == 0x7F:
            t[b] = np.nan
    return t


def main():
    rng = np.random.default_rng(606)
    m = [int(v) for v in read_tensor(P_ + "ple_embedding.layer_multipliers")]
    P = [int(v) for v in read_tensor(P_ + "ple_embedding.ngram_heads_vocab_sizes")]
    O = [int(v) for v in read_tensor(P_ + "ple_embedding.ngram_heads_offsets")]
    scale = float(read_tensor(P_ + "ple_embedding.ngram_embedding.weight_scale")[0])
    # Spec 4.0: the stored constants follow from splitmix64, the primes from 10,000,000 and the seed 1234.
    half = max(1, ((2 ** 63 - 1) // 248320) // 2)
    assert m == [2 * (splitmix64((1234 + 0x9E3779B97F4A7C15 * (p + 1)) & M64) % half) + 1 for p in range(3)], m
    assert m == [23703573157769, 20109073645365, 8052911324071]
    primes, n = [], 10_000_000
    while len(primes) < 16:
        if is_prime(n):
            primes.append(n)
        n += 1
    assert P == primes and O == [sum(P[:h]) for h in range(16)], (P, O)
    assert scale == 21 * 2.0 ** -12

    def rows_of(x0, p1, p2):
        c1, c2 = p1, (EOS if p1 == EOS else p2)
        mixed2 = (x0 * m[0]) ^ (c1 * m[1])
        mixed3 = mixed2 ^ (c2 * m[2])
        return [(mixed2 if h < 8 else mixed3) % P[h] + O[h] for h in range(16)]

    # Sequences: (slot, ids); positions from 0.
    seq0 = [248045, 846, 198, 9419, 1814, 0, 248044, 9419, 1814]
    seq1 = [int(v) for v in rng.integers(0, 248320, 24)]
    seq1[3], seq1[4] = EOS, 0            # EOS cut, then id 0
    seq1[9], seq1[10] = seq1[1], seq1[2]  # repeated pair
    seq1[15:19] = [248056] * 4            # image placeholder run
    seq1[21] = EOS
    alt = [int(v) for v in rng.integers(0, 248320, 3)]  # drafts at positions 13..15 that the window test rejects
    rows = []   # (id, prev1, prev2, pos, slot, real)
    for slot, seq in ((0, seq0), (1, seq1)):
        for t, x in enumerate(seq):
            rows.append((x, seq[t - 1] if t >= 1 else EOS, seq[t - 2] if t >= 2 else EOS, t, slot, 1))
    altseq = seq1[:13] + alt
    for t in range(13, 16):
        rows.append((altseq[t], altseq[t - 1], altseq[t - 2], t, 1, 0))
    n = len(rows)
    g = np.array([rows_of(r[0], r[1], r[2]) for r in rows], dtype=np.int64)

    # The worked example's rows as printed in the spec (section 4.6).
    # The spec is not in the public tree (tools/release/not-public.txt): without it the cross-check is skipped; the
    # fixture itself comes from the shards either way.
    spec_path = REPO / "docs" / "spec" / "06-ple-ngram.md"
    if spec_path.exists():
        spec = spec_path.read_text(encoding="utf-8")
        blk = spec[spec.index("t  g[0..7] (pair heads)"):]
        blk = blk[blk.index("\n") + 1: blk.index("```")]
        nums = [int(v) for v in re.findall(r"\d+", blk)]
        spec_g = np.array(nums, dtype=np.int64).reshape(9, 17)[:, 1:]
        assert (spec_g == g[:9]).all(), "hash rows differ from spec 06 4.6"
        print("hash: the 144 rows of the spec 4.6 example match")
    else:
        print("hash: docs/spec/06-ple-ngram.md not present, its worked example not checked")

    # Table rows straight from the shards (numeric shard order), e exact and as BF16.
    trows = np.zeros((n, 16, 128), dtype=np.uint8)
    for i in range(n):
        for h in range(16):
            sh, loc = divmod(int(g[i, h]), ROWS_PER_SHARD)
            trows[i, h] = np.frombuffer(read_bytes(P_ + f"ple_embedding.ngram_embedding.shard_{sh}.weight", 128 * loc, 128), np.uint8)
    assert list(trows[3, 0, :8]) == [0xE0, 0xDE, 0x59, 0x6B, 0x5B, 0x5E, 0x51, 0x5F]   # spec 4.6, t = 3, head 0
    e = e4m3_table()[trows.reshape(n, 2048)] * scale
    print("sum(e) of the example:", np.round(e[:9].sum(axis=1), 9))
    eb = bf16_round(e)
    e_bits = (eb.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)

    kp = bf16_to_f64(read_tensor(P_ + "key_proj.weight"))
    vp = bf16_to_f64(read_tensor(P_ + "value_proj.weight"))
    gk = 1.0 + bf16_to_f64(read_tensor(P_ + "norm_key.weight"))
    gq = 1.0 + bf16_to_f64(read_tensor(P_ + "norm_query.weight"))
    gc = 1.0 + bf16_to_f64(read_tensor(P_ + "norm_conv.weight"))
    cw = bf16_to_f64(read_tensor(P_ + "conv1d.weight")).reshape(8192, 4)
    K = eb @ kp.T
    V = eb @ vp.T
    Kabs = np.abs(eb) @ np.abs(kp.T)   # sum |p| per output: the scale of the mma's truncation error (lab/mma)
    Vabs = np.abs(eb) @ np.abs(vp.T)

    # Streams: R (RMS about 1, a few large values), layer 0's MoE output y and its injection weights w.
    R = rng.normal(0, 1.0, (n, 8192)).astype(np.float32)
    R[:, rng.integers(0, 8192, 12)] *= 20
    y = rng.normal(0, 0.4, (n, 2048)).astype(np.float32)
    w = (2 * sigmoid(rng.normal(0, 1, (n, 4)))).astype(np.float32)
    H = (R.astype(np.float64) + np.repeat(w.astype(np.float64), 2048, axis=1) * np.tile(y.astype(np.float64), 4))
    H = H.astype(np.float32).astype(np.float64)

    def gnorm(X, gain):
        Xs = X.reshape(4, 2048)
        r = 1.0 / np.sqrt((Xs ** 2).mean(axis=1) + 1e-6)
        return (Xs * r[:, None]).reshape(8192) * gain

    Hp = np.zeros((n, 8192))
    Drms = np.zeros(n)
    hist = {}   # (slot, pos) -> N
    for i, (x, p1, p2, pos, slot, real) in enumerate(rows):
        if not real:
            continue
        Kn, Qn = gnorm(K[i], gk), gnorm(H[i], gq)
        z = (Kn * Qn).reshape(4, 2048).sum(axis=1) / np.sqrt(2048.0)
        u = np.sign(z) * np.sqrt(np.maximum(np.abs(z), 1e-6))
        sg = sigmoid(u)
        G = np.repeat(sg, 2048) * np.tile(V[i], 4)
        N = gnorm(G, gc)
        hist[(slot, pos)] = N
        A = sum(cw[:, 3 - k] * hist.get((slot, pos - 3 * k), np.zeros(8192)) for k in range(4))
        D = G + A / (1.0 + np.exp(-A))
        Hp[i] = H[i] + D
        Drms[i] = np.sqrt((D ** 2).mean())
        if i < 9:
            print(f"t {pos}  sg {np.round(sg, 6)}  sum(D) {D.sum():+.6f}")

    write_fixture(Path(__file__).parent / "data" / "ple_cases.bin", {
        "m": np.array(m, dtype=np.uint64), "P": np.array(P, dtype=np.uint64), "O": np.array(O, dtype=np.uint64),
        "rows": np.array([r[:5] for r in rows], dtype=np.int32), "real": np.array([r[5] for r in rows], dtype=np.int32),
        "g": g.astype(np.int32), "trows": trows, "e": e_bits,
        "R": R, "y": y, "w": w, "K": K, "V": V, "Kabs": Kabs, "Vabs": Vabs, "Hp": Hp, "Drms": Drms,
    })


if __name__ == "__main__":
    main()
