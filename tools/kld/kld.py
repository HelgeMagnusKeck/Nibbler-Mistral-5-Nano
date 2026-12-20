# kld.py - Nibbler's output against the original BF16 model run by llama.cpp, in the measures llama.cpp's own
# `llama-perplexity --kl-divergence` reports (mean / percentile KLD, same top token, perplexity, delta p), so the
# numbers can be set beside the ones people publish for other engines and quantizations. README.md has the steps.
#
#   python -I tools/kld/kld.py ref   <base.kld> <out dir> <set> [--bos <id>]   llama.cpp base -> <out dir>/<set>.bin
#   python -I tools/kld/kld.py stats <base.kld> <cand> [<cand> ...] [--json <out.json>]
#
# <base.kld>: the file `llama-perplexity --kl-divergence-base <file>` writes for the reference (the BF16 model).
# <cand>: a gate_run output file (run with --set <set> --ref <out dir>, so it holds the gather of the reference's
# 256 ids) or another llama.cpp base file of the same text (a llama.cpp candidate, compared on the full vocabulary).
#
# Base file (llama.cpp b13358, tools/perplexity): "_logits_", i32 n_ctx, i32 n_vocab, i32 n_chunk, i32
# tokens[n_chunk * n_ctx]; then per chunk, for the positions n_ctx/2 .. n_ctx-2 (each predicting the next token), nv =
# 2 * ((n_vocab + 1) / 2) + 4 u16 values: two f32 (scale, lowest log-probability) and n_vocab u16 q, log p = low + scale
# * q (log-probabilities more than 16 below the top one are clipped to the lowest).
import json
import os
import struct
import sys

import numpy as np

K = 256


class Base:
    """A llama.cpp KL-divergence base file, read chunk by chunk through a memory map."""

    def __init__(self, path):
        with open(path, "rb") as f:
            head = f.read(20)
        if head[:8] != b"_logits_":
            raise SystemExit(f"{path} is not a llama.cpp logits file")
        self.n_ctx, self.n_vocab, self.n_chunk = struct.unpack("<3i", head[8:20])
        self.first = self.n_ctx // 2
        self.rows = self.n_ctx - 1 - self.first
        self.nv = 2 * ((self.n_vocab + 1) // 2) + 4
        self.tokens = np.fromfile(path, dtype="<i4", count=self.n_chunk * self.n_ctx, offset=20).reshape(self.n_chunk, self.n_ctx)
        off = 20 + self.tokens.nbytes
        self.data = np.memmap(path, dtype="<u2", mode="r", offset=off, shape=(self.n_chunk, self.rows, self.nv))

    def logp(self, c, r0, r1):
        """Log-probabilities [r1 - r0, n_vocab] (f32) of the scored rows r0..r1 of chunk c (row 0 = position n_ctx/2)."""
        raw = np.asarray(self.data[c, r0:r1])
        sc = raw[:, 0:4].copy().view("<f4")   # [rows, 2]: scale, lowest log p
        return sc[:, 1:2] + sc[:, 0:1] * raw[:, 4:4 + self.n_vocab].astype(np.float32)

    def next_ids(self, c, r0, r1):
        return self.tokens[c, self.first + 1 + r0:self.first + 1 + r1]

    def blocks(self, step=256):
        """(chunk, r0, r1) over every scored row, a block at a time (a whole chunk is 4 GB as f64)."""
        for c in range(self.n_chunk):
            for r0 in range(0, self.rows, step):
                yield c, r0, min(self.rows, r0 + step)


def top_k(lp):
    """The K largest log-probabilities of every row, largest first, with their ids (the same selection everywhere)."""
    idx = np.argpartition(-lp, K, axis=1)[:, :K]
    v = np.take_along_axis(lp, idx, axis=1)
    o = np.argsort(-v, axis=1, kind="stable")
    return np.take_along_axis(idx, o, axis=1), np.take_along_axis(v, o, axis=1)


def write_ref(base_path, out_dir, set_name, bos):
    b = Base(base_path)
    os.makedirs(out_dir, exist_ok=True)
    meta = json.dumps({"form": "llama.cpp KL-divergence base", "file": os.path.basename(base_path), "n_ctx": b.n_ctx,
                       "scored_from": b.first, "n_vocab": b.n_vocab}).encode()
    with open(os.path.join(out_dir, set_name + ".bin"), "wb") as f:
        f.write(b"NBGATE01" + struct.pack("<4I", K, b.n_chunk, 0, len(meta)) + meta)
        for c in range(b.n_chunk):
            name = f"{set_name}/chunk{c:03d}".encode()
            toks = b.tokens[c].copy()
            if bos is not None:
                toks[0] = bos   # llama-perplexity puts BOS in front of every chunk
            f.write(struct.pack("<I", len(name)) + name + struct.pack("<I", b.n_ctx) + toks.astype("<i4").tobytes())
        for c in range(b.n_chunk):
            n = b.n_ctx
            top_id = np.zeros((n, K), np.int32)
            top_lp = np.zeros((n, K), np.float32)
            rest = np.full(n, np.nan, np.float32)      # NaN: a position llama.cpp did not score
            next_lp = np.full(n, np.nan, np.float32)
            for r0 in range(0, b.rows, 256):
                r1 = min(b.rows, r0 + 256)
                lp = b.logp(c, r0, r1)
                idx, v = top_k(lp)
                s = slice(b.first + r0, b.first + r1)
                top_id[s], top_lp[s] = idx, v
                rest[s] = np.maximum(0.0, 1.0 - np.exp(v.astype(np.float64)).sum(axis=1))
                next_lp[s] = np.take_along_axis(lp, b.next_ids(c, r0, r1)[:, None], axis=1)[:, 0]
            for a in (top_id, top_lp, rest, next_lp):
                f.write(a.astype("<i4" if a.dtype == np.int32 else "<f4").tobytes())
    print(f"{set_name}: {b.n_chunk} chunks of {b.n_ctx} tokens, {b.n_chunk * b.rows} scored positions -> {out_dir}")


def read_gate(path):
    with open(path, "rb") as f:
        raw = f.read()
    if raw[:8] != b"NBGATE01":
        raise SystemExit(f"{path} is not a gate file")
    k, nd, flags, ml = struct.unpack_from("<4I", raw, 8)
    pos = 24 + ml
    meta = json.loads(raw[24:pos])
    docs = []
    for _ in range(nd):
        (nl,) = struct.unpack_from("<I", raw, pos)
        name = raw[pos + 4:pos + 4 + nl].decode()
        pos += 4 + nl
        (n,) = struct.unpack_from("<I", raw, pos)
        toks = np.frombuffer(raw, "<i4", n, pos + 4)
        pos += 4 + 4 * n
        docs.append({"name": name, "tokens": toks})
    for d in docs:
        n = len(d["tokens"])

        def arr(dt, cnt):
            nonlocal pos
            a = np.frombuffer(raw, dt, cnt, pos)
            pos += a.nbytes
            return a

        d["top_id"] = arr("<i4", n * k).reshape(n, k)
        d["top_lp"] = arr("<f4", n * k).reshape(n, k)
        d["rest"] = arr("<f4", n)
        d["next_lp"] = arr("<f4", n)
        if flags & 1:
            d["g_lp"] = arr("<f4", n * k).reshape(n, k).astype(np.float64)
            d["g_rest"] = arr("<f4", n).astype(np.float64)
    return meta, flags, docs


def summarize(kl, same, nll_r, nll_c, dp):
    kl = np.concatenate(kl)
    same = np.concatenate(same)
    nll_r, nll_c, dp = np.concatenate(nll_r), np.concatenate(nll_c), np.concatenate(dp)
    n = len(kl)
    ppl_r, ppl_c = float(np.exp(nll_r.mean())), float(np.exp(nll_c.mean()))
    d = nll_c - nll_r
    return {
        "positions": n,
        "kld_mean": float(kl.mean()), "kld_mean_err": float(kl.std(ddof=1) / np.sqrt(n)),
        "kld_median": float(np.median(kl)), "kld_p99": float(np.percentile(kl, 99)),
        "kld_p999": float(np.percentile(kl, 99.9)), "kld_max": float(kl.max()),
        "same_top": float(same.mean()), "same_top_err": float(np.sqrt(same.mean() * (1 - same.mean()) / (n - 1))),
        "ppl_ref": ppl_r, "ppl": ppl_c, "ln_ppl_ratio": float(d.mean()), "ln_ppl_ratio_err": float(d.std(ddof=1) / np.sqrt(n)),
        "dp_mean": float(dp.mean()), "dp_rms": float(np.sqrt((dp * dp).mean())),
    }


def stats(base_path, cand_path):
    b = Base(base_path)
    kl, same, nr, nc, dp = [], [], [], [], []
    kl_b = []   # the gate's partition estimate on a full-vocabulary candidate, to show what the partition misses
    full = cand_path.endswith(".kld")
    if full:
        cb = Base(cand_path)
        if cb.n_ctx != b.n_ctx or cb.n_chunk != b.n_chunk or not np.array_equal(cb.tokens, b.tokens):
            raise SystemExit(f"{cand_path}: another text than {base_path}")
        form = "llama.cpp, full vocabulary"
    else:
        meta, flags, docs = read_gate(cand_path)
        if not flags & 1 or len(docs) != b.n_chunk:
            raise SystemExit(f"{cand_path}: not run with --ref on this reference")
        form = meta.get("form", "?")
    for c, r0, r1 in b.blocks():
        lr = b.logp(c, r0, r1)
        nxt = b.next_ids(c, r0, r1)
        idx, v = top_k(lr)
        v = v.astype(np.float64)
        ptop = np.exp(v)
        rr = np.maximum(0.0, 1 - ptop.sum(axis=1))
        tail_r = np.where(rr > 0, rr * np.log(np.maximum(rr, 1e-300)), 0.0)
        r_next = np.take_along_axis(lr, nxt[:, None], axis=1)[:, 0].astype(np.float64)
        if full:
            lc = cb.logp(c, r0, r1)
            d = np.where(lr > -16, np.exp(lr.astype(np.float64)) * (lr.astype(np.float64) - lc), 0.0)   # llama.cpp: log p > -16
            kl.append(d.sum(axis=1))
            same.append(lr.argmax(axis=1) == lc.argmax(axis=1))
            c_next = np.take_along_axis(lc, nxt[:, None], axis=1)[:, 0].astype(np.float64)
            g = np.take_along_axis(lc, idx, axis=1).astype(np.float64)
            gr = np.maximum(1e-300, 1 - np.exp(g).sum(axis=1))
        else:
            dd = docs[c]
            s = slice(b.first + r0, b.first + r1)
            g, gr = dd["g_lp"][s], np.maximum(1e-300, dd["g_rest"][s])
            same.append(lr.argmax(axis=1) == dd["top_id"][s][:, 0])
            c_next = dd["next_lp"][s].astype(np.float64)
        part = np.where(v > -16, ptop * (v - g), 0.0).sum(axis=1) + tail_r - np.where(rr > 0, rr * np.log(gr), 0.0)
        (kl_b if full else kl).append(part)
        nr.append(-r_next)
        nc.append(-c_next)
        dp.append(np.exp(c_next) - np.exp(r_next))
    out = summarize(kl, same, nr, nc, dp)
    out["form"] = form
    out["file"] = cand_path
    if kl_b:
        out["kld_mean_partition"] = float(np.concatenate(kl_b).mean())
    return out


def main(argv):
    if len(argv) >= 4 and argv[0] == "ref":
        bos = int(argv[argv.index("--bos") + 1]) if "--bos" in argv else None
        write_ref(argv[1], argv[2], argv[3], bos)
        return 0
    if len(argv) >= 3 and argv[0] == "stats":
        js = argv[argv.index("--json") + 1] if "--json" in argv else None
        cands = [a for i, a in enumerate(argv[2:], 2) if a != "--json" and argv[i - 1] != "--json"]
        res = []
        for cp in cands:
            r = stats(argv[1], cp)
            res.append(r)
            print(f"{r['form']}  ({os.path.basename(os.path.dirname(cp)) or cp})")
            print(f"  positions {r['positions']}   mean KLD {r['kld_mean']:.5f} +- {r['kld_mean_err']:.5f}   median "
                  f"{r['kld_median']:.5f}   99 % {r['kld_p99']:.4f}   99.9 % {r['kld_p999']:.4f}   max {r['kld_max']:.3f}")
            print(f"  same top token {100 * r['same_top']:.2f} +- {100 * r['same_top_err']:.2f} %   PPL {r['ppl']:.4f} "
                  f"(reference {r['ppl_ref']:.4f}, ln ratio {r['ln_ppl_ratio']:+.5f} +- {r['ln_ppl_ratio_err']:.5f})   "
                  f"delta p {100 * r['dp_mean']:+.3f} %, RMS {100 * r['dp_rms']:.3f} %"
                  + (f"   (256-id partition: {r['kld_mean_partition']:.5f})" if "kld_mean_partition" in r else ""))
        if js:
            with open(js, "w") as f:
                json.dump(res, f, indent=1)
        return 0
    print(__doc__ if __doc__ else open(__file__).read().split("import json")[0])
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
