"""CPU reference forward pass of Mistral 5 Nano (95B-A7B) in numpy: the ground truth for the GPU engine.

Written from docs/nano/01..09 (one function per sublayer, in the spec's order of operations). Weights are read by
memmap straight from the checkpoint's safetensors shards, one tensor at a time, BF16 widened to f32 on the fly;
routed experts (MXFP4 + E8M0) are dequantised only when a token picks them. Slow and simple on purpose.

Usage (always with -I; numpy only):
  python -I model.py --chat "What is the capital of France?" [--effort low] [--gen 12]
  python -I model.py --ids 1,3,... [--gen 12] [--mx8] [--fp8-kv] [--f32-act] [--threads 8]
"""

import os
import sys


def _threads_from_argv(default=8):
    # OpenBLAS reads its thread count when numpy is imported, so it has to be set before the import below.
    for i, a in enumerate(sys.argv):
        if a == "--threads" and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if a.startswith("--threads="):
            return a.split("=", 1)[1]
    return str(default)


os.environ.setdefault("OPENBLAS_NUM_THREADS", _threads_from_argv())

import argparse  # noqa: E402
import json  # noqa: E402
import struct  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

DEFAULT_CKPT = r"D:\Models\Mistral-5-Nano-95B-A7B-Preview"
TOOLS_NANO = Path(__file__).resolve().parent.parent          # tools/nano (tekken_ref.py, chat_ref.py)

F32 = np.float32


# ---------------------------------------------------------------- checkpoint access

class Checkpoint:
    """Tensors of the four consolidated shards, by name, as memmapped views (nothing is read until used)."""

    DT = {"BF16": np.uint16, "F32": np.float32, "U8": np.uint8, "F16": np.float16}

    def __init__(self, folder):
        self.folder = Path(folder)
        self.params = json.loads((self.folder / "params.json").read_text(encoding="utf-8"))
        self.index = {}                                             # name -> (memmap, dtype name, shape, begin, end)
        for f in sorted(self.folder.glob("consolidated-*-of-*.safetensors")):
            with open(f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                header = json.loads(fh.read(n))
            mm = np.memmap(f, dtype=np.uint8, mode="r")
            base = 8 + n
            for name, e in header.items():
                if name == "__metadata__":
                    continue
                b, en = e["data_offsets"]
                self.index[name] = (mm, e["dtype"], tuple(e["shape"]), base + b, base + en)
        assert self.index, f"no safetensors shards in {self.folder}"

    def has(self, name):
        return name in self.index

    def raw(self, name):
        mm, dt, shape, b, e = self.index[name]
        return mm[b:e].view(self.DT[dt]).reshape(shape)

    def dtype(self, name):
        return self.index[name][1]

    def f32(self, name, rows=None):
        """The tensor (or a row range of it) as a new f32 array; BF16 is exact in f32."""
        a = self.raw(name)
        if rows is not None:
            a = a[rows[0]:rows[1]]
        dt = self.dtype(name)
        if dt == "BF16":
            return np.left_shift(a, 16, dtype=np.uint32).view(F32)
        if dt == "F32":
            return np.array(a, dtype=F32)
        raise ValueError(f"{name}: dtype {dt} is not a float tensor")


# ---------------------------------------------------------------- numerics helpers

def bf16(x):
    """Round f32 to the nearest BF16 (ties to even), returned as f32. No NaN expected (checked elsewhere)."""
    x = np.ascontiguousarray(x, dtype=F32)
    u = x.view(np.uint32)
    r = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return r.view(F32)


def e4m3(x):
    """Round to the nearest OCP E4M3 (fn) value, ties to even, saturating at +-448 (as `clamp` then `rtne` cast)."""
    x = np.asarray(x, dtype=F32)
    ax = np.minimum(np.abs(x), F32(448.0))
    _, e = np.frexp(ax)
    ex = np.maximum(e - 1, -6)                                       # floor(log2|x|), subnormal binade below 2^-6
    step = np.ldexp(F32(1.0), (ex - 3).astype(np.int32)).astype(F32)
    q = np.minimum(np.rint(ax / step) * step, F32(448.0))
    return np.copysign(q, x).astype(F32)


def pow2_scale_up(amax):
    """2^ceil(log2(amax / 448)): the scale rule of the checkpoint's qscales and the reference's activation quantiser."""
    amax = np.asarray(amax, dtype=F32)
    r = amax / F32(448.0)
    m, e = np.frexp(r)                                               # r = m * 2^e, m in [0.5, 1)
    ex = np.where(m == 0.5, e - 1, e)                                # exact powers of two stay
    s = np.ldexp(F32(1.0), ex.astype(np.int32)).astype(F32)
    return np.where(amax > 0, s, F32(1.0)).astype(F32)


def mx8_act(x):
    """MXFP8 activation fake-quantisation: blocks of 32 along the last axis, power-of-two scale rounded up."""
    sh = x.shape
    b = x.reshape(*sh[:-1], sh[-1] // 32, 32)
    s = pow2_scale_up(np.max(np.abs(b), axis=-1, keepdims=True))
    return (e4m3(np.clip(b / s, -448, 448)) * s).reshape(sh).astype(F32)


def sigmoid(x):
    return (F32(1.0) / (F32(1.0) + np.exp(-x))).astype(F32)


def silu(x):
    return (x / (F32(1.0) + np.exp(-x))).astype(F32)


def softplus(x):
    # linear above 20 as FLA / PyTorch do (02 section 9.1)
    return np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, F32(20.0))))).astype(F32)


def clamped_sq_relu(h):
    """relu(16 tanh(h / 16))^2 in f32 (04 section 4.2, 05 section 4); the caller rounds once to BF16."""
    c = F32(16.0) * np.tanh(h / F32(16.0))
    r = np.maximum(c, F32(0.0))
    return (r * r).astype(F32)


# MXFP4 (OCP E2M1) code -> value; a byte holds element 2i in the low nibble and 2i+1 in the high nibble (08 3.1)
_E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=F32)
# The same table on BF16 bit patterns, 4 codes (two bytes, little-endian) per lookup: one table read gives four
# values, 2.5x faster than a per-byte float lookup (the expert dequantisation dominates a decode step).
_B16 = (_E2M1.view(np.uint32) >> np.uint32(16)).astype(np.uint64)
_PAIR = _B16[np.arange(256) & 15] | (_B16[np.arange(256) >> 4] << np.uint64(16))                 # byte -> 2 codes
_QUAD = _PAIR[np.arange(65536) & 255] | (_PAIR[np.arange(65536) >> 8] << np.uint64(32))          # u16 -> 4 codes


def dequant_mxfp4(codes, scales):
    """codes U8 [out, in/2], scales U8 E8M0 [out, in/32] -> f32 [out, in] (exact: E8M0 down to 2^-127 fits f32)."""
    out, half = codes.shape
    n_in = half * 2
    assert scales.shape == (out, n_in // 32)
    s = np.asarray(scales)
    assert not np.any(s == 255), "E8M0 NaN scale"
    quads = _QUAD[np.ascontiguousarray(codes).view(np.uint16)]                                    # [out, in/4] u64
    vals = np.left_shift(quads.view(np.uint16), 16, dtype=np.uint32).view(F32)                     # [out, in]
    sc = np.ldexp(F32(1.0), s.astype(np.int32) - 127).astype(F32)
    v = vals.reshape(out, n_in // 32, 32)
    v *= sc[:, :, None]
    return vals


# ---------------------------------------------------------------- the model

class NanoRef:
    """State of one sequence plus the weights' accessor. forward() consumes new token ids and returns their logits."""

    def __init__(self, ckpt, bf16_act=True, mx8=False, fp8_kv=False, chunk_elems=48 << 20):
        self.ck = ckpt
        p = ckpt.params
        self.P = p
        self.H = p["dim"]
        self.eps = F32(p["norm_eps"])
        self.pattern = p["hybrid_layer_pattern"]
        assert len(self.pattern) == p["n_layers"] == 72
        self.bf16_act = bf16_act
        self.mx8 = mx8
        self.fp8_kv = fp8_kv
        self.chunk_elems = chunk_elems
        g = p["gdp"]
        self.NH, self.DK, self.DV, self.NU, self.KC = (g["n_qk_heads"], g["qk_head_dim"], g["v_head_dim"],
                                                       g["num_householder"], g["conv_kernel_size"])
        assert g["n_v_heads"] == self.NH and g["output_gate"] == "mamba2" and g["decay"]["activation"] == "softplus"
        self.NQ, self.D = p["n_heads"], p["head_dim"]
        assert p["n_kv_heads"] == 1 and p["nope"] == "nope"
        d = p["dsa"]
        self.TOPK, self.NI, self.DI, self.ieps = d["topk"], d["n_heads"], d["head_dim"], F32(d["norm_eps"])
        m = p["moe"]
        self.E, self.K, self.L, self.routed_scale = (m["num_experts"], m["num_experts_per_tok"],
                                                    m["expert_latent_dim"], F32(m["routed_scale"]))
        assert m["renorm_strategy"] == "NORMALIZED_SIGMOID" and m["router_bias_space"] == "score"
        self.clamp = F32(p["squared_relu_tanh_clamp_scale"])
        assert self.clamp == 16.0
        self.max_forget = F32(p["residual"]["wide_residual"]["retention"]["max_forget"])
        self.NS = p["residual"]["wide_residual"]["num_residuals"]

        # blocks: a mixer (M or *) plus at most one FFN letter (E or -) right after it (00 section 3)
        self.blocks = []
        for i, ch in enumerate(self.pattern):
            if ch in "M*":
                self.blocks.append({"mixer": i, "kind": ch, "ffn": None, "ffn_kind": None})
            else:
                assert ch in "E-" and self.blocks and self.blocks[-1]["ffn"] is None
                self.blocks[-1]["ffn"], self.blocks[-1]["ffn_kind"] = i, ch
        assert len(self.blocks) == 40
        self.moe_layers = [b["mixer"] for b in self.blocks if b["ffn_kind"] == "E"]
        assert len(self.moe_layers) == 28
        self.reset()

    def reset(self):
        self.pos = 0
        self.gdp_state = {}                     # mixer index -> S [NH, DV, DK] f32
        self.conv_hist = {}                     # mixer index -> last 3 raw inputs [3, 16896] (BF16 values)
        self.kv = {}                            # mixer index -> (K [P, 256], V [P, 256], KI [P, 128])

    # -------------------------------------------------- small pieces

    def rb(self, x):
        """A BF16 rounding point of the reference (09 section 2); a no-op with --f32-act."""
        return bf16(x) if self.bf16_act else np.asarray(x, dtype=F32)

    def lin(self, x, name):
        """x [T, in] times weight [out, in]^T -> [T, out] f32 (f32 accumulate). With --mx8, linears that carry a
        qscale_weight run as MXFP8 x MXFP8 (weights quantised with the checkpoint scales, activations per 32)."""
        W = self.ck.raw(name + ".weight")
        out_dim, in_dim = W.shape
        q8 = self.mx8 and self.ck.has(name + ".qscale_weight")
        if q8:
            x = mx8_act(x)
        rows = max(1, self.chunk_elems // in_dim)
        y = np.empty((x.shape[0], out_dim), dtype=F32)
        for r0 in range(0, out_dim, rows):
            r1 = min(out_dim, r0 + rows)
            w = self.ck.f32(name + ".weight", (r0, r1))
            if q8:
                s = self.ck.f32(name + ".qscale_weight", (r0, r1))                 # [rows, in/32]
                wb = w.reshape(r1 - r0, in_dim // 32, 32) / s[:, :, None]
                w = (e4m3(np.clip(wb, -448, 448)) * s[:, :, None]).reshape(r1 - r0, in_dim)
            y[:, r0:r1] = x @ w.T
        return y

    def vec(self, name):
        return self.ck.f32(name)

    def read(self, R, logit_name, norm_name):
        """Wide-residual read + RMSNorm (01 section 4.2): R [T, 3, H] -> [T, H]."""
        rl = self.vec(logit_name)
        a = self.rb(sigmoid(rl))                                            # read factors rounded to BF16
        mix = a[0] * R[:, 0] + a[1] * R[:, 1] + a[2] * R[:, 2]             # bf16 x bf16 products are exact in f32
        x = self.rb(mix)
        var = (np.sum(x.astype(np.float64) * x, axis=-1, keepdims=True) / self.H).astype(F32)
        w = self.vec(norm_name)
        return self.rb(x * (F32(1.0) / np.sqrt(var + self.eps)) * w)

    def write(self, R, u, prefix):
        """Wide-residual write (01 section 4.3): R[s] = bf16(fma(u, g[s], R[s] * k[s]))."""
        wl = self.vec(prefix + ".write_logit")
        rt = self.vec(prefix + ".discount.retention_logit")
        g = sigmoid(wl) * F32(2.0)
        k = (F32(1.0) - self.max_forget * sigmoid(-rt)).astype(F32)
        out = np.empty_like(R)
        u64 = u.astype(np.float64)
        for s in range(self.NS):
            rk = (R[:, s] * k[s]).astype(F32)
            out[:, s] = self.rb((u64 * np.float64(g[s]) + rk).astype(F32))   # one fma, emulated in f64
        return out

    def rmsnorm_generic(self, x, w, eps):
        """vLLM's plain RMSNorm module: bf16(x_hat) * w, rounded again (09 section 2, inferred there)."""
        var = (np.sum(x.astype(np.float64) * x, axis=-1, keepdims=True) / x.shape[-1]).astype(F32)
        xh = self.rb(x * (F32(1.0) / np.sqrt(var + eps)))
        return self.rb(xh * w)

    def layernorm(self, x, w, b, eps):
        mu = np.mean(x.astype(np.float64), axis=-1, keepdims=True).astype(F32)
        d = x - mu
        var = np.mean(d.astype(np.float64) * d, axis=-1, keepdims=True).astype(F32)
        return self.rb(d * (F32(1.0) / np.sqrt(var + eps)) * w + b)

    # -------------------------------------------------- GDP mixer (02)

    def gdp(self, m, x):
        T = x.shape[0]
        NH, DK, DV, NU = self.NH, self.DK, self.DV, self.NU
        pre = f"layers.{m}.attention."
        mq = self.rb(self.lin(x, pre + "wq"))
        mk = self.rb(self.lin(x, pre + "wk"))
        mv = self.rb(self.lin(x, pre + "wv"))
        z = self.rb(self.lin(x, pre + "wo_gate"))
        a = self.rb(self.lin(x, pre + "w_decay"))
        b = self.rb(self.lin(x, pre + "w_beta"))
        mraw = np.concatenate([mq, mk, mv], axis=1)                          # [T, 16896] raw conv input
        W = np.concatenate([self.vec(pre + "q_conv1d.weight"), self.vec(pre + "k_conv1d.weight"),
                            self.vec(pre + "v_conv1d.weight")], axis=0)      # [16896, 4], column 3 = current token
        C = mraw.shape[1]
        hist = self.conv_hist.get(m, np.zeros((self.KC - 1, C), dtype=F32))
        full = np.concatenate([hist, mraw], axis=0)                           # [3 + T, C]
        u = W[:, 0] * full[0:T]
        for tap in range(1, self.KC):
            u = u + W[:, tap] * full[tap:tap + T]                              # f32, tap order
        y = self.rb(silu(u))
        self.conv_hist[m] = full[-(self.KC - 1):].copy()                       # raw inputs, not SiLU outputs

        q = y[:, :NH * DK].reshape(T, NH, DK)
        k = y[:, NH * DK:NH * DK * (1 + NU)].reshape(T, NH, NU, DK)          # head-major, then update j
        v = y[:, NH * DK * (1 + NU):].reshape(T, NH, NU, DV)
        qs = (q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + F32(1e-6)) * F32(DK ** -0.5)).astype(F32)
        kn = (k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + F32(1e-6))).astype(F32)
        A_log = self.vec(pre + "decay.A_log")
        dt_bias = self.vec(pre + "decay.dt_bias")
        g = (-np.exp(A_log) * softplus(a + dt_bias)).astype(F32)              # [T, NH], log decay <= 0
        beta = sigmoid(b).reshape(T, NH, NU)                                   # f32

        S = self.gdp_state.get(m)
        if S is None:
            S = np.zeros((NH, DV, DK), dtype=F32)
        o = np.empty((T, NH, DV), dtype=F32)
        with np.errstate(under="ignore"):
            for t in range(T):
                S = S * np.exp(g[t])[:, None, None]                           # decay once, before the updates
                for j in range(NU):
                    kj = kn[t, :, j]                                           # [NH, DK]
                    pj = np.einsum("hdk,hk->hd", S, kj)                        # what the state answers for key j
                    S = S + (beta[t, :, j, None] * (v[t, :, j] - pj))[:, :, None] * kj[:, None, :]
                o[t] = np.einsum("hdk,hk->hd", S, qs[t])                       # read once, after the 3rd update
        self.gdp_state[m] = S.astype(F32)
        o = self.rb(o)
        r = o * silu(z.reshape(T, NH, DV))                                    # gate first (mamba2)
        var = np.mean(r.astype(np.float64) * r, axis=-1, keepdims=True).astype(F32)
        n = self.rb(r * (F32(1.0) / np.sqrt(var + self.eps)) * self.vec(pre + "o_norm.weight").reshape(NH, DV))
        return self.rb(self.lin(n.reshape(T, NH * DV), pre + "wo"))

    # -------------------------------------------------- DSA mixer (03)

    def kv_fp8(self, x):
        """FP8 KV emulation: power-of-two scale per 128 values (03 section 4.6)."""
        b = x.reshape(x.shape[0], -1, 128)
        s = pow2_scale_up(np.max(np.abs(b), axis=-1, keepdims=True))
        return (e4m3(np.clip(b / s, -448, 448)) * s).reshape(x.shape).astype(F32)

    def dsa(self, m, x, stats):
        T = x.shape[0]
        pre = f"layers.{m}.attention."
        q = self.rb(self.lin(x, pre + "wq")).reshape(T, self.NQ, self.D)
        k = self.rb(self.lin(x, pre + "wk"))
        v = self.rb(self.lin(x, pre + "wv"))
        if self.fp8_kv:
            k, v = self.kv_fp8(k), self.kv_fp8(v)
        # indexer key: from x itself, LayerNorm with bias (03 4.2)
        kr = self.rb(self.lin(x, pre + "indexer.wk"))
        kI = self.layernorm(kr, self.vec(pre + "indexer.k_norm.weight"), self.vec(pre + "indexer.k_norm.bias"),
                            self.ieps)
        # indexer query from LayerNorm(x), head weights raw from x (03 4.3)
        xq = self.layernorm(x, self.vec(pre + "indexer.q_input_norm.weight"),
                            self.vec(pre + "indexer.q_input_norm.bias"), self.ieps)
        qI = self.rb(self.lin(xq, pre + "indexer.wq_b")).reshape(T, self.NI, self.DI)
        wI = (self.rb(self.lin(x, pre + "indexer.weights_proj")) * F32(1.0 / np.sqrt(self.NI * self.DI))).astype(F32)

        K0, V0, KI0 = self.kv.get(m, (np.zeros((0, self.D), F32), np.zeros((0, self.D), F32),
                                      np.zeros((0, self.DI), F32)))
        K = np.concatenate([K0, k], axis=0)
        V = np.concatenate([V0, v], axis=0)
        KI = np.concatenate([KI0, kI], axis=0)
        self.kv[m] = (K, V, KI)
        p0 = K0.shape[0]
        o = np.empty((T, self.NQ, self.D), dtype=F32)
        scale = F32(self.D ** -0.5)
        for t in range(T):
            n = p0 + t + 1                                                     # causal range [0, p], p included
            dots = KI[:n] @ qI[t].T                                            # [n, NI]
            score = np.maximum(dots, F32(0.0)) @ wI[t]                         # sum_h wI[h] relu(qI[h] . kI(s))
            assert np.all(np.isfinite(score)), "indexer score not finite"
            order = np.argsort(-score, kind="stable")                         # ties: lower position first
            sel = np.sort(order[:min(self.TOPK, n)])
            if n <= self.TOPK:
                assert sel.shape[0] == n and np.array_equal(sel, np.arange(n)), "top-2048 must keep everything"
                stats["full_sel"] += 1
            else:
                stats["sparse_sel"] += 1
            l = (q[t] @ K[sel].T) * scale                                      # [NQ, n_sel]
            l = l - np.max(l, axis=-1, keepdims=True)
            e = np.exp(l)
            a = e / np.sum(e, axis=-1, keepdims=True)
            o[t] = a @ V[sel]
        o = self.rb(o)
        return self.rb(self.lin(o.reshape(T, self.NQ * self.D), pre + "wo"))

    # -------------------------------------------------- FFNs (04, 05)

    def dense(self, f_idx, f):
        pre = f"layers.{f_idx}.ffn.ffn."
        h = self.rb(self.lin(f, pre + "w1"))
        a = self.rb(clamped_sq_relu(h))
        return self.rb(self.lin(a, pre + "w2"))

    def moe(self, m, s, f, route_out):
        """Routed branch on the shortcut read s, shared expert on the FFN read f; returns routed + shared in f32."""
        T = s.shape[0]
        pre = f"layers.{m}."
        # router (04 4.1): f32 from BF16 weights; bias only for the choice; weights from unbiased scores x 3.16
        zr = self.lin(s, pre + "gate")
        sc = sigmoid(zr)
        key = (sc + self.ck.f32(pre + "router_biases")).astype(F32)
        assert np.all(np.isfinite(key)), "router key not finite"
        idx = np.argsort(-key, axis=1, kind="stable")[:, :self.K]             # ties: lower expert index wins
        scs = np.take_along_axis(sc, idx, axis=1)
        w = (scs / np.sum(scs, axis=1, keepdims=True) * self.routed_scale).astype(F32)
        route_out.append((idx.astype(np.int32), w))

        lat = self.rb(self.lin(s, pre + "routed_expert_down_proj"))           # [T, 768]
        Y = np.zeros((T, self.K, self.L), dtype=F32)
        for e in np.unique(idx):
            rows, ks = np.nonzero(idx == e)
            ep = f"{pre}experts.{int(e)}."
            W1 = dequant_mxfp4(self.ck.raw(ep + "w1.weight"), self.ck.raw(ep + "w1.weight_scale"))   # [4096, 768]
            xin = mx8_act(lat[rows]) if self.mx8 else lat[rows]
            h = self.rb(xin @ W1.T)
            a = self.rb(clamped_sq_relu(h))
            W2 = dequant_mxfp4(self.ck.raw(ep + "w2.weight"), self.ck.raw(ep + "w2.weight_scale"))   # [768, 4096]
            if self.mx8:
                a = mx8_act(a)
            Y[rows, ks] = self.rb(a @ W2.T)
        racc = np.zeros((T, self.L), dtype=F32)
        for kk in range(self.K):                                              # weighted sum in selection order
            racc = racc + w[:, kk:kk + 1] * Y[:, kk]
        racc = self.rb(racc)
        rn = self.rmsnorm_generic(racc, self.vec(pre + "routed_expert_norm.weight"), self.eps)
        routed = self.rb(self.lin(rn, pre + "routed_expert_up_proj"))
        # shared expert on f (04 4.3)
        hS = self.rb(self.lin(f, pre + "shared_experts.w1"))
        aS = self.rb(clamped_sq_relu(hS))
        shared = self.rb(self.lin(aS, pre + "shared_experts.w2"))
        return (routed + shared).astype(F32)                                   # FP32 sum, not rounded (04 4.4)

    # -------------------------------------------------- whole model

    def head(self, h):
        """FP32 logits: BF16 operands, f32 accumulate and result (06 section 4)."""
        W = self.ck.raw("output.weight")
        V = W.shape[0]
        out = np.empty((h.shape[0], V), dtype=F32)
        rows = max(1, self.chunk_elems // W.shape[1])
        for r0 in range(0, V, rows):
            r1 = min(V, r0 + rows)
            out[:, r0:r1] = h @ self.ck.f32("output.weight", (r0, r1)).T
        return out

    def forward(self, ids, dump=None, log=None):
        """Feed new token ids (continuing the sequence); returns logits [T, vocab] f32.
        dump: an optional dict that receives the per-position tensors described in golden.py's manifest."""
        ids = np.asarray(ids, dtype=np.int64)
        T = ids.shape[0]
        emb = self.ck.raw("tok_embeddings.weight")
        e = np.left_shift(emb[ids], 16, dtype=np.uint32).view(F32)          # [T, H], no scaling
        R = np.repeat(e[:, None, :], self.NS, axis=1).astype(F32)           # three identical streams
        stats = {"full_sel": 0, "sparse_sel": 0}
        route = []
        if dump is not None:
            dump["embedding"] = e.copy()
            dump["streams"] = np.zeros((72, T, self.NS, self.H), dtype=F32)
            dump["sublayer_out"] = np.zeros((72, T, self.H), dtype=F32)
        t0 = time.perf_counter()
        for bi, blk in enumerate(self.blocks):
            m = blk["mixer"]
            a = self.read(R, f"layers.{m}.attention_connection.reader.read_logit", f"layers.{m}.attention_norm.weight")
            moe = blk["ffn_kind"] == "E"
            if moe:                                                          # same R as the mixer read (01 4.4)
                s = self.read(R, f"layers.{m}.shortcut_moe_reader.read_logit", f"layers.{m}.shortcut_moe_pre_norm.weight")
            y = self.gdp(m, a) if blk["kind"] == "M" else self.dsa(m, a, stats)
            R = self.write(R, y, f"layers.{m}.attention_connection.writer")
            if dump is not None:
                dump["streams"][m] = R
                dump["sublayer_out"][m] = y
            if blk["ffn"] is not None:
                fi = blk["ffn"]
                own = m if moe else fi                                       # MoE tensors live under the mixer index
                f = self.read(R, f"layers.{own}.ffn_connection.reader.read_logit", f"layers.{own}.ffn_norm.weight")
                u = self.moe(m, s, f, route) if moe else self.dense(fi, f)
                R = self.write(R, u, f"layers.{own}.ffn_connection.writer")
                if dump is not None:
                    dump["streams"][fi] = R
                    dump["sublayer_out"][fi] = u
            if log:
                log(f"  block {bi:2d} ({blk['kind']}{blk['ffn_kind'] or ' '}) {time.perf_counter() - t0:7.1f} s")
        assert np.all(np.isfinite(R)), "streams not finite"
        h = self.read(R, "wide_residual_readout.read_logit", "norm.weight")
        logits = self.head(h)
        assert np.all(np.isfinite(logits)), "logits not finite"
        self.pos += T
        if dump is not None:
            dump["final_hidden"] = h
            dump["router_experts"] = np.stack([r[0] for r in route])        # [28, T, 10]
            dump["router_weights"] = np.stack([r[1] for r in route])        # [28, T, 10]
            dump["dsa_stats"] = stats
        return logits


# ---------------------------------------------------------------- prompt helpers

def tekken():
    sys.path.insert(0, str(TOOLS_NANO))
    import tekken_ref as T                                                 # noqa: E402
    return T, T.Tekken(T.DEFAULT_TEKKEN)


def chat_ids(T, tk, user_text, effort="low", system=None):
    import chat_ref as C                                                   # noqa: E402  (tools/nano on sys.path)
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user_text}]
    return C.to_ids(tk, C.segments(msgs, reasoning_effort=effort))


def greedy(model, logits_last, n, log=None, stop_ids=(2,)):
    """Greedy continuation of n tokens from the last logits; returns ids and per-step top-5 and times."""
    out, steps = [], []
    nxt = int(np.argmax(logits_last))
    for i in range(n):
        out.append(nxt)
        if nxt in stop_ids:
            break
        t0 = time.perf_counter()
        lg = model.forward([nxt])[0]
        dt = time.perf_counter() - t0
        top = np.argsort(-lg, kind="stable")[:5]
        steps.append({"fed": nxt, "seconds": round(dt, 2), "top5": [[int(t), float(lg[t])] for t in top]})
        if log:
            log(f"  gen {i:2d}: fed {nxt} -> next {int(top[0])} ({dt:.1f} s)")
        nxt = int(top[0])
    return out, steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--ids", help="comma-separated token ids (raw, BOS included if wanted)")
    ap.add_argument("--chat", help="a user message, encoded with tools/nano/chat_ref.py")
    ap.add_argument("--text", help="plain text, encoded with tekken_ref.py after <s>")
    ap.add_argument("--effort", default="low", choices=["low", "high", "max"])
    ap.add_argument("--gen", type=int, default=0, help="greedy tokens to generate")
    ap.add_argument("--mx8", action="store_true", help="emulate MXFP8 for the linears that carry qscale_weight")
    ap.add_argument("--fp8-kv", action="store_true", help="emulate the FP8 KV cache (pow2 scale per 128)")
    ap.add_argument("--f32-act", action="store_true", help="no BF16 rounding of activations (pure f32)")
    ap.add_argument("--threads", default="8", help="OpenBLAS threads (set before numpy loads)")
    ap.add_argument("-v", action="store_true", help="time per block")
    a = ap.parse_args()
    T, tk = tekken()
    if a.ids:
        ids = [int(x) for x in a.ids.split(",") if x.strip()]
    elif a.chat:
        ids = chat_ids(T, tk, a.chat, a.effort)
    elif a.text is not None:
        ids = [1] + T.encode(tk, a.text)
    else:
        ap.error("give --ids, --chat or --text")
    print(f"{len(ids)} ids: {ids}")
    print("prompt:", T.decode(tk, ids, keep_special=True))
    model = NanoRef(Checkpoint(a.ckpt), bf16_act=not a.f32_act, mx8=a.mx8, fp8_kv=a.fp8_kv)
    t0 = time.perf_counter()
    logits = model.forward(ids, log=print if a.v else None)
    dt = time.perf_counter() - t0
    print(f"prompt pass: {dt:.1f} s ({dt / len(ids):.2f} s per token)")
    for p in range(len(ids)):
        top = np.argsort(-logits[p], kind="stable")[:5]
        print(f"  pos {p:2d} id {ids[p]:6d} {T.decode(tk, [ids[p]], keep_special=True)!r:>14} -> "
              + ", ".join(f"{T.decode(tk, [int(t)], keep_special=True)!r} {logits[p][t]:.2f}" for t in top))
    if a.gen:
        gen, steps = greedy(model, logits[-1], a.gen, log=print)
        print("generated ids:", gen)
        print("generated text:", repr(T.decode(tk, gen, keep_special=True)))
        if steps:
            print(f"decode: {sum(s['seconds'] for s in steps) / len(steps):.1f} s per token")
    return 0


if __name__ == "__main__":
    sys.exit(main())
