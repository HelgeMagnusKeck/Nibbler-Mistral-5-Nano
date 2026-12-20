# 01 - Wide residual: three streams, reads and writes

Spec `01-residual`, written 2026-12-18. Scope: the residual of Mistral 5 Nano (NemoChonk Nano 95B-A7B Preview):
how the embedding becomes three streams, how every sublayer reads its input from them and writes its output back,
the order inside one block, and the final readout before the head. Citation keys are defined in `00-index.md`
section 0. Nothing was run on the GPU; no reference code was run. Numbers marked [Cn] were read from the checkpoint
(tiny tensors only, `<ref>/scratch/mistral5/peek.py`).

## 1. What it does

Instead of one residual vector the model keeps `NS = 3` vectors ("streams") of `H = 3072` values per token. Every
sublayer input is a weighted sum of the three streams followed by an RMSNorm (a "read"); every sublayer output is
added to all three streams with a per-stream gain, after each stream has been shrunk a little by a per-stream
retention factor (a "write"). All weights of reads and writes are **constants per sublayer** (3 learned logits each),
not functions of the token. That is the main difference to Qwen4's hyper-connections (Nibbler `docs/spec/01-forward.md`),
whose read and inject weights are computed per token.

## 2. Config

| Name | Value | Source |
| --- | --- | --- |
| `NS` streams | 3 | P `residual.wide_residual.num_residuals`; V/cfg:575 |
| `H` stream width | 3072 | P `dim` |
| `max_forget` | 0.1 | P `residual.wide_residual.retention.max_forget`; V/cfg:576 |
| `wide_embedding` | false: the three streams start as copies of one embedding row | P; V/model:798 |
| `write_init_scale` 0.01, `retention.init` 0.999 | training initialisation only, not used at inference | P |
| RMSNorm eps | 1e-5 (`norm_eps`) | P; V/model:333 |
| stream dtype | the model dtype, BF16 (`residual_in_fp32` is absent, so False) | V/model:700, 798 |

## 3. Tensors

All BF16, shape [3]. In the checkpoint they sit under the sublayer index of the sublayer they serve (H; for the MoE
ones that is the index of the mixer before the `E`, see `00-index.md` section 3).

| Tensor | Count | Use |
| --- | --- | --- |
| `layers.{m}.attention_connection.reader.read_logit` | 40 (one per mixer) | read for the mixer (GDP or DSA) |
| `layers.{m}.attention_connection.writer.write_logit` | 40 | write gain of the mixer output |
| `layers.{m}.attention_connection.writer.discount.retention_logit` | 40 | retention before the mixer write |
| `layers.{f}.ffn_connection.reader.read_logit` | 32 (28 MoE + 4 dense) | read for the FFN (shared expert or dense FFN) |
| `layers.{f}.ffn_connection.writer.write_logit` | 32 | write gain of the FFN output |
| `layers.{f}.ffn_connection.writer.discount.retention_logit` | 32 | retention before the FFN write |
| `layers.{m}.shortcut_moe_reader.read_logit` | 28 | the second read at block start, for the routed experts (04) |
| `wide_residual_readout.read_logit` | 1 | final read before the head (06) |

The norms that follow a read: `attention_norm.weight` [3072] (mixer read), `ffn_norm.weight` [3072] (FFN read),
`shortcut_moe_pre_norm.weight` [3072] (shortcut read), top-level `norm.weight` [3072] (final read). RMSNorm weights
multiply directly (`y = x / rms * w`, no `1 + w`): their means are 0.92, 1.22, 0.38, 1.92 [C1].

vLLM loads the logits into FP32 parameters (V/wr:439, 468-471); the BF16 values are exact in FP32. llama.cpp's
converter folds the constants at conversion time: `sigmoid(read_logit)`, `2*sigmoid(write_logit)`, and a 3x3
diagonal matrix `diag(1 - max_forget*sigmoid(-retention_logit))` (L/conv:148-156).

## 4. Math

Notation: `R[s]` [3072], s = 0, 1, 2, the streams of one token. `sig(x) = 1 / (1 + exp(-x))`.

### 4.1 Start

```
e      = tok_embeddings[id]                    BF16 [3072], no scaling          (V/model:795-798; L/nc:213-216)
R[s]   = e            for s = 0, 1, 2          three identical copies
```

### 4.2 Read (sublayer input)

With the read logits `rl` [3] and the norm weight `w` [3072] of that read:

```
a[s]   = bf16( sig(rl[s]) )                    computed in FP32, then ROUNDED TO BF16   (V/wr:192-196)
mix    = sum_s a[s] * R[s]                     FP32 products and FP32 sum, s = 0,1,2 in order (fma)
x      = bf16(mix)                             rounded to BF16 before the norm          (V/wr:77)
var    = sum_i x[i]^2 / 3072                   FP32 (round-to-nearest division)          (V/wr:78-80)
out[i] = bf16( x[i] * rsqrt(var + 1e-5) * w[i] )   weight applied in FP32, one rounding at the end (V/wr:81)
```

The read weights are plain sigmoids: they do not sum to 1, they are not a softmax. Because an RMSNorm follows, a
common factor of the three weights cancels (up to eps); only their ratios matter. Example, layer 0: all three read
logits are -2.953 (the streams are identical there anyway), a = 0.0496 each [C2].

The torch fallback (V/wr:441-447, used off CUDA) computes `sigmoid(read_logit).to(stream dtype) @ streams` and then
the generic RMSNorm; same math, possibly other rounding inside the norm.

### 4.3 Write (sublayer output)

With the write logits `wl` [3], retention logits `rt` [3] and the sublayer output `u` [3072] (BF16, or for MoE the
FP32 sum of two BF16 vectors, see 4.4):

```
g[s]   = 2 * sig(wl[s])                         FP32, range (0, 2)                    (V/wr:179)
k[s]   = 1 - 0.1 * sig(-rt[s])                  FP32, range (0.9, 1.0)                (V/wr:180-182)
R[s]   = bf16( u * g[s] + R[s] * k[s] )         one fma in FP32, stored as BF16        (V/wr:183)
```

Every stream gets the same update `u`, scaled differently. The retention is applied to the **old** stream before
adding. The torch fallback rounds `g` and `k` to BF16 first (V/wr:476-484); the CUDA kernel does not.

Values seen [C2]: layer 0 mixer write gains 0.0188, 7.7e-9, 0.0632 (stream 1 is effectively not written by layer 0);
layer 5's FFN write gains 3.6e-16, 0.0220, 0.0015; retentions are near 0.90 in early layers and near 0.95 in layer 70.
Gains of 1e-8 to 1e-16 are real: a write is not "u added to every stream". Do not skip a stream whose gain is tiny
unless a measurement shows it does not matter (its retention still applies).

### 4.4 One block

A block is one mixer sublayer plus at most one FFN sublayer (`00-index.md` section 3; V/pat:22-45). For streams `R`
entering block b:

```
1  a  = Read(R; attention_connection.reader, attention_norm)           mixer input
2  s  = Read(R; shortcut_moe_reader, shortcut_moe_pre_norm)            only MoE blocks; same R as step 1
3  y  = Mixer(a)                       GDP (02) or DSA (03)
4  R  = Write(R, y; attention_connection.writer)
5  f  = Read(R; ffn_connection.reader, ffn_norm)                        only blocks with an FFN; reads the R of step 4
6  u  = Dense(f)                       dense blocks (05)
   u  = Routed(s) + Shared(f)          MoE blocks (04): the routed experts see the PRE-mixer read s
7  R  = Write(R, u; ffn_connection.writer)
```

Sources: V/model:415-445 (the two reads at block start), 447-685 (forward), 569-575 (mixer write fused with the FFN
read), 653-668 (MoE outputs), 673-685 (FFN write fused with the next block's reads); L/nc:227-254 (same order).

For MoE blocks the FFN write receives `update = routed` and `extra_update = shared` (or the other way round, only
the tensor-parallel case differs; V/model:664-667); the fused kernel adds them in FP32 **before** the write and does
not round the sum to BF16 (V/wr:165-173). Without the fused kernel the sum is BF16 + BF16 (V/model:675-677).

Blocks without FFN (the 8 `M` directly before each `*`) do steps 1, 3, 4 only.

### 4.5 End

After block 39:

```
h = Read(R; wide_residual_readout.read_logit, norm.weight)       BF16 [3072], input of the head (06)
```

(V/model:762-768, 826-831; L/nc:255). Final read weights [C2]: sig(1.273, -2.844, 0.0786) = 0.781, 0.055, 0.520.

## 5. Decode form

Per token, no state. A read is 3 x 3072 BF16 loads, a write 3 x 3072 loads and stores. The reference fuses "write of
sublayer n + up to two reads for sublayer n+1 + RMSNorm + MXFP8 quantisation of the read output" into one kernel per
token (V/wr:115-237). Nibbler can do the same: one kernel per sublayer border, with the 6 constants of the write and
the 3 (or 6) constants of the read(s) folded at load time (llama.cpp does that fold, L/conv:148-156).

## 6. Window form (many rows)

Rows are independent: the residual has no time dimension. A window of W rows is W independent copies of section 5.

## 7. Cost

Per token and sublayer border: 18 KiB read + 18 KiB written for the streams (3 x 3072 BF16), about 112 borders per
token (40 mixer writes, 32 FFN writes, 40 + 28 + 32 + 1 reads, most fused): about 4 MiB per token of activation
traffic, all in L2 for one token. Weights: 3 logits per read or write, negligible.

## 8. Other engines

| Engine | Difference | Effect |
| --- | --- | --- |
| llama.cpp (L/nc:217-225) | write as `streams = M @ streams + w (x) u` with M the 3x3 diagonal retention matrix; read as a 1x3 matrix product with the folded sigmoids; F32 streams | Same math; streams in F32 instead of BF16 (less rounding than the reference) |
| vLLM torch fallback (V/wr:441-484) | write and retention factors rounded to BF16 | Small rounding difference to the CUDA kernel |

## 9. Open questions

1. The reference keeps the streams in BF16 (V/model:798, `residual_in_fp32` false). Whether the training run did the
   same is not stated. FP32 streams (llama.cpp) cost 2x the stream traffic; measure KLD both ways before choosing.
2. `retention.init` 0.999 and `write_init_scale` 0.01 are training inits; no inference code reads them (searched
   V/cfg, V/model, V/wr). Marked as believed-unused.
