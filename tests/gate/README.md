# tests/gate - the quality gate (design A7, revised 2026-12-08) and the K8 tests (milestone M7)

## Run

```
pwsh -File tools\gpu.ps1 build\<b>\bin\gate_run.exe <out>\forced --ref tests\gate\ref --force tests\gate\ref --stage <groups>
pwsh -File tools\gpu.ps1 build\<b>\bin\gate_run.exe <out>\free   --ref tests\gate\ref --stage <groups>
<basalt>\.venv\Scripts\python.exe -I tools\gate\compare.py --forced --ref tests\gate\ref --cand <out>\forced [--cumulative]
<basalt>\.venv\Scripts\python.exe -I tools\gate\compare.py --ref tests\gate\ref --cand <out>\free [--null <null dir>] [--cumulative]
```

A change passes when both `compare.py` calls exit 0 (`--cumulative` for all changes together). About 25 s per
`gate_run` (8 s engine start), 30-60 s per `compare.py`.

- `gate_run` opens the engine in score mode (`CoreOptions::score`: one slot, no drafter) and reads every document
  of the text set G (tests/golden/basalt chat, score, copy, agent: prompt ids + Basalt's output ids, 35 documents,
  34,860 positions, 30,112 after removing repeated prompt prefixes). Per position it writes the 256 most likely next
  ids with their log-probabilities, the mass of the other ids, log p of the actual next token, with `--ref` also log
  p of the reference's 256 ids and the mass outside them (`<set>.bin`), and the routed experts of every layer
  (`<set>.experts`, u8 [n][40][8]). `--force <dir>` replays `<dir>/<set>.experts` (`Core::score` with `force`,
  `moe_prompt`'s `MoeLayer::force`; the weights are the row's own router probabilities of the given experts).
  `--null [n]` and `--fakeq parts` are the audit's null candidates and weight emulations (gate_run.cpp header).
- `tests/gate/ref/*.bin` = F, the stage-1 reference (ff6ec62 + M7); `*.experts` = its routed experts (written by
  this branch's gate_run; its `.bin` are byte-identical to the committed ones apart from the meta text).
- `gate_probe identity [--stage s]`: score mode against the decode path (see Audit 1). `gate_probe trace`: the
  decode path's debug pass with routing and streams (`tools/gate/probe.py`), the audit's tool.

### The gate

(1) Forced routing, F's experts replayed: the format's precision.
- positions < 2,048 (where forcing leaves only arithmetic; later the QSA selection is free and flips like routing):
  mean KLD(F || C) 95 % upper bound <= 0.005 (cumulative 0.02), p99 KLD <= 0.05 (0.2)
- top-1 agreement where F is decided (margin >= 1.0 and p >= 0.5) >= 0.999 (0.995)
- delta NLL of the true next token, all positions, 95 % upper bound <= +0.003 (+0.01)

(2) Free routing: the end-to-end quality, bounded only where routing chaos does not reach.
- delta NLL of Basalt's output positions (the model's own text), 95 % upper bound <= +0.01 (+0.02)
- Basalt's safe steps (its margin >= 1.0) that F gets right: C loses <= 0.5 % (1 %)
- mean KLD, top-1, delta NLL of all positions: reported, no bound (`--null`: also as a multiple of a null candidate)

KLD over the partition {F's top-256 ids, rest}. Bootstrap 95 % bounds (2,000 resamples, seed 20261208) over blocks
of 32 positions (forced) or whole documents (free: one document is one trajectory). Repeated prefixes (agent
documents sharing a prompt) are counted once.

## Results (2026-12-08, this branch, stage 2 groups as in M7/m7b)

| Candidate | (1) KLD < 2048 (95 %) | p99 | top-1 decided | delta NLL (95 %) | (2) delta NLL output (95 %) | safe steps lost | gate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| null: one weight + 1 ulp | 0.00018 (0.00022) | 0.0012 | 0.99995 | -0.0011 (-0.0005) | -0.0023 (+0.0007) | 0.17 % | pass |
| head (two-plane int16) | < 1e-5 | 1e-5 | 1.00000 | 0.0000 (+0.00003) | -0.00004 | 0 | pass |
| gdn (K8) | 0.0034 (0.0042) | 0.032 | 0.99953 | -0.0164 (-0.0146) | +0.0013 (+0.0070) | 0.33 % | pass |
| attn (K8) | 0.0035 (0.0044) | 0.029 | 0.99953 | +0.0136 (+0.0158) | -0.0026 (+0.0012) | 0.24 % | FAIL (NLL) |
| hc (E4M3) | 0.0029 (0.0042) | 0.022 | 0.99942 | -0.0024 (-0.0005) | +0.0001 (+0.0076) | 0.29 % | pass |
| gdn+attn+hc+head, cumulative | 0.0088 (0.0113) | 0.072 | 0.99868 | -0.0014 (+0.0015) | +0.0021 (+0.0128) | 0.45 % | pass |
| gdn+hc+head, cumulative | 0.0072 (0.0102) | 0.051 | 0.99921 | -0.0173 (-0.0149) | -0.0071 (-0.0014) | 0.36 % | pass |

attn fails on its own: with routing forced its delta NLL grows with the position, +0.0002 (positions < 64), +0.005
(64-512), +0.015 (512-2,048), +0.019 (2,048-4,096), +0.021 nats per token (> 4,096), on each of chat/11-14 (1,500-12,000 tokens); the
null candidate stays within +-0.003 there. gdn moves the other way (-0.016 .. -0.025 at all lengths, mostly on
tokens F gives p < 0.1), so the cumulative run passes only because gdn's shift hides attn's. Basalt's output
positions (short contexts) show neither. Recommendation: gdn and hc may be switched on (with the head, as now); attn
not before its long-context loss is understood (QSA's K8 q/k/v/o: try them one by one, or k/v in bf16).

## M9 (2026-12-08): attention by parts, the shared expert, per-layer choice

`compare.py` now also prints the delta NLL per position range (first-seen positions) with the mean entropy change
H(C) - H(F) in brackets (no bound). Stage groups `attn_q`, `attn_k`, `attn_v`, `attn_o` (core.h; `attn` = all four),
`shared` (K8 shared expert, src/kern/moe). Forced delta NLL by position: < 64 / 64-512 / 512-2,048 / 2,048-4,096 / > 4,096.

| Candidate (forced, free) | KLD < 2048 (95 %) | delta NLL (95 %) | by position | free: output dNLL (95 %), safe lost | gate |
| --- | --- | --- | --- | --- | --- |
| attn_q (q_proj, 168 MB as int8) | 0.0012 (0.0029) | +0.0005 (+0.0016) | +.0007 -.0022 +.0015 +.0039 -.0000 | +0.0023 (+0.0046), 0.38 % | pass |
| attn_k | 0.0004 (0.0005) | -0.0003 (+0.0008) | -.0001 -.0000 +.0004 +.0011 -.0018 | -0.0021 (+0.0013), 0.12 % | pass |
| attn_v | 0.0009 (0.0012) | +0.0020 (+0.0033) | +.0001 +.0012 +.0013 +.0031 +.0028 | +0.0005 (+0.0059), 0.19 % | FAIL |
| attn_o, all 10 layers | 0.0018 (0.0021) | +0.0112 (+0.0129) | -.0006 +.0042 +.0066 +.0137 +.0196 | +0.0013 (+0.0081), 0.17 % | FAIL |
| attn_o, layers 3, 7 | 0.0004 | -0.0009 (+0.0002) | | | (pass) |
| attn_o, layer 11 / 15 / 19 alone | | +0.0012 / +0.0036 / +0.0036 | | | (FAIL 15, 19) |
| attn_o, layers 11-19 | 0.0011 | +0.0077 (+0.0091) | | | (FAIL) |
| attn_o, layers 3, 7, 23-39 (the default now) | 0.0009 (0.0011) | +0.0015 (+0.0028) | -.0021 +.0018 +.0011 +.0020 +.0016 | -0.0013 (+0.0048), 0.17 % | pass |
| shared, all 40 layers | 0.0016 (0.0033) | +0.0031 (+0.0046) | +.0015 -.0005 +.0056 +.0082 +.0013 | -0.0005 (+0.0056), 0.14 % | FAIL |
| shared, layers 20-39 | 0.0002 | +0.0026 (+0.0030) | | | (FAIL) |
| shared, layers 0-19 (the default now) | 0.0014 (0.0031) | +0.0003 (+0.0018) | +.0015 -.0017 +.0027 +.0047 -.0026 | -0.0013 (+0.0034), 0.19 % | pass |
| gdn+hc+head+attn_q+attn_k+attn_o+shared, cumulative | 0.0074 (0.0099) | -0.0097 (-0.0068) | -.0166 -.0075 -.0040 -.0136 -.0125 | -0.0070 (-0.0004), 0.38 % | pass |

(Rows in brackets: forced run only, NIBBLER_GATE_LAYERS. p99 KLD <= 0.021 and top-1 decided >= 0.9997 in every
single-change row; cumulative p99 0.060, top-1 decided 0.99884.)

What fails in attn, and why. Not q and k: they feed only the attention scores, whose errors the per-head norms and
the softmax absorb (and the selection is the BF16 indexer's). The loss sits on the value path: v (marginal) and o.
o_proj's forced delta NLL grows with the position (+0.004 at 64-512 to +0.020 beyond 4,096) while its KLD and the
entropy stay small (H(C) - H(F) within +-0.0005): C gives the true token a little less probability where F gives it
little, on long prompt text - the in-context recall of earlier tokens, which runs through v and o. It is systematic,
not a lucky rounding: the same int8 precision with other roundings (`--fakeq attn.o.d3/.d7/.d13`, scale times
1.003..1.013) gives +0.011, +0.013, +0.008. It does not follow the typical weight error either: a power-of-two
scale per 32, 64 or 256 values of a row (design A6's group form, emulated: `attn.o.g32/.g64/.g256`) cuts o's KLD
by up to 2.8x but leaves delta NLL at +0.011 / +0.012 / +0.010; 10-bit codes (`attn.o.b10`) give -0.004. For v the
group form helps (`attn.v.g64`: -0.0005 vs +0.0028), but v is only 10 MB as int8, not worth a new kernel format.
The loss is spread over the layers (layers 3 and 7 none, 11 +0.0012, 15 and 19 +0.0036 each, 23-39 together
+0.0020 emulated), so o_proj stays BF16 in layers 11, 15, 19 and is K8 in the seven others; the shared expert of
layers 20-39 (+0.0026) stays BF16. These layer sets were chosen on G itself (a mild selection effect: the margins
are 0.0002 for attn_o and 0.0012 for shared on their 95 % bounds); the cumulative run passes with a wide margin.

## moe_y (2026-12-09): the routed experts' y as 16 bits

Stage group `moe_y` (src/kern/moe README "y as f16"): each routed expert's output y (per row and rank, between the
down product and the rank-order combine) rounded once to f16 instead of kept as f32, in every layer, decode and
prompt paths alike. |y| stays below 159 on the gate's text (f16 holds 65,504). Same columns as M9:

| Candidate (forced, free) | KLD < 2048 (95 %) | delta NLL (95 %) | by position | free: output dNLL (95 %), safe lost | gate |
| --- | --- | --- | --- | --- | --- |
| moe_y as bf16 (forced only) | 0.00026 (0.00041) | -0.0020 (-0.0013) | | | (pass) |
| moe_y as f16 | 0.00012 (0.00013) | -0.0009 (-0.0003) | -.0005 -.0001 -.0004 -.0016 -.0017 | -0.0022 (+0.0023), 0.24 % | pass |
| gdn+hc+head+attn_q+attn_k+attn_o+shared+moe_y, cumulative | 0.0076 (0.0101) | -0.0092 (-0.0063) | -.0166 -.0077 -.0040 -.0104 -.0125 | -0.0049 (+0.0028), 0.36 % | pass |

f16 (11 bits) has half bf16's KLD, so the group stores f16. p99 KLD 0.0014 and top-1 decided 1.00000 (f16 alone);
cumulative p99 0.061, top-1 decided 0.99884. `gate_probe identity` with all eight groups: PASS. moe_y is in
`kStageServe` since.

## M-A (2026-12-09): the routed experts' activation form (design A8)

The measurement code (`NIBBLER_GATE_AFAKE`, the forms below, the k4x2 prototype kernel) is not on master: it lives
on branch pr-moe8 (commit 12aaa64). Emulated there in score mode with `NIBBLER_GATE_AFAKE=<form>[.x|.h]` (engine, prompt path only: `MoeLayer::afake`,
src/kern/moe): before the routed products, x (per row, 2,048 values) and h (per row and rank, 512 values) are
quantised and dequantised to f16 (the f16 rounding of the dequantised value is 2^-11 relative, far below the forms'
own error); `.x` / `.h` round only one of them. Forms: `a4c` the checkpoint's W4A4 quantiser (spec 04 4.4: unit s =
input_scale, E4M3 block scale per 16, E2M1 codes; blocks above the calibrated amax saturate); `a4d` the same with
s = amax of the row / 2688 (dynamic, no saturation); `a8` E4M3 values with a power-of-two scale per 32 (MXFP8, what
mxf8f6f4 can scale; spec 10 2.5); `a4x2` two NVFP4 terms, the second the same quantiser on the first's error, unit
as a4d; `a4x2c` the same with the calibrated unit of a4c (block-local: no row maximum needed, so h can be quantised
in the gate+up epilogue); `k4x2` = a4x2c on the mxf4nvf4 prototype kernel (src/kern/moe README "A4 prototype").

Every candidate against the serving set S = gdn,hc,head,attn_q,attn_k,attn_o,shared,moe_y (S run with `--ref
tests\gate\ref`, the candidate with `--ref <S dir>`; forced runs replay F's experts). Columns as M9; "output dNLL"
of the forced run with its 90 % interval; free: the output positions' delta NLL (95 % bound) and safe steps lost.

| Form | KLD < 2048 (95 %) | p99 | top-1 decided | delta NLL (95 %) | output dNLL, forced [90 %] | free: output dNLL (95 %), safe lost | gate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| a4c (calibrated A4) | 0.0591 (0.0656) | 0.81 | 0.99012 | -0.0450 (-0.0390) | +0.0046 [-0.0022, +0.0118] | +0.0132 (+0.0308), 1.26 % | FAIL |
| a4d (dynamic A4) | 0.0560 (0.0621) | 0.81 | 0.99043 | -0.0315 (-0.0261) | +0.0054 [-0.0011, +0.0117] | | FAIL |
| a8 (MXFP8 E4M3) | 0.0079 (0.0100) | 0.079 | 0.99884 | -0.0046 (-0.0019) | +0.0031 [+0.0000, +0.0064] | -0.0047 (+0.0006), 0.36 % | FAIL (KLD, p99, top-1) |
| a4x2 (dynamic unit) | 0.00071 (0.00081) | 0.0088 | 0.99979 | -0.0017 (-0.0004) | -0.0004 [-0.0010, +0.0004] | -0.0065 (-0.0004), 0.52 % | FAIL (safe steps, by 1 step) |
| a4x2c (calibrated unit) | 0.00076 (0.00085) | 0.0099 | 0.99979 | -0.0018 (-0.0008) | -0.0005 [-0.0012, +0.0002] | +0.0041 (+0.0091), 0.26 % | pass |
| k4x2 (a4x2c, mxf4nvf4 kernel) | 0.00068 (0.00078) | 0.0088 | 0.99979 | -0.0001 (+0.0013) | +0.0004 [-0.0004, +0.0012] | +0.0023 (+0.0068), 0.21 % | pass |

a4c by input (forced, KLD over all positions, delta NLL with its 95 % bound): x only 0.040, -0.0107 (-0.0059); h only
0.031, -0.0179 (-0.0138). Free routing, delta NLL of all positions (no bound; +-0.02 between equivalent candidates,
Audit 4): a4c -0.0007 [-0.0069, +0.0093], a8 +0.0115, a4x2 +0.0062, a4x2c +0.0032, k4x2 +0.0164 [+0.0088, +0.0290].

What it says. One NVFP4 term (a4c, a4d) moves the output as much as Basalt's whole pack moves from BF16 (KLD 0.06
against S; S04 Q1: Basalt 0.072 -> 0.107 with A4): it fails every bound of the gate, flips 1 % of the decided
positions and loses 1.26 % of Basalt's safe steps with free routing. Its delta NLL is below 0 only with F's experts
forced (-0.045, all on prompt text); with its own routing it is -0.0007 overall and +0.013 on the output positions.
So A8's literal rule (a) holds for a4c, but the gate (A6/A7: every stage-2 group passes it) does not: a4c is out.
The 8-bit form (a8) is 10x worse than two FP4 terms and has no fast hardware form for these weights (mxf8f6f4 scales
per 32 as powers of two, the weights per 16 as E4M3: one mma per 16-value block with the other half zero, which is
f16's rate, plus an f32 rescale per block; lab/mma): out. Two FP4 terms (a4x2c) pass the gate like a weight format
(KLD 0.0008, 7x below the bound) and keep the checkpoint's unit and block grid, but cost two mxf4nvf4 per K step:
the prototype kernel makes the routed stage only 1.17-1.22x faster (src/kern/moe README "A4 prototype"), below A8's
1.3x. Decision (A8): A16 stays; no stage-2 group was added.

## kv8 (2026-12-09): int8 KV pages (A19 stage 2)

Stage group `kv8` (src/kern/qsa README "kv8"): the K and V cells of the 10 attention layers stored as int8 codes
times a power-of-two scale per 64 values (11,680 instead of 21,760 B per token); the decode to bf16 is exact, so the
real pages give the same bits as the emulation `NIBBLER_KV8_EMU=<group>` (prep rounds K and V to the int8 grid but
stores bf16; used for the group-size rows, forced only). Against S as in M-A (S with `--ref tests\gate\ref`, the
candidate with `--ref <S dir>`); the cumulative row against F.

| Candidate | KLD < 2048 (95 %) | p99 | top-1 decided | delta NLL (95 %) | by position | free: output dNLL (95 %), safe lost | gate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| emulation, scale per 32 | 0.00035 (0.00051) | 0.0026 | | -0.0008 (+0.0002) | | | (pass) |
| kv8 (scale per 64) | 0.00037 (0.00053) | 0.0034 | 0.99974 | -0.0007 (+0.0004) | +.0001 -.0002 -.0005 -.0016 -.0008 | -0.0044 (-0.0014), 0.41 % | pass |
| emulation, scale per 256 | 0.00042 (0.00048) | 0.0044 | 0.99995 | +0.0006 (+0.0015) | grows with position | | (pass) |
| S + kv8, cumulative | 0.0075 (0.0099) | 0.062 | 0.99884 | -0.0099 (-0.0070) | | -0.0093 (-0.0007), 0.50 % (bound 1 %) | pass |

The real kv8 run and the emulation with 64 give identical score and expert files. 32 is no better than 64 within
the noise; 256 has a positive delta NLL that grows with position, so the group stays at 64 (four exponents per
256-value cell). kv8 passes with free routing at 0.41 % safe steps lost (17 of 4,197; bound 0.5 %). `gate_probe
identity --stage S,kv8`: PASS. kv8 is NOT in `kStageServe` (decision pending).

## W8A8 / W4A8 emulation (2026-12-09): what 8-bit activations cost

Budgeted loss for prompt-reading speed (the DGX Spark engines pay +0.004 .. +0.012 nats of prompt NLL against
lossless). Emulated in score mode, prompt path only (commit e1e965a; gate_run.cpp header). The emulation switches
NIBBLER_GATE_DFAKE / NIBBLER_GATE_EFAKE live on branch pr-q8emu (e1e965a .. ed30a80), not on master: master has the
results below and compare.py's --docs filter only.
- `NIBBLER_GATE_DFAKE` rounds the input rows of every K8 product (GDN in_proj and out_proj, attention q, k, o in the
  K8 layers, the K8 shared expert's x and h). D1 `i8row`: int8, one scale amax / 127 per row, RN; exact (the codes go
  into the product, its outputs are multiplied by the row scale). D2 `i8g32` / `i8g64`: int8 with a power-of-two
  scale per 32 / 64 values (the smallest 2^e >= amax / 127, so the values stay exact in bf16; an f32 scale per group
  can only be a little better). D3 `mx8`: MXFP8 (E4M3 with a power-of-two scale per 32, M-A's a8 rule).
- `NIBBLER_GATE_EFAKE` for the routed experts, parts `wgu`, `wdn`: the NVFP4 weights as their MXFP8 transcode (UE8M0
  per 32 = the exponent of the larger of the two E4M3 block scales, r = E4M3(s16 / 2^e), weight = 2^e E4M3(c r); in
  tile_core's weight decode, `wfake_mx`), `x`, `h`: the inputs as MXFP8. E1 = all four, E2 = `wgu+x` (down keeps
  NVFP4 x f16 h). `x+h` alone reproduces M-A's a8 row (0.0079, -0.0046, free -0.0047 (+0.0006)), which checks the port.

Every row against S (S with `--ref tests\gate\ref`, the candidate with `--ref <S dir>`, forced runs replay F's
experts); the last three rows also against F with cumulative bounds. Forced output dNLL = delta NLL of Basalt's output
positions with F's experts forced, with its 90 % interval, then by group: prose and other languages (chat/01, 02, 07,
09), chat and document Q&A (chat/06, 08, 10-14), code (chat/03-05, agent). Free: output dNLL (95 % bound), the
groups' points, safe steps lost. S itself against F: forced output -0.0013, groups -0.0051 / -0.0038 / +0.0035;
free -0.0049 (+0.0028).

| Candidate | KLD < 2048 (95 %) | p99 | top-1 decided | delta NLL (95 %) | forced output dNLL [90 %] | forced by group | free: output dNLL (95 %) | free by group | safe lost | gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D1 int8 per row | 0.0054 (0.0060) | 0.055 | 0.99879 | +0.0003 (+0.0027) | +0.0013 [-0.0003, +0.0029] | +.0024 -.0003 +.0027 | -0.0008 (+0.0083) | -.023 -.003 +.020 | 0.38 % | FAIL (KLD, p99, top-1) |
| D2 int8, 2^e per 32 | 0.0016 (0.0020) | 0.016 | 0.99926 | -0.0023 (-0.0007) | +0.0001 [-0.0009, +0.0011] | +.0011 +.0003 +.0031 | -0.0031 (+0.0022) | -.026 -.009 +.007 | 0.21 % | pass |
| D2 int8, 2^e per 64 | 0.0035 (0.0053) | 0.021 | 0.99942 | -0.0022 (-0.0002) | -0.0004 [-0.0016, +0.0008] | +.0009 +.0013 +.0016 | +0.0019 (+0.0078) | -.015 -.003 +.008 | 0.38 % | FAIL (KLD) |
| D3 MXFP8 | 0.0113 (0.0140) | 0.109 | 0.99769 | -0.0096 (-0.0061) | +0.0015 [-0.0008, +0.0038] | +.0078 +.0002 -.0020 | +0.0037 (+0.0083) | -.003 +.003 -.005 | 0.21 % | FAIL (KLD, p99, top-1) |
| E weights only (wgu+wdn) | 0.0040 (0.0049) | 0.042 | 0.99921 | -0.0062 (-0.0043) | -0.0029 [-0.0049, -0.0008] | -.0024 -.0027 -.0030 | +0.0028 (+0.0093) | -.024 -.005 -.007 | 0.43 % | pass |
| E inputs only (x+h, = M-A a8) | 0.0079 (0.0100) | 0.079 | 0.99884 | -0.0046 (-0.0019) | +0.0031 [+0.0000, +0.0064] | +.0073 +.0028 +.0138 | -0.0047 (+0.0006) | -.023 -.001 +.008 | 0.36 % | FAIL (KLD, p99, top-1) |
| E1 W4A8 gate+up and down | 0.0138 (0.0173) | 0.128 | 0.99837 | -0.0076 (-0.0048) | -0.0010 [-0.0041, +0.0022] | +.0001 +.0024 -.0022 | +0.0124 (+0.0240) | +.030 -.004 -.008 | 0.41 % | FAIL (KLD, p99, top-1, free dNLL) |
| E2 W4A8 gate+up only | 0.0083 (0.0110) | 0.077 | 0.99837 | -0.0092 (-0.0065) | -0.0024 [-0.0050, +0.0001] | +.0034 +.0021 -.0025 | -0.0055 (-0.0016) | -.028 -.006 +.003 | 0.38 % | FAIL (KLD, p99, top-1) |
| D2 + E2 | 0.0087 (0.0110) | 0.089 | 0.99863 | -0.0050 (-0.0022) | -0.0013 [-0.0037, +0.0012] | +.0007 -.0014 +.0081 | +0.0088 (+0.0200) | +.017 -.006 -.004 | 0.52 % | (vs S: FAIL) |
| D2 + E2 + kv8 | 0.0082 (0.0097) | 0.093 | 0.99879 | -0.0094 (-0.0072) | -0.0016 [-0.0045, +0.0013] | -.0019 +.0008 +.0037 | -0.0029 (+0.0016) | -.007 -.008 -.004 | 0.43 % | (vs S: FAIL) |
| D1 + E2 | 0.0117 (0.0135) | 0.123 | 0.99806 | -0.0074 (-0.0042) | +0.0003 [-0.0026, +0.0032] | +.0018 +.0019 +.0013 | +0.0044 (+0.0117) | +.016 +.005 -.011 | 0.69 % | (vs S: FAIL) |
| S + D2 + E2, cumulative vs F (a) | 0.0120 (0.0143) (a) | 0.120 | 0.99810 | -0.0142 (-0.0106) | -0.0026 [-0.0061, +0.0012] | | +0.0039 (+0.0152) | | 0.67 % | pass |
| S + D2 + E2 + kv8, cumulative vs F (a) | 0.0116 (0.0133) (a) | 0.128 | 0.99810 | -0.0185 (-0.0151) | -0.0029 [-0.0071, +0.0012] | | -0.0078 (+0.0014) | | 0.60 % | pass |
| S + D1 + E2, cumulative vs F (a) | 0.0152 (0.0171) (a) | 0.172 | 0.99742 | -0.0166 (-0.0126) | -0.0010 [-0.0046, +0.0030] | | -0.0005 (+0.0040) | | 0.79 % | pass |

(a) Corrected 2026-12-09 (branch pr-w4def): the "cumulative vs F" rows were scored against F with candidates run
with S's gathered ids (`gate_run --ref <S dir>`): their KLD (and p99) is over S's top 256, not F's, and too low.
Top-1, delta NLL and the free columns do not depend on the gather. The emulation's S + D2 + E2 + H4 run with F's ids:
KLD 0.0149 (0.0176) (second table). The real serving set (kernels, not the emulation; int29, forced, F's ids):
0.0170 (0.0207). compare.py now refuses a candidate whose gathered ids are not the reference's (`--foreign-ids`
reports it with a warning).

What it says.
- The free-run output dNLL cannot hold a +0.005 budget by itself: its 95 % bound moves by about +-0.01 between
  equivalent candidates (S against F +0.0028; the weight transcode alone, which passes the gate, +0.0093; D2 + E2
  +0.0200 but D2 + E2 + kv8, a near-lossless group more, +0.0016), and the groups (4-14 documents) by +-0.03. The
  forced output dNLL is the measure that separates the forms; the free numbers are reported.
- Dense: D2 (int8, power-of-two scale per 32) is the only dense form that passes the gate (KLD 0.0016, 3x below the
  bound; forced output +0.0001, prose +0.0011). D1 (one scale per row) has 3.4x its KLD and fails KLD, p99 and top-1
  narrowly; its forced output dNLL is +0.0013 (prose +0.0024), inside the budget but with no margin left for the
  experts. 64 values per scale is halfway (0.0035). MXFP8 (D3) is 7x worse than D2 and costs prose +0.0078: out.
- Experts: the weight transcode alone is cheap (KLD 0.0040, passes; dNLL negative). The cost is the MXFP8
  activations (0.0079), mostly h: E1 (both inputs) 0.0138, E2 (x only, h stays f16) 0.0083. E1's free output dNLL
  +0.0124 (+0.024), prose +0.030, is over the budget; its forced output (-0.0010) is not, so this may be chaos, but
  E1 has the largest KLD and p99 of all single forms. E2 is inside the budget on every measure.
- Together: D2 + E2 against S: forced output -0.0013 [-0.0037, +0.0012], with kv8 -0.0016; against F the cumulative
  gate passes (KLD 0.012 of 0.02 against S's ids, too low: note (a); safe steps lost 0.67 % of 1 %). D1 + E2
  also passes cumulatively but uses most of the bounds (p99 0.172 of 0.2, safe lost 0.79 %).

Recommendation: build D2 (int8 activations with a power-of-two scale per 32 values: one int8 mma k32 per scale,
the scale applied to the int32 partial in f32) and E2 (W4A8 for the routed gate+up only; down stays NVFP4 x f16 h).
D1 is the fallback if the per-32 rescale costs too much speed (inside the budget on forced output dNLL, fails the
single-change KLD bound). Not E1 (h as MXFP8) and not D3 (MXFP8 dense).

### h forms for the down product (2026-12-09, follow-up)

E2 keeps only +2-3 % end to end, E1 +8-10 %: the speed is in the down product. Cheaper-in-quality forms of its input
h, with x and gate+up as in E2 (`NIBBLER_GATE_EFAKE=wgu+x+...`, new parts `he4`, `hi8`, `wdn8`):
H1 h as E4M3 with an f32 scale amax / 448 per 32 values, down weights MXFP8-transcoded (`wgu+x+wdn+he4`); H2 h as
int8 with a power-of-two scale per 32 (as D2), down weights exact NVFP4 (`wgu+x+hi8`); H3 h as MXFP8 (E1's h), down
weights exact (`wgu+x+h`); H4 h as in H2 and the down weights as int8 with a power-of-two scale per 32 values
(code = RN(e2m1 s16 / 2^e), 2^e the smallest power of two >= the 32 weights' amax / 127; tile_core `wfake_i8`):
what an s8 x s8 m16n8k32 down kernel runs (`wgu+x+hi8+wdn8`). Same columns as above, against S; E2 and E1 repeated.

| Candidate | KLD < 2048 (95 %) | p99 | top-1 decided | delta NLL (95 %) | forced output dNLL [90 %] | forced by group | free: output dNLL (95 %) | free by group | safe lost | gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E2 (h f16, down NVFP4) | 0.0083 (0.0110) | 0.077 | 0.99837 | -0.0092 (-0.0065) | -0.0024 [-0.0050, +0.0001] | +.0034 +.0021 -.0025 | -0.0055 (-0.0016) | -.028 -.006 +.003 | 0.38 % | FAIL (KLD, p99, top-1) |
| H1 h E4M3 f32 scale, down MXFP8 | 0.0098 (0.0123) | 0.103 | 0.99842 | -0.0108 (-0.0080) | -0.0022 [-0.0048, +0.0004] | +.0068 -.0004 -.0039 | -0.0017 (+0.0028) | -.018 -.007 +.011 | 0.45 % | FAIL (KLD, p99, top-1) |
| H2 h int8 2^e/32, down NVFP4 | 0.0080 (0.0104) | 0.084 | 0.99869 | -0.0076 (-0.0052) | -0.0020 [-0.0050, +0.0011] | +.0018 +.0008 -.0034 | -0.0011 (+0.0043) | -.002 -.008 +.020 | 0.43 % | FAIL (KLD, p99, top-1) |
| H3 h MXFP8, down NVFP4 | 0.0105 (0.0131) | 0.108 | 0.99884 | -0.0077 (-0.0048) | +0.0001 [-0.0037, +0.0039] | +.0058 +.0022 +.0080 | +0.0012 (+0.0067) | -.009 -.001 -.007 | 0.38 % | FAIL (KLD, p99, top-1) |
| H4 h int8 2^e/32, down int8 2^e/32 | 0.0085 (0.0111) | 0.091 | 0.99853 | -0.0115 (-0.0087) | +0.0001 [-0.0025, +0.0031] | +.0023 +.0018 -.0035 | +0.0027 (+0.0128) | -.011 -.005 +.003 | 0.38 % | FAIL (KLD, p99, top-1; free dNLL) |
| E1 (h MXFP8, down MXFP8) | 0.0138 (0.0173) | 0.128 | 0.99837 | -0.0076 (-0.0048) | -0.0010 [-0.0041, +0.0022] | +.0001 +.0024 -.0022 | +0.0124 (+0.0240) | +.030 -.004 -.008 | 0.41 % | FAIL |
| D2 + E2 + H4 | 0.0090 (0.0111) | 0.100 | 0.99863 | -0.0054 (-0.0027) | +0.0002 [-0.0030, +0.0032] | +.0055 +.0029 +.0023 | +0.0052 (+0.0106) | -.007 -.008 -.004 | 0.50 % | (vs S: FAIL) |
| D2 + E2 + H4 + kv8 | 0.0107 (0.0134) | 0.100 | 0.99837 | -0.0043 (-0.0015) | -0.0011 [-0.0045, +0.0025] | -.0004 +.0019 -.0023 | +0.0076 (+0.0171) | -.010 -.007 -.013 | 0.38 % | (vs S: FAIL) |
| S + D2 + E2 + H4, cumulative vs F | 0.0149 (0.0176) (b) | 0.137 (a) | 0.99763 | -0.0145 (-0.0108) | -0.0011 [-0.0053, +0.0029] | +.0003 -.0010 +.0058 | +0.0003 (+0.0062) | -.005 -.015 +.011 | 0.48 % | pass |
| S + D2 + E2 + H4 + kv8, cumulative vs F (a) | 0.0135 (0.0163) (a) | 0.131 | 0.99774 | -0.0134 (-0.0100) | -0.0023 [-0.0063, +0.0021] | -.0055 -.0020 +.0013 | +0.0027 (+0.0128) | -.009 -.013 +.002 | 0.45 % | pass |

(a) Measured against S's ids, too low (see the note under the first table). (b) Corrected with F's ids (the row
first said 0.0125 (0.0148), against S's ids; its p99 is still that run's). The real serving set (int29, kernels):
0.0170 (0.0207).

What it says.
- The precision of h decides, not the down weights' format: int8 with a power-of-two scale per 32 (7 bits) costs
  nothing measurable over E2 (H2 0.0080 vs 0.0083), E4M3 (4 bits) does, with an f32 scale (H1 0.0098) or a
  power-of-two one (H3 0.0105; prose +0.0058, code +0.0080 with its 90 % interval above 0). The int8 transcode of
  the down weights adds 0.0005 (H4 vs H2): RN to 7 bits per 32 values rounds only the blocks whose scale is far below
  the larger one's.
- H4, the s8 x s8 down form, is the best form a fast kernel can run: forced output dNLL +0.0001 [-0.0025, +0.0031]
  (prose +0.0023), +0.0025 over E2. Its free bound (+0.0128) is over the budget, H2's (+0.0043) is not: the two
  differ by 0.0005 in KLD, so this is the free run's chaos (+-0.01, see above), not the format.
- The whole stack D2 + E2 + H4 against S: forced output dNLL +0.0002 [-0.0030, +0.0032] (prose +0.0055, chat and
  documents +0.0029, code +0.0023), inside the +0.005 budget; the free output dNLL +0.0052 (+0.0106), with kv8
  +0.0076 (+0.0171), is not provably inside it. Against F the cumulative gate passes with and without kv8 (KLD
  0.0125 / 0.0135 of 0.02, safe steps lost 0.48 % / 0.45 % of 1 %; the KLD measured against S's ids, too low: with
  F's ids 0.0149 (0.0176) without kv8, and the real serving set 0.0170 (0.0207), note (a) above).

Recommendation: H4 for the down product (h as int8 with a power-of-two scale per 32, quantised in the gate+up
epilogue; down weights transcoded once at load to int8 with a power-of-two scale per 32; s8 x s8 m16n8k32), with D2
and E2. It fits the budget on the forced measure; a free-run check of the user's own budget needs more documents than
G has (the free bound's noise is twice the budget).

## D3 again (2026-12-16): MXFP8 dense prompt products, in the prompt form

Question: may the K8 chunk products (item D3 of docs/research/basalt-0.8-hc-dense.md) run on block-scaled MXFP8 mma -
E4M3 activations and E4M3 weights, each with a power-of-two scale per 32 values along K - instead of D2's int8? The
2026-12-09 emulation above (activations only, decode form, against S) said no (KLD 7x D2's); this one measures the
whole form in the K8 prompt form, against F, next to S, as docs/research/basalt-0.8-plan.md judges step-2 changes.

Emulation (engine `NIBBLER_GATE_DFAKE`, score mode with `NIBBLER_SCORE_FORM=prompt` only; src/kern/prod mx8.h):
`[mx8|i8g32|cp][w|bf]`. The first part rounds the input rows of the products into a scratch (mx8: E4M3 RN of v / p,
p the smallest 2^e >= amax / 448 per 32 values, so nothing saturates; i8g32: D2's values; cp: a plain copy, a check),
which then run on bf16 tensor cores. Without a second part every K8 chunk product does so on its K8 weights (GDN
in/out_proj, q, k, o_proj: 87 matrices). `w`: the 57 matrices whose K8 copy exists only for prompt chunks (GDN
in_proj, q, k, o_proj of seven layers; the ones D3 could replace in place) stay BF16 at load with their MXFP8 values
(E4M3 per 32 along K, the same scale rule) and run on the BF16 tiles; `bf`: those stay BF16 unchanged. With `w` / `bf`
only those 57 get the rounded rows; GDN out_proj (K8 in decode too, so not D3's) keeps its real D2 kernels.
`lab/mx8 mx8_fakecheck` checks both product paths on emulated rows against the host (rel. rms <= 2.6e-7: PASS).

Forced routing, cumulative bounds, against F (tests\gate\ref), serving stage set
(`--stage gdn,hc,head,attn_q,attn_k,attn_o,shared,moe_y,dense_a8,moe_a8,dense_w4`), prompt_r16 / gdnc / kv8 off:

| Candidate | KLD < 2048 (95 %) | p99 | top-1 decided | delta NLL (95 %) |
| --- | --- | --- | --- | --- |
| S, D2 kernels (= the plan's S row) | 0.0185 (0.0221) | 0.182 | 0.99721 | -0.0230 (-0.0191) |
| i8g32: D2 values, emulation path, K8 weights (control) | 0.0170 (0.0201) | 0.175 | 0.99763 | -0.0250 (-0.0213) |
| i8g32bf: D2 values on the BF16 weights | 0.0162 (0.0192) | 0.168 | 0.99768 | -0.0214 (-0.0174) |
| w: MXFP8 weights, bf16 rows | 0.0200 (0.0237) | 0.184 | 0.99668 | -0.0262 (-0.0219) |
| mx8: MXFP8 rows, K8 weights (all 87) | 0.0244 (0.0275) | **0.270** | 0.99573 | -0.0254 (-0.0208) |
| **mx8w: D3 (MXFP8 rows and weights, 57)** | **0.0249 (0.0289)** | **0.254** | 0.99526 | -0.0262 (-0.0213) |

Free routing (mx8w against S): output dNLL +0.0048 (95 % +0.0156) against -0.0064 (+0.0045); safe steps lost 0.40 %
against 0.43 %; both pass their free bounds (the free output dNLL moves about +-0.01 between equivalent candidates).

What it says: D3 fails. Its KLD bound is 31 % above S's (0.0289 against 0.0221) and its p99 KLD (0.254) breaks the
cumulative bound of 0.2 that S keeps (0.182). Both halves cost: the E4M3 rows alone (mx8) +0.007 KLD over the
control and p99 0.27, the E4M3 weights alone (w) +0.003 over S. The rows are the form's own: mxf8f6f4 takes no int8
operand and no finer scale than 32 values, so no weight variant can bring it back. Not built further (no lab kernel,
no option).
- Fixed on the way: with `w` / `bf` the late dense_w4 pass ("more coverage") turned the BF16 o_proj into NVFP4 again
  (it converts every attention matrix still BF16 without K8), so its product read rows in the wrong 16-bit format
  (KLD 0.1-0.4); those matrices are now skipped there.

## Audit (2026-12-08)

1. Score mode is sound. `gate_probe identity` (stage 1 and stage 2 gdn, attn, hc, head): every row of 5 documents
   (8,111 positions, one of 6,118 tokens: two chunks and the QSA selection) equals the decode path's row (windows of
   32 rows; 64 positions also by single steps) bit for bit: same top-256 ids and order, top_lp = f32(z - L) for one
   L with |L - lse(f64)| <= 4e-6, same next_lp and rest. Scoring again after other documents, with the run's own
   experts forced, gives the same bits (fresh state per document; forcing is exact). Fixed: with the stage-2 head
   score mode fed bf16 rows to head2 (decode feeds f32), so every row differed (|delta lse| <= 0.011). The KLD
   formula in compare.py is right; the old bootstrap over documents counted shared agent prompts three times.
2. The null candidate (`NIBBLER_GATE_NULL=1`) flips the last bit of layer 0's GDN in_proj_a [0][0] (head 0's decay
   input) before capture and turns stage 2 off; nothing else changes. It is an unusually sensitive weight: two
   random GDN in_proj weights (`--null 2/3`) give free mean KLD 0.0035 / 0.00035 against its 0.104.
3. The old gate's numbers were routing chaos. Free routing: null 1 changes 5-32 of 320 routed experts at 85-98 %
   of positions (decode traces), the streams after layer 40 move 6-26 % (rel. L2), KLD rises over the first ~64
   positions and saturates; every non-bit-exact candidate lands at mean KLD 0.10-0.15, top-1 0.88-0.91. Forcing F's
   experts cuts null 1 from 0.104 to 0.0007 (0.00018 before position 2,048). The rest grows past 2,048 (null 0.0007
   at 2,048-4,096, 0.0016 beyond): the QSA selection, which forcing leaves free.
4. 86 % of G is prompt text, 3-7 nats per token (the model was trained with prompts masked); delta NLL there is
   carried by tokens F gives p < 0.1. With free routing it is +-0.02 between equivalent candidates, so it is
   reported, not bounded; with forced routing its sign is stable per document and it is bounded.
5. Against Basalt (independent FP4 implementation, its top-20 on 4,813 output steps), KL(Basalt || X): stage 1
   0.0280, null 0.0269, gdn 0.0300, attn 0.0269, hc 0.0300, head 0.0280; top-1 = Basalt's 0.955-0.960 for all: the
   stage-1/Basalt difference is ten times any group's forced KLD, so Basalt cannot judge them.
6. Weight-only emulation (`--fakeq`, stage-1 kernels with int8-row weights, forced decode traces, 1,919 positions):
   gdn a/b KLD 0.0004, gdn qkvz+out 0.0032, so K8 gdn's error is the int8 weights of qkvz/out, not a/b.
7. Not done: forcing the QSA selection (needs src/kern attention changes) would let the KLD bound cover all
   positions; golden greedy agreement and copy prefixes were tried and dropped (first-token near-ties decide them).

## k8_tests

`k8_tests [check|speed|sweep]` - see src/kern/prod/README.md, section K8.
