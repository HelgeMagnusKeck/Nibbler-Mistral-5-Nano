# tools/nano/ref: CPU reference forward pass of Mistral 5 Nano

A numpy implementation of the text model in `docs/nano/01`..`09`. It is the ground truth for the GPU engine. It is
slow and simple on purpose: one function per sublayer, in the spec's order of operations, with f32 math. Weights are
read from the original checkpoint (`D:\Models\Mistral-5-Nano-95B-A7B-Preview`) by memmap, one tensor (or row chunk)
at a time. BF16 is widened exactly to f32. The routed experts (MXFP4 + E8M0) are dequantised exactly, and only those
the tokens pick. Peak memory stays around 4 GiB. Vision and MTP are left out.

| File | What |
| --- | --- |
| `model.py` | checkpoint reader, numerics helpers, `NanoRef` (state + `forward(ids)`), greedy decoding, CLI |
| `golden.py` | writes a golden dump of one chat prompt plus a greedy continuation (layout below) |

Python: `<basalt>\.venv\Scripts\python.exe -I` (numpy only). Prompts are encoded with
`tools/nano/chat_ref.py` and `tekken_ref.py`.

```
python -I tools\nano\ref\model.py --chat "What is the capital of France?" --gen 12 [-v]
python -I tools\nano\ref\model.py --ids 1,3,14603,4 [--mx8] [--fp8-kv] [--f32-act] [--threads 8]
python -I tools\nano\ref\golden.py [--name capital-fr] [--user "..."] [--effort low] [--gen 40]
```

`forward()` processes a chunk of new tokens one layer at a time. Every linear runs once over all rows of the chunk.
The recurrences are sequential: GDP goes token by token through the direct three-update rule (02 section 4, no
chunked or expanded form), and attention goes row by row over its causal range. The prompt is one chunk, and each
generated token is a chunk of one row. The GDP states, conv histories and KV/indexer caches persist between chunks.

## Numerics (defaults)

- **BF16 rounding at the reference's rounding points** (09 section 2). This covers streams, read factors, read
  mixes, read outputs, every linear's output, GDP conv output, GDP `o`, the gated-norm output, the indexer LayerNorm
  outputs, expert hidden and activation, and the attention output before `wo`. `--f32-act` turns all of them off,
  giving pure f32 activations.
- f32 is kept for the GDP q/k norms, decay, beta and state, the softmax, the router (logits, sigmoid, bias, weights),
  the MoE `routed + shared` sum (not rounded), and the head (FP32 logits).
- BF16 weights are used as shipped. `--mx8` runs the linears that have a `qscale_weight` as MXFP8 x MXFP8. Their
  weights become `e4m3(clamp(w / qscale))` with the checkpoint's scales. Activations are quantised in blocks of 32
  with scale `2^ceil(log2(amax/448))`, the rule of the reference's read kernel (V/wr `_rms_norm_store`). With `--mx8`
  the expert inputs are also MXFP8 (W4A8).
- KV is BF16. `--fp8-kv` emulates the FP8 cache: K and V get one power-of-two scale per 128 values.

## Choices where the spec is uncertain

1. Streams are BF16, as in the reference (01 9.1). llama.cpp keeps them in F32; use `--f32-act` for that direction.
2. The scaled linears run in BF16 (00 8.1) unless `--mx8` is given.
3. The expert activation is `relu(16 tanh(h/16))^2` in f32 with one BF16 rounding, the fused form that 04 9.1
   recommends. The Triton form, which also rounds the clamp, is not used.
4. MoE internals the spec leaves open:
   - Each expert's output `yE` is rounded to BF16.
   - The weighted sum runs in f32 in selection order and is rounded to BF16 before the latent norm.
   - `routed_expert_norm` uses vLLM's generic RMSNorm form, `bf16(bf16(x_hat) * w)` (09 2, marked "inferred" there).
   - All other RMSNorms are reads and use the fused form, with a single rounding.
5. GDP `o` is rounded to BF16 before the gated norm (FLA path; 02 9.3).
6. The FMA of the write is emulated in f64 and then rounded f64 -> f32 -> BF16. This double rounding can differ from
   a true fma by one BF16 ulp in rare cases. Variances are summed in f64; GPU sum orders differ anyway.
7. Ties: router ties go to the lower expert index (04 4.1). Top-2048 ties go to the lower position (03 9.3; it never
   triggers below 2048 tokens).
8. Indexer:
   - It is computed for every token. The score and top-2048 path is implemented; for context <= 2048 it asserts
     that the selection is the full causal range, then attends over everything.
   - q and k are BF16, not FP8 (`fp8_indexer` is not emulated; that only matters beyond 2048 tokens).
   - The sparse path (context > 2048) has never run: the golden prompt is 22 tokens.
9. Softplus is linear above 20 (02 9.1).
10. The golden prompt uses `reasoning_effort: "low"`. Even at low effort the model opens its reply with `[THINK]`
    (logit 34.0, next best 14.8).

## Result (2026-12-18, golden `capital-fr`, 8 OpenBLAS threads, on battery)

The prompt is `<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]What is the capital of
France?[/INST]` (22 ids). The greedy continuation runs 40 tokens and the next token would be `</s>`:

```
[THINK]I need respond to simple question. I'll respond Paris. Could say "The capital of France is Paris." No need
more. Ensure no weird.[/THINK]The capital of France is **Paris**.
```

Prompt logits are plausible at every position (`capital` -> ` of` 19.2, ` France` -> `?` 19.8,
`[/INST]` -> `[THINK]` 34.0). There are no NaNs. All 176 attention rows asserted the full selection.

| Run | Time |
| --- | --- |
| prompt pass, 22 tokens | 100 s (4.6 s per token); MoE blocks 2-5 s each, the expert dequantisation dominates |
| decode | 9-14 s per token, 11.0 s mean |
| whole `golden.py` | about 9.5 minutes |

Same prompt, last position, against the default:
- `--f32-act`: top-1 agrees at 22/22 positions, max |dlogit| 0.25.
- `--mx8 --fp8-kv`: 21/22 (a near tie at position 0 swaps, 11.66 vs 11.60), max |dlogit| 0.73.

A consistency check of the dump passed:
- `write(streams[n-1], sublayer_out[n]) == streams[n]` bit-exact for all 72 sublayers.
- The final read of `streams[71]` equals `final_hidden`.
- Recomputing the head over all 22 rows gives `logits_last` exactly.

## Golden dump layout

`golden.py` writes to `<ref>\nano-golden\<name>\`, outside the repo. All files are raw
little-endian, in C order, with no header. `manifest.json` lists each file with dtype, shape, layout and meaning, and
also records the options, the block list, the MoE layer list and the timing.

| File | dtype, shape | Content |
| --- | --- | --- |
| `ids.json` | | prompt ids, prompt text, messages, effort |
| `embedding.f32` | [T][3072] | embedding rows |
| `streams.f32` | [72][T][3][3072] | the 3 streams after sublayer n's write, n = pattern index (mixer or FFN) |
| `sublayer_out.f32` | [72][T][3072] | what sublayer n wrote: mixer `y` or FFN `u` (MoE: routed + shared, f32) |
| `final_hidden.f32` | [T][3072] | final read (`wide_residual_readout` + `norm`), the head's input |
| `logits_top20_ids.i32`, `logits_top20_vals.f32` | [T][20] | 20 largest logits per position, descending |
| `logits_last.f32` | [262144] | all logits of the last prompt position |
| `router_experts.i32`, `router_weights.f32` | [28][T][10] | chosen experts in selection order and their weights (sum 3.16) |
| `generated.json` | | greedy ids, decoded text, per-step top-5 and seconds |

The reference is not bit-stable across chunkings: the same token fed in a one-row chunk and inside a 22-row prompt
gets slightly different f32 sums, because OpenBLAS uses gemv for one row and gemm for many. Compare against it with
tolerances.

MoE layer i in the router files is block `manifest.moe_layers[i]`, which is the mixer index the MoE tensors are
stored under. All 72 entries of `streams` and `sublayer_out` are filled (40 mixers + 32 FFNs). The streams before
sublayer n are `streams[n-1]`, or the embedding repeated three times for n = 0. A block reads both its mixer input
and its shortcut from the streams before its mixer.
