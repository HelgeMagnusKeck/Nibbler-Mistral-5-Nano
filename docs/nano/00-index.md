# Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview): model specification for a Nibbler port

Written 2026-12-18 from the checkpoint headers, `params.json`, Mistral's vLLM fork and llama.cpp's `nemochonk`
port; nothing run, no weights loaded except a few norms, logits and scales. Same style as Nibbler's `docs/spec/`: one
file per part, formulas, tensor names and shapes, order of operations, numerics, a citation for every formula,
uncertainties marked.

| File | Part |
| --- | --- |
| `00-index.md` | this file: sources, config, layer list, one token, state, bytes, differences, uncertainties |
| `01-residual.md` | three-stream wide residual: reads, writes, block order, final read |
| `02-gdp.md` | GDP linear attention (32 sublayers): gated delta rule with 3 Householder updates per token |
| `03-attention.md` | DSA sparse MQA (8 sublayers): indexer, top-2048, attention, KV formats |
| `04-moe.md` | latent MoE with shortcut (28 sublayers): router, MXFP4 experts in a 768-wide latent, shared expert |
| `05-dense-ffn.md` | dense clamped squared-ReLU FFN (4 sublayers) |
| `06-embed-head.md` | embedding, final read, FP32 output head, special tokens |
| `07-mtp.md` | built-in MTP draft head (depth 3) |
| `08-weights.md` | files, families, MXFP4 layout, MXFP8 qscales, NVFP4 repack, memory plan |
| `09-numerics.md` | rounding points, traps, precision plan, how to check a port |
| `10-tokenizer.md`, `11-chat.md` | tokenizer and chat format: written by the separate tokenizer task, not by this spec |
| `tensors-nano.tsv` | every tensor: name, dtype, shape, file, offset, bytes (60,861) |
| `tensors-nano.patterns.txt` | one line per kind of tensor with count and MiB |

## 0. Sources and citation keys

Everything downloaded is under `<ref>\web\mistral5\` (read as text, never run).

| Key | Source |
| --- | --- |
| P | `D:\Models\Mistral-5-Nano-95B-A7B-Preview\params.json` |
| README | the model card, same folder, `README.md` (line numbers) |
| H | the safetensors headers, listed in `tensors-nano.tsv` |
| [C1] | my check: RMSNorm weight statistics (means, ranges) of a few layers |
| [C2] | my check: the 3-element read / write / retention logits of layers 0, 5, 70 and the final read |
| [C3] | my check: `A_log` (-4.47..7.84) and `dt_bias` (-10.2..3.8) ranges |
| [C4] | my check: `router_biases` (-0.18..0.049, mean about 0), `routed_expert_norm`, indexer norm weights |
| [C5] | my check: `qscale_weight` values (powers of two), amax/scale per block, share of BF16 values on the E4M3 grid |
| [C6] | my check: MXFP4 `weight_scale` bytes of expert 0 |
| V/... | Mistral's vLLM fork, GitHub `mistral/Mistral5-NemoChonk-Preview` tree `16916ca8`, files under `vllm\`: V/model `ml5_model.py`, V/wr `ml5_wide_residual.py`, V/gdp `ml5_gdp.py`, V/prep `ml5_gdp_decode_prep.py`, V/decay `ml5_gdp_log_decay.py`, V/fla-rec `fused_recurrent.py`, V/fla-chunk `chunk.py`, V/ln `layernorm.py`, V/mqa `ml5_sparse_mqa.py`, V/mqa-fp8 `ml5_sparse_mqa_fp8_cache.py`, V/mqa-tri `ml5_sparse_mqa_triton.py`, V/idx `ml5_indexer.py`, V/dg `deep_gemm_utils.py`, V/moe `ml5_moe.py`, V/mlp `ml5_mlp.py`, V/mtp `ml5_mtp.py`, V/cfg `vllm_transformers_utils_configs_mistral.py`, V/pat `vllm_models_mistral_common_layer_pattern.py`, V/fp8s `ml5_fp8_scales.py`, V/mx4 `ml5_mxfp4_routed_experts.py`, V/logits `logits_processor.py`, V/test-gdp `test_gdp_kernels.py` |
| L/... | llama.cpp, files under `llamacpp\`: L/nc `nemochonk.cpp` (PR 35028, merged 2026-12-17), L/conv `nemochonk.py` (converter), L/base `base.py`, "graph patch" = PR 35028's `llama-graph.cpp`; PR 35025 (open) = recurrent replay by update count |
| sojufx | `D:\Models\Mistral-5-Nano-95B-A7B-Preview-NVFP4-sojufx\README.md` and `verification.json` (third-party NVFP4 repack) |

vLLM selects `MistralLarge5ForCausalLM` (model type `mistral_large5`) when params has `hybrid_layer_pattern` and
`gdp`; llama.cpp calls the architecture `nemochonk`.

## 1. What the model is

95.2 B parameters, about 6.7 B active per token (README). A 72-sublayer hybrid: 32 GDP linear-attention mixers,
8 DSA sparse-attention mixers, 28 latent MoE FFNs, 4 dense FFNs, grouped into 40 blocks (a mixer plus at most one
FFN). Three residual streams instead of one. No positional encoding. A one-block MTP head trained for 3 draft steps.
Vision encoder (not covered). Trained with Muon at MXFP8 precision (README:407); routed experts shipped as MXFP4,
everything else BF16 with MXFP8 block scales on the attention, dense, shared-expert and MTP input linears.

## 2. Config (P unless noted)

| Name | Value |
| --- | --- |
| hidden size `dim` | 3072 |
| sublayers `n_layers` | 72, pattern `M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-` |
| pattern letters | `M` GDP mixer, `*` DSA mixer, `E` latent MoE FFN, `-` dense FFN (V/pat:19-53) |
| attention | 16 query heads x 256, 1 KV head x 256 (MQA), `nope`, scale 1/16 |
| DSA indexer | top-2048, 4 heads x 128, LayerNorm eps 1e-6, FP8 indexer keys, FP8 KV cache (`fp8_kv_cache: true`) |
| index sharing | `dsa.sharing`: `full` at the 8 `*`, `off` elsewhere: every attention layer computes its own top-2048 (V/cfg:617-632: full -> F, shared -> S, off -> D); `kv_sharing: null` |
| GDP | 24 heads, DK 128, DV 64, 3 Householder updates per token, conv 4, Mamba2 output gate, softplus decay |
| MoE | 512 experts, top-10, sigmoid router with score-space bias, routed scale 3.16, latent 768, expert hidden 4096, 1 shared expert (hidden 4096), shortcut from the pre-mixer residual |
| dense FFN | hidden 12288 |
| activation | `relu(16 tanh(x/16))^2` (`squared_relu`, clamp 16) |
| residual | 3 streams, `max_forget` 0.1 |
| norms | RMSNorm eps 1e-5, plain `x_hat * w` |
| vocabulary | 262,144 (tekken), head untied, FP32 logits |
| context | 1,048,576 |
| MTP | 1 block, depth 3, megatron norms, MoE with shortcut, BF16 KV |

## 3. Layer list

Sublayer index = the `N` of `layers.N.*` in the checkpoint. A block's MoE weights (router, experts, latent
projections, shared expert, `shortcut_moe_*`, `ffn_norm`, `ffn_connection`) are stored **under the mixer's index**:
`layers.6`, `layers.8`, ... (every `E`) have no tensors. Dense FFN weights are stored under their own index
(1, 3, 69, 71). Each mixer index carries `attention_norm` and `attention_connection.*` (V/model:234-276; H).

| Block | Sublayers | Kind | Tensors under |
| --- | --- | --- | --- |
| 0 | 0, 1 | GDP + dense | `layers.0`, `layers.1` |
| 1 | 2, 3 | GDP + dense | `layers.2`, `layers.3` |
| 2 | 4 | GDP only | `layers.4` |
| 3 | 5, 6 | **DSA** + MoE | `layers.5` |
| 4 | 7, 8 | GDP + MoE | `layers.7` |
| 5 | 9, 10 | GDP + MoE | `layers.9` |
| 6 | 11 | GDP only | `layers.11` |
| 7 | 12, 13 | **DSA** + MoE | `layers.12` |
| 8 | 14, 15 | GDP + MoE | `layers.14` |
| 9 | 16, 17 | GDP + MoE | `layers.16` |
| 10 | 18, 19 | GDP + MoE | `layers.18` |
| 11 | 20 | GDP only | `layers.20` |
| 12 | 21, 22 | **DSA** + MoE | `layers.21` |
| 13 | 23, 24 | GDP + MoE | `layers.23` |
| 14 | 25, 26 | GDP + MoE | `layers.25` |
| 15 | 27, 28 | GDP + MoE | `layers.27` |
| 16 | 29 | GDP only | `layers.29` |
| 17 | 30, 31 | **DSA** + MoE | `layers.30` |
| 18 | 32, 33 | GDP + MoE | `layers.32` |
| 19 | 34, 35 | GDP + MoE | `layers.34` |
| 20 | 36, 37 | GDP + MoE | `layers.36` |
| 21 | 38 | GDP only | `layers.38` |
| 22 | 39, 40 | **DSA** + MoE | `layers.39` |
| 23 | 41, 42 | GDP + MoE | `layers.41` |
| 24 | 43, 44 | GDP + MoE | `layers.43` |
| 25 | 45, 46 | GDP + MoE | `layers.45` |
| 26 | 47 | GDP only | `layers.47` |
| 27 | 48, 49 | **DSA** + MoE | `layers.48` |
| 28 | 50, 51 | GDP + MoE | `layers.50` |
| 29 | 52, 53 | GDP + MoE | `layers.52` |
| 30 | 54, 55 | GDP + MoE | `layers.54` |
| 31 | 56 | GDP only | `layers.56` |
| 32 | 57, 58 | **DSA** + MoE | `layers.57` |
| 33 | 59, 60 | GDP + MoE | `layers.59` |
| 34 | 61, 62 | GDP + MoE | `layers.61` |
| 35 | 63 | GDP only | `layers.63` |
| 36 | 64, 65 | **DSA** + MoE | `layers.64` |
| 37 | 66, 67 | GDP + MoE | `layers.66` |
| 38 | 68, 69 | GDP + dense | `layers.68`, `layers.69` |
| 39 | 70, 71 | GDP + dense | `layers.70`, `layers.71` |

Counts: GDP + MoE 20, GDP only 8, DSA + MoE 8, GDP + dense 4. Attention sublayers 5, 12, 21, 30, 39, 48, 57, 64;
the 8 GDP-only blocks sit directly before each of them; every DSA mixer is followed by an MoE. **No attention layer
shares its index, KV or weights with another.** The block grouping follows V/pat:44-53 (an FFN letter belongs to the
mixer before it).

## 4. One token through the model

| Step | Work | Spec |
| --- | --- | --- |
| embed | `e = tok_embeddings[id]`, `R[0..2] = e` | 06, 01 4.1 |
| each block: reads | `a = Read_mixer(R)`; MoE blocks also `s = Read_shortcut(R)` (same R) | 01 4.2, 4.4 |
| MoE blocks: routed branch (needs only s) | router(s) -> 10 experts; `lat = down(s)`; experts in the 768 latent; weighted sum; RMSNorm; `up` | 04 4.1-4.2 |
| mixer | GDP: projections, conv, 3 delta updates, gated norm, `wo`. DSA: q/k/v, indexer key; if context > 2048 indexer query + top-2048; attention; `wo` | 02, 03 |
| write | `R = Write(R, y)` | 01 4.3 |
| FFN read | `f = Read_ffn(R)` | 01 4.2 |
| FFN | dense `w2(act(w1 f))`, or MoE `routed + shared(f)` (FP32 sum) | 05, 04 4.3-4.4 |
| write | `R = Write(R, u)` | 01 4.3 |
| end | `h = Read(R; wide_residual_readout, norm)`, `logits = output h` in FP32 | 01 4.5, 06 |
| draft | MTP block on `(h, next token)`, up to 3 times | 07 |

## 5. State per sequence

| State | Size | Spec |
| --- | --- | --- |
| GDP recurrent state, 32 layers | 24 x 64 x 128 FP32 = 768 KiB per layer, **24 MiB** | 02 5 |
| GDP conv history, 32 layers | 3 x 16,896 BF16 = 99 KiB per layer, **3.1 MiB** | 02 5 |
| DSA KV, 8 layers | 1,024 B (BF16) or 528 B (FP8) per token and layer | 03 4.6 |
| DSA indexer keys, 8 layers | 132 B (FP8) per token and layer | 03 4.6 |
| total per token of context | **9.0 KiB** (BF16 KV) or **5.2 KiB** (FP8 KV); 128K tokens: 1.13 / 0.64 GiB; 2^20 tokens: 9.0 / 5.2 GiB | 03 4.6 |
| MTP KV + indexer | 1,156 B per token (BF16 KV, FP8 indexer) | 07 5 |

The residual has no time dimension. Rollback after a rejected draft: GDP state and conv history per token
(02 6.3), KV and indexer entries simply overwritten.

## 6. Bytes read per decoded token

| Group | As shipped | Note |
| --- | --- | --- |
| GDP, 32 layers | 3,766 MiB BF16 | 42 %; wk alone 1,728 |
| output head | 1,536 MiB BF16 | |
| shared experts, 28 | 1,344 MiB BF16 | more than the routed experts |
| routed experts, 10 x 28 | 892.5 MiB MXFP4 + E8M0 | |
| dense FFN, 4 | 576 MiB BF16 | |
| DSA + indexer, 8 | 438 MiB BF16 | |
| router + latent down/up, 28 | 336 MiB BF16 | |
| **total** | **8,890 MiB = 8.68 GiB** | Qwen4 as Nibbler ships it: 4.84 GiB |

What it means at the 272 GB/s Nibbler measured (AGENTS.md), one token, no speculation, weights only:

| Form | GiB per token | Ceiling |
| --- | --- | --- |
| as shipped (BF16 trunk, MXFP4 experts) | 8.68 | 29 tok/s |
| big linears (GDP, DSA, dense, shared, head) at 8 bits + E8M0 per 32 | 5.07 | 50 tok/s |
| the same at NVFP4 (4.5 bits per weight), router and latent BF16 | 3.33 | 76 tok/s |
| NVFP4 trunk, FP8 head | 3.68 | 69 tok/s |

Speculation multiplies these by the tokens kept per round, minus the draft cost: an MTP step reads about 0.18 GiB
plus the head (1.5 GiB BF16), so the head format matters for drafting too (07 6). Long context adds the indexer key
scan: 8 x n x 132 B per decoded token (132 MiB at 128K, 1.03 GiB at 1M). For comparison only (third-party claim, not
measured here): the sojufx recipe reports 50.8 tok/s single-stream on a DGX Spark (GB10) with a mixed NVFP4/FP8 trunk,
FP8 head and MTP depth 1.

## 7. Differences from the earlier notes

1. 72 sublayers but **40 blocks**: an FFN belongs to the mixer before it; 8 GDP mixers have no FFN.
2. **No attention sharing**: all 8 DSA layers compute their own indexer top-2048 and have their own KV.
3. GDP has **separate q/k/v convs** and **3 keys and 3 values per head** (wk 9216 rows, wv 4608), DV = 64; the
   output gate is `rmsnorm(o * silu(z))` (gate before norm, Mamba2 style), not `norm(o) * gate`.
4. The **routed experts read the pre-mixer residual** (shortcut read with its own norm); only the shared expert reads
   the post-mixer FFN read. The router also reads the shortcut.
5. Router bias in **score space**, used for the choice only; weights from the unbiased sigmoid, x 3.16.
6. MoE weights are stored **under the mixer's sublayer index**.
7. The indexer uses **LayerNorm with bias**: q from LayerNorm(x) through `wq_b`, k = LayerNorm(wk x); head weights
   are raw linear outputs times 1/sqrt(512) (no softmax).
8. `qscale_weight` is on **more than attention**: dense FFN, shared experts, indexer `wq_b`, `mtp_linear`, MTP block;
   the BF16 values are **not** on the E4M3 grid (the reference quantises at load). The sojufx README is wrong on this.
9. Output head: **FP32 logits**, no soft cap. Embedding unscaled.
10. Residual streams are **BF16** in the reference (llama.cpp uses F32).
11. The MTP head's routed branch reads the **MTP block input** (shortcut), its KV cache is BF16 while its indexer is
    FP8.

## 8. Biggest uncertainties

1. **MXFP8 or BF16 for the scaled linears.** Training ran at MXFP8 (README:407) and the reference serves MXFP8; BF16
   is slightly different, not necessarily better. KLD decides (08 4.3).
2. **FP8 KV by default?** params says the model was trained with FP8 KV; whether vLLM turns it on without a flag was
   not found (03 9.1).
3. **Expert activation rounding point**: one BF16 rounding before squaring in the Triton fallback, none in the fused
   kernel (04 9.1). The SM100 CuTe-DSL MoE kernel's choice was not read.
4. **BF16 vs FP32 streams** (01 9.1).
5. **MTP cache bookkeeping** (prompt fill, recompute after rejection): vLLM's generic EAGLE proposer was not read
   (07 8.1).
6. **Standalone RMSNorm rounding** (`bf16(x_hat) * w` vs one rounding): inferred, the IR op was not downloaded
   (09 2).
7. Top-2048 tie breaking and the rounding inside cuDNN / Cake / FlashMLA kernels: not visible; any deterministic
   choice is acceptable.

## 9. Not covered

Vision encoder and image tokens (only listed, 08 6). Tokenizer, chat template, reasoning-effort and tool-call format
(the separate tokenizer task: `10-tokenizer.md`, `11-chat.md` and `tools\` beside this file; llama.cpp's template
is at `web\mistral5\llamacpp\mistralai-NemoChonk.jinja`). Tensor- and sequence-parallel paths of the fork
(`ml5_sp_residual.py`, `ml5_routed_moe_overlap.py`, opt-in). The DSpark drafter (`mtp.dspark: null` in this
checkpoint).
