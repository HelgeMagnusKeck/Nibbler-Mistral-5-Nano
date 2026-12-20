# Decode (token writing) speed: what the leaders do, and what is left for Nibbler

Research note, 2026-12-09. Read-only survey: no GPU runs, no builds. Sources:
- `R` = the downloaded research folder (scratchpad `research\`: `smb\` sparkmodelbench leaderboard, `flux\`, `rad\`,
  `vllm\`, `engines\`, `hf\`). This is untrusted third-party data. It was read but never run.
- Nibbler's own documents in this repository (paths relative to the repo root).
- Web sources (URLs given). Numbers from papers and forums are the authors' claims and were not re-checked here.

"Guess" marks my own estimates. Every gain figure is for one request (batch 1) unless stated.

---

## 1. Where Nibbler stands today

### 1.1 Measured numbers

| What | Value | Source |
| --- | --- | --- |
| 1 request, sampled (T 1, top-p 0.95, top-k 20), 512 coding tokens (`batch_probe same 1`) | 19.9-20.2 ms per round, 145.8-148.1 tok/s, so about 2.9 tokens per round | `src/engine/README.md:763`, `:795`, `:828` |
| 2 / 4 / 8 requests at once, same test, total tok/s | 253 / 381 / 493 (moe-decode), 251 / 385 / 502 (dense-bar) | `src/engine/README.md:793-798`, `:826-831` |
| Greedy, new code `chat/03`, DFlash2 + lookup | 222-226 tok/s (M9 stage set) | `src/engine/README.md:385`, `:717`, `:768`, `:801` |
| Greedy prose `chat/01` / rewrite `copy/01` | 94-99 / 667-711 tok/s | `src/engine/README.md:717-718`, `:768-769`, `:802` |
| Greedy, 8 different coding tasks with thinking off, 256 tokens (M8) | 106.6 tok/s at 1 request, 2.88 tokens per request-round | `src/engine/README.md:603-607` |
| Think-then-code prompts, sampled, rs acceptance, 1,500 tokens | 128-149 tok/s, 2.45-2.98 tokens per round | `src/engine/README.md:281-293`, `:770-772`, `:803-804` |
| Drafting off, greedy (M9 serving set) | 77.2 tok/s (one pass 12.81 ms, 3.238 GB) | `src/engine/README.md:379-387` |

Tokens per round (the accept length AL, counting the bonus token):

| Case | Tokens per round | Source |
| --- | --- | --- |
| Greedy, `chat/03` new code | 4.5-4.6 | `src/engine/README.md:363-368` |
| DFlash rounds only, same case | 6.0-6.3 | `src/engine/README.md:408` |
| Greedy pooled AL gate, chat/01-12 (fast drafter) | 2.926 | `src/kern/draft/README.md:119-120` |
| Thinking, sampled (match rule) | 2.25-2.5 | `src/kern/draft/README.md:194-201`, `src/engine/README.md:179-186` |
| Model card | 4.664 greedy, 4.354 sampled, 3.91 coding | `docs/design/00-architecture.md:53` |

Drafts kept while thinking: 41-46 % for Nibbler against 63-68 % for Basalt. The gap comes from the window rule, which offers more drafts; it is not a drafter-quality gap (`src/kern/draft/README.md:186-201`).

### 1.2 How a round is built

- **Verify window.** Up to 32 rows: each slot's anchor plus up to 7 DFlash drafts, or up to 16 lookup drafts, plus 0-2 tree leaves.
- **Graphs.** One CUDA graph per row-count bucket (1, 2, 4, 8, 16, 32 rows). PDL in every kernel; each kernel streams its weights before `griddepcontrol.wait`. The host spin-waits on a mapped done word with about 0.1 us notice latency. The launch thread costs about 10 us per round (`docs/design/00-architecture.md:104-117`, `src/engine/README.md:142-147`).
- **Draft length.** Chosen by expected tokens divided by measured round time, E / T(R), with online calibration of each draft's survival chance (`src/engine/README.md:57-66`, `:171-174`).

**Round time by window rows, W** (GPU + host, median of 9, stage 1; `src/engine/README.md:395-398`):

| W | 1 | 2 | 4 | 8 | 16 | 32 |
| --- | --- | --- | --- | --- | --- | --- |
| ms | 20.4 | 22.3 | 24.0 | 27.9 | 32.4 | 41.3 |
| + drafter | 26.1 | 28.8 | 29.7 | 33.7 | 39.0 | 47.6 |

- **Each extra row costs about 1.07-1.1 ms.** While thinking: 22.6 → 30.3 ms for 1 → 8 rows with the drafter (`src/kern/draft/README.md:200-201`).
- **The cost is almost entirely new experts.** At one request, 5.5 rows per call touch 23.6 distinct experts per layer (`src/kern/moe/README.md:126`). With independent routing it would be about 41, so consecutive tokens share experts heavily.
- One new (layer, expert) pair is 1.77 MB, about 6.5 us at 272 GB/s. That puts about 165 new pairs, or about 4 new experts per layer, on each extra row (my arithmetic).

**Where a 1-request round goes.** nsys, exclusive kernel time on the critical path, round-tail base (`src/engine/README.md:728-733`):

| Part | ms |
| --- | --- |
| **Round total** | **21.45** |
| MoE | 8.00 (7.2-7.4 after moe-decode) |
| 8-bit dense products | 5.45 |
| Head | 2.28 |
| After the accept (drafter, rings, QSA commit) | 2.07 |
| Hyper-connections (hc) | 1.73 |
| GDN window + prep | 0.73 |
| BF16 dense | 0.55 |
| Attention | 0.26 |
| Other | 0.26 |

### 1.3 What is already near its limit

- **MoE decode:** 94 % of its byte bound at one request. Every expert is read once for all rows that chose it (`src/kern/moe/README.md:124-129`).
- **Head (stage 2):** pass 1 reads the 508.6 MB high plane at 268 GB/s, 1.90 ms. The screened top-k costs 1.92 ms per call at 1 row (`src/kern/head/README.md:69-98`).
- **Drafter at 1 slot:** commit + round 1.83-1.91 ms. Of that, the NVFP4 screen over the full 248,320-row head copy (286 MB) is about 1.0 ms and the block about 0.67 ms (`src/kern/draft/README.md:157`, `:169-171`).

**Byte floor of a 1-request round** (my arithmetic, a guess):

| Part | GB |
| --- | --- |
| Pass | 3.24 |
| Extra experts: 15.6 × 40 × 1.77 MB | 1.10 |
| Drafter: block + screen + commit, about | 0.47 |
| **Total** | **≈ 4.8** |

- At 272-290 GB/s that is 16.6-17.7 ms. **The measured round is 19.9-20.2 ms, so about 2.3-3.4 ms (11-17 %) is not weight bytes.**
- The single-row pass shows the same picture: 12.81 ms for 3.238 GB is about 0.9-1.6 ms over its floor.

---

## 2. What the leaders achieve on a DGX Spark

The machine class is GB10: sm_121, 48 SMs, about 273 GB/s nominal; forum triad tests show about 205-207 GB/s. That is the same class as the N1X.

**Board protocol.** RigMark decode: 5 samples each of code, prose and structured output. Temperature 0, low reasoning effort, cap 8,192 tokens (`R/smb/README.md:19`). The concurrency lane uses code prompts with 256 output tokens.

The table was built from `R/smb/leaderboard/runs/<id>/result.json` and `entry.json`, Qwen4-35B-A3B entries, sorted by the geometric mean of code, prose and structured.

| Run id | Code / prose / structured tok/s | C1 per stream | Weights | Drafting |
| --- | --- | --- | --- | --- |
| `qwen4-35b-a3b-picom-sglang-bf16kv` | 193.9 / 126.7 / 307.7 | 167.2 | **lossy**: QAT checkpoint with **top-4 experts**, NVFP4 MoE + W4A16 dense | DFlash2 retrained for top-4, 65,536-row draft vocab |
| `qwen4-35b-a3b-blackwellboy-basalt` | 191.1 / 109.4 / 287.8 | 160.5 | a fine-tune; NVFP4 experts, **GPTQ Q4_K on the 30 GDN layers, Q5_K on attention**, Q6_K shared, INT8 KV | DFlash2 with a 2-bit / growing NVFP4 draft head |
| `qwen4-35b-a3b-rad-v077-tp2` | 176.6 / 106.3 / 275.4 | - | 2 Sparks | DFlash2 |
| `qwen4-35b-a3b-nosia` (TensorFold) | 177.0 / 96.3 / 283.9 | 134.3 | NVFP4 experts and attention in/out (lossy), MXFP8 dense | DFlash2 + copy proposals, block 8 |
| `qwen4-35b-a3b-aktor-basalt-rc2` | 175.0 / 92.7 / 283.3 | 151.8 | NVFP4 experts, Q6_K + int8 dense, Q8_0 head, INT8 KV | DFlash2, spec 8 |
| `qwen4-35b-a3b-rad-v077` | 166.2 / 104.9 / 259.0 | 150.0 | NVFP4 experts, Q8_0 dense, FP16 KV | DFlash2 |
| `qwen4-35b-a3b-alssndr0-sglang` | 176.3 / 92.6 / 263.9 | 128.3 | NVFP4 experts, INT8 dense / head / HC | DFlash2, FP8 drafter, 49,152 hot vocab, learned verify cutoff |
| `qwen4-35b-a3b-alssndr0-vllm` | 160.5 / 85.2 / 265.0 | 158.5 | same + NVFP4 KV | DFlash2, dynamic depth 2..7 |
| `qwen4-35b-a3b-lex4-v3` | 149.2 / 90.7 / 267.2 | 135.2 | 4.25 bpw trellis MoE, INT8 dense | DFlash2, 2-gear depth (2 <-> 7) |
| `qwen4-35b-a3b-sparkqwen-spark-091` | 135.2 / 83.8 / 241.4 | 109.9 | NVFP4 / MXFP8 / FP8 mHC | DFlash2, hot vocab 65,536, confidence width |
| `qwen4-35b-a3b-theapathy-flux-v130` (prefill leader) | 125.5 / 69.8 / 227.8 | 121.7 | NVFP4 experts, MXFP8 GDN / QSA, FP8 head | DFlash2, gamma 7 → 4 downshift |
| `qwen4-35b-a3b-vade-v030-dflash2` (official weights, lossless) | 113.2 / 68.7 / 185.1 | 106.4 | FP8 | DFlash2 |
| `qwen4-35b-a3b-unsloth-udq4-xl-mtp` (llama.cpp) | 99.2 / 63.1 / 114.5 | - | Q4 | MTP-3 |

### 2.1 Reading the board

- **The two fastest entries are not lossless against our checkpoint.**
  - Picom runs a top-4-expert QAT checkpoint.
  - Blackwellboy runs a fine-tune with 4/5-bit GPTQ dense layers.
  - Among the remaining recipes, the best single-Spark entries sit at 166-177 code / 93-105 prose (RAD, Basalt, TensorFold, SGLang patches).
- **Same machine, Basalt 0.7.1:** 140-154 tok/s writing new code in our own speed test (`AGENTS.md:68-70`). On the board, Basalt builds reach 163-175 code. Board prompts and our tests differ, so comparisons are only approximate.
- **Nibbler has not been run on the board's prompts.** Its greedy numbers range from 107 (M8 coding tasks) to 225 (`chat/03`) depending on the prompt; that is open question Q1. On our own think-then-code speed test, Nibbler (128-149) is in Basalt's range (140-154).
- **Code and structured scores ride on lookup / suffix drafts.** RAD runs suffix speculation before DFlash: cap 15, minimum match 4 (`R/rad/crates/rad-core/src/ubtree.rs:867-884`, `R/rad/crates/rad-serve/src/std_worker.rs:1400-1468`). Nibbler already has prompt lookup: `copy/01` runs at 670-710 tok/s.

### 2.2 Decode techniques found in the leaders' sources

**Taps.** The DFlash2 taps must be the next layer's `hc_pre` read-out, not a mean of the HC streams.
- This alone gave +52-63 % in Atlas: draft-1 acceptance 0.642 → 0.81-0.84, tokens per step 2.51 → 4.17-5.07 (`R/engines/atlas-pr483`, commit `cf4c63f9`).
- Tandem still taps the mean and measures AL 2.82 on code (`R/engines/tandem/docs/qwen4-35b-a3b.md:86`).
- Nibbler taps `mixed` of the attention HC read of layers 20/24/28/32/36, i.e. target ids 19..35 + 1 (`src/kern/draft/README.md:46-49`). **Already right.**

**Verify width.** Every leader chooses it per round:

| Engine | How | Gain reported | Source |
| --- | --- | --- | --- |
| RAD | GPU-side choice of width from {2,3,4,6,8}, maximising expected tokens per cost. MoE cost table 14.5 / 18.8 / 23.0 / 31.0 / 38.5 | - | `R/rad/kernels/cuda/rad_cuda_opt.cu:1083-1225` |
| RAD, Flux | "GammaDownshift": an EMA of accepted tokens drops 7 → 4 drafts | +0.8 % in Flux | `R/flux/repo/crates/spark-server/src/scheduler/dflash_gamma_downshift.rs:3-38`, `R/flux/repo/CHANGELOG.md:97` |
| Atlas / SparkQwen | `CONF_WIDTH`: survival product of calibrated per-draft rates, cut where the marginal row costs more than tau = 0.3 tokens; probes full width every 64th step | - | `R/engines/enntity-atlas/crates/spark-server/src/scheduler/dflash_conf_width.rs:145-280` |
| alssndr0 | VL1/VL3: learned survival cutoff tau = 0.11. Rows past the cut get the last kept row's experts, so the graph keeps 8 rows but reads fewer experts | - | `R/vllm/alssndr0-sglang/campaign_vl1.py:80-118` |
| myllmbox, lex4 | Depth controllers (promote / demote on deepest-position acceptance; 2-gear hysteresis) | - | `R/vllm/myllmbox/recipe.yaml:23-30`, `R/engines/lex4/lex4/adapt_gear.py:98-292` |

- Flux decided width adaptivity does not pay at C ≤ 4 on Qwen4 and always verifies K = 8 (`R/flux/repo/crates/spark-server/src/scheduler/verify_qwen4_batched_step/dflash_budget.rs:226-238`). Flux is also the slowest decoder of the group.
- **Nibbler's E/T rule with online calibration is the same idea and at least as refined. Already done.**

**Hot draft vocabulary.** The drafter scores 49,152-65,536 of 248,320 ids:
- RAD and alssndr0 use 49,152 rows; EA uses 65,536 (low ids, plus the last 64 ids that hold the special and tool tokens).
- EA's draft head shrinks 286 → 56.6 MB: "C8 propose 2.7x faster" (`R/engines/enntity-atlas/crates/spark-model/src/layers/dflash_head/hot_vocab.rs:1-121`).
- WIVEB (MTP) measured +31-50 % single stream from a 48K draft vocab with its original head (`R/vllm/wiveb/README.md:34-36`).
- FR-Spec (https://arxiv.org/html/2502.14856): halving the vocab costs 2.3-3.1 % of τ.
- Output stays exact: only drafts change.

**Target head:**

| Engine | Head | Notes / gain | Source |
| --- | --- | --- | --- |
| RAD | Q2U 2-bit screen (~127 MB, 10 B per 32 values), then exact Q8_0 rescore of about 192 candidates in greedy, 256-512 when sampling, plus the control tokens | Not provably exact; the docs claim 64/64 greedy parity | `R/rad/kernels/cuda/rad_q2u_lm.cu:174-681` |
| TensorFold (nosia) | 4-bit ranking with a provable column bound (ub = y4 + \|y4\|/256 + c[col]·\|h\|), exact BF16 rescore of survivors | Turning it off cost 86 → 75 tok/s prose, 82 → 72 code | `R/engines/nosia/patches/0007-flashnext-two-stage-lm-head.patch:7-17`, `R/engines/nosia/docs/qwen4-fp8.md:128` |
| Flux | INT8 block-32 head with argmax fused into the GEMV | - | `R/flux/repo/crates/spark-model/src/layers/ops/lm_head_int8_block32.rs` |
| Atlas | FP8 per-row head | - | - |
| Nibbler | Provable two-plane screen reading the 508.6 MB high plane | Already a provable screen, but on a heavier plane than RAD or TensorFold | `src/kern/head/README.md:69-76` |

**GDN with drafts.**
- Every leader commits lazily: RAD rolls the replay into the next verify kernel, double-banked; Flux uses KEEP_LATE; EA a fused commit; SGLang/vLLM use ReplaySSM, RecoverSSM, deferred fold or commit-in-verify.
- sfxnz journals (u, k, decay) instead of 8 fp32 states.
- RAD stores the GDN state as f16 by default (`RAD_GDN_STATE_F16`, `R/rad/kernels/cuda/rad_cuda_opt.cu:31`). That is lossy.
- **Nibbler's lazy commit (replay inside the next window kernel) is the same as the best of these. Already done.**

**MoE at small M.** Everyone reads each expert once for all rows that chose it:
- Flux: dedup + t8 lane groups (`R/flux/repo/kernels/gb10/common/moe_shared_expert_fused_t.cu:557-567`).
- RAD: grouped kernels on CUDA cores (`R/rad/kernels/cuda/rad_cuda_nvfp4_moe.cu:307-498`).
- EA: TC3, one persistent launch for gate/up + down (`R/engines/enntity-atlas/kernels/gb10/qwen3.8-flash-next/nvfp4/qwen4exp_moe_c8_tc3.cu:1-41`).
- Tandem: W4A4 (lossy) at "95-99 % of memcpy".
- **Nibbler is at 94 % of its bound. Already done.**

**Hyper-connections:**
- E4M3 / FP8 / INT8 HC weights are common: EA cuts the 81 sites from 684 to 360 MB per step.
- **Tandem warns that int8 HC mixers halved its code AL** (`R/engines/tandem/docs/qwen4-35b-a3b.md:32`). Nibbler's E4M3 HC did not lower tokens per round: 4.49 → 4.57 (`src/engine/README.md:363-368`).
- RAD fuses the shared gate, residual, HC inject, next-layer group RMSNorm and Q8 quantisation into one epilogue (`R/rad/crates/rad-core/src/arch/q4hc.rs:347-454`, `:577`).
- alssndr0 fuses the HC chain into the next RMSNorm (`hc_chain.py`).

**Dense layers at 8 bits** are standard: INT8 W8A16 GEMV for ≤ 8-16 rows in alssndr0, lex4 and wiveb. Two recipes go lower:
- nosia: NVFP4 attention in/out projections.
- Blackwellboy: GPTQ Q4_K / Q5_K. It is the fastest Basalt build: 191 code against 175 for the stock Basalt pack, but it is confounded by the fine-tune.

**Host side:**
- P-core pinning: +10-28 % at C1 in vLLM (`R/vllm/aarsh21/README.md:44-53`); Nibbler already pins.
- Rust frontends, sync-free controllers (`R/vllm/alssndr0-vllm/files/modules/vllm/vp_bcfree.py`).
- WFET zero-spin wait (RAD, Flux).
- **Nibbler's launch thread is already at 10 us per round.**

**Trees:**
- Flux's DDTree was an "exact no-op" (`R/flux/repo/crates/spark-model/src/layers/dflash_head/draft_budget.rs:24-60`).
- RAD's tree is off by default (`RAD_TREE_B = 0`).
- Tandem's 16-row trees cost about the same as 8 rows only on the dense 27B.
- **No leader runs a big tree on Qwen4 at batch 1.**

**Not found anywhere:**
- A megakernel or persistent whole-layer decode in any of the Qwen4 engines.
- Drafter/target overlap: Flux and RAD both run the drafter serially.

### 2.3 Web findings that bear on batch-1 MoE decode

**HybridSpec** (https://arxiv.org/html/2611.04055) is the closest setup: Qwen3.5/3.6-35B-A3B (GDN + 256 experts top-8) with official DFlash drafters, batch 1.
- Verify time grows +71 % from 4 to 16 rows, against +4-6 % on a dense 4B.
- Adaptive length by expected tokens minus calibrated latency gives ×1.19 over fixed 7.
- A "router boundary" step (run layer 0 and the router for all rows, then drop trailing rows whose new experts do not pay) gives ×1.06.
- GDN kernels ×1.05.

**Draft length for MoE:**
- **Cohere** (https://arxiv.org/html/2610.38981): adjacent tokens share 20-45 % of experts (Qwen3-30B: 0.43 against 0.12 for independent routing).
- **"Limits of speculation"** (https://arxiv.org/html/2609.22156): distinct experts per layer predict verify time (R² 0.79). An oracle length policy plateaus at mean draft length about 2.8.
- **EVICT** (https://arxiv.org/html/2605.00342): cost-table truncation, 1.21× over EAGLE-3 on Qwen3-30B-A3B.

**DFlash / DFlash2:**
- Default block 16, run at 8 (https://arxiv.org/html/2602.06036v1).
- DFlash2 adds the path selector and about 20 % more τ, verified as a chain (https://inco.ai/blog/dflash2/).
- On Qwen3-Coder-30B-A3B, τ 6.4-8.1 gave only 2.6-3.5× speedup: the expert union.

**Trees with recurrent state:**
- STree, TreeWY (https://arxiv.org/html/2608.20961): 39-node tree τ 3.58 against chain 3.23, "not yet a throughput win".
- ReplaySSM (https://arxiv.org/pdf/2610.13778): no gain at batch 1.
- LumoTree on DGX Spark (dense 27B): 32-row tree 28-31 tok/s against MTP-5 chain 26-27.5.

**Megakernels:**
- Hazy Research Llama-1B (https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles): >1.5× over SGLang.
- MPK (https://arxiv.org/html/2512.22219v1): 1.0-1.7×.
- Cohere's 30B-A3B megakernel (https://cohere.com/blog/megakernels): 1.58× over vLLM at batch 1, at 62 % of speed of light.
- MonoMoE (https://arxiv.org/html/2609.04244): -18.7 % TPOT.
- All of these are against frameworks without PDL graphs. **Guess: against Nibbler's graphs + PDL the room is the 11-17 % of non-byte time in 1.3, not 1.5×.**

**SuffixDecoding** (https://arxiv.org/html/2411.04975v3): model-free suffix trees over previous outputs, also across requests. 1.8-4.5× end to end on OpenHands agent traces against no speculation; hybrid with EAGLE-3 2.5× against 2.4× on Spec-Bench.

**Gumbel-max verification** (https://arxiv.org/pdf/2408.07978v4): output fixed by the seed, but single-draft acceptance ≥ (1 − TV)/(1 + TV), lower than Leviathan's 1 − TV. **No speed gain over Nibbler's rs mode.**

**W4A16 beats W4A4 at batch 1 on GB10** (https://ai-muninn.com/blog/dgx-spark-nvfp4-compression-not-compute). This agrees with Nibbler's M-A result (`src/kern/moe/README.md:438-440`: moe_a8 decode 0 to +3 % slower).

---

## 3. Techniques, ranked for one request

Legend:
- **Quality:** exact = same output bits as now; budget = small loss that must pass the KLD / top-1 / NLL gate (tests/gate); lossy = a model change beyond the gate.
- **A1:** whether prompt chunks, windows and decode stay bit-identical.
- **Gains:** "ms" are per round at one request, against a ~20 ms round. "%" is decode tok/s; all estimates are guesses from the byte model unless a measurement is cited.

| # | Technique | Status | Expected gain, batch 1 (reasoning) | Effort | Quality | A1 | Measure first |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | **Find the 2.3-3.4 ms of non-byte time in a round**: per-kernel achieved GB/s inside the real 1-slot round; fuse the small serial kernels (router + top-k + shared gate/up start, GDN prep, hc epilogues, the QSA / ring commits after the accept); fewer launches per layer; later a persistent per-layer kernel | partly (PDL with weight prefetch, MoE at 94 %) | +3-8 %. The round is 11-17 % above its byte floor (1.3). Megakernel papers point to tails and serial dependencies, which PDL hides only in part. Cohere: wave order alone moved throughput 19 % | medium (fusions) to high (persistent) | exact if every op keeps its arithmetic | yes | nsys of `batch_probe same 1`: sum of each kernel's bytes / time; gaps between kernels; kernel count per round; how much of each kernel's time is before `griddepcontrol.wait` |
| 2 | **Lighter head screen + exact two-plane rescore.** Screen on the drafter's existing 286 MB NVFP4 head copy, with a per-row error-norm table for a provable bound (TensorFold's form), instead of the 508.6 MB high plane. Or a 2-bit screen (~127 MB, RAD's Q2U) that also serves the drafter | new (head2 already has the bound machinery) | NVFP4 copy: about -0.8 ms of 1.9 (+4 %); 2-bit: about -1.4 ms (+7 %). The rescore of ≤ 2,048 candidates reads ≤ 8 MB | medium | exact (provable bound; overflow rows take the full pass) | yes (rescored bits = full-pass bits) | Offline on recorded head rows: candidates per row and fallback rate under the NVFP4 bound, and under a 2-bit bound. A loose bound makes this useless |
| 3 | **Hot-vocab drafter screen.** Reorder the NVFP4 screen so 49-65K hot ids (+ special/tool ids) lead; screen only that prefix | new | Screen ~1.0 → ~0.2-0.26 ms (+3-4 %). Minus the AL loss (FR-Spec: -2-3 % τ at half vocab; unknown at 1/4-1/5) | low | exact output (drafts only); must pass the AL gate (-2 % max) | n/a (drafter only; keep batch invariance) | Coverage: share of the model's tokens inside the hot set on recorded outputs (code, prose, thinking, tool calls); AL gate chat/01-12 at 32K / 49K / 65K / 98K |
| 4 | **hc window kernel to its byte floor + fused hc epilogues** (RAD's shared gate + residual + inject + RMSNorm epilogue) | listed as open in `src/engine/README.md:774-776` | 26 us per read at 1-8 rows against a 15.6 us floor: about -0.6-0.7 ms of 1.73 (+3 %); more at 2-8 requests (up to -0.5 / -1.1 / -2.0 ms at 2 / 4 / 8) | medium | exact | yes | ncu of the window kernel at 1 and 6 rows: latency vs bytes, occupancy |
| 5 | **Expert-aware row trimming on the device** (HybridSpec's router boundary). After layer 0's (or an early layer's) router, cut trailing rows whose new experts cost more than their survival chance is worth; set n_live in device memory (padded rows already cost nothing) | **measured: does not pay** (replay of recorded rounds: +0.2-0.3 % with the exact union of all 40 layers for free, 0 % from early layers; `src/engine/README.md` "Expert-aware row trimming") | +2-6 % (HybridSpec ×1.06). A row costs ~1.1 ms, almost all of it new experts (~4 per layer); rows deep in the chain carry low survival | medium-high | exact (a cut row is simply not verified) | yes | Replay recorded rounds: per draft position, new distinct experts per layer and the survival chance; simulate the cut rule against the current E/T |
| 6 | **4-bit dense projections** (GDN in_proj / out_proj, attention q/k/v/o, shared expert) on the existing K3 path: RTN NVFP4 at load, or GPTQ | new (8-bit today) | About -0.6-0.7 GB per pass → -2.3-2.6 ms (+12-15 %, guess). Board: Blackwellboy's Q4_K GDN build is +9 % over stock Basalt (confounded) | medium (kernel exists; calibration for GPTQ) | budget / lossy: gate, plus an AL check (Tandem's HC warning) | yes if prompt chunks use the same K3 | Fake-quant emulation in the gate (as M9); per group dNLL / KLD / top-1; AL on chat/01-12. Note: GPTQ needs a derived weight file, which conflicts with F5 (load from the original safetensors) |
| 7 | **GDN state in f16 / bf16** (RAD default) | new | 1 request: about -0.2 ms (+1 %); 4 / 8 requests: about -1.1 / -2.2 ms (+4-5 %), since the state passes are 2.25 / 4.5 ms there | low-medium | budget (state precision over long thinking) | yes if the prompt scan stores the same | Gate at long context (32K) and long generations; NLL drift |
| 8 | **Cross-conversation suffix store** for agent traffic (SuffixDecoding): a global suffix tree of previous outputs and tool results, beside the per-conversation lookup | new (lookup is per conversation) | Unknown: 0 % on fresh code, large on repeated tool calls / boilerplate. The paper's 1.8-4.5× is against no speculation and overlaps with what our lookup already catches | low-medium | exact (drafts only) | yes | Offline replay of real agent conversations: share of tokens a global store would predict that the per-conversation lookup misses |
| 9 | **Lookup + DFlash in one round**: lookup chain plus DFlash chain or leaves, sized by E/T (Tandem's merged tree) instead of one source per slot | new | +1-3 % (guess). Rows cost ~1.1 ms, so only when both sources have good chances | medium | exact | yes | From recorded rounds: how often the losing source's first draft would have been kept |
| 10 | **Drafter block cheaper**: block 0.665 ms against about 0.45 ms of NVFP4 bytes; fuse its small ops | partly (NVFP4 + tensor-core attention done) | -0.1-0.2 ms (+1 %) | medium | exact output | n/a | nsys of the drafter graph at 1 slot |
| 11 | Better q in sampled mode (sum min(p, q) 0.67 against a 0.92 ceiling at row 0) | studied (`src/engine/README.md:251-267`) | Unknown. q-temperature tuning gave ~1 % | high (likely drafter training) | exact | n/a | (already measured; no cheap lever found) |
| 12 | Next-layer `hc_pre` taps for DFlash2 | **done** | (Atlas: +52-63 % over mean taps) | - | - | - | - |
| 13 | Per-round draft count by expected tokens / measured cost, online calibration (RAD width choice, CONF_WIDTH, GammaDownshift, VL1, depth gears) | **done** (A13 E/T rule) | - | - | exact | - | - |
| 14 | Lazy GDN commit replayed inside the next window (RAD roll, Flux KEEP_LATE, ReplaySSM, CV1) | **done** | (+1.6-4.4 % measured, `src/engine/README.md:705-710`) | - | exact | yes | - |
| 15 | Expert dedup across verify rows, 2 CTAs per SM, NVFP4 decoded in registers by `cvt` (no LUT) | **done** (94 % of bound) | - | - | exact | yes | - |
| 16 | Weights streamed before `griddepcontrol.wait` (Atlas "PDL weight touch") | **done** (F3) | - | - | exact | yes | - |
| 17 | 8-bit dense, E4M3 HC, provable screened head, NVFP4 drafter + head screen | **done** (stage 2, M9 set) | - | - | budget (gated) | yes | - |
| 18 | Speculative-sampling acceptance, 2-leaf tree at position 1 | **done** (+7 % sampled; tree +2-5 % sampled) | - | - | exact in distribution | yes | - |
| 19 | P-core pinning, spin wait on a mapped word (WFET elsewhere) | **done** (10 us per round on the host) | - | - | - | - | - |
| 20 | W4A8 / W4A4 activations for routed experts in decode | measured: no decode gain (memory-bound) | 0 to -3 % (`src/kern/moe/README.md:438-440`) | - | - | - | - |
| 21 | Bigger trees (D2SD, DDTree, TreeWY) or windows > 32 rows | measured / literature: does not pay at batch 1 on MoE | Rows cost new experts; Flux DDTree no-op; `tree_sim` chains from the 2nd candidate did not pay; 64-row bucket does not pay (`src/engine/README.md:880-883`) | high | exact | yes | - |
| 22 | Full megakernel (one persistent kernel per pass) | not done | Beyond item 1, guess +3-7 %. The papers' 1.5× is against frameworks without PDL graphs | very high | exact if arithmetic kept | yes | Only after item 1 shows where the non-byte time is |
| 23 | Drafter / target overlap (PEARL, async drafting) | not done; no leader does it | ~0 (the GPU is bandwidth-bound in both) | high | exact | - | - |
| 24 | Gumbel-max verification | not useful | Acceptance ≤ rs; only the seed-repeatability property | - | exact | - | - |
| 25 | Fewer active experts (top-6 / top-4, dynamic top-k) | not done | Large: routed bytes and the union shrink, guess +15-25 %. The board leader (Picom, 194 code) does this, but with a QAT checkpoint and retrained drafter | high | lossy (model change) | yes | Only with a retrained checkpoint; out of scope for the RadixArk checkpoint |

### 3.1 How the top items add up

**Exact items 1-5 together (guess):**

| Item | Saving per round |
| --- | --- |
| Non-byte time | -1 to -2 ms |
| Head | -0.8 to -1.4 ms |
| Drafter screen | -0.7 ms |
| hc | -0.6 ms |
| Trimming | -0.4 to -1 ms |

- **Total: about -3.5 to -5.5 ms of a 20 ms round, i.e. +20-35 % decode at one request if every item pays as estimated.**
- They partly overlap: items 2 and 3 share the screen copy, and items 1 and 4 share the hc fusions.
- **Item 6 is the largest single lever, but it costs quality and needs the gate.**

**Several requests (2-4 at once):** items 4, 5 and 7 grow in weight. The MoE union and the GDN state passes dominate there (`src/engine/README.md:728-733`: MoE 10.2 ms and GDN 2.4 ms of 27.6 at 4 at once).

---

## 4. Open questions that need a measurement on our GPU

| # | Question | How |
| --- | --- | --- |
| Q1 | Nibbler on the board's protocol: greedy code / prose / structured, temperature 0, low reasoning effort, 5 samples, cap 8,192 | The `smb\upstream\rigmark` folder in the download is empty, so the exact prompts are missing. Fetch the public RigMark prompts (data only, never run their code) and replay them with our own client |
| Q2 | Where are the 2.3-3.4 ms of non-byte time in a 1-request round? | Per-kernel bytes / time, gaps, the time before each PDL wait, kernel count (item 1). Also: is the whole-round ceiling 272 GB/s (`AGENTS.md:64`) or the 286-297 GB/s of `L:stream` (`docs/design/00-architecture.md:46`)? |
| Q3 | Candidates per row under a provable NVFP4 (or 2-bit) head bound, and the fallback rate | Item 2; offline on recorded rows |
| Q4 | Hot-vocab coverage and AL at 32K / 49K / 65K / 98K ids, including thinking and tool-call text | Item 3 |
| Q5 | New distinct experts per layer by draft position, against the survival chance | Recorded rounds; feeds item 5. Measured so far: 5.5 rows touch 23.6 experts per layer, about 4 new per extra row |
| Q6 | Quality and AL of 4-bit dense groups, one group at a time | Fake-quant emulation in tests/gate (item 6) |
| Q7 | GPU clock and power state during runs: the engine README notes 5-10 % drift within a session (`src/engine/README.md:694`, `:712`, `:742-743`, `:822-824`) | Log clocks and temperature during each speed run. A stable state makes the 1-4 % items above measurable at all |
| Q8 | Real agent traffic: how much would a cross-conversation suffix store add over the per-conversation lookup? | Item 8; offline replay |
| Q9 | GDN f16 state drift over long thinking (thousands of tokens) | Item 7 |
