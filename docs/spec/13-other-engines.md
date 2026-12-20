# Strata and llama.cpp: what they do differently

Two other engines that run this model family, read as sources of ideas for Nibbler. Nothing of theirs was run, no
GPU was used, and no code of theirs is reproduced here. Written 2026-12-07; fact-checked the same day by a second
engineer, who corrected the file in place. The corrections are numbered V1 to V21 and listed with their evidence in
the last section, "Verification (fact check)".

## How to read the sources

Paths are shortened:

| Short | Full path |
|---|---|
| `S/` | `<dev>/Strata/` |
| `SI/` | `<dev>/Strata/engine/include/strata/` |
| `SS/` | `<dev>/Strata/engine/src/` |
| `SD/` | `<dev>/Strata/docs/` |
| `L/` | `<ref>/llama.cpp/` |
| `W/` | `<ref>/web/llama.cpp-server/` |
| `W2/` | `<ref>/web/llama.cpp-13-verify/` |
| `X/` | `<ref>/web/llama.cpp-extra/` |
| `N/` | `<ref>/web/llama.cpp-nvfp4/` |
| `V/` | `<ref>/web/vllm-qwen4/` |
| `T/` | `<ref>/transformers/qwen4_moe/` |
| `B/` | `<basalt>-0.7.1/` |
| `Q/` | `<dev>/Video/LlamaServer/` |
| `M/` | `<models>/` |
| `P/` | `<dev>/Nibbler/` |

`W/` holds public llama.cpp files fetched on 2026-12-07 from
`https://raw.githubusercontent.com/ggml-org/llama.cpp/master/<path>`; the file name is the path with `/` written as `_`
(`tools/server/server-context.cpp` is `W/tools_server_server-context.cpp`). The driver in the reference folder is the
same file as master's (measured here: `diff <(tr -d '\r' < L/common/speculative.cpp) <(tr -d '\r' < W/common_speculative.cpp)`
prints nothing).

Added in the fact check: `W2/` holds three more files of llama.cpp master, fetched the same way and on the same day
(the chunked GDN kernel, its header, and the header with the architecture constants). `X/`, `N/` and `V/` are
downloads of other tasks of this project: more of llama.cpp master, llama.cpp's CUDA matrix products, and vLLM's
public Qwen4 code; `N/` does not record which commit it is (this project's NVFP4 file gives master 8b8662c3707c of the
same day). `B/` is Basalt 0.7.1 and `Q/` holds the scripts that ran llama.cpp on this machine before this project;
both are cited only where they measured something on our own model that decides a question of this file.

Every finding ends with its source and one of these words:

- **read**: the cited lines say it (code or comment). I did not run it.
- **their number**: a measurement the other project reports, on its hardware and its model. Not reproduced here.
- **derived**: my arithmetic from cited numbers, shown.
- **measured here**: computed on this machine, with the command.
- **their file**: a statement of another specification of this project (`P/docs/spec/`), written and checked by other
  people at the same time as this one. Cited by section; not checked again here.
- **UNVERIFIED**: no source that could be opened carries it.

The first version of this file said that nothing in it was unverified. The fact check found statements that their
sources do not carry, or that another source of the same project contradicts; they are corrected where they stand,
marked with their number (V1 to V21), and listed with the evidence in "Verification (fact check)". Where a comment and
the code beside it disagree, the code was taken. What could not be settled from the sources is under "Open questions".

"bytes.py" means:
`<basalt>/.venv/Scripts/python.exe -I <ref>/scratch/13-other-engines/bytes.py P/docs/spec/tensors-main.patterns.txt P/docs/spec/tensors-drafter.patterns.txt`
(it adds up tensor sizes from the two lists and divides by the 272 GB/s of `P/AGENTS.md:64`). The fact check found two
errors in that script (one pattern also counted a tensor of the MTP layer, V3; the pooled keys were counted four
times, V1) and recounted every figure with a second, independent script, "bytes_check.py":
`<basalt>/.venv/Scripts/python.exe -I <ref>/scratch/13-other-engines-verify/bytes_check.py P/docs/spec/tensors-main.patterns.txt P/docs/spec/tensors-drafter.patterns.txt`.
The byte figures below are the recount's; its total and its groups agree with `P/AGENTS.md:61-63`.

**One warning for every Strata number below.** Strata's engine is written for Qwen3.8-Flash-Next, a bigger model of
the same family (hidden 2560, 48 layers, 512 experts of which 10 run; ours: 2048, 40, 256 of which 8). Our shape
exists in Strata only as a compile-time test geometry. No Strata speed here was measured on our model (findings A2,
A3), most are single measurements, and some did not repeat in Strata's own later checks (D5).

## 1. Summary: the ten facts that matter most

1. Both engines check a whole draft in one pass, so the dense weights are read once per window and, in bytes, only the routed experts and each row's selected K/V cells grow with the rows; the time of the dense pass still grows (Strata prices 8 rows at 3 times one row) (B1, B2, I3, L6).
2. Neither engine reads the large dense weights in 16 bits while decoding, and both feed them 8-bit activations (Strata: 8-bit blocks; llama.cpp here: a Q6 file whose tensor types are UNVERIFIED, open question 9); in our checkpoint 4.31 of the 4.84 GiB read per token are BF16 and the 4-bit experts are only 0.53 GiB (C2, C4, K8, L1).
3. Strata's decode reaches 35 to 40% of the memory-bandwidth bound of its window (measured on an AMD card); its small matrices reach 21 to 25% of theirs, and on the GB10 it names about 930 kernel launches per token as the limit (G5, G6).
4. Strata records one CUDA graph per window width; a replayed graph re-reads buffers but not kernel arguments, so every per-step value is data in a device buffer, sampling stays outside the graph, and on Windows the wait must poll the driver (B4, B5, B6).
5. Up to 8 rows Strata uses no tensor cores in decode: dense and expert products are integer dot products that decode each weight block once for all rows; its tensor-core expert kernel is opt-in because the plain one is 3 to 6 times faster at 1 to 4 rows per expert (D1, D2, D3).
6. The native FP4 tensor-core instruction serves prompts only: +16% prompt speed on the GB10, paid with accuracy (one product 7 to 8% off against 0.5 to 0.9% with 8-bit activations; mean first-token KL 0.032 on the GB10). Strata's kernel computes the activation scales from the data and only checks that the checkpoint has an `input_scale`; our checkpoint has one per expert projection, and its configuration declares 4-bit expert inputs with a fixed scale (C5, C6, D4, D5).
7. A rejected draft costs neither engine a second model pass: llama.cpp replays the accepted rows' recurrence inside the next batch's kernel (only a draft longer than the draft length the server was started with, 4 on this machine and at most 7, falls back to a checkpoint and a second decode), Strata in a commit graph beside the next draft; rejected K/V cells are dropped or overwritten (B3, I5, I6, I8).
8. llama.cpp drives DFlash 2 as one drafter pass over [last token + 7 masks] for up to 7 drafts, context K/V injected from five target layers after every target batch, a greedy CPU walk over the top-16 selector lattice, then "accept while the target's own sample equals the draft" (I1 to I4).
9. Which drafter wins depends on model, engine and machine: on the GB10 Strata's MTP layer beat DFlash 2 on its model (45 against 37 tok/s); on our model under llama.cpp on this machine the two were level for one request and four drafts beat six and seven, and Basalt calls DFlash 2 much faster on structured output; lookup drafts gave +11 to 14% on rewrites but lost 2 to 8% on ordinary text when taken blindly; for our weights a DFlash 2 block pass reads 0.46 GiB plus the head, an MTP step 0.15 GiB plus the head (F2, F5, I8, L2, M3).
10. Drafts cannot change the output, so the draft side may be imprecise: Strata runs its draft layer from 4-bit copies (+3.5%), with a pruned vocabulary head (+3.1%) and a window cut by expected tokens per millisecond (+4.7% in its first run, not seen again in its later check); our head is 0.95 GiB per pass, so the drafter's head read is the first place to save (F3, F4, L2).

## 2. Findings

### A. What was read, and how far it applies to our model

- **A1.** Strata is at version 0.2.23, engine 0.1.70; its model families are Qwen3.8-Flash-Next and Qwen3.6-35B-A3B.
  [`S/AGENTS.md:3-4`; read]
- **A2.** Flash-Next has our architecture (llama.cpp calls both `qwen4exp`) at a larger size: hidden 2560 against
  2048, 48 layers against 40, 48 GDN value heads against 32, 24 attention heads against 16, 512 experts with 10 used
  and width 640 against 256 with 8 used and width 512, hyper-connection rank 320 against 256. Equal: 4 streams, every
  fourth layer full attention, 16 GDN key heads, an indexer with 4 query heads of 128 values that scores one pooled
  key of 128 values per block of 4 cells, a budget of 2048 cells, vocabulary 248,320. [`SI/core/geometry.hpp:23-58`;
  `SI/core/geometries/q4_lite.hpp:1-21`; `L/src-models/qwen4exp.cpp:167-171`;
  `M/RadixArk-Qwen4-35B-A3B-NVFP4/config.json:21-25,71-72`; read; the indexer's heads and a line reference corrected,
  V17]
- **A3.** Strata's kernels fix these dimensions at compile time and refuse a model file of another shape. Our shape
  is the geometry "q4_lite", which its header calls a synthetic target and "not a published model".
  [`SI/core/geometry.hpp:4-9`; `SI/core/geometries/q4_lite.hpp:1-2`; read]
- **A4.** `S/engine/spark` holds a build script, not a backend. It builds the common CUDA engine for the DGX Spark
  (GB10, sm_121, arm64 Linux, CUDA 13.0), without llama.cpp's prompt kernels, and ships cuBLAS and cuBLASLt. What is
  specific to the GB10 is a table of default switches and two kernel switches. The Spark page says nothing there is
  known to work on another Arm machine. [`S/engine/spark/build_engine.sh:2-4,19,52-62,86-87`;
  `SS/core/nv_defaults.cpp:176-218`; `SI/core/sm120_series.hpp:83-101`; `SD/DGX_SPARK_LINUX.md:5-6`; read]
- **A5.** The GB10 is our class of chip: Blackwell with compute capability 12.1, 48 SMs, 20 Arm cores, 128 GB shared
  memory. Strata's numbers on it are under Linux; our machine runs Windows. [`SD/DGX_SPARK_LINUX.md:3-5`;
  `P/AGENTS.md:5-6`; read]
- **A6.** Of llama.cpp I read the model graph and the speculative driver in `L/`, and the server, the recurrent memory
  and the GDN CUDA operator from public master in `W/`. [see "How to read the sources"; measured here] The fact check
  added the chunked GDN kernel (`W2/`) and, from other tasks' downloads, the generic graph code (`X/`) and the CUDA
  matrix products (`N/`).
- **A7.** Strata carries a pinned copy of llama.cpp (commit 3cf03257...) and names llama.cpp/ggml among its sources;
  its dense decode kernels say they are adapted from llama.cpp's. So the two engines are not independent: where they
  agree on the math, that is one reading of the model, not two. The pinned copy is an older state than the files in
  `L/` and `W/`, though: its `qwen4exp.cpp` has 1,294 lines against 1,518 in `L/` and no MTP graph, its GDN operator
  has 327 lines against 539 and neither the replay of pending rows (I5) nor the chunked kernel (K6), and it has
  `dflash.cpp` but no `dflash2.cpp`. Sections I to K describe today's llama.cpp, not what Strata was built against.
  [`S/engine/third_party/strata-llama/UPSTREAM.md:7,197,737-738,845`; the files under
  `S/engine/third_party/strata-llama/src/models/` and `.../ggml/src/ggml-cuda/` (measured here: `wc -l`, and
  `grep -c -i mtp` and `grep -c -i "replay\|mma"` print 0); `SS/kernels/cuda/native_mmvq.cu:1-3`;
  `SD/HOW_IT_WORKS.md:67-69`; read; "with the same model graph and GDN operator" corrected, V12]
- **A8.** Strata's architecture, as far as it matters here (the first version had no such paragraph). One C++ engine
  with CUDA, AMD HIP and Apple Metal builds; the Spark build is the CUDA one (A4). It was designed for cards with less
  memory than the model: the routed experts live in an expert cache, one allocation of device memory with a table of
  which (layer, expert) is in which slot, filled from the model file; experts that are not in it are computed on the
  CPU (its cost model's defaults assume 55% of a window's distinct experts in the cache and price 480 experts on the
  CPU at 15.8 ms); the n-gram table is read from RAM or from the SSD. Decode is a loop of draft, verify window and
  commit around captured graphs (B1 to B4); prompts take a separate path with kernels of their own (D4). On the GB10
  every expert is in the cache (E1), so the CPU side has nothing to do there, and much of what Strata's documents tune
  (hit rates, CPU expert cost, the missed experts of B2) answers a problem this machine does not have.
  [`SI/core/expert_cache.hpp:91-95`; `SI/spec/controller.hpp:28-29`; `SS/program/generate.cpp:12955-12964`;
  `SD/DGX_SPARK_LINUX.md:69-78`; read; added in the fact check]

### B. Strata: the verify window and its graphs

- **B1.** A window is the last accepted token plus T-1 drafts at consecutive positions. All rows go through all
  layers in one captured graph and the head produces the pick for every row. Each kernel is either the single-token
  kernel per row or a multi-row kernel with the same per-row arithmetic, so a greedy answer is bit for bit what plain
  decoding gives. [`SI/core/verify.hpp:3-8`; read]
- **B2.** What a window costs: the dense weights once for all rows, plus the union of the rows' experts. Strata gives
  two sets of figures for that union, both for Flash-Next (10 of 512 experts per layer). (a) The experts that missed
  its GPU cache and ran on the CPU: 1.75 times one token's misses for 2 rows, 2.4 for 3, 3.05 for 4. (b) All distinct
  experts of a window, as the defaults of its cost model, taken "from the routing trace" of 23 September 2026: 1.00,
  1.70, 2.31, 2.88, 3.40, 3.89, 4.35, 4.80 times one row's experts for 1 to 8 rows (5.2 for 9). The same table prices
  the time of the dense pass for 1 to 8 rows at 1.00, 1.05, 1.30, 1.45, 1.85, 2.20, 2.60, 3.00 times a one-row pass
  (3.3 for 9): the bytes of the dense weights are read once, but the arithmetic grows with the rows. The trace itself
  is not in the repository; the engine can print the count per window width (`STRATA_ROUTE_STATS`). As a prior for our
  model, not a measurement: 8 rows would touch 4.8 x 0.527 GiB = 2.53 GiB of experts, about 0.29 GiB (1.1 ms at the
  bound) per added row instead of the worst case of 0.53 GiB (derived with L1). [`SI/core/verify.hpp:10-11,462`;
  `SI/spec/controller.hpp:12-15,25-34`; their number; "the union over all experts of a window is not documented"
  corrected, V5]
- **B3.** State in a window: K/V and indexer keys are appended for all rows; the GDN state is not touched.
  `commit(n)` then makes the first n rows permanent: it replays their GDN convolution history and recurrence from
  inputs the window stored, restores the indexer's unfinished key block from a snapshot and appends the accepted keys
  again, and sets the n-gram history. K/V cells of rejected rows stay where they are and are overwritten when those
  positions are processed again. The commit returns without waiting; the next window queues behind it and the
  drafter reads nothing it writes, so commit and draft overlap. [`SI/core/verify.hpp:13-18,324-327`; read]
- **B4.** There is one executable graph per window width (and a variant for long contexts). The first use of a width
  costs a capture of tens of milliseconds, so Strata runs one dummy window per width before it reports ready. Lookup
  windows longer than 8 rows run as two groups of 8, and each extra size is a graph of 20 to 35 MiB.
  [`SI/core/verify.hpp:685-686`; `SI/core/sm120_series.hpp:128-137`; `SD/DETAILS.md:1289`; read]
- **B5.** Three rules that Strata's graph interface states as measurements (on Strata's development machine under
  Windows, not on ours): (1) a host loop that only spins on memory never lets the work start, because the
  Windows display driver model batches submissions (5.9 million spins in 500 ms); polling an event costs 0.021 ms.
  (2) A replayed graph re-reads its input buffers but not its kernel arguments: a position, a token id or a table
  base that changes per step must be data in a device buffer. (3) Every buffer a captured kernel touches must exist
  before the capture and never move. Outside a graph it measured 10 to 22 us of driver cost per call.
  [`SI/core/graph.hpp:10-32`; their number]. Our probe: 18 us per launch, 0.44 to 0.75 us inside a graph
  [`P/AGENTS.md:66`].
- **B6.** Sampling runs outside the captured graph, so a request's temperature, top-k and seed are not frozen into
  it. [`SI/core/verify.hpp:147-149`; read]
- **B7.** Work of a layer that reads only the layer's input (the GDN gate projections, the indexer, the chain that
  prepares the attention queries) is captured on side streams as parallel branches and joined before the recurrence
  or the attention. The arithmetic is unchanged. [`SI/core/verify.hpp:677-696`; read]
- **B8.** When no expert has to be copied to the GPU during decode (the GB10's case), the list "which rows use
  which expert" is built on the device, which removes per-layer waits on the host, a copy of the plan and three
  empty launches. [`SI/core/device_hits_plan.hpp:6-12`;
  `SS/core/nv_defaults.cpp:215-217`; read]
- **B9.** A batch window holds S independent sequences. Each row reads and writes its own sequence's state; everything
  that is per row anyway (hyper-connections, dense projections, router, experts, head) runs once over the rows. By
  default every sequence has one row and no draft. The header still says "greedy only, no drafts"; the documentation
  and the code have moved on: sampled requests are drawn row by row with the same counter-based draw as a single
  request, and an opt-in switch (`--batch-mtp`) gives every slot one MTP proposal per window (two rows per slot, at
  most four slots in a window, about 50 MiB of drafter state per slot). Measured with it: +15.4% total throughput for
  two streams on two RTX 3080 with a layer split (89.2 against 77.3 tok/s, 66 to 67% of the proposals accepted), +31
  to +39% reported by owners of an RTX PRO 5000 with 2 to 4 clients, and -21.9% on two Radeon R9700 that hold every
  expert in VRAM (80.2 to 62.7 tok/s), the case closest to ours. Two more opt-in switches run the per-sequence kernels
  (block scores, top-k, attention, GDN recurrence) as one launch for all rows, with each row's state passed as data.
  [`SI/core/verify.hpp:237-248`; `SD/BATCHING.md:48-61,67-83,92,663-664,722-733`; `SS/core/verify.cpp:1490,5286`; read
  and their number; "batch windows are greedy and carry no drafts" corrected, V4]
- **B10.** Conversation cache: a request that continues a chat reads only what is new. Besides the live session Strata
  keeps up to 6 checkpoints of the recurrent state (about 118 MB each on Flash-Next), taken at the start of each
  assistant turn and every 16K prompt tokens; a prompt of 2,048 tokens or more is also checkpointed at the end of its
  system prompt. A checkpoint is used only when the new prompt starts with exactly its tokens and pictures. The oldest
  checkpoint, in practice the end of the system prompt that all chats of one client share, is never dropped. One
  detail for coding agents: Claude Code stamps its system prompt with a billing header that changes on every request,
  which would make every prefix differ; Strata's server pins the stamp so that the prompt stays the same.
  [`SD/DETAILS.md:850-855`; read; the 2,048-token rule, the kept checkpoint and the header added in the fact check]

### C. Strata: weight formats and numerics

- **C1.** Routed experts stay exactly as NVIDIA's ModelOpt stores them: blocks of 64 four-bit E2M1 codes with four
  E4M3 scales (one per 16 values), plus one FP32 scale per expert and projection. They are repacked without loss into
  one blob per expert, gate then up then down, with a 16-byte tail holding the three FP32 scales (2.76 MB per
  Flash-Next expert). [`SD/NVFP4.md:6-8,47-49,66`; read]
- **C2.** Everything else is not 16-bit where it is large: the attention projections (in llama.cpp's tensor names
  these include the GDN's q/k/v projection and its output-gate projection, `SI/core/layer.hpp:29-31`), the GDN
  output projection, the shared experts, the output head and the embedding are converted to 8-bit blocks (32 int8
  values with one FP16 scale); only the small projections (routers, the GDN's alpha and beta projections, indexer,
  n-gram and hyper-connection projections) stay BF16, and the n-gram table lives in a file of its own. In our
  checkpoint the three large GDN projections alone are 64 MiB per layer, 1.88 GiB in all, and BF16
  (`P/docs/spec/tensors-main.patterns.txt:18-19,21`). For files that carry the hyper-connection projections in 8
  bits Strata reads them as such on NVIDIA; on a Strix Halo that halved their bytes (13.29 to 7.15 MB per read), cut
  the cold read from 93.8 to 20.3 us and gave +8.4% decode on one test, with answers that differ from the BF16 read
  (94 of 250 output tokens, the first at position 60). [`SD/NVFP4.md:42-46`; `SD/QUANTS.md:165-169`;
  `SD/STRIX_HALO.md:120-123,238`; read and their number]
- **C3.** The three FP32 scales of an expert multiply the FP32 output of their own projection. Folding the down
  scale into the up projection is the same algebra, but with scales near 1e-4 the hidden values land near 1e-5, and
  an 8-bit block with an FP16 scale then falls into FP16's subnormal range: one expert was off by 2 to 12% instead
  of 1.1%. [`SD/NVFP4.md:76-83`; their number]
- **C4.** Strata feeds each projection the activation format it was validated with: 8-bit activations for the
  quantized GDN projections, BF16 for the small gate projections. Using one format for all five was a 0.66 to 1.41%
  error on the three large ones. [`SI/core/layer.hpp:29-32`; their number]
- **C5.** Precision of the expert product, measured by Strata on real rows of a prompt (layer 20, its 12 busiest
  experts): 4-bit weights with 8-bit activations 0.46% (gate/up) and 0.90% (down) error against FP64; with 4-bit
  activations 7.2% and 8.4%; dequantized to FP16 0.017% and 0.021%. First-token KL against the FP16 path over 8
  prompts: 0.0018 with 8-bit activations, 0.0080 with 4-bit, noise floor 0.00023; prompt speed 2,503, 2,904 and 1,905
  tok/s (hardware not recorded). A variant "w4a4x2" measured lower KL than 8-bit activations (0.0056 and 0.0044
  against 0.0068) at 0.74 and 0.65 of the time on an RTX 5070; the documents do not say how it works. On the GB10
  itself, with the 4-bit activations as the prompt default, 24 long prompts (1.5K to 24K tokens) moved the first-token
  distribution by a mean KL of 0.032 (largest 0.126) against the same build with the switch off, and the most likely
  token changed on 2 of 24; a 61-task suite passed 56 tasks with the switches and 52 without, with one extraction
  losing a row (616 against 621 of 642 facts), which Strata reads as "no loss we could measure". All KL figures of
  this finding compare the distribution of the first token after a prompt; that is a different measure from the KL
  over forced answer tokens of M1 and M2, and the two must not be compared. [`SD/NVFP4.md:103-123,279-290`;
  `SD/DGX_SPARK_LINUX.md:128-137`; their number; the GB10 figures added in the fact check]
- **C6.** `input_scale`: what it is, and who uses it. Our checkpoint has one F32 `input_scale` per expert projection,
  and its own configuration says what they are for: the quantization scheme of the experts lists the input activations
  as 4-bit floats in groups of 16 with a scale that is not dynamic, that is, fixed at calibration. So the checkpoint
  was made for 4-bit expert inputs (W4A4) with a stored scale. Strata's headers describe the same thing: a tensor
  `<name>.input_scale` is the calibrated scale, activations are multiplied by 1/input_scale and written as E2M1 with
  E4M3 block scales, and a checkpoint without it must not run the 4-bit activation path ("about 6x" KL). Strata's
  kernel does not do what its header says, though: the engine only checks that the tensor exists, and the FP4 prompt
  kernel computes its scales from the data: one FP32 scale per 64 activation values from their largest magnitude
  (divided by 2688, the largest value the format holds) and one E4M3 scale per 16 values. The other readers: the
  transformers model code does not mention `input_scale` (measured here: `grep -n -i input_scale T/*.py` prints
  nothing); llama.cpp's Qwen4 model file does not either
  (`grep -n -i input_scale L/src-models/qwen4exp.cpp L/src-models/models.h` prints nothing), but its converter stores
  the scale beside the repacked weight and its generic graph code hands it to the matrix product. By this project's
  NVFP4 file the CUDA back end does not read it and gives every token row a scale from its own maximum, Basalt's
  converter does not read it either, and only SGLang's W4A4 back ends use `input_scale` as stored. Basalt's prompt
  path, read here, also takes one FP32 scale per token from the data. So no quality number for 4-bit inputs in this
  file is for this checkpoint's stored scale: Strata's figures (C5) and Basalt's prompt figure (M2) are for scales
  computed at run time, and Basalt's decode figure (M2) is for "calibrated per-layer scales" of a test whose pack and
  calibration its document does not name. [`P/docs/spec/tensors-main.patterns.txt:22,26,30`;
  `M/RadixArk-Qwen4-35B-A3B-NVFP4/config.json:146-160`; `SI/quant/nvfp4_recipe.hpp:5-11`;
  `SI/prefill/nvfp4_prefill_mode.hpp:35-36`; `SS/program/generate.cpp:5135-5148`;
  `SS/prefill/moe_fp4_tc.cu:149-187,543-564`; `<ref>/web/llama-cpp-ggml/conversion_qwen.py:675-677`;
  `X/src_llama-graph.cpp:1899-1913`; `B/include/basalt/prefill/moe_fp4.hpp:1-5`;
  `B/docs/precision/qwen4-35b-a3b.md:65`; read. The CUDA back end's behaviour and Basalt's converter:
  `P/docs/spec/05-nvfp4.md`, section 8; their file. "Strata scales by the checkpoint's input_scale" and "llama.cpp's
  graph does not mention it" corrected, V19 and V14]
- **C7.** Strata's rule for what may be 4-bit: only the routed experts (and dense feed-forward weights). Embeddings,
  head, norms, routers, the GDN recurrence, the attention projections, the indexer and the hyper-connection
  projections must stay at 8 bits or more. NVIDIA's own retrained Flash-Next checkpoint follows the same split:
  experts NVFP4, attention, GDN projections, shared experts and indexer in MXFP8 (E4M3 values with one power-of-two
  scale per 32). Strata turns that MXFP8 into its int8 blocks and puts a number on the two 8-bit encodings: the int8
  form adds 0.6% RMS error on top of "MXFP8's own ~3%". A second NVIDIA checkpoint of Flash-Next is laid out like
  ours: experts NVFP4 in groups of 16, the other layers BF16, the n-gram table FP8.
  [`SI/quant/nvfp4_recipe.hpp:5-6,54-80`; `SD/NVFP4.md:21,198-204`; read and their number; the longer list and the
  error figures added in the fact check]
- **C8.** Quality of an NVFP4 pack (GPTQ, Flash-Next) against an 8-bit model over 4,995 forced tokens: same top
  token 92.1%, mean KL 0.070. Skipping low-ranked experts ("route tail skip") dropped that to 88.6% and 0.118.
  [`SD/NVFP4.md:250-258`; their number]

### D. Strata on Blackwell: instructions and kernel structure

- **D1.** Decode of NVFP4 experts, default path: the E2M1 codes and E4M3 scales are decoded in software and multiplied
  with 8-bit activation blocks as integer dot products; a row is computed by a group of 8 or 16 lanes of a warp; each
  weight block is decoded once for all rows of the window that use the expert. On discrete cards this ran 64 distinct
  experts at 89% of the card's memory bandwidth with one row per expert, 88% with two, 79% with four (RTX 5070: 0.294,
  0.298, 0.335 ms). [`SD/NVFP4.md:176-178,267-277`; `SS/kernels/cuda/iq_kernels.cu:659-674,1762-1766,1809-1812`; read
  and their number]
- **D2.** A tensor-core kernel for the same job exists and is off unless asked for. It uses the int8 instruction
  `mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32`: twice an E2M1 value is one of 0, 1, 2, 3, 4, 6, 8, 12 with a
  sign, so the weights become exact int8 by byte permutes, without a table; one warp computes 16 output rows for up
  to 8 rows of the window in one pass; gate, up, SwiGLU and the re-quantization of the hidden are one kernel, down
  the second. The source gives the reason it is opt-in: the plain kernels are "3-6x faster" at 1 to 4 rows per
  expert. It is only tried for two or more rows, because one row would fill one of the instruction's eight columns.
  [`SS/kernels/cuda/nvfp4_decode_sm120.cu:6-14,392-396`; `SS/kernels/cuda/iq_kernels.cu:7092-7095`; read]
- **D3.** Dense matrices in decode: integer dot products over several columns (adapted from llama.cpp), weights
  decoded once for all rows. An int8 tensor-core path (`m16n8k32`, `m16n8k16`) takes over only from 9 rows up to 16,
  for matrices of at least 1024 output rows (9 is the default in the code; a comment beside it says 3).
  [`SS/kernels/cuda/native_mmvq.cu:1-3,3768-3781`; `SS/kernels/cuda/dense_i8_tc.cu:1-12`; read]
- **D4.** Prompts are where the Blackwell-only instructions are used: experts on
  `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3` (FP4 weights
  times FP4 activations with block scales), FP8 experts on `kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32 ...
  e4m3.e4m3.f32.ue8m0`, and dense prompt products through cuBLASLt in MXFP8. The FP4 expert kernel loads the 36-byte
  blocks as eight consecutive words on eight consecutive lanes, makes one pass over 64 routed rows per tile, fetches
  weights into registers one step ahead while the instruction runs, and schedules tiles from a persistent kernel.
  [`SS/prefill/moe_fp4_tc.cu:1-15`; `SS/prefill/moe_fp8_mxf_tc.cu:9`; `SS/prefill/dense_fp4_tc.cu:7`;
  `SS/prefill/gemm_mxfp8.cuh:1-9`; read]
- **D5.** The GB10's own measured defaults: hyper-connection up projection and mix in one kernel (the hyper-connection
  read is about 13% of a decode round there; 1.054x decode); input-only work on graph branches (+6.68% on fixed-work
  decode); a draft window chosen by cost (1.047x); the FP4 instruction with 4-bit activations for prompt experts,
  their scales computed from the data (C6; NVFP4 prompts +16%); fused prompt kernels (prompt 1.12 to 1.15x). Also on:
  the hyper-connection down projection with its thread blocks split by window row, two rows of the window per row of
  blocks (the variant for parts with fewer than 80 SMs). Caution: the two decode figures did not repeat. In Strata's
  later check of the whole table (27 October 2026, four samples a cell) prompts were 1.20 to 1.24 times faster with
  the table, but decode did not change (0.996x on IQ3_S, 1.02x on NVFP4), and the page says that the first run had
  measured +5% each for the two decode switches (the fused read and the cost-chosen window) and that "this check did
  not see it". With 8 parallel slots those two switches cost about 3.5% each. [`SS/core/nv_defaults.cpp:181-213`;
  `SD/DGX_SPARK_LINUX.md:96-98,112-117,139-141`; `SI/core/sm120_series.hpp:10-11,88`; their number; the caution added,
  V10]
- **D6.** For long contexts Strata has thread-block-cluster kernels (sm_90 and newer) for the block scores and the
  greedy pick: on an RTX 5070 decode at 128K context went from 64.5 to 76.4 tok/s. A scores kernel that keeps up to
  4 queries in registers cut the cost per extra row from 18 to 6 us at 131K context on an RTX 2080 Ti.
  [`SD/DETAILS.md:1635`; `SD/QSAROWS.md:46-53`; their number]
- **D7.** An exact two-stage output head exists and is opt-in. At load every row of the 8-bit head is split without
  loss into its high 4 bits, its low 4 bits and one number per row, the length of the low part as a vector. Stage 1
  streams only the high 4 bits and the scales on int8 tensor cores for all rows of the window. For every vocabulary
  row that gives an approximate score and an error bound (the row's stored length times the length of the hidden
  vector); the kernel keeps a running lower bound of the best score and lists every row whose upper bound reaches it.
  Stage 2 filters the list against the final bound and computes the exact dot product only for the survivors,
  "typically 1..16 rows per token". The result is the exact greedy pick; it serves an argmax only, not a top k. The
  source gives two reasons for leaving it off: about 400 MiB more memory (Strata keeps the planes beside the head),
  and spikes in the number of survivors on activations with outliers. No speed is documented, and the header still
  says it is on by default. [`SI/kernels/vhead_bitplane.hpp:6-15,28-29`; `SS/kernels/cuda/vhead_bitplane.cu:670-677`;
  read; "an upper bound per tile of 16 rows" restated, V16]
- **D8.** Kernels may be launched so that they start before the previous one ends and load weights while they wait
  for it (programmatic dependent launch); inside a captured graph this is allowed only between two kernel nodes.
  [`SI/kernels/pdl.hpp:3-18`; read]. Result on the GB10: finding H1.
- **D9.** Toolchain hazards Strata hit: CUDA 13.2.0 and 13.2.1 miscompiled its engine for sm_120 (fixed in 13.2.2),
  and one prompt kernel faults on compute capability 12.0 when built with CUDA 12.8.
  [`S/engine/spark/build_engine.sh:41-42`; `SI/core/sm120_series.hpp:44-48`; read]

### E. Strata on machines whose GPU memory is the system RAM

- **E1.** On the GB10 the GPU's and the CPU's memory are the same 121.6 GB. What the GPU reads is the expert cache:
  one allocation of device memory that holds all 24,576 experts (46.84 GiB for IQ3_S, 63.29 GiB for NVFP4), filled at
  start from the mapped model file. The mapping only saves a second copy in the process's own RAM (that is the
  documentation's "there is one copy"). The file's pages that the start read are, in the code's words, "a second copy
  of the cache's bytes" in the page cache; on Linux CUDA counts only memory that is free, not memory the kernel could
  reclaim, so with those pages kept a second CUDA program found about 1 GiB. The engine therefore gives the pages back
  after the start, with a Linux call; the source notes that "Windows has no page drop". About 1 GiB is free after
  start. [`SD/DGX_SPARK_LINUX.md:42,69-78`; `SI/core/expert_cache.hpp:75-80,91-95`;
  `SS/program/generate.cpp:12955-12963`; `SI/core/expert_source.hpp:944-953`; read; "its pages are what the GPU's
  expert cache uses" corrected, V2]
- **E2.** Memory pressure is fatal for speed there. The 51.2 GB n-gram table of the NVFP4 pack did not fit beside
  the page cache of the 68 GB expert file; locking it in RAM gave 137 tok/s on a 4K prompt and 26 tok/s decode,
  against 1,252 and 39 with the table left on the SSD. [`SD/DGX_SPARK_LINUX.md:80-81`; their number]
- **E3.** Two sizing rules exist for devices whose GPU memory is the system RAM, and they are different rules. For the
  GB10 (Linux, where CUDA reports the device as integrated) the free device memory is taken as the RAM the OS reports
  as available less 6 GiB for the OS and the engine's host side, because CUDA's own figure leaves out the reclaimable
  page cache. For AMD integrated GPUs the automatic cache size is the smaller of "free GPU memory" and "RAM available
  less a reserve for the desktop" (the larger of 8 GiB and 8% of RAM). Both exist because the two figures describe one
  pool. [`SI/core/expert_cache.hpp:75-80`; `SS/core/expert_cache.cpp:115-150`; `SI/core/uma_cache.hpp:3-8,16-17`;
  read; the first version gave the AMD rule as the rule, V6]
- **E4.** Windows limits page-locked memory. On an AMD Strix Halo under Windows, starts with 25.75 and 28.1 GiB of
  page-locked memory failed (the OS gave no more), starts with 22.75 GiB worked; Strata calls this one bracket, not
  a derived limit. An earlier Windows build there lost speed because the pinned expert copy used up the graphics
  memory budget (decode fell to 28 tok/s). [`SI/core/uma_cache.hpp:45-51`; `SD/STRIX_HALO_WINDOWS.md:86-87`;
  their number, other vendor's driver]
- **E5.** The same chip under two operating systems gave opposite answers on concurrency: the shared expert on a
  second stream beside the routed experts gained 1.8% and 6.7% decode under Linux and lost under Windows (43.2 to
  43.9 tok/s with it, 46.0 to 48.3 without, three starts each). [`SD/STRIX_HALO.md:118,231`;
  `SD/STRIX_HALO_WINDOWS.md:89-100`; their number]
- **E6.** On the GB10 a prompt chunk of 32,768 tokens was 2 to 6% faster than the automatic 8,192.
  [`SD/DGX_SPARK_LINUX.md:43`; their number]
- **E7.** What this means for placing weights here. Strata's GB10 arrangement is "one device allocation, filled once,
  file pages given back" (E1); it does not have the GPU read the file's pages in place, as the first version said. Our
  probe agrees with that arrangement: this GPU cannot read pageable memory, reads pinned and mapped RAM at 242 GB/s
  and its own allocations at 272 GB/s (`P/AGENTS.md:64-65`), so weights in page-locked host memory would be read 11%
  slower (242 / 272) and would need the pages locked (E4: Windows refused 25.75 GiB on another machine; whether it
  would lock the checkpoint's 43.6 GiB here is not known). So the one copy of every weight belongs in a device
  allocation filled once from disk. Two things follow for the loader, because Strata's way of giving cached pages back
  does not exist on Windows (E1): read the checkpoint with unbuffered file reads, so that no second copy enters the
  file cache at all (Strata measured unbuffered reads on NTFS at 10.4 GB/s against 3.4 GB/s through a mapping), and
  let the load test show that the memory in use after the load is the model once, not twice (E2 shows what a pool that
  does not fit costs). [derived from E1, E2, E4 and `P/AGENTS.md:41,64-65`; `SI/core/expert_source.hpp:940-941`; the
  premise corrected and the loader notes added, V2]

### F. Strata: speculative decoding

- **F1.** The MTP draft layer is the model's own extra layer (one attention layer with experts). Its cell i takes the
  main model's final multi-stream residual at position i and the token at i+1, predicts the token at i+2, and its own
  residual feeds the next draft step. Strata measured that it accepts 0.89, 0.86 and 0.85 of greedy drafts at steps 1
  to 3 on Flash-Next. Setup's default is a window of 4 tokens, that is up to 3 drafts, with a confidence floor of 0.5
  (the option counts the window's tokens, the last accepted one included); one pass then yields 2.4 to 3.2 tokens, 1.6
  to 1.8 times the speed without drafts. The acceptance depends on text and pack: the same kind of layer accepted 0.60
  to 0.63 of its drafts on the GB10 (F3), 66 to 67% of its proposals in the two-stream test of B9, and 88.7% over 225
  test requests as a 2-bit draft layer for NVIDIA's retrained checkpoint. None of these figures is for our model's MTP
  layer. [`SI/core/mtp.hpp:3-11`; `SD/DETAILS.md:382`; `SS/program/generate.cpp:5097`; `SD/HOW_IT_WORKS.md:39-44`;
  `SD/DGX_SPARK_LINUX.md:45`; `SD/BATCHING.md:76`; `SD/NVFP4.md:204`; their number; the spread of the acceptance
  figures added in the fact check]
- **F2.** MTP against DFlash 2: on the GB10 "a DFlash2 drafter is slower here than the MTP drafter (37 against 45
  tok/s) and is not used". On desktop Blackwell cards with 15 GB or more, DFlash 2 windows of 8 rows instead of 6
  gained 10.5% on a 5K prompt and 89% on a review of an 8K document at temperature 0.7; the GB10 and 12 GB cards are
  capped at 6, and on 12 GB cards the MTP layer was faster in most measurements. In release 0.2.3 the launcher's
  automatic choice was MTP, "because no card has shown DFlash2 winning everywhere yet". All of this is Flash-Next;
  what is known for our own model is in I8 and M3 and points the other way. [`SD/DGX_SPARK_LINUX.md:192-193`;
  `SI/core/draft_cap.hpp:11-13,21-27,34`; `SD/release-notes-0.2.3.md:7`; their number]
- **F3.** The draft side is loose on purpose, because the window decides every token: the draft layer's large
  projections run in 8 bits, or as 4-bit copies (+3.5% decode on the GB10); its attention is dense over all its cells
  instead of the sparse selection, so speculative cells never touch indexer state; its head covers only a subset of
  the vocabulary (an English and code subset: +3.1% decode on English prompts on the GB10, about 110 MiB less memory);
  one norm per stream instead of one norm over all four raised acceptance from 0.60 to 0.63 (+4.3% decode). A subset
  that lacks the script of the text is expensive, not harmless: on an RTX PRO 5000 Russian went from 180.0 to 227.6
  tok/s with a subset that has Cyrillic, and Chinese from 238.4 to 199.2 with one that lacks Chinese.
  [`SI/core/mtp.hpp:13-19,68-78`; `SD/DGX_SPARK_LINUX.md:44-48`; `SD/DETAILS.md:383`; their number; the figures by
  language added in the fact check]
- **F4.** Cost-aware window: the chain is drafted one step at a time. After each step Strata computes the expected
  tokens of the window so far (1 plus the running products of the acceptance it has measured for drafts of that
  probability) and divides by the measured round time of that width; it drafts on only while a wider window could
  still beat the best so far. Round times are learned per width and per context-length bucket. On the GB10: 1.047x
  decode. That 1.047x is the first run's figure, which Strata's later check did not see again (D5). The policy also
  has a cost that Strata documents: a window chosen from measured round times can differ from run to run, and since a
  different window is a different batch for the verifier, two runs can then print different tokens. Strata therefore
  offers a fixed cost table (trimmed means of one learning stretch; the running average had moved 5 to 20% between
  requests of one run) and found that a cost error of 2% was enough to flip the choice between windows of 4 and 5 rows
  and make JSON output 5 to 6% slower. [`SI/spec/draft_policy.hpp:21-26,154,195-200,240-252,287-292`;
  `SS/core/nv_defaults.cpp:202-205`; `SD/DGX_SPARK_LINUX.md:96-98`; their number; repeatability added in the fact
  check, the caution is V10]
- **F5.** Lookup drafts: the suffix drafter proposes the tokens that followed the longest earlier occurrence of the
  current suffix. It indexes every trigram of prompt and output with its 4 most recent positions (about 20 bytes per
  token), extends matches backwards, needs no GPU and costs microseconds. Taken whenever it proposed more than the MTP
  layer, it lost 2 to 8% on ordinary text, because a long window costs much more than the usual 3 to 4 rows; so a
  policy compares expected committed tokens per millisecond, with one acceptance rate per bucket of match length. With
  windows of up to 12 rows, file rewrites and edit turns decode 11 to 14% faster (RTX A6000) while ordinary prose and
  code stay within 1%; 16 rows gain 1 to 3 points more on rewrites and cost 3 to 4% on some prose. The 12-row default
  holds only for the MTP layer with one conversation on one GPU (not with DFlash 2, batch windows or a layer split); a
  build compiled for wider windows gained less (+7 to +9%). With a long match Strata can skip that round's DFlash 2
  draft (1.2 ms on an RTX PRO 5000) instead of throwing it away; on CUDA builds that skip is off "until measured".
  [`SI/spec/suffix_drafter.hpp:3-10,21`; `SI/spec/draft_policy.hpp:3-15`; `SD/DETAILS.md:1289`;
  `SI/spec/window_rule.hpp:40-49`; their number; the conditions of the default added in the fact check]
- **F6.** Strata's DFlash 2: per accepted row the taps of five target layers (the mean of the four streams) go through
  one projection and then through every drafter layer's K and V projections into a ring of 2,048 positions. A block is
  the anchor token plus 7 masks; the selector takes the head's top 16 per row and scores candidate against previous
  pick. The ring holds committed rows only and the block's own keys stay outside it, so a rejected draft leaves
  nothing to undo. One graph per number of new context rows (1 to 8) holds the context update and the block. The
  drafter's head covers only its draft vocabulary (F3). A DFlash 2 window can be cut in two ways, both off unless set:
  at the first draft whose own probability is below a floor (`--spec-min-p`), or where the product of the
  probabilities so far falls below a floor (`--draft-conf`; the measured settings are 0.55 on an RTX PRO 5000 and 0.35
  on an AMD chip with integrated graphics). [`SI/core/dflash2.hpp:3-16,39-42`; `SI/spec/window_rule.hpp:25-26,57-71`;
  `SI/core/draft_cap.hpp:21-33`; read and their number; the cut rules added in the fact check]
- **F7.** Sampled requests: a draft is kept only when it equals the token the target samples for that row, and the
  target's draw depends on seed and position alone, so drafts never change the text. Two refinements exist and are
  off: the drafter samples with the random number the target will use, and rejection sampling against the drafter's
  distribution. On an RTX 3060 both were inside the run-to-run spread (median tok/s at temperature 0.3 / 0.7 / 1.0:
  default 42.4 / 43.2 / 43.3, coupled 40.6 / 42.4 / 43.3, rejection 41.0 / 42.6 / 42.6); one AMD machine gained 9% at
  temperature 1.0. [`SI/core/coupled_draft.hpp:3-12`; `SI/core/spec_prob.hpp:3-9`; `SD/DETAILS.md:1738-1739`;
  their number]

### G. Strata: measured speeds (all on Flash-Next, the bigger model)

- **G1.** One DGX Spark (GB10), 27 October 2026, 64K context, 256-token answers, MTP drafts. IQ3_S: prompt 1,296 /
  1,680 / 1,735 tok/s at 4K / 16K / 32K, decode 45.5 / 46.5 / 46.5 tok/s. NVFP4: prompt 1,408 / 1,670 / 1,698,
  decode 42.8 / 40.5 / 40.1. The GB10 defaults made prompts 1.20 to 1.24 times faster and did not change decode in
  that check (0.996x and 1.02x). [`SD/DGX_SPARK_LINUX.md:85-98`; their number]
- **G2.** GB10, several chats at once, IQ3_S, total tok/s over all clients: 35.6 with 8 clients, 41.7 with 16, 47.3
  with 32 at 4 slots; 54.2 at 8 slots. Batching added little there. [`SD/DGX_SPARK_LINUX.md:100-103`; their number]
- **G3.** RTX PRO 5000 72 GB (110 SMs). NVIDIA's retrained NVFP4 checkpoint: decode 159 tok/s (137 to 216), prompt
  3,981 / 4,813 / 4,916 tok/s, an agent session 151 tok/s. IQ3_S with the switch set for compute capability 12.0:
  story 168.8 to 192.0 tok/s, code 224.6 to 260.0, after an 8K document 186.6 to 211.9; a verify round of 4 rows 13.70
  to 11.80 ms (13.70 to 12.23 ms for the bit-identical kernel switches alone). [`SD/NVFP4.md:212-219`;
  `SD/DETAILS.md:1722`; `SI/core/sm120_series.hpp:4-5`; their number]
- **G4.** RTX PRO 6000 96 GB, IQ3_S, batch windows: one request 179 tok/s; four at once 268, and 312 with one launch
  for all rows; eight at once 308 and 375. The window costs 12.2 ms for 4 rows and 19.9 ms for 8 with the one-launch
  switches, about 1.7 to 1.9 ms per added row; without them 14.3 and 24.6 ms, 2.4 ms per added row.
  [`SD/BATCHING.md:743-757`; their number]
- **G5.** Where a decode window goes, measured on a Radeon R9700 with Unsloth's UD-Q4_K_XL file (2.0 tokens per
  window, 34.3 ms per window). The bandwidth bound of the bytes a window must read is about 12.5 ms. Bound against
  measured: routed experts 4.2 / 6.0 ms, dense 8-bit projections 4.4 / 7.2, hyper-connections 1.0 / 4.0, router and
  shared expert 0.8 / 3.7, head 1.05 / 1.26, plus 5.8 ms for the MTP draft. Decode runs at 35 to 40% of the bound
  for every file; the large kernels are near their bandwidth, and "the rest is the per-window latency of the small
  kernels and the draft". [`SD/QUANTS.md:106-113`; their number]
- **G6.** Strata's verdict on the GB10: decode "is limited by the GPU's work, about 930 kernel launches per token.
  No configuration switch measured here moved it more than a few percent." [`SD/DGX_SPARK_LINUX.md:192-193`;
  their number]
- **G7.** A micro-benchmark is not the engine. Staging a group's activations in shared memory cut the expert
  gate/up kernel by 11 to 23% and gave +1.1% end to end, because the expert kernels are about 20% of the stage. The
  same trick for the down projection was 0.78x in the micro-benchmark and about 10% slower in the engine.
  [`SD/EXPERTDEC.md:34-37,98-108`; their number]
- **G8.** Noise in speed numbers: the answer text alone moves output speed by several percent; learned round costs
  moved 5 to 20% between requests while whole-run means agreed within 0.3 to 1.8%; on one Apple machine a GPU busy
  for more than about 7 s ran slower, unevenly by window size. Strata's comparisons therefore use interleaved pairs
  and benches with forced tokens and forced window sizes. [`SD/DETAILS.md:74-75`; `SI/spec/draft_policy.hpp:21-26,39-42`;
  `SD/EXPERTDEC.md:105-106`; their number]

### H. Strata: tried and rejected, or left off

- **H1.** On a GB10 (IQ3_S, every expert resident, DFlash 2 with windows of 6 tokens, three paired rounds; change
  in decode for chat / code / JSON / agent turn): gate/up, SwiGLU and re-quantization in one launch -0.2 / -1.0 /
  0.0 / +0.1%; two variants of the hyper-connection up projection between -0.7 and -0.1%; unrolled small kernels
  +0.1 / -0.9 / +0.2 / 0.0%; dependent launch (D8) +0.1 / -0.6 / 0.0 / +0.3%. All inside the 0.2 to 1% scatter, all
  left off. Kept: a decode-attention variant (+0.3 to +1.2%) and the hyper-connection down projection in the layout
  of D5 (-0.1 to +1.1%). [`SI/core/sm120_series.hpp:83-101`; their number]
- **H2.** Software prefetch into L2 as a default on compute capability 12.0 regressed decode by 8 to 12% on three
  RTX 50 setups and went back to opt-in. [`SS/core/nv_defaults.cpp:112-113`; their number]
- **H3.** Tensor cores for expert rows at 1 to 4 rows per expert (D2) and for dense matrices below 9 rows (D3).
- **H4.** The GDN recurrence of a prompt in chunks of 32 tokens: 1.8x on the recurrence on an RTX 5090, but 0.87x on a
  48-SM RTX 5070 and 0.73x on a 28-SM card, prompt time 1.00 to 1.01x. Off below 128 SMs. On an AMD chip with
  integrated graphics a 16-token variant made the recurrence 1.6 times faster and the whole prompt only 1.4 to 2.1%,
  which bounds what a faster recurrence can give. This is Strata's kernel and Strata's result; llama.cpp has a
  different chunked kernel that its authors enabled for the GB10 (K6), so for our chip the question is open.
  [`SD/DETAILS.md:1277,1730`; their number; the last two sentences added, V11]
- **H5.** Shortcuts that change answers and were dropped for it: skipping low-ranked experts (x1.29 decode on an RTX
  5090, but for NVFP4 it "moves the answers by more than the quantization itself"; off since 0.2.17); routing biased
  towards experts already on the GPU (repetition loops and weaker agent results); building only the state of the late
  layers for long prompts (prompt +11 to +28%, lost facts and agent tasks at the wider setting, and decode 11% slower
  afterwards on a fast card because fewer drafts were accepted); and, on another model (Inkling 2), converting the
  trunk's weights to FP8 in place with no other copy kept (tool calls 6 of 26 against 23 of 26), while the same FP8 as
  a separate copy beside the original weights is that model's default on an RTX 5090. The last one is a warning for
  idea 2. [`SD/DETAILS.md:1230-1249`; `SD/NVFP4.md:71-72`; `SI/core/sm120_series.hpp:110-114`; `SD/KVA.md:3-8,18-38`;
  `SD/INKLING_SM120.md:12,32`; their number; the last item restated, V15]
- **H6.** A DFlash 2 window gate calibrated from per-row costs: removed, 2.7 to 4.9% slower.
  [`SI/spec/window_rule.hpp:73`; their number]
- **H7.** Lookup drafts taken blindly (-2 to -8%) and 16-row lookup windows on prose (-3 to -4%): F5. Coupled and
  rejection sampling: F7. Locking a large table in RAM on unified memory: E2. A second stream for the shared expert
  under Windows: E5. Drafts in batch windows where every expert is in memory (-21.9%): B9.
- **H8.** A per-row gather for the experts' input quantization: no gain. [`SD/DETAILS.md:1317`; their number]

### I. llama.cpp: how DFlash 2 is driven

- **I1.** Draft length. The drafter's input is the last accepted token followed by mask tokens; denoising in place
  gives at most block size - 1 drafts, so the draft length is clamped to 7 for our drafter (block size 8). The general
  defaults are 3 drafts, no minimum length, no probability cut (`p_min` 0), the greedy path, rejection sampling off; a
  server has to be started with 7 to get them. On this machine it was started with 4 (I8).
  [`L/common/speculative.cpp:1016`; `W/docs_speculative.md:75,97`; `W/common_common.h:345-354`;
  `M/RadixArk-Qwen4-35B-A3B-Dflash2/config.json:50-69`; read]
- **I2.** Context. The drafter never runs its layers over context tokens. After every target batch (prompt chunks and
  verify batches alike) the inputs of five target layers, averaged over the four streams, are taken for every row
  (from the target's device buffer when possible), fused by one projection and a norm, and projected by every drafter
  layer to K and V at the same positions in the drafter's cache. Which layers: llama.cpp's converter stores the
  drafter's configured ids plus one, so for our drafter the taps are the inputs of layers 20, 24, 28, 32 and 36, that
  is the residual after layers 19, 23, 27, 31 and 35 (counted from 0), each of them a full-attention layer. The
  drafter's cache is a sliding window of 2,048 positions. Inside the block the attention is causal for our drafter:
  its configuration says so, the converter writes that into the file, and llama.cpp's default without the key is not
  causal. Basalt takes a different vector at the same layers (K7).
  [`L/common/speculative.cpp:1005,1010,1055-1063,1140,1173-1270`; `L/src-models/qwen4exp.cpp:344-356`;
  `L/src-models/dflash.cpp:207-218,348-386`; `W/tools_server_server-context.cpp:4737`;
  `<ref>/web/llama-cpp-ggml/conversion_qwen.py:986-992` (llama.cpp's converter, downloaded by another
  task); `M/RadixArk-Qwen4-35B-A3B-Dflash2/config.json:55-61`; `M/RadixArk-Qwen4-35B-A3B-NVFP4/config.json:14,27-31`;
  `M/RadixArk-Qwen4-35B-A3B-Dflash2/config.json:17,25-26`;
  `<ref>/web/llama-cpp-ggml/conversion_qwen.py:994-1007`; read; the window and the causal block added
  in the fact check]
- **I3.** One round: the drafter decodes one batch that holds the block of every drafting sequence; the block's
  cells are then removed from the drafter's cache again; the target decodes one batch made of the last sampled token
  and all drafts, with logits for every row; then acceptance. [`L/common/speculative.cpp:1668-1696`;
  `W/tools_server_server-context.cpp:631-684,3911-3936,4896-4934`; read]
- **I4.** Path and acceptance. For every block position the selector takes the 16 candidates with the highest head
  logits and scores each against the previous pick (two codebook rows and a projection of the hidden state, plus the
  candidate's own logit; position 1 is scored against the anchor token). The device hands back, per row, 16 ids and 16
  x 16 scores, and the CPU walks them left to right, greedily: at each position it takes the best of the 16 scores in
  the row of the previous pick. `p_min` cuts the draft at the first step whose probability (a softmax over the 16
  scores) is below it. Acceptance: the target's sampler is applied to the rows in order, and a draft is accepted while
  the sampled token equals it; the first sample that differs is itself the next token, so a round always yields at
  least one token; nothing is accepted after an end-of-generation token. With the probabilistic option and a
  temperature above 0 the draft is sampled and verified by rejection sampling. [`L/src-models/dflash2.cpp:118-213`;
  `L/common/speculative.cpp:1630-1790`; `W/common_sampling.cpp:698-729,742-848`;
  `W/tools_server_server-context.cpp:595-598,4920`; read]
- **I5.** What is recomputed after a rejection, usual path: nothing but the recurrence of the accepted rows. The
  positions after the last accepted token are removed from target and drafter memory in one call; attention cells are
  simply dropped. For the recurrent layers llama.cpp keeps one committed state per sequence plus the inputs of the
  last batch (keys, values, gates, betas) when that batch had between 2 and n_rs_seq + 1 rows. The next batch's GDN
  operator first replays the pending rows that survived, writes that state as the committed one, and then runs its own
  rows; the replay loop is written as the same update as the first run without the output, and the source's stated aim
  is a state that matches bit for bit (the words stand in the comment of the kernel's per-key-gate variant; the
  scalar-gate path our model takes has the same form). For batches of 64 tokens or more the chunked kernel of K6 takes
  over; it does not replay, so the per-token kernel first applies the pending rows. n_rs_seq is set to the draft
  length the server was started with (the value as given, before the clamp of I1; 4 on this machine, I8) when a model
  drafter is used. [`W/tools_server_server-context.cpp:5013`; `L/src-models/delta-net-base.cpp:127-135,226-228`;
  `W/ggml_src_ggml-cuda_gated_delta_net.cu:9-19,95-131,212,489-507`; `W/src_llama-memory-recurrent.cpp:107-134`;
  `W/common_common.h:418-429`; read; n_rs_seq made exact, V18]
- **I6.** The expensive path: when the memory can only drop whole sequences, or a draft is longer than n_rs_seq, the
  server saves a checkpoint of the target before the verify batch. On partial acceptance it restores target and
  drafter, cuts the draft to the accepted tokens and decodes those a second time. The open work that a comment in the
  source names is a different one: restoring the draft context and re-evaluating the drafted tokens in the drafter
  after every batch. Nothing there promises to remove the target's second decode.
  [`W/tools_server_server-context.cpp:72-95,3925,3938-3958,4731-4733,4940-4972`; read; the comment's subject
  corrected, V13]
- **I7.** Benchmark mode: the server can replace verification by drawn decisions, from per-position acceptance
  rates or from a target mean accepted length. The text is then not valid model output; the point is to measure
  speed at a chosen acceptance. [`W/docs_speculative.md:278-285`; `W/tools_server_server-context.cpp:97-134`; read]
- **I8.** How llama.cpp ran this model on this machine before this project. The scripts are still there; the model
  files are not (open question 9). Unsloth's UD-Q6_K_XL file, the drafter as a Q8_0 GGUF of 0.4 GB,
  `--spec-type draft-dflash2 --spec-draft-n-max 4`, K/V cache in 8 bits, flash attention, 512K context. The owner's
  notes record three measurements. A draft length of 4 "beat 3, 6 and 8 on every test" (8 runs as 7, I1). DFlash 2 was
  the fastest drafter for one request at a time (81 tok/s on new code, 101 on a file rewrite; the model's own MTP
  layer 80 on average) and slower with four requests at once (156 tok/s in total against 175 with the MTP layer). The
  8-bit K/V cache saved 6.4 GB at 512K at the same speed. So here n_rs_seq was 4, a lookup draft longer than 4 tokens
  would have taken the checkpoint path (J4), and under llama.cpp's costs four drafts were the optimum although the
  drafter offers seven. [`Q/start-llama.ps1:6-14,19,58-68`; `Q/README.md:80,94`; `P/AGENTS.md:70`; measured on this
  machine earlier by its owner and recorded as comments, not repeated here; added in the fact check]

### J. llama.cpp: drafts without a model

- **J1.** Five sources exist: the last matching n-gram with the tokens that followed it; a hash map of the context's
  n-grams with a minimum number of hits; a variant that tracks up to four continuations per key; a hash from the last
  n tokens to the next token, shared by all slots and chained to drafts of variable length; and n-gram statistics
  that can be loaded from files. [`W/docs_speculative.md:180-266`; `L/common/speculative.cpp:2458-2878`; read]
- **J2.** Their defaults are long: the shared hash matches 24 tokens and drafts 48 to 64; the map uses keys of 12
  and continuations of 48. The documentation notes "MoEs require long drafts" and advises against small n.
  [`W/common_common.h:376-387`; `W/docs_speculative.md:244-249`; read]
- **J3.** Drafters are tried in a fixed order, n-gram sources before model drafters, and the first one that returns
  a draft wins: "If a draft model is combined with a draftless decoding the draftless decoding has higher
  precedence." There is no cost model. [`L/common/speculative.cpp:3320-3360,3564-3652`; `W/docs_speculative.md:270`;
  read]
- **J4.** On this model a lookup draft of 48 to 64 tokens is longer than n_rs_seq (the draft length the server was
  started with: at most 7 with DFlash 2, 4 on this machine, I8), so it takes the checkpoint path of I6: a partly
  accepted long draft is decoded twice. [derived from I5, I6 and `W/common_common.h:376-387,418-429`; wording made
  exact, V18]

### K. llama.cpp: shortcuts in its Qwen4 graph

- **K1.** Projections that share an input are computed as one product. Three of these are merges the converter makes
  (the loader falls back to the separate tensors when a file has no merged one): the hyper-connection down projection
  with the inject weights, the GDN's q/k/v projection with its output-gate projection, and the GDN's beta with alpha.
  The fourth is not a merge: in full attention the checkpoint itself stores query and gate as one matrix
  (`self_attn.q_proj`, 8192 x 2048: per head 256 query values, then 256 gate values), and the gate is a vector, not
  one number per head: its sigmoid multiplies the attention output element by element before the output projection.
  [`L/src-models/qwen4exp.cpp:240-289`; `T/modeling_qwen4_moe.py:1414,1442-1445,1489`;
  `P/docs/spec/tensors-main.patterns.txt:61`; read; "merged by the converter" and "a per-head gate" corrected, V7]
- **K2.** Norm gains are stored as 1 + w by the converter, the 1/streams scale is applied once before the split, and
  gate and mean over the streams are one fused operation. There is no separate output norm: the final mixer does
  that job. [`L/src-models/qwen4exp.cpp:188-196,359-429`; read]
- **K3.** Last-layer crop: after the attention half of the last layer, rows that produce no output are dropped
  before everything that is per row (hyper-connection combine, experts, head). While a prompt is read that is every
  row but the last. [`L/src-models/qwen4exp.cpp:535-543`; read]
- **K4.** Sparse attention is written as a mask. Each cache row holds the raw key and a pooled key; only blocks
  completed in this batch are pooled (mean of the 4 cells, norm, rotation at the first member's position); a block's
  score is the sum over the 4 indexer heads of the rectified dot products; the best min(blocks, 512) blocks and the
  unfinished tail are kept; the selection then becomes a minus-infinity mask over all cells and attention runs densely
  over the whole cache. A TODO notes the large buffer this needs. llama.cpp's attention cost therefore grows with the
  context, where the model's own cost need not. [`L/src-models/qwen4exp.cpp:823-941,943-1002,919`; read; the TODO's
  line corrected, V17]
- **K5.** The n-gram table: the hash is computed on the host, an end-of-sequence token resets the window, rows are
  fetched ahead; an FP8 table keeps the checkpoint's bytes and its scale is applied after the gather.
  [`L/src-models/qwen4exp.cpp:213-224,1293-1389`; read]
- **K6.** The GDN operator on CUDA has two kernels. (1) The per-token kernel stores the state transposed so that a
  column is contiguous, gives each state column to a group of lanes of a warp, and does per column and row the key dot
  product, the delta, the fused state update and the output dot product; the replay of pending rows (I5) runs in the
  same kernel. (2) For batches of 64 tokens or more, that is prompts, master has a chunked tensor-core kernel. It
  advances 16 tokens per step, keeps the recurrent state in FP32 and feeds the tensor cores BF16 operands split into a
  high part and a remainder, with both first-order remainder terms kept in every product. It runs only where its
  authors benchmarked it: the source lists four architectures, among them compute capability 12.1, which it names GB10
  and which is our chip's; and only for a scalar gate, 16 key heads, 16 to 64 value heads and a head width of 128,
  which our model has (16, 32, 128). With 32 heads on 48 SMs it takes the path with one thread block per head. The
  chunked kernel does not replay pending rows; the per-token kernel applies them first. A comment in the per-token
  file still asks for a chunked kernel and is out of date. Against the older model's GDN the one numerical difference
  is a sigmoid as output gate. [`W/ggml_src_ggml-cuda_gated_delta_net.cu:2,60-85,186-198,287,371,489-507`;
  `W2/ggml_src_ggml-cuda_gated-delta-net-mma.cu:117-131,146-147,439-441,468-482`;
  `W2/ggml_src_ggml-cuda_common.cuh:61-62`; `M/RadixArk-Qwen4-35B-A3B-NVFP4/config.json:70-73`;
  `L/src-models/qwen4exp.cpp:716-727`; `SI/core/layer.hpp:16`; read; "a comment asks for a chunked kernel for prompts;
  there is none yet" corrected, V11]
- **K7.** (Added by the critic, two points that other files of this project settle. First, (a) below says the
  transformers class cannot be the reference of the MTP norm. The model class indeed drops the `mtp.*` tensors, but
  the transformers LIBRARY at the same commit has the layer, `MtpLayerHC` in `modeling_layers.py`, and builds the
  norm on the residual with a group size of one stream: one RMS PER STREAM, which is Strata's opt-in variant and
  not vLLM's or llama.cpp's form (checked by the critic in
  `<ref>/web/transformers-mtp-07verify/modeling_layers.py:343-346,364`; `07-output-head.md`, 4.3,
  rows M3 and M3e). Second, the tap question of (b) is decided in `08-dflash2.md`, 4.2: Basalt's mixed row,
  with 5.26 against 4.08 drafts kept per block on code.)
  Two places where the engines' descriptions had to be compared. (a) The MTP input norm: this llama.cpp copy
  uses one RMS over the whole four-stream residual and notes that the reference does the same. That reference cannot
  be the transformers class, which drops the `mtp.*` tensors when it loads the checkpoint; vLLM's public model code
  has the layer, and there the norm is one RMS norm over all 8192 values, as in llama.cpp and in Strata's default.
  Strata's opt-in variant with one norm per stream is described there as what llama.cpp's MTP graph does (this copy
  does not, and Strata's own pinned copy has no MTP graph at all, A7); it raised acceptance on the GB10 (F3). Our
  checkpoint's norm weight has 8192 entries, which fits both forms. (b) The drafter's taps: llama.cpp and Strata agree
  on the vector and on the place. llama.cpp takes the inputs of the layers at the configured ids plus one, averaged
  over the four streams (I2); Strata takes the completed outputs of the layers at the configured ids, counted from 0,
  averaged over the four streams, which is the same vector. Basalt names the same layers but another vector: the mixed
  row that the next layer's hyper-connection read produces (after the read's gate and the mean over the streams,
  before attention), and a comment in its source calls that "what the drafter was trained on". No public PyTorch
  source of the drafter was found that would settle it: open question 4.
  [`L/src-models/qwen4exp.cpp:329,344-356,508-512`; `V/vllm_models_qwen4_exp_nvidia_mtp.py:270-275,351-357`;
  `T/modeling_qwen4_moe.py:1002,2491`; `SI/core/mtp.hpp:9,68-69`; `SI/core/dflash2.hpp:3-4`;
  `SI/core/verify.hpp:400-403,707-715`; `B/include/basalt/models/qwen4exp/decode/dflash2.hpp:4-5`;
  `B/src/models/qwen4exp/decode/verify/record_layer.cpp:240-241`; `P/docs/spec/tensors-main.patterns.txt:114`; read;
  the reference named and Strata's indexing checked, V9]
- **K8.** The largest numerical shortcut is not in the model file but in the CUDA back end under it. Whenever the
  weight matrix is quantized, llama.cpp first rounds the activations to 8-bit blocks (32 values with one scale, its
  `q8_1`) and computes integer dot products; that holds for the vector kernels used for few rows and for the tile
  kernels used for many. For NVFP4 weights the tile path can take the activations as 4-bit values instead (E2M1 with
  an E4M3 scale per 16 values and one float scale per column, a column being one token row), and a few-row form of
  that quantizer exists for Blackwell. By this project's NVFP4 file the split for our experts on a Blackwell GPU is:
  up to 8 token rows, which is every decode step and every small verify window, 8-bit blocks through the vector
  kernels; more rows, which is prompts, 4-bit by default, with a scale per token row computed at run time. So
  llama.cpp writes text with W4A8 experts and reads prompts with W4A4 experts, and in llama.cpp every large product of
  a quantized model runs on 8-bit or 4-bit activations, as in Strata (C4) and, by this project's Basalt file, in
  Basalt (dense projections as int8 rows fed int8 activations); as far as read, none of the three feeds a large
  quantized matrix 16-bit activations in decode, except Basalt its experts (M2). [`N/ggml-cuda_mmvq.cu:1674-1679`;
  `N/ggml-cuda_mmq.cu:279-296,377`; `N/ggml-cuda_quantize.cuh:38-43`; read. The split by rows and the commit of `N/`
  (master 8b8662c3707c): `P/docs/spec/05-nvfp4.md`, section 8, llama.cpp, point 5; their file. Basalt's formats:
  `P/docs/spec/11-basalt-decode.md`, section 1, fact 6; their file. Added in the fact check]

### L. Our own model in bytes

All of L is **measured here**, recounted in the fact check with bytes_check.py (see "How to read the sources"), unless
marked.

- **L1.** One decoded token reads 4.84 GiB, the figure of `P/AGENTS.md:61`: GDN projections 1.88 GiB (38.9%), head
  0.95 (19.6%), hyper-connections with the final mixer 0.64 (13.2%), full-attention projections and indexer 0.53
  (11.0%), routed experts 0.53 (10.9%), shared expert 0.23 (4.8%), router 0.04, n-gram projections 0.04. Everything
  but the routed experts is BF16: 4.31 GiB. At 272 GB/s that is 19.1 ms for a window of one row. If every BF16 matrix
  were 8 bits: 2.68 GiB and 10.6 ms before the block scales, 2.75 to 2.82 GiB and 10.9 to 11.1 ms with one 8-bit or
  16-bit scale per 32 values (derived). [The first version gave 4.86, 0.56 and 4.34 GiB and 19.2 ms, because its
  script counted one tensor of the MTP layer into the full-attention group, V3]
- **L2.** One DFlash 2 block pass reads 0.46 GiB for the drafter's 5 layers and 0.95 GiB for the target's head it
  shares: 1.41 GiB, 5.6 ms at the bound, 1.8 ms without the head. Injecting context reads 50 MiB per target batch.
  One MTP step reads 102 MiB of dense weights, 48 MiB for 8 BF16 experts and the head: 1.09 GiB, 4.3 ms; 150 MiB
  without the head.
- **L3.** The recurrent state is 60 MiB (30 layers x 32 heads x 128 x 128 FP32); one read plus one write is 0.46 ms
  at the bound. The convolution history is 2.8 MiB. The stored inputs of one row for all 30 layers (keys, deltas or
  values, gates, betas) are 728 KiB.
- **L4.** The pooled keys that 10 full-attention layers scan per window: one key of 128 values per block of 4 cells
  and layer (`indexer_kv_heads` is 1; the 4 indexer heads are query heads). As 16-bit values that is 20 MiB at 32K
  context, 80 MiB at 131K (0.31 ms at the bound) and 320 MiB at 512K (1.23 ms); half of that as 8-bit values. [derived
  from `M/RadixArk-Qwen4-35B-A3B-NVFP4/config.json:21-25`; `T/modeling_qwen4_moe.py:1301-1306`;
  `L/src-models/qwen4exp.cpp:841-875`. The first version counted four keys per block and gave four times these sizes
  (80 MiB, 320 MiB, 1.28 GiB; 1.2 and 4.9 ms), V1]
- **L5.** A round of one window and one DFlash 2 pass on the weights as shipped has a bound of 24.7 ms (19.1 + 5.6),
  so 150 tok/s needs 3.7 tokens per round even at 100% of the bandwidth, and more than that because every added row
  reads further experts. [derived from L1 and L2; 150 tok/s is Basalt's range in `P/AGENTS.md:68`]. Basalt does not
  read the weights as shipped; what it reads instead is in M1 and M3.
- **L6.** What full attention reads from the cache per row when the selection is used as a gather instead of
  llama.cpp's mask (K4): at most 2,048 cells, each with K and V of 2 heads x 256 values. As 16-bit values that is 4
  MiB per layer and row, 40 MiB per row over the 10 layers (0.15 ms at the bound), half of that with an 8-bit cache.
  Eight rows whose selections differ read up to 320 MiB (1.2 ms), which is no longer small beside the experts an added
  row reads (B2). [derived from `M/RadixArk-Qwen4-35B-A3B-NVFP4/config.json:17,21,96`; added in the fact check]

### M. Measurements on our own model that the ideas need (added in the fact check)

The first version had no number measured on Qwen4-35B-A3B itself. Two sources have some: Basalt's documentation
(measured on other cards, mostly an RTX 5090) and the scripts that ran llama.cpp on this machine (I8). They are priors
for the experiments of section 3, not replacements for them.

- **M1.** Basalt runs our model with nothing large in 16 bits. Its published pack holds the dense projections of
  attention, GDN, full attention and shared expert and the indexer's two projections as int8 rows with one FP32 scale
  per row, the hyper-connection matrices as E4M3 rows with one BF16 scale per row and the head as int8 rows, each as
  the only copy; router, alpha and beta and the n-gram projections stay BF16. A Basalt pack built from RadixArk's
  NVFP4 checkpoint (the checkpoint we use; the document does not say whether its dense projections are int8 rows or
  6-bit and 8-bit blocks), teacher-forced over 12,383 rows of 28 written conversations against the BF16 model in
  transformers: mean KL 0.0196 +- 0.0022, median 0.0027, 99th percentile 0.223, same top token in 95.69% of the rows.
  That figure contains the checkpoint's own 4-bit experts, so it is an upper limit for what dense formats of 8 bits
  cost on this model, not their cost. The published pack (experts rounded again from BF16) against the BF16 model in
  vLLM over 205,459 rows: 0.0721 and 93.71% overall, 0.0144 and 97.63% on code; the document warns against comparing
  the two tables. [`B/docs/precision/qwen4-35b-a3b.md:13-25,57,61,79-86,93-95`; their number]
- **M2.** Activations on our model, by Basalt. In decode, 4-bit inputs into the experts (W4A4 with "calibrated
  per-layer scales") raised the suite's KL from 0.0718 to 0.1074 and lowered the share of equal top tokens from 93.62%
  to 92.08%, so decode keeps 16-bit inputs there. The document names neither the pack nor the calibration of that
  test; its baseline of 0.0718 is at the published pack's figure (0.0721 +- 0.0037), whose experts are rounded again
  from BF16 (M1), so this is not a measurement of our checkpoint's stored `input_scale` (C6). For prompt reads of
  1,024 tokens or more 4-bit inputs are used, with one FP32 scale per token computed from the data, at a KL of 0.0611
  against 0.0537 on the long conversations and about twice the prompt speed. An 8-bit K/V cache cost +0.0016 +- 0.0012
  KL on chat. Under llama.cpp on this machine the 8-bit K/V cache saved 6.4 GB at 512K at the same speed.
  [`B/docs/precision/qwen4-35b-a3b.md:61,65-69,73-75`; their number; `B/include/basalt/prefill/moe_fp4.hpp:1-5`; read;
  `Q/start-llama.ps1:19`]
- **M3.** Drafting on our model. Basalt's default on one card is DFlash 2 with windows of 8 rows; its documentation
  calls it "much faster than the MTP on structured output (nearly every draft kept, over 7 tokens a window) and a
  little slower on prose", and says its drafter head scores a fixed token list plus 1,024 rows for tokens of the
  conversation that the list lacks. llama.cpp on this machine: I8. From Basalt's log on this machine, by this
  project's Basalt file: rounds of 22 to 36 ms, about 20.6 ms plus 1.37 ms per row; a median of 3.6 tokens kept per
  window, 0.72 of the offered drafts accepted; a one-row window reads 2.87 GB in Basalt's formats and the drafter pass
  0.84 GB, a bound of 13.6 ms per round, so about 8 ms of a round are not explained by bytes.
  [`B/docs/models/qwen4-35b-a3b.md:62,106-110`; their statement, without numbers. The log figures:
  `P/docs/spec/11-basalt-decode.md`, section 1, facts 1 to 3, and its table of rounds; their file]
- **M4.** Basalt's head. The verify head keeps every 8-bit row as bit planes of the same length as the row (the
  scales, then bits 2 to 5, bits 6 and 7, bits 0 and 1 of every value); its screen reads the scales and the top 6
  bits, 26 of every 34 bytes, and the rows the screen cannot exclude are scored exactly. For a draft head there is a
  second, approximate form: a 2-bit copy of every row screens the pick and the rows near its best are scored exactly;
  the same exists for the k likeliest rows of several columns. [`B/include/basalt/kernels/q80p.cuh:1-6,15,19`;
  `B/include/basalt/kernels/q80_screen.hpp:1-5`; read]

## 3. Ideas and hypotheses for our engine, in ranked order

Each idea names the findings it follows from and the experiment that confirms or kills it. GPU experiments are only
described here; none was run. The fact check asked of every experiment "would its result really decide the question?"
and tightened those where the answer was no; what changed is listed in "Verification (fact check)".

"c(T)" is the measured time of a window of T rows on this machine. Our own window does not exist yet, so two stand-ins
are used until it does: Basalt's rounds on this machine, about 20.6 ms plus 1.37 ms per row (M3), and Strata's cost
table for its model (B2).

Rules for every experiment below, from G7, G8 and D5: comparisons run as interleaved pairs (A, B, B, A), at least five
pairs, with the median and the spread reported; a difference smaller than the spread between two equal runs is no
result. A lab number changes the design only together with the closing number of idea 1, because one of Strata's two
micro-benchmark results of G7 pointed the wrong way and two of its decode gains did not repeat (D5).

### Idea 1. Make the small matrices stream at full bandwidth

- **From:** G5 (Strata's small matrices reach 21 to 25% of their bound and its decode 35 to 40% overall, on an AMD
  card), G6, D5 (the hyper-connection read is 13% of a round on the GB10; the 1.054x for fusing two of its steps did
  not repeat), H1 (fusing inside large kernels gave nothing there), L1, M3 (about 8 ms of a Basalt round on this
  machine are not explained by bytes).
- **Our numbers (measured here, bytes_check.py; counts and shapes of the hyper-connection matrices in
  `P/docs/spec/tensors-main.patterns.txt:7-12,41-42`):** 1.43 GiB of the 4.84 GiB per token sit in four groups of
  small matrices: 162 hyper-connection matrices of 4 MiB, 120 shared-expert matrices of 2 MiB, 40 routers of 1 MiB,
  960 expert pieces of 0.56 MiB. At 272 GB/s they take 5.7 ms; at a quarter of that speed 22.6 ms, which adds 17 ms to
  a 19.1 ms window. Counting every matrix of 4 MiB or less (also the 20 K and V projections of full attention, the 10
  indexer projections, 60 alpha and beta projections and 80 inject matrices) gives 1.51 GiB, 6.0 ms, and 23.8 ms at a
  quarter (derived). [The first version gave 1.44 GiB for the four groups, V8]
- **Hypothesis:** a matrix of a few MiB does not reach the bandwidth of a long stream when it is a kernel of its own,
  even inside a graph where the launch costs under 1 us.
- **Experiment (GPU, lab):** one program, cold data only: every matrix comes from a pool of at least 8 GiB of device
  memory that is walked once per run, so that nothing is read twice.
  - (a) The 100% line, in the same harness: one kernel that reads 2 GiB as one stream (expected: about 272 GB/s,
    `P/AGENTS.md:64`).
  - (b) A CUDA graph of GEMV kernels chained by data, each kernel's input vector being the previous kernel's output as
    in a layer, 2 GiB per run, for the real shapes: 256 x 8192 and 8192 x 256 (4 MiB), 512 x 2048 and 2048 x 512 (2
    MiB), 256 x 2048 (1 MiB), expert pieces in the checkpoint's 4-bit layout (0.56 MiB), and for comparison 4096 x
    2048 (16 MiB) and 8192 x 2048 (32 MiB); each for 1 and for 8 columns. Number: GB/s per shape as a share of (a).
  - (c) The same bytes with 2, 4 and 8 matrices handled by one kernel.
  - (d) Variant (b) with programmatic dependent launch, so that a kernel's first loads overlap the end of the kernel
    before it (D8). Strata measured that as level on the GB10 inside its engine (H1); Basalt uses it for every kernel
    of its window on this machine (`P/docs/spec/11-basalt-decode.md`, section 1, fact 4; their file). So it is
    measured here once instead of assumed either way.
- **Decision:** the smallest stream that reaches 80% of (a) is the least a kernel should read; whatever is smaller is
  fused with its neighbours in the layer (candidates: hyper-connection down, inject and router in one kernel; up and
  mix in one, as Strata does; the shared expert inside the routed experts' kernel). Killed if the 0.56 MiB and 1 MiB
  kernels already reach 80% in (b) or (d): then one kernel per matrix stays.
- **Closing number:** a synthetic window with the byte volumes and the kernel order of all 40 layers as one graph, in
  ms against the 19.1 ms bound (against the 8-bit bound of L1 if idea 2 passes). Goal 80% of the bound, twice Strata's
  ratio. This number decides, not the per-shape numbers (G7).

### Idea 2. Read the dense weights in 8 bits

- **From:** C2 and C7 (Strata and NVIDIA's own retrained checkpoint keep the large dense matrices at 8 bits, none at
  16), K8 (llama.cpp and Strata also feed them 8-bit activations), M1 (Basalt ships our model that way), L1 (4.31 of
  4.84 GiB per token are BF16).
- **Hypothesis:** converting the BF16 matrices to 8-bit blocks at load, keeping only the 8-bit copy, lowers the window
  bound from 19.1 to about 11 ms with a loss at the noise level.
- **Risk:** it changes answers. C7 names the GDN recurrence and the attention projections as the sensitive tensors;
  Strata's 8-bit hyper-connections changed 94 of 250 tokens of one answer (C2), which says "different", not "worse";
  and on another model an FP8 trunk with no other copy kept failed a tool-call test where the same FP8 beside the
  original weights passed (H5).
- **Experiment A (CPU, with the project's reference model in `tools/`):** forced-token positions from recorded agent
  transcripts, tool calls and JSON included: at least 5,000 positions from at least 20 requests, because the KL per
  position has a long tail (Basalt's median is a seventh of its mean, M1). Reference: the checkpoint as shipped, that
  is BF16 dense weights, the experts' own 4-bit codes and float activations; not the BF16 model, or the experts'
  rounding would be counted as well. Variants: one family at a time in 8 bits (GDN input projections, GDN output
  projection, full attention, hyper-connections, shared expert, head), then all together; three encodings (int8 with
  one FP16 scale per 32 values; int8 with one FP32 scale per row; E4M3 with one power-of-two scale per 32, whose own
  error Strata puts at about 3% RMS, C7); each with float activations and with 8-bit activations, because the engines
  that read 8-bit weights also feed them 8-bit activations (K8) and the weight format alone understates the change.
  Numbers per variant: mean KL against the reference with a bootstrap 95% interval, median, 99th percentile, share of
  equal top tokens.
- **Gate:** the first version proposed a mean KL of at most 0.002 and an equal top token in at least 99% of the
  positions. Two cautions. The 0.002 was taken from C5, where it is a first-token KL, a different measure. And the
  gate is the project's to set (open question 1); for scale, the fastest engine on this machine ships at about 0.02
  for a whole pack, experts included (M1). So the experiment reports every family's numbers with their intervals, and
  a family stays BF16 if the upper end of its interval alone is above half of the gate that is set.
- **Experiment B (GPU, lab):** in idea 1's harness, GEMV of an 8192 x 2048 matrix, 1, 4 and 8 columns, cold: BF16
  against each 8-bit encoding, with float and with 8-bit activations. Number: us per matrix (bounds: 123 against 62 to
  66). Kept only at 1.6x or better.
- **Before either:** open question 1 (is re-encoding allowed at all).

### Idea 3. Do not read the whole head twice per round

- **From:** L1 and L2 (the head is 19.6% of a window and two thirds of a DFlash 2 pass), F3 (+3.1% with a pruned draft
  head on the GB10, and what a list without the text's script costs), D7 (an exact two-stage head exists in Strata, is
  opt-in, and has a known weakness), M3 and M4 (Basalt scores a token list plus conversation rows in its drafter and
  screens its verify head on the top 6 bits).
- **3a, drafter head on a row subset. Hypothesis:** a draft pass that reads only the head rows of frequent tokens (an
  index list into the one head, no second copy) has a bound of 2.1 to 2.8 ms for 16K to 64K rows instead of 5.6 ms
  (derived from L2: 1.8 ms plus 4 KiB per row; 2 KiB per row with an 8-bit head) and loses almost no accepted tokens
  on code. **Experiment (CPU, possible now):** tokenize at least 10 MB of real agent traffic. Build the list from one
  part and count misses on another, later part from different sessions; a miss rate measured on the text that chose
  the list comes out too low. Count two variants: the fixed top N, and the top N plus up to 1,024 rows for tokens of
  the running conversation that the list lacks (Basalt's form, M3). Number: share of answer tokens outside the scored
  rows for N = 16K, 32K, 64K, by kind of request (code, prose, tool calls, text that is not English). **Decision:**
  the smallest N with a miss rate under 0.5% on the held-out part for every kind. A miss ends the draft at that token,
  so its cost is the drafts that would have followed, which the trace of idea 5 gives; Strata's figures by language
  (F3) show that a list which does not fit the text costs speed, and its default list keeps every Chinese, Japanese
  and Korean token for that reason (`SD/DETAILS.md:383`). **Lab check (GPU):** a GEMV over 32K head rows picked by an
  index list against the same rows stored side by side; if the gather is clearly slower, the head is stored with its
  rows ordered by token frequency, so that the subset is a prefix and still the only copy.
- **3b, exact two-stage head for the verify rows. Hypothesis:** the exact top k (k = 1 for greedy, k = 20 for the
  checkpoint's sampling default, `M/RadixArk-Qwen4-35B-A3B-NVFP4/generation_config.json:9-11`) can be found by reading
  a compact form of the head for all rows and exact rows only where a bound cannot exclude them. Both other engines
  have this for the greedy pick: Strata as an option on the high 4 bits of an 8-bit head (D7), Basalt as its normal
  path on the top 6 bits (M4). **Bytes:** for an 8-bit head the planes are the same bytes in another order, so the
  head stays one copy as long as the planes are its only form (Basalt's case; Strata keeps both and pays 400 MiB, D7).
  With one FP16 scale per 32 values our head would be 0.50 GiB, of which a 4-bit screen reads 0.27 GiB (1.1 ms at the
  bound) and a 6-bit screen 0.38 GiB (1.5 ms) (derived). For a head kept in BF16 the coarse form is an extra rounding
  and extra bytes, as the first version said; so 3b follows idea 2's verdict on the head. [The first version stated
  the extra bytes for every case, V20] **Experiment (CPU):** at least 1,000 final hidden vectors from the reference on
  agent transcripts (not random vectors: the bound depends on the real spread of the scores); the head rounded to 8
  bits as in idea 2; a screen on the top 4 bits and one on the top 6 bits, each with the per-row bound of D7. Number:
  median, 99th percentile and maximum of the rows that survive, for k = 1 and k = 20. **Decision:** adopt only if the
  99th percentile stays under 2,500 rows (1% of the vocabulary, about 5 MiB of exact reads in 8 bits) for the k the
  server must serve; killed otherwise. D7 names the weakness: activations with outliers loosen the bound, and the
  maximum over the sample shows how far. Because the number of survivors differs per token, the window graph needs a
  fixed limit with an exact full pass as the fallback; the experiment's maximum sets that limit.

### Idea 4. Lookup drafts with wide windows, chosen by a cost rule

- **From:** F5, H7, J1 to J4, B2, B4, I8, L6, and `P/AGENTS.md:68-69` (Basalt writes 240 to 268 tok/s where it can
  copy, 140 to 154 where it cannot).
- **Hypothesis:** wide lookup windows pay more here than on Strata's cards, because in bytes an added row reads at
  most its own experts (8 x 40 x 1.69 MiB = 0.53 GiB, 2.1 ms at the bound) against 19.1 ms for the first row (derived
  from L1), and fewer where rows share experts (Strata's trace: 4.8 times one row's experts for 8 rows, B2). Two
  things work against it and belong into c(T): the arithmetic of the dense kernels grows with the rows although their
  bytes do not (Strata prices the dense pass of 8 rows at 3 times one row, B2), and every row's full attention reads
  its own selected cells (L6). The stand-in from Basalt's rounds on this machine is 1.4 to 1.8 ms per added row on a
  base of about 20 ms (M3). The choice between lookup and model draft has to be made by expected tokens per
  millisecond: llama.cpp's fixed order has no cost model (J3) and Strata lost 2 to 8% when it took lookup blindly.
  [The first version counted only the experts as the cost of a row, V21]
- **Experiment (CPU only):** replay recorded agent requests (the prompt and the answer the model really gave) through
  a suffix matcher with minimum match 3, 8, 16, 24 tokens and proposals of 8, 16, 32, 64 tokens. Numbers: share of
  answer tokens that arrive in accepted lookup rows; accepted and wasted rows per lookup window, by match length. Then
  the comparison that decides, on the same requests: tokens per ms of (a) DFlash 2 alone with the best rule of idea 5,
  (b) lookup whenever it proposes more rows, (c) lookup when its expected tokens per ms are higher, with c(T) (first
  the stand-ins, later our own window) and with DFlash 2's acceptance at the same positions from idea 5's trace.
  Without (a) on the same requests the experiment shows a coverage, not a gain.
- **Decision:** (c) is built if it beats (a) by 3% or more over all requests and loses on no kind of request by more
  than 1%. The widest window is the largest T whose step from the next smaller T still adds 3% on the rewrite
  requests. Windows wider than 8 rows are measured in two forms, one graph of T rows and two windows of 8 (Strata's
  form, B4), because the dense arithmetic may make the wide graph the slower one.
- **Keep from J4:** no second decode after a partly accepted long draft. The window must keep the pending rows of all
  its rows (728 KiB per row, L3), not of the first 7.

### Idea 5. Choose drafter and draft length by measured tokens per millisecond

- **From:** F1, F2, F4, F6, H6, I1, I4, I8, L2, M3.
- **Hypothesis:** with the head read fixed (idea 3a) a DFlash 2 pass has a bound of 2 to 3 ms for up to 7 drafts, an
  MTP chain one of about 0.6 ms per draft plus the head rows (derived from L2); which gives more tokens per ms depends
  on acceptance by position on coding-agent text. What is known for our model: under llama.cpp on this machine the two
  drafters were level for one request (81 against 80 tok/s) and four drafts beat six and seven (I8); Basalt keeps a
  median of 3.6 tokens per window with 0.72 of the offered drafts accepted and calls DFlash 2 much faster than MTP on
  structured output (M3). Strata's results on its model point both ways (F2). No source gives the acceptance by
  position.
- **Experiment:** a trace, teacher-forced so that every position counts. For recorded agent requests (at least 20
  requests and 5,000 answer positions) run the drafter at every answer position on the true context and record its
  7-token path with the selector probability of every step, beside the tokens the target really wrote. A trace taken
  only where a running engine chose to draft would depend on the rule in use. Numbers: P(the first k drafts are all
  accepted) for k = 1 to 7, overall and split by the first step's probability; the accepted share per probability
  bucket, which shows whether the probabilities can be trusted as they are. Then tokens per ms = (expected accepted +
  1) / (c(T) + draft time) for the rules: always 7; fixed 3, 4, 5; cut at the first step below 0.3, 0.5, 0.7
  (llama.cpp's `p_min`, I4); cut where the product of the probabilities falls below 0.35 or 0.55 (Strata's settings,
  F6). Thresholds are chosen on one half of the requests and scored on the other. The tap vector must be fixed first
  (open question 4): the trace is run once per definition and the better one is kept.
- **Decision:** the rule with the most tokens per ms on the held-out half becomes the default. A rule that learns
  while running (F4) is added only if it beats the best fixed rule by 3%, and then with a fixed cost table, so that
  the same request gives the same windows on every run (F4). The MTP layer: a chain simulated with Strata's acceptance
  (0.89, 0.86, 0.85) at our costs is an upper estimate, since the same kind of layer accepted 0.60 to 0.63 on the GB10
  (F1); so the simulation can only kill the layer. If even that chain does not beat the best DFlash 2 rule by 5%, the
  layer is not built; if it does, its acceptance on our model is measured with the reference tool on the same trace
  before any engine work.

### Idea 6. Commit the recurrent state lazily, from stored row updates

- **From:** B3, I5, K6, L3.
- **Hypothesis:** neither a commit pass after the window (Strata) nor a replay that recomputes the key dot products
  (llama.cpp) is needed. One row changes the state by "scale by the gate, then add key times delta". If the window
  stores gate, key and delta per row and head, the next window's kernel applies the accepted rows as element-wise
  updates while it reads the state anyway. That is one state read and one write per window, a rejection only shortens
  a list, and it works for any window width.
- **Experiment A (CPU):** numpy, one layer, random inputs, 8 rows: rebuild the state after n rows from the stored rows
  in the same order of operations. Number: FP32 values whose bits differ from the sequential recurrence; must be 0.
  This proves the algebra and the order only: numpy has no fused multiply-add, and a GPU compiler may fuse "gate times
  state plus key times delta" in one kernel and not in the other.
- **Experiment A2 (GPU, lab):** the same comparison between the two real kernels, the window's recurrence and the lazy
  apply, with the update written as one explicit fused multiply-add in both. Number: differing bits over 30 layers, 8
  rows, 1,000 random windows and one recorded window; must be 0. Only this number supports "rollback costs nothing".
- **Experiment B (GPU, lab):** the recurrence kernel for all 30 layers with 1, 4, 8 rows and 0, 4, 7 pending rows.
  Number: ms per window against the 0.46 ms bound of L3; compared with a separate commit pass (one more read of the
  state, +0.23 ms at the bound).
- **Decision:** lazy commit unless it measures slower. Expected gain is about 1% of a window; the main value is that
  rollback costs nothing and long windows need no checkpoint (idea 4).

### Idea 7. Expert rows as plain dot products, grouped by expert

- **From:** D1, D2, B2, B8, C3, C5, C6, M2.
- **Hypothesis:** with 1 to 4 rows per expert the product is a memory stream; tensor cores cannot help and can hurt (3
  to 6 times in Strata). Accuracy decides the activation format in decode. 4-bit inputs are already known to be too
  coarse there (7 to 8% per product in Strata, C5; rejected by Basalt on our model, M2), so the candidates are 8-bit
  inputs (Strata, llama.cpp) and 16-bit inputs (Basalt). The FP4 instruction is a candidate for the prompt path only
  (idea 13).
- **Experiment (GPU, lab):** in idea 1's harness, real expert bytes from the checkpoint, at least 2,400 experts (4
  GiB) in rotation, 1, 2, 4, 8 rows per expert. Variants: plain dot products with FP16 activations; with 8-bit
  activations; int8 tensor cores. Number: GB/s of expert bytes as a share of the harness's long stream (goal 85%;
  Strata's plain kernels reach 89% on discrete cards).
- **Decision:** speed picks among the variants that pass on quality, and quality is not decided in the lab: the
  relative error of one product (the first version's "1% or less") does not say what the model's output does. The
  8-bit variant is adopted only if the forced-token harness of idea 2, with the experts' inputs in 8 bits and all else
  as shipped, stays inside the gate set there; otherwise 16-bit inputs.
- **Experiment (CPU):** a routing trace on real text: distinct experts per layer in windows of 2, 4 and 8 consecutive
  rows, as a multiple of 8, and the same for 2, 4 and 8 rows of different conversations (the batch case of idea 8). It
  gives the bytes an added row costs. Prior, for another model: Strata's table of B2 (1.70, 2.88 and 4.80 times one
  row's experts for 2, 4 and 8 rows; ours routes 8 of 256 where Strata's routes 10 of 512).
- **Keep from C3 and B8:** the three FP32 scales multiply FP32 outputs and are never folded into something stored in a
  narrower type; the list of rows per expert is built on the GPU inside the graph.

### Idea 8. One window layout for drafts and for parallel requests

- **From:** B9, G4, G2, I8.
- **Hypothesis:** if every row carries its sequence and its position as data, the same graph serves one sequence with
  T rows, S sequences with one row each, and mixtures (several sequences, each with drafts). Strata has all three,
  built one after the other: the mixture is its opt-in `--batch-mtp` with one draft per slot (B9). Strata gained 16%
  at 4 requests by running the per-sequence kernels as one launch (G4). [The first version said Strata's batch windows
  cannot carry drafts, V4]
- **Experiment (GPU, once one sequence works):** window time for 1, 2, 4, 8 sequences with one row each, for one
  sequence with as many rows, and for the mixtures 2 x 4 and 4 x 2. The cases do not read the same bytes: S sequences
  read S recurrent states (60 MiB each, L3), S selections of cells (L6) and more distinct experts than S rows of one
  text (idea 7's trace), so "ms per added row" of one case cannot be compared with the other's directly. Number: ms
  per window for each case, as a share of that case's own byte bound.
- **Decision:** one layout if every case reaches the same share of its bound within 10 points. How many rows each
  sequence gets when several requests wait is then a scheduling question for tokens per ms as in idea 5, and it is
  open in both directions: under llama.cpp on this machine four requests at once were faster with the MTP layer than
  with DFlash 2 (I8), and Strata's `--batch-mtp` lost 22% where every expert was in memory (B9).

### Idea 9. Save the recurrent state at every message boundary

- **From:** B10, I6, L3.
- **Hypothesis:** a request can continue only from a position whose recurrent state was saved. What a checkpoint has
  to hold: the recurrent state (60 MiB), the convolution history of the GDN layers (2.8 MiB), the n-gram layer's own
  convolution history and the last token ids its hash needs (under 1 MiB, and not rebuildable from the token ids
  alone; `P/docs/spec/06-ple-ngram.md`, section 5; their file), the position, and enough to rebuild or restore the
  block of pooled keys that is unfinished at that position (B3). That is 63 MiB, about 0.5 ms to copy at the bound.
  K/V cells and finished pooled keys need no copy: cells after the checkpoint are dropped or overwritten. The
  drafter's window of 2,048 positions (5 layers x 2,048 x 512 values, 10 MiB as 16-bit values; derived from
  `P/docs/spec/tensors-drafter.patterns.txt`) is either saved with it or refilled, and until it has refilled the
  drafts are worse, not the output. So one checkpoint per message boundary is nearly free and saves reading whenever a
  client changes the tail of its history.
- **Experiment (CPU only):** recorded agent sessions. First the histogram of the common prefix of consecutive requests
  of one session, token by token: if a client changes something near the start of every request, no checkpoint scheme
  helps until the server neutralises that field (Strata found a billing header in Claude Code's system prompt that
  changes on every request and pins it, B10). Then a prefix matcher: tokens that must be read again per request with
  checkpoints at (a) the end of the previous request only, (b) also the end of every prompt, (c) also every message
  boundary, (d) also every 4K tokens. Numbers: re-read tokens per request (median and 95th percentile) and memory for
  checkpoints.
- **Decision:** the densest scheme whose memory stays under a budget the design sets. At a reading speed of 6,500
  tok/s (`P/AGENTS.md:69`) every 1,000 tokens not read again are 150 ms.

### Idea 10. Graph branches for input-only work: measure here before using

- **From:** B7, D5 (+6.68% on the GB10 under Linux, on fixed-work decode), E5 (the same kind of change lost under
  Windows on another chip), G5.
- **Experiment (GPU, lab):** in idea 1's harness, with the real sizes of a GDN layer: (1) its 32 MiB and 16 MiB input
  projections in series and on two branches of one graph; (2) the 32 MiB stream beside the chain of small kernels that
  prepares the gates (two projections of 0.125 MiB and their element-wise steps). Five interleaved pairs each. Number:
  total ms.
- **Decision:** branches only where they are 3% or more faster on this machine and outside the spread of equal runs.
  Expectation: two large streams on one memory bus gain nothing; a chain of tiny kernels beside a large stream may.

### Idea 11. Long contexts: scan the pooled keys once for all rows, in 8 bits

- **From:** K4, D6, L4.
- **Hypothesis:** at long contexts the scan over the pooled keys is a small but growing share of the window: 0.3 ms at
  131K and 1.2 ms at 512K with 16-bit keys at the bound (L4), that is 1.6% and 6% of a 19.1 ms window. 8-bit pooled
  keys halve it, and one scan can serve all rows (Strata on an old card at 131K: 36 to 47 us per scan, and 6 instead
  of 18 us per added row, D6). [The first version gave 1.2 and 4.9 ms, four times too much, V1]
- **Experiment (CPU):** pooled keys from the reference on two prompts of at least 32K tokens: how many of the 512
  selected blocks change with 8-bit keys, per layer, and the forced-token KL of the model's output with the changed
  selection (idea 2's harness). **(GPU, lab):** scan and top-512 at 32K, 131K and 512K context for 1 to 8 queries: ms
  per window.
- **Decision:** one scan for all rows is exact and is adopted without a threshold. 8-bit keys only if under 1% of the
  selected blocks change, the KL is inside the gate of idea 2, and the lab shows the 16-bit scan above 2% of a window
  at the context lengths the server is used with.

### Idea 12. Benchmark modes from the first day

- **From:** I7, G7, G8, F4.
- Not a speed idea but the instrument for ideas 4, 5 and 8: (a) forced tokens with forced window widths, (b) synthetic
  acceptance from a fixed table (llama.cpp has a table by position and a target mean length, I7). **Number:** tokens
  per second as a function of the mean accepted length, repeatable within 1% between runs. Without it the comparisons
  drown in the noise that G8 describes.
- **What the 1% needs (added in the fact check):** the time the GPU was busy or idle before a run is recorded with it
  (G8); arms are compared in interleaved pairs; and during a benchmark no choice of the engine depends on a measured
  time, because a window chosen from live round times can change the tokens (F4).
- **A second number of the same tool:** bit equality of a greedy answer across forced window widths 1 to 8 on a fixed
  set of prompts. It is what makes forced widths a fair test, and both other engines claim it for their windows (B1;
  `B/docs/precision/qwen4-35b-a3b.md:6-10`).

### Idea 13. Prompt path

- **From:** K3, K6, E6, D4, C5, C6, H4, M2.
- **Candidates:** (1) skip the per-row half of the last layer for every row but the last (K3); (2) chunks of 32K
  tokens (E6); (3) FP4 tensor cores for the experts, with scales computed at run time (what Strata, llama.cpp and
  Basalt do) or with the checkpoint's stored `input_scale` (what the checkpoint was calibrated for and no engine read
  here uses, C6); (4) a chunked GDN recurrence on tensor cores (K6: llama.cpp enables its 16-token kernel for this
  class of chip; H4: Strata's 32-token kernel lost on a card with 48 SMs).
- **Experiment (GPU, lab):** tok/s for chunks of 2K, 8K, 32K; the share of prompt time in the GDN recurrence (under
  10%, a kernel twice as fast gives under 5% and item 4 waits: on an AMD chip 1.6 times on the recurrence was 1.4 to
  2.1% of the prompt, H4); an FP4 tile against a tile with 8-bit activations, one with 16-bit activations and an FP4
  tile fed two terms per value (open question 7) at 2,048 rows, in ms.
- **Quality of item 3 (CPU, reference tool):** forced-token KL over at least 256 answer tokens after prompts of 4K to
  32K tokens, with the experts' inputs in 4 bits for the prompt part only, both scale forms and the two-term form,
  against 16-bit inputs. Known numbers: Basalt on our model 0.0611 against 0.0537 on long conversations at about twice
  the prompt speed (M2); Strata on its model a mean first-token KL of 0.008 on 8 prompts and 0.032 on the GB10 (C5).
- **Decision:** item 1 is exact and is adopted without a threshold; item 2 at 3% or more; item 4 by the share of the
  recurrence. Item 3 trades quality for speed: by the known numbers it does not stay under the first version's limit
  of 0.002, so that limit would kill it before it is measured. The lab gives its speed (Strata: +16% of prompt speed
  on the GB10; Basalt: about twice), the reference tool its cost with both scale forms, and the project decides with
  both numbers side by side (open question 1). The stored scale is worth its own measurement because no published
  number exists for it.

### Not worth a test of their own

Already measured as level or slower on this class of chip or dropped for quality: fusions inside large kernels (H1),
software prefetch into L2 (H2), tensor cores for few rows (H3), skipping low-ranked experts and approximating late
layers (H5), coupled and rejection sampling for drafts (F7), 4-bit expert inputs in decode (C5, M2). The fact check
took two entries off this list: dependent launch, which was level in Strata's engine on the GB10 (H1) but which Basalt
uses throughout on this machine, so idea 1 measures it once; and the chunked GDN recurrence, which llama.cpp enables
for this chip (K6, idea 13).

## 4. Open questions

1. May the BF16 part of the checkpoint be re-encoded to 8 bits at all, and what quality gate does the project accept?
   It decides idea 2, the largest single lever in this file, and item 3 of idea 13. The three other engines all do it;
   a Basalt pack from this checkpoint is at a mean forced-token KL of about 0.02 against the BF16 model, experts
   included (M1). A gate needs a measure (forced-token KL over answers, not first-token KL), a reference (the
   checkpoint as shipped) and a text set (agent transcripts).
2. What do the forms of expert input cost on this checkpoint: 16-bit, 8-bit, 4-bit with a scale computed at run time,
   4-bit with the stored `input_scale`? The first version asked whether the inputs are meant to be 4-bit at all; the
   checkpoint's configuration answers that (4-bit inputs with a fixed scale, C6). But no engine looked at here uses
   the stored scale (Strata: checked in its source; llama.cpp's CUDA back end and Basalt: by this project's NVFP4
   file, C6), and no quality number is for it: Strata's figures and Basalt's prompt figure are for scales computed at
   run time, Basalt's decode figure for per-layer scales of a calibration its document does not name (C5, M2).
3. How many distinct experts does a window of T rows touch on our model (8 of 256 per layer)? It sets the cost of an
   added row (ideas 4 and 7). Strata's table for its model is the prior: 1.70, 2.31, 2.88, 3.40, 3.89, 4.35 and 4.80
   times one row's experts for 2 to 8 rows (B2).
4. (Added by the critic: both halves of this question have an answer in other files. The tap: `08-dflash2.md`,
   4.2, measured in numpy on real taps, mixed row 5.26 against stream mean 4.08 drafts kept per block of 7 on code,
   1.24 against 0.85 on prose; the mixed row is specified. The MTP norm: the transformers library's own layer uses
   one norm per stream, `07-output-head.md`, 4.3; the acceptance of either form on our model is still unmeasured.)
   Which vector is a drafter tap: the mean of the four streams entering layers 20, 24, 28, 32 and 36 (llama.cpp and
   Strata, which agree, K7), or the mixed row of those layers' hyper-connection read (Basalt, whose source calls it
   what the drafter was trained on)? The two differ by the read's gate. Acceptance with each definition on the same
   text settles it (idea 5's trace, run twice), and it has to be settled before idea 5's numbers mean anything. And if
   the MTP layer is built: one norm over all four streams, as in vLLM's code and in llama.cpp, or one per stream,
   which Strata found accepted more often (F3)? Its acceptance figures (0.89, 0.86, 0.85) are for Flash-Next's layer;
   ours has not been measured.
5. Does Strata's rule "the wait must poll the driver" hold on this machine, and do two concurrent memory streams help
   or hurt here (B5, E5)? Both are Windows behaviour measured on other hardware.
6. How does Basalt reach 140 to 154 tok/s when the weights as shipped allow 150 tok/s only at 3.7 tokens per round and
   100% of the bandwidth (L5)? Answered by this project's Basalt file (M3): it reads fewer bytes (2.87 GB per one-row
   window in 8-bit formats plus 0.84 GB for the drafter, a bound of 13.6 ms) and keeps a median of 3.6 tokens per
   window in rounds of 22 to 36 ms. What stays open is the part of a round that bytes do not explain, about 8 ms; idea
   1 is aimed at it.
7. What is Strata's "w4a4x2" prompt mode (C5)? If it writes each activation as two 4-bit terms, it gives 8-bit
   accuracy on the FP4 instruction. The current source no longer contains it (measured here:
   `grep -rn -i w4a4x2 S/engine/src S/engine/include` prints nothing). Whatever Strata's mode was, the form exists:
   Basalt's FP4 prompt path has an option that writes each row as two FP4 terms under one token scale, the rounding
   and the rounding of what that leaves, "about 8 bits" (`B/include/basalt/prefill/moe_fp4.hpp:29-32`; read). This
   project's NVFP4 file computes the error of one expert product as 0.86% in that form, against 0.63% for 8-bit blocks
   and 9.35% for one FP4 term (`P/docs/spec/05-nvfp4.md`, section 8; their file). It reads the same weight bytes and
   twice the activation bytes, so it is a third arm for item 3 of idea 13. (The Basalt option added in the fact
   check.)
8. Is "about 930 kernel launches per token" (G6) meant per token or per window? The document says per token.
9. Which tensor types did the Q6 file hold that llama.cpp ran here? It was Unsloth's `Qwen4-35B-A3B-UD-Q6_K_XL` in two
   shards, with a Q8_0 drafter of 0.4 GB (`Q/start-llama.ps1:6-13`; `Q/README.md:23`), and neither is on this machine
   any more (measured here: `find M/ -maxdepth 3 -iname '*.gguf'` prints nothing; `ls M/` shows three folders, none of
   them the Q6 file's). So what the llama.cpp speeds of `P/AGENTS.md:70` were measured on, tensor by tensor, is
   UNVERIFIED; fact 2 of the summary rests on Strata, Basalt and llama.cpp's back end for the 8-bit claim and on the
   file's name for the Q6 file.
10. Does llama.cpp's chunked GDN kernel gain on this chip? Its authors enabled it for compute capability 12.1 after a
   benchmark that the source does not quote (K6); Strata's different kernel lost on a card with 48 SMs (H4). Idea 13
   measures the share of the recurrence first. (Added in the fact check.)

## Ranked list, one line each

| Rank | Idea | The experiment that decides it | The number |
|---|---|---|---|
| 1 | Small matrices at full bandwidth (fusion, dependent launch) | Lab: chained GEMV kernels over cold matrices of the real shapes in one graph against one long stream in the same harness; then fused; then with dependent launch | GB/s by shape as a share of the long stream; whole synthetic window against the 19.1 ms bound, goal 80% |
| 2 | Dense weights in 8 bits | CPU: forced-token KL per weight family and encoding, with float and with 8-bit activations, against the checkpoint as shipped; lab: 8-bit against BF16 GEMV | Mean KL with its interval and top-token share against the project's gate (proposed: 0.002 and 99%); at least 1.6x per matrix |
| 3 | Head: row subset for the drafter, exact two-stage search for verify | CPU: token coverage on held-out agent traffic, with and without conversation rows; survivors of the bound on real hidden states for 4-bit and 6-bit screens | Miss rate under 0.5% for every kind of request; 99th percentile of survivors under 2,500 rows |
| 4 | Lookup drafts with wide windows and a cost rule | CPU: suffix-matcher replay of recorded requests against DFlash 2 alone on the same requests, with c(T) | Tokens per ms of the cost rule against DFlash 2 alone; built at +3% |
| 5 | Drafter and draft length by tokens per ms | Teacher-forced trace of DFlash 2 paths at every answer position; thresholds fitted on one half, scored on the other | P(first k accepted), tokens per ms per rule; MTP only at +5% and after its own acceptance is measured |
| 6 | Lazy commit of the recurrent state from stored row updates | CPU: algebra; lab: bit equality of the two kernels, time with pending rows | 0 differing bits; ms against the 0.46 ms bound |
| 7 | Expert rows as plain dot products, grouped by expert | Lab on real expert bytes, three variants; forced-token KL for 8-bit inputs; CPU routing trace | GB/s (goal 85% of the long stream); KL inside the gate; distinct experts per window |
| 8 | One window layout for drafts and parallel requests | Window time for S x 1, 1 x S and mixed layouts, each against its own byte bound | Share of the bound per case, within 10 points |
| 9 | State checkpoints at message boundaries | CPU: common-prefix histogram, then prefix-matcher replay of recorded sessions | Re-read tokens per request, checkpoint memory |
| 10 | Graph branches for input-only work | Lab: a GDN layer's real streams in series against branches, interleaved pairs | Total ms, kept at 3% or more |
| 11 | One scan of the pooled keys for all rows; 8-bit keys | CPU: change in the selected blocks and KL; lab: scan time by context length | Under 1% of blocks changed; scan above 2% of a window (bound: 0.3 ms at 131K, 1.2 ms at 512K) |
| 12 | Forced-token and synthetic-acceptance benchmark modes | Build them first; check bit equality across window widths | Tokens per second by accepted length, repeatable within 1% |
| 13 | Prompt path: last-layer crop, 32K chunks, FP4 tiles, chunked recurrence | Prompt lab by chunk size and tile type; share of the recurrence; forced-token KL after long prompts | tok/s; KL beside the speed, decided against the project's gate |

## Verification (fact check)

Done on 2026-12-07 by a second engineer who did not write this file. Nothing of the other engines was run, no GPU was
used, no server was touched. The first version is kept as
`<ref>/scratch/13-other-engines-verify/13-other-engines.orig.md`; `apply_fixes.py` in the same folder
builds this version from it and holds every changed passage.

### What was checked

- Every finding of section 2: the cited file was opened at the cited lines and compared with the sentence (Strata's
  headers, sources and documents, llama.cpp's graph, driver, server and CUDA operator, the two configuration files,
  the two tensor lists). Where a comment and the code beside it disagreed, the code was followed (V2, V4, V19).
- The four commands the first version marks "measured here" were run again and print what the file says: the `diff` of
  the two copies of `speculative.cpp` prints nothing; the `grep` commands for `input_scale` and for `w4a4x2` print
  nothing; the `find` for GGUF files prints nothing.
- Every byte figure of section L and of the ideas was recounted from the two tensor lists with an independent script
  (bytes_check.py). Total and groups agree with `P/AGENTS.md:61-63`. The first version's script had two errors (V1,
  V3).
- Sources the first version had not opened were read where a finding hung on them: llama.cpp's chunked GDN kernel
  (`W2/`, three files fetched from public master with a plain download), its generic graph code and CUDA matrix
  products (`X/`, `N/`), vLLM's MTP layer (`V/`), the Strata kernels behind its headers (FP4 prompt kernel, expert
  cache, page drop, cost model, batch windows), Basalt's documents and headers for our model (`B/`), and the scripts
  that ran llama.cpp on this machine (`Q/`).
- Checked and left as written: A1, A3 to A5, B1, B3 to B8, C1 to C4, C8, D2 to D4, D6, D8, D9, E2, E4 to E6, F7, G1,
  G2, G5 to G8, H1 to H3, H6, H8, I3, I7, J1 to J3, K2, K3, K5, L2, L3, and the arithmetic of ideas 3a, 5, 6 and 9.

### What was changed, with the evidence

- **V1 (L4, idea 11, ranked list).** Was: pooled keys of 80 MiB at 32K, 320 MiB at 131K (1.2 ms), 1.28 GiB at 512K
  (4.9 ms). Is: 20 MiB, 80 MiB (0.31 ms), 320 MiB (1.23 ms). There is one pooled key of 128 values per block; the
  first script multiplied by the 4 query heads. Evidence: `M/RadixArk-Qwen4-35B-A3B-NVFP4/config.json:24`
  (`indexer_kv_heads` 1); `T/modeling_qwen4_moe.py:1301-1306`; `L/src-models/qwen4exp.cpp:841-875`;
  `<ref>/scratch/13-other-engines/bytes.py:90`.
- **V2 (E1, E7).** Was: on the GB10 the model file's pages are what the GPU's expert cache uses, and the GPU reads
  them in place. Is: the cache is an allocation of device memory filled from the file; the file's cached pages are a
  second copy that the engine gives back after the start with a Linux call. E7's conclusion (one device allocation)
  stands; its premise was wrong, and two loader notes were added. Evidence: `SI/core/expert_cache.hpp:75-80,91-95`;
  `SS/program/generate.cpp:12955-12963`; `SI/core/expert_source.hpp:940-953`.
- **V3 (L1, L5, summary fact 2, ideas 1, 2 and 4, ranked list).** Was: 4.86 GiB per token, 0.56 GiB (11.4%) for full
  attention and indexer, 4.34 GiB in BF16, a window bound of 19.2 ms, a round bound of 24.8 ms. Is: 4.84, 0.53
  (11.0%), 4.31, 19.1 and 24.7. The first script's pattern for one full-attention layer also matched the MTP layer's
  `index_qk_proj`, which was then multiplied by the 10 layers: 25 MiB too much. Evidence: bytes_check.py;
  `<ref>/scratch/13-other-engines/bytes.py:32`; `P/docs/spec/tensors-main.patterns.txt:54,104`;
  `P/AGENTS.md:61-63`.
- **V4 (B9, idea 8).** Was: batch windows are greedy and carry no drafts; mixtures of sequences with drafts are
  something Strata's batch windows do not do. Is: sampled requests are drawn row by row, and `--batch-mtp` (opt-in)
  gives each slot one draft; its measured results (+15.4%, +31 to +39%, -21.9%) were added. The header comment the
  first version relied on is out of date. Evidence: `SD/BATCHING.md:48-61,67-83,92,663-664`;
  `SS/core/verify.cpp:1490,5286`; against `SI/core/verify.hpp:246`.
- **V5 (B2, ideas 4 and 7, open question 3).** Was: the union of a window's experts over all experts "is not
  documented". Is: it is the default table of Strata's cost model (1.00 to 4.80 times one row for 1 to 8 rows), with a
  second table for the time of the dense pass (1.00 to 3.00). Evidence: `SI/spec/controller.hpp:12-15,25-34`;
  `SI/core/verify.hpp:462`.
- **V6 (E3).** Was: one sizing rule for unified memory (the smaller of free GPU memory and available RAM less the
  larger of 8 GiB and 8%). Is: that is the rule for AMD integrated GPUs; the GB10's is "available RAM less 6 GiB".
  Evidence: `SI/core/uma_cache.hpp:3-8`; `SI/core/expert_cache.hpp:75-80`; `SS/core/expert_cache.cpp:115-150`.
- **V7 (K1).** Was: in full attention the converter merges the query projection with "a per-head gate". Is: query and
  gate are one matrix in the checkpoint itself (8192 x 2048), and the gate has 256 values per head. Evidence:
  `P/docs/spec/tensors-main.patterns.txt:61`; `T/modeling_qwen4_moe.py:1414,1442-1445,1489`.
- **V8 (idea 1).** Was: 1.44 GiB in matrices of 4 MiB or less. Is: the four groups it lists are 1.43 GiB (5.7 ms; 22.6
  ms at a quarter of the bandwidth); all matrices of 4 MiB or less are 1.51 GiB (6.0 ms; 23.8 ms). Evidence:
  bytes_check.py.
- **V9 (K7, open question 4).** Was: "the reference" for the MTP norm unnamed; Strata's tap indexing "not checked
  further"; Basalt's tap described from two unfinished files. Is: the reference is vLLM's public code (transformers
  drops `mtp.*`); Strata's taps are the completed outputs of the zero-based layers and equal llama.cpp's; Basalt's
  vector is the next layer's mixed row. Evidence: `V/vllm_models_qwen4_exp_nvidia_mtp.py:270-275,351-357`;
  `T/modeling_qwen4_moe.py:1002,2491`; `SI/core/verify.hpp:400-403,707-715`;
  `B/include/basalt/models/qwen4exp/decode/dflash2.hpp:4-5`;
  `B/src/models/qwen4exp/decode/verify/record_layer.cpp:240-241`.
- **V10 (D5, F4, summary fact 10, idea 1).** Was: 1.054x (fused read) and 1.047x (cost-chosen window) on the GB10
  given as results. Is: both are the first run's figures; Strata's later check of the whole table saw no change in
  decode (0.996x, 1.02x) and says so, and with 8 slots the two switches cost about 3.5% each. Evidence:
  `SD/DGX_SPARK_LINUX.md:96-98,139-141`.
- **V11 (K6, H4, idea 13, "Not worth a test of their own").** Was: llama.cpp has no chunked GDN kernel for prompts; a
  chunked recurrence on 48 SMs is settled as not worth testing. Is: llama.cpp master has one (16 tokens per step, FP32
  state, split BF16 operands), used for batches of 64 tokens or more and enabled for compute capability 12.1; the
  comment that asks for it is out of date. Evidence:
  `W2/ggml_src_ggml-cuda_gated-delta-net-mma.cu:117-131,146-147, 439-441,468-482`;
  `W2/ggml_src_ggml-cuda_common.cuh:61-62`; `W/ggml_src_ggml-cuda_gated_delta_net.cu:2,371,489-507`.
- **V12 (A7).** Was: Strata's pinned llama.cpp has "the same model graph and GDN operator". Is: an older state without
  MTP graph, replay, chunked kernel and `dflash2.cpp`. Evidence: the files under `S/engine/third_party/strata-llama/`
  (1,294 and 327 lines against 1,518 and 539; the word counts in A7).
- **V13 (I6).** Was: a comment marks avoiding the target's second evaluation as open work. Is: the comment is about
  restoring the draft context and re-evaluating drafted tokens in the drafter. Evidence:
  `W/tools_server_server-context.cpp:3925,4731-4733`.
- **V14 (C6, open question 2).** Was: neither the transformers code nor "llama.cpp's graph" mentions `input_scale`;
  whether expert inputs are meant to be 4-bit is open. Is: llama.cpp's converter stores it and its generic graph code
  passes it on (the grep of the first version covered only two files); the checkpoint's configuration declares 4-bit
  inputs with a fixed scale. Evidence: `X/src_llama-graph.cpp:1899-1913`;
  `<ref>/web/llama-cpp-ggml/conversion_qwen.py:675-677`;
  `M/RadixArk-Qwen4-35B-A3B-NVFP4/config.json:146-160`.
- **V15 (H5).** Was: "converting the 8-bit trunk in place on another model". Is: converting that model's trunk to FP8
  in place with no other copy kept failed; the same FP8 as a separate copy is its default on an RTX 5090. Evidence:
  `SD/INKLING_SM120.md:12,32`.
- **V16 (D7).** Was: stage 1 "keeps an upper bound per tile of 16 rows". Is: a bound per vocabulary row (stored length
  of the row's low part times the length of the hidden vector) against a running lower bound of the best score; greedy
  pick only; the split is lossless; "typically 1..16 rows per token" survive. Evidence:
  `SI/kernels/vhead_bitplane.hpp:6-15`.
- **V17 (A2, K4).** Line references: the size switch is at `L/src-models/qwen4exp.cpp:167-171` (was 170-174), the TODO
  about the mask buffer at `:919` (was 896). "Indexer of 4 heads x 128" restated as 4 query heads and one pooled key
  (the wording that led to V1).
- **V18 (summary fact 7, I5, J4).** Was: "its 7 pending rows"; n_rs_seq "set to the draft length". Is: n_rs_seq is the
  draft length the server was started with, before the clamp to 7; on this machine that was 4. Evidence:
  `W/common_common.h:418-429`; `Q/start-llama.ps1:14,68`.
- **V19 (summary fact 6, C6, D5, ideas 7 and 13).** Was: Strata's FP4 prompt path scales the activations by the
  checkpoint's `input_scale`. Is: Strata only checks that the tensor exists; its kernel takes one FP32 scale per 64
  values from the data and an E4M3 scale per 16. So Strata's quality figures for 4-bit inputs (C5) say nothing about
  the stored scale. For llama.cpp's CUDA back end and for Basalt the same is stated by this project's NVFP4 file (C6);
  Basalt's prompt path was read here and takes its scale per token from the data. Evidence:
  `SS/prefill/moe_fp4_tc.cu:149-187,543-564`; `SS/program/generate.cpp:5135-5148`; a search for `input_scale` in
  `S/engine/src` and `S/engine/include` finds no other use; `B/include/basalt/prefill/moe_fp4.hpp:1-5`.
- **V20 (idea 3b).** Was: a two-stage head needs "more bytes than one BF16 copy". Is: true for a BF16 head; for an
  8-bit head the planes are the same bytes in another order. Evidence: `SI/kernels/vhead_bitplane.hpp:8-9` (lossless
  split); `B/include/basalt/kernels/q80p.cuh:3,15` (the row keeps its length).
- **V21 (summary fact 1, idea 4).** Was: "only the routed experts grow with the rows". Is: true for the weight bytes;
  the time of the dense pass grows too (Strata's table: 3 times for 8 rows), and each row reads its own selected K/V
  cells (L6). Evidence: `SI/spec/controller.hpp:27`; L6's arithmetic.

### What was added

- Findings: A8 (Strata's architecture), I8 (how llama.cpp ran this model on this machine), K8 (8-bit and 4-bit
  activations in llama.cpp's CUDA back end), L6 (K/V bytes per row), section M (four findings with numbers on our own
  model), open question 10.
- Inside existing findings: B10 (checkpoint at the end of the system prompt, the kept checkpoint, the changing header
  of a coding agent), C5 (quality of 4-bit activations on the GB10; first-token KL is not forced-token KL), C7 (the
  longer list of sensitive tensors, the error of the two 8-bit encodings, an NVIDIA checkpoint laid out like ours), F1
  (the spread of the MTP acceptance figures), F2 (+89% on one test), F3 (what a wrong draft vocabulary costs), F4
  (repeatability of a learned window policy), F5 (conditions of the 12-row default), F6 (the two cut rules and their
  settings), G3 and G4 (two more timings), H7 (drafts in batch windows with all experts in memory), I2 (the drafter's
  window and its causal block), I4 (the walk is greedy), I5 (the chunked kernel does not replay).

### How the experiments were tightened

- **All:** interleaved pairs, spread reported, and the closing number of idea 1 as the judge of lab results.
- **Idea 1:** a 100% line measured in the same harness; real shapes; kernels chained by data as in a layer; a variant
  with dependent launch. Before, the experiment could not tell a slow small kernel from a slow harness.
- **Idea 2:** the reference is the checkpoint as shipped, not the BF16 model; 8-bit activations are tested with the
  8-bit weights; a third encoding (scale per row); 5,000 positions with an interval, median and 99th percentile; the
  gate's origin (a first-token KL) is named and the gate left to the project.
- **Idea 3:** the token list is scored on text that did not choose it, by kind of request, with Basalt's conversation
  rows as a variant; the two-stage head is tested on an 8-bit head with 4-bit and 6-bit screens, real hidden vectors,
  and its maximum sets the fallback.
- **Idea 4:** the cost rule is compared with DFlash 2 alone on the same requests; without that arm the experiment
  showed coverage, not gain. c(T) includes the dense arithmetic and the K/V reads.
- **Idea 5:** the trace is teacher-forced at every position, thresholds are fitted and scored on different halves,
  both cut rules are simulated, and the MTP simulation can only kill the layer, since its acceptance figures are
  another model's best case.
- **Idea 6:** bit equality is checked between the two GPU kernels with an explicit fused multiply-add; the numpy check
  alone proves only the algebra.
- **Idea 7:** quality is decided by the forced-token harness, not by the error of one product; 4-bit inputs in decode
  are dropped as known; the routing trace also covers rows of different conversations.
- **Idea 8:** each layout is compared with its own byte bound, and mixtures are measured; before, two cases that read
  different bytes were compared directly.
- **Idea 9:** the contents of a checkpoint are listed, and the common-prefix histogram comes first, because a field
  that changes at the start of every request defeats every scheme.
- **Ideas 10 to 13:** real sizes and paired runs (10); corrected sizes and a threshold on the measured share (11); the
  conditions for 1% repeatability and bit equality across widths (12); the recurrence's share decides the chunked
  kernel, and the FP4 tile is judged by forced-token KL with both scale forms beside its speed (13).

### What stays unverified

- The tensor types of the Q6 file that llama.cpp ran here: the file is no longer on this machine (open question 9).
- Everything marked "their file": the figures from Basalt's log on this machine (M3, open question 6); that
  llama.cpp's CUDA back end and Basalt's converter do not read the stored input scale, and which rows llama.cpp feeds
  8-bit and which 4-bit inputs (C6, K8); Basalt's formats in K8; the error per product of the two-term FP4 form (open
  question 7); and the n-gram layer's state in idea 9. Those files were being written and checked at the same time as
  this one.
- The measurements recorded as comments in `Q/` (I8, M2): made on this machine by its owner, not repeated.
- Whether `W/`, `W2/`, `X/` and `N/` are the same commit of master: all were fetched on the same day, none records its
  commit, and the one named for `N/` comes from another file of this project. The thresholds of the chunked GDN kernel
  (K6) may change upstream.
- Every "their number" of Strata and Basalt: other hardware, and for Strata another model. None was reproduced.
- Which tap vector the drafter was trained on (open question 4), and what the stored `input_scale` costs or gains
  (open question 2): no source settles either.
- The ranking of section 3 was not re-derived; it is the first version's order with corrected numbers.
