# How Basalt decodes: passes, verification, kernels

Research notes for the engine's designers (key `11-basalt-decode`, written 2026-12-07). They describe how Basalt 0.7.1
produces tokens for Qwen4-35B-A3B on this machine, what that costs, and what our engine could do better.
Ideas only, in my own words: no Basalt code is reproduced here. Nothing was run on the GPU and no server was touched.
A second engineer checked the file against its sources the same day and corrected it in place; the last section,
"Verification (fact check)", says what was checked, what was changed and what stays unverified.

## How to read the citations

- `B/...:N` is a file and line under `<basalt>-0.7.1/`.
- `LOG:N` is a line of `%USERPROFILE%/.cache/basalt/468b30e6d35948a0/engine.log`, the engine log that
  `B/build/serve.log:4` names. It is appended to while the server runs; old line numbers stay valid. The lines of the
  0.7.1 build start at LOG:13750, the latest start is LOG:16779.
- `PACK` is `<models>/Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4-DFlash2.basalt`, the model file this
  machine's server loads (LOG:16785).
- `ENGINE:N` is a line of `<dev>/Nibbler/AGENTS.md`.
- `REF:N` is a line of `<ref>/transformers/qwen4_moe/modeling_qwen4_moe.py`, the official model code.
- `WEB/...:N` is a line of a public page saved under `<ref>/web/`.
- `[M1]`..`[M13]` mean "measured here" with the command below. `PY` is `<basalt>/.venv/Scripts/python.exe -I`,
  `S` is `<ref>/scratch/11-basalt-decode` (the writer's scripts), `V` is
  `<ref>/scratch/11-basalt-decode-verify` (the checker's scripts). The scripts only read files (pack
  header and metadata, the log, JSON). The log grows while the server runs, so the log statistics are tied to two
  cuts of it: `V/engine_1361.log` ends at the 1,361st request line (2026-12-07 about 21:00, the state the writer
  measured) and `V/engine_1701.log` at the 1,701st (about 22:05). `PY V/trunc_log.py LOG V/engine_1361.log 1361`
  makes such a cut; line numbers in a cut are those of LOG.

| Tag | Command | What it gives |
| --- | --- | --- |
| M1 | `PY S/pack_sections.py PACK` | the pack's sections and their sizes |
| M2 | `PY S/pack_meta.py PACK` | bytes of every weight group by tensor kind, the drafter's tensors, the model's settings |
| M3 | `PY S/dense_index.py PACK` | the BF16/FP32 tensors of the `dense` section by kind |
| M4 | `PY S/bytes_budget.py PACK` | bytes one window and one drafter pass read, and their time at 272 GB/s |
| M5 | `PY S/log_requests.py V/engine_1361.log` and `PY S/log_requests.py V/engine_1361.log 13750` | per-request speed, acceptance and time per window (whole log; 0.7.1 only) |
| M6 | `PY S/log_batch.py LOG` | the engine's own timing lines of rounds with several requests |
| M7 | `PY S/community_runs.py <basalt>-0.7.1/docs/community/runs/qwen4-35b-a3b` | Basalt's 42 community benchmark runs |
| M8 | `PY V/draft_vocab.py PACK` | the pack's draft vocabulary: how many head rows a listed drafter head would score |
| M9 | `PY V/community_ms.py <basalt>-0.7.1/docs/community/runs/qwen4-35b-a3b d94d6fec9151.json e9d9f84496d1.json 3b45fcacc7e8.json` | time per window of three community runs, with the fields read as the benchmark defines them |
| M10 | `PY V/short_rounds.py V/engine_1701.log` and `PY V/list_small.py V/engine_1701.log` | lone requests with fewer than 2.5 rows per window |
| M11 | `PY V/round_vs_len.py V/engine_1361.log` | time per window against prompt length and against windows per request; the 61-token benchmark prompt run alone |
| M12 | `PY V/m6_fits.py` | straight lines through the seven rows of the table in 2.8 |
| M13 | `PY V/windows_stats.py V/engine_1361.log` | how many windows the requests of M5 have (for the error of the window count) |

How sure: **high** = read in the source and confirmed by the log or a second source; **medium** = read in one place;
**low** = my inference, and the text says what it rests on. UNVERIFIED marks what I only remember.

Words: a **window** is one pass of the main model over T rows (the last accepted token plus T-1 drafts). A **round** is
one window plus the drafter pass and the commit that follow it. A **row** is one token position of a window.

## 1. Summary: the ten facts that matter most

1. On this machine one Basalt round takes 22 to 36 ms (mean per request of 200 tokens or more) and depends little on its rows: a line through the per-request means gives about 20 ms + 1.4 to 1.8 ms per row [M5]. That line compares different requests, so it also carries what differs between them (prompt length moves a round by -2 to +1 ms [M11]; rounds behind a long prompt-lookup match skip the drafter pass, 2.6); what a row costs inside one request is not measured. Speed is therefore tokens kept per round: 72 tok/s at 1.9 kept, 277 tok/s at 7.7 kept [M5].
2. A 1-row window reads 2.87 GB of weights in Basalt's formats (int8 dense 1.42, experts 0.57, head screen 0.41, hyper-connections 0.34, BF16 rest 0.13), which is 10.6 ms at this machine's 272 GB/s; the drafter pass adds 0.84 GB (3.1 ms) [M4]. The fit of fact 1 gives about 22 ms for a 1-row round, so 13.6 ms are weight bytes at the peak rate and about 8 ms are not explained by bytes. No 1-row round is in the log: the smallest lone requests have 1.9 to 2.4 rows per window [M10]. The unexplained part depends on the request: about 3 ms for Basalt's short benchmark prompt, about 7 ms for typical agent requests (2.12).
3. Every further row of a window adds weight bytes only for its routed experts: up to 0.57 GB, 2.1 ms at 272 GB/s [M4]. Dense projections, hyper-connections and head are streamed once per window for all rows. What a row costs in time is known only loosely: 1.4 to 1.8 ms from the fits across requests [M5], 1.9 ms on the one comparable machine among Basalt's community runs (2.9), and in Basalt's own benchmark with copies of one request, where added rows bring no new expert bytes, still 0.5 ms of arithmetic per row (2.8).
4. The window is one CUDA graph per row count (1 to 8). The log's "367 programmatic dependent launches" per graph (LOG:17163, LOG:17170) counts the launches that carry the early-start attribute, not the graph's kernels; reading the recorder gives roughly 650 to 900 kernel launches per window (2.3, **low**). The host launches the graph once, gathers the n-gram rows of layer 1 while it runs, waits once and reads T 32-bit picks from mapped memory (`B/src/models/qwen4exp/decode/verify/execution.cpp:173`, `:226`, `:413`, `:475`). A sampled, penalised or biased request adds one sampling kernel behind the graph (`:203`).
5. Almost nothing is rolled back. A window never writes the recurrent state; a small commit graph of five kernel calls replays the kept rows afterwards (`B/src/models/qwen4exp/decode/verify/commit.cpp:117-142`; Basalt's own comment still says two launches, `B/src/models/qwen4exp/decode/verify/common.hpp:59-61`), and a 1-row window writes in place (`B/include/basalt/kernels/gdn_window.hpp:7`, `commit.cpp:166-181`). The exceptions are two small per-row snapshots the window takes, of the n-gram history and of the tail of each attention layer's indexer; the commit restores from them (2.5).
6. Run-time formats on this machine: experts NVFP4 computed as W4A16 (weights decoded exactly to 16-bit floats, fp32 sums); dense projections int8 rows with one FP32 scale per row, fed int8 activations; hyper-connections E4M3 rows with one BF16 scale per row; head Q8_0 held as bit planes with an exact two-stage screen (section 2.1).
7. Rows that route to the same expert share one read of its weights: the (row, expert) pairs are grouped by expert on the device and a work item is some weight rows of ONE expert times a tile of entries (`B/src/kernels/cuda/expert_tile.cuh:6`, `B/include/basalt/kernels/moe_ffn.hpp:42-46`).
8. The window is capped at 8 rows and the DFlash 2 drafter makes exactly 7 drafts per pass (`B/docs/models/qwen4-35b-a3b.md:62`, `:106-107`). On copyable text this cap binds: the best requests here keep 7.71 tokens per window [M5]. How many of the 7 drafts enter a window is decided by a fixed survival rule, not by cost: drafts are taken while the product of their calibrated acceptance rates stays at or above 0.35 (0.25 for a request whose drafts do better than calibrated), and no round time is measured for this model (2.6). With a round of about 20 ms plus 1.4 to 2.1 ms per row, a draft pays here from a much smaller chance (idea I11), and longer windows are the largest single lever on copyable text (idea I1).
9. The DFlash 2 drafter is about 85 separate kernel launches, not a graph (`B/src/models/qwen4exp/decode/dflash2.cpp:665-788`). It can be launched only after the host has read the window's picks, because its first input is the last kept token, copied from the host (`dflash2.cpp:675`, `:684`); this server also writes the kept tokens to its pipe before it launches the drafter (`B/src/program/serve/batch_round.cpp:1169`, `:1172`). Basalt's own timer shows 1.0 to 2.3 ms of host time for launching the drafter in rounds of 2 to 8 requests [M6]. On this machine's pack it scores its 7 rows over all 248,320 head rows (`dflash2.cpp:429-433`, zero "draft head over" lines in LOG), once per request (`dflash2.cpp:925-931`), although the pack carries a draft vocabulary of 40,282 tokens with which those bytes would fall from 540 MB to 85 MB [M8].
10. Quality limits Basalt measured for Qwen4: 4-bit activations into the experts in decode are too lossy (KLD 0.0718 -> 0.1074 over the whole suite), so decode keeps 16-bit activations; an int8 KV cache costs +0.0016 +- 0.0012 KLD on chat; the whole published pack is KLD 0.0721, top-1 93.71% against BF16 (`B/docs/precision/qwen4-35b-a3b.md:61-75`). That int8 activations into every other product are lossless within noise was measured on the sibling model, not on Qwen4 (2.10).

## 2. Findings

### 2.1 The model file this machine runs: every weight group at run time

Sure: **high** (sizes from the file itself [M1][M2][M3]; kernels from the source lines named).

The Basalt docs describe the *published* pack (int8 head, FP8 hyper-connections, int8 dense). This machine's pack differs
in one point that matters: it has **no `head_i8` section**, so its head is the Q8_0 tensor of the `gguf` section
(sections: [M1]; LOG:16923 "native head: Q8_0, 540344320 bytes"; the log would say "int8 rows" otherwise,
`B/src/models/qwen4exp/load/sessions.cpp:517`).

| Group | Format in memory | Bytes | Read per window | Source |
| --- | --- | ---: | --- | --- |
| Routed experts, 40 layers x 256 | NVFP4: 4-bit E2M1 codes, one UE4M3 scale per 16 values, one FP32 scale per matrix. A block is 64 values in 36 bytes (4 scale bytes, 32 code bytes). One blob per expert: gate [512][2048], up [512][2048], down [2048][512], then the three FP32 scales; 1,769,488 bytes | 18.12 GB | 8 experts per row and layer: 566 MB per row | `B/include/basalt/kernels/moe_ffn.hpp:5-7`; [M2] (experts.layout line), [M4] |
| Dense projections: GDN qkv, gate, out; QSA q, k, v, out; shared expert gate, up, down; indexer q, k | int8 codes [out][in] row-major and one FP32 scale per row (amax / 127, round to nearest even, clamp to +-127); the only copy of the attention, GDN and shared-expert projections (the indexer's q and k also exist as BF16, next row) | 1.42 GB | all of it, once; except the indexer's q and k (13 MB), which a window computes from their BF16 copies (`B/src/models/qwen4exp/decode/verify/record_qsa.cpp:126`, `:144`) | [M2] (`dense_i8` meta text and table); `B/src/models/qwen4exp/load/dense_i8.cpp:46-51` (decode reads this copy as a matrix of the int8-row form) |
| Hyper-connection down [256][8192] and up [8192][256], two pairs per layer, one pair for the head | E4M3 codes and one BF16 scale per row (amax / 448); the only copy | 0.34 GB | all of it, once | [M2] (`hc_fp8`); `B/src/models/qwen4exp/kernels/hc_fp8_mix.cu:8` |
| Router [256][2048] per layer, shared-expert gate row, GDN alpha/beta, hyper-connection inject, PLE key and value, a second BF16 copy of the indexer q, k | BF16 | 0.13 GB with the FP32 items below | all, once | [M3] |
| Norm gains, GDN conv kernel [8192][4], GDN a and dt | FP32 | (in the 0.13 GB) | all, once | [M3] |
| Output head [248,320][2048] | Q8_0 (32 int8 + one fp16 scale per block), rewritten at load into bit planes per row: scales, then bits 2-5, bits 6-7, bits 0-1 of every code | 0.54 GB | the screen reads scales and the top 6 bits: 413 MB; then a few rows exactly | `B/src/models/qwen4exp/decode/native_head.cpp:167-175`; `B/include/basalt/models/qwen4exp/kernels/q80_vhead.hpp:1-13`; [M4] |
| Token embedding [248,320][2048] | Q8_0 in mapped host memory, the first 8,192 rows also in VRAM | 0.54 GB | one row per token | LOG:16785; `native_head.cpp:286` |
| n-gram table (PLE), 160,003,584 rows of 128 | IQ4_NL, 72 bytes per row, left in the file. The host fetches the rows of each window: from a cache of fetched rows (1,048,576 rows by default), else with 4 KiB reads from the SSD (`--ple-io direct` is the default) | 11.52 GB | 16 rows per token (2 n-gram orders x 8 hash heads, 1,152 bytes); they reach the graph as 2,048 floats per token in mapped memory | [M2]; LOG:16790, LOG:16792; `B/include/basalt/models/qwen4exp/kernels/ngram.hpp:5`, `:37-39`; REF:803; `B/src/program/cli/help.cpp:27-30`; `B/docs/models/qwen4-35b-a3b.md:59` |
| DFlash 2 drafter | fc, q, k, v, o, gate, up, down Q8_0; conv kernel projections and selector BF16; two codebooks [248,320][256] BF16 | 0.55 GB | 295 MB of matrices per pass, a few codebook rows | [M2], [M4] |
| MTP drafter (not used here by default) | Q8_0 and BF16 dense, Q2_0 experts, its own draft vocabulary | 0.27 GB | - | [M1]; `B/docs/precision/qwen4-35b-a3b.md:23` |
| KV cache of the 10 attention layers | int8 on this machine (`kv=int8`) | grows with context | selected positions only | `B/build/serve.log:3` |
| Recurrent state of the 30 GDN layers | FP32, per layer 32 heads x 128 x 128 values plus the conv history [8192][3] | 66 MB (62.8 MiB) | read per window, written by the commit | `B/include/basalt/kernels/gdn_window.hpp:5-9`; `B/docs/precision/qwen38-flash-next.md:26-38`; sizes from [M2] (state_size 128, inner 4096) |

Activations (sure: **high** for the formats, read in kernel headers; these are Flash-Next's rules, which the Qwen4 page
says apply at this model's widths, `B/docs/precision/qwen4-35b-a3b.md:3-4`):

- The residual: 4 streams of 2048 FP32 values per row (`B/include/basalt/models/qwen4exp/kernels/hc_fused.hpp:30`).
- Into every int8 product: "q8_1" rows, int8 codes with one scale per 32 values; each 32-value block's dot is an exact
  int32, then scaled and summed in floating point (`B/include/basalt/models/qwen4exp/kernels/dense_tc.hpp:1-17`;
  `B/docs/precision/qwen38-flash-next.md:31`, `:49`).
- Into the routed experts in decode: 16-bit floats, with the weights decoded exactly to 16-bit floats (E2M1 code times
  UE4M3 scale), tensor-core products with FP32 accumulation in four chains added as (c0+c1)+(c2+c3), then the
  expert's FP32 scale (`B/src/kernels/cuda/expert_tile.cuh:11-20`, `:85`, `:94`). The decode instruction needs the
  "a" variant of the architecture (`expert_tile.cuh:4`).
- Into the hyper-connection products on this pack: E4M3 codes with one scale per token or per K segment, 16 segments
  per stream row (`B/include/basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp:4-7`, `hc_fp8_mix.cu:10-16`).
- Prompt reads of 1,024 tokens or more use 4-bit activations into the experts (W4A4); decode never does
  (`B/docs/models/qwen4-35b-a3b.md:114`).

Loaded state on this machine (sure: **high**, all log lines): all 10,240 experts are in GPU memory (16.88 GiB,
LOG:16928, LOG:16935), and a second page-locked copy of all experts sits in RAM (17.55 GiB, LOG:16938, LOG:17152). The
"device-planned MoE tail" is off because every expert is resident (LOG:17158); the windows run the "zero-doorbell
graph" (LOG:17159). 7,800 MiB of GPU memory are free with everything loaded (LOG:17267).

Where the pack came from (sure: **high**, the pack's own metadata [M2]): it was converted from our checkpoint
(`RadixArk-Qwen4-35B-A3B-NVFP4`). The experts' codes and scales are the checkpoint's, unchanged, only re-packed into
64-value blocks; the checkpoint's `input_scale` is not used. The dense tensors were rounded from the checkpoint's BF16
(901 tensors). The n-gram table is stored in the checkpoint as FP8 (E4M3 codes times one FP32 scale, 0.005126953125)
and was rounded to IQ4_NL. PLE in this file means the model's per-layer n-gram embedding. It is used at one layer,
the second (index 1 counted from 0): the checkpoint's `ple_layer_ids` is [2] and the model code compares it with the
layer index plus one (REF:1534; `B/docs/models/qwen4-35b-a3b.md:29`).

### 2.2 One round, step by step

Sure: **high** for the order (read in the round function, the session and the verifier), **medium** for the drafter
launch count (counted by reading one function).

Which loop runs here. This server runs Basalt's "continuous" engine with 64 slots (`B/build/serve.log:12-13`,
LOG:17160, LOG:17171), and such an engine runs every request in a slot, also a request that is alone
(`B/serve/engine/process.py:1510`). The code is the slot engine's round (`B/src/program/serve/batch_round.cpp`). A
slot that is alone in its round takes the verifier's single-conversation window and the single-conversation drafter
pass (`B/src/models/qwen4exp/serve/qfn_session.cpp:96-101`, `:164-167`; `B/docs/architecture/continuous.md:117-119`).
Basalt also has a one-request loop (`B/src/program/serve/decode_loop.hpp`) that launches the next draft first and
prints the tokens while the GPU drafts (`decode_loop.hpp:217-246`); that loop does NOT serve requests here.

One round of a lone slot (`batch_round.cpp`, `qfn_session.cpp`, `B/src/models/qwen4exp/serve/qfn_solo.cpp`):

1. Take the slot only if the KV pool backs the positions it may write (`batch_round.cpp:916-922`).
2. Choose the window size T from the drafts at hand with the drafter's own rule (`batch_round.cpp:86-88`; section 2.6).
3. Ask the prompt-lookup drafter for a proposal; under the conditions of 2.6 it replaces the drafter's window
   (`batch_round.cpp:93-105`). A grammar may prune or extend the drafts (`:114-134`). Each row gets its penalty
   history (`:146-151`).
4. Run the window (`batch_round.cpp:1104`, `qfn_solo.cpp:79-154`). Inside the verifier (`execution.cpp:104-252`):
   - write tokens, step numbers and positions into mapped host memory (`execution.cpp:34-58`);
   - hash each row's n-grams and ask the table for those rows ahead of time (`execution.cpp:124-141`);
   - launch ONE graph for this T (`execution.cpp:173`);
   - for a sampled, penalised or biased request, launch one sampling kernel behind the graph (`execution.cpp:184-205`);
   - queue the drafter's context update for ALL T rows of the window, before anyone knows how many are kept; it
     waits for an event that the graph records when its last layer is done, so it runs beside the head
     (`qfn_solo.cpp:129-139`, `execution.cpp:207-211`; section 2.5);
   - gather the n-gram rows on the host and raise a hand-off flag; the graph's MAIN stream waits for that flag at
     layer 1 and then copies the rows from mapped memory (`execution.cpp:226`, `:233`, `:385-390`;
     `B/src/models/qwen4exp/decode/verify/record_layer.cpp:72-78`);
   - block in one stream synchronisation (`execution.cpp:413`), then read T picks from mapped memory (`:475`).
5. Accept drafts on the host: drafts are kept up to the first one that differs from the pick of the row before it
   (`batch_round.cpp:1143`, `:209-211`). Kept tokens = accepted + 1.
6. Tell the session what was kept (`batch_round.cpp:1161`, `qfn_solo.cpp:158-172`): the window rule's threshold
   learns from the outcome, and the main model's commit is staged and tied to an event recorded behind the window,
   but not launched yet (`commit.cpp:183-202`).
7. Write the kept tokens as one text line to the engine's stdout (`batch_round.cpp:1169`, `:322-332`); the engine
   is a child process of the Python server, which reads those lines (`B/serve/engine/lifeline.py:137-141`,
   `B/serve/engine/process.py:23`). At this point the drafter pass is not launched yet.
8. Launch the drafter pass from the last kept token (`batch_round.cpp:1172`, `qfn_solo.cpp:233-245`): the token is
   copied from host memory (`dflash2.cpp:675`, `:684`), about 85 kernels are launched one by one, the commit graph
   is launched right behind them (`qfn_solo.cpp:240`), and the host blocks a second time to read the 7 draft ids and
   their stated chances from pinned memory (`qfn_solo.cpp:243`; `dflash2.cpp:782-783`, `:954`). No drafter pass
   is launched when the round ends on a long, reliable prompt-lookup match (2.6).
9. Per-slot bookkeeping: the policy that chooses between lookup and drafter observes the outcome, and an optional
   line per window is written to a draft log (`batch_round.cpp:1181`, `:335-435`).

So a round has two blocking waits (window, draft), one graph launch for the window, one for the commit, about 85
plain launches for the drafter, and one write to a pipe between the window and the drafter. The GPU has no work of
this request from the window's end until the host has read the picks, compared them, written the tokens and launched
the first drafter kernel (only the drafter's context update may still be running), and again from the drafter's end
to the next graph launch; Basalt has counters for exactly these two gaps
(`B/src/models/qwen4exp/decode/verify/profile.cpp:46-51`). As the code stands the drafter cannot be queued behind
the window, because its anchor is the last KEPT token, which only the host knows (idea I3).

### 2.3 The window graph

Sure: **high** (recorder source), except where marked.

- One graph per T, captured at start for T = 1..8, instantiated with node priorities and uploaded
  (`B/src/models/qwen4exp/decode/verify/capture.cpp:42-101`; LOG:17163-17170). A second set exists for the case that
  some expert left GPU memory (`capture.cpp:14-28`). Each request slot that runs alone keeps its own set, up to 4
  sets of 48 MiB (`qfn_solo.cpp:26-31`).
- The log's "367 programmatic dependent launches" per graph is NOT the number of kernels in the graph. It counts the
  launches that Basalt's own launcher gave the early-start attribute (PDL: the next kernel starts while the one
  before it still runs and waits inside itself, so it can stage constant weights early; `capture.cpp:64-67`,
  `B/include/basalt/kernels/pdl.hpp:29-33`, `:111-124`, `:148`; LOG:17163). That is about 9 per layer. The kernels of
  the FP8 hyper-connection chain also start early but go through another launcher and are not counted
  (`B/include/basalt/kernels/fp8_tma/common.cuh:336-349`); plain launches are not counted either. The table below
  adds up to roughly 650 to 900 kernel launches per window (**low**: counted by reading the recorder, never run).
  PDL is switched off when the profile is on (`record.hpp:65`).
- Order on the main stream: inputs, then for each layer "mixer and router", then "experts and combine" with the next
  layer's mixer queued behind (`record.cpp:27-28`, `:34-58`). Side streams with fork and join events run the shared
  expert, parts of an attention layer and the value projection of the n-gram embedding beside the main stream, at a
  raised stream priority (`record.cpp:14-23`; `record_layer.cpp:82-99`; LOG:17157).
- Because every expert is resident, the device plans the experts itself and the host is not asked anything about
  them during the window (`execution.cpp:263-265`; `record_layer.cpp:355`, `:382`; the engine's own timing line
  says "host per layer 0.00 ms", LOG:16145).
- The one thing the graph does wait for is the host's n-gram rows: at layer 1 the MAIN stream runs a kernel that
  waits for a flag in mapped memory and then copies the rows (`record_layer.cpp:72-78`). Basalt has a side branch
  for this wait (`record_inputs.cpp:52-57`), but it is recorded only with the device-planned expert tail, which is
  off here (LOG:17158), or with an experiment switch (`record_inputs.cpp:43-47`); a gather on the device exists
  behind another experiment switch (`record_layer.cpp:70-71`).

Kernels of one window, in order (my count of launches per stage, **medium**; the total above is **low**):

| Stage | Launches | What one launch fuses | Source |
| --- | --- | --- | --- |
| Inputs | about 5 | a "finisher" that claims what the previous commit graph has not replayed yet (2.5); copy tokens/steps/positions from mapped memory; copy one control word of the head; gather embedding rows from the Q8_0 table on the device; copy the row into the 4 streams | `record_inputs.cpp:60-67`, `:69-80`, `:99-101` |
| n-gram embedding (layer 1 only) | about 6 | wait for the host's flag and copy the rows from mapped memory; key projection on the main stream, value projection on a side stream; write into the residual, advance the history and snapshot it per row | `record_layer.cpp:69-112` |
| Hyper-connection read (twice per layer, once for the head) | 2 for up to 4 rows, 4 for more; plus 1 where the next product takes int8 rows | apply the previous block's output to the streams (in a 1-row window the experts' weighted sum is formed here too), norm per stream, down product, SiLU, up product, sigmoid gate, mix of the streams, injection dots. A separate small launch then quantises the mixed rows to int8 activation rows | `B/include/basalt/models/qwen4exp/kernels/hc_fused.hpp:1-19`; `B/src/models/qwen4exp/kernels/hc_fused.cu:2108-2117`; `hc_fp8_mix.cu:9-16`, `:960-964` |
| GDN layer middle (30 layers) | 1 | "mid chain": qkv and gate projections, causal conv, gates, recurrence against the unchanged state, norm, output projection; one block per SM, phases handed over through counters in global memory | `B/include/basalt/models/qwen4exp/kernels/mid_chain.hpp:1-12`; `record_layer.cpp:160-200`, `:265` |
| Attention layer middle (10 layers) | about 15, on 4 streams | indexer query; V projection; indexer key and append; block scores and top-k selection of positions; K projection with norm, rotary positions, int8 append; Q projection; resolve the selected cells; attention in chunks with the gated merge that also writes the output projection's activations; output projection | `record_qsa.cpp:102-197`, `:330-363` |
| Router | 2 | BF16 product of 256 rows (together with the shared expert's gate row); softmax, top-8, renormalise and the expert plan (pairs grouped by expert) | `record_layer.cpp:355-382`; `moe_ffn.hpp:27-35` |
| Shared expert | 1 to 2, side stream | gate/up product with SwiGLU, down product | `record_layer.cpp:478-506` |
| Routed experts | 2 | gate and up with SwiGLU for all pairs; down for all pairs | `record_moe.cpp:153-154` |
| Combine | 0 or 1 | weighted sum of the 8 expert outputs plus the gated shared expert; in a 1-row window it is folded into the next hyper-connection read | `record_moe.cpp:219-226` |
| DFlash taps | 5 copies in the whole window | the mixed rows entering layers 20, 24, 28, 32, 36 are copied for the drafter | `record_layer.cpp:243-244`; [M2] (target_layers 19..35) |
| Head | about 5 to 8 | hyper-connection read for all rows, quantise, two-stage head (screen, then the exact rows), greedy pick written to mapped memory | `record_head.cpp:58`, `:133-153` |

The hyper-connection formulas, as Basalt's header states them (`hc_fused.hpp:5-11`, eps at `:45`) and as the official
model code has them (REF:76-96 the norm, REF:1512-1521 the read, REF:1567-1568 and REF:1573-1574 the write), with
hc = 4 streams of n = 2048 values each:

- write of the previous block: R'[c] = R[c] + block_output x 2 sigmoid(inject[c] / hc), one factor per stream c;
- norm per stream: xn[c] = R'[c] x (1 + g[c]) / sqrt(mean of R'[c]^2 over its n values + 1e-6). The checkpoint
  stores g; the gain is 1 + g, not g (REF:95), and the epsilon sits inside the root (REF:88);
- low = silu((W_down . xn) / hc), with W_down [256][8192] over all four streams;
- mixed[d] = mean over streams c of xn[c][d] x sigmoid((W_up . low)[c][d]), with W_up [8192][256];
- inject[c] = W_inject[c] . xn for the block that follows this read: its output is written back with
  2 sigmoid(inject[c] / hc), which Basalt folds into the next read.

### 2.4 The kernels worth copying as ideas

**Routed experts** (sure: **high**; `B/src/kernels/cuda/expert_tile.cuh:4-20`, `expert_tma.cuh:7-13`,
`moe_tile.cu:44-57`). Basalt credits two other projects for the design (`expert_tile.cuh:6`, `expert_tma.cuh:7`).

- Blocks are persistent: the grid is a fixed number of blocks per SM and each block pulls work items until none are
  left. A work item is a group of weight rows of one expert times a tile of entries (rows of the window that chose
  this expert).
- Inside a block, producer warps copy the weight bytes into shared-memory stages with 16-byte asynchronous copies
  and signal a barrier per stage; consumer warps decode codes to 16-bit floats and run the tensor-core products.
  The producer runs ahead into the next item. Basalt notes that one bulk copy per 144-byte row piece "streams at a
  third of the rate" (`expert_tma.cuh:12-13`).
- Shapes for this model: gate/up below 256 pairs uses 64 weight rows x 8 entries with 4 stages and 4 producer warps
  and reads the FP32 input rows directly; down uses 512-wide K with 2 stages (`moe_tile.cu:48-56`).
- The down kernel issues its first weight copies before it waits for the gate/up kernel to finish (PDL).
- A pair's result has the same bits at any pair count or tile shape (`moe_ffn.hpp:45-46`).

**Dense projections** (sure: **high** for the scheme, **medium** for which variant runs each shape):
int8 weights times int8 activations, an exact int32 per 32-value block, summed in an order fixed by the matrix
shape alone so a row's result never depends on the window (`dense_tc.hpp:1-17`). Which kernel does it: this pack's
int8-row matrices go through a kernel family of their own at every window width
(`B/src/models/qwen4exp/kernels/dense_tc.cu:1565-1569`). For windows of 1 to 8 rows a warp owns one weight row, holds
it in registers before the activations arrive (its loads are in flight while the previous kernel finishes) and
computes with integer dot products; only windows past 8 rows, that is batch windows, use tensor cores, with the
same arithmetic (`B/src/models/qwen4exp/kernels/dense_sk.cu:1-11`). The projections of a GDN layer sit inside the
mid chain instead (2.3). Two projections of the same input run as one launch (`dense_tc.hpp:40-44`). A separate
launch can prefetch a weight range into the L2 cache while other kernels compute (`dense_tc.hpp:71-73`). The
hyper-connection read's header offers up to four such ranges (`hc_fused.hpp:19`), but that is the read on 8-bit
copies; the FP8 chain this pack runs has no prefetch (`grep -c prefetch B/src/models/qwen4exp/kernels/hc_fp8_mix.cu`
gives 0).

**Output head** (sure: **high**): a row's exact logit is bounded from the top 6 bits of its codes: with the low two
bits unknown the sum lies within 1.5 * sum|y| of a centre value. The K-th largest lower bound is a threshold; only
rows whose upper bound reaches it are scored exactly. The K best entries, their order and values are exact
(`q80_vhead.hpp:8-13`). K is 1 for a greedy request and top_k for a sampled request whose list is 64 or shorter;
every row is scored exactly (no screen) when the list is longer, when the request has a logit bias or active
penalties, when the window has more than 8 rows and in every batch window
(`B/src/models/qwen4exp/decode/verify/sampling.cpp:44-54`, `record_head.cpp:133-139`;
`B/docs/precision/qwen38-flash-next.md:241-244`). Exact rows per column on real inputs: 2 on average at K=1, 301 at
K=20, 1,214 at K=64 (`qwen38-flash-next.md:244`); this server's default top-k is 20 (`B/build/serve.log:3`). Basalt's
measured gain on Flash-Next: 350 us per window against 439 us (`qwen38-flash-next.md:251`).

**Published pack's head** (not this machine's): int8 rows with one FP32 scale per row; the window's input is
quantised to int8 with ONE scale per token, so a logit is one int32 sum over all 2048 values, and both scales are
applied at the end (`B/src/models/qwen4exp/kernels/dense_w8a8.cu:1-6`).

### 2.5 Verifying several rows, and what happens after a partial acceptance

Sure: **high** unless marked.

- **Which kernels take several rows:** all of them. On this pack the hyper-connection read is the FP8 chain, which
  takes up to 512 rows in one call: two kernels up to 4 rows, four kernels above, the last of them in tiles of 16
  columns (`B/include/basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp:20`, `hc_fp8_mix.cu:9-16`, `:47`, `:630`,
  `:960-963`). The "1 to 8 rows, a wider window in tiles of 8" of `hc_fused.hpp:28` and of
  `B/docs/architecture/continuous.md:113` is the read on 8-bit copies, which runs only for a pack without FP8
  hyper-connections (`hc_fused.cu:2108-2117`). The int8-row projections take 1 to 8 rows per pass over the weights
  and switch to a tensor-core kernel past 8 (`dense_sk.cu:1-5`); the GDN middle takes up to 8 (`mid_chain.hpp:19`);
  the two-stage head takes 1 to 8 columns (`q80_vhead.hpp:32`); the experts take any number of (row, expert) pairs.
  One conversation's window is at most 8 rows (`B/include/basalt/models/qwen4exp/kernels/verify_kernels.hpp:27-29`).
- **Row invariance:** every kernel adds a row's sums in an order fixed by the matrix shape, so a row's bits do not
  depend on T or on its neighbours. Result: greedy output is bitwise the same with drafting on or off
  (`B/docs/models/qwen4-35b-a3b.md:91-92`); Basalt measured 5,100 of 5,100 rows bitwise equal between windows of 1
  and 3 rows on the sibling model (`B/docs/precision/qwen38-flash-next.md:129`).
- **Experts shared between rows:** the router's second launch builds, on the device, the list of (row, expert)
  pairs grouped by expert (`record_layer.cpp:382`; `moe_ffn.hpp:37-40` describes the same grouping for prompts). The
  gate/up kernel then reads each chosen expert's weights once and multiplies them with all rows that chose it.
  How much rows of one conversation overlap is not measured in anything I read. For independent rows Basalt's docs
  give E(1-(1-k/E)^R) distinct experts per layer (`B/docs/architecture/batching.md:256-257`), which for 8 of 256 is
  57.4 distinct experts for 8 rows instead of 64 [M4]; "draft rows of one conversation overlap more than rows of
  different conversations" (`batching.md:257-259`).
- **GDN state (30 layers):** the window computes the recurrence for its T rows starting from the stored state and
  carries the running state inside the kernel only. It stores, per layer and row, the conv inputs, the q/k/v
  vectors, the gate and beta (`record_layer.cpp:181-186`). "A window never writes the recurrent state, so a rejected
  draft never touches it and nothing is snapshotted" (`gdn_window.hpp:7`). Once acceptance is known, a commit replays
  the first n_keep rows into the FP32 state and shifts the conv history by the kept rows, all GDN layers in one launch
  (`gdn_window.hpp:117-121`).
- **The commit graph:** its own small graph on its own stream, five kernel calls (`commit.cpp:98-162`): (1) copy
  n_keep, the kept positions and per-layer flags from mapped memory (`:117`); (2) start the work counters of the GDN
  replay (`:118`); (3) the indexers of all 10 attention layers in one launch (`:121-140`); (4) copy the n-gram
  history as it stood after the last kept row (`:141`); (5) replay the 30 GDN layers from 32 persistent blocks that
  claim one layer item at a time, "so it trickles beside the draft" (`:142`; `common.hpp:59-61`, whose comment still
  says two launches). The host stages the commit after the window and ties it to an event recorded then
  (`commit.cpp:183-202`), launches it only after the next draft's kernels are queued (`commit.cpp:204-209`,
  `qfn_solo.cpp:238-240`), and the next window does not wait idle for it: its first node is a "finisher" that
  claims whatever GDN items the commit has not replayed yet (`record_inputs.cpp:60-67`).
- **1-row windows** write the state and conv history in place inside the mid chain, and then need no commit graph at
  all (`mid_chain.hpp:36-38`; `commit.cpp:166-181`).
- **Attention layers (10):** K and V cells are stored by position, so rows of a rejected draft are simply
  overwritten by the next window. The indexer is the exception: the window appends its rows to the indexer's open
  block as it goes and saves that block's tail first (`record_qsa.cpp:73`, `:148-176`); the commit restores the tail
  and appends only the kept rows (`commit.cpp:135-140`, `:166-168`). Sure: **medium** (read once, not traced through
  every branch).
- **n-gram history:** layer 1's embedding keeps a short history of its inputs. The window advances it and writes a
  snapshot per row (`record_layer.cpp:105-112`); the commit copies back the snapshot of the last kept row
  (`commit.cpp:141`).
- **Drafter context:** the DFlash 2 drafter keeps its own K/V rings. In a lone slot's window they take the taps of
  ALL T rows before acceptance is known: the update is queued at window launch behind an event that the graph
  records when its layers are done, so it runs beside the head (`qfn_solo.cpp:129-139`, `record.cpp:53-56`,
  `dflash2.cpp:600-608`). Rows of rejected drafts are not removed: they sit at positions that the next draft's own
  block writes before it reads them (`B/include/basalt/models/qwen4exp/decode/dflash2.hpp:99-103`).
  In a batch window only the kept rows are written, after acceptance (`qfn_session.cpp:135-143`). Basalt's note on
  the placement: started beside the layers, the update would slow them by as much as it saves (`record.cpp:53-54`).
- **No tree:** the window is a chain. The GDN kernels accept a parent index per row for tree verification
  (`gdn_window.hpp:62`), but this model's code passes none (`B/src/models/qwen4exp/decode/verify/batch_execution.cpp:111`).

### 2.6 Where drafts come from and how the window size is chosen

**DFlash 2** (default with one GPU; sure: **high** for the shape [M2], **medium** for the pass, read in
`B/include/basalt/models/qwen4exp/decode/dflash2.hpp:4-23` and `dflash2.cpp:553-788`):

- Shape: 5 layers, a block of 8 rows (the anchor token and 7 mask tokens), 16 heads with 2 KV heads of 128, MLP width
  6,144, a context ring of 2,048 positions, a selector of rank 256 over the top 16 candidates [M2].
- Input from the main model: the mixed rows that enter layers 20, 24, 28, 32 and 36 (five "taps", [M2],
  `record_layer.cpp:243-244`). They go through one projection [2048][10240] and a norm, then each drafter layer
  projects them to K and V and stores them in its ring. This is the drafter's "commit"; it needs no token.
- Draft pass: the 8 block rows run through the 5 layers (each layer wraps attention over ring plus block and a SwiGLU
  MLP in a small grouped convolution over neighbouring block rows). Rows 1 to 7 are scored by the MAIN model's head;
  the 16 best tokens of each row go to the selector, which walks one path through them and states a chance for each
  draft (`dflash2.hpp:10-14`). At each position the selector scores a candidate as its log-probability plus a
  bilinear term of rank 256 with the token picked before it, takes the best, and states as the draft's chance the
  best score's softmax share among the 16 (`B/include/basalt/kernels/dense_ops.hpp:130-147`). The kernel could also
  draw the pick from that softmax; the Qwen4 engine asks for the best (`dflash2.cpp:778-780`).
- All 7 drafts come from ONE pass ("drafts a causal block of 7 tokens in one pass",
  `B/docs/models/qwen4-35b-a3b.md:106-107`).
- Head scoring has two modes. With an int8 head: the 16 best per row straight from int8 products, over a draft
  vocabulary plus 1,024 context rows instead of every row (`dflash2.cpp:394-427`; docs `:107-109`). Otherwise: full
  logits for 7 x 248,320 entries, then log-probabilities (`dflash2.cpp:429-433`, `:764-771`). **This machine runs the
  second mode** (no `head_i8` [M1]; the first mode's log line "draft head over ... listed tokens" occurs 0 times:
  `grep -c "draft head over" LOG`). The draft vocabulary itself is in this pack (section `mtp/draft_vocab`, 106,056
  ids, of which the first 40,282 form the base tier that the first mode scores, [M8]); it goes unused for DFlash 2
  only because the first mode is tied to the int8 head. Base tier plus 1,024 context rows are 85 MB of head rows
  against 540 MB.
- The pass is not a captured graph: about 15 launches per drafter layer plus head, selector and two copies of the
  results to pinned memory, inside a PDL scope (`dflash2.cpp:665-788`, `:697`, `:782-783`). My count is about 85
  launches (**medium**). Its first step copies the anchor token from host memory (`dflash2.cpp:675`, `:684`), so
  the pass can be launched only when the host knows the last kept token.
- Basalt on its strengths: "much faster than the MTP on structured output (nearly every draft kept, over 7 tokens a
  window) and a little slower on prose" (`B/docs/models/qwen4-35b-a3b.md:109-110`).

**MTP** (the model's own draft layer; sure: **medium**): one extra layer run as a chain, one draft per step, fed by
the window's final residual rows (`qfn_solo.cpp:223`). Its steps are captured graphs joined by conditional nodes,
so the device itself decides whether the next step runs and "only removes the host round trip between steps"
(`B/src/models/qwen4exp/decode/mtp/conditional.cpp:7-9`). It keeps drafting while the product of the calibrated
acceptance of its drafts stays at or above a threshold that starts at 0.35
(`B/include/basalt/core/draft_cum.hpp:3-8`, `:51`).

**Prompt lookup** (sure: **high**; `B/include/basalt/spec/suffix_drafter.hpp:1-12`, `:23-26`): no model. An index of
every 3-gram and every 8-gram of prompt plus output keeps the 8 most recent end positions of each. A proposal is the
tokens that followed the longest earlier occurrence of the current suffix: at least 3 matching tokens (the default
of `--suffix-draft`, `B/include/basalt/program/options.hpp:118`), extended backwards up to 64 tokens in this server
(`B/src/program/serve/session_engine.cpp:1176`; the class's own default is 32). It costs microseconds.

**Window size** (sure: **high** for the rules and their constants, read in the source; none of it was observed,
because no per-window log is switched on here):

- **DFlash 2 windows are sized by a survival rule, not by cost.** Draft j stays in the window while the product of
  the calibrated acceptance rates of drafts 0..j is at least a threshold (`batch_round.cpp:86-88`,
  `qfn_session.cpp:289-296`, `B/include/basalt/core/draft_cum.hpp:43-48`). The calibration maps the chance the
  drafter states to the acceptance Basalt measured over 76,100 verified windows: stated below 0.30 -> 0.12 (a bin
  that "was never observed"), below 0.50 -> 0.32, below 0.70 -> 0.50, below 0.80 -> 0.64, below 0.90 -> 0.75, below
  0.95 -> 0.85, below 0.99 -> 0.93, else 0.99 (`draft_cum.hpp:30-41`).
- The threshold starts at 0.35 and moves towards 0.25 while the drafts are accepted more often than the
  calibration predicts: a decayed ratio of accepted to expected drafts (decay 0.97 per window) is mapped linearly,
  0.9 or less -> 0.35, 1.1 or more -> 0.25 (`draft_cum.hpp:51`, `:68-95`). Both ends would be scaled up if experts
  were served from RAM; here none is (`draft_cum.hpp:53-62`, `B/src/models/qwen4exp/load/dispatch.cpp:96-109`). For a
  lone slot this state belongs to the engine, not to the request, and I found no reset between requests
  (`B/src/models/qwen4exp/serve/qfn_engine.hpp:535`, `qfn_solo.cpp:161`; **medium**).
- Examples: seven drafts all stated at 0.95 to 0.99 give 0.93^7 = 0.60, so all seven are offered. Seven drafts
  stated at 0.90 to 0.95 give 0.85^6 = 0.38 and 0.85^7 = 0.32: six are offered at threshold 0.35, seven at 0.25. A
  first draft stated below 0.50 is not offered at threshold 0.35 (0.32 < 0.35), one stated below 0.30 never (0.12).
- **No round time enters this rule, and none is measured for this model.** The Qwen4 session declares its windows
  as not timed (`B/src/models/qwen4exp/serve/qfn_session.hpp:23`), so the generic policy prices a window of t rows
  by a fixed shape, 1 + 0.14 x (t - 1) (`B/src/spec/draft_policy.cpp:14`, `:48-49`, `:244`;
  `session_engine.cpp:62-64`). That policy has a window rule of its own, "the t with the most expected tokens per
  millisecond" (`B/include/basalt/spec/draft_policy.hpp:19-26`, `draft_policy.cpp:182`), but it is not reached for
  this model, because the session always supplies its own window (`batch_round.cpp:88`).
- A cost-aware rule exists, but only for the MTP drafter and only behind an experiment switch (`--exp mtp_rule=1`:
  `B/src/models/qwen4exp/serve/qfn_serve.cpp:53`, `qfn_session.cpp:291`). There a draft stays while it raises the
  expected tokens per millisecond, c_j x cost(j+1) >= E_j x (cost(j+2) - cost(j+1)), with round times measured per
  window size and, before any is measured, 17% of a 1-row round per extra row (`draft_cum.hpp:97-103`, `:119-128`,
  `:169`). On this machine a row costs 6 to 10% of a 1-row round (1.4 to 2.1 ms on about 22 ms).
- **Lookup or drafter.** The generic policy only decides whether a prompt-lookup proposal takes the window. It
  compares expected tokens per unit of the fixed cost shape: for the drafter's window the running mean of tokens
  that windows of its size kept (start value 1 + 0.7 x (t - 1)); for the lookup 1 + q + q^2 + ..., with q the
  acceptance observed for matches of that length (start values 0.75, 0.88, 0.93, 0.96 for matches below 6, below
  12, below 24 and longer). The lookup must win by a margin of 3% (`draft_policy.cpp:30`, `:53-55`, `:122-135`,
  `:154-170`; `session_engine.cpp:63-64`), or it is tried as a probe when q is at least 0.85 and its window size has
  too few outcomes (`draft_policy.cpp:171-178`). Basalt notes that taking every lookup proposal "lost 2-8% on
  ordinary text" (`draft_policy.hpp:4-6`).
- A lookup proposal is considered at all only if there are no drafts, or its first token equals the first draft,
  or the slot is alone, the match is at least 8 tokens long and the first draft is stated below 0.85
  (`batch_round.cpp:93-97`).
- **No drafter pass behind a long match** (lone slot only): after the window, if the lookup holds a match of at
  least 16 tokens at the new tail, proposes at least 8 tokens and its observed acceptance is at least 0.90, the
  next round gets no drafter pass (`batch_round.cpp:309-316`). Such rounds are cheaper than others by the whole
  drafter pass and its wait, which matters when round times are compared across requests (2.11). A second
  lone-slot rule lets a lookup match extend confident drafts (`batch_round.cpp:391-404`); it needs fewer drafts
  than the cap allows, so with DFlash 2's 7 drafts and 8 rows it cannot fire here.
- Both drafters and the lookup are capped by `--spec`, 8 rows here (`B/build/serve.log:3`;
  `B/src/models/qwen4exp/serve/qfn_session.cpp:65`).
- Acceptance is a plain comparison on the host: drafts are kept up to the first one that differs from the pick of
  the row before it (`batch_round.cpp:209-211`).

### 2.7 Sampling and what the host reads back

Sure: **high** (`B/include/basalt/kernels/sampler.hpp`, `record_head.cpp`, `execution.cpp`).

- Greedy: an argmax kernel is part of every graph and writes one pick per row into mapped host memory
  (`record_head.cpp:147-153`).
- Sampled, penalised or biased requests: one more kernel is launched behind the graph and writes the picks again
  with the request's own parameters (`execution.cpp:184-205`). Chain: penalties, top-k, top-a, tail-free, typical,
  top-p, min-p, temperature, xtc, pick (`sampler.hpp:3`). Lists of 64 or fewer take a "narrow" path in one launch;
  longer lists sort whole rows (`sampler.hpp:21-23`, `:100-103`). Such a request also changes the head: its exact
  list is top_k rows per column instead of 1, or every row (2.4).
- Random numbers are counter-based on (seed, absolute draw index); the window's counter is the absolute position
  of its first row (`execution.cpp:196`), and "each row's pick is the draw of its own index, whatever the width of
  the window" (`sampler.hpp:56-57`).
- Every row has its own penalty history: the tokens before the window plus the window's drafts up to that row, so
  drafting does not change what is penalised (`sampler.hpp:133-140`; `batch_round.cpp:146-151`).
- **Speculative sampling is not used on the Qwen4 path.** The sampler has the rule (a drafted row keeps its draft
  with probability min(1, p/q) and otherwise draws from the normalised max(p - q, 0); only for requests that do
  not fix a seed, `sampler.hpp:60-71`), and the selector kernel can draw its picks and report their distribution
  (`B/include/basalt/kernels/dense_ops.hpp:130-139`). But the Qwen4 engine asks the selector for its best path
  (`dflash2.cpp:778-780`), none of the fields that would carry the drafter's distribution or a device-side count of
  accepted drafts is written in the Qwen4 sources
  (`grep -rn "q_ids\|n_drawn\|tree_accepted\|draw_drafts" B/src/models/qwen4exp B/include/basalt/models/qwen4exp`
  gives 0 lines), the verifier's switch for a draft-probability probe is never set (`grep -rn set_draft_probe B/src`
  gives 0 lines; `execution.cpp:188`), and the round keeps a draft only when it equals the row's own pick
  (`batch_round.cpp:209-211`). So with temperature 1.0 a drafted row survives when the request's own draw lands on
  the draft, which happens with the probability the main model gives that token.
- Read back per window: T 32-bit picks from mapped memory after one synchronisation (`execution.cpp:413`, `:475`).
  Logits stay on the GPU; they are copied only for log-probability requests or diagnostics
  (`B/src/models/qwen4exp/decode/verify/sampling.cpp:141`, `:164`).
- This server's defaults: temperature 1.0, top-p 0.95, top-k 20 (`B/build/serve.log:3`), so most requests in the
  log were sampled, not greedy, unless the client set the temperature. The log does not say which were which.

### 2.8 Several requests at once

Sure: **high** for the mechanism, the numbers are [M6].

- A batch window holds rows of several conversations, up to 64 conversations and 256 rows; graphs for 76 row counts
  were captured at start (376 MiB) (LOG:17159-17160, LOG:17257; `verify_kernels.hpp:23-31`).
- In a batch window the head scores every one of its 248,320 rows exactly for every row of the window; the screen of
  2.4 is for a lone slot's windows only (`record_head.cpp:133-139`). The fixed bytes of a batch window are therefore
  2,433 MB instead of 2,305 MB ([M4] with the whole head).
- The drafter then runs for all drafting slots: ONE pass through its five layers for the blocks of all slots (up to
  40 slots per pass), but on this pack one pass over the whole head PER SLOT (`dflash2.cpp:815-941`, `:925-931`;
  `dflash2.hpp:113-120`): 540 MB, 2.0 ms at the memory limit, per request and round. The host does not wait between
  passes and does its own per-slot work meanwhile (`dflash2.hpp:115-116`; `qfn_session.cpp:176-240`).
- The engine prints its own timing per 256 windows: "window" is the host's wall time of the window from launch to
  the end of the wait (`B/src/models/qwen4exp/serve/batch.cpp:160-170`); "draft" is the host time spent launching the
  drafter (`qfn_session.cpp:176`, `:239`); "between windows" is everything from a window's end to the start of the
  next round (`batch.cpp:27`). A lone slot's single-conversation windows are not in these lines.

| Requests running | Rows per window | Window ms | Draft launch ms | Between windows ms | Tokens kept per round | Total tok/s | LOG line |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2.0 | 8.0 | 19.0 | 1.5 | 9.9 | 6.1 | 211 | LOG:4317 |
| 2.0 | 9.0 | 19.8 | 1.2 | 9.8 | 7.1 | 240 | LOG:12913 |
| 4.0 | 18.2 | 27.4 | 1.8 | 17.1 | 14.4 | 324 | LOG:15830 |
| 4.0 | 20.1 | 24.0 | 2.3 | 17.4 | 16.2 | 391 | LOG:5167 |
| 8.0 | 41.9 | 30.8 | 2.3 | 31.1 | 34.4 | 556 | LOG:11823 |
| 16.0 | 67.3 | 45.6 | 2.5 | 61.1 | 53.2 | 499 | LOG:15986 |
| 32.0 | 132.9 | 87.0 | 4.1 | 117.5 | 103.3 | 505 | LOG:5345 |

What these lines measured. Every row of the table is Basalt's own benchmark with N copies of ONE prompt of 61
tokens: the request lines next to each timing line show the same prompt and the same count of accepted drafts for
all N requests (LOG:4322-4323 for the first row, "1099 of 1562" twice; LOG:15989 onwards for the 16-request row,
"1106 of 1544" each). The copies write the same tokens, and their request lines end together, so they very probably
run in step; then the window holds the same rows N times and the copies choose the same experts. Two consequences:

- The table says nothing about N DIFFERENT conversations. Here the expert bytes hardly grow with N; with different
  conversations every request adds its own experts (up to 2.1 ms per row at the memory limit), so mixed traffic is
  slower than this table.
- What grows in the table is not weight bytes. Straight lines through its seven rows [M12]: window = 13.7 ms +
  0.53 ms per row; between windows = 2.8 ms + 3.6 ms per request; host time to launch the drafter = 1.45 ms +
  0.08 ms per request. So a row costs about 0.5 ms of arithmetic in a batch window (its exact head column
  included), and a request costs 3.6 ms between windows, of which 2.0 ms are the bytes of its own pass over the
  head if that pass runs at the memory limit.

Reading (**low**, inference): the time between windows exceeds the window itself from 8 requests on. Most of it is
the drafter (its pass over the whole head is per request) and the host's per-request work. Total throughput stops
growing at about 500 tok/s from 8 requests on, for copies of one request.

A hint about one request (**low**): extrapolated to a single request the lines give 6.4 ms between windows and 16 ms
for a window of 4.6 rows. The same benchmark prompt run alone takes 23.7 ms per round at 4.6 rows (LOG:4307, [M11]).
A lone slot runs another graph (the single-conversation window with the head screen), so this split is a hint and
not a measurement.

### 2.9 Speed numbers from Basalt's own documents

Sure: **high** that the documents say this; none of it was measured on this machine.

- RTX 5090 at 400 W, `--kv int8`, `--ple-io ram`, `--max-context 262144`, one request, decode tok/s without drafter /
  MTP / DFlash 2: conversation 313 / 392 / 445, structured output 313 / 529 / 1,080, prose 313 / 346 / 369
  (`B/docs/models/qwen4-35b-a3b.md:116-123`). 313 tok/s without drafter is 3.2 ms per 1-row window. Note
  `--ple-io ram`: there the n-gram rows come from RAM, here from the SSD.
- Prompt read on the same card: 32,715 tok/s at 16K tokens, 31,173 at 32K (`:129-130`).
- Concurrent structured output (4,096 tokens each, `--max-context 16384`), aggregate tok/s: 1 request 1,059,
  4 requests 2,398, 8 requests 3,386, 32 requests 5,581 (`:132-136`).
- Microseconds per round (window + draft + commit) on the RTX 5090 at 400 W, conversation / structured / prose:
  4,949 / 6,503 / 4,445 in 0.7.1 against 5,120 / 6,608 / 4,639 before its drafter changes
  (`B/docs/changelog/0.7.1.md:10`). The changes behind those 2 to 4%: the GDN mid chain also for windows of 5 to 8
  rows, the drafter's kernels started early with their elementwise tails fused, its context update in one launch
  and started beside the head.
- Many requests, same changelog (`:11`; RTX 5090 at 400 W, structured output, 1M context): 64 requests went from
  4,886 / 4,980 to 6,132 / 5,988 tok/s in total through smaller slot memory; then +18.6% at 8 requests, +9.2% at 32
  and +10.8% at 64 from tensor-core tiles for the int8 projections of wide windows, and +2.5% at 64 from two GDN
  recurrence kernels for batch windows. Making batched tokens identical to solo tokens cost 5 to 6% at 32 and 64
  requests.
- Two-stage Q8_0 head against the plain Q8_0 head: 350 us against 439 us per window (sibling model,
  `B/docs/precision/qwen38-flash-next.md:251`).
- A Q8_0-dense pack is about 7% slower on prose and 3% on structured output than the 6-bit-dense default of the
  sibling model (`qwen38-flash-next.md:136`).
- 4-bit activations into the experts make prompt reads "about twice" as fast (`B/docs/precision/qwen4-35b-a3b.md:69`).

Community runs [M7]: 42 runs (not 42 machines). One of them is a machine like this one: a "GB10" with 20 Arm cores
(10 Cortex-X925 + 10 Cortex-A725), 120 GiB of memory, Linux, 140 W
(`B/docs/community/runs/qwen4-35b-a3b/d94d6fec9151.json`). GB10 is the chip of NVIDIA's DGX Spark
(`WEB/gb10/nvidia_dgx.wikitext:109`), and Basalt's changelog names the DGX Spark among the machines of these runs
(`B/docs/changelog/0.7.1.md:42`). Its run: prose 95.4, conversation 113.4, structured 240.6 tok/s; prompt read
4,355 tok/s. The run's `draft_len_*` fields are the drafts OFFERED per window (`B/docs/community.md:25`,
`B/src/program/bench_main.cpp:1601`), not tokens per window; the field of that name in the server's status line
is a different one (`B/docs/running.md:61`). With the acceptance rates of the same file [M9]:

| Fixture | tok/s | Drafts offered per window | Accepted | Rows per window | Tokens kept per window | ms per window |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| prose | 95.4 | 1.4 | 64.7% | 2.4 | 1.91 | 20.0 |
| conversation | 113.4 | 2.0 | 71.8% | 3.0 | 2.44 | 21.5 |
| structured output | 240.6 | 6.4 | 96.0% | 7.4 | 7.14 | 29.7 |

A line through the smallest and the largest window: 15.3 ms + 1.94 ms per row. The same reading of the best
RTX 5090 run (475 W, `e9d9f84496d1.json`: 428 / 568 / 1,223 tok/s) gives 4.40, 4.73 and 6.03 ms at 2.5, 3.5 and
7.8 rows, a line of 3.6 ms + 0.31 ms per row; the changelog's 4,445 us per prose round at 400 W confirms this
reading of the field (reading it as tokens per window would give 3.5 ms). An RTX 5060 Ti at 180 W: 159 / 186 / 408
tok/s (`3b45fcacc7e8.json`); 16 GB cannot hold every expert, so its times say nothing about a resident pack. The
kept tokens here are 1 + acceptance x offered, which is a few tokens per fixture too many (the end effect of 2.11).

What the GB10 run says about this machine (**low**: three fixtures, another operating system,
`--max-context 66661`, and presumably the published pack with its int8 head and listed drafter head; the run file
does not name its pack):

- Its rounds are about as long as ours. On Basalt's short benchmark prompt this machine needs 23.7 ms per round at
  4.6 rows (LOG:4307, [M11]); the GB10's line gives 24.2 ms there. On real agent requests this machine needs 24.4 ms
  at 2 to 3 rows and 29.8 to 33.5 ms at 7 to 8 rows (2.11), the GB10's fixtures 20.0 to 21.5 ms and 29.7 ms.
- Its slope, 1.94 ms per row, is close to the 2.08 ms that 8 unshared experts per layer cost at 272 GB/s, and the
  RTX 5090's 0.31 ms per row is what the same 566 MB cost at that card's 1,792 GB/s (0.32 ms;
  `WEB/rtx50/rtx50.wikitext:319-326`). Both fit "a row costs its expert bytes, and the rows of a window share few
  experts", but each line rests on three different texts, which cannot prove it.

### 2.10 Quality numbers from Basalt's own documents

Sure: **high** that the documents say this. KLD is the mean KL divergence of the next-token distribution against
the BF16 model; top-1 is how often both pick the same token. Rows marked (FN) were measured on the sibling model
Qwen3.8-Flash-Next (same engine, wider, 512 experts; 100 chunks on two cards, each switch paired against that
model's default, `B/docs/precision/qwen38-flash-next.md:108-110`), not on Qwen4.

| Choice | KLD | Top-1 | Source |
| --- | --- | --- | --- |
| Published Qwen4 pack against BF16, all 205,459 rows (`--kv int8`, `--ple-io ram`) | 0.0721 +- 0.0037 | 93.71 +- 0.25% | `B/docs/precision/qwen4-35b-a3b.md:50-61` |
| ... by kind: chat / multilingual / code / reasoning / tools / long | 0.0970 / 0.1273 / 0.0144 / 0.0188 / 0.0525 / 0.0590 | 91.44 / 91.18 / 97.63 / 97.76 / 96.60 / 94.54% | `:55-60` |
| Experts rounded with the plain rule (scale = amax / 6), from BF16, Q8_0 n-gram table. This row and the next four: 139,711 rows, packs whose dense projections are Q6_K or Q8_0, not int8 rows | 0.1191 | 90.87% | `:31-38` |
| ... least-squares scales | 0.1037 | 91.43% | `:39` |
| ... scales weighted by input statistics | 0.1016 | 91.56% | `:40` |
| ... the same with an IQ4_NL n-gram table | 0.1029 | 91.56% | `:41` |
| ... plus error feedback (GPTQ), IQ4_NL n-gram table: the published pack's expert rounding and table format, but not the published pack | 0.0966 | 91.86% | `:42-45` |
| Error feedback against the plain rule, paired | -0.0225 +- 0.0013 | +0.99 +- 0.08 points | `:44` |
| Pack from RadixArk's NVFP4 checkpoint (our checkpoint) against a pack from BF16 with the plain rule, 12,383 rows in transformers, Q8_0 n-gram tables, `--kv fp16` | 0.0196 against 0.0230 | 95.69% against 95.19% | `:79-86` |
| Pack from Qwen's FP8 checkpoint against the BF16 route, 12,975 rows | 0.0235 +- 0.0022 against 0.0235 +- 0.0029 | 95.13% against 95.36% | `:88-91` |
| 4-bit activations into the experts in decode (W4A4), whole suite | 0.0718 -> 0.1074 | 93.62% -> 92.08% | `:65-67` |
| 4-bit activations into the experts in long prompt reads | 0.0611 against 0.0537 | - | `:67-69` |
| int8 KV cache against fp16 | +0.0016 +- 0.0012 (chat), +0.0006 +- 0.0015 (multilingual) | +0.05, +0.08 points | `:73-74` |
| n-gram table rounding improved in 0.7.1 | 0.0721 -> 0.0711 (paired -0.0010 +- 0.0004) | 93.71% -> 93.67% (paired -0.04 +- 0.04) | `B/docs/changelog/0.7.1.md:13` |
| (FN) int8 activations into the routed experts (W4A8) | +0.0002 [-0.0008, +0.0012] | -0.15 points | `B/docs/precision/qwen38-flash-next.md:121` |
| (FN) int8 hyper-connection matrices in decode | -0.0002 [-0.0014, +0.0011] | +0.02 points | `:117` |
| (FN) int8 activations into GDN/attention projections; into the shared expert; fast math | -0.0004; +0.0005; -0.0003, each interval contains 0 ("lossless") | -0.04; -0.02; +0.11 points | `:118`, `:119`, `:122` |
| (FN) int8 activations into the head | -0.00009 [-0.00012, -0.00005] ("measurable, 0.1% of KLD") | 0.00 points | `:120` |
| (FN) dense projections 6-bit against BF16 / 8-bit against BF16 | 0.0072 / 0.0014 better with BF16 | 0.82 / 0.27 points | `:114`, `:116` |
| (FN) all roundings off against the default | 0.05308 against 0.06213 | 92.55% against 91.59% | `:134-136` |
| (FN) KV cache: int8 +0.0000; mixed 8/4-bit +0.0056; 4-bit +0.0093 | | | `:123`, `:125`, `:126` |
| (FN) window width 1 against 3 rows | 0 | 0 (5,100 of 5,100 rows bitwise equal) | `:129` |

How to read the table. The three groups of Qwen4 rows use different references and row sets (the BF16 model in vLLM
over 139,711 rows; the same over 205,459 rows; the BF16 model in transformers over written conversations), and
Basalt's page says to compare rows within one table only (`B/docs/precision/qwen4-35b-a3b.md:93-95`). So 0.0966,
0.0721 and 0.0196 are not steps of one scale.

What the documents do NOT give for Qwen4: the cost of int8 rows for the dense projections, of E4M3 hyper-connections
and of the int8 head, each on its own. The published pack's 0.0721 includes all of them together with the experts.
For our checkpoint the nearest number is the transformers row above (0.0196), measured with Q8_0 n-gram tables and
`--kv fp16`; the page does not say which dense format those two packs hold.

### 2.11 Measured on this machine, from Basalt's log

Sure: **high** for the numbers [M5]. They rest on the model "windows = generated - accepted" (each window keeps one
sure token plus its accepted drafts, `batch_round.cpp:209-211`), which is slightly off at the end of a request: when
a request reaches its token limit or a stop token inside a window, the drafts accepted behind that point count as
accepted but not as generated (`batch_round.cpp:270-272`, `:281-294`), so the true number of windows is higher by
0 to 7. The engine counts its windows itself and reports the count to the server (`batch_round.cpp:449-451`), which
prints tokens per window as `dl` (`B/docs/running.md:61`). On a 12-token request the difference is large:
`B/build/serve.log:16` shows 2.0 tokens per window, that is 6 windows, where the engine's line for the same request
(LOG:17271, 10 of 12 drafts accepted) gives 2 by the model. For the requests used below the times per round are
therefore upper bounds: too high by at most 7 windows' worth, which is 2% for the median request (327 windows) and
6.5% at the 10th percentile (108 windows) [M13]; the likely error is a fraction of that.

Requests that overlap no other request and generated at least 200 tokens: 512 in the whole log, 206 of them on 0.7.1.

| | Whole log (n = 512) | 0.7.1 only (n = 206) |
| --- | --- | --- |
| Decode tok/s: min / p10 / median / p90 / max | 71 / 93 / 138 / 221 / 277 | 79 / 93 / 129 / 208 / 271 |
| Drafts accepted of offered: p10 / median / p90 | 0.62 / 0.72 / 0.94 | 0.61 / 0.71 / 0.94 |
| Tokens kept per window: p10 / median / p90 / max | 2.3 / 3.6 / 6.9 / 7.7 | 2.3 / 3.6 / 6.9 / 7.7 |
| Drafts offered per window: median | 3.6 | 3.6 |
| ms per round: min / p10 / median / p90 / max | 22.2 / 23.7 / 27.0 / 31.7 / 35.7 | 22.9 / 24.6 / 28.2 / 33.6 / 35.7 |
| Fit: ms per round = a + b x rows | 20.6 + 1.37 x rows | 19.5 + 1.81 x rows |

By rows per window (1 + drafts offered per window), whole log / 0.7.1 only, median ms per round and tok/s:

| Rows | ms per round | tok/s | Tokens kept per window |
| --- | --- | --- | --- |
| 2 to 3 | 24.4 / 24.5 | 88 / 87 | 2.2 / 2.1 |
| 3 to 4 | 25.5 / 25.8 | 104 / 103 | 2.6 / 2.6 |
| 4 to 5 | 25.6 / 27.5 | 135 / 123 | 3.5 / 3.3 |
| 5 to 6 | 28.4 / 29.0 | 155 / 150 | 4.5 / 4.3 |
| 6 to 7 | 29.6 / 31.0 | 189 / 183 | 5.6 / 5.6 |
| 7 to 8 | 29.8 / 33.5 | 232 / 209 | 7.1 / 7.0 |

- No request in the log ran without drafts, so the cost of a pure 1-row round on this machine is not in the log.
  The smallest lone requests have 1.9 to 2.4 rows per window; most of them are short test requests of this evening
  (63 or 96 tokens, 40 to 72 windows, prompts of 19 to 60 tokens). They take 20.8 to 28.8 ms per window, median 23.4
  [M10]. Repeats of the same prompt differ by about 5 ms, and the end effect above weighs up to 10% on requests this
  short.
- The fastest requests keep 7.71 tokens per window of at most 8 (819 of 845 drafts accepted, 276.6 tok/s,
  LOG:11648). The slowest keep 1.9 (LOG:2570, 71 tok/s). The round time of both is about 27 ms. The five fastest
  are one request repeated (941 tokens, 819 of 845: LOG:11648, 4381, 4570, 2298, 5077), so the top of the range
  rests on one text.
- Prompt reads of 16,000 tokens or more, alone: median 6,535 tok/s (whole log, n = 39), 5,696 tok/s (0.7.1, n = 12).
- These agree with ENGINE:68-69 (140 to 154 tok/s new code, 240 to 268 tok/s copyable text, about 6,500 tok/s read,
  335 tok/s for 4 requests; the 4-request rows of 2.8 give 324 to 391).

What the fit across requests does not separate (so "20 ms + 1.4 to 1.8 ms per row" describes this mix of requests;
it is not the cost function of one window):

- **Context length.** At equal rows, rounds of requests with prompts under 2,000 tokens are 2.2 ms below the fit and
  rounds of requests with prompts of 64,000 tokens or more 1.3 ms above it: 3.5 ms between short and long contexts
  (n = 201 and 214, [M11]).
- **Rounds without a drafter pass.** Behind a long reliable lookup match the drafter is not run (2.6). Such rounds
  are frequent exactly in the requests with the largest windows, which lowers the fitted slope. The log does not say
  how often it happens.
- **Kind of request.** Sampled requests screen the head with K = 20 and run one more kernel (2.4, 2.7); the log does
  not say which requests were sampled.
- **One text.** Basalt's 61-token benchmark prompt run alone, 43 times: 23.7 ms per round at 4.6 rows (22.2 to
  26.2 ms, LOG:4307 is one of them), against a median of 25.6 to 27.5 ms for all requests at 4 to 5 rows [M11].
- For the 0.7.1 build alone the binned medians above give 24.5 ms at 2.9 rows and 33.5 ms at 7.4 rows, that is
  2.0 ms per row between the smallest and the largest windows, and its fit gives 19.5 ms + 1.81 ms per row.

### 2.12 Where a round's time goes

**What Basalt measures itself.** It has a per-stage GPU profile (time stamps written by the kernels, reported per
layer kind as hc-read, projections, conv, recurrence, attention, router, experts, head, and the gaps
verify->draft and draft->verify, `B/src/models/qwen4exp/decode/verify/profile.cpp:22-78`) and an event report per
window (`--exp host_ev=1`, `B/docs/configuration/diagnostics.md:113`). **Neither was ever switched on on this
machine**: the log has no such line (`grep -c "ms/window over\|decode events" LOG` gives 0). So the split inside the
window is not known here. Note also that the profile turns PDL off (`record.hpp:65`), so it would not measure the
graph as it normally runs.

Basalt has cheaper tools that leave the graph as it is, and the spec's open questions need them more than the
profile (`B/docs/configuration/diagnostics.md:33`, `:38`, `:39`, `:112`; the Qwen4 engine accepts them,
`B/src/models/qwen4exp/flags.cpp:134-138`):

- `--draft-log FILE`: one line per window with its rows, the drafts accepted, whether the drafts came from the
  lookup, three times (round start to window start; the window; window end to the end of the round's bookkeeping)
  and every draft's stated chance (`batch_round.cpp:421-435`). With `--exp spec_log=1` also each row's target
  distribution.
- `--decode-timing`: one line per request on where decode time went. `--wait-stats`: host wait times.

None of them is on here either. A draft log of real requests would give F and r inside single requests, the share
of a round that lies outside the window, how often the drafter pass is skipped, and the data for ideas I8 and I11.
It needs a server restart, which only the orchestrator may do.

**What can be said from bytes** (sure: **low**, a model, not a measurement; [M4] with ENGINE:64's 272 GB/s):

| Part of a round | Bytes | Time at 272 GB/s |
| --- | ---: | ---: |
| Dense int8 projections | 1,421 MB | 5.2 ms |
| Hyper-connection matrices | 341 MB | 1.3 ms |
| BF16/FP32 rest (router, PLE, indexer, gates) | 130 MB | 0.5 ms |
| Head screen | 413 MB | 1.5 ms |
| = fixed part of a window | 2,305 MB | 8.5 ms |
| Experts, per row | up to 566 MB | up to 2.1 ms |
| Drafter matrices | 295 MB | 1.1 ms |
| Drafter pass over the whole head | 540 MB | 2.0 ms |
| = a 1-row round | 3,707 MB | 13.6 ms |
| = an 8-row round, experts not shared / independent rows | 7,671 / 7,205 MB | 28.2 / 26.5 ms |

(The dense figure counts 13 MB that a window does not read, the int8 copies of the indexer's q and k, 2.1: 0.05 ms.)

Compared with the measurement of 2.11:

- Small windows: about 24.4 ms measured at 2.9 rows against about 17.5 ms of bytes. **About 7 ms are not weight
  bytes.**
- Large windows: 29.8 to 33.5 ms measured at 7.4 rows against 25 to 27 ms of bytes if rows shared no expert. Either
  the window runs close to the memory limit there, or rows of one conversation share many experts and the same
  7 to 10 ms of other time is present. The log cannot tell the two apart (open question 2). The lower figure, from
  the whole log, also leans on one repeated request whose rounds may run without a drafter pass (2.6, 2.11).
- The slope of the fits, 1.4 to 1.8 ms per row, is 67 to 87% of the 2.1 ms that 8 unshared experts per layer cost;
  the binned medians of the 0.7.1 build give 2.0 ms per row. Since the fits mix requests (2.11), neither number
  proves or excludes sharing.
- One kind of request is close to its bytes: Basalt's 61-token benchmark prompt alone takes 23.7 ms per round at
  4.6 rows [M11] against 20.5 to 21.0 ms of bytes (independent rows to no sharing): about 3 ms unexplained. Requests
  with long prompts sit 3.5 ms higher at equal rows [M11]. So a good part of the "7 ms" belongs to the request:
  its context length, sampling instead of greedy, whether its rounds run the drafter.
- Where the rest sits (hint, **low**): in Basalt's benchmark with copies of one request the lines of 2.8 put 6.4 ms
  of a single request's round between windows (3.1 ms of them are the drafter's bytes at the memory limit) and
  about 16 ms into a window of 4.6 rows, whose bytes need 17.5 to 18.0 ms at the peak rate. A lone slot runs
  another graph, so this is no measurement; it suggests that the window itself runs close to the memory limit, or
  that its rows share experts, and that the slack is between windows.
- Candidates for the time that is not bytes (none measured here): the host's part of a round (about 85 drafter
  launches at 18 us each are 1.5 ms by ENGINE:66, and Basalt's own timer shows 1.0 to 2.3 ms for launching the
  drafter in rounds of 2 to 8 requests, 2.8); the tokens written to a pipe before the drafter is launched (2.2);
  two blocking waits; the main stream waiting at layer 1 for the host's n-gram rows, which come from the SSD when
  the row cache misses (2.3, LOG:16790); kernels that are compute-bound rather than memory-bound on 48 SMs (the head
  products of 7 + T rows over 248,320 rows; attention over 2,048 selected positions); indexer and attention work
  that grows with the context [M11]; short kernels that do not reach the peak rate (a 16 MB matrix lasts 62 us at
  272 GB/s); the state and KV traffic.

**What Basalt leaves on the table on a machine like this one** (each point is taken up in section 3):

1. Its published measurements are from an RTX 5090, and the kernel schedules it adapted are named for that card
   (`B/src/kernels/cuda/expert_tma.cuh:7`, `hc_fp8_mix.cu:3`). There a 1-row window takes 3.2 ms and a round 4.4 to
   6.5 ms (2.9), so launches and arithmetic matter. Here a round is 22 to 36 ms and bytes matter most. In what I
   read, the only adaptation to a smaller GPU is fewer blocks, one per SM (`mid_chain.hpp:9`).
2. Bytes that need not be read every round: the drafter's pass over the whole head (0.54 GB; Basalt's own listed
   mode would read 0.085 GB, but it is tied to an int8 head, which this pack lacks, 2.6) and most of the head screen
   (0.41 GB) are 0.95 GB of 3.7 GB.
3. The 8-row cap. A row costs 6 to 10% of a round here, so the cap ends windows that would still pay.
4. The window rule ignores cost. A fixed survival threshold (0.35 to 0.25) decides how many drafts are verified,
   where on this machine a draft pays from a joint chance of about 0.2, a first draft from about 0.1 (I11).
5. Host work between GPU passes: a drafter launched kernel by kernel, and only after the host has read the picks
   and written the tokens out; two waits per round; a pipe to another process.
6. Memory: all experts twice (16.88 GiB in GPU memory and 17.55 GiB page-locked in RAM), although both are the
   same physical memory on this machine; the n-gram table on the SSD.
7. An unknown share of 3 to 8 ms per round that is neither weight bytes nor explained.

## 3. Ideas and hypotheses for our engine

No GPU experiment was run for this file; each idea names the experiment that would confirm or kill it.

**The model behind the numbers.** A round costs F + r x rows milliseconds and yields "kept" tokens. Basalt here:
F about 20, r between 1.4 and 2.1 (the fits of 2.11 and the expert bytes of an unshared row; neither is measured
inside one request). A design rule follows: *an extra row pays when the chance that it is kept is larger than
r x (the tokens the window is expected to keep without it) / (the round's time without it)*. That is the inequality
of Basalt's cost-aware rule (`B/include/basalt/core/draft_cum.hpp:97-103`, `:127`), which Basalt does NOT apply to
DFlash 2 (2.6). On this machine it gives about 0.07 to 0.10 for a first draft (r / (F + r)) and 0.2 to 0.3 for a
typical window that keeps 3.6 tokens in 27 ms. Rows are cheap here; fixed cost is what hurts.

**Targets, if every stage streamed at 272 GB/s** (sure: **low**; bytes from [M4]; the expert sharing factors 0.9 and
0.8 are assumptions, see open question 2):

| Case | Basalt measured here | Same formats, no time outside bytes, drafter head on a short list | plus 4-bit dense and half the head bytes (I4, I5) |
| --- | --- | --- | --- |
| New code: 4.6 rows, 3.6 kept | 27 ms, 133 tok/s | 5.0 GB, 18.4 ms, 195 tok/s | 4.2 GB, 15.4 ms, 234 tok/s |
| Copyable text: 8 rows, 7.7 kept | 28 ms, 275 tok/s | 6.3 GB, 23.1 ms, 333 tok/s | 5.5 GB, 20.1 ms, 383 tok/s |
| Copyable text with a 16-row window, if 15.7 of 16 were kept (I1) | not possible (cap 8) | 9.9 GB, 36.4 ms, 431 tok/s | 9.1 GB, 33.4 ms, 470 tok/s |

### I1. Windows longer than 8 rows

- Why: finding 8 of the summary; 2.11 (7.71 of 8 kept on the best requests). With the cost line F + r x rows and
  full acceptance, 8 rows give 8 / (20 + 8 r) and 16 rows 16 / (20 + 16 r) tokens per ms: 256 -> 377 tok/s at
  r = 1.4, 244 -> 351 at r = 1.6, 217 -> 299 at r = 2.1 (measured at 8 rows: 232 to 277). So on text where every
  draft is kept, 16 rows gain 37 to 47% whatever r is in that range, and 32 rows reach 367 to 494 tok/s.
- Where the gain is NOT: tokens in long runs are already the cheapest ones. Going from 8 to 16 rows saves
  20 / 8 - 20 / 16 = 1.25 ms per token of such a run, against a mean of about 7 ms per token over all requests
  (140 tok/s). The gain over mixed traffic is therefore roughly 0.18 x (the share of output tokens that sit in runs
  of 16 or more): a share of 10% is worth under 2%.
- Where the drafts come from: prompt lookup needs no model and can propose any length (Basalt's lookup already
  matches up to 64 tokens back and skips the drafter behind a long match, 2.6; only the cap stops it). A second
  drafter block anchored on the 7th draft would have no taps for the unverified positions, so its quality is unknown.
- Experiment A (no GPU, can run now): take real coding-agent transcripts, build the 3-gram/8-gram lookup of 2.6 over
  prompt plus output, and replay it: wherever a window would start, take the proposal and count how many of its
  tokens equal the real output. Numbers: tokens kept per window with a cap of 8, 16 and 32 rows, turned into tok/s
  with F = 20 and r = 1.4 and 2.1, for the whole transcript set and for its copy-heavy requests alone. Confirm if
  cap 16 gains at least 5% over the whole set at r = 2.1, or at least 25% on requests that already keep 6 or more
  tokens per window; kill if both fail. The share of tokens in long runs alone does not decide it (see above).
- Experiment B (GPU, later): in our engine measure round time for 1, 2, 4, 8, 12, 16, 24, 32 rows on one context
  with all experts resident, the rows being consecutive tokens of one real text (so that expert sharing is the real
  one); fit F and r. Confirm if the time per row does not rise up to 32 rows and a copy-heavy request gains at
  least 25% tok/s from cap 8 to cap 16.
- Design consequence if confirmed: no kernel may have a fixed 8-row limit (Basalt's per-row registers and tiles do,
  `verify_kernels.hpp:27-29`).

### I2. Score the drafter's rows on a short list of head rows

- Why: on this pack the drafter multiplies its 7 rows with all 248,320 head rows: 0.54 GB, 2.0 ms at the memory
  limit, more if the products are compute-bound on 48 SMs; with several requests this is paid per request (2.8).
  Basalt's own listed mode scores 40,282 listed tokens plus 1,024 context rows, 85 MB or 0.3 ms [M8], and only the
  drafts change, never what the window keeps (`B/docs/precision/qwen4-35b-a3b.md:7-9`); it is off here only because
  this pack has no int8 head (2.6).
- The baseline to beat is Basalt's list. It is in the pack (section `mtp/draft_vocab`, its first 40,282 ids,
  ascending) and can be read without Basalt.
- Experiment A (no GPU): tokenize real transcripts. Numbers: the share of output tokens that Basalt's list plus the
  1,024 most recent context tokens it lacks would cover; the same for our own lists of the N most frequent output
  tokens, N = 8K, 16K, 32K. Confirm a smaller list if it covers at least as much as Basalt's (the list head then
  reads (N + 1,024) x 2,048 bytes: 70 MB at 32K).
- Experiment B (GPU, later): drafter pass time with the full head and with the list; drafts accepted per window on
  the same replayed requests. Kill if tokens per second fall.

### I3. No host between window, acceptance, drafter and commit

- Why: Basalt's round has two blocking waits and about 85 separately launched drafter kernels (18 us each on this
  machine, ENGINE:66). Between window and drafter the host reads the picks, compares them, writes the tokens to a
  pipe and only then launches the drafter, whose first input is the last kept token (2.2). Its own timer shows 1.0
  to 2.3 ms just for launching the drafter in rounds of 2 to 8 requests (2.8). Between 3 and 8 ms of a round are not
  weight bytes (2.12).
- Idea: everything of a round in captured graphs, queued without waiting: window, a tiny kernel that compares picks
  with drafts and writes n_keep and the last kept token to device memory, the drafter's context update and draft
  (its anchor read from device memory), the commit. The window kernels read their row count and tokens from device
  memory (Basalt's commit already reads n_keep that way, `commit.cpp:183-193`, `gdn_window.hpp:118-121`), so one
  graph serves every row count and the next round can be queued before the last is finished. The host only reads
  kept tokens from mapped memory, late.
- The window size must then be chosen on the device from the drafter's stated chances with the cost table as
  constants (Basalt's MTP chain already decides on the device whether to continue, `conditional.cpp:7-9`).
- Experiment A (lab, GPU later): a round of kernels that do nothing, with 400, 800 and 1,200 kernels in the window
  graph (the real count is not known better than that, 2.3) and 85 for the drafter, driven (1) as Basalt does it
  (graph, wait, read, 85 plain launches, wait, graph) and (2) as graphs queued back to back with one late read.
  Number: wall time per round. Expectation: (1) at least 1.5 ms above (2). This decides what the host pattern costs
  on this machine; what Basalt's real round loses between passes is a different number, which its draft log gives
  (open question 1).
- Experiment B (engine): two time stamps per round on the GPU (end of the head kernel to start of the first drafter
  kernel; end of the drafter to start of the next window). Target: below 50 us each. Kill the idea's complexity if
  a simple host loop already reaches that.

### I4. Read fewer head bytes per window

- Why: the screen reads scales plus 6 bits of every code for every row: 413 MB, 1.5 ms (2.12), to find on average
  2 rows per column that need exact scoring at K = 1 (2.4).
- Idea: screen progressively. Read the top 2 bits and the scales first (640 of 2,176 bytes per row, 29%), drop the
  rows whose upper bound is below the threshold, and read further planes only for the survivors. The picks stay
  exact because the bound argument of 2.4 holds for any number of known bits.
- Experiment (no GPU once inputs exist): capture a few thousand final hidden rows from our engine or the reference
  model, then in numpy compute for 2, 3, 4 and 6 known bits how many rows survive at K = 1 and K = 20. Number: mean
  bytes read per row. Confirm if below 50% of the 6-bit screen's bytes; kill if the 2-bit bound keeps more than a
  third of the rows.

### I5. Four-bit dense projections

- Why: the int8 dense projections are 1.42 GB of the 2.87 GB a 1-row window reads, 71% of it the three GDN projections
  (qkv 480, gate 240, out 240 of 1,353 MiB, [M2]). At 4.5 bits per weight they would be 0.80 GB: 0.62 GB or 2.3 ms less per window.
  The hyper-connections at 4.5 bits would save another 0.15 GB.
- Risk: quality. On the sibling model 6-bit dense costs 0.0072 KLD and 8-bit 0.0014 against BF16 (2.10); nothing
  is published for 4-bit dense or for Qwen4. Our checkpoint stores these tensors as BF16.
- Experiment A (no GPU): round each kind of dense matrix from the checkpoint to int8 rows and to NVFP4 blocks
  (least-squares scale per 16 values) in numpy. Number: relative error per kind. This ranks the candidates.
- Experiment B (engine, later): KLD and top-1 against our own BF16-dense run on a fixed prompt set, switching one
  kind at a time to 4 bits. Kill a kind whose switch raises KLD by more than 0.005.
- Experiment C (lab): is a 4-bit product memory-bound? GB/s of weight bytes for one [8192][2048] product with 1 and
  8 rows. If it is well below 272 GB/s the saving is smaller than the bytes suggest.

### I6. Find the 3 to 8 ms that are not weight bytes

- Why: 2.12. Without this number the other ideas cannot be ranked.
- First, with no GPU work of ours: Basalt's own draft log and decode timing on real requests (open question 1).
  They split every round into before / window / after and give F and r inside one request. If the window alone
  already takes its bytes at the peak rate, the missing time is between windows and I3 comes first; if not, the
  skeleton below says why.
- Experiment (lab, GPU later): a "streaming skeleton": one graph with a kernel per weight group in pass order that
  only sums the bytes it would read, with the same block counts as the real kernels. Number: ms per pass against
  the 10.6 ms of [M4]. If the skeleton already needs 14 ms or more, short kernels do not reach the peak rate and
  the cure is fewer, longer kernels and staging the next weights early (as Basalt's early-start kernels do, 2.3,
  2.4). If the skeleton is near 10.6 ms, the missing time is arithmetic or host: add the real kernels one family at
  a time and watch where the time appears.
- Three single numbers worth having first: GB/s of one 16 MB int8 product alone and back to back in a graph; GB/s
  of the expert kernel over 64 blobs scattered across 17 GB; ms of the head screen for 1 and 8 columns.

### I7. The n-gram table in memory, gathered on the device

- Why: Basalt fetches 16 rows per token on the host (from a row cache, else from the SSD) and hands them over
  through a flag that the graph's main stream waits for at layer 1 (2.2 step 4, 2.3; LOG:16790). A window of 8 rows
  needs 128 rows of 72 bytes. Our rule of one in-memory copy of every weight removes the disk and the hand-off; the
  table is 11.5 GB [M2]. Basalt itself says the rows are read faster from RAM (`--ple-io ram`,
  `B/docs/models/qwen4-35b-a3b.md:59`) and has a gather on the device behind a switch (`record_layer.cpp:70-71`).
- Experiment: time from graph start to layer 1's n-gram input being ready, device gather against host gather with
  a hand-off flag, for 1 and 8 rows, with rows that are in no cache. Numbers: us per window, and how long the
  main stream waits at layer 1. Keep the device gather unless it is slower.

### I8. Accept sampled drafts by the speculative-sampling rule

- Why: the server's default is temperature 1.0, and Basalt's Qwen4 path keeps a drafted row only when the request's
  own draw equals the draft (2.7): acceptance is the probability p the main model gives the drafted token. The
  median acceptance here is 0.72 [M5].
- What the rule needs: "keep with probability min(1, p/q), else draw from the normalised max(p - q, 0)" still samples
  exactly from p (`sampler.hpp:60-71`), but it gains only if the draft itself is DRAWN from the drafter's
  distribution q. For a drafter that always proposes its best candidate, q is 1 on that token and the rule keeps it
  with probability p, exactly as today. A draft drawn from q is kept with probability sum over tokens of min(p, q).
  So the idea has two parts: draw each draft from the selector's softmax instead of taking the best (Basalt's
  selector kernel can do that, 2.7), and accept by the rule.
- Experiment (no GPU once the data is logged in our engine): for every drafted row log the main model's
  distribution after the sampling chain (p) and the selector's softmax over its 16 candidates (q). Numbers: mean
  p(best candidate) against mean sum(min(p, q)), and the tokens kept per window replayed with each. Confirm at +10%
  kept tokens or more. Costs to name: replies of a fixed seed are no longer reproducible across window choices
  (Basalt restricts its rule to unseeded requests), and a drawn draft is a worse prefix for the drafts behind it
  than the best one, which the replay must include.
- A cheaper first look: Basalt's draft log with `--exp spec_log=1` gives p for every row of real requests (2.12).
  It has no q.

### I9. Several requests: one drafter pass, no per-request head pass

- Why: with 4 requests the time between windows (17 ms) is 40% of the round, and from 8 requests on it is the
  larger half (2.8). On this pack every request pays its own pass over the whole head for its drafts
  (`dflash2.cpp:925-931`): 2.0 ms of bytes at the memory limit, of the 3.6 ms per request that the lines of 2.8 show.
- Experiment (engine): 4 requests at once, (a) four copies of one request, as in Basalt's benchmark, and (b) four
  different requests. Numbers: ms between windows per request (Basalt with copies: 4.3 at 4 requests, 3.6 per added
  request), window ms, total tok/s (Basalt: 324 to 391 with copies; 335 in ENGINE:69). Target: below 1.5 ms per
  request between windows. Case (b) is the one that counts: copies share their experts, different requests do
  not, and every Basalt number in 2.8 is of case (a).

### I10. A tree instead of a chain: probably not

- Rows are cheap, so verifying a second candidate at the first uncertain position looks attractive, and the
  selector already has 16 candidates per position (2.6). By the rule at the top of this section an extra row must
  buy 0.2 to 0.3 tokens at a typical window. A second candidate is only used when the first is wrong and it is
  right.
- Experiment (no GPU once candidates are logged): how often is the target's pick the drafter's second candidate at
  the first rejected position? Kill unless that happens in more than 30% of rejected windows.

### I11. Size the window by cost, not by a fixed survival threshold

- Why: Basalt offers a DFlash 2 draft only while the calibrated chance that all drafts up to it are kept is at
  least 0.35, or 0.25 for drafts that run well (2.6). By the rule at the top of this section a draft pays on this
  machine from a joint chance of 0.2 to 0.3 in a typical window and from about 0.1 as a first draft. The two rules
  differ in two places. A first draft stated at 0.30 to 0.50 (kept 32% of the time by Basalt's calibration) is not
  offered at threshold 0.35, although verifying it would raise that round's tokens per ms by about 20%
  ((1 + 0.32) / (22 + 1.8) against 1 / 22). And a window is cut at a joint chance below 0.35 where one more row
  would still add 1 to 3%.
- Size of the prize: unknown. It depends on how often such windows occur; the median request already offers 3.6
  drafts per window [M5]. A few percent is the likely order.
- Experiment (no GPU; needs a draft log of real requests, from Basalt (open question 1) or later from our engine):
  for every logged window compute from its stated chances how many drafts (a) Basalt's rule and (b) the cost rule
  with our measured F and r would verify, and the expected tokens and time of both, with Basalt's calibration for
  the acceptance of each draft; check the calibration against the logged outcomes first. Number: expected tokens
  per ms over the log for both rules. Confirm at +3% or more; below that keep the simpler rule.
- Note for the design: the map from stated chance to acceptance must be measured with our own drafter numerics;
  Basalt's table comes from 76,100 windows of its own rounded drafter (`draft_cum.hpp:31`).

## 4. Open questions

1. **The split of a round on this machine.** Nothing here measures it. The cheapest step is Basalt's own draft log
   on real requests, with its decode timing and wait statistics (2.12): F and r inside single requests, the share
   of a round outside the window, how often the drafter pass is skipped, and the input for I8 and I11. The
   per-stage profile would add ms per stage but runs the graph without its early-start launches. All of them need
   a server restart, which only the orchestrator may do.
2. **How many experts do the rows of one window share?** Nothing I read measures it. It decides whether large
   windows are already at the memory limit (2.12) and how far long windows scale (I1). The hints point both ways:
   the slopes of the GB10 and RTX 5090 community runs equal the bytes of unshared experts (2.9), while the window
   times of Basalt's benchmark with copies fit their bytes only if rows share experts or nothing else takes time
   (2.12). The draft log decides it for Basalt (window time against rows within one request); our engine can count
   distinct experts per layer directly.
3. **This machine against the GB10 run** (2.9). On Basalt's short benchmark prompt the two are level; on real
   agent requests this machine's rounds are about 4 ms longer at small windows. Candidates: long contexts (worth
   3.5 ms per round between short and long prompts here, [M11]), this pack's whole-head drafter pass (1.7 ms of
   bytes more than a listed head), sampled instead of greedy requests, Windows against Linux for launches and waits,
   the n-gram rows from the SSD. Running the benchmark's own fixtures here, and the published pack, would separate
   them; both are the orchestrator's to run.
4. **Does acceptance hold past 7 drafts?** For lookup runs, experiment A of I1 answers it; for a second drafter
   block nobody knows.
5. **What does each rounding cost on Qwen4 by itself?** int8 dense rows, E4M3 hyper-connections and the head are
   only measured together (2.10). And what would 4-bit dense cost (I5)?
6. **Sampled requests.** Basalt's Qwen4 path does not use speculative sampling (2.7). Open: how acceptance and
   speed differ between greedy and temperature 1.0 on this machine; the log mixes both and does not mark them.
7. **Is 272 GB/s reachable in practice** for 1.77 MB expert blobs scattered over 17 GB and for 16 MB matrices in
   kernels that last 60 us? (I6)
8. **Attention cost against context length.** The indexer scores every earlier position and the attention reads
   2,048 selected ones ([M2]: indexer top_k 2048). In the log, rounds of requests with prompts of 64,000 tokens or
   more are 3.5 ms longer at equal rows than rounds of requests with prompts under 2,000 tokens [M11]; which
   kernels take that time is not known.
9. **How often is a window cut by the survival rule where a draft would still pay?** (I11) Needs the draft log.

## Verification (fact check)

Done on 2026-12-07 by a second engineer who did not write the sections above. Nothing was run on the GPU, no server
was touched, no Basalt code was run; two public pages were downloaded (WEB above). The file was corrected in place;
this section says what was checked, what was changed and why, and what is still unverified.

### What was checked

- The `B/...:N` citations were opened and compared with the claim: all of those behind a changed statement, and
  most of the others (a few in paragraphs of 2.4 that were left as they were got only a look at the file). A script
  confirmed that all 308 cited files and line numbers exist. Every `LOG:N` line was read; the seven commands
  M1 to M7 were run again and their numbers compared with the text (M5 on a cut of the log at the writer's 1,361
  request lines, because the log has grown since).
- The hyper-connection formulas, the n-gram geometry and the layer that carries the n-gram embedding were compared
  with the official model code and the checkpoint's `config.json`.
- The arithmetic of the tables in 2.12 and section 3 was recomputed.
- Each experiment was asked: would its number decide the question?

### What was changed, with the evidence

1. **The host loop (2.2, facts 4 and 9, I3).** The file described Basalt's one-request loop. This server runs the
   slot engine also for a lone request (`B/serve/engine/process.py:1510`; `qfn_session.cpp:96-101`). In that loop
   the tokens are written out BEFORE the drafter is launched (`batch_round.cpp:1169`, then `:1172`), not in its
   shadow; the drafter needs the last kept token from the host (`dflash2.cpp:675`, `:684`); and the drafter's
   context update is queued at window launch for all rows (`qfn_solo.cpp:129-139`).
2. **The window-size rule (2.6, fact 8, section 3).** The file said DFlash 2 windows are sized by expected tokens
   per millisecond with measured round times. They are sized by a fixed survival threshold (0.35, adapting to
   0.25; `batch_round.cpp:86-88`, `qfn_session.cpp:289-296`, `draft_cum.hpp:43-51`, `:68-95`); the file had given
   that rule to the MTP only.
3. **No cost is measured for this model (2.6).** `qfn_session.hpp:23` switches timing off, the policy prices by a
   fixed shape (`draft_policy.cpp:14`, `:48-49`, `:244`), and the "17%" belongs to an MTP-only rule behind an
   experiment switch (`draft_cum.hpp:169`, `qfn_serve.cpp:53`). Idea I11 is new and follows from this.
4. **The community runs (2.9, open question 3).** `draft_len_*` is drafts offered per window
   (`B/docs/community.md:25`), not tokens per window. The GB10's rounds are 20.0 / 21.5 / 29.7 ms, not 14.7 / 17.6 /
   26.6 ms, so the question "why is a round here 22 ms when the GB10 shows 14.7" had no basis. "42 machines" were
   42 runs. That GB10 is the DGX Spark's chip is now sourced.
5. **The n-gram embedding (2.1, 2.2, 2.3, I7).** 16 rows per token, not 8 (`ngram.hpp:5`, `:37-39`, REF:803); a host
   row cache sits in front of the SSD (`help.cpp:27-30`); and in this graph the MAIN stream waits for the host's
   rows (`record_layer.cpp:72-78`), not a side branch.
6. **Speculative sampling (2.7, I8, open question 6).** Left open by the writer; the Qwen4 path does not use it
   (two greps with 0 lines, `dflash2.cpp:778-780`, `batch_round.cpp:209-211`). I8 also said the rule alone raises
   acceptance; it does so only if the drafts are drawn from the drafter's distribution.
7. **Kernels taken from the sibling model's path (2.3, 2.4, 2.5).** On this pack the hyper-connection read is the
   FP8 chain (up to 512 rows, 2 or 4 kernels plus a quantise launch, no L2 prefetch: `hc_fused.cu:2108-2117`,
   `hc_fp8_mix.cu:9-16`, `:960-964`), and the int8 projections of windows up to 8 rows do not use tensor cores
   (`dense_sk.cu:1-11`). "367" is a count of early-start launches, not of kernels (`capture.cpp:64-67`,
   `fp8_tma/common.cuh:336-349`). The attention middle is about 15 launches, the commit graph five kernel calls.
8. **The batch table (2.8, I9).** Its rows are N copies of one 61-token prompt (LOG:4322-4323 and the lines after
   the other rows), so it does not show what different conversations cost; the drafter's whole-head pass is per
   request (`dflash2.cpp:925-931`); batch windows score every head row (`record_head.cpp:133-139`).
9. **The window count behind [M5] (2.11).** The file called "windows = generated - accepted" confirmed by
   `B/build/serve.log:16`; that line contradicts it (6 windows against 2), because accepted drafts behind the end of
   a request are counted but not generated (`batch_round.cpp:270-272`, `:281-294`). The times per round are upper
   bounds, about 2% high at most for the median request [M13].
10. **Smaller corrections.** The drafter's early context update takes all rows before acceptance and rejected rows
    are overwritten, not avoided (`dflash2.hpp:99-103`); the commit restores two per-row snapshots (indexer tail,
    n-gram history); lookup matches reach back 64 tokens, not 32 (`session_engine.cpp:1176`); the quality row
    "0.0966" is not the published pack and a row was missing (`precision/qwen4-35b-a3b.md:31-45`); int8 head
    activations are "measurable", not lossless, on the sibling model (`qwen38-flash-next.md:120`); the RTX 5090
    speeds were measured with the n-gram table in RAM; the hyper-connection norm has an epsilon of 1e-6 inside the
    root and the gain 1 + g (REF:88, REF:95); the GDN state is 66 MB, not 63; the head list is 0 with a logit bias
    or penalties (`sampling.cpp:44-54`); I1's deciding number was changed (the share of tokens in long runs does
    not decide the gain); I3's kernel counts were changed (367 was not a kernel count).

Added because the sources had them and the file did not: Basalt's draft log and timing switches (2.12); the pack's
own draft vocabulary of 40,282 tokens [M8]; the lone-slot rule that skips the drafter behind a long lookup match
and the conditions under which a lookup proposal is considered (2.6); the changelog's concurrency numbers and the
FP8-checkpoint quality row (2.9, 2.10); the effect of prompt length on a round [M11]; the layer that carries the
n-gram embedding (REF:1534).

### What stays unverified

- **The split of a lone request's round** into window, drafter and host. No measurement exists; the 6.4 ms and
  16 ms of 2.8 are extrapolations from another graph.
- **The cost of a row inside one request**, and with it the expert sharing between the rows of a window. The file
  now gives a range (1.4 to 2.1 ms) instead of one number.
- **The kernel counts** of 2.3 (about 650 to 900 per window, about 85 for the drafter): read from the recorder, not
  counted in a run.
- **Which pack and settings the community runs used.** The comparison with the GB10 assumes the published pack.
- **Whether the copies in Basalt's batch benchmark run exactly in step** (2.8): inferred from equal outputs and
  request lines that end together.
- **How often** the drafter pass is skipped, the n-gram row cache misses, a request is sampled, or the survival
  rule cuts a paying draft: the log does not say.
- **The memory rate of the GB10 and of Basalt's kernels** on this machine: 272 GB/s is our probe's number
  (ENGINE:64), used here for both.
- Not re-checked line by line: the image, video and prompt-read paths (outside this file's subject).
