# How Basalt reads prompts, caches conversations and plans memory

Research file 12 for Nibbler, written 2026-12-07. Topic: everything in Basalt 0.7.1 outside the token-by-token
decode pass, as design knowledge. Basalt's sources and logs were read, never run. Nothing here used the GPU.
No Basalt code is reproduced; function and constant names are given only so that a reader can find the place.

## How to read the sources in this file

- `B/` is `<basalt>-0.7.1/`, the Basalt 0.7.1 source tree with its documents.
- `LOG:n` is line n of `%USERPROFILE%/.cache/basalt/468b30e6d35948a0/engine.log`, Basalt's own engine log on this
  machine (2026-12-06 to 12-07). The log grows while the server runs, and other tasks sent test requests while this
  file was written. Every count and statistic below was therefore taken from a copy, SNAP =
  `S/engine-log-snapshot.txt` (the first 18,576 lines, copied 2026-12-07 21:44). The log is only appended to, so
  `LOG:n` and line n of SNAP are the same line. Lines below 12273 were written by Basalt 0.7.0, lines from 12273 on
  by 0.7.1 (measured here: `grep -n "session is up (engine" SNAP`). Lines 16779 to 17268 are the server start of
  2026-12-07 20:45.
- `S/` is `<ref>/scratch/12-basalt-prefill-cache/`: my scripts (`readfit.py`, `readfit2.py`,
  `readshare.py`, `reusecount.py`, `batchstats.py`, `sections.py`) and SNAP. `PY` is
  `<basalt>/.venv/Scripts/python.exe -I`.
- `CFG` is `<models>/RadixArk-Qwen4-35B-A3B-NVFP4/config.json`.
- `PACK` is `<models>/Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4-DFlash2.basalt`, the model file
  Basalt serves here. It was built on this machine from RadixArk's NVFP4 checkpoint, without calibration statistics
  and without the int8 output head (`<basalt>-tools/basalt-convert.ps1:1-2, 13-16`).
- "Measured here" means: a number taken from files on this machine with the command given. It is always Basalt's
  behaviour, never ours.
- How sure: **sure** = read in the source code or seen in this machine's log; **likely** = stated only in Basalt's
  documents or comments; **derived** = my arithmetic from cited numbers; **UNVERIFIED** = from memory only. No statement below is UNVERIFIED: what I could only have remembered is left out. A second engineer checked this
  file afterwards against the same sources; the corrections are worked into the text, and the last section,
  "Verification (fact check)", lists them and what stays unverified.

Model geometry used below (all from CFG): hidden size 2048; 40 layers, three Gated DeltaNet layers then one attention
layer, ten times (`layer_types`; attention at layers 3, 7, ..., 39); attention with 16 query heads and 2 key/value
heads of 256; Gated DeltaNet with 16 key heads and 32 value heads of 128 and a convolution over 4 tokens; an indexer
with 4 query heads of 128 that keeps one pooled key per 4 tokens and selects 2048 cells; 4 hyper-connection streams
of rank 256; 256 experts, 8 per token, inner width 512; n-gram size 3 with 8 heads per n-gram; vocabulary 248,320.

Machine facts used below (Nibbler `AGENTS.md`, "Measured facts"): the GPU reads its own memory at 272 GB/s and
pinned Windows RAM at 242 GB/s; a kernel launch costs 18 us; CUDA sees 106.8 GiB, of which 32 GiB are the GPU's
own share.

## 1. Summary: the ten facts that matter most

1. Every prompt chunk of more than about 128 tokens uses all experts and so reads 20 GB of weights once, 74 ms at 272 GB/s whatever the engine; Basalt needs a fixed 123 to 225 ms per read plus 0.15 to 0.32 ms per token, and about 3 ms per token for reads of up to 64 tokens, which go through decode windows (2.1, 2.2).
2. 95% of Basalt 0.7.1's requests here read at most 4,096 new tokens, at 150 to 5,300 tok/s and not at the 6,500 of the headline; the 1.9% that read more than 16,384 tokens took 62% of all read time (2.1).
3. Three full re-reads of one agent session (178K, 303K and 437K tokens: 33 s, 56 s, 92 s) were 40% of all the time Basalt 0.7.1 spent reading here: Basalt's byte-level prefix matching gives up once a conversation has grown 131,072 tokens past the first token the model spelled differently from the tokenizer (2.7).
4. A conversation is append-only data per position (K, V, pooled indexer keys: 11,840 bytes per token with 8-bit K/V) plus a running state of 63.1 MiB that cannot be rewound; Basalt saves that state only at the end of the system prompt, after the last picture and before the reply header, and keeps three per slot between requests (2.7, 2.8).
5. Long prompts read at 6,250 to 7,100 tok/s up to 130K tokens; every 100,000 tokens of context add about 0.03 ms per token (mostly block scoring), down to 4,740 tok/s at 437K (2.1, 2.4).
6. The prompt path cuts a read into the fewest equal chunks of at most 16,384 tokens and runs each chunk layer by layer on BF16 rows, with 2.82 GiB of scratch that is allocated when a read starts, unless the buffers of the read before are still held; at that chunk size the weights are 3% of a token's time (2.2).
7. The Gated DeltaNet recurrence is not the bottleneck: solved in closed form per 16 tokens on tensor cores with the state in registers for the whole chunk, it is about 2% of a read by Basalt's own cost table (2.3).
8. Every large product of the prompt path is a quantized tensor-core product: int8 x int8 for dense projections (exact, so a row's bits do not depend on the batch), FP8 for hyper-connections, FP4 x FP4 for experts in chunks of 1,024 tokens or more, where Basalt reports twice the read speed for KLD 0.0611 against 0.0537 (2.5).
9. Basalt plans with the 32 GiB GPU share alone: it keeps a second copy of all experts (17.55 GiB) page-locked in RAM so that expert memory can be lent (used four times in two days), leaves the 11.5 GB n-gram table on the SSD (a text's first read after a start was up to 1.6 times slower), and allocates, maps and moves memory while requests wait (2.6, 2.8, 2.9).
10. With several requests the time from the end of a round's last window to the start of the next round grows by 3.7 ms per running request and equals the window itself from 8 requests on, so the total stays at 480 to 620 tok/s from 8 to 64 requests (wall clock); and in 0.7.1 a prompt read stops every writing request until it is done, and a short request cannot overtake a long read (2.2, 2.10).

## 2. Findings

Where the model's own math is needed, see the neighbouring spec files (`docs/spec/02-gated-deltanet.md`,
`03-attention-qsa.md`, `06-ple-ngram.md`); the decode pass of Basalt is in `docs/spec/11-basalt-decode.md`. This file
only describes how Basalt organises the work around them.

### 2.1 Measured read speed on this machine

Source for all of 2.1 unless noted: the log lines "prompt N tokens = R reused + F read in T ms", written by
`B/src/program/serve/request_finish.cpp:133-134`. T runs from the start of the cache look-up
(`B/src/program/serve/request_restore.cpp:66`) to the end of the read (`B/src/program/serve/request_prefill.cpp:96`).
SNAP has 1,556 such lines; 1,550 are not marked cancelled, and 719 of those were written by 0.7.1. Measured here:
`PY S/readfit2.py SNAP 12273` (0.7.1 only: medians and fitted lines), `PY S/readfit.py SNAP` (whole log: fitted
lines), `PY S/readshare.py SNAP 12273` and `PY S/readshare.py SNAP` (shares of requests and time). **Sure** as
measurements of Basalt. The requests are this machine's mix of speed tests, coding-agent sessions and the short test
completions of other tasks, not a benchmark.

Basalt 0.7.1, by number of newly read tokens (median of the requests in each class):

| New tokens | Prefix reused: requests | tok/s | ms | Nothing reused: requests | tok/s | ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 to 8 | 130 | 147 | 34 | 4 | 179 | 44 |
| 9 to 16 | 2 | 235 | 56 | - | - | - |
| 17 to 32 | 1 | 255 | 110 | 21 | 250 | 96 |
| 33 to 64 | 19 | 309 | 194 | 226 | 303 | 197 |
| 65 to 128 | 48 | 630 | 142 | 33 | 476 | 160 |
| 129 to 256 | 42 | 983 | 193 | 2 | 1,133 | 175 |
| 257 to 512 | 16 | 1,428 | 244 | 24 | 1,369 | 249 |
| 513 to 1,024 | 20 | 2,101 | 374 | 12 | 2,670 | 371 |
| 1,025 to 2,048 | 42 | 3,384 | 463 | 12 | 3,440 | 382 |
| 2,049 to 4,096 | 21 | 4,620 | 642 | 8 | 5,294 | 568 |
| 4,097 to 8,192 | 4 | 4,912 | 1,064 | 9 | 6,106 | 977 |
| 8,193 to 16,384 | 3 | 5,300 | 2,450 | 6 | 6,326 | 1,856 |
| 16,385 to 32,768 | 4 | 5,695 | 3,740 | 2 | 6,766 | 4,795 |
| 32,769 to 65,536 | 2 | 5,456 | 8,682 | - | - | - |
| 65,537 to 131,072 | - | - | - | 3 | 6,252 | 19,275 |
| 131,073 to 262,144 | 1 | 5,324 | 33,503 | - | - | - |
| over 262,144 | 2 | 5,076 | 74,154 | - | - | - |

Least-squares lines through the same requests, time in ms against new tokens n:

| Class (0.7.1) | Requests | Line | Scatter (rms) |
| --- | ---: | --- | ---: |
| prefix reused, 1 to 64 | 152 | 20.6 + 3.00 n | 13.3 ms |
| prefix reused, 65 to 1,023 | 126 | 122.8 + 0.320 n | 19.7 ms |
| prefix reused, 1,024 to 8,192 | 67 | 224.5 + 0.151 n | 79.8 ms |
| nothing reused, 65 to 1,023 | 71 | 168.2 + 0.236 n | 46.0 ms |
| nothing reused, 1,024 to 8,192 | 29 | 174.1 + 0.150 n | 135.8 ms |
| nothing reused, 16,385 to 140,000 | 5 | -258.9 + 0.158 n | 546.5 ms |

The whole log (0.7.0 and 0.7.1 together) gives nearly the same lines: 13.5 + 3.30 n for 1 to 64 appended tokens (432
requests), 124.4 + 0.320 n for 65 to 1,023 (195 requests), 149.2 + 0.186 n for 1,024 to 8,192 (81 requests), 0.155 ms
per token for fresh reads of 16,385 to 140,000 tokens (27 requests).

What the numbers say:

- **Three regimes.** Up to 64 new tokens Basalt reads through its decode windows: 3.0 to 3.3 ms per token. From 65
  tokens on it uses the batched prompt path: a fixed 123 to 225 ms plus 0.24 to 0.32 ms per token below 1,024 tokens
  and 0.15 to 0.16 ms per token (6,300 to 6,700 tok/s) from 1,024 on. The limit of 64 is the option `short_read`
  (`B/include/basalt/models/qwen4exp/options.hpp:125-128`, used at `B/src/models/qwen4exp/serve/qfn_slots.cpp:385-388`);
  the comment there gives the reason: the batched path has a high fixed cost per run however few tokens it has.
  **Sure.** The fixed part comes from lines fitted over mixed requests (one or several parts, 2.2; warm or cold table
  rows, 2.6), so it is an average, not a property of one kernel.
- **The worst spot is 33 to 64 tokens**: 194 to 197 ms (245 requests), more than a 128-token read (142 to 160 ms).
- **Where the read time goes** (`PY S/readshare.py SNAP 12273`: 719 requests of 0.7.1, 1.94 million tokens, 454 s of
  reading in all): 56.1% of the requests read 1 to 64 tokens and took 12.2% of the time; 27.4% read 65 to 1,023 (9.6%
  of the time); 11.5% read 1,024 to 4,096 (9.4%); 3.1% read 4,097 to 16,384 (7.1%); 1.9% (14 requests) read more than
  16,384 tokens and took 61.8% of the time. The whole log gives the same picture (1,550 requests, 893 s; the five
  classes took 14.0%, 9.3%, 6.3%, 9.2% and 61.2% of the time). So two things decide how reading feels: the fixed
  cost of small reads, which nearly every request pays, and the rare full re-reads (2.7).
- **A typical turn of a long agent session** adds 79 to 88 tokens and takes 141 to 148 ms (`LOG:14824`: 85 tokens in
  141 ms at a context of 437,686 tokens; more such lines up to `LOG:14880`); a 2,023-token tool result took 704 ms
  (`LOG:14848`). The context length does not show in these small reads.
- **The context length shows in larger appended reads.** Three reads of about 5,000 tokens in one session: 5,074
  tokens on top of 39,148 took 851 ms (0.168 ms per token, `LOG:14974`), 5,033 on top of 129,812 took 1,037 ms (0.206,
  `LOG:14335`), 4,613 on top of 237,194 took 1,091 ms (0.237, `LOG:14376`). That is 0.03 to 0.04 ms more per token
  for every 100,000 tokens of context, about a fifth of what a token costs on a short context (derived). The long
  reads below agree roughly: the 437K read took 0.211 ms per token against 0.155 for short prompts, at a mean
  context of 218K, which is 0.026 ms per 100,000. It is also why appended reads are slower than fresh reads of the
  same size in the table from 2,049 tokens on.
- **Long reads.** 0.7.1 read 32,359 tokens at 6,420 and 7,112 tok/s (`LOG:15765`, `LOG:12857`), 106,611 at 6,252
  (`LOG:14899`), 129,490 at 6,243 and 6,718 (`LOG:15783`, `LOG:12891`), then slower: 178,382 tokens at 5,324
  (`LOG:15419`), 303,468 at 5,412 (`LOG:14441`), 437,178 at 4,740 (`LOG:14829`, 92.2 s). The last two also had to
  borrow expert memory for their buffers (`LOG:14437`, `LOG:14826`), so their speed mixes two effects: context length
  (2.4) and the loan (2.9). The 178K read kept buffers of its own (`LOG:15415`) and was already 15 to 20% slower than
  the 106K to 129K reads.
- **The first read of a text after a server start is slow**: 3,777 and 4,064 tok/s where the same prompts ran at
  6,128 and 6,272 six minutes later (`LOG:17543`, `LOG:17582`, `LOG:18242`, `LOG:18275`). See 2.6.
- **Unexplained outlier.** A 12,001-token read ran at 1,494 tok/s (`LOG:8447`, Basalt 0.7.0), and the reads around it
  were slow too (`LOG:8364`, `LOG:8406`, `LOG:8464`). They were the first reads after a server start: the engine
  session came up at 16:26:44 (`LOG:8020`) and the first of them ended at 16:27:21. So this is the pattern of the
  bullet above, only stronger (up to four times slower than normal, not 1.6 times). The cause is not in the log.
- **The speed-test files.** `<basalt>-tools/speed-basalt.txt` is a run of Basalt 0.7.0 (its line 1):
  reads of 4,096 / 32,344 / 129,476 tokens at 6,563 / 6,775 / 6,402 tok/s (lines 37-39), writing 139.9 to 154.2
  tok/s on new code and 240.1 to 268.4 on rewrites (lines 25-30), 147 / 221 / 335 tok/s in total for 1 / 2 / 4
  requests at once (lines 46-48). These are the "speeds to beat" of `AGENTS.md`. The quick run of 0.7.1,
  `<basalt>-tools/speed-basalt-0.7.1-quick.txt`, gave 134.6 to 147.8 on new code, 231.8 to 257.6 on
  rewrites (lines 20-25) and 292 tok/s for 4 at once (line 38). The run to compare it with is the quick run of 0.7.0,
  `<basalt>-tools/speed-basalt-0.7.0-quick.txt`: 139.6 to 156.5 on new code (lines 20-22) and 256 tok/s
  for 4 at once (line 38); its rewrite tests ran with other draft acceptance (79 to 83% against 94 to 97%) and are
  not comparable. So between the two quick runs 0.7.1 is 4 to 6% slower for one request and 14% faster for four at
  once; one run each, so both differences may be noise. The 335 tok/s of the full 0.7.0 run is another test length
  and says nothing about 0.7.1. **Sure** (files on this machine).
- **For scale.** Basalt's guide gives 32,715 tok/s for a 16K prompt and 31,173 for 32K on an RTX 5090 at 400 W with
  `--kv int8 --ple-io ram` (`B/docs/models/qwen4-35b-a3b.md:125-130`). This machine reads at about a fifth of that.
  **Likely** (their measurement, not repeated here).

### 2.2 The prompt path: parts, chunks, layers, buffers

- **Parts.** The new tokens of a request are read in up to four parts, so that the running state can be saved at
  each cut: up to the end of the system prompt, up to the end of the last picture, up to the last turn boundary,
  then the rest without the prompt's last token (`B/src/program/serve/request_prefill.cpp:41-94`). The last token is
  never read by the prompt path; it is the first row of the first decode window
  (`B/src/program/serve/request_restore.cpp:8-15`, `B/src/program/serve/prefix_anchor.hpp:34-36`). A part of at most
  64 tokens goes through decode windows (2.1). Every part is a read of its own, with its own chunks;
  Basalt's comment says an extra part costs more than reading a system prompt of under 2,048 tokens again
  (`request_prefill.cpp:60-64`). **Sure.**
- **Chunks.** A part is cut into the fewest equal chunks that stay under a cap, each rounded up to a multiple of 256
  tokens (`B/include/basalt/prefill/chunk_plan.hpp:26-40`). The cap is 16,384 tokens on one GPU that holds every
  expert (`B/src/models/qwen4exp/load/resident_plan.cpp:99-105`; `LOG:17154`). Basalt's comments give two reasons for
  the cap: past a few thousand tokens the cost per token stops falling, because a chunk's experts are read once
  whatever its size, and then rises with the chunk (`B/src/models/qwen4exp/serve/qfn_read.cpp:125-127`); and a
  larger chunk needs more borrowed expert memory, which
  must be refilled afterwards (`resident_plan.cpp:99-102`). **Sure** for the rule; **likely** for the reasons (their
  measurements are from an RTX 5090).
- **Layers.** Inside a chunk, all tokens go through layer 0, then all through layer 1, and so on
  (`B/src/models/qwen4exp/prefill/run.cpp:45-52, 77-87`). A layer is two halves, the mixer (Gated DeltaNet or
  attention) and the expert block, each between a hyper-connection read and write
  (`B/src/models/qwen4exp/prefill/layer.cpp:71-139`). The write of one half and the read of the next run as one fused
  kernel (`layer.cpp:140-169`). **Sure.**
- **Row formats.** The four residual streams (4 x 2048 values per token) are FP32 between chunks and BF16 inside a
  chunk (`B/src/models/qwen4exp/prefill/state.hpp:43-44`). A kernel whose output feeds a quantized product writes
  the quantized copy itself (codes plus one scale per token; Basalt calls it a plane), so no separate pass over
  memory quantizes activations (`layer.cpp:71-83`, `B/src/models/qwen4exp/prefill/gdn.cpp:38-45`,
  `B/src/models/qwen4exp/prefill/qsa.cpp:253-259`). **Sure.**
- **Scratch.** The buffers of a 16,384-token chunk take 2.82 GiB (`LOG:17155`, `LOG:17259`): 185 KB per token of
  chunk. The smallest read takes 0.41 GiB (2.1, below). The sizes are computed per buffer in
  `B/src/models/qwen4exp/prefill/layout.cpp:100-330` (total in `bytes_needed`, line 497). **Sure.**
- **The buffers are allocated on the request path.** A read calls `cudaMalloc` for its buffers when the region it
  still holds is smaller than it needs and enough GPU memory is free (`qfn_read.cpp:197-215`). It frees them when it
  ends, after a device-wide synchronize, because the KV planner counts free memory between requests
  (`qfn_read.cpp:56-64, 349-354`). One exception: when another admission follows directly, the buffers are kept and
  released at the start of the next batch round (`B/src/models/qwen4exp/serve/qfn_session.hpp:17`;
  `B/src/models/qwen4exp/serve/qfn_engine.hpp:351`; `B/src/models/qwen4exp/serve/batch.cpp:23-25`). Before a read,
  idle conversations can also be moved out of GPU memory to make room for the buffers (2.9). SNAP has
  662 such allocations: 202 of 0.41 GiB, 115 of 0.46, 80 of 0.58, 41 of 2.82 GiB (measured here:
  `grep -o "a read keeps its buffers in [0-9.]* GiB" SNAP | sort | uniq -c | sort -rn`). **Sure.** What an allocation
  of that size costs under Windows was not measured.
- **Warm-up.** At start Basalt reads two internal prompts of 16,385 and 8,449 tokens so that no request pays for
  kernel loading (`LOG:17266`, 5.7 s). **Sure.**
- **A read is exclusive.** In 0.7.1 the Qwen4 engine never reads beside decoding slots: the flag is set to false at
  the start of every read with the comment that a read owns the GPU and the slots wait
  (`B/src/models/qwen4exp/serve/qfn_read.cpp:117`; also `B/src/models/qwen4exp/adapter.cpp:47` and
  `B/src/models/qwen4exp/serve/qfn_session.hpp:18`). `B/docs/running.md:44-48` says a prompt longer than 16,384 tokens
  is read beside the decoding slots; the code of 0.7.1 does not do that. **Sure** from the code; not observed in the
  log. Nor can a shorter request overtake a long read in this engine. `B/docs/architecture/continuous.md:50-53`
  describes that for Basalt in general, but the generic server only interrupts a read for an engine that declares
  its reads yieldable or gives a window grid (`B/src/program/serve/session_engine.cpp:1518-1519`;
  `B/src/program/serve/prompt_window.hpp:85-97`). The Qwen4 session does neither: its grid is 0 rows
  (`qfn_session.hpp:18`) and it keeps the default "not yieldable" (`B/include/basalt/model/adapter.hpp:180-189`), so
  every part is read in one call. The same document says it for Flash-Next, whose serve code Qwen4 uses: it reads
  alone and "a decoder waits for a long read" (`continuous.md:112`). SNAP has no line of a read giving way.
  **Sure** from the code (corrected by the fact check; the first version called the overtaking "likely").

**Weight bytes per chunk (derived; this is the most important number of this section).** A chunk reads every weight
it uses once. The dense part is 1.9 GB (int8 projections 1.42 GB, FP8 hyper-connections 0.35 GB, small tensors 0.13
GB; section sizes in 2.11). The experts are 18.12 GB in all. A chunk of n tokens asks for n x 8 experts per layer out
of 256. If the routing were uniform and independent, a layer's share of touched experts would be 1 - (1 - 8/256)^n
(the formula Basalt's documents use for rows of different conversations, `B/docs/architecture/batching.md:256-257`):

| Tokens in the chunk | Experts touched | Weight bytes read | Time at 272 GB/s | Basalt 0.7.1 measured (2.1) |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 22% | 6.0 GB | 22 ms | 34 to 45 ms |
| 16 | 40% | 9.1 GB | 34 ms | 56 to 69 ms |
| 32 | 64% | 13.5 GB | 49 ms | 96 to 117 ms |
| 64 | 87% | 17.6 GB | 65 ms | 194 to 213 ms |
| 128 | 98% | 19.7 GB | 72 ms | 142 to 164 ms |
| 256 and more | 100% | 20.0 GB | 74 ms | about 200 ms and up |

The last column is taken from the class medians and the fitted lines of 2.1.

- Real routing is not uniform (Basalt ships a profile that ranks expert use, `LOG:16786`), so small chunks touch
  fewer experts than the table says. From a few hundred tokens on the table holds: **every chunk reads about 20 GB
  of weights, which takes 74 ms at this machine's memory speed whatever the engine does.** Basalt's fixed cost of 123
  to 225 ms is 1.7 to 3 times that floor. The rest of its fixed cost is not weight bytes. Candidates: the buffer
  allocation, K/V mapping and moving idle conversations out (2.8, 2.9), the saved state of a turn boundary (63 MiB,
  2.7), the reply header read through windows (20 to 45 ms by the lines of 2.1), a second part of the same prompt,
  rows fetched from the file (2.6), kernel launches (the prompt path is not a captured graph; the graphs captured
  at start are the decode windows', `LOG:17163-17170`, `LOG:17257`). None of these was measured separately.
- Per token of a long read the weights are a small cost: 20 GB / 16,384 = 1.2 MB, 4.5 us at 272 GB/s, 3% of the
  155 us a token takes. In a 4,096-token chunk it is 18 us per token (12%), in a 1,024-token chunk 72 us.
  So on this machine the chunk should be as long as the scratch allows, and a part should never be split without need.
- Up to 64 tokens Basalt's window path takes 1.5 to 3.3 times as long as the weight bytes of the table need. A
  batched path that reads only the touched experts once would be the cheaper way for every size.
- **Why the window path costs 3 ms per token (derived; added by the fact check).** A short read is fed through
  ordinary decode windows of 8 rows (the window width of this server, `B/build/serve.log` line 3: "spec=8"), so 64
  tokens are 8 windows of about 24 ms each. By the table one window with 8 new tokens reads about 6 GB, 22 ms. Each
  window is therefore close to its own weight-byte floor already. The loss is that the dense weights and many
  experts are read again in every window: 8 x 6 GB = 48 GB for 64 tokens, where one batched pass reads 17.6 GB.

### 2.3 Gated DeltaNet for many tokens at once

The math of the chunk form is in `docs/spec/02-gated-deltanet.md`, section 4.4: for a run of n tokens, one triangular
solve with an n x n matrix replaces n sequential state updates, and the state is touched once per run. Basalt uses
n = 16 (`B/src/kernels/cuda/gdn_prompt.cu:28`). How it organises the work:

- **Projections first.** One int8 product makes q, k, v for all tokens of the chunk; the decay and write-strength
  gates come from BF16 products (`B/src/models/qwen4exp/prefill/gdn.cpp:21-35`,
  `B/include/basalt/kernels/gdn_prompt.hpp:17-18`). **Sure.**
- **A prepare kernel** works per run of 16 tokens and per key head: it applies the convolution to q and k,
  normalises them and stores them as one BF16 packet of 8,192 bytes. Per value head it builds a control packet of
  2,304 bytes: the 16 x 16 solve matrix (the inverse of I + L times the write strengths, by forward substitution), the
  16 x 16 decayed q.k products, and the decays from the run's start and to its end (`gdn_prompt.cu:3-6, 33-47,
  219-236`). Scratch: 16 x 8,192 + 32 x 2,304 = 204,800 bytes per 16 tokens, 12.8 KB per token (`gdn_prompt.cu:686-689`;
  arithmetic mine). **Sure.**
- **A recurrence kernel** then runs once per layer for the whole chunk. One block handles one value head and one
  stripe of the state's 128 columns. Its warps keep their part of the FP32 state in the tensor-core accumulator
  registers from the first run of the chunk to the last, so the state is read from memory once and written once per
  chunk. One more warp streams the packets and the convolved values through a ring of 4 stages with asynchronous
  copies, so the computing warps never wait for memory and never wait for each other (`gdn_prompt.cu:252-261,
  395-470`). **Sure.**
- **Precision.** The state stays FP32. The products with the state take BF16 or TF32 operands, the outputs leave as
  BF16 (`gdn_prompt.cu:5-6, 407-457`; `docs/spec/02-gated-deltanet.md`, section 8, Basalt row 8, lists what this
  changes numerically). **Sure.**
- **Cost.** The stripe width is picked from a table of times per 16-token run measured on an RTX 5090
  (`gdn_prompt.cu:630-651`). For 32 value heads on 48 SMs the rule picks stripes of 32 columns and predicts 1,442 ns
  per run and layer: 90 ns per token and layer, 2.7 us per token for the 30 layers, under 2% of the 155 us a token
  takes here (derived; the table's times are the 5090's and were not measured on this GPU). The prepare kernel and
  the projections are not in that figure.
- **What is saved from this layer** for a checkpoint: the FP32 state (128 x 32 x 128 values) and the last three
  convolution inputs (8,192 channels x 3), per layer (`B/src/models/qwen4exp/conversation/conversation_state.cpp:107-116`).

### 2.4 Sparse attention in the prompt path

The rule itself is in `docs/spec/03-attention-qsa.md`: every attention layer keeps one pooled key per block of 4
cells; a query scores every block (4 indexer heads x 128 values), attends to the best blocks up to 2,048 cells plus the
unfinished last block, and attends to everything while the context is at most 2,051 cells
(`B/include/basalt/models/qwen4exp/kernels/qsa.hpp:124-128, 249-258`). In a prompt chunk Basalt does this for all
tokens of the chunk at once (`B/src/models/qwen4exp/prefill/qsa.cpp`; line numbers below are of that file):

1. One int8 product makes the query rows, K, V and the indexer's query and key rows for the whole chunk (41-57).
2. K and V of the whole chunk are appended to the cache first (81-105), then the indexer keys, in three launches
   instead of one per token (119-127). Queries only start after that; each query is limited to its own position by
   its own block count.
3. Block scores for many queries per launch. Basalt prefers a BF16 tensor-core scorer. If that one declines, a
   two-pass scorer is used for long contexts: a cheap pass over every block, a proven bound on that pass's error, and
   the precise score only for blocks whose bound reaches the cut-off, so the selection equals the precise scorer's
   (138-149, 172-190; `B/include/basalt/models/qwen4exp/kernels/qsa_two_pass.hpp:1-33`). Which scorer ran on this
   machine is not in the log.
4. The scores of one launch are limited to 24 MiB so that they stay in the L2 cache between the scorer and the
   selection (151-165). The comment names the 96 MB L2 of the RTX 5090; this GPU reports 24 MB (`LOG:17260`), so the
   window fills its whole L2 here. The window is used only when it holds more queries than the fixed batch (256 to 4,096 queries,
   sized from the scratch); with 4 bytes per block and query it holds 256 queries up to 24,576 blocks, 98K tokens of
   context. Beyond that at the latest the scorer uses the fixed batch and the scores go through memory (derived from lines 155-165 and
   `B/src/models/qwen4exp/prefill/layout.cpp:360-363`).
5. Selection by a partitioned radix select on the GPU (192-196).
6. Attention: eight adjacent queries share one block of threads per key/value head. It walks the union of the eight
   selections once, with a membership bit per query for every cell, so K and V are loaded once for the eight
   queries. Products are FP16 tensor-core products with FP32 sums; int8 K/V codes enter exactly and their scales are
   applied in FP32. If the union of a tile exceeds 1,280 blocks, the tile falls back to one kernel per query
   (`B/src/models/qwen4exp/kernels/qsa_prompt_union.cu:3-10, 27-33`;
   `B/include/basalt/models/qwen4exp/kernels/qsa_prompt_attn.hpp:11-18, 43-50`). The same kernel applies the output
   gate and writes the int8 plane for the output projection (252-254, 284).

All **sure** (source), except where marked.

- **Bits depend on the neighbours.** With the union kernel a query's result depends on which other queries share its
  tile (`qsa_prompt_attn.hpp:45-46`), so the K/V a prompt leaves behind depend on how it was cut. Basalt's own texts
  disagree on this: the 0.7.0 changelog says a token's bits no longer depend on the chunk width
  (`B/docs/changelog/0.7.0.md`, "Other models", Qwen4 entry), a source comment says chunking changes the rounding and
  answers can differ by near-ties (`B/src/models/qwen4exp/serve/qfn_read.cpp:128-129`). **Open.**
- **Cost grows with the context (derived).** A query at position p scores p/4 blocks with 512 multiply-adds each
  (`docs/spec/03-attention-qsa.md`, section 7.4). At 437K tokens that is 56 million multiply-adds per query and
  layer, 0.56 billion per token over the ten attention layers, and 437 KB of FP32 scores per query and layer (4.4 MB
  per token) that the scorer writes and the selection reads. Measured (2.1): 0.03 to 0.04 ms more per token for every
  100,000 tokens of context on appended reads; the 437K read took 211 us per token against 155 for short prompts,
  56 us more at a mean context of 218K. Writing and reading the scores at that mean context is 4.4 MB per token, 16
  us at 272 GB/s: about a third of the extra time. The rest is the scoring arithmetic and the selection; the log
  does not split them.
- **K/V bytes (derived).** A decode row reads its 2,051 selected cells: 2,051 x 1,056 bytes = 2.2 MB per layer with
  int8 KV (2.8), 22 MB per token over ten layers, 80 us at 272 GB/s. The union kernel reads at most 1,280 blocks x 4
  cells x 1,056 bytes = 5.4 MB per layer for eight queries, 0.68 MB per query. How much the selections of adjacent
  tokens really overlap is not known (`docs/spec/03-attention-qsa.md`, section 7.5, asks the same).

### 2.5 Quantized tensor-core products and activation formats

| Product in the prompt path | Weights | Activations | Tensor-core form | Source |
| --- | --- | --- | --- | --- |
| Dense projections: attention q, k, v, o; Gated DeltaNet in and out; shared expert; indexer q and k | int8, one FP32 scale per output row | int8, one FP32 scale per token | int8 x int8 into int32 (k = 32 per step), summed exactly over the whole row, scaled once at the end | `B/include/basalt/prefill/i8_gemm.hpp:1-5`; `B/docs/precision/qwen4-35b-a3b.md:17` |
| Hyper-connection down (8192 to 256) | FP8 (E4M3), one BF16 scale per row | FP8 (E4M3), one FP32 scale per token (largest value / 448) | block-scaled FP8 form with both block scales set to 1 | `B/src/models/qwen4exp/prefill/layer.cpp:86-94`; `B/include/basalt/kernels/fp8_gemm.hpp:1-9`; `B/include/basalt/kernels/fp8_tma/common.cuh:117-132` |
| Hyper-connection up and mix (256 to 4 x 2048) | FP8 (E4M3) | FP8 (E4M3) | plain FP8 form, fused with the mix into the streams | `B/src/models/qwen4exp/prefill/kernels_body.inc:268-286` |
| Routed experts, chunks of 1,024 tokens or more | NVFP4 as stored (4-bit codes, one scale per 16 values, one FP32 scale per matrix) | FP4: 4-bit codes, one scale per 16 values, one FP32 scale per token | block-scaled FP4 form (k = 64 per step) | `B/include/basalt/prefill/moe_fp4.hpp:1-5`; `B/src/prefill/moe_fp4.cu:53-57, 128-131` |
| Routed experts, shorter chunks | NVFP4 codes | int8 planes | an integer path Basalt calls MMQ (not studied here) | `B/src/models/qwen4exp/prefill/layout.hpp:61-62`; `B/src/models/qwen4exp/prefill/layout.cpp:262-263` |
| Router, Gated DeltaNet gates, n-gram key and value projections | BF16 | BF16 | BF16 products (the n-gram block through cuBLAS, `B/src/models/qwen4exp/prefill/run.cpp:34-44`) | `B/docs/precision/qwen4-35b-a3b.md:18` |

- **Why int8 for the dense part.** The sums are exact integers, so a row's bits depend neither on the number of
  tokens in the call nor on the kernel that ran it (`i8_gemm.hpp:3-5`). That is what lets one request give the same
  tokens alone and batched (`B/docs/changelog/0.7.1.md`, "serves many requests faster"). **Sure** for the mechanism.
- **Block-scaled FP8.** Basalt uses the block-scaled instruction with both scales equal to 1 because, on the RTX
  5090, the plain FP8 instruction accumulates at half the rate (`fp8_tma/common.cuh:117-119`; the same remark in
  `B/src/prefill/fp8_gemm.cu:8-9`). **Likely**, and for another GPU; not measured here. The up-and-mix kernel still
  uses the plain form.
- **How an expert layer runs with FP4 activations** (`B/src/models/qwen4exp/prefill/expert_fp4.cpp:15-86`;
  `moe_fp4.hpp:128-159`): each token's input row is rounded to FP4 once; the (token, expert) pairs are sorted by
  expert on the GPU, with no host round trip; for up to 128 experts per launch the gate/up product reads each row's
  token plane and writes BF16 rows of width 512; those are rounded to FP4 in one pass; the down product follows. The
  weights are read in place from each expert's blob. Rounding of an activation row: one FP32 scale per token (largest
  value / (6 x 448)), one 8-bit scale per 16 values, codes rounded to nearest even (`moe_fp4.cu:128-131`). **Sure.**
- **Why not below 1,024 tokens.** With few tokens most expert tiles are nearly empty and the per-expert launches
  dominate (`layout.hpp:61`). That matches 2.1: 0.32 ms per token below 1,024 against 0.15 above. **Sure** for the
  rule; the cause is their comment. The start line "prefill MMQ" (`LOG:16782`) names the path of the short chunks;
  the FP4 kernels are announced at their first use, here by the warm-up reads (`LOG:17261`).
- **Kernel structure.** The big products are producer/consumer kernels: one warp group loads tiles through the tensor
  memory accelerator into a ring guarded by barriers, eight warps consume them (`B/src/prefill/fp4_dense.cu:1-6`).
  The kernels are compiled for compute capability 12.1 on Arm64 (`B/CMakeLists.txt:3, 72`), and the log confirms the
  FP4 expert kernels run here (`LOG:17261`). **Sure.**
- **Quality, as Basalt reports it** (`B/docs/precision/qwen4-35b-a3b.md:65-69`; its own pack, its own test set,
  against BF16): FP4 activations into the experts during decode raised KLD from 0.0718 to 0.1074, so decode keeps
  16-bit activations. Prompt reads with FP4 activations cost nothing measurable on short conversations; on long ones
  KLD was 0.0611 against 0.0537, at about twice the read speed. **Likely.** Two cautions: PACK on this machine was
  built without calibration from another checkpoint, so these numbers are not PACK's; and the checkpoint we use
  declares 4-bit float input activations with groups of 16 for its experts (CFG, `quantization_config.config_groups
  .group_0.input_activations`), so it was produced for FP4 activations. Whether that changes the quality cost is open.

### 2.6 The n-gram embedding and its table

The math is in `docs/spec/06-ple-ngram.md`. What matters for the design:

- **Access pattern.** Every token needs 16 rows of the table, chosen by a hash of the last three token ids that is
  computed on the host (`B/include/basalt/models/qwen4exp/kernels/ngram.hpp:5-7, 37-39`). The 16 rows lie at 16
  unrelated places. **Sure.**
- **Size.** 160,003,584 rows (`LOG:16792`) of 128 values. The checkpoint stores them as FP8 (20.48 GB). PACK holds
  them re-rounded to 4 bits (18 bytes per 32 values, 72 bytes per row, 11.52 GB; `ngram.hpp:33-34, 51-54` for the
  format, `basalt-convert.ps1:13` for the choice) inside its `gguf` section (2.11). **Sure**; sizes are arithmetic.
- **Basalt does not load the table.** Its default (`ple-io direct`) fetches every row with a 4 KiB file read
  (`B/docs/configuration/index.md:133`; `B/include/basalt/ngram/ple_reader.hpp:1-16`). In decode the 16 reads are
  issued as soon as the token id is known and collected before layer 1 needs them, so they hide behind the embedding
  and layer 0 (`ple_reader.hpp:5-10`). A cache keeps the last 1,048,576 fetched rows, and at most 256 reads are in
  flight (`ngram.hpp:137-138`). **Sure.**
- **On Windows these reads go through the file cache.** Basalt also maps the same file for its experts
  (`LOG:16925`), and its comment says that NTFS completes unbuffered reads of a mapped file one at a time, so it
  opens the file buffered (`B/src/platform/direct_file.cpp:205-212`; `B/docs/platforms.md:85`). The table therefore
  ends up in Windows' file cache bit by bit: RAM that the engine neither counts nor controls. **Sure** for the code
  path; how much is cached at any time was not measured.
- **In a prompt chunk** the hash and the row reads run on host threads (2,048 tokens per thread, up to 8 threads)
  while the GPU works on layer 0; the rows are uploaded just before layer 1, and the next chunk's reads start at once
  (`B/src/models/qwen4exp/prefill/ple.cpp:21-51, 54-83`; `B/src/models/qwen4exp/prefill/run.cpp:31-33`). A
  16,384-token chunk asks for 262,144 rows; at 6,500 tok/s that is 104,000 row reads per second. The comment says one
  thread's random reads of the table take several times as long as layer 0 (`ple.cpp:24-25`). **Sure.**
- **More of the chunk path** (added by the fact check). The gathered rows are uploaded as FP32, 2,048 values per
  token: 134 MB for a 16,384-token chunk (`ple.cpp:66`). The reader fetches a page only once for rows that share it
  and keeps fetched rows in the row cache, which evicts by a clock hand. For the later parts of a prompt a
  background thread fetches rows ahead while the earlier parts are read, for at most as many tokens as a
  thirty-second of the cache's rows (`ple.cpp:84-115`;
  `B/include/basalt/models/qwen4exp/prefill/prefill.hpp:132-135`). **Sure.**
- **The SSD is kept awake**: one page of the table is read after 40 ms without a read, until 60 s after the last
  request (`LOG:16790`; `B/src/models/qwen4exp/load/vision.cpp:49-57`). So an idle drive's wake-up time was a real
  problem for them. **Sure.**
- **What cold rows cost here (likely).** In the first test run after the start of 20:45, the first prompt of each
  size was slow and a second prompt of nearly the same size, sent right after it, was not: 2,984 tokens in 732 ms,
  then 3,007 in 564 ms; 5,987 in 1,585 ms, then 6,010 in 1,030 ms; 11,726 in 2,885 ms, then 11,749 in 1,924 ms
  (`LOG:17532`, `LOG:17537`, `LOG:17543`, `LOG:17553`, `LOG:17582`, `LOG:17594`). Six minutes later the 5,987- and
  11,726-token prompts took 977 and 1,870 ms (`LOG:18242`, `LOG:18275`). So a text that is read for the first time
  after a start cost 0.06 to 0.10 ms per token more, up to 1.6 times the normal time. The log does not name the
  cause. The rows fetched from the file on demand are the obvious candidate (the n-gram rows, and the token-embedding
  rows that Basalt keeps in mapped host memory, `LOG:16785`): weights and buffers are in GPU memory by then (2.9).
- **Their own benchmarks avoid the SSD**: the RTX 5090 numbers were made with `--ple-io ram`, the whole table locked
  in RAM (`B/docs/models/qwen4-35b-a3b.md:116`). **Sure.**

### 2.7 The conversation cache

**What a conversation consists of.**

| Part | Size | Can it be cut back to an earlier position? | Source |
| --- | --- | --- | --- |
| K and V of the ten attention layers | 1,056 bytes per token and layer with int8 (2.8) | Yes: one cell per position, only appended | `B/include/basalt/models/qwen4exp/kernels/kv_q8.hpp:1-26` |
| Pooled indexer keys | 512 bytes (128 FP32 values) per 4 tokens and layer | Yes, at block borders | `B/include/basalt/models/qwen4exp/kernels/qsa.hpp:76-84` |
| Running state | 66,179,112 bytes (63.1 MiB), whatever the length | No | `B/src/models/qwen4exp/conversation/conversation_state.cpp:107-129`; `LOG:17268` |
| Token ids, picture keys | small | Yes | `B/include/basalt/core/conversation_cache.hpp:244-262` |

The running state is: per Gated DeltaNet layer the FP32 state (128 x 32 x 128 values) and the last three inputs of
the convolution (8,192 x 3), 30 layers, 65,863,680 bytes; the n-gram block's history (9 rows of 8,192 FP32 values,
294,912 bytes); per attention layer the indexer's unfinished block (3 raw keys, one spare key, one position; 2,052
bytes). The sum is mine from the sizes in the cited lines and equals the log's 63.1 MiB. The Gated DeltaNet state
after token t is a decayed sum of all earlier writes and has no inverse, so the only way back to an earlier
position is a saved copy. **Sure.**

**Where Basalt saves the running state** (a "checkpoint"):

- At the end of the system prompt including the tool list, if it has at least 2,048 tokens. This is the "root". Every
  new chat of the same client shares it, and it is the last checkpoint to leave: the pool takes a root only when nothing else is left to evict
  (`B/src/program/serve/request_prefill.cpp:60-68`; `B/src/program/serve/prompt_parts.hpp:41-61`;
  `B/include/basalt/program/conv_cache.hpp:4-24`; `B/docs/configuration/index.md:189`). Qwen4's reasoning-effort
  system turn in front of the client's system prompt counts as part of it (`prompt_parts.hpp:47-49`).
- Right before the header of the reply that the request asks for, i.e. at the end of the conversation so far
  (`request_prefill.cpp:41-50`; `prompt_parts.hpp:24-39`). Basalt's comment gives the reason: the next request
  renders the same history, but not always the same header and not always the thinking of this reply, so the live
  end of the slot is often useless and this saved state is what the next turn continues from.
- After the last picture of the prompt (`request_prefill.cpp:69-81`).
- **Not at regular distances.** The option for a checkpoint every 16,384 read tokens is documented for another
  model only (`B/docs/configuration/index.md:188`). The Qwen4 engine parses it and never reads it (measured here:
  `grep -rn "prompt_cache_every" B/src B/include` finds only the parser, `B/src/models/qwen4exp/flags.cpp:27`, the
  field, `B/include/basalt/models/qwen4exp/options.hpp:139`, and one comment). The log agrees: the read of 437,178
  tokens ended with 2 checkpoints (`LOG:14829`).

All **sure**.

**How many are kept.** Three per slot between requests: the root and the last two turn ends (`conv_cache.hpp:46-51`;
`B/docs/running.md:25-27`). While a request runs, the slot's chain may hold up to six (the `prompt-cache` option). All slots share a page-locked pool of host RAM, 4,096 MiB by default: 63 checkpoints
plus one being saved (`B/docs/configuration/index.md:187`; `LOG:17268`). When it is full, the least recently used
checkpoint that is not a root leaves (`conv_cache.hpp:38-44, 76-89`). A checkpoint is copied from the device into
the pool asynchronously (`B/src/program/serve/runtime.cpp:125-199`). **Sure.**

**How a request finds what it can reuse.**

1. The Python front end picks the slot: the one the client's session header names, else the idle slot with the
   longest shared prefix, then the least recently used (`B/docs/running.md:34-40`;
   `B/serve/engine/process.py:1946-1998`; the engine answers the question per idle slot,
   `B/src/program/serve/prompt_handles.cpp:14-38, 70-93`).
2. In the slot, the engine compares the prompt's token ids with the live conversation and with each checkpoint and
   takes the longest that the prompt fully contains (`B/src/program/serve/request_restore.cpp:147-155`). The live
   conversation counts only if the prompt contains all of it and is longer
   (`B/src/program/serve/prefix_anchor.hpp:37-41`).
3. If the ids differ but the held ids after the common part spell exactly the bytes of the prompt's next tokens and
   end on a token border, the held ids are kept and stand for those prompt tokens (`prefix_anchor.hpp:1-7, 42-73,
   130-138`; tokens without bytes, such as turn markers, must match by id, lines 46-52). Reason: the model can write
   a text in other token pieces than the tokenizer cuts the same text into. In this engine only the live
   conversation of the request's own slot is tried this way: not the saved states, and not other slots. The
   branches for idle slots and for other slots' checkpoints (`B/src/program/serve/request_restore.cpp:17-63,
   164-190`) need slots that can copy cells from each other, which Qwen4's cannot
   (`B/src/program/serve/session_engine.cpp:518-525`). A system prompt is therefore shared between slots only when
   the front end picks the slot that holds it, or through a parked conversation (step 4; for example `LOG:14903`
   to `LOG:14917`). It is off for
   prompts with pictures (`B/docs/running.md:29-30`). 236 requests needed it: 15% of all 1,556 and 33% of the 723
   that reused a prefix (measured here: `PY S/reusecount.py SNAP`).
   - The kept ids stay in the conversation, so the same first difference comes back with every later turn. The
     236 log lines name only 8 different positions; one of them 64 times (measured here: `grep -o "prompt kept the
     ids of [a-z0-9 ]* from token [0-9]* on" SNAP | sort | uniq -c`).
   - The comparison is not tried when more than 131,072 held ids follow the first difference
     (`prefix_anchor.hpp:31-32, 42`; the comment calls the limit "a reply's worth"). What that did here is below.
4. Other places to look: conversations parked in RAM, then on disk (`request_restore.cpp:191-199`). A parked
   conversation that shares only its start with the prompt lends its checkpoint and stays parked (376-388). Two live
   slots of this engine cannot copy cells from each other (`B/src/program/serve/session_engine.cpp:518-525`).
5. Checkpoints beyond the point of reuse are deleted (413-417).

All **sure**.

**What the policy cost in practice** (measured here: the log of one coding-agent session, 2026-12-07 12:13 to
12:59, in slots 1 and 3). The session grew to 456K tokens. Normal turns reused everything and read 79 to 2,023 new
tokens (`LOG:14824`, `LOG:14848`). Three requests reused only the root, 3,059 tokens, and read everything else
again: 303,468 tokens in 56 s (`LOG:14441`), 437,178 in 92 s (`LOG:14829`), 178,382 in 33.5 s (`LOG:15419`). Together
that is 182 s, 40% of the 454 s that 0.7.1 spent reading in SNAP (2.1). **Sure.**

The cause is the 131,072 limit of step 3 (derived; it fits three cases out of three). The held conversation after a
request is its prompt plus what it generated; the next request reuses exactly one token less (for example 290,649
+ 9,892 = 300,541 held, 300,540 reused, `LOG:14425`, `LOG:14432`). Whether the slot holds that last token is not in the log, so the "ids past the
difference" below may each be one too high; all three cases cross 131,072 either way:

| Re-read | First difference at token | Last request that still matched: held ids, ids past the difference | The re-read request: held ids, ids past the difference |
| --- | ---: | --- | --- |
| `LOG:14441` | 173,955 (`LOG:14426`) | 300,541, 126,586 (`LOG:14432`) | 305,256, 131,301 |
| `LOG:14829` | 307,345 (`LOG:14818`) | 437,687, 130,342 (`LOG:14824`) | 440,151, 132,806 |
| `LOG:15419` | 46,682 (`LOG:15404`) | 177,466, 130,784 (`LOG:15409`) | 178,292, 131,610 |

Each re-read came with the first request after the conversation had more than 131,072 ids behind its first
differently spelled token. From then on the byte comparison is not tried. The live conversation and both saved turn
ends contain the model's own pieces, so they no longer equal the prompt as the tokenizer cuts it, and only the root
does. After the re-read the slot holds the tokenizer's pieces, and the next different spelling starts the count
again (`LOG:14442`: a new first difference at 307,345, three seconds after the first re-read).

Two things follow. A matcher without that limit would have read nothing again. Saved states at regular distances
would only have shortened each re-read to about 131K tokens (from the last state before the first difference), so
they do not replace a matcher that always works. They help when a client really changes old messages; the log
cannot tell such requests from new conversations that share the system prompt (for example `LOG:14917`).

**Parking.** When GPU memory for KV runs short, an idle conversation is copied to host RAM: K, V, pooled keys and
its checkpoints. This happened 295 times (measured here: `grep -c "left VRAM to RAM" SNAP`). 456,287 tokens were
5,410 MiB and took 599 ms (`LOG:14886`); 1,596 tokens were 144 MiB and took 7 ms (`LOG:16610`); the smallest were 126
MiB, two saved states and almost no cells. The sizes fit 11,840 bytes per token plus two to four states of 63.1 MiB
(derived). The large copy ran at 9 GiB/s (7.4 to 9.7 for the large ones); the 273 moves of up to 200 MiB ran at 13 GiB/s in
the median (11 ms for about 144 MiB; 2 to 31 GiB/s; measured here: `PY <ref>/scratch/12-basalt-prefill-cache-verify/stats1.py SNAP`), far below the 126 GB/s Basalt measured
for host-to-device copies at start (`LOG:16783`). Restoring a parked checkpoint happened 97 times and took 4.8 to
10.4 ms (`LOG:11982`, `LOG:16615`), once 469 ms (`LOG:14903`). At most 14.8 GB were parked at once (`LOG:16615`). The
documented default for the RAM budget is 0 = off (`B/docs/configuration/index.md:192`), but that budget does not
apply to these moves: a conversation that the KV pool moves out of an idle slot is kept outside the byte budget, at
most one per slot (`B/include/basalt/core/conversation_cache.hpp:356, 510-530`). It is admitted as long as physical
RAM stays above a floor, the largest of `conversation-cache-min-free-mib` (2,560), the disk tier's floor and a
reserve of 2,048 MiB (`B/src/program/serve/session_engine.cpp:695-731`). At most 19 conversations were parked at
once in SNAP. A disk tier exists and is off by default (`B/docs/running.md:136-141`). **Sure** for the numbers.

### 2.8 The KV cache: formats and bytes per token

A cell is the K and V of one token in one attention layer: 2 heads x 256 values, twice, 1,024 values (CFG). Basalt
stores four cells, one indexer block, as one page (`B/include/basalt/models/qwen4exp/kernels/qsa.hpp:61-74, 110-113`).
Besides the cells every layer keeps one pooled indexer key per block: 128 FP32 values, 512 bytes, in every format
(`qsa.hpp:76-84`). That is 1,280 bytes per token over the ten layers.

| `--kv` | Bytes per cell | Bytes per token, ten layers plus pooled keys | 524,288 tokens | Layout | Source |
| --- | ---: | ---: | ---: | --- | --- |
| `fp16` (Basalt's default) | 2,048 | 21,760 | 10.6 GiB | FP16 values | `qsa.hpp:61-74`; `B/docs/configuration/index.md:111` |
| `int8` (used here; Basalt's guide recommends it) | 1,056 | 11,840 | 5.78 GiB | 1,024 code bytes and 16 FP16 scales, one per 64 values (largest magnitude / 127) | `B/include/basalt/models/qwen4exp/kernels/kv_q8.hpp:1-26`; `B/docs/models/qwen4-35b-a3b.md:60` |
| `q4_0` | 576 | 7,040 | 3.44 GiB | 4-bit codes after a 256-point Hadamard rotation of K, V and the query | `B/include/basalt/models/qwen4exp/kernels/kv_q4.hpp:1-9, 31-37` |

The bytes per token and the totals are my arithmetic. Three more formats are accepted (`nvfp4`, `k8v4`, `k8v5`).
Basalt's option table gives `nvfp4` as about half of `int8`, `k8v4` as 816 bytes per cell and `k8v5` as 928 bytes per
cell on Flash-Next (`B/docs/configuration/index.md:111`); these were not checked in the source, and Basalt's guide says none of the 4-bit formats was measured on this model
(`B/docs/models/qwen4-35b-a3b.md:60`).

- **Checked against the log (derived).** One slot reserves 6,342,962,688 bytes for 524,288 tokens (`LOG:16859`). That
  is 524,288 x 11,840 bytes plus 135,392,768 bytes (129.1 MiB): one running state (63.1 MiB, 2.7) and about 66 MiB
  that neither the first version of this file nor the fact check could assign to a named buffer. So the true cost
  of context with `--kv int8` is 11,840 bytes per token, of which 11% are the pooled keys.
- **Quality of int8, as Basalt reports it**: KLD +0.0016 +- 0.0012 on its chat set and +0.0006 +- 0.0015 on its
  multilingual set against `fp16` (`B/docs/precision/qwen4-35b-a3b.md:73-75`). **Likely** (their pack, their sets).
- **The format is also a speed setting (derived).** A decode row reads its 2,051 selected cells in every attention
  layer: 21.7 MB with int8, 42 MB with fp16, 11.8 MB with q4_0, that is 80, 154 and 43 us at 272 GB/s. For one row
  that is small against the weights a window reads, but a batch window of 100 rows reads 2.2 GB of int8 cells, as
  much as the fixed weights of one of Basalt's windows (2,305 MB, `docs/spec/11-basalt-decode.md`, 2.12). In the
  prompt path eight
  adjacent queries share their cells (2.4): between 2.7 MB per token (all eight select the same blocks) and 6.8 MB
  (the union limit), 10 to 25 us of the 155 us a token takes.
- **4-bit formats cost Basalt its batching**: it has no batched attention kernels for them, so their slots take
  turns, one window each (`B/docs/changelog/0.7.0.md:53`; `B/docs/architecture/continuous.md:114`). **Likely**: both
  documents say it for Flash-Next, whose serve code Qwen4 uses; not checked in Qwen4's own code.
- **Elastic backing.** Every slot reserves the address range of the whole context and maps physical memory granule by
  granule as the conversation grows (the granule is what the driver recommends, `B/src/core/vmm.cpp:80-87`; its size
  is not in the sources, but all 1,884 growth steps in SNAP are even numbers of MiB), so kernels and captured graphs always see one contiguous array
  (`B/docs/architecture/batching.md:95-104`; `B/src/models/qwen4exp/decode/kv_arena.cpp:16-45, 94-131`). New memory is mapped, zeroed and the device synchronized (`kv_arena.cpp:94-131`).
  **Sure.**
- **What growing costs here** (measured here on SNAP: `grep "cells backed (+" SNAP`, 1,884 growth steps): the median
  step takes 2.1 ms; 4,096 cells are 44 to 48 MiB in 1.8 to 2.3 ms (`LOG:14422` to `LOG:14424`), 1,536 MiB took 48 and
  62 ms (`LOG:4215`, `LOG:11715`), 4,914 MiB took 124 ms (`LOG:14902`). Those examples are 20 to 39 GiB/s; over all steps of 40 MiB or more the median is 18.6 GiB/s (a tenth of them
  under 10.7, a tenth over 23.9), about 0.5 us per token
  of context. A slot's first cells cost 78 MiB and 3 ms (`LOG:17596`). Of the 1,721 lines that report a slot's
  backing as "A -> B", 858 give cells back (median 1.3 ms, longest 167.8 ms, `LOG:2905`) and 863 change nothing (0.7
  ms; measured here: `PY <ref>/scratch/12-basalt-prefill-cache-verify/stats2.py SNAP`).
- **Mapping memory can stall for seconds when Windows is short of RAM.** Four growth steps of 98 to 298 MiB took 1.8
  s, 1.9 s, 1.9 s and 35 s (`LOG:626`, `LOG:648`, `LOG:559`, `LOG:2416`); two of them stand next to Basalt's warnings
  that Windows had 2,011 MiB and 106 MiB of RAM free (`LOG:647`, `LOG:2414`). All four are from 2026-12-06, from
  server runs in which Windows had 47,596 and 63,980 MiB of RAM in all instead of today's 96,748 (`LOG:3`,
  `LOG:1691`, `LOG:16781`). **Sure** for the numbers; the cause is my reading.
- **Empty slots are not free.** The 64 slots take 3.95 GiB before any request, mostly 63 running states of 63.1 MiB
  (`LOG:16857`, `LOG:16922`).

### 2.9 The memory plan on this machine

What the server start of 2026-12-07 20:45 put where (all **sure**: this machine's log):

| What | Where | Size | Source |
| --- | --- | ---: | --- |
| All 10,240 routed experts (40 layers x 256), Basalt's "expert cache" | GPU | 16.88 GiB | `LOG:16928`, `LOG:17161` |
| The same experts a second time | page-locked RAM, registered with CUDA | 17.55 GiB | `LOG:17150`, `LOG:17152` |
| Dense projections as int8 | GPU | 1,355 MiB | `LOG:16789` |
| Hyper-connections (FP8), drafter, small tensors | GPU | about 0.96 GiB (sections of 2.11) | `LOG:16787`; 2.11 |
| All weights on the GPU together | GPU | 19.14 GiB | `LOG:17147` |
| Token embedding (8 bits) | a mapped view of the file; its first 8,192 rows also on the GPU | 515 MiB; 17 MiB | `LOG:16785` |
| N-gram table | the file on the SSD, through Windows' file cache | 11.52 GB | 2.6 |
| Image encoder | page-locked RAM | 864 MiB | `LOG:16791` |
| 64 slots (running states, first cells) | GPU | 3.95 GiB | `LOG:16922` |
| Buffers of the decode windows | GPU | 1,281 MiB | `LOG:17159` |
| 76 captured window graphs | GPU | 376 MiB | `LOG:17257` |
| Checkpoint pool | page-locked RAM | 4,040 MiB | `LOG:17268` |
| Prompt scratch | GPU, allocated at a read (2.2) | 0.41 to 2.82 GiB | `LOG:17259` |
| K/V and pooled keys | GPU, mapped as conversations grow (2.8) | 11,840 bytes per token | 2.8 |
| Parked conversations | RAM | up to 14.8 GB seen | 2.7 |
| Free after the start | GPU share | 7,800 MiB | `LOG:17267` |

- **The budget is the 32 GiB share, not what CUDA offers.** `cudaMemGetInfo` reported 109,184 MiB free at start
  (`LOG:16781`). Basalt's planner takes every figure as at most NVML's, which counts only the share set in the NVIDIA
  app (`B/include/basalt/core/gpu_mem_info.hpp:61-83`; `B/docs/arm64.md:63-67`). The log shows it: the expert cache
  was sized from "26.28 GiB free" (`LOG:16926`) and 7,800 MiB were free at the end (`LOG:17267`). On earlier starts,
  when Windows had less of the machine's memory (47,596, 63,980 and 80,364 MiB in all), the same line said 74.03,
  58.36 and 42.42 GiB free (`LOG:659` with `LOG:803`, `LOG:1691` with `LOG:1835`, `LOG:3518` with `LOG:3662`): the
  figure follows the GPU's share. The 75 GiB that Windows would lend (`docs/spec/15-platform.md`, fact 2) are not
  planned with. The read speed of the same test prompts showed no clear change with the share (6,535 to 6,993 tok/s
  at shares of 64 and 48 GiB, `LOG:2357`, `LOG:2361`, `LOG:4132`, `LOG:4136`; 6,237 to 7,112 at today's, `LOG:11714`,
  `LOG:11741`, `LOG:12857`, `LOG:12891`). **Sure.**
- **Why the expert cache lends memory.** Under that budget the experts are the only large block on the GPU, so
  everything that needs room later takes it from the cache's tail: the prompt scratch (1,710 cache slots for 2.82
  GiB, `LOG:17155`; at most 90% of the cache, `LOG:17153`), growing K/V ("the other 367.25 GiB of KV are the expert
  cache's last 10240 slots until a request needs them", `LOG:16927`; about 2.1 million cells fit before the cache is
  down to the 376 slots a chunk needs, `LOG:17171`), and pictures (up to 3.53 GiB, `LOG:16791`). `expert-cache auto`
  means "what fits after weights, sessions and reserve" (`B/docs/configuration/index.md:136`). An expert that loses
  its place is served from the RAM copy and copied back later without touching the file (`LOG:17152`;
  `B/src/models/qwen4exp/serve/kv.cpp:8-43, 129-140`); the RAM copy exists for exactly that
  (`B/src/models/qwen4exp/load/resident_load.cpp:33-39`). A usage profile ranks the experts so that the least used
  leave first (`LOG:16786`). **Sure.**
- **How often it was used here** (measured here on SNAP): never for K/V: all 3,605 lines that report the cache's
  size say "10240 -> 10240" (`grep -o "the expert cache [0-9]* -> [0-9]* slots" SNAP | sort | uniq -c`). Four reads
  borrowed cache slots for their scratch (`LOG:14437`, `LOG:14765`, `LOG:14826`, `LOG:14844`), all inside the one
  session that grew to 456K tokens; 662 reads allocated their own (2.2). So the price of the scheme on this machine is
  17.55 GiB of RAM held all the time, 13 s of start-up (`LOG:17150`), and the code, for a case that came up four
  times.
- **Memory is managed on the request path.** Besides the scratch allocation of a read (2.2) and the K/V mapping
  (2.8), 186 requests first had to move idle conversations of other slots to RAM: 295 moves, 11 ms in the median, 5.4
  s in all (measured here: `grep -c "left VRAM for a read" SNAP`, `grep -o "left VRAM to RAM ([0-9]* MiB) in [0-9]*
  ms" SNAP`). One 11,726-token request waited for 11 such moves (`LOG:17578`). **Sure.**
- **Host threads.** Basalt saw 10 fast and 10 slow cores and started 14 pool workers (`LOG:16936`).

### 2.10 Several requests at once

What a batch window computes is in `docs/spec/11-basalt-decode.md`, 2.8. This section covers what surrounds it.

- **Slots and admission.** Basalt makes up to 64 slots from one K/V pool; each can reach the whole context and none
  has a fixed share (`B/docs/running.md:12-16`; `B/docs/architecture/batching.md:95-104`). A request is admitted when
  the pool can back its prompt and first window. If it cannot, idle conversations move to RAM, the longest idle
  first; then the request waits for a running one to end; then a running slot that cannot grow is moved out and
  continued later (`running.md:17-18`; `batching.md:106-116`). `--max-running` caps how many run (`running.md:14`).
  **Likely** (documents); the moves themselves are in the log (2.7, 2.9).
- **Which slot gets a request.** The slot that holds the conversation of the session the request names (six header
  names, then `session_id` in the body); else the idle slot with the longest shared prefix; else the least recently
  used. One session can hold several slots, because clients send the parent's session id for subagents too
  (`running.md:34-40`). **Likely.** The choice is made in a Python front end; the engine is a child process that it
  drives through stdin and stdout, one text line per token and per event (`B/serve/engine/process.py:1-30,
  1946-1998`; `B/docs/platforms.md:86`). **Sure.**
- **Scheduler.** By its own description it follows vLLM's: first come first served, a prompt is admitted whole, steps
  of 2,048 tokens with running requests first, the newest request is preempted first. Three differences: a
  request's tokens are the same alone and batched; one conversation of the full context always fits; a long read
  gives way to a much shorter waiting request at its next chunk border (`B/docs/architecture/continuous.md:44-55`).
  **Likely** as a description of Basalt in general. The third difference does not hold for the Qwen4 engine: its
  reads cannot be interrupted (2.2).
- **Rows of different requests share a window, and a row's bits do not depend on its neighbours.** Up to 64
  conversations and 256 rows per window, with 76 captured graphs for the row counts (`LOG:17160`, `LOG:17257`). Every
  kernel keeps a fixed order of sums per row (`batching.md:268-280`). Basalt's test gives identical tokens at 2, 8,
  32 and 64 requests, and the changelog says this identity cost 5 to 6% of speed at 32 and 64 requests
  (`B/docs/changelog/0.7.1.md:11`). **Likely.**
- **A prompt read stops all decoding** (2.2). With several clients every read therefore adds its whole time (2.1) to
  every other request's reply. **Sure** from the code; the log has no number for it.
- **What 0.7.1 logged about itself here.** Per 256 windows Basalt logs the host's wall time of a window, the time
  from a window's end to the start of the next round ("between windows"), rows and running requests per window and
  tokens kept (`B/src/models/qwen4exp/serve/batch.cpp:26-30, 159-170`). Measured here: `PY S/batchstats.py SNAP
  12273` (26 such entries of 0.7.1; two per row below):

| Requests running | Rows per window | Window ms | Between windows ms | Tokens kept per round | Total tok/s | Entries |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2.0 | 8.2 to 9.0 | 19.1 to 19.8 | 9.3 to 9.8 | 6.4 to 7.1 | 226 to 240 | `LOG:15800`, `LOG:12913` |
| 4.0 | 18.2 to 19.9 | 24.7 to 27.4 | 16.4 to 17.1 | 14.4 to 15.6 | 324 to 380 | `LOG:15830`, `LOG:12941` |
| 8.0 | 38.0 to 41.3 | 30.4 to 31.0 | 31.4 to 31.7 | 30.1 to 32.5 | 485 to 521 | `LOG:15880`, `LOG:12991` |
| 16.0 | 67.3 to 76.8 | 45.6 to 45.8 | 59.6 to 61.1 | 53.2 to 61.1 | 499 to 579 | `LOG:15986`, `LOG:13103` |
| 32.0 | 126.3 to 126.8 | 76.8 to 82.2 | 116.0 to 116.7 | 99.8 to 100.4 | 502 to 521 | `LOG:16144`, `LOG:13243` |
| 46.3 to 46.5 (64 sent) | 166.2 to 166.8 | 96.5 to 101.8 | 118.2 to 118.4 (per round, see below) | 132.0 to 132.4 | 491 to 506 (wall clock) | `LOG:16645`, `LOG:13616` |
| 32.5 to 33.8 (64 sent, later part) | 176.5 to 184.5 | 107.0 to 110.7 | 38.4 to 49.2 (not comparable, see below) | 137.9 to 145.6 | 589 to 621 (wall clock) | `LOG:16712`, `LOG:13683` |

  Each entry is three log lines (the cited one and the two after it). Total tok/s is my arithmetic: tokens kept /
  (window + between) for up to 32 requests. For the two rows of the 64-request runs it is tokens kept x 256 windows
  / the wall-clock seconds since the entry before, because window + between does not cover their whole time (see
  "The 64-request entries" below). Least-squares lines over the entries: window = 15.0 ms + 0.51 ms per row (25 entries, rms 3.4
  ms); between windows = 1.2 ms + 3.7 ms per running request (21 entries of up to 32 requests, rms 3.1 ms).
- **Reading (derived).** A row costs 0.5 ms on top of a fixed 15 ms, so rows are cheap. What limits the total is the
  time between windows, in which no window is computed (the drafter does use the GPU in it): 3.7 ms per running
  request. From 8 requests on it is as long as the window, and the total stays at 480 to 580 tok/s from 8 to 32
  requests and at 490 to 620 with 64. Per request that time holds the
  acceptance, the commit of the kept rows, sending the tokens, and the drafter's pass, for which the first slot's
  read waits on the GPU (`B/src/program/serve/batch_round.cpp:1087-1183`;
  `B/src/models/qwen4exp/serve/qfn_session.cpp:274-281`). The log does not split it; `docs/spec/11-basalt-decode.md`
  (2.8, I9) reads it as mostly the drafter's pass per request. That reading is not shown: DFlash 2 drafts for up to
  40 slots in one pass (320 rows a pass, 8 rows a slot: `B/include/basalt/models/qwen4exp/decode/dflash2.hpp:118-120`;
  `B/src/models/qwen4exp/decode/dflash2.cpp:790-806`; called for all slots of a round at `qfn_session.cpp:164-241`),
  and the "draft" time in the log (1.2 to 5.4 ms) is only the time to issue it. What the 3.7 ms per request are
  made of is open (4).
- **The 64-request entries are no exception (corrected by the fact check; the first version read 926 to 933 tok/s
  from them).** With more than 32 running requests a round has two windows. "Between windows" is taken once per
  round, from the end of the round's last window to the start of the next round (`batch.cpp:26-27`), and the log
  divides it by the number of windows; the work between a round's first and second window is in neither number.
  Check (measured here: `PY <ref>/scratch/12-basalt-prefill-cache-verify/batchwall.py SNAP 12273`): for
  every entry of up to 32 requests, 256 x (window + between) equals the wall-clock time since the entry before
  within 1 s (for example 49.3 s against 49 s, `LOG:13243`). For the four 64-request entries it is 55.0, 40.0, 56.5
  and 38.2 s against 67, 60, 69 and 60 s on the clock (`LOG:13616`, `LOG:13683`, `LOG:16645`, `LOG:16712`). By the
  clock those runs made 491 to 506 tok/s in their first part and 589 to 621 in the later part (33 requests left, 5.4
  rows each instead of 4.0). The result lines of the requests agree: 1,536 tokens in about 177 s each, 64 x 1,536 /
  177 = 555 tok/s over the run (around `LOG:13686`). So the plateau reaches from 8 to 64 requests, and nothing in
  this log shows an engine setting that lifts it. The log's timestamps are whole seconds, so each wall-clock figure
  is good to about 2%.
- **The speed test's "4 at once"** gave 292 tok/s on 0.7.1 (quick run), and 256 (quick run) and 335 (full run) on 0.7.0 (2.1);
  the table has 324 to 380 for 4 requests.
- **For scale.** On an RTX 5090 Basalt's guide gives 1,059 / 2,398 / 3,386 / 5,581 tok/s in total for 1 / 4 / 8 / 32
  requests of structured output (`B/docs/models/qwen4-35b-a3b.md:132-136`). **Likely** (their numbers, another
  workload).

### 2.11 The model file and how it is loaded

- **Container.** One file. The first 64 KiB hold a header and a table of named sections. Every section starts at a
  multiple of 2 MiB, so that it can be mapped, read without the file cache and backed by large pages; tensors inside
  a section start at multiples of 4 KiB (`B/include/basalt/core/model_format.hpp:1-62`; `B/docs/model-file.md:7-8`).
  **Sure.**
- **Sections of PACK** (measured here: `PY S/sections.py PACK`; 19 sections, 34,415,719,407 bytes in all; their
  meaning from `B/docs/model-file/qwen4-35b-a3b.md:40-59`):

| Section | Bytes | Content |
| --- | ---: | --- |
| `experts` | 18,119,557,120 | the 10,240 routed experts, one blob each, 4-bit as stored (largest blob 1.77 MB, `LOG:16785`) |
| `gguf` | 12,600,946,688 | the n-gram table (11.52 GB), the token embedding and the output head (8 bits, 0.54 GB each) |
| `dense_i8` | 1,420,887,040 | int8 copies of the dense projections (2.5) |
| `vision/mmproj` | 902,821,632 | the image encoder |
| `dflash2` | 549,472,768 | the DFlash 2 drafter |
| `hc_fp8` | 353,740,800 | FP8 copies of the hyper-connection matrices (2.5) |
| `mtp/experts`, `mtp/dense` | 226,492,416 and 43,940,864 | a second drafter |
| `dense` | 130,175,488 | small dense tensors |
| `vision/text_vocab`, `meta`, tokenizer files, indexes | 16,107,712; 11,940,847; small | |

  PACK has no separate int8 section for the output head (`basalt-convert.ps1:13-16`); the head it serves is the 8-bit
  `output.weight` inside `gguf` (`LOG:16923`: "native head: Q8_0, 540344320 bytes"). **Sure.**
- **The bytes on disk are the bytes in memory.** Every format is final in the file: the int8 and FP8 copies are
  sections of their own, made at conversion, and at start 252 tensors needed no work at all ("served from the source
  tensors", `LOG:16787`). Loading is reading. **Sure.**
- **Loader** (`B/include/basalt/core/loader.hpp:1-16`; `B/include/basalt/core/file_reads.hpp:1-6, 37-39`;
  `B/src/platform/direct_file.cpp:53-55, 205-212, 228`): one plan lists every byte range and where it goes. A pool
  of threads issues overlapped reads that bypass the file cache and collects them from a completion port. Bytes for
  the GPU pass through page-locked staging buffers and asynchronous copies on one stream per device; data that needs
  a second home is copied after the file pass. On Windows a file that is also mapped is opened with buffering
  instead (2.6). **Sure.**
- **Speed here.** The GPU's 19.14 GiB were read in 4.5 s, 4.3 GiB/s (`LOG:17147`; `B/build/serve.log` line 10 shows
  "4432 MB/s"). The second copy of the experts (18.12 GB, for RAM) was ready 13 s after it began, 3.9 s of that for
  allocating the memory (`LOG:17149`, `LOG:17150`). The whole start took 24 s, 20:45:30 to 20:45:54 (`LOG:16779`,
  `LOG:17268`): 5 s until the engine session was up (`LOG:16934`), the weights and the RAM copy until 20:45:47, the
  capture of 76 window graphs 0.4 s (`LOG:17257`), the two warm-up reads 5.7 s (`LOG:17266`). **Sure.**
- **The drive can do more.** `docs/spec/15-platform.md` (fact 8) measured 10 to 14 GB/s for reads that bypass the
  file cache, with four or more requests in flight and blocks of 1 MiB or more. Basalt's 4.3 GiB/s is the rate of
  its whole pipeline (file, staging buffer, device copy). What limits it was not measured. One candidate
  (hypothesis of the fact check, not measured): the file has mapped views while it is read (the experts,
  `LOG:16925`; the token embedding, `LOG:16785`), and Basalt's own comment says that NTFS then completes unbuffered
  reads one at a time (`direct_file.cpp:205-207`).

### 2.12 What the vision path costs when no picture is sent

- **Setting here.** The start script passes `--vision dynamic` (`<basalt>-tools/basalt-serve.ps1:22-24`).
  The other modes are off, CPU, or a GPU that keeps the encoder loaded (`B/docs/running.md:220-238`).
- **At start** the encoder's weights (864 MiB) are staged in page-locked RAM and one full-size picture is encoded in
  a temporary region of GPU memory as a warm-up; after that the encoder holds no GPU memory
  (`B/src/models/qwen4exp/load/vision.cpp:151-188`; `LOG:16791`, 1.5 s).
- **When a picture comes** the encoder borrows up to 3.53 GiB of expert-cache slots while it runs, and the experts
  are put back afterwards (`LOG:16791`; `running.md:220-238`). A picture may not sit in a system prompt, and the
  byte-level prefix matching (2.7) is off for prompts with pictures (`running.md:29-30`).
- **Standing cost with no picture, measured in bytes**: 0.90 GB in the file (2.11), 864 MiB of page-locked RAM, 1.5 s
  of start-up, no GPU memory for weights.
- **One standing cost in the text path.** The model has three position numbers per token (time, height, width); for
  text all three are equal. With vision enabled every rotary kernel reads a token's three numbers from a table on the
  GPU instead of taking the position itself: (context + 64) x 9 x 3 int32 values, 56.6 MB at a context of 524,288
  (`B/src/models/qwen4exp/load/weights.cpp:173-186`; `B/include/basalt/models/qwen4exp/kernels/mrope.hpp:1-15,
  22-25`; size is my arithmetic). The table is the identity until a picture arrives. **Sure.** Its cost in time
  was not measured; it is one more memory read per row in kernels that otherwise need none.

### 2.13 What Basalt's documents and log say about this machine

- **Nothing in Basalt's kernels is tuned for this GPU.** "The GPU kernels are the ones of the discrete card,
  compiled for 12.1; nothing is tuned for the integrated GPU's memory" (`B/docs/arm64.md:87`). The tables that pick
  kernel shapes were measured on an RTX 5090: the stripe widths of the Gated DeltaNet recurrence
  (`B/src/kernels/cuda/gdn_prompt.cu:630-651`) and the score window sized for a 96 MB L2
  (`B/src/models/qwen4exp/prefill/qsa.cpp:151-165`). This GPU has 48 SMs (6,144 cores, `LOG:16780`) and reports a 24
  MB L2 (`LOG:17260`). **Sure.**
- **Windows on Arm is not a tested platform for Basalt**: no release build, no CI, quality not measured there
  (`B/docs/arm64.md:83-84`). **Sure** (their statement).
- **Memory accounting**: the GPU's own share is a carve-out that Windows does not see; `cudaMemGetInfo` adds a
  shared segment of Windows' RAM and leaves out what the virtual-memory API maps (`B/docs/arm64.md:63-67`). **Likely**;
  2.9 shows the planner acting on it.
- **Copies from pageable memory** can return before the bytes are on the device on an integrated GPU, so Basalt
  synchronizes after every synchronous copy (`B/docs/arm64.md:44-45`). **Likely.**
- **Display off stalls the engine**: with the display off the driver moves GPU memory out to RAM and the page file
  (`B/docs/arm64.md:85-86`); the start script therefore keeps the display on (`basalt-serve.ps1:1-2, 14-15`). One
  K/V mapping here took 35 s after ten idle hours with almost no free RAM (2.8). **Likely** for the mechanism.
- **Large pages** need the "Lock pages in memory" right; without it Basalt uses 4 KiB pages (`B/docs/platforms.md:84`).
- **Host-to-device copy rate** as Basalt probes it at start: 126 GB/s (`LOG:16783`). **Sure** (their probe).
- **A GPU that drives the display** can hit the driver's time limit for one piece of work (`B/docs/platforms.md:87`).
  Not seen in this log.

## 3. Ideas and hypotheses for our engine

None of the experiments below was run; this task used no GPU. "Lab program" means one program for one question under
`lab/`, started through `tools\gpu.ps1`. Where the read time went in real use (2.1, 2.7) gives the order of
importance: (1) never read a conversation again that the engine already holds: 40% of Basalt's read time; (2) the
fixed cost of small reads, which 95% of the requests pay; (3) long reads on a long context; (4) rows that are not in
memory when a text is read for the first time; (5) what happens to other requests while a prompt is read.

### 3.1 What to copy from Basalt as an idea

**C1. A prompt path that works chunk by chunk and layer by layer, with chunks as long as the scratch allows.**
Follows from 2.2: a chunk reads every weight once, 20 GB or 74 ms, whatever its length; at 16,384 tokens that is 4.5
us per token, at 1,024 tokens 72 us.
Experiment: read one 65,536-token prompt with chunk limits of 1,024, 2,048, 4,096, 8,192, 16,384 and 32,768 tokens,
with a timer per stage (projections, recurrence, scoring, selection, attention, experts, hyper-connections).
Number: tok/s per limit and us per token per stage. Confirmed if tok/s rises up to at least 16,384. If it peaks
earlier, the stage whose us per token grows with the chunk names the reason (Basalt's comment says the cost rises
past "a few thousand" tokens on its card, 2.2).

**C2. The Gated DeltaNet recurrence in closed form per run of tokens, state in registers for the whole chunk.**
Follows from 2.3: Basalt's table predicts 90 ns per token and layer on 48 SMs, under 2% of a read. A token-by-token
kernel would move the 2.1 MB state of a layer through memory 16,384 times per chunk, 34 GB per layer.
Experiment: a lab program that runs our recurrence kernel for one layer over 16,384 tokens (32 value heads), with
runs of 8, 16 and 32 tokens and stripes of 16, 32 and 64 state columns.
Numbers: ns per token and layer; largest difference to the token-by-token FP32 recurrence of
`docs/spec/02-gated-deltanet.md`. Confirmed if the best setting stays under 150 ns (3% of a token's 155 us over the
30 layers) and inside that spec's error limit. Basalt's widths were measured on another GPU, so the best setting
here may differ.

**C3. Dense projections as exact integer products, or any product whose result for a row does not depend on the
other rows.** Follows from 2.5 and 2.10: it is what lets a request give the same tokens alone and batched, and it
makes a batched read testable bit for bit against a row-by-row reference.
Experiment: a lab program with the two shapes that carry the load (16,384 rows x 2,048 to 2,048, and 16,384 rows x
8,192 to 256), each as int8 x int8, FP8 plain, FP8 block-scaled with unit scales, BF16 and block-scaled FP4.
Number: ms per product and bytes read; for each format the KLD it costs on our checkpoint. This also answers
whether the block-scaled FP8 form is twice as fast as the plain one on this GPU, as Basalt's comment says for an
RTX 5090 (2.5). Decision: the fastest format inside the quality budget, per projection.

**C4. Block scores for many queries per launch, an exact selection, and K/V loaded once for neighbouring queries.**
Follows from 2.4 and 2.1: the context costs about 30 us per token for every 100,000 tokens (a fifth of a token's
whole cost), and the score matrix alone is 4 bytes per query and block.
Experiment: a lab program that scores 16,384 queries against 8,192, 32,768 and 110,000 blocks (contexts of 32K,
131K and 440K tokens) and selects 512 blocks per query, with the score window at 6, 12, 24 and 48 MiB.
Numbers: ms for scoring and ms for selection per chunk and context; us per token; number of queries whose selected
set differs from an FP32 scorer's (must be 0, or the differing scores must be equal to the last bit). For the
shared loads: mean and 99th percentile of the union of 8 neighbouring queries' selections, in blocks, on real
prompts. Kill the shared-load kernel if the mean union is above 3 selections' worth (1,536 blocks): then the
bookkeeping buys little.
Follow-up idea if scoring dominates at 440K: scores in 16 bits with an exact second look near the cut-off (the
two-pass scheme of 2.4 applied to bytes, not only to arithmetic). Number: us per token at 440K context.

**C5. Two kinds of state, and saved running states at the end of the system prompt and before the reply header.**
Follows from 2.7. The position before the reply header is the one the next turn can always use, because the client
may render this turn's header and thinking differently next time.
Experiment (CPU only): record the request bodies of a day of agent use at the API, tokenize them with our
tokenizer, and replay them through the cache logic alone. Number: tokens to read per request, and how many requests
continue from the live end, from a saved state, or from nothing.
Confirmed if no request reads more than its new messages plus one reply.

**C6. Matching a prompt against the held conversation by bytes, not only by ids - without Basalt's limit.**
Follows from 2.7: a third of the continued requests needed it, and its 131,072 limit caused all three full re-reads
(182 s). Our form: when a reply ends, tokenize its text once more the tokenizer's way and keep those ids next to the
model's own pieces. A later prompt is then compared with the tokenizer's ids by a plain comparison, and positions
map back through a short list of the places that differ (8 in two days of this log).
Experiment (CPU only): a unit test with a 500,000-token conversation whose pieces differ from the tokenizer's at
token 50,000, continued for 200 turns. Numbers: tokens read again (must be 0 at every turn) and ms per match at
440K tokens (a comparison of 1.8 MB; target under 1 ms).
Second number, from real use: how many replies per 1,000 differ in their pieces. To be taken from our own engine's
log once it serves agents.

**C7. Warm-up reads and all graph captures at start.** Follows from 2.2 and 2.9: Basalt's first request after a
start pays no kernel loading. Its first read of a new text is still up to 1.6 times slower (2.6).
Number for us: the first request after start against the same request sent again, read ms. Target: within 5%.

**C8. K/V in 8 bits with one scale per 64 values.** Follows from 2.8: half the bytes per token of context (11,840
against 21,760), and by Basalt's measurement almost no quality cost.
Experiment: the attention kernel for one decode row at a context of 100,000 tokens with 8-bit, 16-bit and 4-bit
cells. Numbers: us per row (the bytes say 80, 154 and 43 us for ten layers) and KLD against 16-bit cells on our
checkpoint. Keep 8 bits if it is inside the quality budget; consider 4 bits only if the row time follows the bytes.

**C9. A model file whose bytes are the memory layout, read past the file cache and never mapped at the same time.**
Follows from 2.11 and 2.6: Basalt loads by reading alone, but maps the same file, which forces its table reads
through the file cache.
Experiment: a tool that reads our file with 8 overlapped unbuffered requests of 4 to 16 MiB straight into its final
memory. Numbers: GB/s end to end (Basalt: 4.3 GiB/s; the drive: 10 to 14 GB/s) and seconds from process start to
the first token (Basalt: 24 s to ready).

**C10. A long read gives way to a short waiting request at a chunk border.** Basalt's documents describe this for
Basalt in general ("skip-ahead", 2.10), but its Qwen4 engine does not do it: a part is read in one call that nothing
interrupts (2.2). So this is an idea to take from the document, with no measurement of Basalt behind it.
Experiment: a 2,000-token request arrives while a 100,000-token prompt is being read. Number: its time to the first
token. Target: at most one chunk (2.5 s) plus its own read. For comparison, Basalt 0.7.1 makes it wait for the rest
of the part being read, up to 16 s here. D8 is the stronger form and uses the same test.

### 3.2 What to do differently on a machine where all weights fit in GPU memory

**D1. One copy of every weight; no expert cache, no loans, no RAM copy, no refill, no staging ring.** This is a rule
of the project (`AGENTS.md`). 2.9 shows what the opposite costs on this machine: 17.55 GiB of page-locked RAM and 13
s of start-up for a mechanism that was used four times in two days.
Numbers to report for our engine: page-locked RAM held (Basalt: 17.55 GiB + 4,040 MiB + 864 MiB), seconds to ready
(24), and tok/s of a 300K to 440K-token read (Basalt: 5,412 and 4,740 with borrowed scratch).

**D2. Nothing is allocated, mapped or freed on the request path.** Scratch for the largest chunk, the K/V pool and
the pool of running states exist from the start. Follows from 2.2, 2.8 and 2.9: Basalt allocates 0.41 to 2.82 GiB at most reads (662 times in SNAP), maps K/V while requests run (2.1 ms in the median, but 1.8 s to 35 s when Windows was short of RAM),
and moved idle conversations out 295 times (11 ms each).
Experiment: a lab program that times `cudaMalloc` plus `cudaFree` of 0.41 GiB and of 2.82 GiB, 100 times each, and
the mapping of 46 MiB through CUDA's virtual-memory calls. Number: ms each. This is also the first test of what
Basalt's fixed read cost consists of (open question 1).
Design question that the same program can answer: K/V of many conversations in one pool needs either mapping calls
(Basalt) or a page table that the attention kernel reads. Number: us per decode row of the attention kernel with
direct addresses against a one-level table of 2 MiB pages; take the table if it costs under 3%.

**D3. No separate path for short reads: every read goes through the batched path and reads only the experts its
tokens use.** Follows from 2.1 and 2.2: Basalt takes 21 + 3.0 n ms up to 64 tokens (213 ms at 64) and 123 ms + 0.32
n above; the weights a read of 8 / 16 / 32 / 64 / 128 tokens must touch take 22 / 34 / 49 / 65 / 72 ms.
Experiment: in our engine, appended reads of 8, 16, 32, 64, 128, 256, 512, 1,024 and 2,048 tokens on a cached
context of 30,000 tokens, 20 times each. Number: ms per size, and the fit ms = a + b n. Confirmed if every size
stays under 1.3 times its weight-byte time. A second number replaces my uniform-routing estimate: the count of
different experts per layer that real chunks of 8 to 512 tokens use (from the router's output).
A typical agent turn adds 79 to 88 tokens (2.1): Basalt 141 to 148 ms, weight bytes about 69 ms.
Basalt's short path is slow because it reads the dense weights and experts once per 8-token window (2.2), not
because a window is slow. The gain to expect is therefore largest at 33 to 64 tokens (about 200 ms against 49 to 65
ms of weight bytes) and small below 8 tokens, where both ways read the same bytes.

**D4. Saved states inside a chunk, and at regular distances, in GPU memory.**
(a) A saved state should not cut the read. The recurrence kernel holds the state in registers and can write it out
at any run border; the other parts of a state (last three convolution inputs, n-gram history, the indexer's open
block) are rows of the chunk. Basalt reads up to four parts one after another instead, each with its own chunks,
and its own comment says an extra part costs more than reading a short system prompt again (2.2).
Experiment: one prompt with a system prompt of 3,059 tokens and a turn boundary at 4,750, read as one chunk with two
state dumps and read as two parts. Number: ms (Basalt needed 1,149 to 1,218 ms for its 4,763-token agent prompt
right after a start, `LOG:7256`, `LOG:9587`, `LOG:10573`, `LOG:14246`, against 593 to 703 ms for one-part prompts
of 4,096 to 4,111 tokens, `LOG:4128`, `LOG:11705`, `LOG:12843`, `LOG:15757`; those agent reads were also first reads
after a start, so cold table rows are in the difference, 2.6).
(b) States at regular distances protect against a client that changes old messages. One state is 63.1 MiB; the K/V
of 16,384 tokens are 185 MiB, so a state every 16,384 tokens adds a third to a conversation's memory (1.7 GiB for
440K tokens) and limits a re-read to 16,384 tokens, 2.5 s.
Experiment (CPU only): the replay of C5 with three policies: system prompt plus last two turns; plus every 16,384
tokens; plus every 4,096. Number: tokens read again per request and the seconds they mean at 6,000 tok/s.
Keep (b) only if the replay shows requests that differ before the last two turns for a reason C6 does not remove.

**D5. The n-gram table in memory, gathered on the GPU.** Follows from 2.6: Basalt leaves it on the SSD, and a text
read for the first time after a start took up to 1.6 times as long. Options and sizes are in
`docs/spec/06-ple-ngram.md`, 7.3.
Experiment: gather the 262,144 rows of one 16,384-token chunk from a table in GPU memory. Number: ms per chunk (the
rows are 34 MB as FP8; the gather should be near 1 ms). Second number: read ms of a text never seen since start
against its second read. Target: equal within 5%.

**D6. Chunk limit, stripe widths and score window chosen by measurements on this GPU.** Follows from 2.13: every
table in Basalt's kernels was measured on an RTX 5090 with a 96 MB L2; this GPU has 48 SMs and reports 24 MB.
Experiments: C1 (chunk limit), C2 (stripes), C4 (score window). One more: run each prompt kernel once with its
working set under 24 MB and once well above. Number: ns per token for both. If they are equal, cache-sized windows
buy nothing at 272 GB/s and the simpler layout wins.

**D7. Four-bit activations for the experts in prompt reads: decide with our own checkpoint.** Follows from 2.5:
Basalt reports twice the read speed and KLD 0.0611 against 0.0537, on its own pack; our checkpoint declares 4-bit
input activations for its experts (CFG).
Experiment: one expert layer over 16,384 tokens with 4-bit and with BF16 activations (weights 4-bit in both).
Numbers: ns per token and layer; KLD of the next-token distribution against the reference model on prompts of 4,000
tokens and more. Confirmed if the expert stage gets at least 1.3 times faster inside the quality budget. The same
program should test chunks of 64 to 1,024 tokens, where Basalt switches to another path (2.5).

**D8. A prompt read must not stop the requests that are writing.** Follows from 2.2 and 2.10: in Basalt 0.7.1 every
read owns the GPU.
Idea: run the waiting decode windows between the layers of a chunk (a 16,384-token chunk takes about 2.5 s, 63 ms
per layer), or limit the chunk to about 2,048 tokens while any request writes.
Experiment: one request writing steadily while a 100,000-token prompt arrives. Numbers: the longest gap between two
tokens of the writing request (Basalt: the whole read, about 16 s) and the read's tok/s against reading alone.
Accept a setting with gaps under 250 ms that costs the read less than 20%.

**D9. No time between windows that grows with the number of requests.** Follows from 2.10: 3.7 ms per running
request, as long as the window itself from 8 requests on. The log does not show what that time is made of, and it
is not shown to be host time: Basalt already drafts for up to 40 slots in one pass (2.10). Our rule: acceptance,
commit and the drafter's next pass run on the GPU for all requests in one pass (`docs/spec/11-basalt-decode.md`, I3
and I9), and each of them has its own timer.
Experiment: 4, 16 and 64 requests at once, 1,536 tokens each. Numbers: ms per window; ms from the end of a round's
last window to the start of the next round's first, split into drafter pass, commit and host work (sampling,
sending tokens); total tok/s by wall clock, from the first token of the first request to the last token of the last.
Basalt: 17 and 60 ms between windows at 4 and 16 requests, 324 to 380 and 499 to 579 tok/s; 491 to 621 tok/s at 64.
Target: under 1 ms per request between windows, and a total that still rises from 16 to 64 requests.

**D10. Decide on purpose what lives in the 32 GiB share and what in the memory Windows lends.** Follows from 2.9:
Basalt plans with the share alone. Our weights, table, K/V and states do not all fit in it (3.3).
Experiment: allocate 60 GiB with `cudaMalloc` in pieces of 4 GiB and read each piece with the bandwidth probe.
Number: GB/s per piece (272 inside the share; beyond it unknown). If the lent memory is as slow as pinned RAM (242
GB/s) or slower, put there what is read rarely or in small amounts (table, saved states, K/V of idle conversations)
and keep weights and scratch in the share; or raise the share (Basalt's log shows this machine ran with other
splits on 2026-12-06, 2.9).

**D11. Idle conversations stay where they are.** Follows from 2.7 and 2.9: Basalt moves them to RAM at about 9 to 13
GiB/s on the request path. With one pool sized at start, an idle conversation only gives up its pages when the
pool is full, the least recently used first; it is then dropped, or copied once into the memory outside the share
(D10). Number: ms of memory management per request in our log (Basalt: 11 ms per move, 186 requests).

**D12. What is not used costs nothing.** Follows from 2.8, 2.9 and 2.12: 64 empty slots take 3.95 GiB, the image
encoder 864 MiB of page-locked RAM, and every rotary kernel reads a position table. Ours: a conversation takes its
running state from the pool when it is admitted; positions of text come from the token index; an image encoder, if
we have one, is read when the first picture arrives (0.9 GB, well under a second at the drive's speed).
Number: GPU memory in use after start with no request (Basalt left 7,800 MiB of its 32 GiB share free, `LOG:17267`,
so it held about 24.4 GiB).

### 3.3 A first memory budget (derived)

| Item | Size | From |
| --- | ---: | --- |
| Weights without the n-gram table, as shipped | at most 24.5 GiB (43.6 GiB checkpoint minus the table) | `AGENTS.md`; `docs/spec/06-ple-ngram.md` |
| The same in Basalt's formats (experts 4-bit, dense int8, hyper-connections FP8, drafter) | 19.1 GiB | 2.9 |
| N-gram table | 19.1 GiB as shipped (FP8), 10.7 GiB in 4 bits | 2.6 |
| K/V and pooled keys, 8 bits | 11.0 GiB per million tokens | 2.8 |
| Running states | 63.1 MiB each; 64 are 3.9 GiB | 2.7 |
| Prompt scratch, 16,384-token chunk, Basalt's layout | 2.8 GiB | 2.2 |
| Window buffers and graphs, Basalt's | 1.7 GiB | 2.9 |

As shipped, with a million tokens of K/V and 64 states: 24.5 + 19.1 + 11.0 + 3.9 + 2.8 + 1.7 = 63 GiB. In Basalt's
formats with the 4-bit table: 49 GiB. Both fit into the 106.8 GiB CUDA offers and neither fits into the 32 GiB
share, which is why D10 comes first.

## 4. Open questions

1. **What is in Basalt's fixed read cost beyond the weight bytes?** The fitted lines give 123 to 225 ms per read
   against 74 ms of weights (2.1, 2.2). Candidates: the buffer allocation of every read, K/V mapping and moving idle
   conversations (2.9), the state saved at the turn boundary, the reply header read through decode windows, kernel
   launches outside a graph, rows fetched from the file. The log does not split them. First test: D2.
2. **Is the prompt path on this machine limited by memory speed or by the tensor cores?** Weight bytes explain only
   3% of a token's 155 us in a 16,384-token chunk (2.2), and Basalt reads five times faster on an RTX 5090 (2.1). The
   per-stage timers of C1 answer it.
3. **Does the result of a prompt depend on how it is cut?** Basalt's changelog says no, a comment in its code says
   yes, and the attention kernel that shares loads between neighbours makes a query's bits depend on its tile (2.4).
   We have to decide whether a prompt read in one request and the same prompt read across two requests must give
   the same bits, because the tests depend on it.
4. **What is the 3.7 ms per running request between two rounds made of** (drafter passes, commit of the kept rows,
   host work; 2.10)? The log does not split it. (The first version of this question asked why the 64-request runs
   showed only 38 to 49 ms between windows and 926 to 933 tok/s. The fact check answered that: the log's two numbers
   do not cover a round with two windows; by wall clock those runs made 491 to 621 tok/s, so the plateau reaches to
   64 requests.)
5. **How fast is the CUDA memory that Windows lends beyond the 32 GiB share?** Nothing in Basalt uses it for
   kernels' data, so its log says nothing. D10 measures it; the answer decides the memory plan (3.3).
6. **Do 4-bit activations in prompt reads and 8-bit K/V keep their quality with our checkpoint?** Basalt's numbers
   are for its own pack and test sets (2.5, 2.8); the pack on this machine was converted without calibration.
7. **How much do the block selections of neighbouring tokens overlap?** It decides whether shared K/V loads pay (C4)
   and how many K/V bytes a prompt token costs (2.8).
8. **How does a client render earlier turns?** Basalt saves a state before the reply header because the header and
   the thinking of a reply may be rendered differently in the next request (2.7). Which clients do that with Qwen4's
   template, and where the reasoning-effort turn sits, decides which saved states we need. To be checked against
   `docs/spec/14-api-compat.md` and with the replay of C5.
9. **How often does the model write a text in other pieces than the tokenizer?** This log shows 8 places in two
   days (2.7). Whether that depends on the sampling settings or on drafted tokens is not known.
10. **What made the first read of a text after a start up to 1.6 times slower**: the n-gram rows, the token
    embedding rows in mapped memory, or something else (2.6)? The log does not say.
11. **Which block scorer ran here**, the BF16 one or the two-pass one (2.4)? Not in the log.
12. **The slow reads of 2026-12-06 16:27 to 16:31** (1,494 to 2,343 tok/s for 5,366 to 12,001 tokens, `LOG:8364`,
    `LOG:8406`, `LOG:8447`, `LOG:8464`): they were the first reads after the server start of 16:26:44 (`LOG:8020`), so
    they belong to question 10, but they were up to four times slower than normal instead of 1.6 times. No cause
    in the log.
13. **Answered by the fact check: no byte budget.** A conversation that the KV pool parks is kept outside
    `conversation-cache-mib`, at most one per slot, as long as physical RAM stays above a floor (2.7). The question
    for our design is what bounds the RAM of idle conversations: 64 slots of 5.4 GiB each would not fit.

## Verification (fact check)

Done 2026-12-07 by a second engineer, after the text above was written. Nothing was run on the GPU, no server was
started or stopped, no Basalt code was run. Every correction below is already worked into the text above; places
that changed carry the words "fact check". `V/` is `<ref>/scratch/12-basalt-prefill-cache-verify/`
(my scripts: `stats1.py`, `stats2.py`, `batchwall.py`, and `apply_fixes.py`, which made the edits; the file as it was
before is `V/spec12-before.md`).

### What was checked

- **The log copy.** SNAP equals the first 18,576 lines of the live engine log (which had 19,552 lines by then), and
  the three starts of 0.7.1 are at lines 12273, 13905 and 16934.
- **Every `LOG:n` citation** was printed and compared with the claim it carries (lines 3 to 18275), including the
  arithmetic of the re-read table in 2.7 and the start timeline in 2.11. All match, except those listed under
  "What was changed".
- **The writer's scripts** `readfit2.py`, `readfit.py`, `readshare.py`, `reusecount.py`, `batchstats.py` and
  `sections.py` were run again on SNAP and PACK. Their output equals the tables, fitted lines and shares in 2.1,
  2.7, 2.10 and 2.11 (1,556 / 1,550 / 719 requests; 236 of 723; 19 sections).
- **Source citations read line by line and found as described**: `request_prefill.cpp`, `request_restore.cpp`,
  `prefix_anchor.hpp`, `prompt_parts.hpp`, `conv_cache.hpp`, `runtime.cpp`, `options.hpp`, `flags.cpp` (the unused
  `prompt_cache_every`), `qfn_slots.cpp`, `chunk_plan.hpp`, `resident_plan.cpp`, `qfn_read.cpp`, `adapter.cpp`,
  `qfn_session.hpp`, `qfn_session.cpp`, `run.cpp`, `layer.cpp`, `layout.hpp`, `layout.cpp`, `state.hpp`, `ple.cpp`,
  `ngram.hpp`, `ple_reader.hpp`, `vision.cpp`, `weights.cpp`, `mrope.hpp`, `direct_file.cpp`, `loader.hpp`,
  `file_reads.hpp`, `model_format.hpp`, `gpu_mem_info.hpp`, `qsa.hpp`, `kv_q8.hpp`, `kv_q4.hpp`, `kv_arena.cpp`,
  `batch.cpp`, `batch_round.cpp`, `conversation_state.cpp`, `gdn_prompt.cu` (packet sizes, run length 16, the cost
  table), `gdn.cpp`, `gdn_prompt.hpp`, prefill `qsa.cpp`, `qsa_two_pass.hpp`, `qsa_prompt_union.cu`,
  `qsa_prompt_attn.hpp`, `i8_gemm.hpp`, `fp8_gemm.hpp`, `fp8_tma/common.cuh`, `fp8_gemm.cu`, `kernels_body.inc`,
  `moe_fp4.hpp`, `moe_fp4.cu`, `expert_fp4.cpp`, `fp4_dense.cu`, `resident_load.cpp`, `process.py`
  (`pick_slot`), `conversation_cache.hpp`; the documents `running.md`, `configuration/index.md`, `batching.md`,
  `continuous.md`, `arm64.md`, `platforms.md`, `model-file.md`, `model-file/qwen4-35b-a3b.md`,
  `models/qwen4-35b-a3b.md`, `precision/qwen4-35b-a3b.md`, the changelogs of 0.7.0 and 0.7.1; `serve.log`,
  `basalt-serve.ps1`, `basalt-convert.ps1`, the three speed-test files; CFG (geometry and `quantization_config`).
- **Arithmetic done again**: 11,840 / 21,760 / 7,040 bytes per token and 5.78 / 10.6 / 3.44 GiB (2.8); the running
  state, 65,863,680 + 294,912 + 20,520 = 66,179,112 bytes (2.7); 204,800 bytes of recurrence scratch per 16 tokens
  and 1,442 ns for stripes of 32 columns on 48 SMs, the lowest of the four widths (2.3: 3,568 / 2,219 / 1,442 /
  1,768 ns); the position table, 524,352 x 9 x 3 x 4 = 56.6 MB (2.12); table sizes 11.52 and 20.48 GB (2.6); 185 KB
  of scratch per token (2.2).

### What was changed, with the evidence

1. **2.10, summary 10, open question 4, D9: the "926 to 933 tok/s" of the 64-request runs was an artifact.**
   `batch.cpp:26-27` adds the gap once per round, from the last window's end; a round of more than 32 requests has
   two windows, and the log divides by windows. `PY V/batchwall.py SNAP 12273`: 256 x (window + between) equals the
   clock for all entries of up to 32 requests and misses 12 to 22 s of 60 to 69 s for the four 64-request entries.
   By the clock: 506 and 621 tok/s (`LOG:13616`, `LOG:13683`), 491 and 589 (`LOG:16645`, `LOG:16712`). The claim
   that "the plateau is not a limit of the machine" is withdrawn; the plateau is 480 to 620 tok/s from 8 to 64.
2. **2.2, 2.10, C10: a short request cannot overtake a long read in the Qwen4 engine.** The first version called it
   likely, from `continuous.md:50-53`. The code says no: the session's grid is 0 (`qfn_session.hpp:18`), it does not
   declare its reads yieldable (`include/basalt/model/adapter.hpp:180-189`), and the server interrupts a read only
   then (`session_engine.cpp:1518-1519`, `prompt_window.hpp:85-97`). `continuous.md:112` documents it for the same
   serve code. SNAP has no "gives way" line. C10 is now marked as our idea, not Basalt's behaviour.
3. **2.7 step 3: byte-level matching is tried only against the live conversation of the request's own slot.** The
   first version said "the live conversation and idle slots". The idle-slot branch and the branch for other slots'
   checkpoints need slots that share cells; this engine's do not (`session_engine.cpp:518-525`).
4. **2.7 and open question 13: which budget holds parked conversations.** Answered from the code: none in bytes.
   Conversations parked by the KV pool are kept outside `conversation-cache-mib`, one per slot at most
   (`conversation_cache.hpp:356, 510-530`), admitted by a floor of free physical RAM
   (`session_engine.cpp:695-731`). `PY V/stats1.py SNAP`: at most 19 parked at once, 14.8 GB.
5. **2.1 and 2.10: the comparison of the speed tests.** The first version compared the quick run of 0.7.1 with the
   full run of 0.7.0 and found "13% less for four". The quick run of 0.7.0 exists
   (`speed-basalt-0.7.0-quick.txt`, line 38: 256 tok/s); against it 0.7.1 is 14% faster for four at once.
6. **2.7 and D11: parking rates.** "Small ones at about 20 GiB/s" was one example. `PY V/stats1.py SNAP`: 273 moves
   of up to 200 MiB, median 13.1 GiB/s (1.9 to 31.1); the five largest 7.4 to 9.7 GiB/s.
7. **2.8: giving cells back and growth rates.** "0.8 ms (median of 1,721 steps)" mixed 858 real shrinks (median 1.3
   ms, longest 167.8 ms) with 863 lines that change nothing (`PY V/stats2.py SNAP`). Growth: "20 to 39 GiB/s" were
   the cited examples; the median over 40 MiB and more is 18.6 GiB/s (same script).
8. **2.2, summary 6, 2.9, D2: "allocated for every read".** A read allocates only when the region it holds is too
   small (`qfn_read.cpp:197-198`), and the buffers survive when another admission follows (`batch.cpp:23-25`).
9. **2.9: "at the two larger shares".** `LOG:2357` and `LOG:2361` are in the run with 63,980 MiB of Windows RAM (64
   GiB share), `LOG:4132` and `LOG:4136` in the run with 80,364 MiB (48 GiB share).
10. **2.8: granules and formats.** `vmm.cpp:47-50` is the list of driver entry points, not a granule size; the size
    is the driver's recommendation (`vmm.cpp:80-87`) and "2 MiB" is in no source (the log only shows even MiB). The
    sizes of `nvfp4`, `k8v4` and `k8v5` are in `configuration/index.md:111`. The "no batching for 4-bit K/V" row is
    documented for Flash-Next and is now marked likely. The slot reservation is 524,288 x 11,840 bytes plus 129.1
    MiB, of which 66 MiB are not attributed (the first version named "2 MiB" and "64 MiB" without a source).
11. **Smaller corrections.** The root is evicted last, not never (2.7). A chain may hold six checkpoints while a
    request runs (2.7). "Ids past the difference" may be one too high (2.7; conclusion unchanged). The score window
    is used when it beats the fixed batch, not from 256 queries (2.4). `CMakeLists.txt:69` speaks of 12.0 only; line
    72 names 12.1 (2.5). The output head is 8-bit inside `gguf` (2.11). The slow reads of 2026-12-06 16:27 were the
    first reads after a start (2.1, open question 12). "The GPU computes no window" between windows does not mean
    the GPU is idle: the drafter runs then, for up to 40 slots per pass (2.10, D9).
12. **Added.** Why short reads cost 3 ms per token: 8 windows of 8 rows, each reading its weights again (2.2, D3).
    The n-gram rows' FP32 upload and the read-ahead thread (2.6). A hypothesis for the 4.3 GiB/s load (2.11). The
    experiment of D9 now splits the time between rounds and uses wall-clock totals.

### What stays unverified

- **Not read by the fact check**: `prompt_handles.cpp:14-38, 70-93`, `serve/kv.cpp:8-43, 129-140`,
  `moe_fp4.hpp:130-159` (only the batch size of 128 at line 129 was confirmed), the body of the recurrence kernel
  (`gdn_prompt.cu:219-236, 252-261, 395-470`: the ring of 4 stages and the state in registers are taken from the
  first version and from the file's header comment). The cross-references to `docs/spec/02`, `03`, `06`, `11` and
  `15` (section and fact numbers) were not opened.
- **Window width of short reads.** That a read of up to 64 tokens runs as windows of 8 rows is derived from
  `serve.log` ("spec=8") and from the fit of 3.0 ms per token (24 ms per 8 tokens); the row count per window of a
  short read was not read in the code.
- **Which block scorer ran here** (2.4), **what the fixed 123 to 225 ms of a read are made of** (2.2), **what the
  3.7 ms per request between rounds are made of** (2.10), **why first reads after a start are slow** (2.6): the
  log has no line for any of them. They need a measurement, which this task could not make.
- **The uniform-routing table of 2.2** is arithmetic, not a measurement; real routing is skewed, so the "experts
  touched" of small chunks are upper bounds.
- **All quality figures** (KLD of FP4 activations, of int8 K/V) and all RTX 5090 speeds are Basalt's statements about
  its own pack and card; none was repeated here. PACK was converted on this machine without calibration.
- **Wall-clock totals of 2.10** rest on timestamps of whole seconds: about 2% each.
- **66 MiB of every slot's reservation** (2.8) have no named owner.
